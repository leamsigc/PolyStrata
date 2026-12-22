// src/poly/qwen4.cpp - Qwen4 MoE (llama.cpp architecture "qwen4exp") forward pass, QSA indexer, PLE engram, and 4-stream MTP.
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
#include "qwen4.hpp"
#include "basinkv_paged.hpp"

#include "draft_head_q4.hpp"
#if !defined(STRATA_GPU_METAL)
#include "draft_head_screen.hpp"
#endif
#include "fattn.hpp"
#include "gguf_types.hpp"
#include "mmq.hpp"
#if defined(STRATA_POLY_HIP_K128)
#include "mmq_hip_wmma.hpp"
#endif
#include "q35_scratch_arena.hpp"
#include "qwen4_kernels.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "dense_tc.hpp"
#include "hc_fp8.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gr_fused.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#endif
#include "runtime.hpp"
#include "vram_physical.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/quant/fp16.hpp"

#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "qwen4_ple_mtp.hpp"
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/bell_compat.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/metal_repack.hpp"
#endif
#ifdef STRATA_POLY_GDN_MMA
#include "gdn_mma.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "ple_warmer_os.hpp"

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
namespace {
// A prompt batch's HC up projection fused with the gate mean (gr_up_fused()): STRATA_POLY_HC_UP_FUSED=1.
bool hc_up_fused_switch() {
    static const bool on = [] { const char* e = std::getenv("STRATA_POLY_HC_UP_FUSED"); return e && e[0] == '1'; }();
    return on;
}
}  // namespace
#endif

namespace {
#if defined(STRATA_GPU_SYCL)
// layer_tail()'s deferred FFN residual write for a prompt batch (on unless STRATA_SYCL_Q4_DEFER_GR=0)
bool q4_sycl_defer_gr() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_DEFER_GR");
        return !(v && v[0] == '0');
    }();
    return on;
}
#endif

constexpr int kConv = 4;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    const int n_extra = loop_on() ? (loop_n_pass_ - 1) * (loop_core_end_ - loop_core_start_) : 0;
    slots_.assign(layers_.size() + (size_t) n_extra, CacheSlot{});
    for (int il = 0; il < (int) layers_.size(); ++il) {
        slots_[(size_t) il].il = il;
        slots_[(size_t) il].pass = 0;
    }
    if (loop_on()) {
        for (int p = 1; p < loop_n_pass_; ++p) {
            for (int il = loop_core_start_; il < loop_core_end_; ++il) {
                CacheSlot& S = slots_[(size_t) slot_of(il, p)];
                S.il = il;
                S.pass = p;
            }
        }
    }
    n_gdn_ = n_attn_ = n_qsa_ = 0;
    n_gdn_slots_ = n_attn_slots_ = n_qsa_slots_ = 0;
    extra_bytes_ = 0;
    ple_extra_off_ = 0;
    out_hc_ = {};
    d_hc_head_ = {};
    head2_ = nullptr;
    head2_scratch_ = nullptr;
    head2_rows_ = 0;
#if !defined(STRATA_GPU_METAL)
    if (lm_head_sm120_) {
        q4_lm_head_sm120_destroy(lm_head_sm120_);
        lm_head_sm120_ = nullptr;
    }
#endif
    mtp_dvocab_ = nullptr;
    mtp_head_q4_ = nullptr;
    mtp_head_q4_act_ = nullptr;
    mtp_head_sub_ = nullptr;
    mtp_head_rows_ = 0;
#if !defined(STRATA_GPU_METAL)
    shared_screen_table_ = nullptr;
    shared_screen_dvocab_ = nullptr;
    shared_screen_rows_ = 0;
    mtp_screen_active_ = false;
    mtp_screen_scratch_ = nullptr;
    mtp_top_val_ = nullptr;
    mtp_top_tok_ = nullptr;
    mtp_topk_scratch_ = nullptr;
    d_mtp_q_ids_ = nullptr;
    d_mtp_q_p_ = nullptr;
    h_mtp_q_ids_ = nullptr;
    h_mtp_q_p_ = nullptr;
    mtp_draw_slot_ = 0;
    mtp_drew_stochastic_ = false;
    mtp_logits_rows_ = 0;
    d_tok_embd_ = nullptr;
    h_tok_one_ = nullptr;
    d_tok_one_ = nullptr;
    df2_mega_inflight_ = false;
    pre_alloc_screen_bytes_ = 0;
#endif
    pre_alloc_dmtp_bytes_ = 0;
    full_snaps_ = false;
    gr_fused_part_ = nullptr;
    gr_fused_ssg_ = nullptr;
    pass_ = 0;
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::metal_idx_pool_fp16_enabled() noexcept {
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_IDX_FP16");
    return env >= 0 ? (env != 0) : true;
}

bool Qwen4::metal_gpu_ple_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_GPU_PLE");
        if (v && *v) return v[0] == '1' ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

bool Qwen4::metal_mtp_chain_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_MTP_CHAIN");
        return v && v[0] == '1';
    }();
    return on;
}

int Qwen4::metal_mtp_chain_k() noexcept {
    static const int k = [] {
        const char* v = std::getenv("STRATA_METAL_MTP_CHAIN_K");
        if (v && *v) return std::clamp(std::atoi(v), 1, 7);
        return 3;
    }();
    return k;
}

bool Qwen4::metal_df2_fuse_next_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_DF2_FUSE_NEXT");
        if (v && *v) return v[0] == '1' ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

void Qwen4::drop_qwen4_metal_graphs() {
    for (auto& kv : mtp_chain_graphs_)
        if (kv.second) cudaGraphExecDestroy((cudaGraphExec_t) kv.second);
    mtp_chain_graphs_.clear();
    for (auto& kv : draft_rows_graphs_)
        if (kv.second) cudaGraphExecDestroy((cudaGraphExec_t) kv.second);
    draft_rows_graphs_.clear();
    mtp_chain_n_ = 0;
    mtp_chain_pos_ = -1;
    mtp_chain_bound_ = -1;
}
#endif

void Qwen4::on_drop_recordings() {
#if defined(STRATA_GPU_METAL)
    drop_qwen4_metal_graphs();
#endif
}

Qwen4::~Qwen4() {
    stop_ple_warmer();
    if (hk_scratch_.counters != nullptr) {
        unsigned long long missed = 0, bypassed = 0, calls = 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        try {
            if (st_) cudaStreamSynchronize(cs(st_));
            q4_hk_totals(hk_scratch_, &missed, &bypassed, &calls);
        } catch (...) {}
#endif
        if (calls > 0)
            std::fprintf(stderr, "strata-poly: host-KV block cache: %llu calls, %.1f blocks missed a call (of up to %d selected), "
                                 "%.3f through the bypass\n",
                         calls, (double) missed / (double) calls, qsa_sel_cap_ / 4, (double) bypassed / (double) calls);
    }
    if (bell_pending_) bell_unwind();
    if (st_) cudaStreamSynchronize(cs(st_));
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    try {   // the prompt gather's lent staging rows (a read given up leaves them mapped)
        lend_give();
        for (Mapped& m : qsa_gm_) vmm_free(m);
    } catch (...) {
    }
#endif
#if defined(STRATA_GPU_METAL)
    drop_qwen4_metal_graphs();
    d_ple_table_ = nullptr;
#endif
    // the reads' landing places go before the reader, each queue on its own (a throw from one does not skip the other)
    try {
        ple_drain_ahead();
    } catch (...) {
    }
    try {
        if (ple_reader_) ple_prompt_drain(INT64_MAX);
    } catch (...) {
    }
    if (ple_reader_ && ple_reader_->is_open()) {   // the n-gram reads, reported the way Flash Next reports its own
        const auto s = ple_reader_->snapshot();
        std::fprintf(stderr,
                     "strata-poly: qwen4: PLE table: %llu rows asked, %llu from the row cache, %llu SSD reads of "
                     "%llu bytes, collect waited %.1f ms\n",
                     (unsigned long long) s.requests, (unsigned long long) s.cache_hits, (unsigned long long) s.reads,
                     (unsigned long long) s.bytes, s.wait_us / 1000.0);
    }
#if !defined(STRATA_GPU_METAL)
    if (lm_head_sm120_) {
        q4_lm_head_sm120_destroy(lm_head_sm120_);
        lm_head_sm120_ = nullptr;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (prev_b6_rows_ >= 0) kernels::native_mmvq_set_b6_rows(prev_b6_rows_);
#endif
    if (df2_ && df2_->rounds > 0) {
        if (df2_->ms_gpu > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: DFlash2 stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds,
                         df2_->ms_gpu / (double) df2_->rounds, df2_->ms_ctx);
        } else {
            std::fprintf(stderr,
                         "strata-poly: DFlash2 stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
        }
    }
    if (df2_ && df2_->batch_slot_rounds > 0) {
        std::fprintf(stderr, "strata-poly: DFlash2 batch_slots stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                     (long long) df2_->batch_slot_rounds, df2_->ms_batch_slots / (double) df2_->batch_slot_rounds,
                     df2_->ms_ctx);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    clear_fused_draft();
    if (ev_mega_verify_) {
        cudaEventDestroy((cudaEvent_t) ev_mega_verify_);
        ev_mega_verify_ = nullptr;
    }
#endif
#if defined(STRATA_GPU_METAL)
    if (ev_df2_multi_tap_) cudaEventDestroy((cudaEvent_t) ev_df2_multi_tap_);
#endif
    if (ev_df2_tap_) cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
    df2_.reset();
    if (dmtp_ && dmtp_->rounds > 0) {
        if (dmtp_->ms_head > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: DMTP stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.3f ms/round head, %.1f ms ctx)\n",
                         (long long) dmtp_->rounds, dmtp_->ms_draft / (double) dmtp_->rounds,
                         dmtp_->ms_gpu / (double) dmtp_->rounds, dmtp_->ms_head / (double) dmtp_->rounds,
                         dmtp_->ms_ctx);
        } else if (dmtp_->ms_gpu > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: DMTP stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.1f ms ctx)\n",
                         (long long) dmtp_->rounds, dmtp_->ms_draft / (double) dmtp_->rounds,
                         dmtp_->ms_gpu / (double) dmtp_->rounds, dmtp_->ms_ctx);
        } else {
            std::fprintf(stderr,
                         "strata-poly: DMTP stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                         (long long) dmtp_->rounds, dmtp_->ms_draft / (double) dmtp_->rounds, dmtp_->ms_ctx);
        }
    }
    if (ev_dmtp_tap_) cudaEventDestroy((cudaEvent_t) ev_dmtp_tap_);
    if (ev_mtp_done_) cudaEventDestroy((cudaEvent_t) ev_mtp_done_);
    dmtp_.reset();
    basinkvs_.clear();
    basin_store_.reset();
    if (ple_stream_) cudaStreamSynchronize(cs(ple_stream_));
    if (ev_ple_) cudaEventDestroy((cudaEvent_t) ev_ple_);
    if (ple_stream_) cudaStreamDestroy(cs(ple_stream_));
    if (kv_stream_) cudaStreamSynchronize(cs(kv_stream_));
    for (int i = 0; i < 2; ++i) {
        if (kv_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_ev_[i]);
        if (kv_use_ev_[i]) cudaEventDestroy((cudaEvent_t) kv_use_ev_[i]);
    }
    if (kv_store_ev_) cudaEventDestroy((cudaEvent_t) kv_store_ev_);
    if (kv_stream_) cudaStreamDestroy(cs(kv_stream_));
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the Qwen4 draft block is not a full-attention/QSA layer; --no-draft loads the model without it");
}

void Qwen4::load_geometry() {
    check_tu_abi("qwen4");
    gdn_mma_.capture_request();
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported qwen4exp model: ") + what);
    };

    hc_ = shape_i("hyper_connection.count");
    hc_lr_ = shape_i("hyper_connection.low_rank");
    need(hc_ >= 1 && hc_ <= 8, "hyper_connection.count must be in [1, 8]");
    need(hc_lr_ > 0, "bad hyper_connection.low_rank");
    hc_dim_ = hc_ * n_embd_;

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    if (codes_read() && (n_kv_ * head_dim_) % 32 != 0)
        throw std::runtime_error("--kv " + std::string(opt_.kv_format == KvFmt::kQ4_0 ? "q4_0" : "q8_0") +
                                 " needs n_kv*head_dim to be a multiple of 32; got " + std::to_string(n_kv_ * head_dim_));
    if (nvfp4_kv()) {
#if defined(STRATA_USE_HIP)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ or Apple Silicon Metal GPU; it is not supported on AMD HIP");
#elif defined(STRATA_GPU_SYCL)
        throw std::runtime_error("--kv nvfp4 requires an NVIDIA CUDA SM80+ or Apple Silicon Metal GPU; it is not supported on Intel SYCL");
#else
#if !defined(STRATA_GPU_METAL)
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_) != cudaSuccess)
            throw std::runtime_error("--kv nvfp4: failed to query CUDA compute capability on device " +
                                     std::to_string(device_));
        if (major < 8)
            throw std::runtime_error("--kv nvfp4 requires an NVIDIA Ampere or newer GPU (SM80+); device " +
                                     std::to_string(device_) + " is SM " + std::to_string(major) + "." +
                                     std::to_string(minor));
#endif
        if (head_dim_ <= 0 || head_dim_ > 256 || (head_dim_ % kKvNvfp4Group) != 0)
            throw std::runtime_error("--kv nvfp4 requires head_dim to be a multiple of 16 up to 256; got " +
                                     std::to_string(head_dim_));
        if (n_kv_ <= 0 || (n_head_ % n_kv_) != 0 || (n_head_ / n_kv_) > 16)
            throw std::runtime_error("--kv nvfp4 requires GQA group size in [1, 16]; got " +
                                     std::to_string(n_head_) + " / " + std::to_string(n_kv_));
#endif
    }
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    const MetaValue* ascale = find("attention.scale");
    attn_scale_ = (ascale && ascale->is_num() && ascale->num() > 0.0) ? (float) ascale->num()
                                                                      : (1.f / std::sqrt((float) head_dim_));

    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;

    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && shape_i("attention.value_length") == head_dim_,
         "the attention's keys and values differ in length");
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // IMRoPE dimension sections (identical to Qwen3.5)
    if (const MetaValue* sec = find("rope.dimension_sections")) {
        need(sec->type == MetaType::ARRAY && sec->items.size() >= 3, "bad rope.dimension_sections");
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
        need(covered > 0, "empty rope.dimension_sections");
        for (int pair = 0; pair < n_rot_ / 2; ++pair) {
            const int s = pair % covered;
            need(s < 3 * sections[s % 3], "rope.dimension_sections assigns pairs to unused axis");
        }
        sections_ = covered;
    } else {
        sections_ = 1;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / (float) n_rot_);

    // Layer recurrence & QSA compression ratios
    const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
    rec_layers_.assign((size_t) n_all, false);
    if (const MetaValue* rec = find("attention.recurrent_layers")) {
        need(rec->type == MetaType::ARRAY && (int) rec->items.size() >= n_layer_, "bad attention.recurrent_layers");
        for (int i = 0; i < n_all; ++i)
            rec_layers_[(size_t) i] = i < (int) rec->items.size() ? (rec->items[(size_t) i].u != 0) : false;
    } else {
        const MetaValue* interval = find("full_attention_interval");
        const int iv = interval && interval->u > 0 ? (int) interval->u : 4;
        for (int i = 0; i < n_layer_; ++i) rec_layers_[(size_t) i] = ((i + 1) % iv) != 0;
    }

    const MetaValue* ih = find("attention.indexer.head_count");
    const MetaValue* id = find("attention.indexer.key_length");
    const MetaValue* itk = find("attention.indexer.top_k");
    idx_heads_ = ih ? (int) ih->u : 0;
    idx_dim_ = id ? (int) id->u : 0;
    idx_top_k_ = itk ? (int) itk->u : 0;

    compress_ratios_.assign((size_t) n_all, 0);
    int max_ratio = 0;
    if (const MetaValue* cr = find("attention.compress_ratios")) {
        need(cr->type == MetaType::ARRAY && (int) cr->items.size() >= n_layer_, "bad attention.compress_ratios");
        for (int i = 0; i < n_all; ++i) {
            const int r = i < (int) cr->items.size() ? (int) cr->items[(size_t) i].u : 0;
            compress_ratios_[(size_t) i] = r;
            if (r > max_ratio) max_ratio = r;
        }
    }
    if (max_ratio > 0) {
        need(idx_heads_ > 0 && idx_dim_ > 0 && idx_dim_ % 32 == 0 && idx_dim_ <= 256, "bad indexer geometry");
        need(idx_top_k_ > 0 && idx_top_k_ % max_ratio == 0, "bad indexer.top_k");
        need(max_ratio < kIdxRawRing, "compress_ratio exceeds indexer ring size");
        qsa_sel_cap_ = idx_top_k_ + max_ratio - 1;
    }

    // Optional PLE (Per-Layer Embedding) n-gram engram
    has_ple_ = false;
    ple_layer_ = -1;
    ple_direct_ = false;
    ple_table_ = nullptr;
    ple_gg_.reset();
    ple_gg_bytes_ = 0;
    gg_shadowed_ple_bytes_ = 0;
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        need(pl->items.size() == 1, "only single-layer PLE is supported");
        ple_layer_ = (int) pl->items[0].u;
        need(ple_layer_ >= 0 && ple_layer_ < n_layer_, "bad ple.layers index");
        ple_ngram_ = shape_i("ple.ngram_size");
        ple_per_gram_ = shape_i("ple.heads_per_ngram");
        ple_conv_k_ = shape_i("ple.conv_kernel");
        ple_head_dim_ = shape_i("embedding_length_per_layer_input");
        ple_n_heads_ = (ple_ngram_ - 1) * ple_per_gram_;
        ple_dim_ = ple_n_heads_ * ple_head_dim_;
        ple_dil_ = ple_ngram_;
        ple_hist_len_ = (ple_conv_k_ - 1) * ple_dil_;
        need(ple_ngram_ >= 2 && ple_ngram_ <= 8 && ple_per_gram_ >= 1 && ple_conv_k_ >= 1, "bad ple config");
        need(ple_dim_ == n_embd_, "ple_n_heads * ple_head_dim must equal embedding_length");

        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_img_ = (img && img->u != 0) ? (int32_t) img->u : ple_eos_;

        const MetaValue* mult = find("ple.layer_multipliers");
        const MetaValue* offs = find("ple.head_offsets");
        const MetaValue* vocs = find("ple.head_vocab_sizes");
        need(mult && mult->type == MetaType::ARRAY && (int) mult->items.size() == ple_ngram_,
             "bad ple.layer_multipliers");
        need(offs && offs->type == MetaType::ARRAY && (int) offs->items.size() == ple_n_heads_,
             "bad ple.head_offsets");
        need(vocs && vocs->type == MetaType::ARRAY && (int) vocs->items.size() == ple_n_heads_,
             "bad ple.head_vocab_sizes");
        ple_mult_.resize((size_t) ple_ngram_);
        for (int i = 0; i < ple_ngram_; ++i) ple_mult_[(size_t) i] = mult->items[(size_t) i].u;
        ple_offsets_.resize((size_t) ple_n_heads_);
        ple_vocab_sizes_.resize((size_t) ple_n_heads_);
        for (int i = 0; i < ple_n_heads_; ++i) {
            ple_offsets_[(size_t) i] = offs->items[(size_t) i].u;
            ple_vocab_sizes_[(size_t) i] = vocs->items[(size_t) i].u;
            need(ple_vocab_sizes_[(size_t) i] > 0, "zero ple.head_vocab_sizes entry");
        }

        // The 11+ GB PLE table never goes to VRAM; it is mapped on host.  With --ple-direct (opt-in) its rows come
        // straight off the disk through the same Direct n-gram row reader the Flash Next engine uses for its own
        // PLE: unbuffered reads, a ~100 MB row cache, a keep-alive for the SSD - a few tens of MB of host RAM for a
        // 150M-row table instead of paging a full map.  A reader that cannot open the file falls back to the map.
        // With --ple-gguf PATH (opt-in), per_layer_token_embd.weight is taken from that GGUF instead of gg_.
        const TensorInfo* pt = nullptr;
        const uint8_t* table_bytes = nullptr;
        size_t payload = 0;
        if (!opt_.ple_gguf.empty()) {
            ple_gg_ = std::make_unique<strata::GgufFile>(opt_.ple_gguf);
            ple_gg_bytes_ = (size_t) ple_gg_->file_size();
            pt = ple_gg_->find("per_layer_token_embd.weight");
            need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
                 "missing or bad per_layer_token_embd.weight in --ple-gguf");
            table_bytes = ple_gg_->tensor_data(*pt);
            payload = Shards::tensor_payload(*ple_gg_, *pt);
            if (const TensorInfo* shadowed = gg_->find("per_layer_token_embd.weight"))
                gg_shadowed_ple_bytes_ = gg_->payload(*shadowed);
        } else {
            pt = gg_->find("per_layer_token_embd.weight");
            need(pt != nullptr && pt->shape.size() == 2 && (int) pt->shape[0] == ple_head_dim_,
                 "missing or bad per_layer_token_embd.weight");
            table_bytes = gg_->data(*pt);
            payload = gg_->payload(*pt);
        }
        ple_type_ = pt->type;
        ple_table_rows_ = pt->shape[1];
        need(ple_table_rows_ > 0 && payload % ple_table_rows_ == 0, "bad per_layer_token_embd payload");
        ple_row_bytes_ = payload / (size_t) ple_table_rows_;
        ple_table_bytes_ = payload;
        need(ple_type_ == kTypeF32 || type_converts(ple_type_), "unsupported per_layer_token_embd type");
        if (ple_type_ != kTypeF32 && ple_type_ != kTypeF16 && ple_type_ != kTypeBF16) {
            const int bv = type_block_values(ple_type_);
            need(bv > 0 && ple_head_dim_ % bv == 0, "ple_head_dim not divisible by block size");
        }
        for (int i = 0; i < ple_n_heads_; ++i)
            need(ple_offsets_[(size_t) i] + ple_vocab_sizes_[(size_t) i] <= ple_table_rows_,
                 "ple head offset + vocab_size exceeds per_layer_token_embd rows");
        // STRATA_PLE_DIRECT=auto: the direct reader when the table plus 8 GiB would not fit in this host's RAM
        const uint64_t ple_ram = opt_.ple_direct < 0 ? host_ram_total() : 0;
        const bool want_direct = opt_.ple_direct > 0 ||
                                 (opt_.ple_direct < 0 && ple_ram > 0 && ple_ram - std::min<uint64_t>(ple_ram, payload) <
                                                                             (uint64_t(8) << 30));
        if (opt_.ple_direct < 0)
            std::fprintf(stderr, "strata-poly: qwen4: STRATA_PLE_DIRECT=auto: %s (PLE table %.2f GiB, host RAM %.1f GiB)\n",
                         want_direct ? "direct reader" : "mapped", (double) payload / 1073741824.0,
                         (double) ple_ram / 1073741824.0);
        if (want_direct) {
            std::string ple_path;
            uint64_t ple_off = 0;
            bool have_loc = false;
            if (ple_gg_) {
                ple_path = ple_gg_->path();
                ple_off = ple_gg_->data_start() + pt->offset;
                have_loc = true;
            } else {
                const auto [file, off] = gg_->place(table_bytes);
                if (file >= 0) {
                    ple_path = gg_->paths()[(size_t) file];
                    ple_off = off;
                    have_loc = true;
                }
            }
            if (have_loc) {
                size_t cache_rows = size_t(1) << 20;
                if (const char* v = std::getenv("STRATA_PLE_CACHE_ROWS"); v && *v) {
                    char* end = nullptr;
                    const unsigned long long parsed = v[0] == '-' ? 0ULL : std::strtoull(v, &end, 10);
                    if (v[0] == '-' || end == v || *end != '\0' || parsed > (1ULL << 26)) {
                        std::fprintf(stderr,
                                     "strata-poly: qwen4: bad STRATA_PLE_CACHE_ROWS=%s (expected 0..67108864); using default %zu\n",
                                     v, cache_rows);
                    } else {
                        cache_rows = (size_t) parsed;
                    }
                }
                ple_reader_ = std::make_unique<strata::ngram::PleReader>();
                std::string err;
                if (ple_reader_->open(ple_path, ple_off, ple_table_rows_, 256, cache_rows, err, true,
                                      (uint32_t) ple_row_bytes_)) {
                    ple_reader_->set_keepalive(100.0, 60.0);   // the Flash Next serve's own defaults
                    ple_direct_ = true;
                    std::fprintf(stderr, "strata-poly: qwen4: PLE table read through the direct row reader\n");
                    (void) drop_ple_mmap_pages(table_bytes, payload);
                    const char* ahead = std::getenv("STRATA_QWEN4_PLE_AHEAD");
#ifdef _WIN32
                    // Windows: off unless asked (#508: an RX 5700 XT with a QLC NVMe read a 6,000-token prompt no faster
                    // with it, and its chunks made 15% more SSD reads)
                    ple_ahead_ = ahead && ahead[0] == '1';
#else
                    ple_ahead_ = !(ahead && ahead[0] == '0');
#endif
                    if (ple_ahead_)
                        ple_ahead_raw_.resize((size_t) kPleAhead * (size_t) ple_n_heads_ * ple_row_bytes_);
                } else {
                    std::fprintf(stderr, "strata-poly: qwen4: the direct PLE table reader would not open (%s); "
                                         "mapping the table instead\n",
                                 err.c_str());
                    ple_reader_.reset();
                }
            }
        }
        if (!ple_direct_) ple_table_ = table_bytes;
        // The gather (dequant_tok in prepare_ple) reads random rows of this table, and the kernel's readahead drags
        // in ~128 KiB per 4 KiB fault that is almost never touched: a 50,078-token read pulled 42 GiB from
        // disk for the ~1 GiB of rows it needed, and layer ple_layer_'s turn — 94% of that read — waited 78 s
        // on the faults.  MADV_RANDOM turns the readahead off for exactly this range; the rest of the
        // mapping keeps its defaults.  Page alignment as in start_ple_warmer().  mmap path only: --ple-direct
        // reads the table from disk and never maps it (ple_table_ stays null).
#if defined(__linux__)
        if (ple_table_) {
            const uintptr_t a = (uintptr_t) ple_table_ & ~(uintptr_t) 4095;
            const uintptr_t b = ((uintptr_t) (ple_table_ + payload) + 4095) & ~(uintptr_t) 4095;
            const int r = b > a ? madvise((void*) a, b - a, MADV_RANDOM) : 0;
#if defined(MADV_NOHUGEPAGE)
            if (b > a) (void) madvise((void*) a, b - a, MADV_NOHUGEPAGE);
#endif
            std::fprintf(stderr, "strata-poly: Qwen4 PLE table %zu MiB: madvise(MADV_RANDOM) %s\n", payload >> 20,
                         r == 0 ? "applied" : "failed");
        }
#endif
        if (ple_gg_) {
            std::fprintf(stderr, "strata-poly: qwen4: PLE table from %s (%s, %llu rows, %.2f GiB, %s)\n",
                         ple_gg_->path().c_str(), pt->type_name(), (unsigned long long) ple_table_rows_,
                         (double) ple_table_bytes_ / 1073741824.0, ple_direct_ ? "direct" : "mmap");
        }
        has_ple_ = true;
        // The gather (dequant_tok in prepare_ple) reads random rows of a table larger than RAM, whose pages keep
        // being evicted: the PLE turn's time is disk time, and its rate is the queue depth the rows fault at.
        // The engine pool (8 threads) sits at the QD 8 ceiling — measured on this ecryptfs+NVMe box: 53K IOPS /
        // 207 MB/s at QD 8, 79K at QD 16, 99K / 386 MB/s at QD 32.  A dedicated pool faults the gather at QD 32
        // (the caller drains too: Workers(32) is 31 workers + this thread), roughly halving the turn's disk time.
        // Idle workers sleep; STRATA_PLE_THREADS overrides the width.
        {
            int pt = 32;
            if (const char* e = std::getenv("STRATA_PLE_THREADS")) {
                const int v = std::atoi(e);
                if (v > 0) pt = std::min(v, 256);
            }
            ple_workers_ = std::make_unique<Workers>(pt);
            std::fprintf(stderr, "strata-poly: Qwen4 PLE gather pool: %d threads (STRATA_PLE_THREADS)\n", pt);
        }
    } else if (!opt_.ple_gguf.empty()) {
        throw std::runtime_error("--ple-gguf: this model has no PLE n-gram table");
    }

    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    lane_slots_ = true;
    swiglu_q8_ = true;
    dense_type_ = 0;
    dense_requant_head_ = false;
    if (!opt_.dense_requant.empty()) {
        if (!parse_dense_requant(opt_.dense_requant, dense_type_, dense_requant_head_))
            throw std::runtime_error("--dense-requant takes q4_k, q4_0, q5_0, q5_k or iq4_nl (with optional +head "
                                     "suffix), not \"" + opt_.dense_requant + "\"");
        guess_type_ = dense_type_;
    }

    // Opt-in Looped Qwen4 sidecar (--loop-adapter)
    loop_host_.reset();
    loop_dev_ = {};
    loop_core_start_ = loop_core_end_ = 0;
    loop_n_pass_ = 1;
    loop_entry_rank_ = loop_mixer_rank_ = 0;
    loop_mixer_core_exit_ = true;
    loop_s_hat_mul_ref_rms_ = false;
    loop_delta_rms_match_ = false;
    loop_cd_omega_ = 0.f;
    loop_cd_ref_first_ = true;
    loop_cd_per_stream_ = true;
    loop_mixer_slot_.assign((size_t) n_layer_, -1);
    pass_ = 0;

    if (!opt_.loop_adapter.empty()) {
        auto host = std::make_unique<Qwen4LoopHostWeights>(load_qwen4_loop_adapter(opt_.loop_adapter, opt_.loop_passes));
        const Qwen4LoopConfig& lc = host->cfg;
        need(lc.hc_count == hc_, "loop adapter hc_count does not match model hyper_connection.count");
        need(lc.hidden_size == n_embd_, "loop adapter hidden_size does not match model embedding_length");
        need(lc.core_start > 0 && lc.core_start < lc.core_end && lc.core_end <= n_layer_,
             "loop adapter core range outside model layers");
        if (has_ple_) {
            need(ple_layer_ < lc.core_start, "loop adapter core_start must be after PLE layer");
        }
        loop_core_start_ = lc.core_start;
        loop_core_end_ = lc.core_end;
        loop_n_pass_ = lc.num_passes;
        loop_entry_rank_ = lc.entry_rank;
        loop_mixer_rank_ = lc.mixer_rank;
        loop_mixer_core_exit_ = lc.mixer_core_exit;
        loop_s_hat_mul_ref_rms_ = lc.s_hat_mul_ref_rms;
        loop_delta_rms_match_ = lc.delta_rms_match;
        loop_cd_omega_ = opt_.loopcd_set ? opt_.loopcd_hidden : lc.loop_cd_omega;
        loop_cd_ref_first_ = opt_.loopcd_ref.empty() ? lc.loop_cd_ref_first : (opt_.loopcd_ref == "first");
        loop_cd_per_stream_ = lc.loop_cd_per_stream;
        if (loop_cd_omega_ != 0.f && loop_n_pass_ < 2) {
            throw std::runtime_error("--loopcd-hidden requires at least 2 loop passes");
        }
        if (loop_on()) {
            const bool owns_core = (lo_ <= loop_core_start_ && hi_ >= loop_core_end_);
            const bool disjoint_core = (hi_ <= loop_core_start_ || lo_ >= loop_core_end_);
            need(owns_core || disjoint_core, "layer-split cannot split inside looped core");
            for (size_t mi = 0; mi < lc.mixer_layers.size(); ++mi) {
                loop_mixer_slot_[(size_t) lc.mixer_layers[mi]] = (int) mi;
            }
            // Ensure Engine::wf_ is large enough to unpack BF16 entry_a [entry_rank, 2*hc_dim] during prompt prefill.
            const size_t entry_a_elems = (size_t) loop_entry_rank_ * (size_t) (2 * hc_dim_);
            const size_t entry_b_elems = (size_t) hc_dim_ * (size_t) std::max(loop_entry_rank_, loop_mixer_rank_);
            bf16_max_ = std::max({bf16_max_, entry_a_elems, entry_b_elems});
            loop_host_ = std::move(host);
        }
        if (!split_ || (lo_ <= loop_core_start_ && hi_ >= loop_core_end_)) {
            std::fprintf(stderr,
                         "strata-poly: Looped Qwen4 adapter loaded: core=L%d..L%d, T=%d, mixers=%zu (%s), "
                         "s_hat=%s, delta_rms_match=%s, loopcd_omega=%.3f (%s, %s)\n",
                         loop_core_start_, loop_core_end_ - 1, loop_n_pass_, lc.mixer_layers.size(),
                         loop_mixer_core_exit_ ? "core_exit" : "layer_tap",
                         loop_s_hat_mul_ref_rms_ ? "mul_ref_rms" : "rms_match",
                         loop_delta_rms_match_ ? "true" : "false", loop_cd_omega_,
                         loop_cd_ref_first_ ? "first" : "prev",
                         loop_cd_per_stream_ ? "per_stream" : "global");
        }
    }
    validate_draft_head_options();
#if !defined(STRATA_GPU_METAL)
    {
        const char* v = std::getenv("STRATA_QWEN4_BELL");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        bells_on_ = !(v && v[0] == '0');
#else
        bells_on_ = v && v[0] == '1';
#endif
    }
#else
    bells_on_ = false;
#endif
#if !defined(STRATA_GPU_METAL)
    {
        const char* mv = std::getenv("STRATA_POLY_MEGA_GRAPH");
#if defined(STRATA_GPU_SYCL)
        // SYCL: opt-in (=1), DFlash2 only (no DMTP drafter on SYCL), until it is measured faster there
        mega_graph_ = mv && mv[0] == '1' && !opt_.draft_model.empty();
#else
        // Auto-enable MEGA_GRAPH on CUDA for DFlash2 (DMTP keeps opt-in =1 because DMTP device-embed
        // adds ~0.32 ms/round wall overhead vs host-embed).
        mega_graph_ = (mv && mv[0] == '1') || (!(mv && mv[0] == '0') && !opt_.draft_model.empty());
#endif
    }
#endif
#if !defined(STRATA_GPU_SYCL)
    {
        const char* rv = std::getenv("STRATA_POLY_GDN_RO_VERIFY");
#if defined(STRATA_GPU_METAL)
        // Auto-enable GDN read-only verify on <= 24 GiB Macs (eliminates up to 379 MiB of recurrent state
        // snapshots, returning +180..+340 extra hot experts directly to the VRAM cache) AND whenever DFlash2
        // is loaded (unlocks zero-replay M<=15 RO burst verify for 2-block chained DFlash2 B=8->15 while
        // keeping single-sync fused next-round DFlash2 active on M=8 rounds).
        ro_verify_en_ = (rv && rv[0] == '1') ||
                        (!(rv && rv[0] == '0') && (metal_small_ram_cap() != SIZE_MAX || !opt_.draft_model.empty()));
#else
        ro_verify_en_ = !(rv && rv[0] == '0');
#endif
#if !defined(STRATA_USE_HIP)
        const char* tv = std::getenv("STRATA_POLY_TREE");
        tree_force_ = (tv && tv[0] == '1');
        tree_en_ = !(tv && tv[0] == '0');
#else
        const char* tv = std::getenv("STRATA_POLY_TREE");
        tree_force_ = (tv && tv[0] == '1');
        tree_en_ = tree_force_;
#endif
        if (const char* e = std::getenv("STRATA_POLY_TREE_TEMP"); e && *e) tree_temp_ = std::strtof(e, nullptr);
        if (const char* e = std::getenv("STRATA_POLY_TREE_DECAY"); e && *e) tree_decay_ = std::strtof(e, nullptr);
        if (const char* e = std::getenv("STRATA_POLY_TREE_WIDTH"); e && *e) tree_width_ = std::atoi(e);
    }
#else
    {
        // SYCL: read-only GDN verify on by default, as on CUDA (=0 off); no tree verify yet (its kernels have no SYCL
        // code), so STRATA_POLY_TREE is not read
        const char* rv = std::getenv("STRATA_POLY_GDN_RO_VERIFY");
        ro_verify_en_ = !(rv && rv[0] == '0');
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // In a prompt's read of several calls, a call's row tables go to the card by a kernel, not behind the experts'
    // copies, as Inkling 2's (kernel_tables_): the same tables reach the same buffers.  STRATA_QWEN4_KERNEL_TABLES=0
    // turns it off.
    {
        const char* v = std::getenv("STRATA_QWEN4_KERNEL_TABLES");
        kernel_tables_ = !(v && v[0] == '0');
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    // Enable B6=2 (bitwise-exact 2-row-per-block multi-column MMVQ for Q4_K/Q5_K/Q6_K/IQ4_XS) on CUDA unless the user
    // explicitly set STRATA_B6_MMVQ_ROWS; measured +4-5% on Qwen4 DFlash2 with 0 extra VRAM.
    const char* b6_env = std::getenv("STRATA_B6_MMVQ_ROWS");
    if ((!b6_env || !*b6_env) && prev_b6_rows_ < 0) {
        prev_b6_rows_ = kernels::native_mmvq_b6_rows();
        kernels::native_mmvq_set_b6_rows(2);
    }
#endif
}

Dev Qwen4::load_hc_norm(const TensorInfo* t, const std::string& name) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    if (t->shape.size() == 2) return upload(t, name, n_embd_, hc_, kF32);
    return upload(t, name, hc_dim_, 1, kF32);
}

Qwen4::GrWeights Qwen4::load_gr(int il, const char* prefix, bool need_inject) {
    auto tname = [&](const char* suf) { return std::string(prefix) + suf; };
    auto get_t = [&](const char* suf) -> const TensorInfo* {
        const std::string s = tname(suf);
        return il >= 0 ? tensor(il, s.c_str()) : gg_->find(s);
    };
    auto full_name = [&](const char* suf) {
        const std::string s = tname(suf);
        return il >= 0 ? blk(il, s.c_str()) : s;
    };
    const Want dense_mat = dense_type_ ? kGuessMat : kAnyMat;
    GrWeights w{};
    const Want hc_want = hc_fp8_active() ? kHcFp8 : dense_mat;
    w.norm = load_hc_norm(get_t("_norm.weight"), full_name("_norm.weight"));
    if (need_inject && get_t("_down_inject.weight")) {
        w.down_inject = upload(get_t("_down_inject.weight"), full_name("_down_inject.weight"),
                               hc_dim_, hc_lr_ + hc_, hc_want);
    } else {
        w.down = upload(get_t("_down.weight"), full_name("_down.weight"), hc_dim_, hc_lr_, hc_want);
        if (need_inject)
            w.inject = upload(get_t("_inject.weight"), full_name("_inject.weight"), hc_dim_, hc_, hc_want);
    }
    w.up = upload(get_t("_up.weight"), full_name("_up.weight"), hc_lr_, hc_dim_, hc_want);
    return w;
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    const Want dense_mat = dense_type_ ? kGuessMat : kAnyMat;
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    auto dmat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, dense_mat); };

    B.hc_attn = load_gr(il, "hc_attn", true);
    B.hc_ffn = load_gr(il, "hc_ffn", true);
    B.gdn = rec_layers_[(size_t) il];
    B.has_ple = has_ple_ && il == ple_layer_;
    B.idx_block = B.gdn ? 0 : compress_ratios_[(size_t) il];

    L.fixed = B.gdn || kv_ring() == 0 || hk_layer(B);   // (the block cache serves a cut cache's attention layer in a graph)

    if (B.has_ple) {
        B.ple_key = mat("ple_key.weight", ple_dim_, hc_dim_);
        B.ple_value = mat("ple_value.weight", ple_dim_, n_embd_);
        B.ple_norm_key = load_hc_norm(tensor(il, "ple_norm_key.weight"), blk(il, "ple_norm_key.weight"));
        B.ple_norm_query = load_hc_norm(tensor(il, "ple_norm_query.weight"), blk(il, "ple_norm_query.weight"));
        B.ple_norm_conv = load_hc_norm(tensor(il, "ple_norm_conv.weight"), blk(il, "ple_norm_conv.weight"));
        B.ple_conv1d = f32("ple_conv1d.weight", ple_conv_k_, hc_dim_);
        ple_extra_off_ = extra_bytes_;
        extra_bytes_ += (size_t) (ple_ngram_ - 1) * sizeof(int32_t);
    }

    if (B.gdn) {
        if (tensor(il, "attn_qkv_gate.weight")) {
            B.wqkv_gate = dmat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
        } else {
            B.wqkv = dmat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = dmat("attn_gate.weight", n_embd_, d_inner_);
        }
        if (tensor(il, "ssm_beta_alpha.weight")) {
            B.beta_alpha = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
        } else {
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = dmat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
        n_gdn_slots_ += (loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : 1;
    } else {
        B.wq = dmat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = dmat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = dmat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = dmat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        const int passes = (loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : 1;
        // Under --basinkv-qsa, keep the trained QSA indexer resident on trunk attention layers (il < n_layer_) only;
        // exclude the MTP draft block (blk.40) so it does not spend indexer weight/pool VRAM.
        if (B.idx_block > 0 && (!basinkv_on() || (basinkv_qsa_on() && il < n_layer_))) {
            B.idx_q_proj = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_k_proj = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
            B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
            for (int p = 0; p < passes; ++p) {
                slots_[(size_t) slot_of(il, p)].extra_off = extra_bytes_;
                extra_bytes_ += (size_t) (B.idx_block - 1) * (size_t) idx_dim_ * sizeof(float);
            }
            ++n_qsa_;
            n_qsa_slots_ += passes;
        }
        ++n_attn_;
        n_attn_slots_ += passes;
    }

    load_moe(il);
#if defined(STRATA_GPU_METAL)
    // Metal's q4_shexp_gate_mul reads sh_gate_inp directly as FP32.
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
#else
    B.sh_gate_inp = upload(tensor(il, "ffn_gate_inp_shexp.weight"), blk(il, "ffn_gate_inp_shexp.weight"),
                           n_embd_, 1, kExactBF16);
#endif

    if (il == n_layer_ - 1) {
        out_hc_ = load_gr(-1, "output_hc", false);
    }
}

void Qwen4::validate_draft_head_options() {
    draft_vocab_file_.clear();
    draft_vocab_ids_.clear();
    draft_head_q4_ = false;

    const char* env_vf = std::getenv("STRATA_QWEN4_DRAFT_VOCAB_FILE");
    draft_vocab_file_ = !opt_.draft_vocab_file.empty() ? opt_.draft_vocab_file : (env_vf && *env_vf ? env_vf : "");

    bool env_q4_on = false;
    if (const char* env_q4 = std::getenv("STRATA_QWEN4_DRAFT_HEAD_Q4"); env_q4 && *env_q4) {
        if (std::strcmp(env_q4, "1") == 0) env_q4_on = true;
        else if (std::strcmp(env_q4, "0") == 0) env_q4_on = false;
        else throw std::runtime_error(std::string("qwen4: STRATA_QWEN4_DRAFT_HEAD_Q4=") + env_q4 + " (expected 0 or 1)");
    }
    draft_head_q4_ = opt_.draft_head_q4 || env_q4_on;

    bool h2_on = false;
#if !defined(STRATA_GPU_METAL)
    if (const char* env_h2 = std::getenv("STRATA_QWEN4_DRAFT_HEAD2"); env_h2 && env_h2[0] == '1') h2_on = true;
#endif
    const char* env_dv = std::getenv("STRATA_POLY_DF2_VOCAB");
    const bool df2_vocab_env_on = (env_dv && *env_dv);

    if (!draft_vocab_file_.empty() && opt_.draft_vocab >= 0)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with --draft-vocab");
    if (!draft_vocab_file_.empty() && df2_vocab_env_on)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with STRATA_POLY_DF2_VOCAB");
    if (draft_head_q4_ && h2_on)
        throw std::runtime_error(
            "qwen4: --draft-head-q4 / STRATA_QWEN4_DRAFT_HEAD_Q4=1 cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1");
    if (!draft_vocab_file_.empty() && h2_on)
        throw std::runtime_error(
            "qwen4: --draft-vocab-file / STRATA_QWEN4_DRAFT_VOCAB_FILE cannot be combined with STRATA_QWEN4_DRAFT_HEAD2=1");

#if defined(STRATA_GPU_METAL)
    if (draft_head_q4_)
        throw std::runtime_error("qwen4: --draft-head-q4 / STRATA_QWEN4_DRAFT_HEAD_Q4=1 is supported on CUDA, HIP and SYCL only");
#endif

    if (!draft_vocab_file_.empty()) {
        std::string err;
        if (!load_draft_vocab_file(draft_vocab_file_, n_vocab_, draft_vocab_ids_, err))
            throw std::runtime_error("qwen4: " + err);
    }
}

void Qwen4::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, dense_type_ ? kGuessMat : kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = load_hc_norm(tensor(n_layer_, "nextn.hnorm.weight"), blk(n_layer_, "nextn.hnorm.weight"));
    d_hc_head_ = load_gr(n_layer_, "nextn.hc_head", false);
#if !defined(STRATA_GPU_METAL)
    // Pass 1 only (output_.p is populated after dense_ allocation). Only build an MTP draft head when the embedded
    // or standalone-GGUF MTP block is loaded (including --batch/--layer-split fallback when DFlash2 is disabled).
    const bool mtp_active = draft_ && opt_.draft && opt_.window != 1;
    if (mtp_active && output_.p && (draft_head_q4_ || !draft_vocab_ids_.empty())) {
        const int64_t n_rows = !draft_vocab_ids_.empty() ? (int64_t) draft_vocab_ids_.size()
                                                         : (int64_t) Engine::draft_rows();
        const size_t orig_row_bytes =
            (output_.type == kTypeF32)                              ? ((size_t) n_embd_ * 4u)
            : (output_.type == kTypeF16 || output_.type == kTypeBF16) ? ((size_t) n_embd_ * 2u)
                                                                    : kernels::native_mmvq_weight_bytes((int) output_.type, n_embd_, 1);
        if (!draft_vocab_ids_.empty()) {
            const size_t dv_bytes = draft_vocab_ids_.size() * sizeof(int32_t);
            mtp_dvocab_ = (int32_t*) dmalloc(dv_bytes, "MTP curated draft vocab");
            h2d(mtp_dvocab_, draft_vocab_ids_.data(), dv_bytes);
        }
        if (draft_head_q4_) {
            if (!q4_draft_head_type_supported(output_.type))
                throw std::runtime_error("qwen4: --draft-head-q4 does not support output.weight GGUF type " +
                                         std::to_string(output_.type));
            const int align = q4_draft_head_type_align(output_.type);
            if ((n_embd_ % align) != 0)
                throw std::runtime_error("qwen4: --draft-head-q4 requires n_embd divisible by " +
                                         std::to_string(align));
            const size_t q4_bytes = q4_draft_head_bytes(n_embd_, n_rows);
            const int q4_cols = (batch_mtp_enabled() && opt_.batch > 0) ? std::min(8, opt_.batch + 1) : 1;
            mtp_head_q4_ = dmalloc(q4_bytes, "MTP Q4_0 draft head");
            mtp_head_q4_act_ = dmalloc(q4_draft_head_act_bytes(n_embd_, q4_cols), "MTP Q4_0 draft head scratch");
            q4_draft_head_pack(output_.p, output_.type, n_embd_, n_vocab_, mtp_dvocab_, n_rows, mtp_head_q4_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "MTP Q4_0 draft head pack");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: qwen4: MTP Q4_0 draft head (%d/%d rows%s, %.1f MiB vs %.1f MiB native; "
                         "target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, mtp_dvocab_ ? ", curated vocab" : "",
                         (double) q4_bytes / 1048576.0, (double) ((size_t) n_rows * orig_row_bytes) / 1048576.0);
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906)
        } else if (q4_draft_head_indexed_supported(output_.type)) {
            mtp_head_rows_ = (int)n_rows;
            std::fprintf(stderr, "strata-poly: qwen4: MTP curated draft vocab (%d/%d rows, zero-copy indexed, "
                                 "%.2f MiB index; target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, n_rows * sizeof(int32_t) / 1048576.0);
#endif
        } else {
            if (output_.type != kTypeF32 && output_.type != kTypeBF16 &&
                !kernels::native_mmvq_supported((int) output_.type))
                throw std::runtime_error("qwen4: --draft-vocab-file unsupported output.weight GGUF type " +
                                         std::to_string(output_.type));
            const size_t sub_bytes = (size_t) n_rows * orig_row_bytes;
            mtp_head_sub_ = dmalloc(sub_bytes, "MTP curated draft head");
            q4_draft_head_gather_rows(output_.p, (int64_t) orig_row_bytes, mtp_dvocab_, n_rows, mtp_head_sub_, st_);
            ck(cudaStreamSynchronize(cs(st_)), "MTP curated draft head gather");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: qwen4: MTP curated draft head (%d/%d rows, %.1f MiB; target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, (double) sub_bytes / 1048576.0);
        }
        return;
    }
#endif
#if defined(STRATA_GPU_METAL)
    // --draft-vocab-file: the MTP head reads output_'s rows in place through an index (no copy of the rows).
    const bool mtp_on = draft_ && opt_.draft && opt_.window != 1;
    if (mtp_on && output_.p && !draft_vocab_ids_.empty()) {
        if (output_.type == kTypeF32 || output_.type == kTypeF16 || output_.type == kTypeBF16 ||
            !kernels::native_mmvq_supported((int) output_.type))
            throw std::runtime_error("qwen4: --draft-vocab-file on Metal does not support output.weight GGUF type " +
                                     std::to_string(output_.type));
        const size_t dv_bytes = draft_vocab_ids_.size() * sizeof(int32_t);
        mtp_dvocab_ = (int32_t*) dmalloc(dv_bytes, "MTP curated draft vocab");
        h2d(mtp_dvocab_, draft_vocab_ids_.data(), dv_bytes);
        mtp_head_rows_ = (int) draft_vocab_ids_.size();
        std::fprintf(stderr,
                     "strata-poly: qwen4: MTP curated draft vocab (%d/%d rows, read in place, %.2f MiB index; "
                     "target output.weight untouched)\n",
                     mtp_head_rows_, n_vocab_, (double) dv_bytes / 1048576.0);
    }
#endif
#if !defined(STRATA_GPU_METAL)
    // STRATA_QWEN4_DRAFT_HEAD2=1 (opt-in): the block's guesses from a 2-bit copy of the whole output matrix
    // (pick_guess()), every token of the vocabulary where the head's own product takes the first 131,072
    // (guess_vocab()), in less time: a guess outside them has no chance, and in French, Dutch or Russian prose 13 to 66%
    // of the tokens are.  It costs 152 MiB of VRAM, which English text, nearly all below 131,072, gets nothing for.
    const char* h2 = std::getenv("STRATA_QWEN4_DRAFT_HEAD2");
#if defined(STRATA_USE_HIP)
    // On HIP, enabled by default for Q6_K output head (opt-out via =0) unless another draft head is requested.
    const bool h2_use = (h2 ? (h2[0] == '1' || std::strcmp(h2, "full") == 0)
                            : (!draft_head_q4_ && draft_vocab_ids_.empty() && !draft_head_screen_enabled()));
#else
    const bool h2_use = (h2 && h2[0] == '1');
#endif
    // (not with --no-draft, --window 1 or an active DFlash2 drafter: the block does not guess solo then)
    const bool ext_df2_active = !opt_.draft_model.empty() && !dg_ && !split_ && (opt_.batch == 0 || hybrid_df2_enabled());
    if (h2_use && draft_ && opt_.draft && opt_.window != 1 && !ext_df2_active && output_.p &&
        output_.type == 14u /* Q6_K */ && output_.n_in == 2048) {
#if defined(STRATA_USE_HIP)
        // Default to Engine::draft_rows() (131,072 -> 80 MiB, ~0.57 ms) unless explicitly requested full vocab.
        head2_rows_ = opt_.draft_vocab > 0 ? std::min(opt_.draft_vocab, n_vocab_)
                                           : (h2 && std::strcmp(h2, "full") == 0 ? n_vocab_ : Engine::draft_rows());
#else
        head2_rows_ = opt_.draft_vocab > 0 ? std::min(opt_.draft_vocab, n_vocab_) : n_vocab_;
#endif
        head2_ = dmalloc(q4_head2_bytes(head2_rows_), "the draft head's 2-bit copy");
        head2_scratch_ = dmalloc(q4_head2_scratch_bytes(head2_rows_, 8), "scratch");
        q4_head2_pack(output_.p, output_.n_in, head2_rows_, head2_, st_);
        ck(cudaStreamSynchronize(cs(st_)), "the draft head's 2-bit copy");
        std::fprintf(stderr,
                     "strata-poly: qwen4: the draft block's guesses from a 2-bit copy of the output matrix (%d rows, "
                     "%.0f MiB)\n",
                     head2_rows_, q4_head2_bytes(head2_rows_) / 1048576.0);
    }
#endif
#if !defined(STRATA_GPU_METAL)
    // Universal 2-bit shortlist draft head (--draft-screen / STRATA_POLY_DRAFT_SCREEN=1):
    // builds ONE shared table reused by MTP, DMTP, and DFlash2 (0 duplicate 151.6 MiB allocation).
    if (mtp_active && output_.p && !draft_head_q4_ && !head2_ && draft_head_screen_enabled() &&
        draft_head_screen_supported(output_.type, n_embd_)) {
        const int64_t n_rows = !draft_vocab_ids_.empty()
                                   ? (int64_t) draft_vocab_ids_.size()
                                   : (opt_.draft_vocab > 0 ? (int64_t) std::min(opt_.draft_vocab, n_vocab_)
                                                           : (int64_t) n_vocab_);
        if (ensure_shared_draft_screen(n_rows)) {
            const size_t sc_bytes = std::max(draft_head_screen_top1_scratch_bytes(shared_screen_rows_),
                                             draft_head_screen_topk_scratch_bytes(shared_screen_rows_, 1));
            mtp_screen_scratch_ = dmalloc(sc_bytes, "MTP draft screen scratch");
            mtp_top_val_ = (float*) dmalloc(16 * sizeof(float), "MTP draft screen top_val");
            mtp_top_tok_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "MTP draft screen top_tok");
            mtp_screen_active_ = true;
            std::fprintf(stderr,
                         "strata-poly: qwen4: MTP 2-bit shortlist draft head active (rows=%lld/%d, type=%u, "
                         "table=%.1f MiB shared)\n",
                         (long long) shared_screen_rows_, n_vocab_, output_.type,
                         (double) draft_head_screen_bytes(n_embd_, shared_screen_rows_) / 1048576.0);
        }
    }
#endif
}

// Shared by CUDA/HIP and the Metal test-host build: the hc_fp8/q8_planes
// branches stay CUDA/HIP-only (their headers are not included on Metal).
bool Qwen4::mat_uses_q8_1(const Dev& d, int n) const noexcept {
    if (!d.p || d.type == kTypeF32 || d.type == kTypeBF16) return false;
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
    if (d.type == hc_fp8::kTypeHcFp8) return false;
    if (d.type == prefill_q8::kTypeQ8Planes) {
        return !(dense_tc_ && !recording_ && dense_tc_->supported((int) d.type, d.n_in, d.n_out, n));
    }
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (n >= ((int) d.type == 8 && hip_q8_gemv_enabled() ? 17 : 12) &&
        !prompt_lent_ && !work_lent_ && mqx_ &&
        hip_f16_wmma_dense_takes((int) d.type, d.n_out, d.n_in)) {
        return false;
    }
#endif
    return !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::pick_guess(Likeliest* out) {
    if (!mtp_dvocab_) return false;
    likeliest(logits_, mtp_head_rows_, out, st_);
    likeliest_remap_ids(out, 1, mtp_dvocab_, mtp_head_rows_, st_);
    return true;
}
#else
bool Qwen4::ensure_shared_draft_screen(int64_t n_rows) {
    if (!output_.p || n_rows <= 0 || !draft_head_screen_supported(output_.type, n_embd_)) return false;
    if (shared_screen_table_ && shared_screen_rows_ == n_rows) return true;
    if (shared_screen_table_) return false;   // already packed for a different row count
    const size_t tbl_bytes = draft_head_screen_bytes(n_embd_, n_rows);
    const size_t dv_bytes = draft_vocab_ids_.empty() ? 0u : (draft_vocab_ids_.size() * sizeof(int32_t));
    sync_st("draft screen check");
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        if (free_b < tbl_bytes + dv_bytes + (size_t(256) << 20)) {
            std::fprintf(stderr,
                         "strata-poly: qwen4: shared DraftHeadScreen needs %.1f MiB (+256 MiB margin), only %.1f MiB "
                         "free; falling back to native head\n",
                         double(tbl_bytes + dv_bytes) / 1048576.0, double(free_b) / 1048576.0);
            return false;
        }
    } else {
        (void) cudaGetLastError();
    }
    if (dv_bytes > 0) {
        shared_screen_dvocab_ = (int32_t*) dmalloc(dv_bytes, "shared draft screen vocab");
        h2d(shared_screen_dvocab_, draft_vocab_ids_.data(), dv_bytes);
    }
    shared_screen_table_ = dmalloc(tbl_bytes, "shared 2-bit draft head screen");
    draft_head_screen_pack(output_.p, output_.type, n_embd_, n_vocab_, shared_screen_dvocab_, n_rows,
                           shared_screen_table_, st_);
    sync_st("shared draft screen pack");
    shared_screen_rows_ = n_rows;
    pre_alloc_screen_bytes_ = tbl_bytes + dv_bytes;
    return true;
}

void Qwen4::ensure_mtp_leviathan_scratch() {
    if (!d_mtp_q_ids_) {
        d_mtp_q_ids_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "MTP Leviathan q_ids");
        d_mtp_q_p_ = (float*) dmalloc(16 * sizeof(float), "MTP Leviathan q_p");
        h_mtp_q_ids_ = (int32_t*) hmalloc(16 * sizeof(int32_t), "MTP Leviathan host q_ids");
        h_mtp_q_p_ = (float*) hmalloc(16 * sizeof(float), "MTP Leviathan host q_p");
    }
    if (!mtp_screen_active_ && !mtp_topk_scratch_) {
        mtp_topk_scratch_ = dmalloc(q4_mtp_logits_topk16_scratch_bytes(), "MTP Leviathan topk scratch");
    }
}
bool Qwen4::pick_guess(Likeliest* out) {
    mtp_drew_stochastic_ = false;
    const auto& dctx = dflash2_draw_context();
    const bool want_stoch = (dctx.temperature > 0.0f);
    if (mtp_screen_active_ && shared_screen_table_) {
        if (want_stoch) {
            ensure_mtp_leviathan_scratch();
            draft_head_screen_topk(shared_screen_table_, output_.p, output_.type, xq_, xn_, n_embd_,
                                   shared_screen_rows_, 1, 16, output_.scale, shared_screen_dvocab_,
                                   mtp_screen_scratch_, mtp_top_val_, mtp_top_tok_, st_);
            draft_head_screen_sample_topk16(mtp_top_val_, mtp_top_tok_, 16, dctx.temperature, dctx.seed,
                                            dctx.counter + (uint64_t) mtp_draw_slot_, &out->token, &out->prob,
                                            d_mtp_q_ids_, d_mtp_q_p_, st_);
            ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "mtp q_ids d2h");
            ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "mtp q_p d2h");
            mtp_drew_stochastic_ = true;
            return true;
        }
        draft_head_screen_top1(shared_screen_table_, output_.p, output_.type, xq_, xn_, n_embd_, shared_screen_rows_,
                               output_.scale, shared_screen_dvocab_, mtp_screen_scratch_, &out->token, nullptr,
                               &out->prob, st_);
        return true;
    }
    if (head2_) {
        q4_head2_pick(head2_, output_.p, xn_, head2_rows_, head2_scratch_, out, st_);
        return true;
    }
    if (want_stoch) {
        ensure_mtp_leviathan_scratch();
        const int64_t nrows = mtp_logits_rows_ > 0 ? mtp_logits_rows_ : (int64_t) Engine::draft_rows();
        q4_mtp_logits_topk16_sample(logits_, mtp_dvocab_, nrows, dctx.temperature, dctx.seed,
                                    dctx.counter + (uint64_t) mtp_draw_slot_, mtp_topk_scratch_, out, d_mtp_q_ids_,
                                    d_mtp_q_p_, st_);
        ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "mtp q_ids d2h");
        ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "mtp q_p d2h");
        mtp_drew_stochastic_ = true;
        return true;
    }
    if (mtp_dvocab_) {
        q4_likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
        return true;
    }
    return false;
}

void Qwen4::on_draft_picked(int i) {
    if (!mtp_drew_stochastic_) return;
    mtp_drew_stochastic_ = false;
    if (i < 0 || i >= DFlash2Drafter::kMaxDrafts || !h_mtp_q_ids_ || !h_mtp_q_p_) return;
    auto& dctx = dflash2_draw_context();
    std::memcpy(dctx.q_ids + (size_t) i * 16u, h_mtp_q_ids_, 16u * sizeof(int32_t));
    std::memcpy(dctx.q_p + (size_t) i * 16u, h_mtp_q_p_, 16u * sizeof(float));
    dctx.n_drafts = std::max(dctx.n_drafts, i + 1);
    dctx.top_k = 16;
    dctx.valid = true;
}


void Qwen4::repack_q8_planes() {
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!prefill_q8::q8_planes_enabled()) return;
    auto ok_mat = [](const Dev& d) {
        return d.p != nullptr && d.type == 8u /* Q8_0 */ && d.n_in >= 256 && (d.n_in % 256) == 0 && d.n_out >= 32 &&
               (d.n_out % 32) == 0;
    };
    std::vector<Dev*> targets;
    targets.reserve((size_t) n_layer_ * 6u);
    for (int il = 0; il < n_layer_; ++il) {
        if (!runs(il)) continue;
        Block& B = blocks_[(size_t) il];
        Layer& L = layers_[(size_t) il];
        if (B.gdn) {
            if (B.wqkv_gate.p) {
                if (ok_mat(B.wqkv_gate)) {
                    targets.push_back(&B.wqkv_gate);
                    // Only repack beta_alpha when wqkv_gate is also repacked so lin_mixed stays 1-launch fused.
                    if (ok_mat(B.beta_alpha)) targets.push_back(&B.beta_alpha);
                }
            } else if (ok_mat(B.wqkv) && ok_mat(B.wz)) {
                targets.push_back(&B.wqkv);
                targets.push_back(&B.wz);
            }
            if (ok_mat(B.wo)) targets.push_back(&B.wo);
        } else {
            if (ok_mat(B.wq) && ok_mat(B.wk) && ok_mat(B.wv)) {
                targets.push_back(&B.wq);
                targets.push_back(&B.wk);
                targets.push_back(&B.wv);
                if (ok_mat(B.idx_q_proj) && ok_mat(B.idx_k_proj)) {
                    targets.push_back(&B.idx_q_proj);
                    targets.push_back(&B.idx_k_proj);
                }
            }
            if (ok_mat(B.wo)) targets.push_back(&B.wo);
        }
        if (L.moe) {
            if (ok_mat(L.sh_gate) && ok_mat(L.sh_up)) {
                targets.push_back(&L.sh_gate);
                targets.push_back(&L.sh_up);
            }
            if (ok_mat(L.sh_down)) targets.push_back(&L.sh_down);
        }
    }
    if (targets.empty()) return;

    size_t max_bytes = 0;
    size_t total_bytes = 0;
    for (const Dev* d : targets) {
        const size_t b = prefill_q8::q8_planes_bytes(d->n_out, d->n_in);
        max_bytes = std::max(max_bytes, b);
        total_bytes += b;
    }
    sync_st("q8_planes repack prep");
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, max_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr,
                     "strata-poly: qwen4: q8_planes repack skipped (could not allocate %.1f MiB temp scratch)\n",
                     (double) max_bytes / 1048576.0);
        return;
    }
    size_t repacked = 0;
    for (Dev* d : targets) {
        if (prefill_q8::repack_q8_0_to_planes_inplace(d->p, d->n_out, d->n_in, tmp, max_bytes, st_)) {
            d->type = prefill_q8::kTypeQ8Planes;
            ++repacked;
        }
    }
    sync_st("q8_planes repack done");
    cudaFree(tmp);
    prefill_q8::warm_mmvq();
    if (repacked > 0) {
        std::fprintf(stderr,
                     "strata-poly: qwen4: repacked %zu Q8_0 dense tensors -> q8_planes in-place (%.1f MiB weights, "
                     "0 MiB extra VRAM)\n",
                     repacked, (double) total_bytes / 1048576.0);
    }
#endif
}

void Qwen4::prepare_lm_head() {
    repack_q8_planes();
#if !defined(STRATA_GPU_SYCL)
    if (!q4_lm_head_sm120_enabled() || !output_.p || output_.scale != 1.0f) return;
    if (output_.n_in <= 0 || output_.n_out <= 0 || (output_.n_in & 255) != 0) return;
    const int t = (int) output_.type;
#if defined(STRATA_USE_HIP)
    // On AMD RDNA HIP, auto-mode only activates for Q6_K and Q8_0 where the 4-bit bit-plane is strictly smaller
    // and 1.18x-2.71x faster than raw MMVQ (explicit STRATA_POLY_LM_HEAD_SM120=1 still allows Q4_K/Q5_K).
    const char* lm_env = std::getenv("STRATA_POLY_LM_HEAD_SM120");
    if ((!lm_env || lm_env[0] != '1') && t != 14 && t != 8) return;
#endif
    const size_t est = q4_lm_head_sm120_estimate_bytes(t, output_.n_in, output_.n_out);
    if (est == 0) return;
    sync_st("lm head sm120");
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
    constexpr size_t kGuardBytes = size_t(512) << 20;
    if (free_b < est + kGuardBytes) {
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_POLY_LM_HEAD_SM120=1 skipped (need %.0f MiB + 512 MiB guard, %.0f MiB free)\n",
                     est / 1048576.0, free_b / 1048576.0);
        return;
    }
    lm_head_sm120_ = q4_lm_head_sm120_create(t, output_.p, output_.n_in, output_.n_out);
    if (lm_head_sm120_) {
        std::fprintf(stderr,
                     "strata-poly: qwen4: STRATA_POLY_LM_HEAD_SM120=1 active (type=%d, %dx%d, %.1f MiB bit-plane)\n",
                     t, output_.n_out, output_.n_in, q4_lm_head_sm120_bytes(lm_head_sm120_) / 1048576.0);
    }
#endif
}

bool Qwen4::try_bitplane_picks(const float* h, int rows, Likeliest* out) {
#if !defined(STRATA_GPU_SYCL)
    if (!lm_head_sm120_ || !h || !out || rows < 1 || rows > 16 || opt_.dump || output_.scale != 1.0f)
        return false;
    kernels::native_quantize_q8_1(h, xq_, output_.n_in, rows, st_);
    return q4_lm_head_sm120_pick_likeliest(lm_head_sm120_, xq_, rows, out, st_);
#else
    (void) h; (void) rows; (void) out;
    return false;
#endif
}
#endif

bool Qwen4::load_dmtp_drafter(const std::string& dir) {
    if (!opt_.draft || opt_.window <= 1) return false;
    if (split_ || opt_.batch > 0) {
        std::fprintf(stderr, "strata-poly: DMTP drafter disabled (%s)\n",
                     split_ ? "--layer-split is active" : "--batch > 0 is active");
        return false;
    }
    if (!draft_) {
        throw std::runtime_error(
            "--dmtp / STRATA_POLY_DMTP_DIR requires native Qwen4 MTP (embedded blk.40 or --draft-model mtp-*.gguf)");
    }
    ck(cudaStreamSynchronize(cs(st_)), "dmtp load sync");

    DmtpDrafter::LoadOptions opts;
    opts.weights = opt_.dmtp_weights.empty()
                       ? DmtpWeightFormat::kAuto
                       : DmtpDrafter::parse_weight_format(opt_.dmtp_weights.c_str(), DmtpWeightFormat::kAuto);
    if (const char* ew = std::getenv("STRATA_POLY_DMTP_WEIGHTS"); ew && *ew) {
        opts.weights = DmtpDrafter::parse_weight_format(ew, opts.weights);
    }
    opts.full_window = opt_.dmtp_full_window;
    if (const char* fw = std::getenv("STRATA_POLY_DMTP_FULL_WINDOW"); fw && *fw) {
        if (std::strcmp(fw, "auto") == 0) opts.full_window = -1;
        else opts.full_window = std::atoi(fw);
    }
    if (const char* kv = std::getenv("STRATA_POLY_DMTP_L4_KV"); kv && *kv) {
        if (std::strcmp(kv, "q8") == 0 || std::strcmp(kv, "q8_0") == 0 || std::strcmp(kv, "1") == 0) opts.l4_kv_q8 = 1;
        else if (std::strcmp(kv, "f16") == 0 || std::strcmp(kv, "fp16") == 0 || std::strcmp(kv, "0") == 0) opts.l4_kv_q8 = 0;
        else opts.l4_kv_q8 = -1;
    }
    if (const char* cb = std::getenv("STRATA_POLY_DMTP_CB_Q4"); cb && cb[0] == '1') opts.codebook_q4 = true;
    opts.head_q4 = draft_head_q4_;
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
    const bool want_dmtp_screen =
        !draft_head_q4_ && draft_head_screen_enabled() && draft_head_screen_supported(output_.type, n_embd_);
    opts.head_screen = want_dmtp_screen;
#else
    const bool want_dmtp_screen = false;
#endif
    opts.max_context = (int) opt_.max_context;
    // Strict geometry validation only — NO hardcoded model-name check so fine-tunes/Unbound/GSQ-RCO GGUFs all work
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.target_hc = hc_;

    auto d = std::make_unique<DmtpDrafter>();
    std::string err;
    if (!d->load(dir, device_, err, opts))
        throw std::runtime_error("failed to load DMTP drafter (" + dir + "): " + err);

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err))
        throw std::runtime_error("failed to bind DMTP embeddings: " + err);

    int64_t bind_rows = n_vocab_;
    int64_t active_rows = n_vocab_;
    if (!draft_vocab_ids_.empty()) {
        bind_rows = n_vocab_;
        active_rows = (int64_t) draft_vocab_ids_.size();
    } else if (const char* dv = std::getenv("STRATA_POLY_DMTP_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = active_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = active_rows = opt_.draft_vocab;
    } else if (opt_.draft_vocab < 0) {
        bind_rows = active_rows = want_dmtp_screen ? (int64_t) n_vocab_ : (int64_t) Engine::draft_rows();
    }
    const void* shared_tbl = nullptr;
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_GPU_METAL)
    if (want_dmtp_screen && draft_vocab_ids_.empty()) {
        if (ensure_shared_draft_screen(active_rows)) shared_tbl = shared_screen_table_;
    }
#endif
    if (!d->bind_head(output_.p, output_.type, bind_rows, draft_vocab_ids_, err, output_.scale, shared_tbl))
        throw std::runtime_error("failed to bind DMTP LM head: " + err);

    d_dmtp_h_mtp_ = (float*) dmalloc((size_t) n_embd_ * sizeof(float), "DMTP h_mtp");
    d_dmtp_t1_ = (Likeliest*) dmalloc(sizeof(Likeliest), "DMTP T1");
    d->set_draft_sources(&d_dmtp_t1_->token, &d_dmtp_t1_->prob, d_dmtp_h_mtp_);

    opt_.window = std::min(opt_.window, d->block_size());
#if !defined(STRATA_GPU_SYCL)
    if (tree_force_ && ro_verify_supported() && !basinkv_on() && kv_ring() == 0 && d->block_size() >= 4 &&
        opt_.window >= 4 && opt_.window <= 8) {
        d->set_tree_mode(true, tree_temp_, tree_decay_, tree_width_);
    }
#endif
    if (!d->prepare(err))
        throw std::runtime_error("failed to prepare DMTP graphs: " + err);

    dmtp_early_commit_ = false;
    {
        const char* ec = std::getenv("STRATA_POLY_DMTP_EARLY_COMMIT");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        const bool want_ec = !(ec && ec[0] == '0');
#else
        const bool want_ec = ec && ec[0] == '1';
#endif
        if (want_ec) {
            std::string werr;
            if (d->warm_commit(werr)) {
                dmtp_early_commit_ = true;
            } else {
                std::fprintf(stderr,
                             "strata-poly: DMTP early commit warm failed (%s); falling back to post-window commit\n",
                             werr.c_str());
            }
        }
    }

    dmtp_next_tap_slot_.assign((size_t) n_layer_, -1);
    dmtp_l39_slot_ = -1;
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int tap_l = taps[(size_t) s];
        if (tap_l + 1 < n_layer_ && tap_l + 1 >= 0) dmtp_next_tap_slot_[(size_t) (tap_l + 1)] = s;
        else if (tap_l + 1 == n_layer_) dmtp_l39_slot_ = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    d_dmtp_backup_ =
        (float*) dmalloc((size_t) DmtpDrafter::kMaxWindowRows * tap_floats * sizeof(float), "DMTP landing backup");
    d_dmtp_bf16_stage_ =
        (uint16_t*) dmalloc((size_t) kDmtpStageRows * (size_t) n_embd_ * sizeof(uint16_t), "DMTP prompt tap stage");
    d_dmtp_bf16_upload_ =
        (uint16_t*) dmalloc((size_t) kDmtpUploadRows * tap_floats * sizeof(uint16_t), "DMTP prompt upload stage");
    dmtp_ring_cap_ =
        std::max<int64_t>(d->config().sliding_window, std::min<int64_t>(opt_.max_context, d->full_ring_cap()));
    h_dmtp_ring_.clear();

    cudaEvent_t ev1 = nullptr, ev2 = nullptr;
    ck(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming), "ev_dmtp_tap");
    ck(cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming), "ev_mtp_done");
    ev_dmtp_tap_ = ev1;
    ev_mtp_done_ = ev2;
    dmtp_pending_pos0_ = 0;
    dmtp_pending_n_ = 0;
    dmtp_early_pos0_ = 0;
    dmtp_early_n_ = 0;
    dmtp_win_pos0_ = 0;
    dmtp_win_n_ = 0;
    dmtp_row_off_ = 0;
    dmtp_in_replay_ = false;
    dmtp_ring_dirty_ = false;
    dmtp_in_window_out_ = false;
    dmtp_last_anchor_ = -1;
    dmtp_last_offered_ = 0;
    dmtp_conf_adapt_.base = DmtpConfAdapt::kBase0;
    dmtp_conf_adapt_.reset();
    dmtp_conf_cut_mode_ = 1;
    if (opt_.dmtp_conf_cut == 0.f) {
        dmtp_conf_cut_mode_ = 0;
    } else if (opt_.dmtp_conf_cut > 0.f) {
        dmtp_conf_adapt_.base = std::clamp(opt_.dmtp_conf_cut, 0.01f, 1.0f);
        dmtp_conf_adapt_.reset();
    }
    if (const char* cc = std::getenv("STRATA_POLY_DMTP_CONF_CUT"); cc && *cc) {
        if (std::strcmp(cc, "0") == 0 || std::strcmp(cc, "off") == 0 || std::strcmp(cc, "none") == 0) {
            dmtp_conf_cut_mode_ = 0;
        } else if (std::strcmp(cc, "1") == 0 || std::strcmp(cc, "on") == 0 || std::strcmp(cc, "auto") == 0) {
            dmtp_conf_cut_mode_ = 1;
            dmtp_conf_adapt_.base = DmtpConfAdapt::kBase0;
            dmtp_conf_adapt_.reset();
        } else {
            char* end = nullptr;
            const float x = std::strtof(cc, &end);
            if (end != cc && *end == '\0' && std::isfinite(x)) {
                if (x <= 0.f) {
                    dmtp_conf_cut_mode_ = 0;
                } else {
                    dmtp_conf_cut_mode_ = 1;
                    dmtp_conf_adapt_.base = std::clamp(x, 0.01f, 1.0f);
                    dmtp_conf_adapt_.reset();
                }
            }
        }
    }

    std::fprintf(stderr,
                 "strata-poly: DMTP drafter loaded (%s, %d layers, block=%d, taps=%d, slide=%d, l4_win=%d/%s, "
                 "head=%s, head_vocab=%lld/%d%s%s, conf_cut=%s%.2f, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_format_name(), d->config().num_layers, d->block_size(), d->n_taps(),
                 d->config().sliding_window, d->full_ring_window(), d->l4_is_q8() ? "q8_0" : "f16",
                 d->head_screen() ? "screen2" : (draft_head_q4_ ? "q4_0" : "native"), (long long) active_rows, n_vocab_,
                 !draft_vocab_ids_.empty() ? " (file)" : "", dmtp_early_commit_ ? ", early_commit=1" : "",
                 dmtp_conf_cut_mode_ ? "" : "off/", dmtp_conf_cut_mode_ ? dmtp_conf_adapt_.base : 0.f,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    pre_alloc_dmtp_bytes_ = d->vram_bytes();
    dmtp_ = std::move(d);

    if (!ro_verify_supported() && opt_.window > kSnapPlaces + 1) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t extra = (size_t) (opt_.window - 1 - kSnapPlaces) * recurrent_floats() * sizeof(float);
            if (free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
        } else {
            (void) cudaGetLastError();
        }
    }
    return true;
}

void Qwen4::load_block_drafter() {
    if (!opt_.draft || opt_.window <= 1) return;
    std::string dmtp_dir = opt_.dmtp_dir;
    if (const char* env_dir = std::getenv("STRATA_POLY_DMTP_DIR"); env_dir && *env_dir) dmtp_dir = env_dir;
    if (!dmtp_dir.empty()) {
        load_dmtp_drafter(dmtp_dir);
        return;
    }
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    const bool want_batch_df2 =
        opt_.batch > 0 && poly_batch_df2_enabled() && !split_ && !next_ && !pass_ && !basinkv_on() && kv_ring() == 0 &&
        !loop_on() && effective_batch_mtp_mode() != BatchMtpMode::kOn;
    if (split_ || (opt_.batch > 0 && !hybrid_df2_enabled() && !want_batch_df2)) {
        std::fprintf(stderr, "strata-poly: DFlash2 drafter disabled (%s)\n",
                     split_ ? "--layer-split is active" : "--batch > 0 is active");
        return;
    }
    batch_df2_on_ = want_batch_df2;
    ck(cudaStreamSynchronize(cs(st_)), "dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;
    opts.head_q4 = draft_head_q4_;
    if (const char* cb = std::getenv("STRATA_POLY_DF2_CB_Q4"); cb && cb[0] == '1') opts.codebook_q4 = true;

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts))
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);

    const uint8_t* te = tok_embd_;
    const uint32_t tt = tok_type_;
    const size_t trow = tok_row_;
    const int ne = n_embd_;
    const int nv = n_vocab_;
    if (!d->bind_host_embed(
            [te, tt, trow, ne, nv](int32_t tok, float* out) {
                if (tok < 0 || tok >= nv) {
                    std::memset(out, 0, (size_t) ne * sizeof(float));
                    return;
                }
                const uint8_t* src = te + (size_t) tok * trow;
                if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                else type_to_floats(tt, src, out, ne);
            },
            err))
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);

    int64_t bind_rows = n_vocab_;
    int64_t active_rows = n_vocab_;
    if (!draft_vocab_ids_.empty()) {
        bind_rows = n_vocab_;
        active_rows = (int64_t) draft_vocab_ids_.size();
    } else if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = active_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = active_rows = opt_.draft_vocab;
    } else if (opt_.draft_vocab < 0) {
#if defined(STRATA_GPU_METAL)
        // Metal DFlash2 shares output_.p zero-copy in-place (+3.1 MiB logits vs 131K) and runs the full
        // vocabulary at matching or lower round latency while avoiding 131K truncation acceptance loss.
        bind_rows = active_rows = n_vocab_;
#else
        const bool df2_want_screen =
            !draft_head_q4_ && draft_head_screen_enabled() && draft_head_screen_supported(output_.type, n_embd_);
        bind_rows = active_rows = df2_want_screen ? (int64_t) n_vocab_ : (int64_t) Engine::draft_rows();
#endif
    }
#if !defined(STRATA_GPU_METAL)
    if (!draft_head_q4_ && draft_head_screen_enabled() && draft_head_screen_supported(output_.type, n_embd_) &&
        draft_vocab_ids_.empty() && ensure_shared_draft_screen(active_rows)) {
        d->set_shared_screen_table(shared_screen_table_);
    }
#endif
    // Without draft_vocab_ids_ or draft_head_q4_, slices output_.p in-place (zero extra head VRAM).
    // With draft_vocab_ids_ and/or draft_head_q4_, gathers/packs selected rows into a separate draft head while
    // leaving target output_.p 100% untouched.
    if (!d->bind_head(output_.p, output_.type, bind_rows, draft_vocab_ids_, err, output_.scale))
        throw std::runtime_error("failed to bind DFlash2 LM head: " + err);

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
#if !defined(STRATA_GPU_SYCL)
    if (tree_force_ && ro_verify_supported() && !basinkv_on() && kv_ring() == 0 && d->block_size() >= 3 &&
        opt_.window >= 3 && opt_.window <= 8) {
        d->set_tree_mode(true, tree_temp_, tree_decay_, tree_width_);
    }
#endif
    if (!d->prepare(d->landing(), err))
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);

    df2_early_commit_ = false;
    {
        const char* ec = std::getenv("STRATA_POLY_DF2_EARLY_COMMIT");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        const bool want_ec = !(ec && ec[0] == '0');
#else
        const bool want_ec = ec && ec[0] == '1';
#endif
        if (want_ec) {
            std::string werr;
            if (d->warm_commit(werr)) {
                df2_early_commit_ = true;
            } else {
                // Warm failed: leave early commit OFF so first window never wedges under lazy CUDA loading (#1734).
                std::fprintf(stderr,
                             "strata-poly: DFlash2 early commit warm failed (%s); falling back to post-window commit\n",
                             werr.c_str());
            }
        }
    }

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    bool can_block_input = !taps.empty();
    for (int s = 0; s < (int) taps.size(); ++s) {
        if (taps[(size_t) s] < 0 || taps[(size_t) s] + 1 >= n_layer_) {
            can_block_input = false;
            break;
        }
    }
    // RadixArk Qwen4-35B-A3B-DFlash2 was trained on post-HC-mix block-input taps (`xn_` at `tap_layer + 1`,
    // matching vLLM/SGLang aux_hidden_state_layers and upstream Strata `tap_plan::Style::BlockInput`).
    // STRATA_POLY_DF2_TAP=output rolls back to legacy post-layer `mean(r_)` output taps.
    df2_tap_block_input_ = can_block_input;
    if (const char* env_tap = std::getenv("STRATA_POLY_DF2_TAP"); env_tap && *env_tap) {
        if (std::strcmp(env_tap, "output") == 0 || std::strcmp(env_tap, "0") == 0) {
            df2_tap_block_input_ = false;
        } else if (std::strcmp(env_tap, "block-input") == 0 || std::strcmp(env_tap, "block_input") == 0 ||
                   std::strcmp(env_tap, "block") == 0 || std::strcmp(env_tap, "1") == 0) {
            df2_tap_block_input_ = can_block_input;
        }
    }
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s] + (df2_tap_block_input_ ? 1 : 0);
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "DFlash2 prompt tap ring");
    d_df2_ring_ = nullptr;
#if defined(STRATA_GPU_METAL)
    const bool df2_zero_blit = [] {
        const char* zb = std::getenv("STRATA_METAL_DF2_ZERO_BLIT");
        if (zb && *zb) return zb[0] == '1';
        return metal_detail::metal_autotune_enabled();
    }();
    if (df2_zero_blit) {
        void* dev_ring = nullptr;
        if (cudaHostGetDevicePointer(&dev_ring, h_df2_ring_, 0) == cudaSuccess && dev_ring) {
            d_df2_ring_ = static_cast<float*>(dev_ring);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "DFlash2 prompt tap stage");
    d_df2_backup_ =
        (float*) dmalloc((size_t) DFlash2Drafter::kMaxRows * tap_floats * sizeof(float), "DFlash2 landing backup");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_early_pos0_ = 0;
    df2_early_n_ = 0;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    df2_row_off_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;
    df2_owner_seq_ = -1;
    df2_synced_pos_ = -1;
    df2_warm_tokens_ = 0;
#if defined(STRATA_GPU_METAL)
    df2_multi_on_ = false;
    df2_landing_owner_ = -1;
    df2_slots_.clear();
    const int env_batch_df2_k = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_DF2_K");
        return (v && *v) ? std::atoi(v) : -1;
    }();
    const bool want_multi_df2 =
        opt_.batch > 0 && !split_ && !next_ && !basinkv_on() && (opt_.batch + 1) <= 16 &&
        (env_batch_df2_k > 0 || (env_batch_df2_k < 0 && (!draft_ || effective_batch_mtp_mode() == BatchMtpMode::kOff)));
    if (want_multi_df2) {
        std::string merr;
        if (d->init_slot_rings(opt_.batch + 1, merr)) {
            d_df2_multi_taps_ = (float*) dmalloc((size_t) kDf2MultiTapRows * tap_floats * sizeof(float),
                                                 "DFlash2 multi-slot taps");
            cudaEvent_t mev = nullptr;
            ck(cudaEventCreateWithFlags(&mev, cudaEventDisableTiming), "ev_df2_multi_tap");
            ev_df2_multi_tap_ = mev;
            df2_slots_.assign((size_t) opt_.batch + 1, Df2SlotState{});
            df2_multi_on_ = true;
        } else {
            std::fprintf(stderr, "strata-poly: DFlash2 multi-slot rings disabled (%s)\n", merr.c_str());
        }
    }
#endif

    std::fprintf(stderr,
                 "strata-poly: DFlash2 drafter loaded (%s, %d layers, block=%d, taps=%d/%s, head=%s, "
                 "head_vocab=%lld/%d%s, causal=%d%s%s%s, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->config().num_layers, d->block_size(), d->n_taps(),
                 df2_tap_block_input_ ? "block-input" : "output",
                 d->head_screen() ? "screen2" : (draft_head_q4_ ? "q4_0" : "native"), (long long) active_rows, n_vocab_,
                 !draft_vocab_ids_.empty() ? " (file)" : "", d->is_causal() ? 1 : 0,
                 df2_early_commit_ ? ", early_commit=1" : "",
                 (opt_.batch > 0 && hybrid_df2_enabled()) ? ", hybrid_batch=1" : "",
#if defined(STRATA_GPU_METAL)
                 df2_multi_on_ ? ", multi_slot=1" : "",
#else
                 "",
#endif
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
    if (!ro_verify_supported() && opt_.window > kSnapPlaces + 1) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (vram_physical_) free_b = sizing_free_bytes(free_b);   // --vram-physical: the card's own free VRAM (NVML)
            const size_t extra = (size_t) (opt_.window - 1 - kSnapPlaces) * recurrent_floats() * sizeof(float);
#if defined(STRATA_GPU_METAL)
            static const int fs_env_val = [] {
                const char* fs_env = std::getenv("STRATA_METAL_FULL_SNAPS");
                if (fs_env != nullptr && *fs_env) return std::strcmp(fs_env, "1") == 0 ? 1 : 0;
                return -1;
            }();
            const bool allow_fs = fs_env_val >= 0 ? (fs_env_val != 0) : metal_detail::hw_topo().is_apple10;
            if (allow_fs && free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
#else
            if (free_b > extra + (size_t(1536) << 20)) full_snaps_ = true;
#endif
        } else {
            (void) cudaGetLastError();
        }
    }
}

size_t Qwen4::recurrent_floats() const {
    size_t n = size_t(n_gdn_slots_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
    if (has_ple_ && runs(ple_layer_)) n += size_t(ple_hist_len_) * (size_t) hc_dim_;
    return n;
}

size_t Qwen4::extra_bytes() const { return extra_bytes_; }

size_t Qwen4::host_extra_bytes() const {
    if (!ple_reader_ || !ple_reader_->is_open() || ple_row_bytes_ == 0) return 0;
    const uint64_t cap = ple_reader_->cache_capacity();
    const size_t entry_bytes = ple_row_bytes_ + sizeof(uint32_t);
    return cap <= (uint64_t) (SIZE_MAX / entry_bytes) ? (size_t) cap * entry_bytes : SIZE_MAX;
}

int Qwen4::widest() const {
    int w = std::max({hc_dim_, d_inner_, n_head_ * head_dim_, 2 * n_embd_});
    if (loop_on()) w = std::max(w, 2 * hc_dim_);
    return w;
}

void Qwen4::upload_loop_adapter() {
    if (!loop_host_ || !loop_on()) return;
    const Qwen4LoopHostWeights& H = *loop_host_;
    auto up_f32 = [&](const std::vector<float>& v, int n_in, int n_out) -> Dev {
        void* p = dmalloc(v.size() * sizeof(float), "loop adapter f32");
        h2d(p, v.data(), v.size() * sizeof(float));
        return Dev{p, kTypeF32, n_in, n_out, 1.0f};
    };
    auto up_bf16 = [&](const std::vector<uint16_t>& v, int n_in, int n_out) -> Dev {
        void* p = dmalloc(v.size() * sizeof(uint16_t), "loop adapter bf16");
        h2d(p, v.data(), v.size() * sizeof(uint16_t));
        return Dev{p, kTypeBF16, n_in, n_out, 1.0f};
    };

    loop_dev_.entry_norm_s = up_f32(H.entry_norm_s, hc_dim_, 1);
    loop_dev_.entry_norm_a = up_f32(H.entry_norm_a, hc_dim_, 1);
    loop_dev_.entry_a = up_bf16(H.entry_a_bf16, 2 * hc_dim_, loop_entry_rank_);
    loop_dev_.entry_b = up_bf16(H.entry_b_bf16, loop_entry_rank_, hc_dim_);

    loop_dev_.mixers.resize(H.mixers.size());
    for (size_t mi = 0; mi < H.mixers.size(); ++mi) {
        loop_dev_.mixers[mi].layer_id = H.mixers[mi].layer_id;
        loop_dev_.mixers[mi].norm = up_f32(H.mixers[mi].norm, hc_dim_, 1);
        loop_dev_.mixers[mi].mix_a = up_bf16(H.mixers[mi].mix_a_bf16, hc_dim_, loop_mixer_rank_);
        loop_dev_.mixers[mi].mix_b = up_bf16(H.mixers[mi].mix_b_bf16, loop_mixer_rank_, hc_dim_);
    }

    loop_dev_.passes.resize(H.passes.size());
    for (size_t pi = 0; pi < H.passes.size(); ++pi) {
        loop_dev_.passes[pi].gs_tanh = up_f32(H.passes[pi].gs_tanh, hc_dim_, 1);
        loop_dev_.passes[pi].gm_eff = up_f32(H.passes[pi].gm_eff, hc_dim_, 1);
        loop_dev_.passes[pi].mixer_gates.resize(H.passes[pi].mixer_gates.size());
        for (size_t mi = 0; mi < H.passes[pi].mixer_gates.size(); ++mi) {
            loop_dev_.passes[pi].mixer_gates[mi].gamma_eff = up_f32(H.passes[pi].mixer_gates[mi].gamma_eff, hc_dim_, 1);
            loop_dev_.passes[pi].mixer_gates[mi].one_plus_dkappa_eff =
                up_f32(H.passes[pi].mixer_gates[mi].one_plus_dkappa_eff, hc_dim_, 1);
        }
    }
    ck(cudaStreamSynchronize(cs(st_)), "upload loop adapter");
    loop_host_.reset();
}

void Qwen4::alloc_caches() {
    const int ring = kv_ring_alloc();
    if (ring > 0 && !axes_)
        std::fprintf(stderr, "strata-poly: Qwen4 KV resident: %d cells in VRAM, %d in pinned RAM\n",
                     ring, opt_.max_context);
    if (opt_.kv_format == KvFmt::kQ8_0 && !axes_) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: Qwen4 q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
    if (opt_.kv_format == KvFmt::kQ4_0 && !axes_) {
        const size_t q4_row_bytes = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        std::fprintf(stderr, "strata-poly: Qwen4 q4_0 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * q4_row_bytes,
                     q4_row_bytes, q4_row_bytes);
    }
    if (nvfp4_kv() && !axes_) {
        const size_t r = nvfp4_row_bytes();
        std::fprintf(stderr, "strata-poly: Qwen4 nvfp4 KV cache: %zu bytes a row (%zu K + %zu V)\n", 2 * r, r, r);
    }

    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t nvfp4_row = nvfp4_kv() ? nvfp4_row_bytes() : 0;

    int8_t* codes = nullptr;
    uint16_t* scales = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (opt_.kv_format == KvFmt::kQ8_0 && ring == 0) {
        int attn_n = 0;
        for (const CacheSlot& S : slots_) attn_n += runs(S.il) && !blocks_[(size_t) S.il].gdn;
        kv_rs_ = size_t(attn_n) * 2 * width;
        if (kv_rs_) {
            codes = (int8_t*) kv_alloc(kv_rs_, 1);
            scales = (uint16_t*) kv_alloc(kv_rs_ / 32 * sizeof(uint16_t), 1);
        }
    }
#endif

    float* st = state_;
    int basin_idx = 0;
    // Layers scored by the model's own QSA indexer never read BasinKV's block summary, so the summary
    // is skipped for a *prefix* of the basin layer range. Track whether that prefix property holds.
    int32_t n_basin_qsa = 0;
    int     seg_attn_idx = 0;
    bool    basin_qsa_prefix = true;
    for (size_t si = 0; si < slots_.size(); ++si) {
        CacheSlot& S = slots_[si];
        Block& B = blocks_[(size_t) S.il];
        S.seg_idx = -1;
        if (!runs(S.il)) continue;
        DraftAllocGuard draft_guard(alloc_for_draft_, S.il == n_layer_);
        if (S.pass == 0 && B.has_ple) {
            B.ple_hist = st;
            st += ple_n;
        }
        if (B.gdn) {
            S.past = st;
            st += past_n;
            S.s = st;
            st += s_n;
        } else if (basinkv_on()) {
            S.basin_layer = basin_idx++;
            // --basinkv-qsa: keep the trunk QSA indexer's raw ring and pooled block keys resident across full context.
            // Excludes the MTP draft block (S.il == n_layer_), which uses BasinKV's lightweight Quest/Sphere lookahead.
            if (layer_uses_basinkv_qsa(S.il)) {
                // Both a gap in the layer range and an unusable index block size make the skip unsafe:
                // with `B.idx_block <= 0` the QSA selector no-ops, so Quest would have been the only
                // selector left and the summary must stay.
                if (S.basin_layer != n_basin_qsa || B.idx_block <= 0) basin_qsa_prefix = false;
                ++n_basin_qsa;
                S.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring (BasinKV)");
                const size_t qsa_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                void* p = seq_alloc(qsa_blocks * idx_pool_block_bytes(),
                                    idx_pool_fp16() ? "QSA indexer pool f16 (BasinKV)"
                                                    : "QSA indexer pool (BasinKV)");
                if (idx_pool_fp16()) { S.idx_pool_f16 = (uint16_t*) p; S.idx_pool = nullptr; }
                else                 { S.idx_pool = (float*) p;        S.idx_pool_f16 = nullptr; }
            }
        } else {
            S.seg_idx = seg_attn_idx++;
#if defined(STRATA_USE_HIP)
            // the block cache's kernel reads the pinned rows over PCIe: mapped and coherent, as the doorbell (a plain
            // hipHostMalloc's rows may be read from a cache that the host's DMA writes do not reach)
            const bool hk_live = hk_cache() > 0;
#else
            const bool hk_live = false;
#endif
            if (codes) {
                S.k_codes = codes;
                S.v_codes = codes + width;
                S.k_scales = scales;
                S.v_scales = scales + width / 32;
                codes += 2 * width;
                scales += 2 * width / 32;
            } else if (nvfp4_kv()) {
                S.k_nvfp4 = (uint8_t*) kv_alloc(nvfp4_row, 1);
                S.v_nvfp4 = (uint8_t*) kv_alloc(nvfp4_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_nvfp4 = (uint8_t*) hmalloc(full * nvfp4_row, "pinned RAM attention k_nvfp4", hk_live);
                    S.h_v_nvfp4 = (uint8_t*) hmalloc(full * nvfp4_row, "pinned RAM attention v_nvfp4", hk_live);
                }
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                if (ring == 0 || kv_staged_) {   // (--kv-block-stage-above reads prompts with the cache whole: the plain path's Q4_0 rows)
                    S.k_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                    S.v_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
                }
                S.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                S.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention k_q4", hk_live);
                    S.h_v_q4 = (block_q4_0*) hmalloc(full * q4_row, "pinned RAM attention v_q4", hk_live);
                }
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                S.k_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
                S.v_codes = (int8_t*) kv_alloc(codes_row, 1);
                S.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_k_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention k_codes", hk_live);
                    S.h_k_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention k_scales", hk_live);
                    S.h_v_codes = (int8_t*) hmalloc(full * codes_row, "pinned RAM attention v_codes", hk_live);
                    S.h_v_scales = (uint16_t*) hmalloc(full * scales_row, "pinned RAM attention v_scales", hk_live);
                }
            } else {
                S.keys = (uint16_t*) kv_alloc(row, 1);
                S.vals = (uint16_t*) kv_alloc(row, 1);
                if (ring > 0 && !axes_) {
                    const size_t full = (size_t) opt_.max_context;
                    S.h_keys = (uint16_t*) hmalloc(full * row, "pinned RAM attention keys", hk_live);
                    S.h_vals = (uint16_t*) hmalloc(full * row, "pinned RAM attention vals", hk_live);
                }
            }
            if (hostkv_planned() && B.idx_block > 0 && (S.h_k_codes || S.h_keys || S.h_k_nvfp4 || S.h_k_q4))
                S.hk_ent = (uint64_t*) seq_alloc((size_t) hk_cache() * sizeof(uint64_t), "host-KV block cache entries");
            if (B.idx_block > 0) {
                S.idx_raw_ring = (float*) seq_alloc((size_t) kIdxRawRing * (size_t) idx_dim_ * sizeof(float),
                                                    "QSA indexer raw ring");
                const size_t idx_row_b = idx_pool_block_bytes();
                void* p = nullptr;
                if (ring > 0) {
                    // Under --kv-resident, kv_alloc() caps reservations to opt_.kv_resident rows, whereas QSA
                    // pools and scores every block across the full opt_.max_context.
                    const size_t n_blocks = (size_t) ((opt_.max_context + B.idx_block - 1) / B.idx_block);
                    // --kv-block-stage-above reads prompts with the whole cache in VRAM: the pool grows with the context as
                    // the other arrays do, not all at once that the experts could have had
                    if (kv_staged_) p = kv_alloc_lazy(idx_row_b, B.idx_block);
                    else
                    p = seq_alloc(n_blocks * idx_row_b,
                                  idx_pool_fp16() ? "QSA indexer pool f16 (streamed KV)"
                                                  : "QSA indexer pool (streamed KV)");
                } else {
                    p = kv_alloc(idx_row_b, B.idx_block);
                }
                if (idx_pool_fp16()) { S.idx_pool_f16 = (uint16_t*) p; S.idx_pool = nullptr; }
                else                 { S.idx_pool = (float*) p;        S.idx_pool_f16 = nullptr; }
            }
        }
    }

    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), size_t(1), (size_t) rows_);
    if (axes_) return;

    if (basinkv_on() && basin_idx > 0 && basinkvs_.empty()) {
        BasinKvConfig cfg;
        cfg.n_layers     = basin_idx;
        cfg.n_head_q     = n_head_;
        cfg.n_head_kv    = n_kv_;
        cfg.head_dim     = head_dim_;
        cfg.rope_dim     = n_rot_;
        cfg.block_size   = 16;
        basinkv_partition_window(opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len  = opt_.max_context;
        cfg.transfer_cap = opt_.basinkv_cap;
        cfg.quest_alpha  = opt_.basinkv_alpha;
        cfg.sphere_beta  = opt_.basinkv_beta;
        cfg.index_mode   = basinkv_parse_index_mode(opt_.basinkv_index);
        cfg.host_quant   = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        cfg.hot_quant    = basinkv_parse_hot_quant(opt_.basinkv_hot_quant);
        cfg.external_scores = basinkv_qsa_on() && idx_dim_ > 0 && n_qsa_ > 0;
        // The QSA scores of a layer's index blocks are summed onto BasinKV's blocks, block_size / idx_block of them
        // to a block (basin_qsa_select()): an index block that does not divide a BasinKV block would map wrongly.
        if (cfg.external_scores)
            for (int il = 0; il < n_layer_; ++il) {
                const int r = blocks_[(size_t) il].idx_block;
                if (r > 0 && cfg.block_size % r != 0)
                    throw std::runtime_error("--basinkv-qsa: this model's QSA index block (idx_block " +
                                             std::to_string(r) + ", layer " + std::to_string(il) +
                                             ") does not divide the BasinKV block size " +
                                             std::to_string(cfg.block_size) +
                                             "; load it without --basinkv-qsa");
            }
        // Layers [0, n_basin_qsa) are scored by the model's own indexer and never read the Quest/Sphere
        // block summary; keeping one for them cost ~16 MiB per layer at 256K context for nothing.
        cfg.summary_first_layer = (cfg.external_scores && n_basin_qsa > 0 && basin_qsa_prefix) ? n_basin_qsa : 0;
        cfg.device_id    = device_;
        const int n_seqs = std::max(1, opt_.batch + 1);
        basin_store_ = basinkv_make_store(cfg, n_seqs, opt_.basinkv_pool_mib, "Qwen4");
        basinkvs_.resize((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
            if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
            else basinkvs_[(size_t) s]->init(cfg);
            basinkvs_[(size_t) s]->set_seq_tag(s);
        }
        const BasinKvFootprint fp = basinkvs_[0]->footprint();
        const double mib = 1.0 / double(1024 * 1024);
        if (n_seqs == 1) {
            if (cfg.hot_is_q8()) {
                std::fprintf(stderr,
                             "strata-poly: Qwen4 BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, hot=%s, UVA=%s | "
                             "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                             cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                             cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                             basinkv_hot_quant_name(cfg.hot_quant),
                             basinkvs_[0]->is_using_uva() ? "on" : "off (staged fallback)",
                             fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                             fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
            } else {
                std::fprintf(stderr,
                             "strata-poly: Qwen4 BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                             "GPU %.1f MiB (hot %.1f + idx %.1f + meta %.1f), pinned RAM %.1f MiB\n",
                             cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                             cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                             basinkvs_[0]->is_using_uva() ? "on" : "off (staged fallback)",
                             fp.gpu_total_bytes * mib, fp.gpu_hot_kv_bytes * mib, fp.gpu_index_bytes * mib,
                             fp.gpu_meta_bytes * mib, fp.host_pinned_bytes * mib);
            }
        } else {
            if (cfg.hot_is_q8()) {
                std::fprintf(stderr,
                             "strata-poly: Qwen4 BasinKV (%d sequences): %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, hot=%s, UVA=%s | "
                             "GPU %.1f MiB/seq (%.1f MiB total), pinned RAM %.1f MiB/seq (%.1f MiB total)\n",
                             n_seqs, cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                             cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                             basinkv_hot_quant_name(cfg.hot_quant),
                             basinkvs_[0]->is_using_uva() ? "on" : "off (staged fallback)",
                             fp.gpu_total_bytes * mib, fp.gpu_total_bytes * mib * n_seqs,
                             fp.host_pinned_bytes * mib, fp.host_pinned_bytes * mib * n_seqs);
            } else {
                std::fprintf(stderr,
                             "strata-poly: Qwen4 BasinKV (%d sequences): %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s (alpha=%.2f, beta=%.2f), host=%s, UVA=%s | "
                             "GPU %.1f MiB/seq (%.1f MiB total), pinned RAM %.1f MiB/seq (%.1f MiB total)\n",
                             n_seqs, cfg.n_layers, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, basinkv_index_mode_name(cfg.index_mode),
                             cfg.effective_alpha(), cfg.sphere_beta, basinkv_host_quant_name(cfg.host_quant),
                             basinkvs_[0]->is_using_uva() ? "on" : "off (staged fallback)",
                             fp.gpu_total_bytes * mib, fp.gpu_total_bytes * mib * n_seqs,
                             fp.host_pinned_bytes * mib, fp.host_pinned_bytes * mib * n_seqs);
            }
        }
        basin_stage_rows_ = std::min(opt_.max_context, std::max(4096, rows_));
        basin_stage_k_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage K");
        basin_stage_v_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row, "BasinKV prefill stage V");

        // --basinkv-qsa: working plane for one QSA score per index block on st_ (per-layer reduced [n_kv, max_blocks]
        // score planes live inside BasinKvPool so background selection across layers never aliases).
        if (cfg.external_scores) {
            int min_idx_block = 0;
            for (int il = 0; il < n_layer_; ++il) {
                const int r = blocks_[(size_t) il].idx_block;
                if (r > 0 && (min_idx_block == 0 || r < min_idx_block)) min_idx_block = r;
            }
            if (min_idx_block > 0) {
                const int max_qsa_blocks = (opt_.max_context + min_idx_block - 1) / min_idx_block;
                basin_bscore_blocks_ = cfg.max_blocks();
                basin_qsa_max_blocks_ = max_qsa_blocks;
                basin_qsa_buf_ = (float*) dmalloc((size_t) max_qsa_blocks * sizeof(float), "BasinKV QSA block scores");
#if defined(STRATA_GPU_METAL)
                const char* qsa_pf_env = std::getenv("STRATA_METAL_BASINKV_QSA_PREFILL");
                const bool qsa_pf_on = parse_metal_basinkv_qsa_prefill_env(qsa_pf_env);
                if (qsa_pf_on && cfg.block_size > 0 && idx_heads_ > 0 && idx_dim_ > 0) {
                    basin_qsa_probe_q_ = (float*) dmalloc(8u * (size_t) idx_heads_ * (size_t) idx_dim_ * sizeof(float),
                                                          "BasinKV QSA prefill probe Q");
                    basin_qsa_probe_scores_ = (float*) dmalloc(8u * (size_t) max_qsa_blocks * sizeof(float),
                                                               "BasinKV QSA prefill probe scores");
                    const int max_sel_blks = std::max(1, basin_stage_rows_ / cfg.block_size);
                    basin_qsa_sel_blks_ = (int32_t*) dmalloc((size_t) max_sel_blks * sizeof(int32_t),
                                                             "BasinKV QSA prefill selected blocks");
                    std::fprintf(stderr,
                                 "strata-poly: warning: STRATA_METAL_BASINKV_QSA_PREFILL is an experimental approximate prefill path "
                                 "that can degrade long-context multi-key recall; prefer --kv nvfp4 for Qwen4 memory savings\n");
                }
#endif
                std::fprintf(stderr, "strata-poly: Qwen4 BasinKV-QSA: trunk indexer resident (%d blocks x %d dim, ratio %d%s)\n",
                             max_qsa_blocks, idx_dim_,
                             std::max(1, cfg.block_size / min_idx_block),
                             basin_qsa_sel_blks_ ? ", QSA-sparse prefill ON (opt-in)" : "");
            }
        }
    }

    // Ensure score_ holds dense attention scores (non-Metal) and QSA split-K partial buffers (<= 16 rows).
#if defined(STRATA_GPU_METAL)
    // Metal dense attention uses online softmax (attend_split_floats() == 0) and never reads score_; drop dense_sf
    // unconditionally. Actual per-scratch score_floats_ is finalized in assign_scratch() for scratch_batch_ vs scratch_few_.
    int min_idx_block = 0;
    for (const auto& B : blocks_) {
        if (B.idx_block > 0 && (min_idx_block == 0 || B.idx_block < min_idx_block)) min_idx_block = B.idx_block;
    }
    score_floats_ = q4_metal_score_floats(opt_.max_context, n_head_, head_dim_, opt_.window,
                                          qsa_sel_cap_, min_idx_block, basinkv_on(), nvfp4_kv(),
                                          rows_ >= kStageRows);
#else
    const size_t dense_sf = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
    const size_t qsa_chunks = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) ((qsa_sel_cap_ + 63) / 64) : 0;
    const size_t qsa_part_sf = qsa_chunks > 0 ? size_t(16) * (size_t) n_head_ * qsa_chunks * (size_t) (head_dim_ + 2) : 0;
    const size_t qsa_score_min = (qsa_sel_cap_ > 0 && !basinkv_on()) ? (size_t) std::max(8, opt_.window) * (size_t) ((opt_.max_context + 3) / 4) : 0;
    score_floats_ = std::max({dense_sf, qsa_part_sf, qsa_score_min});
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    score_ = (float*) dmalloc(score_floats_ * sizeof(float), "the attention's scores");
#endif

    if (has_ple_ && runs(ple_layer_)) {
        ple_ring_.assign((size_t) (opt_.batch + 1), {});
        for (auto& rg : ple_ring_) rg.fill(ple_eos_);
        ple_idx_.resize((size_t) rows_ * (size_t) ple_n_heads_);
        h_ple_emb_ = (float*) hmalloc((size_t) rows_ * (size_t) ple_dim_ * sizeof(float), "pinned PLE embeddings");
        if (ple_direct_)
            h_ple_raw_ = (uint8_t*) hmalloc((size_t) rows_ * (size_t) ple_n_heads_ * ple_row_bytes_,
                                            "pinned PLE table rows");
        cudaStream_t pst = nullptr;
        ck(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking), "ple_stream");
        ple_stream_ = pst;
        cudaEvent_t pev = nullptr;
        ck(cudaEventCreateWithFlags(&pev, cudaEventDisableTiming), "ev_ple");
        ev_ple_ = pev;
#if defined(STRATA_GPU_METAL)
        if (!ple_reader_ && metal_gpu_ple_enabled() && ple_ngram_ > 0 && ple_n_heads_ > 0) {
            d_ple_mult_ = (uint64_t*) dmalloc(ple_mult_.size() * sizeof(uint64_t), "PLE mult");
            d_ple_offsets_ = (uint64_t*) dmalloc(ple_offsets_.size() * sizeof(uint64_t), "PLE offsets");
            d_ple_vocab_sizes_ = (uint64_t*) dmalloc(ple_vocab_sizes_.size() * sizeof(uint64_t), "PLE vocab sizes");
            h2d(d_ple_mult_, ple_mult_.data(), ple_mult_.size() * sizeof(uint64_t));
            h2d(d_ple_offsets_, ple_offsets_.data(), ple_offsets_.size() * sizeof(uint64_t));
            h2d(d_ple_vocab_sizes_, ple_vocab_sizes_.data(), ple_vocab_sizes_.size() * sizeof(uint64_t));
            d_ple_ctx_ = (int32_t*) dmalloc((size_t) rows_ * (size_t) ple_ngram_ * sizeof(int32_t), "PLE context ids");
            h_ple_ctx_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) ple_ngram_ * sizeof(int32_t),
                                            "pinned PLE context ids");
        }
#endif
    }

    if (ring > 0) {
        const size_t srows = (size_t) std::max(std::min(ring, kKvStageRows), qsa_sel_cap_ + 64);
        q4_stage_srows_ = std::max((int) srows, opt_.prompt_batch > 0 ? opt_.prompt_batch : 2048);
        if (opt_.kv_format == KvFmt::kQ4_0) {
            q4_stage_k_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage K");
            q4_stage_v_ = (block_q4_0*) dmalloc((size_t) q4_stage_srows_ * q4_row, "KV Q4 write stage V");
        }
        for (int b = 0; b < 2; ++b) {
            KvStage& S = kv_stage_[b];
            if (nvfp4_kv()) {
                S.k_nvfp4 = (uint8_t*) dmalloc(srows * nvfp4_row, "KV ping-pong k_nvfp4");
                S.v_nvfp4 = (uint8_t*) dmalloc(srows * nvfp4_row, "KV ping-pong v_nvfp4");
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                S.k_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong k_q4");
                S.v_q4 = (block_q4_0*) dmalloc(srows * q4_row, "KV ping-pong v_q4");
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                S.k_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong k_codes");
                S.k_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong k_scales");
                S.v_codes = (int8_t*) dmalloc(srows * codes_row, "KV ping-pong v_codes");
                S.v_scales = (uint16_t*) dmalloc(srows * scales_row, "KV ping-pong v_scales");
            } else {
                S.keys = (uint16_t*) dmalloc(srows * row, "KV ping-pong keys");
                S.vals = (uint16_t*) dmalloc(srows * row, "KV ping-pong vals");
            }
        }
        cudaStream_t kst = nullptr;
        ck(cudaStreamCreateWithFlags(&kst, cudaStreamNonBlocking), "kv_stream");
        kv_stream_ = kst;
        for (int b = 0; b < 2; ++b) {
            cudaEvent_t ev = nullptr, uev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "kv_ev");
            ck(cudaEventCreateWithFlags(&uev, cudaEventDisableTiming), "kv_use_ev");
            kv_ev_[b] = ev;
            kv_use_ev_[b] = uev;
        }
        cudaEvent_t sev = nullptr;
        ck(cudaEventCreateWithFlags(&sev, cudaEventDisableTiming), "kv_store_ev");
        kv_store_ev_ = sev;
        // Compute next attention CacheSlot in execution order (respecting looped core passes).
        std::vector<int> order;
        pass_ = 0;
        for (int il = lo_; il < hi_; il = next_layer(il)) {
            order.push_back(slot_of(il, pass_of(il)));
        }
        pass_ = 0;
        if (draft_ && (int) blocks_.size() > n_layer_ && runs(n_layer_)) order.push_back(n_layer_);
        for (size_t idx = 0; idx < order.size(); ++idx) {
            int next_s = -1;
            for (size_t j = idx + 1; j < order.size(); ++j) {
                const int sj = order[j];
                if (!blocks_[(size_t) slots_[(size_t) sj].il].gdn) {
                    next_s = sj;
                    break;
                }
            }
            slots_[(size_t) order[idx]].next_attn_slot = next_s;
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (qsa_sel_cap_ > 0 && qsa_gather_on() && !hostkv_on()) {
            qsa_slot_ = std::clamp(opt_.window, 1, 8);
            const size_t cells = (size_t) qsa_slot_ * (size_t) qsa_sel_cap_;
            for (int i = 0; i < 4; ++i)
                if (qsa_plane_bytes(i) > 0)
                    qsa_slot_buf_[i] = (uint8_t*) dmalloc(cells * qsa_plane_bytes(i), "QSA token gather rows");
            qsa_slot_ids_ = (int32_t*) dmalloc(cells * sizeof(int32_t), "QSA token gather ids");
            if (!qsa_stamp_) {
                qsa_stamp_ = (uint32_t*) dmalloc((size_t) opt_.max_context * sizeof(uint32_t), "QSA gather stamps");
                ck(cudaMemset(qsa_stamp_, 0, (size_t) opt_.max_context * sizeof(uint32_t)), "QSA gather stamps");
            }
            // 4096 rows a layer took 60K decode's gather from 294 to 126 us a call; 8192 gave 93, 16384 79
            qsa_mc_rows_ = 4096;
            if (qsa_mc_rows_ > 0) {
                const size_t R = (size_t) qsa_mc_rows_;
                qsa_mc_.assign(slots_.size(), {});
                int n_mc = 0;
                for (size_t i = 0; i < slots_.size(); ++i) {
                    const CacheSlot& S = slots_[i];
                    if (!qsa_host_rows(S) || S.il < 0 || S.il >= (int) blocks_.size() || blocks_[(size_t) S.il].idx_block <= 0)
                        continue;
                    QsaCache& M = qsa_mc_[i];
                    for (int p = 0; p < 4; ++p)
                        if (qsa_plane_bytes(p) > 0)
                            M.buf[p] = (uint8_t*) dmalloc(R * qsa_plane_bytes(p), "QSA cell cache rows");
                    M.cell_slot = (int32_t*) dmalloc((size_t) opt_.max_context * sizeof(int32_t), "QSA cell cache map");
                    M.slot_cell = (int32_t*) dmalloc(R * sizeof(int32_t), "QSA cell cache cells");
                    ck(cudaMemset(M.cell_slot, 0xff, (size_t) opt_.max_context * sizeof(int32_t)), "QSA cell cache");
                    ck(cudaMemset(M.slot_cell, 0xff, R * sizeof(int32_t)), "QSA cell cache");
                    ++n_mc;
                }
                qsa_mc_ctr_ = (uint32_t*) dmalloc(2 * slots_.size() * sizeof(uint32_t), "QSA cell cache counters");
                ck(cudaMemset(qsa_mc_ctr_, 0, 2 * slots_.size() * sizeof(uint32_t)), "QSA cell cache counters");
                std::fprintf(stderr, "strata-poly: %d streamed QSA layers keep %d of their older cells on the card "
                                     "(%.0f MiB)\n",
                             n_mc, qsa_mc_rows_,
                             (double) n_mc * (double) (R * (qsa_row_bytes() + 4) +
                                                       (size_t) opt_.max_context * 4) / (1 << 20));
            }
        }
#endif
        if (qsa_sel_cap_ > 0) {
            h_sel_ids_ = (int32_t*) hmalloc((size_t) rows_ * (size_t) qsa_sel_cap_ * sizeof(int32_t), "QSA host sel_ids");
            h_sel_count_ = (int32_t*) hmalloc((size_t) rows_ * sizeof(int32_t), "QSA host sel_count");
            if (nvfp4_kv()) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * nvfp4_row, "QSA gather k_nvfp4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * nvfp4_row, "QSA gather v_nvfp4");
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather k_q4");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * q4_row, "QSA gather v_q4");
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather k_codes");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * codes_row, "QSA gather v_codes");
                h_qsa_ks_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather k_scales");
                h_qsa_vs_ = hmalloc((size_t) qsa_sel_cap_ * scales_row, "QSA gather v_scales");
            } else {
                h_qsa_k_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather keys");
                h_qsa_v_ = hmalloc((size_t) qsa_sel_cap_ * row, "QSA gather vals");
            }
        }
    }

    axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's rotary positions");
    blk_axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's indexer block rotary positions");
    h_axes_.resize((size_t) rows_ * 3);
    h_blk_axes_.resize((size_t) rows_ * 3);
#if !defined(STRATA_GPU_METAL)
    const size_t cnt_bytes =
        (size_t) std::max({16, (hc_lr_ + 31) / 32 + 1, (n_embd_ + 31) / 32}) * sizeof(unsigned);
    gr_q8_cnt_ = (unsigned*) dmalloc(cnt_bytes, "GR Q8_1 counters");
    zero_vram(gr_q8_cnt_, cnt_bytes);
#if !defined(STRATA_GPU_SYCL)
    if (q4_gr_fused_enabled()) {
        const auto sc = q4_gr_fused_scratch_size(n_embd_, hc_, hc_lr_, 8);
        if (sc.part_floats > 0 && sc.ssg_floats > 0) {
            gr_fused_part_ = (float*) dmalloc(sc.part_floats * sizeof(float), "GR fused part");
            gr_fused_ssg_ = (float*) dmalloc(sc.ssg_floats * sizeof(float), "GR fused ssg");
        }
    }
#if !defined(STRATA_USE_HIP)
    if (hc_fp8_active() && hc_up_fused_switch()) {
        // gr_up_fused() after --hc-fp8's norm, which writes xn: it reads xn as r with row scales and norm weights of 1
        const size_t rows1 = (size_t) rows_ * (size_t) hc_, w1 = (size_t) hc_dim_;
        std::vector<float> ones(std::max(rows1, w1), 1.0f);
        gr_one_rs_ = (float*) dmalloc(rows1 * sizeof(float), "GR fused up: ones");
        gr_one_w_ = (float*) dmalloc(w1 * sizeof(float), "GR fused up: ones");
        h2d(gr_one_rs_, ones.data(), rows1 * sizeof(float));
        h2d(gr_one_w_, ones.data(), w1 * sizeof(float));
    }
#endif
    if (hc_fp8_active()) {
#if !defined(STRATA_USE_HIP)
        if (hc_up_fused_switch()) {
            const size_t rows1 = (size_t) rows_ * (size_t) hc_, w1 = (size_t) hc_dim_;
            std::vector<float> ones(std::max(rows1, w1), 1.0f);
            gr_one_rs_ = (float*) dmalloc(rows1 * sizeof(float), "GR fused up: ones");
            gr_one_w_ = (float*) dmalloc(w1 * sizeof(float), "GR fused up: ones");
            h2d(gr_one_rs_, ones.data(), rows1 * sizeof(float));
            h2d(gr_one_w_, ones.data(), w1 * sizeof(float));
        }
#endif
        const size_t pb = hc_fp8::decode_part_bytes(hc_fp8::kMaxDecodeRows, hc_lr_, hc_);
        const size_t cb = hc_fp8::decode_cnt_bytes(hc_lr_, hc_);
        hc_fp8_part_ = (float*) dmalloc(pb, "HC FP8 split-K scratch");
        hc_fp8_cnt_ = (unsigned*) dmalloc(cb, "HC FP8 split-K counters");
        zero_vram(hc_fp8_cnt_, cb);
        if (hc_lr_ % 32 == 0) {
            hc_fp8_lo_q8_ = dmalloc((size_t) hc_fp8::kMaxDecodeRows * kernels::native_q8_1_bytes(hc_lr_),
                                    "HC FP8 hybrid lo Q8_1");
        }
    }
#endif
#endif
    if (hc_lr_ % 32 == 0)
        gr_lo_q8_ = dmalloc((size_t) std::max(16, kBatchRoMaxRows) * kernels::native_q8_1_bytes(hc_lr_),
                            "GR lo Q8_1 scratch");
#if defined(STRATA_GPU_METAL)
    if (draft_ && metal_mtp_chain_enabled()) {
        d_mtp_tok_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "MTP chain tokens");
        d_mtp_block_ = (Likeliest*) dmalloc(8 * sizeof(Likeliest), "MTP chain picks");
        d_mtp_at_ = (long long*) dmalloc(16 * sizeof(long long), "MTP chain positions");
    }
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled()) {
        const auto sc = q4_gr_fused_scratch_size(n_embd_, hc_, hc_lr_, 8);
        if (sc.part_floats > 0 && sc.ssg_floats > 0) {
            gr_fused_part_ = (float*) dmalloc(sc.part_floats * sizeof(float), "GR fused part");
            gr_fused_ssg_ = (float*) dmalloc(sc.ssg_floats * sizeof(float), "GR fused ssg");
        }
    }
    if (opt_.metal_optimize && (q4_metal_parallel_waves_enabled() || q4_metal_fused_epilogue_enabled())) {
        if ((n_ff_shexp_ % 32) == 0) {
            sh_q8_ = dmalloc(32 * kernels::native_q8_1_bytes(n_ff_shexp_), "ShExp Q8_1 scratch");
        }
        sh_fo_ = (float*) dmalloc(32 * (size_t) n_embd_ * sizeof(float), "ShExp output scratch");
        if (!layers_.empty()) {
            const size_t nl = layers_.size();
            d_sh_tables_ = (const void**) dmalloc(nl * sizeof(void*), "ShExp indirect tables");
            d_sh_zero_ids_ = (int32_t*) dmalloc(32 * sizeof(int32_t), "ShExp zero ids");
            std::vector<const void*> h_sh(nl, nullptr);
            for (size_t il = 0; il < nl; ++il) h_sh[il] = layers_[il].sh_gate.p;
            const int32_t zeros[32] = {};
            h2d(d_sh_tables_, h_sh.data(), nl * sizeof(void*));
            h2d(d_sh_zero_ids_, zeros, sizeof(zeros));
            ck(gpu::metal::register_indirect(d_sh_tables_, h_sh.data(), nl), "ShExp indirect register");
        }
    }
    all_layers_moe_combine_ok_ = true;
    for (int il = lo_; il < hi_ && all_layers_moe_combine_ok_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        const Block& B = blocks_[(size_t) il];
        const bool gate_ok = L.gate_inp.p && (L.gate_inp.type == kTypeF32 || L.gate_inp.type == kTypeBF16) &&
                             L.gate_inp.scale == 1.0f;
        const bool sh_gate_ok = B.sh_gate_inp.p && B.sh_gate_inp.type == kTypeF32 && B.sh_gate_inp.scale == 1.0f;
        const bool clamp_ok = (!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                              (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f);
        if (L.mixed() || !L.h_s_down.empty() || !gate_ok || !sh_gate_ok || !clamp_ok) {
            all_layers_moe_combine_ok_ = false;
        }
    }
#endif
    upload_loop_adapter();
    if (hostkv_planned() && hk_scratch_.counters != nullptr) hk_init_state();   // (assign_scratch() runs before this)
}

void Qwen4::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;

    // GR buffers (kept outside recurrent/attention union; gr_xn_ >= 2*hc_dim_ for MTP eh_concat even at buf_rows_==1)
    gr_xn_ = fbuf(std::max<size_t>(n, 2) * (size_t) hc_dim_);
    gr_gate_ = fbuf(n * (size_t) hc_dim_);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    gr_inv_ = fbuf(n * (size_t) hc_);
#endif
    gr_lo_inj_ = fbuf(n * (size_t) (hc_lr_ + hc_));
    gr_lo_ = fbuf(n * (size_t) hc_lr_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (hc_up_fused_switch()) {   // gr_up_fused()'s, only when it can run
        gr_inv_ = fbuf(n * (size_t) hc_);
        gr_lob_ = reinterpret_cast<uint16_t*>(fbuf((n * (size_t) hc_lr_ + 1) / 2));
        gr_wup_ = reinterpret_cast<uint16_t*>(fbuf(((size_t) hc_dim_ * (size_t) hc_lr_ + 1) / 2));
    }
#endif
    gr_inj_attn_ = fbuf(n * (size_t) hc_);
    gr_inj_ffn_ = fbuf(n * (size_t) hc_);
    if (opt_.defer_rank >= 0) {
        gr_inj_def_ = fbuf(n * (size_t) hc_);
        d_def_ = fbuf(std::min<size_t>(n, (size_t) kStageRows) * (size_t) n_embd_);
    } else {
        gr_inj_def_ = nullptr;
        d_def_ = nullptr;
    }

    // PLE prefetched embeddings stay live from begin_step() through blk.1
    if (has_ple_ && runs(ple_layer_)) {
        ple_emb_ = fbuf(n * (size_t) ple_dim_);
    }

    // Opt-in Looped Qwen4 carried buffers (live across core passes)
    loop_anchor_ = loop_anchor_home_ = nullptr;
    loop_s_prev_ = loop_s_prev_home_ = nullptr;
    loop_s_ref_ = loop_s_ref_home_ = nullptr;
    loop_taps_.clear();
    loop_taps_home_.clear();
    loop_next_taps_.clear();
    loop_next_taps_home_.clear();
    if (loop_on()) {
        loop_anchor_ = loop_anchor_home_ = fbuf(n * (size_t) hc_dim_);
        loop_s_prev_ = loop_s_prev_home_ = fbuf(n * (size_t) hc_dim_);
        if (loop_needs_s_ref()) loop_s_ref_ = loop_s_ref_home_ = fbuf(n * (size_t) hc_dim_);
        if (!loop_mixer_core_exit_) {
            const size_t nm = loop_dev_.mixers.size();
            loop_taps_.resize(nm, nullptr);
            loop_taps_home_.resize(nm, nullptr);
            loop_next_taps_.resize(nm, nullptr);
            loop_next_taps_home_.resize(nm, nullptr);
            for (size_t mi = 0; mi < nm; ++mi) {
                loop_taps_[mi] = loop_taps_home_[mi] = fbuf(n * (size_t) hc_dim_);
                loop_next_taps_[mi] = loop_next_taps_home_[mi] = fbuf(n * (size_t) hc_dim_);
            }
        }
    }

    // Disjoint phases: GDN vs Attention+QSA vs PLE temporaries vs Loop entry/mixer temporaries
    const std::array<size_t, 8> recurrent = {
        n * (size_t) (conv_dim_ + d_inner_),   // qkv_gate_
        n * (size_t) conv_dim_,                // proj_
        n * (size_t) conv_dim_,                // qkv_
        n * (size_t) d_inner_,                 // z_
        n * (size_t) (2 * v_heads_),           // beta_alpha_
        n * (size_t) v_heads_,                 // alpha_
        n * (size_t) v_heads_,                 // beta_
        n * (size_t) d_inner_                  // gated_
    };
    const bool need_idx_proj = idx_dim_ > 0 && (!basinkv_on() || (basinkv_qsa_on() && n_qsa_ > 0));
    const size_t idx_q_sz = need_idx_proj ? n * (size_t) idx_heads_ * (size_t) idx_dim_ : 0;
    const size_t idx_k_sz = need_idx_proj ? n * (size_t) idx_dim_ : 0;
    const size_t sel_sz = (qsa_sel_cap_ > 0 && !basinkv_on()) ? n * (size_t) qsa_sel_cap_ : 0;
    const std::array<size_t, 12> attention = {
        2 * heads,                                                                  // qg_
        heads,                                                                      // q_
        kv,                                                                         // kraw_
        kv,                                                                         // k_
        kv,                                                                         // v_
        heads,                                                                      // att_
        buf_rows_ >= kStageRows ? heads + heads / 2 + 1 + 3 * n * n_head_ : 0,      // awork_
        idx_q_sz,                                                                   // idx_qraw_
        idx_q_sz,                                                                   // idx_q_
        idx_k_sz,                                                                   // idx_kraw_
        sel_sz,                                                                     // qsa_sel_ids_
        (qsa_sel_cap_ > 0 && !basinkv_on()) ? n : 0                                 // qsa_sel_count_
    };
    const auto layout = poly_scratch::plan(recurrent, attention);
    const size_t ple_tmp_need = (has_ple_ && runs(ple_layer_))
                                    ? (n * (size_t) hc_dim_ + n * (size_t) n_embd_ + 2 * n * (size_t) hc_dim_)
                                    : 0;
    const size_t loop_rank_max = (size_t) std::max({1, loop_entry_rank_, loop_mixer_rank_});
    const size_t loop_tmp_need =
        loop_on()
            ? (n * (size_t) (2 * hc_dim_) + n * (size_t) hc_dim_ + n * loop_rank_max + n * (size_t) (2 * hc_))
            : 0;
    float* arena = fbuf(std::max({layout.total, ple_tmp_need, loop_tmp_need}));
    auto at = [&](size_t off) { return arena != nullptr ? arena + off : nullptr; };

    qkv_gate_ = at(layout.a[0]);
    proj_ = at(layout.a[1]);
    qkv_ = at(layout.a[2]);
    z_ = at(layout.a[3]);
    beta_alpha_ = at(layout.a[4]);
    alpha_ = at(layout.a[5]);
    beta_ = at(layout.a[6]);
    gated_ = at(layout.a[7]);

    qg_ = at(layout.b[0]);
    q_ = at(layout.b[1]);
    kraw_ = at(layout.b[2]);
    k_ = at(layout.b[3]);
    v_ = at(layout.b[4]);
    att_ = at(layout.b[5]);
    if (buf_rows_ >= kStageRows) awork_ = at(layout.b[6]);
    idx_qraw_ = at(layout.b[7]);
    idx_q_ = at(layout.b[8]);
    idx_kraw_ = at(layout.b[9]);
    qsa_sel_ids_ = (int32_t*) at(layout.b[10]);
    qsa_sel_count_ = (int32_t*) at(layout.b[11]);
    if (hostkv_planned() && qsa_sel_cap_ > 0 && hk_ids_ == nullptr) {   // assign_scratch() runs more than once: allocate once
        const size_t miss_cap = (size_t) kHkRows * (size_t) (qsa_sel_cap_ / 4 + 2);
        const size_t blocks = (size_t) (opt_.max_context + 3) / 4 + 8;
        hk_scratch_.mark = (int32_t*) dmalloc(blocks * sizeof(int32_t), "host-KV block marks");
        hk_scratch_.miss_blk = (int32_t*) dmalloc(miss_cap * sizeof(int32_t), "host-KV miss list");
        hk_scratch_.miss_slot = (int32_t*) dmalloc(miss_cap * sizeof(int32_t), "host-KV miss slots");
        hk_scratch_.counters = (int32_t*) dmalloc(16 * sizeof(int32_t), "host-KV counters");
        ck(cudaMemset(hk_scratch_.counters, 0, 16 * sizeof(int32_t)), "host-KV counters");
        hk_scratch_.miss_cap = (int) miss_cap;
        hk_ids_ = (int32_t*) dmalloc((size_t) kHkRows * (size_t) qsa_sel_cap_ * sizeof(int32_t), "host-KV translated ids");
        hk_at_off_ = (long long*) dmalloc((size_t) kHkRows * sizeof(long long), "host-KV piece positions");
        ck(cudaMemset(hk_scratch_.mark, 0, blocks * sizeof(int32_t)), "host-KV mark");
        hk_init_state();
        std::fprintf(stderr, "strata-poly: Qwen4 host-KV block cache: %d blocks + %d bypass a layer, %d rows resident\n",
                     hk_cache(), opt_.kv_block_bypass,
                     kv_staged_ ? kv_stage_resident_ - 4 * (hk_cache() + opt_.kv_block_bypass) : kv_ring());
        if ((kv_staged_ ? kv_stage_resident_ - 4 * (hk_cache() + opt_.kv_block_bypass) : kv_ring()) < 2 * kHkSlack || !hk_rows_ok())
            throw std::runtime_error("--kv-block-cache needs a ring of at least 128 rows and K/V rows of a multiple of 16 bytes");
    }

    if (has_ple_ && runs(ple_layer_)) {
        ple_k_ = at(0);
        ple_v_ = at(n * (size_t) hc_dim_);
        ple_gated_ = at(n * (size_t) hc_dim_ + n * (size_t) n_embd_);
        ple_conv_in_ = at(2 * n * (size_t) hc_dim_ + n * (size_t) n_embd_);
    }
    if (loop_on()) {
        loop_cat_ = at(0);
        loop_delta_ = at(n * (size_t) (2 * hc_dim_));
        loop_lo_ = at(n * (size_t) (3 * hc_dim_));
        loop_stats_ = at(n * (size_t) (3 * hc_dim_) + n * loop_rank_max);
    } else {
        loop_cat_ = loop_delta_ = loop_lo_ = loop_stats_ = nullptr;
    }

#if defined(STRATA_GPU_METAL)
    {
        int min_idx_block = 0;
        for (const auto& B : blocks_) {
            if (B.idx_block > 0 && (min_idx_block == 0 || B.idx_block < min_idx_block)) min_idx_block = B.idx_block;
        }
        const size_t sf = q4_metal_score_floats(opt_.max_context, n_head_, head_dim_, opt_.window,
                                                qsa_sel_cap_, min_idx_block, basinkv_on(), nvfp4_kv(),
                                                buf_rows_ >= kStageRows);
        score_ = sf > 0 ? fbuf(sf) : nullptr;
        if (scratch_ != nullptr) score_floats_ = sf;
    }
#elif defined(STRATA_USE_HIP)
    score_ = score_floats_ > 0 ? fbuf(score_floats_) : nullptr;
#endif
#if !defined(STRATA_GPU_METAL)
    const bool basinkv_q8_hot = basinkv_on() && basinkv_parse_hot_quant(opt_.basinkv_hot_quant) == BasinHotQuant::kQ8_0;
#else
    const bool basinkv_q8_hot = false;  // Metal attend_batch reads Kvq8 natively without q8w_
#endif
    if (buf_rows_ >= kStageRows && (codes_read() || basinkv_q8_hot)) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (kv_ring_alloc() > 0 || basinkv_on()) {
        part_out_ = fbuf(heads);
        part_ml_ = fbuf(4 * n * (size_t) n_head_);
    }

    if (gdn_mma_.initialize([&] {
#ifdef STRATA_POLY_GDN_MMA
            return gdn_mma_available(s_dim_, v_heads_, k_heads_);
#else
            return false;
#endif
        })) {
        std::fprintf(stderr, "strata-poly: Qwen4 STRATA_GDN_MMA: %s\n",
                     gdn_mma_.enabled() ? "prefill through chunked GDN MMA (sigmoid gate)"
                                        : "unchanged (unsupported shape, architecture or shared memory)");
    }

    const char* fa = std::getenv("STRATA_FATTN");
    if (buf_rows_ >= kStageRows && !(fa && std::atoi(fa) == 0) && !fattn_) {
        fattn_ = fattn_fits(head_dim_, n_head_, n_kv_, buf_rows_, score_floats_);
    }
    const char* fd = std::getenv("STRATA_FDEC");
    if (!(fd && std::atoi(fd) == 0) && !fdec_) {
        fdec_ = fdec_fits(head_dim_, n_head_, n_kv_, (int) opt_.max_context, score_floats_);
        fdec_from_ = ((fd && std::atoi(fd) == 1) || fdec_xor_enabled()) ? 0 : 4096;
    }
    sg_ = fbuf(n);
}

void Qwen4::reset_call() {
    ple_prepared_rows_ = 0;
    ple_wait_needed_ = false;
    gr_deferred_write_ = false;
    gr_deferred_moe_combine_ = false;
    gr_deferred_inj_ptr_ = nullptr;
    sh_gu_mode_ = 0;
    df2_row_off_ = 0;
    df2_l36_ev_ready_ = false;
    dmtp_row_off_ = 0;
    dmtp_in_window_out_ = false;
    pass_ = 0;
#if defined(STRATA_GPU_METAL)
    if (df2_ && df2_multi_on_ && !in_step_ && !rows_of_ && df2_landing_owner_ >= 0 && df2_landing_owner_ != bound_) {
        flush_df2_landing(df2_landing_owner_);
    }
#endif
}

void Qwen4::on_copy_seq(int from, int to) {
#if defined(STRATA_GPU_METAL)
    if (to == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (has_ple_ && runs(ple_layer_) && (size_t) from < ple_ring_.size() && (size_t) to < ple_ring_.size()) {
        ple_ring_[(size_t) to] = ple_ring_[(size_t) from];
    }
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (df2_multi_on_ && from >= 0 && to >= 0 && (size_t) from < df2_slots_.size() &&
            (size_t) to < df2_slots_.size()) {
            flush_df2_landing(from);
            flush_df2_multi_taps(from);
            if (df2_landing_owner_ == to) df2_landing_owner_ = -1;
            std::string err;
            if (df2_->copy_slot_ring(from, to, err)) {
                df2_slots_[(size_t) to] = df2_slots_[(size_t) from];
                df2_slots_[(size_t) to].pending_n = 0;
                df2_slots_[(size_t) to].pending_from_multi = false;
            } else {
                df2_->reset_slot(to);
                df2_slots_[(size_t) to] = Df2SlotState{};
            }
            return;
        }
#endif
        if (batch_df2_on_ && from >= 0 && to >= 0 && from < df2_->num_slot_rings() && to < df2_->num_slot_rings()) {
            if (df2_pending_n_ > 0 && df2_owner_seq_ == from) flush_df2_pending();
            if (df2_early_n_ > 0) {
                std::string err;
                (void) df2_->early_commit_sync(err);
                df2_early_n_ = 0;
            }
            std::string err;
            if (df2_->copy_slot_ring(from, to, err)) {
                if ((size_t) to < df2_slot_synced_pos_.size() && (size_t) from < df2_slot_synced_pos_.size()) {
                    df2_slot_synced_pos_[(size_t) to] = df2_slot_synced_pos_[(size_t) from];
                    df2_slot_warm_tokens_[(size_t) to] = df2_slot_warm_tokens_[(size_t) from];
                }
            } else if ((size_t) to < df2_slot_synced_pos_.size()) {
                df2_slot_synced_pos_[(size_t) to] = -1;
                df2_slot_warm_tokens_[(size_t) to] = 0;
            }
        } else if (hybrid_df2_enabled() && from == df2_owner_seq_ && from == 0 && to > 0 && df2_synced_pos_ == pos_) {
            if (df2_pending_n_ > 0) flush_df2_pending();
            std::string err;
            (void) df2_->early_commit_sync(err);
            df2_early_n_ = 0;
            df2_fused_n_ = 0;
            df2_owner_seq_ = to;
        } else if (!hybrid_df2_enabled() || to == df2_owner_seq_) {
            if (df2_early_n_ > 0) {
                std::string err;
                (void) df2_->early_commit_sync(err);
            }
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_synced_pos_ = -1;
            df2_warm_tokens_ = 0;
        }
    }
    if (dmtp_) {
        dmtp_pending_pos0_ = 0;
        dmtp_pending_n_ = 0;
        dmtp_early_pos0_ = 0;
        dmtp_early_n_ = 0;
    }
    if (from != to) {
        BasinKvPool* src = basinkv_of(from);
        BasinKvPool* dst = basinkv_of(to);
        if (src && dst) dst->copy_from(*src, st_);
    }
}

void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    if (gr_inj_ffn_) gr_inj_ffn_ += by * (ptrdiff_t) hc_;
    if (gr_inj_def_) gr_inj_def_ += by * (ptrdiff_t) hc_;
    if (ple_emb_) ple_emb_ += by * (ptrdiff_t) ple_dim_;
#if defined(STRATA_GPU_METAL)
    if (d_ple_ctx_) d_ple_ctx_ += by * (ptrdiff_t) ple_ngram_;
#endif
    if (sg_) sg_ += by;
    if (loop_anchor_) loop_anchor_ += by * (ptrdiff_t) hc_dim_;
    if (loop_s_prev_) loop_s_prev_ += by * (ptrdiff_t) hc_dim_;
    if (loop_s_ref_) loop_s_ref_ += by * (ptrdiff_t) hc_dim_;
    for (float*& p : loop_taps_) if (p) p += by * (ptrdiff_t) hc_dim_;
    for (float*& p : loop_next_taps_) if (p) p += by * (ptrdiff_t) hc_dim_;
    df2_row_off_ += (int) by;
    dmtp_row_off_ += (int) by;
}

int Qwen4::loop_carry_blocks() const {
    if (!loop_on()) return 0;
    int k = 2;  // anchor + s_prev
    if (loop_needs_s_ref()) ++k;
    if (!loop_mixer_core_exit_) k += 2 * (int) loop_dev_.mixers.size();
    return k;
}

int Qwen4::carry_rows() const {
    return (!split_ && loop_on()) ? loop_carry_blocks() * hc_ : 0;
}

void Qwen4::carry_at(float* at) {
    if (!loop_on()) return;
    const size_t blk_floats = (size_t) rows_ * (size_t) hc_dim_;
    size_t idx = 0;
    loop_anchor_ = at ? at + (idx++) * blk_floats : loop_anchor_home_;
    loop_s_prev_ = at ? at + (idx++) * blk_floats : loop_s_prev_home_;
    if (loop_needs_s_ref()) loop_s_ref_ = at ? at + (idx++) * blk_floats : loop_s_ref_home_;
    if (!loop_mixer_core_exit_) {
        for (size_t mi = 0; mi < loop_taps_.size(); ++mi)
            loop_taps_[mi] = at ? at + (idx++) * blk_floats : loop_taps_home_[mi];
        for (size_t mi = 0; mi < loop_next_taps_.size(); ++mi)
            loop_next_taps_[mi] = at ? at + (idx++) * blk_floats : loop_next_taps_home_[mi];
    }
}

float* Qwen4::carried(int i) {
    if (!loop_on() || split_) return nullptr;
    const int blk = i / hc_;
    const int sub = i % hc_;
    float* base = nullptr;
    int k = 0;
    if (blk == k++) base = loop_anchor_;
    else if (blk == k++) base = loop_s_prev_;
    else if (loop_needs_s_ref() && blk == k++) base = loop_s_ref_;
    else if (!loop_mixer_core_exit_) {
        const int nm = (int) loop_taps_.size();
        if (blk >= k && blk < k + nm) base = loop_taps_[(size_t) (blk - k)];
        else if (blk >= k + nm && blk < k + 2 * nm) base = loop_next_taps_[(size_t) (blk - k - nm)];
    }
    return base ? base + (size_t) sub * (size_t) rows_ * (size_t) n_embd_ : nullptr;
}

void Qwen4::begin_step(const int32_t* tokens, int n) {
    if (df2_) {
        if (df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
        df2_->wait_early_commit(st_);
        if (!df2_in_replay_) df2_early_n_ = 0;
    }
    if (dmtp_) {
        if (dmtp_pending_n_ > 0 && !dmtp_in_replay_) flush_dmtp_pending();
        dmtp_->wait_early_commit(st_);
        if (!dmtp_in_replay_) dmtp_early_n_ = 0;
    }
    if (!has_ple_ || !runs(ple_layer_)) return;
    const int stage_min = moe_stage_min_rows();
    const bool async_ple = (n >= stage_min) && !rows_of_;
    prepare_ple(tokens, n, async_ple, n < stage_min, /*upload_gpu=*/true);
    ple_prepared_rows_ = n;
}

bool Qwen4::prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                   int* extra_words) {
    if (df2_) {
        if (df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
        df2_->wait_early_commit(st_);
        if (!df2_in_replay_) df2_early_n_ = 0;
    }
    if (dmtp_) {
        if (dmtp_pending_n_ > 0 && !dmtp_in_replay_) flush_dmtp_pending();
        dmtp_->wait_early_commit(st_);
        if (!dmtp_in_replay_) dmtp_early_n_ = 0;
    }
    if (!has_ple_ || !runs(ple_layer_)) {
        if (h_extra) *h_extra = nullptr;
        if (d_extra) *d_extra = nullptr;
        if (extra_words) *extra_words = 0;
        return true;
    }
    if (ple_reader_ && ple_reader_->is_open()) return false;
#if defined(STRATA_GPU_METAL)
    // Caller (try_eval_full_graph / try_window_full_graph) has already synchronized st_.
    prepare_ple(tokens, n, /*async_stream=*/false, /*direct_metal=*/true, /*upload_gpu=*/false);
    ple_prepared_rows_ = n;
    if (d_ple_table_ || gpu::host_view(ple_emb_) != nullptr) {
        if (h_extra) *h_extra = nullptr;
        if (d_extra) *d_extra = nullptr;
        if (extra_words) *extra_words = 0;
    } else {
        if (h_extra) *h_extra = h_ple_emb_;
        if (d_extra) *d_extra = ple_emb_;
        if (extra_words) *extra_words = n * ple_dim_;
    }
    return true;
#else
    prepare_ple(tokens, n, /*async_stream=*/false, /*direct_metal=*/false, /*upload_gpu=*/false);
    ple_prepared_rows_ = n;
    if (h_extra) *h_extra = h_ple_emb_;
    if (d_extra) *d_extra = ple_emb_;
    if (extra_words) *extra_words = n * ple_dim_;
    return true;
#endif
}

// ---- Fused Gated Residual ----

void Qwen4::gr_finish(const GrWeights& w, bool q_first, float* out_mixed, void* out_xq, float* out_inj, int n,
                      const float* r_xn, const float* r_fused, bool i8m_first_ready, bool gr_f16_ready) {
    auto needs_q8 = [&](const Dev& d) {
#if !defined(STRATA_GPU_METAL)
        return mat_uses_q8_1(d, n);
#else
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
#endif
    };
#if defined(STRATA_GPU_METAL)
    const bool metal_up_f32 =
        opt_.metal_optimize && n >= 1 && n <= 8 && hc_ == 4 && hc_lr_ == 256 &&
        n_embd_ > 0 && (n_embd_ % 32 == 0) && w.up.p && w.up.scale == 1.0f &&
        (w.up.type == 14u || w.up.type == 8u || w.up.type == 12u);
    const bool q_up = !metal_up_f32 && needs_q8(w.up) && (hc_lr_ % 32 == 0);
#elif defined(STRATA_USE_HIP)
    // On AMD RDNA HIP, q4_gr_up_q8_w32_fast_kernel quantizes lo_f32 inline into SMEM (0-ULP identical),
    // eliminating all 80 lo q4_gr_quant_lo_pdl launches per token.
    static const bool hip_gr_fast = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        return !(v != nullptr && v[0] == '0');
    }();
    const bool hip_up_f32 =
        hip_gr_fast && n >= 1 && n <= 8 && hc_ == 4 && hc_lr_ == 256 && n_embd_ > 0 && (n_embd_ % 32 == 0) &&
        w.up.p && w.up.scale == 1.0f && w.up.type == 8u;
    const bool q_up = !hip_up_f32 && needs_q8(w.up) && (hc_lr_ % 32 == 0);
#else
    const bool q_up = needs_q8(w.up) && (hc_lr_ % 32 == 0);
#endif
    void* lo_xq_buf = q_up ? q8_ : nullptr;

    bool down_done = false;
    const bool try_down =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize && (n >= 1 && n <= 8);
#else
        (n >= 1 && n <= (r_fused ? kStageRows - 1 : 16) && gr_q8_cnt_ != nullptr);
#endif
    if (try_down) {
        void* const dst_lo_q8 = q_up ? gr_lo_q8_ : nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        // Use split-K INT8 MMA for M=9..15 burst verify where q4_gr_down_silu_quant (n<=8) cannot run,
        // keeping n<=8 and n=16 (--batch 8 + MTP) bit-exact with the existing DP4A path.
        static const bool mma_all_rows = [] {
            const char* v = std::getenv("STRATA_POLY_GR_DOWN_MMA");
            return v && v[0] == '1';
        }();
        if (((n > 8 && n < kStageRows) || (mma_all_rows && n >= 3)) && q_first && gr_gate_ != nullptr &&
            (!q_up || dst_lo_q8)) {
            const size_t gate_floats = (size_t) n * (size_t) hc_dim_;
            if (w.down_inject.p && w.down_inject.type == 8u && w.down_inject.scale == 1.0f) {
                down_done = q4_gr_down_q8_mma(w.down_inject.p, q8_, gr_lo_, dst_lo_q8, out_inj,
                                              gr_gate_, gate_floats, hc_dim_, hc_lr_, hc_, true, n, st_);
                if (down_done) lo_xq_buf = dst_lo_q8;
            } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.type == 8u && w.down.scale == 1.0f) {
                down_done = q4_gr_down_q8_mma(w.down.p, q8_, gr_lo_, dst_lo_q8, nullptr,
                                              gr_gate_, gate_floats, hc_dim_, hc_lr_, hc_, false, n, st_);
                if (down_done) lo_xq_buf = dst_lo_q8;
            }
        }
#endif
        if (!down_done && n <= 8) {
            if (w.down_inject.p && w.down_inject.scale == 1.0f && (!q_up || dst_lo_q8)) {
                down_done = q4_gr_down_silu_quant((int) w.down_inject.type, w.down_inject.p,
                                                  q_first ? q8_ : nullptr, gr_xn_,
                                                  gr_lo_, dst_lo_q8, out_inj, gr_q8_cnt_,
                                                  hc_dim_, hc_lr_, hc_, true, n, st_);
                if (down_done) lo_xq_buf = dst_lo_q8;
            } else if (!w.down_inject.p && w.down.p && !w.inject.p && w.down.scale == 1.0f && (!q_up || dst_lo_q8)) {
                down_done = q4_gr_down_silu_quant((int) w.down.type, w.down.p,
                                                  q_first ? q8_ : nullptr, gr_xn_,
                                                  gr_lo_, dst_lo_q8, nullptr, gr_q8_cnt_,
                                                  hc_dim_, hc_lr_, hc_, false, n, st_);
                if (down_done) lo_xq_buf = dst_lo_q8;
            }
        }
    }
    bool lo_f16_ready = false;
    void* lo_f16_buf = mqx_;
    void* xn_f16_dst = nullptr;
    if (!down_done) {
        if (w.down_inject.p) {
#if defined(STRATA_POLY_HIP_F16_WMMA)
            if (gr_f16_ready && w.down_inject.scale == 1.0f &&
                (size_t) n * (size_t) hc_lr_ * sizeof(uint16_t) <= mqx_bytes_ &&
                hip_f16_wmma_hc_down_inject((int) w.down_inject.type, w.down_inject.p, hc_lr_, hc_,
                                            w.down_inject.n_in, gr_xn_, lo_f16_buf, out_inj, n, st_)) {
                lo_f16_ready = true;
            } else
#endif
#if defined(STRATA_POLY_HIP_K128)
            if (i8m_first_ready && mmq_) {
                mmq_->mul(w.down_inject.p, (int) w.down_inject.type, w.down_inject.n_out, w.down_inject.n_in, 0, 1,
                          mqx_, nullptr, nullptr, n, n, gr_lo_inj_, w.down_inject.n_out, st_);
                if (w.down_inject.scale != 1.0f) axpy(gr_lo_inj_, w.down_inject.scale, gr_lo_inj_, n * w.down_inject.n_out, false, st_);
                q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, lo_xq_buf, out_inj, hc_lr_, hc_, n, st_, r_fused ? gr_lob_ : nullptr);
            } else
#endif
            {
                (void) i8m_first_ready;
                (void) gr_f16_ready;
                lin(w.down_inject, gr_xn_, gr_lo_inj_, n, q_first ? q8_ : nullptr);
                q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, lo_xq_buf, out_inj, hc_lr_, hc_, n, st_, r_fused ? gr_lob_ : nullptr);
            }
        } else {
#if defined(STRATA_POLY_HIP_F16_WMMA)
            if (gr_f16_ready &&
                hip_f16_wmma_dense((int) w.down.type, w.down.p, w.down.n_out, w.down.n_in,
                                   gr_xn_, n, gr_lo_, w.down.n_out, st_)) {
                if (w.down.scale != 1.0f) axpy(gr_lo_, w.down.scale, gr_lo_, n * w.down.n_out, false, st_);
                if (w.inject.p && out_inj) {
                    if (!hip_f16_wmma_dense((int) w.inject.type, w.inject.p, w.inject.n_out, w.inject.n_in,
                                            gr_xn_, n, out_inj, w.inject.n_out, st_))
                        throw std::logic_error("gr_finish: gr_f16_ready inject failed");
                    if (w.inject.scale != 1.0f) axpy(out_inj, w.inject.scale, out_inj, n * w.inject.n_out, false, st_);
                }
            } else
#endif
#if defined(STRATA_POLY_HIP_K128)
            if (i8m_first_ready && mmq_) {
                mmq_->mul(w.down.p, (int) w.down.type, w.down.n_out, w.down.n_in, 0, 1,
                          mqx_, nullptr, nullptr, n, n, gr_lo_, w.down.n_out, st_);
                if (w.down.scale != 1.0f) axpy(gr_lo_, w.down.scale, gr_lo_, n * w.down.n_out, false, st_);
                if (w.inject.p && out_inj) {
                    if (Mmq::int8((int) w.inject.type, w.inject.n_in) && !(half_sum_guard_ && Mmq::half_sums((int) w.inject.type))) {
                        mmq_->mul(w.inject.p, (int) w.inject.type, w.inject.n_out, w.inject.n_in, 0, 1,
                                  mqx_, nullptr, nullptr, n, n, out_inj, w.inject.n_out, st_);
                        if (w.inject.scale != 1.0f) axpy(out_inj, w.inject.scale, out_inj, n * w.inject.n_out, false, st_);
                    } else {
                        lin(w.inject, gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? q8_ : nullptr);
                    }
                }
            } else
#endif
            {
                lin(w.down, gr_xn_, gr_lo_, n, q_first ? q8_ : nullptr);
                if (w.inject.p && out_inj)
                    lin(w.inject, gr_xn_, out_inj, n, (q_first && needs_q8(w.inject)) ? q8_ : nullptr);
            }
            q4_gr_silu_quant(gr_lo_, lo_xq_buf, hc_lr_, hc_, n, st_, r_fused ? gr_lob_ : nullptr);
        }
    }
    (void) lo_f16_ready;
    (void) lo_f16_buf;
    (void) xn_f16_dst;

#if !defined(STRATA_GPU_METAL)
    if (n >= 1 && n <= (r_fused ? kStageRows - 1 : 16) && w.up.p && w.up.scale == 1.0f &&
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq_buf, gr_lo_, gr_xn_, out_mixed, out_xq, gr_q8_cnt_,
                                 n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (n >= kStageRows && mmq_ && !prompt_lent_ && !work_lent_ && !out_xq &&
        w.up.p && w.up.scale == 1.0f && hc_ == 4 && hc_lr_ == 256 && (int) w.up.type == 8 &&
        hip_f16_wmma_enabled() && (size_t) n * (size_t) hc_lr_ * sizeof(uint16_t) <= mqx_bytes_) {
        if (!lo_f16_ready) hip_f32_to_f16_rows(gr_lo_, lo_f16_buf, n, hc_lr_, hc_lr_, st_);
        if (hip_f16_wmma_gr_up_gate_mean((int) w.up.type, w.up.p, n_embd_, hc_, hc_lr_,
                                         lo_f16_buf, gr_xn_, gr_f16_ready, out_mixed, xn_f16_dst, n, st_)) {
            if (xn_f16_dst == mqx_) hip_xn_f16_rows_ = n;
            return;
        }
    }
#endif
#if defined(STRATA_POLY_HIP_K128)
    if (n >= kStageRows && mmq_ && !prompt_lent_ && !work_lent_ && !out_xq &&
        w.up.p && w.up.scale == 1.0f && hc_ == 4 && hc_lr_ == 256 &&
        Mmq::int8((int) w.up.type, w.up.n_in) && !(half_sum_guard_ && Mmq::half_sums((int) w.up.type)) &&
        hip_i8_k128_enabled()) {
        Mmq::quantize(gr_lo_, nullptr, mqx_, (int) w.up.type, hc_lr_, hc_lr_, n, st_);
        if (hip_gr_up_gate_mean_k128((int) w.up.type, w.up.p, n_embd_, hc_, hc_lr_,
                                     mqx_, gr_xn_, out_mixed, n, st_)) {
            return;
        }
    }
#endif
#else
    if (metal_up_f32 &&
        q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, nullptr, gr_lo_, gr_xn_, out_mixed, out_xq, nullptr,
                                 n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#endif
    if (r_fused && gr_up_fused(w, r_fused, out_mixed, out_xq, n)) return;
#if defined(STRATA_GPU_METAL)
    if (r_xn && !out_xq && w.up.p && w.up.scale == 1.0f && w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
        w.norm.p &&
        q4_gr_up_mean_mpp_try((int) w.up.type, w.up.p, gr_lo_, r_xn, gr_inv_, fp(w.norm),
                              out_mixed, n_embd_, hc_, hc_lr_, n, st_)) {
        return;
    }
#endif
    lin(w.up, gr_lo_, gr_gate_, n, lo_xq_buf);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    if (r_xn) {
        q4_gr_gate_mean_r(r_xn, gr_inv_, fp(w.norm), gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
        return;
    }
#else
    (void) r_xn;
#endif
    q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
}

// A prompt batch's HC read: the up projection (K = hc_lr) and the gated stream mean in one kernel, so the FP32 gate
// (rows x hc x n_embd) is never written or read back.  The up matrix is dequantized to BF16 for the call.
bool Qwen4::gr_up_fusable(const GrWeights& w, int n) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    return hc_up_fused_switch() && n >= kStageRows && hc_ == 4 && gr_inv_ && gr_lob_ && gr_wup_ && w.norm.p && w.up.p &&
           w.up.scale == 1.0f && w.up.n_in == hc_lr_ && w.up.n_out == hc_dim_ &&
           strata::kernels::dequant_bf16_supported((int) w.up.type);
#else
    (void) w; (void) n;
    return false;
#endif
}

bool Qwen4::gr_up_fused(const GrWeights& w, const float* r, float* out_mixed, void* out_xq, int n, const float* rs,
                        const float* w_norm) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    strata::kernels::dequant_bf16((int) w.up.type, w.up.p, 0, hc_dim_, hc_lr_, gr_wup_, st_);
    return q4_gr_up_mean_tc(gr_lob_, gr_wup_, r, rs ? rs : gr_inv_, w_norm ? w_norm : fp(w.norm), out_mixed, out_xq, n,
                            n_embd_, hc_, hc_lr_, st_);
#else
    (void) w; (void) r; (void) out_mixed; (void) out_xq; (void) n; (void) rs; (void) w_norm;
    return false;
#endif
}

bool Qwen4::try_gr_fused(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj, int n,
                         const Q4GrMoeCombine* moe_combine) {
#if !defined(STRATA_GPU_SYCL)
#if defined(STRATA_GPU_METAL)
    if (!opt_.metal_optimize || n < 1 || n > 64 || !gr_fused_part_ || !gr_fused_ssg_) return false;
#else
    (void) moe_combine;
    // Eliminating standalone q4_gr_norm_kernel wins strongly for n=1..2 decode (where stock norm launches only
    // 4-8 blocks across the GPU); for n>=3 stock norm already saturates SMs and avoids redundant per-block norms.
    if (n < 1 || n > 2 || !gr_fused_part_ || !gr_fused_ssg_) return false;
#endif
    if (!w.norm.p || !w.up.p || w.up.scale != 1.0f) return false;
    const bool has_merged = (w.down_inject.p != nullptr);
    const Dev& wd = has_merged ? w.down_inject : w.down;
    if (!wd.p || wd.scale != 1.0f) return false;
    const bool has_inj = has_merged || (w.inject.p != nullptr);
    if (!has_merged && w.inject.p && w.inject.scale != 1.0f) return false;
    return q4_gr_fused_read((int) wd.type, wd.p,
                            (!has_merged && w.inject.p) ? (int) w.inject.type : 0,
                            (!has_merged && w.inject.p) ? w.inject.p : nullptr,
                            has_inj,
                            (int) w.up.type, w.up.p,
                            r_io, block_out, prev_inj, fp(w.norm),
                            out_mixed, out_xq, out_inj,
#if defined(STRATA_GPU_METAL)
                            gr_fused_part_, gr_fused_ssg_,
                            n_embd_, hc_, hc_lr_, n, rms_eps_, st_, moe_combine);
#else
                            gr_fused_part_, gr_fused_ssg_, gr_q8_cnt_,
                            n_embd_, hc_, hc_lr_, n, rms_eps_, st_);
#endif
#else
    (void) w; (void) r_io; (void) block_out; (void) prev_inj;
    (void) out_mixed; (void) out_xq; (void) out_inj; (void) n; (void) moe_combine;
    return false;
#endif
}

bool Qwen4::try_gr_hc_fp8(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                          float* out_mixed, void* out_xq, float* out_inj, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!hc_fp8_active() || n <= 0 || !w.norm.p || !w.up.p) return false;
    const bool has_merged = (w.down_inject.p != nullptr);
    const Dev& wd = has_merged ? w.down_inject : w.down;
    if (!wd.p || wd.type != hc_fp8::kTypeHcFp8 || wd.scale != 1.0f) return false;
    if ((hc_dim_ % 32) != 0 || (hc_lr_ % 32) != 0) return false;

    const bool up_fp8 = (w.up.type == hc_fp8::kTypeHcFp8 && w.up.scale == 1.0f);
    // Decode / verify-window PDL chain (n = 1..16)
    if (n <= hc_fp8::kMaxDecodeRows && (has_merged || !w.inject.p) && hc_fp8_part_ && hc_fp8_cnt_) {
        hc_fp8::norm_encode(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q8_, n_embd_, hc_, n, rms_eps_, st_);
        const bool q_up = !up_fp8 && mat_uses_q8_1(w.up, n) && (hc_lr_ % 32 == 0);
        void* lo_xq = (q_up && hc_fp8_lo_q8_) ? hc_fp8_lo_q8_ : nullptr;
        if (!hc_fp8::down_silu_encode_pdl(wd.p, q8_, gr_lo_, lo_xq, out_inj, hc_fp8_part_, hc_fp8_cnt_,
                                          hc_dim_, hc_lr_, hc_, has_merged, n, st_)) {
            return false;
        }
        if (up_fp8 && hc_fp8::up_gate_mean_pdl(w.up.p, gr_lo_, gr_xn_, out_mixed, out_xq,
                                               n_embd_, hc_, hc_lr_, n, st_)) {
            return true;
        }
        // Hybrid fallback (e.g. UD-IQ2_XS where down_inject is FP8 and up stays Q6_K)
        if (n <= 8 && w.up.scale == 1.0f &&
            q4_gr_up_gate_mean_quant((int) w.up.type, w.up.p, lo_xq, gr_lo_, gr_xn_, out_mixed, out_xq, gr_q8_cnt_,
                                     n_embd_, hc_, hc_lr_, n, st_)) {
            return true;
        }
        lin(w.up, gr_lo_, gr_gate_, n, lo_xq);
        q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
        return true;
    }

    // Prefill / wide path (n > 16, or split down+inject): fused norm_encode + 64x128 FP8 TC GEMM (2 CTAs/SM).
    hc_fp8::norm_encode(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q8_, n_embd_, hc_, n, rms_eps_, st_);
    const bool q_up = mat_uses_q8_1(w.up, n) && (hc_lr_ % 32 == 0);
    void* lo_xq = q_up ? q8_ : nullptr;
    const bool up_fused = gr_one_rs_ && gr_up_fusable(w, n);
    if (has_merged) {
        hc_fp8::gemm_encoded(wd.p, q8_, gr_lo_inj_, hc_dim_, hc_lr_ + hc_, n, st_);
        q4_gr_split_silu_quant(gr_lo_inj_, gr_lo_, lo_xq, out_inj, hc_lr_, hc_, n, st_, up_fused ? gr_lob_ : nullptr);
    } else {
        hc_fp8::gemm_encoded(wd.p, q8_, gr_lo_, hc_dim_, hc_lr_, n, st_);
        if (w.inject.p && out_inj) {
            if (w.inject.type == hc_fp8::kTypeHcFp8 && w.inject.scale == 1.0f) {
                hc_fp8::gemm_encoded(w.inject.p, q8_, out_inj, hc_dim_, hc_, n, st_);
            } else {
                lin(w.inject, gr_xn_, out_inj, n, nullptr);
            }
        }
        q4_gr_silu_quant(gr_lo_, lo_xq, hc_lr_, hc_, n, st_, up_fused ? gr_lob_ : nullptr);
    }
    if (up_fused && gr_up_fused(w, gr_xn_, out_mixed, out_xq, n, gr_one_rs_, gr_one_w_)) return true;
    lin(w.up, gr_lo_, gr_gate_, n, lo_xq);
    q4_gr_gate_mean_quant(gr_xn_, gr_gate_, out_mixed, out_xq, n_embd_, hc_, n, st_);
    return true;
#else
    (void) w; (void) r_io; (void) block_out; (void) prev_inj;
    (void) out_mixed; (void) out_xq; (void) out_inj; (void) n;
    return false;
#endif
}

void Qwen4::gr_read(const GrWeights& w, const float* r_in, float* out_mixed, void* out_xq, float* out_inj, int n) {
    hip_xn_f16_rows_ = 0;
#if !defined(STRATA_GPU_SYCL)
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled() && n >= 1 && n <= 32 &&
#else
    if (hc_fp8_active() &&
        try_gr_hc_fp8(w, const_cast<float*>(r_in), nullptr, nullptr, out_mixed, out_xq, out_inj, n)) {
        return;
    }
    if (n >= 1 && n <= 8 && q4_gr_fused_enabled() &&
#endif
        try_gr_fused(w, const_cast<float*>(r_in), nullptr, nullptr, out_mixed, out_xq, out_inj, n)) {
        return;
    }
#endif
    auto needs_q8 = [&](const Dev& d) {
#if !defined(STRATA_GPU_METAL)
        return mat_uses_q8_1(d, n);
#else
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
#endif
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    if (const int ht = gr_half_type(w_first, n); ht >= 0) {   // the norm writes xn's halves for the products of xn
        SameX same(*this);
        const bool no_xn = gr_no_xn(w);
        q4_gr_norm_half(r_in, fp(w.norm), gr_xn_, mqx_, n_embd_, hc_, n, rms_eps_, st_, no_xn ? gr_inv_ : nullptr);
        hold_x(gr_xn_, hc_dim_, n, ht);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, no_xn ? r_in : nullptr);
        return;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (gr_up_fusable(w, n)) {
        float* r = const_cast<float*>(r_in);
        q4_gr_norm_rs_quant(r, nullptr, nullptr, fp(w.norm), gr_inv_, gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n,
                            rms_eps_, st_);
        gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, nullptr, r);
        return;
    }
#endif
    bool gr_f16_ready = false;
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (!q_first && !out_xq && mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
        n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
        hip_f16_wmma_enabled() && ((hip_f16_wmma_mask() & 3) == 3) &&
        w.up.p && w.up.scale == 1.0f && (int) w.up.type == 8 &&
        (size_t) n * (size_t) hc_lr_ * sizeof(uint16_t) <= mqx_bytes_ &&
        w.down_inject.p && w.down_inject.scale == 1.0f && (int) w.down_inject.type == 8 &&
        (w.down_inject.n_in & 31) == 0) {
        gr_f16_ready = true;
    }
#endif
    bool i8m_ready = false;
#if defined(STRATA_POLY_HIP_K128)
    if (!gr_f16_ready && !q_first && mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
        n_embd_ == 2048 && w_first.p && Mmq::int8((int) w_first.type, w_first.n_in) &&
        !(half_sum_guard_ && Mmq::half_sums((int) w_first.type))) {
        i8m_ready = true;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    q4_gr_norm_quant(r_in, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n, rms_eps_, st_,
                     i8m_ready ? mqx_ : nullptr, gr_f16_ready ? (void*) gr_xn_ : nullptr);
#else
    q4_gr_norm_quant(r_in, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr, n_embd_, hc_, n, rms_eps_, st_);
#endif
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, nullptr, nullptr, i8m_ready, gr_f16_ready);
}

void Qwen4::gr_read_after_write(const GrWeights& w, float* r_io, const float* block_out, const float* prev_inj,
                                float* out_mixed, void* out_xq, float* out_inj, int n,
                                const Q4GrMoeCombine* moe_combine) {
    hip_xn_f16_rows_ = 0;
#if !defined(STRATA_GPU_SYCL)
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_optimize && q4_metal_gr_fused_enabled() && n >= 1 && n <= 32 &&
        try_gr_fused(w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n, moe_combine)) {
        return;
    }
    if (moe_combine) {
        q4_moe_combine_gr_write(r_io, moe_combine->sh_fo, moe_combine->sg, moe_combine->moe_d, moe_combine->moe_w,
                                nullptr, nullptr, prev_inj, nullptr, 0, n_embd_, moe_combine->n_used, hc_, n, st_);
        gr_read(w, r_io, out_mixed, out_xq, out_inj, n);
        return;
    }
#else
    (void) moe_combine;
    if (hc_fp8_active() &&
        try_gr_hc_fp8(w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n)) {
        return;
    }
    if (n >= 1 && n <= 8 && q4_gr_fused_enabled() &&
        try_gr_fused(w, r_io, block_out, prev_inj, out_mixed, out_xq, out_inj, n)) {
        return;
    }
#endif
#else
    (void) moe_combine;
#endif
    auto needs_q8 = [&](const Dev& d) {
#if !defined(STRATA_GPU_METAL)
        return mat_uses_q8_1(d, n);
#else
        return d.p && d.type != kTypeF32 && d.type != kTypeBF16 &&
               !(mmq_ && n >= kStageRows && Mmq::fits((int) d.type, d.n_out, d.n_in));
#endif
    };
    const Dev& w_first = w.down_inject.p ? w.down_inject : w.down;
    const bool q_first = needs_q8(w_first) && (n_embd_ % 32 == 0);
#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
    if (const int ht = gr_half_type(w_first, n); ht >= 0) {
        SameX same(*this);
        const bool no_xn = gr_no_xn(w);
        q4_gr_write_norm_half(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, mqx_, n_embd_, hc_, n, rms_eps_, st_,
                              no_xn ? gr_inv_ : nullptr);
        hold_x(gr_xn_, hc_dim_, n, ht);
        gr_finish(w, false, out_mixed, out_xq, out_inj, n, no_xn ? r_io : nullptr);
        return;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (gr_up_fusable(w, n)) {
        q4_gr_norm_rs_quant(r_io, block_out, prev_inj, fp(w.norm), gr_inv_, gr_xn_, q_first ? q8_ : nullptr, n_embd_,
                            hc_, n, rms_eps_, st_);
        gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, nullptr, r_io);
        return;
    }
#endif
    bool gr_f16_ready = false;
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (!q_first && !out_xq && mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
        n_embd_ == 2048 && hc_ == 4 && hc_lr_ == 256 &&
        hip_f16_wmma_enabled() && ((hip_f16_wmma_mask() & 3) == 3) &&
        w.up.p && w.up.scale == 1.0f && (int) w.up.type == 8 &&
        (size_t) n * (size_t) hc_lr_ * sizeof(uint16_t) <= mqx_bytes_ &&
        w.down_inject.p && w.down_inject.scale == 1.0f && (int) w.down_inject.type == 8 &&
        (w.down_inject.n_in & 31) == 0) {
        gr_f16_ready = true;
    }
#endif
    bool i8m_ready = false;
#if defined(STRATA_POLY_HIP_K128)
    if (!gr_f16_ready && !q_first && mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
        n_embd_ == 2048 && w_first.p && Mmq::int8((int) w_first.type, w_first.n_in) &&
        !(half_sum_guard_ && Mmq::half_sums((int) w_first.type))) {
        i8m_ready = true;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    q4_gr_write_norm_quant(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr,
                           n_embd_, hc_, n, rms_eps_, st_,
                           i8m_ready ? mqx_ : nullptr, gr_f16_ready ? (void*) gr_xn_ : nullptr);
#else
    q4_gr_write_norm_quant(r_io, block_out, prev_inj, fp(w.norm), gr_xn_, q_first ? q8_ : nullptr,
                           n_embd_, hc_, n, rms_eps_, st_);
#endif
    gr_finish(w, q_first, out_mixed, out_xq, out_inj, n, nullptr, nullptr, i8m_ready, gr_f16_ready);
}

#if defined(STRATA_GPU_SYCL) || defined(STRATA_GPU_METAL)
// The type of a prompt's first GR product when lin() would quantize xn whole into mqx_ for it (Mmq, no guard), the
// norm writing those halves instead (STRATA_SYCL_QUANTIZE_ONCE=0 / STRATA_METAL_QUANTIZE_ONCE=0: never); else -1
int Qwen4::gr_half_type(const Dev& w, int n) const {
    const int t = (int) w.type;
    if (!quantize_once() || !mmq_ || !mqx_ || n < kStageRows || !w.p || w.type == kTypeF32 || w.type == kTypeBF16)
        return -1;
#if defined(STRATA_GPU_METAL)
    if (!mm_rows_active(hc_dim_) || (n_embd_ & 3) != 0) return -1;
#endif
    if (w.n_in != hc_dim_ || hc_dim_ % 32 != 0 || !Mmq::fits(t, w.n_out, w.n_in) || (half_sum_guard_ && Mmq::half_sums(t)))
        return -1;
    if (mmq_halves_at(n, hc_dim_) + (size_t) n * (size_t) hc_dim_ * 2 > mqx_bytes_) return -1;
    return t;
}

// With xn's halves held for its product (gr_half_type()), whether the gate mean is the only reader of xn's floats: the
// inject merged into down_inject (or none, one product of xn), 4 streams, and Q4_GR_NO_XN not 0.  Then the
// norm writes each row's 1 / rms in place of xn and the gate mean makes xn's values again from r (the same products).
bool Qwen4::gr_no_xn(const GrWeights& w) const {
    static const bool on = [] {
#if defined(STRATA_GPU_METAL)
        const char* v = std::getenv("STRATA_METAL_Q4_GR_NO_XN");
#else
        const char* v = std::getenv("STRATA_SYCL_Q4_GR_NO_XN");
#endif
        return !(v && v[0] == '0');
    }();
    return on && !w.inject.p && hc_ == 4 && gr_inv_;
}
#endif

// ---- PLE N-gram Engram (blk.1) ----

void Qwen4::prepare_ple(const int32_t* tokens, int n, bool async_stream, bool direct_metal, bool upload_gpu) {
    if (!has_ple_ || !runs(ple_layer_) || n <= 0) return;
    if (ple_inflight_) {
        ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple sync");
        ple_inflight_ = false;
    }


#if defined(STRATA_GPU_METAL)
    if (d_ple_table_ && d_ple_ctx_ && h_ple_ctx_ && !(ple_reader_ && ple_reader_->is_open())) {
        // Zero-copy GPU PLE: host only gathers the tiny [n, ple_ngram_] token-context window (updating
        // ple_ring_ identically to CPU PLE); hash + gather + dequant run on GPU inside Qwen4::ple().
        int32_t* direct_ctx =
            (direct_metal && n < kStageRows && !async_stream) ? static_cast<int32_t*>(gpu::host_view(d_ple_ctx_)) : nullptr;
        if (!direct_ctx && ple_inflight_) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "ple ctx sync");
            ple_inflight_ = false;
        }
        int32_t* ctx_dst = direct_ctx ? direct_ctx : h_ple_ctx_;
        auto fill_ctx = [&](int t, int32_t tok0, auto&& get_prev) {
            int32_t* row = ctx_dst + (size_t) t * (size_t) ple_ngram_;
            row[0] = tok0;
            bool cut = false;
            for (int s = 1; s < ple_ngram_; ++s) {
                const int32_t pt = cut ? -1 : get_prev(s);
                cut = cut || pt < 0 || pt == ple_eos_;
                row[s] = cut ? ple_eos_ : pt;
            }
        };
        if (rows_of_) {
            std::vector<int32_t> cur((size_t) n);
            for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
            for (int r = 0; r < n; ++r) {
                const int seq = rows_of_[r].seq;
                const int64_t p = rows_of_[r].pos;
                fill_ctx(r, cur[(size_t) r], [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    if (pp < 0) return -1;
                    for (int prev = r - 1; prev >= 0 && rows_of_[prev].seq == seq; --prev) {
                        if (rows_of_[prev].pos == pp) return cur[(size_t) prev];
                    }
                    return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
                });
            }
            if (!step_ro_verify_) {
                for (int r = 0; r < n; ++r) {
                    const int seq = rows_of_[r].seq;
                    const int64_t p = rows_of_[r].pos;
                    ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
                }
            }
        } else {
            std::vector<int32_t> cur((size_t) n);
            for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
            auto& rg = ple_ring_[(size_t) bound_];
            for (int t = 0; t < n; ++t) {
                const int64_t p = pos_ + t;
                fill_ctx(t, cur[(size_t) t], [&](int s) -> int32_t {
                    const int64_t pp = p - s;
                    if (pp < 0) return -1;
                    if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                    return rg[(size_t) (pp & (kPleRing - 1))];
                });
            }
            const int first_save = std::max(0, n - kPleRing);
            for (int t = first_save; t < n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
        }
        if (direct_ctx) {
            ple_inflight_ = false;
            ple_wait_needed_ = false;
            return;
        }
        const size_t ctx_bytes = (size_t) n * (size_t) ple_ngram_ * sizeof(int32_t);
        if (async_stream && ple_stream_) {
            ck(cudaMemcpyAsync(d_ple_ctx_, h_ple_ctx_, ctx_bytes, cudaMemcpyHostToDevice, cs(ple_stream_)),
               "ple ctx h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = true;
        } else {
            ck(cudaMemcpyAsync(d_ple_ctx_, h_ple_ctx_, ctx_bytes, cudaMemcpyHostToDevice, cs(st_)), "ple ctx h2d");
            ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
            ple_inflight_ = true;
            ple_wait_needed_ = false;
        }
        return;
    }
#endif

    auto hash_token = [&](int t, int32_t tok0, auto&& get_prev) {
        int64_t ctx[8];
        ctx[0] = (int64_t) tok0;
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int32_t pt = cut ? -1 : get_prev(s);
            cut = cut || pt < 0 || pt == ple_eos_;
            ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
        }
        int64_t* dst = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
            const int base = (ng - 2) * ple_per_gram_;
            for (int g = 0; g < ple_per_gram_; ++g) {
                const int h = base + g;
                dst[h] = (int64_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
            }
        }
    };

    if (rows_of_) {
        std::vector<int32_t> cur((size_t) n);
        for (int r = 0; r < n; ++r) cur[(size_t) r] = tokens[r];
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            const int64_t p = rows_of_[r].pos;
            hash_token(r, cur[(size_t) r], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                for (int prev = r - 1; prev >= 0 && rows_of_[prev].seq == seq; --prev) {
                    if (rows_of_[prev].pos == pp) return cur[(size_t) prev];
                }
                return ple_ring_[(size_t) seq][(size_t) (pp & (kPleRing - 1))];
            });
        }
        if (!step_ro_verify_) {
            for (int r = 0; r < n; ++r) {
                const int seq = rows_of_[r].seq;
                const int64_t p = rows_of_[r].pos;
                ple_ring_[(size_t) seq][(size_t) (p & (kPleRing - 1))] = cur[(size_t) r];
            }
        }
    } else if (tree_verify_) {
        auto& rg = ple_ring_[(size_t) bound_];
        for (int t = 0; t < n; ++t) {
            const int dep = (int) cur_tree_.depth[t];
            hash_token(t, tokens[t], [&](int s) -> int32_t {
                if (s <= dep) return tokens[(int) cur_tree_.anc[t][dep - s]];
                const int64_t pp = pos_ + dep - s;
                if (pp < 0) return -1;
                return rg[(size_t) (pp & (kPleRing - 1))];
            });
        }
    } else {
        std::vector<int32_t> cur((size_t) n);
        for (int t = 0; t < n; ++t) cur[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
        auto& rg = ple_ring_[(size_t) bound_];
        for (int t = 0; t < n; ++t) {
            const int64_t p = pos_ + t;
            hash_token(t, cur[(size_t) t], [&](int s) -> int32_t {
                const int64_t pp = p - s;
                if (pp < 0) return -1;
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];
                return rg[(size_t) (pp & (kPleRing - 1))];
            });
        }
        const int first_save = std::max(0, n - kPleRing);
        for (int t = first_save; t < n; ++t) rg[(size_t) ((pos_ + t) & (kPleRing - 1))] = cur[(size_t) t];
    }

#if defined(STRATA_GPU_METAL)
    // On unified memory, begin_step() runs immediately after cudaStreamSynchronize(st_), so small
    // PLE embeddings can be written directly into ple_emb_'s shared host view with zero copy2/event sync.
    float* direct_dst = (direct_metal && n < kStageRows && !async_stream)
                            ? static_cast<float*>(gpu::host_view(ple_emb_))
                            : nullptr;
#else
    (void) direct_metal;
    float* direct_dst = nullptr;
#endif
    float* emb_dst = direct_dst ? direct_dst : h_ple_emb_;
    if (ple_direct_) {
        // the whole step's rows at once: the reader dedupes them, sorts them by page and runs its reads on its
        // io thread, and collect blocks only for the ones the disk still owes - the same issue/collect pair the
        // Flash Next engine runs for its own n-gram PLE, over the same table layout
        ple_drain_ahead();   // the rows read ahead are in the row cache now
        // a prompt's (read_begins()), only while this call is that read's: another sequence, or tokens that are not
        // the read's (a read given up, then another request), and what it asked for is dropped
        if (!ple_pr_tok_.empty()) {
            const int64_t end = ple_pr_pos0_ + (int64_t) ple_pr_tok_.size();
            bool same = !rows_of_ && bound_ == ple_pr_seq_ && pos_ >= ple_pr_pos0_ && pos_ + n <= end;
            for (int t = 0; same && t < n; ++t) {
                const int32_t want = image_at(pos_ + t) ? ple_img_ : tokens[t];
                same = ple_pr_tok_[(size_t) (pos_ + t - ple_pr_pos0_)] == want;
            }
            if (!same) ple_ahead_reset();
        }
        if (!ple_pr_.empty() || ple_pr_next_ < ple_pr_pos0_ + (int64_t) ple_pr_tok_.size()) {   // a prompt's (read_begins())
            ple_prompt_drain(pos_ + n);
            const int64_t pr_end = ple_pr_pos0_ + (int64_t) ple_pr_tok_.size();
            if (pos_ >= ple_pr_pos0_ && pos_ < pr_end) ple_prompt_issue(pos_ + n + kPleAheadToks);
            if (ple_pr_.empty() && ple_pr_next_ >= pr_end) {   // the read's rows are all in
                ple_pr_tok_.clear();
                ple_pr_asked_.clear();
                ple_pr_seq_ = -1;
            }
        }
        std::vector<uint32_t> asked((size_t) n * (size_t) ple_n_heads_);
        for (size_t i = 0; i < asked.size(); ++i) asked[i] = (uint32_t) ple_idx_[i];
        const strata::ngram::PleReader::Ticket tk = ple_reader_->issue(asked.data(), asked.size(), h_ple_raw_);
        std::string err;
        if (!ple_reader_->collect(tk, err))
            throw std::runtime_error("qwen4: the direct PLE table read failed: " + err);
    }
    auto dequant_tok = [&](int t) {
        const int64_t* idx = ple_idx_.data() + (size_t) t * (size_t) ple_n_heads_;
        float* dst = emb_dst + (size_t) t * (size_t) ple_dim_;
        for (int h = 0; h < ple_n_heads_; ++h) {
            const uint8_t* src = ple_direct_
                                     ? h_ple_raw_ + ((size_t) t * (size_t) ple_n_heads_ + (size_t) h) * ple_row_bytes_
                                     : ple_table_ + (size_t) idx[h] * ple_row_bytes_;
            type_to_floats(ple_type_, src, dst + (size_t) h * (size_t) ple_head_dim_, ple_head_dim_);
        }
    };
    // Fault the rows through the PLE pool's width (see load_geometry): the gather is disk-time, and the pool's
    // queue depth is what sets the rate.  Falls back to the engine pool where no PLE pool was made.
    Workers* const gather = ple_workers_ ? ple_workers_.get() : workers_.get();
    if (n >= 4 && gather) gather->run(n, dequant_tok);
    else for (int t = 0; t < n; ++t) dequant_tok(t);
    if (!ple_direct_ && ple_table_ && n > 0 && ple_n_heads_ > 0) {
        const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
        const size_t rows_touched = saturating_mul_sz((size_t) n, (size_t) ple_n_heads_);
        const size_t row_span = std::max(ple_row_bytes_, ple_os_page_bytes());
        ple_warmer_.note_touched(saturating_mul_sz(rows_touched, row_span), total);
    }

    if (direct_dst || !upload_gpu) {
        ple_inflight_ = false;
        ple_wait_needed_ = false;
        return;
    }

    const size_t bytes = (size_t) n * (size_t) ple_dim_ * sizeof(float);
    if (n < kStageRows) {
        copy2(h_ple_emb_, ple_emb_, n * ple_dim_, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    } else if (async_stream && ple_stream_) {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(ple_stream_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(ple_stream_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = true;
    } else {
        ck(cudaMemcpyAsync(ple_emb_, h_ple_emb_, bytes, cudaMemcpyHostToDevice, cs(st_)), "ple h2d");
        ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "ev_ple");
        ple_inflight_ = true;
        ple_wait_needed_ = false;
    }
}

void Qwen4::ple_read_ahead(int32_t token, int64_t pos) {
    if (!ple_direct_ || !ple_ahead_ || rows_of_ || ple_ahead_raw_.empty()) return;
    const int64_t at = pos - pos_;
    if (at < 0 || at >= kPleAhead) return;   // (the window's first kPleAhead tokens only)
    const int i = (int) at;
    if (i == 0) {   // a new window: whatever the last round asked for has been taken or is not wanted
        ple_drain_ahead();
        ple_ahead_next_ = 0;
    }
    // the window's tokens in order, from its first: the rows of each need the two before it
    if (i != ple_ahead_next_ || ple_ahead_n_ >= kPleAhead) return;
    const int32_t cur = image_at(pos) ? ple_img_ : token;
    ple_ahead_tok_[i] = cur;
    ++ple_ahead_next_;
    // prepare_ple()'s hash of a token, its earlier tokens from the window read ahead so far and then the ring
    const auto& rg = ple_ring_[(size_t) bound_];
    int64_t ctx[8];
    ctx[0] = (int64_t) cur;
    bool cut = false;
    for (int s = 1; s < ple_ngram_; ++s) {
        const int64_t pp = pos - s;
        int32_t pt = -1;
        if (pp >= pos_) pt = ple_ahead_tok_[(size_t) (pp - pos_)];
        else if (pp >= 0) pt = rg[(size_t) (pp & (kPleRing - 1))];
        pt = cut ? -1 : pt;
        cut = cut || pt < 0 || pt == ple_eos_;
        ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
    }
    uint32_t asked[64];
    if (ple_n_heads_ > 64) return;
    for (int ng = 2; ng <= ple_ngram_; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
        for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
        const int base = (ng - 2) * ple_per_gram_;
        for (int g = 0; g < ple_per_gram_; ++g) {
            const int h = base + g;
            asked[h] = (uint32_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
        }
    }
    uint8_t* land = ple_ahead_raw_.data() + (size_t) ple_ahead_n_ * (size_t) ple_n_heads_ * ple_row_bytes_;
    ple_ahead_tk_[ple_ahead_n_++] = ple_reader_->issue(asked, (size_t) ple_n_heads_, land);
}

// A prompt read's rows: read() hands over all its tokens before the first call, and the reader fetches them in
// chunks while the first layers run; each call's prepare_ple() waits for the chunks it needs and finds the rows in the
// row cache.  Only with the Direct reader and one sequence (read() has no co-reads then).

bool Qwen4::qsa_gather_on() const {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#elif defined(STRATA_USE_HIP)
    if (!hostkv_on() || qsa_sel_cap_ <= 0) return false;
    // the gather kernel is a warp a cell with 32-lane shuffles: a wave64 card keeps the per-token gather
    if (qsa_warp_ == 0) {
        int dev = 0;
        cudaDeviceProp p{};
        qsa_warp_ = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess ? p.warpSize : -1;
        if (qsa_warp_ < 0) cudaGetLastError();
    }
    return qsa_warp_ == 32;
#else
    const KvFmt f = opt_.kv_format;
    return (kv_ring() > 0 || hostkv_on()) && qsa_sel_cap_ > 0 &&
           (f == KvFmt::kQ8_0 || f == KvFmt::kQ4_0 || f == KvFmt::kFp16 || nvfp4_kv());
#endif
}

// A gathered row's planes as the ring holds them: Q8_0 codes and scales (Q4_0 too: its ring is Q8_0), else K and V
// alone (FP16, NVFP4) in planes 0 and 2.
size_t Qwen4::qsa_plane_bytes(int plane) const {
    const size_t width = (size_t) n_kv_ * head_dim_;
    if (nvfp4_kv()) return plane % 2 == 0 ? nvfp4_row_bytes() : 0;
    if (codes_read()) return plane % 2 == 0 ? width : width / 32 * sizeof(uint16_t);
    return plane % 2 == 0 ? width * sizeof(uint16_t) : 0;
}

// The staging arrays mapped for `cells` cells (a step of 16K at a time), and the stamps once.  False where the
// card cannot lend them: the read keeps the per-token gather.
bool Qwen4::qsa_gather_rows(int64_t cells) {
    const int64_t most = opt_.max_context;
    const int64_t rows = std::min<int64_t>(most, (cells + 16383) / 16384 * 16384);
    for (int i = 0; i < 4; ++i) {
        const size_t b = qsa_plane_bytes(i);
        if (b > 0 && !lend_map(qsa_gm_[i], (size_t) rows * b, (size_t) most * b, "QSA gather rows")) return false;
    }
    if (!qsa_stamp_) {
        qsa_stamp_ = (uint32_t*) dmalloc((size_t) most * sizeof(uint32_t), "QSA gather stamps");
        ck(cudaMemsetAsync(qsa_stamp_, 0, (size_t) most * sizeof(uint32_t), cs(st_)), "QSA gather stamps");
    }
    static bool said = false;
    if (!std::exchange(said, true)) {
        std::fprintf(stderr, "strata-poly: a prompt read's QSA layers past the VRAM ring gather their cells on the card "
                             "(%.0f MiB lent for %lld cells)\n",
                     (double) ((size_t) rows * qsa_row_bytes()) / (1 << 20), (long long) rows);
    }
    return true;
}

void Qwen4::qsa_mc_clear() {
    if (qsa_mc_hi_ == 0) return;
    for (const QsaCache& M : qsa_mc_)
        if (M.slot_cell)
            ck(cudaMemsetAsync(M.slot_cell, 0xff, (size_t) qsa_mc_rows_ * sizeof(int32_t), cs(st_)), "QSA cell cache");
    qsa_mc_hi_ = 0;
}
bool Qwen4::qsa_gather_fits(int64_t cells) const {
    if (!qsa_stamp_) return false;
    for (int i = 0; i < 4; ++i)
        if (qsa_gm_[i].mapped < (size_t) cells * qsa_plane_bytes(i)) return false;
    return true;
}

void Qwen4::read_begins(const int32_t* tokens, int n) {
    if (pos_ < qsa_mc_hi_) qsa_mc_clear();   // the read rewrites cells the cache holds
    if (qsa_gather_on() && pos_ + n > kv_ring()) qsa_gather_rows(pos_ + n);
    if (!ple_direct_ || !ple_ahead_ || !has_ple_ || !runs(ple_layer_) || n < 2) return;
    ple_ahead_reset();
    ple_pr_seq_ = bound_;
    ple_pr_tok_.resize((size_t) n);
    for (int t = 0; t < n; ++t) ple_pr_tok_[(size_t) t] = image_at(pos_ + t) ? ple_img_ : tokens[t];
    ple_pr_pos0_ = ple_pr_next_ = pos_;
    ple_prompt_issue(pos_ + std::min(n, kPleAheadToks));
}

void Qwen4::ple_prompt_issue(int64_t to) {
    const int64_t end = std::min<int64_t>(to, ple_pr_pos0_ + (int64_t) ple_pr_tok_.size());
    const auto& rg = ple_ring_[(size_t) bound_];
    std::vector<uint32_t> asked;
    while (ple_pr_next_ < end) {
        const int64_t p0 = ple_pr_next_;
        const int m = (int) std::min<int64_t>(kPleChunk, end - p0);
        asked.clear();
        asked.reserve((size_t) m * (size_t) ple_n_heads_);
        for (int t = 0; t < m; ++t) {   // prepare_ple()'s hash, the earlier tokens from the read and then the ring
            const int64_t p = p0 + t;
            int64_t ctx[8];
            ctx[0] = (int64_t) ple_pr_tok_[(size_t) (p - ple_pr_pos0_)];
            bool cut = false;
            for (int s = 1; s < ple_ngram_; ++s) {
                const int64_t pp = p - s;
                int32_t pt = -1;
                if (pp >= ple_pr_pos0_) pt = ple_pr_tok_[(size_t) (pp - ple_pr_pos0_)];
                else if (pp >= 0) pt = rg[(size_t) (pp & (kPleRing - 1))];
                pt = cut ? -1 : pt;
                cut = cut || pt < 0 || pt == ple_eos_;
                ctx[s] = cut ? (int64_t) ple_eos_ : (int64_t) pt;
            }
            for (int ng = 2; ng <= ple_ngram_; ++ng) {
                uint64_t mixed = (uint64_t) ctx[0] * ple_mult_[0];
                for (int j = 1; j < ng; ++j) mixed ^= (uint64_t) ctx[j] * ple_mult_[(size_t) j];
                const int base = (ng - 2) * ple_per_gram_;
                for (int g = 0; g < ple_per_gram_; ++g) {
                    const int h = base + g;
                    const uint32_t row = (uint32_t) (mixed % ple_vocab_sizes_[(size_t) h] + ple_offsets_[(size_t) h]);
                    // each row once a read: the reader merges the reads of one issue() only, and a chunk's rows reach
                    // the row cache when it is collected, so rows the chunks before asked for would be read again
                    if (ple_pr_asked_.insert(row).second) asked.push_back(row);
                }
            }
        }
        ple_pr_next_ = p0 + m;
        if (asked.empty()) continue;   // every row asked for by an earlier chunk
        PleChunk& c = ple_pr_.emplace_back();
        c.p0 = p0;
        c.raw.resize(asked.size() * ple_row_bytes_);
        c.tk = ple_reader_->issue(asked.data(), asked.size(), c.raw.data());
    }
}

void Qwen4::ple_prompt_drain(int64_t end) {
    std::string err;   // a failed read fails the reader: the call's own read reports it
    while (!ple_pr_.empty() && ple_pr_.front().p0 < end) {
        (void) ple_reader_->collect(ple_pr_.front().tk, err);
        ple_pr_.pop_front();
    }
}

void Qwen4::ple_drain_ahead() {
    std::string err;   // a failed read fails the reader: the window's own read reports it
    const int n = ple_ahead_n_;
    ple_ahead_n_ = 0;
    for (int k = 0; k < n; ++k) (void) ple_reader_->collect(ple_ahead_tk_[k], err);
}

void Qwen4::ple_ahead_reset() {
    if (ple_reader_) {
        ple_drain_ahead();
        ple_prompt_drain(INT64_MAX);
    }
    ple_ahead_next_ = 0;
    ple_pr_tok_.clear();
    ple_pr_asked_.clear();
    ple_pr_pos0_ = ple_pr_next_ = 0;
    ple_pr_seq_ = -1;
}

void Qwen4::ple(Block& B, int n) {
    if (!recording_) {
        if (ple_prepared_rows_ >= n) {
            if (ple_wait_needed_) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ple_, 0), "wait ple");
                ple_wait_needed_ = false;
            }
            ple_prepared_rows_ -= n;
        } else {
            prepare_ple(tok_, n, false);
            ple_prepared_rows_ = 0;
        }
    }
#if defined(STRATA_GPU_METAL)
    if (d_ple_table_ && d_ple_ctx_ && d_ple_mult_ && d_ple_offsets_ && d_ple_vocab_sizes_) {
        q4_ple_gather_dequant(d_ple_table_, ple_type_, ple_row_bytes_, ple_table_rows_, d_ple_ctx_, d_ple_mult_,
                              d_ple_offsets_, d_ple_vocab_sizes_, ple_emb_, ple_ngram_, ple_per_gram_, ple_n_heads_,
                              ple_head_dim_, n, st_);
    }
#endif
    lin_pair(B.ple_key, B.ple_value, ple_emb_, ple_k_, ple_v_, n, nullptr);
    q4_ple_gate_norm(ple_k_, ple_v_, r_, fp(B.ple_norm_key), fp(B.ple_norm_query), fp(B.ple_norm_conv),
                     ple_gated_, ple_conv_in_, n_embd_, hc_, n, rms_eps_, st_);
    if (rows_of_) {
#if defined(STRATA_GPU_METAL)
        if (ro_verify_ && ple_ro_in_ && n <= gdn_ro_max_rows_) {
            for (int i = 0, m; i < n; i += m) {
                const int s = rows_of_[i].seq;
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == s) ++m;
                const size_t off = (size_t) i * (size_t) hc_dim_;
                q4_ple_conv_res_ro(ple_conv_in_ + off, ple_gated_ + off, fp(B.ple_conv1d),
                                   seq_state(s, B.ple_hist), ple_ro_in_ + off, r_ + off,
                                   hc_dim_, ple_conv_k_, ple_dil_, m, st_);
            }
            return;
        }
#endif
        SeqStates ss;
        ss.snap_fmt = (int) snap_dtype_;
        ss.snap_ovf = d_snap_ovf_;
        for (int i = 0, m; i < n && ss.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == s) ++m;
            void* snap = rows_of_[i].snap;
            ss.first[ss.n] = i;
            ss.rows[ss.n] = m;
            ss.state[ss.n] = seq_state(s, B.ple_hist);
            ss.snap[ss.n++] = snap ? snap_ptr(snap, (size_t) (B.ple_hist - state_)) : nullptr;
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (step_ro_verify_ && batch_ple_ro_in_ && n <= kBatchRoMaxRows) {
            q4_ple_conv_res_segs_ro(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), ss, batch_ple_ro_in_, r_, hc_dim_,
                                    ple_conv_k_, ple_dil_, st_);
            return;
        }
#endif
        if (n <= SeqStates::kMax) {
            q4_ple_conv_res_seqs(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), ss, r_, hc_dim_, ple_conv_k_, ple_dil_, st_);
        } else {
            for (int i = 0, m; i < n; i += m) {
                const int s = rows_of_[i].seq;
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == s) ++m;
                void* snap = rows_of_[i].snap;
                const size_t off = (size_t) i * (size_t) hc_dim_;
                q4_ple_conv_res(ple_conv_in_ + off, ple_gated_ + off, fp(B.ple_conv1d),
                                seq_state(s, B.ple_hist), r_ + off, hc_dim_, ple_conv_k_, ple_dil_, m, st_,
                                snap ? snap_ptr(snap, (size_t) (B.ple_hist - state_)) : nullptr, snap_stride_,
                                snap ? 1u : 0u, (int) snap_dtype_, d_snap_ovf_);
            }
        }
    } else {
#if !defined(STRATA_GPU_SYCL)
        if (tree_verify_ && ple_ro_in_ && d_tree_) {
            q4_ple_conv_res_ro_tree(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, ple_ro_in_, r_,
                                    d_tree_, hc_dim_, ple_conv_k_, ple_dil_, n, st_);
            return;
        }
#endif
        if (ro_verify_ && ple_ro_in_) {
            q4_ple_conv_res_ro(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, ple_ro_in_, r_,
                               hc_dim_, ple_conv_k_, ple_dil_, n, st_);
            return;
        }
        q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
                        n, st_, snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.ple_hist - state_)) : nullptr, snap_stride_,
                        snap_bits_, (int) snap_dtype_, d_snap_ovf_);
    }
}

// ---- PLE Background Page Warmup & Mixed-Type Projection Helper ----

void Qwen4::on_loaded() {
    all_card_routed_ = true;
    for (int il = lo_; il < hi_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.moe && (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
                      !kernels::native_mmvq_ids_supported((int) L.u_type) ||
                      !kernels::native_mmvq_ids_supported((int) L.d_type))) {
            all_card_routed_ = false;
            break;
        }
    }
    fdec_xor_warmup(device_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    q4_seg_attn_warmup(device_);
#if !defined(STRATA_USE_HIP)
    q4_qsa_v3_warmup(device_);
#endif
    if (!basinkv_on() && kv_ring() == 0 && n_attn_slots_ > 0 && sequences() > 0 && sequences() <= 255) {
        const int n_seq = sequences();
        std::vector<QsaSegSlot> h_slots((size_t) n_attn_slots_ * (size_t) n_seq);
        for (const CacheSlot& S : slots_) {
            if (S.seg_idx < 0 || S.seg_idx >= n_attn_slots_) continue;
            for (int s = 0; s < n_seq; ++s) {
                QsaSegSlot& dst = h_slots[(size_t) S.seg_idx * (size_t) n_seq + (size_t) s];
                if (nvfp4_kv()) {
                    dst.k_primary = seq_buf(s, S.k_nvfp4);
                    dst.v_primary = seq_buf(s, S.v_nvfp4);
                } else if (opt_.kv_format == KvFmt::kQ4_0) {
                    dst.k_primary = seq_buf(s, S.k_q4);
                    dst.v_primary = seq_buf(s, S.v_q4);
                    dst.k_aux = seq_buf(s, S.k_scales);
                    dst.v_aux = seq_buf(s, S.v_scales);
                    dst.k_q8_shadow = (int8_t*) seq_buf(s, S.k_codes);
                    dst.v_q8_shadow = (int8_t*) seq_buf(s, S.v_codes);
                } else if (opt_.kv_format == KvFmt::kQ8_0) {
                    dst.k_primary = seq_buf(s, S.k_codes);
                    dst.v_primary = seq_buf(s, S.v_codes);
                    dst.k_aux = seq_buf(s, S.k_scales);
                    dst.v_aux = seq_buf(s, S.v_scales);
                } else {
                    dst.k_primary = seq_buf(s, S.keys);
                    dst.v_primary = seq_buf(s, S.vals);
                }
                if (S.idx_pool) dst.idx_pool = (float*) seq_buf(s, S.idx_pool);
                if (S.idx_raw_ring) dst.idx_raw_ring = (float*) seq_buf(s, S.idx_raw_ring);
            }
        }
        d_seg_slots_ = (QsaSegSlot*) dmalloc(h_slots.size() * sizeof(QsaSegSlot), "QsaSegSlot table");
        h2d(d_seg_slots_, h_slots.data(), h_slots.size() * sizeof(QsaSegSlot));
        sync_st("QsaSegSlot");
        seg_slot_stride_ = n_seq;
    }
#endif
#if !defined(STRATA_GPU_METAL)
    if (mega_graph_ && all_cached() && !split_ && opt_.batch == 0 && (df2_ || dmtp_) && tok_embd_ && tok_row_ > 0) {
        const size_t emb_bytes = (size_t) n_vocab_ * tok_row_;
        bool type_ok = false;
        switch (tok_type_) {
        case 0u: case 1u: case 2u: case 6u: case 8u:
        case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
            type_ok = true;
            break;
        default:
            break;
        }
        size_t free_b = 0, total_b = 0;
        if (type_ok && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > emb_bytes + (size_t(512) << 20)) {
            d_tok_embd_ = dmalloc(emb_bytes, "MEGA_GRAPH device token_embd");
            h2d(d_tok_embd_, tok_embd_, emb_bytes);
            sync_st("mega tok_embd upload");
            std::string err;
            if (df2_) {
                if (df2_->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err) &&
                    df2_->prepare(df2_->landing(), err)) {
                    cudaEvent_t ev = nullptr;
                    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_mega_verify");
                    ev_mega_verify_ = ev;
                    std::fprintf(stderr,
                                 "strata-poly: qwen4: STRATA_POLY_MEGA_GRAPH=1 active for DFlash2 "
                                 "(device token_embd=%.1f MiB, verify->draft event chaining)\n",
                                 (double) emb_bytes / 1048576.0);
                } else {
                    std::fprintf(stderr, "strata-poly: qwen4: MEGA_GRAPH DFlash2 bind failed (%s); falling back\n",
                                 err.c_str());
                }
            }
            if (dmtp_) {
                if (dmtp_->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err) && dmtp_->prepare(err)) {
                    h_tok_one_ = (int32_t*) hmalloc(sizeof(int32_t), "mega tok_one host");
                    d_tok_one_ = (int32_t*) dmalloc(sizeof(int32_t), "mega tok_one dev");
                    std::fprintf(stderr,
                                 "strata-poly: qwen4: STRATA_POLY_MEGA_GRAPH=1 active for DMTP "
                                 "(device token_embd=%.1f MiB, zero host sync MTP->DMTP chaining)\n",
                                 (double) emb_bytes / 1048576.0);
                } else {
                    std::fprintf(stderr, "strata-poly: qwen4: MEGA_GRAPH DMTP bind failed (%s); falling back\n",
                                 err.c_str());
                }
            }
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr,
                         "strata-poly: qwen4: STRATA_POLY_MEGA_GRAPH=1 skipped (need %.1f MiB + 512 MiB free for "
                         "device token_embd, %.1f MiB free)\n",
                         (double) emb_bytes / 1048576.0, (double) free_b / 1048576.0);
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Auto-enable 4-bit bit-plane LM head AFTER fill_expert_cache() when all experts are resident and >=512 MiB
    // free VRAM remains (never steals expert cache slots on partial-VRAM cards; STRATA_POLY_LM_HEAD_SM120=0 disables).
    if (!lm_head_sm120_ && all_cached() && output_.p && output_.scale == 1.0f &&
        output_.n_in > 0 && output_.n_out > 0 && (output_.n_in & 255) == 0 && q4_lm_head_sm120_supported()) {
        const char* lv = std::getenv("STRATA_POLY_LM_HEAD_SM120");
        const int t = (int) output_.type;
#if defined(STRATA_USE_HIP)
        const bool type_auto_ok = (t == 14 || t == 8) || (lv && lv[0] == '1');
#else
        const bool type_auto_ok = true;
#endif
        if (!(lv && lv[0] == '0') && type_auto_ok) {
            const size_t est = q4_lm_head_sm120_estimate_bytes(t, output_.n_in, output_.n_out);
            size_t free_b = 0, total_b = 0;
            if (est > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                if (vram_physical_) free_b = sizing_free_bytes(free_b);
                if (free_b >= est + (size_t(512) << 20)) {
                    lm_head_sm120_ = q4_lm_head_sm120_create(t, output_.p, output_.n_in, output_.n_out);
                    if (lm_head_sm120_) {
                        std::fprintf(stderr,
                                     "strata-poly: qwen4: bit-plane LM head active (type=%d, %dx%d, %.1f MiB, post-cache)\n",
                                     t, output_.n_out, output_.n_in, q4_lm_head_sm120_bytes(lm_head_sm120_) / 1048576.0);
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#endif
#if defined(STRATA_GPU_METAL)
    // Register zero-copy GPU PLE FIRST (in case coalescing with token_embd updates d_tok_embd_),
    // then rebind DFlash2 with the final stable d_tok_embd_ GPU pointer.
    if (metal_gpu_ple_enabled() && has_ple_ && runs(ple_layer_) && !ple_reader_ && ple_table_ && d_ple_ctx_ &&
        q4_metal_gather_type_supported(ple_type_)) {
        const size_t ple_bytes = (size_t) ple_table_rows_ * ple_row_bytes_;
        metal_register_nocopy(&d_ple_table_, ple_table_, ple_bytes, size_t(4) << 30, "PLE table");
    }
    if (df2_ && d_tok_embd_) {
        std::string err;
        bool bound_ok = false;
        switch (tok_type_) {
        case 0u: case 1u: case 2u: case 6u: case 8u:
        case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
            bound_ok = df2_->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err);
            break;
        default:
            if (q4_metal_gather_type_supported(tok_type_)) {
                const void* dev = d_tok_embd_;
                const uint32_t tt = tok_type_;
                const size_t trow = tok_row_;
                const uint64_t nv = (uint64_t) n_vocab_;
                const int ne = n_embd_;
                bound_ok = df2_->bind_embed_fn(
                    [dev, tt, trow, nv, ne](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                        q4_embed_gather(dev, tt, trow, nv, tok_dev, out_dev, ne, 1, n, 1.0f, stream);
                    },
                    err);
            }
            break;
        }
        if (bound_ok) {
            if (!df2_->prepare(df2_->landing(), err)) {
                throw std::runtime_error("failed to re-prepare DFlash2 graphs after GPU embed bind: " + err);
            }
            if (df2_early_commit_) {
                std::string werr;
                if (!df2_->warm_commit(werr)) {
                    df2_early_commit_ = false;
                    std::fprintf(stderr, "strata-poly: DFlash2 early commit re-warm failed (%s); disabled\n",
                                 werr.c_str());
                }
            }
            std::fprintf(stderr, "strata-poly: DFlash2 bound zero-copy GPU token_embd (type=%u)\n", tok_type_);
        }
    }
#endif
#if !defined(STRATA_GPU_SYCL)
    if (tree_en_ && !tree_force_ && !all_cached()) {
        std::string err;
        if (df2_ && df2_->tree_mode()) {
            df2_->set_tree_mode(false, tree_temp_, tree_decay_, tree_width_);
            (void) df2_->prepare(df2_->landing(), err);
        }
        if (dmtp_ && dmtp_->tree_mode()) {
            dmtp_->set_tree_mode(false, tree_temp_, tree_decay_, tree_width_);
            (void) dmtp_->prepare(err);
        }
    }
#endif
    if (has_ple_ && runs(ple_layer_) && !ple_reader_) start_ple_warmer();
}

void Qwen4::start_ple_warmer() {
    if (!has_ple_ || ple_direct_ || ple_reader_ || !ple_table_ || ple_table_rows_ == 0 || ple_row_bytes_ == 0 ||
        ple_warmer_.active())
        return;
    const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
    const size_t avail = host_ram_available();
    const size_t pending_cold = pending_cold_expert_ram_bytes();
    const size_t conv_cache = conversation_cache_ram_bytes();
    // Only warm once load() has finished sizing VRAM/RAM experts and only when the host comfortably
    // holds the entire PLE table alongside pending cold routed experts, conversation cache, and >= 4 GiB headroom.
    if (!should_warm_ple_table(avail, total, pending_cold, conv_cache)) return;
    constexpr size_t kChunk = size_t(4) << 20;
    const size_t pg = ple_os_page_bytes();
#if defined(_WIN32)
    // On Windows, release each warmed chunk from the active Working Set to the Standby List so
    // warmed PLE pages stay hot in Standby RAM without pinning active WS or starving ullAvailPhys.
    auto release_chunk = [](const uint8_t* p, size_t n) { (void) drop_ple_mmap_pages(p, n); };
    (void) ple_warmer_.start(ple_table_, total, pg, kChunk, nullptr, release_chunk);
#else
    auto willneed = [](const uint8_t* p, size_t n) { ple_advise_willneed(p, n); };
    (void) ple_warmer_.start(ple_table_, total, pg, kChunk, willneed, nullptr);
#endif
}

void Qwen4::stop_ple_warmer() {
    ple_warmer_.stop();
}

size_t Qwen4::drop_ple_pages(size_t target_bytes) {
    if (target_bytes == 0 || !has_ple_ || ple_direct_ || ple_reader_ || !ple_table_ || ple_table_rows_ == 0 ||
        ple_row_bytes_ == 0) {
        ple_warmer_.stop();
        return 0;
    }
#if defined(STRATA_GPU_METAL)
    if (d_ple_table_) {
        ple_warmer_.stop();
        return 0;
    }
#endif
    const size_t total = saturating_mul_sz((size_t) ple_table_rows_, ple_row_bytes_);
    const bool force = (target_bytes == SIZE_MAX);
    return ple_warmer_.drop_pages(ple_table_, total, force,
                                  [](const uint8_t* p, size_t n) { return drop_ple_mmap_pages(p, n); });
}

size_t Qwen4::shrink_arch_host_ram(size_t target_bytes) {
    return drop_ple_pages(target_bytes);
}

bool Qwen4::lin_mixed(const Dev* const* ws, float* const* ys, int count, int n) {
#if defined(STRATA_GPU_METAL)
    static const int lin_mixed_env = [] {
        const char* v = std::getenv("STRATA_METAL_LIN_MIXED");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    const bool enabled = lin_mixed_env >= 0 ? (lin_mixed_env != 0) : metal_detail::hw_topo().is_apple10;
    if (!enabled || !opt_.metal_optimize || !xq_ || n < 1 || n > 8 || count < 2 || count > 8) return false;
    const int n_in = ws[0]->n_in;
    const int t0 = (int) ws[0]->type;
    kernels::NativeMmvqMany m{};
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->type == kTypeF32 || w->type == kTypeBF16 || w->scale != 1.0f || w->n_in != n_in ||
            (int) w->type != t0)
            return false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
    }
    m.count = count;
    if (n == 1) {
        if (kernels::native_mmvq_many_fits(t0, m, n_in)) {
            kernels::native_mmvq_many(t0, m, n_in, st_);
            return true;
        }
        return false;
    }
    if (kernels::native_mmvq_many_rows_fits(t0, m, n_in, n)) {
        kernels::native_mmvq_many_rows(t0, m, n_in, n, st_);
        return true;
    }
    return false;
#else
    if (n < 1 || count < 2 || count > 8) return false;
    const int n_in = ws[0]->n_in;
#if !defined(STRATA_GPU_SYCL)
    {
        bool all_q8p = true;
        for (int i = 0; i < count; ++i) {
            if (!ws[i] || !ws[i]->p || ws[i]->type != prefill_q8::kTypeQ8Planes || ws[i]->n_in != n_in) {
                all_q8p = false;
                break;
            }
        }
        if (all_q8p) {
            if (n >= 32 && count <= prefill_q8::kMaxSegments && dense_tc_ && !recording_) {
                const void* wp[prefill_q8::kMaxSegments];
                float sc[prefill_q8::kMaxSegments];
                int no[prefill_q8::kMaxSegments];
                for (int i = 0; i < count; ++i) {
                    wp[i] = ws[i]->p;
                    sc[i] = ws[i]->scale;
                    no[i] = ws[i]->n_out;
                }
                if (dense_tc_->mul_q8_planes_multi(wp, sc, no, ys, count, n_in, xn_, n, st_)) return true;
            }
            if (xq_ && (n < 32 || !dense_tc_ || recording_) && count <= prefill_q8::kMaxDecodeMats) {
                prefill_q8::DecodeMat dm[prefill_q8::kMaxDecodeMats];
                for (int i = 0; i < count; ++i) dm[i] = {ws[i]->p, ys[i], ws[i]->n_out, ws[i]->scale};
                prefill_q8::mmvq_multi(dm, count, xq_, n_in, n, st_);
                return true;
            }
            return false;
        }
    }
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (!xq_ || n > 16) return false;
#else
    if (!xq_ || n > 8) return false;
#endif
    kernels::NativeMmvqMany m{};
    int types[8];
    bool same_type = true;
    const int b6 = kernels::native_mmvq_b6_rows();
    bool has_large_b6 = false;
    for (int i = 0; i < count; ++i) {
        const Dev* w = ws[i];
        if (!w || !w->p || w->type == kTypeF32 || w->type == kTypeBF16 ||
#if !defined(STRATA_GPU_SYCL)
            w->type == prefill_q8::kTypeQ8Planes ||
#endif
            w->scale != 1.0f || w->n_in != n_in)
            return false;
        const int tp = (int) w->type;
        if (b6 > 0 && n >= 2 && w->n_out >= 1024 && (tp == 12 || tp == 13 || tp == 14 || tp == 23))
            has_large_b6 = true;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq_;
        m.y[i] = ys[i];
        m.n_out[i] = w->n_out;
        types[i] = tp;
        same_type = same_type && (tp == types[0]);
    }
    m.count = count;
#if defined(STRATA_POLY_HIP_F16_WMMA)
    if (same_type && types[0] == 8 && count <= 6 && hip_q8_gemv_enabled()) {
        HipQ8Many hm{};
        hm.count = count;
        for (int i = 0; i < count; ++i) {
            hm.w[i] = m.w[i];
            hm.y[i] = m.y[i];
            hm.n_out[i] = m.n_out[i];
        }
        if (hip_q8_mmvq_many_ahead(hm, xq_, n_in, n, st_)) return true;
    }
    if (n > 8) return false;
#endif
    if (n == 1) {
        if (same_type && kernels::native_mmvq_many_fits(types[0], m, n_in)) {
            kernels::native_mmvq_many(types[0], m, n_in, st_);
            return true;
        }
        if (kernels::native_mmvq_mixed_fits(types, m, n_in))
            return kernels::native_mmvq_mixed(types, m, n_in, st_);
        return false;
    }
    if (count == 2 && same_type &&
        kernels::native_mmvq_pair(types[0], m.w[0], m.w[1], xq_, m.y[0], m.y[1], n_in, m.n_out[0], n, st_, m.n_out[1]))
        return true;
    if (!has_large_b6 && kernels::native_mmvq_mixed_rows_fits(types, m, n_in, n))
        return kernels::native_mmvq_mixed_rows(types, m, n_in, n, st_);
    return false;
#endif
}

// ---- Gated Delta Net (sigmoid output gate) ----

void Qwen4::gdn(Block& B, CacheSlot& S, int n) {
    // Fast fused decode/verify/step path (merged qkv_gate + beta_alpha, s_dim == 128):
    // replaces 2x q4_split_2d + conv4_silu(_seqs) + gdn_norm + gdn_gates + gdn_state(_seqs) + gdn_out + B.wo Q8_1 quant
    // (8 launches -> 3 launches, eliminating 150 launches/step and all intermediate split/quant DRAM traffic).
    // On Metal, also serves wide-M read-only verify up to gdn_ro_max_rows_ (<= 64); multi-seq rows > SeqStates::kMax
    // fall through to the safe fits-checked block below (lines 4295+) so >16 sequences are never silently truncated.
    const bool wide_ro_gdn = ro_verify_ && d_gdn_ro_ && S.gdn_ro_idx >= 0 && n <= gdn_ro_max_rows_ &&
                             (!rows_of_ || n <= SeqStates::kMax);
    if (B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && !step_ro_verify_ &&
#if defined(STRATA_GPU_METAL)
        (n < 16 || wide_ro_gdn) && (!rows_of_ || n <= SeqStates::kMax)
#else
        (n < 16 || (!rows_of_ && wide_ro_gdn)) && (!rows_of_ || n <= SeqStates::kMax)
#endif
    ) {
        const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
        float* ys[2] = {qkv_gate_, beta_alpha_};
        if (!lin_mixed(ws, ys, 2, n)) {
#if defined(STRATA_GPU_METAL)
            const bool par_gdn = q4_metal_parallel_waves_enabled() && n < kStageRows && xq_ != nullptr &&
                                 B.wqkv_gate.scale == 1.0f && B.beta_alpha.scale == 1.0f;
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_gdn);
#endif
            lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
            lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        }
        const bool q_wo = mat_uses_q8_1(B.wo, n) && (d_inner_ % 32 == 0);
        if (rows_of_) {
            SeqStates conv, delta;
            conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
            conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
            for (int i = 0, m; i < n && conv.n < SeqStates::kMax; i += m) {
                const int s = rows_of_[i].seq;
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == s) ++m;
                void* snap = rows_of_[i].snap;
                for (SeqStates* q : {&conv, &delta}) {
                    q->first[q->n] = i;
                    q->rows[q->n] = m;
                }
                conv.state[conv.n] = seq_state(s, S.past);
                conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (S.past - state_)) : nullptr;
                delta.state[delta.n] = seq_state(s, S.s);
                delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (S.s - state_)) : nullptr;
            }
#if defined(STRATA_GPU_METAL)
            if (ro_verify_ && d_gdn_ro_ && S.gdn_ro_idx >= 0 && n <= gdn_ro_max_rows_) {
                const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
                q4_gdn_decode_fused_seqs_ro(qkv_gate_, beta_alpha_, fp(B.conv), conv,
                                            rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                                            fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            } else {
                q4_gdn_decode_fused_seqs(qkv_gate_, beta_alpha_, fp(B.conv), conv, qkv_, alpha_, beta_,
                                         fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_stride_);
            }
#else
            q4_gdn_decode_fused_seqs(qkv_gate_, beta_alpha_, fp(B.conv), conv, qkv_, alpha_, beta_,
                                     fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                     s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
#endif
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
#if !defined(STRATA_GPU_SYCL)
        if (tree_verify_ && d_gdn_ro_ && d_tree_ && S.gdn_ro_idx >= 0) {
            const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
            q4_gdn_decode_fused_ro_tree(qkv_gate_, beta_alpha_, fp(B.conv), S.past,
                                        rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                                        fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr, d_tree_,
                                        s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
#endif
        if (ro_verify_ && d_gdn_ro_ && S.gdn_ro_idx >= 0) {
            const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
            q4_gdn_decode_fused_ro(qkv_gate_, beta_alpha_, fp(B.conv), S.past,
                                   rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                                   fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                   s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
        q4_gdn_decode_fused(qkv_gate_, beta_alpha_, fp(B.conv), S.past, qkv_, alpha_, beta_,
                            fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                            snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.past - state_)) : nullptr,
                            snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.s - state_)) : nullptr,
                            snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
        return;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Multi-sequence fused GDN decode for concurrent batch steps (STRATA_POLY_MULTI_SEG_ATTN=1):
    // replaces 2x q4_split_2d + conv4_silu_seqs + gdn_step_seqs_sigmoid + separate B.wo Q8_1 quant
    // (7 launches -> 3 launches across up to 32 concurrent sequences / 64 rows with --batch-mtp).
    if (rows_of_ && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 &&
        (step_ro_verify_ || (snap_dtype_ == SnapDtype::kF32 && q4_multi_seg_attn_enabled()))) {
        Q4GdnSegs segs{};
        bool fit = true;
        for (int i = 0, m; i < n; i += m) {
            if (segs.n_segs >= Q4GdnSegs::kMax) {
                fit = false;
                break;
            }
            const int s = rows_of_[i].seq;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == s) ++m;
            float* snap = static_cast<float*>(rows_of_[i].snap);
            const int k = segs.n_segs++;
            segs.first[k] = i;
            segs.rows[k] = m;
            segs.past[k] = seq_state(s, S.past);
            segs.state[k] = seq_state(s, S.s);
            segs.snap_past[k] = snap ? snap + (S.past - state_) : nullptr;
            segs.snap_state[k] = snap ? snap + (S.s - state_) : nullptr;
        }
        if (fit) {
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {qkv_gate_, beta_alpha_};
            if (!lin_mixed(ws, ys, 2, n)) {
                lin_pair(B.wqkv_gate, B.beta_alpha, xn_, qkv_gate_, beta_alpha_, n, xq_);
            }
            const bool q_wo = mat_uses_q8_1(B.wo, n) && (d_inner_ % 32 == 0);
            if (step_ro_verify_ && d_batch_gdn_ro_ && S.gdn_ro_idx >= 0 &&
                (size_t) S.gdn_ro_idx < h_batch_gdn_ro_.size()) {
                const Q4BatchGdnRoLayer& rl = h_batch_gdn_ro_[(size_t) S.gdn_ro_idx];
                q4_gdn_decode_fused_seqs_ro(qkv_gate_, beta_alpha_, fp(B.conv), segs, rl.raw_qkv, rl.qkv, rl.alpha,
                                            rl.beta, fp(B.dt), fp(B.a), fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            } else {
                q4_gdn_decode_fused_seqs(qkv_gate_, beta_alpha_, fp(B.conv), segs, qkv_, alpha_, beta_,
                                         fp(B.dt), fp(B.a), fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            }
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
    }
#elif defined(STRATA_GPU_METAL)
    if (rows_of_ && (opt_.metal_optimize || ro_verify_) && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n <= 32) {
        SeqStates conv, delta;
        conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
        conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
        bool fits = true;
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == s) ++m;
            if (conv.n >= 16) {
                fits = false;
                break;
            }
            void* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, S.past);
            conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (S.past - state_)) : nullptr;
            delta.state[delta.n] = seq_state(s, S.s);
            delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (S.s - state_)) : nullptr;
        }
        if (fits && conv.n >= 1 && conv.n <= 16) {
            const Dev* ws[2] = {&B.wqkv_gate, &B.beta_alpha};
            float* ys[2] = {qkv_gate_, beta_alpha_};
            if (!lin_mixed(ws, ys, 2, n)) {
                lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
                lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
            }
            const bool q_wo = B.wo.p && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
                              !(mmq_ && n >= kStageRows && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in)) &&
                              (d_inner_ % 32 == 0);
            if (ro_verify_ && d_gdn_ro_ && S.gdn_ro_idx >= 0 && n <= gdn_ro_max_rows_) {
                const Q4GdnRoLayer& rl = h_gdn_ro_[(size_t) S.gdn_ro_idx];
                q4_gdn_decode_fused_seqs_ro(qkv_gate_, beta_alpha_, fp(B.conv), conv,
                                            rl.raw_qkv, rl.qkv, rl.alpha, rl.beta,
                                            fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                            s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            } else {
                q4_gdn_decode_fused_seqs(qkv_gate_, beta_alpha_, fp(B.conv), conv, qkv_, alpha_, beta_,
                                         fp(B.dt), fp(B.a), delta, fp(B.o_norm), gated_, q_wo ? q8_ : nullptr,
                                         s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_stride_);
            }
            lin(B.wo, gated_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
    }
#endif

    float* proj = proj_;
    float* z = z_;
    std::optional<SameX> same;   // the projections of xn_ below (the splits write proj_, z_, beta_ and alpha_ only)
    same.emplace(*this);
    float* alpha = alpha_;
    float* beta = beta_;
    if (B.wqkv_gate.p && B.beta_alpha.p) {
        lin_pair(B.wqkv_gate, B.beta_alpha, xn_, qkv_gate_, beta_alpha_, n, xq_);
    } else {
        if (B.wqkv_gate.p) {
            lin(B.wqkv_gate, xn_, qkv_gate_, n, xq_);
        } else {
            lin_pair(B.wqkv, B.wz, xn_, proj_, z_, n, xq_);
        }
        if (B.beta_alpha.p) {
            lin(B.beta_alpha, xn_, beta_alpha_, n, xq_);
        } else {
            lin_pair(B.alpha, B.beta, xn_, alpha_, beta_, n, xq_);
        }
    }

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Fused chunk-16 GDN prompt recurrence (STRATA_POLY_GDN_PROMPT; default ON on CUDA SM80+ and HIP gfx11/gfx12):
    // reads qkv_gate_ and beta_alpha_ directly (skipping both q4_split_2d launches) and reuses dead qkv_ as scratch.
    if (!rows_of_ && !recording_ && !snap_bits_ && n >= 16 && q4_gdn_prompt_enabled()) {
        const float* qkv_src = B.wqkv_gate.p ? qkv_gate_ : proj_;
        const int qkv_str = B.wqkv_gate.p ? (conv_dim_ + d_inner_) : conv_dim_;
        const float* z_src = B.wqkv_gate.p ? (qkv_gate_ + conv_dim_) : z_;
        const int z_str = B.wqkv_gate.p ? (conv_dim_ + d_inner_) : d_inner_;
        // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
        const float* a_src = B.beta_alpha.p ? (beta_alpha_ + v_heads_) : alpha_;
        const float* b_src = B.beta_alpha.p ? beta_alpha_ : beta_;
        const int ab_str = B.beta_alpha.p ? (2 * v_heads_) : v_heads_;
        if (q4_gdn_prompt_fused(qkv_src, qkv_str, z_src, z_str, a_src, b_src, ab_str,
                                fp(B.conv), S.past, fp(B.dt), fp(B.a), S.s, fp(B.o_norm), gated_,
                                alpha_, beta_, qkv_, (size_t) buf_rows_ * (size_t) conv_dim_ * sizeof(float),
                                s_dim_, v_heads_, k_heads_, n, rms_eps_, true, st_)) {
            lin(B.wo, gated_, ao_, n);
            return;
        }
    }
#endif

#if defined(STRATA_GPU_METAL)
    const bool metal_strided = metal_gdn_strided_enabled();
    int x_stride = 0;
    int z_stride = 0;
    int ab_stride = 0;
    if (metal_strided) {
        if (B.wqkv_gate.p) {
            proj = qkv_gate_;
            z = qkv_gate_ + conv_dim_;
            x_stride = conv_dim_ + d_inner_;
            z_stride = conv_dim_ + d_inner_;
        }
        if (B.beta_alpha.p) {
            // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
            beta = beta_alpha_;
            alpha = beta_alpha_ + v_heads_;
            ab_stride = 2 * v_heads_;
        }
    } else
#endif
    {
        if (B.wqkv_gate.p) {
            if (n == 1) {
                proj = qkv_gate_;
                z = qkv_gate_ + conv_dim_;
            } else {
                q4_split_2d(qkv_gate_, proj_, z_, conv_dim_, d_inner_, n, st_);
            }
        }
        if (B.beta_alpha.p) {
            // CRITICAL: ssm_beta_alpha.weight stores beta FIRST [0..v_heads-1], alpha SECOND [v_heads..2*v_heads-1]!
            if (n == 1) {
                beta = beta_alpha_;
                alpha = beta_alpha_ + v_heads_;
            } else {
                q4_split_2d(beta_alpha_, beta_, alpha_, v_heads_, v_heads_, n, st_);
            }
        }
    }
    same.reset();

    if (rows_of_) {
#if !defined(STRATA_GPU_METAL)
        SeqStates conv, delta;
        conv.snap_fmt = delta.snap_fmt = (int) snap_dtype_;
        conv.snap_ovf = delta.snap_ovf = d_snap_ovf_;
        for (int i = 0, m; i < n && conv.n < SeqStates::kMax; i += m) {
            const int s = rows_of_[i].seq;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == s) ++m;
            void* snap = rows_of_[i].snap;
            for (SeqStates* q : {&conv, &delta}) {
                q->first[q->n] = i;
                q->rows[q->n] = m;
            }
            conv.state[conv.n] = seq_state(s, S.past);
            conv.snap[conv.n++] = snap ? snap_ptr(snap, (size_t) (S.past - state_)) : nullptr;
            delta.state[delta.n] = seq_state(s, S.s);
            delta.snap[delta.n++] = snap ? snap_ptr(snap, (size_t) (S.s - state_)) : nullptr;
        }
        if (n <= SeqStates::kMax) {
            conv4_silu_seqs(proj, conv, fp(B.conv), qkv_, conv_dim_, st_);
            gdn_step_seqs_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), delta, z, fp(B.o_norm), gated_,
                                  s_dim_, v_heads_, k_heads_, n, rms_eps_, st_);
            lin(B.wo, gated_, ao_, n);
            return;
        }
#endif
        for (int i = 0, m; i < n; i += m) {
            const int s = rows_of_[i].seq;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == s) ++m;
            void* snap = rows_of_[i].snap;
            const size_t c = (size_t) i * conv_dim_, h = (size_t) i * v_heads_, d = (size_t) i * d_inner_;
#if defined(STRATA_GPU_METAL)
            if (metal_strided) {
                const size_t eff_x_stride = (x_stride > 0) ? (size_t) x_stride : (size_t) conv_dim_;
                const size_t eff_z_stride = (z_stride > 0) ? (size_t) z_stride : (size_t) d_inner_;
                const size_t eff_ab_stride = (ab_stride > 0) ? (size_t) ab_stride : (size_t) v_heads_;
                conv4_silu_strided(proj + (size_t) i * eff_x_stride, x_stride, seq_state(s, S.past), fp(B.conv),
                                   qkv_ + c, conv_dim_, m, st_,
                                   snap ? snap_ptr(snap, (size_t) (S.past - state_)) : nullptr, snap_stride_,
                                   snap ? 1u : 0u, (int) snap_dtype_, d_snap_ovf_);
                gdn_step_sigmoid_strided(qkv_ + c, alpha + (size_t) i * eff_ab_stride,
                                         beta + (size_t) i * eff_ab_stride, ab_stride, fp(B.dt), fp(B.a),
                                         seq_state(s, S.s), z + (size_t) i * eff_z_stride, z_stride, fp(B.o_norm),
                                         gated_ + d, nullptr, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_,
                                         snap ? snap_ptr(snap, (size_t) (S.s - state_)) : nullptr, snap_stride_,
                                         snap ? 1u : 0u, (int) snap_dtype_, d_snap_ovf_);
            } else
#endif
            {
                conv4_silu(proj + c, seq_state(s, S.past), fp(B.conv), qkv_ + c, conv_dim_, m, st_,
                           snap ? snap_ptr(snap, (size_t) (S.past - state_)) : nullptr, snap_stride_, snap ? 1u : 0u,
                           (int) snap_dtype_, d_snap_ovf_);
                gdn_step_sigmoid(qkv_ + c, alpha + h, beta + h, fp(B.dt), fp(B.a), seq_state(s, S.s), z + d,
                                 fp(B.o_norm), gated_ + d, s_dim_, v_heads_, k_heads_, m, rms_eps_, st_,
                                 snap ? snap_ptr(snap, (size_t) (S.s - state_)) : nullptr, snap_stride_, snap ? 1u : 0u,
                                 (int) snap_dtype_, d_snap_ovf_);
            }
        }
        lin(B.wo, gated_, ao_, n);
        return;
    }

#if defined(STRATA_GPU_METAL)
    if (metal_strided) {
        const bool wo_takes_half =
            !recording_ && !in_step_ && n >= kStageRows && mqx_ != nullptr &&
            mm_rows_active(d_inner_) &&
            (size_t) n * (size_t) d_inner_ * sizeof(uint16_t) <= mqx_bytes_ &&
            B.wo.p != nullptr && B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 &&
            mmq_ && Mmq::fits((int) B.wo.type, B.wo.n_out, B.wo.n_in) &&
            !(half_sum_guard_ && Mmq::half_sums((int) B.wo.type)) &&
            !prompt_lent_ && !work_lent_;
        if (wo_takes_half) drop_held_x();
        if (snap_bits_ == 0 && !recording_ && n >= 64 &&
            gdn_conv4_step_sigmoid_strided_try(proj, x_stride, S.past, fp(B.conv), alpha, beta, ab_stride,
                                               fp(B.dt), fp(B.a), S.s, z, z_stride, fp(B.o_norm), gated_,
                                               wo_takes_half ? mqx_ : nullptr, s_dim_, v_heads_, k_heads_, n,
                                               rms_eps_, st_)) {
            if (wo_takes_half) {
                lin_half(B.wo, gated_, ao_, n, mqx_);
            } else {
                lin(B.wo, gated_, ao_, n);
            }
            return;
        }
        conv4_silu_strided(proj, x_stride, S.past, fp(B.conv), qkv_, conv_dim_, n, st_,
                           snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.past - state_)) : nullptr, snap_stride_,
                           snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        gdn_step_sigmoid_strided(qkv_, alpha, beta, ab_stride, fp(B.dt), fp(B.a), S.s, z, z_stride, fp(B.o_norm),
                                 gated_, wo_takes_half ? mqx_ : nullptr, s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                                 snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.s - state_)) : nullptr, snap_stride_,
                                 snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        if (wo_takes_half) {
            lin_half(B.wo, gated_, ao_, n, mqx_);
        } else {
            lin(B.wo, gated_, ao_, n);
        }
        return;
    }
#endif
    conv4_silu(proj, S.past, fp(B.conv), qkv_, conv_dim_, n, st_,
               snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.past - state_)) : nullptr, snap_stride_, snap_bits_,
               (int) snap_dtype_, d_snap_ovf_);
#ifdef STRATA_POLY_GDN_MMA
    if (!(gdn_mma_.enabled() && !recording_ &&
          gdn_mma_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), S.s, z, fp(B.o_norm), gated_,
                               s_dim_, v_heads_, k_heads_, n, rms_eps_, st_, snap_bits_ != 0)))
#endif
    gdn_step_sigmoid(qkv_, alpha, beta, fp(B.dt), fp(B.a), S.s, z, fp(B.o_norm), gated_,
                     s_dim_, v_heads_, k_heads_, n, rms_eps_, st_,
                     snap_bits_ ? snap_ptr(snap_at_, (size_t) (S.s - state_)) : nullptr, snap_stride_, snap_bits_,
                     (int) snap_dtype_, d_snap_ovf_);
    lin(B.wo, gated_, ao_, n);
}

// ---- IMRoPE positions (identical to Qwen3.5) ----

void Qwen4::turn_of(int64_t row, int32_t* thw) const {
    int64_t p = row;
    for (const Image& im : images_) {
        if (row < im.at) break;
        const int64_t ny = (im.n + im.nx - 1) / im.nx, span = std::max<int64_t>(im.nx, ny);
        if (row < im.at + im.n) {
            const int64_t k = row - im.at;
            thw[0] = (int32_t) (p - k);
            thw[1] = (int32_t) (p - k + k / im.nx);
            thw[2] = (int32_t) (p - k + k % im.nx);
            return;
        }
        p -= im.n - span;
    }
    thw[0] = thw[1] = thw[2] = (int32_t) p;
}

int64_t Qwen4::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

const int32_t* Qwen4::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

const int32_t* Qwen4::block_turns(int64_t pos, int n, int idx_block) {
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos - (idx_block - 1);
    });
    if (!pictures) return nullptr;
    for (int t = 0; t < n; ++t) {
        const int64_t p = pos + t;
        const int64_t first_p = std::max<int64_t>(0, p - (idx_block - 1));
        turn_of(first_p, h_blk_axes_.data() + (size_t) t * 3);
    }
    ck(cudaStreamSynchronize(cs(st_)), "block rotary positions");
    ck(cudaMemcpy(blk_axes_, h_blk_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
       "block rotary positions");
    return blk_axes_;
}

// ---- QSA / Full Attention & KV Cache ----

void Qwen4::idx_store_pool_raw(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
                               int idx_block, int64_t pos, int64_t turn0, int rows,
                               const long long* at, const int32_t* block_axes) const {
#if defined(STRATA_GPU_METAL)
    if (idx_pool_fp16()) {
        q4_idx_store_pool_f16(idx_kraw, w_k_norm, idx_raw_ring, static_cast<uint16_t*>(idx_pool),
                              idx_dim_, idx_block, n_rot_, theta_scale_, sections_,
                              pos, turn0, rows, rms_eps_, st_, at, block_axes);
        return;
    }
#endif
    q4_idx_store_pool(idx_kraw, w_k_norm, idx_raw_ring, static_cast<float*>(idx_pool),
                      idx_dim_, idx_block, n_rot_, theta_scale_, sections_,
                      pos, turn0, rows, rms_eps_, st_, at, block_axes);
}

void Qwen4::qsa_score_pool(const float* idx_q, const void* pool_base, float* score, int score_stride,
                           int max_blocks, int idx_block, int64_t pos, int rows, const long long* at) const {
#if defined(STRATA_GPU_METAL)
    if (idx_pool_fp16()) {
        q4_qsa_score_f16(idx_q, static_cast<const uint16_t*>(pool_base), score, score_stride, max_blocks,
                         idx_heads_, idx_dim_, idx_block, pos, rows, st_, at);
        return;
    }
#endif
    q4_qsa_score(idx_q, static_cast<const float*>(pool_base), score, score_stride, max_blocks,
                 idx_heads_, idx_dim_, idx_block, pos, rows, st_, at);
}

void Qwen4::idx_store_pool(Block& B, CacheSlot& S, int64_t pos, int n) {
    if (B.idx_block <= 0) return;
    int64_t first;
    turns(pos, n, &first);
    const int32_t* baxes = recording_ ? nullptr : block_turns(pos, n, B.idx_block);
    const long long* at = recording_ ? at_ : nullptr;
    idx_store_pool_raw(idx_kraw_, fp(B.idx_k_norm), S.idx_raw_ring, idx_pool_ptr(S),
                       B.idx_block, pos, first, n, at, baxes);
}

void Qwen4::attn_store(Block& B, CacheSlot& S, int64_t pos, int n, bool kv_proj_done, bool k_rope_done) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = (recording_ || tree_verify_) ? at_ : nullptr;
    if (!kv_proj_done) {
        const Dev* ws[2] = {&B.wk, &B.wv};
        float* ys[2] = {kraw_, v_};
        if (!lin_mixed(ws, ys, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    }
    if (!k_rope_done) {
#if !defined(STRATA_GPU_SYCL)
        if (tree_verify_ && at) {
            head_norm_rope_rows(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, n, rms_eps_,
                                st_, sections_, at + 1);
        } else
#endif
        {
            head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n,
                           rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        }
    }
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) throw std::logic_error("Qwen4 BasinKV: missing current sequence pool");
        if (!(recording_ && !direct_) && S.il == n_layer_) pool->pad_zeros_to(S.basin_layer, (int32_t) pos, st_);
        if (recording_ && !direct_) {
            const size_t kv_s = (size_t) n_kv_ * head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_graph_f32(S.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                                    at + 2 * t, st_);
        } else if (n == 1) {
            pool->append_decode_token_f32(S.basin_layer, k_, v_, (int32_t) pos, st_);
        } else if (!in_read_ && n <= 4) {
            // Decode / accepted-draft small append (e.g. draft_rows() on MTP layer 40): loop single-token
            // appends instead of append_prefill_chunk_f32(), which would trigger full hot-slab rebuilds + syncs.
            pool->sync_host_state(st_);
            if ((int32_t) pos < pool->seq_len(S.basin_layer))
                pool->truncate_layer(S.basin_layer, (int32_t) pos, st_);
            const size_t kv_s = (size_t) n_kv_ * head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_f32(S.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                              (int32_t) (pos + t), st_);
        } else {
            pool->append_prefill_chunk_f32(S.basin_layer, k_, v_, (int32_t) pos, n, st_, prefill_more_packs_);
        }
        return;
    }
    if (kv_ring() > 0) {
        if (recording_ && hk_recordable(B, n)) store_hk(S, n);   // the rows by kernels, reading the position the card holds
        else store_ring(S, pos, n, k_, v_);
        return;
    }
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
        if (at)
            q4_kv_store_nvfp4_at(k_, v_, S.k_nvfp4, S.v_nvfp4, n_kv_, head_dim_, at, n, 0, st_);
        else
            q4_kv_store_nvfp4(k_, v_, S.k_nvfp4, S.v_nvfp4, n_kv_, head_dim_, pos, n, st_);
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        if (at) {
            store_q4_at(k_, S.k_q4, kv_stride, at, n, 0, st_);
            store_q4_at(v_, S.v_q4, kv_stride, at, n, 0, st_);
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, kv_stride, n, st_, at);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, kv_stride, n, st_, at);
        } else {
            store_q4(k_, S.k_q4, kv_stride, pos, n, st_);
            store_q4(v_, S.v_q4, kv_stride, pos, n, st_);
            dequant_q4_to_q8(S.k_q4 + (size_t) pos * nb, S.k_codes + (size_t) pos * kv_stride,
                             S.k_scales + (size_t) pos * nb, kv_stride, n, st_);
            dequant_q4_to_q8(S.v_q4 + (size_t) pos * nb, S.v_codes + (size_t) pos * kv_stride,
                             S.v_scales + (size_t) pos * nb, kv_stride, n, st_);
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
#if defined(STRATA_GPU_METAL)
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
#endif
        if (at) {
            store_q8_at(k_, S.k_codes, S.k_scales, kv_stride, at, n, 0, st_, kv_rs_);
            store_q8_at(v_, S.v_codes, S.v_scales, kv_stride, at, n, 0, st_, kv_rs_);
        } else {
            store_q8(k_, S.k_codes, S.k_scales, kv_stride, pos, n, st_, kv_rs_);
            store_q8(v_, S.v_codes, S.v_scales, kv_stride, pos, n, st_, kv_rs_);
        }
    } else if (at) {
#if !defined(STRATA_GPU_METAL)
        if (q4_batch_kv_f16_enabled()) {
            q4_kv_append_f16_steps(S.keys, S.vals, k_, v_, kv_stride, pos, n, 0, st_, at);
        } else {
            store_f16_at(k_, S.keys, kv_stride, at, n, 0, st_);
            store_f16_at(v_, S.vals, kv_stride, at, n, 0, st_);
        }
#else
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
        store_f16_at(k_, S.keys, kv_stride, at, n, 0, st_);
        store_f16_at(v_, S.vals, kv_stride, at, n, 0, st_);
#endif
    } else {
#if !defined(STRATA_GPU_METAL)
        if (q4_batch_kv_f16_enabled()) {
            q4_kv_append_f16_steps(S.keys, S.vals, k_, v_, kv_stride, pos, n, 0, st_);
        } else {
            store_f16(k_, S.keys, kv_stride, pos, n, st_);
            store_f16(v_, S.vals, kv_stride, pos, n, st_);
        }
#else
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), q4_metal_parallel_waves_enabled());
        store_f16(k_, S.keys, kv_stride, pos, n, st_);
        store_f16(v_, S.vals, kv_stride, pos, n, st_);
#endif
    }
}

void Qwen4::store_ring(CacheSlot& B, int64_t pos, int n, const float* ks, const float* vs) {
    const int ring = kv_ring();
    const int kv_stride = n_kv_ * head_dim_;
    if (pos < prefetched_m_) prefetched_il_ = -1;
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                q4_kv_store_nvfp4(kf, vf, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, p0, step, st_);
                if (B.h_k_nvfp4) {
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) r0 * row, B.k_nvfp4 + (size_t) p0 * row,
                                       (size_t) step * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) r0 * row, B.v_nvfp4 + (size_t) p0 * row,
                                       (size_t) step * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                q4_kv_store_nvfp4(kf, vf, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, p0, n1, st_);
                q4_kv_store_nvfp4(kf + (size_t) n1 * kv_stride, vf + (size_t) n1 * kv_stride,
                                  B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, 0, n2, st_);
                if (B.h_k_nvfp4) {
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) r0 * row, B.k_nvfp4 + (size_t) p0 * row,
                                       (size_t) n1 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4 1");
                    ck(cudaMemcpyAsync(B.h_k_nvfp4 + (size_t) (r0 + n1) * row, B.k_nvfp4,
                                       (size_t) n2 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_nvfp4 2");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) r0 * row, B.v_nvfp4 + (size_t) p0 * row,
                                       (size_t) n1 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4 1");
                    ck(cudaMemcpyAsync(B.h_v_nvfp4 + (size_t) (r0 + n1) * row, B.v_nvfp4,
                                       (size_t) n2 * row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_nvfp4 2");
                }
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min({ring, n - s0, q4_stage_srows_});
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            store_q4(kf, q4_stage_k_, kv_stride, 0, step, st_);
            store_q4(vf, q4_stage_v_, kv_stride, 0, step, st_);
            if (p0 + step <= ring) {
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, step, st_);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, n1, st_);
                dequant_q4_to_q8(q4_stage_k_ + (size_t) n1 * nb, B.k_codes, B.k_scales, kv_stride, n2, st_);
                dequant_q4_to_q8(q4_stage_v_ + (size_t) n1 * nb, B.v_codes, B.v_scales, kv_stride, n2, st_);
            }
            if (B.h_k_q4) {
                ck(cudaMemcpyAsync((uint8_t*) B.h_k_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_k_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_q4");
                ck(cudaMemcpyAsync((uint8_t*) B.h_v_q4 + (size_t) r0 * q4_row, (const uint8_t*) q4_stage_v_,
                                   (size_t) step * q4_row, cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_q4");
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, step, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, step, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) step * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) step * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_q8(kf, B.k_codes, B.k_scales, kv_stride, p0, n1, st_);
                store_q8(vf, B.v_codes, B.v_scales, kv_stride, p0, n1, st_);
                store_q8(kf + (size_t) n1 * kv_stride, B.k_codes, B.k_scales, kv_stride, 0, n2, st_);
                store_q8(vf + (size_t) n1 * kv_stride, B.v_codes, B.v_scales, kv_stride, 0, n2, st_);
                if (B.h_k_codes) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.k_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.k_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.k_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_k_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.k_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h k_scales 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) r0 * crow,
                                       (const uint8_t*) B.v_codes + (size_t) p0 * crow, (size_t) n1 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_codes + (size_t) (r0 + n1) * crow,
                                       (const uint8_t*) B.v_codes, (size_t) n2 * crow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_codes 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) r0 * srow,
                                       (const uint8_t*) B.v_scales + (size_t) p0 * srow, (size_t) n1 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_v_scales + (size_t) (r0 + n1) * srow,
                                       (const uint8_t*) B.v_scales, (size_t) n2 * srow,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h v_scales 2");
                }
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            const float* kf = ks + (size_t) s0 * kv_stride;
            const float* vf = vs + (size_t) s0 * kv_stride;
#if !defined(STRATA_GPU_METAL)
            if (q4_batch_kv_f16_enabled()) {
#if !defined(STRATA_USE_HIP)
                q4_kv_append_f16_steps(B.keys, B.vals, kf, vf, kv_stride, r0, step, ring, st_, nullptr,
                                       B.h_keys, B.h_vals);
#else
                q4_kv_append_f16_steps(B.keys, B.vals, kf, vf, kv_stride, r0, step, ring, st_);
                if (B.h_keys) {
                    if (p0 + step <= ring) {
                        ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                           (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) step * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys");
                        ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                           (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) step * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals");
                    } else {
                        const int n1 = ring - p0, n2 = step - n1;
                        ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                           (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) n1 * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 1");
                        ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) (r0 + n1) * row,
                                           (const uint8_t*) B.keys, (size_t) n2 * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 2");
                        ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                           (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) n1 * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 1");
                        ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) (r0 + n1) * row,
                                           (const uint8_t*) B.vals, (size_t) n2 * row,
                                           cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 2");
                    }
                }
#endif
                continue;
            }
#endif
            if (p0 + step <= ring) {
                store_f16(kf, B.keys, kv_stride, p0, step, st_);
                store_f16(vf, B.vals, kv_stride, p0, step, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) step * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals");
                }
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                store_f16(kf, B.keys, kv_stride, p0, n1, st_);
                store_f16(vf, B.vals, kv_stride, p0, n1, st_);
                store_f16(kf + (size_t) n1 * kv_stride, B.keys, kv_stride, 0, n2, st_);
                store_f16(vf + (size_t) n1 * kv_stride, B.vals, kv_stride, 0, n2, st_);
                if (B.h_keys) {
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) r0 * row,
                                       (const uint8_t*) B.keys + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_keys + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.keys, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h keys 2");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) r0 * row,
                                       (const uint8_t*) B.vals + (size_t) p0 * row, (size_t) n1 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 1");
                    ck(cudaMemcpyAsync((uint8_t*) B.h_vals + (size_t) (r0 + n1) * row,
                                       (const uint8_t*) B.vals, (size_t) n2 * row,
                                       cudaMemcpyDeviceToHost, cs(st_)), "kv d2h vals 2");
                }
            }
        }
    }
    if (kv_store_ev_) ck(cudaEventRecord((cudaEvent_t) kv_store_ev_, cs(st_)), "kv_store_ev");
}

void Qwen4::start_kv_stage_dma(const CacheSlot& B, int buf, int64_t row0, int m, bool wait_store) {
    if (m <= 0) return;
    if (wait_store && kv_store_ev_) ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_store_ev_, 0), "wait kv store");
    ck(cudaStreamWaitEvent(cs(kv_stream_), (cudaEvent_t) kv_use_ev_[buf], 0), "wait kv stage free");
    KvStage& S = kv_stage_[buf];
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        ck(cudaMemcpyAsync(S.k_nvfp4, B.h_k_nvfp4 + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_nvfp4");
        ck(cudaMemcpyAsync(S.v_nvfp4, B.h_v_nvfp4 + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_nvfp4");
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        ck(cudaMemcpyAsync(S.k_q4, (const uint8_t*) B.h_k_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_q4");
        ck(cudaMemcpyAsync(S.v_q4, (const uint8_t*) B.h_v_q4 + (size_t) row0 * q4_row, (size_t) m * q4_row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_q4");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.k_codes, (const uint8_t*) B.h_k_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_codes");
        ck(cudaMemcpyAsync(S.k_scales, (const uint8_t*) B.h_k_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage k_scales");
        ck(cudaMemcpyAsync(S.v_codes, (const uint8_t*) B.h_v_codes + (size_t) row0 * crow, (size_t) m * crow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_codes");
        ck(cudaMemcpyAsync(S.v_scales, (const uint8_t*) B.h_v_scales + (size_t) row0 * srow, (size_t) m * srow,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage v_scales");
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        ck(cudaMemcpyAsync(S.keys, (const uint8_t*) B.h_keys + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage keys");
        ck(cudaMemcpyAsync(S.vals, (const uint8_t*) B.h_vals + (size_t) row0 * row, (size_t) m * row,
                           cudaMemcpyHostToDevice, cs(kv_stream_)), "kv stage vals");
    }
    ck(cudaEventRecord((cudaEvent_t) kv_ev_[buf], cs(kv_stream_)), "kv stage ready");
}

void Qwen4::prefetch_layer(int il, int n) {
    const int ring = kv_ring();
    if (ring <= 0 || rows_of_ || recording_ || shared_ahead_) return;
    const Block& B = blocks_[(size_t) il];
    const CacheSlot& S = active_slot(il);
    if (!B.gdn || S.next_attn_slot < 0 || pos_ + n <= ring) return;
    // Only prefetch linear cold chunks when the target attention layer will take the dense path.
    const CacheSlot& NS = slots_[(size_t) S.next_attn_slot];
    const Block& NB = blocks_[(size_t) NS.il];
    if (NB.idx_block > 0 && pos_ + n > qsa_dense_limit(NB.idx_block)) return;
    const int64_t cold = pos_ + n - ring;
    const int m0 = (int) std::min<int64_t>(cold, kv_stage_rows());
    if (prefetched_il_ == S.next_attn_slot && prefetched_m_ == m0) return;
    if (m0 <= pos_) {
        start_kv_stage_dma(NS, 0, 0, m0, false);
        prefetched_il_ = S.next_attn_slot;
        prefetched_m_ = m0;
    }
}

void Qwen4::attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                       bool whole, float* out, float* ml_out, bool fd) {
    const bool q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q, kc, vc, pos, n, score_, score_floats_, awork_, out, head_dim_, n_head_, n_kv_,
                     attn_scale_, st_, 0, 0, whole, kq8, vq8, kw, vw, q8 ? work_halves_ : 0, nullptr, ml_out);
        return;
    }
    if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                              score_floats_, st_, whole, ml_out)
                    : fdec_f16(q, kc, vc, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                               score_floats_, st_, whole, ml_out))))
        attend(q, kc, vc, pos, n, score_, chunk_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, whole,
               nullptr, 0, score_floats_, kq8, vq8, nullptr, score_floats_, ml_out);
}

void Qwen4::attn_stream_dense(CacheSlot& B, int slot_idx, int64_t pos, int n, const float* q, float* out) {
    const int ring = kv_ring();
    if (nvfp4_kv()) {
        if (pos + n <= ring) {
            if (n >= kStageRows && fattn_ &&
                fattn_nvfp4(q, B.k_nvfp4, B.v_nvfp4, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                            score_floats_, st_))
                return;
            if (n < kStageRows && fdec_ && fdec_xor_enabled() &&
                fdec_nvfp4(q, B.k_nvfp4, B.v_nvfp4, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                           score_, score_floats_, st_))
                return;
            q4_attend_nvfp4(q, B.k_nvfp4, B.v_nvfp4, pos, n, out, score_, score_floats_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_);
            return;
        }
        const int64_t total = pos + n;
        const int64_t cold = total - ring;
        const int stage_rows = kv_stage_rows();
        const size_t nvfp4_row = nvfp4_row_bytes();
        const size_t hq = (size_t) n_head_ * head_dim_;
        float* acc_ml = part_ml_;
        float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

        const auto eval_piece = [&](const uint8_t* kp, const uint8_t* vp, int64_t r0, int m, bool first_piece) {
            const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
            const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
            const int n_causal = t1 - t0;
            const int n_full = n - t1;
            if (n_causal > 0) {
                const float* q_sub = q + (size_t) t0 * hq;
                float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
                float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
                if (!(n_causal < kStageRows && fdec_ && fdec_xor_enabled() &&
                      fdec_nvfp4(q_sub, kp, vp, (pos + t0) - r0, n_causal, nullptr, 0, dst_out, head_dim_, n_head_,
                                 n_kv_, attn_scale_, score_, score_floats_, st_, false, dst_ml)))
                    q4_attend_nvfp4(q_sub, kp, vp, (pos + t0) - r0, n_causal, dst_out, score_, score_floats_,
                                    head_dim_, n_head_, n_kv_, attn_scale_, st_, false, nullptr, 0, 0, dst_ml);
                if (!first_piece)
                    merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                     n_causal, n_head_, head_dim_, st_);
            }
            if (n_full > 0) {
                const float* q_sub = q + (size_t) t1 * hq;
                float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
                float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
                if (!(n_full < kStageRows && fdec_ && fdec_xor_enabled() &&
                      fdec_nvfp4(q_sub, kp, vp, (int64_t) m - n_full, n_full, nullptr, 0, dst_out, head_dim_, n_head_,
                                 n_kv_, attn_scale_, score_, score_floats_, st_, true, dst_ml)))
                    q4_attend_nvfp4(q_sub, kp, vp, (int64_t) m - n_full, n_full, dst_out, score_, score_floats_,
                                    head_dim_, n_head_, n_kv_, attn_scale_, st_, true, nullptr, 0, 0, dst_ml);
                if (!first_piece)
                    merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                     n_full, n_head_, head_dim_, st_);
            }
        };

        const int m0 = (int) std::min<int64_t>(cold, stage_rows);
        const bool have_prefetch = prefetched_il_ == slot_idx && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
        prefetched_il_ = -1;
        if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
        for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
            const int buf = (int) (step_idx & 1);
            step = std::min<int64_t>(cold - c0, stage_rows);
            if (c0 + step < cold) {
                const int64_t next_c0 = c0 + step;
                const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
                start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
            }
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
            const KvStage& S = kv_stage_[buf];
            eval_piece(S.k_nvfp4, S.v_nvfp4, c0, (int) step, c0 == 0);
            ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
        }

        const int p0 = (int) (cold % ring);
        const int m1 = ring - p0;
        const int m2 = p0;
        eval_piece(B.k_nvfp4 + (size_t) p0 * nvfp4_row, B.v_nvfp4 + (size_t) p0 * nvfp4_row, cold, m1, false);
        if (m2 > 0) eval_piece(B.k_nvfp4, B.v_nvfp4, cold + m1, m2, false);
        return;
    }
    const bool q8 = codes_read();
    const bool fd = fdec_ && pos >= fdec_from_;
    if (pos + n <= ring) {
        const Kvq8 kq8{B.k_codes, B.k_scales}, vq8{B.v_codes, B.v_scales};
        if (n >= kStageRows) {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8 ? fattn_q8(q, kq8, vq8, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q, B.keys, B.vals, pos, n, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, score_floats_,
                             awork_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                             q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{}, kw, vw, q8 ? work_halves_ : 0);
        } else if (!(fd && (q8 ? fdec_q8(q, kq8, vq8, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_, attn_scale_,
                                         score_, score_floats_, st_)
                               : fdec_f16(q, B.keys, B.vals, pos, n, nullptr, 0, out, head_dim_, n_head_, n_kv_,
                                          attn_scale_, score_, score_floats_, st_)))) {
            attend(q, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, out, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, score_floats_,
                   q8 ? kq8 : Kvq8{}, q8 ? vq8 : Kvq8{});
        }
        return;
    }

    const int64_t total = pos + n;
    const int64_t cold = total - ring;
    const int stage_rows = kv_stage_rows();
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t s_stride = kv_stride / 32;
    const size_t hq = (size_t) n_head_ * head_dim_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;

    const auto eval_piece = [&](const uint16_t* kc, const uint16_t* vc, Kvq8 kp, Kvq8 vp, int64_t r0, int m,
                                bool first_piece) {
        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (pos + t0) - r0, n_causal, false, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, kc, vc, kp, vp, (int64_t) m - n_full, n_full, true, dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    };

    const int m0 = (int) std::min<int64_t>(cold, stage_rows);
    const bool have_prefetch = prefetched_il_ == slot_idx && prefetched_m_ == m0 && m0 <= pos && !shared_ahead_;
    prefetched_il_ = -1;
    if (!have_prefetch) start_kv_stage_dma(B, 0, 0, m0, m0 > pos || shared_ahead_);
    for (int64_t c0 = 0, step = 0, step_idx = 0; c0 < cold; c0 += step, ++step_idx) {
        const int buf = (int) (step_idx & 1);
        step = std::min<int64_t>(cold - c0, stage_rows);
        if (c0 + step < cold) {
            const int64_t next_c0 = c0 + step;
            const int next_m = (int) std::min<int64_t>(cold - next_c0, stage_rows);
            start_kv_stage_dma(B, buf ^ 1, next_c0, next_m, next_c0 + next_m > pos || shared_ahead_);
        }
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) kv_ev_[buf], 0), "wait kv stage");
        const KvStage& S = kv_stage_[buf];
        if (opt_.kv_format == KvFmt::kQ4_0) {
            dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, (int) step, st_);
            dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, (int) step, st_);
        }
        eval_piece(q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{},
                   q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{}, c0, (int) step, c0 == 0);
        ck(cudaEventRecord((cudaEvent_t) kv_use_ev_[buf], cs(st_)), "kv stage used");
    }

    const int p0 = (int) (cold % ring);
    const int m1 = ring - p0;
    const int m2 = p0;
    eval_piece(q8 ? nullptr : B.keys + (size_t) p0 * kv_stride, q8 ? nullptr : B.vals + (size_t) p0 * kv_stride,
               q8 ? Kvq8{B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * s_stride} : Kvq8{},
               q8 ? Kvq8{B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * s_stride} : Kvq8{},
               cold, m1, false);
    if (m2 > 0)
        eval_piece(q8 ? nullptr : B.keys, q8 ? nullptr : B.vals,
                   q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{}, q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{},
                   cold + m1, m2, false);
}

// --kv-resident + QSA sparse: gather only the <= 2051 selected rows per token from pinned host RAM into kv_stage_[0].
void Qwen4::attn_stream_qsa(Block& B, CacheSlot& CS, int slot_idx, int64_t pos, int n, const float* q, float* out,
                            const float* idx_q, const void* idx_pool) {
    const int ring = kv_ring();
    const bool q8 = codes_read();
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((pos + n) / B.idx_block);
    int q_chunk = std::max(1, std::min(n, (int) (score_floats_ / std::max(1, max_blocks))));
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    const size_t crow = kv_stride;
    const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    const size_t f16_row = kv_stride * sizeof(uint16_t);
    const float* iq_base = idx_q ? idx_q : idx_q_;
    const void* pool_base = idx_pool ? idx_pool : idx_pool_ptr(CS);
    // On the card (qsa_gather_on()): the read's staging arrays (qsa_gather_rows()) where they hold this call's cells,
    // else (on CUDA without --kv-block-cache) each token's cells in rows of their own
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    bool gather = false;
    long long ring_lo = 0;
    KvRows g_dev, g_host, g_dst;
    KvRowSize g_sz;
    bool slots = false;
    if (qsa_host_rows(CS) && pos + n > ring && qsa_gather_on()) {
        const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
        const void* hs[4] = {};
        if (nvfp4_kv()) {
            g_dev.p[0] = CS.k_nvfp4, g_dev.p[2] = CS.v_nvfp4, hs[0] = CS.h_k_nvfp4, hs[2] = CS.h_v_nvfp4;
        } else if (codes_read()) {
            g_dev = {{(const uint8_t*) CS.k_codes, (const uint8_t*) CS.k_scales, (const uint8_t*) CS.v_codes,
                      (const uint8_t*) CS.v_scales}};
            if (q4) hs[0] = CS.h_k_q4, hs[2] = CS.h_v_q4;
            else hs[0] = CS.h_k_codes, hs[1] = CS.h_k_scales, hs[2] = CS.h_v_codes, hs[3] = CS.h_v_scales;
        } else {
            g_dev.p[0] = (const uint8_t*) CS.keys, g_dev.p[2] = (const uint8_t*) CS.vals;
            hs[0] = CS.h_keys, hs[2] = CS.h_vals;
        }
        for (int i = 0; i < 4; ++i) g_sz.rb[i] = (int) qsa_plane_bytes(i);
        g_sz.q4 = q4 ? (int) q4_row : 0;
        bool mapped = true;
        for (int i = 0; i < 4 && mapped; ++i) {
            void* hp = nullptr;
            if (hs[i]) mapped = cudaHostGetDevicePointer(&hp, (void*) hs[i], 0) == cudaSuccess;
            g_host.p[i] = (const uint8_t*) hp;
        }
        if (!mapped) cudaGetLastError();
        ring_lo = std::max<int64_t>(0, pos + n - ring);
        gather = mapped && in_read_ && qsa_gather_fits(pos + n);
#if !defined(STRATA_USE_HIP)
        slots = mapped && !gather && !hostkv_on() && qsa_slot_ids_;
#else
        (void) slots;
#endif
    }
    // the attend over gathered rows `d` through ids [rows, sel_cap]
    auto attend_rows = [&](const KvRows& d, const float* qq, const int32_t* ids, const int32_t* cnt, float* o,
                           int rows) {
        if (nvfp4_kv()) {
            q4_qsa_attend_nvfp4(qq, d.p[0], d.p[2], ids, qsa_sel_cap_, cnt, o, score_, score_floats_, head_dim_,
                                n_head_, n_kv_, rows, attn_scale_, 0, st_);
            return;
        }
        q4_qsa_attend(qq, q8 ? nullptr : (const uint16_t*) d.p[0], q8 ? nullptr : (const uint16_t*) d.p[2],
                      q8 ? Kvq8{(const int8_t*) d.p[0], (const uint16_t*) d.p[1]} : Kvq8{},
                      q8 ? Kvq8{(const int8_t*) d.p[2], (const uint16_t*) d.p[3]} : Kvq8{}, ids, qsa_sel_cap_, cnt, o,
                      score_, score_floats_, head_dim_, n_head_, n_kv_, rows, attn_scale_, 0, st_);
    };
    if (gather) {
        g_dst = {{(const uint8_t*) qsa_gm_[0].base, (const uint8_t*) qsa_gm_[1].base, (const uint8_t*) qsa_gm_[2].base,
                  (const uint8_t*) qsa_gm_[3].base}};
        if (++qsa_epoch_ == 0) {   // the stamps wrapped: none may look current
            ck(cudaMemsetAsync(qsa_stamp_, 0, (size_t) opt_.max_context * sizeof(uint32_t), cs(st_)), "QSA stamps");
            qsa_epoch_ = 1;
        }
    }
#else
    const bool gather = false;
    (void) slot_idx;
#endif
    if (!gather && hostkv_on() && n <= kHkRows && qsa_sel_cap_ > 0) {
        // a call's rows may each miss every block they select: take as many rows at once as the cache and its bypass can hold
        q_chunk = std::min(q_chunk, hk_rows_per_call());
    }

    for (int off = 0; off < n; off += q_chunk) {
        const int m = std::min(q_chunk, n - off);
        qsa_score_pool(iq_base + (size_t) off * (size_t) idx_heads_ * (size_t) idx_dim_, pool_base,
                       score_, max_blocks, max_blocks, B.idx_block, pos + off, m, nullptr);
        q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                    top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        // If all rows of this sub-batch still fit in VRAM ring without wrapping, attend directly from VRAM.
        if (pos + off + m <= ring) {
            if (nvfp4_kv()) {
                q4_qsa_attend_nvfp4(q + (size_t) off * hq, CS.k_nvfp4, CS.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_,
                                    qsa_sel_count_, out + (size_t) off * hq, score_, score_floats_, head_dim_,
                                    n_head_, n_kv_, m, attn_scale_, 0, st_);
                continue;
            }
            q4_qsa_attend(q + (size_t) off * hq, q8 ? nullptr : CS.keys, q8 ? nullptr : CS.vals,
                          q8 ? Kvq8{CS.k_codes, CS.k_scales} : Kvq8{}, q8 ? Kvq8{CS.v_codes, CS.v_scales} : Kvq8{},
                          qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, out + (size_t) off * hq,
                          score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
            continue;
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        if (gather) {
            q4_qsa_gather(qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, m, qsa_stamp_, qsa_epoch_, ring_lo, ring, g_dev,
                          g_host, g_dst, g_sz, st_);
            attend_rows(g_dst, q + (size_t) off * hq, qsa_sel_ids_, qsa_sel_count_, out + (size_t) off * hq, m);
            continue;
        }
#endif
#if !defined(STRATA_GPU_METAL)
        if (hostkv_on() && CS.hk_ent != nullptr && m <= hk_rows_per_call() && q8 && hk_ids_ != nullptr) {   // (more rows may need more slots than the cache and its bypass hold: the gather below takes them)
            // The selected cells become rows of the VRAM arrays: the ring's, or a block cache slot's (a miss is copied from
            // the pinned rows first), and the attend kernels run on them as they do on a full cache: the same bits.
            if (!hk_ready_) hk_clear_all();   // seq_alloc() memory is not zeroed
            hk_attend(CS, q + (size_t) off * hq, out + (size_t) off * hq, m, pos, n, nullptr);
            continue;
        }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        if (slots) {
            const KvRows d{{qsa_slot_buf_[0], qsa_slot_buf_[1], qsa_slot_buf_[2], qsa_slot_buf_[3]}};
            QsaMissCache mc;
            if (slot_idx >= 0 && slot_idx < (int) qsa_mc_.size() && qsa_mc_[(size_t) slot_idx].slot_cell) {
                const QsaCache& M = qsa_mc_[(size_t) slot_idx];
                mc.buf = {{M.buf[0], M.buf[1], M.buf[2], M.buf[3]}};
                mc.cell_slot = M.cell_slot;
                mc.slot_cell = M.slot_cell;
                mc.clock = qsa_mc_ctr_ + 2 * slot_idx;
                mc.added = qsa_mc_ctr_ + 2 * slot_idx + 1;
                mc.rows = qsa_mc_rows_;
                qsa_mc_hi_ = std::max<int64_t>(qsa_mc_hi_, ring_lo);
            }
            for (int t0 = 0; t0 < m; t0 += qsa_slot_) {
                const int g = std::min(qsa_slot_, m - t0);
                const int32_t* ids = qsa_sel_ids_ + (size_t) t0 * qsa_sel_cap_;
                if (mc.rows > 0 && ++qsa_epoch_ == 0) {   // the stamps wrapped: none may look current
                    ck(cudaMemsetAsync(qsa_stamp_, 0, (size_t) opt_.max_context * sizeof(uint32_t), cs(st_)),
                       "QSA stamps");
                    qsa_epoch_ = 1;
                }
                q4_qsa_gather_slots(ids, qsa_sel_cap_, qsa_sel_count_ + t0, g, ring_lo, ring, g_dev, g_host, d,
                                    qsa_slot_ids_, g_sz, st_, &mc, qsa_stamp_, qsa_epoch_);
                attend_rows(d, q + (size_t) (off + t0) * hq, qsa_slot_ids_, qsa_sel_count_ + t0,
                            out + (size_t) (off + t0) * hq, g);
            }
            continue;
        }
#endif
        ck(cudaMemcpyAsync(h_sel_ids_, qsa_sel_ids_, (size_t) m * (size_t) qsa_sel_cap_ * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_ids d2h");
        ck(cudaMemcpyAsync(h_sel_count_, qsa_sel_count_, (size_t) m * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, cs(st_)), "qsa sel_count d2h");
        ck(cudaStreamSynchronize(cs(st_)), "qsa stream gather sync");
        KvStage& S = kv_stage_[0];
        for (int t = 0; t < m; ++t) {
            const int cnt = h_sel_count_[t];
            const int32_t* ids = h_sel_ids_ + (size_t) t * (size_t) qsa_sel_cap_;
            if (nvfp4_kv()) {
                const size_t nvfp4_row = nvfp4_row_bytes();
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * nvfp4_row, CS.h_k_nvfp4 + c * nvfp4_row, nvfp4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * nvfp4_row, CS.h_v_nvfp4 + c * nvfp4_row, nvfp4_row);
                }
                ck(cudaMemcpyAsync(S.k_nvfp4, h_qsa_k_, (size_t) cnt * nvfp4_row, cudaMemcpyHostToDevice, cs(st_)),
                   "qsa k_nvfp4");
                ck(cudaMemcpyAsync(S.v_nvfp4, h_qsa_v_, (size_t) cnt * nvfp4_row, cudaMemcpyHostToDevice, cs(st_)),
                   "qsa v_nvfp4");
                q4_attend_nvfp4(q + (size_t) (off + t) * hq, S.k_nvfp4, S.v_nvfp4, cnt - 1, 1,
                                out + (size_t) (off + t) * hq, score_, score_floats_, head_dim_, n_head_, n_kv_,
                                attn_scale_, st_);
                ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
                continue;
            }
            if (opt_.kv_format == KvFmt::kQ4_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * q4_row, (const uint8_t*) CS.h_k_q4 + c * q4_row, q4_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * q4_row, (const uint8_t*) CS.h_v_q4 + c * q4_row, q4_row);
                }
                ck(cudaMemcpyAsync(S.k_q4, h_qsa_k_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k_q4");
                ck(cudaMemcpyAsync(S.v_q4, h_qsa_v_, (size_t) cnt * q4_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v_q4");
                dequant_q4_to_q8(S.k_q4, S.k_codes, S.k_scales, (int) kv_stride, cnt, st_);
                dequant_q4_to_q8(S.v_q4, S.v_codes, S.v_scales, (int) kv_stride, cnt, st_);
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * crow, (const uint8_t*) CS.h_k_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_ks_ + (size_t) j * srow, (const uint8_t*) CS.h_k_scales + c * srow, srow);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * crow, (const uint8_t*) CS.h_v_codes + c * crow, crow);
                    std::memcpy((uint8_t*) h_qsa_vs_ + (size_t) j * srow, (const uint8_t*) CS.h_v_scales + c * srow, srow);
                }
                ck(cudaMemcpyAsync(S.k_codes, h_qsa_k_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa kc");
                ck(cudaMemcpyAsync(S.k_scales, h_qsa_ks_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa ks");
                ck(cudaMemcpyAsync(S.v_codes, h_qsa_v_, (size_t) cnt * crow, cudaMemcpyHostToDevice, cs(st_)), "qsa vc");
                ck(cudaMemcpyAsync(S.v_scales, h_qsa_vs_, (size_t) cnt * srow, cudaMemcpyHostToDevice, cs(st_)), "qsa vs");
            } else {
                for (int j = 0; j < cnt; ++j) {
                    const size_t c = (size_t) ids[j];
                    std::memcpy((uint8_t*) h_qsa_k_ + (size_t) j * f16_row, (const uint8_t*) CS.h_keys + c * f16_row, f16_row);
                    std::memcpy((uint8_t*) h_qsa_v_ + (size_t) j * f16_row, (const uint8_t*) CS.h_vals + c * f16_row, f16_row);
                }
                ck(cudaMemcpyAsync(S.keys, h_qsa_k_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa k16");
                ck(cudaMemcpyAsync(S.vals, h_qsa_v_, (size_t) cnt * f16_row, cudaMemcpyHostToDevice, cs(st_)), "qsa v16");
            }
            // Attend over contiguous rows [0..cnt) using dense attend() for this 1 token!
            attend(q + (size_t) (off + t) * hq, q8 ? nullptr : S.keys, q8 ? nullptr : S.vals, cnt - 1, 1,
                   score_, 1, out + (size_t) (off + t) * hq, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                   0, 0, false, nullptr, 0, score_floats_,
                   q8 ? Kvq8{S.k_codes, S.k_scales} : Kvq8{}, q8 ? Kvq8{S.v_codes, S.v_scales} : Kvq8{});
            ck(cudaStreamSynchronize(cs(st_)), "qsa token sync");
        }
    }
}

void Qwen4::attn_run_stream(Block& B, CacheSlot& S, int slot_idx, int64_t pos, int n) {
    if (recording_) throw std::logic_error("a streamed attention layer is not recorded");
    if (pos < qsa_mc_hi_) qsa_mc_clear();   // a rewind (load_state(), keep()): the cells from pos on are rewritten
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    if (B.idx_block > 0) {
        lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
        idx_store_pool(B, S, pos, n);
    }
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, nullptr);
    attn_store(B, S, pos, n);
    if (B.idx_block > 0 && pos + n > qsa_dense_limit(B.idx_block)) {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        attn_stream_qsa(B, S, slot_idx, pos, n, q_, att_);
    } else {
        attn_stream_dense(S, slot_idx, pos, n, q_, att_);
    }
    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

int Qwen4::head_key(int il, int n) const {
    int base = 0;
    if (!blocks_[(size_t) il].gdn) {
        if (tree_verify_) {
            base = 32 + room_key(n);
        } else if (basinkv_on()) {
            const BasinKvPool* pool = basinkv_cur();
            base = (pool && pos_ + n > pool->resident_tokens()) ? 30 : room_key(n);
        } else {
            base = room_key(n);
        }
    } else if (tree_verify_) {
        base = 2;
    } else if (step_ro_verify_) {
        base = 3;
    } else if (ro_verify_) {
        base = 1;
    }
    if (!loop_on()) return base;
    return pass_of(il) * 32 + base;
}

int Qwen4::tail_key(int il, int) const {
    if (!loop_on()) return 0;
    return pass_of(il);
}

void Qwen4::hk_clear_all() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    for (const CacheSlot& S : slots_) {
        if (S.hk_ent == nullptr) continue;
        q4_hk_clear(S.hk_ent, hk_cache(), st_);
        hk_ready_ = true;
    }
    if (hk_scratch_.counters != nullptr) q4_hk_reset_counters(hk_scratch_, st_);   // the clock starts again at 1
#endif
}

void Qwen4::on_keep_truncate(int64_t new_pos, int kept, int) {
    if (new_pos < qsa_mc_hi_) qsa_mc_clear();
    // A cached block is older than the newest call's rows by the whole ring, and a speculative window rewinds only its own
    // rows: nothing cached is rewritten unless the window is as long as the ring.
    if (hostkv_on() && kept + 8 >= kv_ring()) hk_clear_all();
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    for (const CacheSlot& S : slots_) {
        if (S.il < n_layer_ && runs(S.il) && S.basin_layer >= 0)
            pool->truncate_layer(S.basin_layer, (int32_t) new_pos, st_);
    }
}

void Qwen4::on_after_keep(int64_t new_pos) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool || !draft_ || (int) slots_.size() <= n_layer_ || metal_bell_in_pass()) return;
    const int bl = slots_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) pool->truncate_layer(bl, (int32_t) new_pos, st_);
}

bool Qwen4::can_direct_bell(int n) const {
    if (kv_ring() > 0) return false;
    if (!in_step_ && !images_.empty()) {
        int lookback = 0;
        for (int il = lo_; il < hi_; ++il) lookback = std::max(lookback, blocks_[(size_t) il].idx_block - 1);
        const bool hits_image = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
            return im.at < pos_ + n && im.at + im.n > pos_ - lookback;
        });
        if (hits_image) return false;
    }
    if (!basinkv_on()) return true;
    const BasinKvPool* pool = basinkv_cur() ? basinkv_cur() : basinkv_of(0);
    return pool && pool->is_using_uva() && (in_step_ || n == 1 || windowed_ || in_keep_replay_);
}

void Qwen4::on_before_direct_bell(const int* seqs, int n, int tokens_per_seq) {
    if (!basinkv_on() || !seqs || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        BasinKvPool* pool = basinkv_of(s);
        if (!pool) continue;
        pool->join_all_pending(st_);
        pool->sync_host_state(st_);
        const int64_t s_pos = seq_pos(s);
        for (const CacheSlot& S : slots_) {
            if (S.basin_layer >= 0 && pool->seq_len(S.basin_layer) > (int32_t) s_pos)
                pool->truncate_layer(S.basin_layer, (int32_t) s_pos, st_);
        }
        pool->prepare_for_graph(st_);
    }
    if (basin_store_) {
        std::vector<int> toks((size_t) n, std::max(1, tokens_per_seq));
        reserve_cold(seqs, toks.data(), n);
    }
}

bool Qwen4::can_record(int n) const {
    if (!basinkv_on()) return true;
    // --basinkv-qsa scores blocks with the resident indexer right after each append, which cannot be captured
    // inside a graph on the background stream: run eager instead.
    const BasinKvPool* pool = basinkv_of(0);
    return n >= 1 && n < kStageRows && !basinkv_qsa_on() && pool && pool->is_using_uva();
}

void Qwen4::on_before_capture() {
    fdec_xor_warmup(device_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    q4_seg_attn_warmup(device_);
#if !defined(STRATA_USE_HIP)
    q4_qsa_v3_warmup(device_);
#endif
#endif
    for (auto& p : basinkvs_) {
        if (!p) continue;
        p->join_all_pending(st_);
        p->prepare_for_graph(st_);
    }
}

void Qwen4::on_end_capture() {
    for (auto& p : basinkvs_) if (p) p->join_bg_in_capture(st_);
}

void Qwen4::on_graph_launch() {
    if (step_launch_seqs_ && step_launch_n_ > 0) {
        for (int i = 0; i < step_launch_n_; ++i) {
            if (BasinKvPool* p = basinkv_of(step_launch_seqs_[i])) {
                p->join_all_pending(st_);
                p->prepare_for_graph(st_);
                p->mark_device_state_dirty();
            }
        }
    } else if (BasinKvPool* p = basinkv_cur()) {
        p->join_all_pending(st_);
        p->prepare_for_graph(st_);
        p->mark_device_state_dirty();
    }
}

void Qwen4::on_whole_window_graph_launch() {
    on_graph_launch();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!halves_ && df2_ && df2_tap_block_input_ && df2_early_commit_ && !tree_verify_ && !in_read_ &&
        !df2_in_replay_ && !df2_ring_dirty_ && !split_ && df2_row_off_ == 0 && !rows_of_ && !in_step_) {
        df2_l36_ev_ready_ = true;
    }
#endif
}

// --basinkv-qsa: score every complete index block of the history with the model's own QSA indexer and hand the
// reduction onto BasinKV's 16-token blocks straight to its selector (into this layer's private score plane so
// background selection across layers never aliases).
void Qwen4::basin_qsa_select(Block& B, CacheSlot& S, int64_t pos, int n, int cap, bool idx_q_ready) {
    BasinKvPool* pool = basinkv_cur();
    if (!basinkv_qsa_on() || !pool || S.basin_layer < 0 || B.idx_block <= 0 || !basin_qsa_buf_ || !has_idx_pool(S)) return;
    float* dst = pool->external_scores_buffer(S.basin_layer);
    if (!dst) return;
    const int ratio = std::max(1, pool->config().block_size / B.idx_block);
    const int nb4 = (int) ((pos + n) / B.idx_block);
    const int nb16 = nb4 / ratio;
    const int eff_cap = cap >= 0 ? cap : opt_.basinkv_cap;
    if (nb16 <= 0 || pos + n <= pool->resident_tokens()) {
        // Short context (all blocks linearly resident): skip QSA scoring, still advance BasinKV step counter.
        pool->submit_select_from_scores(S.basin_layer, dst, st_, eff_cap);
        return;
    }
    if (!idx_q_ready) {
        int64_t first;
        const int32_t* axes = turns(pos, n, &first);
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
    }
    const size_t iq = (size_t) idx_heads_ * (size_t) idx_dim_;
    const float* q1 = idx_q_ + (size_t) (n - 1) * iq;
    // Wait for any previous background select on THIS layer before writing its private score buffer on st_.
    pool->wait_layer_ready(S.basin_layer, st_);
    // One row: the last token of this step decides what the next step's working set must hold.
    qsa_score_pool(q1, idx_pool_ptr(S), basin_qsa_buf_, nb4, nb4, B.idx_block, pos + n - 1, 1, nullptr);
    // Fill the whole [n_kv, max_blocks] plane: blocks past nb4 (an incomplete tail, and anything the pool never
    // reaches) come out -inf, which makes the selector leave them where they are.
    basinkv_qsa_reduce_blocks(basin_qsa_buf_, nb4, dst, basin_bscore_blocks_, basin_bscore_blocks_,
                              ratio, n_kv_, st_);
    pool->submit_select_from_scores(S.basin_layer, dst, st_, eff_cap);
}

void Qwen4::attn_basinkv_exact(CacheSlot& S, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Qwen4 BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(S.basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (pos + t0) - r0, n_causal, false,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * n_head_, part_out_, piece_ml,
                                 n_causal, n_head_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m - n_full, n_full, true,
                       dst_out, dst_ml, fd);
            if (!first_piece)
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * n_head_, part_out_, piece_ml,
                                 n_full, n_head_, head_dim_, st_);
        }
    }
}

bool Qwen4::attn_basinkv_qsa_prefill(Block& B, CacheSlot& S, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool || metal_bell_in_pass() || S.basin_layer < 0 || B.idx_block <= 0 || !has_idx_pool(S) ||
        !basin_qsa_probe_q_ || !basin_qsa_probe_scores_ || !basin_qsa_sel_blks_) {
        return false;
    }
    const int blk_sz = pool->config().block_size;
    if (blk_sz <= 0 || (blk_sz % B.idx_block) != 0) return false;
    const int ratio = blk_sz / B.idx_block;
    const int past_blks = (int) (pos / blk_sz);
    const int64_t pack_start = (int64_t) past_blks * blk_sz;
    const int pack_rows = (int) ((pos + n) - pack_start);
    if (pack_rows <= 0 || pack_rows >= basin_stage_rows_) return false;
    const int k_past = (basin_stage_rows_ - pack_rows) / blk_sz;
    if (past_blks <= k_past || k_past * blk_sz < n) return false;
    const int sink_blks = std::min(pool->config().sink_blocks, past_blks);
    const int local_blks = std::min(pool->config().local_blocks, std::max(0, past_blks - sink_blks));
    const int k_sel = k_past - sink_blks - local_blks;
    if (k_sel <= 0) return false;
    const int elig_lo = sink_blks;
    const int elig_hi = past_blks - local_blks;
    const int nb4 = past_blks * ratio;
    if (nb4 <= 0 || nb4 > basin_qsa_max_blocks_) return false;

    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                   first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);

    const int n_probe = std::min(8, n);
    const size_t iq = (size_t) idx_heads_ * (size_t) idx_dim_;
    for (int p = 0; p < n_probe; ++p) {
        const int qi = (n_probe == 1) ? (n - 1) : (int) ((int64_t) p * (n - 1) / (n_probe - 1));
        ck(cudaMemcpyAsync(basin_qsa_probe_q_ + (size_t) p * iq, idx_q_ + (size_t) qi * iq,
                           iq * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
           "BasinKV QSA prefill gather probe q");
    }
    qsa_score_pool(basin_qsa_probe_q_, idx_pool_ptr(S), basin_qsa_probe_scores_, nb4, nb4,
                   B.idx_block, pack_start - 1, n_probe, nullptr);

    std::vector<float> h_scores((size_t) n_probe * (size_t) nb4);
    ck(cudaMemcpyAsync(h_scores.data(), basin_qsa_probe_scores_,
                       h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "BasinKV QSA prefill scores d2h");
    ck(cudaStreamSynchronize(cs(st_)), "BasinKV QSA prefill scores sync");

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve((size_t) (elig_hi - elig_lo));
    for (int b = elig_lo; b < elig_hi; ++b) {
        float best = -std::numeric_limits<float>::infinity();
        const int b4_0 = b * ratio;
        for (int p = 0; p < n_probe; ++p) {
            const float* row_s = h_scores.data() + (size_t) p * (size_t) nb4 + b4_0;
            for (int r = 0; r < ratio; ++r) {
                if (row_s[r] > best) best = row_s[r];
            }
        }
        cand.emplace_back(best, (int32_t) b);
    }
    auto cmp_desc = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    std::nth_element(cand.begin(), cand.begin() + k_sel, cand.end(), cmp_desc);

    std::vector<int32_t> sel_blks;
    sel_blks.reserve((size_t) k_past);
    for (int b = 0; b < sink_blks; ++b) sel_blks.push_back((int32_t) b);
    const size_t mid_start = sel_blks.size();
    for (int i = 0; i < k_sel; ++i) sel_blks.push_back(cand[(size_t) i].second);
    std::sort(sel_blks.begin() + (ptrdiff_t) mid_start, sel_blks.end());
    for (int b = elig_hi; b < past_blks; ++b) sel_blks.push_back((int32_t) b);

    ck(cudaMemcpyAsync(basin_qsa_sel_blks_, sel_blks.data(), sel_blks.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)),
       "BasinKV QSA prefill sel_blks h2d");

    const bool fd = fdec_ && pos >= fdec_from_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * n_head_;
    const Kvq8 empty_q8{};
    const int m_past = k_past * blk_sz;

    // Piece 1: Selected past blocks (sink + QSA top-K + local), whole=true.
    pool->materialize_blocks_f16(S.basin_layer, basin_qsa_sel_blks_, k_past, basin_stage_k_, basin_stage_v_, st_);
    attn_piece(q, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, (int64_t) m_past - n, n, true, out, acc_ml, fd);

    // Piece 2: Current pack [pack_start, pos + n) with exact causal mask + online softmax merge.
    pool->materialize_range_f16(S.basin_layer, (int32_t) pack_start, pack_rows, basin_stage_k_, basin_stage_v_, st_);
    attn_piece(q, basin_stage_k_, basin_stage_v_, empty_q8, empty_q8, pos - pack_start, n, false, part_out_, piece_ml, fd);
    merge_attn_piece(out, acc_ml, part_out_, piece_ml, n, n_head_, head_dim_, st_);
    return true;
}

void Qwen4::attn_basinkv(Block& B, CacheSlot& S, int il, int64_t pos, int n) {
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const bool graph_cap = recording_ && !direct_;
    const long long* at = graph_cap ? at_ : nullptr;
    // --basinkv-qsa (trunk QSA layers only; blk.40 keeps lightweight Quest/Sphere lookahead): project indexer q/k
    // alongside attention q/k/v in one five-way GEMM (or fall back to lin + lin_pair for long prompts) and pool keys.
    const bool use_qsa_sel = layer_uses_basinkv_qsa(il) && has_idx_pool(S) && basin_qsa_buf_ != nullptr;
#if defined(STRATA_GPU_METAL)
    std::optional<SameX> same;
    same.emplace(*this);
#endif
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    if (use_qsa_sel) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
    }
    if (!qkv_proj_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, xq_);
    if (use_qsa_sel) {
        if (!idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
        idx_store_pool(B, S, pos, n);
    }
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, nullptr, axes, sections_, at ? at + 1 : nullptr);

    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Qwen4 BasinKV: missing current sequence pool");
    if (!graph_cap && S.il == n_layer_) pool->pad_zeros_to(S.basin_layer, (int32_t) pos, st_);
    const int res = pool->resident_tokens();
    const bool q8_hot = pool->hot_quant() == BasinHotQuant::kQ8_0;
    const size_t kv_rs = (size_t) n_kv_ * (size_t) head_dim_;
    uint16_t* hk = q8_hot ? nullptr : pool->hot_k(S.basin_layer);
    uint16_t* hv = q8_hot ? nullptr : pool->hot_v(S.basin_layer);
    const Kvq8 kq8 = q8_hot ? Kvq8{pool->hot_k_q8(S.basin_layer), pool->hot_k_scale(S.basin_layer), kv_rs} : Kvq8{};
    const Kvq8 vq8 = q8_hot ? Kvq8{pool->hot_v_q8(S.basin_layer), pool->hot_v_scale(S.basin_layer), kv_rs} : Kvq8{};

    if (graph_cap) {
        if (!qkv_proj_done) {
            const Dev* ws[2] = {&B.wk, &B.wv};
            float* ys[2] = {kraw_, v_};
            if (!lin_mixed(ws, ys, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        }
#if defined(STRATA_GPU_METAL)
        same.reset();
#endif
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                       st_, nullptr, axes, sections_, at + 1);
        const long long* d_epos = pool->d_eff_pos(S.basin_layer);
        const int eff_room = (pos + n <= res) ? std::min({room(n), res, opt_.max_context})
                                              : std::min(res, opt_.max_context);
        const int64_t bucket_pos = (pos + n <= res) ? (pos + n - 1) : (int64_t) res - 1;
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        const size_t hq_stride = (size_t) n_head_ * head_dim_;
        for (int t = 0; t < n; ++t) {
            pool->append_decode_token_graph_f32(S.basin_layer, k_ + (size_t) t * kv_stride,
                                                v_ + (size_t) t * kv_stride, at + 2 * t, st_);
            const float* q_t = q_ + (size_t) t * hq_stride;
            float* out_t = att_ + (size_t) t * hq_stride;
            if (!(fdec_ && bucket_pos >= fdec_from_ &&
                  (q8_hot ? fdec_q8(q_t, kq8, vq8, pos + t, 1, d_epos, eff_room, out_t, head_dim_, n_head_, n_kv_,
                                    attn_scale_, score_, score_floats_, st_)
                          : fdec_f16(q_t, hk, hv, pos + t, 1, d_epos, eff_room, out_t, head_dim_, n_head_, n_kv_,
                                     attn_scale_, score_, score_floats_, st_))))
                attend(q_t, hk, hv, pos + t, 1, score_, chunk_, out_t, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, d_epos, eff_room, 0, kq8, vq8, nullptr, score_floats_);
        }
        pool->submit_lookahead_graph_f32(S.basin_layer, q_ + (size_t) (n - 1) * hq_stride, st_);
    } else if (n == 1) {
        attn_store(B, S, pos, 1, qkv_proj_done);
#if defined(STRATA_GPU_METAL)
        same.reset();
#endif
        const int64_t epos = pool->effective_pos(pos);
        if (!(fdec_ && epos >= fdec_from_ &&
              (q8_hot ? fdec_q8(q_, kq8, vq8, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                score_, score_floats_, st_)
                      : fdec_f16(q_, hk, hv, epos, 1, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                 score_, score_floats_, st_))))
            attend(q_, hk, hv, epos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
        if (use_qsa_sel) basin_qsa_select(B, S, pos, 1);
        else pool->submit_lookahead_f32(S.basin_layer, q_, st_);
    } else if (pos + n <= res && !metal_bell_in_pass()) {
        // Outside an active Metal chunked doorbell pass, short-context appends take attn_store().
        // Inside an active pass, fall through to the zero-sync segmented append_decode_token_f32() loop below
        // so no stream_synchronize() can deadlock against in-flight doorbell waits.
        attn_store(B, S, pos, n, qkv_proj_done);
#if defined(STRATA_GPU_METAL)
        same.reset();
#endif
        if (n >= kStageRows) {
            uint16_t* kw = q8_hot && q8w_ ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = kw ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8_hot ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                               score_, score_floats_, st_)
                                    : fattn_f16(q_, hk, hv, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                                score_, score_floats_, st_))))
                attend_batch(blas_, q_, hk, hv, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, kw ? work_halves_ : 0);
        } else if (!(fdec_ && pos >= fdec_from_ &&
                     (q8_hot ? fdec_q8(q_, kq8, vq8, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                       score_, score_floats_, st_)
                             : fdec_f16(q_, hk, hv, pos, n, nullptr, 0, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_)))) {
            attend(q_, hk, hv, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
        }
    } else if (n < kStageRows && (windowed_ || in_keep_replay_)) {
        // Long-context speculative decoding window / keep replay: compute K/V once, then step by contiguous
        // block segments so every token attends over the zero-hole sparse hot slab with exact causal ordering.
        if (!qkv_proj_done) {
            const Dev* ws[2] = {&B.wk, &B.wv};
            float* ys[2] = {kraw_, v_};
            if (!lin_mixed(ws, ys, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
        }
#if defined(STRATA_GPU_METAL)
        same.reset();
#endif
        head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                       st_, nullptr, axes, sections_, nullptr);
        const int blk_sz = pool->config().block_size;
        const size_t kv_stride = (size_t) n_kv_ * head_dim_;
        const size_t hq_stride = (size_t) n_head_ * head_dim_;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                const size_t row_off = (size_t) (off + t) * kv_stride;
                pool->append_decode_token_f32(S.basin_layer, k_ + row_off, v_ + row_off, (int32_t) (cur_pos + t),
                                              st_);
            }
            const int64_t epos = pool->effective_pos(cur_pos);
            const float* q_seg = q_ + (size_t) off * hq_stride;
            float* out_seg = att_ + (size_t) off * hq_stride;
            if (!(fdec_ && epos >= fdec_from_ &&
                  (q8_hot ? fdec_q8(q_seg, kq8, vq8, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                    attn_scale_, score_, score_floats_, st_)
                          : fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                     attn_scale_, score_, score_floats_, st_))))
                attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                       0, 0, false, nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
            off += seg_n;
        }
        const float* q_last = q_ + (size_t) (n - 1) * hq_stride;
        if (use_qsa_sel) basin_qsa_select(B, S, pos, n);
        else pool->submit_lookahead_f32(S.basin_layer, q_last, st_);
    } else {
        // Long-context prefill chunk (including prompt tail 1 < n < kStageRows): exact chunked online softmax
        // over materialized host KV + prime sparse working set with the final prompt query for decode token 0.
        attn_store(B, S, pos, n, qkv_proj_done);
#if defined(STRATA_GPU_METAL)
        same.reset();
#endif
        bool idx_q_ready = false;
        if (use_qsa_sel && pos >= basin_stage_rows_ && basin_qsa_sel_blks_ != nullptr) {
            idx_q_ready = attn_basinkv_qsa_prefill(B, S, pos, n, q_, att_);
        }
        if (!idx_q_ready) {
            attn_basinkv_exact(S, pos, n, q_, att_);
        }
        if (!prefill_more_packs_) {
            const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_ * (size_t) head_dim_;
            const int prime_cap = std::min(64, pool->config().sparse_blocks);
            if (prime_cap > 0) {
                if (use_qsa_sel) basin_qsa_select(B, S, pos, n, prime_cap, idx_q_ready);
                else pool->submit_lookahead_f32(S.basin_layer, q_last, st_, prime_cap);
            }
        }
    }

    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn(Block& B, CacheSlot& S, int il, int64_t pos, int n) {
    const int slot_idx = (int) (&S - slots_.data());
    if (rows_of_) return attn_rows(B, S, il, n);
    if (basinkv_on()) return attn_basinkv(B, S, il, pos, n);
    // The cut cache's attention layers are recorded like the others when the block cache serves them: its steps are kernels only
    // (no host gather), so the graph keeps one launch a token. Otherwise they run one layer at a time.
    if (kv_ring() > 0 && !(recording_ && hk_recordable(B, n))) return attn_run_stream(B, S, slot_idx, pos, n);

    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = (recording_ || tree_verify_) ? at_ : nullptr;
    const bool q8 = codes_read();

    // (the cut cache's recorded layers always take QSA: its top-k returns every cell while there are few, and the dense branch
    // below reads rows 0..pos by cell, which a wrapped ring does not hold)
    const bool use_qsa = B.idx_block > 0 && ((recording_ && kv_ring() > 0 && hk_recordable(B, n)) ||
                                             (at ? (room(n) > idx_top_k_) : (pos + n > qsa_dense_limit(B.idx_block))));
    // Always update QSA indexer raw ring and pooled keys (even while pos+n <= 2051) so later long context has all pools!
#if defined(STRATA_GPU_METAL)
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    bool k_rope_done = false;
    bool idx_q_rope_done = false;
    const bool par_waves = q4_metal_parallel_waves_enabled() && n < kStageRows && xq_ != nullptr &&
                           B.wq.scale == 1.0f && B.wk.scale == 1.0f && B.wv.scale == 1.0f &&
                           (!B.idx_block || (B.idx_k_proj.scale == 1.0f && (!use_qsa || B.idx_q_proj.scale == 1.0f)));
    std::optional<SameX> same;
    if (par_waves) {
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
            if (B.idx_block > 0) {
                if (use_qsa) {
                    const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
                    float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
                    if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
                } else {
                    const Dev* ws4[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k_proj};
                    float* ys4[4] = {qg_, kraw_, v_, idx_kraw_};
                    if (lin_mixed(ws4, ys4, 4, n)) idx_proj_done = qkv_proj_done = true;
                }
            }
            if (!qkv_proj_done) {
                const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
                float* ys3[3] = {qg_, kraw_, v_};
                qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
            }
            if (!qkv_proj_done) {
                lin(B.wq, xn_, qg_, n, xq_);
                lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
                qkv_proj_done = true;
            }
            if (B.idx_block > 0 && !idx_proj_done) {
                if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
                else lin(B.idx_k_proj, xn_, idx_kraw_, n, xq_);
            }
        }
        bool idx_pool_done = false;
        {
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
            if (tree_verify_ && at) {
                head_norm_rope_rows(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, n,
                                    rms_eps_, st_, sections_, at + 1);
                head_norm_rope_rows(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, n,
                                    rms_eps_, st_, sections_, at + 1);
            } else {
                head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                               rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
                head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n,
                               rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
            }
            if (B.idx_block > 0) {
                if (tree_verify_ && qsa_ro_kraw_ && S.qsa_ro_idx >= 0) {
                    float* dst = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * 8u * (size_t) idx_dim_;
                    ck(cudaMemcpyAsync(dst, idx_kraw_, (size_t) n * (size_t) idx_dim_ * sizeof(float),
                                       cudaMemcpyDeviceToDevice, cs(st_)), "qsa tree kraw stash");
                    idx_pool_done = true;
                } else if (n <= kIdxRawRing - B.idx_block) {
                    // q4_idx_store_pool is single-dispatch only for n <= kIdxRawRing - idx_block (32 - idx_block);
                    // larger n launches pool_only -> save_tail with a WAR hazard on idx_raw_ring, so defer outside ParallelScope.
                    idx_store_pool(B, S, pos, n);
                    idx_pool_done = true;
                }
                if (use_qsa) {
                    head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                   theta_scale_, first, n, rms_eps_, st_, nullptr, axes, sections_,
                                   at ? at + 1 : nullptr);
                    idx_q_rope_done = true;
                }
            }
        }
        if (B.idx_block > 0 && !idx_pool_done && !(tree_verify_ && qsa_ro_kraw_ && S.qsa_ro_idx >= 0)) {
            idx_store_pool(B, S, pos, n);
        }
        k_rope_done = true;
    } else {
        same.emplace(*this);
        if (B.idx_block > 0) {
            if (use_qsa) {
                const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
                float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
                if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
            } else {
                const Dev* ws4[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k_proj};
                float* ys4[4] = {qg_, kraw_, v_, idx_kraw_};
                if (lin_mixed(ws4, ys4, 4, n)) idx_proj_done = qkv_proj_done = true;
            }
        }
        if (!qkv_proj_done) {
            const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
            float* ys3[3] = {qg_, kraw_, v_};
            qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
        }
        if (B.idx_block > 0 && !idx_proj_done) {
            if (use_qsa) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
            else lin(B.idx_k_proj, xn_, idx_kraw_, n);
        }
        if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, xq_);
        if (B.idx_block > 0) {
            if (tree_verify_ && qsa_ro_kraw_ && S.qsa_ro_idx >= 0) {
                float* dst = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * 8u * (size_t) idx_dim_;
                ck(cudaMemcpyAsync(dst, idx_kraw_, (size_t) n * (size_t) idx_dim_ * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)), "qsa tree kraw stash");
            } else {
                idx_store_pool(B, S, pos, n);
            }
        }
        if (tree_verify_ && at) {
            head_norm_rope_rows(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, n,
                                rms_eps_, st_, sections_, at + 1);
        } else {
            head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                           rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        }
    }
    attn_store(B, S, pos, n, qkv_proj_done, k_rope_done);
    same.reset();
#else
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    const bool idx_q_rope_done = false;
    if (B.idx_block > 0) {
        const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
        float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
        if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
    }
    if (!qkv_proj_done) {
        const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
        float* ys3[3] = {qg_, kraw_, v_};
        qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
    }
    if (B.idx_block > 0) {
        if (!idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
#if !defined(STRATA_GPU_SYCL)
        if (tree_verify_ && qsa_ro_kraw_ && S.qsa_ro_idx >= 0) {
            float* dst = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * 8u * (size_t) idx_dim_;
            ck(cudaMemcpyAsync(dst, idx_kraw_, (size_t) n * (size_t) idx_dim_ * sizeof(float),
                               cudaMemcpyDeviceToDevice, cs(st_)), "qsa tree kraw stash");
        } else
#endif
        idx_store_pool(B, S, pos, n);
    }
    if (!qkv_proj_done) {
#if defined(STRATA_POLY_HIP_F16_WMMA)
        if (mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
            B.wq.n_in == B.wk.n_in && B.wq.n_in == B.wv.n_in &&
            hip_f16_wmma_dense_takes((int) B.wq.type, B.wq.n_out, B.wq.n_in) &&
            hip_f16_wmma_dense_takes((int) B.wk.type, B.wk.n_out, B.wk.n_in) &&
            hip_f16_wmma_dense_takes((int) B.wv.type, B.wv.n_out, B.wv.n_in) &&
            (size_t) n * (size_t) B.wq.n_in * sizeof(uint16_t) <= mqx_bytes_) {
            if (hip_xn_f16_rows_ != n || B.wq.n_in != n_embd_) {
                hip_f32_to_f16_rows(xn_, mqx_, n, B.wq.n_in, B.wq.n_in, st_);
                if (B.wq.n_in == n_embd_) hip_xn_f16_rows_ = n;
            }
            if (hip_f16_wmma_dense((int) B.wq.type, B.wq.p, B.wq.n_out, B.wq.n_in, mqx_, n, qg_, B.wq.n_out, st_) &&
                hip_f16_wmma_dense((int) B.wk.type, B.wk.p, B.wk.n_out, B.wk.n_in, mqx_, n, kraw_, B.wk.n_out, st_) &&
                hip_f16_wmma_dense((int) B.wv.type, B.wv.p, B.wv.n_out, B.wv.n_in, mqx_, n, v_, B.wv.n_out, st_)) {
                if (B.wq.scale != 1.0f) axpy(qg_, B.wq.scale, qg_, n * B.wq.n_out, false, st_);
                if (B.wk.scale != 1.0f) axpy(kraw_, B.wk.scale, kraw_, n * B.wk.n_out, false, st_);
                if (B.wv.scale != 1.0f) axpy(v_, B.wv.scale, v_, n * B.wv.n_out, false, st_);
                qkv_proj_done = true;
            }
        }
#endif
#if defined(STRATA_USE_HIP)
        if (!qkv_proj_done && mmq_ && n >= kStageRows && !prompt_lent_ && !work_lent_ &&
            B.wq.n_in == B.wk.n_in && B.wq.n_in == B.wv.n_in &&
            Mmq::int8((int) B.wq.type, B.wq.n_in) && Mmq::int8((int) B.wk.type, B.wk.n_in) &&
            Mmq::int8((int) B.wv.type, B.wv.n_in) &&
            !(half_sum_guard_ && (Mmq::half_sums((int) B.wq.type) || Mmq::half_sums((int) B.wk.type) ||
                                  Mmq::half_sums((int) B.wv.type)))) {
            Mmq::quantize(xn_, nullptr, mqx_, (int) B.wq.type, B.wq.n_in, B.wq.n_in, n, st_);
            mmq_->mul(B.wq.p, (int) B.wq.type, B.wq.n_out, B.wq.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, qg_, B.wq.n_out, st_);
            if (B.wq.scale != 1.0f) axpy(qg_, B.wq.scale, qg_, n * B.wq.n_out, false, st_);
            mmq_->mul(B.wk.p, (int) B.wk.type, B.wk.n_out, B.wk.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, kraw_, B.wk.n_out, st_);
            if (B.wk.scale != 1.0f) axpy(kraw_, B.wk.scale, kraw_, n * B.wk.n_out, false, st_);
            mmq_->mul(B.wv.p, (int) B.wv.type, B.wv.n_out, B.wv.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, v_, B.wv.n_out, st_);
            if (B.wv.scale != 1.0f) axpy(v_, B.wv.scale, v_, n * B.wv.n_out, false, st_);
            qkv_proj_done = true;
        } else
#endif
        if (!qkv_proj_done) lin(B.wq, xn_, qg_, n, xq_);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (tree_verify_ && at) {
        head_norm_rope_rows(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, n, rms_eps_,
                            st_, sections_, at + 1);
    } else
#endif
    {
        head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                       rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    }
    attn_store(B, S, pos, n, qkv_proj_done);
#endif

    const Kvq8 kq8 = q8 ? Kvq8{S.k_codes, S.k_scales, kv_rs_} : Kvq8{};
    const Kvq8 vq8 = q8 ? Kvq8{S.v_codes, S.v_scales, kv_rs_} : Kvq8{};
    const uint16_t* kc = q8 ? nullptr : S.keys;
    const uint16_t* vc = q8 ? nullptr : S.vals;

    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
    bool attn_gated_done = false;

#if !defined(STRATA_GPU_SYCL)
    if (tree_verify_ && d_tree_ && !use_qsa) {
        // Fast path: reuse fdec_xor/fdec_kernel with 8-byte device tree mask on CUDA/HIP; on Metal (fdec_==false)
        // falls through to q4_tree_build_dense_sel + q4_qsa_attend (with Metal MMA batch / split kernels).
        bool ok_fdec = false;
#if !defined(STRATA_GPU_METAL)
        const uint16_t* tmask = d_tree_->mask;
        if (fdec_) {
            if (nvfp4_kv()) {
                ok_fdec = fdec_xor_enabled() &&
                          fdec_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_,
                                     n_kv_, attn_scale_, score_, score_floats_, st_, false, nullptr, tmask);
            } else {
                ok_fdec = q8 ? fdec_q8(q_, kq8, vq8, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                                       attn_scale_, score_, score_floats_, st_, false, nullptr, tmask)
                             : fdec_f16(q_, S.keys, S.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_,
                                        n_kv_, attn_scale_, score_, score_floats_, st_, false, nullptr, tmask);
            }
        }
#endif
        if (!ok_fdec) {
            const int tree_cap = std::min(qsa_sel_cap_, at ? room(n) : (int) (pos + n));
            q4_tree_build_dense_sel(d_tree_, qsa_sel_ids_, tree_cap, qsa_sel_count_, pos, n, st_, at);
            bool ok_v3 = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (q4_qsa_v3_enabled()) {
                void* q8_dst = q_wo ? q8_ : nullptr;
                float* out_dst = q_wo ? nullptr : att_;
                ok_v3 = nvfp4_kv()
                    ? q4_qsa_attend_v3(q_, nullptr, nullptr, Kvq8{}, Kvq8{}, S.k_nvfp4, S.v_nvfp4,
                                       qsa_sel_ids_, tree_cap, qsa_sel_count_, out_dst, score_, score_floats_,
                                       head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_, qg_, q8_dst)
                    : q4_qsa_attend_v3(q_, kc, vc, kq8, vq8, nullptr, nullptr,
                                       qsa_sel_ids_, tree_cap, qsa_sel_count_, out_dst, score_, score_floats_,
                                       head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_, qg_, q8_dst);
                if (ok_v3) attn_gated_done = true;
            }
#endif
            if (!ok_v3) {
                if (nvfp4_kv()) {
                    q4_qsa_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, tree_cap, qsa_sel_count_,
                                        att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_);
                } else {
                    q4_qsa_attend(q_, kc, vc, kq8, vq8, qsa_sel_ids_, tree_cap, qsa_sel_count_,
                                  att_, score_, score_floats_, head_dim_, n_head_, n_kv_, n, attn_scale_, 0, st_);
                }
            }
        }
    } else
#endif
    if (use_qsa) {
        if (!idx_q_rope_done) {
            head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                           first, n, rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
        }
        const int top_blocks = qsa_top_blocks(B.idx_block);
        const int max_blocks = at ? (room(n) / B.idx_block) : (int) ((pos + n) / B.idx_block);
        const size_t hq = (size_t) n_head_ * head_dim_;
        const size_t iq = (size_t) idx_heads_ * idx_dim_;
        const int max_q_chunk = std::max(1, (int) (score_floats_ / (size_t) std::max(1, max_blocks)));
        int q_chunk = at ? n : std::min(n, max_q_chunk);
        const bool hk_rec = kv_ring() > 0 && hk_recordable(B, n);
        if (hk_rec) q_chunk = std::min(q_chunk, hk_rows_per_call());
        if (at && (size_t) q_chunk * (size_t) std::max(1, max_blocks) > score_floats_) {
            throw std::logic_error("Qwen4 QSA: score_ workspace too small for recorded batch");
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        bool try_v3_fused = q4_qsa_v3_enabled() && !hk_rec;
        bool all_v3_fused = try_v3_fused;
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
        bool try_hip_packed = !hk_rec && (B.idx_block >= 4 && B.idx_block <= 32 && (B.idx_block & (B.idx_block - 1)) == 0);
        bool all_hip_packed = try_hip_packed;
#elif defined(STRATA_GPU_METAL)
        bool try_metal_gated = q_wo && !hk_rec && q4_metal_qsa_merge_gate_q8_enabled();
        bool all_metal_gated = try_metal_gated;
        bool mid_fallback_gate = false;
#endif
        int piece = 0;
        for (int off = 0; off < n; off += q_chunk, ++piece) {
            const int m = std::min(q_chunk, n - off);
            // (a recorded call's pieces after the first score from the card's position plus their offset)
            const long long* at_c = at;
            if (hk_rec && at && off > 0) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                q4_hk_at_add(at, off, hk_at_off_ + piece, st_);
#endif
                at_c = hk_at_off_ + piece;
            }
            qsa_score_pool(idx_q_ + (size_t) off * iq, idx_pool_ptr(S), score_, max_blocks, max_blocks,
                           B.idx_block, pos + off, m, at_c);
            q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                        top_blocks, B.idx_block, pos + off, m, st_, at_c);
            if (hk_rec) {
                hk_attend(S, q_ + (size_t) off * hq, att_ + (size_t) off * hq, m, pos, n, at);
                continue;
            }
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
            if (try_hip_packed) {
                const float* qg_sub = q_wo ? nullptr : (qg_ + (size_t) off * (2 * hq));
                if (q4_qsa_attend_packed_hip(q_ + (size_t) off * hq, kc, vc, kq8, vq8,
                                             qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                             att_ + (size_t) off * hq, head_dim_, n_head_, n_kv_, m,
                                             attn_scale_, B.idx_block, qg_sub, st_)) {
                    continue;
                }
                all_hip_packed = false;
                try_hip_packed = false;
                if (off > 0 && !q_wo) {
                    q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_,
                                  qsa_sel_count_, att_ + (size_t) off * hq, score_, score_floats_, head_dim_,
                                  n_head_, n_kv_, m, attn_scale_, 0, st_);
                    mul_sigmoid(att_ + (size_t) off * hq, qg_ + (size_t) off * (2 * hq) + head_dim_, head_dim_,
                                m * n_head_, 2 * head_dim_, false, st_);
                    all_hip_packed = true;
                    continue;
                }
            }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (try_v3_fused) {
                const float* qg_sub = qg_ + (size_t) off * (2 * hq);
                void* q8_sub = q_wo ? (static_cast<uint8_t*>(q8_) + (size_t) off * (hq >> 5) * 36) : nullptr;
                float* out_sub = q_wo ? nullptr : (att_ + (size_t) off * hq);
                const int kv_hint = (int) std::min<int64_t>(pos + off + m, INT_MAX);
                const bool ok = nvfp4_kv()
                    ? q4_qsa_attend_v3(q_ + (size_t) off * hq, nullptr, nullptr, Kvq8{}, Kvq8{},
                                       S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                       out_sub, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                                       attn_scale_, 0, st_, qg_sub, q8_sub, kv_hint)
                    : q4_qsa_attend_v3(q_ + (size_t) off * hq, kc, vc, kq8, vq8,
                                       nullptr, nullptr, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                       out_sub, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                                       attn_scale_, 0, st_, qg_sub, q8_sub, kv_hint);
                if (ok) continue;
                all_v3_fused = false;
                try_v3_fused = false;
                if (off > 0) {
                    // Unlikely mid-loop fallback: finish remaining chunk unfused and gate this chunk explicitly.
                    if (nvfp4_kv()) {
                        q4_qsa_attend_nvfp4(q_ + (size_t) off * hq, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_,
                                            qsa_sel_count_, att_ + (size_t) off * hq, score_, score_floats_, head_dim_,
                                            n_head_, n_kv_, m, attn_scale_, 0, st_);
                    } else {
                        q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_,
                                      qsa_sel_count_, att_ + (size_t) off * hq, score_, score_floats_, head_dim_,
                                      n_head_, n_kv_, m, attn_scale_, 0, st_);
                    }
                    if (q_wo) q4_mul_sigmoid_q8_1(att_ + (size_t) off * hq, qg_sub, q8_sub, head_dim_, n_head_, m, st_);
                    else mul_sigmoid(att_ + (size_t) off * hq, qg_sub + head_dim_, head_dim_, m * n_head_,
                                     2 * head_dim_, false, st_);
                    all_v3_fused = true;
                    continue;
                }
            }
#elif defined(STRATA_GPU_METAL)
            if (try_metal_gated) {
                const float* qg_sub = qg_ + (size_t) off * (2 * hq);
                void* q8_sub = static_cast<uint8_t*>(q8_) + (size_t) off * (hq >> 5) * 36;
                const bool ok_gated = nvfp4_kv()
                    ? q4_qsa_attend_nvfp4_gated_try(q_ + (size_t) off * hq, S.k_nvfp4, S.v_nvfp4,
                                                    qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                                    nullptr, qg_sub, q8_sub, score_, score_floats_,
                                                    head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_)
                    : q4_qsa_attend_gated_try(q_ + (size_t) off * hq, kc, vc, kq8, vq8,
                                              qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                              nullptr, qg_sub, q8_sub, score_, score_floats_,
                                              head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
                if (ok_gated) {
                    continue;
                }
                try_metal_gated = false;
                if (off > 0) {
                    // Unlikely mid-loop fallback: earlier chunks wrote q8_ without populating att_,
                    // so finish this and all remaining chunks unfused and gate into q8_sub explicitly.
                    mid_fallback_gate = true;
                    all_metal_gated = true;
                } else {
                    all_metal_gated = false;
                }
            }
#endif
            if (nvfp4_kv()) {
                q4_qsa_attend_nvfp4(q_ + (size_t) off * hq, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_,
                                    qsa_sel_count_, att_ + (size_t) off * hq, score_, score_floats_, head_dim_,
                                    n_head_, n_kv_, m, attn_scale_, 0, st_);
            } else {
                q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                              att_ + (size_t) off * hq, score_, score_floats_, head_dim_, n_head_, n_kv_, m,
                              attn_scale_, 0, st_);
            }
#if defined(STRATA_GPU_METAL)
            if (mid_fallback_gate) {
                const float* qg_sub = qg_ + (size_t) off * (2 * hq);
                void* q8_sub = static_cast<uint8_t*>(q8_) + (size_t) off * (hq >> 5) * 36;
                q4_mul_sigmoid_q8_1(att_ + (size_t) off * hq, qg_sub, q8_sub, head_dim_, n_head_, m, st_);
            }
#endif
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        attn_gated_done = all_v3_fused;
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
        attn_gated_done = (!q_wo && all_hip_packed);
#elif defined(STRATA_GPU_METAL)
        attn_gated_done = all_metal_gated;
#endif
    } else if (nvfp4_kv()) {
        if (n >= kStageRows) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (q4_qsa_v3_enabled() &&
                q4_fattn_nvfp4_v3(q_, S.k_nvfp4, S.v_nvfp4, pos, n, q_wo ? nullptr : att_, head_dim_, n_head_, n_kv_,
                                  attn_scale_, st_, qg_, q_wo ? q8_ : nullptr)) {
                attn_gated_done = true;
            } else
#endif
            if (!(fattn_ && fattn_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                        score_, score_floats_, st_)))
                q4_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, score_, score_floats_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_);
        } else if (!(fdec_ && fdec_xor_enabled() &&
                     fdec_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_,
                                n_kv_, attn_scale_, score_, score_floats_, st_))) {
            q4_attend_nvfp4(q_, S.k_nvfp4, S.v_nvfp4, pos, n, att_, score_, score_floats_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_, false, at, at ? room(n) : 0, 0, nullptr);
        }
    } else if (n >= kStageRows) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        if (q4_dense_attend_hip(q_, kc, vc, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                q_wo ? nullptr : qg_, st_)) {
            if (!q_wo) attn_gated_done = true;
        } else
#endif
        {
            uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
            if (!(fattn_ && (q8 ? fattn_q8(q_, kq8, vq8, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_, score_,
                                           score_floats_, st_)
                                : fattn_f16(q_, S.keys, S.vals, pos, n, att_, head_dim_, n_head_, n_kv_, attn_scale_,
                                            score_, score_floats_, st_))))
                attend_batch(blas_, q_, kc, vc, pos, n, score_, score_floats_, awork_, att_, head_dim_, n_head_, n_kv_,
                             attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, q8 ? work_halves_ : 0);
        }
    } else if (!(fdec_ && pos >= fdec_from_ &&
                 (q8 ? fdec_q8(q_, kq8, vq8, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                               attn_scale_, score_, score_floats_, st_)
                     : fdec_f16(q_, S.keys, S.vals, pos, n, at, at ? room(n) : 0, att_, head_dim_, n_head_, n_kv_,
                                attn_scale_, score_, score_floats_, st_)))) {
        attend(q_, kc, vc, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_,
               0, 0, false, at, at ? room(n) : 0, 0, kq8, vq8, nullptr, score_floats_);
    }

    if (attn_gated_done) {
        lin(B.wo, att_, ao_, n, q_wo ? q8_ : nullptr);
    } else if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

void Qwen4::attn_rows(Block& B, CacheSlot& S, int, int n, bool store_only) {
    const int slot_idx = (int) (&S - slots_.data());
    const long long* at = at_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const bool nv4 = nvfp4_kv();
    const bool codes = q8 || q4;
    const int ring = kv_ring();
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;
    const bool use_qsa_sel = layer_uses_basinkv_qsa(S.il) && has_idx_pool(S) && basin_qsa_buf_ != nullptr;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Multi-segment single-launch concurrent batch path (STRATA_POLY_MULTI_SEG_ATTN=1, Basalt 9dab096b/de2a5a0b):
    // covers ALL 4 KV formats (nvfp4, q8_0, q4_0, fp16), single-token and multi-token --batch-mtp windows,
    // and both dense causal and mixed/sparse QSA batches in ONE attention launch + fused gate/Q8_1 quant.
    // STRATA_POLY_MULTI_SEG_ATTN=0 rolls back to the exact stock per-slot loop below.
    if (!basinkv_on() && ring == 0 && d_seg_slots_ != nullptr && S.seg_idx >= 0 && seg_slot_stride_ > 0 &&
        n >= 1 && n <= kQsaSegMaxRows && q4_multi_seg_attn_enabled()) {
        const QsaSegSlot* layer_slots = d_seg_slots_ + (size_t) S.seg_idx * (size_t) seg_slot_stride_;
        QsaSegRowMap row_map{};
        int max_sized = 0;
        for (int r = 0; r < n; ++r) {
            row_map.slot[r] = (uint8_t) rows_of_[r].seq;
            const int64_t keep = pos_;
            pos_ = rows_of_[r].pos;
            const int sized = room(1);
            pos_ = keep;
            if (sized > max_sized) max_sized = sized;
        }
        const bool any_sparse = (B.idx_block > 0 && max_sized > idx_top_k_);

        if (B.idx_block > 0) {
            if (store_only) {
                lin(B.idx_k_proj, xn_, idx_kraw_, n);
            } else {
                lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, nullptr);
            }
            q4_idx_store_pool_seg(idx_kraw_, fp(B.idx_k_norm), layer_slots, row_map, at,
                                  idx_dim_, B.idx_block, n_rot_, theta_scale_, sections_, n, rms_eps_, st_);
        }
        if (!store_only) lin(B.wq, xn_, qg_, n, xq_);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);

        if (!store_only) {
            head_norm_rope_rows(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
        }
        head_norm_rope_rows(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_,
                            theta_scale_, n, rms_eps_, st_, sections_, at + 1);

        const int kv_mode = nv4 ? kQsaSegNvfp4 : (q4 ? kQsaSegQ4_0 : (q8 ? kQsaSegQ8_0 : kQsaSegFp16));
        q4_kv_store_seg(k_, v_, layer_slots, row_map, at, kv_mode, n_kv_, head_dim_, q8 ? kv_rs_ : 0, n, st_);
        if (store_only) return;

        if (any_sparse) {
            head_norm_rope_rows(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
            const int top_blocks = qsa_top_blocks(B.idx_block);
            const int max_blocks = std::max(1, max_sized / B.idx_block);
            const int q_chunk = std::max(1, std::min(n, (int) (score_floats_ / (size_t) max_blocks)));
            for (int off = 0; off < n; off += q_chunk) {
                const int m = std::min(q_chunk, n - off);
                QsaSegRowMap sub_map{};
                for (int r = 0; r < m; ++r) sub_map.slot[r] = row_map.slot[off + r];
                q4_qsa_score_seg(idx_q_ + (size_t) off * iq, layer_slots, sub_map, at + 2 * off,
                                 score_, max_blocks, max_blocks, top_blocks, idx_heads_, idx_dim_, B.idx_block, m, st_);
                q4_qsa_topk_seg(score_, max_blocks, qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_,
                                qsa_sel_cap_, qsa_sel_count_ + off, top_blocks, B.idx_block, at + 2 * off, m, st_);
            }
        }

        const bool q_wo = mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
        const int max_kv_cells = any_sparse ? qsa_sel_cap_ : std::max(1, max_sized);
        if (q4_seg_attend(q_, layer_slots, row_map, at,
                          any_sparse ? qsa_sel_ids_ : nullptr, qsa_sel_cap_, any_sparse ? qsa_sel_count_ : nullptr,
                          q_wo ? nullptr : att_, score_, score_floats_, kv_mode, any_sparse, max_kv_cells,
                          head_dim_, n_head_, n_kv_, q8 ? kv_rs_ : 0, n, attn_scale_, st_,
                          qg_, q_wo ? q8_ : nullptr)) {
            lin(B.wo, att_, ao_, n, q_wo ? q8_ : nullptr);
            return;
        }
        // Unlikely fallback if q4_seg_attend declined: KV & Q/K RoPE are already written; run per-slot attend only.
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            const long long* ai = at + 2 * i;
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
            Kvq8 kq{}, vq{};
            uint16_t *kc = nullptr, *vc = nullptr;
            uint8_t *knv4 = nullptr, *vnv4 = nullptr;
            if (nv4) {
                knv4 = (uint8_t*) seq_buf(r.seq, S.k_nvfp4);
                vnv4 = (uint8_t*) seq_buf(r.seq, S.v_nvfp4);
            } else if (codes) {
                kq = {(int8_t*) seq_buf(r.seq, S.k_codes), (uint16_t*) seq_buf(r.seq, S.k_scales), q8 ? kv_rs_ : 0};
                vq = {(int8_t*) seq_buf(r.seq, S.v_codes), (uint16_t*) seq_buf(r.seq, S.v_scales), q8 ? kv_rs_ : 0};
            } else {
                kc = (uint16_t*) seq_buf(r.seq, S.keys);
                vc = (uint16_t*) seq_buf(r.seq, S.vals);
            }
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            if (any_sparse) {
                if (nv4)
                    q4_qsa_attend_nvfp4(q_ + (size_t) i * hq, knv4, vnv4, qsa_sel_ids_ + (size_t) i * qsa_sel_cap_,
                                        qsa_sel_cap_, qsa_sel_count_ + i, att_ + (size_t) i * hq, score_, score_floats_,
                                        head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
                else
                    q4_qsa_attend(q_ + (size_t) i * hq, kc, vc, kq, vq, qsa_sel_ids_ + (size_t) i * qsa_sel_cap_,
                                  qsa_sel_cap_, qsa_sel_count_ + i, att_ + (size_t) i * hq, score_, score_floats_,
                                  head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
            } else if (nv4) {
                q4_attend_nvfp4(q_ + (size_t) i * hq, knv4, vnv4, r.pos, m, att_ + (size_t) i * hq, score_,
                                score_floats_, head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
            } else {
                attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_,
                       n_head_, n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, 0, kq, vq);
            }
        }
        if (q_wo) {
            q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
            lin(B.wo, att_, ao_, n, q8_);
        } else {
            mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
            lin(B.wo, att_, ao_, n);
        }
        return;
    }
#endif

    const bool want_idx = (B.idx_block > 0 && !basinkv_on()) || use_qsa_sel;
    bool idx_proj_done = false;
    bool qkv_proj_done = false;
    if (!store_only) {
        if (want_idx) {
            const Dev* ws5[5] = {&B.wq, &B.wk, &B.wv, &B.idx_q_proj, &B.idx_k_proj};
            float* ys5[5] = {qg_, kraw_, v_, idx_qraw_, idx_kraw_};
            if (lin_mixed(ws5, ys5, 5, n)) idx_proj_done = qkv_proj_done = true;
        }
        if (!qkv_proj_done) {
            const Dev* ws3[3] = {&B.wq, &B.wk, &B.wv};
            float* ys3[3] = {qg_, kraw_, v_};
            qkv_proj_done = lin_mixed(ws3, ys3, 3, n);
        }
    }
    if (want_idx) {
        if (store_only) lin(B.idx_k_proj, xn_, idx_kraw_, n, xq_);
        else if (!idx_proj_done) lin_pair(B.idx_q_proj, B.idx_k_proj, xn_, idx_qraw_, idx_kraw_, n, xq_);
        if (n <= Q4IdxSeqs::kMax) {
#if defined(STRATA_GPU_METAL)
            if (idx_pool_fp16()) {
                Q4IdxSeqsF16 iseq;
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, S.idx_raw_ring);
                    iseq.pool[r] = (uint16_t*) seq_buf(rows_of_[r].seq, S.idx_pool_f16);
                }
                q4_idx_store_pool_seqs_f16(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                           theta_scale_, sections_, n, rms_eps_, st_);
            } else
#endif
            {
                Q4IdxSeqs iseq;
                for (int r = 0; r < n; ++r) {
                    iseq.raw_ring[r] = (float*) seq_buf(rows_of_[r].seq, S.idx_raw_ring);
                    iseq.pool[r] = (float*) seq_buf(rows_of_[r].seq, S.idx_pool);
                }
                q4_idx_store_pool_seqs(idx_kraw_, fp(B.idx_k_norm), iseq, at, idx_dim_, B.idx_block, n_rot_,
                                       theta_scale_, sections_, n, rms_eps_, st_);
            }
        } else {
            for (int i = 0, m; i < n; i += m) {
                const Row& r = rows_of_[i];
                m = 1;
                while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
                idx_store_pool_raw(idx_kraw_ + (size_t) i * idx_dim_, fp(B.idx_k_norm),
                                   (float*) seq_buf(r.seq, S.idx_raw_ring), seq_buf(r.seq, idx_pool_ptr(S)),
                                   B.idx_block, 0, 0, m, at + 2 * i, nullptr);
            }
        }
    }

    if (!qkv_proj_done) {
        SameX same(*this);
        if (!store_only) lin(B.wq, xn_, qg_, n, xq_);
        const Dev* ws2[2] = {&B.wk, &B.wv};
        float* ys2[2] = {kraw_, v_};
        if (!lin_mixed(ws2, ys2, 2, n)) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_);
    }

    // Check if any sequence exceeds idx_top_k_ (requiring QSA sparse path) or BasinKV resident_tokens under --basinkv-qsa.
    bool any_sparse = false;
    if (!store_only && ((B.idx_block > 0 && !basinkv_on()) || use_qsa_sel)) {
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
            if (use_qsa_sel) {
                const BasinKvPool* pool = basinkv_of(r.seq);
                if (pool && r.pos + m > pool->resident_tokens()) {
                    any_sparse = true;
                    break;
                }
            } else {
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int sized = room(m);
                pos_ = keep;
                if (sized > idx_top_k_) {
                    any_sparse = true;
                    break;
                }
            }
        }
        if (any_sparse) {
            head_norm_rope_rows(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                                theta_scale_, n, rms_eps_, st_, sections_, at + 1);
        }
    }

    if (!store_only)
        head_norm_rope_rows(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, n, rms_eps_,
                            st_, sections_, at + 1);
    head_norm_rope_rows(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, n, rms_eps_,
                        st_, sections_, at + 1);
#if !defined(STRATA_GPU_METAL)
    const bool batch_kv_f16 =
        !basinkv_on() && ring == 0 && !nv4 && !q4 && !q8 && n <= Q4KvF16Seqs::kMax && q4_batch_kv_f16_enabled();
    if (batch_kv_f16) {
        Q4KvF16Seqs kv_seqs{};
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
            uint16_t* kc = (uint16_t*) seq_buf(r.seq, S.keys);
            uint16_t* vc = (uint16_t*) seq_buf(r.seq, S.vals);
            for (int j = 0; j < m; ++j) {
                kv_seqs.keys[i + j] = kc;
                kv_seqs.vals[i + j] = vc;
            }
        }
        q4_kv_append_f16_seqs(k_, v_, kv_seqs, at, (int) kv, n, st_);
    }
#else
    const bool batch_kv_f16 = false;
    if (!basinkv_on() && !nv4 && !q4 && ring == 0 && head_dim_ == 256 &&
        n >= 1 && n <= Q4MetalKvSeqs::kMax && opt_.metal_optimize) {
        Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = n;
        kv_seqs.is_q8 = q8 ? 1 : 0;
        int max_room = 1;
        for (int r = 0; r < n; ++r) {
            const int seq = rows_of_[r].seq;
            if (q8) {
                kv_seqs.k_data[r] = seq_buf(seq, S.k_codes);
                kv_seqs.k_scales[r] = seq_buf(seq, S.k_scales);
                kv_seqs.v_data[r] = seq_buf(seq, S.v_codes);
                kv_seqs.v_scales[r] = seq_buf(seq, S.v_scales);
            } else {
                kv_seqs.k_data[r] = seq_buf(seq, S.keys);
                kv_seqs.v_data[r] = seq_buf(seq, S.vals);
            }
            const int64_t keep = pos_;
            pos_ = rows_of_[r].pos;
            const int rm = room(1);
            pos_ = keep;
            if (rm > max_room) max_room = rm;
        }
        q4_kv_store_seqs_metal(k_, v_, kv_seqs, at, (int) kv, st_);
        if (store_only) return;
        const bool q_wo = mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
        if (!any_sparse) {
            if (q4_attend_seqs_256_metal(q_, kv_seqs, at, max_room, q_wo ? nullptr : att_, qg_, q_wo ? q8_ : nullptr,
                                         n_head_, n_kv_, attn_scale_, st_)) {
                lin(B.wo, att_, ao_, n, q_wo ? q8_ : nullptr);
                return;
            }
        } else if (B.idx_block > 0 && qsa_sel_ids_ && qsa_sel_count_) {
            const int top_blocks = qsa_top_blocks(B.idx_block);
            const int max_blocks = std::max(1, max_room / B.idx_block);
            const int q_chunk = std::max(1, std::min(n, (int) (score_floats_ / (size_t) max_blocks)));
            if (idx_pool_fp16()) {
                const uint16_t* pools[Q4MetalKvSeqs::kMax]{};
                for (int r = 0; r < n; ++r) pools[r] = (const uint16_t*) seq_buf(rows_of_[r].seq, S.idx_pool_f16);
                for (int off = 0; off < n; off += q_chunk) {
                    const int m = std::min(q_chunk, n - off);
                    q4_qsa_score_seqs_metal_f16(idx_q_ + (size_t) off * iq, pools + off, score_, max_blocks, max_blocks,
                                                idx_heads_, idx_dim_, B.idx_block, at + 2 * off, m, st_);
                    q4_qsa_topk_seqs_metal(score_, max_blocks, qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_,
                                           qsa_sel_cap_, qsa_sel_count_ + off, top_blocks, B.idx_block, at + 2 * off, m, st_);
                }
            } else {
                const float* pools[Q4MetalKvSeqs::kMax]{};
                for (int r = 0; r < n; ++r) pools[r] = (const float*) seq_buf(rows_of_[r].seq, S.idx_pool);
                for (int off = 0; off < n; off += q_chunk) {
                    const int m = std::min(q_chunk, n - off);
                    q4_qsa_score_seqs_metal(idx_q_ + (size_t) off * iq, pools + off, score_, max_blocks, max_blocks,
                                            idx_heads_, idx_dim_, B.idx_block, at + 2 * off, m, st_);
                    q4_qsa_topk_seqs_metal(score_, max_blocks, qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_,
                                           qsa_sel_cap_, qsa_sel_count_ + off, top_blocks, B.idx_block, at + 2 * off, m, st_);
                }
            }
            const int max_sel = std::min(max_room, qsa_sel_cap_);
            if (q4_attend_seqs_256_qsa_metal(q_, kv_seqs, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, max_sel,
                                             q_wo ? nullptr : att_, qg_, q_wo ? q8_ : nullptr,
                                             n_head_, n_kv_, attn_scale_, st_)) {
                lin(B.wo, att_, ao_, n, q_wo ? q8_ : nullptr);
                return;
            }
        }
    }
#endif

    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = 1;
        while (i + m < n && rows_of_[i + m].seq == r.seq) ++m;
        if (basinkv_on()) {
            BasinKvPool* pool = basinkv_of(r.seq);
            if (!pool || S.basin_layer < 0) throw std::logic_error("Qwen4 BasinKV: missing sequence pool");
            if (store_only) {
                if (pool->seq_len(S.basin_layer) > (int32_t) r.pos)
                    pool->truncate_layer(S.basin_layer, (int32_t) r.pos, st_);
                if (S.il == n_layer_) pool->pad_zeros_to(S.basin_layer, (int32_t) r.pos, st_);
                for (int t = 0; t < m; ++t) {
                    pool->append_decode_token_f32(S.basin_layer, k_ + (size_t) (i + t) * kv,
                                                  v_ + (size_t) (i + t) * kv, (int32_t) (r.pos + t), st_);
                }
                continue;
            }
            const int res = pool->resident_tokens();
            const bool q8_hot = pool->hot_quant() == BasinHotQuant::kQ8_0;
            uint16_t* hk = q8_hot ? nullptr : pool->hot_k(S.basin_layer);
            uint16_t* hv = q8_hot ? nullptr : pool->hot_v(S.basin_layer);
            const Kvq8 kq8 = q8_hot ? Kvq8{pool->hot_k_q8(S.basin_layer), pool->hot_k_scale(S.basin_layer), kv} : Kvq8{};
            const Kvq8 vq8 = q8_hot ? Kvq8{pool->hot_v_q8(S.basin_layer), pool->hot_v_scale(S.basin_layer), kv} : Kvq8{};
            const bool graph_cap = recording_ && !direct_;
            if (!graph_cap && S.il == n_layer_) pool->pad_zeros_to(S.basin_layer, (int32_t) r.pos, st_);
            if (graph_cap) {
                const long long* d_epos = pool->d_eff_pos(S.basin_layer);
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int r_room = room(m);
                pos_ = keep;
                const int eff_room = (r.pos + m <= res) ? std::min({r_room, res, opt_.max_context})
                                                        : std::min(res, opt_.max_context);
                const int64_t bucket_pos = (r.pos + m <= res) ? (r.pos + m - 1) : (int64_t) res - 1;
                for (int t = 0; t < m; ++t) {
                    pool->append_decode_token_graph_f32(S.basin_layer, k_ + (size_t) (i + t) * kv,
                                                        v_ + (size_t) (i + t) * kv, ai + 2 * t, st_);
                    const float* q_t = q_ + (size_t) (i + t) * hq;
                    float* out_t = att_ + (size_t) (i + t) * hq;
                    if (!(fdec_ && bucket_pos >= fdec_from_ &&
                          (q8_hot ? fdec_q8(q_t, kq8, vq8, r.pos + t, 1, d_epos, eff_room, out_t, head_dim_, n_head_,
                                            n_kv_, attn_scale_, score_, score_floats_, st_)
                                  : fdec_f16(q_t, hk, hv, r.pos + t, 1, d_epos, eff_room, out_t, head_dim_, n_head_,
                                             n_kv_, attn_scale_, score_, score_floats_, st_))))
                        attend(q_t, hk, hv, r.pos + t, 1, score_, chunk_, out_t, head_dim_, n_head_, n_kv_,
                               attn_scale_, st_, 0, 0, false, d_epos, eff_room, 0, kq8, vq8, nullptr,
                               score_floats_);
                }
                // Select strictly from the anchor row (t == 0) AFTER all m rows have attended, passing
                // seq_len_back = m - 1 so eligibility uses the anchor length (*d_seq_len - (m - 1) == r.pos + 1).
                // This avoids a mid-layer join_bg_in_capture() barrier between t == 0 and t == 1 (letting bg_stream
                // overlap with wo/MoE/later layers until on_end_capture()) while isolating the sparse working set
                // from any speculative guess row (t > 0), including across 16-token block boundaries.
                pool->submit_lookahead_graph_f32(S.basin_layer, q_ + (size_t) i * hq, st_, -1, m - 1);
            } else {
                // Process rows in contiguous block segments (restoring batched seg_n == 2 attention on 15/16 steps
                // when m == 2), then run anchor-only lookahead/QSA selection with seq_len_back = m - 1 so bg_stream
                // overlaps instead of stalling t == 1 on wait_layer_ready(), while keeping rejected guesses isolated
                // from the sparse working set (matching graph_cap). Accepted guesses defer selection by 1 token.
                const int blk_sz = pool->config().block_size;
                for (int off = 0; off < m;) {
                    const int64_t cur_pos = r.pos + off;
                    const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
                    const int seg_n = std::min(m - off, rem_in_blk);
                    for (int t = 0; t < seg_n; ++t) {
                        pool->append_decode_token_f32(S.basin_layer, k_ + (size_t) (i + off + t) * kv,
                                                      v_ + (size_t) (i + off + t) * kv, (int32_t) (cur_pos + t), st_);
                    }
                    const int64_t epos = pool->effective_pos(cur_pos);
                    const float* q_seg = q_ + (size_t) (i + off) * hq;
                    float* out_seg = att_ + (size_t) (i + off) * hq;
                    if (!(fdec_ && epos >= fdec_from_ &&
                          (q8_hot ? fdec_q8(q_seg, kq8, vq8, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_,
                                            n_kv_, attn_scale_, score_, score_floats_, st_)
                                  : fdec_f16(q_seg, hk, hv, epos, seg_n, nullptr, 0, out_seg, head_dim_, n_head_, n_kv_,
                                             attn_scale_, score_, score_floats_, st_))))
                        attend(q_seg, hk, hv, epos, seg_n, score_, chunk_, out_seg, head_dim_, n_head_, n_kv_,
                               attn_scale_, st_, 0, 0, false, nullptr, 0, 0, kq8, vq8, nullptr, score_floats_);
                    off += seg_n;
                }
                const int anchor_row = i;
                const int64_t anchor_pos = r.pos;
                if (use_qsa_sel) {
                    if (float* dst = pool->external_scores_buffer(S.basin_layer)) {
                        const int ratio = std::max(1, pool->config().block_size / B.idx_block);
                        const int nb4 = (int) ((anchor_pos + 1) / B.idx_block);
                        const int nb16 = nb4 / ratio;
                        if (nb16 <= 0 || anchor_pos + 1 <= res) {
                            pool->submit_select_from_scores(S.basin_layer, dst, st_, opt_.basinkv_cap, m - 1);
                        } else {
                            pool->wait_layer_ready(S.basin_layer, st_);
                            qsa_score_pool(idx_q_ + (size_t) anchor_row * iq, seq_buf(r.seq, idx_pool_ptr(S)),
                                           basin_qsa_buf_, nb4, nb4, B.idx_block, anchor_pos, 1, nullptr);
                            basinkv_qsa_reduce_blocks(basin_qsa_buf_, nb4, dst, basin_bscore_blocks_,
                                                      basin_bscore_blocks_, ratio, n_kv_, st_);
                            pool->submit_select_from_scores(S.basin_layer, dst, st_, opt_.basinkv_cap, m - 1);
                        }
                    }
                } else {
                    pool->submit_lookahead_f32(S.basin_layer, q_ + (size_t) anchor_row * hq, st_, -1, m - 1);
                }
            }
            continue;
        }
        if (ring > 0) {
            store_ring(S, r.pos, m, k_ + (size_t) i * kv, v_ + (size_t) i * kv);
            if (store_only) continue;
            if (B.idx_block > 0 && r.pos + m > qsa_dense_limit(B.idx_block))
                attn_stream_qsa(B, S, slot_idx, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq,
                                idx_q_ + (size_t) i * iq, seq_buf(r.seq, idx_pool_ptr(S)));
            else
                attn_stream_dense(S, slot_idx, r.pos, m, q_ + (size_t) i * hq, att_ + (size_t) i * hq);
            continue;
        }
        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        uint8_t *knv4 = nullptr, *vnv4 = nullptr;
        if (nv4) {
            knv4 = (uint8_t*) seq_buf(r.seq, S.k_nvfp4);
            vnv4 = (uint8_t*) seq_buf(r.seq, S.v_nvfp4);
            q4_kv_store_nvfp4_at(k_ + (size_t) i * kv, v_ + (size_t) i * kv, knv4, vnv4, n_kv_, head_dim_, ai, m, 0,
                                 st_);
        } else if (q4) {
            kq = {(int8_t*) seq_buf(r.seq, S.k_codes), (uint16_t*) seq_buf(r.seq, S.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, S.v_codes), (uint16_t*) seq_buf(r.seq, S.v_scales), 0};
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, S.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, S.v_q4);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_ + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, m, st_, ai);
        } else if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, S.k_codes), (uint16_t*) seq_buf(r.seq, S.k_scales), kv_rs_};
            vq = {(int8_t*) seq_buf(r.seq, S.v_codes), (uint16_t*) seq_buf(r.seq, S.v_scales), kv_rs_};
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
            store_q8_at(v_ + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_, kv_rs_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, S.keys);
            vc = (uint16_t*) seq_buf(r.seq, S.vals);
            if (!batch_kv_f16) {
                store_f16_at(k_ + (size_t) i * kv, kc, (int) kv, ai, m, 0, st_);
                store_f16_at(v_ + (size_t) i * kv, vc, (int) kv, ai, m, 0, st_);
            }
        }
        if (store_only) continue;
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        if (B.idx_block > 0 && sized > idx_top_k_) {
            const int max_blocks = sized / B.idx_block;
            const void* pool = seq_buf(r.seq, idx_pool_ptr(S));
            const int q_chunk = std::max(1, std::min(m, (int) (score_floats_ / (size_t) std::max(1, max_blocks))));
            const int top_blocks = qsa_top_blocks(B.idx_block);
            for (int off = 0; off < m; off += q_chunk) {
                const int mc = std::min(q_chunk, m - off);
                const long long* ac = ai ? (ai + 2 * off) : nullptr;
                qsa_score_pool(idx_q_ + (size_t) (i + off) * iq, pool, score_, max_blocks, max_blocks,
                               B.idx_block, r.pos + off, mc, ac);
                q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            top_blocks, B.idx_block, r.pos + off, mc, st_, ac);
                if (nv4)
                    q4_qsa_attend_nvfp4(q_ + (size_t) (i + off) * hq, knv4, vnv4, qsa_sel_ids_, qsa_sel_cap_,
                                        qsa_sel_count_, att_ + (size_t) (i + off) * hq, score_, score_floats_,
                                        head_dim_, n_head_, n_kv_, mc, attn_scale_, 0, st_);
                else
                    q4_qsa_attend(q_ + (size_t) (i + off) * hq, kc, vc, kq, vq, qsa_sel_ids_, qsa_sel_cap_,
                                  qsa_sel_count_, att_ + (size_t) (i + off) * hq, score_, score_floats_, head_dim_,
                                  n_head_, n_kv_, mc, attn_scale_, 0, st_);
            }
        } else if (nv4) {
            q4_attend_nvfp4(q_ + (size_t) i * hq, knv4, vnv4, r.pos, m, att_ + (size_t) i * hq, score_, score_floats_,
                            head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
        } else if (!(fdec_ && r.pos >= fdec_from_ &&
                     (codes ? fdec_q8(q_ + (size_t) i * hq, kq, vq, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                      head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)
                            : fdec_f16(q_ + (size_t) i * hq, kc, vc, r.pos, m, ai, sized, att_ + (size_t) i * hq,
                                       head_dim_, n_head_, n_kv_, attn_scale_, score_, score_floats_, st_)))) {
            attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
                   n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, 0, kq, vq);
        }
    }
    if (store_only) return;
    const bool q_wo =
#if defined(STRATA_GPU_METAL)
        opt_.metal_optimize &&
#endif
        mat_uses_q8_1(B.wo, n) && ((n_head_ * head_dim_) % 32 == 0);
    if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
}

// ---- Opt-in Looped Qwen4 Bridges & Layer Composition ----

int Qwen4::next_layer(int il) {
    if (loop_on() && il == loop_core_end_ - 1) {
        if (pass_ + 1 < loop_n_pass_) {
            ++pass_;
            return loop_core_start_;
        }
        pass_ = 0;
    }
    return il + 1;
}

bool Qwen4::can_defer_step(int il) const {
    if (loop_on() && (il == loop_core_start_ - 1 || il == loop_core_end_ - 1)) return false;
    return Engine::can_defer_step(il);
}

void Qwen4::apply_loop_entry(int pass, int n) {
#if !defined(STRATA_GPU_METAL)
    const auto& PG = loop_dev_.passes[(size_t) (pass - 1)];
    q4_loop_entry_prep(loop_anchor_, loop_s_prev_, fp(loop_dev_.entry_norm_s), fp(loop_dev_.entry_norm_a),
                       loop_cat_, loop_stats_, n_embd_, hc_, n, rms_eps_, loop_s_hat_mul_ref_rms_, st_);
    lin(loop_dev_.entry_a, loop_cat_, loop_lo_, n);
    lin(loop_dev_.entry_b, loop_lo_, loop_delta_, n);
    q4_loop_entry_combine(loop_anchor_, loop_cat_, loop_delta_, loop_stats_,
                          fp(PG.gs_tanh), fp(PG.gm_eff), r_, n_embd_, hc_, n, rms_eps_, loop_delta_rms_match_, st_);
#else
    (void) pass;
    (void) n;
#endif
}

void Qwen4::apply_loop_mixer(int pass, int mi, const float* m_src, int n) {
#if !defined(STRATA_GPU_METAL)
    const auto& M = loop_dev_.mixers[(size_t) mi];
    const auto& MG = loop_dev_.passes[(size_t) (pass - 1)].mixer_gates[(size_t) mi];
    q4_gr_norm_quant(m_src, fp(M.norm), loop_cat_, nullptr, n_embd_, hc_, n, rms_eps_, st_);
    lin(M.mix_a, loop_cat_, loop_lo_, n);
    lin(M.mix_b, loop_lo_, loop_delta_, n);
    q4_loop_mixer_combine(r_, loop_delta_, fp(MG.one_plus_dkappa_eff), fp(MG.gamma_eff),
                          n_embd_, hc_, n, rms_eps_, loop_delta_rms_match_, st_);
#else
    (void) pass;
    (void) mi;
    (void) m_src;
    (void) n;
#endif
}

bool Qwen4::agg_can_defer_tail(int il) const {
    if (loop_on() || opt_.dump) return false;
    if (il < lo_ || il + 1 >= hi_ || il + 1 >= n_layer_) return false;
    if ((size_t) (il + 1) >= blocks_.size() || (size_t) (il + 1) >= layers_.size()) return false;
    if (blocks_[(size_t) (il + 1)].has_ple) return false;
    if (df2_ && !df2_tap_block_input_ && il < (int) df2_tap_slot_.size() && df2_tap_slot_[(size_t) il] >= 0)
        return false;
    if (opt_.defer_rank >= 0 && can_defer_step(il)) return false;
    return layers_[(size_t) il].moe && layers_[(size_t) il].mmq &&
           layers_[(size_t) (il + 1)].moe && layers_[(size_t) (il + 1)].mmq;
}

void Qwen4::agg_set_deferred_tail(bool active, const float* tail_state) {
    gr_deferred_write_ = active;
    gr_deferred_moe_combine_ = false;
    gr_deferred_inj_ptr_ = active ? tail_state : nullptr;
}

void Qwen4::layer_head(Layer& L, int il, int n) {
    if (il == lo_ && (!loop_on() || il != loop_core_start_ || pass_ == 0)) {
        if (il != loop_core_start_) pass_ = 0;
        gr_deferred_write_ = false;
        gr_deferred_moe_combine_ = false;
        gr_deferred_inj_ptr_ = nullptr;
    }
    Block& B = blocks_[(size_t) il];
    CacheSlot& S = active_slot(il);
    const bool deferred = gr_deferred_write_;
    const bool deferred_mc = gr_deferred_moe_combine_;
    const float* const deferred_inj = gr_deferred_inj_ptr_ ? gr_deferred_inj_ptr_ : gr_inj_ffn_;
    gr_deferred_write_ = false;
    gr_deferred_moe_combine_ = false;
    gr_deferred_inj_ptr_ = nullptr;
    sh_gu_mode_ = 0;
    if (B.has_ple) {
        ple(B, n);
        dbg("ple", il, r_, hc_dim_);
    }
    if (loop_on()) {
        auto copy_hc = [&](const float* src, float* dst) {
            const size_t cnt = (size_t) n * (size_t) hc_dim_;
            if (n < kStageRows) copy2(src, dst, (int) cnt, nullptr, nullptr, 0, st_);
            else ck(cudaMemcpyAsync(dst, src, cnt * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "loop copy");
        };
        if (il == loop_core_start_) {
            if (pass_ == 0) copy_hc(r_, loop_anchor_);
            else apply_loop_entry(pass_, n);
            dbg("loop_in", il, r_, hc_dim_);
        }
        const int mi = loop_mixer_slot_[(size_t) il];
        if (mi >= 0) {
            if (!loop_mixer_core_exit_ && pass_ == 0) {
                copy_hc(r_, loop_taps_[(size_t) mi]);
            } else if (pass_ > 0) {
                if (!loop_mixer_core_exit_ && pass_ + 1 < loop_n_pass_) copy_hc(r_, loop_next_taps_[(size_t) mi]);
                const float* m_src = loop_mixer_core_exit_ ? loop_s_prev_ : loop_taps_[(size_t) mi];
                apply_loop_mixer(pass_, mi, m_src, n);
                dbg("loop_mix", il, r_, hc_dim_);
            }
        }
    }
#if defined(STRATA_GPU_METAL)
    // During Metal FP16 matrix-unit prefill (n >= kStageRows), every dense and MoE projection uses Mmq::quantize
    // (poly_tohalf -> FP16), never xq_ (Q8_1). Skipping wasted Q8_1 quantization inside q4_gr_gate_mean saves ~40 ms/16K.
    void* const gr_xq = (n >= kStageRows && mmq_ && mm_rows_active(n_embd_)) ? nullptr : xq_;
#elif defined(STRATA_USE_HIP)
    // During HIP batched prefill (n >= kStageRows with mmq_), downstream linear layers use F16 WMMA / Mmq / DenseTc
    // and never read Q8_1 xq_. Skipping dead Q8_1 quant saves ~470 ms at 8K prefill and enables F16 WMMA GR path.
    void* const gr_xq = (mmq_ && n >= kStageRows) ? nullptr : xq_;
#else
    void* const gr_xq = xq_;
#endif
    if (deferred) {
#if defined(STRATA_GPU_METAL)
        if (deferred_mc) {
            const Q4GrMoeCombine mc{sh_fo_, sg_, d_, d_wts_, n_used_};
            gr_read_after_write(B.hc_attn, r_, fo_, deferred_inj, xn_, gr_xq, gr_inj_attn_, n, &mc);
        } else {
            gr_read_after_write(B.hc_attn, r_, fo_, deferred_inj, xn_, gr_xq, gr_inj_attn_, n);
        }
#else
        (void) deferred_mc;
        gr_read_after_write(B.hc_attn, r_, fo_, deferred_inj, xn_, gr_xq, gr_inj_attn_, n);
#endif
    } else {
        gr_read(B.hc_attn, r_, xn_, gr_xq, gr_inj_attn_, n);
    }
    dbg("attn_in", il, xn_, n_embd_);
#if defined(STRATA_GPU_METAL)
    if (df2_ && df2_tap_block_input_ && df2_multi_on_ && rows_of_ && in_step_ && ro_verify_ &&
        d_df2_multi_taps_ && n <= kDf2MultiTapRows && il < (int) df2_tap_slot_.size()) {
        const bool allow_df2_tap =
            !loop_on() || il < loop_core_start_ || il >= loop_core_end_ || pass_ == loop_n_pass_ - 1;
        const int slot = allow_df2_tap ? df2_tap_slot_[(size_t) il] : -1;
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            float* dst = d_df2_multi_taps_ + (size_t) slot * (size_t) n_embd_;
            DFlash2Drafter::tap_copy_rows(xn_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        }
    }
#endif
    if (in_step_batch_df2_ && df2_ && df2_tap_block_input_ && d_batch_df2_step_taps_ &&
        il < (int) df2_tap_slot_.size() && n <= kBatchRoMaxRows) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            float* dst = d_batch_df2_step_taps_ + (size_t) slot * (size_t) n_embd_;
            DFlash2Drafter::tap_copy_rows(xn_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        }
    }
    if (df2_ && df2_tap_block_input_ && !rows_of_ && !in_step_ && !in_co_read_ && il < (int) df2_tap_slot_.size()) {
        const bool allow_df2_tap =
            !loop_on() || il < loop_core_start_ || il >= loop_core_end_ || pass_ == loop_n_pass_ - 1;
        const int slot = allow_df2_tap ? df2_tap_slot_[(size_t) il] : -1;
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kLandingRows) {
                float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                DFlash2Drafter::tap_copy_rows(xn_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
                // Pillar 4A: all 5 block-input taps [20,24,28,32,36] are complete at Layer 36.
                // Signal ev_df2_tap_ here (as an external graph event node when capturing) so Stream 2
                // early_commit overlaps completely with Layer 36-39 + LM head (~1.6 ms window).
                if (slot == nt - 1 && n <= DFlash2Drafter::kLandingRows && !halves_ && df2_early_commit_ &&
                    !df2_in_replay_ && !df2_ring_dirty_ && !tree_verify_ && !split_ && df2_row_off_ == 0) {
                    const unsigned ev_flags = recording_ ? cudaEventRecordExternal : cudaEventRecordDefault;
                    ck(cudaEventRecordWithFlags((cudaEvent_t) ev_df2_tap_, cs(st_), ev_flags), "ev_df2_tap l36");
                    df2_l36_ev_ready_ = true;
                }
#endif
            } else if (!recording_ && !df2_in_replay_) {
                const int64_t keep = df2_->config().use_sliding_window
                                         ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                                         : kDf2Ring;
                const bool skip_early_df2 =
                    df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos_ + n) <= (prompt_end_hint_ - keep);
                if (!skip_early_df2) {
                    const int64_t p0 = pos_;
                    int off = 0;
                    if (df2_->config().use_sliding_window && prompt_end_hint_ > 0) {
                        const int64_t need_from = prompt_end_hint_ - keep;
                        if (need_from > p0) off = (int) std::min<int64_t>(n, need_from - p0);
                    }
                    const int64_t p_start = p0 + off;
#if defined(STRATA_GPU_METAL)
                    if (d_df2_ring_) {
                        // Metal UMA zero-blit path: copy block-input taps directly into unified h_df2_ring_
                        // (<=2 compute dispatches, 0 BlitCommandEncoder round-trips).
                        while (off < n) {
                            const int rslot = (int) ((p0 + off) % kDf2Ring);
                            const int m = std::min(n - off, kDf2Ring - rslot);
                            float* dst = d_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                            const float* src = xn_ + (size_t) off * (size_t) n_embd_;
                            DFlash2Drafter::tap_copy_rows(src, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, m, st_);
                            off += m;
                        }
                    } else
#endif
                    {
                        const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
                        const size_t spitch = (size_t) n_embd_ * sizeof(float);
                        while (off < n) {
                            const int rslot = (int) ((p0 + off) % kDf2Ring);
                            const int m = std::min(n - off, kDf2Ring - rslot);
                            float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                            const float* src = xn_ + (size_t) off * (size_t) n_embd_;
                            ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
                               "df2 tap d2h");
                            off += m;
                        }
                    }
                    if (p_start < p0 + n) {
                        df2_ring_dirty_ = true;
                        if (df2_ring_start_ < 0 || p_start < df2_ring_start_) df2_ring_start_ = p_start;
                        if (p0 + n > df2_ring_end_) df2_ring_end_ = p0 + n;
                    }
                }
            }
        }
    }
    if (dmtp_ && !rows_of_ && !in_step_ && !in_co_read_ && il < (int) dmtp_next_tap_slot_.size()) {
        const bool allow_dmtp_tap =
            !loop_on() || il < loop_core_start_ || il >= loop_core_end_ || pass_ == loop_n_pass_ - 1;
        const int slot = allow_dmtp_tap ? dmtp_next_tap_slot_[(size_t) il] : -1;
        if (slot >= 0) {
            const int nt = dmtp_->n_taps();
            if (!in_read_ && dmtp_row_off_ + n <= DmtpDrafter::kMaxWindowRows) {
                float* dst = dmtp_->landing() + ((size_t) dmtp_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                DmtpDrafter::tap_copy_rows(xn_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
            } else if (!recording_ && !dmtp_in_replay_) {
                dmtp_record_prompt_tap(xn_, slot, pos_, n);
            }
        }
    }
    if (B.gdn) gdn(B, S, n);
    else attn(B, S, il, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, gr_xq, gr_inj_ffn_, n);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) {
#if defined(STRATA_GPU_METAL)
        if (can_moe_parallel_wave(L, il, n)) {
            const bool use_fused_sh = can_sh_gu_swiglu_q8(L, il, n);
            {
                gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
                router_scores(L, n);
                if (use_fused_sh && launch_sh_gu_swiglu_q8(L, il, n)) {
                    sh_gu_mode_ = 1;
                } else {
                    // High-occupancy path for n <= 3 (n_ff_shexp/32 < 64 TGs): lin_pair uses 1024-TG fast1 (~647 GB/s)
                    // saturating all 64 M5 Ultra cores instead of 16-TG k1_gu_swiglu_q8 (~108 GB/s).
                    lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
                    sh_gu_mode_ = 2;
                }
            }
            if (router_rows_to_host(n)) {
                copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
            }
        } else {
            moe_router(L, n);
        }
#else
        moe_router(L, n);
#endif
    }
}

void Qwen4::layer_tail(Layer&, int il, int n) {
    bool tap_done = false;
    const bool allow_df2_tap = !loop_on() || il < loop_core_start_ || il >= loop_core_end_ || pass_ == loop_n_pass_ - 1;
#if defined(STRATA_GPU_METAL)
    if (std::exchange(moe_left_, false)) {
        // Materialize combined MoE + GR write ONCE at full 64-core occupancy (64*n TGs) so the next layer's
        // hc_attn gr_read runs full-occupancy q4_gr_fused_down_a0 (~198 GB/s) with zero fo_ round-trip and
        // zero 132x redundant combine across experts. Works uniformly across n=1..8 and all 10 B6 boundaries.
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        const bool loop_cd_here =
            loop_on() && il == loop_core_end_ - 1 && pass_ + 1 >= loop_n_pass_ && loop_cd_omega_ != 0.f;
        if (allow_df2_tap && !loop_cd_here && df2_ && !df2_tap_block_input_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0 && !in_read_) {
                const int nt = df2_->n_taps();
                if (!rows_of_ && !in_step_ && df2_row_off_ + n <= DFlash2Drafter::kLandingRows) {
                    tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                    tap_stride = (int64_t) nt * n_embd_;
                    tap_done = true;
                } else if (rows_of_ && in_step_ && ro_verify_ && df2_multi_on_ && d_df2_multi_taps_ &&
                           n <= kDf2MultiTapRows) {
                    tap_dst = d_df2_multi_taps_ + (size_t) slot * (size_t) n_embd_;
                    tap_stride = (int64_t) nt * n_embd_;
                    tap_done = true;
                }
            }
        }
        q4_moe_combine_gr_write(r_, sh_fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
    } else {
        // Inside a whole-pass recording OR Metal prompt prefill (n >= kStageRows), defer the FFN residual write into
        // the next layer's hc_attn gr_read_after_write (eliminating q4_gr_write + 1 full r_ round-trip per layer).
        // A layer-major read reuses fo_ and gr_inj_ffn_ for the next pack before advancing a layer.
        const bool need_output_tap =
            df2_ && !df2_tap_block_input_ && il < (int) df2_tap_slot_.size() && df2_tap_slot_[(size_t) il] >= 0 &&
            ((!rows_of_ && !in_step_) || (rows_of_ && in_step_ && ro_verify_ && df2_multi_on_ && n <= kDf2MultiTapRows));
        const bool can_defer = !layer_major_read_ && !loop_on() &&
                               (whole_rec_ || (n >= kStageRows && !rows_of_ && !in_step_)) &&
                               !whole_chunk_end_ && !opt_.dump && il + 1 < hi_ &&
                               !blocks_[(size_t) (il + 1)].has_ple && !need_output_tap;
        if (can_defer) {
            if (opt_.defer_rank >= 0 && n <= kStageRows && gr_inj_def_ && can_defer_step(il)) {
                copy2(gr_inj_ffn_, gr_inj_def_, n * hc_, nullptr, nullptr, 0, st_);
            }
            gr_deferred_write_ = true;
            gr_deferred_moe_combine_ = false;
            return;
        }
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
    }
#else
#if defined(STRATA_GPU_SYCL)
    // A prompt batch's FFN residual write waits for the next layer's hc_attn gr_read_after_write, as Metal's whole-pass
    // recording does: its norm kernel adds the same fma(block_out, 2 sigmoid(inject / hc), r) before it reads the row,
    // so r_ has the same bits and a whole r_ round trip a layer is saved.  STRATA_SYCL_Q4_DEFER_GR=0: write it here.
    if (!moe_left_ && n >= kStageRows && q4_sycl_defer_gr() && !loop_on() && !opt_.dump && il + 1 < hi_ &&
        !halves_ && !in_co_read_ && (!in_read_ || all_cached() || calls_.size() <= 1) &&
        !blocks_[(size_t) (il + 1)].has_ple &&
        !(df2_ && !df2_tap_block_input_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size() &&
          df2_tap_slot_[(size_t) il] >= 0) &&
        !(in_step_batch_df2_ && df2_ && !df2_tap_block_input_ && il < (int) df2_tap_slot_.size() &&
          df2_tap_slot_[(size_t) il] >= 0)) {
        gr_deferred_write_ = true;
        return;
    }
#else
    // Defer FFN residual write into next layer's hc_attn gr_read_after_write (bitwise identical to q4_gr_write +
    // q4_gr_norm, eliminates 39 q4_gr_write launches and 39 full r_ HBM round-trips per pass on both decode & prefill).
    static const bool cuda_defer_gr = [] {
        const char* v = std::getenv("STRATA_POLY_DEFER_GR");
        return !(v && v[0] == '0');
    }();
    if (cuda_defer_gr && !moe_left_ && !loop_on() && !opt_.dump && il + 1 < hi_ &&
        !blocks_[(size_t) (il + 1)].has_ple &&
        !strata::kernels::cvec().covers(il) &&
        !(opt_.defer_rank >= 0 && n <= kStageRows && gr_inj_def_ && can_defer_step(il)) &&
        !(df2_ && !df2_tap_block_input_ && !rows_of_ && !in_step_ && il < (int) df2_tap_slot_.size() &&
          df2_tap_slot_[(size_t) il] >= 0) &&
        !(in_step_batch_df2_ && df2_ && !df2_tap_block_input_ && il < (int) df2_tap_slot_.size() &&
          df2_tap_slot_[(size_t) il] >= 0)) {
        const bool seq_layers = (whole_rec_ && !whole_chunk_end_) ||
                                (!recording_ && !halves_ && !in_co_read_ &&
                                 (!in_read_ || all_cached() || calls_.size() <= 1) &&
                                 (n >= kStageRows || !opt_.graphs));
        if (seq_layers) {
            gr_deferred_write_ = true;
            return;
        }
    }
#endif
    if (std::exchange(moe_left_, false)) {
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        const bool loop_cd_here =
            loop_on() && il == loop_core_end_ - 1 && pass_ + 1 >= loop_n_pass_ && loop_cd_omega_ != 0.f;
        if (allow_df2_tap && !loop_cd_here && df2_ && !df2_tap_block_input_ && !rows_of_ && !in_step_ &&
            il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0 && !in_read_ && df2_row_off_ + n <= DFlash2Drafter::kLandingRows) {
                const int nt = df2_->n_taps();
                tap_dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                tap_stride = (int64_t) nt * n_embd_;
                tap_done = true;
            }
        }
        q4_moe_combine_gr_write(r_, fo_, sg_, d_, d_wts_, moe_left_scale_, d_ids_, gr_inj_ffn_,
                                tap_dst, tap_stride, n_embd_, n_used_, hc_, n, st_);
    } else {
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, n, st_);
    }
#endif
    if (opt_.defer_rank >= 0 && n <= kStageRows && gr_inj_def_ && can_defer_step(il)) {
        copy2(gr_inj_ffn_, gr_inj_def_, n * hc_, nullptr, nullptr, 0, st_);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Control vector: steer every hc residual stream right after this layer's FFN write has landed in r_.
    // write=false: r_ already holds the layer's output (the fused next-layer read is handled separately).
    if (strata::kernels::cvec().covers(il))
        strata::kernels::cvec_apply(r_, il, n, hc_dim_, nullptr, 0, nullptr, 0, /*write=*/false, cs(st_));
#endif
    dbg("l_last", il, r_, hc_dim_);
    if (in_step_batch_df2_ && df2_ && !df2_tap_block_input_ && d_batch_df2_step_taps_ &&
        il < (int) df2_tap_slot_.size() && n <= kBatchRoMaxRows) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            float* dst = d_batch_df2_step_taps_ + (size_t) slot * (size_t) n_embd_;
            DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
        }
    }
    if (loop_on() && il == loop_core_end_ - 1) {
        auto copy_hc = [&](const float* src, float* dst) {
            const size_t cnt = (size_t) n * (size_t) hc_dim_;
            if (n < kStageRows) copy2(src, dst, (int) cnt, nullptr, nullptr, 0, st_);
            else ck(cudaMemcpyAsync(dst, src, cnt * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "loop exit copy");
        };
        if (pass_ == 0) {
            copy_hc(r_, loop_s_prev_);
            if (loop_needs_s_ref()) copy_hc(r_, loop_s_ref_);
        } else if (pass_ + 1 < loop_n_pass_) {
            copy_hc(r_, loop_s_prev_);
            if (!loop_mixer_core_exit_) {
                for (size_t mi = 0; mi < loop_taps_.size(); ++mi) copy_hc(loop_next_taps_[mi], loop_taps_[mi]);
            }
        } else {
#if !defined(STRATA_GPU_METAL)
            if (loop_cd_omega_ != 0.f) {
                const float* s_ref = loop_cd_ref_first_ ? loop_s_ref_ : loop_s_prev_;
                q4_loop_cd_hidden(r_, s_ref, loop_cd_omega_, n_embd_, hc_, n, loop_cd_per_stream_, rms_eps_, st_);
                dbg("loop_cd", il, r_, hc_dim_);
            }
#endif
        }
    }
#if defined(STRATA_GPU_METAL)
    if (!tap_done && allow_df2_tap && df2_ && !df2_tap_block_input_ && df2_multi_on_ && rows_of_ && in_step_ &&
        ro_verify_ && d_df2_multi_taps_ && n <= kDf2MultiTapRows && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            float* dst = d_df2_multi_taps_ + (size_t) slot * (size_t) n_embd_;
            DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
            tap_done = true;
        }
    }
#endif
    if (!tap_done && allow_df2_tap && df2_ && !df2_tap_block_input_ && !rows_of_ && !in_step_ && !in_co_read_ &&
        il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            const int nt = df2_->n_taps();
            if (!in_read_ && df2_row_off_ + n <= DFlash2Drafter::kLandingRows) {
                float* dst = df2_->landing() + ((size_t) df2_row_off_ * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                DFlash2Drafter::tap_hc_mean(r_, dst, (int64_t) nt * n_embd_, n_embd_, hc_, n, st_);
            } else if (!recording_) {
                const int64_t keep = df2_->config().use_sliding_window
                                         ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                                         : kDf2Ring;
                const bool skip_early_df2 =
                    df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos_ + n) <= (prompt_end_hint_ - keep);
                if (!skip_early_df2) {
                    const int64_t p0 = pos_;
                    int off = 0;
                    if (df2_->config().use_sliding_window && prompt_end_hint_ > 0) {
                        const int64_t need_from = prompt_end_hint_ - keep;
                        if (need_from > p0) off = (int) std::min<int64_t>(n, need_from - p0);
                    }
                    const int64_t p_start = p0 + off;
#if defined(STRATA_GPU_METAL)
                    if (d_df2_ring_) {
                        // Metal UMA zero-blit path: write HC mean directly into unified h_df2_ring_ (<=2 dispatches, 0 blits).
                        while (off < n) {
                            const int rslot = (int) ((p0 + off) % kDf2Ring);
                            const int m = std::min(n - off, kDf2Ring - rslot);
                            float* dst = d_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                            DFlash2Drafter::tap_hc_mean(r_ + (size_t) off * (size_t) hc_dim_, dst,
                                                        (int64_t) nt * n_embd_, n_embd_, hc_, m, st_);
                            off += m;
                        }
                    } else
#endif
                    {
                        // Prompt prefill (read() or large eval()): write HC mean into dead gr_gate_, then D2H into pinned ring.
                        DFlash2Drafter::tap_hc_mean(r_, gr_gate_, n_embd_, n_embd_, hc_, n, st_);
                        const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
                        const size_t spitch = (size_t) n_embd_ * sizeof(float);
                        while (off < n) {
                            const int rslot = (int) ((p0 + off) % kDf2Ring);
                            const int m = std::min(n - off, kDf2Ring - rslot);
                            float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
                            const float* src = gr_gate_ + (size_t) off * (size_t) n_embd_;
                            ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost,
                                                 cs(st_)),
                               "df2 tap d2h");
                            off += m;
                        }
                    }
                    if (p_start < p0 + n) {
                        df2_ring_dirty_ = true;
                        if (df2_ring_start_ < 0 || p_start < df2_ring_start_) df2_ring_start_ = p_start;
                        if (p0 + n > df2_ring_end_) df2_ring_end_ = p0 + n;
                    }
                }
            }
        }
    }
    if (dmtp_ && dmtp_l39_slot_ >= 0 && il == n_layer_ - 1 && !rows_of_ && !in_step_ && !in_co_read_ && !recording_ &&
        !dmtp_in_replay_ && (in_read_ || dmtp_row_off_ + n > DmtpDrafter::kMaxWindowRows)) {
        gr_read(out_hc_, r_, ao_, nullptr, nullptr, n);
        dmtp_record_prompt_tap(ao_, dmtp_l39_slot_, pos_, n);
    }
}

void Qwen4::apply_deferred(int prev_il, int prev_pass, int cur_il, const float* def, int n) {
    (void) prev_pass, (void) cur_il;
    if (prev_il < 0 || !def || n <= 0) return;
    if (gr_inj_def_ && d_def_ && n <= kStageRows) {
        const size_t bytes = (size_t) n * (size_t) n_embd_ * sizeof(float);
        ck(cudaMemcpyAsync(d_def_, def, bytes, cudaMemcpyHostToDevice, cs(st_)), "q4 apply_deferred");
        q4_gr_write(r_, d_def_, gr_inj_def_, n_embd_, hc_, n, st_);
        return;
    }
    Engine::apply_deferred(prev_il, prev_pass, cur_il, def, n);
}

#if !defined(STRATA_GPU_METAL)
void Qwen4::bell_apply_deferred(int prev_il, int prev_pass, int cur_il, int n) {
    (void) prev_pass, (void) cur_il;
#if !defined(STRATA_GPU_SYCL)
    if (gr_inj_def_ || prev_il < 0) {
        bell_add_q4_defer(h_bell_, d_bell_seq_, h_cpu_, fo_, h_cpu_def_[0], h_cpu_def_[1],
                          prev_il >= 0 ? r_ : nullptr, prev_il >= 0 ? gr_inj_def_ : nullptr,
                          n_embd_, hc_, n, st_);
        return;
    }
#endif
    Engine::bell_apply_deferred(prev_il, prev_pass, cur_il, n);
}
#else
void Qwen4::metal_bell_apply_deferred(int bell_slot, int bell_prev_slot, int prev_il, int n) {
    if (bell_prev_slot >= 0 && prev_il >= 0 && gr_inj_def_) {
        metal_bell_add_q4_defer(d_metal_bell_ + bell_slot, d_bell_cpu_, fo_,
                                d_metal_bell_ + bell_prev_slot, d_bell_cpu_def_[bell_prev_slot & 1],
                                r_, gr_inj_def_, n_embd_, hc_, n, st_);
        return;
    }
    Engine::metal_bell_apply_deferred(bell_slot, bell_prev_slot, prev_il, n);
}
#endif

#if defined(STRATA_GPU_METAL)
void Qwen4::ensure_df2_slot_for_pos(int seq, int64_t pos0) {
    if (!df2_ || !df2_multi_on_ || seq < 0 || seq >= (int) df2_slots_.size()) return;
    auto& st = df2_slots_[(size_t) seq];
    if (st.synced_pos == pos0) return;
    df2_->reset_slot(seq);
    st = Df2SlotState{};
    st.synced_pos = pos0;
    if (df2_landing_owner_ == seq) df2_landing_owner_ = -1;
}

void Qwen4::flush_df2_landing(int only_seq) {
    if (!df2_ || !df2_multi_on_ || df2_landing_owner_ < 0) return;
    const int s = df2_landing_owner_;
    if (only_seq >= 0 && only_seq != s) return;
    df2_landing_owner_ = -1;
    if (s >= (int) df2_slots_.size()) return;
    auto& st = df2_slots_[(size_t) s];
    if (st.pending_n <= 0 || st.pending_from_multi) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    if (!df2_->context_slot(s, df2_->landing(), st.pending_n, st.pending_pos0, err))
        throw std::runtime_error("DFlash2 slot landing flush failed: " + err);
    st.pending_n = 0;
}

void Qwen4::flush_df2_multi_taps(int only_seq) {
    if (!df2_ || !df2_multi_on_ || !d_df2_multi_taps_) return;
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    bool waited = false;
    for (int s = 0; s < (int) df2_slots_.size(); ++s) {
        if (only_seq >= 0 && only_seq != s) continue;
        auto& st = df2_slots_[(size_t) s];
        if (st.pending_n <= 0 || !st.pending_from_multi) continue;
        if (!waited && ev_df2_multi_tap_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_multi_tap_, 0), "df2 wait multi tap");
            waited = true;
        }
        std::string err;
        const float* src = d_df2_multi_taps_ + (size_t) st.pending_row0 * tap_floats;
        if (!df2_->context_slot(s, src, st.pending_n, st.pending_pos0, err))
            throw std::runtime_error("DFlash2 slot multi-tap flush failed: " + err);
        st.pending_n = 0;
        st.pending_from_multi = false;
    }
}

bool Qwen4::batch_df2_active() const {
    return df2_ != nullptr && df2_multi_on_ && !dmtp_ && !split_ && !next_ && !basinkv_on() &&
           ro_verify_seqs_active(2);
}

void Qwen4::on_before_step_multi() {
    if (!df2_ || !df2_multi_on_) return;
    flush_df2_multi_taps();
}

void Qwen4::on_keep_step_multi(const int* seqs, const int64_t* pos0, const int* first,
                               const int* kept, const int* rows, int n_seqs) {
    (void) rows;
    if (!df2_ || !df2_multi_on_ || n_seqs <= 0) return;
    if (ev_df2_multi_tap_) ck(cudaEventRecord((cudaEvent_t) ev_df2_multi_tap_, cs(st_)), "ev_df2_multi_tap");
    for (int i = 0; i < n_seqs; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= (int) df2_slots_.size()) continue;
        if (df2_landing_owner_ == s) df2_landing_owner_ = -1;
        auto& st = df2_slots_[(size_t) s];
        if (st.synced_pos != pos0[i]) {
            df2_->reset_slot(s);
            st = Df2SlotState{};
        }
        st.pending_from_multi = true;
        st.pending_row0 = first[i];
        st.pending_n = kept[i];
        st.pending_pos0 = pos0[i];
        st.synced_pos = pos0[i] + kept[i];
        st.warm_tokens += kept[i];
    }
}

void Qwen4::draft_batch_slots(const int* seqs, const int32_t* anchors, int n, int max_drafts,
                              int32_t* out_toks, float* out_probs) {
    if (!batch_df2_active() || !seqs || !anchors || !out_toks || n < 1 || max_drafts < 1) return;
    const int n_use = std::min(n, DFlash2Drafter::kMaxBatchSlots);
    const int nd = std::max(1, std::min(max_drafts, df2_->block_size() - 1));
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;

    bool wait_multi = false, wait_land = false;
    DFlash2Drafter::SlotDraftItem items[DFlash2Drafter::kMaxBatchSlots]{};
    for (int i = 0; i < n_use; ++i) {
        const int s = seqs[i];
        const int64_t cur_pos = (s == bound_) ? pos_ : seqs_[(size_t) s].pos;
        if (s < 0 || s >= (int) df2_slots_.size())
            throw std::logic_error("draft_batch_slots: seq out of range");
        auto& st = df2_slots_[(size_t) s];
        if (st.synced_pos != cur_pos) {
            df2_->reset_slot(s);
            st = Df2SlotState{};
            st.synced_pos = cur_pos;
            if (df2_landing_owner_ == s) df2_landing_owner_ = -1;
        }
        items[i].slot = s;
        items[i].anchor = anchors[i];
        items[i].drafts = out_toks + (size_t) i * (size_t) max_drafts;
        items[i].probs = out_probs ? (out_probs + (size_t) i * (size_t) max_drafts) : nullptr;
        if (st.pending_n > 0 && st.pending_pos0 + st.pending_n == cur_pos) {
            const float* base = st.pending_from_multi ? d_df2_multi_taps_ : df2_->landing();
            items[i].taps = base + (size_t) st.pending_row0 * tap_floats;
            items[i].n_new = st.pending_n;
            items[i].pos0 = st.pending_pos0;
            if (st.pending_from_multi) wait_multi = true;
            else wait_land = true;
            st.pending_n = 0;
            st.pending_from_multi = false;
            if (df2_landing_owner_ == s) df2_landing_owner_ = -1;
        } else {
            st.pending_n = 0;
            st.pending_from_multi = false;
            items[i].taps = nullptr;
            items[i].n_new = 0;
            items[i].pos0 = cur_pos;
        }
    }
    if (wait_multi && ev_df2_multi_tap_)
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_multi_tap_, 0), "df2 wait multi tap");
    if (wait_land && ev_df2_tap_)
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    if (!df2_->draft_slots(items, n_use, nd, err))
        throw std::runtime_error("DFlash2 draft_batch_slots failed: " + err);
}
#endif

void Qwen4::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_) {
        ensure_df2_slot_for_pos(bound_, pos0);
        return;
    }
#endif
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        if (df2_slot_synced_pos_[(size_t) bound_] == pos0) return;
        df2_->reset_slot(bound_);
        df2_slot_synced_pos_[(size_t) bound_] = pos0;
        df2_slot_warm_tokens_[(size_t) bound_] = 0;
        if (df2_owner_seq_ == bound_) {
            df2_pending_n_ = 0;
            df2_early_n_ = 0;
            df2_fused_n_ = 0;
            df2_synced_pos_ = pos0;
            df2_warm_tokens_ = 0;
        }
        return;
    }
    if (df2_owner_seq_ == bound_ && df2_synced_pos_ == pos0) return;
    if (df2_early_n_ > 0) {
        std::string err;
        (void) df2_->early_commit_sync(err);
        df2_early_n_ = 0;
    }
    df2_pending_n_ = 0;
    df2_fused_n_ = 0;
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
}

bool Qwen4::df2_needs_seed() const {
    if (!df2_) return false;
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_) {
        if (bound_ < 0 || bound_ >= (int) df2_slots_.size()) return true;
        const auto& st = df2_slots_[(size_t) bound_];
        return st.synced_pos != pos_ || st.warm_tokens <= 0;
    }
#endif
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        return df2_slot_synced_pos_[(size_t) bound_] != pos_ || df2_slot_warm_tokens_[(size_t) bound_] <= 0;
    }
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

bool Qwen4::can_fuse_draft() const {
#if defined(STRATA_GPU_METAL)
    if (!metal_df2_fuse_next_enabled() || !df2_ || !df2_->has_device_embed() || win_tree_verify_) return false;
    if (bell_ || in_read_ || df2_ring_dirty_ || df2_row_off_ != 0 || df2_in_replay_) return false;
    if (df2_multi_on_) return false;   // multi-slot uses per-slot rings via draft_slots()
    if (hybrid_df2_enabled() && (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_)) return false;
    return true;
#else
    return mega_graph_ && full_graph_enabled() && df2_ != nullptr && df2_early_commit_ && df2_->uses_device_embed() &&
           ev_mega_verify_ != nullptr && (full_snaps_ || d_gdn_ro_ != nullptr) && !win_tree_verify_ &&
           all_cached() && !in_read_ && !split_ && opt_.batch == 0 && !basinkv_on() && !loop_on() &&
           dflash2_draw_context().temperature <= 0.0f;
#endif
}

bool Qwen4::fuse_draft_after_window(const int32_t* w, int t) {
#if defined(STRATA_GPU_METAL)
    if (!can_fuse_draft() || pass_ || !d_picks_ || !d_tok_ids_ || t < 1 || t > DFlash2Drafter::kMaxRows) return false;
    for (int i = 0; i < t; ++i) {
        if (image_at(pos_ + i) || w[i] < 0 || w[i] >= n_vocab_) return false;
    }
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - t);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return false;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);
    if (!d_tok_embd_ && h_tok_ids_) {
        std::memcpy(h_tok_ids_, w, (size_t) t * sizeof(int32_t));
        copy2(h_tok_ids_, d_tok_ids_, t, nullptr, nullptr, 0, st_);
    }
    std::string err;
    if (!df2_->draft_fused_after_window(df2_->landing(), t, d_picks_, d_tok_ids_, pos_, st_, err)) {
        std::fprintf(stderr, "strata-poly: fused DFlash2 draft skipped (%s)\n", err.c_str());
        return false;
    }
    df2_pending_n_ = 0;
    df2_early_n_ = 0;
    df2_fused_pos0_ = pos_;
    df2_fused_n_ = t;  // refined to exact right+1 in on_fused_draft_synced()
    return true;
#else
    if (!can_fuse_draft() || !w || !d_picks_ || t < 1 || t > DFlash2Drafter::kMaxRows) return false;
    if (df2_early_n_ != t || df2_early_pos0_ != pos_) return false;
    const int nd = std::min(opt_.window - 1, df2_->block_size() - 1);
    if (nd < 1) return false;
    if (!df2_->config().use_sliding_window && pos_ + t + df2_->block_size() > DFlash2Drafter::kRing) return false;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    Q4MegaTokens cand{};
    for (int i = 0; i < t; ++i) cand.tok[i] = w[i];
    q4_mega_accept_df2(d_picks_, cand, t, pos_, df2_->epoch_value(), df2_->mask_token(), df2_->block_size(),
                       df2_->device_meta(), st_);
    ck(cudaEventRecord((cudaEvent_t) ev_mega_verify_, cs(st_)), "ev_mega_verify");

    std::string err;
    if (!df2_->draft_launch_mega(ev_mega_verify_, err)) return false;
    df2_mega_inflight_ = true;
    return true;
#endif
}

void Qwen4::on_fused_draft_synced() {
#if defined(STRATA_GPU_METAL)
    if (!df2_ || !fused_draft_ready_) return;
    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    int right = 0;
    int32_t anchor = 0;
    df2_->read_fused_draft(toks, probs, &right, &anchor);
    const int nd = df2_->max_drafts();
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
    df2_fused_n_ = right + 1;
#endif
}

void Qwen4::flush_df2_pending() {
#if defined(STRATA_GPU_METAL)
    if (df2_ && df2_multi_on_) {
        flush_df2_landing(bound_);
        flush_df2_multi_taps(bound_);
        return;
    }
#endif
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
    std::string err;
    const int target_slot = (batch_df2_on_ && df2_owner_seq_ >= 0 && df2_owner_seq_ < df2_->num_slot_rings())
                                ? df2_owner_seq_
                                : 0;
    if (batch_df2_on_ && df2_owner_seq_ >= 0 && df2_owner_seq_ < df2_->num_slot_rings()) {
        df2_->set_active_slot(df2_owner_seq_);
    }
    const bool ok = batch_df2_on_ ? df2_->context_slot(target_slot, df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)
                                  : df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err);
    if (!ok) throw std::runtime_error("DFlash2 context flush failed: " + err);
    df2_pending_n_ = 0;
}

void Qwen4::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
#if defined(STRATA_GPU_METAL)
    if (d_df2_ring_) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "df2 ring tap event");
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 ring wait tap");
        while (cur < end) {
            const int rslot = (int) (cur % kDf2Ring);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (kDf2Ring - rslot));
            const bool ok = df2_multi_on_
                                ? df2_->context_slot(bound_, d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err)
                                : df2_->context(d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err);
            if (!ok) throw std::runtime_error("DFlash2 prefill context failed: " + err);
            cur += m;
        }
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        return;
    }
#endif
    ck(cudaStreamSynchronize(cs(st_)), "df2 ring sync");
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "df2 stage h2d");
#if defined(STRATA_GPU_METAL)
        const bool ok = df2_multi_on_ ? df2_->context_slot(bound_, d_df2_stage_, m, cur, err)
                                      : df2_->context(d_df2_stage_, m, cur, err);
        if (!ok) throw std::runtime_error("DFlash2 prefill context failed: " + err);
#else
        const bool ctx_ok = (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings())
                                ? df2_->context_slot(bound_, d_df2_stage_, m, cur, err)
                                : df2_->context(d_df2_stage_, m, cur, err);
        if (!ctx_ok)
            throw std::runtime_error("DFlash2 prefill context failed: " + err);
#endif
        cur += m;
    }
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
}

void Qwen4::dmtp_record_prompt_tap(const float* src_f32_dev, int slot, int64_t p0, int n) {
    if (!dmtp_ || n <= 0 || slot < 0 || dmtp_ring_cap_ <= 0) return;
    const int64_t keep = std::min<int64_t>(dmtp_ring_cap_, dmtp_->full_ring_cap());
    if (prompt_end_hint_ > 0 && (p0 + n) <= (prompt_end_hint_ - keep)) return;
    const int nt = dmtp_->n_taps();
    const size_t need = (size_t) dmtp_ring_cap_ * (size_t) nt * (size_t) n_embd_;
    if (h_dmtp_ring_.size() != need) h_dmtp_ring_.resize(need, 0u);
    const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(uint16_t);
    const size_t spitch = (size_t) n_embd_ * sizeof(uint16_t);
    int off = 0;
    while (off < n) {
        const int rslot = (int) ((p0 + off) % dmtp_ring_cap_);
        const int m = std::min({n - off, kDmtpStageRows, (int) (dmtp_ring_cap_ - rslot)});
        DmtpDrafter::f32_to_bf16(src_f32_dev + (size_t) off * (size_t) n_embd_, d_dmtp_bf16_stage_,
                                 (size_t) m * (size_t) n_embd_, st_);
        uint16_t* dst = h_dmtp_ring_.data() + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
        ck(cudaMemcpy2DAsync(dst, dpitch, d_dmtp_bf16_stage_, spitch, spitch, (size_t) m,
                             cudaMemcpyDeviceToHost, cs(st_)),
           "dmtp tap d2h");
        off += m;
    }
    dmtp_ring_dirty_ = true;
    if (dmtp_ring_start_ < 0 || p0 < dmtp_ring_start_) dmtp_ring_start_ = p0;
    if (p0 + n > dmtp_ring_end_) dmtp_ring_end_ = p0 + n;
}

void Qwen4::flush_dmtp_pending() {
    if (!dmtp_ || dmtp_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(dmtp_->stream()), (cudaEvent_t) ev_dmtp_tap_, 0), "dmtp wait tap");
    std::string err;
    if (!dmtp_->context(dmtp_->landing(), dmtp_pending_n_, dmtp_pending_pos0_, err))
        throw std::runtime_error("DMTP context flush failed: " + err);
    dmtp_pending_n_ = 0;
}

void Qwen4::upload_dmtp_ring(int64_t pos0, int64_t n) {
    if (!dmtp_ || n <= 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "dmtp ring sync");
    if (h_dmtp_ring_.empty()) {
        dmtp_ring_dirty_ = false;
        return;
    }
    const size_t tap_elems = (size_t) dmtp_->n_taps() * (size_t) n_embd_;
    const int64_t keep = std::min<int64_t>(dmtp_ring_cap_, dmtp_->full_ring_cap());
    const int64_t end = pos0 + n;
    const int64_t slide_start = std::max(pos0, end - (int64_t) dmtp_->config().sliding_window);
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    while (cur < end) {
        const int rslot = (int) (cur % dmtp_ring_cap_);
        const bool l4_only = (cur < slide_start);
        const int64_t seg_end = l4_only ? slide_start : end;
        const int m = (int) std::min<int64_t>({(int64_t) kDmtpUploadRows, seg_end - cur, dmtp_ring_cap_ - rslot});
        ck(cudaMemcpy(d_dmtp_bf16_upload_, h_dmtp_ring_.data() + (size_t) rslot * tap_elems,
                      (size_t) m * tap_elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
           "dmtp stage h2d");
        if (!dmtp_->context_bf16(d_dmtp_bf16_upload_, m, cur, err, l4_only))
            throw std::runtime_error("DMTP prefill context failed: " + err);
        cur += m;
    }
    dmtp_ring_dirty_ = false;
    dmtp_ring_start_ = -1;
    dmtp_ring_end_ = 0;
}

void Qwen4::on_trunk_done(int64_t pos0, int n) {
    if (dmtp_ && !in_read_ && !dmtp_in_replay_ && !dmtp_ring_dirty_ && n >= 1 && n <= DmtpDrafter::kMaxWindowRows) {
        dmtp_in_window_out_ = true;
        dmtp_win_pos0_ = pos0;
        dmtp_win_n_ = n;
    }
    if (!df2_ || !df2_early_commit_ || win_tree_verify_ || in_read_ || df2_in_replay_ || df2_ring_dirty_ || n < 1 ||
        n > DFlash2Drafter::kLandingRows) {
        df2_l36_ev_ready_ = false;
        return;
    }
    if (hybrid_df2_enabled() && (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos0)) {
        df2_l36_ev_ready_ = false;
        return;
    }
    if (batch_df2_on_ && bound_ != df2_->active_slot()) {
        df2_l36_ev_ready_ = false;
        return;
    }
    if (!std::exchange(df2_l36_ev_ready_, false))
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
    std::string err;
    if (df2_->commit_after(ev_df2_tap_, df2_->landing(), n, pos0, err)) {
        df2_early_pos0_ = pos0;
        df2_early_n_ = n;
    } else {
        df2_early_n_ = 0;

    }
}

void Qwen4::on_eval_done(int64_t pos0, int n) {
    df2_l36_ev_ready_ = false;
    if (dmtp_ && n > 0) {
        dmtp_in_window_out_ = false;
        if (!in_read_ && !dmtp_ring_dirty_ && dmtp_early_n_ > 0 && dmtp_early_pos0_ == pos0 && n <= dmtp_early_n_) {
            dmtp_early_n_ = 0;
            dmtp_pending_n_ = 0;
        } else {
            dmtp_early_n_ = 0;
            const bool defer_dmtp = in_read_ && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
            if (defer_dmtp) {
                if (dmtp_pending_n_ > 0) flush_dmtp_pending();
            } else {
                const bool ring_covers_eval = dmtp_ring_dirty_ && dmtp_ring_end_ >= pos0 + n;
                if (dmtp_ring_dirty_ && !ring_covers_eval) {
                    if (dmtp_pending_n_ > 0) flush_dmtp_pending();
                    if (dmtp_ring_start_ >= 0 && dmtp_ring_end_ > dmtp_ring_start_)
                        upload_dmtp_ring(dmtp_ring_start_, dmtp_ring_end_ - dmtp_ring_start_);
                    else
                        dmtp_ring_dirty_ = false;
                }
                if (dmtp_ring_dirty_) {
                    if (dmtp_pending_n_ > 0) flush_dmtp_pending();
                    const int64_t p0 = dmtp_ring_start_ >= 0 ? dmtp_ring_start_ : pos0;
                    const int64_t pe = dmtp_ring_end_ > p0 ? dmtp_ring_end_ : (pos0 + n);
                    upload_dmtp_ring(p0, pe - p0);
                } else if (!in_read_ && n <= DmtpDrafter::kMaxWindowRows) {
                    if (dmtp_l39_slot_ >= 0) {
                        const int nt = dmtp_->n_taps();
                        gr_read(out_hc_, hn_ + (size_t) hc_dim_, ao_, nullptr, nullptr, n);
                        float* dst = dmtp_->landing() + (size_t) dmtp_l39_slot_ * (size_t) n_embd_;
                        DmtpDrafter::tap_copy_rows(ao_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
                    }
                    ck(cudaEventRecord((cudaEvent_t) ev_dmtp_tap_, cs(st_)), "ev_dmtp_tap");
                    dmtp_pending_pos0_ = pos0;
                    dmtp_pending_n_ = n;
                }
            }
        }
    }
    if (BasinKvPool* bkv = basinkv_cur(); bkv && draft_ && (int) slots_.size() > n_layer_ && n > 0) {
        const int bl = slots_[(size_t) n_layer_].basin_layer;
        if (bl >= 0 && bkv->seq_len(bl) > (int32_t) (pos0 + n))
            bkv->truncate_layer(bl, (int32_t) (pos0 + n), st_);
    }
    if (!df2_ || n <= 0) return;
    df2_fused_n_ = 0;
    if (!in_read_ && !df2_ring_dirty_ && df2_early_n_ > 0 && df2_early_pos0_ == pos0 && n <= df2_early_n_) {
        df2_early_n_ = 0;
        df2_pending_n_ = 0;
        df2_synced_pos_ = pos0 + n;
        df2_warm_tokens_ += n;
        if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
            df2_slot_synced_pos_[(size_t) bound_] = pos0 + n;
            df2_slot_warm_tokens_[(size_t) bound_] += n;
        }
        return;
    }
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    const bool defer_df2 =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (defer_df2) {
        if (df2_pending_n_ > 0) flush_df2_pending();
    } else {
        const bool df2_ring_covers_eval = df2_ring_dirty_ && df2_ring_end_ >= pos0 + n;
        if (df2_ring_dirty_ && !df2_ring_covers_eval) {
            if (df2_pending_n_ > 0) flush_df2_pending();
            if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_)
                upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
            else
                df2_ring_dirty_ = false;
        }
        if (df2_ring_dirty_) {
            if (df2_pending_n_ > 0) flush_df2_pending();
            const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
            const int64_t pe = df2_ring_end_ > p0 ? std::min(df2_ring_end_, pos0 + n) : (pos0 + n);
            upload_df2_ring(p0, pe - p0);
        } else if (!in_read_ && n <= DFlash2Drafter::kLandingRows) {
            ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
#if defined(STRATA_GPU_METAL)
            if (df2_multi_on_ && bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                if (df2_landing_owner_ >= 0 && df2_landing_owner_ != bound_) flush_df2_landing(df2_landing_owner_);
                flush_df2_multi_taps(bound_);
                auto& st = df2_slots_[(size_t) bound_];
                st.pending_from_multi = false;
                st.pending_row0 = 0;
                st.pending_pos0 = pos0;
                st.pending_n = n;
                df2_landing_owner_ = bound_;
            } else
#endif
            {
                df2_pending_pos0_ = pos0;
                df2_pending_n_ = n;
                if (batch_df2_on_) {
                    df2_owner_seq_ = bound_;
                    flush_df2_pending();
                }
            }
        }
    }
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_ && bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
        df2_slots_[(size_t) bound_].synced_pos = pos0 + n;
        df2_slots_[(size_t) bound_].warm_tokens += n;
        return;
    }
#endif
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        df2_slot_synced_pos_[(size_t) bound_] = pos0 + n;
        df2_slot_warm_tokens_[(size_t) bound_] += n;
    }
}

void Qwen4::on_read_done(int64_t pos0, int n) {
    if (dmtp_ && n > 0) {
        dmtp_early_n_ = 0;
        dmtp_in_window_out_ = false;
        if (dmtp_pending_n_ > 0) flush_dmtp_pending();
        const bool defer_dmtp = prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
        if (!defer_dmtp && dmtp_ring_dirty_) {
            const int64_t p0 = dmtp_ring_start_ >= 0 ? dmtp_ring_start_ : pos0;
            const int64_t pe = dmtp_ring_end_ > p0 ? dmtp_ring_end_ : (pos0 + n);
            upload_dmtp_ring(p0, pe - p0);
        }
    }
    if (!df2_ || n <= 0) return;
    df2_early_n_ = 0;
    df2_fused_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    flush_df2_pending();
    const bool defer_df2 = df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (!defer_df2 && df2_ring_dirty_) {
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? df2_ring_end_ : (pos0 + n);
        upload_df2_ring(p0, pe - p0);
    }
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_ && bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
        df2_slots_[(size_t) bound_].synced_pos = pos0 + n;
        df2_slots_[(size_t) bound_].warm_tokens += n;
        return;
    }
#endif
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        df2_slot_synced_pos_[(size_t) bound_] = pos0 + n;
        df2_slot_warm_tokens_[(size_t) bound_] += n;
    }
}

void Qwen4::on_end_read() {
    prompt_end_hint_ = -1;
    if (dmtp_ && dmtp_ring_dirty_) {
        if (dmtp_pending_n_ > 0) flush_dmtp_pending();
        if (dmtp_ring_start_ >= 0 && dmtp_ring_end_ > dmtp_ring_start_)
            upload_dmtp_ring(dmtp_ring_start_, dmtp_ring_end_ - dmtp_ring_start_);
        else {
            dmtp_ring_dirty_ = false;
            dmtp_ring_start_ = -1;
            dmtp_ring_end_ = 0;
        }
    }
    if (df2_ && df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_)
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    }
}

void Qwen4::on_keep_replay(bool active) {
    in_keep_replay_ = active;
    if (dmtp_) {
        const size_t bytes =
            (size_t) DmtpDrafter::kMaxWindowRows * (size_t) dmtp_->n_taps() * (size_t) n_embd_ * sizeof(float);
        if (active) {
            dmtp_in_replay_ = true;
            dmtp_->wait_early_commit(st_);
            ck(cudaMemcpyAsync(d_dmtp_backup_, dmtp_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)),
               "dmtp backup");
        } else {
            ck(cudaMemcpyAsync(dmtp_->landing(), d_dmtp_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
               "dmtp restore");
            dmtp_in_replay_ = false;
        }
    }
    if (!df2_) return;
    const size_t bytes =
        (size_t) DFlash2Drafter::kMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    if (active) {
        df2_in_replay_ = true;
        df2_->wait_early_commit(st_);
        ck(cudaMemcpyAsync(d_df2_backup_, df2_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 backup");
    } else {
        ck(cudaMemcpyAsync(df2_->landing(), d_df2_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "df2 restore");
        df2_in_replay_ = false;
    }
}

void Qwen4::on_keep(int64_t pos0, int n) {
    if (dmtp_ && n > 0) {
        dmtp_in_window_out_ = false;
        if (win_ > 1 && dmtp_last_offered_ > 0 && win_tok_[0] == dmtp_last_anchor_ &&
            win_tok_[1] == dmtp_last_toks_[0]) {
            const int verified = std::min(win_ - 1, dmtp_last_offered_);
            const int accepted = std::min(n - 1, verified);
            dmtp_conf_adapt_.observe(dmtp_last_probs_, verified, accepted);
        }
        dmtp_last_offered_ = 0;
        if (dmtp_early_n_ > 0 && dmtp_early_pos0_ == pos0 && n <= dmtp_early_n_) {
            dmtp_early_n_ = 0;
            dmtp_pending_n_ = 0;
        } else {
            dmtp_early_n_ = 0;
            ck(cudaEventRecord((cudaEvent_t) ev_dmtp_tap_, cs(st_)), "ev_dmtp_tap");
            dmtp_pending_pos0_ = pos0;
            dmtp_pending_n_ = n;
        }
    }
    if (!df2_ || n <= 0) return;
    if (df2_fused_n_ > 0) {
        const bool exact = (df2_fused_pos0_ == pos0 && n == df2_fused_n_);
        df2_fused_n_ = 0;
        if (exact) {
            df2_pending_n_ = 0;
            df2_early_n_ = 0;
            df2_synced_pos_ = pos0 + n;
            df2_warm_tokens_ += n;
            return;
        }
        clear_fused_draft();
        df2_->reset();
        df2_pending_n_ = 0;
        df2_early_n_ = 0;
        df2_synced_pos_ = -1;
        df2_warm_tokens_ = 0;
        return;
    }
    if (df2_early_n_ > 0 && df2_early_pos0_ == pos0 && n <= df2_early_n_) {
        df2_early_n_ = 0;
        df2_pending_n_ = 0;
        df2_synced_pos_ = pos0 + n;
        df2_warm_tokens_ += n;
        if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
            df2_slot_synced_pos_[(size_t) bound_] = pos0 + n;
            df2_slot_warm_tokens_[(size_t) bound_] += n;
        }
        return;
    }
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "ev_df2_tap");
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_ && bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
        if (df2_landing_owner_ >= 0 && df2_landing_owner_ != bound_) flush_df2_landing(df2_landing_owner_);
        flush_df2_multi_taps(bound_);
        auto& st = df2_slots_[(size_t) bound_];
        st.pending_from_multi = false;
        st.pending_row0 = 0;
        st.pending_pos0 = pos0;
        st.pending_n = n;
        st.synced_pos = pos0 + n;
        st.warm_tokens += n;
        df2_landing_owner_ = bound_;
        return;
    }
#endif
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
    if (batch_df2_on_ && bound_ >= 0 && (size_t) bound_ < df2_slot_synced_pos_.size()) {
        df2_owner_seq_ = bound_;
        flush_df2_pending();
        df2_slot_synced_pos_[(size_t) bound_] = pos0 + n;
        df2_slot_warm_tokens_[(size_t) bound_] += n;
    }
}

void Qwen4::hk_planes(const CacheSlot& S, Q4HkLayer& L) const {
    L.ent = S.hk_ent;
    auto plane = [&](int i, const void* dev, const void* host, size_t row_bytes) {
        L.plane[i].dev = (uint8_t*) const_cast<void*>(dev);
        L.plane[i].host = (const uint8_t*) host;
        L.plane[i].row_bytes = (int) row_bytes;
    };
    const size_t kv_stride = (size_t) n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ4_0) {   // the ring is Q8_0 (as dequant_q4_to_q8 makes it), the pinned rows Q4_0
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t q4row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        plane(0, S.k_codes, S.h_k_q4, kv_stride);
        plane(1, S.v_codes, S.h_v_q4, kv_stride);
        plane(2, S.k_scales, S.h_k_q4, srow);
        plane(3, S.v_scales, S.h_v_q4, srow);
        for (int i = 0; i < 4; ++i) { L.plane[i].conv = i < 2 ? 1 : 2; L.plane[i].host_row_bytes = (int) q4row; }
        L.n_planes = 4;
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        plane(0, S.k_codes, S.h_k_codes, kv_stride);
        plane(1, S.v_codes, S.h_v_codes, kv_stride);
        plane(2, S.k_scales, S.h_k_scales, srow);
        plane(3, S.v_scales, S.h_v_scales, srow);
        L.n_planes = 4;
    } else if (nvfp4_kv()) {
        plane(0, S.k_nvfp4, S.h_k_nvfp4, nvfp4_row_bytes());
        plane(1, S.v_nvfp4, S.h_v_nvfp4, nvfp4_row_bytes());
        L.n_planes = 2;
    } else {   // FP16
        plane(0, S.keys, S.h_keys, kv_stride * sizeof(uint16_t));
        plane(1, S.vals, S.h_vals, kv_stride * sizeof(uint16_t));
        L.n_planes = 2;
    }
}

void Qwen4::hk_attend(CacheSlot& CS, const float* q, float* out, int m, int64_t pos, int n, const long long* at) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) CS, (void) q, (void) out, (void) m, (void) pos, (void) n, (void) at;   // (CUDA and HIP only: hostkv_on() is false here)
    return;
#else
    // The selected cells become rows of the VRAM arrays: the ring's, or a block cache slot's (a miss is copied from the pinned
    // rows first), and the attend kernels run on them as they do on a full cache: the same bits.
    const int ring = kv_ring();
    Q4HkLayer L;
    hk_planes(CS, L);
    q4_hk_translate(qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, m, hk_ids_, std::max<int64_t>(0, pos + n - ring + kHkSlack), at, n,
                    kHkSlack, ring, hk_cache(), opt_.kv_block_bypass, L, hk_scratch_, st_);
    if (nvfp4_kv())
        q4_qsa_attend_nvfp4(q, CS.k_nvfp4, CS.v_nvfp4, hk_ids_, qsa_sel_cap_, qsa_sel_count_, out, score_, score_floats_, head_dim_,
                            n_head_, n_kv_, m, attn_scale_, 0, st_);
    else if (opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0)
        q4_qsa_attend(q, nullptr, nullptr, Kvq8{CS.k_codes, CS.k_scales}, Kvq8{CS.v_codes, CS.v_scales}, hk_ids_, qsa_sel_cap_,
                      qsa_sel_count_, out, score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
    else
        q4_qsa_attend(q, CS.keys, CS.vals, Kvq8{}, Kvq8{}, hk_ids_, qsa_sel_cap_, qsa_sel_count_, out, score_, score_floats_,
                      head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_);
#endif
}

void Qwen4::store_hk(CacheSlot& S, int n) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) S, (void) n;
    return;
#else
    const int ring = kv_ring();
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
        q4_kv_store_nvfp4_at(k_, v_, S.k_nvfp4, S.v_nvfp4, n_kv_, head_dim_, at_, n, ring, st_);
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        // Q4_0 rows into the stage, then by one kernel: the pinned Q4_0 mirror at the cells and the ring's Q8_0 rows
        store_q4(k_, q4_stage_k_, kv_stride, 0, n, st_);
        store_q4(v_, q4_stage_v_, kv_stride, 0, n, st_);
        q4_hk_q4_store(q4_stage_k_, q4_stage_v_, at_, 0, n, ring, kv_stride, S.k_codes, S.k_scales, S.v_codes, S.v_scales,
                       (uint8_t*) S.h_k_q4, (uint8_t*) S.h_v_q4, st_);
        return;
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        store_q8_at(k_, S.k_codes, S.k_scales, kv_stride, at_, n, ring, st_, 0);
        store_q8_at(v_, S.v_codes, S.v_scales, kv_stride, at_, n, ring, st_, 0);
    } else {
        store_f16_at(k_, S.keys, kv_stride, at_, n, ring, st_);
        store_f16_at(v_, S.vals, kv_stride, at_, n, ring, st_);
    }
    Q4HkLayer L;
    hk_planes(S, L);
    q4_hk_mirror(L, at_, 0, n, ring, st_);
#endif
}

// The cache's entries and the counters start empty (a recorded graph cannot do it: it would repeat).
void Qwen4::hk_init_state() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (hk_scratch_.counters != nullptr) q4_hk_reset_counters(hk_scratch_, st_);
    for (const CacheSlot& S : slots_)
        if (S.hk_ent != nullptr) ck(cudaMemsetAsync(S.hk_ent, 0, (size_t) hk_cache() * sizeof(uint64_t), cs(st_)), "host-KV entries");
    ck(cudaStreamSynchronize(cs(st_)), "host-KV state");
    hk_ready_ = true;
#endif
}

void Qwen4::kv_layout_changed() {
    // The attention layers are recorded with the others while the cache is whole in VRAM, and run one layer at a time
    // (streamed) while it is cut to a ring: the plan and the recordings follow.
    for (size_t il = 0; il < layers_.size() && il < blocks_.size(); ++il)
        layers_[il].fixed = blocks_[il].gdn || kv_ring() == 0 || hk_layer(blocks_[il]);
    drop_all_recordings();
    if (kv_ring() > 0) {
        if (hostkv_on()) hk_clear_all();
        sync_hot_ring(pos_);            // the ring's rows from the pinned ones
    } else {
        restore_whole_from_host(pos_);  // every row back in VRAM, where its cell is
    }
}

void Qwen4::kv_to_host(int64_t pos) {
    if (pos <= 0 || !hk_format()) return;
    ck(cudaStreamSynchronize(cs(st_)), "kv_to_host");   // (the rows the prompt wrote on the engine's stream)
    if (opt_.kv_format == KvFmt::kQ4_0) {   // the whole cache's Q4_0 rows (its Q8_0 rows are made from them)
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 || !B.h_k_q4) continue;
            ck(cudaMemcpy(B.h_k_q4, B.k_q4, (size_t) pos * q4_row, cudaMemcpyDeviceToHost), "kv_to_host k_q4");
            ck(cudaMemcpy(B.h_v_q4, B.v_q4, (size_t) pos * q4_row, cudaMemcpyDeviceToHost), "kv_to_host v_q4");
        }
        return;
    }
    for (const CacheSlot& B : slots_) {
        Q4HkLayer L;
        hk_planes(B, L);
        if (!L.plane[0].dev || !L.plane[0].host) continue;
        for (int p = 0; p < L.n_planes; ++p)
            ck(cudaMemcpy(const_cast<uint8_t*>(L.plane[p].host), L.plane[p].dev, (size_t) pos * L.plane[p].row_bytes,
                          cudaMemcpyDeviceToHost), "kv_to_host");
    }
}

void Qwen4::restore_whole_from_host(int64_t pos) {
    if (pos <= 0 || !hk_format()) return;
    cover(pos);
    if (opt_.kv_format == KvFmt::kQ4_0) {   // the Q4_0 rows back, and the Q8_0 rows the attention reads made from them
        const int kv_stride = n_kv_ * head_dim_;
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 || !B.h_k_q4) continue;
            ck(cudaMemcpy(B.k_q4, B.h_k_q4, (size_t) pos * q4_row, cudaMemcpyHostToDevice), "restore k_q4");
            ck(cudaMemcpy(B.v_q4, B.h_v_q4, (size_t) pos * q4_row, cudaMemcpyHostToDevice), "restore v_q4");
            dequant_q4_to_q8(B.k_q4, B.k_codes, B.k_scales, kv_stride, (int) pos, st_);
            dequant_q4_to_q8(B.v_q4, B.v_codes, B.v_scales, kv_stride, (int) pos, st_);
        }
        ck(cudaStreamSynchronize(cs(st_)), "restore q4");
        return;
    }
    for (const CacheSlot& B : slots_) {
        Q4HkLayer L;
        hk_planes(B, L);
        if (!L.plane[0].dev || !L.plane[0].host) continue;
        for (int p = 0; p < L.n_planes; ++p)
            ck(cudaMemcpy(L.plane[p].dev, L.plane[p].host, (size_t) pos * L.plane[p].row_bytes, cudaMemcpyHostToDevice),
               "restore_whole_from_host");
    }
}

void Qwen4::on_eval_abort() {
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "abort kv_stream");
    prefetched_il_ = -1;
}

void Qwen4::on_reset() {
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "reset kv_stream");
    prefetched_il_ = -1;
    prompt_end_hint_ = -1;
    qsa_mc_clear();
    if (hostkv_on()) hk_clear_all();
    ple_ahead_reset();   // a read given up, or the decode window's: nothing of it is the next request's
#if defined(STRATA_GPU_METAL)
    if (bound_ == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (dmtp_) {
        dmtp_->reset();
        dmtp_pending_pos0_ = 0;
        dmtp_pending_n_ = 0;
        dmtp_early_pos0_ = 0;
        dmtp_early_n_ = 0;
        dmtp_ring_dirty_ = false;
        dmtp_ring_start_ = -1;
        dmtp_ring_end_ = 0;
        dmtp_in_window_out_ = false;
        dmtp_last_anchor_ = -1;
        dmtp_last_offered_ = 0;
        dmtp_conf_adapt_.reset();
    }
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (df2_multi_on_) {
            if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                df2_->reset_slot(bound_);
                df2_slots_[(size_t) bound_] = Df2SlotState{};
                df2_slots_[(size_t) bound_].synced_pos = 0;
                if (df2_landing_owner_ == bound_) df2_landing_owner_ = -1;
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else
#endif
        if (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings()) {
            clear_fused_draft();
            df2_->reset_slot(bound_);
            if ((size_t) bound_ < df2_slot_synced_pos_.size()) {
                df2_slot_synced_pos_[(size_t) bound_] = 0;
                df2_slot_warm_tokens_[(size_t) bound_] = 0;
            }
            if (df2_owner_seq_ == bound_) {
                df2_pending_pos0_ = 0;
                df2_pending_n_ = 0;
                df2_early_pos0_ = 0;
                df2_early_n_ = 0;
                df2_fused_pos0_ = 0;
                df2_fused_n_ = 0;
                df2_ring_dirty_ = false;
                df2_ring_start_ = -1;
                df2_ring_end_ = 0;
                df2_synced_pos_ = 0;
                df2_warm_tokens_ = 0;
            }
        } else if (!hybrid_df2_enabled() || df2_owner_seq_ == bound_ || df2_owner_seq_ < 0) {
            clear_fused_draft();
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_owner_seq_ = bound_;
            df2_synced_pos_ = 0;
            df2_warm_tokens_ = 0;
        }
    }
    if (BasinKvPool* pool = basinkv_cur()) pool->reset_all(st_);
}

void Qwen4::on_burst_rollback() {
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    df2_early_n_ = 0;
    dmtp_ring_dirty_ = false;
    dmtp_ring_start_ = -1;
    dmtp_ring_end_ = 0;
    dmtp_early_n_ = 0;
    dmtp_in_window_out_ = false;
}

bool Qwen4::ro_verify_supported() const {
    if (!ro_verify_en_ || s_dim_ != 128 || n_gdn_slots_ <= 0 || opt_.window <= 1 || opt_.window > 16) return false;
#if defined(STRATA_GPU_METAL)
    if (split_ || next_ || pass_ || loop_on()) return false;
#else
    if (split_ || next_ || pass_ || opt_.batch != 0 || loop_on()) return false;
#endif
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn && (!B.wqkv_gate.p || !B.beta_alpha.p)) return false;
    }
    return true;
}

bool Qwen4::ro_verify_active(int t) const {
    return d_gdn_ro_ != nullptr && t >= 2 && t <= gdn_ro_max_rows_ && !rows_of_ && !in_read_ && !in_keep_replay_;
}

void Qwen4::alloc_ro_verify() {
    if (!ro_verify_supported() || d_gdn_ro_ != nullptr) return;
    // Support up to 64 rows on >= 64 GiB Metal hosts (zero-replay wide-M RO burst verify for M=16..64)
    // and 15 rows on smaller unified-memory Macs (+28.7 MiB stash).
#if defined(STRATA_GPU_METAL)
    const bool wide_ro_mac = metal_detail::hw_topo().host_ram_bytes >= (64ULL << 30);
    gdn_ro_max_rows_ = wide_ro_mac ? std::max(std::min(rows_, 64), 15) : std::max(std::min(opt_.window, 16), 15);
    h_gdn_ro_seq_.clear();
    h_gdn_ro_seq_.reserve((size_t) n_gdn_slots_);
#else
    gdn_ro_max_rows_ = std::max(std::min(opt_.window, 16), 15);
#endif
    h_gdn_ro_.clear();
    h_gdn_ro_.reserve((size_t) n_gdn_slots_);

    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t raw_f = up64((size_t) gdn_ro_max_rows_ * (size_t) conv_dim_);
    const size_t qkv_f = up64((size_t) gdn_ro_max_rows_ * (size_t) conv_dim_);
    const size_t ab_f = up64((size_t) gdn_ro_max_rows_ * (size_t) v_heads_);
    const size_t per_layer_f = raw_f + qkv_f + 2 * ab_f;

    int count = 0;
    for (CacheSlot& S : slots_) {
        if (runs(S.il) && blocks_[(size_t) S.il].gdn) ++count;
    }
    if (count <= 0) return;

    gdn_ro_count_ = count;
    const size_t total_bytes = (size_t) count * per_layer_f * sizeof(float);
    gdn_ro_buf_ = (float*) dmalloc(total_bytes, "GDN read-only verify stash");

    float* cur = gdn_ro_buf_;
    for (CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
        S.gdn_ro_idx = (int) h_gdn_ro_.size();
        Q4GdnRoLayer rl{};
        rl.past = S.past;
        rl.state = S.s;
        rl.raw_qkv = cur;
        rl.qkv = cur + raw_f;
        rl.alpha = cur + raw_f + qkv_f;
        rl.beta = cur + raw_f + qkv_f + ab_f;
        cur += per_layer_f;
        h_gdn_ro_.push_back(rl);
#if defined(STRATA_GPU_METAL)
        Q4GdnRoSeqLayer sl{};
        sl.past_off = (uint64_t) (S.past - state_);
        sl.state_off = (uint64_t) (S.s - state_);
        sl.raw_qkv = rl.raw_qkv;
        sl.qkv = rl.qkv;
        sl.alpha = rl.alpha;
        sl.beta = rl.beta;
        h_gdn_ro_seq_.push_back(sl);
#endif
    }
    d_gdn_ro_ = (Q4GdnRoLayer*) dmalloc(h_gdn_ro_.size() * sizeof(Q4GdnRoLayer), "GDN read-only layer table");
    h2d(d_gdn_ro_, h_gdn_ro_.data(), h_gdn_ro_.size() * sizeof(Q4GdnRoLayer));

    size_t ple_bytes = 0;
    if (has_ple_ && runs(ple_layer_)) {
        ple_bytes = (size_t) gdn_ro_max_rows_ * (size_t) hc_dim_ * sizeof(float);
        ple_ro_in_ = (float*) dmalloc(ple_bytes, "PLE read-only verify stash");
    }

    const size_t old_snaps = (size_t) std::max(0, opt_.window - 2) * rec_n_ * sizeof(float);
    std::fprintf(stderr,
                 "strata-poly: qwen4: GDN read-only verify active (%d layers, max_rows=%d, %.1f MiB stash; "
                 "up to %.0f MiB snapshots eliminated)\n",
                 gdn_ro_count_, gdn_ro_max_rows_, (double) (total_bytes + ple_bytes) / 1048576.0,
                 (double) old_snaps / 1048576.0);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    // Tree verify resources (160 B PolyTreeSpec + KV compact descriptors + 40 KiB QSA idx_kraw stash)
    if (tree_en_ && !basinkv_on() && kv_ring() == 0 && opt_.window <= 8) {
        d_tree_ = (PolyTreeSpec*) dmalloc(sizeof(PolyTreeSpec), "tree verify PolyTreeSpec");
        h_tree_pin_ = (PolyTreeSpec*) hmalloc(sizeof(PolyTreeSpec), "tree verify host PolyTreeSpec");
        fill_linear_poly_tree(*h_tree_pin_, opt_.window);
        h2d(d_tree_, h_tree_pin_, sizeof(PolyTreeSpec));

        std::vector<Q4KvCompactLayer> kv_layers;
        tree_dense_limit_ = INT64_MAX;
        int qsa_idx = 0;
        for (CacheSlot& S : slots_) {
            if (!runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.gdn) continue;
            Q4KvCompactLayer kl{};
            if (nvfp4_kv()) {
                kl.k_primary = S.k_nvfp4;
                kl.v_primary = S.v_nvfp4;
            } else if (opt_.kv_format == KvFmt::kQ4_0) {
                kl.k_primary = S.k_codes;
                kl.v_primary = S.v_codes;
                kl.k_aux = S.k_scales;
                kl.v_aux = S.v_scales;
                kl.k_q4 = S.k_q4;
                kl.v_q4 = S.v_q4;
            } else if (opt_.kv_format == KvFmt::kQ8_0) {
                kl.k_primary = S.k_codes;
                kl.v_primary = S.v_codes;
                kl.k_aux = S.k_scales;
                kl.v_aux = S.v_scales;
            } else {
                kl.k_primary = S.keys;
                kl.v_primary = S.vals;
            }
            kv_layers.push_back(kl);
            if (B.idx_block > 0) {
                S.qsa_ro_idx = qsa_idx++;
                tree_dense_limit_ = std::min<int64_t>(tree_dense_limit_, qsa_dense_limit(B.idx_block));
            }
        }
        kv_compact_count_ = (int) kv_layers.size();
        if (kv_compact_count_ > 0) {
            d_kv_compact_ = (Q4KvCompactLayer*) dmalloc(kv_layers.size() * sizeof(Q4KvCompactLayer), "KV compact table");
            h2d(d_kv_compact_, kv_layers.data(), kv_layers.size() * sizeof(Q4KvCompactLayer));
        }
        qsa_ro_count_ = qsa_idx;
        if (qsa_ro_count_ > 0 && idx_dim_ > 0) {
            qsa_ro_kraw_ = (float*) dmalloc((size_t) qsa_ro_count_ * 8u * (size_t) idx_dim_ * sizeof(float),
                                            "QSA tree idx_kraw stash");
        }
        if ((df2_ && df2_->tree_mode()) || (dmtp_ && dmtp_->tree_mode())) {
            int64_t show_lim = std::min<int64_t>(tree_dense_limit_, qsa_sel_cap_);
            if (idx_top_k_ > 0) show_lim = std::min<int64_t>(show_lim, idx_top_k_);
            std::fprintf(stderr,
                         "strata-poly: qwen4: Lattice-DDTree B<=%d ready (temp=%.2f, decay=%.2f, width=%d, dense<=%lld%s)\n",
                         opt_.window, tree_temp_, tree_decay_, tree_width_, (long long) show_lim,
                         tree_force_ ? ", forced" : ", all-cached");
        }
    }
#endif
}

void Qwen4::commit_ro_verify(int n) {
    if (n <= 0 || !d_gdn_ro_ || gdn_ro_count_ <= 0) return;
#if defined(STRATA_GPU_METAL)
    if (bound_ != 0 && !h_gdn_ro_seq_.empty()) {
        float* st0 = state_;
        const int f0 = 0;
        q4_gdn_commit_seqs_all_layers(h_gdn_ro_seq_.data(), gdn_ro_count_, &st0, &f0, &n, 1,
                                      s_dim_, v_heads_, k_heads_, st_);
    } else {
        q4_gdn_commit_all_layers(d_gdn_ro_, gdn_ro_count_, s_dim_, v_heads_, k_heads_, n, nullptr, st_);
    }
#else
    q4_gdn_commit_all_layers(d_gdn_ro_, gdn_ro_count_, s_dim_, v_heads_, k_heads_, n, nullptr, st_);
#endif
    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        q4_ple_hist_commit(ple_ro_in_, blocks_[(size_t) ple_layer_].ple_hist, hc_dim_, ple_conv_k_, ple_dil_, n,
                           nullptr, st_);
    }
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::ro_verify_seqs_active(int total_rows) const {
    return d_gdn_ro_ != nullptr && !h_gdn_ro_seq_.empty() &&
           (!has_ple_ || !runs(ple_layer_) || ple_ro_in_ != nullptr) &&
           total_rows >= 1 && total_rows <= std::min(gdn_ro_max_rows_, 32) &&
           !in_read_ && !in_keep_replay_;
}

void Qwen4::commit_ro_verify_seqs(const int* seqs, const int* first, const int* keep, int n_seqs) {
    if (n_seqs <= 0 || n_seqs > 16 || h_gdn_ro_seq_.empty() || gdn_ro_count_ <= 0) return;
    float* states[16]{};
    for (int i = 0; i < n_seqs; ++i) {
        states[i] = seq_state(seqs[i], state_);
    }
    q4_gdn_commit_seqs_all_layers(h_gdn_ro_seq_.data(), gdn_ro_count_, states, first, keep, n_seqs,
                                  s_dim_, v_heads_, k_heads_, st_);
    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        const Block& PB = blocks_[(size_t) ple_layer_];
        for (int i = 0; i < n_seqs; ++i) {
            q4_ple_hist_commit(ple_ro_in_ + (size_t) first[i] * (size_t) hc_dim_,
                               seq_state(seqs[i], PB.ple_hist), hc_dim_, ple_conv_k_, ple_dil_,
                               keep[i], nullptr, st_);
        }
    }
}
#endif

bool Qwen4::supports_batch_df2() const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    return batch_df2_on_ && df2_ != nullptr && !split_ && !next_ && !pass_ && !basinkv_on() && kv_ring() == 0 &&
           !loop_on() && s_dim_ == 128 && n_gdn_slots_ > 0;
#else
    return false;
#endif
}

int Qwen4::batch_df2_max_rows() const {
    return supports_batch_df2() ? kBatchRoMaxRows : 0;
}

int Qwen4::batch_df2_block_size() const {
    return (supports_batch_df2() && df2_) ? df2_->block_size() : 0;
}

bool Qwen4::batch_df2_slot_ready(int seq) const {
    if (!supports_batch_df2() || seq < 0 || (size_t) seq >= df2_slot_synced_pos_.size()) return false;
    const int64_t s_pos = (seq == bound_) ? pos_ : seqs_[(size_t) seq].pos;
    return df2_slot_synced_pos_[(size_t) seq] == s_pos && df2_slot_warm_tokens_[(size_t) seq] > 0;
}

bool Qwen4::step_ro_verify_supported() const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!supports_batch_df2()) return false;
    for (const CacheSlot& S : slots_) {
        if (!runs(S.il)) continue;
        const Block& B = blocks_[(size_t) S.il];
        if (B.gdn && (!B.wqkv_gate.p || !B.beta_alpha.p)) return false;
    }
    return true;
#else
    return false;
#endif
}

void Qwen4::alloc_step_ro_verify() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!step_ro_verify_supported() || d_batch_gdn_ro_ != nullptr) return;
    std::string err;
    if (!df2_->ensure_slot_rings(sequences(), err)) {
        std::fprintf(stderr, "strata-poly: qwen4: batch DFlash2 disabled (%s)\n", err.c_str());
        batch_df2_on_ = false;
        return;
    }
    df2_slot_synced_pos_.assign((size_t) sequences(), 0);
    df2_slot_warm_tokens_.assign((size_t) sequences(), 0);

    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t raw_f = up64((size_t) kBatchRoMaxRows * (size_t) conv_dim_);
    const size_t qkv_f = up64((size_t) kBatchRoMaxRows * (size_t) conv_dim_);
    const size_t ab_f = up64((size_t) kBatchRoMaxRows * (size_t) v_heads_);
    const size_t per_layer_f = raw_f + qkv_f + 2 * ab_f;

    int count = 0;
    for (CacheSlot& S : slots_) {
        if (runs(S.il) && blocks_[(size_t) S.il].gdn) ++count;
    }
    if (count <= 0) return;

    batch_gdn_ro_count_ = count;
    const size_t total_bytes = (size_t) count * per_layer_f * sizeof(float);
    batch_gdn_ro_buf_ = (float*) dmalloc(total_bytes, "batch GDN RO verify stash");

    h_batch_gdn_ro_.clear();
    h_batch_gdn_ro_.reserve((size_t) count);
    float* cur = batch_gdn_ro_buf_;
    for (CacheSlot& S : slots_) {
        if (!runs(S.il) || !blocks_[(size_t) S.il].gdn) continue;
        S.gdn_ro_idx = (int) h_batch_gdn_ro_.size();
        Q4BatchGdnRoLayer rl{};
        rl.past_off = (size_t) (S.past - state_);
        rl.state_off = (size_t) (S.s - state_);
        rl.raw_qkv = cur;
        rl.qkv = cur + raw_f;
        rl.alpha = cur + raw_f + qkv_f;
        rl.beta = cur + raw_f + qkv_f + ab_f;
        cur += per_layer_f;
        h_batch_gdn_ro_.push_back(rl);
    }
    d_batch_gdn_ro_ =
        (Q4BatchGdnRoLayer*) dmalloc(h_batch_gdn_ro_.size() * sizeof(Q4BatchGdnRoLayer), "batch GDN RO layer table");
    h2d(d_batch_gdn_ro_, h_batch_gdn_ro_.data(), h_batch_gdn_ro_.size() * sizeof(Q4BatchGdnRoLayer));

    size_t extra_bytes = 0;
    if (has_ple_ && runs(ple_layer_)) {
        const size_t ple_bytes = (size_t) kBatchRoMaxRows * (size_t) hc_dim_ * sizeof(float);
        batch_ple_ro_in_ = (float*) dmalloc(ple_bytes, "batch PLE RO verify stash");
        extra_bytes += ple_bytes;
    }
    const size_t tap_bytes = (size_t) kBatchRoMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    d_batch_df2_step_taps_ = (float*) dmalloc(tap_bytes, "batch DFlash2 step taps");
    extra_bytes += tap_bytes;

    std::fprintf(stderr,
                 "strata-poly: qwen4: native batch DFlash2 active (%d slot rings, max_rows=%d, %.1f MiB RO stash)\n",
                 df2_->num_slot_rings(), kBatchRoMaxRows, (double) (total_bytes + extra_bytes) / 1048576.0);
#endif
}

void Qwen4::commit_step_ro_verify(const int* seqs, const int* first, const int* kept, const int32_t* tokens,
                                  const int64_t* pos0, int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (n <= 0 || !d_batch_gdn_ro_ || batch_gdn_ro_count_ <= 0) return;
    Q4BatchCommitSegs segs{};
    bool any_keep = false;
    for (int i = 0; i < n && segs.n_segs < Q4BatchCommitSegs::kMax; ++i) {
        const int s = seqs[i];
        const int k = kept[i];
        if (k > 0) any_keep = true;
        const int idx = segs.n_segs++;
        segs.first[idx] = first[i];
        segs.keep[idx] = k;
        segs.state_base[idx] = (s == bound_) ? state_ : seqs_[(size_t) s].state;
    }
    if (!any_keep) return;
    q4_gdn_commit_segs_all_layers(d_batch_gdn_ro_, batch_gdn_ro_count_, segs, s_dim_, v_heads_, k_heads_, st_);
    if (has_ple_ && runs(ple_layer_) && batch_ple_ro_in_) {
        const size_t ple_off = (size_t) (blocks_[(size_t) ple_layer_].ple_hist - state_);
        q4_ple_hist_commit_segs(batch_ple_ro_in_, ple_off, segs, hc_dim_, ple_conv_k_, ple_dil_, st_);
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int k = kept[i];
            if (k <= 0 || s < 0 || (size_t) s >= ple_ring_.size()) continue;
            auto& rg = ple_ring_[(size_t) s];
            for (int j = 0; j < k; ++j) {
                rg[(size_t) ((pos0[i] + j) & (kPleRing - 1))] = tokens[first[i] + j];
            }
        }
    }
#else
    (void) seqs; (void) first; (void) kept; (void) tokens; (void) pos0; (void) n;
#endif
}

bool Qwen4::draft_batch_df2(const int* seqs, const int32_t* anchors, const int64_t* pos0, const int* n_new, int n,
                            int max_drafts, int32_t* out_drafts, float* out_probs, bool use_step_taps,
                            const int* step_first) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!supports_batch_df2() || !df2_ || n < 1 || n > DFlash2Drafter::kMaxBatchSlots || !seqs || !anchors || !pos0 ||
        !n_new || !out_drafts) {
        return false;
    }
    if (df2_pending_n_ > 0) flush_df2_pending();
    std::string err;
    std::array<DFlash2Drafter::BatchSlotItem, DFlash2Drafter::kMaxBatchSlots> items{};
    Q4TapGatherMap gmap{};
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s >= 0 && (size_t) s < df2_slot_synced_pos_.size() && df2_slot_synced_pos_[(size_t) s] != pos0[i]) {
            df2_->reset_slot(s);
            df2_slot_synced_pos_[(size_t) s] = pos0[i];
            df2_slot_warm_tokens_[(size_t) s] = 0;
        }
        items[(size_t) i].slot = s;
        items[(size_t) i].n_new = n_new[i];
        items[(size_t) i].pos0 = pos0[i];
        items[(size_t) i].anchor = anchors[i];
        items[(size_t) i].out_drafts = out_drafts + (size_t) i * DFlash2Drafter::kMaxDrafts;
        items[(size_t) i].out_probs = out_probs ? (out_probs + (size_t) i * DFlash2Drafter::kMaxDrafts) : nullptr;
        if (use_step_taps && n_new[i] > 0) {
            if (!step_first || !d_batch_df2_step_taps_) return false;
            for (int j = 0; j < n_new[i]; ++j) {
                if (gmap.n_rows >= Q4TapGatherMap::kMax) return false;
                gmap.src_row[gmap.n_rows++] = step_first[i] + j;
            }
            items[(size_t) i].taps_in_batch = true;
        }
    }
    if (use_step_taps && gmap.n_rows > 0) {
        float* btaps = df2_->batch_taps(err);
        if (!btaps) return false;
        const int tap_floats = df2_->n_taps() * n_embd_;
        q4_gather_batch_df2_taps(d_batch_df2_step_taps_, btaps, gmap, tap_floats, df2_->stream());
    }
    if (!df2_->draft_slots(items.data(), n, max_drafts, err)) {
        std::fprintf(stderr, "strata-poly: batch DFlash2 draft_slots failed: %s\n", err.c_str());
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s >= 0 && (size_t) s < df2_slot_synced_pos_.size()) {
            df2_slot_synced_pos_[(size_t) s] = pos0[i] + n_new[i];
            df2_slot_warm_tokens_[(size_t) s] += n_new[i];
        }
    }
    return true;
#else
    (void) seqs; (void) anchors; (void) pos0; (void) n_new; (void) n; (void) max_drafts;
    (void) out_drafts; (void) out_probs; (void) use_step_taps; (void) step_first;
    return false;
#endif
}

#if !defined(STRATA_GPU_SYCL)
bool Qwen4::tree_verify_supported() const {
    const bool has_drafter = (df2_ != nullptr && df2_->block_size() >= 3) ||
                             (dmtp_ != nullptr && dmtp_->block_size() >= 4);
    return tree_en_ && ro_verify_supported() && d_gdn_ro_ != nullptr && d_tree_ != nullptr && !basinkv_on() &&
           kv_ring() == 0 && has_drafter;
}

bool Qwen4::tree_verify_active(int t) const {
    if (!tree_verify_supported() || t < 2 || t > 8 || rows_of_ || in_read_ || in_keep_replay_ || !images_.empty())
        return false;
    if (!tree_force_ && !all_cached()) return false;
    if (qsa_sel_cap_ <= 0) return false;
    int64_t lim = std::min<int64_t>(tree_dense_limit_, qsa_sel_cap_);
    if (idx_top_k_ > 0) lim = std::min<int64_t>(lim, idx_top_k_);
    return pos_ + t <= lim;
}

const PolyTreeSpec* Qwen4::block_tree() const {
    if (dflash2_draw_context().temperature > 0.0f) return nullptr;
    const PolyTreeSpec* ts = nullptr;
    if (dmtp_ && dmtp_->tree_mode()) ts = dmtp_->last_tree();
    else if (df2_ && df2_->tree_mode()) ts = df2_->last_tree();
    if (!ts || ts->is_linear || !tree_verify_active((int) ts->n)) return nullptr;
    return ts;
}

void Qwen4::prepare_tree_verify(const PolyTreeSpec& tree) {
    if (!d_tree_ || !h_tree_pin_) return;
    *h_tree_pin_ = tree;
    ck(cudaMemcpyAsync(d_tree_, h_tree_pin_, sizeof(PolyTreeSpec), cudaMemcpyHostToDevice, cs(st_)), "tree spec h2d");
}

void Qwen4::commit_ro_verify_tree(int n, const PolyCommitPath& path) {
    if (n <= 0 || !d_gdn_ro_ || gdn_ro_count_ <= 0) return;
    q4_gdn_commit_all_layers(d_gdn_ro_, gdn_ro_count_, s_dim_, v_heads_, k_heads_, n, &path, st_);
    if (has_ple_ && runs(ple_layer_) && ple_ro_in_) {
        q4_ple_hist_commit(ple_ro_in_, blocks_[(size_t) ple_layer_].ple_hist, hc_dim_, ple_conv_k_, ple_dil_, n,
                           &path, st_);
        auto& rg = ple_ring_[(size_t) bound_];
        for (int step = 0; step < n; ++step) {
            rg[(size_t) ((pos_ + step) & (kPleRing - 1))] = win_tok_[(int) path.idx[step]];
        }
    }
    bool need_compact = false;
    for (int i = 0; i < n; ++i) {
        if ((int) path.idx[i] != i) {
            need_compact = true;
            break;
        }
    }
    if (need_compact) {
        if (d_kv_compact_ && kv_compact_count_ > 0) {
            const int kv_mode = nvfp4_kv() ? 2 : (opt_.kv_format == KvFmt::kQ4_0 ? 3 : (opt_.kv_format == KvFmt::kQ8_0 ? 1 : 0));
            q4_kv_compact_all_layers(d_kv_compact_, kv_compact_count_, kv_mode, n_kv_, head_dim_, kv_rs_, pos_, n,
                                     path, st_);
        }
        if (df2_) {
            q4_compact_rows_f32(df2_->landing(), (size_t) df2_->n_taps() * (size_t) n_embd_, n, path, st_);
        }
        if (dmtp_) {
            q4_compact_rows_f32(dmtp_->landing(), (size_t) dmtp_->n_taps() * (size_t) n_embd_, n, path, st_);
        }
        if (draft_ && draft_h_from_residual() && hn_) {
            const size_t dh = (size_t) draft_h_floats();
            q4_compact_rows_f32(hn_ + dh, dh, n, path, st_);
        }
    }
    if (qsa_ro_kraw_ && qsa_ro_count_ > 0) {
        const int64_t turn0 = turn(pos_);
        for (CacheSlot& S : slots_) {
            if (S.qsa_ro_idx < 0 || !runs(S.il) || S.il >= n_layer_) continue;
            const Block& B = blocks_[(size_t) S.il];
            if (B.idx_block <= 0) continue;
            float* kraw_src = qsa_ro_kraw_ + (size_t) S.qsa_ro_idx * 8u * (size_t) idx_dim_;
            if (need_compact) q4_compact_rows_f32(kraw_src, (size_t) idx_dim_, n, path, st_);
            idx_store_pool_raw(kraw_src, fp(B.idx_k_norm), S.idx_raw_ring, idx_pool_ptr(S),
                               B.idx_block, pos_, turn0, n, nullptr, nullptr);
        }
    }
}
#endif
#if !defined(STRATA_GPU_METAL)
void Qwen4::finish_fused_draft() {
    if (!df2_mega_inflight_ || !df2_) return;
    df2_mega_inflight_ = false;
    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft_finish(toks, probs, err)) {
        block_n_ = 0;
        fused_draft_ready_ = false;
        throw std::runtime_error("DFlash2 mega draft finish failed: " + err);
    }
    const int nd = std::min(opt_.window - 1, df2_->max_drafts());
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
}

void Qwen4::clear_fused_draft() {
    if (df2_mega_inflight_ && df2_) {
        df2_->draft_discard_inflight();
        df2_mega_inflight_ = false;
    }
    fused_draft_ready_ = false;
}
#endif

void Qwen4::on_before_step(const int* seqs, int n) {
    if (!df2_) return;
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_) {
        if (ro_verify_) return;   // step_multi() keeps slot rings synced via on_keep_step_multi()
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            if (s < 0 || s >= (int) df2_slots_.size()) continue;
            df2_->reset_slot(s);
            df2_slots_[(size_t) s] = Df2SlotState{};
            if (df2_landing_owner_ == s) df2_landing_owner_ = -1;
        }
        return;
    }
#endif
    if (batch_df2_on_) {
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            if (s >= 0 && (size_t) s < df2_slot_synced_pos_.size()) {
                df2_slot_synced_pos_[(size_t) s] = -1;
                df2_slot_warm_tokens_[(size_t) s] = 0;
            }
        }
    }
    bool touches_owner = false;
    for (int i = 0; i < n; ++i) {
        if (seqs[i] == df2_owner_seq_) {
            touches_owner = true;
            break;
        }
    }
    if (touches_owner) {
        if (df2_early_n_ > 0) {
            std::string err;
            (void) df2_->early_commit_sync(err);
        }
        df2_pending_n_ = 0;
        df2_early_n_ = 0;
        df2_fused_n_ = 0;
        df2_synced_pos_ = -1;
        df2_warm_tokens_ = 0;
        clear_fused_draft();
    }
}
void Qwen4::guess_block(int32_t token) {
    block_n_ = 0;
    if (dmtp_) {
        const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
        if (room < 1) return;
#if defined(STRATA_GPU_METAL)
        const bool mega_dmtp = false;   // MEGA_GRAPH device-embed chaining is not on Metal (host embed path)
#else
        const bool mega_dmtp = mega_graph_ && !dmtp_->uses_host_embed();
#endif
        if (dmtp_pending_n_ > 0) {
            if (mega_dmtp && dmtp_early_commit_ && dmtp_pending_pos0_ + dmtp_pending_n_ == pos_) {
                std::string cerr;
                if (dmtp_->commit_after(ev_dmtp_tap_, dmtp_->landing(), dmtp_pending_n_, dmtp_pending_pos0_, cerr)) {
                    dmtp_pending_n_ = 0;
                } else {
                    flush_dmtp_pending();
                }
            } else {
                flush_dmtp_pending();
            }
        }

        // Step 1: Run native Qwen4 MTP 1 step on st_ -> produces h_mtp (in d_dmtp_h_mtp_) & T1 + t1_prob (in d_dmtp_t1_)
        cover(pos_ + 1);
        if (!mega_dmtp) sync_st("dmtp draft");
#if !defined(STRATA_GPU_METAL)
        mtp_draw_slot_ = 0;
#endif
        draft_step(token, 0);
#if !defined(STRATA_GPU_METAL)
        if (!pick_guess(d_dmtp_t1_)) likeliest(logits_, Engine::draft_rows(), d_dmtp_t1_, st_);
#else
        likeliest(logits_, Engine::draft_rows(), d_dmtp_t1_, st_);
#endif
        if (dmtp_->uses_host_embed()) {
            ck(cudaMemcpyAsync(h_guess_, d_dmtp_t1_, sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)), "dmtp t1 d2h");
        }
        ck(cudaEventRecord((cudaEvent_t) ev_mtp_done_, cs(st_)), "ev_mtp_done");
        ahead_pos_ = pos_;
        ahead_tok_ = token;

        int32_t t1_tok = 0;
        void* wait_ev = ev_mtp_done_;
        if (dmtp_->uses_host_embed()) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_mtp_done_), "dmtp t1 sync");
            t1_tok = h_guess_->token;
#if !defined(STRATA_GPU_METAL)
            ple_read_ahead(t1_tok, pos_ + 1);
#endif
            wait_ev = nullptr;
        }

        // Step 2: Run single-graph DMTP block round conditioned on (T1, h_mtp) -> [T1, d1..d6] & [t1_prob, c1..c6]
#if !defined(STRATA_GPU_SYCL)
        {
            const bool want_tree = tree_force_ && tree_verify_active(dmtp_->block_size()) && dflash2_draw_context().temperature <= 0.0f;
            if (want_tree != dmtp_->tree_mode()) {
                dmtp_->set_tree_mode(want_tree, tree_temp_, tree_decay_, tree_width_);
            }
        }
#endif
        int32_t toks[DmtpDrafter::kMaxDrafts] = {};
        float probs[DmtpDrafter::kMaxDrafts] = {};
        int got = 0;
        std::string err;
        if (!dmtp_->draft(pos_, token, t1_tok, toks, probs, got, err, wait_ev))
            throw std::runtime_error("DMTP draft failed: " + err);
#if !defined(STRATA_GPU_METAL)
        if (mtp_drew_stochastic_) {
            // Ensure ev_mtp_done_ (and prior D2H of h_mtp_q_ids_/h_mtp_q_p_) is host-visible before reading.
            if (wait_ev) ck(cudaEventSynchronize((cudaEvent_t) wait_ev), "dmtp mtp q sync");
            mtp_drew_stochastic_ = false;
            auto& dctx = dflash2_draw_context();
            if (h_mtp_q_ids_ && h_mtp_q_p_) {
                std::memcpy(dctx.q_ids, h_mtp_q_ids_, 16u * sizeof(int32_t));
                std::memcpy(dctx.q_p, h_mtp_q_p_, 16u * sizeof(float));
            }
        }
        if (mega_dmtp && got > 0) ple_read_ahead(toks[0], pos_ + 1);
#endif

        const int avail = std::min({room, got, DmtpDrafter::kMaxDrafts});
        int keep = avail;
        const bool is_dmtp_tree = (dmtp_->tree_mode() && block_tree() != nullptr);
        if (!is_dmtp_tree && dmtp_conf_cut_mode_ != 0 && dflash2_draw_context().temperature <= 0.0f)
            keep = dmtp_conf_adapt_.keep_count(probs, avail, avail);
        for (int i = 0; i < keep; ++i) {
            h_block_[i].token = toks[i];
            h_block_[i].prob = probs[i];
            dmtp_last_toks_[i] = toks[i];
            dmtp_last_probs_[i] = probs[i];
        }
        dmtp_last_anchor_ = token;
        dmtp_last_offered_ = keep;
        block_n_ = keep;
        return;
    }
    if (!df2_) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    clear_fused_draft();
#endif
    if (batch_df2_on_ && df2_pending_n_ > 0 && df2_owner_seq_ != bound_) flush_df2_pending();
    if (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings()) {
        df2_->set_active_slot(bound_);
    }
    ensure_df2_owner_for_pos(pos_);
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
#if defined(STRATA_GPU_METAL)
    if (df2_multi_on_ && bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
        int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
        float probs[DFlash2Drafter::kMaxDrafts] = {};
        const int s = bound_;
        draft_batch_slots(&s, &token, 1, nd, toks, probs);
        for (int i = 0; i < nd; ++i) {
            h_block_[i].token = toks[i];
            h_block_[i].prob = probs[i];
        }
        block_n_ = nd;
        return;
    }
#endif
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);
#if !defined(STRATA_GPU_SYCL)
    {
        const bool want_tree = tree_force_ && tree_verify_active(nd + 1) && dflash2_draw_context().temperature <= 0.0f;
        if (want_tree != df2_->tree_mode()) {
            df2_->set_tree_mode(want_tree, tree_temp_, tree_decay_, tree_width_);
        }
    }
#endif

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "df2 wait tap");
            if (df2_pending_n_ <= DFlash2Drafter::kMaxRows) {
                n_new = df2_pending_n_;
                pos0 = df2_pending_pos0_;
                taps = df2_->landing();
            } else {
                // M = 9..15 RO burst verify kept all taps GPU-resident in landing_[0..kLandingRows-1]:
                // commit in one batched GPU context pass (zero D2H/H2D bounce), then run exec[0] graph.
                std::string cerr;
                if (!df2_->context_async(df2_->landing(), df2_pending_n_, df2_pending_pos0_, cerr))
                    throw std::runtime_error("DFlash2 landing batch context failed: " + cerr);
            }
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err))
        throw std::runtime_error("DFlash2 draft failed: " + err);
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
}

bool Qwen4::can_draft_extend() const {
    return df2_ != nullptr && !dmtp_ && df2_->chain_supported() && !next_ && !split_ && opt_.batch == 0 &&
           ro_verify_supported() && can_burst_window() && dflash2_draw_context().temperature <= 0.0f;
}

int Qwen4::draft_extend(int32_t anchor2, int offset, int32_t* toks, float* probs) {
    if (!can_draft_extend() || !toks || !probs) return 0;
    const int B = df2_->block_size();
    if (offset != B - 1 || df2_->max_drafts() != B - 1) return 0;
    const int64_t pos_blk2 = pos_ + (int64_t) offset;
    if (pos_blk2 + B > opt_.max_context) return 0;
    if (!df2_->config().use_sliding_window && pos_blk2 + B > DFlash2Drafter::kRing) return 0;
    std::string err;
    if (!df2_->draft_chain(pos_blk2, anchor2, toks, probs, err)) return 0;
    return B - 1;
}

void Qwen4::output_rows(int first, int rows, float* h) {
    gr_read(out_hc_, r_ + (size_t) first * (size_t) hc_dim_, h, nullptr, nullptr, rows);
    if (dmtp_ && dmtp_l39_slot_ >= 0 && dmtp_ring_dirty_ && !in_read_ && !dmtp_in_replay_ && first == 0) {
        dmtp_record_prompt_tap(h, dmtp_l39_slot_, pos_, rows);
    }
    if (dmtp_ && dmtp_in_window_out_) {
        dmtp_in_window_out_ = false;
        if (dmtp_l39_slot_ >= 0 && first == 0 && rows == dmtp_win_n_ && !in_read_ && !dmtp_in_replay_ &&
            !dmtp_ring_dirty_ && rows >= 1 && rows <= DmtpDrafter::kMaxWindowRows) {
            const int nt = dmtp_->n_taps();
            float* dst = dmtp_->landing() + (size_t) dmtp_l39_slot_ * (size_t) n_embd_;
            DmtpDrafter::tap_copy_rows(h, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, rows, st_);
            if (dmtp_early_commit_ && !win_tree_verify_) {
                ck(cudaEventRecord((cudaEvent_t) ev_dmtp_tap_, cs(st_)), "ev_dmtp_tap");
                std::string err;
                if (dmtp_->commit_after(ev_dmtp_tap_, dmtp_->landing(), rows, dmtp_win_pos0_, err)) {
                    dmtp_early_pos0_ = dmtp_win_pos0_;
                    dmtp_early_n_ = rows;
                } else {
                    dmtp_early_n_ = 0;
                }
            }
        }
    }
}

// ---- MoE Routing & Shared Expert (same math as Qwen3.5) ----

void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

void Qwen4::slots_moved() {
    const bool want_dec = opt_.cache_bias > 0.f;
    const bool want_pf = opt_.prefill_cache_bias > 0.f;
    if (!want_dec && !want_pf) return;
    const size_t ne = (size_t) n_expert_;
    const size_t total = layers_.size() * ne;
    if (total == 0) return;
    std::vector<float> b_dec, b_pf;
    if (want_dec) {
        b_dec.assign(total, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b_dec[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = (float*) dmalloc(b_dec.size() * sizeof(float), "scratch");
        h2d(cache_b_, b_dec.data(), b_dec.size() * sizeof(float));
    }
    if (want_pf) {
        b_pf.assign(total, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b_pf[il * ne + e] = opt_.prefill_cache_bias;
        }
        if (!prefill_cache_b_) prefill_cache_b_ = (float*) dmalloc(b_pf.size() * sizeof(float), "scratch");
        h2d(prefill_cache_b_, b_pf.data(), b_pf.size() * sizeof(float));
    }
    sync_st("cache bias");
}

bool Qwen4::route_card(int il, int n, int32_t* ids, float* w) {
    const bool is_batched = il >= 0 && (size_t) il < layers_.size() && batched(layers_[(size_t) il], n);
    if (!is_batched && consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
        route_rows_consensus(rl_, d_slots_ + (size_t) il * n_expert_, n_expert_, n_used_, n, 1.f,
                             opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true, 0.f, ids, w, st_);
        return true;
    }
    if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && !is_batched && n < kStageRows) {
        route_rows_card(n, kGateSoftmaxLogitAdd, 1.f, cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f, ids, w,
                        opt_.cache_bias_from_rank);
        return true;
    }
    if (is_batched && prefill_bias_active(n) && prefill_cache_b_) {
        route_rows_card(n, kGateSoftmaxLogitAdd, 1.f, prefill_cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f,
                        ids, w);
        return true;
    }
    route_rows_card(n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w);
    return true;
}

bool Qwen4::fuse_sh_gate(const Layer& L, int il, int n) const {
#if defined(STRATA_GPU_METAL)
    if (!moe_sum_later(n) || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && (g.type == kTypeF32 || g.type == kTypeBF16) && s.type == kTypeF32 &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#else
    if (ahead_slots_ > 0 || n >= kStageRows || il < 0 || il >= (int) blocks_.size()) return false;
    const Dev& g = L.gate_inp;
    const Dev& s = blocks_[(size_t) il].sh_gate_inp;
    return g.p && s.p && g.type == s.type && (g.type == kTypeF32 || g.type == kTypeBF16) &&
           g.n_in == s.n_in && g.scale == 1.0f && s.scale == 1.0f;
#endif
}

void Qwen4::router_scores(const Layer& L, int n) {
    const int il = (int) (&L - layers_.data());
    if (fuse_sh_gate(L, il, n)) {
#if defined(STRATA_GPU_METAL)
        q4_router_plus_shgate(L.gate_inp.p, L.gate_inp.type == kTypeBF16, fp(blocks_[(size_t) il].sh_gate_inp),
                              xn_, rl_, sg_, n_embd_, n_expert_, n, st_);
#else
        lin_pair(L.gate_inp, blocks_[(size_t) il].sh_gate_inp, xn_, rl_, sg_, n, xq_);
#endif
        return;
    }
    Engine::router_scores(L, n);
}

#if defined(STRATA_GPU_METAL)
bool Qwen4::allow_planar_q8_tensor(const std::string& name) const {
    // Only dense trunk projection matrices consumed by native_mmvq / native_mmvq_many / Mmq::mul.
    // Explicitly excludes hc_* (GR fused kernels), output.weight (DFlash2/mmvq_indexed), blk.40 MTP,
    // and sh_gate/sh_up when PARALLEL_WAVES=1 reuses native_mmvq_ids_gu_swiglu_q8.
    if (name.find("blk.40.") != std::string::npos) return false;
    if (name.find("hc_") != std::string::npos) return false;
    if (name == "output.weight" || name == "token_embd.weight") return false;
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
    };
    if (ends_with("attn_qkv_gate.weight") || ends_with("attn_qkv.weight") || ends_with("attn_gate.weight") ||
        ends_with("ssm_beta_alpha.weight") || ends_with("ssm_alpha.weight") || ends_with("ssm_beta.weight") ||
        ends_with("ssm_out.weight") || ends_with("attn_q.weight") || ends_with("attn_k.weight") ||
        ends_with("attn_v.weight") || ends_with("attn_output.weight") || ends_with("ffn_down_shexp.weight")) {
        return true;
    }
    if (!q4_metal_parallel_waves_enabled() &&
        (ends_with("ffn_gate_shexp.weight") || ends_with("ffn_up_shexp.weight"))) {
        return true;
    }
    return false;
}

bool Qwen4::can_sh_gu_swiglu_q8(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize) return false;
    if (n < 1 || n >= kStageRows || !xq_ || !sh_q8_ || !d_sh_tables_ || !d_sh_zero_ids_) return false;
    // Require >= 64 TGs (e.g. n >= 4 for n_ff_shexp=512) so 1-entry k1_gu_swiglu_q8 never starves 64-core M5 Ultra
    // (16 TGs at n=1 measured 108 GB/s vs 647 GB/s for 1024-TG lin_pair fast1).
    if ((n_ff_shexp_ % 32) != 0 || (n_embd_ % 32) != 0 || (n * (n_ff_shexp_ / 32)) < 64) return false;
    if (!L.sh_gate.p || !L.sh_up.p || L.sh_gate.type != L.sh_up.type) return false;
    // Ungrouped k1_gu_swiglu_q8 with 1 shared expert re-reads sh_gate/sh_up weights n times (8x DRAM traffic at n=8!).
    // For Q8_0 multi-row (n >= 2), lin_pair() uses poly_mulr2_q8_0_k4r8 reading weights ONCE across all n rows.
    if (n >= 2 && L.sh_gate.type == 8u) return false;
    if (L.sh_gate.scale != 1.0f || L.sh_up.scale != 1.0f) return false;
    if (!L.sh_down.p || L.sh_down.type == kTypeF32 || L.sh_down.type == kTypeBF16 || L.sh_down.scale != 1.0f)
        return false;
    if (!dense_ || dense_bytes_ == 0) return false;
    const uintptr_t base = reinterpret_cast<uintptr_t>(dense_);
    const uintptr_t end = base + dense_bytes_;
    const uintptr_t gp = reinterpret_cast<uintptr_t>(L.sh_gate.p);
    const uintptr_t up = reinterpret_cast<uintptr_t>(L.sh_up.p);
    if (gp < base || gp >= end || up <= gp || up >= end) return false;
    if (L.sh_gate.type != 8u && (n_embd_ % 256) != 0) return false;
    if (std::isfinite(clamp_shexp_[(size_t) il]) && clamp_shexp_[(size_t) il] > 0.f) return false;
    if (metal_planar_q8_registry_active() &&
        (metal_planar_q8_is_registered(L.sh_gate.p) || metal_planar_q8_is_registered(L.sh_up.p))) {
        return false;
    }
    return native_mmvq_ids_gu_swiglu_q8_supported((int) L.sh_gate.type);
}

bool Qwen4::can_sh_lin_pair_wave(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize) return false;
    if (n < 1 || n >= kStageRows || !xq_ || !sh_q8_) return false;
    if (!L.sh_gate.p || !L.sh_up.p || !L.sh_down.p) return false;
    if (L.sh_gate.scale != 1.0f || L.sh_up.scale != 1.0f || L.sh_down.scale != 1.0f) return false;
    if (L.sh_down.type == kTypeF32 || L.sh_down.type == kTypeBF16 || (n_ff_shexp_ % 32) != 0) return false;
    if (std::isfinite(clamp_shexp_[(size_t) il]) && clamp_shexp_[(size_t) il] > 0.f) return false;
    return true;
}

bool Qwen4::launch_sh_gu_swiglu_q8(const Layer& L, int il, int n) {
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_);
    const size_t up_off = (size_t) (reinterpret_cast<uintptr_t>(L.sh_up.p) - reinterpret_cast<uintptr_t>(L.sh_gate.p));
    const MmvqIdsGuSwiglu gu{d_sh_tables_ + il, d_sh_zero_ids_, 0, up_off, xq_, xq_row, 1,
                                      sh_q8_, nullptr, false};
    return native_mmvq_ids_gu_swiglu_q8((int) L.sh_gate.type, gu, n, n_embd_, n_ff_shexp_, st_);
}

bool Qwen4::can_moe_parallel_wave(const Layer& L, int il, int n) const {
    if (!q4_metal_parallel_waves_enabled() || !opt_.metal_optimize || !L.moe) return false;
    if (!whole_rec_ || bell_ || !all_cached() || prefetch_k_ > 0 || L.card != 1) return false;
    if (opt_.gpu_route_top > 0 || opt_.gpu_skip_weight > 0.f) return false;
    if (n < 1 || n >= kStageRows || L.gate_inp.scale != 1.0f) return false;
    if (!can_sh_gu_swiglu_q8(L, il, n) && !can_sh_lin_pair_wave(L, il, n)) return false;
    if (!kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        return false;
    }
    return true;
}

bool Qwen4::moe_parallel_wave(Layer& L, int il, int n) {
    const int sh_mode = std::exchange(sh_gu_mode_, 0);
    if (sh_mode == 0 || !can_moe_parallel_wave(L, il, n)) return false;

    const int rr = n * n_used_;
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(n_embd_), ff = (size_t) n_ff_exp_;
    const bool defer_sum = moe_sum_later(n);
    float* const sh_dst = defer_sum ? sh_fo_ : fo_;

    // Wave 2 (ParallelScope): hide route_card (1 TG) behind sh_down (mode 1) or sh_swiglu_q8 (mode 2).
    bool sh_down_done = false;
    {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), true);
        if (!route_card(il, n, d_ids_, d_wts_)) {
            L.card = 0;
            return false;
        }
        if (sh_mode == 1) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else {
            kernels::native_swiglu_quantize_q8_1(g_, u_, sh_q8_, n_ff_shexp_, n, st_);
        }
    }

    const int max_grp = metal_detail::metal_dedup_max_count();
    void* const grp = (n > 2 && rr <= max_grp && d_grp_) ? d_grp_ : nullptr;
    bool sh_gate_done = defer_sum;   // defer_sum: sg_ already computed by q4_router_plus_shgate; multiply deferred
    if (grp) {
        const bool par_grp = !sh_down_done || !sh_gate_done;
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_grp);
        kernels::native_mmvq_ids_group(d_ids_, rr, grp, st_);
        if (!sh_down_done) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }

    // Wave 3: routed gate+up(+SwiGLU+Q8_1), overlapping sh_down (mode 2) or q4_shexp_gate_mul (mode 1, FE=0).
    bool fused_q8 = false;
    const bool can_routed_gu_q8 = opt_.metal_optimize && !L.mixed() && !(situ_beta_ > 0.f) && !gelu_ &&
                                  (!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                                  L.h_s_gate.empty() && L.h_s_up.empty() && (n_ff_exp_ % 32 == 0) &&
                                  native_mmvq_ids_gu_swiglu_q8_supported((int) L.gu_type);
    if (can_routed_gu_q8) {
        const bool par_w3 = !sh_down_done || !sh_gate_done;
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_w3);
        const MmvqIdsGuSwiglu gu{table, d_ids_, 0, L.gu_bytes, xq_, xq_row, n_used_,
                                          q8_, grp, grp != nullptr};
        fused_q8 = native_mmvq_ids_gu_swiglu_q8((int) L.gu_type, gu, rr, n_embd_, n_ff_exp_, st_);
        if (!sh_down_done) {
            lin(L.sh_down, h_, sh_dst, n, sh_q8_);
            sh_down_done = true;
        } else if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }
    if (!fused_q8) {
        {
            const bool par_w3 = !sh_down_done || !sh_gate_done;
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), par_w3);
            const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, 2 * ff, lane_slots_, grp,
                                           grp != nullptr};
            kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, n_embd_, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_, st_);
            if (L.mixed()) {
                const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff,
                                          lane_slots_, grp, grp != nullptr};
                kernels::native_mmvq_ids((int) L.u_type, up, rr, n_embd_, n_ff_exp_, st_);
            }
            if (!sh_down_done) {
                lin(L.sh_down, h_, sh_dst, n, sh_q8_);
                sh_down_done = true;
            } else if (!sh_gate_done) {
                q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
                sh_gate_done = true;
            }
        }
        const ExpertScales es = expert_scales(L, d_ids_);
        if (situ_beta_ > 0.f) {
            situ_rows(g_, nullptr, n_ff_exp_, rr, situ_beta_, situ_lb_, st_, q8_, &es);
            fused_q8 = true;
        } else if (gelu_) {
            geglu_rows(g_, h_, n_ff_exp_, rr, st_, &es);
        } else if ((!std::isfinite(clamp_exp_[(size_t) il]) || clamp_exp_[(size_t) il] <= 0.f) &&
                   L.h_s_gate.empty() && L.h_s_up.empty() && (n_ff_exp_ % 32 == 0)) {
            swiglu_rows_quantize_q8_1(g_, q8_, n_ff_exp_, rr, st_);
            fused_q8 = true;
        } else {
            swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_, &es);
        }
    }

    // Wave 4: routed down projection (+ concurrent q4_shexp_gate_mul if sh_down finished in Wave 3 with FE=0).
    moe_left_scale_ = defer_sum && !L.h_s_down.empty() ? fp(L.s_down) : nullptr;
    if (!L.h_s_down.empty() && !moe_left_scale_) expert_weights(d_wts_, fp(L.s_down), d_ids_, rr, st_);
    if (!fused_q8) kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);
    {
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(st_), !sh_gate_done);
        const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, kernels::native_q8_1_bytes(n_ff_exp_), 1, d_,
                                    (size_t) n_embd_, lane_slots_, grp, grp != nullptr};
        kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, n_embd_, st_);
        if (!sh_gate_done) {
            q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
            sh_gate_done = true;
        }
    }
    if (defer_sum) moe_left_ = true;
    else moe_sum(d_, d_wts_, fo_, n_embd_, n_used_, n, st_);
    return true;
}
#endif

void Qwen4::moe_shared(const Layer& L, int il, int n) {
#if !defined(STRATA_GPU_METAL)
    const bool q_down = mat_uses_q8_1(L.sh_down, n) && (n_ff_shexp_ % 32 == 0);
#if !defined(STRATA_GPU_SYCL)
    // Wave 2 Invention #2: Fused Gate+Up q8_planes INT8 TC + SwiGLU + clamp + Q8_1 single launch
    // (eliminates 40x/round g_/u_ HBM round-trips and q4_swiglu_clamp_q8_1 launches).
    static const int shexp_fused_mode = [] {
        const char* v = std::getenv("STRATA_POLY_SHEXP_FUSED");
        if (v && *v) return std::atoi(v);
        return 1;  // 0=off, 1=default (ncols 4..16), 2=all ncols 1..16
    }();
    const bool can_shexp_fused =
        shexp_fused_mode > 0 && q_down && xq_ && q8_ &&
        L.sh_gate.p && L.sh_up.p &&
        L.sh_gate.type == prefill_q8::kTypeQ8Planes && L.sh_up.type == prefill_q8::kTypeQ8Planes &&
        L.sh_gate.n_in == n_embd_ && L.sh_up.n_in == n_embd_ &&
        L.sh_gate.n_out == n_ff_shexp_ && L.sh_up.n_out == n_ff_shexp_ &&
        n >= (shexp_fused_mode >= 2 ? 1 : 4) && n <= 16;
    if (can_shexp_fused &&
        prefill_q8::mmvq_swiglu_q8_1(L.sh_gate.p, L.sh_gate.scale, L.sh_up.p, L.sh_up.scale,
                                     xq_, q8_, n_embd_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_)) {
        lin(L.sh_down, h_, fo_, n, q8_);
        if (!fuse_sh_gate(L, il, n)) lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
        if (!moe_sum_later(n)) mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
        return;
    }
#endif
    const Dev* ws[2] = {&L.sh_gate, &L.sh_up};
    float* ys[2] = {g_, u_};
    if (!lin_mixed(ws, ys, 2, n)) lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
    if (q_down) {
        q4_swiglu_clamp_q8_1(g_, u_, q8_, n_ff_shexp_, n, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n, q8_);
    } else {
        swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
        lin(L.sh_down, h_, fo_, n);
    }
    if (!fuse_sh_gate(L, il, n)) lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    if (!moe_sum_later(n)) mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
#else
    const bool defer_sum = moe_sum_later(n);
    float* const sh_dst = defer_sum ? sh_fo_ : fo_;
    if (can_sh_gu_swiglu_q8(L, il, n) && launch_sh_gu_swiglu_q8(L, il, n)) {
        lin(L.sh_down, h_, sh_dst, n, sh_q8_);
    } else {
        lin_pair(L.sh_gate, L.sh_up, xn_, g_, u_, n, xq_);
        const bool q_down = (!std::isfinite(clamp_shexp_[(size_t) il]) || clamp_shexp_[(size_t) il] <= 0.f) &&
                            n < kStageRows && L.sh_down.p &&
                            L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 && (n_ff_shexp_ % 32 == 0);
        if (q_down) {
            kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff_shexp_, n, st_);
            lin(L.sh_down, h_, sh_dst, n, q8_);
        } else {
            const bool sh_takes_half =
                metal_gdn_strided_enabled() && !recording_ && !in_step_ && n >= kStageRows && mqx_ != nullptr &&
                mm_rows_active(n_ff_shexp_) &&
                (size_t) n * (size_t) n_ff_shexp_ * sizeof(uint16_t) <= mqx_bytes_ &&
                L.sh_down.p != nullptr && L.sh_down.type != kTypeF32 && L.sh_down.type != kTypeBF16 &&
                mmq_ && Mmq::fits((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in) &&
                !(half_sum_guard_ && Mmq::half_sums((int) L.sh_down.type)) &&
                !prompt_lent_ && !work_lent_;
            if (sh_takes_half) {
                drop_held_x();
                swiglu_clamp_half(g_, u_, mqx_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
                lin_half(L.sh_down, h_, sh_dst, n, mqx_);
            } else {
                swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
                lin(L.sh_down, h_, sh_dst, n);
            }
        }
    }
    if (!defer_sum) {
        q4_shexp_gate_mul(fp(blocks_[(size_t) il].sh_gate_inp), xn_, fo_, n_embd_, n, st_);
    }
#endif
}

// ---- 4-Stream MTP Draft Block (blk.40) ----

void Qwen4::draft_input_q4(const int32_t* tokens, int64_t row, const float* h, int n, bool synced_metal) {
    const size_t e = (size_t) n_embd_;
#if defined(STRATA_GPU_METAL)
    bool used_gpu_embed = false;
    if (d_tok_embd_ && d_tok_ids_) {
        bool ok = true;
        for (int t = 0; t < n; ++t) {
            if (image_at(row + t)) {
                ok = false;
                break;
            }
            if (tokens[t] < 0 || tokens[t] >= n_vocab_)
                throw std::runtime_error("a token id is outside the vocabulary");
        }
        if (ok) {
            int32_t* direct_tid =
                (synced_metal && n < kStageRows) ? static_cast<int32_t*>(gpu::host_view(d_tok_ids_)) : nullptr;
            if (direct_tid) {
                std::memcpy(direct_tid, tokens, (size_t) n * sizeof(int32_t));
            } else {
                if (!ev_hr_) {
                    cudaEvent_t ev = nullptr;
                    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                    ev_hr_ = ev;
                } else {
                    ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
                }
                std::memcpy(h_tok_ids_, tokens, (size_t) n * sizeof(int32_t));
                if (n < kStageRows) copy2(h_tok_ids_, d_tok_ids_, n, nullptr, nullptr, 0, st_);
                else ck(cudaMemcpyAsync(d_tok_ids_, h_tok_ids_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice,
                                        cs(st_)),
                        "token ids");
                ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
            }
            q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_, n_embd_, 1, n,
                            1.0f, st_);
            used_gpu_embed = true;
        }
    }
    if (!used_gpu_embed) {
    float* direct_cur = (synced_metal && n < kStageRows) ? static_cast<float*>(gpu::host_view(cur_)) : nullptr;
#else
    (void) synced_metal;
    float* direct_cur = nullptr;
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (mega_graph_ && d_tok_embd_ && d_tok_one_ && h_tok_one_ && n == 1 && !image_at(row)) {
        if (tokens[0] < 0 || tokens[0] >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
        *h_tok_one_ = tokens[0];
        ck(cudaMemcpyAsync(d_tok_one_, h_tok_one_, sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "mega tok_one");
        DmtpDrafter::gather_embed_rows(d_tok_embd_, tok_type_, n_vocab_, d_tok_one_, 1, n_embd_, cur_, st_);
    } else
#endif
    if (direct_cur) {
        for (int t = 0; t < n; ++t) input(tokens[t], row + t, direct_cur + (size_t) t * e);
    } else {
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
        }
        const size_t half_hr_rows = ((size_t) rows_ * (size_t) streams()) / 2;
        if (ev_hr_alt_ && (size_t) n > half_hr_rows) {
            ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
        }
        const auto one = [&](int t) { input(tokens[t], row + t, h_r_ + (size_t) t * e); };
        if (n >= 64 && workers_) {
            for (int t = 0; t < n; ++t)
                if ((tokens[t] < 0 || tokens[t] >= n_vocab_) && !image_at(row + t))
                    throw std::runtime_error("a token id is outside the vocabulary");
            workers_->run(n, one);
        } else {
            for (int t = 0; t < n; ++t) one(t);
        }
        if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
        else ck(cudaMemcpyAsync(cur_, h_r_, (size_t) n * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
        if ((size_t) n > half_hr_rows) hr_slot_ = 0;
    }
#if defined(STRATA_GPU_METAL)
    }
#endif

    // gr_xn_ is sized >= max(buf_rows_, 2) * hc_dim_, holding n * hc_ rows of 2*n_embd_ floats when n <= max(1, buf_rows_/2).
    // lin() enters the prompt MMQ path whenever rows >= kStageRows, which requires prompt/work buffers not to be lent
    // to the expert cache. When prompt_lent_ || work_lent_ (e.g. a prompt of < kStageRows tokens or keep() on an 8-16 GB
    // card), keep each lin() call strictly below kStageRows (chunked by <= 8, matching native_mmvq's 8-row tile).
    q4_mtp_eh_concat(cur_, h, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, n, rms_eps_, st_);
    const int total_s = n * hc_;
    const int max_lin_rows = std::min(rows_, buf_rows_);
    if (total_s <= max_lin_rows && !(prompt_lent_ || work_lent_)) {
        lin(d_proj_, gr_xn_, r_, total_s);
    } else {
        const int chunk = std::max(1, std::min({8, kStageRows - 1, max_lin_rows}));
        for (int s = 0; s < total_s; s += chunk) {
            const int ms = std::min(chunk, total_s - s);
            lin(d_proj_, gr_xn_ + (size_t) s * (size_t) (2 * n_embd_), r_ + (size_t) s * e, ms);
        }
    }
    gr_read(blocks_[(size_t) n_layer_].hc_attn, r_, xn_, xq_, gr_inj_attn_, n);
}

void Qwen4::block_attend(int64_t pos, int n) {
    attn(blocks_[(size_t) n_layer_], slots_[(size_t) n_layer_], n_layer_, pos, n);
}

void Qwen4::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    CacheSlot& S = slots_[(size_t) n_layer_];
    if (B.idx_block > 0 && !basinkv_on()) {
        lin(B.idx_k_proj, xn_, idx_kraw_, n);
        idx_store_pool(B, S, pos, n);
    }
    attn_store(B, S, pos, n);
}

void Qwen4::on_zero_draft_gap(int64_t from, int64_t to) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!kv_rs_ || !draft_) return;
    const size_t width = (size_t) n_kv_ * head_dim_;
    const size_t c_bytes = 2 * width;
    const size_t s_pitch = kv_rs_ / 32 * sizeof(uint16_t);
    const size_t s_bytes = 2 * (width / 32) * sizeof(uint16_t);
    for (const CacheSlot& S : slots_) {
        if (S.il != n_layer_ || !runs(S.il) || blocks_[(size_t) S.il].gdn || !S.k_codes || !S.k_scales) continue;
#if defined(STRATA_GPU_SYCL)
        for (int64_t p = from; p < to; ++p) {
            zero_vram(S.k_codes + (size_t) p * kv_rs_, c_bytes);
            zero_vram((uint8_t*) S.k_scales + (size_t) p * s_pitch, s_bytes);
        }
#else
        const size_t rows = (size_t) (to - from);
        ck(cudaMemset2DAsync(S.k_codes + (size_t) from * kv_rs_, kv_rs_, 0, c_bytes, rows, cs(st_)), "zero draft gap");
        ck(cudaMemset2DAsync((uint8_t*) S.k_scales + (size_t) from * s_pitch, s_pitch, 0, s_bytes, rows, cs(st_)),
           "zero draft gap");
#endif
    }
#else
    (void) from;
    (void) to;
#endif
}

void Qwen4::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t dh = (size_t) hc_dim_;
    if (draft_pos_ < pos_) {
        zero_draft_gap(draft_pos_, pos_ + n);
    } else if (block_layer_ && first < n) {
        const int step_cap = std::max(1, std::min(buf_rows_ / 2, std::max(1, std::min(rows_, buf_rows_) / hc_)));
        for (int at = first; at < n; at += step_cap) {
            const int m = std::min(step_cap, n - at);
            draft_input_q4(tokens + at, pos_ + at, hn_ + (size_t) at * dh, m);
            block_rows(pos_ + at, m);
        }
    }
    copy2(hn_ + (size_t) n * dh, hn_, hc_dim_, nullptr, nullptr, 0, st_);
    draft_pos_ = pos_ + n;
    ahead_pos_ = -1;
}

#if !defined(STRATA_GPU_METAL)
void Qwen4::curated_head(float* logits, int rows) {
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906)
    if (!mtp_head_sub_) {
        q4_draft_head_indexed_gemv(output_.p, output_.type, mtp_dvocab_, xn_, xq_, logits, n_embd_,
                                   mtp_head_rows_, rows, st_);
        if (output_.scale != 1.0f) axpy(logits, output_.scale, logits, rows * mtp_head_rows_, false, st_);
        return;
    }
#endif
    Dev head = output_;
    head.p = mtp_head_sub_;
    head.n_out = mtp_head_rows_;
    lin(head, xn_, logits, rows, xq_);
}
#endif

void Qwen4::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + hc_dim_;
#if !defined(STRATA_GPU_METAL)
    mtp_draw_slot_ = i;
#endif
    ple_read_ahead(token, pos_ + i);   // the next window's rows of this token, read while the guesses are drafted
    draft_input_q4(&token, pos_ + i, i == 0 ? hn_ : own, 1, /*synced_metal=*/true);
    block_attend(pos_ + i, 1);
    gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
    moe_router(L, 1);
#if defined(STRATA_GPU_METAL)
    const bool draft_bell = !all_cached() && bell_on(1) && card_moe(1) && L.card != 0 &&
                            metal_bell_slots_ >= 1 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
    const bool draft_card = (all_cached() && card_moe(1) && L.card != 0 &&
                             kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                             kernels::native_mmvq_ids_supported((int) L.u_type) &&
                             kernels::native_mmvq_ids_supported((int) L.d_type)) || draft_bell;
    if (draft_bell) {
        bell_ = true;
        bell_defer_ = false;
        metal_bell_base_ = metal_bell::begin_pass(static_cast<gpu::Stream>(st_), 1);
        metal_bell_active_slots_ = 1;
        if (metal_bell_ring_layer(L, n_layer_, 1, 0, /*defer_cur=*/false)) {
            metal_bell_slot_ = 0;
            metal_bell_prev_slot_ = -1;
            draft_bell_pending_ = true;
            bell_counts_ |= true;
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            moe_card(L, n_layer_, 1);
            metal_bell_slot_ = -1;
            metal_bell_prev_slot_ = -1;
        } else {
            metal_bell_active_slots_ = 0;
            bell_ = false;
            draft_bell_pending_ = false;
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            if (moe(L, n_layer_, 1)) moe_add(1);
        }
    } else
#elif defined(STRATA_USE_HIP)
    const bool draft_card = all_cached() && card_moe(1) && L.card != 0 &&
                            std::all_of(L.slot.begin(), L.slot.end(), [](void* p) { return p != nullptr; }) &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
#else
    const bool draft_card = mega_graph_ && all_cached() && card_moe(1) && L.card != 0 &&
                            kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                            kernels::native_mmvq_ids_supported((int) L.u_type) &&
                            kernels::native_mmvq_ids_supported((int) L.d_type);
#endif
    {
        if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, n_layer_, 1);
        tok_ = nullptr;
        if (!(draft_card && moe_card(L, n_layer_, 1))) {
            if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (moe(L, n_layer_, 1)) moe_add(1);
        }
    }
    q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
    // Save raw 4-stream residual for next chained draft step (i + 1)
    copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
    // Final MTP head collapses 4 streams via nextn.hc_head_* then projects via shared output.weight
    gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
    if (dmtp_ && d_dmtp_h_mtp_) copy2(xn_, d_dmtp_h_mtp_, n_embd_, nullptr, nullptr, 0, st_);
#if !defined(STRATA_GPU_METAL)
    if (mtp_screen_active_) return;   // pick_guess() scores & samples directly via shared 2-bit DraftHeadScreen
#endif
    if (head2_) return;   // pick_guess() scores the rows from xn_
#if !defined(STRATA_GPU_METAL)
    if (mtp_head_q4_) {
        q4_draft_head_gemv(mtp_head_q4_, xn_, mtp_head_q4_act_, logits_, n_embd_, mtp_head_rows_, 1, output_.scale, st_);
        finish_logits(logits_, 1);
        mtp_logits_rows_ = mtp_head_rows_;
        return;
    }
    if (mtp_dvocab_) {
        curated_head(logits_, 1);
        finish_logits(logits_, 1);
        mtp_logits_rows_ = mtp_head_rows_;
        return;
    }
#endif
#if defined(STRATA_GPU_METAL)
    if (mtp_dvocab_) {   // pick_guess() maps the result back to tokens
        draft_head_indexed(1, logits_);
        return;
    }
#endif
    Dev head = output_;
    head.n_out = Engine::draft_rows();
    lin(head, xn_, logits_, 1, xq_);
    finish_logits(logits_, 1);
#if !defined(STRATA_GPU_METAL)
    mtp_logits_rows_ = head.n_out;
#endif
}

#if defined(STRATA_GPU_METAL)
void Qwen4::draft_head_indexed(int m, float* logits) {
    // xq_ holds xn_'s q8_1 rows from gr_read(); output_'s rows picked by mtp_dvocab_, 8 rows a launch
    const size_t token = kernels::native_q8_1_bytes(output_.n_in);
    for (int at = 0; at < m; at += 8)
        mmvq_rows_indexed((int) output_.type, output_.p, mtp_dvocab_, (const uint8_t*) xq_ + (size_t) at * token,
                          logits + (size_t) at * mtp_head_rows_, output_.n_in, mtp_head_rows_, std::min(8, m - at), st_);
    if (output_.scale != 1.0f) axpy(logits, output_.scale, logits, m * mtp_head_rows_, false, st_);
    finish_logits(logits, m);
}
#endif

bool Qwen4::try_mtp_chain_draft(int32_t token, int i, float* prob, int32_t* out_tok) {
#if !defined(STRATA_GPU_METAL)
    (void) token;
    (void) i;
    (void) prob;
    (void) out_tok;
    return false;
#else
    if (!metal_mtp_chain_enabled() || !draft_ || block_guess_ || !all_cached() || bell_ || !opt_.graphs ||
        !d_tok_embd_ || basinkv_on() || kv_ring() > 0 || opt_.dump || prompt_scratch_ || head2_ || mtp_dvocab_ ||
        !d_mtp_tok_ || !d_mtp_block_ || !d_mtp_at_ || !h_block_ || (prompt_lent_ || work_lent_)) {
        return false;
    }
    if (i > 0) {
        if (mtp_chain_pos_ == pos_ && mtp_chain_bound_ == bound_ && i < mtp_chain_n_ &&
            token == h_block_[i - 1].token) {
            *prob = h_block_[i].prob;
            *out_tok = h_block_[i].token;
            return true;
        }
        return false;
    }

    const int max_room = (int) std::min<int64_t>({(int64_t) metal_mtp_chain_k(), (int64_t) (opt_.window - 1),
                                                  opt_.max_context - pos_});
    if (max_room < 1 || max_room > 7) return false;
    // Every chained step must share the same attention room bucket (no power-of-2 boundary straddle).
    if (room_key(1) != room_key(max_room)) return false;
    for (int j = 0; j < max_room; ++j)
        if (image_at(pos_ + j)) return false;

    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    if (!L.moe || !card_moe(1) || L.card == 0 ||
        !kernels::native_mmvq_ids_supported((int) L.gu_type) ||
        !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type)) {
        return false;
    }
    auto* tok_hv = static_cast<int32_t*>(gpu::host_view(d_mtp_tok_));
    auto* blk_hv = static_cast<const Likeliest*>(gpu::host_view(d_mtp_block_));
    auto* at_hv = static_cast<long long*>(gpu::host_view(d_mtp_at_));
    if (!tok_hv || !blk_hv || !at_hv) return false;

    // Synchronize any preceding async draft_rows() work before mutating UMA staging buffers.
    ck(cudaStreamSynchronize(cs(st_)), "mtp chain prep");
    tok_hv[0] = token;
    for (int j = 0; j < max_room; ++j) {
        at_hv[2 * j] = pos_ + j;
        at_hv[2 * j + 1] = turn(pos_ + j);
    }

    const std::vector<int> key{bound_, max_room, head_key(n_layer_, 1), (int) snap_dtype_};
    auto it = mtp_chain_graphs_.find(key);
    void* g = it != mtp_chain_graphs_.end() ? it->second : nullptr;
    if (!g) {
        float* own = hn_ + hc_dim_;
        const int at_words = 2 * (int) (sizeof(long long) / 4);
        auto cap_work = [&] {
            struct RecGuard {
                bool& rec;
                bool& whole;
                bool& mtp;
                ~RecGuard() {
                    rec = false;
                    whole = false;
                    mtp = false;
                }
            } rg{recording_, whole_rec_, mtp_chain_rec_};
            recording_ = true;
            whole_rec_ = true;
            mtp_chain_rec_ = true;
            for (int j = 0; j < max_room; ++j) {
                copy2(d_mtp_at_ + 2 * j, at_, at_words, nullptr, nullptr, 0, st_);
                q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_mtp_tok_ + j, cur_, n_embd_,
                                1, 1, 1.0f, st_);
                q4_mtp_eh_concat(cur_, j == 0 ? hn_ : own, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, 1,
                                 rms_eps_, st_);
                lin(d_proj_, gr_xn_, r_, hc_);
                gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, 1);
                block_attend(pos_ + j, 1);
                gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, 1);
                moe_router(L, 1);
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                moe_card(L, n_layer_, 1);
                q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, 1, st_);
                copy2(r_, own, hc_dim_, nullptr, nullptr, 0, st_);
                gr_read(d_hc_head_, r_, xn_, xq_, nullptr, 1);
                Dev head = output_;
                head.n_out = Engine::draft_rows();
                lin(head, xn_, logits_, 1, xq_);
                finish_logits(logits_, 1);
                q4_mtp_pick(logits_, head.n_out, nullptr, d_mtp_tok_ + j + 1, d_mtp_block_ + j, st_);
            }
        };
        if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            bool cap_ok = true;
            try {
                cap_work();
            } catch (...) {
                cap_ok = false;
                cudaGraph_t bad = nullptr;
                (void) cudaStreamEndCapture(cs(st_), &bad);
                if (bad) cudaGraphDestroy(bad);
                throw;
            }
            cudaGraph_t graph = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(cs(st_), &graph);
            if (cap_ok && ce == cudaSuccess && graph) {
                cudaGraphExec_t exec = nullptr;
                if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec) {
                    g = exec;
                    mtp_chain_graphs_[key] = g;
                    recorded_ = true;
                } else {
                    (void) cudaGetLastError();
                }
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                (void) cudaGetLastError();
            }
        }
    }
    if (!g) return false;

    on_graph_launch();
    ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "mtp chain graph");
    ck(cudaStreamSynchronize(cs(st_)), "mtp chain");
    for (int j = 0; j < max_room; ++j) h_block_[j] = blk_hv[j];
    block_n_ = max_room;
    mtp_chain_n_ = max_room;
    mtp_chain_pos_ = pos_;
    mtp_chain_bound_ = bound_;
    ahead_pos_ = pos_;
    ahead_tok_ = token;
    *prob = h_block_[0].prob;
    *out_tok = h_block_[0].token;
    return true;
#endif
}

void Qwen4::draft_rows_of(const Row* rows, const int32_t* tokens, int n, Likeliest* out) {
    if (n <= 0) return;
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    CacheSlot& S = slots_[(size_t) n_layer_];
    const size_t e = (size_t) n_embd_;
    const size_t dh = (size_t) hc_dim_;
    const int step_cap = std::max(1, std::min({8, buf_rows_ / 2, std::max(1, std::min(rows_, buf_rows_) / hc_)}));
    const int home = bound_;
    struct RestoreBound {
        Qwen4& self;
        int home;
        ~RestoreBound() {
            if (self.bound_ != home) {
                try { self.hold(home); } catch (...) {}
            }
        }
    } restore_bound{*this, home};

    const size_t half_hr_rows = ((size_t) rows_ * (size_t) streams()) / 2;
    for (int at = 0, m = 0; at < n; at += m) {
        m = std::min(step_cap, n - at);
        if (m > 1 && at + m < n && rows[at + m - 1].seq == rows[at + m].seq) --m;
        const Row* chunk_rows = rows + at;
        const int32_t* chunk_toks = tokens + at;
        const float* chunk_h = step_h_ + (size_t) at * dh;

#if defined(STRATA_GPU_METAL)
        // Decide the GPU-embed path before choosing a ping-pong slot: it stages token ids through the single host
        // buffer h_tok_ids_, so it must not overlap a prior chunk still in flight and always takes slot 0.
        bool gpu_emb_ok = d_tok_embd_ != nullptr && d_tok_ids_ != nullptr && h_tok_ids_ != nullptr;
        if (gpu_emb_ok) {
            for (int i = 0; i < m; ++i) {
                hold(chunk_rows[i].seq);
                if (image_at(chunk_rows[i].pos)) {
                    gpu_emb_ok = false;
                    break;
                }
                if (chunk_toks[i] < 0 || chunk_toks[i] >= n_vocab_)
                    throw std::runtime_error("a token id is outside the vocabulary");
            }
        }
#else
        constexpr bool gpu_emb_ok = false;
#endif
        // Ping-pong between two disjoint halves of h_r_ and h_at_ so keep_step() -> draft_many() avoids
        // waiting on ev_hr_ for keep_step()'s K/V work before writing the next embeddings.
        const bool can_pp = !gpu_emb_ok && half_hr_rows >= (size_t) m && h_at_stride_ >= (size_t) m * 2;
        const int slot = can_pp ? (hr_slot_ & 1) : 0;
        hr_slot_ = can_pp ? (slot ^ 1) : 0;
        void*& ev_slot = (slot == 0) ? ev_hr_ : ev_hr_alt_;
        if (!ev_slot) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_slot = ev;
        } else {
            ck(cudaEventSynchronize((cudaEvent_t) ev_slot), "embed");
        }
        if (!can_pp && ev_hr_alt_) ck(cudaEventSynchronize((cudaEvent_t) ev_hr_alt_), "embed");
        float* hr_dst = h_r_ + (slot ? half_hr_rows * e : 0u);
        long long* hat_dst = h_at_ + (slot ? h_at_stride_ : 0u);

#if defined(STRATA_GPU_METAL)
        if (gpu_emb_ok) {
            for (int i = 0; i < m; ++i) {
                hold(chunk_rows[i].seq);
                hat_dst[2 * i] = chunk_rows[i].pos;
                hat_dst[2 * i + 1] = turn(chunk_rows[i].pos);
                h_tok_ids_[i] = chunk_toks[i];
            }
            copy2(hat_dst, at_, m * 2 * (int) (sizeof(long long) / 4), h_tok_ids_, d_tok_ids_, m, st_);
            ck(cudaEventRecord((cudaEvent_t) ev_slot, cs(st_)), "embed");

            const bool can_graph =
                metal_mtp_chain_enabled() && opt_.graphs && all_cached() && !bell_ && !basinkv_on() &&
                kv_ring() == 0 && !opt_.dump && !prompt_scratch_ && !head2_ && !mtp_dvocab_ &&
                at == 0 && m == n && (out == nullptr || out == h_guesses_) &&
                !(prompt_lent_ || work_lent_) && (m * hc_ <= kStageRows) && (m * hc_ <= rows_) &&
                (!out || (card_moe(m) && L.card != 0 &&
                          kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                          kernels::native_mmvq_ids_supported((int) L.u_type) &&
                          kernels::native_mmvq_ids_supported((int) L.d_type)));
            if (can_graph) {
                std::vector<int> gkey{out ? 1 : 0, m};
                for (int i = 0; i < m; ++i) {
                    hold(rows[i].seq);
                    gkey.push_back(rows[i].seq);
                    gkey.push_back(head_key(n_layer_, 1));
                }
                auto git = draft_rows_graphs_.find(gkey);
                void* g = git != draft_rows_graphs_.end() ? git->second : nullptr;
                if (!g) {
                    auto cap_work = [&] {
                        struct RecGuard {
                            bool& rec;
                            bool& whole;
                            bool& mtp;
                            const Row*& ro;
                            ~RecGuard() {
                                rec = false;
                                whole = false;
                                mtp = false;
                                ro = nullptr;
                            }
                        } rg{recording_, whole_rec_, mtp_chain_rec_, rows_of_};
                        recording_ = true;
                        whole_rec_ = true;
                        mtp_chain_rec_ = true;
                        q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_,
                                        n_embd_, 1, m, 1.0f, st_);
                        q4_mtp_eh_concat(cur_, step_h_, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, m,
                                         rms_eps_, st_);
                        lin(d_proj_, gr_xn_, r_, m * hc_);
                        gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, m);
                        rows_of_ = rows;
                        n_rows_of_ = m;
                        if (!out && !basinkv_on()) attn_rows(B, S, n_layer_, m, /*store_only=*/true);
                        else block_attend(rows[0].pos, m);
                        rows_of_ = nullptr;
                        if (out) {
                            gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, m);
                            moe_router(L, m);
                            moe_shared(L, n_layer_, m);
                            tok_ = nullptr;
                            moe_card(L, n_layer_, m);
                            q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, m, st_);
                            gr_read(d_hc_head_, r_, xn_, xq_, nullptr, m);
                            Dev head = output_;
                            head.n_out = Engine::draft_rows();
                            lin(head, xn_, wlogits_, m, xq_);
                            finish_logits(wlogits_, m);
                            likeliest_rows(wlogits_, head.n_out, m, out, st_);
                        }
                    };
                    if (cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        bool cap_ok = true;
                        try {
                            cap_work();
                        } catch (...) {
                            cap_ok = false;
                            cudaGraph_t bad = nullptr;
                            (void) cudaStreamEndCapture(cs(st_), &bad);
                            if (bad) cudaGraphDestroy(bad);
                            throw;
                        }
                        cudaGraph_t graph = nullptr;
                        const cudaError_t ce = cudaStreamEndCapture(cs(st_), &graph);
                        if (cap_ok && ce == cudaSuccess && graph) {
                            cudaGraphExec_t exec = nullptr;
                            if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && exec) {
                                g = exec;
                                draft_rows_graphs_[gkey] = g;
                                recorded_ = true;
                            } else {
                                (void) cudaGetLastError();
                            }
                            cudaGraphDestroy(graph);
                        } else {
                            if (graph) cudaGraphDestroy(graph);
                            (void) cudaGetLastError();
                        }
                    }
                }
                if (g) {
                    on_graph_launch();
                    ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "draft_rows_of graph");
                    return;
                }
            }
            q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, cur_, n_embd_, 1, m,
                            1.0f, st_);
        } else {
#endif
        for (int i = 0; i < m; ++i) {
            hold(chunk_rows[i].seq);
            hat_dst[2 * i] = chunk_rows[i].pos;
            hat_dst[2 * i + 1] = turn(chunk_rows[i].pos);
            input(chunk_toks[i], chunk_rows[i].pos, hr_dst + (size_t) i * e);
        }
        copy2(hat_dst, at_, m * 2 * (int) (sizeof(long long) / 4), hr_dst, cur_, m * n_embd_, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_slot, cs(st_)), "embed");
#if defined(STRATA_GPU_METAL)
        }
#endif

        q4_mtp_eh_concat(cur_, chunk_h, fp(d_enorm_), fp(d_hnorm_), gr_xn_, n_embd_, hc_, m, rms_eps_, st_);
        const int total_s = m * hc_;
        const int max_lin_rows = std::min(rows_, buf_rows_);
        if (total_s < kStageRows && total_s <= max_lin_rows && !(prompt_lent_ || work_lent_)) {
            lin(d_proj_, gr_xn_, r_, total_s);
        } else {
            const int sub = std::max(1, std::min({8, kStageRows - 1, max_lin_rows}));
            for (int s_off = 0; s_off < total_s; s_off += sub) {
                const int ms = std::min(sub, total_s - s_off);
                lin(d_proj_, gr_xn_ + (size_t) s_off * (size_t) (2 * n_embd_), r_ + (size_t) s_off * e, ms);
            }
        }
        gr_read(B.hc_attn, r_, xn_, xq_, gr_inj_attn_, m);

        {
            struct Clear {
                const Row*& p;
                ~Clear() { p = nullptr; }
            } clear{rows_of_};
            rows_of_ = chunk_rows;
            n_rows_of_ = m;
            if (!out) attn_rows(B, S, n_layer_, m, /*store_only=*/true);
            else block_attend(chunk_rows[0].pos, m);
        }
        if (!out) continue;

        gr_read_after_write(B.hc_ffn, r_, ao_, gr_inj_attn_, xn_, xq_, gr_inj_ffn_, m);
        moe_router(L, m);
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_HIP)
        const bool draft_card = all_cached() && card_moe(m) && L.card != 0 &&
                                std::all_of(L.slot.begin(), L.slot.end(), [](void* p) { return p != nullptr; }) &&
                                kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                kernels::native_mmvq_ids_supported((int) L.d_type);
#else
        const bool draft_card = false;
#endif
        if (!draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, n_layer_, m);
        tok_ = nullptr;
        if (!(draft_card && moe_card(L, n_layer_, m))) {
            if (draft_card) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (moe(L, n_layer_, m)) moe_add(m);
        }
        q4_gr_write(r_, fo_, gr_inj_ffn_, n_embd_, hc_, m, st_);
        gr_read(d_hc_head_, r_, xn_, xq_, nullptr, m);
#if !defined(STRATA_GPU_METAL)
        if (head2_) {
            q4_head2_pick_batch(head2_, output_.p, xn_, head2_rows_, m, head2_scratch_, out + at, st_);
            continue;
        }
#endif
#if !defined(STRATA_GPU_METAL)
        if (mtp_head_q4_) {
            q4_draft_head_gemv(mtp_head_q4_, xn_, mtp_head_q4_act_, wlogits_, n_embd_, mtp_head_rows_, m,
                               output_.scale, st_);
            finish_logits(wlogits_, m);
            if (mtp_dvocab_) {
                for (int r = 0; r < m; ++r) {
                    float* lg = wlogits_ + (size_t) r * (size_t) mtp_head_rows_;
                    q4_likeliest_remap(lg, mtp_head_rows_, mtp_dvocab_, out + at + r, st_);
                }
            } else {
                likeliest_rows(wlogits_, mtp_head_rows_, m, out + at, st_);
            }
            continue;
        }
        if (mtp_dvocab_) {
            curated_head(wlogits_, m);
            finish_logits(wlogits_, m);
            for (int r = 0; r < m; ++r) {
                float* lg = wlogits_ + (size_t) r * (size_t) mtp_head_rows_;
                q4_likeliest_remap(lg, mtp_head_rows_, mtp_dvocab_, out + at + r, st_);
            }
            continue;
        }
#endif
#if defined(STRATA_GPU_METAL)
        if (mtp_dvocab_) {
            draft_head_indexed(m, wlogits_);
            likeliest_rows(wlogits_, mtp_head_rows_, m, out + at, st_);
            likeliest_remap_ids(out + at, m, mtp_dvocab_, mtp_head_rows_, st_);
            continue;
        }
#endif
        Dev head = output_;
        head.n_out = Engine::draft_rows();
        lin(head, xn_, wlogits_, m, xq_);
        finish_logits(wlogits_, m);
        likeliest_rows(wlogits_, head.n_out, m, out + at, st_);
    }
}

// ---- State & Cache Serialization (Conversations / Checkpoints) ----

void Qwen4::save_run(int il, int64_t pos, uint8_t* dst) { save_slots(il, pass_of(il), pos, dst); }

void Qwen4::save_extra_only(uint8_t* dst) {
    if (extra_bytes_ == 0 || !dst) return;
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos_ >= s + 1) ? rg[(size_t) ((pos_ - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il) || B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) continue;
        uint8_t* edst = dst + S.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos_ % B.idx_block);
        std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
        for (int k = 0; k < tail; ++k) {
            const int64_t pt = pos_ - tail + k;
            const int slot = (int) (pt & (kIdxRawRing - 1));
            ck(cudaMemcpyAsync(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                               cudaMemcpyDeviceToHost, cs(st_)),
               "save extra idx raw tail");
        }
    }
}

void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) { save_slots(il, -1, pos, dst); }

void Qwen4::save_slots(int il, int pass, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.has_ple && B.ple_hist && pass <= 0) {
        const size_t ple_n = size_t(ple_hist_len_) * (size_t) hc_dim_;
        ck(cudaMemcpyAsync(dst + (size_t) (B.ple_hist - state_) * sizeof(float), B.ple_hist, ple_n * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)), "save ple_hist");
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        const auto& rg = ple_ring_[(size_t) bound_];
        for (int s = 0; s < n_prev; ++s)
            prev[s] = (pos >= s + 1) ? rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] : ple_eos_;
        std::memcpy(dst + state_n_ * sizeof(float) + ple_extra_off_, prev, (size_t) n_prev * sizeof(int32_t));
    }
    const int p0 = pass < 0 ? 0 : pass;
    const int p1 = (pass < 0 && loop_on() && il >= loop_core_start_ && il < loop_core_end_) ? loop_n_pass_ : (p0 + 1);
    for (int p = p0; p < p1; ++p) {
        const CacheSlot& S = slots_[(size_t) slot_of(il, p)];
        if (S.past) {
            const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
            ck(cudaMemcpyAsync(dst + (size_t) (S.past - state_) * sizeof(float), S.past, n * sizeof(float),
                               cudaMemcpyDeviceToHost, cs(st_)), "save gdn state");
        }
        if (!B.gdn && B.idx_block > 0 && S.idx_raw_ring) {
            uint8_t* edst = dst + state_n_ * sizeof(float) + S.extra_off;
            const size_t row_b = (size_t) idx_dim_ * sizeof(float);
            const int tail = (int) (pos % B.idx_block);
            std::memset(edst, 0, (size_t) (B.idx_block - 1) * row_b);
            for (int k = 0; k < tail; ++k) {
                const int64_t pt = pos - tail + k;
                const int slot = (int) (pt & (kIdxRawRing - 1));
                ck(cudaMemcpyAsync(edst + (size_t) k * row_b, S.idx_raw_ring + (size_t) slot * idx_dim_, row_b,
                                   cudaMemcpyDeviceToHost, cs(st_)), "save idx raw tail");
            }
        }
    }
}

void Qwen4::restore_extra_only(const uint8_t* src, int64_t pos) {
    if (has_ple_ && runs(ple_layer_)) {
        const int n_prev = ple_ngram_ - 1;
        int32_t prev[8];
        std::memcpy(prev, src + ple_extra_off_, (size_t) n_prev * sizeof(int32_t));
        auto& rg = ple_ring_[(size_t) bound_];
        rg.fill(ple_eos_);
        for (int s = 0; s < n_prev; ++s)
            if (pos >= s + 1) rg[(size_t) ((pos - (s + 1)) & (kPleRing - 1))] = prev[s];
    }
    bool copied = false;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!runs(S.il) || B.gdn || B.idx_block <= 0 || !S.idx_raw_ring) continue;
        const uint8_t* esrc = src + S.extra_off;
        const size_t row_b = (size_t) idx_dim_ * sizeof(float);
        const int tail = (int) (pos % B.idx_block);
        for (int k = 0; k < tail; ++k) {
            const int64_t p = pos - tail + k;
            const int slot = (int) (p & (kIdxRawRing - 1));
            h2d(S.idx_raw_ring + (size_t) slot * idx_dim_, esrc + (size_t) k * row_b, row_b);
            copied = true;
        }
    }
    if (copied) ck(cudaStreamSynchronize(cs(st_)), "load extra");
#if defined(STRATA_GPU_METAL)
    if (bound_ == mtp_chain_bound_) {
        mtp_chain_n_ = 0;
        mtp_chain_pos_ = -1;
        mtp_chain_bound_ = -1;
    }
#endif
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (df2_multi_on_) {
            if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                df2_->reset_slot(bound_);
                df2_slots_[(size_t) bound_] = Df2SlotState{};
                if (df2_landing_owner_ == bound_) df2_landing_owner_ = -1;
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else
#endif
        if (batch_df2_on_ && bound_ >= 0 && bound_ < df2_->num_slot_rings()) {
            clear_fused_draft();
            df2_->reset_slot(bound_);
            if ((size_t) bound_ < df2_slot_synced_pos_.size()) {
                df2_slot_synced_pos_[(size_t) bound_] = 0;
                df2_slot_warm_tokens_[(size_t) bound_] = 0;
            }
            if (df2_owner_seq_ == bound_) {
                df2_pending_pos0_ = 0;
                df2_pending_n_ = 0;
                df2_early_pos0_ = 0;
                df2_early_n_ = 0;
                df2_fused_pos0_ = 0;
                df2_fused_n_ = 0;
                df2_ring_dirty_ = false;
                df2_ring_start_ = -1;
                df2_ring_end_ = 0;
                df2_synced_pos_ = 0;
                df2_warm_tokens_ = 0;
            }
        } else if (!hybrid_df2_enabled() || df2_owner_seq_ == bound_ || df2_owner_seq_ < 0) {
            clear_fused_draft();
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_fused_pos0_ = 0;
            df2_fused_n_ = 0;
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
            df2_synced_pos_ = -1;
            df2_warm_tokens_ = 0;
        }
    }
    if (BasinKvPool* pool = basinkv_cur()) {
        pool->truncate_all((int32_t) pos, st_);
        return;
    }
    sync_hot_ring(pos);
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    restore_extra_only(src, pos);
    if (df2_) {
#if defined(STRATA_GPU_METAL)
        if (df2_multi_on_) {
            if (bound_ >= 0 && bound_ < (int) df2_slots_.size()) {
                df2_->reset_slot(bound_);
                df2_slots_[(size_t) bound_] = Df2SlotState{};
                if (df2_landing_owner_ == bound_) df2_landing_owner_ = -1;
            }
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        } else
#endif
        if (batch_df2_on_) {
            // restore_extra_only() already reset only bound_'s slot ring and owner state.
        } else {
            df2_->reset();
            df2_pending_pos0_ = 0;
            df2_pending_n_ = 0;
            df2_early_pos0_ = 0;
            df2_early_n_ = 0;
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    }
    if (dmtp_) {
        dmtp_->reset();
        dmtp_pending_pos0_ = 0;
        dmtp_pending_n_ = 0;
        dmtp_early_pos0_ = 0;
        dmtp_early_n_ = 0;
        dmtp_ring_dirty_ = false;
        dmtp_ring_start_ = -1;
        dmtp_ring_end_ = 0;
        dmtp_in_window_out_ = false;
        dmtp_last_anchor_ = -1;
        dmtp_last_offered_ = 0;
        dmtp_conf_adapt_.reset();
    }
}

void Qwen4::sync_hot_ring(int64_t pos) {
    const int ring = kv_ring();
    if (ring <= 0) return;
    // The ring is rebuilt for a state that was rewound (load_extra()) or a layout that changed: cells older than the ring may have been
    // rewritten since a block that holds them was cached.
    if (hostkv_on()) hk_clear_all();
    if (qsa_mc_hi_ > 0) qsa_mc_clear();
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "sync_hot_ring kv_stream");
    sync_st("sync_hot_ring");
    prefetched_il_ = -1;
    if (pos <= 0) return;
    cover(pos);
    const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
    const int kv_stride = n_kv_ * head_dim_;
    if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 || !B.h_k_nvfp4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy(B.k_nvfp4 + (size_t) p0 * row, B.h_k_nvfp4 + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring k_nvfp4");
                ck(cudaMemcpy(B.v_nvfp4 + (size_t) p0 * row, B.h_v_nvfp4 + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring v_nvfp4");
                r += m;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const int nb = kv_stride / 32;
        for (const CacheSlot& B : slots_) {
            if (!B.h_k_q4) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                const int chunk = std::min(m, q4_stage_srows_);
                // (on the engine's stream, in order with the dequantization of the chunk before: the stage is one buffer, and a
                // blocking copy does not wait for a non-blocking stream.  A ring of 4,096 rows is rebuilt in two chunks whenever the
                // position is not a multiple of it.)
                ck(cudaMemcpyAsync(q4_stage_k_, (const uint8_t*) B.h_k_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring k_q4");
                ck(cudaMemcpyAsync(q4_stage_v_, (const uint8_t*) B.h_v_q4 + (size_t) r * q4_row,
                                   (size_t) chunk * q4_row, cudaMemcpyHostToDevice, cs(st_)), "sync_hot_ring v_q4");
                dequant_q4_to_q8(q4_stage_k_, B.k_codes + (size_t) p0 * kv_stride, B.k_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                dequant_q4_to_q8(q4_stage_v_, B.v_codes + (size_t) p0 * kv_stride, B.v_scales + (size_t) p0 * nb,
                                 kv_stride, chunk, st_);
                r += chunk;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "sync_hot_ring unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes || !B.h_k_codes) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.k_codes + (size_t) p0 * crow, (const uint8_t*) B.h_k_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.k_scales + (size_t) p0 * srow, (const uint8_t*) B.h_k_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_codes + (size_t) p0 * crow, (const uint8_t*) B.h_v_codes + (size_t) r * crow,
                              (size_t) m * crow, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.v_scales + (size_t) p0 * srow, (const uint8_t*) B.h_v_scales + (size_t) r * srow,
                              (size_t) m * srow, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    } else {
        const size_t row = (size_t) kv_stride * sizeof(uint16_t);
        for (const CacheSlot& B : slots_) {
            if (!B.keys || !B.h_keys) continue;
            for (int64_t r = hot_lo; r < pos; ) {
                const int p0 = (int) (r % ring);
                const int m = (int) std::min<int64_t>(pos - r, ring - p0);
                ck(cudaMemcpy((uint8_t*) B.keys + (size_t) p0 * row, (const uint8_t*) B.h_keys + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                ck(cudaMemcpy((uint8_t*) B.vals + (size_t) p0 * row, (const uint8_t*) B.h_vals + (size_t) r * row,
                              (size_t) m * row, cudaMemcpyHostToDevice), "sync_hot_ring");
                r += m;
            }
        }
    }
}

namespace {
// The :idxq8 row format stores one BF16 scale and 32 signed bytes per complete index block.
// Only the serialized index changes. The live QSA pool stays FP32.
size_t idx_q8_bytes(size_t dim) {
    return (dim / 32) * (sizeof(uint16_t) + 32);
}

void pack_idx_q8(const float* src, uint8_t* dst, size_t dim) {
    for (size_t i = 0; i < dim; i += 32, dst += sizeof(uint16_t) + 32) {
        float peak = 0.f;
        for (size_t j = i; j < i + 32; ++j)
            if (std::isfinite(src[j])) peak = std::max(peak, std::fabs(src[j]));
        const float raw_scale = peak / 127.f;
        uint32_t bits;
        std::memcpy(&bits, &raw_scale, sizeof(bits));
        const uint16_t bf = f32_bits_to_bf16(bits);
        std::memcpy(dst, &bf, sizeof(bf));
        bits = bf16_to_f32_bits(bf);
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        const float inv = scale >= 1e-30f ? 1.f / scale : 0.f;
        for (size_t j = 0; j < 32; ++j) {
            const float x = src[i + j];
            const float q = scale && std::isfinite(x) ? (inv ? x * inv : x / scale) : 0.f;
            const float clipped = std::clamp(q, -127.f, 127.f);
            dst[sizeof(bf) + j] = (uint8_t) (int8_t) (clipped + (clipped >= 0 ? 0.5f : -0.5f));
        }
    }
}

void unpack_idx_q8(const uint8_t* src, float* dst, size_t dim) {
    for (size_t i = 0; i < dim; i += 32, src += sizeof(uint16_t) + 32) {
        uint16_t bf;
        std::memcpy(&bf, src, sizeof(bf));
        const uint32_t bits = bf16_to_f32_bits(bf);
        float scale;
        std::memcpy(&scale, &bits, sizeof(scale));
        if (!std::isfinite(scale)) scale = 0.f;
        for (size_t j = 0; j < 32; ++j) dst[i + j] = scale * (int8_t) src[sizeof(bf) + j];
    }
}

uint16_t f32_to_idx_f16(float x) noexcept {
    if (std::isnan(x)) return 0x7E00u;
    const float clamped = x < -65504.0f ? -65504.0f : (x > 65504.0f ? 65504.0f : x);
    return strata::quant::fp32_to_fp16(clamped);
}
}  // namespace

std::string Qwen4::row_format_tag() const {
    if (!basinkv_on()) return {};
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    std::string tag = "basinkv:packed:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
    if (basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0)) tag += ":idxq8";
    return tag;
}

size_t Qwen4::card_row_bytes() const {
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        const size_t kv_b = (size_t) n_attn_slots_ * basinkv_packed_row_bytes(n_kv_, head_dim_, hq);
        const size_t idx_key_b = (idx_dim_ > 0 && (idx_dim_ % 32 == 0))
                                     ? idx_q8_bytes((size_t) idx_dim_)
                                     : (size_t) idx_dim_ * sizeof(float);
        const size_t idx_b = basinkv_qsa_on() ? (size_t) n_qsa_slots_ * idx_key_b : 0;
        return kv_b + idx_b;
    }
    size_t kv_b = 0;
    if (nvfp4_kv())
        kv_b = (size_t) n_attn_slots_ * 2 * nvfp4_row_bytes();
    else if (opt_.kv_format == KvFmt::kQ4_0)
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
    else if (opt_.kv_format == KvFmt::kQ8_0)
        kv_b = (size_t) n_attn_slots_ * 2 * ((size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t));
    else
        kv_b = (size_t) n_attn_slots_ * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    // One idx_pool slot per row that ends an idx_block (DeepSeek4 pattern).
    const size_t idx_b = (size_t) n_qsa_slots_ * (size_t) idx_dim_ * sizeof(float);
    return kv_b + idx_b;
}

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "save rows kv_stream");
    if (n == 0) return;

    const int ring = kv_ring();
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        // The MTP pad and a tail flush take cold blocks: promise them first, so they cannot use another's.
        if (!basinkv_prepare_save(basin_store_.get(), pool, first + n, st_))
            throw KvFull("BasinKV paged cold pool: no blocks to save these rows; existing rows are preserved");
        const size_t row = pool->packed_row_bytes(), bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            if (B.il == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += bytes;
        }
        if (!basinkv_qsa_on()) return;
    } else if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
                std::memcpy(dst, B.h_k_nvfp4 + at, bytes); dst += bytes;
                std::memcpy(dst, B.h_v_nvfp4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, B.k_nvfp4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_nvfp4"); dst += bytes;
                ck(cudaMemcpy(dst, B.v_nvfp4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_nvfp4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_k_q4 + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_v_q4 + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_q4"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_q4"); dst += bytes;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto save = [&](const void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy(dst, (const uint8_t*) cache + at, (size_t) n * width);
            else copy_rows_2d(dst, width, (const uint8_t*) cache + at, pitch, width, (size_t) n, cudaMemcpyDeviceToHost, "save rows");
            dst += (size_t) n * width;
        };
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            save(h ? (const void*) B.h_k_codes : (const void*) B.k_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_k_scales : (const void*) B.k_scales, h, at_s, ps, srow);
            save(h ? (const void*) B.h_v_codes : (const void*) B.v_codes, h, at_c, pc, crow);
            save(h ? (const void*) B.h_v_scales : (const void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        for (const CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy(dst, (const uint8_t*) B.h_keys + at, bytes); dst += bytes;
                std::memcpy(dst, (const uint8_t*) B.h_vals + at, bytes); dst += bytes;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
                ck(cudaMemcpy(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost), "save rows"); dst += bytes;
            }
        }
    }

    // Save QSA pooled indexer keys at the row index that completes each block.
    // On-disk / card-row format stays 100% FP32 (or :idxq8 for BasinKV QSA); convert FP16 live pool <-> FP32 here.
    const bool idx_q8 = basinkv_on() && basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0);
    const bool pool_f16 = idx_pool_fp16();
    const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t key_b = idx_q8 ? idx_q8_bytes((size_t) idx_dim_) : f32_key_b;
    std::vector<float> idx_stage;
    std::vector<uint16_t> idx_f16_stage;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        std::memset(dst, 0, (size_t) n * key_b);
        if (b1 > b0) {
            if (pool_f16) {
                const size_t nb = (size_t) (b1 - b0);
                const size_t n_el = nb * (size_t) idx_dim_;
                idx_f16_stage.resize(n_el);
                idx_stage.resize(n_el);
                ck(cudaMemcpy(idx_f16_stage.data(), (const uint8_t*) S.idx_pool_f16 + (size_t) b0 * f16_key_b,
                              nb * f16_key_b, cudaMemcpyDeviceToHost),
                   "save idx_pool f16");
                for (size_t j = 0; j < n_el; ++j) idx_stage[j] = strata::quant::fp16_to_fp32(idx_f16_stage[j]);
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - first);
                    const float* blk = idx_stage.data() + bi * (size_t) idx_dim_;
                    if (idx_q8) pack_idx_q8(blk, dst + row_idx * key_b, (size_t) idx_dim_);
                    else std::memcpy(dst + row_idx * key_b, blk, f32_key_b);
                }
            } else if (idx_q8) {
                const size_t nb = (size_t) (b1 - b0);
                idx_stage.resize(nb * (size_t) idx_dim_);
                ck(cudaMemcpy(idx_stage.data(), (const uint8_t*) S.idx_pool + (size_t) b0 * f32_key_b,
                              nb * f32_key_b, cudaMemcpyDeviceToHost),
                   "save idx_pool");
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - first);
                    pack_idx_q8(idx_stage.data() + bi * (size_t) idx_dim_, dst + row_idx * key_b,
                                (size_t) idx_dim_);
                }
            } else {
                copy_rows_2d(dst + (size_t) (b0 * r + r - 1 - first) * key_b, (size_t) r * key_b,
                             (const uint8_t*) S.idx_pool + (size_t) b0 * key_b, key_b, key_b, (size_t) (b1 - b0),
                             cudaMemcpyDeviceToHost, "save idx_pool");
            }
        }
        dst += (size_t) n * key_b;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    qsa_mc_clear();
    cover(first + n);
    if (hostkv_on()) hk_clear_all();   // rows older than the ring change under the cache
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (kv_stream_) ck(cudaStreamSynchronize(cs(kv_stream_)), "load rows kv_stream");
    prefetched_il_ = -1;
    if (n == 0) return;

    const int ring = kv_ring();
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (basin_store_) {
            // H4: Atomically preflight all layers (including shared overwrites & MTP padding) before
            // mutating any layer so pool exhaustion throws KvFull without partial restoration.
            int32_t mtp_layer = -1;
            for (const CacheSlot& B : slots_)
                if (B.il == n_layer_ && B.basin_layer >= 0) { mtp_layer = B.basin_layer; break; }
            basinkv_prepare_import(basin_store_.get(), pool, first, n, mtp_layer, st_);
        }
        const size_t row = pool->packed_row_bytes();
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (B.basin_layer < 0) continue;
            if (B.il == n_layer_) pool->pad_zeros_to(B.basin_layer, (int32_t) first, st_);
            pool->import_rows_packed(B.basin_layer, src + sk, (int32_t) first, (int32_t) n, st_);
            src += all;
        }
        if (!basinkv_qsa_on()) return;
    } else if (nvfp4_kv()) {
        const size_t row = nvfp4_row_bytes();
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_nvfp4 && !B.h_k_nvfp4) continue;
            if (ring > 0) {
                std::memcpy(B.h_k_nvfp4 + at, src + sk, bytes); src += all;
                std::memcpy(B.h_v_nvfp4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy(B.k_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_nvfp4"); src += all;
                ck(cudaMemcpy(B.v_nvfp4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_nvfp4"); src += all;
            }
        }
    } else if (opt_.kv_format == KvFmt::kQ4_0) {
        const int kv_stride = n_kv_ * head_dim_;
        const int nb = kv_stride / 32;
        const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const CacheSlot& B : slots_) {
            if (!B.k_q4 && !B.h_k_q4) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_k_q4 + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_v_q4 + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows k_q4");
                dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                                 B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
                ck(cudaMemcpy((uint8_t*) B.v_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows v_q4");
                dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * kv_stride,
                                 B.v_scales + (size_t) first * nb, kv_stride, (int) n, st_);
                src += all;
            }
        }
        if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");
    } else if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * head_dim_;
        const size_t srow = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        const size_t pc = kv_rs_ ? kv_rs_ : crow, ps = kv_rs_ ? kv_rs_ / 32 * sizeof(uint16_t) : srow;
        const size_t at_c = (size_t) first * pc, at_s = (size_t) first * ps;
        const auto load = [&](void* cache, bool host, size_t at, size_t pitch, size_t width) {
            if (host) std::memcpy((uint8_t*) cache + at, src + (size_t) (first - from) * width, (size_t) n * width);
            else copy_rows_2d((uint8_t*) cache + at, pitch, src + (size_t) (first - from) * width, width, width,
                              (size_t) n, cudaMemcpyHostToDevice, "load rows");
            src += (size_t) count * width;
        };
        for (const CacheSlot& B : slots_) {
            if (!B.k_codes) continue;
            const bool h = ring > 0;
            load(h ? (void*) B.h_k_codes : (void*) B.k_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_k_scales : (void*) B.k_scales, h, at_s, ps, srow);
            load(h ? (void*) B.h_v_codes : (void*) B.v_codes, h, at_c, pc, crow);
            load(h ? (void*) B.h_v_scales : (void*) B.v_scales, h, at_s, ps, srow);
        }
    } else {
        const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
        const size_t at = (size_t) first * row, bytes = (size_t) n * row;
        const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const CacheSlot& B : slots_) {
            if (!B.keys) continue;
            if (ring > 0) {
                std::memcpy((uint8_t*) B.h_keys + at, src + sk, bytes); src += all;
                std::memcpy((uint8_t*) B.h_vals + at, src + sk, bytes); src += all;
            } else {
                ck(cudaMemcpy((uint8_t*) B.keys + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
                ck(cudaMemcpy((uint8_t*) B.vals + at, src + sk, bytes, cudaMemcpyHostToDevice), "load rows"); src += all;
            }
        }
    }

    const bool idx_q8 = basinkv_on() && basinkv_qsa_on() && idx_dim_ > 0 && (idx_dim_ % 32 == 0);
    const bool pool_f16 = idx_pool_fp16();
    const size_t f32_key_b = (size_t) idx_dim_ * sizeof(float);
    const size_t f16_key_b = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t key_b = idx_q8 ? idx_q8_bytes((size_t) idx_dim_) : f32_key_b;
    std::vector<float> idx_stage;
    std::vector<uint16_t> idx_f16_stage;
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (!has_idx_pool(S) || B.idx_block <= 0) continue;
        const int64_t r = B.idx_block;
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + n) / r;
        if (b1 > b0) {
            if (pool_f16) {
                const size_t nb = (size_t) (b1 - b0);
                const size_t n_el = nb * (size_t) idx_dim_;
                idx_stage.resize(n_el);
                idx_f16_stage.resize(n_el);
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - from);
                    float* blk = idx_stage.data() + bi * (size_t) idx_dim_;
                    if (idx_q8) unpack_idx_q8(src + row_idx * key_b, blk, (size_t) idx_dim_);
                    else std::memcpy(blk, src + row_idx * key_b, f32_key_b);
                }
                for (size_t j = 0; j < n_el; ++j) idx_f16_stage[j] = f32_to_idx_f16(idx_stage[j]);
                ck(cudaMemcpy((uint8_t*) S.idx_pool_f16 + (size_t) b0 * f16_key_b, idx_f16_stage.data(),
                              nb * f16_key_b, cudaMemcpyHostToDevice),
                   "load idx_pool f16");
            } else if (idx_q8) {
                const size_t nb = (size_t) (b1 - b0);
                idx_stage.resize(nb * (size_t) idx_dim_);
                for (size_t bi = 0; bi < nb; ++bi) {
                    const size_t row_idx = (size_t) ((b0 + (int64_t) bi) * r + r - 1 - from);
                    unpack_idx_q8(src + row_idx * key_b, idx_stage.data() + bi * (size_t) idx_dim_,
                                  (size_t) idx_dim_);
                }
                ck(cudaMemcpy((uint8_t*) S.idx_pool + (size_t) b0 * f32_key_b, idx_stage.data(), nb * f32_key_b,
                              cudaMemcpyHostToDevice),
                   "load idx_pool");
            } else {
                copy_rows_2d((uint8_t*) S.idx_pool + (size_t) b0 * key_b, key_b,
                             src + (size_t) (b0 * r + r - 1 - from) * key_b, (size_t) r * key_b,
                             key_b, (size_t) (b1 - b0), cudaMemcpyHostToDevice, "load idx_pool");
            }
        }
        src += (size_t) count * key_b;
    }
    if (ring > 0 && !basinkv_on()) sync_hot_ring(first + n);
}

// --basinkv-pool-mib / --basinkv-paged: cold-pool reservation and CoW prefix snapshots (CUDA and Metal)
void Qwen4::reserve_cold(const int* seqs, const int* tokens, int n) {
    basinkv_reserve_cold(basin_store_.get(), [this](int s) { return basinkv_of(s); },
                         [this](int s) { return seq_pos(s); }, seqs, tokens, n, st_);
}

std::vector<int32_t> Qwen4::take_lost_blocks() {
    return basin_store_ ? basin_store_->take_lost() : std::vector<int32_t>{};
}

bool Qwen4::prepare_save_rows(int64_t end) {
    if (!basin_store_) return true;
    return basinkv_prepare_save(basin_store_.get(), basinkv_cur(), end, st_);
}

void Qwen4::prune_qsa_cow_orphans() {
    for (auto it = qsa_cow_snaps_.begin(); it != qsa_cow_snaps_.end();) {
        if (!basin_store_ || !basin_store_->has_prefix(it->first)) it = qsa_cow_snaps_.erase(it);
        else ++it;
    }
}

bool Qwen4::supports_cow_prefix() const {
    return basin_store_ && !next_;
}

uint64_t Qwen4::capture_cow_prefix(int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || len <= 0 || len > pos_) return 0;
    prune_qsa_cow_orphans();
    // The MTP layer's rows lag the trunk by one; pad it so the snapshot holds len rows on every layer.
    int mtp = -1;
    for (const CacheSlot& S : slots_)
        if (S.il == n_layer_ && S.basin_layer >= 0) { mtp = S.basin_layer; break; }
    // A pool too short for the pad or the tail flush: no CoW snapshot (the caller falls back to a host copy).
    uint64_t id = 0;
    try {
        if (!basinkv_prepare_save(basin_store_.get(), pool, len, st_)) return 0;
        if (mtp >= 0) pool->pad_zeros_to(mtp, (int32_t) len, st_);
        id = pool->capture_prefix_cow((int32_t) len, st_);
    } catch (const BasinKvPoolExhausted&) {
        return 0;
    } catch (const KvFull&) {
        return 0;
    }
    if (id == 0 || !basinkv_qsa_on()) return id;
    // --basinkv-qsa: the pooled block keys the trunk indexer scores live outside BasinKV; the snapshot keeps the
    // complete blocks of [0, len) on the host (the open block's raw rows come back with the checkpoint's state)
    try {
        QsaCowSnapshot snap;
        snap.prefix_len = len;
        const size_t key_b = idx_pool_block_bytes();
        sync_st("capture CoW QSA keys");
        bool any_qsa = false;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const CacheSlot& S = slots_[i];
            const Block& B = blocks_[(size_t) S.il];
            if (!has_idx_pool(S) || B.idx_block <= 0) continue;
            QsaCowLayer layer;
            layer.slot = i;
            layer.idx_block = B.idx_block;
            const size_t bytes = (size_t) (len / B.idx_block) * key_b;
            if (bytes > 0) {
                layer.keys.resize(bytes);
                ck(cudaMemcpyAsync(layer.keys.data(), idx_pool_ptr(S), bytes, cudaMemcpyDeviceToHost, cs(st_)),
                   "capture CoW QSA keys");
                any_qsa = true;
            }
            snap.bytes += bytes;
            snap.layers.push_back(std::move(layer));
        }
        if (any_qsa) sync_st("capture CoW QSA keys");
        qsa_cow_snaps_[id] = std::move(snap);
    } catch (...) {
        basin_store_->release_prefix(id, st_);
        throw;
    }
    return id;
}

bool Qwen4::mount_cow_prefix(uint64_t id, int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || id == 0) return false;
    prune_qsa_cow_orphans();
    if (!basin_store_->has_prefix(id)) return false;
    // with --basinkv-qsa a snapshot without its QSA keys cannot be mounted: nothing is touched
    const auto qsa = basinkv_qsa_on() ? qsa_cow_snaps_.find(id) : qsa_cow_snaps_.end();
    if (basinkv_qsa_on() && qsa == qsa_cow_snaps_.end()) return false;
    if (len > 0) cover_pages(len);   // the attention caches' pages, as load_rows() maps them
    if (!pool->mount_prefix_cow(id, (int32_t) len, st_)) return false;
    qsa_mc_clear();
    if (qsa == qsa_cow_snaps_.end()) return true;
    const QsaCowSnapshot& snap = qsa->second;
    const int64_t at = len >= 0 ? std::min(len, snap.prefix_len) : snap.prefix_len;
    const size_t key_b = idx_pool_block_bytes();
    bool any_qsa = false;
    for (const QsaCowLayer& layer : snap.layers) {
        if (layer.slot >= slots_.size() || layer.idx_block <= 0) continue;
        const CacheSlot& S = slots_[layer.slot];
        if (!has_idx_pool(S)) continue;
        const size_t bytes = std::min((size_t) (at / layer.idx_block) * key_b, layer.keys.size());
        if (bytes > 0) {
            h2d(idx_pool_ptr(S), layer.keys.data(), bytes);
            any_qsa = true;
        }
    }
    if (any_qsa) sync_st("mount CoW QSA keys");
    return true;
}

bool Qwen4::has_cow_prefix(uint64_t id) const {
    if (!basin_store_ || id == 0 || !basin_store_->has_prefix(id)) return false;
    return !basinkv_qsa_on() || qsa_cow_snaps_.count(id) != 0;
}

size_t Qwen4::cow_prefix_bytes(uint64_t id) const {
    if (!basin_store_ || id == 0) return 0;
    size_t bytes = basin_store_->prefix_bytes(id);
    if (const auto it = qsa_cow_snaps_.find(id); it != qsa_cow_snaps_.end()) bytes += it->second.bytes;
    return bytes;
}

void Qwen4::release_cow_prefix(uint64_t id) {
    qsa_cow_snaps_.erase(id);
    if (basin_store_ && id != 0) basin_store_->release_prefix(id, st_);
    prune_qsa_cow_orphans();
}

}  // namespace strata::poly
