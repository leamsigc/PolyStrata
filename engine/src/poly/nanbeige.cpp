// src/poly/nanbeige.cpp - Nanbeige4.3 whole-stack looped dense Transformer.
// Mathematical reference: strata-llama src/models/nanbeige.cpp and LLM_ARCH_NANBEIGE in llama-model.cpp.
#include "nanbeige.hpp"

#include "basinkv_paged.hpp"
#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::poly {
namespace {

constexpr size_t kScoreFloats = size_t(16) << 20;   // attention scores budget for chunk sizing
constexpr size_t kQ8WorkRows = 2048;                // K/V rows dequantized per tile in q8 prompt attend_batch
constexpr float kSkipHeadNormEps = -1.0f;           // head_norm_rope convention: eps < 0 skips per-head RMSNorm

bool parse_probe_env() {
    const char* v = std::getenv("STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE");
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
}

}  // namespace

Nanbeige::~Nanbeige() {
    if (st_) (void) cudaStreamSynchronize(cs(st_));
    if (df2_ && df2_->rounds > 0) {
        if (df2_->ms_gpu > 0.0) {
            std::fprintf(stderr,
                         "strata-poly: Nanbeige DFlash2 stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds,
                         df2_->ms_gpu / (double) df2_->rounds, df2_->ms_ctx);
        } else {
            std::fprintf(stderr,
                         "strata-poly: Nanbeige DFlash2 stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
        }
    }
    if (ev_df2_tap_) {
        cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
        ev_df2_tap_ = nullptr;
    }
    df2_.reset();
    for (auto& p : basinkvs_) {
        if (p) p->destroy();
    }
    basinkvs_.clear();
    if (probe_on_ && probe_total_ > 0) {
        const double pct = 100.0 * (double) probe_match_ / (double) probe_total_;
        std::fprintf(stderr, "[nanbeige-early-exit-probe] pass1_top1_match=%lld/%lld (%.2f%%)\n",
                     (long long) probe_match_, (long long) probe_total_, pct);
    }
}

void Nanbeige::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    phys_.assign((size_t) n_phys_, PhysWeights{});
    phys_loaded_.assign((size_t) n_phys_, false);
    rope_freqs_ = Dev{};
    rope_freqs_loaded_ = false;
    loop_norm_ = Dev{};
    loop_norm_loaded_ = false;
    has_fused_qkv_ = false;
    pending_ffn_add_ = false;
}

void Nanbeige::load_geometry() {
    check_tu_abi("nanbeige");
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_expert_ == 0 && n_ff_ > 0, "nanbeige must be dense (n_expert == 0, n_ff > 0)");

    n_phys_ = n_layer_;
    const MetaValue* nl = find("num_loops");
    const uint64_t loops_u = nl ? nl->u : 1;
    need(loops_u >= 1 && loops_u <= 1024 && (size_t) n_phys_ * (size_t) loops_u <= 1024, "bad nanbeige.num_loops");
    n_loops_ = (int) loops_u;
    const MetaValue* skip_ln = find("skip_loop_final_norm");
    skip_loop_final_norm_ = skip_ln ? (skip_ln->u != 0) : false;

    // Expand logical layer count so Engine::load() allocates independent KV caches per logical layer
    // while load_layer(il) maps il % n_phys_ to share physical weights once in VRAM.
    n_layer_ = n_phys_ * n_loops_;

    n_head_ = shape_i("attention.head_count");
    const MetaValue* hkv = find("attention.head_count_kv");
    n_kv_ = hkv ? (int) hkv->u : n_head_;
    const MetaValue* kl = find("attention.key_length");
    head_dim_ = kl ? (int) kl->u : (n_head_ > 0 ? n_embd_ / n_head_ : 0);
    const MetaValue* vl = find("attention.value_length");
    const int v_dim = vl ? (int) vl->u : head_dim_;

    need(n_head_ > 0 && n_kv_ > 0 && (n_head_ % n_kv_) == 0 && n_head_ <= 256, "bad attention.head_count(_kv)");
    need(head_dim_ > 0 && head_dim_ <= 256 && (head_dim_ % 4) == 0 && v_dim == head_dim_,
         "bad attention.key_length / value_length");
    if (codes_read() && (head_dim_ % 32) != 0) {
        throw std::runtime_error("--kv " + std::string(opt_.kv_format == KvFmt::kQ4_0 ? "q4_0" : "q8_0") +
                                 " needs head_dim to be a multiple of 32");
    }
    if (basinkv_on() && (head_dim_ < 64 || (head_dim_ % 64) != 0)) {
        throw std::runtime_error("--basinkv needs head_dim to be a multiple of 64 (>= 64)");
    }

    const MetaValue* rd = find("rope.dimension_count");
    n_rot_ = rd ? (int) rd->u : head_dim_;
    need(n_rot_ >= 0 && n_rot_ <= head_dim_ && (n_rot_ % 2) == 0, "bad rope.dimension_count");

    if (const MetaValue* rst = find("rope.scaling.type")) {
        if (rst->type != MetaType::STRING || (!rst->s.empty() && rst->s != "none" && rst->s != "default")) {
            throw std::runtime_error("unsupported model: nanbeige rope.scaling.type=" +
                                     (rst->type == MetaType::STRING ? rst->s : std::string("<non-string>")));
        }
    }
    if (const MetaValue* rsf = find("rope.scaling.factor")) {
        const double fac = rsf->num();
        if (!std::isfinite(fac) || std::fabs(fac - 1.0) > 1e-6) {
            throw std::runtime_error("unsupported model: nanbeige rope.scaling.factor != 1.0");
        }
    }

    const MetaValue* fb = find("rope.freq_base");
    const double freq_base = fb ? fb->num() : 10000.0;
    need(std::isfinite(freq_base) && freq_base > 0.0, "bad rope.freq_base");
    theta_scale_ = n_rot_ > 0 ? (float) std::pow(freq_base, -2.0 / (double) n_rot_) : 1.0f;

    const MetaValue* sc = find("attention.scale");
    const float raw_scale = sc ? (float) sc->num() : 0.0f;
    need(std::isfinite(raw_scale) && raw_scale >= 0.0f, "bad attention.scale");
    attn_scale_ = raw_scale > 0.0f ? raw_scale : 1.0f / std::sqrt((float) head_dim_);

    clamp_shexp_.assign((size_t) n_layer_ + 1, INFINITY);

    probe_on_ = n_loops_ > 1 && parse_probe_env();
    if (probe_on_) {
        std::fprintf(stderr,
                     "strata-poly: STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE=1: Pass-1 early-exit top-1 probe enabled "
                     "(%d physical layers x %d loops = %d logical layers)\n",
                     n_phys_, n_loops_, n_layer_);
    }
}

void Nanbeige::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    const int phys = il % n_phys_;
    PhysWeights& P = phys_[(size_t) phys];

    if (!phys_loaded_[(size_t) phys]) {
        auto f32 = [&](const char* n, int64_t a) { return upload(tensor(phys, n), blk(phys, n), a, 1, kF32); };
        auto f32_opt = [&](const char* n, int64_t a) -> Dev {
            const TensorInfo* t = tensor(phys, n);
            return t ? upload(t, blk(phys, n), a, 1, kF32) : Dev{};
        };
        auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(phys, n), blk(phys, n), a, b, kAnyMat); };

        const int64_t q_dim = (int64_t) n_head_ * head_dim_;
        const int64_t kv_dim = (int64_t) n_kv_ * head_dim_;

        P.attn_norm = f32("attn_norm.weight", n_embd_);
        P.ffn_norm = f32("ffn_norm.weight", n_embd_);

        if (const TensorInfo* tqkv = tensor(phys, "attn_qkv.weight")) {
            P.wqkv = upload(tqkv, blk(phys, "attn_qkv.weight"), n_embd_, q_dim + 2 * kv_dim, kAnyMat);
            P.bqkv = f32_opt("attn_qkv.bias", q_dim + 2 * kv_dim);
            has_fused_qkv_ = true;
        } else {
            P.wq = mat("attn_q.weight", n_embd_, q_dim);
            P.wk = mat("attn_k.weight", n_embd_, kv_dim);
            P.wv = mat("attn_v.weight", n_embd_, kv_dim);
            P.bq = f32_opt("attn_q.bias", q_dim);
            P.bk = f32_opt("attn_k.bias", kv_dim);
            P.bv = f32_opt("attn_v.bias", kv_dim);
        }
        P.wo = mat("attn_output.weight", q_dim, n_embd_);
        P.bo = f32_opt("attn_output.bias", n_embd_);

        if (n_rot_ > 0) {
            if (const TensorInfo* rf = tensor(phys, "rope_freqs.weight")) {
                P.rope_freqs = upload(rf, blk(phys, "rope_freqs.weight"), n_rot_ / 2, 1, kF32);
            } else if (const TensorInfo* grf = gg_->find("rope_freqs.weight")) {
                if (!rope_freqs_loaded_) {
                    rope_freqs_ = upload(grf, "rope_freqs.weight", n_rot_ / 2, 1, kF32);
                    rope_freqs_loaded_ = true;
                }
                P.rope_freqs = rope_freqs_;
            }
        }

        P.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        P.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        P.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        phys_loaded_[(size_t) phys] = true;
    }

    // If this card handles an inter-loop boundary without holding the final output_norm (--layer-split),
    // upload output_norm.weight once locally so loop_norm has its weight on this device.
    if (n_loops_ > 1 && !skip_loop_final_norm_ && ((il + 1) % n_phys_) == 0 && (il + 1) < n_layer_ &&
        hi_ < n_layer_ && !loop_norm_loaded_) {
        loop_norm_ = upload(gg_->find("output_norm.weight"), "output_norm.weight", n_embd_, 1, kF32);
        loop_norm_loaded_ = true;
    }

    L.attn_norm = P.attn_norm;
    L.ffn_norm = P.ffn_norm;
    L.fixed = true;
    B.wqkv = P.wqkv;
    B.wq = P.wq;
    B.wk = P.wk;
    B.wv = P.wv;
    B.wo = P.wo;
    B.bqkv = P.bqkv;
    B.bq = P.bq;
    B.bk = P.bk;
    B.bv = P.bv;
    B.bo = P.bo;
    B.rope_freqs = P.rope_freqs;
    B.ffn_gate = P.ffn_gate;
    B.ffn_up = P.ffn_up;
    B.ffn_down = P.ffn_down;
}

void Nanbeige::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || next_) {
        std::fprintf(stderr, "strata-poly: Nanbeige DFlash2 drafter disabled (--layer-split is active)\n");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "nanbeige dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.ring_window_fallback = true;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;

    const char* quant_env = std::getenv("STRATA_POLY_DF2_QUANT");
    const bool has_quant_env = quant_env && *quant_env;
    const char* cb_env = std::getenv("STRATA_POLY_DF2_CB_Q4");
    const bool has_cb_env = cb_env && *cb_env;
    bool tight_gpu = false;
#if defined(STRATA_GPU_METAL)
    uint64_t mem_bytes = metal_detail::hw_topo().host_ram_bytes;
    if (mem_bytes == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) {
            mem_bytes = (uint64_t) prop.totalGlobalMem;
        } else {
            (void) cudaGetLastError();
        }
    }
    tight_gpu = mem_bytes > 0 && mem_bytes <= (uint64_t(24) << 30);
#else
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) {
            tight_gpu = prop.totalGlobalMem > 0 && prop.totalGlobalMem <= (size_t(12) << 30);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (tight_gpu) {
        if (!has_quant_env) opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
        if (!has_cb_env) opts.codebook_q4 = true;
    }
    if (has_cb_env) opts.codebook_q4 = (cb_env[0] == '1');

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts)) {
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);
    }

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
            err)) {
        throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);
    }

    int64_t bind_rows = n_vocab_;
    if (const char* dv = std::getenv("STRATA_POLY_DF2_VOCAB"); dv && *dv) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab_) bind_rows = v;
    } else if (opt_.draft_vocab > 0 && opt_.draft_vocab < n_vocab_) {
        bind_rows = opt_.draft_vocab;
    }
    const std::vector<int32_t> no_vocab;
    if (!d->bind_head(output_.p, output_.type, bind_rows, no_vocab, err, output_.scale)) {
        throw std::runtime_error("failed to bind DFlash2 LM head: " + err);
    }

    opt_.window = std::min(opt_.window, d->block_size());
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err)) {
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);
    }

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s];
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
    h_df2_ring_ = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "Nanbeige DFlash2 prompt tap ring");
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
    if (!d_df2_ring_) {
        d_df2_stage_ =
            (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float), "Nanbeige DFlash2 prompt tap stage");
    }
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nanbeige ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;
    prompt_end_hint_ = -1;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    df2_owner_seq_ = -1;
    df2_synced_pos_ = -1;
    df2_warm_tokens_ = 0;

    if (probe_on_) {
        probe_on_ = false;
        std::fprintf(stderr, "strata-poly: Nanbeige DFlash2 drafter active; disabling STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE\n");
    }

    std::fprintf(stderr,
                 "strata-poly: Nanbeige DFlash2 drafter loaded (%s%s, %d layers, block=%d, taps=%d, "
                 "head_vocab=%lld/%d, causal=%d, swa=%d/%d, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->codebook_q4() ? "+cb_q4" : "", d->config().num_layers, d->block_size(),
                 d->n_taps(), (long long) bind_rows, n_vocab_, d->is_causal() ? 1 : 0,
                 d->config().use_sliding_window ? 1 : 0, d->config().sliding_window,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
}

int Nanbeige::widest() const { return std::max({n_embd_, n_head_ * head_dim_, n_ff_}); }

void Nanbeige::alloc_caches() {
    const size_t width = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t row_f16 = width * sizeof(uint16_t);
    const size_t codes_row = width;
    const size_t scales_row = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    const size_t q4_row = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(block_q4_0);

    if (!caches_shared_init_) {
        if (opt_.kv_format == KvFmt::kQ4_0) {
            std::fprintf(stderr, "strata-poly: nanbeige q4_0 KV cache: %zu bytes/row/side (%d logical layers)\n",
                         q4_row, n_layer_);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            std::fprintf(stderr, "strata-poly: nanbeige q8_0 KV cache: %zu bytes/row/side (%d logical layers)\n",
                         codes_row + scales_row, n_layer_);
        }
    }

    n_attn_ = 0;
    int basin_idx = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il)) continue;
        Block& B = blocks_[(size_t) il];
        ++n_attn_;
        if (basinkv_on()) {
            B.basin_layer = basin_idx++;
        } else if (opt_.kv_format == KvFmt::kQ4_0) {
            B.k_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
            B.v_q4 = (block_q4_0*) kv_alloc(q4_row, 1);
            B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
        } else if (opt_.kv_format == KvFmt::kQ8_0) {
            B.k_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.k_scales = (uint16_t*) kv_alloc(scales_row, 1);
            B.v_codes = (int8_t*) kv_alloc(codes_row, 1);
            B.v_scales = (uint16_t*) kv_alloc(scales_row, 1);
        } else {
            B.keys = (uint16_t*) kv_alloc(row_f16, 1);
            B.vals = (uint16_t*) kv_alloc(row_f16, 1);
        }
    }

    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) opt_.max_context), 1, (size_t) rows_);

    if (caches_shared_init_) return;
    caches_shared_init_ = true;

    if (basinkv_on() && basin_idx > 0 && basinkvs_.empty()) {
        BasinKvConfig cfg;
        cfg.n_layers = basin_idx;
        cfg.n_head_q = n_head_;
        cfg.n_head_kv = n_kv_;
        cfg.head_dim = head_dim_;
        cfg.rope_dim = n_rot_;
        cfg.block_size = 16;
        basinkv_partition_window(opt_.basinkv_resident, cfg.block_size,
                                 cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len = opt_.max_context;
        cfg.transfer_cap = opt_.basinkv_cap;
        cfg.quest_alpha = opt_.basinkv_alpha;
        cfg.sphere_beta = opt_.basinkv_beta;
        cfg.index_mode = basinkv_parse_index_mode(opt_.basinkv_index);
        cfg.host_quant = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        cfg.hot_quant = basinkv_parse_hot_quant(opt_.basinkv_hot_quant);
        cfg.device_id = device_;

        const int n_seqs = std::max(1, opt_.batch + 1);
        basin_store_ = basinkv_make_store(cfg, n_seqs, opt_.basinkv_pool_mib, "Nanbeige");
        basinkvs_.resize((size_t) n_seqs);
        for (int s = 0; s < n_seqs; ++s) {
            basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
            if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
            else basinkvs_[(size_t) s]->init(cfg);
            basinkvs_[(size_t) s]->set_seq_tag(s);
        }
        const BasinKvFootprint fp = basinkvs_[0]->footprint();
        const double mib = 1.0 / double(1024 * 1024);
        std::fprintf(stderr,
                     "strata-poly: Nanbeige BasinKV (%d seq%s): %d logical layers, resident %d tok "
                     "(%d sink + %d sparse + %d local, B=%d), host=%s, hot=%s, UVA=%s | "
                     "GPU %.1f MiB/seq, pinned RAM %.1f MiB/seq\n",
                     n_seqs, n_seqs == 1 ? "" : "s", cfg.n_layers, cfg.resident_tokens(),
                     cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks, cfg.block_size,
                     basinkv_host_quant_name(cfg.host_quant), basinkv_hot_quant_name(cfg.hot_quant),
                     basinkvs_[0]->is_using_uva() ? "on" : "off (staged fallback)",
                     fp.gpu_total_bytes * mib, fp.host_pinned_bytes * mib);

        basin_stage_rows_ = std::min(opt_.max_context, std::max(4096, rows_));
        basin_stage_k_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row_f16, "BasinKV prefill stage K");
        basin_stage_v_ = (uint16_t*) dmalloc((size_t) basin_stage_rows_ * row_f16, "BasinKV prefill stage V");
    }

    if (probe_on_) {
        d_probe_ = (Likeliest*) dmalloc(2 * sizeof(Likeliest), "nanbeige early-exit probe");
        h_probe_ = (Likeliest*) hmalloc(2 * sizeof(Likeliest), "nanbeige early-exit probe");
    }
}

void Nanbeige::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;
    if (has_fused_qkv_) qkv_ = fbuf(heads + 2 * kv);
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_n_ = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
#if !defined(STRATA_GPU_SYCL)
    score_n_ = std::max(score_n_, attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
#endif
    score_ = fbuf(score_n_);
    if (buf_rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * (size_t) n_head_);
#if !defined(STRATA_GPU_METAL)
    const bool basinkv_q8_hot = basinkv_on() && basinkv_parse_hot_quant(opt_.basinkv_hot_quant) == BasinHotQuant::kQ8_0;
#else
    const bool basinkv_q8_hot = false;   // Metal attend_batch reads Kvq8 natively without q8w_
#endif
    if (buf_rows_ >= kStageRows && (codes_read() || basinkv_q8_hot)) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (basinkv_on()) {
        part_out_ = fbuf(heads);
        part_ml_ = fbuf(4 * n * (size_t) n_head_);
    }
}

std::string Nanbeige::row_format_tag() const {
    if (!basinkv_on()) return {};
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    return "basinkv:packed:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
}

size_t Nanbeige::card_row_bytes() const {
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        return (size_t) n_attn_ * basinkv_packed_row_bytes(n_kv_, head_dim_, hq);
    }
    if (opt_.kv_format == KvFmt::kQ4_0) {
        return (size_t) n_attn_ * 2 * (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(block_q4_0);
    }
    if (opt_.kv_format == KvFmt::kQ8_0) {
        return (size_t) n_attn_ * 2 *
               ((size_t) n_kv_ * (size_t) head_dim_ + (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t));
    }
    return (size_t) n_attn_ * 2 * (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
}

void Nanbeige::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context) {
        throw std::logic_error("save_rows: the rows are outside the context");
    }
    sync_st("save rows");
    if (n == 0) return;

    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (!basinkv_prepare_save(basin_store_.get(), pool, first + n, st_)) {
            throw KvFull("BasinKV paged cold pool: no blocks to save these rows; existing rows are preserved");
        }
        const size_t row = pool->packed_row_bytes(), bytes = (size_t) n * row;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += bytes;
        }
        return;
    }

    if (opt_.kv_format == KvFmt::kQ4_0) {
        const size_t q4_row = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows k_q4");
            dst += bytes;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_q4 + at, bytes, cudaMemcpyDeviceToHost), "save rows v_q4");
            dst += bytes;
        }
        return;
    }

    if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows k_codes");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows k_scales");
            dst += n_s;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost), "save rows v_codes");
            dst += n_c;
            ck(cudaMemcpy(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost), "save rows v_scales");
            dst += n_s;
        }
        return;
    }

    const size_t row = (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t at = (size_t) first * row, bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (!B.keys) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.keys + at, bytes, cudaMemcpyDeviceToHost), "save rows keys");
        dst += bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.vals + at, bytes, cudaMemcpyDeviceToHost), "save rows vals");
        dst += bytes;
    }
}

void Nanbeige::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context) {
        throw std::logic_error("load_rows: the rows are outside what was saved");
    }
    cover(first + n);
    sync_st("load rows");
    if (n == 0) return;

    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (basin_store_) {
            basinkv_prepare_import(basin_store_.get(), pool, first, n, -1, st_);
        }
        const size_t row = pool->packed_row_bytes();
        const size_t skip = (size_t) (first - from) * row, all = (size_t) count * row;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->import_rows_packed(B.basin_layer, src + skip, (int32_t) first, (int32_t) n, st_);
            src += all;
        }
        return;
    }

    if (opt_.kv_format == KvFmt::kQ4_0) {
        // Upload Q4_0 on st_ (h2d) and immediately unpack to the Q8_0 codes/scales attention reads,
        // avoiding any cross-stream race or stale Q8 codes after restore.
        const int width = n_kv_ * head_dim_;
        const size_t nb = (size_t) n_kv_ * (size_t) (head_dim_ / 32);
        const size_t q4_row = nb * sizeof(block_q4_0);
        const size_t at = (size_t) first * q4_row, bytes = (size_t) n * q4_row;
        const size_t sk = (size_t) (first - from) * q4_row, all = (size_t) count * q4_row;
        for (const Block& B : blocks_) {
            if (!B.k_q4) continue;
            h2d((uint8_t*) B.k_q4 + at, src + sk, bytes);
            dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * (size_t) width,
                             B.k_scales + (size_t) first * nb, width, (int) n, st_);
            src += all;
            h2d((uint8_t*) B.v_q4 + at, src + sk, bytes);
            dequant_q4_to_q8(B.v_q4 + (size_t) first * nb, B.v_codes + (size_t) first * (size_t) width,
                             B.v_scales + (size_t) first * nb, width, (int) n, st_);
            src += all;
        }
        sync_st("load rows q4 unpack");
        return;
    }

    if (opt_.kv_format == KvFmt::kQ8_0) {
        const size_t crow = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t srow = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
        const size_t at_c = (size_t) first * crow, at_s = (size_t) first * srow;
        const size_t n_c = (size_t) n * crow, n_s = (size_t) n * srow;
        const size_t sk_c = (size_t) (first - from) * crow, sk_s = (size_t) (first - from) * srow;
        const size_t all_c = (size_t) count * crow, all_s = (size_t) count * srow;
        for (const Block& B : blocks_) {
            if (!B.k_codes) continue;
            h2d((uint8_t*) B.k_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.k_scales + at_s, src + sk_s, n_s);
            src += all_s;
            h2d((uint8_t*) B.v_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.v_scales + at_s, src + sk_s, n_s);
            src += all_s;
        }
        sync_st("load rows q8");
        return;
    }

    const size_t row = (size_t) n_kv_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t at = (size_t) first * row, bytes = (size_t) n * row;
    const size_t sk = (size_t) (first - from) * row, all = (size_t) count * row;
    for (const Block& B : blocks_) {
        if (!B.keys) continue;
        h2d((uint8_t*) B.keys + at, src + sk, bytes);
        src += all;
        h2d((uint8_t*) B.vals + at, src + sk, bytes);
        src += all;
    }
    sync_st("load rows f16");
}

void Nanbeige::load_extra(const uint8_t*, int64_t pos) {
    invalidate_df2(/*reset_to_zero=*/false);
    if (BasinKvPool* pool = basinkv_cur()) {
        pool->truncate_all((int32_t) pos, st_);
    }
}

void Nanbeige::on_burst_rollback() {
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    if (BasinKvPool* pool = basinkv_cur()) {
        pool->truncate_all((int32_t) pos_, st_);
    }
}

void Nanbeige::on_reset() {
    probe_pending_ = false;
    pending_ffn_add_ = false;
    if (df2_ && (df2_owner_seq_ == bound_ || df2_owner_seq_ < 0)) {
        invalidate_df2(/*reset_to_zero=*/true);
    }
    if (BasinKvPool* pool = basinkv_cur()) pool->reset_all(st_);
}

void Nanbeige::on_copy_seq(int from, int to) {
    if (from == to) return;
    if (df2_ && (df2_owner_seq_ == to || df2_owner_seq_ == from)) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
    BasinKvPool* src = basinkv_of(from);
    BasinKvPool* dst = basinkv_of(to);
    if (src && dst) dst->copy_from(*src, st_);
}

void Nanbeige::on_keep_truncate(int64_t new_pos, int, int) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && blocks_[(size_t) il].basin_layer >= 0) {
            pool->truncate_layer(blocks_[(size_t) il].basin_layer, (int32_t) new_pos, st_);
        }
    }
}

void Nanbeige::reserve_cold(const int* seqs, const int* tokens, int n) {
    basinkv_reserve_cold(basin_store_.get(), [this](int s) { return basinkv_of(s); },
                         [this](int s) { return seq_pos(s); }, seqs, tokens, n, st_);
}

std::vector<int32_t> Nanbeige::take_lost_blocks() {
    return basin_store_ ? basin_store_->take_lost() : std::vector<int32_t>{};
}

bool Nanbeige::prepare_save_rows(int64_t end) {
    if (!basin_store_) return true;
    return basinkv_prepare_save(basin_store_.get(), basinkv_cur(), end, st_);
}

bool Nanbeige::supports_cow_prefix() const { return basin_store_ && !next_; }

uint64_t Nanbeige::capture_cow_prefix(int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || len <= 0 || len > pos_) return 0;
    try {
        if (!basinkv_prepare_save(basin_store_.get(), pool, len, st_)) return 0;
        return pool->capture_prefix_cow((int32_t) len, st_);
    } catch (const BasinKvPoolExhausted&) {
        return 0;
    } catch (const KvFull&) {
        return 0;
    }
}

bool Nanbeige::mount_cow_prefix(uint64_t id, int64_t len) {
    BasinKvPool* pool = basinkv_cur();
    if (!supports_cow_prefix() || !pool || id == 0 || !basin_store_->has_prefix(id)) return false;
    if (len > 0) cover_pages(len);
    return pool->mount_prefix_cow(id, (int32_t) len, st_);
}

bool Nanbeige::has_cow_prefix(uint64_t id) const {
    return basin_store_ && id != 0 && basin_store_->has_prefix(id);
}

size_t Nanbeige::cow_prefix_bytes(uint64_t id) const {
    return basin_store_ && id != 0 ? basin_store_->prefix_bytes(id) : 0;
}

void Nanbeige::release_cow_prefix(uint64_t id) {
    if (basin_store_ && id != 0) basin_store_->release_prefix(id, st_);
}

int Nanbeige::head_key(int, int n) const {
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_cur();
        if (pool) return pos_ < pool->resident_tokens() ? room_key(n) : 30;
    }
    return room_key(n);
}

bool Nanbeige::can_record(int n) const {
    if (probe_on_ && n == 1) return false;
    if (df2_ && (in_read_ || df2_in_replay_ || n > DFlash2Drafter::kLandingRows)) return false;
    if (!basinkv_on()) return true;
    const BasinKvPool* pool = basinkv_of(0);
    return n == 1 && !block_pass_ && pool && pool->is_using_uva();
}

void Nanbeige::on_before_capture() {
    pending_ffn_add_ = false;
    for (auto& p : basinkvs_) {
        if (p) p->join_all_pending(st_);
    }
}

void Nanbeige::on_end_capture() {
    pending_ffn_add_ = false;
    for (auto& p : basinkvs_) {
        if (p) p->join_bg_in_capture(st_);
    }
}

void Nanbeige::on_graph_launch() {
    if (step_launch_seqs_ && step_launch_n_ > 0) {
        for (int i = 0; i < step_launch_n_; ++i) {
            if (BasinKvPool* p = basinkv_of(step_launch_seqs_[i])) {
                p->join_all_pending(st_);
                p->mark_device_state_dirty();
            }
        }
    } else if (BasinKvPool* p = basinkv_cur()) {
        p->join_all_pending(st_);
        p->mark_device_state_dirty();
    }
}

void Nanbeige::reset_call() {
    probe_pending_ = false;
    pending_ffn_add_ = false;
}

void Nanbeige::begin_step(const int32_t*, int) {
    if (!df2_) return;
    if (df2_pending_n_ > 0 && !df2_in_replay_) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (!in_read_ && df2_ring_dirty_) flush_df2_ring();
}

bool Nanbeige::prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                      int* extra_words) {
    if (h_extra) *h_extra = nullptr;
    if (d_extra) *d_extra = nullptr;
    if (extra_words) *extra_words = 0;
    begin_step(tokens, n);
    return true;
}

void Nanbeige::read_begins(const int32_t*, int) {
    if (!df2_) return;
    if (df2_pending_n_ > 0) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (df2_ring_dirty_ && df2_owner_seq_ != bound_) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void Nanbeige::invalidate_df2(bool reset_to_zero) {
    if (!df2_) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_->reset();
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    prompt_end_hint_ = -1;
    df2_warm_tokens_ = 0;
    if (reset_to_zero) {
        df2_owner_seq_ = bound_;
        df2_synced_pos_ = 0;
    } else {
        df2_owner_seq_ = -1;
        df2_synced_pos_ = -1;
    }
}

void Nanbeige::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
    if (df2_owner_seq_ == bound_ && df2_synced_pos_ == pos0) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_pending_n_ = 0;
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
}

bool Nanbeige::df2_needs_seed() const {
    if (!df2_) return false;
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

void Nanbeige::record_df2_tap(int slot, int n) {
    const int nt = df2_->n_taps();
    if (!in_read_ && !df2_in_replay_ && n <= DFlash2Drafter::kLandingRows) {
        float* dst = df2_->landing() + (size_t) slot * (size_t) n_embd_;
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        return;
    }
    if (recording_ || df2_in_replay_) return;

    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                             : kDf2Ring;
    const bool skip_early =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos_ + n) <= (prompt_end_hint_ - keep);
    if (skip_early) return;

    const int64_t p0 = pos_;
    int off = 0;
    if (in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0) {
        const int64_t need_from = prompt_end_hint_ - keep;
        if (need_from > p0) off = (int) std::min<int64_t>(n, need_from - p0);
    }
    const int64_t p_start = p0 + off;
#if defined(STRATA_GPU_METAL)
    if (d_df2_ring_) {
        while (off < n) {
            const int rslot = (int) ((p0 + off) % kDf2Ring);
            const int m = std::min(n - off, kDf2Ring - rslot);
            float* dst = d_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
            const float* src = r_ + (size_t) off * (size_t) n_embd_;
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
            const float* src = r_ + (size_t) off * (size_t) n_embd_;
            ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
               "nanbeige df2 tap d2h");
            off += m;
        }
    }
    if (p_start < p0 + n) {
        df2_ring_dirty_ = true;
        if (df2_ring_start_ < 0 || p_start < df2_ring_start_) df2_ring_start_ = p_start;
        if (p0 + n > df2_ring_end_) df2_ring_end_ = p0 + n;
    }
}

void Nanbeige::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "nanbeige df2 wait tap");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)) {
        throw std::runtime_error("Nanbeige DFlash2 context flush failed: " + err);
    }
    df2_pending_n_ = 0;
}

void Nanbeige::flush_df2_ring() {
    if (!df2_ || !df2_ring_dirty_) return;
    if (df2_owner_seq_ == bound_) {
        if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    } else {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void Nanbeige::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window ? df2_->config().sliding_window : kDf2Ring;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
#if defined(STRATA_GPU_METAL)
    if (d_df2_ring_) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "nanbeige df2 ring tap event");
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "nanbeige df2 ring wait tap");
        while (cur < end) {
            const int rslot = (int) (cur % kDf2Ring);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (kDf2Ring - rslot));
            if (!df2_->context(d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err)) {
                throw std::runtime_error("Nanbeige DFlash2 prefill context failed: " + err);
            }
            cur += m;
        }
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        return;
    }
#endif
    ck(cudaStreamSynchronize(cs(st_)), "nanbeige df2 ring sync");
    while (cur < end) {
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (kDf2Ring - rslot)});
        ck(cudaMemcpy(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                      (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice),
           "nanbeige df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err)) {
            throw std::runtime_error("Nanbeige DFlash2 prefill context failed: " + err);
        }
        cur += m;
    }
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
}

void Nanbeige::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    ensure_df2_owner_for_pos(pos0);
    flush_df2_pending();
    const bool defer_df2 = df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (!defer_df2 && df2_ring_dirty_) {
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? df2_ring_end_ : (pos0 + n);
        upload_df2_ring(p0, pe - p0);
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void Nanbeige::on_end_read() {
    prompt_end_hint_ = -1;
    if (df2_ && df2_ring_dirty_) {
        if (df2_pending_n_ > 0) {
            if (df2_owner_seq_ == bound_) flush_df2_pending();
            else invalidate_df2(/*reset_to_zero=*/false);
        }
        flush_df2_ring();
    }
}

void Nanbeige::on_keep_replay(bool active) { df2_in_replay_ = active; }

void Nanbeige::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "nanbeige ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void Nanbeige::on_eval_abort() {
    pending_ffn_add_ = false;
    invalidate_df2(/*reset_to_zero=*/false);
}

void Nanbeige::on_before_step(const int* seqs, int n) {
    if (!df2_) return;
    for (int i = 0; i < n; ++i) {
        if (seqs[i] == df2_owner_seq_) {
            invalidate_df2(/*reset_to_zero=*/false);
            return;
        }
    }
}

void Nanbeige::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
    ensure_df2_owner_for_pos(pos_);
    if (df2_ring_dirty_) flush_df2_ring();
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "nanbeige df2 wait tap");
            if (df2_pending_n_ <= DFlash2Drafter::kMaxRows) {
                n_new = df2_pending_n_;
                pos0 = df2_pending_pos0_;
                taps = df2_->landing();
            } else {
                std::string cerr;
                if (!df2_->context_async(df2_->landing(), df2_pending_n_, df2_pending_pos0_, cerr)) {
                    throw std::runtime_error("Nanbeige DFlash2 landing context failed: " + cerr);
                }
            }
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("Nanbeige DFlash2 draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
}

void Nanbeige::project_qkv(const Block& B, int n, const float*& q_in, const float*& k_in, const float*& v_out,
                           const void* xq_in, bool xq_is_half) {
    const int q_dim = n_head_ * head_dim_;
    const int kv_dim = n_kv_ * head_dim_;
    if (B.wqkv.p) {
        const int qkv_dim = q_dim + 2 * kv_dim;
        if (xq_is_half) lin_half(B.wqkv, xn_, qkv_, n, xq_in);
        else lin(B.wqkv, xn_, qkv_, n, xq_in);
        if (B.bqkv.p) add_bias(fp(B.bqkv), qkv_, qkv_dim, n, st_);
        if (n == 1) {
            q_in = qkv_;
            k_in = qkv_ + q_dim;
            v_out = qkv_ + q_dim + kv_dim;
        } else {
            const size_t pitch = (size_t) qkv_dim * sizeof(float);
            const size_t q_bytes = (size_t) q_dim * sizeof(float);
            const size_t kv_bytes = (size_t) kv_dim * sizeof(float);
            ck(cudaMemcpy2DAsync(qraw_, q_bytes, qkv_, pitch, q_bytes, (size_t) n, cudaMemcpyDeviceToDevice, cs(st_)),
               "qkv split q");
            ck(cudaMemcpy2DAsync(kraw_, kv_bytes, qkv_ + q_dim, pitch, kv_bytes, (size_t) n, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "qkv split k");
            ck(cudaMemcpy2DAsync(v_, kv_bytes, qkv_ + q_dim + kv_dim, pitch, kv_bytes, (size_t) n,
                                 cudaMemcpyDeviceToDevice, cs(st_)),
               "qkv split v");
            q_in = qraw_;
            k_in = kraw_;
            v_out = v_;
        }
        return;
    }
    {
        SameX same(*this);
        if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
        else lin(B.wq, xn_, qraw_, n, xq_in);
        if (B.bq.p) add_bias(fp(B.bq), qraw_, q_dim, n, st_);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
    }
    if (B.bk.p) add_bias(fp(B.bk), kraw_, kv_dim, n, st_);
    if (B.bv.p) add_bias(fp(B.bv), v_, kv_dim, n, st_);
    q_in = qraw_;
    k_in = kraw_;
    v_out = v_;
}

void Nanbeige::store_kv(const Block& B, const float* k_in, const float* v_in, int64_t pos, int n,
                        const long long* at) {
    const int width = n_kv_ * head_dim_;
    if (opt_.kv_format == KvFmt::kQ4_0) {
        const int nb = width / 32;
        if (at) {
            store_q4_at(k_in, B.k_q4, width, at, n, 0, st_);
            store_q4_at(v_in, B.v_q4, width, at, n, 0, st_);
            dequant_q4_to_q8(B.k_q4, B.k_codes, B.k_scales, width, n, st_, at);
            dequant_q4_to_q8(B.v_q4, B.v_codes, B.v_scales, width, n, st_, at);
        } else {
            store_q4(k_in, B.k_q4, width, pos, n, st_);
            store_q4(v_in, B.v_q4, width, pos, n, st_);
            dequant_q4_to_q8(B.k_q4 + (size_t) pos * (size_t) nb, B.k_codes + (size_t) pos * (size_t) width,
                             B.k_scales + (size_t) pos * (size_t) nb, width, n, st_);
            dequant_q4_to_q8(B.v_q4 + (size_t) pos * (size_t) nb, B.v_codes + (size_t) pos * (size_t) width,
                             B.v_scales + (size_t) pos * (size_t) nb, width, n, st_);
        }
        return;
    }
    if (opt_.kv_format == KvFmt::kQ8_0) {
        if (at) {
            store_q8_at(k_in, B.k_codes, B.k_scales, width, at, n, 0, st_);
            store_q8_at(v_in, B.v_codes, B.v_scales, width, at, n, 0, st_);
        } else {
            store_q8(k_in, B.k_codes, B.k_scales, width, pos, n, st_);
            store_q8(v_in, B.v_codes, B.v_scales, width, pos, n, st_);
        }
        return;
    }
    if (at) {
        store_f16_at(k_in, B.keys, width, at, n, 0, st_);
        store_f16_at(v_in, B.vals, width, at, n, 0, st_);
    } else {
        store_f16(k_in, B.keys, width, pos, n, st_);
        store_f16(v_in, B.vals, width, pos, n, st_);
    }
}

void Nanbeige::attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int n, bool whole,
                          float* out, float* ml_out) {
    if (n >= kStageRows) {
        attend_batch(blas_, q, kc, vc, pos, n, score_, score_n_, awork_, out, head_dim_, n_head_, n_kv_,
                     attn_scale_, st_, 0, 0, whole, Kvq8{}, Kvq8{}, nullptr, nullptr, 0, nullptr, ml_out);
        return;
    }
    attend(q, kc, vc, pos, n, score_, chunk_, out, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, whole,
           nullptr, 0, score_n_, Kvq8{}, Kvq8{}, nullptr, score_n_, ml_out);
}

void Nanbeige::attn_basinkv_exact(Block& B, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nanbeige BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_ * (size_t) head_dim_;
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * (size_t) n_head_;

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(B.basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * (size_t) n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, (pos + t0) - r0, n_causal, false, dst_out, dst_ml);
            if (!first_piece) {
                merge_attn_piece(out + (size_t) t0 * hq, acc_ml + 2 * (size_t) t0 * (size_t) n_head_,
                                 part_out_, piece_ml, n_causal, n_head_, head_dim_, st_);
            }
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * (size_t) n_head_) : piece_ml;
            attn_piece(q_sub, basin_stage_k_, basin_stage_v_, (int64_t) m - n_full, n_full, true, dst_out, dst_ml);
            if (!first_piece) {
                merge_attn_piece(out + (size_t) t1 * hq, acc_ml + 2 * (size_t) t1 * (size_t) n_head_,
                                 part_out_, piece_ml, n_full, n_head_, head_dim_, st_);
            }
        }
    }
}

void Nanbeige::attn_basinkv(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half) {
    const bool graph_cap = recording_ && !direct_;
    const long long* at = graph_cap ? at_ : nullptr;
    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    project_qkv(B, n, q_in, k_in, v_out, xq_in, xq_is_half);

    // Negative n_rot invokes LLAMA_ROPE_TYPE_NORM (adjacent pairs 2j, 2j+1); eps < 0 skips QK-Norm.
    const int rot_norm = -n_rot_;
    head_norm_rope(q_in, head_dim_, nullptr, q_, head_dim_, n_head_, rot_norm, theta_scale_, pos, n, kSkipHeadNormEps,
                   st_, fp(B.rope_freqs), nullptr, 1, at ? at + 1 : nullptr);
    head_norm_rope(k_in, head_dim_, nullptr, k_, head_dim_, n_kv_, rot_norm, theta_scale_, pos, n, kSkipHeadNormEps,
                   st_, fp(B.rope_freqs), nullptr, 1, at ? at + 1 : nullptr);

    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nanbeige BasinKV: missing current sequence pool");
    const int res = pool->resident_tokens();
    const bool q8_hot = pool->hot_quant() == BasinHotQuant::kQ8_0;
    const size_t kv_rs = (size_t) n_kv_ * (size_t) head_dim_;
    uint16_t* hk = q8_hot ? nullptr : pool->hot_k(B.basin_layer);
    uint16_t* hv = q8_hot ? nullptr : pool->hot_v(B.basin_layer);
    const Kvq8 kq8 = q8_hot ? Kvq8{pool->hot_k_q8(B.basin_layer), pool->hot_k_scale(B.basin_layer), kv_rs} : Kvq8{};
    const Kvq8 vq8 = q8_hot ? Kvq8{pool->hot_v_q8(B.basin_layer), pool->hot_v_scale(B.basin_layer), kv_rs} : Kvq8{};

    if (graph_cap) {
        if (n != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
        pool->append_decode_token_graph_f32(B.basin_layer, k_, v_out, at, st_);
        const long long* d_epos = pool->d_eff_pos(B.basin_layer);
        const int eff_room = pos < res ? std::min({room(1), res, opt_.max_context}) : std::min(res, opt_.max_context);
        attend(q_, hk, hv, pos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
               d_epos, eff_room, score_n_, kq8, vq8, nullptr, score_n_);
        pool->submit_lookahead_graph_f32(B.basin_layer, q_, st_);
    } else if (n == 1) {
        pool->append_decode_token_f32(B.basin_layer, k_, v_out, (int32_t) pos, st_);
        const int64_t epos = pool->effective_pos(pos);
        attend(q_, hk, hv, epos, 1, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
               nullptr, 0, score_n_, kq8, vq8, nullptr, score_n_);
        pool->submit_lookahead_f32(B.basin_layer, q_, st_);
    } else if (pos + n <= res) {
        pool->append_prefill_chunk_f32(B.basin_layer, k_, v_out, (int32_t) pos, n, st_);
        if (n >= kStageRows) {
            uint16_t* kw = q8_hot && q8w_ ? (uint16_t*) q8w_ : nullptr;
            uint16_t* vw = kw ? kw + work_halves_ : nullptr;
            attend_batch(blas_, q_, hk, hv, pos, n, score_, score_n_, awork_, att_, head_dim_, n_head_, n_kv_,
                         attn_scale_, st_, 0, 0, false, kq8, vq8, kw, vw, kw ? work_halves_ : 0);
        } else {
            attend(q_, hk, hv, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                   nullptr, 0, score_n_, kq8, vq8, nullptr, score_n_);
        }
    } else if (n < kStageRows) {
        // Long-context speculative decoding window: step by contiguous block segments over zero-hole hot slab.
        const int blk_sz = pool->config().block_size;
        const size_t kv_stride = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t hq_stride = (size_t) n_head_ * (size_t) head_dim_;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                const size_t row_off = (size_t) (off + t) * kv_stride;
                pool->append_decode_token_f32(B.basin_layer, k_ + row_off, v_out + row_off,
                                              (int32_t) (cur_pos + t), st_);
            }
            const int64_t epos = pool->effective_pos(cur_pos);
            attend(q_ + (size_t) off * hq_stride, hk, hv, epos, seg_n, score_, chunk_, att_ + (size_t) off * hq_stride,
                   head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, nullptr, 0, score_n_, kq8, vq8, nullptr,
                   score_n_);
            off += seg_n;
        }
        pool->submit_lookahead_f32(B.basin_layer, q_ + (size_t) (n - 1) * hq_stride, st_);
    } else {
        pool->append_prefill_chunk_f32(B.basin_layer, k_, v_out, (int32_t) pos, n, st_);
        attn_basinkv_exact(B, pos, n, q_, att_);
        const float* q_last = q_ + (size_t) (n - 1) * (size_t) n_head_ * (size_t) head_dim_;
        const int prime_cap = std::min(64, pool->config().sparse_blocks);
        if (prime_cap > 0) pool->submit_lookahead_f32(B.basin_layer, q_last, st_, prime_cap);
    }

    lin(B.wo, att_, ao_, n);
    if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
}

void Nanbeige::attn(Block& B, int, int64_t pos, int n, const void* xq_in, bool xq_is_half) {
    if (rows_of_) return attn_rows(B, n, xq_in, xq_is_half);
    if (basinkv_on()) return attn_basinkv(B, pos, n, xq_in, xq_is_half);

    const long long* at = recording_ ? at_ : nullptr;
    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    project_qkv(B, n, q_in, k_in, v_out, xq_in, xq_is_half);

    const int rot_norm = -n_rot_;
    head_norm_rope(q_in, head_dim_, nullptr, q_, head_dim_, n_head_, rot_norm, theta_scale_, pos, n, kSkipHeadNormEps,
                   st_, fp(B.rope_freqs), nullptr, 1, at ? at + 1 : nullptr);
    head_norm_rope(k_in, head_dim_, nullptr, k_, head_dim_, n_kv_, rot_norm, theta_scale_, pos, n, kSkipHeadNormEps,
                   st_, fp(B.rope_freqs), nullptr, 1, at ? at + 1 : nullptr);

    store_kv(B, k_, v_out, pos, n, at);

    const bool q8 = codes_read();
    const Kvq8 kq = q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    if (n >= kStageRows) {
        uint16_t* kw = q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, score_n_, awork_, att_,
                     head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, kq, vq, kw, vw, q8 ? work_halves_ : 0);
    } else {
        attend(q_, q8 ? nullptr : B.keys, q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, attn_scale_, st_, 0, 0, false, at, at ? room(n) : 0, score_n_, kq, vq, nullptr, score_n_);
    }

    lin(B.wo, att_, ao_, n);
    if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
}

void Nanbeige::attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half) {
    const long long* at = at_;
    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    project_qkv(B, n, q_in, k_in, v_out, xq_in, xq_is_half);

    const int rot_norm = -n_rot_;
    const bool q8 = opt_.kv_format == KvFmt::kQ8_0;
    const bool q4 = opt_.kv_format == KvFmt::kQ4_0;
    const size_t kv = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t hq = (size_t) n_head_ * (size_t) head_dim_;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!basinkv_on() && !B.rope_freqs.p && q8 && n <= RowCaches::kMax) {
        head_norm_rope_rows(q_in, head_dim_, nullptr, q_, head_dim_, n_head_, rot_norm, theta_scale_, n,
                            kSkipHeadNormEps, st_, 1, at + 1);
        head_norm_rope_rows(k_in, head_dim_, nullptr, k_, head_dim_, n_kv_, rot_norm, theta_scale_, n,
                            kSkipHeadNormEps, st_, 1, at + 1);
        RowCaches keys, vals;
        for (int r = 0; r < n; ++r) {
            keys.codes[r] = (int8_t*) seq_buf(rows_of_[r].seq, B.k_codes);
            keys.scales[r] = (uint16_t*) seq_buf(rows_of_[r].seq, B.k_scales);
            vals.codes[r] = (int8_t*) seq_buf(rows_of_[r].seq, B.v_codes);
            vals.scales[r] = (uint16_t*) seq_buf(rows_of_[r].seq, B.v_scales);
        }
        store_q8_rows(k_, keys, (int) kv, at, n, st_);
        store_q8_rows(v_out, vals, (int) kv, at, n, st_);
        AttnSeqs seqs;
        bool all = true;
        for (int i = 0, m; i < n && all; i += m) {
            const Row& r = rows_of_[i];
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            const int k = seqs.n++;
            seqs.q[k] = q_ + (size_t) i * hq;
            seqs.out[k] = att_ + (size_t) i * hq;
            seqs.kc[k] = keys.codes[i];
            seqs.ks[k] = keys.scales[i];
            seqs.vc[k] = vals.codes[i];
            seqs.vs[k] = vals.scales[i];
            seqs.at[k] = at + 2 * i;
            seqs.keys[k] = sized;
            seqs.tokens[k] = m;
            all = seqs.n < AttnSeqs::kMax || i + m >= n;
        }
        if (all && attend_seqs_plan(seqs, score_, score_n_, chunk_, head_dim_, n_head_, n_kv_)) {
            attend_seqs(seqs, head_dim_, n_head_, n_kv_, attn_scale_, st_);
            lin(B.wo, att_, ao_, n);
            if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
            return;
        }
        for (int i = 0, m; i < n; i += m) {
            const Row& r = rows_of_[i];
            const long long* ai = at + 2 * i;
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const Kvq8 kq{keys.codes[i], keys.scales[i]}, vq{vals.codes[i], vals.scales[i]};
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            attend(q_ + (size_t) i * hq, nullptr, nullptr, r.pos, m, score_, chunk_, att_ + (size_t) i * hq,
                   head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, score_n_, kq, vq);
        }
        lin(B.wo, att_, ao_, n);
        if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
        return;
    }
    if (!basinkv_on() && !B.rope_freqs.p && !q8 && !q4 && n <= RowHalves::kMax) {
        RowHalves keys, vals;
        for (int r = 0; r < n; ++r) {
            keys.rows[r] = (uint16_t*) seq_buf(rows_of_[r].seq, B.keys);
            vals.rows[r] = (uint16_t*) seq_buf(rows_of_[r].seq, B.vals);
        }
        AttnSeqs seqs;
        seqs.f16 = true;
        bool all = true;
        for (int i = 0, m; i < n && all; i += m) {
            const Row& r = rows_of_[i];
            m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
            const int k = seqs.n++;
            seqs.q[k] = q_ + (size_t) i * hq;
            seqs.out[k] = att_ + (size_t) i * hq;
            seqs.kc[k] = (const int8_t*) keys.rows[i];
            seqs.vc[k] = (const int8_t*) vals.rows[i];
            seqs.at[k] = at + 2 * i;
            seqs.keys[k] = sized;
            seqs.tokens[k] = m;
            all = seqs.n < AttnSeqs::kMax || i + m >= n;
        }
        if (all && attend_seqs_plan(seqs, score_, score_n_, chunk_, head_dim_, n_head_, n_kv_)) {
            head_norm_rope_rows(q_in, head_dim_, nullptr, q_, head_dim_, n_head_, rot_norm, theta_scale_, n,
                                kSkipHeadNormEps, st_, 1, at + 1);
            head_norm_rope_rows(k_in, head_dim_, nullptr, k_, head_dim_, n_kv_, rot_norm, theta_scale_, n,
                                kSkipHeadNormEps, st_, 1, at + 1);
            for (int i = 0, m; i < n; i += m) {
                m = i + 1 < n && rows_of_[i + 1].seq == rows_of_[i].seq ? 2 : 1;
                store_f16_at(k_ + (size_t) i * kv, keys.rows[i], (int) kv, at + 2 * i, m, 0, st_);
                store_f16_at(v_out + (size_t) i * kv, vals.rows[i], (int) kv, at + 2 * i, m, 0, st_);
            }
            attend_seqs(seqs, head_dim_, n_head_, n_kv_, attn_scale_, st_);
            lin(B.wo, att_, ao_, n);
            if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
            return;
        }
    }
#endif
#if defined(STRATA_GPU_METAL)
    const bool hoisted_rope = !B.rope_freqs.p;
    if (hoisted_rope) {
        head_norm_rope_rows(q_in, head_dim_, nullptr, q_, head_dim_, n_head_, rot_norm, theta_scale_, n,
                            kSkipHeadNormEps, st_, 1, at + 1);
        head_norm_rope_rows(k_in, head_dim_, nullptr, k_, head_dim_, n_kv_, rot_norm, theta_scale_, n,
                            kSkipHeadNormEps, st_, 1, at + 1);
    }
#else
    constexpr bool hoisted_rope = false;
#endif

    for (int i = 0, m; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        m = i + 1 < n && rows_of_[i + 1].seq == r.seq ? 2 : 1;
        if (!hoisted_rope) {
            head_norm_rope(q_in + (size_t) i * hq, head_dim_, nullptr, q_ + (size_t) i * hq, head_dim_, n_head_,
                           rot_norm, theta_scale_, 0, m, kSkipHeadNormEps, st_, fp(B.rope_freqs), nullptr, 1, ai + 1);
            head_norm_rope(k_in + (size_t) i * kv, head_dim_, nullptr, k_ + (size_t) i * kv, head_dim_, n_kv_,
                           rot_norm, theta_scale_, 0, m, kSkipHeadNormEps, st_, fp(B.rope_freqs), nullptr, 1, ai + 1);
        }

        if (basinkv_on()) {
            BasinKvPool* pool = basinkv_of(r.seq);
            if (!pool || B.basin_layer < 0) throw std::logic_error("Nanbeige BasinKV: missing sequence pool");
            const int res = pool->resident_tokens();
            const bool q8_hot = pool->hot_quant() == BasinHotQuant::kQ8_0;
            uint16_t* hk = q8_hot ? nullptr : pool->hot_k(B.basin_layer);
            uint16_t* hv = q8_hot ? nullptr : pool->hot_v(B.basin_layer);
            const Kvq8 kq8 = q8_hot ? Kvq8{pool->hot_k_q8(B.basin_layer), pool->hot_k_scale(B.basin_layer), kv} : Kvq8{};
            const Kvq8 vq8 = q8_hot ? Kvq8{pool->hot_v_q8(B.basin_layer), pool->hot_v_scale(B.basin_layer), kv} : Kvq8{};
            const bool graph_cap = recording_ && !direct_;
            if (graph_cap) {
                if (m != 1) throw std::logic_error("BasinKV graph capture supports single-token decode only");
                pool->append_decode_token_graph_f32(B.basin_layer, k_ + (size_t) i * kv, v_out + (size_t) i * kv,
                                                    ai, st_);
                const long long* d_epos = pool->d_eff_pos(B.basin_layer);
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int r_room = room(1);
                pos_ = keep;
                const int eff_room =
                    r.pos < res ? std::min({r_room, res, opt_.max_context}) : std::min(res, opt_.max_context);
                attend(q_ + (size_t) i * hq, hk, hv, r.pos, 1, score_, chunk_, att_ + (size_t) i * hq, head_dim_,
                       n_head_, n_kv_, attn_scale_, st_, 0, 0, false, d_epos, eff_room, score_n_, kq8, vq8, nullptr,
                       score_n_);
                pool->submit_lookahead_graph_f32(B.basin_layer, q_ + (size_t) i * hq, st_);
            } else {
                const int blk_sz = pool->config().block_size;
                for (int off = 0; off < m;) {
                    const int64_t cur_pos = r.pos + off;
                    const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
                    const int seg_n = std::min(m - off, rem_in_blk);
                    for (int t = 0; t < seg_n; ++t) {
                        pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) (i + off + t) * kv,
                                                      v_out + (size_t) (i + off + t) * kv, (int32_t) (cur_pos + t),
                                                      st_);
                    }
                    const int64_t epos = pool->effective_pos(cur_pos);
                    attend(q_ + (size_t) (i + off) * hq, hk, hv, epos, seg_n, score_, chunk_,
                           att_ + (size_t) (i + off) * hq, head_dim_, n_head_, n_kv_, attn_scale_, st_, 0, 0, false,
                           nullptr, 0, score_n_, kq8, vq8, nullptr, score_n_);
                    off += seg_n;
                }
                pool->submit_lookahead_f32(B.basin_layer, q_ + (size_t) (i + m - 1) * hq, st_);
            }
            continue;
        }

        Kvq8 kq{}, vq{};
        uint16_t *kc = nullptr, *vc = nullptr;
        if (q4) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), 0};
            block_q4_0* kb = (block_q4_0*) seq_buf(r.seq, B.k_q4);
            block_q4_0* vb = (block_q4_0*) seq_buf(r.seq, B.v_q4);
            store_q4_at(k_ + (size_t) i * kv, kb, (int) kv, ai, m, 0, st_);
            store_q4_at(v_out + (size_t) i * kv, vb, (int) kv, ai, m, 0, st_);
            dequant_q4_to_q8(kb, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, m, st_, ai);
            dequant_q4_to_q8(vb, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, m, st_, ai);
        } else if (q8) {
            kq = {(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales), 0};
            vq = {(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales), 0};
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, 0, st_);
            store_q8_at(v_out + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, 0, st_);
        } else {
            kc = (uint16_t*) seq_buf(r.seq, B.keys);
            vc = (uint16_t*) seq_buf(r.seq, B.vals);
            store_f16_at(k_ + (size_t) i * kv, kc, (int) kv, ai, m, 0, st_);
            store_f16_at(v_out + (size_t) i * kv, vc, (int) kv, ai, m, 0, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(m);
        pos_ = keep;
        attend(q_ + (size_t) i * hq, kc, vc, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
               n_kv_, attn_scale_, st_, 0, 0, false, ai, sized, score_n_, kq, vq);
    }

    lin(B.wo, att_, ao_, n);
    if (B.bo.p) add_bias(fp(B.bo), ao_, n_embd_, n, st_);
}

void Nanbeige::dense_ffn(const Block& B, int il, int n, const void* xq_in, bool xq_is_half) {
    dense_ffn_fused(B.ffn_gate, B.ffn_up, B.ffn_down, xn_, xq_in, xq_is_half, fo_, n, /*gelu=*/false,
                    clamp_shexp_[(size_t) il]);
}

void Nanbeige::layer_head(Layer& L, int il, int n) {
    if (il == lo_) pending_ffn_add_ = false;
    const bool add_fo = std::exchange(pending_ffn_add_, false);
    Block& B = blocks_[(size_t) il];
    {
        SameX same(*this);
        bool attn_half = false;
        const void* const attn_xq =
            norm_proj_in(r_, add_fo ? fo_ : nullptr, fp(L.attn_norm), xn_, xq_, attn_half, n);
        dbg("attn_in", il, xn_, n_embd_);
        attn(B, il, pos_, n, attn_xq, attn_half);
    }
    dbg("attn", il, ao_, n_embd_);

    {
        SameX same(*this);
        bool ffn_half = false;
        const void* const ffn_xq = norm_proj_in(r_, ao_, fp(L.ffn_norm), xn_, xq_, ffn_half, n);
        dbg("ffn_in", il, xn_, n_embd_);
        dense_ffn(B, il, n, ffn_xq, ffn_half);
    }
    dbg("ffn", il, fo_, n_embd_);

    const bool at_loop_end = n_loops_ > 1 && ((il + 1) % n_phys_) == 0 && (il + 1) < n_layer_;
    const bool run_probe = probe_on_ && eval_wants_logits_ && n == 1 && il == n_phys_ - 1 && !rows_of_ &&
                           !recording_ && !block_pass_ && hi_ == n_layer_ && out_norm_.p && output_.p && d_probe_;
    const bool is_df2_tap = df2_ && !rows_of_ && !in_step_ && !in_co_read_ && !block_pass_ &&
                            il < (int) df2_tap_slot_.size() && df2_tap_slot_[(size_t) il] >= 0;
#if defined(STRATA_GPU_METAL)
    const bool layer_major_active = layer_major_read_;
#else
    const bool layer_major_active = false;
#endif
    const bool can_defer =
        whole_rec_ && !layer_major_active && !whole_chunk_end_ && !opt_.dump &&
        !rows_of_ && !in_step_ && n < kStageRows && xq_ != nullptr && il + 1 < hi_ &&
        !at_loop_end && !probe_on_ && !is_df2_tap;
    if (can_defer) {
        pending_ffn_add_ = true;
        return;
    }
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);

    if (at_loop_end && !skip_loop_final_norm_) {
        const Dev& lnorm = out_norm_.p ? out_norm_ : loop_norm_;
        // rms_norm_kernel marks x as __restrict__, so normalize into xn_ and copy back to r_.
        hip_xn_f16_rows_ = 0;
        rms_norm(r_, fp(lnorm), xn_, n_embd_, n, rms_eps_, st_);
        if (run_probe) {
            // xn_ already holds rms_norm(r_, output_norm); score Pass-1 logits before entering Pass 1.
            lin(output_, xn_, logits_, 1);
            likeliest(logits_, n_vocab_, d_probe_, st_);
            ck(cudaMemsetAsync(d_probe_ + 1, 0xff, sizeof(Likeliest), cs(st_)), "nanbeige probe sentinel");
            probe_pending_ = true;
        }
        copy2(xn_, r_, n * n_embd_, nullptr, nullptr, 0, st_);
        dbg("loop_norm", il, r_, n_embd_);
    } else if (run_probe) {
        hip_xn_f16_rows_ = 0;
        rms_norm(r_, fp(out_norm_), xn_, n_embd_, 1, rms_eps_, st_);
        lin(output_, xn_, logits_, 1);
        likeliest(logits_, n_vocab_, d_probe_, st_);
        ck(cudaMemsetAsync(d_probe_ + 1, 0xff, sizeof(Likeliest), cs(st_)), "nanbeige probe sentinel");
        probe_pending_ = true;
    }

    if (df2_ && !rows_of_ && !in_step_ && !in_co_read_ && !block_pass_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) record_df2_tap(slot, n);
    }
}

void Nanbeige::output_rows(int first, int rows, float* h) {
    if (h == xn_) hip_xn_f16_rows_ = 0;
    rms_norm(r_ + (size_t) first * (size_t) n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void Nanbeige::finish_logits(float* logits, int rows) {
    if (probe_on_ && probe_pending_ && rows == 1 && d_probe_) {
        // Safe inside tail_ graph capture (no sync); records final top-1 beside Pass-1 top-1.
        likeliest(logits, n_vocab_, d_probe_ + 1, st_);
    }
}

void Nanbeige::on_eval_done(int64_t pos0, int n) {
    if (probe_pending_) {
        probe_pending_ = false;
        if (probe_on_ && n == 1 && d_probe_ && h_probe_) {
            ck(cudaMemcpyAsync(h_probe_, d_probe_, 2 * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
               "nanbeige probe d2h");
            sync_st("nanbeige probe");
            if (h_probe_[1].token >= 0) {
                ++probe_total_;
                if (h_probe_[0].token == h_probe_[1].token) ++probe_match_;
            }
        }
    }
    if (!df2_ || n <= 0) return;
    ensure_df2_owner_for_pos(pos0);
    const bool defer_df2 =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (defer_df2) {
        if (df2_pending_n_ > 0) flush_df2_pending();
    } else if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? std::min(df2_ring_end_, pos0 + n) : (pos0 + n);
        if (pe > p0) {
            upload_df2_ring(p0, pe - p0);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    } else if (!in_read_ && n <= DFlash2Drafter::kLandingRows) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "nanbeige ev_df2_tap");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

}  // namespace strata::poly
