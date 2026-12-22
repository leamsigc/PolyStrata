// src/poly/spark25.cpp - the layers of spark2_5.  The reference for the math is llama.cpp's spark2_5 graph
// (engine/third_party/strata-llama/src/models/spark2-5.cpp, LLAMA_ROPE_TYPE_NEOX, LLM_FFN_GELU).
#include "spark25.hpp"

#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::poly {
namespace {

constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

bool is_int_or_bool(MetaType t) {
    switch (t) {
    case MetaType::BOOL:
    case MetaType::U8:
    case MetaType::I8:
    case MetaType::U16:
    case MetaType::I16:
    case MetaType::U32:
    case MetaType::I32:
    case MetaType::U64:
    case MetaType::I64:
        return true;
    default:
        return false;
    }
}

}  // namespace

void Spark25::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_full_ = 0;
    n_swa_ = 0;
    swa_wm_.clear();
    pending_ffn_add_ = false;
}

void Spark25::load_geometry() {
    check_tu_abi("spark25");
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };

    gelu_ = true;
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    need(n_kv_ > 0 && n_head_ % n_kv_ == 0, "bad attention.head_count_kv");
    need(head_dim_ > 0 && head_dim_ % 8 == 0 && head_dim_ <= 256, "bad attention.key_length");
    if (const MetaValue* vl = find("attention.value_length"))
        need((int) vl->u == head_dim_, "the attention's keys and values differ in length");

    const MetaValue& pattern = must("attention.sliding_window_pattern");
    need(pattern.type == MetaType::ARRAY && pattern.count == (uint64_t) n_layer_ &&
             pattern.items.size() == (size_t) n_layer_ && is_int_or_bool(pattern.elem),
         "bad attention.sliding_window_pattern");
    swa_.resize((size_t) n_layer_);
    bool any_swa = false;
    for (int il = 0; il < n_layer_; ++il) {
        const MetaValue& item = pattern.items[(size_t) il];
        need(is_int_or_bool(item.type), "bad attention.sliding_window_pattern element");
        swa_[(size_t) il] = item.u != 0 ? 1 : 0;
        any_swa = any_swa || swa_[(size_t) il] != 0;
    }
    const MetaValue* sw = find("attention.sliding_window");
    window_ = sw ? (int) sw->u : 0;
    need(!any_swa || window_ > 0, "bad attention.sliding_window");

    // Dual NeoX RoPE: Full layers use rope.dimension_count / rope.freq_base; SWA layers override with *_swa when present.
    const MetaValue* rot_full = find("rope.dimension_count");
    n_rot_full_ = rot_full ? (int) rot_full->u : head_dim_;
    const MetaValue* rot_swa = find("rope.dimension_count_swa");
    n_rot_swa_ = rot_swa ? (int) rot_swa->u : n_rot_full_;
    need(n_rot_full_ >= 0 && n_rot_full_ <= head_dim_ && n_rot_full_ % 2 == 0, "bad rope.dimension_count");
    need(n_rot_swa_ >= 0 && n_rot_swa_ <= head_dim_ && n_rot_swa_ % 2 == 0, "bad rope.dimension_count_swa");

    const float base_full = shape_f("rope.freq_base");
    const MetaValue* b_swa = find("rope.freq_base_swa");
    const float base_swa = b_swa ? (float) b_swa->num() : base_full;
    need(base_full > 0.f && base_swa > 0.f, "bad rope.freq_base");
    if (const MetaValue* rscale = find("rope.scaling.factor"))
        need(std::fabs((float) rscale->num() - 1.f) < 1e-6f, "rope.scaling.factor is not supported for spark2_5");
    theta_full_ = n_rot_full_ > 0 ? std::pow(base_full, -2.f / (float) n_rot_full_) : 1.f;
    theta_swa_ = n_rot_swa_ > 0 ? std::pow(base_swa, -2.f / (float) n_rot_swa_) : 1.f;

    need(!q8() || head_dim_ % 32 == 0, "--kv q8_0 needs head_dim to be a multiple of 32");
    if (q8()) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
}

void Spark25::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a) { return upload(tensor(il, n), blk(il, n), a, 1, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.moe = false;
    L.fixed = true;
    B.swa = swa_[(size_t) il] != 0;
    B.n_rot = B.swa ? n_rot_swa_ : n_rot_full_;
    B.theta = B.swa ? theta_swa_ : theta_full_;
    if (B.swa) ++n_swa_;
    else ++n_full_;

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    for (const char* bname : {"attn_qkv.bias", "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"}) {
        if (tensor(il, bname))
            throw std::runtime_error("unsupported model: unexpected bias tensor " + blk(il, bname));
    }
    const int64_t n_q = (int64_t) n_head_ * head_dim_;
    const int64_t n_k = (int64_t) n_kv_ * head_dim_;
    if (const TensorInfo* qkv = tensor(il, "attn_qkv.weight")) {
        B.wqkv = upload(qkv, blk(il, "attn_qkv.weight"), n_embd_, n_q + 2 * n_k, kAnyMat);
        if (B.wqkv.planar)
            throw std::logic_error(blk(il, "attn_qkv.weight") + ": planar repack is unsupported for sliced QKV");
        const size_t row_b = B.wqkv.type == kTypeF32                                       ? (size_t) n_embd_ * sizeof(float)
                             : (B.wqkv.type == kTypeBF16 || B.wqkv.type == kTypeF16) ? (size_t) n_embd_ * sizeof(uint16_t)
                                                                                     : strata::quant::row_bytes((int) B.wqkv.type, n_embd_);
        if (row_b == 0) throw std::runtime_error(blk(il, "attn_qkv.weight") + ": unknown row size");
        uint8_t* base = (uint8_t*) B.wqkv.p;
        B.wq = {base, B.wqkv.type, n_embd_, (int) n_q, B.wqkv.scale, B.wqkv.planar};
        B.wk = {base ? base + (size_t) n_q * row_b : nullptr, B.wqkv.type, n_embd_, (int) n_k, B.wqkv.scale,
                B.wqkv.planar};
        B.wv = {base ? base + (size_t) (n_q + n_k) * row_b : nullptr, B.wqkv.type, n_embd_, (int) n_k, B.wqkv.scale,
                B.wqkv.planar};
    } else {
        B.wq = mat("attn_q.weight", n_embd_, n_q);
        B.wk = mat("attn_k.weight", n_embd_, n_k);
        B.wv = mat("attn_v.weight", n_embd_, n_k);
    }
    B.wg = mat("attn_gate.weight", n_embd_, n_head_);
    B.wo = mat("attn_output.weight", n_q, n_embd_);

    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
}

void Spark25::alloc_caches() {
    ring_ = window_ > 0 ? std::min(opt_.max_context, window_ + rows_) : 0;
    keep_ = window_ > 0 ? std::min(window_, ring_) : 0;
    swa_wm_.ensure(std::max<int>({opt_.batch + 1, bound_ + 1, 1}));
    const size_t row = (size_t) n_kv_ * head_dim_;                                // codes, or fp16 values
    const size_t scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);   // a q8_0 row's scales
    if (q8()) {
        size_t codes = 0, all_scales = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il)
            if (runs(il) && blocks_[(size_t) il].swa) {
                codes += 2 * (size_t) ring_ * row;
                all_scales += 2 * (size_t) ring_ * scales;
            }
        uint8_t* rc = codes ? (uint8_t*) seq_alloc(codes, "the attention cache") : nullptr;
        uint8_t* rs = all_scales ? (uint8_t*) seq_alloc(all_scales, "the attention cache") : nullptr;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            if (B.swa) {
                B.k_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.k_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
                B.v_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.v_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
            } else {
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
            }
        }
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
        return;
    }
    size_t rings = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il)
        if (runs(il) && blocks_[(size_t) il].swa) rings += 2 * (size_t) ring_ * row;
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa) {
            B.keys = kv;
            kv += (size_t) ring_ * row;
            B.vals = kv;
            kv += (size_t) ring_ * row;
        } else {
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
}

void Spark25::assign_scratch() {
    const size_t n = (size_t) buf_rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    qkv_ = fbuf((size_t) (n_head_ + 2 * n_kv_) * head_dim_);
    att_ = fbuf(heads);
    gate_ = fbuf(n * n_head_);
#if defined(STRATA_GPU_SYCL)
    score_n_ = (size_t) chunk_ * n_head_ * opt_.max_context;
#else
    score_n_ = std::max((size_t) chunk_ * n_head_ * opt_.max_context,
                        attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
#endif
    score_ = fbuf(score_n_);
    if (buf_rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);
    if (buf_rows_ >= kStageRows && q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}

int Spark25::widest() const { return std::max({n_head_ * head_dim_, n_ff_, 256}); }

int Spark25::head_key(int il, int n) const { return blocks_[(size_t) il].swa ? 0 : room_key(n); }

size_t Spark25::card_row_bytes() const {
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_full_ * 2 * (code_row + scale_row);
}

void Spark25::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (n == 0) {
        sync_st("save rows");
        return;
    }
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa || !(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_s;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_s;
        } else {
            for (const uint16_t* cache : {B.keys, B.vals}) {
                ck(cudaMemcpyAsync(dst, (const uint8_t*) cache + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
                   "save rows");
                dst += n_c;
            }
        }
    }
    sync_st("save rows");
}

void Spark25::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    if (n == 0) return;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    const size_t sk_c = (size_t) (first - from) * code_row, sk_s = (size_t) (first - from) * scale_row;
    const size_t all_c = (size_t) count * code_row, all_s = (size_t) count * scale_row;
    bool copied = false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa || !(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            h2d((uint8_t*) B.k_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.k_scales + at_s, src + sk_s, n_s);
            src += all_s;
            h2d((uint8_t*) B.v_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.v_scales + at_s, src + sk_s, n_s);
            src += all_s;
            copied = true;
        } else {
            for (uint16_t* cache : {B.keys, B.vals}) {
                h2d((uint8_t*) cache + at_c, src + sk_c, n_c);
                src += all_c;
            }
            copied = true;
        }
    }
    if (copied) sync_st("load rows");
}

template <class F>
void Spark25::window_runs(int64_t pos, F&& f) const {
    if (keep_ <= 0 || ring_ <= 0) return;
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

size_t Spark25::extra_bytes() const {
    if (n_swa_ == 0 || keep_ <= 0) return 0;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_swa_ * 2 * (size_t) keep_ * (code_row + scale_row);
}

void Spark25::save_ring(int il, int64_t pos, uint8_t* rings) {
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t whole = 2 * (size_t) keep_ * (code_row + scale_row);
    uint8_t* dst = rings;
    for (int j = 0; j < il; ++j)
        if (runs(j) && blocks_[(size_t) j].swa) dst += whole;
    const Block& B = blocks_[(size_t) il];
    const auto copy_side = [&](const uint8_t* cache, size_t one_row) {
        std::memset(dst, 0, (size_t) keep_ * one_row);
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpyAsync(dst + slot * one_row, cache + at * one_row, m * one_row, cudaMemcpyDeviceToHost,
                               cs(st_)),
               "save state");
        });
        dst += (size_t) keep_ * one_row;
    };
    if (is_q8) {
        copy_side((const uint8_t*) B.k_codes, code_row);
        copy_side((const uint8_t*) B.k_scales, scale_row);
        copy_side((const uint8_t*) B.v_codes, code_row);
        copy_side((const uint8_t*) B.v_scales, scale_row);
        return;
    }
    copy_side((const uint8_t*) B.keys, code_row);
    copy_side((const uint8_t*) B.vals, code_row);
}

void Spark25::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!runs(il) || !blocks_[(size_t) il].swa) return;
    save_ring(il, pos, dst + state_n_ * sizeof(float));
}

void Spark25::save_extra_only(uint8_t* dst) {
    if (!dst || n_swa_ <= 0 || keep_ <= 0) return;
    for (int il = 0; il < (int) blocks_.size(); ++il)
        if (runs(il) && blocks_[(size_t) il].swa) save_ring(il, pos_, dst);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
}

bool Spark25::burst_needs_extra(int t) const {
    return extra_bytes() > 0 && swa_burst_needs_extra(pos_, t, ring_, keep_);
}

int64_t Spark25::live_trim_floor() const {
    int64_t local = INT64_MAX;
    if (state_n_ == 0 && !draft_) {
        local = (ring_ <= 0 || n_swa_ <= 0) ? (card_state_bytes() == 0 ? 0 : INT64_MAX)
                                            : swa_wm_.floor(bound_, keep_);
    }
    return next_ ? std::max(local, next_->live_trim_floor()) : local;
}

void Spark25::on_reset() {
    swa_wm_.reset(bound_);
    pending_ffn_add_ = false;
}

void Spark25::on_copy_seq(int from, int to) { swa_wm_.copy(to, from); }

void Spark25::on_seq_write(int seq, int64_t end_pos) {
    if (n_swa_ > 0) swa_wm_.note_write(seq, end_pos, ring_);
}

void Spark25::on_eval_abort() { pending_ffn_add_ = false; }

void Spark25::on_before_capture() { pending_ffn_add_ = false; }

void Spark25::on_end_capture() { pending_ffn_add_ = false; }

void Spark25::restore_extra_only(const uint8_t* src, int64_t pos) {
    if (!src || n_swa_ <= 0 || keep_ <= 0) return;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    bool copied = false;
    const auto load_ring = [&](uint8_t* cache, size_t one_row) {
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            h2d(cache + at * one_row, src + slot * one_row, m * one_row);
            copied = true;
        });
        src += (size_t) keep_ * one_row;
    };
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.swa) continue;
        if (is_q8) {
            load_ring((uint8_t*) B.k_codes, code_row);
            load_ring((uint8_t*) B.k_scales, scale_row);
            load_ring((uint8_t*) B.v_codes, code_row);
            load_ring((uint8_t*) B.v_scales, scale_row);
        } else {
            load_ring((uint8_t*) B.keys, code_row);
            load_ring((uint8_t*) B.vals, code_row);
        }
    }
    if (copied) sync_st("load state");
}

void Spark25::load_extra(const uint8_t* src, int64_t pos) {
    if (!src) {
        if (ring_ <= 0 || n_swa_ <= 0) return;
        if (pos > pos_) throw std::logic_error("load_state: live rewind position exceeds current pos()");
        if (pos < live_trim_floor())
            throw std::logic_error("load_state: live rewind position is below live_trim_floor()");
        return;
    }
    restore_extra_only(src, pos);
    if (ring_ > 0 && n_swa_ > 0) swa_wm_.note_load(bound_, pos, keep_);
}

void Spark25::store(const float* x, const Block& B, int64_t pos, int n, bool value) {
    const int width = n_kv_ * head_dim_;
    if (q8()) {
        int8_t* codes = value ? B.v_codes : B.k_codes;
        uint16_t* scales = value ? B.v_scales : B.k_scales;
        if (recording_) return store_q8_at(x, codes, scales, width, at_, n, B.swa ? ring_ : 0, st_);
        if (!B.swa) return store_q8(x, codes, scales, width, pos, n, st_);
        const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
        store_q8(x, codes, scales, width, at, head, st_);
        if (head < n) store_q8(x + (size_t) head * width, codes, scales, width, 0, n - head, st_);
        return;
    }
    uint16_t* cache = value ? B.vals : B.keys;
    if (recording_) return store_f16_at(x, cache, width, at_, n, B.swa ? ring_ : 0, st_);
    if (!B.swa) return store_f16(x, cache, width, pos, n, st_);
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_);
}

void Spark25::attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half) {
    if (rows_of_) return attn_rows(B, n, xq_in, xq_is_half);
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const bool fused_one = (n == 1 && B.wqkv.p != nullptr);
    {
        SameX same(*this);
        if (fused_one) {
            if (xq_is_half) lin_half(B.wqkv, xn_, qkv_, 1, xq_in);
            else lin(B.wqkv, xn_, qkv_, 1, xq_in);
        } else {
            if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
            else lin(B.wq, xn_, qraw_, n, xq_in);
            lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
        }
        if (xq_is_half) lin_half(B.wg, xn_, gate_, n, xq_in);
        else lin(B.wg, xn_, gate_, n, xq_in);
    }
    const float* qsrc = fused_one ? qkv_ : qraw_;
    const float* ksrc = fused_one ? qkv_ + hq : kraw_;
    const float* vsrc = fused_one ? qkv_ + hq + kv : v_;

    const long long* at = recording_ ? at_ : nullptr;
    const long long* rot = at ? at + 1 : nullptr;
    // eps = -1.f selects pure NeoX RoPE without per-head RMS norm (spark2_5 has no QK-norm).
    head_norm_rope(qsrc, head_dim_, nullptr, q_, head_dim_, n_head_, B.n_rot, B.theta, pos, n, -1.f, st_, nullptr,
                   nullptr, 1, rot);
    head_norm_rope(ksrc, head_dim_, nullptr, k_, head_dim_, n_kv_, B.n_rot, B.theta, pos, n, -1.f, st_, nullptr, nullptr,
                   1, rot);
    store(k_, B, pos, n, false);
    store(vsrc, B, pos, n, true);

    const float scale = 1.f / std::sqrt((float) head_dim_);
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool is_q8 = q8();
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    if (n >= kStageRows) {
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, score_n_, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_, window, ring, false, kq, vq, kw, vw,
                     is_q8 ? work_halves_ : 0);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, window, ring, false, at,
               !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n), score_n_, kq, vq);
    }
    mul_sigmoid(att_, gate_, head_dim_, n * n_head_, 1, true, st_);
    lin(B.wo, att_, ao_, n);
}

void Spark25::attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half) {
    {
        SameX same(*this);
        if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
        else lin(B.wq, xn_, qraw_, n, xq_in);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
        if (xq_is_half) lin_half(B.wg, xn_, gate_, n, xq_in);
        else lin(B.wg, xn_, gate_, n, xq_in);
    }
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
#if !defined(STRATA_GPU_SYCL)
    head_norm_rope_rows(qraw_, head_dim_, nullptr, q_, head_dim_, n_head_, B.n_rot, B.theta, n, -1.f, st_, 1, at_ + 1);
    head_norm_rope_rows(kraw_, head_dim_, nullptr, k_, head_dim_, n_kv_, B.n_rot, B.theta, n, -1.f, st_, 1, at_ + 1);
#else
    for (int i = 0; i < n; ++i) {
        const long long* ai = at_ + 2 * i;
        head_norm_rope(qraw_ + i * hq, head_dim_, nullptr, q_ + i * hq, head_dim_, n_head_, B.n_rot, B.theta, 0, 1,
                       -1.f, st_, nullptr, nullptr, 1, ai + 1);
        head_norm_rope(kraw_ + i * kv, head_dim_, nullptr, k_ + i * kv, head_dim_, n_kv_, B.n_rot, B.theta, 0, 1,
                       -1.f, st_, nullptr, nullptr, 1, ai + 1);
    }
#endif
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool is_q8 = q8();
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        uint16_t* kch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.keys);
        uint16_t* vch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.vals);
        const Kvq8 kq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)}
                              : Kvq8{};
        const Kvq8 vq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)}
                              : Kvq8{};
        if (is_q8) {
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, 1, ring, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, 1, ring, st_);
        } else {
            store_f16_at(k_ + i * kv, kch, (int) kv, ai, 1, ring, st_);
            store_f16_at(v_ + i * kv, vch, (int) kv, ai, 1, ring, st_);
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = B.swa ? std::min(window_, opt_.max_context) : room(1);
        pos_ = keep;
        attend(q_ + i * hq, kch, vch, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               window, ring, false, ai, sized, score_n_, kq, vq);
    }
    mul_sigmoid(att_, gate_, head_dim_, n * n_head_, 1, true, st_);
    lin(B.wo, att_, ao_, n);
}

void Spark25::layer_head(Layer& L, int il, int n) {
    if (il == lo_) pending_ffn_add_ = false;
    const bool add_fo = std::exchange(pending_ffn_add_, false);
    Block& B = blocks_[(size_t) il];
    {
        SameX same(*this);
        bool attn_half = false;
        const void* const attn_xq =
            norm_proj_in(r_, add_fo ? fo_ : nullptr, fp(L.attn_norm), xn_, xq_, attn_half, n);
        dbg("attn_in", il, xn_, n_embd_);
        attn(B, pos_, n, attn_xq, attn_half);
    }
    dbg("attn", il, ao_, n_embd_);

    {
        SameX same(*this);
        bool ffn_half = false;
        const void* const ffn_xq = norm_proj_in(r_, ao_, fp(L.ffn_norm), xn_, xq_, ffn_half, n);
        dbg("ffn_in", il, xn_, n_embd_);
        dense_ffn_fused(B.ffn_gate, B.ffn_up, B.ffn_down, xn_, ffn_xq, ffn_half, fo_, n, /*gelu=*/true);
    }
    dbg("ffn", il, fo_, n_embd_);
#if defined(STRATA_GPU_METAL)
    const bool layer_major_active = layer_major_read_;
#else
    const bool layer_major_active = false;
#endif
    const bool can_defer =
        whole_rec_ && !layer_major_active && !whole_chunk_end_ && !opt_.dump &&
        !rows_of_ && !in_step_ && n < kStageRows && xq_ != nullptr && il + 1 < hi_;
    if (can_defer) {
        pending_ffn_add_ = true;
        return;
    }
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
}

void Spark25::output_rows(int first, int rows, float* h) {
    if (h == xn_) hip_xn_f16_rows_ = 0;
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

}  // namespace strata::poly
