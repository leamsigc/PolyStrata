// src/poly/spark25_test.cpp - synthetic end-to-end verification for Spark 2.5 (spark2_5):
//   1. Independent CPU FP64 layer-by-layer reference parity across FP16 KV, Q8_0 KV, and Metal KvFmt::kAuto -> kQ8_0
//      (covering 3:1 SWA + Full GQA, dual pure NeoX RoPE n_rot=64/256 with no QK-norm, BF16 head-wise sigmoid
//      attn_gate, GeGLU FFN, fused attn_qkv vs split attn_q/k/v, and untied vs tied output.weight).
//   2. One-shot prefill (n >= kStageRows, exercising mmq_ + attend_batch) vs chunked prefill vs 1-token step parity
//      crossing SWA window and ring wrap boundaries, plus window()/keep() and burst_window()/burst_keep() parity.
//   3. Arbitrary-token-boundary Radix/prefix snapshot save -> pollute -> restore -> continue decode (both direct
//      save_rows/save_state and read() Mark checkpoints) past SWA window and ring wrap, asserting max_err == 0.0f.
//   4. --batch 2 concurrent multi-sequence step() parity vs independent solo engines (FP16 KV & Q8_0 KV).
//   5. Pure-dense / MoE engine isolation: compact SWA ring sizing, pure F32 rs_ co-read setup, Metal BF16 dense_tiles,
//      and MoE --no-gpu-experts + --stage-fit non-regression (zero staging / mmq_ / moe_tiles_).
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "gguf_types.hpp"
#include "regression_fixture.hpp"
#include "spark25.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

struct Spark25TestAccess {
    static int ring(const Spark25& s) { return s.ring_; }
    static int keep(const Spark25& s) { return s.keep_; }
    static int window(const Spark25& s) { return s.window_; }
    static int n_swa(const Spark25& s) { return s.n_swa_; }
    static int n_full(const Spark25& s) { return s.n_full_; }
    static bool has_mmq(const Engine& e) { return e.mmq_ != nullptr; }
    static bool moe_tiles(const Engine& e) { return e.moe_tiles_; }
    static bool has_stage(const Engine& e) { return e.stage_ != nullptr; }
    static size_t stage_bytes(const Engine& e) { return e.stage_bytes_; }
    static bool has_mqx(const Engine& e) { return e.mqx_ != nullptr; }
    static bool has_hf(const Engine& e) { return e.hf_ != nullptr; }
    static bool has_rs(const Engine& e) { return e.rs_ != nullptr; }
    static int n_moe(const Engine& e) { return e.n_moe_; }
    static int rows(const Engine& e) { return e.rows_; }
    static int read_rows(const Engine& e) { return e.read_rows_; }
};

}  // namespace strata::poly

namespace {

using namespace strata::poly;
namespace fs = std::filesystem;

#define CHECK(cond, msg)                                                                                            \
    do {                                                                                                            \
        if (!(cond)) {                                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                  \
            throw std::runtime_error(msg);                                                                          \
        }                                                                                                           \
    } while (0)

// Minimal GGUF v3 writer supporting BOOL arrays (matching real spark2_5.attention.sliding_window_pattern),
// UINT32/FLOAT32/STRING/UINT32-ARRAY metadata, and F32/BF16/Q8_0 tensors.
class MiniGguf {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;
    static constexpr uint32_t kTypeBF16 = 30;

    void add_u32(const std::string& k, uint32_t v) {
        std::vector<uint8_t> b;
        put_u32(b, v);
        kv_.push_back({k, 4u, std::move(b)});
    }
    void add_f32(const std::string& k, float v) {
        std::vector<uint8_t> b;
        put_f32(b, v);
        kv_.push_back({k, 6u, std::move(b)});
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_bool_arr(const std::string& k, const std::vector<uint8_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 7u);  // GGUF_TYPE_BOOL
        put_u64(b, (uint64_t) v.size());
        for (uint8_t x : v) b.push_back(x ? 1u : 0u);
        kv_.push_back({k, 9u, std::move(b)});
    }
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);  // GGUF_TYPE_UINT32
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }
    void add_bf16_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t b = bf16_of(vals[i]);
            std::memcpy(raw.data() + i * 2, &b, 2);
        }
        tensors_.push_back({name, std::move(dims), kTypeBF16, std::move(raw)});
    }
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        CHECK(vals.size() % 32 == 0, "Q8_0 tensor size must be a multiple of 32");
        const size_t nblk = vals.size() / 32;
        std::vector<uint8_t> raw(nblk * 34, 0);
        for (size_t b = 0; b < nblk; ++b) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[b * 32 + j]));
            const float d = amax / 127.f;
            const uint16_t d16 = strata::quant::fp32_to_fp16(d);
            const float rd = strata::quant::fp16_to_fp32(d16);
            const float inv = rd > 0.f ? 1.f / rd : 0.f;
            uint8_t* dst = raw.data() + b * 34;
            std::memcpy(dst, &d16, 2);
            for (int j = 0; j < 32; ++j) {
                const int q = std::clamp((int) std::lrintf(vals[b * 32 + j] * inv), -127, 127);
                dst[2 + j] = (uint8_t) (int8_t) q;
            }
        }
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::move(raw)});
    }

    void write(const fs::path& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3u);
        put_u64(hdr, (uint64_t) tensors_.size());
        put_u64(hdr, (uint64_t) kv_.size());
        for (const auto& kv : kv_) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t off = 0;
        for (const auto& t : tensors_) {
            put_str(hdr, t.name);
            put_u32(hdr, (uint32_t) t.dims.size());
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, t.type);
            put_u64(hdr, off);
            off += align32((uint64_t) t.data.size());
        }
        const size_t data_start = (size_t) align32((uint64_t) hdr.size());
        hdr.resize(data_start, 0);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        CHECK((bool) out, "cannot open GGUF output path");
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty())
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        CHECK((bool) out, "failed writing synthetic GGUF");
    }

private:
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
    };

    static uint64_t align32(uint64_t v) { return (v + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xffu));
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xffu));
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(b, u);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;
};

// Deterministic pseudo-random tensor generator with controlled dynamic range.
std::vector<float> make_weights(size_t n, uint32_t seed, float scale, float bias = 0.f) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((s >> 8) & 0xffffffu) / float(0x800000u) - 1.f;
        out[i] = bias + scale * u;
    }
    return out;
}

float round_bf16_f32(float x) {
    return strata::quant::f32_from_bits((uint32_t) bf16_of(x) << 16);
}

struct SparkSpec {
    int n_layer = 4;
    int n_embd = 128;
    int n_ff = 256;
    int n_head = 4;
    int n_kv = 2;
    int head_dim = 256;       // matches Spark-X2.6-4B head_dim so partial n_rot=64 & SWA n_rot=256 are exact
    int n_vocab = 64;
    int window = 8;
    int n_rot_full = 64;
    int n_rot_swa = 256;
    float freq_base_full = 5000000.f;
    float freq_base_swa = 10000.f;
    float rms_eps = 1e-6f;
    std::vector<uint8_t> swa_pattern = {1, 1, 1, 0};  // 3:1 SWA : Full
};

struct SparkWeights {
    SparkSpec sp;
    std::vector<float> tok_embd;      // [n_vocab, n_embd]
    std::vector<float> out_norm;      // [n_embd]
    std::vector<float> output;        // [n_vocab, n_embd]
    struct LayerW {
        std::vector<float> attn_norm;  // [n_embd]
        std::vector<float> wq;         // [n_head * head_dim, n_embd]
        std::vector<float> wk;         // [n_kv * head_dim, n_embd]
        std::vector<float> wv;         // [n_kv * head_dim, n_embd]
        std::vector<float> wg;         // [n_head, n_embd]
        std::vector<float> wo;         // [n_embd, n_head * head_dim]
        std::vector<float> ffn_norm;   // [n_embd]
        std::vector<float> ffn_gate;   // [n_ff, n_embd]
        std::vector<float> ffn_up;     // [n_ff, n_embd]
        std::vector<float> ffn_down;   // [n_embd, n_ff]
    };
    std::vector<LayerW> layers;
};

SparkWeights generate_spark_weights(const SparkSpec& sp, bool gate_bf16) {
    SparkWeights w;
    w.sp = sp;
    const size_t nq = (size_t) sp.n_head * sp.head_dim;
    const size_t nk = (size_t) sp.n_kv * sp.head_dim;
    const float inv_e = 1.f / std::sqrt((float) sp.n_embd);
    const float inv_q = 1.f / std::sqrt((float) nq);
    const float inv_ff = 1.f / std::sqrt((float) sp.n_ff);

    w.tok_embd = make_weights((size_t) sp.n_vocab * sp.n_embd, 1001u, 0.35f);
    w.out_norm = make_weights((size_t) sp.n_embd, 1002u, 0.15f, 1.0f);
    w.output = make_weights((size_t) sp.n_vocab * sp.n_embd, 1003u, 0.25f * inv_e);

    w.layers.resize((size_t) sp.n_layer);
    for (int il = 0; il < sp.n_layer; ++il) {
        const uint32_t base = 2000u + (uint32_t) il * 100u;
        auto& L = w.layers[(size_t) il];
        L.attn_norm = make_weights((size_t) sp.n_embd, base + 1u, 0.15f, 1.0f);
        L.wq = make_weights(nq * sp.n_embd, base + 2u, 0.40f * inv_e);
        L.wk = make_weights(nk * sp.n_embd, base + 3u, 0.40f * inv_e);
        L.wv = make_weights(nk * sp.n_embd, base + 4u, 0.40f * inv_e);
        L.wg = make_weights((size_t) sp.n_head * sp.n_embd, base + 5u, 0.80f * inv_e);
        if (gate_bf16) {
            for (float& v : L.wg) v = round_bf16_f32(v);
        }
        L.wo = make_weights((size_t) sp.n_embd * nq, base + 6u, 0.40f * inv_q);
        L.ffn_norm = make_weights((size_t) sp.n_embd, base + 7u, 0.15f, 1.0f);
        L.ffn_gate = make_weights((size_t) sp.n_ff * sp.n_embd, base + 8u, 0.45f * inv_e);
        L.ffn_up = make_weights((size_t) sp.n_ff * sp.n_embd, base + 9u, 0.45f * inv_e);
        L.ffn_down = make_weights((size_t) sp.n_embd * sp.n_ff, base + 10u, 0.45f * inv_ff);
    }
    return w;
}

void write_spark_gguf(const fs::path& path, const SparkWeights& w, bool fused_qkv, bool tied_output,
                      bool quant_q8, bool gate_bf16, bool bool_pattern = true, bool scalar_pattern = false,
                      bool inject_qkv_bias = false) {
    const SparkSpec& sp = w.sp;
    MiniGguf g;
    g.add_str("general.architecture", "spark2_5");
    g.add_u32("spark2_5.block_count", (uint32_t) sp.n_layer);
    g.add_u32("spark2_5.embedding_length", (uint32_t) sp.n_embd);
    g.add_u32("spark2_5.feed_forward_length", (uint32_t) sp.n_ff);
    g.add_u32("spark2_5.vocab_size", (uint32_t) sp.n_vocab);
    g.add_u32("spark2_5.attention.head_count", (uint32_t) sp.n_head);
    g.add_u32("spark2_5.attention.head_count_kv", (uint32_t) sp.n_kv);
    g.add_u32("spark2_5.attention.key_length", (uint32_t) sp.head_dim);
    g.add_u32("spark2_5.attention.value_length", (uint32_t) sp.head_dim);
    g.add_f32("spark2_5.attention.layer_norm_rms_epsilon", sp.rms_eps);
    g.add_u32("spark2_5.attention.sliding_window", (uint32_t) sp.window);
    if (scalar_pattern) {
        g.add_u32("spark2_5.attention.sliding_window_pattern", 4u);
    } else if (bool_pattern) {
        g.add_bool_arr("spark2_5.attention.sliding_window_pattern", sp.swa_pattern);
    } else {
        std::vector<uint32_t> u32p(sp.swa_pattern.begin(), sp.swa_pattern.end());
        g.add_u32_arr("spark2_5.attention.sliding_window_pattern", u32p);
    }
    g.add_u32("spark2_5.rope.dimension_count", (uint32_t) sp.n_rot_full);
    g.add_f32("spark2_5.rope.freq_base", sp.freq_base_full);
    g.add_u32("spark2_5.rope.dimension_count_swa", (uint32_t) sp.n_rot_swa);
    g.add_f32("spark2_5.rope.freq_base_swa", sp.freq_base_swa);

    auto add_mat = [&](const std::string& name, uint64_t n_in, uint64_t n_out, const std::vector<float>& vals) {
        if (quant_q8) g.add_q8_0_tensor(name, {n_in, n_out}, vals);
        else g.add_f32_tensor(name, {n_in, n_out}, vals);
    };

    add_mat("token_embd.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_vocab, w.tok_embd);
    g.add_f32_tensor("output_norm.weight", {(uint64_t) sp.n_embd}, w.out_norm);
    if (!tied_output) {
        add_mat("output.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_vocab, w.output);
    }

    const uint64_t nq = (uint64_t) sp.n_head * sp.head_dim;
    const uint64_t nk = (uint64_t) sp.n_kv * sp.head_dim;
    for (int il = 0; il < sp.n_layer; ++il) {
        const auto& L = w.layers[(size_t) il];
        const std::string p = "blk." + std::to_string(il) + ".";
        g.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) sp.n_embd}, L.attn_norm);
        if (fused_qkv) {
            std::vector<float> qkv;
            qkv.reserve(L.wq.size() + L.wk.size() + L.wv.size());
            qkv.insert(qkv.end(), L.wq.begin(), L.wq.end());
            qkv.insert(qkv.end(), L.wk.begin(), L.wk.end());
            qkv.insert(qkv.end(), L.wv.begin(), L.wv.end());
            add_mat(p + "attn_qkv.weight", (uint64_t) sp.n_embd, nq + 2 * nk, qkv);
            if (inject_qkv_bias && il == 0) {
                g.add_f32_tensor(p + "attn_qkv.bias", {nq + 2 * nk}, std::vector<float>((size_t) (nq + 2 * nk), 0.f));
            }
        } else {
            add_mat(p + "attn_q.weight", (uint64_t) sp.n_embd, nq, L.wq);
            add_mat(p + "attn_k.weight", (uint64_t) sp.n_embd, nk, L.wk);
            add_mat(p + "attn_v.weight", (uint64_t) sp.n_embd, nk, L.wv);
        }
        if (gate_bf16) g.add_bf16_tensor(p + "attn_gate.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_head}, L.wg);
        else g.add_f32_tensor(p + "attn_gate.weight", {(uint64_t) sp.n_embd, (uint64_t) sp.n_head}, L.wg);
        add_mat(p + "attn_output.weight", nq, (uint64_t) sp.n_embd, L.wo);

        g.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) sp.n_embd}, L.ffn_norm);
        add_mat(p + "ffn_gate.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_ff, L.ffn_gate);
        add_mat(p + "ffn_up.weight", (uint64_t) sp.n_embd, (uint64_t) sp.n_ff, L.ffn_up);
        add_mat(p + "ffn_down.weight", (uint64_t) sp.n_ff, (uint64_t) sp.n_embd, L.ffn_down);
    }
    g.write(path);
}

// Independent CPU FP64 reference matching llama.cpp spark2-5.cpp:
//   * Pre-attention RMSNorm (no QK-norm, no post-norm)
//   * Pure NeoX RoPE with dual parameters (Full: n_rot_full/freq_base_full, SWA: n_rot_swa/freq_base_swa)
//   * Causal GQA attention (SWA window = [max(0, pos - window + 1), pos]; Full = [0, pos])
//   * Head-wise sigmoid output gate on attn_inp (post-attn_norm) broadcast across head_dim
//   * Pre-FFN RMSNorm -> GeGLU (tanh-approx GELU, matching ggml_gelu_f32 / LLM_FFN_GELU) -> ffn_down
//   * Output RMSNorm -> output.weight (or tied token_embd.weight)
class Spark25Ref {
public:
    Spark25Ref(const SparkWeights& w, bool tied_output) : w_(w), tied_(tied_output) {
        k_cache_.resize((size_t) w_.sp.n_layer);
        v_cache_.resize((size_t) w_.sp.n_layer);
    }

    std::vector<float> step(int32_t tok) {
        const SparkSpec& sp = w_.sp;
        const int pos = pos_++;
        std::vector<double> r((size_t) sp.n_embd);
        for (int i = 0; i < sp.n_embd; ++i) r[(size_t) i] = w_.tok_embd[(size_t) tok * sp.n_embd + i];

        const int nq = sp.n_head * sp.head_dim;
        const int nk = sp.n_kv * sp.head_dim;
        const int gqa = sp.n_head / sp.n_kv;
        const double attn_scale = 1.0 / std::sqrt((double) sp.head_dim);

        for (int il = 0; il < sp.n_layer; ++il) {
            const auto& L = w_.layers[(size_t) il];
            const bool swa = sp.swa_pattern[(size_t) il] != 0;
            const int n_rot = swa ? sp.n_rot_swa : sp.n_rot_full;
            const double fbase = swa ? (double) sp.freq_base_swa : (double) sp.freq_base_full;

            // Pre-attention RMSNorm
            std::vector<double> xn = rms_norm(r, L.attn_norm, sp.rms_eps);
            std::vector<double> q = matvec(L.wq, xn, sp.n_embd, nq);
            std::vector<double> k = matvec(L.wk, xn, sp.n_embd, nk);
            std::vector<double> v = matvec(L.wv, xn, sp.n_embd, nk);
            std::vector<double> gate = matvec(L.wg, xn, sp.n_embd, sp.n_head);

            // Pure NeoX RoPE (no QK-norm)
            apply_neox_rope(q, sp.n_head, sp.head_dim, n_rot, fbase, pos);
            apply_neox_rope(k, sp.n_kv, sp.head_dim, n_rot, fbase, pos);

            k_cache_[(size_t) il].push_back(k);
            v_cache_[(size_t) il].push_back(v);

            // Causal GQA attention
            const int lo = swa ? std::max(0, pos - sp.window + 1) : 0;
            const int len = pos - lo + 1;
            std::vector<double> att((size_t) nq, 0.0);
            std::vector<double> scores((size_t) len);
            for (int h = 0; h < sp.n_head; ++h) {
                const int kh = h / gqa;
                double smax = -std::numeric_limits<double>::infinity();
                for (int t = 0; t < len; ++t) {
                    const auto& kt = k_cache_[(size_t) il][(size_t) (lo + t)];
                    double dot = 0.0;
                    for (int d = 0; d < sp.head_dim; ++d)
                        dot += q[(size_t) h * sp.head_dim + d] * kt[(size_t) kh * sp.head_dim + d];
                    scores[(size_t) t] = dot * attn_scale;
                    smax = std::max(smax, scores[(size_t) t]);
                }
                double ssum = 0.0;
                for (int t = 0; t < len; ++t) {
                    scores[(size_t) t] = std::exp(scores[(size_t) t] - smax);
                    ssum += scores[(size_t) t];
                }
                const double gsig = 1.0 / (1.0 + std::exp(-gate[(size_t) h]));
                for (int d = 0; d < sp.head_dim; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < len; ++t) {
                        const auto& vt = v_cache_[(size_t) il][(size_t) (lo + t)];
                        acc += (scores[(size_t) t] / ssum) * vt[(size_t) kh * sp.head_dim + d];
                    }
                    att[(size_t) h * sp.head_dim + d] = acc * gsig;
                }
            }
            std::vector<double> ao = matvec(L.wo, att, nq, sp.n_embd);
            for (int i = 0; i < sp.n_embd; ++i) r[(size_t) i] += ao[(size_t) i];

            // Pre-FFN RMSNorm -> GeGLU -> ffn_down
            xn = rms_norm(r, L.ffn_norm, sp.rms_eps);
            std::vector<double> fg = matvec(L.ffn_gate, xn, sp.n_embd, sp.n_ff);
            std::vector<double> fu = matvec(L.ffn_up, xn, sp.n_embd, sp.n_ff);
            std::vector<double> fh((size_t) sp.n_ff);
            constexpr double kSqrt2OverPi = 0.79788456080286535588;
            constexpr double kC = 0.044715;
            for (int i = 0; i < sp.n_ff; ++i) {
                const double x = fg[(size_t) i];
                const double gelu = 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * x * (1.0 + kC * x * x)));
                fh[(size_t) i] = gelu * fu[(size_t) i];
            }
            std::vector<double> fo = matvec(L.ffn_down, fh, sp.n_ff, sp.n_embd);
            for (int i = 0; i < sp.n_embd; ++i) r[(size_t) i] += fo[(size_t) i];
        }

        std::vector<double> xn = rms_norm(r, w_.out_norm, sp.rms_eps);
        const auto& head = tied_ ? w_.tok_embd : w_.output;
        std::vector<double> lg = matvec(head, xn, sp.n_embd, sp.n_vocab);
        std::vector<float> out((size_t) sp.n_vocab);
        for (int i = 0; i < sp.n_vocab; ++i) out[(size_t) i] = (float) lg[(size_t) i];
        return out;
    }

private:
    static std::vector<double> rms_norm(const std::vector<double>& x, const std::vector<float>& w, float eps) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double inv = 1.0 / std::sqrt(ss / (double) x.size() + (double) eps);
        std::vector<double> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * (double) w[i];
        return y;
    }
    static std::vector<double> matvec(const std::vector<float>& W, const std::vector<double>& x, int n_in, int n_out) {
        std::vector<double> y((size_t) n_out, 0.0);
        for (int r = 0; r < n_out; ++r) {
            double s = 0.0;
            const float* row = W.data() + (size_t) r * n_in;
            for (int c = 0; c < n_in; ++c) s += (double) row[c] * x[(size_t) c];
            y[(size_t) r] = s;
        }
        return y;
    }
    static void apply_neox_rope(std::vector<double>& x, int heads, int dim, int n_rot, double fbase, int pos) {
        const int half = n_rot / 2;
        for (int h = 0; h < heads; ++h) {
            double* v = x.data() + (size_t) h * dim;
            for (int i = 0; i < half; ++i) {
                const double theta = (double) pos * std::pow(fbase, -2.0 * (double) i / (double) n_rot);
                const double c = std::cos(theta), s = std::sin(theta);
                const double x0 = v[i], x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    }

    const SparkWeights& w_;
    bool tied_ = false;
    int pos_ = 0;
    std::vector<std::vector<std::vector<double>>> k_cache_, v_cache_;
};

float max_abs_diff(const float* a, const float* b, int n) {
    float mx = 0.f;
    for (int i = 0; i < n; ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit encountered");
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int argmax_of(const float* a, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (a[i] > a[best]) best = i;
    return best;
}

std::vector<float> copy_logits(const float* p, int n) {
    return std::vector<float>(p, p + n);
}

#if !defined(STRATA_GPU_SYCL)
// Tiny 2-layer LFM2-MoE GGUF (matching engine/metal/poly_tests/tiny_model_fixture.cpp) for MoE --no-gpu-experts check.
void write_tiny_lfm2moe_gguf(const fs::path& path) {
    constexpr int kEmbd = 256, kVocab = 64, kFfExp = 256, kExp = 4, kUsed = 2, kHead = 4, kDim = 64;
    MiniGguf g;
    g.add_str("general.architecture", "lfm2moe");
    g.add_u32("lfm2moe.block_count", 2u);
    g.add_u32("lfm2moe.embedding_length", kEmbd);
    g.add_u32("lfm2moe.vocab_size", kVocab);
    g.add_u32("lfm2moe.expert_count", kExp);
    g.add_u32("lfm2moe.expert_used_count", kUsed);
    g.add_u32("lfm2moe.expert_feed_forward_length", kFfExp);
    g.add_u32("lfm2moe.attention.head_count", kHead);
    g.add_u32_arr("lfm2moe.attention.head_count_kv", {0u, 1u});
    g.add_u32("lfm2moe.shortconv.l_cache", 3u);
    g.add_u32("lfm2moe.expert_gating_func", 2u);
    g.add_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5f);
    g.add_f32("lfm2moe.rope.freq_base", 10000.f);

    uint32_t seed = 9000u;
    auto q8 = [&](const std::string& name, std::vector<uint64_t> dims) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        g.add_q8_0_tensor(name, std::move(dims), make_weights((size_t) elems, ++seed, 0.03f));
    };
    auto f32 = [&](const std::string& name, std::vector<uint64_t> dims, bool ones = false) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        g.add_f32_tensor(name, std::move(dims),
                         ones ? std::vector<float>((size_t) elems, 1.f) : make_weights((size_t) elems, ++seed, 0.03f));
    };

    q8("token_embd.weight", {kEmbd, kVocab});
    f32("token_embd_norm.weight", {kEmbd}, true);
    q8("output.weight", {kEmbd, kVocab});
    for (int il = 0; il < 2; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        f32(p + "attn_norm.weight", {kEmbd}, true);
        f32(p + "ffn_norm.weight", {kEmbd}, true);
        if (il == 0) {
            q8(p + "shortconv.in_proj.weight", {kEmbd, 3 * kEmbd});
            f32(p + "shortconv.conv.weight", {3, kEmbd});
            q8(p + "shortconv.out_proj.weight", {kEmbd, kEmbd});
        } else {
            q8(p + "attn_q.weight", {kEmbd, kHead * kDim});
            q8(p + "attn_k.weight", {kEmbd, kDim});
            q8(p + "attn_v.weight", {kEmbd, kDim});
            q8(p + "attn_output.weight", {kHead * kDim, kEmbd});
            f32(p + "attn_q_norm.weight", {kDim}, true);
            f32(p + "attn_k_norm.weight", {kDim}, true);
        }
        f32(p + "ffn_gate_inp.weight", {kEmbd, kExp});
        q8(p + "ffn_gate_up_exps.weight", {kEmbd, 2 * kFfExp, kExp});
        q8(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp});
        f32(p + "exp_probs_b.bias", {kExp});
    }
    g.write(path);
}
#endif

Options base_opts(const fs::path& model, KvFmt kv, int max_ctx = 128, int prompt_batch = 64) {
    Options o;
    o.model = model.string();
    o.max_context = max_ctx;
    o.prompt_batch = prompt_batch;
    o.kv_format = kv;
    o.window = 4;
    o.draft = false;
    return o;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "poly_spark25_test: no GPU device available, skipping (77)\n");
        return 77;
    }

    try {
        test::TempDir tmp;
        const SparkSpec sp;
        const SparkWeights w_bf16 = generate_spark_weights(sp, /*gate_bf16=*/true);
        const SparkWeights w_f32 = generate_spark_weights(sp, /*gate_bf16=*/false);

        const fs::path p_fused_f32 = tmp.path / "spark25_fused_f32.gguf";
        const fs::path p_split_f32 = tmp.path / "spark25_split_f32.gguf";
        const fs::path p_tied_f32 = tmp.path / "spark25_tied_f32.gguf";
        const fs::path p_fused_q8 = tmp.path / "spark25_fused_q8.gguf";
        const fs::path p_pure_f32 = tmp.path / "spark25_pure_f32.gguf";
#if !defined(STRATA_GPU_SYCL)
        const fs::path p_lfm_moe = tmp.path / "tiny_lfm2moe.gguf";
#endif

        write_spark_gguf(p_fused_f32, w_bf16, /*fused=*/true, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/true, true);
        write_spark_gguf(p_split_f32, w_bf16, /*fused=*/false, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/true, false);
        write_spark_gguf(p_tied_f32, w_bf16, /*fused=*/true, /*tied=*/true, /*q8=*/false, /*gate_bf16=*/true, true);
        write_spark_gguf(p_fused_q8, w_bf16, /*fused=*/true, /*tied=*/false, /*q8=*/true, /*gate_bf16=*/true, true);
        write_spark_gguf(p_pure_f32, w_f32, /*fused=*/true, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/false, true);
#if !defined(STRATA_GPU_SYCL)
        write_tiny_lfm2moe_gguf(p_lfm_moe);
#endif

        std::vector<int32_t> prompt52(52);
        for (int i = 0; i < 52; ++i) prompt52[(size_t) i] = (i * 13 + 5) % sp.n_vocab;
        const std::vector<int32_t>& prompt40 = prompt52;

        // -----------------------------------------------------------------------------------------
        // 1. CPU FP64 Reference Parity: FP16 KV, Q8_0 KV, Metal KvFmt::kAuto -> kQ8_0, and layout
        // -----------------------------------------------------------------------------------------
        std::vector<std::vector<float>> ref_untied(40), ref_tied(40);
        {
            Spark25Ref r0(w_bf16, /*tied=*/false), r1(w_bf16, /*tied=*/true);
            for (int i = 0; i < 40; ++i) {
                ref_untied[(size_t) i] = r0.step(prompt40[(size_t) i]);
                ref_tied[(size_t) i] = r1.step(prompt40[(size_t) i]);
            }
        }
        {
            auto eng_fp16 = Engine::open(base_opts(p_fused_f32, KvFmt::kFp16, 128, 16));
            const auto* s = dynamic_cast<const Spark25*>(eng_fp16.get());
            CHECK(s != nullptr, "spark2_5 should instantiate Spark25");
            CHECK(Spark25TestAccess::n_swa(*s) == 3 && Spark25TestAccess::n_full(*s) == 1, "3:1 SWA/Full layer split");
            CHECK(Spark25TestAccess::ring(*s) == std::min(128, sp.window + 16), "compact SWA ring sizing");
            CHECK(Spark25TestAccess::keep(*s) == sp.window, "SWA keep_ equals window_");
            CHECK(!Spark25TestAccess::moe_tiles(*eng_fp16), "dense model must have moe_tiles_ == false");
            CHECK(!Spark25TestAccess::has_stage(*eng_fp16) && Spark25TestAccess::stage_bytes(*eng_fp16) == 0,
                  "dense model must not allocate MoE staging");
            CHECK(Spark25TestAccess::n_moe(*eng_fp16) == 0, "dense model must have n_moe_ == 0");

            float worst_fp16 = 0.f;
            for (int i = 0; i < 24; ++i) {
                eng_fp16->eval(&prompt40[(size_t) i], 1, true);
                const float err = max_abs_diff(eng_fp16->logits(), ref_untied[(size_t) i].data(), sp.n_vocab);
                worst_fp16 = std::max(worst_fp16, err);
                CHECK(argmax_of(eng_fp16->logits(), sp.n_vocab) == argmax_of(ref_untied[(size_t) i].data(), sp.n_vocab),
                      "FP16 KV top-1 mismatch vs CPU FP64 ref");
            }
            std::fprintf(stderr, "[1a] FP16 KV vs FP64 ref (24 steps, 3:1 SWA+Full): max_err=%.3e\n", worst_fp16);
            CHECK(worst_fp16 < 2e-3f, "FP16 KV max_err vs FP64 ref exceeded 2e-3");

#if !defined(STRATA_GPU_SYCL)
            auto eng_q8 = Engine::open(base_opts(p_fused_f32, KvFmt::kQ8_0, 128, 16));
            CHECK(eng_q8->kv_format() == (int) KvFmt::kQ8_0, "explicit --kv q8_0 must resolve to kQ8_0");
            float worst_q8 = 0.f;
            std::vector<float> last_q8;
            for (int i = 0; i < 24; ++i) {
                eng_q8->eval(&prompt40[(size_t) i], 1, true);
                const float err = max_abs_diff(eng_q8->logits(), ref_untied[(size_t) i].data(), sp.n_vocab);
                worst_q8 = std::max(worst_q8, err);
                CHECK(argmax_of(eng_q8->logits(), sp.n_vocab) == argmax_of(ref_untied[(size_t) i].data(), sp.n_vocab),
                      "Q8_0 KV top-1 mismatch vs CPU FP64 ref");
                if (i == 23) last_q8 = copy_logits(eng_q8->logits(), sp.n_vocab);
            }
            std::fprintf(stderr, "[1b] Q8_0 KV vs FP64 ref (24 steps, 3:1 SWA+Full): max_err=%.3e\n", worst_q8);
            CHECK(worst_q8 < 3e-2f, "Q8_0 KV max_err vs FP64 ref exceeded 3e-2");
#endif

#if defined(STRATA_GPU_METAL)
            auto eng_auto = Engine::open(base_opts(p_fused_f32, KvFmt::kAuto, 128, 64));
            CHECK(eng_auto->kv_format() == (int) KvFmt::kQ8_0,
                  "Metal KvFmt::kAuto must auto-select kQ8_0 for spark2_5");
            // BF16 attn_gate + rows_ >= kStageRows on Metal must trigger dense_tiles (bf16_max_ > 0).
            CHECK(Spark25TestAccess::has_mmq(*eng_auto) && Spark25TestAccess::has_mqx(*eng_auto) &&
                      Spark25TestAccess::has_hf(*eng_auto),
                  "Metal BF16 dense_tiles should allocate mmq_/mqx_/hf_");
            CHECK(!Spark25TestAccess::moe_tiles(*eng_auto) && !Spark25TestAccess::has_stage(*eng_auto),
                  "Metal dense_tiles must keep moe_tiles_ == false and stage_ == nullptr");
            for (int i = 0; i < 24; ++i) eng_auto->eval(&prompt40[(size_t) i], 1, i == 23);
            const float auto_diff = max_abs_diff(eng_auto->logits(), last_q8.data(), sp.n_vocab);
            std::fprintf(stderr, "[1c] Metal KvFmt::kAuto -> kQ8_0 vs explicit q8_0: max_err=%.3e\n", auto_diff);
            CHECK(auto_diff == 0.f, "Metal kAuto->kQ8_0 should match explicit kQ8_0 bitwise");
#endif
        }

        // Pure F32 (no quantized mats, no BF16): mmq_ == nullptr, rs_ != nullptr when read_rows_ > rows_.
        {
            auto eng_pure = Engine::open(base_opts(p_pure_f32, KvFmt::kFp16, 128, 32));
            CHECK(!Spark25TestAccess::has_mmq(*eng_pure), "pure F32 model must have mmq_ == nullptr");
            CHECK(!Spark25TestAccess::moe_tiles(*eng_pure), "pure F32 model must have moe_tiles_ == false");
            CHECK(Spark25TestAccess::read_rows(*eng_pure) > Spark25TestAccess::rows(*eng_pure),
                  "pure F32 with rows_=32, max_ctx=128 should have read_rows_ > rows_");
            CHECK(Spark25TestAccess::has_rs(*eng_pure),
                  "pure F32 with read_rows_ > rows_ must allocate rs_ for co-read safety");
            eng_pure->eval(prompt40.data(), 32, true);
            for (int i = 0; i < sp.n_vocab; ++i) CHECK(std::isfinite(eng_pure->logits()[i]), "pure F32 finite logits");
            std::fprintf(stderr, "[1d] Pure F32 dense model (mmq_=null, rs_=valid, read_rows=%d > rows=%d): OK\n",
                         Spark25TestAccess::read_rows(*eng_pure), Spark25TestAccess::rows(*eng_pure));
        }

        // -----------------------------------------------------------------------------------------
        // 2. Fused attn_qkv vs Split attn_q/k/v Parity & Tied output.weight Parity
        // -----------------------------------------------------------------------------------------
        {
            auto eng_fused = Engine::open(base_opts(p_fused_f32, KvFmt::kFp16, 128, 64));
            auto eng_split = Engine::open(base_opts(p_split_f32, KvFmt::kFp16, 128, 64));
            eng_fused->eval(prompt40.data(), 40, true);
            eng_split->eval(prompt40.data(), 40, true);
            const float diff_pre = max_abs_diff(eng_fused->logits(), eng_split->logits(), sp.n_vocab);
            const float err_split_ref = max_abs_diff(eng_split->logits(), ref_untied[39].data(), sp.n_vocab);
            CHECK(diff_pre < 1e-4f, "fused vs split QKV 40-token prefill mismatch");
            CHECK(err_split_ref < 2e-3f, "split QKV 40-token prefill vs FP64 ref mismatch");

            eng_fused->reset();
            eng_split->reset();
            float worst_step = 0.f;
            for (int i = 0; i < 16; ++i) {
                eng_fused->eval(&prompt40[(size_t) i], 1, true);
                eng_split->eval(&prompt40[(size_t) i], 1, true);
                worst_step = std::max(worst_step, max_abs_diff(eng_fused->logits(), eng_split->logits(), sp.n_vocab));
            }
            CHECK(worst_step < 1e-4f, "fused vs split QKV 1-token step mismatch");

            auto eng_tied = Engine::open(base_opts(p_tied_f32, KvFmt::kFp16, 128, 64));
            eng_tied->eval(prompt40.data(), 24, true);
            const float err_tied = max_abs_diff(eng_tied->logits(), ref_tied[23].data(), sp.n_vocab);
            CHECK(err_tied < 2e-3f, "tied output.weight mismatch vs CPU FP64 ref");
            CHECK(argmax_of(eng_tied->logits(), sp.n_vocab) == argmax_of(ref_tied[23].data(), sp.n_vocab),
                  "tied output.weight top-1 mismatch");
            std::fprintf(stderr, "[2] Fused vs Split QKV (prefill=%.3e, step=%.3e) & Tied output vs FP64 (%.3e): OK\n",
                         diff_pre, worst_step, err_tied);
        }

        // -----------------------------------------------------------------------------------------
        // 3. One-shot Prefill (n=40 >= kStageRows) vs Chunked Prefill vs 1-Token Step + window/burst
        // -----------------------------------------------------------------------------------------
        for (const auto& cfg : std::vector<std::pair<std::string, std::pair<fs::path, KvFmt>>>{
                 {"f32+fp16kv", {p_fused_f32, KvFmt::kFp16}},
                 {"q8w+fp16kv", {p_fused_q8, KvFmt::kFp16}},
#if !defined(STRATA_GPU_SYCL)
                 {"f32+q8kv", {p_fused_f32, KvFmt::kQ8_0}},
                 {"q8w+q8kv", {p_fused_q8, KvFmt::kQ8_0}},
#endif
             }) {
            auto eng = Engine::open(base_opts(cfg.second.first, cfg.second.second, 128, 64));
            if (cfg.second.first == p_fused_q8) {
                CHECK(Spark25TestAccess::has_mmq(*eng) && Spark25TestAccess::has_mqx(*eng) &&
                          Spark25TestAccess::has_hf(*eng),
                      "Q8_0 dense model with rows_=64 should activate dense_tiles mmq_");
                CHECK(!Spark25TestAccess::moe_tiles(*eng) && !Spark25TestAccess::has_stage(*eng),
                      "Q8_0 dense model must keep moe_tiles_ == false and stage_ == nullptr");
            }
            // (a) One-shot prefill of 40 tokens (crosses window=8 five times & hits attend_batch + mmq_)
            eng->eval(prompt40.data(), 40, true);
            const std::vector<float> lg_full = copy_logits(eng->logits(), sp.n_vocab);

            // (b) Chunked prefill: 13 + 16 + 11 = 40
            eng->reset();
            eng->eval(prompt40.data(), 13, false);
            eng->eval(prompt40.data() + 13, 16, false);
            eng->eval(prompt40.data() + 29, 11, true);
            const std::vector<float> lg_chunk = copy_logits(eng->logits(), sp.n_vocab);

            // (c) 1-token step-by-step for all 40 tokens (also exercises whole-pass graph capture/replay)
            eng->reset();
            for (int i = 0; i < 40; ++i) eng->eval(&prompt40[(size_t) i], 1, i == 39);
            const std::vector<float> lg_step = copy_logits(eng->logits(), sp.n_vocab);

            const float d_fc = max_abs_diff(lg_full.data(), lg_chunk.data(), sp.n_vocab);
            const float d_fs = max_abs_diff(lg_full.data(), lg_step.data(), sp.n_vocab);
            const float d_cs = max_abs_diff(lg_chunk.data(), lg_step.data(), sp.n_vocab);
            const float tol = cfg.second.first == p_fused_q8 ? 3e-2f : 5e-3f;
            CHECK(d_fc < tol && d_fs < tol && d_cs < tol, "prefill/chunk/step parity exceeded tolerance");
            CHECK(argmax_of(lg_full.data(), sp.n_vocab) == argmax_of(lg_step.data(), sp.n_vocab),
                  "prefill vs step top-1 mismatch");

            // (d) window()/keep() and burst_window()/burst_keep() parity past SWA window
            const int32_t wtoks[4] = {11, 22, 33, 44};
            eng->reset();
            eng->eval(prompt40.data(), 20, false);
            eng->window(wtoks, 4);
            const std::vector<float> win_lg1 = copy_logits(eng->logits_of(1), sp.n_vocab);
            eng->keep(2);  // accept 2, reject 2
            eng->eval(&prompt40[25], 1, true);
            const std::vector<float> win_after = copy_logits(eng->logits(), sp.n_vocab);

            eng->reset();
            eng->eval(prompt40.data(), 20, false);
            eng->eval(&wtoks[0], 1, false);
            eng->eval(&wtoks[1], 1, true);
            const std::vector<float> seq_lg1 = copy_logits(eng->logits(), sp.n_vocab);
            eng->eval(&prompt40[25], 1, true);
            const std::vector<float> seq_after = copy_logits(eng->logits(), sp.n_vocab);
            const float d_win = std::max(max_abs_diff(win_lg1.data(), seq_lg1.data(), sp.n_vocab),
                                         max_abs_diff(win_after.data(), seq_after.data(), sp.n_vocab));
            CHECK(d_win < tol, "window()/keep() parity mismatch past SWA window");

            float d_burst = 0.f;
            if (eng->can_burst_window()) {
                eng->reset();
                eng->eval(prompt40.data(), 20, false);
                std::vector<float> burst_lg1;
                eng->burst_window(wtoks, 4, false, [&](int off, int count) {
                    if (off <= 1 && 1 < off + count) burst_lg1 = copy_logits(eng->logits_of(1 - off), sp.n_vocab);
                    return true;
                });
                CHECK(!burst_lg1.empty(), "burst_window should visit row 1");
                eng->burst_keep(2);  // exercises SWA rollback path (zero-copy when burst_needs_extra(t) is false)
                eng->eval(&prompt40[25], 1, true);
                d_burst = std::max(max_abs_diff(burst_lg1.data(), seq_lg1.data(), sp.n_vocab),
                                   max_abs_diff(eng->logits(), seq_after.data(), sp.n_vocab));
                CHECK(d_burst < tol, "burst_window()/burst_keep() SWA rollback parity mismatch");
            }
            std::fprintf(stderr,
                         "[3] %s prefill/chunk/step (fc=%.3e fs=%.3e cs=%.3e) win=%.3e burst=%.3e: OK\n",
                         cfg.first.c_str(), d_fc, d_fs, d_cs, d_win, d_burst);
        }

        // -----------------------------------------------------------------------------------------
        // 4. Arbitrary-Boundary Radix/Prefix Save -> Pollute -> Restore -> Continue Decode (0.00e+00)
        // -----------------------------------------------------------------------------------------
        for (const auto& cfg : std::vector<std::pair<std::string, std::pair<fs::path, KvFmt>>>{
                 {"f32+fp16kv", {p_fused_f32, KvFmt::kFp16}},
#if !defined(STRATA_GPU_SYCL)
                 {"f32+q8kv", {p_fused_f32, KvFmt::kQ8_0}},
                 {"q8w+q8kv", {p_fused_q8, KvFmt::kQ8_0}},
#endif
             }) {
            // prompt_batch=16, window=8 -> ring_=24, keep_=8.
            // Snapshot at pos=29: 29 > ring_=24, and live window [21, 29) wraps across ring slots [21..23] + [0..4]!
            auto eng = Engine::open(base_opts(cfg.second.first, cfg.second.second, 128, 16));
            CHECK(eng->row_bytes() > 0 && eng->state_bytes() > 0, "Full row_bytes and SWA state_bytes must be > 0");

            // Continuous cold baseline for 35 tokens
            std::vector<std::vector<float>> cold_logits(6);
            for (int i = 0; i < 35; ++i) {
                eng->eval(&prompt40[(size_t) i], 1, i >= 29);
                if (i >= 29) cold_logits[(size_t) (i - 29)] = copy_logits(eng->logits(), sp.n_vocab);
            }

            // Fresh run to arbitrary non-aligned wrapped boundary pos=29, then save Full rows + SWA state
            eng->reset();
            for (int i = 0; i < 29; ++i) eng->eval(&prompt40[(size_t) i], 1, false);
            std::vector<uint8_t> saved_rows((size_t) 29 * eng->row_bytes(), 0xAA);
            std::vector<uint8_t> saved_state(eng->state_bytes(), 0x55);
            eng->save_rows(0, 29, saved_rows.data());
            eng->save_state(saved_state.data());

            // Pollute BOTH Full KV and the entire SWA ring with 33 completely different tokens
            eng->reset();
            std::vector<int32_t> junk(33);
            for (int i = 0; i < 33; ++i) junk[(size_t) i] = (sp.n_vocab - 1) - (i % sp.n_vocab);
            for (int i = 0; i < 33; ++i) eng->eval(&junk[(size_t) i], 1, false);

            // Restore at pos=29 and decode tokens 29..34
            eng->reset();
            eng->load_rows(saved_rows.data(), 0, 29, 0, 29);
            eng->load_state(saved_state.data(), 29);
            CHECK(eng->pos() == 29, "pos() after load_state must be 29");
            float worst_direct = 0.f;
            for (int i = 29; i < 35; ++i) {
                eng->eval(&prompt40[(size_t) i], 1, true);
                worst_direct =
                    std::max(worst_direct, max_abs_diff(eng->logits(), cold_logits[(size_t) (i - 29)].data(), sp.n_vocab));
            }
            CHECK(worst_direct == 0.f, "direct Radix restore max_err must be strictly 0.00e+00");

            // Also verify Engine::read() Mark checkpoints at arbitrary positions (13 and 45, wrapping ring_=40)
            auto eng_r = Engine::open(base_opts(cfg.second.first, cfg.second.second, 128, 32));
            CHECK(eng_r->max_read() >= 48, "read() test requires max_read() >= 48");
            std::vector<uint8_t> mark13(eng_r->raw_state_bytes(), 0), mark45(eng_r->raw_state_bytes(), 0);
            const Engine::Mark marks[2] = {{13, mark13.data()}, {45, mark45.data()}};
            CHECK(eng_r->read(prompt52.data(), 48, marks, 2), "read() with Mark checkpoints failed");
            std::vector<uint8_t> read_rows45((size_t) 45 * eng_r->row_bytes(), 0);
            eng_r->save_rows(0, 45, read_rows45.data());
            // Re-run read() baseline with the same chunk boundary (13 + 32 = 45) then 1-token steps 45..50
            eng_r->reset();
            const Engine::Mark split13 = {13, nullptr};
            CHECK(eng_r->read(prompt52.data(), 45, &split13, 1), "read() baseline to 45 failed");
            std::vector<std::vector<float>> read_base(6);
            for (int i = 45; i < 51; ++i) {
                eng_r->eval(&prompt52[(size_t) i], 1, true);
                read_base[(size_t) (i - 45)] = copy_logits(eng_r->logits(), sp.n_vocab);
            }
            // Pollute BOTH Full KV and the entire SWA ring (ring_=40) with 45 junk tokens, then restore from Mark@45
            eng_r->reset();
            for (int i = 0; i < 45; ++i) {
                const int32_t jt = (sp.n_vocab - 1) - (i % sp.n_vocab);
                eng_r->eval(&jt, 1, false);
            }
            eng_r->reset();
            eng_r->load_rows(read_rows45.data(), 0, 45, 0, 45);
            eng_r->load_state(mark45.data(), 45);
            float worst_mark = 0.f;
            for (int i = 45; i < 51; ++i) {
                eng_r->eval(&prompt52[(size_t) i], 1, true);
                worst_mark =
                    std::max(worst_mark, max_abs_diff(eng_r->logits(), read_base[(size_t) (i - 45)].data(), sp.n_vocab));
            }
            CHECK(worst_mark == 0.f, "read() Mark Radix restore max_err must be strictly 0.00e+00");
            std::fprintf(stderr,
                         "[4] %s Radix snapshot@29 (ring=%d) & read Mark@45 (ring=%d) -> pollute -> restore: "
                         "direct=%.2e mark=%.2e: OK\n",
                         cfg.first.c_str(), Spark25TestAccess::ring(*dynamic_cast<const Spark25*>(eng.get())),
                         Spark25TestAccess::ring(*dynamic_cast<const Spark25*>(eng_r.get())), worst_direct, worst_mark);
        }

        // -----------------------------------------------------------------------------------------
        // 5. --batch 2 Concurrent Multi-Sequence step() Parity (FP16 KV & Q8_0 KV)
        // -----------------------------------------------------------------------------------------
        for (const auto& cfg : std::vector<std::pair<std::string, std::pair<fs::path, KvFmt>>>{
                 {"f32+fp16kv", {p_fused_f32, KvFmt::kFp16}},
#if !defined(STRATA_GPU_SYCL)
                 {"f32+q8kv", {p_fused_f32, KvFmt::kQ8_0}},
                 {"q8w+q8kv", {p_fused_q8, KvFmt::kQ8_0}},
#endif
             }) {
            Options ob = base_opts(cfg.second.first, cfg.second.second, 128, 32);
            ob.batch = 2;  // 3 concurrent sequences: 0, 1, 2
            auto batch_eng = Engine::open(ob);
            auto solo_eng = Engine::open(base_opts(cfg.second.first, cfg.second.second, 128, 32));

            const std::vector<std::vector<int32_t>> prefixes = {
                std::vector<int32_t>(prompt40.begin(), prompt40.begin() + 19),
                std::vector<int32_t>(prompt40.begin() + 5, prompt40.begin() + 16),
                std::vector<int32_t>(prompt40.begin() + 2, prompt40.begin() + 29),
            };
            const std::vector<std::vector<int32_t>> decodes = {
                {7, 14, 21, 28, 35, 42},
                {3, 9, 15, 27, 33, 51},
                {60, 50, 40, 30, 20, 10},
            };

            // Compute solo baselines for each sequence
            std::vector<std::vector<std::vector<float>>> solo_logits(3);
            for (int s = 0; s < 3; ++s) {
                solo_eng->reset();
                for (int32_t t : prefixes[(size_t) s]) solo_eng->eval(&t, 1, false);
                for (int32_t t : decodes[(size_t) s]) {
                    solo_eng->eval(&t, 1, true);
                    solo_logits[(size_t) s].push_back(copy_logits(solo_eng->logits(), sp.n_vocab));
                }
            }

            // Prefill all 3 sequences on batch_eng
            for (int s = 0; s < 3; ++s) {
                batch_eng->bind(s);
                for (int32_t t : prefixes[(size_t) s]) batch_eng->eval(&t, 1, false);
            }
            batch_eng->bind(0);

            float worst_batch = 0.f;
            const int seqs[3] = {0, 1, 2};
            for (int step_i = 0; step_i < 6; ++step_i) {
                const int32_t toks[3] = {decodes[0][(size_t) step_i], decodes[1][(size_t) step_i],
                                         decodes[2][(size_t) step_i]};
                batch_eng->step(seqs, toks, 3);
                for (int s = 0; s < 3; ++s) {
                    const float err =
                        max_abs_diff(batch_eng->logits_of(s), solo_logits[(size_t) s][(size_t) step_i].data(), sp.n_vocab);
                    worst_batch = std::max(worst_batch, err);
                    CHECK(argmax_of(batch_eng->logits_of(s), sp.n_vocab) ==
                              argmax_of(solo_logits[(size_t) s][(size_t) step_i].data(), sp.n_vocab),
                          "--batch 2 top-1 mismatch vs solo");
                }
            }
            const float tol = cfg.second.first == p_fused_q8 ? 5e-3f : 5e-4f;
            CHECK(worst_batch < tol, "--batch 2 concurrent step() parity exceeded tolerance");
            std::fprintf(stderr, "[5] %s --batch 2 (3 seqs x 6 steps past SWA wrap) vs solo: max_err=%.3e: OK\n",
                         cfg.first.c_str(), worst_batch);
        }

        // -----------------------------------------------------------------------------------------
        // 6. MoE --no-gpu-experts + --stage-fit Non-Regression Check (CUDA/HIP/Metal)
        // -----------------------------------------------------------------------------------------
#if !defined(STRATA_GPU_SYCL)
        {
            Options om;
            om.model = p_lfm_moe.string();
            om.max_context = 128;
            om.prompt_batch = 64;
            om.gpu_experts = false;
            om.stage_fit = true;
            om.draft = false;
            auto moe_eng = Engine::open(om);
            CHECK(Spark25TestAccess::n_moe(*moe_eng) > 0, "tiny lfm2moe must have n_moe_ > 0");
            CHECK(!Spark25TestAccess::has_mmq(*moe_eng),
                  "MoE --no-gpu-experts must keep mmq_ == nullptr (no dense_tiles leakage)");
            CHECK(!Spark25TestAccess::moe_tiles(*moe_eng), "MoE --no-gpu-experts must have moe_tiles_ == false");
            CHECK(!Spark25TestAccess::has_stage(*moe_eng) && Spark25TestAccess::stage_bytes(*moe_eng) == 0,
                  "MoE --no-gpu-experts + --stage-fit must not allocate staging buffer");
            moe_eng->eval(prompt40.data(), 10, true);
            for (int i = 0; i < moe_eng->n_vocab(); ++i)
                CHECK(std::isfinite(moe_eng->logits()[i]), "MoE --no-gpu-experts produced non-finite logit");
            std::fprintf(stderr, "[6] MoE --no-gpu-experts + --stage-fit non-regression (mmq_=null, stage_=null): OK\n");
        }
#endif

        // -----------------------------------------------------------------------------------------
        // 7. Negative Validation Checks (head_dim % 32 for Q8_0 KV, scalar pattern, unexpected bias)
        // -----------------------------------------------------------------------------------------
        {
            auto expect_throw = [](const auto& fn, const char* label) {
                bool threw = false;
                try {
                    fn();
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                CHECK(threw, label);
            };

            // (7a) head_dim=16, n_kv=4 -> n_kv * head_dim = 64 (% 32 == 0) but head_dim % 32 != 0:
            // must reject --kv q8_0 (prevents 0-byte scale allocation) while still working on --kv fp16.
            SparkSpec sp_hd16 = sp;
            sp_hd16.n_layer = 2;
            sp_hd16.swa_pattern = {1, 0};
            sp_hd16.n_head = 4;
            sp_hd16.n_kv = 4;
            sp_hd16.head_dim = 16;
            sp_hd16.n_rot_full = 8;
            sp_hd16.n_rot_swa = 16;
            const SparkWeights w_hd16 = generate_spark_weights(sp_hd16, /*gate_bf16=*/true);
            const fs::path p_hd16 = tmp.path / "spark25_hd16.gguf";
            write_spark_gguf(p_hd16, w_hd16, /*fused=*/true, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/true, true);
            expect_throw([&] { (void) Engine::open(base_opts(p_hd16, KvFmt::kQ8_0, 64, 16)); },
                         "head_dim=16, n_kv=4 with --kv q8_0 must throw");
            {
                auto eng_hd16_fp16 = Engine::open(base_opts(p_hd16, KvFmt::kFp16, 64, 16));
                eng_hd16_fp16->eval(prompt40.data(), 4, true);
                for (int i = 0; i < sp_hd16.n_vocab; ++i)
                    CHECK(std::isfinite(eng_hd16_fp16->logits()[i]), "head_dim=16 FP16 logits must be finite");
            }

            // (7b) Scalar sliding_window_pattern must be rejected (expected per-layer bool/int array).
            const fs::path p_scalar_pat = tmp.path / "spark25_scalar_pat.gguf";
            write_spark_gguf(p_scalar_pat, w_hd16, /*fused=*/true, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/true,
                             true, /*scalar_pattern=*/true);
            expect_throw([&] { (void) Engine::open(base_opts(p_scalar_pat, KvFmt::kFp16, 64, 16)); },
                         "scalar sliding_window_pattern must throw");

            // (7c) Unexpected attention bias tensor must fail fast instead of being silently dropped.
            const fs::path p_bias = tmp.path / "spark25_qkv_bias.gguf";
            write_spark_gguf(p_bias, w_hd16, /*fused=*/true, /*tied=*/false, /*q8=*/false, /*gate_bf16=*/true, true,
                             /*scalar_pattern=*/false, /*inject_qkv_bias=*/true);
            expect_throw([&] { (void) Engine::open(base_opts(p_bias, KvFmt::kFp16, 64, 16)); },
                         "unexpected attn_qkv.bias tensor must throw");

            std::fprintf(stderr,
                         "[7] Negative checks (hd16+q8kv reject / hd16+fp16 ok / scalar pattern reject / bias reject): OK\n");
        }

        // -----------------------------------------------------------------------------------------
        // 8. SWA Live-Ring Rewind (SwaRingWatermark + live_trim_floor + bit-exact rewind pos=3640->3362)
        // -----------------------------------------------------------------------------------------
        {
            SparkSpec sp_swa = sp;
            sp_swa.n_layer = 4;
            sp_swa.swa_pattern = {1, 1, 1, 0};
            sp_swa.n_embd = 64;
            sp_swa.n_ff = 128;
            sp_swa.n_head = 4;
            sp_swa.n_kv = 2;
            sp_swa.head_dim = 64;
            sp_swa.n_rot_full = 16;
            sp_swa.n_rot_swa = 64;
            sp_swa.window = 512;
            const SparkWeights w_swa = generate_spark_weights(sp_swa, /*gate_bf16=*/true);
            const fs::path p_swa = tmp.path / "spark25_live_ring.gguf";
            write_spark_gguf(p_swa, w_swa, /*fused=*/true, /*tied=*/false, /*q8=*/true, /*gate_bf16=*/true, true);

            // ring_ = min(4096, 512 + 1024) = 1536, keep_ = 512, slack = 1024.
            // At pos = 3640: lo = 3640 - 1536 = 2104, live_trim_floor() = 2104 + 512 = 2616.
#if defined(STRATA_GPU_SYCL)
            const KvFmt swa_kv_fmt = KvFmt::kFp16;
#else
            const KvFmt swa_kv_fmt = KvFmt::kQ8_0;
#endif
            auto eng = Engine::open(base_opts(p_swa, swa_kv_fmt, /*max_ctx=*/4096, /*prompt_batch=*/1024));
            auto ref = Engine::open(base_opts(p_swa, swa_kv_fmt, /*max_ctx=*/4096, /*prompt_batch=*/1024));

            std::vector<int32_t> seq(3640);
            for (size_t i = 0; i < seq.size(); ++i) seq[i] = (int32_t) ((i * 17 + 5) % (size_t) sp_swa.n_vocab);
            const std::vector<int32_t> cont = {3, 11, 27, 42, 7, 19, 53, 1};

            auto feed_chunks = [](Engine& e, const int32_t* p, int64_t total, int chunk) {
                for (int64_t off = 0; off < total; off += chunk) {
                    const int take = (int) std::min<int64_t>(chunk, total - off);
                    e.eval(p + off, take, false);
                }
            };

            CHECK(eng->live_trim_floor() == 0, "fresh Spark25 live_trim_floor() must be 0");
            // Feed first 1024 tokens (still < ring_=1536): floor must stay 0.
            feed_chunks(*eng, seq.data(), 1024, 1024);
            CHECK(eng->pos() == 1024 && eng->live_trim_floor() == 0,
                  "pre-wrap Spark25 live_trim_floor() must remain 0");
            // Advance both eng and ref identically to 3362.
            feed_chunks(*eng, seq.data() + 1024, 3362 - 1024, 1024);
            feed_chunks(*ref, seq.data(), 3362, 1024);
            CHECK(eng->pos() == 3362 && ref->pos() == 3362, "both engines must reach 3362");

            // Push eng past 3362 to 3640 (278 extra tokens, well within 1024-token ring slack).
            feed_chunks(*eng, seq.data() + 3362, 3640 - 3362, 1024);
            CHECK(eng->pos() == 3640, "eng must reach pos=3640");
            CHECK(eng->live_trim_floor() == 2616,
                  "Spark25 live_trim_floor() at pos=3640 (ring=1536, keep=512) must be 2616");

            // Out-of-slack rewind (< 2616) and forward rewind (> 3640) must both throw std::logic_error.
            auto expect_logic_err = [](const auto& fn, const char* label) {
                bool threw = false;
                try {
                    fn();
                } catch (const std::logic_error&) {
                    threw = true;
                }
                CHECK(threw, label);
            };
            expect_logic_err([&] { eng->load_state(nullptr, 2615); },
                             "Spark25 live rewind below live_trim_floor() (2615 < 2616) must throw");
            expect_logic_err([&] { eng->load_state(nullptr, 3641); },
                             "Spark25 live rewind above pos() (3641 > 3640) must throw");

            // Rejected burst_window() drafts -> burst_keep(2) exercises SWA rollback (zero-copy when
            // burst_needs_extra(t) is false): must preserve unoverwritten SWA ring slack (floor = 2616 + burst_t
            // <= 2644, NOT 3640!).
            int64_t expected_floor = 2616;
#if !defined(STRATA_GPU_SYCL)
            CHECK(eng->can_burst_window() && eng->max_burst_window() >= 4,
                  "Spark25 must support burst_window() >= 4 in SWA live-ring test");
#endif
            if (eng->can_burst_window() && eng->max_burst_window() >= 4) {
                const int burst_t = std::min(15, eng->max_burst_window());
                std::vector<int32_t> burst_toks((size_t) burst_t);
                for (int i = 0; i < burst_t; ++i) burst_toks[(size_t) i] = (int32_t) ((i * 13 + 7) % sp_swa.n_vocab);
                eng->burst_window(burst_toks.data(), burst_t, false, nullptr);
                eng->burst_keep(2);
                expected_floor = 2616 + burst_t;
                CHECK(eng->pos() == 3642, "Spark25 pos() must be 3642 after burst_keep(2)");
                CHECK(eng->live_trim_floor() == expected_floor && eng->live_trim_floor() <= 2644,
                      "Spark25 SWA rollback on burst_keep(2) must preserve ring slack (floor <= 2644, not 3640)");
                expect_logic_err([&] { eng->load_state(nullptr, expected_floor - 1); },
                                 "Spark25 live rewind below post-burst live_trim_floor() must throw");
            }

            // Rewind live from 3642 (post-burst) -> 3362 and verify bit-exact continuation vs clean ref at 3362.
            eng->load_state(nullptr, 3362);
            CHECK(eng->pos() == 3362, "Spark25 pos() must be 3362 after live rewind");
            CHECK(eng->live_trim_floor() == expected_floor,
                  "Spark25 live_trim_floor() must stay monotonic after live rewind");
            for (int32_t tok : cont) {
                eng->eval(&tok, 1, true);
                ref->eval(&tok, 1, true);
                CHECK(std::memcmp(eng->logits(), ref->logits(), (size_t) sp_swa.n_vocab * sizeof(float)) == 0,
                      "Spark25 live-ring rewind pos=3640+burst->3362 continuation must be bit-exact vs clean run");
            }
            // reset() must clear watermark back to 0.
            eng->reset();
            CHECK(eng->pos() == 0 && eng->live_trim_floor() == 0, "Spark25 reset() must restore live_trim_floor()=0");
            std::fprintf(stderr,
                         "[8] SWA live-ring rewind (pos=3640+burst->3362, floor=%lld, out-of-slack reject, bit-exact): OK\n",
                         (long long) expected_floor);
        }

        std::fprintf(stderr, "poly_spark25_test: ALL PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poly_spark25_test FAILED: %s\n", e.what());
        return 1;
    }
}
