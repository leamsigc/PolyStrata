// End-to-end synthetic regression test for dense qwen35 (n_expert == 0, standard SwiGLU FFN) in strata-poly:
//   1. Exact CPU FP64 layer-by-layer reference parity (GDN + Full Attention + Dense SwiGLU FFN) across FP16/Q8_0/Q4_0
//      KV formats, Metal kAuto resolution, and BasinKV.
//   2. Q8_0 quantized dense prefill parity (one-shot >= kStageRows exercising Mmq vs chunked vs 1-by-1, graphs on/off,
//      and Engine::read()).
//   3. Multi-sequence --batch concurrency and copy_seq() parity against solo execution.
//   4. Prefix/state snapshot save & restore parity across FP16, Q8_0, and Q4_0 KV formats.
//   5. Dense 1-layer MTP draft block (embedded nextn_predict_layers=1, window/keep, --batch-mtp draft_many/step/keep_step,
//      and external --draft-model validation & execution).
//   6. Metadata fallbacks (no MRoPE sections, ffn_norm fallback, uniform feed_forward_length array) and negative checks
//      (qwen35 with expert_count > 0, qwen35 with --cache-bias, qwen35moe missing expert_count).

#include "engine.hpp"
#include "regression_fixture.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::poly::Engine;
using strata::poly::KvFmt;
using strata::poly::Options;
using strata::poly::test::GgufBuilder;
using strata::poly::test::ScopedEnv;
using strata::poly::test::TempDir;

namespace {

constexpr uint32_t kEmbd = 128;
constexpr uint32_t kFf = 384;   // 3 * kEmbd (> kEmbd) to stress dense FFN scratch/quant buffers
constexpr uint32_t kVocab = 64;
constexpr uint32_t kHead = 4;
constexpr uint32_t kKv = 2;
constexpr uint32_t kDim = 64;
constexpr uint32_t kRot = 64;
constexpr uint32_t kSDim = 32;
constexpr uint32_t kKHeads = 2;
constexpr uint32_t kVHeads = 4;
constexpr uint32_t kDInner = kVHeads * kSDim;
constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner;
constexpr uint32_t kConv = 4;
constexpr float kRmsEps = 1e-6f;
constexpr float kFreqBase = 1000000.0f;

std::vector<float> make_f32(size_t n, uint32_t seed, float amp) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (((float) ((s >> 8) & 0xffffu) / 32767.5f) - 1.0f) * amp;
    }
    return v;
}

float fp16_round(float f) {
    // IEEE-754 round-to-nearest-even float32 -> float16 -> float32 for CPU reference parity with FP16 KV cache.
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    uint16_t h = 0;
    if (exp <= 0) {
        if (exp < -10) {
            h = (uint16_t) sign;
        } else {
            mant |= 0x800000u;
            const int shift = 14 - exp;
            uint32_t r = mant >> shift;
            const uint32_t rem = mant & ((1u << shift) - 1u);
            const uint32_t half = 1u << (shift - 1);
            if (rem > half || (rem == half && (r & 1u))) ++r;
            h = (uint16_t) (sign | r);
        }
    } else if (exp >= 31) {
        h = (uint16_t) (sign | 0x7c00u);
    } else {
        uint32_t r = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
            ++r;
            if (r == 0x400u) {
                r = 0;
                ++exp;
            }
        }
        h = (uint16_t) (sign | ((uint32_t) exp << 10) | r);
    }
    const uint32_t hs = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t he = (h >> 10) & 0x1fu;
    const uint32_t hm = h & 0x3ffu;
    uint32_t out = 0;
    if (he == 0) {
        if (hm != 0) {
            float sub = std::ldexp((float) hm, -24);
            return (h & 0x8000u) ? -sub : sub;
        }
        out = hs;
    } else if (he == 31) {
        out = hs | 0x7f800000u | (hm << 13);
    } else {
        out = hs | ((he + 112u) << 23) | (hm << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, 4);
    return res;
}

struct TinyF32Model {
    std::vector<float> tok_embd;   // [kVocab, kEmbd]
    std::vector<float> out_norm;   // [kEmbd]
    std::vector<float> output;     // [kVocab, kEmbd]
    // Layer 0: GDN + dense SwiGLU
    std::vector<float> l0_attn_norm, l0_ffn_norm;
    std::vector<float> l0_wqkv, l0_wz, l0_conv, l0_dt, l0_a, l0_alpha, l0_beta, l0_onorm, l0_wo;
    std::vector<float> l0_gate, l0_up, l0_down;
    // Layer 1: Full Attn + dense SwiGLU
    std::vector<float> l1_attn_norm, l1_ffn_norm;
    std::vector<float> l1_wq, l1_wk, l1_wv, l1_qnorm, l1_knorm, l1_wo;
    std::vector<float> l1_gate, l1_up, l1_down;
};

TinyF32Model write_tiny_qwen35_dense_f32(const fs::path& path) {
    TinyF32Model w;
    uint32_t seed = 1001u;
    w.tok_embd = make_f32((size_t) kEmbd * kVocab, ++seed, 0.35f);
    w.out_norm = make_f32(kEmbd, ++seed, 0.2f);
    for (float& x : w.out_norm) x += 1.0f;
    w.output = make_f32((size_t) kEmbd * kVocab, ++seed, 0.20f);

    w.l0_attn_norm = make_f32(kEmbd, ++seed, 0.15f);
    for (float& x : w.l0_attn_norm) x += 1.0f;
    w.l0_ffn_norm = make_f32(kEmbd, ++seed, 0.15f);
    for (float& x : w.l0_ffn_norm) x += 1.0f;
    w.l0_wqkv = make_f32((size_t) kEmbd * kConvDim, ++seed, 0.12f);
    w.l0_wz = make_f32((size_t) kEmbd * kDInner, ++seed, 0.12f);
    w.l0_conv = make_f32((size_t) kConv * kConvDim, ++seed, 0.25f);
    w.l0_dt = make_f32(kVHeads, ++seed, 0.2f);
    w.l0_a = make_f32(kVHeads, ++seed, 0.15f);
    for (float& x : w.l0_a) x = -0.35f - std::fabs(x);
    w.l0_alpha = make_f32((size_t) kEmbd * kVHeads, ++seed, 0.12f);
    w.l0_beta = make_f32((size_t) kEmbd * kVHeads, ++seed, 0.12f);
    w.l0_onorm = make_f32(kSDim, ++seed, 0.15f);
    for (float& x : w.l0_onorm) x += 1.0f;
    w.l0_wo = make_f32((size_t) kDInner * kEmbd, ++seed, 0.12f);
    w.l0_gate = make_f32((size_t) kEmbd * kFf, ++seed, 0.10f);
    w.l0_up = make_f32((size_t) kEmbd * kFf, ++seed, 0.10f);
    w.l0_down = make_f32((size_t) kFf * kEmbd, ++seed, 0.08f);

    w.l1_attn_norm = make_f32(kEmbd, ++seed, 0.15f);
    for (float& x : w.l1_attn_norm) x += 1.0f;
    w.l1_ffn_norm = make_f32(kEmbd, ++seed, 0.15f);
    for (float& x : w.l1_ffn_norm) x += 1.0f;
    w.l1_wq = make_f32((size_t) kEmbd * 2 * kHead * kDim, ++seed, 0.12f);
    w.l1_wk = make_f32((size_t) kEmbd * kKv * kDim, ++seed, 0.12f);
    w.l1_wv = make_f32((size_t) kEmbd * kKv * kDim, ++seed, 0.12f);
    w.l1_qnorm = make_f32(kDim, ++seed, 0.15f);
    for (float& x : w.l1_qnorm) x += 1.0f;
    w.l1_knorm = make_f32(kDim, ++seed, 0.15f);
    for (float& x : w.l1_knorm) x += 1.0f;
    w.l1_wo = make_f32((size_t) kHead * kDim * kEmbd, ++seed, 0.10f);
    w.l1_gate = make_f32((size_t) kEmbd * kFf, ++seed, 0.10f);
    w.l1_up = make_f32((size_t) kEmbd * kFf, ++seed, 0.10f);
    w.l1_down = make_f32((size_t) kFf * kEmbd, ++seed, 0.08f);

    GgufBuilder m;
    m.add_str("general.architecture", "qwen35");
    m.add_u32("qwen35.block_count", 2u);
    m.add_u32("qwen35.embedding_length", kEmbd);
    m.add_u32("qwen35.vocab_size", kVocab);
    m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
    m.add_u32("qwen35.feed_forward_length", kFf);
    m.add_u32("qwen35.attention.head_count", kHead);
    m.add_u32("qwen35.attention.head_count_kv", kKv);
    m.add_u32("qwen35.attention.key_length", kDim);
    m.add_u32("qwen35.attention.value_length", kDim);
    m.add_u32("qwen35.rope.dimension_count", kRot);
    m.add_u32_arr("qwen35.rope.dimension_sections", {11u, 11u, 10u, 0u});
    m.add_f32("qwen35.rope.freq_base", kFreqBase);
    m.add_u32("qwen35.ssm.state_size", kSDim);
    m.add_u32("qwen35.ssm.group_count", kKHeads);
    m.add_u32("qwen35.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen35.ssm.inner_size", kDInner);
    m.add_u32("qwen35.ssm.conv_kernel", kConv);

    m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, w.tok_embd);
    m.add_f32_tensor_data("output_norm.weight", {kEmbd}, w.out_norm);
    m.add_f32_tensor_data("output.weight", {kEmbd, kVocab}, w.output);

    m.add_f32_tensor_data("blk.0.attn_norm.weight", {kEmbd}, w.l0_attn_norm);
    m.add_f32_tensor_data("blk.0.post_attention_norm.weight", {kEmbd}, w.l0_ffn_norm);
    m.add_f32_tensor_data("blk.0.attn_qkv.weight", {kEmbd, kConvDim}, w.l0_wqkv);
    m.add_f32_tensor_data("blk.0.attn_gate.weight", {kEmbd, kDInner}, w.l0_wz);
    m.add_f32_tensor_data("blk.0.ssm_conv1d.weight", {kConv, kConvDim}, w.l0_conv);
    m.add_f32_tensor_data("blk.0.ssm_dt.bias", {kVHeads}, w.l0_dt);
    m.add_f32_tensor_data("blk.0.ssm_a", {kVHeads}, w.l0_a);
    m.add_f32_tensor_data("blk.0.ssm_alpha.weight", {kEmbd, kVHeads}, w.l0_alpha);
    m.add_f32_tensor_data("blk.0.ssm_beta.weight", {kEmbd, kVHeads}, w.l0_beta);
    m.add_f32_tensor_data("blk.0.ssm_norm.weight", {kSDim}, w.l0_onorm);
    m.add_f32_tensor_data("blk.0.ssm_out.weight", {kDInner, kEmbd}, w.l0_wo);
    m.add_f32_tensor_data("blk.0.ffn_gate.weight", {kEmbd, kFf}, w.l0_gate);
    m.add_f32_tensor_data("blk.0.ffn_up.weight", {kEmbd, kFf}, w.l0_up);
    m.add_f32_tensor_data("blk.0.ffn_down.weight", {kFf, kEmbd}, w.l0_down);

    m.add_f32_tensor_data("blk.1.attn_norm.weight", {kEmbd}, w.l1_attn_norm);
    m.add_f32_tensor_data("blk.1.post_attention_norm.weight", {kEmbd}, w.l1_ffn_norm);
    m.add_f32_tensor_data("blk.1.attn_q.weight", {kEmbd, 2u * kHead * kDim}, w.l1_wq);
    m.add_f32_tensor_data("blk.1.attn_k.weight", {kEmbd, kKv * kDim}, w.l1_wk);
    m.add_f32_tensor_data("blk.1.attn_v.weight", {kEmbd, kKv * kDim}, w.l1_wv);
    m.add_f32_tensor_data("blk.1.attn_q_norm.weight", {kDim}, w.l1_qnorm);
    m.add_f32_tensor_data("blk.1.attn_k_norm.weight", {kDim}, w.l1_knorm);
    m.add_f32_tensor_data("blk.1.attn_output.weight", {kHead * kDim, kEmbd}, w.l1_wo);
    m.add_f32_tensor_data("blk.1.ffn_gate.weight", {kEmbd, kFf}, w.l1_gate);
    m.add_f32_tensor_data("blk.1.ffn_up.weight", {kEmbd, kFf}, w.l1_up);
    m.add_f32_tensor_data("blk.1.ffn_down.weight", {kFf, kEmbd}, w.l1_down);

    m.write(path);
    return w;
}

void write_tiny_qwen35_dense_bf16(const fs::path& path, const TinyF32Model& w) {
    GgufBuilder m;
    m.add_str("general.architecture", "qwen35");
    m.add_u32("qwen35.block_count", 2u);
    m.add_u32("qwen35.embedding_length", kEmbd);
    m.add_u32("qwen35.vocab_size", kVocab);
    m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
    m.add_u32("qwen35.feed_forward_length", kFf);
    m.add_u32("qwen35.attention.head_count", kHead);
    m.add_u32("qwen35.attention.head_count_kv", kKv);
    m.add_u32("qwen35.attention.key_length", kDim);
    m.add_u32("qwen35.attention.value_length", kDim);
    m.add_u32("qwen35.rope.dimension_count", kRot);
    m.add_u32_arr("qwen35.rope.dimension_sections", {11u, 11u, 10u, 0u});
    m.add_f32("qwen35.rope.freq_base", kFreqBase);
    m.add_u32("qwen35.ssm.state_size", kSDim);
    m.add_u32("qwen35.ssm.group_count", kKHeads);
    m.add_u32("qwen35.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen35.ssm.inner_size", kDInner);
    m.add_u32("qwen35.ssm.conv_kernel", kConv);

    m.add_bf16_tensor_data("token_embd.weight", {kEmbd, kVocab}, w.tok_embd);
    m.add_f32_tensor_data("output_norm.weight", {kEmbd}, w.out_norm);
    m.add_bf16_tensor_data("output.weight", {kEmbd, kVocab}, w.output);

    m.add_f32_tensor_data("blk.0.attn_norm.weight", {kEmbd}, w.l0_attn_norm);
    m.add_f32_tensor_data("blk.0.post_attention_norm.weight", {kEmbd}, w.l0_ffn_norm);
    m.add_bf16_tensor_data("blk.0.attn_qkv.weight", {kEmbd, kConvDim}, w.l0_wqkv);
    m.add_bf16_tensor_data("blk.0.attn_gate.weight", {kEmbd, kDInner}, w.l0_wz);
    m.add_f32_tensor_data("blk.0.ssm_conv1d.weight", {kConv, kConvDim}, w.l0_conv);
    m.add_f32_tensor_data("blk.0.ssm_dt.bias", {kVHeads}, w.l0_dt);
    m.add_f32_tensor_data("blk.0.ssm_a", {kVHeads}, w.l0_a);
    m.add_bf16_tensor_data("blk.0.ssm_alpha.weight", {kEmbd, kVHeads}, w.l0_alpha);
    m.add_bf16_tensor_data("blk.0.ssm_beta.weight", {kEmbd, kVHeads}, w.l0_beta);
    m.add_f32_tensor_data("blk.0.ssm_norm.weight", {kSDim}, w.l0_onorm);
    m.add_bf16_tensor_data("blk.0.ssm_out.weight", {kDInner, kEmbd}, w.l0_wo);
    m.add_bf16_tensor_data("blk.0.ffn_gate.weight", {kEmbd, kFf}, w.l0_gate);
    m.add_bf16_tensor_data("blk.0.ffn_up.weight", {kEmbd, kFf}, w.l0_up);
    m.add_bf16_tensor_data("blk.0.ffn_down.weight", {kFf, kEmbd}, w.l0_down);

    m.add_f32_tensor_data("blk.1.attn_norm.weight", {kEmbd}, w.l1_attn_norm);
    m.add_f32_tensor_data("blk.1.post_attention_norm.weight", {kEmbd}, w.l1_ffn_norm);
    m.add_bf16_tensor_data("blk.1.attn_q.weight", {kEmbd, 2u * kHead * kDim}, w.l1_wq);
    m.add_bf16_tensor_data("blk.1.attn_k.weight", {kEmbd, kKv * kDim}, w.l1_wk);
    m.add_bf16_tensor_data("blk.1.attn_v.weight", {kEmbd, kKv * kDim}, w.l1_wv);
    m.add_f32_tensor_data("blk.1.attn_q_norm.weight", {kDim}, w.l1_qnorm);
    m.add_f32_tensor_data("blk.1.attn_k_norm.weight", {kDim}, w.l1_knorm);
    m.add_bf16_tensor_data("blk.1.attn_output.weight", {kHead * kDim, kEmbd}, w.l1_wo);
    m.add_bf16_tensor_data("blk.1.ffn_gate.weight", {kEmbd, kFf}, w.l1_gate);
    m.add_bf16_tensor_data("blk.1.ffn_up.weight", {kEmbd, kFf}, w.l1_up);
    m.add_bf16_tensor_data("blk.1.ffn_down.weight", {kFf, kEmbd}, w.l1_down);

    m.write(path);
}

// Independent CPU FP64 layer-by-layer reference matching Qwen35 dense forward pass.
class CpuQwen35DenseRef {
public:
    explicit CpuQwen35DenseRef(const TinyF32Model& w) : w_(w) {
        past_.assign((size_t) kConvDim * 3, 0.0);
        state_.assign((size_t) kVHeads * kSDim * kSDim, 0.0);
    }

    std::vector<float> step(int32_t tok) {
        const int pos = (int) k_cache_.size();
        std::vector<double> r(kEmbd);
        for (uint32_t i = 0; i < kEmbd; ++i) r[i] = w_.tok_embd[(size_t) tok * kEmbd + i];

        // --- Layer 0: GDN + Dense SwiGLU ---
        {
            std::vector<double> xn = rms_norm(r, w_.l0_attn_norm);
            std::vector<double> proj = matvec(w_.l0_wqkv, xn, kEmbd, kConvDim);
            std::vector<double> z = matvec(w_.l0_wz, xn, kEmbd, kDInner);
            std::vector<double> alpha = matvec(w_.l0_alpha, xn, kEmbd, kVHeads);
            std::vector<double> beta = matvec(w_.l0_beta, xn, kEmbd, kVHeads);

            std::vector<double> qkv(kConvDim);
            for (uint32_t c = 0; c < kConvDim; ++c) {
                double* st = past_.data() + (size_t) c * 3;
                const float* wc = w_.l0_conv.data() + (size_t) c * 4;
                const double y = st[0] * wc[0] + st[1] * wc[1] + st[2] * wc[2] + proj[c] * wc[3];
                st[0] = st[1];
                st[1] = st[2];
                st[2] = proj[c];
                qkv[c] = y / (1.0 + std::exp(-y));
            }
            const size_t keys = (size_t) kKHeads * kSDim;
            for (uint32_t hk = 0; hk < kKHeads; ++hk) {
                double qs = 0.0, ks = 0.0;
                for (uint32_t j = 0; j < kSDim; ++j) {
                    const double qv = qkv[(size_t) hk * kSDim + j];
                    const double kv = qkv[keys + (size_t) hk * kSDim + j];
                    qs += qv * qv;
                    ks += kv * kv;
                }
                const double q_inv = 1.0 / (std::sqrt(qs + kRmsEps) * std::sqrt((double) kSDim));
                const double k_inv = 1.0 / std::sqrt(ks + kRmsEps);
                for (uint32_t j = 0; j < kSDim; ++j) {
                    qkv[(size_t) hk * kSDim + j] *= q_inv;
                    qkv[keys + (size_t) hk * kSDim + j] *= k_inv;
                }
            }
            std::vector<double> gated(kDInner);
            for (uint32_t h = 0; h < kVHeads; ++h) {
                const uint32_t hk = h % kKHeads;
                const double g = alpha[h] + w_.l0_dt[h];
                const double sp = g > 20.0 ? g : std::log(1.0 + std::exp(g));
                const double decay = std::exp(sp * w_.l0_a[h]);
                const double share = 1.0 / (1.0 + std::exp(-beta[h]));
                std::vector<double> o(kSDim, 0.0);
                for (uint32_t j = 0; j < kSDim; ++j) {
                    double* col = state_.data() + ((size_t) h * kSDim + j) * kSDim;
                    double sk = 0.0;
                    for (uint32_t i = 0; i < kSDim; ++i)
                        sk += col[i] * decay * qkv[keys + (size_t) hk * kSDim + i];
                    const double v = qkv[2 * keys + (size_t) h * kSDim + j];
                    const double d = (v - sk) * share;
                    double ov = 0.0;
                    for (uint32_t i = 0; i < kSDim; ++i) {
                        col[i] = col[i] * decay + qkv[keys + (size_t) hk * kSDim + i] * d;
                        ov += col[i] * qkv[(size_t) hk * kSDim + i];
                    }
                    o[j] = ov;
                }
                double os = 0.0;
                for (double v : o) os += v * v;
                const double o_inv = 1.0 / std::sqrt(os / (double) kSDim + kRmsEps);
                for (uint32_t j = 0; j < kSDim; ++j) {
                    const double zg = z[(size_t) h * kSDim + j];
                    const double silu_z = zg / (1.0 + std::exp(-zg));
                    gated[(size_t) h * kSDim + j] = o[j] * o_inv * w_.l0_onorm[j] * silu_z;
                }
            }
            std::vector<double> ao = matvec(w_.l0_wo, gated, kDInner, kEmbd);
            for (uint32_t i = 0; i < kEmbd; ++i) r[i] += ao[i];

            xn = rms_norm(r, w_.l0_ffn_norm);
            std::vector<double> fo = dense_swiglu(xn, w_.l0_gate, w_.l0_up, w_.l0_down);
            for (uint32_t i = 0; i < kEmbd; ++i) r[i] += fo[i];
        }

        // --- Layer 1: Full Attention + Dense SwiGLU ---
        {
            std::vector<double> xn = rms_norm(r, w_.l1_attn_norm);
            std::vector<double> qg = matvec(w_.l1_wq, xn, kEmbd, 2 * kHead * kDim);
            std::vector<double> kraw = matvec(w_.l1_wk, xn, kEmbd, kKv * kDim);
            std::vector<double> v = matvec(w_.l1_wv, xn, kEmbd, kKv * kDim);

            std::vector<double> q(kHead * kDim), k(kKv * kDim);
            const double theta_scale = std::pow((double) kFreqBase, -2.0 / (double) kRot);
            head_norm_rope(qg, 2 * kDim, w_.l1_qnorm, q, kHead, pos, theta_scale);
            head_norm_rope(kraw, kDim, w_.l1_knorm, k, kKv, pos, theta_scale);

            // Store FP16-rounded K and V to match the default FP16 KV cache.
            std::vector<double> k16(k.size()), v16(v.size());
            for (size_t i = 0; i < k.size(); ++i) {
                k16[i] = fp16_round((float) k[i]);
                v16[i] = fp16_round((float) v[i]);
            }
            k_cache_.push_back(std::move(k16));
            v_cache_.push_back(std::move(v16));

            const double scale = 1.0 / std::sqrt((double) kDim);
            const uint32_t per = kHead / kKv;
            std::vector<double> att(kHead * kDim, 0.0);
            for (uint32_t h = 0; h < kHead; ++h) {
                const uint32_t g = h / per;
                std::vector<double> sc(k_cache_.size());
                double mx = -1e300;
                for (size_t t = 0; t < k_cache_.size(); ++t) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < kDim; ++d)
                        dot += q[(size_t) h * kDim + d] * k_cache_[t][(size_t) g * kDim + d];
                    sc[t] = dot * scale;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (double& s : sc) {
                    s = std::exp(s - mx);
                    sum += s;
                }
                for (size_t t = 0; t < v_cache_.size(); ++t) {
                    const double wt = sc[t] / sum;
                    for (uint32_t d = 0; d < kDim; ++d)
                        att[(size_t) h * kDim + d] += wt * v_cache_[t][(size_t) g * kDim + d];
                }
                for (uint32_t d = 0; d < kDim; ++d) {
                    const double gv = qg[(size_t) h * 2 * kDim + kDim + d];
                    att[(size_t) h * kDim + d] *= 1.0 / (1.0 + std::exp(-gv));
                }
            }
            std::vector<double> ao = matvec(w_.l1_wo, att, kHead * kDim, kEmbd);
            for (uint32_t i = 0; i < kEmbd; ++i) r[i] += ao[i];

            xn = rms_norm(r, w_.l1_ffn_norm);
            std::vector<double> fo = dense_swiglu(xn, w_.l1_gate, w_.l1_up, w_.l1_down);
            for (uint32_t i = 0; i < kEmbd; ++i) r[i] += fo[i];
        }

        std::vector<double> out_h = rms_norm(r, w_.out_norm);
        std::vector<double> lg = matvec(w_.output, out_h, kEmbd, kVocab);
        std::vector<float> res(kVocab);
        for (uint32_t i = 0; i < kVocab; ++i) res[i] = (float) lg[i];
        return res;
    }

private:
    static std::vector<double> rms_norm(const std::vector<double>& x, const std::vector<float>& w) {
        double ss = 0.0;
        for (double v : x) ss += v * v;
        const double inv = 1.0 / std::sqrt(ss / (double) x.size() + kRmsEps);
        std::vector<double> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
        return y;
    }

    static std::vector<double> matvec(const std::vector<float>& w, const std::vector<double>& x, uint32_t n_in,
                                      uint32_t n_out) {
        std::vector<double> y(n_out, 0.0);
        for (uint32_t o = 0; o < n_out; ++o) {
            double s = 0.0;
            const float* row = w.data() + (size_t) o * n_in;
            for (uint32_t i = 0; i < n_in; ++i) s += (double) row[i] * x[i];
            y[o] = s;
        }
        return y;
    }

    static std::vector<double> dense_swiglu(const std::vector<double>& xn, const std::vector<float>& wg,
                                            const std::vector<float>& wu, const std::vector<float>& wd) {
        std::vector<double> g = matvec(wg, xn, kEmbd, kFf);
        std::vector<double> u = matvec(wu, xn, kEmbd, kFf);
        std::vector<double> h(kFf);
        for (uint32_t i = 0; i < kFf; ++i) h[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
        return matvec(wd, h, kFf, kEmbd);
    }

    static void head_norm_rope(const std::vector<double>& x, uint32_t x_stride, const std::vector<float>& w,
                               std::vector<double>& y, uint32_t heads, int pos, double theta_scale) {
        const uint32_t half = kRot / 2;
        for (uint32_t h = 0; h < heads; ++h) {
            const double* xr = x.data() + (size_t) h * x_stride;
            double* yr = y.data() + (size_t) h * kDim;
            double ss = 0.0;
            for (uint32_t i = 0; i < kDim; ++i) ss += xr[i] * xr[i];
            const double sc = 1.0 / std::sqrt(ss / (double) kDim + kRmsEps);
            for (uint32_t j = 0; j < half; ++j) {
                const double theta = (double) pos * std::pow(theta_scale, (double) j);
                const double x0 = xr[j] * sc * w[j];
                const double x1 = xr[j + half] * sc * w[j + half];
                const double c = std::cos(theta), s = std::sin(theta);
                yr[j] = x0 * c - x1 * s;
                yr[j + half] = x0 * s + x1 * c;
            }
            for (uint32_t i = kRot; i < kDim; ++i) yr[i] = xr[i] * sc * w[i];
        }
    }

    const TinyF32Model& w_;
    std::vector<double> past_;
    std::vector<double> state_;
    std::vector<std::vector<double>> k_cache_;
    std::vector<std::vector<double>> v_cache_;
};

struct Q8SynthConfig {
    bool embedded_mtp = false;
    bool include_mrope_sections = true;
    bool use_ffn_norm_alias = false;
    bool array_feed_forward = false;
    uint32_t ff = kFf;
    uint32_t seed_base = 2000u;
};

void write_tiny_qwen35_dense_q8(const fs::path& path, const Q8SynthConfig& cfg = {}) {
    const uint32_t kTrunk = 2u;
    const uint32_t kAll = kTrunk + (cfg.embedded_mtp ? 1u : 0u);
    GgufBuilder m;
    m.add_str("general.architecture", "qwen35");
    m.add_u32("qwen35.block_count", kAll);
    if (cfg.embedded_mtp) m.add_u32("qwen35.nextn_predict_layers", 1u);
    m.add_u32("qwen35.embedding_length", kEmbd);
    m.add_u32("qwen35.vocab_size", kVocab);
    m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
    if (cfg.array_feed_forward) {
        m.add_u32_arr("qwen35.feed_forward_length", std::vector<uint32_t>(kAll, cfg.ff));
    } else {
        m.add_u32("qwen35.feed_forward_length", cfg.ff);
    }
    m.add_u32("qwen35.attention.head_count", kHead);
    m.add_u32("qwen35.attention.head_count_kv", kKv);
    m.add_u32("qwen35.attention.key_length", kDim);
    m.add_u32("qwen35.attention.value_length", kDim);
    m.add_u32("qwen35.rope.dimension_count", kRot);
    if (cfg.include_mrope_sections) m.add_u32_arr("qwen35.rope.dimension_sections", {11u, 11u, 10u, 0u});
    m.add_f32("qwen35.rope.freq_base", kFreqBase);
    m.add_u32("qwen35.ssm.state_size", kSDim);
    m.add_u32("qwen35.ssm.group_count", kKHeads);
    m.add_u32("qwen35.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen35.ssm.inner_size", kDInner);
    m.add_u32("qwen35.ssm.conv_kernel", kConv);

    uint32_t seed = cfg.seed_base;
    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);

    const char* ffn_norm_key = cfg.use_ffn_norm_alias ? "ffn_norm.weight" : "post_attention_norm.weight";
    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(p + ffn_norm_key, {kEmbd}, 1.0f);
        if (il == 0) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.15f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.05f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.45f);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_norm.weight", {kSDim}, 1.0f);
            m.add_q8_0_tensor(p + "ssm_out.weight", {kDInner, kEmbd}, ++seed);
        } else {
            m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
            m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
            m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
            m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
        }
        m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, cfg.ff}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, cfg.ff}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down.weight", {cfg.ff, kEmbd}, ++seed);
    }
    if (cfg.embedded_mtp) {
        const std::string mp = "blk." + std::to_string(kTrunk) + ".";
        m.add_q8_0_tensor(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, ++seed);
        m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(mp + "nextn.hnorm.weight", {kEmbd}, 1.0f);
        m.add_f32_tensor(mp + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
    }
    m.write(path);
}

void write_external_dense_draft_gguf(const fs::path& path, uint32_t block_idx, uint32_t ff) {
    GgufBuilder m;
    m.add_str("general.architecture", "qwen35");
    uint32_t seed = 5000u;
    const std::string p = "blk." + std::to_string(block_idx) + ".";
    m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(p + "post_attention_norm.weight", {kEmbd}, 1.0f);
    m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, 2u * kHead * kDim}, ++seed);
    m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kKv * kDim}, ++seed);
    m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kKv * kDim}, ++seed);
    m.add_f32_tensor(p + "attn_q_norm.weight", {kDim}, 1.0f);
    m.add_f32_tensor(p + "attn_k_norm.weight", {kDim}, 1.0f);
    m.add_q8_0_tensor(p + "attn_output.weight", {kHead * kDim, kEmbd}, ++seed);
    m.add_q8_0_tensor(p + "ffn_gate.weight", {kEmbd, ff}, ++seed);
    m.add_q8_0_tensor(p + "ffn_up.weight", {kEmbd, ff}, ++seed);
    m.add_q8_0_tensor(p + "ffn_down.weight", {ff, kEmbd}, ++seed);
    m.add_q8_0_tensor(p + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, ++seed);
    m.add_f32_tensor(p + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(p + "nextn.hnorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(p + "nextn.shared_head_norm.weight", {kEmbd}, 1.0f);
    m.write(path);
}

bool all_finite(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

int argmax(const float* p, size_t n) {
    int best = 0;
    for (size_t i = 1; i < n; ++i)
        if (p[i] > p[best]) best = (int) i;
    return best;
}

Options base_opts(const fs::path& model_path, KvFmt kv = KvFmt::kFp16) {
    Options o;
    o.model = model_path.string();
    o.max_context = 512;
    o.prompt_batch = 64;
    o.kv_format = kv;
    o.threads = 2;
    return o;
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void test_f32_reference_parity(const fs::path& dir) {
    const fs::path f32_path = dir / "tiny-qwen35-dense-f32.gguf";
    const TinyF32Model weights = write_tiny_qwen35_dense_f32(f32_path);

    std::vector<int32_t> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[(size_t) i] = (i * 7 + 3) % (int) kVocab;

    CpuQwen35DenseRef ref(weights);
    std::vector<float> ref_pf_logits;
    for (int32_t tok : prompt) ref_pf_logits = ref.step(tok);

    std::vector<int32_t> dec_toks;
    std::vector<std::vector<float>> ref_dec_logits;
    int32_t cur = argmax(ref_pf_logits.data(), kVocab);
    for (int s = 0; s < 4; ++s) {
        dec_toks.push_back(cur);
        ref_dec_logits.push_back(ref.step(cur));
        cur = argmax(ref_dec_logits.back().data(), kVocab);
    }

    // 1a. FP16 KV exact reference parity (prefill + 4-step decode)
    std::vector<float> fp16_pf(kVocab);
    std::vector<std::vector<float>> fp16_dec(4, std::vector<float>(kVocab));
    {
        auto eng = Engine::open(base_opts(f32_path, KvFmt::kFp16));
        require(eng->sees(), "qwen35 dense with MRoPE sections should report sees() == true");
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(all_finite(eng->logits(), kVocab), "FP16 prefill logits contain NaN/Inf");
        std::memcpy(fp16_pf.data(), eng->logits(), kVocab * sizeof(float));
        const float pf_err = max_abs_diff(fp16_pf.data(), ref_pf_logits.data(), kVocab);
        require(pf_err < 5e-3f, "FP16 prefill max_abs_diff vs CPU FP64 ref too large: " + std::to_string(pf_err));
        require(argmax(fp16_pf.data(), kVocab) == argmax(ref_pf_logits.data(), kVocab),
                "FP16 prefill greedy mismatch vs CPU FP64 ref");
        for (int s = 0; s < 4; ++s) {
            eng->eval(&dec_toks[(size_t) s], 1, true);
            require(all_finite(eng->logits(), kVocab), "FP16 decode logits contain NaN/Inf");
            std::memcpy(fp16_dec[(size_t) s].data(), eng->logits(), kVocab * sizeof(float));
            const float err = max_abs_diff(fp16_dec[(size_t) s].data(), ref_dec_logits[(size_t) s].data(), kVocab);
            require(err < 5e-3f, "FP16 decode step " + std::to_string(s) + " max_abs_diff=" + std::to_string(err));
            require(argmax(fp16_dec[(size_t) s].data(), kVocab) == argmax(ref_dec_logits[(size_t) s].data(), kVocab),
                    "FP16 decode step " + std::to_string(s) + " greedy mismatch vs CPU ref");
        }
        std::printf("PASS: test_f32_reference_parity [fp16] (pf_err=%.2e)\n", pf_err);
    }

    // 1b. Q8_0 KV parity
    {
        auto eng = Engine::open(base_opts(f32_path, KvFmt::kQ8_0));
        require(eng->kv_format() == (int) KvFmt::kQ8_0, "expected kQ8_0 KV format");
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(all_finite(eng->logits(), kVocab), "Q8_0 prefill logits contain NaN/Inf");
        const float pf_err = max_abs_diff(eng->logits(), fp16_pf.data(), kVocab);
        require(pf_err < 5e-2f, "Q8_0 prefill diff vs FP16 too large: " + std::to_string(pf_err));
        float dec_err = 0.0f;
        for (int s = 0; s < 4; ++s) {
            eng->eval(&dec_toks[(size_t) s], 1, true);
            require(all_finite(eng->logits(), kVocab), "Q8_0 decode logits contain NaN/Inf");
            dec_err = std::max(dec_err, max_abs_diff(eng->logits(), fp16_dec[(size_t) s].data(), kVocab));
        }
        require(dec_err < 5e-2f, "Q8_0 decode diff vs FP16 too large: " + std::to_string(dec_err));
        std::printf("PASS: test_f32_reference_parity [q8_0] (pf_err=%.2e, dec_err=%.2e)\n", pf_err, dec_err);
    }

    // 1c. Q4_0 KV parity
    {
        auto eng = Engine::open(base_opts(f32_path, KvFmt::kQ4_0));
        require(eng->kv_format() == (int) KvFmt::kQ4_0, "expected kQ4_0 KV format");
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(all_finite(eng->logits(), kVocab), "Q4_0 prefill logits contain NaN/Inf");
        const float pf_err = max_abs_diff(eng->logits(), fp16_pf.data(), kVocab);
        require(pf_err < 1.5e-1f, "Q4_0 prefill diff vs FP16 too large: " + std::to_string(pf_err));
        float dec_err = 0.0f;
        for (int s = 0; s < 4; ++s) {
            eng->eval(&dec_toks[(size_t) s], 1, true);
            require(all_finite(eng->logits(), kVocab), "Q4_0 decode logits contain NaN/Inf");
            dec_err = std::max(dec_err, max_abs_diff(eng->logits(), fp16_dec[(size_t) s].data(), kVocab));
        }
        require(dec_err < 1.5e-1f, "Q4_0 decode diff vs FP16 too large: " + std::to_string(dec_err));
        std::printf("PASS: test_f32_reference_parity [q4_0] (pf_err=%.2e, dec_err=%.2e)\n", pf_err, dec_err);
    }

#if defined(STRATA_GPU_METAL)
    // 1d. Metal KvFmt::kAuto selects Q8_0 for compatible qwen35 dense head geometry
    {
        auto eng = Engine::open(base_opts(f32_path, KvFmt::kAuto));
        require(eng->kv_format() == (int) KvFmt::kQ8_0, "Metal kAuto should resolve qwen35 dense to kQ8_0");
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(all_finite(eng->logits(), kVocab), "Metal kAuto logits contain NaN/Inf");
        std::printf("PASS: test_f32_reference_parity [metal-kAuto->q8_0]\n");
    }
#endif

    // 1e. BasinKV on dense qwen35 (short context stays exact vs FP16)
    {
        Options bo = base_opts(f32_path, KvFmt::kFp16);
        bo.basinkv = true;
        bo.basinkv_resident = 256;
        auto eng = Engine::open(bo);
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(all_finite(eng->logits(), kVocab), "BasinKV prefill logits contain NaN/Inf");
        const float pf_err = max_abs_diff(eng->logits(), fp16_pf.data(), kVocab);
        require(pf_err < 5e-3f, "BasinKV short-context prefill diff vs FP16: " + std::to_string(pf_err));
        for (int s = 0; s < 4; ++s) {
            eng->eval(&dec_toks[(size_t) s], 1, true);
            require(all_finite(eng->logits(), kVocab), "BasinKV decode logits contain NaN/Inf");
            const float err = max_abs_diff(eng->logits(), fp16_dec[(size_t) s].data(), kVocab);
            require(err < 5e-3f, "BasinKV short-context decode diff vs FP16: " + std::to_string(err));
        }
        std::printf("PASS: test_f32_reference_parity [basinkv] (pf_err=%.2e)\n", pf_err);
    }
}

void test_q8_prefill_parity_and_graphs(const fs::path& dir) {
    const fs::path q8_path = dir / "tiny-qwen35-dense-q8.gguf";
    write_tiny_qwen35_dense_q8(q8_path);

    std::vector<int32_t> prompt(40);
    for (int i = 0; i < 40; ++i) prompt[(size_t) i] = (i * 11 + 5) % (int) kVocab;

    for (KvFmt kv : {KvFmt::kFp16, KvFmt::kQ8_0, KvFmt::kQ4_0}) {
        const char* tag = kv == KvFmt::kFp16 ? "fp16" : (kv == KvFmt::kQ8_0 ? "q8_0" : "q4_0");

        // Reference: token-by-token (graphs OFF)
        std::vector<float> ref_pf(kVocab), ref_d1(kVocab), ref_d2(kVocab);
        int32_t tok1 = 0, tok2 = 0;
        {
            Options o = base_opts(q8_path, kv);
            o.graphs = false;
            auto eng = Engine::open(o);
            for (size_t i = 0; i < prompt.size(); ++i)
                eng->eval(&prompt[i], 1, i + 1 == prompt.size());
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " 1-by-1 prefill non-finite");
            std::memcpy(ref_pf.data(), eng->logits(), kVocab * sizeof(float));
            tok1 = argmax(ref_pf.data(), kVocab);
            eng->eval(&tok1, 1, true);
            std::memcpy(ref_d1.data(), eng->logits(), kVocab * sizeof(float));
            tok2 = argmax(ref_d1.data(), kVocab);
            eng->eval(&tok2, 1, true);
            std::memcpy(ref_d2.data(), eng->logits(), kVocab * sizeof(float));
        }

        // One-shot prefill (40 >= kStageRows=32 -> exercises Mmq) with graphs ON
        std::vector<float> oneshot_pf(kVocab), oneshot_d1(kVocab), oneshot_d2(kVocab);
        {
            Options o = base_opts(q8_path, kv);
            o.graphs = true;
            auto eng = Engine::open(o);
            eng->eval(prompt.data(), (int) prompt.size(), true);
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " one-shot prefill non-finite");
            std::memcpy(oneshot_pf.data(), eng->logits(), kVocab * sizeof(float));
            eng->eval(&tok1, 1, true);
            std::memcpy(oneshot_d1.data(), eng->logits(), kVocab * sizeof(float));
            eng->eval(&tok2, 1, true);
            std::memcpy(oneshot_d2.data(), eng->logits(), kVocab * sizeof(float));
        }
        const float diff_one_pf = max_abs_diff(oneshot_pf.data(), ref_pf.data(), kVocab);
        const float diff_one_d1 = max_abs_diff(oneshot_d1.data(), ref_d1.data(), kVocab);
        const float diff_one_d2 = max_abs_diff(oneshot_d2.data(), ref_d2.data(), kVocab);
        // One-shot (n >= kStageRows=32) runs Mmq/FP16 GEMM while 1-by-1 runs Q8_1 MMVQ; under 4-bit KV a small
        // activation difference before store_q4 can flip a Q4_0 bucket boundary, so allow a wider Q4_0 bound.
        const float one_tol = kv == KvFmt::kQ4_0 ? 1.5e-1f : 5e-2f;
        require(diff_one_pf < one_tol && diff_one_d1 < one_tol && diff_one_d2 < one_tol,
                std::string(tag) + " one-shot vs 1-by-1 diff too large: pf=" + std::to_string(diff_one_pf) +
                    " d1=" + std::to_string(diff_one_d1) + " d2=" + std::to_string(diff_one_d2));

        // Chunked prefill (16 + 16 + 8, all < kStageRows -> same MMVQ path as 1-by-1) with graphs ON
        {
            Options o = base_opts(q8_path, kv);
            o.graphs = true;
            auto eng = Engine::open(o);
            eng->eval(prompt.data(), 16, false);
            eng->eval(prompt.data() + 16, 16, false);
            eng->eval(prompt.data() + 32, 8, true);
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " chunked prefill non-finite");
            const float c_pf = max_abs_diff(eng->logits(), ref_pf.data(), kVocab);
            eng->eval(&tok1, 1, true);
            const float c_d1 = max_abs_diff(eng->logits(), ref_d1.data(), kVocab);
            require(c_pf < one_tol && c_d1 < one_tol,
                    std::string(tag) + " chunked vs 1-by-1 diff too large: pf=" + std::to_string(c_pf) +
                        " d1=" + std::to_string(c_d1));
        }

        // Engine::read() multi-call prefill (prompt_batch=32 over 40 tokens -> 32 + 8)
        {
            Options o = base_opts(q8_path, kv);
            o.prompt_batch = 32;
            o.graphs = true;
            auto eng = Engine::open(o);
            require(eng->read(prompt.data(), (int) prompt.size() - 1), std::string(tag) + " read() returned false");
            eng->end_read();
            eng->eval(&prompt.back(), 1, true);
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " read() tail logits non-finite");
            const float r_pf = max_abs_diff(eng->logits(), ref_pf.data(), kVocab);
            require(r_pf < one_tol, std::string(tag) + " read() vs 1-by-1 diff too large: " + std::to_string(r_pf));
        }

        std::printf("PASS: test_q8_prefill_parity_and_graphs [%s] (one_pf=%.2e, one_d1=%.2e, one_d2=%.2e)\n", tag,
                    diff_one_pf, diff_one_d1, diff_one_d2);
    }
}

void test_batch_concurrency(const fs::path& dir) {
    const fs::path q8_path = dir / "tiny-qwen35-dense-q8.gguf";
    const std::vector<int32_t> p0 = {1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    const std::vector<int32_t> p1 = {2, 4, 8, 16, 32, 3, 6, 12, 24, 48, 7, 14, 28, 56, 11, 22, 44, 19, 38};
    const int kSteps = 5;

    auto run_solo = [&](const std::vector<int32_t>& prompt, std::vector<int32_t>& out_toks,
                        std::vector<std::vector<float>>& out_logits) {
        Options o = base_opts(q8_path, KvFmt::kFp16);
        auto eng = Engine::open(o);
        eng->eval(prompt.data(), (int) prompt.size(), true);
        int32_t cur = argmax(eng->logits(), kVocab);
        for (int s = 0; s < kSteps; ++s) {
            out_toks.push_back(cur);
            eng->eval(&cur, 1, true);
            require(all_finite(eng->logits(), kVocab), "solo decode logits non-finite");
            out_logits.emplace_back(eng->logits(), eng->logits() + kVocab);
            cur = argmax(eng->logits(), kVocab);
        }
    };

    std::vector<int32_t> solo0_toks, solo1_toks;
    std::vector<std::vector<float>> solo0_logits, solo1_logits;
    run_solo(p0, solo0_toks, solo0_logits);
    run_solo(p1, solo1_toks, solo1_logits);

    Options bo = base_opts(q8_path, KvFmt::kFp16);
    bo.batch = 2;
    auto eng = Engine::open(bo);
    eng->bind(0);
    eng->eval(p0.data(), (int) p0.size(), true);
    const int32_t t0_start = argmax(eng->logits(), kVocab);
    require(t0_start == solo0_toks[0], "batch seq0 prefill greedy mismatch");

    // Verify copy_seq(0, 2) before stepping
    eng->copy_seq(0, 2);

    eng->bind(1);
    eng->eval(p1.data(), (int) p1.size(), true);
    const int32_t t1_start = argmax(eng->logits(), kVocab);
    require(t1_start == solo1_toks[0], "batch seq1 prefill greedy mismatch");

    float max_err = 0.0f;
    for (int s = 0; s < kSteps; ++s) {
        const int seqs[3] = {0, 1, 2};
        const int32_t toks[3] = {solo0_toks[(size_t) s], solo1_toks[(size_t) s], solo0_toks[(size_t) s]};
        eng->step(seqs, toks, 3);
        const float* l0 = eng->logits_of(0);
        const float* l1 = eng->logits_of(1);
        const float* l2 = eng->logits_of(2);
        require(all_finite(l0, kVocab) && all_finite(l1, kVocab) && all_finite(l2, kVocab),
                "batched step logits non-finite");
        const float e0 = max_abs_diff(l0, solo0_logits[(size_t) s].data(), kVocab);
        const float e1 = max_abs_diff(l1, solo1_logits[(size_t) s].data(), kVocab);
        const float e2 = max_abs_diff(l2, solo0_logits[(size_t) s].data(), kVocab);
        max_err = std::max({max_err, e0, e1, e2});
        require(e0 < 2e-3f && e1 < 2e-3f && e2 < 2e-3f,
                "batched step " + std::to_string(s) + " diff vs solo too large: " + std::to_string(max_err));
        require(argmax(l0, kVocab) == argmax(solo0_logits[(size_t) s].data(), kVocab), "batch seq0 greedy mismatch");
        require(argmax(l1, kVocab) == argmax(solo1_logits[(size_t) s].data(), kVocab), "batch seq1 greedy mismatch");
        require(argmax(l2, kVocab) == argmax(solo0_logits[(size_t) s].data(), kVocab), "copy_seq seq2 greedy mismatch");
    }
    std::printf("PASS: test_batch_concurrency (max_err=%.2e)\n", max_err);
}

void test_snapshot_save_restore(const fs::path& dir) {
    const fs::path q8_path = dir / "tiny-qwen35-dense-q8.gguf";
    std::vector<int32_t> prefix(24);
    for (int i = 0; i < 24; ++i) prefix[(size_t) i] = (i * 5 + 1) % (int) kVocab;
    const std::vector<int32_t> suffix = {7, 13, 29, 43};

    for (KvFmt kv : {KvFmt::kFp16, KvFmt::kQ8_0, KvFmt::kQ4_0}) {
        const char* tag = kv == KvFmt::kFp16 ? "fp16" : (kv == KvFmt::kQ8_0 ? "q8_0" : "q4_0");
        auto eng = Engine::open(base_opts(q8_path, kv));

        // 1. Cold continuous run: prefix -> save -> suffix
        eng->eval(prefix.data(), (int) prefix.size(), false);
        const int64_t saved_pos = eng->pos();
        require(saved_pos == (int64_t) prefix.size(), "unexpected saved pos");
        std::vector<uint8_t> saved_state(eng->state_bytes());
        std::vector<uint8_t> saved_rows((size_t) saved_pos * eng->row_bytes());
        eng->save_state(saved_state.data());
        eng->save_rows(0, saved_pos, saved_rows.data());

        std::vector<std::vector<float>> cold_logits;
        for (int32_t tok : suffix) {
            eng->eval(&tok, 1, true);
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " cold suffix non-finite");
            cold_logits.emplace_back(eng->logits(), eng->logits() + kVocab);
        }

        // 2. Poison caches with unrelated tokens, reset, restore prefix, and replay suffix
        eng->reset();
        const std::vector<int32_t> junk(30, 63);
        eng->eval(junk.data(), (int) junk.size(), false);
        eng->reset();
        eng->load_rows(saved_rows.data(), 0, saved_pos, 0, saved_pos);
        eng->load_state(saved_state.data(), saved_pos);
        require(eng->pos() == saved_pos, "pos mismatch after load_state");

        float max_err = 0.0f;
        for (size_t i = 0; i < suffix.size(); ++i) {
            eng->eval(&suffix[i], 1, true);
            require(all_finite(eng->logits(), kVocab), std::string(tag) + " restored suffix non-finite");
            const float err = max_abs_diff(eng->logits(), cold_logits[i].data(), kVocab);
            max_err = std::max(max_err, err);
            require(err < 1e-4f, std::string(tag) + " restore mismatch at step " + std::to_string(i) + ": " +
                                     std::to_string(err));
            require(argmax(eng->logits(), kVocab) == argmax(cold_logits[i].data(), kVocab),
                    std::string(tag) + " restore greedy mismatch at step " + std::to_string(i));
        }
        std::printf("PASS: test_snapshot_save_restore [%s] (max_err=%.2e)\n", tag, max_err);
    }
}

void test_dense_mtp_draft_and_batch_mtp(const fs::path& dir) {
    const fs::path mtp_path = dir / "tiny-qwen35-dense-mtp.gguf";
    Q8SynthConfig cfg;
    cfg.embedded_mtp = true;
    cfg.seed_base = 3100u;
    write_tiny_qwen35_dense_q8(mtp_path, cfg);

    const std::vector<int32_t> prompt = {2, 9, 14, 21, 35, 42, 51, 7, 18, 27};

    // 5a. Solo draft() + window() + keep() parity against solo eval() (both full accept & partial accept)
    {
        Options o_ref = base_opts(mtp_path, KvFmt::kFp16);
        o_ref.draft = false;
        auto ref = Engine::open(o_ref);
        ref->eval(prompt.data(), (int) prompt.size(), true);
        const int32_t t0 = argmax(ref->logits(), kVocab);

        Options o_mtp = base_opts(mtp_path, KvFmt::kFp16);
        o_mtp.draft = true;
        o_mtp.window = 3;
        auto eng = Engine::open(o_mtp);
        eng->eval(prompt.data(), (int) prompt.size(), true);
        require(argmax(eng->logits(), kVocab) == t0, "MTP prefill greedy mismatch vs no-draft");

        float p0 = 0.0f, p1 = 0.0f;
        const int32_t g0 = eng->draft(t0, 0, &p0);
        const int32_t g1 = eng->draft(g0, 1, &p1);
        require(g0 >= 0 && g0 < (int32_t) kVocab && std::isfinite(p0) && p0 > 0.0f && p0 <= 1.0001f,
                "invalid dense MTP draft(0) output");
        require(g1 >= 0 && g1 < (int32_t) kVocab && std::isfinite(p1) && p1 > 0.0f && p1 <= 1.0001f,
                "invalid dense MTP draft(1) output");

        // Verify window({t0, g0, g1}) + partial rollback keep(1), then full keep(2)
        const int32_t win1[3] = {t0, g0, g1};
        eng->window(win1, 3);
        require(all_finite(eng->logits_of(0), kVocab) && all_finite(eng->logits_of(1), kVocab) &&
                    all_finite(eng->logits_of(2), kVocab),
                "MTP window logits non-finite");

        ref->eval(&t0, 1, true);
        const float err0 = max_abs_diff(eng->logits_of(0), ref->logits(), kVocab);
        require(err0 < 2e-3f, "window(0) vs solo eval diff: " + std::to_string(err0));
        const int32_t real_next = argmax(ref->logits(), kVocab);

        // Keep only 1 token (rollback g0, g1) and verify next step matches ref!
        eng->keep(1);
        require(eng->pos() == ref->pos(), "pos mismatch after keep(1)");

        float p2 = 0.0f;
        const int32_t g2 = eng->draft(real_next, 0, &p2);
        require(g2 >= 0 && g2 < (int32_t) kVocab && std::isfinite(p2) && p2 > 0.0f, "post-keep draft(0) invalid");
        const int32_t win2[2] = {real_next, g2};
        eng->window(win2, 2);
        ref->eval(&real_next, 1, true);
        const float err1 = max_abs_diff(eng->logits_of(0), ref->logits(), kVocab);
        require(err1 < 2e-3f, "post-rollback window(0) vs solo eval diff: " + std::to_string(err1));
        ref->eval(&g2, 1, true);
        const float err2 = max_abs_diff(eng->logits_of(1), ref->logits(), kVocab);
        require(err2 < 2e-3f, "window(1) vs solo eval diff: " + std::to_string(err2));
        eng->keep(2);
        require(eng->pos() == ref->pos(), "pos mismatch after keep(2)");

        const int32_t after = argmax(ref->logits(), kVocab);
        eng->eval(&after, 1, true);
        ref->eval(&after, 1, true);
        const float err3 = max_abs_diff(eng->logits(), ref->logits(), kVocab);
        require(err3 < 2e-3f, "post-keep(2) eval vs solo diff: " + std::to_string(err3));
        std::printf("PASS: test_dense_mtp_draft_and_batch_mtp [solo-mtp] (g0=%d p0=%.3f, max_err=%.2e)\n", g0, p0,
                    std::max({err0, err1, err2, err3}));
    }

    // 5b. Multi-sequence --batch 2 --batch-mtp (draft_many + step with guesses + keep_step)
    {
        Options bo = base_opts(mtp_path, KvFmt::kFp16);
        bo.batch = 2;
        bo.draft = true;
        bo.batch_mtp = true;
        auto eng = Engine::open(bo);
        require(eng->steps_guesses(), "dense qwen35 with embedded MTP should enable steps_guesses()");

        const std::vector<int32_t> p_a = {3, 6, 9, 12, 15, 18, 21};
        const std::vector<int32_t> p_b = {4, 8, 12, 16, 20, 24, 28, 32, 36};
        eng->bind(0);
        eng->eval(p_a.data(), (int) p_a.size(), true);
        const int32_t ta = argmax(eng->logits(), kVocab);
        eng->bind(1);
        eng->eval(p_b.data(), (int) p_b.size(), true);
        const int32_t tb = argmax(eng->logits(), kVocab);

        const int seqs[2] = {0, 1};
        const int32_t toks[2] = {ta, tb};
        int32_t guesses[2] = {-1, -1};
        eng->draft_many(seqs, toks, 2, guesses);
        require(guesses[0] >= 0 && guesses[0] < (int32_t) kVocab && guesses[1] >= 0 && guesses[1] < (int32_t) kVocab,
                "draft_many produced invalid dense MTP guesses");

        eng->step(seqs, toks, 2, guesses);
        // Layout: row 0 = seq0 tok, row 1 = seq0 guess, row 2 = seq1 tok, row 3 = seq1 guess
        for (int r = 0; r < 4; ++r)
            require(all_finite(eng->logits_of(r), kVocab), "batch-mtp step logits non-finite at row " + std::to_string(r));
        const int kept[2] = {2, 1};   // accept seq0's guess, reject seq1's guess
        eng->keep_step(kept);

        // Verify against solo reference for both sequences
        Options ro = base_opts(mtp_path, KvFmt::kFp16);
        ro.draft = false;
        auto ref = Engine::open(ro);
        ref->eval(p_a.data(), (int) p_a.size(), false);
        ref->eval(&ta, 1, false);
        ref->eval(&guesses[0], 1, false);
        const int32_t probe_a = 17;
        ref->eval(&probe_a, 1, true);
        std::vector<float> ref_a(ref->logits(), ref->logits() + kVocab);

        ref->reset();
        ref->eval(p_b.data(), (int) p_b.size(), false);
        ref->eval(&tb, 1, false);
        const int32_t probe_b = 23;
        ref->eval(&probe_b, 1, true);
        std::vector<float> ref_b(ref->logits(), ref->logits() + kVocab);

        const int32_t probes[2] = {probe_a, probe_b};
        eng->step(seqs, probes, 2);
        const float ea = max_abs_diff(eng->logits_of(0), ref_a.data(), kVocab);
        const float eb = max_abs_diff(eng->logits_of(1), ref_b.data(), kVocab);
        require(ea < 2e-3f && eb < 2e-3f,
                "batch-mtp post-keep_step diff vs solo too large: ea=" + std::to_string(ea) + " eb=" + std::to_string(eb));
        std::printf("PASS: test_dense_mtp_draft_and_batch_mtp [batch-mtp] (g={%d,%d}, ea=%.2e, eb=%.2e)\n", guesses[0],
                    guesses[1], ea, eb);
    }

    // 5c. External --draft-model matching & mismatched FFN gate validation
    {
        const fs::path trunk_path = dir / "tiny-qwen35-dense-q8.gguf";
        const fs::path ext_ok = dir / "tiny-qwen35-dense-ext-draft-ok.gguf";
        const fs::path ext_bad = dir / "tiny-qwen35-dense-ext-draft-bad.gguf";
        write_external_dense_draft_gguf(ext_ok, 2u, kFf);
        write_external_dense_draft_gguf(ext_bad, 2u, 256u);

        Options ok_opt = base_opts(trunk_path, KvFmt::kFp16);
        ok_opt.draft = true;
        ok_opt.draft_model = ext_ok.string();
        auto eng = Engine::open(ok_opt);
        eng->eval(prompt.data(), (int) prompt.size(), true);
        float p = 0.0f;
        const int32_t g = eng->draft(argmax(eng->logits(), kVocab), 0, &p);
        require(g >= 0 && g < (int32_t) kVocab && std::isfinite(p) && p > 0.0f, "external dense draft failed");

        Options bad_opt = base_opts(trunk_path, KvFmt::kFp16);
        bad_opt.draft = true;
        bad_opt.draft_model = ext_bad.string();
        bool threw = false;
        try {
            (void) Engine::open(bad_opt);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("FFN gate") != std::string::npos;
        }
        require(threw, "mismatched external dense draft FFN gate shape should be rejected");
        std::printf("PASS: test_dense_mtp_draft_and_batch_mtp [external-draft-check]\n");
    }
}

void test_validation_and_fallbacks(const fs::path& dir) {
    // 6a. Text-only qwen35 (no rope.dimension_sections), ffn_norm.weight alias, uniform feed_forward_length array
    {
        const fs::path alt_path = dir / "tiny-qwen35-dense-textonly.gguf";
        Q8SynthConfig cfg;
        cfg.include_mrope_sections = false;
        cfg.use_ffn_norm_alias = true;
        cfg.array_feed_forward = true;
        cfg.seed_base = 4100u;
        write_tiny_qwen35_dense_q8(alt_path, cfg);

        auto eng = Engine::open(base_opts(alt_path, KvFmt::kFp16));
        require(!eng->sees(), "text-only qwen35 without rope.dimension_sections should report sees() == false");
        const std::vector<int32_t> p = {1, 2, 3, 4, 5, 6};
        eng->eval(p.data(), (int) p.size(), true);
        require(all_finite(eng->logits(), kVocab), "text-only qwen35 logits non-finite");
        std::printf("PASS: test_validation_and_fallbacks [text-only/ffn_norm/array-ff]\n");
    }

    // 6b. qwen35 with --cache-bias rejected cleanly at Engine::open()
    {
        const fs::path q8_path = dir / "tiny-qwen35-dense-q8.gguf";
        Options o = base_opts(q8_path, KvFmt::kFp16);
        o.cache_bias = 0.25f;
        bool threw = false;
        try {
            (void) Engine::open(o);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("--cache-bias") != std::string::npos;
        }
        require(threw, "qwen35 dense should reject --cache-bias");
        std::printf("PASS: test_validation_and_fallbacks [reject-cache-bias]\n");
    }

    // 6c. qwen35 with expert_count > 0 rejected cleanly
    {
        const fs::path bad_exp = dir / "bad-qwen35-with-experts.gguf";
        GgufBuilder m;
        m.add_str("general.architecture", "qwen35");
        m.add_u32("qwen35.block_count", 1u);
        m.add_u32("qwen35.embedding_length", kEmbd);
        m.add_u32("qwen35.vocab_size", kVocab);
        m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
        m.add_u32("qwen35.feed_forward_length", kFf);
        m.add_u32("qwen35.expert_count", 4u);
        m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
        m.write(bad_exp);

        bool threw = false;
        try {
            (void) Engine::open(base_opts(bad_exp, KvFmt::kFp16));
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("routed experts") != std::string::npos;
        }
        require(threw, "qwen35 with expert_count > 0 should be rejected");
        std::printf("PASS: test_validation_and_fallbacks [reject-qwen35-experts]\n");
    }

    // 6d. MoE qwen35moe missing expert_count must still be rejected strictly
    {
        const fs::path bad_moe = dir / "bad-qwen35moe-no-experts.gguf";
        GgufBuilder m;
        m.add_str("general.architecture", "qwen35moe");
        m.add_u32("qwen35moe.block_count", 1u);
        m.add_u32("qwen35moe.embedding_length", kEmbd);
        m.add_u32("qwen35moe.vocab_size", kVocab);
        m.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", kRmsEps);
        m.add_u32("qwen35moe.feed_forward_length", kFf);
        m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
        m.write(bad_moe);

        bool threw = false;
        try {
            (void) Engine::open(base_opts(bad_moe, KvFmt::kFp16));
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("expert_count") != std::string::npos;
        }
        require(threw, "qwen35moe missing expert_count must still be rejected");
        std::printf("PASS: test_validation_and_fallbacks [strict-qwen35moe-experts]\n");
    }

    // 6e. Malformed dense qwen35 feed_forward_length (not multiple of 32, short array, non-uniform array, non-int expert_count)
    {
        const auto expect_bad_shape = [&](const fs::path& p, const std::string& label, const std::string& needle) {
            bool threw = false;
            try {
                (void) Engine::open(base_opts(p, KvFmt::kFp16));
            } catch (const std::exception& e) {
                threw = std::string(e.what()).find(needle) != std::string::npos;
            }
            require(threw, label + " should be rejected with '" + needle + "'");
        };

        const fs::path bad_ff_mod = dir / "bad-qwen35-ff-not-mod32.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen35");
            m.add_u32("qwen35.block_count", 2u);
            m.add_u32("qwen35.embedding_length", kEmbd);
            m.add_u32("qwen35.vocab_size", kVocab);
            m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
            m.add_u32("qwen35.feed_forward_length", 300u);
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
            m.write(bad_ff_mod);
        }
        expect_bad_shape(bad_ff_mod, "qwen35 feed_forward_length=300", "feed_forward_length");

        const fs::path bad_ff_short = dir / "bad-qwen35-ff-short-array.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen35");
            m.add_u32("qwen35.block_count", 2u);
            m.add_u32("qwen35.embedding_length", kEmbd);
            m.add_u32("qwen35.vocab_size", kVocab);
            m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
            m.add_u32_arr("qwen35.feed_forward_length", {kFf});   // len 1 < block_count 2
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
            m.write(bad_ff_short);
        }
        expect_bad_shape(bad_ff_short, "qwen35 short feed_forward_length array", "feed_forward_length");

        const fs::path bad_ff_nonunif = dir / "bad-qwen35-ff-nonuniform.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen35");
            m.add_u32("qwen35.block_count", 2u);
            m.add_u32("qwen35.embedding_length", kEmbd);
            m.add_u32("qwen35.vocab_size", kVocab);
            m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
            m.add_u32_arr("qwen35.feed_forward_length", {kFf, 256u});
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
            m.write(bad_ff_nonunif);
        }
        expect_bad_shape(bad_ff_nonunif, "qwen35 non-uniform feed_forward_length array", "non-uniform");

        const fs::path bad_exp_str = dir / "bad-qwen35-exp-str.gguf";
        {
            GgufBuilder m;
            m.add_str("general.architecture", "qwen35");
            m.add_u32("qwen35.block_count", 2u);
            m.add_u32("qwen35.embedding_length", kEmbd);
            m.add_u32("qwen35.vocab_size", kVocab);
            m.add_f32("qwen35.attention.layer_norm_rms_epsilon", kRmsEps);
            m.add_u32("qwen35.feed_forward_length", kFf);
            m.add_str("qwen35.expert_count", "0");
            m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 1u);
            m.write(bad_exp_str);
        }
        expect_bad_shape(bad_exp_str, "qwen35 string expert_count", "routed experts");
        std::printf("PASS: test_validation_and_fallbacks [malformed-ff-and-exp]\n");
    }
}

void test_pure_bf16_and_f32_coread(const fs::path& dir) {
    const fs::path f32_path = dir / "tiny-qwen35-dense-f32.gguf";
    const TinyF32Model weights = write_tiny_qwen35_dense_f32(f32_path);
    const fs::path bf16_path = dir / "tiny-qwen35-dense-bf16.gguf";
    write_tiny_qwen35_dense_bf16(bf16_path, weights);

    // 7a. Pure BF16 dense qwen35 prefill (40 >= kStageRows=32 -> exercises Metal bf16_max_ -> dense_tiles -> mqx_)
    //     vs 1-by-1 parity.
    {
        std::vector<int32_t> prompt(40);
        for (int i = 0; i < 40; ++i) prompt[(size_t) i] = (i * 9 + 2) % (int) kVocab;

        std::vector<float> ref_pf(kVocab), ref_d1(kVocab);
        int32_t next_tok = 0;
        {
            Options o = base_opts(bf16_path, KvFmt::kFp16);
            o.graphs = false;
            auto eng = Engine::open(o);
            for (size_t i = 0; i < prompt.size(); ++i)
                eng->eval(&prompt[i], 1, i + 1 == prompt.size());
            require(all_finite(eng->logits(), kVocab), "BF16 1-by-1 logits non-finite");
            std::memcpy(ref_pf.data(), eng->logits(), kVocab * sizeof(float));
            next_tok = argmax(ref_pf.data(), kVocab);
            eng->eval(&next_tok, 1, true);
            std::memcpy(ref_d1.data(), eng->logits(), kVocab * sizeof(float));
        }
        {
            Options o = base_opts(bf16_path, KvFmt::kFp16);
            o.graphs = true;
            auto eng = Engine::open(o);
            eng->eval(prompt.data(), (int) prompt.size(), true);
            require(all_finite(eng->logits(), kVocab), "BF16 one-shot prefill logits non-finite");
            const float pf_err = max_abs_diff(eng->logits(), ref_pf.data(), kVocab);
            eng->eval(&next_tok, 1, true);
            const float d1_err = max_abs_diff(eng->logits(), ref_d1.data(), kVocab);
            require(pf_err < 2e-2f && d1_err < 2e-2f,
                    "BF16 one-shot vs 1-by-1 diff too large: pf=" + std::to_string(pf_err) +
                        " d1=" + std::to_string(d1_err));
            std::printf("PASS: test_pure_bf16_and_f32_coread [bf16-parity] (pf_err=%.2e, d1_err=%.2e)\n", pf_err,
                        d1_err);
        }
    }

    // 7b. Multi-pack co_reads() (n_packs > 2) on BOTH pure F32 (mmq_ == nullptr) AND pure BF16 (moe_tiles_ == false).
    //     Disable Metal zero-copy residual staging so host && !uma_res live-exercises rs_/ev_in_/ev_out_ events!
    ScopedEnv no_zero_copy("STRATA_METAL_ZERO_COPY_RES", "0");
    for (const auto& [label, path] : std::vector<std::pair<const char*, fs::path>>{{"f32", f32_path}, {"bf16", bf16_path}}) {
        std::vector<int32_t> p0(36), p1(36), p2(36);
        for (int i = 0; i < 36; ++i) {
            p0[(size_t) i] = (i * 3 + 1) % (int) kVocab;
            p1[(size_t) i] = (i * 5 + 7) % (int) kVocab;
            p2[(size_t) i] = (i * 7 + 13) % (int) kVocab;
        }
        const int32_t tail0 = 11, tail1 = 22, tail2 = 33;

        auto solo_tail = [&](const std::vector<int32_t>& p, int32_t tail) {
            Options o = base_opts(path, KvFmt::kFp16);
            o.prompt_batch = 32;
            auto eng = Engine::open(o);
            eng->eval(p.data(), 32, false);
            eng->eval(p.data() + 32, (int) p.size() - 32, false);
            eng->eval(&tail, 1, true);
            return std::vector<float>(eng->logits(), eng->logits() + kVocab);
        };
        const std::vector<float> ref0 = solo_tail(p0, tail0);
        const std::vector<float> ref1 = solo_tail(p1, tail1);
        const std::vector<float> ref2 = solo_tail(p2, tail2);

        Options bo = base_opts(path, KvFmt::kFp16);
        bo.prompt_batch = 32;
        bo.batch = 2;   // 3 sequences: 0, 1, 2
        auto eng = Engine::open(bo);
        require(eng->co_reads(), std::string(label) + " dense qwen35 should support co_reads()");
        eng->bind(0);
        const Engine::CoRead co[2] = {
            {1, p1.data(), (int) p1.size()},
            {2, p2.data(), (int) p2.size()},
        };
        // 3 sequences x 36 tokens at prompt_batch=32 -> > 2 packs, exercising rs_/ev_in_/ev_out_
        require(eng->read(p0.data(), (int) p0.size(), nullptr, 0, nullptr, co, 2),
                std::string(label) + " co-read returned false");
        eng->end_read();

        const int seqs[3] = {0, 1, 2};
        const int32_t tails[3] = {tail0, tail1, tail2};
        eng->step(seqs, tails, 3);
        const float e0 = max_abs_diff(eng->logits_of(0), ref0.data(), kVocab);
        const float e1 = max_abs_diff(eng->logits_of(1), ref1.data(), kVocab);
        const float e2 = max_abs_diff(eng->logits_of(2), ref2.data(), kVocab);
        require(all_finite(eng->logits_of(0), kVocab) && all_finite(eng->logits_of(1), kVocab) &&
                    all_finite(eng->logits_of(2), kVocab),
                std::string(label) + " co-read step logits non-finite");
        require(e0 < 2e-2f && e1 < 2e-2f && e2 < 2e-2f,
                std::string(label) + " co-read diff vs solo too large: " + std::to_string(std::max({e0, e1, e2})));
        std::printf("PASS: test_pure_bf16_and_f32_coread [%s-coread-3packs] (max_err=%.2e)\n", label,
                    std::max({e0, e1, e2}));
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping qwen35_dense_test\n");
        return 77;
    }
    try {
        TempDir tmp;
        test_f32_reference_parity(tmp.path);
        test_q8_prefill_parity_and_graphs(tmp.path);
        test_batch_concurrency(tmp.path);
        test_snapshot_save_restore(tmp.path);
        test_dense_mtp_draft_and_batch_mtp(tmp.path);
        test_validation_and_fallbacks(tmp.path);
        test_pure_bf16_and_f32_coread(tmp.path);
        std::printf("ALL qwen35_dense_test CHECKS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen35_dense_test error: %s\n", e.what());
        return 1;
    }
}
