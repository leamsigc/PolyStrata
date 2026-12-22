// src/poly/nanbeige_test.cpp - synthetic end-to-end math, KV, snapshot, batch, window, probe, and
// pure-dense / MoE regression tests for Nanbeige4.3 looped dense Transformer (architecture "nanbeige").
//
// Builds tiny synthetic GGUF v3 files in a temporary directory and deletes them on exit; no model downloads needed.
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "nanbeige.hpp"
#include "regression_fixture.hpp"
#include "runtime.hpp"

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

namespace {

using namespace strata::poly;
using test::ScopedEnv;
using test::TempDir;
namespace fs = std::filesystem;

int g_checks = 0;
int g_failed = 0;

void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", what);
    } else {
        std::printf("PASS: %s\n", what);
    }
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        frac = (frac | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | ((frac + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((frac + 0x1000u) >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign;
        } else {
            float v = std::ldexp((float) frac, -24);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &u, 4);
    return out;
}

// Quantizes float data into Q8_0 blocks (34 bytes per 32 elements) and writes exact dequantized FP64 values
// back into `deq` so the independent CPU FP64 reference matches quantized weights identically.
std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src, std::vector<double>& deq) {
    if (src.size() % 32 != 0) throw std::logic_error("quantize_q8_0: size must be a multiple of 32");
    const size_t nb = src.size() / 32;
    std::vector<uint8_t> raw(nb * 34, 0);
    deq.resize(src.size());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
        const float d = amax / 127.0f;
        const uint16_t d16 = f32_to_f16(d);
        const float df = f16_to_f32(d16);
        const float id = df != 0.f ? 1.0f / df : 0.f;
        uint8_t* dst = raw.data() + b * 34;
        std::memcpy(dst, &d16, 2);
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lround(src[b * 32 + j] * id);
            q = std::clamp(q, -127, 127);
            dst[2 + j] = (uint8_t) (int8_t) q;
            deq[b * 32 + j] = (double) df * (double) q;
        }
    }
    return raw;
}

class LocalGgufWriter {
public:
    static constexpr uint32_t kTypeF32 = 0;
    static constexpr uint32_t kTypeQ8_0 = 8;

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
    void add_bool(const std::string& k, bool v) {
        kv_.push_back({k, 7u, {uint8_t(v ? 1 : 0)}});
    }
    void add_str(const std::string& k, const std::string& v) {
        std::vector<uint8_t> b;
        put_str(b, v);
        kv_.push_back({k, 8u, std::move(b)});
    }
    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, const std::vector<uint8_t>& raw) {
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, raw});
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
        if (!out) throw std::runtime_error("cannot write GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty()) {
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            }
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing GGUF: " + path.string());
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
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;

    static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t p = b.size();
        b.resize(p + 8);
        std::memcpy(b.data() + p, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t p = b.size();
        b.resize(p + 4);
        std::memcpy(b.data() + p, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, (uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
};

struct TinyNanbeigeSpec {
    int n_phys = 2;
    int n_loops = 2;
    bool skip_loop_final_norm = false;
    bool tied_output = false;
    bool fused_qkv = false;
    bool with_rope_freqs = false;
    bool f32_weights = false;
    int n_embd = 64;
    // q_dim = 6 * 64 = 384 != n_embd (64), GQA ratio = 3 (non-power-of-2), head_dim = 64 (BasinKV-compatible).
    int n_head = 6;
    int n_kv = 2;
    int head_dim = 64;
    int n_rot = 64;
    int n_ff = 128;
    int n_vocab = 64;
    float rope_freq_base = 120000000.0f;
    float rms_eps = 1e-5f;
    float block_scale = 1.0f;
    std::string rope_scaling_type;
    float rope_scaling_factor = 0.0f;   // 0 => omit metadata key
    uint32_t raw_num_loops_override = 0; // non-zero => write raw value directly (for rejection tests)
};

struct TinyNanbeigeRef {
    TinyNanbeigeSpec spec;
    std::vector<double> tok_embd;     // [n_vocab, n_embd]
    std::vector<double> out_norm;     // [n_embd]
    std::vector<double> output;       // [n_vocab, n_embd]
    std::vector<double> rope_freqs;   // [n_rot / 2] (empty if none)

    struct Phys {
        std::vector<double> attn_norm, ffn_norm;
        std::vector<double> wq, wk, wv, wo;
        std::vector<double> ffn_gate, ffn_up, ffn_down;
    };
    std::vector<Phys> phys;

    struct EvalResult {
        std::vector<double> logits;
        int pass1_top1 = -1;
        int final_top1 = -1;
    };

    static void rms_norm_ref(const double* x, const double* w, double* y, int n, double eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const double inv = 1.0 / std::sqrt(ss / (double) n + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    static void matvec_ref(const std::vector<double>& w, const double* x, double* y, int n_out, int n_in) {
        for (int o = 0; o < n_out; ++o) {
            const double* row = w.data() + (size_t) o * (size_t) n_in;
            double acc = 0.0;
            for (int i = 0; i < n_in; ++i) acc += row[i] * x[i];
            y[o] = acc;
        }
    }

    static void rope_norm_ref(double* x, int heads, int dim, int n_rot, double theta_scale,
                              const std::vector<double>& freqs, int pos) {
        for (int h = 0; h < heads; ++h) {
            double* vh = x + (size_t) h * (size_t) dim;
            for (int j = 0; j < n_rot / 2; ++j) {
                double theta = (double) pos * std::pow(theta_scale, (double) j);
                if (!freqs.empty()) theta /= freqs[(size_t) j];
                const double c = std::cos(theta), s = std::sin(theta);
                const double x0 = vh[2 * j], x1 = vh[2 * j + 1];
                vh[2 * j] = x0 * c - x1 * s;
                vh[2 * j + 1] = x0 * s + x1 * c;
            }
        }
    }

    static int argmax_ref(const std::vector<double>& v) {
        int best = 0;
        for (int i = 1; i < (int) v.size(); ++i) {
            if (v[(size_t) i] > v[(size_t) best]) best = i;
        }
        return best;
    }

    // Runs a token sequence autoregressively in FP64, returning final logits (and Pass-1 argmax for the last token).
    EvalResult run_sequence(const std::vector<int32_t>& tokens) const {
        const int n_logical = spec.n_phys * spec.n_loops;
        const int q_dim = spec.n_head * spec.head_dim;
        const int kv_dim = spec.n_kv * spec.head_dim;
        const int gqa = spec.n_head / spec.n_kv;
        const double scale = 1.0 / std::sqrt((double) spec.head_dim);
        const double theta_scale = std::pow((double) spec.rope_freq_base, -2.0 / (double) spec.n_rot);

        // Independent KV caches per logical layer [0, n_logical)
        std::vector<std::vector<std::vector<double>>> k_cache((size_t) n_logical);
        std::vector<std::vector<std::vector<double>>> v_cache((size_t) n_logical);

        EvalResult res;
        res.logits.assign((size_t) spec.n_vocab, 0.0);

        std::vector<double> r((size_t) spec.n_embd);
        std::vector<double> xn((size_t) spec.n_embd);
        std::vector<double> q((size_t) q_dim);
        std::vector<double> k((size_t) kv_dim);
        std::vector<double> v((size_t) kv_dim);
        std::vector<double> att((size_t) q_dim);
        std::vector<double> ao((size_t) spec.n_embd);
        std::vector<double> g((size_t) spec.n_ff);
        std::vector<double> u((size_t) spec.n_ff);
        std::vector<double> h((size_t) spec.n_ff);
        std::vector<double> fo((size_t) spec.n_embd);
        std::vector<double> p1_logits((size_t) spec.n_vocab);

        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            const int32_t tok = tokens[pos];
            std::copy_n(tok_embd.data() + (size_t) tok * (size_t) spec.n_embd, spec.n_embd, r.data());

            for (int il = 0; il < n_logical; ++il) {
                const Phys& P = phys[(size_t) (il % spec.n_phys)];

                rms_norm_ref(r.data(), P.attn_norm.data(), xn.data(), spec.n_embd, (double) spec.rms_eps);
                matvec_ref(P.wq, xn.data(), q.data(), q_dim, spec.n_embd);
                matvec_ref(P.wk, xn.data(), k.data(), kv_dim, spec.n_embd);
                matvec_ref(P.wv, xn.data(), v.data(), kv_dim, spec.n_embd);

                rope_norm_ref(q.data(), spec.n_head, spec.head_dim, spec.n_rot, theta_scale, rope_freqs, (int) pos);
                rope_norm_ref(k.data(), spec.n_kv, spec.head_dim, spec.n_rot, theta_scale, rope_freqs, (int) pos);

                k_cache[(size_t) il].push_back(k);
                v_cache[(size_t) il].push_back(v);

                const size_t n_keys = k_cache[(size_t) il].size();
                std::fill(att.begin(), att.end(), 0.0);
                for (int hq = 0; hq < spec.n_head; ++hq) {
                    const int hk = hq / gqa;
                    const double* qh = q.data() + (size_t) hq * (size_t) spec.head_dim;
                    std::vector<double> sc(n_keys, 0.0);
                    double mx = -std::numeric_limits<double>::infinity();
                    for (size_t t = 0; t < n_keys; ++t) {
                        const double* kh = k_cache[(size_t) il][t].data() + (size_t) hk * (size_t) spec.head_dim;
                        double dot = 0.0;
                        for (int d = 0; d < spec.head_dim; ++d) dot += qh[d] * kh[d];
                        sc[t] = dot * scale;
                        mx = std::max(mx, sc[t]);
                    }
                    double sum = 0.0;
                    for (size_t t = 0; t < n_keys; ++t) {
                        sc[t] = std::exp(sc[t] - mx);
                        sum += sc[t];
                    }
                    double* ah = att.data() + (size_t) hq * (size_t) spec.head_dim;
                    for (size_t t = 0; t < n_keys; ++t) {
                        const double w = sc[t] / sum;
                        const double* vh = v_cache[(size_t) il][t].data() + (size_t) hk * (size_t) spec.head_dim;
                        for (int d = 0; d < spec.head_dim; ++d) ah[d] += w * vh[d];
                    }
                }

                matvec_ref(P.wo, att.data(), ao.data(), spec.n_embd, q_dim);
                for (int i = 0; i < spec.n_embd; ++i) r[(size_t) i] += ao[(size_t) i];

                rms_norm_ref(r.data(), P.ffn_norm.data(), xn.data(), spec.n_embd, (double) spec.rms_eps);
                matvec_ref(P.ffn_gate, xn.data(), g.data(), spec.n_ff, spec.n_embd);
                matvec_ref(P.ffn_up, xn.data(), u.data(), spec.n_ff, spec.n_embd);
                for (int i = 0; i < spec.n_ff; ++i) {
                    const double gv = g[(size_t) i];
                    h[(size_t) i] = (gv / (1.0 + std::exp(-gv))) * u[(size_t) i];
                }
                matvec_ref(P.ffn_down, h.data(), fo.data(), spec.n_embd, spec.n_ff);
                for (int i = 0; i < spec.n_embd; ++i) r[(size_t) i] += fo[(size_t) i];

                if (spec.n_loops > 1 && il == spec.n_phys - 1 && pos + 1 == tokens.size()) {
                    rms_norm_ref(r.data(), out_norm.data(), xn.data(), spec.n_embd, (double) spec.rms_eps);
                    matvec_ref(output, xn.data(), p1_logits.data(), spec.n_vocab, spec.n_embd);
                    res.pass1_top1 = argmax_ref(p1_logits);
                }

                if (spec.n_loops > 1 && ((il + 1) % spec.n_phys) == 0 && (il + 1) < n_logical &&
                    !spec.skip_loop_final_norm) {
                    rms_norm_ref(r.data(), out_norm.data(), xn.data(), spec.n_embd, (double) spec.rms_eps);
                    r = xn;
                }
            }
        }

        rms_norm_ref(r.data(), out_norm.data(), xn.data(), spec.n_embd, (double) spec.rms_eps);
        matvec_ref(output, xn.data(), res.logits.data(), spec.n_vocab, spec.n_embd);
        res.final_top1 = argmax_ref(res.logits);
        return res;
    }
};

std::vector<float> make_vec(size_t n, uint32_t seed, float scale) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((int32_t) (s >> 16) - 32768) / 32768.0f;
        out[i] = u * scale;
    }
    return out;
}

std::vector<float> make_norm_vec(int n, uint32_t seed) {
    std::vector<float> out((size_t) n);
    uint32_t s = seed;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) (s >> 24) / 255.0f;
        out[(size_t) i] = 0.75f + 0.5f * u;
    }
    return out;
}

TinyNanbeigeRef write_synthetic_nanbeige(const fs::path& path, const TinyNanbeigeSpec& spec, uint32_t base_seed = 42) {
    TinyNanbeigeRef ref;
    ref.spec = spec;
    LocalGgufWriter g;
    g.add_str("general.architecture", "nanbeige");
    g.add_str("general.name", "synthetic-nanbeige-tiny");
    g.add_u32("nanbeige.block_count", (uint32_t) spec.n_phys);
    g.add_u32("nanbeige.context_length", 1024u);
    g.add_u32("nanbeige.embedding_length", (uint32_t) spec.n_embd);
    g.add_u32("nanbeige.feed_forward_length", (uint32_t) spec.n_ff);
    g.add_u32("nanbeige.attention.head_count", (uint32_t) spec.n_head);
    g.add_u32("nanbeige.attention.head_count_kv", (uint32_t) spec.n_kv);
    g.add_u32("nanbeige.attention.key_length", (uint32_t) spec.head_dim);
    g.add_u32("nanbeige.attention.value_length", (uint32_t) spec.head_dim);
    g.add_u32("nanbeige.rope.dimension_count", (uint32_t) spec.n_rot);
    g.add_f32("nanbeige.rope.freq_base", spec.rope_freq_base);
    g.add_f32("nanbeige.attention.layer_norm_rms_epsilon", spec.rms_eps);
    g.add_u32("nanbeige.vocab_size", (uint32_t) spec.n_vocab);
    g.add_u32("nanbeige.num_loops", spec.raw_num_loops_override ? spec.raw_num_loops_override : (uint32_t) spec.n_loops);
    g.add_bool("nanbeige.skip_loop_final_norm", spec.skip_loop_final_norm);
    if (!spec.rope_scaling_type.empty()) g.add_str("nanbeige.rope.scaling.type", spec.rope_scaling_type);
    if (spec.rope_scaling_factor != 0.0f) g.add_f32("nanbeige.rope.scaling.factor", spec.rope_scaling_factor);

    uint32_t seed = base_seed;
    auto add_mat = [&](const std::string& name, int n_in, int n_out, float sc, std::vector<double>& deq_out) {
        const auto f = make_vec((size_t) n_out * (size_t) n_in, seed += 97, sc);
        if (spec.f32_weights) {
            deq_out.assign(f.begin(), f.end());
            g.add_f32_tensor(name, {(uint64_t) n_in, (uint64_t) n_out}, f);
        } else {
            const auto raw = quantize_q8_0(f, deq_out);
            g.add_q8_0_tensor(name, {(uint64_t) n_in, (uint64_t) n_out}, raw);
        }
    };

    add_mat("token_embd.weight", spec.n_embd, spec.n_vocab, 0.35f, ref.tok_embd);
    const auto on_f = make_norm_vec(spec.n_embd, seed += 31);
    ref.out_norm.assign(on_f.begin(), on_f.end());
    g.add_f32_tensor("output_norm.weight", {(uint64_t) spec.n_embd}, on_f);

    if (spec.tied_output) {
        ref.output = ref.tok_embd;
    } else {
        add_mat("output.weight", spec.n_embd, spec.n_vocab, 0.25f, ref.output);
    }

    if (spec.with_rope_freqs) {
        std::vector<float> rf((size_t) (spec.n_rot / 2));
        for (int j = 0; j < spec.n_rot / 2; ++j) rf[(size_t) j] = 1.0f + 0.05f * (float) (j % 7);
        ref.rope_freqs.assign(rf.begin(), rf.end());
        g.add_f32_tensor("rope_freqs.weight", {(uint64_t) (spec.n_rot / 2)}, rf);
    }

    const int q_dim = spec.n_head * spec.head_dim;
    const int kv_dim = spec.n_kv * spec.head_dim;
    ref.phys.resize((size_t) spec.n_phys);
    for (int i = 0; i < spec.n_phys; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto& P = ref.phys[(size_t) i];

        const auto an_f = make_norm_vec(spec.n_embd, seed += 17);
        P.attn_norm.assign(an_f.begin(), an_f.end());
        g.add_f32_tensor(p + "attn_norm.weight", {(uint64_t) spec.n_embd}, an_f);

        const auto fn_f = make_norm_vec(spec.n_embd, seed += 19);
        P.ffn_norm.assign(fn_f.begin(), fn_f.end());
        g.add_f32_tensor(p + "ffn_norm.weight", {(uint64_t) spec.n_embd}, fn_f);

        if (spec.fused_qkv) {
            const auto fq = make_vec((size_t) q_dim * (size_t) spec.n_embd, seed += 97, 0.22f * spec.block_scale);
            const auto fk = make_vec((size_t) kv_dim * (size_t) spec.n_embd, seed += 97, 0.22f * spec.block_scale);
            const auto fv = make_vec((size_t) kv_dim * (size_t) spec.n_embd, seed += 97, 0.22f * spec.block_scale);
            std::vector<float> fqkv;
            fqkv.reserve(fq.size() + fk.size() + fv.size());
            fqkv.insert(fqkv.end(), fq.begin(), fq.end());
            fqkv.insert(fqkv.end(), fk.begin(), fk.end());
            fqkv.insert(fqkv.end(), fv.begin(), fv.end());
            std::vector<double> deq_qkv;
            if (spec.f32_weights) {
                deq_qkv.assign(fqkv.begin(), fqkv.end());
                g.add_f32_tensor(p + "attn_qkv.weight", {(uint64_t) spec.n_embd, (uint64_t) (q_dim + 2 * kv_dim)}, fqkv);
            } else {
                const auto raw = quantize_q8_0(fqkv, deq_qkv);
                g.add_q8_0_tensor(p + "attn_qkv.weight", {(uint64_t) spec.n_embd, (uint64_t) (q_dim + 2 * kv_dim)}, raw);
            }
            P.wq.assign(deq_qkv.begin(), deq_qkv.begin() + (ptrdiff_t) fq.size());
            P.wk.assign(deq_qkv.begin() + (ptrdiff_t) fq.size(),
                        deq_qkv.begin() + (ptrdiff_t) (fq.size() + fk.size()));
            P.wv.assign(deq_qkv.begin() + (ptrdiff_t) (fq.size() + fk.size()), deq_qkv.end());
        } else {
            add_mat(p + "attn_q.weight", spec.n_embd, q_dim, 0.22f * spec.block_scale, P.wq);
            add_mat(p + "attn_k.weight", spec.n_embd, kv_dim, 0.22f * spec.block_scale, P.wk);
            add_mat(p + "attn_v.weight", spec.n_embd, kv_dim, 0.22f * spec.block_scale, P.wv);
        }
        add_mat(p + "attn_output.weight", q_dim, spec.n_embd, 0.14f * spec.block_scale, P.wo);
        add_mat(p + "ffn_gate.weight", spec.n_embd, spec.n_ff, 0.18f * spec.block_scale, P.ffn_gate);
        add_mat(p + "ffn_up.weight", spec.n_embd, spec.n_ff, 0.18f * spec.block_scale, P.ffn_up);
        add_mat(p + "ffn_down.weight", spec.n_ff, spec.n_embd, 0.14f * spec.block_scale, P.ffn_down);
    }

    g.write(path);
    return ref;
}

double max_abs_diff(const float* a, const double* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
    return m;
}

double max_abs_diff_f(const float* a, const float* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    return m;
}

int argmax_f(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

bool all_finite(const float* v, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) return false;
    }
    return true;
}

Options base_opts(const fs::path& model, KvFmt kv = KvFmt::kFp16, int max_ctx = 512, int prompt_batch = 64) {
    Options o;
    o.model = model.string();
    o.kv_format = kv;
    o.max_context = max_ctx;
    o.prompt_batch = prompt_batch;
    o.window = 4;
    o.draft = false;
    o.graphs = true;
    return o;
}

#if !defined(STRATA_GPU_SYCL)
// Writes a tiny synthetic lfm2moe GGUF (2 layers: 1 conv + 1 attn, 4 experts, 2 used) to verify --no-gpu-experts
// still runs cleanly without MoE staging/stage-fit misallocation after the pure-dense moe_tiles_ split.
void write_synthetic_tiny_lfm2moe(const fs::path& path) {
    constexpr uint32_t kLayers = 2, kEmbd = 64, kVocab = 64, kFf = 64, kFfExp = 64;
    constexpr uint32_t kExp = 4, kUsed = 2, kHead = 2, kKv = 1, kDim = 32;
    test::GgufBuilder g;
    g.add_str("general.architecture", "lfm2moe");
    g.add_str("general.name", "synthetic-lfm2moe-cpu-experts");
    g.add_u32("lfm2moe.block_count", kLayers);
    g.add_u32("lfm2moe.context_length", 256);
    g.add_u32("lfm2moe.embedding_length", kEmbd);
    g.add_u32("lfm2moe.feed_forward_length", kFf);
    g.add_u32("lfm2moe.leading_dense_block_count", 1);
    g.add_u32("lfm2moe.expert_count", kExp);
    g.add_u32("lfm2moe.expert_used_count", kUsed);
    g.add_u32("lfm2moe.expert_feed_forward_length", kFfExp);
    g.add_u32("lfm2moe.expert_gating_func", 2);
    g.add_u32("lfm2moe.attention.head_count", kHead);
    g.add_u32_arr("lfm2moe.attention.head_count_kv", {0u, kKv});
    g.add_f32("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5f);
    g.add_f32("lfm2moe.rope.freq_base", 1000000.0f);
    g.add_u32("lfm2moe.shortconv.l_cache", 3);
    g.add_u32("lfm2moe.vocab_size", kVocab);

    g.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 101);
    g.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    g.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, 102);

    // Layer 0: shortconv + dense FFN
    g.add_f32_tensor("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    g.add_f32_tensor("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    g.add_q8_0_tensor("blk.0.shortconv.in_proj.weight", {kEmbd, 3 * kEmbd}, 201);
    g.add_f32_tensor("blk.0.shortconv.conv.weight", {3, kEmbd}, 0.25f);
    g.add_q8_0_tensor("blk.0.shortconv.out_proj.weight", {kEmbd, kEmbd}, 202);
    g.add_q8_0_tensor("blk.0.ffn_gate.weight", {kEmbd, kFf}, 203);
    g.add_q8_0_tensor("blk.0.ffn_up.weight", {kEmbd, kFf}, 204);
    g.add_q8_0_tensor("blk.0.ffn_down.weight", {kFf, kEmbd}, 205);

    // Layer 1: full attention + MoE
    g.add_f32_tensor("blk.1.attn_norm.weight", {kEmbd}, 1.0f);
    g.add_f32_tensor("blk.1.ffn_norm.weight", {kEmbd}, 1.0f);
    g.add_q8_0_tensor("blk.1.attn_q.weight", {kEmbd, kHead * kDim}, 301);
    g.add_q8_0_tensor("blk.1.attn_k.weight", {kEmbd, kKv * kDim}, 302);
    g.add_q8_0_tensor("blk.1.attn_v.weight", {kEmbd, kKv * kDim}, 303);
    g.add_f32_tensor("blk.1.attn_q_norm.weight", {kDim}, 1.0f);
    g.add_f32_tensor("blk.1.attn_k_norm.weight", {kDim}, 1.0f);
    g.add_q8_0_tensor("blk.1.attn_output.weight", {kHead * kDim, kEmbd}, 304);
    g.add_f32_tensor("blk.1.ffn_gate_inp.weight", {kEmbd, kExp}, 0.05f);
    g.add_f32_tensor("blk.1.exp_probs_b.bias", {kExp}, 0.0f);
    g.add_q8_0_tensor("blk.1.ffn_gate_exps.weight", {kEmbd, kFfExp, kExp}, 305);
    g.add_q8_0_tensor("blk.1.ffn_up_exps.weight", {kEmbd, kFfExp, kExp}, 306);
    g.add_q8_0_tensor("blk.1.ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, 307);

    g.write(path);
}
#endif

}  // namespace

int main() {
    int dev_count = 0;
    const cudaError_t probe_rc = cudaGetDeviceCount(&dev_count);
    if (probe_rc != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "poly_nanbeige_test: no GPU device available (skip 77)\n");
        return 77;
    }

    TempDir tmp;
    const std::vector<int32_t> seq8 = {3, 11, 27, 5, 42, 19, 8, 60};

    // ---- 1. Exact F32-weight math verification vs independent CPU FP64 reference ----
    // Uses F32 matrices so there is zero Q8_1 activation quantization noise; proves exact layer-by-layer
    // math for q_dim != n_embd, GQA=3, Normal RoPE, 2x physical loop, loop_norm, skip_loop_final_norm,
    // tied output.weight, fused attn_qkv + rope_freqs, FP16/Q8_0/Q4_0/kAuto KV, and BasinKV.
    TinyNanbeigeSpec spec_f32;
    spec_f32.f32_weights = true;
    const fs::path p_f32 = tmp.path / "nanbeige_f32.gguf";
    const TinyNanbeigeRef ref_f32 = write_synthetic_nanbeige(p_f32, spec_f32, 42);
    const auto ref8_f32 = ref_f32.run_sequence(seq8);

    {
        auto eng = Engine::open(base_opts(p_f32, KvFmt::kFp16));
        auto* nb = dynamic_cast<Nanbeige*>(eng.get());
        expect(nb && nb->physical_layers() == 2 && nb->logical_layers() == 4,
               "physical layers == 2 and logical layer count == n_phys * num_loops (2 * 2 = 4)");
        expect(eng->n_vocab() == spec_f32.n_vocab, "vocab size matches GGUF");
        expect(eng->row_bytes() == (size_t) 4 * 2 * spec_f32.n_kv * spec_f32.head_dim * sizeof(uint16_t),
               "FP16 row_bytes covers all 4 logical layers");
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
        const int top1 = argmax_f(eng->logits(), spec_f32.n_vocab);
        std::printf("  [F32 weights / FP16 KV vs CPU FP64] max_err=%.3e top1=%d (ref=%d)\n", err, top1, ref8_f32.final_top1);
        expect(all_finite(eng->logits(), spec_f32.n_vocab) && err < 2e-3 && top1 == ref8_f32.final_top1,
               "FP16 KV step-by-step decode matches CPU FP64 reference (q_dim != n_embd, GQA=3, Normal RoPE, 2x loop)");
    }

#if !defined(STRATA_GPU_SYCL)
    {
        auto eng = Engine::open(base_opts(p_f32, KvFmt::kQ8_0));
        const size_t expected_q8 = (size_t) 4 * 2 *
                                   ((size_t) spec_f32.n_kv * spec_f32.head_dim +
                                    (size_t) spec_f32.n_kv * (spec_f32.head_dim / 32) * sizeof(uint16_t));
        expect(eng->row_bytes() == expected_q8, "Q8_0 row_bytes covers all 4 logical layers");
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
        const int top1 = argmax_f(eng->logits(), spec_f32.n_vocab);
        std::printf("  [F32 weights / Q8_0 KV vs CPU FP64] max_err=%.3e top1=%d (ref=%d)\n", err, top1, ref8_f32.final_top1);
        expect(all_finite(eng->logits(), spec_f32.n_vocab) && err < 2e-2 && top1 == ref8_f32.final_top1,
               "Q8_0 KV step-by-step decode matches CPU FP64 reference");
    }

    {
        auto eng = Engine::open(base_opts(p_f32, KvFmt::kQ4_0));
        const size_t expected_q4 = (size_t) 4 * 2 * (size_t) spec_f32.n_kv * (spec_f32.head_dim / 32) * 18u;
        expect(eng->row_bytes() == expected_q4, "Q4_0 row_bytes covers all 4 logical layers");
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
        const int top1 = argmax_f(eng->logits(), spec_f32.n_vocab);
        std::printf("  [F32 weights / Q4_0 KV vs CPU FP64] max_err=%.3e top1=%d (ref=%d)\n", err, top1, ref8_f32.final_top1);
        expect(all_finite(eng->logits(), spec_f32.n_vocab) && err < 3.5e-1 && top1 == ref8_f32.final_top1,
               "Q4_0 KV step-by-step decode tracks CPU FP64 reference and preserves top-1");
    }
#endif

#if defined(STRATA_GPU_METAL)
    {
        auto eng = Engine::open(base_opts(p_f32, KvFmt::kAuto));
        const size_t expected_q8 = (size_t) 4 * 2 *
                                   ((size_t) spec_f32.n_kv * spec_f32.head_dim +
                                    (size_t) spec_f32.n_kv * (spec_f32.head_dim / 32) * sizeof(uint16_t));
        expect(eng->row_bytes() == expected_q8, "Metal KvFmt::kAuto auto-selects Q8_0 KV for nanbeige");
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
        expect(all_finite(eng->logits(), spec_f32.n_vocab) && err < 2e-2 &&
                   argmax_f(eng->logits(), spec_f32.n_vocab) == ref8_f32.final_top1,
               "Metal KvFmt::kAuto (Q8_0) matches CPU FP64 reference");
    }
#endif

    // ---- 2. skip_loop_final_norm = true vs false (F32 exact math) ----
    {
        TinyNanbeigeSpec spec_skip = spec_f32;
        spec_skip.skip_loop_final_norm = true;
        const fs::path p_skip = tmp.path / "nanbeige_skip_ln.gguf";
        const TinyNanbeigeRef ref_skip = write_synthetic_nanbeige(p_skip, spec_skip, 42);
        const auto ref8_skip = ref_skip.run_sequence(seq8);

        auto eng = Engine::open(base_opts(p_skip, KvFmt::kFp16));
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err_skip = max_abs_diff(eng->logits(), ref8_skip.logits.data(), spec_skip.n_vocab);
        const double diff_from_default = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_skip.n_vocab);
        std::printf("  [F32 skip_loop_final_norm=true] err_vs_ref=%.3e diff_vs_normed=%.3e\n", err_skip, diff_from_default);
        expect(err_skip < 2e-3 && diff_from_default > 1e-2 &&
                   argmax_f(eng->logits(), spec_skip.n_vocab) == ref8_skip.final_top1,
               "skip_loop_final_norm=true matches CPU FP64 reference and diverges from loop_norm=true");
    }

    // ---- 3. Tied output.weight (omitted -> reuses token_embd.weight) ----
    {
        TinyNanbeigeSpec spec_tied = spec_f32;
        spec_tied.tied_output = true;
        const fs::path p_tied = tmp.path / "nanbeige_tied.gguf";
        const TinyNanbeigeRef ref_tied = write_synthetic_nanbeige(p_tied, spec_tied, 133);
        const auto ref8_tied = ref_tied.run_sequence(seq8);

        auto eng = Engine::open(base_opts(p_tied, KvFmt::kFp16));
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_tied.logits.data(), spec_tied.n_vocab);
        std::printf("  [F32 tied output.weight] max_err=%.3e\n", err);
        expect(err < 2e-3 && argmax_f(eng->logits(), spec_tied.n_vocab) == ref8_tied.final_top1,
               "tied output.weight matches CPU FP64 reference");
    }

    // ---- 4. Fused attn_qkv.weight + optional rope_freqs.weight (decode n=1 & prefill n>1) ----
    {
        TinyNanbeigeSpec spec_fused = spec_f32;
        spec_fused.fused_qkv = true;
        spec_fused.with_rope_freqs = true;
        const fs::path p_fused = tmp.path / "nanbeige_fused_rf.gguf";
        const TinyNanbeigeRef ref_fused = write_synthetic_nanbeige(p_fused, spec_fused, 211);
        const auto ref8_fused = ref_fused.run_sequence(seq8);

        auto eng = Engine::open(base_opts(p_fused, KvFmt::kFp16));
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err_step = max_abs_diff(eng->logits(), ref8_fused.logits.data(), spec_fused.n_vocab);

        eng->reset();
        eng->eval(seq8.data(), (int) seq8.size(), true);
        const double err_prefill = max_abs_diff(eng->logits(), ref8_fused.logits.data(), spec_fused.n_vocab);
        std::printf("  [F32 fused QKV + rope_freqs] step_err=%.3e prefill_err=%.3e\n", err_step, err_prefill);
        expect(err_step < 2e-3 && err_prefill < 2e-3,
               "fused attn_qkv.weight + rope_freqs.weight match CPU FP64 reference on step and prefill");
    }

    // ---- 5. Quantized Q8_0 model (exercises native_mmvq, lin_pair, planar Q8_0, and dense_tiles mmq_ prefill >=32) ----
    TinyNanbeigeSpec spec_default;
    spec_default.f32_weights = false;
    const fs::path p_default = tmp.path / "nanbeige_q8_0.gguf";
    const TinyNanbeigeRef ref_default = write_synthetic_nanbeige(p_default, spec_default, 42);
    const auto ref8_default = ref_default.run_sequence(seq8);

    // 5a. Whole prefill (40 tokens >= kStageRows=32) vs chunked vs step-by-step on BOTH F32 and Q8_0 weights
    {
        std::vector<int32_t> prompt40(40);
        for (int i = 0; i < 40; ++i) prompt40[(size_t) i] = (i * 13 + 7) % spec_f32.n_vocab;
        const auto ref40_f32 = ref_f32.run_sequence(prompt40);
        const auto ref40_q8w = ref_default.run_sequence(prompt40);

        // Exact F32 weights: whole vs chunk vs step vs CPU FP64
        {
            auto eng = Engine::open(base_opts(p_f32, KvFmt::kFp16, 512, 64));
            eng->eval(prompt40.data(), 40, true);
            std::vector<float> l_whole(eng->logits(), eng->logits() + spec_f32.n_vocab);

            eng->reset();
            eng->eval(prompt40.data(), 16, false);
            eng->eval(prompt40.data() + 16, 24, true);
            std::vector<float> l_chunk(eng->logits(), eng->logits() + spec_f32.n_vocab);

            eng->reset();
            for (int i = 0; i < 40; ++i) eng->eval(&prompt40[(size_t) i], 1, i == 39);
            std::vector<float> l_step(eng->logits(), eng->logits() + spec_f32.n_vocab);

            const double d_wc = max_abs_diff_f(l_whole.data(), l_chunk.data(), spec_f32.n_vocab);
            const double d_ws = max_abs_diff_f(l_whole.data(), l_step.data(), spec_f32.n_vocab);
            const double d_ref = max_abs_diff(l_whole.data(), ref40_f32.logits.data(), spec_f32.n_vocab);
            std::printf("  [F32 prefill40 FP16] whole-vs-chunk=%.3e whole-vs-step=%.3e whole-vs-ref=%.3e\n",
                        d_wc, d_ws, d_ref);
            expect(d_wc < 2e-3 && d_ws < 2e-3 && d_ref < 2e-3 &&
                       argmax_f(l_whole.data(), spec_f32.n_vocab) == ref40_f32.final_top1,
                   "F32-weight 40-tok whole prefill vs chunked vs step parity");
        }

        // Quantized Q8_0 weights (exercises dense_tiles / mmq_ GEMM for n=40 vs Q8_1 MMVQ for n<32)
        std::vector<KvFmt> pf_fmts = {KvFmt::kFp16};
#if !defined(STRATA_GPU_SYCL)
        pf_fmts.push_back(KvFmt::kQ8_0);
#endif
        for (KvFmt fmt : pf_fmts) {
            auto eng = Engine::open(base_opts(p_default, fmt, 512, 64));
            eng->eval(prompt40.data(), 40, true);
            std::vector<float> l_whole(eng->logits(), eng->logits() + spec_default.n_vocab);

            eng->reset();
            eng->eval(prompt40.data(), 16, false);
            eng->eval(prompt40.data() + 16, 24, true);
            std::vector<float> l_chunk(eng->logits(), eng->logits() + spec_default.n_vocab);

            eng->reset();
            for (int i = 0; i < 40; ++i) eng->eval(&prompt40[(size_t) i], 1, i == 39);
            std::vector<float> l_step(eng->logits(), eng->logits() + spec_default.n_vocab);

            const double d_cs = max_abs_diff_f(l_chunk.data(), l_step.data(), spec_default.n_vocab);
            const double d_ws = max_abs_diff_f(l_whole.data(), l_step.data(), spec_default.n_vocab);
            const double d_ref = max_abs_diff(l_whole.data(), ref40_q8w.logits.data(), spec_default.n_vocab);
            std::printf("  [Q8_0-wt prefill40 %s] chunk-vs-step=%.3e whole-vs-step=%.3e whole-vs-ref=%.3e top1=%d/%d/%d (ref=%d)\n",
                        fmt == KvFmt::kFp16 ? "FP16" : "Q8_0", d_cs, d_ws, d_ref,
                        argmax_f(l_whole.data(), spec_default.n_vocab), argmax_f(l_chunk.data(), spec_default.n_vocab),
                        argmax_f(l_step.data(), spec_default.n_vocab), ref40_q8w.final_top1);
            const double cs_lim = fmt == KvFmt::kQ8_0 ? 5e-2 : 1e-3;
            expect(d_cs < cs_lim && d_ws < 1.2e-1 && d_ref < 6e-2 &&
                       argmax_f(l_whole.data(), spec_default.n_vocab) == ref40_q8w.final_top1 &&
                       argmax_f(l_chunk.data(), spec_default.n_vocab) == ref40_q8w.final_top1 &&
                       argmax_f(l_step.data(), spec_default.n_vocab) == ref40_q8w.final_top1,
                   fmt == KvFmt::kFp16
                       ? "Q8_0-weight FP16 40-tok prefill (dense_tiles mmq_) vs chunked vs step parity"
                       : "Q8_0-weight Q8_0 40-tok prefill (dense_tiles mmq_) vs chunked vs step parity");
        }
    }

    // ---- 6. Prefix snapshot save -> pollute & reset -> restore -> decode: exact 0.00e+00 parity ----
    {
        std::vector<KvFmt> snap_fmts = {KvFmt::kFp16};
#if !defined(STRATA_GPU_SYCL)
        snap_fmts.push_back(KvFmt::kQ8_0);
        snap_fmts.push_back(KvFmt::kQ4_0);
#endif
        for (KvFmt fmt : snap_fmts) {
        const char* tag = fmt == KvFmt::kFp16 ? "FP16" : fmt == KvFmt::kQ8_0 ? "Q8_0" : "Q4_0";
        auto eng = Engine::open(base_opts(p_default, fmt));
        const std::vector<int32_t> pref = {3, 11, 27, 5, 42, 19};
        const std::vector<int32_t> suff = {8, 60, 14};
        const std::vector<int32_t> junk = {63, 62, 61, 60, 59, 58, 57, 56, 55, 54};

        // Cold run + save prefix at pos 6
        eng->eval(pref.data(), (int) pref.size(), false);
        std::vector<uint8_t> snap_rows((size_t) pref.size() * eng->row_bytes());
        std::vector<uint8_t> snap_state(eng->state_bytes());
        eng->save_rows(0, (int64_t) pref.size(), snap_rows.data());
        eng->save_state(snap_state.data());
        for (size_t i = 0; i < suff.size(); ++i) eng->eval(&suff[i], 1, i + 1 == suff.size());
        std::vector<float> cold(eng->logits(), eng->logits() + spec_default.n_vocab);

        // Pollute all 4 logical layers' KV caches, reset, restore prefix, decode suffix
        eng->reset();
        eng->eval(junk.data(), (int) junk.size(), false);
        eng->reset();
        eng->load_rows(snap_rows.data(), 0, (int64_t) pref.size(), 0, (int64_t) pref.size());
        eng->load_state(snap_state.data(), (int64_t) pref.size());
        for (size_t i = 0; i < suff.size(); ++i) eng->eval(&suff[i], 1, i + 1 == suff.size());
        const double err = max_abs_diff_f(eng->logits(), cold.data(), spec_default.n_vocab);
        std::printf("  [snapshot restore %s] max_err=%.2e\n", tag, err);
        expect(err == 0.0, fmt == KvFmt::kFp16 ? "FP16 prefix snapshot restore max_err == 0.00e+00"
                           : fmt == KvFmt::kQ8_0 ? "Q8_0 prefix snapshot restore max_err == 0.00e+00"
                                                 : "Q4_0 prefix snapshot restore max_err == 0.00e+00");
        }
    }

    // ---- 7. BasinKV (fp16 hot, q8_0 hot, short & past-resident, snapshot & paged CoW prefix, burst gate) ----
#if !defined(STRATA_GPU_SYCL)
    if (basinkv_gpu_available()) {
        // 7a. BasinKV FP16 hot: short context vs CPU FP64 (F32 weights) + past-resident (292 tokens) + snapshot restore
        {
            Options o = base_opts(p_f32, KvFmt::kAuto, 512, 64);
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_hot_quant = "fp16";
            auto eng = Engine::open(o);
            expect(!eng->can_burst_window(), "BasinKV disables can_burst_window() to prevent KV rollback corruption");
            expect(!eng->row_format_tag().empty(), "BasinKV row_format_tag is non-empty");
            for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
            const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
            std::printf("  [F32 BasinKV fp16 short vs CPU FP64] max_err=%.3e\n", err);
            expect(err < 2e-3 && argmax_f(eng->logits(), spec_f32.n_vocab) == ref8_f32.final_top1,
                   "BasinKV (fp16 hot) short context matches CPU FP64 reference");

            // Snapshot save -> pollute -> restore on BasinKV (export uses int8 host tier)
            eng->reset();
            const std::vector<int32_t> pref = {3, 11, 27, 5, 42, 19};
            const std::vector<int32_t> suff = {8, 60};
            eng->eval(pref.data(), (int) pref.size(), false);
            std::vector<uint8_t> snap_rows((size_t) pref.size() * eng->row_bytes());
            std::vector<uint8_t> snap_state(eng->state_bytes());
            eng->save_rows(0, (int64_t) pref.size(), snap_rows.data());
            eng->save_state(snap_state.data());
            for (size_t i = 0; i < suff.size(); ++i) eng->eval(&suff[i], 1, i + 1 == suff.size());
            std::vector<float> cold(eng->logits(), eng->logits() + spec_f32.n_vocab);

            eng->reset();
            const std::vector<int32_t> junk = {61, 60, 59, 58, 57, 56, 55, 54};
            eng->eval(junk.data(), (int) junk.size(), false);
            eng->reset();
            eng->load_rows(snap_rows.data(), 0, (int64_t) pref.size(), 0, (int64_t) pref.size());
            eng->load_state(snap_state.data(), (int64_t) pref.size());
            for (size_t i = 0; i < suff.size(); ++i) eng->eval(&suff[i], 1, i + 1 == suff.size());
            const double snap_err = max_abs_diff_f(eng->logits(), cold.data(), spec_f32.n_vocab);
            std::printf("  [BasinKV packed int8 snapshot restore] max_err=%.3e top1=%d (cold=%d)\n", snap_err,
                        argmax_f(eng->logits(), spec_f32.n_vocab), argmax_f(cold.data(), spec_f32.n_vocab));
            expect(snap_err < 6e-2 &&
                       argmax_f(eng->logits(), spec_f32.n_vocab) == argmax_f(cold.data(), spec_f32.n_vocab),
                   "BasinKV snapshot restore matches cold decode (within int8 packed host tier tolerance)");

            // Past-resident (> 256 tokens): prefill 288 tokens then decode 4 tokens
            eng->reset();
            std::vector<int32_t> p288(288);
            for (int i = 0; i < 288; ++i) p288[(size_t) i] = (i * 7 + 3) % spec_f32.n_vocab;
            for (int off = 0; off < 288; off += 64) {
                const int m = std::min(64, 288 - off);
                eng->eval(p288.data() + off, m, false);
            }
            for (int t = 0; t < 4; ++t) {
                int32_t tok = (t * 11 + 5) % spec_f32.n_vocab;
                eng->eval(&tok, 1, true);
            }
            expect(all_finite(eng->logits(), spec_f32.n_vocab),
                   "BasinKV past-resident (292 > 256) prefill + decode produces finite logits");
        }

        // 7b. BasinKV q8_0 hot quant
        {
            Options o = base_opts(p_f32, KvFmt::kAuto, 512, 64);
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_hot_quant = "q8_0";
            auto eng = Engine::open(o);
            for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
            const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
            std::printf("  [F32 BasinKV q8_0 hot vs CPU FP64] max_err=%.3e\n", err);
            expect(all_finite(eng->logits(), spec_f32.n_vocab) && err < 2e-2 &&
                       argmax_f(eng->logits(), spec_f32.n_vocab) == ref8_f32.final_top1,
                   "BasinKV (q8_0 hot) short context matches CPU FP64 reference");
        }

#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
        // 7c. BasinKV paged CoW prefix capture/mount
        {
            Options o = base_opts(p_default, KvFmt::kAuto, 512, 64);
            o.basinkv = true;
            o.basinkv_resident = 256;
            o.basinkv_pool_mib = 32;
            auto eng = Engine::open(o);
            expect(eng->supports_cow_prefix(), "BasinKV paged pool supports CoW prefix");
            std::vector<int32_t> pref(32);
            for (int i = 0; i < 32; ++i) pref[(size_t) i] = (i * 5 + 1) % spec_default.n_vocab;
            eng->eval(pref.data(), 32, false);
            const uint64_t cow_id = eng->capture_cow_prefix(32);
            expect(cow_id != 0 && eng->has_cow_prefix(cow_id), "BasinKV CoW prefix captured");
            int32_t next_tok = 9;
            eng->eval(&next_tok, 1, true);
            std::vector<float> cold(eng->logits(), eng->logits() + spec_default.n_vocab);

            eng->reset();
            const std::vector<int32_t> junk(40, 17);
            eng->eval(junk.data(), 40, false);
            eng->reset();
            const bool mounted = eng->mount_cow_prefix(cow_id, 32);
            std::vector<uint8_t> st(eng->state_bytes(), 0);
            eng->load_state(st.data(), 32);
            eng->eval(&next_tok, 1, true);
            const double err = max_abs_diff_f(eng->logits(), cold.data(), spec_default.n_vocab);
            eng->release_cow_prefix(cow_id);
            std::printf("  [BasinKV CoW prefix mount] mounted=%d max_err=%.3e\n", mounted ? 1 : 0, err);
            expect(mounted && err < 2e-2, "BasinKV CoW prefix mount matches cold decode");
        }
#endif
    }
#endif

    // ---- 8. --batch 2 concurrent step() parity against single-sequence eval() ----
    {
        const std::vector<int32_t> pA = {3, 11, 27, 5, 42};
        const std::vector<int32_t> pB = {19, 8, 60, 1, 14, 29, 44};
        const std::vector<int32_t> dA = {7, 22, 35};
        const std::vector<int32_t> dB = {51, 12, 4};

        struct BatchCase {
            const char* name;
            KvFmt fmt;
            bool basinkv;
        };
        std::vector<BatchCase> cases = {
            {"FP16", KvFmt::kFp16, false},
        };
#if !defined(STRATA_GPU_SYCL)
        cases.push_back({"Q8_0", KvFmt::kQ8_0, false});
        cases.push_back({"Q4_0", KvFmt::kQ4_0, false});
        if (basinkv_gpu_available()) cases.push_back({"BasinKV", KvFmt::kAuto, true});
#endif

        for (const auto& bc : cases) {
            Options o_solo = base_opts(p_default, bc.fmt);
            o_solo.basinkv = bc.basinkv;
            if (bc.basinkv) o_solo.basinkv_resident = 256;

            auto solo = Engine::open(o_solo);
            solo->eval(pA.data(), (int) pA.size(), false);
            std::vector<std::vector<float>> refA(dA.size()), refB(dB.size());
            for (size_t i = 0; i < dA.size(); ++i) {
                solo->eval(&dA[i], 1, true);
                refA[i].assign(solo->logits(), solo->logits() + spec_default.n_vocab);
            }
            solo->reset();
            solo->eval(pB.data(), (int) pB.size(), false);
            for (size_t i = 0; i < dB.size(); ++i) {
                solo->eval(&dB[i], 1, true);
                refB[i].assign(solo->logits(), solo->logits() + spec_default.n_vocab);
            }

            Options o_batch = o_solo;
            o_batch.batch = 2;
            auto bat = Engine::open(o_batch);
            bat->bind(0);
            bat->eval(pA.data(), (int) pA.size(), false);
            bat->bind(1);
            bat->eval(pB.data(), (int) pB.size(), false);

            double max_err = 0.0;
            bool top1_ok = true;
            const int seqs[2] = {0, 1};
            for (size_t i = 0; i < dA.size(); ++i) {
                const int32_t toks[2] = {dA[i], dB[i]};
                bat->step(seqs, toks, 2);
                max_err = std::max(max_err, max_abs_diff_f(bat->logits_of(0), refA[i].data(), spec_default.n_vocab));
                max_err = std::max(max_err, max_abs_diff_f(bat->logits_of(1), refB[i].data(), spec_default.n_vocab));
                top1_ok = top1_ok &&
                          argmax_f(bat->logits_of(0), spec_default.n_vocab) ==
                              argmax_f(refA[i].data(), spec_default.n_vocab) &&
                          argmax_f(bat->logits_of(1), spec_default.n_vocab) ==
                              argmax_f(refB[i].data(), spec_default.n_vocab);
            }
            const double lim = bc.fmt == KvFmt::kQ4_0 ? 2e-2 : 1e-3;
            std::printf("  [--batch 2 %s vs solo] max_err=%.3e top1_ok=%d\n", bc.name, max_err, top1_ok ? 1 : 0);
            expect(max_err < lim && top1_ok,
                   (std::string("--batch 2 concurrent step parity (") + bc.name + ")").c_str());
        }
    }

    // ---- 9. Speculative window() + keep() parity ----
    {
        auto eng = Engine::open(base_opts(p_default, KvFmt::kFp16));
        const std::vector<int32_t> pref = {3, 11, 27, 5};
        const std::vector<int32_t> win = {42, 19, 8, 60};
        const int32_t after = 14;

        // Reference step-by-step
        eng->eval(pref.data(), (int) pref.size(), false);
        std::vector<std::vector<float>> ref_win(win.size());
        for (size_t i = 0; i < win.size(); ++i) {
            eng->eval(&win[i], 1, true);
            ref_win[i].assign(eng->logits(), eng->logits() + spec_default.n_vocab);
        }

        // Reference after keeping 2 tokens of win then feeding `after`
        eng->reset();
        eng->eval(pref.data(), (int) pref.size(), false);
        eng->eval(&win[0], 1, false);
        eng->eval(&win[1], 1, false);
        eng->eval(&after, 1, true);
        std::vector<float> ref_after(eng->logits(), eng->logits() + spec_default.n_vocab);

        // Speculative window(4) + keep(2) + eval(after)
        eng->reset();
        eng->eval(pref.data(), (int) pref.size(), false);
        eng->window(win.data(), (int) win.size());
        double win_err = 0.0;
        for (size_t i = 0; i < win.size(); ++i) {
            win_err = std::max(win_err, max_abs_diff_f(eng->logits_of((int) i), ref_win[i].data(), spec_default.n_vocab));
        }
        eng->keep(2);
        eng->eval(&after, 1, true);
        const double keep_err = max_abs_diff_f(eng->logits(), ref_after.data(), spec_default.n_vocab);
        std::printf("  [window(4)+keep(2)] win_err=%.3e keep_err=%.3e\n", win_err, keep_err);
        expect(win_err < 1e-3 && keep_err < 1e-3, "speculative window() + keep() matches step-by-step decode");

#if !defined(STRATA_GPU_SYCL)
        // 9b. burst_window() + burst_keep() parity on plain FP16 and Q8_0
        for (KvFmt fmt : {KvFmt::kFp16, KvFmt::kQ8_0}) {
            auto beng = Engine::open(base_opts(p_default, fmt));
            expect(beng->can_burst_window(),
                   fmt == KvFmt::kFp16 ? "FP16 supports can_burst_window()" : "Q8_0 supports can_burst_window()");
            beng->eval(pref.data(), (int) pref.size(), false);
            std::vector<std::vector<float>> b_ref_win(win.size());
            for (size_t i = 0; i < win.size(); ++i) {
                beng->eval(&win[i], 1, true);
                b_ref_win[i].assign(beng->logits(), beng->logits() + spec_default.n_vocab);
            }
            beng->reset();
            beng->eval(pref.data(), (int) pref.size(), false);
            beng->eval(&win[0], 1, false);
            beng->eval(&win[1], 1, false);
            beng->eval(&after, 1, true);
            std::vector<float> b_ref_after(beng->logits(), beng->logits() + spec_default.n_vocab);

            beng->reset();
            beng->eval(pref.data(), (int) pref.size(), false);
            double burst_slice_err = 0.0;
            beng->burst_window(win.data(), (int) win.size(), false, [&](int off, int count) {
                for (int j = 0; j < count; ++j) {
                    burst_slice_err = std::max(
                        burst_slice_err,
                        max_abs_diff_f(beng->logits_of(j), b_ref_win[(size_t) (off + j)].data(), spec_default.n_vocab));
                }
                return true;
            });
            beng->burst_keep(2);
            beng->eval(&after, 1, true);
            const double burst_keep_err = max_abs_diff_f(beng->logits(), b_ref_after.data(), spec_default.n_vocab);
            std::printf("  [burst_window(4)+burst_keep(2) %s] slice_err=%.3e keep_err=%.3e\n",
                        fmt == KvFmt::kFp16 ? "FP16" : "Q8_0", burst_slice_err, burst_keep_err);
            expect(burst_slice_err < 1e-3 && burst_keep_err < 1e-3,
                   fmt == KvFmt::kFp16 ? "FP16 burst_window() + burst_keep() matches step-by-step decode"
                                       : "Q8_0 burst_window() + burst_keep() matches step-by-step decode");
        }
#endif
    }

    // ---- 10. Opt-in Pass-1 early-exit probe: bit-identical logits, eval_wants_logits_ guard, & match > 0 ----
    {
        std::vector<float> logits_off;
        {
            ScopedEnv off("STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE", "0");
            auto eng = Engine::open(base_opts(p_default, KvFmt::kFp16));
            auto* nb = dynamic_cast<Nanbeige*>(eng.get());
            expect(nb != nullptr, "Engine::open dispatches nanbeige to Nanbeige");
            eng->eval(seq8.data(), 3, false);
            eng->eval(&seq8[3], 1, false);
            for (int k = 4; k < 8; ++k) eng->eval(&seq8[(size_t) k], 1, true);
            logits_off.assign(eng->logits(), eng->logits() + spec_default.n_vocab);
            const auto [m, tot] = nb->early_exit_probe_counts();
            expect(m == 0 && tot == 0, "early-exit probe default OFF records 0/0");
        }

        // Compute expected Pass-1 vs Final match count on CPU FP64 for the decode tokens
        int expected_match = 0;
        const int n_dec = 4;
        for (int k = 0; k < n_dec; ++k) {
            std::vector<int32_t> sub(seq8.begin(), seq8.begin() + 4 + k + 1);
            const auto r = ref_default.run_sequence(sub);
            if (r.pass1_top1 == r.final_top1) ++expected_match;
        }

        {
            ScopedEnv on("STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE", "1");
            auto eng = Engine::open(base_opts(p_default, KvFmt::kFp16));
            auto* nb = dynamic_cast<Nanbeige*>(eng.get());
            // Prefill 3 + 1 tokens (want_logits=false -> not counted), then decode 4 tokens (want_logits=true)
            eng->eval(seq8.data(), 3, false);
            eng->eval(&seq8[3], 1, false);
            for (int k = 4; k < 8; ++k) eng->eval(&seq8[(size_t) k], 1, true);
            const double diff = max_abs_diff_f(eng->logits(), logits_off.data(), spec_default.n_vocab);
            const auto [m, tot] = nb->early_exit_probe_counts();
            std::printf("  [early-exit probe ON] diff_vs_off=%.2e match=%lld/%lld (cpu_ref=%d/%d)\n",
                        diff, (long long) m, (long long) tot, expected_match, n_dec);
            expect(diff == 0.0 && tot == n_dec && m == expected_match,
                   "STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE=1 is bit-identical (0.00e+00) to OFF and matches CPU FP64 Pass-1 top-1 rate");

            // (a) Single-token eval(..., want_logits=false) must NOT touch logits() or increment probe_total_
            std::vector<float> saved_logits(eng->logits(), eng->logits() + spec_default.n_vocab);
            const int32_t extra_tok = 9;
            eng->eval(&extra_tok, 1, false);
            const double clobber_diff = max_abs_diff_f(eng->logits(), saved_logits.data(), spec_default.n_vocab);
            const auto [m2, tot2] = nb->early_exit_probe_counts();
            std::printf("  [probe want_logits=false] logits_diff=%.2e count=%lld/%lld\n",
                        clobber_diff, (long long) m2, (long long) tot2);
            expect(clobber_diff == 0.0 && m2 == m && tot2 == tot,
                   "probe skips eval(&tok, 1, false): preserves logits() bit-identically and leaves probe_total_ unchanged");
        }

        // (b) Crafted model with strong residual preservation where Pass 1 matches final argmax (probe_match_ > 0)
        {
            TinyNanbeigeSpec spec_match = spec_f32;
            spec_match.tied_output = true;
            spec_match.block_scale = 0.02f;
            const fs::path p_match = tmp.path / "nanbeige_probe_match.gguf";
            const TinyNanbeigeRef ref_match = write_synthetic_nanbeige(p_match, spec_match, 777);
            int ref_hits = 0;
            for (int k = 0; k < n_dec; ++k) {
                std::vector<int32_t> sub(seq8.begin(), seq8.begin() + 4 + k + 1);
                const auto r = ref_match.run_sequence(sub);
                if (r.pass1_top1 == r.final_top1) ++ref_hits;
            }
            ScopedEnv on("STRATA_POLY_NANBEIGE_EARLY_EXIT_PROBE", "1");
            auto eng = Engine::open(base_opts(p_match, KvFmt::kFp16));
            auto* nb = dynamic_cast<Nanbeige*>(eng.get());
            eng->eval(seq8.data(), 4, false);
            for (int k = 4; k < 8; ++k) eng->eval(&seq8[(size_t) k], 1, true);
            const auto [m, tot] = nb->early_exit_probe_counts();
            std::printf("  [probe positive match] match=%lld/%lld (cpu_ref=%d/%d)\n",
                        (long long) m, (long long) tot, ref_hits, n_dec);
            expect(ref_hits > 0 && tot == n_dec && m == ref_hits && m > 0,
                   "early-exit probe increments probe_match_ > 0 when Pass 1 agrees with final argmax");
        }
    }

    // ---- 11. --layer-split auto balanced cut across looped layers ([0,2) + [2,4)) + loop_norm fallback ----
#if !defined(STRATA_GPU_SYCL)
    {
        ScopedEnv cards("STRATA_POLY_CARDS", "2");
        Options o = base_opts(p_f32, KvFmt::kFp16);
        o.layer_split = "auto";
        auto eng = Engine::open(o);
        auto* c0 = dynamic_cast<Nanbeige*>(eng.get());
        const Nanbeige* c1 = c0 ? c0->next_stage() : nullptr;
        const auto r0 = c0 ? c0->card_layer_range() : std::pair<int, int>{-1, -1};
        const auto r1 = c1 ? c1->card_layer_range() : std::pair<int, int>{-1, -1};
        std::printf("  [--layer-split auto 2 cards] card0=[%d,%d) card1=[%d,%d)\n",
                    r0.first, r0.second, r1.first, r1.second);
        expect(c0 && c1 && r0.first == 0 && r0.second == 2 && r1.first == 2 && r1.second == 4,
               "--layer-split auto balances n_phys=2 x num_loops=2 as [0,2) and [2,4)");
        expect(!eng->can_burst_window(), "--layer-split disables can_burst_window()");
        for (size_t i = 0; i < seq8.size(); ++i) eng->eval(&seq8[i], 1, i + 1 == seq8.size());
        const double err = max_abs_diff(eng->logits(), ref8_f32.logits.data(), spec_f32.n_vocab);
        std::printf("  [--layer-split auto vs CPU FP64] max_err=%.3e top1=%d (ref=%d)\n",
                    err, argmax_f(eng->logits(), spec_f32.n_vocab), ref8_f32.final_top1);
        expect(err < 2e-3 && argmax_f(eng->logits(), spec_f32.n_vocab) == ref8_f32.final_top1,
               "--layer-split auto runs loop_norm fallback on card 0 and matches CPU FP64 reference");
    }
#endif

    // ---- 12. load_geometry() & Engine::open() boundary rejection checks ----
    {
        auto expect_reject = [&](const fs::path& p, const TinyNanbeigeSpec& bad, const char* label,
                                 bool with_split = false) {
            write_synthetic_nanbeige(p, bad, 99);
            bool threw = false;
            try {
                ScopedEnv cards("STRATA_POLY_CARDS", with_split ? "2" : "1");
                Options o = base_opts(p, KvFmt::kFp16);
                if (with_split) o.layer_split = "auto";
                auto eng = Engine::open(o);
                (void) eng;
            } catch (const std::exception&) {
                threw = true;
            }
            expect(threw, label);
        };

        TinyNanbeigeSpec s_yarn = spec_f32;
        s_yarn.rope_scaling_type = "yarn";
        expect_reject(tmp.path / "bad_rope_type.gguf", s_yarn, "rejects unsupported rope.scaling.type=yarn");

        TinyNanbeigeSpec s_fac = spec_f32;
        s_fac.rope_scaling_factor = 2.0f;
        expect_reject(tmp.path / "bad_rope_factor.gguf", s_fac, "rejects unsupported rope.scaling.factor=2.0");

        TinyNanbeigeSpec s_ovf = spec_f32;
        s_ovf.raw_num_loops_override = 0x80000001u;
        expect_reject(tmp.path / "bad_loops_ovf.gguf", s_ovf, "rejects overflowing num_loops (single card)");
#if !defined(STRATA_GPU_SYCL)
        expect_reject(tmp.path / "bad_loops_ovf_split.gguf", s_ovf, "rejects overflowing num_loops (--layer-split)",
                      true);
#endif

        TinyNanbeigeSpec s_hd = spec_f32;
        s_hd.head_dim = 62;
        s_hd.n_rot = 62;
        expect_reject(tmp.path / "bad_head_dim.gguf", s_hd, "rejects head_dim not divisible by 4");
    }

    // ---- 13. Regression guard: existing MoE --no-gpu-experts must not misallocate stage-fit/staging ----
#if !defined(STRATA_GPU_SYCL)
    {
        const fs::path p_moe = tmp.path / "tiny_lfm2moe_cpu.gguf";
        write_synthetic_tiny_lfm2moe(p_moe);
        Options o;
        o.model = p_moe.string();
        o.gpu_experts = false;   // --no-gpu-experts
        o.max_context = 128;
        o.prompt_batch = 64;
        o.window = 4;
        o.draft = false;
        o.stage_fit = true;
        auto eng = Engine::open(o);
        std::vector<int32_t> p40(40, 1);
        eng->eval(p40.data(), 40, true);
        int32_t next = 2;
        eng->eval(&next, 1, true);
        expect(all_finite(eng->logits(), 64),
               "MoE --no-gpu-experts with --stage-fit runs prefill (>=32) + decode cleanly without staging misallocation");
    }
#endif

    std::printf("\npoly_nanbeige_test: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
