// Common synthetic GGUF writer and temporary resources for the poly engine regression tests.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly::test {
namespace fs = std::filesystem;

// Minimal GGUF v3 writer supporting UINT32, FLOAT32, STRING, UINT32-ARRAY metadata and F32/Q8_0 tensors.
class GgufBuilder {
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
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
        std::vector<uint8_t> b;
        put_u32(b, 4u);
        put_u64(b, (uint64_t) v.size());
        for (uint32_t x : v) put_u32(b, x);
        kv_.push_back({k, 9u, std::move(b)});
    }

    void add_f32_tensor(const std::string& name, std::vector<uint64_t> dims, float fill = 0.0f) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        std::vector<uint8_t> raw((size_t) elems * sizeof(float));
        for (uint64_t i = 0; i < elems; ++i) std::memcpy(raw.data() + i * 4, &fill, 4);
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_f32_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(float));
        if (!vals.empty()) std::memcpy(raw.data(), vals.data(), raw.size());
        tensors_.push_back({name, std::move(dims), kTypeF32, std::move(raw)});
    }

    void add_bf16_tensor_data(const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& vals) {
        std::vector<uint8_t> raw(vals.size() * sizeof(uint16_t));
        for (size_t i = 0; i < vals.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &vals[i], 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(raw.data() + i * 2, &b, 2);
        }
        tensors_.push_back({name, std::move(dims), kTypeBF16, std::move(raw)});
    }

    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t seed = 0) {
        if (seed == 0) {
            add_quant_tensor(name, kTypeQ8_0, 32, 34, std::move(dims));
            return;
        }
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / 32);
        std::vector<uint8_t> raw(nblk * 34, 0);
        // Deterministic small non-zero Q8_0 blocks (fp16 scale ~0.002 = 0x1819, int8 codes in [-30, 30])
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.001999 in IEEE FP16
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * 34;
            std::memcpy(blk, &sc_f16, 2);
            for (int j = 0; j < 32; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[2 + j] = (uint8_t) (int8_t) ((int) ((s >> 24) % 61u) - 30);
            }
        }
        tensors_.push_back({name, std::move(dims), kTypeQ8_0, std::move(raw)});
    }

    void add_quant_tensor(const std::string& name, uint32_t ggml_type, uint64_t block_vals, size_t block_bytes,
                          std::vector<uint64_t> dims) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t bytes = (size_t) (elems / block_vals) * block_bytes;
        tensors_.push_back({name, std::move(dims), ggml_type, std::vector<uint8_t>(bytes, 0)});
    }

    void add_quant_tensor_seeded(const std::string& name, uint32_t ggml_type, uint64_t block_vals, size_t block_bytes,
                                 std::vector<uint64_t> dims, uint32_t seed) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / block_vals);
        std::vector<uint8_t> raw(nblk * block_bytes, 0);
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.001999 in IEEE FP16 (first 2 bytes of IQ3_S / IQ4_NL / Q8_0 blocks)
        for (size_t b = 0; b < nblk; ++b) {
            uint8_t* blk = raw.data() + b * block_bytes;
            std::memcpy(blk, &sc_f16, 2);
            for (size_t j = 2; j < block_bytes; ++j) {
                s = s * 1664525u + 1013904223u;
                blk[j] = (uint8_t) (s >> 24);
            }
        }
        tensors_.push_back({name, std::move(dims), ggml_type, std::move(raw)});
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
        if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
        out.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        const std::vector<uint8_t> pad(32, 0);
        for (const auto& t : tensors_) {
            if (!t.data.empty())
                out.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
            const size_t rem = (size_t) (align32((uint64_t) t.data.size()) - t.data.size());
            if (rem) out.write(reinterpret_cast<const char*>(pad.data()), (std::streamsize) rem);
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing synthetic GGUF: " + path.string());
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

inline void write_synthetic_inkling2_nonzero_iq3s(const fs::path& model_path) {
    constexpr uint32_t kLayers = 3, kEmbd = 256, kVocab = 64, kFfExp = 256;
    constexpr uint32_t kExp = 8, kUsed = 4, kHead = 8, kKv = 4, kDim = 128, kRel = 16;
    constexpr uint32_t kTaps = 4, kWin = 16, kRank = 32;
    const uint32_t swa[kLayers] = {1u, 1u, 0u};

    auto make_f32 = [](size_t n, uint32_t seed, float amp, bool bf16_exact = false) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            float val = (((float) ((s >> 8) & 0xffffu) / 32767.5f) - 1.0f) * amp;
            if (bf16_exact) {
                uint32_t bits = 0;
                std::memcpy(&bits, &val, 4);
                bits &= 0xffff0000u;
                std::memcpy(&val, &bits, 4);
            }
            v[i] = val;
        }
        return v;
    };

    GgufBuilder m;
    m.add_str("general.architecture", "inkling2_loop");
    m.add_u32("inkling2_loop.block_count", kLayers);
    m.add_u32("inkling2_loop.embedding_length", kEmbd);
    m.add_u32("inkling2_loop.vocab_size", kVocab);
    m.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("inkling2_loop.expert_count", kExp);
    m.add_u32("inkling2_loop.expert_used_count", kUsed);
    m.add_u32("inkling2_loop.expert_feed_forward_length", kFfExp);
    m.add_u32("inkling2_loop.attention.head_count", kHead);
    m.add_u32("inkling2_loop.attention.head_count_kv", kKv);
    m.add_u32("inkling2_loop.attention.key_length", kDim);
    m.add_u32("inkling2_loop.attention.value_length", kDim);
    m.add_u32("inkling2_loop.attention.relative_length", kRel);
    m.add_f32("inkling2_loop.attention.qk_clip", 1.0f);
    m.add_f32("inkling2_loop.attention.relative_clip", 1.0f);
    m.add_u32("inkling2_loop.attention.log_scale_floor", 1u);
    m.add_f32("inkling2_loop.attention.log_scale_alpha", 0.0f);
    m.add_u32("inkling2_loop.attention.sliding_window", kWin);
    m.add_u32("inkling2_loop.shortconv.l_cache", kTaps);
    m.add_u32("inkling2_loop.attn_res.block_size", 1u);
    m.add_f32("inkling2_loop.activation.situ_beta", 4.0f);
    m.add_f32("inkling2_loop.activation.situ_linear_beta", 25.0f);
    m.add_u32("inkling2_loop.loop.start", 1u);
    m.add_u32("inkling2_loop.loop.end", 2u);
    m.add_u32("inkling2_loop.loop.count", 3u);
    m.add_u32("inkling2_loop.loop.gate_rank", kRank);
    m.add_u32_arr("inkling2_loop.attention.sliding_window_pattern", {swa[0], swa[1], swa[2]});

    m.add_q8_0_tensor("token_embd.weight", {kEmbd, kVocab}, 0x101u);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, 0x202u);
    m.add_f32_tensor("token_embd_norm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor_data("output_res_query.weight", {kEmbd}, make_f32(kEmbd, 0x303u, 0.25f));
    m.add_f32_tensor("output_norm.weight", {kEmbd}, 1.0f);

    const char* ctrl_names[4] = {"q", "k", "v", "ffn"};
    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t hq = kHead * kDim;
        const uint32_t kv = kKv * kDim;
        const uint32_t bseed = 0x1000u + il * 97u;
        m.add_q8_0_tensor(p + "attn_q.weight", {kEmbd, hq}, bseed + 1u);
        m.add_q8_0_tensor(p + "attn_k.weight", {kEmbd, kv}, bseed + 2u);
        m.add_q8_0_tensor(p + "attn_v.weight", {kEmbd, kv}, bseed + 3u);
        m.add_q8_0_tensor(p + "attn_output.weight", {hq, kEmbd}, bseed + 4u);
        m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, hq}, bseed + 5u);
        m.add_q8_0_tensor(p + "attn_rel.weight", {kEmbd, kRel * kHead}, bseed + 6u);
        m.add_q8_0_tensor(p + "attn_sink_proj.weight", {kEmbd, kHead}, bseed + 7u);
        m.add_f32_tensor(p + "attn_q_clip.weight", {kDim, kHead}, 1.0f);
        m.add_f32_tensor(p + "attn_rel_clip.weight", {kRel, kHead}, 1.0f);
        m.add_f32_tensor_data(p + "attn_rel_bias.weight", {kRel, kWin}, make_f32(kRel * kWin, bseed + 8u, 0.1f));
        m.add_f32_tensor_data(p + "attn_k_conv.weight", {kTaps, kv}, make_f32(kTaps * kv, bseed + 9u, 0.3f));
        m.add_f32_tensor_data(p + "attn_v_conv.weight", {kTaps, kv}, make_f32(kTaps * kv, bseed + 10u, 0.3f));
        m.add_f32_tensor_data(p + "attn_post_conv.weight", {kTaps, kEmbd}, make_f32(kTaps * kEmbd, bseed + 11u, 0.35f));
        m.add_f32_tensor_data(p + "ffn_post_conv.weight", {kTaps, kEmbd}, make_f32(kTaps * kEmbd, bseed + 12u, 0.4f));
        if (swa[il]) {
            m.add_f32_tensor(p + "attn_norm.weight", {kEmbd}, 1.0f);
        } else {
            m.add_f32_tensor(p + "attn_q_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_k_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_f32_tensor(p + "attn_v_inp_norm.weight", {kEmbd}, 1.0f);
            m.add_q8_0_tensor(p + "attn_k_conv_proj.weight", {kEmbd, kTaps * kKv}, bseed + 13u);
            m.add_q8_0_tensor(p + "attn_v_conv_proj.weight", {kEmbd, kTaps * kKv}, bseed + 14u);
        }
        if (il > 0) {
            const uint32_t rq_cols = swa[il] ? 1u : 3u;
            m.add_f32_tensor_data(p + "attn_res_query.weight", {kEmbd, rq_cols},
                                  make_f32(kEmbd * rq_cols, bseed + 15u, 0.2f));
        }
        m.add_f32_tensor_data(p + "ffn_res_query.weight", {kEmbd}, make_f32(kEmbd, bseed + 16u, 0.2f));
        m.add_f32_tensor(p + "ffn_norm.weight", {kEmbd}, 1.0f);
        if (il >= 1u && il < 2u) {
            m.add_f32_tensor_data(p + "loop_msg_query.weight", {kEmbd, 4u}, make_f32(kEmbd * 4u, bseed + 17u, 0.2f));
            uint32_t cs = bseed + 20u;
            for (const char* cn : ctrl_names) {
                const std::string pre = p + "loop_" + cn + "_ctrl_";
                m.add_f32_tensor_data(pre + "down.weight", {2 * kEmbd, kRank}, make_f32(2 * kEmbd * kRank, cs++, 0.15f));
                m.add_f32_tensor_data(pre + "gain.weight", {kRank, kEmbd}, make_f32(kRank * kEmbd, cs++, 0.15f));
                m.add_f32_tensor_data(pre + "forget.weight", {kRank, kEmbd}, make_f32(kRank * kEmbd, cs++, 0.15f));
            }
        }
        m.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp},
                              make_f32(kEmbd * kExp, bseed + 40u, 1.5f, /*bf16_exact=*/true));
        // IQ3_S (type 21: 110 B / 256) gate|up + IQ4_NL (type 20: 18 B / 32) down (matches GSQ-RCO-IQ3_S layout)
        m.add_quant_tensor_seeded(p + "ffn_gate_up_exps.weight", 21u, 256u, 110u, {kEmbd, 2 * kFfExp, kExp},
                                  bseed + 50u);
        m.add_quant_tensor_seeded(p + "ffn_down_exps.weight", 20u, 32u, 18u, {kFfExp, kEmbd, kExp}, bseed + 60u);
    }
    m.write(model_path);
}

struct ScopedEnv {
    std::string key;
    bool had = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had = true;
            old_val = cur;
        }
        set(v);
    }
    ~ScopedEnv() {
        if (had) set(old_val.c_str());
        else unset();
    }
    void set(const char* v) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) setenv(key.c_str(), v, 1);
        else unsetenv(key.c_str());
#endif
    }
    void unset() {
#if defined(_WIN32)
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

struct TempDir {
    fs::path path;
    TempDir() {
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            fs::path cand = base / ("poly_reg_test_" + std::to_string((unsigned long long) std::time(nullptr)) + "_" +
                                    std::to_string(attempt));
            std::error_code ec;
            if (fs::create_directories(cand, ec)) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error("could not create temp directory");
    }
    ~TempDir() {
        std::error_code ec;
        if (!path.empty()) fs::remove_all(path, ec);
    }
};

}  // namespace strata::poly::test
