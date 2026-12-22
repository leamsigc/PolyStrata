// src/poly/split_elastic_test.cpp - Deliverable 2 unit tests for Wave 2 Track W2-C:
//   1. Per-card startup KV ceiling calculation & reporting (10959cc1)
//   2. Coordinated cover_all() elastic KV growth + independent per-stage eviction + GPU doorbell retention
//      + atomic KvFull rollback + trim_kv() expert cache regrow (570daa13, 98c954d6)
//   3. Split adaptive expert swaps & async ranker independently on Stage 0 and Stage 1 (623c4645)
//   4. Pinned MTP row bounce: 100% bit-exact MTP draft + greedy target parity vs single-stage reference
//      while bouncing only active MTP window rows without allocating full hidden staging (35b836a3)
//   5. Clean STRATA_POLY_SPLIT_ELASTIC=0 rollback check
//
// Strictly GPU 0 ONLY (uses STRATA_POLY_CARDS=2 on device 0 with explicit per-stage --vram-pool ceilings).
// Exit 0: all checks passed; 77: no GPU device available.
#include "engine.hpp"
#include "runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;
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
            fs::path cand = base / ("poly_split_elastic_" + std::to_string((unsigned long long) std::time(nullptr)) +
                                    "_" + std::to_string(attempt));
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

// Minimal GGUF v3 builder (self-contained, matches poly_regression_test.cpp).
class GgufBuilder {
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
    void add_q8_0_tensor(const std::string& name, std::vector<uint64_t> dims, uint32_t seed) {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const size_t nblk = (size_t) (elems / 32);
        std::vector<uint8_t> raw(nblk * 34, 0);
        uint32_t s = seed;
        const uint16_t sc_f16 = 0x1819u;  // ~0.002 in IEEE FP16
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

// Build a synthetic 4-trunk-layer + 1-MTP-layer Qwen4 GGUF:
//   - Stage 0 (layers 0..1): layer 0 = GDN, layer 1 = full attention (fp16 KV = 8 MiB per 4096 rows)
//   - Stage 1 (layers 2..3 + MTP layer 4): layer 2 = GDN, layer 3 = full attention, layer 4 = MTP full attention
//   - 16 Q8_0 routed experts/layer, slot_bytes ~= 0.80 MiB (~25.6 MiB per 2-layer stage)
//   - Router weights bias toward high-index experts (12..15) so partial caches (which fill experts 0..N first)
//     have hot uncached experts ready for adaptive swap testing on BOTH Stage 0 and Stage 1!
void write_synthetic_qwen4_split_mtp(const fs::path& model_path) {
    constexpr uint32_t kTrunk = 4, kNextn = 1, kAll = kTrunk + kNextn;
    constexpr uint32_t kEmbd = 512, kVocab = 256, kHc = 4, kHcLr = 64, kHcDim = kHc * kEmbd;
    constexpr uint32_t kExp = 16, kUsed = 2, kFfExp = 512, kFfSh = 128;
    constexpr uint32_t kHead = 8, kKv = 4, kDim = 128, kRot = 64;
    constexpr uint32_t kSDim = 64, kKHeads = 2, kVHeads = 4, kDInner = kVHeads * kSDim;
    constexpr uint32_t kConvDim = 2 * kKHeads * kSDim + kDInner, kConv = 4;

    GgufBuilder m;
    m.add_str("general.architecture", "qwen4exp");
    m.add_u32("qwen4exp.block_count", kAll);
    m.add_u32("qwen4exp.nextn_predict_layers", kNextn);
    m.add_u32("qwen4exp.embedding_length", kEmbd);
    m.add_u32("qwen4exp.vocab_size", kVocab);
    m.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    m.add_u32("qwen4exp.expert_count", kExp);
    m.add_u32("qwen4exp.expert_used_count", kUsed);
    m.add_u32("qwen4exp.expert_feed_forward_length", kFfExp);
    m.add_u32("qwen4exp.expert_shared_feed_forward_length", kFfSh);
    m.add_u32("qwen4exp.hyper_connection.count", kHc);
    m.add_u32("qwen4exp.hyper_connection.low_rank", kHcLr);
    m.add_u32("qwen4exp.attention.head_count", kHead);
    m.add_u32("qwen4exp.attention.head_count_kv", kKv);
    m.add_u32("qwen4exp.attention.key_length", kDim);
    m.add_u32("qwen4exp.attention.value_length", kDim);
    m.add_u32("qwen4exp.rope.dimension_count", kRot);
    m.add_f32("qwen4exp.rope.freq_base", 10000000.0f);
    m.add_u32("qwen4exp.ssm.state_size", kSDim);
    m.add_u32("qwen4exp.ssm.group_count", kKHeads);
    m.add_u32("qwen4exp.ssm.time_step_rank", kVHeads);
    m.add_u32("qwen4exp.ssm.inner_size", kDInner);
    m.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    m.add_u32_arr("qwen4exp.attention.recurrent_layers", {1u, 0u, 1u, 0u, 0u});
    m.add_u32_arr("qwen4exp.attention.compress_ratios", {0u, 0u, 0u, 0u, 0u});

    uint32_t seed = 700;
    // Distinct non-zero token embeddings (positive mean on dim 0..31 so router biases toward high-index experts)
    std::vector<float> emb((size_t) kVocab * kEmbd, 0.0f);
    for (uint32_t t = 0; t < kVocab; ++t) {
        for (uint32_t d = 0; d < kEmbd; ++d) {
            const float base = (d < 32) ? 0.35f : 0.0f;
            const float osc = 0.12f * std::sin((float) (t * 13u + d * 7u) * 0.07f);
            emb[(size_t) t * kEmbd + d] = base + osc;
        }
    }
    m.add_f32_tensor_data("token_embd.weight", {kEmbd, kVocab}, emb);
    m.add_q8_0_tensor("output.weight", {kEmbd, kVocab}, ++seed);
    m.add_f32_tensor("output_hc_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor("output_hc_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor("output_hc_up.weight", {kHcLr, kHcDim}, ++seed);

    // Router matrix favoring experts 14 and 15 (high indices, uncached under tight pools!)
    std::vector<float> router_w((size_t) kExp * kEmbd, 0.0f);
    for (uint32_t e = 0; e < kExp; ++e) {
        const float w = (e >= kExp - 2) ? 1.5f : ((e >= kExp - 4) ? 0.4f : -0.5f);
        for (uint32_t d = 0; d < 32; ++d) router_w[(size_t) e * kEmbd + d] = w;
    }

    for (uint32_t il = 0; il < kAll; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        m.add_f32_tensor(p + "hc_attn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_attn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_attn_up.weight", {kHcLr, kHcDim}, ++seed);
        m.add_f32_tensor(p + "hc_ffn_norm.weight", {kHcDim}, 1.0f);
        m.add_q8_0_tensor(p + "hc_ffn_down.weight", {kHcDim, kHcLr}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_inject.weight", {kHcDim, kHc}, ++seed);
        m.add_q8_0_tensor(p + "hc_ffn_up.weight", {kHcLr, kHcDim}, ++seed);

        const bool is_gdn = (il == 0 || il == 2);
        if (is_gdn) {
            m.add_q8_0_tensor(p + "attn_qkv.weight", {kEmbd, kConvDim}, ++seed);
            m.add_q8_0_tensor(p + "attn_gate.weight", {kEmbd, kDInner}, ++seed);
            m.add_q8_0_tensor(p + "ssm_alpha.weight", {kEmbd, kVHeads}, ++seed);
            m.add_q8_0_tensor(p + "ssm_beta.weight", {kEmbd, kVHeads}, ++seed);
            m.add_f32_tensor(p + "ssm_conv1d.weight", {kConv, kConvDim}, 0.08f);
            m.add_f32_tensor(p + "ssm_dt.bias", {kVHeads}, 0.0f);
            m.add_f32_tensor(p + "ssm_a", {kVHeads}, -0.5f);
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
        m.add_f32_tensor_data(p + "ffn_gate_inp.weight", {kEmbd, kExp}, router_w);
        m.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.02f);
        m.add_q8_0_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFfSh}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_shexp.weight", {kFfSh, kEmbd}, ++seed);
        m.add_q8_0_tensor(p + "ffn_gate_up_exps.weight", {kEmbd, 2u * kFfExp, kExp}, ++seed);
        m.add_q8_0_tensor(p + "ffn_down_exps.weight", {kFfExp, kEmbd, kExp}, ++seed);
    }

    // Embedded MTP tensors on blk.4
    const std::string mp = "blk." + std::to_string(kTrunk) + ".";
    std::vector<float> eh((size_t) kEmbd * (2u * kEmbd), 0.0f);
    for (uint32_t i = 0; i < kEmbd; ++i) {
        eh[(size_t) i * (2u * kEmbd) + i] = 0.7f;
        eh[(size_t) i * (2u * kEmbd) + kEmbd + i] = 0.3f;
    }
    m.add_f32_tensor_data(mp + "nextn.eh_proj.weight", {2u * kEmbd, kEmbd}, eh);
    m.add_f32_tensor(mp + "nextn.enorm.weight", {kEmbd}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hnorm.weight", {kHcDim}, 1.0f);
    m.add_f32_tensor(mp + "nextn.hc_head_norm.weight", {kHcDim}, 1.0f);
    m.add_q8_0_tensor(mp + "nextn.hc_head_down.weight", {kHcDim, kHcLr}, ++seed);
    m.add_q8_0_tensor(mp + "nextn.hc_head_up.weight", {kHcLr, kHcDim}, ++seed);
    m.write(model_path);
}

Options base_split_opts(const fs::path& model_path) {
    Options o;
    o.model = model_path.string();
    o.layer_split = "2";
    o.max_context = 16384;
    o.prompt_batch = 64;
    o.stage_mib = 4;
    o.stage_read_mib = 0;
    o.kv_grow = true;
    o.vram_pool = true;
    o.kv_format = KvFmt::kFp16;
    o.graphs = false;
    o.draft = false;
    o.threads = 2;
    o.expert_swaps = 0;
    return o;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no CUDA device available\n");
        return 77;
    }
    // Strictly bind GPU 0 ONLY (never touch GPUs 1-3!)
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaSetDevice(0) failed\n");
        return 1;
    }

    TempDir tmp;
    const fs::path model_path = tmp.path / "synthetic_qwen4_split_mtp.gguf";
    write_synthetic_qwen4_split_mtp(model_path);

    // Force 2-stage split onto device 0 only via STRATA_POLY_CARDS=2 (never touches other GPUs).
    ScopedEnv env_cards("STRATA_POLY_CARDS", "2");
    ScopedEnv env_split_elastic("STRATA_POLY_SPLIT_ELASTIC", "1");
    ScopedEnv env_bell("STRATA_QWEN4_BELL", "1");
    ScopedEnv env_bell_retain("STRATA_POLY_BELL_RETAIN", "1");

    // -------------------------------------------------------------------------
    // Test 1: Per-card startup KV ceiling calculation & reporting (10959cc1)
    // -------------------------------------------------------------------------
    {
        std::printf("\n=== Test 1: Per-card startup KV ceilings (10959cc1) ===\n");
        Options o = base_split_opts(model_path);
        o.stage_vram_pool_mib = {48, 30};  // Stage 0 fits 16384 tok (32 MiB KV); Stage 1 fits 12288 tok (24 MiB KV)
        auto eng = Engine::open(o);
        expect(eng->stage_count() == 2, "T1: 2-stage split opened on GPU 0");
        const auto ceils = eng->kv_ceilings();
        expect(ceils.size() == 2, "T1: kv_ceilings() returns 2 stage entries");
        if (ceils.size() == 2) {
            std::printf("  stage 0: dev=%d layers=%d..%d max=%lld coord=%lld kv_mib=%.1f spare_mib=%.1f\n",
                        ceils[0].device, ceils[0].lo_layer, ceils[0].hi_layer - 1,
                        (long long) ceils[0].max_tokens, (long long) ceils[0].coordinated_tokens,
                        (double) ceils[0].kv_bytes_for_coord / 1048576.0,
                        (double) ceils[0].spare_bytes / 1048576.0);
            std::printf("  stage 1: dev=%d layers=%d..%d max=%lld coord=%lld kv_mib=%.1f spare_mib=%.1f\n",
                        ceils[1].device, ceils[1].lo_layer, ceils[1].hi_layer - 1,
                        (long long) ceils[1].max_tokens, (long long) ceils[1].coordinated_tokens,
                        (double) ceils[1].kv_bytes_for_coord / 1048576.0,
                        (double) ceils[1].spare_bytes / 1048576.0);
            expect(ceils[0].device == 0 && ceils[1].device == 0, "T1: both stages strictly bound to GPU 0");
            expect(ceils[0].lo_layer == 0 && ceils[0].hi_layer == 2 &&
                       ceils[1].lo_layer == 2 && ceils[1].hi_layer == 4,
                   "T1: layer split partitions 0..1 and 2..3");
            expect(ceils[0].max_tokens > ceils[1].max_tokens,
                   "T1: asymmetric stage pools yield stage 0 max_tokens > stage 1 max_tokens");
            expect(ceils[0].coordinated_tokens == ceils[1].max_tokens &&
                       ceils[1].coordinated_tokens == ceils[1].max_tokens,
                   "T1: coordinated ceiling equals min across stages");
            expect(ceils[0].kv_bytes_for_coord > 0 && ceils[1].kv_bytes_for_coord > 0,
                   "T1: non-zero per-card KV bytes for coordinated ceiling");
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: Coordinated cover_all() elastic KV growth + per-stage eviction
    //         + GPU doorbell retention + atomic KvFull rollback + trim_kv regrow
    // -------------------------------------------------------------------------
    {
        std::printf("\n=== Test 2: Coordinated elastic KV, eviction, doorbell retention, atomic rollback ===\n");
        Options o = base_split_opts(model_path);
        o.max_context = 16384;
        // Stage 0 (42 MiB): starts all-cached (~26 MiB arena + 8 MiB KV + 4 MiB stage = 38 MiB, 4 MiB free).
        //   Growing KV to 8192 (+8 MiB) forces Stage 0 to evict experts while retaining GPU doorbell!
        // Stage 1 (28 MiB): starts partially cached (~16 MiB arena + 8 MiB KV + 4 MiB stage = 28 MiB).
        //   Growing KV to 8192 (+8 MiB) succeeds by evicting Stage 1 experts; growing to 16384 (32 MiB KV > 24 MiB)
        //   MUST throw KvFull and atomically roll back Stage 0!
        o.stage_vram_pool_mib = {40, 28};
        o.freeze_experts = false;
        auto eng = Engine::open(o);

        const int c0_init = eng->stage_cached_experts(0);
        const int c1_init = eng->stage_cached_experts(1);
        const int tot0 = eng->stage_total_experts(0);
        const int tot1 = eng->stage_total_experts(1);
        std::printf("  init: s0=%d/%d (kv=%lld, bell=%d) s1=%d/%d (kv=%lld, bell=%d)\n",
                    c0_init, tot0, (long long) eng->stage_kv_rows(0), (int) eng->stage_bell_active(0, 1),
                    c1_init, tot1, (long long) eng->stage_kv_rows(1), (int) eng->stage_bell_active(1, 1));
        expect(c0_init == tot0, "T2: Stage 0 starts all-cached");
        expect(c1_init > 0 && c1_init < tot1, "T2: Stage 1 starts partially cached under tighter 28 MiB pool");
        expect(eng->stage_bell_active(1, 1), "T2: Stage 1 has device-planned GPU doorbell active at startup");
        expect(eng->stage_kv_rows(0) == 4096 && eng->stage_kv_rows(1) == 4096,
               "T2: both stages start at initial 4096 KV rows");

        // Advance pos past initial kv_rows_ (4096): 65 * 64 = 4160 triggers cover_all() -> 8192 KV rows on both stages!
        std::vector<int32_t> chunk(64);
        for (int i = 0; i < 64; ++i) chunk[(size_t) i] = (i * 7 + 3) % 256;
        for (int step = 0; step < 65; ++step) {
            eng->eval(chunk.data(), 64, false);
        }
        const int c0_after = eng->stage_cached_experts(0);
        const int c1_after = eng->stage_cached_experts(1);
        const bool bell0_after = eng->stage_bell_active(0, 1);
        const bool bell1_after = eng->stage_bell_active(1, 1);
        std::printf("  after 4160 tok: s0=%d/%d (kv=%lld, bell=%d) s1=%d/%d (kv=%lld, bell=%d)\n",
                    c0_after, tot0, (long long) eng->stage_kv_rows(0), (int) bell0_after,
                    c1_after, tot1, (long long) eng->stage_kv_rows(1), (int) bell1_after);
        expect(eng->stage_kv_rows(0) == 8192 && eng->stage_kv_rows(1) == 8192,
               "T2: coordinated cover_all() grew BOTH stages to 8192 KV rows");
        expect(c0_after < c0_init, "T2: Stage 0 evicted experts elastically to fund KV growth");
        expect(c1_after < c1_init, "T2: Stage 1 evicted experts elastically to fund KV growth");
        expect(bell0_after && bell1_after,
               "T2: BOTH Stage 0 (post-eviction) and Stage 1 retain device-planned GPU doorbell");

        // Decode 2 single tokens through GPU doorbell on BOTH stages
        int32_t tok = 11;
        eng->eval(&tok, 1, true);
        int32_t next_tok = most_likely(eng->logits(), eng->n_vocab());
        eng->eval(&next_tok, 1, true);
        expect(std::isfinite(eng->logits()[0]), "T2: single-token decode via split doorbell produces finite logits");

        // Now push context past Stage 1's 28 MiB ceiling (needs 16384 rows = 32 MiB KV, fits Stage 0's 42 MiB but
        // NOT Stage 1's 28 MiB!). Verify KvFull is thrown AND Stage 0 is atomically rolled back!
        bool caught_kv_full = false;
        int64_t kv0_before_fail = eng->stage_kv_rows(0);
        int64_t kv1_before_fail = eng->stage_kv_rows(1);
        while (eng->pos() + 64 <= o.max_context) {
            kv0_before_fail = eng->stage_kv_rows(0);
            kv1_before_fail = eng->stage_kv_rows(1);
            try {
                eng->eval(chunk.data(), 64, false);
            } catch (const KvFull&) {
                caught_kv_full = true;
                break;
            }
        }
        std::printf("  after ceiling hit at pos=%lld: caught=%d s0_kv=%lld (was %lld) s1_kv=%lld (was %lld)\n",
                    (long long) eng->pos(), (int) caught_kv_full,
                    (long long) eng->stage_kv_rows(0), (long long) kv0_before_fail,
                    (long long) eng->stage_kv_rows(1), (long long) kv1_before_fail);
        expect(caught_kv_full, "T2: exceeding Stage 1 ceiling throws KvFull");
        expect(eng->stage_kv_rows(0) == kv0_before_fail && eng->stage_kv_rows(1) == kv1_before_fail,
               "T2: Stage 0 KV rows atomically rolled back when Stage 1 refuses growth");

        // Reset + two-turn hysteresis trim_kv(1) -> verify KV shrinks to 4096 and expert caches regrow on BOTH stages!
        const int c0_pre_trim = eng->stage_cached_experts(0);
        const int c1_pre_trim = eng->stage_cached_experts(1);
        eng->reset();
        (void) eng->trim_kv(1);            // turn 1: records new low-water kv_reach_ = 1
        const size_t freed = eng->trim_kv(1);  // turn 2: confirms short reach, unmaps excess KV, regrows expert caches
        const int c0_post_trim = eng->stage_cached_experts(0);
        const int c1_post_trim = eng->stage_cached_experts(1);
        std::printf("  after trim_kv(1): freed=%.1f MiB s0=%d->%d s1=%d->%d\n",
                    (double) freed / 1048576.0, c0_pre_trim, c0_post_trim, c1_pre_trim, c1_post_trim);
        expect(freed > 0, "T2: trim_kv(1) freed KV pages across split stages");
        expect(eng->stage_kv_rows(0) == 4096 && eng->stage_kv_rows(1) == 4096,
               "T2: trim_kv(1) shrank both stages back to 4096 KV rows");
        expect(c0_post_trim > c0_pre_trim && c1_post_trim > c1_pre_trim,
               "T2: trim_kv(1) regrew expert caches on BOTH Stage 0 and Stage 1");
    }

    // -------------------------------------------------------------------------
    // Test 3: Split adaptive expert swaps on BOTH stages (623c4645)
    // -------------------------------------------------------------------------
    {
        std::printf("\n=== Test 3: Split adaptive expert swaps on Stage 0 & Stage 1 (623c4645) ===\n");
        Options o = base_split_opts(model_path);
        o.stage_vram_pool_mib = {22, 22};  // ~10 MiB arena (~12/32 experts cached per stage)
        o.expert_swaps = 16;
        o.freeze_experts = false;
        auto eng = Engine::open(o);

        const int c0 = eng->stage_cached_experts(0), t0 = eng->stage_total_experts(0);
        const int c1 = eng->stage_cached_experts(1), t1 = eng->stage_total_experts(1);
        std::printf("  init partial caches: s0=%d/%d s1=%d/%d\n", c0, t0, c1, t1);
        expect(c0 > 0 && c0 < t0 && c1 > 0 && c1 < t1,
               "T3: both stages start partially cached for adaptive swaps");

        int32_t tok = 5;
        for (int step = 0; step < 36; ++step) {
            eng->eval(&tok, 1, true);
            tok = most_likely(eng->logits(), eng->n_vocab());
        }
        const int64_t sw0 = eng->stage_swapped_experts(0);
        const int64_t sw1 = eng->stage_swapped_experts(1);
        std::printf("  swapped experts after 36 decode steps: stage0=%lld stage1=%lld\n",
                    (long long) sw0, (long long) sw1);
        expect(sw0 > 0, "T3: adaptive expert swaps fired and landed on Stage 0");
        expect(sw1 > 0, "T3: adaptive expert swaps fired and landed on Stage 1");
    }

    // -------------------------------------------------------------------------
    // Test 4: Pinned MTP Row Bounce (35b836a3) — 100% bit-exact parity vs single-stage
    // -------------------------------------------------------------------------
    {
        std::printf("\n=== Test 4: Pinned MTP Row Bounce (35b836a3) ===\n");
        Options o_single = base_split_opts(model_path);
        o_single.layer_split.clear();
        o_single.vram_pool = false;
        o_single.draft = true;
        o_single.window = 4;
        o_single.freeze_experts = true;
        o_single.prompt_batch = 64;

        Options o_split = base_split_opts(model_path);
        o_split.layer_split = "2";
        o_split.vram_pool = true;
        o_split.stage_vram_pool_mib = {96, 128};  // all-cached on both stages for bit-exact reference parity
        o_split.draft = true;
        o_split.window = 4;
        o_split.freeze_experts = true;
        o_split.prompt_batch = 64;

        auto ref = Engine::open(o_single);
        auto sp = Engine::open(o_split);

        expect(ref->drafts() && sp->drafts(), "T4: both single-stage and 2-stage split have MTP draft enabled");

        const std::vector<int32_t> prompt = {1, 7, 13, 29, 42, 55, 63, 71, 88, 99, 107, 123};
        ref->eval(prompt.data(), (int) prompt.size(), true);
        sp->eval(prompt.data(), (int) prompt.size(), true);

        int32_t tok_ref = most_likely(ref->logits(), ref->n_vocab());
        int32_t tok_sp = most_likely(sp->logits(), sp->n_vocab());
        expect(tok_ref == tok_sp, "T4: initial post-prompt target token matches bit-for-bit");

        bool all_drafts_exact = true;
        bool all_targets_exact = true;
        constexpr int kRounds = 6;
        for (int r = 0; r < kRounds; ++r) {
            int32_t win_ref[4] = {tok_ref, 0, 0, 0};
            int32_t win_sp[4] = {tok_sp, 0, 0, 0};
            for (int d = 0; d < 3; ++d) {
                float pr = 0.f, ps = 0.f;
                win_ref[d + 1] = ref->draft(win_ref[d], d, &pr);
                win_sp[d + 1] = sp->draft(win_sp[d], d, &ps);
                if (win_ref[d + 1] != win_sp[d + 1]) {
                    std::fprintf(stderr, "  MTP draft mismatch round %d step %d: ref=%d split=%d\n",
                                 r, d, win_ref[d + 1], win_sp[d + 1]);
                    all_drafts_exact = false;
                }
            }
            ref->window(win_ref, 4);
            sp->window(win_sp, 4);
            int kept = 1;
            int32_t next_ref = most_likely(ref->logits_of(0), ref->n_vocab());
            int32_t next_sp = most_likely(sp->logits_of(0), sp->n_vocab());
            for (int k = 0; k < 4; ++k) {
                const int32_t tr = most_likely(ref->logits_of(k), ref->n_vocab());
                const int32_t ts = most_likely(sp->logits_of(k), sp->n_vocab());
                if (tr != ts) {
                    std::fprintf(stderr, "  window target mismatch round %d row %d: ref=%d split=%d\n", r, k, tr, ts);
                    all_targets_exact = false;
                }
                if (k < 3 && tr == win_ref[k + 1] && kept == k + 1) {
                    kept = k + 2;
                    next_ref = most_likely(ref->logits_of(k + 1), ref->n_vocab());
                    next_sp = most_likely(sp->logits_of(k + 1), sp->n_vocab());
                }
            }
            // Exercise keep(kept) replay when kept < 4 as well as full acceptance
            ref->keep(kept);
            sp->keep(kept);
            tok_ref = next_ref;
            tok_sp = next_sp;
        }
        std::printf("  MTP bounce stats: cap=%d last=%d total=%lld full_pass_rows=%d max_rows=%d\n",
                    sp->mtp_bounce_cap_rows(), sp->mtp_bounce_last_rows(),
                    (long long) sp->mtp_bounce_total_rows(), sp->pass_rows_allocated(), sp->max_rows());
        expect(all_drafts_exact, "T4: 100% bit-exact MTP draft tokens across all 6 speculative rounds");
        expect(all_targets_exact, "T4: 100% bit-exact greedy target tokens across all 6 speculative rounds");
        expect(sp->mtp_bounce_cap_rows() > 0 && sp->mtp_bounce_cap_rows() <= 16 &&
                   sp->mtp_bounce_cap_rows() < sp->max_rows(),
               "T4: pinned MTP bounce buffer sized strictly to small window cap (< max_rows)");
        expect(sp->mtp_bounce_last_rows() == 4 && sp->mtp_bounce_total_rows() == kRounds * 4,
               "T4: bounced only the 4 active MTP window rows per round");
        expect(sp->pass_rows_allocated() == 0,
               "T4: full hidden staging buffer h_pass_ was never allocated");
    }

    // -------------------------------------------------------------------------
    // Test 5: Clean STRATA_POLY_SPLIT_ELASTIC=0 rollback
    // -------------------------------------------------------------------------
    {
        std::printf("\n=== Test 5: Clean STRATA_POLY_SPLIT_ELASTIC=0 rollback ===\n");
        ScopedEnv off("STRATA_POLY_SPLIT_ELASTIC", "0");
        Options o = base_split_opts(model_path);
        o.stage_vram_pool_mib = {48, 48};
        o.draft = true;
        o.window = 4;
        o.freeze_experts = true;
        o.prompt_batch = 64;
        auto sp = Engine::open(o);
        const std::vector<int32_t> prompt = {1, 7, 13, 29};
        sp->eval(prompt.data(), (int) prompt.size(), true);
        int32_t win[4] = {most_likely(sp->logits(), sp->n_vocab()), 2, 3, 4};
        sp->window(win, 4);
        sp->keep(1);
        expect(sp->mtp_bounce_cap_rows() == 0 && sp->mtp_bounce_total_rows() == 0,
               "T5: STRATA_POLY_SPLIT_ELASTIC=0 disables pinned MTP row bounce");
        expect(sp->pass_rows_allocated() >= 64,
               "T5: STRATA_POLY_SPLIT_ELASTIC=0 rolls back to stock full pass_rows() buffer");
        expect(!sp->stage_bell_active(0, 1) && !sp->stage_bell_active(1, 1),
               "T5: STRATA_POLY_SPLIT_ELASTIC=0 keeps split doorbell disabled as in 5ddca4a1f");
    }

    std::printf("\n=== split_elastic_test summary: %d/%d checks passed ===\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
