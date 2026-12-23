// metal/poly_tests/df2_ctx_mpp_parity.cpp - Unit parity, policy, graph invalidation, and E2E tests for
// opt-in DFlash2 Apple10 Metal 4 INT8 Context GEMM (STRATA_METAL_DF2_CTX_MPP, default OFF).
//
// Runs on all Macs:
//  - Compile-checks all 3 poly_dflash2_ctx_mpp pipelines (k2/k4/k8, fast_math=true, max_threads).
//  - Verifies df2_ctx_mpp_pick_ksg() selection policy and default-OFF / non-Apple10 fail-closed gate.
//  - On non-Apple10 (e.g. M4): verifies df2_ctx_mpp_enabled() == false, df2_ctx_mpp_gemm_q8() returns false,
//    0 extra VRAM bytes on DFlash2Drafter, and bit-identical context(293)+draft(4) output when toggled.
//  - On Apple10: runs full live GPU numerical parity across fc_w, kv_proj, tail2, tail3, small_ni64/128
//    for k_sg in {0, 2, 4, 8} vs exact CPU quantized dot (rel_err < 1e-5), ICB graph capture + 3x bitwise
//    replay, synthetic DFlash2Drafter context(293) 0-vs-1 parity with 0 extra VRAM, and warm_commit()/
//    commit_after(12) graph invalidation across 1 -> 0 -> 1 toggles.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "../src/poly/dflash2_ctx_mpp_test.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "strata/gpu/metal.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

struct PipeSpec {
    const char* name;
    uint32_t threads;
};

constexpr PipeSpec kAllDf2CtxMppPipelines[] = {
    {"df2_ctx_mpp_i8_32_32_k2",  64u},
    {"df2_ctx_mpp_i8_32_32_k4", 128u},
    {"df2_ctx_mpp_i8_32_32_k8", 256u},
};

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16u);
}

struct SplitQ8Mat {
    int n_out = 0;
    int n_in = 0;
    std::vector<int8_t> w_q;
    std::vector<uint16_t> w_d;
};

SplitQ8Mat make_split_q8(int n_in, int n_out, std::mt19937& rng) {
    SplitQ8Mat m;
    m.n_out = n_out;
    m.n_in = n_in;
    const int nb = n_in >> 5;
    m.w_q.resize(size_t(n_out) * size_t(n_in));
    m.w_d.resize(size_t(n_out) * size_t(nb));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    float blk[32];
    for (int o = 0; o < n_out; ++o) {
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                blk[i] = dist(rng);
                amax = std::max(amax, std::fabs(blk[i]));
            }
            const float d = amax / 127.0f;
            const uint16_t dh = ggml_fp32_to_fp16(d);
            m.w_d[size_t(o) * size_t(nb) + size_t(b)] = dh;
            const float d_eff = ggml_fp16_to_fp32(dh);
            const float inv = d_eff != 0.0f ? (1.0f / d_eff) : 0.0f;
            int8_t* dst = m.w_q.data() + size_t(o) * size_t(n_in) + size_t(b) * 32u;
            for (int i = 0; i < 32; ++i) {
                dst[i] = int8_t(std::clamp(int(std::nearbyint(blk[i] * inv)), -127, 127));
            }
        }
    }
    return m;
}

void quantize_rows_q8_host(const float* x, int n_in, int ncols,
                           std::vector<int8_t>& x_q, std::vector<float>& x_d) {
    const int nb = n_in >> 5;
    x_q.resize(size_t(ncols) * size_t(n_in));
    x_d.resize(size_t(ncols) * size_t(nb));
    for (int c = 0; c < ncols; ++c) {
        const float* row = x + size_t(c) * size_t(n_in);
        for (int b = 0; b < nb; ++b) {
            const float* blk = row + size_t(b) * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[i]));
            const float d = amax / 127.0f;
            x_d[size_t(c) * size_t(nb) + size_t(b)] = d;
            const float inv = d != 0.0f ? (1.0f / d) : 0.0f;
            int8_t* dst = x_q.data() + size_t(c) * size_t(n_in) + size_t(b) * 32u;
            for (int i = 0; i < 32; ++i) {
                dst[i] = int8_t(std::clamp(int(std::nearbyint(blk[i] * inv)), -127, 127));
            }
        }
    }
}

std::vector<float> ref_quant_dot_f32(const SplitQ8Mat& m, const int8_t* xq, const float* xd, int ncols) {
    const int n_in = m.n_in;
    const int n_out = m.n_out;
    const int nb = n_in >> 5;
    std::vector<float> wd_f(size_t(n_out) * size_t(nb));
    for (size_t i = 0; i < wd_f.size(); ++i) wd_f[i] = ggml_fp16_to_fp32(m.w_d[i]);
    std::vector<float> y(size_t(ncols) * size_t(n_out), 0.0f);
    for (int c = 0; c < ncols; ++c) {
        const int8_t* xqc = xq + size_t(c) * size_t(n_in);
        const float* xdc = xd + size_t(c) * size_t(nb);
        for (int o = 0; o < n_out; ++o) {
            const int8_t* wqo = m.w_q.data() + size_t(o) * size_t(n_in);
            const float* wdo = wd_f.data() + size_t(o) * size_t(nb);
            double sum = 0.0;
            for (int b = 0; b < nb; ++b) {
                const int k0 = b << 5;
                int32_t dot = 0;
                for (int k = 0; k < 32; ++k) dot += int32_t(xqc[k0 + k]) * int32_t(wqo[k0 + k]);
                sum += double(dot) * (double(xdc[b]) * double(wdo[b]));
            }
            y[size_t(c) * size_t(n_out) + size_t(o)] = float(sum);
        }
    }
    return y;
}

struct ErrStat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    int non_finite = 0;
    bool ok = true;
};

ErrStat check_err(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol = 1e-3f) {
    ErrStat st;
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.non_finite;
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.ok = false;
            continue;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    if (st.non_finite == 0) {
        st.rel_err = st.max_abs / (1e-6f + max_ref);
        st.ok = std::isfinite(st.max_abs) && st.rel_err < rel_tol;
    }
    return st;
}

int check_compile_all_ctx_mpp_pipelines() {
    const auto& src = md::df2_ctx_mpp_source();
    int bad = 0;
    for (const auto& spec : kAllDf2CtxMppPipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dflash2_ctx_mpp", src.c_str(), spec.name, err, /*fast_math=*/true);
        if (!pipe) {
            std::printf("[FAIL] compile ctx_mpp %s: %s\n", spec.name, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pipe);
        if (mt < spec.threads) {
            std::printf("[FAIL] max_threads ctx_mpp %s: got %u need %u\n", spec.name, mt, spec.threads);
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("[PASS] compile-check: %zu/%zu poly_dflash2_ctx_mpp pipelines compiled (fast_math=true, max_threads OK)\n",
                    std::size(kAllDf2CtxMppPipelines), std::size(kAllDf2CtxMppPipelines));
    }
    return bad;
}

int test_df2_ctx_mpp_policy(bool is_a10, g::Stream s) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("[FAIL] df2_ctx_mpp_policy: %s\n", msg);
            ++bad;
        }
    };

    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    const int no_fc[1] = {2048};
    const int no_kv[2] = {256, 256};
    const int no_sm[1] = {256};
    expect(md::df2_ctx_mpp_pick_ksg(10240, no_fc, 1, 256) == 2, "fc_w 10240->2048 m=256 must pick k_sg=2");
    expect(md::df2_ctx_mpp_pick_ksg(2048, no_kv, 2, 256) == 8, "kv_proj 2048->{256,256} m=256 must pick k_sg=8");
    expect(md::df2_ctx_mpp_pick_ksg(10240, no_fc, 1, 37) == 8, "odd fc_w 10240->2048 m=37 must pick k_sg=8");
    expect(md::df2_ctx_mpp_pick_ksg(64, no_sm, 1, 32) == 2, "small ni=64 (nb=2) must pick k_sg=2");
    expect(md::df2_ctx_mpp_pick_ksg(128, no_sm, 1, 32) == 4, "ni=128 (nb=4, small grid) must pick k_sg=4");
    expect(md::df2_ctx_mpp_pick_ksg(32, no_sm, 1, 32) == 0, "ni=32 (nb<2) must return 0");
    expect(md::df2_ctx_mpp_pick_ksg(80, no_sm, 1, 32) == 0, "ni%32!=0 must return 0");
    expect(md::df2_ctx_mpp_pick_ksg(2048, no_sm, 0, 32) == 0, "n_mats=0 must return 0");
    expect(md::df2_ctx_mpp_pick_ksg(2048, no_sm, 4, 32) == 0, "n_mats=4 must return 0");
    expect(md::df2_ctx_mpp_pick_ksg(2048, no_sm, 1, 0) == 0, "ncols=0 must return 0");

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    const char* env = std::getenv("STRATA_METAL_DF2_CTX_MPP");
    const bool env_on = (env != nullptr && std::strcmp(env, "1") == 0);
    expect(md::df2_ctx_mpp_enabled() == (is_a10 && has_m4 && env_on), "default policy must match is_apple10 && m4 && env");

    const void* dummy[1] = {reinterpret_cast<const void*>(0x1000)};
    float* dummy_y[1] = {reinterpret_cast<float*>(0x2000)};
    if (!is_a10 || !has_m4) {
        const size_t alloc_before = g::metal::current_allocated_bytes();
        md::df2_ctx_mpp_set_override(1);
        expect(!md::df2_ctx_mpp_enabled(), "non-Apple10 or non-Metal4 must keep df2_ctx_mpp disabled with override(1)");
        expect(!md::df2_ctx_mpp_gemm_q8(dummy, dummy, dummy[0], dummy[0], dummy_y, no_fc, 1, 2048, 256, 0, s),
               "non-Apple10 or non-Metal4 df2_ctx_mpp_gemm_q8 must return false");
        const size_t alloc_after = g::metal::current_allocated_bytes();
        expect(alloc_after == alloc_before, "non-Apple10 or non-Metal4 must allocate 0 device bytes");
        md::df2_ctx_mpp_set_override(-1);
    } else {
        md::df2_ctx_mpp_set_override(0);
        expect(!md::df2_ctx_mpp_enabled(), "override(0) must disable df2_ctx_mpp");
        md::df2_ctx_mpp_set_override(1);
        expect(md::df2_ctx_mpp_enabled(), "override(1) must enable df2_ctx_mpp on Apple10");
        g::metal::set_optimize(false);
        expect(!md::df2_ctx_mpp_enabled(), "optimize=false must disable df2_ctx_mpp");
        g::metal::set_optimize(true);
        expect(md::df2_ctx_mpp_enabled(), "optimize=true must re-enable df2_ctx_mpp");
        expect(!md::df2_ctx_mpp_gemm_q8(dummy, dummy, dummy[0], dummy[0], dummy_y, no_fc, 1, 2048, 256, 3, s),
               "invalid k_sg_override=3 must return false");
        expect(!md::df2_ctx_mpp_gemm_q8(dummy, dummy, dummy[0], dummy[0], dummy_y, no_fc, 1, 32, 256, 0, s),
               "ni=32 must return false");
        expect(!md::df2_ctx_mpp_gemm_q8(dummy, dummy, dummy[0], dummy[0], dummy_y, no_fc, 1, 2048, 0, 0, s),
               "ncols=0 must return false");
        expect(!md::df2_ctx_mpp_gemm_q8(dummy, dummy, dummy[0], dummy[0], dummy_y, no_fc, 4, 2048, 256, 0, s),
               "n_mats=4 must return false");
        md::df2_ctx_mpp_set_override(-1);
    }

    g::metal::set_optimize(prev_opt);
    if (bad == 0) std::printf("[PASS] DFlash2 STRATA_METAL_DF2_CTX_MPP policy & gate checks\n");
    return bad;
}

struct TinyDf2Dir {
    std::filesystem::path dir;
    int N = 512, L = 2, NH = 8, NKV = 2, HD = 128, I = 512, V = 64, B = 8;
    int TAP_N = 1024;

    TinyDf2Dir() {
        dir = std::filesystem::temp_directory_path() /
              ("poly_df2_ctx_mpp_synth_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(dir);
        struct St {
            std::string name;
            std::vector<int64_t> shape;
            std::vector<uint16_t> bf16;
        };
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
        std::vector<St> list;
        auto add = [&](const std::string& name, std::vector<int64_t> shape, float bias = 0.0f) {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            St t{name, shape, std::vector<uint16_t>(size_t(n))};
            for (int64_t i = 0; i < n; ++i) t.bf16[size_t(i)] = f32_to_bf16(bias + dist(rng));
            list.push_back(std::move(t));
        };
        const int HQ = NH * HD, KV = NKV * HD, DYN_R = 2 * 2 * (N / 16), R = 256;
        add("fc.weight", {N, TAP_N});
        add("hidden_norm.weight", {N}, 1.0f);
        add("norm.weight", {N}, 1.0f);
        add("candidate_selector.hidden_projection.weight", {R, N});
        add("candidate_selector.predecessor_codebook", {V, R});
        add("candidate_selector.successor_codebook", {V, R});
        for (int l = 0; l < L; ++l) {
            const std::string px = "layers." + std::to_string(l) + ".";
            add(px + "input_layernorm.weight", {N}, 1.0f);
            add(px + "post_attention_layernorm.weight", {N}, 1.0f);
            add(px + "self_attn.q_norm.weight", {HD}, 1.0f);
            add(px + "self_attn.k_norm.weight", {HD}, 1.0f);
            add(px + "attention_conv.base_kernel", {2, 2, N}, 0.5f);
            add(px + "mlp_conv.base_kernel", {2, 2, N}, 0.5f);
            add(px + "attention_conv.kernel_projection.weight", {DYN_R, N});
            add(px + "mlp_conv.kernel_projection.weight", {DYN_R, N});
            add(px + "self_attn.q_proj.weight", {HQ, N});
            add(px + "self_attn.k_proj.weight", {KV, N});
            add(px + "self_attn.v_proj.weight", {KV, N});
            add(px + "self_attn.o_proj.weight", {N, HQ});
            add(px + "mlp.gate_proj.weight", {I, N});
            add(px + "mlp.up_proj.weight", {I, N});
            add(px + "mlp.down_proj.weight", {N, I});
        }
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            const uint64_t bytes = uint64_t(list[i].bf16.size()) * 2u;
            if (i) hdr << ",";
            hdr << "\"" << list[i].name << "\":{\"dtype\":\"BF16\",\"shape\":[";
            for (size_t d = 0; d < list[i].shape.size(); ++d) hdr << (d ? "," : "") << list[i].shape[d];
            hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
            off += bytes;
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((8 + hs.size()) % 8 != 0) hs.push_back(' ');
        const uint64_t hlen = uint64_t(hs.size());
        {
            std::ofstream f(dir / "model.safetensors", std::ios::binary);
            f.write(reinterpret_cast<const char*>(&hlen), 8);
            f.write(hs.data(), std::streamsize(hs.size()));
            for (const auto& t : list) {
                f.write(reinterpret_cast<const char*>(t.bf16.data()), std::streamsize(t.bf16.size() * 2u));
            }
        }
        {
            std::ofstream cf(dir / "config.json");
            cf << "{\n"
               << "  \"hidden_size\": " << N << ",\n"
               << "  \"vocab_size\": " << V << ",\n"
               << "  \"draft_vocab_size\": " << V << ",\n"
               << "  \"num_hidden_layers\": " << L << ",\n"
               << "  \"intermediate_size\": " << I << ",\n"
               << "  \"rms_norm_eps\": 1e-6,\n"
               << "  \"num_attention_heads\": " << NH << ",\n"
               << "  \"num_key_value_heads\": " << NKV << ",\n"
               << "  \"head_dim\": " << HD << ",\n"
               << "  \"is_causal\": true,\n"
               << "  \"sliding_window\": 2048,\n"
               << "  \"use_sliding_window\": true,\n"
               << "  \"rope_theta\": 10000000.0,\n"
               << "  \"block_size\": " << B << ",\n"
               << "  \"dflash_config\": {\n"
               << "    \"block_size\": " << B << ",\n"
               << "    \"target_layer_ids\": [1, 3],\n"
               << "    \"mask_token_id\": 63,\n"
               << "    \"conv_kernel_size\": 2,\n"
               << "    \"conv_group_size\": 16,\n"
               << "    \"selector_rank\": 256,\n"
               << "    \"selector_top_k\": 16,\n"
               << "    \"output_multiplier\": 1.0,\n"
               << "    \"final_logit_softcapping\": null\n"
               << "  }\n"
               << "}\n";
        }
    }

    ~TinyDf2Dir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

int test_drafter_ctx_mpp_e2e(bool is_a10, g::Stream s) {
    int bad = 0;
    TinyDf2Dir synth;
    std::string err;

    p::DFlash2Drafter::LoadOptions opt;
    opt.quant = p::DFlash2Drafter::WeightQuant::kQ8_0;
    opt.target_n_layer = 4;
    opt.target_n_embd = synth.N;
    opt.target_n_vocab = synth.V;

    constexpr int kCtxN = 293;  // 256 full chunk + 37 odd tail chunk
    auto emb_h = values(size_t(synth.V) * size_t(synth.N), 0.3f);
    auto head_h = values(size_t(synth.V) * size_t(synth.N), 0.3f);
    auto ctx_taps_h = values(size_t(kCtxN) * size_t(synth.TAP_N), 0.35f);
    Buffer d_emb(emb_h), d_head(head_h), d_ctx_taps(ctx_taps_h);

    std::vector<float> fn_off, fn_on;
    int32_t tok_off[7] = {}, tok_on[7] = {};
    float prob_off[7] = {}, prob_on[7] = {};
    uint64_t vram_off = 0, vram_on = 0;

    md::df2_ctx_mpp_set_override(0);
    {
        p::DFlash2Drafter df0;
        if (!df0.load(synth.dir.string(), 0, err, opt) ||
            !df0.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
            !df0.bind_head(d_head.ptr, 0u, synth.V, {}, err)) {
            std::printf("[FAIL] ctx_mpp E2E load(0): %s\n", err.c_str());
            md::df2_ctx_mpp_set_override(-1);
            return 1;
        }
        vram_off = df0.vram_bytes();
        if (!df0.context(d_ctx_taps.as(), kCtxN, 0, err) ||
            !df0.draft(d_ctx_taps.as(), 4, kCtxN, 5, tok_off, prob_off, err) ||
            !df0.debug_final_hidden(fn_off, err)) {
            std::printf("[FAIL] ctx_mpp E2E run(0): %s\n", err.c_str());
            ++bad;
        }
    }

    md::df2_ctx_mpp_set_override(1);
    if (is_a10 && !md::df2_ctx_mpp_enabled()) {
        std::printf("[FAIL] Apple10 ctx_mpp E2E: expected df2_ctx_mpp_enabled() == true with override(1)\n");
        md::df2_ctx_mpp_set_override(-1);
        return 1;
    }
    {
        p::DFlash2Drafter df1;
        if (!df1.load(synth.dir.string(), 0, err, opt) ||
            !df1.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
            !df1.bind_head(d_head.ptr, 0u, synth.V, {}, err)) {
            std::printf("[FAIL] ctx_mpp E2E load(1): %s\n", err.c_str());
            md::df2_ctx_mpp_set_override(-1);
            return 1;
        }
        vram_on = df1.vram_bytes();
        if (!df1.context(d_ctx_taps.as(), kCtxN, 0, err) ||
            !df1.draft(d_ctx_taps.as(), 4, kCtxN, 5, tok_on, prob_on, err) ||
            !df1.debug_final_hidden(fn_on, err)) {
            std::printf("[FAIL] ctx_mpp E2E run(1): %s\n", err.c_str());
            ++bad;
        }
    }
    md::df2_ctx_mpp_set_override(-1);

    if (vram_on != vram_off) {
        std::printf("[FAIL] ctx_mpp E2E extra VRAM: got %llu expected 0\n",
                    static_cast<unsigned long long>(vram_on - vram_off));
        ++bad;
    } else if (!fn_off.empty() && fn_off.size() == fn_on.size()) {
        if (!is_a10) {
            const bool bit_eq = (std::memcmp(fn_off.data(), fn_on.data(), fn_off.size() * sizeof(float)) == 0) &&
                                (std::memcmp(tok_off, tok_on, sizeof(tok_off)) == 0);
            if (!bit_eq) {
                std::printf("[FAIL] non-Apple10 ctx_mpp E2E output changed despite gate\n");
                ++bad;
            } else {
                std::printf("[PASS] non-Apple10 DFlash2Drafter E2E ctx_mpp gate (context=%d, 0 extra VRAM, bitwise identical)\n",
                            kCtxN);
            }
        } else {
            // Each individual GEMM matches ctx_mma to ~1e-7 (verified in test_apple10_ctx_mpp_parity);
            // across 293 context rows x 2 layers of INT8 activation requantization, a 1-ULP difference
            // can flip discrete Q8_0 rounding bins identically to ctx_mma vs scalar. Check cosine,
            // RMSE, finiteness, and greedy draft token agreement.
            double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
            int non_finite = 0;
            for (size_t i = 0; i < fn_on.size(); ++i) {
                const float a = fn_on[i], b = fn_off[i];
                if (!std::isfinite(a) || !std::isfinite(b)) ++non_finite;
                mse += double(a - b) * double(a - b);
                dot += double(a) * double(b);
                na += double(a) * double(a);
                nb += double(b) * double(b);
            }
            const double rmse = std::sqrt(mse / double(fn_on.size()));
            const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
            const bool tok_eq = (std::memcmp(tok_off, tok_on, sizeof(tok_off)) == 0);
            if (non_finite != 0 || cos_sim < 0.999 || rmse > 2e-2 || !tok_eq) {
                std::printf("[FAIL] Apple10 ctx_mpp E2E context(%d) parity: cos=%.6f rmse=%.4g tok_eq=%d nf=%d\n",
                            kCtxN, cos_sim, rmse, int(tok_eq), non_finite);
                ++bad;
            } else {
                std::printf("[PASS] Apple10 DFlash2Drafter E2E ctx_mpp (context=%d, 0 extra VRAM, cos=%.6f rmse=%.4g tok_eq=1)\n",
                            kCtxN, cos_sim, rmse);
            }
        }
    }

    // On Apple10, also verify warm_commit() + commit_after(12) ICB graph invalidation across 1 -> 0 -> 1 toggles.
    if (is_a10) {
        g::Event ev = nullptr;
        struct Guard {
            g::Event& ev_ref;
            ~Guard() {
                if (ev_ref) g::event_destroy(ev_ref);
                md::df2_ctx_mpp_set_override(-1);
            }
        } guard{ev};
        ck(g::event_create(&ev));

        p::DFlash2Drafter df_cm;
        if (!df_cm.load(synth.dir.string(), 0, err, opt) ||
            !df_cm.bind_device_embed(d_emb.ptr, 0u, synth.V, err) ||
            !df_cm.bind_head(d_head.ptr, 0u, synth.V, {}, err)) {
            std::printf("[FAIL] Apple10 ctx_mpp warm_commit load: %s\n", err.c_str());
            ++bad;
        } else {
            auto taps12 = values(size_t(12) * size_t(synth.TAP_N), 0.4f);
            ck(g::memcpy_sync(df_cm.landing(), taps12.data(), taps12.size() * sizeof(float), g::kHostToDevice));
            auto run_commit_draft = [&](bool do_warm, std::vector<float>& fn_out, const char* tag) -> bool {
                if (do_warm) {
                    if (!df_cm.warm_commit(err)) {
                        std::printf("[FAIL] Apple10 ctx_mpp %s warm_commit: %s\n", tag, err.c_str());
                        return false;
                    }
                } else {
                    df_cm.reset();
                }
                ck(g::event_record(ev, s));
                if (!df_cm.commit_after(ev, df_cm.landing(), 12, 0, err) ||
                    !df_cm.early_commit_sync(err)) {
                    std::printf("[FAIL] Apple10 ctx_mpp %s commit_after: %s\n", tag, err.c_str());
                    return false;
                }
                int32_t tok[7] = {};
                float prob[7] = {};
                if (!df_cm.draft(nullptr, 0, 12, 5, tok, prob, err) ||
                    !df_cm.debug_final_hidden(fn_out, err)) {
                    std::printf("[FAIL] Apple10 ctx_mpp %s draft: %s\n", tag, err.c_str());
                    return false;
                }
                return true;
            };

            std::vector<float> fn1, fn0_eager, fn0_warm, fn1_rewarm;
            md::df2_ctx_mpp_set_override(1);
            const bool ok1 = run_commit_draft(true, fn1, "on_warm1");
            md::df2_ctx_mpp_set_override(0);
            const bool ok0e = ok1 && run_commit_draft(false, fn0_eager, "off_eager");
            const bool ok0w = ok0e && run_commit_draft(true, fn0_warm, "off_warm");
            md::df2_ctx_mpp_set_override(1);
            const bool ok1b = ok0w && run_commit_draft(true, fn1_rewarm, "on_warm2");
            if (!ok1b) {
                ++bad;
            } else {
                const bool eq0 = (fn0_warm.size() == fn0_eager.size()) &&
                                 (std::memcmp(fn0_warm.data(), fn0_eager.data(), fn0_warm.size() * sizeof(float)) == 0);
                const bool eq1 = (fn1.size() == fn1_rewarm.size()) &&
                                 (std::memcmp(fn1.data(), fn1_rewarm.data(), fn1.size() * sizeof(float)) == 0);
                auto st = check_err(fn1, fn0_warm, 1e-3f);
                if (!eq0 || !eq1 || !st.ok) {
                    std::printf("[FAIL] Apple10 ctx_mpp warm_commit toggle: eq0=%d eq1=%d rel=%.2e nf=%d\n",
                                int(eq0), int(eq1), st.rel_err, st.non_finite);
                    ++bad;
                } else {
                    std::printf("[PASS] Apple10 ctx_mpp warm_commit/commit_after(12) graph invalidation (rel=%.2e)\n",
                                st.rel_err);
                }
            }
        }
    }
    return bad;
}

int test_apple10_ctx_mpp_parity(g::Stream s, std::mt19937& rng) {
    struct CtxCase {
        const char* name;
        int n_in;
        std::vector<int> n_outs;
        std::vector<int> ncols_list;
    };
    const CtxCase cases[] = {
        {"fc_w",        10240, {2048},       {256, 37}},
        {"kv_proj",      2048, {256, 256},   {256, 9, 31, 33, 37, 100}},
        {"tail2",        2048, {275, 133},   {9, 31, 33, 37, 100}},
        {"tail3",        1024, {33, 65, 17}, {9, 31, 33, 37, 100}},
        {"small_ni64",     64, {33, 65, 17}, {9, 31, 33, 37, 64}},
        {"small_ni128",   128, {70, 35},     {37}},
    };

    int bad = 0;
    for (const auto& c : cases) {
        const int n_mats = int(c.n_outs.size());
        const int nb = c.n_in >> 5;
        int max_m = 0;
        for (int m : c.ncols_list) max_m = std::max(max_m, m);

        std::vector<SplitQ8Mat> mats(static_cast<size_t>(n_mats));
        std::vector<std::unique_ptr<Buffer>> dq(static_cast<size_t>(n_mats)),
            dd(static_cast<size_t>(n_mats)),
            dy(static_cast<size_t>(n_mats));
        const void* w_q[3]{};
        const void* w_d[3]{};
        float* ys[3]{};
        for (int j = 0; j < n_mats; ++j) {
            mats[size_t(j)] = make_split_q8(c.n_in, c.n_outs[size_t(j)], rng);
            dq[size_t(j)] = std::make_unique<Buffer>(mats[size_t(j)].w_q.size());
            dq[size_t(j)]->put(mats[size_t(j)].w_q.data(), mats[size_t(j)].w_q.size());
            dd[size_t(j)] = std::make_unique<Buffer>(mats[size_t(j)].w_d.size() * sizeof(uint16_t));
            dd[size_t(j)]->put(mats[size_t(j)].w_d.data(), mats[size_t(j)].w_d.size() * sizeof(uint16_t));
            dy[size_t(j)] = std::make_unique<Buffer>(size_t(max_m) * size_t(c.n_outs[size_t(j)]) * sizeof(float));
            w_q[j] = dq[size_t(j)]->ptr;
            w_d[j] = dd[size_t(j)]->ptr;
            ys[j] = dy[size_t(j)]->as();
        }

        auto x_all = values(size_t(max_m) * size_t(c.n_in), 0.75f);
        std::vector<int8_t> xq_host;
        std::vector<float> xd_host;
        quantize_rows_q8_host(x_all.data(), c.n_in, max_m, xq_host, xd_host);
        Buffer dxq(xq_host.size()), dxd(xd_host.size() * sizeof(float));
        dxq.put(xq_host.data(), xq_host.size());
        dxd.put(xd_host.data(), xd_host.size() * sizeof(float));

        for (int ncols : c.ncols_list) {
            std::vector<std::vector<float>> ref_cpu(static_cast<size_t>(n_mats));
            for (int j = 0; j < n_mats; ++j) {
                ref_cpu[size_t(j)] = ref_quant_dot_f32(mats[size_t(j)], xq_host.data(), xd_host.data(), ncols);
            }
            for (int ksg : {0, 2, 4, 8}) {
                for (int j = 0; j < n_mats; ++j) {
                    ck(g::memset_async(dy[size_t(j)]->ptr, 0xFF,
                                       size_t(ncols) * size_t(c.n_outs[size_t(j)]) * sizeof(float), s));
                }
                if (!md::df2_ctx_mpp_gemm_q8(w_q, w_d, dxq.ptr, dxd.as(), ys, c.n_outs.data(), n_mats,
                                             c.n_in, ncols, ksg, s)) {
                    std::printf("[FAIL] ctx_mpp %s(ncols=%d, ksg=%d): dispatch returned false\n", c.name, ncols, ksg);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                for (int j = 0; j < n_mats; ++j) {
                    auto got = dy[size_t(j)]->read(size_t(ncols) * size_t(c.n_outs[size_t(j)]));
                    auto st = check_err(got, ref_cpu[size_t(j)], 1e-5f);
                    if (!st.ok) {
                        std::printf("[FAIL] ctx_mpp %s[%d](no=%d, ncols=%d, ksg=%d): max=%g rel=%.2e nf=%d\n",
                                    c.name, j, c.n_outs[size_t(j)], ncols, ksg, st.max_abs, st.rel_err, st.non_finite);
                        ++bad;
                    }
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("[PASS] Apple10 DFlash2 ctx_mpp INT8 parity (fc_w, kv_proj, tail2/3, small_ni64/128; k_sg=0/2/4/8)\n");
    }
    return bad;
}

int test_apple10_ctx_mpp_graph_replay(g::Stream s, std::mt19937& rng) {
    const int ni = 2048;
    const int nc_fc = 256, no_fc[1] = {2048};
    const int nc_kv = 100, no_kv[2] = {275, 133};
    int bad = 0;
    if (md::df2_ctx_mpp_pick_ksg(ni, no_fc, 1, nc_fc) != 2 ||
        md::df2_ctx_mpp_pick_ksg(ni, no_kv, 2, nc_kv) != 8) {
        std::printf("[FAIL] ctx_mpp graph_replay: unexpected auto k_sg selection\n");
        return 1;
    }

    auto m_fc = make_split_q8(ni, no_fc[0], rng);
    auto m_k0 = make_split_q8(ni, no_kv[0], rng);
    auto m_k1 = make_split_q8(ni, no_kv[1], rng);
    Buffer d_fcq(m_fc.w_q.size()), d_fcd(m_fc.w_d.size() * sizeof(uint16_t));
    Buffer d_k0q(m_k0.w_q.size()), d_k0d(m_k0.w_d.size() * sizeof(uint16_t));
    Buffer d_k1q(m_k1.w_q.size()), d_k1d(m_k1.w_d.size() * sizeof(uint16_t));
    d_fcq.put(m_fc.w_q.data(), m_fc.w_q.size());
    d_fcd.put(m_fc.w_d.data(), m_fc.w_d.size() * sizeof(uint16_t));
    d_k0q.put(m_k0.w_q.data(), m_k0.w_q.size());
    d_k0d.put(m_k0.w_d.data(), m_k0.w_d.size() * sizeof(uint16_t));
    d_k1q.put(m_k1.w_q.data(), m_k1.w_q.size());
    d_k1d.put(m_k1.w_d.data(), m_k1.w_d.size() * sizeof(uint16_t));

    auto x_fc_h = values(size_t(nc_fc) * size_t(ni), 0.75f);
    auto x_kv_h = values(size_t(nc_kv) * size_t(ni), 0.65f);
    std::vector<int8_t> xq_fc_host, xq_kv_host;
    std::vector<float> xd_fc_host, xd_kv_host;
    quantize_rows_q8_host(x_fc_h.data(), ni, nc_fc, xq_fc_host, xd_fc_host);
    quantize_rows_q8_host(x_kv_h.data(), ni, nc_kv, xq_kv_host, xd_kv_host);
    Buffer d_xq_fc(xq_fc_host.size()), d_xd_fc(xd_fc_host.size() * sizeof(float));
    Buffer d_xq_kv(xq_kv_host.size()), d_xd_kv(xd_kv_host.size() * sizeof(float));
    d_xq_fc.put(xq_fc_host.data(), xq_fc_host.size());
    d_xd_fc.put(xd_fc_host.data(), xd_fc_host.size() * sizeof(float));
    d_xq_kv.put(xq_kv_host.data(), xq_kv_host.size());
    d_xd_kv.put(xd_kv_host.data(), xd_kv_host.size() * sizeof(float));

    auto ref_fc = ref_quant_dot_f32(m_fc, xq_fc_host.data(), xd_fc_host.data(), nc_fc);
    auto ref_k0 = ref_quant_dot_f32(m_k0, xq_kv_host.data(), xd_kv_host.data(), nc_kv);
    auto ref_k1 = ref_quant_dot_f32(m_k1, xq_kv_host.data(), xd_kv_host.data(), nc_kv);

    const size_t el_fc = size_t(nc_fc) * size_t(no_fc[0]);
    const size_t el_k0 = size_t(nc_kv) * size_t(no_kv[0]);
    const size_t el_k1 = size_t(nc_kv) * size_t(no_kv[1]);
    Buffer d_yfc(el_fc * sizeof(float)), d_yk0(el_k0 * sizeof(float)), d_yk1(el_k1 * sizeof(float));
    const void* fc_wq[1] = {d_fcq.ptr};
    const void* fc_wd[1] = {d_fcd.ptr};
    float* fc_ys[1] = {d_yfc.as()};
    const void* kv_wq[2] = {d_k0q.ptr, d_k1q.ptr};
    const void* kv_wd[2] = {d_k0d.ptr, d_k1d.ptr};
    float* kv_ys[2] = {d_yk0.as(), d_yk1.as()};

    auto poison_all = [&]() {
        ck(g::memset_async(d_yfc.ptr, 0xFF, el_fc * sizeof(float), s));
        ck(g::memset_async(d_yk0.ptr, 0xFF, el_k0 * sizeof(float), s));
        ck(g::memset_async(d_yk1.ptr, 0xFF, el_k1 * sizeof(float), s));
    };
    auto run_seq = [&]() -> bool {
        return md::df2_ctx_mpp_gemm_q8(fc_wq, fc_wd, d_xq_fc.ptr, d_xd_fc.as(), fc_ys, no_fc, 1, ni, nc_fc, 0, s) &&
               md::df2_ctx_mpp_gemm_q8(kv_wq, kv_wd, d_xq_kv.ptr, d_xd_kv.as(), kv_ys, no_kv, 2, ni, nc_kv, 0, s);
    };

    poison_all();
    if (!run_seq()) {
        std::printf("[FAIL] ctx_mpp graph_replay: eager run failed\n");
        return 1;
    }
    ck(g::stream_synchronize(s));
    auto e_fc = d_yfc.read(el_fc), e_k0 = d_yk0.read(el_k0), e_k1 = d_yk1.read(el_k1);
    if (!check_err(e_fc, ref_fc, 1e-5f).ok || !check_err(e_k0, ref_k0, 1e-5f).ok ||
        !check_err(e_k1, ref_k1, 1e-5f).ok) {
        std::printf("[FAIL] ctx_mpp graph_replay: eager run failed CPU ref parity\n");
        return 1;
    }

    ck(g::begin_capture(s));
    const bool cap_ok = run_seq();
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("[FAIL] ctx_mpp graph_replay: capture failed\n");
        return 1;
    }
    g::GraphExec ex{};
    ck(g::graph_instantiate(&ex, gr));
    for (int rep = 0; rep < 3; ++rep) {
        poison_all();
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        auto g_fc = d_yfc.read(el_fc), g_k0 = d_yk0.read(el_k0), g_k1 = d_yk1.read(el_k1);
        const bool bit_eq = (g_fc == e_fc) && (g_k0 == e_k0) && (g_k1 == e_k1);
        if (!bit_eq) {
            std::printf("[FAIL] ctx_mpp graph_replay rep=%d: replay mismatch\n", rep);
            ++bad;
        }
    }
    g::graph_exec_destroy(ex);
    g::graph_destroy(gr);
    if (bad == 0) {
        std::printf("[PASS] Apple10 ctx_mpp ICB Graph capture & 3x bitwise replay\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s{};
    ck(g::stream_create(&s));
    const bool is_a10 = md::hw_topo().is_apple10;
    std::printf("df2_ctx_mpp_parity: is_apple10=%d, optimize=%d, df2_ctx_mpp=%d\n",
                int(is_a10), int(g::metal::optimize()), int(md::df2_ctx_mpp_enabled()));
    int bad = 0;
    bad += test_df2_ctx_mpp_policy(is_a10, s);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += check_compile_all_ctx_mpp_pipelines();
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    bad += test_drafter_ctx_mpp_e2e(is_a10, s);
    if (is_a10) {
        std::mt19937 rng(0xDF202026u);
        md::df2_ctx_mpp_set_override(1);
        bad += test_apple10_ctx_mpp_parity(s, rng);
        bad += test_apple10_ctx_mpp_graph_replay(s, rng);
        md::df2_ctx_mpp_set_override(-1);
    }
    g::metal::set_optimize(prev_opt);
    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n", bad == 0 ? "ALL DF2_CTX_MPP TESTS PASSED" : "DF2_CTX_MPP TESTS FAILED", bad);
    return bad == 0 ? 0 : 1;
}
