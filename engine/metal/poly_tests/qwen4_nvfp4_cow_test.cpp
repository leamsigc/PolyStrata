// metal/poly_tests/qwen4_nvfp4_cow_test.cpp - End-to-end Metal tests for unified NVFP4 2-segment
// KV CoW (STRATA_METAL_KV_COW=1) via Engine PfxSlab + Conversations:
//   Suite 1: 4-way multi-seq 0-ULP parity vs STRATA_METAL_KV_COW=0 & KV VRAM savings across
//            head_dim=256 (batched Q4MetalKvSeqs) and head_dim=64 (per-seq fallback), with and
//            without MTP draft (blk.3) & Metal Graphs, plus undrafted step() before copy_seq().
//   Suite 2: Full Engine + Conversations<Engine> lifecycle (capture_kv_cow_prefix, export_kv_cow_row_spans,
//            resume kv_cow_hit=1, blk.3 MTP draft, cross-boundary save_rows, leave/zero-copy park,
//            copy_seq, adopt, load_rows suffix vs prefix-materialize, evict_for_kv_growth, release_kv)
//            with 0-byte slab leak verification.
//   Suite 3: Default-OFF (unset) and explicit STRATA_METAL_KV_COW=0 rollback checks.

#include "conversations.hpp"
#include "engine.hpp"
#include "ggml.h"
#include "gguf.h"
#include "qwen4.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace {

namespace gpu = strata::gpu;
using namespace strata::poly;

int g_failures = 0;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

void require_fatal(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FATAL FAIL: %s\n", msg.c_str());
        std::exit(1);
    }
}

struct TempFile {
    std::string path;
    explicit TempFile(std::string p) : path(std::move(p)) {}
    ~TempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

// Build a synthetic 4-block Qwen4 GGUF:
//   blk.0: GDN recurrent layer
//   blk.1: QSA sparse attention (idx_block=4, idx_top_k=8) + PLE
//   blk.2: Dense full attention (idx_block=0)
//   blk.3: MTP draft block (nextn_predict_layers=1, dense full attention)
void write_synthetic_qwen4_gguf(const std::string& path, int head_dim, int n_kv = 1) {
    const int n_head = std::max(4, n_kv * 4);
    const size_t ggml_mem = size_t(96) << 20;
    ggml_context* ctx = ggml_init({ggml_mem, nullptr, false});
    require_fatal(ctx != nullptr, "ggml_init failed");
    gguf_context* file = gguf_init_empty();
    require_fatal(file != nullptr, "gguf_init_empty failed");

    const std::string arch = "qwen4exp";
    gguf_set_val_str(file, "general.architecture", arch.c_str());
    auto integer = [&](const char* key, int v) {
        gguf_set_val_u32(file, (arch + "." + key).c_str(), (uint32_t) v);
    };
    auto real = [&](const char* key, float v) {
        gguf_set_val_f32(file, (arch + "." + key).c_str(), v);
    };
    auto tensor = [&](const std::string& name, std::vector<int64_t> shape, bool quant = false, bool norm = false) {
        ggml_tensor* t = ggml_new_tensor(ctx, quant ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, (int) shape.size(), shape.data());
        require_fatal(t != nullptr, "ggml_new_tensor failed for " + name);
        ggml_set_name(t, name.c_str());
        std::vector<float> values((size_t) ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = norm ? 1.0f : 0.03f * std::sin(float(i) * 0.079f + float(name.size()));
        if (quant) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), t->data, 0,
                                values.size() / (size_t) shape[0], shape[0], nullptr);
        } else {
            std::copy(values.begin(), values.end(), static_cast<float*>(t->data));
        }
        gguf_add_tensor(file, t);
    };

    constexpr int kBlocks = 4;
    constexpr int kEmbd = 256;
    constexpr int kVocab = 256;
    integer("block_count", kBlocks);
    integer("nextn_predict_layers", 1);
    integer("embedding_length", kEmbd);
    integer("vocab_size", kVocab);
    integer("expert_count", 4);
    integer("expert_used_count", 2);
    integer("expert_feed_forward_length", 256);
    integer("expert_shared_feed_forward_length", 256);
    integer("shortconv.l_cache", 3);
    integer("expert_gating_func", 2);
    real("attention.layer_norm_rms_epsilon", 1e-5f);
    real("rope.freq_base", 10000.0f);
    integer("hyper_connection.count", 4);
    integer("hyper_connection.low_rank", 256);
    integer("attention.head_count", n_head);
    integer("attention.head_count_kv", n_kv);
    integer("attention.key_length", head_dim);
    integer("attention.value_length", head_dim);
    const int rope_dim = std::min(head_dim, 64);
    integer("rope.dimension_count", rope_dim);
    uint32_t rope_sections[3] = {11, 11, 10};
    gguf_set_arr_data(file, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rope_sections, 3);
    integer("ssm.state_size", 128);
    integer("ssm.group_count", 1);
    integer("ssm.time_step_rank", 2);
    integer("ssm.inner_size", 256);
    integer("ssm.conv_kernel", 4);
    uint32_t rec[kBlocks] = {1, 0, 0, 0};
    uint32_t ratios[kBlocks] = {0, 4, 0, 0};
    uint32_t ple_layers[1] = {1};
    uint32_t mult[3] = {131, 257, 521};
    uint32_t offs[4] = {0, 16, 32, 48};
    uint32_t vocs[4] = {16, 16, 16, 16};
    gguf_set_arr_data(file, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_UINT32, rec, kBlocks);
    gguf_set_arr_data(file, "qwen4exp.attention.compress_ratios", GGUF_TYPE_UINT32, ratios, kBlocks);
    integer("attention.indexer.head_count", 2);
    integer("attention.indexer.key_length", 128);
    integer("attention.indexer.top_k", 8);
    gguf_set_arr_data(file, "qwen4exp.ple.layers", GGUF_TYPE_UINT32, ple_layers, 1);
    integer("ple.ngram_size", 3);
    integer("ple.heads_per_ngram", 2);
    integer("ple.conv_kernel", 4);
    integer("embedding_length_per_layer_input", 64);
    integer("ple.eos_token_id", 0);
    gguf_set_arr_data(file, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT32, mult, 3);
    gguf_set_arr_data(file, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT32, offs, 4);
    gguf_set_arr_data(file, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT32, vocs, 4);

    tensor("token_embd.weight", {kEmbd, kVocab}, true);
    tensor("output_hc_norm.weight", {1024}, false, true);
    tensor("output_hc_down.weight", {1024, 256}, true);
    tensor("output_hc_up.weight", {256, 1024}, true);
    tensor("per_layer_token_embd.weight", {64, 64}, true);
    tensor("output.weight", {kEmbd, kVocab}, true);

    const int q_out = 2 * n_head * head_dim;
    const int kv_out = n_kv * head_dim;
    const int attn_out_in = n_head * head_dim;
    for (int layer = 0; layer < kBlocks; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        for (const char* part : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + part + "_";
            tensor(h + "norm.weight", {1024}, false, true);
            tensor(h + "down.weight", {1024, 256}, true);
            tensor(h + "inject.weight", {1024, 4}, true);
            tensor(h + "up.weight", {256, 1024}, true);
        }
        if (layer == 1) {
            tensor(p + "ple_key.weight", {256, 1024}, true);
            tensor(p + "ple_value.weight", {256, 256}, true);
            for (const char* nm : {"ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"})
                tensor(p + nm, {1024}, false, true);
            tensor(p + "ple_conv1d.weight", {4, 1024});
            tensor(p + "indexer.q_proj.weight", {256, 256}, true);
            tensor(p + "indexer.k_proj.weight", {256, 128}, true);
            tensor(p + "indexer.q_norm.weight", {128}, false, true);
            tensor(p + "indexer.k_norm.weight", {128}, false, true);
        }
        if (layer == 0) {
            tensor(p + "attn_qkv.weight", {256, 512}, true);
            tensor(p + "attn_gate.weight", {256, 256}, true);
            tensor(p + "ssm_conv1d.weight", {4, 512});
            tensor(p + "ssm_dt.bias", {2});
            tensor(p + "ssm_a", {2});
            tensor(p + "ssm_alpha.weight", {256, 2}, true);
            tensor(p + "ssm_beta.weight", {256, 2}, true);
            tensor(p + "ssm_norm.weight", {128}, false, true);
            tensor(p + "ssm_out.weight", {256, 256}, true);
        } else {
            tensor(p + "attn_q.weight", {256, q_out}, true);
            tensor(p + "attn_k.weight", {256, kv_out}, true);
            tensor(p + "attn_v.weight", {256, kv_out}, true);
            tensor(p + "attn_output.weight", {attn_out_in, 256}, true);
            tensor(p + "attn_q_norm.weight", {head_dim}, false, true);
            tensor(p + "attn_k_norm.weight", {head_dim}, false, true);
        }
        tensor(p + "ffn_gate_shexp.weight", {256, 256}, true);
        tensor(p + "ffn_up_shexp.weight", {256, 256}, true);
        tensor(p + "ffn_down_shexp.weight", {256, 256}, true);
        tensor(p + "ffn_gate_inp_shexp.weight", {256});
        tensor(p + "ffn_gate_inp.weight", {256, 4});
        tensor(p + "ffn_gate_up_exps.weight", {256, 512, 4}, true);
        tensor(p + "ffn_down_exps.weight", {256, 256, 4}, true);
    }
    tensor("blk.3.nextn.eh_proj.weight", {512, 256}, true);
    tensor("blk.3.nextn.enorm.weight", {256}, false, true);
    tensor("blk.3.nextn.hnorm.weight", {1024}, false, true);
    tensor("blk.3.nextn.hc_head_norm.weight", {1024}, false, true);
    tensor("blk.3.nextn.hc_head_down.weight", {1024, 256}, true);
    tensor("blk.3.nextn.hc_head_up.weight", {256, 1024}, true);

    const bool ok = gguf_write_to_file(file, path.c_str(), false);
    gguf_free(file);
    ggml_free(ctx);
    require_fatal(ok, "gguf_write_to_file failed for " + path);
}

Options make_qwen4_opts(const std::string& model_path, int max_ctx, int batch, bool graphs, bool draft,
                        bool batch_mtp) {
    Options o;
    o.model = model_path;
    o.max_context = max_ctx;
    o.prompt_batch = 512;
    o.threads = 2;
    o.metal_optimize = true;
    o.metal_balanced = true;
    o.kv_grow = true;
    o.kv_format = KvFmt::kNvfp4;
    o.gpu_experts = true;
    o.graphs = graphs;
    o.draft = draft;
    o.window = draft ? 4 : 1;
    o.batch = batch;
    o.batch_mtp = batch_mtp;
    o.batch_mtp_mode = batch_mtp ? BatchMtpMode::kOn : BatchMtpMode::kOff;
    o.draft_vocab = 0;
    return o;
}

std::vector<int32_t> make_tokens(int n, int32_t seed) {
    std::vector<int32_t> toks((size_t) n);
    for (int i = 0; i < n; ++i) toks[(size_t) i] = (int32_t) ((seed + i * 17 + (i % 7) * 5) % 251 + 1);
    return toks;
}

int32_t most_likely(const float* logits, int V) {
    int32_t best = 0;
    float best_v = logits[0];
    for (int i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

void eval_chunked(Engine& e, const std::vector<int32_t>& toks, bool want_last_logits) {
    const int step = std::max(1, e.max_rows());
    for (size_t off = 0; off < toks.size(); off += (size_t) step) {
        const int n = (int) std::min<size_t>((size_t) step, toks.size() - off);
        const bool last = (off + (size_t) n == toks.size());
        e.eval(toks.data() + off, n, want_last_logits && last);
    }
}

int spawn_self_with_env(const char* exe, const std::vector<std::string>& args,
                        const char* cow_val) {
    std::vector<std::string> env_strs;
    for (char** p = environ; p && *p; ++p) {
        std::string s(*p);
        if (s.rfind("STRATA_METAL_KV_COW=", 0) == 0) continue;
        env_strs.push_back(std::move(s));
    }
    if (cow_val != nullptr) env_strs.push_back(std::string("STRATA_METAL_KV_COW=") + cow_val);
    std::vector<char*> envp;
    envp.reserve(env_strs.size() + 1);
    for (auto& s : env_strs) envp.push_back(s.data());
    envp.push_back(nullptr);

    std::vector<std::string> argv_strs;
    argv_strs.push_back(exe);
    for (const auto& a : args) argv_strs.push_back(a);
    std::vector<char*> argv;
    argv.reserve(argv_strs.size() + 1);
    for (auto& s : argv_strs) argv.push_back(s.data());
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int rc = posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), envp.data());
    require_fatal(rc == 0, "posix_spawn failed");
    int status = 0;
    require_fatal(waitpid(pid, &status, 0) == pid, "waitpid failed");
    return (WIFEXITED(status)) ? WEXITSTATUS(status) : 128;
}

struct ParityRunResult {
    size_t copy_vram_delta = 0;
    std::vector<float> logits;
    std::vector<int32_t> picks;
};

void write_result_file(const std::string& path, const ParityRunResult& r) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    require_fatal(out.good(), "failed to open result file for write: " + path);
    const uint64_t meta[3] = {
        (uint64_t) r.copy_vram_delta,
        (uint64_t) r.logits.size(),
        (uint64_t) r.picks.size(),
    };
    out.write(reinterpret_cast<const char*>(meta), sizeof(meta));
    if (!r.logits.empty())
        out.write(reinterpret_cast<const char*>(r.logits.data()), (std::streamsize) (r.logits.size() * sizeof(float)));
    if (!r.picks.empty())
        out.write(reinterpret_cast<const char*>(r.picks.data()), (std::streamsize) (r.picks.size() * sizeof(int32_t)));
    require_fatal(out.good(), "failed to write result file: " + path);
}

ParityRunResult read_result_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    require_fatal(in.good(), "failed to open result file for read: " + path);
    uint64_t meta[3] = {};
    in.read(reinterpret_cast<char*>(meta), sizeof(meta));
    require_fatal(in.good(), "failed to read result header: " + path);
    ParityRunResult r;
    r.copy_vram_delta = (size_t) meta[0];
    r.logits.resize((size_t) meta[1]);
    r.picks.resize((size_t) meta[2]);
    if (!r.logits.empty())
        in.read(reinterpret_cast<char*>(r.logits.data()), (std::streamsize) (r.logits.size() * sizeof(float)));
    if (!r.picks.empty())
        in.read(reinterpret_cast<char*>(r.picks.data()), (std::streamsize) (r.picks.size() * sizeof(int32_t)));
    require_fatal(in.good(), "failed to read result body: " + path);
    return r;
}

ParityRunResult run_suite1_workload(const std::string& model_path, int max_ctx, int prefill_len,
                                    bool graphs, bool draft, bool batch_mtp, bool test_undrafted_gap,
                                    int suffix_prefill_len) {
    ParityRunResult res;
    Options o = make_qwen4_opts(model_path, max_ctx, /*batch=*/4, graphs, draft, batch_mtp);
    auto eng = Engine::open(o);
    const int V = eng->n_vocab();
    const bool cow_on = eng->supports_kv_cow_prefix();

    eng->bind(0);
    auto prompt = make_tokens(prefill_len, 11);
    eval_chunked(*eng, prompt, /*want_last_logits=*/true);
    res.logits.insert(res.logits.end(), eng->logits(), eng->logits() + V);
    int32_t next0 = most_likely(eng->logits(), V);
    res.picks.push_back(next0);

    uint64_t sid = 0;
    if (cow_on) {
        std::vector<uint8_t> st_buf(eng->state_bytes());
        eng->save_state(st_buf.data());
        sid = eng->capture_kv_cow_prefix(prefill_len, prefill_len, nullptr);
        require(sid != 0 && eng->kv_cow_bound_id() == sid && eng->kv_cow_bound_len() == prefill_len,
                "Suite1: capture_kv_cow_prefix must freeze PfxSlab at prefill_len");
    }

    // Optional long suffix prefill chunk (n > pfx_len) + ungraphed single-token eval past 2 * pfx_len
    // to exercise attn_store()'s host-pos q4_kv_store_nvfp4(..., ring=0, pfx_len) path directly.
    if (suffix_prefill_len > 0) {
        require(eng->max_rows() >= suffix_prefill_len,
                "Suite1: suffix_prefill_len must fit in a single eval() chunk (n > pfx_len)");
        auto suf = make_tokens(suffix_prefill_len, 97);
        eng->eval(suf.data(), suffix_prefill_len, /*want_logits=*/true);
        res.logits.insert(res.logits.end(), eng->logits(), eng->logits() + V);
        next0 = most_likely(eng->logits(), V);
        res.picks.push_back(next0);
        for (int k = 0; k < 5; ++k) {
            int32_t tok = (next0 + k * 7 + 3) % 250 + 1;
            eng->eval(&tok, 1, /*want_logits=*/true);
            res.logits.insert(res.logits.end(), eng->logits(), eng->logits() + V);
            next0 = most_likely(eng->logits(), V);
            res.picks.push_back(next0);
        }
    }

    // Optional undrafted step() on seq 0 so draft_pos_ < pos_ before copy_seq().
    if (test_undrafted_gap) {
        int s0 = 0;
        for (int k = 0; k < 3; ++k) {
            int32_t t = (next0 + k + 1) % 250 + 1;
            eng->step(&s0, &t, 1);
            next0 = most_likely(eng->logits_of(0), V);
            res.logits.insert(res.logits.end(), eng->logits_of(0), eng->logits_of(0) + V);
            res.picks.push_back(next0);
        }
    }

    const size_t metal_before = gpu::metal::current_allocated_bytes();
    eng->copy_seq(0, 1);
    eng->copy_seq(0, 2);
    eng->copy_seq(0, 3);
    const size_t metal_after = gpu::metal::current_allocated_bytes();
    res.copy_vram_delta = metal_after > metal_before ? (metal_after - metal_before) : 0;

    if (cow_on) {
        for (int s = 0; s < 4; ++s) {
            eng->bind(s);
            require(eng->kv_cow_bound_id() == sid && eng->kv_cow_bound_len() == prefill_len,
                    "Suite1: copy_seq must share PfxSlab zero-copy on seq " + std::to_string(s));
        }
        eng->bind(0);
    }

    // 4-way concurrent divergent steps.
    const int seqs[4] = {0, 1, 2, 3};
    int32_t cur_toks[4] = {
        (next0 + 1) % 250 + 1,
        (next0 + 37) % 250 + 1,
        (next0 + 91) % 250 + 1,
        (next0 + 157) % 250 + 1,
    };
    for (int step_i = 0; step_i < 5; ++step_i) {
        if (batch_mtp && eng->steps_guesses()) {
            int32_t guesses[4] = {-1, -1, -1, -1};
            eng->draft_many(seqs, cur_toks, 4, guesses);
            for (int i = 0; i < 4; ++i) res.picks.push_back(guesses[i]);
            eng->step(seqs, cur_toks, 4, guesses);
            int kept[4] = {1, 1, 1, 1};
            int row = 0;
            for (int i = 0; i < 4; ++i) {
                const float* l0 = eng->logits_of(row);
                res.logits.insert(res.logits.end(), l0, l0 + V);
                const int32_t p0 = most_likely(l0, V);
                res.picks.push_back(p0);
                if (guesses[i] >= 0) {
                    const float* l1 = eng->logits_of(row + 1);
                    res.logits.insert(res.logits.end(), l1, l1 + V);
                    const int32_t p1 = most_likely(l1, V);
                    res.picks.push_back(p1);
                    if ((i + step_i) % 2 == 0) {
                        kept[i] = 2;
                        cur_toks[i] = p1;
                    } else {
                        kept[i] = 1;
                        cur_toks[i] = p0;
                    }
                    row += 2;
                } else {
                    cur_toks[i] = p0;
                    row += 1;
                }
            }
            eng->keep_step(kept);
        } else {
            eng->step(seqs, cur_toks, 4);
            for (int i = 0; i < 4; ++i) {
                const float* l = eng->logits_of(i);
                res.logits.insert(res.logits.end(), l, l + V);
                cur_toks[i] = most_likely(l, V);
                res.picks.push_back(cur_toks[i]);
            }
        }
    }

    // Solo draft() + window() + keep() on seq 1 (validates blk.3 MTP dense NVFP4 CoW).
    if (draft) {
        eng->bind(1);
        float prob = 0.0f;
        const int32_t g0 = eng->draft(cur_toks[1], 0, &prob);
        res.picks.push_back(g0);
        res.logits.push_back(prob);
        const int32_t win[2] = {cur_toks[1], g0};
        eng->window(win, 2);
        const float* w0 = eng->logits_of(0);
        const float* w1 = eng->logits_of(1);
        res.logits.insert(res.logits.end(), w0, w0 + V);
        res.logits.insert(res.logits.end(), w1, w1 + V);
        res.picks.push_back(most_likely(w0, V));
        res.picks.push_back(most_likely(w1, V));
        eng->keep(2);
    }

    if (sid != 0) eng->release_kv_cow_prefix(sid);
    return res;
}

void run_suite1(const char* exe, const std::string& f256, const std::string& f64) {
    struct Case {
        const char* name;
        std::string model;
        int max_ctx;
        int prefill_len;
        bool graphs;
        bool draft;
        bool batch_mtp;
        bool undrafted_gap;
        int suffix_prefill_len;
        bool check_vram_savings;
    };
    const Case cases[] = {
        // prefill_len=4224 > kKvGrow(4096) forces COW=0 copy_seq to grow seqs 1..3 (4096 -> 8192)
        // while COW=1 shares the PfxSlab with zero KV growth.
        {"HD=256 batched QSA+dense no-draft",        f256, 8192, 4224, true,  false, false, false,   0, true},
        {"HD=256 batched + blk.3 MTP + batch_mtp",   f256, 8192, 4224, true,  true,  true,  false,   0, true},
        {"HD=256 undrafted gap -> copy_seq + MTP",   f256, 8192, 4096, false, true,  false, true,    0, false},
        {"HD=64 per-seq fallback + blk.3 MTP",       f64,  4096, 2048, true,  true,  true,  false,   0, false},
        // Regression: single suffix prefill chunk n=160 > pfx_len=64 + ungraphed eval past 2*pfx_len (128).
        {"HD=256 suffix chunk n>pfx_len & >2*pfx",   f256, 1024,   64, false, true,  false, false, 160, false},
    };
    const std::string pid = std::to_string(getpid());
    for (int ci = 0; ci < 5; ++ci) {
        const Case& c = cases[ci];
        std::printf("[Suite 1.%d] %s...\n", ci + 1, c.name);
        TempFile f_on("/tmp/strata_nv4_cow_s1_on_" + pid + "_" + std::to_string(ci) + ".bin");
        TempFile f_off("/tmp/strata_nv4_cow_s1_off_" + pid + "_" + std::to_string(ci) + ".bin");
        const std::vector<std::string> base_args = {
            "--child-suite1", c.model, "",
            std::to_string(c.max_ctx), std::to_string(c.prefill_len),
            c.graphs ? "1" : "0", c.draft ? "1" : "0",
            c.batch_mtp ? "1" : "0", c.undrafted_gap ? "1" : "0",
            std::to_string(c.suffix_prefill_len),
        };
        auto args_on = base_args;  args_on[2] = f_on.path;
        auto args_off = base_args; args_off[2] = f_off.path;
        const int rc_on = spawn_self_with_env(exe, args_on, "1");
        const int rc_off = spawn_self_with_env(exe, args_off, "0");
        require(rc_on == 0, std::string("Suite 1.") + std::to_string(ci + 1) + " COW=1 child failed");
        require(rc_off == 0, std::string("Suite 1.") + std::to_string(ci + 1) + " COW=0 child failed");
        if (rc_on != 0 || rc_off != 0) continue;

        const ParityRunResult r_on = read_result_file(f_on.path);
        const ParityRunResult r_off = read_result_file(f_off.path);
        require(r_on.picks == r_off.picks, std::string("Suite 1.") + std::to_string(ci + 1) + " greedy picks mismatch");
        require(r_on.logits.size() == r_off.logits.size(), "Suite 1 logit count mismatch");
        bool exact_0ulp = (r_on.logits.size() == r_off.logits.size()) &&
                          (std::memcmp(r_on.logits.data(), r_off.logits.data(),
                                       r_on.logits.size() * sizeof(float)) == 0);
        require(exact_0ulp, std::string("Suite 1.") + std::to_string(ci + 1) + " logits must match 0-ULP vs COW=0");
        if (c.check_vram_savings) {
            std::printf("  copy_seq x3 Metal VRAM delta: COW=1 %zu B vs COW=0 %zu B\n",
                        r_on.copy_vram_delta, r_off.copy_vram_delta);
            require(r_on.copy_vram_delta < r_off.copy_vram_delta,
                    std::string("Suite 1.") + std::to_string(ci + 1) + " COW=1 must save KV VRAM vs COW=0");
        }
    }
}

void run_suite2_child(const std::string& model_path) {
    Options o = make_qwen4_opts(model_path, /*max_ctx=*/2048, /*batch=*/4,
                                /*graphs=*/true, /*draft=*/true, /*batch_mtp=*/false);
    auto eng = Engine::open(o);
    require(eng->supports_kv_cow_prefix(), "Suite 2: NVFP4 + STRATA_METAL_KV_COW=1 must enable supports_kv_cow_prefix()");
    require(eng->kv_cow_idx_block() == 4, "Suite 2: expected kv_cow_idx_block == 4");
    require(eng->kv_cow_min_len() == 0, "Suite 2: NVFP4 kv_cow_min_len must be 0");

    CacheOptions co;
    co.park_mib = 64;
    co.park_slots = 4;
    co.park_min = 64;
    co.checkpoints = 6;
    co.every = 1024;
    co.auto_prefix_mib = 64;
    co.auto_prefix_slots = 4;
    co.auto_prefix_min = 128;
    co.radix_prefix = true;
    Conversations<Engine> convs(*eng, co);

    const std::vector<int32_t> pfx = make_tokens(256, 31);
    const std::vector<int32_t> suf1 = make_tokens(140, 73);   // > 128 so resume(P2) takes branch_kv_cow(256)
    const std::vector<int32_t> suf2 = make_tokens(140, 109);
    std::vector<int32_t> p1 = pfx; p1.insert(p1.end(), suf1.begin(), suf1.end());
    std::vector<int32_t> p2 = pfx; p2.insert(p2.end(), suf2.begin(), suf2.end());

    // Helper: read tokens through Engine + Conversations with checkpoints.
    auto read_prompt = [&](const std::vector<int32_t>& ids, int64_t from, int64_t prefix_mark) {
        if (prefix_mark > 0) convs.prefix_at(prefix_mark);
        int64_t cur = from;
        const int64_t total = (int64_t) ids.size();
        while (cur < total) {
            const int64_t next_cp = convs.until_checkpoint(cur, total - cur);
            const int64_t step = std::min<int64_t>(next_cp, std::max(1, eng->max_rows()));
            const bool last = (cur + step == total);
            if (last && step > 1) {
                convs.before(cur, false);
                eng->eval(ids.data() + cur, (int) (step - 1), false);
                convs.read(ids.data() + cur, step - 1);
                cur += step - 1;
                convs.before(cur, true);
                eng->eval(ids.data() + cur, 1, true);
                convs.read(ids.data() + cur, 1);
                cur += 1;
            } else {
                convs.before(cur, last);
                eng->eval(ids.data() + cur, (int) step, last);
                convs.read(ids.data() + cur, step);
                cur += step;
            }
        }
        convs.prompt_was(total);
    };

    // 1) Prime P1 with prefix_at=256 (checkpoint at 256 + prompt end), then branch P2 via resume(P2)
    //    -> triggers branch_kv_cow(256) -> capture_kv_cow_prefix() -> mounts shared NVFP4 PfxSlab!
    require(convs.resume(p1) == 0, "Suite 2: initial resume must start at 0");
    read_prompt(p1, 0, 256);

    const int64_t r2 = convs.resume(p2);
    const auto trace2 = convs.last_resume_trace();
    require(r2 == 256 && trace2.kv_cow_hit, "Suite 2: resume(P2) must hit NVFP4 KV CoW via branch_kv_cow(256)");
    const uint64_t sid = eng->kv_cow_bound_id();
    require(sid != 0 && eng->kv_cow_bound_len() == 256 && eng->has_kv_cow_prefix(sid),
            "Suite 2: PfxSlab must be mounted on seq 0 at len=256");
    const size_t slab_bytes = eng->kv_cow_prefix_bytes(sid);
    require(slab_bytes > 0 && eng->kv_cow_total_prefix_bytes() == slab_bytes,
            "Suite 2: slab bytes must be tracked");

    // 2) export_kv_cow_row_spans() must match piece-wise save_rows() byte-for-byte (both 64-row pieces and 256-row single piece)!
    {
        const size_t rb = eng->row_bytes();
        auto check_export = [&](size_t piece_rows, const char* what) {
            std::vector<uint8_t> ref_rows(size_t(256) * rb, 0xCC);
            for (int64_t p = 0; p < 256; p += (int64_t) piece_rows) {
                const int64_t n = std::min<int64_t>((int64_t) piece_rows, 256 - p);
                eng->save_rows(p, n, ref_rows.data() + (size_t) p * rb);
            }
            std::vector<Engine::KvCowRawSpan> spans;
            std::vector<uint8_t> aux;
            const bool ok_exp = eng->export_kv_cow_row_spans(sid, 256, piece_rows, spans, aux);
            require(ok_exp && !spans.empty(), std::string("Suite 2: export_kv_cow_row_spans must succeed: ") + what);
            std::vector<uint8_t> rebuilt;
            rebuilt.reserve(ref_rows.size());
            for (const Engine::KvCowRawSpan& sp : spans) {
                if (sp.aux_off != SIZE_MAX) {
                    rebuilt.insert(rebuilt.end(), aux.begin() + (ptrdiff_t) sp.aux_off,
                                   aux.begin() + (ptrdiff_t) (sp.aux_off + sp.len));
                } else if (sp.ptr == nullptr) {
                    rebuilt.insert(rebuilt.end(), sp.len, 0u);
                } else {
                    rebuilt.insert(rebuilt.end(), sp.ptr, sp.ptr + sp.len);
                }
            }
            require(rebuilt == ref_rows,
                    std::string("Suite 2: export_kv_cow_row_spans must match save_rows byte-for-byte: ") + what);
        };
        check_export(64, "piece_rows=64");
        check_export(256, "piece_rows=256");
    }

    // 3) Evaluate P2 suffix + pin_auto_prefix(256) zero-copy reuse + run blk.3 MTP draft!
    read_prompt(p2, 256, 256);
    {
        bool captured_new = false;
        const Restored pin_r = convs.pin_auto_prefix(256, &captured_new);
        require(pin_r == Restored::ok && captured_new && eng->kv_cow_bound_id() == sid,
                "Suite 2: pin_auto_prefix(256) must retain mounted NVFP4 PfxSlab zero-copy");
    }
    {
        const int32_t tok = most_likely(eng->logits(), eng->n_vocab());
        float prob = 0.0f;
        const int32_t g0 = eng->draft(tok, 0, &prob);
        const int32_t win[2] = {tok, g0};
        eng->window(win, 2);
        eng->keep(2);
    }

    // 4) Capture cross-boundary save_rows(240, 32) straddling prefix [240..256) + suffix [256..272)
    //    while CoW is mounted, plus split halves for step 6 (verified byte-exact against contiguous save_rows after materialization).
    const size_t rb = eng->row_bytes();
    std::vector<uint8_t> straddle(size_t(32) * rb, 0xEE);
    std::vector<uint8_t> pfx_tail(size_t(16) * rb, 0xDD);
    std::vector<uint8_t> sfx_head(size_t(16) * rb, 0xDD);
    eng->save_rows(240, 32, straddle.data());
    eng->save_rows(240, 16, pfx_tail.data());
    eng->save_rows(256, 16, sfx_head.data());

    // 5) Zero-copy park via leave() + copy_seq(0, 1) + adopt() on seq 0 -> PfxSlab stays shared!
    const uint64_t lin = convs.current_lineage();
    eng->copy_seq(0, 1);
    convs.leave();
    eng->bind(1);
    require(eng->kv_cow_bound_id() == sid && eng->kv_cow_bound_len() == 256,
            "Suite 2: seq 1 must hold shared PfxSlab after copy_seq + leave()");
    eng->bind(0);
    convs.adopt(p2, lin, (int64_t) p2.size());
    require(eng->kv_cow_bound_id() == sid, "Suite 2: adopt() must preserve mounted PfxSlab");

    // 6) load_rows above pfx_len keeps CoW mounted; load_rows below pfx_len materializes without mutating slab!
    eng->load_rows(sfx_head.data(), 256, 16, 256, 16);
    require(eng->kv_cow_bound_id() == sid && eng->kv_cow_bound_len() == 256,
            "Suite 2: load_rows >= pfx_len must keep PfxSlab mounted");
    eng->load_rows(pfx_tail.data(), 240, 16, 240, 16);
    require(eng->kv_cow_bound_id() == 0 && eng->kv_cow_bound_len() == 0,
            "Suite 2: load_rows < pfx_len must materialize private contiguous buffers");
    // Reload suffix rows [256..272) onto materialized seq 0 and verify 2-segment CoW save_rows(240, 32)
    // matches contiguous single-buffer save_rows(240, 32) byte-for-byte!
    eng->load_rows(sfx_head.data(), 256, 16, 256, 16);
    std::vector<uint8_t> straddle_contig(size_t(32) * rb, 0xAA);
    eng->save_rows(240, 32, straddle_contig.data());
    require(straddle == straddle_contig,
            "Suite 2: cross-boundary CoW save_rows(240, 32) must match contiguous save_rows(240, 32) byte-for-byte");
    // Shared PfxSlab on seq 1 must still be intact!
    eng->bind(1);
    std::vector<uint8_t> check_pfx(size_t(16) * rb, 0);
    eng->save_rows(240, 16, check_pfx.data());
    require(check_pfx == pfx_tail, "Suite 2: materializing seq 0 must not corrupt shared PfxSlab on seq 1");

    // 7) Eviction + drop_all + release_kv across all sequences -> 0 leaked PfxSlab bytes!
    (void) convs.evict_for_kv_growth(size_t(1) << 30);
    convs.drop_all();
    for (int s = 0; s < 4; ++s) {
        eng->bind(s);
        eng->reset();
        eng->release_kv();
    }
    require(eng->kv_cow_total_prefix_bytes() == 0 && !eng->has_kv_cow_prefix(sid),
            "Suite 2: evict + drop_all + release_kv must release all PfxSlabs with 0 leaked bytes");
}

void run_suite3_child(const std::string& model_path) {
    Options o = make_qwen4_opts(model_path, /*max_ctx=*/1024, /*batch=*/2,
                                /*graphs=*/false, /*draft=*/false, /*batch_mtp=*/false);
    auto eng = Engine::open(o);
    require(!eng->supports_kv_cow_prefix(), "Suite 3: default-OFF / COW=0 must disable supports_kv_cow_prefix()");
    require(eng->kv_cow_idx_block() == 0, "Suite 3: default-OFF / COW=0 must return kv_cow_idx_block == 0");
    eng->bind(0);
    auto prompt = make_tokens(256, 19);
    eval_chunked(*eng, prompt, false);
    require(eng->capture_kv_cow_prefix(256, 256, nullptr) == 0,
            "Suite 3: capture_kv_cow_prefix must return 0 when disabled");
    eng->copy_seq(0, 1);
    eng->bind(1);
    require(eng->kv_cow_bound_id() == 0 && eng->kv_cow_bound_len() == 0,
            "Suite 3: physical copy_seq must keep kv_cow_bound_id == 0");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "--child-suite1") == 0) {
            require_fatal(argc == 11, "bad --child-suite1 args");
            const ParityRunResult r = run_suite1_workload(
                argv[2], std::atoi(argv[4]), std::atoi(argv[5]),
                std::atoi(argv[6]) != 0, std::atoi(argv[7]) != 0,
                std::atoi(argv[8]) != 0, std::atoi(argv[9]) != 0,
                std::atoi(argv[10]));
            write_result_file(argv[3], r);
            return g_failures == 0 ? 0 : 1;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--child-suite2") == 0) {
            require_fatal(argc == 3, "bad --child-suite2 args");
            run_suite2_child(argv[2]);
            return g_failures == 0 ? 0 : 1;
        }
        if (argc >= 2 && std::strcmp(argv[1], "--child-suite3") == 0) {
            require_fatal(argc == 3, "bad --child-suite3 args");
            run_suite3_child(argv[2]);
            return g_failures == 0 ? 0 : 1;
        }

        const std::string pid = std::to_string(getpid());
        TempFile f256("/tmp/strata_qwen4_nv4_cow_hd256_" + pid + ".gguf");
        TempFile f64("/tmp/strata_qwen4_nv4_cow_hd64_" + pid + ".gguf");
        write_synthetic_qwen4_gguf(f256.path, /*head_dim=*/256, /*n_kv=*/1);
        write_synthetic_qwen4_gguf(f64.path, /*head_dim=*/64, /*n_kv=*/1);

        run_suite1(argv[0], f256.path, f64.path);

        std::printf("[Suite 2] Unified Engine + Conversations NVFP4 CoW lifecycle...\n");
        require(spawn_self_with_env(argv[0], {"--child-suite2", f256.path}, "1") == 0,
                "Suite 2 Conversations NVFP4 CoW child failed");

        std::printf("[Suite 3] Default-OFF (unset) and explicit STRATA_METAL_KV_COW=0 rollback...\n");
        require(spawn_self_with_env(argv[0], {"--child-suite3", f256.path}, nullptr) == 0,
                "Suite 3 default-OFF child failed");
        require(spawn_self_with_env(argv[0], {"--child-suite3", f256.path}, "0") == 0,
                "Suite 3 explicit COW=0 child failed");

        if (g_failures > 0) {
            std::fprintf(stderr, "qwen4_nvfp4_cow_test FAILED (%d failures)\n", g_failures);
            return 1;
        }
        std::printf("qwen4_nvfp4_cow_test PASSED (all 3 suites)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
        return 1;
    }
}
