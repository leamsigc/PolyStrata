// Regression test for the Engine::run() -> draft_input() host staging buffer (h_r_) data race.
// Verifies on tiny-qwen35moe.gguf (GDN recurrent layer + embedded MTP draft block) with
// STRATA_METAL_GPU_EMBED=0 (forcing the h_r_ -> r_ staging copy in Engine::run()):
//   1. window(w, 8) -> keep(4) (from = 3 < 4 replay), window(w, 5) -> keep(4), and
//      window(w, 8) -> keep(7) (from = 5 < 7 replay) match step-by-step AR eval() for
//      both graphs = false and graphs = true, with and without a preceding draft() call.
//   2. eval(tokens, n, /*want_logits=*/false) with embedded draft block matches
//      step-by-step eval(..., /*want_logits=*/true), both straight and after draft()
//      (where draft_rows() shifts the draft_input() write by first = 1).
#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::Engine;
using strata::poly::Options;
using strata::poly::most_likely;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Snapshot {
    std::vector<uint8_t> state;
    std::vector<std::vector<float>> logits;
    std::vector<int32_t> picks;
    int32_t draft_tok = -1;
};

float max_f32_diff(const uint8_t* a, const uint8_t* b, size_t nbytes) {
    float mx = 0.0f;
    const size_t nf = nbytes / sizeof(float);
    for (size_t i = 0; i < nf; ++i) {
        float fa = 0.f, fb = 0.f;
        std::memcpy(&fa, a + i * sizeof(float), sizeof(float));
        std::memcpy(&fb, b + i * sizeof(float), sizeof(float));
        if (!std::isfinite(fa) || !std::isfinite(fb)) return INFINITY;
        mx = std::max(mx, std::fabs(fa - fb));
    }
    return mx;
}

Snapshot capture_after_probes(Engine& eng, const std::vector<int32_t>& probes) {
    Snapshot out;
    out.state.resize(eng.state_bytes());
    if (!out.state.empty()) eng.save_state(out.state.data());
    for (int32_t tok : probes) {
        eng.eval(&tok, 1, true);
        std::vector<float> lg(eng.logits(), eng.logits() + eng.n_vocab());
        out.picks.push_back(static_cast<int32_t>(most_likely(lg.data(), eng.n_vocab())));
        out.logits.push_back(std::move(lg));
    }
    float prob = 0.0f;
    out.draft_tok = eng.draft(out.picks.back(), 0, &prob);
    return out;
}

Snapshot run_ar_reference(Engine& eng, const std::vector<int32_t>& prefix, const std::vector<int32_t>& body,
                          const std::vector<int32_t>& probes) {
    eng.bind(0);
    eng.reset();
    eng.eval(prefix.data(), static_cast<int>(prefix.size()), true);
    for (int32_t tok : body) {
        eng.eval(&tok, 1, true);
    }
    return capture_after_probes(eng, probes);
}

int g_failed = 0;

void check_parity(const std::string& label, const Snapshot& ref, const Snapshot& got, float max_logit_tol,
                  float max_state_tol) {
    require(got.state.size() == ref.state.size(), label + ": state size mismatch");
    require(got.logits.size() == ref.logits.size(), label + ": probe count mismatch");
    const float state_diff = max_f32_diff(ref.state.data(), got.state.data(), ref.state.size());
    float logit_diff = 0.0f;
    for (size_t p = 0; p < ref.logits.size(); ++p) {
        require(got.logits[p].size() == ref.logits[p].size(), label + ": vocab size mismatch");
        for (size_t i = 0; i < ref.logits[p].size(); ++i) {
            require(std::isfinite(ref.logits[p][i]) && std::isfinite(got.logits[p][i]), label + ": non-finite logit");
            logit_diff = std::max(logit_diff, std::fabs(ref.logits[p][i] - got.logits[p][i]));
        }
    }
    const bool ok = std::isfinite(state_diff) && state_diff <= max_state_tol &&
                    std::isfinite(logit_diff) && logit_diff <= max_logit_tol &&
                    got.picks == ref.picks && got.draft_tok == ref.draft_tok;
    std::printf("%s %-46s max_state_diff=%.6g max_logit_diff=%.6g picks_eq=%d draft_eq=%d\n",
                ok ? "PASS" : "FAIL", label.c_str(), state_diff, logit_diff,
                got.picks == ref.picks ? 1 : 0, got.draft_tok == ref.draft_tok ? 1 : 0);
    if (!ok) ++g_failed;
}

void test_window_keep_case(Engine& eng, const std::string& tag, int win_len, int keep_len, int rounds,
                           bool prime_draft, const std::vector<int32_t>& prefix, const std::vector<int32_t>& probes) {
    const int nv = eng.n_vocab();
    std::vector<int32_t> body;
    std::vector<std::vector<int32_t>> windows;
    windows.reserve(static_cast<size_t>(rounds));
    for (int r = 0; r < rounds; ++r) {
        std::vector<int32_t> w(static_cast<size_t>(win_len));
        // Distinct token ids within each window so w[0]/w[1] != w[3] != w[5].
        for (int i = 0; i < win_len; ++i) {
            w[static_cast<size_t>(i)] = static_cast<int32_t>((r * 29 + i * 17 + 7) % nv);
        }
        for (int i = 0; i < keep_len; ++i) body.push_back(w[static_cast<size_t>(i)]);
        windows.push_back(std::move(w));
    }

    const Snapshot ref = run_ar_reference(eng, prefix, body, probes);

    eng.bind(0);
    eng.reset();
    eng.eval(prefix.data(), static_cast<int>(prefix.size()), true);
    for (int r = 0; r < rounds; ++r) {
        if (prime_draft) {
            float prob = 0.0f;
            (void) eng.draft(windows[static_cast<size_t>(r)][0], 0, &prob);
        }
        eng.window(windows[static_cast<size_t>(r)].data(), win_len);
        eng.keep(keep_len);
    }
    const Snapshot got = capture_after_probes(eng, probes);
    check_parity(tag, ref, got, 5e-3f, 1e-3f);
}

void test_eval_no_logits_case(Engine& eng, const std::string& tag, int chunk_len, int rounds, bool prime_draft,
                              const std::vector<int32_t>& prefix, const std::vector<int32_t>& probes) {
    const int nv = eng.n_vocab();
    std::vector<int32_t> body;
    std::vector<std::vector<int32_t>> chunks;
    chunks.reserve(static_cast<size_t>(rounds));
    for (int r = 0; r < rounds; ++r) {
        std::vector<int32_t> c(static_cast<size_t>(chunk_len));
        for (int i = 0; i < chunk_len; ++i) {
            c[static_cast<size_t>(i)] = static_cast<int32_t>((r * 31 + i * 19 + 11) % nv);
        }
        body.insert(body.end(), c.begin(), c.end());
        chunks.push_back(std::move(c));
    }

    const Snapshot ref = run_ar_reference(eng, prefix, body, probes);

    eng.bind(0);
    eng.reset();
    eng.eval(prefix.data(), static_cast<int>(prefix.size()), true);
    for (int r = 0; r < rounds; ++r) {
        if (prime_draft) {
            float prob = 0.0f;
            (void) eng.draft(chunks[static_cast<size_t>(r)][0], 0, &prob);
        }
        eng.eval(chunks[static_cast<size_t>(r)].data(), chunk_len, /*want_logits=*/false);
    }
    const Snapshot got = capture_after_probes(eng, probes);
    check_parity(tag, ref, got, 5e-3f, 1e-3f);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2, "usage: poly_keep_replay_hr_test <tiny-qwen35moe.gguf>");
        // Force the pinned host staging path (h_r_ -> r_) in Engine::run() on all Apple Silicon GPUs.
        setenv("STRATA_METAL_GPU_EMBED", "0", 1);

        const std::vector<int32_t> prefix = {3, 19, 41, 73};
        const std::vector<int32_t> probes = {5, 27, 61, 103};

        for (bool graphs : {false, true}) {
            Options opt;
            opt.model = argv[1];
            opt.max_context = 256;
            opt.prompt_batch = 64;
            opt.window = 8;
            opt.threads = 2;
            opt.draft = true;
            opt.graphs = graphs;
            opt.metal_optimize = true;

            auto eng = Engine::open(opt);
            require(eng->drafts(), "expected tiny-qwen35moe fixture to enable embedded draft block");
            require(eng->state_bytes() > 0, "expected tiny-qwen35moe fixture to have GDN recurrent state");

            const std::string g = graphs ? "graphs=1" : "graphs=0";
            for (bool prime : {false, true}) {
                const std::string p = prime ? "prime=1" : "prime=0";
                test_window_keep_case(*eng, g + " " + p + " win8->keep4", 8, 4, 3, prime, prefix, probes);
                test_window_keep_case(*eng, g + " " + p + " win5->keep4", 5, 4, 3, prime, prefix, probes);
                test_window_keep_case(*eng, g + " " + p + " win8->keep7", 8, 7, 2, prime, prefix, probes);
                test_eval_no_logits_case(*eng, g + " " + p + " eval(n=4,no_logits)", 4, 3, prime, prefix, probes);
            }
        }

        if (g_failed > 0) {
            std::fprintf(stderr, "FAIL poly_keep_replay_hr_test: %d case(s) failed\n", g_failed);
            return 1;
        }
        std::puts("PASS poly_keep_replay_hr_test");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL poly_keep_replay_hr_test: %s\n", e.what());
        return 1;
    }
}
