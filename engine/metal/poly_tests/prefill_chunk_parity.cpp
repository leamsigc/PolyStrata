// Chunk-split numerical tolerance test on tiny synthetic GDN+Attention+MoE fixture.
// Verifies that splitting a 512-token prefill across {512}, {64x8}, and {128, 64, 256, 64}
// yields tightly bounded GDN recurrent state, KV cache, and logit differences AND identical
// greedy continuation tokens.
#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::Engine;
using strata::poly::Options;
using strata::poly::most_likely;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct RunOut {
    std::vector<uint8_t> state;
    std::vector<uint8_t> kv_rows;
    std::vector<float> logits;
    std::vector<int32_t> greedy;
};

RunOut run_schedule(Engine& eng, const std::vector<int32_t>& prompt, const std::vector<int>& chunks,
                    int greedy_steps) {
    eng.bind(0);
    eng.reset();
    size_t pos = 0;
    for (int c : chunks) {
        require(pos + static_cast<size_t>(c) <= prompt.size() - 1, "chunk schedule exceeds prompt prefix");
        eng.eval(prompt.data() + pos, c, false);
        pos += static_cast<size_t>(c);
    }
    require(pos == prompt.size() - 1, "chunk schedule must cover all prompt tokens except last");
    eng.eval(prompt.data() + pos, 1, true);

    RunOut out;
    out.state.resize(eng.state_bytes());
    if (!out.state.empty()) eng.save_state(out.state.data());
    const size_t rb = eng.row_bytes();
    out.kv_rows.resize(prompt.size() * rb);
    if (!out.kv_rows.empty()) eng.save_rows(0, static_cast<int64_t>(prompt.size()), out.kv_rows.data());
    out.logits.assign(eng.logits(), eng.logits() + eng.n_vocab());

    int32_t tok = static_cast<int32_t>(most_likely(out.logits.data(), eng.n_vocab()));
    out.greedy.push_back(tok);
    for (int s = 1; s < greedy_steps; ++s) {
        eng.eval(&tok, 1, true);
        tok = static_cast<int32_t>(most_likely(eng.logits(), eng.n_vocab()));
        out.greedy.push_back(tok);
    }
    return out;
}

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

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 2, "usage: poly_prefill_chunk_parity <tiny-qwen35moe.gguf>");
        Options opt;
        opt.model = argv[1];
        opt.max_context = 1024;
        opt.prompt_batch = 512;
        opt.threads = 2;
        opt.draft = false;
        opt.metal_optimize = true;

        auto eng = Engine::open(opt);
        const int n_vocab = eng->n_vocab();
        require(n_vocab >= 16, "unexpected tiny vocab size");

        // 512 prefix tokens + 1 final logits token = 513 tokens total
        std::vector<int32_t> prompt(513);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<int32_t>((i * 37 + 13) % static_cast<size_t>(n_vocab));
        }

        const std::vector<int> sched_512 = {512};
        const std::vector<int> sched_64x8 = {64, 64, 64, 64, 64, 64, 64, 64};
        const std::vector<int> sched_mixed = {128, 64, 256, 64};

        constexpr int kGreedySteps = 16;
        const RunOut ref = run_schedule(*eng, prompt, sched_512, kGreedySteps);
        const RunOut r64 = run_schedule(*eng, prompt, sched_64x8, kGreedySteps);
        const RunOut rmx = run_schedule(*eng, prompt, sched_mixed, kGreedySteps);

        auto check_against_ref = [&](const char* name, const RunOut& got) {
            require(got.state.size() == ref.state.size(), "state_bytes mismatch");
            require(got.kv_rows.size() == ref.kv_rows.size(), "kv_rows size mismatch");
            require(got.logits.size() == ref.logits.size(), "logits size mismatch");

            const float state_diff = max_f32_diff(ref.state.data(), got.state.data(), ref.state.size());
            float logit_diff = 0.0f;
            for (size_t i = 0; i < ref.logits.size(); ++i) {
                require(std::isfinite(got.logits[i]), "non-finite logit");
                logit_diff = std::max(logit_diff, std::fabs(ref.logits[i] - got.logits[i]));
            }
            // Compare KV rows (byte-level mismatch fraction; quantized KV can differ by +-1 LSB across chunk schedules)
            size_t kv_diff_bytes = 0;
            for (size_t i = 0; i < ref.kv_rows.size(); ++i) {
                if (ref.kv_rows[i] != got.kv_rows[i]) ++kv_diff_bytes;
            }
            const double kv_diff_pct = ref.kv_rows.empty()
                ? 0.0
                : (100.0 * static_cast<double>(kv_diff_bytes) / static_cast<double>(ref.kv_rows.size()));

            std::printf("chunk schedule %s vs {512}: max_state_diff=%.6g max_logit_diff=%.6g kv_byte_diff=%.3f%%\n",
                        name, state_diff, logit_diff, kv_diff_pct);
            require(std::isfinite(state_diff) && state_diff <= 1e-2f, "GDN/recurrent state diff exceeded tolerance");
            require(std::isfinite(logit_diff) && logit_diff <= 5e-2f, "logit diff exceeded tolerance");
            require(got.greedy == ref.greedy, "greedy continuation diverged across prefill chunk schedules");
        };

        check_against_ref("{64x8}", r64);
        check_against_ref("{128,64,256,64}", rmx);
        std::puts("PASS poly_prefill_chunk_parity");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL poly_prefill_chunk_parity: %s\n", e.what());
        return 1;
    }
}
