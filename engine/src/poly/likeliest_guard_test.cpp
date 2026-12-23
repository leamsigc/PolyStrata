// src/poly/likeliest_guard_test.cpp - GPU likeliest()/likeliest_rows() and Engine::picked() non-finite guard tests.
// Verifies that:
//   1. GPU likeliest() and likeliest_rows() return prob > 0 (and exact lowest-id finite argmax) on all-finite and
//      partial-NaN rows, and prob == 0.0f on partial-+Inf, all-NaN, all-+Inf, and all--Inf rows.
//   2. Engine::picked(i) accepts valid prob > 0 GPU picks, fails fast with NonFiniteLogitsError (and increments
//      collapse_aborts) on prob <= 0 / NaN / +Inf (including GPU outputs from corrupt rows), and delegates cleanly
//      to guarded CPU most_likely() when picks_ is false.
#include "engine.hpp"
#include "sampler.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::poly;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "likeliest_guard_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t n) { ck(cudaMalloc(&p, n ? n : 1), "cudaMalloc"); }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <typename T> T* as() { return static_cast<T*>(p); }
};

class PickTestEngine final : public Engine {
public:
    ~PickTestEngine() override {
        h_picks_ = nullptr;
        h_wlogits_ = nullptr;
        wlogits_host_ = nullptr;
        picks_ = false;
    }

    void bind_picks(Likeliest* picks, int n_vocab) {
        picks_ = true;
        h_picks_ = picks;
        n_vocab_ = n_vocab;
    }

    void bind_host_logits(const float* logits, int n_vocab) {
        picks_ = false;
        h_picks_ = nullptr;
        wlogits_host_ = logits;
        n_vocab_ = n_vocab;
    }

protected:
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override {}
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

template <typename Fn>
void expect_nonfinite_abort(Fn&& fn, const char* msg) {
    const uint64_t before = nonfinite_logit_stats().collapse_aborts;
    bool threw = false;
    try {
        fn();
    } catch (const NonFiniteLogitsError& e) {
        threw = (e.what() != nullptr && e.what()[0] != '\0');
    }
    check(threw, msg);
    check(nonfinite_logit_stats().collapse_aborts == before + 1, msg);
}

void test_gpu_likeliest_and_picked() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float flt_min_val = -std::numeric_limits<float>::max();

    constexpr int kVocab = 4099;  // non-multiple of 4 to exercise both float4 vectorized loop and scalar tail
    constexpr int kRows = 10;
    std::vector<float> host_logits(static_cast<size_t>(kRows) * kVocab, -5.0f);
    auto row_ptr = [&](int r) { return host_logits.data() + static_cast<size_t>(r) * kVocab; };

    // Row 0: all-finite with exact tie -> lowest id 2719 must win, prob > 0
    row_ptr(0)[2719] = 9.5f;
    row_ptr(0)[3500] = 9.5f;

    // Row 1: partial-NaN (head, middle, same aligned float4 group as winner: 1028=v.x NaN + 1029=v.y winner, tail)
    row_ptr(1)[0] = qnan;
    row_ptr(1)[1] = qnan;
    row_ptr(1)[512] = qnan;
    row_ptr(1)[1028] = qnan;    // v.x in aligned float4 [1028..1031]
    row_ptr(1)[1029] = 8.25f;   // v.y in same float4 -> must win with prob > 0
    row_ptr(1)[kVocab - 1] = qnan;

    // Row 2: partial-+Inf -> m == +Inf, sum == 0 -> prob == 0.0f
    row_ptr(2)[777] = pinf;
    row_ptr(2)[100] = 6.0f;

    // Row 3: all-NaN -> prob == 0.0f
    std::fill_n(row_ptr(3), kVocab, qnan);

    // Row 4: all-+Inf -> prob == 0.0f
    std::fill_n(row_ptr(4), kVocab, pinf);

    // Row 5: all--Inf -> prob == 0.0f
    std::fill_n(row_ptr(5), kVocab, ninf);

    // Row 6: extreme negative finite m = -1e30f (where float32 m - 20.0f == m!) with tie -> lowest id 1234, prob > 0
    std::fill_n(row_ptr(6), kVocab, -2.0e30f);
    row_ptr(6)[1234] = -1.0e30f;
    row_ptr(6)[2345] = -1.0e30f;

    // Row 7: extreme positive finite m = +1e30f (where float32 m - 20.0f == m!) -> token 3001, prob > 0
    std::fill_n(row_ptr(7), kVocab, -1.0e30f);
    row_ptr(7)[3001] = 1.0e30f;

    // Row 8: extreme -FLT_MAX uniform row -> token 0, prob > 0
    std::fill_n(row_ptr(8), kVocab, flt_min_val);

    // Row 9: flat uniform 0.0f row -> token 0, prob > 0
    std::fill_n(row_ptr(9), kVocab, 0.0f);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    DevBuf d_logits(host_logits.size() * sizeof(float));
    DevBuf d_picks(static_cast<size_t>(kRows) * sizeof(Likeliest));
    DevBuf d_one(sizeof(Likeliest));
    ck(cudaMemcpyAsync(d_logits.p, host_logits.data(), host_logits.size() * sizeof(float), cudaMemcpyHostToDevice, st),
       "upload logits");

    // 1. Batched likeliest_rows() over all 10 rows (strictly stream-ordered on non-blocking st)
    likeliest_rows(d_logits.as<float>(), kVocab, kRows, d_picks.as<Likeliest>(), st);
    ck(cudaGetLastError(), "likeliest_rows launch");

    std::vector<Likeliest> picks(kRows);
    ck(cudaMemcpyAsync(picks.data(), d_picks.p, picks.size() * sizeof(Likeliest), cudaMemcpyDeviceToHost, st),
       "download likeliest_rows");
    ck(cudaStreamSynchronize(st), "likeliest_rows sync");

    check(picks[0].token == 2719 && picks[0].prob > 0.0f && std::isfinite(picks[0].prob),
          "likeliest_rows row 0 (all-finite) picks lowest tie 2719 with prob > 0");
    check(picks[1].token == 1029 && picks[1].prob > 0.0f && std::isfinite(picks[1].prob),
          "likeliest_rows row 1 (partial-NaN incl. same float4 v.x=NaN,v.y=win) picks 1029 with prob > 0");
    check(picks[2].prob == 0.0f, "likeliest_rows row 2 (partial-+Inf) reports prob == 0.0f");
    check(picks[3].prob == 0.0f, "likeliest_rows row 3 (all-NaN) reports prob == 0.0f");
    check(picks[4].prob == 0.0f, "likeliest_rows row 4 (all-+Inf) reports prob == 0.0f");
    check(picks[5].prob == 0.0f, "likeliest_rows row 5 (all--Inf) reports prob == 0.0f");
    check(picks[6].token == 1234 && picks[6].prob > 0.0f && std::isfinite(picks[6].prob),
          "likeliest_rows row 6 (extreme -1e30f tie) picks lowest 1234 with prob > 0");
    check(picks[7].token == 3001 && picks[7].prob > 0.0f && std::isfinite(picks[7].prob),
          "likeliest_rows row 7 (extreme +1e30f) picks 3001 with prob > 0");
    check(picks[8].token == 0 && picks[8].prob > 0.0f && std::isfinite(picks[8].prob),
          "likeliest_rows row 8 (extreme -FLT_MAX) picks 0 with prob > 0");
    check(picks[9].token == 0 && picks[9].prob > 0.0f && std::isfinite(picks[9].prob),
          "likeliest_rows row 9 (flat 0.0f) picks 0 with prob > 0");

    // 2. Single-row likeliest() parity for every row
    for (int r = 0; r < kRows; ++r) {
        likeliest(d_logits.as<float>() + static_cast<size_t>(r) * kVocab, kVocab, d_one.as<Likeliest>(), st);
        ck(cudaGetLastError(), "likeliest launch");
        Likeliest single{};
        ck(cudaMemcpyAsync(&single, d_one.p, sizeof(Likeliest), cudaMemcpyDeviceToHost, st), "download likeliest");
        ck(cudaStreamSynchronize(st), "likeliest sync");
        check(single.token == picks[static_cast<size_t>(r)].token, "likeliest() token matches likeliest_rows()");
        const bool expect_valid = (r <= 1 || r >= 6);
        if (expect_valid) {
            check(single.prob > 0.0f && std::isfinite(single.prob), "likeliest() finite/partial-NaN/extreme has prob > 0");
        } else {
            check(single.prob == 0.0f, "likeliest() non-finite/all--Inf row has prob == 0.0f");
        }
    }

    ck(cudaStreamDestroy(st), "cudaStreamDestroy");

    // 3. End-to-end Engine::picked(i) on GPU likeliest_rows() output
    reset_nonfinite_logit_stats();
    PickTestEngine eng;
    eng.bind_picks(picks.data(), kVocab);
    check(eng.picked(0) == 2719, "Engine::picked(0) returns finite GPU pick");
    check(eng.picked(1) == 1029, "Engine::picked(1) returns partial-NaN GPU pick");
    check(eng.picked(6) == 1234, "Engine::picked(6) succeeds on extreme -1e30f GPU pick");
    check(eng.picked(7) == 3001, "Engine::picked(7) succeeds on extreme +1e30f GPU pick");
    check(eng.picked(8) == 0, "Engine::picked(8) succeeds on extreme -FLT_MAX GPU pick");
    check(eng.picked(9) == 0, "Engine::picked(9) succeeds on flat 0.0f GPU pick");
    check(nonfinite_logit_stats().collapse_aborts == 0, "valid GPU picks do not increment collapse_aborts");
    expect_nonfinite_abort([&] { (void) eng.picked(2); }, "Engine::picked(2) aborts on partial-+Inf prob==0");
    expect_nonfinite_abort([&] { (void) eng.picked(3); }, "Engine::picked(3) aborts on all-NaN prob==0");
    expect_nonfinite_abort([&] { (void) eng.picked(4); }, "Engine::picked(4) aborts on all-+Inf prob==0");
    expect_nonfinite_abort([&] { (void) eng.picked(5); }, "Engine::picked(5) aborts on all--Inf prob==0");

    // 4. Direct synthetic Engine::picked(i) guard edge cases (valid, 0.0f, -0.1f, NaN, +Inf)
    std::vector<Likeliest> synth = {
        {42, 0.75f},
        {7, 0.0f},
        {7, -0.1f},
        {7, qnan},
        {7, pinf},
    };
    eng.bind_picks(synth.data(), kVocab);
    check(eng.picked(0) == 42, "Engine::picked returns token on valid prob > 0");
    expect_nonfinite_abort([&] { (void) eng.picked(1); }, "Engine::picked throws on prob == 0.0f");
    expect_nonfinite_abort([&] { (void) eng.picked(2); }, "Engine::picked throws on prob == -0.1f");
    expect_nonfinite_abort([&] { (void) eng.picked(3); }, "Engine::picked throws on prob == NaN");
    expect_nonfinite_abort([&] { (void) eng.picked(4); }, "Engine::picked throws on prob == +Inf");

    // 5. Engine::picked(i) host-logits fallback path (picks_ == false -> most_likely())
    eng.bind_host_logits(host_logits.data(), kVocab);
    check(eng.picked(0) == 2719, "Engine::picked host fallback picks finite winner");
    check(eng.picked(1) == 1029, "Engine::picked host fallback skips partial NaN");
    check(eng.picked(2) == 100, "Engine::picked host fallback excludes partial +Inf and picks finite 100");
    expect_nonfinite_abort([&] { (void) eng.picked(3); }, "Engine::picked host fallback throws on all-NaN");
    expect_nonfinite_abort([&] { (void) eng.picked(4); }, "Engine::picked host fallback throws on all-+Inf");
    check(eng.picked(5) == 0, "Engine::picked host fallback preserves legacy 0 on all--Inf");
    check(eng.picked(6) == 1234, "Engine::picked host fallback picks extreme -1e30f tie");
    check(eng.picked(7) == 3001, "Engine::picked host fallback picks extreme +1e30f");
    check(eng.picked(8) == 0, "Engine::picked host fallback picks extreme -FLT_MAX");
    check(eng.picked(9) == 0, "Engine::picked host fallback picks flat 0.0f");

    std::printf("[PASS] test_gpu_likeliest_and_picked\n");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("no GPU device; skipping poly_likeliest_guard_test\n");
        return 77;
    }
    set_nonfinite_logit_warnings(false);
    try {
        test_gpu_likeliest_and_picked();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "likeliest_guard_test unhandled exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", g_fail == 0 ? "poly_likeliest_guard_test: ALL PASSED" : "poly_likeliest_guard_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
