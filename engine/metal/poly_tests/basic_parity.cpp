#include "strata/poly/kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>
namespace g = strata::gpu;
namespace p = strata::poly;
void ck(g::Error e) { if(e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
struct Dev {
    void* ptr;
    explicit Dev(size_t n) { ck(g::malloc_device_raw(&ptr, n)); }
    ~Dev() { g::free_device(ptr); }
    float* f() { return static_cast<float*>(ptr); }
    int32_t* i32() { return static_cast<int32_t*>(ptr); }
    uint32_t* u32() { return static_cast<uint32_t*>(ptr); }
    void put(const void* x,size_t n) { ck(g::memcpy_sync(ptr,x,n,g::kHostToDevice)); }
    std::vector<float> read(size_t n) { std::vector<float> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<int32_t> read_i32(size_t n) { std::vector<int32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
    std::vector<uint32_t> read_u32(size_t n) { std::vector<uint32_t> v(n); ck(g::memcpy_sync(v.data(),ptr,n*4,g::kDeviceToHost)); return v; }
};
bool near(float a, double b) { return std::isfinite(a) && std::abs(a-b) <= 3e-5 * (1+std::abs(b)); }

// Exact CPU reference matching Engine::route_cached() for gate == 4 (kGateSoftmaxLogitAdd):
// Top-K selected by `logits * in_scale + bias` (lower expert index wins ties), final weights are softmax over ONLY
// the chosen `n_used` unbiased scaled logits `exp(raw[id_k] - mx_chosen) / sum`, then optional norm / escale / w_scale.
static void cpu_route_gate4(const float* logits, int n_expert, int n_used, int rows, float in_scale,
                            const float* bias, const float* escale, bool norm, float w_scale,
                            std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
    for (int r = 0; r < rows; ++r) {
        const float* lg = logits + size_t(r) * size_t(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            raw[size_t(e)] = lg[e] * in_scale;
            pick[size_t(e)] = raw[size_t(e)] + (bias ? bias[e] : 0.0f);
        }
        int32_t* rid = ids.data() + size_t(r) * size_t(n_used);
        float* rw = w.data() + size_t(r) * size_t(n_used);
        for (int k = 0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e) {
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            }
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        float mx = raw[size_t(rid[0])];
        for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            rw[k] = std::exp(raw[size_t(rid[k])] - mx);
            sum += rw[k];
        }
        for (int k = 0; k < n_used; ++k) {
            if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
            if (escale) rw[k] *= escale[rid[k]];
            if (w_scale != 0.0f) rw[k] *= w_scale;
        }
    }
}

static int check_route_gate4_case(g::Stream stream, const char* label, const std::vector<float>& logits,
                                  int n_expert, int n_used, int rows, float in_scale,
                                  const std::vector<float>* bias, const std::vector<float>* escale,
                                  bool norm, float w_scale) {
    Dev d_lg(logits.size() * sizeof(float));
    d_lg.put(logits.data(), logits.size() * sizeof(float));
    Dev d_bias(std::max<size_t>(1, bias ? bias->size() : 1) * sizeof(float));
    if (bias) d_bias.put(bias->data(), bias->size() * sizeof(float));
    Dev d_es(std::max<size_t>(1, escale ? escale->size() : 1) * sizeof(float));
    if (escale) d_es.put(escale->data(), escale->size() * sizeof(float));
    Dev d_ids(size_t(rows) * size_t(n_used) * sizeof(int32_t));
    Dev d_w(size_t(rows) * size_t(n_used) * sizeof(float));

    p::route_rows(d_lg.f(), n_expert, n_used, rows, p::kGateSoftmaxLogitAdd, in_scale,
                  bias ? d_bias.f() : nullptr, escale ? d_es.f() : nullptr, norm, w_scale,
                  d_ids.i32(), d_w.f(), stream);
    ck(g::stream_synchronize(stream));

    const auto gpu_ids = d_ids.read_i32(size_t(rows) * size_t(n_used));
    const auto gpu_w = d_w.read(size_t(rows) * size_t(n_used));
    std::vector<int32_t> ref_ids;
    std::vector<float> ref_w;
    cpu_route_gate4(logits.data(), n_expert, n_used, rows, in_scale,
                    bias ? bias->data() : nullptr, escale ? escale->data() : nullptr, norm, w_scale,
                    ref_ids, ref_w);

    int case_fails = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (gpu_ids[i] != ref_ids[i] || !near(gpu_w[i], ref_w[i])) {
            if (case_fails < 4) {
                std::fprintf(stderr, "route gate=4 mismatch [%s] idx=%zu: gpu=(%d, %.8g) ref=(%d, %.8g)\n",
                             label, i, gpu_ids[i], gpu_w[i], ref_ids[i], ref_w[i]);
            }
            ++case_fails;
        }
    }
    return case_fails;
}

static int test_route_gate4(g::Stream stream) {
    int fails = 0;
    // 1. Grid sweep: n_expert in {64, 128, 256}, n_used = 8, rows in {1, 2, 4, 8},
    //    cache_bias in {0.0, 0.5, 1.0, 8.0, 16.0} with partial cache (~35% cached).
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 4, 8}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r) {
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 131 + e * 17 + ne * 3);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.5 * std::sin(x * 0.23) + 2.25 * std::cos(x * 0.71) - 0.015 * double(e % 29));
                }
            }
            for (float cb : {0.0f, 0.5f, 1.0f, 8.0f, 16.0f}) {
                std::vector<float> bias(size_t(ne), 0.0f);
                for (int e = 0; e < ne; ++e) {
                    if ((e * 7 + 3) % 10 < 3) bias[size_t(e)] = cb;
                }
                fails += check_route_gate4_case(stream, "grid-partial", logits, ne, n_used, rows,
                                                1.0f, &bias, nullptr, true, 0.0f);
            }
            // Also verify bias == nullptr and 0-cached / all-cached match gate == 0 exactly!
            std::vector<float> zero_bias(size_t(ne), 0.0f);
            std::vector<float> all_bias(size_t(ne), 8.0f);
            fails += check_route_gate4_case(stream, "null-bias", logits, ne, n_used, rows,
                                            1.0f, nullptr, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "zero-cached", logits, ne, n_used, rows,
                                            1.0f, &zero_bias, nullptr, true, 0.0f);
            fails += check_route_gate4_case(stream, "all-cached", logits, ne, n_used, rows,
                                            1.0f, &all_bias, nullptr, true, 0.0f);

            // Compare gate=4 (0-cached and all-cached) directly against GPU gate=0 (unbiased softmax).
            Dev d_lg(logits.size() * sizeof(float)), d_all(all_bias.size() * sizeof(float));
            d_lg.put(logits.data(), logits.size() * sizeof(float));
            d_all.put(all_bias.data(), all_bias.size() * sizeof(float));
            Dev id0(size_t(rows) * n_used * 4), w0(size_t(rows) * n_used * 4);
            Dev id4(size_t(rows) * n_used * 4), w4(size_t(rows) * n_used * 4);
            p::route_rows(d_lg.f(), ne, n_used, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, id0.i32(), w0.f(), stream);
            p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_all.f(), nullptr, true, 0.0f,
                          id4.i32(), w4.f(), stream);
            ck(g::stream_synchronize(stream));
            const auto g_id0 = id0.read_i32(size_t(rows) * n_used), g_id4 = id4.read_i32(size_t(rows) * n_used);
            const auto g_w0 = w0.read(size_t(rows) * n_used), g_w4 = w4.read(size_t(rows) * n_used);
            for (size_t i = 0; i < g_id0.size(); ++i) {
                if (g_id0[i] != g_id4[i] || !near(g_w0[i], g_w4[i])) ++fails;
            }
        }
    }

    // 2. Extreme logit gaps (-120 vs +10) with cache_bias = 16.0 and huge bias = 150.0:
    //    Must never produce NaN or 0-sum underflow, and must match CPU route_cached().
    {
        const int ne = 256, n_used = 8, rows = 4;
        std::vector<float> logits(size_t(rows) * size_t(ne), -135.0f);
        std::vector<float> bias16(size_t(ne), 0.0f);
        std::vector<float> bias150(size_t(ne), 0.0f);
        for (int e = 0; e < 8; ++e) {
            const int id = 11 + e * 29;
            bias16[size_t(id)] = 16.0f;
            bias150[size_t(id)] = 150.0f;
        }
        // Row 0: cached experts at -120, uncached experts at +10 (cache_bias=16 selects uncached +10 + 7 cached;
        //        bias=150 selects ALL 8 cached -120 experts over +10, where global exp(-120-10) would underflow to 0!)
        for (int r = 0; r < rows; ++r) {
            float* lg = logits.data() + size_t(r) * size_t(ne);
            lg[3] = 10.0f;
            if (r == 1) { lg[7] = 10.0f; lg[9] = 9.5f; }
            for (int e = 0; e < 8; ++e) {
                const int id = 11 + e * 29;
                lg[id] = (r == 2) ? (-120.0f - 0.25f * float(e)) : -120.0f;
            }
            if (r == 3) {
                // Uncached experts at -105, cached at -120 -> with cache_bias=16, -120+16=-104 beats -105!
                for (int e = 0; e < ne; ++e) lg[e] = -105.0f;
                for (int e = 0; e < 8; ++e) lg[11 + e * 29] = -120.0f;
            }
        }
        fails += check_route_gate4_case(stream, "extreme-bias16", logits, ne, n_used, rows,
                                        1.0f, &bias16, nullptr, true, 0.0f);
        fails += check_route_gate4_case(stream, "extreme-bias150-all-low", logits, ne, n_used, rows,
                                        1.0f, &bias150, nullptr, true, 0.0f);
    }

    // 3. Exact tie-breaking: lower expert index MUST win on equal biased score (both equal raw logits and
    //    cross-boundary cached vs uncached exact ties where unbiased weights differ!).
    {
        const int ne = 128, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne), -5.0f);
        std::vector<float> bias(size_t(ne), 0.0f);
        // Row 0: 12 experts all have biased score == 3.0f, alternating cached (raw=2.0, bias=1.0) and uncached (raw=3.0, bias=0.0).
        const int tied[12] = {5, 19, 31, 32, 33, 63, 64, 65, 95, 96, 111, 127};
        for (int i = 0; i < 12; ++i) {
            const int e = tied[i];
            if ((i & 1) == 0) {
                logits[size_t(e)] = 2.0f;
                bias[size_t(e)] = 1.0f;
            } else {
                logits[size_t(e)] = 3.0f;
                bias[size_t(e)] = 0.0f;
            }
        }
        // Row 1: all 128 experts tied at biased score 0.0f (cached at -1.0f, uncached at 0.0f) -> experts 0..7 must win!
        for (int e = 0; e < ne; ++e) {
            logits[size_t(ne) + size_t(e)] = (bias[size_t(e)] > 0.0f) ? -1.0f : 0.0f;
        }
        fails += check_route_gate4_case(stream, "tie-break", logits, ne, n_used, rows,
                                        1.0f, &bias, nullptr, true, 0.0f);
    }

    // 4. Non-unit in_scale, escale, and w_scale with gate == 4.
    {
        const int ne = 64, n_used = 8, rows = 2;
        std::vector<float> logits(size_t(rows) * size_t(ne)), bias(size_t(ne), 0.0f), escale(static_cast<size_t>(ne));
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = float(std::sin(double(i) * 0.41) * 3.0);
        for (int e = 0; e < ne; ++e) {
            bias[size_t(e)] = (e % 3 == 0) ? 0.75f : 0.0f;
            escale[size_t(e)] = 0.5f + 0.02f * float(e);
        }
        fails += check_route_gate4_case(stream, "scaled", logits, ne, n_used, rows,
                                        0.5f, &bias, &escale, true, 2.5f);
    }

    // 5. Degenerate rows (all-NaN, all--inf, sparse finite) must never emit OOB ids or NaN weights.
    {
        const int ne = 64, n_used = 8, rows = 3;
        std::vector<float> logits(size_t(rows) * size_t(ne), -INFINITY);
        std::vector<float> bias(size_t(ne), 1.0f);
        for (int e = 0; e < ne; ++e) logits[size_t(e)] = NAN;
        // Row 2: only 3 finite logits, all negative -> their softmax weights must sum to 1 without pollution from empty slots.
        logits[2 * size_t(ne) + 5] = -10.0f;
        logits[2 * size_t(ne) + 17] = -11.0f;
        logits[2 * size_t(ne) + 42] = -10.0f;
        Dev d_lg(logits.size() * sizeof(float)), d_bias(bias.size() * sizeof(float));
        Dev d_ids(size_t(rows) * size_t(n_used) * sizeof(int32_t)), d_w(size_t(rows) * size_t(n_used) * sizeof(float));
        d_lg.put(logits.data(), logits.size() * sizeof(float));
        d_bias.put(bias.data(), bias.size() * sizeof(float));
        p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_bias.f(), nullptr, true, 0.0f,
                      d_ids.i32(), d_w.f(), stream);
        ck(g::stream_synchronize(stream));
        const auto ids = d_ids.read_i32(size_t(rows) * size_t(n_used));
        const auto w = d_w.read(size_t(rows) * size_t(n_used));
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= ne || !std::isfinite(w[i])) ++fails;
        }
        double sum2 = 0.0;
        for (int k = 0; k < n_used; ++k) sum2 += w[2 * size_t(n_used) + size_t(k)];
        if (!near(float(sum2), 1.0)) ++fails;
    }

    // 6. Inkling 2's sigmoid sum can be as small as its 1e-20 normalizer.
    {
        Dev d_lg(64 * 4), d_ids(8 * 4), d_w(8 * 4);
        const std::vector<float> logits(64, -48.f);
        d_lg.put(logits.data(), logits.size() * sizeof(float));
        p::route_rows(d_lg.f(), 64, 8, 1, 5, 1.f, nullptr, nullptr, true, 0.f, d_ids.i32(), d_w.f(), stream);
        ck(g::stream_synchronize(stream));
        const float prob = 1.f / (1.f + std::exp(48.f));
        for (float w : d_w.read(8))
            if (!near(w, prob / (8.f * prob + 1e-20f))) ++fails;

        for (int bad_gate : {-1, 6}) {
            bool threw = false;
            try {
                p::route_rows(d_lg.f(), 64, 8, 1, bad_gate, 1.0f, nullptr, nullptr, true, 0.0f,
                              d_ids.i32(), d_w.f(), stream);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            if (!threw) ++fails;
        }
    }
    return fails;
}

int test_route_pruning(g::Stream stream) {
    int fails = 0;
    const int n_expert = 64, n_used = 8, rows = 4;
    const float w_scale = 8.0f;

    // Test 1: Default byte-identical across gates 0..4
    for (int gate : {0, 1, 2, 3, 4}) {
        std::vector<float> logits((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(float(i) * 0.43f + float(gate)) * 2.5f;
        for (int e = 0; e < n_expert; ++e) {
            bias[e] = 0.05f * std::cos(float(e) * 0.31f);
            escale[e] = 0.8f + 0.01f * (e % 11);
        }
        Dev dl(logits.size() * 4), db(bias.size() * 4), de(escale.size() * 4);
        Dev di0((size_t) rows * n_used * 4), dw0((size_t) rows * n_used * 4);
        Dev di1((size_t) rows * n_used * 4), dw1((size_t) rows * n_used * 4);
        dl.put(logits.data(), logits.size() * 4);
        db.put(bias.data(), bias.size() * 4);
        de.put(escale.data(), escale.size() * 4);
        const float* pb = gate == 0 ? nullptr : db.f();
        const float* pe = gate == 0 ? de.f() : nullptr;
        const bool norm = gate != 3;
        const float ws = gate == 1 ? w_scale : 0.0f;
        p::route_rows(dl.f(), n_expert, n_used, rows, gate, 1.0f, pb, pe, norm, ws, di0.i32(), dw0.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, rows, gate, 1.0f, pb, pe, norm, ws, di1.i32(), dw1.f(), stream,
                      0, 0.0f, 2, false, nullptr);
        ck(g::stream_synchronize(stream));
        auto id0 = di0.read_i32((size_t) rows * n_used), id1 = di1.read_i32((size_t) rows * n_used);
        auto wt0 = dw0.read((size_t) rows * n_used), wt1 = dw1.read((size_t) rows * n_used);
        for (size_t i = 0; i < id0.size(); ++i) {
            if (id0[i] != id1[i] || std::memcmp(&wt0[i], &wt1[i], 4) != 0) ++fails;
        }
    }

    // Test 2A: Skewed logits with gpu_skip_weight = 0.10, gpu_skip_min = 2, tail_renorm = true/false + telemetry
    {
        // Construct 2 rows with clearly skewed sigmoid weights:
        // top 3 experts have large positive logits -> sigmoid ~0.95..0.99; remaining experts have logits ~ -4 -> sigmoid ~0.018
        // Sum of top 8 ~ 2.95 + 5*0.018 = 3.04 -> rel_0..2 ~ 0.32 >= 0.10, rel_3..7 ~ 0.006 < 0.10
        const int r2 = 2;
        std::vector<float> logits((size_t) r2 * n_expert, -4.0f);
        logits[3] = 4.5f;  logits[17] = 3.5f; logits[41] = 2.8f;
        logits[n_expert + 5] = 4.2f; logits[n_expert + 22] = 3.1f; logits[n_expert + 60] = 2.6f;
        Dev dl(logits.size() * 4), di_base(r2 * n_used * 4), dw_base(r2 * n_used * 4);
        Dev di_pr(r2 * n_used * 4), dw_pr(r2 * n_used * 4), di_rn(r2 * n_used * 4), dw_rn(r2 * n_used * 4);
        Dev dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_base.i32(), dw_base.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_pr.i32(), dw_pr.f(), stream, 0, 0.10f, 2, false, nullptr);
        p::route_rows(dl.f(), n_expert, n_used, r2, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_rn.i32(), dw_rn.f(), stream, 0, 0.10f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto id_b = di_base.read_i32(r2 * n_used), id_p = di_pr.read_i32(r2 * n_used), id_r = di_rn.read_i32(r2 * n_used);
        auto wt_b = dw_base.read(r2 * n_used), wt_p = dw_pr.read(r2 * n_used), wt_r = dw_rn.read(r2 * n_used);
        auto cnt = dcnt.read_u32(2);
        for (int r = 0; r < r2; ++r) {
            float sum_rn = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                if (k < 3) {
                    if (id_p[idx] != id_b[idx] || id_r[idx] != id_b[idx]) ++fails;
                    if (std::abs(wt_p[idx] - wt_b[idx]) > 1e-5f) ++fails;
                    sum_rn += wt_r[idx];
                } else {
                    if (id_p[idx] != -1 || wt_p[idx] != 0.0f) ++fails;
                    if (id_r[idx] != -1 || wt_r[idx] != 0.0f) ++fails;
                }
            }
            if (std::abs(sum_rn - w_scale) > 1e-5f) ++fails;
        }
        // 5 weak experts dropped per row across 2 rows => 10 skipped of 16 total
        if (cnt[0] != 10u || cnt[1] != 16u) ++fails;
    }

    // Test 2B: Flat logits (all equal -> rel = 1/8 = 0.125) with gpu_skip_weight = 0.50, gpu_skip_min = 2 -> MUST keep 2
    {
        std::vector<float> logits(n_expert, 0.0f);
        Dev dl(logits.size() * 4), di(n_used * 4), dw(n_used * 4), dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, 1, 0, 1.0f, nullptr, nullptr, true, w_scale,
                      di.i32(), dw.f(), stream, 0, 0.50f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto ids = di.read_i32(n_used);
        auto wts = dw.read(n_used);
        auto cnt = dcnt.read_u32(2);
        int kept = 0;
        float sum_w = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (ids[k] >= 0) {
                ++kept;
                sum_w += wts[k];
            } else if (ids[k] != -1 || wts[k] != 0.0f) {
                ++fails;
            }
        }
        if (kept != 2) ++fails;
        if (std::abs(sum_w - w_scale) > 1e-5f) ++fails;
        if (cnt[0] != 6u || cnt[1] != 8u) ++fails;
    }

    // Test 2C: gpu_route_top = 4 -> keeps top 4, marks 4..7 with ids = -1, wts = 0.0f
    {
        std::vector<float> logits(n_expert);
        for (int e = 0; e < n_expert; ++e) logits[e] = std::sin(float(e) * 0.71f) * 2.0f;
        Dev dl(logits.size() * 4), di_b(n_used * 4), dw_b(n_used * 4), di_t(n_used * 4), dw_t(n_used * 4), dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, 1, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_b.i32(), dw_b.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, 1, 1, 1.0f, nullptr, nullptr, true, w_scale,
                      di_t.i32(), dw_t.f(), stream, 4, 0.0f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto id_b = di_b.read_i32(n_used), id_t = di_t.read_i32(n_used);
        auto wt_t = dw_t.read(n_used);
        auto cnt = dcnt.read_u32(2);
        float sum_w = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (k < 4) {
                if (id_t[k] != id_b[k]) ++fails;
                sum_w += wt_t[k];
            } else {
                if (id_t[k] != -1 || wt_t[k] != 0.0f) ++fails;
            }
        }
        if (std::abs(sum_w - w_scale) > 1e-5f) ++fails;
        if (cnt[0] != 4u || cnt[1] != 8u) ++fails;
    }

    // Test 2D: moe_sum + expert_weights + swiglu_clamp_rows + geglu_rows hostile NaN & OOB safety
    {
        const int n = 256, n_exp = 8;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const int32_t ids[n_exp] = {3, -1, 7, -1, 1, -1, -1, -1};
        const float wts_init[n_exp] = {0.5f, 0.0f, 0.3f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f};
        std::vector<float> scale(n_exp), x(n_exp * n, qnan), acc_in(n), gu(n_exp * 2 * n, qnan);
        for (int e = 0; e < n_exp; ++e) scale[e] = 1.1f + 0.1f * float(e);
        for (int i = 0; i < n; ++i) acc_in[i] = 0.25f * std::sin(float(i));
        for (int k : {0, 2, 4}) {
            for (int i = 0; i < n; ++i) {
                x[k * n + i] = std::cos(float(k * n + i) * 0.13f);
                gu[k * 2 * n + i] = 0.5f * std::sin(float(k * n + i) * 0.07f);
                gu[k * 2 * n + n + i] = 0.7f * std::cos(float(k * n + i) * 0.11f);
            }
        }
        Dev dx(x.size() * 4), dw(n_exp * 4), ds(n_exp * 4), di(n_exp * 4), dacc(n * 4);
        Dev dgu(gu.size() * 4), dsw(n_exp * n * 4), dge(n_exp * n * 4);
        dx.put(x.data(), x.size() * 4);
        dw.put(wts_init, sizeof(wts_init));
        ds.put(scale.data(), scale.size() * 4);
        di.put(ids, sizeof(ids));
        dacc.put(acc_in.data(), acc_in.size() * 4);
        dgu.put(gu.data(), gu.size() * 4);

        // expert_weights must zero pruned slots without reading scale[-1]
        p::expert_weights(dw.f(), ds.f(), di.i32(), n_exp, stream);
        // moe_sum must skip w == 0.0f slots without reading NaN rows in dx
        p::moe_sum(dx.f(), dw.f(), dacc.f(), n, n_exp, 1, stream);
        // swiglu_clamp_rows & geglu_rows with ExpertScales::ids must skip ids[row] < 0 without reading scale[-1]
        p::ExpertScales es;
        es.gate = ds.f();
        es.up = ds.f();
        es.ids = di.i32();
        p::swiglu_clamp_rows(dgu.f(), dsw.f(), n, n_exp, 7.0f, stream, &es);
        p::geglu_rows(dgu.f(), dge.f(), n, n_exp, stream, &es);
        ck(g::stream_synchronize(stream));

        auto got_w = dw.read(n_exp);
        for (int k = 0; k < n_exp; ++k) {
            if (ids[k] < 0) {
                if (got_w[k] != 0.0f) ++fails;
            } else {
                if (!near(got_w[k], double(wts_init[k]) * scale[ids[k]])) ++fails;
            }
        }
        auto got_acc = dacc.read(n);
        for (int i = 0; i < n; ++i) {
            double ref = acc_in[i];
            for (int k : {0, 2, 4}) ref += double(wts_init[k] * scale[ids[k]]) * double(x[k * n + i]);
            if (!std::isfinite(got_acc[i]) || !near(got_acc[i], ref)) ++fails;
        }
        auto got_sw = dsw.read(n_exp * n), got_ge = dge.read(n_exp * n);
        for (int k : {0, 2, 4}) {
            const float sc = scale[ids[k]];
            for (int i = 0; i < n; ++i) {
                const float gv = gu[k * 2 * n + i] * sc, uv = gu[k * 2 * n + n + i] * sc;
                const double sw_ref = (double(std::min(gv, 7.0f)) / (1.0 + std::exp(-double(std::min(gv, 7.0f))))) *
                                      double(std::clamp(uv, -7.0f, 7.0f));
                const double ge_ref = 0.5 * gv * (1.0 + std::tanh(0.7978845608028654 * gv * (1.0 + 0.044715 * gv * gv))) * uv;
                if (!near(got_sw[k * n + i], sw_ref)) ++fails;
                if (!near(got_ge[k * n + i], ge_ref)) ++fails;
            }
        }
    }

    // Test 2E: Non-uniform escale (Gemma 4 ordering) with skip_weight > 0 + tail_renorm = true/false.
    // Verifies pre-scale rel & sum_kept followed by post-scale escale[id], and parity with host raw_prob recovery.
    {
        const int r2 = 2;
        const float in_scale = 1.0f / std::sqrt(256.0f);
        const float skip_w = 0.10f;
        const int skip_min = 2;
        std::vector<float> logits((size_t) r2 * n_expert, -16.0f);
        // Row 0: 3 strong experts (4, 19, 45) -> pre-scale rel ~0.40, 0.31, 0.24; weak experts rel ~0.007 < 0.10
        logits[4] = 48.0f;  logits[19] = 44.0f; logits[45] = 40.0f;
        // Row 1: 4 strong experts (7, 23, 38, 52) -> pre-scale rel ~0.31, 0.28, 0.22, 0.17; weak experts rel ~0.006 < 0.10
        logits[n_expert + 7] = 48.0f;  logits[n_expert + 23] = 46.0f;
        logits[n_expert + 38] = 42.0f; logits[n_expert + 52] = 38.0f;

        std::vector<float> escale(n_expert);
        for (int e = 0; e < n_expert; ++e) escale[e] = 0.7f + 0.05f * float(e % 9);
        // Wildly non-uniform scales: huge scales on weak experts (must still be pruned!),
        // tiny and negative scales on kept experts (must NOT be pruned, and must preserve sign/scale after renorm!).
        escale[0] = 100.0f;  escale[1] = 80.0f;  escale[2] = -50.0f;
        escale[4] = 3.7f;    escale[19] = -2.5f; escale[45] = 0.05f;
        escale[7] = 0.04f;   escale[23] = -1.8f; escale[38] = 4.2f;   escale[52] = 0.02f;

        Dev dl(logits.size() * 4), de(escale.size() * 4);
        Dev di_base(r2 * n_used * 4), dw_base(r2 * n_used * 4);
        Dev di_pr(r2 * n_used * 4), dw_pr(r2 * n_used * 4);
        Dev di_rn(r2 * n_used * 4), dw_rn(r2 * n_used * 4);
        Dev dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        de.put(escale.data(), escale.size() * 4);
        dcnt.put(zero2, sizeof(zero2));

        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_base.i32(), dw_base.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_pr.i32(), dw_pr.f(), stream, 0, skip_w, skip_min, false, nullptr);
        p::route_rows(dl.f(), n_expert, n_used, r2, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_rn.i32(), dw_rn.f(), stream, 0, skip_w, skip_min, true, dcnt.u32());
        ck(g::stream_synchronize(stream));

        auto id_b = di_base.read_i32(r2 * n_used), id_p = di_pr.read_i32(r2 * n_used), id_r = di_rn.read_i32(r2 * n_used);
        auto wt_b = dw_base.read(r2 * n_used), wt_p = dw_pr.read(r2 * n_used), wt_r = dw_rn.read(r2 * n_used);
        auto cnt = dcnt.read_u32(2);

        const int expect_kept[2] = {3, 4};
        for (int r = 0; r < r2; ++r) {
            // Direct CPU pre-scale softmax reference matching Gemma4::route + poly_route
            std::vector<float> probs(n_expert);
            float mx = logits[r * n_expert] * in_scale;
            for (int e = 1; e < n_expert; ++e) mx = std::max(mx, logits[r * n_expert + e] * in_scale);
            double all = 0.0;
            for (int e = 0; e < n_expert; ++e) all += probs[e] = std::exp(logits[r * n_expert + e] * in_scale - mx);
            const float inv = float(1.0 / all);
            std::vector<int> ref_ids(n_used);
            std::vector<float> ref_p(n_used);
            float sum_all = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e) if (probs[e] > probs[best]) best = e;
                ref_ids[k] = best;
                ref_p[k] = probs[best] * inv;
                sum_all += ref_p[k];
                probs[best] = -1.0f;
            }
            const float denom_all = std::max(sum_all, 6.103515625e-5f);
            float sum_kept = 0.0f;
            std::vector<bool> keep(n_used, true);
            int n_kept = 0;
            for (int k = 0; k < n_used; ++k) {
                const float rel = ref_p[k] / denom_all;
                if (k >= skip_min && rel < skip_w) keep[k] = false;
                else { sum_kept += ref_p[k]; ++n_kept; }
            }
            if (n_kept != expect_kept[r]) ++fails;

            // Host moe()/moe_defer() recovery from post-escale baseline weights wt_b
            const auto raw_prob = [&](int id, float wk) -> float {
                if (id >= 0 && id < n_expert) {
                    const float s = escale[(size_t) id];
                    return s != 0.0f ? (wk / s) : 0.0f;
                }
                return wk;
            };
            float h_all = 0.0f, h_kept = 0.0f;
            bool h_pruned = false;
            for (int k = 0; k < n_used; ++k) h_all += raw_prob(id_b[r * n_used + k], wt_b[r * n_used + k]);
            std::vector<bool> h_keep(n_used, true);
            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                const float rk = raw_prob(id_b[idx], wt_b[idx]);
                const float rel = h_all > 0.0f ? rk / h_all : 1.0f;
                if (k >= skip_min && rel < skip_w) { h_keep[k] = false; h_pruned = true; }
                else { h_kept += rk; }
            }
            const float h_scale = (h_pruned && h_kept > 0.0f && h_all > 0.0f) ? (h_all / h_kept) : 1.0f;

            for (int k = 0; k < n_used; ++k) {
                const int idx = r * n_used + k;
                if (keep[k] != h_keep[k]) ++fails;
                if (keep[k]) {
                    const double want_pr = (double(ref_p[k]) / double(denom_all)) * double(escale[ref_ids[k]]);
                    const double want_rn = (double(ref_p[k]) / double(std::max(sum_kept, 6.103515625e-5f))) * double(escale[ref_ids[k]]);
                    const double want_host = double(wt_b[idx]) * double(h_scale);
                    if (id_p[idx] != ref_ids[k] || id_r[idx] != ref_ids[k]) ++fails;
                    if (!near(wt_p[idx], want_pr)) ++fails;
                    if (!near(wt_r[idx], want_rn)) ++fails;
                    if (!near(wt_r[idx], want_host)) ++fails;
                } else {
                    if (id_p[idx] != -1 || wt_p[idx] != 0.0f) ++fails;
                    if (id_r[idx] != -1 || wt_r[idx] != 0.0f) ++fails;
                }
            }
        }
        // Row 0 drops 5, Row 1 drops 4 => 9 skipped of 16 total
        if (cnt[0] != 9u || cnt[1] != 16u) ++fails;

        // Zero escale edge case: must stay finite (0.0f) without NaN/Inf on GPU or host raw_prob
        escale[45] = 0.0f;
        de.put(escale.data(), escale.size() * 4);
        p::route_rows(dl.f(), n_expert, n_used, 1, 0, in_scale, nullptr, de.f(), true, 0.0f,
                      di_rn.i32(), dw_rn.f(), stream, 0, skip_w, skip_min, true, nullptr);
        ck(g::stream_synchronize(stream));
        auto id_z = di_rn.read_i32(n_used), id_zb = di_base.read_i32(n_used);
        auto wt_z = dw_rn.read(n_used);
        for (int k = 0; k < n_used; ++k) {
            if (!std::isfinite(wt_z[k])) ++fails;
            if (k < 3 && id_z[k] != id_zb[k]) ++fails;
            if (k < 3 && id_z[k] == 45 && wt_z[k] != 0.0f) ++fails;
            if (k >= 3 && (id_z[k] != -1 || wt_z[k] != 0.0f)) ++fails;
        }
    }

    // Test: gate == 4 (kGateSoftmaxLogitAdd / --cache-bias) composes cleanly with GPU dynamic pruning + tail_renorm
    {
        std::vector<float> logits(size_t(n_expert), -3.0f), bias(size_t(n_expert), 0.0f);
        logits[5] = 4.0f;  logits[19] = 3.2f; logits[33] = 2.8f;
        logits[12] = 0.0f; bias[12] = 1.5f;   // boosted into top-8 by cache_bias, but low unbiased softmax share
        Dev dl(logits.size() * 4), db(bias.size() * 4), di_base(n_used * 4), dw_base(n_used * 4);
        Dev di_pr(n_used * 4), dw_pr(n_used * 4), di_rn(n_used * 4), dw_rn(n_used * 4), dcnt(8);
        uint32_t zero2[2] = {0, 0};
        dl.put(logits.data(), logits.size() * 4);
        db.put(bias.data(), bias.size() * 4);
        dcnt.put(zero2, sizeof(zero2));
        p::route_rows(dl.f(), n_expert, n_used, 1, p::kGateSoftmaxLogitAdd, 1.0f, db.f(), nullptr, true, 0.0f,
                      di_base.i32(), dw_base.f(), stream);
        p::route_rows(dl.f(), n_expert, n_used, 1, p::kGateSoftmaxLogitAdd, 1.0f, db.f(), nullptr, true, 0.0f,
                      di_pr.i32(), dw_pr.f(), stream, 0, 0.10f, 2, false, nullptr);
        p::route_rows(dl.f(), n_expert, n_used, 1, p::kGateSoftmaxLogitAdd, 1.0f, db.f(), nullptr, true, 0.0f,
                      di_rn.i32(), dw_rn.f(), stream, 0, 0.10f, 2, true, dcnt.u32());
        ck(g::stream_synchronize(stream));
        auto id_b = di_base.read_i32(n_used), id_p = di_pr.read_i32(n_used), id_r = di_rn.read_i32(n_used);
        auto wt_b = dw_base.read(n_used), wt_p = dw_pr.read(n_used), wt_r = dw_rn.read(n_used);
        auto cnt = dcnt.read_u32(2);
        // Expert 5, 19, 33 dominate unbiased softmax (~0.59, 0.27, 0.18 -> ~0.58, 0.26, 0.17 > 0.10);
        // boosted expert 12 and 4 others have unbiased softmax << 0.10 and get pruned.
        float sum_rn = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            if (k < 3) {
                if (id_p[k] != id_b[k] || id_r[k] != id_b[k]) ++fails;
                if (std::abs(wt_p[k] - wt_b[k]) > 1e-5f) ++fails;
                sum_rn += wt_r[k];
            } else {
                if (id_p[k] != -1 || wt_p[k] != 0.0f) ++fails;
                if (id_r[k] != -1 || wt_r[k] != 0.0f) ++fails;
            }
        }
        if (std::abs(sum_rn - 1.0f) > 1e-5f || cnt[0] != 5u || cnt[1] != 8u) ++fails;
    }
    return fails;
}

static void cpu_route_rank_gated(const float* logits, int n_expert, int n_used, int rows, float in_scale,
                                 const float* bias, int bias_from_rank, bool norm, float w_scale,
                                 std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    const int k0 = std::clamp(bias_from_rank, 0, n_used);
    std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
    for (int r = 0; r < rows; ++r) {
        const float* lg = logits + size_t(r) * size_t(n_expert);
        for (int e = 0; e < n_expert; ++e) raw[size_t(e)] = lg[e] * in_scale;
        int32_t* rid = ids.data() + size_t(r) * size_t(n_used);
        float* rw = w.data() + size_t(r) * size_t(n_used);
        pick = raw;
        for (int k = 0; k < k0; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e)
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        for (int e = 0; e < n_expert; ++e) pick[size_t(e)] = raw[size_t(e)] + (bias ? bias[e] : 0.0f);
        for (int k = 0; k < k0; ++k) pick[size_t(rid[k])] = -INFINITY;
        for (int k = k0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e)
                if (pick[size_t(e)] > pick[size_t(best)]) best = e;
            rid[k] = best;
            pick[size_t(best)] = -INFINITY;
        }
        if (k0 > 0 && k0 < n_used) {
            std::sort(rid + k0, rid + n_used, [&](int32_t a, int32_t b) {
                return raw[size_t(a)] != raw[size_t(b)] ? raw[size_t(a)] > raw[size_t(b)] : a < b;
            });
        }
        float mx = raw[size_t(rid[0])];
        for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            rw[k] = std::exp(raw[size_t(rid[k])] - mx);
            sum += rw[k];
        }
        for (int k = 0; k < n_used; ++k) {
            if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
            if (w_scale != 0.0f) rw[k] *= w_scale;
        }
    }
}

static void cpu_route_consensus(const float* logits, const std::vector<uint8_t>& in_vram, int n_expert, int n_used,
                                int rows, float in_scale, float vram_bias, float consensus_bias, int bias_from_rank,
                                bool norm, float w_scale, std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.assign(size_t(rows) * size_t(n_used), -1);
    w.assign(size_t(rows) * size_t(n_used), 0.0f);
    const int k0 = std::clamp(bias_from_rank, 0, n_used);
    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int m = std::min(16, rows - r0);
        std::vector<uint8_t> forced(size_t(n_expert), 0);
        std::vector<float> raw(static_cast<size_t>(n_expert)), pick(static_cast<size_t>(n_expert));
        for (int t = 0; t < m; ++t) {
            const float* lg = logits + size_t(r0 + t) * size_t(n_expert);
            for (int e = 0; e < n_expert; ++e) pick[size_t(e)] = lg[e] * in_scale;
            int32_t* rid = ids.data() + size_t(r0 + t) * size_t(n_used);
            for (int k = 0; k < k0; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e)
                    if (pick[size_t(e)] > pick[size_t(best)]) best = e;
                rid[k] = best;
                pick[size_t(best)] = -INFINITY;
                if (!in_vram[size_t(best)]) forced[size_t(best)] = 1;
            }
        }
        for (int t = 0; t < m; ++t) {
            const float* lg = logits + size_t(r0 + t) * size_t(n_expert);
            int32_t* rid = ids.data() + size_t(r0 + t) * size_t(n_used);
            float* rw = w.data() + size_t(r0 + t) * size_t(n_used);
            for (int e = 0; e < n_expert; ++e) {
                raw[size_t(e)] = lg[e] * in_scale;
                const float bonus = in_vram[size_t(e)] ? vram_bias : (forced[size_t(e)] ? consensus_bias : 0.0f);
                pick[size_t(e)] = raw[size_t(e)] + bonus;
            }
            for (int k = 0; k < k0; ++k) pick[size_t(rid[k])] = -INFINITY;
            for (int k = k0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e)
                    if (pick[size_t(e)] > pick[size_t(best)]) best = e;
                rid[k] = best;
                pick[size_t(best)] = -INFINITY;
            }
            if (k0 < n_used) {
                std::sort(rid + k0, rid + n_used, [&](int32_t a, int32_t b) {
                    return raw[size_t(a)] != raw[size_t(b)] ? raw[size_t(a)] > raw[size_t(b)] : a < b;
                });
            }
            float mx = raw[size_t(rid[0])];
            for (int k = 1; k < n_used; ++k) mx = std::max(mx, raw[size_t(rid[k])]);
            float sum = 0.0f;
            for (int k = 0; k < n_used; ++k) {
                rw[k] = std::exp(raw[size_t(rid[k])] - mx);
                sum += rw[k];
            }
            for (int k = 0; k < n_used; ++k) {
                if (norm) rw[k] /= std::max(sum, 6.103515625e-5f);
                if (w_scale != 0.0f) rw[k] *= w_scale;
            }
        }
    }
}

static int test_route_rank_gated_and_consensus(g::Stream stream) {
    int fails = 0;
    // 1. Rank-Gated cache-bias sweep: Top-K strictly matches unbiased gate=0, tail re-sorted & matches CPU ref.
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 4, 8}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 137 + e * 19 + ne * 5);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.0 * std::sin(x * 0.29) + 2.0 * std::cos(x * 0.67) - 0.01 * double(e % 31));
                }
            Dev d_lg(logits.size() * 4), d_id0(size_t(rows) * n_used * 4), d_w0(size_t(rows) * n_used * 4);
            d_lg.put(logits.data(), logits.size() * 4);
            p::route_rows(d_lg.f(), ne, n_used, rows, 0, 1.0f, nullptr, nullptr, true, 0.0f, d_id0.i32(), d_w0.f(), stream);
            ck(g::stream_synchronize(stream));
            const auto unb_ids = d_id0.read_i32(size_t(rows) * n_used);

            for (float cb : {0.5f, 1.5f, 16.0f}) {
                std::vector<float> bias(size_t(ne), 0.0f);
                for (int e = 0; e < ne; ++e)
                    if ((e * 7 + 1) % 10 < 3) bias[size_t(e)] = cb;
                Dev d_bias(size_t(ne) * 4), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
                d_bias.put(bias.data(), bias.size() * 4);
                for (int k0 : {0, 1, 2, 4, 8}) {
                    p::route_rows(d_lg.f(), ne, n_used, rows, p::kGateSoftmaxLogitAdd, 1.0f, d_bias.f(), nullptr,
                                  true, 0.0f, d_ids.i32(), d_w.f(), stream, 0, 0.0f, 2, false, nullptr, k0);
                    ck(g::stream_synchronize(stream));
                    const auto gpu_ids = d_ids.read_i32(size_t(rows) * n_used);
                    const auto gpu_w = d_w.read(size_t(rows) * n_used);
                    std::vector<int32_t> ref_ids;
                    std::vector<float> ref_w;
                    cpu_route_rank_gated(logits.data(), ne, n_used, rows, 1.0f, bias.data(), k0, true, 0.0f, ref_ids, ref_w);
                    for (int r = 0; r < rows; ++r) {
                        for (int k = 0; k < k0; ++k)
                            if (gpu_ids[size_t(r) * n_used + k] != unb_ids[size_t(r) * n_used + k]) ++fails;
                        float wsum = 0.0f;
                        for (int k = 0; k < n_used; ++k) {
                            const size_t idx = size_t(r) * n_used + k;
                            if (gpu_ids[idx] != ref_ids[idx] || !near(gpu_w[idx], ref_w[idx])) ++fails;
                            if (k0 > 0 && k > 0 && gpu_w[idx] > gpu_w[idx - 1] + 1e-5f) ++fails;
                            for (int j = 0; j < k; ++j)
                                if (gpu_ids[idx] == gpu_ids[size_t(r) * n_used + j]) ++fails;
                            wsum += gpu_w[idx];
                        }
                        if (!near(wsum, 1.0)) ++fails;
                    }
                }
            }
        }
    }

    // 2. Two-pass Batch-Consensus grid sweep (rows in {1, 2, 3, 4, 8, 16}, partial/zero/full VRAM, pure & combined).
    for (int ne : {64, 128, 256}) {
        const int n_used = 8;
        for (int rows : {1, 2, 3, 4, 8, 16}) {
            std::vector<float> logits(size_t(rows) * size_t(ne));
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < ne; ++e) {
                    const double x = double(r * 193 + e * 23 + ne * 7);
                    logits[size_t(r) * size_t(ne) + size_t(e)] =
                        float(4.2 * std::sin(x * 0.27) + 1.8 * std::cos(x * 0.83) - 0.012 * double(e % 29));
                }
            // Plant exact ties across cached & cold experts on row 0.
            logits[5] = logits[9] = 9.0f;
            logits[12] = logits[15] = 3.0f;

            Dev d_lg(logits.size() * 4), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
            d_lg.put(logits.data(), logits.size() * 4);

            for (int mask_mode = 0; mask_mode < 3; ++mask_mode) {
                std::vector<uint8_t> in_vram(size_t(ne), 0);
                std::vector<uint64_t> slots_u64(size_t(ne), 0);
                for (int e = 0; e < ne; ++e) {
                    const bool v = mask_mode == 1 ? false : mask_mode == 2 ? true : ((e * 7 + 3) % 10 < 3);
                    in_vram[size_t(e)] = v ? 1 : 0;
                    slots_u64[size_t(e)] = v ? (0x100000ULL + uint64_t(e) * 64ULL) : 0ULL;
                }
                Dev d_slots(size_t(ne) * sizeof(uint64_t));
                d_slots.put(slots_u64.data(), slots_u64.size() * sizeof(uint64_t));

                const std::pair<float, float> pairs[] = {{0.0f, 1.2f}, {1.0f, 0.8f}, {1.0f, 1.0f}, {16.0f, 16.0f}};
                for (const auto& [vb, cb] : pairs) {
                    for (int k0 : {1, 2, 3}) {
                        p::route_rows_consensus(d_lg.f(), static_cast<const void* const*>(d_slots.ptr), ne, n_used, rows,
                                                1.0f, vb, cb, k0, true, 0.0f, d_ids.i32(), d_w.f(), stream);
                        ck(g::stream_synchronize(stream));
                        const auto gpu_ids = d_ids.read_i32(size_t(rows) * n_used);
                        const auto gpu_w = d_w.read(size_t(rows) * n_used);
                        std::vector<int32_t> ref_ids;
                        std::vector<float> ref_w;
                        cpu_route_consensus(logits.data(), in_vram, ne, n_used, rows, 1.0f, vb, cb, k0, true, 0.0f,
                                            ref_ids, ref_w);
                        for (size_t i = 0; i < ref_ids.size(); ++i) {
                            if (gpu_ids[i] != ref_ids[i] || !near(gpu_w[i], ref_w[i])) ++fails;
                        }
                    }
                }
            }
        }
    }

    // 3. Explicit convergence proof: Row 0's unbiased Top-2 forces cold expert e_c=42; rows 1..3 rank e_c=42 at #9
    //    (just below Top-8). With consensus_bias=1.5, rows 1..3 MUST pull e_c=42 into their tail while keeping Top-2 exact!
    {
        const int ne = 64, n_used = 8, rows = 4, e_c = 42;
        std::vector<float> logits(size_t(rows) * size_t(ne), -10.0f);
        std::vector<uint64_t> slots_u64(size_t(ne), 0);
        for (int e = 0; e < 8; ++e) slots_u64[size_t(e)] = 0x200000ULL + uint64_t(e) * 64ULL; // 0..7 cached
        // Row 0: Top-2 = {42 (cold), 0 (VRAM)}, tail = {1..7 (VRAM)}
        logits[e_c] = 10.0f;
        logits[0] = 9.0f;
        for (int e = 1; e < 8; ++e) logits[size_t(e)] = 4.0f - 0.1f * float(e);
        // Rows 1..3: Top-2 = {10+r, 20+r} (cold), next 6 = {30..35} (cold, logits 3.0..2.5), e_c=42 at logit 2.0 (#9!)
        for (int r = 1; r < rows; ++r) {
            float* lg = logits.data() + size_t(r) * size_t(ne);
            lg[10 + r] = 10.0f;
            lg[20 + r] = 9.0f;
            for (int j = 0; j < 6; ++j) lg[30 + j] = 3.0f - 0.1f * float(j);
            lg[e_c] = 2.0f;
        }
        Dev d_lg(logits.size() * 4), d_slots(size_t(ne) * 8), d_ids(size_t(rows) * n_used * 4), d_w(size_t(rows) * n_used * 4);
        d_lg.put(logits.data(), logits.size() * 4);
        d_slots.put(slots_u64.data(), slots_u64.size() * 8);
        p::route_rows_consensus(d_lg.f(), static_cast<const void* const*>(d_slots.ptr), ne, n_used, rows, 1.0f,
                                0.0f, 1.5f, 2, true, 0.0f, d_ids.i32(), d_w.f(), stream);
        ck(g::stream_synchronize(stream));
        const auto ids = d_ids.read_i32(size_t(rows) * n_used);
        for (int r = 1; r < rows; ++r) {
            const int32_t* rid = ids.data() + size_t(r) * n_used;
            if (rid[0] != 10 + r || rid[1] != 20 + r) ++fails; // Top-2 strictly unbiased!
            bool has_ec = false;
            for (int k = 2; k < n_used; ++k) if (rid[k] == e_c) has_ec = true;
            if (!has_ec) ++fails; // e_c=42 MUST converge into tail!
        }
    }

    // 4. Invalid shape validation for route_rows(bias_from_rank) and route_rows_consensus().
    {
        Dev d_lg(64 * 4), d_ids(8 * 4), d_w(8 * 4);
        for (int bad_k : {-1, 9}) {
            bool t1 = false, t2 = false;
            try {
                p::route_rows(d_lg.f(), 64, 8, 1, p::kGateSoftmaxLogitAdd, 1.0f, nullptr, nullptr, true, 0.0f,
                              d_ids.i32(), d_w.f(), stream, 0, 0.0f, 2, false, nullptr, bad_k);
            } catch (const std::invalid_argument&) { t1 = true; }
            try {
                p::route_rows_consensus(d_lg.f(), nullptr, 64, 8, 2, 1.0f, 0.5f, 0.5f, bad_k, true, 0.0f,
                                        d_ids.i32(), d_w.f(), stream);
            } catch (const std::invalid_argument&) { t2 = true; }
            if (!t1 || !t2) ++fails;
        }
    }
    return fails;
}

// Parallel 256-thread poly_route_256_{1,2} (optimize=true when STRATA_METAL_M5_DECODE=1) vs 32-thread poly_route (optimize=false) parity:
// Covers experts in {64, 128, 256, 257, 384, 512}, gate in {0, 1, 2, 3, 4}, norm in {false, true},
// bias/escale/in_scale/w_scale, cross-SG & PER=2 ties, and non-finite logits (-inf, +inf, NaN).
static int test_route_parallel_parity(g::Stream stream) {
    int fails = 0;
    auto check_pair = [&](const char* label, const std::vector<float>& logits, int ne, int n_used, int rows,
                          int gate, float in_scale, const std::vector<float>* bias,
                          const std::vector<float>* escale, bool norm, float w_scale) {
        Dev d_lg(logits.size() * 4);
        d_lg.put(logits.data(), logits.size() * 4);
        Dev d_bias(std::max<size_t>(1, bias ? bias->size() : 1) * 4);
        if (bias) d_bias.put(bias->data(), bias->size() * 4);
        Dev d_es(std::max<size_t>(1, escale ? escale->size() : 1) * 4);
        if (escale) d_es.put(escale->data(), escale->size() * 4);
        const size_t out_n = size_t(rows) * size_t(n_used);
        Dev id_ref(out_n * 4), w_ref(out_n * 4), id_par(out_n * 4), w_par(out_n * 4);

        g::metal::set_optimize(false);
        p::route_rows(d_lg.f(), ne, n_used, rows, gate, in_scale, bias ? d_bias.f() : nullptr,
                      escale ? d_es.f() : nullptr, norm, w_scale, id_ref.i32(), w_ref.f(), stream);
        g::metal::set_optimize(true);
        p::route_rows(d_lg.f(), ne, n_used, rows, gate, in_scale, bias ? d_bias.f() : nullptr,
                      escale ? d_es.f() : nullptr, norm, w_scale, id_par.i32(), w_par.f(), stream);
        ck(g::stream_synchronize(stream));

        const auto ir = id_ref.read_i32(out_n), ip = id_par.read_i32(out_n);
        const auto wr = w_ref.read(out_n), wp = w_par.read(out_n);
        int local_bad = 0;
        for (size_t i = 0; i < out_n; ++i) {
            const bool w_ok = std::isfinite(wp[i]) && std::isfinite(wr[i]) && ((wp[i] == wr[i]) || near(wp[i], wr[i]));
            if (ir[i] != ip[i] || !w_ok) {
                if (local_bad < 4) {
                    std::fprintf(stderr, "route_256 mismatch [%s] idx=%zu: par=(%d, %.8g) ref=(%d, %.8g)\n",
                                 label, i, ip[i], wp[i], ir[i], wr[i]);
                }
                ++local_bad;
            }
        }
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen(static_cast<size_t>(ne), 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = ip[size_t(r) * size_t(n_used) + size_t(k)];
                if (id < 0 || id >= ne || seen[static_cast<size_t>(id)]) {
                    if (local_bad < 4) {
                        std::fprintf(stderr, "route_256 invalid/dup id [%s] row=%d k=%d: id=%d\n", label, r, k, id);
                    }
                    ++local_bad;
                } else {
                    seen[static_cast<size_t>(id)] = 1;
                }
            }
        }
        if (gate == p::kGateSoftmaxLogitAdd && !bias && !escale && norm && w_scale == 0.0f && rows >= 8) {
            // Row 4 (all-NaN) & Row 5 (all--inf): distinct fallback IDs 0..n_used-1 with 0 weight.
            for (int r : {4, 5}) {
                for (int k = 0; k < n_used; ++k) {
                    const size_t idx = size_t(r) * size_t(n_used) + size_t(k);
                    if (ip[idx] != k || wp[idx] != 0.0f) ++local_bad;
                }
            }
            // Row 6 (3 finite + rest NaN): finite experts (42, ne-2, 7) beat NaN fallbacks and sum to 1.
            const size_t r6 = size_t(6) * size_t(n_used);
            if (ip[r6 + 0] != 42 || ip[r6 + 1] != ne - 2 || ip[r6 + 2] != 7) ++local_bad;
            double sum6 = 0.0;
            for (int k = 0; k < n_used; ++k) {
                sum6 += wp[r6 + size_t(k)];
                if (k >= 3 && wp[r6 + size_t(k)] != 0.0f) ++local_bad;
            }
            if (!near(float(sum6), 1.0)) ++local_bad;
            // Row 7 (two +inf at 13 and ne-1 + finite ramp): tie-break lower ID first, equal 0.5 weights.
            const size_t r7 = size_t(7) * size_t(n_used);
            if (ip[r7 + 0] != 13 || ip[r7 + 1] != ne - 1 || !near(wp[r7 + 0], 0.5) || !near(wp[r7 + 1], 0.5)) {
                ++local_bad;
            }
            for (int k = 2; k < n_used; ++k) {
                if (wp[r7 + size_t(k)] != 0.0f) ++local_bad;
            }
        }
        fails += local_bad;
    };

    for (int ne : {64, 128, 256, 257, 384, 512}) {
        const int n_used = 8, rows = 8;
        std::vector<float> logits(size_t(rows) * size_t(ne));
        std::vector<float> bias(static_cast<size_t>(ne)), escale(static_cast<size_t>(ne));
        for (int r = 0; r < rows; ++r) {
            for (int e = 0; e < ne; ++e) {
                const double x = double(r * 173 + e * 19 + ne * 7);
                logits[size_t(r) * size_t(ne) + size_t(e)] =
                    float(3.8 * std::sin(x * 0.27) + 1.9 * std::cos(x * 0.63) - 0.005 * double(e % 37));
            }
        }
        for (int e = 0; e < ne; ++e) {
            bias[size_t(e)] = ((e * 5 + 1) % 7 < 3) ? (0.4f + 0.05f * float(e % 5)) : 0.0f;
            escale[size_t(e)] = 0.6f + 0.01f * float(e % 23);
        }
        // Row 1: deliberate cross-SG and PER=2 exact ties (including 32 vs 256 when ne > 256!)
        for (int e = 0; e < ne; ++e) logits[size_t(ne) + size_t(e)] = -4.0f;
        const int tie_candidates[] = {0, 31, 32, 63, 64, 127, 128, 255, 256, 288, 383, 511};
        for (int idx : tie_candidates) {
            if (idx < ne) logits[size_t(ne) + size_t(idx)] = 5.25f;
        }
        // Row 2: all-equal logits (must pick 0..7 when bias=nullptr)
        for (int e = 0; e < ne; ++e) logits[size_t(2) * size_t(ne) + size_t(e)] = 1.5f;
        // Row 3: non-finite logits (-inf, +inf, NaN) mixed with finite values
        for (int e = 0; e < ne; ++e) logits[size_t(3) * size_t(ne) + size_t(e)] = -INFINITY;
        logits[size_t(3) * size_t(ne) + 3] = NAN;
        logits[size_t(3) * size_t(ne) + 17] = 2.0f;
        logits[size_t(3) * size_t(ne) + (ne - 1)] = 3.5f;
        logits[size_t(3) * size_t(ne) + (ne / 2)] = INFINITY;
        // Row 4: all-NaN
        for (int e = 0; e < ne; ++e) logits[size_t(4) * size_t(ne) + size_t(e)] = NAN;
        // Row 5: all--inf
        for (int e = 0; e < ne; ++e) logits[size_t(5) * size_t(ne) + size_t(e)] = -INFINITY;
        // Row 6: sparse finite (including negative) + NaN
        for (int e = 0; e < ne; ++e) logits[size_t(6) * size_t(ne) + size_t(e)] = NAN;
        logits[size_t(6) * size_t(ne) + 7] = -2.0f;
        logits[size_t(6) * size_t(ne) + 42] = 5.0f;
        logits[size_t(6) * size_t(ne) + (ne - 2)] = 3.0f;
        // Row 7: two +inf (cross-SG / PER=2 boundary) + finite ramp
        for (int e = 0; e < ne; ++e) logits[size_t(7) * size_t(ne) + size_t(e)] = float(e) * 0.01f;
        logits[size_t(7) * size_t(ne) + 13] = INFINITY;
        logits[size_t(7) * size_t(ne) + (ne - 1)] = INFINITY;

        for (int gate : {0, 1, 2, 3, 4}) {
            for (bool norm : {false, true}) {
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "ne=%d gate=%d norm=%d plain", ne, gate, int(norm));
                check_pair(lbl, logits, ne, n_used, rows, gate, 1.0f, nullptr, nullptr, norm, 0.0f);
                std::snprintf(lbl, sizeof(lbl), "ne=%d gate=%d norm=%d scaled", ne, gate, int(norm));
                check_pair(lbl, logits, ne, n_used, rows, gate, 0.75f, &bias, &escale, norm, 1.8f);
            }
        }
    }
    g::metal::set_optimize(true);
    return fails;
}

static int test_moe_gather_add(g::Stream stream) {
    int fails = 0;
    auto near_1e5 = [](float a, double b) {
        return std::isfinite(a) && std::abs(double(a) - b) <= 1e-5 * (1.0 + std::abs(b));
    };

    // 1. Vectorized v4 (n_embd = 256, 2048) AND scalar fallback (n_embd = 259, plus optimize=false):
    //    Includes multi-expert collisions on same token, an empty token (tok_off[i] == tok_off[i+1]),
    //    non-contiguous permuted tok_ids, untouched tokens in acc, and 3 sequential sub-batches onto pre-populated acc.
    const int acc_rows = 37;
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n_embd : {256, 259, 2048}) {
            std::vector<float> acc_init(size_t(acc_rows) * size_t(n_embd));
            std::vector<double> ref(acc_init.size());
            for (size_t i = 0; i < acc_init.size(); ++i) {
                acc_init[i] = float(0.4 * std::cos(double(i) * 0.11 + n_embd));
                ref[i] = double(acc_init[i]);
            }
            Dev d_acc(acc_init.size() * sizeof(float));
            d_acc.put(acc_init.data(), acc_init.size() * sizeof(float));

            // Simulate moe_shared (pre-populated acc) + 3 sequential sub-batches with overlapping & non-contiguous tok_ids.
            // Keep sub-batch device buffers alive until stream_synchronize so all 3 launches execute back-to-back in-flight.
            std::vector<std::unique_ptr<Dev>> live_bufs;
            live_bufs.reserve(15);
            for (int sb = 0; sb < 3; ++sb) {
                // Non-contiguous permuted unique token IDs; slot 2 is an explicit empty token (tok_off[2] == tok_off[3])
                const std::vector<int32_t> tok_ids = (sb == 0)
                    ? std::vector<int32_t>{31, 4, 19, 0, 27, 11}
                    : (sb == 1)
                    ? std::vector<int32_t>{11, 35, 2, 31, 14}
                    : std::vector<int32_t>{0, 36, 19, 4, 22, 31, 8};
                const int n_tok = (int) tok_ids.size();
                std::vector<int32_t> tok_off(size_t(n_tok + 1), 0);
                std::vector<int32_t> row_idx;
                std::vector<float> row_w;
                // Deterministic multiplicity: 1..5 expert collisions per token, and 0 for i == 2 (empty token)
                const int n_rows_total = 28 + sb * 5;
                int cursor = 0;
                for (int i = 0; i < n_tok; ++i) {
                    tok_off[size_t(i)] = cursor;
                    const int deg = (i == 2) ? 0 : (1 + ((i * 3 + sb * 2) % 5));
                    for (int k = 0; k < deg; ++k) {
                        // Permuted row indices inside [0, n_rows_total)
                        const int r = (cursor * 7 + k * 3 + sb * 5) % n_rows_total;
                        row_idx.push_back(r);
                        row_w.push_back(0.08f + 0.13f * float((i + k + sb) % 7) - 0.04f * float(k & 1));
                        ++cursor;
                    }
                }
                tok_off[size_t(n_tok)] = cursor;
                const int n_rows = std::max(n_rows_total, cursor);

                std::vector<float> dx(size_t(n_rows) * size_t(n_embd));
                for (size_t i = 0; i < dx.size(); ++i)
                    dx[i] = float(std::sin(double(i) * 0.19 + sb * 1.7 + n_embd * 0.01));

                auto& d_dx = *live_bufs.emplace_back(std::make_unique<Dev>(dx.size() * sizeof(float)));
                auto& d_tok_ids = *live_bufs.emplace_back(std::make_unique<Dev>(tok_ids.size() * sizeof(int32_t)));
                auto& d_tok_off = *live_bufs.emplace_back(std::make_unique<Dev>(tok_off.size() * sizeof(int32_t)));
                auto& d_row_idx = *live_bufs.emplace_back(std::make_unique<Dev>(std::max<size_t>(1, row_idx.size()) * sizeof(int32_t)));
                auto& d_row_w = *live_bufs.emplace_back(std::make_unique<Dev>(std::max<size_t>(1, row_w.size()) * sizeof(float)));
                d_dx.put(dx.data(), dx.size() * sizeof(float));
                d_tok_ids.put(tok_ids.data(), tok_ids.size() * sizeof(int32_t));
                d_tok_off.put(tok_off.data(), tok_off.size() * sizeof(int32_t));
                d_row_idx.put(row_idx.data(), row_idx.size() * sizeof(int32_t));
                d_row_w.put(row_w.data(), row_w.size() * sizeof(float));

                p::moe_gather_add(d_dx.f(), d_tok_ids.i32(), d_tok_off.i32(), d_row_idx.i32(), d_row_w.f(),
                                  d_acc.f(), n_embd, n_tok, n_rows, acc_rows, stream);

                for (int i = 0; i < n_tok; ++i) {
                    const int t = tok_ids[size_t(i)];
                    for (int p_idx = tok_off[size_t(i)]; p_idx < tok_off[size_t(i + 1)]; ++p_idx) {
                        const int r = row_idx[size_t(p_idx)];
                        const double w = double(row_w[size_t(p_idx)]);
                        for (int c = 0; c < n_embd; ++c) {
                            ref[size_t(t) * size_t(n_embd) + size_t(c)] +=
                                w * double(dx[size_t(r) * size_t(n_embd) + size_t(c)]);
                        }
                    }
                }
            }
            ck(g::stream_synchronize(stream));
            live_bufs.clear();
            const auto got = d_acc.read(acc_init.size());
            int local_bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!near_1e5(got[i], ref[i])) {
                    if (local_bad < 4) {
                        std::fprintf(stderr, "moe_gather_add mismatch (opt=%d n_embd=%d idx=%zu): got=%.8g ref=%.8g\n",
                                     int(opt), n_embd, i, got[i], ref[i]);
                    }
                    ++local_bad;
                }
            }
            fails += local_bad;
        }
    }
    // 2. Unaligned sub-pointer fallback check (n_embd = 256, acc shifted by +1 float -> must take scalar kernel cleanly)
    g::metal::set_optimize(true);
    {
        const int n_embd = 256, n_tok = 3, n_rows = 5, acc_r = 6;
        std::vector<float> acc_raw(size_t(acc_r) * n_embd + 4, 0.25f);
        std::vector<float> dx_raw(size_t(n_rows) * n_embd + 4);
        for (size_t i = 0; i < dx_raw.size(); ++i) dx_raw[i] = float(std::sin(double(i) * 0.29));
        const std::vector<int32_t> tok_ids = {5, 1, 3};
        const std::vector<int32_t> tok_off = {0, 2, 2, 5};
        const std::vector<int32_t> row_idx = {4, 0, 2, 1, 3};
        const std::vector<float> row_w = {0.3f, 0.7f, 0.2f, 0.5f, 0.1f};
        Dev d_dx(dx_raw.size() * 4), d_acc(acc_raw.size() * 4);
        Dev d_ids(tok_ids.size() * 4), d_off(tok_off.size() * 4), d_ri(row_idx.size() * 4), d_rw(row_w.size() * 4);
        d_dx.put(dx_raw.data(), dx_raw.size() * 4);
        d_acc.put(acc_raw.data(), acc_raw.size() * 4);
        d_ids.put(tok_ids.data(), tok_ids.size() * 4);
        d_off.put(tok_off.data(), tok_off.size() * 4);
        d_ri.put(row_idx.data(), row_idx.size() * 4);
        d_rw.put(row_w.data(), row_w.size() * 4);
        p::moe_gather_add(d_dx.f() + 1, d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(),
                          d_acc.f() + 1, n_embd, n_tok, n_rows, acc_r, stream);
        // Zero-work early returns must be no-ops
        p::moe_gather_add(d_dx.f(), d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(), d_acc.f(), n_embd, 0, n_rows, acc_r, stream);
        p::moe_gather_add(d_dx.f(), d_ids.i32(), d_off.i32(), d_ri.i32(), d_rw.f(), d_acc.f(), n_embd, n_tok, 0, acc_r, stream);
        ck(g::stream_synchronize(stream));
        const auto got = d_acc.read(acc_raw.size());
        std::vector<double> ref(acc_raw.begin(), acc_raw.end());
        for (int i = 0; i < n_tok; ++i) {
            const int t = tok_ids[size_t(i)];
            for (int p_idx = tok_off[size_t(i)]; p_idx < tok_off[size_t(i + 1)]; ++p_idx) {
                const int r = row_idx[size_t(p_idx)];
                for (int c = 0; c < n_embd; ++c)
                    ref[1 + size_t(t) * n_embd + c] += double(row_w[size_t(p_idx)]) * double(dx_raw[1 + size_t(r) * n_embd + c]);
            }
        }
        for (size_t i = 0; i < ref.size(); ++i) fails += !near_1e5(got[i], ref[i]);
    }
    return fails;
}

static int test_gather_half(g::Stream stream) {
    int fails = 0;
    // 1. Vectorized v8 (n_embd=256, 2048, opt=true) and scalar f16 (n_embd=259 or opt=false), permuted + duplicate row_ids.
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n_embd : {256, 259, 2048}) {
            const int src_rows = 31;
            const int n_rows = 45;
            std::vector<uint16_t> src(size_t(src_rows) * size_t(n_embd));
            for (size_t i = 0; i < src.size(); ++i) {
                src[i] = static_cast<uint16_t>((i * 131u + uint32_t(n_embd) * 17u + (opt ? 7u : 3u)) & 0xFFFFu);
            }
            std::vector<int32_t> row_ids(static_cast<size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                row_ids[size_t(r)] = (r * 13 + (r / 5) * 3) % src_rows; // permuted + duplicate indices
            }
            row_ids[0] = src_rows - 1;
            row_ids[1] = 0;
            row_ids[2] = src_rows - 1; // explicit duplicate
            row_ids[3] = 0;            // explicit duplicate

            const size_t kPad = 16;
            const uint16_t kGuard = 0xA55Au;
            std::vector<uint16_t> dst_init(size_t(n_rows) * size_t(n_embd) + kPad, kGuard);
            Dev d_src(src.size() * 2), d_ids(row_ids.size() * 4), d_dst(dst_init.size() * 2);
            d_src.put(src.data(), src.size() * 2);
            d_ids.put(row_ids.data(), row_ids.size() * 4);
            d_dst.put(dst_init.data(), dst_init.size() * 2);

            p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, n_rows, src_rows, stream);
            ck(g::stream_synchronize(stream));

            std::vector<uint16_t> got(dst_init.size());
            ck(g::memcpy_sync(got.data(), d_dst.ptr, got.size() * 2, g::kDeviceToHost));
            for (int r = 0; r < n_rows; ++r) {
                const int sr = row_ids[size_t(r)];
                const size_t doff = size_t(r) * size_t(n_embd);
                const size_t soff = size_t(sr) * size_t(n_embd);
                if (std::memcmp(got.data() + doff, src.data() + soff, size_t(n_embd) * 2) != 0) ++fails;
            }
            for (size_t k = 0; k < kPad; ++k) {
                if (got[size_t(n_rows) * size_t(n_embd) + k] != kGuard) ++fails;
            }
        }
    }

    // 2. Unaligned +1 half sub-pointer scalar fallback (with optimize=true and n_embd%8==0) + zero-work early returns.
    {
        g::metal::set_optimize(true);
        const int n_embd = 64, src_rows = 9, n_rows = 11;
        const uint16_t kGuard = 0x5AA5u;
        std::vector<uint16_t> src_raw(size_t(src_rows) * size_t(n_embd) + 2, kGuard);
        for (size_t i = 0; i < size_t(src_rows) * size_t(n_embd); ++i) {
            src_raw[1 + i] = static_cast<uint16_t>((i * 257u + 19u) & 0xFFFFu);
        }
        std::vector<int32_t> row_ids = {8, 0, 5, 5, 2, 7, 1, 8, 3, 4, 6};
        std::vector<uint16_t> dst_raw(size_t(n_rows) * size_t(n_embd) + 2, kGuard);
        Dev d_src(src_raw.size() * 2), d_ids(row_ids.size() * 4), d_dst(dst_raw.size() * 2);
        d_src.put(src_raw.data(), src_raw.size() * 2);
        d_ids.put(row_ids.data(), row_ids.size() * 4);
        d_dst.put(dst_raw.data(), dst_raw.size() * 2);

        const uint16_t* src_u1 = static_cast<const uint16_t*>(d_src.ptr) + 1;
        uint16_t* dst_u1 = static_cast<uint16_t*>(d_dst.ptr) + 1;
        p::gather_half(src_u1, d_ids.i32(), dst_u1, n_embd, n_rows, src_rows, stream);
        // Zero-work early returns must be no-ops (even with null pointers / zero src_rows).
        p::gather_half(nullptr, nullptr, nullptr, n_embd, 0, 0, stream);
        p::gather_half(nullptr, nullptr, nullptr, 0, n_rows, 0, stream);
        p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, 0, src_rows, stream);
        p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, 0, n_rows, src_rows, stream);
        ck(g::stream_synchronize(stream));

        std::vector<uint16_t> got(dst_raw.size());
        ck(g::memcpy_sync(got.data(), d_dst.ptr, got.size() * 2, g::kDeviceToHost));
        if (got.front() != kGuard || got.back() != kGuard) ++fails;
        for (int r = 0; r < n_rows; ++r) {
            const int sr = row_ids[size_t(r)];
            if (std::memcmp(got.data() + 1 + size_t(r) * size_t(n_embd),
                            src_raw.data() + 1 + size_t(sr) * size_t(n_embd), size_t(n_embd) * 2) != 0)
                ++fails;
        }

        // Invalid args must throw std::invalid_argument.
        bool threw_src = false, threw_null = false;
        try { p::gather_half(d_src.ptr, d_ids.i32(), d_dst.ptr, n_embd, 1, 0, stream); }
        catch (const std::invalid_argument&) { threw_src = true; }
        try { p::gather_half(nullptr, d_ids.i32(), d_dst.ptr, n_embd, 1, src_rows, stream); }
        catch (const std::invalid_argument&) { threw_null = true; }
        if (!threw_src || !threw_null) ++fails;
    }
    return fails;
}

int main() {
    int fails = 0;
    g::Stream stream; ck(g::stream_create(&stream));
    // A GPU write through the mapped residual range must be visible at its CPU offset after sync.
    {
        float* host = nullptr;
        ck(g::malloc_host(&host, 32 * sizeof(float)));
        std::fill_n(host, 32, 1.f);
        auto* mapped = static_cast<float*>(g::metal_host_ptr(host + 4, 16 * sizeof(float)));
        if (!mapped || g::host_view(mapped) != host + 4 ||
            g::metal_host_ptr(host + 4, 29 * sizeof(float)) || g::metal_host_ptr(&fails, sizeof(fails))) {
            ++fails;
        } else {
            p::axpy(mapped, 2.f, mapped, 16, false, stream);
            ck(g::stream_synchronize(stream));
            for (int i = 0; i < 32; ++i) fails += host[i] != (i >= 4 && i < 20 ? 2.f : 1.f);
        }
        ck(g::free_host(host));
    }
    for(int n : {17,256,769,4096}) {
        const int rows=3, outputs=12, group=4, stride=n+7;
        std::vector<float> x(rows*3*n), w(outputs*n), scale(n), bias(n);
        for(size_t i=0;i<x.size();++i) x[i]=std::sin(double(i)*.37f);
        for(size_t i=0;i<w.size();++i) w[i]=std::cos(double(i)*.21f)*.03f;
        for(int i=0;i<n;++i) { scale[i]=.7f+.01f*(i%7); bias[i]=.01f*(i%3); }
        Dev dx(x.size()*4), dw(w.size()*4), ds(n*4), db(n*4), dy(rows*stride*4);
        dx.put(x.data(),x.size()*4); dw.put(w.data(),w.size()*4); ds.put(scale.data(),n*4); db.put(bias.data(),n*4);
        for(int kind=0;kind<2;++kind) {
            if(kind) p::layer_norm(dx.f(),ds.f(),db.f(),dy.f(),n,rows,1e-5,stream);
            else p::rms_norm(dx.f(),ds.f(),dy.f(),n,rows,1e-5,stream,stride);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*stride);
            for(int r=0;r<rows;++r) {
                double mean=0,ss=0;
                if(kind) { for(int i=0;i<n;++i) mean+=x[r*n+i]; mean/=n; }
                for(int i=0;i<n;++i) { double z=x[r*n+i]-mean; ss+=z*z; }
                for(int i=0;i<n;++i) fails+=!near(y[r*(kind?n:stride)+i],(x[r*n+i]-mean)/std::sqrt(ss/n+1e-5)*scale[i]+(kind?bias[i]:0));
            }
        }
        for(int bf=0;bf<2;++bf) {
            std::vector<uint16_t> bits(w.size()); std::vector<float> weights=w;
            if(bf) {
                for(size_t i=0;i<w.size();++i) { uint32_t v; std::memcpy(&v,&w[i],4); bits[i]=v>>16; v &= 0xffff0000; std::memcpy(&weights[i],&v,4); }
                dw.put(bits.data(),bits.size()*2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr),dx.f(),dy.f(),n,outputs,group,rows,stream);
            } else p::gemv_f32(dw.f(),dx.f(),dy.f(),n,outputs,group,rows,stream);
            ck(g::stream_synchronize(stream)); auto y=dy.read(rows*outputs);
            for(int r=0;r<rows;++r) for(int o=0;o<outputs;++o) {
                double sum=0; for(int i=0;i<n;++i) sum+=double(weights[o*n+i])*x[(r*3+o/group)*n+i];
                fails+=!near(y[r*outputs+o],sum);
            }
        }
        p::axpy(dx.f(),.25f,dy.f(),n,false,stream); p::axpy(dx.f(),.5f,dy.f(),n,true,stream);
        p::add_bias(db.f(),dy.f(),n,1,stream); p::softcap(dy.f(),n,2,stream);
        ck(g::stream_synchronize(stream)); auto y=dy.read(n);
        for(int i=0;i<n;++i) fails+=!near(y[i],2*std::tanh((.75*x[i]+bias[i])/2));
    }
    // Extended parity: poly_gemv_v4_{1,r2,r4,r8} (split-K, no=257) and poly_gemv_v4_sg_{1,r2,r4,r8}
    // (barrier-free multi-row, no=513 at ni=256 and ni=2048) with NaN-initialized output
    for (auto [ni, no] : {std::pair{2048, 257}, std::pair{256, 513}, std::pair{2048, 513}}) {
        std::vector<float> wf(size_t(no) * ni);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::cos(double(i) * 0.17 + ni) * 0.025f;
        std::vector<uint16_t> wbf(wf.size());
        std::vector<float> wf_bf(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) {
            uint32_t u; std::memcpy(&u, &wf[i], 4);
            wbf[i] = uint16_t(u >> 16);
            u &= 0xffff0000u;
            std::memcpy(&wf_bf[i], &u, 4);
        }
        Dev dwf(wf.size() * 4), dwbf(wbf.size() * 2);
        dwf.put(wf.data(), wf.size() * 4);
        dwbf.put(wbf.data(), wbf.size() * 2);
        for (bool opt : {false, true}) {
            g::metal::set_optimize(opt);
            for (int rows : {1, 2, 3, 4, 5, 8}) {
                std::vector<float> x(size_t(rows) * ni);
                for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.31 + rows);
                std::vector<float> nan_y(size_t(rows) * no, NAN);
                Dev dx(x.size() * 4), dy(nan_y.size() * 4);
                dx.put(x.data(), x.size() * 4);
                for (int bf = 0; bf < 2; ++bf) {
                    dy.put(nan_y.data(), nan_y.size() * 4);
                    if (bf) p::gemv_bf16(static_cast<uint16_t*>(dwbf.ptr), dx.f(), dy.f(), ni, no, no, rows, stream);
                    else p::gemv_f32(dwf.f(), dx.f(), dy.f(), ni, no, no, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto y = dy.read(size_t(rows) * no);
                    const auto& wr = bf ? wf_bf : wf;
                    for (int r = 0; r < rows; ++r) {
                        for (int o = 0; o < no; ++o) {
                            double sum = 0;
                            for (int i = 0; i < ni; ++i) sum += double(wr[size_t(o) * ni + i]) * x[size_t(r) * ni + i];
                            fails += !near(y[size_t(r) * no + o], sum);
                        }
                    }
                }
            }
        }
        g::metal::set_optimize(true);
    }
    // Extended parity: moe_sum (vectorized poly_moe_sum_v4 K=8 fast path, general K, and scalar fallback)
    for (bool opt : {false, true}) {
        g::metal::set_optimize(opt);
        for (int n : {17, 256, 2048}) {
            for (int used : {1, 4, 8, 10}) {
                for (int rows : {1, 2, 4}) {
                    std::vector<float> x(size_t(rows) * used * n);
                    std::vector<float> w(size_t(rows) * used);
                    std::vector<float> acc0(size_t(rows) * n);
                    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.23 + used);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.1f + 0.07f * std::cos(double(i) * 0.51);
                    for (size_t i = 0; i < acc0.size(); ++i) acc0[i] = std::cos(double(i) * 0.13) * 0.5f;
                    Dev dx(x.size() * 4), dw(w.size() * 4), dacc(acc0.size() * 4);
                    dx.put(x.data(), x.size() * 4);
                    dw.put(w.data(), w.size() * 4);
                    dacc.put(acc0.data(), acc0.size() * 4);
                    p::moe_sum(dx.f(), dw.f(), dacc.f(), n, used, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto got = dacc.read(acc0.size());
                    for (int r = 0; r < rows; ++r) {
                        for (int c = 0; c < n; ++c) {
                            double ref = acc0[size_t(r) * n + c];
                            for (int k = 0; k < used; ++k)
                                ref += double(w[size_t(r) * used + k]) * x[size_t(r * used + k) * n + c];
                            fails += !near(got[size_t(r) * n + c], ref);
                        }
                    }
                }
            }
        }
    }
    fails += test_route_rank_gated_and_consensus(stream);
    g::metal::set_optimize(true);
    fails += test_route_gate4(stream);
    fails += test_route_pruning(stream);
    fails += test_route_parallel_parity(stream);
    fails += test_moe_gather_add(stream);
    fails += test_gather_half(stream);
    // Vectorized poly_gemv_v4 shapes (Inkling router 2304->128, sink 2304->24, k_dyn/v_dyn 2304->32, odd no=13)
    struct GemvCase { int ni, no, group, rows; };
    for (GemvCase c : {GemvCase{2304, 128, 128, 1}, GemvCase{2304, 24, 24, 1}, GemvCase{2304, 32, 32, 1},
                       GemvCase{2304, 13, 13, 1}, GemvCase{2304, 128, 32, 3}, GemvCase{2304, 24, 8, 3}}) {
        const int ng = c.no / c.group;
        std::vector<float> x(size_t(c.rows) * ng * c.ni), w(size_t(c.no) * c.ni);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * .37);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(double(i) * .21) * .03;
        Dev dx(x.size() * 4), dw(w.size() * 4), dy(size_t(c.rows) * c.no * 4);
        dx.put(x.data(), x.size() * 4);
        for (int bf = 0; bf < 2; ++bf) {
            std::vector<float> weights = w;
            if (bf) {
                std::vector<uint16_t> bits(w.size());
                for (size_t i = 0; i < w.size(); ++i) {
                    uint32_t v; std::memcpy(&v, &w[i], 4);
                    bits[i] = uint16_t(v >> 16);
                    v &= 0xffff0000u;
                    std::memcpy(&weights[i], &v, 4);
                }
                dw.put(bits.data(), bits.size() * 2);
                p::gemv_bf16(static_cast<uint16_t*>(dw.ptr), dx.f(), dy.f(), c.ni, c.no, c.group, c.rows, stream);
            } else {
                dw.put(w.data(), w.size() * 4);
                p::gemv_f32(dw.f(), dx.f(), dy.f(), c.ni, c.no, c.group, c.rows, stream);
            }
            ck(g::stream_synchronize(stream));
            auto y = dy.read(size_t(c.rows) * c.no);
            for (int r = 0; r < c.rows; ++r)
                for (int o = 0; o < c.no; ++o) {
                    double sum = 0;
                    for (int i = 0; i < c.ni; ++i)
                        sum += double(weights[size_t(o) * c.ni + i]) * x[(size_t(r) * ng + o / c.group) * c.ni + i];
                    fails += !near(y[size_t(r) * c.no + o], sum);
                }
        }
    }
    // Large-n odd-stride vectorized poly_likeliest check (n=16387 -> multiple packed_float4 iters + scalar tail,
    // rows 1 & 3 start on odd float offsets verifying 4-byte packed_float4 alignment safety).
    {
        const int big_n = 16387, big_rows = 4;
        std::vector<float> bl(size_t(big_rows) * big_n, -6.0f);
        const int exp_big[big_rows] = {16386, 4099, 0, 8193};
        bl[size_t(0) * big_n + 16386] = 10.25f;
        bl[size_t(1) * big_n + 4099] = 9.0f;
        bl[size_t(1) * big_n + 12345] = 9.0f;  // tie across float4 chunks -> must pick 4099
        bl[size_t(2) * big_n + 0] = 7.5f;
        bl[size_t(2) * big_n + 16384] = 7.5f;  // tie with tail -> must pick 0
        bl[size_t(3) * big_n + 8193] = 11.0f;
        Dev d_bl(bl.size() * 4), d_bo(size_t(big_rows) * sizeof(p::Likeliest));
        d_bl.put(bl.data(), bl.size() * 4);
        p::likeliest_rows(d_bl.f(), big_n, big_rows, static_cast<p::Likeliest*>(d_bo.ptr), stream);
        ck(g::stream_synchronize(stream));
        std::vector<p::Likeliest> bo(static_cast<size_t>(big_rows));
        ck(g::memcpy_sync(bo.data(), d_bo.ptr, size_t(big_rows) * sizeof(p::Likeliest), g::kDeviceToHost));
        for (int r = 0; r < big_rows; ++r) {
            const float* row = bl.data() + size_t(r) * big_n;
            const float mx = row[exp_big[r]];
            double s = 0.0;
            for (int i = 0; i < big_n; ++i)
                if (row[i] > mx - 20.0f) s += std::exp(double(row[i] - mx));
            fails += (bo[size_t(r)].token != exp_big[r]);
            fails += !near(bo[size_t(r)].prob, 1.0 / s);
        }
    }
    // swiglu_clamp_half parity (separate gate & up buffers -> FP16 output, both finite clamp and +inf)
    {
        const int sn = 1024;
        std::vector<float> sg(sn), su(sn);
        for (int i = 0; i < sn; ++i) {
            sg[size_t(i)] = std::sin(0.17f * float(i)) * 4.5f;
            su[size_t(i)] = std::cos(0.23f * float(i)) * 4.5f;
        }
        Dev dg(sn * 4), du(sn * 4), d_ref(sn * 4), d_h(sn * 2), d_h_f32(sn * 4);
        dg.put(sg.data(), sn * 4);
        du.put(su.data(), sn * 4);
        for (float lim : {3.0f, std::numeric_limits<float>::infinity()}) {
            p::swiglu_clamp(dg.f(), du.f(), d_ref.f(), sn, lim, stream);
            const bool ok = p::swiglu_clamp_half(dg.f(), du.f(), d_h.ptr, sn, lim, stream);
            p::f16_to_f32(static_cast<const uint16_t*>(d_h.ptr), d_h_f32.f(), size_t(sn), stream);
            ck(g::stream_synchronize(stream));
            if (!ok) ++fails;
            const auto ref = d_ref.read(size_t(sn));
            const auto got = d_h_f32.read(size_t(sn));
            for (int i = 0; i < sn; ++i) {
                const float tol = 2e-3f + 2e-3f * std::fabs(ref[size_t(i)]);
                if (!(std::fabs(got[size_t(i)] - ref[size_t(i)]) <= tol)) ++fails;
            }
        }
    }
    g::metal::set_optimize(true);
    ck(g::stream_destroy(stream));
    std::printf("poly basic CPU-reference mismatches: %d\n",fails);
    return fails ? 1 : 0;
}
