// src/poly/route_test.cu - route_rows() against the hosts' routing: the same experts for every token, and the same
// weights up to a few units in the last place.  The host side is the architectures' route() written out once more
// (softmax: Qwen3.6, Gemma 4's with its scale and each expert's own; sigmoid with a bias: GLM 5.3 Flash and
// LFM2.5; sqrt of softplus with a bias: DeepSeek V4; sigmoid with the pick on the bare scores: Kolibri 1).  Random
// scores, and some tokens whose top scores tie.
//
// usage: poly_route_test   (exit 0: every pick the same and every weight close)
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace strata::poly;

// What the hosts do, gate 0 softmax / 1 sigmoid / 2 sqrt(softplus), as their route() functions have it.  `by`
// gets what the experts were picked by.
void host_route(const float* lg, int n_expert, int n_used, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int* ids, float* w, std::vector<float>& by) {
    std::vector<float> p(n_expert), pick(n_expert);
    double all = 0.0;
    float mx = -INFINITY;
    for (int e = 0; e < n_expert; ++e) mx = std::max(mx, lg[e] * in_scale);
    for (int e = 0; e < n_expert; ++e) {
        const float x = lg[e] * in_scale;
        // gate 3 (SIGMOID_LOGIT_ADD, Kolibri 1): the weight is the sigmoid of the score, the pick is on the score
        p[e] = gate == 0 ? std::exp(x - mx)
             : gate == 2 ? std::sqrt(x > 20.0f ? x : std::log(1.0f + std::exp(x)))
                         : 1.f / (1.f + std::exp(-x));
        all += p[e];
        pick[e] = (gate == 3 ? x : p[e]) + (bias ? bias[e] : 0.f);
    }
    by = pick;
    const float inv = gate == 0 ? (float) (1.0 / all) : 1.f;
    float sum = 0.f;
    for (int k = 0; k < n_used; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = p[best] * inv;
        sum += w[k];
    }
    for (int k = 0; k < n_used; ++k) {
        if (norm) w[k] /= std::max(sum, 6.103515625e-5f);
        if (escale) w[k] *= escale[ids[k]];
        if (w_scale != 0.f) w[k] *= w_scale;
    }
}

int check(int gate, int n_expert, int n_used, float in_scale, bool with_bias, bool with_escale, bool norm,
          float w_scale, std::mt19937& rng) {
    const int rows = 4096;
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg((size_t) rows * n_expert), bias(n_expert), escale(n_expert);
    for (float& x : lg) x = nd(rng);
    for (int t = 0; t < rows; t += 7)   // ties at the top: the lower expert goes first on both sides
        lg[(size_t) t * n_expert + 5] = lg[(size_t) t * n_expert + 9] = 9.f;
    for (float& b : bias) b = with_bias ? 0.05f * nd(rng) : 0.f;
    for (float& s : escale) s = 0.5f + std::abs(nd(rng)) * 0.1f;
    float *d_lg, *d_bias, *d_escale, *d_w;
    int32_t* d_ids;
    cudaMalloc(&d_lg, lg.size() * sizeof(float));
    cudaMalloc(&d_bias, n_expert * sizeof(float));
    cudaMalloc(&d_escale, n_expert * sizeof(float));
    cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t));
    cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_escale, escale.data(), n_expert * sizeof(float), cudaMemcpyHostToDevice);
    route_rows(d_lg, n_expert, n_used, rows, gate, in_scale, with_bias ? d_bias : nullptr,
               with_escale ? d_escale : nullptr, norm, w_scale, d_ids, d_w, nullptr);
    std::vector<int32_t> ids((size_t) rows * n_used);
    std::vector<float> w((size_t) rows * n_used);
    cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_lg), cudaFree(d_bias), cudaFree(d_escale), cudaFree(d_w), cudaFree(d_ids);
    // A pick may go the other way where two experts' scores are a rounding apart: the card's expf and the host's
    // std::exp differ in the last bit now and then (MSVC's more often than glibc's).  That is a tie, and the token's
    // later picks are not compared.
    int bad_ids = 0, ties = 0;
    double worst = 0.0;
    std::vector<int> hi(n_used);
    std::vector<float> hw(n_used), by;
    for (int t = 0; t < rows; ++t) {
        host_route(lg.data() + (size_t) t * n_expert, n_expert, n_used, gate, in_scale,
                   with_bias ? bias.data() : nullptr, with_escale ? escale.data() : nullptr, norm, w_scale, hi.data(),
                   hw.data(), by);
        for (int k = 0; k < n_used; ++k) {
            const size_t i = (size_t) t * n_used + k;
            if (ids[i] != hi[k]) {
                const double a = by[(size_t) hi[k]], b = by[(size_t) ids[i]];
                if (std::abs(a - b) <= 4e-7 * std::max(std::abs(a), std::abs(b))) ++ties;
                else ++bad_ids;
                break;
            }
            worst = std::max(worst, std::abs((double) w[i] - hw[k]) / std::max(1e-12, (double) std::abs(hw[k])));
        }
    }
    const bool ok = bad_ids == 0 && worst < 1e-5;
    std::printf("gate %d, %d experts, %d used: %d picks differ, %d rounding ties, weights within %.2g relative: %s\n",
                gate, n_expert, n_used, bad_ids, ties, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// #418 / #483: degenerate logit rows (all NaN, all -inf, or fewer than n_used finite entries) must never emit
// the sentinel expert id n_expert (or negative ids) and must never read escale[n_expert] out of bounds.
int check_degenerate(int gate, int n_expert, int n_used, float in_scale, bool with_bias, bool with_escale, bool norm,
                     float w_scale) {
    constexpr int rows = 4;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> lg((size_t) rows * n_expert, 0.f);
    // row 0: all NaN; row 1: all -inf; row 2: only 2 finite logits, rest NaN; row 3: only 1 finite logit, rest -inf
    for (int e = 0; e < n_expert; ++e) {
        lg[(size_t) 0 * n_expert + e] = qnan;
        lg[(size_t) 1 * n_expert + e] = -INFINITY;
        lg[(size_t) 2 * n_expert + e] = (e == 3 || e == 11) ? 1.5f : qnan;
        lg[(size_t) 3 * n_expert + e] = (e == 7) ? 2.0f : -INFINITY;
    }
    std::vector<float> bias((size_t) n_expert, 0.05f), escale((size_t) n_expert, 1.25f);
    float *d_lg = nullptr, *d_bias = nullptr, *d_escale = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    cudaMalloc(&d_lg, lg.size() * sizeof(float));
    cudaMalloc(&d_bias, bias.size() * sizeof(float));
    cudaMalloc(&d_escale, escale.size() * sizeof(float));
    cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t));
    cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_escale, escale.data(), escale.size() * sizeof(float), cudaMemcpyHostToDevice);
    route_rows(d_lg, n_expert, n_used, rows, gate, in_scale, with_bias ? d_bias : nullptr,
               with_escale ? d_escale : nullptr, norm, w_scale, d_ids, d_w, nullptr);
    std::vector<int32_t> ids((size_t) rows * n_used, -1);
    std::vector<float> w((size_t) rows * n_used, -1.f);
    cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_lg), cudaFree(d_bias), cudaFree(d_escale), cudaFree(d_w), cudaFree(d_ids);

    int bad = 0;
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const size_t i = (size_t) t * n_used + k;
            if (ids[i] < 0 || ids[i] >= n_expert) ++bad;
            // All-NaN row (0): every pick has valid distinct in-range id and zero weight.
            // All -inf row (1): gate 0 (softmax) and gate 3 (pick = -inf) also have zero weight;
            // gate 1 (sigmoid(-inf) == 0.0f) and gate 2 (sqrt(log(1+0)) == 0.0f) produce finite 0.0f picks, valid in range.
            if (t == 0 && w[i] != 0.0f) ++bad;
            if (t == 1 && (gate == 0 || gate == 3) && w[i] != 0.0f) ++bad;
            if (t == 2 && gate != 0 && k >= 2 && w[i] != 0.0f) ++bad;
            if (!std::isfinite(w[i])) ++bad;
        }
    }
    const bool ok = bad == 0;
    std::printf("degenerate gate %d, %d experts, %d used: %d invalid picks/weights: %s\n", gate, n_expert, n_used, bad,
                ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int check_rank_gated_consensus(int n_expert, int n_used, int rows, int k0, float vram_bias, float cons_bias,
                               std::mt19937& rng, int vram_mode = 0) {   // vram_mode: 0 mixed, 1 all cached, 2 none cached
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg((size_t) rows * n_expert);
    for (float& x : lg) x = nd(rng);
    for (int t = 0; t < rows; t += 3)
        if (n_expert > 9) lg[(size_t) t * n_expert + 5] = lg[(size_t) t * n_expert + 9] = 9.f;
    std::vector<uint8_t> in_vram((size_t) n_expert, 0);
    std::vector<const void*> slots_h((size_t) n_expert, nullptr);
    std::vector<float> bias_h((size_t) n_expert, 0.f);
    for (int e = 0; e < n_expert; ++e) {
        if (vram_mode == 1 || (vram_mode == 0 && (e * 7 + 3) % 10 < 3)) {
            in_vram[(size_t) e] = 1;
            slots_h[(size_t) e] = reinterpret_cast<const void*>(uintptr_t(0x100000 + e * 64));
            bias_h[(size_t) e] = vram_bias;
        }
    }
    float *d_lg, *d_bias, *d_w;
    const void** d_slots;
    int32_t* d_ids;
    cudaMalloc(&d_lg, lg.size() * sizeof(float));
    cudaMalloc(&d_bias, bias_h.size() * sizeof(float));
    cudaMalloc(&d_slots, slots_h.size() * sizeof(void*));
    cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t));
    cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, bias_h.data(), bias_h.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, slots_h.data(), slots_h.size() * sizeof(void*), cudaMemcpyHostToDevice);

    if (cons_bias > 0.f) {
        route_rows_consensus(d_lg, d_slots, n_expert, n_used, rows, 1.f, vram_bias, cons_bias, k0, true, 0.f,
                             d_ids, d_w, nullptr);
    } else {
        route_rows(d_lg, n_expert, n_used, rows, kGateSoftmaxLogitAdd, 1.f, d_bias, nullptr, true, 0.f,
                   d_ids, d_w, nullptr, 0, 0.f, 2, false, nullptr, k0);
    }
    std::vector<int32_t> ids((size_t) rows * n_used);
    std::vector<float> w((size_t) rows * n_used);
    cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), d_w, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_lg), cudaFree(d_bias), cudaFree(d_slots), cudaFree(d_w), cudaFree(d_ids);

    int bad_ids = 0;
    double worst = 0.0;
    for (int r0 = 0; r0 < rows; r0 += 16) {
        const int m = std::min(16, rows - r0);
        std::vector<uint8_t> forced((size_t) n_expert, 0);
        std::vector<std::vector<int>> h_ids((size_t) m, std::vector<int>((size_t) n_used));
        std::vector<float> pick((size_t) n_expert);
        for (int t = 0; t < m; ++t) {
            const float* row = lg.data() + (size_t) (r0 + t) * n_expert;
            for (int e = 0; e < n_expert; ++e) pick[(size_t) e] = row[e];
            for (int k = 0; k < k0; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e) if (pick[(size_t) e] > pick[(size_t) best]) best = e;
                h_ids[(size_t) t][(size_t) k] = best;
                pick[(size_t) best] = -INFINITY;
                if (cons_bias > 0.f && !in_vram[(size_t) best]) forced[(size_t) best] = 1;
            }
        }
        for (int t = 0; t < m; ++t) {
            const float* row = lg.data() + (size_t) (r0 + t) * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const float b = in_vram[(size_t) e] ? vram_bias : (forced[(size_t) e] ? cons_bias : 0.f);
                pick[(size_t) e] = row[e] + b;
            }
            for (int k = 0; k < k0; ++k) pick[(size_t) h_ids[(size_t) t][(size_t) k]] = -INFINITY;
            for (int k = k0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_expert; ++e) if (pick[(size_t) e] > pick[(size_t) best]) best = e;
                h_ids[(size_t) t][(size_t) k] = best;
                pick[(size_t) best] = -INFINITY;
            }
            if (k0 > 0 && k0 < n_used) {
                std::sort(h_ids[(size_t) t].begin() + k0, h_ids[(size_t) t].end(), [&](int a, int b) {
                    return row[a] != row[b] ? row[a] > row[b] : a < b;
                });
            }
            float mx = row[h_ids[(size_t) t][0]], sum = 0.f;
            for (int k = 1; k < n_used; ++k) mx = std::max(mx, row[h_ids[(size_t) t][(size_t) k]]);
            std::vector<float> hw((size_t) n_used);
            for (int k = 0; k < n_used; ++k) sum += hw[(size_t) k] = std::exp(row[h_ids[(size_t) t][(size_t) k]] - mx);
            for (int k = 0; k < n_used; ++k) hw[(size_t) k] /= std::max(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                const size_t idx = (size_t) (r0 + t) * n_used + k;
                if (ids[idx] != h_ids[(size_t) t][(size_t) k]) ++bad_ids;
                worst = std::max(worst, std::abs((double) w[idx] - hw[(size_t) k]) / std::max(1e-12, (double) hw[(size_t) k]));
            }
        }
    }
    const bool ok = bad_ids == 0 && worst < 1e-5;
    std::printf("%s, %d experts, %d used, rows=%d, k0=%d, vb=%.1f, cb=%.1f: %d picks differ, weights within %.2g: %s\n",
                cons_bias > 0.f ? "consensus" : "rank_gated", n_expert, n_used, rows, k0, vram_bias, cons_bias,
                bad_ids, worst, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int check_nan_safety() {
    constexpr int n_expert = 256;
    constexpr int n_used = 8;
    constexpr int rows = 5;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    std::vector<float> h_logits((size_t) rows * n_expert, 0.0f);
    // Row 0: all NaN
    for (int e = 0; e < n_expert; ++e) h_logits[0 * n_expert + e] = qnan;
    // Row 1: all -INFINITY
    for (int e = 0; e < n_expert; ++e) h_logits[1 * n_expert + e] = ninf;
    // Row 2: 3 finite entries (including negative), rest NaN
    for (int e = 0; e < n_expert; ++e) h_logits[2 * n_expert + e] = qnan;
    h_logits[2 * n_expert + 7] = -2.0f;
    h_logits[2 * n_expert + 42] = 5.0f;
    h_logits[2 * n_expert + 200] = 3.0f;
    // Row 3: +INFINITY + finite
    for (int e = 0; e < n_expert; ++e) h_logits[3 * n_expert + e] = float(e) * 0.01f;
    h_logits[3 * n_expert + 13] = pinf;
    // Row 4: all finite (strictly increasing -> top-8 must be 255..248)
    for (int e = 0; e < n_expert; ++e) h_logits[4 * n_expert + e] = float(e) * 0.05f;

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t) rows * n_used * sizeof(int32_t));
    cudaMalloc(&d_w, (size_t) rows * n_used * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    int bad = 0;
    const struct {
        int gate;
        int k0;
    } cases[] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {kGateSoftmaxLogitAdd, 0}, {kGateSoftmaxLogitAdd, 2}};
    for (const auto& tc : cases) {
        route_rows(d_logits, n_expert, n_used, rows, tc.gate, 1.0f, nullptr, nullptr, true, 0.0f, d_ids, d_w,
                   nullptr, 0, 0.0f, 2, false, nullptr, tc.k0);
        std::vector<int32_t> h_ids((size_t) rows * n_used);
        std::vector<float> h_w((size_t) rows * n_used);
        cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen((size_t) n_expert, 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = h_ids[(size_t) r * n_used + k];
                const float wt = h_w[(size_t) r * n_used + k];
                if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(wt)) {
                    std::printf("nan_safety FAIL (gate=%d k0=%d row=%d k=%d): id=%d w=%.6g\n",
                                tc.gate, tc.k0, r, k, id, wt);
                    ++bad;
                } else {
                    seen[(size_t) id] = 1;
                }
            }
        }
        // Row 2 for gate 4: the 3 finite experts (42, 200, 7) must all beat NaN fallbacks (including -2.0f)
        if (tc.gate == kGateSoftmaxLogitAdd) {
            if (h_ids[2 * n_used + 0] != 42 || h_ids[2 * n_used + 1] != 200 || h_ids[2 * n_used + 2] != 7) {
                std::printf("nan_safety FAIL gate4 row2 finite order (k0=%d): got %d,%d,%d want 42,200,7\n",
                            tc.k0, h_ids[2 * n_used + 0], h_ids[2 * n_used + 1], h_ids[2 * n_used + 2]);
                ++bad;
            }
            // Row 3 (+INFINITY at expert 13): must pick 13 first with weight ~1.0 (never NaN)
            if (h_ids[3 * n_used + 0] != 13 || std::abs(h_w[3 * n_used + 0] - 1.0f) > 1e-5f) {
                std::printf("nan_safety FAIL gate4 row3 +inf (k0=%d): got id=%d w=%.6g want id=13 w=1\n",
                            tc.k0, h_ids[3 * n_used + 0], h_w[3 * n_used + 0]);
                ++bad;
            }
        }
        // Row 4 finite check: top-8 experts must be 255, 254, ..., 248 in order
        for (int k = 0; k < n_used; ++k) {
            if (h_ids[4 * n_used + k] != n_expert - 1 - k) {
                std::printf("nan_safety FAIL finite order (gate=%d k0=%d k=%d): got %d want %d\n",
                            tc.gate, tc.k0, k, h_ids[4 * n_used + k], n_expert - 1 - k);
                ++bad;
            }
        }
    }
    // Consensus routing NaN / -inf / +inf safety (both k0=0 and k0=2, with slots and without slots)
    std::vector<const void*> slots_h((size_t) n_expert, nullptr);
    for (int e = 0; e < n_expert; ++e) {
        if ((e * 7 + 3) % 10 < 3) slots_h[(size_t) e] = reinterpret_cast<const void*>(uintptr_t(0x100000 + e * 64));
    }
    const void** d_slots = nullptr;
    cudaMalloc(&d_slots, slots_h.size() * sizeof(void*));
    cudaMemcpy(d_slots, slots_h.data(), slots_h.size() * sizeof(void*), cudaMemcpyHostToDevice);
    const struct {
        int k0;
        float vb;
        float cb;
        bool use_slots;
    } c_cases[] = {
        {0, 0.0f, 0.0f, false},
        {2, 0.0f, 0.0f, false},
        {2, 1.0f, 0.8f, true},
        {2, 0.0f, 1.2f, true},
    };
    for (const auto& cc : c_cases) {
        route_rows_consensus(d_logits, cc.use_slots ? d_slots : nullptr, n_expert, n_used, rows, 1.0f,
                             cc.vb, cc.cb, cc.k0, true, 0.0f, d_ids, d_w, nullptr);
        std::vector<int32_t> h_ids((size_t) rows * n_used);
        std::vector<float> h_w((size_t) rows * n_used);
        cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> seen((size_t) n_expert, 0);
            for (int k = 0; k < n_used; ++k) {
                const int32_t id = h_ids[(size_t) r * n_used + k];
                const float wt = h_w[(size_t) r * n_used + k];
                if (id < 0 || id >= n_expert || seen[(size_t) id] || !std::isfinite(wt)) {
                    std::printf("consensus nan_safety FAIL (k0=%d vb=%.1f cb=%.1f row=%d k=%d): id=%d w=%.6g\n",
                                cc.k0, cc.vb, cc.cb, r, k, id, wt);
                    ++bad;
                } else {
                    seen[(size_t) id] = 1;
                }
            }
        }
        // Row 2 (3 finite entries 42:5.0, 200:3.0, 7:-2.0 + rest NaN): finite experts must occupy top 3 slots
        if (h_ids[2 * n_used + 0] != 42 || h_ids[2 * n_used + 1] != 200 || h_ids[2 * n_used + 2] != 7) {
            std::printf("consensus nan_safety FAIL row2 finite order (k0=%d vb=%.1f cb=%.1f): got %d,%d,%d want 42,200,7\n",
                        cc.k0, cc.vb, cc.cb, h_ids[2 * n_used + 0], h_ids[2 * n_used + 1], h_ids[2 * n_used + 2]);
            ++bad;
        }
        // Row 3 (+INFINITY at expert 13): must pick 13 first with weight ~1.0 (never NaN)
        if (h_ids[3 * n_used + 0] != 13 || std::abs(h_w[3 * n_used + 0] - 1.0f) > 1e-5f) {
            std::printf("consensus nan_safety FAIL row3 +inf (k0=%d vb=%.1f cb=%.1f): got id=%d w=%.6g want id=13 w=1\n",
                        cc.k0, cc.vb, cc.cb, h_ids[3 * n_used + 0], h_w[3 * n_used + 0]);
            ++bad;
        }
        // Row 4 (unbiased case): finite top-8 parity must stay exact
        if (cc.vb == 0.0f && cc.cb == 0.0f) {
            for (int k = 0; k < n_used; ++k) {
                if (h_ids[4 * n_used + k] != n_expert - 1 - k) {
                    std::printf("consensus nan_safety FAIL finite order (k0=%d k=%d): got %d want %d\n",
                                cc.k0, k, h_ids[4 * n_used + k], n_expert - 1 - k);
                    ++bad;
                }
            }
        }
    }
    cudaFree(d_slots), cudaFree(d_w), cudaFree(d_ids), cudaFree(d_logits);
    std::printf("nan_safety (gates=0/1/2/3/4+consensus, k0=0/2, NaN/-inf/+inf/finite): %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    int bad = 0;
    bad += check(0, 256, 8, 1.f, false, false, true, 0.f, rng);                     // Qwen3.6
    bad += check(0, 128, 8, 1.f / std::sqrt(2816.f), false, true, true, 0.f, rng);  // Gemma 4
    bad += check(1, 256, 8, 1.f, true, false, true, 2.5f, rng);                    // GLM 5.3 Flash
    bad += check(2, 256, 6, 1.f, true, false, true, 1.5f, rng);                    // DeepSeek V4
    bad += check(1, 64, 4, 1.f, true, false, true, 0.f, rng);                      // LFM2.5-24B-A2B
    bad += check(3, 384, 6, 1.f, true, false, false, 0.f, rng);                    // Kolibri 1
    bad += check_degenerate(0, 128, 8, 1.f / std::sqrt(2816.f), false, true, true, 0.f);
    bad += check_degenerate(1, 128, 8, 1.f, true, false, true, 8.0f);              // Inkling 2 Mini
    bad += check_degenerate(2, 256, 6, 1.f, true, false, true, 1.5f);
    bad += check_degenerate(3, 384, 6, 1.f, true, false, false, 0.f);
    bad += check_rank_gated_consensus(256, 8, 16, 2, 1.0f, 0.0f, rng);             // Qwen4 rank-gated
    bad += check_rank_gated_consensus(256, 8, 4, 2, 1.0f, 1.0f, rng);              // Qwen4 consensus (R=4)
    bad += check_rank_gated_consensus(256, 8, 16, 2, 0.0f, 1.2f, rng);             // Qwen4 pure consensus (R=16)
    // Edges: rows spanning two 16-row chunks, one row, k0 = 1 and k0 = n_used (nothing biased), no experts to spare
    // (n_expert == n_used), every expert cached, none cached, cache-bias 0 with consensus on.
    bad += check_rank_gated_consensus(256, 8, 33, 2, 1.0f, 1.0f, rng);
    bad += check_rank_gated_consensus(256, 8, 1, 2, 1.0f, 1.0f, rng);
    bad += check_rank_gated_consensus(256, 8, 16, 1, 1.0f, 1.0f, rng);
    bad += check_rank_gated_consensus(256, 8, 16, 8, 1.0f, 1.0f, rng);
    bad += check_rank_gated_consensus(8, 8, 4, 2, 1.0f, 1.0f, rng);
    bad += check_rank_gated_consensus(8, 8, 4, 2, 1.0f, 0.0f, rng);
    bad += check_rank_gated_consensus(256, 8, 16, 2, 1.0f, 1.0f, rng, 1);          // all cached
    bad += check_rank_gated_consensus(256, 8, 16, 2, 1.0f, 1.0f, rng, 2);          // none cached
    bad += check_rank_gated_consensus(256, 8, 16, 2, 1.0f, 0.0f, rng, 1);
    bad += check_rank_gated_consensus(256, 8, 16, 2, 1.0f, 0.0f, rng, 2);
    bad += check_rank_gated_consensus(256, 8, 16, 2, 0.0f, 0.0f, rng);             // cache-bias 0: plain Top-K
    bad += check_rank_gated_consensus(64, 6, 16, 3, 0.5f, 0.5f, rng);              // 64 experts: PER = 2
    // More experts requested than exist, or a bad rank, is refused.
    {
        float *d_lg = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_lg, 4 * 4 * sizeof(float));
        cudaMalloc(&d_w, 8 * sizeof(float));
        cudaMalloc(&d_ids, 8 * sizeof(int32_t));
        const auto throws = [&](auto fn) {
            try {
                fn();
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        const bool a = throws([&] { route_rows_consensus(d_lg, nullptr, 4, 8, 1, 1.f, 1.f, 1.f, 2, true, 0.f, d_ids, d_w, nullptr); });
        const bool b = throws([&] { route_rows_consensus(d_lg, nullptr, 4, 2, 1, 1.f, 1.f, 1.f, 3, true, 0.f, d_ids, d_w, nullptr); });
        const bool c = throws([&] { route_rows(d_lg, 4, 2, 1, kGateSoftmaxLogitAdd, 1.f, nullptr, nullptr, true, 0.f, d_ids, d_w, nullptr, 0, 0.f, 2, false, nullptr, -1); });
        cudaFree(d_lg), cudaFree(d_w), cudaFree(d_ids);
        std::printf("invalid shapes refused (n_used > n_expert, rank > n_used, negative rank): %s\n", a && b && c ? "ok" : "FAIL");
        bad += a && b && c ? 0 : 1;
    }
    bad += check_nan_safety();
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("CUDA error\n");
        return 2;
    }
    return bad ? 1 : 0;
}
