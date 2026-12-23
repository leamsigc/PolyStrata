// metal/poly_tests/qsa_gate_half_parity.cpp - Bit-for-bit parity & Metal ICB Graph
// capture/replay for q4_qsa_merge_gate_half_kernel (q4_qsa_merge_gate_half_raw and
// q4_qsa_attend_gated_half_raw).
//
// Runs live GPU parity on BOTH Apple9 (M4) and Apple10 against stock q4_qsa_merge_raw +
// mul_sigmoid + df2_f32_to_half_raw and stock q4_qsa_attend + mul_sigmoid + df2_f32_to_half_raw.
#include "test_utils.hpp"
#include "../src/poly/dflash2_a10_test.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace strata::poly::metal_detail {
void q4_qsa_merge_raw(const float* part_acc, const float* part_m, const float* part_l,
                      float* out, int n_chunks, int dim, int n_head, int rows, void* stream);
void q4_qsa_merge_gate_half_raw(const float* part_acc, const float* part_m, const float* part_l,
                                const float* qg, void* out_xh, int n_chunks, int dim, int n_head,
                                int rows, void* stream);
bool q4_qsa_attend_gated_half_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                  const float* qg, void* out_xh, float* part_buf, size_t part_floats,
                                  int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream);
}

namespace {

inline int fp16_ordered(uint16_t h) {
    const int mag = int(h & 0x7FFFu);
    return (h & 0x8000u) ? -mag : mag;
}

int compare_f16_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref,
                     int max_ulp_tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    int max_ulp = 0;
    size_t diffs = 0;
    size_t nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float gf = ggml_fp16_to_fp32(got[i]);
        if (!std::isfinite(gf)) ++nonfin;
        if (got[i] != ref[i]) {
            ++diffs;
            const int ulp = std::abs(fp16_ordered(got[i]) - fp16_ordered(ref[i]));
            max_ulp = std::max(max_ulp, ulp);
        }
    }
    if (nonfin > 0 || max_ulp > max_ulp_tol) {
        std::printf("FAIL %s: nonfin=%zu diffs=%zu max_ulp=%d (tol=%d)\n",
                    label, nonfin, diffs, max_ulp, max_ulp_tol);
        return 1;
    }
    return 0;
}

int test_merge_gate_half_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int dim = 256;
    const int n_head = 16;
    const int d_inner = n_head * dim;
    const int row_cases[] = {1, 4, 8, 12, 16, 20, 24, 32};
    const int split_cases[] = {1, 4, 8};

    std::uniform_real_distribution<float> adist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> mdist(-5.0f, 5.0f);
    std::uniform_real_distribution<float> ldist(0.1f, 8.0f);
    std::uniform_real_distribution<float> gdist(-4.0f, 4.0f);

    for (int rows : row_cases) {
        for (int n_splits : split_cases) {
            const size_t acc_n = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
            const size_t ml_n = size_t(rows) * size_t(n_head) * size_t(n_splits);
            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t qg_n = size_t(rows) * size_t(2 * d_inner);

            std::vector<float> h_acc(acc_n);
            std::vector<float> h_m(ml_n);
            std::vector<float> h_l(ml_n);
            std::vector<float> h_qg(qg_n);
            for (float& v : h_acc) v = adist(rng);
            for (float& v : h_m) v = mdist(rng);
            for (float& v : h_l) v = ldist(rng);
            for (float& v : h_qg) v = gdist(rng);

            // Inject edge cases:
            // 1) All-empty splits for head 0 on row 0 -> must produce exact 0.0h
            for (int c = 0; c < n_splits; ++c) {
                h_m[size_t(c)] = -std::numeric_limits<float>::infinity();
                h_l[size_t(c)] = 0.0f;
                for (int d = 0; d < dim; ++d) h_acc[size_t(c) * size_t(dim) + size_t(d)] = 0.0f;
            }
            // 2) Partial empty splits + extreme values (> 65504 and < -65504) on head 1 -> must clamp cleanly
            if (n_head >= 2) {
                const size_t ml_base = size_t(n_splits);
                h_m[ml_base] = 0.0f;
                h_l[ml_base] = 1.0f;
                for (int c = 1; c < n_splits; ++c) {
                    h_m[ml_base + size_t(c)] = -std::numeric_limits<float>::infinity();
                    h_l[ml_base + size_t(c)] = 0.0f;
                }
                const size_t a_base = size_t(n_splits) * size_t(dim);
                h_acc[a_base + 0] = 120000.0f;
                h_acc[a_base + 1] = -120000.0f;
                h_qg[size_t(2 * dim) + size_t(dim) + 0] = 20.0f;
                h_qg[size_t(2 * dim) + size_t(dim) + 1] = 20.0f;
            }

            Buffer d_acc(h_acc), d_m(h_m), d_l(h_l), d_qg(h_qg);
            Buffer d_ref_f32(out_n * sizeof(float));
            Buffer d_ref_xh(out_n * sizeof(uint16_t));
            Buffer d_got_xh(out_n * sizeof(uint16_t));
            ck(g::memset_device(d_got_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));

            // Reference: q4_qsa_merge_raw -> mul_sigmoid -> df2_f32_to_half_raw
            md::q4_qsa_merge_raw(d_acc.as<float>(), d_m.as<float>(), d_l.as<float>(),
                                 d_ref_f32.as<float>(), n_splits, dim, n_head, rows, s);
            p::mul_sigmoid(d_ref_f32.as<float>(), d_qg.as<float>() + dim, dim, rows * n_head, 2 * dim, false, s);
            md::df2_f32_to_half_raw(d_ref_f32.as<float>(), d_ref_xh.ptr, int64_t(out_n), s);

            // Fused kernel: q4_qsa_merge_gate_half_raw
            md::q4_qsa_merge_gate_half_raw(d_acc.as<float>(), d_m.as<float>(), d_l.as<float>(),
                                           d_qg.as<float>(), d_got_xh.ptr, n_splits, dim, n_head, rows, s);
            ck(g::stream_synchronize(s));

            auto got = d_got_xh.read<uint16_t>(out_n);
            auto ref = d_ref_xh.read<uint16_t>(out_n);

            // Verify empty head 0 is exact +0.0h (0x0000) and clamped elements are exact ±65504.0h
            for (int d = 0; d < dim; ++d) {
                if (got[size_t(d)] != 0u) {
                    std::printf("FAIL merge_gate_half empty split rows=%d ns=%d d=%d got=0x%04x\n",
                                rows, n_splits, d, got[size_t(d)]);
                    ++bad;
                    break;
                }
            }
            if (got[size_t(dim) + 0] != 0x7BFFu || got[size_t(dim) + 1] != 0xFBFFu) {
                std::printf("FAIL merge_gate_half clamp rows=%d ns=%d got=[0x%04x, 0x%04x]\n",
                            rows, n_splits, got[size_t(dim) + 0], got[size_t(dim) + 1]);
                ++bad;
            }

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "merge_gate_half(M=%d,splits=%d)", rows, n_splits);
            bad += compare_f16_bits(got, ref, /*max_ulp_tol=*/0, lbl);
        }
    }
    std::printf("merge_gate_half_parity (bit-exact across M=1..32, splits=1,4,8): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_attend_gated_half_e2e_and_graph(g::Stream s, std::mt19937& rng) {
    struct FastOffGuard {
        FastOffGuard() { p::metal_qsa_a10_fast_set_override(0); }
        ~FastOffGuard() { p::metal_qsa_a10_fast_set_override(-1); }
    } fast_off_guard;
    int bad = 0;
    const int dim = 256, n_head = 16, n_kv = 2, rows = 8, sel_cap = 512, n_cells = 1024;
    const int d_inner = n_head * dim;
    const float scale = 1.0f / std::sqrt(float(dim));
    const size_t out_n = size_t(rows) * size_t(d_inner);
    const size_t part_floats = size_t(rows) * size_t(n_head) * 16u * size_t(dim + 2);

    std::uniform_real_distribution<float> fdist(-0.6f, 0.6f);
    std::vector<float> h_q(out_n), h_qg(out_n * 2u);
    for (float& v : h_q) v = fdist(rng);
    for (float& v : h_qg) v = fdist(rng) * 3.0f;

    Buffer d_q(h_q), d_qg(h_qg);
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_ref_f32(out_n * sizeof(float));
    Buffer d_ref_xh(out_n * sizeof(uint16_t));
    Buffer d_got_xh(out_n * sizeof(uint16_t));

    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool is_q8 = (kv_mode == 0);
        const size_t k_cs = size_t(n_kv) * size_t(dim);
        const size_t k_ss = k_cs >> 5;

        std::vector<int8_t> k_c, v_c;
        std::vector<uint16_t> k_s, v_s, k_f16, v_f16;
        if (is_q8) {
            k_c.resize(size_t(n_cells) * k_cs);
            v_c.resize(size_t(n_cells) * k_cs);
            k_s.resize(size_t(n_cells) * k_ss);
            v_s.resize(size_t(n_cells) * k_ss);
            std::uniform_int_distribution<int> cd(-127, 127);
            std::uniform_real_distribution<float> sd(0.002f, 0.015f);
            for (auto& c : k_c) c = int8_t(cd(rng));
            for (auto& c : v_c) c = int8_t(cd(rng));
            for (auto& sc : k_s) sc = ggml_fp32_to_fp16(sd(rng));
            for (auto& sc : v_s) sc = ggml_fp32_to_fp16(sd(rng));
        } else {
            k_f16.resize(size_t(n_cells) * k_cs);
            v_f16.resize(size_t(n_cells) * k_cs);
            for (auto& v : k_f16) v = ggml_fp32_to_fp16(fdist(rng));
            for (auto& v : v_f16) v = ggml_fp32_to_fp16(fdist(rng));
        }

        Buffer d_k(std::max<size_t>(64, is_q8 ? k_c.size() : k_f16.size() * 2u));
        Buffer d_v(std::max<size_t>(64, is_q8 ? v_c.size() : v_f16.size() * 2u));
        Buffer d_ks(std::max<size_t>(64, is_q8 ? k_s.size() * 2u : 64u));
        Buffer d_vs(std::max<size_t>(64, is_q8 ? v_s.size() * 2u : 64u));
        if (is_q8) {
            d_k.put(k_c.data(), k_c.size());
            d_v.put(v_c.data(), v_c.size());
            d_ks.put(k_s.data(), k_s.size() * 2u);
            d_vs.put(v_s.data(), v_s.size() * 2u);
        } else {
            d_k.put(k_f16.data(), k_f16.size() * 2u);
            d_v.put(v_f16.data(), v_f16.size() * 2u);
        }
        p::Kvq8 kq8 = is_q8 ? p::Kvq8{d_k.as<int8_t>(), d_ks.as<uint16_t>(), k_cs} : p::Kvq8{};
        p::Kvq8 vq8 = is_q8 ? p::Kvq8{d_v.as<int8_t>(), d_vs.as<uint16_t>(), k_cs} : p::Kvq8{};
        const uint16_t* kf16 = is_q8 ? nullptr : d_k.as<uint16_t>();
        const uint16_t* vf16 = is_q8 ? nullptr : d_v.as<uint16_t>();

        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        std::vector<int32_t> h_cnt(size_t(rows), 0);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));

        // Capture ICB graph for q4_qsa_attend_gated_half_raw and replay 3x with dynamic sel_count/sel_ids
        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool ok = md::q4_qsa_attend_gated_half_raw(
            d_q.as<float>(), kf16, vf16, kq8, vq8, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            d_qg.as<float>(), d_got_xh.ptr, d_part.as<float>(), part_floats,
            dim, n_head, n_kv, rows, scale, 0, s);
        ck(g::end_capture(s, &graph));
        if (!ok || !graph) {
            std::printf("FAIL attend_gated_half capture (q8=%d)\n", int(is_q8));
            return bad + 1;
        }
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        std::uniform_int_distribution<int> id_dist(0, n_cells - 1);
        const int cnts[3][8] = {
            {0, 1, 7, 64, 128, 255, 512, 33},
            {512, 0, 65, 19, 300, 1, 444, 64},
            {17, 256, 511, 0, 12, 99, 128, 512},
        };
        for (int it = 0; it < 3; ++it) {
            for (int r = 0; r < rows; ++r) {
                h_cnt[r] = cnts[it][r];
                for (int j = 0; j < h_cnt[r]; ++j) {
                    h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                }
            }
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
            ck(g::memset_device(d_got_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));

            ck(g::graph_launch(exec, s));
            // Stock baseline: q4_qsa_attend -> mul_sigmoid -> df2_f32_to_half_raw
            p::q4_qsa_attend(d_q.as<float>(), kf16, vf16, kq8, vq8,
                             d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                             d_ref_f32.as<float>(), d_part.as<float>(), part_floats,
                             dim, n_head, n_kv, rows, scale, 0, s);
            p::mul_sigmoid(d_ref_f32.as<float>(), d_qg.as<float>() + dim, dim, rows * n_head, 2 * dim, false, s);
            md::df2_f32_to_half_raw(d_ref_f32.as<float>(), d_ref_xh.ptr, int64_t(out_n), s);
            ck(g::stream_synchronize(s));

            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "attend_gated_half_graph(q8=%d,it=%d)", int(is_q8), it);
            bad += compare_f16_bits(d_got_xh.read<uint16_t>(out_n), d_ref_xh.read<uint16_t>(out_n),
                                    /*max_ulp_tol=*/0, lbl);
        }
        ck(g::graph_exec_destroy(exec));
    }
    std::printf("attend_gated_half_e2e_and_graph (FP16 & Q8_0, 3x ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    std::mt19937 rng(0x6A7E16u);

    int bad = 0;
    bad += test_merge_gate_half_parity(s, rng);
    bad += test_attend_gated_half_e2e_and_graph(s, rng);

    ck(g::stream_destroy(s));
    std::printf("poly_qsa_gate_half_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
