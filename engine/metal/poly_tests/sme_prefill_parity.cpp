// poly_tests/sme_prefill_parity.cpp - Unit parity & M4 SME2 speed benchmark for cpu_experts_sme.
#include "cpu_experts_sme.hpp"

#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace q = strata::quant;
using Clock = std::chrono::steady_clock;

namespace {

std::vector<uint8_t> make_random_nvfp4(int rows, int cols, std::mt19937& rng, bool all_codes = true) {
    const size_t row_b = q::row_bytes((int) q::Type::NVFP4, cols);
    std::vector<uint8_t> buf((size_t) rows * row_b);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(rng());
    const size_t n_blocks = buf.size() / 36;
    if (all_codes) {
        // Ensure every single one of the 256 ue4m3 scale codes is exercised in the first 64 blocks.
        for (size_t b = 0; b < std::min<size_t>(n_blocks, 64); ++b) {
            for (int s = 0; s < 4; ++s) buf[b * 36 + s] = static_cast<uint8_t>(b * 4 + s);
        }
    } else {
        // Realistic weight scale codes (0x18..0x2F, scales ~0.06..0.34, matching nvfp4_parity.cpp) so FP16 matmul stays in range.
        for (size_t b = 0; b < n_blocks; ++b) {
            for (int s = 0; s < 4; ++s) buf[b * 36 + s] = static_cast<uint8_t>(0x18 + (rng() % 24));
        }
    }
    return buf;
}

std::vector<uint8_t> quantize_or_synthesize(int type_id, int rows, int cols, std::mt19937& rng) {
    if (type_id == (int) q::Type::NVFP4) return make_random_nvfp4(rows, cols, rng);
    const size_t row_b = q::row_bytes(type_id, cols);
    std::vector<uint8_t> buf((size_t) rows * row_b);
    if (type_id == (int) q::Type::F32) {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        float* f = reinterpret_cast<float*>(buf.data());
        for (size_t i = 0; i < (size_t) rows * cols; ++i) f[i] = dist(rng);
        return buf;
    }
    if (type_id == (int) q::Type::F16) {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        uint16_t* h = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < (size_t) rows * cols; ++i) h[i] = q::fp32_to_fp16(dist(rng));
        return buf;
    }
    if (type_id == (int) q::Type::BF16) {
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        uint16_t* b = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < (size_t) rows * cols; ++i) b[i] = static_cast<uint16_t>(q::f32_to_bits(dist(rng)) >> 16);
        return buf;
    }
    std::vector<float> src((size_t) rows * cols);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    for (float& v : src) v = nd(rng);
    std::vector<float> imp((size_t) cols, 1.0f);
    const ggml_type gt = static_cast<ggml_type>(type_id);
    ggml_quantize_init(gt);
    ggml_quantize_chunk(gt, src.data(), buf.data(), 0, rows, cols, imp.data());
    return buf;
}

int test_dequant_parity() {
    std::printf("=== Test 1: dequant_rows_f16 bit-exact parity vs half(dequant_row) ===\n");
    std::mt19937 rng(2026);
    int failures = 0;

    // All 14 NEON-vectorized types + fallback types + float types
    const int types[] = {
        (int) q::Type::Q2_0,   (int) q::Type::NVFP4,  (int) q::Type::IQ2_S,
        (int) q::Type::IQ2_XXS,(int) q::Type::IQ2_XS, (int) q::Type::IQ1_S,
        (int) q::Type::IQ3_XXS,(int) q::Type::IQ3_S,  (int) q::Type::IQ4_NL,
        (int) q::Type::IQ4_XS, (int) q::Type::Q4_K,   (int) q::Type::Q5_K,
        (int) q::Type::Q6_K,   (int) q::Type::Q8_0,
        // Fallback quant types
        (int) q::Type::Q4_0,   (int) q::Type::Q4_1,   (int) q::Type::Q5_0,
        (int) q::Type::Q5_1,   (int) q::Type::Q2_K,   (int) q::Type::Q3_K,
        (int) q::Type::IQ1_M,  (int) q::Type::MXFP4,
        // Float types
        (int) q::Type::F32,    (int) q::Type::F16,    (int) q::Type::BF16,
    };

    // Test both single-chunk (rows=17) and multi-chunk GCD dispatch with tail (rows=130 = 64+64+2) at Inkling n_embd=2304.
    const int cols = 2304;
    for (int type_id : types) {
        const q::TypeInfo* ti = q::type_info(type_id);
        const char* name = ti ? ti->name : "?";
        if (!p::sme_can_dequant(type_id)) {
            std::printf("  FAIL: sme_can_dequant(%d / %s) returned false\n", type_id, name);
            ++failures;
            continue;
        }
        for (int rows : {17, 130}) {
            const size_t row_b = q::row_bytes(type_id, cols);
            auto raw = quantize_or_synthesize(type_id, rows, cols, rng);

            // Extra edge-case stress on Q2_0: negative, zero, -0, and subnormal scales in first blocks
            if (type_id == (int) q::Type::Q2_0 && rows == 17) {
                const uint16_t edge_scales[] = {0x0000, 0x8000, 0x0001, 0x8001, 0xBC00, 0x3C00, 0xC200};
                for (size_t k = 0; k < sizeof(edge_scales) / sizeof(edge_scales[0]); ++k) {
                    std::memcpy(raw.data() + k * 18, &edge_scales[k], 2);
                }
            }

            std::vector<__fp16> got((size_t) rows * cols);
            p::dequant_rows_f16(type_id, raw.data(), row_b, got.data(), rows, cols);

            std::vector<float> ref_row((size_t) cols);
            int bit_mismatches = 0;
            for (int r = 0; r < rows; ++r) {
                const uint8_t* rp = raw.data() + (size_t) r * row_b;
                if (type_id == (int) q::Type::F32) {
                    std::memcpy(ref_row.data(), rp, (size_t) cols * 4);
                } else if (type_id == (int) q::Type::F16) {
                    for (int c = 0; c < cols; ++c) {
                        uint16_t h;
                        std::memcpy(&h, rp + 2 * c, 2);
                        ref_row[(size_t) c] = q::fp16_to_fp32(h);
                    }
                } else if (type_id == (int) q::Type::BF16) {
                    for (int c = 0; c < cols; ++c) {
                        uint16_t b;
                        std::memcpy(&b, rp + 2 * c, 2);
                        ref_row[(size_t) c] = q::f32_from_bits((uint32_t) b << 16);
                    }
                } else {
                    if (!q::dequant_row(static_cast<q::Type>(type_id), rp, ref_row.data(), cols)) {
                        std::printf("  FAIL: dequant_row(%s) returned false\n", name);
                        ++failures;
                        break;
                    }
                }
                const __fp16* gr = got.data() + (size_t) r * cols;
                for (int c = 0; c < cols; ++c) {
                    const __fp16 want = static_cast<__fp16>(ref_row[(size_t) c]);
                    uint16_t b_got = 0, b_want = 0;
                    std::memcpy(&b_got, &gr[c], 2);
                    std::memcpy(&b_want, &want, 2);
                    if (b_got != b_want) {
                        if (bit_mismatches < 3) {
                            std::printf("  MISMATCH %s (rows=%d) r=%d c=%d: got=0x%04x (%g) want=0x%04x (%g)\n",
                                        name, rows, r, c, b_got, (double) gr[c], b_want, (double) want);
                        }
                        ++bit_mismatches;
                    }
                }
            }
            if (rows == 130 || bit_mismatches > 0) {
                std::printf("  %-8s (type=%2d, rows=%3d, cols=%d): %d bit mismatches %s\n",
                            name, type_id, rows, cols, bit_mismatches, bit_mismatches == 0 ? "[PASS]" : "[FAIL]");
            }
            if (bit_mismatches > 0) ++failures;
        }
    }
    return failures;
}

void ref_expert_fp32(const std::vector<float>& w_gate, const std::vector<float>& w_up,
                     const std::vector<float>& w_down, const std::vector<float>& xn,
                     const std::vector<int32_t>& tok_rows, const std::vector<float>& tok_weights,
                     int n_embd, int n_ff,
                     float gate_scale, float up_scale, float down_scale,
                     float limit, bool gelu, float situ_beta, float situ_lb,
                     std::vector<float>& out, bool clamp_act_f16 = false) {
    const int m = (int) tok_rows.size();
    std::vector<float> act((size_t) n_ff);
    for (int r = 0; r < m; ++r) {
        const float* x = xn.data() + (size_t) tok_rows[(size_t) r] * n_embd;
        for (int c = 0; c < n_ff; ++c) {
            const float* wg = w_gate.data() + (size_t) c * n_embd;
            const float* wu = w_up.data() + (size_t) c * n_embd;
            double sg = 0.0, su = 0.0;
            for (int k = 0; k < n_embd; ++k) {
                sg += (double) x[k] * (double) wg[k];
                su += (double) x[k] * (double) wu[k];
            }
            float g = (float) sg * gate_scale;
            float u = (float) su * up_scale;
            if (situ_beta > 0.0f) {
                if (situ_lb > 0.0f) u = situ_lb * std::tanh(u / situ_lb);
                act[(size_t) c] = situ_beta * std::tanh(g / situ_beta) * (1.0f / (1.0f + std::exp(-g))) * u;
            } else if (gelu) {
                act[(size_t) c] = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
            } else {
                g = std::min(g, limit);
                u = std::clamp(u, -limit, limit);
                act[(size_t) c] = (g / (1.0f + std::exp(-g))) * u;
            }
            if (clamp_act_f16) act[(size_t) c] = std::clamp(act[(size_t) c], -65504.0f, 65504.0f);
        }
        float* dst = out.data() + (size_t) tok_rows[(size_t) r] * n_embd;
        const float w_tot = tok_weights[(size_t) r] * down_scale;
        for (int o = 0; o < n_embd; ++o) {
            const float* wd = w_down.data() + (size_t) o * n_ff;
            double sd = 0.0;
            for (int c = 0; c < n_ff; ++c) sd += (double) act[(size_t) c] * (double) wd[c];
            dst[o] += w_tot * (float) sd;
        }
    }
}

std::vector<float> dequant_matrix_f32(int type_id, const std::vector<uint8_t>& raw, int rows, int cols) {
    const size_t row_b = q::row_bytes(type_id, cols);
    std::vector<float> f((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        q::dequant_row(static_cast<q::Type>(type_id), raw.data() + (size_t) r * row_b, f.data() + (size_t) r * cols, cols);
    }
    return f;
}

int check_rel_l2(const std::vector<float>& got, const std::vector<float>& ref, double tol, const char* label) {
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    int non_finite = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++non_finite;
        const double d = (double) got[i] - (double) ref[i];
        err2 += d * d;
        ref2 += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    const bool ok = (non_finite == 0) && (rel_l2 < tol);
    std::printf("  %-52s: rel_L2=%.3e max_abs=%.3e non_finite=%d %s\n",
                label, rel_l2, max_abs, non_finite, ok ? "[PASS]" : "[FAIL]");
    return ok ? 0 : 1;
}

int test_expert_e2e_parity() {
    std::printf("\n=== Test 2: Full Expert gate_up -> Act -> down -> scatter vs FP32 reference ===\n");
    std::mt19937 rng(4242);
    int failures = 0;
    p::SmePrefillRunner runner;

    const int n_embd = 2304;
    const int n_ff = 1152;
    const int n_tokens = 600;

    std::normal_distribution<float> xd(0.0f, 0.45f);
    std::vector<float> xn((size_t) n_tokens * n_embd);
    for (float& v : xn) v = xd(rng);

    // Pre-generate Q2_0 and NVFP4 expert weights (both divide n_embd=2304 and n_ff=1152 evenly)
    const int gu_t = (int) q::Type::Q2_0;
    const int u_t = (int) q::Type::NVFP4;
    const int d_t = (int) q::Type::Q2_0;
    auto wg_q2 = quantize_or_synthesize(gu_t, n_ff, n_embd, rng);
    auto wu_q2 = quantize_or_synthesize(gu_t, n_ff, n_embd, rng);
    auto wu_nv = make_random_nvfp4(n_ff, n_embd, rng, /*all_codes=*/false);
    auto wd_q2 = quantize_or_synthesize(d_t,  n_embd, n_ff, rng);

    auto wg_f32 = dequant_matrix_f32(gu_t, wg_q2, n_ff, n_embd);
    auto wu_q2_f32 = dequant_matrix_f32(gu_t, wu_q2, n_ff, n_embd);
    auto wu_nv_f32 = dequant_matrix_f32(u_t,  wu_nv, n_ff, n_embd);
    auto wd_f32 = dequant_matrix_f32(d_t,  wd_q2, n_embd, n_ff);

    // Sub-test 2a: SiTU with non-trivial scales across M_e = 32, 37 (non-bucket padding!), 64, 540 (>512 chunking!)
    for (int m_e : {32, 37, 64, 540}) {
        std::vector<int32_t> tok_rows((size_t) m_e);
        std::vector<float> tok_weights((size_t) m_e);
        for (int r = 0; r < m_e; ++r) {
            tok_rows[(size_t) r] = (r * 7 + 3) % n_tokens;
            tok_weights[(size_t) r] = 0.15f + 0.01f * (float) (r % 19);
        }
        const float gs = 1.23f, us = 0.78f, ds = 0.91f;
        const float situ_beta = 4.0f, situ_lb = 6.0f;

        p::SmeExpertJob job{};
        job.expert_id = 7;
        job.w_gate = wg_q2.data();
        job.w_up = wu_q2.data();
        job.w_down = wd_q2.data();
        job.gu_type = gu_t;
        job.u_type = gu_t;
        job.d_type = d_t;
        job.gu_row_bytes = q::row_bytes(gu_t, n_embd);
        job.u_row_bytes = q::row_bytes(gu_t, n_embd);
        job.d_row_bytes = q::row_bytes(d_t, n_ff);
        job.tok_rows = tok_rows.data();
        job.tok_weights = tok_weights.data();
        job.m_rows = m_e;
        job.gate_scale = gs;
        job.up_scale = us;
        job.down_scale = ds;

        std::vector<float> out_sme((size_t) n_tokens * n_embd, 0.0f);
        std::vector<float> out_ref((size_t) n_tokens * n_embd, 0.0f);
        runner.run_experts(&job, 1, xn.data(), n_tokens, n_embd, n_ff, INFINITY, false, situ_beta, situ_lb, out_sme.data(), false);
        ref_expert_fp32(wg_f32, wu_q2_f32, wd_f32, xn, tok_rows, tok_weights, n_embd, n_ff,
                        gs, us, ds, INFINITY, false, situ_beta, situ_lb, out_ref);

        char label[96];
        std::snprintf(label, sizeof label, "SiTU Q2_0 FP16 SME2 (M=%d, 2304x1152)", m_e);
        failures += check_rel_l2(out_sme, out_ref, 5e-3, label);

        if (m_e == 37) {
            // Also verify FP32 fallback mode on non-bucket M=37
            std::vector<float> out_fp32((size_t) n_tokens * n_embd, 0.0f);
            runner.run_experts(&job, 1, xn.data(), n_tokens, n_embd, n_ff, INFINITY, false, situ_beta, situ_lb, out_fp32.data(), true);
            failures += check_rel_l2(out_fp32, out_ref, 1e-5, "SiTU Q2_0 FP32 cblas_sgemm fallback (M=37)");
        }
    }

    // Sub-test 2b: Mixed quant (gate=Q2_0, up=NVFP4, down=Q2_0) + 2 jobs sharing tokens + GeGLU & SwiGLU
    {
        const int m1 = 37, m2 = 29;
        std::vector<int32_t> tr1((size_t) m1), tr2((size_t) m2);
        std::vector<float> tw1((size_t) m1), tw2((size_t) m2);
        for (int r = 0; r < m1; ++r) { tr1[(size_t) r] = r * 2; tw1[(size_t) r] = 0.4f; }
        for (int r = 0; r < m2; ++r) { tr2[(size_t) r] = r * 2; tw2[(size_t) r] = 0.6f; }  // overlaps tr1!

        p::SmeExpertJob jobs[2]{};
        jobs[0] = {0, wg_q2.data(), wu_nv.data(), wd_q2.data(), gu_t, u_t, d_t,
                   q::row_bytes(gu_t, n_embd), q::row_bytes(u_t, n_embd), q::row_bytes(d_t, n_ff),
                   tr1.data(), tw1.data(), m1, 0.85f, 1.15f, 0.95f};
        jobs[1] = {1, wg_q2.data(), wu_q2.data(), wd_q2.data(), gu_t, gu_t, d_t,
                   q::row_bytes(gu_t, n_embd), q::row_bytes(gu_t, n_embd), q::row_bytes(d_t, n_ff),
                   tr2.data(), tw2.data(), m2, 1.0f, 1.0f, 1.0f};

        for (int act_mode = 0; act_mode < 2; ++act_mode) {
            const bool gelu = (act_mode == 0);
            const float limit = gelu ? INFINITY : 5.0f;
            std::vector<float> out_sme((size_t) n_tokens * n_embd, 0.0f);
            std::vector<float> out_ref((size_t) n_tokens * n_embd, 0.0f);
            runner.run_experts(jobs, 2, xn.data(), n_tokens, n_embd, n_ff, limit, gelu, 0.0f, 0.0f, out_sme.data(), false);
            ref_expert_fp32(wg_f32, wu_nv_f32, wd_f32, xn, tr1, tw1, n_embd, n_ff,
                            0.85f, 1.15f, 0.95f, limit, gelu, 0.0f, 0.0f, out_ref);
            ref_expert_fp32(wg_f32, wu_q2_f32, wd_f32, xn, tr2, tw2, n_embd, n_ff,
                            1.0f, 1.0f, 1.0f, limit, gelu, 0.0f, 0.0f, out_ref);
            failures += check_rel_l2(out_sme, out_ref, 5e-3,
                                     gelu ? "GeGLU 2-job overlap + mixed Q2_0/NVFP4"
                                          : "SwiGLU(limit=5) 2-job overlap + mixed Q2_0/NVFP4");
        }
    }

    // Sub-test 2c: NVFP4 high-magnitude overflow regression test (raw matmul outputs > 100,000 > FP16_MAX before
    // gate_scale/up_scale/down_scale = 1e-4, matching real Inkling 2 Mini UD-Q2_K_XL unscaled NVFP4 experts).
    {
        auto make_large_nvfp4 = [&](int rows, int cols) {
            const size_t row_b = q::row_bytes((int) q::Type::NVFP4, cols);
            std::vector<uint8_t> buf((size_t) rows * row_b);
            // Scale codes 0x70..0x7E -> ue4m3 in [64.0, 224.0]; nibbles -> weights up to +-2,688;
            // dot product over 2304/1152 elements easily exceeds 100,000 (> FP16_MAX = 65,504)!
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(rng());
            const size_t n_blocks = buf.size() / 36;
            for (size_t b = 0; b < n_blocks; ++b) {
                for (int s = 0; s < 4; ++s) buf[b * 36 + s] = static_cast<uint8_t>(0x70 + (rng() % 15));
            }
            return buf;
        };
        auto wg_hi = make_large_nvfp4(n_ff, n_embd);
        auto wu_hi = make_large_nvfp4(n_ff, n_embd);
        auto wd_hi = make_large_nvfp4(n_embd, n_ff);
        auto wg_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wg_hi, n_ff, n_embd);
        auto wu_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wu_hi, n_ff, n_embd);
        auto wd_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wd_hi, n_embd, n_ff);

        // Use biased positive x_hi so raw dot products deterministically exceed 100,000 (> FP16_MAX)
        const int m_hi = 37;
        std::vector<float> xn_hi((size_t) n_tokens * n_embd);
        std::uniform_real_distribution<float> xhd(1.5f, 4.5f);
        for (float& v : xn_hi) v = xhd(rng);
        // Verify test setup actually produces raw dot products > 100,000
        double max_raw = 0.0;
        for (int c = 0; c < 16; ++c) {
            double s = 0.0;
            for (int k = 0; k < n_embd; ++k) s += (double) xn_hi[(size_t) k] * (double) wg_hi_f32[(size_t) c * n_embd + k];
            max_raw = std::max(max_raw, std::abs(s));
        }
        // If random signs cancelled below 100k, bias first 256 weights positive in block 0..3 so raw > 100k is guaranteed
        if (max_raw < 100000.0) {
            for (int r = 0; r < n_ff; ++r) {
                uint8_t* rp = wg_hi.data() + (size_t) r * q::row_bytes((int) q::Type::NVFP4, n_embd);
                uint8_t* ru = wu_hi.data() + (size_t) r * q::row_bytes((int) q::Type::NVFP4, n_embd);
                for (int b = 0; b < 4; ++b) {
                    std::memset(rp + b * 36 + 4, 0x77, 32);  // +12 in both nibbles
                    std::memset(ru + b * 36 + 4, 0x77, 32);
                }
            }
            for (int r = 0; r < n_embd; ++r) {
                uint8_t* rd = wd_hi.data() + (size_t) r * q::row_bytes((int) q::Type::NVFP4, n_ff);
                for (int b = 0; b < 4; ++b) std::memset(rd + b * 36 + 4, 0x77, 32);
            }
            wg_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wg_hi, n_ff, n_embd);
            wu_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wu_hi, n_ff, n_embd);
            wd_hi_f32 = dequant_matrix_f32((int) q::Type::NVFP4, wd_hi, n_embd, n_ff);
            max_raw = 0.0;
            for (int c = 0; c < 16; ++c) {
                double s = 0.0;
                for (int k = 0; k < n_embd; ++k) s += (double) xn_hi[(size_t) k] * (double) wg_hi_f32[(size_t) c * n_embd + k];
                max_raw = std::max(max_raw, std::abs(s));
            }
        }
        std::printf("  (NVFP4 high-magnitude setup: max |raw GU| = %.0f > FP16_MAX 65504)\n", max_raw);
        if (max_raw <= 100000.0) {
            std::printf("  FAIL: NVFP4 overflow test did not reach >100,000 raw dot product\n");
            ++failures;
        }

        std::vector<int32_t> tr_hi((size_t) m_hi);
        std::vector<float> tw_hi((size_t) m_hi, 0.35f);
        for (int r = 0; r < m_hi; ++r) tr_hi[(size_t) r] = r * 3;
        const float gs = 1e-4f, us = 1e-4f, ds = 1e-4f;
        const float situ_beta = 4.0f, situ_lb = 6.0f;

        p::SmeExpertJob job{};
        job.expert_id = 42;
        job.w_gate = wg_hi.data();
        job.w_up = wu_hi.data();
        job.w_down = wd_hi.data();
        job.gu_type = (int) q::Type::NVFP4;
        job.u_type = (int) q::Type::NVFP4;
        job.d_type = (int) q::Type::NVFP4;
        job.gu_row_bytes = q::row_bytes((int) q::Type::NVFP4, n_embd);
        job.u_row_bytes = q::row_bytes((int) q::Type::NVFP4, n_embd);
        job.d_row_bytes = q::row_bytes((int) q::Type::NVFP4, n_ff);
        job.tok_rows = tr_hi.data();
        job.tok_weights = tw_hi.data();
        job.m_rows = m_hi;
        job.gate_scale = gs;
        job.up_scale = us;
        job.down_scale = ds;

        std::vector<float> out_sme((size_t) n_tokens * n_embd, 0.0f);
        std::vector<float> out_ref((size_t) n_tokens * n_embd, 0.0f);
        runner.run_experts(&job, 1, xn_hi.data(), n_tokens, n_embd, n_ff, INFINITY, false, situ_beta, situ_lb, out_sme.data(), false);
        ref_expert_fp32(wg_hi_f32, wu_hi_f32, wd_hi_f32, xn_hi, tr_hi, tw_hi, n_embd, n_ff,
                        gs, us, ds, INFINITY, false, situ_beta, situ_lb, out_ref);
        failures += check_rel_l2(out_sme, out_ref, 5e-3, "SiTU NVFP4 high-mag (>100k raw, 1e-4 scales)");
    }

    // Sub-test 2d: SwiGLU & GeGLU FP16 activation overflow regression test (|h| > 100,000 + zeros in w_down).
    // Without clamping FP16 activation outputs to [-65504, 65504], +/-inf * 0 in down matmul produces NaN.
    {
        const int n_embd_s = 64;
        const int n_ff_s = 64;
        const int n_tok_s = 40;
        const int m_s = 37;
        const float gs = 40.0f, us = 40.0f, ds = 1.0f;

        std::vector<float> xn_s((size_t) n_tok_s * n_embd_s);
        for (int t = 0; t < n_tok_s; ++t) {
            for (int k = 0; k < n_embd_s; ++k) {
                xn_s[(size_t) t * n_embd_s + k] = 0.5f + 0.25f * (float) ((t + k) % 4);
            }
        }

        std::vector<float> wg_s((size_t) n_ff_s * n_embd_s);
        std::vector<float> wu_s((size_t) n_ff_s * n_embd_s);
        for (int c = 0; c < n_ff_s; ++c) {
            for (int k = 0; k < n_embd_s; ++k) {
                if ((c & 1) == 0) {
                    // Even columns produce |g| ~ 560, |u| ~ 560 -> |h| ~ 313,600 > 100,000 (both + and -)
                    wg_s[(size_t) c * n_embd_s + k] = 0.25f;
                    wu_s[(size_t) c * n_embd_s + k] = ((c & 2) == 0) ? 0.25f : -0.25f;
                } else {
                    // Odd columns stay moderate inside FP16 range
                    wg_s[(size_t) c * n_embd_s + k] = ((k & 1) == 0) ? 0.015625f : -0.0078125f;
                    wu_s[(size_t) c * n_embd_s + k] = ((k % 3) == 0) ? 0.015625f : -0.00390625f;
                }
            }
        }

        std::vector<float> wd_s((size_t) n_embd_s * n_ff_s, 0.0f);
        for (int o = 0; o < n_embd_s; ++o) {
            for (int c = 0; c < n_ff_s; ++c) {
                if (o < n_embd_s / 2) {
                    // Zero on all overflowing even columns (triggers +/-inf * 0 = NaN if unclamped), non-zero on odd
                    wd_s[(size_t) o * n_ff_s + c] = ((c & 1) == 0) ? 0.0f : (((o + c) & 1) == 0 ? 0.25f : -0.125f);
                } else {
                    // Mix of zero and small non-zero on overflowing columns plus non-zero on odd columns
                    if ((c % 4) == 0) wd_s[(size_t) o * n_ff_s + c] = 0.0f;
                    else if ((c & 1) == 0) wd_s[(size_t) o * n_ff_s + c] = 0.001953125f;
                    else wd_s[(size_t) o * n_ff_s + c] = 0.25f;
                }
            }
        }

        // Verify test setup actually produces |h| > 100,000 (both positive and negative)
        double min_h = 0.0, max_h = 0.0;
        for (int c = 0; c < n_ff_s; ++c) {
            double sg = 0.0, su = 0.0;
            for (int k = 0; k < n_embd_s; ++k) {
                sg += (double) xn_s[(size_t) k] * (double) wg_s[(size_t) c * n_embd_s + k];
                su += (double) xn_s[(size_t) k] * (double) wu_s[(size_t) c * n_embd_s + k];
            }
            const double g = sg * gs;
            const double u = su * us;
            const double h = (g / (1.0 + std::exp(-g))) * u;
            min_h = std::min(min_h, h);
            max_h = std::max(max_h, h);
        }
        std::printf("  (FP16 act clamp setup: h in [%.0f, %.0f], |h| > 100k > FP16_MAX 65504)\n", min_h, max_h);
        if (!(max_h > 100000.0 && min_h < -100000.0)) {
            std::printf("  FAIL: FP16 activation overflow setup did not exceed +/-100,000\n");
            ++failures;
        }

        std::vector<int32_t> tr_s((size_t) m_s);
        std::vector<float> tw_s((size_t) m_s);
        for (int r = 0; r < m_s; ++r) {
            tr_s[(size_t) r] = r;
            tw_s[(size_t) r] = 0.25f + 0.01f * (float) (r % 11);
        }

        p::SmeExpertJob job{};
        job.expert_id = 99;
        job.w_gate = wg_s.data();
        job.w_up = wu_s.data();
        job.w_down = wd_s.data();
        job.gu_type = (int) q::Type::F32;
        job.u_type = (int) q::Type::F32;
        job.d_type = (int) q::Type::F32;
        job.gu_row_bytes = (size_t) n_embd_s * sizeof(float);
        job.u_row_bytes = (size_t) n_embd_s * sizeof(float);
        job.d_row_bytes = (size_t) n_ff_s * sizeof(float);
        job.tok_rows = tr_s.data();
        job.tok_weights = tw_s.data();
        job.m_rows = m_s;
        job.gate_scale = gs;
        job.up_scale = us;
        job.down_scale = ds;

        for (int act_mode = 0; act_mode < 2; ++act_mode) {
            const bool gelu = (act_mode == 1);
            std::vector<float> out_sme((size_t) n_tok_s * n_embd_s, 0.0f);
            std::vector<float> out_ref_clamped((size_t) n_tok_s * n_embd_s, 0.0f);
            std::vector<float> out_ref_unclamped((size_t) n_tok_s * n_embd_s, 0.0f);
            runner.run_experts(&job, 1, xn_s.data(), n_tok_s, n_embd_s, n_ff_s, INFINITY, gelu, 0.0f, 0.0f,
                               out_sme.data(), false);
            ref_expert_fp32(wg_s, wu_s, wd_s, xn_s, tr_s, tw_s, n_embd_s, n_ff_s,
                            gs, us, ds, INFINITY, gelu, 0.0f, 0.0f, out_ref_clamped, /*clamp_act_f16=*/true);
            ref_expert_fp32(wg_s, wu_s, wd_s, xn_s, tr_s, tw_s, n_embd_s, n_ff_s,
                            gs, us, ds, INFINITY, gelu, 0.0f, 0.0f, out_ref_unclamped, /*clamp_act_f16=*/false);

            failures += check_rel_l2(out_sme, out_ref_clamped, 5e-3,
                                     gelu ? "GeGLU FP16 act clamp (|h|>100k, w_down zeros)"
                                          : "SwiGLU FP16 act clamp (|h|>100k, w_down zeros)");

            // On output rows o < n_embd_s/2 where w_down is 0 on overflowing cols, result must also match unclamped FP32.
            std::vector<float> sme_zero_slice, ref_zero_slice;
            for (int r = 0; r < m_s; ++r) {
                const int t = tr_s[(size_t) r];
                for (int o = 0; o < n_embd_s / 2; ++o) {
                    sme_zero_slice.push_back(out_sme[(size_t) t * n_embd_s + o]);
                    ref_zero_slice.push_back(out_ref_unclamped[(size_t) t * n_embd_s + o]);
                }
            }
            failures += check_rel_l2(sme_zero_slice, ref_zero_slice, 5e-3,
                                     gelu ? "GeGLU zero-weight cols match unclamped FP32"
                                          : "SwiGLU zero-weight cols match unclamped FP32");
        }
    }

    // Sub-test 2e: Qwen4-35B-A3B UD-IQ2_XS routed expert types (IQ2_XS=17, IQ2_S=22, IQ3_XXS=18, Q4_K=12) with
    // unclamped SwiGLU and mixed gu_type != d_type at Qwen4 geometry (n_embd=2048, n_ff=512).
    {
        const int q4_embd = 2048;
        const int q4_ff = 512;
        const int q4_tok = 600;
        std::vector<float> xn_q4((size_t) q4_tok * q4_embd);
        for (float& v : xn_q4) v = xd(rng);

        struct Q4Case {
            const char* name;
            int gu_t;
            int u_t;
            int d_t;
        };
        const Q4Case q4_cases[] = {
            {"Qwen4 SwiGLU gu=IQ2_XS d=IQ2_S (2048x512)",  (int) q::Type::IQ2_XS, (int) q::Type::IQ2_XS, (int) q::Type::IQ2_S},
            {"Qwen4 SwiGLU gu=IQ2_S  d=IQ3_XXS (2048x512)",(int) q::Type::IQ2_S,  (int) q::Type::IQ2_S,  (int) q::Type::IQ3_XXS},
            {"Qwen4 SwiGLU gu=Q4_K   d=Q4_K (2048x512)",   (int) q::Type::Q4_K,   (int) q::Type::Q4_K,   (int) q::Type::Q4_K},
            {"Qwen4 SwiGLU mixed g=IQ2_XS u=IQ2_S d=IQ3_XXS", (int) q::Type::IQ2_XS, (int) q::Type::IQ2_S, (int) q::Type::IQ3_XXS},
        };
        for (const Q4Case& tc : q4_cases) {
            auto wg = quantize_or_synthesize(tc.gu_t, q4_ff, q4_embd, rng);
            auto wu = quantize_or_synthesize(tc.u_t,  q4_ff, q4_embd, rng);
            auto wd = quantize_or_synthesize(tc.d_t,  q4_embd, q4_ff, rng);
            auto wg_f = dequant_matrix_f32(tc.gu_t, wg, q4_ff, q4_embd);
            auto wu_f = dequant_matrix_f32(tc.u_t,  wu, q4_ff, q4_embd);
            auto wd_f = dequant_matrix_f32(tc.d_t,  wd, q4_embd, q4_ff);

            for (int m_e : {37, 540}) {
                std::vector<int32_t> tr((size_t) m_e);
                std::vector<float> tw((size_t) m_e);
                for (int r = 0; r < m_e; ++r) {
                    tr[(size_t) r] = (r * 11 + 5) % q4_tok;
                    tw[(size_t) r] = 0.12f + 0.015f * (float) (r % 13);
                }
                p::SmeExpertJob job{};
                job.expert_id = 12;
                job.w_gate = wg.data();
                job.w_up = wu.data();
                job.w_down = wd.data();
                job.gu_type = tc.gu_t;
                job.u_type = tc.u_t;
                job.d_type = tc.d_t;
                job.gu_row_bytes = q::row_bytes(tc.gu_t, q4_embd);
                job.u_row_bytes = q::row_bytes(tc.u_t, q4_embd);
                job.d_row_bytes = q::row_bytes(tc.d_t, q4_ff);
                job.tok_rows = tr.data();
                job.tok_weights = tw.data();
                job.m_rows = m_e;
                job.gate_scale = 1.0f;
                job.up_scale = 1.0f;
                job.down_scale = 1.0f;

                std::vector<float> out_sme((size_t) q4_tok * q4_embd, 0.0f);
                std::vector<float> out_ref((size_t) q4_tok * q4_embd, 0.0f);
                runner.run_experts(&job, 1, xn_q4.data(), q4_tok, q4_embd, q4_ff,
                                   INFINITY, false, 0.0f, 0.0f, out_sme.data(), false);
                ref_expert_fp32(wg_f, wu_f, wd_f, xn_q4, tr, tw, q4_embd, q4_ff,
                                1.0f, 1.0f, 1.0f, INFINITY, false, 0.0f, 0.0f, out_ref);

                char label[96];
                std::snprintf(label, sizeof label, "%s M=%d", tc.name, m_e);
                failures += check_rel_l2(out_sme, out_ref, 5e-3, label);

                // Also verify normalized max error ||got - ref||_inf / max(1, ||ref||_inf) stays strictly below 5e-2.
                double max_abs = 0.0, max_ref = 0.0;
                for (size_t i = 0; i < out_ref.size(); ++i) {
                    max_abs = std::max(max_abs, std::abs((double) out_sme[i] - (double) out_ref[i]));
                    max_ref = std::max(max_ref, std::abs((double) out_ref[i]));
                }
                const double norm_max = max_abs / std::max(1.0, max_ref);
                if (!(norm_max < 5e-2)) {
                    std::printf("  FAIL: %s norm_max=%.3e (max_abs=%.3e, max_ref=%.3e) >= 5e-2\n",
                                label, norm_max, max_abs, max_ref);
                    ++failures;
                }
                if (m_e == 37) {
                    std::vector<float> out_fp32((size_t) q4_tok * q4_embd, 0.0f);
                    runner.run_experts(&job, 1, xn_q4.data(), q4_tok, q4_embd, q4_ff,
                                       INFINITY, false, 0.0f, 0.0f, out_fp32.data(), true);
                    std::snprintf(label, sizeof label, "%s FP32 fallback", tc.name);
                    failures += check_rel_l2(out_fp32, out_ref, 1e-5, label);
                }
            }
        }

        // Sub-test 2f: run_experts_f16() parity (both FP16 BNNS and force_fp32=true) vs run_experts() & FP32 ref
        // on Qwen4 IQ shapes at M=37 and M=540.
        std::vector<__fp16> xn_q4_f16(xn_q4.size());
        std::vector<float> xn_q4_from_f16(xn_q4.size());
        for (size_t i = 0; i < xn_q4.size(); ++i) {
            xn_q4_f16[i] = static_cast<__fp16>(xn_q4[i]);
            xn_q4_from_f16[i] = static_cast<float>(xn_q4_f16[i]);
        }
        const Q4Case f16_cases[] = {
            {"f16 Qwen4 IQ2_XS/IQ2_S",  (int) q::Type::IQ2_XS, (int) q::Type::IQ2_XS, (int) q::Type::IQ2_S},
            {"f16 Qwen4 IQ2_S/IQ3_XXS", (int) q::Type::IQ2_S,  (int) q::Type::IQ2_S,  (int) q::Type::IQ3_XXS},
        };
        for (const Q4Case& tc : f16_cases) {
            auto wg = quantize_or_synthesize(tc.gu_t, q4_ff, q4_embd, rng);
            auto wu = quantize_or_synthesize(tc.u_t,  q4_ff, q4_embd, rng);
            auto wd = quantize_or_synthesize(tc.d_t,  q4_embd, q4_ff, rng);
            auto wg_f = dequant_matrix_f32(tc.gu_t, wg, q4_ff, q4_embd);
            auto wu_f = dequant_matrix_f32(tc.u_t,  wu, q4_ff, q4_embd);
            auto wd_f = dequant_matrix_f32(tc.d_t,  wd, q4_embd, q4_ff);
            for (int m_e : {37, 540}) {
                std::vector<int32_t> tr((size_t) m_e);
                std::vector<float> tw((size_t) m_e);
                for (int r = 0; r < m_e; ++r) {
                    tr[(size_t) r] = (r * 13 + 7) % q4_tok;
                    tw[(size_t) r] = 0.14f + 0.012f * (float) (r % 17);
                }
                p::SmeExpertJob job{};
                job.expert_id = 19;
                job.w_gate = wg.data();
                job.w_up = wu.data();
                job.w_down = wd.data();
                job.gu_type = tc.gu_t;
                job.u_type = tc.u_t;
                job.d_type = tc.d_t;
                job.gu_row_bytes = q::row_bytes(tc.gu_t, q4_embd);
                job.u_row_bytes = q::row_bytes(tc.u_t, q4_embd);
                job.d_row_bytes = q::row_bytes(tc.d_t, q4_ff);
                job.tok_rows = tr.data();
                job.tok_weights = tw.data();
                job.m_rows = m_e;
                job.gate_scale = 1.0f;
                job.up_scale = 1.0f;
                job.down_scale = 1.0f;

                std::vector<float> out_f16_bnns((size_t) q4_tok * q4_embd, 0.0f);
                std::vector<float> out_f32_bnns((size_t) q4_tok * q4_embd, 0.0f);
                std::vector<float> out_f16_fp32((size_t) q4_tok * q4_embd, 0.0f);
                std::vector<float> out_ref_f16((size_t) q4_tok * q4_embd, 0.0f);

                runner.run_experts_f16(&job, 1, xn_q4_f16.data(), q4_tok, q4_embd, q4_ff,
                                       INFINITY, false, 0.0f, 0.0f, out_f16_bnns.data(), false);
                runner.run_experts(&job, 1, xn_q4.data(), q4_tok, q4_embd, q4_ff,
                                   INFINITY, false, 0.0f, 0.0f, out_f32_bnns.data(), false);
                runner.run_experts_f16(&job, 1, xn_q4_f16.data(), q4_tok, q4_embd, q4_ff,
                                       INFINITY, false, 0.0f, 0.0f, out_f16_fp32.data(), true);
                ref_expert_fp32(wg_f, wu_f, wd_f, xn_q4_from_f16, tr, tw, q4_embd, q4_ff,
                                1.0f, 1.0f, 1.0f, INFINITY, false, 0.0f, 0.0f, out_ref_f16);

                char label[96];
                std::snprintf(label, sizeof label, "%s M=%d BNNS vs run_experts", tc.name, m_e);
                failures += check_rel_l2(out_f16_bnns, out_f32_bnns, 1e-5, label);
                std::snprintf(label, sizeof label, "%s M=%d force_fp32 vs FP32 ref", tc.name, m_e);
                failures += check_rel_l2(out_f16_fp32, out_ref_f16, 1e-4, label);
            }
        }

        // Odd n_embd=70 (64+4+2) check to cover NEON 8-half, 4-half, and scalar tail paths in f16_to_f32_row().
        {
            const int oe = 70, off = 32, ot = 20, om = 13;
            std::vector<__fp16> ox_h((size_t) ot * oe);
            std::vector<float> ox_f((size_t) ot * oe);
            for (size_t i = 0; i < ox_h.size(); ++i) {
                ox_h[i] = static_cast<__fp16>(xd(rng));
                ox_f[i] = static_cast<float>(ox_h[i]);
            }
            std::vector<float> wg_o((size_t) off * oe), wu_o((size_t) off * oe), wd_o((size_t) oe * off);
            for (float& v : wg_o) v = xd(rng) * 0.25f;
            for (float& v : wu_o) v = xd(rng) * 0.25f;
            for (float& v : wd_o) v = xd(rng) * 0.25f;
            std::vector<int32_t> otr((size_t) om);
            std::vector<float> otw((size_t) om, 0.3f);
            for (int r = 0; r < om; ++r) otr[(size_t) r] = (r * 3 + 1) % ot;
            p::SmeExpertJob ojob{};
            ojob.w_gate = wg_o.data(); ojob.w_up = wu_o.data(); ojob.w_down = wd_o.data();
            ojob.gu_type = (int) q::Type::F32; ojob.u_type = (int) q::Type::F32; ojob.d_type = (int) q::Type::F32;
            ojob.gu_row_bytes = (size_t) oe * 4; ojob.u_row_bytes = (size_t) oe * 4; ojob.d_row_bytes = (size_t) off * 4;
            ojob.tok_rows = otr.data(); ojob.tok_weights = otw.data(); ojob.m_rows = om;
            std::vector<float> out_o((size_t) ot * oe, 0.0f), ref_o((size_t) ot * oe, 0.0f);
            runner.run_experts_f16(&ojob, 1, ox_h.data(), ot, oe, off, INFINITY, false, 0.0f, 0.0f, out_o.data(), true);
            ref_expert_fp32(wg_o, wu_o, wd_o, ox_f, otr, otw, oe, off, 1.0f, 1.0f, 1.0f, INFINITY, false, 0.0f, 0.0f, ref_o);
            failures += check_rel_l2(out_o, ref_o, 1e-4, "f16 odd n_embd=70 force_fp32 tail vs FP32 ref");
        }
    }
    return failures;
}

void bench_sme_throughput() {
    std::printf("\n=== Test 3: M4 Wall-Clock Timing & Effective GFLOP/s (dequant + BNNS SME2 MatMul) ===\n");
    std::mt19937 rng(999);
    p::SmePrefillRunner runner;

    struct Case {
        const char* name;
        int gu_type;
        int d_type;
        int n_embd;
        int n_ff;
    };
    // Inkling geometry: n_embd=2304 (9*256). For Q2_0/NVFP4 n_ff=1152 (18*64); for IQ2_S/IQ3_S (QK_K=256) use n_ff=1152
    // with Q8_0 down (matching Inkling) OR n_ff=1024 (4*256) pure IQ2_S/IQ3_S. Benchmark pure types at (2304, 1152/1024):
    const Case cases[] = {
        {"Q2_0  (2304x1152)", (int) q::Type::Q2_0,  (int) q::Type::Q2_0,  2304, 1152},
        {"NVFP4 (2304x1152)", (int) q::Type::NVFP4, (int) q::Type::NVFP4, 2304, 1152},
        {"IQ2_S (2304x1024)", (int) q::Type::IQ2_S, (int) q::Type::IQ2_S, 2304, 1024},
        {"IQ3_S (2304x1024)", (int) q::Type::IQ3_S, (int) q::Type::IQ3_S, 2304, 1024},
        {"Q4 IQ2XS/S 2048",   (int) q::Type::IQ2_XS,(int) q::Type::IQ2_S, 2048, 512},
        {"Q4 IQ2S/3X 2048",   (int) q::Type::IQ2_S, (int) q::Type::IQ3_XXS,2048, 512},
    };

    const int n_tokens = 256;
    std::vector<float> xn((size_t) n_tokens * 2304, 0.25f);
    std::vector<float> out((size_t) n_tokens * 2304, 0.0f);

    std::printf("  %-18s | %4s | %7s | %7s | %7s | %6s | %6s | %8s | %8s\n",
                "Format (E x FF)", "M_e", "Total", "Dequant", "MatMul", "Act", "G+S", "Eff GF/s", "MM GF/s");
    std::printf("  -------------------+------+---------+---------+---------+--------+--------+----------+---------\n");

    for (const Case& c : cases) {
        auto wg = quantize_or_synthesize(c.gu_type, c.n_ff, c.n_embd, rng);
        auto wu = quantize_or_synthesize(c.gu_type, c.n_ff, c.n_embd, rng);
        auto wd = quantize_or_synthesize(c.d_type,  c.n_embd, c.n_ff, rng);

        for (int m_e : {32, 64, 128}) {
            std::vector<int32_t> tr((size_t) m_e);
            std::vector<float> tw((size_t) m_e, 0.25f);
            for (int r = 0; r < m_e; ++r) tr[(size_t) r] = r % n_tokens;

            p::SmeExpertJob job{};
            job.expert_id = 0;
            job.w_gate = wg.data();
            job.w_up = wu.data();
            job.w_down = wd.data();
            job.gu_type = c.gu_type;
            job.u_type = c.gu_type;
            job.d_type = c.d_type;
            job.gu_row_bytes = q::row_bytes(c.gu_type, c.n_embd);
            job.u_row_bytes = q::row_bytes(c.gu_type, c.n_embd);
            job.d_row_bytes = q::row_bytes(c.d_type, c.n_ff);
            job.tok_rows = tr.data();
            job.tok_weights = tw.data();
            job.m_rows = m_e;
            job.gate_scale = 1.0f;
            job.up_scale = 1.0f;
            job.down_scale = 1.0f;

            // Warmup (builds BNNS filters & warms L2)
            for (int w = 0; w < 3; ++w) {
                runner.run_experts(&job, 1, xn.data(), n_tokens, c.n_embd, c.n_ff, INFINITY, false, 4.0f, 6.0f, out.data());
            }

            constexpr int kIters = 12;
            p::SmeTimings tm{};
            const auto t0 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                std::memset(out.data(), 0, (size_t) m_e * (size_t) c.n_embd * sizeof(float));
                runner.run_experts(&job, 1, xn.data(), n_tokens, c.n_embd, c.n_ff, INFINITY, false, 4.0f, 6.0f, out.data(), false, &tm);
            }
            const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;
            const double dq_ms = tm.dequant_ms / kIters;
            const double mm_ms = tm.matmul_ms / kIters;
            const double act_ms = tm.act_ms / kIters;
            const double gs_ms = (tm.gather_ms + tm.scatter_ms) / kIters;
            // 3 matmuls of [m_e x n_embd] x [n_embd x n_ff] = 6 * m_e * n_embd * n_ff FLOPs
            const double flops = 6.0 * (double) m_e * (double) c.n_embd * (double) c.n_ff;
            const double eff_gflops = flops / (total_ms * 1e6);
            const double mm_gflops = flops / (mm_ms * 1e6);
            std::printf("  %-18s | %4d | %5.2fms | %5.2fms | %5.2fms | %4.2fms | %4.2fms | %8.1f | %8.1f\n",
                        c.name, m_e, total_ms, dq_ms, mm_ms, act_ms, gs_ms, eff_gflops, mm_gflops);
        }
    }
}

}  // namespace

int main() {
    int failures = 0;
    failures += test_dequant_parity();
    failures += test_expert_e2e_parity();
    bench_sme_throughput();
    if (failures != 0) {
        std::printf("\nFAILED: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("\nALL SME PREFILL PARITY CHECKS PASSED\n");
    return 0;
}
