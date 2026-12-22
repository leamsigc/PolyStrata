#include "strata/core/conversation_memory.hpp"
#include "q4k_quant.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uniform01() { return ((float) (next() >> 8) + 0.5f) * (1.0f / 16777216.0f); }
    float normal() {
        const float u1 = std::max(uniform01(), 1e-7f);
        const float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

int test_q4_k_roundtrip() {
    using namespace strata::quant;

    // 1. Realistic multi-block weight row (n = 8192 = 32 super-blocks = Qwen4 hc_dim), varied sub-block scales & shifts
    constexpr int64_t kN = 8192;
    Rng rng;
    std::vector<float> src((size_t) kN);
    for (int64_t sb = 0; sb < kN / 32; ++sb) {
        const float scale = 0.02f + 0.15f * rng.uniform01();
        const float shift = (sb % 3 == 0) ? -0.05f : (sb % 3 == 1 ? 0.03f : 0.0f);
        for (int j = 0; j < 32; ++j) src[(size_t) (sb * 32 + j)] = rng.normal() * scale + shift;
    }

    const size_t qbytes = row_bytes((int) Type::Q4_K, kN);
    if (qbytes != (size_t) (kN / 256) * 144) {
        std::fprintf(stderr, "FAIL: unexpected Q4_K row_bytes %zu\n", qbytes);
        return 1;
    }

    std::vector<uint8_t> q_strata(qbytes, 0xA5), q_ggml(qbytes, 0x5A);
    strata::poly::quantize_q4_K_ref(src.data(), q_strata.data(), kN);
    quantize_row_q4_K_ref(src.data(), reinterpret_cast<block_q4_K*>(q_ggml.data()), kN);

    std::vector<float> d_ggml((size_t) kN), d_strata((size_t) kN), d_ref((size_t) kN);
    dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(q_strata.data()), d_ggml.data(), kN);
    if (!dequant_row(Type::Q4_K, q_strata.data(), d_strata.data(), kN)) {
        std::fprintf(stderr, "FAIL: strata dequant_row(Q4_K) returned false\n");
        return 1;
    }
    dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(q_ggml.data()), d_ref.data(), kN);

    if (std::memcmp(d_ggml.data(), d_strata.data(), (size_t) kN * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: strata dequant_row(Q4_K) differs from ggml dequantize_row_q4_K\n");
        return 1;
    }

    double sum_sq = 0.0, src_sq = 0.0, ref_diff_sq = 0.0;
    float max_err = 0.0f, max_ref_diff = 0.0f;
    for (int64_t i = 0; i < kN; ++i) {
        const float e = std::fabs(d_ggml[(size_t) i] - src[(size_t) i]);
        const float dr = std::fabs(d_ggml[(size_t) i] - d_ref[(size_t) i]);
        sum_sq += (double) e * e;
        src_sq += (double) src[(size_t) i] * src[(size_t) i];
        ref_diff_sq += (double) dr * dr;
        max_err = std::max(max_err, e);
        max_ref_diff = std::max(max_ref_diff, dr);
    }
    const double rmse = std::sqrt(sum_sq / (double) kN);
    const double rel_rmse = std::sqrt(sum_sq / std::max(src_sq, 1e-30));
    const double ref_diff_rmse = std::sqrt(ref_diff_sq / (double) kN);
    std::printf("quantize_q4_K_ref (n=%lld): RMSE=%.6f rel_RMSE=%.4f max_err=%.6f vs_ggml_max_diff=%.6g\n",
                (long long) kN, rmse, rel_rmse, max_err, (double) max_ref_diff);
    if (!(rel_rmse < 0.08) || !(max_err < 0.10f) || !(ref_diff_rmse == 0.0) || !(max_ref_diff == 0.0f)) {
        std::fprintf(stderr, "FAIL: Q4_K round-trip out of bounds (rel_rmse=%.6f max_err=%.6f ref_diff=%.6g)\n",
                     rel_rmse, max_err, (double) max_ref_diff);
        return 1;
    }
    if (std::memcmp(q_strata.data(), q_ggml.data(), qbytes) != 0) {
        std::fprintf(stderr, "FAIL: quantize_q4_K_ref bytes differ from ggml quantize_row_q4_K_ref\n");
        return 1;
    }

    // 2. Edge cases: all-zeros, constant negative, constant positive, mixed zero + huge sub-blocks
    {
        constexpr int64_t kE = 1024;
        std::vector<float> edge((size_t) kE, 0.0f);
        // Block 0: all zeros
        // Block 1: constant negative (-0.37f)
        for (int i = 256; i < 512; ++i) edge[(size_t) i] = -0.37f;
        // Block 2: constant positive (+0.42f)
        for (int i = 512; i < 768; ++i) edge[(size_t) i] = 0.42f;
        // Block 3: mixed sub-blocks 0..7 exercising packed 6-bit high scale/min bits + zero sub-block
        const float sb_scales[8] = {0.0f, 1.0f, 0.001f, 3.5f, 0.5f, 4.0f, 0.0f, 2.25f};
        for (int j = 0; j < 8; ++j) {
            for (int l = 0; l < 32; ++l) {
                edge[(size_t) (768 + j * 32 + l)] = sb_scales[j] * ((float) (l - 16) / 16.0f);
            }
        }
        std::vector<uint8_t> qe(row_bytes((int) Type::Q4_K, kE), 0xCC);
        std::vector<uint8_t> qe_ref(row_bytes((int) Type::Q4_K, kE), 0x33);
        strata::poly::quantize_q4_K_ref(edge.data(), qe.data(), kE);
        quantize_row_q4_K_ref(edge.data(), reinterpret_cast<block_q4_K*>(qe_ref.data()), kE);

        std::vector<float> de((size_t) kE), de_ref((size_t) kE);
        dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(qe.data()), de.data(), kE);
        dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(qe_ref.data()), de_ref.data(), kE);

        for (int i = 0; i < 256; ++i) {
            if (de[(size_t) i] != 0.0f) {
                std::fprintf(stderr, "FAIL: zero block[%d] dequantized to %.6g\n", i, de[(size_t) i]);
                return 1;
            }
        }
        for (int i = 256; i < 512; ++i) {
            if (std::fabs(de[(size_t) i] - (-0.37f)) > 1e-2f) {
                std::fprintf(stderr, "FAIL: const-neg[%d]=%.6g\n", i, de[(size_t) i]);
                return 1;
            }
        }
        for (int i = 512; i < 768; ++i) {
            if (std::fabs(de[(size_t) i] - 0.42f) > 1e-2f) {
                std::fprintf(stderr, "FAIL: const-pos[%d]=%.6g\n", i, de[(size_t) i]);
                return 1;
            }
        }
        for (int i = 0; i < kE; ++i) {
            if (std::fabs(de[(size_t) i] - de_ref[(size_t) i]) > 1e-5f) {
                std::fprintf(stderr, "FAIL: edge[%d] strata=%.6g ggml=%.6g\n", i, de[(size_t) i], de_ref[(size_t) i]);
                return 1;
            }
        }
    }

    // 3. Never-upsize byte-size rule matrix (n_in = 2048)
    {
        constexpr int64_t kCols = 2048;
        auto src_row_bytes = [&](int t) -> size_t {
            if (t == 0) return (size_t) kCols * 4;       // F32
            if (t == 1 || t == 30) return (size_t) kCols * 2;   // F16 / BF16
            return row_bytes(t, kCols);
        };
        auto would_requant = [&](int src_t, int dst_t) -> bool {
            const size_t sb = src_row_bytes(src_t), db = row_bytes(dst_t, kCols);
            return db > 0 && db < sb;
        };
        // Must downsize:
        if (!would_requant(0, 12) || !would_requant(30, 12) || !would_requant(1, 12) ||
            !would_requant(8, 12) || !would_requant(14, 12) || !would_requant(13, 12) ||
            !would_requant(8, 14) || !would_requant(14, 13) || !would_requant(13, 20)) {
            std::fprintf(stderr, "FAIL: expected downsizing requant pair rejected\n");
            return 1;
        }
        // Must NEVER upsize or same-size round-trip:
        if (would_requant(12, 12) || would_requant(12, 13) || would_requant(12, 14) ||
            would_requant(12, 2)  || would_requant(12, 20) || would_requant(12, 6) ||
            would_requant(2, 12)  || would_requant(2, 13)  || would_requant(2, 20) ||
            would_requant(13, 13) || would_requant(13, 6)  || would_requant(14, 14) ||
            would_requant(23, 12) || would_requant(17, 12) || would_requant(40, 12)) {
            std::fprintf(stderr, "FAIL: never-upsize guard allowed same-size or upsize pair\n");
            return 1;
        }
    }
    return 0;
}

}  // namespace

int main() {
    using namespace strata::core;
    auto initial=sample_host_memory();
    if(!initial || !initial->limit || initial->available>initial->limit) return 1;
    set_memory_limit_bytes(1);
    auto capped=sample_host_memory();
    set_memory_limit_bytes(0);
    if(!capped || capped->available>1 || capped->source!=MemorySource::flag) return 1;
    std::printf("macOS memory guard: known physical sample and operator cap applied\n");
    if (test_q4_k_roundtrip() != 0) return 1;
    return 0;
}
