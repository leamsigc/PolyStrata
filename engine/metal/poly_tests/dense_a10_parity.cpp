// metal/poly_tests/dense_a10_parity.cpp - Unit parity & micro-benchmark for Apple10 Metal 4
// Intra-TG + Single-Dispatch Cross-TG Split-K COOP_K4 Dense GEMM (Q8_0, Q6_K, Q4_K, Q5_K),
// multi-matrix single-dispatch fusion, FP32->FP16 & SwiGLU->FP16 helpers, 1000-iter Split-K
// coherence stress, and Metal ICB Graph capture/replay.
//
// Runs on all Macs:
//  - On non-Apple10 (e.g. M4): verifies metal_dense_a10_enabled() == false, 0 GPU bytes allocated,
//    f32_to_half & swiglu_to_half live GPU parity (including clamp + non-multiple-of-4 tails),
//    and compile-checks all dense_a10.metal pipelines.
//  - On Apple10: runs full live GPU numerical parity vs exact FP32 reference across all 4 formats,
//    single + multi-matrix (count=2,3,5, non-multiple-of-32 outputs), single-dispatch SK=2/4 parity
//    (count=1,2,3 + non-mult-16 tails), 1000-iter back-to-back Split-K coherence stress test,
//    rows in {4,5,8,9,12,15,16}, 0xFF NaN output poisoning, and ICB Graph capture/replay.
//  - Optional --bench flag on Apple10: sweeps {16,8,1} vs {16,4,2}, {16,2,4}, {16,2,2}, {16,4,4}
//    across 4096->2048, 2048->512+512, 512->2048, 8192->256, and 2048->12544 at rows=4,8,15.
#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;
namespace q = strata::quant;

namespace {

constexpr const char* kAllPipelines[] = {
    "poly_a10_f32_to_half",
    "poly_a10_swiglu_to_half",
    "poly_a10_repack_q6k_planar",
    "poly_a10_ksg_coop_q8_0_32_k4_d",
    "poly_a10_ksg_coop_q8_0_32_k4_d_hoist",
    "poly_a10_ksg_coop_q8_0_16_k2_d",
    "poly_a10_ksg_coop_q8_0_16_k4_d",
    "poly_a10_ksg_coop_q8_0_16_k8_d",
    "poly_a10_ksg_coop_q8_0_16_k2_sk",
    "poly_a10_ksg_coop_q8_0_16_k4_sk",
    "poly_a10_ksg_coop_q8_0_16_k8_sk",
    "poly_a10_ksg_coop_q6_K_16_k2_d",
    "poly_a10_ksg_coop_q6_K_16_k4_d",
    "poly_a10_ksg_coop_q4_K_16_k2_d",
    "poly_a10_ksg_coop_q4_K_16_k4_d",
    "poly_a10_ksg_coop_q5_K_16_k2_d",
    "poly_a10_ksg_coop_q5_K_16_k4_d",
    "poly_a10_ksg_coop_planar_q6_K_16_k2_d",
    "poly_a10_ksg_coop_planar_q6_K_16_k4_d",
    "poly_a10_ksg_coop_tm32_q8_0_32_k4_d",
    "poly_a10_ksg_coop_tm32_q8_0_32_k4_d_hoist",
    "poly_a10_ksg_coop_tm32_q8_0_16_k2_d",
    "poly_a10_ksg_coop_tm32_q8_0_16_k4_d",
    "poly_a10_ksg_coop_tm32_q8_0_16_k8_d",
    "poly_a10_ksg_coop_tm32_q8_0_16_k2_sk",
    "poly_a10_ksg_coop_tm32_q8_0_16_k4_sk",
    "poly_a10_ksg_coop_tm32_q8_0_16_k8_sk",
    "poly_a10_ksg_coop_tm32_q6_K_16_k2_d",
    "poly_a10_ksg_coop_tm32_q6_K_16_k4_d",
    "poly_a10_ksg_coop_tm32_q4_K_16_k2_d",
    "poly_a10_ksg_coop_tm32_q4_K_16_k4_d",
    "poly_a10_ksg_coop_tm32_q5_K_16_k2_d",
    "poly_a10_ksg_coop_tm32_q5_K_16_k4_d",
    "poly_a10_ksg_coop_tm32_planar_q6_K_16_k2_d",
    "poly_a10_ksg_coop_tm32_planar_q6_K_16_k4_d",
    "poly_a10_ksg_coop_bf16_16_k4_d",
    "poly_a10_ksg_coop_bf16_16_k8_d",
    "poly_a10_ksg_coop_bf16_32_k4_d",
    "poly_a10_ksg_coop_q8_0_k8_32_k4_d",
    "poly_a10_ksg_coop_q8_0_k8_16_k2_d",
    "poly_a10_ksg_coop_q8_0_k8_16_k4_d",
    "poly_a10_ksg_coop_q8_0_k8_16_k8_d",
    "poly_a10_ksg_coop_q8_0_k8_16_k2_sk",
    "poly_a10_ksg_coop_q8_0_k8_16_k4_sk",
    "poly_a10_ksg_coop_q8_0_k8_16_k8_sk",
    "poly_a10_ksg_coop_tm32_q8_0_k8_32_k4_d",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k2_d",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k4_d",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k8_d",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k2_sk",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k4_sk",
    "poly_a10_ksg_coop_tm32_q8_0_k8_16_k8_sk",
};

struct V2PipeSpec {
    const char* name;
    uint32_t min_threads;
};

constexpr V2PipeSpec kFastMathGemmPipelines[] = {
    {"poly_a10_ksg_coop_q8_0_32_k4_d",             128u},
    {"poly_a10_ksg_coop_q8_0_32_k4_d_hoist",       128u},
    {"poly_a10_ksg_coop_tm32_q8_0_32_k4_d",        128u},
    {"poly_a10_ksg_coop_tm32_q8_0_32_k4_d_hoist",  128u},
    {"poly_a10_ksg_coop_q8_0_16_k4_d",             128u},
    {"poly_a10_ksg_coop_q8_0_16_k8_d",             256u},
    {"poly_a10_ksg_coop_q8_0_16_k8_sk",            256u},
    {"poly_a10_ksg_coop_tm32_q8_0_16_k8_sk",       256u},
    {"poly_a10_dense_simt_k8_k1_r1",               128u},
    {"poly_a10_dense_simt_k8_k1_r2",               128u},
    {"poly_a10_dense_simt_k8_k1_r3",               128u},
    {"poly_a10_dense_simt_k8_k1_r4",               128u},
    {"poly_a10_dense_simt_k8_k1_r5",               128u},
    {"poly_a10_dense_simt_k8_k1_r6",               128u},
    {"poly_a10_dense_simt_k8_k1_r7",               128u},
    {"poly_a10_dense_simt_k8_k1_r8",               128u},
    {"poly_a10_dense_simt_k8_k4_r1",               128u},
    {"poly_a10_dense_simt_k8_k4_r2",               128u},
    {"poly_a10_dense_simt_k8_k4_r3",               128u},
    {"poly_a10_dense_simt_k8_k4_r4",               128u},
    {"poly_a10_dense_simt_k8_k4_r5",               128u},
    {"poly_a10_dense_simt_k8_k4_r6",               128u},
    {"poly_a10_dense_simt_k8_k4_r7",               128u},
    {"poly_a10_dense_simt_k8_k4_r8",               128u},
};

constexpr V2PipeSpec kQ6kV2Pipelines[] = {
    {"poly_a10_nw4_q6_K_d",               128u},
    {"poly_a10_nw4_planar_q6_K_d",        128u},
    {"poly_a10_nw4_lopipe_q6_K_d",        128u},
    {"poly_a10_nw4_lopipe_planar_q6_K_d", 128u},
};

struct Q6kV2OverrideGuard {
    explicit Q6kV2OverrideGuard(int v) noexcept { p::metal_dense_a10_q6k_v2_set_override(v); }
    ~Q6kV2OverrideGuard() { p::metal_dense_a10_q6k_v2_set_override(-1); }
};

int check_compile_all_pipelines() {
    const auto& simt_src = md::dense_a10_simt_source();
    const auto& src = md::dense_a10_source();
    int bad = 0;
    auto is_simt_kernel = [](const char* fn) {
        return std::strcmp(fn, "poly_a10_f32_to_half") == 0 ||
               std::strcmp(fn, "poly_a10_swiglu_to_half") == 0 ||
               std::strcmp(fn, "poly_a10_repack_q6k_planar") == 0 ||
               std::strncmp(fn, "poly_a10_dense_simt_k8_", 23) == 0;
    };
    for (const char* fn : kAllPipelines) {
        std::string err;
        const bool simt = is_simt_kernel(fn);
        const char* lib = simt ? "poly_dense_a10_simt" : "poly_dense_a10";
        const std::string& use_src = simt ? simt_src : src;
        if (!g::metal::pipeline(lib, use_src.c_str(), fn, err)) {
            std::printf("FAIL compile %s (%s): %s\n", fn, lib, err.c_str());
            ++bad;
        }
    }
    for (const auto& vp : kQ6kV2Pipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10_q6k_v2", src.c_str(), vp.name, err, /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile (fast_math) %s: %s\n", vp.name, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            if (mt < vp.min_threads) {
                std::printf("FAIL max_threads (fast_math) %s: got %u < required %u\n",
                            vp.name, mt, vp.min_threads);
                ++bad;
            }
        }
    }
    for (const auto& vp : kFastMathGemmPipelines) {
        std::string err;
        const bool simt = is_simt_kernel(vp.name);
        const char* lib = simt ? "poly_dense_a10_simt" : "poly_dense_a10";
        const std::string& use_src = simt ? simt_src : src;
        auto* pipe = g::metal::pipeline(lib, use_src.c_str(), vp.name, err, /*fast_math=*/true);
        if (!pipe) {
            std::printf("FAIL compile (fast_math, %s) %s: %s\n", lib, vp.name, err.c_str());
            ++bad;
        } else {
            const uint32_t mt = g::metal::max_threads(pipe);
            if (mt < vp.min_threads) {
                std::printf("FAIL max_threads (fast_math, %s) %s: got %u < required %u\n",
                            lib, vp.name, mt, vp.min_threads);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu/%zu poly_dense_a10{,_simt} (safe) + %zu/%zu (fast_math) + %zu/%zu poly_dense_a10_q6k_v2 pipelines compiled (max_threads OK)\n",
                    std::size(kAllPipelines), std::size(kAllPipelines),
                    std::size(kFastMathGemmPipelines), std::size(kFastMathGemmPipelines),
                    std::size(kQ6kV2Pipelines), std::size(kQ6kV2Pipelines));
    }
    return bad;
}

int test_f32_to_half_parity(g::Stream s) {
    int bad = 0;
    for (int count : {4096, 4099, 17, 1}) {
        std::vector<float> src(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            if (i == 0) src[i] = 100000.0f;
            else if (i == 1 && count > 1) src[i] = -100000.0f;
            else if (i == 2 && count > 2) src[i] = 0.0f;
            else if (i == 3 && count > 3) src[i] = -0.0f;
            else src[i] = 12.5f * std::sin(float(i) * 0.19f + 0.3f);
        }
        Buffer d_src(src);
        Buffer d_dst(size_t(count) * sizeof(uint16_t));
        ck(g::memset_async(d_dst.ptr, 0xFF, size_t(count) * sizeof(uint16_t), s));
        md::dense_a10_f32_to_half_raw(d_src.as(), d_dst.ptr, count, s);
        ck(g::stream_synchronize(s));
        auto got_bits = d_dst.read<uint16_t>(size_t(count));
        int mis = 0;
        float max_err = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float clamped = std::clamp(src[i], -65504.0f, 65504.0f);
            const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
            const float got = ggml_fp16_to_fp32(got_bits[size_t(i)]);
            const float d = std::fabs(got - ref);
            max_err = std::max(max_err, d);
            if (!std::isfinite(got) || d > 1e-3f * (1.0f + std::fabs(ref))) ++mis;
        }
        if (mis > 0) {
            std::printf("FAIL poly_a10_f32_to_half(count=%d): %d mismatches, max_err=%g\n", count, mis, max_err);
            ++bad;
        }
    }
    if (bad == 0) std::printf("PASS poly_a10_f32_to_half parity (aligned + tail + saturation)\n");
    return bad;
}

int test_swiglu_to_half_parity(g::Stream s) {
    int bad = 0;
    const float limits[] = {0.0f, std::numeric_limits<float>::infinity(), 7.0f};
    for (float lim : limits) {
        for (int count : {2048, 2051, 13}) {
            std::vector<float> gate(static_cast<size_t>(count)), up(static_cast<size_t>(count));
            for (int i = 0; i < count; ++i) {
                if (i == 0) { gate[i] = 15.0f; up[i] = 12.0f; }        // gate > lim, up > lim
                else if (i == 1) { gate[i] = -12.0f; up[i] = -11.0f; } // gate < -lim (NOT lower-clamped!), up < -lim
                else if (i == 2) { gate[i] = 2000.0f; up[i] = 1000.0f; } // saturates half when unclamped
                else {
                    gate[i] = 9.0f * std::sin(float(i) * 0.23f + 0.1f);
                    up[i] = 9.0f * std::cos(float(i) * 0.31f - 0.2f);
                }
            }
            Buffer d_g(gate), d_u(up), d_out(size_t(count) * sizeof(uint16_t));
            ck(g::memset_async(d_out.ptr, 0xFF, size_t(count) * sizeof(uint16_t), s));
            md::dense_a10_swiglu_to_half_raw(d_g.as(), d_u.as(), d_out.ptr, count, lim, s);
            ck(g::stream_synchronize(s));
            auto got_bits = d_out.read<uint16_t>(size_t(count));
            const bool do_clamp = (std::isfinite(lim) && lim > 0.0f);
            int mis = 0;
            float max_err = 0.0f;
            for (int i = 0; i < count; ++i) {
                float gv = gate[i];
                float uv = up[i];
                if (do_clamp) {
                    gv = std::min(gv, lim);
                    uv = std::clamp(uv, -lim, lim);
                }
                const float ref_f = std::clamp((gv / (1.0f + std::exp(-gv))) * uv, -65504.0f, 65504.0f);
                const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ref_f));
                const float got = ggml_fp16_to_fp32(got_bits[size_t(i)]);
                const float d = std::fabs(got - ref);
                max_err = std::max(max_err, d);
                if (!std::isfinite(got) || d > 2e-3f * (1.0f + std::fabs(ref))) ++mis;
            }
            if (mis > 0) {
                std::printf("FAIL poly_a10_swiglu_to_half(lim=%g, count=%d): %d mismatches, max_err=%g\n",
                            lim, count, mis, max_err);
                ++bad;
            }
        }
    }
    if (bad == 0) std::printf("PASS poly_a10_swiglu_to_half parity (unclamped + inf + finite clamp + tails)\n");
    return bad;
}

std::vector<uint8_t> ref_repack_q6k_planar(const uint8_t* src, const int32_t* row_idx, int ni, int n_rows) {
    const int n_sb = ni / 256;
    const size_t row_bytes = size_t(n_sb) * 210u;
    std::vector<uint8_t> dst(size_t(n_rows) * row_bytes, 0);
    for (int r = 0; r < n_rows; ++r) {
        const int src_r = row_idx ? row_idx[r] : r;
        const uint8_t* sr = src + size_t(src_r) * row_bytes;
        uint8_t* dr = dst.data() + size_t(r) * row_bytes;
        uint8_t* d_ql = dr;
        uint8_t* d_qh = dr + size_t(n_sb) * 128u;
        uint8_t* d_sc = dr + size_t(n_sb) * 192u;
        uint8_t* d_d  = dr + size_t(n_sb) * 208u;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* bl = sr + size_t(sb) * 210u;
            std::memcpy(d_ql + size_t(sb) * 128u, bl, 128u);
            std::memcpy(d_qh + size_t(sb) * 64u,  bl + 128u, 64u);
            std::memcpy(d_sc + size_t(sb) * 16u,  bl + 192u, 16u);
            std::memcpy(d_d  + size_t(sb) * 2u,   bl + 208u, 2u);
        }
    }
    return dst;
}

int test_repack_q6k_planar_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(60601u);
    for (int ni : {2048, 4096}) {
        const int src_rows = 64;
        const int n_sb = ni / 256;
        const size_t row_bytes = size_t(n_sb) * 210u;
        if ((row_bytes % 16u) != 0u) {
            std::printf("FAIL repack_q6k_planar(ni=%d): row_bytes=%zu not 16B-aligned\n", ni, row_bytes);
            return 1;
        }
        std::vector<uint8_t> h_src(size_t(src_rows) * row_bytes);
        for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = uint8_t(rng() & 0xFFu);

        Buffer d_src(h_src.size());
        d_src.put(h_src.data(), h_src.size());

        // 1) Out-of-place identity repack
        {
            Buffer d_dst(h_src.size());
            ck(g::memset_async(d_dst.ptr, 0xA5, h_src.size(), s));
            if (!p::metal_dense_a10_repack_q6k_planar(d_src.ptr, nullptr, d_dst.ptr, ni, src_rows, s)) {
                std::printf("FAIL repack_q6k_planar(ni=%d, identity): dispatch returned false\n", ni);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got = d_dst.read<uint8_t>(h_src.size());
                auto ref = ref_repack_q6k_planar(h_src.data(), nullptr, ni, src_rows);
                if (got != ref) {
                    std::printf("FAIL repack_q6k_planar(ni=%d, identity): byte mismatch\n", ni);
                    ++bad;
                }
            }
        }
        // 2) Out-of-place gathered repack (non-contiguous row_idx, including duplicate/out-of-order rows)
        {
            const int n_out = (ni == 2048) ? 4099 : 37;
            std::vector<int32_t> idx(static_cast<size_t>(n_out));
            for (int i = 0; i < n_out; ++i) idx[size_t(i)] = (i * 19 + 7) % src_rows;
            Buffer d_idx(idx.size() * sizeof(int32_t));
            d_idx.put(idx.data(), idx.size() * sizeof(int32_t));
            Buffer d_dst(size_t(n_out) * row_bytes);
            ck(g::memset_async(d_dst.ptr, 0x5A, size_t(n_out) * row_bytes, s));
            if (!p::metal_dense_a10_repack_q6k_planar(d_src.ptr, d_idx.as<int32_t>(), d_dst.ptr, ni, n_out, s)) {
                std::printf("FAIL repack_q6k_planar(ni=%d, gather=%d): dispatch returned false\n", ni, n_out);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got = d_dst.read<uint8_t>(size_t(n_out) * row_bytes);
                auto ref = ref_repack_q6k_planar(h_src.data(), idx.data(), ni, n_out);
                if (got != ref) {
                    std::printf("FAIL repack_q6k_planar(ni=%d, gather=%d): byte mismatch\n", ni, n_out);
                    ++bad;
                }
            }
        }
        // 3) In-place repack (0 extra bytes!)
        {
            Buffer d_io(h_src.size());
            d_io.put(h_src.data(), h_src.size());
            if (!p::metal_dense_a10_repack_q6k_planar(d_io.ptr, nullptr, d_io.ptr, ni, src_rows, s)) {
                std::printf("FAIL repack_q6k_planar(ni=%d, in-place): dispatch returned false\n", ni);
                ++bad;
            } else {
                ck(g::stream_synchronize(s));
                auto got = d_io.read<uint8_t>(h_src.size());
                auto ref = ref_repack_q6k_planar(h_src.data(), nullptr, ni, src_rows);
                if (got != ref) {
                    std::printf("FAIL repack_q6k_planar(ni=%d, in-place): byte mismatch\n", ni);
                    ++bad;
                }
            }
        }
    }
    // 4) Guard checks: reject in_place with row_bytes > 4096 (ni=6144), in_place with row_idx != nullptr, and ni % 2048 != 0.
    {
        Buffer d_dummy(64);
        Buffer d_idx(sizeof(int32_t));
        if (p::metal_dense_a10_repack_q6k_planar(d_dummy.ptr, nullptr, d_dummy.ptr, 6144, 1, s)) {
            std::printf("FAIL repack_q6k_planar: in_place with ni=6144 (row_bytes=5040 > 4096) must return false\n");
            ++bad;
        }
        if (p::metal_dense_a10_repack_q6k_planar(d_dummy.ptr, d_idx.as<int32_t>(), d_dummy.ptr, 2048, 1, s)) {
            std::printf("FAIL repack_q6k_planar: in_place with row_idx != nullptr must return false\n");
            ++bad;
        }
        if (p::metal_dense_a10_repack_q6k_planar(d_dummy.ptr, nullptr, d_idx.ptr, 1024, 1, s)) {
            std::printf("FAIL repack_q6k_planar: ni=1024 (not mult of 2048) must return false\n");
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS poly_a10_repack_q6k_planar byte-exact parity + guard checks (ni=2048/4096, identity + gather + in-place, 0 extra B)\n");
    }
    return bad;
}

std::vector<uint8_t> make_quant_weights(int type, int ni, int no, std::mt19937& rng) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const size_t row_b = q::row_bytes(type, ni);
    std::vector<uint8_t> raw(size_t(no) * row_b);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> chunk(size_t(std::min(no, 256)) * size_t(ni));
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    for (int r0 = 0; r0 < no; r0 += 256) {
        const int rc = std::min(256, no - r0);
        for (size_t i = 0; i < size_t(rc) * size_t(ni); ++i) chunk[i] = dist(rng);
        ggml_quantize_chunk(gt, chunk.data(), raw.data() + size_t(r0) * row_b, 0, rc, ni, imp.data());
    }
    return raw;
}

// Exact FP32 reference: y[r, o] = sum_k dequant(W)[o, k] * x[r, k] (streaming row-by-row to bound host RAM).
std::vector<float> ref_gemm_f32(int type, const uint8_t* w_raw, int ni, int no,
                                const float* x, int rows) {
    const auto gt = static_cast<ggml_type>(type);
    const auto* traits = ggml_get_type_traits(gt);
    const size_t row_b = q::row_bytes(type, ni);
    std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
    std::vector<float> w_row(static_cast<size_t>(ni));
    for (int o = 0; o < no; ++o) {
        traits->to_float(w_raw + size_t(o) * row_b, w_row.data(), ni);
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + size_t(r) * size_t(ni);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int i = 0;
            for (; i + 3 < ni; i += 4) {
                acc0 += w_row[size_t(i + 0)] * xr[i + 0];
                acc1 += w_row[size_t(i + 1)] * xr[i + 1];
                acc2 += w_row[size_t(i + 2)] * xr[i + 2];
                acc3 += w_row[size_t(i + 3)] * xr[i + 3];
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; i < ni; ++i) acc += w_row[size_t(i)] * xr[i];
            y[size_t(r) * size_t(no) + size_t(o)] = acc;
        }
    }
    return y;
}

struct ErrStat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool ok = true;
};

ErrStat check_err(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol = 5e-3f) {
    ErrStat st;
    float max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.max_abs = std::numeric_limits<float>::infinity();
            st.rel_err = std::numeric_limits<float>::infinity();
            st.ok = false;
            return st;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        st.max_abs = std::max(st.max_abs, std::fabs(got[i] - ref[i]));
    }
    st.rel_err = st.max_abs / (1e-6f + max_ref);
    st.ok = std::isfinite(st.max_abs) && st.rel_err <= rel_tol;
    return st;
}

int test_splitk_a10_policy(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL splitk_policy: %s\n", msg);
            ++bad;
        }
    };

    // With STRATA_METAL_SPLITK_A10 forced ON (default when dense_a10 active): narrow-N Q8_0 with ni >= 2048 selects Split-K
    // (preserving K_SG == 8 for net >= 16 K-splits); ni < 2048 stays on 16_k8. Pin NO_SK2=0 for baseline checks.
    p::metal_dense_a10_no_sk2_set_override(0);
    p::metal_splitk_a10_set_override(1);
    expect(md::splitk_a10_flag_on(), "splitk override(1) must set flag ON");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048)) == "16_k8_s2",
           "wo 4096->2048 must select 16_k8_s2 when SPLITK_A10=1");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024)) == "16_k8_s2",
           "sh_gu 2048->1024 must select 16_k8_s2 when SPLITK_A10=1");
    expect(std::string_view(md::dense_a10_pick_label(8, 512, 2048)) == "16_k8",
           "sh_down 512->2048 (ni < 2048) must stay 16_k8 when SPLITK_A10=1");
    expect(std::string_view(md::dense_a10_pick_label(8, 8192, 256)) == "16_k8_s4",
           "gr_down 8192->256 must select 16_k8_s4 when SPLITK_A10=1");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 12352)) == "32_k4",
           "qkvz_ba 2048->12352 must stay 32_k4");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 8192)) == "16_k4",
           "wq 2048->8192 must stay 16_k4");

    // With STRATA_METAL_SPLITK_A10 forced OFF: only Cross-TG Split-K disables -> falls back to sk=1 (16_k8),
    // while dense_a10 itself remains active on Apple10.
    p::metal_splitk_a10_set_override(0);
    expect(!md::splitk_a10_flag_on(), "splitk override(0) must set flag OFF");
    expect(!p::metal_splitk_a10_enabled(), "metal_splitk_a10_enabled() must be false when override(0)");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048)) == "16_k8",
           "wo 4096->2048 must fall back to 16_k8 when SPLITK_A10=0");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024)) == "16_k8",
           "sh_gu 2048->1024 must fall back to 16_k8 when SPLITK_A10=0");
    expect(std::string_view(md::dense_a10_pick_label(8, 512, 2048)) == "16_k8",
           "sh_down 512->2048 must fall back to 16_k8 when SPLITK_A10=0");
    expect(std::string_view(md::dense_a10_pick_label(8, 8192, 256)) == "16_k8",
           "gr_down 8192->256 must fall back to 16_k8 when SPLITK_A10=0");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 12352)) == "32_k4",
           "qkvz_ba must remain 32_k4 when SPLITK_A10=0");

    if (is_a10) {
        p::metal_dense_a10_set_override(1);
        expect(p::metal_dense_a10_enabled(), "dense_a10 must stay active when SPLITK_A10=0");
        expect(!p::metal_splitk_a10_enabled(), "splitk_a10 must stay disabled when SPLITK_A10=0");
        p::metal_splitk_a10_set_override(1);
        expect(p::metal_splitk_a10_enabled(), "splitk_a10 must enable when SPLITK_A10=1 on Apple10");
        p::metal_dense_a10_set_override(-1);
    } else {
        p::metal_splitk_a10_set_override(1);
        expect(!p::metal_splitk_a10_enabled(), "splitk_a10 must stay false on non-Apple10");
    }

    p::metal_splitk_a10_set_override(-1);

    // TM32 gate policy & Q6_K LM head K_SG=4 selection check (17..32 vs <=16; pin Q6K_V2=0 for legacy v1 checks)
    p::metal_dense_a10_q6k_v2_set_override(0);
    p::metal_dense_a10_tm32_set_override(0);
    expect(!md::dense_a10_tm32_flag_on(), "tm32 override(0) must set flag OFF");
    expect(!p::metal_dense_a10_tm32_enabled(), "metal_dense_a10_tm32_enabled() must be false when override(0)");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 28)) == "16_k2",
           "lm_head Q6_K rows=28 must stay 16_k2 when TM32=0 and Q6K_V2=0");
    p::metal_dense_a10_tm32_set_override(1);
    expect(md::dense_a10_tm32_flag_on(), "tm32 override(1) must set flag ON");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 16)) == "16_k2",
           "lm_head Q6_K rows=16 must stay 16_k2 when TM32=1 and Q6K_V2=0");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 28)) == "16_k4",
           "lm_head Q6_K rows=28 must select 16_k4 when TM32=1 and Q6K_V2=0");

    // STRATA_METAL_DENSE_A10_Q6K_V2 gate policy check (0=off, 1=nw4_pipe, 2=nw4_lopipe, invalid->0)
    expect(md::dense_a10_q6k_v2_flag_val() == 0, "q6k_v2 override(0) must return 0");
    expect(p::metal_dense_a10_q6k_v2_mode() == 0, "metal_dense_a10_q6k_v2_mode() must be 0 when override(0)");
    p::metal_dense_a10_q6k_v2_set_override(1);
    expect(md::dense_a10_q6k_v2_flag_val() == 1, "q6k_v2 override(1) must return 1");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 8)) == "16_k2",
           "raw lm_head Q6_K rows=8 (<12) must stay off v2 when Q6K_V2=1");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 12)) == "nw4_pipe",
           "raw lm_head Q6_K rows=12 must select nw4_pipe when Q6K_V2=1");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 512, 12)) == "16_k4",
           "small Q6_K (no=512 < 4096) must stay on v1 when Q6K_V2=1");
    p::metal_dense_a10_q6k_v2_set_override(2);
    expect(md::dense_a10_q6k_v2_flag_val() == 2, "q6k_v2 override(2) must return 2");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 8)) == "16_k2",
           "raw lm_head Q6_K rows=8 (<12) must stay off v2 when Q6K_V2=2");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 12)) == "nw4_lopipe",
           "raw lm_head Q6_K rows=12 must select nw4_lopipe when Q6K_V2=2");
    p::metal_dense_a10_q6k_v2_set_override(99);
    expect(md::dense_a10_q6k_v2_flag_val() == 0, "invalid q6k_v2 override(99) must clamp to 0");

    if (!is_a10) {
        p::metal_dense_a10_set_override(1);
        p::metal_a10_batch_r32_set_override(1);
        p::metal_dense_a10_q6k_v2_set_override(1);
        expect(!p::metal_a10_batch_r32_enabled(), "non-Apple10 must disable A10_BATCH_R32");
        expect(!p::metal_dense_a10_tm32_enabled(), "non-Apple10 must disable DENSE_A10_TM32");
        expect(p::metal_dense_a10_q6k_v2_mode() == 0, "non-Apple10 must disable DENSE_A10_Q6K_V2=1");
        expect(!p::metal_dense_a10_fits(14, 2048, 248320, 4), "non-Apple10 Q6K_V2=1 fits must be false");
        p::warm_dense_a10_pipelines();
        p::metal_dense_a10_q6k_v2_set_override(2);
        expect(p::metal_dense_a10_q6k_v2_mode() == 0, "non-Apple10 must disable DENSE_A10_Q6K_V2=2");
        expect(p::metal_a10_max_decode_rows() == 16, "non-Apple10 max_decode_rows must stay 16");
        expect(md::dense_a10_scratch_allocated_bytes() == 0, "non-Apple10 A10_BATCH_R32/TM32/Q6K_V2 check must allocate 0 bytes");
        p::metal_dense_a10_q6k_v2_set_override(-1);
        p::metal_a10_batch_r32_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    } else {
        p::metal_dense_a10_set_override(1);
        expect(p::metal_dense_a10_tm32_enabled(), "Apple10: dense_a10=1 + tm32=1 must enable TM32");
        p::metal_dense_a10_q6k_v2_set_override(1);
        expect(p::metal_dense_a10_q6k_v2_mode() == 1, "Apple10: dense_a10=1 + q6k_v2=1 must report mode 1");
        p::metal_dense_a10_q6k_v2_set_override(2);
        expect(p::metal_dense_a10_q6k_v2_mode() == 2, "Apple10: dense_a10=1 + q6k_v2=2 must report mode 2");
        p::metal_dense_a10_q6k_v2_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    }
    p::metal_dense_a10_q6k_v2_set_override(-1);
    p::metal_dense_a10_tm32_set_override(-1);

    // TM32_LARGE gate policy (opt-in, default OFF; Q8_0 {32,4,1} only for rows 17..32, total_no >= 8192)
    p::metal_dense_a10_tm32_set_override(0);
    p::metal_dense_a10_no_sk2_set_override(0);
    p::metal_splitk_a10_set_override(1);
    p::metal_dense_a10_q6k_v2_set_override(0);
    p::metal_dense_a10_tm32_large_set_override(-1);
    expect(md::dense_a10_tm32_large_flag_on() ==
               (md::parse_optional_bool_env("STRATA_METAL_DENSE_A10_TM32_LARGE") == 1),
           "tm32_large default must follow STRATA_METAL_DENSE_A10_TM32_LARGE == 1");
    p::metal_dense_a10_tm32_large_set_override(0);
    expect(!md::dense_a10_tm32_large_flag_on(), "tm32_large override(0) must set flag OFF");
    expect(!p::metal_dense_a10_tm32_large_enabled(), "tm32_large override(0) must disable enabled()");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 9216, 20)) == "16_k4",
           "TM32_LARGE=0 qkv total_no=9216 rows=20 must stay 16_k4");
    p::metal_dense_a10_tm32_large_set_override(1);
    expect(md::dense_a10_tm32_large_flag_on(), "tm32_large override(1) must set flag ON");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 12288, 20)) == "32_k4",
           "TM32_LARGE=1 type=8 total_no=12288 rows=20 must pick 32_k4");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 9216, 20)) == "32_k4",
           "TM32_LARGE=1 type=8 total_no=9216 rows=20 must pick 32_k4");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 9216, 16)) == "16_k4",
           "TM32_LARGE=1 type=8 total_no=9216 rows=16 must stay 16_k4");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 2048, 20)) == "16_k8_s2",
           "TM32_LARGE=1 type=8 total_no=2048 rows=20 must stay 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024, 20)) == "16_k8_s2",
           "TM32_LARGE=1 type=8 total_no=1024 rows=20 must stay 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(14, 2048, 248320, 20)) == "16_k2",
           "TM32_LARGE=1 Q6_K rows=20 must stay 16_k2");
    if (!is_a10) {
        p::metal_dense_a10_set_override(1);
        expect(!p::metal_dense_a10_tm32_large_enabled(), "non-Apple10 must disable TM32_LARGE");
        p::warm_dense_a10_pipelines();
        expect(md::dense_a10_scratch_allocated_bytes() == 0, "non-Apple10 TM32_LARGE must allocate 0 bytes");
        p::metal_dense_a10_set_override(-1);
    } else {
        p::metal_dense_a10_set_override(1);
        expect(p::metal_dense_a10_tm32_large_enabled(), "Apple10 dense_a10=1 + TM32_LARGE=1 must enable");
        p::metal_dense_a10_set_override(-1);
    }
    p::metal_dense_a10_tm32_large_set_override(-1);
    p::metal_dense_a10_q6k_v2_set_override(-1);
    p::metal_dense_a10_tm32_set_override(-1);

    // Phase 1 Track B policy checks: NO_SK2 (0=off, 1=always 16_k8_d, 2=row-adaptive rows>=17), TN32_HOIST, FAST_MATH, PAD_ARRIVE
    p::metal_splitk_a10_set_override(1);
    p::metal_dense_a10_no_sk2_set_override(0);
    expect(md::dense_a10_no_sk2_flag_val() == 0, "no_sk2 override(0) must return 0");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 8)) == "16_k8_s2", "NO_SK2=0 wo r=8 must be 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 28)) == "16_k8_s2", "NO_SK2=0 wo r=28 must be 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024, 28)) == "16_k8_s2", "NO_SK2=0 sh_gu r=28 must be 16_k8_s2");
    p::metal_dense_a10_no_sk2_set_override(1);
    expect(md::dense_a10_no_sk2_flag_val() == 1, "no_sk2 override(1) must return 1");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 8)) == "16_k8", "NO_SK2=1 wo r=8 must be 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 16)) == "16_k8", "NO_SK2=1 wo r=16 must be 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 17)) == "16_k8", "NO_SK2=1 wo r=17 must be 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 32)) == "16_k8", "NO_SK2=1 wo r=32 must be 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024, 8)) == "16_k8", "NO_SK2=1 sh_gu r=8 must be 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 8192, 256, 28)) == "16_k8_s4", "NO_SK2=1 gr_down must stay 16_k8_s4");
    p::metal_dense_a10_no_sk2_set_override(2);
    expect(md::dense_a10_no_sk2_flag_val() == 2, "no_sk2 override(2) must return 2");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 8)) == "16_k8_s2", "NO_SK2=2 wo r=8 must stay 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 16)) == "16_k8_s2", "NO_SK2=2 wo r=16 must stay 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 17)) == "16_k8", "NO_SK2=2 wo r=17 must select 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 28)) == "16_k8", "NO_SK2=2 wo r=28 must select 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 4096, 2048, 32)) == "16_k8", "NO_SK2=2 wo r=32 must select 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024, 16)) == "16_k8_s2", "NO_SK2=2 sh_gu r=16 must stay 16_k8_s2");
    expect(std::string_view(md::dense_a10_pick_label(8, 2048, 1024, 17)) == "16_k8", "NO_SK2=2 sh_gu r=17 must select 16_k8");
    expect(std::string_view(md::dense_a10_pick_label(8, 8192, 256, 28)) == "16_k8_s4", "NO_SK2=2 gr_down r=28 must stay 16_k8_s4");
    p::metal_dense_a10_no_sk2_set_override(99);
    expect(md::dense_a10_no_sk2_flag_val() == 0, "invalid no_sk2 override(99) must clamp to 0");

    if (!is_a10) {
        p::metal_dense_a10_set_override(1);
        p::metal_dense_a10_tn32_hoist_set_override(1);
        p::metal_dense_a10_fast_math_set_override(1);
        p::metal_dense_a10_pad_arrive_set_override(1);
        p::metal_dense_a10_no_sk2_set_override(2);
        expect(!p::metal_dense_a10_tn32_hoist_enabled(), "non-Apple10 must disable TN32_HOIST");
        expect(!p::metal_dense_a10_fast_math_enabled(), "non-Apple10 must disable FAST_MATH");
        expect(!p::metal_dense_a10_pad_arrive_enabled(), "non-Apple10 must disable PAD_ARRIVE");
        expect(p::metal_dense_a10_no_sk2_mode() == 0, "non-Apple10 must report no_sk2_mode == 0");
        p::warm_dense_a10_pipelines();
        expect(md::dense_a10_scratch_allocated_bytes() == 0, "non-Apple10 P1B overrides must allocate 0 bytes");
        p::metal_dense_a10_no_sk2_set_override(-1);
        p::metal_dense_a10_pad_arrive_set_override(-1);
        p::metal_dense_a10_fast_math_set_override(-1);
        p::metal_dense_a10_tn32_hoist_set_override(-1);
        p::metal_dense_a10_set_override(-1);
    }
    p::metal_dense_a10_no_sk2_set_override(-1);
    p::metal_splitk_a10_set_override(-1);
    if (bad == 0) std::printf("PASS STRATA_METAL_SPLITK_A10 & A10_BATCH_R32 & DENSE_A10_TM32 & Q6K_V2 & P1B policy check (is_apple10=%d)\n", int(is_a10));
    return bad;
}

int test_apple10_policy() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    p::metal_dense_a10_q6k_v2_set_override(0);  // pin Q6K_V2=0 for legacy v1 policy checks
    p::metal_dense_a10_set_override(0);
    expect(!p::metal_dense_a10_enabled(), "override(0) must disable dense_a10");
    expect(!p::metal_a10_batch_r32_enabled(), "dense_a10=0 must disable a10_batch_r32");
    expect(p::metal_dense_a10_q6k_v2_mode() == 0, "dense_a10=0 must disable q6k_v2");
    expect(!p::metal_dense_a10_fits(8, 2048, 8192, 8), "fits must be false when disabled");
    p::metal_dense_a10_set_override(1);
    expect(p::metal_dense_a10_enabled(), "override(1) must enable dense_a10 on Apple10");
    g::metal::set_optimize(false);
    expect(!p::metal_dense_a10_enabled(), "optimize=false must disable dense_a10");
    g::metal::set_optimize(true);
    expect(p::metal_dense_a10_enabled(), "optimize=true must re-enable dense_a10");

    // Gate #2 rollback: A10_BATCH_R32=0 keeps Checkpoint #4 rows<=16 limit
    p::metal_a10_batch_r32_set_override(0);
    expect(!p::metal_a10_batch_r32_enabled(), "override(0) must disable a10_batch_r32");
    expect(p::metal_a10_max_decode_rows() == 16, "A10_BATCH_R32=0 must cap max_decode_rows at 16");
    expect(!p::metal_dense_a10_fits(8, 2048, 8192, 17), "A10_BATCH_R32=0: rows=17 must be rejected");
    expect(p::metal_dense_a10_fits(8, 2048, 8192, 16), "A10_BATCH_R32=0: rows=16 must fit");

    // Default / override(1): A10_BATCH_R32=1 widens rows to 4..32
    p::metal_a10_batch_r32_set_override(1);
    expect(p::metal_a10_batch_r32_enabled(), "override(1) must enable a10_batch_r32 on Apple10");
    expect(p::metal_a10_max_decode_rows() == 32, "A10_BATCH_R32=1 must widen max_decode_rows to 32");

    // gr_up 256->8192 stays on cur_mmvq
    expect(!p::metal_dense_a10_fits(8, 256, 8192, 8), "gr_up (ni=256) must be rejected");
    expect(!p::metal_dense_a10_fits(8, 2048, 8192, 3), "rows=3 must be rejected");
    expect(p::metal_dense_a10_fits(8, 2048, 8192, 20), "rows=20 must fit with A10_BATCH_R32=1");
    expect(p::metal_dense_a10_fits(8, 2048, 8192, 24), "rows=24 must fit with A10_BATCH_R32=1");
    expect(p::metal_dense_a10_fits(8, 2048, 8192, 32), "rows=32 must fit with A10_BATCH_R32=1");
    expect(!p::metal_dense_a10_fits(8, 2048, 8192, 33), "rows=33 must be rejected");
    // Q6_K lm_head (Q6K_V2=0): rows 4..8 rejected, rows 9..32 accepted
    expect(!p::metal_dense_a10_fits(14, 2048, 248320, 8), "lm_head Q6_K rows=8 must be rejected when Q6K_V2=0");
    expect(p::metal_dense_a10_fits(14, 2048, 248320, 9), "lm_head Q6_K rows=9 must be accepted");
    expect(p::metal_dense_a10_fits(14, 2048, 248320, 16), "lm_head Q6_K rows=16 must be accepted");
    expect(p::metal_dense_a10_fits(14, 2048, 248320, 32), "lm_head Q6_K rows=32 must be accepted");
    // Q6_K lm_head (Q6K_V2=1 and 2): Target Raw 248K stays rows >= 9 (so rows 4..8 stay on mma256 680-737 GB/s),
    // and multi-matrix Q6_K sum_no >= 65536 stays rows >= 9!
    const int q6_pair[2] = {32768, 32768};
    for (int v2 : {1, 2}) {
        p::metal_dense_a10_q6k_v2_set_override(v2);
        expect(!p::metal_dense_a10_fits(14, 2048, 248320, 4), "lm_head Q6_K rows=4 must stay on mma256 even when Q6K_V2>0");
        expect(!p::metal_dense_a10_fits(14, 2048, 248320, 8), "lm_head Q6_K rows=8 must stay on mma256 even when Q6K_V2>0");
        expect(p::metal_dense_a10_fits(14, 2048, 248320, 9), "lm_head Q6_K rows=9 must be accepted when Q6K_V2>0");
        expect(p::metal_dense_a10_fits(14, 2048, 248320, 32), "lm_head Q6_K rows=32 must be accepted when Q6K_V2>0");
        expect(!p::metal_dense_a10_many_fits(14, 2048, q6_pair, 2, 8),
               "multi-matrix Q6_K sum_no>=65536 rows=8 must stay rejected when Q6K_V2>0");
        expect(p::metal_dense_a10_many_fits(14, 2048, q6_pair, 2, 9),
               "multi-matrix Q6_K sum_no>=65536 rows=9 must be accepted when Q6K_V2>0");
    }
    p::metal_dense_a10_q6k_v2_set_override(0);
    // Core Q8_0 shapes
    expect(p::metal_dense_a10_fits(8, 2048, 12288, 4), "wqkv_gate rows=4 must fit");
    expect(p::metal_dense_a10_fits(8, 2048, 8192, 16), "wq rows=16 must fit");
    expect(p::metal_dense_a10_fits(8, 4096, 2048, 32), "wo rows=32 must fit");
    expect(p::metal_dense_a10_fits(8, 512, 2048, 32), "sh_down rows=32 must fit");
    expect(p::metal_dense_a10_fits(8, 8192, 256, 32), "gr_down rows=32 must fit");
    // Multi-matrix: wqkv_gate (12288) + beta_alpha (64)
    const int pair_ba[2] = {12288, 64};
    expect(p::metal_dense_a10_many_fits(8, 2048, pair_ba, 2, 32), "wqkv_gate+beta_alpha rows=32 must fit");
    const int tiny_pair[2] = {128, 128};
    expect(!p::metal_dense_a10_many_fits(8, 2048, tiny_pair, 2, 8), "sum_no=256 < 512 must be rejected for count>1");

    p::metal_dense_a10_q6k_v2_set_override(-1);
    p::metal_a10_batch_r32_set_override(-1);
    p::metal_dense_a10_set_override(-1);
    if (bad == 0) std::printf("PASS Apple10 policy & eligibility checks (R<=32 + rollback + Q6K_V2)\n");
    return bad;
}

int test_apple10_single_parity(g::Stream s, std::mt19937& rng) {
    Q6kV2OverrideGuard q6v2_pin_off(0);  // ensure v1 Q6_K & TM32 regression coverage even if Q6K_V2 is set in env
    struct Case {
        const char* name;
        int type;
        int ni;
        int no;
        std::vector<int> rows_list;
    };
    const Case cases[] = {
        {"wqkv_gate_q8",   8,  2048, 12288, {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"wq_q8",          8,  2048, 8192,  {4, 8, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"wo_q8",          8,  4096, 2048,  {4, 5, 8, 9, 12, 16, 17, 20, 24, 28, 31, 32}},
        {"sh_down_q8",     8,  512,  2048,  {4, 5, 8, 12, 16, 17, 20, 24, 28, 31, 32}},
        {"gr_down_q8",     8,  8192, 256,   {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"gr_down_inj_q8", 8,  8192, 260,   {4, 9, 16, 17, 24, 28, 31, 32}},
        {"dense_q6k",      14, 2048, 4096,  {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"lm_head_q6k",    14, 2048, 65536, {9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"dense_q4k",      12, 2048, 4096,  {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
        {"dense_q5k",      13, 2048, 4096,  {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}},
    };

    int bad = 0;
    for (const auto& c : cases) {
        auto w_raw = make_quant_weights(c.type, c.ni, c.no, rng);
        Buffer dw(w_raw.size());
        dw.put(w_raw.data(), w_raw.size());

        auto x_all = values(size_t(32) * size_t(c.ni), 0.75f);
        Buffer dx(x_all);
        Buffer dy(size_t(32) * size_t(c.no) * sizeof(float));

        for (int rows : c.rows_list) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            auto ref = ref_gemm_f32(c.type, w_raw.data(), c.ni, c.no, x_all.data(), rows);
            ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
            void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
            if (!xh || !p::metal_dense_a10_mul_f16(c.type, dw.ptr, xh, dy.as(), c.ni, c.no, rows, s)) {
                std::printf("FAIL %s(rows=%d): dispatch returned false\n", c.name, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(rows) * size_t(c.no));
            auto st = check_err(got, ref);
            if (!st.ok) {
                std::printf("FAIL %s(rows=%d): max_abs=%g rel_err=%.2e\n", c.name, rows, st.max_abs, st.rel_err);
                ++bad;
            }
        }
        // Also verify explicit Split-K (16/k4/s2) on wo_q8 across m_tile=1 and TM32 (rows=17,24,28,31,32)
        if (std::string_view(c.name) == "wo_q8") {
            for (int rows : {15, 17, 24, 28, 31, 32}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                auto ref = ref_gemm_f32(c.type, w_raw.data(), c.ni, c.no, x_all.data(), rows);
                ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
                if (!xh || !md::dense_a10_mul_f16_cfg(c.type, dw.ptr, xh, dy.as(), c.ni, c.no, rows, 16, 4, 2, s)) {
                    std::printf("FAIL wo_q8 explicit 16/k4/s2(rows=%d): dispatch failed\n", rows);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto got = dy.read(size_t(rows) * size_t(c.no));
                    auto st = check_err(got, ref);
                    if (!st.ok) {
                        std::printf("FAIL wo_q8 explicit 16/k4/s2(rows=%d): max_abs=%g rel_err=%.2e\n",
                                    rows, st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }
        // Verify TM32=1 vs TM32=0 parity on Q6_K lm_head_q6k (both k2_d and k4_d) and bitwise identity at rows=16!
        if (std::string_view(c.name) == "lm_head_q6k" && p::metal_a10_max_decode_rows() >= 32) {
            Buffer dy_ref(size_t(32) * size_t(c.no) * sizeof(float));
            for (int rows : {16, 17, 28, 31, 32}) {
                void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
                p::metal_dense_a10_tm32_set_override(0);
                ck(g::memset_async(dy_ref.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                const bool ok0 = p::metal_dense_a10_mul_f16(c.type, dw.ptr, xh, dy_ref.as(), c.ni, c.no, rows, s);
                p::metal_dense_a10_tm32_set_override(1);
                ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                const bool ok1 = p::metal_dense_a10_mul_f16(c.type, dw.ptr, xh, dy.as(), c.ni, c.no, rows, s);
                ck(g::stream_synchronize(s));
                p::metal_dense_a10_tm32_set_override(-1);
                if (!ok0 || !ok1) {
                    std::printf("FAIL lm_head_q6k TM32=1 vs 0 (rows=%d): dispatch failed\n", rows);
                    ++bad;
                    continue;
                }
                auto g0 = dy_ref.read(size_t(rows) * size_t(c.no));
                auto g1 = dy.read(size_t(rows) * size_t(c.no));
                if (rows <= 16) {
                    if (std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) != 0) {
                        std::printf("FAIL lm_head_q6k rows=%d: TM32=1 not bitwise identical to TM32=0\n", rows);
                        ++bad;
                    }
                } else {
                    auto st = check_err(g1, g0, 1e-4f);
                    if (!st.ok) {
                        std::printf("FAIL lm_head_q6k TM32=1 vs 0 (rows=%d): max_abs=%g rel_err=%.2e\n",
                                    rows, st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }
    }
    // Full Qwen4 Q6_K LM head shape (ni=2048, no=248320): TM32=1 (k4_d & k2_d) vs TM32=0 (m_tiles=2)
    if (p::metal_a10_max_decode_rows() >= 32) {
        constexpr int lm_ni = 2048;
        constexpr int lm_no = 248320;
        auto w_raw = make_quant_weights(14, lm_ni, lm_no, rng);
        Buffer dw(w_raw.size());
        dw.put(w_raw.data(), w_raw.size());
        auto x_all = values(size_t(32) * size_t(lm_ni), 0.75f);
        Buffer dx(x_all);
        Buffer dy0(size_t(32) * size_t(lm_no) * sizeof(float));
        Buffer dy1(size_t(32) * size_t(lm_no) * sizeof(float));
        for (int rows : {17, 28, 31, 32}) {
            void* xh = p::metal_dense_a10_to_half(dx.as(), lm_ni, rows, s, false);
            p::metal_dense_a10_tm32_set_override(0);
            ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(lm_no) * sizeof(float), s));
            const bool ok0 = p::metal_dense_a10_mul_f16(14, dw.ptr, xh, dy0.as(), lm_ni, lm_no, rows, s);
            p::metal_dense_a10_tm32_set_override(1);
            ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(lm_no) * sizeof(float), s));
            const bool ok1 = p::metal_dense_a10_mul_f16(14, dw.ptr, xh, dy1.as(), lm_ni, lm_no, rows, s);
            ck(g::stream_synchronize(s));
            p::metal_dense_a10_tm32_set_override(-1);
            if (!ok0 || !ok1) {
                std::printf("FAIL lm_head_248320(rows=%d): dispatch failed\n", rows);
                ++bad;
                continue;
            }
            auto g0 = dy0.read(size_t(rows) * size_t(lm_no));
            auto g1 = dy1.read(size_t(rows) * size_t(lm_no));
            auto st = check_err(g1, g0, 1e-4f);
            if (!st.ok) {
                std::printf("FAIL lm_head_248320 TM32=1 vs 0 (rows=%d): max_abs=%g rel_err=%.2e\n",
                            rows, st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }
    if (bad == 0) std::printf("PASS Apple10 single-matrix parity (Q8_0, Q6_K incl. no=248320, Q4_K, Q5_K, rows=4..32, TM32 & Split-K)\n");
    return bad;
}

int test_apple10_multi_parity(g::Stream s, std::mt19937& rng) {
    struct MultiCase {
        const char* name;
        int type;
        int ni;
        std::vector<int> n_outs;
    };
    const MultiCase cases[] = {
        {"pair_wqkv_ba",  8,  2048, {12288, 64}},
        {"pair_sh_gu",    8,  2048, {512, 512}},
        {"triple_qkv",    8,  2048, {8192, 512, 512}},
        {"five_qkv_idx",  8,  2048, {8192, 512, 512, 64, 80}}, // includes non-multiple-of-32 no=80
        {"pair_q4k",      12, 2048, {1024, 1024}},
    };

    int bad = 0;
    for (const auto& c : cases) {
        const int cnt = int(c.n_outs.size());
        std::vector<std::vector<uint8_t>> w_host(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> w_dev(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> y_dev(static_cast<size_t>(cnt));
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            w_host[size_t(j)] = make_quant_weights(c.type, c.ni, c.n_outs[size_t(j)], rng);
            w_dev[size_t(j)] = std::make_unique<Buffer>(w_host[size_t(j)].size());
            w_dev[size_t(j)]->put(w_host[size_t(j)].data(), w_host[size_t(j)].size());
            y_dev[size_t(j)] = std::make_unique<Buffer>(size_t(32) * size_t(c.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = w_dev[size_t(j)]->ptr;
            ys[j] = y_dev[size_t(j)]->as();
        }
        auto x_all = values(size_t(32) * size_t(c.ni), 0.75f);
        Buffer dx(x_all);

        for (int rows : {4, 5, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            for (int j = 0; j < cnt; ++j) {
                ck(g::memset_async(y_dev[size_t(j)]->ptr, 0xFF,
                                   size_t(rows) * size_t(c.n_outs[size_t(j)]) * sizeof(float), s));
            }
            void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
            if (!xh || !p::metal_dense_a10_mul_many_f16(c.type, ws, xh, ys, c.n_outs.data(), cnt, c.ni, rows, s)) {
                std::printf("FAIL multi %s(rows=%d): dispatch returned false\n", c.name, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            for (int j = 0; j < cnt; ++j) {
                auto ref = ref_gemm_f32(c.type, w_host[size_t(j)].data(), c.ni, c.n_outs[size_t(j)],
                                        x_all.data(), rows);
                auto got = y_dev[size_t(j)]->read(size_t(rows) * size_t(c.n_outs[size_t(j)]));
                auto st = check_err(got, ref);
                if (!st.ok) {
                    std::printf("FAIL multi %s[%d](no=%d, rows=%d): max_abs=%g rel_err=%.2e\n",
                                c.name, j, c.n_outs[size_t(j)], rows, st.max_abs, st.rel_err);
                    ++bad;
                }
            }
        }
    }
    if (bad == 0) std::printf("PASS Apple10 multi-matrix fusion parity (count=2,3,5, non-mult-32 outputs, rows=4..32)\n");
    return bad;
}

int test_apple10_splitk_parity(g::Stream s, std::mt19937& rng) {
    struct SkCfg {
        int k_sg;
        int sk;
    };
    struct SkCase {
        const char* name;
        int ni;
        std::vector<int> n_outs;
        std::vector<SkCfg> cfgs;
    };
    const SkCase cases[] = {
        {"wo_1x",          4096, {2048},          {{4, 2}, {2, 4}, {4, 4}, {8, 2}, {8, 4}}},
        {"sh_down_1x",      512, {2048},          {{2, 2}, {2, 4}, {4, 2}}},
        {"tail_1x",        2048, {275},           {{4, 2}, {2, 4}, {4, 4}, {8, 2}, {8, 4}}},
        {"sh_gu_2x",       2048, {512, 512},      {{2, 4}, {4, 2}, {4, 4}, {8, 2}, {8, 4}}},
        {"tail_2x",        2048, {275, 133},      {{2, 4}, {4, 2}, {8, 2}, {8, 4}}},
        {"triple_tail_3x", 2048, {512, 275, 261}, {{2, 4}, {4, 2}, {8, 2}, {8, 4}}},
    };
    const int rows_list[] = {4, 8, 12, 15, 16, 17, 20, 24, 28, 31, 32};

    int bad = 0;
    for (const auto& c : cases) {
        const int cnt = int(c.n_outs.size());
        std::vector<std::vector<uint8_t>> w_host(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> w_dev(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> y_dev(static_cast<size_t>(cnt));
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            w_host[size_t(j)] = make_quant_weights(8, c.ni, c.n_outs[size_t(j)], rng);
            w_dev[size_t(j)] = std::make_unique<Buffer>(w_host[size_t(j)].size());
            w_dev[size_t(j)]->put(w_host[size_t(j)].data(), w_host[size_t(j)].size());
            y_dev[size_t(j)] = std::make_unique<Buffer>(size_t(32) * size_t(c.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = w_dev[size_t(j)]->ptr;
            ys[j] = y_dev[size_t(j)]->as();
        }
        auto x_all = values(size_t(32) * size_t(c.ni), 0.75f);
        Buffer dx(x_all);

        for (int rows : rows_list) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            std::vector<std::vector<float>> refs(static_cast<size_t>(cnt));
            for (int j = 0; j < cnt; ++j) {
                refs[size_t(j)] = ref_gemm_f32(8, w_host[size_t(j)].data(), c.ni, c.n_outs[size_t(j)],
                                               x_all.data(), rows);
            }
            for (const auto& cfg : c.cfgs) {
                for (int j = 0; j < cnt; ++j) {
                    ck(g::memset_async(y_dev[size_t(j)]->ptr, 0xFF,
                                       size_t(rows) * size_t(c.n_outs[size_t(j)]) * sizeof(float), s));
                }
                void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
                if (!xh || !md::dense_a10_mul_many_f16_cfg(8, ws, xh, ys, c.n_outs.data(), cnt, c.ni, rows,
                                                           16, cfg.k_sg, cfg.sk, s)) {
                    std::printf("FAIL splitk %s(k%d/s%d, rows=%d): dispatch returned false\n",
                                c.name, cfg.k_sg, cfg.sk, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                if (!md::dense_a10_tile_arrive_all_zero()) {
                    std::printf("FAIL splitk %s(k%d/s%d, rows=%d): non-zero tile_arrive counter after sync\n",
                                c.name, cfg.k_sg, cfg.sk, rows);
                    ++bad;
                }
                for (int j = 0; j < cnt; ++j) {
                    auto got = y_dev[size_t(j)]->read(size_t(rows) * size_t(c.n_outs[size_t(j)]));
                    auto st = check_err(got, refs[size_t(j)]);
                    if (!st.ok) {
                        std::printf("FAIL splitk %s[%d](k%d/s%d, no=%d, rows=%d): max_abs=%g rel_err=%.2e\n",
                                    c.name, j, cfg.k_sg, cfg.sk, c.n_outs[size_t(j)], rows, st.max_abs, st.rel_err);
                        ++bad;
                    }
                }
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 single-dispatch Split-K parity (SK=2,4; count=1,2,3; non-mult-16 tails; "
                    "rows=4,8,12,15,16,20,24,32; counters==0)\n");
    }
    return bad;
}

int test_apple10_splitk_stress(g::Stream s, std::mt19937& rng) {
    constexpr int kIters = 1000;
    constexpr int kVariants = 8;
    constexpr int kNi = 2048;
    const int kRows = p::metal_a10_batch_r32_enabled() ? 28 : 12;  // 28 exercises TM32 partial 2nd tile (16+12) Split-K!
    constexpr int kNoEven0 = 512;
    constexpr int kNoEven1 = 512;
    constexpr int kNoOdd = 1292;  // non-multiple-of-16 tail (81 tiles)

    auto wg_host = make_quant_weights(8, kNi, kNoEven0, rng);
    auto wu_host = make_quant_weights(8, kNi, kNoEven1, rng);
    auto wo_host = make_quant_weights(8, kNi, kNoOdd, rng);
    Buffer d_wg(wg_host.size()), d_wu(wu_host.size()), d_wo(wo_host.size());
    d_wg.put(wg_host.data(), wg_host.size());
    d_wu.put(wu_host.data(), wu_host.size());
    d_wo.put(wo_host.data(), wo_host.size());

    std::vector<std::vector<float>> x_vars(kVariants);
    std::vector<std::unique_ptr<Buffer>> dx_h(kVariants);
    std::vector<std::vector<float>> ref_e0(kVariants), ref_e1(kVariants), ref_o(kVariants);
    for (int v = 0; v < kVariants; ++v) {
        x_vars[size_t(v)].resize(size_t(kRows) * size_t(kNi));
        for (size_t i = 0; i < x_vars[size_t(v)].size(); ++i) {
            x_vars[size_t(v)][i] = 0.75f * std::sin(float(i) * (0.11f + 0.03f * float(v)) + float(v) * 0.7f);
        }
        Buffer dx_tmp(x_vars[size_t(v)]);
        dx_h[size_t(v)] = std::make_unique<Buffer>(size_t(kRows) * size_t(kNi) * sizeof(uint16_t));
        md::dense_a10_f32_to_half_raw(dx_tmp.as(), dx_h[size_t(v)]->ptr, kRows * kNi, s);
        ck(g::stream_synchronize(s));
        ref_e0[size_t(v)] = ref_gemm_f32(8, wg_host.data(), kNi, kNoEven0, x_vars[size_t(v)].data(), kRows);
        ref_e1[size_t(v)] = ref_gemm_f32(8, wu_host.data(), kNi, kNoEven1, x_vars[size_t(v)].data(), kRows);
        ref_o[size_t(v)]  = ref_gemm_f32(8, wo_host.data(), kNi, kNoOdd,   x_vars[size_t(v)].data(), kRows);
    }

    constexpr int kEvenCount = kIters / 2;
    constexpr int kOddCount = kIters - kEvenCount;
    const size_t e0_el = size_t(kRows) * size_t(kNoEven0);
    const size_t e1_el = size_t(kRows) * size_t(kNoEven1);
    const size_t odd_el = size_t(kRows) * size_t(kNoOdd);

    Buffer d_ye0(size_t(kEvenCount) * e0_el * sizeof(float));
    Buffer d_ye1(size_t(kEvenCount) * e1_el * sizeof(float));
    Buffer d_yo(size_t(kOddCount) * odd_el * sizeof(float));
    ck(g::memset_async(d_ye0.ptr, 0xFF, size_t(kEvenCount) * e0_el * sizeof(float), s));
    ck(g::memset_async(d_ye1.ptr, 0xFF, size_t(kEvenCount) * e1_el * sizeof(float), s));
    ck(g::memset_async(d_yo.ptr,  0xFF, size_t(kOddCount) * odd_el * sizeof(float), s));

    const void* ws_even[2] = {d_wg.ptr, d_wu.ptr};
    const int no_even[2] = {kNoEven0, kNoEven1};
    const void* ws_odd[1] = {d_wo.ptr};
    const int no_odd[1] = {kNoOdd};

    // Enqueue 1000 back-to-back Split-K dispatches with NO host sync in between.
    int bad = 0;
    for (int it = 0; it < kIters; ++it) {
        const int v = it & (kVariants - 1);
        if ((it & 1) == 0) {
            const size_t slot = size_t(it >> 1);
            float* ys_even[2] = {d_ye0.as() + slot * e0_el, d_ye1.as() + slot * e1_el};
            if (!md::dense_a10_mul_many_f16_cfg(8, ws_even, dx_h[size_t(v)]->ptr, ys_even, no_even, 2,
                                                kNi, kRows, 16, 2, 4, s)) {
                std::printf("FAIL splitk_stress iter=%d (even SK=4): dispatch failed\n", it);
                ++bad;
                break;
            }
        } else {
            const size_t slot = size_t(it >> 1);
            float* ys_odd[1] = {d_yo.as() + slot * odd_el};
            if (!md::dense_a10_mul_many_f16_cfg(8, ws_odd, dx_h[size_t(v)]->ptr, ys_odd, no_odd, 1,
                                                kNi, kRows, 16, 4, 2, s)) {
                std::printf("FAIL splitk_stress iter=%d (odd SK=2): dispatch failed\n", it);
                ++bad;
                break;
            }
        }
    }
    ck(g::stream_synchronize(s));

    if (!md::dense_a10_tile_arrive_all_zero()) {
        std::printf("FAIL splitk_stress: non-zero tile_arrive counter after 1000 back-to-back dispatches\n");
        ++bad;
    }

    auto got_e0 = d_ye0.read(size_t(kEvenCount) * e0_el);
    auto got_e1 = d_ye1.read(size_t(kEvenCount) * e1_el);
    auto got_o  = d_yo.read(size_t(kOddCount) * odd_el);
    int fail_iters = 0;
    for (int it = 0; it < kIters; ++it) {
        const int v = it & (kVariants - 1);
        const size_t slot = size_t(it >> 1);
        if ((it & 1) == 0) {
            std::vector<float> s0(got_e0.begin() + std::ptrdiff_t(slot * e0_el),
                                  got_e0.begin() + std::ptrdiff_t((slot + 1) * e0_el));
            std::vector<float> s1(got_e1.begin() + std::ptrdiff_t(slot * e1_el),
                                  got_e1.begin() + std::ptrdiff_t((slot + 1) * e1_el));
            auto st0 = check_err(s0, ref_e0[size_t(v)]);
            auto st1 = check_err(s1, ref_e1[size_t(v)]);
            if (!st0.ok || !st1.ok) {
                if (fail_iters < 5) {
                    std::printf("FAIL splitk_stress iter=%d (SK=4 pair): rel=(%.2e, %.2e)\n",
                                it, st0.rel_err, st1.rel_err);
                }
                ++fail_iters;
            }
        } else {
            std::vector<float> so(got_o.begin() + std::ptrdiff_t(slot * odd_el),
                                  got_o.begin() + std::ptrdiff_t((slot + 1) * odd_el));
            auto sto = check_err(so, ref_o[size_t(v)]);
            if (!sto.ok) {
                if (fail_iters < 5) {
                    std::printf("FAIL splitk_stress iter=%d (SK=2 tail): rel=%.2e\n", it, sto.rel_err);
                }
                ++fail_iters;
            }
        }
    }
    bad += fail_iters;
    if (bad == 0) {
        std::printf("PASS Apple10 1000-iter back-to-back Split-K coherence stress (0 host syncs, "
                    "all 1000 outputs valid, tile_arrive==0)\n");
    }
    return bad;
}

int test_apple10_graph_replay(g::Stream s, std::mt19937& rng) {
    const int ni = 2048, n_ff = 512, n_gr = 260;
    auto w_g_host = make_quant_weights(8, ni, n_ff, rng);
    auto w_u_host = make_quant_weights(8, ni, n_ff, rng);
    auto w_d_host = make_quant_weights(8, n_ff, ni, rng);
    auto w_o_host = make_quant_weights(8, ni, ni, rng);
    auto w_r_host = make_quant_weights(8, ni, n_gr, rng);
    auto w_q6_host = make_quant_weights(14, ni, n_ff, rng);
    Buffer d_wg(w_g_host.size()), d_wu(w_u_host.size()), d_wd(w_d_host.size());
    Buffer d_wo(w_o_host.size()), d_wr(w_r_host.size()), d_wq6(w_q6_host.size());
    d_wg.put(w_g_host.data(), w_g_host.size());
    d_wu.put(w_u_host.data(), w_u_host.size());
    d_wd.put(w_d_host.data(), w_d_host.size());
    d_wo.put(w_o_host.data(), w_o_host.size());
    d_wr.put(w_r_host.data(), w_r_host.size());
    d_wq6.put(w_q6_host.data(), w_q6_host.size());

    std::vector<int> row_cases = {12};
    if (p::metal_a10_batch_r32_enabled()) row_cases.push_back(28);  // exercises TM32 + SINGLE_SK + Q6_K in ICB capture!
    int bad = 0;
    for (int rows : row_cases) {
        auto x_host = values(size_t(rows) * size_t(ni), 0.75f);
        Buffer d_x(x_host);
        Buffer d_g(size_t(rows) * size_t(n_ff) * sizeof(float));
        Buffer d_u(size_t(rows) * size_t(n_ff) * sizeof(float));
        Buffer d_y1(size_t(rows) * size_t(ni) * sizeof(float));
        Buffer d_y2(size_t(rows) * size_t(ni) * sizeof(float));
        Buffer d_y3(size_t(rows) * size_t(n_gr) * sizeof(float));
        Buffer d_y4(size_t(rows) * size_t(n_ff) * sizeof(float));

        const void* ws[2] = {d_wg.ptr, d_wu.ptr};
        float* ys[2] = {d_g.as(), d_u.as()};
        const int n_outs[2] = {n_ff, n_ff};

        // Exercises SINGLE_SK=true across SK=2 pair (sh_gu 16_k8_s2), sk=1 (sh_down 16_k8),
        // SK=2 (wo 16_k8_s2), explicit SK=4 tail (260 via 16_k8_s4), and Q6_K (k4_d).
        auto run_seq = [&]() -> bool {
            void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
            if (!xh) return false;
            if (!p::metal_dense_a10_mul_many_f16(8, ws, xh, ys, n_outs, 2, ni, rows, s)) return false;
            void* sh_xh = p::metal_dense_a10_swiglu_to_half(d_g.as(), d_u.as(), n_ff, rows, 7.0f, s);
            if (!sh_xh) return false;
            if (!p::metal_dense_a10_mul_f16(8, d_wd.ptr, sh_xh, d_y1.as(), n_ff, ni, rows, s)) return false;
            void* xh2 = p::metal_dense_a10_to_half(d_y1.as(), ni, rows, s, false);
            if (!xh2) return false;
            if (!p::metal_dense_a10_mul_f16(8, d_wo.ptr, xh2, d_y2.as(), ni, ni, rows, s)) return false;
            void* xh3 = p::metal_dense_a10_to_half(d_y2.as(), ni, rows, s, false);
            if (!xh3) return false;
            if (!md::dense_a10_mul_f16_cfg(8, d_wr.ptr, xh3, d_y3.as(), ni, n_gr, rows, 16, 8, 4, s)) return false;
            return p::metal_dense_a10_mul_f16(14, d_wq6.ptr, xh3, d_y4.as(), ni, n_ff, rows, s);
        };

        // Eager run
        ck(g::memset_async(d_y3.ptr, 0xFF, size_t(rows) * size_t(n_gr) * sizeof(float), s));
        ck(g::memset_async(d_y4.ptr, 0xFF, size_t(rows) * size_t(n_ff) * sizeof(float), s));
        if (!run_seq()) {
            std::printf("FAIL graph_replay(rows=%d): eager sequence failed\n", rows);
            return 1;
        }
        ck(g::stream_synchronize(s));
        if (!md::dense_a10_tile_arrive_all_zero()) {
            std::printf("FAIL graph_replay(rows=%d): non-zero tile_arrive after eager run\n", rows);
            return 1;
        }
        auto eager_y3 = d_y3.read(size_t(rows) * size_t(n_gr));
        auto eager_y4 = d_y4.read(size_t(rows) * size_t(n_ff));
        for (float v : eager_y3) {
            if (!std::isfinite(v)) {
                std::printf("FAIL graph_replay(rows=%d): non-finite eager y3\n", rows);
                return 1;
            }
        }
        for (float v : eager_y4) {
            if (!std::isfinite(v)) {
                std::printf("FAIL graph_replay(rows=%d): non-finite eager y4\n", rows);
                return 1;
            }
        }

        // Capture into Metal Graph
        ck(g::begin_capture(s));
        const bool cap_ok = run_seq();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL graph_replay(rows=%d): capture sequence failed\n", rows);
            return 1;
        }
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));

        for (int rep = 0; rep < 3; ++rep) {
            ck(g::memset_async(d_y3.ptr, 0xFF, size_t(rows) * size_t(n_gr) * sizeof(float), s));
            ck(g::memset_async(d_y4.ptr, 0xFF, size_t(rows) * size_t(n_ff) * sizeof(float), s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            if (!md::dense_a10_tile_arrive_all_zero()) {
                std::printf("FAIL graph_replay(rows=%d) rep=%d: non-zero tile_arrive\n", rows, rep);
                ++bad;
            }
            auto got3 = d_y3.read(size_t(rows) * size_t(n_gr));
            auto got4 = d_y4.read(size_t(rows) * size_t(n_ff));
            if (std::memcmp(got3.data(), eager_y3.data(), eager_y3.size() * sizeof(float)) != 0 ||
                std::memcmp(got4.data(), eager_y4.data(), eager_y4.size() * sizeof(float)) != 0) {
                std::printf("FAIL graph_replay(rows=%d) rep=%d: output not bitwise identical to eager\n", rows, rep);
                ++bad;
            }
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }
    if (bad == 0) {
        std::printf("PASS Apple10 ICB Graph capture & 3x replay with SINGLE_SK=true + TM32 + Q6_K (bitwise identical, counters==0)\n");
    }
    return bad;
}

int test_apple10_planar_q6k_parity(g::Stream s, std::mt19937& rng) {
    Q6kV2OverrideGuard q6v2_pin_off(0);  // ensure v1 Planar Q6_K regression coverage even if Q6K_V2 is set in env
    int bad = 0;
    constexpr int ni = 2048;
    const size_t row_b = q::row_bytes(14, ni);
    // Test both a non-multiple-of-16 medium head (4099) and exact 106,299 compact draft head (170.31 MiB).
    struct Case {
        const char* name;
        int no;
        bool check_fp32_ref;
    };
    const Case cases[] = {
        {"planar_q6k_4099",   4099,   true},
        {"planar_q6k_106299", 106299, false},
    };
    const std::vector<int> row_list = {1, 2, 3, 4, 7, 8, 15, 16, 28, 31};
    auto x_all = values(size_t(32) * size_t(ni), 0.75f);
    Buffer dx(x_all);

    for (const auto& c : cases) {
        std::vector<uint8_t> w_raw(size_t(c.no) * row_b);
        if (c.check_fp32_ref) {
            w_raw = make_quant_weights(14, ni, c.no, rng);
        } else {
            // Quantize 256 unique rows and tile into 106,299 rows (~170.3 MiB, fast setup).
            auto w_tile = make_quant_weights(14, ni, 256, rng);
            for (int r = 0; r < c.no; ++r) {
                std::memcpy(w_raw.data() + size_t(r) * row_b, w_tile.data() + size_t(r & 255) * row_b, row_b);
            }
        }
        Buffer dw_raw(w_raw.size());
        dw_raw.put(w_raw.data(), w_raw.size());
        Buffer dw_planar(w_raw.size());
        if (!p::metal_dense_a10_repack_q6k_planar(dw_raw.ptr, nullptr, dw_planar.ptr, ni, c.no, s)) {
            std::printf("FAIL %s: repack_q6k_planar failed\n", c.name);
            return 1;
        }
        ck(g::stream_synchronize(s));

        Buffer dy_raw(size_t(32) * size_t(c.no) * sizeof(float));
        Buffer dy_pl(size_t(32) * size_t(c.no) * sizeof(float));

        for (int rows : row_list) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", c.name, rows);
                ++bad;
                continue;
            }
            ck(g::memset_async(dy_pl.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
            const bool ok_pl = p::metal_dense_a10_mul_f16_head(14, dw_planar.ptr, xh, dy_pl.as(), ni, c.no, rows, true, s);
            if (!ok_pl) {
                std::printf("FAIL %s(rows=%d): planar head dispatch failed\n", c.name, rows);
                ++bad;
                continue;
            }
            if (rows >= 4) {
                ck(g::memset_async(dy_raw.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                const bool ok_raw = p::metal_dense_a10_mul_f16_head(14, dw_raw.ptr, xh, dy_raw.as(), ni, c.no, rows, false, s);
                if (!ok_raw) {
                    std::printf("FAIL %s(rows=%d): raw head dispatch failed\n", c.name, rows);
                    ++bad;
                    continue;
                }
            }
            ck(g::stream_synchronize(s));
            auto got_pl = dy_pl.read(size_t(rows) * size_t(c.no));

            if (rows >= 4) {
                auto got_raw = dy_raw.read(size_t(rows) * size_t(c.no));
                // Planar Q6_K and hoisted Raw Q6_K execute identical arithmetic -> must match within 1e-5 (typically bit-exact).
                float max_diff = 0.0f;
                for (size_t i = 0; i < got_pl.size(); ++i) {
                    if (!std::isfinite(got_pl[i]) || !std::isfinite(got_raw[i])) {
                        max_diff = std::numeric_limits<float>::infinity();
                        break;
                    }
                    max_diff = std::max(max_diff, std::fabs(got_pl[i] - got_raw[i]));
                }
                if (!(max_diff <= 1e-5f)) {
                    std::printf("FAIL %s(rows=%d): planar vs raw Q6_K max_abs=%g > 1e-5\n", c.name, rows, max_diff);
                    ++bad;
                }
            }
            if (c.check_fp32_ref) {
                auto ref = ref_gemm_f32(14, w_raw.data(), ni, c.no, x_all.data(), rows);
                auto st = check_err(got_pl, ref);
                if (!st.ok) {
                    std::printf("FAIL %s(rows=%d) vs FP32 ref: max_abs=%g rel_err=%.2e\n",
                                c.name, rows, st.max_abs, st.rel_err);
                    ++bad;
                }
            } else if (rows < 4) {
                // On 106,299 tiled head for rows=1..3, check finite & exact match with first 256 unique rows vs FP32 ref.
                auto ref256 = ref_gemm_f32(14, w_raw.data(), ni, 256, x_all.data(), rows);
                for (int r = 0; r < rows; ++r) {
                    for (int o = 0; o < 256; ++o) {
                        const float g = got_pl[size_t(r) * size_t(c.no) + size_t(o)];
                        const float rf = ref256[size_t(r) * 256u + size_t(o)];
                        if (!std::isfinite(g) || std::fabs(g - rf) > 0.25f) {
                            std::printf("FAIL %s(rows=%d) r=%d o=%d: got=%g ref=%g\n", c.name, rows, r, o, g, rf);
                            ++bad;
                            break;
                        }
                    }
                }
            }
        }
        // Also test explicit k2 and k4 + ICB capture & 3x replay on 4099 for rows=7 (ksg_coop) and rows=28 (tm32).
        if (c.check_fp32_ref) {
            for (int rows : {7, 28}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                auto ref = ref_gemm_f32(14, w_raw.data(), ni, c.no, x_all.data(), rows);
                void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
                for (int k_sg : {2, 4}) {
                    ck(g::memset_async(dy_pl.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                    if (!md::dense_a10_mul_f16_planar_q6k_cfg(dw_planar.ptr, xh, dy_pl.as(), ni, c.no, rows, k_sg, s)) {
                        std::printf("FAIL %s explicit k%d(rows=%d): dispatch failed\n", c.name, k_sg, rows);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = dy_pl.read(size_t(rows) * size_t(c.no));
                    auto st = check_err(got, ref);
                    if (!st.ok) {
                        std::printf("FAIL %s explicit k%d(rows=%d): max_abs=%g rel=%.2e\n",
                                    c.name, k_sg, rows, st.max_abs, st.rel_err);
                        ++bad;
                    }
                }

                // Planar Q6_K ICB capture & 3x replay (to_half + mul_f16_planar_q6k)
                auto run_pl = [&]() -> bool {
                    void* xh_cap = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
                    return xh_cap && p::metal_dense_a10_mul_f16_planar_q6k(dw_planar.ptr, xh_cap, dy_pl.as(), ni, c.no, rows, s);
                };
                ck(g::memset_async(dy_pl.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                if (!run_pl()) {
                    std::printf("FAIL %s ICB eager(rows=%d)\n", c.name, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto eager_pl = dy_pl.read(size_t(rows) * size_t(c.no));

                ck(g::begin_capture(s));
                const bool cap_ok = run_pl();
                g::Graph gr{};
                ck(g::end_capture(s, &gr));
                if (!cap_ok) {
                    g::graph_destroy(gr);
                    std::printf("FAIL %s ICB capture(rows=%d)\n", c.name, rows);
                    ++bad;
                    continue;
                }
                g::GraphExec ex{};
                ck(g::graph_instantiate(&ex, gr));
                for (int rep = 0; rep < 3; ++rep) {
                    ck(g::memset_async(dy_pl.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                    ck(g::graph_launch(ex, s));
                    ck(g::stream_synchronize(s));
                    auto got_rep = dy_pl.read(size_t(rows) * size_t(c.no));
                    if (std::memcmp(got_rep.data(), eager_pl.data(), eager_pl.size() * sizeof(float)) != 0) {
                        std::printf("FAIL %s ICB replay(rows=%d, rep=%d): not bitwise identical to eager\n",
                                    c.name, rows, rep);
                        ++bad;
                    }
                }
                g::graph_exec_destroy(ex);
                g::graph_destroy(gr);
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 Planar Q6_K GEMM parity + ICB 3x replay (4099 + 106,299 [170.3 MiB], rows=1..31, k2 & k4)\n");
    }
    return bad;
}

int test_apple10_q6k_v2_extreme_scale(g::Stream s) {
    int bad = 0;
    const uint16_t d_bits = ggml_fp32_to_fp16(600.0f);
    // Test both +127 (76200 > +HALF_MAX) and -128 (-76800 < -HALF_MAX) with q = 32 (q - 32 = 0).
    // Even under fast_math=true, integer char4(32) subtract + FP32-clamped ds must produce exact finite 0.0f.
    struct ExtCase {
        const char* name;
        int ni;
        int no;
        bool test_planar;
    };
    const ExtCase cases[] = {
        {"ext_256x16_odd_sb", 256,  16,   false},  // odd n_sb = 1 -> packed_ushort2 fallback path
        {"ext_2048x4096",     2048, 4096, true},   // even n_sb = 8 -> aligned uint/packed_ushort2 + planar + production gate
    };
    for (const auto& c : cases) {
        const int n_sb = c.ni / 256;
        const size_t row_b = size_t(n_sb) * 210ULL;
        std::vector<uint8_t> raw(size_t(c.no) * row_b, 0);
        for (int r = 0; r < c.no; ++r) {
            const int8_t sc_val = (r & 1) ? int8_t(-128) : int8_t(127);
            for (int sb = 0; sb < n_sb; ++sb) {
                uint8_t* bl = raw.data() + size_t(r) * row_b + size_t(sb) * 210ULL;
                std::memset(bl, 0x00, 128);                       // ql = 0 -> low4 = 0
                std::memset(bl + 128, 0xAA, 64);                  // qh = 0b10101010 -> hi2 = 2 -> q6 = 32
                std::memset(bl + 192, static_cast<uint8_t>(sc_val), 16);
                std::memcpy(bl + 208, &d_bits, 2);
            }
        }
        Buffer dw_raw(raw.size());
        dw_raw.put(raw.data(), raw.size());
        std::unique_ptr<Buffer> dw_pl;
        if (c.test_planar) {
            dw_pl = std::make_unique<Buffer>(raw.size());
            if (!p::metal_dense_a10_repack_q6k_planar(dw_raw.ptr, nullptr, dw_pl->ptr, c.ni, c.no, s)) {
                std::printf("FAIL %s: repack_q6k_planar failed\n", c.name);
                return 1;
            }
            ck(g::stream_synchronize(s));
        }

        auto x_all = values(size_t(32) * size_t(c.ni), 1.0f);
        Buffer dx(x_all);
        Buffer dy(size_t(32) * size_t(c.no) * sizeof(float));

        for (int rows : {1, 4, 16, 17}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx.as(), c.ni, rows, s, false);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", c.name, rows);
                ++bad;
                continue;
            }
            for (int v2 : {1, 2}) {
                p::metal_dense_a10_q6k_v2_set_override(v2);
                // Raw Q6_K v2 (production mul_f16_head for no>=4096 && rows>=12, direct cfg otherwise)
                ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                const bool ok_raw = (c.no >= 4096 && rows >= 12)
                    ? p::metal_dense_a10_mul_f16_head(14, dw_raw.ptr, xh, dy.as(), c.ni, c.no, rows, false, s)
                    : md::dense_a10_mul_f16_q6k_v2_cfg(dw_raw.ptr, xh, dy.as(), c.ni, c.no, rows, v2, false, s);
                ck(g::stream_synchronize(s));
                if (!ok_raw) {
                    std::printf("FAIL %s raw v2=%d(rows=%d): dispatch failed\n", c.name, v2, rows);
                    ++bad;
                } else {
                    auto got = dy.read(size_t(rows) * size_t(c.no));
                    for (size_t i = 0; i < got.size(); ++i) {
                        if (!std::isfinite(got[i]) || got[i] != 0.0f) {
                            std::printf("FAIL %s raw v2=%d(rows=%d) idx=%zu got=%g (expected exact 0.0f)\n",
                                        c.name, v2, rows, i, got[i]);
                            ++bad;
                            break;
                        }
                    }
                }
                // Planar Q6_K v2
                if (c.test_planar) {
                    ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(c.no) * sizeof(float), s));
                    const bool ok_pl = p::metal_dense_a10_mul_f16_head(
                        14, dw_pl->ptr, xh, dy.as(), c.ni, c.no, rows, true, s);
                    ck(g::stream_synchronize(s));
                    if (!ok_pl) {
                        std::printf("FAIL %s planar v2=%d(rows=%d): dispatch failed\n", c.name, v2, rows);
                        ++bad;
                    } else {
                        auto got = dy.read(size_t(rows) * size_t(c.no));
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (!std::isfinite(got[i]) || got[i] != 0.0f) {
                                std::printf("FAIL %s planar v2=%d(rows=%d) idx=%zu got=%g (expected exact 0.0f)\n",
                                            c.name, v2, rows, i, got[i]);
                                ++bad;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    p::metal_dense_a10_q6k_v2_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 Q6_K v2 extreme scale (d=600h, sc=+127/-128, q=32): Raw & Planar nw4_{pipe,lopipe} exact finite 0.0f\n");
    }
    return bad;
}

int test_apple10_q6k_v2_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    struct Shape {
        const char* name;
        int ni;
        int no;
        bool full_ref;
        bool test_planar;
    };
    const Shape shapes[] = {
        {"q6v2_768x4099_odd_sb",  768,  4099,   true,  false},  // odd n_sb=3 -> !base_row_a4 packed_ushort2 fallback
        {"q6v2_2048x4099",        2048, 4099,   true,  true},
        {"q6v2_4096x4099",        4096, 4099,   true,  true},
        {"q6v2_2048x106299",      2048, 106299, false, true},
        {"q6v2_4096x106299",      4096, 106299, false, true},
        {"q6v2_2048x248320",      2048, 248320, false, true},
        {"q6v2_4096x248320",      4096, 248320, false, true},
    };
    const std::vector<int> row_list = {1, 4, 5, 7, 8, 12, 16, 17, 24, 31, 32};

    for (const auto& sh : shapes) {
        const size_t row_b = q::row_bytes(14, sh.ni);
        std::vector<uint8_t> w_raw(size_t(sh.no) * row_b);
        const int ref_no = sh.full_ref ? sh.no : 256;
        if (sh.full_ref) {
            w_raw = make_quant_weights(14, sh.ni, sh.no, rng);
        } else {
            auto w_tile = make_quant_weights(14, sh.ni, ref_no, rng);
            for (int r = 0; r < sh.no; ++r) {
                std::memcpy(w_raw.data() + size_t(r) * row_b, w_tile.data() + size_t(r & 255) * row_b, row_b);
            }
        }

        Buffer dw_raw(w_raw.size());
        dw_raw.put(w_raw.data(), w_raw.size());
        std::unique_ptr<Buffer> dw_pl;
        if (sh.test_planar) {
            dw_pl = std::make_unique<Buffer>(w_raw.size());
            if (!p::metal_dense_a10_repack_q6k_planar(dw_raw.ptr, nullptr, dw_pl->ptr, sh.ni, sh.no, s)) {
                std::printf("FAIL %s: repack_q6k_planar failed\n", sh.name);
                p::metal_dense_a10_q6k_v2_set_override(-1);
                return 1;
            }
            ck(g::stream_synchronize(s));
        }

        auto x_all = values(size_t(32) * size_t(sh.ni), 0.75f);
        Buffer dx(x_all);
        Buffer dy_raw(size_t(32) * size_t(sh.no) * sizeof(float));
        Buffer dy_pl(size_t(32) * size_t(sh.no) * sizeof(float));

        for (int rows : row_list) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            // Compute exact FP32 reference once per (shape, rows)
            auto ref = ref_gemm_f32(14, w_raw.data(), sh.ni, ref_no, x_all.data(), rows);
            void* xh = p::metal_dense_a10_to_half(dx.as(), sh.ni, rows, s, false);
            if (!xh) {
                std::printf("FAIL %s(rows=%d): to_half failed\n", sh.name, rows);
                ++bad;
                continue;
            }

            for (int v2 : {1, 2}) {
                p::metal_dense_a10_q6k_v2_set_override(v2);

                // 1) Raw Q6_K v2 (production mul_f16 / mul_f16_head for rows>=12 on even n_sb, direct cfg for rows<12 or odd n_sb)
                ck(g::memset_async(dy_raw.ptr, 0xFF, size_t(rows) * size_t(sh.no) * sizeof(float), s));
                bool ok_raw = false;
                if (sh.test_planar && rows >= 12) {
                    // Exercise both mul_f16 (Target LM head path) and mul_f16_head (Draft LM head path)
                    ok_raw = (v2 == 1)
                        ? p::metal_dense_a10_mul_f16(14, dw_raw.ptr, xh, dy_raw.as(), sh.ni, sh.no, rows, s)
                        : p::metal_dense_a10_mul_f16_head(14, dw_raw.ptr, xh, dy_raw.as(), sh.ni, sh.no, rows, false, s);
                } else {
                    ok_raw = md::dense_a10_mul_f16_q6k_v2_cfg(dw_raw.ptr, xh, dy_raw.as(), sh.ni, sh.no, rows, v2, false, s);
                }
                if (!ok_raw) {
                    std::printf("FAIL %s raw v2=%d(rows=%d): dispatch failed\n", sh.name, v2, rows);
                    ++bad;
                    continue;
                }

                // 2) Planar Q6_K v2 (production mul_f16_head / mul_f16_planar_q6k for all rows 1..31)
                if (sh.test_planar) {
                    ck(g::memset_async(dy_pl.ptr, 0xFF, size_t(rows) * size_t(sh.no) * sizeof(float), s));
                    const bool ok_pl = (v2 == 1)
                        ? p::metal_dense_a10_mul_f16_planar_q6k(dw_pl->ptr, xh, dy_pl.as(), sh.ni, sh.no, rows, s)
                        : p::metal_dense_a10_mul_f16_head(14, dw_pl->ptr, xh, dy_pl.as(), sh.ni, sh.no, rows, true, s);
                    if (!ok_pl) {
                        std::printf("FAIL %s planar v2=%d(rows=%d): dispatch failed\n", sh.name, v2, rows);
                        ++bad;
                        continue;
                    }
                }
                ck(g::stream_synchronize(s));

                auto got_raw = dy_raw.read(size_t(rows) * size_t(sh.no));
                if (sh.full_ref) {
                    auto st = check_err(got_raw, ref);
                    if (!st.ok) {
                        std::printf("FAIL %s raw v2=%d(rows=%d): max_abs=%g rel_err=%.2e\n",
                                    sh.name, v2, rows, st.max_abs, st.rel_err);
                        ++bad;
                    }
                } else {
                    // Verify ALL sh.no columns against tiled 256-row exact FP32 reference!
                    float max_ref = 0.0f, max_abs = 0.0f;
                    bool finite_ok = true;
                    for (int r = 0; r < rows && finite_ok; ++r) {
                        const float* rr = ref.data() + size_t(r) * size_t(ref_no);
                        const float* gr = got_raw.data() + size_t(r) * size_t(sh.no);
                        for (int o = 0; o < sh.no; ++o) {
                            const float rv = rr[o & 255];
                            const float gv = gr[o];
                            if (!std::isfinite(gv)) { finite_ok = false; break; }
                            max_ref = std::max(max_ref, std::fabs(rv));
                            max_abs = std::max(max_abs, std::fabs(gv - rv));
                        }
                    }
                    const float rel = max_abs / (1e-6f + max_ref);
                    if (!finite_ok || rel > 5e-3f) {
                        std::printf("FAIL %s raw v2=%d(rows=%d): finite=%d max_abs=%g rel_err=%.2e\n",
                                    sh.name, v2, rows, int(finite_ok), max_abs, rel);
                        ++bad;
                    }
                }

                if (sh.test_planar) {
                    auto got_pl = dy_pl.read(size_t(rows) * size_t(sh.no));
                    // Raw Q6_K v2 and Planar Q6_K v2 execute identical arithmetic -> bit-exact (or <= 1e-5f).
                    float max_diff = 0.0f;
                    for (size_t i = 0; i < got_pl.size(); ++i) {
                        if (!std::isfinite(got_pl[i]) || !std::isfinite(got_raw[i])) {
                            max_diff = std::numeric_limits<float>::infinity();
                            break;
                        }
                        max_diff = std::max(max_diff, std::fabs(got_pl[i] - got_raw[i]));
                    }
                    if (!(max_diff <= 1e-5f)) {
                        std::printf("FAIL %s planar vs raw v2=%d(rows=%d): max_diff=%g > 1e-5\n",
                                    sh.name, v2, rows, max_diff);
                        ++bad;
                    }
                }
            }
        }

        // 3x bitwise-identical ICB Graph capture & replay on 2048x4099 for BOTH V2=1 (nw4_pipe) & V2=2 (nw4_lopipe), Raw & Planar
        if (sh.ni == 2048 && sh.no == 4099) {
            std::vector<int> icb_rows = {12};
            if (p::metal_a10_max_decode_rows() >= 32) icb_rows.push_back(28);
            for (int rows : icb_rows) {
                for (int v2 : {1, 2}) {
                    p::metal_dense_a10_q6k_v2_set_override(v2);
                    for (bool is_planar : {false, true}) {
                        Buffer& dy_cur = is_planar ? dy_pl : dy_raw;
                        const void* w_cur = is_planar ? dw_pl->ptr : dw_raw.ptr;
                        auto run_one = [&]() -> bool {
                            void* xh_cap = p::metal_dense_a10_to_half(dx.as(), sh.ni, rows, s, false);
                            return xh_cap && p::metal_dense_a10_mul_f16_head(
                                14, w_cur, xh_cap, dy_cur.as(), sh.ni, sh.no, rows, is_planar, s);
                        };
                        ck(g::memset_async(dy_cur.ptr, 0xFF, size_t(rows) * size_t(sh.no) * sizeof(float), s));
                        if (!run_one()) {
                            std::printf("FAIL q6v2 ICB eager(v2=%d, planar=%d, rows=%d)\n", v2, int(is_planar), rows);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        auto eager = dy_cur.read(size_t(rows) * size_t(sh.no));

                        ck(g::begin_capture(s));
                        const bool cap_ok = run_one();
                        g::Graph gr{};
                        ck(g::end_capture(s, &gr));
                        if (!cap_ok) {
                            g::graph_destroy(gr);
                            std::printf("FAIL q6v2 ICB capture(v2=%d, planar=%d, rows=%d)\n", v2, int(is_planar), rows);
                            ++bad;
                            continue;
                        }
                        g::GraphExec ex{};
                        ck(g::graph_instantiate(&ex, gr));
                        for (int rep = 0; rep < 3; ++rep) {
                            ck(g::memset_async(dy_cur.ptr, 0xFF, size_t(rows) * size_t(sh.no) * sizeof(float), s));
                            ck(g::graph_launch(ex, s));
                            ck(g::stream_synchronize(s));
                            auto got_rep = dy_cur.read(size_t(rows) * size_t(sh.no));
                            if (std::memcmp(got_rep.data(), eager.data(), eager.size() * sizeof(float)) != 0) {
                                std::printf("FAIL q6v2 ICB replay(v2=%d, planar=%d, rows=%d, rep=%d): not bitwise identical\n",
                                            v2, int(is_planar), rows, rep);
                                ++bad;
                            }
                        }
                        g::graph_exec_destroy(ex);
                        g::graph_destroy(gr);
                    }
                }
            }
        }
    }

    p::metal_dense_a10_q6k_v2_set_override(-1);
    bad += test_apple10_q6k_v2_extreme_scale(s);

    // Subnormal FP16 scale parity (catches fast_math FP16 FTZ) + explicit unaligned w_base (+2B) & out_base (+4B)
    {
        Q6kV2OverrideGuard q6v2_restore(-1);
        int sub_bad = 0;
        // 1) Subnormal FP16 scale parity: rows 0..15 pure 2^-20 * {±1..±3}, rows 16..31 pure 1.2e-5 * {±1..±3},
        //    rows 32..63 mixed subnormal d with {±1, ±2, ±3, -128, +127} and non-zero q in [0, 63].
        constexpr int sub_ni = 2048;
        constexpr int sub_no = 64;
        constexpr int sub_nsb = sub_ni / 256;
        const size_t sub_row_b = size_t(sub_nsb) * 210ULL;
        std::vector<uint8_t> sub_raw(size_t(sub_no) * sub_row_b, 0);
        const uint16_t d_sub_a = ggml_fp32_to_fp16(1.2e-5f);
        const uint16_t d_sub_b = ggml_fp32_to_fp16(float(1.0 / 1048576.0));  // exact 2^-20 FP16 subnormal
        static constexpr int8_t kTinySc[6]  = {1, -1, 2, -2, 3, -3};
        static constexpr int8_t kMixedSc[8] = {1, -1, 2, -2, 3, -3, -128, 127};
        for (int r = 0; r < sub_no; ++r) {
            for (int sb = 0; sb < sub_nsb; ++sb) {
                uint8_t* bl = sub_raw.data() + size_t(r) * sub_row_b + size_t(sb) * 210ULL;
                uint8_t* ql = bl;
                uint8_t* qh = bl + 128;
                int8_t* sc = reinterpret_cast<int8_t*>(bl + 192);
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q0 = uint8_t(((r * 7 + sb * 5 + n * 3 + l * 13 + 1) % 63) + 1);
                        const uint8_t q1 = uint8_t(((r * 11 + sb * 3 + n * 5 + l * 17 + 7) % 63) + 1);
                        const uint8_t q2 = uint8_t(((r * 13 + sb * 7 + n * 11 + l * 19 + 13) % 63) + 1);
                        const uint8_t q3 = uint8_t(((r * 17 + sb * 11 + n * 7 + l * 23 + 29) % 63) + 1);
                        ql[64 * n + l]      = uint8_t((q0 & 0x0Fu) | ((q2 & 0x0Fu) << 4u));
                        ql[64 * n + 32 + l] = uint8_t((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4u));
                        qh[32 * n + l]      = uint8_t(((q0 >> 4u) & 3u) |
                                                      (((q1 >> 4u) & 3u) << 2u) |
                                                      (((q2 >> 4u) & 3u) << 4u) |
                                                      (((q3 >> 4u) & 3u) << 6u));
                    }
                }
                for (int i = 0; i < 16; ++i) {
                    if (r < 32) sc[i] = kTinySc[(r + sb + i) % 6];
                    else        sc[i] = kMixedSc[(r + sb + i) % 8];
                }
                const uint16_t d_use = (r < 16) ? d_sub_b : ((r < 32) ? d_sub_a : (((r + sb) & 1) ? d_sub_b : d_sub_a));
                std::memcpy(bl + 208, &d_use, 2);
            }
        }
        Buffer d_sub_raw(sub_raw.size()), d_sub_pl(sub_raw.size());
        d_sub_raw.put(sub_raw.data(), sub_raw.size());
        if (!p::metal_dense_a10_repack_q6k_planar(d_sub_raw.ptr, nullptr, d_sub_pl.ptr, sub_ni, sub_no, s)) {
            std::printf("FAIL q6v2 subnormal: repack_q6k_planar failed\n");
            return 1;
        }
        ck(g::stream_synchronize(s));
        auto x_sub = values(size_t(32) * size_t(sub_ni), 1.0f);
        Buffer dx_sub(x_sub);
        Buffer dy_sub(size_t(32) * size_t(sub_no) * sizeof(float));

        for (int rows : {1, 4, 16, 17, 32}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            auto ref = ref_gemm_f32(14, sub_raw.data(), sub_ni, sub_no, x_sub.data(), rows);
            void* xh = p::metal_dense_a10_to_half(dx_sub.as(), sub_ni, rows, s, false);
            struct Bucket {
                const char* tag;
                int lo;
                int hi;
            };
            static constexpr Bucket kBuckets[3] = {
                {"pure_2e-20",  0,  16},
                {"pure_1.2e-5", 16, 32},
                {"mixed",       32, 64},
            };
            for (int mode : {1, 2}) {
                for (bool is_pl : {false, true}) {
                    ck(g::memset_async(dy_sub.ptr, 0xFF, size_t(rows) * size_t(sub_no) * sizeof(float), s));
                    if (!md::dense_a10_mul_f16_q6k_v2_cfg(is_pl ? d_sub_pl.ptr : d_sub_raw.ptr,
                                                          xh, dy_sub.as(), sub_ni, sub_no, rows, mode, is_pl, s)) {
                        std::printf("FAIL q6v2 subnormal(mode=%d, pl=%d, rows=%d): dispatch failed\n",
                                    mode, int(is_pl), rows);
                        ++sub_bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    auto got = dy_sub.read(size_t(rows) * size_t(sub_no));
                    // Check per scale bucket so pure 2^-20 and 1.2e-5 subnormals are isolated from ±127 scales
                    // without single-column near-zero sign cancellation false failures.
                    for (const auto& bk : kBuckets) {
                        float max_ref_b = 0.0f, max_abs_b = 0.0f;
                        bool ok_b = true;
                        for (int r = 0; r < rows && ok_b; ++r) {
                            for (int o = bk.lo; o < bk.hi; ++o) {
                                const float rv = ref[size_t(r) * size_t(sub_no) + size_t(o)];
                                const float gv = got[size_t(r) * size_t(sub_no) + size_t(o)];
                                if (!std::isfinite(gv)) { ok_b = false; break; }
                                max_ref_b = std::max(max_ref_b, std::fabs(rv));
                                max_abs_b = std::max(max_abs_b, std::fabs(gv - rv));
                            }
                        }
                        const float rel_b = max_abs_b / (1e-12f + max_ref_b);
                        if (!ok_b || !(max_ref_b > 0.0f) || rel_b > 5e-3f) {
                            std::printf("FAIL q6v2 subnormal(mode=%d, pl=%d, rows=%d, bucket=%s): max_ref=%g max_abs=%g rel=%.2e\n",
                                        mode, int(is_pl), rows, bk.tag, max_ref_b, max_abs_b, rel_b);
                            ++sub_bad;
                            break;
                        }
                    }
                }
            }
        }
        if (sub_bad == 0) {
            std::printf("PASS Apple10 Q6_K v2 subnormal FP16 scales (d=1.2e-5 & 2^-20, sc=±1..3/-128/+127, Raw & Planar, nw4_{pipe,lopipe})\n");
        }
        bad += sub_bad;

        // 2) Explicit unaligned w_base (+2B) on even-n_sb Raw Q6_K (forces ALIGN4=false fallback)
        //    and explicit unaligned out_base (+4B) on cur_no % 4 == 0 (forces aligned16=false packed_float4 epilogue).
        int align_bad = 0;
        struct AlignCase {
            int ni;
            int no;
            bool test_planar;
        };
        const AlignCase align_cases[] = {
            {512,  64, false},  // even n_sb=2, cur_no % 4 == 0
            {2048, 77, false},  // even n_sb=8, tail tile + non-mult-4 no
            {2048, 64, true},   // even n_sb=8, cur_no % 4 == 0, Raw & Planar
        };
        for (const auto& ac : align_cases) {
            auto w_host = make_quant_weights(14, ac.ni, ac.no, rng);
            // +2B unaligned device buffer for Raw Q6_K
            Buffer dw_pad(w_host.size() + 16ULL);
            ck(g::memset_async(dw_pad.ptr, 0xA5, w_host.size() + 16ULL, s));
            ck(g::stream_synchronize(s));
            uint8_t* w_unaligned = static_cast<uint8_t*>(dw_pad.ptr) + 2;
            ck(g::memcpy_sync(w_unaligned, w_host.data(), w_host.size(), g::kHostToDevice));

            std::unique_ptr<Buffer> dw_pl;
            if (ac.test_planar) {
                Buffer dw_al(w_host.size());
                dw_al.put(w_host.data(), w_host.size());
                dw_pl = std::make_unique<Buffer>(w_host.size());
                if (!p::metal_dense_a10_repack_q6k_planar(dw_al.ptr, nullptr, dw_pl->ptr, ac.ni, ac.no, s)) {
                    std::printf("FAIL q6v2 align: repack failed\n");
                    return 1;
                }
                ck(g::stream_synchronize(s));
            }

            auto x_al = values(size_t(32) * size_t(ac.ni), 0.75f);
            Buffer dx_al(x_al);
            const size_t pad_el = size_t(32) * size_t(ac.no) + 4ULL;
            Buffer dy_pad(pad_el * sizeof(float));

            for (int rows : {1, 4, 16, 17, 32}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                auto ref = ref_gemm_f32(14, w_host.data(), ac.ni, ac.no, x_al.data(), rows);
                void* xh = p::metal_dense_a10_to_half(dx_al.as(), ac.ni, rows, s, false);
                const size_t n_el = size_t(rows) * size_t(ac.no);
                for (int mode : {1, 2}) {
                    // Unaligned w_base (+2B) + unaligned out_base (+4B) for Raw Q6_K
                    ck(g::memset_async(dy_pad.ptr, 0xFF, (n_el + 2ULL) * sizeof(float), s));
                    if (!md::dense_a10_mul_f16_q6k_v2_cfg(w_unaligned, xh, dy_pad.as() + 1,
                                                          ac.ni, ac.no, rows, mode, false, s)) {
                        std::printf("FAIL q6v2 unaligned raw(ni=%d, no=%d, mode=%d, rows=%d): dispatch failed\n",
                                    ac.ni, ac.no, mode, rows);
                        ++align_bad;
                    } else {
                        ck(g::stream_synchronize(s));
                        auto raw_u32 = dy_pad.read<uint32_t>(n_el + 2ULL);
                        auto got_f = dy_pad.read<float>(n_el + 2ULL);
                        std::vector<float> got(got_f.begin() + 1, got_f.begin() + std::ptrdiff_t(n_el + 1));
                        auto st = check_err(got, ref);
                        if (raw_u32[0] != 0xFFFFFFFFu || raw_u32[n_el + 1] != 0xFFFFFFFFu || !st.ok) {
                            std::printf("FAIL q6v2 unaligned raw(ni=%d, no=%d, mode=%d, rows=%d): sent=(%08x,%08x) rel=%.2e\n",
                                        ac.ni, ac.no, mode, rows, raw_u32[0], raw_u32[n_el + 1], st.rel_err);
                            ++align_bad;
                        }
                    }
                    // Unaligned out_base (+4B) for Planar Q6_K on cur_no % 4 == 0
                    if (ac.test_planar) {
                        ck(g::memset_async(dy_pad.ptr, 0xFF, (n_el + 2ULL) * sizeof(float), s));
                        if (!md::dense_a10_mul_f16_q6k_v2_cfg(dw_pl->ptr, xh, dy_pad.as() + 1,
                                                              ac.ni, ac.no, rows, mode, true, s)) {
                            std::printf("FAIL q6v2 unaligned planar out(ni=%d, no=%d, mode=%d, rows=%d): dispatch failed\n",
                                        ac.ni, ac.no, mode, rows);
                            ++align_bad;
                        } else {
                            ck(g::stream_synchronize(s));
                            auto raw_u32 = dy_pad.read<uint32_t>(n_el + 2ULL);
                            auto got_f = dy_pad.read<float>(n_el + 2ULL);
                            std::vector<float> got(got_f.begin() + 1, got_f.begin() + std::ptrdiff_t(n_el + 1));
                            auto st = check_err(got, ref);
                            if (raw_u32[0] != 0xFFFFFFFFu || raw_u32[n_el + 1] != 0xFFFFFFFFu || !st.ok) {
                                std::printf("FAIL q6v2 unaligned planar out(ni=%d, no=%d, mode=%d, rows=%d): sent=(%08x,%08x) rel=%.2e\n",
                                            ac.ni, ac.no, mode, rows, raw_u32[0], raw_u32[n_el + 1], st.rel_err);
                                ++align_bad;
                            }
                        }
                    }
                }
            }
        }
        if (align_bad == 0) {
            std::printf("PASS Apple10 Q6_K v2 explicit alignment fallbacks (w_base+2B & out_base+4B, ni=512/2048, rows=1..32)\n");
        }
        bad += align_bad;
    }

    if (bad == 0) {
        std::printf("PASS Apple10 Q6_K v2 (nw4_pipe & nw4_lopipe, Raw & Planar, ni=768/2048/4096, no=4099/106299/248320, rows=1..32, ICB 3x replay)\n");
    }
    return bad;
}

void run_apple10_q6k_lmhead_bench(g::Stream s, std::mt19937& rng) {
    struct LmShape {
        const char* name;
        int ni;
        int no;
        bool planar;
    };
    // 248,320 x 2048 (417.2 MiB, 1 copy) & 106,299 x 2048 (170.3 MiB, 2 alternating copies = 340.6 MiB)
    // exceed M5 Ultra dual-die SLC -> guaranteed SLC-cold!
    const LmShape shapes[] = {
        {"lmhead_raw_q6k",    2048, 248320, false},
        {"lmhead_planar_q6k", 2048, 106299, true},
    };
    const int row_cases[] = {4, 7, 8, 12, 16, 28};

    std::printf("\n=== Apple10 SLC-Cold Q6_K LM Head Benchmark (v1_16_k2_d vs mma256 vs Q6K_V2 nw4_pipe/nw4_lopipe) ===\n");
    for (const auto& sh : shapes) {
        const size_t row_b = q::row_bytes(14, sh.ni);
        const size_t w_bytes = size_t(sh.no) * row_b;
        const int copies = (w_bytes < (256ULL << 20)) ? 2 : 1;
        auto w_tile = make_quant_weights(14, sh.ni, 256, rng);
        std::vector<uint8_t> w_raw(w_bytes);
        for (int r = 0; r < sh.no; ++r) {
            std::memcpy(w_raw.data() + size_t(r) * row_b, w_tile.data() + size_t(r & 255) * row_b, row_b);
        }
        std::vector<std::unique_ptr<Buffer>> dw_raw(static_cast<size_t>(copies));
        std::vector<std::unique_ptr<Buffer>> dw_pl(static_cast<size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            dw_raw[size_t(c)] = std::make_unique<Buffer>(w_bytes);
            dw_raw[size_t(c)]->put(w_raw.data(), w_bytes);
            if (sh.planar) {
                dw_pl[size_t(c)] = std::make_unique<Buffer>(w_bytes);
                if (!p::metal_dense_a10_repack_q6k_planar(dw_raw[size_t(c)]->ptr, nullptr, dw_pl[size_t(c)]->ptr,
                                                          sh.ni, sh.no, s)) {
                    std::printf("SKIP %s: repack_q6k_planar failed\n", sh.name);
                    dw_pl.clear();
                    break;
                }
            }
        }
        if (sh.planar && dw_pl.empty()) continue;
        ck(g::stream_synchronize(s));

        auto x_host = values(size_t(32) * size_t(sh.ni), 0.75f);
        Buffer dx(x_host);
        Buffer dx_q8(k::native_q8_1_bytes(sh.ni, 32));
        Buffer dy(size_t(32) * size_t(sh.no) * sizeof(float));

        const int max_chunk = std::max(1, k::native_mmvq_max_rows(14, sh.ni, sh.no));
        std::printf("\nShape %-18s (Q6_K %s %d->%d, %.2f MiB, copies=%d, mmvq_max_rows=%d)\n",
                    sh.name, sh.planar ? "Planar" : "Raw", sh.ni, sh.no,
                    double(w_bytes) / (1024.0 * 1024.0), copies, max_chunk);
        std::printf("%4s | %-20s | %8s | %7s\n", "rows", "variant", "ms", "GB/s");

        for (int rows : row_cases) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx.as(), sh.ni, rows, s, false);
            k::native_quantize_q8_1(dx.as(), dx_q8.ptr, sh.ni, rows, s);
            ck(g::stream_synchronize(s));
            const double bytes = double(w_bytes) + 2.0 * double(sh.ni) * rows + 4.0 * double(sh.no) * rows;

            auto time_variant = [&](const char* label, auto&& fn) {
                if (!fn(0)) return;
                ck(g::stream_synchronize(s));
                double best_ms = 1e30;
                constexpr int kReps = 20;
                for (int rd = 0; rd < 3; ++rd) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < kReps; ++i) (void) fn(i + 1);
                    ck(g::stream_synchronize(s));
                    const double ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0).count() / kReps;
                    best_ms = std::min(best_ms, ms);
                }
                std::printf("%4d | %-20s | %8.3f | %7.1f\n", rows, label, best_ms, bytes / (best_ms * 1e6));
            };

            auto w_at = [&](int iter) -> const void* {
                const size_t c = size_t(iter % copies);
                return sh.planar ? dw_pl[c]->ptr : dw_raw[c]->ptr;
            };
            time_variant("v1_16_k2_d", [&](int iter) {
                const void* w_use = w_at(iter);
                return sh.planar
                    ? md::dense_a10_mul_f16_planar_q6k_cfg(w_use, xh, dy.as(), sh.ni, sh.no, rows, 2, s)
                    : md::dense_a10_mul_f16_cfg(14, w_use, xh, dy.as(), sh.ni, sh.no, rows, 16, 2, 1, s);
            });
            time_variant(sh.planar ? "mma256 (raw)" : "mma256", [&](int iter) {
                const void* w_raw_use = dw_raw[size_t(iter % copies)]->ptr;
                const size_t x_row_b = k::native_q8_1_bytes(sh.ni, 1);
                for (int at = 0; at < rows; at += max_chunk) {
                    const int ch = std::min(max_chunk, rows - at);
                    k::native_mmvq(14, w_raw_use, static_cast<const uint8_t*>(dx_q8.ptr) + size_t(at) * x_row_b,
                                   dy.as() + size_t(at) * size_t(sh.no), sh.ni, sh.no, ch, s);
                }
                return true;
            });
            time_variant("q6k_v2=1 (nw4_pipe)", [&](int iter) {
                return md::dense_a10_mul_f16_q6k_v2_cfg(w_at(iter), xh, dy.as(), sh.ni, sh.no, rows, 1, sh.planar, s);
            });
            time_variant("q6k_v2=2 (nw4_lopipe)", [&](int iter) {
                return md::dense_a10_mul_f16_q6k_v2_cfg(w_at(iter), xh, dy.as(), sh.ni, sh.no, rows, 2, sh.planar, s);
            });
        }
    }
}

void run_apple10_bench(g::Stream s, std::mt19937& rng) {
    struct BenchShape {
        const char* name;
        int ni;
        std::vector<int> n_outs;
    };
    const BenchShape shapes[] = {
        {"wo",      4096, {2048}},
        {"sh_gu",   2048, {512, 512}},
        {"sh_down",  512, {2048}},
        {"gr_down", 8192, {256}},
        {"qkvz_ba", 2048, {12544}},
    };
    struct Cfg {
        const char* label;
        int tn, k_sg, sk;
    };
    const Cfg cfgs[] = {
        {"32/k4/s1", 32, 4, 1},
        {"16/k4/s1", 16, 4, 1},
        {"16/k8/s1", 16, 8, 1},
        {"16/k2/s2", 16, 2, 2},
        {"16/k4/s2", 16, 4, 2},
        {"16/k2/s4", 16, 2, 4},
        {"16/k4/s4", 16, 4, 4},
        {"16/k8/s2", 16, 8, 2},
        {"16/k8/s4", 16, 8, 4},
    };
    std::printf("\n=== Apple10 dense_a10 Q8_0 Single-Dispatch Split-K Config Sweep ===\n");
    for (const auto& sh : shapes) {
        const int cnt = int(sh.n_outs.size());
        int total_no = 0;
        size_t per_copy = 0;
        std::vector<size_t> w_off(static_cast<size_t>(cnt));
        std::vector<std::vector<uint8_t>> w_raws(static_cast<size_t>(cnt));
        for (int j = 0; j < cnt; ++j) {
            total_no += sh.n_outs[size_t(j)];
            w_raws[size_t(j)] = make_quant_weights(8, sh.ni, sh.n_outs[size_t(j)], rng);
            w_off[size_t(j)] = (per_copy + 255ULL) & ~255ULL;
            per_copy = w_off[size_t(j)] + w_raws[size_t(j)].size();
        }
        const size_t stride = (per_copy + 255ULL) & ~255ULL;
        const int copies = std::clamp<int>(int((128ULL << 20) / std::max<size_t>(stride, 1)), 2, 64);
        std::vector<uint8_t> one_copy(stride, 0);
        for (int j = 0; j < cnt; ++j) {
            std::memcpy(one_copy.data() + w_off[size_t(j)], w_raws[size_t(j)].data(), w_raws[size_t(j)].size());
        }
        Buffer dw(stride * size_t(copies));
        for (int c = 0; c < copies; ++c) {
            ck(g::memcpy_sync(static_cast<uint8_t*>(dw.ptr) + stride * size_t(c),
                              one_copy.data(), stride, g::kHostToDevice));
        }
        auto x_host = values(size_t(16) * size_t(sh.ni), 0.75f);
        Buffer dx(x_host);
        std::vector<std::unique_ptr<Buffer>> dy(static_cast<size_t>(cnt));
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            dy[size_t(j)] = std::make_unique<Buffer>(size_t(16) * size_t(sh.n_outs[size_t(j)]) * sizeof(float));
            ys[j] = dy[size_t(j)]->as();
        }

        const size_t w_bytes = k::native_mmvq_weight_bytes(8, sh.ni, total_no);
        std::printf("\nShape %-8s (Q8_0 %d->%d, mats=%d, %.2f MB, copies=%d)\n",
                    sh.name, sh.ni, total_no, cnt, double(w_bytes) / (1024.0 * 1024.0), copies);
        std::printf("%4s | %-10s | %8s | %7s\n", "rows", "cfg", "us", "GB/s");
        for (int rows : {4, 8, 15}) {
            void* xh = p::metal_dense_a10_to_half(dx.as(), sh.ni, rows, s, false);
            ck(g::stream_synchronize(s));
            const double bytes = double(w_bytes) + 2.0 * double(sh.ni) * rows + 4.0 * double(total_no) * rows;
            for (const auto& cfg : cfgs) {
                if ((sh.ni % (32 * cfg.k_sg * cfg.sk)) != 0) continue;
                auto run_i = [&](int i) {
                    const uint8_t* base = static_cast<const uint8_t*>(dw.ptr) + stride * size_t(i % copies);
                    const void* ws[8]{};
                    for (int j = 0; j < cnt; ++j) ws[j] = base + w_off[size_t(j)];
                    return md::dense_a10_mul_many_f16_cfg(8, ws, xh, ys, sh.n_outs.data(), cnt, sh.ni, rows,
                                                          cfg.tn, cfg.k_sg, cfg.sk, s);
                };
                if (!run_i(0)) continue;
                ck(g::stream_synchronize(s));
                double best_us = 1e30;
                const int reps = 100;
                for (int rd = 0; rd < 3; ++rd) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 1; i <= reps; ++i) (void) run_i(i);
                    ck(g::stream_synchronize(s));
                    const double us = std::chrono::duration<double, std::micro>(
                                          std::chrono::steady_clock::now() - t0).count() / reps;
                    best_us = std::min(best_us, us);
                }
                std::printf("%4d | %-10s | %8.1f | %7.1f\n", rows, cfg.label, best_us, bytes / best_us / 1e3);
            }
        }
    }
    run_apple10_q6k_lmhead_bench(s, rng);
}

// ---- Phase 1 Track B Parity (Pillar 1: TN32_HOIST + FAST_MATH + subnormal FP16;
//      Pillar 2: NO_SK2, fused sh_gu_swiglu_h + ICB 3x replay, PAD_ARRIVE=1 1000-iter stress) ----

int test_apple10_p1b_pillar1_parity(g::Stream s, std::mt19937& rng) {
    struct P1Guard {
        ~P1Guard() {
            p::metal_dense_a10_tn32_hoist_set_override(-1);
            p::metal_dense_a10_fast_math_set_override(-1);
            p::metal_dense_a10_tm32_set_override(-1);
        }
    } guard;

    const int row_cases[] = {4, 7, 8, 12, 15, 16, 17, 24, 28, 31, 32};
    struct Shape {
        const char* name;
        int ni;
        std::vector<int> n_outs;
    };
    const Shape shapes[] = {
        {"qkvz_single",   2048, {12288}},
        {"qkvz_ba_pair",  2048, {12288, 64}},
        {"tail_12291",    2048, {12291}},
        {"tail_12304",    2048, {12304}},
    };

    int bad = 0;
    for (const auto& sh : shapes) {
        const int cnt = int(sh.n_outs.size());
        std::vector<std::vector<uint8_t>> w_host(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> w_dev(static_cast<size_t>(cnt));
        std::vector<std::unique_ptr<Buffer>> y_dev(static_cast<size_t>(cnt));
        const void* ws[8]{};
        float* ys[8]{};
        for (int j = 0; j < cnt; ++j) {
            w_host[size_t(j)] = make_quant_weights(8, sh.ni, sh.n_outs[size_t(j)], rng);
            w_dev[size_t(j)] = std::make_unique<Buffer>(w_host[size_t(j)].size());
            w_dev[size_t(j)]->put(w_host[size_t(j)].data(), w_host[size_t(j)].size());
            y_dev[size_t(j)] = std::make_unique<Buffer>(size_t(32) * size_t(sh.n_outs[size_t(j)]) * sizeof(float));
            ws[j] = w_dev[size_t(j)]->ptr;
            ys[j] = y_dev[size_t(j)]->as();
        }
        auto x_all = values(size_t(32) * size_t(sh.ni), 0.75f);
        Buffer dx(x_all);

        for (int rows : row_cases) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            std::vector<std::vector<float>> refs(static_cast<size_t>(cnt));
            for (int j = 0; j < cnt; ++j) {
                refs[size_t(j)] = ref_gemm_f32(8, w_host[size_t(j)].data(), sh.ni, sh.n_outs[size_t(j)],
                                               x_all.data(), rows);
            }
            void* xh = p::metal_dense_a10_to_half(dx.as(), sh.ni, rows, s, false);
            for (int tm32 : {0, 1}) {
                if (tm32 == 1 && rows <= 16) continue;
                p::metal_dense_a10_tm32_set_override(tm32);
                for (int fm : {0, 1}) {
                    p::metal_dense_a10_tn32_hoist_set_override(1);
                    p::metal_dense_a10_fast_math_set_override(fm);
                    for (int j = 0; j < cnt; ++j) {
                        ck(g::memset_async(y_dev[size_t(j)]->ptr, 0xFF,
                                           size_t(rows) * size_t(sh.n_outs[size_t(j)]) * sizeof(float), s));
                    }
                    const bool ok = p::metal_dense_a10_mul_many_f16(8, ws, xh, ys, sh.n_outs.data(), cnt, sh.ni, rows, s);
                    if (!ok) {
                        std::printf("FAIL P1B Pillar1 %s(rows=%d, tm32=%d, fm=%d): dispatch failed\n",
                                    sh.name, rows, tm32, fm);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(s));
                    for (int j = 0; j < cnt; ++j) {
                        auto got = y_dev[size_t(j)]->read(size_t(rows) * size_t(sh.n_outs[size_t(j)]));
                        auto st = check_err(got, refs[size_t(j)]);
                        if (!st.ok) {
                            std::printf("FAIL P1B Pillar1 %s[%d](rows=%d, tm32=%d, fm=%d): max_abs=%g rel=%.2e\n",
                                        sh.name, j, rows, tm32, fm, st.max_abs, st.rel_err);
                            ++bad;
                        }
                    }
                }
            }
        }
    }

    // Subnormal FP16 Q8_0 scale d = 2^-20 (0x0010) under FAST_MATH=1 + TN32_HOIST=1
    {
        constexpr int ni = 2048;
        constexpr int no = 12288;
        constexpr int rows = 8;
        const size_t n_blks = size_t(ni / 32);
        const size_t row_b = n_blks * 34ULL;
        std::vector<uint8_t> w_sub(size_t(no) * row_b, 0);
        const uint16_t d_sub_bits = 0x0010u;  // 16 * 2^-24 = 2^-20 (FP16 subnormal)
        for (int o = 0; o < no; ++o) {
            for (size_t b = 0; b < n_blks; ++b) {
                uint8_t* blk = w_sub.data() + size_t(o) * row_b + b * 34ULL;
                std::memcpy(blk, &d_sub_bits, 2);
                for (int q = 0; q < 32; ++q) {
                    const int8_t qv = int8_t((((o * 7 + int(b) * 13 + q * 5) & 127) - 64));
                    blk[2 + size_t(q)] = static_cast<uint8_t>(qv);
                }
            }
        }
        auto x_sub = values(size_t(rows) * size_t(ni), 64.0f);
        auto ref_sub = ref_gemm_f32(8, w_sub.data(), ni, no, x_sub.data(), rows);
        Buffer dw(w_sub.size()), dx(x_sub), dy(size_t(rows) * size_t(no) * sizeof(float));
        dw.put(w_sub.data(), w_sub.size());
        p::metal_dense_a10_tn32_hoist_set_override(1);
        p::metal_dense_a10_fast_math_set_override(1);
        p::metal_dense_a10_tm32_set_override(0);
        ck(g::memset_async(dy.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
        void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
        if (!xh || !p::metal_dense_a10_mul_f16(8, dw.ptr, xh, dy.as(), ni, no, rows, s)) {
            std::printf("FAIL P1B Pillar1 subnormal d=2^-20: dispatch failed\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(rows) * size_t(no));
            auto st = check_err(got, ref_sub, 1e-2f);
            if (!st.ok) {
                std::printf("FAIL P1B Pillar1 subnormal d=2^-20: max_abs=%g rel=%.2e\n", st.max_abs, st.rel_err);
                ++bad;
            }
        }
    }

    if (bad == 0) {
        std::printf("PASS Apple10 P1B Pillar 1 parity (TN32_HOIST + FAST_MATH, single/multi/tails, ksg_coop & tm32, subnormal d=2^-20)\n");
    }
    return bad;
}

int test_apple10_p1b_pillar2_parity(g::Stream s, std::mt19937& rng) {
    struct P2Guard {
        ~P2Guard() {
            p::metal_dense_a10_no_sk2_set_override(-1);
            p::metal_dense_a10_pad_arrive_set_override(-1);
            p::metal_dense_a10_fast_math_set_override(-1);
            p::metal_dense_a10_tm32_set_override(-1);
        }
    } guard;

    int bad = 0;

    // 1) NO_SK2 in {1 (always 16_k8_d), 2 (row-adaptive rows>=17 -> 16_k8_d, rows<=16 -> 16_k8_s2)}
    //    parity on B.wo (4096->2048) and sh_gu (2048->512+512)
    {
        auto w_wo = make_quant_weights(8, 4096, 2048, rng);
        auto w_g  = make_quant_weights(8, 2048, 512, rng);
        auto w_u  = make_quant_weights(8, 2048, 512, rng);
        Buffer d_wo(w_wo.size()), d_g(w_g.size()), d_u(w_u.size());
        d_wo.put(w_wo.data(), w_wo.size());
        d_g.put(w_g.data(), w_g.size());
        d_u.put(w_u.data(), w_u.size());
        auto x4 = values(32ULL * 4096ULL, 0.75f);
        auto x2 = values(32ULL * 2048ULL, 0.75f);
        Buffer dx4(x4), dx2(x2);
        Buffer dy_wo(32ULL * 2048ULL * sizeof(float));
        Buffer dy_g(32ULL * 512ULL * sizeof(float)), dy_u(32ULL * 512ULL * sizeof(float));

        for (int rows : {8, 16, 17, 28, 32}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            auto ref_wo = ref_gemm_f32(8, w_wo.data(), 4096, 2048, x4.data(), rows);
            auto ref_g  = ref_gemm_f32(8, w_g.data(),  2048, 512,  x2.data(), rows);
            auto ref_u  = ref_gemm_f32(8, w_u.data(),  2048, 512,  x2.data(), rows);
            for (int no_sk2 : {1, 2}) {
                p::metal_dense_a10_no_sk2_set_override(no_sk2);
                const char* want_lbl = (no_sk2 == 1 || rows >= 17) ? "16_k8" : "16_k8_s2";
                if (std::string_view(md::dense_a10_pick_label(8, 4096, 2048, rows)) != want_lbl ||
                    std::string_view(md::dense_a10_pick_label(8, 2048, 1024, rows)) != want_lbl) {
                    std::printf("FAIL P1B NO_SK2=%d rows=%d: label mismatch (expected %s)\n",
                                no_sk2, rows, want_lbl);
                    ++bad;
                }
                void* xh4 = p::metal_dense_a10_to_half(dx4.as(), 4096, rows, s, false);
                ck(g::memset_async(dy_wo.ptr, 0xFF, size_t(rows) * 2048ULL * sizeof(float), s));
                if (!xh4 || !p::metal_dense_a10_mul_f16(8, d_wo.ptr, xh4, dy_wo.as(), 4096, 2048, rows, s)) {
                    std::printf("FAIL P1B NO_SK2=%d wo(rows=%d): dispatch failed\n", no_sk2, rows);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto st = check_err(dy_wo.read(size_t(rows) * 2048ULL), ref_wo);
                    if (!st.ok) {
                        std::printf("FAIL P1B NO_SK2=%d wo(rows=%d): rel=%.2e\n", no_sk2, rows, st.rel_err);
                        ++bad;
                    }
                }

                void* xh2 = p::metal_dense_a10_to_half(dx2.as(), 2048, rows, s, false);
                const void* ws2[2] = {d_g.ptr, d_u.ptr};
                float* ys2[2] = {dy_g.as(), dy_u.as()};
                const int no2[2] = {512, 512};
                ck(g::memset_async(dy_g.ptr, 0xFF, size_t(rows) * 512ULL * sizeof(float), s));
                ck(g::memset_async(dy_u.ptr, 0xFF, size_t(rows) * 512ULL * sizeof(float), s));
                if (!xh2 || !p::metal_dense_a10_mul_many_f16(8, ws2, xh2, ys2, no2, 2, 2048, rows, s)) {
                    std::printf("FAIL P1B NO_SK2=%d sh_gu(rows=%d): dispatch failed\n", no_sk2, rows);
                    ++bad;
                } else {
                    ck(g::stream_synchronize(s));
                    auto stg = check_err(dy_g.read(size_t(rows) * 512ULL), ref_g);
                    auto stu = check_err(dy_u.read(size_t(rows) * 512ULL), ref_u);
                    if (!stg.ok || !stu.ok) {
                        std::printf("FAIL P1B NO_SK2=%d sh_gu(rows=%d): rel=(%.2e, %.2e)\n",
                                    no_sk2, rows, stg.rel_err, stu.rel_err);
                        ++bad;
                    }
                }
            }
        }
        p::metal_dense_a10_no_sk2_set_override(-1);
    }

    // 2) PAD_ARRIVE=1 (128B cacheline-padded tile_arrive) 1000-iter Split-K coherence stress + ICB 3x replay!
    {
        p::metal_dense_a10_pad_arrive_set_override(1);
        p::warm_dense_a10_pipelines();
        if (md::dense_a10_arrive_stride() != 32u) {
            std::printf("FAIL P1B PAD_ARRIVE=1: arrive_stride=%u (expected 32)\n", md::dense_a10_arrive_stride());
            ++bad;
        }
        bad += test_apple10_splitk_stress(s, rng);
        bad += test_apple10_graph_replay(s, rng);
        if (!md::dense_a10_tile_arrive_all_zero()) {
            std::printf("FAIL P1B PAD_ARRIVE=1: non-zero padded tile_arrive counter after stress/ICB\n");
            ++bad;
        }
        p::metal_dense_a10_pad_arrive_set_override(-1);
    }

    if (bad == 0) {
        std::printf("PASS Apple10 P1B Pillar 2 parity (NO_SK2=1/2 row-adaptive rows=8..32, PAD_ARRIVE=1 1000-iter stress + ICB 3x)\n");
    }
    return bad;
}

void run_apple10_p1b_bench(g::Stream s, std::mt19937& rng) {
    struct BenchGuard {
        ~BenchGuard() {
            p::metal_dense_a10_tn32_hoist_set_override(-1);
            p::metal_dense_a10_fast_math_set_override(-1);
            p::metal_dense_a10_pad_arrive_set_override(-1);
            p::metal_dense_a10_no_sk2_set_override(-1);
        }
    } guard;

    const int row_cases[] = {4, 8, 12, 16, 17, 28, 32};
    constexpr int kCopies = 16;

    auto bench_us = [&](auto&& fn) -> double {
        for (int w = 0; w < kCopies; ++w) (void) fn(w);
        ck(g::stream_synchronize(s));
        double best = 1e30;
        constexpr int reps = 64;
        for (int rd = 0; rd < 3; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) (void) fn(i);
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / reps;
            best = std::min(best, us);
        }
        return best;
    };

    // 1) 32_k4_d (2048 -> 12288): baseline vs TN32_HOIST vs +FAST_MATH (>= 70 MiB rotation)
    {
        constexpr int ni = 2048, no = 12288;
        auto w_one = make_quant_weights(8, ni, no, rng);
        const size_t w_b = w_one.size();
        const int copies = std::max(kCopies, int((96ULL << 20) / std::max<size_t>(w_b, 1)));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            dw[size_t(c)] = std::make_unique<Buffer>(w_b);
            dw[size_t(c)]->put(w_one.data(), w_b);
        }
        auto xh_src = values(32ULL * size_t(ni), 0.75f);
        Buffer dx(xh_src), dy(32ULL * size_t(no) * sizeof(float));
        std::printf("\n=== P1B Cold-DRAM Bench 1: 32_k4_d (Q8_0 %d->%d, %.2f MiB x %d = %.1f MiB) ===\n",
                    ni, no, double(w_b) / (1024.0 * 1024.0), copies, double(w_b * size_t(copies)) / (1024.0 * 1024.0));
        std::printf("%4s | %10s | %10s | %12s | %7s\n", "rows", "base_us", "hoist_us", "hoist+fm_us", "best_GB/s");
        for (int rows : row_cases) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
            ck(g::stream_synchronize(s));
            auto run_i = [&](int i) {
                return p::metal_dense_a10_mul_f16(8, dw[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, s);
            };
            p::metal_dense_a10_tn32_hoist_set_override(0);
            p::metal_dense_a10_fast_math_set_override(0);
            const double base = bench_us(run_i);
            p::metal_dense_a10_tn32_hoist_set_override(1);
            const double hoist = bench_us(run_i);
            p::metal_dense_a10_fast_math_set_override(1);
            const double hfm = bench_us(run_i);
            const double best = std::min({base, hoist, hfm});
            const double bytes = double(w_b) + 2.0 * double(ni) * rows + 4.0 * double(no) * rows;
            std::printf("%4d | %10.1f | %10.1f | %12.1f | %9.1f\n", rows, base, hoist, hfm, bytes / best / 1e3);
        }
        p::metal_dense_a10_tn32_hoist_set_override(-1);
        p::metal_dense_a10_fast_math_set_override(-1);
    }

    // 2) B.wo (4096 -> 2048): 16_k8_s2 (4B) vs 16_k8_s2 (128B pad) vs 16_k8_d (NO_SK2=1) vs row-adaptive (NO_SK2=2)
    {
        constexpr int ni = 4096, no = 2048;
        auto w_one = make_quant_weights(8, ni, no, rng);
        const size_t w_b = w_one.size();
        const int copies = std::max(kCopies, int((96ULL << 20) / std::max<size_t>(w_b, 1)));
        std::vector<std::unique_ptr<Buffer>> dw(static_cast<size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            dw[size_t(c)] = std::make_unique<Buffer>(w_b);
            dw[size_t(c)]->put(w_one.data(), w_b);
        }
        auto xh_src = values(32ULL * size_t(ni), 0.75f);
        Buffer dx(xh_src), dy(32ULL * size_t(no) * sizeof(float));
        std::printf("\n=== P1B Cold-DRAM Bench 2: B.wo (Q8_0 %d->%d, %.2f MiB x %d = %.1f MiB) ===\n",
                    ni, no, double(w_b) / (1024.0 * 1024.0), copies, double(w_b * size_t(copies)) / (1024.0 * 1024.0));
        std::printf("%4s | %9s | %10s | %9s | %10s | %9s\n",
                    "rows", "sk2_4B", "sk2_128B", "no_sk2=1", "no_sk2=m17", "best_GB/s");
        for (int rows : row_cases) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
            ck(g::stream_synchronize(s));
            auto run_i = [&](int i) {
                return p::metal_dense_a10_mul_f16(8, dw[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, s);
            };
            p::metal_dense_a10_fast_math_set_override(0);
            p::metal_dense_a10_no_sk2_set_override(0);
            p::metal_dense_a10_pad_arrive_set_override(0);
            const double sk4 = bench_us(run_i);
            p::metal_dense_a10_pad_arrive_set_override(1);
            const double sk128 = bench_us(run_i);
            p::metal_dense_a10_no_sk2_set_override(1);
            const double k8d = bench_us(run_i);
            p::metal_dense_a10_no_sk2_set_override(2);
            const double m17 = bench_us(run_i);
            const double best = std::min({sk4, sk128, k8d, m17});
            const double bytes = double(w_b) + 2.0 * double(ni) * rows + 4.0 * double(no) * rows;
            std::printf("%4d | %9.1f | %10.1f | %9.1f | %10.1f | %9.1f\n",
                        rows, sk4, sk128, k8d, m17, bytes / best / 1e3);
        }
        p::metal_dense_a10_no_sk2_set_override(-1);
        p::metal_dense_a10_pad_arrive_set_override(-1);
    }
}

double l25_dense_dot_f64(const uint8_t* w_gguf_row, const uint16_t* x_h_row, int ni) {
    const int nb = ni / 32;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w_gguf_row + size_t(b) * 34ULL;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, wb, 2);
        const double d = double(ggml_fp16_to_fp32(d_bits));
        double blk_sum = 0.0;
        for (int i = 0; i < 32; ++i) {
            blk_sum += double(static_cast<int8_t>(wb[2 + i])) * double(ggml_fp16_to_fp32(x_h_row[b * 32 + i]));
        }
        acc += d * blk_sum;
    }
    return acc;
}

std::vector<uint8_t> l25_quant_q8(int ni, int no, std::mt19937& rng, float scale = 0.08f) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> src(size_t(ni) * size_t(no));
    for (float& v : src) v = dist(rng);
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(size_t(ni), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

std::vector<uint8_t> l25_outlier_q8(int ni, int no, uint16_t d_bits, std::mt19937& rng) {
    const int nb = ni / 32;
    std::vector<uint8_t> out(size_t(no) * size_t(nb) * 34ULL);
    std::uniform_int_distribution<int> dist(-127, 127);
    for (int r = 0; r < no; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = out.data() + (size_t(r) * size_t(nb) + size_t(b)) * 34ULL;
            std::memcpy(blk, &d_bits, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>((i == 0 && b == 0) ? int8_t(127) : int8_t(dist(rng)));
            }
        }
    }
    return out;
}

struct ScopedK8Reg {
    const void* ptr = nullptr;
    size_t bytes = 0;
    ScopedK8Reg(const void* p_in, size_t b, int ni, int no) : ptr(p_in), bytes(b) {
        p::metal_planar_pack_register(ptr, bytes, p::PlanarPackFormat::Q8_0_K8, ni, no);
    }
    ~ScopedK8Reg() {
        if (ptr && bytes) p::metal_planar_pack_unregister_range(ptr, bytes);
    }
};

int test_l25_dense_simt_k8_parity(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(2525u);
    float worst_abs = 0.0f, worst_rel = 0.0f;

    struct Cfg { int k_sg, rows; };
    const Cfg all_cfgs[] = {
        {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8},
        {4, 1}, {4, 2}, {4, 3}, {4, 4}, {4, 5}, {4, 6}, {4, 7}, {4, 8},
    };
    const auto& src = md::dense_a10_source();
    for (const auto& c : all_cfgs) {
        char kname[64];
        std::snprintf(kname, sizeof kname, "poly_a10_dense_simt_k8_k%d_r%d", c.k_sg, c.rows);
        std::string err;
        auto* pipe = g::metal::pipeline("poly_dense_a10", src.c_str(), kname, err, /*fast_math=*/true);
        if (!pipe || g::metal::max_threads(pipe) < 128u) {
            std::printf("FAIL simt_k8 pipeline %s: %s\n", kname, err.c_str());
            ++bad;
        }
    }

    // All 16 instantiations across odd nsb=1 (ni=256), ni=512, 2048, 4096 and odd no=259.
    struct Shape { const char* name; int no, ni; int step_r; };
    const Shape shapes[] = {
        {"nsb1_odd",   259,  256,  1},
        {"sh_down",    512,  512,  1},
        {"mid_2k",     259, 2048,  1},
        {"wo_4k",      259, 4096,  1},
        {"wqkv_gate", 12288, 2048, 61},
        {"wqkv_cat",  6400, 2048, 37},
    };
    for (const auto& sh : shapes) {
        auto raw = l25_quant_q8(sh.ni, sh.no, rng, 0.08f);
        Buffer d_w(raw.size());
        d_w.put(raw.data(), raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, sh.ni, sh.no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, raw.size(), sh.ni, sh.no);

        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<uint16_t> x_h(size_t(8) * size_t(sh.ni));
        for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
        Buffer d_x(x_h.size() * 2ULL);
        d_x.put(x_h.data(), x_h.size() * 2ULL);

        const size_t w_rb = size_t(sh.ni / 32) * 34ULL;
        const int n_samp = (sh.no + sh.step_r - 1) / sh.step_r;
        std::vector<float> ref_vals(size_t(8) * size_t(n_samp));
        for (int t = 0; t < 8; ++t) {
            for (int si = 0; si < n_samp; ++si) {
                const int r = si * sh.step_r;
                ref_vals[size_t(t) * size_t(n_samp) + size_t(si)] = float(l25_dense_dot_f64(
                    raw.data() + size_t(r) * w_rb, x_h.data() + size_t(t) * size_t(sh.ni), sh.ni));
            }
        }

        Buffer d_y(size_t(8) * size_t(sh.no) * sizeof(float));
        const void* ws[1] = {d_w.ptr};
        float* ys[1] = {d_y.as()};
        const int n_outs[1] = {sh.no};

        const bool sweep_all_cfgs = (sh.no <= 512);
        for (const auto& c : all_cfgs) {
            if (!sweep_all_cfgs && !(c.rows == 1 || c.rows == 6 || c.rows == 8)) {
                continue;
            }
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(c.rows) * size_t(sh.no) * sizeof(float), s));
            if (!md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, n_outs, 1, sh.ni, c.rows,
                                           1, c.k_sg, c.rows, s)) {
                std::printf("FAIL simt_k8 launch %s k%d_r%d\n", sh.name, c.k_sg, c.rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_y.read(size_t(c.rows) * size_t(sh.no));
            float max_abs = 0.0f, max_rel = 0.0f;
            for (int t = 0; t < c.rows; ++t) {
                for (int si = 0; si < n_samp; ++si) {
                    const int r = si * sh.step_r;
                    const float g = got[size_t(t) * size_t(sh.no) + size_t(r)];
                    const float ref = ref_vals[size_t(t) * size_t(n_samp) + size_t(si)];
                    if (!std::isfinite(g)) max_abs = 1e9f;
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
            }
            worst_abs = std::max(worst_abs, max_abs);
            worst_rel = std::max(worst_rel, max_rel);
            if (max_abs > 1e-3f && max_rel > 5e-4f) {
                std::printf("FAIL simt_k8 %s k%d_r%d: abs=%.4e rel=%.4e\n",
                            sh.name, c.k_sg, c.rows, max_abs, max_rel);
                ++bad;
            }
        }
    }

    // count=2 fused: [12288, 2048] + [64, 2048]
    {
        constexpr int ni = 2048, no0 = 12288, no1 = 64;
        auto raw0 = l25_quant_q8(ni, no0, rng, 0.08f);
        auto raw1 = l25_quant_q8(ni, no1, rng, 0.08f);
        Buffer d_w0(raw0.size()), d_w1(raw1.size());
        d_w0.put(raw0.data(), raw0.size());
        d_w1.put(raw1.data(), raw1.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w0.ptr, ni, no0, s);
        p::repack_q8_0_to_k8_inplace_gpu(d_w1.ptr, ni, no1, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg0(d_w0.ptr, raw0.size(), ni, no0);
        ScopedK8Reg reg1(d_w1.ptr, raw1.size(), ni, no1);

        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<uint16_t> x_h(size_t(8) * size_t(ni));
        for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
        Buffer d_x(x_h.size() * 2ULL);
        d_x.put(x_h.data(), x_h.size() * 2ULL);
        Buffer d_y0(size_t(8) * size_t(no0) * sizeof(float));
        Buffer d_y1(size_t(8) * size_t(no1) * sizeof(float));
        const void* ws[2] = {d_w0.ptr, d_w1.ptr};
        float* ys[2] = {d_y0.as(), d_y1.as()};
        const int n_outs[2] = {no0, no1};
        const size_t w_rb = size_t(ni / 32) * 34ULL;
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8}) {
            ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
            ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
            if (!md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, n_outs, 2, ni, rows, 1, 1, rows, s)) {
                std::printf("FAIL simt_k8 count=2 launch failed r=%d\n", rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto g0 = d_y0.read(size_t(rows) * size_t(no0));
            auto g1 = d_y1.read(size_t(rows) * size_t(no1));
            float max_abs = 0.0f, max_rel = 0.0f;
            for (int t = 0; t < rows; ++t) {
                for (int r = 0; r < no0; r += 64) {
                    const float ref = float(l25_dense_dot_f64(raw0.data() + size_t(r) * w_rb, x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = g0[size_t(t) * size_t(no0) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
                for (int r = 0; r < no1; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw1.data() + size_t(r) * w_rb, x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = g1[size_t(t) * size_t(no1) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
            }
            worst_abs = std::max(worst_abs, max_abs);
            worst_rel = std::max(worst_rel, max_rel);
            if (max_abs > 1e-3f && max_rel > 5e-4f) {
                std::printf("FAIL simt_k8 count=2 r=%d: abs=%.4e rel=%.4e\n", rows, max_abs, max_rel);
                ++bad;
            }
        }
    }

    // count=3 mixed sizes + K_SG=1/4 + guard checks (unaligned x_h, mixed K8/raw, unregistered, invalid cfgs)
    {
        constexpr int ni = 512;
        const int nos[3] = {259, 17, 513};
        std::vector<std::vector<uint8_t>> raws(3);
        std::vector<std::unique_ptr<Buffer>> dw, dy;
        std::vector<std::unique_ptr<ScopedK8Reg>> regs;
        for (int j = 0; j < 3; ++j) {
            raws[j] = l25_quant_q8(ni, nos[j], rng, 0.08f);
            dw.push_back(std::make_unique<Buffer>(raws[j].size()));
            dw[j]->put(raws[j].data(), raws[j].size());
            p::repack_q8_0_to_k8_inplace_gpu(dw[j]->ptr, ni, nos[j], s);
            dy.push_back(std::make_unique<Buffer>(size_t(8) * size_t(nos[j]) * sizeof(float)));
        }
        ck(g::stream_synchronize(s));
        Buffer dw_raw(raws[1].size());
        dw_raw.put(raws[1].data(), raws[1].size());

        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<uint16_t> x_h(size_t(8) * size_t(ni) + 4ULL);
        for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
        Buffer d_x(x_h.size() * 2ULL);
        d_x.put(x_h.data(), x_h.size() * 2ULL);

        // Unregistered buffer must return false.
        {
            const void* ws[3] = {dw[0]->ptr, dw[1]->ptr, dw[2]->ptr};
            float* ys[3] = {dy[0]->as(), dy[1]->as(), dy[2]->as()};
            if (md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, nos, 3, ni, 6, 1, 1, 6, s)) {
                std::printf("FAIL simt_k8 unregistered buffer must return false\n");
                ++bad;
            }
        }
        for (int j = 0; j < 3; ++j) {
            regs.push_back(std::make_unique<ScopedK8Reg>(dw[j]->ptr, raws[j].size(), ni, nos[j]));
        }
        // Mixed K8 + raw Q8_0 must return false.
        {
            const void* ws_mix[3] = {dw[0]->ptr, dw_raw.ptr, dw[2]->ptr};
            float* ys[3] = {dy[0]->as(), dy[1]->as(), dy[2]->as()};
            if (md::dense_a10_simt_k8_raw(ws_mix, d_x.ptr, ys, nos, 3, ni, 6, 1, 1, 6, s)) {
                std::printf("FAIL simt_k8 mixed K8/raw must return false\n");
                ++bad;
            }
        }
        // Unaligned x_h (+2B) must return false.
        {
            const void* ws[3] = {dw[0]->ptr, dw[1]->ptr, dw[2]->ptr};
            float* ys[3] = {dy[0]->as(), dy[1]->as(), dy[2]->as()};
            const void* x_un = static_cast<const uint8_t*>(d_x.ptr) + 2;
            if (md::dense_a10_simt_k8_raw(ws, x_un, ys, nos, 3, ni, 6, 1, 1, 6, s)) {
                std::printf("FAIL simt_k8 unaligned x_h (+2B) must return false\n");
                ++bad;
            }
        }
        // Mismatched r_cap / unsupported nr_out / unsupported k_sg must return false.
        {
            const void* ws[3] = {dw[0]->ptr, dw[1]->ptr, dw[2]->ptr};
            float* ys[3] = {dy[0]->as(), dy[1]->as(), dy[2]->as()};
            if (md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, nos, 3, ni, 5, 1, 1, 6, s) ||
                md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, nos, 3, ni, 6, 2, 1, 6, s) ||
                md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, nos, 3, ni, 6, 1, 2, 6, s)) {
                std::printf("FAIL simt_k8 invalid cfg guard must return false\n");
                ++bad;
            }
        }
        // Valid count=3 mixed sizes with both K_SG=1 and K_SG=4.
        const void* ws[3] = {dw[0]->ptr, dw[1]->ptr, dw[2]->ptr};
        float* ys[3] = {dy[0]->as(), dy[1]->as(), dy[2]->as()};
        const size_t w_rb = size_t(ni / 32) * 34ULL;
        for (int k_sg : {1, 4}) {
            for (int rows : {5, 6}) {
                for (int j = 0; j < 3; ++j) {
                    ck(g::memset_async(dy[j]->ptr, 0xFF, size_t(rows) * size_t(nos[j]) * sizeof(float), s));
                }
                if (!md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, nos, 3, ni, rows, 1, k_sg, rows, s)) {
                    std::printf("FAIL simt_k8 count=3 launch k_sg=%d r=%d\n", k_sg, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                for (int j = 0; j < 3; ++j) {
                    auto got = dy[j]->read(size_t(rows) * size_t(nos[j]));
                    float max_abs = 0.0f, max_rel = 0.0f;
                    for (int t = 0; t < rows; ++t) {
                        for (int r = 0; r < nos[j]; ++r) {
                            const float ref = float(l25_dense_dot_f64(raws[j].data() + size_t(r) * w_rb,
                                                                      x_h.data() + size_t(t) * size_t(ni), ni));
                            const float g = got[size_t(t) * size_t(nos[j]) + size_t(r)];
                            const float e = std::fabs(g - ref);
                            max_abs = std::max(max_abs, e);
                            max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                        }
                    }
                    worst_abs = std::max(worst_abs, max_abs);
                    worst_rel = std::max(worst_rel, max_rel);
                    if (max_abs > 1e-3f && max_rel > 5e-4f) {
                        std::printf("FAIL simt_k8 count=3 j=%d k_sg=%d r=%d: abs=%.4e rel=%.4e\n",
                                    j, k_sg, rows, max_abs, max_rel);
                        ++bad;
                    }
                }
            }
        }
    }

    // Extreme outlier overflow test: |x|=1000/4000 with d=1e-4/1e-6, and d=600 with |x|=1/10 (q=127 -> 76200 > FP16 max)
    struct Outlier { float x_mag; float d_val; };
    const Outlier outliers[] = {
        {1000.0f, 1e-4f}, {1000.0f, 1e-6f},
        {4000.0f, 1e-4f}, {4000.0f, 1e-6f},
        {1.0f, 600.0f},   {10.0f, 600.0f},
    };
    for (const auto& ot : outliers) {
        constexpr int ni = 256, no = 16, rows = 4;
        const uint16_t d_bits = ggml_fp32_to_fp16(ot.d_val);
        auto raw = l25_outlier_q8(ni, no, d_bits, rng);
        Buffer d_w(raw.size());
        d_w.put(raw.data(), raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, raw.size(), ni, no);

        std::vector<uint16_t> x_h(size_t(rows) * size_t(ni), ggml_fp32_to_fp16(0.0f));
        for (int t = 0; t < rows; ++t) x_h[size_t(t) * size_t(ni)] = ggml_fp32_to_fp16((t & 1) ? -ot.x_mag : ot.x_mag);
        Buffer d_x(x_h.size() * 2ULL), d_y(size_t(rows) * size_t(no) * sizeof(float));
        d_x.put(x_h.data(), x_h.size() * 2ULL);
        ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
        const void* ws[1] = {d_w.ptr};
        float* ys[1] = {d_y.as()};
        const int n_outs[1] = {no};
        if (!md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, n_outs, 1, ni, rows, 1, 4, 4, s)) {
            std::printf("FAIL simt_k8_outlier launch |x|=%.0f d=%.2e\n", ot.x_mag, ot.d_val);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto got = d_y.read(size_t(rows) * size_t(no));
        bool nonfinite = false;
        float max_err = 0.0f, max_rel = 0.0f;
        for (int t = 0; t < rows; ++t) {
            for (int r = 0; r < no; ++r) {
                const float ref = float(l25_dense_dot_f64(raw.data() + size_t(r) * 34ULL * 8ULL,
                                                          x_h.data() + size_t(t) * size_t(ni), ni));
                const float g = got[size_t(t) * size_t(no) + size_t(r)];
                if (!std::isfinite(g)) nonfinite = true;
                else {
                    const float e = std::fabs(g - ref);
                    max_err = std::max(max_err, e);
                    max_rel = std::max(max_rel, e / std::max(1.0f, std::fabs(ref)));
                }
            }
        }
        if (nonfinite || max_rel > 1e-5f) {
            std::printf("FAIL simt_k8_outlier |x|=%.0f d=%.2e: nonfinite=%d max_err=%.4e rel=%.4e\n",
                        ot.x_mag, ot.d_val, int(nonfinite), max_err, max_rel);
            ++bad;
        } else {
            std::printf("PASS simt_k8_outlier |x|=%.0f d=%.2e: max_err=%.4e rel=%.4e\n",
                        ot.x_mag, ot.d_val, max_err, max_rel);
        }
    }
    // Edge scale & int8_t(-128) parity: subnormal 0x0001, +0.0h 0x0000, q=-128.
    {
        constexpr int ni = 256, no = 16, rows = 4;
        const uint16_t edge_ds[] = {0x0001u, 0x0000u};
        for (uint16_t d_bits : edge_ds) {
            auto raw = l25_outlier_q8(ni, no, d_bits, rng);
            for (int r = 0; r < no; ++r) {
                uint8_t* blk = raw.data() + size_t(r) * 34ULL * 8ULL;
                blk[2] = static_cast<uint8_t>(int8_t(-128));
                blk[18] = static_cast<uint8_t>(int8_t(-128));
            }
            Buffer d_w(raw.size());
            d_w.put(raw.data(), raw.size());
            p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
            ck(g::stream_synchronize(s));
            ScopedK8Reg reg(d_w.ptr, raw.size(), ni, no);

            std::vector<uint16_t> x_h(size_t(rows) * size_t(ni), ggml_fp32_to_fp16(1.0f));
            for (int t = 0; t < rows; ++t) {
                x_h[size_t(t) * size_t(ni)] = ggml_fp32_to_fp16((t & 1) ? -64.0f : 64.0f);
                x_h[size_t(t) * size_t(ni) + 16] = ggml_fp32_to_fp16(32.0f);
            }
            Buffer d_x(x_h.size() * 2ULL), d_y(size_t(rows) * size_t(no) * sizeof(float));
            d_x.put(x_h.data(), x_h.size() * 2ULL);
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
            const void* ws[1] = {d_w.ptr};
            float* ys[1] = {d_y.as()};
            const int n_outs[1] = {no};
            if (!md::dense_a10_simt_k8_raw(ws, d_x.ptr, ys, n_outs, 1, ni, rows, 1, 1, rows, s)) {
                std::printf("FAIL simt_k8_edge d=0x%04x launch\n", unsigned(d_bits));
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_y.read(size_t(rows) * size_t(no));
            bool ok_edge = true;
            for (int t = 0; t < rows; ++t) {
                for (int r = 0; r < no; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw.data() + size_t(r) * 34ULL * 8ULL,
                                                              x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = got[size_t(t) * size_t(no) + size_t(r)];
                    if (!std::isfinite(g) || std::fabs(g - ref) > 1e-6f) {
                        ok_edge = false;
                    }
                }
            }
            if (!ok_edge) {
                std::printf("FAIL simt_k8_edge d=0x%04x q=-128\n", unsigned(d_bits));
                ++bad;
            } else {
                std::printf("PASS simt_k8_edge d=0x%04x q=-128\n", unsigned(d_bits));
            }
        }
    }
    // Apple10 routing check: rows=4,8 route via simt_k8, rows=9 falls through to FMT=6 coop cleanly.
    if (md::is_apple10() && p::metal_dense_a10_enabled()) {
        constexpr int ni = 512, no = 259;
        auto raw = l25_quant_q8(ni, no, rng, 0.08f);
        Buffer d_w(raw.size());
        d_w.put(raw.data(), raw.size());
        p::repack_q8_0_to_k8_inplace_gpu(d_w.ptr, ni, no, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg(d_w.ptr, raw.size(), ni, no);
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        std::vector<uint16_t> x_h(size_t(9) * size_t(ni));
        for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
        Buffer d_x(x_h.size() * 2ULL), d_y(size_t(9) * size_t(no) * sizeof(float));
        d_x.put(x_h.data(), x_h.size() * 2ULL);
        p::metal_dense_a10_simt_k8_set_override(1);
        const void* ws[1] = {d_w.ptr};
        float* ys[1] = {d_y.as()};
        const int n_outs[1] = {no};
        const size_t w_rb = size_t(ni / 32) * 34ULL;
        for (int rows : {4, 8, 9}) {
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
            if (!p::metal_dense_a10_mul_many_f16(8, ws, d_x.ptr, ys, n_outs, 1, ni, rows, s)) {
                std::printf("FAIL simt_k8_route rows=%d returned false\n", rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto got = d_y.read(size_t(rows) * size_t(no));
            float max_abs = 0.0f, max_rel = 0.0f;
            for (int t = 0; t < rows; ++t) {
                for (int r = 0; r < no; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw.data() + size_t(r) * w_rb,
                                                              x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = got[size_t(t) * size_t(no) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
            }
            if (max_abs > 5e-3f && max_rel > 2e-3f) {
                std::printf("FAIL simt_k8_route rows=%d: abs=%.4e rel=%.4e\n", rows, max_abs, max_rel);
                ++bad;
            }
        }
        p::metal_dense_a10_simt_k8_set_override(-1);
    }
    if (bad == 0) {
        std::printf("PASS l25_dense_simt_k8_parity (16 fast_math configs k1/k4 x r1..r8 + count=2,3 + odd_nsb=1 + odd_no=259 + guards + outliers, worst_abs=%.4e worst_rel=%.4e)\n",
                    worst_abs, worst_rel);
    }
    return bad;
}

int test_l25_fmt6_tn32_hoist_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    constexpr int ni = 2048, no0 = 1024, no1 = 259;
    auto raw0 = l25_quant_q8(ni, no0, rng, 0.08f);
    auto raw1 = l25_quant_q8(ni, no1, rng, 0.08f);
    Buffer d_w0(raw0.size()), d_w1(raw1.size());
    d_w0.put(raw0.data(), raw0.size());
    d_w1.put(raw1.data(), raw1.size());
    p::repack_q8_0_to_k8_inplace_gpu(d_w0.ptr, ni, no0, s);
    p::repack_q8_0_to_k8_inplace_gpu(d_w1.ptr, ni, no1, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg0(d_w0.ptr, raw0.size(), ni, no0);
    ScopedK8Reg reg1(d_w1.ptr, raw1.size(), ni, no1);

    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<uint16_t> x_h(size_t(28) * size_t(ni));
    for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
    Buffer d_x(x_h.size() * 2ULL);
    d_x.put(x_h.data(), x_h.size() * 2ULL);
    Buffer d_y0(size_t(28) * size_t(no0) * sizeof(float));
    Buffer d_y1(size_t(28) * size_t(no1) * sizeof(float));
    const size_t w_rb = size_t(ni / 32) * 34ULL;

    for (int tm32_ov : {0, 1}) {
        p::metal_dense_a10_tm32_set_override(tm32_ov);
        for (int rows : {9, 16, 28}) {
            if (tm32_ov == 1 && rows < 17) continue;
            ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
            ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
            const void* ws[2] = {d_w0.ptr, d_w1.ptr};
            float* ys[2] = {d_y0.as(), d_y1.as()};
            const int n_outs[2] = {no0, no1};
            if (!md::dense_a10_mul_many_f16_cfg(8, ws, d_x.ptr, ys, n_outs, 2, ni, rows, 32, 4, 1, s)) {
                std::printf("FAIL fmt6_tn32_hoist launch tm32=%d r=%d\n", tm32_ov, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto g0 = d_y0.read(size_t(rows) * size_t(no0));
            auto g1 = d_y1.read(size_t(rows) * size_t(no1));
            float max_abs = 0.0f, max_rel = 0.0f;
            for (int t = 0; t < rows; ++t) {
                for (int r = 0; r < no0; r += 17) {
                    const float ref = float(l25_dense_dot_f64(raw0.data() + size_t(r) * w_rb, x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = g0[size_t(t) * size_t(no0) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
                for (int r = 0; r < no1; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw1.data() + size_t(r) * w_rb, x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = g1[size_t(t) * size_t(no1) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
            }
            if (max_abs > 5e-3f && max_rel > 2e-3f) {
                std::printf("FAIL fmt6_tn32_hoist tm32=%d r=%d: abs=%.4e rel=%.4e\n", tm32_ov, rows, max_abs, max_rel);
                ++bad;
            }
        }
    }
    p::metal_dense_a10_tm32_set_override(-1);
    // Fallback branch: ni=512 with k_sg=4 -> k_end-k_start=128 (not 256B-aligned) -> DenseA10DecodeW8<6>::run.
    {
        constexpr int ni_fb = 512, no_fb = 259, rows_fb = 16;
        auto raw_fb = l25_quant_q8(ni_fb, no_fb, rng, 0.08f);
        Buffer dw_fb(raw_fb.size());
        dw_fb.put(raw_fb.data(), raw_fb.size());
        p::repack_q8_0_to_k8_inplace_gpu(dw_fb.ptr, ni_fb, no_fb, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg_fb(dw_fb.ptr, raw_fb.size(), ni_fb, no_fb);
        std::uniform_real_distribution<float> xd_fb(-1.0f, 1.0f);
        std::vector<uint16_t> x_fb(size_t(rows_fb) * size_t(ni_fb));
        for (uint16_t& h : x_fb) h = ggml_fp32_to_fp16(xd_fb(rng));
        Buffer dx_fb(x_fb.size() * 2ULL), dy_fb(size_t(rows_fb) * size_t(no_fb) * sizeof(float));
        dx_fb.put(x_fb.data(), x_fb.size() * 2ULL);
        ck(g::memset_async(dy_fb.ptr, 0xFF, size_t(rows_fb) * size_t(no_fb) * sizeof(float), s));
        const void* ws[1] = {dw_fb.ptr};
        float* ys[1] = {dy_fb.as()};
        const int n_outs[1] = {no_fb};
        if (!md::dense_a10_mul_many_f16_cfg(8, ws, dx_fb.ptr, ys, n_outs, 1, ni_fb, rows_fb, 32, 4, 1, s)) {
            std::printf("FAIL fmt6_tn32_fallback ni=512 launch\n");
            ++bad;
        } else {
            ck(g::stream_synchronize(s));
            auto g_fb = dy_fb.read(size_t(rows_fb) * size_t(no_fb));
            const size_t rb_fb = size_t(ni_fb / 32) * 34ULL;
            float max_abs = 0.0f, max_rel = 0.0f;
            for (int t = 0; t < rows_fb; ++t) {
                for (int r = 0; r < no_fb; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw_fb.data() + size_t(r) * rb_fb,
                                                              x_fb.data() + size_t(t) * size_t(ni_fb), ni_fb));
                    const float g = g_fb[size_t(t) * size_t(no_fb) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-3f, std::fabs(ref)));
                }
            }
            if (max_abs > 5e-3f && max_rel > 2e-3f) {
                std::printf("FAIL fmt6_tn32_fallback ni=512: abs=%.4e rel=%.4e\n", max_abs, max_rel);
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS Apple10 fmt6_tn32_hoist parity (coop + tm32, rows=9/16/28, no=1024+259, ni=512 fallback)\n");
    }
    return bad;
}

int test_l31_dense_k8_large_rows_parity(g::Stream s) {
    int bad = 0;
    const bool is_a10 = md::is_apple10();
    const auto& src = md::dense_a10_source();
    constexpr const char* kK8Pipes[] = {
        "poly_a10_ksg_coop_q8_0_k8_32_k4_d",
        "poly_a10_ksg_coop_tm32_q8_0_k8_32_k4_d",
        "poly_a10_ksg_coop_q8_0_k8_16_k4_d",
        "poly_a10_ksg_coop_tm32_q8_0_k8_16_k4_d",
    };
    for (bool fm : {false, true}) {
        for (const char* kname : kK8Pipes) {
            std::string err;
            auto* pipe = g::metal::pipeline("poly_dense_a10", src.c_str(), kname, err, fm);
            if (!pipe) {
                std::printf("FAIL l31_k8 compile %s (fm=%d): %s\n", kname, int(fm), err.c_str());
                ++bad;
            } else {
                const uint32_t mt = g::metal::max_threads(pipe);
                if (mt < 128u) {
                    std::printf("FAIL l31_k8 max_threads %s (fm=%d): got %u < 128\n", kname, int(fm), mt);
                    ++bad;
                }
            }
        }
    }
    if (!is_a10) {
        std::mt19937 rng_m4(3101u);
        constexpr int ni = 2048, no0 = 256, no1 = 64, rows = 20;
        auto raw0 = l25_quant_q8(ni, no0, rng_m4, 0.08f);
        auto raw1 = l25_quant_q8(ni, no1, rng_m4, 0.08f);
        Buffer dw0(raw0.size()), dw1(raw1.size());
        dw0.put(raw0.data(), raw0.size());
        dw1.put(raw1.data(), raw1.size());
        p::repack_q8_0_to_k8_inplace_gpu(dw0.ptr, ni, no0, s);
        p::repack_q8_0_to_k8_inplace_gpu(dw1.ptr, ni, no1, s);
        ck(g::stream_synchronize(s));
        ScopedK8Reg reg0(dw0.ptr, raw0.size(), ni, no0);
        ScopedK8Reg reg1(dw1.ptr, raw1.size(), ni, no1);
        Buffer dx(size_t(rows) * size_t(ni) * 2ULL);
        Buffer dy0(size_t(rows) * size_t(no0) * sizeof(float)), dy1(size_t(rows) * size_t(no1) * sizeof(float));
        const void* ws[2] = {dw0.ptr, dw1.ptr};
        float* ys[2] = {dy0.as(), dy1.as()};
        const int nos[2] = {no0, no1};
        if (p::metal_dense_a10_mul_many_f16(8, ws, dx.ptr, ys, nos, 2, ni, rows, s)) {
            std::printf("FAIL l31_k8 non-Apple10 must return false\n");
            ++bad;
        }
        if (bad == 0) {
            std::printf("PASS l31_dense_k8_large_rows_parity (non-Apple10 compile+max_threads>=128+safe-gate OK)\n");
        }
        return bad;
    }

    std::mt19937 rng(3102u);
    constexpr int ni = 2048, no0 = 12288, no1 = 64;
    const size_t w_rb = size_t(ni / 32) * 34ULL;
    auto raw0 = l25_quant_q8(ni, no0, rng, 0.08f);
    auto raw1 = l25_quant_q8(ni, no1, rng, 0.08f);
    Buffer dw0(raw0.size()), dw1(raw1.size());
    dw0.put(raw0.data(), raw0.size());
    dw1.put(raw1.data(), raw1.size());
    p::repack_q8_0_to_k8_inplace_gpu(dw0.ptr, ni, no0, s);
    p::repack_q8_0_to_k8_inplace_gpu(dw1.ptr, ni, no1, s);
    ck(g::stream_synchronize(s));
    ScopedK8Reg reg0(dw0.ptr, raw0.size(), ni, no0);
    ScopedK8Reg reg1(dw1.ptr, raw1.size(), ni, no1);

    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<uint16_t> x_h(size_t(32) * size_t(ni));
    for (uint16_t& h : x_h) h = ggml_fp32_to_fp16(xd(rng));
    Buffer d_x(x_h.size() * 2ULL);
    d_x.put(x_h.data(), x_h.size() * 2ULL);
    Buffer d_y0(size_t(32) * size_t(no0) * sizeof(float));
    Buffer d_y1(size_t(32) * size_t(no1) * sizeof(float));

    auto verify_out = [&](const std::vector<float>& g0, const std::vector<float>* g1,
                          int rows, const char* lbl) -> int {
        int mm = 0;
        float max_abs = 0.0f, max_rel = 0.0f;
        for (size_t i = 0; i < g0.size(); ++i) {
            if (!std::isfinite(g0[i])) {
                std::printf("FAIL l31_k8 %s: non-finite y0[%zu] (poison leaked!)\n", lbl, i);
                return 1;
            }
        }
        if (g1) {
            for (size_t i = 0; i < g1->size(); ++i) {
                if (!std::isfinite((*g1)[i])) {
                    std::printf("FAIL l31_k8 %s: non-finite y1[%zu] (poison leaked!)\n", lbl, i);
                    return 1;
                }
            }
        }
        for (int t = 0; t < rows; ++t) {
            for (int r = 0; r < no0; ++r) {
                if (r >= 64 && r < no0 - 64 && (r % 23) != 0) continue;
                const float ref = float(l25_dense_dot_f64(raw0.data() + size_t(r) * w_rb,
                                                          x_h.data() + size_t(t) * size_t(ni), ni));
                const float g = g0[size_t(t) * size_t(no0) + size_t(r)];
                const float e = std::fabs(g - ref);
                const float rel = e / std::max(1e-3f, std::fabs(ref));
                max_abs = std::max(max_abs, e);
                max_rel = std::max(max_rel, rel);
                if (e > 5e-3f && rel > 2e-3f) ++mm;
            }
            if (g1) {
                for (int r = 0; r < no1; ++r) {
                    const float ref = float(l25_dense_dot_f64(raw1.data() + size_t(r) * w_rb,
                                                              x_h.data() + size_t(t) * size_t(ni), ni));
                    const float g = (*g1)[size_t(t) * size_t(no1) + size_t(r)];
                    const float e = std::fabs(g - ref);
                    const float rel = e / std::max(1e-3f, std::fabs(ref));
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, rel);
                    if (e > 5e-3f && rel > 2e-3f) ++mm;
                }
            }
        }
        if (mm > 0) {
            std::printf("FAIL l31_k8 %s: mm=%d max_abs=%.4e max_rel=%.4e\n", lbl, mm, max_abs, max_rel);
            return 1;
        }
        return 0;
    };

    const int row_list[] = {12, 16, 17, 20, 24, 28, 32};
    const void* ws1[1] = {dw0.ptr};
    const void* ws2[2] = {dw0.ptr, dw1.ptr};
    float* ys1[1] = {d_y0.as()};
    float* ys2[2] = {d_y0.as(), d_y1.as()};
    const int nos1[1] = {no0};
    const int nos2[2] = {no0, no1};

    for (int rows : row_list) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        // 1) Default auto routing via metal_dense_a10_mul_many_f16 (single 12288 & fused 12288+64)
        for (int cnt : {1, 2}) {
            ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
            if (cnt == 2) ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
            const bool ok = p::metal_dense_a10_mul_many_f16(
                8, cnt == 1 ? ws1 : ws2, d_x.ptr, cnt == 1 ? ys1 : ys2, cnt == 1 ? nos1 : nos2, cnt, ni, rows, s);
            if (!ok) {
                std::printf("FAIL l31_k8 auto launch cnt=%d r=%d\n", cnt, rows);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto g0 = d_y0.read(size_t(rows) * size_t(no0));
            std::vector<float> g1;
            if (cnt == 2) g1 = d_y1.read(size_t(rows) * size_t(no1));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "auto_cnt%d_r%d", cnt, rows);
            bad += verify_out(g0, cnt == 2 ? &g1 : nullptr, rows, lbl);
        }

        // 2) Direct explicit TN=16 {16,4,1} and TN=32 {32,4,1} across tm32=0 (gz2) and tm32=1 (tm32)
        for (int tm32_ov : {0, 1}) {
            if (tm32_ov == 1 && rows < 17) continue;
            p::metal_dense_a10_tm32_set_override(tm32_ov);
            p::metal_dense_a10_tm32_large_set_override(tm32_ov == 0 ? 0 : -1);
            for (int tn : {16, 32}) {
                ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
                ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
                if (!md::dense_a10_mul_many_f16_cfg(8, ws2, d_x.ptr, ys2, nos2, 2, ni, rows, tn, 4, 1, s)) {
                    std::printf("FAIL l31_k8 cfg tn=%d tm32=%d r=%d\n", tn, tm32_ov, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto g0 = d_y0.read(size_t(rows) * size_t(no0));
                auto g1 = d_y1.read(size_t(rows) * size_t(no1));
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "cfg_tn%d_tm32_%d_r%d", tn, tm32_ov, rows);
                bad += verify_out(g0, &g1, rows, lbl);
            }
        }
        p::metal_dense_a10_tm32_large_set_override(-1);
        p::metal_dense_a10_tm32_set_override(-1);
    }

    // 3) Metal ICB capture & replay at rows=20 and rows=28 (fused 2048 -> 12288 + 64)
    for (int rows : {20, 28}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        const bool ok = p::metal_dense_a10_mul_many_f16(8, ws2, d_x.ptr, ys2, nos2, 2, ni, rows, s);
        ck(g::end_capture(s, &gr));
        if (!ok || !gr) {
            std::printf("FAIL l31_k8 ICB capture r=%d\n", rows);
            if (gr) ck(g::graph_destroy(gr));
            ++bad;
            continue;
        }
        ck(g::graph_instantiate(&gx, gr));
        for (int rep = 0; rep < 2; ++rep) {
            ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
            ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
            ck(g::graph_launch(gx, s));
            ck(g::stream_synchronize(s));
            auto g0 = d_y0.read(size_t(rows) * size_t(no0));
            auto g1 = d_y1.read(size_t(rows) * size_t(no1));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "icb_r%d_rep%d", rows, rep);
            bad += verify_out(g0, &g1, rows, lbl);
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
    }

    if (bad == 0) {
        std::printf("PASS Apple10 l31_dense_k8_large_rows_parity (2048->12288 & +64, rows=12..32, auto+TN16+TN32 tm32=0/1 + ICB)\n");
    }
    return bad;
}

void run_l31_k8_12k_bench(g::Stream s, std::mt19937& rng) {
    constexpr int ni = 2048, no = 12288;
    auto w_one = make_quant_weights(8, ni, no, rng);
    const size_t w_b = w_one.size();
    const int copies = std::max(8, int((96ULL << 20) / std::max<size_t>(w_b, 1)));
    std::vector<std::unique_ptr<Buffer>> dw_raw(static_cast<size_t>(copies));
    std::vector<std::unique_ptr<Buffer>> dw_k8(static_cast<size_t>(copies));
    std::vector<std::unique_ptr<ScopedK8Reg>> regs(static_cast<size_t>(copies));
    for (int c = 0; c < copies; ++c) {
        dw_raw[size_t(c)] = std::make_unique<Buffer>(w_b);
        dw_raw[size_t(c)]->put(w_one.data(), w_b);
        dw_k8[size_t(c)] = std::make_unique<Buffer>(w_b);
        dw_k8[size_t(c)]->put(w_one.data(), w_b);
        p::repack_q8_0_to_k8_inplace_gpu(dw_k8[size_t(c)]->ptr, ni, no, s);
        regs[size_t(c)] = std::make_unique<ScopedK8Reg>(dw_k8[size_t(c)]->ptr, w_b, ni, no);
    }
    ck(g::stream_synchronize(s));
    auto xh_src = values(32ULL * size_t(ni), 0.75f);
    Buffer dx(xh_src), dy(32ULL * size_t(no) * sizeof(float));

    auto bench_us = [&](auto&& fn) -> double {
        for (int w = 0; w < copies; ++w) (void) fn(w);
        ck(g::stream_synchronize(s));
        double best = 1e30;
        constexpr int reps = 48;
        for (int rd = 0; rd < 3; ++rd) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) (void) fn(i);
            ck(g::stream_synchronize(s));
            const double us = std::chrono::duration<double, std::micro>(
                                  std::chrono::steady_clock::now() - t0).count() / reps;
            best = std::min(best, us);
        }
        return best;
    };

    struct L31BenchGuard {
        ~L31BenchGuard() {
            p::metal_dense_a10_tm32_set_override(-1);
            p::metal_dense_a10_tm32_large_set_override(-1);
        }
    } guard;

    std::printf("\n=== L31B Cold-DRAM Bench: wqkv_gate_12k (2048->12288, %.2f MiB x %d) ===\n",
                double(w_b) / (1024.0 * 1024.0), copies);
    std::printf("%4s | %10s | %12s | %13s | %12s | %13s\n",
                "rows", "raw_q8_us", "k8_tn16_gz2", "k8_tn16_tm32", "k8_tn32_gz2", "k8_tn32_tm32");
    for (int rows : {8, 12, 16, 20, 24, 28, 32}) {
        if (rows > p::metal_a10_max_decode_rows()) continue;
        void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
        ck(g::stream_synchronize(s));
        p::metal_dense_a10_tm32_set_override(-1);
        p::metal_dense_a10_tm32_large_set_override(-1);
        const double us_raw = bench_us([&](int i) {
            return p::metal_dense_a10_mul_f16(8, dw_raw[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, s);
        });
        p::metal_dense_a10_tm32_set_override(0);
        p::metal_dense_a10_tm32_large_set_override(0);
        const double us_tn16_gz2 = bench_us([&](int i) {
            return md::dense_a10_mul_f16_cfg(8, dw_k8[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, 16, 4, 1, s);
        });
        const double us_tn32_gz2 = bench_us([&](int i) {
            return md::dense_a10_mul_f16_cfg(8, dw_k8[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, 32, 4, 1, s);
        });
        p::metal_dense_a10_tm32_set_override(1);
        p::metal_dense_a10_tm32_large_set_override(-1);
        const double us_tn16_tm32 = bench_us([&](int i) {
            return md::dense_a10_mul_f16_cfg(8, dw_k8[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, 16, 4, 1, s);
        });
        const double us_tn32_tm32 = bench_us([&](int i) {
            return md::dense_a10_mul_f16_cfg(8, dw_k8[size_t(i % copies)]->ptr, xh, dy.as(), ni, no, rows, 32, 4, 1, s);
        });
        std::printf("%4d | %10.1f | %12.1f | %13.1f | %12.1f | %13.1f\n",
                    rows, us_raw, us_tn16_gz2, us_tn16_tm32, us_tn32_gz2, us_tn32_tm32);
    }
}

}  // namespace

static inline uint16_t f32_to_bf16_rne_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

static inline float bf16_to_f32_clamped_h(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    f = std::clamp(f, -65504.0f, 65504.0f);
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(f));
}

int test_bf16_policy(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL bf16_policy: %s\n", msg);
            ++bad;
        }
    };

    const size_t scratch_before = md::dense_a10_scratch_allocated_bytes();
    const int pair_no[2] = {8192, 2048};
    const int bad_zero_no[2] = {8192, 0};
    p::metal_dense_a10_bf16_set_override(0);
    expect(!md::dense_a10_bf16_flag_on(), "override(0) must turn flag off");
    expect(!p::metal_dense_a10_bf16_enabled(), "override(0) must disable metal_dense_a10_bf16_enabled");
    expect(!p::metal_dense_a10_bf16_fits(30, 2048, 8192, 8), "override(0) bf16_fits must be false");
    expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 2, 8), "override(0) bf16_many_fits must be false");
    expect(!p::metal_dense_a10_fits(30, 2048, 8192, 8), "override(0) dense_a10_fits(30) must be false");
    expect(!p::metal_dense_a10_many_fits(30, 2048, pair_no, 2, 8), "override(0) dense_a10_many_fits(30) must be false");
    expect(md::dense_a10_scratch_allocated_bytes() == scratch_before,
           "override(0) must allocate 0 extra scratch bytes");

    if (!is_a10) {
        p::metal_dense_a10_bf16_set_override(1);
        expect(!p::metal_dense_a10_bf16_enabled(), "non-Apple10 must remain disabled even with override(1)");
        expect(!p::metal_dense_a10_bf16_fits(30, 2048, 8192, 8), "non-Apple10 bf16_fits must be false");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 2, 8),
               "non-Apple10 bf16_many_fits must be false");
        p::metal_dense_a10_bf16_k8_r16_set_override(1);
        expect(md::dense_a10_bf16_k8_r16_flag_on(), "BF16_K8_R16 override(1) flag");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 9)) == "16_k8",
               "non-Apple10 BF16_K8_R16=1 policy rows=9 -> 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 16)) == "16_k8",
               "non-Apple10 BF16_K8_R16=1 policy rows=16 -> 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 17)) == "16_k4",
               "non-Apple10 BF16_K8_R16=1 policy rows=17 -> 16_k4");
        p::metal_dense_a10_bf16_k8_r16_set_override(0);
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 9)) == "16_k4",
               "non-Apple10 BF16_K8_R16=0 policy rows=9 -> 16_k4");
        p::metal_dense_a10_bf16_k8_r32_set_override(-1);
        expect(md::dense_a10_bf16_k8_r32_flag_on() ==
                   (md::parse_optional_bool_env("STRATA_METAL_DENSE_A10_BF16_K8_R32") == 1),
               "non-Apple10 BF16_K8_R32 default must follow env == 1");
        p::metal_dense_a10_bf16_k8_r32_set_override(1);
        expect(md::dense_a10_bf16_k8_r32_flag_on(), "BF16_K8_R32 override(1) flag");
        expect(!p::metal_dense_a10_bf16_k8_r32_enabled(), "non-Apple10 must disable BF16_K8_R32");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 20)) == "16_k8",
               "non-Apple10 BF16_K8_R32=1 policy rows=20 -> 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 24)) == "16_k8",
               "non-Apple10 BF16_K8_R32=1 policy rows=24 -> 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 32)) == "16_k8",
               "non-Apple10 BF16_K8_R32=1 policy rows=32 -> 16_k8");
        p::metal_dense_a10_bf16_k8_r32_set_override(0);
        p::metal_dense_a10_bf16_k8_r16_set_override(1);
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 16)) == "16_k8",
               "non-Apple10 BF16_K8_R32=0 BF16_K8_R16=1 rows=16 -> 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 20)) == "16_k4",
               "non-Apple10 BF16_K8_R32=0 BF16_K8_R16=1 rows=20 -> 16_k4");
        p::metal_dense_a10_bf16_k8_r32_set_override(-1);
        p::metal_dense_a10_bf16_k8_r16_set_override(-1);
        expect(!p::metal_dense_a10_fits(30, 2048, 8192, 8), "non-Apple10 dense_a10_fits(30) must be false");
        expect(!p::metal_dense_a10_many_fits(30, 2048, pair_no, 2, 8),
               "non-Apple10 dense_a10_many_fits(30) must be false");
        expect(md::dense_a10_scratch_allocated_bytes() == 0, "non-Apple10 must keep 0 scratch bytes");
    } else {
        p::metal_dense_a10_bf16_set_override(1);
        expect(p::metal_dense_a10_bf16_enabled(), "Apple10 override(1) must enable bf16");
        // Generic dense_a10_fits/many_fits must stay FALSE for type=30 even when BF16=1.
        expect(!p::metal_dense_a10_fits(30, 2048, 8192, 8), "BF16=1 generic dense_a10_fits(30) must stay false");
        expect(!p::metal_dense_a10_many_fits(30, 2048, pair_no, 2, 8),
               "BF16=1 generic dense_a10_many_fits(30) must stay false");
        expect(p::metal_dense_a10_bf16_fits(30, 2048, 128, 1), "bf16 fits rows=1 no=128");
        expect(p::metal_dense_a10_bf16_fits(30, 2048, 8192, p::metal_a10_max_decode_rows()),
               "bf16 fits max_decode_rows");
        expect(p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 2, 8),
               "bf16_many_fits must return true for valid pair");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 0, 8), "bf16_many rejects count=0");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 9, 8), "bf16_many rejects count=9");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 2, 0), "bf16_many rejects rows=0");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, pair_no, 2, 33), "bf16_many rejects rows=33");
        expect(!p::metal_dense_a10_bf16_many_fits(8, 2048, pair_no, 2, 8), "bf16_many rejects type=8");
        expect(!p::metal_dense_a10_bf16_many_fits(30, 2048, bad_zero_no, 2, 8), "bf16_many rejects zero n_out");
        expect(!p::metal_dense_a10_bf16_fits(30, 2048, 8192, 0), "bf16 rejects rows=0");
        expect(!p::metal_dense_a10_bf16_fits(30, 2048, 8192, 33), "bf16 rejects rows=33");
        expect(!p::metal_dense_a10_bf16_fits(30, 64, 128, 4), "bf16 rejects ni=64");
        expect(!p::metal_dense_a10_bf16_fits(30, 192, 128, 4), "bf16 rejects ni=192");
        expect(!p::metal_dense_a10_bf16_fits(8, 2048, 128, 4), "bf16 rejects non-30 type");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 4)) == "16_k8",
               "bf16 idx_q+idx_k rows<=8 must pick 16_k8 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 128, 8)) == "16_k8",
               "bf16 idx_k rows=8 must pick 16_k8 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 12)) == "16_k4",
               "bf16 idx_q+idx_k rows>8 must pick 16_k4 (sk=1)");
        p::metal_dense_a10_bf16_k8_r16_set_override(1);
        expect(md::dense_a10_bf16_k8_r16_flag_on(), "BF16_K8_R16 override(1) must enable flag");
        const int pair_idx[2] = {512, 128};
        for (int r : {9, 12, 16}) {
            expect(p::metal_dense_a10_bf16_many_fits(30, 2048, pair_idx, 2, r),
                   "BF16_K8_R16=1 count=2 idx pair must fit rows=9,12,16");
        }
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 9)) == "16_k8",
               "BF16_K8_R16=1 rows=9 must pick 16_k8 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 12)) == "16_k8",
               "BF16_K8_R16=1 rows=12 must pick 16_k8 (sk=1)");
        p::metal_dense_a10_bf16_k8_r32_set_override(1);
        expect(p::metal_dense_a10_bf16_k8_r32_enabled(), "Apple10 BF16=1 + BF16_K8_R32=1 must enable");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 20)) == "16_k8",
               "BF16_K8_R32=1 rows=20 must pick 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 24)) == "16_k8",
               "BF16_K8_R32=1 rows=24 must pick 16_k8");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 32)) == "16_k8",
               "BF16_K8_R32=1 rows=32 must pick 16_k8");
        p::metal_dense_a10_bf16_k8_r32_set_override(0);
        expect(!p::metal_dense_a10_bf16_k8_r32_enabled(), "BF16_K8_R32=0 must disable");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 20)) == "16_k4",
               "BF16_K8_R32=0 BF16_K8_R16=1 rows=20 must pick 16_k4");
        p::metal_dense_a10_bf16_k8_r32_set_override(-1);
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 16)) == "16_k8",
               "BF16_K8_R16=1 rows=16 must pick 16_k8 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 640, 17)) == "16_k4",
               "BF16_K8_R16=1 rows=17 must stay 16_k4 (sk=1)");
        p::metal_dense_a10_bf16_k8_r16_set_override(-1);
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 2048, 4)) == "16_k4",
               "bf16 ple_value 2048 must pick 16_k4 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 2048, 10240, 1)) == "32_k4",
               "bf16 ple_key+ple_value 10240 must pick 32_k4 (sk=1)");
        expect(std::string_view(md::dense_a10_pick_label(30, 128, 128, 4)) == "16_k4",
               "bf16 ni=128 must fall back to 16_k4 (sk=1)");
    }
    p::metal_dense_a10_bf16_set_override(-1);
    if (bad == 0) std::printf("PASS bf16_policy (is_a10=%d)\n", int(is_a10));
    return bad;
}

int test_apple10_bf16_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const size_t scratch_before = md::dense_a10_scratch_allocated_bytes();
    p::metal_dense_a10_bf16_set_override(1);
    p::warm_dense_a10_pipelines();
    if (md::dense_a10_scratch_allocated_bytes() != scratch_before) {
        std::printf("FAIL bf16: warm_dense_a10_pipelines grew scratch %zu -> %zu\n",
                    scratch_before, md::dense_a10_scratch_allocated_bytes());
        ++bad;
    }

    auto make_bf16_weights = [&](int ni, int no, bool with_edge_vals) {
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> w(size_t(no) * size_t(ni));
        for (size_t i = 0; i < w.size(); ++i) {
            float v = dist(rng);
            if (with_edge_vals) {
                const size_t m = i % 97u;
                if (m == 0u) v = -70000.0f;       // clamp to -65504
                else if (m == 1u) v = 70000.0f;   // clamp to +65504
                else if (m == 2u) v = -65504.0f;  // exact half boundary
                else if (m == 3u) v = 65504.0f;   // exact half boundary
                else if (m == 4u) v = -0.0f;
            }
            w[i] = f32_to_bf16_rne_host(v);
        }
        return w;
    };

    auto ref_bf16_gemm = [&](const std::vector<uint16_t>& w, int ni, int no,
                             const std::vector<float>& x, int rows) {
        std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
        std::vector<float> xh(size_t(rows) * size_t(ni), 0.0f);
        for (size_t i = 0; i < xh.size(); ++i) {
            xh[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::clamp(x[i], -65504.0f, 65504.0f)));
        }
        for (int o = 0; o < no; ++o) {
            const uint16_t* wr = w.data() + size_t(o) * size_t(ni);
            for (int r = 0; r < rows; ++r) {
                const float* xr = xh.data() + size_t(r) * size_t(ni);
                double acc = 0.0;
                for (int k = 0; k < ni; ++k) {
                    acc += double(bf16_to_f32_clamped_h(wr[k])) * double(xr[k]);
                }
                y[size_t(r) * size_t(no) + size_t(o)] = float(acc);
            }
        }
        return y;
    };

    const int ni = 2048;
    const int row_set[] = {1, 4, 7, 8, 12, 16, 17, 24, 32};
    std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);
    std::vector<float> h_x(32ULL * size_t(ni));
    for (float& v : h_x) v = xdist(rng);
    Buffer d_x(h_x);

    // 1) count = 1: no = {128, 512, 2048, 8192}
    for (int no : {128, 512, 2048, 8192}) {
        const auto h_w = make_bf16_weights(ni, no, /*with_edge_vals=*/(no == 128));
        Buffer d_w(h_w.size() * sizeof(uint16_t));
        d_w.put(h_w.data(), h_w.size() * sizeof(uint16_t));
        Buffer d_y(32ULL * size_t(no) * sizeof(float));
        for (int rows : row_set) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            // Edge values (no==128) test ±70000 clamp to ±65504, exact ±65504, and -0.0f.
            void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
            if (!xh) {
                std::printf("FAIL bf16 count=1 no=%d rows=%d: to_half null\n", no, rows);
                ++bad;
                continue;
            }
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no) * sizeof(float), s));
            const bool ok = p::metal_dense_a10_mul_f16(30, d_w.ptr, xh, d_y.as(), ni, no, rows, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL bf16 count=1 no=%d rows=%d: mul_f16 returned false\n", no, rows);
                ++bad;
                continue;
            }
            const auto got = d_y.read<float>(size_t(rows) * size_t(no));
            const auto ref = ref_bf16_gemm(h_w, ni, no, h_x, rows);
            const ErrStat es = check_err(got, ref, 2e-3f);
            if (!es.ok) {
                std::printf("FAIL bf16 count=1 no=%d rows=%d: max_abs=%g rel=%g\n",
                            no, rows, es.max_abs, es.rel_err);
                ++bad;
            }
        }
    }

    // 1b) Explicit BF16_K8_R16=1 live parity (count=1 & count=2 poly_a10_ksg_coop_bf16_16_k8_d for rows=9, 12, 16)
    {
        p::metal_dense_a10_bf16_k8_r16_set_override(1);
        const auto h_w = make_bf16_weights(ni, 640, false);
        Buffer d_w(h_w.size() * sizeof(uint16_t));
        d_w.put(h_w.data(), h_w.size() * sizeof(uint16_t));
        Buffer d_y(16ULL * 640ULL * sizeof(float));
        const auto h_w0 = make_bf16_weights(ni, 512, false);
        const auto h_w1 = make_bf16_weights(ni, 128, false);
        Buffer d_w0(h_w0.size() * sizeof(uint16_t)), d_w1(h_w1.size() * sizeof(uint16_t));
        d_w0.put(h_w0.data(), h_w0.size() * sizeof(uint16_t));
        d_w1.put(h_w1.data(), h_w1.size() * sizeof(uint16_t));
        Buffer d_y0(16ULL * 512ULL * sizeof(float)), d_y1(16ULL * 128ULL * sizeof(float));
        const void* wps2[2] = {d_w0.ptr, d_w1.ptr};
        float* ys2[2] = {d_y0.as(), d_y1.as()};
        const int n_outs2[2] = {512, 128};
        for (int rows : {9, 12, 16}) {
            void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
            ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * 640ULL * sizeof(float), s));
            const bool ok = p::metal_dense_a10_mul_f16(30, d_w.ptr, xh, d_y.as(), ni, 640, rows, s);
            ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * 512ULL * sizeof(float), s));
            ck(g::memset_async(d_y1.ptr, 0xFF, size_t(rows) * 128ULL * sizeof(float), s));
            const bool ok2 = p::metal_dense_a10_mul_many_f16(30, wps2, xh, ys2, n_outs2, 2, ni, rows, s);
            ck(g::stream_synchronize(s));
            if (!ok || !ok2) {
                std::printf("FAIL bf16_k8_r16 rows=%d: ok=%d ok2=%d\n", rows, int(ok), int(ok2));
                ++bad;
                continue;
            }
            const auto got = d_y.read<float>(size_t(rows) * 640ULL);
            const auto ref = ref_bf16_gemm(h_w, ni, 640, h_x, rows);
            const ErrStat es = check_err(got, ref, 2e-3f);
            const ErrStat e0 = check_err(d_y0.read<float>(size_t(rows) * 512ULL),
                                         ref_bf16_gemm(h_w0, ni, 512, h_x, rows), 2e-3f);
            const ErrStat e1 = check_err(d_y1.read<float>(size_t(rows) * 128ULL),
                                         ref_bf16_gemm(h_w1, ni, 128, h_x, rows), 2e-3f);
            if (!es.ok || !e0.ok || !e1.ok) {
                std::printf("FAIL bf16_k8_r16 rows=%d: rel=%g rel0=%g rel1=%g\n",
                            rows, es.rel_err, e0.rel_err, e1.rel_err);
                ++bad;
            }
        }
        p::metal_dense_a10_bf16_k8_r16_set_override(-1);
    }

    // 1c) Explicit BF16_K8_R32=1 live parity (no={629,640,1024}, rows={16,17,20,24,32}, R32=0 parity at rows=16)
    if (p::metal_a10_max_decode_rows() >= 32) {
        p::metal_dense_a10_bf16_k8_r16_set_override(1);
        for (int no_b : {629, 640, 1024}) {
            const auto h_w = make_bf16_weights(ni, no_b, false);
            Buffer d_w(h_w.size() * sizeof(uint16_t));
            d_w.put(h_w.data(), h_w.size() * sizeof(uint16_t));
            Buffer d_y(32ULL * size_t(no_b) * sizeof(float));
            Buffer d_y0(32ULL * size_t(no_b) * sizeof(float));
            for (int rows : {16, 17, 20, 24, 32}) {
                void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
                ck(g::memset_async(d_y.ptr, 0xFF, size_t(rows) * size_t(no_b) * sizeof(float), s));
                p::metal_dense_a10_bf16_k8_r32_set_override(1);
                const bool ok = p::metal_dense_a10_mul_f16(30, d_w.ptr, xh, d_y.as(), ni, no_b, rows, s);
                bool ok0 = true;
                if (rows == 16) {
                    ck(g::memset_async(d_y0.ptr, 0xFF, size_t(rows) * size_t(no_b) * sizeof(float), s));
                    p::metal_dense_a10_bf16_k8_r32_set_override(0);
                    ok0 = p::metal_dense_a10_mul_f16(30, d_w.ptr, xh, d_y0.as(), ni, no_b, rows, s);
                }
                ck(g::stream_synchronize(s));
                if (!ok || !ok0) {
                    std::printf("FAIL bf16_k8_r32 no=%d rows=%d: ok=(%d,%d)\n", no_b, rows, int(ok), int(ok0));
                    ++bad;
                    continue;
                }
                const auto got = d_y.read<float>(size_t(rows) * size_t(no_b));
                if (rows == 16) {
                    const auto g0 = d_y0.read<float>(size_t(rows) * size_t(no_b));
                    if (std::memcmp(got.data(), g0.data(), got.size() * sizeof(float)) != 0) {
                        std::printf("FAIL bf16_k8_r32 no=%d rows=16: differs from R32=0\n", no_b);
                        ++bad;
                    }
                }
                const ErrStat es = check_err(got, ref_bf16_gemm(h_w, ni, no_b, h_x, rows), 2e-3f);
                if (!es.ok) {
                    std::printf("FAIL bf16_k8_r32 no=%d rows=%d: rel=%g\n", no_b, rows, es.rel_err);
                    ++bad;
                }
            }
        }
        p::metal_dense_a10_bf16_k8_r32_set_override(-1);
        p::metal_dense_a10_bf16_k8_r16_set_override(-1);
    }

    // 2) count = 2: (ple_key=8192, ple_value=2048) and (idx_q=512, idx_k=128)
    const int pairs[2][2] = {{8192, 2048}, {512, 128}};
    for (int pi = 0; pi < 2; ++pi) {
        const int n0 = pairs[pi][0], n1 = pairs[pi][1];
        const auto w0 = make_bf16_weights(ni, n0, false);
        const auto w1 = make_bf16_weights(ni, n1, false);
        Buffer dw0(w0.size() * sizeof(uint16_t)), dw1(w1.size() * sizeof(uint16_t));
        dw0.put(w0.data(), w0.size() * sizeof(uint16_t));
        dw1.put(w1.data(), w1.size() * sizeof(uint16_t));
        Buffer dy0(32ULL * size_t(n0) * sizeof(float)), dy1(32ULL * size_t(n1) * sizeof(float));
        const void* wps[2] = {dw0.ptr, dw1.ptr};
        float* ys[2] = {dy0.as(), dy1.as()};
        const int n_outs[2] = {n0, n1};
        for (int rows : row_set) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
            ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(n0) * sizeof(float), s));
            ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(n1) * sizeof(float), s));
            const bool ok = p::metal_dense_a10_mul_many_f16(30, wps, xh, ys, n_outs, 2, ni, rows, s);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("FAIL bf16 count=2 (%d+%d) rows=%d: mul_many_f16 returned false\n", n0, n1, rows);
                ++bad;
                continue;
            }
            const auto g0 = dy0.read<float>(size_t(rows) * size_t(n0));
            const auto g1 = dy1.read<float>(size_t(rows) * size_t(n1));
            const auto r0 = ref_bf16_gemm(w0, ni, n0, h_x, rows);
            const auto r1 = ref_bf16_gemm(w1, ni, n1, h_x, rows);
            const ErrStat e0 = check_err(g0, r0, 2e-3f);
            const ErrStat e1 = check_err(g1, r1, 2e-3f);
            if (!e0.ok || !e1.ok) {
                std::printf("FAIL bf16 count=2 (%d+%d) rows=%d: rel0=%g rel1=%g\n",
                            n0, n1, rows, e0.rel_err, e1.rel_err);
                ++bad;
            }
        }
    }

    // 3) Unaligned ws[0] (+2B) and ws[1] (+4B) must return false cleanly.
    {
        Buffer dw_ok(size_t(ni) * 128ULL * 2ULL);
        Buffer dw_un(size_t(ni) * 128ULL * 2ULL + 16ULL);
        Buffer dy0(8ULL * 128ULL * sizeof(float)), dy1(8ULL * 128ULL * sizeof(float));
        void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, 4, s, false);
        const uint8_t* bad_ptr2 = static_cast<const uint8_t*>(dw_un.ptr) + 2;
        if (p::metal_dense_a10_mul_f16(30, bad_ptr2, xh, dy0.as(), ni, 128, 4, s)) {
            std::printf("FAIL bf16: unaligned ws[0] (+2B) must return false\n");
            ++bad;
        }
        const void* wps_un[2] = {dw_ok.ptr, static_cast<const uint8_t*>(dw_un.ptr) + 4};
        float* ys_un[2] = {dy0.as(), dy1.as()};
        const int nos_un[2] = {128, 128};
        if (p::metal_dense_a10_mul_many_f16(30, wps_un, xh, ys_un, nos_un, 2, ni, 4, s)) {
            std::printf("FAIL bf16: unaligned ws[1] (+4B) must return false\n");
            ++bad;
        }
    }

    // 4) BF16 NaN propagation (must NOT silently clamp to -65504) & +/-Inf clamping to +/-65504.
    //    Also verify FAST_MATH=1 stays bit-identical (type=30 must force fast_math=false).
    {
        struct FastMathGuard {
            ~FastMathGuard() { p::metal_dense_a10_fast_math_set_override(-1); }
        } fm_guard;
        constexpr int kNi = 128, kNo = 16;
        std::vector<uint16_t> w_sp(size_t(kNo) * size_t(kNi), 0u);
        w_sp[0u * kNi + 0u] = 0x7F80u;  // +Inf
        w_sp[1u * kNi + 1u] = 0xFF80u;  // -Inf
        w_sp[2u * kNi + 2u] = 0x7FC0u;  // +qNaN
        w_sp[3u * kNi + 3u] = 0xFFC1u;  // -qNaN
        std::vector<float> x_sp(size_t(kNi), 0.0f);
        x_sp[0] = x_sp[1] = x_sp[2] = x_sp[3] = 1.0f;
        Buffer dw_sp(w_sp.size() * sizeof(uint16_t));
        dw_sp.put(w_sp.data(), w_sp.size() * sizeof(uint16_t));
        Buffer dx_sp(x_sp), dy_sp(size_t(kNo) * sizeof(float));
        std::vector<float> baseline_sp;
        for (int fm : {0, 1}) {
            p::metal_dense_a10_fast_math_set_override(fm);
            ck(g::memset_async(dy_sp.ptr, 0, size_t(kNo) * sizeof(float), s));
            void* xh_sp = p::metal_dense_a10_to_half(dx_sp.as(), kNi, 1, s, false);
            const bool ok = p::metal_dense_a10_mul_f16(30, dw_sp.ptr, xh_sp, dy_sp.as(), kNi, kNo, 1, s);
            ck(g::stream_synchronize(s));
            const auto got_sp = dy_sp.read<float>(kNo);
            if (!ok || std::fabs(got_sp[0] - 65504.0f) > 1.0f || std::fabs(got_sp[1] + 65504.0f) > 1.0f ||
                !std::isnan(got_sp[2]) || !std::isnan(got_sp[3]) || got_sp[4] != 0.0f) {
                std::printf("FAIL bf16 NaN/Inf (fm=%d): ok=%d g0=%g g1=%g g2=%g g3=%g g4=%g\n",
                            fm, int(ok), got_sp[0], got_sp[1], got_sp[2], got_sp[3], got_sp[4]);
                ++bad;
            }
            if (fm == 0) {
                baseline_sp = got_sp;
            } else if (std::memcmp(got_sp.data(), baseline_sp.data(), size_t(kNo) * sizeof(float)) != 0) {
                std::printf("FAIL bf16 NaN/Inf: FAST_MATH=1 output differs bitwise from FAST_MATH=0\n");
                ++bad;
            }
        }
    }

    // 5) Minimum ni=128 (rows={1,4,8}) and non-multiple-of-32 no={17, 129, 4097}.
    {
        const int ni_min = 128, no_min = 128;
        const auto w_min = make_bf16_weights(ni_min, no_min, false);
        Buffer dw_min(w_min.size() * sizeof(uint16_t));
        dw_min.put(w_min.data(), w_min.size() * sizeof(uint16_t));
        std::vector<float> x_min(8ULL * size_t(ni_min));
        for (float& v : x_min) v = xdist(rng);
        Buffer dx_min(x_min), dy_min(8ULL * size_t(no_min) * sizeof(float));
        for (int rows : {1, 4, 8}) {
            if (rows > p::metal_a10_max_decode_rows()) continue;
            void* xh = p::metal_dense_a10_to_half(dx_min.as(), ni_min, rows, s, false);
            ck(g::memset_async(dy_min.ptr, 0xFF, size_t(rows) * size_t(no_min) * sizeof(float), s));
            const bool ok = p::metal_dense_a10_mul_f16(30, dw_min.ptr, xh, dy_min.as(), ni_min, no_min, rows, s);
            ck(g::stream_synchronize(s));
            const auto got = dy_min.read<float>(size_t(rows) * size_t(no_min));
            const auto ref = ref_bf16_gemm(w_min, ni_min, no_min, x_min, rows);
            const ErrStat es = check_err(got, ref, 2e-3f);
            if (!ok || !es.ok) {
                std::printf("FAIL bf16 ni=128 rows=%d: ok=%d rel=%g\n", rows, int(ok), es.rel_err);
                ++bad;
            }
        }
        for (int no_odd : {17, 129, 4097}) {
            const auto w_odd = make_bf16_weights(ni, no_odd, false);
            Buffer dw_odd(w_odd.size() * sizeof(uint16_t));
            dw_odd.put(w_odd.data(), w_odd.size() * sizeof(uint16_t));
            Buffer dy_odd(16ULL * size_t(no_odd) * sizeof(float));
            for (int rows : {1, 8, 16}) {
                if (rows > p::metal_a10_max_decode_rows()) continue;
                void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
                ck(g::memset_async(dy_odd.ptr, 0xFF, size_t(rows) * size_t(no_odd) * sizeof(float), s));
                const bool ok = p::metal_dense_a10_mul_f16(30, dw_odd.ptr, xh, dy_odd.as(), ni, no_odd, rows, s);
                ck(g::stream_synchronize(s));
                const auto got = dy_odd.read<float>(size_t(rows) * size_t(no_odd));
                const auto ref = ref_bf16_gemm(w_odd, ni, no_odd, h_x, rows);
                const ErrStat es = check_err(got, ref, 2e-3f);
                if (!ok || !es.ok) {
                    std::printf("FAIL bf16 odd no=%d rows=%d: ok=%d rel=%g\n", no_odd, rows, int(ok), es.rel_err);
                    ++bad;
                }
            }
        }
    }

    // 6) ParallelScope concurrent Q8_0 (sk=2/4) + BF16 (sk=1) over shared xh.
    for (int q_ni : {4096, 8192}) {
        const int rows = 8, q_no = 2048, iq_no = 512, ik_no = 128;
        if (rows > p::metal_a10_max_decode_rows()) continue;
        std::vector<float> x_p(size_t(rows) * size_t(q_ni));
        for (float& v : x_p) v = xdist(rng);
        Buffer dx_p(x_p);
        auto w_q8 = make_quant_weights(8, q_ni, q_no, rng);
        auto w_iq = make_bf16_weights(q_ni, iq_no, false);
        auto w_ik = make_bf16_weights(q_ni, ik_no, false);
        Buffer dw_q8(w_q8.size()), dw_iq(w_iq.size() * 2u), dw_ik(w_ik.size() * 2u);
        dw_q8.put(w_q8.data(), w_q8.size());
        dw_iq.put(w_iq.data(), w_iq.size() * 2u);
        dw_ik.put(w_ik.data(), w_ik.size() * 2u);
        Buffer dy_q8(size_t(rows) * size_t(q_no) * 4u);
        Buffer dy_iq(size_t(rows) * size_t(iq_no) * 4u);
        Buffer dy_ik(size_t(rows) * size_t(ik_no) * 4u);
        ck(g::memset_async(dy_q8.ptr, 0xFF, size_t(rows) * size_t(q_no) * 4u, s));
        ck(g::memset_async(dy_iq.ptr, 0xFF, size_t(rows) * size_t(iq_no) * 4u, s));
        ck(g::memset_async(dy_ik.ptr, 0xFF, size_t(rows) * size_t(ik_no) * 4u, s));
        void* xh_p = p::metal_dense_a10_to_half(dx_p.as(), q_ni, rows, s, false);
        const void* wps_b[2] = {dw_iq.ptr, dw_ik.ptr};
        float* ys_b[2] = {dy_iq.as(), dy_ik.as()};
        const int nos_b[2] = {iq_no, ik_no};
        bool ok_q = false, ok_b = false;
        {
            g::metal::ParallelScope par(s, true);
            ok_q = p::metal_dense_a10_mul_f16(8, dw_q8.ptr, xh_p, dy_q8.as(), q_ni, q_no, rows, s);
            ok_b = p::metal_dense_a10_mul_many_f16(30, wps_b, xh_p, ys_b, nos_b, 2, q_ni, rows, s);
        }
        ck(g::stream_synchronize(s));
        const auto es_q = check_err(dy_q8.read<float>(size_t(rows) * size_t(q_no)),
                                    ref_gemm_f32(8, w_q8.data(), q_ni, q_no, x_p.data(), rows), 2e-3f);
        const auto es_iq = check_err(dy_iq.read<float>(size_t(rows) * size_t(iq_no)),
                                     ref_bf16_gemm(w_iq, q_ni, iq_no, x_p, rows), 2e-3f);
        const auto es_ik = check_err(dy_ik.read<float>(size_t(rows) * size_t(ik_no)),
                                     ref_bf16_gemm(w_ik, q_ni, ik_no, x_p, rows), 2e-3f);
        if (!ok_q || !ok_b || !es_q.ok || !es_iq.ok || !es_ik.ok || !md::dense_a10_tile_arrive_all_zero()) {
            std::printf("FAIL bf16 ParallelScope q_ni=%d: ok=(%d,%d) rel=(%g,%g,%g) arr0=%d\n",
                        q_ni, int(ok_q), int(ok_b), es_q.rel_err, es_iq.rel_err, es_ik.rel_err,
                        int(md::dense_a10_tile_arrive_all_zero()));
            ++bad;
        }
    }

    // 7) BF16 Metal ICB graph capture & 3x bitwise replay.
    {
        const int rows = 8, n0 = 512, n1 = 128;
        const auto w0 = make_bf16_weights(ni, n0, false);
        const auto w1 = make_bf16_weights(ni, n1, false);
        Buffer dw0(w0.size() * 2u), dw1(w1.size() * 2u);
        dw0.put(w0.data(), w0.size() * 2u);
        dw1.put(w1.data(), w1.size() * 2u);
        Buffer dy0(size_t(rows) * size_t(n0) * 4u), dy1(size_t(rows) * size_t(n1) * 4u);
        const void* wps[2] = {dw0.ptr, dw1.ptr};
        float* ys[2] = {dy0.as(), dy1.as()};
        const int nos[2] = {n0, n1};
        auto run_seq = [&]() -> bool {
            void* xh = p::metal_dense_a10_to_half(d_x.as(), ni, rows, s, false);
            return xh && p::metal_dense_a10_mul_many_f16(30, wps, xh, ys, nos, 2, ni, rows, s);
        };
        ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(n0) * 4u, s));
        ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(n1) * 4u, s));
        const bool e_ok = run_seq();
        ck(g::stream_synchronize(s));
        const auto ref0 = dy0.read<float>(size_t(rows) * size_t(n0));
        const auto ref1 = dy1.read<float>(size_t(rows) * size_t(n1));

        ck(g::begin_capture(s));
        const bool cap_ok = run_seq();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        if (!e_ok || !cap_ok) {
            g::graph_destroy(gr);
            std::printf("FAIL bf16 ICB graph: e_ok=%d cap_ok=%d\n", int(e_ok), int(cap_ok));
            ++bad;
        } else {
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            for (int rep = 0; rep < 3; ++rep) {
                ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(n0) * 4u, s));
                ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(n1) * 4u, s));
                ck(g::graph_launch(ex, s));
                ck(g::stream_synchronize(s));
                const auto g0 = dy0.read<float>(size_t(rows) * size_t(n0));
                const auto g1 = dy1.read<float>(size_t(rows) * size_t(n1));
                if (std::memcmp(g0.data(), ref0.data(), g0.size() * 4u) != 0 ||
                    std::memcmp(g1.data(), ref1.data(), g1.size() * 4u) != 0 ||
                    !md::dense_a10_tile_arrive_all_zero()) {
                    std::printf("FAIL bf16 ICB graph rep=%d: mismatch or non-zero tile_arrive\n", rep);
                    ++bad;
                }
            }
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);
        }
    }

    if (!md::dense_a10_tile_arrive_all_zero()) {
        std::printf("FAIL bf16: tile_arrive must remain all zero (sk=1 only)\n");
        ++bad;
    }

    const int max_rows = p::metal_a10_max_decode_rows();
    p::metal_dense_a10_bf16_set_override(-1);
    if (bad == 0) {
        std::printf("PASS poly_a10_ksg_coop_bf16 parity (ni={128,2048}, no={17,128,129,512,2048,4097,8192}, "
                    "count=1/2, rows=1..%d, NaN/Inf, unaligned ws[0]/ws[1], ParallelScope Q8+BF16, ICB 3x, 0 scratch growth)\n",
                    max_rows);
    }
    return bad;
}

int test_apple10_tm32_large_parity(g::Stream s, std::mt19937& rng) {
    if (p::metal_a10_max_decode_rows() < 32) {
        std::printf("SKIP Apple10 TM32_LARGE parity (max_decode_rows=%d < 32)\n", p::metal_a10_max_decode_rows());
        return 0;
    }
    int bad = 0;
    constexpr int ni = 2048;
    const auto x_all = values(32ULL * size_t(ni), 0.75f);
    Buffer dx(x_all);

    p::metal_dense_a10_tm32_set_override(0);
    p::metal_dense_a10_tm32_large_set_override(1);
    p::warm_dense_a10_pipelines();

    // 1) Multi-matrix Q8_0 (8192+512+512 = 9216, Qwen4 attn_q+k+v) + TN32_HOIST=1/FAST_MATH=1 + non-mult-32 n_outs
    for (int mode = 0; mode < 3; ++mode) {
        const bool is_odd = (mode == 2);
        const int nos[3] = {8192, is_odd ? 500 : 512, is_odd ? 500 : 512};
        const bool use_hoist = (mode == 1);
        const bool use_fm = (mode == 1);
        p::metal_dense_a10_tn32_hoist_set_override(use_hoist ? 1 : 0);
        p::metal_dense_a10_fast_math_set_override(use_fm ? 1 : 0);
        if (use_hoist || use_fm) p::warm_dense_a10_pipelines();

        auto w0 = make_quant_weights(8, ni, nos[0], rng);
        auto w1 = make_quant_weights(8, ni, nos[1], rng);
        auto w2 = make_quant_weights(8, ni, nos[2], rng);
        Buffer dw0(w0.size()), dw1(w1.size()), dw2(w2.size());
        dw0.put(w0.data(), w0.size());
        dw1.put(w1.data(), w1.size());
        dw2.put(w2.data(), w2.size());
        Buffer dy0(32ULL * nos[0] * 4ULL), dy1(32ULL * nos[1] * 4ULL), dy2(32ULL * nos[2] * 4ULL);
        Buffer dr0(32ULL * nos[0] * 4ULL), dr1(32ULL * nos[1] * 4ULL), dr2(32ULL * nos[2] * 4ULL);
        const void* ws[3] = {dw0.ptr, dw1.ptr, dw2.ptr};
        float* ys[3] = {dy0.as(), dy1.as(), dy2.as()};
        float* rs[3] = {dr0.as(), dr1.as(), dr2.as()};

        const std::vector<int> row_list = (mode == 0) ? std::vector<int>{16, 17, 20, 24, 32}
                                                      : std::vector<int>{17, 20, 32};
        for (int rows : row_list) {
            void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
            ck(g::memset_async(dr0.ptr, 0xFF, size_t(rows) * nos[0] * 4ULL, s));
            ck(g::memset_async(dr1.ptr, 0xFF, size_t(rows) * nos[1] * 4ULL, s));
            ck(g::memset_async(dr2.ptr, 0xFF, size_t(rows) * nos[2] * 4ULL, s));
            ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * nos[0] * 4ULL, s));
            ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * nos[1] * 4ULL, s));
            ck(g::memset_async(dy2.ptr, 0xFF, size_t(rows) * nos[2] * 4ULL, s));
            p::metal_dense_a10_tm32_large_set_override(0);
            const bool ok0 = p::metal_dense_a10_mul_many_f16(8, ws, xh, rs, nos, 3, ni, rows, s);
            p::metal_dense_a10_tm32_large_set_override(1);
            const bool ok1 = p::metal_dense_a10_mul_many_f16(8, ws, xh, ys, nos, 3, ni, rows, s);
            ck(g::stream_synchronize(s));
            if (!ok0 || !ok1) {
                std::printf("FAIL tm32_large mode=%d rows=%d: ok=(%d,%d)\n", mode, rows, int(ok0), int(ok1));
                ++bad;
                continue;
            }
            const auto ref0 = ref_gemm_f32(8, w0.data(), ni, nos[0], x_all.data(), rows);
            const auto ref1 = ref_gemm_f32(8, w1.data(), ni, nos[1], x_all.data(), rows);
            const auto ref2 = ref_gemm_f32(8, w2.data(), ni, nos[2], x_all.data(), rows);
            const auto g0 = dy0.read<float>(size_t(rows) * nos[0]);
            const auto g1 = dy1.read<float>(size_t(rows) * nos[1]);
            const auto g2 = dy2.read<float>(size_t(rows) * nos[2]);
            if (rows == 16) {
                const auto b0 = dr0.read<float>(size_t(rows) * nos[0]);
                const auto b1 = dr1.read<float>(size_t(rows) * nos[1]);
                const auto b2 = dr2.read<float>(size_t(rows) * nos[2]);
                if (std::memcmp(g0.data(), b0.data(), g0.size() * 4ULL) != 0 ||
                    std::memcmp(g1.data(), b1.data(), g1.size() * 4ULL) != 0 ||
                    std::memcmp(g2.data(), b2.data(), g2.size() * 4ULL) != 0) {
                    std::printf("FAIL tm32_large mode=%d rows=16: output changed vs TM32_LARGE=0\n", mode);
                    ++bad;
                }
            }
            const auto e0 = check_err(g0, ref0);
            const auto e1 = check_err(g1, ref1);
            const auto e2 = check_err(g2, ref2);
            if (!e0.ok || !e1.ok || !e2.ok) {
                std::printf("FAIL tm32_large mode=%d rows=%d: rel=(%g,%g,%g)\n",
                            mode, rows, e0.rel_err, e1.rel_err, e2.rel_err);
                ++bad;
            }
        }
    }

    // 2) Exact boundary: total_no=8192, ni=1024
    {
        constexpr int ni_b = 1024, no_b = 8192;
        p::metal_dense_a10_tn32_hoist_set_override(0);
        p::metal_dense_a10_fast_math_set_override(0);
        auto w_b = make_quant_weights(8, ni_b, no_b, rng);
        Buffer dw_b(w_b.size());
        dw_b.put(w_b.data(), w_b.size());
        auto x_b = values(32ULL * size_t(ni_b), 0.75f);
        Buffer dx_b(x_b);
        Buffer dy_b(32ULL * size_t(no_b) * 4ULL), dr_b(32ULL * size_t(no_b) * 4ULL);
        for (int rows : {16, 17, 20, 32}) {
            void* xh = p::metal_dense_a10_to_half(dx_b.as(), ni_b, rows, s, false);
            ck(g::memset_async(dr_b.ptr, 0xFF, size_t(rows) * size_t(no_b) * 4ULL, s));
            ck(g::memset_async(dy_b.ptr, 0xFF, size_t(rows) * size_t(no_b) * 4ULL, s));
            p::metal_dense_a10_tm32_large_set_override(0);
            const bool ok0 = p::metal_dense_a10_mul_f16(8, dw_b.ptr, xh, dr_b.as(), ni_b, no_b, rows, s);
            p::metal_dense_a10_tm32_large_set_override(1);
            const bool ok1 = p::metal_dense_a10_mul_f16(8, dw_b.ptr, xh, dy_b.as(), ni_b, no_b, rows, s);
            ck(g::stream_synchronize(s));
            if (!ok0 || !ok1) {
                std::printf("FAIL tm32_large boundary 1024x8192 rows=%d: ok=(%d,%d)\n", rows, int(ok0), int(ok1));
                ++bad;
                continue;
            }
            const auto g = dy_b.read<float>(size_t(rows) * size_t(no_b));
            if (rows == 16) {
                const auto b = dr_b.read<float>(size_t(rows) * size_t(no_b));
                if (std::memcmp(g.data(), b.data(), g.size() * 4ULL) != 0) {
                    std::printf("FAIL tm32_large boundary 1024x8192 rows=16: changed vs TM32_LARGE=0\n");
                    ++bad;
                }
            }
            const auto er = check_err(g, ref_gemm_f32(8, w_b.data(), ni_b, no_b, x_b.data(), rows));
            if (!er.ok) {
                std::printf("FAIL tm32_large boundary 1024x8192 rows=%d: rel=%g\n", rows, er.rel_err);
                ++bad;
            }
        }
    }

    p::metal_dense_a10_fast_math_set_override(-1);
    p::metal_dense_a10_tn32_hoist_set_override(-1);
    p::metal_dense_a10_tm32_large_set_override(-1);
    p::metal_dense_a10_tm32_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 TM32_LARGE Q8_0 parity (9216 qkv, hoist+fm, odd n_outs, 1024x8192 boundary, rows=16..32)\n");
    }
    return bad;
}

int test_planar_q6k_tm32_ft1(g::Stream s, bool is_a10, std::mt19937& rng) {
    int bad = 0;
    p::metal_planar_q6k_tm32_ft1_set_override(-1);
    const char* env = std::getenv("STRATA_METAL_PLANAR_Q6K_TM32_FT1");
    const bool env_on = env && std::string_view(env) == "1";
    if (md::planar_q6k_tm32_ft1_flag_on() != env_on ||
        p::metal_planar_q6k_tm32_ft1_enabled() != (is_a10 && env_on)) {
        std::printf("FAIL planar_q6k_tm32_ft1: default mismatch (flag=%d en=%d is_a10=%d)\n",
                    int(md::planar_q6k_tm32_ft1_flag_on()), int(p::metal_planar_q6k_tm32_ft1_enabled()), int(is_a10));
        ++bad;
    }
    p::metal_planar_q6k_tm32_ft1_set_override(0);
    if (md::planar_q6k_tm32_ft1_flag_on() || p::metal_planar_q6k_tm32_ft1_enabled()) {
        std::printf("FAIL planar_q6k_tm32_ft1: override(0) failed\n");
        ++bad;
    }
    p::metal_planar_q6k_tm32_ft1_set_override(1);
    if (!md::planar_q6k_tm32_ft1_flag_on() || p::metal_planar_q6k_tm32_ft1_enabled() != is_a10) {
        std::printf("FAIL planar_q6k_tm32_ft1: override(1) mismatch (flag=%d en=%d is_a10=%d)\n",
                    int(md::planar_q6k_tm32_ft1_flag_on()), int(p::metal_planar_q6k_tm32_ft1_enabled()), int(is_a10));
        ++bad;
    }
    p::metal_planar_q6k_tm32_ft1_set_override(-1);

    if (!is_a10) {
        std::string err;
        if (!p::metal_detail::verify_planar_pack_a10_pipelines_compile(&err)) {
            std::printf("FAIL verify_planar_pack_a10_pipelines_compile: %s\n", err.c_str());
            ++bad;
        } else if (bad == 0) {
            std::printf("PASS planar_q6k_tm32_ft1 policy + poly_repack_a10 compile check (%s)\n",
                        err.empty() ? "all 21 kernels safe+fast" : err.c_str());
        }
        return bad;
    }

    struct Ft1Case { int ni; int no; bool fast_math; };
    const Ft1Case cases[] = {
        {2048, 256, false},
        {2048, 260, false},
        {2048, 260, true},
        {2048, 258, false},  // non-mult-4 fallback
        {256,  16,  false},  // nb==1 do_n0/do_n1
        {256,  20,  false},  // nb==1 + rpk_q6_row_setup tail
        {256,  24,  false},  // nb==1 + rpk_q6_row_setup tail
        {256,  256, false},  // nb==1 full
    };

    for (const auto& tc : cases) {
        const auto x_all = values(32ULL * size_t(tc.ni), 0.75f);
        std::vector<uint16_t> x_u16(x_all.size());
        std::vector<float> x_f16r(x_all.size());
        for (size_t i = 0; i < x_all.size(); ++i) {
            x_u16[i] = ggml_fp32_to_fp16(x_all[i]);
            x_f16r[i] = ggml_fp16_to_fp32(x_u16[i]);
        }
        Buffer dx_h(x_u16.size() * sizeof(uint16_t));
        dx_h.put(x_u16.data(), x_u16.size() * sizeof(uint16_t));
        auto w_raw = make_quant_weights(14, tc.ni, tc.no, rng);
        Buffer dw_n8(w_raw.size());
        dw_n8.put(w_raw.data(), w_raw.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, tc.ni, tc.no, s);
        ck(g::stream_synchronize(s));
        Buffer dy0(32ULL * size_t(tc.no) * sizeof(float));
        Buffer dy1(32ULL * size_t(tc.no) * sizeof(float));

        const std::vector<int> row_list = (tc.ni == 2048 && tc.no == 256)
                                              ? std::vector<int>{16, 17, 20, 24, 32}
                                              : std::vector<int>{17, 20, 24, 32};
        for (int rows : row_list) {
            ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(tc.no) * sizeof(float), s));
            ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(tc.no) * sizeof(float), s));
            p::metal_planar_q6k_tm32_ft1_set_override(0);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, dy0.as(), tc.ni, tc.no, rows, s, tc.fast_math);
            p::metal_planar_q6k_tm32_ft1_set_override(1);
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, dy1.as(), tc.ni, tc.no, rows, s, tc.fast_math);
            ck(g::stream_synchronize(s));
            const auto ref = ref_gemm_f32(14, w_raw.data(), tc.ni, tc.no, x_f16r.data(), rows);
            const auto g0 = dy0.read<float>(size_t(rows) * size_t(tc.no));
            const auto g1 = dy1.read<float>(size_t(rows) * size_t(tc.no));
            const auto er = check_err(g1, ref);
            const auto ed = check_err(g1, g0, 1e-4f);
            if (!er.ok || !ed.ok) {
                std::printf("FAIL planar_q6k_tm32_ft1 ni=%d no=%d fm=%d rows=%d: ref_rel=%g ft1_vs_ft0=%g\n",
                            tc.ni, tc.no, int(tc.fast_math), rows, er.rel_err, ed.rel_err);
                ++bad;
            }
            if ((tc.no == 258 || rows == 16) &&
                std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) != 0) {
                std::printf("FAIL planar_q6k_tm32_ft1 ni=%d no=%d rows=%d: must fall back identically\n",
                            tc.ni, tc.no, rows);
                ++bad;
            }
        }
    }

    // Unaligned y_f32 (+4B) and is_indexed=true fallbacks must stay bitwise identical to FT1=0.
    {
        constexpr int ni = 2048, no = 256, rows = 20;
        const auto x_all = values(size_t(rows) * size_t(ni), 0.75f);
        std::vector<uint16_t> x_u16(x_all.size());
        for (size_t i = 0; i < x_all.size(); ++i) x_u16[i] = ggml_fp32_to_fp16(x_all[i]);
        Buffer dx_h(x_u16.size() * sizeof(uint16_t));
        dx_h.put(x_u16.data(), x_u16.size() * sizeof(uint16_t));
        auto w_raw = make_quant_weights(14, ni, no, rng);
        Buffer dw_n8(w_raw.size());
        dw_n8.put(w_raw.data(), w_raw.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no, s);
        ck(g::stream_synchronize(s));

        const size_t y_el = size_t(rows) * size_t(no);
        Buffer dy0_big((y_el + 4ULL) * sizeof(float));
        Buffer dy1_big((y_el + 4ULL) * sizeof(float));
        float* y0_un = dy0_big.as() + 1;
        float* y1_un = dy1_big.as() + 1;
        ck(g::memset_async(dy0_big.ptr, 0xFF, (y_el + 4ULL) * sizeof(float), s));
        ck(g::memset_async(dy1_big.ptr, 0xFF, (y_el + 4ULL) * sizeof(float), s));
        p::metal_planar_q6k_tm32_ft1_set_override(0);
        p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y0_un, ni, no, rows, s, false);
        p::metal_planar_q6k_tm32_ft1_set_override(1);
        p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx_h.ptr, y1_un, ni, no, rows, s, false);
        ck(g::stream_synchronize(s));
        auto u0 = dy0_big.read<float>(y_el + 4ULL);
        auto u1 = dy1_big.read<float>(y_el + 4ULL);
        if (std::memcmp(u0.data() + 1, u1.data() + 1, y_el * sizeof(float)) != 0) {
            std::printf("FAIL planar_q6k_tm32_ft1 unaligned y_f32: must fall back identically\n");
            ++bad;
        }

        std::vector<int32_t> rids(static_cast<size_t>(no));
        for (int i = 0; i < no; ++i) rids[size_t(i)] = (i * 13 + 5) % no;
        Buffer d_rids(rids.size() * sizeof(int32_t));
        d_rids.put(rids.data(), rids.size() * sizeof(int32_t));
        ck(g::memset_async(dy0_big.ptr, 0xFF, y_el * sizeof(float), s));
        ck(g::memset_async(dy1_big.ptr, 0xFF, y_el * sizeof(float), s));
        p::metal_planar_q6k_tm32_ft1_set_override(0);
        p::planar_q6_n8_gemm_f16_indexed(dw_n8.ptr, d_rids.as<int32_t>(), no, no, dx_h.ptr, dy0_big.as(), ni, rows, s, false);
        p::metal_planar_q6k_tm32_ft1_set_override(1);
        p::planar_q6_n8_gemm_f16_indexed(dw_n8.ptr, d_rids.as<int32_t>(), no, no, dx_h.ptr, dy1_big.as(), ni, rows, s, false);
        ck(g::stream_synchronize(s));
        auto i0 = dy0_big.read<float>(y_el);
        auto i1 = dy1_big.read<float>(y_el);
        if (std::memcmp(i0.data(), i1.data(), y_el * sizeof(float)) != 0) {
            std::printf("FAIL planar_q6k_tm32_ft1 is_indexed=true: must fall back identically\n");
            ++bad;
        }
    }

    p::metal_planar_q6k_tm32_ft1_set_override(-1);
    if (bad == 0) {
        std::printf("PASS Apple10 planar_q6k_tm32_ft1 parity (ni=256/2048, no=16/20/24/256/258/260, fm, unaligned/idx/r16 fallbacks)\n");
    }
    return bad;
}

int test_apple9_dense_simt_k8_standalone(g::Stream s) {
    int bad = 0;
    if (p::metal_dense_simt_k8_standalone_enabled() || md::dense_simt_k8_scratch_allocated_bytes() != 0) {
        std::printf("FAIL apple9_simt_k8: default OFF check failed (enabled=%d scratch=%zu)\n",
                    int(p::metal_dense_simt_k8_standalone_enabled()),
                    md::dense_simt_k8_scratch_allocated_bytes());
        return 1;
    }
    if (md::hw_topo().gpu_gen < 16) {
        p::metal_dense_a10_simt_k8_set_override(1);
        if (p::metal_dense_simt_k8_standalone_enabled()) {
            std::printf("FAIL pre-apple9: standalone simt_k8 enabled on gpu_gen=%d\n", md::hw_topo().gpu_gen);
            ++bad;
        }
        p::metal_dense_a10_simt_k8_set_override(-1);
        return bad;
    }

    p::metal_dense_a10_simt_k8_set_override(1);
    if (p::metal_dense_a10_enabled() || p::metal_dense_a10_simt_k8_enabled() ||
        !p::metal_dense_simt_k8_standalone_enabled()) {
        std::printf("FAIL apple9_simt_k8: gate mismatch (a10=%d a10_simt=%d standalone=%d)\n",
                    int(p::metal_dense_a10_enabled()), int(p::metal_dense_a10_simt_k8_enabled()),
                    int(p::metal_dense_simt_k8_standalone_enabled()));
        p::metal_dense_a10_simt_k8_set_override(-1);
        return 1;
    }

    p::warm_dense_a10_pipelines();
    constexpr size_t kWantSimtScratch = (512ULL + 256ULL) * 1024ULL;
    if (md::dense_a10_scratch_allocated_bytes() != 0 ||
        md::dense_simt_k8_scratch_allocated_bytes() != kWantSimtScratch) {
        std::printf("FAIL apple9_simt_k8: scratch mismatch (a10=%zu simt=%zu want=%zu)\n",
                    md::dense_a10_scratch_allocated_bytes(),
                    md::dense_simt_k8_scratch_allocated_bytes(), kWantSimtScratch);
        ++bad;
    }

    std::mt19937 rng(91042u);
    constexpr int ni = 2048;
    constexpr int no0 = 1024;
    constexpr int no1 = 512;
    auto w0_raw = make_quant_weights(8, ni, no0, rng);
    auto w1_raw = make_quant_weights(8, ni, no1, rng);
    Buffer dw0_raw(w0_raw.size()), dw0_k8(w0_raw.size()), dw1_k8(w1_raw.size());
    dw0_raw.put(w0_raw.data(), w0_raw.size());
    dw0_k8.put(w0_raw.data(), w0_raw.size());
    dw1_k8.put(w1_raw.data(), w1_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(dw0_k8.ptr, ni, no0, s);
    p::repack_q8_0_to_k8_inplace_gpu(dw1_k8.ptr, ni, no1, s);
    ck(g::stream_synchronize(s));

    p::metal_planar_pack_register(dw0_k8.ptr, w0_raw.size(), p::PlanarPackFormat::Q8_0_K8, ni, no0);
    p::metal_planar_pack_register(dw1_k8.ptr, w1_raw.size(), p::PlanarPackFormat::Q8_0_K8, ni, no1);

    // Fits checks: registered K8 fits for rows 1..8, unregistered raw / rows=9 / wrong type rejected.
    const void* ws_ok[2] = {dw0_k8.ptr, dw1_k8.ptr};
    const void* ws_mix[2] = {dw0_k8.ptr, dw0_raw.ptr};
    const int n_outs[2] = {no0, no1};
    if (!p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, 4) ||
        p::metal_dense_simt_k8_fits(8, dw0_raw.ptr, ni, no0, 4) ||
        p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, 9) ||
        p::metal_dense_simt_k8_fits(14, dw0_k8.ptr, ni, no0, 4) ||
        !p::metal_dense_simt_k8_many_fits(8, ws_ok, ni, n_outs, 2, 8) ||
        p::metal_dense_simt_k8_many_fits(8, ws_mix, ni, n_outs, 2, 4) ||
        p::metal_dense_simt_k8_many_fits(8, ws_ok, ni, n_outs, 2, 9)) {
        std::printf("FAIL apple9_simt_k8: fits/many_fits policy check failed\n");
        ++bad;
    }

    auto x_all = values(size_t(8) * size_t(ni), 0.75f);
    Buffer dx(x_all);
    Buffer dy0(size_t(8) * size_t(no0) * sizeof(float));
    Buffer dy1(size_t(8) * size_t(no1) * sizeof(float));

    for (int rows : {1, 4, 8}) {
        void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
        if (!xh) {
            std::printf("FAIL apple9_simt_k8: to_half returned nullptr (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        // Single-matrix mul_f16 on registered TileQ8_0_K8
        ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
        if (!p::metal_dense_a10_mul_f16(8, dw0_k8.ptr, xh, dy0.as(), ni, no0, rows, s)) {
            std::printf("FAIL apple9_simt_k8: mul_f16 failed (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto ref0 = ref_gemm_f32(8, w0_raw.data(), ni, no0, x_all.data(), rows);
        auto st0 = check_err(dy0.read(ref0.size()), ref0);
        if (!st0.ok) {
            std::printf("FAIL apple9_simt_k8 mul_f16(rows=%d): max_abs=%g rel_err=%.3e\n",
                        rows, st0.max_abs, st0.rel_err);
            ++bad;
        }

        // Multi-matrix mul_many_f16 on two registered TileQ8_0_K8 matrices
        ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
        ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
        float* ys[2] = {dy0.as(), dy1.as()};
        if (!p::metal_dense_a10_mul_many_f16(8, ws_ok, xh, ys, n_outs, 2, ni, rows, s)) {
            std::printf("FAIL apple9_simt_k8: mul_many_f16 failed (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto ref1 = ref_gemm_f32(8, w1_raw.data(), ni, no1, x_all.data(), rows);
        auto st0m = check_err(dy0.read(ref0.size()), ref0);
        auto st1m = check_err(dy1.read(ref1.size()), ref1);
        if (!st0m.ok || !st1m.ok) {
            std::printf("FAIL apple9_simt_k8 mul_many_f16(rows=%d): rel0=%.3e rel1=%.3e\n",
                        rows, st0m.rel_err, st1m.rel_err);
            ++bad;
        }

        // Safe rejection on unregistered raw Q8_0 and mixed K8/raw
        if (p::metal_dense_a10_mul_f16(8, dw0_raw.ptr, xh, dy0.as(), ni, no0, rows, s) ||
            p::metal_dense_a10_mul_many_f16(8, ws_mix, xh, ys, n_outs, 2, ni, rows, s)) {
            std::printf("FAIL apple9_simt_k8: raw/mixed Q8_0 was not safely rejected (rows=%d)\n", rows);
            ++bad;
        }
    }

    // SwiGLU->half helper also works on standalone scratch for rows <= 8 and rejects rows == 9.
    {
        auto g_vec = values(size_t(4) * size_t(ni), 1.0f);
        auto u_vec = values(size_t(4) * size_t(ni), 0.5f);
        Buffer dg(g_vec), du(u_vec);
        void* xh_sh = p::metal_dense_a10_swiglu_to_half(dg.as(), du.as(), ni, 4, 0.0f, s);
        if (!xh_sh || p::metal_dense_a10_swiglu_to_half(dg.as(), du.as(), ni, 9, 0.0f, s) != nullptr ||
            p::metal_dense_a10_to_half(dx.as(), ni, 9, s, false) != nullptr) {
            std::printf("FAIL apple9_simt_k8: swiglu_to_half/rows=9 gate failed\n");
            ++bad;
        }
        ck(g::stream_synchronize(s));
    }

    p::metal_planar_pack_unregister_range(dw0_k8.ptr, w0_raw.size());
    p::metal_planar_pack_unregister_range(dw1_k8.ptr, w1_raw.size());
    p::metal_dense_a10_simt_k8_set_override(-1);

    if (p::metal_dense_simt_k8_standalone_enabled()) {
        std::printf("FAIL apple9_simt_k8: remained enabled after override reset\n");
        ++bad;
    }
    if (bad == 0) {
        std::printf("PASS Apple9+ standalone dense_simt_k8 end-to-end (rows=1/4/8, single+many, safe raw reject, 0 A10 scratch)\n");
    }
    return bad;
}

int test_a10_small_n_policy_and_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL a10_small_n: %s\n", msg);
            ++bad;
        }
    };

    // Pure string parser clamping checks (valid 0..3, invalid/negative -> 0, >3 -> 3).
    expect(md::parse_a10_small_n_str(nullptr) == 0, "null -> 0");
    expect(md::parse_a10_small_n_str("") == 0, "empty -> 0");
    expect(md::parse_a10_small_n_str("abc") == 0, "non-numeric -> 0");
    expect(md::parse_a10_small_n_str("1x") == 0, "trailing junk -> 0");
    expect(md::parse_a10_small_n_str("-1") == 0, "negative -> 0");
    expect(md::parse_a10_small_n_str("0") == 0, "0 -> 0");
    expect(md::parse_a10_small_n_str("1") == 1, "1 -> 1");
    expect(md::parse_a10_small_n_str("2") == 2, "2 -> 2");
    expect(md::parse_a10_small_n_str("3") == 3, "3 -> 3");
    expect(md::parse_a10_small_n_str("4") == 3, "4 -> clamped 3");
    expect(md::parse_a10_small_n_str("99") == 3, "99 -> clamped 3");

    if (!is_a10) {
        // Law A9M4-L02: non-Apple10 / gpu_gen < 17 MUST fail closed to 0 even when override=1..3.
        for (int ov : {0, 1, 2, 3, 7}) {
            p::metal_a10_small_n_set_override(ov);
            expect(p::metal_a10_small_n_mode() == 0, "non-Apple10 mode must stay 0");
            expect(p::metal_a10_small_n_moe_min_rows() == 4, "non-Apple10 moe_min_rows must stay 4");
        }
        p::metal_a10_small_n_set_override(-1);
        if (bad == 0) {
            std::printf("PASS non-Apple10 STRATA_METAL_A10_SMALL_N fail-closed policy\n");
        }
        return bad;
    }

    // Simulated Apple9 (gpu_gen=16, is_apple10=false) fail-closed check on Apple10 host.
    {
        const md::MetalHwTopo orig = md::hw_topo();
        md::MetalHwTopo fake_a9 = orig;
        fake_a9.is_apple10 = false;
        fake_a9.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_a9);
        p::metal_a10_small_n_set_override(3);
        expect(p::metal_a10_small_n_mode() == 0, "simulated Apple9 must fail closed to 0");
        expect(p::metal_a10_small_n_moe_min_rows() == 4, "simulated Apple9 moe_min_rows must be 4");
        md::MetalHwTopo fake_gen16 = orig;
        fake_gen16.is_apple10 = true;
        fake_gen16.gpu_gen = 16;
        md::set_hw_topo_override_for_test(&fake_gen16);
        expect(p::metal_a10_small_n_mode() == 0, "gpu_gen=16 must fail closed to 0");
        md::set_hw_topo_override_for_test(nullptr);
        p::metal_a10_small_n_set_override(-1);
    }

    // Optimize=false fail-closed check.
    p::metal_a10_small_n_set_override(3);
    g::metal::set_optimize(false);
    expect(p::metal_a10_small_n_mode() == 0, "optimize=false must force mode 0");
    expect(p::metal_a10_small_n_moe_min_rows() == 4, "optimize=false must keep moe_min_rows=4");
    g::metal::set_optimize(true);

    // Mode 0/1/2/3/5 clamping & moe_min_rows mapping on Apple10.
    p::metal_a10_small_n_set_override(0);
    expect(p::metal_a10_small_n_mode() == 0 && p::metal_a10_small_n_moe_min_rows() == 4, "mode 0 -> min 4");
    p::metal_a10_small_n_set_override(1);
    expect(p::metal_a10_small_n_mode() == 1 && p::metal_a10_small_n_moe_min_rows() == 4, "mode 1 -> min 4");
    p::metal_a10_small_n_set_override(2);
    expect(p::metal_a10_small_n_mode() == 2 && p::metal_a10_small_n_moe_min_rows() == 2, "mode 2 -> min 2");
    p::metal_a10_small_n_set_override(3);
    expect(p::metal_a10_small_n_mode() == 3 && p::metal_a10_small_n_moe_min_rows() == 1, "mode 3 -> min 1");
    p::metal_a10_small_n_set_override(5);
    expect(p::metal_a10_small_n_mode() == 3 && p::metal_a10_small_n_moe_min_rows() == 1, "mode 5 -> clamped 3 / min 1");

    // Prepare registered TileQ8_0_K8 weights + unregistered raw Q8_0 weights for fits & live GPU parity.
    std::mt19937 rng(93042u);
    constexpr int ni = 2048;
    constexpr int no0 = 1024;
    constexpr int no1 = 512;
    auto w0_raw = make_quant_weights(8, ni, no0, rng);
    auto w1_raw = make_quant_weights(8, ni, no1, rng);
    Buffer dw0_raw(w0_raw.size()), dw0_k8(w0_raw.size()), dw1_k8(w1_raw.size());
    dw0_raw.put(w0_raw.data(), w0_raw.size());
    dw0_k8.put(w0_raw.data(), w0_raw.size());
    dw1_k8.put(w1_raw.data(), w1_raw.size());
    p::repack_q8_0_to_k8_inplace_gpu(dw0_k8.ptr, ni, no0, s);
    p::repack_q8_0_to_k8_inplace_gpu(dw1_k8.ptr, ni, no1, s);
    ck(g::stream_synchronize(s));

    p::metal_planar_pack_register(dw0_k8.ptr, w0_raw.size(), p::PlanarPackFormat::Q8_0_K8, ni, no0);
    p::metal_planar_pack_register(dw1_k8.ptr, w1_raw.size(), p::PlanarPackFormat::Q8_0_K8, ni, no1);

    const void* ws_ok[2] = {dw0_k8.ptr, dw1_k8.ptr};
    const void* ws_mix[2] = {dw0_k8.ptr, dw0_raw.ptr};
    const void* ws_raw[2] = {dw0_raw.ptr, dw0_raw.ptr};
    const int n_outs[2] = {no0, no1};

    p::metal_dense_a10_simt_k8_set_override(1);

    // Mode 0 (default-OFF invariant): rows 1..3 MUST return false when dense_a10 is active.
    p::metal_a10_small_n_set_override(0);
    expect(!p::metal_dense_simt_k8_small_n_enabled(), "mode 0: small_n_enabled must be false on Apple10");
    for (int r : {1, 2, 3}) {
        expect(!p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, r), "mode 0: simt_k8_fits must reject rows 1..3");
        expect(!p::metal_dense_simt_k8_many_fits(8, ws_ok, ni, n_outs, 2, r), "mode 0: simt_k8_many_fits must reject rows 1..3");
        expect(!p::metal_dense_a10_fits(8, ni, no0, r), "mode 0: dense_a10_fits must reject rows 1..3");
    }

    // Mode 1/2/3: SIMT-K8 unlocked strictly for Q8_0_K8 at rows 1..3; raw Q8_0 / non-Q8_0 / rows>=4 rejected.
    for (int mode : {1, 2, 3}) {
        p::metal_a10_small_n_set_override(mode);
        expect(p::metal_dense_simt_k8_small_n_enabled(), "mode>=1: small_n_enabled must be true when simt_k8=1");
        for (int r : {1, 2, 3}) {
            expect(p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, r), "mode>=1: Q8_0_K8 must fit rows 1..3");
            expect(p::metal_dense_simt_k8_many_fits(8, ws_ok, ni, n_outs, 2, r), "mode>=1: Q8_0_K8 many must fit rows 1..3");
            // Red-Team Guardrail #1: raw non-planar Q8_0 (including 248K LM Head) and non-Q8_0 MUST be rejected!
            expect(!p::metal_dense_simt_k8_fits(8, dw0_raw.ptr, ni, no0, r), "mode>=1: raw Q8_0 must be rejected by simt_k8_fits");
            expect(!p::metal_dense_simt_k8_many_fits(8, ws_mix, ni, n_outs, 2, r), "mode>=1: mixed K8/raw must be rejected");
            expect(!p::metal_dense_simt_k8_many_fits(8, ws_raw, ni, n_outs, 2, r), "mode>=1: raw pair must be rejected");
            expect(!p::metal_dense_simt_k8_fits(14, dw0_k8.ptr, ni, no0, r), "mode>=1: Q6_K must be rejected");
            expect(!p::metal_dense_simt_k8_fits(12, dw0_k8.ptr, ni, no0, r), "mode>=1: Q4_K must be rejected");
            expect(!p::metal_dense_simt_k8_fits(30, dw0_k8.ptr, ni, no0, r), "mode>=1: BF16 must be rejected");
            expect(!p::metal_dense_a10_fits(8, ni, 248320, r), "mode>=1: dense_a10_fits must keep rejecting raw 248K Q8_0 LM head at rows 1..3");
            expect(!p::metal_dense_a10_fits(8, ni, no0, r), "mode>=1: dense_a10_fits must keep rejecting rows 1..3");
            expect(!p::metal_dense_a10_many_fits(8, ni, n_outs, 2, r), "mode>=1: dense_a10_many_fits must keep rejecting rows 1..3");
        }
        // rows >= 4 stays on metal_dense_a10_fits (not metal_dense_simt_k8_fits).
        expect(!p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, 4), "mode>=1: Apple10 simt_k8_fits must stay scoped to rows 1..3");
        expect(!p::metal_dense_simt_k8_many_fits(8, ws_ok, ni, n_outs, 2, 4), "mode>=1: Apple10 simt_k8_many_fits must stay scoped to rows 1..3");
    }

    // SIMT_K8=0 disables small_n SIMT-K8 even when mode >= 1.
    p::metal_a10_small_n_set_override(1);
    p::metal_dense_a10_simt_k8_set_override(0);
    expect(!p::metal_dense_simt_k8_small_n_enabled(), "simt_k8=0 must disable small_n SIMT-K8");
    expect(!p::metal_dense_simt_k8_fits(8, dw0_k8.ptr, ni, no0, 2), "simt_k8=0 must reject Q8_0_K8 at rows=2");
    p::metal_dense_a10_simt_k8_set_override(1);

    // Live GPU parity on Apple10 for rows = 1, 2, 3 (single + multi + swiglu_to_half + raw rejection).
    auto x_all = values(size_t(3) * size_t(ni), 0.75f);
    Buffer dx(x_all);
    Buffer dy0(size_t(3) * size_t(no0) * sizeof(float));
    Buffer dy1(size_t(3) * size_t(no1) * sizeof(float));
    for (int rows : {1, 2, 3}) {
        void* xh = p::metal_dense_a10_to_half(dx.as(), ni, rows, s, false);
        if (!xh) {
            std::printf("FAIL a10_small_n: to_half returned nullptr (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
        if (!p::metal_dense_a10_mul_f16(8, dw0_k8.ptr, xh, dy0.as(), ni, no0, rows, s)) {
            std::printf("FAIL a10_small_n: mul_f16 failed on Q8_0_K8 (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto ref0 = ref_gemm_f32(8, w0_raw.data(), ni, no0, x_all.data(), rows);
        auto st0 = check_err(dy0.read(ref0.size()), ref0);
        if (!st0.ok) {
            std::printf("FAIL a10_small_n mul_f16(rows=%d): max_abs=%g rel_err=%.3e\n",
                        rows, st0.max_abs, st0.rel_err);
            ++bad;
        }

        ck(g::memset_async(dy0.ptr, 0xFF, size_t(rows) * size_t(no0) * sizeof(float), s));
        ck(g::memset_async(dy1.ptr, 0xFF, size_t(rows) * size_t(no1) * sizeof(float), s));
        float* ys[2] = {dy0.as(), dy1.as()};
        if (!p::metal_dense_a10_mul_many_f16(8, ws_ok, xh, ys, n_outs, 2, ni, rows, s)) {
            std::printf("FAIL a10_small_n: mul_many_f16 failed on Q8_0_K8 (rows=%d)\n", rows);
            ++bad;
            continue;
        }
        ck(g::stream_synchronize(s));
        auto ref1 = ref_gemm_f32(8, w1_raw.data(), ni, no1, x_all.data(), rows);
        auto st0m = check_err(dy0.read(ref0.size()), ref0);
        auto st1m = check_err(dy1.read(ref1.size()), ref1);
        if (!st0m.ok || !st1m.ok) {
            std::printf("FAIL a10_small_n mul_many_f16(rows=%d): rel0=%.3e rel1=%.3e\n",
                        rows, st0m.rel_err, st1m.rel_err);
            ++bad;
        }

        // Raw non-planar Q8_0 MUST return false at rows=1..3 (never falls through to ksg_coop).
        expect(!p::metal_dense_a10_mul_f16(8, dw0_raw.ptr, xh, dy0.as(), ni, no0, rows, s),
               "mul_f16 must reject raw Q8_0 at rows 1..3");
        expect(!p::metal_dense_a10_mul_many_f16(8, ws_mix, xh, ys, n_outs, 2, ni, rows, s),
               "mul_many_f16 must reject mixed K8/raw at rows 1..3");

        // swiglu_to_half must succeed cleanly for rows=1..3 on Apple10 scratch.
        auto g_vec = values(size_t(rows) * size_t(no1), 0.9f);
        auto u_vec = values(size_t(rows) * size_t(no1), 0.4f);
        Buffer dg(g_vec), du(u_vec);
        void* sh_xh = p::metal_dense_a10_swiglu_to_half(dg.as(), du.as(), no1, rows, 0.0f, s);
        expect(sh_xh != nullptr, "swiglu_to_half must succeed for rows 1..3 on Apple10");
        ck(g::stream_synchronize(s));
    }

    p::metal_planar_pack_unregister_range(dw0_k8.ptr, w0_raw.size());
    p::metal_planar_pack_unregister_range(dw1_k8.ptr, w1_raw.size());
    p::metal_a10_small_n_set_override(-1);
    p::metal_dense_a10_simt_k8_set_override(-1);

    if (bad == 0) {
        std::printf("PASS Apple10 STRATA_METAL_A10_SMALL_N policy, raw-Q8 guardrail, & rows=1..3 SIMT-K8 parity\n");
    }
    return bad;
}

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);

    int bad = 0;
    const bool is_a10 = md::is_apple10();
    std::printf("dense_a10_parity: is_apple10=%d, optimize=%d, enabled=%d, q6k_v2=%d\n",
                int(is_a10), int(g::metal::optimize()), int(p::metal_dense_a10_enabled()),
                p::metal_dense_a10_q6k_v2_mode());

    if (!is_a10) {
        // Non-Apple10 gate: must stay disabled with 0 GPU bytes allocated even with STRATA_METAL_DENSE_A10=1.
        if (p::metal_dense_a10_enabled() || p::metal_dense_a10_q6k_v2_mode() != 0) {
            std::printf("FAIL non-Apple10: metal_dense_a10_enabled()=%d or q6k_v2_mode=%d\n",
                        int(p::metal_dense_a10_enabled()), p::metal_dense_a10_q6k_v2_mode());
            ++bad;
        }
        p::warm_dense_a10_pipelines();
        if (md::dense_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: warm_dense_a10_pipelines allocated %zu bytes (expected 0)\n",
                        md::dense_a10_scratch_allocated_bytes());
            ++bad;
        }
        if (p::metal_dense_a10_fits(8, 2048, 8192, 8)) {
            std::printf("FAIL non-Apple10: metal_dense_a10_fits returned true\n");
            ++bad;
        }
        if (p::metal_dense_a10_planar_q6k_fits(2048, 106299, 7) ||
            p::metal_dense_a10_head_fits(14, 2048, 106299, 7, true) ||
            p::metal_dense_a10_head_fits(14, 2048, 106299, 7, false)) {
            std::printf("FAIL non-Apple10: planar/head fits returned true\n");
            ++bad;
        }
        const int pair[2] = {512, 512};
        if (p::metal_dense_a10_many_fits(8, 2048, pair, 2, 8)) {
            std::printf("FAIL non-Apple10: metal_dense_a10_many_fits returned true\n");
            ++bad;
        }
        if (p::metal_dense_a10_to_half(nullptr, 2048, 8, s) != nullptr) {
            std::printf("FAIL non-Apple10: metal_dense_a10_to_half returned non-null\n");
            ++bad;
        }
        // Utility kernel live parity + compile-check all MSL pipelines on non-Apple10 too.
        bad += test_splitk_a10_policy(false);
        bad += test_bf16_policy(false);
        {
            std::mt19937 rng_m4(42);
            bad += test_planar_q6k_tm32_ft1(s, false, rng_m4);
        }
        bad += test_f32_to_half_parity(s);
        bad += test_swiglu_to_half_parity(s);
        bad += test_repack_q6k_planar_parity(s);
        if (md::dense_a10_simt_k8_flag_on() || p::metal_dense_a10_simt_k8_enabled() ||
            p::metal_dense_simt_k8_standalone_enabled() || md::dense_simt_k8_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: dense_a10_simt_k8 default is not OFF\n");
            ++bad;
        }
        bad += test_apple9_dense_simt_k8_standalone(s);
        bad += test_a10_small_n_policy_and_parity(s, false);
        bad += test_l25_dense_simt_k8_parity(s);
        bad += test_l31_dense_k8_large_rows_parity(s);
        bad += check_compile_all_pipelines();
        if (md::dense_a10_scratch_allocated_bytes() != 0) {
            std::printf("FAIL non-Apple10: scratch allocated %zu bytes (expected 0)\n",
                        md::dense_a10_scratch_allocated_bytes());
            ++bad;
        } else {
            std::printf("PASS non-Apple10 gate: disabled cleanly, 0 scratch bytes allocated\n");
        }
    } else {
        bad += test_apple10_policy();
        bad += test_splitk_a10_policy(true);
        if (!p::metal_dense_a10_enabled()) {
            std::printf("NOTE: STRATA_METAL_DENSE_A10 not enabled in env; forcing override=1 for Apple10 parity\n");
            p::metal_dense_a10_set_override(1);
        }
        p::warm_dense_a10_pipelines();
        const uint32_t want_stride = p::metal_dense_a10_pad_arrive_enabled() ? 32u : 1u;
        if (md::dense_a10_arrive_stride() != want_stride) {
            std::printf("FAIL Apple10 arrive stride: got %u, expected %u (pad_arrive=%d)\n",
                        md::dense_a10_arrive_stride(), want_stride, int(p::metal_dense_a10_pad_arrive_enabled()));
            ++bad;
        }
        const size_t arrive_tile_b = size_t(want_stride) * 256ULL * sizeof(uint32_t);
        const size_t want_scratch = (p::metal_a10_batch_r32_enabled() ? 2ULL : 1ULL) *
            (256ULL * 1024ULL + 128ULL * 1024ULL + 1024ULL * 1024ULL + arrive_tile_b);
        if (md::dense_a10_scratch_allocated_bytes() != want_scratch) {
            std::printf("FAIL Apple10 scratch size: got %zu B, expected %zu B (batch_r32=%d, pad_arrive=%d)\n",
                        md::dense_a10_scratch_allocated_bytes(), want_scratch,
                        int(p::metal_a10_batch_r32_enabled()), int(p::metal_dense_a10_pad_arrive_enabled()));
            ++bad;
        }
        bad += check_compile_all_pipelines();
        bad += test_f32_to_half_parity(s);
        bad += test_swiglu_to_half_parity(s);
        bad += test_repack_q6k_planar_parity(s);
        if (p::metal_dense_a10_enabled()) {
            std::mt19937 rng(42);
            // Isolate baseline legacy tests from Track B env vars (TN32_HOIST/FAST_MATH/NO_SK2)
            p::metal_dense_a10_tn32_hoist_set_override(0);
            p::metal_dense_a10_fast_math_set_override(0);
            p::metal_dense_a10_no_sk2_set_override(0);
            bad += test_apple10_single_parity(s, rng);
            bad += test_apple10_planar_q6k_parity(s, rng);
            bad += test_apple10_q6k_v2_parity(s, rng);
            bad += test_apple10_multi_parity(s, rng);
            bad += test_apple10_splitk_parity(s, rng);
            bad += test_apple10_splitk_stress(s, rng);
            bad += test_apple10_graph_replay(s, rng);
            p::metal_dense_a10_no_sk2_set_override(-1);
            p::metal_dense_a10_fast_math_set_override(-1);
            p::metal_dense_a10_tn32_hoist_set_override(-1);
            bad += test_apple10_p1b_pillar1_parity(s, rng);
            bad += test_apple10_p1b_pillar2_parity(s, rng);
            bad += test_bf16_policy(true);
            bad += test_apple10_bf16_parity(s, rng);
            bad += test_apple10_tm32_large_parity(s, rng);
            bad += test_planar_q6k_tm32_ft1(s, true, rng);
            bad += test_l25_dense_simt_k8_parity(s);
            bad += test_a10_small_n_policy_and_parity(s, true);
            bad += test_l25_fmt6_tn32_hoist_parity(s, rng);
            bad += test_l31_dense_k8_large_rows_parity(s);
            if (do_bench) {
                run_apple10_bench(s, rng);
                run_apple10_p1b_bench(s, rng);
                run_l31_k8_12k_bench(s, rng);
            }
        } else {
            std::printf("FAIL Apple10: metal_dense_a10_enabled() remained false\n");
            ++bad;
        }
    }

    g::metal::set_optimize(false);
    ck(g::stream_destroy(s));
    ggml_quantize_free();
    std::printf("dense_a10_parity: %s\n", bad == 0 ? "ALL PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
