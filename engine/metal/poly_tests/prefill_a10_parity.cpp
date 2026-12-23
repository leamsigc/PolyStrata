// metal/poly_tests/prefill_a10_parity.cpp - Unit parity, gate/ablation checks, and A/B microbenchmarks
// for opt-in Apple10 Metal 4 prefill acceleration (STRATA_METAL_PREFILL_A10, STRATA_METAL_PREFILL_A10_DENSE,
// STRATA_METAL_DENSE_I8_SPLITK_SMALL_N, DqStore RAII lease/uncaptured release, and Chunk-0 FlashAttention split).
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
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
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace k = strata::kernels;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

struct QuantMatrix {
    int type = 0;
    int nr = 0;
    int nc = 0;
    std::vector<uint8_t> packed;
    std::vector<float> dwf;
};

QuantMatrix make_quant_matrix(int type, int nr, int nc, uint64_t seed, bool keep_dwf = true) {
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    const size_t row_b = k::native_mmvq_weight_bytes(type, nc, 1);
    std::vector<uint8_t> packed(size_t(nr) * row_b);
    std::vector<float> dwf;
    if (keep_dwf) dwf.resize(size_t(nr) * size_t(nc));
    std::vector<float> imp(size_t(nc), 1.0f);
    const auto* traits = ggml_get_type_traits(gt);
    constexpr int kChunk = 256;
    for (int r0 = 0; r0 < nr; r0 += kChunk) {
        const int rc = std::min(kChunk, nr - r0);
        auto wf = rand_values(size_t(rc) * size_t(nc), 0.5f, seed + uint64_t(r0) * 131ULL);
        ggml_quantize_chunk(gt, wf.data(), packed.data() + size_t(r0) * row_b, 0, rc, nc, imp.data());
        if (keep_dwf) {
            traits->to_float(packed.data() + size_t(r0) * row_b, dwf.data() + size_t(r0) * size_t(nc),
                             int64_t(rc) * int64_t(nc));
        }
    }
    return {type, nr, nc, std::move(packed), std::move(dwf)};
}

// Exact FP32 reference for selected rows using quantized weights (streams row-by-row so huge matrices stay fast).
std::vector<float> ref_rows_f32(const QuantMatrix& qm, const std::vector<float>& x, const std::vector<int>& row_ids) {
    const auto gt = static_cast<ggml_type>(qm.type);
    const auto* traits = ggml_get_type_traits(gt);
    const size_t row_b = k::native_mmvq_weight_bytes(qm.type, qm.nc, 1);
    std::vector<float> xh(row_ids.size() * size_t(qm.nc));
    for (size_t ri = 0; ri < row_ids.size(); ++ri) {
        const float* src = x.data() + size_t(row_ids[ri]) * size_t(qm.nc);
        float* dst = xh.data() + ri * size_t(qm.nc);
        for (int i = 0; i < qm.nc; ++i) dst[i] = float(_Float16(src[i]));
    }
    std::vector<float> ref(row_ids.size() * size_t(qm.nr), 0.0f);
    std::vector<float> w_row(size_t(qm.nc));
    for (int o = 0; o < qm.nr; ++o) {
        const float* wo = nullptr;
        if (!qm.dwf.empty()) {
            wo = qm.dwf.data() + size_t(o) * size_t(qm.nc);
        } else {
            traits->to_float(qm.packed.data() + size_t(o) * row_b, w_row.data(), qm.nc);
            wo = w_row.data();
        }
        for (size_t ri = 0; ri < row_ids.size(); ++ri) {
            const float* xr = xh.data() + ri * size_t(qm.nc);
            double acc = 0.0;
            for (int i = 0; i < qm.nc; ++i) acc += double(wo[i]) * double(xr[i]);
            ref[ri * size_t(qm.nr) + size_t(o)] = float(acc);
        }
    }
    return ref;
}

int check_dense_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                         double min_cos = 0.998, double max_rel_l2 = 1.5e-2) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = double(ref[i]);
        const double d = gv - rv;
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
        max_ref = std::max(max_ref, std::abs(rv));
    }
    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const double max_rel = max_abs / (1e-6 + max_ref);
    const bool ok = (non_finite == 0) && (cos_sim > min_cos) && (rel_l2 < max_rel_l2);
    std::printf("%s %s: non_finite=%zu cos=%.6f rel_l2=%.3f%% max_rel=%.3f%% max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, cos_sim, rel_l2 * 100.0, max_rel * 100.0, max_abs);
    return ok ? 0 : 1;
}

int check_bit_exact(const std::vector<float>& got, const std::vector<float>& want, const char* label) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), want.size());
        return 1;
    }
    size_t diffs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) ++diffs;
    }
    std::printf("%s %s: %zu bit diffs\n", diffs == 0 ? "PASS" : "FAIL", label, diffs);
    return diffs == 0 ? 0 : 1;
}

int check_qsa_max_abs(const std::vector<float>& got, const std::vector<float>& ref,
                      const char* label, float max_abs_tol = 5e-3f) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    size_t exceed = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        if (d > max_abs_tol) ++exceed;
    }
    const bool ok = (non_finite == 0 && exceed == 0);
    std::printf("%s %s: non_finite=%zu exceed=%zu max_abs=%.4e (tol=%.1e)\n",
                ok ? "PASS" : "FAIL", label, non_finite, exceed, max_abs, max_abs_tol);
    return ok ? 0 : 1;
}

// 1) Startup opt-in gate + zero-VRAM check (runs BEFORE any test overrides or pipeline compile-checks!).
int test_startup_gate_and_zero_vram(bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL startup_gate: %s\n", msg);
            ++bad;
        }
    };
    const int env_master = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10");
    const int env_dense = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_DENSE");
    const int env_sk_small_n = md::parse_optional_bool_env("STRATA_METAL_DENSE_I8_SPLITK_SMALL_N");
    const char* env_i8 = std::getenv("STRATA_METAL_DENSE_I8");
    const bool expect_master = is_a10 && (env_master == 1);
    const bool expect_dense = expect_master && (env_dense < 0 ? true : (env_dense != 0));

    expect(md::metal_prefill_a10_enabled() == expect_master, "metal_prefill_a10_enabled() mismatch");
    expect(md::metal_prefill_a10_dense_enabled() == expect_dense, "metal_prefill_a10_dense_enabled() mismatch");
    expect(md::dense_i8_splitk_small_n_enabled() == (env_sk_small_n == 1),
           "dense_i8_splitk_small_n_enabled() mismatch (must default OFF)");
    if (!expect_dense && (!env_i8 || !*env_i8)) {
        expect(!md::dense_i8_x_cache_active(), "dense_i8_x_cache_active() must stay false when disabled");
    }
    expect(md::dq_store_cap_bytes() == 0, "DqStore must start at 0 bytes");

    if (bad == 0) {
        std::printf("PASS startup_gate & zero_vram (is_a10=%d, env_master=%d, active=%d, dq_store=%zu B)\n",
                    is_a10 ? 1 : 0, env_master, md::metal_prefill_a10_enabled() ? 1 : 0,
                    md::dq_store_cap_bytes());
    }
    return bad;
}

// 2) Policy & sub-toggle ablation matrix (master / dense / optimize / hw_topo / DenseI8 explicit-off / splitk_small_n).
int test_policy_and_ablation() {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    const char* env_i8 = std::getenv("STRATA_METAL_DENSE_I8");
    const bool i8_env_explicit_off = (env_i8 && *env_i8 && std::string_view(env_i8) == "0");
    const bool i8_env_set = (env_i8 && *env_i8);

    md::MetalHwTopo topo_m4{};
    topo_m4.gpu_cores = 10;
    topo_m4.is_apple10 = false;
    md::MetalHwTopo topo_a10{};
    topo_a10.gpu_cores = 64;
    topo_a10.is_apple10 = true;

    // Non-Apple10 must stay OFF even when master=1 (without force_non_a10).
    md::set_hw_topo_override_for_test(&topo_m4);
    md::set_prefill_a10_for_test(1, -1, /*force_non_a10=*/false);
    expect(!md::metal_prefill_a10_enabled(), "non-Apple10 must disable PREFILL_A10");
    expect(!md::metal_prefill_a10_dense_enabled(), "non-Apple10 must disable PREFILL_A10_DENSE");
    if (!i8_env_set) expect(!md::dense_i8_x_cache_active(), "non-Apple10 must not promote DenseI8");

    // Apple10 with master=0 -> all OFF.
    md::set_hw_topo_override_for_test(&topo_a10);
    md::set_prefill_a10_for_test(0, 1, false);
    expect(!md::metal_prefill_a10_enabled(), "master=0 must disable PREFILL_A10");
    expect(!md::metal_prefill_a10_dense_enabled(), "master=0 must disable PREFILL_A10_DENSE");

    // Apple10 with master=1, dense default (<0) -> DENSE ON unless env explicitly 0.
    md::set_prefill_a10_for_test(1, -1, false);
    expect(md::metal_prefill_a10_enabled(), "Apple10 master=1 must enable PREFILL_A10");
    const int env_dense = md::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_DENSE");
    expect(md::metal_prefill_a10_dense_enabled() == (env_dense < 0 ? true : env_dense != 0),
           "Apple10 master=1 default DENSE sub-toggle mismatch");

    // Independent ablation: DENSE=1 vs DENSE=0.
    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    md::set_prefill_a10_for_test(1, 1, false);
    expect(md::metal_prefill_a10_enabled(), "DENSE=1 must keep master enabled");
    expect(md::metal_prefill_a10_dense_enabled(), "DENSE=1 must enable dense promotion");
    if (!i8_env_explicit_off) {
        expect(md::dense_i8_x_cache_active() == has_m4,
               has_m4 ? "DENSE=1 on Apple10 Metal 4 must promote DenseI8"
                      : "DENSE=1 on non-Metal4 must keep DenseI8 disabled");
    }

    md::set_prefill_a10_for_test(1, 0, false);
    expect(md::metal_prefill_a10_enabled(), "DENSE=0 must keep master enabled");
    expect(!md::metal_prefill_a10_dense_enabled(), "DENSE=0 must disable DENSE independently");
    if (!i8_env_set) expect(!md::dense_i8_x_cache_active(), "DENSE=0 must disable DenseI8 promotion");

    // Explicit DenseI8 off (override 0) must win over PREFILL_A10_DENSE=1.
    md::set_prefill_a10_for_test(1, 1, false);
    md::set_dense_i8_mode(0);
    expect(!md::dense_i8_x_cache_active(), "explicit DenseI8=0 must override PREFILL_A10_DENSE=1");
    md::set_dense_i8_mode(-1);

    // --no-metal-optimize must disable everything.
    g::metal::set_optimize(false);
    expect(!md::metal_prefill_a10_enabled(), "optimize=false must disable PREFILL_A10");
    expect(!md::metal_prefill_a10_dense_enabled(), "optimize=false must disable PREFILL_A10_DENSE");
    g::metal::set_optimize(true);

    // STRATA_METAL_DENSE_I8_SPLITK_SMALL_N override toggle check.
    const int env_sk = md::parse_optional_bool_env("STRATA_METAL_DENSE_I8_SPLITK_SMALL_N");
    md::set_dense_i8_splitk_small_n_for_test(0);
    expect(!md::dense_i8_splitk_small_n_enabled(), "splitk_small_n override 0 must disable");
    md::set_dense_i8_splitk_small_n_for_test(1);
    expect(md::dense_i8_splitk_small_n_enabled(), "splitk_small_n override 1 must enable");
    md::set_dense_i8_splitk_small_n_for_test(-1);
    expect(md::dense_i8_splitk_small_n_enabled() == (env_sk == 1),
           "splitk_small_n override -1 must restore env default");

    md::set_hw_topo_override_for_test(nullptr);
    md::set_prefill_a10_for_test(-1);
    md::set_dense_i8_mode(-1);
    if (bad == 0) std::printf("PASS policy & independent sub-toggle ablation matrix\n");
    return bad;
}

// 3) Compile-check all Dense INT8 and Split-K Metal 4 pipelines.
int test_compile_pipelines() {
    int bad = 0;
    constexpr const char* kMmPipelines[] = {
        "poly_dq_i8_row_q8_0",
        "poly_half_to_i8_row",
        "poly_gemm_i8_row_64_32_4",
        "poly_gemm_i8_row_64_64_4",
        "poly_gemm_i8_row_128_64_4",
        "poly_gemm_i8_row_splitk_64_64_4",
        "poly_gemm_i8_row_splitk_128_64_4",
        "poly_gemm_i8_splitk_reduce",
    };
    const auto& mm_src = md::mm_source();
    for (const char* fn : kMmPipelines) {
        std::string err;
        if (mm_src.empty() || !g::metal::pipeline("poly_mm", mm_src.c_str(), fn, err)) {
            std::printf("FAIL compile poly_mm/%s: %s\n", fn, err.c_str());
            ++bad;
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: %zu Dense INT8/Split-K pipelines compiled\n", std::size(kMmPipelines));
    }
    return bad;
}

// 4) Dense INT8 promotion & narrow-N down_inject / Split-K parity.
int test_dense_prefill_a10_parity(g::Stream s, bool is_a10) {
    int bad = 0;
    const char* env_i8 = std::getenv("STRATA_METAL_DENSE_I8");
    const bool i8_env_explicit_off = (env_i8 && *env_i8 && std::string_view(env_i8) == "0");
    if (i8_env_explicit_off) {
        std::printf("SKIP dense_prefill_a10 parity: STRATA_METAL_DENSE_I8=0 explicitly disabled in env\n");
        return 0;
    }

    p::Mmq mmq;
    md::MetalHwTopo topo_a10_64{};
    topo_a10_64.gpu_cores = 64;
    topo_a10_64.is_apple10 = true;

    // 4a) All 5 poly_gemm_i8_row tiles (including Split-K=2 64x64 and 128x64) on narrow-N tail n=260, 264, 516.
    for (int n : {260, 264, 516}) {
        const int m = 256, kk = 2048;
        auto qm = make_quant_matrix(8, n, kk, 0xD100ULL + uint64_t(n), /*keep_dwf=*/true);
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xD200ULL + uint64_t(n));
        std::vector<int> all_rows(static_cast<size_t>(m));
        for (int r = 0; r < m; ++r) all_rows[size_t(r)] = r;
        auto ref = ref_rows_f32(qm, x, all_rows);

        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, s);
        Buffer dy(size_t(m) * size_t(n) * 4);
        ck(g::stream_synchronize(s));

        md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/!is_a10);
        md::set_dense_i8_mode(-1);

        struct TileSpec {
            md::DenseI8RowTile tile;
            const char* name;
        };
        const TileSpec tiles[] = {
            {md::DenseI8RowTile::T64x32,        "i8_64x32"},
            {md::DenseI8RowTile::T64x64,        "i8_64x64"},
            {md::DenseI8RowTile::T128x64,       "i8_128x64"},
            {md::DenseI8RowTile::SplitK2_64x64, "i8_sk2_64x64"},
            {md::DenseI8RowTile::SplitK2_128x64,"i8_sk2_128x64"},
        };
        std::vector<float> base_64x64;
        for (const auto& ts : tiles) {
            md::set_dense_i8_row_tile_for_test(ts.tile);
            ck(g::memset_async(dy.ptr, 0xFF, size_t(m) * size_t(n) * 4, s));
            mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy.as(), n, s);
            ck(g::stream_synchronize(s));
            auto got = dy.read(size_t(m) * size_t(n));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "dense_tail %s 256x%dx2048", ts.name, n);
            bad += check_dense_accuracy(got, ref, lbl);
            if (ts.tile == md::DenseI8RowTile::T64x64) {
                base_64x64 = got;
            } else if (ts.tile == md::DenseI8RowTile::SplitK2_64x64 ||
                       ts.tile == md::DenseI8RowTile::SplitK2_128x64) {
                std::snprintf(lbl, sizeof(lbl), "dense_tail %s vs i8_64x64 bit-exact (n=%d)", ts.name, n);
                bad += check_bit_exact(got, base_64x64, lbl);
            }
        }
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    }

    // 4b) Production Qwen4 prefill shapes under simulated 64-core Apple10 topology (Auto tile selector!).
    md::set_hw_topo_override_for_test(&topo_a10_64);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_dense_i8_mode(-1);

    struct ProdShape {
        int m, n, k;
        const char* name;
    };
    const ProdShape shapes[] = {
        {2048, 260,   8192, "down_inject_2k(64x64)"},
        {1024, 260,   8192, "down_inject_1k(sk2_64x64)"},
        {2048, 2048,  4096, "wo_2k(128x64)"},
        {2048, 12544, 2048, "wqkv_idx_2k(128x64)"},
    };
    for (const auto& sh : shapes) {
        auto qm = make_quant_matrix(8, sh.n, sh.k, 0xE100ULL + uint64_t(sh.n) * 7 + uint64_t(sh.m),
                                    /*keep_dwf=*/false);
        auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.65f, 0xE200ULL + uint64_t(sh.n));
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(sh.m, sh.k));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, sh.k, sh.k, sh.m, s);
        const size_t y_elems = size_t(sh.m) * size_t(sh.n);
        Buffer dy_fp16(y_elems * 4), dy_a10(y_elems * 4);
        ck(g::stream_synchronize(s));

        md::set_prefill_a10_for_test(0, 0, false);
        ck(g::memset_async(dy_fp16.ptr, 0xFF, y_elems * 4, s));
        mmq.mul(dw.ptr, 8, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, dy_fp16.as(), sh.n, s);

        md::set_prefill_a10_for_test(1, 1, !is_a10);
        ck(g::memset_async(dy_a10.ptr, 0xFF, y_elems * 4, s));
        mmq.mul(dw.ptr, 8, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, dy_a10.as(), sh.n, s);
        ck(g::stream_synchronize(s));

        auto got_all = dy_a10.read(y_elems);
        auto fp16_all = dy_fp16.read(y_elems);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "prod %s vs fp16_gpu (%dx%dx%d)", sh.name, sh.m, sh.n, sh.k);
        bad += check_dense_accuracy(got_all, fp16_all, lbl);

        std::vector<int> spot_rows = {0, 1, 2, 3, sh.m - 4, sh.m - 3, sh.m - 2, sh.m - 1};
        auto ref_spot = ref_rows_f32(qm, x, spot_rows);
        std::vector<float> got_spot(spot_rows.size() * size_t(sh.n));
        for (size_t ri = 0; ri < spot_rows.size(); ++ri) {
            std::memcpy(got_spot.data() + ri * size_t(sh.n),
                        got_all.data() + size_t(spot_rows[ri]) * size_t(sh.n),
                        size_t(sh.n) * sizeof(float));
        }
        std::snprintf(lbl, sizeof(lbl), "prod %s vs cpu_f32_spot", sh.name);
        bad += check_dense_accuracy(got_spot, ref_spot, lbl);
    }

    // 4c) Automatic DenseI8XCache reuse under PREFILL_A10=1 + bit-exact PREFILL_A10_DENSE=0 ablation.
    {
        const int m = 256, n = 260, kk = 2048;
        auto qm0 = make_quant_matrix(8, n, kk, 0xF101ULL, false);
        auto qm1 = make_quant_matrix(8, n, kk, 0xF102ULL, false);
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xF103ULL);
        Buffer dw0(qm0.packed.size()), dw1(qm1.packed.size());
        dw0.put(qm0.packed.data(), qm0.packed.size());
        dw1.put(qm1.packed.data(), qm1.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, s);
        Buffer dy0(size_t(m) * size_t(n) * 4), dy1(size_t(m) * size_t(n) * 4), dy_off(size_t(m) * size_t(n) * 4);
        ck(g::stream_synchronize(s));

        md::set_prefill_a10_for_test(1, 1, !is_a10);
        p::set_dense_i8_x_cache_enabled(true);
        const uint64_t h0 = md::dense_i8_x_cache_hits();
        {
            p::DenseI8EpochScope ep(0xBEEF0001ULL);
            mmq.mul(dw0.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy0.as(), n, s);
            mmq.mul(dw1.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy1.as(), n, s);
        }
        ck(g::stream_synchronize(s));
        const uint64_t h1 = md::dense_i8_x_cache_hits();
        if (h1 != h0 + 1) {
            std::printf("FAIL dense_i8_x_cache under PREFILL_A10=1: hits %llu -> %llu (want +1)\n",
                        (unsigned long long) h0, (unsigned long long) h1);
            ++bad;
        } else {
            std::printf("PASS dense_i8_x_cache hit under PREFILL_A10=1 (%llu -> %llu)\n",
                        (unsigned long long) h0, (unsigned long long) h1);
        }

        // PREFILL_A10_DENSE=0 must match PREFILL_A10=0 bit-exact.
        md::set_prefill_a10_for_test(0, 0, false);
        mmq.mul(dw0.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_off.as(), n, s);
        md::set_prefill_a10_for_test(1, 0, !is_a10);
        mmq.mul(dw0.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy0.as(), n, s);
        ck(g::stream_synchronize(s));
        bad += check_bit_exact(dy0.read(size_t(m) * size_t(n)), dy_off.read(size_t(m) * size_t(n)),
                               "ablation PREFILL_A10_DENSE=0 bit-exact");
    }

    md::set_hw_topo_override_for_test(nullptr);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_prefill_a10_for_test(-1);
    md::set_dense_i8_mode(-1);
    return bad;
}

// 5) STRATA_METAL_DENSE_I8_SPLITK_SMALL_N (SplitK2_128x64 auto-selection at M=2048/4096, N=260, K=8192)
//    + 128-thread quantizer trimming (poly_dq_i8_row_q8_0, poly_dq_i8_row_q4_K, poly_half_to_i8_row at K=512..4096)
//    + DqStore uncaptured release via dq_cache_free(s) when SPLITK_SMALL_N=1.
int test_dense_i8_splitk_small_n_and_quant128(g::Stream s) {
    int bad = 0;
    const char* env_i8 = std::getenv("STRATA_METAL_DENSE_I8");
    const bool i8_env_explicit_off = (env_i8 && *env_i8 && std::string_view(env_i8) == "0");
    if (i8_env_explicit_off) {
        std::printf("SKIP dense_i8_splitk_small_n parity: STRATA_METAL_DENSE_I8=0 explicitly disabled in env\n");
        return 0;
    }

    p::Mmq mmq;
    md::MetalHwTopo topo_a10_64{};
    topo_a10_64.gpu_cores = 64;
    topo_a10_64.is_apple10 = true;

    md::set_hw_topo_override_for_test(&topo_a10_64);
    md::set_prefill_a10_for_test(1, 1, /*force_non_a10=*/true);
    md::set_dense_i8_mode(-1);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);

    // 5a) SplitK2_128x64 auto-selection at M=2048, N=260, K=8192 and M=4096, N=260, K=8192.
    for (int m : {2048, 4096}) {
        const int n = 260, kk = 8192;
        auto qm = make_quant_matrix(8, n, kk, 0x28A0ULL + uint64_t(m), /*keep_dwf=*/false);
        auto x = rand_values(size_t(m) * size_t(kk), 0.65f, 0x28B0ULL + uint64_t(m));
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        {
            Buffer dx(x);
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, s);
            ck(g::stream_synchronize(s));
        }
        const size_t y_elems = size_t(m) * size_t(n);
        Buffer dy_auto(y_elems * 4), dy_explicit(y_elems * 4);

        md::set_dense_i8_splitk_small_n_for_test(1);
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
        ck(g::memset_async(dy_auto.ptr, 0xFF, y_elems * 4, s));
        mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_auto.as(), n, s);

        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::SplitK2_128x64);
        ck(g::memset_async(dy_explicit.ptr, 0xFF, y_elems * 4, s));
        mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_explicit.as(), n, s);
        ck(g::stream_synchronize(s));

        auto got_auto = dy_auto.read(y_elems);
        auto got_explicit = dy_explicit.read(y_elems);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "splitk_small_n auto vs explicit SplitK2_128x64 (%dx%dx%d)", m, n, kk);
        bad += check_bit_exact(got_auto, got_explicit, lbl);

        std::vector<int> spot_rows = {0, 1, 2, 3, m - 4, m - 3, m - 2, m - 1};
        auto ref_spot = ref_rows_f32(qm, x, spot_rows);
        std::vector<float> got_spot(spot_rows.size() * size_t(n));
        for (size_t ri = 0; ri < spot_rows.size(); ++ri) {
            std::memcpy(got_spot.data() + ri * size_t(n),
                        got_auto.data() + size_t(spot_rows[ri]) * size_t(n),
                        size_t(n) * sizeof(float));
        }
        std::snprintf(lbl, sizeof(lbl), "splitk_small_n %dx%dx%d vs cpu_f32_spot", m, n, kk);
        bad += check_dense_accuracy(got_spot, ref_spot, lbl);
    }

    // 5b) 128-thread quantizer trimming (poly_dq_i8_row_q8_0, poly_dq_i8_row_q4_K, poly_half_to_i8_row)
    //     at cols = 512, 1024, 2048 (and cols = 4096 guard) vs 256-thread output -> BIT-EXACT.
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    struct QuantTypeCase {
        int ggml_type;
        const char* name;
    };
    const QuantTypeCase qtypes[] = {
        {8,  "q8_0"},
        {12, "q4_K"},
    };
    for (const auto& qt : qtypes) {
        for (int cols : {512, 1024, 2048, 4096}) {
            const int m = 256, n = 1024;
            auto qm = make_quant_matrix(qt.ggml_type, n, cols, 0x28C0ULL + uint64_t(cols) * 13 + uint64_t(qt.ggml_type),
                                        /*keep_dwf=*/false);
            auto x = rand_values(size_t(m) * size_t(cols), 0.7f, 0x28D0ULL + uint64_t(cols));
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer dx(x), qx(p::Mmq::q8_bytes(m, cols));
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, qt.ggml_type, cols, cols, m, s);
            const size_t y_elems = size_t(m) * size_t(n);
            Buffer dy_256(y_elems * 4), dy_128(y_elems * 4);
            ck(g::stream_synchronize(s));

            md::set_dense_i8_splitk_small_n_for_test(0);
            ck(g::memset_async(dy_256.ptr, 0xFF, y_elems * 4, s));
            mmq.mul(dw.ptr, qt.ggml_type, n, cols, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_256.as(), n, s);

            md::set_dense_i8_splitk_small_n_for_test(1);
            ck(g::memset_async(dy_128.ptr, 0xFF, y_elems * 4, s));
            mmq.mul(dw.ptr, qt.ggml_type, n, cols, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_128.as(), n, s);
            ck(g::stream_synchronize(s));

            auto got_256 = dy_256.read(y_elems);
            auto got_128 = dy_128.read(y_elems);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "quant128 %s cols=%d vs 256-thread bit-exact", qt.name, cols);
            bad += check_bit_exact(got_128, got_256, lbl);

            std::vector<int> spot_rows = {0, 1, m - 2, m - 1};
            auto ref_spot = ref_rows_f32(qm, x, spot_rows);
            std::vector<float> got_spot(spot_rows.size() * size_t(n));
            for (size_t ri = 0; ri < spot_rows.size(); ++ri) {
                std::memcpy(got_spot.data() + ri * size_t(n),
                            got_128.data() + size_t(spot_rows[ri]) * size_t(n),
                            size_t(n) * sizeof(float));
            }
            std::snprintf(lbl, sizeof(lbl), "quant128 %s cols=%d vs cpu_f32_spot", qt.name, cols);
            bad += check_dense_accuracy(got_spot, ref_spot, lbl);
        }
    }

    // 5c) DqStore RAII lease + dq_cache_free(s) release when STRATA_METAL_DENSE_I8_SPLITK_SMALL_N=1
    //     and ScopedSuppressDenseI8 FP16 fallback does not permanently pin DqStore.
    {
        const int m = 256, nr = 512, nc = 2048;
        auto qm = make_quant_matrix(8, nr, nc, 0x192599ULL, /*keep_dwf=*/false);
        auto x = rand_values(size_t(m) * size_t(nc), 0.65f, 0x192899ULL);
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(m, nc)), dy_fp16(size_t(m) * size_t(nr) * 4);
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, nc, nc, m, s);
        ck(g::stream_synchronize(s));

        md::set_dense_i8_splitk_small_n_for_test(1);
        p::dq_cache_free(s);
        if (md::dq_store_cap_bytes() != 0 || md::dq_store_retired_bytes() != 0) {
            std::printf("FAIL dq_store release precondition: cap=%zu retired=%zu (want 0, 0)\n",
                        md::dq_store_cap_bytes(), md::dq_store_retired_bytes());
            ++bad;
        }
        {
            md::ScopedSuppressDenseI8 suppress_i8(true);
            ck(g::memset_async(dy_fp16.ptr, 0xFF, size_t(m) * size_t(nr) * 4, s));
            mmq.mul(dw.ptr, 8, nr, nc, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy_fp16.as(), nr, s);
        }
        ck(g::stream_synchronize(s));
        const size_t cap_after_fb = md::dq_store_cap_bytes();
        p::dq_cache_free(s);
        const size_t cap_after_rel = md::dq_store_cap_bytes();
        const size_t ret_after_rel = md::dq_store_retired_bytes();
        if (cap_after_fb == 0 || cap_after_rel != 0 || ret_after_rel != 0) {
            std::printf("FAIL dq_store lease release: after_fb=%zu after_rel=%zu retired=%zu\n",
                        cap_after_fb, cap_after_rel, ret_after_rel);
            ++bad;
        } else {
            std::printf("PASS dq_store RAII lease & splitk_small_n release (%zu B -> 0 B)\n", cap_after_fb);
        }
    }

    md::set_dense_i8_splitk_small_n_for_test(-1);
    md::set_hw_topo_override_for_test(nullptr);
    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_prefill_a10_for_test(-1);
    md::set_dense_i8_mode(-1);
    return bad;
}

// 6) Chunk-0 FlashAttention split kernel parity (n=4096, idx_block=4, top_blocks=512,
//    dense_lim=2051 -> n_dense=2048 FlashAttention + [2048..4096) QSA vs unsplit [0..4096) QSA, Q8_0 and FP16 KV).
int test_chunk0_flash_split_parity(g::Stream s) {
    int bad = 0;
    const int n = 4096, dim = 256, n_head = 16, n_kv = 2;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;
    const int dense_lim = (top_blocks + 1) * idx_block - 1;  // 2051
    const int n_dense = dense_lim & ~31;                     // 2048
    const int max_blocks = n / idx_block;                    // 1024
    const int sel_cap = top_blocks * idx_block + idx_block;  // 2052
    const float scale = 1.0f / std::sqrt(float(dim));
    const size_t hq = size_t(n_head) * size_t(dim);
    const size_t iq = size_t(idx_heads) * size_t(idx_dim);

    auto q_host = rand_values(size_t(n) * hq, 0.45f, 0x28F1ULL);
    auto k_host = rand_values(size_t(n) * size_t(n_kv) * size_t(dim), 0.5f, 0x28F2ULL);
    auto v_host = rand_values(size_t(n) * size_t(n_kv) * size_t(dim), 0.5f, 0x28F3ULL);
    auto iq_host = rand_values(size_t(n) * iq, 0.4f, 0x28F4ULL);
    auto ik_host = rand_values(size_t(n) * size_t(idx_dim), 0.4f, 0x28F5ULL);
    std::vector<float> ik_norm_host(size_t(idx_dim), 1.0f);

    Buffer dq(q_host), dk_f(k_host), dv_f(v_host), diq(iq_host), dik(ik_host), dik_norm(ik_norm_host);
    Buffer d_idx_ring(size_t(32) * size_t(idx_dim) * sizeof(float));
    Buffer d_idx_pool(size_t(max_blocks) * size_t(idx_dim) * sizeof(float));
    Buffer dk16(size_t(n) * size_t(n_kv) * size_t(dim) * 2), dv16(size_t(n) * size_t(n_kv) * size_t(dim) * 2);
    Buffer dkc(size_t(n) * size_t(n_kv) * size_t(dim)), dks(size_t(n) * size_t(n_kv) * size_t(dim / 32) * 2);
    Buffer dvc(size_t(n) * size_t(n_kv) * size_t(dim)), dvs(size_t(n) * size_t(n_kv) * size_t(dim / 32) * 2);

    p::q4_idx_store_pool(dik.as(), dik_norm.as(), d_idx_ring.as(), d_idx_pool.as(),
                         idx_dim, idx_block, idx_dim, 1.0f / 10000.0f, 0, 0, 0, n, 1e-6f, s);
    p::store_q8(dk_f.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n, s);
    p::store_q8(dv_f.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n, s);
    p::store_f16(dk_f.as(), dk16.as<uint16_t>(), n_kv * dim, 0, n, s);
    p::store_f16(dv_f.as(), dv16.as<uint16_t>(), n_kv * dim, 0, n, s);

    const size_t score_floats = size_t(n) * size_t(max_blocks);
    Buffer dscore(score_floats * sizeof(float));
    Buffer dsel_ids(size_t(n) * size_t(sel_cap) * sizeof(int32_t));
    Buffer dsel_cnt(size_t(n) * sizeof(int32_t));
    Buffer dout_unsplit(size_t(n) * hq * sizeof(float));
    Buffer dout_split(size_t(n) * hq * sizeof(float));

    md::set_prefill_a10_for_test(0, 0, false);

    for (int use_q8 : {1, 0}) {
        p::Kvq8 kq = use_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>()} : p::Kvq8{};
        p::Kvq8 vq = use_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>()} : p::Kvq8{};
        const uint16_t* k16 = use_q8 ? nullptr : dk16.as<uint16_t>();
        const uint16_t* v16 = use_q8 ? nullptr : dv16.as<uint16_t>();

        // Path A: Unsplit QSA over [0, 4096) in 2048-row q_chunks
        ck(g::memset_async(dout_unsplit.ptr, 0xFF, size_t(n) * hq * sizeof(float), s));
        for (int off = 0; off < n; off += n_dense) {
            const int m = std::min(n_dense, n - off);
            p::q4_qsa_score(diq.as() + size_t(off) * iq, d_idx_pool.as(), dscore.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, off, m, s);
            p::q4_qsa_topk(dscore.as(), max_blocks, dsel_ids.as<int32_t>(), sel_cap, dsel_cnt.as<int32_t>(),
                           top_blocks, idx_block, off, m, s);
            p::q4_qsa_attend(dq.as() + size_t(off) * hq, k16, v16, kq, vq,
                             dsel_ids.as<int32_t>(), sel_cap, dsel_cnt.as<int32_t>(),
                             dout_unsplit.as() + size_t(off) * hq, dscore.as(), score_floats,
                             dim, n_head, n_kv, m, scale, 0, s);
        }

        // Path B: Chunk-0 FlashAttention split: [0, 2048) dense attend_batch + [2048, 4096) QSA
        ck(g::memset_async(dout_split.ptr, 0xFF, size_t(n) * hq * sizeof(float), s));
        p::attend_batch(nullptr, dq.as(), k16, v16, 0, n_dense, dscore.as(), score_floats, nullptr,
                        dout_split.as(), dim, n_head, n_kv, scale, s, 0, 0, false, kq, vq, nullptr, nullptr, 0);
        for (int off = n_dense; off < n; off += n_dense) {
            const int m = std::min(n_dense, n - off);
            p::q4_qsa_score(diq.as() + size_t(off) * iq, d_idx_pool.as(), dscore.as(), max_blocks, max_blocks,
                            idx_heads, idx_dim, idx_block, off, m, s);
            p::q4_qsa_topk(dscore.as(), max_blocks, dsel_ids.as<int32_t>(), sel_cap, dsel_cnt.as<int32_t>(),
                           top_blocks, idx_block, off, m, s);
            p::q4_qsa_attend(dq.as() + size_t(off) * hq, k16, v16, kq, vq,
                             dsel_ids.as<int32_t>(), sel_cap, dsel_cnt.as<int32_t>(),
                             dout_split.as() + size_t(off) * hq, dscore.as(), score_floats,
                             dim, n_head, n_kv, m, scale, 0, s);
        }
        ck(g::stream_synchronize(s));

        const size_t half_elems = size_t(n_dense) * hq;
        auto unsplit_all = dout_unsplit.read(size_t(n) * hq);
        auto split_all = dout_split.read(size_t(n) * hq);
        std::vector<float> unsplit_head(unsplit_all.begin(), unsplit_all.begin() + static_cast<std::ptrdiff_t>(half_elems));
        std::vector<float> split_head(split_all.begin(), split_all.begin() + static_cast<std::ptrdiff_t>(half_elems));
        std::vector<float> unsplit_tail(unsplit_all.begin() + static_cast<std::ptrdiff_t>(half_elems), unsplit_all.end());
        std::vector<float> split_tail(split_all.begin() + static_cast<std::ptrdiff_t>(half_elems), split_all.end());

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "chunk0_flash_split [0..2048) %s vs QSA", use_q8 ? "q8 " : "f16");
        bad += check_qsa_max_abs(split_head, unsplit_head, lbl, 5e-3f);
        std::snprintf(lbl, sizeof(lbl), "chunk0_flash_split [2048..4096) %s bit-exact", use_q8 ? "q8 " : "f16");
        bad += check_bit_exact(split_tail, unsplit_tail, lbl);
    }

    md::set_prefill_a10_for_test(-1);
    return bad;
}

// Optional --bench A/B suite: Dense m=2048 n=260/2048/12544.
void run_bench(g::Stream s, bool is_a10) {
    std::printf("\n=== Prefill A10 Dense A/B Microbenchmark (is_apple10=%d) ===\n", is_a10 ? 1 : 0);
    p::Mmq mmq;
    {
        const int m = 2048, n = 260, kk = 8192;
        auto qm = make_quant_matrix(8, n, kk, 0xB201ULL, false);
        auto x = rand_values(size_t(m) * size_t(kk), 0.65f, 0xB202ULL);
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(m, kk)), dy(size_t(m) * size_t(n) * 4);
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, s);
        ck(g::stream_synchronize(s));
        const double flops = 2.0 * double(m) * double(n) * double(kk);
        const int iters = 10;

        auto time_mmq = [&](const char* tag) {
            for (int it = 0; it < 2; ++it) {
                mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy.as(), n, s);
            }
            ck(g::stream_synchronize(s));
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, dy.as(), n, s);
            }
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            std::printf("  Dense down_inject 2048x260x8192 (%-16s): %7.3f ms (%6.2f TFLOP/s)\n",
                        tag, ms, (flops / (ms * 1e-3)) / 1e12);
        };

        md::set_prefill_a10_for_test(0, 0, false);
        md::set_dense_i8_mode(0);
        time_mmq("half_legacy");

        md::set_prefill_a10_for_test(1, 1, !is_a10);
        md::set_dense_i8_mode(0);
        time_mmq("half_a10_64_64");

        md::set_dense_i8_mode(-1);
        const std::pair<md::DenseI8RowTile, const char*> i8_tiles[] = {
            {md::DenseI8RowTile::T64x32,        "i8_64_32"},
            {md::DenseI8RowTile::T64x64,        "i8_64_64"},
            {md::DenseI8RowTile::T128x64,       "i8_128_64"},
            {md::DenseI8RowTile::SplitK2_64x64, "i8_sk2_64_64"},
            {md::DenseI8RowTile::SplitK2_128x64,"i8_sk2_128_64"},
        };
        for (const auto& [tile, label] : i8_tiles) {
            md::set_dense_i8_row_tile_for_test(tile);
            time_mmq(label);
        }
        md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    }

    struct BenchShape { int m, n, k; const char* name; };
    const BenchShape bshapes[] = {
        {2048, 2048,  4096, "wo_2048x2048x4096"},
        {2048, 12544, 2048, "wqkv_2048x12544x2048"},
    };
    for (const auto& bs : bshapes) {
        auto qm = make_quant_matrix(8, bs.n, bs.k, 0xB300ULL + uint64_t(bs.n), false);
        auto x = rand_values(size_t(bs.m) * size_t(bs.k), 0.65f, 0xB301ULL + uint64_t(bs.n));
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer dx(x), qx(p::Mmq::q8_bytes(bs.m, bs.k)), dy(size_t(bs.m) * size_t(bs.n) * 4);
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, bs.k, bs.k, bs.m, s);
        ck(g::stream_synchronize(s));
        const double flops = 2.0 * double(bs.m) * double(bs.n) * double(bs.k);
        double ms_mode[2] = {0.0, 0.0};
        for (int mode : {0, 1}) {
            md::set_prefill_a10_for_test(mode, mode, !is_a10);
            md::set_dense_i8_mode(mode ? -1 : 0);
            for (int it = 0; it < 2; ++it) {
                mmq.mul(dw.ptr, 8, bs.n, bs.k, 0, 1, qx.ptr, nullptr, nullptr, bs.m, bs.m, dy.as(), bs.n, s);
            }
            ck(g::stream_synchronize(s));
            const int iters = 6;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                mmq.mul(dw.ptr, 8, bs.n, bs.k, 0, 1, qx.ptr, nullptr, nullptr, bs.m, bs.m, dy.as(), bs.n, s);
            }
            ck(g::stream_synchronize(s));
            const auto t1 = std::chrono::steady_clock::now();
            ms_mode[mode] = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            std::printf("  Dense %-22s (%-8s): %7.3f ms (%6.2f TFLOP/s)\n",
                        bs.name, mode ? "i8_a10" : "fp16",
                        ms_mode[mode], (flops / (ms_mode[mode] * 1e-3)) / 1e12);
        }
        std::printf("  -> Dense %s speedup: %.2fx\n", bs.name, ms_mode[0] / ms_mode[1]);
    }

    md::set_dense_i8_row_tile_for_test(md::DenseI8RowTile::Auto);
    md::set_prefill_a10_for_test(-1);
    md::set_dense_i8_mode(-1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    md::allow_mm_rows(true);

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a10 = std::string_view(prop.gcnArchName) == "apple10";
    std::printf("Device: %s (gcnArchName=%s, is_apple10=%d, gpu_cores=%d)\n",
                prop.name, prop.gcnArchName, is_a10 ? 1 : 0, md::hw_topo().gpu_cores);

    int bad = 0;
    bad += test_startup_gate_and_zero_vram(is_a10);
    bad += test_policy_and_ablation();

    if (md::mm_backend() != md::MmBackend::Metal4Mpp || !md::mm_rows(512)) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }

    bad += test_compile_pipelines();
    bad += test_dense_prefill_a10_parity(s, is_a10);
    bad += test_dense_i8_splitk_small_n_and_quant128(s);
    bad += test_chunk0_flash_split_parity(s);

    if (do_bench && bad == 0) {
        run_bench(s, is_a10);
    }

    ck(g::stream_destroy(s));
    std::printf("\npoly_prefill_a10_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad ? 1 : 0;
}
