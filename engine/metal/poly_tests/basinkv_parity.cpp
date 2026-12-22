// metal/poly_tests/basinkv_parity.cpp - Comprehensive Apple Silicon Metal GPU parity tests for BasinKV.
// Mirrors engine/src/poly/basinkv_test.cu plus 4096-token (> 2048 resident) steady-state, GQA kMean, and Inkling 2 hot_cap checks.
#include "basinkv.hpp"
#include "inkling2_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;
namespace gpu = strata::gpu;

namespace {

int g_failures = 0;

void check_gpu(gpu::Error err, const char* what) {
    if (err != gpu::kSuccess) {
        std::fprintf(stderr, "METAL ERROR (%s): %s\n", what, gpu::error_string(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
        ++g_failures;
    } catch (const std::exception&) {
    }
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    _Float16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
}

inline float round_f32_via_f16(float x) noexcept {
    const _Float16 f16 = static_cast<_Float16>(x);
    return static_cast<float>(f16);
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.metal
void fwht_block_f64(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int i = 0; i < n; ++i) v[i] *= inv;
}

void wht_forward_f64(const std::vector<double>& in, const std::vector<float>& signs, std::vector<double>& out) {
    const int D = static_cast<int>(in.size());
    out.resize(D);
    for (int i = 0; i < D; ++i) out[i] = in[i] * static_cast<double>(signs[i]);
    if (D == 64 || D == 128 || D == 256 || D == 512) {
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

void verify_page_table_invariants(BasinKvPool& pool, int32_t layer, const char* label) {
    const auto& cfg = pool.config();
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t sl = pool.seq_len(layer);
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g);

    for (int32_t h = 0; h < H; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * W;
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        for (int32_t s = 0; s < W; ++s) {
            int32_t b = g[s];
            if (b != -1) {
                if (b < 0 || b >= M || c[b] != s) {
                    std::fprintf(stderr, "FAIL [%s]: g2c[%d][%d]=%d but c2g[%d][%d]=%d\n",
                                 label, h, s, b, h, b, (b >= 0 && b < M) ? c[b] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t s = c[b];
            if (s != -1) {
                if (s < 0 || s >= W || g[s] != b) {
                    std::fprintf(stderr, "FAIL [%s]: c2g[%d][%d]=%d but g2c[%d][%d]=%d\n",
                                 label, h, b, s, h, s, (s >= 0 && s < W) ? g[s] : -999);
                    ++g_failures;
                    return;
                }
            }
        }
        if (sl > cfg.resident_tokens()) {
            for (int32_t s = 0; s < W; ++s) {
                if (g[s] < 0) {
                    std::fprintf(stderr, "FAIL [%s]: hole at head=%d slot=%d (seq_len=%d)\n", label, h, s, sl);
                    ++g_failures;
                    return;
                }
            }
            for (int32_t s = 0; s < cfg.sink_blocks; ++s) {
                if (g[s] != s) {
                    std::fprintf(stderr, "FAIL [%s]: sink slot %d corrupted (%d)\n", label, s, g[s]);
                    ++g_failures;
                    return;
                }
            }
        }
    }
}

// ---- Test 0: Config validation, footprint estimation, GPU availability & UVA flag ----
void test_config_and_footprint() {
    std::printf("Test 0: Config validation, footprint estimation & Metal GPU availability...\n");
    expect_true(basinkv_gpu_available(), "basinkv_gpu_available() == true on Metal");

    BasinKvConfig cfg;
    cfg.n_layers = 10;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.max_seq_len = 131072;
    basinkv_validate_config(cfg);
    expect_true(std::fabs(cfg.effective_alpha() - 0.25f) < 1e-6f, "auto alpha for D=256 is 0.25");
    expect_true(cfg.resident_tokens() == 2048, "default resident_tokens=2048");

    const BasinKvFootprint fp = basinkv_estimate_footprint(cfg);
    expect_true(fp.gpu_hot_kv_bytes == 40ULL * 1024ULL * 1024ULL, "10-layer Qwen4 hot slab == 40 MiB");
    expect_true(fp.gpu_total_bytes < 140ULL * 1024ULL * 1024ULL, "10-layer 128K Quest GPU total < 140 MiB");

    BasinKvConfig bad = cfg;
    bad.n_head_q = 15;
    expect_throws([&] { basinkv_validate_config(bad); }, "invalid GQA ratio throws");

    BasinKvConfig small;
    small.n_layers = 1;
    small.n_head_q = 8;
    small.n_head_kv = 2;
    small.head_dim = 64;
    small.max_seq_len = 512;
    small.sink_blocks = 2;
    small.sparse_blocks = 10;
    small.local_blocks = 4;
    BasinKvPool pool;
    pool.init(small);
    expect_true(pool.is_initialized(), "pool initialized");
    expect_true(pool.is_using_uva(), "Metal UMA enables zero-copy UVA by default");
    expect_true(pool.footprint().gpu_total_bytes == basinkv_estimate_footprint(small).gpu_total_bytes,
                "pool.footprint() matches basinkv_estimate_footprint()");
    pool.destroy();
    expect_true(!pool.is_initialized(), "pool destroyed cleanly");
}

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity (D=64, 128, 256; kMax & kMean)...\n");
    for (int D : {64, 128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            for (BasinGqaReduce gqa : {BasinGqaReduce::kMax, BasinGqaReduce::kMean}) {
                if (D == 64 && alpha == 1.0f && gqa == BasinGqaReduce::kMean) continue;
                BasinKvConfig cfg;
                cfg.n_layers = 1;
                cfg.n_head_q = 16;
                cfg.n_head_kv = 2;
                cfg.head_dim = D;
                cfg.rope_dim = std::min(64, D);
                cfg.block_size = 16;
                cfg.sink_blocks = 2;
                cfg.sparse_blocks = 10;
                cfg.local_blocks = 4;
                cfg.max_seq_len = 512;
                cfg.quest_alpha = alpha;
                cfg.gqa_reduce = gqa;
                cfg.index_mode = BasinIndexMode::kQuestInt8;
                cfg.host_quant = BasinHostQuant::kInt8;

                BasinKvPool pool;
                pool.init(cfg);

                std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2) + static_cast<int>(gqa) * 100);
                std::normal_distribution<float> nd(0.0f, 1.5f);
                const int32_t seq_len = 480;   // 30 full blocks
                const int32_t Hk = cfg.n_head_kv;
                const int32_t Hq = cfg.n_head_q;
                std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
                std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
                for (size_t i = 0; i < h_k.size(); ++i) {
                    h_k[i] = nd(rng);
                    h_v[i] = nd(rng);
                }
                // Adversarial values in block 5: near-zero, identical, large magnitude
                for (int t = 0; t < 16; ++t) {
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                    h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
                }

                float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
                check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t1 dk");
                check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t1 dv");
                check_gpu(gpu::malloc_device(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
                check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
                check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d k");
                check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d v");

                pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
                check_gpu(gpu::device_synchronize(), "t1 sync prefill");

                std::vector<int8_t> qmin, qmax;
                std::vector<float> smin, smax;
                pool.read_quest_index(0, qmin, qmax, smin, smax);
                const int32_t M = cfg.max_blocks();
                const int32_t n_blks = seq_len / cfg.block_size;
                int bound_violations = 0;
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = 0; b < n_blks; ++b) {
                        const int64_t bidx = static_cast<int64_t>(h) * M + b;
                        const float smn = smin[bidx], smx = smax[bidx];
                        for (int32_t d = 0; d < D; ++d) {
                            float mn = std::numeric_limits<float>::infinity();
                            float mx = -std::numeric_limits<float>::infinity();
                            for (int32_t t = 0; t < cfg.block_size; ++t) {
                                float orig = h_k[(static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d];
                                float f16 = round_f32_via_f16(orig);
                                mn = std::min(mn, f16);
                                mx = std::max(mx, f16);
                            }
                            const float rmin = static_cast<float>(qmin[bidx * D + d]) * smn;
                            const float rmax = static_cast<float>(qmax[bidx * D + d]) * smx;
                            if (rmin > mn + 1e-6f || rmax < mx - 1e-6f) ++bound_violations;
                        }
                    }
                }
                expect_true(bound_violations == 0, "Quest INT8 outward rounding has zero violations");

                std::vector<float> h_q(static_cast<size_t>(Hq) * D);
                for (float& x : h_q) x = nd(rng);
                check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t1 h2d q");
                pool.score_layer_f32(0, d_q, d_scores);
                check_gpu(gpu::device_synchronize(), "t1 score sync");

                std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
                check_gpu(gpu::memcpy_sync(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), gpu::kDeviceToHost), "t1 d2h s");

                const int32_t elig_start = cfg.sink_blocks;
                const int32_t elig_end = n_blks - cfg.local_blocks;
                const int32_t G = Hq / Hk;
                double max_err = 0.0;
                for (int32_t h = 0; h < Hk; ++h) {
                    for (int32_t b = elig_start; b < elig_end; ++b) {
                        const int64_t bidx = static_cast<int64_t>(h) * M + b;
                        double agg = (gqa == BasinGqaReduce::kMax) ? -std::numeric_limits<double>::infinity() : 0.0;
                        for (int32_t g = 0; g < G; ++g) {
                            const float* qp = h_q.data() + static_cast<size_t>(h * G + g) * D;
                            double acc_max = 0.0, acc_min = 0.0;
                            for (int32_t d = 0; d < D; ++d) {
                                double qv = qp[d];
                                double qa = std::fabs(qv);
                                double wp = 0.5 * (qv + static_cast<double>(alpha) * qa);
                                double wm = 0.5 * (qv - static_cast<double>(alpha) * qa);
                                acc_max += wp * static_cast<double>(qmax[bidx * D + d]);
                                acc_min += wm * static_cast<double>(qmin[bidx * D + d]);
                            }
                            double sc = acc_max * static_cast<double>(smax[bidx]) + acc_min * static_cast<double>(smin[bidx]);
                            if (gqa == BasinGqaReduce::kMax) agg = std::max(agg, sc);
                            else agg += sc;
                        }
                        if (gqa == BasinGqaReduce::kMean) agg /= static_cast<double>(G);
                        max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - agg));
                    }
                }
                expect_true(max_err < 1e-3, "Quest shrunk-box Metal GPU score matches FP64 reference");

                gpu::free_device(d_scores);
                gpu::free_device(d_q);
                gpu::free_device(d_v);
                gpu::free_device(d_k);
            }
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity across ALL WHT head_dims ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 192, 256, 320, 512)...\n");
    for (int D : {64, 128, 192, 256, 320, 512}) {
        const BasinGqaReduce gqa = (D == 192) ? BasinGqaReduce::kMean : BasinGqaReduce::kMax;
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = D;
        cfg.rope_dim = std::min(64, D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.sphere_beta = 0.10f;
        cfg.gqa_reduce = gqa;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);

        std::mt19937 rng(777 + D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int32_t seq_len = 480;
        const int32_t Hk = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        std::vector<float> h_k(static_cast<size_t>(seq_len) * Hk * D);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * Hk * D);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        // Plant an aligned needle block at block 10
        const int32_t G = Hq / Hk;
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    float qsum = 0.0f;
                    for (int32_t g = 0; g < G; ++g) qsum += h_q[static_cast<size_t>(h * G + g) * D + d];
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        (gqa == BasinGqaReduce::kMean) ? (2.0f * qsum) : (3.5f * h_q[static_cast<size_t>(h * G) * D + d]);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_gpu(gpu::device_synchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), gpu::kDeviceToHost), "t2 d2h");

        const int32_t M = cfg.max_blocks();
        const int32_t elig_start = cfg.sink_blocks;
        const int32_t elig_end = (seq_len / cfg.block_size) - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_blk = -1;
            float best_sc = -std::numeric_limits<float>::infinity();
            for (int32_t b = elig_start; b < elig_end; ++b) {
                float sc = gpu_scores[static_cast<size_t>(h) * M + b];
                if (sc > best_sc) { best_sc = sc; best_blk = b; }
            }
            expect_true(best_blk == 10, "SphereIndex ranks planted needle block #1");
        }

        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        double max_err = 0.0;
        for (int32_t h = 0; h < Hk; ++h) {
            std::vector<std::vector<double>> q_rot(G);
            std::vector<double> qn_rope(G, 0.0), qn_nope(G, 0.0);
            for (int32_t g = 0; g < G; ++g) {
                std::vector<double> qd(D);
                for (int32_t d = 0; d < D; ++d) {
                    qd[d] = h_q[static_cast<size_t>(h * G + g) * D + d];
                    if (d < cfg.effective_rope_dim()) qn_rope[g] += qd[d] * qd[d];
                    else qn_nope[g] += qd[d] * qd[d];
                }
                qn_rope[g] = std::sqrt(qn_rope[g]);
                qn_nope[g] = std::sqrt(qn_nope[g]);
                wht_forward_f64(qd, signs, q_rot[g]);
            }
            for (int32_t b = elig_start; b < elig_end; ++b) {
                const int64_t bidx = static_cast<int64_t>(h) * M + b;
                const double sc_scale = scales[bidx];
                const double r_rope = f16_bits_to_f32(radii_f16[bidx * 2 + 0]);
                const double r_nope = f16_bits_to_f32(radii_f16[bidx * 2 + 1]);
                double agg = (gqa == BasinGqaReduce::kMax) ? -std::numeric_limits<double>::infinity() : 0.0;
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    if (gqa == BasinGqaReduce::kMax) agg = std::max(agg, val);
                    else agg += val;
                }
                if (gqa == BasinGqaReduce::kMean) agg /= static_cast<double>(G);
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - agg));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex Metal GPU score matches FP64 WHT-INT4 reference");

        gpu::free_device(d_scores);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + admitted counter ----
void test_topk_successor_eviction() {
    std::printf("Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 6;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = true;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_gpu(gpu::malloc_device(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_gpu(gpu::malloc_device(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_gpu(gpu::memcpy_sync(d_k, zeros.data(), zeros.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, zeros.data(), zeros.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_gpu(gpu::device_synchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5]  = std::numeric_limits<float>::quiet_NaN();
        row[6]  = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;
        row[11] = -5.0f;    // must be boosted by 1-hop successor co-fetch
        row[20] = 50.0f;
        row[21] = -2.0f;
        row[25] = 50.0f;    // tied with 20
    }
    check_gpu(gpu::memcpy_sync(d_scores, scores.data(), scores.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_gpu(gpu::device_synchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");
    const uint64_t adm1 = pool.read_admitted_count(0);
    expect_true(adm1 > 0, "admitted_counter incremented on misses");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect 10 & 11, admit 15 & 16
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_gpu(gpu::memcpy_sync(d_scores, scores.data(), scores.size() * sizeof(float), gpu::kHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_gpu(gpu::device_synchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");
    expect_true(pool.read_admitted_count(0) > adm1, "admitted_counter increased after second selection");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    gpu::free_device(d_scores);
    gpu::free_device(d_v);
    gpu::free_device(d_k);

    // 3b: Multi-iteration Top-K & LRS eviction with sparse_blocks > 256 (s_cnt = 300, P = 512)
    {
        BasinKvConfig big;
        big.n_layers = 1;
        big.n_head_q = 4;
        big.n_head_kv = 2;
        big.head_dim = 64;
        big.block_size = 16;
        big.sink_blocks = 4;
        big.sparse_blocks = 300;
        big.local_blocks = 12;
        big.max_seq_len = 16384;
        big.transfer_cap = 16;
        BasinKvPool bpool;
        bpool.init(big);
        const int32_t bM = big.max_blocks();
        const int32_t b_seq = 12800; // 800 blocks -> elig [4..788), n_elig = 784 > s_cnt = 300
        std::vector<float> bz(static_cast<size_t>(b_seq) * big.n_head_kv * big.head_dim, 0.1f);
        float *bdk = nullptr, *bdv = nullptr, *bds = nullptr;
        check_gpu(gpu::malloc_device(&bdk, bz.size() * sizeof(float)), "t3b dk");
        check_gpu(gpu::malloc_device(&bdv, bz.size() * sizeof(float)), "t3b dv");
        check_gpu(gpu::malloc_device(&bds, static_cast<size_t>(big.n_head_kv) * bM * sizeof(float)), "t3b ds");
        check_gpu(gpu::memcpy_sync(bdk, bz.data(), bz.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d k");
        check_gpu(gpu::memcpy_sync(bdv, bz.data(), bz.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d v");
        bpool.append_prefill_chunk_f32(0, bdk, bdv, 0, b_seq);

        std::vector<float> bsc(static_cast<size_t>(big.n_head_kv) * bM, 0.5f);
        for (int32_t h = 0; h < big.n_head_kv; ++h) {
            float* row = bsc.data() + static_cast<size_t>(h) * bM;
            for (int32_t b = 4; b < 788; ++b) row[b] = static_cast<float>((b * 37) % 100) * 0.01f;
            row[100] = 200.0f;
            row[101] = -10.0f;
            row[350] = 150.0f;
        }
        check_gpu(gpu::memcpy_sync(bds, bsc.data(), bsc.size() * sizeof(float), gpu::kHostToDevice), "t3b h2d s");
        bpool.run_select_from_scores(0, bds, 4, 788, 5, 16);
        check_gpu(gpu::device_synchronize(), "t3b sync");
        verify_page_table_invariants(bpool, 0, "t3b_sparse300");

        std::vector<int32_t> bg2c, bc2g;
        bpool.read_page_tables(0, bg2c, bc2g);
        for (int32_t h = 0; h < big.n_head_kv; ++h) {
            const int32_t* c = bc2g.data() + static_cast<size_t>(h) * bM;
            expect_true(c[100] >= big.sink_blocks && c[100] < big.local_slot_start(), "s_cnt=300: block 100 admitted");
            expect_true(c[101] >= big.sink_blocks && c[101] < big.local_slot_start(), "s_cnt=300: successor 101 co-fetched");
            expect_true(c[350] >= big.sink_blocks && c[350] < big.local_slot_start(), "s_cnt=300: block 350 admitted");
        }
        gpu::free_device(bds);
        gpu::free_device(bdv);
        gpu::free_device(bdk);
    }
}

// ---- Test 4: Short-context (<= resident) 100% BIT-IDENTICAL hot slab & attend() vs dense FP16 ----
void test_short_context_bit_identical() {
    std::printf("Test 4: Short-context 100%% bit-identical parity vs dense FP16 store_f16 + attend()...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16, resident = 256
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 200;
    const int32_t decode_n = 56;   // total = 256 == resident
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_gpu(gpu::malloc_device(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_gpu(gpu::malloc_device(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_gpu(gpu::malloc_device(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_gpu(gpu::malloc_device(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t4 h2d q");

    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, nullptr, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, nullptr, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_gpu(gpu::device_synchronize(), "t4 sync");

    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_gpu(gpu::memcpy_sync(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h dk");
    check_gpu(gpu::memcpy_sync(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h bk");
    check_gpu(gpu::memcpy_sync(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h dv");
    check_gpu(gpu::memcpy_sync(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_gpu(gpu::memcpy_sync(od.data(), d_out_dense, od.size() * sizeof(uint32_t), gpu::kDeviceToHost), "t4 d2h od");
    check_gpu(gpu::memcpy_sync(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), gpu::kDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    gpu::free_device(d_dense_v);
    gpu::free_device(d_dense_k);
    gpu::free_device(d_out_basin);
    gpu::free_device(d_out_dense);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 5: Long-context steady state (seq_len = 4096 > 2048 resident, UVA & staged fallback) ----
void test_long_context_4096(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context 4096 (> 2048 resident) steady-state gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    basinkv_partition_window(2048, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
    cfg.max_seq_len = 4608;
    cfg.transfer_cap = 8;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");
    else expect_true(pool.is_using_uva(), "UMA zero-copy UVA active");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 4050;  // multi-chunk prefill with non-aligned chunk boundary
    const int32_t decode_n  = 46;    // reaches seq_len = 4096 (> 2048 resident), crosses 3 block boundaries
    const int32_t total_n   = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a cold needle at block 40 (tokens 640..655) with known distinct V values
    const int32_t needle_blk = 40;
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(needle_blk * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_gpu(gpu::malloc_device(&d_mk, static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)), "t5 dmk");
    check_gpu(gpu::malloc_device(&d_mv, static_cast<size_t>(256) * kv_stride * sizeof(uint16_t)), "t5 dmv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t5 h2d q");

    // Multi-chunk prefill crossing non-block boundaries (1500 + 1500 + 1050 = 4050)
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 1500);
    pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(1500) * kv_stride,
                                  d_v + static_cast<size_t>(1500) * kv_stride, 1500, 1500);
    pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(3000) * kv_stride,
                                  d_v + static_cast<size_t>(3000) * kv_stride, 3000, 1050);
    verify_page_table_invariants(pool, 0, "t5_after_prefill_4050");

    // Materialize a slice spanning flushed + open-tail rows (3900..4050)
    pool.materialize_range_f16(0, 3900, 150, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t5 mat sync");
    std::vector<uint16_t> mk(static_cast<size_t>(150) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t5 d2h mk");
    const float mat_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.60f : 0.04f;
    float max_mat_err = 0.0f;
    for (size_t i = 0; i < mk.size(); ++i) {
        max_mat_err = std::max(max_mat_err,
                               std::fabs(f16_bits_to_f32(mk[i]) - h_k[static_cast<size_t>(3900) * kv_stride + i]));
    }
    expect_true(max_mat_err < mat_tol, "materialize_range_f16 accurate at 4050 tokens");

    pool.submit_lookahead_f32(0, d_q);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    pool.sync_background();
    expect_true(pool.seq_len(0) == 4096, "seq_len reached 4096");
    verify_page_table_invariants(pool, 0, "t5_after_decode_4096");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s_needle = c2g[static_cast<size_t>(h) * cfg.max_blocks() + needle_blk];
        const int32_t s_succ   = c2g[static_cast<size_t>(h) * cfg.max_blocks() + needle_blk + 1];
        expect_true(s_needle >= cfg.sink_blocks && s_needle < cfg.local_slot_start(),
                    "cold needle block 40 gathered to GPU hot slab");
        expect_true(s_succ >= cfg.sink_blocks && s_succ < cfg.local_slot_start(),
                    "needle successor block 41 co-fetched to GPU hot slab");
        if (s_needle >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s_needle * cfg.block_size + t) * Hk + h) * D + d;
                    float got = f16_bits_to_f32(hot_v[off]);
                    float ref = (d % 2 == 0) ? 1.25f : -0.75f;
                    float diff = got - ref;
                    max_v_err = std::max(max_v_err, std::fabs(diff));
                    sq_err += static_cast<double>(diff) * diff;
                    dot += static_cast<double>(got) * ref;
                    n_got += static_cast<double>(got) * got;
                    n_ref += static_cast<double>(ref) * ref;
                }
            }
            const float rmse = static_cast<float>(std::sqrt(sq_err / static_cast<double>(total_v)));
            const float cos_sim = static_cast<float>(dot / (std::sqrt(n_got) * std::sqrt(n_ref)));
            expect_true(max_v_err < v_max_tol && rmse < v_rmse_tol && cos_sim > 0.985f,
                        "gathered needle V matches original within quant tolerance");
        }
    }

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 6: Metal Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_metal_graph_replay(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool use_d_pos_ptr = true) {
    std::printf("Test 6: Metal Graph capture & replay across resident + block boundaries (idx=%s, host=%s, d_pos=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), use_d_pos_ptr ? "ext" : "internal");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    expect_true(graph_pool.is_using_uva(), "graph_pool uses UMA zero-copy UVA");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256
    const int32_t steps = 64;        // pos=240..303: crosses 256 (linear->sparse!) + 272 + 288

    std::mt19937 rng(202604 + static_cast<int>(idx_mode) * 17);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_gpu(gpu::malloc_device(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_gpu(gpu::malloc_device(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_gpu(gpu::malloc_device(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_gpu(gpu::malloc_device(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_gpu(gpu::malloc_device(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t6 dpos");

    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_gpu(gpu::stream_synchronize(st), "t6 prefill sync");

    // Capture ONE fixed Metal graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    check_gpu(gpu::begin_capture(st), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, use_d_pos_ptr ? d_pos : nullptr, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, nullptr, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t6 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t6 instantiate");
    gpu::graph_destroy(graph);

    float max_diff = 0.0f;
    bool eff_pos_ok = true;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off  = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               nullptr, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps)
        check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t6 pos");
        check_gpu(gpu::memcpy_async(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t6 ck");
        check_gpu(gpu::memcpy_async(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t6 cv");
        check_gpu(gpu::memcpy_async(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), gpu::kDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t6 launch");

        long long got_eff = -1;
        check_gpu(gpu::memcpy_async(&got_eff, graph_pool.d_eff_pos(0), sizeof(long long), gpu::kDeviceToHost, st), "t6 eff");
        check_gpu(gpu::memcpy_async(oe.data(), d_out_e, oe.size() * sizeof(float), gpu::kDeviceToHost, st), "t6 d2h oe");
        check_gpu(gpu::memcpy_async(og.data(), d_out_g, og.size() * sizeof(float), gpu::kDeviceToHost, st), "t6 d2h og");
        check_gpu(gpu::stream_synchronize(st), "t6 step sync");

        if (got_eff != eager_pool.effective_pos(pos)) eff_pos_ok = false;
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(eff_pos_ok, "d_eff_pos updated accurately on every graph replay step");
    expect_true(max_diff < 1e-4f, "Metal graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos);
    gpu::free_device(d_out_g);
    gpu::free_device(d_out_e);
    gpu::free_device(d_cur_q);
    gpu::free_device(d_cur_v);
    gpu::free_device(d_cur_k);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 7: Materialize, Truncate (short, intra-tail, cross-block), Reset, Export/Import FP16 ----
void test_truncate_materialize_export_import() {
    std::printf("Test 7: Materialize, truncate, reset, and export/import FP16 rows...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;    // W = 16 (256 hot tokens)
    cfg.max_seq_len = 1024;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t total_n = 407;   // 25 full blocks + 7 open-tail rows

    std::mt19937 rng(55511);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = ud(rng);
        h_v[i] = ud(rng);
    }

    float *d_k = nullptr, *d_v = nullptr;
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_gpu(gpu::malloc_device(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_gpu(gpu::malloc_device(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t7 h2d v");

    // 7a: Short-context lossless truncate_layer check
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 120);
    pool.truncate_layer(0, 75);
    expect_true(pool.seq_len(0) == 75, "short-context truncate_layer sets seq_len=75");
    pool.reset_layer(0);
    expect_true(pool.seq_len(0) == 0, "reset_layer clears seq_len");

    // 7b: Long-context prefill + materialize + intra-tail truncate + cross-block truncate
    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk");
    check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
        max_err = std::max(max_err, std::fabs(f16_bits_to_f32(mv[i]) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Intra-tail rollback (407 -> 403, same block 25)
    pool.truncate_layer(0, 403);
    expect_true(pool.seq_len(0) == 403, "intra-tail truncate sets seq_len=403");
    verify_page_table_invariants(pool, 0, "t7_after_intra_tail_truncate");

    // Cross-block rollback (403 -> 305)
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_gpu(gpu::device_synchronize(), "t7 mat2 sync");
    check_gpu(gpu::memcpy_sync(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), gpu::kDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(f16_bits_to_f32(mk[i]) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 8: Chunked attend() & attend_batch() with ml_out + merge_attn_piece() ----
void test_chunked_attention_ml_out() {
    std::printf("Test 8: Chunked attend() & attend_batch() with ml_out + merge_attn_piece() (FP16 & Q8_0, D=128 & D=256)...\n");
    struct Shape { int Hq, Hk, D; };
    const Shape shapes[] = {
        {8,  2, 128},
        {16, 2, 256},
    };
    constexpr int kTotalRows = 768;
    constexpr int kCuts[] = {0, 256, 512, kTotalRows};

    for (const Shape& sh : shapes) {
        const int Hq = sh.Hq, Hk = sh.Hk, D = sh.D;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const size_t kv_row = static_cast<size_t>(Hk) * D;
        const size_t q_row  = static_cast<size_t>(Hq) * D;
        const size_t s_row  = kv_row / 32;
        const int max_n = 128;

        std::mt19937 rng(8800u + static_cast<unsigned>(D));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h_k(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_v(static_cast<size_t>(kTotalRows) * kv_row);
        std::vector<float> h_q(static_cast<size_t>(max_n) * q_row);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = 2.0f * nd(rng);

        float *d_kf = nullptr, *d_vf = nullptr, *d_q = nullptr;
        uint16_t *d_k16 = nullptr, *d_v16 = nullptr;
        int8_t *d_kc = nullptr, *d_vc = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        float *d_ref = nullptr, *d_acc = nullptr, *d_piece = nullptr;
        float *d_acc_ml = nullptr, *d_piece_ml = nullptr;

        check_gpu(gpu::malloc_device(&d_kf, h_k.size() * sizeof(float)), "t8 dkf");
        check_gpu(gpu::malloc_device(&d_vf, h_v.size() * sizeof(float)), "t8 dvf");
        check_gpu(gpu::malloc_device(&d_q,  h_q.size() * sizeof(float)), "t8 dq");
        check_gpu(gpu::malloc_device(&d_k16, h_k.size() * sizeof(uint16_t)), "t8 dk16");
        check_gpu(gpu::malloc_device(&d_v16, h_v.size() * sizeof(uint16_t)), "t8 dv16");
        check_gpu(gpu::malloc_device(&d_kc, h_k.size() * sizeof(int8_t)), "t8 dkc");
        check_gpu(gpu::malloc_device(&d_vc, h_v.size() * sizeof(int8_t)), "t8 dvc");
        check_gpu(gpu::malloc_device(&d_ks, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dks");
        check_gpu(gpu::malloc_device(&d_vs, static_cast<size_t>(kTotalRows) * s_row * sizeof(uint16_t)), "t8 dvs");
        check_gpu(gpu::malloc_device(&d_ref,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 ref");
        check_gpu(gpu::malloc_device(&d_acc,      static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 acc");
        check_gpu(gpu::malloc_device(&d_piece,    static_cast<size_t>(max_n) * q_row * sizeof(float)), "t8 piece");
        check_gpu(gpu::malloc_device(&d_acc_ml,   static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 acc_ml");
        check_gpu(gpu::malloc_device(&d_piece_ml, static_cast<size_t>(max_n) * Hq * 2 * sizeof(float)), "t8 piece_ml");

        check_gpu(gpu::memcpy_sync(d_kf, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d k");
        check_gpu(gpu::memcpy_sync(d_vf, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d v");
        check_gpu(gpu::memcpy_sync(d_q,  h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t8 h2d q");

        store_f16(d_kf, d_k16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_f16(d_vf, d_v16, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_kf, d_kc, d_ks, static_cast<int>(kv_row), 0, kTotalRows, nullptr);
        store_q8(d_vf, d_vc, d_vs, static_cast<int>(kv_row), 0, kTotalRows, nullptr);

        for (bool use_q8 : {false, true}) {
            auto run_one = [&](bool use_batch, const float* q_ptr, int r0, int64_t pos, int n, bool whole,
                               float* out_ptr, float* ml_ptr) {
                const uint16_t* k16 = use_q8 ? nullptr : (d_k16 + static_cast<size_t>(r0) * kv_row);
                const uint16_t* v16 = use_q8 ? nullptr : (d_v16 + static_cast<size_t>(r0) * kv_row);
                const Kvq8 kq = use_q8 ? Kvq8{d_kc + static_cast<size_t>(r0) * kv_row,
                                              d_ks + static_cast<size_t>(r0) * s_row} : Kvq8{};
                const Kvq8 vq = use_q8 ? Kvq8{d_vc + static_cast<size_t>(r0) * kv_row,
                                              d_vs + static_cast<size_t>(r0) * s_row} : Kvq8{};
                if (use_batch) {
                    attend_batch(nullptr, q_ptr, k16, v16, pos, n, nullptr, 0, nullptr, out_ptr,
                                 D, Hq, Hk, scale, nullptr, 0, 0, whole, kq, vq,
                                 nullptr, nullptr, 0, nullptr, ml_ptr);
                } else {
                    attend(q_ptr, k16, v16, pos, n, nullptr, n, out_ptr,
                           D, Hq, Hk, scale, nullptr, 0, 0, whole, nullptr, 0, 0,
                           kq, vq, nullptr, 0, ml_ptr);
                }
            };

            // (a) Split attend() (n=8 < 32 -> poly_attention + poly_attention_join)
            // (b) Non-split attend() (n=40 >= 32 -> poly_attention)
            // (c) Flash attend_batch() (n=40, optimize=true -> poly_flash_g_*)
            // (d) Flash attend_batch() spanning chunk boundary (n=128 at pos=448 -> [448..576), optimize=true)
            // (e) Non-flash attend_batch() fallback (n=40, optimize=false -> attend(..., ml_out))
            struct Case { bool batch; bool opt; int n; int64_t pos; const char* tag; };
            const Case cases[] = {
                {false, false, 8,   kTotalRows - 8,  "attend_split"},
                {false, false, 40,  kTotalRows - 40, "attend_nonsplit"},
                {true,  true,  40,  kTotalRows - 40, "attend_batch_flash"},
                {true,  true,  128, 448,             "attend_batch_flash_span"},
                {true,  false, 40,  kTotalRows - 40, "attend_batch_fallback"},
            };

            const bool prev_opt = gpu::metal::optimize();
            for (const Case& c : cases) {
                gpu::metal::set_optimize(c.opt);
                const size_t n_vals = static_cast<size_t>(c.n) * q_row;
                run_one(c.batch, d_q, 0, c.pos, c.n, false, d_ref, nullptr);

                const int64_t total = c.pos + c.n;
                for (int p = 0; p < 3; ++p) {
                    const int r0 = kCuts[p];
                    if (r0 >= total) break;
                    const int m = static_cast<int>(std::min<int64_t>(total - r0, kCuts[p + 1] - r0));
                    const bool first_piece = (p == 0);
                    const int t0 = static_cast<int>(std::clamp<int64_t>(r0 - c.pos, 0, c.n));
                    const int t1 = static_cast<int>(std::clamp<int64_t>(r0 + m - c.pos, 0, c.n));
                    const int n_causal = t1 - t0;
                    const int n_full = c.n - t1;
                    if (n_causal > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t0) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t0) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t0) * q_row, r0, (c.pos + t0) - r0,
                                n_causal, false, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t0) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t0) * Hq,
                                             d_piece, d_piece_ml, n_causal, Hq, D, nullptr);
                        }
                    }
                    if (n_full > 0) {
                        float* dst_o  = first_piece ? (d_acc + static_cast<size_t>(t1) * q_row) : d_piece;
                        float* dst_ml = first_piece ? (d_acc_ml + 2 * static_cast<size_t>(t1) * Hq) : d_piece_ml;
                        run_one(c.batch, d_q + static_cast<size_t>(t1) * q_row, r0,
                                static_cast<int64_t>(m) - n_full, n_full, true, dst_o, dst_ml);
                        if (!first_piece) {
                            merge_attn_piece(d_acc + static_cast<size_t>(t1) * q_row,
                                             d_acc_ml + 2 * static_cast<size_t>(t1) * Hq,
                                             d_piece, d_piece_ml, n_full, Hq, D, nullptr);
                        }
                    }
                }
                check_gpu(gpu::device_synchronize(), "t8 sync");
                std::vector<float> h_ref(n_vals), h_acc(n_vals);
                check_gpu(gpu::memcpy_sync(h_ref.data(), d_ref, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h ref");
                check_gpu(gpu::memcpy_sync(h_acc.data(), d_acc, n_vals * sizeof(float), gpu::kDeviceToHost), "t8 d2h acc");

                float max_diff = 0.0f;
                bool any_nan = false;
                for (size_t i = 0; i < n_vals; ++i) {
                    if (!std::isfinite(h_acc[i])) any_nan = true;
                    max_diff = std::max(max_diff, std::fabs(h_acc[i] - h_ref[i]));
                }
                if (any_nan || max_diff >= 1e-3f) {
                    std::fprintf(stderr, "  t8 mismatch D=%d q8=%d case=%s max_diff=%.6e nan=%d\n",
                                 D, use_q8 ? 1 : 0, c.tag, max_diff, any_nan ? 1 : 0);
                }
                expect_true(!any_nan && max_diff < 1e-3f, "chunked ml_out + merge_attn_piece matches full attention (< 1e-3)");
            }

            // Empty-key piece sentinel check: whole=true with pos=-n -> hi = -1 < lo = 0 -> [-INFINITY, 0.0f], out=0.0f
            gpu::metal::set_optimize(true);
            for (bool use_batch : {false, true}) {
                const int n_emp = 8;
                run_one(use_batch, d_q, 0, -n_emp, n_emp, true, d_piece, d_piece_ml);
                check_gpu(gpu::device_synchronize(), "t8 empty sync");
                std::vector<float> emp_o(static_cast<size_t>(n_emp) * q_row);
                std::vector<float> emp_ml(static_cast<size_t>(n_emp) * Hq * 2);
                check_gpu(gpu::memcpy_sync(emp_o.data(), d_piece, emp_o.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp o");
                check_gpu(gpu::memcpy_sync(emp_ml.data(), d_piece_ml, emp_ml.size() * sizeof(float), gpu::kDeviceToHost), "t8 emp ml");
                bool emp_ok = true;
                for (float v : emp_o) if (v != 0.0f) emp_ok = false;
                for (size_t i = 0; i < emp_ml.size(); i += 2) {
                    if (!(std::isinf(emp_ml[i]) && emp_ml[i] < 0.0f) || emp_ml[i + 1] != 0.0f) emp_ok = false;
                }
                expect_true(emp_ok, "empty-key attention piece emits out=0 and ml=[-INFINITY, 0]");
            }
            gpu::metal::set_optimize(prev_opt);
        }

        gpu::free_device(d_piece_ml);
        gpu::free_device(d_acc_ml);
        gpu::free_device(d_piece);
        gpu::free_device(d_acc);
        gpu::free_device(d_ref);
        gpu::free_device(d_vs);
        gpu::free_device(d_ks);
        gpu::free_device(d_vc);
        gpu::free_device(d_kc);
        gpu::free_device(d_v16);
        gpu::free_device(d_k16);
        gpu::free_device(d_q);
        gpu::free_device(d_vf);
        gpu::free_device(d_kf);
    }
}

// ---- Test 9: cap_override=64 > cfg.transfer_cap=8 (UVA & non-UVA, eager / select / graph) ----
void test_cap_override_exceeds_transfer_cap(bool disable_uva) {
    std::printf("Test 9: cap_override=64 > cfg.transfer_cap=8 (seq_len=4096, uva=%s)...\n",
                disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    basinkv_partition_window(2048, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
    cfg.max_seq_len = 4096;
    cfg.transfer_cap = 8;
    cfg.index_mode = BasinIndexMode::kQuestInt8;
    cfg.host_quant = BasinHostQuant::kInt8;
    cfg.disable_uva = disable_uva;

    expect_true(cfg.resident_tokens() == 2048 && cfg.sparse_blocks == 112,
                "cap_override test uses resident_tokens=2048, sparse_blocks=112");

    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.is_using_uva() == !disable_uva, "cap_override test UVA mode matches config");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t seq_len = 4096;   // 256 blocks: sink=[0..3], cold=[4..131], initial sparse=[132..243], local=[244..255]
    const int32_t M = cfg.max_blocks();

    std::mt19937 rng(91001 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant 64 strongly aligned cold blocks [4..67] so a single cap_override=64 lookahead admits > 8 blocks/head.
    const int32_t G = Hq / Hk;
    for (int32_t b = 4; b < 68; ++b) {
        const float v_even = 0.5f + 0.01f * static_cast<float>(b);
        const float v_odd  = -0.25f - 0.01f * static_cast<float>(b);
        for (int32_t t = 0; t < cfg.block_size; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D + d;
                    h_k[idx] = 5.0f * h_q[static_cast<size_t>(h * G) * D + d];
                    h_v[idx] = (d % 2 == 0) ? v_even : v_odd;
                }
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t9 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t9 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t9 dq");
    check_gpu(gpu::malloc_device(&d_scores, static_cast<size_t>(Hk) * M * sizeof(float)), "t9 ds");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t9 h2d q");

    auto verify_gathered_cold_v = [&](const char* label) {
        std::vector<int32_t> g2c, c2g;
        pool.read_page_tables(0, g2c, c2g);
        std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
        check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), label);
        int32_t admitted_planted = 0;
        float max_v_err = 0.0f;
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t b = 4; b < 68; ++b) {
                const int32_t s = c2g[static_cast<size_t>(h) * M + b];
                if (s < cfg.sink_blocks || s >= cfg.local_slot_start()) continue;
                ++admitted_planted;
                const float v_even = 0.5f + 0.01f * static_cast<float>(b);
                const float v_odd  = -0.25f - 0.01f * static_cast<float>(b);
                for (int32_t t = 0; t < cfg.block_size; ++t) {
                    for (int32_t d = 0; d < D; ++d) {
                        const size_t off = (static_cast<size_t>(s * cfg.block_size + t) * Hk + h) * D + d;
                        const float got = f16_bits_to_f32(hot_v[off]);
                        const float ref = (d % 2 == 0) ? v_even : v_odd;
                        max_v_err = std::max(max_v_err, std::fabs(got - ref));
                    }
                }
            }
        }
        expect_true(admitted_planted > 8 * Hk, "cap_override=64 admitted > 8 planted cold blocks per head");
        expect_true(max_v_err < 0.03f, "cap_override=64 gathered cold V values accurately without corruption");
    };

    // 9a: submit_lookahead_f32(..., cap_override=64)
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    pool.submit_lookahead_f32(0, d_q, nullptr, /*cap_override=*/64);
    check_gpu(gpu::device_synchronize(), "t9a sync");
    verify_page_table_invariants(pool, 0, disable_uva ? "t9a_non_uva" : "t9a_uva");
    const uint64_t adm1 = pool.read_admitted_count(0);
    expect_true(adm1 > static_cast<uint64_t>(8 * Hk),
                "submit_lookahead_f32(cap_override=64) admitted > 8 blocks per head");
    verify_gathered_cold_v("t9a_hv");

    // 9b: run_select_from_scores(..., cap_override=64) targeting a disjoint set of 64 cold blocks [68..131]
    std::vector<float> h_scores(static_cast<size_t>(Hk) * M, 0.0f);
    for (int32_t h = 0; h < Hk; ++h) {
        float* row = h_scores.data() + static_cast<size_t>(h) * M;
        for (int32_t b = 68; b < 132; ++b) row[b] = 200.0f - static_cast<float>(b - 68);
    }
    check_gpu(gpu::memcpy_sync(d_scores, h_scores.data(), h_scores.size() * sizeof(float), gpu::kHostToDevice), "t9b h2d sc");
    pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, 244, /*step=*/50, /*cap_override=*/64);
    check_gpu(gpu::device_synchronize(), "t9b sync");
    verify_page_table_invariants(pool, 0, disable_uva ? "t9b_non_uva" : "t9b_uva");
    const uint64_t adm2 = pool.read_admitted_count(0);
    expect_true(adm2 - adm1 > static_cast<uint64_t>(8 * Hk),
                "run_select_from_scores(cap_override=64) admitted > 8 blocks per head");

    // 9c: submit_lookahead_graph_f32(..., cap_override=64)
    if (disable_uva) {
        expect_throws([&] { pool.submit_lookahead_graph_f32(0, d_q, nullptr, 64); },
                      "submit_lookahead_graph_f32 requires UVA in non-UVA mode");
    } else {
        pool.reset_all();
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        check_gpu(gpu::device_synchronize(), "t9c prefill sync");

        gpu::Stream st = nullptr;
        gpu::Graph graph = nullptr;
        gpu::GraphExec exec = nullptr;
        check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t9c stream");
        check_gpu(gpu::begin_capture(st), "t9c begin capture");
        pool.submit_lookahead_graph_f32(0, d_q, st, /*cap_override=*/64);
        pool.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &graph), "t9c end capture");
        check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t9c instantiate");
        gpu::graph_destroy(graph);

        pool.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t9c launch");
        check_gpu(gpu::stream_synchronize(st), "t9c sync");
        pool.sync_host_state(st);
        verify_page_table_invariants(pool, 0, "t9c_graph_uva");
        const uint64_t adm_g = pool.read_admitted_count(0, st);
        expect_true(adm_g > static_cast<uint64_t>(8 * Hk),
                    "submit_lookahead_graph_f32(cap_override=64) admitted > 8 blocks per head");
        verify_gathered_cold_v("t9c_hv");

        gpu::graph_exec_destroy(exec);
        gpu::stream_destroy(st);
    }

    gpu::free_device(d_scores);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- Test 10: Inkling 2 BasinKV Metal support (d_gpu_to_cpu, null-cache ink_qkv/win, hot_cap ink_attend) ----
void test_inkling2_basinkv_metal() {
    std::printf("Test 10: Inkling 2 BasinKV Metal (d_gpu_to_cpu, ink_qkv null cache, ink_attend hot_cap)...\n");
    const int Hq = 6, Hk = 2, D = 128, n_rel = 16, extent = 64;
    const int hot_cap = 256;  // W = 16 blocks, B = 16
    const int W = hot_cap / 16;

    // 10a. ink_qkv and ink_qkv_win with keys=nullptr, vals=nullptr match non-null cache call on Q/K/V/R/conv-state.
    {
        const int taps = 4, rows = 3;
        std::mt19937 rng(1001);
        std::normal_distribution<float> nd(0.f, 0.5f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };
        const auto h_q0 = make_vec(size_t(rows) * Hq * D);
        const auto h_r0 = make_vec(size_t(rows) * Hq * n_rel);
        const auto h_kr = make_vec(size_t(rows) * Hk * D);
        const auto h_vr = make_vec(size_t(rows) * Hk * D);
        const auto h_ks0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_vs0 = make_vec(size_t(taps - 1) * Hk * D);
        const auto h_kw = make_vec(size_t(Hk) * D * taps);
        const auto h_vw = make_vec(size_t(Hk) * D * taps);

        auto run_qkv = [&](bool win, bool null_cache, std::vector<float>& out_q, std::vector<float>& out_k,
                           std::vector<float>& out_v, std::vector<float>& out_r, std::vector<float>& out_ks) {
            const int nr = win ? rows : 1;
            float *dq = nullptr, *dr = nullptr, *dkr = nullptr, *dvr = nullptr;
            float *dks = nullptr, *dvs = nullptr, *dkw = nullptr, *dvw = nullptr;
            float *dk = nullptr, *dv = nullptr;
            uint16_t *dkeys = nullptr, *dvals = nullptr;
            check_gpu(gpu::malloc_device(&dq, size_t(nr) * Hq * D * sizeof(float)), "t10 q");
            check_gpu(gpu::malloc_device(&dr, size_t(nr) * Hq * n_rel * sizeof(float)), "t10 r");
            check_gpu(gpu::malloc_device(&dkr, size_t(nr) * Hk * D * sizeof(float)), "t10 kr");
            check_gpu(gpu::malloc_device(&dvr, size_t(nr) * Hk * D * sizeof(float)), "t10 vr");
            check_gpu(gpu::malloc_device(&dks, h_ks0.size() * sizeof(float)), "t10 ks");
            check_gpu(gpu::malloc_device(&dvs, h_vs0.size() * sizeof(float)), "t10 vs");
            check_gpu(gpu::malloc_device(&dkw, h_kw.size() * sizeof(float)), "t10 kw");
            check_gpu(gpu::malloc_device(&dvw, h_vw.size() * sizeof(float)), "t10 vw");
            check_gpu(gpu::malloc_device(&dk, size_t(nr) * Hk * D * sizeof(float)), "t10 k");
            check_gpu(gpu::malloc_device(&dv, size_t(nr) * Hk * D * sizeof(float)), "t10 v");
            if (!null_cache) {
                check_gpu(gpu::malloc_device(&dkeys, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 keys");
                check_gpu(gpu::malloc_device(&dvals, size_t(32) * Hk * D * sizeof(uint16_t)), "t10 vals");
            }
            check_gpu(gpu::memcpy_sync(dq, h_q0.data(), size_t(nr) * Hq * D * sizeof(float), gpu::kHostToDevice), "t10 h2d q");
            check_gpu(gpu::memcpy_sync(dr, h_r0.data(), size_t(nr) * Hq * n_rel * sizeof(float), gpu::kHostToDevice), "t10 h2d r");
            check_gpu(gpu::memcpy_sync(dkr, h_kr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d kr");
            check_gpu(gpu::memcpy_sync(dvr, h_vr.data(), size_t(nr) * Hk * D * sizeof(float), gpu::kHostToDevice), "t10 h2d vr");
            check_gpu(gpu::memcpy_sync(dks, h_ks0.data(), h_ks0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d ks");
            check_gpu(gpu::memcpy_sync(dvs, h_vs0.data(), h_vs0.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vs");
            check_gpu(gpu::memcpy_sync(dkw, h_kw.data(), h_kw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d kw");
            check_gpu(gpu::memcpy_sync(dvw, h_vw.data(), h_vw.size() * sizeof(float), gpu::kHostToDevice), "t10 h2d vw");

            InkQkv q{};
            q.q = dq; q.r = dr; q.kraw = dkr; q.vraw = dvr;
            q.kstate = dks; q.vstate = dvs; q.kw = dkw; q.vw = dvw;
            q.k = dk; q.v = dv; q.keys = dkeys; q.vals = dvals;
            q.n_head = Hq; q.n_kv = Hk; q.dim = D; q.n_rel = n_rel; q.taps = taps;
            q.pos = 5; q.qk_thr = 4.0f; q.rel_thr = 4.0f; q.alpha = 0.0f; q.floor = 1.0f; q.eps = 1e-6f;
            if (win) ink_qkv_win(q, nr, nullptr, nullptr, 0, 0, nullptr);
            else ink_qkv(q, nullptr);
            check_gpu(gpu::device_synchronize(), "t10 qkv sync");

            out_q.resize(size_t(nr) * Hq * D);
            out_k.resize(size_t(nr) * Hk * D);
            out_v.resize(size_t(nr) * Hk * D);
            out_r.resize(size_t(nr) * Hq * n_rel);
            out_ks.resize(h_ks0.size());
            check_gpu(gpu::memcpy_sync(out_q.data(), dq, out_q.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h q");
            check_gpu(gpu::memcpy_sync(out_k.data(), dk, out_k.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h k");
            check_gpu(gpu::memcpy_sync(out_v.data(), dv, out_v.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h v");
            check_gpu(gpu::memcpy_sync(out_r.data(), dr, out_r.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h r");
            check_gpu(gpu::memcpy_sync(out_ks.data(), dks, out_ks.size() * sizeof(float), gpu::kDeviceToHost), "t10 d2h ks");

            if (dvals) gpu::free_device(dvals);
            if (dkeys) gpu::free_device(dkeys);
            gpu::free_device(dv); gpu::free_device(dk);
            gpu::free_device(dvw); gpu::free_device(dkw);
            gpu::free_device(dvs); gpu::free_device(dks);
            gpu::free_device(dvr); gpu::free_device(dkr);
            gpu::free_device(dr); gpu::free_device(dq);
        };
        for (bool win : {false, true}) {
            std::vector<float> q1, k1, v1, r1, ks1, q2, k2, v2, r2, ks2;
            run_qkv(win, false, q1, k1, v1, r1, ks1);
            run_qkv(win, true, q2, k2, v2, r2, ks2);
            expect_true(q1 == q2 && k1 == k2 && v1 == v2 && r1 == r2 && ks1 == ks2,
                        win ? "ink_qkv_win(keys=null, vals=null) matches non-null cache bit-identically"
                            : "ink_qkv(keys=null, vals=null) matches non-null cache bit-identically");
        }
    }

    // 10b. End-to-end BasinKvPool (rope_dim=0, D=128) + ink_attend(hot_cap, hot_eff_pos, hot_slot_blk)
    //      verified against exact CPU FP32 reference in BOTH short-context (empty splits) AND sparse steady-state!
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 0;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;  // W = 16 -> resident_tokens = 256
        cfg.max_seq_len = 1024;
        cfg.transfer_cap = 4;
        cfg.index_mode = BasinIndexMode::kSphereInt4;
        cfg.host_quant = BasinHostQuant::kWhtInt4;

        BasinKvPool pool;
        pool.init(cfg);
        expect_true(pool.d_gpu_to_cpu(0) != nullptr, "BasinKvPool::d_gpu_to_cpu(0) is non-null");

        std::mt19937 rng(1002);
        std::normal_distribution<float> nd(0.f, 0.35f);
        auto make_vec = [&](size_t n) {
            std::vector<float> v(n);
            for (float& x : v) x = nd(rng);
            return v;
        };

        const int total_prefill = 512;
        const auto h_k_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_v_all = make_vec(size_t(total_prefill + 4) * Hk * D);
        const auto h_q = make_vec(size_t(Hq) * D);
        const auto h_r = make_vec(size_t(Hq) * n_rel);
        const auto h_sink = make_vec(size_t(Hq));
        const auto h_rel = make_vec(size_t(extent) * n_rel);
        const auto h_gate = make_vec(size_t(Hq) * D);

        float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dr = nullptr, *dsink = nullptr, *drel = nullptr, *dgate = nullptr, *dout = nullptr;
        check_gpu(gpu::malloc_device(&dk, h_k_all.size() * sizeof(float)), "t10b dk");
        check_gpu(gpu::malloc_device(&dv, h_v_all.size() * sizeof(float)), "t10b dv");
        check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t10b dq");
        check_gpu(gpu::malloc_device(&dr, h_r.size() * sizeof(float)), "t10b dr");
        check_gpu(gpu::malloc_device(&dsink, h_sink.size() * sizeof(float)), "t10b dsink");
        check_gpu(gpu::malloc_device(&drel, h_rel.size() * sizeof(float)), "t10b drel");
        check_gpu(gpu::malloc_device(&dgate, h_gate.size() * sizeof(float)), "t10b dgate");
        check_gpu(gpu::malloc_device(&dout, size_t(Hq) * D * sizeof(float)), "t10b dout");
        check_gpu(gpu::memcpy_sync(dk, h_k_all.data(), h_k_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d k");
        check_gpu(gpu::memcpy_sync(dv, h_v_all.data(), h_v_all.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d v");
        check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d q");
        check_gpu(gpu::memcpy_sync(dr, h_r.data(), h_r.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d r");
        check_gpu(gpu::memcpy_sync(dsink, h_sink.data(), h_sink.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d sink");
        check_gpu(gpu::memcpy_sync(drel, h_rel.data(), h_rel.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d rel");
        check_gpu(gpu::memcpy_sync(dgate, h_gate.data(), h_gate.size() * sizeof(float), gpu::kHostToDevice), "t10b h2d gate");

        auto check_ink_hot_parity = [&](int64_t logical_pos, const char* label) {
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(0, g2c, c2g);
            std::vector<int32_t> g2c_dev(size_t(Hk) * W);
            check_gpu(gpu::memcpy_sync(g2c_dev.data(), pool.d_gpu_to_cpu(0), g2c_dev.size() * sizeof(int32_t), gpu::kDeviceToHost), "t10b g2c");
            expect_true(g2c_dev == g2c, "d_gpu_to_cpu() device table matches read_page_tables()");

            long long eff_pos = -1;
            check_gpu(gpu::memcpy_sync(&eff_pos, pool.d_eff_pos(0), sizeof(long long), gpu::kDeviceToHost), "t10b eff_pos");
            expect_true(eff_pos == pool.effective_pos(logical_pos), "d_eff_pos matches effective_pos");

            InkAttn a{};
            a.q = dq; a.r = dr; a.sink = dsink;
            a.keys = pool.hot_k(0); a.vals = pool.hot_v(0);
            a.rel_bias = drel; a.gate = dgate; a.out = dout;
            a.pos = logical_pos; a.rows = 1;
            a.n_head = Hq; a.n_kv = Hk; a.dim = D; a.n_rel = n_rel; a.extent = extent;
            a.scale = 1.0f / std::sqrt(float(D));
            a.hot_cap = hot_cap;
            a.hot_eff_pos = pool.d_eff_pos(0);
            a.hot_slot_blk = pool.d_gpu_to_cpu(0);
            ink_attend(a, nullptr);
            check_gpu(gpu::device_synchronize(), "t10b ink_attend sync");

            std::vector<float> gpu_out(size_t(Hq) * D);
            check_gpu(gpu::memcpy_sync(gpu_out.data(), dout, gpu_out.size() * sizeof(float), gpu::kDeviceToHost), "t10b d2h out");
            std::vector<uint16_t> hot_k(size_t(hot_cap) * Hk * D), hot_v(size_t(hot_cap) * Hk * D);
            check_gpu(gpu::memcpy_sync(hot_k.data(), pool.hot_k(0), hot_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hk");
            check_gpu(gpu::memcpy_sync(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t10b hv");

            const int per = Hq / Hk;
            const int nk = int(eff_pos + 1);
            double max_err = 0.0;
            for (int h = 0; h < Hq; ++h) {
                const int g = h / per;
                std::vector<double> scores(nk);
                double m = 0.0;  // extra sink term of score 0
                for (int j = 0; j < nk; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float kv = f16_bits_to_f32(hot_k[(size_t(j) * Hk + g) * D + d]);
                        dot += double(h_q[size_t(h) * D + d]) * double(a.scale) * double(kv);
                    }
                    const int blk = g2c[size_t(g) * W + size_t(j >> 4)];
                    const int64_t dist = blk >= 0 ? (logical_pos - (int64_t(blk) * 16 + (j & 15))) : int64_t(extent);
                    if (dist >= 0 && dist < extent) {
                        for (int k = 0; k < n_rel; ++k) {
                            dot += double(h_r[size_t(h) * n_rel + k]) * double(h_rel[size_t(dist) * n_rel + k]);
                        }
                    }
                    dot -= double(h_sink[h]);
                    scores[j] = dot;
                    m = std::max(m, dot);
                }
                double denom = std::exp(-m);
                std::vector<double> acc(D, 0.0);
                for (int j = 0; j < nk; ++j) {
                    const double w = std::exp(scores[j] - m);
                    denom += w;
                    for (int d = 0; d < D; ++d) {
                        const float vv = f16_bits_to_f32(hot_v[(size_t(j) * Hk + g) * D + d]);
                        acc[d] += w * double(vv);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const double gval = 1.0 / (1.0 + std::exp(-double(h_gate[size_t(h) * D + d])));
                    const double ref = (acc[d] / denom) * gval;
                    max_err = std::max(max_err, std::abs(ref - double(gpu_out[size_t(h) * D + d])));
                }
            }
            if (max_err > 1e-4) {
                std::fprintf(stderr, "FAIL [%s]: ink_attend hot_cap max_err=%.6e\n", label, max_err);
                ++g_failures;
            }
        };

        // Short context (pos=37 < hot_cap=256): exercises empty splits when keys=256 -> splits > 1
        pool.append_prefill_chunk_f32(0, dk, dv, 0, 37, nullptr);
        pool.append_decode_token_f32(0, dk + size_t(37) * Hk * D, dv + size_t(37) * Hk * D, 37, nullptr);
        check_ink_hot_parity(37, "t10b_short_37");

        // Sparse steady-state (pos=513 > hot_cap=256): exercises lookahead + non-monotonic gpu_to_cpu distances
        pool.reset_all(nullptr);
        pool.append_prefill_chunk_f32(0, dk, dv, 0, total_prefill, nullptr);
        pool.submit_lookahead_f32(0, dq, nullptr, 8);
        for (int p = total_prefill; p < total_prefill + 3; ++p) {
            pool.append_decode_token_f32(0, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, nullptr);
            check_ink_hot_parity(p, p == total_prefill ? "t10b_sparse_512" : "t10b_sparse_next");
            pool.submit_lookahead_f32(0, dq, nullptr);
        }

        gpu::free_device(dout); gpu::free_device(dgate); gpu::free_device(drel);
        gpu::free_device(dsink); gpu::free_device(dr); gpu::free_device(dq);
        gpu::free_device(dv); gpu::free_device(dk);
    }
}

void test_qsa_external_scores_and_summary_first_layer() {
    std::printf("[T11] basinkv_qsa_reduce_blocks + submit_select_from_scores + summary_first_layer\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t11 stream_create");

    // (a) basinkv_qsa_reduce_blocks parity (ratio=4 with partial tail + stride padding, and ratio=1)
    {
        const int32_t Hk = 2, n_qsa = 27, n_out = 7, out_stride = 10;
        std::vector<float> h_qsa(n_qsa);
        for (int i = 0; i < n_qsa; ++i) h_qsa[i] = std::sin(0.73f * i) * 5.0f - 0.5f;
        float *d_qsa = nullptr, *d_out = nullptr;
        check_gpu(gpu::malloc_device(&d_qsa, size_t(n_qsa) * sizeof(float)), "t11 d_qsa");
        check_gpu(gpu::malloc_device(&d_out, size_t(Hk) * out_stride * sizeof(float)), "t11 d_out");
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), size_t(n_qsa) * sizeof(float), gpu::kHostToDevice), "t11 h2d qsa");

        basinkv_qsa_reduce_blocks(d_qsa, n_qsa, d_out, n_out, out_stride, 4, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t11 sync r4");
        std::vector<float> got(size_t(Hk) * out_stride);
        check_gpu(gpu::memcpy_sync(got.data(), d_out, got.size() * sizeof(float), gpu::kDeviceToHost), "t11 d2h r4");
        for (int b = 0; b < n_out; ++b) {
            float ref = -std::numeric_limits<float>::infinity();
            for (int i = b * 4; i < std::min(n_qsa, b * 4 + 4); ++i) ref = std::max(ref, h_qsa[i]);
            for (int h = 0; h < Hk; ++h) {
                expect_true(got[size_t(h) * out_stride + b] == ref, "qsa_reduce ratio=4 exact match");
            }
        }

        basinkv_qsa_reduce_blocks(d_qsa, n_out, d_out, n_out, out_stride, 1, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t11 sync r1");
        check_gpu(gpu::memcpy_sync(got.data(), d_out, got.size() * sizeof(float), gpu::kDeviceToHost), "t11 d2h r1");
        for (int b = 0; b < n_out; ++b) {
            for (int h = 0; h < Hk; ++h) {
                expect_true(got[size_t(h) * out_stride + b] == h_qsa[b], "qsa_reduce ratio=1 exact match");
            }
        }
        gpu::free_device(d_out);
        gpu::free_device(d_qsa);
    }

    // (b) submit_select_from_scores + summary_first_layer across both Quest INT8 and SphereIndex INT4
    for (BasinIndexMode imode : {BasinIndexMode::kQuestInt8, BasinIndexMode::kSphereInt4}) {
        for (bool use_prealloc_ext : {true, false}) {
            BasinKvConfig cfg;
            cfg.n_layers = 3;
            cfg.n_head_q = 4;
            cfg.n_head_kv = 2;
            cfg.head_dim = 64;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 4;
            cfg.local_blocks = 4;   // W = 10 -> 160 resident tokens
            cfg.max_seq_len = 512;  // M = 32 blocks
            cfg.transfer_cap = 2;
            cfg.index_mode = imode;
            cfg.host_quant = (imode == BasinIndexMode::kSphereInt4) ? BasinHostQuant::kWhtInt4 : BasinHostQuant::kInt8;
            cfg.external_scores = use_prealloc_ext;
            cfg.summary_first_layer = 2;  // layers 0 & 1 skip summary; layer 2 owns summary

            BasinKvConfig cfg_full = cfg;
            cfg_full.summary_first_layer = 0;
            const auto fp_full = basinkv_estimate_footprint(cfg_full);
            const auto fp_part = basinkv_estimate_footprint(cfg);
            const size_t shared_signs = (imode == BasinIndexMode::kSphereInt4) ? size_t(cfg.head_dim) * sizeof(float) : 0u;
            expect_true((fp_part.gpu_index_bytes - shared_signs) * 3 == (fp_full.gpu_index_bytes - shared_signs),
                        "summary_first_layer=2 of 3 charges exactly 1/3 per-layer gpu_index_bytes");

            BasinKvPool pool;
            pool.init(cfg);
            expect_true((pool.external_scores_buffer(0) != nullptr) == use_prealloc_ext,
                        "external_scores_buffer presence matches cfg.external_scores");

            const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
            const int32_t M = cfg.max_blocks();
            const int32_t prefill_n = 320;  // 20 blocks (> 10 resident blocks -> cold blocks [2..15])
            const int32_t decode_n = 18;    // crosses a block boundary (320 -> 338)
            std::mt19937 rng(imode == BasinIndexMode::kQuestInt8 ? 111 : 222);
            std::normal_distribution<float> nd(0.0f, 0.4f);
            std::vector<float> h_k(size_t(prefill_n + decode_n) * Hk * D);
            std::vector<float> h_v(size_t(prefill_n + decode_n) * Hk * D);
            std::vector<float> h_q(size_t(Hq) * D);
            for (float& x : h_k) x = nd(rng);
            for (float& x : h_v) x = nd(rng);
            for (float& x : h_q) x = nd(rng);

            float *dk = nullptr, *dv = nullptr, *dq = nullptr, *d_caller_scores = nullptr, *d_qsa = nullptr;
            check_gpu(gpu::malloc_device(&dk, h_k.size() * sizeof(float)), "t11 dk");
            check_gpu(gpu::malloc_device(&dv, h_v.size() * sizeof(float)), "t11 dv");
            check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t11 dq");
            check_gpu(gpu::malloc_device(&d_caller_scores, size_t(Hk) * M * sizeof(float)), "t11 caller_scores");
            const int32_t n_qsa_blks = M * 4;
            check_gpu(gpu::malloc_device(&d_qsa, size_t(n_qsa_blks) * sizeof(float)), "t11 d_qsa_pool");
            check_gpu(gpu::memcpy_sync(dk, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d k");
            check_gpu(gpu::memcpy_sync(dv, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d v");
            check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t11 h2d q");

            for (int l = 0; l < cfg.n_layers; ++l) {
                pool.append_prefill_chunk_f32(l, dk, dv, 0, prefill_n, st);
                for (int p = prefill_n; p < prefill_n + decode_n; ++p) {
                    pool.append_decode_token_f32(l, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, st);
                }
            }
            check_gpu(gpu::stream_synchronize(st), "t11 prefill+decode sync");

            // Layers 0 & 1 have no summary: submit_lookahead_f32 is a safe no-op, score/read_* throw.
            pool.submit_lookahead_f32(0, dq, st);
            check_gpu(gpu::stream_synchronize(st), "t11 noop lookahead sync");
            expect_true(pool.read_admitted_count(0, st) == 0, "summaryless layer submit_lookahead_f32 admits 0");
            expect_throws([&] { pool.score_layer_f32(0, dq, d_caller_scores, st); },
                          "score_layer_f32 throws on layer < summary_first_layer");
            if (imode == BasinIndexMode::kQuestInt8) {
                std::vector<int8_t> kmn, kmx; std::vector<float> smn, smx;
                expect_throws([&] { pool.read_quest_index(0, kmn, kmx, smn, smx, st); },
                              "read_quest_index throws on layer < summary_first_layer");
                pool.read_quest_index(2, kmn, kmx, smn, smx, st);
                expect_true(kmn.size() == size_t(Hk) * M * D, "layer >= summary_first_layer keeps Quest index");
            } else {
                std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rad;
                expect_throws([&] { pool.read_sphere_index(1, pk, sc, rad, st); },
                              "read_sphere_index throws on layer < summary_first_layer");
                pool.read_sphere_index(2, pk, sc, rad, st);
                expect_true(pk.size() == size_t(Hk) * M * (D / 2), "layer >= summary_first_layer keeps Sphere index");
            }
            // Layer 2 owns a summary and still scores normally.
            pool.score_layer_f32(2, dq, d_caller_scores, st);
            check_gpu(gpu::stream_synchronize(st), "t11 layer2 score sync");

            // Drive layer 0 via basinkv_qsa_reduce_blocks + submit_select_from_scores, boosting cold block 5.
            std::vector<float> h_qsa(n_qsa_blks, -10.0f);
            h_qsa[5 * 4 + 2] = 100.0f;  // block 5 highest score
            check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t11 qsa h2d");
            float* scores_dst = use_prealloc_ext ? pool.external_scores_buffer(0) : d_caller_scores;
            basinkv_qsa_reduce_blocks(d_qsa, n_qsa_blks, scores_dst, M, M, 4, Hk, st);
            pool.submit_select_from_scores(0, scores_dst, st, 2);
            check_gpu(gpu::stream_synchronize(st), "t11 select sync");

            expect_true(pool.read_admitted_count(0, st) >= uint64_t(Hk), "submit_select_from_scores admitted block 5");
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(0, g2c, c2g, st);
            for (int h = 0; h < Hk; ++h) {
                const int32_t slot = c2g[size_t(h) * M + 5];
                expect_true(slot >= cfg.sink_blocks && slot < cfg.local_slot_start(),
                            "cold block 5 admitted into sparse slot");
            }
            verify_page_table_invariants(pool, 0, "t11_after_qsa_select");

            // Truncation & reset on summaryless layer must also succeed cleanly.
            pool.truncate_layer(0, 200, st);
            verify_page_table_invariants(pool, 0, "t11_after_truncate");
            pool.reset_all(st);
            check_gpu(gpu::stream_synchronize(st), "t11 reset sync");

            gpu::free_device(d_qsa);
            gpu::free_device(d_caller_scores);
            gpu::free_device(dq);
            gpu::free_device(dv);
            gpu::free_device(dk);
        }
    }
    check_gpu(gpu::stream_destroy(st), "t11 stream_destroy");
}

// ============================================================================
// [T12] pad_zeros_to() & copy_from() (Quest INT8 + SphereIndex INT4, summaryless layers)
// ============================================================================
void test_pad_zeros_and_copy_from() {
    std::printf("[T12] pad_zeros_to() & copy_from() (Quest INT8 + SphereIndex INT4, summaryless layers)...\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t12 stream_create");

    for (int mode_i = 0; mode_i < 2; ++mode_i) {
        for (int32_t summary_first : {0, 1}) {
            BasinKvConfig cfg;
            cfg.n_layers = 2;
            cfg.n_head_q = 8;
            cfg.n_head_kv = 2;
            cfg.head_dim = 128;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 10;
            cfg.local_blocks = 4;    // W = 16 -> 256 resident tokens
            cfg.max_seq_len = 1024;
            cfg.transfer_cap = 4;
            cfg.index_mode = (mode_i == 0) ? BasinIndexMode::kQuestInt8 : BasinIndexMode::kSphereInt4;
            cfg.host_quant = (mode_i == 0) ? BasinHostQuant::kInt8 : BasinHostQuant::kWhtInt4;
            cfg.external_scores = summary_first > 0;
            cfg.summary_first_layer = summary_first;

            BasinKvPool src_pool, dst_pool;
            src_pool.init(cfg);
            dst_pool.init(cfg);

            const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
            const int32_t kv_stride = Hk * D, q_stride = Hq * D;
            const int32_t prefill_n = 300;   // > 256 (sparse steady state, open tail = 12)
            const int32_t pre_fork_dec = 6;  // crosses block 19 boundary at 304 -> 306
            const int32_t post_fork_dec = 20;
            const int32_t fork_len = prefill_n + pre_fork_dec;
            const int32_t total_n = fork_len + post_fork_dec;

            std::mt19937 rng(90901u + static_cast<unsigned>(mode_i * 2 + summary_first));
            std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
            std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
            std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
            std::vector<float> h_q(static_cast<size_t>(pre_fork_dec + post_fork_dec) * q_stride);
            for (float& x : h_k) x = ud(rng);
            for (float& x : h_v) x = ud(rng);
            for (float& x : h_q) x = ud(rng);

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_s = nullptr, *d_out_d = nullptr;
            uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
            check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t12 dk");
            check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t12 dv");
            check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t12 dq");
            check_gpu(gpu::malloc_device(&d_out_s, static_cast<size_t>(q_stride) * sizeof(float)), "t12 douts");
            check_gpu(gpu::malloc_device(&d_out_d, static_cast<size_t>(q_stride) * sizeof(float)), "t12 doutd");
            check_gpu(gpu::malloc_device(&d_mk_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mks");
            check_gpu(gpu::malloc_device(&d_mv_s, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mvs");
            check_gpu(gpu::malloc_device(&d_mk_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mkd");
            check_gpu(gpu::malloc_device(&d_mv_d, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t12 mvd");
            check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d k");
            check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d v");
            check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t12 h2d q");

            // (a) pad_zeros_to(): partial block -> full/open short context -> long sparse steady state
            const int32_t seed_n = 20;
            src_pool.append_prefill_chunk_f32(1, d_k, d_v, 0, seed_n, st);
            src_pool.pad_zeros_to(1, 50, st);
            expect_true(src_pool.seq_len(1) == 50, "t12 pad_zeros_to advances seq_len to 50");
            verify_page_table_invariants(src_pool, 1, "t12_pad_short");
            src_pool.pad_zeros_to(1, prefill_n, st);
            expect_true(src_pool.seq_len(1) == prefill_n, "t12 pad_zeros_to advances seq_len to 300 (sparse)");
            verify_page_table_invariants(src_pool, 1, "t12_pad_long");
            // No-op when already >= target
            src_pool.pad_zeros_to(1, 100, st);
            expect_true(src_pool.seq_len(1) == prefill_n, "t12 pad_zeros_to <= seq_len is a no-op");
            // Out-of-range throws
            expect_throws([&] { src_pool.pad_zeros_to(1, -1, st); }, "t12 pad_zeros_to negative throws");
            expect_throws([&] { src_pool.pad_zeros_to(1, cfg.max_seq_len + 1, st); },
                          "t12 pad_zeros_to > max_seq_len throws");

            // Verify padded rows [seed_n .. prefill_n) materialize as exact FP16 zero
            src_pool.materialize_range_f16(1, 0, prefill_n, d_mk_s, d_mv_s, st);
            check_gpu(gpu::stream_synchronize(st), "t12 pad mat sync");
            std::vector<uint16_t> h_pad_k(static_cast<size_t>(prefill_n) * kv_stride);
            std::vector<uint16_t> h_pad_v(h_pad_k.size());
            check_gpu(gpu::memcpy_sync(h_pad_k.data(), d_mk_s, h_pad_k.size() * sizeof(uint16_t), gpu::kDeviceToHost),
                      "t12 pad mat k");
            check_gpu(gpu::memcpy_sync(h_pad_v.data(), d_mv_s, h_pad_v.size() * sizeof(uint16_t), gpu::kDeviceToHost),
                      "t12 pad mat v");
            bool pad_all_zero = true;
            for (size_t idx = static_cast<size_t>(seed_n) * kv_stride; idx < h_pad_k.size(); ++idx) {
                if (f16_bits_to_f32(h_pad_k[idx]) != 0.0f || f16_bits_to_f32(h_pad_v[idx]) != 0.0f) {
                    pad_all_zero = false;
                    break;
                }
            }
            expect_true(pad_all_zero, "t12 pad_zeros_to rows materialize as exact zero");

            // Also exercise pad_zeros_to on layer 0 (summaryless when summary_first == 1), then reset & prefill
            src_pool.pad_zeros_to(0, 35, st);
            expect_true(src_pool.seq_len(0) == 35, "t12 pad_zeros_to works on summaryless layer");
            // copy_from with empty layer check: reset layer 0 before copying into populated dst_pool
            dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 24, st);
            src_pool.reset_layer(0, st);
            dst_pool.copy_from(src_pool, st);
            expect_true(dst_pool.seq_len(0) == 0 && dst_pool.seq_len(1) == prefill_n,
                        "t12 copy_from resets empty layers and clones non-empty layers");

            // (b) Full multi-sequence fork & decode parity
            src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
            if (summary_first > 0) {
                // Populate layer 0 external_scores buffer and run a QSA selection so dst clones non-trivial sparse slots
                const int32_t M = cfg.max_blocks();
                std::vector<float> h_ext(static_cast<size_t>(Hk) * M, -5.0f);
                for (int h = 0; h < Hk; ++h) h_ext[static_cast<size_t>(h) * M + 4] = 50.0f;
                float* ext0 = src_pool.external_scores_buffer(0);
                expect_true(ext0 != nullptr, "t12 ext_scores allocated when external_scores=true");
                check_gpu(gpu::memcpy_sync(ext0, h_ext.data(), h_ext.size() * sizeof(float), gpu::kHostToDevice),
                          "t12 ext h2d");
                src_pool.submit_select_from_scores(0, ext0, st, 2);
            }
            for (int32_t s = 0; s < pre_fork_dec; ++s) {
                const int32_t pos = prefill_n + s;
                const float* k_row = d_k + static_cast<size_t>(pos) * kv_stride;
                const float* v_row = d_v + static_cast<size_t>(pos) * kv_stride;
                const float* q_row = d_q + static_cast<size_t>(s) * q_stride;
                for (int32_t l = 0; l < cfg.n_layers; ++l) {
                    src_pool.append_decode_token_f32(l, k_row, v_row, pos, st);
                    src_pool.submit_lookahead_f32(l, q_row, st);
                }
            }
            check_gpu(gpu::stream_synchronize(st), "t12 pre-fork sync");

            // Self-copy must be a no-op
            src_pool.copy_from(src_pool, st);
            expect_true(src_pool.seq_len(0) == fork_len && src_pool.seq_len(1) == fork_len,
                        "t12 self copy_from preserves seq_len");

            // Clone src_pool -> dst_pool mid-stream
            dst_pool.copy_from(src_pool, st);
            expect_true(dst_pool.seq_len(0) == fork_len && dst_pool.seq_len(1) == fork_len,
                        "t12 copy_from preserves exact seq_len across layers");
            verify_page_table_invariants(dst_pool, 0, "t12_dst_after_copy_l0");
            verify_page_table_invariants(dst_pool, 1, "t12_dst_after_copy_l1");

            // Bit-exact materialized FP16 KV across both layers
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                src_pool.materialize_range_f16(l, 0, fork_len, d_mk_s, d_mv_s, st);
                dst_pool.materialize_range_f16(l, 0, fork_len, d_mk_d, d_mv_d, st);
                check_gpu(gpu::stream_synchronize(st), "t12 mat sync");
                std::vector<uint16_t> h_mks(static_cast<size_t>(fork_len) * kv_stride), h_mkd(h_mks.size());
                std::vector<uint16_t> h_mvs(h_mks.size()), h_mvd(h_mks.size());
                check_gpu(gpu::memcpy_sync(h_mks.data(), d_mk_s, h_mks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mks");
                check_gpu(gpu::memcpy_sync(h_mkd.data(), d_mk_d, h_mkd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mkd");
                check_gpu(gpu::memcpy_sync(h_mvs.data(), d_mv_s, h_mvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mvs");
                check_gpu(gpu::memcpy_sync(h_mvd.data(), d_mv_d, h_mvd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t12 mvd");
                expect_true(h_mks == h_mkd && h_mvs == h_mvd,
                            "t12 copy_from reproduces bit-exact materialized FP16 KV across flushed + open tail");
            }

            // Verify summary index exact parity on summary-bearing layer 1 (and ext_scores when enabled)
            if (cfg.index_mode == BasinIndexMode::kQuestInt8) {
                std::vector<int8_t> smn, smx, dmn, dmx;
                std::vector<float> ssmn, ssmx, dsmn, dsmx;
                src_pool.read_quest_index(1, smn, smx, ssmn, ssmx, st);
                dst_pool.read_quest_index(1, dmn, dmx, dsmn, dsmx, st);
                expect_true(smn == dmn && smx == dmx && ssmn == dsmn && ssmx == dsmx,
                            "t12 copy_from preserves exact Quest INT8 index");
            } else {
                std::vector<uint8_t> spk, dpk;
                std::vector<float> ssc, dsc;
                std::vector<uint16_t> srad, drad;
                src_pool.read_sphere_index(1, spk, ssc, srad, st);
                dst_pool.read_sphere_index(1, dpk, dsc, drad, st);
                expect_true(spk == dpk && ssc == dsc && srad == drad,
                            "t12 copy_from preserves exact SphereIndex INT4 index");
            }
            if (summary_first > 0) {
                const size_t ext_n = static_cast<size_t>(Hk) * cfg.max_blocks();
                std::vector<float> se(ext_n), de(ext_n);
                check_gpu(gpu::memcpy_sync(se.data(), src_pool.external_scores_buffer(0), ext_n * sizeof(float),
                                           gpu::kDeviceToHost), "t12 src ext");
                check_gpu(gpu::memcpy_sync(de.data(), dst_pool.external_scores_buffer(0), ext_n * sizeof(float),
                                           gpu::kDeviceToHost), "t12 dst ext");
                expect_true(se == de, "t12 copy_from preserves ext_scores buffer");
            }

            // Advance both pools with identical decode tokens across another block boundary -> bit-exact attention
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            float max_diff = 0.0f;
            std::vector<float> os(q_stride), od(q_stride);
            for (int32_t s = 0; s < post_fork_dec; ++s) {
                const int32_t pos = fork_len + s;
                const float* k_row = d_k + static_cast<size_t>(pos) * kv_stride;
                const float* v_row = d_v + static_cast<size_t>(pos) * kv_stride;
                const float* q_row = d_q + static_cast<size_t>(pre_fork_dec + s) * q_stride;

                src_pool.append_decode_token_f32(1, k_row, v_row, pos, st);
                attend(q_row, src_pool.hot_k(1), src_pool.hot_v(1), src_pool.effective_pos(pos), 1,
                       nullptr, 1, d_out_s, D, Hq, Hk, scale, st);
                src_pool.submit_lookahead_f32(1, q_row, st);

                dst_pool.append_decode_token_f32(1, k_row, v_row, pos, st);
                attend(q_row, dst_pool.hot_k(1), dst_pool.hot_v(1), dst_pool.effective_pos(pos), 1,
                       nullptr, 1, d_out_d, D, Hq, Hk, scale, st);
                dst_pool.submit_lookahead_f32(1, q_row, st);

                check_gpu(gpu::stream_synchronize(st), "t12 step sync");
                check_gpu(gpu::memcpy_sync(os.data(), d_out_s, os.size() * sizeof(float), gpu::kDeviceToHost), "t12 os");
                check_gpu(gpu::memcpy_sync(od.data(), d_out_d, od.size() * sizeof(float), gpu::kDeviceToHost), "t12 od");
                for (size_t i = 0; i < os.size(); ++i) max_diff = std::max(max_diff, std::fabs(os[i] - od[i]));
            }
            expect_true(max_diff == 0.0f, "t12 cloned pool produces bit-exact decode outputs across block boundaries");

            // Mismatched summary_first_layer and uninitialized pool must throw
            if (summary_first > 0) {
                BasinKvConfig bad_cfg = cfg;
                bad_cfg.summary_first_layer = 0;
                BasinKvPool bad_pool;
                bad_pool.init(bad_cfg);
                expect_throws([&] { bad_pool.copy_from(src_pool, st); },
                              "t12 copy_from rejects mismatched summary_first_layer");
            }
            BasinKvPool uninit_pool;
            expect_throws([&] { uninit_pool.copy_from(src_pool, st); },
                          "t12 copy_from rejects uninitialized destination pool");

            // Mutating dst_pool (reset) must not affect src_pool
            dst_pool.reset_all(st);
            check_gpu(gpu::stream_synchronize(st), "t12 dst reset sync");
            expect_true(dst_pool.seq_len(1) == 0 && src_pool.seq_len(1) == total_n,
                        "t12 resetting dst_pool leaves src_pool intact");

            gpu::free_device(d_mv_d);
            gpu::free_device(d_mk_d);
            gpu::free_device(d_mv_s);
            gpu::free_device(d_mk_s);
            gpu::free_device(d_out_d);
            gpu::free_device(d_out_s);
            gpu::free_device(d_q);
            gpu::free_device(d_v);
            gpu::free_device(d_k);
        }
    }
    check_gpu(gpu::stream_destroy(st), "t12 stream_destroy");
}

// ---- [T13] Native packed export/import round-trip & zero double-quantization drift ----
void test_packed_roundtrip_and_zero_drift(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("[T13] Packed export/import round-trip & zero double-quant (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    const int32_t Hq = 16, Hk = 2, D = 256, B = 16;
    const int32_t kv_stride = Hk * D;
    const size_t expected_row_b = basinkv_packed_row_bytes(Hk, D, hq_mode);

    // 15a: Short context (seq_len = 200 <= W*B=256, non-multiple of B)
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4; // W = 16 (256 resident)
        cfg.max_seq_len = 512;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        expect_true(src_pool.packed_row_bytes() == expected_row_b, "t15a packed_row_bytes matches helper");

        const int32_t len = 200; // 12 full blocks + 8 open tail
        std::mt19937 rng(1501 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 5 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_os = nullptr, *d_od = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t15a dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t15a dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t15a dq");
        check_gpu(gpu::malloc_device(&d_os, h_q.size() * sizeof(float)), "t15a os");
        check_gpu(gpu::malloc_device(&d_od, h_q.size() * sizeof(float)), "t15a od");
        check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15a mks");
        check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15a mvs");
        check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15a mkd");
        check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15a mvd");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t15a h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());
        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15a short context export->import->export is 100% bit-identical (flushed + open tail)");
        expect_true(dst_pool.seq_len(0) == len, "t15a dst seq_len == 200");
        verify_page_table_invariants(dst_pool, 0, "t15a_short");

        // Flushed blocks [0..192) materialize 100% bit-identically between src and dst
        src_pool.materialize_range_f16(0, 0, 192, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, 192, d_mk_d, d_mv_d);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        attend(d_q, src_pool.hot_k(0), src_pool.hot_v(0), src_pool.effective_pos(len - 1), 1, nullptr, 1, d_os,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, dst_pool.hot_k(0), dst_pool.hot_v(0), dst_pool.effective_pos(len - 1), 1, nullptr, 1, d_od,
               D, Hq, Hk, scale, nullptr);
        check_gpu(gpu::device_synchronize(), "t15a sync");

        std::vector<uint16_t> ks(static_cast<size_t>(192) * kv_stride), vs(static_cast<size_t>(192) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(192) * kv_stride), vd(static_cast<size_t>(192) * kv_stride);
        check_gpu(gpu::memcpy_sync(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a ks");
        check_gpu(gpu::memcpy_sync(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a vs");
        check_gpu(gpu::memcpy_sync(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a kd");
        check_gpu(gpu::memcpy_sync(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15a vd");
        expect_true(ks == kd && vs == vd, "t15a flushed materialized K/V 100% bit-identical");

        std::vector<float> os(h_q.size()), od(h_q.size());
        check_gpu(gpu::memcpy_sync(os.data(), d_os, os.size() * sizeof(float), gpu::kDeviceToHost), "t15a os");
        check_gpu(gpu::memcpy_sync(od.data(), d_od, od.size() * sizeof(float), gpu::kDeviceToHost), "t15a od");
        float max_adiff = 0.0f;
        for (size_t i = 0; i < os.size(); ++i) max_adiff = std::max(max_adiff, std::fabs(os[i] - od[i]));
        const float attn_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_adiff < attn_tol, "t15a short context attend() matches within quant tolerance");

        gpu::free_device(d_mv_d);
        gpu::free_device(d_mk_d);
        gpu::free_device(d_mv_s);
        gpu::free_device(d_mk_s);
        gpu::free_device(d_od);
        gpu::free_device(d_os);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }

    // 15b: Long sparse context (W=128 -> 2048 resident; seq_len=2500 non-multiple and 2560 exact multiple)
    for (int32_t len : {2500, 2560}) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = Hq;
        cfg.n_head_kv = Hk;
        cfg.head_dim = D;
        cfg.rope_dim = 64;
        cfg.block_size = B;
        basinkv_partition_window(2048, B, cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks);
        cfg.max_seq_len = 2816;
        cfg.transfer_cap = 8;
        cfg.index_mode = idx_mode;
        cfg.host_quant = hq_mode;
        cfg.disable_uva = disable_uva;

        BasinKvPool src_pool, dst_pool, chunk_pool;
        src_pool.init(cfg);
        dst_pool.init(cfg);
        chunk_pool.init(cfg);

        std::mt19937 rng(1550 + len + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> h_k(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        // Plant a strong needle at cold block 40
        const int32_t needle_blk = 40;
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_sc_s = nullptr, *d_sc_d = nullptr;
        uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t15b dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t15b dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t15b dq");
        check_gpu(gpu::malloc_device(&d_sc_s, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scs");
        check_gpu(gpu::malloc_device(&d_sc_d, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t15b scd");
        check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t15b mks");
        check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t15b mvs");
        check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t15b mkd");
        check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t15b mvd");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t15b h2d q");

        src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, len);
        std::vector<uint8_t> buf1(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len) * expected_row_b);
        std::vector<uint8_t> buf3(static_cast<size_t>(len) * expected_row_b);
        src_pool.export_rows_packed(0, 0, len, buf1.data());

        // Whole import
        dst_pool.import_rows_packed(0, buf1.data(), 0, len);
        dst_pool.export_rows_packed(0, 0, len, buf2.data());
        expect_true(buf1 == buf2, "t15b sparse export->import->export is 100% bit-identical");
        expect_true(dst_pool.seq_len(0) == len, "t15b dst seq_len matches");
        verify_page_table_invariants(dst_pool, 0, "t15b_dst");

        // Piecewise chunked import (non-aligned chunk size = 1000, matching Conversations piece restore)
        for (int32_t off = 0; off < len; off += 1000) {
            const int32_t take = std::min(len - off, 1000);
            chunk_pool.import_rows_packed(0, buf1.data() + static_cast<size_t>(off) * expected_row_b, off, take);
        }
        chunk_pool.export_rows_packed(0, 0, len, buf3.data());
        expect_true(buf1 == buf3, "t15b piecewise chunked import->export is 100% bit-identical");
        verify_page_table_invariants(chunk_pool, 0, "t15b_chunk");

        // Flushed blocks materialize 100% bit-identically
        const int32_t flushed_n = (len / B) * B;
        src_pool.materialize_range_f16(0, 0, flushed_n, d_mk_s, d_mv_s);
        dst_pool.materialize_range_f16(0, 0, flushed_n, d_mk_d, d_mv_d);
        src_pool.score_layer_f32(0, d_q, d_sc_s);
        dst_pool.score_layer_f32(0, d_q, d_sc_d);
        dst_pool.submit_lookahead_f32(0, d_q);
        dst_pool.wait_layer_ready(0);
        dst_pool.sync_background();
        check_gpu(gpu::device_synchronize(), "t15b sync");

        std::vector<uint16_t> ks(static_cast<size_t>(flushed_n) * kv_stride), vs(static_cast<size_t>(flushed_n) * kv_stride);
        std::vector<uint16_t> kd(static_cast<size_t>(flushed_n) * kv_stride), vd(static_cast<size_t>(flushed_n) * kv_stride);
        check_gpu(gpu::memcpy_sync(ks.data(), d_mk_s, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b ks");
        check_gpu(gpu::memcpy_sync(vs.data(), d_mv_s, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b vs");
        check_gpu(gpu::memcpy_sync(kd.data(), d_mk_d, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b kd");
        check_gpu(gpu::memcpy_sync(vd.data(), d_mv_d, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t15b vd");
        expect_true(ks == kd && vs == vd, "t15b sparse flushed materialized K/V 100% bit-identical");

        // Rebuilt GPU block index ranks needle #1 and lookahead admits needle + successor!
        std::vector<float> sc_d(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(sc_d.data(), d_sc_d, sc_d.size() * sizeof(float), gpu::kDeviceToHost), "t15b scd");
        const int32_t M = cfg.max_blocks();
        const int32_t nb = (len + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        std::vector<int32_t> g2c, c2g;
        dst_pool.read_page_tables(0, g2c, c2g);
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best_b = -1;
            float best_s = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                float s = sc_d[static_cast<size_t>(h) * M + b];
                if (s > best_s) { best_s = s; best_b = b; }
            }
            expect_true(best_b == needle_blk, "t15b rebuilt GPU index ranks planted needle #1");
            const int32_t s40 = c2g[static_cast<size_t>(h) * M + needle_blk];
            const int32_t s41 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
            expect_true(s40 >= cfg.sink_blocks && s40 < cfg.local_slot_start(), "t15b lookahead admits needle block 40");
            expect_true(s41 >= cfg.sink_blocks && s41 < cfg.local_slot_start(), "t15b lookahead co-fetches block 41");
        }

        gpu::free_device(d_mv_d);
        gpu::free_device(d_mk_d);
        gpu::free_device(d_mv_s);
        gpu::free_device(d_mk_s);
        gpu::free_device(d_sc_d);
        gpu::free_device(d_sc_s);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- [T14] Mid-block unaligned rollback/import, crossing W*B, sparse intra-tail & boundary ----
void test_packed_midblock_unaligned_and_rollback(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("[T14] Packed mid-block rollback, cross W*B, sparse intra-tail/boundary (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 1024;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool src_pool, dst_pool;
    src_pool.init(cfg);
    dst_pool.init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = src_pool.packed_row_bytes();
    const int32_t total_n = 500; // 31 full + 4 open

    std::mt19937 rng(1601 + static_cast<int>(idx_mode) * 11 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.9f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_ka(static_cast<size_t>(200) * kv_stride);
    std::vector<float> h_va(static_cast<size_t>(200) * kv_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_ka) x = nd(rng);
    for (float& x : h_va) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_ka = nullptr, *d_va = nullptr;
    uint16_t *d_mk_s = nullptr, *d_mv_s = nullptr, *d_mk_d = nullptr, *d_mv_d = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t16 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t16 dv");
    check_gpu(gpu::malloc_device(&d_ka, h_ka.size() * sizeof(float)), "t16 dka");
    check_gpu(gpu::malloc_device(&d_va, h_va.size() * sizeof(float)), "t16 dva");
    check_gpu(gpu::malloc_device(&d_mk_s, h_k.size() * sizeof(uint16_t)), "t16 mks");
    check_gpu(gpu::malloc_device(&d_mv_s, h_v.size() * sizeof(uint16_t)), "t16 mvs");
    check_gpu(gpu::malloc_device(&d_mk_d, h_k.size() * sizeof(uint16_t)), "t16 mkd");
    check_gpu(gpu::malloc_device(&d_mv_d, h_v.size() * sizeof(uint16_t)), "t16 mvd");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d v");
    check_gpu(gpu::memcpy_sync(d_ka, h_ka.data(), h_ka.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d ka");
    check_gpu(gpu::memcpy_sync(d_va, h_va.data(), h_va.size() * sizeof(float), gpu::kHostToDevice), "t16 h2d va");

    src_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, total_n);
    std::vector<uint8_t> src_buf(static_cast<size_t>(total_n) * row_b);
    src_pool.export_rows_packed(0, 0, total_n, src_buf.data());

    // 16a: Short rollback + mid-block unaligned slice (seq_len=200 -> rollback & import first=13, count=73 -> end=86)
    dst_pool.append_prefill_chunk_f32(0, d_ka, d_va, 0, 200);
    check_gpu(gpu::device_synchronize(), "t16a prefill sync");
    std::vector<uint16_t> orig_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> orig_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_gpu(gpu::memcpy_sync(orig_hot_k13.data(), dst_pool.hot_k(0), orig_hot_k13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hk13");
    check_gpu(gpu::memcpy_sync(orig_hot_v13.data(), dst_pool.hot_v(0), orig_hot_v13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hv13");

    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(13) * row_b, 13, 73);
    expect_true(dst_pool.seq_len(0) == 86, "t16a seq_len == 86");
    verify_page_table_invariants(dst_pool, 0, "t16a_rollback_midblock");

    std::vector<uint16_t> after_hot_k13(static_cast<size_t>(13) * kv_stride);
    std::vector<uint16_t> after_hot_v13(static_cast<size_t>(13) * kv_stride);
    check_gpu(gpu::memcpy_sync(after_hot_k13.data(), dst_pool.hot_k(0), after_hot_k13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hk13 after");
    check_gpu(gpu::memcpy_sync(after_hot_v13.data(), dst_pool.hot_v(0), after_hot_v13.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16a hv13 after");
    expect_true(orig_hot_k13 == after_hot_k13 && orig_hot_v13 == after_hot_v13, "t16a lossless short prefix [0..13) preserved bit-identically");

    std::vector<uint8_t> slice_out(static_cast<size_t>(73) * row_b);
    dst_pool.export_rows_packed(0, 13, 73, slice_out.data());
    expect_true(std::memcmp(slice_out.data(), src_buf.data() + static_cast<size_t>(13) * row_b, slice_out.size()) == 0,
                "t16a imported slice [13..86) re-exports 100% bit-identically");

    // 16b: Cross W*B from mid-block (first = 100, 100 % 16 = 4, count = 400 -> end = 500 > W*B = 256)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 100);
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(100) * row_b, 100, 400);
    expect_true(dst_pool.seq_len(0) == 500, "t16b seq_len == 500");
    verify_page_table_invariants(dst_pool, 0, "t16b_cross_wb");

    std::vector<uint8_t> out400(static_cast<size_t>(400) * row_b);
    dst_pool.export_rows_packed(0, 100, 400, out400.data());
    expect_true(std::memcmp(out400.data(), src_buf.data() + static_cast<size_t>(100) * row_b, out400.size()) == 0,
                "t16b cross W*B slice [100..500) re-exports 100% bit-identically");

    // Verify materialized [0..496) (including stitched block 6 [96..112)) matches src_pool accurately
    src_pool.materialize_range_f16(0, 0, 496, d_mk_s, d_mv_s);
    dst_pool.materialize_range_f16(0, 0, 496, d_mk_d, d_mv_d);
    check_gpu(gpu::device_synchronize(), "t16b mat sync");
    std::vector<uint16_t> mks(static_cast<size_t>(496) * kv_stride), mkd(static_cast<size_t>(496) * kv_stride);
    std::vector<uint16_t> mvs(static_cast<size_t>(496) * kv_stride), mvd(static_cast<size_t>(496) * kv_stride);
    check_gpu(gpu::memcpy_sync(mks.data(), d_mk_s, mks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mks");
    check_gpu(gpu::memcpy_sync(mkd.data(), d_mk_d, mkd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mkd");
    check_gpu(gpu::memcpy_sync(mvs.data(), d_mv_s, mvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mvs");
    check_gpu(gpu::memcpy_sync(mvd.data(), d_mv_d, mvd.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t16b mvd");
    // Rows [0..96) and [100..496) must be bit-identical; rows [96..100) quantized on CPU match within <= 1 LSB
    expect_true(std::memcmp(mks.data(), mkd.data(), static_cast<size_t>(96) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [0..96) materialized K bit-identical");
    expect_true(std::memcmp(mks.data() + static_cast<size_t>(100) * kv_stride,
                            mkd.data() + static_cast<size_t>(100) * kv_stride,
                            static_cast<size_t>(396) * kv_stride * sizeof(uint16_t)) == 0,
                "t16b [100..496) materialized K bit-identical");
    float stitch_err = 0.0f;
    for (size_t i = static_cast<size_t>(96) * kv_stride; i < static_cast<size_t>(100) * kv_stride; ++i) {
        stitch_err = std::max(stitch_err, std::fabs(f16_bits_to_f32(mks[i]) - f16_bits_to_f32(mkd[i])));
        stitch_err = std::max(stitch_err, std::fabs(f16_bits_to_f32(mvs[i]) - f16_bits_to_f32(mvd[i])));
    }
    const float stitch_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.04f;
    expect_true(stitch_err < stitch_tol, "t16b stitched prefix [96..100) accurate");

    // 16c: Sparse intra-tail (Case B), sparse block completion (Case C), and exact sparse boundary start (Case C)
    dst_pool.reset_all();
    dst_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 402); // 25 full + 2 open in sparse mode (> 256)
    // Case B: intra-tail first=402, count=5 -> end=407 (same block 25)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(402) * row_b, 402, 5);
    expect_true(dst_pool.seq_len(0) == 407, "t16c Case B seq_len == 407");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseB_407");
    std::vector<uint8_t> out5(static_cast<size_t>(5) * row_b);
    dst_pool.export_rows_packed(0, 402, 5, out5.data());
    expect_true(std::memcmp(out5.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out5.size()) == 0,
                "t16c Case B [402..407) bit-identical");

    // Case C: complete block 25 (first=407, count=9 -> end=416, exact block boundary!)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(407) * row_b, 407, 9);
    expect_true(dst_pool.seq_len(0) == 416, "t16c block-complete seq_len == 416");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_416");

    // Case C: start at exact sparse block boundary (first=416, count=5 -> end=421, MUST rotate block 25 to ring!)
    dst_pool.import_rows_packed(0, src_buf.data() + static_cast<size_t>(416) * row_b, 416, 5);
    expect_true(dst_pool.seq_len(0) == 421, "t16c exact-boundary start seq_len == 421");
    verify_page_table_invariants(dst_pool, 0, "t16c_caseC_421");
    std::vector<int32_t> g2c, c2g;
    dst_pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t* g = g2c.data() + static_cast<size_t>(h) * cfg.resident_blocks();
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * cfg.max_blocks();
        expect_true(g[cfg.tail_slot()] == 26, "t16c tail_slot rebound to block 26");
        expect_true(c[25] >= cfg.local_slot_start() && c[25] < cfg.tail_slot(), "t16c block 25 rotated into local ring");
    }
    std::vector<uint8_t> out19(static_cast<size_t>(19) * row_b);
    dst_pool.export_rows_packed(0, 402, 19, out19.data());
    expect_true(std::memcmp(out19.data(), src_buf.data() + static_cast<size_t>(402) * row_b, out19.size()) == 0,
                "t16c [402..421) re-exports 100% bit-identically across Case B + Case C transitions");

    gpu::free_device(d_mv_d);
    gpu::free_device(d_mk_d);
    gpu::free_device(d_mv_s);
    gpu::free_device(d_mk_s);
    gpu::free_device(d_va);
    gpu::free_device(d_ka);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- [T15] CPU open-tail quantization parity vs GPU block sealing (INT8 & WHT-INT4 all dims) ----
void test_packed_cpu_gpu_open_tail_parity() {
    std::printf("[T15] CPU open-tail quantization parity vs GPU sealing (INT8 & WHT-INT4 D=64..512)...\n");
    struct Case { BasinHostQuant hq; int32_t D; };
    const Case cases[] = {
        {BasinHostQuant::kInt8,    128},
        {BasinHostQuant::kInt8,    256},
        {BasinHostQuant::kWhtInt4,  64},
        {BasinHostQuant::kWhtInt4, 128},
        {BasinHostQuant::kWhtInt4, 192},
        {BasinHostQuant::kWhtInt4, 256},
        {BasinHostQuant::kWhtInt4, 320},
        {BasinHostQuant::kWhtInt4, 512},
    };
    for (const Case& c : cases) {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = c.D;
        cfg.rope_dim = std::min(64, c.D);
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 10;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.index_mode = (c.hq == BasinHostQuant::kWhtInt4) ? BasinIndexMode::kSphereInt4 : BasinIndexMode::kQuestInt8;
        cfg.host_quant = c.hq;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const size_t hd = static_cast<size_t>(cfg.host_kv_dim());
        const size_t row_b = pool.packed_row_bytes();

        std::mt19937 rng(1700 + D + static_cast<int>(c.hq) * 31);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<float> h_k(static_cast<size_t>(208) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(208) * kv_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t17 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t17 dv");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t17 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t17 h2d v");

        // Prefill 199 rows -> rows [192..199) are unsealed open tail in hot_k/hot_v
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, 199);
        std::vector<uint8_t> cpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, cpu_packed.data());

        // Complete block 12 with 9 more rows -> GPU seals block 12 from hot_k/hot_v via launch_seal_hot_slot!
        pool.append_prefill_chunk_f32(0, d_k + static_cast<size_t>(199) * kv_stride,
                                      d_v + static_cast<size_t>(199) * kv_stride, 199, 9);
        std::vector<uint8_t> gpu_packed(static_cast<size_t>(7) * row_b);
        pool.export_rows_packed(0, 192, 7, gpu_packed.data());

        const size_t k_sc_off = 2u * static_cast<size_t>(Hk) * hd;
        const size_t v_sc_off = k_sc_off + static_cast<size_t>(Hk) * sizeof(float);
        int max_code_diff = 0;
        float max_scale_rel = 0.0f;
        for (int32_t r = 0; r < 7; ++r) {
            const uint8_t* pc = cpu_packed.data() + static_cast<size_t>(r) * row_b;
            const uint8_t* pg = gpu_packed.data() + static_cast<size_t>(r) * row_b;
            for (int32_t h = 0; h < Hk; ++h) {
                float sc_k = 0.f, sg_k = 0.f, sc_v = 0.f, sg_v = 0.f;
                std::memcpy(&sc_k, pc + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_k, pg + k_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sc_v, pc + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                std::memcpy(&sg_v, pg + v_sc_off + static_cast<size_t>(h) * sizeof(float), sizeof(float));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_k - sg_k) / std::max(1e-7f, std::fabs(sg_k)));
                max_scale_rel = std::max(max_scale_rel, std::fabs(sc_v - sg_v) / std::max(1e-7f, std::fabs(sg_v)));
                for (int kv = 0; kv < 2; ++kv) {
                    const size_t qoff = static_cast<size_t>(kv) * static_cast<size_t>(Hk) * hd + static_cast<size_t>(h) * hd;
                    if (c.hq == BasinHostQuant::kWhtInt4) {
                        for (size_t p = 0; p < hd; ++p) {
                            const uint8_t bc = pc[qoff + p], bg = pg[qoff + p];
                            const int lo_c = static_cast<int>(bc & 0xFu), lo_g = static_cast<int>(bg & 0xFu);
                            const int hi_c = static_cast<int>((bc >> 4) & 0xFu), hi_g = static_cast<int>((bg >> 4) & 0xFu);
                            max_code_diff = std::max(max_code_diff, std::abs(lo_c - lo_g));
                            max_code_diff = std::max(max_code_diff, std::abs(hi_c - hi_g));
                        }
                    } else {
                        for (size_t d = 0; d < hd; ++d) {
                            const int qc = static_cast<int>(static_cast<int8_t>(pc[qoff + d]));
                            const int qg = static_cast<int>(static_cast<int8_t>(pg[qoff + d]));
                            max_code_diff = std::max(max_code_diff, std::abs(qc - qg));
                        }
                    }
                }
            }
        }
        expect_true(max_scale_rel < 1e-5f && max_code_diff <= 1,
                    "t17 CPU open-tail quantization matches GPU sealing (<=1 LSB)");

        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- [T16] Multi-seq packed isolation + error/bounds handling ----
void test_packed_multiseq_isolation_and_errors(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("[T16] Multi-seq packed export/import isolation & bounds checks (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pools[3];
    for (int s = 0; s < 3; ++s) pools[s].init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, B = cfg.block_size;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pools[0].packed_row_bytes();
    const int32_t len0 = 150, len1 = 350;

    std::mt19937 rng(1801 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 7);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k0[2], h_v0[2], h_k1[2], h_v1[2], h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_q) x = nd(rng);
    float *d_k0[2]{}, *d_v0[2]{}, *d_k1[2]{}, *d_v1[2]{}, *d_q = nullptr;
    float *d_sc1 = nullptr, *d_sc2 = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    uint16_t *d_mk1 = nullptr, *d_mv1 = nullptr, *d_mk2 = nullptr, *d_mv2 = nullptr;

    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t18 dq");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t18 h2d q");
    check_gpu(gpu::malloc_device(&d_sc1, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc1");
    check_gpu(gpu::malloc_device(&d_sc2, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t18 sc2");
    check_gpu(gpu::malloc_device(&d_o1, h_q.size() * sizeof(float)), "t18 o1");
    check_gpu(gpu::malloc_device(&d_o2, h_q.size() * sizeof(float)), "t18 o2");
    check_gpu(gpu::malloc_device(&d_mk1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv1");
    check_gpu(gpu::malloc_device(&d_mk2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mk2");
    check_gpu(gpu::malloc_device(&d_mv2, static_cast<size_t>(len1) * kv_stride * sizeof(uint16_t)), "t18 mv2");

    for (int32_t l = 0; l < 2; ++l) {
        h_k0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_v0[l].resize(static_cast<size_t>(len0) * kv_stride);
        h_k1[l].resize(static_cast<size_t>(len1) * kv_stride);
        h_v1[l].resize(static_cast<size_t>(len1) * kv_stride);
        for (float& x : h_k0[l]) x = nd(rng);
        for (float& x : h_v0[l]) x = nd(rng);
        for (float& x : h_k1[l]) x = nd(rng);
        for (float& x : h_v1[l]) x = nd(rng);
        // Plant needle at block 10 in seq 1
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(10 * B + t) * Hk + h) * D + d;
                    h_k1[l][idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v1[l][idx] = (d % 2 == 0) ? 1.25f : -0.75f;
                }
            }
        }
        check_gpu(gpu::malloc_device(&d_k0[l], h_k0[l].size() * sizeof(float)), "t18 dk0");
        check_gpu(gpu::malloc_device(&d_v0[l], h_v0[l].size() * sizeof(float)), "t18 dv0");
        check_gpu(gpu::malloc_device(&d_k1[l], h_k1[l].size() * sizeof(float)), "t18 dk1");
        check_gpu(gpu::malloc_device(&d_v1[l], h_v1[l].size() * sizeof(float)), "t18 dv1");
        check_gpu(gpu::memcpy_sync(d_k0[l], h_k0[l].data(), h_k0[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d k0");
        check_gpu(gpu::memcpy_sync(d_v0[l], h_v0[l].data(), h_v0[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d v0");
        check_gpu(gpu::memcpy_sync(d_k1[l], h_k1[l].data(), h_k1[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d k1");
        check_gpu(gpu::memcpy_sync(d_v1[l], h_v1[l].data(), h_v1[l].size() * sizeof(float), gpu::kHostToDevice), "t18 h2d v1");

        pools[0].append_prefill_chunk_f32(l, d_k0[l], d_v0[l], 0, len0);
        pools[1].append_prefill_chunk_f32(l, d_k1[l], d_v1[l], 0, len1);
    }

    // Snapshot seq 0 before exporting seq 1 -> importing into seq 2
    std::vector<uint8_t> seq0_before[2], seq0_after[2];
    for (int32_t l = 0; l < 2; ++l) {
        seq0_before[l].resize(static_cast<size_t>(len0) * row_b);
        pools[0].export_rows_packed(l, 0, len0, seq0_before[l].data());
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<uint8_t> buf1(static_cast<size_t>(len1) * row_b);
        std::vector<uint8_t> buf2(static_cast<size_t>(len1) * row_b);
        pools[1].export_rows_packed(l, 0, len1, buf1.data());
        pools[2].import_rows_packed(l, buf1.data(), 0, len1);
        pools[2].export_rows_packed(l, 0, len1, buf2.data());
        expect_true(buf1 == buf2, "t18 seq1->seq2 packed round-trip 100% bit-identical");
        verify_page_table_invariants(pools[0], l, "t18_seq0");
        verify_page_table_invariants(pools[1], l, "t18_seq1");
        verify_page_table_invariants(pools[2], l, "t18_seq2");

        // Materialized flushed KV matches bit-for-bit; pre-lookahead page tables & attend() match
        const int32_t flushed = (len1 / B) * B;
        pools[1].materialize_range_f16(l, 0, flushed, d_mk1, d_mv1);
        pools[2].materialize_range_f16(l, 0, flushed, d_mk2, d_mv2);
        pools[1].score_layer_f32(l, d_q, d_sc1);
        pools[2].score_layer_f32(l, d_q, d_sc2);
        attend(d_q, pools[1].hot_k(l), pools[1].hot_v(l), pools[1].effective_pos(len1 - 1), 1, nullptr, 1, d_o1,
               D, Hq, Hk, scale, nullptr);
        attend(d_q, pools[2].hot_k(l), pools[2].hot_v(l), pools[1].effective_pos(len1 - 1), 1, nullptr, 1, d_o2,
               D, Hq, Hk, scale, nullptr);
        check_gpu(gpu::device_synchronize(), "t18 pre-lookahead sync");

        std::vector<int32_t> g1_pre, c1_pre, g2_pre, c2_pre;
        pools[1].read_page_tables(l, g1_pre, c1_pre);
        pools[2].read_page_tables(l, g2_pre, c2_pre);
        expect_true(g1_pre == g2_pre && c1_pre == c2_pre, "t18 seq2 initial page tables match seq1 exactly");

        std::vector<uint16_t> k1(static_cast<size_t>(flushed) * kv_stride), v1(static_cast<size_t>(flushed) * kv_stride);
        std::vector<uint16_t> k2(static_cast<size_t>(flushed) * kv_stride), v2(static_cast<size_t>(flushed) * kv_stride);
        check_gpu(gpu::memcpy_sync(k1.data(), d_mk1, k1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 k1");
        check_gpu(gpu::memcpy_sync(v1.data(), d_mv1, v1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 v1");
        check_gpu(gpu::memcpy_sync(k2.data(), d_mk2, k2.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 k2");
        check_gpu(gpu::memcpy_sync(v2.data(), d_mv2, v2.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t18 v2");
        expect_true(k1 == k2 && v1 == v2, "t18 seq2 materialized K/V matches seq1 bit-for-bit");

        std::vector<float> sc1(static_cast<size_t>(Hk) * cfg.max_blocks()), sc2(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_gpu(gpu::memcpy_sync(sc1.data(), d_sc1, sc1.size() * sizeof(float), gpu::kDeviceToHost), "t18 sc1");
        check_gpu(gpu::memcpy_sync(sc2.data(), d_sc2, sc2.size() * sizeof(float), gpu::kDeviceToHost), "t18 sc2");
        float max_sc_rel = 0.0f;
        const int32_t nb = (len1 + B - 1) / B;
        const int32_t elig_end = nb - cfg.local_blocks;
        for (int32_t h = 0; h < Hk; ++h) {
            int32_t best2 = -1;
            float best_s2 = -std::numeric_limits<float>::infinity();
            for (int32_t b = cfg.sink_blocks; b < elig_end; ++b) {
                const size_t bi = static_cast<size_t>(h) * cfg.max_blocks() + b;
                const float rel = std::fabs(sc1[bi] - sc2[bi]) / std::max(1.0f, std::fabs(sc1[bi]));
                max_sc_rel = std::max(max_sc_rel, rel);
                if (sc2[bi] > best_s2) { best_s2 = sc2[bi]; best2 = b; }
            }
            expect_true(best2 == 10, "t18 seq2 rebuilt index ranks planted needle block 10 #1");
        }
        const float sc_rel_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.25f : 0.02f;
        expect_true(max_sc_rel < sc_rel_tol, "t18 seq2 Quest/Sphere index scores match seq1 closely");

        std::vector<float> o1(h_q.size()), o2(h_q.size());
        check_gpu(gpu::memcpy_sync(o1.data(), d_o1, o1.size() * sizeof(float), gpu::kDeviceToHost), "t18 o1");
        check_gpu(gpu::memcpy_sync(o2.data(), d_o2, o2.size() * sizeof(float), gpu::kDeviceToHost), "t18 o2");
        float max_odiff = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) max_odiff = std::max(max_odiff, std::fabs(o1[i] - o2[i]));
        const float o_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.35f : 0.03f;
        expect_true(max_odiff < o_tol, "t18 seq2 attend() output matches seq1");

        // Post-lookahead: both seq 1 and seq 2 admit needle block 10 + successor block 11
        pools[1].submit_lookahead_f32(l, d_q);
        pools[2].submit_lookahead_f32(l, d_q);
        pools[1].wait_layer_ready(l);
        pools[2].wait_layer_ready(l);
        check_gpu(gpu::device_synchronize(), "t18 post-lookahead sync");
        std::vector<int32_t> g1_post, c1_post, g2_post, c2_post;
        pools[1].read_page_tables(l, g1_post, c1_post);
        pools[2].read_page_tables(l, g2_post, c2_post);
        for (int32_t h = 0; h < Hk; ++h) {
            const int32_t s10 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 10];
            const int32_t s11 = c2_post[static_cast<size_t>(h) * cfg.max_blocks() + 11];
            expect_true(s10 >= cfg.sink_blocks && s10 < cfg.local_slot_start(), "t18 seq2 lookahead admits needle block 10");
            expect_true(s11 >= cfg.sink_blocks && s11 < cfg.local_slot_start(), "t18 seq2 lookahead co-fetches block 11");
        }

        seq0_after[l].resize(static_cast<size_t>(len0) * row_b);
        pools[0].export_rows_packed(l, 0, len0, seq0_after[l].data());
        expect_true(seq0_before[l] == seq0_after[l] && pools[0].seq_len(l) == len0,
                    "t18 seq0 completely untouched by seq1->seq2 packed transfer");
    }

    // Error & bounds checks
    std::vector<uint8_t> dummy(static_cast<size_t>(16) * row_b, 0u);
    pools[0].export_rows_packed(0, 0, 0, nullptr); // count==0 no-op even with nullptr
    pools[0].import_rows_packed(0, nullptr, 0, 0); // count==0 no-op even with nullptr
    expect_throws([&] { pools[0].export_rows_packed(0, 0, -1, dummy.data()); }, "t18 export count < 0 throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), 0, -1); }, "t18 import count < 0 throws");
    expect_throws([&] { pools[0].export_rows_packed(0, 0, 4, nullptr); }, "t18 export nullptr throws");
    expect_throws([&] { pools[0].import_rows_packed(0, nullptr, 0, 4); }, "t18 import nullptr throws");
    expect_throws([&] { pools[0].export_rows_packed(0, -1, 4, dummy.data()); }, "t18 export first < 0 throws");
    expect_throws([&] { pools[0].export_rows_packed(0, len0 - 2, 4, dummy.data()); }, "t18 export past seq_len throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), len0 + 1, 4); }, "t18 import gap (first > seq_len) throws");
    expect_throws([&] { pools[0].import_rows_packed(0, dummy.data(), -1, 4); }, "t18 import first < 0 throws");
    expect_throws([&] { pools[1].import_rows_packed(0, dummy.data(), cfg.max_seq_len - 2, 4); }, "t18 import past max_seq_len throws");

    gpu::free_device(d_mv2);
    gpu::free_device(d_mk2);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_o2);
    gpu::free_device(d_o1);
    gpu::free_device(d_sc2);
    gpu::free_device(d_sc1);
    gpu::free_device(d_q);

    // Also verify packed export/import composes with summary_first_layer (--basinkv-qsa trunk layer 0 has no summary index)
    {
        BasinKvConfig qcfg = cfg;
        qcfg.external_scores = true;
        qcfg.summary_first_layer = 1;
        BasinKvPool qsrc, qdst;
        qsrc.init(qcfg);
        qdst.init(qcfg);
        for (int32_t l = 0; l < 2; ++l) {
            qsrc.append_prefill_chunk_f32(l, d_k1[l], d_v1[l], 0, len1);
            std::vector<uint8_t> qb1(static_cast<size_t>(len1) * row_b);
            std::vector<uint8_t> qb2(static_cast<size_t>(len1) * row_b);
            qsrc.export_rows_packed(l, 0, len1, qb1.data());
            qdst.import_rows_packed(l, qb1.data(), 0, len1);
            qdst.export_rows_packed(l, 0, len1, qb2.data());
            expect_true(qb1 == qb2 && qdst.seq_len(l) == len1,
                        "packed round-trip with summary_first_layer=1 (summaryless layer 0 + summary layer 1)");
            verify_page_table_invariants(qdst, l, "t16_qsa_dst");
        }
    }

    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_v1[l]);
        gpu::free_device(d_k1[l]);
        gpu::free_device(d_v0[l]);
        gpu::free_device(d_k0[l]);
    }
}

// ---- [T17] copy_from after non-block-aligned import_rows_packed (UVA & non-UVA) ----
void test_packed_copy_from_after_import(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("[T17] copy_from after non-block-aligned import_rows_packed (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pools[3];
    for (int s = 0; s < 3; ++s) pools[s].init(cfg);

    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = pools[0].packed_row_bytes();

    std::mt19937 rng(1901 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.85f);

    for (int32_t len : {201, 350}) { // short non-aligned (12*16+9) and sparse non-aligned (21*16+14)
        for (int s = 0; s < 3; ++s) pools[s].reset_all();
        std::vector<float> h_k[2], h_v[2];
        float *d_k[2]{}, *d_v[2]{};
        std::vector<uint8_t> src_buf[2], s1_buf[2], s2_buf[2], s2_after_reset[2];

        for (int32_t l = 0; l < 2; ++l) {
            h_k[l].resize(static_cast<size_t>(len) * kv_stride);
            h_v[l].resize(static_cast<size_t>(len) * kv_stride);
            for (float& x : h_k[l]) x = nd(rng);
            for (float& x : h_v[l]) x = nd(rng);
            check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t19 dk");
            check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t19 dv");
            check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t19 h2d k");
            check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t19 h2d v");

            pools[0].append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, len);
            src_buf[l].resize(static_cast<size_t>(len) * row_b);
            pools[0].export_rows_packed(l, 0, len, src_buf[l].data());
            pools[1].import_rows_packed(l, src_buf[l].data(), 0, len);
        }

        pools[2].copy_from(pools[1]);

        for (int32_t l = 0; l < 2; ++l) {
            expect_true(pools[2].seq_len(l) == len, "t19 copy_from preserves imported non-aligned seq_len");
            verify_page_table_invariants(pools[2], l, "t19_dst");
            s1_buf[l].resize(static_cast<size_t>(len) * row_b);
            s2_buf[l].resize(static_cast<size_t>(len) * row_b);
            pools[1].export_rows_packed(l, 0, len, s1_buf[l].data());
            pools[2].export_rows_packed(l, 0, len, s2_buf[l].data());
            expect_true(s1_buf[l] == src_buf[l] && s2_buf[l] == s1_buf[l],
                        "t19 copy_from after non-aligned packed import is 100% bit-identical (including open tail)");
        }

        // Reset src (seq 1) and verify dst (seq 2) remains bit-identical
        pools[1].reset_all();
        for (int32_t l = 0; l < 2; ++l) {
            s2_after_reset[l].resize(static_cast<size_t>(len) * row_b);
            pools[2].export_rows_packed(l, 0, len, s2_after_reset[l].data());
            expect_true(s2_after_reset[l] == src_buf[l], "t19 dst stays bit-identical after resetting src");
            gpu::free_device(d_v[l]);
            gpu::free_device(d_k[l]);
        }
    }
}

// ---- [T18] Graph decode (device_state_dirty=true) directly followed by packed export/import ----
void test_packed_after_dirty_graph_decode(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("[T18] Dirty graph decode -> direct export_rows_packed / import_rows_packed (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // W = 16 (256 resident)
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool ref_pool, graph_pool;
    ref_pool.init(cfg);
    graph_pool.init(cfg);
    expect_true(graph_pool.is_using_uva(), "t20 graph_pool uses UVA");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const size_t row_b = graph_pool.packed_row_bytes();
    const int32_t prefill_n = 248;
    const int32_t steps1 = 25; // -> 273 (crosses 256 & 272, leaves 1 open-tail row)
    const int32_t steps2 = 5;  // -> 278 (dirty again before rollback import)
    const int32_t total_n = prefill_n + steps1 + steps2;

    std::mt19937 rng(2001 + static_cast<int>(idx_mode) * 13 + static_cast<int>(hq_mode) * 5);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t20 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_ck = nullptr, *d_cv = nullptr;
    long long* d_pos = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t20 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t20 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t20 dq");
    check_gpu(gpu::malloc_device(&d_ck, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dck");
    check_gpu(gpu::malloc_device(&d_cv, static_cast<size_t>(kv_stride) * sizeof(float)), "t20 dcv");
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t20 dpos");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t20 h2d q");

    ref_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_gpu(gpu::stream_synchronize(st), "t20 prefill sync");

    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    graph_pool.join_all_pending(st);
    check_gpu(gpu::begin_capture(st), "t20 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_ck, d_cv, d_pos, st);
    graph_pool.submit_lookahead_graph_f32(0, d_q, st);
    graph_pool.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t20 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t20 instantiate");
    gpu::graph_destroy(graph);

    auto replay_steps = [&](int32_t begin_pos, int32_t n_steps, bool run_ref) {
        for (int32_t s = 0; s < n_steps; ++s) {
            const long long pos = begin_pos + s;
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            if (run_ref) {
                ref_pool.append_decode_token_f32(0, d_k + off, d_v + off, static_cast<int32_t>(pos), st);
                ref_pool.submit_lookahead_f32(0, d_q, st);
            }
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t20 pos");
            check_gpu(gpu::memcpy_async(d_ck, d_k + off, static_cast<size_t>(kv_stride) * sizeof(float), gpu::kDeviceToDevice, st), "t20 ck");
            check_gpu(gpu::memcpy_async(d_cv, d_v + off, static_cast<size_t>(kv_stride) * sizeof(float), gpu::kDeviceToDevice, st), "t20 cv");
            graph_pool.mark_device_state_dirty();
            check_gpu(gpu::graph_launch(exec, st), "t20 launch");
        }
    };

    replay_steps(prefill_n, steps1, /*run_ref=*/true);

    // Export directly while device_state_dirty == true (NO manual sync_host_state()!)
    const int32_t len1 = prefill_n + steps1;
    std::vector<uint8_t> buf_ref(static_cast<size_t>(len1) * row_b);
    std::vector<uint8_t> buf_graph(static_cast<size_t>(len1) * row_b);
    ref_pool.export_rows_packed(0, 0, len1, buf_ref.data(), st);
    graph_pool.export_rows_packed(0, 0, len1, buf_graph.data(), st);
    expect_true(graph_pool.seq_len(0) == len1, "t20 export_rows_packed auto-syncs dirty graph seq_len");
    expect_true(buf_graph == buf_ref, "t20 dirty graph export_rows_packed matches eager 100% bit-identically");

    // Advance 5 more dirty graph steps -> 278, then immediately import_rows_packed (rollback to 260 + 13 -> 273)
    // WITHOUT calling sync_host_state()!
    replay_steps(len1, steps2, /*run_ref=*/false);
    graph_pool.import_rows_packed(0, buf_graph.data() + static_cast<size_t>(260) * row_b, 260, 13, st);
    expect_true(graph_pool.seq_len(0) == len1, "t20 import_rows_packed auto-syncs dirty graph and rolls back");
    verify_page_table_invariants(graph_pool, 0, "t20_after_dirty_import");

    std::vector<uint8_t> buf_after(static_cast<size_t>(len1) * row_b);
    graph_pool.export_rows_packed(0, 0, len1, buf_after.data(), st);
    expect_true(buf_after == buf_graph, "t20 re-export after dirty graph import_rows_packed is 100% bit-identical");

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos);
    gpu::free_device(d_cv);
    gpu::free_device(d_ck);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ---- [T19] Interleaved multi-pool Metal graph replay isolation + batched dirty sync ----
void test_multipool_graph_replay_isolation(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("[T19] Multi-pool Metal graph replay isolation & batched dirty sync (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 4; // W = 10 -> 160 resident tokens
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool pool0, pool1, pool2, ref0, ref1;
    pool0.init(cfg);
    pool1.init(cfg);
    pool2.init(cfg);
    ref0.init(cfg);
    ref1.init(cfg);
    expect_true(pool0.is_using_uva() && pool1.is_using_uva(), "t19 pools use UVA");

    const int32_t L = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride = Hq * D;
    const int32_t prefill0 = 170; // already in sparse steady state (> 160)
    const int32_t prefill1 = 152; // crosses 160 resident boundary during graph replay
    const int32_t steps = 20;
    const int32_t total0 = prefill0 + steps + 1; // +1 eager decode token on layer 0
    const int32_t total1 = prefill1 + steps;

    std::mt19937 rng0(19001 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7);
    std::mt19937 rng1(29003 + static_cast<int>(idx_mode) * 19 + static_cast<int>(hq_mode) * 11);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    std::vector<float> h_k0(static_cast<size_t>(L) * total0 * kv_stride);
    std::vector<float> h_v0(static_cast<size_t>(L) * total0 * kv_stride);
    std::vector<float> h_q0(static_cast<size_t>(L) * q_stride);
    std::vector<float> h_k1(static_cast<size_t>(L) * total1 * kv_stride);
    std::vector<float> h_v1(static_cast<size_t>(L) * total1 * kv_stride);
    std::vector<float> h_q1(static_cast<size_t>(L) * q_stride);
    for (float& x : h_k0) x = nd(rng0);
    for (float& x : h_v0) x = nd(rng0);
    for (float& x : h_q0) x = nd(rng0);
    for (float& x : h_k1) x = nd(rng1);
    for (float& x : h_v1) x = nd(rng1);
    for (float& x : h_q1) x = nd(rng1);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t19 stream");

    float *d_k0 = nullptr, *d_v0 = nullptr, *d_q0 = nullptr, *d_ck0 = nullptr, *d_cv0 = nullptr;
    float *d_k1 = nullptr, *d_v1 = nullptr, *d_q1 = nullptr, *d_ck1 = nullptr, *d_cv1 = nullptr;
    long long *d_pos0 = nullptr, *d_pos1 = nullptr;
    check_gpu(gpu::malloc_device(&d_k0, h_k0.size() * sizeof(float)), "t19 dk0");
    check_gpu(gpu::malloc_device(&d_v0, h_v0.size() * sizeof(float)), "t19 dv0");
    check_gpu(gpu::malloc_device(&d_q0, h_q0.size() * sizeof(float)), "t19 dq0");
    check_gpu(gpu::malloc_device(&d_ck0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dck0");
    check_gpu(gpu::malloc_device(&d_cv0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dcv0");
    check_gpu(gpu::malloc_device(&d_k1, h_k1.size() * sizeof(float)), "t19 dk1");
    check_gpu(gpu::malloc_device(&d_v1, h_v1.size() * sizeof(float)), "t19 dv1");
    check_gpu(gpu::malloc_device(&d_q1, h_q1.size() * sizeof(float)), "t19 dq1");
    check_gpu(gpu::malloc_device(&d_ck1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dck1");
    check_gpu(gpu::malloc_device(&d_cv1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t19 dcv1");
    check_gpu(gpu::malloc_device(&d_pos0, sizeof(long long)), "t19 dpos0");
    check_gpu(gpu::malloc_device(&d_pos1, sizeof(long long)), "t19 dpos1");
    check_gpu(gpu::memcpy_sync(d_k0, h_k0.data(), h_k0.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d k0");
    check_gpu(gpu::memcpy_sync(d_v0, h_v0.data(), h_v0.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d v0");
    check_gpu(gpu::memcpy_sync(d_q0, h_q0.data(), h_q0.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d q0");
    check_gpu(gpu::memcpy_sync(d_k1, h_k1.data(), h_k1.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d k1");
    check_gpu(gpu::memcpy_sync(d_v1, h_v1.data(), h_v1.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d v1");
    check_gpu(gpu::memcpy_sync(d_q1, h_q1.data(), h_q1.size() * sizeof(float), gpu::kHostToDevice), "t19 h2d q1");

    for (int32_t l = 0; l < L; ++l) {
        const size_t base0 = static_cast<size_t>(l) * total0 * kv_stride;
        const size_t base1 = static_cast<size_t>(l) * total1 * kv_stride;
        pool0.append_prefill_chunk_f32(l, d_k0 + base0, d_v0 + base0, 0, prefill0, st);
        ref0.append_prefill_chunk_f32(l, d_k0 + base0, d_v0 + base0, 0, prefill0, st);
        pool1.append_prefill_chunk_f32(l, d_k1 + base1, d_v1 + base1, 0, prefill1, st);
        ref1.append_prefill_chunk_f32(l, d_k1 + base1, d_v1 + base1, 0, prefill1, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t19 prefill sync");

    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    pool0.join_all_pending(st);
    pool1.join_all_pending(st);
    check_gpu(gpu::begin_capture(st), "t19 begin capture");
    for (int32_t l = 0; l < L; ++l) {
        const size_t c_off = static_cast<size_t>(l) * kv_stride;
        const size_t q_off = static_cast<size_t>(l) * q_stride;
        pool0.append_decode_token_graph_f32(l, d_ck0 + c_off, d_cv0 + c_off, d_pos0, st);
        pool0.submit_lookahead_graph_f32(l, d_q0 + q_off, st);
        pool1.append_decode_token_graph_f32(l, d_ck1 + c_off, d_cv1 + c_off, d_pos1, st);
        pool1.submit_lookahead_graph_f32(l, d_q1 + q_off, st);
    }
    pool0.join_bg_in_capture(st);
    pool1.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t19 end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t19 instantiate");
    gpu::graph_destroy(graph);

    for (int32_t s = 0; s < steps; ++s) {
        const long long pos0 = prefill0 + s;
        const long long pos1 = prefill1 + s;
        for (int32_t l = 0; l < L; ++l) {
            const size_t off0 = (static_cast<size_t>(l) * total0 + static_cast<size_t>(pos0)) * kv_stride;
            const size_t off1 = (static_cast<size_t>(l) * total1 + static_cast<size_t>(pos1)) * kv_stride;
            const size_t c_off = static_cast<size_t>(l) * kv_stride;
            const size_t q_off = static_cast<size_t>(l) * q_stride;
            ref0.append_decode_token_f32(l, d_k0 + off0, d_v0 + off0, static_cast<int32_t>(pos0), st);
            ref0.submit_lookahead_f32(l, d_q0 + q_off, st);
            ref1.append_decode_token_f32(l, d_k1 + off1, d_v1 + off1, static_cast<int32_t>(pos1), st);
            ref1.submit_lookahead_f32(l, d_q1 + q_off, st);
            check_gpu(gpu::memcpy_async(d_ck0 + c_off, d_k0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t19 ck0");
            check_gpu(gpu::memcpy_async(d_cv0 + c_off, d_v0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t19 cv0");
            check_gpu(gpu::memcpy_async(d_ck1 + c_off, d_k1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t19 ck1");
            check_gpu(gpu::memcpy_async(d_cv1 + c_off, d_v1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t19 cv1");
        }
        check_gpu(gpu::memcpy_async(d_pos0, &pos0, sizeof(long long), gpu::kHostToDevice, st), "t19 pos0");
        check_gpu(gpu::memcpy_async(d_pos1, &pos1, sizeof(long long), gpu::kHostToDevice, st), "t19 pos1");
        pool0.join_all_pending(st);
        pool1.join_all_pending(st);
        pool0.mark_device_state_dirty();
        pool1.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t19 launch");
    }

    // Eager append on layer 0 of pool0 triggers batched dirty sync across ALL 3 layers in one shot!
    const int32_t extra_pos0 = prefill0 + steps;
    const size_t extra_off0 = static_cast<size_t>(extra_pos0) * kv_stride;
    pool0.append_decode_token_f32(0, d_k0 + extra_off0, d_v0 + extra_off0, extra_pos0, st);
    ref0.append_decode_token_f32(0, d_k0 + extra_off0, d_v0 + extra_off0, extra_pos0, st);
    expect_true(pool0.seq_len(0) == extra_pos0 + 1, "t19 pool0 layer 0 seq_len updated");
    expect_true(pool0.seq_len(1) == prefill0 + steps && pool0.seq_len(2) == prefill0 + steps,
                "t19 batched sync on layer 0 synced dirty layers 1..2 immediately");

    // copy_from while pool1 is STILL dirty (no manual sync_host_state!) uses single batched pre-sync
    pool2.copy_from(pool1, st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool1.seq_len(l) == total1, "t19 pool1 dirty copy_from synced seq_len");
        expect_true(pool2.seq_len(l) == total1, "t19 pool2 copied seq_len from dirty pool1");
    }

    check_gpu(gpu::stream_synchronize(st), "t19 final sync");

    const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * Hk * D;
    const size_t row_b = pool0.packed_row_bytes();
    for (int32_t l = 0; l < L; ++l) {
        verify_page_table_invariants(pool0, l, "t19_pool0");
        verify_page_table_invariants(pool1, l, "t19_pool1");
        verify_page_table_invariants(pool2, l, "t19_pool2");

        std::vector<uint16_t> hk0(hot_elems), hrk0(hot_elems), hv0(hot_elems), hrv0(hot_elems);
        std::vector<uint16_t> hk1(hot_elems), hk2(hot_elems), hrk1(hot_elems);
        check_gpu(gpu::memcpy_sync(hk0.data(), pool0.hot_k(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hk0");
        check_gpu(gpu::memcpy_sync(hrk0.data(), ref0.hot_k(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hrk0");
        check_gpu(gpu::memcpy_sync(hv0.data(), pool0.hot_v(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hv0");
        check_gpu(gpu::memcpy_sync(hrv0.data(), ref0.hot_v(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hrv0");
        check_gpu(gpu::memcpy_sync(hk1.data(), pool1.hot_k(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hk1");
        check_gpu(gpu::memcpy_sync(hk2.data(), pool2.hot_k(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hk2");
        check_gpu(gpu::memcpy_sync(hrk1.data(), ref1.hot_k(l), hot_elems * sizeof(uint16_t), gpu::kDeviceToHost), "t19 d2h hrk1");
        expect_true(hk0 == hrk0 && hv0 == hrv0, "t19 pool0 hot slab matches eager ref0 bit-identically");
        expect_true(hk1 == hrk1 && hk2 == hrk1, "t19 pool1 and pool2 hot slabs match eager ref1 bit-identically");
        expect_true(hk0 != hk1, "t19 pool0 and pool1 remain isolated");

        const int32_t len0 = pool0.seq_len(l);
        std::vector<uint8_t> p0(static_cast<size_t>(len0) * row_b), pr0(static_cast<size_t>(len0) * row_b);
        pool0.export_rows_packed(l, 0, len0, p0.data(), st);
        ref0.export_rows_packed(l, 0, len0, pr0.data(), st);
        expect_true(p0 == pr0, "t19 pool0 packed rows match ref0 bit-identically");

        std::vector<uint8_t> p1(static_cast<size_t>(total1) * row_b), p2(static_cast<size_t>(total1) * row_b),
            pr1(static_cast<size_t>(total1) * row_b);
        pool1.export_rows_packed(l, 0, total1, p1.data(), st);
        pool2.export_rows_packed(l, 0, total1, p2.data(), st);
        ref1.export_rows_packed(l, 0, total1, pr1.data(), st);
        expect_true(p1 == pr1 && p2 == pr1, "t19 pool1 and pool2 packed rows match ref1 bit-identically");
    }

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos1);
    gpu::free_device(d_pos0);
    gpu::free_device(d_cv1);
    gpu::free_device(d_ck1);
    gpu::free_device(d_q1);
    gpu::free_device(d_v1);
    gpu::free_device(d_k1);
    gpu::free_device(d_cv0);
    gpu::free_device(d_ck0);
    gpu::free_device(d_q0);
    gpu::free_device(d_v0);
    gpu::free_device(d_k0);
}

// ---- [T20] Scoped dirty marking & batched multi-layer readback + open-tail preservation ----
void test_scoped_dirty_sync_and_batched_readback() {
    std::printf("[T20] Scoped dirty sync, batched multi-layer readback & open-tail preservation...\n");
    BasinKvConfig cfg;
    cfg.n_layers = 4;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 4;
    cfg.local_blocks = 4; // W = 10 -> 160 resident tokens
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 2;
    cfg.index_mode = BasinIndexMode::kSphereInt4;
    cfg.host_quant = BasinHostQuant::kWhtInt4;

    BasinKvPool pool0, pool1, pool2, pool3, ref0;
    pool0.init(cfg);
    pool1.init(cfg);
    pool2.init(cfg);
    pool3.init(cfg);
    ref0.init(cfg);

    const int32_t L = cfg.n_layers;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride = Hq * D;
    const int32_t pre0 = 170, pre1 = 165, pre2 = 185; // pre2 has 9-row unaligned open tail
    const int32_t steps = 12;
    const int32_t max_tok = 200;

    std::mt19937 rng(20261211);
    std::normal_distribution<float> nd(0.0f, 0.75f);
    std::vector<float> h_k0(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_v0(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_k1(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_v1(static_cast<size_t>(L) * max_tok * kv_stride);
    std::vector<float> h_k2(static_cast<size_t>(L) * pre2 * kv_stride);
    std::vector<float> h_v2(static_cast<size_t>(L) * pre2 * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(L) * q_stride);
    for (float& x : h_k0) x = nd(rng);
    for (float& x : h_v0) x = nd(rng);
    for (float& x : h_k1) x = nd(rng);
    for (float& x : h_v1) x = nd(rng);
    for (float& x : h_k2) x = nd(rng);
    for (float& x : h_v2) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t20b stream");

    float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr, *d_k2 = nullptr, *d_v2 = nullptr;
    float *d_q = nullptr, *d_ck0 = nullptr, *d_cv0 = nullptr, *d_ck1 = nullptr, *d_cv1 = nullptr;
    long long *d_pos0 = nullptr, *d_pos1 = nullptr;
    check_gpu(gpu::malloc_device(&d_k0, h_k0.size() * sizeof(float)), "t20b dk0");
    check_gpu(gpu::malloc_device(&d_v0, h_v0.size() * sizeof(float)), "t20b dv0");
    check_gpu(gpu::malloc_device(&d_k1, h_k1.size() * sizeof(float)), "t20b dk1");
    check_gpu(gpu::malloc_device(&d_v1, h_v1.size() * sizeof(float)), "t20b dv1");
    check_gpu(gpu::malloc_device(&d_k2, h_k2.size() * sizeof(float)), "t20b dk2");
    check_gpu(gpu::malloc_device(&d_v2, h_v2.size() * sizeof(float)), "t20b dv2");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t20b dq");
    check_gpu(gpu::malloc_device(&d_ck0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dck0");
    check_gpu(gpu::malloc_device(&d_cv0, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dcv0");
    check_gpu(gpu::malloc_device(&d_ck1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dck1");
    check_gpu(gpu::malloc_device(&d_cv1, static_cast<size_t>(L) * kv_stride * sizeof(float)), "t20b dcv1");
    check_gpu(gpu::malloc_device(&d_pos0, sizeof(long long)), "t20b dpos0");
    check_gpu(gpu::malloc_device(&d_pos1, sizeof(long long)), "t20b dpos1");
    check_gpu(gpu::memcpy_sync(d_k0, h_k0.data(), h_k0.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d k0");
    check_gpu(gpu::memcpy_sync(d_v0, h_v0.data(), h_v0.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d v0");
    check_gpu(gpu::memcpy_sync(d_k1, h_k1.data(), h_k1.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d k1");
    check_gpu(gpu::memcpy_sync(d_v1, h_v1.data(), h_v1.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d v1");
    check_gpu(gpu::memcpy_sync(d_k2, h_k2.data(), h_k2.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d k2");
    check_gpu(gpu::memcpy_sync(d_v2, h_v2.data(), h_v2.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d v2");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t20b h2d q");

    for (int32_t l = 0; l < L; ++l) {
        const size_t base01 = static_cast<size_t>(l) * max_tok * kv_stride;
        const size_t base2 = static_cast<size_t>(l) * pre2 * kv_stride;
        pool0.append_prefill_chunk_f32(l, d_k0 + base01, d_v0 + base01, 0, pre0, st);
        ref0.append_prefill_chunk_f32(l, d_k0 + base01, d_v0 + base01, 0, pre0, st);
        pool1.append_prefill_chunk_f32(l, d_k1 + base01, d_v1 + base01, 0, pre1, st);
        pool2.append_prefill_chunk_f32(l, d_k2 + base2, d_v2 + base2, 0, pre2, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t20b prefill sync");

    const size_t row_b = pool2.packed_row_bytes();
    std::vector<std::vector<uint8_t>> snap2(static_cast<size_t>(L));
    for (int32_t l = 0; l < L; ++l) {
        snap2[static_cast<size_t>(l)].resize(static_cast<size_t>(pre2) * row_b);
        pool2.export_rows_packed(l, 0, pre2, snap2[static_cast<size_t>(l)].data(), st);
        pool3.import_rows_packed(l, snap2[static_cast<size_t>(l)].data(), 0, pre2, st);
    }

    gpu::Graph graph = nullptr;
    gpu::GraphExec exec = nullptr;
    pool0.join_all_pending(st);
    pool1.join_all_pending(st);
    check_gpu(gpu::begin_capture(st), "t20b begin capture");
    for (int32_t l = 0; l < L; ++l) {
        const size_t c_off = static_cast<size_t>(l) * kv_stride;
        const size_t q_off = static_cast<size_t>(l) * q_stride;
        pool0.append_decode_token_graph_f32(l, d_ck0 + c_off, d_cv0 + c_off, d_pos0, st);
        pool0.submit_lookahead_graph_f32(l, d_q + q_off, st);
        pool1.append_decode_token_graph_f32(l, d_ck1 + c_off, d_cv1 + c_off, d_pos1, st);
        pool1.submit_lookahead_graph_f32(l, d_q + q_off, st);
    }
    pool0.join_bg_in_capture(st);
    pool1.join_bg_in_capture(st);
    check_gpu(gpu::end_capture(st, &graph), "t20b end capture");
    check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t20b instantiate");
    gpu::graph_destroy(graph);

    for (int32_t s = 0; s < steps; ++s) {
        const long long pos0 = pre0 + s;
        const long long pos1 = pre1 + s;
        for (int32_t l = 0; l < L; ++l) {
            const size_t off0 = (static_cast<size_t>(l) * max_tok + static_cast<size_t>(pos0)) * kv_stride;
            const size_t off1 = (static_cast<size_t>(l) * max_tok + static_cast<size_t>(pos1)) * kv_stride;
            const size_t c_off = static_cast<size_t>(l) * kv_stride;
            const size_t q_off = static_cast<size_t>(l) * q_stride;
            ref0.append_decode_token_f32(l, d_k0 + off0, d_v0 + off0, static_cast<int32_t>(pos0), st);
            ref0.submit_lookahead_f32(l, d_q + q_off, st);
            check_gpu(gpu::memcpy_async(d_ck0 + c_off, d_k0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t20b ck0");
            check_gpu(gpu::memcpy_async(d_cv0 + c_off, d_v0 + off0, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t20b cv0");
            check_gpu(gpu::memcpy_async(d_ck1 + c_off, d_k1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t20b ck1");
            check_gpu(gpu::memcpy_async(d_cv1 + c_off, d_v1 + off1, static_cast<size_t>(kv_stride) * sizeof(float),
                                        gpu::kDeviceToDevice, st), "t20b cv1");
        }
        check_gpu(gpu::memcpy_async(d_pos0, &pos0, sizeof(long long), gpu::kHostToDevice, st), "t20b pos0");
        check_gpu(gpu::memcpy_async(d_pos1, &pos1, sizeof(long long), gpu::kHostToDevice, st), "t20b pos1");
        pool0.join_all_pending(st);
        pool1.join_all_pending(st);
        pool0.mark_device_state_dirty();
        pool1.mark_device_state_dirty();
        check_gpu(gpu::graph_launch(exec, st), "t20b launch");
    }

    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool2.seq_len(l) == pre2, "t20b idle pool2 untouched and clean");
        expect_true(pool0.seq_len(l) == pre0, "t20b pool0 host mirror stale until batched sync");
        expect_true(pool1.seq_len(l) == pre1, "t20b pool1 host mirror stale until batched sync");
    }

    pool0.sync_host_state(st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool0.seq_len(l) == pre0 + steps, "t20b pool0 batched sync_host_state updated all layers");
        std::vector<uint8_t> g(static_cast<size_t>(pre0 + steps) * row_b),
            r(static_cast<size_t>(pre0 + steps) * row_b);
        pool0.export_rows_packed(l, 0, pre0 + steps, g.data(), st);
        ref0.export_rows_packed(l, 0, pre0 + steps, r.data(), st);
        expect_true(g == r, "t20b pool0 matches ref0 bit-identically across all layers");
    }

    pool1.truncate_layer(0, 170, st);
    expect_true(pool1.seq_len(0) == 170, "t20b pool1 layer 0 truncated to 170");
    for (int32_t l = 1; l < L; ++l) {
        expect_true(pool1.seq_len(l) == pre1 + steps, "t20b pool1 layers 1..3 auto-synced via batched readback");
        verify_page_table_invariants(pool1, l, "t20b_pool1_after_batched_sync");
    }
    verify_page_table_invariants(pool1, 0, "t20b_pool1_l0_truncated");

    pool3.mark_device_state_dirty();
    pool3.sync_host_state(st);
    for (int32_t l = 0; l < L; ++l) {
        expect_true(pool3.seq_len(l) == pre2, "t20b pool3 seq_len preserved across dirty sync");
        std::vector<uint8_t> out2(static_cast<size_t>(pre2) * row_b), out3(static_cast<size_t>(pre2) * row_b);
        pool2.export_rows_packed(l, 0, pre2, out2.data(), st);
        pool3.export_rows_packed(l, 0, pre2, out3.data(), st);
        expect_true(out2 == snap2[static_cast<size_t>(l)], "t20b idle pool2 bit-identical after active pool replays");
        expect_true(out3 == snap2[static_cast<size_t>(l)], "t20b pool3 open-tail bit-identical after no-op dirty sync");
    }

    gpu::graph_exec_destroy(exec);
    gpu::stream_destroy(st);
    gpu::free_device(d_pos1);
    gpu::free_device(d_pos0);
    gpu::free_device(d_cv1);
    gpu::free_device(d_ck1);
    gpu::free_device(d_cv0);
    gpu::free_device(d_ck0);
    gpu::free_device(d_q);
    gpu::free_device(d_v2);
    gpu::free_device(d_k2);
    gpu::free_device(d_v1);
    gpu::free_device(d_k1);
    gpu::free_device(d_v0);
    gpu::free_device(d_k0);
}

// ---- [T21] Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend/attend_batch ----
void test_q8_hot_short_context_parity() {
    std::printf("[T21] Q8_0 GPU hot slab short-context parity vs dense store_q8 + attend/attend_batch...\n");
    for (int32_t D : {128, 256}) {
        BasinKvConfig f16_cfg;
        f16_cfg.n_layers = 1;
        f16_cfg.n_head_q = 16;
        f16_cfg.n_head_kv = 2;
        f16_cfg.head_dim = D;
        f16_cfg.rope_dim = 64;
        f16_cfg.block_size = 16;
        f16_cfg.sink_blocks = 2;
        f16_cfg.sparse_blocks = 10;
        f16_cfg.local_blocks = 4; // 256 resident tokens
        f16_cfg.max_seq_len = 512;
        f16_cfg.index_mode = BasinIndexMode::kSphereInt4;
        f16_cfg.host_quant = BasinHostQuant::kWhtInt4;
        f16_cfg.hot_quant = BasinHotQuant::kF16;

        BasinKvConfig q8_cfg = f16_cfg;
        q8_cfg.hot_quant = BasinHotQuant::kQ8_0;

        BasinKvPool pool;
        pool.init(q8_cfg);

        expect_true(pool.hot_quant() == BasinHotQuant::kQ8_0, "t21 hot_quant() == kQ8_0");
        expect_true(pool.hot_k(0) == nullptr && pool.hot_v(0) == nullptr, "t21 FP16 hot_k/hot_v null in Q8_0 mode");
        expect_true(pool.hot_k_q8(0) != nullptr && pool.hot_v_q8(0) != nullptr &&
                        pool.hot_k_scale(0) != nullptr && pool.hot_v_scale(0) != nullptr,
                    "t21 Q8_0 hot codes/scales non-null");
        const BasinKvFootprint fp_f16 = basinkv_estimate_footprint(f16_cfg);
        const BasinKvFootprint fp_q8  = pool.footprint();
        expect_true(fp_q8.gpu_hot_kv_bytes * 32ULL == fp_f16.gpu_hot_kv_bytes * 17ULL,
                    "t21 Q8_0 hot slab VRAM is exact 17/32 (-46.875%) of FP16");

        const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv;
        const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
        const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
        const size_t sc_stride = kv_stride / 32u;
        const int32_t n_prefill = 160;
        const int32_t n_decode = 32;
        const int32_t total = n_prefill + n_decode; // 192 <= 256 resident

        std::mt19937 rng(2600 + D);
        std::normal_distribution<float> nd(0.0f, 0.9f);
        std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(total) * hq_stride);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        for (float& x : h_q) x = nd(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        float *d_ob = nullptr, *d_or = nullptr, *d_odb = nullptr, *d_odr = nullptr;
        int8_t *d_rk = nullptr, *d_rv = nullptr;
        uint16_t *d_rks = nullptr, *d_rvs = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t21 dk");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t21 dv");
        check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t21 dq");
        check_gpu(gpu::malloc_device(&d_ob, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t21 ob");
        check_gpu(gpu::malloc_device(&d_or, static_cast<size_t>(n_prefill) * hq_stride * sizeof(float)), "t21 or");
        check_gpu(gpu::malloc_device(&d_odb, hq_stride * sizeof(float)), "t21 odb");
        check_gpu(gpu::malloc_device(&d_odr, hq_stride * sizeof(float)), "t21 odr");
        check_gpu(gpu::malloc_device(&d_rk, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rk");
        check_gpu(gpu::malloc_device(&d_rv, static_cast<size_t>(total) * kv_stride * sizeof(int8_t)), "t21 rv");
        check_gpu(gpu::malloc_device(&d_rks, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rks");
        check_gpu(gpu::malloc_device(&d_rvs, static_cast<size_t>(total) * sc_stride * sizeof(uint16_t)), "t21 rvs");
        check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d k");
        check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d v");
        check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t21 h2d q");

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const Kvq8 bkv_k{pool.hot_k_q8(0), pool.hot_k_scale(0), kv_stride};
        const Kvq8 bkv_v{pool.hot_v_q8(0), pool.hot_v_scale(0), kv_stride};
        const Kvq8 ref_k{d_rk, d_rks, kv_stride};
        const Kvq8 ref_v{d_rv, d_rvs, kv_stride};

        // 1) Prefill chunk [0..160) + attend_batch(Kvq8)
        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, n_prefill);
        store_q8(d_k, d_rk, d_rks, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        store_q8(d_v, d_rv, d_rvs, static_cast<int>(kv_stride), 0, n_prefill, nullptr);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_ob, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, bkv_k, bkv_v);
        attend_batch(nullptr, d_q, nullptr, nullptr, 0, n_prefill, nullptr, 0, nullptr, d_or, D, Hq, Hk, scale,
                     nullptr, 0, 0, false, ref_k, ref_v);

        // 2) Single-token decode [160..192) + attend(Kvq8)
        for (int32_t pos = n_prefill; pos < total; ++pos) {
            const size_t off = static_cast<size_t>(pos) * kv_stride;
            pool.append_decode_token_f32(0, d_k + off, d_v + off, pos);
            store_q8(d_k + off, d_rk, d_rks, static_cast<int>(kv_stride), pos, 1, nullptr);
            store_q8(d_v + off, d_rv, d_rvs, static_cast<int>(kv_stride), pos, 1, nullptr);
        }
        const float* dq_last = d_q + static_cast<size_t>(total - 1) * hq_stride;
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odb, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, bkv_k, bkv_v);
        attend(dq_last, nullptr, nullptr, total - 1, 1, nullptr, 1, d_odr, D, Hq, Hk, scale, nullptr,
               0, 0, false, nullptr, 0, 0, ref_k, ref_v);
        check_gpu(gpu::device_synchronize(), "t21 sync");

        std::vector<int8_t> bk(static_cast<size_t>(total) * kv_stride), rk(static_cast<size_t>(total) * kv_stride);
        std::vector<int8_t> bv(static_cast<size_t>(total) * kv_stride), rv(static_cast<size_t>(total) * kv_stride);
        std::vector<uint16_t> bks(static_cast<size_t>(total) * sc_stride), rks(static_cast<size_t>(total) * sc_stride);
        std::vector<uint16_t> bvs(static_cast<size_t>(total) * sc_stride), rvs(static_cast<size_t>(total) * sc_stride);
        check_gpu(gpu::memcpy_sync(bk.data(), pool.hot_k_q8(0), bk.size(), gpu::kDeviceToHost), "t21 d2h bk");
        check_gpu(gpu::memcpy_sync(rk.data(), d_rk, rk.size(), gpu::kDeviceToHost), "t21 d2h rk");
        check_gpu(gpu::memcpy_sync(bv.data(), pool.hot_v_q8(0), bv.size(), gpu::kDeviceToHost), "t21 d2h bv");
        check_gpu(gpu::memcpy_sync(rv.data(), d_rv, rv.size(), gpu::kDeviceToHost), "t21 d2h rv");
        check_gpu(gpu::memcpy_sync(bks.data(), pool.hot_k_scale(0), bks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h bks");
        check_gpu(gpu::memcpy_sync(rks.data(), d_rks, rks.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h rks");
        check_gpu(gpu::memcpy_sync(bvs.data(), pool.hot_v_scale(0), bvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h bvs");
        check_gpu(gpu::memcpy_sync(rvs.data(), d_rvs, rvs.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t21 d2h rvs");
        expect_true(bks == rks && bvs == rvs, "t21 Q8_0 hot scales bit-identical to dense store_q8");
        int max_cd = 0;
        for (size_t i = 0; i < bk.size(); ++i) {
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bk[i]) - static_cast<int>(rk[i])));
            max_cd = std::max(max_cd, std::abs(static_cast<int>(bv[i]) - static_cast<int>(rv[i])));
        }
        expect_true(max_cd <= 1, "t21 Q8_0 hot codes match dense store_q8 within <= 1 LSB");

        std::vector<float> ob(static_cast<size_t>(n_prefill) * hq_stride), or_(static_cast<size_t>(n_prefill) * hq_stride);
        std::vector<float> odb(hq_stride), odr(hq_stride);
        check_gpu(gpu::memcpy_sync(ob.data(), d_ob, ob.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h ob");
        check_gpu(gpu::memcpy_sync(or_.data(), d_or, or_.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h or");
        check_gpu(gpu::memcpy_sync(odb.data(), d_odb, odb.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h odb");
        check_gpu(gpu::memcpy_sync(odr.data(), d_odr, odr.size() * sizeof(float), gpu::kDeviceToHost), "t21 d2h odr");
        float max_batch_diff = 0.0f, max_dec_diff = 0.0f;
        for (size_t i = 0; i < ob.size(); ++i) max_batch_diff = std::max(max_batch_diff, std::fabs(ob[i] - or_[i]));
        for (size_t i = 0; i < odb.size(); ++i) max_dec_diff = std::max(max_dec_diff, std::fabs(odb[i] - odr[i]));
        expect_true(max_batch_diff < 5e-3f, "t21 attend_batch(Kvq8) matches dense store_q8");
        expect_true(max_dec_diff < 5e-3f, "t21 decode attend(Kvq8) matches dense store_q8");

        gpu::free_device(d_rvs);
        gpu::free_device(d_rks);
        gpu::free_device(d_rv);
        gpu::free_device(d_rk);
        gpu::free_device(d_odr);
        gpu::free_device(d_odb);
        gpu::free_device(d_or);
        gpu::free_device(d_ob);
        gpu::free_device(d_q);
        gpu::free_device(d_v);
        gpu::free_device(d_k);
    }
}

// ---- [T22] Q8_0 hot slab long-context, copy_from, pad_zeros_to, truncate, Metal graph replay & FP16<->Q8_0 cross-load ----
void test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool force_staged) {
    std::printf("[T22] Q8_0 hot slab long-context + copy/pad/truncate + Metal graph + FP16<->Q8_0 cross-load (idx=%s, host=%s, staged=%d)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), force_staged ? 1 : 0);
    BasinKvConfig q8_cfg;
    q8_cfg.n_layers = 2;
    q8_cfg.n_head_q = 8;
    q8_cfg.n_head_kv = 2;
    q8_cfg.head_dim = 256;
    q8_cfg.rope_dim = 64;
    q8_cfg.block_size = 16;
    q8_cfg.sink_blocks = 2;
    q8_cfg.sparse_blocks = 10;
    q8_cfg.local_blocks = 4; // 256 resident tokens
    q8_cfg.max_seq_len = 1024;
    q8_cfg.transfer_cap = 4;
    q8_cfg.index_mode = idx_mode;
    q8_cfg.host_quant = hq_mode;
    q8_cfg.hot_quant = BasinHotQuant::kQ8_0;
    q8_cfg.disable_uva = force_staged;

    BasinKvConfig f16_cfg = q8_cfg;
    f16_cfg.hot_quant = BasinHotQuant::kF16;

    BasinKvPool q8_pool, q8_eager, q8_copy, f16_pool;
    q8_pool.init(q8_cfg);
    q8_eager.init(q8_cfg);
    q8_copy.init(q8_cfg);
    f16_pool.init(f16_cfg);

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t22 stream");

    const int32_t Hq = q8_cfg.n_head_q, Hk = q8_cfg.n_head_kv, D = q8_cfg.head_dim, B = q8_cfg.block_size;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_len = 400;   // 25 full blocks
    const int32_t prefill_open = 407;  // 25 full blocks + 7 open tail rows
    const int32_t dec_steps = 32;
    const int32_t total_len = prefill_open + dec_steps;
    const int32_t needle_blk = 6;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(2707 + static_cast<int>(idx_mode) * 17 + static_cast<int>(hq_mode) * 7 + (force_staged ? 3 : 0));
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> h_k[2], h_v[2], h_q[2];
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(dec_steps + 1) * hq_stride);
        for (float& x : h_q[l]) x = nd(rng);
        h_k[l].resize(static_cast<size_t>(total_len) * kv_stride);
        h_v[l].resize(static_cast<size_t>(total_len) * kv_stride);
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(needle_blk * B + t) * Hk + h) * D + d;
                    h_k[l][idx] = 4.0f * h_q[l][static_cast<size_t>(h * (Hq / Hk)) * D + d];
                    h_v[l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }
    }

    float *d_k[2]{}, *d_v[2]{}, *d_q[2]{};
    float *d_ck[2]{}, *d_cv[2]{}, *d_cq[2]{};
    float *d_og[2]{}, *d_oe[2]{}, *d_of16 = nullptr, *d_sc = nullptr;
    uint16_t *d_mk0 = nullptr, *d_mv0 = nullptr, *d_mk1 = nullptr, *d_mv1 = nullptr;
    long long* d_pos = nullptr;
    for (int32_t l = 0; l < 2; ++l) {
        check_gpu(gpu::malloc_device(&d_q[l], h_q[l].size() * sizeof(float)), "t22 dq");
        check_gpu(gpu::memcpy_sync(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d q");
        check_gpu(gpu::malloc_device(&d_cq[l], hq_stride * sizeof(float)), "t22 dcq");
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t22 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t22 dv");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t22 h2d v");
        check_gpu(gpu::malloc_device(&d_ck[l], kv_stride * sizeof(float)), "t22 dck");
        check_gpu(gpu::malloc_device(&d_cv[l], kv_stride * sizeof(float)), "t22 dcv");
        check_gpu(gpu::malloc_device(&d_og[l], hq_stride * sizeof(float)), "t22 dog");
        check_gpu(gpu::malloc_device(&d_oe[l], hq_stride * sizeof(float)), "t22 doe");
    }
    check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "t22 dpos");
    check_gpu(gpu::malloc_device(&d_of16, hq_stride * sizeof(float)), "t22 dof16");
    check_gpu(gpu::malloc_device(&d_sc, static_cast<size_t>(Hk) * q8_cfg.max_blocks() * sizeof(float)), "t22 dsc");
    check_gpu(gpu::malloc_device(&d_mk0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk0");
    check_gpu(gpu::malloc_device(&d_mv0, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv0");
    check_gpu(gpu::malloc_device(&d_mk1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mk1");
    check_gpu(gpu::malloc_device(&d_mv1, static_cast<size_t>(prefill_open) * kv_stride * sizeof(uint16_t)), "t22 mv1");

    // 1) Two-chunk prefill (199 + 208 = 407) across partial-block seal + resident boundary
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        q8_eager.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l], d_v[l], 0, 199, st);
        f16_pool.append_prefill_chunk_f32(l, d_k[l] + 199 * kv_stride, d_v[l] + 199 * kv_stride, 199, prefill_open - 199, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t22 prefill sync");
    verify_page_table_invariants(q8_pool, 0, "t22_q8_prefill_l0");
    verify_page_table_invariants(q8_pool, 1, "t22_q8_prefill_l1");

    q8_pool.score_layer_f32(0, d_q[0], d_sc, st);
    for (int32_t l = 0; l < 2; ++l) {
        q8_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_eager.submit_lookahead_f32(l, d_q[l], st);
        f16_pool.submit_lookahead_f32(l, d_q[l], st);
        q8_pool.wait_layer_ready(l, st);
        q8_eager.wait_layer_ready(l, st);
        f16_pool.wait_layer_ready(l, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t22 prefill+lookahead sync");

    std::vector<float> sc_h(static_cast<size_t>(Hk) * q8_cfg.max_blocks());
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h sc");
    std::vector<int32_t> g2c, c2g;
    q8_pool.read_page_tables(0, g2c, c2g, st);
    const int32_t M = q8_cfg.max_blocks();
    const int32_t elig_end = ((prefill_open + B - 1) / B) - q8_cfg.local_blocks;
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t22 Q8_0 hot slab ranks planted needle block #1");
        const int32_t s6 = c2g[static_cast<size_t>(h) * M + needle_blk];
        const int32_t s7 = c2g[static_cast<size_t>(h) * M + needle_blk + 1];
        expect_true(s6 >= q8_cfg.sink_blocks && s6 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead admits needle block 6");
        expect_true(s7 >= q8_cfg.sink_blocks && s7 < q8_cfg.local_slot_start(), "t22 Q8_0 lookahead co-fetches block 7");
    }

    // Compare long-context sparse attention Q8_0 hot slab vs FP16 hot slab -> cosine similarity > 0.999
    {
        const Kvq8 kq{q8_pool.hot_k_q8(0), q8_pool.hot_k_scale(0), kv_stride};
        const Kvq8 vq{q8_pool.hot_v_q8(0), q8_pool.hot_v_scale(0), kv_stride};
        const int64_t epos = q8_pool.effective_pos(prefill_open - 1);
        attend(d_q[0], nullptr, nullptr, epos, 1, nullptr, 1, d_oe[0], D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
        attend(d_q[0], f16_pool.hot_k(0), f16_pool.hot_v(0), epos, 1, nullptr, 1, d_of16, D, Hq, Hk, scale, st);
        check_gpu(gpu::stream_synchronize(st), "t22 q8 vs f16 attn sync");
        std::vector<float> oq(hq_stride), of(hq_stride);
        check_gpu(gpu::memcpy_sync(oq.data(), d_oe[0], oq.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oq");
        check_gpu(gpu::memcpy_sync(of.data(), d_of16, of.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h of");
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < oq.size(); ++i) {
            dot += static_cast<double>(oq[i]) * static_cast<double>(of[i]);
            nq  += static_cast<double>(oq[i]) * static_cast<double>(oq[i]);
            nf  += static_cast<double>(of[i]) * static_cast<double>(of[i]);
        }
        const double cos_sim = dot / (std::sqrt(nq) * std::sqrt(nf));
        expect_true(cos_sim > 0.999, "t22 long-context sparse Q8_0 hot attention cosine similarity vs FP16 > 0.999");
    }

    // 2) copy_from, truncate_all, pad_zeros_to, reset_all
    q8_copy.copy_from(q8_pool, st);
    check_gpu(gpu::stream_synchronize(st), "t22 copy sync");
    expect_true(q8_copy.seq_len(0) == prefill_open && q8_copy.seq_len(1) == prefill_open,
                "t22 Q8_0 copy_from preserves seq_len across layers");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_copy_l0");
    q8_pool.materialize_range_f16(0, 0, prefill_open, d_mk0, d_mv0, st);
    q8_copy.materialize_range_f16(0, 0, prefill_open, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t22 copy mat sync");
    std::vector<uint16_t> mk0(static_cast<size_t>(prefill_open) * kv_stride), mk1(static_cast<size_t>(prefill_open) * kv_stride);
    std::vector<uint16_t> mv0(static_cast<size_t>(prefill_open) * kv_stride), mv1(static_cast<size_t>(prefill_open) * kv_stride);
    check_gpu(gpu::memcpy_sync(mk0.data(), d_mk0, mk0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mk0");
    check_gpu(gpu::memcpy_sync(mk1.data(), d_mk1, mk1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mk1");
    check_gpu(gpu::memcpy_sync(mv0.data(), d_mv0, mv0.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mv0");
    check_gpu(gpu::memcpy_sync(mv1.data(), d_mv1, mv1.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 mv1");
    expect_true(mk0 == mk1 && mv0 == mv1, "t22 Q8_0 copy_from reproduces bit-identical materialized KV");
    expect_throws([&] { f16_pool.copy_from(q8_pool, st); }, "t22 copy_from rejects mismatched hot_quant");

    q8_copy.truncate_all(263, st);
    check_gpu(gpu::stream_synchronize(st), "t22 trunc263 sync");
    expect_true(q8_copy.seq_len(0) == 263, "t22 Q8_0 truncate_all(263)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc263");
    q8_copy.truncate_all(100, st);
    check_gpu(gpu::stream_synchronize(st), "t22 trunc100 sync");
    expect_true(q8_copy.seq_len(0) == 100, "t22 Q8_0 truncate_all(100)");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_trunc100");
    q8_copy.pad_zeros_to(0, 280, st);
    check_gpu(gpu::stream_synchronize(st), "t22 pad280 sync");
    expect_true(q8_copy.seq_len(0) == 280, "t22 Q8_0 pad_zeros_to(280) across resident + block boundaries");
    verify_page_table_invariants(q8_copy, 0, "t22_q8_pad280");
    q8_copy.materialize_range_f16(0, 100, 180, d_mk1, d_mv1, st);
    check_gpu(gpu::stream_synchronize(st), "t22 pad mat sync");
    std::vector<uint16_t> pad_k(static_cast<size_t>(180) * kv_stride), pad_v(static_cast<size_t>(180) * kv_stride);
    check_gpu(gpu::memcpy_sync(pad_k.data(), d_mk1, pad_k.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 padk");
    check_gpu(gpu::memcpy_sync(pad_v.data(), d_mv1, pad_v.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t22 padv");
    bool pad_zero_ok = true;
    for (uint16_t h : pad_k) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    for (uint16_t h : pad_v) if ((h & 0x7FFFu) != 0u) pad_zero_ok = false;
    expect_true(pad_zero_ok, "t22 Q8_0 pad_zeros_to produces exact zero materialized rows");
    q8_copy.reset_all(st);
    expect_true(q8_copy.seq_len(0) == 0 && q8_copy.seq_len(1) == 0, "t22 Q8_0 reset_all clears seq_len");

    // 3) 32-step decode across 2 block boundaries (UVA Metal graph replay vs eager; staged eager vs UVA eager)
    float max_step_diff = 0.0f;
    std::vector<float> og(hq_stride), oe(hq_stride);
    if (!force_staged && q8_pool.is_using_uva()) {
        gpu::Graph graph = nullptr;
        gpu::GraphExec exec = nullptr;
        q8_pool.join_all_pending(st);
        check_gpu(gpu::begin_capture(st), "t22 begin capture");
        for (int32_t l = 0; l < 2; ++l) {
            q8_pool.append_decode_token_graph_f32(l, d_ck[l], d_cv[l], d_pos, st);
            const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
            attend(d_cq[l], nullptr, nullptr, 0, 1, nullptr, 1, d_og[l], D, Hq, Hk, scale, st, 0, 0, false,
                   q8_pool.d_eff_pos(l), q8_cfg.resident_tokens(), 0, kq, vq);
            q8_pool.submit_lookahead_graph_f32(l, d_cq[l], st);
        }
        q8_pool.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &graph), "t22 end capture");
        check_gpu(gpu::graph_instantiate(&exec, graph, 0), "t22 instantiate");
        gpu::graph_destroy(graph);

        for (int32_t step = 0; step < dec_steps; ++step) {
            const long long pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t22 pos");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_async(d_ck[l], d_k[l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ck");
                check_gpu(gpu::memcpy_async(d_cv[l], d_v[l] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cv");
                check_gpu(gpu::memcpy_async(d_cq[l], d_q[l] + q_off, hq_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cq");
            }
            q8_pool.mark_device_state_dirty();
            check_gpu(gpu::graph_launch(exec, st), "t22 graph launch");

            for (int32_t l = 0; l < 2; ++l) {
                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_gpu(gpu::stream_synchronize(st), "t22 step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_sync(og.data(), d_og[l], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h og");
                check_gpu(gpu::memcpy_sync(oe.data(), d_oe[l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        gpu::graph_exec_destroy(exec);
        q8_pool.sync_host_state(st);
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 Metal graph 32-step decode matches eager Q8_0");
        expect_true(q8_pool.seq_len(0) == total_len && q8_pool.seq_len(1) == total_len,
                    "t22 Q8_0 Metal graph seq_len synced accurately");
        verify_page_table_invariants(q8_pool, 0, "t22_q8_graph_final_l0");

        // 3b) Also verify single captured Metal graph crossing resident boundary (pos=240..287)
        BasinKvPool q8_cross_g, q8_cross_e;
        q8_cross_g.init(q8_cfg);
        q8_cross_e.init(q8_cfg);
        const int32_t pre240 = 240;
        const int32_t cross_steps = 48;
        q8_cross_g.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        q8_cross_e.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, pre240, st);
        check_gpu(gpu::stream_synchronize(st), "t22 cross pre240 sync");
        q8_cross_g.join_all_pending(st);
        gpu::Graph cg = nullptr;
        gpu::GraphExec cexec = nullptr;
        check_gpu(gpu::begin_capture(st), "t22 cross begin");
        q8_cross_g.append_decode_token_graph_f32(0, d_ck[0], d_cv[0], d_pos, st);
        const Kvq8 ckq{q8_cross_g.hot_k_q8(0), q8_cross_g.hot_k_scale(0), kv_stride};
        const Kvq8 cvq{q8_cross_g.hot_v_q8(0), q8_cross_g.hot_v_scale(0), kv_stride};
        attend(d_cq[0], nullptr, nullptr, 0, 1, nullptr, 1, d_og[0], D, Hq, Hk, scale, st, 0, 0, false,
               q8_cross_g.d_eff_pos(0), q8_cfg.resident_tokens(), 0, ckq, cvq);
        q8_cross_g.submit_lookahead_graph_f32(0, d_cq[0], st);
        q8_cross_g.join_bg_in_capture(st);
        check_gpu(gpu::end_capture(st, &cg), "t22 cross end");
        check_gpu(gpu::graph_instantiate(&cexec, cg, 0), "t22 cross inst");
        gpu::graph_destroy(cg);
        float max_cross_diff = 0.0f;
        for (int32_t step = 0; step < cross_steps; ++step) {
            const long long pos = pre240 + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step % dec_steps) * hq_stride;
            check_gpu(gpu::memcpy_async(d_pos, &pos, sizeof(long long), gpu::kHostToDevice, st), "t22 cpos");
            check_gpu(gpu::memcpy_async(d_ck[0], d_k[0] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 cck");
            check_gpu(gpu::memcpy_async(d_cv[0], d_v[0] + kv_off, kv_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ccv");
            check_gpu(gpu::memcpy_async(d_cq[0], d_q[0] + q_off, hq_stride * sizeof(float), gpu::kDeviceToDevice, st), "t22 ccq");
            q8_cross_g.mark_device_state_dirty();
            check_gpu(gpu::graph_launch(cexec, st), "t22 claunch");

            q8_cross_e.append_decode_token_f32(0, d_k[0] + kv_off, d_v[0] + kv_off, static_cast<int32_t>(pos), st);
            const Kvq8 ekq{q8_cross_e.hot_k_q8(0), q8_cross_e.hot_k_scale(0), kv_stride};
            const Kvq8 evq{q8_cross_e.hot_v_q8(0), q8_cross_e.hot_v_scale(0), kv_stride};
            attend(d_q[0] + q_off, nullptr, nullptr, q8_cross_e.effective_pos(pos), 1, nullptr, 1, d_oe[0],
                   D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
            q8_cross_e.submit_lookahead_f32(0, d_q[0] + q_off, st);
            check_gpu(gpu::stream_synchronize(st), "t22 cross step sync");
            check_gpu(gpu::memcpy_sync(og.data(), d_og[0], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h cog");
            check_gpu(gpu::memcpy_sync(oe.data(), d_oe[0], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h coe");
            for (size_t i = 0; i < og.size(); ++i) max_cross_diff = std::max(max_cross_diff, std::fabs(og[i] - oe[i]));
        }
        gpu::graph_exec_destroy(cexec);
        q8_cross_g.sync_host_state(st);
        expect_true(max_cross_diff < 1e-4f, "t22 Q8_0 Metal graph replay across resident (240->288) + block boundaries matches eager");
        verify_page_table_invariants(q8_cross_g, 0, "t22_q8_cross_final");
    } else if (force_staged) {
        expect_true(!q8_pool.is_using_uva(), "t22 force_staged disables UVA");
        for (int32_t step = 0; step < dec_steps; ++step) {
            const int64_t pos = prefill_open + step;
            const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
            const size_t q_off = static_cast<size_t>(step + 1) * hq_stride;
            for (int32_t l = 0; l < 2; ++l) {
                q8_pool.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 kq{q8_pool.hot_k_q8(l), q8_pool.hot_k_scale(l), kv_stride};
                const Kvq8 vq{q8_pool.hot_v_q8(l), q8_pool.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_pool.effective_pos(pos), 1, nullptr, 1, d_og[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, kq, vq);
                q8_pool.submit_lookahead_f32(l, d_q[l] + q_off, st);

                q8_eager.append_decode_token_f32(l, d_k[l] + kv_off, d_v[l] + kv_off, static_cast<int32_t>(pos), st);
                const Kvq8 ekq{q8_eager.hot_k_q8(l), q8_eager.hot_k_scale(l), kv_stride};
                const Kvq8 evq{q8_eager.hot_v_q8(l), q8_eager.hot_v_scale(l), kv_stride};
                attend(d_q[l] + q_off, nullptr, nullptr, q8_eager.effective_pos(pos), 1, nullptr, 1, d_oe[l],
                       D, Hq, Hk, scale, st, 0, 0, false, nullptr, 0, 0, ekq, evq);
                q8_eager.submit_lookahead_f32(l, d_q[l] + q_off, st);
            }
            check_gpu(gpu::stream_synchronize(st), "t22 staged step sync");
            for (int32_t l = 0; l < 2; ++l) {
                check_gpu(gpu::memcpy_sync(og.data(), d_og[l], og.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h og");
                check_gpu(gpu::memcpy_sync(oe.data(), d_oe[l], oe.size() * sizeof(float), gpu::kDeviceToHost), "t22 d2h oe");
                for (size_t i = 0; i < og.size(); ++i) max_step_diff = std::max(max_step_diff, std::fabs(og[i] - oe[i]));
            }
        }
        expect_true(max_step_diff < 1e-4f, "t22 Q8_0 staged-gather 32-step decode matches reference Q8_0");
    }

    // 4) Cross-load packed compatibility: FP16-hot -> Q8_0-hot and Q8_0-hot -> FP16-hot
    const size_t row_b = f16_pool.packed_row_bytes();
    expect_true(q8_pool.packed_row_bytes() == row_b, "t22 packed_row_bytes identical between FP16 and Q8_0 hot slabs");
    std::vector<uint8_t> f16_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> q8_reexport(static_cast<size_t>(prefill_open) * row_b);
    f16_pool.export_rows_packed(0, 0, prefill_open, f16_packed.data(), st);
    q8_copy.import_rows_packed(0, f16_packed.data(), 0, prefill_open, st);
    q8_copy.export_rows_packed(0, 0, prefill_open, q8_reexport.data(), st);
    expect_true(std::memcmp(f16_packed.data(), q8_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t22 FP16-hot -> Q8_0-hot packed cross-load preserves flushed blocks [0..400) bit-identically");
    q8_copy.score_layer_f32(0, d_q[0], d_sc, st);
    check_gpu(gpu::stream_synchronize(st), "t22 crossload score sync");
    check_gpu(gpu::memcpy_sync(sc_h.data(), d_sc, sc_h.size() * sizeof(float), gpu::kDeviceToHost), "t22 crossload sc");
    for (int32_t h = 0; h < Hk; ++h) {
        int32_t best_b = -1;
        float best_s = -std::numeric_limits<float>::infinity();
        for (int32_t b = q8_cfg.sink_blocks; b < elig_end; ++b) {
            const float s = sc_h[static_cast<size_t>(h) * M + b];
            if (s > best_s) { best_s = s; best_b = b; }
        }
        expect_true(best_b == needle_blk, "t22 FP16->Q8_0 cross-loaded pool ranks needle #1");
    }

    std::vector<uint8_t> q8_src_packed(static_cast<size_t>(prefill_open) * row_b);
    std::vector<uint8_t> f16_reexport(static_cast<size_t>(prefill_open) * row_b);
    q8_pool.export_rows_packed(0, 0, prefill_open, q8_src_packed.data(), st);
    BasinKvPool f16_dst;
    f16_dst.init(f16_cfg);
    f16_dst.import_rows_packed(0, q8_src_packed.data(), 0, prefill_open, st);
    f16_dst.export_rows_packed(0, 0, prefill_open, f16_reexport.data(), st);
    expect_true(std::memcmp(q8_src_packed.data(), f16_reexport.data(), static_cast<size_t>(prefill_len) * row_b) == 0,
                "t22 Q8_0-hot -> FP16-hot packed cross-load preserves flushed blocks [0..400) bit-identically");

    gpu::stream_destroy(st);
    gpu::free_device(d_mv1);
    gpu::free_device(d_mk1);
    gpu::free_device(d_mv0);
    gpu::free_device(d_mk0);
    gpu::free_device(d_sc);
    gpu::free_device(d_of16);
    gpu::free_device(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        gpu::free_device(d_oe[l]);
        gpu::free_device(d_og[l]);
        gpu::free_device(d_cv[l]);
        gpu::free_device(d_ck[l]);
        gpu::free_device(d_v[l]);
        gpu::free_device(d_k[l]);
        gpu::free_device(d_cq[l]);
        gpu::free_device(d_q[l]);
    }
}

// ---- [T23] Q8_0 hot slab with --basinkv-qsa (external_scores + summary_first_layer=1) ----
void test_q8_hot_qsa_external_scores(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("[T23] Q8_0 hot slab + QSA external_scores & summary_first_layer=1 (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_layers = 2;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4; // 256 resident tokens
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    cfg.external_scores = true;
    cfg.summary_first_layer = 1; // layer 0 skips summary index; layer 1 keeps summary index

    BasinKvPool pool;
    pool.init(cfg);
    expect_true(pool.external_scores_buffer(0) != nullptr, "t23 external_scores_buffer(0) non-null");

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st, gpu::kStreamNonBlocking), "t23 stream");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const size_t kv_stride = static_cast<size_t>(Hk) * static_cast<size_t>(D);
    const size_t hq_stride = static_cast<size_t>(Hq) * static_cast<size_t>(D);
    const int32_t prefill_n = 395;
    const int32_t dec_steps = 24;
    const int32_t total = prefill_n + dec_steps;
    const int32_t needle_blk = 7;

    std::mt19937 rng(2300 + static_cast<int>(idx_mode) * 11 + static_cast<int>(hq_mode));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total) * kv_stride);
    std::vector<float> h_q(hq_stride);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "t23 dk");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "t23 dv");
    check_gpu(gpu::malloc_device(&d_q, h_q.size() * sizeof(float)), "t23 dq");
    check_gpu(gpu::malloc_device(&d_out, hq_stride * sizeof(float)), "t23 out");
    check_gpu(gpu::memcpy_sync(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t23 h2d k");
    check_gpu(gpu::memcpy_sync(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t23 h2d v");
    check_gpu(gpu::memcpy_sync(d_q, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t23 h2d q");

    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, prefill_n, st);

    const int32_t M = cfg.max_blocks();
    std::vector<float> h_ext(static_cast<size_t>(Hk) * M, 0.1f);
    for (int32_t h = 0; h < Hk; ++h) h_ext[static_cast<size_t>(h) * M + needle_blk] = 100.0f;
    float* ext_buf = pool.external_scores_buffer(0);
    check_gpu(gpu::memcpy_async(ext_buf, h_ext.data(), h_ext.size() * sizeof(float), gpu::kHostToDevice, st), "t23 ext");
    pool.submit_select_from_scores(0, ext_buf, st, 4);
    pool.submit_lookahead_f32(1, d_q, st);
    pool.wait_layer_ready(0, st);
    pool.wait_layer_ready(1, st);
    check_gpu(gpu::stream_synchronize(st), "t23 sync1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g, st);
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s = c2g[static_cast<size_t>(h) * M + needle_blk];
        expect_true(s >= cfg.sink_blocks && s < cfg.local_slot_start(),
                    "t23 Q8_0 QSA layer 0 admits externally scored needle block");
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    for (int32_t step = 0; step < dec_steps; ++step) {
        const int32_t pos = prefill_n + step;
        const size_t off = static_cast<size_t>(pos) * kv_stride;
        for (int32_t l = 0; l < 2; ++l) {
            pool.append_decode_token_f32(l, d_k + off, d_v + off, pos, st);
            const Kvq8 kq{pool.hot_k_q8(l), pool.hot_k_scale(l), kv_stride};
            const Kvq8 vq{pool.hot_v_q8(l), pool.hot_v_scale(l), kv_stride};
            attend(d_q, nullptr, nullptr, pool.effective_pos(pos), 1, nullptr, 1, d_out, D, Hq, Hk, scale, st,
                   0, 0, false, nullptr, 0, 0, kq, vq);
            if (l == 0) pool.submit_select_from_scores(0, ext_buf, st, 4);
            else pool.submit_lookahead_f32(1, d_q, st);
        }
    }
    check_gpu(gpu::stream_synchronize(st), "t23 dec sync");
    verify_page_table_invariants(pool, 0, "t23_l0_final");
    verify_page_table_invariants(pool, 1, "t23_l1_final");
    std::vector<float> out_h(hq_stride);
    check_gpu(gpu::memcpy_sync(out_h.data(), d_out, out_h.size() * sizeof(float), gpu::kDeviceToHost), "t23 d2h out");
    bool finite_ok = true;
    for (float v : out_h) if (!std::isfinite(v)) finite_ok = false;
    expect_true(finite_ok, "t23 Q8_0 QSA decode attention output finite");

    gpu::stream_destroy(st);
    gpu::free_device(d_out);
    gpu::free_device(d_q);
    gpu::free_device(d_v);
    gpu::free_device(d_k);
}

// ============================================================================
// [T24] basinkv_qsa_reduce_blocks: NaN-safe max, partial tail, empty tail blocks (ratio 4 and 1)
// ============================================================================
void test_qsa_reduce_nan_and_empty_tail() {
    std::printf("[T24] basinkv_qsa_reduce_blocks NaN-safe max + partial / empty tail...\n");
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t24 stream_create");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int32_t Hk = 2, out_stride = 8;
    float *d_qsa = nullptr, *d_out = nullptr;
    check_gpu(gpu::malloc_device(&d_qsa, 16 * sizeof(float)), "t24 dqsa");
    check_gpu(gpu::malloc_device(&d_out, size_t(Hk) * out_stride * sizeof(float)), "t24 dout");
    auto run = [&](const std::vector<float>& h_qsa, int32_t n_out, int32_t ratio) {
        check_gpu(gpu::memcpy_sync(d_qsa, h_qsa.data(), h_qsa.size() * sizeof(float), gpu::kHostToDevice), "t24 h2d");
        basinkv_qsa_reduce_blocks(d_qsa, int32_t(h_qsa.size()), d_out, n_out, out_stride, ratio, Hk, st);
        check_gpu(gpu::stream_synchronize(st), "t24 sync");
        std::vector<float> out(size_t(Hk) * out_stride);
        check_gpu(gpu::memcpy_sync(out.data(), d_out, out.size() * sizeof(float), gpu::kDeviceToHost), "t24 d2h");
        return out;
    };
    auto is_neg_inf = [](float x) { return std::isinf(x) && x < 0.0f; };
    // ratio 4: b0 = {-3, NaN, 2.5, 1} -> 2.5; b1 all NaN -> -inf; b2 partial {-5, -1.25} -> -1.25; b3, b4 empty -> -inf
    {
        const std::vector<float> h = {-3.0f, qnan, 2.5f, 1.0f, qnan, qnan, qnan, qnan, -5.0f, -1.25f};
        const auto out = run(h, 5, 4);
        int bad = 0;
        for (int32_t hh = 0; hh < Hk; ++hh) {
            const float* r = out.data() + size_t(hh) * out_stride;
            if (r[0] != 2.5f) ++bad;
            if (!is_neg_inf(r[1])) ++bad;
            if (r[2] != -1.25f) ++bad;
            if (!is_neg_inf(r[3]) || !is_neg_inf(r[4])) ++bad;
        }
        expect_true(bad == 0, "t24 ratio=4 ignores NaN, keeps partial tail max, pads empty blocks with -inf");
    }
    // ratio 1: values copied, NaN -> -inf, blocks past n_qsa -> -inf
    {
        const std::vector<float> h = {0.5f, qnan, -7.0f};
        const auto out = run(h, 5, 1);
        int bad = 0;
        for (int32_t hh = 0; hh < Hk; ++hh) {
            const float* r = out.data() + size_t(hh) * out_stride;
            if (r[0] != 0.5f || !is_neg_inf(r[1]) || r[2] != -7.0f || !is_neg_inf(r[3]) || !is_neg_inf(r[4])) ++bad;
        }
        expect_true(bad == 0, "t24 ratio=1 copies values, masks NaN, pads tail -inf");
    }
    gpu::free_device(d_out);
    gpu::free_device(d_qsa);
    check_gpu(gpu::stream_destroy(st), "t24 stream_destroy");
}

// Plants value `base + b` into every V element of block b (all heads), so a gathered hot slot names its block.
void fill_block_tagged_kv(std::vector<float>& h_k, std::vector<float>& h_v, int32_t n_tok, int32_t Hk, int32_t D,
                          int32_t B, float base, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    h_k.resize(size_t(n_tok) * Hk * D);
    h_v.resize(h_k.size());
    for (float& x : h_k) x = nd(rng);
    for (int32_t t = 0; t < n_tok; ++t)
        for (int32_t i = 0; i < Hk * D; ++i) h_v[size_t(t) * Hk * D + i] = base + float(t / B);
}

// Counts planted blocks [first, first + n) that sit in a sparse slot whose FP16 V row carries the block tag.
int32_t count_gathered_tagged(BasinKvPool& pool, int32_t layer, int32_t first, int32_t n, float base, void* st) {
    const auto& cfg = pool.config();
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks();
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(layer, g2c, c2g, st);
    std::vector<uint16_t> hv(size_t(cfg.resident_tokens()) * Hk * D);
    check_gpu(gpu::memcpy_sync(hv.data(), pool.hot_v(layer), hv.size() * sizeof(uint16_t), gpu::kDeviceToHost),
              "gathered hot_v d2h");
    int32_t ok = 0;
    for (int32_t b = first; b < first + n; ++b) {
        bool all = true;
        for (int32_t h = 0; h < Hk; ++h) {
            const int32_t slot = c2g[size_t(h) * M + b];
            if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) { all = false; break; }
            const float got = f16_bits_to_f32(hv[(size_t(slot) * cfg.block_size * Hk + h) * D]);
            if (got != round_f32_via_f16(base + float(b))) { all = false; break; }
        }
        ok += all ? 1 : 0;
    }
    return ok;
}

// ============================================================================
// [T25] QSA select across layers and across per-sequence pools (F16 + Q8_0 hot slab)
// ============================================================================
void test_qsa_multilayer_and_per_seq_pools(BasinHotQuant hot) {
    std::printf("[T25] QSA select multi-layer + per-sequence pool isolation (hot=%s)...\n", basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t25 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;    // W = 14 (224 hot tokens)
    cfg.max_seq_len = 1024;  // 64 blocks
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.external_scores = true;
    cfg.summary_first_layer = 2;  // layers 0, 1 externally scored; layer 2 keeps Quest
    cfg.hot_quant = hot;
    const bool f16 = hot == BasinHotQuant::kF16;

    BasinKvPool seq0, seq1;  // one pool per sequence, as Qwen4 / Qwen35 hold them (basinkvs_)
    seq0.init(cfg);
    seq1.init(cfg);
    expect_true(seq0.external_scores_buffer(0) && seq0.external_scores_buffer(0) != seq0.external_scores_buffer(1) &&
                    seq0.external_scores_buffer(0) != seq1.external_scores_buffer(0),
                "t25 external score planes are per layer and per pool");
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks(), B = cfg.block_size;
    const int32_t n_tok = 640;  // 40 blocks > 14 resident -> cold eligible blocks [2, 36)
    std::vector<float> hk0, hv0, hk1, hv1;
    fill_block_tagged_kv(hk0, hv0, n_tok, Hk, D, B, 100.0f, 2501u);
    fill_block_tagged_kv(hk1, hv1, n_tok, Hk, D, B, 300.0f, 2502u);
    float *dk0 = nullptr, *dv0 = nullptr, *dk1 = nullptr, *dv1 = nullptr;
    for (auto [p, h] : {std::pair{&dk0, &hk0}, {&dv0, &hv0}, {&dk1, &hk1}, {&dv1, &hv1}}) {
        check_gpu(gpu::malloc_device(p, h->size() * sizeof(float)), "t25 malloc kv");
        check_gpu(gpu::memcpy_sync(*p, h->data(), h->size() * sizeof(float), gpu::kHostToDevice), "t25 h2d kv");
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        seq0.append_prefill_chunk_f32(l, dk0, dv0, 0, n_tok, st);
        seq1.append_prefill_chunk_f32(l, dk1, dv1, 0, n_tok, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t25 prefill sync");

    // Snapshot seq1 before touching seq0
    std::vector<int32_t> s1g_before[2], s1c_before[2];
    for (int32_t l = 0; l < 2; ++l) seq1.read_page_tables(l, s1g_before[l], s1c_before[l], st);

    // seq0: layer l boosts blocks [6 + 4l, 10 + 4l) through its own score plane
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6 + 4 * l; b < 10 + 4 * l; ++b) sc[size_t(h) * M + b] = 50.0f + float(b);
        seq0.wait_layer_ready(l, st);
        check_gpu(gpu::memcpy_sync(seq0.external_scores_buffer(l), sc.data(), sc.size() * sizeof(float),
                                   gpu::kHostToDevice), "t25 ext h2d");
        seq0.submit_select_from_scores(l, seq0.external_scores_buffer(l), st, 4);
    }
    for (int32_t l = 0; l < 2; ++l) seq0.wait_layer_ready(l, st);
    check_gpu(gpu::stream_synchronize(st), "t25 seq0 select sync");
    for (int32_t l = 0; l < 2; ++l) {
        verify_page_table_invariants(seq0, l, "t25_seq0");
        std::vector<int32_t> g2c, c2g;
        seq0.read_page_tables(l, g2c, c2g, st);
        int32_t in_sparse = 0;
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6 + 4 * l; b < 10 + 4 * l; ++b) {
                const int32_t s = c2g[size_t(h) * M + b];
                in_sparse += (s >= cfg.sink_blocks && s < cfg.local_slot_start()) ? 1 : 0;
            }
        expect_true(in_sparse == 4 * Hk, "t25 seq0 layer selects its own planted blocks");
        if (f16) expect_true(count_gathered_tagged(seq0, l, 6 + 4 * l, 4, 100.0f, st) == 4,
                             "t25 seq0 gathered hot rows carry the planted blocks' values");
    }
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<int32_t> g, c;
        seq1.read_page_tables(l, g, c, st);
        expect_true(g == s1g_before[l] && c == s1c_before[l], "t25 selecting on seq0 leaves seq1 page tables untouched");
    }

    // seq1 through a shared caller buffer (staged copy into its private plane), different blocks
    float* d_shared = nullptr;
    check_gpu(gpu::malloc_device(&d_shared, size_t(Hk) * M * sizeof(float)), "t25 shared scores");
    {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 20; b < 24; ++b) sc[size_t(h) * M + b] = 80.0f;
        check_gpu(gpu::memcpy_sync(d_shared, sc.data(), sc.size() * sizeof(float), gpu::kHostToDevice), "t25 sh h2d");
        seq1.submit_select_from_scores(0, d_shared, st, 4);
        seq1.wait_layer_ready(0, st);
        check_gpu(gpu::stream_synchronize(st), "t25 seq1 select sync");
        verify_page_table_invariants(seq1, 0, "t25_seq1");
        if (f16) expect_true(count_gathered_tagged(seq1, 0, 20, 4, 300.0f, st) == 4,
                             "t25 seq1 gathers its own blocks from a shared caller buffer");
        if (f16) expect_true(count_gathered_tagged(seq0, 0, 6, 4, 100.0f, st) == 4,
                             "t25 selecting on seq1 leaves seq0's gathered rows intact");
    }
    // Layers below summary_first_layer never score from a summary; layer 2 still does
    expect_throws([&] { seq1.score_layer_f32(1, dk1, d_shared, st); }, "t25 score_layer_f32 throws below summary_first_layer");
    seq1.score_layer_f32(2, dk1, d_shared, st);  // dk1 head rows double as a [H_q, D] query (H_q * D <= n_tok * Hk * D)
    check_gpu(gpu::stream_synchronize(st), "t25 layer2 score sync");

    // Decode across a block boundary on both pools with QSA selection each step: still isolated and consistent
    for (int32_t pos = n_tok; pos < n_tok + 20; ++pos) {
        const size_t off = size_t(pos % n_tok) * Hk * D;
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            seq0.append_decode_token_f32(l, dk0 + off, dv0 + off, pos, st);
            seq1.append_decode_token_f32(l, dk1 + off, dv1 + off, pos, st);
        }
        seq0.submit_select_from_scores(0, d_shared, st, 2);
        seq1.submit_select_from_scores(1, d_shared, st, 2);
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) { seq0.wait_layer_ready(l, st); seq1.wait_layer_ready(l, st); }
    check_gpu(gpu::stream_synchronize(st), "t25 decode sync");
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        expect_true(seq0.seq_len(l) == n_tok + 20 && seq1.seq_len(l) == n_tok + 20, "t25 decode seq_len per pool");
        verify_page_table_invariants(seq0, l, "t25_seq0_decode");
        verify_page_table_invariants(seq1, l, "t25_seq1_decode");
    }

    gpu::free_device(d_shared);
    for (float* p : {dk0, dv0, dk1, dv1}) gpu::free_device(p);
    check_gpu(gpu::stream_destroy(st), "t25 stream_destroy");
}

// ============================================================================
// [T26] Per-sequence pool isolation: reset / truncate one sequence, copy_from into fresh and non-empty pools,
//       and the draft-layer gap a batched step leaves (pad_zeros_to), for F16 and Q8_0 hot slabs
// ============================================================================
void test_per_seq_isolation_copy_and_gap(BasinIndexMode idx_mode, BasinHostQuant hq_mode, BasinHotQuant hot) {
    std::printf("[T26] per-sequence isolation, copy_from, draft-gap pad (idx=%s, host=%s, hot=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t26 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 2;  // layer 0 = trunk, layer 1 = draft
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 10;
    cfg.local_blocks = 4;  // 256 resident tokens
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.hot_quant = hot;
    const int32_t Hk = cfg.n_head_kv, D = cfg.head_dim, kv_stride = Hk * D;
    const int32_t total_n = 400;

    std::vector<float> h_k[2], h_v[2];
    float *d_k[2]{}, *d_v[2]{};
    std::mt19937 rng(2600u + uint32_t(idx_mode) * 7u + uint32_t(hq_mode) * 3u + uint32_t(hot));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    for (int32_t l = 0; l < 2; ++l) {
        h_k[l].resize(size_t(total_n) * kv_stride);
        h_v[l].resize(h_k[l].size());
        for (float& x : h_k[l]) x = nd(rng);
        for (float& x : h_v[l]) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_k[l], h_k[l].size() * sizeof(float)), "t26 dk");
        check_gpu(gpu::malloc_device(&d_v[l], h_v[l].size() * sizeof(float)), "t26 dv");
        check_gpu(gpu::memcpy_sync(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), gpu::kHostToDevice), "t26 k");
        check_gpu(gpu::memcpy_sync(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), gpu::kHostToDevice), "t26 v");
    }
    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_gpu(gpu::malloc_device(&d_mk, size_t(total_n) * kv_stride * sizeof(uint16_t)), "t26 dmk");
    check_gpu(gpu::malloc_device(&d_mv, size_t(total_n) * kv_stride * sizeof(uint16_t)), "t26 dmv");
    auto mat = [&](BasinKvPool& p, int32_t layer, int32_t n, std::vector<uint16_t>& mk, std::vector<uint16_t>& mv) {
        p.materialize_range_f16(layer, 0, n, d_mk, d_mv, st);
        check_gpu(gpu::stream_synchronize(st), "t26 mat sync");
        mk.resize(size_t(n) * kv_stride);
        mv.resize(mk.size());
        check_gpu(gpu::memcpy_sync(mk.data(), d_mk, mk.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 mk");
        check_gpu(gpu::memcpy_sync(mv.data(), d_mv, mv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t26 mv");
    };
    const bool int4 = hq_mode == BasinHostQuant::kWhtInt4;
    const float rel_l2_tol = int4 ? 0.25f : 0.03f;
    auto rows_close = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv, int32_t r0, int32_t r1,
                          int32_t ref_layer) {
        double ek = 0, nk = 0, ev = 0, nv = 0;
        for (size_t i = size_t(r0) * kv_stride; i < size_t(r1) * kv_stride; ++i) {
            const float gk = f16_bits_to_f32(mk[i]), gv = f16_bits_to_f32(mv[i]);
            if (!std::isfinite(gk) || !std::isfinite(gv)) return false;
            const double rk = h_k[ref_layer][i], rv = h_v[ref_layer][i];
            ek += (gk - rk) * (gk - rk); nk += rk * rk;
            ev += (gv - rv) * (gv - rv); nv += rv * rv;
        }
        return std::sqrt(ek / (nk + 1e-12)) < rel_l2_tol && std::sqrt(ev / (nv + 1e-12)) < rel_l2_tol;
    };
    auto rows_zero = [&](const std::vector<uint16_t>& mk, const std::vector<uint16_t>& mv, int32_t r0, int32_t r1) {
        for (size_t i = size_t(r0) * kv_stride; i < size_t(r1) * kv_stride; ++i)
            if ((mk[i] & 0x7FFFu) != 0u || (mv[i] & 0x7FFFu) != 0u) return false;  // -0.0 from WHT sign flips is zero
        return true;
    };

    // (a) Isolation: two sequences' pools, reset / truncate one, the other's KV and tables stay bit-identical
    {
        BasinKvPool a, b;
        a.init(cfg);
        b.init(cfg);
        for (int32_t l = 0; l < 2; ++l) {
            a.append_prefill_chunk_f32(l, d_k[0], d_v[0], 0, 330, st);
            b.append_prefill_chunk_f32(l, d_k[1], d_v[1], 0, 300, st);
        }
        std::vector<uint16_t> bk0, bv0, bk1, bv1;
        std::vector<int32_t> bg0, bc0, bg1, bc1;
        mat(b, 0, 300, bk0, bv0);
        b.read_page_tables(0, bg0, bc0, st);
        a.truncate_layer(0, 120, st);
        a.truncate_all(200, st);
        a.reset_layer(1, st);
        mat(b, 0, 300, bk1, bv1);
        b.read_page_tables(0, bg1, bc1, st);
        expect_true(a.seq_len(0) == 120 && a.seq_len(1) == 0 && b.seq_len(0) == 300 && b.seq_len(1) == 300,
                    "t26a truncate/reset change only the pool they are called on");
        expect_true(bk0 == bk1 && bv0 == bv1 && bg0 == bg1 && bc0 == bc1,
                    "t26a other sequence's KV and page tables are bit-identical after truncate/reset");
        verify_page_table_invariants(a, 0, "t26a_trunc");
        a.reset_all(st);
        mat(b, 0, 300, bk1, bv1);
        expect_true(bk0 == bk1 && bv0 == bv1 && a.seq_len(0) == 0, "t26a reset_all on one pool leaves the other intact");
        // Truncated pool decodes again from the cut point
        a.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, 260, st);
        for (int32_t pos = 260; pos < 280; ++pos)
            a.append_decode_token_f32(0, d_k[0] + size_t(pos) * kv_stride, d_v[0] + size_t(pos) * kv_stride, pos, st);
        std::vector<uint16_t> ak, av;
        mat(a, 0, 280, ak, av);
        expect_true(rows_close(ak, av, 0, 280, 0), "t26a reset pool re-prefills and decodes accurately");
    }

    // (b) Draft gap: trunk advanced past the draft layer (batched step without the draft layer), then
    //     copy_from both ways (fresh and non-empty destination) and pad_zeros_to the draft layer.
    {
        const int32_t P = 192, target = 312;  // gap crosses resident_tokens = 256
        BasinKvPool s0, s1;
        s0.init(cfg);
        s1.init(cfg);
        s0.append_prefill_chunk_f32(0, d_k[0], d_v[0], 0, P, st);
        s0.append_prefill_chunk_f32(1, d_k[1], d_v[1], 0, P, st);
        s1.copy_from(s0, st);  // fresh destination
        expect_true(s1.seq_len(0) == P && s1.seq_len(1) == P, "t26b copy_from into a fresh pool");
        for (int32_t pos = P; pos < target; ++pos)
            s1.append_decode_token_f32(0, d_k[0] + size_t(pos) * kv_stride, d_v[0] + size_t(pos) * kv_stride, pos, st);
        // s0 gets unrelated content first so copy_from overwrites a non-empty pool
        s0.append_prefill_chunk_f32(0, d_k[1], d_v[1], 0, 350, st);
        s0.copy_from(s1, st);
        expect_true(s0.seq_len(0) == target && s0.seq_len(1) == P, "t26b copy_from into a non-empty pool");
        verify_page_table_invariants(s0, 0, "t26b_copy_nonempty");
        std::vector<uint16_t> k0, v0, k1, v1;
        mat(s0, 0, target, k0, v0);
        mat(s1, 0, target, k1, v1);
        expect_true(k0 == k1 && v0 == v1, "t26b copy_from over non-empty pool reproduces source KV bit-exactly");
        expect_true(rows_close(k0, v0, 0, target, 0), "t26b copied trunk KV matches the reference");

        expect_throws([&] {
            s0.append_decode_token_f32(1, d_k[1] + size_t(target) * kv_stride, d_v[1] + size_t(target) * kv_stride,
                                       target, st);
        }, "t26b decode append past the draft layer's end without pad throws");
        s0.pad_zeros_to(1, target, st);
        s0.pad_zeros_to(1, target, st);
        s0.pad_zeros_to(1, 200, st);
        expect_true(s0.seq_len(1) == target, "t26b pad_zeros_to is idempotent and never truncates");
        verify_page_table_invariants(s0, 1, "t26b_pad");
        s0.append_prefill_chunk_f32(1, d_k[1] + size_t(target) * kv_stride, d_v[1] + size_t(target) * kv_stride,
                                    target, 40, st);
        s0.append_decode_token_f32(1, d_k[1] + size_t(352) * kv_stride, d_v[1] + size_t(352) * kv_stride, 352, st);
        expect_true(s0.seq_len(1) == 353, "t26b draft layer continues after the pad");
        std::vector<uint16_t> mk, mv;
        mat(s0, 1, 353, mk, mv);
        expect_true(rows_close(mk, mv, 0, P, 1), "t26b draft rows before the gap intact");
        expect_true(rows_zero(mk, mv, P, target), "t26b draft gap rows are exact zero");
        expect_true(rows_close(mk, mv, target, 353, 1), "t26b draft rows after the gap accurate");
        // s1 was the copy source and must be unaffected by s0's pad / append
        expect_true(s1.seq_len(1) == P, "t26b copy source untouched by destination's pad");

        // Lazy-flush boundary: decode to exactly 64 then pad to 90
        s1.reset_all(st);
        s1.append_prefill_chunk_f32(1, d_k[1], d_v[1], 0, 60, st);
        for (int32_t pos = 60; pos < 64; ++pos)
            s1.append_decode_token_f32(1, d_k[1] + size_t(pos) * kv_stride, d_v[1] + size_t(pos) * kv_stride, pos, st);
        s1.pad_zeros_to(1, 90, st);
        mat(s1, 1, 90, mk, mv);
        expect_true(s1.seq_len(1) == 90 && rows_close(mk, mv, 0, 64, 1) && rows_zero(mk, mv, 64, 90),
                    "t26b block-boundary pad keeps [0, 64) and zero-pads [64, 90)");
    }

    gpu::free_device(d_mv);
    gpu::free_device(d_mk);
    for (int32_t l = 0; l < 2; ++l) { gpu::free_device(d_v[l]); gpu::free_device(d_k[l]); }
    check_gpu(gpu::stream_destroy(st), "t26 stream_destroy");
}

// ============================================================================
// [T27] Summary-index skip: summaryless layers seal KV, lookahead is a no-op, copy_from keeps the skip,
//       and Q8_0 hot slab + QSA select on the skipped layer (Quest + Sphere)
// ============================================================================
void test_summary_skip_copy_and_q8(BasinIndexMode idx_mode, BasinHotQuant hot) {
    std::printf("[T27] summary skip x copy_from x QSA (idx=%s, hot=%s)...\n", basinkv_index_mode_name(idx_mode),
                basinkv_hot_quant_name(hot));
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "t27 stream_create");
    BasinKvConfig cfg;
    cfg.n_layers = 3;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;  // 224 resident
    cfg.max_seq_len = 512;
    cfg.transfer_cap = 4;
    cfg.successor_cofetch = false;
    cfg.index_mode = idx_mode;
    // INT8 host KV for both index modes: the block-tag rows are constant per token, which INT8 stores exactly while
    // WHT-INT4 smears one tag value across a whole row (WHT-INT4 x skip is covered by T11 / T12 / T23).
    cfg.host_quant = BasinHostQuant::kInt8;
    cfg.hot_quant = hot;
    cfg.external_scores = true;
    cfg.summary_first_layer = 2;
    const bool f16 = hot == BasinHotQuant::kF16;
    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim, M = cfg.max_blocks(), B = cfg.block_size;

    BasinKvConfig cfg_all = cfg;
    cfg_all.summary_first_layer = 0;
    const auto fp_all = basinkv_estimate_footprint(cfg_all), fp_skip = basinkv_estimate_footprint(cfg);
    expect_true(fp_all.gpu_hot_kv_bytes == fp_skip.gpu_hot_kv_bytes && fp_skip.gpu_index_bytes < fp_all.gpu_index_bytes,
                "t27 summary skip saves index bytes only");

    const int32_t prefill_n = 340, dec_n = 20, total_n = prefill_n + dec_n;  // decode crosses block 21 -> 22
    std::vector<float> h_k, h_v;
    fill_block_tagged_kv(h_k, h_v, total_n, Hk, D, B, 100.0f, 2700u + uint32_t(idx_mode) * 5u + uint32_t(hot));
    std::vector<float> h_q(size_t(Hq) * D);
    std::mt19937 rng(2799u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& x : h_q) x = nd(rng);
    float *dk = nullptr, *dv = nullptr, *dq = nullptr, *dsc = nullptr;
    check_gpu(gpu::malloc_device(&dk, h_k.size() * sizeof(float)), "t27 dk");
    check_gpu(gpu::malloc_device(&dv, h_v.size() * sizeof(float)), "t27 dv");
    check_gpu(gpu::malloc_device(&dq, h_q.size() * sizeof(float)), "t27 dq");
    check_gpu(gpu::malloc_device(&dsc, size_t(Hk) * M * sizeof(float)), "t27 dsc");
    check_gpu(gpu::memcpy_sync(dk, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice), "t27 k");
    check_gpu(gpu::memcpy_sync(dv, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice), "t27 v");
    check_gpu(gpu::memcpy_sync(dq, h_q.data(), h_q.size() * sizeof(float), gpu::kHostToDevice), "t27 q");

    BasinKvPool s0, s1;
    s0.init(cfg);
    s1.init(cfg);
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        s0.append_prefill_chunk_f32(l, dk, dv, 0, prefill_n, st);
        for (int32_t p = prefill_n; p < total_n; ++p)
            s0.append_decode_token_f32(l, dk + size_t(p) * Hk * D, dv + size_t(p) * Hk * D, p, st);
    }
    check_gpu(gpu::stream_synchronize(st), "t27 fill sync");

    // Summaryless layer 0 still sealed its KV (open tail + flushed blocks) accurately
    {
        uint16_t *mk = nullptr, *mv = nullptr;
        check_gpu(gpu::malloc_device(&mk, size_t(total_n) * Hk * D * sizeof(uint16_t)), "t27 mk");
        check_gpu(gpu::malloc_device(&mv, size_t(total_n) * Hk * D * sizeof(uint16_t)), "t27 mv");
        s0.materialize_range_f16(0, 0, total_n, mk, mv, st);
        check_gpu(gpu::stream_synchronize(st), "t27 mat sync");
        std::vector<uint16_t> hv(size_t(total_n) * Hk * D);
        check_gpu(gpu::memcpy_sync(hv.data(), mv, hv.size() * sizeof(uint16_t), gpu::kDeviceToHost), "t27 hv");
        int32_t bad = 0;
        for (int32_t t = 0; t < total_n; ++t) {
            const float ref = 100.0f + float(t / B), got = f16_bits_to_f32(hv[size_t(t) * Hk * D]);
            if (std::fabs(got - ref) > 0.02f * ref) ++bad;
        }
        expect_true(bad == 0, "t27 summaryless layer seals and materializes its KV accurately");
        gpu::free_device(mv);
        gpu::free_device(mk);
    }

    // Lookahead on a summaryless layer is a no-op; score / read index throw there
    std::vector<int32_t> g_b, c_b, g_a, c_a;
    s0.read_page_tables(0, g_b, c_b, st);
    s0.submit_lookahead_f32(0, dq, st);
    s0.wait_layer_ready(0, st);
    check_gpu(gpu::stream_synchronize(st), "t27 lookahead sync");
    s0.read_page_tables(0, g_a, c_a, st);
    expect_true(g_b == g_a && c_b == c_a && s0.read_admitted_count(0, st) == 0,
                "t27 lookahead on a summaryless layer leaves page tables unchanged");
    expect_throws([&] { s0.score_layer_f32(1, dq, dsc, st); }, "t27 score_layer_f32 throws below summary_first_layer");

    // copy_from keeps the skip: destination layer 1 still has no summary, layer 2 summary bit-identical
    s1.copy_from(s0, st);
    expect_throws([&] { s1.score_layer_f32(0, dq, dsc, st); }, "t27 copied pool layer 0 still summaryless");
    if (idx_mode == BasinIndexMode::kSphereInt4) {
        std::vector<uint8_t> p0, p1; std::vector<float> c0, c1; std::vector<uint16_t> r0, r1;
        s0.read_sphere_index(2, p0, c0, r0, st);
        s1.read_sphere_index(2, p1, c1, r1, st);
        bool finite = !c0.empty();
        for (float x : c0) finite = finite && std::isfinite(x);
        expect_true(finite && p0 == p1 && c0 == c1 && r0 == r1, "t27 copy_from keeps layer 2 Sphere summary bit-identical");
        std::vector<uint8_t> pk; std::vector<float> sc; std::vector<uint16_t> rd;
        expect_throws([&] { s1.read_sphere_index(1, pk, sc, rd, st); }, "t27 read_sphere_index throws on copied skip layer");
    } else {
        std::vector<int8_t> a0, b0, a1, b1; std::vector<float> c0, d0, c1, d1;
        s0.read_quest_index(2, a0, b0, c0, d0, st);
        s1.read_quest_index(2, a1, b1, c1, d1, st);
        bool finite = !c0.empty();
        for (float x : c0) finite = finite && std::isfinite(x);
        expect_true(finite && a0 == a1 && b0 == b1 && c0 == c1 && d0 == d1,
                    "t27 copy_from keeps layer 2 Quest summary bit-identical");
        std::vector<int8_t> x0, x1; std::vector<float> y0, y1;
        expect_throws([&] { s1.read_quest_index(1, x0, x1, y0, y1, st); }, "t27 read_quest_index throws on copied skip layer");
    }

    // QSA select on the copied pool's skipped layer gathers planted blocks; source pool unaffected
    std::vector<int32_t> g_src, c_src;
    s0.read_page_tables(0, g_src, c_src, st);
    {
        std::vector<float> sc(size_t(Hk) * M, -10.0f);
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6; b < 10; ++b) sc[size_t(h) * M + b] = 90.0f;
        s1.wait_layer_ready(0, st);
        check_gpu(gpu::memcpy_sync(s1.external_scores_buffer(0), sc.data(), sc.size() * sizeof(float),
                                   gpu::kHostToDevice), "t27 ext h2d");
        s1.submit_select_from_scores(0, s1.external_scores_buffer(0), st, 4);
        s1.wait_layer_ready(0, st);
        check_gpu(gpu::stream_synchronize(st), "t27 select sync");
        std::vector<int32_t> g2c, c2g;
        s1.read_page_tables(0, g2c, c2g, st);
        int32_t in_sparse = 0;
        for (int32_t h = 0; h < Hk; ++h)
            for (int32_t b = 6; b < 10; ++b) {
                const int32_t s = c2g[size_t(h) * M + b];
                in_sparse += (s >= cfg.sink_blocks && s < cfg.local_slot_start()) ? 1 : 0;
            }
        expect_true(in_sparse == 4 * Hk, "t27 QSA select on the copied skip layer admits planted blocks");
        if (f16) expect_true(count_gathered_tagged(s1, 0, 6, 4, 100.0f, st) == 4,
                             "t27 gathered rows carry the planted blocks' values");
        verify_page_table_invariants(s1, 0, "t27_select");
        std::vector<int32_t> g_src2, c_src2;
        s0.read_page_tables(0, g_src2, c_src2, st);
        expect_true(g_src == g_src2 && c_src == c_src2, "t27 selecting on the copy leaves the source pool untouched");
    }

    gpu::free_device(dsc);
    gpu::free_device(dq);
    gpu::free_device(dv);
    gpu::free_device(dk);
    check_gpu(gpu::stream_destroy(st), "t27 stream_destroy");
}

void test_wave1_defer_hot_rebuild_and_trunc0(BasinHostQuant hq, BasinHotQuant hotq) {
    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "w1 stream");

    const int32_t H_q = 4, H_kv = 2, D = 64, B = 16;
    const size_t kv_stride = static_cast<size_t>(H_kv) * D;

    // 1) Multi-pack prefill (> 2048 tokens: 2560 tokens in 10 x 256-tok packs) with defer_hot_rebuild
    //    vs immediate rebuild: exact materialize_range_f16 parity on every pack + exact final hot slab & page tables.
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = H_q;
        cfg.n_head_kv = H_kv;
        cfg.head_dim = D;
        cfg.block_size = B;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 112;
        cfg.local_blocks = 12;
        cfg.max_seq_len = 3072;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = hq;
        cfg.hot_quant = hotq;
        // W = 4 + 112 + 12 = 128 blocks (tail slot is the last local slot) -> W * B = 2048 resident tokens
        expect_true(cfg.resident_tokens() == 2048, "w1 defer test expects 2048 resident tokens");

        const int32_t total_prefill = 2560;
        const int32_t total_decode = 20;
        const int32_t total_n = total_prefill + total_decode;
        std::mt19937 rng(0x57415631u + static_cast<uint32_t>(hq) * 7u + static_cast<uint32_t>(hotq));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
        for (auto& x : h_k) x = dist(rng);
        for (auto& x : h_v) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr;
        uint16_t *dk_ref = nullptr, *dv_ref = nullptr, *dk_def = nullptr, *dv_def = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "w1 d_k");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "w1 d_v");
        check_gpu(gpu::memcpy_async(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice, st), "w1 h2d k");
        check_gpu(gpu::memcpy_async(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice, st), "w1 h2d v");
        const size_t mat_bytes = static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t);
        check_gpu(gpu::malloc_device(&dk_ref, mat_bytes), "w1 dk_ref");
        check_gpu(gpu::malloc_device(&dv_ref, mat_bytes), "w1 dv_ref");
        check_gpu(gpu::malloc_device(&dk_def, mat_bytes), "w1 dk_def");
        check_gpu(gpu::malloc_device(&dv_def, mat_bytes), "w1 dv_def");

        BasinKvPool ref_pool, def_pool;
        ref_pool.init(cfg);
        def_pool.init(cfg);

        const int32_t pack_sz = 256;
        const int32_t n_packs = total_prefill / pack_sz;
        for (int32_t p = 0; p < n_packs; ++p) {
            const int32_t start = p * pack_sz;
            const bool more = (p + 1 < n_packs);
            ref_pool.append_prefill_chunk_f32(0, d_k + size_t(start) * kv_stride, d_v + size_t(start) * kv_stride,
                                              start, pack_sz, st, false);
            def_pool.append_prefill_chunk_f32(0, d_k + size_t(start) * kv_stride, d_v + size_t(start) * kv_stride,
                                              start, pack_sz, st, more);
            if (start + pack_sz > cfg.resident_tokens()) {
                const int32_t cur_len = start + pack_sz;
                ref_pool.materialize_range_f16(0, 0, cur_len, dk_ref, dv_ref, st);
                def_pool.materialize_range_f16(0, 0, cur_len, dk_def, dv_def, st);
                std::vector<uint16_t> kr(size_t(cur_len) * kv_stride), vr(size_t(cur_len) * kv_stride);
                std::vector<uint16_t> kd(size_t(cur_len) * kv_stride), vd(size_t(cur_len) * kv_stride);
                check_gpu(gpu::memcpy_async(kr.data(), dk_ref, kr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 kr");
                check_gpu(gpu::memcpy_async(vr.data(), dv_ref, vr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 vr");
                check_gpu(gpu::memcpy_async(kd.data(), dk_def, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 kd");
                check_gpu(gpu::memcpy_async(vd.data(), dv_def, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 vd");
                check_gpu(gpu::stream_synchronize(st), "w1 mat sync");
                expect_true(kr == kd && vr == vd, "w1 defer_hot_rebuild intermediate materialize_range_f16 must be bit-identical");
            }
        }

        // Verify page tables and hot slabs are bit-identical after final pack!
        std::vector<int32_t> g2c_r, c2g_r, g2c_d, c2g_d;
        ref_pool.read_page_tables(0, g2c_r, c2g_r, st);
        def_pool.read_page_tables(0, g2c_d, c2g_d, st);
        expect_true(g2c_r == g2c_d && c2g_r == c2g_d, "w1 defer_hot_rebuild final page tables must be bit-identical");
        verify_page_table_invariants(def_pool, 0, "w1_defer_final");

        // Subsequent decode tokens must also stay bit-identical.
        for (int32_t t = 0; t < total_decode; ++t) {
            const int32_t pos = total_prefill + t;
            ref_pool.append_decode_token_f32(0, d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride, pos, st);
            def_pool.append_decode_token_f32(0, d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride, pos, st);
        }
        ref_pool.materialize_range_f16(0, 0, total_n, dk_ref, dv_ref, st);
        def_pool.materialize_range_f16(0, 0, total_n, dk_def, dv_def, st);
        std::vector<uint16_t> kr(size_t(total_n) * kv_stride), vr(size_t(total_n) * kv_stride);
        std::vector<uint16_t> kd(size_t(total_n) * kv_stride), vd(size_t(total_n) * kv_stride);
        check_gpu(gpu::memcpy_async(kr.data(), dk_ref, kr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 dkr");
        check_gpu(gpu::memcpy_async(vr.data(), dv_ref, vr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 dvr");
        check_gpu(gpu::memcpy_async(kd.data(), dk_def, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 dkd");
        check_gpu(gpu::memcpy_async(vd.data(), dv_def, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 dvd");
        check_gpu(gpu::stream_synchronize(st), "w1 decode mat sync");
        expect_true(kr == kd && vr == vd, "w1 post-defer decode materialize_range_f16 must be bit-identical");

        // Also check unaligned pack size (e.g. 125 tokens) across resident boundary!
        ref_pool.reset_all(st);
        def_pool.reset_all(st);
        const int32_t upack = 125;
        for (int32_t start = 0; start < 2400; start += upack) {
            const int32_t take = std::min(upack, 2400 - start);
            const bool more = (start + take < 2400);
            ref_pool.append_prefill_chunk_f32(0, d_k + size_t(start) * kv_stride, d_v + size_t(start) * kv_stride,
                                              start, take, st, false);
            def_pool.append_prefill_chunk_f32(0, d_k + size_t(start) * kv_stride, d_v + size_t(start) * kv_stride,
                                              start, take, st, more);
        }
        ref_pool.materialize_range_f16(0, 0, 2400, dk_ref, dv_ref, st);
        def_pool.materialize_range_f16(0, 0, 2400, dk_def, dv_def, st);
        kr.resize(size_t(2400) * kv_stride); vr.resize(size_t(2400) * kv_stride);
        kd.resize(size_t(2400) * kv_stride); vd.resize(size_t(2400) * kv_stride);
        check_gpu(gpu::memcpy_async(kr.data(), dk_ref, kr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 ukr");
        check_gpu(gpu::memcpy_async(vr.data(), dv_ref, vr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 uvr");
        check_gpu(gpu::memcpy_async(kd.data(), dk_def, kd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 ukd");
        check_gpu(gpu::memcpy_async(vd.data(), dv_def, vd.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1 uvd");
        check_gpu(gpu::stream_synchronize(st), "w1 unaligned sync");
        expect_true(kr == kd && vr == vd, "w1 unaligned defer_hot_rebuild must be bit-identical");

        gpu::free_device(d_k);
        gpu::free_device(d_v);
        gpu::free_device(dk_ref);
        gpu::free_device(dv_ref);
        gpu::free_device(dk_def);
        gpu::free_device(dv_def);
    }

    // 2) Long-context truncate_layer Fast Path B (new_full_blks == old_full_blks && new_open == 0):
    //    reject speculative tokens back to exact block boundary (288 > W*B=256), then decode across
    //    the next block boundary (288..310) and verify bit-identical KV, hot slab, and page tables!
    {
        BasinKvConfig cfg;
        cfg.n_layers = 1;
        cfg.n_head_q = H_q;
        cfg.n_head_kv = H_kv;
        cfg.head_dim = D;
        cfg.block_size = B;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 5;
        cfg.max_seq_len = 512;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = hq;
        cfg.hot_quant = hotq;
        // W = 2 + 8 + 5 + 1 = 16 -> W * B = 256

        const int32_t base_n = 288;  // 18 * 16, exact block boundary > 256
        const int32_t dec_n = 22;    // 288..309 (crosses 304)
        const int32_t total_n = base_n + dec_n;

        std::mt19937 rng(0x54524E30u + static_cast<uint32_t>(hq) * 11u + static_cast<uint32_t>(hotq));
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
        std::vector<float> h_bad_k(static_cast<size_t>(3) * kv_stride);
        std::vector<float> h_bad_v(static_cast<size_t>(3) * kv_stride);
        for (auto& x : h_k) x = dist(rng);
        for (auto& x : h_v) x = dist(rng);
        for (auto& x : h_bad_k) x = 7.5f + dist(rng);
        for (auto& x : h_bad_v) x = -7.5f + dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_bk = nullptr, *d_bv = nullptr;
        uint16_t *dk_ref = nullptr, *dv_ref = nullptr, *dk_tr = nullptr, *dv_tr = nullptr;
        check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "w1t d_k");
        check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "w1t d_v");
        check_gpu(gpu::malloc_device(&d_bk, h_bad_k.size() * sizeof(float)), "w1t d_bk");
        check_gpu(gpu::malloc_device(&d_bv, h_bad_v.size() * sizeof(float)), "w1t d_bv");
        check_gpu(gpu::memcpy_async(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice, st), "w1t h2d k");
        check_gpu(gpu::memcpy_async(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice, st), "w1t h2d v");
        check_gpu(gpu::memcpy_async(d_bk, h_bad_k.data(), h_bad_k.size() * sizeof(float), gpu::kHostToDevice, st), "w1t h2d bk");
        check_gpu(gpu::memcpy_async(d_bv, h_bad_v.data(), h_bad_v.size() * sizeof(float), gpu::kHostToDevice, st), "w1t h2d bv");
        const size_t mat_bytes = static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t);
        check_gpu(gpu::malloc_device(&dk_ref, mat_bytes), "w1t dkr");
        check_gpu(gpu::malloc_device(&dv_ref, mat_bytes), "w1t dvr");
        check_gpu(gpu::malloc_device(&dk_tr, mat_bytes), "w1t dkt");
        check_gpu(gpu::malloc_device(&dv_tr, mat_bytes), "w1t dvt");

        BasinKvPool ref_pool, tr_pool;
        ref_pool.init(cfg);
        tr_pool.init(cfg);
        ref_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, base_n, st);
        tr_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, base_n, st);

        // Speculate 3 bogus tokens at 288, 289, 290 (crossing boundary 288 -> flushes/rotates blk 17!),
        // then truncate back to exact boundary 288 (Fast Path B new_open == 0)!
        for (int32_t t = 0; t < 3; ++t)
            tr_pool.append_decode_token_f32(0, d_bk + size_t(t) * kv_stride, d_bv + size_t(t) * kv_stride, base_n + t, st);
        tr_pool.truncate_layer(0, base_n, st);
        expect_true(tr_pool.seq_len(0) == base_n, "w1 trunc0 sets seq_len == 288");

        // Now decode true tokens 288..309 on both pools!
        for (int32_t t = 0; t < dec_n; ++t) {
            const int32_t pos = base_n + t;
            ref_pool.append_decode_token_f32(0, d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride, pos, st);
            tr_pool.append_decode_token_f32(0, d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride, pos, st);
        }
        ref_pool.materialize_range_f16(0, 0, total_n, dk_ref, dv_ref, st);
        tr_pool.materialize_range_f16(0, 0, total_n, dk_tr, dv_tr, st);
        std::vector<uint16_t> kr(size_t(total_n) * kv_stride), vr(size_t(total_n) * kv_stride);
        std::vector<uint16_t> kt(size_t(total_n) * kv_stride), vt(size_t(total_n) * kv_stride);
        check_gpu(gpu::memcpy_async(kr.data(), dk_ref, kr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t kr");
        check_gpu(gpu::memcpy_async(vr.data(), dv_ref, vr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t vr");
        check_gpu(gpu::memcpy_async(kt.data(), dk_tr, kt.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t kt");
        check_gpu(gpu::memcpy_async(vt.data(), dv_tr, vt.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t vt");
        check_gpu(gpu::stream_synchronize(st), "w1t mat sync");
        expect_true(kr == kt && vr == vt, "w1 trunc0 post-boundary decode materialize_range_f16 must be bit-identical");

        std::vector<int32_t> g2c_r, c2g_r, g2c_t, c2g_t;
        ref_pool.read_page_tables(0, g2c_r, c2g_r, st);
        tr_pool.read_page_tables(0, g2c_t, c2g_t, st);
        expect_true(g2c_r == g2c_t && c2g_r == c2g_t, "w1 trunc0 post-boundary page tables must be bit-identical");
        verify_page_table_invariants(tr_pool, 0, "w1_trunc0_post_decode");

        // Also check prepare_for_graph() + append_decode_token_graph_f32 right after trunc0!
        tr_pool.reset_all(st);
        tr_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, base_n, st);
        for (int32_t t = 0; t < 2; ++t)
            tr_pool.append_decode_token_f32(0, d_bk + size_t(t) * kv_stride, d_bv + size_t(t) * kv_stride, base_n + t, st);
        tr_pool.truncate_layer(0, base_n, st);
        tr_pool.prepare_for_graph(st);
        for (int32_t t = 0; t < dec_n; ++t) {
            const int32_t pos = base_n + t;
            tr_pool.append_decode_token_graph_f32(0, d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride,
                                                  nullptr, st);
        }
        tr_pool.sync_host_state(st);
        tr_pool.materialize_range_f16(0, 0, total_n, dk_tr, dv_tr, st);
        check_gpu(gpu::memcpy_async(kt.data(), dk_tr, kt.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t gkt");
        check_gpu(gpu::memcpy_async(vt.data(), dv_tr, vt.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w1t gvt");
        check_gpu(gpu::stream_synchronize(st), "w1t gmat sync");
        expect_true(kr == kt && vr == vt, "w1 trunc0 + prepare_for_graph decode must be bit-identical");

        gpu::free_device(d_k);
        gpu::free_device(d_v);
        gpu::free_device(d_bk);
        gpu::free_device(d_bv);
        gpu::free_device(dk_ref);
        gpu::free_device(dv_ref);
        gpu::free_device(dk_tr);
        gpu::free_device(dv_tr);
    }

    gpu::stream_destroy(st);
}

void test_wave2_materialize_blocks_f16(BasinHostQuant hq, bool paged, bool disable_uva) {
    std::printf("[test] wave2 materialize_blocks_f16 (hq=%s paged=%d non_uva=%d)\n",
                basinkv_host_quant_name(hq), int(paged), int(disable_uva));
    BasinKvConfig cfg;
    cfg.n_layers = 1;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 512;
    cfg.host_quant = hq;
    cfg.hot_quant = BasinHotQuant::kQ8_0;
    cfg.disable_uva = disable_uva;

    gpu::Stream st = nullptr;
    check_gpu(gpu::stream_create(&st), "w2mb stream");

    const int32_t B = cfg.block_size;
    const int32_t total_n = 22 * B + 5;  // 357 tokens: 22 flushed blocks + 5 open-tail rows
    const size_t kv_stride = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim;
    std::mt19937 rng(20261215u + static_cast<uint32_t>(hq) * 17u + (paged ? 3u : 0u));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    for (auto& x : h_k) x = dist(rng);
    for (auto& x : h_v) x = dist(rng);

    float *d_k = nullptr, *d_v = nullptr;
    check_gpu(gpu::malloc_device(&d_k, h_k.size() * sizeof(float)), "w2mb d_k");
    check_gpu(gpu::malloc_device(&d_v, h_v.size() * sizeof(float)), "w2mb d_v");
    check_gpu(gpu::memcpy_async(d_k, h_k.data(), h_k.size() * sizeof(float), gpu::kHostToDevice, st), "w2mb h2d k");
    check_gpu(gpu::memcpy_async(d_v, h_v.data(), h_v.size() * sizeof(float), gpu::kHostToDevice, st), "w2mb h2d v");

    std::shared_ptr<BasinKvBlockStore> store;
    BasinKvPool pool;
    if (paged) {
        store = BasinKvBlockStore::create(cfg, 1, 0, 64);
        pool.init(cfg, store);
    } else {
        pool.init(cfg);
    }
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, total_n, st);

    // Reference: materialize all 22 flushed blocks via materialize_range_f16
    const int32_t flushed_rows = 22 * B;
    uint16_t *dk_ref = nullptr, *dv_ref = nullptr;
    check_gpu(gpu::malloc_device(&dk_ref, static_cast<size_t>(flushed_rows) * kv_stride * sizeof(uint16_t)), "w2mb dkr");
    check_gpu(gpu::malloc_device(&dv_ref, static_cast<size_t>(flushed_rows) * kv_stride * sizeof(uint16_t)), "w2mb dvr");
    pool.materialize_range_f16(0, 0, flushed_rows, dk_ref, dv_ref, st);

    // Non-contiguous sorted subset of flushed blocks (sink + scattered middle + local)
    const std::vector<int32_t> sel_blks = {0, 1, 3, 7, 10, 14, 15, 19, 21};
    const int32_t n_sel = static_cast<int32_t>(sel_blks.size());
    int32_t* d_sel = nullptr;
    uint16_t *dk_sel = nullptr, *dv_sel = nullptr;
    check_gpu(gpu::malloc_device(&d_sel, sel_blks.size() * sizeof(int32_t)), "w2mb d_sel");
    check_gpu(gpu::memcpy_async(d_sel, sel_blks.data(), sel_blks.size() * sizeof(int32_t), gpu::kHostToDevice, st), "w2mb h2d sel");
    check_gpu(gpu::malloc_device(&dk_sel, static_cast<size_t>(n_sel * B) * kv_stride * sizeof(uint16_t)), "w2mb dks");
    check_gpu(gpu::malloc_device(&dv_sel, static_cast<size_t>(n_sel * B) * kv_stride * sizeof(uint16_t)), "w2mb dvs");
    pool.materialize_blocks_f16(0, d_sel, n_sel, dk_sel, dv_sel, st);

    std::vector<uint16_t> kr(static_cast<size_t>(flushed_rows) * kv_stride);
    std::vector<uint16_t> vr(static_cast<size_t>(flushed_rows) * kv_stride);
    std::vector<uint16_t> ks(static_cast<size_t>(n_sel * B) * kv_stride);
    std::vector<uint16_t> vs(static_cast<size_t>(n_sel * B) * kv_stride);
    check_gpu(gpu::memcpy_async(kr.data(), dk_ref, kr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w2mb kr");
    check_gpu(gpu::memcpy_async(vr.data(), dv_ref, vr.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w2mb vr");
    check_gpu(gpu::memcpy_async(ks.data(), dk_sel, ks.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w2mb ks");
    check_gpu(gpu::memcpy_async(vs.data(), dv_sel, vs.size() * sizeof(uint16_t), gpu::kDeviceToHost, st), "w2mb vs");
    check_gpu(gpu::stream_synchronize(st), "w2mb sync");

    const size_t blk_elems = static_cast<size_t>(B) * kv_stride;
    bool exact = true;
    for (int32_t i = 0; i < n_sel && exact; ++i) {
        const size_t ref_off = static_cast<size_t>(sel_blks[static_cast<size_t>(i)]) * blk_elems;
        const size_t sel_off = static_cast<size_t>(i) * blk_elems;
        if (std::memcmp(kr.data() + ref_off, ks.data() + sel_off, blk_elems * sizeof(uint16_t)) != 0 ||
            std::memcmp(vr.data() + ref_off, vs.data() + sel_off, blk_elems * sizeof(uint16_t)) != 0) {
            exact = false;
        }
    }
    expect_true(exact, "materialize_blocks_f16 must match materialize_range_f16 bit-for-bit");

    gpu::free_device(d_k);
    gpu::free_device(d_v);
    gpu::free_device(dk_ref);
    gpu::free_device(dv_ref);
    gpu::free_device(d_sel);
    gpu::free_device(dk_sel);
    gpu::free_device(dv_sel);
    gpu::stream_destroy(st);
}

}  // namespace

int main() {
    int count = 0;
    if (gpu::device_count(&count) != gpu::kSuccess || count < 1) {
        std::printf("poly_basinkv_parity: no Metal GPU available (skipping)\n");
        return 77;
    }
    gpu::DeviceProp prop{};
    check_gpu(gpu::get_device_properties(&prop, 0), "get_device_properties");
    std::printf("poly_basinkv_parity: running on Metal GPU (%s)\n", prop.name);

    // Enable strict scoped residency to verify every dispatch registers all accessed buffers!
    gpu::metal::set_scoped_residency(true);

    test_config_and_footprint();
    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_long_context_4096(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_4096(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_metal_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_metal_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_metal_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_metal_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_truncate_materialize_export_import();
    test_chunked_attention_ml_out();
    test_cap_override_exceeds_transfer_cap(false);
    test_cap_override_exceeds_transfer_cap(true);
    test_inkling2_basinkv_metal();
    test_qsa_external_scores_and_summary_first_layer();
    test_pad_zeros_and_copy_from();
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kQuestInt8, BasinHostQuant::kWhtInt4, false);
    test_packed_roundtrip_and_zero_drift(BasinIndexMode::kSphereInt4, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_midblock_unaligned_and_rollback(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_cpu_gpu_open_tail_parity();
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_multiseq_isolation_and_errors(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_packed_copy_from_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_packed_copy_from_after_import(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_packed_copy_from_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_packed_copy_from_after_import(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_packed_after_dirty_graph_decode(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_multipool_graph_replay_isolation(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_multipool_graph_replay_isolation(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_scoped_dirty_sync_and_batched_readback();
    test_q8_hot_short_context_parity();
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_q8_hot_long_graph_copy_and_crossload(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_q8_hot_qsa_external_scores(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_q8_hot_qsa_external_scores(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_qsa_reduce_nan_and_empty_tail();
    test_qsa_multilayer_and_per_seq_pools(BasinHotQuant::kF16);
    test_qsa_multilayer_and_per_seq_pools(BasinHotQuant::kQ8_0);
    test_per_seq_isolation_copy_and_gap(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    test_per_seq_isolation_copy_and_gap(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, BasinHotQuant::kF16);
    test_per_seq_isolation_copy_and_gap(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kQ8_0);
    test_per_seq_isolation_copy_and_gap(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, BasinHotQuant::kQ8_0);
    test_summary_skip_copy_and_q8(BasinIndexMode::kQuestInt8, BasinHotQuant::kF16);
    test_summary_skip_copy_and_q8(BasinIndexMode::kSphereInt4, BasinHotQuant::kF16);
    test_summary_skip_copy_and_q8(BasinIndexMode::kQuestInt8, BasinHotQuant::kQ8_0);
    test_summary_skip_copy_and_q8(BasinIndexMode::kSphereInt4, BasinHotQuant::kQ8_0);
    test_wave1_defer_hot_rebuild_and_trunc0(BasinHostQuant::kInt8, BasinHotQuant::kF16);
    test_wave1_defer_hot_rebuild_and_trunc0(BasinHostQuant::kWhtInt4, BasinHotQuant::kF16);
    test_wave1_defer_hot_rebuild_and_trunc0(BasinHostQuant::kInt8, BasinHotQuant::kQ8_0);
    test_wave1_defer_hot_rebuild_and_trunc0(BasinHostQuant::kWhtInt4, BasinHotQuant::kQ8_0);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kInt8, false, false);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kWhtInt4, false, false);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kInt8, true, false);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kWhtInt4, true, false);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kInt8, false, true);
    test_wave2_materialize_blocks_f16(BasinHostQuant::kWhtInt4, false, true);

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_parity: ALL PASSED\n");
    return 0;
}
