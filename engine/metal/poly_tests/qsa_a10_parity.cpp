// metal/poly_tests/qsa_a10_parity.cpp - Unit parity, policy/zero-VRAM checks,
// and Metal ICB Graph capture/replay for Apple10 QSA Attend (qsa_a10.*) and
// shared-prefix QSA scoring (STRATA_METAL_QSA_DECODE_SHARED_PFX).
//
// Runs live GPU parity of all SIMT kernels on BOTH Apple9 (M4) and Apple10 via
// metal_detail raw launchers while keeping QsaMppStore at 0 bytes when disabled.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/launch.hpp"
#include "../src/poly/qsa_a10.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"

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
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace strata::poly::metal_detail {
size_t q4_qsa_mpp_store_bytes() noexcept;
}

namespace {

constexpr int kDim = 256;

constexpr const char* kSimtPipelines[] = {
    "q4_qsa_a10_attend_split_q8_full4",
    "q4_qsa_a10_attend_split_q8_gen",
    "q4_qsa_a10_attend_split_f16_full4",
    "q4_qsa_a10_attend_split_f16_gen",
    "q4_qsa_a10_attend_split_nvfp4_full4",
    "q4_qsa_a10_attend_split_nvfp4_gen",
    "q4_qsa_a10_attend_seqs_split_q8_full4",
    "q4_qsa_a10_attend_seqs_split_q8_gen",
    "q4_qsa_a10_attend_seqs_split_f16_full4",
    "q4_qsa_a10_attend_seqs_split_f16_gen",
    "q4_qsa_a10_merge_f32",
    "q4_qsa_a10_merge_gate_half",
    "q4_qsa_a10_merge_gate_q8",
    "q4_qsa_a10_attend_split_q8_full4_fexp",
    "q4_qsa_a10_attend_split_nvfp4_full4_fexp",
    "q4_qsa_a10_attend_seqs_split_q8_full4_fexp",
    "q4_qsa_a10_merge_f32_w8",
    "q4_qsa_a10_merge_gate_half_w8",
    "q4_qsa_a10_merge_gate_q8_w8",
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow",
    "q4_qsa_a10_attend_seqs_split_q8_gen_cow",
    "q4_qsa_a10_attend_seqs_split_q8_full4_cow_fexp",
};

inline size_t q8_1_row_bytes(int cols) {
    return size_t(cols >> 5) * 36ULL;
}

inline float sigmoidf_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct HostKvPool {
    int n_cells = 0;
    int n_kv = 0;
    bool is_q8 = true;
    bool is_nvfp4 = false;
    size_t k_cs = 0;
    size_t v_cs = 0;
    size_t nvfp4_rb = 0;
    std::vector<int8_t> k_codes;
    std::vector<uint16_t> k_scales;
    std::vector<int8_t> v_codes;
    std::vector<uint16_t> v_scales;
    std::vector<uint16_t> k_f16;
    std::vector<uint16_t> v_f16;
    std::vector<uint8_t> k_nvfp4;
    std::vector<uint8_t> v_nvfp4;

    double get_k(int row, int kvh, int d) const {
        if (is_nvfp4) {
            const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
            const uint8_t* base = k_nvfp4.data() + size_t(row) * nvfp4_rb + size_t(kvh) * hb;
            const uint8_t byte = base[size_t(d >> 1)];
            const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
            const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
            return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
        }
        if (is_q8) {
            const size_t k_ss = k_cs >> 5;
            const int8_t c = k_codes[size_t(row) * k_cs + size_t(kvh * kDim + d)];
            const float sc = ggml_fp16_to_fp32(k_scales[size_t(row) * k_ss + size_t(kvh * 8 + (d >> 5))]);
            return double(c) * double(sc);
        }
        return double(ggml_fp16_to_fp32(k_f16[(size_t(row) * size_t(n_kv) + size_t(kvh)) * size_t(kDim) + size_t(d)]));
    }

    double get_v(int row, int kvh, int d) const {
        if (is_nvfp4) {
            const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
            const uint8_t* base = v_nvfp4.data() + size_t(row) * nvfp4_rb + size_t(kvh) * hb;
            const uint8_t byte = base[size_t(d >> 1)];
            const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
            const float sf = p::kv_nvfp4_ue4m3_to_f32(base[128u + size_t(d >> 4)]);
            return double(p::kv_nvfp4_e2m1_to_f32(nib)) * double(sf);
        }
        if (is_q8) {
            const size_t v_ss = v_cs >> 5;
            const int8_t c = v_codes[size_t(row) * v_cs + size_t(kvh * kDim + d)];
            const float sc = ggml_fp16_to_fp32(v_scales[size_t(row) * v_ss + size_t(kvh * 8 + (d >> 5))]);
            return double(c) * double(sc);
        }
        return double(ggml_fp16_to_fp32(v_f16[(size_t(row) * size_t(n_kv) + size_t(kvh)) * size_t(kDim) + size_t(d)]));
    }
};

HostKvPool make_nvfp4_pool(int n_cells, int n_kv, std::mt19937& rng, float val_scale = 0.7f) {
    HostKvPool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    kv.is_q8 = false;
    kv.is_nvfp4 = true;
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    kv.nvfp4_rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    kv.k_nvfp4.assign(size_t(n_cells) * kv.nvfp4_rb, uint8_t(0));
    kv.v_nvfp4.assign(size_t(n_cells) * kv.nvfp4_rb, uint8_t(0));
    std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
    std::vector<float> tmp(kDim, 0.0f);
    for (int r = 0; r < n_cells; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.k_nvfp4.data() + size_t(r) * kv.nvfp4_rb + size_t(h) * hb);
            for (int d = 0; d < kDim; ++d) tmp[d] = fdist(rng);
            p::kv_nvfp4_quantize_head_host(
                tmp.data(), kDim, kv.v_nvfp4.data() + size_t(r) * kv.nvfp4_rb + size_t(h) * hb);
        }
    }
    // Inject edge-case UE4M3 scale bytes into cell 0 (zero, min subnormal, max subnormal, min normal, NaN, negative).
    if (n_cells > 0) {
        const uint8_t edge_sc[6] = {0x00u, 0x01u, 0x07u, 0x08u, 0x7Fu, 0x80u};
        for (int h = 0; h < n_kv; ++h) {
            uint8_t* kp = kv.k_nvfp4.data() + size_t(h) * hb;
            uint8_t* vp = kv.v_nvfp4.data() + size_t(h) * hb;
            for (int g = 0; g < 6; ++g) {
                kp[128u + size_t(g)] = edge_sc[g];
                vp[128u + size_t(g)] = edge_sc[5 - g];
            }
        }
    }
    return kv;
}

HostKvPool make_kv_pool(int n_cells, int n_kv, bool is_q8, std::mt19937& rng,
                        size_t extra_k_stride = 0, size_t extra_v_stride = 0, float val_scale = 0.7f) {
    HostKvPool kv;
    kv.n_cells = n_cells;
    kv.n_kv = n_kv;
    kv.is_q8 = is_q8;
    if (is_q8) {
        kv.k_cs = size_t(n_kv) * size_t(kDim) + extra_k_stride;
        kv.v_cs = size_t(n_kv) * size_t(kDim) + extra_v_stride;
        const size_t k_ss = kv.k_cs >> 5;
        const size_t v_ss = kv.v_cs >> 5;
        kv.k_codes.assign(size_t(n_cells) * kv.k_cs, int8_t(0));
        kv.k_scales.assign(size_t(n_cells) * k_ss, uint16_t(0));
        kv.v_codes.assign(size_t(n_cells) * kv.v_cs, int8_t(0));
        kv.v_scales.assign(size_t(n_cells) * v_ss, uint16_t(0));
        std::uniform_int_distribution<int> cdist(-127, 127);
        std::uniform_real_distribution<float> sdist(0.002f * val_scale, 0.015f * val_scale);
        for (int r = 0; r < n_cells; ++r) {
            for (int h = 0; h < n_kv; ++h) {
                for (int sb = 0; sb < 8; ++sb) {
                    kv.k_scales[size_t(r) * k_ss + size_t(h * 8 + sb)] = ggml_fp32_to_fp16(sdist(rng));
                    kv.v_scales[size_t(r) * v_ss + size_t(h * 8 + sb)] = ggml_fp32_to_fp16(sdist(rng));
                }
                for (int d = 0; d < kDim; ++d) {
                    kv.k_codes[size_t(r) * kv.k_cs + size_t(h * kDim + d)] = int8_t(cdist(rng));
                    kv.v_codes[size_t(r) * kv.v_cs + size_t(h * kDim + d)] = int8_t(cdist(rng));
                }
            }
        }
    } else {
        kv.k_f16.resize(size_t(n_cells) * size_t(n_kv) * size_t(kDim));
        kv.v_f16.resize(size_t(n_cells) * size_t(n_kv) * size_t(kDim));
        std::uniform_real_distribution<float> fdist(-val_scale, val_scale);
        for (size_t i = 0; i < kv.k_f16.size(); ++i) {
            kv.k_f16[i] = ggml_fp32_to_fp16(fdist(rng));
            kv.v_f16[i] = ggml_fp32_to_fp16(fdist(rng));
        }
    }
    return kv;
}

struct DevKvPool {
    bool is_q8 = true;
    size_t k_cs = 0;
    size_t v_cs = 0;
    Buffer k_buf;
    Buffer k_sc;
    Buffer v_buf;
    Buffer v_sc;

    explicit DevKvPool(const HostKvPool& h)
        : is_q8(h.is_q8),
          k_cs(h.k_cs),
          v_cs(h.v_cs),
          k_buf(std::max<size_t>(64, h.is_q8 ? h.k_codes.size() : h.k_f16.size() * 2u)),
          k_sc(std::max<size_t>(64, h.is_q8 ? h.k_scales.size() * 2u : 64u)),
          v_buf(std::max<size_t>(64, h.is_q8 ? h.v_codes.size() : h.v_f16.size() * 2u)),
          v_sc(std::max<size_t>(64, h.is_q8 ? h.v_scales.size() * 2u : 64u)) {
        if (h.is_q8) {
            k_buf.put(h.k_codes.data(), h.k_codes.size());
            k_sc.put(h.k_scales.data(), h.k_scales.size() * 2u);
            v_buf.put(h.v_codes.data(), h.v_codes.size());
            v_sc.put(h.v_scales.data(), h.v_scales.size() * 2u);
        } else {
            k_buf.put(h.k_f16.data(), h.k_f16.size() * 2u);
            v_buf.put(h.v_f16.data(), h.v_f16.size() * 2u);
        }
    }

    const uint16_t* keys_f16() const { return is_q8 ? nullptr : k_buf.as<uint16_t>(); }
    const uint16_t* vals_f16() const { return is_q8 ? nullptr : v_buf.as<uint16_t>(); }
    p::Kvq8 kq8() const {
        if (!is_q8) return {};
        return {k_buf.as<int8_t>(), k_sc.as<uint16_t>(), k_cs};
    }
    p::Kvq8 vq8() const {
        if (!is_q8) return {};
        return {v_buf.as<int8_t>(), v_sc.as<uint16_t>(), v_cs};
    }
};

std::vector<float> cpu_ref_attend(const std::vector<float>& q, const HostKvPool& kv,
                                  const std::vector<int32_t>& sel_ids, int sel_cap,
                                  const std::vector<int32_t>& sel_count,
                                  int n_head, int n_kv, int rows, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(kDim), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int cnt = sel_count[r];
        if (cnt <= 0) continue;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = q.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            std::vector<double> scores(static_cast<size_t>(cnt), 0.0);
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < cnt; ++j) {
                int cell = sel_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv.get_k(cell, kvh, d);
                scores[j] = dot * double(scale);
                mx = std::max(mx, scores[j]);
            }
            if (!std::isfinite(mx)) continue;
            double denom = 0.0;
            std::vector<double> acc(kDim, 0.0);
            for (int j = 0; j < cnt; ++j) {
                int cell = sel_ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                const double w = std::exp(scores[j] - mx);
                denom += w;
                for (int d = 0; d < kDim; ++d) acc[d] += w * kv.get_v(cell, kvh, d);
            }
            const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
            float* op = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            for (int d = 0; d < kDim; ++d) op[d] = float(acc[d] * inv);
        }
    }
    return out;
}

std::vector<float> cpu_ref_attend_cow_row(const float* q_row, const HostKvPool* pfx, const HostKvPool& sfx,
                                          int pfx_len, const int32_t* sel_ids, int cnt,
                                          int n_head, int n_kv, float scale) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(n_head) * size_t(kDim), 0.0f);
    if (cnt <= 0) return out;
    for (int h = 0; h < n_head; ++h) {
        const int kvh = h / G;
        const float* qp = q_row + size_t(h) * size_t(kDim);
        std::vector<double> scores(static_cast<size_t>(cnt), -std::numeric_limits<double>::infinity());
        double mx = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostKvPool& kv = in_pfx ? *pfx : sfx;
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) dot += double(qp[d]) * kv.get_k(row, kvh, d);
            scores[j] = dot * double(scale);
            mx = std::max(mx, scores[j]);
        }
        if (!std::isfinite(mx)) continue;
        double denom = 0.0;
        std::vector<double> acc(kDim, 0.0);
        for (int j = 0; j < cnt; ++j) {
            const int cell = sel_ids[j];
            if (cell < 0) continue;
            const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
            const int row = in_pfx ? cell : (cell - pfx_len);
            const HostKvPool& kv = in_pfx ? *pfx : sfx;
            const double w = std::exp(scores[j] - mx);
            denom += w;
            for (int d = 0; d < kDim; ++d) acc[d] += w * kv.get_v(row, kvh, d);
        }
        const double inv = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* op = out.data() + size_t(h) * size_t(kDim);
        for (int d = 0; d < kDim; ++d) op[d] = float(acc[d] * inv);
    }
    return out;
}

std::vector<float> decode_q8_1_rows(const std::vector<uint8_t>& raw, int rows, int d_inner) {
    const int nblk = d_inner >> 5;
    std::vector<float> out(size_t(rows) * size_t(d_inner), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = raw.data() + size_t(r) * size_t(nblk) * 36u;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t* bp = rp + size_t(b) * 36u;
            uint16_t dh = 0;
            std::memcpy(&dh, bp, 2u);
            const float d = ggml_fp16_to_fp32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 4u);
            for (int i = 0; i < 32; ++i) {
                out[size_t(r) * size_t(d_inner) + size_t(b * 32 + i)] = float(qs[i]) * d;
            }
        }
    }
    return out;
}

std::vector<float> apply_gate_ref(const std::vector<float>& att, const std::vector<float>& qg,
                                  int rows, int n_head) {
    const int d_inner = n_head * kDim;
    std::vector<float> out(size_t(rows) * size_t(d_inner));
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const size_t base = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(kDim);
            const size_t gbase = (size_t(r) * size_t(n_head) + size_t(h)) * size_t(2 * kDim) + size_t(kDim);
            for (int d = 0; d < kDim; ++d) {
                out[base + d] = att[base + d] * sigmoidf_ref(qg[gbase + d]);
            }
        }
    }
    return out;
}

int check_rel(const std::vector<float>& got, const std::vector<float>& ref,
              float tol, const char* label) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) ++nonfin;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const float rel = max_abs / (1e-5f + max_ref);
    if (nonfin > 0 || rel > tol) {
        std::printf("FAIL %s: nonfin=%d max_abs=%g rel=%g (tol=%g)\n", label, nonfin, max_abs, rel, tol);
        return 1;
    }
    return 0;
}

int test_policy_and_guards(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };

    // Default-OFF check (with overrides cleared to -1)
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_seqs_split_boost_set_override(-1);
    p::metal_qsa_decode_shared_pfx_set_override(-1);

    if (!std::getenv("STRATA_METAL_QSA_A10_FAST")) {
        expect(!p::metal_qsa_a10_fast_enabled(), "QSA_A10_FAST must default OFF");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_FEXP")) {
        expect(!p::metal_qsa_a10_fexp_enabled(), "QSA_A10_FEXP must default OFF");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_MERGE_V2")) {
        expect(!p::metal_qsa_a10_merge_v2_enabled(), "QSA_A10_MERGE_V2 must default OFF");
    }
    if (!std::getenv("STRATA_METAL_QSA_A10_COW")) {
        expect(!p::metal_qsa_a10_cow_enabled(), "QSA_A10_COW must default OFF");
    }
    if (!std::getenv("STRATA_METAL_QSA_SEQS_SPLIT_BOOST")) {
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "QSA_SEQS_SPLIT_BOOST must default OFF");
        expect(p::metal_qsa_seqs_split_boost() == 0, "seqs_split_boost must default 0");
    }
    if (!std::getenv("STRATA_METAL_QSA_DECODE_SHARED_PFX")) {
        expect(!p::metal_qsa_decode_shared_pfx_enabled(), "QSA_DECODE_SHARED_PFX must default OFF");
    }

    // parse_qsa_seqs_split_boost_env checks
    expect(md::parse_qsa_seqs_split_boost_env(nullptr) == 0, "boost null -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("") == 0, "boost empty -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("0") == 0, "boost 0 -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("off") == 0, "boost off -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("1") == 1, "boost 1 -> 1");
    expect(md::parse_qsa_seqs_split_boost_env("true") == 1, "boost true -> 1");
    expect(md::parse_qsa_seqs_split_boost_env("16") == 16, "boost 16 -> 16");
    expect(md::parse_qsa_seqs_split_boost_env("64") == 64, "boost 64 -> 64");
    expect(md::parse_qsa_seqs_split_boost_env("65") == 0, "boost 65 out-of-range -> 0");
    expect(md::parse_qsa_seqs_split_boost_env("bogus") == 0, "boost bogus -> 0");

    // Adaptive split policy checks
    expect(p::qsa_a10_pick_splits(1, 16, 2, 256, 2048, size_t(16) << 20, 40) >= 8, "pick_splits M=1 >= 8");
    expect(p::qsa_a10_pick_splits(8, 16, 2, 256, 2048, size_t(16) << 20, 40) >= 1, "pick_splits M=8 >= 1");
    expect(p::qsa_a10_pick_splits(1, 16, 4, 256, 2048, size_t(16) << 20, 40) >= 1, "pick_splits G=4 supported via _gen");
    expect(p::qsa_a10_pick_splits(0, 16, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits rows=0 -> 0");
    expect(p::qsa_a10_pick_splits(1, 16, 2, 128, 2048, size_t(16) << 20, 40) == 0, "pick_splits dim=128 -> 0");
    expect(p::qsa_a10_pick_splits(1, 34, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits G=17 -> 0");
    expect(p::qsa_a10_pick_splits(1, 15, 2, 256, 2048, size_t(16) << 20, 40) == 0, "pick_splits n_head%n_kv!=0 -> 0");
    expect(p::qsa_a10_pick_splits(1, 16, 2, 256, 2048, 100, 40) == 0, "pick_splits tiny part_buf -> 0");
    expect(p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, true, 1) >= 16,
           "pick_splits_seqs boost=1 >= 16");
    expect(p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, false, 32) ==
               p::qsa_a10_pick_splits_seqs(8, 16, 2, 256, 2048, size_t(16) << 20, 40, false, 0),
           "pick_splits_seqs merge_v2=false ignores boost");

    if (!is_a10) {
        p::metal_qsa_a10_fast_set_override(1);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_seqs_split_boost_set_override(16);
        p::metal_qsa_decode_shared_pfx_set_override(1);
        expect(!p::metal_qsa_a10_fast_enabled(), "non-Apple10: fast must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_fexp_enabled(), "non-Apple10: fexp must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_merge_v2_enabled(), "non-Apple10: merge_v2 must stay OFF even with override=1");
        expect(!p::metal_qsa_a10_cow_enabled(), "non-Apple10: cow must stay OFF even with override=1");
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "non-Apple10: boost must stay OFF even with override=1");
        expect(!p::metal_qsa_decode_shared_pfx_enabled(), "non-Apple10: shared_pfx must stay OFF even with override=1");
        expect(md::q4_qsa_mpp_store_bytes() == 0, "non-Apple10: QsaMppStore must remain 0 bytes");
    } else {
        p::metal_qsa_a10_fast_set_override(0);
        p::metal_qsa_a10_fexp_set_override(1);
        p::metal_qsa_a10_merge_v2_set_override(1);
        p::metal_qsa_a10_cow_set_override(1);
        p::metal_qsa_seqs_split_boost_set_override(16);
        expect(!p::metal_qsa_a10_fast_enabled(), "Apple10: fast=0 disables fast");
        expect(!p::metal_qsa_a10_fexp_enabled(), "Apple10: fast=0 disables fexp");
        expect(!p::metal_qsa_a10_merge_v2_enabled(), "Apple10: fast=0 disables merge_v2");
        expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: fast=0 disables cow");
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "Apple10: fast=0 disables seqs_split_boost");

        p::metal_qsa_a10_fast_set_override(1);
        expect(p::metal_qsa_a10_fast_enabled(), "Apple10: fast=1 enables fast");
        expect(p::metal_qsa_a10_fexp_enabled(), "Apple10: fast=1+fexp=1 enables fexp");
        expect(p::metal_qsa_a10_merge_v2_enabled(), "Apple10: fast=1+merge_v2=1 enables merge_v2");
        expect(p::metal_qsa_a10_cow_enabled(), "Apple10: fast=1+cow=1 enables cow");
        expect(p::metal_qsa_seqs_split_boost_enabled(), "Apple10: fast=1+merge_v2=1+boost=16 enables boost");
        expect(p::metal_qsa_seqs_split_boost() == 16, "Apple10: boost value == 16");

        p::metal_qsa_a10_cow_set_override(0);
        expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: cow=0 disables cow");

        p::metal_qsa_a10_merge_v2_set_override(0);
        expect(!p::metal_qsa_seqs_split_boost_enabled(), "Apple10: merge_v2=0 disables seqs_split_boost");
    }

    // Reset overrides cleanly
    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_cow_set_override(-1);
    p::metal_qsa_seqs_split_boost_set_override(-1);
    p::metal_qsa_decode_shared_pfx_set_override(-1);

    // Negative guards on raw launchers
    expect(!md::qsa_a10_attend_raw(nullptr, nullptr, nullptr, {}, {}, nullptr, 64, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                   256, 16, 2, 1, 1.0f, 0, s),
           "attend_raw null pointers must return false");
    expect(!md::qsa_a10_attend_nvfp4_raw(nullptr, nullptr, nullptr, nullptr, 64, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                         256, 16, 2, 1, 1.0f, 0, s),
           "attend_nvfp4_raw null pointers must return false");
    p::Q4MetalKvSeqs empty_seqs{};
    expect(!md::qsa_a10_attend_seqs_raw(nullptr, empty_seqs, nullptr, 64, nullptr,
                                        nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                        256, 16, 2, 1.0f, s),
           "attend_seqs_raw empty seqs must return false");

    std::printf("policy_and_guards: %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_pipeline_compile() {
    int bad = 0;
    const auto& src = md::qsa_a10_source();
    for (const char* name : kSimtPipelines) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_qsa_a10", src.c_str(), name, err);
        if (!pipe) {
            std::printf("FAIL compile %s: %s\n", name, err.c_str());
            ++bad;
        }
    }
    if (!md::qsa_a10_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_fexp_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_nvfp4_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_nvfp4_fexp_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_merge_v2_ready()) {
        std::printf("FAIL compile: qsa_a10_merge_v2_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_cow_ready()) {
        std::printf("FAIL compile: qsa_a10_cow_ready() returned false\n");
        ++bad;
    }
    if (!md::qsa_a10_cow_fexp_ready()) {
        std::printf("FAIL compile: qsa_a10_cow_fexp_ready() returned false\n");
        ++bad;
    }
    std::printf("pipeline_compile (%zu SIMT kernels): %s\n",
                sizeof(kSimtPipelines) / sizeof(kSimtPipelines[0]), bad ? "FAIL" : "OK");
    return bad;
}

int test_single_seq_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 2200;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    const int row_cases[] = {1, 4, 8, 12, 16};
    const int ring_cases[] = {0, 1024};

    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool is_q8 = (kv_mode == 0);
        const size_t pad = is_q8 ? 64u : 0u;
        HostKvPool hkv = make_kv_pool(n_cells, n_kv, is_q8, rng, pad, pad);
        DevKvPool dkv(hkv);

        for (int ring : ring_cases) {
            for (int rows : row_cases) {
                std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
                const int edge_cnts[] = {0, 1, 7, 64, 2052, 513, 128, 255};
                const int max_id = (ring > 0) ? (ring * 2 - 1) : (n_cells - 1);
                std::uniform_int_distribution<int> id_dist(0, max_id);
                for (int r = 0; r < rows; ++r) {
                    h_cnt[r] = edge_cnts[(r + rows) % 8];
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                    }
                }

                Buffer d_q(h_q);
                Buffer d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

                const std::vector<float> ref_f32 =
                    cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, ring);
                const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                // Poison buffers with 0xFF before launch
                const size_t out_n = size_t(rows) * size_t(d_inner);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                Buffer d_out_f32(out_n * sizeof(float));
                Buffer d_out_xh(out_n * sizeof(uint16_t));
                Buffer d_out_q8(q8_b);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));

                // 1) out_f32 only
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), nullptr, nullptr, d_out_f32.as<float>(),
                                            nullptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq f32 launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                // 2) out_xh + qg
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), d_qg.as<float>(), d_out_xh.ptr,
                                            nullptr, nullptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq xh launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                // 3) q8_out + qg
                if (!md::qsa_a10_attend_raw(d_q.as<float>(), dkv.keys_f16(), dkv.vals_f16(),
                                            dkv.kq8(), dkv.vq8(), d_ids.as<int32_t>(), sel_cap,
                                            d_cnt.as<int32_t>(), d_qg.as<float>(), nullptr,
                                            nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                                            kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL single_seq q8_out launch (q8=%d ring=%d rows=%d)\n", is_q8, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_f32 = d_out_f32.read<float>(out_n);
                auto got_xh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> got_xh(out_n);
                for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                auto got_q8_raw = d_out_q8.read<uint8_t>(q8_b);
                auto got_q8 = decode_q8_1_rows(got_q8_raw, rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "single_f32(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "single_xh(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_xh, ref_gated, 2e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "single_q8(q8=%d,ring=%d,M=%d)", is_q8, ring, rows);
                bad += check_rel(got_q8, ref_gated, 2.5e-2f, lbl);

                // 4) QSA_A10_FEXP + QSA_A10_MERGE_V2 (_w8) with high splits (32 / 64) on Q8_0
                if (is_q8 && ring == 0 && (rows == 1 || rows == 8)) {
                    const int split_cases[] = {16, 32, 64};
                    for (int ns : split_cases) {
                        if (size_t(rows) * size_t(n_head) * size_t(ns) * size_t(kDim + 2) > part_floats) continue;
                        ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                        ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                        ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                        bool ok1 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), nullptr,
                            nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        bool ok2 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_qg.as<float>(),
                            d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        bool ok3 = md::qsa_a10_attend_splits_for_test(
                            d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
                            d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_qg.as<float>(),
                            nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                            kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, ns, /*merge_v2=*/true);
                        if (!ok1 || !ok2 || !ok3) {
                            std::printf("FAIL fexp+merge_v2 launch (M=%d ns=%d)\n", rows, ns);
                            ++bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        auto gf = d_out_f32.read<float>(out_n);
                        auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                        std::vector<float> gxh(out_n);
                        for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                        auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_f32(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gf, ref_f32, 1.5e-3f, lbl);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_xh(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
                        std::snprintf(lbl, sizeof lbl, "fexp_w8_q8(M=%d,ns=%d)", rows, ns);
                        bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
                    }
                }
            }
        }
    }
    std::printf("single_seq_parity (+fexp +merge_v2): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_parity_and_guards(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 320;
    const size_t part_floats = size_t(16) * 16u * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    // Negative guards: misaligned k_nvfp4 / v_nvfp4 (2B offset) and part_floats too small.
    {
        const int n_head = 16, n_kv = 2, rows = 1;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
        Buffer d_k(rb * 8u + 16u), d_v(rb * 8u + 16u);
        Buffer d_q(size_t(n_head) * size_t(kDim) * sizeof(float));
        Buffer d_out(size_t(n_head) * size_t(kDim) * sizeof(float));
        Buffer d_ids(size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(sizeof(int32_t));
        const size_t per_split = size_t(rows) * size_t(n_head) * size_t(kDim + 2);
        auto* k_mis = d_k.as<uint8_t>() + 2;
        auto* v_mis = d_v.as<uint8_t>() + 2;
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), k_mis, d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: 2B-misaligned k_nvfp4 must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), v_mis,
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), part_floats,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: 2B-misaligned v_nvfp4 must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), per_split - 1u,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: part_floats < per_split must return false\n");
            ++bad;
        }
        if (md::qsa_a10_attend_nvfp4_raw(d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                         d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                         nullptr, nullptr, d_out.as<float>(), nullptr,
                                         d_part.as<float>(), 0u,
                                         kDim, n_head, n_kv, rows, scale, 0, s)) {
            std::printf("FAIL nvfp4 guard: part_floats == 0 must return false\n");
            ++bad;
        }
    }

    struct GeomCase {
        int n_head;
        int n_kv;
        bool full_rows;
    };
    const GeomCase geoms[] = {
        {16, 2, true},   // G=8 (Qwen4, full4)
        {8, 2, false},   // G=4 (full4)
        {12, 2, false},  // G=6 (gen)
        {2, 2, false},   // G=1 (gen)
    };
    const int ring_cases[] = {0, 200};
    const int q4_rows[] = {1, 2, 4, 8, 16};
    const int gen_rows[] = {1, 4};

    for (const GeomCase& gc : geoms) {
        const int n_head = gc.n_head;
        const int n_kv = gc.n_kv;
        const int G = n_head / n_kv;
        const int d_inner = n_head * kDim;
        HostKvPool hkv = make_nvfp4_pool(n_cells, n_kv, rng);
        Buffer d_k(hkv.k_nvfp4.size());
        d_k.put(hkv.k_nvfp4.data(), hkv.k_nvfp4.size());
        Buffer d_v(hkv.v_nvfp4.size());
        d_v.put(hkv.v_nvfp4.data(), hkv.v_nvfp4.size());

        const int* row_ptr = gc.full_rows ? q4_rows : gen_rows;
        const int n_row_cases = gc.full_rows ? 5 : 2;

        for (int ring : ring_cases) {
            for (int ri = 0; ri < n_row_cases; ++ri) {
                const int rows = row_ptr[ri];
                std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
                std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
                std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
                std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
                const int edge_cnts[] = {0, 1, 3, 4, 5, 7, 64, 255, 513, 2052};
                const int max_id = (ring > 0) ? (ring * 2 - 1) : (n_cells - 1);
                std::uniform_int_distribution<int> id_dist(0, max_id);

                for (int r = 0; r < rows; ++r) {
                    const int cnt = edge_cnts[(r + rows + ring) % 10];
                    h_cnt[r] = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                    }
                    // Ensure cell 0 (edge-case UE4M3 scales) is exercised.
                    if (cnt >= 1 && r == 0) {
                        h_ids[0] = 0;
                    }
                    // Inject negative sentinels: all-neg block of 4, mixed single neg, and tail neg.
                    if (cnt >= 16) {
                        h_ids[size_t(r) * size_t(sel_cap) + 4u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 5u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 6u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 7u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + 9u] = -1;
                        h_ids[size_t(r) * size_t(sel_cap) + size_t(cnt - 1)] = -1;
                    }
                }
                // Make one row entirely negative sentinels when rows >= 4 (must yield exact zeros).
                if (rows >= 4) {
                    h_cnt[rows - 1] = 11;
                    for (int j = 0; j < 11; ++j) {
                        h_ids[size_t(rows - 1) * size_t(sel_cap) + size_t(j)] = -1;
                    }
                }

                Buffer d_q(h_q);
                Buffer d_qg(h_qg);
                Buffer d_ids(h_ids.size() * sizeof(int32_t));
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

                const std::vector<float> ref_f32 =
                    cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, ring);
                const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

                const size_t out_n = size_t(rows) * size_t(d_inner);
                const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
                Buffer d_out_f32(out_n * sizeof(float));
                Buffer d_out_xh(out_n * sizeof(uint16_t));
                Buffer d_out_q8(q8_b);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));

                bool ok1 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_f32.as<float>(), nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                bool ok2 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                bool ok3 = md::qsa_a10_attend_nvfp4_raw(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr,
                    d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false);
                if (!ok1 || !ok2 || !ok3) {
                    std::printf("FAIL nvfp4 launch (G=%d ring=%d M=%d)\n", G, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));

                auto got_f32 = d_out_f32.read<float>(out_n);
                auto got_xh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> got_xh(out_n);
                for (size_t i = 0; i < out_n; ++i) got_xh[i] = ggml_fp16_to_fp32(got_xh_u16[i]);
                auto got_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "nvfp4_f32(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_xh(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_xh, ref_gated, 2e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_q8(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(got_q8, ref_gated, 2.5e-2f, lbl);

                // Fused gate_q8 + out_f32 path
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                if (!md::qsa_a10_attend_nvfp4_raw(
                        d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                        d_qg.as<float>(), nullptr, d_out_f32.as<float>(), d_out_q8.ptr,
                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, ring, s, /*fexp=*/false)) {
                    std::printf("FAIL nvfp4 fused q8+f32 launch (G=%d ring=%d M=%d)\n", G, ring, rows);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto fused_f32 = d_out_f32.read<float>(out_n);
                auto fused_q8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                std::snprintf(lbl, sizeof lbl, "nvfp4_fused_f32(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(fused_f32, ref_f32, 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "nvfp4_fused_q8(G=%d,ring=%d,M=%d)", G, ring, rows);
                bad += check_rel(fused_q8, ref_gated, 2.5e-2f, lbl);

                // Check exact zeros for all-negative-sentinel row.
                if (rows >= 4) {
                    const size_t r0 = size_t(rows - 1) * size_t(d_inner);
                    for (size_t i = 0; i < size_t(d_inner); ++i) {
                        if (got_f32[r0 + i] != 0.0f || got_xh[r0 + i] != 0.0f || fused_q8[r0 + i] != 0.0f) {
                            std::printf("FAIL nvfp4 all-neg row not zero (G=%d ring=%d M=%d idx=%zu)\n",
                                        G, ring, rows, i);
                            ++bad;
                            break;
                        }
                    }
                }

                // merge_v2 (_w8) + optional fexp with high splits (16 / 32 / 64) on G=8 ring=0.
                if (G == 8 && ring == 0 && (rows == 1 || rows == 4 || rows == 16)) {
                    const int split_cases[] = {16, 32, 64};
                    for (int fexp_i = 0; fexp_i < 2; ++fexp_i) {
                        const bool use_fexp = (fexp_i != 0);
                        for (int ns : split_cases) {
                            if (size_t(rows) * size_t(n_head) * size_t(ns) * size_t(kDim + 2) > part_floats) continue;
                            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                            ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                            ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                            bool m1 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                nullptr, nullptr, d_out_f32.as<float>(), nullptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            bool m2 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), d_out_xh.ptr, d_out_f32.as<float>(), nullptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            bool m3 = md::qsa_a10_attend_nvfp4_splits_for_test(
                                d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                                d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                                d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr,
                                d_part.as<float>(), part_floats, kDim, n_head, n_kv, rows, scale, 0, s,
                                use_fexp, ns, /*merge_v2=*/true);
                            if (!m1 || !m2 || !m3) {
                                std::printf("FAIL nvfp4 w8 launch (fexp=%d M=%d ns=%d)\n", int(use_fexp), rows, ns);
                                ++bad;
                                continue;
                            }
                            ck(g::stream_synchronize(s));
                            auto gf = d_out_f32.read<float>(out_n);
                            auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                            std::vector<float> gxh(out_n);
                            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                            auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);
                            const float ftol = use_fexp ? 1.5e-3f : 3e-4f;
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_f32(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gf, ref_f32, ftol, lbl);
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_xh(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gxh, ref_gated, use_fexp ? 2.5e-3f : 2e-3f, lbl);
                            std::snprintf(lbl, sizeof lbl, "nvfp4_w8_q8(fexp=%d,M=%d,ns=%d)", int(use_fexp), rows, ns);
                            bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
                        }
                    }
                }
            }
        }
    }
    std::printf("nvfp4_parity_and_guards (full4+gen+ring+sentinel+w8+fexp): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_cow_fail_closed(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16, n_kv = 2, d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 256;
    const int pfx_len = 64;
    const int sfx_cells = 64;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    HostKvPool hpfx = make_nvfp4_pool(pfx_len, n_kv, rng, 0.9f);
    HostKvPool hsfx = make_nvfp4_pool(sfx_cells, n_kv, rng, 0.35f);
    Buffer d_k_pfx(hpfx.k_nvfp4.size());
    d_k_pfx.put(hpfx.k_nvfp4.data(), hpfx.k_nvfp4.size());
    Buffer d_v_pfx(hpfx.v_nvfp4.size());
    d_v_pfx.put(hpfx.v_nvfp4.data(), hpfx.v_nvfp4.size());
    Buffer d_k_sfx(hsfx.k_nvfp4.size());
    d_k_sfx.put(hsfx.k_nvfp4.data(), hsfx.k_nvfp4.size());
    Buffer d_v_sfx(hsfx.v_nvfp4.size());
    d_v_sfx.put(hsfx.v_nvfp4.data(), hsfx.v_nvfp4.size());

    p::QsaKv2Seg pfx{};
    pfx.k_nvfp4 = d_k_pfx.as<uint8_t>();
    pfx.v_nvfp4 = d_v_pfx.as<uint8_t>();
    pfx.pfx_len = pfx_len;

    const int row_cases[] = {1, 4};
    for (int rows : row_cases) {
        const size_t out_n = size_t(rows) * size_t(d_inner);
        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        std::vector<float> h_q = rand_vec(out_n, rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 37);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        std::vector<int32_t> h_ids_pfx_only(size_t(rows) * size_t(sel_cap), -1);

        std::uniform_int_distribution<int> id_dist(0, pfx_len + sfx_cells - 1);
        std::uniform_int_distribution<int> pfx_dist(0, pfx_len - 1);
        std::vector<float> ref_f32(out_n, 0.0f);
        std::vector<float> ref_pfx_only(out_n, 0.0f);
        for (int r = 0; r < rows; ++r) {
            int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
            int32_t* row_pfx_ids = h_ids_pfx_only.data() + size_t(r) * size_t(sel_cap);
            for (int j = 0; j < h_cnt[r]; ++j) {
                row_ids[j] = (j % 11 == 5) ? -1 : id_dist(rng);
                row_pfx_ids[j] = (j % 11 == 5) ? -1 : pfx_dist(rng);
            }
            // Pin prefix, exact boundary, and suffix indices.
            row_ids[0] = 0;
            row_ids[1] = pfx_len - 1;
            row_ids[2] = pfx_len;
            row_ids[3] = pfx_len + 1;
            row_ids[4] = pfx_len + sfx_cells - 1;
            row_pfx_ids[0] = 0;
            row_pfx_ids[1] = pfx_len - 1;

            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_len, row_ids, h_cnt[r],
                                             n_head, n_kv, scale);
            std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
            auto r2 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             &hpfx, hsfx, pfx_len, row_pfx_ids, h_cnt[r],
                                             n_head, n_kv, scale);
            std::memcpy(ref_pfx_only.data() + size_t(r) * size_t(d_inner), r2.data(), size_t(d_inner) * sizeof(float));
        }
        const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);
        const std::vector<float> ref_pfx_gated = apply_gate_ref(ref_pfx_only, h_qg, rows, n_head);

        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_ids_pfx(h_ids_pfx_only.size() * sizeof(int32_t));
        d_ids_pfx.put(h_ids_pfx_only.data(), h_ids_pfx_only.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out_base(out_n * sizeof(float)), d_out_fast(out_n * sizeof(float));
        Buffer d_q8_base(q8_b), d_q8_fast(q8_b);

        auto run_case = [&](const char* tag, const uint8_t* k_sfx_ptr, const uint8_t* v_sfx_ptr,
                            const int32_t* ids_ptr, const std::vector<float>& ref_u,
                            const std::vector<float>& ref_g) {
            // 1) q4_qsa_attend_nvfp4(..., &pfx): FAST=0 vs FAST=1 must be bit-exact and match CoW ref.
            ck(g::memset_device(d_out_base.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_fast.ptr, 0xFF, out_n * sizeof(float)));
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_a10_merge_v2_set_override(0);
            p::metal_qsa_a10_fexp_set_override(0);
            p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                                   ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                                   d_out_base.as<float>(), d_part.as<float>(), part_floats,
                                   kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_merge_v2_set_override(1);
            p::metal_qsa_a10_fexp_set_override(1);
            p::q4_qsa_attend_nvfp4(d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                                   ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                                   d_out_fast.as<float>(), d_part.as<float>(), part_floats,
                                   kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            auto got_base = d_out_base.read<float>(out_n);
            auto got_fast = d_out_fast.read<float>(out_n);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "nvfp4_cow_attend_%s(M=%d)", tag, rows);
            bad += check_rel(got_fast, ref_u, 3e-4f, lbl);
            if (std::memcmp(got_base.data(), got_fast.data(), out_n * sizeof(float)) != 0) {
                std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW output\n", lbl);
                ++bad;
            }

            // 2) q4_qsa_attend_nvfp4_gated_try(..., &pfx): FAST=0 vs FAST=1 must be bit-exact and match CoW ref.
            ck(g::memset_device(d_out_base.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_fast.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_q8_base.ptr, 0xFF, q8_b));
            ck(g::memset_device(d_q8_fast.ptr, 0xFF, q8_b));
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_a10_merge_v2_set_override(0);
            p::metal_qsa_a10_fexp_set_override(0);
            const bool ok_base = p::q4_qsa_attend_nvfp4_gated_try(
                d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                d_out_base.as<float>(), d_qg.as<float>(), d_q8_base.ptr,
                d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_merge_v2_set_override(1);
            p::metal_qsa_a10_fexp_set_override(1);
            const bool ok_fast = p::q4_qsa_attend_nvfp4_gated_try(
                d_q.as<float>(), k_sfx_ptr, v_sfx_ptr,
                ids_ptr, sel_cap, d_cnt.as<int32_t>(),
                d_out_fast.as<float>(), d_qg.as<float>(), d_q8_fast.ptr,
                d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, rows, scale, 0, s, &pfx);
            ck(g::stream_synchronize(s));

            if (ok_fast != ok_base) {
                std::printf("FAIL nvfp4_cow_gated_%s(M=%d): FAST=1 return %d != FAST=0 return %d\n",
                            tag, rows, int(ok_fast), int(ok_base));
                ++bad;
            } else if (ok_base) {
                auto g_base = d_out_base.read<float>(out_n);
                auto g_fast = d_out_fast.read<float>(out_n);
                auto q8_base_raw = d_q8_base.read<uint8_t>(q8_b);
                auto q8_fast_raw = d_q8_fast.read<uint8_t>(q8_b);
                std::snprintf(lbl, sizeof lbl, "nvfp4_cow_gated_f32_%s(M=%d)", tag, rows);
                bad += check_rel(g_fast, ref_u, 3e-4f, lbl);
                if (std::memcmp(g_base.data(), g_fast.data(), out_n * sizeof(float)) != 0) {
                    std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW f32\n", lbl);
                    ++bad;
                }
                auto q8_fast = decode_q8_1_rows(q8_fast_raw, rows, d_inner);
                std::snprintf(lbl, sizeof lbl, "nvfp4_cow_gated_q8_%s(M=%d)", tag, rows);
                bad += check_rel(q8_fast, ref_g, 2.5e-2f, lbl);
                if (std::memcmp(q8_base_raw.data(), q8_fast_raw.data(), q8_b) != 0) {
                    std::printf("FAIL %s: FAST=1 diverged from FAST=0 CoW q8\n", lbl);
                    ++bad;
                }
            }
        };

        run_case("2seg", d_k_sfx.as<uint8_t>(), d_v_sfx.as<uint8_t>(),
                 d_ids.as<int32_t>(), ref_f32, ref_gated);
        run_case("pfx_only_null_sfx", nullptr, nullptr,
                 d_ids_pfx.as<int32_t>(), ref_pfx_only, ref_pfx_gated);
    }

    // Also verify multi-seq qsa_a10_attend_seqs_raw rejects is_nvfp4 != 0 (defers to #982 native batch NVFP4).
    {
        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = 2;
        seqs.is_nvfp4 = 1;
        seqs.k_data[0] = d_k_sfx.ptr;
        seqs.v_data[0] = d_v_sfx.ptr;
        seqs.k_data[1] = d_k_sfx.ptr;
        seqs.v_data[1] = d_v_sfx.ptr;
        Buffer d_q(size_t(2) * size_t(d_inner) * sizeof(float));
        Buffer d_ids(size_t(2) * size_t(sel_cap) * sizeof(int32_t));
        Buffer d_cnt(size_t(2) * sizeof(int32_t));
        Buffer d_out(size_t(2) * size_t(d_inner) * sizeof(float));
        if (md::qsa_a10_attend_seqs_raw(d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap,
                                        d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                        d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s)) {
            std::printf("FAIL nvfp4_cow_fail_closed: qsa_a10_attend_seqs_raw must reject is_nvfp4 != 0\n");
            ++bad;
        }
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    std::printf("nvfp4_cow_fail_closed (has_cow + FAST=1 bit-exact): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_nvfp4_micro_bench(g::Stream s, std::mt19937& rng, bool is_a10) {
    if (!is_a10) {
        std::printf("nvfp4_micro_bench: SKIP on non-Apple10\n");
        return 0;
    }
    const int n_head = 16, n_kv = 2, sel_cap = 2051, n_cells = 262144;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, kDim);
    const size_t pool_bytes = size_t(n_cells) * rb;
    const size_t part_floats = size_t(16) * size_t(n_head) * 64u * size_t(kDim + 2);

    // Tile a 1024-row quantized pattern into 262144 rows for realistic 256K DRAM locality with fast setup.
    const int tile_rows = 1024;
    HostKvPool tile = make_nvfp4_pool(tile_rows, n_kv, rng);
    std::vector<uint8_t> h_k(pool_bytes), h_v(pool_bytes);
    const size_t tile_bytes = size_t(tile_rows) * rb;
    for (size_t off = 0; off < pool_bytes; off += tile_bytes) {
        const size_t chunk = std::min(tile_bytes, pool_bytes - off);
        std::memcpy(h_k.data() + off, tile.k_nvfp4.data(), chunk);
        std::memcpy(h_v.data() + off, tile.v_nvfp4.data(), chunk);
    }
    Buffer d_k(pool_bytes);
    d_k.put(h_k.data(), pool_bytes);
    Buffer d_v(pool_bytes);
    d_v.put(h_v.data(), pool_bytes);
    Buffer d_part(part_floats * sizeof(float));

    const int bench_rows[] = {4, 1};
    int bad = 0;
    const int kWarm = 5;
    const int kReps = 30;

    struct Cfg {
        const char* name;
        int fast;
        int mv2;
        int fexp;
    };
    const Cfg cfgs[] = {
        {"base(FAST=0)", 0, 0, 0},
        {"a10(FAST=1,MV2=0)", 1, 0, 0},
        {"a10+mv2(FEXP=0)", 1, 1, 0},
        {"a10+mv2+fexp", 1, 1, 1},
    };

    for (int rows : bench_rows) {
        const double kv_bytes = 2.0 * double(rows) * double(sel_cap) * double(n_kv) * 144.0;
        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(static_cast<size_t>(rows), sel_cap);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        // Bucketed random draws yield strictly ascending unique IDs across [0, n_cells - 1] (matches Top-K output).
        const int bucket = n_cells / sel_cap;
        std::uniform_int_distribution<int> off_dist(0, bucket - 1);
        for (int r = 0; r < rows; ++r) {
            int32_t* row_p = h_ids.data() + size_t(r) * size_t(sel_cap);
            for (int j = 0; j < sel_cap; ++j) row_p[j] = j * bucket + off_dist(rng);
        }

        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        Buffer d_q(h_q), d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_q8(q8_b);

        double base_ms = 0.0;
        std::vector<float> base_q8;
        bool skipped = false;
        for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
            const Cfg& cfg = cfgs[ci];
            p::metal_qsa_a10_fast_set_override(cfg.fast);
            p::metal_qsa_a10_merge_v2_set_override(cfg.mv2);
            p::metal_qsa_a10_fexp_set_override(cfg.fexp);
            ck(g::memset_device(d_q8.ptr, 0xFF, q8_b));

            bool ok = true;
            for (int w = 0; w < kWarm; ++w) {
                ok = ok && p::q4_qsa_attend_nvfp4_gated_try(
                               d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                               d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                               nullptr, d_qg.as<float>(), d_q8.ptr, d_part.as<float>(), part_floats,
                               kDim, n_head, n_kv, rows, scale, 0, s);
            }
            ck(g::stream_synchronize(s));
            if (!ok) {
                if (ci == 0) {
                    std::printf("nvfp4_micro_bench(M=%d): SKIP (gated_try disabled)\n", rows);
                    skipped = true;
                    break;
                }
                std::printf("FAIL nvfp4_micro_bench %s M=%d returned false\n", cfg.name, rows);
                ++bad;
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < kReps; ++rep) {
                (void) p::q4_qsa_attend_nvfp4_gated_try(
                    d_q.as<float>(), d_k.as<uint8_t>(), d_v.as<uint8_t>(),
                    d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, d_qg.as<float>(), d_q8.ptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, rows, scale, 0, s);
            }
            ck(g::stream_synchronize(s));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count() /
                              double(kReps);
            const double gbps = (kv_bytes / (ms * 1e-3)) / 1e9;
            if (ci == 0) {
                base_ms = ms;
                base_q8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                std::printf("nvfp4_micro_bench(M=%d,256K,sel=%d) %-18s: %.4f ms (%.1f GB/s)\n",
                            rows, sel_cap, cfg.name, ms, gbps);
            } else {
                auto cand_q8 = decode_q8_1_rows(d_q8.read<uint8_t>(q8_b), rows, d_inner);
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "nvfp4_bench_vs_base(M=%d,%s)", rows, cfg.name);
                bad += check_rel(cand_q8, base_q8, 2.5e-2f, lbl);
                std::printf("nvfp4_micro_bench(M=%d,256K,sel=%d) %-18s: %.4f ms (%.1f GB/s, %.2fx)\n",
                            rows, sel_cap, cfg.name, ms, gbps, base_ms / ms);
            }
        }
        if (skipped) break;
    }

    p::metal_qsa_a10_fast_set_override(-1);
    p::metal_qsa_a10_merge_v2_set_override(-1);
    p::metal_qsa_a10_fexp_set_override(-1);
    return bad;
}

int test_multi_seq_parity(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16;
    const int n_kv = 2;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 2052;
    const int n_cells = 1024;
    const size_t part_floats = size_t(32) * size_t(n_head) * 32u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    const int row_cases[] = {4, 8, 16, 32};

    for (int kv_mode = 0; kv_mode < 2; ++kv_mode) {
        const bool is_q8 = (kv_mode == 0);
        // 4 distinct pools assigned round-robin across sequences
        std::vector<HostKvPool> hpools;
        std::vector<std::unique_ptr<DevKvPool>> dpools;
        hpools.reserve(4);
        dpools.reserve(4);
        for (int p_idx = 0; p_idx < 4; ++p_idx) {
            hpools.push_back(make_kv_pool(n_cells, n_kv, is_q8, rng));
            dpools.push_back(std::make_unique<DevKvPool>(hpools.back()));
        }

        for (int rows : row_cases) {
            std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
            std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
            std::vector<int32_t> h_cnt(static_cast<size_t>(rows), 0);
            std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
            p::Q4MetalKvSeqs seqs{};
            seqs.n_rows = rows;
            seqs.is_q8 = is_q8 ? 1 : 0;

            const int cnt_pat[] = {0, 1, 7, 64, 513, 1024, 2052, 128};
            std::uniform_int_distribution<int> id_dist(0, n_cells - 1);
            std::vector<float> ref_f32(size_t(rows) * size_t(d_inner), 0.0f);

            for (int r = 0; r < rows; ++r) {
                const int pidx = r % 4;
                if (is_q8) {
                    seqs.k_data[r] = dpools[pidx]->k_buf.ptr;
                    seqs.k_scales[r] = dpools[pidx]->k_sc.ptr;
                    seqs.v_data[r] = dpools[pidx]->v_buf.ptr;
                    seqs.v_scales[r] = dpools[pidx]->v_sc.ptr;
                } else {
                    seqs.k_data[r] = dpools[pidx]->k_buf.ptr;
                    seqs.v_data[r] = dpools[pidx]->v_buf.ptr;
                }
                h_cnt[r] = cnt_pat[r % 8];
                for (int j = 0; j < h_cnt[r]; ++j) {
                    h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
                }
                std::vector<float> q1(h_q.begin() + ptrdiff_t(r * d_inner),
                                      h_q.begin() + ptrdiff_t((r + 1) * d_inner));
                std::vector<int32_t> ids1(h_ids.begin() + ptrdiff_t(size_t(r) * size_t(sel_cap)),
                                          h_ids.begin() + ptrdiff_t(size_t(r + 1) * size_t(sel_cap)));
                std::vector<int32_t> cnt1{h_cnt[r]};
                auto r1 = cpu_ref_attend(q1, hpools[pidx], ids1, sel_cap, cnt1, n_head, n_kv, 1, scale, 0);
                std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
            }
            const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

            Buffer d_q(h_q);
            Buffer d_qg(h_qg);
            Buffer d_ids(h_ids.size() * sizeof(int32_t));
            d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
            Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
            d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

            const size_t out_n = size_t(rows) * size_t(d_inner);
            const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
            Buffer d_out_f32(out_n * sizeof(float));
            Buffer d_out_xh(out_n * sizeof(uint16_t));
            Buffer d_out_q8(q8_b);

            const int boost_cases[] = {0, 1, 16};
            for (int boost : boost_cases) {
                if (boost > 0 && rows > 16) continue;
                const int m_v2 = (boost > 0) ? 1 : 0;
                const bool use_fexp = is_q8 && (boost == 16);
                ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
                ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
                ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
                bool ok1 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                bool ok2 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                bool ok3 = md::qsa_a10_attend_seqs_raw(
                    d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                    d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                    kDim, n_head, n_kv, scale, s, use_fexp, m_v2, boost);
                if (!ok1 || !ok2 || !ok3) {
                    std::printf("FAIL seqs launch (q8=%d B=%d boost=%d)\n", is_q8, rows, boost);
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                auto gf = d_out_f32.read<float>(out_n);
                auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
                std::vector<float> gxh(out_n);
                for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
                auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "seqs_f32(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gf, ref_f32, use_fexp ? 1.5e-3f : 3e-4f, lbl);
                std::snprintf(lbl, sizeof lbl, "seqs_xh(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
                std::snprintf(lbl, sizeof lbl, "seqs_q8(q8=%d,B=%d,boost=%d)", is_q8, rows, boost);
                bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
            }
        }
    }
    std::printf("multi_seq_parity (+split_boost): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_multi_seq_cow_parity(g::Stream s, std::mt19937& rng, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL cow: %s\n", msg);
            ++bad;
        }
    };

    const float scale = 1.0f / std::sqrt(float(kDim));
    const int sel_cap = 1024;
    const int pfx_cells = 256;
    const int sfx_cells = 512;
    const size_t part_floats = size_t(32) * size_t(16) * 32u * size_t(kDim + 2);
    Buffer d_part(part_floats * sizeof(float));

    // 1. Policy/override + hostile/invalid input guards (G=8, rows=4)
    {
        const int n_head = 16, n_kv = 2, rows = 4;
        const int d_inner = n_head * kDim;
        HostKvPool hpfx = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f);
        HostKvPool hsfx = make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.5f);
        HostKvPool hf16 = make_kv_pool(sfx_cells, n_kv, /*is_q8=*/false, rng);
        DevKvPool dpfx(hpfx), dsfx(hsfx), df16(hf16);

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_cnt = {16, 16, 16, 16};
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < 16; ++j) h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = j;
        }
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

        const int pfx_lens[4] = {0, 64, 128, 256};
        p::Q4MetalKvSeqs valid_cow{};
        valid_cow.n_rows = rows;
        valid_cow.is_q8 = 1;
        for (int r = 0; r < rows; ++r) {
            valid_cow.k_data[r] = dsfx.k_buf.ptr;
            valid_cow.k_scales[r] = dsfx.k_sc.ptr;
            valid_cow.v_data[r] = dsfx.v_buf.ptr;
            valid_cow.v_scales[r] = dsfx.v_sc.ptr;
            valid_cow.pfx_len[r] = pfx_lens[r];
            if (pfx_lens[r] > 0) {
                valid_cow.pfx_k_data[r] = dpfx.k_buf.ptr;
                valid_cow.pfx_k_scales[r] = dpfx.k_sc.ptr;
                valid_cow.pfx_v_data[r] = dpfx.v_buf.ptr;
                valid_cow.pfx_v_scales[r] = dpfx.v_sc.ptr;
            }
        }

        // Public gate tests
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_merge_v2_set_override(-1);
        p::metal_qsa_a10_cow_set_override(-1);
        if (!std::getenv("STRATA_METAL_QSA_A10_COW")) {
            expect(!p::metal_qsa_a10_cow_enabled(), "cow default OFF");
        }
        if (!is_a10) {
            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(1);
            expect(!p::metal_qsa_a10_cow_enabled(), "non-Apple10: cow stays OFF");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "non-Apple10: public attend_seqs fails closed for CoW");
        } else {
            p::metal_qsa_a10_fast_set_override(0);
            p::metal_qsa_a10_cow_set_override(1);
            expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: fast=0 blocks cow");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: fast=0 blocks public attend_seqs CoW");

            p::metal_qsa_a10_fast_set_override(1);
            p::metal_qsa_a10_cow_set_override(0);
            expect(!p::metal_qsa_a10_cow_enabled(), "Apple10: cow=0 disables cow");
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: cow=0 blocks public attend_seqs CoW");

            p::metal_qsa_a10_cow_set_override(1);
            expect(p::metal_qsa_a10_cow_enabled(), "Apple10: fast=1+cow=1 enables cow");
            expect(p::q4_qsa_a10_attend_seqs(d_q.as<float>(), valid_cow, d_ids.as<int32_t>(), sel_cap,
                                             d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                             d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: fast=1+cow=1 launches public attend_seqs CoW");
            ck(g::stream_synchronize(s));

            p::Q4MetalKvSeqs neg_pub = valid_cow;
            neg_pub.pfx_len[2] = -4;
            expect(!p::q4_qsa_a10_attend_seqs(d_q.as<float>(), neg_pub, d_ids.as<int32_t>(), sel_cap,
                                              d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                              d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s),
                   "Apple10: public attend_seqs rejects negative pfx_len");
        }
        p::metal_qsa_a10_fast_set_override(-1);
        p::metal_qsa_a10_fexp_set_override(-1);
        p::metal_qsa_a10_merge_v2_set_override(-1);
        p::metal_qsa_a10_cow_set_override(-1);

        // Hostile/invalid guards on raw launcher
        auto raw_call = [&](const p::Q4MetalKvSeqs& sq) {
            return md::qsa_a10_attend_seqs_raw(d_q.as<float>(), sq, d_ids.as<int32_t>(), sel_cap,
                                               d_cnt.as<int32_t>(), nullptr, nullptr, d_out.as<float>(), nullptr,
                                               d_part.as<float>(), part_floats, kDim, n_head, n_kv, scale, s);
        };
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_len[1] = -1;
            expect(!raw_call(sq), "raw guard: pfx_len < 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_data[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_k_data with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_scales[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_k_scales with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_v_data[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_v_data with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_v_scales[1] = nullptr;
            expect(!raw_call(sq), "raw guard: null pfx_v_scales with pfx_len > 0 returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_data[1] = static_cast<const uint8_t*>(dpfx.k_buf.ptr) + 4;
            expect(!raw_call(sq), "raw guard: misaligned pfx_k_data returns false");
        }
        {
            p::Q4MetalKvSeqs sq = valid_cow;
            sq.pfx_k_scales[1] = static_cast<const uint8_t*>(dpfx.k_sc.ptr) + 1;
            expect(!raw_call(sq), "raw guard: misaligned pfx_k_scales returns false");
        }
        {
            p::Q4MetalKvSeqs sq{};
            sq.n_rows = rows;
            sq.is_q8 = 0;
            for (int r = 0; r < rows; ++r) {
                sq.k_data[r] = df16.k_buf.ptr;
                sq.v_data[r] = df16.v_buf.ptr;
                sq.pfx_len[r] = pfx_lens[r];
                if (pfx_lens[r] > 0) {
                    sq.pfx_k_data[r] = df16.k_buf.ptr;
                    sq.pfx_k_scales[r] = dpfx.k_sc.ptr;
                    sq.pfx_v_data[r] = df16.v_buf.ptr;
                    sq.pfx_v_scales[r] = dpfx.v_sc.ptr;
                }
            }
            expect(!raw_call(sq), "raw guard: is_q8 == false with pfx_len > 0 returns false");
        }
    }

    // 2. Numerical parity on mixed CoW + non-CoW rows across G=8 (full4_cow, full4_cow_fexp) and G=6 (gen_cow)
    const int n_head_cases[] = {16, 12};  // G=8 (full4) and G=6 (gen)
    const int n_kv = 2;
    for (int n_head : n_head_cases) {
        const int G = n_head / n_kv;
        const int d_inner = n_head * kDim;
        const int rows = 8;

        // 2 distinct prefix pools (shared across multiple rows) + 4 distinct suffix pools
        std::vector<HostKvPool> hpfx_pools;
        std::vector<std::unique_ptr<DevKvPool>> dpfx_pools;
        for (int i = 0; i < 2; ++i) {
            hpfx_pools.push_back(make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.95f - 0.15f * float(i)));
            dpfx_pools.push_back(std::make_unique<DevKvPool>(hpfx_pools.back()));
        }
        std::vector<HostKvPool> hsfx_pools;
        std::vector<std::unique_ptr<DevKvPool>> dsfx_pools;
        for (int i = 0; i < 4; ++i) {
            hsfx_pools.push_back(make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.45f + 0.08f * float(i)));
            dsfx_pools.push_back(std::make_unique<DevKvPool>(hsfx_pools.back()));
        }

        const int pfx_lens[8] = {0, 64, 128, 256, 0, 64, 128, 256};
        const int pfx_idx[8]  = {-1, 0, 1, 0, -1, 0, 1, 0};
        const int cnt_arr[8]  = {259, 0, 13, 515, 3, 7, 1024, 10};

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
        std::vector<int32_t> h_cnt(cnt_arr, cnt_arr + rows);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = rows;
        seqs.is_q8 = 1;
        std::vector<float> ref_f32(size_t(rows) * size_t(d_inner), 0.0f);

        for (int r = 0; r < rows; ++r) {
            const int sidx = r % 4;
            const int pl = pfx_lens[r];
            seqs.k_data[r] = dsfx_pools[sidx]->k_buf.ptr;
            seqs.k_scales[r] = dsfx_pools[sidx]->k_sc.ptr;
            seqs.v_data[r] = dsfx_pools[sidx]->v_buf.ptr;
            seqs.v_scales[r] = dsfx_pools[sidx]->v_sc.ptr;
            seqs.pfx_len[r] = pl;
            const HostKvPool* hpfx_ptr = nullptr;
            if (pl > 0) {
                const int pi = pfx_idx[r];
                hpfx_ptr = &hpfx_pools[pi];
                seqs.pfx_k_data[r] = dpfx_pools[pi]->k_buf.ptr;
                seqs.pfx_k_scales[r] = dpfx_pools[pi]->k_sc.ptr;
                seqs.pfx_v_data[r] = dpfx_pools[pi]->v_buf.ptr;
                seqs.pfx_v_scales[r] = dpfx_pools[pi]->v_sc.ptr;
            } else {
                // Explicitly leave prefix pointers nullptr when pfx_len == 0
                seqs.pfx_k_data[r] = nullptr;
                seqs.pfx_k_scales[r] = nullptr;
                seqs.pfx_v_data[r] = nullptr;
                seqs.pfx_v_scales[r] = nullptr;
            }

            int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
            const int cnt = h_cnt[r];
            const int max_logical = pl + sfx_cells - 1;
            std::uniform_int_distribution<int> id_dist(0, max_logical);

            if (r == 7) {
                // All negative sentinels row
                for (int j = 0; j < cnt; ++j) row_ids[j] = -1;
            } else if (r == 4) {
                // Scalar-tail-only (cnt = 3, pfx_len = 0)
                row_ids[0] = 0;
                row_ids[1] = -1;
                row_ids[2] = 17;
            } else if (r == 5) {
                // 1 main loop (4) + 3 scalar tail spanning prefix, boundary, suffix, sentinel
                row_ids[0] = 0;
                row_ids[1] = pl - 1;
                row_ids[2] = pl;
                row_ids[3] = pl + 1;
                row_ids[4] = -1;
                row_ids[5] = pl - 1;
                row_ids[6] = pl + 42;
            } else if (cnt > 0) {
                for (int j = 0; j < cnt; ++j) {
                    row_ids[j] = (j % 17 == 11) ? -1 : id_dist(rng);
                }
                if (pl > 0 && cnt >= 13) {
                    // Explicit prefix, exact boundary, suffix, and aligned 4x sentinel skip
                    row_ids[0] = 0;
                    row_ids[1] = pl - 1;
                    row_ids[2] = pl;
                    row_ids[3] = pl + 1;
                    row_ids[4] = -1;
                    row_ids[5] = -1;
                    row_ids[6] = -1;
                    row_ids[7] = -1;
                    row_ids[8] = pl + 37;
                    row_ids[9] = -1;
                    row_ids[10] = pl / 2;
                    row_ids[11] = pl + sfx_cells - 1;
                    // Exercise exact boundary / prefix / sentinel in scalar tail when cnt % 4 != 0
                    row_ids[cnt - 1] = pl;
                    if (cnt >= 15) {
                        row_ids[cnt - 2] = pl - 1;
                        row_ids[cnt - 3] = -1;
                    }
                }
            }

            auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                             hpfx_ptr, hsfx_pools[sidx], pl,
                                             row_ids, cnt, n_head, n_kv, scale);
            std::memcpy(ref_f32.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
        }
        const std::vector<float> ref_gated = apply_gate_ref(ref_f32, h_qg, rows, n_head);

        Buffer d_q(h_q);
        Buffer d_qg(h_qg);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));

        const size_t out_n = size_t(rows) * size_t(d_inner);
        const size_t q8_b = size_t(rows) * q8_1_row_bytes(d_inner);
        Buffer d_out_f32(out_n * sizeof(float));
        Buffer d_out_xh(out_n * sizeof(uint16_t));
        Buffer d_out_q8(q8_b);

        struct Cfg { bool fexp; int merge_v2; int boost; };
        const Cfg cfgs[] = {
            {false, 0, 0},
            {false, 1, 16},
            {true,  0, 0},
            {true,  1, 16},
        };
        for (const Cfg& cfg : cfgs) {
            ck(g::memset_device(d_out_f32.ptr, 0xFF, out_n * sizeof(float)));
            ck(g::memset_device(d_out_xh.ptr, 0xFF, out_n * sizeof(uint16_t)));
            ck(g::memset_device(d_out_q8.ptr, 0xFF, q8_b));
            bool ok1 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                nullptr, nullptr, d_out_f32.as<float>(), nullptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            bool ok2 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), d_out_xh.ptr, nullptr, nullptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            bool ok3 = md::qsa_a10_attend_seqs_raw(
                d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                d_qg.as<float>(), nullptr, nullptr, d_out_q8.ptr, d_part.as<float>(), part_floats,
                kDim, n_head, n_kv, scale, s, cfg.fexp, cfg.merge_v2, cfg.boost);
            if (!ok1 || !ok2 || !ok3) {
                std::printf("FAIL cow launch (G=%d fexp=%d mv2=%d boost=%d)\n",
                            G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto gf = d_out_f32.read<float>(out_n);
            auto gxh_u16 = d_out_xh.read<uint16_t>(out_n);
            std::vector<float> gxh(out_n);
            for (size_t i = 0; i < out_n; ++i) gxh[i] = ggml_fp16_to_fp32(gxh_u16[i]);
            auto gq8 = decode_q8_1_rows(d_out_q8.read<uint8_t>(q8_b), rows, d_inner);

            const bool fexp_active = cfg.fexp && ((G & 3) == 0);
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "cow_f32(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gf, ref_f32, fexp_active ? 1.5e-3f : 3e-4f, lbl);
            std::snprintf(lbl, sizeof lbl, "cow_xh(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gxh, ref_gated, 2.5e-3f, lbl);
            std::snprintf(lbl, sizeof lbl, "cow_q8(G=%d,fexp=%d,mv2=%d,boost=%d)",
                          G, int(cfg.fexp), cfg.merge_v2, cfg.boost);
            bad += check_rel(gq8, ref_gated, 2.5e-2f, lbl);
        }
    }

    // 3. Metal Graph capture + 3x mutated replay with 2-segment CoW buffers (verifying prefix buffer residency)
    {
        const int n_head = 16, rows = 4;
        const int d_inner = n_head * kDim;
        HostKvPool hpfx0 = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.9f);
        HostKvPool hpfx1 = make_kv_pool(pfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.8f);
        DevKvPool dpfx0(hpfx0), dpfx1(hpfx1);
        std::vector<HostKvPool> hsfx;
        std::vector<std::unique_ptr<DevKvPool>> dsfx;
        for (int r = 0; r < rows; ++r) {
            hsfx.push_back(make_kv_pool(sfx_cells, n_kv, /*is_q8=*/true, rng, 0, 0, 0.5f));
            dsfx.push_back(std::make_unique<DevKvPool>(hsfx.back()));
        }

        const int pfx_lens[4] = {0, 64, 128, 256};
        const HostKvPool* hpfx_ptrs[4] = {nullptr, &hpfx0, &hpfx1, &hpfx0};
        const DevKvPool* dpfx_ptrs[4]  = {nullptr, &dpfx0, &dpfx1, &dpfx0};

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = rows;
        seqs.is_q8 = 1;
        for (int r = 0; r < rows; ++r) {
            seqs.k_data[r] = dsfx[r]->k_buf.ptr;
            seqs.k_scales[r] = dsfx[r]->k_sc.ptr;
            seqs.v_data[r] = dsfx[r]->v_buf.ptr;
            seqs.v_scales[r] = dsfx[r]->v_sc.ptr;
            seqs.pfx_len[r] = pfx_lens[r];
            if (pfx_lens[r] > 0) {
                seqs.pfx_k_data[r] = dpfx_ptrs[r]->k_buf.ptr;
                seqs.pfx_k_scales[r] = dpfx_ptrs[r]->k_sc.ptr;
                seqs.pfx_v_data[r] = dpfx_ptrs[r]->v_buf.ptr;
                seqs.pfx_v_scales[r] = dpfx_ptrs[r]->v_sc.ptr;
            }
        }

        std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), -1);
        std::vector<int32_t> h_cnt = {32, 64, 128, 256};
        Buffer d_q(h_q);
        Buffer d_ids(h_ids.size() * sizeof(int32_t));
        Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
        Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        const bool launched = md::qsa_a10_attend_seqs_raw(
            d_q.as<float>(), seqs, d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
            nullptr, nullptr, d_out.as<float>(), nullptr, d_part.as<float>(), part_floats,
            kDim, n_head, n_kv, scale, s, /*fexp=*/true, /*force_merge_v2=*/1, /*force_boost=*/16);
        ck(g::end_capture(s, &graph));
        if (!launched || !graph) {
            std::printf("FAIL cow graph_replay: capture failed\n");
            ++bad;
        } else {
            ck(g::graph_instantiate(&exec, graph));
            ck(g::graph_destroy(graph));

            const int cnt_iters[3][4] = {{0, 17, 259, 515}, {129, 0, 5, 1024}, {3, 131, 513, 9}};
            for (int it = 0; it < 3; ++it) {
                std::vector<float> ref(size_t(rows) * size_t(d_inner), 0.0f);
                for (int r = 0; r < rows; ++r) {
                    h_cnt[r] = cnt_iters[it][r];
                    const int pl = pfx_lens[r];
                    int32_t* row_ids = h_ids.data() + size_t(r) * size_t(sel_cap);
                    std::uniform_int_distribution<int> id_dist(0, pl + sfx_cells - 1);
                    for (int j = 0; j < h_cnt[r]; ++j) {
                        row_ids[j] = (j % 19 == 5) ? -1 : id_dist(rng);
                    }
                    if (pl > 0 && h_cnt[r] >= 5) {
                        row_ids[0] = 0;
                        row_ids[1] = pl - 1;
                        row_ids[2] = pl;
                        row_ids[3] = pl + 1;
                        row_ids[h_cnt[r] - 1] = (it == 0) ? (pl - 1) : ((it == 1) ? pl : -1);
                    }
                    auto r1 = cpu_ref_attend_cow_row(h_q.data() + size_t(r) * size_t(d_inner),
                                                     hpfx_ptrs[r], hsfx[r], pl,
                                                     row_ids, h_cnt[r], n_head, n_kv, scale);
                    std::memcpy(ref.data() + size_t(r) * size_t(d_inner), r1.data(), size_t(d_inner) * sizeof(float));
                }
                d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
                d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
                ck(g::graph_launch(exec, s));
                ck(g::stream_synchronize(s));
                auto got = d_out.read<float>(size_t(rows) * size_t(d_inner));
                char lbl[64];
                std::snprintf(lbl, sizeof lbl, "cow_graph_replay_iter%d", it);
                bad += check_rel(got, ref, 1.5e-3f, lbl);
            }
            ck(g::graph_exec_destroy(exec));
        }
    }

    std::printf("multi_seq_cow_parity (+G=8/G=6 +fexp +mv2 +ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_graph_capture_replay(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int n_head = 16, n_kv = 2, rows = 4, sel_cap = 512, n_cells = 1024;
    const int d_inner = n_head * kDim;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const size_t part_floats = size_t(rows) * size_t(n_head) * 32u * size_t(kDim + 2);
    HostKvPool hkv = make_kv_pool(n_cells, n_kv, /*is_q8=*/true, rng);
    DevKvPool dkv(hkv);

    std::vector<float> h_q = rand_vec(size_t(rows) * size_t(d_inner), rng, -0.5f, 0.5f);
    std::vector<float> h_qg = rand_vec(size_t(rows) * size_t(2 * d_inner), rng, -1.5f, 1.5f);
    std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
    std::vector<int32_t> h_cnt = {32, 64, 128, 256};
    Buffer d_q(h_q), d_qg(h_qg);
    Buffer d_ids(h_ids.size() * sizeof(int32_t));
    Buffer d_cnt(h_cnt.size() * sizeof(int32_t));
    Buffer d_part(part_floats * sizeof(float));
    Buffer d_out(size_t(rows) * size_t(d_inner) * sizeof(float));

    g::Graph graph = nullptr;
    g::GraphExec exec = nullptr;
    ck(g::begin_capture(s));
    const bool launched = md::qsa_a10_attend_splits_for_test(
        d_q.as<float>(), nullptr, nullptr, dkv.kq8(), dkv.vq8(),
        d_ids.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), nullptr,
        nullptr, d_out.as<float>(), nullptr, d_part.as<float>(), part_floats,
        kDim, n_head, n_kv, rows, scale, 0, s, /*fexp=*/true, /*force_splits=*/16, /*merge_v2=*/true);
    ck(g::end_capture(s, &graph));
    if (!launched || !graph) {
        std::printf("FAIL graph_replay: capture failed\n");
        return 1;
    }
    ck(g::graph_instantiate(&exec, graph));
    ck(g::graph_destroy(graph));

    std::uniform_int_distribution<int> id_dist(0, n_cells - 1);
    const int cnt_iters[3][4] = {{0, 1, 7, 130}, {256, 512, 3, 64}, {17, 511, 0, 200}};
    for (int it = 0; it < 3; ++it) {
        for (int r = 0; r < rows; ++r) {
            h_cnt[r] = cnt_iters[it][r];
            for (int j = 0; j < h_cnt[r]; ++j) {
                h_ids[size_t(r) * size_t(sel_cap) + size_t(j)] = id_dist(rng);
            }
        }
        d_ids.put(h_ids.data(), h_ids.size() * sizeof(int32_t));
        d_cnt.put(h_cnt.data(), h_cnt.size() * sizeof(int32_t));
        ck(g::graph_launch(exec, s));
        ck(g::stream_synchronize(s));
        auto got = d_out.read<float>(size_t(rows) * size_t(d_inner));
        auto ref = cpu_ref_attend(h_q, hkv, h_ids, sel_cap, h_cnt, n_head, n_kv, rows, scale, 0);
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "graph_replay_iter%d", it);
        bad += check_rel(got, ref, 1.5e-3f, lbl);
    }
    ck(g::graph_exec_destroy(exec));
    std::printf("graph_capture_replay (3x mutated ICB): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

int test_shared_pfx_score(g::Stream s, std::mt19937& rng, bool is_a10) {
    if (!is_a10 || !md::qsa_a10_shared_pfx_ready()) {
        std::printf("shared_pfx_score: SKIP live MPP on non-Apple10 (policy/zero-VRAM verified)\n");
        return 0;
    }
    int bad = 0;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4;
    const int n_segs = 4;
    const int pfx_blocks = 128;
    const int sfx_cases[] = {0, 32};

    for (int f16_idx = 0; f16_idx < 2; ++f16_idx) {
        for (int sfx_blocks : sfx_cases) {
            const int max_blocks = pfx_blocks + sfx_blocks;
            const int score_stride = max_blocks + 8;
            const int rows = 8;
            std::vector<float> h_q = rand_vec(size_t(rows) * size_t(idx_heads) * size_t(idx_dim), rng, -0.8f, 0.8f);
            std::vector<float> h_pfx_f32 = rand_vec(size_t(pfx_blocks) * size_t(idx_dim), rng, -0.8f, 0.8f);
            std::vector<uint16_t> h_pfx_f16(h_pfx_f32.size());
            for (size_t i = 0; i < h_pfx_f32.size(); ++i) {
                h_pfx_f16[i] = ggml_fp32_to_fp16(h_pfx_f32[i]);
                if (f16_idx) h_pfx_f32[i] = ggml_fp16_to_fp32(h_pfx_f16[i]);
            }

            Buffer d_q(h_q);
            Buffer d_pfx(f16_idx ? h_pfx_f16.size() * 2u : h_pfx_f32.size() * 4u);
            if (f16_idx) d_pfx.put(h_pfx_f16.data(), h_pfx_f16.size() * 2u);
            else d_pfx.put(h_pfx_f32.data(), h_pfx_f32.size() * 4u);

            std::vector<std::vector<float>> h_sfx_f32(n_segs);
            std::vector<std::unique_ptr<Buffer>> d_sfx;
            d_sfx.reserve(n_segs);
            for (int seg = 0; seg < n_segs; ++seg) {
                h_sfx_f32[seg] = rand_vec(size_t(std::max(1, sfx_blocks)) * size_t(idx_dim), rng, -0.8f, 0.8f);
                if (f16_idx) {
                    std::vector<uint16_t> tmp(h_sfx_f32[seg].size());
                    for (size_t i = 0; i < tmp.size(); ++i) {
                        tmp[i] = ggml_fp32_to_fp16(h_sfx_f32[seg][i]);
                        h_sfx_f32[seg][i] = ggml_fp16_to_fp32(tmp[i]);
                    }
                    d_sfx.push_back(std::make_unique<Buffer>(tmp.size() * 2u));
                    d_sfx.back()->put(tmp.data(), tmp.size() * 2u);
                } else {
                    d_sfx.push_back(std::make_unique<Buffer>(h_sfx_f32[seg]));
                }
            }

            p::QsaA10SharedPfxScoreDesc desc{};
            desc.pfx_idx_pool = d_pfx.ptr;
            desc.pfx_blocks = pfx_blocks;
            desc.n_segs = n_segs;
            desc.total_rows = rows;
            desc.uniform_committed = 0;
            for (int seg = 0; seg < n_segs; ++seg) {
                desc.sfx_idx_pool[seg] = (sfx_blocks > 0) ? d_sfx[seg]->ptr : nullptr;
                desc.seg_at[seg] = nullptr;
                desc.seg_pos[seg] = int64_t((pfx_blocks - 4 + seg + sfx_blocks) * idx_block + 3);
                desc.seg_first[seg] = seg * 2;
                desc.seg_rows[seg] = 2;
            }

            auto verify_scores = [&](const std::vector<float>& got, const int64_t* seg_pos_arr,
                                     const char* tag) {
                const double sc = 1.0 / std::sqrt(double(idx_dim));
                for (int seg = 0; seg < n_segs; ++seg) {
                    for (int sr = 0; sr < desc.seg_rows[seg]; ++sr) {
                        const int r = desc.seg_first[seg] + sr;
                        const int64_t row_pos = seg_pos_arr[seg] + sr;
                        const int nb = int((row_pos + 1) / idx_block);
                        for (int b = 0; b < max_blocks; ++b) {
                            const float gval = got[size_t(r) * size_t(score_stride) + size_t(b)];
                            if (b >= nb) {
                                if (gval != -std::numeric_limits<float>::infinity()) {
                                    std::printf("FAIL shared_pfx %s mask r=%d b=%d got=%g\n", tag, r, b, gval);
                                    ++bad;
                                    break;
                                }
                                continue;
                            }
                            const float* kp = (b < pfx_blocks)
                                                  ? (h_pfx_f32.data() + size_t(b) * size_t(idx_dim))
                                                  : (h_sfx_f32[seg].data() + size_t(b - pfx_blocks) * size_t(idx_dim));
                            double sum = 0.0;
                            for (int h = 0; h < idx_heads; ++h) {
                                const float* qp = h_q.data() + (size_t(r) * size_t(idx_heads) + size_t(h)) * size_t(idx_dim);
                                double dot = 0.0;
                                for (int d = 0; d < idx_dim; ++d) dot += double(qp[d]) * double(kp[d]);
                                if (dot > 0.0) sum += dot;
                            }
                            const float ref = float(sum * sc);
                            if (std::fabs(gval - ref) > 2e-2f * (1.0f + std::fabs(ref))) {
                                std::printf("FAIL shared_pfx %s val r=%d b=%d got=%g ref=%g\n",
                                            tag, r, b, gval, ref);
                                ++bad;
                                break;
                            }
                        }
                    }
                }
            };

            const int dev_k_max = f16_idx ? 2 : 1;
            for (int dk = 0; dk < dev_k_max; ++dk) {
                const bool dev_k = (dk != 0);
                Buffer d_score(size_t(rows) * size_t(score_stride) * sizeof(float));
                ck(g::memset_device(d_score.ptr, 0, size_t(rows) * size_t(score_stride) * sizeof(float)));
                if (!md::qsa_a10_score_shared_pfx_raw(d_q.as<float>(), desc, d_score.as<float>(), score_stride,
                                                      max_blocks, idx_heads, idx_dim, idx_block,
                                                      f16_idx != 0, s, dev_k)) {
                    std::printf("FAIL shared_pfx launch (f16=%d sfx=%d dev_k=%d)\n", f16_idx, sfx_blocks, int(dev_k));
                    ++bad;
                    continue;
                }
                ck(g::stream_synchronize(s));
                char tag[64];
                std::snprintf(tag, sizeof tag, "f16=%d,sfx=%d,devk=%d", f16_idx, sfx_blocks, int(dev_k));
                verify_scores(d_score.read<float>(size_t(rows) * size_t(score_stride)), desc.seg_pos, tag);

                // Device-side seg_at != nullptr + 2x Metal ICB Graph capture & mutated replay
                std::vector<std::unique_ptr<Buffer>> d_at_bufs;
                p::QsaA10SharedPfxScoreDesc gdesc = desc;
                for (int seg = 0; seg < n_segs; ++seg) {
                    d_at_bufs.push_back(std::make_unique<Buffer>(2u * sizeof(long long)));
                    gdesc.seg_at[seg] = d_at_bufs.back()->as<long long>();
                    gdesc.seg_pos[seg] = 0;
                }
                g::Graph graph = nullptr;
                g::GraphExec exec = nullptr;
                ck(g::begin_capture(s));
                const bool gok = md::qsa_a10_score_shared_pfx_raw(
                    d_q.as<float>(), gdesc, d_score.as<float>(), score_stride,
                    max_blocks, idx_heads, idx_dim, idx_block, f16_idx != 0, s, dev_k);
                ck(g::end_capture(s, &graph));
                if (!gok || !graph) {
                    std::printf("FAIL shared_pfx graph capture (%s)\n", tag);
                    ++bad;
                    continue;
                }
                ck(g::graph_instantiate(&exec, graph));
                ck(g::graph_destroy(graph));
                for (int it = 0; it < 2; ++it) {
                    int64_t iter_pos[p::QsaA10SharedPfxScoreDesc::kMaxSegs]{};
                    for (int seg = 0; seg < n_segs; ++seg) {
                        iter_pos[seg] = int64_t((pfx_blocks - 12 + seg * 2 + it * 4 + sfx_blocks) * idx_block + (it + 1));
                        const long long at_val[2] = {iter_pos[seg], 0};
                        d_at_bufs[seg]->put(at_val, sizeof(at_val));
                    }
                    ck(g::graph_launch(exec, s));
                    ck(g::stream_synchronize(s));
                    char gtag[80];
                    std::snprintf(gtag, sizeof gtag, "%s,icb_it=%d", tag, it);
                    verify_scores(d_score.read<float>(size_t(rows) * size_t(score_stride)), iter_pos, gtag);
                }
                ck(g::graph_exec_destroy(exec));
            }
        }
    }
    std::printf("shared_pfx_score (Apple10 MPP): %s\n", bad ? "FAIL" : "OK");
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    g::metal::set_optimize(true);
    const bool is_a10 = md::hw_topo().is_apple10;
    std::mt19937 rng(0x51A10u);

    int bad = 0;
    bad += test_policy_and_guards(s, is_a10);
    bad += test_pipeline_compile();
    bad += test_single_seq_parity(s, rng);
    bad += test_nvfp4_parity_and_guards(s, rng);
    bad += test_nvfp4_cow_fail_closed(s, rng);
    bad += test_nvfp4_micro_bench(s, rng, is_a10);
    bad += test_multi_seq_parity(s, rng);
    bad += test_multi_seq_cow_parity(s, rng, is_a10);
    bad += test_graph_capture_replay(s, rng);
    bad += test_shared_pfx_score(s, rng, is_a10);

    ck(g::stream_destroy(s));
    std::printf("poly_qsa_a10_parity: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
