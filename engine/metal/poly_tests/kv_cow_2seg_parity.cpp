// metal/poly_tests/kv_cow_2seg_parity.cpp - Standalone parity test for Metal 2-segment CoW Q8_0 & NVFP4 KV
// and QSA idx_pool store, score, attend, compaction, and path-commit kernels.
//
// Compares contiguous KV/pool vs 2-segment (pfx_len=64, pfx_blocks=16, boundary tokens 62..66)
// across all store, score, attend, compact, and commit paths (single + multi-sequence + mixed batch
// + ring wrap + FP32 and FP16 idx_pool), verifies pfx_len=0 is bit-identical to contiguous,
// and verifies prefix buffers stay byte-identical.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;
namespace g = strata::gpu;

namespace {

constexpr int kDim = 256;
constexpr int kNKv = 2;
constexpr int kNHead = 16;          // G = 8
constexpr int kKvElems = kNKv * kDim;
constexpr int kKvScales = kKvElems / 32;
constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kIdxBlock = 4;
constexpr int kIdxRawRing = 128;    // Metal kIdxRawRing
constexpr int kNRot = 64;
constexpr int kSections = 1;
constexpr float kEps = 1e-6f;
constexpr float kThetaScale = 0.86596432f;  // 10000^(-2/64) approx
constexpr int kPfxLen = 64;
constexpr int kPfxBlocks = kPfxLen / kIdxBlock;  // 16

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* val) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (val) setenv(k, val, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

struct Q8Pool {
    int n_rows = 0;
    size_t row_codes = kKvElems;
    size_t row_scales = kKvScales;
    std::unique_ptr<Buffer> kc;
    std::unique_ptr<Buffer> ks;
    std::unique_ptr<Buffer> vc;
    std::unique_ptr<Buffer> vs;

    Q8Pool(int rows, int8_t fill_c = 0, uint16_t fill_s = 0)
        : n_rows(rows),
          kc(std::make_unique<Buffer>(size_t(rows) * row_codes)),
          ks(std::make_unique<Buffer>(size_t(rows) * row_scales * 2ULL)),
          vc(std::make_unique<Buffer>(size_t(rows) * row_codes)),
          vs(std::make_unique<Buffer>(size_t(rows) * row_scales * 2ULL)) {
        std::vector<int8_t> zc(size_t(rows) * row_codes, fill_c);
        std::vector<uint16_t> zs(size_t(rows) * row_scales, fill_s);
        kc->put(zc.data(), zc.size());
        vc->put(zc.data(), zc.size());
        ks->put(zs.data(), zs.size() * 2ULL);
        vs->put(zs.data(), zs.size() * 2ULL);
    }

    p::Kvq8 kq8() const { return {kc->as<int8_t>(), ks->as<uint16_t>(), row_codes}; }
    p::Kvq8 vq8() const { return {vc->as<int8_t>(), vs->as<uint16_t>(), row_codes}; }
    p::Kvq8Pfx kpfx() const { return {kc->as<int8_t>(), ks->as<uint16_t>()}; }
    p::Kvq8Pfx vpfx() const { return {vc->as<int8_t>(), vs->as<uint16_t>()}; }
};

struct Q8Snapshot {
    std::vector<int8_t> kc, vc;
    std::vector<uint16_t> ks, vs;
};

Q8Snapshot snap_q8(const Q8Pool& pool) {
    const size_t nc = size_t(pool.n_rows) * pool.row_codes;
    const size_t ns = size_t(pool.n_rows) * pool.row_scales;
    return {pool.kc->read<int8_t>(nc), pool.vc->read<int8_t>(nc),
            pool.ks->read<uint16_t>(ns), pool.vs->read<uint16_t>(ns)};
}

bool check_q8_eq(const Q8Snapshot& got, const Q8Snapshot& ref, const char* label,
                 size_t row_lo = 0, size_t row_count = 0) {
    const size_t c_lo = row_lo * kKvElems;
    const size_t s_lo = row_lo * kKvScales;
    const size_t c_n = row_count ? row_count * kKvElems : ref.kc.size();
    const size_t s_n = row_count ? row_count * kKvScales : ref.ks.size();
    const bool ok = (std::memcmp(got.kc.data() + c_lo, ref.kc.data() + c_lo, c_n) == 0) &&
                    (std::memcmp(got.vc.data() + c_lo, ref.vc.data() + c_lo, c_n) == 0) &&
                    (std::memcmp(got.ks.data() + s_lo, ref.ks.data() + s_lo, s_n * 2ULL) == 0) &&
                    (std::memcmp(got.vs.data() + s_lo, ref.vs.data() + s_lo, s_n * 2ULL) == 0);
    std::printf("[%s] %s: %s\n", ok ? "PASS" : "FAIL", label, ok ? "Q8 bit-exact" : "Q8 byte mismatch");
    return ok;
}

bool check_f32(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
               bool require_bit_exact = true, bool allow_neg_inf = false, float tol = 1e-5f) {
    if (got.size() != ref.size()) {
        std::printf("[FAIL] %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return false;
    }
    int non_finite = 0;
    int bad = 0;
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t bg = 0, br = 0;
        std::memcpy(&bg, &got[i], 4);
        std::memcpy(&br, &ref[i], 4);
        if (bg != br) ++bit_diffs;
        if (allow_neg_inf && std::isinf(ref[i]) && ref[i] < 0.0f) {
            if (!(std::isinf(got[i]) && got[i] < 0.0f)) {
                ++bad;
                if (!std::isfinite(got[i])) ++non_finite;
            }
            continue;
        }
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++non_finite;
            ++bad;
            continue;
        }
        const float d = std::abs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        if (d > tol) ++bad;
    }
    const bool ok = (non_finite == 0) && (bad == 0) && (!require_bit_exact || bit_diffs == 0);
    std::printf("[%s] %s: max_abs=%g bit_diffs=%zu non_finite=%d bad=%d\n",
                ok ? "PASS" : "FAIL", label, max_abs, bit_diffs, non_finite, bad);
    return ok;
}

bool check_f16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, const char* label,
               bool require_bit_exact = true, float tol = 1e-5f) {
    if (got.size() != ref.size()) {
        std::printf("[FAIL] %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return false;
    }
    int non_finite = 0;
    int bad = 0;
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) ++bit_diffs;
        const float fg = ggml_fp16_to_fp32(got[i]);
        const float fr = ggml_fp16_to_fp32(ref[i]);
        if (!std::isfinite(fg) || !std::isfinite(fr)) {
            ++non_finite;
            ++bad;
            continue;
        }
        const float d = std::abs(fg - fr);
        if (d > max_abs) max_abs = d;
        if (d > tol) ++bad;
    }
    const bool ok = (non_finite == 0) && (bad == 0) && (!require_bit_exact || bit_diffs == 0);
    std::printf("[%s] %s: max_abs=%g bit_diffs=%zu non_finite=%d bad=%d\n",
                ok ? "PASS" : "FAIL", label, max_abs, bit_diffs, non_finite, bad);
    return ok;
}

bool check_bytes(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    const bool ok = (got.size() == ref.size()) && (std::memcmp(got.data(), ref.data(), ref.size()) == 0);
    std::printf("[%s] %s (%zu bytes)\n", ok ? "PASS" : "FAIL", label, ref.size());
    return ok;
}

std::vector<float> rand_floats(size_t n, std::mt19937& rng, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

void fill_q8_from_host(const std::vector<float>& k_src, const std::vector<float>& v_src,
                       int n_rows, Q8Pool& dst, void* stream) {
    Buffer dk(k_src);
    Buffer dv(v_src);
    p::store_q8(dk.as(), dst.kc->as<int8_t>(), dst.ks->as<uint16_t>(), kKvElems, 0, n_rows, stream);
    p::store_q8(dv.as(), dst.vc->as<int8_t>(), dst.vs->as<uint16_t>(), kKvElems, 0, n_rows, stream);
}

Q8Pool slice_q8(const Q8Snapshot& src, int row_lo, int n_rows) {
    Q8Pool out(n_rows);
    out.kc->put(src.kc.data() + size_t(row_lo) * kKvElems, size_t(n_rows) * kKvElems);
    out.vc->put(src.vc.data() + size_t(row_lo) * kKvElems, size_t(n_rows) * kKvElems);
    out.ks->put(src.ks.data() + size_t(row_lo) * kKvScales, size_t(n_rows) * kKvScales * 2ULL);
    out.vs->put(src.vs.data() + size_t(row_lo) * kKvScales, size_t(n_rows) * kKvScales * 2ULL);
    return out;
}

std::vector<float> slice_f32(const std::vector<float>& src, size_t row_lo, size_t n_rows, size_t row_width) {
    return std::vector<float>(src.begin() + ptrdiff_t(row_lo * row_width),
                              src.begin() + ptrdiff_t((row_lo + n_rows) * row_width));
}

std::vector<uint16_t> slice_f16(const std::vector<uint16_t>& src, size_t row_lo, size_t n_rows, size_t row_width) {
    return std::vector<uint16_t>(src.begin() + ptrdiff_t(row_lo * row_width),
                                 src.begin() + ptrdiff_t((row_lo + n_rows) * row_width));
}

std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) out[i] = ggml_fp32_to_fp16(src[i]);
    return out;
}

std::unique_ptr<Buffer> make_idx_buf_fill(size_t n_elems, float fill_val, bool idx_fp16) {
    if (idx_fp16) {
        std::vector<uint16_t> v(n_elems, ggml_fp32_to_fp16(fill_val));
        auto b = std::make_unique<Buffer>(v.size() * 2ULL);
        b->put(v.data(), v.size() * 2ULL);
        return b;
    }
    std::vector<float> v(n_elems, fill_val);
    return std::make_unique<Buffer>(v);
}

std::unique_ptr<Buffer> make_idx_buf_from_f32(const std::vector<float>& src, bool idx_fp16) {
    if (idx_fp16) {
        const auto h = f32_to_f16_vec(src);
        auto b = std::make_unique<Buffer>(h.size() * 2ULL);
        b->put(h.data(), h.size() * 2ULL);
        return b;
    }
    return std::make_unique<Buffer>(src);
}

bool check_idx_slice_eq(const Buffer& got_buf, size_t got_total_rows, size_t got_row_lo,
                        const Buffer& ref_buf, size_t ref_total_rows, size_t ref_row_lo,
                        size_t n_rows, size_t row_width, bool idx_fp16, const char* label) {
    if (idx_fp16) {
        const auto g = slice_f16(got_buf.read<uint16_t>(got_total_rows * row_width), got_row_lo, n_rows, row_width);
        const auto r = slice_f16(ref_buf.read<uint16_t>(ref_total_rows * row_width), ref_row_lo, n_rows, row_width);
        return check_f16(g, r, label, true);
    }
    const auto g = slice_f32(got_buf.read<float>(got_total_rows * row_width), got_row_lo, n_rows, row_width);
    const auto r = slice_f32(ref_buf.read<float>(ref_total_rows * row_width), ref_row_lo, n_rows, row_width);
    return check_f32(g, r, label, true);
}

bool check_idx_fill_eq(const Buffer& got_buf, size_t n_elems, float fill_val, bool idx_fp16, const char* label) {
    if (idx_fp16) {
        const std::vector<uint16_t> exp(n_elems, ggml_fp32_to_fp16(fill_val));
        return check_f16(got_buf.read<uint16_t>(n_elems), exp, label, true);
    }
    const std::vector<float> exp(n_elems, fill_val);
    return check_f32(got_buf.read<float>(n_elems), exp, label, true);
}

bool check_q8_row_sentinel(const Q8Snapshot& s, int row, int8_t c_sent, uint16_t s_sent, const char* label) {
    const size_t c0 = size_t(row) * kKvElems;
    const size_t s0 = size_t(row) * kKvScales;
    for (int i = 0; i < kKvElems; ++i) {
        if (s.kc[c0 + size_t(i)] != c_sent || s.vc[c0 + size_t(i)] != c_sent) {
            std::printf("[FAIL] %s: sentinel code mutated at row %d col %d\n", label, row, i);
            return false;
        }
    }
    for (int i = 0; i < kKvScales; ++i) {
        if (s.ks[s0 + size_t(i)] != s_sent || s.vs[s0 + size_t(i)] != s_sent) {
            std::printf("[FAIL] %s: sentinel scale mutated at row %d blk %d\n", label, row, i);
            return false;
        }
    }
    return true;
}

void dispatch_idx_store_pool(const float* kraw, const float* w_norm, float* ring, Buffer& pool, bool idx_fp16,
                             int64_t pos, int64_t turn0, int rows, void* stream,
                             const long long* at = nullptr, int32_t pfx_blocks = 0) {
    if (idx_fp16) {
        p::q4_idx_store_pool_f16(kraw, w_norm, ring, pool.as<uint16_t>(),
                                 kIdxDim, kIdxBlock, kNRot, kThetaScale, kSections,
                                 pos, turn0, rows, kEps, stream, at, nullptr, pfx_blocks);
    } else {
        p::q4_idx_store_pool(kraw, w_norm, ring, pool.as<float>(),
                             kIdxDim, kIdxBlock, kNRot, kThetaScale, kSections,
                             pos, turn0, rows, kEps, stream, at, nullptr, pfx_blocks);
    }
}

void dispatch_qsa_score(const float* idx_q, const Buffer& pool, bool idx_fp16, float* score,
                        int score_stride, int max_blocks, int64_t pos, int rows, void* stream,
                        const long long* at = nullptr, const p::QsaKv2Seg* pfx = nullptr) {
    if (idx_fp16) {
        p::q4_qsa_score_f16(idx_q, pool.as<uint16_t>(), score, score_stride, max_blocks,
                            kIdxHeads, kIdxDim, kIdxBlock, pos, rows, stream, at, pfx);
    } else {
        p::q4_qsa_score(idx_q, pool.as<float>(), score, score_stride, max_blocks,
                        kIdxHeads, kIdxDim, kIdxBlock, pos, rows, stream, at, pfx);
    }
}

bool test_store_q8_at_pfx(std::mt19937& rng) {
    bool ok = true;
    constexpr int8_t kSentC = 0x5A;
    constexpr uint16_t kSentS = 0xA55A;

    const auto k5 = rand_floats(size_t(5) * kKvElems, rng);
    const auto v5 = rand_floats(size_t(5) * kKvElems, rng);
    Buffer dk(k5), dv(v5);

    // 1a) pfx_len=0 must match store_q8_at bit-for-bit.
    {
        Q8Pool ref(16, kSentC, kSentS);
        Q8Pool got(16, kSentC, kSentS);
        const long long h_at[2] = {3, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        p::store_q8_at(dk.as(), ref.kc->as<int8_t>(), ref.ks->as<uint16_t>(), kKvElems, d_at.as<long long>(), 5, 0, nullptr);
        p::store_q8_at(dv.as(), ref.vc->as<int8_t>(), ref.vs->as<uint16_t>(), kKvElems, d_at.as<long long>(), 5, 0, nullptr);
        p::store_q8_at_pfx(dk.as(), got.kc->as<int8_t>(), got.ks->as<uint16_t>(), kKvElems, d_at.as<long long>(), 5, 0, 0, nullptr);
        p::store_q8_at_pfx(dv.as(), got.vc->as<int8_t>(), got.vs->as<uint16_t>(), kKvElems, d_at.as<long long>(), 5, 0, 0, nullptr);
        ok &= check_q8_eq(snap_q8(got), snap_q8(ref), "store_q8_at_pfx(pfx_len=0)");
    }

    // 1b) pfx_len=64, at=62, rows=5 (62, 63 skipped; 64, 65, 66 -> sfx rows 0, 1, 2).
    {
        Q8Pool ref_sfx(8, kSentC, kSentS);
        Q8Pool got_sfx(8, kSentC, kSentS);
        p::store_q8(dk.as() + 2 * kKvElems, ref_sfx.kc->as<int8_t>(), ref_sfx.ks->as<uint16_t>(), kKvElems, 0, 3, nullptr);
        p::store_q8(dv.as() + 2 * kKvElems, ref_sfx.vc->as<int8_t>(), ref_sfx.vs->as<uint16_t>(), kKvElems, 0, 3, nullptr);

        const long long h_at[2] = {62, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        p::store_q8_at_pfx(dk.as(), got_sfx.kc->as<int8_t>(), got_sfx.ks->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 5, 0, kPfxLen, nullptr);
        p::store_q8_at_pfx(dv.as(), got_sfx.vc->as<int8_t>(), got_sfx.vs->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 5, 0, kPfxLen, nullptr);
        const auto sg = snap_q8(got_sfx);
        ok &= check_q8_eq(sg, snap_q8(ref_sfx), "store_q8_at_pfx(at=62,rows=5,pfx=64)");
        for (int r = 3; r < 8; ++r) {
            ok &= check_q8_row_sentinel(sg, r, kSentC, kSentS, "store_q8_at_pfx untouched tail");
        }
    }

    // 1c) Pure skip (at=63, rows=1, pfx_len=64): sfx completely untouched.
    {
        Q8Pool got_sfx(4, kSentC, kSentS);
        const Q8Snapshot before = snap_q8(got_sfx);
        const long long h_at[2] = {63, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        p::store_q8_at_pfx(dk.as(), got_sfx.kc->as<int8_t>(), got_sfx.ks->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 1, 0, kPfxLen, nullptr);
        p::store_q8_at_pfx(dv.as(), got_sfx.vc->as<int8_t>(), got_sfx.vs->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 1, 0, kPfxLen, nullptr);
        ok &= check_q8_eq(snap_q8(got_sfx), before, "store_q8_at_pfx(pure skip at=63)");
    }

    // 1d) Ring wrap after pfx subtraction (ring=4, at=67, rows=3 -> logical sfx 3,4,5 -> ring slots 3,0,1).
    {
        Q8Pool ref_sfx(4, kSentC, kSentS);
        Q8Pool got_sfx(4, kSentC, kSentS);
        p::store_q8(dk.as() + 0 * kKvElems, ref_sfx.kc->as<int8_t>(), ref_sfx.ks->as<uint16_t>(), kKvElems, 3, 1, nullptr);
        p::store_q8(dv.as() + 0 * kKvElems, ref_sfx.vc->as<int8_t>(), ref_sfx.vs->as<uint16_t>(), kKvElems, 3, 1, nullptr);
        p::store_q8(dk.as() + 1 * kKvElems, ref_sfx.kc->as<int8_t>(), ref_sfx.ks->as<uint16_t>(), kKvElems, 0, 2, nullptr);
        p::store_q8(dv.as() + 1 * kKvElems, ref_sfx.vc->as<int8_t>(), ref_sfx.vs->as<uint16_t>(), kKvElems, 0, 2, nullptr);

        const long long h_at[2] = {67, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        p::store_q8_at_pfx(dk.as(), got_sfx.kc->as<int8_t>(), got_sfx.ks->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 3, 4, kPfxLen, nullptr);
        p::store_q8_at_pfx(dv.as(), got_sfx.vc->as<int8_t>(), got_sfx.vs->as<uint16_t>(), kKvElems,
                           d_at.as<long long>(), 3, 4, kPfxLen, nullptr);
        ok &= check_q8_eq(snap_q8(got_sfx), snap_q8(ref_sfx), "store_q8_at_pfx(ring=4,at=67,rows=3)");
    }

    return ok;
}

bool test_kv_store_seqs(std::mt19937& rng) {
    bool ok = true;
    constexpr int8_t kSentC = 0x5A;
    constexpr uint16_t kSentS = 0xA55A;

    const auto k4 = rand_floats(size_t(4) * kKvElems, rng);
    const auto v4 = rand_floats(size_t(4) * kKvElems, rng);
    Buffer dk(k4), dv(v4);

    // 2a) All pfx_len=0 matches store_q8 bit-for-bit.
    {
        Q8Pool ref0(68, kSentC, kSentS), ref1(68, kSentC, kSentS), ref2(68, kSentC, kSentS), ref3(68, kSentC, kSentS);
        Q8Pool got0(68, kSentC, kSentS), got1(68, kSentC, kSentS), got2(68, kSentC, kSentS), got3(68, kSentC, kSentS);
        Q8Pool* refs[4] = {&ref0, &ref1, &ref2, &ref3};
        Q8Pool* gots[4] = {&got0, &got1, &got2, &got3};
        const long long h_at[8] = {63, 0, 62, 0, 64, 0, 66, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = 4;
        seqs.is_q8 = 1;
        for (int r = 0; r < 4; ++r) {
            p::store_q8(dk.as() + r * kKvElems, refs[r]->kc->as<int8_t>(), refs[r]->ks->as<uint16_t>(),
                        kKvElems, h_at[2 * r], 1, nullptr);
            p::store_q8(dv.as() + r * kKvElems, refs[r]->vc->as<int8_t>(), refs[r]->vs->as<uint16_t>(),
                        kKvElems, h_at[2 * r], 1, nullptr);
            seqs.k_data[r] = gots[r]->kc->ptr;
            seqs.k_scales[r] = gots[r]->ks->ptr;
            seqs.v_data[r] = gots[r]->vc->ptr;
            seqs.v_scales[r] = gots[r]->vs->ptr;
            seqs.pfx_len[r] = 0;
        }
        p::q4_kv_store_seqs_metal(dk.as(), dv.as(), seqs, d_at.as<long long>(), kKvElems, nullptr);
        for (int r = 0; r < 4; ++r) {
            ok &= check_q8_eq(snap_q8(*gots[r]), snap_q8(*refs[r]), "q4_kv_store_seqs(pfx=0)");
        }
    }

    // 2b) Mixed batch: seq 0 pfx=0 (pos=63); seq 1 pfx=64 (pos=63, skipped!); seq 2 pfx=64 (pos=64 -> 0); seq 3 pfx=64 (pos=66 -> 2).
    {
        Q8Pool ref0(68, kSentC, kSentS), ref2(8, kSentC, kSentS), ref3(8, kSentC, kSentS);
        Q8Pool got0(68, kSentC, kSentS), got1(8, kSentC, kSentS), got2(8, kSentC, kSentS), got3(8, kSentC, kSentS);
        const Q8Snapshot s1_before = snap_q8(got1);
        const long long h_at[8] = {63, 0, 63, 0, 64, 0, 66, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));

        p::store_q8(dk.as() + 0 * kKvElems, ref0.kc->as<int8_t>(), ref0.ks->as<uint16_t>(), kKvElems, 63, 1, nullptr);
        p::store_q8(dv.as() + 0 * kKvElems, ref0.vc->as<int8_t>(), ref0.vs->as<uint16_t>(), kKvElems, 63, 1, nullptr);
        p::store_q8(dk.as() + 2 * kKvElems, ref2.kc->as<int8_t>(), ref2.ks->as<uint16_t>(), kKvElems, 0, 1, nullptr);
        p::store_q8(dv.as() + 2 * kKvElems, ref2.vc->as<int8_t>(), ref2.vs->as<uint16_t>(), kKvElems, 0, 1, nullptr);
        p::store_q8(dk.as() + 3 * kKvElems, ref3.kc->as<int8_t>(), ref3.ks->as<uint16_t>(), kKvElems, 2, 1, nullptr);
        p::store_q8(dv.as() + 3 * kKvElems, ref3.vc->as<int8_t>(), ref3.vs->as<uint16_t>(), kKvElems, 2, 1, nullptr);

        p::Q4MetalKvSeqs seqs{};
        seqs.n_rows = 4;
        seqs.is_q8 = 1;
        Q8Pool* gots[4] = {&got0, &got1, &got2, &got3};
        const int32_t pfxs[4] = {0, kPfxLen, kPfxLen, kPfxLen};
        for (int r = 0; r < 4; ++r) {
            seqs.k_data[r] = gots[r]->kc->ptr;
            seqs.k_scales[r] = gots[r]->ks->ptr;
            seqs.v_data[r] = gots[r]->vc->ptr;
            seqs.v_scales[r] = gots[r]->vs->ptr;
            seqs.pfx_len[r] = pfxs[r];
        }
        p::q4_kv_store_seqs_metal(dk.as(), dv.as(), seqs, d_at.as<long long>(), kKvElems, nullptr);

        ok &= check_q8_eq(snap_q8(got0), snap_q8(ref0), "q4_kv_store_seqs mixed seq0(pfx=0,pos=63)");
        ok &= check_q8_eq(snap_q8(got1), s1_before, "q4_kv_store_seqs mixed seq1(pfx=64,pos=63 skip)");
        ok &= check_q8_eq(snap_q8(got2), snap_q8(ref2), "q4_kv_store_seqs mixed seq2(pfx=64,pos=64->0)");
        ok &= check_q8_eq(snap_q8(got3), snap_q8(ref3), "q4_kv_store_seqs mixed seq3(pfx=64,pos=66->2)");
    }

    return ok;
}

bool test_idx_store_pool(std::mt19937& rng, bool idx_fp16) {
    bool ok = true;
    constexpr int kTotalRows = 224;                        // > kIdxRawRing(128) - 4 to hit large path cleanly
    constexpr int kTotalBlocks = kTotalRows / kIdxBlock;   // 56
    constexpr int kSfxBlocks = kTotalBlocks - kPfxBlocks;  // 40
    const size_t idx_elem_b = idx_fp16 ? 2ULL : 4ULL;

    const auto kraw_all = rand_floats(size_t(kTotalRows) * kIdxDim, rng);
    const auto w_norm = rand_floats(kIdxDim, rng, 0.5f, 1.5f);
    Buffer d_kraw(kraw_all), d_wn(w_norm);

    // Build contiguous reference pool [0..56) in one shot (pos=0, rows=224).
    std::vector<float> zero_ring(size_t(kIdxRawRing) * kIdxDim, 0.0f);
    Buffer ref_ring(zero_ring);
    auto ref_pool = make_idx_buf_fill(size_t(kTotalBlocks) * kIdxDim, -99.0f, idx_fp16);
    dispatch_idx_store_pool(d_kraw.as(), d_wn.as(), ref_ring.as(), *ref_pool, idx_fp16,
                            0, 0, kTotalRows, nullptr);
    const size_t pfx_bytes = size_t(kPfxBlocks) * kIdxDim * idx_elem_b;
    Buffer pfx_pool(pfx_bytes);
    const auto pfx_init = ref_pool->read<uint8_t>(pfx_bytes);
    pfx_pool.put(pfx_init.data(), pfx_init.size());
    const auto pfx_snap_before = pfx_pool.read<uint8_t>(pfx_bytes);

    // 3a) Small path with host pos=64, rows=8 (writes sfx[0..1] == contig[16..17]).
    {
        Buffer sfx_ring(zero_ring);
        auto sfx_pool = make_idx_buf_fill(size_t(kSfxBlocks) * kIdxDim, -77.0f, idx_fp16);
        dispatch_idx_store_pool(d_kraw.as() + size_t(kPfxLen) * kIdxDim, d_wn.as(), sfx_ring.as(), *sfx_pool, idx_fp16,
                                kPfxLen, kPfxLen, 8, nullptr, nullptr, kPfxBlocks);
        ok &= check_idx_slice_eq(*sfx_pool, kSfxBlocks, 0, *ref_pool, kTotalBlocks, kPfxBlocks, 2, kIdxDim,
                                 idx_fp16, "q4_idx_store_pool small(pos=64,rows=8,pfx_blocks=16)");
    }

    // 3b) Small path with device at=63, rows=5 (row 63 skipped, ring[63&127] untouched, 64..67 -> sfx[0]).
    {
        std::vector<float> sent_ring(size_t(kIdxRawRing) * kIdxDim, -123.0f);
        Buffer sfx_ring(sent_ring);
        auto sfx_pool = make_idx_buf_fill(size_t(kSfxBlocks) * kIdxDim, -77.0f, idx_fp16);
        const long long h_at[2] = {63, 63};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        dispatch_idx_store_pool(d_kraw.as() + size_t(63) * kIdxDim, d_wn.as(), sfx_ring.as(), *sfx_pool, idx_fp16,
                                0, 0, 5, nullptr, d_at.as<long long>(), kPfxBlocks);
        const auto got_ring = sfx_ring.read<float>(size_t(kIdxRawRing) * kIdxDim);
        bool skip_ok = true;
        for (int d = 0; d < kIdxDim; ++d) {
            if (got_ring[size_t(63 & (kIdxRawRing - 1)) * kIdxDim + size_t(d)] != -123.0f) skip_ok = false;
        }
        std::printf("[%s] q4_idx_store_pool small(at=63) skipped row 63 ring write\n", skip_ok ? "PASS" : "FAIL");
        ok &= skip_ok;
        ok &= check_idx_slice_eq(*sfx_pool, kSfxBlocks, 0, *ref_pool, kTotalBlocks, kPfxBlocks, 1, kIdxDim,
                                 idx_fp16, "q4_idx_store_pool small(at=63,rows=5,pfx_blocks=16)");
    }

    // 3c) Large path (rows=160 > kIdxRawRing(128)-4): pos=64, pfx_blocks=16 -> writes all 40 sfx blocks.
    {
        Buffer sfx_ring(zero_ring);
        auto sfx_pool = make_idx_buf_fill(size_t(kSfxBlocks) * kIdxDim, -77.0f, idx_fp16);
        dispatch_idx_store_pool(d_kraw.as() + size_t(kPfxLen) * kIdxDim, d_wn.as(), sfx_ring.as(), *sfx_pool, idx_fp16,
                                kPfxLen, kPfxLen, kTotalRows - kPfxLen, nullptr, nullptr, kPfxBlocks);
        ok &= check_idx_slice_eq(*sfx_pool, kSfxBlocks, 0, *ref_pool, kTotalBlocks, kPfxBlocks, kSfxBlocks, kIdxDim,
                                 idx_fp16, "q4_idx_store_pool large(pos=64,rows=160,pfx_blocks=16)");
    }

    // 3d) Host guard: pos < pfx_len with at == nullptr must throw std::logic_error.
    {
        bool threw = false;
        try {
            Buffer sfx_ring(zero_ring), sfx_pool(size_t(kSfxBlocks) * kIdxDim * idx_elem_b);
            dispatch_idx_store_pool(d_kraw.as(), d_wn.as(), sfx_ring.as(), sfx_pool, idx_fp16,
                                    63, 63, 1, nullptr, nullptr, kPfxBlocks);
        } catch (const std::logic_error&) {
            threw = true;
        }
        std::printf("[%s] q4_idx_store_pool throws std::logic_error on pos=63 < pfx_len=64\n", threw ? "PASS" : "FAIL");
        ok &= threw;
    }

    // 3e) q4_idx_store_pool_seqs[_f16] mixed batch:
    //     rows 0..3: pfx_blocks=0 at pos 64..67;
    //     rows 4..7: pfx_blocks=16 at pos 64..67;
    //     row  8:    pfx_blocks=16 at pos 63 (must be skipped, ring & pool untouched).
    {
        std::vector<float> init_r(size_t(kIdxRawRing) * kIdxDim, -33.0f);
        Buffer r0(init_r), r1(init_r), r2(init_r);
        auto p0 = make_idx_buf_fill(size_t(kTotalBlocks) * kIdxDim, -55.0f, idx_fp16);
        auto p1 = make_idx_buf_fill(size_t(kSfxBlocks) * kIdxDim, -55.0f, idx_fp16);
        auto p2 = make_idx_buf_fill(size_t(kSfxBlocks) * kIdxDim, -55.0f, idx_fp16);
        std::vector<float> kraw_seq(size_t(9) * kIdxDim);
        std::memcpy(kraw_seq.data(), kraw_all.data() + size_t(kPfxLen) * kIdxDim, size_t(4) * kIdxDim * 4ULL);
        std::memcpy(kraw_seq.data() + size_t(4) * kIdxDim, kraw_all.data() + size_t(kPfxLen) * kIdxDim,
                    size_t(4) * kIdxDim * 4ULL);
        std::memcpy(kraw_seq.data() + size_t(8) * kIdxDim, kraw_all.data() + size_t(63) * kIdxDim,
                    size_t(1) * kIdxDim * 4ULL);
        Buffer d_kp(kraw_seq);

        long long h_at[18]{};
        for (int i = 0; i < 4; ++i) {
            h_at[2 * i] = kPfxLen + i;
            h_at[2 * i + 1] = kPfxLen + i;
            h_at[2 * (4 + i)] = kPfxLen + i;
            h_at[2 * (4 + i) + 1] = kPfxLen + i;
        }
        h_at[2 * 8] = 63;
        h_at[2 * 8 + 1] = 63;
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));

        int32_t pb[9] = {0, 0, 0, 0, kPfxBlocks, kPfxBlocks, kPfxBlocks, kPfxBlocks, kPfxBlocks};
        if (idx_fp16) {
            p::Q4IdxSeqsF16 seqs{};
            for (int i = 0; i < 4; ++i) {
                seqs.raw_ring[i] = r0.as();
                seqs.pool[i] = p0->as<uint16_t>();
                seqs.raw_ring[4 + i] = r1.as();
                seqs.pool[4 + i] = p1->as<uint16_t>();
            }
            seqs.raw_ring[8] = r2.as();
            seqs.pool[8] = p2->as<uint16_t>();
            p::q4_idx_store_pool_seqs_f16(d_kp.as(), d_wn.as(), seqs, d_at.as<long long>(),
                                          kIdxDim, kIdxBlock, kNRot, kThetaScale, kSections, 9, kEps, nullptr, pb);
        } else {
            p::Q4IdxSeqs seqs{};
            for (int i = 0; i < 4; ++i) {
                seqs.raw_ring[i] = r0.as();
                seqs.pool[i] = p0->as<float>();
                seqs.raw_ring[4 + i] = r1.as();
                seqs.pool[4 + i] = p1->as<float>();
            }
            seqs.raw_ring[8] = r2.as();
            seqs.pool[8] = p2->as<float>();
            p::q4_idx_store_pool_seqs(d_kp.as(), d_wn.as(), seqs, d_at.as<long long>(),
                                      kIdxDim, kIdxBlock, kNRot, kThetaScale, kSections, 9, kEps, nullptr, pb);
        }
        const std::string tag = idx_fp16 ? " [f16idx]" : " [f32idx]";
        ok &= check_idx_slice_eq(*p0, kTotalBlocks, kPfxBlocks, *ref_pool, kTotalBlocks, kPfxBlocks, 1, kIdxDim,
                                 idx_fp16, ("q4_idx_store_pool_seqs seq0(pfx=0)" + tag).c_str());
        ok &= check_idx_slice_eq(*p1, kSfxBlocks, 0, *ref_pool, kTotalBlocks, kPfxBlocks, 1, kIdxDim,
                                 idx_fp16, ("q4_idx_store_pool_seqs seq1(pfx=16)" + tag).c_str());
        ok &= check_f32(r2.read<float>(init_r.size()), init_r,
                        ("q4_idx_store_pool_seqs seq2(pfx=16,pos=63 skip ring)" + tag).c_str());
        ok &= check_idx_fill_eq(*p2, size_t(kSfxBlocks) * kIdxDim, -55.0f, idx_fp16,
                                ("q4_idx_store_pool_seqs seq2(pfx=16,pos=63 skip pool)" + tag).c_str());
    }

    // Read-only guarantee on pfx_pool.
    const auto pfx_snap_after = pfx_pool.read<uint8_t>(pfx_bytes);
    ok &= check_bytes(pfx_snap_after, pfx_snap_before, "pfx_idx_pool read-only after store tests");
    return ok;
}

bool test_idx_commit_seqs_path(std::mt19937& rng, bool idx_fp16) {
    bool ok = true;
    constexpr int kLayers = 2;
    constexpr int kSfxBlocks = 6;
    constexpr int kTotalBlocks = kPfxBlocks + kSfxBlocks;
    constexpr int kKeep = 6;
    constexpr int kSrcRows = 8;
    constexpr int64_t kPos0 = kPfxLen + 2;   // 66: completes block 16 (sfx 0) at pos 67, writes 68..71 -> block 17 (sfx 1)
    constexpr int64_t kTurn0 = kPos0;
    const int8_t path_idx[kKeep] = {0, 1, 3, 4, 6, 7};
    uint64_t path_packed = 0;
    for (int i = 0; i < kKeep; ++i) path_packed |= uint64_t(uint8_t(path_idx[i])) << (8 * i);

    const auto w_norm = rand_floats(kIdxDim, rng, 0.5f, 1.5f);
    Buffer d_wn(w_norm);

    std::vector<std::unique_ptr<Buffer>> kraw_bufs, ring_ref_bufs, ring_got_bufs, pool_ref_bufs, pool_got_bufs;
    std::vector<p::Q4QsaCommitSeqPathItem> h_items;
    h_items.reserve(kLayers * 2);

    for (int l = 0; l < kLayers; ++l) {
        for (int s = 0; s < 2; ++s) {
            const int32_t pb = (s == 0) ? 0 : kPfxBlocks;
            const int n_blks = (s == 0) ? kTotalBlocks : kSfxBlocks;
            const auto kraw_src = rand_floats(size_t(kSrcRows) * kIdxDim, rng);
            const auto ring_init = rand_floats(size_t(kIdxRawRing) * kIdxDim, rng);
            kraw_bufs.push_back(std::make_unique<Buffer>(kraw_src));
            ring_ref_bufs.push_back(std::make_unique<Buffer>(ring_init));
            ring_got_bufs.push_back(std::make_unique<Buffer>(ring_init));
            pool_ref_bufs.push_back(make_idx_buf_fill(size_t(n_blks) * kIdxDim, -77.0f, idx_fp16));
            pool_got_bufs.push_back(make_idx_buf_fill(size_t(n_blks) * kIdxDim, -77.0f, idx_fp16));

            std::vector<float> kraw_keep(size_t(kKeep) * kIdxDim);
            for (int k = 0; k < kKeep; ++k) {
                std::memcpy(kraw_keep.data() + size_t(k) * kIdxDim,
                            kraw_src.data() + size_t(path_idx[k]) * kIdxDim,
                            size_t(kIdxDim) * 4ULL);
            }
            Buffer d_keep(kraw_keep);
            dispatch_idx_store_pool(d_keep.as(), d_wn.as(), ring_ref_bufs.back()->as(), *pool_ref_bufs.back(), idx_fp16,
                                    kPos0, kTurn0, kKeep, nullptr, nullptr, pb);

            p::Q4QsaCommitSeqPathItem item{};
            item.kraw_src = kraw_bufs.back()->as();
            item.w_k_norm = d_wn.as();
            item.idx_raw_ring = ring_got_bufs.back()->as();
            item.idx_pool = pool_got_bufs.back()->ptr;
            item.pos0 = kPos0;
            item.turn0 = kTurn0;
            item.path_packed = path_packed;
            item.idx_block = kIdxBlock;
            item.pfx_blocks = pb;
            item.n_keep = kKeep;
            h_items.push_back(item);
        }
    }

    p::q4_qsa_idx_commit_seqs_path(h_items.data(), int(h_items.size()),
                                   kIdxDim, kNRot, kThetaScale, kSections, kEps, nullptr, idx_fp16);

    for (size_t idx = 0; idx < h_items.size(); ++idx) {
        const int pb = h_items[idx].pfx_blocks;
        const int n_blks = (pb == 0) ? kTotalBlocks : kSfxBlocks;
        const std::string lbl = "q4_qsa_idx_commit_seqs_path item" + std::to_string(idx) +
                                (pb ? "(pfx=16)" : "(pfx=0)") + (idx_fp16 ? " [f16idx]" : " [f32idx]");
        ok &= check_idx_slice_eq(*pool_got_bufs[idx], size_t(n_blks), 0,
                                 *pool_ref_bufs[idx], size_t(n_blks), 0,
                                 size_t(n_blks), kIdxDim, idx_fp16, lbl.c_str());
        ok &= check_f32(ring_got_bufs[idx]->read<float>(size_t(kIdxRawRing) * kIdxDim),
                        ring_ref_bufs[idx]->read<float>(size_t(kIdxRawRing) * kIdxDim),
                        (lbl + " ring").c_str(), true);
    }
    return ok;
}

bool test_kv_compact_2seg(std::mt19937& rng) {
    bool ok = true;
    constexpr int kLayers = 2;
    constexpr int kSfxRows = 16;
    constexpr int kTotalRows = kPfxLen + kSfxRows;
    constexpr int kKeep = 4;
    const int64_t pos0 = kPfxLen + 2;   // logical 66..73 -> suffix 2..9
    p::Q4CommitPath path{};
    path.idx[0] = 0;
    path.idx[1] = 2;
    path.idx[2] = 4;
    path.idx[3] = 7;

    std::vector<std::unique_ptr<Q8Pool>> ref_pools, sfx_pools;
    std::vector<p::Q4KvCompactLayer> h_ref(kLayers), h_sfx(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const auto k_all = rand_floats(size_t(kTotalRows) * kKvElems, rng, -1.2f, 1.2f);
        const auto v_all = rand_floats(size_t(kTotalRows) * kKvElems, rng, -1.2f, 1.2f);
        auto rp = std::make_unique<Q8Pool>(kTotalRows);
        fill_q8_from_host(k_all, v_all, kTotalRows, *rp, nullptr);
        const auto snap = snap_q8(*rp);
        auto sp = std::make_unique<Q8Pool>(slice_q8(snap, kPfxLen, kSfxRows));

        h_ref[size_t(l)] = {rp->kc->ptr, rp->vc->ptr, rp->ks->ptr, rp->vs->ptr, nullptr, nullptr};
        h_sfx[size_t(l)] = {sp->kc->ptr, sp->vc->ptr, sp->ks->ptr, sp->vs->ptr, nullptr, nullptr};
        ref_pools.push_back(std::move(rp));
        sfx_pools.push_back(std::move(sp));
    }

    Buffer d_ref(sizeof(p::Q4KvCompactLayer) * kLayers), d_sfx(sizeof(p::Q4KvCompactLayer) * kLayers);
    d_ref.put(h_ref.data(), sizeof(p::Q4KvCompactLayer) * kLayers);
    d_sfx.put(h_sfx.data(), sizeof(p::Q4KvCompactLayer) * kLayers);

    p::q4_kv_compact_all_layers(d_ref.as<p::Q4KvCompactLayer>(), kLayers, /*kv_mode=*/1,
                                kNKv, kDim, kKvElems, pos0, kKeep, path, nullptr, /*pfx_len=*/0);
    p::q4_kv_compact_all_layers(d_sfx.as<p::Q4KvCompactLayer>(), kLayers, /*kv_mode=*/1,
                                kNKv, kDim, kKvElems, pos0, kKeep, path, nullptr, /*pfx_len=*/kPfxLen);

    for (int l = 0; l < kLayers; ++l) {
        const auto rsnap = snap_q8(*ref_pools[size_t(l)]);
        const auto ssnap = snap_q8(*sfx_pools[size_t(l)]);
        // Compare suffix rows [0..kSfxRows) against ref rows [kPfxLen..kTotalRows).
        Q8Snapshot rslice;
        rslice.kc.assign(rsnap.kc.begin() + ptrdiff_t(kPfxLen * kKvElems), rsnap.kc.end());
        rslice.vc.assign(rsnap.vc.begin() + ptrdiff_t(kPfxLen * kKvElems), rsnap.vc.end());
        rslice.ks.assign(rsnap.ks.begin() + ptrdiff_t(kPfxLen * kKvScales), rsnap.ks.end());
        rslice.vs.assign(rsnap.vs.begin() + ptrdiff_t(kPfxLen * kKvScales), rsnap.vs.end());
        ok &= check_q8_eq(ssnap, rslice, ("q4_kv_compact_all_layers(2seg) layer" + std::to_string(l)).c_str());
    }
    return ok;
}

bool test_qsa_score(std::mt19937& rng, bool idx_fp16) {
    bool ok = true;
    constexpr int kMaxBlocks = 512;
    constexpr int kSfxBlocks = kMaxBlocks - kPfxBlocks;
    const size_t idx_elem_b = idx_fp16 ? 2ULL : 4ULL;

    const auto contig_h = rand_floats(size_t(kMaxBlocks) * kIdxDim, rng, -2.0f, 2.0f);
    const auto pfx_h = slice_f32(contig_h, 0, kPfxBlocks, kIdxDim);
    const auto sfx_h = slice_f32(contig_h, kPfxBlocks, kSfxBlocks, kIdxDim);
    auto d_contig = make_idx_buf_from_f32(contig_h, idx_fp16);
    auto d_pfx = make_idx_buf_from_f32(pfx_h, idx_fp16);
    auto d_sfx = make_idx_buf_from_f32(sfx_h, idx_fp16);
    const auto pfx_before = d_pfx->read<uint8_t>(pfx_h.size() * idx_elem_b);

    p::QsaKv2Seg seg_pfx{};
    seg_pfx.idx_pool = d_pfx->ptr;
    seg_pfx.pfx_len = kPfxLen;
    seg_pfx.pfx_blocks = kPfxBlocks;
    p::QsaKv2Seg seg_zero{};

    auto run_case = [&](int rows, int max_blocks, int64_t pos, const char* mpp_val, const char* label) {
        ScopedEnv env("STRATA_METAL_QSA_MPP", mpp_val);
        const auto q_h = rand_floats(size_t(rows) * kIdxHeads * kIdxDim, rng, -1.5f, 1.5f);
        Buffer dq(q_h);
        const size_t n_sc = size_t(rows) * size_t(max_blocks);
        Buffer s_ref(n_sc * 4ULL), s_z(n_sc * 4ULL), s_2(n_sc * 4ULL);

        dispatch_qsa_score(dq.as(), *d_contig, idx_fp16, s_ref.as(), max_blocks, max_blocks,
                           pos, rows, nullptr, nullptr, nullptr);
        dispatch_qsa_score(dq.as(), *d_contig, idx_fp16, s_z.as(), max_blocks, max_blocks,
                           pos, rows, nullptr, nullptr, &seg_zero);
        dispatch_qsa_score(dq.as(), *d_sfx, idx_fp16, s_2.as(), max_blocks, max_blocks,
                           pos, rows, nullptr, nullptr, &seg_pfx);

        const auto ref = s_ref.read<float>(n_sc);
        if (idx_fp16) {
            std::vector<float> cpu_ref(n_sc, -std::numeric_limits<float>::infinity());
            const float inv_sqrt_d = 1.0f / std::sqrt(float(kIdxDim));
            for (int t = 0; t < rows; ++t) {
                const int64_t nv = (pos + int64_t(t) + 1) / kIdxBlock;
                for (int b = 0; b < max_blocks && int64_t(b) < nv; ++b) {
                    double tot = 0.0;
                    for (int h = 0; h < kIdxHeads; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < kIdxDim; ++d) {
                            dot += double(q_h[(size_t(t) * kIdxHeads + size_t(h)) * kIdxDim + size_t(d)]) *
                                   double(contig_h[size_t(b) * kIdxDim + size_t(d)]);
                        }
                        if (dot > 0.0) tot += dot;
                    }
                    cpu_ref[size_t(t) * size_t(max_blocks) + size_t(b)] = float(tot) * inv_sqrt_d;
                }
            }
            int bad = 0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < n_sc; ++i) {
                if (std::isinf(cpu_ref[i]) && cpu_ref[i] < 0.0f) {
                    if (!(std::isinf(ref[i]) && ref[i] < 0.0f)) ++bad;
                    continue;
                }
                if (!std::isfinite(ref[i])) {
                    ++bad;
                    continue;
                }
                const float d = std::abs(ref[i] - cpu_ref[i]);
                max_abs = std::max(max_abs, d);
                if (d > 2e-2f * (1.0f + std::abs(cpu_ref[i]))) ++bad;
            }
            const bool cpu_ok = (bad == 0);
            std::printf("[%s] %s [f16idx vs cpu_f32]: max_abs=%g bad=%d\n",
                        cpu_ok ? "PASS" : "FAIL", label, max_abs, bad);
            ok &= cpu_ok;
        }
        ok &= check_f32(s_z.read<float>(n_sc), ref, (std::string(label) + " [pfx=0]").c_str(), true, true);
        ok &= check_f32(s_2.read<float>(n_sc), ref, (std::string(label) + " [2seg]").c_str(), true, true);
    };

    run_case(64, 512, 60, "1", "q4_qsa_score mpp_64x64 pos=60");
    run_case(64, 512, 2000, "1", "q4_qsa_score mpp_64x64 pos=2000");
    run_case(32, 512, 60, "1", "q4_qsa_score mpp_32x64 pos=60");
    run_case(8, 512, 62, "1", "q4_qsa_score mpp_16x64 pos=62");
    run_case(8, 64, 62, "1", "q4_qsa_score mpp_16x32 pos=62");
    run_case(8, 512, 62, "0", "q4_qsa_score batch_mma pos=62");
    run_case(1, 512, 63, "1", "q4_qsa_score scalar pos=63");
    run_case(1, 512, 64, "1", "q4_qsa_score scalar pos=64");
    run_case(1, 512, 2000, "1", "q4_qsa_score scalar pos=2000");

    // Mixed batch seqs score: seq 0 pfx=0, seq 1,2,3 shared pfx=16 with distinct sfx pools.
    {
        constexpr int kRows = 4;
        const auto c1 = rand_floats(size_t(kMaxBlocks) * kIdxDim, rng, -2.0f, 2.0f);
        auto c2 = c1, c3 = c1;
        for (size_t i = size_t(kPfxBlocks) * kIdxDim; i < c2.size(); ++i) {
            c2[i] = c1[i] * 0.7f + 0.3f;
            c3[i] = -c1[i] * 0.9f + 0.1f;
        }
        auto dc1 = make_idx_buf_from_f32(c1, idx_fp16);
        auto dc2 = make_idx_buf_from_f32(c2, idx_fp16);
        auto dc3 = make_idx_buf_from_f32(c3, idx_fp16);
        auto dp = make_idx_buf_from_f32(slice_f32(c1, 0, kPfxBlocks, kIdxDim), idx_fp16);
        auto ds1 = make_idx_buf_from_f32(slice_f32(c1, kPfxBlocks, kSfxBlocks, kIdxDim), idx_fp16);
        auto ds2 = make_idx_buf_from_f32(slice_f32(c2, kPfxBlocks, kSfxBlocks, kIdxDim), idx_fp16);
        auto ds3 = make_idx_buf_from_f32(slice_f32(c3, kPfxBlocks, kSfxBlocks, kIdxDim), idx_fp16);
        const auto dp_before = dp->read<uint8_t>(size_t(kPfxBlocks) * kIdxDim * idx_elem_b);

        const auto q_h = rand_floats(size_t(kRows) * kIdxHeads * kIdxDim, rng, -1.5f, 1.5f);
        Buffer dq(q_h);
        const long long h_at[8] = {65, 0, 63, 0, 67, 0, 2000, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));

        const int32_t pb[4] = {0, kPfxBlocks, kPfxBlocks, kPfxBlocks};
        const int32_t mb[4] = {kMaxBlocks, kMaxBlocks, kMaxBlocks, kMaxBlocks};
        const size_t n_sc = size_t(kRows) * size_t(kMaxBlocks);
        Buffer out_ref(n_sc * 4ULL), out_2(n_sc * 4ULL);

        if (idx_fp16) {
            const uint16_t* contigs[4] = {d_contig->as<uint16_t>(), dc1->as<uint16_t>(), dc2->as<uint16_t>(), dc3->as<uint16_t>()};
            const uint16_t* sfxs[4] = {d_contig->as<uint16_t>(), ds1->as<uint16_t>(), ds2->as<uint16_t>(), ds3->as<uint16_t>()};
            const uint16_t* pfxs[4] = {nullptr, dp->as<uint16_t>(), dp->as<uint16_t>(), dp->as<uint16_t>()};
            p::q4_qsa_score_seqs_metal_f16(dq.as(), contigs, out_ref.as(), kMaxBlocks, kMaxBlocks,
                                           kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>(), kRows, nullptr,
                                           nullptr, nullptr, mb);
            p::q4_qsa_score_seqs_metal_f16(dq.as(), sfxs, out_2.as(), kMaxBlocks, kMaxBlocks,
                                           kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>(), kRows, nullptr,
                                           pfxs, pb, mb);
        } else {
            const float* contigs[4] = {d_contig->as<float>(), dc1->as<float>(), dc2->as<float>(), dc3->as<float>()};
            const float* sfxs[4] = {d_contig->as<float>(), ds1->as<float>(), ds2->as<float>(), ds3->as<float>()};
            const float* pfxs[4] = {nullptr, dp->as<float>(), dp->as<float>(), dp->as<float>()};
            p::q4_qsa_score_seqs_metal(dq.as(), contigs, out_ref.as(), kMaxBlocks, kMaxBlocks,
                                       kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>(), kRows, nullptr,
                                       nullptr, nullptr, mb);
            p::q4_qsa_score_seqs_metal(dq.as(), sfxs, out_2.as(), kMaxBlocks, kMaxBlocks,
                                       kIdxHeads, kIdxDim, kIdxBlock, d_at.as<long long>(), kRows, nullptr,
                                       pfxs, pb, mb);
        }
        ok &= check_f32(out_2.read<float>(n_sc), out_ref.read<float>(n_sc),
                        "q4_qsa_score_seqs mixed(seq0 pfx=0, seq1..3 shared pfx=16)", true, true);
        ok &= check_bytes(dp->read<uint8_t>(dp_before.size()), dp_before, "q4_qsa_score_seqs pfx read-only");
    }

    ok &= check_bytes(d_pfx->read<uint8_t>(pfx_before.size()), pfx_before, "q4_qsa_score pfx read-only");
    return ok;
}

bool test_qsa_attend(std::mt19937& rng) {
    bool ok = true;
    constexpr int kCells = 128;
    constexpr int kSfxCells = kCells - kPfxLen;
    constexpr int kSelCap = 128;
    const float scale = 1.0f / std::sqrt(float(kDim));

    // Build contiguous Q8 pool [0..128) and exact split pfx [0..64), sfx [64..128).
    const auto k_all = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
    const auto v_all = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
    Q8Pool contig(kCells);
    fill_q8_from_host(k_all, v_all, kCells, contig, nullptr);
    const auto contig_snap = snap_q8(contig);
    Q8Pool pfx_pool = slice_q8(contig_snap, 0, kPfxLen);
    Q8Pool sfx_pool = slice_q8(contig_snap, kPfxLen, kSfxCells);
    const auto pfx_before = snap_q8(pfx_pool);

    p::QsaKv2Seg seg_pfx{};
    seg_pfx.k = pfx_pool.kpfx();
    seg_pfx.v = pfx_pool.vpfx();
    seg_pfx.pfx_len = kPfxLen;
    p::QsaKv2Seg seg_zero{};

    auto make_boundary_sel = [&](int rows, bool unsorted) -> std::pair<std::vector<int32_t>, std::vector<int32_t>> {
        std::vector<int32_t> ids(size_t(rows) * kSelCap, 0);
        std::vector<int32_t> cnt(size_t(rows), 0);
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> row_ids;
            if (!unsorted) {
                for (int j = 0; j < 32; ++j) row_ids.push_back(j * 2);
                for (int j = 63; j <= 68; ++j) row_ids.push_back(j);
                for (int j = 70 + (r % 2); j < kCells && int(row_ids.size()) < kSelCap; ++j) {
                    if (((j + r) % 2) == 0 || j == 127) row_ids.push_back(j);
                }
            } else {
                row_ids = {65, 63, 64, 62, 66, 0, 64, 127, 63, 15, 67, 63, 62, 99, 64, 1};
            }
            cnt[size_t(r)] = int32_t(row_ids.size());
            for (size_t j = 0; j < row_ids.size(); ++j) ids[size_t(r) * kSelCap + j] = row_ids[j];
        }
        return {ids, cnt};
    };

    const size_t part_floats = 32ULL * kNHead * 8ULL * (kDim + 2);
    Buffer d_part(part_floats * 4ULL);

    auto run_attend_case = [&](int rows, bool use_part, bool unsorted, const char* mpp_val, const char* label) {
        ScopedEnv env("STRATA_METAL_QSA_MPP", mpp_val);
        const auto q_h = rand_floats(size_t(rows) * kNHead * kDim, rng, -1.0f, 1.0f);
        auto [ids_h, cnt_h] = make_boundary_sel(rows, unsorted);
        Buffer dq(q_h), d_ids(ids_h.size() * 4ULL), d_cnt(cnt_h.size() * 4ULL);
        d_ids.put(ids_h.data(), ids_h.size() * 4ULL);
        d_cnt.put(cnt_h.data(), cnt_h.size() * 4ULL);

        const size_t out_n = size_t(rows) * kNHead * kDim;
        Buffer o_ref(out_n * 4ULL), o_z(out_n * 4ULL), o_2(out_n * 4ULL);
        float* pb = use_part ? d_part.as() : nullptr;
        const size_t pf = use_part ? part_floats : 0ULL;

        p::q4_qsa_attend(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_ref.as(), pb, pf, kDim, kNHead, kNKv, rows, scale, 0, nullptr, nullptr);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_z.as(), pb, pf, kDim, kNHead, kNKv, rows, scale, 0, nullptr, &seg_zero);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, sfx_pool.kq8(), sfx_pool.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_2.as(), pb, pf, kDim, kNHead, kNKv, rows, scale, 0, nullptr, &seg_pfx);

        const auto ref = o_ref.read<float>(out_n);
        ok &= check_f32(o_z.read<float>(out_n), ref, (std::string(label) + " [pfx=0]").c_str(), true);
        ok &= check_f32(o_2.read<float>(out_n), ref, (std::string(label) + " [2seg]").c_str(), true);
    };

    run_attend_case(24, true,  false, "1", "q4_qsa_attend union_mpp_q8 r=24");
    run_attend_case(24, true,  true,  "1", "q4_qsa_attend union_mpp_q8 r=24(unsorted)");
    run_attend_case(8,  true,  false, "1", "q4_qsa_attend union_mpp_q8 r=8");
    run_attend_case(8,  true,  true,  "1", "q4_qsa_attend union_mpp_q8 r=8(unsorted)");
    run_attend_case(24, false, false, "0", "q4_qsa_attend batch_mma_q8_8 r=24");
    run_attend_case(8,  true,  false, "0", "q4_qsa_attend split_q8_8 r=8");

    // Gated Q8_1 wrapper with 2seg (rows=8).
    {
        ScopedEnv env("STRATA_METAL_QSA_MPP", "0");
        p::set_qsa_merge_gate_q8_for_test(1);
        constexpr int kRows = 8;
        const auto q_h = rand_floats(size_t(kRows) * kNHead * kDim, rng, -1.0f, 1.0f);
        const auto qg_h = rand_floats(size_t(kRows) * kNHead * 2 * kDim, rng, -1.5f, 1.5f);
        auto [ids_h, cnt_h] = make_boundary_sel(kRows, false);
        Buffer dq(q_h), dqg(qg_h), d_ids(ids_h.size() * 4ULL), d_cnt(cnt_h.size() * 4ULL);
        d_ids.put(ids_h.data(), ids_h.size() * 4ULL);
        d_cnt.put(cnt_h.data(), cnt_h.size() * 4ULL);

        const size_t out_n = size_t(kRows) * kNHead * kDim;
        const size_t q8_b = size_t(kRows) * size_t((kNHead * kDim) / 32) * 36ULL;
        Buffer f_ref(out_n * 4ULL), f_2(out_n * 4ULL), q8_ref(q8_b), q8_2(q8_b);
        const bool ok_qr = p::q4_qsa_attend_gated_try(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                                                      d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                                                      f_ref.as(), dqg.as(), q8_ref.ptr, d_part.as(), part_floats,
                                                      kDim, kNHead, kNKv, kRows, scale, 0, nullptr, nullptr);
        const bool ok_q2 = p::q4_qsa_attend_gated_try(dq.as(), nullptr, nullptr, sfx_pool.kq8(), sfx_pool.vq8(),
                                                      d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                                                      f_2.as(), dqg.as(), q8_2.ptr, d_part.as(), part_floats,
                                                      kDim, kNHead, kNKv, kRows, scale, 0, nullptr, &seg_pfx);
        ok &= ok_qr && ok_q2;
        if (ok_qr && ok_q2) {
            ok &= check_f32(f_2.read<float>(out_n), f_ref.read<float>(out_n),
                            "q4_qsa_attend_gated_try f32 [2seg]", true);
            ok &= check_bytes(q8_2.read<uint8_t>(q8_b), q8_ref.read<uint8_t>(q8_b),
                              "q4_qsa_attend_gated_try q8 [2seg]");
        }
        p::set_qsa_merge_gate_q8_for_test(-1);
    }

    // Ring wrap test (ring=16, pfx_len=64, sfx rows 0..15 hold logical 64..79; 80->0, 81->1).
    {
        constexpr int kRing = 16;
        Q8Pool ring_sfx(kRing);
        ring_sfx.kc->put(contig_snap.kc.data() + size_t(64) * kKvElems, size_t(kRing) * kKvElems);
        ring_sfx.vc->put(contig_snap.vc.data() + size_t(64) * kKvElems, size_t(kRing) * kKvElems);
        ring_sfx.ks->put(contig_snap.ks.data() + size_t(64) * kKvScales, size_t(kRing) * kKvScales * 2ULL);
        ring_sfx.vs->put(contig_snap.vs.data() + size_t(64) * kKvScales, size_t(kRing) * kKvScales * 2ULL);
        ring_sfx.kc->put(contig_snap.kc.data() + size_t(80) * kKvElems, size_t(2) * kKvElems);
        ring_sfx.vc->put(contig_snap.vc.data() + size_t(80) * kKvElems, size_t(2) * kKvElems);
        ring_sfx.ks->put(contig_snap.ks.data() + size_t(80) * kKvScales, size_t(2) * kKvScales * 2ULL);
        ring_sfx.vs->put(contig_snap.vs.data() + size_t(80) * kKvScales, size_t(2) * kKvScales * 2ULL);

        std::vector<int32_t> sel_ring = {0, 15, 62, 63, 66, 67, 79, 80, 81};
        constexpr int kRows = 4;
        std::vector<int32_t> ids_h(size_t(kRows) * kSelCap, 0);
        std::vector<int32_t> cnt_h(size_t(kRows), int32_t(sel_ring.size()));
        for (int r = 0; r < kRows; ++r) {
            std::copy(sel_ring.begin(), sel_ring.end(), ids_h.begin() + r * kSelCap);
        }
        const auto q_h = rand_floats(size_t(kRows) * kNHead * kDim, rng, -1.0f, 1.0f);
        Buffer dq(q_h), d_ids(ids_h.size() * 4ULL), d_cnt(cnt_h.size() * 4ULL);
        d_ids.put(ids_h.data(), ids_h.size() * 4ULL);
        d_cnt.put(cnt_h.data(), cnt_h.size() * 4ULL);

        const size_t out_n = size_t(kRows) * kNHead * kDim;
        Buffer o_ref(out_n * 4ULL), o_split(out_n * 4ULL), o_mma(out_n * 4ULL), o_mpp(out_n * 4ULL);

        ScopedEnv env_off("STRATA_METAL_QSA_MPP", "0");
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_ref.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, nullptr, nullptr);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, ring_sfx.kq8(), ring_sfx.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_split.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, kRing, nullptr, &seg_pfx);
        ok &= check_f32(o_split.read<float>(out_n), o_ref.read<float>(out_n), "q4_qsa_attend split_q8_8 [2seg+ring=16]", true);

        p::q4_qsa_attend(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_ref.as(), nullptr, 0, kDim, kNHead, kNKv, kRows, scale, 0, nullptr, nullptr);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, ring_sfx.kq8(), ring_sfx.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_mma.as(), nullptr, 0, kDim, kNHead, kNKv, kRows, scale, kRing, nullptr, &seg_pfx);
        ok &= check_f32(o_mma.read<float>(out_n), o_ref.read<float>(out_n),
                        "q4_qsa_attend batch_mma_q8_8 [2seg+ring=16]", true);

        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, contig.kq8(), contig.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_ref.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, nullptr, nullptr);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, ring_sfx.kq8(), ring_sfx.vq8(),
                         d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                         o_mpp.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, kRing, nullptr, &seg_pfx);
        ok &= check_f32(o_mpp.read<float>(out_n), o_ref.read<float>(out_n),
                        "q4_qsa_attend union_split_mpp_q8 [2seg+ring=16]", true);
    }

    // Mixed batch seqs via generic q4_attend_seqs_256_qsa_metal (f32 + fused gate Q8_1):
    // seq 0 pfx=0; seq 1, 2, 3 share pfx=64 with distinct sfx pools.
    {
        const auto k1 = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
        const auto v1 = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
        auto k2 = k1, v2 = v1, k3 = k1, v3 = v1;
        for (size_t i = size_t(kPfxLen) * kKvElems; i < k2.size(); ++i) {
            k2[i] = k1[i] * 0.5f + 0.4f;
            v2[i] = -v1[i] * 0.8f;
            k3[i] = -k1[i] * 0.6f - 0.2f;
            v3[i] = v1[i] * 0.3f + 0.5f;
        }
        Q8Pool c1(kCells), c2(kCells), c3(kCells);
        fill_q8_from_host(k1, v1, kCells, c1, nullptr);
        fill_q8_from_host(k2, v2, kCells, c2, nullptr);
        fill_q8_from_host(k3, v3, kCells, c3, nullptr);
        const auto s1_snap = snap_q8(c1), s2_snap = snap_q8(c2), s3_snap = snap_q8(c3);
        Q8Pool shared_pfx = slice_q8(s1_snap, 0, kPfxLen);
        Q8Pool sfx1 = slice_q8(s1_snap, kPfxLen, kSfxCells);
        Q8Pool sfx2 = slice_q8(s2_snap, kPfxLen, kSfxCells);
        Q8Pool sfx3 = slice_q8(s3_snap, kPfxLen, kSfxCells);
        const auto shared_before = snap_q8(shared_pfx);

        constexpr int kRows = 4;
        const auto q_h = rand_floats(size_t(kRows) * kNHead * kDim, rng, -1.0f, 1.0f);
        const auto qg_h = rand_floats(size_t(kRows) * kNHead * 2 * kDim, rng, -1.5f, 1.5f);
        auto [ids_h, cnt_h] = make_boundary_sel(kRows, false);
        Buffer dq(q_h), dqg(qg_h), d_ids(ids_h.size() * 4ULL), d_cnt(cnt_h.size() * 4ULL);
        d_ids.put(ids_h.data(), ids_h.size() * 4ULL);
        d_cnt.put(cnt_h.data(), cnt_h.size() * 4ULL);

        p::Q4MetalKvSeqs seqs_ref{}, seqs_2{};
        seqs_ref.n_rows = seqs_2.n_rows = kRows;
        seqs_ref.is_q8 = seqs_2.is_q8 = 1;
        Q8Pool* contigs[4] = {&contig, &c1, &c2, &c3};
        Q8Pool* sfxs[4] = {&contig, &sfx1, &sfx2, &sfx3};
        for (int r = 0; r < kRows; ++r) {
            seqs_ref.k_data[r] = contigs[r]->kc->ptr;
            seqs_ref.k_scales[r] = contigs[r]->ks->ptr;
            seqs_ref.v_data[r] = contigs[r]->vc->ptr;
            seqs_ref.v_scales[r] = contigs[r]->vs->ptr;
            seqs_2.k_data[r] = sfxs[r]->kc->ptr;
            seqs_2.k_scales[r] = sfxs[r]->ks->ptr;
            seqs_2.v_data[r] = sfxs[r]->vc->ptr;
            seqs_2.v_scales[r] = sfxs[r]->vs->ptr;
            if (r > 0) {
                seqs_2.pfx_k_data[r] = shared_pfx.kc->ptr;
                seqs_2.pfx_k_scales[r] = shared_pfx.ks->ptr;
                seqs_2.pfx_v_data[r] = shared_pfx.vc->ptr;
                seqs_2.pfx_v_scales[r] = shared_pfx.vs->ptr;
                seqs_2.pfx_len[r] = kPfxLen;
            }
        }

        const size_t out_n = size_t(kRows) * kNHead * kDim;
        const size_t q8_b = size_t(kRows) * size_t((kNHead * kDim) / 32) * 36ULL;
        Buffer o_ref(out_n * 4ULL), o_2(out_n * 4ULL), q8_ref(q8_b), q8_2(q8_b);

        bool r = p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_ref, d_ids.as<int32_t>(), kSelCap,
                                                 d_cnt.as<int32_t>(), kSelCap, o_ref.as(), nullptr, nullptr,
                                                 kNHead, kNKv, scale, nullptr);
        r &= p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_2, d_ids.as<int32_t>(), kSelCap,
                                             d_cnt.as<int32_t>(), kSelCap, o_2.as(), nullptr, nullptr,
                                             kNHead, kNKv, scale, nullptr);
        ok &= r;
        if (r) {
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_attend_seqs_256_qsa_metal mixed f32 [2seg]", true);
        }

        r = p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_ref, d_ids.as<int32_t>(), kSelCap,
                                            d_cnt.as<int32_t>(), kSelCap, o_ref.as(), dqg.as(), q8_ref.ptr,
                                            kNHead, kNKv, scale, nullptr);
        r &= p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_2, d_ids.as<int32_t>(), kSelCap,
                                             d_cnt.as<int32_t>(), kSelCap, o_2.as(), dqg.as(), q8_2.ptr,
                                             kNHead, kNKv, scale, nullptr);
        ok &= r;
        if (r) {
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_attend_seqs_256_qsa_metal mixed gated f32 [2seg]", true);
            ok &= check_bytes(q8_2.read<uint8_t>(q8_b), q8_ref.read<uint8_t>(q8_b),
                              "q4_attend_seqs_256_qsa_metal mixed gated q8 [2seg]");
        }

        // Dense 2-segment seqs attend via q4_attend_seqs_256_metal (pos crossing pfx_len=64).
        const long long h_at[8] = {75, 0, 63, 0, 70, 0, 95, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        r = p::q4_attend_seqs_256_metal(dq.as(), seqs_ref, d_at.as<long long>(), kCells, o_ref.as(),
                                        dqg.as(), q8_ref.ptr, kNHead, kNKv, scale, nullptr);
        r &= p::q4_attend_seqs_256_metal(dq.as(), seqs_2, d_at.as<long long>(), kCells, o_2.as(),
                                         dqg.as(), q8_2.ptr, kNHead, kNKv, scale, nullptr);
        ok &= r;
        if (r) {
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_attend_seqs_256_metal mixed dense [2seg]", true);
            ok &= check_bytes(q8_2.read<uint8_t>(q8_b), q8_ref.read<uint8_t>(q8_b),
                              "q4_attend_seqs_256_metal mixed dense q8 [2seg]");
        }

        ok &= check_q8_eq(snap_q8(shared_pfx), shared_before, "shared pfx read-only after seqs attend");
    }

    ok &= check_q8_eq(snap_q8(pfx_pool), pfx_before, "pfx_pool read-only after all attend tests");
    return ok;
}

bool test_nvfp4_2seg(std::mt19937& rng) {
    bool ok = true;
    constexpr int kCells = 96;
    constexpr int kSfxCells = kCells - kPfxLen;   // 32
    constexpr int kSelCap = 48;
    const size_t row_b = p::kv_nvfp4_bytes_per_row(kNKv, kDim);
    const float scale = 1.0f / std::sqrt(float(kDim));

    const auto k_all = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
    const auto v_all = rand_floats(size_t(kCells) * kKvElems, rng, -1.2f, 1.2f);
    Buffer dk_f(k_all), dv_f(v_all);
    Buffer kn_full(size_t(kCells) * row_b), vn_full(size_t(kCells) * row_b);
    p::q4_kv_store_nvfp4(dk_f.as(), dv_f.as(), kn_full.as<uint8_t>(), vn_full.as<uint8_t>(),
                         kNKv, kDim, 0, kCells, nullptr, 0, 0);
    const auto kn_ref = kn_full.read<uint8_t>(size_t(kCells) * row_b);
    const auto vn_ref = vn_full.read<uint8_t>(size_t(kCells) * row_b);

    // 1) 2-segment store: q4_kv_store_nvfp4 (host pos + at) and q4_kv_store_seqs_metal (is_nvfp4=1 + skip < pfx_len)
    Buffer kn_pfx(size_t(kPfxLen) * row_b), vn_pfx(size_t(kPfxLen) * row_b);
    kn_pfx.put(kn_ref.data(), size_t(kPfxLen) * row_b);
    vn_pfx.put(vn_ref.data(), size_t(kPfxLen) * row_b);
    const auto kn_pfx_before = kn_pfx.read<uint8_t>(size_t(kPfxLen) * row_b);
    const auto vn_pfx_before = vn_pfx.read<uint8_t>(size_t(kPfxLen) * row_b);

    Buffer kn_sfx(size_t(kSfxCells) * row_b), vn_sfx(size_t(kSfxCells) * row_b);
    std::vector<uint8_t> poison(size_t(kSfxCells) * row_b, 0xA5u);
    kn_sfx.put(poison.data(), poison.size());
    vn_sfx.put(poison.data(), poison.size());
    p::q4_kv_store_nvfp4(dk_f.as() + size_t(kPfxLen) * kKvElems, dv_f.as() + size_t(kPfxLen) * kKvElems,
                         kn_sfx.as<uint8_t>(), vn_sfx.as<uint8_t>(),
                         kNKv, kDim, kPfxLen, kSfxCells, nullptr, 0, kPfxLen);
    std::vector<uint8_t> kn_sfx_ref(kn_ref.begin() + ptrdiff_t(size_t(kPfxLen) * row_b), kn_ref.end());
    std::vector<uint8_t> vn_sfx_ref(vn_ref.begin() + ptrdiff_t(size_t(kPfxLen) * row_b), vn_ref.end());
    ok &= check_bytes(kn_sfx.read<uint8_t>(kn_sfx_ref.size()), kn_sfx_ref, "q4_kv_store_nvfp4 K [2seg]");
    ok &= check_bytes(vn_sfx.read<uint8_t>(vn_sfx_ref.size()), vn_sfx_ref, "q4_kv_store_nvfp4 V [2seg]");

    {
        // Guard: q4_kv_store_seqs_metal with row 0 writing suffix pos=66 and row 1 attempting pos=63 (< pfx_len=64)
        Buffer sk_g(size_t(kSfxCells) * row_b), sv_g(size_t(kSfxCells) * row_b);
        sk_g.put(poison.data(), poison.size());
        sv_g.put(poison.data(), poison.size());
        std::vector<float> k2(size_t(2) * kKvElems), v2(size_t(2) * kKvElems);
        std::memcpy(k2.data(), k_all.data() + size_t(66) * kKvElems, size_t(kKvElems) * 4ULL);
        std::memcpy(v2.data(), v_all.data() + size_t(66) * kKvElems, size_t(kKvElems) * 4ULL);
        std::memcpy(k2.data() + kKvElems, k_all.data() + size_t(63) * kKvElems, size_t(kKvElems) * 4ULL);
        std::memcpy(v2.data() + kKvElems, v_all.data() + size_t(63) * kKvElems, size_t(kKvElems) * 4ULL);
        Buffer dk2(k2), dv2(v2);
        const long long at2[4] = {66, 66, 63, 63};
        Buffer dat2(sizeof(at2));
        dat2.put(at2, sizeof(at2));
        p::Q4MetalKvSeqs qs{};
        qs.n_rows = 2;
        qs.is_nvfp4 = 1;
        qs.k_data[0] = qs.k_data[1] = sk_g.ptr;
        qs.v_data[0] = qs.v_data[1] = sv_g.ptr;
        qs.pfx_len[0] = qs.pfx_len[1] = kPfxLen;
        p::q4_kv_store_seqs_metal(dk2.as(), dv2.as(), qs, dat2.as<long long>(), kKvElems, nullptr, kDim);
        std::vector<uint8_t> exp_k = poison, exp_v = poison;
        std::memcpy(exp_k.data() + size_t(2) * row_b, kn_ref.data() + size_t(66) * row_b, row_b);
        std::memcpy(exp_v.data() + size_t(2) * row_b, vn_ref.data() + size_t(66) * row_b, row_b);
        ok &= check_bytes(sk_g.read<uint8_t>(exp_k.size()), exp_k, "q4_kv_store_seqs_metal nvfp4 guard K [2seg]");
        ok &= check_bytes(sv_g.read<uint8_t>(exp_v.size()), exp_v, "q4_kv_store_seqs_metal nvfp4 guard V [2seg]");
    }

    // 2) NVFP4 KV compaction (kv_mode=2): q4_kv_compact_all_layers + q4_kv_compact_seqs_path (2seg + guard)
    {
        p::Q4CommitPath path{};
        path.idx[0] = 0; path.idx[1] = 2; path.idx[2] = 4; path.idx[3] = 7;
        const int64_t pos0 = kPfxLen + 2;
        Buffer c_ref_k(kn_ref.size()), c_ref_v(vn_ref.size());
        Buffer c_sfx_k(kn_sfx_ref.size()), c_sfx_v(vn_sfx_ref.size());
        c_ref_k.put(kn_ref.data(), kn_ref.size());
        c_ref_v.put(vn_ref.data(), vn_ref.size());
        c_sfx_k.put(kn_sfx_ref.data(), kn_sfx_ref.size());
        c_sfx_v.put(vn_sfx_ref.data(), vn_sfx_ref.size());
        p::Q4KvCompactLayer lr{c_ref_k.ptr, c_ref_v.ptr, nullptr, nullptr, nullptr, nullptr};
        p::Q4KvCompactLayer ls{c_sfx_k.ptr, c_sfx_v.ptr, nullptr, nullptr, nullptr, nullptr};
        Buffer dlr(sizeof(lr)), dls(sizeof(ls));
        dlr.put(&lr, sizeof(lr));
        dls.put(&ls, sizeof(ls));
        p::q4_kv_compact_all_layers(dlr.as<p::Q4KvCompactLayer>(), 1, /*kv_mode=*/2,
                                    kNKv, kDim, 0, pos0, 4, path, nullptr, 0);
        p::q4_kv_compact_all_layers(dls.as<p::Q4KvCompactLayer>(), 1, /*kv_mode=*/2,
                                    kNKv, kDim, 0, pos0, 4, path, nullptr, kPfxLen);
        auto rk = c_ref_k.read<uint8_t>(kn_ref.size());
        auto rv = c_ref_v.read<uint8_t>(vn_ref.size());
        std::vector<uint8_t> rk_s(rk.begin() + ptrdiff_t(size_t(kPfxLen) * row_b), rk.end());
        std::vector<uint8_t> rv_s(rv.begin() + ptrdiff_t(size_t(kPfxLen) * row_b), rv.end());
        ok &= check_bytes(c_sfx_k.read<uint8_t>(rk_s.size()), rk_s, "q4_kv_compact_all_layers nvfp4 K [2seg]");
        ok &= check_bytes(c_sfx_v.read<uint8_t>(rv_s.size()), rv_s, "q4_kv_compact_all_layers nvfp4 V [2seg]");

        // Multi-seq q4_kv_compact_seqs_path (kv_mode=2): item 0 valid suffix, item 1 guard pos0 < pfx_len
        Buffer s_k0(kn_sfx_ref.size()), s_v0(vn_sfx_ref.size());
        Buffer s_k1(kn_sfx_ref.size()), s_v1(vn_sfx_ref.size());
        s_k0.put(kn_sfx_ref.data(), kn_sfx_ref.size());
        s_v0.put(vn_sfx_ref.data(), vn_sfx_ref.size());
        s_k1.put(poison.data(), poison.size());
        s_v1.put(poison.data(), poison.size());
        const uint64_t packed = uint64_t(0u) | (uint64_t(2u) << 8) | (uint64_t(4u) << 16) | (uint64_t(7u) << 24);
        p::Q4KvCompactSeqItem items[2]{};
        items[0] = {s_k0.ptr, s_v0.ptr, nullptr, nullptr, nullptr, nullptr, pos0, kPfxLen, packed, 4, 0};
        items[1] = {s_k1.ptr, s_v1.ptr, nullptr, nullptr, nullptr, nullptr, kPfxLen - 4, kPfxLen, packed, 4, 0};
        p::q4_kv_compact_seqs_path(items, 2, /*kv_mode=*/2, kNKv, kDim, 0, nullptr);
        ok &= check_bytes(s_k0.read<uint8_t>(rk_s.size()), rk_s, "q4_kv_compact_seqs_path nvfp4 K [2seg]");
        ok &= check_bytes(s_v0.read<uint8_t>(rv_s.size()), rv_s, "q4_kv_compact_seqs_path nvfp4 V [2seg]");
        ok &= check_bytes(s_k1.read<uint8_t>(poison.size()), poison, "q4_kv_compact_seqs_path nvfp4 guard K");
        ok &= check_bytes(s_v1.read<uint8_t>(poison.size()), poison, "q4_kv_compact_seqs_path nvfp4 guard V");
    }

    // 3) Single-stream dense + QSA + pure-prefix (k_nvfp4==nullptr) + mixed batch seqs attend (NVFP4 2seg)
    {
        p::QsaKv2Seg seg_pfx{};
        seg_pfx.k_nvfp4 = kn_pfx.as<uint8_t>();
        seg_pfx.v_nvfp4 = vn_pfx.as<uint8_t>();
        seg_pfx.pfx_len = kPfxLen;

        constexpr int kRows = 4;
        const auto q_h = rand_floats(size_t(kRows) * kNHead * kDim, rng, -1.0f, 1.0f);
        const auto qg_h = rand_floats(size_t(kRows) * kNHead * 2 * kDim, rng, -1.5f, 1.5f);
        Buffer dq(q_h), dqg(qg_h);
        const size_t out_n = size_t(kRows) * kNHead * kDim;
        const size_t part_floats = size_t(kRows) * kNHead * 16ULL * size_t(kDim + 2);
        const size_t q8_b = size_t(kRows) * size_t((kNHead * kDim) / 32) * 36ULL;
        Buffer d_part(part_floats * 4ULL), o_ref(out_n * 4ULL), o_2(out_n * 4ULL);
        Buffer q8_ref(q8_b), q8_2(q8_b);

        // Dense pure-prefix read with null suffix pointers (pos=48, rows=4 -> all < 64)
        p::q4_attend_nvfp4(dq.as(), kn_full.as<uint8_t>(), vn_full.as<uint8_t>(), 48, kRows,
                           o_ref.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, scale, nullptr);
        p::q4_attend_nvfp4(dq.as(), nullptr, nullptr, 48, kRows,
                           o_2.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, scale, nullptr,
                           false, nullptr, 0, 0, nullptr, &seg_pfx);
        ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                        "q4_attend_nvfp4 pure-prefix null-sfx [2seg]", true);

        // Dense straddling boundary (pos=62, rows=4 -> tokens 62..65 cross pfx_len=64)
        p::q4_attend_nvfp4(dq.as(), kn_full.as<uint8_t>(), vn_full.as<uint8_t>(), 62, kRows,
                           o_ref.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, scale, nullptr);
        p::q4_attend_nvfp4(dq.as(), kn_sfx.as<uint8_t>(), vn_sfx.as<uint8_t>(), 62, kRows,
                           o_2.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, scale, nullptr,
                           false, nullptr, 0, 0, nullptr, &seg_pfx);
        ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                        "q4_attend_nvfp4 dense straddle [2seg]", true);

        // QSA straddling boundary (+ ring wrap + union MPP + gated_try)
        std::vector<int32_t> ids_h(size_t(kRows) * kSelCap, -1);
        std::vector<int32_t> cnt_h(size_t(kRows), 0);
        for (int r = 0; r < kRows; ++r) {
            int c = 0;
            for (int t = 40; t < 64 && c < kSelCap; ++t) ids_h[size_t(r) * kSelCap + size_t(c++)] = t;
            for (int t = 64; t < 80 && c < kSelCap; ++t) ids_h[size_t(r) * kSelCap + size_t(c++)] = t;
            cnt_h[size_t(r)] = c;
        }
        Buffer d_ids(ids_h.size() * 4ULL), d_cnt(cnt_h.size() * 4ULL);
        d_ids.put(ids_h.data(), ids_h.size() * 4ULL);
        d_cnt.put(cnt_h.data(), cnt_h.size() * 4ULL);
        {
            ScopedEnv mpp_env("STRATA_METAL_QSA_MPP", "1");
            p::q4_qsa_attend_nvfp4(dq.as(), kn_full.as<uint8_t>(), vn_full.as<uint8_t>(),
                                   d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                                   o_ref.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(dq.as(), kn_sfx.as<uint8_t>(), vn_sfx.as<uint8_t>(),
                                   d_ids.as<int32_t>(), kSelCap, d_cnt.as<int32_t>(),
                                   o_2.as(), d_part.as(), part_floats, kDim, kNHead, kNKv, kRows, scale, 0, nullptr,
                                   &seg_pfx);
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_qsa_attend_nvfp4 union_mpp [2seg]", true);
        }

        // Mixed multi-seq batch (seq 0 pfx=0; seqs 1..3 share pfx=64 with distinct suffixes)
        p::Q4MetalKvSeqs seqs_ref{}, seqs_2{};
        seqs_ref.n_rows = seqs_2.n_rows = kRows;
        seqs_ref.is_nvfp4 = seqs_2.is_nvfp4 = 1;
        for (int r = 0; r < kRows; ++r) {
            seqs_ref.k_data[r] = kn_full.ptr;
            seqs_ref.v_data[r] = vn_full.ptr;
            seqs_2.k_data[r] = (r == 0) ? kn_full.ptr : kn_sfx.ptr;
            seqs_2.v_data[r] = (r == 0) ? vn_full.ptr : vn_sfx.ptr;
            if (r > 0) {
                seqs_2.pfx_k_data[r] = kn_pfx.ptr;
                seqs_2.pfx_v_data[r] = vn_pfx.ptr;
                seqs_2.pfx_len[r] = kPfxLen;
            }
        }
        bool r_ok = p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_ref, d_ids.as<int32_t>(), kSelCap,
                                                    d_cnt.as<int32_t>(), kSelCap, o_ref.as(), dqg.as(), q8_ref.ptr,
                                                    kNHead, kNKv, scale, nullptr);
        r_ok &= p::q4_attend_seqs_256_qsa_metal(dq.as(), seqs_2, d_ids.as<int32_t>(), kSelCap,
                                                d_cnt.as<int32_t>(), kSelCap, o_2.as(), dqg.as(), q8_2.ptr,
                                                kNHead, kNKv, scale, nullptr);
        ok &= r_ok;
        if (r_ok) {
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_attend_seqs_256_qsa_metal nvfp4 mixed gated f32 [2seg]", true);
            ok &= check_bytes(q8_2.read<uint8_t>(q8_b), q8_ref.read<uint8_t>(q8_b),
                              "q4_attend_seqs_256_qsa_metal nvfp4 mixed gated q8 [2seg]");
        }
        const long long h_at[8] = {75, 0, 63, 0, 70, 0, 95, 0};
        Buffer d_at(sizeof(h_at));
        d_at.put(h_at, sizeof(h_at));
        r_ok = p::q4_attend_seqs_256_metal(dq.as(), seqs_ref, d_at.as<long long>(), kCells, o_ref.as(),
                                           dqg.as(), q8_ref.ptr, kNHead, kNKv, scale, nullptr);
        r_ok &= p::q4_attend_seqs_256_metal(dq.as(), seqs_2, d_at.as<long long>(), kCells, o_2.as(),
                                            dqg.as(), q8_2.ptr, kNHead, kNKv, scale, nullptr);
        ok &= r_ok;
        if (r_ok) {
            ok &= check_f32(o_2.read<float>(out_n), o_ref.read<float>(out_n),
                            "q4_attend_seqs_256_metal nvfp4 mixed dense [2seg]", true);
            ok &= check_bytes(q8_2.read<uint8_t>(q8_b), q8_ref.read<uint8_t>(q8_b),
                              "q4_attend_seqs_256_metal nvfp4 mixed dense q8 [2seg]");
        }
    }

    ok &= check_bytes(kn_pfx.read<uint8_t>(kn_pfx_before.size()), kn_pfx_before, "nvfp4 K pfx read-only");
    ok &= check_bytes(vn_pfx.read<uint8_t>(vn_pfx_before.size()), vn_pfx_before, "nvfp4 V pfx read-only");
    return ok;
}

}  // namespace

int main() {
    g::metal::set_optimize(true);
    std::mt19937 rng(0x20261218u);
    const char* env_f16 = std::getenv("STRATA_METAL_QSA_IDX_FP16");
    const bool idx_fp16 = !(env_f16 && env_f16[0] == '0');
    std::printf("kv_cow_2seg_parity: is_apple10=%d idx_fp16=%d\n", int(md::hw_topo().is_apple10), int(idx_fp16));

    bool ok = true;
    ok &= test_store_q8_at_pfx(rng);
    ok &= test_kv_store_seqs(rng);
    ok &= test_idx_store_pool(rng, idx_fp16);
    ok &= test_idx_commit_seqs_path(rng, idx_fp16);
    ok &= test_kv_compact_2seg(rng);
    ok &= test_qsa_score(rng, idx_fp16);
    ok &= test_qsa_attend(rng);
    ok &= test_nvfp4_2seg(rng);

    std::printf("kv_cow_2seg_parity: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
