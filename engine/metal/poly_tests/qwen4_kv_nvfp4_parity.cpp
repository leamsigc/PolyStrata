// metal/poly_tests/qwen4_kv_nvfp4_parity.cpp - Metal GPU parity tests for native unrotated NVFP4-G16 KV cache.
#include "test_utils.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <chrono>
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

namespace p = strata::poly;
namespace k = strata::kernels;

namespace {

int compare_abs(const std::vector<float>& got, const std::vector<float>& ref, const char* label, float max_tol) {
    int bad = 0;
    int nans = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++nans;
            ++bad;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        if (d > max_tol) ++bad;
    }
    std::printf("  %-52s max_abs=%.3e nans=%d bad=%d (tol=%.1e)\n", label, max_abs, nans, bad, max_tol);
    return bad;
}

int compare_ml_out(const std::vector<float>& got, const std::vector<float>& ref, const char* label, float max_tol) {
    int bad = 0;
    int inf_ok = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isinf(ref[i]) && ref[i] < 0.0f) {
            if (std::isinf(got[i]) && got[i] < 0.0f) {
                ++inf_ok;
            } else {
                ++bad;
            }
            continue;
        }
        if (!std::isfinite(got[i])) {
            ++bad;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        if (d > max_tol) ++bad;
    }
    std::printf("  %-52s max_abs=%.3e neg_inf_ok=%d bad=%d (tol=%.1e)\n", label, max_abs, inf_ok, bad, max_tol);
    return bad;
}

template <typename Fn>
int expect_invalid_arg(Fn&& fn, const char* label) {
    try {
        fn();
        std::printf("  %-52s FAIL did not throw std::invalid_argument\n", label);
        return 1;
    } catch (const std::invalid_argument&) {
        std::printf("  %-52s PASS threw std::invalid_argument\n", label);
        return 0;
    }
}

int compare_bytes_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    int bad = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            if (bad == 0) first_bad = i;
            ++bad;
        }
    }
    if (bad > 0) {
        std::printf("  %-52s FAIL %d/%zu bytes differ (first at %zu: got=0x%02x ref=0x%02x)\n",
                    label, bad, ref.size(), first_bad, got[first_bad], ref[first_bad]);
    } else {
        std::printf("  %-52s PASS 0/%zu byte diffs\n", label, ref.size());
    }
    return bad;
}

int compare_q8_bytes(const Buffer& got_q, const Buffer& ref_q, size_t nbytes, const char* label) {
    auto gv = got_q.read<uint8_t>(nbytes);
    auto rv = ref_q.read<uint8_t>(nbytes);
    int bad = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        if (gv[i] != rv[i]) {
            const size_t off = i % 36;
            if (off >= 4 && std::abs(int(int8_t(gv[i])) - int(int8_t(rv[i]))) <= 1) continue;
            ++bad;
        }
    }
    std::printf("  %-52s %d byte mismatches out of %zu\n", label, bad, nbytes);
    return bad;
}

std::vector<float> dequant_pool_host(const std::vector<uint8_t>& pool, int total_rows, int n_kv, int head_dim) {
    const size_t hb = p::kv_nvfp4_bytes_per_head(head_dim);
    std::vector<float> out(size_t(total_rows) * size_t(n_kv) * size_t(head_dim), 0.0f);
    for (int r = 0; r < total_rows; ++r) {
        for (int h = 0; h < n_kv; ++h) {
            const size_t src = (size_t(r) * size_t(n_kv) + size_t(h)) * hb;
            const size_t dst = (size_t(r) * size_t(n_kv) + size_t(h)) * size_t(head_dim);
            p::kv_nvfp4_dequantize_head_host(pool.data() + src, head_dim, out.data() + dst);
        }
    }
    return out;
}

std::vector<float> ref_qsa_fp64(const std::vector<float>& Q, const std::vector<float>& deq_k,
                                const std::vector<float>& deq_v, const std::vector<int32_t>& sel_ids,
                                const std::vector<int32_t>& sel_count, int sel_cap,
                                int rows, int n_head, int n_kv, int dim, float scale, int ring) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(dim), 0.0f);
    for (int qi = 0; qi < rows; ++qi) {
        const int cnt = sel_count[size_t(qi)];
        if (cnt <= 0) continue;
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            std::vector<double> sc(size_t(cnt), -std::numeric_limits<double>::infinity());
            double mx = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < cnt; ++i) {
                int cell = sel_ids[size_t(qi) * size_t(sel_cap) + size_t(i)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) {
                    dot += double(Q[(size_t(qi) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)]) *
                           double(deq_k[(size_t(cell) * size_t(n_kv) + size_t(kvh)) * size_t(dim) + size_t(d)]);
                }
                sc[size_t(i)] = dot * double(scale);
                if (sc[size_t(i)] > mx) mx = sc[size_t(i)];
            }
            if (!std::isfinite(mx)) continue;
            double ls = 0.0;
            for (int i = 0; i < cnt; ++i) {
                if (std::isfinite(sc[size_t(i)])) {
                    sc[size_t(i)] = std::exp(sc[size_t(i)] - mx);
                    ls += sc[size_t(i)];
                } else {
                    sc[size_t(i)] = 0.0;
                }
            }
            if (ls <= 0.0) continue;
            for (int d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (int i = 0; i < cnt; ++i) {
                    int cell = sel_ids[size_t(qi) * size_t(sel_cap) + size_t(i)];
                    if (cell < 0) continue;
                    if (ring > 0) cell %= ring;
                    acc += sc[size_t(i)] *
                           double(deq_v[(size_t(cell) * size_t(n_kv) + size_t(kvh)) * size_t(dim) + size_t(d)]);
                }
                out[(size_t(qi) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)] = float(acc / ls);
            }
        }
    }
    return out;
}

std::vector<float> ref_dense_fp64(const std::vector<float>& Q, const std::vector<float>& deq_k,
                                  const std::vector<float>& deq_v, int64_t pos, int rows, bool whole,
                                  int n_head, int n_kv, int dim, float scale, int ring,
                                  std::vector<float>* ref_ml = nullptr) {
    const int G = n_head / n_kv;
    std::vector<float> out(size_t(rows) * size_t(n_head) * size_t(dim), 0.0f);
    if (ref_ml) ref_ml->assign(size_t(rows) * size_t(n_head) * 2, 0.0f);
    for (int qi = 0; qi < rows; ++qi) {
        const int64_t nv = whole ? (pos + rows) : (pos + qi + 1);
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            if (nv <= 0) {
                if (ref_ml) {
                    const size_t r = size_t(qi) * size_t(n_head) + size_t(h);
                    (*ref_ml)[2 * r + 0] = -std::numeric_limits<float>::infinity();
                    (*ref_ml)[2 * r + 1] = 0.0f;
                }
                continue;
            }
            std::vector<double> sc(static_cast<size_t>(nv));
            double mx = -std::numeric_limits<double>::infinity();
            for (int64_t c = 0; c < nv; ++c) {
                int64_t cell = ring > 0 ? (c % ring) : c;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) {
                    dot += double(Q[(size_t(qi) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)]) *
                           double(deq_k[(size_t(cell) * size_t(n_kv) + size_t(kvh)) * size_t(dim) + size_t(d)]);
                }
                sc[size_t(c)] = dot * double(scale);
                if (sc[size_t(c)] > mx) mx = sc[size_t(c)];
            }
            double ls = 0.0;
            for (int64_t c = 0; c < nv; ++c) {
                sc[size_t(c)] = std::exp(sc[size_t(c)] - mx);
                ls += sc[size_t(c)];
            }
            if (ref_ml) {
                const size_t r = size_t(qi) * size_t(n_head) + size_t(h);
                (*ref_ml)[2 * r + 0] = float(mx);
                (*ref_ml)[2 * r + 1] = float(ls);
            }
            for (int d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (int64_t c = 0; c < nv; ++c) {
                    int64_t cell = ring > 0 ? (c % ring) : c;
                    acc += sc[size_t(c)] *
                           double(deq_v[(size_t(cell) * size_t(n_kv) + size_t(kvh)) * size_t(dim) + size_t(d)]);
                }
                out[(size_t(qi) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)] = float(acc / ls);
            }
        }
    }
    return out;
}

// 1. Bit-exact store tests: edge values, geometries, single-plane, ring wrap, rows > ring, device `at`.
int test_kv_store_bit_exact(g::Stream s) {
    std::printf("[1/5] q4_kv_store_nvfp4 & q4_kv_store_nvfp4_at (bit-exact vs host codec)\n");
    int bad = 0;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1a. Exhaustive edge-value head (HD=256 = 16 groups of 16)
    {
        const int head_dim = 256, n_kv = 2, rows = 2;
        const size_t hb = p::kv_nvfp4_bytes_per_head(head_dim);
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, head_dim);
        std::vector<float> hK(size_t(rows) * size_t(n_kv) * size_t(head_dim), 0.0f);
        std::vector<float> hV(size_t(rows) * size_t(n_kv) * size_t(head_dim), 0.0f);

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        // Row 0, Head 0: crafted edge groups
        float* g0 = hK.data();
        // Group 0: all zeros + negative zero
        for (int i = 0; i < 16; ++i) g0[i] = (i & 1) ? -0.0f : 0.0f;
        // Group 1: exact E2M1 tie-to-even midpoints at scale = 1.0 (put 6.0 in elem 0 -> amax/6 = 1.0 -> sc=0x38)
        const float ties[16] = {
            6.0f, -6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
            1.75f, -1.75f, 2.50f, -2.50f, 3.50f, -3.50f, 5.00f, -5.00f
        };
        for (int i = 0; i < 16; ++i) g0[16 + i] = ties[i];
        // Group 2: subnormal UE4M3 scale (< 0.015625 -> amax < 0.09375)
        for (int i = 0; i < 16; ++i) g0[32 + i] = (i - 7.5f) * 0.002f;
        // Group 3: tiny values below half-min subnormal (scale rounds to 0)
        for (int i = 0; i < 16; ++i) g0[48 + i] = (i - 7) * 1e-6f;
        // Group 4: subnormal tie boundary (x = 0.015625 * 6 = 0.09375 -> exact smallest normal 0x08)
        for (int i = 0; i < 16; ++i) g0[64 + i] = (i == 0) ? 0.09375f : ((i - 8) * 0.01f);
        // Group 5: saturation (> 448 * 6 = 2688)
        for (int i = 0; i < 16; ++i) g0[80 + i] = (i & 1) ? -5000.0f : 10000.0f;
        // Group 6: mixed NaN + finite values
        for (int i = 0; i < 16; ++i) g0[96 + i] = (i % 4 == 0) ? qnan : ((i - 8) * 0.4f);
        // Group 7: all NaN
        for (int i = 0; i < 16; ++i) g0[112 + i] = qnan;
        // Groups 8..15: random scales across decades
        for (int g = 8; g < 16; ++g) {
            const float mag = std::pow(4.0f, float(g - 11));
            for (int i = 0; i < 16; ++i) g0[g * 16 + i] = nd(rng) * mag;
        }
        // Remaining heads & V: random values across varied magnitudes
        for (size_t i = head_dim; i < hK.size(); ++i) hK[i] = nd(rng) * 2.5f;
        for (size_t i = 0; i < hV.size(); ++i) hV[i] = nd(rng) * 3.0f;

        std::vector<uint8_t> refK(size_t(rows) * rb, 0xCC), refV(size_t(rows) * rb, 0xCC);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(hK.data() + (size_t(r) * n_kv + h) * head_dim, head_dim,
                                               refK.data() + (size_t(r) * n_kv + h) * hb);
                p::kv_nvfp4_quantize_head_host(hV.data() + (size_t(r) * n_kv + h) * head_dim, head_dim,
                                               refV.data() + (size_t(r) * n_kv + h) * hb);
            }
        }

        Buffer dK(hK), dV(hV), dKn(refK.size()), dVn(refV.size());
        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, head_dim, 0, rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_bytes_exact(dKn.read<uint8_t>(refK.size()), refK, "store edge values K (HD=256)");
        bad += compare_bytes_exact(dVn.read<uint8_t>(refV.size()), refV, "store edge values V (HD=256)");

        // Single-plane (v == nullptr) must not fail and must match K bit-for-bit
        Buffer dKn1(refK.size());
        p::q4_kv_store_nvfp4(dK.as(), nullptr, dKn1.as<uint8_t>(), nullptr, n_kv, head_dim, 0, rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_bytes_exact(dKn1.read<uint8_t>(refK.size()), refK, "store single-plane (v==nullptr)");
    }

    // 1b. Geometries (HD=48, 128, 256; n_kv=2, 4), ring wrap-around, rows > ring tail skip, and device `at`.
    struct StoreGeom { int head_dim; int n_kv; int pos; int rows; int ring; bool use_at; };
    const StoreGeom geoms[] = {
        {128, 2, 5, 7, 0, false},
        {128, 4, 3, 9, 0, true},
        {256, 2, 11, 13, 0, true},
        {48,  2, 2, 6, 0, false},     // non-32 / non-64 multiple head_dim
        {256, 2, 10, 9, 12, false},   // ring wrap-around (rows <= ring)
        {256, 4, 7, 19, 8, false},    // rows > ring tail skip (only last 8 rows survive)
        {128, 2, 13, 21, 8, true},    // rows > ring + device `at`
    };
    for (const auto& tc : geoms) {
        const size_t hb = p::kv_nvfp4_bytes_per_head(tc.head_dim);
        const size_t rb = p::kv_nvfp4_bytes_per_row(tc.n_kv, tc.head_dim);
        const int cap = tc.ring > 0 ? tc.ring : (tc.pos + tc.rows + 3);
        std::vector<float> hK(size_t(tc.rows) * size_t(tc.n_kv) * size_t(tc.head_dim));
        std::vector<float> hV(hK.size());
        for (float& x : hK) x = nd(rng) * 1.8f;
        for (float& x : hV) x = nd(rng) * 1.4f;

        std::vector<uint8_t> refK(size_t(cap) * rb, 0xA5), refV(size_t(cap) * rb, 0x5A);
        for (int t = 0; t < tc.rows; ++t) {
            int64_t dst_row = int64_t(tc.pos) + t;
            if (tc.ring > 0) dst_row %= tc.ring;
            for (int h = 0; h < tc.n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(hK.data() + (size_t(t) * tc.n_kv + h) * tc.head_dim, tc.head_dim,
                                               refK.data() + (size_t(dst_row) * tc.n_kv + h) * hb);
                p::kv_nvfp4_quantize_head_host(hV.data() + (size_t(t) * tc.n_kv + h) * tc.head_dim, tc.head_dim,
                                               refV.data() + (size_t(dst_row) * tc.n_kv + h) * hb);
            }
        }

        std::vector<uint8_t> initK(size_t(cap) * rb, 0xA5), initV(size_t(cap) * rb, 0x5A);
        Buffer dK(hK), dV(hV), dKn(initK.size()), dVn(initV.size()), dAt(sizeof(long long));
        dKn.put(initK.data(), initK.size());
        dVn.put(initV.data(), initV.size());
        const long long at_val = tc.pos;
        dAt.put(&at_val, sizeof(at_val));

        if (tc.use_at) {
            p::q4_kv_store_nvfp4_at(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                    tc.n_kv, tc.head_dim, dAt.as<long long>(), tc.rows, tc.ring, s);
        } else {
            p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                 tc.n_kv, tc.head_dim, tc.pos, tc.rows, s, tc.ring);
        }
        ck(g::stream_synchronize(s));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "store HD=%d nkv=%d r=%d ring=%d at=%d K",
                      tc.head_dim, tc.n_kv, tc.rows, tc.ring, int(tc.use_at));
        bad += compare_bytes_exact(dKn.read<uint8_t>(refK.size()), refK, lbl);
        std::snprintf(lbl, sizeof(lbl), "store HD=%d nkv=%d r=%d ring=%d at=%d V",
                      tc.head_dim, tc.n_kv, tc.rows, tc.ring, int(tc.use_at));
        bad += compare_bytes_exact(dVn.read<uint8_t>(refV.size()), refV, lbl);
    }

    // 1c. Non-power-of-two UE4M3 scales at E2M1 tie boundaries, UE4M3 subnormal tie-to-even boundaries, and ±Inf.
    {
        const int head_dim = 256, n_kv = 2, rows = 2;
        const size_t hb = p::kv_nvfp4_bytes_per_head(head_dim);
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, head_dim);
        std::vector<float> hK(size_t(rows) * size_t(n_kv) * size_t(head_dim), 0.0f);
        std::vector<float> hV(hK.size(), 0.0f);

        const float tie_vals[16] = {
            6.0f, -6.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
            1.75f, -1.75f, 2.50f, -2.50f, 3.50f, -3.50f, 5.00f, -5.00f
        };
        // Row 0, Head 0: groups 0..7 = non-power-of-two UE4M3 scales at exact E2M1 tie boundaries
        const float non_pow2_scales[8] = {1.125f, 1.375f, 1.5f, 1.75f, 0.375f, 0.625f, 3.25f, 14.0f};
        float* r0h0 = hK.data();
        for (int g = 0; g < 8; ++g) {
            const float sf = non_pow2_scales[g];
            for (int i = 0; i < 16; ++i) r0h0[g * 16 + i] = tie_vals[i] * sf;
        }
        // Row 0, Head 0: groups 8..15 = UE4M3 subnormal tie-to-even boundaries (0.5/512 .. 7.5/512)
        for (int k = 0; k < 8; ++k) {
            const float amax = 6.0f * (float(k) + 0.5f) / 512.0f;
            float* grp = r0h0 + (8 + k) * 16;
            grp[0] = amax;
            grp[1] = -amax;
            for (int i = 2; i < 16; ++i) grp[i] = amax * ((float(i) - 8.5f) / 8.0f);
        }

        // Row 0, Head 1: ±Inf inputs + non-power-of-two subnormal/high-exponent scales at tie boundaries
        const float pinf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        float* r0h1 = hK.data() + head_dim;
        for (int i = 0; i < 16; ++i) r0h1[0 * 16 + i] = (i == 3) ? pinf : ((i - 7) * 0.5f);
        for (int i = 0; i < 16; ++i) r0h1[1 * 16 + i] = (i == 5) ? -pinf : ((i - 7) * 0.5f);
        for (int i = 0; i < 16; ++i) r0h1[2 * 16 + i] = (i & 1) ? -pinf : pinf;
        for (int i = 0; i < 16; ++i) r0h1[3 * 16 + i] = (i % 3 == 0) ? pinf : ((i % 3 == 1) ? qnan : -pinf);
        const uint8_t extra_codes[12] = {0x03, 0x05, 0x06, 0x07, 0x09, 0x0b, 0x0d, 0x0f, 0x79, 0x7b, 0x7d, 0x7e};
        for (int g = 0; g < 12; ++g) {
            const float sf = p::kv_nvfp4_ue4m3_to_f32(extra_codes[g]);
            for (int i = 0; i < 16; ++i) r0h1[(4 + g) * 16 + i] = tie_vals[i] * sf;
        }

        // Row 1: sweep remaining non-power-of-two UE4M3 codes (0x11..0x6f) at tie boundaries on K & V
        for (int g = 0; g < 32; ++g) {
            const uint8_t code = uint8_t(0x11u + uint8_t((g * 3) % 94));
            const float sf = p::kv_nvfp4_ue4m3_to_f32(code);
            float* dst_k = hK.data() + size_t(n_kv * head_dim) + size_t(g * 16);
            float* dst_v = hV.data() + size_t(n_kv * head_dim) + size_t(g * 16);
            for (int i = 0; i < 16; ++i) {
                dst_k[i] = tie_vals[i] * sf;
                dst_v[i] = tie_vals[(i + 5) & 15] * sf;
            }
        }
        // Row 0 of V: copy Row 0 of K with sign flip so V also tests all tie/subnormal/Inf groups
        for (size_t i = 0; i < size_t(n_kv * head_dim); ++i) hV[i] = -hK[i];

        std::vector<uint8_t> refK(size_t(rows) * rb, 0xEE), refV(size_t(rows) * rb, 0xEE);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < n_kv; ++h) {
                p::kv_nvfp4_quantize_head_host(hK.data() + (size_t(r) * n_kv + h) * head_dim, head_dim,
                                               refK.data() + (size_t(r) * n_kv + h) * hb);
                p::kv_nvfp4_quantize_head_host(hV.data() + (size_t(r) * n_kv + h) * head_dim, head_dim,
                                               refV.data() + (size_t(r) * n_kv + h) * hb);
            }
        }

        Buffer dK(hK), dV(hV), dKn(refK.size()), dVn(refV.size());
        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, head_dim, 0, rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_bytes_exact(dKn.read<uint8_t>(refK.size()), refK, "store non-pow2 ties + subnorm ties + Inf K");
        bad += compare_bytes_exact(dVn.read<uint8_t>(refV.size()), refV, "store non-pow2 ties + subnorm ties + Inf V");
    }

    // 1d. Exhaustive 256 x 16 = 4,096 (ue4m3_byte, e2m1_nibble) GPU decode parity (0.0 error on ALU bit-math)
    // Tests store_row256_nvfp4 (MMA), load_v1<2> (SIMT), and load_k8<2> (split + batch) on all 4,096 pairs.
    {
        const int dim = 256;
        const size_t hb = p::kv_nvfp4_bytes_per_head(dim);

        // V pool: 256 rows x 1 KV head; row c has scale byte c in all 16 groups and nibbles 0..15 in each group.
        std::vector<uint8_t> hVn(size_t(256) * hb, 0);
        std::vector<float> refV(size_t(256) * size_t(dim), 0.0f);
        for (int c = 0; c < 256; ++c) {
            uint8_t* dst = hVn.data() + size_t(c) * hb;
            const float sc = p::kv_nvfp4_ue4m3_to_f32(uint8_t(c));
            for (int g = 0; g < 16; ++g) {
                dst[128 + g] = uint8_t(c);
                for (int pair = 0; pair < 8; ++pair) {
                    const uint8_t lo = uint8_t(pair * 2);
                    const uint8_t hi = uint8_t(pair * 2 + 1);
                    dst[g * 8 + pair] = uint8_t(lo | (hi << 4));
                    refV[size_t(c) * size_t(dim) + size_t(g * 16 + pair * 2)] = p::kv_nvfp4_e2m1_to_f32(lo) * sc;
                    refV[size_t(c) * size_t(dim) + size_t(g * 16 + pair * 2 + 1)] = p::kv_nvfp4_e2m1_to_f32(hi) * sc;
                }
            }
        }
        // Single selected cell per row -> softmax weight == 1.0 -> out[c, :] == dequant(V[c, :]) exactly.
        std::vector<uint8_t> hKnZero(size_t(256) * hb, 0);
        std::vector<float> hQZero(size_t(256) * size_t(dim), 0.0f);
        std::vector<int32_t> hIds(256), hCnt(256, 1);
        for (int c = 0; c < 256; ++c) hIds[size_t(c)] = c;

        Buffer dKnZ(hKnZero.size()), dVn(hVn.size()), dQ(hQZero), dIds(hIds.size() * 4), dCnt(hCnt.size() * 4);
        Buffer dOut(refV.size() * 4);
        dKnZ.put(hKnZero.data(), hKnZero.size());
        dVn.put(hVn.data(), hVn.size());
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(hCnt.data(), hCnt.size() * 4);

        for (bool tc_on : {true, false}) {
            p::q4_qsa_attend_nvfp4_tc(tc_on);
            p::q4_qsa_attend_nvfp4(dQ.as(), dKnZ.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), 1, dCnt.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, 1, 1, 256, 1.0f, 0, s);
            p::q4_qsa_attend_nvfp4_tc(true);
            ck(g::stream_synchronize(s));
            bad += compare_abs(dOut.read(refV.size()), refV,
                               tc_on ? "decode 4096 (c,nib) store_row256_nvfp4 (MMA)"
                                     : "decode 4096 (c,nib) load_v1<2> (SIMT)",
                               0.0f);
        }

        // K pool: 1 row x 16 KV heads; head kvh, group g holds scale c = kvh*16 + g and nibbles 0..15.
        // One-hot Q[qi, kvh*16+g, g*16+qi] = 1.0 with pos=-15, rows=16, whole=true (1 valid key: cell 0)
        // yields ml_out[qi, kvh*16+g].m == dequant(K[0, kvh, g*16+qi]) for all 4,096 pairs in 1 launch!
        const int n_kv_k = 16, n_head_k = 256, rows_k = 16;
        std::vector<uint8_t> hKn(size_t(n_kv_k) * hb, 0);
        for (int kvh = 0; kvh < n_kv_k; ++kvh) {
            uint8_t* dst = hKn.data() + size_t(kvh) * hb;
            for (int g = 0; g < 16; ++g) {
                dst[128 + g] = uint8_t(kvh * 16 + g);
                for (int pair = 0; pair < 8; ++pair) {
                    dst[g * 8 + pair] = uint8_t((pair * 2) | ((pair * 2 + 1) << 4));
                }
            }
        }
        std::vector<float> hQk(size_t(rows_k) * size_t(n_head_k) * size_t(dim), 0.0f);
        std::vector<float> refMl(size_t(rows_k) * size_t(n_head_k) * 2, 0.0f);
        for (int qi = 0; qi < rows_k; ++qi) {
            for (int kvh = 0; kvh < n_kv_k; ++kvh) {
                for (int g = 0; g < 16; ++g) {
                    const int h = kvh * 16 + g;
                    hQk[(size_t(qi) * size_t(n_head_k) + size_t(h)) * size_t(dim) + size_t(g * 16 + qi)] = 1.0f;
                    const uint8_t c = uint8_t(kvh * 16 + g);
                    const size_t r = size_t(qi) * size_t(n_head_k) + size_t(h);
                    refMl[2 * r + 0] = p::kv_nvfp4_e2m1_to_f32(uint8_t(qi)) * p::kv_nvfp4_ue4m3_to_f32(c);
                    refMl[2 * r + 1] = 1.0f;
                }
            }
        }
        const size_t part_fk = size_t(rows_k) * size_t(n_head_k) * size_t(dim + 2);
        Buffer dKn(hKn.size()), dVnZ(hKn.size()), dQk(hQk), dOutK(hQk.size() * 4), dMl(refMl.size() * 4), dPartK(part_fk * 4);
        dKn.put(hKn.data(), hKn.size());
        dVnZ.put(hKn.data(), hKn.size());
        for (bool use_split : {true, false}) {
            p::q4_attend_nvfp4(dQk.as(), dKn.as<uint8_t>(), dVnZ.as<uint8_t>(),
                               -15, rows_k, dOutK.as(), use_split ? dPartK.as() : nullptr,
                               use_split ? part_fk : 0, dim, n_head_k, n_kv_k, 1.0f, s,
                               true, nullptr, 0, 0, dMl.as());
            ck(g::stream_synchronize(s));
            bad += compare_ml_out(dMl.read(refMl.size()), refMl,
                                  use_split ? "decode 4096 (c,nib) load_k8<2> (split)"
                                            : "decode 4096 (c,nib) load_k8<2> (batch)",
                                  0.0f);
        }
    }

    return bad;
}

// 2. QSA sparse attention parity: prefill MMA, SIMT fallback, decode split, ring, negative sel_ids, gated_try.
int test_qsa_attend_nvfp4(g::Stream s) {
    std::printf("[2/5] q4_qsa_attend_nvfp4 & q4_qsa_attend_nvfp4_gated_try (vs FP64 ref)\n");
    int bad = 0;
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    auto run_case = [&](int dim, int n_head, int n_kv, int rows, int pool_rows, int sel_cap,
                        const std::vector<int32_t>& lens, int ring, bool use_part, bool tc_on,
                        bool inject_neg_id, const char* label, float tol) {
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const int phys_rows = ring > 0 ? ring : pool_rows;

        std::vector<float> hK(size_t(phys_rows) * size_t(n_kv) * size_t(dim));
        std::vector<float> hV(hK.size());
        for (float& x : hK) x = nd(rng);
        for (float& x : hV) x = nd(rng);

        Buffer dK(hK), dV(hV), dKn(size_t(phys_rows) * rb), dVn(size_t(phys_rows) * rb);
        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, dim, 0, phys_rows, s);
        ck(g::stream_synchronize(s));
        auto deq_k = dequant_pool_host(dKn.read<uint8_t>(size_t(phys_rows) * rb), phys_rows, n_kv, dim);
        auto deq_v = dequant_pool_host(dVn.read<uint8_t>(size_t(phys_rows) * rb), phys_rows, n_kv, dim);

        std::vector<float> hQ(size_t(rows) * size_t(n_head) * size_t(dim));
        for (float& x : hQ) x = nd(rng);

        std::vector<int32_t> hIds(size_t(rows) * size_t(sel_cap), -1);
        for (int qi = 0; qi < rows; ++qi) {
            const int cnt = lens[size_t(qi)];
            for (int i = 0; i < cnt; ++i) {
                if (inject_neg_id && (i % 19 == 7)) {
                    hIds[size_t(qi) * size_t(sel_cap) + size_t(i)] = -1;
                } else {
                    hIds[size_t(qi) * size_t(sel_cap) + size_t(i)] = (i * 13 + qi * 7) % pool_rows;
                }
            }
        }

        auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, lens, sel_cap, rows, n_head, n_kv, dim, scale, ring);

        const int n_chunks = (sel_cap + 63) / 64;
        const size_t part_f = use_part ? (size_t(rows) * size_t(n_head) * size_t(std::max(1, n_chunks)) * size_t(dim + 2)) : 0;
        Buffer dQ(hQ), dOut(ref.size() * 4), dIds(hIds.size() * 4), dCnt(lens.size() * 4);
        Buffer dPart(std::max<size_t>(part_f * 4, 64));
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(lens.data(), lens.size() * 4);
        std::vector<float> poison(ref.size(), std::numeric_limits<float>::quiet_NaN());
        dOut.put(poison.data(), poison.size() * 4);

        p::q4_qsa_attend_nvfp4_tc(tc_on);
        p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOut.as(), use_part ? dPart.as() : nullptr, part_f,
                               dim, n_head, n_kv, rows, scale, ring, s);
        p::q4_qsa_attend_nvfp4_tc(true);
        ck(g::stream_synchronize(s));

        bad += compare_abs(dOut.read(ref.size()), ref, label, tol);
    };

    // Prefill MMA path: rows=32, dim=256, n_head=16, n_kv=2, sel_cap=128 and 512, varying sel_count incl 0,1,17,64,193 + ring
    {
        std::vector<int32_t> lens128(32);
        const int pat128[8] = {0, 1, 7, 15, 17, 63, 64, 128};
        for (int i = 0; i < 32; ++i) lens128[size_t(i)] = pat128[i % 8];
        run_case(256, 16, 2, 32, 200, 128, lens128, 0, true, true, false,
                 "qsa prefill MMA (HD=256 G=8 cap=128)", 2e-3f);
        run_case(256, 16, 2, 32, 200, 128, lens128, 0, true, false, false,
                 "qsa prefill SIMT (HD=256 G=8 cap=128)", 2e-3f);
        run_case(256, 16, 2, 32, 300, 128, lens128, 97, true, true, true,
                 "qsa prefill MMA ring=97 + neg ids", 2e-3f);

        std::vector<int32_t> lens512(32);
        const int pat512[8] = {0, 1, 17, 64, 129, 193, 320, 512};
        for (int i = 0; i < 32; ++i) lens512[size_t(i)] = pat512[i % 8];
        run_case(256, 16, 2, 32, 600, 512, lens512, 0, true, true, false,
                 "qsa prefill MMA (HD=256 G=8 cap=512)", 2e-3f);

        // G=1 and G=4 MMA paths (n_head=2, n_kv=2 and n_head=8, n_kv=2)
        std::vector<int32_t> lens20(20);
        for (int i = 0; i < 20; ++i) lens20[size_t(i)] = pat128[i % 8];
        run_case(256, 2, 2, 20, 200, 128, lens20, 0, true, true, false,
                 "qsa prefill MMA (HD=256 G=1 cap=128)", 2e-3f);
        run_case(256, 8, 2, 20, 200, 128, lens20, 0, true, true, true,
                 "qsa prefill MMA (HD=256 G=4 cap=128 neg)", 2e-3f);
    }

    // QSA edge cases: sel_cap == 0 with sel_ids == nullptr, and all-(-1) chunk 0 + valid chunk 1
    {
        const int dim = 256, n_head = 16, n_kv = 2, rows = 4, pool_rows = 160;
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);

        std::vector<float> hK(size_t(pool_rows) * n_kv * dim), hV(hK.size());
        std::vector<float> hQ(size_t(rows) * n_head * dim);
        for (float& x : hK) x = nd(rng);
        for (float& x : hV) x = nd(rng);
        for (float& x : hQ) x = nd(rng);

        Buffer dK(hK), dV(hV), dKn(size_t(pool_rows) * rb), dVn(size_t(pool_rows) * rb);
        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, dim, 0, pool_rows, s);
        ck(g::stream_synchronize(s));
        auto deq_k = dequant_pool_host(dKn.read<uint8_t>(size_t(pool_rows) * rb), pool_rows, n_kv, dim);
        auto deq_v = dequant_pool_host(dVn.read<uint8_t>(size_t(pool_rows) * rb), pool_rows, n_kv, dim);

        Buffer dQ(hQ), dOut(hQ.size() * 4);
        // sel_cap == 0 with sel_ids == nullptr (even with non-zero sel_count entries clamped to sel_cap)
        std::vector<int32_t> cnt_zero = {0, 0, 5, 17};
        Buffer dCntZero(cnt_zero.size() * 4);
        dCntZero.put(cnt_zero.data(), cnt_zero.size() * 4);
        std::vector<float> zeros(hQ.size(), 0.0f);
        std::vector<float> poison(hQ.size(), std::numeric_limits<float>::quiet_NaN());
        for (bool tc_on : {true, false}) {
            dOut.put(poison.data(), poison.size() * 4);
            p::q4_qsa_attend_nvfp4_tc(tc_on);
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   nullptr, 0, dCntZero.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
            p::q4_qsa_attend_nvfp4_tc(true);
            ck(g::stream_synchronize(s));
            bad += compare_abs(dOut.read(zeros.size()), zeros,
                               tc_on ? "qsa sel_cap=0 sel_ids=null (MMA)" : "qsa sel_cap=0 sel_ids=null (SIMT)",
                               0.0f);
        }

        // All-(-1) chunk 0 + valid chunk 1 (plus valid chunk 0 + all-(-1) chunk 1, and all-(-1) rows)
        const int sel_cap = 128;
        std::vector<int32_t> hCnt = {128, 128, 96, 64};
        std::vector<int32_t> hIds(size_t(rows) * size_t(sel_cap), -1);
        for (int i = 64; i < 128; ++i) hIds[0 * size_t(sel_cap) + size_t(i)] = (i * 5 + 3) % pool_rows;
        for (int i = 0; i < 64; ++i)   hIds[1 * size_t(sel_cap) + size_t(i)] = (i * 7 + 1) % pool_rows;
        auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, hCnt, sel_cap, rows, n_head, n_kv, dim, scale, 0);

        const size_t part_f = size_t(rows) * n_head * 2 * (dim + 2);
        Buffer dIds(hIds.size() * 4), dCnt(hCnt.size() * 4), dPart(part_f * 4);
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(hCnt.data(), hCnt.size() * 4);

        struct ChunkNegMode { bool use_part; bool tc_on; const char* lbl; };
        const ChunkNegMode modes[] = {
            {true,  true,  "qsa all-(-1) chunk0 + valid chunk1 (split)"},
            {false, true,  "qsa all-(-1) chunk0 + valid chunk1 (MMA)"},
            {false, false, "qsa all-(-1) chunk0 + valid chunk1 (SIMT)"},
        };
        for (const auto& m : modes) {
            dOut.put(poison.data(), poison.size() * 4);
            p::q4_qsa_attend_nvfp4_tc(m.tc_on);
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                                   dOut.as(), m.use_part ? dPart.as() : nullptr, m.use_part ? part_f : 0,
                                   dim, n_head, n_kv, rows, scale, 0, s);
            p::q4_qsa_attend_nvfp4_tc(true);
            ck(g::stream_synchronize(s));
            bad += compare_abs(dOut.read(ref.size()), ref, m.lbl, 2e-3f);
        }

        // Entry validation checks for null pointers & negative sel_cap
        bad += expect_invalid_arg([&]() {
            p::q4_qsa_attend_nvfp4(nullptr, dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
        }, "qsa validate null q");
        bad += expect_invalid_arg([&]() {
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                                   nullptr, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
        }, "qsa validate null out");
        bad += expect_invalid_arg([&]() {
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, nullptr,
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
        }, "qsa validate null sel_count");
        bad += expect_invalid_arg([&]() {
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), -1, dCnt.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
        }, "qsa validate negative sel_cap");
        bad += expect_invalid_arg([&]() {
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   nullptr, 16, dCnt.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
        }, "qsa validate sel_cap>0 with null sel_ids");
    }

    // Decode split path: rows=1, 4, 8; dim=256 G=8; dim=256 G=16; dim=128 G=8; plus neg ids + ring
    run_case(256, 16, 2, 1, 256, 256, {193}, 0, true, true, false, "qsa decode split (r=1 HD=256 G=8)", 2e-3f);
    run_case(256, 16, 2, 4, 256, 256, {0, 1, 64, 193}, 0, true, true, true, "qsa decode split (r=4 HD=256 G=8 neg)", 2e-3f);
    run_case(256, 16, 2, 8, 300, 256, {1, 17, 63, 64, 65, 128, 193, 256}, 89, true, true, false,
             "qsa decode split (r=8 HD=256 G=8 ring=89)", 2e-3f);
    run_case(256, 32, 2, 4, 256, 192, {0, 17, 65, 192}, 0, true, true, false, "qsa decode split (r=4 HD=256 G=16)", 2e-3f);
    run_case(128, 16, 2, 8, 256, 192, {0, 1, 16, 64, 65, 100, 150, 192}, 0, true, true, false,
             "qsa decode split (r=8 HD=128 G=8)", 2e-3f);

    // Non-MMA batch fallback: dim=128 G=8, dim=256 G=16, dim=48 G=4 (non-64-multiple)
    {
        std::vector<int32_t> lens20(20);
        for (int i = 0; i < 20; ++i) lens20[size_t(i)] = (i == 0) ? 0 : ((i * 11) % 140 + 1);
        run_case(128, 16, 2, 20, 200, 144, lens20, 0, true, true, true, "qsa batch fallback (HD=128 G=8)", 2e-3f);
        run_case(256, 32, 2, 20, 200, 144, lens20, 0, true, true, false, "qsa batch fallback (HD=256 G=16)", 2e-3f);
        run_case(48, 8, 2, 18, 120, 96, {0, 1, 5, 16, 32, 63, 64, 65, 96, 17, 29, 41, 53, 71, 83, 95, 12, 3},
                 0, true, true, false, "qsa batch fallback (HD=48 G=4 non-64)", 2e-3f);
    }

    // Fused decode gated path: q4_qsa_attend_nvfp4_gated_try vs q4_qsa_attend_nvfp4 + q4_mul_sigmoid_q8_1
    p::set_qsa_merge_gate_q8_for_test(1);
    for (int n_head : {16, 32}) {
        const int dim = 256, n_kv = 2, rows = 4, pool_rows = 220, sel_cap = 192;
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        std::vector<float> hK(size_t(pool_rows) * n_kv * dim), hV(hK.size());
        std::vector<float> hQ(size_t(rows) * n_head * dim), hQG(size_t(rows) * n_head * 2 * dim);
        for (float& x : hK) x = nd(rng);
        for (float& x : hV) x = nd(rng);
        for (float& x : hQ) x = nd(rng);
        for (float& x : hQG) x = nd(rng);

        std::vector<int32_t> hCnt = {0, 17, 65, 192};
        std::vector<int32_t> hIds(size_t(rows) * sel_cap, -1);
        for (int qi = 0; qi < rows; ++qi)
            for (int i = 0; i < hCnt[size_t(qi)]; ++i)
                hIds[size_t(qi) * sel_cap + i] = (i * 7 + qi * 11) % pool_rows;

        const int n_chunks = (sel_cap + 63) / 64;
        const size_t part_f = size_t(rows) * n_head * n_chunks * (dim + 2);
        const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);

        Buffer dK(hK), dV(hV), dKn(size_t(pool_rows) * rb), dVn(size_t(pool_rows) * rb);
        Buffer dQ(hQ), dQG(hQG), dIds(hIds.size() * 4), dCnt(hCnt.size() * 4);
        Buffer dPart(part_f * 4), dOutRef(hQ.size() * 4), dOutGot(hQ.size() * 4);
        Buffer dQ8Ref(q8_b), dQ8Got0(q8_b), dQ8Got1(q8_b);
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(hCnt.data(), hCnt.size() * 4);

        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, dim, 0, pool_rows, s);
        p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOutRef.as(), dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
        p::q4_mul_sigmoid_q8_1(dOutRef.as(), dQG.as(), dQ8Ref.ptr, dim, n_head, rows, s);

        const bool ok0 = p::q4_qsa_attend_nvfp4_gated_try(
            dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
            nullptr, dQG.as(), dQ8Got0.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
        const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(
            dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
            dOutGot.as(), dQG.as(), dQ8Got1.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
        ck(g::stream_synchronize(s));

        if (!ok0 || !ok1) {
            std::printf("  FAIL q4_qsa_attend_nvfp4_gated_try returned false (n_head=%d ok0=%d ok1=%d)\n",
                        n_head, int(ok0), int(ok1));
            ++bad;
        } else {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "qsa gated_try (n_head=%d out=null) q8", n_head);
            bad += compare_q8_bytes(dQ8Got0, dQ8Ref, q8_b, lbl);
            std::snprintf(lbl, sizeof(lbl), "qsa gated_try (n_head=%d out!=null) q8", n_head);
            bad += compare_q8_bytes(dQ8Got1, dQ8Ref, q8_b, lbl);
            std::snprintf(lbl, sizeof(lbl), "qsa gated_try (n_head=%d out!=null) fp32", n_head);
            bad += compare_abs(dOutGot.read(hQ.size()), dOutRef.read(hQ.size()), lbl, 1e-5f);
        }
    }
    p::set_qsa_merge_gate_q8_for_test(-1);

    return bad;
}

// 3. Dense causal / whole NVFP4 attention parity + two-piece ml_out merge_attn_piece.
int test_dense_attend_nvfp4(g::Stream s) {
    std::printf("[3/5] q4_attend_nvfp4 (causal, whole, at+room, ring, MMA/SIMT, ml_out+merge)\n");
    int bad = 0;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int dim = 256, n_kv = 2, T = 210;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    std::vector<float> hK(size_t(T) * n_kv * dim), hV(hK.size());
    for (float& x : hK) x = nd(rng);
    for (float& x : hV) x = nd(rng);

    Buffer dK(hK), dV(hV), dKn(size_t(T) * rb), dVn(size_t(T) * rb);
    p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, dim, 0, T, s);
    ck(g::stream_synchronize(s));
    auto deq_k = dequant_pool_host(dKn.read<uint8_t>(size_t(T) * rb), T, n_kv, dim);
    auto deq_v = dequant_pool_host(dVn.read<uint8_t>(size_t(T) * rb), T, n_kv, dim);

    const float scale = 1.0f / std::sqrt(float(dim));
    const size_t part_f = size_t(16) * 32 * 8 * (dim + 2);
    Buffer dPart(part_f * 4), dAt(sizeof(long long));

    struct DenseCase {
        int n_head; int pos; int rows; bool whole; bool use_at; int room; int ring; bool want_ml; bool tc_on; const char* lbl;
    };
    const DenseCase cases[] = {
        {16, 0,   1,  false, false, 0,   0,  true,  true,  "dense split causal (pos=0 r=1 G=8 ml)"},
        {16, 17,  4,  false, true,  128, 0,  true,  true,  "dense split causal at+room (pos=17 r=4)"},
        {16, 130, 4,  true,  false, 0,   0,  true,  true,  "dense split whole (pos=130 r=4 G=8 ml)"},
        {32, 17,  4,  false, true,  128, 0,  true,  true,  "dense split causal at+room (pos=17 r=4 G=16)"},
        {16, 0,   32, false, false, 0,   0,  false, true,  "dense batch MMA causal (pos=0 r=32 G=8)"},
        {16, 17,  64, false, false, 0,   0,  false, true,  "dense batch MMA causal (pos=17 r=64 G=8)"},
        {16, 130, 32, true,  false, 0,   0,  false, true,  "dense batch MMA whole (pos=130 r=32 G=8)"},
        {16, 17,  32, false, false, 0,   0,  true,  false, "dense batch SIMT causal (pos=17 r=32 G=8 ml)"},
        {32, 17,  32, false, false, 0,   0,  true,  true,  "dense batch SIMT causal (pos=17 r=32 G=16 ml)"},
        {16, 130, 32, false, true,  200, 0,  true,  true,  "dense batch SIMT at+room (pos=130 r=32 G=8)"},
        {16, -5,  12, true,  false, 0,   0,  true,  true,  "dense split whole pos<0 (pos=-5 r=12 ml)"},
        {16, -10, 28, true,  false, 0,   0,  false, true,  "dense batch MMA whole pos<0 (pos=-10 r=28)"},
        {16, -10, 28, true,  false, 0,   0,  true,  false, "dense batch SIMT whole pos<0 (pos=-10 r=28 ml)"},
        {16, -5,  3,  true,  false, 0,   0,  true,  true,  "dense n_valid<=0 all-empty (pos=-5 r=3 ml)"},
        {16, -2,  4,  false, false, 0,   0,  true,  true,  "dense split mixed n_valid<=0 (pos=-2 r=4 ml)"},
        {16, -2,  4,  false, false, 0,   0,  false, true,  "dense batch MMA mixed n_valid<=0 (pos=-2 r=4)"},
    };

    for (const auto& dc : cases) {
        std::vector<float> hQ(size_t(dc.rows) * dc.n_head * dim);
        for (float& x : hQ) x = nd(rng);
        std::vector<float> ref_ml;
        auto ref = ref_dense_fp64(hQ, deq_k, deq_v, dc.pos, dc.rows, dc.whole, dc.n_head, n_kv, dim, scale, dc.ring,
                                  dc.want_ml ? &ref_ml : nullptr);

        Buffer dQ(hQ), dOut(ref.size() * 4), dMl(std::max<size_t>(ref_ml.size() * 4, 64));
        std::vector<float> poison(ref.size(), std::numeric_limits<float>::quiet_NaN());
        dOut.put(poison.data(), poison.size() * 4);
        if (dc.use_at) {
            const long long pval = dc.pos;
            dAt.put(&pval, sizeof(pval));
        }

        // Force batch path for the MMA mixed n_valid<=0 case (rows=4 <= 16) by passing null part_buf.
        const bool force_batch = (!dc.want_ml && dc.pos < 0 && dc.rows <= 16);
        p::q4_qsa_attend_nvfp4_tc(dc.tc_on);
        p::q4_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                           dc.pos, dc.rows, dOut.as(), force_batch ? nullptr : dPart.as(),
                           force_batch ? 0 : part_f,
                           dim, dc.n_head, n_kv, scale, s,
                           dc.whole, dc.use_at ? dAt.as<long long>() : nullptr, dc.room, dc.ring,
                           dc.want_ml ? dMl.as() : nullptr);
        p::q4_qsa_attend_nvfp4_tc(true);
        ck(g::stream_synchronize(s));

        bad += compare_abs(dOut.read(ref.size()), ref, dc.lbl, 2e-3f);
        if (dc.want_ml) {
            char ml_lbl[128];
            std::snprintf(ml_lbl, sizeof(ml_lbl), "%s [ml_out]", dc.lbl);
            bad += compare_ml_out(dMl.read(ref_ml.size()), ref_ml, ml_lbl, 2e-3f);
        }
    }

    // Batch SIMT mixed n_valid<=0 with ml_out != nullptr (force batch by passing part_buf=nullptr)
    {
        const int n_head = 16, rows = 4, pos = -2;
        std::vector<float> hQ(size_t(rows) * n_head * dim);
        for (float& x : hQ) x = nd(rng);
        std::vector<float> ref_ml;
        auto ref = ref_dense_fp64(hQ, deq_k, deq_v, pos, rows, false, n_head, n_kv, dim, scale, 0, &ref_ml);
        Buffer dQ(hQ), dOut(ref.size() * 4), dMl(ref_ml.size() * 4);
        std::vector<float> poison(ref.size(), std::numeric_limits<float>::quiet_NaN());
        dOut.put(poison.data(), poison.size() * 4);
        p::q4_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                           pos, rows, dOut.as(), nullptr, 0,
                           dim, n_head, n_kv, scale, s, false, nullptr, 0, 0, dMl.as());
        ck(g::stream_synchronize(s));
        bad += compare_abs(dOut.read(ref.size()), ref, "dense batch SIMT mixed n_valid<=0 (pos=-2 r=4)", 2e-3f);
        bad += compare_ml_out(dMl.read(ref_ml.size()), ref_ml, "dense batch SIMT mixed n_valid<=0 [ml_out]", 2e-3f);
    }

    // Smaller head dims (dim = 48 non-64-multiple, dim = 128) on both split and batch paths
    for (int sub_dim : {48, 128}) {
        const int sub_n_head = 16, sub_T = 110;
        const float sub_scale = 1.0f / std::sqrt(float(sub_dim));
        const size_t sub_rb = p::kv_nvfp4_bytes_per_row(n_kv, sub_dim);
        std::vector<float> sK(size_t(sub_T) * n_kv * sub_dim), sV(sK.size());
        for (float& x : sK) x = nd(rng);
        for (float& x : sV) x = nd(rng);

        Buffer dSK(sK), dSV(sV), dSKn(size_t(sub_T) * sub_rb), dSVn(size_t(sub_T) * sub_rb);
        p::q4_kv_store_nvfp4(dSK.as(), dSV.as(), dSKn.as<uint8_t>(), dSVn.as<uint8_t>(), n_kv, sub_dim, 0, sub_T, s);
        ck(g::stream_synchronize(s));
        auto sdeq_k = dequant_pool_host(dSKn.read<uint8_t>(size_t(sub_T) * sub_rb), sub_T, n_kv, sub_dim);
        auto sdeq_v = dequant_pool_host(dSVn.read<uint8_t>(size_t(sub_T) * sub_rb), sub_T, n_kv, sub_dim);

        for (int rows : {4, 24}) {
            const int pos = 73;
            std::vector<float> hQ(size_t(rows) * sub_n_head * sub_dim);
            for (float& x : hQ) x = nd(rng);
            std::vector<float> ref_ml;
            auto ref = ref_dense_fp64(hQ, sdeq_k, sdeq_v, pos, rows, false, sub_n_head, n_kv, sub_dim, sub_scale, 0, &ref_ml);
            Buffer dQ(hQ), dOut(ref.size() * 4), dMl(ref_ml.size() * 4);
            p::q4_attend_nvfp4(dQ.as(), dSKn.as<uint8_t>(), dSVn.as<uint8_t>(),
                               pos, rows, dOut.as(), dPart.as(), part_f,
                               sub_dim, sub_n_head, n_kv, sub_scale, s, false, nullptr, 0, 0, dMl.as());
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "dense HD=%d %s (pos=%d r=%d)", sub_dim,
                          rows <= 16 ? "split" : "batch", pos, rows);
            bad += compare_abs(dOut.read(ref.size()), ref, lbl, 2e-3f);
            std::snprintf(lbl, sizeof(lbl), "dense HD=%d %s [ml_out]", sub_dim, rows <= 16 ? "split" : "batch");
            bad += compare_ml_out(dMl.read(ref_ml.size()), ref_ml, lbl, 2e-3f);
        }
    }

    // Entry validation checks for null q / out
    {
        Buffer dDummy(dim * 16 * 4);
        bad += expect_invalid_arg([&]() {
            p::q4_attend_nvfp4(nullptr, dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               0, 1, dDummy.as(), nullptr, 0, dim, 16, n_kv, scale, s);
        }, "dense validate null q");
        bad += expect_invalid_arg([&]() {
            p::q4_attend_nvfp4(dDummy.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               0, 1, nullptr, nullptr, 0, dim, 16, n_kv, scale, s);
        }, "dense validate null out");
    }

    // Ring wrap-around dense test (ring = 73, total virtual keys = 175)
    {
        const int ring = 73, n_head = 16;
        Buffer dKnR(size_t(ring) * rb), dVnR(size_t(ring) * rb);
        p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKnR.as<uint8_t>(), dVnR.as<uint8_t>(), n_kv, dim, 0, ring, s);
        ck(g::stream_synchronize(s));
        auto deq_kr = dequant_pool_host(dKnR.read<uint8_t>(size_t(ring) * rb), ring, n_kv, dim);
        auto deq_vr = dequant_pool_host(dVnR.read<uint8_t>(size_t(ring) * rb), ring, n_kv, dim);

        for (int rows : {4, 32}) {
            const int pos = 130;
            std::vector<float> hQ(size_t(rows) * n_head * dim);
            for (float& x : hQ) x = nd(rng);
            auto ref = ref_dense_fp64(hQ, deq_kr, deq_vr, pos, rows, false, n_head, n_kv, dim, scale, ring);
            Buffer dQ(hQ), dOut(ref.size() * 4);
            p::q4_attend_nvfp4(dQ.as(), dKnR.as<uint8_t>(), dVnR.as<uint8_t>(),
                               pos, rows, dOut.as(), dPart.as(), part_f,
                               dim, n_head, n_kv, scale, s, false, nullptr, 0, ring, nullptr);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "dense ring=%d causal (pos=%d r=%d)", ring, pos, rows);
            bad += compare_abs(dOut.read(ref.size()), ref, lbl, 2e-3f);
        }
    }

    // Two-piece split + merge_attn_piece matches single-pass q4_attend_nvfp4 (both split-K rows=5 and batch rows=24)
    for (int rows_m : {5, 24}) {
        const int n_head = 16;
        const int split = 97;  // non-16 / non-64 multiple split of T = 210
        std::vector<float> hQ(size_t(rows_m) * n_head * dim);
        for (float& x : hQ) x = nd(rng);

        Buffer dQ(hQ), dRef(hQ.size() * 4), dOut1(hQ.size() * 4), dOut2(hQ.size() * 4);
        Buffer dMl1(size_t(rows_m) * n_head * 2 * 4), dMl2(size_t(rows_m) * n_head * 2 * 4);

        // Single-pass reference
        p::q4_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                           T - rows_m, rows_m, dRef.as(), dPart.as(), part_f,
                           dim, n_head, n_kv, scale, s, false, nullptr, 0, 0, nullptr);
        // Piece 1: keys [0..split-1], all rows attend all `split` keys (whole = true)
        p::q4_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                           split - rows_m, rows_m, dOut1.as(), dPart.as(), part_f,
                           dim, n_head, n_kv, scale, s, true, nullptr, 0, 0, dMl1.as());
        // Piece 2: keys [split..T-1], causal starting at (T - rows_m) - split
        p::q4_attend_nvfp4(dQ.as(), dKn.as<uint8_t>() + size_t(split) * rb, dVn.as<uint8_t>() + size_t(split) * rb,
                           (T - rows_m) - split, rows_m, dOut2.as(), dPart.as(), part_f,
                           dim, n_head, n_kv, scale, s, false, nullptr, 0, 0, dMl2.as());
        p::merge_attn_piece(dOut1.as(), dMl1.as(), dOut2.as(), dMl2.as(), rows_m, n_head, dim, s);
        ck(g::stream_synchronize(s));

        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "dense 2-piece ml_out + merge_attn_piece (r=%d)", rows_m);
        bad += compare_abs(dOut1.read(hQ.size()), dRef.read(hQ.size()), lbl, 2e-3f);
    }

    return bad;
}

// 4. q4_kv_compact_all_layers with kv_mode = 2 (NVFP4): bit-exact multi-layer compaction.
int test_kv_compact_nvfp4(g::Stream s) {
    std::printf("[4/5] q4_kv_compact_all_layers (kv_mode=2 NVFP4, bit-exact)\n");
    int bad = 0;
    std::mt19937 rng(777);

    for (int head_dim : {128, 256}) {
        const int n_layers = 4, n_kv = 2, total_rows = 32;
        const int64_t pos0 = 13;
        const int n_keep = 5;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, head_dim);
        const size_t layer_b = size_t(total_rows) * rb;

        p::Q4CommitPath path{};
        const uint8_t src_idx[5] = {0, 2, 4, 5, 7};
        for (int i = 0; i < n_keep; ++i) path.idx[i] = src_idx[i];

        std::vector<std::vector<uint8_t>> refK(static_cast<size_t>(n_layers)), refV(static_cast<size_t>(n_layers));
        std::vector<Buffer*> dKs, dVs;
        std::vector<p::Q4KvCompactLayer> h_layers(static_cast<size_t>(n_layers));

        for (int l = 0; l < n_layers; ++l) {
            refK[size_t(l)].resize(layer_b);
            refV[size_t(l)].resize(layer_b);
            for (size_t i = 0; i < layer_b; ++i) {
                refK[size_t(l)][i] = uint8_t(rng() & 0xFFu);
                refV[size_t(l)][i] = uint8_t(rng() & 0xFFu);
            }
            auto* bk = new Buffer(layer_b);
            auto* bv = new Buffer(layer_b);
            bk->put(refK[size_t(l)].data(), layer_b);
            bv->put(refV[size_t(l)].data(), layer_b);
            dKs.push_back(bk);
            dVs.push_back(bv);
            h_layers[size_t(l)].k_primary = bk->ptr;
            h_layers[size_t(l)].v_primary = bv->ptr;

            for (int step = 1; step < n_keep; ++step) {
                const int src = int(path.idx[step]);
                if (src == step) continue;
                std::memcpy(refK[size_t(l)].data() + size_t(pos0 + step) * rb,
                            refK[size_t(l)].data() + size_t(pos0 + src) * rb, rb);
                std::memcpy(refV[size_t(l)].data() + size_t(pos0 + step) * rb,
                            refV[size_t(l)].data() + size_t(pos0 + src) * rb, rb);
            }
        }

        Buffer d_layers(h_layers.size() * sizeof(p::Q4KvCompactLayer));
        d_layers.put(h_layers.data(), h_layers.size() * sizeof(p::Q4KvCompactLayer));

        p::q4_kv_compact_all_layers(d_layers.as<p::Q4KvCompactLayer>(), n_layers, /*kv_mode=*/2,
                                    n_kv, head_dim, /*q8_rs=*/0, pos0, n_keep, path, s);
        ck(g::stream_synchronize(s));

        for (int l = 0; l < n_layers; ++l) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "compact kv_mode=2 HD=%d layer=%d K", head_dim, l);
            bad += compare_bytes_exact(dKs[size_t(l)]->read<uint8_t>(layer_b), refK[size_t(l)], lbl);
            std::snprintf(lbl, sizeof(lbl), "compact kv_mode=2 HD=%d layer=%d V", head_dim, l);
            bad += compare_bytes_exact(dVs[size_t(l)]->read<uint8_t>(layer_b), refV[size_t(l)], lbl);
            delete dKs[size_t(l)];
            delete dVs[size_t(l)];
        }
    }

    return bad;
}

// 5. Metal 4 matmul2d streaming-union NVFP4 QSA attention (SPLIT_K=true decode & gated_try, plus MMA prefill guard).
int test_qsa_attend_nvfp4_union_mpp(g::Stream s) {
    std::printf("[5/5] q4_qsa_attend_union_split_mpp_nvfp4 (MPP ON vs FP64 ref & MPP OFF + prefill MMA)\n");
    int bad = 0;

    const char* prev_env = std::getenv("STRATA_METAL_QSA_MPP");
    const bool had_env = (prev_env != nullptr);
    const std::string saved_env = prev_env ? prev_env : "";
    auto restore_env = [&]() {
        if (had_env) setenv("STRATA_METAL_QSA_MPP", saved_env.c_str(), 1);
        else unsetenv("STRATA_METAL_QSA_MPP");
    };

    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 0.45f);

    bool mpp_active = false;

    // 5a. Exhaustive 256 x 16 = 4,096 (ue4m3_byte, e2m1_nibble) decode parity (tol=0.0):
    //     rows=256 prefill must stay on 1-dispatch MMA batch path; rows=16 x 16 exercises union_split_mpp_nvfp4.
    {
        const int dim = 256;
        const size_t hb = p::kv_nvfp4_bytes_per_head(dim);
        std::vector<uint8_t> hVn(size_t(256) * hb, 0);
        std::vector<float> refV(size_t(256) * size_t(dim), 0.0f);
        for (int c = 0; c < 256; ++c) {
            uint8_t* dst = hVn.data() + size_t(c) * hb;
            const float sc = p::kv_nvfp4_ue4m3_to_f32(uint8_t(c));
            for (int g = 0; g < 16; ++g) {
                dst[128 + g] = uint8_t(c);
                for (int pair = 0; pair < 8; ++pair) {
                    const uint8_t lo = uint8_t(pair * 2);
                    const uint8_t hi = uint8_t(pair * 2 + 1);
                    dst[g * 8 + pair] = uint8_t(lo | (hi << 4));
                    refV[size_t(c) * size_t(dim) + size_t(g * 16 + pair * 2)] = p::kv_nvfp4_e2m1_to_f32(lo) * sc;
                    refV[size_t(c) * size_t(dim) + size_t(g * 16 + pair * 2 + 1)] = p::kv_nvfp4_e2m1_to_f32(hi) * sc;
                }
            }
        }
        std::vector<uint8_t> hKnZero(size_t(256) * hb, 0);
        std::vector<float> hQZero(size_t(256) * size_t(dim), 0.0f);
        std::vector<int32_t> hIds(256), hCnt(256, 1);
        for (int c = 0; c < 256; ++c) hIds[size_t(c)] = c;

        Buffer dKnZ(hKnZero.size()), dVn(hVn.size()), dQ(hQZero), dIds(hIds.size() * 4), dCnt(hCnt.size() * 4);
        Buffer dOut(refV.size() * 4);
        const size_t part_f = size_t(16) * 1 * 1 * (dim + 2);
        Buffer dPart(part_f * 4);
        dKnZ.put(hKnZero.data(), hKnZero.size());
        dVn.put(hVn.data(), hVn.size());
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(hCnt.data(), hCnt.size() * 4);

        std::vector<float> poison(refV.size(), std::numeric_limits<float>::quiet_NaN());

        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        dOut.put(poison.data(), poison.size() * 4);
        const uint64_t b0 = g::metal::stats().dispatches;
        p::q4_qsa_attend_nvfp4(dQ.as(), dKnZ.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), 1, dCnt.as<int32_t>(),
                               dOut.as(), nullptr, 0, dim, 1, 1, 256, 1.0f, 0, s);
        const uint64_t b_disp = g::metal::stats().dispatches - b0;
        ck(g::stream_synchronize(s));
        if (b_disp != 1) {
            std::printf("  FAIL prefill rows=256 dispatched %llu kernels (want 1 MMA batch)\n",
                        static_cast<unsigned long long>(b_disp));
            ++bad;
        }
        bad += compare_abs(dOut.read(refV.size()), refV, "prefill MMA 4096 (c,nib) exact decode", 0.0f);

        dOut.put(poison.data(), poison.size() * 4);
        uint64_t s_disp = 0;
        for (int blk = 0; blk < 16; ++blk) {
            const uint64_t d0 = g::metal::stats().dispatches;
            p::q4_qsa_attend_nvfp4(dQ.as() + size_t(blk * 16) * dim, dKnZ.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>() + blk * 16, 1, dCnt.as<int32_t>() + blk * 16,
                                   dOut.as() + size_t(blk * 16) * dim, dPart.as(), part_f,
                                   dim, 1, 1, 16, 1.0f, 0, s);
            if (blk == 0) s_disp = g::metal::stats().dispatches - d0;
        }
        ck(g::stream_synchronize(s));
        std::printf("  [info] union_split_mpp_nvfp4 dispatches=%llu (3=MPP active, 2=fallback)\n",
                    static_cast<unsigned long long>(s_disp));
        mpp_active = (s_disp == 3);
        bad += compare_abs(dOut.read(refV.size()), refV, "mpp split 4096 (c,nib) exact decode", 0.0f);
    }

    // Shared realistic NVFP4 KV pool (2500 rows, n_kv=2, dim=256) + ring pool (ring=173).
    const int dim = 256, n_kv = 2, pool_rows = 2500, ring_rows = 173;
    const float scale = 1.0f / std::sqrt(float(dim));
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);

    std::vector<float> hK(size_t(pool_rows) * n_kv * dim), hV(hK.size());
    for (float& x : hK) x = nd(rng);
    for (float& x : hV) x = nd(rng);
    Buffer dK(hK), dV(hV), dKn(size_t(pool_rows) * rb), dVn(size_t(pool_rows) * rb);
    p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), n_kv, dim, 0, pool_rows, s);
    ck(g::stream_synchronize(s));
    auto deq_k = dequant_pool_host(dKn.read<uint8_t>(size_t(pool_rows) * rb), pool_rows, n_kv, dim);
    auto deq_v = dequant_pool_host(dVn.read<uint8_t>(size_t(pool_rows) * rb), pool_rows, n_kv, dim);

    Buffer dKnR(size_t(ring_rows) * rb), dVnR(size_t(ring_rows) * rb);
    p::q4_kv_store_nvfp4(dK.as(), dV.as(), dKnR.as<uint8_t>(), dVnR.as<uint8_t>(), n_kv, dim, 0, ring_rows, s);
    ck(g::stream_synchronize(s));
    auto deq_kr = dequant_pool_host(dKnR.read<uint8_t>(size_t(ring_rows) * rb), ring_rows, n_kv, dim);
    auto deq_vr = dequant_pool_host(dVnR.read<uint8_t>(size_t(ring_rows) * rb), ring_rows, n_kv, dim);

    enum class IdPattern { OverlapSorted, DisjointSorted, UnsortedDupNeg };

    auto build_ids = [&](int rows, int sel_cap, const std::vector<int32_t>& cnts,
                         IdPattern pat, int max_tok) -> std::vector<int32_t> {
        std::vector<int32_t> ids(size_t(rows) * size_t(sel_cap), -1);
        for (int qi = 0; qi < rows; ++qi) {
            const int cnt = std::min(cnts[size_t(qi)], sel_cap);
            int32_t* dst = ids.data() + size_t(qi) * size_t(sel_cap);
            if (cnt <= 0) continue;
            if (pat == IdPattern::OverlapSorted) {
                // Sorted idx_block=4 blocks with ~80% overlap across adjacent 4-query groups + tail.
                std::vector<int> chosen;
                chosen.reserve(size_t(cnt));
                const int n_full = cnt / 4;
                const int rem = cnt % 4;
                const int n_blk = std::max(1, (max_tok - rem) / 4);
                std::vector<int> blks;
                const int shared = (n_full * 4) / 5;
                for (int b = 0; b < shared && b < n_blk; ++b) blks.push_back((b * n_blk) / std::max(1, n_full + 4));
                for (int b = 0; int(blks.size()) < n_full && b < n_blk; ++b) {
                    const int cand = (b * 7 + (qi & 3) * 3 + (qi >> 2) * 5) % n_blk;
                    blks.push_back(cand);
                }
                std::sort(blks.begin(), blks.end());
                blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
                for (int b = 0; int(blks.size()) < n_full && b < n_blk; ++b) {
                    if (!std::binary_search(blks.begin(), blks.end(), b)) {
                        blks.push_back(b);
                        std::sort(blks.begin(), blks.end());
                    }
                }
                blks.resize(size_t(std::min<int>(n_full, int(blks.size()))));
                for (int b : blks) {
                    for (int t = 0; t < 4; ++t) chosen.push_back(b * 4 + t);
                }
                const int tail0 = std::max(0, max_tok - rem);
                for (int t = 0; t < rem; ++t) chosen.push_back(tail0 + t);
                std::sort(chosen.begin(), chosen.end());
                chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
                for (int t = 0; int(chosen.size()) < cnt && t < max_tok; ++t) {
                    if (!std::binary_search(chosen.begin(), chosen.end(), t)) {
                        chosen.push_back(t);
                        std::sort(chosen.begin(), chosen.end());
                    }
                }
                for (int i = 0; i < cnt; ++i) dst[i] = chosen[size_t(i)];
            } else if (pat == IdPattern::DisjointSorted) {
                // Strictly increasing AND completely disjoint across the 4 queries in each group (mod 4).
                const int slot = qi & 3;
                for (int i = 0; i < cnt; ++i) dst[i] = (i * 4 + slot) % max_tok;
                std::sort(dst, dst + cnt);
                int w = 0;
                for (int i = 0; i < cnt; ++i) {
                    if (w == 0 || dst[i] != dst[w - 1]) dst[w++] = dst[i];
                }
                for (int i = w; i < cnt; ++i) dst[i] = (dst[std::max(0, w - 1)] + (i - w + 1));
                for (int i = 0; i < cnt; ++i) {
                    if (dst[i] >= max_tok) dst[i] = max_tok - cnt + i;
                }
            } else {
                // Deliberately unsorted + duplicate + negative (-1) entries to force `!use_union` fallback.
                for (int i = 0; i < cnt; ++i) {
                    if (qi % 4 == 3 && i < 32) {
                        dst[i] = -1;  // all-(-1) first 32-token tile
                    } else if (i % 17 == 5) {
                        dst[i] = -1;
                    } else if (i % 13 == 3 && i > 0) {
                        dst[i] = dst[i - 1];  // duplicate
                    } else {
                        dst[i] = ((cnt - 1 - i) * 19 + qi * 11) % max_tok;
                    }
                }
            }
        }
        return ids;
    };

    auto run_mpp_vs_ref_and_off = [&](int n_head, int rows, int sel_cap, const std::vector<int32_t>& cnts,
                                      IdPattern pat, int ring, bool test_gated, const char* label,
                                      size_t part_override = 0) {
        const int max_tok = (ring > 0) ? (ring * 5 + 37) : pool_rows;
        auto hIds = build_ids(rows, sel_cap, cnts, pat, max_tok);
        std::vector<int32_t> eff_cnts(static_cast<size_t>(rows), 0);
        for (int qi = 0; qi < rows; ++qi) eff_cnts[size_t(qi)] = std::max(0, std::min(cnts[size_t(qi)], sel_cap));

        std::vector<float> hQ(size_t(rows) * size_t(n_head) * size_t(dim));
        for (float& x : hQ) x = nd(rng);

        const auto& rk = (ring > 0) ? deq_kr : deq_k;
        const auto& rv = (ring > 0) ? deq_vr : deq_v;
        const Buffer& bKn = (ring > 0) ? dKnR : dKn;
        const Buffer& bVn = (ring > 0) ? dVnR : dVn;

        auto ref = ref_qsa_fp64(hQ, rk, rv, hIds, eff_cnts, sel_cap, rows, n_head, n_kv, dim, scale, ring);

        const int n_chunks = std::max(1, (sel_cap + 63) / 64);
        const size_t full_part_f = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim + 2);
        const size_t part_f = part_override ? part_override : full_part_f;

        Buffer dQ(hQ), dIds(hIds.size() * 4), dCnt(cnts.size() * 4);
        Buffer dPart(std::max<size_t>(full_part_f, part_f) * 4);
        Buffer dOutOn(ref.size() * 4), dOutOff(ref.size() * 4);
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(cnts.data(), cnts.size() * 4);
        std::vector<float> poison(ref.size(), std::numeric_limits<float>::quiet_NaN());

        // MPP OFF fallback
        dOutOff.put(poison.data(), poison.size() * 4);
        setenv("STRATA_METAL_QSA_MPP", "0", 1);
        p::q4_qsa_attend_nvfp4(dQ.as(), bKn.as<uint8_t>(), bVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOutOff.as(), dPart.as(), full_part_f,
                               dim, n_head, n_kv, rows, scale, ring, s);

        // MPP ON
        dOutOn.put(poison.data(), poison.size() * 4);
        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        p::q4_qsa_attend_nvfp4(dQ.as(), bKn.as<uint8_t>(), bVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOutOn.as(), dPart.as(), part_f,
                               dim, n_head, n_kv, rows, scale, ring, s);
        ck(g::stream_synchronize(s));

        auto got_on = dOutOn.read(ref.size());
        auto got_off = dOutOff.read(ref.size());
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "%s [vs FP64]", label);
        bad += compare_abs(got_on, ref, lbl, 2e-3f);
        std::snprintf(lbl, sizeof(lbl), "%s [vs MPP=0]", label);
        bad += compare_abs(got_on, got_off, lbl, 2e-3f);

        if (test_gated && rows <= 16) {
            p::set_qsa_merge_gate_q8_for_test(1);
            std::vector<float> hQG(size_t(rows) * size_t(n_head) * 2 * size_t(dim));
            for (float& x : hQG) x = nd(rng);
            const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);
            Buffer dQG(hQG), dQ8Ref(q8_b), dQ8On0(q8_b), dQ8On1(q8_b), dOutG(ref.size() * 4);
            dOutG.put(poison.data(), poison.size() * 4);

            p::q4_mul_sigmoid_q8_1(dOutOn.as(), dQG.as(), dQ8Ref.ptr, dim, n_head, rows, s);

            setenv("STRATA_METAL_QSA_MPP", "1", 1);
            const bool ok0 = p::q4_qsa_attend_nvfp4_gated_try(
                dQ.as(), bKn.as<uint8_t>(), bVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                nullptr, dQG.as(), dQ8On0.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, ring, s);
            const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(
                dQ.as(), bKn.as<uint8_t>(), bVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                dOutG.as(), dQG.as(), dQ8On1.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, ring, s);
            ck(g::stream_synchronize(s));
            p::set_qsa_merge_gate_q8_for_test(-1);

            if (!ok0 || !ok1) {
                std::printf("  FAIL %s gated_try returned false (ok0=%d ok1=%d)\n", label, int(ok0), int(ok1));
                ++bad;
            } else {
                std::snprintf(lbl, sizeof(lbl), "%s [gated out=null q8]", label);
                bad += compare_q8_bytes(dQ8On0, dQ8Ref, q8_b, lbl);
                std::snprintf(lbl, sizeof(lbl), "%s [gated out!=null q8]", label);
                bad += compare_q8_bytes(dQ8On1, dQ8Ref, q8_b, lbl);
                std::snprintf(lbl, sizeof(lbl), "%s [gated fp32 vs on]", label);
                bad += compare_abs(dOutG.read(ref.size()), got_on, lbl, 1e-5f);
            }
        }
    };

    // 5b. Decode SPLIT_K = true across rows = 1, 2, 3, 4, 8, 16 (both attend & gated_try)
    for (int rows : {1, 2, 3, 4, 8, 16}) {
        std::vector<int32_t> cnts(static_cast<size_t>(rows), 0);
        const int pat_len[6] = {33, 64, 129, 256, 31, 193};
        for (int i = 0; i < rows; ++i) cnts[size_t(i)] = pat_len[i % 6];
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "mpp decode overlap r=%d", rows);
        run_mpp_vs_ref_and_off(16, rows, 256, cnts, IdPattern::OverlapSorted, 0, true, lbl);
    }

    // 5c. Prefill rows > 16 MMA batch path (rows = 17, 32, 64, 128 + G=1 and G=4) under STRATA_METAL_QSA_MPP=1
    for (int rows : {17, 32, 64, 128}) {
        std::vector<int32_t> cnts(static_cast<size_t>(rows), 0);
        const int pat_len[8] = {0, 1, 31, 32, 33, 64, 129, 256};
        for (int i = 0; i < rows; ++i) cnts[size_t(i)] = pat_len[i % 8];
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "mpp prefill overlap r=%d", rows);
        run_mpp_vs_ref_and_off(16, rows, 256, cnts, IdPattern::OverlapSorted, 0, false, lbl);
    }
    run_mpp_vs_ref_and_off(2, 21, 128, std::vector<int32_t>(21, 97), IdPattern::OverlapSorted, 0, false,
                           "mpp prefill G=1 r=21");
    run_mpp_vs_ref_and_off(8, 21, 128, std::vector<int32_t>(21, 97), IdPattern::OverlapSorted, 0, false,
                           "mpp prefill G=4 r=21");

    // 5d. Edge cases: sel_count = 0, 1, 31, 32, 33, 2051 (+ >sel_cap clamp), disjoint, unsorted/dup/neg, ring > 0!
    // Mixed -5, 0, 1, 31, 32, 33 (including negative sel_count, q0==0 in a 4-query Split-K group AND all-zero group)
    run_mpp_vs_ref_and_off(16, 8, 64, {-5, 1, 31, 32, 0, -5, 0, 0}, IdPattern::OverlapSorted, 0, true,
                           "mpp decode edge cnt={-5,1,31,32,0,-5,0,0}");
    run_mpp_vs_ref_and_off(16, 4, 64, {31, 32, 33, 1}, IdPattern::DisjointSorted, 0, true,
                           "mpp decode disjoint cnt={31,32,33,1}");
    run_mpp_vs_ref_and_off(16, 20, 64,
                           {-5, 0, 1, 31, 32, 33, 0, 0, 0, 33, 32, 31, 1, -5, 31, 33, 32, 1, 0, 33},
                           IdPattern::DisjointSorted, 0, false, "mpp prefill disjoint edge+neg cnts");

    // Large non-4-aligned sel_cap = 2051 (+ sel_count > sel_cap clamping + compact 8-split scratch buffer)
    {
        const int sel_cap = 2051;
        const size_t compact_part = size_t(4) * 16 * 8 * (dim + 2);  // sized for n_splits=8 (< n_chunks=33)
        run_mpp_vs_ref_and_off(16, 4, sel_cap, {2051, 2051, 2060, 1025}, IdPattern::OverlapSorted, 0, true,
                               "mpp decode sel_cap=2051 (8-split scratch)", mpp_active ? compact_part : 0);
        run_mpp_vs_ref_and_off(16, 20, sel_cap, std::vector<int32_t>(20, 2051), IdPattern::OverlapSorted, 0, false,
                               "mpp prefill sel_cap=2051 r=20");
    }

    // Disjoint 4-way union on decode & prefill (maximum unique KV tiles per group)
    run_mpp_vs_ref_and_off(16, 8, 256, {256, 256, 256, 256, 128, 64, 33, 17}, IdPattern::DisjointSorted, 0, true,
                           "mpp decode disjoint r=8 cap=256");
    run_mpp_vs_ref_and_off(16, 24, 256, std::vector<int32_t>(24, 200), IdPattern::DisjointSorted, 0, false,
                           "mpp prefill disjoint r=24 cap=256");

    // Unsorted + duplicate + negative (-1) sel_ids (forces `!sorted_ok` per-row fallback!)
    run_mpp_vs_ref_and_off(16, 8, 192, {0, 17, 65, 96, 33, 128, 192, 64}, IdPattern::UnsortedDupNeg, 0, true,
                           "mpp decode unsorted+dup+neg (!sorted_ok)");
    run_mpp_vs_ref_and_off(16, 20, 192,
                           {0, 1, 31, 32, 33, 64, 96, 192, 17, 65, 128, 32, 0, 48, 100, 192, 15, 31, 63, 191},
                           IdPattern::UnsortedDupNeg, 0, false, "mpp prefill unsorted+dup+neg (!sorted_ok)");

    // Ring > 0 wrap-around (sorted union + unsorted fallback, decode & prefill)
    run_mpp_vs_ref_and_off(16, 8, 256, {0, 1, 31, 32, 33, 128, 193, 256}, IdPattern::OverlapSorted, ring_rows, true,
                           "mpp decode ring=173 sorted");
    run_mpp_vs_ref_and_off(16, 24, 256, std::vector<int32_t>(24, 193), IdPattern::OverlapSorted, ring_rows, false,
                           "mpp prefill ring=173 sorted");
    run_mpp_vs_ref_and_off(16, 4, 192, {33, 96, 128, 64}, IdPattern::UnsortedDupNeg, ring_rows, true,
                           "mpp decode ring=173 unsorted");

    // 5e. Escape hatch: q4_qsa_attend_nvfp4_tc(false) must bypass MPP on prefill, decode split, AND gated_try
    {
        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        const int n_head = 16, sel_cap = 128;

        // Prefill rows = 20 -> SIMT batch fallback (1 dispatch)
        {
            const int rows = 20;
            std::vector<int32_t> cnts(static_cast<size_t>(rows), 97);
            auto hIds = build_ids(rows, sel_cap, cnts, IdPattern::OverlapSorted, pool_rows);
            std::vector<float> hQ(size_t(rows) * n_head * dim);
            for (float& x : hQ) x = nd(rng);
            auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, cnts, sel_cap, rows, n_head, n_kv, dim, scale, 0);
            Buffer dQ(hQ), dIds(hIds.size() * 4), dCnt(cnts.size() * 4), dOut(ref.size() * 4);
            dIds.put(hIds.data(), hIds.size() * 4);
            dCnt.put(cnts.data(), cnts.size() * 4);
            p::q4_qsa_attend_nvfp4_tc(false);
            const uint64_t d0 = g::metal::stats().dispatches;
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                                   dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
            const uint64_t disp = g::metal::stats().dispatches - d0;
            p::q4_qsa_attend_nvfp4_tc(true);
            ck(g::stream_synchronize(s));
            if (disp != 1) {
                std::printf("  FAIL tc=false prefill escape hatch dispatched %llu kernels (want 1)\n",
                            static_cast<unsigned long long>(disp));
                ++bad;
            }
            bad += compare_abs(dOut.read(ref.size()), ref, "mpp tc=false prefill escape hatch [vs FP64]", 2e-3f);
        }

        // Decode rows = 4 + gated_try -> scalar split + merge fallback (2 dispatches each)
        {
            const int rows = 4;
            std::vector<int32_t> cnts = {33, 64, 97, 128};
            auto hIds = build_ids(rows, sel_cap, cnts, IdPattern::OverlapSorted, pool_rows);
            std::vector<float> hQ(size_t(rows) * n_head * dim), hQG(size_t(rows) * n_head * 2 * dim);
            for (float& x : hQ) x = nd(rng);
            for (float& x : hQG) x = nd(rng);
            auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, cnts, sel_cap, rows, n_head, n_kv, dim, scale, 0);
            const size_t part_f = size_t(rows) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);
            Buffer dQ(hQ), dQG(hQG), dIds(hIds.size() * 4), dCnt(cnts.size() * 4);
            Buffer dPart(part_f * 4), dOut(ref.size() * 4), dOutG(ref.size() * 4), dQ8Ref(q8_b), dQ8Got(q8_b);
            dIds.put(hIds.data(), hIds.size() * 4);
            dCnt.put(cnts.data(), cnts.size() * 4);

            p::set_qsa_merge_gate_q8_for_test(1);
            p::q4_qsa_attend_nvfp4_tc(false);
            const uint64_t d0 = g::metal::stats().dispatches;
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                                   dOut.as(), dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
            const uint64_t disp_dec = g::metal::stats().dispatches - d0;

            const uint64_t g0 = g::metal::stats().dispatches;
            const bool ok_g = p::q4_qsa_attend_nvfp4_gated_try(
                dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                dOutG.as(), dQG.as(), dQ8Got.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
            const uint64_t disp_gated = g::metal::stats().dispatches - g0;
            p::q4_qsa_attend_nvfp4_tc(true);
            p::set_qsa_merge_gate_q8_for_test(-1);
            p::q4_mul_sigmoid_q8_1(dOut.as(), dQG.as(), dQ8Ref.ptr, dim, n_head, rows, s);
            ck(g::stream_synchronize(s));

            if (disp_dec != 2 || !ok_g || disp_gated != 2) {
                std::printf("  FAIL tc=false decode escape hatch disp_dec=%llu ok_g=%d disp_gated=%llu (want 2, 1, 2)\n",
                            static_cast<unsigned long long>(disp_dec), int(ok_g),
                            static_cast<unsigned long long>(disp_gated));
                ++bad;
            }
            bad += compare_abs(dOut.read(ref.size()), ref, "mpp tc=false decode escape hatch [vs FP64]", 2e-3f);
            bad += compare_abs(dOutG.read(ref.size()), ref, "mpp tc=false gated escape hatch [vs FP64]", 2e-3f);
            bad += compare_q8_bytes(dQ8Got, dQ8Ref, q8_b, "mpp tc=false gated escape hatch [q8]");
        }
    }

    // 5f. Non-16-byte-aligned sel_ids pointer with sel_cap % 4 == 0 (verifies aligned4 guard avoids unaligned int4 loads)
    {
        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        const int n_head = 16, sel_cap = 64;
        for (int rows : {4, 20}) {
            std::vector<int32_t> cnts(static_cast<size_t>(rows), 64);
            auto hIds = build_ids(rows, sel_cap, cnts, IdPattern::OverlapSorted, pool_rows);
            std::vector<int32_t> hIdsShifted(hIds.size() + 1, -1);
            std::memcpy(hIdsShifted.data() + 1, hIds.data(), hIds.size() * 4);
            std::vector<float> hQ(size_t(rows) * n_head * dim);
            for (float& x : hQ) x = nd(rng);
            auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, cnts, sel_cap, rows, n_head, n_kv, dim, scale, 0);
            const size_t part_f = size_t(rows) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
            Buffer dQ(hQ), dIds(hIdsShifted.size() * 4), dCnt(cnts.size() * 4), dPart(part_f * 4), dOut(ref.size() * 4);
            dIds.put(hIdsShifted.data(), hIdsShifted.size() * 4);
            dCnt.put(cnts.data(), cnts.size() * 4);
            p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                                   dIds.as<int32_t>() + 1, sel_cap, dCnt.as<int32_t>(),
                                   dOut.as(), rows <= 16 ? dPart.as() : nullptr, rows <= 16 ? part_f : 0,
                                   dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "mpp unaligned sel_ids+1 r=%d [vs FP64]", rows);
            bad += compare_abs(dOut.read(ref.size()), ref, lbl, 2e-3f);
        }
    }

    // 5g. Metal Graph / ICB capture (>=4 dispatches) + qsa_mpp_store() growth (n_kv=8, r=16 -> 512 KiB retired) + replay
    {
        setenv("STRATA_METAL_QSA_MPP", "1", 1);
        const int rows = 4, n_head = 16, sel_cap = 256;
        std::vector<int32_t> cnts = {64, 129, 193, 256};
        auto hIds = build_ids(rows, sel_cap, cnts, IdPattern::OverlapSorted, pool_rows);
        const size_t q_n = size_t(rows) * n_head * dim;
        const size_t part_f = size_t(rows) * n_head * ((sel_cap + 63) / 64) * (dim + 2);
        const size_t q8_b = k::native_q8_1_bytes(n_head * dim, rows);

        Buffer dQ(q_n * 4), dQG(2 * q_n * 4), dIds(hIds.size() * 4), dCnt(cnts.size() * 4);
        Buffer dPart(part_f * 4), dOutCap(q_n * 4), dOutGCap(q_n * 4), dQ8Cap(q8_b), dQ8Ref(q8_b);
        dIds.put(hIds.data(), hIds.size() * 4);
        dCnt.put(cnts.data(), cnts.size() * 4);

        p::set_qsa_merge_gate_q8_for_test(1);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        // 3 dispatches (attend) + 3 dispatches (gated_try) = 6 dispatches >= 4 -> exercises Metal ICB segment!
        p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOutCap.as(), dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
        const bool cap_ok = p::q4_qsa_attend_nvfp4_gated_try(
            dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(), dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
            dOutGCap.as(), dQG.as(), dQ8Cap.ptr, dPart.as(), part_f, dim, n_head, n_kv, rows, scale, 0, s);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));
        p::set_qsa_merge_gate_q8_for_test(-1);
        if (!cap_ok) {
            std::printf("  FAIL mpp graph capture gated_try returned false\n");
            ++bad;
        }

        // Grow qsa_mpp_store() via decode rows=16, n_kv=8 (qh_b=512 KiB > prior 128 KiB), moving captured qh into `retired`!
        {
            const int grow_rows = 16, grow_n_kv = 8, grow_n_head = 16, grow_cap = 32;
            const size_t grow_rb = p::kv_nvfp4_bytes_per_row(grow_n_kv, dim);
            const size_t grow_part_f = size_t(grow_rows) * grow_n_head * 1 * (dim + 2);
            std::vector<int32_t> gCnt(static_cast<size_t>(grow_rows), grow_cap);
            std::vector<int32_t> gIds(size_t(grow_rows) * grow_cap, 0);
            for (int qi = 0; qi < grow_rows; ++qi)
                for (int i = 0; i < grow_cap; ++i) gIds[size_t(qi) * grow_cap + i] = i;
            std::vector<float> gQ(size_t(grow_rows) * grow_n_head * dim, 0.1f);
            std::vector<uint8_t> gKv(size_t(grow_cap) * grow_rb, 0);
            Buffer dGQ(gQ), dGKn(gKv.size()), dGVn(gKv.size()), dGIds(gIds.size() * 4);
            Buffer dGCnt(gCnt.size() * 4), dGPart(grow_part_f * 4), dGOut(gQ.size() * 4);
            dGKn.put(gKv.data(), gKv.size());
            dGVn.put(gKv.data(), gKv.size());
            dGIds.put(gIds.data(), gIds.size() * 4);
            dGCnt.put(gCnt.data(), gCnt.size() * 4);
            p::q4_qsa_attend_nvfp4(dGQ.as(), dGKn.as<uint8_t>(), dGVn.as<uint8_t>(),
                                   dGIds.as<int32_t>(), grow_cap, dGCnt.as<int32_t>(),
                                   dGOut.as(), dGPart.as(), grow_part_f, dim, grow_n_head, grow_n_kv, grow_rows, scale, 0, s);
            ck(g::stream_synchronize(s));
        }

        // Replay captured graph twice with fresh Q/QG inputs and verify against CPU FP64 ref + fresh Q8_1!
        std::vector<float> poison(q_n, std::numeric_limits<float>::quiet_NaN());
        for (int rep = 0; rep < 2; ++rep) {
            std::vector<float> hQ(q_n), hQG(2 * q_n);
            for (float& x : hQ) x = nd(rng);
            for (float& x : hQG) x = nd(rng);
            auto ref = ref_qsa_fp64(hQ, deq_k, deq_v, hIds, cnts, sel_cap, rows, n_head, n_kv, dim, scale, 0);
            dQ.put(hQ.data(), hQ.size() * 4);
            dQG.put(hQG.data(), hQG.size() * 4);
            dOutCap.put(poison.data(), poison.size() * 4);
            dOutGCap.put(poison.data(), poison.size() * 4);

            ck(g::graph_launch(gx, s));
            p::q4_mul_sigmoid_q8_1(dOutCap.as(), dQG.as(), dQ8Ref.ptr, dim, n_head, rows, s);
            ck(g::stream_synchronize(s));

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "mpp graph+retire replay rep=%d attend [vs FP64]", rep);
            bad += compare_abs(dOutCap.read(q_n), ref, lbl, 2e-3f);
            std::snprintf(lbl, sizeof(lbl), "mpp graph+retire replay rep=%d gated fp32", rep);
            bad += compare_abs(dOutGCap.read(q_n), dOutCap.read(q_n), lbl, 1e-5f);
            std::snprintf(lbl, sizeof(lbl), "mpp graph+retire replay rep=%d gated q8", rep);
            bad += compare_q8_bytes(dQ8Cap, dQ8Ref, q8_b, lbl);
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
    }

    restore_env();
    return bad;
}

// 6. 64K-scale QSA MMA A/B microbenchmark: Q8_0 vs NVFP4 (Qwen4 64K prefill geometry).
void bench_qsa_64k_q8_vs_nvfp4(g::Stream s) {
    std::printf("[bench] 64K QSA MMA A/B: Q8_0 vs NVFP4 (rows=512 sel_cap=2048 n_ctx=65536 HD=256 G=8)\n");
    const int rows = 512, sel_cap = 2048, n_ctx = 65536, dim = 256, n_head = 16, n_kv = 2;
    const int idx_block = 4;
    const int n_blocks = n_ctx / idx_block;
    const int sel_blocks = sel_cap / idx_block;
    const float scale = 1.0f / std::sqrt(float(dim));

    std::mt19937 rng(202604);
    std::vector<float> hQ(size_t(rows) * size_t(n_head) * size_t(dim));
    for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = float(int(rng() & 255u) - 128) * 0.01f;

    // 4-token block-aligned random scatter sel_ids (matching QSA idx_block=4)
    std::vector<int32_t> hIds(size_t(rows) * size_t(sel_cap));
    std::vector<int32_t> hCnt(size_t(rows), sel_cap);
    for (int qi = 0; qi < rows; ++qi) {
        int32_t* dst = hIds.data() + size_t(qi) * size_t(sel_cap);
        for (int b = 0; b < sel_blocks; ++b) {
            const int blk = int(rng() % uint32_t(n_blocks));
            const int base = blk * idx_block;
            dst[b * 4 + 0] = base + 0;
            dst[b * 4 + 1] = base + 1;
            dst[b * 4 + 2] = base + 2;
            dst[b * 4 + 3] = base + 3;
        }
    }

    // Realistic non-uniform KV bytes for both formats (populated on host, zero store overhead in timed loop)
    const size_t q8_rs = size_t(n_kv) * size_t(dim);
    const size_t q8_ss = size_t(n_kv) * size_t(dim / 32);
    const size_t nv4_rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);

    std::vector<int8_t> hKc(size_t(n_ctx) * q8_rs), hVc(size_t(n_ctx) * q8_rs);
    std::vector<uint16_t> hKs(size_t(n_ctx) * q8_ss), hVs(size_t(n_ctx) * q8_ss);
    std::vector<uint8_t> hKn(size_t(n_ctx) * nv4_rb), hVn(size_t(n_ctx) * nv4_rb);

    uint32_t st = 0x12345678u;
    auto fast_u32 = [&]() -> uint32_t {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return st;
    };
    for (size_t i = 0; i < hKc.size(); i += 4) {
        const uint32_t r0 = fast_u32(), r1 = fast_u32();
        std::memcpy(hKc.data() + i, &r0, 4);
        std::memcpy(hVc.data() + i, &r1, 4);
    }
    for (size_t i = 0; i < hKs.size(); ++i) {
        hKs[i] = uint16_t(0x2800u + (fast_u32() & 0x07FFu));
        hVs[i] = uint16_t(0x2800u + (fast_u32() & 0x07FFu));
    }
    for (size_t row = 0; row < size_t(n_ctx); ++row) {
        for (int h = 0; h < n_kv; ++h) {
            uint8_t* pk = hKn.data() + (row * size_t(n_kv) + size_t(h)) * 144;
            uint8_t* pv = hVn.data() + (row * size_t(n_kv) + size_t(h)) * 144;
            for (int i = 0; i < 128; i += 4) {
                const uint32_t r0 = fast_u32(), r1 = fast_u32();
                std::memcpy(pk + i, &r0, 4);
                std::memcpy(pv + i, &r1, 4);
            }
            for (int g = 0; g < 16; ++g) {
                pk[128 + g] = uint8_t(0x18u + (fast_u32() & 0x2Fu));
                pv[128 + g] = uint8_t(0x18u + (fast_u32() & 0x2Fu));
            }
        }
    }

    Buffer dQ(hQ), dOut(hQ.size() * 4), dIds(hIds.size() * 4), dCnt(hCnt.size() * 4);
    Buffer dKc(hKc.size()), dVc(hVc.size()), dKs(hKs.size() * 2), dVs(hVs.size() * 2);
    Buffer dKn(hKn.size()), dVn(hVn.size());
    dIds.put(hIds.data(), hIds.size() * 4);
    dCnt.put(hCnt.data(), hCnt.size() * 4);
    dKc.put(hKc.data(), hKc.size());
    dVc.put(hVc.data(), hVc.size());
    dKs.put(hKs.data(), hKs.size() * 2);
    dVs.put(hVs.data(), hVs.size() * 2);
    dKn.put(hKn.data(), hKn.size());
    dVn.put(hVn.data(), hVn.size());

    p::Kvq8 kq8{dKc.as<int8_t>(), dKs.as<uint16_t>(), q8_rs, q8_ss};
    p::Kvq8 vq8{dVc.as<int8_t>(), dVs.as<uint16_t>(), q8_rs, q8_ss};

    constexpr int kWarmup = 3, kIters = 10;
    for (int i = 0; i < kWarmup; ++i) {
        p::q4_qsa_attend(dQ.as(), nullptr, nullptr, kq8, vq8,
                         dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                         dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
    }
    ck(g::stream_synchronize(s));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        p::q4_qsa_attend(dQ.as(), nullptr, nullptr, kq8, vq8,
                         dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                         dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
    }
    ck(g::stream_synchronize(s));
    const double q8_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

    for (int i = 0; i < kWarmup; ++i) {
        p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
    }
    ck(g::stream_synchronize(s));
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        p::q4_qsa_attend_nvfp4(dQ.as(), dKn.as<uint8_t>(), dVn.as<uint8_t>(),
                               dIds.as<int32_t>(), sel_cap, dCnt.as<int32_t>(),
                               dOut.as(), nullptr, 0, dim, n_head, n_kv, rows, scale, 0, s);
    }
    ck(g::stream_synchronize(s));
    const double nv4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / kIters;

    const double q8_bytes = 2.0 * rows * sel_cap * n_kv * (dim + dim / 16.0);
    const double nv4_bytes = 2.0 * rows * sel_cap * n_kv * 144.0;
    std::printf("  q8_0  : %7.3f ms/call (eff %.1f GB/s)\n", q8_ms, q8_bytes / (q8_ms * 1e6));
    std::printf("  nvfp4 : %7.3f ms/call (eff %.1f GB/s)\n", nv4_ms, nv4_bytes / (nv4_ms * 1e6));
    std::printf("  ratio : %.3fx (nvfp4 vs q8_0; >1.0x = nvfp4 faster)\n", q8_ms / nv4_ms);
}

}  // namespace

int main() {
    g::Stream s;
    ck(g::stream_create(&s));
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    int bad = 0;
    bad += test_kv_store_bit_exact(s);
    bad += test_qsa_attend_nvfp4(s);
    bad += test_dense_attend_nvfp4(s);
    bad += test_kv_compact_nvfp4(s);
    bad += test_qsa_attend_nvfp4_union_mpp(s);
    if (bad == 0) bench_qsa_64k_q8_vs_nvfp4(s);
    g::metal::set_optimize(prev_opt);
    ck(g::stream_destroy(s));
    if (bad == 0) {
        std::printf("ALL qwen4_kv_nvfp4_parity TESTS PASSED\n");
    } else {
        std::printf("FAIL: %d errors in qwen4_kv_nvfp4_parity\n", bad);
    }
    return bad ? 1 : 0;
}
