// metal/poly_tests/qsa_prefill_v3_parity.cpp - Metal GPU parity & safety tests for QSA Prefill V3 / V3-Fast,
// Score V3 / V4 (monotonic uint16_t), Top-K V3 U16, STRATA_METAL_QSA_TOPK_PART_RELEASE (Apple9/M4 + Apple10),
// and end-to-end --kv nvfp4 compatibility.
#include "test_utils.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

uint16_t cpu_encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? uint16_t(0u) : uint16_t(1u);
    }
    const float clamped = std::min(sc, 65504.0f);
    const _Float16 h = _Float16(clamped);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return uint16_t(1u + uint32_t(bits));
}

float cpu_decode_qsa_score_u16(uint16_t u) {
    if (u == 0u) return -INFINITY;
    const uint16_t bits = uint16_t(u - 1u);
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return float(h);
}

void cpu_qsa_topk_u16_ref(const std::vector<uint16_t>& h_sc, int stride, int top_blocks, int idx_block,
                          const std::vector<int64_t>& row_pos, int sel_cap,
                          std::vector<int32_t>& ref_cnt, std::vector<int32_t>& ref_ids) {
    const int rows = int(row_pos.size());
    ref_cnt.assign(size_t(rows), 0);
    ref_ids.assign(size_t(rows) * size_t(std::max(1, sel_cap)), 0);
    struct Item {
        uint16_t key;
        int32_t blk;
    };
    std::vector<Item> items;
    std::vector<int32_t> chosen;
    for (int r = 0; r < rows; ++r) {
        const int64_t n_kv = std::max<int64_t>(0, row_pos[size_t(r)] + 1);
        const int64_t nv = n_kv / int64_t(idx_block);
        const int64_t n_tail = n_kv - nv * int64_t(idx_block);
        const size_t base = size_t(r) * size_t(sel_cap);
        if (nv <= int64_t(top_blocks)) {
            const int out_cnt = std::max(0, std::min<int>(int(n_kv), sel_cap));
            ref_cnt[size_t(r)] = out_cnt;
            for (int j = 0; j < out_cnt; ++j) ref_ids[base + size_t(j)] = j;
            continue;
        }
        const int64_t nv_eff = std::min<int64_t>(nv, int64_t(stride));
        if (nv_eff <= int64_t(top_blocks)) {
            const int total_full = int(nv_eff * int64_t(idx_block));
            const int out_cnt = std::max(0, std::min<int>(total_full + int(n_tail), sel_cap));
            const int full_emit = std::min(total_full, out_cnt);
            for (int j = 0; j < full_emit; ++j) ref_ids[base + size_t(j)] = j;
            for (int t = 0; full_emit + t < out_cnt; ++t) {
                ref_ids[base + size_t(full_emit + t)] = int32_t(nv * int64_t(idx_block) + t);
            }
            ref_cnt[size_t(r)] = out_cnt;
            continue;
        }
        items.resize(size_t(nv_eff));
        const size_t sc_base = size_t(r) * size_t(stride);
        for (int64_t b = 0; b < nv_eff; ++b) {
            const uint16_t k = std::min<uint16_t>(uint16_t(32767u), h_sc[sc_base + size_t(b)]);
            items[size_t(b)] = {k, int32_t(b)};
        }
        std::partial_sort(items.begin(), items.begin() + top_blocks, items.end(),
                          [](const Item& a, const Item& b) {
                              if (a.key != b.key) return a.key > b.key;
                              return a.blk < b.blk;
                          });
        chosen.resize(size_t(top_blocks));
        for (int k = 0; k < top_blocks; ++k) chosen[size_t(k)] = items[size_t(k)].blk;
        std::sort(chosen.begin(), chosen.end());
        const int total_full = top_blocks * idx_block;
        const int out_cnt = std::max(0, std::min<int>(total_full + int(n_tail), sel_cap));
        int out_i = 0;
        for (int32_t b : chosen) {
            for (int j = 0; j < idx_block && out_i < out_cnt; ++j) {
                ref_ids[base + size_t(out_i++)] = b * idx_block + j;
            }
        }
        for (int64_t j = 0; j < n_tail && out_i < out_cnt; ++j) {
            ref_ids[base + size_t(out_i++)] = int32_t(nv * int64_t(idx_block) + j);
        }
        ref_cnt[size_t(r)] = out_cnt;
    }
}

int verify_topk_strict_vs_cpu(const std::vector<int32_t>& got_cnt, const std::vector<int32_t>& got_ids,
                              const std::vector<int32_t>& ref_cnt, const std::vector<int32_t>& ref_ids,
                              int rows, int sel_cap, const char* label) {
    int errs = 0;
    for (int r = 0; r < rows; ++r) {
        if (got_cnt[size_t(r)] != ref_cnt[size_t(r)]) {
            if (errs < 4) {
                std::printf("[FAIL] %s row=%d count got=%d ref=%d\n", label, r, got_cnt[size_t(r)], ref_cnt[size_t(r)]);
            }
            ++errs;
            continue;
        }
        const int n = ref_cnt[size_t(r)];
        const size_t base = size_t(r) * size_t(sel_cap);
        for (int j = 0; j < n; ++j) {
            if (got_ids[base + size_t(j)] != ref_ids[base + size_t(j)]) {
                if (errs < 4) {
                    std::printf("[FAIL] %s row=%d idx=%d got=%d ref=%d\n",
                                label, r, j, got_ids[base + size_t(j)], ref_ids[base + size_t(j)]);
                }
                ++errs;
                break;
            }
        }
    }
    return errs;
}

int test_compile_all_kernels() {
    struct PipeSpec {
        const char* name;
        uint32_t min_threads;
    };
    const PipeSpec mpp_specs[] = {
        {"q4_qsa_pack_idx_q",                             256u},
        {"q4_qsa_score_mpp_16x64_u16",                    128u},
        {"q4_qsa_score_mpp_16x64_f16idx_u16",             128u},
        {"q4_qsa_score_mpp_64x64_sg4_u16",                128u},
        {"q4_qsa_score_mpp_64x64_sg4_f16idx_u16",         128u},
        {"q4_qsa_score_mpp_64x64_sg4_f16idx_devk_u16",    128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_u16",             128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_u16",      128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16", 128u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8",               256u},
        {"q4_qsa_attend_batch_v3_mpp_f16_8",              256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8",            256u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8_nopfx",         256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8_nopfx",      256u},
    };
    int bad = 0;
    const std::string& src = md::qsa_mpp_source();
    if (src.empty()) {
        std::printf("[FAIL] compile-check: qsa_mpp_source() is empty\n");
        return 1;
    }
    for (const auto& sp : mpp_specs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_qsa_mpp", src.c_str(), sp.name, err);
        if (!pipe) {
            std::printf("[FAIL] compile %s: %s\n", sp.name, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pipe);
        if (mt < sp.min_threads) {
            std::printf("[FAIL] max_threads %s: got %u need %u\n", sp.name, mt, sp.min_threads);
            ++bad;
        }
    }
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    if (!p::q4_qsa_score_v3_u16_ready(/*f16_idx=*/false) ||
        !p::q4_qsa_score_v3_u16_ready(/*f16_idx=*/true)) {
        std::printf("[FAIL] q4_qsa_score_v3_u16_ready(false/true) returned false\n");
        ++bad;
    }
    g::metal::set_optimize(prev_opt);

    if (bad == 0) {
        std::printf("[PASS] compile-check: %zu/%zu qsa_mpp V3/V4 kernels + topk_u16_small_4/2pass ready\n",
                    std::size(mpp_specs), std::size(mpp_specs));
    }
    return bad;
}

int test_qsa_prefill_v3_and_fast_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_prefill_v3_for_test(-1);
            md::set_qsa_prefill_v3_fast_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 0) Policy & override checks (default OFF unless explicitly set via env).
    {
        auto check_flag = [&](const char* env_name, bool (*getter)() noexcept, void (*setter)(int) noexcept) {
            const char* env = std::getenv(env_name);
            const bool expect_on = (env != nullptr && std::strcmp(env, "1") == 0);
            if (getter() != expect_on) {
                std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
                ++bad;
            }
            setter(1);
            if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
            setter(0);
            if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
            setter(-1);
            if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
        };
        check_flag("STRATA_METAL_QSA_PREFILL_V3", md::q4_qsa_prefill_v3_enabled, md::set_qsa_prefill_v3_for_test);
        check_flag("STRATA_METAL_QSA_PREFILL_V3_FAST", md::q4_qsa_prefill_v3_fast_enabled,
                   md::set_qsa_prefill_v3_fast_for_test);
    }

    constexpr int kDim = 256;
    constexpr int kNKv = 2;
    constexpr int kG = 8;
    constexpr int kNHead = kNKv * kG;
    constexpr int kCells = 384;
    constexpr int kRows = 37;
    constexpr int kCap = 259;
    constexpr float kMaxAbsTol = 5e-3f;
    constexpr double kMinCos = 0.99999;
    const int kv_elems = kNKv * kDim;
    const int kv_scales = kv_elems / 32;
    const float scale = 1.0f / std::sqrt(float(kDim));

    std::mt19937 rng(0x27A02026u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> k_src(size_t(kCells) * size_t(kv_elems));
    std::vector<float> v_src(size_t(kCells) * size_t(kv_elems));
    for (float& x : k_src) x = dist(rng);
    for (float& x : v_src) x = dist(rng);
    Buffer dk_src(k_src), dv_src(v_src);

    std::vector<_Float16> k_f16(k_src.size()), v_f16(v_src.size());
    std::vector<float> k_f16_deq(k_src.size()), v_f16_deq(v_src.size());
    for (size_t i = 0; i < k_src.size(); ++i) {
        k_f16[i] = _Float16(k_src[i]);
        v_f16[i] = _Float16(v_src[i]);
        k_f16_deq[i] = float(k_f16[i]);
        v_f16_deq[i] = float(v_f16[i]);
    }
    Buffer dk_f16(k_f16.size() * 2ULL), dv_f16(v_f16.size() * 2ULL);
    dk_f16.put(k_f16.data(), k_f16.size() * 2ULL);
    dv_f16.put(v_f16.data(), v_f16.size() * 2ULL);

    const size_t q8_c_bytes = size_t(kCells) * size_t(kv_elems);
    const size_t q8_s_bytes = size_t(kCells) * size_t(kv_scales) * 2ULL;
    Buffer kc(q8_c_bytes), ks(q8_s_bytes), vc(q8_c_bytes), vs(q8_s_bytes);
    p::store_q8(dk_src.as(), kc.as<int8_t>(), ks.as<uint16_t>(), kv_elems, 0, kCells, s);
    p::store_q8(dv_src.as(), vc.as<int8_t>(), vs.as<uint16_t>(), kv_elems, 0, kCells, s);
    ck(g::stream_synchronize(s));

    const auto kc_h = kc.read<int8_t>(q8_c_bytes);
    const auto vc_h = vc.read<int8_t>(q8_c_bytes);
    const auto ks_h = ks.read<uint16_t>(size_t(kCells) * size_t(kv_scales));
    const auto vs_h = vs.read<uint16_t>(size_t(kCells) * size_t(kv_scales));
    std::vector<float> k_q8_deq(k_src.size()), v_q8_deq(v_src.size());
    for (int r = 0; r < kCells; ++r) {
        for (int e = 0; e < kv_elems; ++e) {
            const size_t ci = size_t(r) * size_t(kv_elems) + size_t(e);
            const size_t si = size_t(r) * size_t(kv_scales) + size_t(e / 32);
            _Float16 sfk, sfv;
            std::memcpy(&sfk, &ks_h[si], 2);
            std::memcpy(&sfv, &vs_h[si], 2);
            k_q8_deq[ci] = float(kc_h[ci]) * float(sfk);
            v_q8_deq[ci] = float(vc_h[ci]) * float(sfv);
        }
    }
    const size_t nv4_hb = p::kv_nvfp4_bytes_per_head(kDim);
    const size_t nv4_bytes = size_t(kCells) * size_t(kNKv) * nv4_hb;
    Buffer dk_nv4(nv4_bytes), dv_nv4(nv4_bytes);
    p::q4_kv_store_nvfp4(dk_src.as(), dv_src.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                         kNKv, kDim, /*pos=*/0, kCells, s, /*ring=*/0);
    ck(g::stream_synchronize(s));

    const auto knv4_h = dk_nv4.read<uint8_t>(nv4_bytes);
    const auto vnv4_h = dv_nv4.read<uint8_t>(nv4_bytes);
    std::vector<float> k_nv4_deq(k_src.size()), v_nv4_deq(v_src.size());
    for (int r = 0; r < kCells; ++r) {
        for (int kvh = 0; kvh < kNKv; ++kvh) {
            const size_t src_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * nv4_hb;
            const size_t dst_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * size_t(kDim);
            p::kv_nvfp4_dequantize_head_host(knv4_h.data() + src_off, kDim, k_nv4_deq.data() + dst_off);
            p::kv_nvfp4_dequantize_head_host(vnv4_h.data() + src_off, kDim, v_nv4_deq.data() + dst_off);
        }
    }

    p::Kvq8 kq8_contig = {kc.as<int8_t>(), ks.as<uint16_t>(), size_t(kv_elems)};
    p::Kvq8 vq8_contig = {vc.as<int8_t>(), vs.as<uint16_t>(), size_t(kv_elems)};

    auto cpu_attend_ref = [&](const std::vector<float>& q_h,
                              const std::vector<float>& k_deq, const std::vector<float>& v_deq,
                              const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                              int rows, int sel_cap, int ring) -> std::vector<float> {
        std::vector<float> out(size_t(rows) * size_t(kNHead) * kDim, 0.0f);
        std::vector<double> logits, acc(kDim);
        std::vector<int> eff_cells;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            if (n <= 0) continue;
            eff_cells.clear();
            for (int j = 0; j < n; ++j) {
                int cell = ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                eff_cells.push_back(cell);
            }
            if (eff_cells.empty()) continue;
            logits.resize(eff_cells.size());
            for (int h = 0; h < kNHead; ++h) {
                const int kvh = h / kG;
                const float* qh = q_h.data() + (size_t(r) * size_t(kNHead) + size_t(h)) * kDim;
                double m = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < eff_cells.size(); ++j) {
                    const float* kh = k_deq.data() + (size_t(eff_cells[j]) * kNKv + size_t(kvh)) * kDim;
                    double dot = 0.0;
                    for (int d = 0; d < kDim; ++d) dot += double(qh[d]) * double(kh[d]);
                    const double sc = dot * double(scale);
                    logits[j] = sc;
                    if (sc > m) m = sc;
                }
                double l = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t j = 0; j < eff_cells.size(); ++j) {
                    const double w = std::exp(logits[j] - m);
                    l += w;
                    const float* vh = v_deq.data() + (size_t(eff_cells[j]) * kNKv + size_t(kvh)) * kDim;
                    for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * double(vh[d]);
                }
                const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
                float* oh = out.data() + (size_t(r) * size_t(kNHead) + size_t(h)) * kDim;
                for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
            }
        }
        return out;
    };

    auto check_attend = [&](const std::vector<float>& got, const std::vector<float>& ref,
                            const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                            int rows, int sel_cap, const char* label, float tol = kMaxAbsTol) -> int {
        int errs = 0;
        float max_abs = 0.0f;
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool has_nz = false;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            bool any_valid = false;
            for (int j = 0; j < n; ++j) {
                if (ids[size_t(r) * size_t(sel_cap) + size_t(j)] >= 0) {
                    any_valid = true;
                    break;
                }
            }
            const size_t row_off = size_t(r) * size_t(kNHead) * kDim;
            const size_t row_len = size_t(kNHead) * kDim;
            for (size_t i = 0; i < row_len; ++i) {
                const float gv = got[row_off + i];
                const float rv = ref[row_off + i];
                if (!std::isfinite(gv)) {
                    ++errs;
                    continue;
                }
                if (!any_valid) {
                    if (gv != 0.0f) ++errs;
                    continue;
                }
                has_nz = true;
                max_abs = std::max(max_abs, std::abs(gv - rv));
                dot += double(gv) * double(rv);
                ng += double(gv) * double(gv);
                nr += double(rv) * double(rv);
            }
        }
        const double cos_sim = has_nz
            ? ((ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0)
            : 1.0;
        if (max_abs > tol || cos_sim < kMinCos) ++errs;
        if (errs > 0) {
            std::printf("[FAIL] %s: max_abs=%g cos=%.7f errs=%d\n", label, max_abs, cos_sim, errs);
        }
        return errs;
    };

    // Comprehensive 37-row selection table covering empty pairs, half-empty pairs, sorted ascending across
    // tile boundaries (1..257), unsorted, duplicates, negatives, all-negatives, sel_count > sel_cap, and odd tail row 36.
    std::vector<int32_t> ids_h(size_t(kRows) * kCap, 0);
    std::vector<int32_t> cnt_h(size_t(kRows), 0);
    auto set_row = [&](int r, const std::vector<int32_t>& v, int override_cnt = -1) {
        const int n = std::min<int>(int(v.size()), kCap);
        cnt_h[size_t(r)] = (override_cnt >= 0) ? override_cnt : n;
        for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = v[size_t(j)];
    };
    auto seq_sorted = [&](int start, int n, int step = 1) {
        std::vector<int32_t> v;
        v.reserve(size_t(n));
        for (int j = 0; j < n; ++j) v.push_back((start + j * step) % kCells);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };
    set_row(0, {});
    set_row(1, {});
    set_row(2, {});
    set_row(3, seq_sorted(48, 33));
    set_row(4, seq_sorted(50, 33));
    set_row(5, {});
    set_row(6, seq_sorted(0, 128));
    set_row(7, seq_sorted(192, 33));
    set_row(8, {63});
    set_row(9, seq_sorted(100, 15));
    set_row(10, seq_sorted(20, 16));
    set_row(11, seq_sorted(28, 17));
    set_row(12, seq_sorted(48, 31));
    set_row(13, seq_sorted(52, 32));
    set_row(14, seq_sorted(48, 63));
    set_row(15, seq_sorted(48, 64));
    set_row(16, seq_sorted(40, 65));
    set_row(17, seq_sorted(44, 129));
    set_row(18, seq_sorted(10, 257));
    set_row(19, seq_sorted(10, 257), kCap + 19);  // sel_count > sel_cap clamp test!
    set_row(20, seq_sorted(0, 128, 2));
    set_row(21, seq_sorted(1, 128, 2));
    {
        std::vector<int32_t> a, b;
        int c = 63;
        for (int j = 0; j < 35; ++j) { a.push_back(c); c = (c + 73) % kCells; }
        c = 129;
        for (int j = 0; j < 67; ++j) { b.push_back(c); c = (c + 101) % kCells; }
        set_row(22, a);
        set_row(23, b);
    }
    set_row(24, {5, 5, 10, 10, 10, 63, 63, 64, 64, 65, 100, 100, 100, 120, 121, 122, 123, 124});
    set_row(25, {0, 0, 62, 63, 63, 64, 65, 65, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 80});
    set_row(26, {-1, 5, -1, 63, 64, -1, 100, 101, -5, 200});
    set_row(27, {-1, -2, -1, -1});
    set_row(28, {90, 80, 70, 64, 63, 62, 10, 5, 1, 200, 150, 140, 130, 120, 110, 100, 95});
    set_row(29, seq_sorted(50, 33));
    for (int r = 30; r < kRows; ++r) {
        const int cnts[] = {65, 17, 32, 129, 0, 1, 97};
        set_row(r, seq_sorted(32 + (r - 30) * 11, cnts[(r - 30) % 7]));
    }

    std::vector<float> q_h(size_t(kRows) * size_t(kNHead) * kDim);
    for (float& x : q_h) x = dist(rng);
    Buffer dq(q_h);
    // Offset sel_ids by +4 bytes in a separate buffer to test 4B-aligned ((ptr & 15) == 4) handling!
    std::vector<int32_t> ids_off4(1 + ids_h.size(), -99);
    std::memcpy(ids_off4.data() + 1, ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer d_ids_aligned(ids_h.size() * sizeof(int32_t));
    d_ids_aligned.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer d_ids_off4(ids_off4.size() * sizeof(int32_t));
    d_ids_off4.put(ids_off4.data(), ids_off4.size() * sizeof(int32_t));
    Buffer d_cnt(cnt_h.size() * sizeof(int32_t));
    d_cnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer d_out_v3(q_h.size() * sizeof(float));
    Buffer d_out_fast(q_h.size() * sizeof(float));

    const size_t part_big_floats = size_t(kNKv) * 256ULL * 8ULL * 256ULL / 2ULL;   // 2 MiB
    const size_t part_small_floats = size_t(kNKv) * 8ULL * 8ULL * 256ULL / 2ULL;  // 64 KiB (multi-chunk)
    Buffer d_part_big(part_big_floats * sizeof(float));
    Buffer d_part_small(part_small_floats * sizeof(float));

    const auto ref_q8_r0 = cpu_attend_ref(q_h, k_q8_deq, v_q8_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_q8_r200 = cpu_attend_ref(q_h, k_q8_deq, v_q8_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);
    const auto ref_f16_r0 = cpu_attend_ref(q_h, k_f16_deq, v_f16_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_f16_r200 = cpu_attend_ref(q_h, k_f16_deq, v_f16_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);
    const auto ref_nv4_r0 = cpu_attend_ref(q_h, k_nv4_deq, v_nv4_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_nv4_r200 = cpu_attend_ref(q_h, k_nv4_deq, v_nv4_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);

    // 1) Zero-alloc + parity across V3 (q8/f16/nvfp4, ring=0/200, big/small part_buf, 4B-aligned sel_ids) and V3-Fast.
    int v3_bad = 0;
    const size_t alloc_before = g::metal::current_allocated_bytes();
    const size_t store_before = md::q4_qsa_mpp_store_bytes();
    for (int kv_fmt : {1, 0, 2}) {
        const char* fmt_name = (kv_fmt == 1) ? "q8" : (kv_fmt == 2 ? "nvfp4" : "f16");
        for (int ring : {0, 200}) {
            for (int small_part : {0, 1}) {
                for (int off4 : {0, 1}) {
                    const uint16_t* k16 = (kv_fmt == 0) ? dk_f16.as<uint16_t>() : nullptr;
                    const uint16_t* v16 = (kv_fmt == 0) ? dv_f16.as<uint16_t>() : nullptr;
                    p::Kvq8 kq = (kv_fmt == 1) ? kq8_contig : p::Kvq8{};
                    p::Kvq8 vq = (kv_fmt == 1) ? vq8_contig : p::Kvq8{};
                    const int32_t* ids_ptr = off4 ? (d_ids_off4.as<int32_t>() + 1) : d_ids_aligned.as<int32_t>();
                    float* pb = small_part ? d_part_small.as() : d_part_big.as();
                    const size_t pf = small_part ? part_small_floats : part_big_floats;

                    md::set_qsa_prefill_v3_for_test(1);
                    md::set_qsa_prefill_v3_fast_for_test(0);
                    ck(g::memset_async(d_out_v3.ptr, 0xFF, q_h.size() * sizeof(float), s));
                    if (kv_fmt == 2) {
                        p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), ids_ptr, kCap,
                                               d_cnt.as<int32_t>(), d_out_v3.as(), pb, pf, kDim, kNHead, kNKv,
                                               kRows, scale, ring, s);
                    } else {
                        p::q4_qsa_attend(dq.as(), k16, v16, kq, vq, ids_ptr, kCap, d_cnt.as<int32_t>(),
                                         d_out_v3.as(), pb, pf, kDim, kNHead, kNKv, kRows, scale, ring, s);
                    }

                    md::set_qsa_prefill_v3_fast_for_test(1);
                    ck(g::memset_async(d_out_fast.ptr, 0xFF, q_h.size() * sizeof(float), s));
                    if (kv_fmt == 2) {
                        p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), ids_ptr, kCap,
                                               d_cnt.as<int32_t>(), d_out_fast.as(), pb, pf, kDim, kNHead, kNKv,
                                               kRows, scale, ring, s);
                    } else {
                        p::q4_qsa_attend(dq.as(), k16, v16, kq, vq, ids_ptr, kCap, d_cnt.as<int32_t>(),
                                         d_out_fast.as(), pb, pf, kDim, kNHead, kNKv, kRows, scale, ring, s);
                    }
                    ck(g::stream_synchronize(s));

                    const auto& ref = (kv_fmt == 1) ? (ring ? ref_q8_r200 : ref_q8_r0)
                                    : (kv_fmt == 2 ? (ring ? ref_nv4_r200 : ref_nv4_r0)
                                                   : (ring ? ref_f16_r200 : ref_f16_r0));
                    const auto got_v3 = d_out_v3.read(q_h.size());
                    const auto got_fast = d_out_fast.read(q_h.size());
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "v3 %s r=%d sm=%d off4=%d",
                                  fmt_name, ring, small_part, off4);
                    v3_bad += check_attend(got_v3, ref, ids_h, cnt_h, kRows, kCap, lbl);
                    std::snprintf(lbl, sizeof(lbl), "v3_fast %s r=%d sm=%d off4=%d",
                                  fmt_name, ring, small_part, off4);
                    v3_bad += check_attend(got_fast, ref, ids_h, cnt_h, kRows, kCap, lbl);
                    // V3-Fast vs V3 must agree tightly (identical math; nopfx merely skips ring modulo).
                    float diff_vf = 0.0f;
                    for (size_t i = 0; i < got_v3.size(); ++i) {
                        diff_vf = std::max(diff_vf, std::abs(got_fast[i] - got_v3[i]));
                    }
                    if (diff_vf > 1e-6f) {
                        std::printf("[FAIL] v3_fast vs v3 %s r=%d sm=%d off4=%d: max_diff=%g\n",
                                    fmt_name, ring, small_part, off4, diff_vf);
                        ++v3_bad;
                    }
                }
            }
        }
    }
    const size_t alloc_after = g::metal::current_allocated_bytes();
    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (alloc_after != alloc_before || store_after != store_before) {
        std::printf("[FAIL] prefill_v3 zero_alloc with part_buf: alloc_delta=%zd store_delta=%zd\n",
                    static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before),
                    static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++v3_bad;
    }

    // 2) Negative alignment guards: misaligned sel_ids (+2 B) or NVFP4 pools (+2 B) must reject cleanly in raw V3.
    {
        const auto* mis_ids = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_ids_aligned.ptr) + 2);
        const auto* mis_k_nv4 = reinterpret_cast<const uint8_t*>(dk_nv4.ptr) + 2;
        const auto* mis_v_nv4 = reinterpret_cast<const uint8_t*>(dv_nv4.ptr) + 2;
        if (md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq8_contig, vq8_contig, mis_ids, kCap,
                                     d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                     kDim, kNHead, kNKv, kRows, scale, 0, s)) {
            std::printf("[FAIL] prefill_v3 failed to reject 2B-misaligned sel_ids\n");
            ++v3_bad;
        }
        if (md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), mis_ids, kCap,
                                           d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s) ||
            md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), mis_k_nv4, dv_nv4.as<uint8_t>(), d_ids_aligned.as<int32_t>(),
                                           kCap, d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s) ||
            md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_nv4.as<uint8_t>(), mis_v_nv4, d_ids_aligned.as<int32_t>(),
                                           kCap, d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s)) {
            std::printf("[FAIL] prefill_v3 nvfp4 failed to reject 2B-misaligned sel_ids or NVFP4 pool\n");
            ++v3_bad;
        }
    }

    // 3) 2-segment KV CoW guard: when has_cow == true (non-null QsaKv2Seg with pfx_len > 0) and
    //    QSA_PREFILL_V3=1 (and _FAST=1), q4_qsa_attend_nvfp4 must bypass single-segment V3 and fall
    //    through cleanly to the 2-segment CoW kernel.
    {
        constexpr int kPfxLen = 192;
        static_assert(kPfxLen > 0 && kPfxLen < kCells);
        const size_t pfx_bytes = size_t(kPfxLen) * size_t(kNKv) * nv4_hb;
        const size_t sfx_bytes = size_t(kCells - kPfxLen) * size_t(kNKv) * nv4_hb;
        Buffer dk_pfx(pfx_bytes), dv_pfx(pfx_bytes), dk_sfx(sfx_bytes), dv_sfx(sfx_bytes);
        dk_pfx.put(knv4_h.data(), pfx_bytes);
        dv_pfx.put(vnv4_h.data(), pfx_bytes);
        dk_sfx.put(knv4_h.data() + pfx_bytes, sfx_bytes);
        dv_sfx.put(vnv4_h.data() + pfx_bytes, sfx_bytes);

        p::QsaKv2Seg cow_pfx{};
        cow_pfx.k_nvfp4 = dk_pfx.as<uint8_t>();
        cow_pfx.v_nvfp4 = dv_pfx.as<uint8_t>();
        cow_pfx.pfx_len = kPfxLen;

        Buffer d_out_cow_off(q_h.size() * sizeof(float));
        Buffer d_out_cow_v3(q_h.size() * sizeof(float));
        md::set_qsa_prefill_v3_for_test(0);
        md::set_qsa_prefill_v3_fast_for_test(0);
        ck(g::memset_async(d_out_cow_off.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                               d_ids_aligned.as<int32_t>(), kCap, d_cnt.as<int32_t>(),
                               d_out_cow_off.as(), d_part_big.as(), part_big_floats,
                               kDim, kNHead, kNKv, kRows, scale, /*ring=*/0, s, &cow_pfx);

        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);
        ck(g::memset_async(d_out_cow_v3.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                               d_ids_aligned.as<int32_t>(), kCap, d_cnt.as<int32_t>(),
                               d_out_cow_v3.as(), d_part_big.as(), part_big_floats,
                               kDim, kNHead, kNKv, kRows, scale, /*ring=*/0, s, &cow_pfx);
        ck(g::stream_synchronize(s));

        const auto got_cow_off = d_out_cow_off.read(q_h.size());
        const auto got_cow_v3 = d_out_cow_v3.read(q_h.size());
        v3_bad += check_attend(got_cow_v3, ref_nv4_r0, ids_h, cnt_h, kRows, kCap, "v3_nvfp4_cow_bypass");
        float max_diff = 0.0f;
        for (size_t i = 0; i < got_cow_off.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(got_cow_v3[i] - got_cow_off[i]));
        }
        if (max_diff != 0.0f) {
            std::printf("[FAIL] v3_nvfp4_cow_bypass: V3=1 diverged from CoW baseline (max_diff=%g)\n", max_diff);
            ++v3_bad;
        }
    }

    std::printf("[%s] test_qsa_prefill_v3_and_fast_parity (q8/f16/nvfp4, ring=0/200, multi-chunk, off4, nopfx, cow-bypass, 0 B alloc; %d failures)\n",
                v3_bad == 0 ? "PASS" : "FAIL", v3_bad);
    bad += v3_bad;
    return bad;
}

int test_qsa_score_v3_v4_and_topk_u16_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_score_v3_for_test(-1);
            md::set_qsa_score_v4_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 0) Policy & override checks + CPU uint16 encoder edge invariants.
    {
        auto check_flag = [&](const char* env_name, bool (*getter)() noexcept, void (*setter)(int) noexcept) {
            const char* env = std::getenv(env_name);
            const bool expect_on = (env != nullptr && std::strcmp(env, "1") == 0);
            if (getter() != expect_on) {
                std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
                ++bad;
            }
            setter(1);
            if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
            setter(0);
            if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
            setter(-1);
            if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
        };
        check_flag("STRATA_METAL_QSA_SCORE_V3", p::q4_metal_qsa_score_v3_enabled, p::set_qsa_score_v3_for_test);
        check_flag("STRATA_METAL_QSA_SCORE_V4", md::qsa_score_v4_enabled, md::set_qsa_score_v4_for_test);

        if (cpu_encode_qsa_score_u16(-0.0f, false) != 1u ||
            cpu_encode_qsa_score_u16(+0.0f, false) != 1u ||
            cpu_encode_qsa_score_u16(std::numeric_limits<float>::quiet_NaN(), false) != 0u ||
            cpu_encode_qsa_score_u16(-1.0f, false) != 0u ||
            cpu_encode_qsa_score_u16(1.0f, true) != 0u ||
            cpu_encode_qsa_score_u16(INFINITY, false) != 0x7C00u) {
            std::printf("[FAIL] cpu_encode_qsa_score_u16 boundary check\n");
            ++bad;
        }
    }

    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    constexpr int kMaxRows = 130;
    constexpr int kMaxBlocksCap = 16384;
    constexpr int kMaxStrideCap = 16392;

    auto next_unit = [](uint32_t& st) -> float {
        st ^= st << 13u;
        st ^= st >> 17u;
        st ^= st << 5u;
        return (float(st & 0xFFFFFFu) * (1.0f / 8388608.0f)) - 1.0f;
    };
    uint32_t k_state = 0x27B01234u;
    std::vector<float> h_q(size_t(kMaxRows) * kIdxHeads * kIdxDim);
    for (float& x : h_q) x = 0.55f * (next_unit(k_state) + next_unit(k_state));
    std::vector<float> h_pool_f32_base(size_t(kMaxBlocksCap) * kIdxDim);
    for (float& x : h_pool_f32_base) x = 0.45f * (next_unit(k_state) + next_unit(k_state));
    std::vector<uint16_t> h_pool_f16_base(h_pool_f32_base.size());
    for (size_t i = 0; i < h_pool_f32_base.size(); ++i) {
        _Float16 h = _Float16(h_pool_f32_base[i]);
        std::memcpy(&h_pool_f16_base[i], &h, 2);
    }

    Buffer diq(h_q);
    const size_t qh_scratch_bytes = size_t((kMaxRows + 63) & ~63) * kIdxHeads * kIdxDim * 2ULL;
    const size_t qh_chunked_bytes = 64ULL * kIdxHeads * kIdxDim * 2ULL;
    Buffer d_qh_scratch(qh_scratch_bytes);
    Buffer d_qh_chunked(qh_chunked_bytes);
    Buffer dsc_v3(size_t(kMaxRows) * size_t(kMaxStrideCap) * 2ULL + 16ULL);
    Buffer dsc_v4(size_t(kMaxRows) * size_t(kMaxStrideCap) * 2ULL + 16ULL);
    Buffer dsc_f32(size_t(kMaxRows) * size_t(kMaxBlocksCap) * 4ULL);
    Buffer dat(8);

    auto compare_u16_vs_f32 = [&](const std::vector<uint16_t>& got_u16, const std::vector<float>& ref_f32,
                                  int rows, int max_blocks, int stride_u16, int stride_f32,
                                  int64_t base_pos, bool uniform_committed, const char* label) -> int {
        int mm = 0;
        for (int t = 0; t < rows; ++t) {
            const int64_t nv = uniform_committed ? (base_pos / int64_t(kIdxBlock))
                                                 : ((base_pos + int64_t(t) + 1) / int64_t(kIdxBlock));
            for (int b = 0; b < max_blocks; ++b) {
                const uint16_t gu = got_u16[size_t(t) * size_t(stride_u16) + size_t(b)];
                const float rf = ref_f32[size_t(t) * size_t(stride_f32) + size_t(b)];
                if (int64_t(b) >= nv) {
                    if (gu != 0u) {
                        if (mm < 4) std::printf("[FAIL] %s t=%d b=%d masked expected 0 got %u\n", label, t, b, gu);
                        ++mm;
                    }
                } else {
                    if (gu < 1u || gu > 0x7C00u) {
                        if (mm < 4) std::printf("[FAIL] %s t=%d b=%d unmasked out-of-range u16=%u\n", label, t, b, gu);
                        ++mm;
                        continue;
                    }
                    const float df = cpu_decode_qsa_score_u16(gu);
                    const float err = std::abs(df - rf);
                    if (!std::isfinite(df) || err > 2e-2f * (1.0f + std::abs(rf))) {
                        if (mm < 4) {
                            std::printf("[FAIL] %s t=%d b=%d u16=%u deq=%g ref=%g err=%g\n",
                                        label, t, b, gu, df, rf, err);
                        }
                        ++mm;
                    }
                }
            }
        }
        return mm;
    };

    // 1) Strict 0-byte allocation check across Score V3, Score V4, multi-chunk, 3 MiB high-watermark, and Top-K U16.
    {
        const int max_blocks = 4096, stride = 4096, rows = 130;
        const int64_t pos = int64_t(max_blocks) * kIdxBlock - rows - 5;
        Buffer dpool_f(size_t(max_blocks) * kIdxDim * 4ULL);
        dpool_f.put(h_pool_f32_base.data(), size_t(max_blocks) * kIdxDim * 4ULL);
        Buffer dpool_h(size_t(max_blocks) * kIdxDim * 2ULL);
        dpool_h.put(h_pool_f16_base.data(), size_t(max_blocks) * kIdxDim * 2ULL);
        const int sel_cap = 512 * kIdxBlock + kIdxBlock;
        Buffer dids(size_t(rows) * sel_cap * 4ULL), dcnt(size_t(rows) * 4ULL);

        const size_t alloc_before = g::metal::current_allocated_bytes();
        const size_t store_before = md::q4_qsa_mpp_store_bytes();
        md::set_qsa_score_v4_for_test(1);
        bool ok = true;
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, 17, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 0);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, 17, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 0);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 1);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 2);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v4.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_chunked.as(), qh_chunked_bytes, 4);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v4.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_chunked.as(), qh_chunked_bytes, 5);
        ok &= p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), 1024, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                    512, kIdxBlock, 1024LL * kIdxBlock - rows - 1, rows, s, nullptr, false);
        ok &= p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), stride, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                    512, kIdxBlock, pos, rows, s, nullptr, false);
        ck(g::stream_synchronize(s));
        const size_t alloc_after = g::metal::current_allocated_bytes();
        const size_t store_after = md::q4_qsa_mpp_store_bytes();
        if (!ok || alloc_after != alloc_before || store_after != store_before) {
            std::printf("[FAIL] score_v3_v4 zero_alloc: ok=%d alloc_delta=%zd store_delta=%zd\n",
                        int(ok), static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before),
                        static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
            ++bad;
        } else {
            std::printf("[PASS] score_v3_v4 + topk_v3_u16 zero_alloc: 0 B allocated\n");
        }
        // Negative guards: devK paths (force_path=2 and force_path=5) must reject pool_f16=false.
        if (md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                    kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                    d_qh_scratch.as(), qh_scratch_bytes, 2) ||
            md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v4.as(), stride, max_blocks,
                                    kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                    d_qh_scratch.as(), qh_scratch_bytes, 5)) {
            std::printf("[FAIL] score_v3/v4 devK failed to reject pool_f16=false\n");
            ++bad;
        }
    }

    // 2) Full Score V3 & Score V4 parity matrix vs exact CPU FP32 ref and V3-vs-V4 exact U16 parity.
    {
        struct Shape {
            int max_blocks;
            int stride;
            int64_t base_pos;
            std::vector<int> rows_list;
            bool unaligned_out;
            const char* tag;
        };
        const Shape shapes[] = {
            {  64,   64,  120LL, {17, 32, 64, 65}, false, "mb64_s64"},
            {  64,   64,  256LL, {64, 130},        true,  "mb64_s64_unaligned"},
            {  65,   67,  120LL, {33, 64, 130},    false, "mb65_s67_nonmul4"},
            { 127,  128,  288LL, {19, 64, 130},    false, "mb127_s128_pad"},
            {1024, 1027, 3840LL, {65, 130},        false, "mb1024_s1027_nonmul4"},
        };
        int cases = 0;
        int score_bad = 0;
        for (const auto& sh : shapes) {
            const int max_blocks = sh.max_blocks;
            const int stride = sh.stride;
            const int64_t base_pos = sh.base_pos;
            const int64_t nv_poison = (base_pos + kMaxRows + 1) / kIdxBlock;

            std::vector<float> h_pf(h_pool_f32_base.begin(), h_pool_f32_base.begin() + size_t(max_blocks) * kIdxDim);
            std::vector<uint16_t> h_ph(h_pool_f16_base.begin(), h_pool_f16_base.begin() + size_t(max_blocks) * kIdxDim);
            for (int b = int(std::max<int64_t>(0, nv_poison)); b < max_blocks; ++b) {
                for (int d = 0; d < kIdxDim; ++d) {
                    h_pf[size_t(b) * kIdxDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_ph[size_t(b) * kIdxDim + d] = 0x7E00u;
                }
            }
            Buffer dpool_f(h_pf);
            Buffer dpool_h(h_ph.size() * 2ULL);
            dpool_h.put(h_ph.data(), h_ph.size() * 2ULL);

            const long long h_at = static_cast<long long>(base_pos);
            dat.put(&h_at, 8);
            const size_t pad_u16 = sh.unaligned_out ? 1u : 0u;
            uint16_t* v3_out = dsc_v3.as<uint16_t>() + pad_u16;
            uint16_t* v4_out = dsc_v4.as<uint16_t>() + pad_u16;

            for (int rows : sh.rows_list) {
                for (bool uniform_comm : {false, true}) {
                    std::vector<float> ref_f32(size_t(rows) * size_t(max_blocks), -INFINITY);
                    if (max_blocks <= 127) {
                        const float inv_sqrt_d = 1.0f / std::sqrt(float(kIdxDim));
                        for (int t = 0; t < rows; ++t) {
                            const int64_t nv = uniform_comm ? (base_pos / kIdxBlock)
                                                            : ((base_pos + t + 1) / kIdxBlock);
                            for (int b = 0; b < max_blocks && int64_t(b) < nv; ++b) {
                                double tot = 0.0;
                                for (int h = 0; h < kIdxHeads; ++h) {
                                    double dot = 0.0;
                                    for (int d = 0; d < kIdxDim; ++d) {
                                        dot += double(h_q[(size_t(t) * kIdxHeads + h) * kIdxDim + d]) *
                                               double(h_pf[size_t(b) * kIdxDim + d]);
                                    }
                                    if (dot > 0.0) tot += dot;
                                }
                                ref_f32[size_t(t) * max_blocks + b] = float(tot) * inv_sqrt_d;
                            }
                        }
                    } else {
                        if (!md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_f32.as(), max_blocks,
                                                     max_blocks, kIdxHeads, kIdxDim, kIdxBlock, base_pos, rows, s,
                                                     nullptr, uniform_comm, nullptr, 0, /*force_path=*/-1)) {
                            ++score_bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        ref_f32 = dsc_f32.read(size_t(rows) * size_t(max_blocks));
                    }

                    for (bool pool_f16 : {false, true}) {
                        const void* pool_p = pool_f16 ? dpool_h.ptr : dpool_f.ptr;
                        for (bool use_at : {false, true}) {
                            const long long* at_p = use_at ? dat.as<long long>() : nullptr;
                            const int64_t call_pos = use_at ? 0 : base_pos;
                            const int fp_v3 = (rows < 32) ? 3 : (pool_f16 ? 2 : 1);
                            const bool ok3 = md::q4_qsa_score_v3_raw(
                                diq.as(), pool_p, pool_f16, v3_out, stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                                call_pos, rows, s, at_p, uniform_comm, d_qh_scratch.as(), qh_scratch_bytes, fp_v3);
                            ck(g::stream_synchronize(s));
                            if (!ok3) {
                                std::printf("[FAIL] score_v3 launch %s r=%d f16=%d uc=%d at=%d\n",
                                            sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                                ++score_bad;
                                continue;
                            }
                            const auto raw_v3 = dsc_v3.read<uint16_t>(pad_u16 + size_t(rows) * size_t(stride));
                            std::vector<uint16_t> got_v3(raw_v3.begin() + ptrdiff_t(pad_u16), raw_v3.end());
                            char lbl[128];
                            std::snprintf(lbl, sizeof(lbl), "v3 %s r=%d f16=%d uc=%d at=%d",
                                          sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                            score_bad += compare_u16_vs_f32(got_v3, ref_f32, rows, max_blocks, stride, max_blocks,
                                                            base_pos, uniform_comm, lbl);
                            ++cases;

                            if (rows >= 32) {
                                const int fp_v4 = pool_f16 ? 5 : 4;
                                const bool ok4 = md::q4_qsa_score_v3_raw(
                                    diq.as(), pool_p, pool_f16, v4_out, stride, max_blocks, kIdxHeads, kIdxDim,
                                    kIdxBlock, call_pos, rows, s, at_p, uniform_comm, d_qh_chunked.as(),
                                    qh_chunked_bytes, fp_v4);
                                ck(g::stream_synchronize(s));
                                if (!ok4) {
                                    std::printf("[FAIL] score_v4 launch %s r=%d f16=%d uc=%d at=%d\n",
                                                sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                                    ++score_bad;
                                    continue;
                                }
                                const auto raw_v4 = dsc_v4.read<uint16_t>(pad_u16 + size_t(rows) * size_t(stride));
                                std::vector<uint16_t> got_v4(raw_v4.begin() + ptrdiff_t(pad_u16), raw_v4.end());
                                int diffs = 0;
                                for (int t = 0; t < rows; ++t) {
                                    for (int b = 0; b < max_blocks; ++b) {
                                        const size_t idx = size_t(t) * size_t(stride) + size_t(b);
                                        if (got_v4[idx] != got_v3[idx]) ++diffs;
                                    }
                                }
                                if (diffs > 0) {
                                    std::printf("[FAIL] score_v4 vs v3 exact %s r=%d f16=%d uc=%d at=%d: %d diffs\n",
                                                sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at), diffs);
                                    ++score_bad;
                                }
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
        // Padding-zero check on mb=127, stride=128 across all V3 & V4 paths + early-exit.
        {
            constexpr int kMb = 127, kStride = 128;
            Buffer dpool_f(size_t(kMb) * kIdxDim * 4ULL);
            dpool_f.put(h_pool_f32_base.data(), size_t(kMb) * kIdxDim * 4ULL);
            Buffer dpool_h(size_t(kMb) * kIdxDim * 2ULL);
            dpool_h.put(h_pool_f16_base.data(), size_t(kMb) * kIdxDim * 2ULL);
            const std::vector<uint16_t> poison(size_t(70) * kStride, 0x7FFFu);
            struct PadCase { const char* name; int rows; bool f16; int fp; int64_t pos; bool uc; };
            const PadCase pcs[] = {
                {"v3_16x64_f32",   19, false, 3, 288, false},
                {"v3_16x64_f16",   19, true,  3, 288, false},
                {"v3_16x64_early", 19, true,  3,   0, true },
                {"v3_64x64_sk",    70, true,  1, 288, false},
                {"v3_64x64_devk",  70, true,  2, 288, false},
                {"v4_64x64_sk",    70, true,  4, 288, false},
                {"v4_64x64_devk",  70, true,  5, 288, false},
                {"v4_64x64_early", 70, true,  5,   0, true },
            };
            for (const auto& pc : pcs) {
                dsc_v3.put(poison.data(), size_t(pc.rows) * kStride * 2ULL);
                const bool ok = md::q4_qsa_score_v3_raw(
                    diq.as(), pc.f16 ? dpool_h.ptr : dpool_f.ptr, pc.f16, dsc_v3.as(), kStride, kMb,
                    kIdxHeads, kIdxDim, kIdxBlock, pc.pos, pc.rows, s, nullptr, pc.uc,
                    d_qh_scratch.as(), qh_scratch_bytes, pc.fp);
                ck(g::stream_synchronize(s));
                int nz = ok ? 0 : 1;
                if (ok) {
                    const auto got = dsc_v3.read<uint16_t>(size_t(pc.rows) * kStride);
                    for (int t = 0; t < pc.rows; ++t) {
                        if (got[size_t(t) * kStride + (kStride - 1)] != 0u) ++nz;
                    }
                }
                if (nz > 0) {
                    std::printf("[FAIL] score pad_zero %s: %d non-zero\n", pc.name, nz);
                    ++score_bad;
                }
            }
        }
        std::printf("[%s] score_v3 + score_v4 parity + pad_zero (%d cases, %d failures)\n",
                    score_bad == 0 ? "PASS" : "FAIL", cases, score_bad);
        bad += score_bad;
    }

    // 3) Top-K V3 U16 strict bit-exact parity vs CPU uint16 reference across small_4 and 2pass.
    {
        int tk_cases = 0, tk_bad = 0;
        std::mt19937 trng(0x27B709F0u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> upos(0.01f, 80.0f);

        auto fill_u16_pattern = [&](std::vector<uint16_t>& dst, int rows, int stride, int pat) {
            dst.resize(size_t(rows) * size_t(stride));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < stride; ++b) {
                    uint16_t k = 1u;
                    if (pat == 0) k = (u01(trng) < 0.80f) ? uint16_t(1u) : cpu_encode_qsa_score_u16(upos(trng), false);
                    else if (pat == 1) k = 1u;
                    else if (pat == 2) k = 0u;
                    else if (pat == 3) k = 0x4500u;
                    else if (pat == 4) {
                        if (b % 97 == 0) k = 0x5200u;
                        else if (b % 3 == 0) k = 33u;
                        else if (b % 3 == 1) k = 32u;
                        else k = 31u;
                    } else if (pat == 5) {
                        if (b % 200 == 0) k = 25000u;
                        else if (b % 2 == 0) k = uint16_t(16000u + ((b + r) & 31));
                        else k = 1u;
                    } else {
                        k = (b % std::max(1, stride / 100) == 0) ? uint16_t(12000u + (b & 1023)) : uint16_t(1u);
                    }
                    dst[size_t(r) * size_t(stride) + size_t(b)] = k;
                }
            }
        };

        auto run_tk = [&](const char* name, int stride, int top_blocks, int idx_block,
                          const std::vector<int64_t>& row_pos, int sel_cap,
                          bool use_at, bool per_row_at, int pat, bool unaligned_ptr = false) {
            const int rows = int(row_pos.size());
            std::vector<uint16_t> h_sc;
            fill_u16_pattern(h_sc, rows, stride, pat);
            const size_t pad_u16 = unaligned_ptr ? 1u : 0u;
            std::vector<uint16_t> h_buf(pad_u16 + h_sc.size(), 0x7BFFu);
            std::memcpy(h_buf.data() + pad_u16, h_sc.data(), h_sc.size() * 2ULL);
            Buffer dsc(h_buf.size() * 2ULL);
            dsc.put(h_buf.data(), h_buf.size() * 2ULL);
            const uint16_t* sc_ptr = dsc.as<uint16_t>() + pad_u16;

            Buffer dids(size_t(rows) * size_t(std::max(1, sel_cap)) * 4ULL);
            Buffer dcnt(size_t(rows) * 4ULL);
            Buffer d_at(size_t(rows) * 2ULL * sizeof(long long));
            const long long* at_p = nullptr;
            int64_t call_pos = row_pos[0];
            if (per_row_at) {
                std::vector<long long> h_at(size_t(rows) * 2ULL, 0);
                for (int r = 0; r < rows; ++r) h_at[size_t(2 * r)] = static_cast<long long>(row_pos[size_t(r)]);
                d_at.put(h_at.data(), h_at.size() * sizeof(long long));
                at_p = d_at.as<long long>();
                call_pos = 0;
            } else if (use_at) {
                const long long p0 = static_cast<long long>(row_pos[0]);
                d_at.put(&p0, sizeof(long long));
                at_p = d_at.as<long long>();
                call_pos = 0;
            }

            const bool ok = p::q4_qsa_topk_v3_u16(sc_ptr, stride, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                                  top_blocks, idx_block, call_pos, rows, s, at_p, per_row_at);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("[FAIL] topk_v3_u16 launch failed: %s\n", name);
                ++tk_bad;
                ++tk_cases;
                return;
            }
            std::vector<int32_t> ref_cnt, ref_ids;
            cpu_qsa_topk_u16_ref(h_sc, stride, top_blocks, idx_block, row_pos, sel_cap, ref_cnt, ref_ids);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "tk_u16 %s s=%d tb=%d pat=%d ua=%d",
                          name, stride, top_blocks, pat, int(unaligned_ptr));
            tk_bad += verify_topk_strict_vs_cpu(
                dcnt.read<int32_t>(size_t(rows)),
                dids.read<int32_t>(size_t(rows) * size_t(std::max(1, sel_cap))),
                ref_cnt, ref_ids, rows, sel_cap, lbl);
            ++tk_cases;
        };

        auto lin_pos = [](int64_t p0, int rows) {
            std::vector<int64_t> v(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) v[size_t(r)] = p0 + r;
            return v;
        };

        for (int stride : {512, 1024, 1025, 4096, 4104, 16384, 65544}) {
            const int rows = (stride >= 65536) ? 4 : 6;
            for (int pat = 0; pat < 7; ++pat) {
                const int tb = (stride == 512) ? 17 : 512;
                const int sel_cap = tb * 4 + 4;
                const int64_t p0 = int64_t(stride) * 4 - rows - 1;
                run_tk("sweep", stride, tb, 4, lin_pos(p0, rows), sel_cap, (pat & 1) != 0, false, pat, false);
            }
        }
        run_tk("nv65544_per_row", 65544, 512, 4,
               {100, 2048, 65534LL * 4 + 1, 65535LL * 4 + 2, 65536LL * 4 + 3, 65544LL * 4 - 1},
               512 * 4 + 4, true, true, 4, false);
        run_tk("trunc_500_4k", 4096, 512, 4, lin_pos(4096LL * 4 - 2, 4), 500, true, false, 1, false);
        run_tk("trunc_passthrough", 16384, 512, 4, {100, 400, 600, 1000}, 500, true, true, 0, false);
        run_tk("unaligned_1024", 1024, 512, 4, lin_pos(1024LL * 4 - 5, 4), 512 * 4 + 4, false, false, 0, true);
        run_tk("unaligned_4104", 4104, 512, 4, lin_pos(4104LL * 4 - 5, 4), 512 * 4 + 4, false, false, 4, true);
        run_tk("nonmul8_4101", 4101, 512, 4, lin_pos(4101LL * 4 - 5, 4), 512 * 4 + 4, false, false, 4, false);
        run_tk("tb_gt2048_4k", 4096, 2100, 4, lin_pos(4096LL * 4 - 5, 4), 9000, true, false, 4, false);

        std::printf("[%s] topk_v3_u16 strict bit-exact parity (%d cases, %d mismatches)\n",
                    tk_bad == 0 ? "PASS" : "FAIL", tk_cases, tk_bad);
        bad += tk_bad;
    }

    // 4) End-to-end q4_qsa_score_v3_u16 -> q4_qsa_topk_v3_u16 vs FP16 q4_qsa_score_f16 -> q4_qsa_topk recall (>= 99.5%).
    {
        constexpr int kE2eRows = 65;
        constexpr int kTopB = 512;
        constexpr int kSelCap = kTopB * kIdxBlock + kIdxBlock;
        Buffer dids_ref(size_t(kE2eRows) * kSelCap * 4ULL), dcnt_ref(size_t(kE2eRows) * 4ULL);
        Buffer dids_u16(size_t(kE2eRows) * kSelCap * 4ULL), dcnt_u16(size_t(kE2eRows) * 4ULL);
        int e2e_bad = 0;

        for (int max_blocks : {1024, 4096, 16384}) {
            const int stride_u16 = (max_blocks + 7) & ~7;
            const int64_t pos = int64_t(max_blocks) * kIdxBlock - kE2eRows - 1;
            Buffer dpool_h(size_t(max_blocks) * kIdxDim * 2ULL);
            dpool_h.put(h_pool_f16_base.data(), size_t(max_blocks) * kIdxDim * 2ULL);

            p::q4_qsa_score_f16(diq.as(), dpool_h.as<uint16_t>(), dsc_f32.as(), max_blocks, max_blocks,
                                kIdxHeads, kIdxDim, kIdxBlock, pos, kE2eRows, s, nullptr);
            p::q4_qsa_topk(dsc_f32.as(), max_blocks, dids_ref.as<int32_t>(), kSelCap, dcnt_ref.as<int32_t>(),
                           kTopB, kIdxBlock, pos, kE2eRows, s, nullptr);

            for (int use_v4 : {0, 1}) {
                md::set_qsa_score_v4_for_test(use_v4);
                const bool ok =
                    p::q4_qsa_score_v3_u16(diq.as(), dpool_h.ptr, /*pool_f16=*/true, dsc_v3.as<uint16_t>(),
                                           stride_u16, max_blocks, kIdxHeads, kIdxDim, kIdxBlock, pos, kE2eRows, s,
                                           nullptr, false, d_qh_scratch.as(), qh_scratch_bytes) &&
                    p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), stride_u16, dids_u16.as<int32_t>(), kSelCap,
                                          dcnt_u16.as<int32_t>(), kTopB, kIdxBlock, pos, kE2eRows, s, nullptr, false);
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("[FAIL] e2e score_v3(v4=%d)+topk_v3 mb=%d launch failed\n", use_v4, max_blocks);
                    ++e2e_bad;
                    continue;
                }
                const auto c_ref = dcnt_ref.read<int32_t>(kE2eRows);
                const auto i_ref = dids_ref.read<int32_t>(size_t(kE2eRows) * kSelCap);
                const auto c_got = dcnt_u16.read<int32_t>(kE2eRows);
                const auto i_got = dids_u16.read<int32_t>(size_t(kE2eRows) * kSelCap);
                size_t total_blks = 0, overlap_blks = 0;
                for (int r = 0; r < kE2eRows; ++r) {
                    if (c_ref[size_t(r)] != c_got[size_t(r)]) {
                        ++e2e_bad;
                        continue;
                    }
                    const size_t base = size_t(r) * kSelCap;
                    int a = 0, b = 0;
                    const int n_full = kTopB * kIdxBlock;
                    while (a < n_full && b < n_full) {
                        const int va = i_ref[base + size_t(a)];
                        const int vb = i_got[base + size_t(b)];
                        if (va == vb) { ++overlap_blks; a += kIdxBlock; b += kIdxBlock; }
                        else if (va < vb) a += kIdxBlock;
                        else b += kIdxBlock;
                    }
                    total_blks += kTopB;
                }
                const double recall = total_blks > 0 ? (100.0 * double(overlap_blks) / double(total_blks)) : 0.0;
                const bool pass = (e2e_bad == 0) && (recall >= 99.5);
                std::printf("[%s] e2e score_v3(v4=%d)->topk_v3_u16 mb=%d: top-512 recall=%.3f%%\n",
                            pass ? "PASS" : "FAIL", use_v4, max_blocks, recall);
                if (!pass) ++e2e_bad;
            }
        }
        bad += e2e_bad;
    }

    return bad;
}

// End-to-end --kv nvfp4 compatibility parity:
// 1) Score V3/V4 + Top-K U16 writing into shared `score_` buffer, followed by `q4_qsa_attend_nvfp4` reusing
//    that exact same `score_` buffer as `part_buf` (mirroring Qwen4::attn()!).
// 2) Verify opt-in `QSA_PREFILL_V3` / `QSA_PREFILL_V3_FAST` on `q4_qsa_attend_nvfp4` matches the default MMA path.
int test_qsa_score_v3_v4_with_nvfp4_kv_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_score_v3_for_test(-1);
            md::set_qsa_score_v4_for_test(-1);
            md::set_qsa_prefill_v3_for_test(-1);
            md::set_qsa_prefill_v3_fast_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    constexpr int kDim = 256;
    constexpr int kNKv = 2;
    constexpr int kG = 8;
    constexpr int kNHead = kNKv * kG;
    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    constexpr int kTopBlocks = 64;
    constexpr int kSelCap = kTopBlocks * kIdxBlock + kIdxBlock;  // 260
    constexpr int kMaxBlocks = 512;
    constexpr int kKvCells = kMaxBlocks * kIdxBlock;             // 2048
    const float scale = 1.0f / std::sqrt(float(kDim));

    std::mt19937 rng(0x4F504E56u);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    // Populate NVFP4 K/V pools using q4_kv_store_nvfp4.
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    const size_t kv_pool_bytes = size_t(kKvCells) * size_t(kNKv) * hb;
    Buffer dk_nv4(kv_pool_bytes), dv_nv4(kv_pool_bytes);
    {
        std::vector<float> k_raw(size_t(kKvCells) * size_t(kNKv) * kDim);
        std::vector<float> v_raw(size_t(kKvCells) * size_t(kNKv) * kDim);
        for (float& x : k_raw) x = ndist(rng);
        for (float& x : v_raw) x = ndist(rng);
        Buffer dk_raw(k_raw), dv_raw(v_raw);
        p::q4_kv_store_nvfp4(dk_raw.as(), dv_raw.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                             kNKv, kDim, /*pos=*/0, kKvCells, s, /*ring=*/0);
    }

    // Populate FP16 idx_pool with well-separated block scores so top-64 selection is crisp and realistic.
    std::vector<uint16_t> h_idx_pool(size_t(kMaxBlocks) * kIdxDim);
    for (int b = 0; b < kMaxBlocks; ++b) {
        const float amp = (b % 7 == 0) ? 1.4f : 0.35f;
        for (int d = 0; d < kIdxDim; ++d) {
            const _Float16 h = _Float16(amp * ndist(rng));
            std::memcpy(&h_idx_pool[size_t(b) * kIdxDim + size_t(d)], &h, 2);
        }
    }
    Buffer d_idx_pool(h_idx_pool.size() * 2ULL);
    d_idx_pool.put(h_idx_pool.data(), h_idx_pool.size() * 2ULL);

    for (int rows : {64, 256}) {
        const int64_t pos = int64_t(kKvCells - rows - 3);
        std::vector<float> h_idx_q(size_t(rows) * kIdxHeads * kIdxDim);
        for (float& x : h_idx_q) x = ndist(rng);
        std::vector<float> h_q(size_t(rows) * kNHead * kDim);
        for (float& x : h_q) x = ndist(rng);

        Buffer d_idx_q(h_idx_q);
        Buffer d_q(h_q);
        const size_t qh_bytes = size_t((rows + 63) & ~63) * kIdxHeads * kIdxDim * 2ULL;
        Buffer d_qh_scratch(qh_bytes);

        // Shared score_ / part_buf sized identically to Qwen4::attn().
        const size_t score_f32_floats = size_t(rows) * size_t(kMaxBlocks);
        const int n_chunks = (kSelCap + 63) / 64;
        const size_t part_need_floats = size_t(rows) * size_t(kNHead) * size_t(n_chunks) * (size_t(kDim) + 2ULL);
        const size_t shared_floats = std::max(score_f32_floats, part_need_floats);
        Buffer d_shared(shared_floats * sizeof(float));

        Buffer d_ids_ref(size_t(rows) * kSelCap * sizeof(int32_t));
        Buffer d_cnt_ref(size_t(rows) * sizeof(int32_t));
        Buffer d_ids_v3(size_t(rows) * kSelCap * sizeof(int32_t));
        Buffer d_cnt_v3(size_t(rows) * sizeof(int32_t));
        Buffer d_out_ref(size_t(rows) * kNHead * kDim * sizeof(float));
        Buffer d_out_ref_v3flag(size_t(rows) * kNHead * kDim * sizeof(float));
        Buffer d_out_cand(size_t(rows) * kNHead * kDim * sizeof(float));

        // Baseline: q4_qsa_score_f16 -> q4_qsa_topk -> q4_qsa_attend_nvfp4 (with V3 flags OFF).
        md::set_qsa_prefill_v3_for_test(0);
        md::set_qsa_prefill_v3_fast_for_test(0);
        p::q4_qsa_score_f16(d_idx_q.as(), d_idx_pool.as<uint16_t>(), d_shared.as(), kMaxBlocks, kMaxBlocks,
                            kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr);
        p::q4_qsa_topk(d_shared.as(), kMaxBlocks, d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                       kTopBlocks, kIdxBlock, pos, rows, s, nullptr);
        ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                               d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                               d_out_ref.as(), d_shared.as(), shared_floats,
                               kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);

        // Verify opt-in QSA_PREFILL_V3 / V3_FAST on q4_qsa_attend_nvfp4 matches default batch MMA path.
        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);
        ck(g::memset_async(d_out_ref_v3flag.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                               d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                               d_out_ref_v3flag.as(), d_shared.as(), shared_floats,
                               kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);
        ck(g::stream_synchronize(s));
        const auto out_ref = d_out_ref.read(h_q.size());
        const auto out_ref_v3f = d_out_ref_v3flag.read(h_q.size());
        {
            int nans = 0;
            float max_abs = 0.0f;
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                if (!std::isfinite(out_ref_v3f[i]) || !std::isfinite(out_ref[i])) {
                    ++nans;
                    continue;
                }
                max_abs = std::max(max_abs, std::abs(out_ref_v3f[i] - out_ref[i]));
                dot += double(out_ref_v3f[i]) * double(out_ref[i]);
                ng += double(out_ref_v3f[i]) * double(out_ref_v3f[i]);
                nr += double(out_ref[i]) * double(out_ref[i]);
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            if (nans > 0 || max_abs > 5e-3f || cos_sim < 0.99999) {
                std::printf("[FAIL] nvfp4_kv rows=%d: QSA_PREFILL_V3/V3_FAST vs MMA mismatch max_abs=%g cos=%.7f nans=%d\n",
                            rows, max_abs, cos_sim, nans);
                ++bad;
            }
        }

        // Candidate (both Score V3 and Score V4): score_v3_u16 -> topk_v3_u16 -> q4_qsa_attend_nvfp4 reusing d_shared!
        for (int use_v4 : {0, 1}) {
            md::set_qsa_score_v4_for_test(use_v4);
            const bool ok =
                p::q4_qsa_score_v3_u16(d_idx_q.as(), d_idx_pool.ptr, /*pool_f16=*/true, d_shared.as<uint16_t>(),
                                       kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s,
                                       nullptr, false, d_qh_scratch.as(), qh_bytes) &&
                p::q4_qsa_topk_v3_u16(d_shared.as<uint16_t>(), kMaxBlocks, d_ids_v3.as<int32_t>(), kSelCap,
                                      d_cnt_v3.as<int32_t>(), kTopBlocks, kIdxBlock, pos, rows, s, nullptr, false);
            if (!ok) {
                std::printf("[FAIL] nvfp4_kv rows=%d v4=%d: score/topk u16 launch failed\n", rows, use_v4);
                ++bad;
                continue;
            }
            ck(g::memset_async(d_out_cand.ptr, 0xFF, h_q.size() * sizeof(float), s));
            p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                                   d_ids_v3.as<int32_t>(), kSelCap, d_cnt_v3.as<int32_t>(),
                                   d_out_cand.as(), d_shared.as(), shared_floats,
                                   kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);
            ck(g::stream_synchronize(s));

            const auto out_cand = d_out_cand.read(h_q.size());
            int nans = 0;
            float max_abs = 0.0f;
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                if (!std::isfinite(out_cand[i]) || !std::isfinite(out_ref[i])) {
                    ++nans;
                    continue;
                }
                max_abs = std::max(max_abs, std::abs(out_cand[i] - out_ref[i]));
                dot += double(out_cand[i]) * double(out_ref[i]);
                ng += double(out_cand[i]) * double(out_cand[i]);
                nr += double(out_ref[i]) * double(out_ref[i]);
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            const bool pass = (nans == 0) && (cos_sim >= 0.9995) && (max_abs < 5e-2f);
            std::printf("[%s] nvfp4_kv e2e score_v3(v4=%d)->topk_u16->attend_nvfp4 rows=%d: max_abs=%g cos=%.6f nans=%d\n",
                        pass ? "PASS" : "FAIL", use_v4, rows, max_abs, cos_sim, nans);
            if (!pass) ++bad;
        }
    }
    return bad;
}

// Verify STRATA_METAL_QSA_TOPK_PART_RELEASE works on BOTH Apple9/M4 and Apple10 (no is_apple10 gate),
// releases uncaptured QsaMppStore buffers cleanly, preserves bit-exact outputs after re-allocation,
// and keeps graph-captured buffers pinned (never frees them!).
int test_qsa_topk_part_release_and_capture_pin(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_topk_part_release_for_test(-1);
            md::q4_qsa_mpp_reset_capture_pin_for_test();
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 1) Policy check: NO is_apple10() gate — honors env and override directly on Apple9/M4 and Apple10!
    {
        const char* env = std::getenv("STRATA_METAL_QSA_TOPK_PART_RELEASE");
        const bool expect_on = (env != nullptr && std::strcmp(env, "1") == 0);
        if (p::q4_metal_qsa_topk_part_release_enabled() != expect_on) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE policy: got=%d expected=%d\n",
                        int(p::q4_metal_qsa_topk_part_release_enabled()), int(expect_on));
            ++bad;
        }
        p::set_qsa_topk_part_release_for_test(1);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(1) must enable on Apple9/M4 and Apple10\n");
            ++bad;
        }
        p::set_qsa_topk_part_release_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(0) failed\n");
            ++bad;
        }
        p::set_qsa_topk_part_release_for_test(-1);
        if (p::q4_metal_qsa_topk_part_release_enabled() != expect_on) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(-1) failed\n");
            ++bad;
        }
    }

    constexpr int kRows = 64, kMaxBlocks = 128, kIdxHeads = 4, kIdxDim = 128, kIdxBlock = 4;
    auto h_q = values(size_t(kRows) * kIdxHeads * kIdxDim, 0.4f);
    std::vector<uint16_t> h_pool(size_t(kMaxBlocks) * kIdxDim);
    for (size_t i = 0; i < h_pool.size(); ++i) {
        const _Float16 h = _Float16(0.35f * std::cos(float(i) * 0.23f));
        std::memcpy(&h_pool[i], &h, 2);
    }
    Buffer d_q(h_q);
    Buffer d_pool(h_pool.size() * 2ULL);
    d_pool.put(h_pool.data(), h_pool.size() * 2ULL);
    Buffer d_sc1(size_t(kRows) * kMaxBlocks * 2ULL);
    Buffer d_sc2(size_t(kRows) * kMaxBlocks * 2ULL);

    // 2) Uncaptured release: populate qsa_mpp_store() via idx_qh_scratch=nullptr, release, verify 0 bytes, re-run!
    md::q4_qsa_mpp_reset_capture_pin_for_test();
    if (!p::q4_qsa_score_v3_u16(d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc1.as<uint16_t>(),
                                kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0)) {
        std::printf("[FAIL] release test: score_v3_u16 (store fallback) launch failed\n");
        return bad + 1;
    }
    ck(g::stream_synchronize(s));
    const size_t bytes_populated = md::q4_qsa_mpp_store_bytes();
    if (bytes_populated == 0) {
        std::printf("[FAIL] release test: expected qsa_mpp_store_bytes() > 0 after uncaptured fallback\n");
        ++bad;
    }
    const auto sc_before_rel = d_sc1.read<uint16_t>(size_t(kRows) * kMaxBlocks);

    p::metal_qsa_topk_part_release_scratch(s);
    if (md::q4_qsa_mpp_store_bytes() != 0 || md::q4_qsa_mpp_k_store_bytes() != 0) {
        std::printf("[FAIL] release test: expected 0 bytes after release, got store=%zu k_store=%zu\n",
                    md::q4_qsa_mpp_store_bytes(), md::q4_qsa_mpp_k_store_bytes());
        ++bad;
    }

    // Re-run after release -> must re-allocate cleanly and match bit-for-bit!
    if (!p::q4_qsa_score_v3_u16(d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc2.as<uint16_t>(),
                                kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0)) {
        std::printf("[FAIL] release test: post-release score_v3_u16 launch failed\n");
        ++bad;
    }
    ck(g::stream_synchronize(s));
    const auto sc_after_rel = d_sc2.read<uint16_t>(size_t(kRows) * kMaxBlocks);
    if (sc_before_rel != sc_after_rel) {
        std::printf("[FAIL] release test: post-release output differs from pre-release\n");
        ++bad;
    }

    // Release again before testing graph capture pin.
    p::metal_qsa_topk_part_release_scratch(s);
    if (md::q4_qsa_mpp_store_bytes() != 0) {
        std::printf("[FAIL] release test: second release left %zu bytes\n", md::q4_qsa_mpp_store_bytes());
        ++bad;
    }

    // 3) Capture-pin safety: populate inside begin_capture/end_capture -> release_scratch MUST keep buffer pinned!
    ck(g::begin_capture(s));
    const bool cap_ok = p::q4_qsa_score_v3_u16(
        d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc2.as<uint16_t>(),
        kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
        /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0);
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("[FAIL] capture-pin test: score_v3_u16 failed during capture\n");
        ++bad;
    } else {
        const size_t bytes_captured = md::q4_qsa_mpp_store_bytes();
        p::metal_qsa_topk_part_release_scratch(s);
        const size_t bytes_after_rel = md::q4_qsa_mpp_store_bytes();
        if (bytes_captured == 0 || bytes_after_rel != bytes_captured) {
            std::printf("[FAIL] capture-pin test: captured store was not kept pinned (before=%zu after=%zu)\n",
                        bytes_captured, bytes_after_rel);
            ++bad;
        }
        // Replay captured graph to prove buffer remained valid!
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        ck(g::memset_async(d_sc2.ptr, 0, size_t(kRows) * kMaxBlocks * 2ULL, s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        const auto sc_replayed = d_sc2.read<uint16_t>(size_t(kRows) * kMaxBlocks);
        if (sc_replayed != sc_before_rel) {
            std::printf("[FAIL] capture-pin test: captured graph replay output mismatch\n");
            ++bad;
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    std::printf("[%s] test_qsa_topk_part_release_and_capture_pin (Apple9/M4 + Apple10; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_qsa_policy_and_cpu_invariants() {
    int bad = 0;
    auto check_flag = [&](const char* env_name, bool (*getter)() noexcept, void (*setter)(int) noexcept) {
        const char* env = std::getenv(env_name);
        const bool expect_on = (env != nullptr && std::strcmp(env, "1") == 0);
        if (getter() != expect_on) {
            std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
            ++bad;
        }
        setter(1);
        if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
        setter(0);
        if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
        setter(-1);
        if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
    };
    check_flag("STRATA_METAL_QSA_PREFILL_V3", md::q4_qsa_prefill_v3_enabled, md::set_qsa_prefill_v3_for_test);
    check_flag("STRATA_METAL_QSA_PREFILL_V3_FAST", md::q4_qsa_prefill_v3_fast_enabled,
               md::set_qsa_prefill_v3_fast_for_test);
    check_flag("STRATA_METAL_QSA_SCORE_V3", p::q4_metal_qsa_score_v3_enabled, p::set_qsa_score_v3_for_test);
    check_flag("STRATA_METAL_QSA_SCORE_V4", md::qsa_score_v4_enabled, md::set_qsa_score_v4_for_test);
    check_flag("STRATA_METAL_QSA_TOPK_PART_RELEASE", p::q4_metal_qsa_topk_part_release_enabled,
               p::set_qsa_topk_part_release_for_test);

    if (cpu_encode_qsa_score_u16(-0.0f, false) != 1u ||
        cpu_encode_qsa_score_u16(+0.0f, false) != 1u ||
        cpu_encode_qsa_score_u16(std::numeric_limits<float>::quiet_NaN(), false) != 0u ||
        cpu_encode_qsa_score_u16(-1.0f, false) != 0u ||
        cpu_encode_qsa_score_u16(1.0f, true) != 0u ||
        cpu_encode_qsa_score_u16(INFINITY, false) != 0x7C00u) {
        std::printf("[FAIL] cpu_encode_qsa_score_u16 boundary check\n");
        ++bad;
    }
    if (md::q4_qsa_mpp_store_bytes() != 0 || md::q4_qsa_mpp_k_store_bytes() != 0) {
        std::printf("[FAIL] startup QsaMppStore must be 0 B (got store=%zu k_store=%zu)\n",
                    md::q4_qsa_mpp_store_bytes(), md::q4_qsa_mpp_k_store_bytes());
        ++bad;
    }
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        if (p::q4_qsa_score_v3_u16_ready(false) || p::q4_qsa_score_v3_u16_ready(true)) {
            std::printf("[FAIL] q4_qsa_score_v3_u16_ready must stay false without Metal 4 MPP\n");
            ++bad;
        }
        g::metal::set_optimize(prev_opt);
    }
    if (bad == 0) {
        std::printf("[PASS] QSA V3/V4 policy, CPU uint16 encoder invariants, and 0-VRAM startup gate\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s{};
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_qsa_policy_and_cpu_invariants();
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += test_compile_all_kernels();
    bad += test_qsa_prefill_v3_and_fast_parity(s);
    bad += test_qsa_score_v3_v4_and_topk_u16_parity(s);
    bad += test_qsa_score_v3_v4_with_nvfp4_kv_parity(s);
    bad += test_qsa_topk_part_release_and_capture_pin(s);
    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n", bad == 0 ? "ALL QSA PREFILL V3/V4 TESTS PASSED" : "QSA PREFILL V3/V4 TESTS FAILED",
                bad);
    return bad == 0 ? 0 : 1;
}
