// src/poly/qwen4_hip_wmma_test.cu - Parity unit tests for AMD RDNA3/3.5/4 (gfx11/gfx12) WMMA QSA & GDN kernels:
//   1. q4_qsa_score_hip (3-way BF16 split WMMA, idx_heads=4 and 8) vs stock q4_qsa_score & FP64 reference.
//   2. q4_qsa_attend_hip (FP16 WMMA, dim=256, G=8) for BOTH FP16 KV and Q8_0 (g32) KV vs stock & FP64 reference.
//   3. q4_gdn_prompt_fused (HIP WMMA chunk-16, HV=32 and HV=48, sigmoid & SiLU, strided qkv_gate & beta_alpha)
//      vs stock conv4_silu + gdn_step_sigmoid / gdn_step (checking out, updated state, and updated conv hist).
#include "mmq_hip_wmma.hpp"
#include "qwen4_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::poly;

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
int main() { return 77; }
#else

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

std::vector<float> make_randn(size_t n, std::mt19937& rng, float sd = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> out(n);
    for (float& x : out) x = nd(rng);
    return out;
}

template <typename T>
T* d_alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)), "malloc");
    return p;
}

template <typename T>
T* d_up(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return p;
}

template <typename T>
std::vector<T> d_dn(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

struct Stats {
    float max_abs = 0.0f;
    double l2_rel = 0.0;
    int nans = 0;
};

Stats cmp(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) fail("size mismatch");
    Stats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isinf(a[i]) && std::isinf(b[i]) && ((a[i] < 0) == (b[i] < 0))) continue;
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.nans;
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > s.max_abs) s.max_abs = d;
        num += (double) d * d;
        den += (double) b[i] * b[i];
    }
    s.l2_rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

void test_qsa_score(int idx_heads, int rows, int max_blocks, int idx_block, int64_t pos) {
    std::mt19937 rng(100 + idx_heads * 17 + rows);
    constexpr int dim = 128;
    const int score_stride = max_blocks + 7;
    auto h_q = make_randn((size_t) rows * idx_heads * dim, rng, 0.5f);
    auto h_p = make_randn((size_t) max_blocks * dim, rng, 0.5f);
    float* d_q = d_up(h_q);
    float* d_p = d_up(h_p);
    float* d_ref = d_alloc<float>((size_t) rows * score_stride);
    float* d_got = d_alloc<float>((size_t) rows * score_stride);
    ck(cudaMemset(d_ref, 0, (size_t) rows * score_stride * sizeof(float)), "zero");
    ck(cudaMemset(d_got, 0, (size_t) rows * score_stride * sizeof(float)), "zero");

    q4_qsa_hip_wmma_override(0);
    q4_qsa_score(d_q, d_p, d_ref, score_stride, max_blocks, idx_heads, dim, idx_block, pos, rows, nullptr, nullptr);
    q4_qsa_hip_wmma_override(1);
    const bool ran = q4_qsa_score_hip(d_q, d_p, d_got, score_stride, max_blocks, idx_heads, dim, idx_block, pos, rows,
                                      nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    if (!ran) fail("q4_qsa_score_hip returned false");

    auto ref = d_dn(d_ref, (size_t) rows * score_stride);
    auto got = d_dn(d_got, (size_t) rows * score_stride);
    // Only compare [0, max_blocks) per row
    std::vector<float> ra, ga;
    ra.reserve((size_t) rows * max_blocks);
    ga.reserve((size_t) rows * max_blocks);
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < max_blocks; ++b) {
            ra.push_back(ref[(size_t) t * score_stride + b]);
            ga.push_back(got[(size_t) t * score_stride + b]);
        }
    }
    const Stats st = cmp(ga, ra);
    if (st.nans != 0 || st.max_abs > 5e-5f || st.l2_rel > 2e-6) fail("qsa_score_hip tolerance exceeded");
    std::printf("PASS qsa_score_hip H=%d rows=%d max_b=%d pos=%lld: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                idx_heads, rows, max_blocks, (long long) pos, st.max_abs, st.l2_rel, st.nans);
    (void) cudaFree(d_q); (void) cudaFree(d_p); (void) cudaFree(d_ref); (void) cudaFree(d_got);
}

void test_qsa_attend(bool is_q8, int rows, int n_kv, int kv_rows, int sel_cap, int ring, float q_scale = 0.4f) {
    std::mt19937 rng(200 + (is_q8 ? 77 : 13) + rows + ring);
    constexpr int dim = 256;
    constexpr int G = 8;
    const int n_head = n_kv * G;
    const float scale = 1.0f / std::sqrt((float) dim);

    auto h_q = make_randn((size_t) rows * n_head * dim, rng, q_scale);
    auto h_k_f32 = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);
    auto h_v_f32 = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);

    std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
    std::vector<int32_t> h_cnt(rows, 0);
    const int max_id = ring > 0 ? (ring * 2) : kv_rows;
    for (int r = 0; r < rows; ++r) {
        const int cnt = std::min(sel_cap, 37 + (r * 19) % std::max(1, sel_cap - 36));
        h_cnt[r] = cnt;
        for (int c = 0; c < cnt; ++c) h_ids[(size_t) r * sel_cap + c] = (int32_t) (rng() % max_id);
    }

    float* d_q = d_up(h_q);
    int32_t* d_ids = d_up(h_ids);
    int32_t* d_cnt = d_up(h_cnt);
    float* d_ref = d_alloc<float>((size_t) rows * n_head * dim);
    float* d_got = d_alloc<float>((size_t) rows * n_head * dim);

    uint16_t *d_kf16 = nullptr, *d_vf16 = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    Kvq8 kq8{}, vq8{};

    if (!is_q8) {
        std::vector<uint16_t> hk(h_k_f32.size()), hv(h_v_f32.size());
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __half_as_ushort(__float2half(h_k_f32[i]));
            hv[i] = __half_as_ushort(__float2half(h_v_f32[i]));
        }
        d_kf16 = d_up(hk);
        d_vf16 = d_up(hv);
    } else {
        const int pool_rows = ring > 0 ? ring : kv_rows;
        const int kv_stride = n_kv * dim;
        d_kc = d_alloc<int8_t>((size_t) pool_rows * kv_stride);
        d_vc = d_alloc<int8_t>((size_t) pool_rows * kv_stride);
        d_ks = d_alloc<uint16_t>((size_t) pool_rows * (kv_stride >> 5));
        d_vs = d_alloc<uint16_t>((size_t) pool_rows * (kv_stride >> 5));
        float* d_kf = d_up(h_k_f32);
        float* d_vf = d_up(h_v_f32);
        store_q8(d_kf, d_kc, d_ks, kv_stride, 0, pool_rows, nullptr);
        store_q8(d_vf, d_vc, d_vs, kv_stride, 0, pool_rows, nullptr);
        ck(cudaDeviceSynchronize(), "store_q8");
        (void) cudaFree(d_kf); (void) cudaFree(d_vf);
        kq8 = Kvq8{d_kc, d_ks, 0};
        vq8 = Kvq8{d_vc, d_vs, 0};
    }

    q4_qsa_hip_wmma_override(0);
    q4_qsa_attend(d_q, d_kf16, d_vf16, kq8, vq8, d_ids, sel_cap, d_cnt, d_ref, nullptr, 0,
                  dim, n_head, n_kv, rows, scale, ring, nullptr);
    q4_qsa_hip_wmma_override(1);
    const bool ran = q4_qsa_attend_hip(d_q, d_kf16, d_vf16, kq8, vq8, d_ids, sel_cap, d_cnt, d_got,
                                       dim, n_head, n_kv, rows, scale, ring, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    if (!ran) fail("q4_qsa_attend_hip returned false");

    auto ref = d_dn(d_ref, (size_t) rows * n_head * dim);
    auto got = d_dn(d_got, (size_t) rows * n_head * dim);
    const Stats st = cmp(got, ref);
    if (st.nans != 0 || st.max_abs > 1e-4f || st.l2_rel > 2e-5) fail("qsa_attend_hip tolerance exceeded");
    std::printf("PASS qsa_attend_hip %s rows=%d sel_cap=%d ring=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                is_q8 ? "Q8_0" : "FP16", rows, sel_cap, ring, st.max_abs, st.l2_rel, st.nans);

    (void) cudaFree(d_q); (void) cudaFree(d_ids); (void) cudaFree(d_cnt); (void) cudaFree(d_ref); (void) cudaFree(d_got);
    if (d_kf16) (void) cudaFree(d_kf16);
    if (d_vf16) (void) cudaFree(d_vf16);
    if (d_kc) (void) cudaFree(d_kc);
    if (d_vc) (void) cudaFree(d_vc);
    if (d_ks) (void) cudaFree(d_ks);
    if (d_vs) (void) cudaFree(d_vs);
}

void test_gdn_prompt(int hv, int rows, bool sigmoid_gate, bool merged_strided) {
    std::mt19937 rng(300 + hv * 7 + rows + (sigmoid_gate ? 1 : 0) + (merged_strided ? 2 : 0));
    constexpr int s_dim = 128;
    constexpr int hk = 16;
    const int conv_dim = (2 * hk + hv) * s_dim;
    const int d_inner = hv * s_dim;
    const float eps = 1e-6f;

    auto h_qkv_raw = make_randn((size_t) rows * conv_dim, rng, 0.35f);
    auto h_z_raw = make_randn((size_t) rows * d_inner, rng, 0.5f);
    auto h_alpha_raw = make_randn((size_t) rows * hv, rng, 0.5f);
    auto h_beta_raw = make_randn((size_t) rows * hv, rng, 0.5f);
    auto h_conv_w = make_randn((size_t) conv_dim * 4, rng, 0.3f);
    auto h_hist0 = make_randn((size_t) conv_dim * 3, rng, 0.2f);
    auto h_dt = make_randn((size_t) hv, rng, 0.3f);
    std::vector<float> h_a(hv);
    for (int h = 0; h < hv; ++h) h_a[h] = -0.25f - 0.1f * (float) (h % 5);
    auto h_state0 = make_randn((size_t) hv * s_dim * s_dim, rng, 0.08f);
    auto h_onorm = make_randn((size_t) s_dim, rng, 0.5f);
    for (float& w : h_onorm) w = 1.0f + 0.1f * w;

    // Stock path
    float* d_proj_ref = d_up(h_qkv_raw);
    float* d_z_ref = d_up(h_z_raw);
    float* d_a_ref = d_up(h_alpha_raw);
    float* d_b_ref = d_up(h_beta_raw);
    float* d_cw = d_up(h_conv_w);
    float* d_hist_ref = d_up(h_hist0);
    float* d_dt = d_up(h_dt);
    float* d_ssm_a = d_up(h_a);
    float* d_state_ref = d_up(h_state0);
    float* d_onorm = d_up(h_onorm);
    float* d_qkv_tmp = d_alloc<float>((size_t) rows * conv_dim);
    float* d_out_ref = d_alloc<float>((size_t) rows * d_inner);

    conv4_silu(d_proj_ref, d_hist_ref, d_cw, d_qkv_tmp, conv_dim, rows, nullptr);
    if (sigmoid_gate) {
        gdn_step_sigmoid(d_qkv_tmp, d_a_ref, d_b_ref, d_dt, d_ssm_a, d_state_ref, d_z_ref, d_onorm, d_out_ref,
                         s_dim, hv, hk, rows, eps, nullptr);
    } else {
        gdn_step(d_qkv_tmp, d_a_ref, d_b_ref, d_dt, d_ssm_a, d_state_ref, d_z_ref, d_onorm, d_out_ref,
                 s_dim, hv, hk, rows, eps, nullptr);
    }
    ck(cudaDeviceSynchronize(), "stock gdn");

    // HIP WMMA path (optionally merged strided qkv_gate_ and beta_alpha_)
    float* d_qkv_in = nullptr;
    float* d_z_in = nullptr;
    int qkv_stride = conv_dim, z_stride = d_inner;
    float* d_merged_qg = nullptr;
    if (merged_strided) {
        const int tot = conv_dim + d_inner;
        std::vector<float> mg((size_t) rows * tot);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(h_qkv_raw.data() + (size_t) r * conv_dim, conv_dim, mg.data() + (size_t) r * tot);
            std::copy_n(h_z_raw.data() + (size_t) r * d_inner, d_inner, mg.data() + (size_t) r * tot + conv_dim);
        }
        d_merged_qg = d_up(mg);
        d_qkv_in = d_merged_qg;
        d_z_in = d_merged_qg + conv_dim;
        qkv_stride = tot;
        z_stride = tot;
    } else {
        d_qkv_in = d_proj_ref;
        d_z_in = d_z_ref;
    }

    float* d_a_in = nullptr;
    float* d_b_in = nullptr;
    int ab_stride = hv;
    float* d_merged_ab = nullptr;
    if (merged_strided) {
        std::vector<float> ab((size_t) rows * 2 * hv);
        for (int r = 0; r < rows; ++r) {
            std::copy_n(h_beta_raw.data() + (size_t) r * hv, hv, ab.data() + (size_t) r * 2 * hv);
            std::copy_n(h_alpha_raw.data() + (size_t) r * hv, hv, ab.data() + (size_t) r * 2 * hv + hv);
        }
        d_merged_ab = d_up(ab);
        d_b_in = d_merged_ab;
        d_a_in = d_merged_ab + hv;
        ab_stride = 2 * hv;
    } else {
        d_a_in = d_up(h_alpha_raw);
        d_b_in = d_up(h_beta_raw);
    }

    float* d_hist_got = d_up(h_hist0);
    float* d_state_got = d_up(h_state0);
    float* d_out_got = d_alloc<float>((size_t) rows * d_inner);
    float* d_gtmp = d_alloc<float>((size_t) rows * hv);
    float* d_btmp = d_alloc<float>((size_t) rows * hv);
    const size_t work_bytes = (size_t) rows * (size_t) conv_dim * sizeof(float);
    void* d_work = d_alloc<uint8_t>(work_bytes);

    q4_gdn_prompt_override(1);
    const bool ran = q4_gdn_prompt_fused(d_qkv_in, qkv_stride, d_z_in, z_stride, d_a_in, d_b_in, ab_stride,
                                         d_cw, d_hist_got, d_dt, d_ssm_a, d_state_got, d_onorm, d_out_got,
                                         d_gtmp, d_btmp, d_work, work_bytes, s_dim, hv, hk, rows, eps,
                                         sigmoid_gate, nullptr);
    ck(cudaDeviceSynchronize(), "hip gdn");
    if (!ran) fail("q4_gdn_prompt_fused returned false");

    auto out_ref = d_dn(d_out_ref, (size_t) rows * d_inner);
    auto out_got = d_dn(d_out_got, (size_t) rows * d_inner);
    auto st_ref = d_dn(d_state_ref, (size_t) hv * s_dim * s_dim);
    auto st_got = d_dn(d_state_got, (size_t) hv * s_dim * s_dim);
    auto hi_ref = d_dn(d_hist_ref, (size_t) conv_dim * 3);
    auto hi_got = d_dn(d_hist_got, (size_t) conv_dim * 3);

    const Stats so = cmp(out_got, out_ref);
    const Stats ss = cmp(st_got, st_ref);
    const Stats sh = cmp(hi_got, hi_ref);
    if (so.nans || ss.nans || sh.nans || so.l2_rel > 5e-3 || ss.l2_rel > 5e-3 || sh.max_abs > 1e-6f)
        fail("gdn_prompt_hip tolerance exceeded");
    std::printf("PASS gdn_prompt_hip HV=%d rows=%d %s %s: out(max=%.3e l2=%.3e) state(max=%.3e l2=%.3e) hist(max=%.3e)\n",
                hv, rows, sigmoid_gate ? "sigm" : "silu", merged_strided ? "strided" : "contig",
                so.max_abs, so.l2_rel, ss.max_abs, ss.l2_rel, sh.max_abs);

    (void) cudaFree(d_proj_ref); (void) cudaFree(d_z_ref); (void) cudaFree(d_a_ref); (void) cudaFree(d_b_ref);
    (void) cudaFree(d_cw); (void) cudaFree(d_hist_ref); (void) cudaFree(d_dt); (void) cudaFree(d_ssm_a);
    (void) cudaFree(d_state_ref); (void) cudaFree(d_onorm); (void) cudaFree(d_qkv_tmp); (void) cudaFree(d_out_ref);
    if (d_merged_qg) (void) cudaFree(d_merged_qg);
    if (d_merged_ab) (void) cudaFree(d_merged_ab);
    else { (void) cudaFree(d_a_in); (void) cudaFree(d_b_in); }
    (void) cudaFree(d_hist_got); (void) cudaFree(d_state_got); (void) cudaFree(d_out_got);
    (void) cudaFree(d_gtmp); (void) cudaFree(d_btmp); (void) cudaFree(d_work);
}

void test_i8_k128(int ty, int n_out, int K, int n_mats, int max_rows, bool use_ids, bool use_from, bool use_at) {
    std::mt19937 rng(500 + ty * 31 + n_out + max_rows + (use_ids ? 1 : 0) + (use_from ? 2 : 0) + (use_at ? 4 : 0));
    const size_t row_bytes = (ty == 8) ? (size_t) (K / 32) * 34u :
                             (ty == 11) ? (size_t) (K / 256) * 110u :
                             (ty == 12) ? (size_t) (K / 256) * 144u :
                             (ty == 13) ? (size_t) (K / 256) * 176u :
                             (size_t) (K / 256) * 210u;
    const size_t mat_bytes = (size_t) n_out * row_bytes;
    const size_t pad_gap = use_at ? 256u : 0u;
    const size_t stride_bytes = mat_bytes + pad_gap;

    // Generate valid random blocks (with well-behaved FP16 scales so no NaN/Inf).
    std::vector<uint8_t> h_w((size_t) n_mats * stride_bytes);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (uint8_t) (rng() & 255u);
    std::uniform_real_distribution<float> sd(-0.25f, 0.25f);
    for (int e = 0; e < n_mats; ++e) {
        uint8_t* m = h_w.data() + (size_t) e * stride_bytes;
        for (int r = 0; r < n_out; ++r) {
            uint8_t* row = m + (size_t) r * row_bytes;
            if (ty == 8) {
                for (int b = 0; b < K / 32; ++b) {
                    uint16_t d = __half_as_ushort(__float2half(sd(rng)));
                    std::memcpy(row + (size_t) b * 34u, &d, 2);
                }
            } else if (ty == 11) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint16_t d = __half_as_ushort(__float2half(sd(rng)));
                    std::memcpy(row + (size_t) sb * 110u + 108, &d, 2);
                }
            } else if (ty == 12 || ty == 13) {
                const size_t bb = (ty == 12) ? 144u : 176u;
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint16_t d = __half_as_ushort(__float2half(std::fabs(sd(rng))));
                    uint16_t dm = __half_as_ushort(__float2half(std::fabs(sd(rng))));
                    std::memcpy(row + (size_t) sb * bb + 0, &d, 2);
                    std::memcpy(row + (size_t) sb * bb + 2, &dm, 2);
                }
            } else if (ty == 14) {
                for (int sb = 0; sb < K / 256; ++sb) {
                    uint16_t d = __half_as_ushort(__float2half(sd(rng)));
                    std::memcpy(row + (size_t) sb * 210u + 208, &d, 2);
                }
            }
        }
    }

    std::vector<int32_t> h_bounds(n_mats + 1, 0);
    int total_rows = 0;
    for (int e = 0; e < n_mats; ++e) {
        const int r = (e == 0) ? max_rows : (int) (rng() % (max_rows + 1));
        total_rows += r;
        h_bounds[e + 1] = total_rows;
    }
    const int n_src_rows = total_rows + 5;
    auto h_x = make_randn((size_t) n_src_rows * K, rng, 0.5f);

    std::vector<int32_t> h_ids(total_rows), h_from(total_rows);
    for (int i = 0; i < total_rows; ++i) {
        h_ids[i] = total_rows - 1 - i;
        h_from[i] = (i * 7 + 3) % n_src_rows;
    }
    std::vector<int64_t> h_at(n_mats);
    for (int e = 0; e < n_mats; ++e) h_at[e] = (int64_t) (n_mats - 1 - e) * (int64_t) stride_bytes;

    const int64_t ldy = n_out + 13;
    uint8_t* d_w = d_up(h_w);
    float* d_x = d_up(h_x);
    int32_t* d_bounds = d_up(h_bounds);
    int32_t* d_ids = use_ids ? d_up(h_ids) : nullptr;
    int32_t* d_from = use_from ? d_up(h_from) : nullptr;
    int64_t* d_at = use_at ? d_up(h_at) : nullptr;

    const int q_rows = use_from ? n_src_rows : total_rows;
    const size_t xq_bytes = (size_t) q_rows * (size_t) K + 2u * (size_t) q_rows * (size_t) (K / 32) * sizeof(float);
    void* d_xq = d_alloc<uint8_t>(xq_bytes);
    strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, K, q_rows, K, d_xq, nullptr);

    float* d_ref = d_alloc<float>((size_t) total_rows * (size_t) ldy);
    float* d_got = d_alloc<float>((size_t) total_rows * (size_t) ldy);
    ck(cudaMemset(d_ref, 0, (size_t) total_rows * (size_t) ldy * sizeof(float)), "zero ref");
    ck(cudaMemset(d_got, 0, (size_t) total_rows * (size_t) ldy * sizeof(float)), "zero got");

    const size_t call_stride = use_at ? 0u : stride_bytes;
    if (!strata::kernels::gemm_iq_i8_grouped(ty, d_w, call_stride, n_out, K, d_xq, q_rows, d_bounds, n_mats, max_rows,
                                             d_ids, d_ref, ldy, nullptr, d_from, d_at))
        fail("gemm_iq_i8_grouped returned false");
    hip_i8_k128_override(1);
    if (!hip_i8_k128_grouped(ty, d_w, call_stride, n_out, K, d_xq, q_rows, d_bounds, n_mats, max_rows,
                             d_ids, d_got, ldy, nullptr, d_from, d_at))
        fail("hip_i8_k128_grouped returned false");
    ck(cudaDeviceSynchronize(), "sync k128");

    auto ref = d_dn(d_ref, (size_t) total_rows * (size_t) ldy);
    auto got = d_dn(d_got, (size_t) total_rows * (size_t) ldy);
    int bit_diffs = 0;
    float max_abs = 0.0f;
    for (int r = 0; r < total_rows; ++r) {
        for (int c = 0; c < n_out; ++c) {
            const float a = got[(size_t) r * ldy + c];
            const float b = ref[(size_t) r * ldy + c];
            uint32_t ua, ub;
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            if (ua != ub) ++bit_diffs;
            const float d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
        }
    }
    if (bit_diffs != 0) fail("i8_k128 was not 0-ULP bit-identical to gemm_iq_i8_grouped");
    std::printf("PASS i8_k128 ty=%d [%dx%d] mats=%d max_r=%d ids=%d from=%d at=%d: bit_diffs=%d max_abs=%.3e\n",
                ty, n_out, K, n_mats, max_rows, (int) use_ids, (int) use_from, (int) use_at, bit_diffs, max_abs);

    (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_bounds);
    if (d_ids) (void) cudaFree(d_ids);
    if (d_from) (void) cudaFree(d_from);
    if (d_at) (void) cudaFree(d_at);
    (void) cudaFree(d_xq); (void) cudaFree(d_ref); (void) cudaFree(d_got);
}

void test_gr_up_gate_mean(int ty, int n_embd, int rows) {
    std::mt19937 rng(900 + ty * 41 + rows);
    constexpr int hc = 4, K = 256;
    const int n_out = hc * n_embd;
    const size_t row_bytes = (ty == 8) ? (size_t) (K / 32) * 34u :
                             (ty == 11) ? (size_t) (K / 256) * 110u :
                             (ty == 12) ? (size_t) (K / 256) * 144u :
                             (ty == 13) ? (size_t) (K / 256) * 176u :
                             (size_t) (K / 256) * 210u;
    std::vector<uint8_t> h_w((size_t) n_out * row_bytes);
    for (uint8_t& b : h_w) b = (uint8_t) (rng() & 255u);
    std::uniform_real_distribution<float> sd(-0.25f, 0.25f);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = h_w.data() + (size_t) r * row_bytes;
        if (ty == 8) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = __half_as_ushort(__float2half(sd(rng)));
                std::memcpy(row + (size_t) b * 34u, &d, 2);
            }
        } else if (ty == 11) {
            uint16_t d = __half_as_ushort(__float2half(sd(rng)));
            std::memcpy(row + 108, &d, 2);
        } else if (ty == 12 || ty == 13) {
            uint16_t d = __half_as_ushort(__float2half(std::fabs(sd(rng))));
            uint16_t dm = __half_as_ushort(__float2half(std::fabs(sd(rng))));
            std::memcpy(row + 0, &d, 2);
            std::memcpy(row + 2, &dm, 2);
        } else {
            uint16_t d = __half_as_ushort(__float2half(sd(rng)));
            std::memcpy(row + 208, &d, 2);
        }
    }
    auto h_lo = make_randn((size_t) rows * K, rng, 0.5f);
    auto h_xn = make_randn((size_t) rows * hc * n_embd, rng, 0.5f);
    std::vector<int32_t> h_bounds = {0, rows};

    uint8_t* d_w = d_up(h_w);
    float* d_lo = d_up(h_lo);
    float* d_xn = d_up(h_xn);
    int32_t* d_bounds = d_up(h_bounds);
    const size_t xq_bytes = (size_t) rows * K + 2u * (size_t) rows * (K / 32) * sizeof(float);
    void* d_xq = d_alloc<uint8_t>(xq_bytes);
    strata::kernels::gemm_iq_i8_quantize(d_lo, nullptr, K, rows, K, d_xq, nullptr);

    float* d_gate = d_alloc<float>((size_t) rows * n_out);
    float* d_ref = d_alloc<float>((size_t) rows * n_embd);
    float* d_got = d_alloc<float>((size_t) rows * n_embd);

    if (!strata::kernels::gemm_iq_i8_grouped(ty, d_w, 0, n_out, K, d_xq, rows, d_bounds, 1, rows,
                                             nullptr, d_gate, n_out, nullptr, nullptr, nullptr))
        fail("ref gemm_iq_i8_grouped failed");
    q4_gr_gate_mean_quant(d_xn, d_gate, d_ref, nullptr, n_embd, hc, rows, nullptr);

    hip_i8_k128_override(1);
    if (!hip_gr_up_gate_mean_k128(ty, d_w, n_embd, hc, K, d_xq, d_xn, d_got, rows, nullptr))
        fail("hip_gr_up_gate_mean_k128 returned false");
    ck(cudaDeviceSynchronize(), "sync gr_up");

    auto ref = d_dn(d_ref, (size_t) rows * n_embd);
    auto got = d_dn(d_got, (size_t) rows * n_embd);
    const Stats st = cmp(got, ref);
    if (st.nans != 0 || st.max_abs > 1e-5f || st.l2_rel > 1e-6) fail("gr_up_gate_mean_k128 tolerance exceeded");
    std::printf("PASS gr_up_gate_mean_k128 ty=%d n_embd=%d rows=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                ty, n_embd, rows, st.max_abs, st.l2_rel, st.nans);

    (void) cudaFree(d_w); (void) cudaFree(d_lo); (void) cudaFree(d_xn); (void) cudaFree(d_bounds);
    (void) cudaFree(d_xq); (void) cudaFree(d_gate); (void) cudaFree(d_ref); (void) cudaFree(d_got);
}

void test_gr_norm_i8m(bool write_prev, int rows) {
    std::mt19937 rng(1200 + (write_prev ? 17 : 3) + rows);
    constexpr int n_embd = 2048, hc = 4, K = hc * n_embd;
    const float eps = 1e-6f;
    auto h_r = make_randn((size_t) rows * K, rng, 0.5f);
    auto h_bo = make_randn((size_t) rows * n_embd, rng, 0.4f);
    auto h_inj = make_randn((size_t) rows * hc, rng, 0.5f);
    auto h_wn = make_randn((size_t) K, rng, 0.2f);
    for (float& w : h_wn) w += 1.0f;

    float* d_r_ref = d_up(h_r);
    float* d_r_got = d_up(h_r);
    float* d_bo = d_up(h_bo);
    float* d_inj = d_up(h_inj);
    float* d_wn = d_up(h_wn);
    float* d_xn_ref = d_alloc<float>((size_t) rows * K);
    float* d_xn_got = d_alloc<float>((size_t) rows * K);
    const size_t xq_bytes = (size_t) rows * K + 2u * (size_t) rows * (K / 32) * sizeof(float);
    uint8_t* d_xq_ref = d_alloc<uint8_t>(xq_bytes);
    uint8_t* d_xq_got = d_alloc<uint8_t>(xq_bytes);

    if (write_prev) {
        q4_gr_write_norm_quant(d_r_ref, d_bo, d_inj, d_wn, d_xn_ref, nullptr, n_embd, hc, rows, eps, nullptr, nullptr);
        q4_gr_write_norm_quant(d_r_got, d_bo, d_inj, d_wn, d_xn_got, nullptr, n_embd, hc, rows, eps, nullptr, d_xq_got);
    } else {
        q4_gr_norm_quant(d_r_ref, d_wn, d_xn_ref, nullptr, n_embd, hc, rows, eps, nullptr, nullptr);
        q4_gr_norm_quant(d_r_got, d_wn, d_xn_got, nullptr, n_embd, hc, rows, eps, nullptr, d_xq_got);
    }
    strata::kernels::gemm_iq_i8_quantize(d_xn_ref, nullptr, K, rows, K, d_xq_ref, nullptr);
    ck(cudaDeviceSynchronize(), "sync gr_norm_i8m");

    auto xn_ref = d_dn(d_xn_ref, (size_t) rows * K);
    auto xn_got = d_dn(d_xn_got, (size_t) rows * K);
    auto xq_ref = d_dn(d_xq_ref, xq_bytes);
    auto xq_got = d_dn(d_xq_got, xq_bytes);
    int xn_diffs = 0, xq_diffs = 0;
    for (size_t i = 0; i < xn_ref.size(); ++i) if (std::memcmp(&xn_ref[i], &xn_got[i], 4) != 0) ++xn_diffs;
    for (size_t i = 0; i < xq_bytes; ++i) if (xq_ref[i] != xq_got[i]) ++xq_diffs;
    if (xn_diffs != 0 || xq_diffs != 0) fail("gr_norm_i8m was not bit-identical to i8m_quantize4");
    std::printf("PASS gr_norm_i8m write_prev=%d rows=%d: xn_bit_diffs=%d xq_byte_diffs=%d\n",
                (int) write_prev, rows, xn_diffs, xq_diffs);

    (void) cudaFree(d_r_ref); (void) cudaFree(d_r_got); (void) cudaFree(d_bo); (void) cudaFree(d_inj);
    (void) cudaFree(d_wn); (void) cudaFree(d_xn_ref); (void) cudaFree(d_xn_got);
    (void) cudaFree(d_xq_ref); (void) cudaFree(d_xq_got);
}

std::vector<uint8_t> make_quant_mat(int ty, int n_out, int K, std::mt19937& rng, size_t& out_row_bytes) {
    out_row_bytes = (ty == 8) ? (size_t) (K / 32) * 34u :
                    (ty == 12) ? (size_t) (K / 256) * 144u :
                    (ty == 13) ? (size_t) (K / 256) * 176u :
                    (size_t) (K / 256) * 210u;
    std::vector<uint8_t> w((size_t) n_out * out_row_bytes);
    for (uint8_t& b : w) b = (uint8_t) (rng() & 255u);
    std::uniform_real_distribution<float> sd(-0.02f, 0.02f);
    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = w.data() + (size_t) r * out_row_bytes;
        if (ty == 8) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = __half_as_ushort(__float2half(sd(rng) * 0.1f));
                std::memcpy(row + (size_t) b * 34u, &d, 2);
            }
        } else if (ty == 12 || ty == 13) {
            const size_t bb = (ty == 12) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint16_t d = __half_as_ushort(__float2half(std::fabs(sd(rng)) * 0.02f));
                uint16_t dm = __half_as_ushort(__float2half(std::fabs(sd(rng)) * 0.02f));
                std::memcpy(row + (size_t) sb * bb + 0, &d, 2);
                std::memcpy(row + (size_t) sb * bb + 2, &dm, 2);
            }
        } else if (ty == 14) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint16_t d = __half_as_ushort(__float2half(sd(rng) * 0.01f));
                std::memcpy(row + (size_t) sb * 210u + 208, &d, 2);
            }
        }
    }
    return w;
}

std::vector<float> dequant_mat_f32(int ty, const std::vector<uint8_t>& w, int n_out, int K, size_t row_bytes) {
    std::vector<float> out((size_t) n_out * K, 0.0f);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* row = w.data() + (size_t) r * row_bytes;
        float* dst = out.data() + (size_t) r * K;
        if (ty == 8) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d;
                std::memcpy(&d, row + (size_t) b * 34u, 2);
                const float df = __half2float(__ushort_as_half(d));
                const int8_t* qs = reinterpret_cast<const int8_t*>(row + (size_t) b * 34u + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = df * (float) qs[i];
            }
        } else if (ty == 12 || ty == 13) {
            const size_t bb = (ty == 12) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                const uint8_t* b = row + (size_t) sb * bb;
                uint16_t dh, dmh;
                std::memcpy(&dh, b, 2);
                std::memcpy(&dmh, b + 2, 2);
                const float d = __half2float(__ushort_as_half(dh));
                const float dm = __half2float(__ushort_as_half(dmh));
                const uint8_t* sc = b + 4;
                const uint8_t* qh = (ty == 13) ? (b + 16) : nullptr;
                const uint8_t* qs = b + ((ty == 13) ? 48 : 16);
                for (int j = 0; j < 8; ++j) {
                    uint8_t s, m;
                    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
                    else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                    const float ds = d * (float) s, dmn = dm * (float) m;
                    const int g = j >> 1;
                    const int hi_nib = j & 1;
                    for (int l = 0; l < 32; ++l) {
                        int q = (qs[g * 32 + l] >> (4 * hi_nib)) & 0xF;
                        if (qh && (qh[l] & (1u << j))) q |= 16;
                        dst[sb * 256 + j * 32 + l] = ds * (float) q - dmn;
                    }
                }
            }
        } else if (ty == 14) {
            for (int sb = 0; sb < K / 256; ++sb) {
                const uint8_t* b = row + (size_t) sb * 210u;
                const uint8_t* ql = b;
                const uint8_t* qh = b + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
                uint16_t dh;
                std::memcpy(&dh, b + 208, 2);
                const float d = __half2float(__ushort_as_half(dh));
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((ql[64 * n + 32 + l] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((ql[64 * n + 32 + l] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32;
                        dst[sb * 256 + 128 * n + l + 0]  = d * (float) sc[8 * n + is + 0] * (float) q1;
                        dst[sb * 256 + 128 * n + l + 32] = d * (float) sc[8 * n + is + 2] * (float) q2;
                        dst[sb * 256 + 128 * n + l + 64] = d * (float) sc[8 * n + is + 4] * (float) q3;
                        dst[sb * 256 + 128 * n + l + 96] = d * (float) sc[8 * n + is + 6] * (float) q4;
                    }
                }
            }
        }
    }
    return out;
}

void test_f16_wmma_dense(int n_out, int K, int rows, int ldy_pad) {
    std::mt19937 rng(1400 + n_out * 3 + K + rows);
    size_t row_bytes = 0;
    auto h_w = make_quant_mat(8, n_out, K, rng, row_bytes);
    auto h_x = make_randn((size_t) rows * K, rng, 0.4f);
    const int64_t ldy = n_out + ldy_pad;

    uint8_t* d_w = d_up(h_w);
    float* d_x = d_up(h_x);
    uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
    hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
    float* d_got = d_alloc<float>((size_t) rows * ldy);
    ck(cudaMemset(d_got, 0, (size_t) rows * ldy * sizeof(float)), "zero");

    hip_f16_wmma_override(1);
    if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_got, ldy, nullptr))
        fail("hip_f16_wmma_dense returned false");
    ck(cudaDeviceSynchronize(), "sync f16 dense");

    // Exact FP32 reference via GPU gemv_f32 (or CPU dot)
    auto h_wf = dequant_mat_f32(8, h_w, n_out, K, row_bytes);
    float* d_wf = d_up(h_wf);
    float* d_ref = d_alloc<float>((size_t) rows * n_out);
    gemv_f32(d_wf, d_x, d_ref, K, n_out, n_out, rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync ref");

    auto ref = d_dn(d_ref, (size_t) rows * n_out);
    auto got = d_dn(d_got, (size_t) rows * ldy);
    std::vector<float> ga((size_t) rows * n_out);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < n_out; ++c) ga[(size_t) r * n_out + c] = got[(size_t) r * ldy + c];
    const Stats st = cmp(ga, ref);
    if (st.nans != 0 || st.l2_rel > 2e-3) fail("f16_wmma_dense tolerance exceeded");
    std::printf("PASS f16_wmma_dense Q8_0 [%dx%d] rows=%d pad=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                n_out, K, rows, ldy_pad, st.max_abs, st.l2_rel, st.nans);

    (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_wf);
    (void) cudaFree(d_xf16); (void) cudaFree(d_ref); (void) cudaFree(d_got);
}

void test_f16_wmma_gr_up(int n_embd, int rows, bool gr_xn_f16, int gr_xn_stride = 0, int out_f16_stride = 0) {
    std::mt19937 rng(1500 + n_embd + rows + (gr_xn_f16 ? 7 : 0) + gr_xn_stride);
    constexpr int hc = 4, K = 256;
    const int n_out = hc * n_embd;
    const int xstr = (gr_xn_stride > 0) ? gr_xn_stride : n_out;
    const int ostr = (out_f16_stride > 0) ? out_f16_stride : n_embd;
    size_t row_bytes = 0;
    auto h_w = make_quant_mat(8, n_out, K, rng, row_bytes);
    auto h_lo = make_randn((size_t) rows * K, rng, 0.5f);
    auto h_xn = make_randn((size_t) rows * hc * n_embd, rng, 0.5f);

    uint8_t* d_w = d_up(h_w);
    auto h_wf = dequant_mat_f32(8, h_w, n_out, K, row_bytes);
    float* d_wf = d_up(h_wf);
    float* d_lo = d_up(h_lo);
    float* d_xn = d_up(h_xn);
    uint16_t* d_lo16 = d_alloc<uint16_t>((size_t) rows * K);
    hip_f32_to_f16_rows(d_lo, d_lo16, rows, K, K, nullptr);
    uint16_t* d_xn16 = nullptr;
    if (gr_xn_f16) {
        d_xn16 = d_alloc<uint16_t>((size_t) rows * xstr);
        hip_f32_to_f16_rows(d_xn, d_xn16, rows, n_out, n_out, nullptr, nullptr, xstr);
    }

    float* d_gate = d_alloc<float>((size_t) rows * n_out);
    float* d_ref = d_alloc<float>((size_t) rows * n_embd);
    float* d_got = d_alloc<float>((size_t) rows * n_embd);
    uint16_t* d_got16 = d_alloc<uint16_t>((size_t) rows * ostr);

    gemv_f32(d_wf, d_lo, d_gate, K, n_out, n_out, rows, nullptr);
    q4_gr_gate_mean_quant(d_xn, d_gate, d_ref, nullptr, n_embd, hc, rows, nullptr);

    hip_f16_wmma_override(1);
    if (!hip_f16_wmma_gr_up_gate_mean(8, d_w, n_embd, hc, K, d_lo16,
                                      gr_xn_f16 ? (const void*) d_xn16 : (const void*) d_xn, gr_xn_f16,
                                      d_got, d_got16, rows, nullptr, gr_xn_stride, out_f16_stride))
        fail("hip_f16_wmma_gr_up_gate_mean returned false");
    ck(cudaDeviceSynchronize(), "sync f16 gr_up");

    auto ref = d_dn(d_ref, (size_t) rows * n_embd);
    auto got = d_dn(d_got, (size_t) rows * n_embd);
    auto got16_raw = d_dn(d_got16, (size_t) rows * ostr);
    std::vector<float> got16_f((size_t) rows * n_embd);
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < n_embd; ++c)
            got16_f[(size_t) t * n_embd + c] = __half2float(__ushort_as_half(got16_raw[(size_t) t * ostr + c]));

    const Stats st = cmp(got, ref);
    const Stats st16 = cmp(got16_f, got);
    if (st.nans != 0 || st.l2_rel > 2e-3 || st16.l2_rel > 2e-3) fail("f16_wmma_gr_up tolerance exceeded");
    std::printf("PASS f16_wmma_gr_up n_embd=%d rows=%d xn16=%d xstr=%d ostr=%d: max_abs=%.3e l2_rel=%.3e f16_l2=%.3e nans=%d\n",
                n_embd, rows, (int) gr_xn_f16, xstr, ostr, st.max_abs, st.l2_rel, st16.l2_rel, st.nans);

    (void) cudaFree(d_w); (void) cudaFree(d_wf); (void) cudaFree(d_lo); (void) cudaFree(d_xn);
    (void) cudaFree(d_lo16); (void) cudaFree(d_gate);
    (void) cudaFree(d_ref); (void) cudaFree(d_got); (void) cudaFree(d_got16);
    if (d_xn16) (void) cudaFree(d_xn16);
}

void test_f16_wmma_moe(int gu_ty, int d_ty, int n_embd, int n_ff, int n_tok, int n_exp, int n_used, float clamp) {
    std::mt19937 rng(1700 + gu_ty * 19 + d_ty * 7 + n_tok + (clamp > 0 ? 11 : 0));
    size_t gu_rb = 0, d_rb = 0;
    const size_t gu_bytes = (size_t) n_ff * ((gu_ty == 8) ? (size_t) (n_embd / 32) * 34u :
                                             (gu_ty == 12) ? (size_t) (n_embd / 256) * 144u :
                                             (size_t) (n_embd / 256) * 176u);
    const size_t d_bytes = (size_t) n_embd * ((d_ty == 8) ? (size_t) (n_ff / 32) * 34u :
                                              (d_ty == 12) ? (size_t) (n_ff / 256) * 144u :
                                              (d_ty == 13) ? (size_t) (n_ff / 256) * 176u :
                                              (size_t) (n_ff / 256) * 210u);
    const size_t slot_stride = ((gu_bytes * 2u + d_bytes) + 255u) & ~size_t(255);
    std::vector<uint8_t> h_slots((size_t) n_exp * slot_stride, 0);
    std::vector<int64_t> h_at(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        h_at[e] = (int64_t) (n_exp - 1 - e) * (int64_t) slot_stride;
        auto wg = make_quant_mat(gu_ty, n_ff, n_embd, rng, gu_rb);
        auto wu = make_quant_mat(gu_ty, n_ff, n_embd, rng, gu_rb);
        auto wd = make_quant_mat(d_ty, n_embd, n_ff, rng, d_rb);
        uint8_t* dst = h_slots.data() + h_at[e];
        std::memcpy(dst, wg.data(), gu_bytes);
        std::memcpy(dst + gu_bytes, wu.data(), gu_bytes);
        std::memcpy(dst + 2u * gu_bytes, wd.data(), d_bytes);
    }

    auto h_x = make_randn((size_t) n_tok * n_embd, rng, 0.35f);
    std::vector<float> h_wt((size_t) n_tok * n_used);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> buckets(n_exp);
    for (int t = 0; t < n_tok; ++t) {
        float s = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            int e = (t * 3 + k * 2 + (int) (rng() % n_exp)) % n_exp;
            buckets[e].push_back({t, t * n_used + k});
            h_wt[(size_t) t * n_used + k] = 0.1f + 0.2f * (float) (k + 1);
            s += h_wt[(size_t) t * n_used + k];
        }
        for (int k = 0; k < n_used; ++k) h_wt[(size_t) t * n_used + k] /= s;
    }

    std::vector<int32_t> h_bounds(n_exp + 1, 0), h_rows_in, h_rows_out;
    std::vector<uint32_t> h_tiles;
    int max_rows = 0;
    for (int e = 0; e < n_exp; ++e) {
        const int cnt = (int) buckets[e].size();
        max_rows = std::max(max_rows, cnt);
        for (auto [ri, ro] : buckets[e]) {
            h_rows_in.push_back(ri);
            h_rows_out.push_back(ro);
        }
        h_bounds[e + 1] = (int32_t) h_rows_in.size();
        for (int tb = 0; tb * 128 < cnt; ++tb) h_tiles.push_back((uint32_t) e | ((uint32_t) tb << 16));
    }
    const int rc = (int) h_rows_in.size();

    uint8_t* d_slots = d_up(h_slots);
    int64_t* d_at = d_up(h_at);
    float* d_x = d_up(h_x);
    float* d_wt = d_up(h_wt);
    int32_t* d_bounds = d_up(h_bounds);
    int32_t* d_rin = d_up(h_rows_in);
    int32_t* d_rout = d_up(h_rows_out);
    uint32_t* d_tiles = d_up(h_tiles);

    // Reference: existing i8_grouped gate + up + swiglu_clamp_f32 + i8_grouped down + moe_sum
    const size_t xq_bytes = (size_t) n_tok * n_embd + 2u * (size_t) n_tok * (n_embd / 32) * sizeof(float);
    void* d_xq = d_alloc<uint8_t>(xq_bytes);
    strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, n_embd, n_tok, n_embd, d_xq, nullptr);
    float* d_g = d_alloc<float>((size_t) rc * n_ff);
    float* d_u = d_alloc<float>((size_t) rc * n_ff);
    if (!strata::kernels::gemm_iq_i8_grouped(gu_ty, d_slots, 0, n_ff, n_embd, d_xq, n_tok, d_bounds, n_exp, max_rows,
                                             nullptr, d_g, n_ff, nullptr, d_rin, d_at))
        fail("ref moe gate failed");
    if (!strata::kernels::gemm_iq_i8_grouped(gu_ty, d_slots + gu_bytes, 0, n_ff, n_embd, d_xq, n_tok, d_bounds, n_exp,
                                             max_rows, nullptr, d_u, n_ff, nullptr, d_rin, d_at))
        fail("ref moe up failed");
    swiglu_clamp(d_g, d_u, d_g, rc * n_ff, clamp > 0.0f ? clamp : 1e30f, nullptr);

    const size_t hq_bytes = (size_t) rc * n_ff + 2u * (size_t) rc * (n_ff / 32) * sizeof(float);
    void* d_hq = d_alloc<uint8_t>(hq_bytes);
    strata::kernels::gemm_iq_i8_quantize(d_g, nullptr, n_ff, rc, n_ff, d_hq, nullptr);
    float* d_dx_ref = d_alloc<float>((size_t) rc * n_embd);
    if (!strata::kernels::gemm_iq_i8_grouped(d_ty, d_slots + 2u * gu_bytes, 0, n_embd, n_ff, d_hq, rc, d_bounds, n_exp,
                                             max_rows, d_rout, d_dx_ref, n_embd, nullptr, nullptr, d_at))
        fail("ref moe down failed");
    auto h_shared = make_randn((size_t) n_tok * n_embd, rng, 0.3f);
    float* d_out_ref = d_up(h_shared);
    moe_sum(d_dx_ref, d_wt, d_out_ref, n_embd, n_used, n_tok, nullptr);

    // F16 WMMA path
    uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) n_tok * n_embd);
    hip_f32_to_f16_rows(d_x, d_xf16, n_tok, n_embd, n_embd, nullptr);
    uint16_t* d_hf16 = d_alloc<uint16_t>((size_t) rc * n_ff);
    uint16_t* d_dxf16 = d_alloc<uint16_t>((size_t) rc * n_embd);
    float* d_dx_f32 = d_alloc<float>((size_t) rc * n_embd);
    float* d_out_got = d_up(h_shared);

    hip_f16_wmma_override(1);
    if (!hip_f16_wmma_moe_pair(gu_ty, d_slots, d_at, gu_bytes, n_ff, n_embd, d_xf16,
                               d_tiles, (int) h_tiles.size(), d_bounds, d_rin, d_hf16, clamp, nullptr))
        fail("hip_f16_wmma_moe_pair returned false");
    if (!hip_f16_wmma_moe_down(d_ty, d_slots, d_at, 2u * gu_bytes, n_embd, n_ff, d_hf16,
                               d_tiles, (int) h_tiles.size(), d_bounds, d_rout, d_dxf16, true, nullptr))
        fail("hip_f16_wmma_moe_down(f16) returned false");
    if (!hip_f16_wmma_moe_down(d_ty, d_slots, d_at, 2u * gu_bytes, n_embd, n_ff, d_hf16,
                               d_tiles, (int) h_tiles.size(), d_bounds, d_rout, d_dx_f32, false, nullptr))
        fail("hip_f16_wmma_moe_down(f32) returned false");
    hip_moe_sum_f16(d_dxf16, d_wt, d_out_got, n_embd, n_used, n_tok, nullptr);
    ck(cudaDeviceSynchronize(), "sync f16 moe");

    auto h_ref_h = d_dn(d_g, (size_t) rc * n_ff);
    auto h_got_h16 = d_dn(d_hf16, (size_t) rc * n_ff);
    std::vector<float> h_got_h(h_got_h16.size());
    for (size_t i = 0; i < h_got_h16.size(); ++i) h_got_h[i] = __half2float(__ushort_as_half(h_got_h16[i]));
    const Stats sh = cmp(h_got_h, h_ref_h);
    const Stats sd = cmp(d_dn(d_dx_f32, (size_t) rc * n_embd), d_dn(d_dx_ref, (size_t) rc * n_embd));
    const Stats so = cmp(d_dn(d_out_got, (size_t) n_tok * n_embd), d_dn(d_out_ref, (size_t) n_tok * n_embd));

    if (sh.nans || sd.nans || so.nans || sh.l2_rel > 1.5e-2 || sd.l2_rel > 2e-2 || so.l2_rel > 2e-2)
        fail("f16_wmma_moe tolerance exceeded");
    std::printf("PASS f16_wmma_moe gu=%d d=%d [%dx%d] tok=%d clamp=%.1f: pair_l2=%.3e down_l2=%.3e out_l2=%.3e nans=%d\n",
                gu_ty, d_ty, n_embd, n_ff, n_tok, clamp, sh.l2_rel, sd.l2_rel, so.l2_rel, sh.nans + sd.nans + so.nans);

    (void) cudaFree(d_slots); (void) cudaFree(d_at); (void) cudaFree(d_x); (void) cudaFree(d_wt);
    (void) cudaFree(d_bounds); (void) cudaFree(d_rin); (void) cudaFree(d_rout); (void) cudaFree(d_tiles);
    (void) cudaFree(d_xq); (void) cudaFree(d_g); (void) cudaFree(d_u); (void) cudaFree(d_hq);
    (void) cudaFree(d_dx_ref); (void) cudaFree(d_out_ref); (void) cudaFree(d_xf16); (void) cudaFree(d_hf16);
    (void) cudaFree(d_dxf16); (void) cudaFree(d_dx_f32); (void) cudaFree(d_out_got);
}

void bench_f16_vs_i8() {
    std::mt19937 rng(9999);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev0");
    ck(cudaEventCreate(&e1), "ev1");
    hip_i8_k128_override(1);
    hip_f16_wmma_override(1);

    auto bench_dense = [&](int rows, int n_out, int K) {
        size_t rb = 0;
        auto h_w = make_quant_mat(8, n_out, K, rng, rb);
        auto h_x = make_randn((size_t) rows * K, rng, 0.4f);
        std::vector<int32_t> h_b = {0, rows};
        uint8_t* d_w = d_up(h_w);
        float* d_x = d_up(h_x);
        int32_t* d_b = d_up(h_b);
        const size_t xq_bytes = (size_t) rows * K + 2u * (size_t) rows * (K / 32) * sizeof(float);
        void* d_xq = d_alloc<uint8_t>(xq_bytes);
        uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
        float* d_y = d_alloc<float>((size_t) rows * n_out);
        strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, K, rows, K, d_xq, nullptr);
        hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
        for (int i = 0; i < 3; ++i) {
            if (!hip_i8_k128_grouped(8, d_w, 0, n_out, K, d_xq, rows, d_b, 1, rows, nullptr, d_y, n_out, nullptr))
                fail("bench hip_i8_k128_grouped returned false");
            if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_y, n_out, nullptr))
                fail("bench hip_f16_wmma_dense returned false");
        }
        ck(cudaDeviceSynchronize(), "warm");
        constexpr int iters = 15;
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i)
            if (!hip_i8_k128_grouped(8, d_w, 0, n_out, K, d_xq, rows, d_b, 1, rows, nullptr, d_y, n_out, nullptr))
                fail("bench hip_i8_k128_grouped returned false");
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "s1");
        float ms_i8 = 0.0f;
        ck(cudaEventElapsedTime(&ms_i8, e0, e1), "el");
        ck(cudaEventRecord(e0), "r2");
        for (int i = 0; i < iters; ++i)
            if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_y, n_out, nullptr))
                fail("bench hip_f16_wmma_dense returned false");
        ck(cudaEventRecord(e1), "r3");
        ck(cudaEventSynchronize(e1), "s3");
        float ms_f16 = 0.0f;
        ck(cudaEventElapsedTime(&ms_f16, e0, e1), "el2");
        const double flops = 2.0 * (double) rows * (double) n_out * (double) K;
        std::printf("BENCH Dense Q8_0 [%dx%dx%d]: i8_k128=%.3f ms (%.1f TF) vs f16_wmma=%.3f ms (%.1f TF) -> %.2fx\n",
                    rows, n_out, K, ms_i8 / iters, flops / ((ms_i8 / iters) * 1e9),
                    ms_f16 / iters, flops / ((ms_f16 / iters) * 1e9), ms_i8 / ms_f16);
        (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_b);
        (void) cudaFree(d_xq); (void) cudaFree(d_xf16); (void) cudaFree(d_y);
    };

    bench_dense(2048, 6144, 2048);
    bench_dense(2048, 2048, 4096);
    bench_dense(2048, 512, 2048);
    // Dedicated Fused HC Down+Inject [2048 x 260 x 8192]
    {
        constexpr int rows = 2048, hc_lr = 256, hc = 4, n_out = 260, K = 8192;
        size_t rb = 0;
        auto h_w = make_quant_mat(8, n_out, K, rng, rb);
        auto h_x = make_randn((size_t) rows * K, rng, 0.4f);
        std::vector<int32_t> h_b = {0, rows};
        uint8_t* d_w = d_up(h_w);
        float* d_x = d_up(h_x);
        int32_t* d_b = d_up(h_b);
        const size_t xq_bytes = (size_t) rows * K + 2u * (size_t) rows * (K / 32) * sizeof(float);
        void* d_xq = d_alloc<uint8_t>(xq_bytes);
        uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
        float* d_y = d_alloc<float>((size_t) rows * n_out);
        float* d_lo = d_alloc<float>((size_t) rows * hc_lr);
        uint16_t* d_lo16 = d_alloc<uint16_t>((size_t) rows * hc_lr);
        float* d_inj = d_alloc<float>((size_t) rows * hc);
        strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, K, rows, K, d_xq, nullptr);
        hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
        for (int i = 0; i < 3; ++i) {
            if (!hip_i8_k128_grouped(8, d_w, 0, n_out, K, d_xq, rows, d_b, 1, rows, nullptr, d_y, n_out, nullptr))
                fail("bench hc_di hip_i8_k128_grouped returned false");
            q4_gr_split_silu_quant(d_y, d_lo, nullptr, d_inj, hc_lr, hc, rows, nullptr);
            if (!hip_f16_wmma_hc_down_inject(8, d_w, hc_lr, hc, K, d_xf16, d_lo16, d_inj, rows, nullptr))
                fail("bench hip_f16_wmma_hc_down_inject returned false");
        }
        ck(cudaDeviceSynchronize(), "warm hc_di");
        constexpr int iters = 15;
        float ms_i8 = 0, ms_f16 = 0;
        ck(cudaEventRecord(e0), "h0");
        for (int i = 0; i < iters; ++i) {
            if (!hip_i8_k128_grouped(8, d_w, 0, n_out, K, d_xq, rows, d_b, 1, rows, nullptr, d_y, n_out, nullptr))
                fail("bench hc_di hip_i8_k128_grouped returned false");
            q4_gr_split_silu_quant(d_y, d_lo, nullptr, d_inj, hc_lr, hc, rows, nullptr);
        }
        ck(cudaEventRecord(e1), "h1"); ck(cudaEventSynchronize(e1), "hs1");
        ck(cudaEventElapsedTime(&ms_i8, e0, e1), "he1");
        ck(cudaEventRecord(e0), "h2");
        for (int i = 0; i < iters; ++i)
            if (!hip_f16_wmma_hc_down_inject(8, d_w, hc_lr, hc, K, d_xf16, d_lo16, d_inj, rows, nullptr))
                fail("bench hip_f16_wmma_hc_down_inject returned false");
        ck(cudaEventRecord(e1), "h3"); ck(cudaEventSynchronize(e1), "hs3");
        ck(cudaEventElapsedTime(&ms_f16, e0, e1), "he2");
        std::printf("BENCH HC Down+Inject [2048x260x8192]: i8_k128+silu=%.3f ms vs fused_f16=%.3f ms -> %.2fx\n",
                    ms_i8 / iters, ms_f16 / iters, ms_i8 / ms_f16);
        (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_b); (void) cudaFree(d_xq);
        (void) cudaFree(d_xf16); (void) cudaFree(d_y); (void) cudaFree(d_lo);
        (void) cudaFree(d_lo16); (void) cudaFree(d_inj);
    }

    // GR Up+Gate+Mean [2048 x 8192 x 256]
    {
        constexpr int rows = 2048, n_embd = 2048, hc = 4, K = 256;
        size_t rb = 0;
        auto h_w = make_quant_mat(8, hc * n_embd, K, rng, rb);
        auto h_lo = make_randn((size_t) rows * K, rng, 0.4f);
        auto h_xn = make_randn((size_t) rows * hc * n_embd, rng, 0.4f);
        uint8_t* d_w = d_up(h_w);
        float* d_lo = d_up(h_lo);
        float* d_xn = d_up(h_xn);
        void* d_xq = d_alloc<uint8_t>((size_t) rows * K + 2u * (size_t) rows * (K / 32) * sizeof(float));
        uint16_t* d_lo16 = d_alloc<uint16_t>((size_t) rows * K);
        float* d_out = d_alloc<float>((size_t) rows * n_embd);
        uint16_t* d_out16 = d_alloc<uint16_t>((size_t) rows * n_embd);
        strata::kernels::gemm_iq_i8_quantize(d_lo, nullptr, K, rows, K, d_xq, nullptr);
        hip_f32_to_f16_rows(d_lo, d_lo16, rows, K, K, nullptr);
        for (int i = 0; i < 3; ++i) {
            if (!hip_gr_up_gate_mean_k128(8, d_w, n_embd, hc, K, d_xq, d_xn, d_out, rows, nullptr))
                fail("bench hip_gr_up_gate_mean_k128 returned false");
            if (!hip_f16_wmma_gr_up_gate_mean(8, d_w, n_embd, hc, K, d_lo16, d_xn, false, d_out, d_out16, rows, nullptr))
                fail("bench hip_f16_wmma_gr_up_gate_mean returned false");
        }
        ck(cudaDeviceSynchronize(), "warm gr");
        constexpr int iters = 15;
        ck(cudaEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i)
            if (!hip_gr_up_gate_mean_k128(8, d_w, n_embd, hc, K, d_xq, d_xn, d_out, rows, nullptr))
                fail("bench hip_gr_up_gate_mean_k128 returned false");
        ck(cudaEventRecord(e1), "r1");
        ck(cudaEventSynchronize(e1), "s1");
        float ms_i8 = 0.0f; ck(cudaEventElapsedTime(&ms_i8, e0, e1), "el");
        ck(cudaEventRecord(e0), "r2");
        for (int i = 0; i < iters; ++i)
            if (!hip_f16_wmma_gr_up_gate_mean(8, d_w, n_embd, hc, K, d_lo16, d_xn, false, d_out, d_out16, rows, nullptr))
                fail("bench hip_f16_wmma_gr_up_gate_mean returned false");
        ck(cudaEventRecord(e1), "r3");
        ck(cudaEventSynchronize(e1), "s3");
        float ms_f16 = 0.0f; ck(cudaEventElapsedTime(&ms_f16, e0, e1), "el2");
        std::printf("BENCH GR Up+Gate+Mean [2048x8192x256]: i8_k128=%.3f ms vs f16_wmma=%.3f ms -> %.2fx\n",
                    ms_i8 / iters, ms_f16 / iters, ms_i8 / ms_f16);
        (void) cudaFree(d_w); (void) cudaFree(d_lo); (void) cudaFree(d_xn);
        (void) cudaFree(d_xq); (void) cudaFree(d_lo16); (void) cudaFree(d_out); (void) cudaFree(d_out16);
    }

    // Routed MoE Q4_K(gu) + Q5_K(down), 2048 tokens x 8 used across 256 experts (~64 rows/expert)
    {
        constexpr int n_tok = 2048, n_exp = 256, n_used = 8, n_embd = 2048, n_ff = 512;
        const size_t gu_bytes = (size_t) n_ff * (size_t) (n_embd / 256) * 144u;
        const size_t d_bytes = (size_t) n_embd * (size_t) (n_ff / 256) * 176u;
        const size_t slot_stride = ((2u * gu_bytes + d_bytes) + 255u) & ~size_t(255);
        std::vector<uint8_t> h_slots((size_t) n_exp * slot_stride, 0);
        std::vector<int64_t> h_at(n_exp);
        for (int e = 0; e < n_exp; ++e) h_at[e] = (int64_t) e * (int64_t) slot_stride;
        auto h_x = make_randn((size_t) n_tok * n_embd, rng, 0.3f);
        std::vector<float> h_wt((size_t) n_tok * n_used, 0.125f);
        std::vector<std::vector<std::pair<int32_t, int32_t>>> bkt(n_exp);
        for (int t = 0; t < n_tok; ++t)
            for (int k = 0; k < n_used; ++k) bkt[(t * n_used + k) % n_exp].push_back({t, t * n_used + k});
        std::vector<int32_t> h_bounds(n_exp + 1, 0), h_rin, h_rout;
        std::vector<uint32_t> h_tiles;
        int max_r = 0;
        for (int e = 0; e < n_exp; ++e) {
            int cnt = (int) bkt[e].size(); max_r = std::max(max_r, cnt);
            for (auto [ri, ro] : bkt[e]) { h_rin.push_back(ri); h_rout.push_back(ro); }
            h_bounds[e + 1] = (int32_t) h_rin.size();
            for (int tb = 0; tb * 128 < cnt; ++tb) h_tiles.push_back((uint32_t) e | ((uint32_t) tb << 16));
        }
        const int rc = (int) h_rin.size();
        uint8_t* d_slots = d_up(h_slots);
        int64_t* d_at = d_up(h_at);
        float* d_x = d_up(h_x);
        float* d_wt = d_up(h_wt);
        int32_t* d_bounds = d_up(h_bounds);
        int32_t* d_rin = d_up(h_rin);
        int32_t* d_rout = d_up(h_rout);
        uint32_t* d_tiles = d_up(h_tiles);
        void* d_xq = d_alloc<uint8_t>((size_t) n_tok * n_embd + 2u * (size_t) n_tok * (n_embd / 32) * sizeof(float));
        void* d_hq = d_alloc<uint8_t>((size_t) rc * n_ff + 2u * (size_t) rc * (n_ff / 32) * sizeof(float));
        float* d_gu = d_alloc<float>((size_t) rc * 2u * n_ff);
        float* d_dx = d_alloc<float>((size_t) rc * n_embd);
        float* d_out = d_alloc<float>((size_t) n_tok * n_embd);
        uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) n_tok * n_embd);
        uint16_t* d_hf16 = d_alloc<uint16_t>((size_t) rc * n_ff);
        uint16_t* d_dxf16 = d_alloc<uint16_t>((size_t) rc * n_embd);
        auto run_i8 = [&]() {
            strata::kernels::gemm_iq_i8_quantize(d_x, nullptr, n_embd, n_tok, n_embd, d_xq, nullptr);
            if (!hip_i8_k128_grouped(12, d_slots, 0, 2 * n_ff, n_embd, d_xq, n_tok, d_bounds, n_exp, max_r,
                                     nullptr, d_gu, 2 * n_ff, nullptr, d_rin, d_at))
                fail("bench moe hip_i8_k128_grouped(gu) returned false");
            swiglu_clamp_i8_rows(d_gu, d_hq, n_ff, rc, 1e30f, nullptr);
            if (!hip_i8_k128_grouped(13, d_slots + 2 * gu_bytes, 0, n_embd, n_ff, d_hq, rc, d_bounds, n_exp, max_r,
                                     d_rout, d_dx, n_embd, nullptr, nullptr, d_at))
                fail("bench moe hip_i8_k128_grouped(down) returned false");
            moe_sum(d_dx, d_wt, d_out, n_embd, n_used, n_tok, nullptr);
        };
        auto run_f16 = [&]() {
            hip_f32_to_f16_rows(d_x, d_xf16, n_tok, n_embd, n_embd, nullptr);
            if (!hip_f16_wmma_moe_pair(12, d_slots, d_at, gu_bytes, n_ff, n_embd, d_xf16,
                                       d_tiles, (int) h_tiles.size(), d_bounds, d_rin, d_hf16, 0.0f, nullptr))
                fail("bench hip_f16_wmma_moe_pair returned false");
            if (!hip_f16_wmma_moe_down(13, d_slots, d_at, 2 * gu_bytes, n_embd, n_ff, d_hf16,
                                       d_tiles, (int) h_tiles.size(), d_bounds, d_rout, d_dxf16, true, nullptr))
                fail("bench hip_f16_wmma_moe_down returned false");
            hip_moe_sum_f16(d_dxf16, d_wt, d_out, n_embd, n_used, n_tok, nullptr);
        };
        for (int i = 0; i < 2; ++i) { run_i8(); run_f16(); }
        ck(cudaDeviceSynchronize(), "warm moe");
        constexpr int iters = 10;
        ck(cudaEventRecord(e0), "m0");
        for (int i = 0; i < iters; ++i) run_i8();
        ck(cudaEventRecord(e1), "m1");
        ck(cudaEventSynchronize(e1), "ms1");
        float ms_i8 = 0.0f; ck(cudaEventElapsedTime(&ms_i8, e0, e1), "mel");
        ck(cudaEventRecord(e0), "m2");
        for (int i = 0; i < iters; ++i) run_f16();
        ck(cudaEventRecord(e1), "m3");
        ck(cudaEventSynchronize(e1), "ms3");
        float ms_f16 = 0.0f; ck(cudaEventElapsedTime(&ms_f16, e0, e1), "mel2");
        std::printf("BENCH Routed MoE Q4K+Q5K [2048x8, 256 exp]: i8_k128=%.3f ms vs f16_wmma=%.3f ms -> %.2fx\n",
                    ms_i8 / iters, ms_f16 / iters, ms_i8 / ms_f16);
        (void) cudaFree(d_slots); (void) cudaFree(d_at); (void) cudaFree(d_x); (void) cudaFree(d_wt);
        (void) cudaFree(d_bounds); (void) cudaFree(d_rin); (void) cudaFree(d_rout); (void) cudaFree(d_tiles);
        (void) cudaFree(d_xq); (void) cudaFree(d_hq); (void) cudaFree(d_gu); (void) cudaFree(d_dx);
        (void) cudaFree(d_out); (void) cudaFree(d_xf16); (void) cudaFree(d_hf16); (void) cudaFree(d_dxf16);
    }

    (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
}

void test_qsa_attend_packed(bool is_q8, bool fuse_gate, int rows, int pos0, int top_blocks, int blk = 32,
                            float q_scale = 0.4f) {
    std::mt19937 rng(2100 + (is_q8 ? 31 : 7) + (fuse_gate ? 13 : 0) + rows + pos0 + blk * 3);
    constexpr int dim = 256, G = 8, n_kv = 2, n_head = n_kv * G;
    const int kv_rows = pos0 + rows;
    const int sel_cap = (top_blocks + 1) * blk;
    const float scale = 1.0f / std::sqrt((float) dim);

    auto h_q = make_randn((size_t) rows * n_head * dim, rng, q_scale);
    auto h_qg = make_randn((size_t) rows * n_head * (2 * dim), rng, 0.7f);
    auto h_k = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);
    auto h_v = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);

    // Build realistic sorted 32-token blocks + causal tail (matching q4_qsa_topk_coal_kernel).
    std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
    std::vector<int32_t> h_cnt(rows, 0);
    for (int r = 0; r < rows; ++r) {
        const int p = pos0 + r;
        const int n_tok = p + 1;
        const int nv = n_tok / blk;
        const int tail = n_tok - nv * blk;
        int32_t* dst = h_ids.data() + (size_t) r * sel_cap;
        if (nv <= top_blocks) {
            h_cnt[r] = n_tok;
            for (int j = 0; j < n_tok; ++j) dst[j] = j;
        } else {
            // Mix shared blocks + per-query differing blocks to stress 4-way union masking.
            std::vector<int> blks;
            blks.reserve(nv);
            for (int b = 0; b < nv; ++b) blks.push_back(b);
            std::vector<int> chosen;
            chosen.reserve(top_blocks);
            for (int b = 0; b < nv; ++b) {
                const uint32_t h = (uint32_t) (b * 2654435761u ^ ((r >> 2) * 17u) ^ ((b & 7) == (r & 3) ? 0x5555u : 0u));
                if ((int) chosen.size() < top_blocks && ((int) (h % (uint32_t) nv) < top_blocks || nv - b <= top_blocks - (int) chosen.size()))
                    chosen.push_back(b);
            }
            int w = 0;
            for (int b : chosen)
                for (int c = 0; c < blk; ++c) dst[w++] = b * blk + c;
            for (int c = 0; c < tail; ++c) dst[w++] = nv * blk + c;
            h_cnt[r] = w;
        }
    }

    float* d_q = d_up(h_q);
    float* d_qg = d_up(h_qg);
    int32_t* d_ids = d_up(h_ids);
    int32_t* d_cnt = d_up(h_cnt);
    float* d_ref = d_alloc<float>((size_t) rows * n_head * dim);
    float* d_got = d_alloc<float>((size_t) rows * n_head * dim);

    uint16_t *d_kf16 = nullptr, *d_vf16 = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    Kvq8 kq8{}, vq8{};
    if (!is_q8) {
        std::vector<uint16_t> hk(h_k.size()), hv(h_v.size());
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __half_as_ushort(__float2half(h_k[i]));
            hv[i] = __half_as_ushort(__float2half(h_v[i]));
        }
        d_kf16 = d_up(hk); d_vf16 = d_up(hv);
    } else {
        const int kv_stride = n_kv * dim;
        d_kc = d_alloc<int8_t>((size_t) kv_rows * kv_stride);
        d_vc = d_alloc<int8_t>((size_t) kv_rows * kv_stride);
        d_ks = d_alloc<uint16_t>((size_t) kv_rows * (kv_stride >> 5));
        d_vs = d_alloc<uint16_t>((size_t) kv_rows * (kv_stride >> 5));
        float* d_kf = d_up(h_k); float* d_vf = d_up(h_v);
        store_q8(d_kf, d_kc, d_ks, kv_stride, 0, kv_rows, nullptr);
        store_q8(d_vf, d_vc, d_vs, kv_stride, 0, kv_rows, nullptr);
        ck(cudaDeviceSynchronize(), "q8 kv");
        (void) cudaFree(d_kf); (void) cudaFree(d_vf);
        kq8 = Kvq8{d_kc, d_ks, 0}; vq8 = Kvq8{d_vc, d_vs, 0};
    }

    q4_qsa_hip_wmma_override(0);
    q4_qsa_attend(d_q, d_kf16, d_vf16, kq8, vq8, d_ids, sel_cap, d_cnt, d_ref, nullptr, 0,
                  dim, n_head, n_kv, rows, scale, 0, nullptr);
    if (fuse_gate) mul_sigmoid(d_ref, d_qg + dim, dim, rows * n_head, 2 * dim, false, nullptr);

    q4_qsa_hip_wmma_override(1);
    if (!q4_qsa_attend_packed_hip(d_q, d_kf16, d_vf16, kq8, vq8, d_ids, sel_cap, d_cnt, d_got,
                                  dim, n_head, n_kv, rows, scale, blk, fuse_gate ? d_qg : nullptr, nullptr))
        fail("q4_qsa_attend_packed_hip returned false");
    ck(cudaDeviceSynchronize(), "sync qsa packed");

    const Stats st = cmp(d_dn(d_got, (size_t) rows * n_head * dim), d_dn(d_ref, (size_t) rows * n_head * dim));
    if (st.nans != 0 || st.l2_rel > 2e-3) fail("qsa_packed_hip tolerance exceeded");
    std::printf("PASS qsa_packed_hip %s blk=%d gate=%d rows=%d pos0=%d topb=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                is_q8 ? "Q8_0" : "FP16", blk, (int) fuse_gate, rows, pos0, top_blocks, st.max_abs, st.l2_rel, st.nans);

    (void) cudaFree(d_q); (void) cudaFree(d_qg); (void) cudaFree(d_ids); (void) cudaFree(d_cnt);
    (void) cudaFree(d_ref); (void) cudaFree(d_got);
    if (d_kf16) (void) cudaFree(d_kf16); if (d_vf16) (void) cudaFree(d_vf16);
    if (d_kc) (void) cudaFree(d_kc); if (d_vc) (void) cudaFree(d_vc);
    if (d_ks) (void) cudaFree(d_ks); if (d_vs) (void) cudaFree(d_vs);
}

void test_dense_attend_hip(bool is_q8, bool fuse_gate, int pos0, int rows) {
    std::mt19937 rng(2300 + (is_q8 ? 41 : 11) + (fuse_gate ? 17 : 0) + rows + pos0);
    constexpr int dim = 256, G = 8, n_kv = 2, n_head = n_kv * G;
    const int kv_rows = pos0 + rows;
    const float scale = 1.0f / std::sqrt((float) dim);

    auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.4f);
    auto h_qg = make_randn((size_t) rows * n_head * (2 * dim), rng, 0.7f);
    auto h_k = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);
    auto h_v = make_randn((size_t) kv_rows * n_kv * dim, rng, 0.4f);

    // Reference via exact stock q4_qsa_attend with full causal sel_ids.
    std::vector<int32_t> h_ids((size_t) rows * kv_rows, 0);
    std::vector<int32_t> h_cnt(rows, 0);
    for (int r = 0; r < rows; ++r) {
        const int cnt = pos0 + r + 1;
        h_cnt[r] = cnt;
        for (int c = 0; c < cnt; ++c) h_ids[(size_t) r * kv_rows + c] = c;
    }

    float* d_q = d_up(h_q);
    float* d_qg = d_up(h_qg);
    int32_t* d_ids = d_up(h_ids);
    int32_t* d_cnt = d_up(h_cnt);
    float* d_ref = d_alloc<float>((size_t) rows * n_head * dim);
    float* d_got = d_alloc<float>((size_t) rows * n_head * dim);

    uint16_t *d_kf16 = nullptr, *d_vf16 = nullptr;
    int8_t *d_kc = nullptr, *d_vc = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    Kvq8 kq8{}, vq8{};
    if (!is_q8) {
        std::vector<uint16_t> hk(h_k.size()), hv(h_v.size());
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __half_as_ushort(__float2half(h_k[i]));
            hv[i] = __half_as_ushort(__float2half(h_v[i]));
        }
        d_kf16 = d_up(hk); d_vf16 = d_up(hv);
    } else {
        const int kv_stride = n_kv * dim;
        d_kc = d_alloc<int8_t>((size_t) kv_rows * kv_stride);
        d_vc = d_alloc<int8_t>((size_t) kv_rows * kv_stride);
        d_ks = d_alloc<uint16_t>((size_t) kv_rows * (kv_stride >> 5));
        d_vs = d_alloc<uint16_t>((size_t) kv_rows * (kv_stride >> 5));
        float* d_kf = d_up(h_k); float* d_vf = d_up(h_v);
        store_q8(d_kf, d_kc, d_ks, kv_stride, 0, kv_rows, nullptr);
        store_q8(d_vf, d_vc, d_vs, kv_stride, 0, kv_rows, nullptr);
        ck(cudaDeviceSynchronize(), "q8 kv dense");
        (void) cudaFree(d_kf); (void) cudaFree(d_vf);
        kq8 = Kvq8{d_kc, d_ks, 0}; vq8 = Kvq8{d_vc, d_vs, 0};
    }

    q4_qsa_hip_wmma_override(0);
    q4_qsa_attend(d_q, d_kf16, d_vf16, kq8, vq8, d_ids, kv_rows, d_cnt, d_ref, nullptr, 0,
                  dim, n_head, n_kv, rows, scale, 0, nullptr);
    if (fuse_gate) mul_sigmoid(d_ref, d_qg + dim, dim, rows * n_head, 2 * dim, false, nullptr);

    q4_qsa_hip_wmma_override(1);
    if (!q4_dense_attend_hip(d_q, d_kf16, d_vf16, kq8, vq8, pos0, rows, d_got,
                             dim, n_head, n_kv, scale, fuse_gate ? d_qg : nullptr, nullptr))
        fail("q4_dense_attend_hip returned false");
    ck(cudaDeviceSynchronize(), "sync dense hip");

    const Stats st = cmp(d_dn(d_got, (size_t) rows * n_head * dim), d_dn(d_ref, (size_t) rows * n_head * dim));
    if (st.nans != 0 || st.l2_rel > 2e-3) fail("dense_attend_hip tolerance exceeded");
    std::printf("PASS dense_attend_hip %s gate=%d pos0=%d rows=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                is_q8 ? "Q8_0" : "FP16", (int) fuse_gate, pos0, rows, st.max_abs, st.l2_rel, st.nans);

    (void) cudaFree(d_q); (void) cudaFree(d_qg); (void) cudaFree(d_ids); (void) cudaFree(d_cnt);
    (void) cudaFree(d_ref); (void) cudaFree(d_got);
    if (d_kf16) (void) cudaFree(d_kf16); if (d_vf16) (void) cudaFree(d_vf16);
    if (d_kc) (void) cudaFree(d_kc); if (d_vc) (void) cudaFree(d_vc);
    if (d_ks) (void) cudaFree(d_ks); if (d_vs) (void) cudaFree(d_vs);
}

void bench_qsa_packed() {
    std::mt19937 rng(2500);
    constexpr int dim = 256, G = 8, n_kv = 2, n_head = n_kv * G, blk = 32;
    constexpr int rows = 2048, pos0 = 4096, kv_rows = pos0 + rows, top_blocks = 64;
    constexpr int sel_cap = (top_blocks + 1) * blk;
    const float scale = 1.0f / std::sqrt((float) dim);

    auto h_q = make_randn((size_t) rows * n_head * dim, rng, 0.4f);
    auto h_qg = make_randn((size_t) rows * n_head * (2 * dim), rng, 0.7f);
    std::vector<uint16_t> hk((size_t) kv_rows * n_kv * dim), hv((size_t) kv_rows * n_kv * dim);
    for (size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __half_as_ushort(__float2half(0.2f * ((float) ((int) (rng() & 255) - 128) / 128.0f)));
        hv[i] = __half_as_ushort(__float2half(0.2f * ((float) ((int) (rng() & 255) - 128) / 128.0f)));
    }
    // Realistic ~90% adjacent query overlap across 4-query packs (60 shared + 4 varied blocks).
    std::vector<int32_t> h_ids((size_t) rows * sel_cap, 0);
    std::vector<int32_t> h_cnt(rows, 0);
    for (int r = 0; r < rows; ++r) {
        const int p = pos0 + r;
        const int nv = (p + 1) / blk;
        const int tail = (p + 1) - nv * blk;
        int32_t* dst = h_ids.data() + (size_t) r * sel_cap;
        int w = 0;
        const int base_b = (r >> 2) % 32;
        for (int i = 0; i < 60; ++i) {
            const int b = base_b + i;
            for (int c = 0; c < blk; ++c) dst[w++] = b * blk + c;
        }
        for (int i = 0; i < 4; ++i) {
            const int b = base_b + 60 + (r & 3) * 2 + i;
            for (int c = 0; c < blk; ++c) dst[w++] = b * blk + c;
        }
        for (int c = 0; c < tail; ++c) dst[w++] = nv * blk + c;
        h_cnt[r] = w;
    }

    float* d_q = d_up(h_q); float* d_qg = d_up(h_qg);
    uint16_t* d_k = d_up(hk); uint16_t* d_v = d_up(hv);
    int32_t* d_ids = d_up(h_ids); int32_t* d_cnt = d_up(h_cnt);
    float* d_out = d_alloc<float>((size_t) rows * n_head * dim);

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    q4_qsa_hip_wmma_override(1);
    auto run_old = [&]() {
        if (!q4_qsa_attend_hip(d_q, d_k, d_v, Kvq8{}, Kvq8{}, d_ids, sel_cap, d_cnt, d_out,
                               dim, n_head, n_kv, rows, scale, 0, nullptr))
            fail("bench q4_qsa_attend_hip returned false");
        mul_sigmoid(d_out, d_qg + dim, dim, rows * n_head, 2 * dim, false, nullptr);
    };
    auto run_new = [&]() {
        if (!q4_qsa_attend_packed_hip(d_q, d_k, d_v, Kvq8{}, Kvq8{}, d_ids, sel_cap, d_cnt, d_out,
                                      dim, n_head, n_kv, rows, scale, blk, d_qg, nullptr))
            fail("bench q4_qsa_attend_packed_hip returned false");
    };
    auto run_dense = [&]() {
        if (!q4_dense_attend_hip(d_q, d_k, d_v, Kvq8{}, Kvq8{}, 0, rows, d_out,
                                 dim, n_head, n_kv, scale, d_qg, nullptr))
            fail("bench q4_dense_attend_hip returned false");
    };
    for (int i = 0; i < 2; ++i) { run_old(); run_new(); run_dense(); }
    ck(cudaDeviceSynchronize(), "warm qsa");
    constexpr int iters = 10;
    float ms_old = 0, ms_new = 0, ms_dense = 0;
    ck(cudaEventRecord(e0), "q0");
    for (int i = 0; i < iters; ++i) run_old();
    ck(cudaEventRecord(e1), "q1"); ck(cudaEventSynchronize(e1), "qs1");
    ck(cudaEventElapsedTime(&ms_old, e0, e1), "qe1");

    ck(cudaEventRecord(e0), "q2");
    for (int i = 0; i < iters; ++i) run_new();
    ck(cudaEventRecord(e1), "q3"); ck(cudaEventSynchronize(e1), "qs3");
    ck(cudaEventElapsedTime(&ms_new, e0, e1), "qe2");

    ck(cudaEventRecord(e0), "q4");
    for (int i = 0; i < iters; ++i) run_dense();
    ck(cudaEventRecord(e1), "q5"); ck(cudaEventSynchronize(e1), "qs5");
    ck(cudaEventElapsedTime(&ms_dense, e0, e1), "qe3");

    std::printf("BENCH QSA FP16 [2048q x 2048k]: old_g8+gate=%.3f ms vs packed4_fused=%.3f ms -> %.2fx\n",
                ms_old / iters, ms_new / iters, ms_old / ms_new);
    std::printf("BENCH Dense Causal FP16 [2048q x 2048k]: packed4_fused=%.3f ms\n", ms_dense / iters);

    (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
    (void) cudaFree(d_q); (void) cudaFree(d_qg); (void) cudaFree(d_k); (void) cudaFree(d_v);
    (void) cudaFree(d_ids); (void) cudaFree(d_cnt); (void) cudaFree(d_out);
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    if (!q4_qsa_hip_wmma_enabled() || !q4_gdn_prompt_enabled()) {
        std::printf("SKIP: device does not support gfx11/gfx12 WMMA\n");
        return 77;
    }

    test_qsa_score(4, 37, 256, 32, 0);
    test_qsa_score(4, 512, 512, 32, 4096);
    test_qsa_score(8, 64, 300, 32, 1024);

    test_qsa_attend(false, 48, 2, 1024, 512, 0);
    test_qsa_attend(true, 48, 2, 1024, 512, 0);
    test_qsa_attend(false, 32, 2, 512, 256, 512);
    test_qsa_attend(true, 32, 2, 512, 256, 512);
    // M6 regression: tiny non-zero query (0 < qm < 2^-114) must not overflow ldexpf -> 0 * Inf = NaN
    test_qsa_attend(false, 20, 2, 128, 64, 0, 1e-36f);

    test_gdn_prompt(32, 64, true, true);
    test_gdn_prompt(32, 257, true, true);
    test_gdn_prompt(32, 128, false, false);
    test_gdn_prompt(48, 80, true, true);

    for (int ty : {8, 11, 12, 13, 14}) {
        test_i8_k128(ty, 192, 512, 3, 12, false, false, false);    // NJ=1
        test_i8_k128(ty, 211, 512, 4, 29, true, false, false);     // NJ=2, unaligned n_out + ids
        test_i8_k128(ty, 256, 1024, 3, 55, true, true, false);     // NJ=4, ids + from
        test_i8_k128(ty, 320, 2048, 4, 193, true, true, true);     // NJ=8, ids + from + at
        test_gr_up_gate_mean(ty, 2048, 137);
    }
    test_i8_k128(8, 128, 704, 2, 140, false, false, false);        // Q8_0 non-128 K tail
    test_gr_norm_i8m(false, 93);
    test_gr_norm_i8m(true, 137);

    // Phase-2 F16 WMMA prefill kernels (gfx11-only: skip cleanly on gfx12 / RDNA4)
    if (hip_f16_wmma_enabled()) {
        test_f16_wmma_dense(512, 2048, 137, 0);
        test_f16_wmma_dense(2048, 4096, 265, 13);
        test_f16_wmma_dense(6144, 2048, 300, 0);
        // Non-divisible n_out / rows / K tails, including small-batch rows < 96 (<128x64> tile)
        test_f16_wmma_dense(131, 192, 37, 0);
        test_f16_wmma_dense(523, 2048, 113, 5);
        test_f16_wmma_dense(1037, 2048, 137, 0);
        // Non-multiple-of-4 n_embd tail coverage for hip_moe_sum_f16
        {
            std::mt19937 rng(1477);
            constexpr int n_embd = 259, n_used = 8, n_tok = 19;
            auto h_dx_f = make_randn((size_t) n_tok * n_used * n_embd, rng, 0.4f);
            std::vector<uint16_t> h_dx16(h_dx_f.size());
            for (size_t i = 0; i < h_dx_f.size(); ++i) h_dx16[i] = __half_as_ushort(__float2half(h_dx_f[i]));
            auto h_wt = make_randn((size_t) n_tok * n_used, rng, 0.3f);
            auto h_base = make_randn((size_t) n_tok * n_embd, rng, 0.3f);
            std::vector<float> h_ref = h_base;
            for (int t = 0; t < n_tok; ++t) {
                for (int c = 0; c < n_embd; ++c) {
                    float acc = h_ref[(size_t) t * n_embd + c];
                    for (int k = 0; k < n_used; ++k) {
                        const float dx = __half2float(__ushort_as_half(
                            h_dx16[((size_t) t * n_used + k) * n_embd + c]));
                        acc += h_wt[(size_t) t * n_used + k] * dx;
                    }
                    h_ref[(size_t) t * n_embd + c] = acc;
                }
            }
            uint16_t* d_dx16 = d_up(h_dx16);
            float* d_wt = d_up(h_wt);
            float* d_out = d_up(h_base);
            hip_moe_sum_f16(d_dx16, d_wt, d_out, n_embd, n_used, n_tok, nullptr);
            ck(cudaDeviceSynchronize(), "sync moe_sum_f16 tail");
            const Stats st = cmp(d_dn(d_out, h_ref.size()), h_ref);
            if (st.nans != 0 || st.max_abs > 1e-5f || st.l2_rel > 1e-6)
                fail("hip_moe_sum_f16 non-divisible tail mismatch");
            std::printf("PASS hip_moe_sum_f16 tail n_embd=%d used=%d tok=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                        n_embd, n_used, n_tok, st.max_abs, st.l2_rel, st.nans);
            (void) cudaFree(d_dx16); (void) cudaFree(d_wt); (void) cudaFree(d_out);
        }
        // Test fused HC Down+Inject (260 x 8192) across small (<128) and 2D-blocked (>=128, tail) sizes
        for (int rows : {31, 257, 2047}) {
            std::mt19937 rng(1488 + rows);
            constexpr int hc_lr = 256, hc = 4, n_out = 260, K = 8192;
            size_t rb = 0;
            auto h_w = make_quant_mat(8, n_out, K, rng, rb);
            auto h_wf = dequant_mat_f32(8, h_w, n_out, K, rb);
            auto h_x = make_randn((size_t) rows * K, rng, 0.35f);
            uint8_t* d_w = d_up(h_w);
            float* d_wf = d_up(h_wf);
            float* d_x = d_up(h_x);
            uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
            hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
            float* d_raw = d_alloc<float>((size_t) rows * n_out);
            float* d_lo_ref = d_alloc<float>((size_t) rows * hc_lr);
            float* d_inj_ref = d_alloc<float>((size_t) rows * hc);
            uint16_t* d_lo_got = d_alloc<uint16_t>((size_t) rows * hc_lr);
            float* d_inj_got = d_alloc<float>((size_t) rows * hc);
            gemv_f32(d_wf, d_x, d_raw, K, n_out, n_out, rows, nullptr);
            q4_gr_split_silu_quant(d_raw, d_lo_ref, nullptr, d_inj_ref, hc_lr, hc, rows, nullptr);
            hip_f16_wmma_override(1);
            if (!hip_f16_wmma_hc_down_inject(8, d_w, hc_lr, hc, K, d_xf16, d_lo_got, d_inj_got, rows, nullptr))
                fail("hip_f16_wmma_hc_down_inject returned false");
            ck(cudaDeviceSynchronize(), "sync hc_di");
            auto h_lo16 = d_dn(d_lo_got, (size_t) rows * hc_lr);
            std::vector<float> h_lof(h_lo16.size());
            for (size_t i = 0; i < h_lo16.size(); ++i) h_lof[i] = __half2float(__ushort_as_half(h_lo16[i]));
            const Stats slo = cmp(h_lof, d_dn(d_lo_ref, (size_t) rows * hc_lr));
            const Stats sinj = cmp(d_dn(d_inj_got, (size_t) rows * hc), d_dn(d_inj_ref, (size_t) rows * hc));
            if (slo.nans || sinj.nans || slo.l2_rel > 2e-3 || sinj.l2_rel > 2e-3)
                fail("f16_wmma_hc_down_inject tolerance exceeded");
            std::printf("PASS f16_wmma_hc_down_inject [260x8192] rows=%d: lo_l2=%.3e inj_l2=%.3e nans=%d\n",
                        rows, slo.l2_rel, sinj.l2_rel, slo.nans + sinj.nans);
            (void) cudaFree(d_w); (void) cudaFree(d_wf); (void) cudaFree(d_x); (void) cudaFree(d_xf16);
            (void) cudaFree(d_raw); (void) cudaFree(d_lo_ref); (void) cudaFree(d_inj_ref);
            (void) cudaFree(d_lo_got); (void) cudaFree(d_inj_got);
        }
        // Test padded x_stride_h=8224 on hc_down_inject + padded x_stride_h=4128 on wo regw + beta_alpha BN=64
        {
            std::mt19937 rng(1491);
            {
                constexpr int hc_lr = 256, hc = 4, n_out = 260, K = 8192, stride = 8224, rows = 257;
                size_t rb = 0;
                auto h_w = make_quant_mat(8, n_out, K, rng, rb);
                auto h_wf = dequant_mat_f32(8, h_w, n_out, K, rb);
                auto h_x = make_randn((size_t) rows * K, rng, 0.35f);
                uint8_t* d_w = d_up(h_w);
                float* d_wf = d_up(h_wf);
                float* d_x = d_up(h_x);
                uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * stride);
                hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr, nullptr, stride);
                float* d_raw = d_alloc<float>((size_t) rows * n_out);
                float* d_lo_ref = d_alloc<float>((size_t) rows * hc_lr);
                float* d_inj_ref = d_alloc<float>((size_t) rows * hc);
                uint16_t* d_lo_got = d_alloc<uint16_t>((size_t) rows * hc_lr);
                float* d_inj_got = d_alloc<float>((size_t) rows * hc);
                gemv_f32(d_wf, d_x, d_raw, K, n_out, n_out, rows, nullptr);
                q4_gr_split_silu_quant(d_raw, d_lo_ref, nullptr, d_inj_ref, hc_lr, hc, rows, nullptr);
                if (!hip_f16_wmma_hc_down_inject(8, d_w, hc_lr, hc, K, d_xf16, d_lo_got, d_inj_got, rows, nullptr, stride))
                    fail("hip_f16_wmma_hc_down_inject padded returned false");
                ck(cudaDeviceSynchronize(), "sync hc_di pad");
                auto h_lo16 = d_dn(d_lo_got, (size_t) rows * hc_lr);
                std::vector<float> h_lof(h_lo16.size());
                for (size_t i = 0; i < h_lo16.size(); ++i) h_lof[i] = __half2float(__ushort_as_half(h_lo16[i]));
                const Stats slo = cmp(h_lof, d_dn(d_lo_ref, (size_t) rows * hc_lr));
                const Stats sinj = cmp(d_dn(d_inj_got, (size_t) rows * hc), d_dn(d_inj_ref, (size_t) rows * hc));
                if (slo.nans || sinj.nans || slo.l2_rel > 2e-3 || sinj.l2_rel > 2e-3)
                    fail("f16_wmma_hc_down_inject padded tolerance exceeded");
                std::printf("PASS f16_wmma_hc_down_inject padded [260x8192 s=8224] rows=%d: lo_l2=%.3e inj_l2=%.3e\n",
                            rows, slo.l2_rel, sinj.l2_rel);
                (void) cudaFree(d_w); (void) cudaFree(d_wf); (void) cudaFree(d_x); (void) cudaFree(d_xf16);
                (void) cudaFree(d_raw); (void) cudaFree(d_lo_ref); (void) cudaFree(d_inj_ref);
                (void) cudaFree(d_lo_got); (void) cudaFree(d_inj_got);
            }
            {
                constexpr int n_out = 2048, K = 4096, stride = 4128, rows = 257;
                size_t rb = 0;
                auto h_w = make_quant_mat(8, n_out, K, rng, rb);
                auto h_wf = dequant_mat_f32(8, h_w, n_out, K, rb);
                auto h_x = make_randn((size_t) rows * K, rng, 0.35f);
                uint8_t* d_w = d_up(h_w);
                float* d_wf = d_up(h_wf);
                float* d_x = d_up(h_x);
                uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * stride);
                hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr, nullptr, stride);
                float* d_ref = d_alloc<float>((size_t) rows * n_out);
                float* d_got = d_alloc<float>((size_t) rows * n_out);
                gemv_f32(d_wf, d_x, d_ref, K, n_out, n_out, rows, nullptr);
                if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_got, n_out, nullptr, stride))
                    fail("hip_f16_wmma_dense wo padded returned false");
                ck(cudaDeviceSynchronize(), "sync wo pad");
                const Stats s = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
                if (s.nans || s.l2_rel > 2e-3) fail("f16_wmma_dense wo padded tolerance exceeded");
                std::printf("PASS f16_wmma_dense regw padded [2048x4096 s=4128] rows=%d: l2=%.3e nans=%d\n",
                            rows, s.l2_rel, s.nans);
                (void) cudaFree(d_w); (void) cudaFree(d_wf); (void) cudaFree(d_x); (void) cudaFree(d_xf16);
                (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
            {
                constexpr int n_out = 64, K = 2048, rows = 521;
                size_t rb = 0;
                auto h_w = make_quant_mat(8, n_out, K, rng, rb);
                auto h_wf = dequant_mat_f32(8, h_w, n_out, K, rb);
                auto h_x = make_randn((size_t) rows * K, rng, 0.35f);
                uint8_t* d_w = d_up(h_w);
                float* d_wf = d_up(h_wf);
                float* d_x = d_up(h_x);
                uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
                hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
                float* d_ref = d_alloc<float>((size_t) rows * n_out);
                float* d_got = d_alloc<float>((size_t) rows * n_out);
                gemv_f32(d_wf, d_x, d_ref, K, n_out, n_out, rows, nullptr);
                if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_got, n_out, nullptr))
                    fail("hip_f16_wmma_dense beta_alpha returned false");
                ck(cudaDeviceSynchronize(), "sync beta_alpha");
                const Stats s = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
                if (s.nans || s.l2_rel > 2e-3) fail("f16_wmma_dense beta_alpha tolerance exceeded");
                std::printf("PASS f16_wmma_dense beta_alpha [64x2048] rows=%d: l2=%.3e nans=%d\n",
                            rows, s.l2_rel, s.nans);
                (void) cudaFree(d_w); (void) cudaFree(d_wf); (void) cudaFree(d_x); (void) cudaFree(d_xf16);
                (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
            // Test 5A-3: Fused QSA QKV + RMSNorm + Neox RoPE + direct FP16 KV append (padded x_stride_h=2080)
            {
                constexpr int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64, K = 2048, stride = 2080, rows = 257;
                constexpr int64_t pos = 4096;
                const float theta_scale = std::pow(1000000.0f, -2.0f / static_cast<float>(n_rot));
                const float rms_eps = 1e-6f;
                size_t rb = 0;
                auto h_wq = make_quant_mat(8, 2 * n_head * head_dim, K, rng, rb);
                auto h_wk = make_quant_mat(8, n_kv * head_dim, K, rng, rb);
                auto h_wv = make_quant_mat(8, n_kv * head_dim, K, rng, rb);
                auto h_wqf = dequant_mat_f32(8, h_wq, 2 * n_head * head_dim, K, rb);
                auto h_wkf = dequant_mat_f32(8, h_wk, n_kv * head_dim, K, rb);
                auto h_wvf = dequant_mat_f32(8, h_wv, n_kv * head_dim, K, rb);
                auto h_qn = make_randn(head_dim, rng, 0.5f);
                auto h_kn = make_randn(head_dim, rng, 0.5f);
                auto h_x = make_randn((size_t) rows * K, rng, 0.35f);
                uint8_t* d_wq = d_up(h_wq); uint8_t* d_wk = d_up(h_wk); uint8_t* d_wv = d_up(h_wv);
                float* d_wqf = d_up(h_wqf); float* d_wkf = d_up(h_wkf); float* d_wvf = d_up(h_wvf);
                float* d_qn = d_up(h_qn); float* d_kn = d_up(h_kn);
                float* d_x = d_up(h_x);
                uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * stride);
                hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr, nullptr, stride);

                const size_t q_elems = (size_t) rows * n_head * head_dim;
                const size_t qg_elems = (size_t) rows * 2 * n_head * head_dim;
                const size_t kv_elems = (size_t) rows * n_kv * head_dim;
                const size_t kv_tot = (size_t) (pos + rows) * n_kv * head_dim;
                float* d_qg_ref = d_alloc<float>(qg_elems);
                float* d_kr_ref = d_alloc<float>(kv_elems);
                float* d_v_ref  = d_alloc<float>(kv_elems);
                float* d_q_ref  = d_alloc<float>(q_elems);
                float* d_k_ref  = d_alloc<float>(kv_elems);
                gemv_f32(d_wqf, d_x, d_qg_ref, K, 2 * n_head * head_dim, 2 * n_head * head_dim, rows, nullptr);
                gemv_f32(d_wkf, d_x, d_kr_ref, K, n_kv * head_dim, n_kv * head_dim, rows, nullptr);
                gemv_f32(d_wvf, d_x, d_v_ref,  K, n_kv * head_dim, n_kv * head_dim, rows, nullptr);
                head_norm_rope(d_qg_ref, 2 * head_dim, d_qn, d_q_ref, head_dim, n_head, n_rot, theta_scale, pos, rows, rms_eps, nullptr);
                head_norm_rope(d_kr_ref, head_dim, d_kn, d_k_ref, head_dim, n_kv, n_rot, theta_scale, pos, rows, rms_eps, nullptr);

                float* d_q_got  = d_alloc<float>(q_elems);
                float* d_qg_got = d_alloc<float>(qg_elems);
                uint16_t* d_kc  = d_alloc<uint16_t>(kv_tot);
                uint16_t* d_vc  = d_alloc<uint16_t>(kv_tot);
                ck(cudaMemset(d_kc, 0, kv_tot * sizeof(uint16_t)), "memset kc");
                ck(cudaMemset(d_vc, 0, kv_tot * sizeof(uint16_t)), "memset vc");
                if (!hip_f16_wmma_attn_qkv_norm_rope(d_wq, d_wk, d_wv, d_xf16, d_qn, d_kn,
                                                     d_q_got, d_qg_got, d_kc, d_vc,
                                                     n_head, n_kv, K, rows, pos, theta_scale, rms_eps, nullptr, stride))
                    fail("hip_f16_wmma_attn_qkv_norm_rope returned false");
                ck(cudaDeviceSynchronize(), "sync qkv_norm_rope");

                const Stats sq = cmp(d_dn(d_q_got, q_elems), d_dn(d_q_ref, q_elems));
                auto h_qg_ref = d_dn(d_qg_ref, qg_elems);
                auto h_qg_got = d_dn(d_qg_got, qg_elems);
                std::vector<float> h_gate_ref, h_gate_got;
                h_gate_ref.reserve(q_elems); h_gate_got.reserve(q_elems);
                for (int t = 0; t < rows; ++t) {
                    for (int h = 0; h < n_head; ++h) {
                        const size_t off = ((size_t) t * 2 * n_head + 2 * h + 1) * head_dim;
                        for (int d = 0; d < head_dim; ++d) {
                            h_gate_ref.push_back(h_qg_ref[off + d]);
                            h_gate_got.push_back(h_qg_got[off + d]);
                        }
                    }
                }
                const Stats sg = cmp(h_gate_got, h_gate_ref);
                auto h_kc16 = d_dn(d_kc + (size_t) pos * n_kv * head_dim, kv_elems);
                auto h_vc16 = d_dn(d_vc + (size_t) pos * n_kv * head_dim, kv_elems);
                std::vector<float> h_kf(kv_elems), h_vf(kv_elems);
                for (size_t i = 0; i < kv_elems; ++i) {
                    h_kf[i] = __half2float(__ushort_as_half(h_kc16[i]));
                    h_vf[i] = __half2float(__ushort_as_half(h_vc16[i]));
                }
                const Stats sk = cmp(h_kf, d_dn(d_k_ref, kv_elems));
                const Stats sv = cmp(h_vf, d_dn(d_v_ref, kv_elems));
                if (sq.nans || sg.nans || sk.nans || sv.nans ||
                    sq.l2_rel > 2e-3 || sg.l2_rel > 2e-3 || sk.l2_rel > 2e-3 || sv.l2_rel > 2e-3)
                    fail("hip_f16_wmma_attn_qkv_norm_rope tolerance exceeded");
                std::printf("PASS f16_wmma_attn_qkv_norm_rope [16h/2kv K=2048 s=2080] rows=%d: q=%.3e g=%.3e k=%.3e v=%.3e\n",
                            rows, sq.l2_rel, sg.l2_rel, sk.l2_rel, sv.l2_rel);
                (void) cudaFree(d_wq); (void) cudaFree(d_wk); (void) cudaFree(d_wv);
                (void) cudaFree(d_wqf); (void) cudaFree(d_wkf); (void) cudaFree(d_wvf);
                (void) cudaFree(d_qn); (void) cudaFree(d_kn); (void) cudaFree(d_x); (void) cudaFree(d_xf16);
                (void) cudaFree(d_qg_ref); (void) cudaFree(d_kr_ref); (void) cudaFree(d_v_ref);
                (void) cudaFree(d_q_ref); (void) cudaFree(d_k_ref);
                (void) cudaFree(d_q_got); (void) cudaFree(d_qg_got); (void) cudaFree(d_kc); (void) cudaFree(d_vc);
            }
            // Test 5C-2: Native BF16 WMMA across small-M (128), med-M (256), and wide RegW (2048)
            for (const int n_out : {128, 256, 2048}) {
                constexpr int K = 2048, rows = 257;
                const float scale = (n_out == 256) ? 0.5f : 1.0f;
                auto h_wf = make_randn((size_t) n_out * K, rng, 0.35f);
                auto h_xf = make_randn((size_t) rows * K, rng, 0.4f);
                std::vector<uint16_t> h_wb(h_wf.size()), h_xb(h_xf.size());
                std::vector<float> h_wfb(h_wf.size()), h_xfb(h_xf.size());
                auto to_bf = [](float v, uint16_t& b, float& f) {
                    uint32_t u; std::memcpy(&u, &v, 4);
                    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
                    b = static_cast<uint16_t>((u + bias) >> 16);
                    uint32_t u2 = static_cast<uint32_t>(b) << 16;
                    std::memcpy(&f, &u2, 4);
                };
                for (size_t i = 0; i < h_wf.size(); ++i) to_bf(h_wf[i], h_wb[i], h_wfb[i]);
                for (size_t i = 0; i < h_xf.size(); ++i) to_bf(h_xf[i], h_xb[i], h_xfb[i]);
                uint16_t* d_wb = d_up(h_wb); uint16_t* d_xb = d_up(h_xb);
                float* d_wfb = d_up(h_wfb); float* d_xfb = d_up(h_xfb);
                float* d_ref = d_alloc<float>((size_t) rows * n_out);
                float* d_got = d_alloc<float>((size_t) rows * n_out);
                gemv_f32(d_wfb, d_xfb, d_ref, K, n_out, n_out, rows, nullptr);
                if (scale != 1.0f) axpy(d_ref, scale, d_ref, rows * n_out, false, nullptr);
                if (!hip_bf16_wmma_dense(d_wb, d_xb, d_got, n_out, rows, K, n_out, scale, nullptr))
                    fail("hip_bf16_wmma_dense returned false");
                ck(cudaDeviceSynchronize(), "sync bf16_wmma");
                const Stats s = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
                if (s.nans || s.l2_rel > 2e-3) fail("hip_bf16_wmma_dense tolerance exceeded");
                std::printf("PASS hip_bf16_wmma_dense [%dx%d] rows=%d scale=%.1f: max_abs=%.3e l2=%.3e nans=%d\n",
                            n_out, K, rows, scale, s.max_abs, s.l2_rel, s.nans);
                (void) cudaFree(d_wb); (void) cudaFree(d_xb); (void) cudaFree(d_wfb); (void) cudaFree(d_xfb);
                (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
        }
        // Test F32 & BF16 dense (router 2048->256): opt-in via STRATA_POLY_HIP_F16_MASK bit 8 (default mask=7)
        if ((hip_f16_wmma_mask() & 8) != 0) {
            std::mt19937 rng(1499);
            const int n_out = 256, K = 2048, rows = 265;
            auto h_wf = make_randn((size_t) n_out * K, rng, 0.25f);
            std::vector<uint16_t> h_wbf(h_wf.size());
            std::vector<float> h_wf_from_bf(h_wf.size());
            for (size_t i = 0; i < h_wf.size(); ++i) {
                uint32_t u; std::memcpy(&u, &h_wf[i], 4);
                h_wbf[i] = static_cast<uint16_t>(u >> 16);
                uint32_t u2 = static_cast<uint32_t>(h_wbf[i]) << 16;
                std::memcpy(&h_wf_from_bf[i], &u2, 4);
            }
            auto h_x = make_randn((size_t) rows * K, rng, 0.4f);
            float* d_wf = d_up(h_wf);
            uint16_t* d_wbf = d_up(h_wbf);
            float* d_wf_bf = d_up(h_wf_from_bf);
            float* d_x = d_up(h_x);
            uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) rows * K);
            hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, nullptr);
            float* d_ref = d_alloc<float>((size_t) rows * n_out);
            float* d_got = d_alloc<float>((size_t) rows * n_out);
            gemv_f32(d_wf, d_x, d_ref, K, n_out, n_out, rows, nullptr);
            hip_f16_wmma_override(1);
            if (!hip_f16_wmma_dense(0, d_wf, n_out, K, d_xf16, rows, d_got, n_out, nullptr))
                fail("hip_f16_wmma_dense F32 returned false");
            ck(cudaDeviceSynchronize(), "sync f32 router");
            const Stats st0 = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
            if (st0.nans != 0 || st0.l2_rel > 2e-3) fail("f16_wmma_dense F32 tolerance exceeded");
            std::printf("PASS f16_wmma_dense F32 [%dx%d] rows=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                        n_out, K, rows, st0.max_abs, st0.l2_rel, st0.nans);

            gemv_f32(d_wf_bf, d_x, d_ref, K, n_out, n_out, rows, nullptr);
            if (!hip_f16_wmma_dense(30, d_wbf, n_out, K, d_xf16, rows, d_got, n_out, nullptr))
                fail("hip_f16_wmma_dense BF16 returned false");
            ck(cudaDeviceSynchronize(), "sync bf16 router");
            const Stats st1 = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
            if (st1.nans != 0 || st1.l2_rel > 2e-3) fail("f16_wmma_dense BF16 tolerance exceeded");
            std::printf("PASS f16_wmma_dense BF16 [%dx%d] rows=%d: max_abs=%.3e l2_rel=%.3e nans=%d\n",
                        n_out, K, rows, st1.max_abs, st1.l2_rel, st1.nans);

            (void) cudaFree(d_wf); (void) cudaFree(d_wbf); (void) cudaFree(d_wf_bf);
            (void) cudaFree(d_x); (void) cudaFree(d_xf16); (void) cudaFree(d_ref); (void) cudaFree(d_got);
        } else {
            if (hip_f16_wmma_dense_takes(0, 256, 2048) || hip_f16_wmma_dense_takes(30, 256, 2048))
                fail("hip_f16_wmma_dense_takes should reject F32/BF16 when mask bit 8 is clear");
            std::printf("PASS f16_wmma_mask default rejects F32/BF16 downcast (mask=%d)\n", hip_f16_wmma_mask());
        }
        test_f16_wmma_gr_up(2048, 137, false);
        test_f16_wmma_gr_up(2048, 257, true);
        test_f16_wmma_gr_up(2048, 257, true, 8224, 2080);
        test_f16_wmma_moe(12, 13, 2048, 512, 95, 6, 4, 0.0f);
        test_f16_wmma_moe(13, 14, 2048, 512, 145, 5, 8, 7.0f);
        test_f16_wmma_moe(8, 8, 2048, 512, 70, 4, 4, 0.0f);
        test_f16_wmma_moe(12, 12, 2048, 512, 193, 4, 8, 7.0f);
        if (run_bench) bench_f16_vs_i8();

        // Phase-2 Step-3A: 4-query packed QSA (idx_block=4 & 32) + Dense Causal WMMA attention (gfx11-only)
        const char* qsa_packed_env = std::getenv("STRATA_POLY_HIP_QSA_PACKED");
        if (q4_qsa_hip_wmma_enabled() && (!qsa_packed_env || std::strcmp(qsa_packed_env, "0") != 0)) {
            test_qsa_attend_packed(false, false, 67, 2030, 64, 32);
            test_qsa_attend_packed(false, true,  67, 2500, 64, 32);
            test_qsa_attend_packed(true,  false, 67, 2030, 64, 32);
            test_qsa_attend_packed(true,  true,  67, 2500, 64, 32);
            test_qsa_attend_packed(false, true,  67, 2500, 512, 4);
            test_qsa_attend_packed(true,  true,  67, 2500, 512, 4);
            // M6 regression: tiny non-zero query (0 < qm < 2^-114) in packed 4-query WMMA QSA
            test_qsa_attend_packed(false, false, 11, 128, 4, 32, 1e-36f);
            test_dense_attend_hip(false, false, 0, 137);
            test_dense_attend_hip(false, true, 64, 137);
            test_dense_attend_hip(true,  false, 0, 137);
            test_dense_attend_hip(true,  true, 64, 137);
            if (run_bench) bench_qsa_packed();
        } else {
            std::printf("SKIP: packed QSA / dense attend checks (disabled by env)\n");
        }
    } else {
        std::printf("SKIP: gfx11-only F16 WMMA / packed QSA checks (not gfx11)\n");
    }

    // Phase-2 Step-4: Decode GEMV parity (hip_q8_mmvq_ahead/many, gemv_pair BF16/F32, q4_gr_down_q8 8192)
    {
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st), "st");
        std::mt19937 rng(4242);
        auto test_q8_gemv = [&](int K, int n_out1, int n_out2, int rows) {
            size_t rb = 0;
            auto h_w1 = make_quant_mat(8, n_out1, K, rng, rb);
            auto h_w2 = make_quant_mat(8, n_out2, K, rng, rb);
            auto h_x = make_randn((size_t) rows * K, rng, 0.5f);
            uint8_t* d_w1 = d_up(h_w1);
            uint8_t* d_w2 = d_up(h_w2);
            float* d_x = d_up(h_x);
            const size_t xq_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(K);
            void* d_xq = d_alloc<uint8_t>(xq_bytes);
            strata::kernels::native_quantize_q8_1(d_x, d_xq, K, rows, st);
            float* d_r1 = d_alloc<float>((size_t) rows * n_out1);
            float* d_r2 = d_alloc<float>((size_t) rows * n_out2);
            float* d_g1 = d_alloc<float>((size_t) rows * n_out1);
            float* d_g2 = d_alloc<float>((size_t) rows * n_out2);
            strata::kernels::native_mmvq(8, d_w1, d_xq, d_r1, K, n_out1, rows, st);
            strata::kernels::native_mmvq(8, d_w2, d_xq, d_r2, K, n_out2, rows, st);
            HipQ8Many hm{};
            hm.count = 2;
            hm.w[0] = d_w1; hm.y[0] = d_g1; hm.n_out[0] = n_out1;
            hm.w[1] = d_w2; hm.y[1] = d_g2; hm.n_out[1] = n_out2;
            if (!hip_q8_mmvq_many_ahead(hm, d_xq, K, rows, st))
                fail("hip_q8_mmvq_many_ahead returned false");
            ck(cudaStreamSynchronize(st), "q8 gemv");
            const Stats s1 = cmp(d_dn(d_g1, (size_t) rows * n_out1), d_dn(d_r1, (size_t) rows * n_out1));
            const Stats s2 = cmp(d_dn(d_g2, (size_t) rows * n_out2), d_dn(d_r2, (size_t) rows * n_out2));
            if (s1.nans || s2.nans || s1.l2_rel > 1e-5 || s2.l2_rel > 1e-5)
                fail("hip_q8_mmvq_many_ahead mismatch");
            std::printf("PASS hip_q8_mmvq K=%d [%d+%d] rows=%d: max_abs=%.3e/%.3e l2=%.3e/%.3e nans=%d\n",
                        K, n_out1, n_out2, rows, s1.max_abs, s2.max_abs, s1.l2_rel, s2.l2_rel, s1.nans + s2.nans);
            (void) cudaFree(d_w1); (void) cudaFree(d_w2); (void) cudaFree(d_x); (void) cudaFree(d_xq);
            (void) cudaFree(d_r1); (void) cudaFree(d_r2); (void) cudaFree(d_g1); (void) cudaFree(d_g2);
        };
        if (hip_q8_gemv_enabled()) {
            test_q8_gemv(256, 2048, 256, 1);
            test_q8_gemv(256, 257, 19, 2);    // nb8 MAX_T=2 + non-divisible n_out tails
            test_q8_gemv(256, 2048, 256, 4);
            test_q8_gemv(256, 513, 37, 7);    // nb8 MAX_T=8 partial rows + non-divisible n_out
            test_q8_gemv(256, 2048, 256, 13);
            test_q8_gemv(256, 2049, 257, 16); // nb8 MAX_T=16 full + non-divisible n_out
            test_q8_gemv(512, 2048, 256, 1);
            test_q8_gemv(512, 2048, 256, 4);
            test_q8_gemv(512, 515, 73, 12);   // nb16 MAX_T=12 + non-divisible n_out
            test_q8_gemv(512, 259, 65, 16);   // nb16 MAX_T=16 + non-divisible n_out
            test_q8_gemv(1024, 517, 131, 15); // w32 MAX_T=16 partial rows + non-divisible n_out
            test_q8_gemv(2048, 6144, 512, 1);
            test_q8_gemv(2048, 6144, 512, 4);
            test_q8_gemv(4096, 2048, 512, 1);
            test_q8_gemv(4096, 2048, 512, 8);
            test_q8_gemv(4096, 2048, 512, 13);

            // Direct single-matrix hip_q8_mmvq_ahead + 3-matrix non-divisible many_ahead checks
            struct Q8Case { int K, n_out, rows; };
            for (const Q8Case c : {Q8Case{256, 259, 7}, Q8Case{512, 317, 11}, Q8Case{2048, 515, 16}}) {
                const int K = c.K, n_out = c.n_out, rows = c.rows;
                size_t rb = 0;
                uint8_t* d_w = d_up(make_quant_mat(8, n_out, K, rng, rb));
                float* d_x = d_up(make_randn((size_t) rows * K, rng, 0.5f));
                void* d_xq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(K));
                strata::kernels::native_quantize_q8_1(d_x, d_xq, K, rows, st);
                float* d_ref = d_alloc<float>((size_t) rows * n_out);
                float* d_got = d_alloc<float>((size_t) rows * n_out);
                const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
                for (int at = 0; at < rows; at += 8) {
                    const int m = std::min(8, rows - at);
                    strata::kernels::native_mmvq(8, d_w, static_cast<const uint8_t*>(d_xq) + (size_t) at * tok_b,
                                                 d_ref + (size_t) at * n_out, K, n_out, m, st);
                }
                if (!hip_q8_mmvq_ahead(d_w, d_xq, d_got, K, n_out, rows, st))
                    fail("hip_q8_mmvq_ahead returned false");
                ck(cudaStreamSynchronize(st), "q8 ahead");
                const Stats s = cmp(d_dn(d_got, (size_t) rows * n_out), d_dn(d_ref, (size_t) rows * n_out));
                if (s.nans || s.l2_rel > 1e-5) fail("hip_q8_mmvq_ahead mismatch");
                std::printf("PASS hip_q8_mmvq_ahead K=%d n_out=%d rows=%d: max_abs=%.3e l2=%.3e nans=%d\n",
                            K, n_out, rows, s.max_abs, s.l2_rel, s.nans);
                (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_xq);
                (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
            {
                const int K = 256, rows = 9, o0 = 301, o1 = 127, o2 = 17;
                size_t rb = 0;
                uint8_t* d_w0 = d_up(make_quant_mat(8, o0, K, rng, rb));
                uint8_t* d_w1 = d_up(make_quant_mat(8, o1, K, rng, rb));
                uint8_t* d_w2 = d_up(make_quant_mat(8, o2, K, rng, rb));
                float* d_x = d_up(make_randn((size_t) rows * K, rng, 0.5f));
                void* d_xq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(K));
                strata::kernels::native_quantize_q8_1(d_x, d_xq, K, rows, st);
                float *d_r0 = d_alloc<float>((size_t) rows * o0), *d_g0 = d_alloc<float>((size_t) rows * o0);
                float *d_r1 = d_alloc<float>((size_t) rows * o1), *d_g1 = d_alloc<float>((size_t) rows * o1);
                float *d_r2 = d_alloc<float>((size_t) rows * o2), *d_g2 = d_alloc<float>((size_t) rows * o2);
                const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
                for (int at = 0; at < rows; at += 8) {
                    const int m = std::min(8, rows - at);
                    const uint8_t* xp = static_cast<const uint8_t*>(d_xq) + (size_t) at * tok_b;
                    strata::kernels::native_mmvq(8, d_w0, xp, d_r0 + (size_t) at * o0, K, o0, m, st);
                    strata::kernels::native_mmvq(8, d_w1, xp, d_r1 + (size_t) at * o1, K, o1, m, st);
                    strata::kernels::native_mmvq(8, d_w2, xp, d_r2 + (size_t) at * o2, K, o2, m, st);
                }
                HipQ8Many hm{};
                hm.count = 3;
                hm.w[0] = d_w0; hm.y[0] = d_g0; hm.n_out[0] = o0;
                hm.w[1] = d_w1; hm.y[1] = d_g1; hm.n_out[1] = o1;
                hm.w[2] = d_w2; hm.y[2] = d_g2; hm.n_out[2] = o2;
                if (!hip_q8_mmvq_many_ahead(hm, d_xq, K, rows, st))
                    fail("hip_q8_mmvq_many_ahead(3-mat nb8) returned false");
                ck(cudaStreamSynchronize(st), "q8 many3");
                const Stats s0 = cmp(d_dn(d_g0, (size_t) rows * o0), d_dn(d_r0, (size_t) rows * o0));
                const Stats s1 = cmp(d_dn(d_g1, (size_t) rows * o1), d_dn(d_r1, (size_t) rows * o1));
                const Stats s2 = cmp(d_dn(d_g2, (size_t) rows * o2), d_dn(d_r2, (size_t) rows * o2));
                if (s0.nans || s1.nans || s2.nans || s0.l2_rel > 1e-5 || s1.l2_rel > 1e-5 || s2.l2_rel > 1e-5)
                    fail("hip_q8_mmvq_many_ahead(3-mat nb8) mismatch");
                std::printf("PASS hip_q8_mmvq_many3 nb8 K=%d [%d+%d+%d] rows=%d: l2=%.3e/%.3e/%.3e nans=%d\n",
                            K, o0, o1, o2, rows, s0.l2_rel, s1.l2_rel, s2.l2_rel, s0.nans + s1.nans + s2.nans);
                (void) cudaFree(d_w0); (void) cudaFree(d_w1); (void) cudaFree(d_w2);
                (void) cudaFree(d_x); (void) cudaFree(d_xq);
                (void) cudaFree(d_r0); (void) cudaFree(d_r1); (void) cudaFree(d_r2);
                (void) cudaFree(d_g0); (void) cudaFree(d_g1); (void) cudaFree(d_g2);
            }
        } else {
            std::printf("SKIP: gfx11-only hip_q8_mmvq checks\n");
        }

        // Test gemv_pair BF16 (router 256 + sh_gate_inp 1) vs CPU FP64
        for (int rows : {1, 4}) {
            const int K = 2048, o1 = 256, o2 = 1;
            auto h_w1f = make_randn((size_t) o1 * K, rng, 0.25f);
            auto h_w2f = make_randn((size_t) o2 * K, rng, 0.25f);
            std::vector<uint16_t> h_w1(h_w1f.size()), h_w2(h_w2f.size());
            auto to_bf = [](const std::vector<float>& f, std::vector<uint16_t>& b) {
                for (size_t i = 0; i < f.size(); ++i) {
                    uint32_t u; std::memcpy(&u, &f[i], 4);
                    b[i] = static_cast<uint16_t>(u >> 16);
                }
            };
            to_bf(h_w1f, h_w1); to_bf(h_w2f, h_w2);
            auto h_x = make_randn((size_t) rows * K, rng, 0.5f);
            std::vector<float> ref1((size_t) rows * o1), ref2((size_t) rows * o2);
            auto bf_f = [](uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
            for (int r = 0; r < rows; ++r) {
                for (int o = 0; o < o1; ++o) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += (double) bf_f(h_w1[(size_t) o * K + k]) * (double) h_x[(size_t) r * K + k];
                    ref1[(size_t) r * o1 + o] = (float) s;
                }
                for (int o = 0; o < o2; ++o) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += (double) bf_f(h_w2[(size_t) o * K + k]) * (double) h_x[(size_t) r * K + k];
                    ref2[(size_t) r * o2 + o] = (float) s;
                }
            }
            uint16_t* d_w1 = d_up(h_w1); uint16_t* d_w2 = d_up(h_w2);
            float* d_x = d_up(h_x);
            float* d_y1 = d_alloc<float>((size_t) rows * o1);
            float* d_y2 = d_alloc<float>((size_t) rows * o2);
            gemv_pair(1, d_w1, d_w2, d_x, d_y1, d_y2, K, o1, o2, rows, st);
            ck(cudaStreamSynchronize(st), "gemv_pair bf16");
            const Stats s1 = cmp(d_dn(d_y1, ref1.size()), ref1);
            const Stats s2 = cmp(d_dn(d_y2, ref2.size()), ref2);
            if (s1.nans || s2.nans || s1.l2_rel > 1e-5 || s2.l2_rel > 1e-5)
                fail("gemv_pair BF16 mismatch");
            std::printf("PASS gemv_pair BF16 [%d+%d x %d] rows=%d: max_abs=%.3e/%.3e l2=%.3e/%.3e nans=%d\n",
                        o1, o2, K, rows, s1.max_abs, s2.max_abs, s1.l2_rel, s2.l2_rel, s1.nans + s2.nans);
            (void) cudaFree(d_w1); (void) cudaFree(d_w2); (void) cudaFree(d_x); (void) cudaFree(d_y1); (void) cudaFree(d_y2);
        }

        // Test q4_gr_down_silu_quant Q8_0 (hc_dim=8192, hc_lr=256, hc=4) vs native_mmvq + q4_gr_split_silu_quant
        for (int rows : {1, 4}) {
            const int hc_dim = 8192, hc_lr = 256, hc = 4, n_out = hc_lr + hc;
            size_t rb = 0;
            auto h_w = make_quant_mat(8, n_out, hc_dim, rng, rb);
            auto h_x = make_randn((size_t) rows * hc_dim, rng, 0.35f);
            uint8_t* d_w = d_up(h_w);
            float* d_x = d_up(h_x);
            void* d_xq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(hc_dim));
            strata::kernels::native_quantize_q8_1(d_x, d_xq, hc_dim, rows, st);
            float* d_raw = d_alloc<float>((size_t) rows * n_out);
            float* d_lo_ref = d_alloc<float>((size_t) rows * hc_lr);
            float* d_inj_ref = d_alloc<float>((size_t) rows * hc);
            float* d_lo_got = d_alloc<float>((size_t) rows * hc_lr);
            float* d_inj_got = d_alloc<float>((size_t) rows * hc);
            strata::kernels::native_mmvq(8, d_w, d_xq, d_raw, hc_dim, n_out, rows, st);
            q4_gr_split_silu_quant(d_raw, d_lo_ref, nullptr, d_inj_ref, hc_lr, hc, rows, st);
            if (!q4_gr_down_silu_quant(8, d_w, d_xq, nullptr, d_lo_got, nullptr, d_inj_got, nullptr, hc_dim, hc_lr, hc, true, rows, st))
                fail("q4_gr_down_silu_quant returned false");
            ck(cudaStreamSynchronize(st), "gr_down_q8");
            const Stats s1 = cmp(d_dn(d_lo_got, (size_t) rows * hc_lr), d_dn(d_lo_ref, (size_t) rows * hc_lr));
            const Stats s2 = cmp(d_dn(d_inj_got, (size_t) rows * hc), d_dn(d_inj_ref, (size_t) rows * hc));
            if (s1.nans || s2.nans || s1.l2_rel > 1e-5 || s2.l2_rel > 1e-5)
                fail("q4_gr_down_q8 mismatch");
            std::printf("PASS q4_gr_down_q8 [260x8192] rows=%d: lo_max=%.3e inj_max=%.3e lo_l2=%.3e inj_l2=%.3e nans=%d\n",
                        rows, s1.max_abs, s2.max_abs, s1.l2_rel, s2.l2_rel, s1.nans + s2.nans);
            (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_xq); (void) cudaFree(d_raw);
            (void) cudaFree(d_lo_ref); (void) cudaFree(d_inj_ref); (void) cudaFree(d_lo_got); (void) cudaFree(d_inj_got);
        }

        // Test q4_gr_up_q8_w32_fast_kernel (lo_f32 inline + mixed_xq inline) & q4_gr_norm_quant (QUANT=true float4)
        for (int rows : {1, 4}) {
            const int n_embd = 2048, hc = 4, hc_lr = 256;
            size_t rb = 0;
            auto h_wup = make_quant_mat(8, hc * n_embd, hc_lr, rng, rb);
            auto h_lo = make_randn((size_t) rows * hc_lr, rng, 0.5f);
            auto h_r = make_randn((size_t) rows * hc * n_embd, rng, 0.5f);
            auto h_bo = make_randn((size_t) rows * n_embd, rng, 0.4f);
            auto h_inj = make_randn((size_t) rows * hc, rng, 0.5f);
            auto h_wn = make_randn((size_t) hc * n_embd, rng, 0.7f);
            // First check q4_gr_write_norm_quant (QUANT=true) vs CPU reference + native_quantize_q8_1
            float* d_r = d_up(h_r); float* d_bo = d_up(h_bo); float* d_inj = d_up(h_inj); float* d_wn = d_up(h_wn);
            float* d_xn = d_alloc<float>((size_t) rows * hc * n_embd);
            const size_t xq_bytes = (size_t) rows * strata::kernels::native_q8_1_bytes(hc * n_embd);
            uint8_t* d_xq_got = d_alloc<uint8_t>(xq_bytes);
            uint8_t* d_xq_ref = d_alloc<uint8_t>(xq_bytes);
            q4_gr_write_norm_quant(d_r, d_bo, d_inj, d_wn, d_xn, d_xq_got, n_embd, hc, rows, 1e-6f, st);
            strata::kernels::native_quantize_q8_1(d_xn, d_xq_ref, hc * n_embd, rows, st);
            ck(cudaStreamSynchronize(st), "gr_norm_quant");
            auto h_qg = d_dn(d_xq_got, xq_bytes), h_qr = d_dn(d_xq_ref, xq_bytes);
            int qdiff = 0;
            for (size_t i = 0; i < xq_bytes; ++i) if (h_qg[i] != h_qr[i]) ++qdiff;
            if (qdiff > (int) (xq_bytes / 1000)) fail("q4_gr_norm_quant byte diffs too large");
            std::printf("PASS q4_gr_norm_quant [QUANT=1] rows=%d: byte_diffs=%d/%zu\n", rows, qdiff, xq_bytes);

            // Now check q4_gr_up_gate_mean_quant (lo_xq=nullptr, lo_f32!=nullptr, mixed_xq!=nullptr) vs native_mmvq + q4_gr_gate_mean_quant
            uint8_t* d_wup = d_up(h_wup);
            float* d_lo = d_up(h_lo);
            void* d_loxq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(hc_lr));
            strata::kernels::native_quantize_q8_1(d_lo, d_loxq, hc_lr, rows, st);
            float* d_gate = d_alloc<float>((size_t) rows * hc * n_embd);
            float* d_mix_ref = d_alloc<float>((size_t) rows * n_embd);
            float* d_mix_got = d_alloc<float>((size_t) rows * n_embd);
            const size_t mxq_b = (size_t) rows * strata::kernels::native_q8_1_bytes(n_embd);
            uint8_t* d_mxq_ref = d_alloc<uint8_t>(mxq_b);
            uint8_t* d_mxq_got = d_alloc<uint8_t>(mxq_b);
            strata::kernels::native_mmvq(8, d_wup, d_loxq, d_gate, hc_lr, hc * n_embd, rows, st);
            q4_gr_gate_mean_quant(d_xn, d_gate, d_mix_ref, d_mxq_ref, n_embd, hc, rows, st);
            if (!q4_gr_up_gate_mean_quant(8, d_wup, nullptr, d_lo, d_xn, d_mix_got, d_mxq_got, nullptr,
                                          n_embd, hc, hc_lr, rows, st))
                fail("q4_gr_up_gate_mean_quant w32_fast returned false");
            ck(cudaStreamSynchronize(st), "gr_up_w32");
            const Stats sm = cmp(d_dn(d_mix_got, (size_t) rows * n_embd), d_dn(d_mix_ref, (size_t) rows * n_embd));
            auto h_mg = d_dn(d_mxq_got, mxq_b), h_mr = d_dn(d_mxq_ref, mxq_b);
            int mdiff = 0;
            for (size_t i = 0; i < mxq_b; ++i) if (h_mg[i] != h_mr[i]) ++mdiff;
            if (sm.nans || sm.l2_rel > 1e-5 || mdiff > (int) (mxq_b / 1000)) fail("q4_gr_up_q8_w32_fast mismatch");
            std::printf("PASS q4_gr_up_q8_w32_fast [8192x256] rows=%d: max_abs=%.3e l2=%.3e xq_diffs=%d/%zu nans=%d\n",
                        rows, sm.max_abs, sm.l2_rel, mdiff, mxq_b, sm.nans);
            (void) cudaFree(d_r); (void) cudaFree(d_bo); (void) cudaFree(d_inj); (void) cudaFree(d_wn);
            (void) cudaFree(d_xn); (void) cudaFree(d_xq_got); (void) cudaFree(d_xq_ref);
            (void) cudaFree(d_wup); (void) cudaFree(d_lo); (void) cudaFree(d_loxq); (void) cudaFree(d_gate);
            (void) cudaFree(d_mix_ref); (void) cudaFree(d_mix_got); (void) cudaFree(d_mxq_ref); (void) cudaFree(d_mxq_got);
        }

        // Microbench hip_q8_mmvq_many_ahead vs native_mmvq_many at Qwen4 GDN QKVZ+BA shape (opt-in via --bench)
        if (run_bench && hip_q8_gemv_enabled()) {
            const int K = 2048, o0 = 6144, o1 = 4096, o2 = 64;
            size_t rb = 0;
            uint8_t* d_w0 = d_up(make_quant_mat(8, o0, K, rng, rb));
            uint8_t* d_w1 = d_up(make_quant_mat(8, o1, K, rng, rb));
            uint8_t* d_w2 = d_up(make_quant_mat(8, o2, K, rng, rb));
            float* d_x = d_up(make_randn(K, rng, 0.5f));
            void* d_xq = d_alloc<uint8_t>(strata::kernels::native_q8_1_bytes(K));
            strata::kernels::native_quantize_q8_1(d_x, d_xq, K, 1, st);
            float* d_y0 = d_alloc<float>(o0); float* d_y1 = d_alloc<float>(o1); float* d_y2 = d_alloc<float>(o2);
            strata::kernels::NativeMmvqMany nm{};
            nm.count = 3;
            nm.w[0] = d_w0; nm.x_q8_1[0] = d_xq; nm.y[0] = d_y0; nm.n_out[0] = o0;
            nm.w[1] = d_w1; nm.x_q8_1[1] = d_xq; nm.y[1] = d_y1; nm.n_out[1] = o1;
            nm.w[2] = d_w2; nm.x_q8_1[2] = d_xq; nm.y[2] = d_y2; nm.n_out[2] = o2;
            HipQ8Many hm{};
            hm.count = 3;
            hm.w[0] = d_w0; hm.y[0] = d_y0; hm.n_out[0] = o0;
            hm.w[1] = d_w1; hm.y[1] = d_y1; hm.n_out[1] = o1;
            hm.w[2] = d_w2; hm.y[2] = d_y2; hm.n_out[2] = o2;
            for (int i = 0; i < 5; ++i) {
                strata::kernels::native_mmvq_many(8, nm, K, st);
                if (!hip_q8_mmvq_many_ahead(hm, d_xq, K, 1, st))
                    fail("bench hip_q8_mmvq_many_ahead returned false");
            }
            ck(cudaStreamSynchronize(st), "warm mb");
            cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            constexpr int iters = 100;
            ck(cudaEventRecord(e0, st), "r0");
            for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq_many(8, nm, K, st);
            ck(cudaEventRecord(e1, st), "r1"); ck(cudaEventSynchronize(e1), "s1");
            float ms_old = 0.0f; ck(cudaEventElapsedTime(&ms_old, e0, e1), "el0");
            ck(cudaEventRecord(e0, st), "r2");
            for (int i = 0; i < iters; ++i)
                if (!hip_q8_mmvq_many_ahead(hm, d_xq, K, 1, st))
                    fail("bench hip_q8_mmvq_many_ahead returned false");
            ck(cudaEventRecord(e1, st), "r3"); ck(cudaEventSynchronize(e1), "s3");
            float ms_new = 0.0f; ck(cudaEventElapsedTime(&ms_new, e0, e1), "el1");
            const double bytes = double(o0 + o1 + o2) * double(K / 32) * 34.0;
            std::printf("BENCH Q8_0 GDN-many [10304x2048, n=1]: native=%.3f ms (%.1f GB/s) vs hip_ahead=%.3f ms (%.1f GB/s) -> %.2fx\n",
                        ms_old / iters, bytes / ((ms_old / iters) * 1e6),
                        ms_new / iters, bytes / ((ms_new / iters) * 1e6), ms_old / ms_new);
            (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
            (void) cudaFree(d_w0); (void) cudaFree(d_w1); (void) cudaFree(d_w2); (void) cudaFree(d_x);
            (void) cudaFree(d_xq); (void) cudaFree(d_y0); (void) cudaFree(d_y1); (void) cudaFree(d_y2);
        }

        // Step 5B: Q6_K LM Head GEMV (n=1..2) & INT8 WMMA (n=1..64) correctness + full 248320x2048 microbench
        if (hip_q6k_head_enabled()) {
            const int K = 2048, n_out_t = 4096;
            size_t rb = 0;
            uint8_t* d_w = d_up(make_quant_mat(14, n_out_t, K, rng, rb));
            for (int rows : {1, 2, 3, 4, 8, 16, 24, 32, 48, 64}) {
                auto h_x = make_randn((size_t) rows * K, rng, 0.45f);
                float* d_x = d_up(h_x);
                void* d_xq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(K));
                strata::kernels::native_quantize_q8_1(d_x, d_xq, K * rows, 1, st);
                float* d_ref = d_alloc<float>((size_t) rows * n_out_t);
                float* d_got = d_alloc<float>((size_t) rows * n_out_t);
                const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
                for (int at = 0; at < rows; at += 8) {
                    const int m = std::min(8, rows - at);
                    strata::kernels::native_mmvq(14, d_w, static_cast<const uint8_t*>(d_xq) + (size_t) at * tok_b,
                                                 d_ref + (size_t) at * n_out_t, K, n_out_t, m, st);
                }
                if (!hip_q6k_head_wmma(d_w, d_xq, d_got, K, n_out_t, rows, st))
                    fail("hip_q6k_head_wmma returned false");
                ck(cudaStreamSynchronize(st), "q6k wmma");
                auto h_ref = d_dn(d_ref, (size_t) rows * n_out_t);
                const Stats sw = cmp(d_dn(d_got, (size_t) rows * n_out_t), h_ref);
                if (sw.nans || sw.l2_rel > 1e-5) fail("hip_q6k_head_wmma mismatch");
                std::printf("PASS hip_q6k_head_wmma [4096x2048] rows=%2d: max_abs=%.3e l2=%.3e nans=%d\n",
                            rows, sw.max_abs, sw.l2_rel, sw.nans);
                if (rows <= 2) {
                    if (!hip_q6k_head_gemv(d_w, d_xq, d_got, K, n_out_t, rows, st))
                        fail("hip_q6k_head_gemv returned false");
                    ck(cudaStreamSynchronize(st), "q6k gemv");
                    const Stats sg = cmp(d_dn(d_got, (size_t) rows * n_out_t), h_ref);
                    if (sg.nans || sg.l2_rel > 1e-5) fail("hip_q6k_head_gemv mismatch");
                    std::printf("PASS hip_q6k_head_gemv [4096x2048] rows=%2d: max_abs=%.3e l2=%.3e nans=%d\n",
                                rows, sg.max_abs, sg.l2_rel, sg.nans);
                }
                (void) cudaFree(d_x); (void) cudaFree(d_xq); (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
            (void) cudaFree(d_w);

            // Non-divisible n_out & rows tail checks for hip_q6k_head_{wmma,gemv,mul}
            {
                const int n_out_tail = 523;
                uint8_t* d_wt = d_up(make_quant_mat(14, n_out_tail, K, rng, rb));
                for (int rows : {1, 2, 5, 17, 33, 63}) {
                    float* d_x = d_up(make_randn((size_t) rows * K, rng, 0.45f));
                    void* d_xq = d_alloc<uint8_t>((size_t) rows * strata::kernels::native_q8_1_bytes(K));
                    strata::kernels::native_quantize_q8_1(d_x, d_xq, K * rows, 1, st);
                    float* d_ref = d_alloc<float>((size_t) rows * n_out_tail);
                    float* d_got = d_alloc<float>((size_t) rows * n_out_tail);
                    const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
                    for (int at = 0; at < rows; at += 8) {
                        const int m = std::min(8, rows - at);
                        strata::kernels::native_mmvq(14, d_wt, static_cast<const uint8_t*>(d_xq) + (size_t) at * tok_b,
                                                     d_ref + (size_t) at * n_out_tail, K, n_out_tail, m, st);
                    }
                    if (!hip_q6k_head_wmma(d_wt, d_xq, d_got, K, n_out_tail, rows, st))
                        fail("hip_q6k_head_wmma(tail) returned false");
                    ck(cudaStreamSynchronize(st), "q6k wmma tail");
                    auto h_ref = d_dn(d_ref, (size_t) rows * n_out_tail);
                    const Stats sw = cmp(d_dn(d_got, (size_t) rows * n_out_tail), h_ref);
                    if (sw.nans || sw.l2_rel > 1e-5) fail("hip_q6k_head_wmma(tail) mismatch");
                    if (!hip_q6k_head_mul(d_wt, d_xq, d_got, K, n_out_tail, rows, st))
                        fail("hip_q6k_head_mul(tail) returned false");
                    ck(cudaStreamSynchronize(st), "q6k mul tail");
                    const Stats sm = cmp(d_dn(d_got, (size_t) rows * n_out_tail), h_ref);
                    if (sm.nans || sm.l2_rel > 1e-5) fail("hip_q6k_head_mul(tail) mismatch");
                    std::printf("PASS hip_q6k_head tail [%dx%d] rows=%2d: wmma_l2=%.3e mul_l2=%.3e nans=%d\n",
                                n_out_tail, K, rows, sw.l2_rel, sm.l2_rel, sw.nans + sm.nans);
                    (void) cudaFree(d_x); (void) cudaFree(d_xq); (void) cudaFree(d_ref); (void) cudaFree(d_got);
                }
                (void) cudaFree(d_wt);
            }

            // Real Qwen4 LM Head microbench: 248320 x 2048 (417.2 MB) — opt-in via --bench
            if (run_bench) {
            const int V = 248320;
            uint8_t* d_wv = d_alloc<uint8_t>((size_t) V * (size_t) (K / 256) * 210u);
            ck(cudaMemsetAsync(d_wv, 0x33, (size_t) V * (size_t) (K / 256) * 210u, st), "fill wv");
            float* d_xv = d_up(make_randn((size_t) 32 * K, rng, 0.4f));
            void* d_xqv = d_alloc<uint8_t>((size_t) 32 * strata::kernels::native_q8_1_bytes(K));
            strata::kernels::native_quantize_q8_1(d_xv, d_xqv, K, 32, st);
            float* d_yv = d_alloc<float>((size_t) 32 * V);
            cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            const double bytes = double(V) * double(K / 256) * 210.0;
            const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
            for (int rows : {1, 2, 4, 8, 16, 32}) {
                auto run_native = [&]() {
                    for (int at = 0; at < rows; at += 8) {
                        const int m = std::min(8, rows - at);
                        strata::kernels::native_mmvq(14, d_wv, static_cast<const uint8_t*>(d_xqv) + (size_t) at * tok_b,
                                                     d_yv + (size_t) at * V, K, V, m, st);
                    }
                };
                for (int i = 0; i < 2; ++i) {
                    run_native();
                    if (!hip_q6k_head_wmma(d_wv, d_xqv, d_yv, K, V, rows, st))
                        fail("bench hip_q6k_head_wmma returned false");
                }
                ck(cudaStreamSynchronize(st), "warm head");
                constexpr int iters = 10;
                float ms_nat = 0, ms_wmma = 0, ms_gemv = 0;
                ck(cudaEventRecord(e0, st), "r0");
                for (int i = 0; i < iters; ++i) run_native();
                ck(cudaEventRecord(e1, st), "r1"); ck(cudaEventSynchronize(e1), "s1");
                ck(cudaEventElapsedTime(&ms_nat, e0, e1), "el0");
                ck(cudaEventRecord(e0, st), "r2");
                for (int i = 0; i < iters; ++i)
                    if (!hip_q6k_head_wmma(d_wv, d_xqv, d_yv, K, V, rows, st))
                        fail("bench hip_q6k_head_wmma returned false");
                ck(cudaEventRecord(e1, st), "r3"); ck(cudaEventSynchronize(e1), "s3");
                ck(cudaEventElapsedTime(&ms_wmma, e0, e1), "el1");
                if (rows <= 2) {
                    for (int i = 0; i < 2; ++i)
                        if (!hip_q6k_head_gemv(d_wv, d_xqv, d_yv, K, V, rows, st))
                            fail("bench hip_q6k_head_gemv returned false");
                    ck(cudaStreamSynchronize(st), "warm gemv");
                    ck(cudaEventRecord(e0, st), "r4");
                    for (int i = 0; i < iters; ++i)
                        if (!hip_q6k_head_gemv(d_wv, d_xqv, d_yv, K, V, rows, st))
                            fail("bench hip_q6k_head_gemv returned false");
                    ck(cudaEventRecord(e1, st), "r5"); ck(cudaEventSynchronize(e1), "s5");
                    ck(cudaEventElapsedTime(&ms_gemv, e0, e1), "el2");
                    std::printf("BENCH Q6_K Head [248320x2048] n=%2d: native=%.2f ms  wmma=%.2f ms (%.1f GB/s)  gemv=%.2f ms (%.1f GB/s)\n",
                                rows, ms_nat / iters, ms_wmma / iters, bytes / ((ms_wmma / iters) * 1e6),
                                ms_gemv / iters, bytes / ((ms_gemv / iters) * 1e6));
                } else {
                    std::printf("BENCH Q6_K Head [248320x2048] n=%2d: native=%.2f ms  wmma=%.2f ms (%.1f GB/s, %.2fx)\n",
                                rows, ms_nat / iters, ms_wmma / iters, bytes / ((ms_wmma / iters) * 1e6), ms_nat / ms_wmma);
                }
            }
            (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
            (void) cudaFree(d_wv); (void) cudaFree(d_xv); (void) cudaFree(d_xqv); (void) cudaFree(d_yv);
            }
        }

        // Step 5C crossover microbench (opt-in via --bench)
        if (run_bench && hip_q8_gemv_enabled() && hip_f16_wmma_enabled()) {
            const int K = 2048, n_out = 6144;
            size_t rb = 0;
            uint8_t* d_w = d_up(make_quant_mat(8, n_out, K, rng, rb));
            float* d_x = d_up(make_randn((size_t) 32 * K, rng, 0.4f));
            void* d_xq = d_alloc<uint8_t>((size_t) 32 * strata::kernels::native_q8_1_bytes(K));
            uint16_t* d_xf16 = d_alloc<uint16_t>((size_t) 32 * K);
            float* d_y = d_alloc<float>((size_t) 32 * n_out);
            strata::kernels::native_quantize_q8_1(d_x, d_xq, K, 32, st);
            hip_f32_to_f16_rows(d_x, d_xf16, 32, K, K, st);
            cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            const size_t tok_b = strata::kernels::native_q8_1_bytes(K);
            for (int rows : {8, 12, 16, 24, 32}) {
                auto run_q8 = [&]() {
                    for (int at = 0; at < rows; at += 8) {
                        const int m = std::min(8, rows - at);
                        if (!hip_q8_mmvq_ahead(d_w, static_cast<const uint8_t*>(d_xq) + (size_t) at * tok_b,
                                               d_y + (size_t) at * n_out, K, n_out, m, st))
                            fail("bench crossover hip_q8_mmvq_ahead returned false");
                    }
                };
                auto run_f16 = [&]() {
                    hip_f32_to_f16_rows(d_x, d_xf16, rows, K, K, st);
                    if (!hip_f16_wmma_dense(8, d_w, n_out, K, d_xf16, rows, d_y, n_out, st))
                        fail("bench crossover hip_f16_wmma_dense returned false");
                };
                for (int i = 0; i < 3; ++i) { run_q8(); run_f16(); }
                ck(cudaStreamSynchronize(st), "warm xover");
                constexpr int iters = 30;
                float ms_q8 = 0, ms_f16 = 0;
                ck(cudaEventRecord(e0, st), "r0");
                for (int i = 0; i < iters; ++i) run_q8();
                ck(cudaEventRecord(e1, st), "r1"); ck(cudaEventSynchronize(e1), "s1");
                ck(cudaEventElapsedTime(&ms_q8, e0, e1), "el0");
                ck(cudaEventRecord(e0, st), "r2");
                for (int i = 0; i < iters; ++i) run_f16();
                ck(cudaEventRecord(e1, st), "r3"); ck(cudaEventSynchronize(e1), "s3");
                ck(cudaEventElapsedTime(&ms_f16, e0, e1), "el1");
                std::printf("BENCH Dense Q8_0 crossover [6144x2048] n=%2d: q8_ahead=%.3f ms vs f16_wmma(+cvt)=%.3f ms -> %.2fx\n",
                            rows, ms_q8 / iters, ms_f16 / iters, ms_q8 / ms_f16);
            }
            (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
            (void) cudaFree(d_w); (void) cudaFree(d_x); (void) cudaFree(d_xq); (void) cudaFree(d_xf16); (void) cudaFree(d_y);
        }

        // Note: GDN read-only verify (ro_verify / step_ro_verify) is tested in poly_regression_test.

        // Step 5C/6B: Batched 2-bit draft head q4_head2_pick_batch (aligned & tail n_rows, m=1..10) vs q4_head2_pick
        for (int n_rows : {4096, 4103}) {
            const int K = 2048;
            size_t rb = 0;
            uint8_t* d_head = d_up(make_quant_mat(14, n_rows, K, rng, rb));
            void* d_copy = d_alloc<uint8_t>(q4_head2_bytes(n_rows));
            void* d_scr = d_alloc<uint8_t>(q4_head2_scratch_bytes(n_rows, 8));
            q4_head2_pack(d_head, K, n_rows, d_copy, st);
            for (int mb : {1, 2, 3, 4, 5, 6, 8, 10}) {
                auto h_x = make_randn((size_t) mb * K, rng, 0.5f);
                float* d_x = d_up(h_x);
                Likeliest* d_ref = d_alloc<Likeliest>(mb);
                Likeliest* d_got = d_alloc<Likeliest>(mb);
                for (int r = 0; r < mb; ++r)
                    q4_head2_pick(d_copy, d_head, d_x + (size_t) r * K, n_rows, d_scr, d_ref + r, st);
                q4_head2_pick_batch(d_copy, d_head, d_x, n_rows, mb, d_scr, d_got, st);
                ck(cudaStreamSynchronize(st), "head2 batch");
                auto href = d_dn(d_ref, mb), hgot = d_dn(d_got, mb);
                int tok_match = 0;
                float max_pdiff = 0.0f;
                for (int r = 0; r < mb; ++r) {
                    if (href[r].token == hgot[r].token) ++tok_match;
                    max_pdiff = std::max(max_pdiff, std::fabs(href[r].prob - hgot[r].prob));
                }
                if (tok_match != mb || max_pdiff > 0.05f) fail("q4_head2_pick_batch mismatch");
                std::printf("PASS q4_head2_pick_batch [%dx2048] m=%d: tok_match=%d/%d max_pdiff=%.4f\n",
                            n_rows, mb, tok_match, mb, max_pdiff);
                (void) cudaFree(d_x); (void) cudaFree(d_ref); (void) cudaFree(d_got);
            }
            (void) cudaFree(d_head); (void) cudaFree(d_copy); (void) cudaFree(d_scr);
        }
        (void) cudaStreamDestroy(st);
    }

    std::printf("ALL poly_qwen4_hip_wmma_test checks PASSED\n");
    return 0;
}
#endif
