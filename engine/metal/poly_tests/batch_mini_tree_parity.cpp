// metal/poly_tests/batch_mini_tree_parity.cpp
// Standalone synthetic Metal parity & unit test suite for generic 4-way multi-seq mini-tree:
//   Test 1: Generic Metal GDN RO multi-seq mini-tree parity + Q8_1 quant + path-commit round-trip vs FP64 CPU
//   Test 2: PLE multi-seq mini-tree parity (conv_k=4, dil=3, hlen=9) vs FP64 CPU reference
//   Test 3: QSA multi-seq mini-tree dense FP16 & sparse Q8_0 KV_COW + idx_block boundary crossing vs FP64 CPU
//   Test 3d: q4_kv_store_seqs_metal physical u_local slots + KV_COW prefix guard
//   Test 4: All 5 path-commit kernels (GDN, PLE, KV FP16/Q8_0, QSA idx FP32/FP16, row compact) vs CPU
//   Test 5: dispatch_df2_select_mini_tree_batch_test (BF16 & Q4, tree_m=5/6, linear fallbacks, CPU parity)
//
// Runs on all Apple Silicon Macs (M4, M5 Pro, M5 Ultra) with zero GGUF files required.
#include "test_utils.hpp"
#include "dflash2_poly.hpp"
#include "poly_tree.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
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
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

inline bool idx_fp16_from_env() {
    const char* v = std::getenv("STRATA_METAL_QSA_IDX_FP16");
    return !(v && v[0] == '0');
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int fp16_ordered(uint16_t h) {
    const int mag = int(h & 0x7FFFu);
    return (h & 0x8000u) ? -mag : mag;
}

inline uint16_t f32_to_fp16_clamped(float f) {
    return ggml_fp32_to_fp16(std::clamp(f, -65504.0f, 65504.0f));
}

inline std::unique_ptr<Buffer> upload_idx_pool(std::vector<float>& vals, bool f16_idx,
                                               std::vector<uint8_t>* raw_out = nullptr) {
    if (!f16_idx) {
        if (raw_out) {
            raw_out->resize(vals.size() * 4ULL);
            std::memcpy(raw_out->data(), vals.data(), raw_out->size());
        }
        return std::make_unique<Buffer>(vals);
    }
    std::vector<uint16_t> h16(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        if (std::isnan(vals[i])) {
            h16[i] = 0x7E00u;
        } else {
            h16[i] = f32_to_fp16_clamped(vals[i]);
            vals[i] = ggml_fp16_to_fp32(h16[i]);
        }
    }
    if (raw_out) {
        raw_out->resize(h16.size() * 2ULL);
        std::memcpy(raw_out->data(), h16.data(), raw_out->size());
    }
    auto buf = std::make_unique<Buffer>(h16.size() * 2ULL);
    buf->put(h16.data(), h16.size() * 2ULL);
    return buf;
}

inline uint64_t pack_path8(const std::vector<int>& path) {
    uint64_t packed = 0u;
    for (size_t i = 0; i < path.size() && i < 8u; ++i) {
        packed |= uint64_t(uint8_t(path[i])) << (8u * i);
    }
    return packed;
}

inline p::PolyTreeSpec make_tree(const std::vector<int8_t>& raw_par) {
    p::PolyTreeSpec ts{};
    std::vector<int32_t> raw_tok(raw_par.size(), 0);
    p::rebuild_poly_tree_dfs(int(raw_par.size()), raw_par.data(), raw_tok.data(), nullptr, ts, nullptr, nullptr);
    return ts;
}

// Mixed 4-sequence mini-tree batch (total_rows = 4 + 5 + 6 + 6 = 21):
//   seq 0: M=4 linear (0->1->2->3)
//   seq 1: M=5 depth-1 fork (0->{1->2->3, 4})
//   seq 2: M=6 2-fork tree (0->{1->{2->3, 4}, 5})
//   seq 3: M=6 root 2 children with chained side branch (0->{1->2->3, 4->5}, 1 branch node)
inline std::vector<p::PolyTreeSpec> make_mixed_4seq_trees() {
    return {
        make_tree({-1, 0, 1, 2}),
        make_tree({-1, 0, 1, 2, 0}),
        make_tree({-1, 0, 1, 2, 1, 0}),
        make_tree({-1, 0, 1, 2, 0, 4}),
    };
}

inline std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

struct OptimizeGuard {
    bool prev;
    explicit OptimizeGuard(bool next) : prev(g::metal::optimize()) { g::metal::set_optimize(next); }
    ~OptimizeGuard() { g::metal::set_optimize(prev); }
};

struct F32Stat {
    float max_abs = 0.0f;
    float rel_err = 0.0f;
    bool ok = true;
};

F32Stat check_f32(const std::vector<float>& got, const std::vector<float>& ref, float rel_tol = 1e-4f) {
    F32Stat st;
    if (got.size() != ref.size()) {
        st.ok = false;
        return st;
    }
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

int verify_tree_spec(const p::PolyTreeSpec& ts, int max_m, int max_branch, const char* label) {
    int bad = 0;
    const int n = int(ts.n);
    if (n < 1 || n > max_m) {
        std::printf("FAIL %s: invalid n=%d (max_m=%d)\n", label, n, max_m);
        return 1;
    }
    if (ts.parent[0] != -1 || ts.depth[0] != 0) {
        std::printf("FAIL %s: bad root parent=%d depth=%d\n", label, int(ts.parent[0]), int(ts.depth[0]));
        ++bad;
    }
    int out_deg[8] = {};
    for (int b = 1; b < n; ++b) {
        const int par = int(ts.parent[b]);
        if (par < 0 || par >= b) {
            std::printf("FAIL %s: parent[%d]=%d violates 0 <= parent[b] < b\n", label, b, par);
            ++bad;
        } else {
            out_deg[par]++;
        }
    }
    int exp_linear = 1;
    int seen_branch = 0;
    uint32_t slot_mask = 0u;
    for (int b = 0; b < n; ++b) {
        if (b > 0 && int(ts.parent[b]) != b - 1) exp_linear = 0;
        const int dep = int(ts.depth[b]);
        if (b > 0 && dep != int(ts.depth[int(ts.parent[b])]) + 1) {
            std::printf("FAIL %s: depth[%d]=%d != depth[par]+1\n", label, b, dep);
            ++bad;
        }
        if (dep < 0 || dep >= n) {
            std::printf("FAIL %s: depth[%d]=%d out of range\n", label, b, dep);
            ++bad;
            continue;
        }
        if (ts.anc[b][0] != 0 || int(ts.anc[b][dep]) != b) {
            std::printf("FAIL %s: anc[%d] endpoints mismatch\n", label, b);
            ++bad;
        }
        uint16_t exp_mask = 0u;
        for (int d = 0; d <= dep; ++d) {
            const int a = int(ts.anc[b][d]);
            exp_mask |= uint16_t(1u << a);
            if (d > 0 && (int(ts.anc[b][d - 1]) >= a || int(ts.parent[a]) != int(ts.anc[b][d - 1]))) {
                std::printf("FAIL %s: anc[%d][%d]=%d invalid chain\n", label, b, d, a);
                ++bad;
            }
        }
        if (ts.mask[b] != exp_mask) {
            std::printf("FAIL %s: mask[%d]=0x%x != 0x%x\n", label, b, unsigned(ts.mask[b]), unsigned(exp_mask));
            ++bad;
        }
        if (out_deg[b] >= 2) {
            const int sl = int(ts.branch_slot[b]);
            if (sl < 0 || sl >= max_branch || ((slot_mask >> sl) & 1u) != 0u) {
                std::printf("FAIL %s: bad/dup branch_slot[%d]=%d (max_branch=%d)\n", label, b, sl, max_branch);
                ++bad;
            } else {
                slot_mask |= (1u << sl);
                ++seen_branch;
            }
        } else if (ts.branch_slot[b] != -1) {
            std::printf("FAIL %s: non-branch node %d has branch_slot=%d\n", label, b, int(ts.branch_slot[b]));
            ++bad;
        }
        for (int k = 0; k < 3; ++k) {
            const int glag = 3 - k;
            const int exp_g = (dep >= glag) ? int(ts.anc[b][dep - glag]) : (dep - glag);
            if (int(ts.gdn_anc[b][k]) != exp_g) {
                std::printf("FAIL %s: gdn_anc[%d][%d]=%d != %d\n", label, b, k, int(ts.gdn_anc[b][k]), exp_g);
                ++bad;
            }
            const int plag = (3 - k) * 3;
            const int exp_p = (dep >= plag) ? int(ts.anc[b][dep - plag]) : (dep - plag);
            if (int(ts.ple_anc[b][k]) != exp_p) {
                std::printf("FAIL %s: ple_anc[%d][%d]=%d != %d\n", label, b, k, int(ts.ple_anc[b][k]), exp_p);
                ++bad;
            }
        }
    }
    if (seen_branch > max_branch) {
        std::printf("FAIL %s: branch_nodes=%d > %d\n", label, seen_branch, max_branch);
        ++bad;
    }
    if (int(ts.is_linear) != exp_linear) {
        std::printf("FAIL %s: is_linear=%d != %d\n", label, int(ts.is_linear), exp_linear);
        ++bad;
    }
    return bad;
}

inline double cpu_sig(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Single-token FP64 GDN decode step (s_dim == 128).
// Mutates `past` [conv_dim, 3] and `state` [v_heads, 128, 128] in place.
// Writes RMS-normed + sigmoid-gated final output into `out_final` [v_heads * 128].
void cpu_gdn_step(const float* qkv_gate_row, const float* beta_alpha_row, const float* conv_w,
                  const float* dt, const float* a_vec, const float* o_norm,
                  int v_heads, int k_heads, float eps,
                  std::vector<double>& past, std::vector<double>& state,
                  float* out_raw_qkv, float* out_qkv, float* out_alpha, float* out_beta,
                  float* out_final) {
    constexpr int DIM = 128;
    const int conv_dim = (2 * k_heads + v_heads) * DIM;
    const double q_scale = 1.0 / std::sqrt(128.0);

    std::vector<double> cur_qkv(size_t(conv_dim), 0.0);
    for (int c = 0; c < conv_dim; ++c) {
        const double xr = double(qkv_gate_row[c]);
        if (out_raw_qkv) out_raw_qkv[c] = float(xr);
        double* st = past.data() + size_t(c) * 3ULL;
        const double sum = st[0] * double(conv_w[size_t(c) * 4ULL + 0]) +
                           st[1] * double(conv_w[size_t(c) * 4ULL + 1]) +
                           st[2] * double(conv_w[size_t(c) * 4ULL + 2]) +
                           xr * double(conv_w[size_t(c) * 4ULL + 3]);
        st[0] = st[1];
        st[1] = st[2];
        st[2] = xr;
        cur_qkv[size_t(c)] = sum * cpu_sig(sum);
    }

    for (int hk = 0; hk < k_heads; ++hk) {
        double qss = 0.0, kss = 0.0;
        const size_t q_off = size_t(hk) * DIM;
        const size_t k_off = size_t(k_heads + hk) * DIM;
        for (int d = 0; d < DIM; ++d) {
            qss += cur_qkv[q_off + size_t(d)] * cur_qkv[q_off + size_t(d)];
            kss += cur_qkv[k_off + size_t(d)] * cur_qkv[k_off + size_t(d)];
        }
        const double q_inv = (1.0 / std::sqrt(qss + double(eps))) * q_scale;
        const double k_inv = 1.0 / std::sqrt(kss + double(eps));
        for (int d = 0; d < DIM; ++d) {
            cur_qkv[q_off + size_t(d)] *= q_inv;
            cur_qkv[k_off + size_t(d)] *= k_inv;
        }
    }
    if (out_qkv) {
        for (int c = 0; c < conv_dim; ++c) out_qkv[c] = float(cur_qkv[size_t(c)]);
    }

    for (int h = 0; h < v_heads; ++h) {
        const int hk = h % k_heads;
        const double raw_b = double(beta_alpha_row[h]);
        const double raw_a = double(beta_alpha_row[v_heads + h]);
        const double g = raw_a + double(dt[h]);
        const double sp = (g > 20.0) ? g : std::log(1.0 + std::exp(g));
        const double dc = std::exp(sp * double(a_vec[h]));
        const double sh = cpu_sig(raw_b);
        if (out_alpha) out_alpha[h] = float(dc);
        if (out_beta) out_beta[h] = float(sh);

        const double* q = cur_qkv.data() + size_t(hk) * DIM;
        const double* kk = cur_qkv.data() + size_t(k_heads + hk) * DIM;
        const double* vv = cur_qkv.data() + size_t(2 * k_heads + h) * DIM;

        double o_head[DIM]{};
        double os = 0.0;
        for (int j = 0; j < DIM; ++j) {
            double* col = state.data() + (size_t(h) * DIM + size_t(j)) * DIM;
            double sk = 0.0;
            for (int d = 0; d < DIM; ++d) sk += (dc * col[d]) * kk[d];
            const double delta = (vv[j] - sk) * sh;
            double o = 0.0;
            for (int d = 0; d < DIM; ++d) {
                col[d] = dc * col[d] + kk[d] * delta;
                o += col[d] * q[d];
            }
            o_head[j] = o;
            os += o * o;
        }
        if (out_final) {
            const double inv_rms = 1.0 / std::sqrt(os / 128.0 + double(eps));
            for (int j = 0; j < DIM; ++j) {
                const double z = double(qkv_gate_row[size_t(conv_dim) + size_t(h) * DIM + size_t(j)]);
                out_final[size_t(h) * DIM + size_t(j)] = float(o_head[j] * inv_rms * double(o_norm[j]) * cpu_sig(z));
            }
        }
    }
}

void cpu_imrope_pool(const std::vector<const float*>& members, const float* w_k_norm,
                     int idx_dim, int n_rot, float theta_scale, int64_t turn_first, float eps,
                     float* dst) {
    const int n_mem = int(members.size());
    std::vector<double> m(size_t(idx_dim), 0.0);
    double ss = 0.0;
    for (int d = 0; d < idx_dim; ++d) {
        double sum = 0.0;
        for (int k = 0; k < n_mem; ++k) sum += double(members[size_t(k)][d]);
        m[size_t(d)] = sum / double(n_mem);
        ss += m[size_t(d)] * m[size_t(d)];
    }
    const double inv = 1.0 / std::sqrt(ss / double(idx_dim) + double(eps));
    std::vector<double> sv(size_t(idx_dim), 0.0);
    for (int d = 0; d < idx_dim; ++d) sv[size_t(d)] = m[size_t(d)] * inv * double(w_k_norm[d]);
    const int half_rot = n_rot / 2;
    for (int d = 0; d < half_rot; ++d) {
        const double theta = double(turn_first) * std::pow(double(theta_scale), double(d));
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        const double x0 = sv[size_t(d)];
        const double x1 = sv[size_t(d + half_rot)];
        dst[d] = float(x0 * c - x1 * s);
        dst[d + half_rot] = float(x0 * s + x1 * c);
    }
    for (int d = n_rot; d < idx_dim; ++d) dst[d] = float(sv[size_t(d)]);
}

// ============================================================================
// Test 1: Generic Metal GDN RO multi-seq mini-tree parity + Q8_1 + commit
// ============================================================================
int test1_gdn_ro_seqs_tree(g::Stream s) {
    int bad = 0;
    constexpr int s_dim = 128;
    constexpr int v_heads = 8;
    constexpr int k_heads = 4;
    constexpr int conv_dim = (2 * k_heads + v_heads) * s_dim;
    constexpr int d_inner = v_heads * s_dim;
    constexpr float eps = 1e-6f;
    const size_t past_e = size_t(conv_dim) * 3ULL;
    const size_t state_e = size_t(v_heads) * 128ULL * 128ULL;
    const size_t q8_row_b = size_t(d_inner / 32) * 36ULL;

    const auto trees = make_mixed_4seq_trees();
    constexpr int n_seqs = 4;
    int total_rows = 0;
    p::Q4GdnRoSeqsTree segs{};
    segs.base.n = n_seqs;
    for (int si = 0; si < n_seqs; ++si) {
        bad += verify_tree_spec(trees[size_t(si)], 6, 2, "test1_tree");
        segs.base.first[si] = total_rows;
        segs.base.rows[si] = int(trees[size_t(si)].n);
        segs.tree_idx[si] = si;
        total_rows += segs.base.rows[si];
    }

    std::mt19937 rng(20261693);
    auto h_qg = rand_vec(size_t(total_rows) * size_t(conv_dim + d_inner), rng, -0.5f, 0.5f);
    auto h_ba = rand_vec(size_t(total_rows) * size_t(2 * v_heads), rng, -0.5f, 0.5f);
    auto h_cw = rand_vec(size_t(conv_dim) * 4ULL, rng, -0.35f, 0.35f);
    auto h_dt = rand_vec(v_heads, rng, -0.2f, 0.2f);
    auto h_av = rand_vec(v_heads, rng, -0.8f, -0.1f);
    auto h_on = rand_vec(s_dim, rng, 0.5f, 1.5f);

    std::vector<std::vector<float>> h_pasts(n_seqs), h_states(n_seqs);
    std::vector<std::unique_ptr<Buffer>> d_pasts, d_states;
    for (int si = 0; si < n_seqs; ++si) {
        h_pasts[size_t(si)] = rand_vec(past_e, rng, -0.4f, 0.4f);
        h_states[size_t(si)] = rand_vec(state_e, rng, -0.15f, 0.15f);
        d_pasts.push_back(std::make_unique<Buffer>(h_pasts[size_t(si)]));
        d_states.push_back(std::make_unique<Buffer>(h_states[size_t(si)]));
        segs.base.past[si] = d_pasts.back()->as();
        segs.base.state[si] = d_states.back()->as();
    }

    Buffer d_qg(h_qg), d_ba(h_ba), d_cw(h_cw), d_dt(h_dt), d_av(h_av), d_on(h_on);
    Buffer d_trees(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
    d_trees.put(trees.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));
    segs.d_trees = d_trees.as<p::PolyTreeSpec>();

    // FP64 CPU reference: walk root->node ancestor path for every node of every tree.
    std::vector<float> ref_raw(size_t(total_rows) * conv_dim, 0.0f);
    std::vector<float> ref_qkv(size_t(total_rows) * conv_dim, 0.0f);
    std::vector<float> ref_al(size_t(total_rows) * v_heads, 0.0f);
    std::vector<float> ref_be(size_t(total_rows) * v_heads, 0.0f);
    std::vector<float> ref_out(size_t(total_rows) * d_inner, 0.0f);
    const std::vector<int> commit_paths[n_seqs] = {{0, 1, 2}, {0, 4}, {0, 1, 4}, {0, 4, 5}};
    std::vector<std::vector<float>> ref_commit_past(n_seqs), ref_commit_state(n_seqs);

    for (int si = 0; si < n_seqs; ++si) {
        const auto& ts = trees[size_t(si)];
        const int f = segs.base.first[si];
        for (int u = 0; u < int(ts.n); ++u) {
            std::vector<double> cp(past_e), cs(state_e);
            for (size_t i = 0; i < past_e; ++i) cp[i] = double(h_pasts[size_t(si)][i]);
            for (size_t i = 0; i < state_e; ++i) cs[i] = double(h_states[size_t(si)][i]);
            const int dep = int(ts.depth[u]);
            for (int d = 0; d <= dep; ++d) {
                const int node = int(ts.anc[u][d]);
                const int r = f + node;
                const bool is_cur = (d == dep);
                cpu_gdn_step(h_qg.data() + size_t(r) * (conv_dim + d_inner),
                             h_ba.data() + size_t(r) * (2 * v_heads),
                             h_cw.data(), h_dt.data(), h_av.data(), h_on.data(),
                             v_heads, k_heads, eps, cp, cs,
                             is_cur ? (ref_raw.data() + size_t(r) * conv_dim) : nullptr,
                             is_cur ? (ref_qkv.data() + size_t(r) * conv_dim) : nullptr,
                             is_cur ? (ref_al.data() + size_t(r) * v_heads) : nullptr,
                             is_cur ? (ref_be.data() + size_t(r) * v_heads) : nullptr,
                             is_cur ? (ref_out.data() + size_t(r) * d_inner) : nullptr);
            }
            if (u == commit_paths[si].back()) {
                ref_commit_past[size_t(si)].resize(past_e);
                ref_commit_state[size_t(si)].resize(state_e);
                for (size_t i = 0; i < past_e; ++i) ref_commit_past[size_t(si)][i] = float(cp[i]);
                for (size_t i = 0; i < state_e; ++i) ref_commit_state[size_t(si)][i] = float(cs[i]);
            }
        }
    }

    Buffer d_raw(size_t(total_rows) * conv_dim * 4ULL);
    Buffer d_qkv(size_t(total_rows) * conv_dim * 4ULL);
    Buffer d_al(size_t(total_rows) * v_heads * 4ULL);
    Buffer d_be(size_t(total_rows) * v_heads * 4ULL);
    Buffer d_out(size_t(total_rows) * d_inner * 4ULL);
    Buffer d_xq(size_t(total_rows) * q8_row_b);
    Buffer d_xq_ref(size_t(total_rows) * q8_row_b);

    for (bool with_xq : {false, true}) {
        ck(g::memset_async(d_out.ptr, 0, size_t(total_rows) * d_inner * 4ULL, s));
        ck(g::memset_async(d_xq.ptr, 0, size_t(total_rows) * q8_row_b, s));
        p::q4_gdn_decode_fused_ro_seqs_tree(
            d_qg.as(), d_ba.as(), d_cw.as(), segs,
            d_raw.as(), d_qkv.as(), d_al.as(), d_be.as(),
            d_dt.as(), d_av.as(), d_on.as(),
            d_out.as(), with_xq ? d_xq.ptr : nullptr,
            s_dim, v_heads, k_heads, total_rows, eps, s);
        if (with_xq) {
            strata::kernels::native_quantize_q8_1(d_out.as(), d_xq_ref.ptr, d_inner, total_rows, s);
        }
        ck(g::stream_synchronize(s));

        const auto st_raw = check_f32(d_raw.read(ref_raw.size()), ref_raw, 1e-6f);
        const auto st_qkv = check_f32(d_qkv.read(ref_qkv.size()), ref_qkv, 1e-5f);
        const auto st_al = check_f32(d_al.read(ref_al.size()), ref_al, 1e-5f);
        const auto st_be = check_f32(d_be.read(ref_be.size()), ref_be, 1e-5f);
        const auto st_out = check_f32(d_out.read(ref_out.size()), ref_out, 5e-4f);
        bool xq_ok = true;
        if (with_xq) {
            const auto gx = d_xq.read<uint8_t>(size_t(total_rows) * q8_row_b);
            const auto rx = d_xq_ref.read<uint8_t>(size_t(total_rows) * q8_row_b);
            xq_ok = (gx == rx);
        }
        bool ro_ok = true;
        for (int si = 0; si < n_seqs; ++si) {
            if (std::memcmp(d_pasts[size_t(si)]->read(past_e).data(), h_pasts[size_t(si)].data(), past_e * 4ULL) != 0 ||
                std::memcmp(d_states[size_t(si)]->read(state_e).data(), h_states[size_t(si)].data(), state_e * 4ULL) != 0) {
                ro_ok = false;
            }
        }
        if (!st_raw.ok || !st_qkv.ok || !st_al.ok || !st_be.ok || !st_out.ok || !xq_ok || !ro_ok) {
            std::printf("FAIL Test 1 (with_xq=%d): raw=%g qkv=%g al=%g be=%g out=%g xq_ok=%d ro_ok=%d\n",
                        int(with_xq), st_raw.rel_err, st_qkv.rel_err, st_al.rel_err, st_be.rel_err,
                        st_out.rel_err, int(xq_ok), int(ro_ok));
            ++bad;
        } else {
            std::printf("  Test 1 GDN RO seqs_tree (4 seqs, 21 rows, with_xq=%d): out_rel=%g qkv_rel=%g xq=%d ro=1 (OK)\n",
                        int(with_xq), st_out.rel_err, st_qkv.rel_err, int(xq_ok));
        }
    }

    // Commit round-trip along alternate branches using stashed ro_raw/ro_qkv/ro_alpha/ro_beta.
    std::vector<p::Q4GdnRoCommitPathItem> citems(n_seqs);
    for (int si = 0; si < n_seqs; ++si) {
        const int f = segs.base.first[si];
        citems[size_t(si)] = {
            d_pasts[size_t(si)]->as(), d_states[size_t(si)]->as(),
            d_raw.as() + size_t(f) * conv_dim, d_qkv.as() + size_t(f) * conv_dim,
            d_al.as() + size_t(f) * v_heads, d_be.as() + size_t(f) * v_heads,
            pack_path8(commit_paths[si]), int32_t(commit_paths[si].size()), 0
        };
    }
    p::q4_gdn_commit_all_layers_seqs_path(citems.data(), n_seqs, s_dim, v_heads, k_heads, s);
    ck(g::stream_synchronize(s));
    for (int si = 0; si < n_seqs; ++si) {
        const auto sp = check_f32(d_pasts[size_t(si)]->read(past_e), ref_commit_past[size_t(si)], 1e-6f);
        const auto ss = check_f32(d_states[size_t(si)]->read(state_e), ref_commit_state[size_t(si)], 5e-4f);
        if (!sp.ok || !ss.ok) {
            std::printf("FAIL Test 1 commit round-trip seq=%d: past_rel=%g state_rel=%g\n",
                        si, sp.rel_err, ss.rel_err);
            ++bad;
        }
    }

    std::printf("[Test 1] Generic Metal GDN RO multi-seq mini-tree: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Test 2: PLE multi-seq mini-tree parity (conv_k=4, dil=3, hlen=9)
// ============================================================================
int test2_ple_seqs_tree(g::Stream s) {
    int bad = 0;
    constexpr int channels = 512;
    constexpr int conv_k = 4;
    constexpr int dil = 3;
    constexpr int hlen = (conv_k - 1) * dil;  // 9
    constexpr int n_seqs = 4;

    const std::vector<p::PolyTreeSpec> trees = {
        make_tree({-1, 0, 1, 2}),
        make_tree({-1, 0, 1, 2, 0}),
        make_tree({-1, 0, 1, 2, 1, 0}),
        make_tree({-1, 0, 1, 2, 3, 0}),
    };
    int total_rows = 0;
    p::Q4PleRoSeqsTree segs{};
    segs.base.n = n_seqs;
    std::mt19937 rng(20261694);
    const size_t hist_elems = size_t(channels) * size_t(hlen);
    std::vector<std::vector<float>> h_hists(n_seqs);
    std::vector<std::unique_ptr<Buffer>> d_hists;
    for (int si = 0; si < n_seqs; ++si) {
        bad += verify_tree_spec(trees[size_t(si)], 6, 2, "test2_tree");
        segs.base.first[si] = total_rows;
        segs.base.rows[si] = int(trees[size_t(si)].n);
        segs.tree_idx[si] = si;
        total_rows += segs.base.rows[si];
        h_hists[size_t(si)] = rand_vec(hist_elems, rng, -0.7f, 0.7f);
        d_hists.push_back(std::make_unique<Buffer>(h_hists[size_t(si)]));
        segs.base.hist[si] = d_hists.back()->as();
    }

    const size_t row_elems = size_t(total_rows) * size_t(channels);
    auto h_cin = rand_vec(row_elems, rng, -0.8f, 0.8f);
    auto h_gat = rand_vec(row_elems, rng, -0.6f, 0.6f);
    auto h_wc = rand_vec(size_t(channels) * size_t(conv_k), rng, -0.4f, 0.4f);
    auto h_hid0 = rand_vec(row_elems, rng, -0.5f, 0.5f);

    Buffer d_cin(h_cin), d_gat(h_gat), d_wc(h_wc), d_hid(h_hid0);
    Buffer d_ro(row_elems * 4ULL);
    ck(g::memset_async(d_ro.ptr, 0xFF, row_elems * 4ULL, s));
    Buffer d_trees(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
    d_trees.put(trees.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));
    segs.d_trees = d_trees.as<p::PolyTreeSpec>();

    p::q4_ple_conv_res_ro_seqs_tree(d_cin.as(), d_gat.as(), d_wc.as(), segs,
                                    d_ro.as(), d_hid.as(), channels, conv_k, dil, total_rows, s);
    ck(g::stream_synchronize(s));

    auto got_ro = d_ro.read(row_elems);
    auto got_hid = d_hid.read(row_elems);

    auto ref_hid = h_hid0;
    for (int si = 0; si < n_seqs; ++si) {
        const auto& ts = trees[size_t(si)];
        const int f = segs.base.first[si];
        const int srows = segs.base.rows[si];
        for (int t_loc = 0; t_loc < srows; ++t_loc) {
            const int dep = int(ts.depth[t_loc]);
            const int r = f + t_loc;
            for (int c = 0; c < channels; ++c) {
                double sum = 0.0;
                for (int k = 0; k < conv_k - 1; ++k) {
                    const int lag = (conv_k - 1 - k) * dil;
                    const double tap = (dep >= lag)
                        ? double(h_cin[size_t(f + int(ts.anc[t_loc][dep - lag])) * channels + size_t(c)])
                        : double(h_hists[size_t(si)][size_t(c) * hlen + size_t(hlen + dep - lag)]);
                    sum += tap * double(h_wc[size_t(c) * conv_k + size_t(k)]);
                }
                sum += double(h_cin[size_t(r) * channels + size_t(c)]) * double(h_wc[size_t(c) * conv_k + size_t(conv_k - 1)]);
                const double act = sum * cpu_sig(sum);
                ref_hid[size_t(r) * channels + size_t(c)] =
                    float(double(h_hid0[size_t(r) * channels + size_t(c)]) +
                          double(h_gat[size_t(r) * channels + size_t(c)]) + act);
            }
        }
    }

    const bool ro_eq = (std::memcmp(got_ro.data(), h_cin.data(), row_elems * 4ULL) == 0);
    const auto st_hid = check_f32(got_hid, ref_hid, 1e-5f);
    bool hist_ok = true;
    for (int si = 0; si < n_seqs; ++si) {
        auto ha = d_hists[size_t(si)]->read(hist_elems);
        if (std::memcmp(ha.data(), h_hists[size_t(si)].data(), hist_elems * 4ULL) != 0) {
            hist_ok = false;
            break;
        }
    }

    if (!ro_eq || !st_hid.ok || !hist_ok) {
        std::printf("FAIL Test 2: ro_eq=%d hid_rel=%g hid_abs=%g hist_intact=%d\n",
                    int(ro_eq), st_hid.rel_err, st_hid.max_abs, int(hist_ok));
        ++bad;
    } else {
        std::printf("  Test 2 PLE seqs_tree (4 seqs, 21 rows, conv_k=4 dil=3): hid_rel=%g ro=0-bit hist_intact=1 (OK)\n",
                    st_hid.rel_err);
    }

    std::printf("[Test 2] PLE multi-seq mini-tree: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Test 3: QSA multi-seq mini-tree (dense FP16 + sparse Q8_0 KV_COW + boundary)
// ============================================================================
int test3_qsa_seqs_tree_dense_and_sparse(g::Stream s) {
    int bad = 0;
    OptimizeGuard opt_guard(false);

    constexpr int n_seqs = 4;
    constexpr int dim = 256;
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int G = n_head / n_kv;
    const float attn_scale = 1.0f / std::sqrt(float(dim));

    const auto trees = make_mixed_4seq_trees();
    int first[n_seqs]{};
    int rows[n_seqs]{};
    int total_rows = 0;
    for (int si = 0; si < n_seqs; ++si) {
        first[si] = total_rows;
        rows[si] = int(trees[size_t(si)].n);
        total_rows += rows[si];
    }
    Buffer d_trees(size_t(n_seqs) * sizeof(p::PolyTreeSpec));
    d_trees.put(trees.data(), size_t(n_seqs) * sizeof(p::PolyTreeSpec));

    std::mt19937 rng(20261695);
    auto h_q = rand_vec(size_t(total_rows) * size_t(n_head) * size_t(dim), rng, -0.4f, 0.4f);
    Buffer d_q(h_q);
    Buffer d_out(size_t(total_rows) * size_t(n_head) * size_t(dim) * 4ULL);

    // ---- 3a) Dense FP16 (pos0 = 2, 5, 0, 7) ----
    {
        constexpr int sel_cap = 32;
        const int64_t pos0[n_seqs] = {2, 5, 0, 7};
        std::vector<long long> h_at_3a(size_t(total_rows) * 2ULL, 0);
        p::Q4TreeSeqsDesc desc{};
        desc.n_seqs = n_seqs;
        desc.d_trees = d_trees.as<p::PolyTreeSpec>();
        for (int si = 0; si < n_seqs; ++si) {
            desc.first[si] = first[si];
            desc.rows[si] = rows[si];
            desc.tree_idx[si] = si;
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                const int dep = int(trees[size_t(si)].depth[u]);
                h_at_3a[size_t(2 * r + 0)] = pos0[si] + dep;
                h_at_3a[size_t(2 * r + 1)] = pos0[si] + 11 + dep;
            }
        }
        Buffer d_at_3a(size_t(total_rows) * 16ULL);
        d_at_3a.put(h_at_3a.data(), size_t(total_rows) * 16ULL);
        desc.at = d_at_3a.as<long long>();
        Buffer d_sel_ids(size_t(total_rows) * size_t(sel_cap) * 4ULL);
        Buffer d_sel_cnt(size_t(total_rows) * 4ULL);
        ck(g::memset_async(d_sel_ids.ptr, 0xFF, size_t(total_rows) * size_t(sel_cap) * 4ULL, s));
        ck(g::memset_async(d_sel_cnt.ptr, 0xFF, size_t(total_rows) * 4ULL, s));

        p::q4_tree_build_dense_sel_seqs(desc, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                                        total_rows, s);
        ck(g::stream_synchronize(s));

        auto got_cnt = d_sel_cnt.read<int32_t>(size_t(total_rows));
        auto got_ids = d_sel_ids.read<int32_t>(size_t(total_rows) * size_t(sel_cap));
        for (int si = 0; si < n_seqs; ++si) {
            const auto& ts = trees[size_t(si)];
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                const int dep = int(ts.depth[u]);
                const int exp_cnt = int(pos0[si]) + dep + 1;
                if (got_cnt[size_t(r)] != exp_cnt) {
                    std::printf("FAIL Test 3a dense sel_count r=%d got=%d exp=%d\n", r, got_cnt[size_t(r)], exp_cnt);
                    ++bad;
                    continue;
                }
                const size_t base = size_t(r) * size_t(sel_cap);
                for (int j = 0; j < exp_cnt; ++j) {
                    const int exp_id = (j < int(pos0[si])) ? j : (int(pos0[si]) + int(ts.anc[u][j - int(pos0[si])]));
                    if (got_ids[base + size_t(j)] != exp_id || (j > 0 && got_ids[base + size_t(j - 1)] >= got_ids[base + size_t(j)])) {
                        std::printf("FAIL Test 3a dense sel_ids r=%d j=%d got=%d exp=%d\n",
                                    r, j, got_ids[base + size_t(j)], exp_id);
                        ++bad;
                        break;
                    }
                }
            }
        }

        // Dynamic-`at` graph replay verification.
        {
            g::Graph gr = nullptr;
            g::GraphExec ex = nullptr;
            ck(g::begin_capture(s));
            p::q4_tree_build_dense_sel_seqs(desc, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                                            total_rows, s);
            ck(g::end_capture(s, &gr));
            ck(g::graph_instantiate(&ex, gr));
            ck(g::graph_destroy(gr));

            for (int si = 0; si < n_seqs; ++si) {
                for (int u = 0; u < rows[si]; ++u) {
                    const int r = first[si] + u;
                    const int dep = int(trees[size_t(si)].depth[u]);
                    h_at_3a[size_t(2 * r + 0)] = pos0[si] + 4 + dep;
                    h_at_3a[size_t(2 * r + 1)] = pos0[si] + 15 + dep;
                }
            }
            d_at_3a.put(h_at_3a.data(), size_t(total_rows) * 16ULL);
            ck(g::memset_async(d_sel_ids.ptr, 0xFF, size_t(total_rows) * size_t(sel_cap) * 4ULL, s));
            ck(g::memset_async(d_sel_cnt.ptr, 0xFF, size_t(total_rows) * 4ULL, s));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            ck(g::graph_exec_destroy(ex));

            const auto dyn_cnt = d_sel_cnt.read<int32_t>(size_t(total_rows));
            const auto dyn_ids = d_sel_ids.read<int32_t>(size_t(total_rows) * size_t(sel_cap));
            for (int si = 0; si < n_seqs; ++si) {
                const auto& ts = trees[size_t(si)];
                const int p_dyn = int(pos0[si]) + 4;
                for (int u = 0; u < rows[si]; ++u) {
                    const int r = first[si] + u;
                    const int dep = int(ts.depth[u]);
                    const int exp_cnt = p_dyn + dep + 1;
                    if (dyn_cnt[size_t(r)] != exp_cnt) {
                        std::printf("FAIL Test 3a dynamic-at replay sel_count r=%d got=%d exp=%d\n",
                                    r, dyn_cnt[size_t(r)], exp_cnt);
                        ++bad;
                        continue;
                    }
                    const size_t base = size_t(r) * size_t(sel_cap);
                    for (int j = 0; j < exp_cnt; ++j) {
                        const int exp_id = (j < p_dyn) ? j : (p_dyn + int(ts.anc[u][j - p_dyn]));
                        if (dyn_ids[base + size_t(j)] != exp_id) {
                            std::printf("FAIL Test 3a dynamic-at replay sel_ids r=%d j=%d got=%d exp=%d\n",
                                        r, j, dyn_ids[base + size_t(j)], exp_id);
                            ++bad;
                            break;
                        }
                    }
                }
            }
            for (int si = 0; si < n_seqs; ++si) {
                for (int u = 0; u < rows[si]; ++u) {
                    const int r = first[si] + u;
                    const int dep = int(trees[size_t(si)].depth[u]);
                    h_at_3a[size_t(2 * r + 0)] = pos0[si] + dep;
                    h_at_3a[size_t(2 * r + 1)] = pos0[si] + 11 + dep;
                }
            }
            d_at_3a.put(h_at_3a.data(), size_t(total_rows) * 16ULL);
            p::q4_tree_build_dense_sel_seqs(desc, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
                                            total_rows, s);
            ck(g::stream_synchronize(s));
        }

        // FP16 KV per sequence + generic q4_attend_seqs_256_qsa_metal.
        std::vector<std::vector<uint16_t>> h_k16(n_seqs), h_v16(n_seqs);
        std::vector<std::unique_ptr<Buffer>> d_k16, d_v16;
        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = total_rows;
        kv_seqs.is_q8 = 0;
        for (int si = 0; si < n_seqs; ++si) {
            const size_t kv_rows = size_t(pos0[si] + rows[si]);
            const size_t kv_elems = kv_rows * size_t(n_kv * dim);
            auto kf = rand_vec(kv_elems, rng, -0.5f, 0.5f);
            auto vf = rand_vec(kv_elems, rng, -0.5f, 0.5f);
            h_k16[size_t(si)].resize(kv_elems);
            h_v16[size_t(si)].resize(kv_elems);
            for (size_t i = 0; i < kv_elems; ++i) {
                h_k16[size_t(si)][i] = ggml_fp32_to_fp16(kf[i]);
                h_v16[size_t(si)][i] = ggml_fp32_to_fp16(vf[i]);
            }
            d_k16.push_back(std::make_unique<Buffer>(kv_elems * 2ULL));
            d_v16.push_back(std::make_unique<Buffer>(kv_elems * 2ULL));
            d_k16.back()->put(h_k16[size_t(si)].data(), kv_elems * 2ULL);
            d_v16.back()->put(h_v16[size_t(si)].data(), kv_elems * 2ULL);
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                kv_seqs.k_data[r] = d_k16.back()->ptr;
                kv_seqs.v_data[r] = d_v16.back()->ptr;
            }
        }
        const bool ok_att = p::q4_attend_seqs_256_qsa_metal(
            d_q.as(), kv_seqs, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
            sel_cap, d_out.as(), nullptr, nullptr, n_head, n_kv, attn_scale, s);
        ck(g::stream_synchronize(s));
        if (!ok_att) {
            std::printf("FAIL Test 3a: q4_attend_seqs_256_qsa_metal returned false\n");
            ++bad;
        } else {
            auto got_out = d_out.read(size_t(total_rows) * size_t(n_head * dim));
            float max_err = 0.0f;
            for (int si = 0; si < n_seqs; ++si) {
                for (int u = 0; u < rows[si]; ++u) {
                    const int r = first[si] + u;
                    const int cnt = got_cnt[size_t(r)];
                    for (int h = 0; h < n_head; ++h) {
                        const int kvh = h / G;
                        const float* qh = h_q.data() + (size_t(r) * n_head + size_t(h)) * dim;
                        std::vector<double> sc(static_cast<size_t>(cnt));
                        double mx = -1e300;
                        for (int j = 0; j < cnt; ++j) {
                            const int cid = got_ids[size_t(r) * sel_cap + size_t(j)];
                            const uint16_t* kh = h_k16[size_t(si)].data() + (size_t(cid) * n_kv + size_t(kvh)) * dim;
                            double dot = 0.0;
                            for (int dd = 0; dd < dim; ++dd) dot += double(qh[dd]) * double(ggml_fp16_to_fp32(kh[dd]));
                            sc[size_t(j)] = dot * double(attn_scale);
                            mx = std::max(mx, sc[size_t(j)]);
                        }
                        double l = 0.0;
                        double acc[dim]{};
                        for (int j = 0; j < cnt; ++j) {
                            const double w = std::exp(sc[size_t(j)] - mx);
                            l += w;
                            const int cid = got_ids[size_t(r) * sel_cap + size_t(j)];
                            const uint16_t* vh = h_v16[size_t(si)].data() + (size_t(cid) * n_kv + size_t(kvh)) * dim;
                            for (int dd = 0; dd < dim; ++dd) acc[dd] += w * double(ggml_fp16_to_fp32(vh[dd]));
                        }
                        for (int dd = 0; dd < dim; ++dd) {
                            const float ref = float(acc[dd] / l);
                            max_err = std::max(max_err, std::fabs(got_out[(size_t(r) * n_head + size_t(h)) * dim + size_t(dd)] - ref));
                        }
                    }
                }
            }
            if (!std::isfinite(max_err) || max_err > 1e-3f) {
                std::printf("FAIL Test 3a dense attend max_err=%g\n", max_err);
                ++bad;
            } else {
                std::printf("  Test 3a QSA dense FP16 (pos0={2,5,0,7}): max_err=%g (OK)\n", max_err);
            }
        }
    }

    // ---- 3b) Sparse Q8_0 + KV_COW (pfx_len=128, pfx_blocks=32) + idx_block=4 boundary crossing ----
    {
        constexpr int idx_dim = 128;
        constexpr int idx_heads = 16;
        constexpr int idx_block = 4;
        constexpr int idx_ring = 128;   // Metal kIdxRawRing
        constexpr int n_rot = 64;
        constexpr int sections = 1;
        constexpr float theta_scale = 0.85f;
        constexpr float eps = 1e-6f;
        constexpr int pfx_len = 128;
        constexpr int pfx_blocks = pfx_len / idx_block;  // 32
        constexpr int top_blocks = 16;
        constexpr int sel_cap = 68;
        constexpr int max_blocks = 68;
        constexpr int score_stride = 68;
        constexpr int sfx_blocks = max_blocks - pfx_blocks;  // 36
        const int64_t pos0[n_seqs] = {254, 255, 256, 257};
        const int64_t turn0[n_seqs] = {270, 271, 272, 273};

        std::vector<long long> h_at(size_t(total_rows) * 2ULL, 0);
        p::Q4TreeSeqsDesc desc{};
        desc.n_seqs = n_seqs;
        desc.d_trees = d_trees.as<p::PolyTreeSpec>();
        for (int si = 0; si < n_seqs; ++si) {
            desc.first[si] = first[si];
            desc.rows[si] = rows[si];
            desc.tree_idx[si] = si;
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                const int dep = int(trees[size_t(si)].depth[u]);
                h_at[size_t(2 * r + 0)] = pos0[si] + dep;
                h_at[size_t(2 * r + 1)] = turn0[si] + dep;
            }
        }
        Buffer d_at(size_t(total_rows) * 16ULL);
        d_at.put(h_at.data(), size_t(total_rows) * 16ULL);
        desc.at = d_at.as<long long>();

        auto h_wnorm = rand_vec(idx_dim, rng, 0.7f, 1.3f);
        auto h_kraw = rand_vec(size_t(total_rows) * idx_dim, rng, -0.6f, 0.6f);
        auto h_pfx_pool = rand_vec(size_t(pfx_blocks) * idx_dim, rng, -0.5f, 0.5f);
        for (int b = 0; b < pfx_blocks; ++b) {
            const float amp = (b == 5) ? 2.0f : (0.25f + 0.02f * float(b));
            for (int d = 0; d < idx_dim; ++d) {
                h_pfx_pool[size_t(b) * idx_dim + size_t(d)] = amp * std::sin(float(b * 7 + d) * 0.31f);
            }
        }

        const bool f16_idx = idx_fp16_from_env();
        std::vector<std::vector<float>> h_rings(n_seqs), h_sfx_pools(n_seqs);
        std::vector<std::unique_ptr<Buffer>> d_rings, d_sfx_pools;
        const float* ring_ptrs[n_seqs]{};
        for (int si = 0; si < n_seqs; ++si) {
            h_rings[size_t(si)] = rand_vec(size_t(idx_ring) * idx_dim, rng, -0.6f, 0.6f);
            h_sfx_pools[size_t(si)].assign(size_t(sfx_blocks) * idx_dim, std::numeric_limits<float>::quiet_NaN());
            const int n_comm = int(pos0[si] / idx_block);
            for (int b = pfx_blocks; b < n_comm; ++b) {
                const float amp = (b == 40) ? 2.0f : (0.25f + 0.015f * float(b));
                for (int d = 0; d < idx_dim; ++d) {
                    h_sfx_pools[size_t(si)][size_t(b - pfx_blocks) * idx_dim + size_t(d)] =
                        amp * std::cos(float((si + 1) * 13 + b * 5 + d) * 0.29f);
                }
            }
            d_rings.push_back(std::make_unique<Buffer>(h_rings[size_t(si)]));
            d_sfx_pools.push_back(upload_idx_pool(h_sfx_pools[size_t(si)], f16_idx));
            ring_ptrs[si] = d_rings.back()->as();
        }

        std::vector<uint8_t> raw_pfx_pool;
        Buffer d_wnorm(h_wnorm), d_kraw(h_kraw);
        auto d_pfx_pool_ptr = upload_idx_pool(h_pfx_pool, f16_idx, &raw_pfx_pool);
        Buffer& d_pfx_pool = *d_pfx_pool_ptr;
        Buffer d_ro_kraw(size_t(total_rows) * idx_dim * 4ULL);
        Buffer d_spec_pool(size_t(total_rows) * idx_dim * 4ULL);
        ck(g::memset_async(d_ro_kraw.ptr, 0xFF, size_t(total_rows) * idx_dim * 4ULL, s));
        ck(g::memset_async(d_spec_pool.ptr, 0, size_t(total_rows) * idx_dim * 4ULL, s));

        p::q4_tree_idx_stash_pool_seqs(d_kraw.as(), d_wnorm.as(), ring_ptrs, d_ro_kraw.as(), d_spec_pool.as(),
                                       desc, idx_dim, idx_block, n_rot, theta_scale, sections,
                                       total_rows, eps, s);
        ck(g::stream_synchronize(s));

        auto got_ro = d_ro_kraw.read(size_t(total_rows) * idx_dim);
        auto got_spec = d_spec_pool.read(size_t(total_rows) * idx_dim);
        if (std::memcmp(got_ro.data(), h_kraw.data(), h_kraw.size() * 4ULL) != 0) {
            std::printf("FAIL Test 3b: ro_kraw_dst mismatch\n");
            ++bad;
        }
        for (int si = 0; si < n_seqs; ++si) {
            auto ra = d_rings[size_t(si)]->read(h_rings[size_t(si)].size());
            if (std::memcmp(ra.data(), h_rings[size_t(si)].data(), ra.size() * 4ULL) != 0) {
                std::printf("FAIL Test 3b: idx_raw_ring[%d] was mutated!\n", si);
                ++bad;
            }
        }
        std::vector<float> ref_spec(size_t(total_rows) * idx_dim, 0.0f);
        for (int si = 0; si < n_seqs; ++si) {
            const auto& ts = trees[size_t(si)];
            for (int u = 0; u < rows[si]; ++u) {
                const int dep = int(ts.depth[u]);
                const int64_t p_u = pos0[si] + dep;
                if (p_u < idx_block - 1 || (p_u % idx_block) != idx_block - 1) continue;
                std::vector<const float*> mem(static_cast<size_t>(idx_block));
                for (int k = 0; k < idx_block; ++k) {
                    const int64_t pk = p_u - (idx_block - 1 - k);
                    if (pk >= pos0[si]) {
                        mem[size_t(k)] = h_kraw.data() + size_t(first[si] + int(ts.anc[u][pk - pos0[si]])) * idx_dim;
                    } else {
                        mem[size_t(k)] = h_rings[size_t(si)].data() + size_t(pk & (idx_ring - 1)) * idx_dim;
                    }
                }
                const int64_t tf = turn0[si] + dep - (idx_block - 1);
                cpu_imrope_pool(mem, h_wnorm.data(), idx_dim, n_rot, theta_scale, tf, eps,
                                ref_spec.data() + size_t(first[si] + u) * idx_dim);
            }
        }
        const auto st_spec = check_f32(got_spec, ref_spec, 1e-5f);
        if (!st_spec.ok) {
            std::printf("FAIL Test 3b: spec_pool rel=%g abs=%g\n", st_spec.rel_err, st_spec.max_abs);
            ++bad;
        }
        {
            const float* sp2 = got_spec.data() + size_t(first[3] + 2) * idx_dim;
            const float* sp5 = got_spec.data() + size_t(first[3] + 5) * idx_dim;
            float diff = 0.0f;
            for (int d = 0; d < idx_dim; ++d) diff = std::max(diff, std::fabs(sp2[d] - sp5[d]));
            if (diff < 1e-3f) {
                std::printf("FAIL Test 3b: seq 3 diverging sibling spec_pool[2] vs [5] diff=%g\n", diff);
                ++bad;
            }
        }

        std::vector<float> h_iq(size_t(total_rows) * idx_heads * idx_dim, 0.0f);
        for (int si = 0; si < n_seqs; ++si) {
            const auto& ts = trees[size_t(si)];
            const int n_comm = int(pos0[si] / idx_block);
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                const int dep = int(ts.depth[u]);
                const int nv = int((pos0[si] + dep + 1) / idx_block);
                for (int h = 0; h < idx_heads; ++h) {
                    float* qh = h_iq.data() + (size_t(r) * idx_heads + size_t(h)) * idx_dim;
                    for (int d = 0; d < idx_dim; ++d) {
                        float v = 8.0f * h_pfx_pool[size_t(5) * idx_dim + size_t(d)] +
                                  10.0f * h_sfx_pools[size_t(si)][size_t(40 - pfx_blocks) * idx_dim + size_t(d)];
                        if (nv > n_comm) {
                            const int d_end = (n_comm + 1) * idx_block - 1 - int(pos0[si]);
                            const int v_node = int(ts.anc[u][d_end]);
                            v += 16.0f * ref_spec[size_t(first[si] + v_node) * idx_dim + size_t(d)];
                        }
                        qh[d] = v;
                    }
                }
            }
        }
        Buffer d_iq(h_iq);
        Buffer d_score(size_t(total_rows) * size_t(score_stride) * 4ULL);
        ck(g::memset_async(d_score.ptr, 0xFF, size_t(total_rows) * size_t(score_stride) * 4ULL, s));

        for (int si = 0; si < n_seqs; ++si) {
            p::QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx_pool.ptr;
            pfx.pfx_blocks = pfx_blocks;
            if (f16_idx) {
                p::q4_qsa_score_f16(d_iq.as() + size_t(first[si]) * idx_heads * idx_dim,
                                    d_sfx_pools[size_t(si)]->as<uint16_t>(),
                                    d_score.as() + size_t(first[si]) * size_t(score_stride),
                                    score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                    pos0[si], rows[si], s, d_at.as<long long>() + size_t(2 * first[si]),
                                    &pfx, /*uniform_committed=*/true);
            } else {
                p::q4_qsa_score(d_iq.as() + size_t(first[si]) * idx_heads * idx_dim,
                                d_sfx_pools[size_t(si)]->as<float>(),
                                d_score.as() + size_t(first[si]) * size_t(score_stride),
                                score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                pos0[si], rows[si], s, d_at.as<long long>() + size_t(2 * first[si]),
                                &pfx, /*uniform_committed=*/true);
            }
        }
        p::q4_tree_qsa_score_spec_seqs(d_iq.as(), d_spec_pool.as(), d_score.as(), desc,
                                       score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                                       total_rows, s);
        Buffer d_sel_ids(size_t(total_rows) * size_t(sel_cap) * 4ULL);
        Buffer d_sel_cnt(size_t(total_rows) * 4ULL);
        ck(g::memset_async(d_sel_ids.ptr, 0xFF, size_t(total_rows) * size_t(sel_cap) * 4ULL, s));
        ck(g::memset_async(d_sel_cnt.ptr, 0xFF, size_t(total_rows) * 4ULL, s));
        p::q4_qsa_topk_seqs_metal(d_score.as(), score_stride, d_sel_ids.as<int32_t>(), sel_cap,
                                  d_sel_cnt.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(),
                                  total_rows, s);
        p::q4_tree_remap_sel_ids_seqs(d_sel_ids.as<int32_t>(), d_sel_cnt.as<int32_t>(),
                                      desc, sel_cap, total_rows, s);
        ck(g::stream_synchronize(s));

        auto got_sc = d_score.read(size_t(total_rows) * size_t(score_stride));
        auto got_cnt = d_sel_cnt.read<int32_t>(size_t(total_rows));
        auto got_ids = d_sel_ids.read<int32_t>(size_t(total_rows) * size_t(sel_cap));
        const double inv_sqrt_d = 1.0 / std::sqrt(double(idx_dim));

        for (int si = 0; si < n_seqs; ++si) {
            const auto& ts = trees[size_t(si)];
            const int n_comm = int(pos0[si] / idx_block);
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                const int dep = int(ts.depth[u]);
                const int pos_u = int(pos0[si]) + dep;
                const int nv = (pos_u + 1) / idx_block;

                std::vector<std::pair<float, int>> blks;
                for (int b = 0; b < max_blocks; ++b) {
                    const float gv = got_sc[size_t(r) * score_stride + size_t(b)];
                    if (b >= nv) {
                        if (!(std::isinf(gv) && gv < 0.0f)) {
                            std::printf("FAIL Test 3b score r=%d b=%d expected -inf got %g\n", r, b, gv);
                            ++bad;
                        }
                        continue;
                    }
                    const float* kb = nullptr;
                    if (b < pfx_blocks) {
                        kb = h_pfx_pool.data() + size_t(b) * idx_dim;
                    } else if (b < n_comm) {
                        kb = h_sfx_pools[size_t(si)].data() + size_t(b - pfx_blocks) * idx_dim;
                    } else {
                        const int d_end = (b + 1) * idx_block - 1 - int(pos0[si]);
                        kb = ref_spec.data() + size_t(first[si] + int(ts.anc[u][d_end])) * idx_dim;
                    }
                    double tot = 0.0;
                    for (int h = 0; h < idx_heads; ++h) {
                        double dot = 0.0;
                        const float* qh = h_iq.data() + (size_t(r) * idx_heads + size_t(h)) * idx_dim;
                        for (int d = 0; d < idx_dim; ++d) dot += double(qh[d]) * double(kb[d]);
                        if (dot > 0.0) tot += dot;
                    }
                    const float rv = float(tot * inv_sqrt_d);
                    if (!std::isfinite(gv) || std::fabs(gv - rv) > 1e-4f * (1.0f + std::fabs(rv))) {
                        std::printf("FAIL Test 3b score r=%d b=%d got=%g ref=%g\n", r, b, gv, rv);
                        ++bad;
                    }
                    blks.push_back({rv, b});
                }

                std::sort(blks.begin(), blks.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                const int k_sel = std::min(top_blocks, int(blks.size()));
                std::vector<int> chosen_b;
                for (int i = 0; i < k_sel; ++i) chosen_b.push_back(blks[size_t(i)].second);
                std::sort(chosen_b.begin(), chosen_b.end());

                std::vector<int> exp_ids;
                for (int cb : chosen_b) {
                    for (int k = 0; k < idx_block; ++k) {
                        const int log_p = cb * idx_block + k;
                        exp_ids.push_back(log_p < int(pos0[si]) ? log_p : (int(pos0[si]) + int(ts.anc[u][log_p - int(pos0[si])])));
                    }
                }
                for (int log_p = nv * idx_block; log_p <= pos_u; ++log_p) {
                    exp_ids.push_back(log_p < int(pos0[si]) ? log_p : (int(pos0[si]) + int(ts.anc[u][log_p - int(pos0[si])])));
                }

                const int gcnt = got_cnt[size_t(r)];
                if (gcnt != int(exp_ids.size()) || gcnt > sel_cap) {
                    std::printf("FAIL Test 3b sel_count r=%d got=%d exp=%zu\n", r, gcnt, exp_ids.size());
                    ++bad;
                    continue;
                }
                const size_t base = size_t(r) * size_t(sel_cap);
                for (int j = 0; j < gcnt; ++j) {
                    const int phys = got_ids[base + size_t(j)];
                    if (phys != exp_ids[size_t(j)] || (j > 0 && got_ids[base + size_t(j - 1)] >= phys)) {
                        std::printf("FAIL Test 3b sel_ids r=%d j=%d got=%d exp=%d\n", r, j, phys, exp_ids[size_t(j)]);
                        ++bad;
                        break;
                    }
                    if (phys >= int(pos0[si])) {
                        const int node_u = phys - int(pos0[si]);
                        if (node_u < 0 || node_u >= rows[si] || ((ts.mask[u] >> node_u) & 1u) == 0u) {
                            std::printf("FAIL Test 3b non-ancestor phys=%d at r=%d\n", phys, r);
                            ++bad;
                            break;
                        }
                    }
                }
            }
        }

        // Verify KV_COW 2-segment Q8_0 attend parity via generic q4_attend_seqs_256_qsa_metal.
        constexpr int kv_stride = n_kv * dim;
        constexpr int sc_stride = kv_stride / 32;
        auto fill_q8 = [&](int n_rows, std::vector<int8_t>& codes, std::vector<uint16_t>& scales) {
            codes.resize(size_t(n_rows) * kv_stride);
            scales.resize(size_t(n_rows) * sc_stride);
            for (int r = 0; r < n_rows; ++r) {
                for (int blk = 0; blk < sc_stride; ++blk) {
                    const float sc = 0.01f + 0.002f * float((r + blk) & 7);
                    scales[size_t(r) * sc_stride + size_t(blk)] = ggml_fp32_to_fp16(sc);
                    for (int i = 0; i < 32; ++i) {
                        const int v = int(((r * 31 + blk * 17 + i * 13) % 121)) - 60;
                        codes[size_t(r) * kv_stride + size_t(blk) * 32 + size_t(i)] = int8_t(v);
                    }
                }
            }
        };
        std::vector<int8_t> h_pkc, h_pvc;
        std::vector<uint16_t> h_pks, h_pvs;
        fill_q8(pfx_len, h_pkc, h_pks);
        fill_q8(pfx_len, h_pvc, h_pvs);
        Buffer d_pkc(h_pkc.size()), d_pvc(h_pvc.size()), d_pks(h_pks.size() * 2ULL), d_pvs(h_pvs.size() * 2ULL);
        d_pkc.put(h_pkc.data(), h_pkc.size());
        d_pvc.put(h_pvc.data(), h_pvc.size());
        d_pks.put(h_pks.data(), h_pks.size() * 2ULL);
        d_pvs.put(h_pvs.data(), h_pvs.size() * 2ULL);

        std::vector<std::vector<int8_t>> h_skc(n_seqs), h_svc(n_seqs);
        std::vector<std::vector<uint16_t>> h_sks(n_seqs), h_svs(n_seqs);
        std::vector<std::unique_ptr<Buffer>> d_skc, d_svc, d_sks, d_svs;
        p::Q4MetalKvSeqs kv_seqs{};
        kv_seqs.n_rows = total_rows;
        kv_seqs.is_q8 = 1;
        for (int si = 0; si < n_seqs; ++si) {
            const int sfx_rows = int(pos0[si]) + rows[si] - pfx_len;
            fill_q8(sfx_rows, h_skc[size_t(si)], h_sks[size_t(si)]);
            fill_q8(sfx_rows, h_svc[size_t(si)], h_svs[size_t(si)]);
            d_skc.push_back(std::make_unique<Buffer>(h_skc[size_t(si)].size()));
            d_svc.push_back(std::make_unique<Buffer>(h_svc[size_t(si)].size()));
            d_sks.push_back(std::make_unique<Buffer>(h_sks[size_t(si)].size() * 2ULL));
            d_svs.push_back(std::make_unique<Buffer>(h_svs[size_t(si)].size() * 2ULL));
            d_skc.back()->put(h_skc[size_t(si)].data(), h_skc[size_t(si)].size());
            d_svc.back()->put(h_svc[size_t(si)].data(), h_svc[size_t(si)].size());
            d_sks.back()->put(h_sks[size_t(si)].data(), h_sks[size_t(si)].size() * 2ULL);
            d_svs.back()->put(h_svs[size_t(si)].data(), h_svs[size_t(si)].size() * 2ULL);
            for (int u = 0; u < rows[si]; ++u) {
                const int r = first[si] + u;
                kv_seqs.k_data[r] = d_skc.back()->ptr;
                kv_seqs.k_scales[r] = d_sks.back()->ptr;
                kv_seqs.v_data[r] = d_svc.back()->ptr;
                kv_seqs.v_scales[r] = d_svs.back()->ptr;
                kv_seqs.pfx_k_data[r] = d_pkc.ptr;
                kv_seqs.pfx_k_scales[r] = d_pks.ptr;
                kv_seqs.pfx_v_data[r] = d_pvc.ptr;
                kv_seqs.pfx_v_scales[r] = d_pvs.ptr;
                kv_seqs.pfx_len[r] = pfx_len;
            }
        }

        const bool ok_att = p::q4_attend_seqs_256_qsa_metal(
            d_q.as(), kv_seqs, d_sel_ids.as<int32_t>(), sel_cap, d_sel_cnt.as<int32_t>(),
            sel_cap, d_out.as(), nullptr, nullptr, n_head, n_kv, attn_scale, s);
        ck(g::stream_synchronize(s));
        if (!ok_att) {
            std::printf("FAIL Test 3b: q4_attend_seqs_256_qsa_metal (Q8_0 KV_COW) returned false\n");
            ++bad;
        } else {
            auto got_out = d_out.read(size_t(total_rows) * size_t(n_head * dim));
            float max_err = 0.0f;
            for (int si = 0; si < n_seqs; ++si) {
                auto q8_val = [&](bool is_k, int cid, int kvh, int dd) -> double {
                    const bool in_pfx = (cid < pfx_len);
                    const int row = in_pfx ? cid : (cid - pfx_len);
                    const int8_t* codes = is_k ? (in_pfx ? h_pkc.data() : h_skc[size_t(si)].data())
                                               : (in_pfx ? h_pvc.data() : h_svc[size_t(si)].data());
                    const uint16_t* scs = is_k ? (in_pfx ? h_pks.data() : h_sks[size_t(si)].data())
                                               : (in_pfx ? h_pvs.data() : h_svs[size_t(si)].data());
                    const int col = kvh * dim + dd;
                    return double(codes[size_t(row) * kv_stride + size_t(col)]) *
                           double(ggml_fp16_to_fp32(scs[size_t(row) * sc_stride + size_t(col >> 5)]));
                };
                for (int u = 0; u < rows[si]; ++u) {
                    const int r = first[si] + u;
                    const int cnt = got_cnt[size_t(r)];
                    for (int h = 0; h < n_head; ++h) {
                        const int kvh = h / G;
                        const float* qh = h_q.data() + (size_t(r) * n_head + size_t(h)) * dim;
                        std::vector<double> sc(static_cast<size_t>(cnt));
                        double mx = -1e300;
                        for (int j = 0; j < cnt; ++j) {
                            const int cid = got_ids[size_t(r) * sel_cap + size_t(j)];
                            double dot = 0.0;
                            for (int dd = 0; dd < dim; ++dd) dot += double(qh[dd]) * q8_val(true, cid, kvh, dd);
                            sc[size_t(j)] = dot * double(attn_scale);
                            mx = std::max(mx, sc[size_t(j)]);
                        }
                        double l = 0.0;
                        double acc[dim]{};
                        for (int j = 0; j < cnt; ++j) {
                            const double w = std::exp(sc[size_t(j)] - mx);
                            l += w;
                            const int cid = got_ids[size_t(r) * sel_cap + size_t(j)];
                            for (int dd = 0; dd < dim; ++dd) acc[dd] += w * q8_val(false, cid, kvh, dd);
                        }
                        for (int dd = 0; dd < dim; ++dd) {
                            const float ref = float(acc[dd] / l);
                            max_err = std::max(max_err, std::fabs(got_out[(size_t(r) * n_head + size_t(h)) * dim + size_t(dd)] - ref));
                        }
                    }
                }
            }
            const bool pfx_ok =
                (std::memcmp(d_pfx_pool.read<uint8_t>(raw_pfx_pool.size()).data(), raw_pfx_pool.data(), raw_pfx_pool.size()) == 0) &&
                (std::memcmp(d_pkc.read<int8_t>(h_pkc.size()).data(), h_pkc.data(), h_pkc.size()) == 0) &&
                (std::memcmp(d_pvc.read<int8_t>(h_pvc.size()).data(), h_pvc.data(), h_pvc.size()) == 0) &&
                (std::memcmp(d_pks.read<uint16_t>(h_pks.size()).data(), h_pks.data(), h_pks.size() * 2ULL) == 0) &&
                (std::memcmp(d_pvs.read<uint16_t>(h_pvs.size()).data(), h_pvs.data(), h_pvs.size() * 2ULL) == 0);
            if (!std::isfinite(max_err) || max_err > 1e-3f || !pfx_ok) {
                std::printf("FAIL Test 3b sparse Q8_0 KV_COW attend: max_err=%g pfx_ok=%d\n", max_err, int(pfx_ok));
                ++bad;
            } else {
                std::printf("  Test 3b QSA sparse Q8_0 KV_COW (%s, pos0={254..257}, pfx=128/32b): max_err=%g pfx_intact=1 (OK)\n",
                            f16_idx ? "f16idx" : "f32idx", max_err);
            }
        }
    }

    std::printf("[Test 3] QSA multi-seq mini-tree (dense + sparse KV_COW): %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Test 3d: q4_kv_store_seqs_metal physical u_local slots + KV_COW prefix guard
// ============================================================================
int test3d_kv_store_seqs_tree(g::Stream s) {
    int bad = 0;
    constexpr int n_seqs = 4;
    constexpr int n_kv = 2;
    constexpr int head_dim = 256;
    constexpr int kv_elems = n_kv * head_dim;
    constexpr int sc_elems = kv_elems / 32;
    constexpr int pfx_len = 128;
    constexpr int sfx_cap = 24;
    constexpr int slab_rows = pfx_len + sfx_cap;
    const uint8_t poison = 0xA5u;
    const int64_t pos0[n_seqs] = {128, 132, 136, 140};

    const auto trees = make_mixed_4seq_trees();
    int first[n_seqs]{};
    int rows[n_seqs]{};
    int total_tree_rows = 0;
    for (int si = 0; si < n_seqs; ++si) {
        first[si] = total_tree_rows;
        rows[si] = int(trees[size_t(si)].n);
        total_tree_rows += rows[si];
    }
    const int n_rows = total_tree_rows + 1;

    std::mt19937 rng(20261699);
    auto h_k = rand_vec(size_t(n_rows) * kv_elems, rng, -3.0f, 3.0f);
    auto h_v = rand_vec(size_t(n_rows) * kv_elems, rng, -3.0f, 3.0f);
    for (int r = 0; r < n_rows; ++r) {
        for (int c = 0; c < kv_elems; ++c) {
            h_k[size_t(r) * kv_elems + size_t(c)] += float(r + 1) * 0.5f;
            h_v[size_t(r) * kv_elems + size_t(c)] -= float(r + 1) * 0.5f;
        }
    }
    Buffer d_k(h_k), d_v(h_v);

    std::vector<long long> h_kv_at(size_t(n_rows) * 2ULL, 0);
    std::vector<std::unique_ptr<Buffer>> d_kc, d_vc, d_ks, d_vs;
    p::Q4MetalKvSeqs seqs{};
    seqs.n_rows = n_rows;
    seqs.is_q8 = 1;

    const size_t code_slab_b = size_t(slab_rows) * kv_elems;
    const size_t sc_slab_b = size_t(slab_rows) * sc_elems * 2ULL;
    for (int si = 0; si < n_seqs; ++si) {
        d_kc.push_back(std::make_unique<Buffer>(code_slab_b));
        d_vc.push_back(std::make_unique<Buffer>(code_slab_b));
        d_ks.push_back(std::make_unique<Buffer>(sc_slab_b));
        d_vs.push_back(std::make_unique<Buffer>(sc_slab_b));
        ck(g::memset_async(d_kc.back()->ptr, poison, code_slab_b, s));
        ck(g::memset_async(d_vc.back()->ptr, poison, code_slab_b, s));
        ck(g::memset_async(d_ks.back()->ptr, poison, sc_slab_b, s));
        ck(g::memset_async(d_vs.back()->ptr, poison, sc_slab_b, s));
        for (int u = 0; u < rows[si]; ++u) {
            const int r = first[si] + u;
            h_kv_at[size_t(2 * r + 0)] = pos0[si] + u;
            h_kv_at[size_t(2 * r + 1)] = pos0[si] + trees[size_t(si)].depth[u];
            seqs.k_data[r] = static_cast<uint8_t*>(d_kc.back()->ptr) + size_t(pfx_len) * kv_elems;
            seqs.v_data[r] = static_cast<uint8_t*>(d_vc.back()->ptr) + size_t(pfx_len) * kv_elems;
            seqs.k_scales[r] = static_cast<uint8_t*>(d_ks.back()->ptr) + size_t(pfx_len) * sc_elems * 2ULL;
            seqs.v_scales[r] = static_cast<uint8_t*>(d_vs.back()->ptr) + size_t(pfx_len) * sc_elems * 2ULL;
            seqs.pfx_len[r] = pfx_len;
        }
    }
    Buffer d_guard_kc(code_slab_b), d_guard_vc(code_slab_b), d_guard_ks(sc_slab_b), d_guard_vs(sc_slab_b);
    ck(g::memset_async(d_guard_kc.ptr, poison, code_slab_b, s));
    ck(g::memset_async(d_guard_vc.ptr, poison, code_slab_b, s));
    ck(g::memset_async(d_guard_ks.ptr, poison, sc_slab_b, s));
    ck(g::memset_async(d_guard_vs.ptr, poison, sc_slab_b, s));
    h_kv_at[size_t(2 * total_tree_rows + 0)] = 120;
    h_kv_at[size_t(2 * total_tree_rows + 1)] = 120;
    seqs.k_data[total_tree_rows] = d_guard_kc.ptr;
    seqs.v_data[total_tree_rows] = d_guard_vc.ptr;
    seqs.k_scales[total_tree_rows] = d_guard_ks.ptr;
    seqs.v_scales[total_tree_rows] = d_guard_vs.ptr;
    seqs.pfx_len[total_tree_rows] = pfx_len;

    Buffer d_kv_at(size_t(n_rows) * 16ULL);
    d_kv_at.put(h_kv_at.data(), size_t(n_rows) * 16ULL);

    p::q4_kv_store_seqs_metal(d_k.as(), d_v.as(), seqs, d_kv_at.as<long long>(), kv_elems, s);
    ck(g::stream_synchronize(s));

    auto check_q8_row = [&](const int8_t* codes, const uint16_t* scales, const float* src, const char* tag) {
        for (int blk = 0; blk < sc_elems; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[blk * 32 + i]));
            const float d = amax / 127.0f;
            const uint16_t exp_dh = ggml_fp32_to_fp16(d);
            if (std::abs(fp16_ordered(scales[blk]) - fp16_ordered(exp_dh)) > 1) {
                std::printf("FAIL Test 3d %s scale blk=%d got=0x%x exp=0x%x\n", tag, blk, scales[blk], exp_dh);
                ++bad;
                return;
            }
            for (int i = 0; i < 32; ++i) {
                const int exp_c = (d != 0.0f) ? int(std::round(src[blk * 32 + i] / d)) : 0;
                if (std::abs(int(codes[blk * 32 + i]) - exp_c) > 1) {
                    std::printf("FAIL Test 3d %s code blk=%d i=%d got=%d exp=%d\n",
                                tag, blk, i, int(codes[blk * 32 + i]), exp_c);
                    ++bad;
                    return;
                }
            }
        }
    };
    auto all_poison = [&](const uint8_t* ptr, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (ptr[i] != poison) return false;
        }
        return true;
    };

    for (int si = 0; si < n_seqs; ++si) {
        const auto kc = d_kc[size_t(si)]->read<uint8_t>(code_slab_b);
        const auto vc = d_vc[size_t(si)]->read<uint8_t>(code_slab_b);
        const auto ks = d_ks[size_t(si)]->read<uint8_t>(sc_slab_b);
        const auto vs = d_vs[size_t(si)]->read<uint8_t>(sc_slab_b);
        const size_t sfx_start = size_t(pos0[si] - pfx_len);
        if (!all_poison(kc.data(), size_t(pfx_len + sfx_start) * kv_elems) ||
            !all_poison(vc.data(), size_t(pfx_len + sfx_start) * kv_elems) ||
            !all_poison(ks.data(), size_t(pfx_len + sfx_start) * sc_elems * 2ULL) ||
            !all_poison(vs.data(), size_t(pfx_len + sfx_start) * sc_elems * 2ULL)) {
            std::printf("FAIL Test 3d seq=%d mutated prefix or pre-pos0 suffix!\n", si);
            ++bad;
        }
        const size_t after_row = size_t(pfx_len) + sfx_start + size_t(rows[si]);
        if (!all_poison(kc.data() + after_row * kv_elems, (size_t(slab_rows) - after_row) * kv_elems) ||
            !all_poison(vc.data() + after_row * kv_elems, (size_t(slab_rows) - after_row) * kv_elems) ||
            !all_poison(ks.data() + after_row * sc_elems * 2ULL, (size_t(slab_rows) - after_row) * sc_elems * 2ULL) ||
            !all_poison(vs.data() + after_row * sc_elems * 2ULL, (size_t(slab_rows) - after_row) * sc_elems * 2ULL)) {
            std::printf("FAIL Test 3d seq=%d mutated tail suffix!\n", si);
            ++bad;
        }
        for (int u = 0; u < rows[si]; ++u) {
            const int r = first[si] + u;
            const size_t slab_r = size_t(pfx_len) + sfx_start + size_t(u);
            check_q8_row(reinterpret_cast<const int8_t*>(kc.data() + slab_r * kv_elems),
                         reinterpret_cast<const uint16_t*>(ks.data() + slab_r * sc_elems * 2ULL),
                         h_k.data() + size_t(r) * kv_elems, "K");
            check_q8_row(reinterpret_cast<const int8_t*>(vc.data() + slab_r * kv_elems),
                         reinterpret_cast<const uint16_t*>(vs.data() + slab_r * sc_elems * 2ULL),
                         h_v.data() + size_t(r) * kv_elems, "V");
        }
    }
    if (!all_poison(d_guard_kc.read<uint8_t>(code_slab_b).data(), code_slab_b) ||
        !all_poison(d_guard_vc.read<uint8_t>(code_slab_b).data(), code_slab_b) ||
        !all_poison(d_guard_ks.read<uint8_t>(sc_slab_b).data(), sc_slab_b) ||
        !all_poison(d_guard_vs.read<uint8_t>(sc_slab_b).data(), sc_slab_b)) {
        std::printf("FAIL Test 3d guarded row (pos < pfx_len) mutated poisoned prefix!\n");
        ++bad;
    }

    std::printf("[Test 3d] q4_kv_store_seqs_metal mini-tree physical slots: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Test 4: All 5 path-commit kernels vs CPU reference (alternate branch paths)
// ============================================================================
int test4_path_commit_kernels(g::Stream s) {
    int bad = 0;
    std::mt19937 rng(20261696);

    // 4a) q4_gdn_commit_all_layers_seqs_path (2 layers x 4 seqs)
    {
        constexpr int n_layers = 2, n_seqs = 4, s_dim = 128, v_heads = 8, k_heads = 4, max_rows = 6;
        constexpr int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const size_t past_e = size_t(conv_dim) * 3ULL;
        const size_t state_e = size_t(v_heads) * 128ULL * 128ULL;
        const size_t qkv_e = size_t(max_rows) * size_t(conv_dim);
        const size_t ab_e = size_t(max_rows) * size_t(v_heads);

        const std::vector<int> paths[n_seqs] = {{0}, {0, 4}, {0, 1, 4}, {0, 4, 5}};
        constexpr int n_items = n_layers * n_seqs;
        std::vector<std::unique_ptr<Buffer>> bp, bs, braw, bqkv, ba, bb;
        std::vector<std::vector<float>> init_p(n_items), init_s(n_items), raw_v(n_items), qkv_v(n_items), a_v(n_items), b_v(n_items);
        std::vector<p::Q4GdnRoCommitPathItem> items(n_items);
        for (int it = 0; it < n_items; ++it) {
            const int si = it % n_seqs;
            init_p[size_t(it)] = rand_vec(past_e, rng, -1.0f, 1.0f);
            init_s[size_t(it)] = rand_vec(state_e, rng, -0.3f, 0.3f);
            raw_v[size_t(it)] = rand_vec(qkv_e, rng, -1.0f, 1.0f);
            qkv_v[size_t(it)] = rand_vec(qkv_e, rng, -0.25f, 0.25f);
            a_v[size_t(it)] = rand_vec(ab_e, rng, 0.4f, 0.95f);
            b_v[size_t(it)] = rand_vec(ab_e, rng, 0.05f, 0.6f);
            bp.push_back(std::make_unique<Buffer>(init_p[size_t(it)]));
            bs.push_back(std::make_unique<Buffer>(init_s[size_t(it)]));
            braw.push_back(std::make_unique<Buffer>(raw_v[size_t(it)]));
            bqkv.push_back(std::make_unique<Buffer>(qkv_v[size_t(it)]));
            ba.push_back(std::make_unique<Buffer>(a_v[size_t(it)]));
            bb.push_back(std::make_unique<Buffer>(b_v[size_t(it)]));
            items[size_t(it)] = {bp.back()->as(), bs.back()->as(), braw.back()->as(),
                                 bqkv.back()->as(), ba.back()->as(), bb.back()->as(),
                                 pack_path8(paths[si]), int32_t(paths[si].size()), 0};
        }
        p::q4_gdn_commit_all_layers_seqs_path(items.data(), n_items, s_dim, v_heads, k_heads, s);
        ck(g::stream_synchronize(s));

        const size_t keys = size_t(k_heads) * 128ULL;
        const size_t row_n = 2ULL * keys + size_t(v_heads) * 128ULL;
        float worst_st = 0.0f;
        for (int it = 0; it < n_items; ++it) {
            const int si = it % n_seqs;
            auto ref_p = init_p[size_t(it)];
            std::vector<double> ref_s(state_e);
            for (size_t i = 0; i < state_e; ++i) ref_s[i] = double(init_s[size_t(it)][i]);
            for (int row : paths[si]) {
                for (int c = 0; c < conv_dim; ++c) {
                    ref_p[size_t(c) * 3 + 0] = ref_p[size_t(c) * 3 + 1];
                    ref_p[size_t(c) * 3 + 1] = ref_p[size_t(c) * 3 + 2];
                    ref_p[size_t(c) * 3 + 2] = raw_v[size_t(it)][size_t(row) * conv_dim + size_t(c)];
                }
                const float* xr = qkv_v[size_t(it)].data() + size_t(row) * row_n;
                for (int h = 0; h < v_heads; ++h) {
                    const int hk = h % k_heads;
                    const double da = double(a_v[size_t(it)][size_t(row) * v_heads + size_t(h)]);
                    const double sa = double(b_v[size_t(it)][size_t(row) * v_heads + size_t(h)]);
                    const float* kr = xr + keys + size_t(hk) * 128ULL;
                    const float* vr = xr + 2ULL * keys + size_t(h) * 128ULL;
                    for (int j = 0; j < 128; ++j) {
                        double* col = ref_s.data() + (size_t(h) * 128ULL + size_t(j)) * 128ULL;
                        double sk = 0.0;
                        for (int d = 0; d < 128; ++d) sk += (da * col[d]) * double(kr[d]);
                        const double delta = (double(vr[j]) - sk) * sa;
                        for (int d = 0; d < 128; ++d) col[d] = da * col[d] + double(kr[d]) * delta;
                    }
                }
            }
            std::vector<float> ref_sf(state_e);
            for (size_t i = 0; i < state_e; ++i) ref_sf[i] = float(ref_s[i]);
            const auto gp = bp[size_t(it)]->read(past_e);
            const auto gs = bs[size_t(it)]->read(state_e);
            const auto ss = check_f32(gs, ref_sf, 1e-5f);
            worst_st = std::max(worst_st, ss.rel_err);
            if (std::memcmp(gp.data(), ref_p.data(), past_e * 4ULL) != 0 || !ss.ok) {
                std::printf("FAIL Test 4a GDN commit item=%d: past_eq=%d state_rel=%g\n",
                            it, int(std::memcmp(gp.data(), ref_p.data(), past_e * 4ULL) == 0), ss.rel_err);
                ++bad;
            }
        }
        std::printf("  Test 4a GDN commit seqs_path (2x4 items): past=0-bit state_rel=%g (OK)\n", worst_st);
    }

    // 4b) q4_ple_hist_commit_seqs_path
    {
        constexpr int n_seqs = 4, channels = 512, conv_k = 4, dil = 3, hlen = 9, max_rows = 6;
        const std::vector<int> paths[n_seqs] = {{0, 1, 2, 3}, {0, 4}, {0, 1, 4}, {0, 4, 5}};
        const size_t hist_e = size_t(channels) * size_t(hlen);
        const size_t ro_e = size_t(max_rows) * size_t(channels);
        std::vector<std::unique_ptr<Buffer>> bh, bro;
        std::vector<std::vector<float>> init_h(n_seqs), init_ro(n_seqs);
        std::vector<p::Q4PleCommitPathItem> items(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            init_h[size_t(si)] = rand_vec(hist_e, rng, -1.0f, 1.0f);
            init_ro[size_t(si)] = rand_vec(ro_e, rng, -1.0f, 1.0f);
            bh.push_back(std::make_unique<Buffer>(init_h[size_t(si)]));
            bro.push_back(std::make_unique<Buffer>(init_ro[size_t(si)]));
            items[size_t(si)] = {bh.back()->as(), bro.back()->as(),
                                 pack_path8(paths[si]), int32_t(paths[si].size()), 0};
        }
        p::q4_ple_hist_commit_seqs_path(items.data(), n_seqs, channels, conv_k, dil, s);
        ck(g::stream_synchronize(s));
        for (int si = 0; si < n_seqs; ++si) {
            auto ref_h = init_h[size_t(si)];
            for (int c = 0; c < channels; ++c) {
                for (int row : paths[si]) {
                    for (int r = 0; r < hlen - 1; ++r) ref_h[size_t(c) * hlen + size_t(r)] = ref_h[size_t(c) * hlen + size_t(r + 1)];
                    ref_h[size_t(c) * hlen + size_t(hlen - 1)] = init_ro[size_t(si)][size_t(row) * channels + size_t(c)];
                }
            }
            const auto gh = bh[size_t(si)]->read(hist_e);
            if (std::memcmp(gh.data(), ref_h.data(), hist_e * 4ULL) != 0) {
                std::printf("FAIL Test 4b PLE hist commit seq=%d mismatch\n", si);
                ++bad;
            }
        }
        std::printf("  Test 4b PLE hist commit seqs_path (4 seqs): 0-bit exact (OK)\n");
    }

    // 4c) q4_kv_compact_seqs_path (FP16, Q8_0 tight & padded q8_rs, KV_COW poison + identity skip)
    struct KvCompactRun { int kv_mode; size_t q8_rs; const char* tag; };
    const KvCompactRun kv_runs[3] = {
        {0, 0u,   "mode=0"},
        {1, 512u, "mode=1"},
        {1, 640u, "mode=1 padded q8_rs=640"},
    };
    for (const auto& run_cfg : kv_runs) {
        const int kv_mode = run_cfg.kv_mode;
        constexpr int n_kv = 2, head_dim = 256, stride = n_kv * head_dim, sc_stride = stride / 32;
        constexpr int pfx_len = 128, sfx_len = 24, slab_rows = pfx_len + sfx_len;
        const uint8_t poison = 0xA5u, pad_poison = 0xD3u;
        const size_t active_prim_b = (kv_mode == 0) ? (size_t(stride) * 2ULL) : size_t(stride);
        const size_t prim_row_b = (kv_mode == 0) ? active_prim_b : run_cfg.q8_rs;
        const size_t active_aux_b = size_t(sc_stride) * 2ULL;
        const size_t aux_row_b = (kv_mode == 0) ? active_aux_b : ((prim_row_b >> 5u) * 2ULL);

        struct KvCase { int64_t pfx_len; int64_t pos0; std::vector<int> path; bool expect_mutate; };
        const KvCase cases[4] = {
            {0,       8,   {0, 4},       true},
            {pfx_len, 132, {0, 1, 4},    true},
            {pfx_len, 120, {0, 4, 5},    false},
            {pfx_len, 140, {0, 1, 2, 3}, false},
        };
        std::vector<std::vector<uint8_t>> ik(4), iv(4), iks(4), ivs(4);
        std::vector<std::unique_ptr<Buffer>> dk, dv, dks, dvs;
        std::vector<p::Q4KvCompactSeqItem> items(4);
        for (int i = 0; i < 4; ++i) {
            ik[size_t(i)].assign(size_t(slab_rows) * prim_row_b, poison);
            iv[size_t(i)].assign(size_t(slab_rows) * prim_row_b, poison);
            iks[size_t(i)].assign(size_t(slab_rows) * aux_row_b, poison);
            ivs[size_t(i)].assign(size_t(slab_rows) * aux_row_b, poison);
            const int pop_off = (cases[i].pfx_len > 0) ? pfx_len : 0;
            for (int r = pop_off; r < pop_off + sfx_len; ++r) {
                for (size_t b = 0; b < active_prim_b; ++b) {
                    ik[size_t(i)][size_t(r) * prim_row_b + b] = uint8_t((i * 41 + r * 17 + b * 3) & 0x7Fu);
                    iv[size_t(i)][size_t(r) * prim_row_b + b] = uint8_t((i * 53 + r * 19 + b * 5) & 0x7Fu);
                }
                for (size_t b = active_prim_b; b < prim_row_b; ++b) {
                    ik[size_t(i)][size_t(r) * prim_row_b + b] = pad_poison;
                    iv[size_t(i)][size_t(r) * prim_row_b + b] = pad_poison;
                }
                if (kv_mode == 1) {
                    for (size_t b = 0; b < active_aux_b; ++b) {
                        iks[size_t(i)][size_t(r) * aux_row_b + b] = uint8_t((i * 29 + r * 7 + b) & 0x7Fu);
                        ivs[size_t(i)][size_t(r) * aux_row_b + b] = uint8_t((i * 37 + r * 11 + b) & 0x7Fu);
                    }
                    for (size_t b = active_aux_b; b < aux_row_b; ++b) {
                        iks[size_t(i)][size_t(r) * aux_row_b + b] = pad_poison;
                        ivs[size_t(i)][size_t(r) * aux_row_b + b] = pad_poison;
                    }
                }
            }
            dk.push_back(std::make_unique<Buffer>(ik[size_t(i)].size()));
            dv.push_back(std::make_unique<Buffer>(iv[size_t(i)].size()));
            dks.push_back(std::make_unique<Buffer>(iks[size_t(i)].size()));
            dvs.push_back(std::make_unique<Buffer>(ivs[size_t(i)].size()));
            dk.back()->put(ik[size_t(i)].data(), ik[size_t(i)].size());
            dv.back()->put(iv[size_t(i)].data(), iv[size_t(i)].size());
            dks.back()->put(iks[size_t(i)].data(), iks[size_t(i)].size());
            dvs.back()->put(ivs[size_t(i)].data(), ivs[size_t(i)].size());

            const size_t p_off = (cases[i].pfx_len > 0 && cases[i].pos0 >= cases[i].pfx_len) ? size_t(pfx_len) : 0u;
            items[size_t(i)].k_primary = static_cast<uint8_t*>(dk.back()->ptr) + p_off * prim_row_b;
            items[size_t(i)].v_primary = static_cast<uint8_t*>(dv.back()->ptr) + p_off * prim_row_b;
            items[size_t(i)].k_aux = (kv_mode == 1) ? (static_cast<uint8_t*>(dks.back()->ptr) + p_off * aux_row_b) : nullptr;
            items[size_t(i)].v_aux = (kv_mode == 1) ? (static_cast<uint8_t*>(dvs.back()->ptr) + p_off * aux_row_b) : nullptr;
            items[size_t(i)].pos0 = cases[i].pos0;
            items[size_t(i)].pfx_len = cases[i].pfx_len;
            items[size_t(i)].path_packed = pack_path8(cases[i].path);
            items[size_t(i)].n_keep = int32_t(cases[i].path.size());
        }
        p::q4_kv_compact_seqs_path(items.data(), 4, kv_mode, n_kv, head_dim, run_cfg.q8_rs, s);
        ck(g::stream_synchronize(s));

        for (int i = 0; i < 4; ++i) {
            auto rk = ik[size_t(i)], rv = iv[size_t(i)], rks = iks[size_t(i)], rvs = ivs[size_t(i)];
            if (cases[i].expect_mutate) {
                const size_t base_row = size_t(cases[i].pos0);
                for (size_t step = 1; step < cases[i].path.size(); ++step) {
                    const size_t src = size_t(cases[i].path[step]);
                    std::memcpy(rk.data() + (base_row + step) * prim_row_b,
                                rk.data() + (base_row + src) * prim_row_b, active_prim_b);
                    std::memcpy(rv.data() + (base_row + step) * prim_row_b,
                                rv.data() + (base_row + src) * prim_row_b, active_prim_b);
                    if (kv_mode == 1) {
                        std::memcpy(rks.data() + (base_row + step) * aux_row_b,
                                    rks.data() + (base_row + src) * aux_row_b, active_aux_b);
                        std::memcpy(rvs.data() + (base_row + step) * aux_row_b,
                                    rvs.data() + (base_row + src) * aux_row_b, active_aux_b);
                    }
                }
            }
            const auto gk = dk[size_t(i)]->read<uint8_t>(rk.size());
            const auto gv = dv[size_t(i)]->read<uint8_t>(rv.size());
            const bool ok_p = (gk == rk && gv == rv);
            bool ok_a = true;
            if (kv_mode == 1) {
                ok_a = (dks[size_t(i)]->read<uint8_t>(rks.size()) == rks &&
                        dvs[size_t(i)]->read<uint8_t>(rvs.size()) == rvs);
            }
            if (!ok_p || !ok_a) {
                std::printf("FAIL Test 4c KV compact %s item=%d mismatch (prim=%d aux=%d)\n",
                            run_cfg.tag, i, int(ok_p), int(ok_a));
                ++bad;
            }
        }
        std::printf("  Test 4c KV compact seqs_path %s: 0-bit exact (OK)\n", run_cfg.tag);
    }

    // 4d) q4_qsa_idx_commit_seqs_path (BOTH FP32 and FP16 idx_pool, KV_COW pfx_blocks=32)
    for (bool f16_idx : {false, true}) {
        constexpr int idx_dim = 128, idx_block = 4, n_rot = 64, sections = 1, idx_ring = 128;
        constexpr int pfx_blocks = 32, sfx_blocks = 36, slab_blocks = pfx_blocks + sfx_blocks;
        constexpr float theta_scale = 0.85f, eps = 1e-6f;
        const uint8_t poison = 0xA5u;

        struct QsaCommitCase { int64_t pos0; std::vector<int> path; bool expect_active; };
        const QsaCommitCase cases[5] = {
            {254, {0, 1, 2, 3}, true},
            {255, {0, 4},       true},
            {256, {0, 1, 4},    true},
            {257, {0, 4, 5},    true},
            {124, {0, 4, 5},    false},
        };
        auto h_wn = rand_vec(idx_dim, rng, 0.7f, 1.3f);
        Buffer d_wn(h_wn);
        std::vector<std::vector<float>> h_kraw(5), h_ring(5);
        std::vector<std::vector<uint8_t>> h_pool_raw(5);
        std::vector<std::unique_ptr<Buffer>> d_kraw, d_ring, d_pool;
        std::vector<p::Q4QsaCommitSeqPathItem> items(5);
        const size_t blk_b = size_t(idx_dim) * (f16_idx ? 2ULL : 4ULL);
        const size_t ring_row_b = size_t(idx_dim) * 4ULL;
        for (int i = 0; i < 5; ++i) {
            h_kraw[size_t(i)] = rand_vec(6ULL * idx_dim, rng, -0.7f, 0.7f);
            h_ring[size_t(i)] = rand_vec(size_t(idx_ring) * idx_dim, rng, -0.7f, 0.7f);
            h_pool_raw[size_t(i)].assign(size_t(slab_blocks) * blk_b, poison);
            d_kraw.push_back(std::make_unique<Buffer>(h_kraw[size_t(i)]));
            d_ring.push_back(std::make_unique<Buffer>(h_ring[size_t(i)]));
            d_pool.push_back(std::make_unique<Buffer>(h_pool_raw[size_t(i)].size()));
            d_pool.back()->put(h_pool_raw[size_t(i)].data(), h_pool_raw[size_t(i)].size());
            const size_t p_off_b = cases[i].expect_active ? (size_t(pfx_blocks) * blk_b) : 0u;
            items[size_t(i)] = {
                d_kraw.back()->as(), d_wn.as(), d_ring.back()->as(),
                static_cast<uint8_t*>(d_pool.back()->ptr) + p_off_b,
                cases[i].pos0, cases[i].pos0 + 19, pack_path8(cases[i].path),
                idx_block, pfx_blocks, int32_t(cases[i].path.size()), 0
            };
        }
        p::q4_qsa_idx_commit_seqs_path(items.data(), 5, idx_dim, n_rot, theta_scale, sections, eps, s, f16_idx);
        ck(g::stream_synchronize(s));

        float worst_pool = 0.0f;
        for (int i = 0; i < 5; ++i) {
            auto ref_ring = h_ring[size_t(i)];
            auto ref_pool = h_pool_raw[size_t(i)];
            std::vector<uint8_t> written(slab_blocks, 0u);
            if (cases[i].expect_active) {
                const int64_t p0 = cases[i].pos0;
                const int64_t t0 = p0 + 19;
                for (size_t step = 0; step < cases[i].path.size(); ++step) {
                    const int64_t p_cur = p0 + int64_t(step);
                    if (p_cur >= idx_block - 1 && (p_cur % idx_block) == idx_block - 1) {
                        const int64_t b = p_cur / idx_block;
                        if (b >= pfx_blocks) {
                            std::vector<const float*> mem(idx_block);
                            for (int k = 0; k < idx_block; ++k) {
                                const int64_t pk = p_cur - (idx_block - 1 - k);
                                if (pk >= p0) {
                                    const int src_row = cases[i].path[size_t(pk - p0)];
                                    mem[size_t(k)] = h_kraw[size_t(i)].data() + size_t(src_row) * idx_dim;
                                } else {
                                    mem[size_t(k)] = ref_ring.data() + size_t(pk & (idx_ring - 1)) * idx_dim;
                                }
                            }
                            float tmp[idx_dim]{};
                            cpu_imrope_pool(mem, h_wn.data(), idx_dim, n_rot, theta_scale,
                                            t0 + int64_t(step) - (idx_block - 1), eps, tmp);
                            if (f16_idx) {
                                uint16_t tmp16[idx_dim]{};
                                for (int d = 0; d < idx_dim; ++d) tmp16[d] = f32_to_fp16_clamped(tmp[d]);
                                std::memcpy(ref_pool.data() + size_t(b) * blk_b, tmp16, blk_b);
                            } else {
                                std::memcpy(ref_pool.data() + size_t(b) * blk_b, tmp, blk_b);
                            }
                            written[size_t(b)] = 1u;
                        }
                    }
                    const int cur_row = cases[i].path[step];
                    std::memcpy(ref_ring.data() + size_t(p_cur & (idx_ring - 1)) * idx_dim,
                                h_kraw[size_t(i)].data() + size_t(cur_row) * idx_dim, ring_row_b);
                }
            }
            const auto got_ring = d_ring[size_t(i)]->read(ref_ring.size());
            const auto got_pool_raw = d_pool[size_t(i)]->read<uint8_t>(ref_pool.size());
            if (std::memcmp(got_ring.data(), ref_ring.data(), ref_ring.size() * 4ULL) != 0) {
                std::printf("FAIL Test 4d QSA idx commit (%s) item=%d ring mismatch\n", f16_idx ? "f16" : "f32", i);
                ++bad;
            }
            for (int b = 0; b < slab_blocks; ++b) {
                const uint8_t* gp = got_pool_raw.data() + size_t(b) * blk_b;
                const uint8_t* rp = ref_pool.data() + size_t(b) * blk_b;
                if (written[size_t(b)] == 0u) {
                    if (std::memcmp(gp, rp, blk_b) != 0) {
                        std::printf("FAIL Test 4d QSA idx commit (%s) item=%d blk=%d mutated poison!\n",
                                    f16_idx ? "f16" : "f32", i, b);
                        ++bad;
                        break;
                    }
                } else {
                    for (int d = 0; d < idx_dim; ++d) {
                        float gf = 0.0f, rf = 0.0f;
                        if (f16_idx) {
                            uint16_t gh = 0, rh = 0;
                            std::memcpy(&gh, gp + size_t(d) * 2ULL, 2);
                            std::memcpy(&rh, rp + size_t(d) * 2ULL, 2);
                            gf = ggml_fp16_to_fp32(gh);
                            rf = ggml_fp16_to_fp32(rh);
                        } else {
                            std::memcpy(&gf, gp + size_t(d) * 4ULL, 4);
                            std::memcpy(&rf, rp + size_t(d) * 4ULL, 4);
                        }
                        const float err = std::fabs(gf - rf) / (1e-6f + std::fabs(rf));
                        worst_pool = std::max(worst_pool, err);
                        const float half_ulp = f16_idx ? std::max(std::ldexp(1.0f, -14), std::fabs(rf) * std::ldexp(1.0f, -10)) : 0.0f;
                        const float tol = 3e-5f * (1.0f + std::fabs(rf)) + 2.0f * half_ulp;
                        if (!std::isfinite(gf) || std::fabs(gf - rf) > tol) {
                            std::printf("FAIL Test 4d QSA idx commit (%s) item=%d blk=%d d=%d got=%g ref=%g\n",
                                        f16_idx ? "f16" : "f32", i, b, d, gf, rf);
                            ++bad;
                            break;
                        }
                    }
                }
            }
        }
        std::printf("  Test 4d QSA idx commit seqs_path (%s, CoW pfx_blocks=32): ring=0-bit pool_rel=%g (OK)\n",
                    f16_idx ? "f16" : "f32", worst_pool);
    }

    // 4e) q4_compact_rows_seqs_f32
    {
        constexpr int total_r = 32, row_f = 256, n_seqs = 4;
        auto h_land = rand_vec(size_t(total_r) * size_t(row_f), rng, -10.0f, 10.0f);
        Buffer d_land(h_land);
        const std::vector<int> paths[n_seqs] = {{0, 4}, {0, 1, 2, 3}, {0, 1, 4}, {0}};
        std::vector<p::Q4RowCompactSeqItem> items(n_seqs);
        for (int si = 0; si < n_seqs; ++si) {
            items[size_t(si)] = {d_land.as() + size_t(si * 8) * size_t(row_f),
                                 pack_path8(paths[si]), int32_t(paths[si].size()), 0};
        }
        p::q4_compact_rows_seqs_f32(items.data(), n_seqs, size_t(row_f), s);
        ck(g::stream_synchronize(s));

        auto ref_land = h_land;
        for (int si = 0; si < n_seqs; ++si) {
            if (paths[si].size() <= 1) continue;
            bool is_id = true;
            for (size_t step = 0; step < paths[si].size(); ++step) {
                if (paths[si][step] != int(step)) is_id = false;
            }
            if (is_id) continue;
            float* base = ref_land.data() + size_t(si * 8) * size_t(row_f);
            for (size_t step = 1; step < paths[si].size(); ++step) {
                std::memcpy(base + step * row_f, base + size_t(paths[si][step]) * row_f, size_t(row_f) * 4ULL);
            }
        }
        const auto got_land = d_land.read(h_land.size());
        if (std::memcmp(got_land.data(), ref_land.data(), h_land.size() * 4ULL) != 0) {
            std::printf("FAIL Test 4e q4_compact_rows_seqs_f32 mismatch\n");
            ++bad;
        } else {
            std::printf("  Test 4e row compact seqs_f32: 0-bit exact (OK)\n");
        }
    }

    std::printf("[Test 4] All 5 path-commit kernels: %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

// ============================================================================
// Test 5: dispatch_df2_select_mini_tree_batch_test (BF16 & Q4)
// ============================================================================
void cpu_df2_select_mini_tree_req(bool q4, const float* hp, const float* unary, const int32_t* tok,
                                  const std::vector<uint16_t>& pred_bf16,
                                  const std::vector<uint16_t>& succ_bf16,
                                  const std::vector<uint8_t>& pred_q4,
                                  const std::vector<uint8_t>& succ_q4,
                                  int32_t anchor, int64_t vocab, int rank, int nd,
                                  int tree_m, int max_width, float out_mult, float softcap,
                                  float tree_temp, float depth_decay,
                                  p::PolyTreeSpec& out_tree,
                                  int32_t out_tok[16], float out_prob[16]) {
    constexpr int kTopK = 16;
    auto q4_at = [](const uint8_t* row, int i) -> float {
        const uint8_t* blk = row + size_t(i >> 5) * 18u;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = ggml_fp16_to_fp32(dh);
        const int j = i & 31;
        const uint8_t b = blk[2 + (j & 15)];
        return float(((j < 16) ? (b & 15) : (b >> 4)) - 8) * d;
    };
    auto score_row = [&](int prev, int s, float sc[kTopK]) {
        std::vector<float> vp(static_cast<size_t>(rank));
        for (int i = 0; i < rank; ++i) {
            const float pv = q4 ? q4_at(pred_q4.data() + size_t(prev) * size_t((rank >> 5) * 18), i)
                                : bf16_to_f32(pred_bf16[size_t(prev) * size_t(rank) + size_t(i)]);
            vp[size_t(i)] = pv * hp[size_t(s) * size_t(rank) + size_t(i)];
        }
        for (int j = 0; j < kTopK; ++j) {
            const int t = tok[size_t(s * kTopK + j)];
            if (t < 0 || int64_t(t) >= vocab) {
                sc[j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            double acc = 0.0;
            for (int i = 0; i < rank; ++i) {
                const float sv = q4 ? q4_at(succ_q4.data() + size_t(t) * size_t((rank >> 5) * 18), i)
                                    : bf16_to_f32(succ_bf16[size_t(t) * size_t(rank) + size_t(i)]);
                acc += double(sv) * double(vp[size_t(i)]);
            }
            float val = unary[size_t(s * kTopK + j)] * out_mult + float(acc);
            if (softcap > 0.0f) val = softcap * std::tanh(val / softcap);
            sc[j] = val;
        }
    };

    const int tm = std::clamp(tree_m, 4, 6);
    const int mw = std::clamp(max_width, 1, 2);
    const int n_tree_drafts = std::min(tm - 1, 7);
    const int max_depth = std::min(nd, n_tree_drafts);
    const bool use_tree = (nd >= 2 && n_tree_drafts >= 2 && tree_temp > 0.0f && mw >= 2);
    for (int i = 0; i < 16; ++i) {
        out_tok[i] = 0;
        out_prob[i] = 0.0f;
    }

    if (!use_tree) {
        const int lin_rows = std::max(0, max_depth);
        int32_t prev = (anchor >= 0 && int64_t(anchor) < vocab) ? anchor : 0;
        p::fill_linear_poly_tree(out_tree, lin_rows + 1);
        for (int i = 0; i < lin_rows; ++i) {
            float sc[kTopK]{};
            score_row(prev, i, sc);
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += std::isinf(sc[j]) ? 0.0f : std::exp(sc[j] - bv);
            const int tk = tok[i * kTopK + bj];
            out_tok[i] = tk;
            out_prob[i] = (z > 0.0f) ? (1.0f / z) : 0.0f;
            prev = (tk >= 0 && int64_t(tk) < vocab) ? tk : 0;
        }
        return;
    }

    float cand_prob[8][kTopK]{};
    uint8_t cand_used[8][kTopK]{};
    int32_t raw_tok[8]{};
    int8_t raw_par[8]{};
    int8_t raw_dep[8]{};
    int8_t raw_nch[8]{};
    float raw_prob[8]{};
    raw_tok[0] = (anchor >= 0 && int64_t(anchor) < vocab) ? anchor : 0;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_nch[0] = 0;
    raw_prob[0] = 1.0f;
    int expand_u = 0, n_actual = 1, n_branch_nodes = 0;
    const float inv_t = 1.0f / tree_temp;

    for (int step = 0; step < n_tree_drafts; ++step) {
        if (expand_u >= 0) {
            const int u = expand_u;
            const int s = int(raw_dep[u]);
            float sc[kTopK]{};
            score_row(raw_tok[u], s, sc);
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) bv = std::max(bv, sc[j]);
            float sum_e = 0.0f, ex[kTopK]{};
            for (int j = 0; j < kTopK; ++j) {
                ex[j] = std::isinf(sc[j]) ? 0.0f : std::exp((sc[j] - bv) * inv_t);
                sum_e += ex[j];
            }
            const float scale_p = (sum_e > 0.0f) ? ((raw_prob[u] * depth_decay) / sum_e) : 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                cand_prob[u][j] = std::isinf(sc[j]) ? -1.0f : (ex[j] * scale_p);
                cand_used[u][j] = 0;
            }
        }
        int best_u = -1, best_c = -1;
        float best_p = -1.0f;
        for (int ui = 0; ui < n_actual; ++ui) {
            if (int(raw_dep[ui]) >= max_depth || int(raw_nch[ui]) >= mw ||
                (int(raw_nch[ui]) == 1 && n_branch_nodes >= 2)) {
                continue;
            }
            for (int j = 0; j < kTopK; ++j) {
                if (!cand_used[ui][j] && cand_prob[ui][j] > best_p) {
                    best_p = cand_prob[ui][j];
                    best_u = ui;
                    best_c = j;
                }
            }
        }
        if (best_u < 0) break;
        const int v = n_actual;
        const int s_par = int(raw_dep[best_u]);
        if (int(raw_nch[best_u]) == 1) ++n_branch_nodes;
        cand_used[best_u][best_c] = 1;
        raw_nch[best_u]++;
        int tk = tok[s_par * kTopK + best_c];
        if (tk < 0 || int64_t(tk) >= vocab) tk = 0;
        raw_tok[v] = tk;
        raw_par[v] = int8_t(best_u);
        raw_dep[v] = int8_t(s_par + 1);
        raw_nch[v] = 0;
        raw_prob[v] = (best_p > 0.0f) ? best_p : 0.0f;
        n_actual = v + 1;
        expand_u = (int(raw_dep[v]) < max_depth && step + 1 < n_tree_drafts) ? v : -1;
    }

    int ch[8][8]{}, ch_cnt[8]{};
    for (int r = 1; r < n_actual; ++r) {
        const int par = int(raw_par[r]);
        ch[par][ch_cnt[par]++] = r;
    }
    int stk[8]{}, dfs_to_raw[8]{}, raw_to_dfs[8]{};
    int top = 0, n_dfs = 0;
    stk[top++] = 0;
    while (top > 0) {
        const int r = stk[--top];
        raw_to_dfs[r] = n_dfs;
        dfs_to_raw[n_dfs] = r;
        ++n_dfs;
        for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
    }
    out_tree.n = int8_t(n_actual);
    for (int i = 0; i < 6; ++i) out_tree._pad[i] = 0;
    int next_bslot = 0, is_lin = 1;
    for (int b = 0; b < 8; ++b) {
        if (b >= n_actual) {
            out_tree.parent[b] = -1;
            out_tree.depth[b] = 0;
            out_tree.branch_slot[b] = -1;
            out_tree.mask[b] = 0;
            for (int d = 0; d < 8; ++d) out_tree.anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) out_tree.gdn_anc[b][k] = -1;
            for (int k = 0; k < 3; ++k) out_tree.ple_anc[b][k] = -1;
            continue;
        }
        const int r = dfs_to_raw[b];
        if (b > 0) {
            out_tok[b - 1] = raw_tok[r];
            out_prob[b - 1] = raw_prob[r];
        }
        const int8_t par = (b == 0) ? int8_t(-1) : int8_t(raw_to_dfs[int(raw_par[r])]);
        const int8_t dep = raw_dep[r];
        out_tree.parent[b] = par;
        out_tree.depth[b] = dep;
        if (b > 0 && par != b - 1) is_lin = 0;
        out_tree.branch_slot[b] = (ch_cnt[r] >= 2) ? int8_t(next_bslot++) : int8_t(-1);
        if (b == 0) {
            out_tree.mask[0] = 1u;
            for (int d = 0; d < 8; ++d) out_tree.anc[0][d] = 0;
        } else {
            out_tree.mask[b] = uint16_t(out_tree.mask[int(par)] | (1u << b));
            for (int d = 0; d < int(dep); ++d) out_tree.anc[b][d] = out_tree.anc[int(par)][d];
            out_tree.anc[b][int(dep)] = int8_t(b);
            for (int d = int(dep) + 1; d < 8; ++d) out_tree.anc[b][d] = 0;
        }
        out_tree.gdn_anc[b][0] = (dep >= 3) ? out_tree.anc[b][dep - 3] : int8_t(dep - 3);
        out_tree.gdn_anc[b][1] = (dep >= 2) ? out_tree.anc[b][dep - 2] : int8_t(dep - 2);
        out_tree.gdn_anc[b][2] = (dep >= 1) ? out_tree.anc[b][dep - 1] : int8_t(dep - 1);
        out_tree.ple_anc[b][0] = (dep >= 9) ? out_tree.anc[b][dep - 9] : int8_t(dep - 9);
        out_tree.ple_anc[b][1] = (dep >= 6) ? out_tree.anc[b][dep - 6] : int8_t(dep - 6);
        out_tree.ple_anc[b][2] = (dep >= 3) ? out_tree.anc[b][dep - 3] : int8_t(dep - 3);
    }
    out_tree.is_linear = int8_t(is_lin);
}

int test5_df2_select_mini_tree_batch(g::Stream s) {
    int bad = 0;
    constexpr int n_reqs = 4;
    constexpr int kRank = 256;
    constexpr int kTopK = 16;
    constexpr int kVocab = 128;
    constexpr int kMaxNd = 4;

    std::mt19937 rng(20261697);
    std::uniform_real_distribution<float> dist(-0.45f, 0.45f);
    auto h_hsel = rand_vec(size_t(n_reqs * kMaxNd) * kRank, rng, -0.4f, 0.4f);
    std::vector<float> h_topval(size_t(n_reqs * kMaxNd) * kTopK);
    std::vector<int32_t> h_toptok(size_t(n_reqs * kMaxNd) * kTopK);
    for (int r = 0; r < n_reqs; ++r) {
        for (int d = 0; d < kMaxNd; ++d) {
            for (int j = 0; j < kTopK; ++j) {
                const size_t idx = size_t((r * kMaxNd + d) * kTopK + j);
                h_topval[idx] = 2.4f - 0.35f * float(j) + 0.12f * std::sin(float(r * 23 + d * 13 + j * 5));
                h_toptok[idx] = (r * 31 + d * 17 + j * 5 + 3) % kVocab;
            }
        }
    }
    std::vector<int32_t> h_anchor(size_t(n_reqs) * 4ULL, 0);
    for (int r = 0; r < n_reqs; ++r) h_anchor[size_t(r * 4)] = 7 + r * 13;

    std::vector<uint16_t> h_pred_bf16(kVocab * kRank), h_succ_bf16(kVocab * kRank);
    for (auto& v : h_pred_bf16) v = f32_to_bf16(dist(rng));
    for (auto& v : h_succ_bf16) v = f32_to_bf16(dist(rng));

    const size_t q4_row_b = size_t(kRank >> 5) * 18u;
    std::vector<uint8_t> h_pred_q4(kVocab * q4_row_b), h_succ_q4(kVocab * q4_row_b);
    auto fill_q4 = [&](std::vector<uint8_t>& dst) {
        for (int v = 0; v < kVocab; ++v) {
            for (int blk = 0; blk < (kRank >> 5); ++blk) {
                uint8_t* ptr = dst.data() + size_t(v) * q4_row_b + size_t(blk) * 18u;
                const uint16_t dh = ggml_fp32_to_fp16(0.05f + 0.03f * std::fabs(dist(rng)));
                std::memcpy(ptr, &dh, 2);
                for (int i = 0; i < 16; ++i) ptr[2 + i] = uint8_t((rng() & 15u) | ((rng() & 15u) << 4));
            }
        }
    };
    fill_q4(h_pred_q4);
    fill_q4(h_succ_q4);

    Buffer d_hsel(h_hsel), d_topval(h_topval);
    Buffer d_toptok(h_toptok.size() * 4ULL);
    d_toptok.put(h_toptok.data(), h_toptok.size() * 4ULL);
    Buffer d_anchor(h_anchor.size() * 4ULL);
    d_anchor.put(h_anchor.data(), h_anchor.size() * 4ULL);
    Buffer d_pred_bf16(h_pred_bf16.size() * 2ULL);
    d_pred_bf16.put(h_pred_bf16.data(), h_pred_bf16.size() * 2ULL);
    Buffer d_succ_bf16(h_succ_bf16.size() * 2ULL);
    d_succ_bf16.put(h_succ_bf16.data(), h_succ_bf16.size() * 2ULL);
    Buffer d_pred_q4(h_pred_q4.size());
    d_pred_q4.put(h_pred_q4.data(), h_pred_q4.size());
    Buffer d_succ_q4(h_succ_q4.size());
    d_succ_q4.put(h_succ_q4.data(), h_succ_q4.size());
    Buffer d_out_buf(size_t(n_reqs) * 128ULL);
    Buffer d_out_trees(size_t(n_reqs) * sizeof(p::PolyTreeSpec));

    struct Case { int nd; int tree_m; int max_width; float tree_temp; float softcap; const char* name; };
    const Case cases[] = {
        {4, 5, 2, 1.0f,  0.0f, "m5_w2"},
        {4, 6, 2, 1.0f,  0.0f, "m6_w2"},
        {4, 6, 2, 1.0f, 30.0f, "m6_w2_cap"},
        {4, 5, 1, 1.0f,  0.0f, "m5_w1_lin"},
        {4, 5, 2, 0.0f,  0.0f, "m5_t0_lin"},
        {1, 5, 2, 1.0f,  0.0f, "nd1_lin"},
    };

    for (bool q4 : {false, true}) {
        for (const auto& tc : cases) {
            ck(g::memset_async(d_out_buf.ptr, 0x5A, size_t(n_reqs) * 128ULL, s));
            ck(g::memset_async(d_out_trees.ptr, 0xA5, size_t(n_reqs) * sizeof(p::PolyTreeSpec), s));

            md::dispatch_df2_select_mini_tree_batch_test(
                q4, d_hsel.as(), d_topval.as(), d_toptok.as<int32_t>(),
                q4 ? d_pred_q4.ptr : d_pred_bf16.ptr,
                q4 ? d_succ_q4.ptr : d_succ_bf16.ptr,
                d_anchor.as<int32_t>(), d_out_buf.as<int32_t>(), d_out_trees.as<p::PolyTreeSpec>(),
                n_reqs, kVocab, kRank, tc.nd, tc.tree_m, tc.max_width,
                1.0f, tc.softcap, tc.tree_temp, 0.96f, s);
            ck(g::stream_synchronize(s));

            auto got_out = d_out_buf.read<int32_t>(size_t(n_reqs) * 32ULL);
            auto got_trees = d_out_trees.read<p::PolyTreeSpec>(n_reqs);
            const bool expect_lin = (tc.nd < 2 || tc.max_width < 2 || tc.tree_temp <= 0.0f);

            int cbad = 0;
            float max_p_err = 0.0f;
            for (int r = 0; r < n_reqs; ++r) {
                const auto& gt = got_trees[size_t(r)];
                const int32_t* gtok = got_out.data() + size_t(r) * 32ULL;
                const float* gprob = reinterpret_cast<const float*>(gtok + 16);
                cbad += verify_tree_spec(gt, tc.tree_m, 2, tc.name);
                if (expect_lin && gt.is_linear != 1) {
                    std::printf("FAIL Test 5 (%s q4=%d r=%d): expected linear fallback\n", tc.name, int(q4), r);
                    ++cbad;
                }
                const int n = int(gt.n);
                for (int i = n - 1; i < 16; ++i) {
                    if (gtok[i] != 0 || !std::isfinite(gprob[i]) || gprob[i] != 0.0f) {
                        std::printf("FAIL Test 5 (%s q4=%d r=%d): unzeroed tail i=%d\n", tc.name, int(q4), r, i);
                        ++cbad;
                        break;
                    }
                }

                p::PolyTreeSpec rt{};
                int32_t rtok[16]{};
                float rprob[16]{};
                cpu_df2_select_mini_tree_req(
                    q4, h_hsel.data() + size_t(r * tc.nd) * kRank,
                    h_topval.data() + size_t(r * tc.nd) * kTopK,
                    h_toptok.data() + size_t(r * tc.nd) * kTopK,
                    h_pred_bf16, h_succ_bf16, h_pred_q4, h_succ_q4,
                    h_anchor[size_t(r * 4)], kVocab, kRank, tc.nd, tc.tree_m, tc.max_width,
                    1.0f, tc.softcap, tc.tree_temp, 0.96f, rt, rtok, rprob);
                if (std::memcmp(&gt, &rt, sizeof(p::PolyTreeSpec)) != 0) {
                    std::printf("FAIL Test 5 (%s q4=%d r=%d): PolyTreeSpec mismatch vs CPU\n", tc.name, int(q4), r);
                    ++cbad;
                }
                for (int i = 0; i < 16; ++i) {
                    if (gtok[i] != rtok[i]) {
                        std::printf("FAIL Test 5 (%s q4=%d r=%d): out_tok[%d] got=%d ref=%d\n",
                                    tc.name, int(q4), r, i, gtok[i], rtok[i]);
                        ++cbad;
                        break;
                    }
                    max_p_err = std::max(max_p_err, std::fabs(gprob[i] - rprob[i]));
                }
            }
            if (max_p_err > 1e-5f) {
                std::printf("FAIL Test 5 (%s q4=%d): max_p_err=%g\n", tc.name, int(q4), max_p_err);
                ++cbad;
            }
            bad += cbad;
        }
    }

    std::printf("[Test 5] dispatch_df2_select_mini_tree_batch_test (BF16 & Q4): %s (%d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int total_bad = 0;
    total_bad += test1_gdn_ro_seqs_tree(s);
    total_bad += test2_ple_seqs_tree(s);
    total_bad += test3_qsa_seqs_tree_dense_and_sparse(s);
    total_bad += test3d_kv_store_seqs_tree(s);
    total_bad += test4_path_commit_kernels(s);
    total_bad += test5_df2_select_mini_tree_batch(s);

    ck(g::stream_destroy(s));
    std::printf("\n=== poly_batch_mini_tree_parity SUMMARY: %s (total_failures=%d) ===\n",
                total_bad == 0 ? "ALL 6 TESTS PASSED" : "FAILED", total_bad);
    return total_bad == 0 ? 0 : 1;
}
