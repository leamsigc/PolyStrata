// src/poly/poly_tree.hpp - Compact pre-order DFS tree descriptor for lossless B<=8 speculative tree verify.
//
// Shared across drafters (DFlash2/DMTP), Engine, Qwen4, and CUDA/HIP kernels.
// Root is always DFS index 0 (the verified anchor token, depth 0, parent -1).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Compact 160-byte GPU-resident pre-order DFS tree topology for B <= 8 verify windows.
struct alignas(16) PolyTreeSpec {
    int8_t   n;               ///< number of nodes in tree (1..8)
    int8_t   is_linear;       ///< 1 iff linear chain 0->1->...->n-1
    int8_t   _pad[6];
    int8_t   parent[8];       ///< parent DFS index (-1 for root 0; parent[b] < b for b > 0)
    int8_t   depth[8];        ///< depth from root 0 (0..7)
    int8_t   branch_slot[8];  ///< >= 0 (0..2) iff node has >= 2 children (SMEM GDN checkpoint slot), else -1
    uint16_t mask[8];         ///< ancestor bitmask: bit a set iff a is ancestor of b or a == b
    int8_t   anc[8][8];       ///< anc[b][d] = DFS index at depth d on path root..b (0 <= d <= depth[b])
    int8_t   gdn_anc[8][3];   ///< GDN conv4 lags 3, 2, 1 (<0: past[3+idx]; >=0: raw_qkv[idx])
    int8_t   ple_anc[8][3];   ///< PLE conv4 dil=3 lags 9, 6, 3 (<0: hist[9+idx]; >=0: conv_in[idx])
};
static_assert(sizeof(PolyTreeSpec) == 160, "PolyTreeSpec size mismatch");

/// Accepted DFS row indices [0..n_keep-1] committed after tree (or linear) verify.
/// Because the tree is numbered in pre-order DFS, path.idx is strictly increasing (idx[k] >= k),
/// so in-place forward compaction src=idx[k] -> dst=k is race-free.
struct PolyCommitPath {
    int8_t idx[16];
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void fill_linear_poly_tree(PolyTreeSpec& ts, int n) {
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    ts.n = (int8_t) n;
    ts.is_linear = 1;
    for (int i = 0; i < 6; ++i) ts._pad[i] = 0;
    for (int b = 0; b < 8; ++b) {
        ts.parent[b] = (b == 0) ? (int8_t) -1 : (int8_t) (b - 1);
        ts.depth[b] = (int8_t) b;
        ts.branch_slot[b] = (int8_t) -1;
        ts.mask[b] = (uint16_t) ((1u << (b + 1)) - 1u);
        for (int d = 0; d < 8; ++d) ts.anc[b][d] = (d <= b) ? (int8_t) d : (int8_t) 0;
        ts.gdn_anc[b][0] = (int8_t) (b - 3);
        ts.gdn_anc[b][1] = (int8_t) (b - 2);
        ts.gdn_anc[b][2] = (int8_t) (b - 1);
        ts.ple_anc[b][0] = (int8_t) (b - 9);
        ts.ple_anc[b][1] = (int8_t) (b - 6);
        ts.ple_anc[b][2] = (int8_t) (b - 3);
    }
}

/// Renumber any connected rooted tree of `n_nodes` (1..8, root 0 with `raw_par[0] == -1`, `0 <= raw_par[i] < i`)
/// into canonical pre-order DFS order (highest-probability child first) and populate `out_tree`, `out_tok[0..n-2]`,
/// and optional `out_prob[0..n-2]`. Used by MoE-Coherent Dynamic Tree D-cut pruning and Omni-Tree SAM fusion.
inline void rebuild_poly_tree_dfs(int n_nodes, const int8_t* raw_par, const int32_t* raw_tok, const float* raw_prob,
                                  PolyTreeSpec& out_tree, int32_t* out_tok, float* out_prob = nullptr) {
    if (n_nodes < 1) n_nodes = 1;
    if (n_nodes > 8) n_nodes = 8;
    int ch[8][8] = {};
    int ch_cnt[8] = {};
    for (int r = 1; r < n_nodes; ++r) {
        const int p = (int) raw_par[r];
        if (p >= 0 && p < n_nodes) ch[p][ch_cnt[p]++] = r;
    }
    // Order each parent's children by descending probability (stable on index)
    if (raw_prob) {
        for (int p = 0; p < n_nodes; ++p) {
            for (int i = 1; i < ch_cnt[p]; ++i) {
                const int key = ch[p][i];
                const float kp = raw_prob[key];
                int j = i - 1;
                while (j >= 0 && raw_prob[ch[p][j]] < kp) {
                    ch[p][j + 1] = ch[p][j];
                    --j;
                }
                ch[p][j + 1] = key;
            }
        }
    }
    int stk[8] = {};
    int dfs_to_raw[8] = {};
    int raw_to_dfs[8] = {};
    int top = 0, n_dfs = 0;
    stk[top++] = 0;
    while (top > 0) {
        const int r = stk[--top];
        raw_to_dfs[r] = n_dfs;
        dfs_to_raw[n_dfs] = r;
        ++n_dfs;
        for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
    }

    out_tree.n = (int8_t) n_dfs;
    for (int i = 0; i < 6; ++i) out_tree._pad[i] = 0;
    int next_bslot = 0;
    int is_lin = 1;
    for (int b = 0; b < 8; ++b) {
        if (b >= n_dfs) {
            out_tree.parent[b] = (int8_t) -1;
            out_tree.depth[b] = (int8_t) 0;
            out_tree.branch_slot[b] = (int8_t) -1;
            out_tree.mask[b] = 0u;
            for (int d = 0; d < 8; ++d) out_tree.anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) out_tree.gdn_anc[b][k] = (int8_t) -1;
            for (int k = 0; k < 3; ++k) out_tree.ple_anc[b][k] = (int8_t) -1;
            continue;
        }
        const int r = dfs_to_raw[b];
        if (b > 0) {
            if (out_tok) out_tok[b - 1] = raw_tok[r];
            if (out_prob && raw_prob) out_prob[b - 1] = raw_prob[r];
        }
        const int8_t par = (b == 0) ? (int8_t) -1 : (int8_t) raw_to_dfs[(int) raw_par[r]];
        const int8_t dep = (b == 0) ? (int8_t) 0 : (int8_t) (out_tree.depth[(int) par] + 1);
        out_tree.parent[b] = par;
        out_tree.depth[b] = dep;
        if (b > 0 && par != b - 1) is_lin = 0;
        out_tree.branch_slot[b] = (ch_cnt[r] >= 2) ? (int8_t) (next_bslot++) : (int8_t) -1;
        if (b == 0) {
            out_tree.mask[0] = 1u;
            out_tree.anc[0][0] = 0;
            for (int d = 1; d < 8; ++d) out_tree.anc[0][d] = 0;
        } else {
            out_tree.mask[b] = (uint16_t) (out_tree.mask[(int) par] | (1u << b));
            for (int d = 0; d < (int) dep; ++d) out_tree.anc[b][d] = out_tree.anc[(int) par][d];
            out_tree.anc[b][(int) dep] = (int8_t) b;
            for (int d = (int) dep + 1; d < 8; ++d) out_tree.anc[b][d] = 0;
        }
        out_tree.gdn_anc[b][0] = (dep >= 3) ? out_tree.anc[b][dep - 3] : (int8_t) (dep - 3);
        out_tree.gdn_anc[b][1] = (dep >= 2) ? out_tree.anc[b][dep - 2] : (int8_t) (dep - 2);
        out_tree.gdn_anc[b][2] = (dep >= 1) ? out_tree.anc[b][dep - 1] : (int8_t) (dep - 1);
        out_tree.ple_anc[b][0] = (dep >= 9) ? out_tree.anc[b][dep - 9] : (int8_t) (dep - 9);
        out_tree.ple_anc[b][1] = (dep >= 6) ? out_tree.anc[b][dep - 6] : (int8_t) (dep - 6);
        out_tree.ple_anc[b][2] = (dep >= 3) ? out_tree.anc[b][dep - 3] : (int8_t) (dep - 3);
    }
    out_tree.is_linear = (int8_t) is_lin;
}

/// Compact 448-byte GPU-resident pre-order DFS tree descriptor for B <= 16 speculative tree verify.
struct alignas(16) PolyTreeSpec16 {
    static constexpr int kMaxN = 16;

    uint8_t  n;               ///< number of nodes in tree (1..16)
    uint8_t  is_linear;       ///< 1 iff linear chain 0->1->...->n-1
    uint8_t  max_branch_slot; ///< number of branching nodes assigned slots (0..7, <= floor((16-1)/2))
    uint8_t  _pad[5];
    int8_t   parent[16];      ///< parent DFS index (-1 for root 0; parent[b] < b for b > 0)
    uint8_t  depth[16];       ///< depth from root 0 (0..15)
    int8_t   branch_slot[16]; ///< >= 0 (0..6) iff node has >= 2 children (TGSM/SMEM GDN checkpoint slot), else -1
    uint16_t mask[16];        ///< ancestor bitmask: bit a set iff a is ancestor of b or a == b
    uint8_t  anc[16][16];     ///< anc[b][d] = DFS index at depth d on path root..b (0 <= d <= depth[b])
    int8_t   gdn_anc[16][3];  ///< GDN conv4 lags 3, 2, 1 (<0: past[3+idx]; >=0: raw_qkv[idx])
    int8_t   ple_anc[16][3];  ///< PLE conv4 dil=3 lags 9, 6, 3 (<0: hist[9+idx]; >=0: conv_in[idx])
    uint8_t  _tail_pad[8];
};
static_assert(sizeof(PolyTreeSpec16) == 448, "PolyTreeSpec16 size mismatch");
static_assert(offsetof(PolyTreeSpec16, n) == 0, "PolyTreeSpec16::n offset mismatch");
static_assert(offsetof(PolyTreeSpec16, is_linear) == 1, "PolyTreeSpec16::is_linear offset mismatch");
static_assert(offsetof(PolyTreeSpec16, max_branch_slot) == 2, "PolyTreeSpec16::max_branch_slot offset mismatch");
static_assert(offsetof(PolyTreeSpec16, _pad) == 3, "PolyTreeSpec16::_pad offset mismatch");
static_assert(offsetof(PolyTreeSpec16, parent) == 8, "PolyTreeSpec16::parent offset mismatch");
static_assert(offsetof(PolyTreeSpec16, depth) == 24, "PolyTreeSpec16::depth offset mismatch");
static_assert(offsetof(PolyTreeSpec16, branch_slot) == 40, "PolyTreeSpec16::branch_slot offset mismatch");
static_assert(offsetof(PolyTreeSpec16, mask) == 56, "PolyTreeSpec16::mask offset mismatch");
static_assert(offsetof(PolyTreeSpec16, anc) == 88, "PolyTreeSpec16::anc offset mismatch");
static_assert(offsetof(PolyTreeSpec16, gdn_anc) == 344, "PolyTreeSpec16::gdn_anc offset mismatch");
static_assert(offsetof(PolyTreeSpec16, ple_anc) == 392, "PolyTreeSpec16::ple_anc offset mismatch");
static_assert(offsetof(PolyTreeSpec16, _tail_pad) == 440, "PolyTreeSpec16::_tail_pad offset mismatch");

/// Discrete ICB-friendly Tree16 verification buckets and all-cached Apple10 initial latency ratios (relative to N=8).
static constexpr int kTree16Buckets[5] = {4, 6, 8, 12, 16};
static constexpr double kTree16InitScale[5] = {0.86, 0.93, 1.00, 1.07, 1.15};

inline int tree16_bucket_index(int sz) noexcept {
    for (int i = 0; i < 5; ++i) {
        if (kTree16Buckets[i] == sz) return i;
    }
    return -1;
}

inline int poly_tree16_max_depth(const PolyTreeSpec16& ts, int t = PolyTreeSpec16::kMaxN) noexcept {
    const int lim = std::min({t, (int) ts.n, PolyTreeSpec16::kMaxN});
    int md = 0;
    for (int b = 0; b < lim; ++b) {
        const int d = (int) ts.depth[b];
        if (d > md) md = d;
    }
    return md;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void fill_linear_poly_tree16(PolyTreeSpec16* out, int n) {
    if (!out) return;
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    out->n = (uint8_t) n;
    out->is_linear = 1;
    out->max_branch_slot = 0;
    for (int i = 0; i < 5; ++i) out->_pad[i] = 0;
    for (int i = 0; i < 8; ++i) out->_tail_pad[i] = 0;
    for (int b = 0; b < 16; ++b) {
        if (b >= n) {
            out->parent[b] = (int8_t) -1;
            out->depth[b] = (uint8_t) 0;
            out->branch_slot[b] = (int8_t) -1;
            out->mask[b] = 0u;
            for (int d = 0; d < 16; ++d) out->anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) out->gdn_anc[b][k] = (int8_t) -1;
            for (int k = 0; k < 3; ++k) out->ple_anc[b][k] = (int8_t) -1;
            continue;
        }
        out->parent[b] = (b == 0) ? (int8_t) -1 : (int8_t) (b - 1);
        out->depth[b] = (uint8_t) b;
        out->branch_slot[b] = (int8_t) -1;
        out->mask[b] = (uint16_t) ((1u << (b + 1)) - 1u);
        for (int d = 0; d < 16; ++d) out->anc[b][d] = (d <= b) ? (uint8_t) d : (uint8_t) 0;
        out->gdn_anc[b][0] = (int8_t) (b - 3);
        out->gdn_anc[b][1] = (int8_t) (b - 2);
        out->gdn_anc[b][2] = (int8_t) (b - 1);
        out->ple_anc[b][0] = (int8_t) (b - 9);
        out->ple_anc[b][1] = (int8_t) (b - 6);
        out->ple_anc[b][2] = (int8_t) (b - 3);
    }
}

/// Renumber any connected rooted tree of `n` nodes (1..16, root 0 with `raw_parent[0] == -1`)
/// into canonical spine-first pre-order DFS order, populating `out` and optional `old_to_new` / `new_to_old`.
inline void rebuild_poly_tree16_dfs(const int8_t* raw_parent, int n, PolyTreeSpec16* out,
                                    int* old_to_new = nullptr, int* new_to_old = nullptr) {
    if (!out || !raw_parent) return;
    if (n < 1) n = 1;
    if (n > 16) n = 16;

    int ch[16][16] = {};
    int ch_cnt[16] = {};
    for (int r = 1; r < n; ++r) {
        const int p = (int) raw_parent[r];
        if (p >= 0 && p < n && p != r) ch[p][ch_cnt[p]++] = r;
    }

    int stk[16] = {};
    int dfs_to_raw[16] = {};
    int raw_to_dfs[16] = {};
    bool visited[16] = {};
    for (int i = 0; i < 16; ++i) raw_to_dfs[i] = -1;
    int top = 0, n_dfs = 0;
    stk[top++] = 0;
    visited[0] = true;
    while (top > 0) {
        const int r = stk[--top];
        raw_to_dfs[r] = n_dfs;
        dfs_to_raw[n_dfs] = r;
        ++n_dfs;
        for (int i = ch_cnt[r] - 1; i >= 0; --i) {
            const int c = ch[r][i];
            if (!visited[c]) {
                visited[c] = true;
                stk[top++] = c;
            }
        }
    }

    if (old_to_new) {
        for (int r = 0; r < n; ++r) old_to_new[r] = raw_to_dfs[r];
    }
    if (new_to_old) {
        for (int b = 0; b < n_dfs; ++b) new_to_old[b] = dfs_to_raw[b];
    }

    out->n = (uint8_t) n_dfs;
    for (int i = 0; i < 5; ++i) out->_pad[i] = 0;
    for (int i = 0; i < 8; ++i) out->_tail_pad[i] = 0;
    int next_bslot = 0;
    int is_lin = 1;
    for (int b = 0; b < 16; ++b) {
        if (b >= n_dfs) {
            out->parent[b] = (int8_t) -1;
            out->depth[b] = (uint8_t) 0;
            out->branch_slot[b] = (int8_t) -1;
            out->mask[b] = 0u;
            for (int d = 0; d < 16; ++d) out->anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) out->gdn_anc[b][k] = (int8_t) -1;
            for (int k = 0; k < 3; ++k) out->ple_anc[b][k] = (int8_t) -1;
            continue;
        }
        const int r = dfs_to_raw[b];
        const int8_t par = (b == 0) ? (int8_t) -1 : (int8_t) raw_to_dfs[(int) raw_parent[r]];
        const int dep = (b == 0) ? 0 : ((int) out->depth[(int) par] + 1);
        out->parent[b] = par;
        out->depth[b] = (uint8_t) dep;
        if (b > 0 && (int) par != b - 1) is_lin = 0;
        out->branch_slot[b] = (ch_cnt[r] >= 2) ? (int8_t) (next_bslot++) : (int8_t) -1;
        if (b == 0) {
            out->mask[0] = 1u;
            out->anc[0][0] = 0;
            for (int d = 1; d < 16; ++d) out->anc[0][d] = 0;
        } else {
            out->mask[b] = (uint16_t) (out->mask[(int) par] | (1u << b));
            for (int d = 0; d < dep; ++d) out->anc[b][d] = out->anc[(int) par][d];
            out->anc[b][dep] = (uint8_t) b;
            for (int d = dep + 1; d < 16; ++d) out->anc[b][d] = 0;
        }
        out->gdn_anc[b][0] = (dep >= 3) ? (int8_t) out->anc[b][dep - 3] : (int8_t) (dep - 3);
        out->gdn_anc[b][1] = (dep >= 2) ? (int8_t) out->anc[b][dep - 2] : (int8_t) (dep - 2);
        out->gdn_anc[b][2] = (dep >= 1) ? (int8_t) out->anc[b][dep - 1] : (int8_t) (dep - 1);
        out->ple_anc[b][0] = (dep >= 9) ? (int8_t) out->anc[b][dep - 9] : (int8_t) (dep - 9);
        out->ple_anc[b][1] = (dep >= 6) ? (int8_t) out->anc[b][dep - 6] : (int8_t) (dep - 6);
        out->ple_anc[b][2] = (dep >= 3) ? (int8_t) out->anc[b][dep - 3] : (int8_t) (dep - 3);
    }
    out->is_linear = (uint8_t) is_lin;
    out->max_branch_slot = (uint8_t) next_bslot;
}

}  // namespace strata::poly
