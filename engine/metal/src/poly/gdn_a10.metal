// metal/src/poly/gdn_a10.metal - Opt-in Apple10 fused GDN decode kernels with lock-free
// last-TG-per-head coherent epilogue emitting FP16 directly for dense_a10 B.wo.
//
// Kernels:
//  - poly_a10_gdn_fused_ro_p8       (P=8, 1-dispatch RO verify: conv4+SiLU+L2+gates+state+RMSNorm+sigmoid->FP16)
//  - poly_a10_gdn_fused_ro_p16      (P=16, 1-dispatch RO verify variant for P=8 vs P=16 A/B)
//  - poly_a10_gdn_fused_ro_seqs_p8      (P=8, 1-dispatch multi-seq RO verify -> direct FP16 for B.wo)
//  - poly_a10_gdn_fused_ro_seqs_p16     (P=16, 1-dispatch multi-seq RO verify variant)
//  - poly_a10_gdn_fused_ro_seqs_tree_p16     (P=16, 1-dispatch multi-seq mini-tree B<=8, max_branch_nodes<=2, TGSM)
//  - poly_a10_gdn_fused_ro_seqs_tree_p32     (P=32, 1-dispatch multi-seq mini-tree B<=8, max_branch_nodes<=2, TGSM)
//  - poly_a10_gdn_fused_ro_seqs_tree1_ct_p8  (P=8,  max_branch_nodes<=1, state+conv TGSM, 12,516 B, champion M<=4)
//  - poly_a10_gdn_fused_ro_seqs_tree2_p8     (P=8,  max_branch_nodes<=2, state TGSM + conv regs, 17,444 B, champion M>=5)
//  - poly_a10_gdn_state_out_h_ro_p16  (P=16, 2-dispatch Option A2 RO state+RMSNorm+sigmoid->FP16)
//  - poly_a10_gdn_state_out_h_mut_p16 (P=16, 2-dispatch Option A2 mutable state+RMSNorm+sigmoid->FP16)
//  - q4_gdn_commit_all_layers_v2_kernel (#ifdef STRATA_GDN_COMMIT_V2: vectorized P=8 float4 commit, poly_gdn_commit_v2)
//  - poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm, poly_a10_gdn_adjoint_s2_v2_p16
//    (#ifdef STRATA_GDN_ADJOINT: opt-in read-only adjoint query back-prop Tree16/linear kernels, poly_gdn_adjoint)
#include <metal_stdlib>
using namespace metal;

#ifdef STRATA_GDN_BF16
inline ushort gdn_f32_to_bf16_rtne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

inline bfloat4 gdn_f32x4_to_bf16x4_rtne(float4 v) {
    const uint4 u = as_type<uint4>(v);
    const bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const uint4 r = (u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u;
    return as_type<bfloat4>(ushort4(select(r, uint4(0x7FC0u), is_nan)));
}
#endif

template <bool STATE_BF16>
inline float gdn_state_load(device const float* state_base, ulong elem_idx) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float(reinterpret_cast<device const bfloat*>(state_base)[elem_idx]);
    }
#endif
    return state_base[elem_idx];
}

template <bool STATE_BF16>
inline float4 gdn_state_load4(device const float* state_base, ulong row_off, uint lane) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        return float4(reinterpret_cast<device const bfloat4*>(
            reinterpret_cast<device const bfloat*>(state_base) + row_off)[lane]);
    }
#endif
    return reinterpret_cast<device const float4*>(state_base + row_off)[lane];
}

template <bool STATE_BF16>
inline void gdn_state_store(device float* state_base, ulong elem_idx, float v) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        reinterpret_cast<device ushort*>(state_base)[elem_idx] = gdn_f32_to_bf16_rtne(v);
        return;
    }
#endif
    state_base[elem_idx] = v;
}

template <bool STATE_BF16>
inline void gdn_state_store4(device float* state_base, ulong row_off, uint lane, float4 v) {
#ifdef STRATA_GDN_BF16
    if (STATE_BF16) {
        reinterpret_cast<device bfloat4*>(
            reinterpret_cast<device bfloat*>(state_base) + row_off)[lane] = gdn_f32x4_to_bf16x4_rtne(v);
        return;
    }
#endif
    reinterpret_cast<device float4*>(state_base + row_off)[lane] = v;
}

#ifndef STRATA_GDN_COMMIT_V2

struct alignas(16) GdnA10PolyTreeSpec {
    char   n;
    char   is_linear;
    char   _pad[6];
    char   parent[8];
    char   depth[8];
    char   branch_slot[8];
    ushort mask[8];
    char   anc[8][8];
    char   gdn_anc[8][3];
    char   ple_anc[8][3];
};
static_assert(sizeof(GdnA10PolyTreeSpec) == 160, "GdnA10PolyTreeSpec size mismatch");

struct alignas(16) GdnA10PolyTreeSpec16 {
    uchar  n;
    uchar  is_linear;
    uchar  max_branch_slot;
    uchar  _pad[5];
    char   parent[16];
    uchar  depth[16];
    char   branch_slot[16];
    ushort mask[16];
    uchar  anc[16][16];
    char   gdn_anc[16][3];
    char   ple_anc[16][3];
    uchar  _tail_pad[8];
};
static_assert(sizeof(GdnA10PolyTreeSpec16) == 448, "GdnA10PolyTreeSpec16 size mismatch");

struct GdnA10Args {
    device const float* qkv_gate;             // [rows, conv_dim + d_inner]
    device const float* beta_alpha;           // [rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4]
    device const float* past;                 // [conv_dim, 3] (read-only)
    device float* ro_raw_qkv;                 // [rows, conv_dim] (W in fused_ro)
    device float* ro_qkv;                     // [rows, conv_dim] (W in fused_ro, R in state_out_h)
    device float* ro_alpha;                   // [rows, v_heads]  (W in fused_ro, R in state_out_h)
    device float* ro_beta;                    // [rows, v_heads]  (W in fused_ro, R in state_out_h)
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device float* state;                      // [v_heads, 128, 128] (R in RO, RW in mut)
    device const float* o_norm;               // [128]
    coherent(device) device float* gated_io;  // [rows, d_inner] (coherent intermediate)
    device half* out_xh;                      // [rows, d_inner] (FP16 output for B.wo)
    device atomic_uint* head_done;            // [>= v_heads * head_done_stride] zero-initialized per-head counter
    device const GdnA10PolyTreeSpec16* d_tree;// optional Tree16 spec (poly_a10_gdn_state_out_h_ro_tree16_p32)
    int v_heads;
    int k_heads;
    int rows;
    int conv_dim;
    float eps;
    uint head_done_stride;
};
static_assert(sizeof(GdnA10Args) == 152, "GdnA10Args size mismatch");

struct GdnA10RoSeqsArgs {
    device const float* qkv_gate;             // [total_rows, conv_dim + d_inner]
    device const float* beta_alpha;           // [total_rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4]
    device float* ro_raw_qkv;                 // [total_rows, conv_dim]
    device float* ro_qkv;                     // [total_rows, conv_dim]
    device float* ro_alpha;                   // [total_rows, v_heads]
    device float* ro_beta;                    // [total_rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device const float* o_norm;               // [128]
    coherent(device) device float* gated_io;  // [total_rows, d_inner]
    device half* out_xh;                      // [total_rows, d_inner]
    device atomic_uint* head_done;            // [>= n_seqs * v_heads] zero-initialized per-(seq,head) counter
    device const float* past[64];             // [conv_dim, 3] per seq (read-only)
    device const float* state[64];            // [v_heads, 128, 128] per seq (read-only)
    int first[64];
    int rows[64];
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
};
static_assert(sizeof(GdnA10RoSeqsArgs) == 1664, "GdnA10RoSeqsArgs size mismatch");
static_assert(sizeof(GdnA10RoSeqsArgs) < 4096, "GdnA10RoSeqsArgs exceeds Metal setBytes limit");

struct GdnA10RoSeqsTreeArgs {
    device const float* qkv_gate;             // [total_rows, conv_dim + d_inner]
    device const float* beta_alpha;           // [total_rows, 2 * v_heads]
    device const float* conv_w;               // [conv_dim, 4]
    device float* ro_raw_qkv;                 // [total_rows, conv_dim]
    device float* ro_qkv;                     // [total_rows, conv_dim]
    device float* ro_alpha;                   // [total_rows, v_heads]
    device float* ro_beta;                    // [total_rows, v_heads]
    device const float* dt;                   // [v_heads]
    device const float* a_vec;                // [v_heads]
    device const float* o_norm;               // [128]
    coherent(device) device float* gated_io;  // [total_rows, d_inner]
    device half* out_xh;                      // [total_rows, d_inner]
    device atomic_uint* head_done;            // [>= n_seqs * v_heads] zero-initialized per-(seq,head) counter
    device const float* past[64];             // [conv_dim, 3] per seq (read-only)
    device const float* state[64];            // [v_heads, 128, 128] per seq (read-only)
    int first[64];
    int rows[64];
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    device const GdnA10PolyTreeSpec* d_trees; // array indexed by tree_idx[si] (max_branch_nodes <= 2)
    int tree_idx[64];
};
static_assert(sizeof(GdnA10RoSeqsTreeArgs) == 1928, "GdnA10RoSeqsTreeArgs size mismatch");
static_assert(sizeof(GdnA10RoSeqsTreeArgs) < 4096, "GdnA10RoSeqsTreeArgs exceeds Metal setBytes limit");

inline float gdn_a10_sig(float x) {
    return 1.0f / (1.0f + exp(-x));
}

#if !defined(STRATA_GDN_ADJOINT) && !defined(STRATA_GDN_ADJOINT_SEQS)

// Lock-free last-TG-per-head coherent epilogue: every TG flushes its Phase 1 gated_io writes and
// increments head_done[h]; the unique P-th arriving TG computes per-head 128-dim RMSNorm + o_norm *
// sigmoid(z) -> clamped FP16 out_xh for all rows, then resets head_done[h] to 0.
// Double-buffers s_part[0..3] / s_part[4..7] across rows to halve TG barriers (rows + 1 vs 2*rows + 1).
template <int P>
inline void gdn_a10_epilogue_half(constant GdnA10Args& a, int h, uint tid,
                                  threadgroup float* s_part, threadgroup uint& s_is_last) {
    const uint hd_slot = uint(h) * a.head_done_stride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const int rows = a.rows;
    const int d_inner = a.v_heads * 128;
    const int conv_dim = a.conv_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float o_w = a.o_norm[tid];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    for (int t = 0; t < rows; ++t) {
        const ulong out_idx = ulong(t) * ulong(d_inner) + ulong(h) * 128ul + ulong(tid);
        const float o = a.gated_io[out_idx];
        threadgroup float* part = s_part + ((t & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float z = a.qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h) * 128ul + ulong(tid)];
        const float y = o * rsqrt(os / 128.0f + eps) * o_w * gdn_a10_sig(z);
        a.out_xh[out_idx] = half(clamp(y, -65504.0f, 65504.0f));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

// Kernel A: 1-dispatch fused RO verify GDN decode (s_dim == 128, conv_k == 4, rows in 1..32).
// Grid: {v_heads * P, 1, 1}, Threads: 128 (4 SGs x 32 lanes).
// P=8: 16 cols/TG (J_PER_SG=4, 16 state regs/lane). P=16: 8 cols/TG (J_PER_SG=2, 8 state regs/lane).
template <int P, bool STATE_BF16 = false>
kernel void poly_a10_gdn_fused_ro(constant GdnA10Args& a [[buffer(0)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float q_scale = rsqrt(128.0f);

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;
    const bool write_qk_ro = (h == hk && p == 0);

    // Preload Q and K conv4 weights + read-only history for thread tid (d = 0..127).
    const int cq = hk * DIM + int(tid);
    const int ck = (k_heads + hk) * DIM + int(tid);
    device const float* wc_q = a.conv_w + ulong(cq) * 4ul;
    device const float* st_q = a.past + ulong(cq) * 3ul;
    const float qw0 = wc_q[0], qw1 = wc_q[1], qw2 = wc_q[2], qw3 = wc_q[3];
    float qs0 = st_q[0], qs1 = st_q[1], qs2 = st_q[2];

    device const float* wc_k = a.conv_w + ulong(ck) * 4ul;
    device const float* st_k = a.past + ulong(ck) * 3ul;
    const float kw0 = wc_k[0], kw1 = wc_k[1], kw2 = wc_k[2], kw3 = wc_k[3];
    float ks0 = st_k[0], ks1 = st_k[1], ks2 = st_k[2];

    // Preload V conv4 weights + read-only history on lanes 0..J_PER_SG-1 (zero-redundancy per V column).
    const int cv = (2 * k_heads + h) * DIM + j_sg0 + int(lane);
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    if (lane < uint(J_PER_SG)) {
        device const float* wc_v = a.conv_w + ulong(cv) * 4ul;
        device const float* st_v = a.past + ulong(cv) * 3ul;
        vw0 = wc_v[0]; vw1 = wc_v[1]; vw2 = wc_v[2]; vw3 = wc_v[3];
        vs0 = st_v[0]; vs1 = st_v[1]; vs2 = st_v[2];
    }

    const float dt_h = a.dt[h];
    const float a_h = a.a_vec[h];

    // Preload this SG's J_PER_SG state columns [h, j, 0..127] into registers (read-only on S.s).
    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = gdn_state_load<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    // Phase 1: per-row streaming conv4 + SiLU + L2 norm + alpha/beta gates + state recurrence.
    for (int t = 0; t < rows; ++t) {
        const ulong qg_row = ulong(t) * qg_stride;
        const ulong qkv_row = ulong(t) * ulong(conv_dim);

        const float qr = a.qkv_gate[qg_row + ulong(cq)];
        const float kr = a.qkv_gate[qg_row + ulong(ck)];
        if (write_qk_ro) {
            a.ro_raw_qkv[qkv_row + ulong(cq)] = qr;
            a.ro_raw_qkv[qkv_row + ulong(ck)] = kr;
        }
        const float qsum = qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qr * qw3;
        qs0 = qs1; qs1 = qs2; qs2 = qr;
        float qy = qsum * gdn_a10_sig(qsum);

        const float ksum = ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kr * kw3;
        ks0 = ks1; ks1 = ks2; ks2 = kr;
        float ky = ksum * gdn_a10_sig(ksum);

        // Joint Q and K 128-dim L2 norms (matches block_sum_128 reduction order bit-for-bit).
        const float qss_sg = simd_sum(qy * qy);
        const float kss_sg = simd_sum(ky * ky);
        if (lane == 0u) {
            s_part[sg] = qss_sg;
            s_part[4u + sg] = kss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        const float kss = s_part[4] + s_part[5] + s_part[6] + s_part[7];
        qy *= rsqrt(qss + eps);
        qy *= q_scale;
        ky *= rsqrt(kss + eps);
        if (write_qk_ro) {
            a.ro_qkv[qkv_row + ulong(cq)] = qy;
            a.ro_qkv[qkv_row + ulong(ck)] = ky;
        }
        s_q[tid] = qy;
        s_k[tid] = ky;

        // V conv4 + SiLU + RO stash (each V column owned by exactly one lane in the grid).
        float vy_lane = 0.0f;
        if (lane < uint(J_PER_SG)) {
            const float vr = a.qkv_gate[qg_row + ulong(cv)];
            a.ro_raw_qkv[qkv_row + ulong(cv)] = vr;
            const float vsum = vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vr * vw3;
            vs0 = vs1; vs1 = vs2; vs2 = vr;
            vy_lane = vsum * gdn_a10_sig(vsum);
            a.ro_qkv[qkv_row + ulong(cv)] = vy_lane;
        }

        // Alpha (decay) and beta (share) gates for head h.
        device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
        const float raw_b = ba[h];
        const float raw_a = ba[v_heads + h];
        const float g = raw_a + dt_h;
        const float dc = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
        const float sh = gdn_a10_sig(raw_b);
        if (p == 0 && tid == 0u) {
            const ulong ab_idx = ulong(t) * ulong(v_heads) + ulong(h);
            a.ro_alpha[ab_idx] = dc;
            a.ro_beta[ab_idx] = sh;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = s_q[lane + uint(k) * 32u];
            kk[k] = s_k[lane + uint(k) * 32u];
        }

        const ulong out_row_h = ulong(t) * ulong(d_inner) + ulong(h) * 128ul;
#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const float v_val = simd_broadcast(vy_lane, ushort(m));
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j_sg0 + m)] = o;
            }
        }
    }

    // Phase 2: lock-free last-TG-per-head coherent epilogue -> FP16 out_xh.
    gdn_a10_epilogue_half<P>(a, h, tid, s_part, s_is_last);
}

// Kernel B: 2-dispatch Option A2 state recurrence + coherent RMSNorm + sigmoid -> FP16 out_xh.
// Runs after q4_gdn_conv_l2_gates[_ro]_kernel (reads a.ro_qkv, a.ro_alpha, a.ro_beta).
// Grid: {v_heads * P, 1, 1}, Threads: 128 (4 SGs x 32 lanes).
template <int P, bool RO, bool STATE_BF16 = false>
kernel void poly_a10_gdn_state_out_h(constant GdnA10Args& a [[buffer(0)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;

    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = gdn_state_load<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    for (int t = 0; t < rows; ++t) {
        device const float* x = a.ro_qkv + ulong(t) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = x[ulong(hk) * 128ul + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * 128ul + lane + uint(k) * 32u];
        }
        const float dc = a.ro_alpha[ulong(t) * ulong(v_heads) + ulong(h)];
        const float sh = a.ro_beta[ulong(t) * ulong(v_heads) + ulong(h)];
        const ulong out_row_h = ulong(t) * d_inner + ulong(h) * 128ul;

#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const int j = j_sg0 + m;
            const float v_val = x[2ul * keys + ulong(h) * 128ul + ulong(j)];
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j)] = o;
            }
        }
    }

    if (!RO) {
#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const int j = j_sg0 + m;
            const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                gdn_state_store<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u), c[m][k]);
            }
        }
    }

    gdn_a10_epilogue_half<P>(a, h, tid, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_fused_ro_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro<8, true>) poly_a10_gdn_fused_ro<8, true>;

template [[host_name("poly_a10_gdn_fused_ro_p16_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro<16, true>) poly_a10_gdn_fused_ro<16, true>;

template [[host_name("poly_a10_gdn_state_out_h_ro_p16_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h<16, true, true>) poly_a10_gdn_state_out_h<16, true, true>;

template [[host_name("poly_a10_gdn_state_out_h_mut_p16_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h<16, false, true>) poly_a10_gdn_state_out_h<16, false, true>;
#else
template [[host_name("poly_a10_gdn_fused_ro_p8")]]
kernel decltype(poly_a10_gdn_fused_ro<8, false>) poly_a10_gdn_fused_ro<8, false>;

template [[host_name("poly_a10_gdn_fused_ro_p16")]]
kernel decltype(poly_a10_gdn_fused_ro<16, false>) poly_a10_gdn_fused_ro<16, false>;

template [[host_name("poly_a10_gdn_state_out_h_ro_p16")]]
kernel decltype(poly_a10_gdn_state_out_h<16, true, false>) poly_a10_gdn_state_out_h<16, true, false>;

template [[host_name("poly_a10_gdn_state_out_h_mut_p16")]]
kernel decltype(poly_a10_gdn_state_out_h<16, false, false>) poly_a10_gdn_state_out_h<16, false, false>;
#endif

// Lock-free last-TG-per-(seq,head) coherent epilogue for multi-seq RO verify -> FP16 out_xh.
template <int P>
inline void gdn_a10_epilogue_half_seqs(constant GdnA10RoSeqsArgs& a, int si, int h, int first, int srows,
                                       uint tid, threadgroup float* s_part, threadgroup uint& s_is_last) {
    const int hd_idx = si * a.v_heads + h;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_idx], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const int d_inner = a.v_heads * 128;
    const int conv_dim = a.conv_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float o_w = a.o_norm[tid];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong out_idx = ulong(t) * ulong(d_inner) + ulong(h) * 128ul + ulong(tid);
        const float o = a.gated_io[out_idx];
        threadgroup float* part = s_part + ((t_loc & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float z = a.qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h) * 128ul + ulong(tid)];
        const float y = o * rsqrt(os / 128.0f + eps) * o_w * gdn_a10_sig(z);
        a.out_xh[out_idx] = half(clamp(y, -65504.0f, 65504.0f));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_idx], 0u, memory_order_relaxed);
    }
}

template <int P>
inline void gdn_a10_epilogue_half_seqs_tree(constant GdnA10RoSeqsTreeArgs& a, int si, int h, int first, int srows,
                                            uint tid, threadgroup float* s_part, threadgroup uint& s_is_last) {
    const int hd_idx = si * a.v_heads + h;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_idx], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const int d_inner = a.v_heads * 128;
    const int conv_dim = a.conv_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float o_w = a.o_norm[tid];
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong out_idx = ulong(t) * ulong(d_inner) + ulong(h) * 128ul + ulong(tid);
        const float o = a.gated_io[out_idx];
        threadgroup float* part = s_part + ((t_loc & 1) << 2);
        const float sq = simd_sum(o * o);
        if (lane == 0u) part[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float os = part[0] + part[1] + part[2] + part[3];
        const float z = a.qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h) * 128ul + ulong(tid)];
        const float y = o * rsqrt(os / 128.0f + eps) * o_w * gdn_a10_sig(z);
        a.out_xh[out_idx] = half(clamp(y, -65504.0f, 65504.0f));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_idx], 0u, memory_order_relaxed);
    }
}

// Kernel C: 1-dispatch multi-sequence fused RO verify GDN decode (s_dim == 128, conv_k == 4, total_rows in 1..32).
// Grid: {v_heads * P, n_seqs, 1}, Threads: 128 (4 SGs x 32 lanes).
// Exact same fused conv+L2+gates+state-scan math as poly_a10_gdn_fused_ro<P>, reading per-seq past[si]/state[si],
// writing flat outputs at row t = first[si] + t_loc, and emitting direct FP16 out_xh via head_done[si*v_heads + h].
template <int P, bool STATE_BF16 = false>
kernel void poly_a10_gdn_fused_ro_seqs(constant GdnA10RoSeqsArgs& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0) return;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float q_scale = rsqrt(128.0f);

    const int h = int(tg.x) / P;
    const int p = int(tg.x) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;
    const bool write_qk_ro = (h == hk && p == 0);

    device const float* seq_past = a.past[si];
    device const float* seq_state = a.state[si];

    // Preload Q and K conv4 weights + read-only history for thread tid (d = 0..127).
    const int cq = hk * DIM + int(tid);
    const int ck = (k_heads + hk) * DIM + int(tid);
    device const float* wc_q = a.conv_w + ulong(cq) * 4ul;
    device const float* st_q = seq_past + ulong(cq) * 3ul;
    const float qw0 = wc_q[0], qw1 = wc_q[1], qw2 = wc_q[2], qw3 = wc_q[3];
    float qs0 = st_q[0], qs1 = st_q[1], qs2 = st_q[2];

    device const float* wc_k = a.conv_w + ulong(ck) * 4ul;
    device const float* st_k = seq_past + ulong(ck) * 3ul;
    const float kw0 = wc_k[0], kw1 = wc_k[1], kw2 = wc_k[2], kw3 = wc_k[3];
    float ks0 = st_k[0], ks1 = st_k[1], ks2 = st_k[2];

    // Preload V conv4 weights + read-only history on lanes 0..J_PER_SG-1 (zero-redundancy per V column).
    const int cv = (2 * k_heads + h) * DIM + j_sg0 + int(lane);
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    if (lane < uint(J_PER_SG)) {
        device const float* wc_v = a.conv_w + ulong(cv) * 4ul;
        device const float* st_v = seq_past + ulong(cv) * 3ul;
        vw0 = wc_v[0]; vw1 = wc_v[1]; vw2 = wc_v[2]; vw3 = wc_v[3];
        vs0 = st_v[0]; vs1 = st_v[1]; vs2 = st_v[2];
    }

    const float dt_h = a.dt[h];
    const float a_h = a.a_vec[h];

    // Preload this SG's J_PER_SG state columns [h, j, 0..127] into registers (read-only on seq_state).
    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = gdn_state_load<STATE_BF16>(seq_state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    // Phase 1: per-row streaming conv4 + SiLU + L2 norm + alpha/beta gates + state recurrence.
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong qg_row = ulong(t) * qg_stride;
        const ulong qkv_row = ulong(t) * ulong(conv_dim);

        const float qr = a.qkv_gate[qg_row + ulong(cq)];
        const float kr = a.qkv_gate[qg_row + ulong(ck)];
        if (write_qk_ro) {
            a.ro_raw_qkv[qkv_row + ulong(cq)] = qr;
            a.ro_raw_qkv[qkv_row + ulong(ck)] = kr;
        }
        const float qsum = qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qr * qw3;
        qs0 = qs1; qs1 = qs2; qs2 = qr;
        float qy = qsum * gdn_a10_sig(qsum);

        const float ksum = ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kr * kw3;
        ks0 = ks1; ks1 = ks2; ks2 = kr;
        float ky = ksum * gdn_a10_sig(ksum);

        // Joint Q and K 128-dim L2 norms (matches block_sum_128 reduction order bit-for-bit).
        const float qss_sg = simd_sum(qy * qy);
        const float kss_sg = simd_sum(ky * ky);
        if (lane == 0u) {
            s_part[sg] = qss_sg;
            s_part[4u + sg] = kss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        const float kss = s_part[4] + s_part[5] + s_part[6] + s_part[7];
        qy *= rsqrt(qss + eps);
        qy *= q_scale;
        ky *= rsqrt(kss + eps);
        if (write_qk_ro) {
            a.ro_qkv[qkv_row + ulong(cq)] = qy;
            a.ro_qkv[qkv_row + ulong(ck)] = ky;
        }
        s_q[tid] = qy;
        s_k[tid] = ky;

        // V conv4 + SiLU + RO stash (each V column owned by exactly one lane in the sequence grid).
        float vy_lane = 0.0f;
        if (lane < uint(J_PER_SG)) {
            const float vr = a.qkv_gate[qg_row + ulong(cv)];
            a.ro_raw_qkv[qkv_row + ulong(cv)] = vr;
            const float vsum = vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vr * vw3;
            vs0 = vs1; vs1 = vs2; vs2 = vr;
            vy_lane = vsum * gdn_a10_sig(vsum);
            a.ro_qkv[qkv_row + ulong(cv)] = vy_lane;
        }

        // Alpha (decay) and beta (share) gates for head h.
        device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
        const float raw_b = ba[h];
        const float raw_a = ba[v_heads + h];
        const float g = raw_a + dt_h;
        const float dc = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
        const float sh = gdn_a10_sig(raw_b);
        if (p == 0 && tid == 0u) {
            const ulong ab_idx = ulong(t) * ulong(v_heads) + ulong(h);
            a.ro_alpha[ab_idx] = dc;
            a.ro_beta[ab_idx] = sh;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = s_q[lane + uint(k) * 32u];
            kk[k] = s_k[lane + uint(k) * 32u];
        }

        const ulong out_row_h = ulong(t) * ulong(d_inner) + ulong(h) * 128ul;
#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const float v_val = simd_broadcast(vy_lane, ushort(m));
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j_sg0 + m)] = o;
            }
        }
    }

    // Phase 2: lock-free last-TG-per-(seq,head) coherent epilogue -> FP16 out_xh.
    gdn_a10_epilogue_half_seqs<P>(a, si, h, first, srows, tid, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_fused_ro_seqs_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs<8, true>) poly_a10_gdn_fused_ro_seqs<8, true>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_p16_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs<16, true>) poly_a10_gdn_fused_ro_seqs<16, true>;
#else
template [[host_name("poly_a10_gdn_fused_ro_seqs_p8")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs<8, false>) poly_a10_gdn_fused_ro_seqs<8, false>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_p16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs<16, false>) poly_a10_gdn_fused_ro_seqs<16, false>;
#endif

// Kernel C-Tree: 1-dispatch multi-sequence mini-tree fused RO verify GDN decode (s_dim == 128, conv_k == 4,
// rows[si] in 1..8, max_branch_nodes <= 2 per sequence).
// Grid: {v_heads * P, n_seqs, 1}, Threads: 128 (4 SGs x 32 lanes).
// All variants store state checkpoints in threadgroup s_branch_c[MAX_BRANCH][J_PER_SG][4][128] (0 extra barriers):
//   tree1_ct_p8:  P=8,  MAX_BRANCH=1, conv TGSM (0f)  -> 8 KiB + 3 KiB + 192 B (12,516 B total, champion for M<=4).
//   tree2_p8:     P=8,  MAX_BRANCH=2, conv regs (18f) -> 16 KiB s_branch_c (17,444 B total, champion for M>=5).
//   tree_p16:     P=16, MAX_BRANCH=2, conv regs (18f) -> 8 KiB s_branch_c (9,252 B total, legacy explicit P=16).
//   tree_p32:     P=32, MAX_BRANCH=2, conv regs (18f) -> 4 KiB s_branch_c (5,156 B total, legacy explicit P=32).
// Precondition for MAX_BRANCH == 1: caller guarantees at most 1 branch node per sequence (branch_slot[u] <= 0;
// mathematically guaranteed for any rooted tree with n <= 4).

template <int MAX_BRANCH, bool CONV_TGSM>
struct GdnA10ConvCkpt;

template <>
struct GdnA10ConvCkpt<2, false> {
    float qs_b0_0, qs_b0_1, qs_b0_2;
    float qs_b1_0, qs_b1_1, qs_b1_2;
    float ks_b0_0, ks_b0_1, ks_b0_2;
    float ks_b1_0, ks_b1_1, ks_b1_2;
    float vs_b0_0, vs_b0_1, vs_b0_2;
    float vs_b1_0, vs_b1_1, vs_b1_2;
};

template <>
struct GdnA10ConvCkpt<1, true> {
    uchar _unused;  // TGSM-backed: conv checkpoints live in s_conv_qk/s_conv_v (0 extra scalar regs).
};

template <int J_PER_SG>
inline void gdn_a10_conv_tgsm_save0(threadgroup float* s_conv_qk, threadgroup float* s_conv_v,
                                    uint tid, uint sg, uint lane,
                                    float qs0, float qs1, float qs2,
                                    float ks0, float ks1, float ks2,
                                    float vs0, float vs1, float vs2) {
    s_conv_qk[0u * 128u + tid] = qs0;
    s_conv_qk[1u * 128u + tid] = qs1;
    s_conv_qk[2u * 128u + tid] = qs2;
    s_conv_qk[3u * 128u + tid] = ks0;
    s_conv_qk[4u * 128u + tid] = ks1;
    s_conv_qk[5u * 128u + tid] = ks2;
    if (lane < uint(J_PER_SG)) {
        s_conv_v[(0u * 4u + sg) * uint(J_PER_SG) + lane] = vs0;
        s_conv_v[(1u * 4u + sg) * uint(J_PER_SG) + lane] = vs1;
        s_conv_v[(2u * 4u + sg) * uint(J_PER_SG) + lane] = vs2;
    }
}

template <int J_PER_SG>
inline void gdn_a10_conv_tgsm_restore0(threadgroup float* s_conv_qk, threadgroup float* s_conv_v,
                                       uint tid, uint sg, uint lane,
                                       thread float& qs0, thread float& qs1, thread float& qs2,
                                       thread float& ks0, thread float& ks1, thread float& ks2,
                                       thread float& vs0, thread float& vs1, thread float& vs2) {
    qs0 = s_conv_qk[0u * 128u + tid];
    qs1 = s_conv_qk[1u * 128u + tid];
    qs2 = s_conv_qk[2u * 128u + tid];
    ks0 = s_conv_qk[3u * 128u + tid];
    ks1 = s_conv_qk[4u * 128u + tid];
    ks2 = s_conv_qk[5u * 128u + tid];
    if (lane < uint(J_PER_SG)) {
        vs0 = s_conv_v[(0u * 4u + sg) * uint(J_PER_SG) + lane];
        vs1 = s_conv_v[(1u * 4u + sg) * uint(J_PER_SG) + lane];
        vs2 = s_conv_v[(2u * 4u + sg) * uint(J_PER_SG) + lane];
    }
}

inline void gdn_a10_conv_ckpt_init(thread GdnA10ConvCkpt<2, false>& ck) {
    ck.qs_b0_0 = 0.0f; ck.qs_b0_1 = 0.0f; ck.qs_b0_2 = 0.0f;
    ck.qs_b1_0 = 0.0f; ck.qs_b1_1 = 0.0f; ck.qs_b1_2 = 0.0f;
    ck.ks_b0_0 = 0.0f; ck.ks_b0_1 = 0.0f; ck.ks_b0_2 = 0.0f;
    ck.ks_b1_0 = 0.0f; ck.ks_b1_1 = 0.0f; ck.ks_b1_2 = 0.0f;
    ck.vs_b0_0 = 0.0f; ck.vs_b0_1 = 0.0f; ck.vs_b0_2 = 0.0f;
    ck.vs_b1_0 = 0.0f; ck.vs_b1_1 = 0.0f; ck.vs_b1_2 = 0.0f;
}

inline void gdn_a10_conv_ckpt_init(thread GdnA10ConvCkpt<1, true>&) {}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_save0(thread GdnA10ConvCkpt<2, false>& ck,
                                    threadgroup float*, threadgroup float*, uint, uint, uint,
                                    float qs0, float qs1, float qs2,
                                    float ks0, float ks1, float ks2,
                                    float vs0, float vs1, float vs2) {
    ck.qs_b0_0 = qs0; ck.qs_b0_1 = qs1; ck.qs_b0_2 = qs2;
    ck.ks_b0_0 = ks0; ck.ks_b0_1 = ks1; ck.ks_b0_2 = ks2;
    ck.vs_b0_0 = vs0; ck.vs_b0_1 = vs1; ck.vs_b0_2 = vs2;
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_save0(thread GdnA10ConvCkpt<1, true>&,
                                    threadgroup float* s_conv_qk, threadgroup float* s_conv_v,
                                    uint tid, uint sg, uint lane,
                                    float qs0, float qs1, float qs2,
                                    float ks0, float ks1, float ks2,
                                    float vs0, float vs1, float vs2) {
    gdn_a10_conv_tgsm_save0<J_PER_SG>(s_conv_qk, s_conv_v, tid, sg, lane,
                                      qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_save1(thread GdnA10ConvCkpt<2, false>& ck,
                                    threadgroup float*, threadgroup float*, uint, uint, uint,
                                    float qs0, float qs1, float qs2,
                                    float ks0, float ks1, float ks2,
                                    float vs0, float vs1, float vs2) {
    ck.qs_b1_0 = qs0; ck.qs_b1_1 = qs1; ck.qs_b1_2 = qs2;
    ck.ks_b1_0 = ks0; ck.ks_b1_1 = ks1; ck.ks_b1_2 = ks2;
    ck.vs_b1_0 = vs0; ck.vs_b1_1 = vs1; ck.vs_b1_2 = vs2;
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_save1(thread GdnA10ConvCkpt<1, true>&,
                                    threadgroup float*, threadgroup float*, uint, uint, uint,
                                    float, float, float, float, float, float, float, float, float) {}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_restore0(thread const GdnA10ConvCkpt<2, false>& ck,
                                       threadgroup float*, threadgroup float*, uint, uint, uint,
                                       thread float& qs0, thread float& qs1, thread float& qs2,
                                       thread float& ks0, thread float& ks1, thread float& ks2,
                                       thread float& vs0, thread float& vs1, thread float& vs2) {
    qs0 = ck.qs_b0_0; qs1 = ck.qs_b0_1; qs2 = ck.qs_b0_2;
    ks0 = ck.ks_b0_0; ks1 = ck.ks_b0_1; ks2 = ck.ks_b0_2;
    vs0 = ck.vs_b0_0; vs1 = ck.vs_b0_1; vs2 = ck.vs_b0_2;
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_restore0(thread const GdnA10ConvCkpt<1, true>&,
                                       threadgroup float* s_conv_qk, threadgroup float* s_conv_v,
                                       uint tid, uint sg, uint lane,
                                       thread float& qs0, thread float& qs1, thread float& qs2,
                                       thread float& ks0, thread float& ks1, thread float& ks2,
                                       thread float& vs0, thread float& vs1, thread float& vs2) {
    gdn_a10_conv_tgsm_restore0<J_PER_SG>(s_conv_qk, s_conv_v, tid, sg, lane,
                                         qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_restore1(thread const GdnA10ConvCkpt<2, false>& ck,
                                       threadgroup float*, threadgroup float*, uint, uint, uint,
                                       thread float& qs0, thread float& qs1, thread float& qs2,
                                       thread float& ks0, thread float& ks1, thread float& ks2,
                                       thread float& vs0, thread float& vs1, thread float& vs2) {
    qs0 = ck.qs_b1_0; qs1 = ck.qs_b1_1; qs2 = ck.qs_b1_2;
    ks0 = ck.ks_b1_0; ks1 = ck.ks_b1_1; ks2 = ck.ks_b1_2;
    vs0 = ck.vs_b1_0; vs1 = ck.vs_b1_1; vs2 = ck.vs_b1_2;
}

template <int J_PER_SG>
inline void gdn_a10_conv_ckpt_restore1(thread const GdnA10ConvCkpt<1, true>&,
                                       threadgroup float*, threadgroup float*, uint, uint, uint,
                                       thread float&, thread float&, thread float&,
                                       thread float&, thread float&, thread float&,
                                       thread float&, thread float&, thread float&) {}

template <int P, int MAX_BRANCH, bool CONV_TGSM, bool STATE_BF16 = false>
inline void gdn_a10_fused_ro_seqs_tree_impl(constant GdnA10RoSeqsTreeArgs& a,
                                            uint2 tg, uint tid, uint sg, uint lane,
                                            threadgroup float* s_branch_c,
                                            threadgroup float* s_conv_qk,
                                            threadgroup float* s_conv_v,
                                            threadgroup float* s_q,
                                            threadgroup float* s_k,
                                            threadgroup float* s_part,
                                            threadgroup uint& s_is_last) {
    constexpr int DIM = 128;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0) return;

    device const GdnA10PolyTreeSpec* dt_spec = a.d_trees ? (a.d_trees + a.tree_idx[si]) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const float eps = a.eps;
    const float q_scale = rsqrt(128.0f);

    const int h = int(tg.x) / P;
    const int p = int(tg.x) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;
    const bool write_qk_ro = (h == hk && p == 0);

    device const float* seq_past = a.past[si];
    device const float* seq_state = a.state[si];

    // Preload Q and K conv4 weights + read-only history for thread tid (d = 0..127).
    const int cq = hk * DIM + int(tid);
    const int ck = (k_heads + hk) * DIM + int(tid);
    device const float* wc_q = a.conv_w + ulong(cq) * 4ul;
    device const float* st_q = seq_past + ulong(cq) * 3ul;
    const float qw0 = wc_q[0], qw1 = wc_q[1], qw2 = wc_q[2], qw3 = wc_q[3];
    float qs0 = st_q[0], qs1 = st_q[1], qs2 = st_q[2];

    device const float* wc_k = a.conv_w + ulong(ck) * 4ul;
    device const float* st_k = seq_past + ulong(ck) * 3ul;
    const float kw0 = wc_k[0], kw1 = wc_k[1], kw2 = wc_k[2], kw3 = wc_k[3];
    float ks0 = st_k[0], ks1 = st_k[1], ks2 = st_k[2];

    // Preload V conv4 weights + read-only history on lanes 0..J_PER_SG-1 (zero-redundancy per V column).
    const int cv = (2 * k_heads + h) * DIM + j_sg0 + int(lane);
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    if (lane < uint(J_PER_SG)) {
        device const float* wc_v = a.conv_w + ulong(cv) * 4ul;
        device const float* st_v = seq_past + ulong(cv) * 3ul;
        vw0 = wc_v[0]; vw1 = wc_v[1]; vw2 = wc_v[2]; vw3 = wc_v[3];
        vs0 = st_v[0]; vs1 = st_v[1]; vs2 = st_v[2];
    }

    // Conv4 Markov checkpoints: scalar regs when CONV_TGSM=false, TGSM (0 extra regs) when CONV_TGSM=true.
    GdnA10ConvCkpt<MAX_BRANCH, CONV_TGSM> conv_ck;
    gdn_a10_conv_ckpt_init(conv_ck);

    const float dt_h = a.dt[h];
    const float a_h = a.a_vec[h];

    // Preload this SG's J_PER_SG state columns [h, j, 0..127] into registers (read-only on seq_state).
    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = gdn_state_load<STATE_BF16>(seq_state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    // Phase 1: per-row DFS streaming conv4 + SiLU + L2 norm + alpha/beta gates + state recurrence.
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong out_row_h = ulong(t) * ulong(d_inner) + ulong(h) * 128ul;
        if (t_loc >= n_valid) {
            if (lane == 0u) {
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
                    a.gated_io[out_row_h + ulong(j_sg0 + m)] = 0.0f;
                }
            }
            continue;
        }
        if (is_tree && t_loc > 0) {
            const int par = int(dt_spec->parent[t_loc]);
            if (par >= 0 && par != t_loc - 1) {
                const int slot = int(dt_spec->branch_slot[par]);
                if (slot == 0) {
                    gdn_a10_conv_ckpt_restore0<J_PER_SG>(conv_ck, s_conv_qk, s_conv_v, tid, sg, lane,
                                                         qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = s_branch_c[uint(m * 4 + k) * 128u + tid];
                        }
                    }
                } else if (MAX_BRANCH >= 2 && slot == 1) {
                    gdn_a10_conv_ckpt_restore1<J_PER_SG>(conv_ck, s_conv_qk, s_conv_v, tid, sg, lane,
                                                         qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = s_branch_c[uint((J_PER_SG + m) * 4 + k) * 128u + tid];
                        }
                    }
                }
            }
        }

        const ulong qg_row = ulong(t) * qg_stride;
        const ulong qkv_row = ulong(t) * ulong(conv_dim);

        const float qr = a.qkv_gate[qg_row + ulong(cq)];
        const float kr = a.qkv_gate[qg_row + ulong(ck)];
        if (write_qk_ro) {
            a.ro_raw_qkv[qkv_row + ulong(cq)] = qr;
            a.ro_raw_qkv[qkv_row + ulong(ck)] = kr;
        }
        const float qsum = qs0 * qw0 + qs1 * qw1 + qs2 * qw2 + qr * qw3;
        qs0 = qs1; qs1 = qs2; qs2 = qr;
        float qy = qsum * gdn_a10_sig(qsum);

        const float ksum = ks0 * kw0 + ks1 * kw1 + ks2 * kw2 + kr * kw3;
        ks0 = ks1; ks1 = ks2; ks2 = kr;
        float ky = ksum * gdn_a10_sig(ksum);

        // Joint Q and K 128-dim L2 norms (matches block_sum_128 reduction order bit-for-bit).
        const float qss_sg = simd_sum(qy * qy);
        const float kss_sg = simd_sum(ky * ky);
        if (lane == 0u) {
            s_part[sg] = qss_sg;
            s_part[4u + sg] = kss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        const float kss = s_part[4] + s_part[5] + s_part[6] + s_part[7];
        qy *= rsqrt(qss + eps);
        qy *= q_scale;
        ky *= rsqrt(kss + eps);
        if (write_qk_ro) {
            a.ro_qkv[qkv_row + ulong(cq)] = qy;
            a.ro_qkv[qkv_row + ulong(ck)] = ky;
        }
        s_q[tid] = qy;
        s_k[tid] = ky;

        // V conv4 + SiLU + RO stash (each V column owned by exactly one lane in the sequence grid).
        float vy_lane = 0.0f;
        if (lane < uint(J_PER_SG)) {
            const float vr = a.qkv_gate[qg_row + ulong(cv)];
            a.ro_raw_qkv[qkv_row + ulong(cv)] = vr;
            const float vsum = vs0 * vw0 + vs1 * vw1 + vs2 * vw2 + vr * vw3;
            vs0 = vs1; vs1 = vs2; vs2 = vr;
            vy_lane = vsum * gdn_a10_sig(vsum);
            a.ro_qkv[qkv_row + ulong(cv)] = vy_lane;
        }

        // Alpha (decay) and beta (share) gates for head h.
        device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
        const float raw_b = ba[h];
        const float raw_a = ba[v_heads + h];
        const float g = raw_a + dt_h;
        const float dc = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
        const float sh = gdn_a10_sig(raw_b);
        if (p == 0 && tid == 0u) {
            const ulong ab_idx = ulong(t) * ulong(v_heads) + ulong(h);
            a.ro_alpha[ab_idx] = dc;
            a.ro_beta[ab_idx] = sh;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = s_q[lane + uint(k) * 32u];
            kk[k] = s_k[lane + uint(k) * 32u];
        }

#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const float v_val = simd_broadcast(vy_lane, ushort(m));
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j_sg0 + m)] = o;
            }
        }

        if (is_tree) {
            const int bslot = int(dt_spec->branch_slot[t_loc]);
            if (bslot == 0) {
                gdn_a10_conv_ckpt_save0<J_PER_SG>(conv_ck, s_conv_qk, s_conv_v, tid, sg, lane,
                                                  qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        s_branch_c[uint(m * 4 + k) * 128u + tid] = c[m][k];
                    }
                }
            } else if (MAX_BRANCH >= 2 && bslot == 1) {
                gdn_a10_conv_ckpt_save1<J_PER_SG>(conv_ck, s_conv_qk, s_conv_v, tid, sg, lane,
                                                  qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2);
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        s_branch_c[uint((J_PER_SG + m) * 4 + k) * 128u + tid] = c[m][k];
                    }
                }
            }
        }
    }

    // Phase 2: lock-free last-TG-per-(seq,head) coherent epilogue -> FP16 out_xh.
    gdn_a10_epilogue_half_seqs_tree<P>(a, si, h, first, srows, tid, s_part, s_is_last);
}

// State checkpoints in TGSM, conv4 checkpoints in scalar regs.
template <int P, int MAX_BRANCH = 2, bool STATE_BF16 = false>
kernel void poly_a10_gdn_fused_ro_seqs_tree(constant GdnA10RoSeqsTreeArgs& a [[buffer(0)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 8 || P == 16 || P == 32, "unsupported P");
    static_assert(MAX_BRANCH == 2, "unsupported MAX_BRANCH");
    constexpr int COLS_PER_TG = 128 / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_branch_c[MAX_BRANCH][J_PER_SG][4][128];  // thread-private branch checkpoints, 0 extra barriers
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    gdn_a10_fused_ro_seqs_tree_impl<P, MAX_BRANCH, false, STATE_BF16>(
        a, tg, tid, sg, lane,
        &s_branch_c[0][0][0][0],
        static_cast<threadgroup float*>(nullptr),
        static_cast<threadgroup float*>(nullptr),
        s_q, s_k, s_part, s_is_last);
}

// Both state and conv4 checkpoints in TGSM (0 extra scalar regs, 0 extra barriers).
// Precondition: at most 1 branch node per sequence (branch_slot[u] <= 0; guaranteed for n <= 4).
template <int P, int MAX_BRANCH, bool STATE_BF16 = false>
kernel void poly_a10_gdn_fused_ro_seqs_tree_ct(constant GdnA10RoSeqsTreeArgs& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 8, "unsupported P for conv-TGSM variant");
    static_assert(MAX_BRANCH == 1, "unsupported MAX_BRANCH for conv-TGSM variant");
    constexpr int COLS_PER_TG = 128 / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;

    threadgroup float s_branch_c[MAX_BRANCH][J_PER_SG][4][128];
    threadgroup float s_conv_qk[MAX_BRANCH][2][3][128];
    threadgroup float s_conv_v[MAX_BRANCH][3][4][J_PER_SG];
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    gdn_a10_fused_ro_seqs_tree_impl<P, MAX_BRANCH, true, STATE_BF16>(
        a, tg, tid, sg, lane,
        &s_branch_c[0][0][0][0],
        &s_conv_qk[0][0][0][0],
        &s_conv_v[0][0][0][0],
        s_q, s_k, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_fused_ro_seqs_tree_p16_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<16, 2, true>) poly_a10_gdn_fused_ro_seqs_tree<16, 2, true>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree_p32_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<32, 2, true>) poly_a10_gdn_fused_ro_seqs_tree<32, 2, true>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree1_ct_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree_ct<8, 1, true>) poly_a10_gdn_fused_ro_seqs_tree_ct<8, 1, true>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree2_p8_bf16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<8, 2, true>) poly_a10_gdn_fused_ro_seqs_tree<8, 2, true>;
#else
template [[host_name("poly_a10_gdn_fused_ro_seqs_tree_p16")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<16, 2, false>) poly_a10_gdn_fused_ro_seqs_tree<16, 2, false>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree_p32")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<32, 2, false>) poly_a10_gdn_fused_ro_seqs_tree<32, 2, false>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree1_ct_p8")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree_ct<8, 1, false>) poly_a10_gdn_fused_ro_seqs_tree_ct<8, 1, false>;

template [[host_name("poly_a10_gdn_fused_ro_seqs_tree2_p8")]]
kernel decltype(poly_a10_gdn_fused_ro_seqs_tree<8, 2, false>) poly_a10_gdn_fused_ro_seqs_tree<8, 2, false>;
#endif

// Kernel D: Tree16 (B <= 16) read-only state recurrence + coherent RMSNorm + sigmoid -> FP16 out_xh.
// P=32, J_PER_SG=1 (4 cols/TG, 128 threads = 4 SGs), s_branch_c[7][4][128] = 14 KiB TGSM (2 TGs/core,
// 100% FP32 state accuracy, covers any 16-node tree with <= 7 branch points).
// Runs after q4_gdn_conv_l2_gates_ro_tree16_kernel; never mutates committed a.state.
// Grid: {v_heads * 32, 1, 1}, Threads: 128.
template <bool STATE_BF16 = false>
kernel void poly_a10_gdn_state_out_h_ro_tree16_p32_t(constant GdnA10Args& a [[buffer(0)]],
                                                     uint tg [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint sg [[simdgroup_index_in_threadgroup]],
                                                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int P = 32;
    constexpr int DIM = 128;

    threadgroup float s_branch_c[7][4][128];  // 14,336 B (thread-private branch checkpoints, 0 barriers)
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const int j = p * 4 + int(sg);

    const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        c[k] = gdn_state_load<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u));
    }

    device const GdnA10PolyTreeSpec16* d_tree = a.d_tree;
    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    const int n_valid = (d_tree != nullptr) ? min(rows, int(d_tree->n)) : rows;

    for (int row = 0; row < rows; ++row) {
        if (row >= n_valid) {
            if (lane == 0u) {
                a.gated_io[ulong(row) * d_inner + ulong(h) * 128ul + ulong(j)] = 0.0f;
            }
            continue;
        }
        if (is_tree && row > 0) {
            const int par = int(d_tree->parent[row]);
            if (par >= 0 && par != row - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                if (slot >= 0 && slot < 7) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        c[k] = s_branch_c[slot][k][tid];
                    }
                }
            }
        }

        device const float* x = a.ro_qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = x[ulong(hk) * 128ul + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * 128ul + lane + uint(k) * 32u];
        }
        const float v_val = x[2ul * keys + ulong(h) * 128ul + ulong(j)];
        const float dc = a.ro_alpha[ulong(row) * ulong(v_heads) + ulong(h)];
        const float sh = a.ro_beta[ulong(row) * ulong(v_heads) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            sk = fma(dc * c[k], kk[k], sk);
        }
        sk = simd_sum(sk);
        const float delta = (v_val - sk) * sh;

        float o = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) {
            a.gated_io[ulong(row) * d_inner + ulong(h) * 128ul + ulong(j)] = o;
        }
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[row]);
            if (bslot >= 0 && bslot < 7) {
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) {
                    s_branch_c[bslot][k][tid] = c[k];
                }
            }
        }
    }

    gdn_a10_epilogue_half<P>(a, h, tid, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p32_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_p32_t<true>) poly_a10_gdn_state_out_h_ro_tree16_p32_t<true>;
#else
template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p32")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_p32_t<false>) poly_a10_gdn_state_out_h_ro_tree16_p32_t<false>;
#endif

// Kernel D-Compact: 2-dispatch Tree16 Stage 2 with compact threadgroup checkpoint slots + exact
// zero-host-readback overflow replay from a.state + Stage-1 ro_qkv/alpha/beta (handles any B <= 7).
// Grid: {v_heads * P, 1, 1} (kMaxVHeads=64 => up to 1024 TGs for P=16, 2048 TGs for P=32).
//   <16, 2>:  8 KiB checkpoint TGSM (512 TGs @ v_heads=32, 4 TGs/core on Apple10)
//   <32, 2>:  4 KiB checkpoint TGSM (1024 TGs @ v_heads=32)
//   <16, 4>: 16 KiB checkpoint TGSM (512 TGs @ v_heads=32)
template <int P, int MAX_B, bool STATE_BF16 = false>
kernel void poly_a10_gdn_state_out_h_ro_tree16_compact(constant GdnA10Args& a [[buffer(0)]],
                                                       uint tg [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]],
                                                       uint sg [[simdgroup_index_in_threadgroup]],
                                                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / 4;
    constexpr int SLOT_STRIDE = J_PER_SG * 4 * 128;

    threadgroup float s_branch_c[MAX_B * SLOT_STRIDE];
    threadgroup float s_part[8];
    threadgroup uint s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;

    float c[J_PER_SG][4];
#pragma clang loop unroll(full)
    for (int m = 0; m < J_PER_SG; ++m) {
        const int j = j_sg0 + m;
        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            c[m][k] = gdn_state_load<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u));
        }
    }

    device const GdnA10PolyTreeSpec16* d_tree = a.d_tree;
    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    const int n_valid = (d_tree != nullptr) ? min(rows, int(d_tree->n)) : rows;

    for (int row = 0; row < rows; ++row) {
        if (row >= n_valid) {
            if (lane == 0u) {
                const ulong out_row_h = ulong(row) * d_inner + ulong(h) * 128ul;
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
                    a.gated_io[out_row_h + ulong(j_sg0 + m)] = 0.0f;
                }
            }
            continue;
        }
        if (is_tree && row > 0) {
            const int par = int(d_tree->parent[row]);
            if (par >= 0 && par != row - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                bool hit = false;
                if (slot >= 0 && slot < MAX_B) {
                    const int sbase = slot * SLOT_STRIDE;
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = s_branch_c[sbase + (m * 4 + k) * 128 + int(tid)];
                        }
                    }
                    hit = true;
                }
                if (!hit) {
                    // Exact overflow replay along root..par from initial a.state using Stage-1 ro_qkv/alpha/beta.
#pragma clang loop unroll(full)
                    for (int m = 0; m < J_PER_SG; ++m) {
                        const int j = j_sg0 + m;
                        const ulong row_off = (ulong(h) * 128ul + ulong(j)) * 128ul;
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            c[m][k] = gdn_state_load<STATE_BF16>(a.state, row_off + ulong(lane + uint(k) * 32u));
                        }
                    }
                    const int par_dep = min(15, int(d_tree->depth[par]));
                    for (int step = 0; step <= par_dep; ++step) {
                        const int anc_row = int(d_tree->anc[par][step]);
                        if (anc_row < 0 || anc_row >= n_valid) break;
                        device const float* ax = a.ro_qkv + ulong(anc_row) * row_n;
                        float ak[4];
#pragma clang loop unroll(full)
                        for (int k = 0; k < 4; ++k) {
                            ak[k] = ax[keys + ulong(hk) * 128ul + lane + uint(k) * 32u];
                        }
                        const float adc = a.ro_alpha[ulong(anc_row) * ulong(v_heads) + ulong(h)];
                        const float ash = a.ro_beta[ulong(anc_row) * ulong(v_heads) + ulong(h)];
#pragma clang loop unroll(full)
                        for (int m = 0; m < J_PER_SG; ++m) {
                            const int j = j_sg0 + m;
                            const float av_val = ax[2ul * keys + ulong(h) * 128ul + ulong(j)];
                            float ask = 0.0f;
#pragma clang loop unroll(full)
                            for (int k = 0; k < 4; ++k) {
                                ask = fma(adc * c[m][k], ak[k], ask);
                            }
                            ask = simd_sum(ask);
                            const float adelta = (av_val - ask) * ash;
#pragma clang loop unroll(full)
                            for (int k = 0; k < 4; ++k) {
                                c[m][k] = fma(adc, c[m][k], ak[k] * adelta);
                            }
                        }
                    }
                }
            }
        }

        device const float* x = a.ro_qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k]  = x[ulong(hk) * 128ul + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * 128ul + lane + uint(k) * 32u];
        }
        const float dc = a.ro_alpha[ulong(row) * ulong(v_heads) + ulong(h)];
        const float sh = a.ro_beta[ulong(row) * ulong(v_heads) + ulong(h)];
        const ulong out_row_h = ulong(row) * d_inner + ulong(h) * 128ul;

#pragma clang loop unroll(full)
        for (int m = 0; m < J_PER_SG; ++m) {
            const int j = j_sg0 + m;
            const float v_val = x[2ul * keys + ulong(h) * 128ul + ulong(j)];
            float sk = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                sk = fma(dc * c[m][k], kk[k], sk);
            }
            sk = simd_sum(sk);
            const float delta = (v_val - sk) * sh;

            float o = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const float nv = fma(dc, c[m][k], kk[k] * delta);
                c[m][k] = nv;
                o = fma(nv, q[k], o);
            }
            o = simd_sum(o);
            if (lane == 0u) {
                a.gated_io[out_row_h + ulong(j)] = o;
            }
        }
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[row]);
            if (bslot >= 0 && bslot < MAX_B) {
                const int sbase = bslot * SLOT_STRIDE;
#pragma clang loop unroll(full)
                for (int m = 0; m < J_PER_SG; ++m) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        s_branch_c[sbase + (m * 4 + k) * 128 + int(tid)] = c[m][k];
                    }
                }
            }
        }
    }

    gdn_a10_epilogue_half<P>(a, h, tid, s_part, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p16_b2_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<16, 2, true>) poly_a10_gdn_state_out_h_ro_tree16_compact<16, 2, true>;

template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p32_b2_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<32, 2, true>) poly_a10_gdn_state_out_h_ro_tree16_compact<32, 2, true>;

template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p16_b4_bf16")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<16, 4, true>) poly_a10_gdn_state_out_h_ro_tree16_compact<16, 4, true>;
#else
template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p16_b2")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<16, 2, false>) poly_a10_gdn_state_out_h_ro_tree16_compact<16, 2, false>;

template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p32_b2")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<32, 2, false>) poly_a10_gdn_state_out_h_ro_tree16_compact<32, 2, false>;

template [[host_name("poly_a10_gdn_state_out_h_ro_tree16_p16_b4")]]
kernel decltype(poly_a10_gdn_state_out_h_ro_tree16_compact<16, 4, false>) poly_a10_gdn_state_out_h_ro_tree16_compact<16, 4, false>;
#endif

#endif  // !STRATA_GDN_ADJOINT && !STRATA_GDN_ADJOINT_SEQS

#ifdef STRATA_GDN_ADJOINT

// ---- Adjoint Query Back-Propagation Read-Only Tree16 GDN Champion (poly_gdn_adjoint) ----
// Keeps a.state and a.past 100% read-only with 0 bytes extra VRAM and zero branch checkpoint TGSM,
// supporting arbitrary rooted tree topology/depth up to 16 nodes (or linear chain when d_tree == nullptr).
// Compiled only when STRATA_GDN_ADJOINT is defined (fast_math=true).

// Stage 1 (TGSM): eliminates float vr[16] dynamic-index stack spill via threadgroup s_vr[16][128] (8 KiB).
// Handles d_tree == nullptr (linear chain) and non-null d_tree (with safe gdn_anc bounds check).
// Writes ro_alpha/ro_beta on !is_qk TGs. Grid: {conv_heads, 1, 1}, Threads: 128.
kernel void poly_a10_gdn_conv_l2_gates_ro_tree16_tgsm(constant GdnA10Args& a [[buffer(0)]],
                                                      uint b [[threadgroup_position_in_grid]],
                                                      uint d [[thread_index_in_threadgroup]],
                                                      uint sg [[simdgroup_index_in_threadgroup]],
                                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    const int k_heads = a.k_heads;
    const int v_heads = a.v_heads;
    const int rows = a.rows;
    const int conv_heads = 2 * k_heads + v_heads;
    if (int(b) >= conv_heads) return;

    threadgroup float s_vr[16][128];
    threadgroup float s_part[8];

    const int conv_dim = conv_heads * DIM;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * DIM + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = rsqrt(128.0f);
    const float eps = a.eps;
    device const GdnA10PolyTreeSpec16* d_tree = a.d_tree;

    device const float* wc = a.conv_w + ulong(c) * 4ul;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    device const float* st = a.past + ulong(c) * 3ul;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = a.qkv_gate[ulong(t) * qg_stride + ulong(c)];
        s_vr[t][d] = v;
        a.ro_raw_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = v;
    }

    for (int t = 0; t < rows; ++t) {
        const int a0 = (d_tree != nullptr) ? int(d_tree->gdn_anc[t][0]) : (t - 3);
        const int a1 = (d_tree != nullptr) ? int(d_tree->gdn_anc[t][1]) : (t - 2);
        const int a2 = (d_tree != nullptr) ? int(d_tree->gdn_anc[t][2]) : (t - 1);
        const float x0 = (a0 >= 0 && a0 < rows) ? s_vr[a0][d] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0 && a1 < rows) ? s_vr[a1][d] : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
        const float x2 = (a2 >= 0 && a2 < rows) ? s_vr[a2][d] : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + s_vr[t][d] * w3;
        float y = sum * gdn_a10_sig(sum);
        if (is_qk) {
            threadgroup float* part = s_part + ((t & 1) << 2);
            const float ss_sg = simd_sum(y * y);
            if (lane == 0u) part[sg] = ss_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        a.ro_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }

    if (!is_qk) {
        const int h = int(b) - 2 * k_heads;
        if (h < v_heads) {
            const float dt_h = a.dt[h];
            const float a_h = a.a_vec[h];
            for (int t = int(d); t < rows; t += DIM) {
                device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt_h;
                const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
                a.ro_alpha[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                a.ro_beta[at] = gdn_a10_sig(raw_b);
            }
        }
    }
}

// Vectorized zero-loop-barrier coherent epilogue specialized for P=16, N_SG=4 (128 threads):
// 1 SG = 1 row (32 lanes x float4 = 128 dims), coherent float4 gated_io read -> half4 out_xh write.
// Caller guarantees 16B alignment on qkv_gate, o_norm, gated_io, and out_xh (all row strides >= 256B).
inline void gdn_a10_epilogue_half_vec4(constant GdnA10Args& a, int h, int rows, int n_valid,
                                       uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int P = 16;
    constexpr int N_SG = 4;
    const uint hd_slot = uint(h) * a.head_done_stride;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_slot], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const ulong d_inner = ulong(a.v_heads) * 128ul;
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
    const float eps = a.eps;
    const float4 ow4 = reinterpret_cast<device const float4*>(a.o_norm)[lane];

    for (int t = int(sg); t < rows; t += N_SG) {
        const ulong out_base = ulong(t) * d_inner + ulong(h) * 128ul + ulong(lane) * 4ul;
        if (t >= n_valid) {
            *reinterpret_cast<device half4*>(a.out_xh + out_base) = half4(0.0f);
            continue;
        }
        const float4 o4 = *reinterpret_cast<coherent(device) device const float4*>(a.gated_io + out_base);
        const float os = simd_sum(dot(o4, o4));
        const float inv_rms = rsqrt(os / 128.0f + eps);
        const float4 z4 = *reinterpret_cast<device const float4*>(
            a.qkv_gate + ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(lane) * 4ul);
        const float4 sig4 = 1.0f / (1.0f + exp(-z4));
        const float4 y4 = o4 * inv_rms * ow4 * sig4;
        *reinterpret_cast<device half4*>(a.out_xh + out_base) =
            half4(clamp(y4, float4(-65504.0f), float4(65504.0f)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_slot], 0u, memory_order_relaxed);
    }
}

// Stage 2 (Adjoint query back-prop champion): MAX_M=16, P=16 (512 TGs @ v_heads=32, 128 threads = 4 SGs,
// 8 cols/TG, J_PER_SG=2), ~9.1 KiB TGSM, cycle-guarded parent walk, zero state/past mutation.
// Grid: {v_heads * 16, 1, 1}, Threads: 128.
template <bool STATE_BF16 = false>
kernel void poly_a10_gdn_adjoint_s2_v2_p16_t(constant GdnA10Args& a [[buffer(0)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    constexpr int P = 16;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 16;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / N_SG;

    threadgroup float4 s_z4[MAX_M * 32];
    threadgroup float s_c[MAX_M * MAX_M];
    threadgroup float s_dc[MAX_M];
    threadgroup float s_sh[MAX_M];
    threadgroup char s_par[MAX_M];
    threadgroup uint s_is_last;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int rows = a.rows;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int h = int(tg) / P;
    const int p = int(tg) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;

    device const GdnA10PolyTreeSpec16* d_tree = a.d_tree;
    const int n_valid = (d_tree != nullptr) ? min(rows, int(d_tree->n)) : rows;

    if (tid < uint(n_valid)) {
        const int idx = int(tid);
        s_dc[idx] = a.ro_alpha[ulong(idx) * ulong(v_heads) + ulong(h)];
        s_sh[idx] = a.ro_beta[ulong(idx) * ulong(v_heads) + ulong(h)];
        s_par[idx] = (d_tree != nullptr) ? d_tree->parent[idx] : char(idx - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: adjoint query back-propagation reading k4 directly from L1-cached ro_qkv.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = reinterpret_cast<device const float4*>(
            a.ro_qkv + ulong(m) * row_n + ulong(hk) * 128ul)[lane];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = reinterpret_cast<device const float4*>(
                a.ro_qkv + ulong(cur) * row_n + keys + ulong(hk) * 128ul)[lane];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_z4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: S_0 * Z + y_path in one coalesced float4/bfloat4 state read per column j.
#pragma clang loop unroll(full)
    for (int jj = 0; jj < J_PER_SG; ++jj) {
        const int j = j_sg0 + jj;
        const float4 s4 = gdn_state_load4<STATE_BF16>(a.state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid))
                                ? a.ro_qkv[ulong(lane) * row_n + 2ul * keys + ulong(h) * 128ul + ulong(j)]
                                : 0.0f;
        int m = 0;
        for (; m + 3 < n_valid; m += 4) {
            const float c0 = (lane < uint(n_valid)) ? s_c[(m + 0) * MAX_M + int(lane)] : 0.0f;
            const float c1 = (lane < uint(n_valid)) ? s_c[(m + 1) * MAX_M + int(lane)] : 0.0f;
            const float c2 = (lane < uint(n_valid)) ? s_c[(m + 2) * MAX_M + int(lane)] : 0.0f;
            const float c3 = (lane < uint(n_valid)) ? s_c[(m + 3) * MAX_M + int(lane)] : 0.0f;
            const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_z4[(m + 0) * 32 + int(lane)])));
            const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_z4[(m + 1) * 32 + int(lane)])));
            const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_z4[(m + 2) * 32 + int(lane)])));
            const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_z4[(m + 3) * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(m + 0) * d_inner + ulong(h) * 128ul + ulong(j)] = o0;
                a.gated_io[ulong(m + 1) * d_inner + ulong(h) * 128ul + ulong(j)] = o1;
                a.gated_io[ulong(m + 2) * d_inner + ulong(h) * 128ul + ulong(j)] = o2;
                a.gated_io[ulong(m + 3) * d_inner + ulong(h) * 128ul + ulong(j)] = o3;
            }
        }
        for (; m < n_valid; ++m) {
            const float cm = (lane < uint(n_valid)) ? s_c[m * MAX_M + int(lane)] : 0.0f;
            const float o = simd_sum(fma(cm, v_val, dot(s4, s_z4[m * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(m) * d_inner + ulong(h) * 128ul + ulong(j)] = o;
            }
        }
        if (lane == 0u) {
            for (int mz = n_valid; mz < rows; ++mz) {
                a.gated_io[ulong(mz) * d_inner + ulong(h) * 128ul + ulong(j)] = 0.0f;
            }
        }
    }

    gdn_a10_epilogue_half_vec4(a, h, rows, n_valid, tid, sg, lane, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_adjoint_s2_v2_p16_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_s2_v2_p16_t<true>) poly_a10_gdn_adjoint_s2_v2_p16_t<true>;
#else
template [[host_name("poly_a10_gdn_adjoint_s2_v2_p16")]]
kernel decltype(poly_a10_gdn_adjoint_s2_v2_p16_t<false>) poly_a10_gdn_adjoint_s2_v2_p16_t<false>;
#endif

#endif  // STRATA_GDN_ADJOINT

#ifdef STRATA_GDN_ADJOINT_SEQS

// ---- 24B: Multi-Sequence Read-Only Adjoint Query Back-Propagation GDN (poly_gdn_adjoint_seqs[_bf16]) ----
// Supports mini-tree M <= 8 with arbitrary branching (including >= 3 branch nodes) and linear multi-seq
// (d_trees == nullptr or is_linear != 0) with both FP32 and BF16 S.s. Zero branch checkpoint TGSM.

// Stage 1: Grid {conv_heads, n_seqs, 1}, Threads 128. TGSM s_vr[8][128] (4 KiB) + s_part[8] (32 B).
kernel void poly_a10_gdn_conv_l2_gates_ro_seqs_tree_tgsm(constant GdnA10RoSeqsTreeArgs& a [[buffer(0)]],
                                                         uint2 tg [[threadgroup_position_in_grid]],
                                                         uint d [[thread_index_in_threadgroup]],
                                                         uint sg [[simdgroup_index_in_threadgroup]],
                                                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr int DIM = 128;
    const int k_heads = a.k_heads;
    const int v_heads = a.v_heads;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(tg.x);
    const int si = int(tg.y);
    if (b >= conv_heads || si >= a.n_seqs) return;

    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 8) return;

    device const GdnA10PolyTreeSpec* dt_spec = a.d_trees ? (a.d_trees + a.tree_idx[si]) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    threadgroup float s_vr[8][128];
    threadgroup float s_part[8];

    const int conv_dim = conv_heads * DIM;
    const int d_inner = v_heads * DIM;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * DIM + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = rsqrt(128.0f);
    const float eps = a.eps;

    device const float* wc = a.conv_w + ulong(c) * 4ul;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    device const float* st = a.past[si] + ulong(c) * 3ul;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong row_c = ulong(t) * ulong(conv_dim) + ulong(c);
        if (t_loc >= n_valid) {
            a.ro_raw_qkv[row_c] = 0.0f;
            a.ro_qkv[row_c] = 0.0f;
            continue;
        }
        const float v = a.qkv_gate[ulong(t) * qg_stride + ulong(c)];
        s_vr[t_loc][d] = v;
        a.ro_raw_qkv[row_c] = v;
    }

    for (int t_loc = 0; t_loc < n_valid; ++t_loc) {
        const int t = first + t_loc;
        const int a0 = is_tree ? int(dt_spec->gdn_anc[t_loc][0]) : (t_loc - 3);
        const int a1 = is_tree ? int(dt_spec->gdn_anc[t_loc][1]) : (t_loc - 2);
        const int a2 = is_tree ? int(dt_spec->gdn_anc[t_loc][2]) : (t_loc - 1);
        const float x0 = (a0 >= 0 && a0 < n_valid) ? s_vr[a0][d] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0 && a1 < n_valid) ? s_vr[a1][d] : (a1 == -3 ? st0 : (a1 == -2 ? st1 : st2));
        const float x2 = (a2 >= 0 && a2 < n_valid) ? s_vr[a2][d] : (a2 == -3 ? st0 : (a2 == -2 ? st1 : st2));
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + s_vr[t_loc][d] * w3;
        float y = sum * gdn_a10_sig(sum);
        if (is_qk) {
            threadgroup float* part = s_part + ((t_loc & 1) << 2);
            const float ss_sg = simd_sum(y * y);
            if (lane == 0u) part[sg] = ss_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float ss = part[0] + part[1] + part[2] + part[3];
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        a.ro_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }

    if (!is_qk) {
        const int h = b - 2 * k_heads;
        if (h < v_heads) {
            const float dt_h = a.dt[h];
            const float a_h = a.a_vec[h];
            for (int t_loc = int(d); t_loc < srows; t_loc += DIM) {
                const int t = first + t_loc;
                const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
                if (t_loc >= n_valid) {
                    a.ro_alpha[at] = 0.0f;
                    a.ro_beta[at] = 0.0f;
                } else {
                    device const float* ba = a.beta_alpha + ulong(t) * ulong(2 * v_heads);
                    const float raw_b = ba[h];
                    const float raw_a = ba[v_heads + h];
                    const float g = raw_a + dt_h;
                    a.ro_alpha[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                    a.ro_beta[at] = gdn_a10_sig(raw_b);
                }
            }
        }
    }
}

template <int P>
inline void gdn_a10_epilogue_half_seqs_vec4(constant GdnA10RoSeqsTreeArgs& a,
                                            int si, int h, int first, int srows, int n_valid,
                                            uint tid, uint sg, uint lane, threadgroup uint& s_is_last) {
    constexpr int N_SG = 4;
    const int hd_idx = si * a.v_heads + h;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_is_last = (atomic_fetch_add_explicit(&a.head_done[hd_idx], 1u, memory_order_relaxed) == uint(P - 1))
                    ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    const ulong d_inner = ulong(a.v_heads) * 128ul;
    const ulong conv_dim = ulong(a.conv_dim);
    const ulong qg_stride = conv_dim + d_inner;
    const float eps = a.eps;
    const float4 ow4 = reinterpret_cast<device const float4*>(a.o_norm)[lane];

    for (int t_loc = int(sg); t_loc < srows; t_loc += N_SG) {
        const int t = first + t_loc;
        const ulong out_base = ulong(t) * d_inner + ulong(h) * 128ul + ulong(lane) * 4ul;
        if (t_loc >= n_valid) {
            *reinterpret_cast<device half4*>(a.out_xh + out_base) = half4(0.0f);
            continue;
        }
        const float4 o4 = *reinterpret_cast<coherent(device) device const float4*>(a.gated_io + out_base);
        const float os = simd_sum(dot(o4, o4));
        const float inv_rms = rsqrt(os / 128.0f + eps);
        const float4 z4 = *reinterpret_cast<device const float4*>(
            a.qkv_gate + ulong(t) * qg_stride + conv_dim + ulong(h) * 128ul + ulong(lane) * 4ul);
        const float4 sig4 = 1.0f / (1.0f + exp(-z4));
        const float4 y4 = o4 * inv_rms * ow4 * sig4;
        *reinterpret_cast<device half4*>(a.out_xh + out_base) =
            half4(clamp(y4, float4(-65504.0f), float4(65504.0f)));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.head_done[hd_idx], 0u, memory_order_relaxed);
    }
}

// Stage 2: MAX_M=8, P in {8, 16}, N_SG=4 (128 threads), ~4.4 KiB TGSM.
// Grid: {v_heads * P, n_seqs, 1}, Threads: 128.
template <int P, bool STATE_BF16>
kernel void poly_a10_gdn_adjoint_seqs_s2(constant GdnA10RoSeqsTreeArgs& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    static_assert(P == 8 || P == 16, "unsupported P");
    constexpr int DIM = 128;
    constexpr int N_SG = 4;
    constexpr int MAX_M = 8;
    constexpr int COLS_PER_TG = DIM / P;
    constexpr int J_PER_SG = COLS_PER_TG / N_SG;

    threadgroup float4 s_z4[MAX_M * 32];
    threadgroup float s_c[MAX_M * MAX_M];
    threadgroup float s_dc[MAX_M];
    threadgroup float s_sh[MAX_M];
    threadgroup char s_par[MAX_M];
    threadgroup uint s_is_last;

    const int si = int(tg.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > MAX_M) return;

    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const ulong keys = ulong(DIM) * ulong(k_heads);
    const ulong d_inner = ulong(DIM) * ulong(v_heads);
    const ulong row_n = 2ul * keys + d_inner;

    const int h = int(tg.x) / P;
    const int p = int(tg.x) - h * P;
    const int hk = h % k_heads;
    const int j_sg0 = p * COLS_PER_TG + int(sg) * J_PER_SG;

    device const GdnA10PolyTreeSpec* dt_spec = a.d_trees ? (a.d_trees + a.tree_idx[si]) : nullptr;
    const bool is_tree = (dt_spec != nullptr && dt_spec->is_linear == 0);
    const int n_valid = (dt_spec != nullptr) ? min(srows, int(dt_spec->n)) : srows;

    if (tid < uint(n_valid)) {
        const int idx = int(tid);
        const int t = first + idx;
        s_dc[idx] = a.ro_alpha[ulong(t) * ulong(v_heads) + ulong(h)];
        s_sh[idx] = a.ro_beta[ulong(t) * ulong(v_heads) + ulong(h)];
        s_par[idx] = is_tree ? dt_spec->parent[idx] : char(idx - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: adjoint query back-propagation reading k4 directly from L1-cached ro_qkv.
    for (int m = int(sg); m < n_valid; m += N_SG) {
        if (lane < uint(MAX_M)) s_c[m * MAX_M + int(lane)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 u4 = reinterpret_cast<device const float4*>(
            a.ro_qkv + ulong(first + m) * row_n + ulong(hk) * 128ul)[lane];
        int cur = m;
        for (int steps = 0; cur >= 0 && cur < n_valid && steps < n_valid; ++steps) {
            const float4 k4 = reinterpret_cast<device const float4*>(
                a.ro_qkv + ulong(first + cur) * row_n + keys + ulong(hk) * 128ul)[lane];
            const float c = s_sh[cur] * simd_sum(dot(k4, u4));
            if (lane == 0u) s_c[m * MAX_M + cur] = c;
            u4 = s_dc[cur] * fma(float4(-c), k4, u4);
            cur = int(s_par[cur]);
        }
        s_z4[m * 32 + int(lane)] = u4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: S_0 * Z + y_path in one coalesced float4/bfloat4 state read per column j.
    device const float* seq_state = a.state[si];
#pragma clang loop unroll(full)
    for (int jj = 0; jj < J_PER_SG; ++jj) {
        const int j = j_sg0 + jj;
        const float4 s4 = gdn_state_load4<STATE_BF16>(seq_state, (ulong(h) * 128ul + ulong(j)) * 128ul, lane);
        const float v_val = (lane < uint(n_valid))
                                ? a.ro_qkv[ulong(first + int(lane)) * row_n + 2ul * keys + ulong(h) * 128ul + ulong(j)]
                                : 0.0f;
        int m = 0;
        for (; m + 3 < n_valid; m += 4) {
            const float c0 = (lane < uint(n_valid)) ? s_c[(m + 0) * MAX_M + int(lane)] : 0.0f;
            const float c1 = (lane < uint(n_valid)) ? s_c[(m + 1) * MAX_M + int(lane)] : 0.0f;
            const float c2 = (lane < uint(n_valid)) ? s_c[(m + 2) * MAX_M + int(lane)] : 0.0f;
            const float c3 = (lane < uint(n_valid)) ? s_c[(m + 3) * MAX_M + int(lane)] : 0.0f;
            const float o0 = simd_sum(fma(c0, v_val, dot(s4, s_z4[(m + 0) * 32 + int(lane)])));
            const float o1 = simd_sum(fma(c1, v_val, dot(s4, s_z4[(m + 1) * 32 + int(lane)])));
            const float o2 = simd_sum(fma(c2, v_val, dot(s4, s_z4[(m + 2) * 32 + int(lane)])));
            const float o3 = simd_sum(fma(c3, v_val, dot(s4, s_z4[(m + 3) * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(first + m + 0) * d_inner + ulong(h) * 128ul + ulong(j)] = o0;
                a.gated_io[ulong(first + m + 1) * d_inner + ulong(h) * 128ul + ulong(j)] = o1;
                a.gated_io[ulong(first + m + 2) * d_inner + ulong(h) * 128ul + ulong(j)] = o2;
                a.gated_io[ulong(first + m + 3) * d_inner + ulong(h) * 128ul + ulong(j)] = o3;
            }
        }
        for (; m < n_valid; ++m) {
            const float cm = (lane < uint(n_valid)) ? s_c[m * MAX_M + int(lane)] : 0.0f;
            const float o = simd_sum(fma(cm, v_val, dot(s4, s_z4[m * 32 + int(lane)])));
            if (lane == 0u) {
                a.gated_io[ulong(first + m) * d_inner + ulong(h) * 128ul + ulong(j)] = o;
            }
        }
        if (lane == 0u) {
            for (int mz = n_valid; mz < srows; ++mz) {
                a.gated_io[ulong(first + mz) * d_inner + ulong(h) * 128ul + ulong(j)] = 0.0f;
            }
        }
    }

    gdn_a10_epilogue_half_seqs_vec4<P>(a, si, h, first, srows, n_valid, tid, sg, lane, s_is_last);
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_adjoint_seqs_s2_p16_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_s2<16, true>) poly_a10_gdn_adjoint_seqs_s2<16, true>;

template [[host_name("poly_a10_gdn_adjoint_seqs_s2_p8_bf16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_s2<8, true>) poly_a10_gdn_adjoint_seqs_s2<8, true>;
#else
template [[host_name("poly_a10_gdn_adjoint_seqs_s2_p16")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_s2<16, false>) poly_a10_gdn_adjoint_seqs_s2<16, false>;

template [[host_name("poly_a10_gdn_adjoint_seqs_s2_p8")]]
kernel decltype(poly_a10_gdn_adjoint_seqs_s2<8, false>) poly_a10_gdn_adjoint_seqs_s2<8, false>;
#endif

#endif  // STRATA_GDN_ADJOINT_SEQS

#endif  // !STRATA_GDN_COMMIT_V2

#ifdef STRATA_GDN_COMMIT_V2

// Vectorized P=8 (J_PER_SG=4, 4 conv heads/TG) float4 fast_math GDN commit across all layers
// (8,160 TGs vs 32,640 TGs on 30-layer Qwen4). Compiled into separate library poly_gdn_commit_v2 (fast_math=true).
struct GdnA10RoLayer {
    device float* past;
    device float* state;
    device float* raw_qkv;
    device float* qkv;
    device float* alpha;
    device float* beta;
};
static_assert(sizeof(GdnA10RoLayer) == 48, "GdnA10RoLayer size mismatch");

struct GdnA10CommitV2Args {
    device const GdnA10RoLayer* layers;
    ulong path_lo;
    ulong path_hi;
    int v_heads;
    int k_heads;
    int n_keep;
    int state_blocks;
    int use_path;
    int pad;
};
static_assert(sizeof(GdnA10CommitV2Args) == 48, "GdnA10CommitV2Args size mismatch");

inline int gdn_a10_path_at(ulong lo, ulong hi, int step) {
    return (step < 8) ? int((lo >> ulong(step * 8)) & 0xFFul)
                      : int((hi >> ulong((step - 8) * 8)) & 0xFFul);
}

template <bool STATE_BF16 = false>
kernel void q4_gdn_commit_all_layers_v2_kernel_t(constant GdnA10CommitV2Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    const GdnA10RoLayer info = a.layers[tg.y];
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int n_keep = a.n_keep;
    const int state_blocks = a.state_blocks;  // v_heads * 8
    const bool use_path = (a.use_path != 0);

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * 128;
        const int cb = (bx - state_blocks) * 4 + int(sg);
        if (cb >= conv_heads) return;
        device float4* p4 = reinterpret_cast<device float4*>(
            info.past + ulong(cb) * 384ul + ulong(lane) * 12ul);
        const float4 a0 = p4[0];
        const float4 a1 = p4[1];
        const float4 a2 = p4[2];
        float4 s0 = float4(a0.x, a0.w, a1.z, a2.y);
        float4 s1 = float4(a0.y, a1.x, a1.w, a2.z);
        float4 s2 = float4(a0.z, a1.y, a2.x, a2.w);
        const ulong c4_off = ulong(cb) * 128ul + ulong(lane) * 4ul;
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? gdn_a10_path_at(a.path_lo, a.path_hi, step) : step;
            const float4 v4 = *reinterpret_cast<device const float4*>(
                info.raw_qkv + ulong(row) * ulong(conv_dim) + c4_off);
            s0 = s1;
            s1 = s2;
            s2 = v4;
        }
        p4[0] = float4(s0.x, s1.x, s2.x, s0.y);
        p4[1] = float4(s1.y, s2.y, s0.z, s1.z);
        p4[2] = float4(s2.z, s0.w, s1.w, s2.w);
        return;
    }

    const int h = bx >> 3;
    const int p = bx & 7;
    const int hk = h % k_heads;
    const int j_sg0 = p * 16 + int(sg) * 4;

    const ulong keys = ulong(128) * ulong(k_heads);
    const ulong d_inner = ulong(128) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;

    float4 c[4];
#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        const ulong mine = (ulong(h) * 128ul + ulong(j_sg0 + m)) * 128ul;
        c[m] = gdn_state_load4<STATE_BF16>(info.state, mine, lane);
    }

    const ulong k_off = keys + ulong(hk) * 128ul + ulong(lane) * 4ul;
    const ulong v_off = 2ul * keys + ulong(h) * 128ul + ulong(j_sg0);

    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? gdn_a10_path_at(a.path_lo, a.path_hi, step) : step;
        device const float* x = info.qkv + ulong(row) * row_n;
        const float4 ka4 = *reinterpret_cast<device const float4*>(x + k_off);
        const float4 va4 = *reinterpret_cast<device const float4*>(x + v_off);
        const float da = info.alpha[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(row) * ulong(n_head) + ulong(h)];

        const float d0 = dot(c[0], ka4);
        const float d1 = dot(c[1], ka4);
        const float d2 = dot(c[2], ka4);
        const float d3 = dot(c[3], ka4);
        const float dl0 = (va4.x - simd_sum(d0) * da) * sa;
        const float dl1 = (va4.y - simd_sum(d1) * da) * sa;
        const float dl2 = (va4.z - simd_sum(d2) * da) * sa;
        const float dl3 = (va4.w - simd_sum(d3) * da) * sa;
        c[0] = fma(float4(da), c[0], ka4 * dl0);
        c[1] = fma(float4(da), c[1], ka4 * dl1);
        c[2] = fma(float4(da), c[2], ka4 * dl2);
        c[3] = fma(float4(da), c[3], ka4 * dl3);
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < 4; ++m) {
        const ulong mine = (ulong(h) * 128ul + ulong(j_sg0 + m)) * 128ul;
        gdn_state_store4<STATE_BF16>(info.state, mine, lane, c[m]);
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_commit_all_layers_v2_kernel_bf16")]]
kernel decltype(q4_gdn_commit_all_layers_v2_kernel_t<true>) q4_gdn_commit_all_layers_v2_kernel_t<true>;
#else
template [[host_name("q4_gdn_commit_all_layers_v2_kernel")]]
kernel decltype(q4_gdn_commit_all_layers_v2_kernel_t<false>) q4_gdn_commit_all_layers_v2_kernel_t<false>;
#endif

#endif  // STRATA_GDN_COMMIT_V2
