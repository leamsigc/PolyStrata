// engine/sycl/src/poly/qwen4_gdn.cpp - Qwen4's gated delta net on SYCL: q4_gdn_decode_fused() (src/poly/qwen4.cu's
// section 5: the short convolution, the q/k norm and the gates read straight from the projections' strided outputs,
// the state's update, and the output's norm with its sigmoid gate, quantized for the output projection), and
// gdn_step_sigmoid() / gdn_step_seqs_sigmoid() (src/poly/kernels.cu's gdn_step_impl<true> and
// gdn_step_seqs_impl<true>: gdn_step() with sigmoid(z) as the output gate in place of silu(z)).  Each kernel is a
// translation of the CUDA kernel of the same name, a CUDA block a work-group and a warp a sub-group of 32, with the
// sums in the same order.  A row quantized here has the bytes native_quantize_q8_1() gives it (mmvq.cpp's
// quantize_one()), as on CUDA.  Also the B6 mode of native_mmvq.hpp, which Qwen4 sets.
#include "dev.hpp"
#include "q4_split_view.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

// a launch whose work-groups need `floats` floats of local memory (CUDA's __shared__ float part[...])
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> loc(sycl::range<1>(floats), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, loc.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

struct QB {   // a q8_1 block, as native_quantize_q8_1() writes it
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

// Value i of a row into its q8_1 blocks, mmvq.cpp's quantize_one() arithmetic; a sub-group's 32 lanes hold one block.
// qwen4.cu's q8_put() divides as the fast-math quantizer does (STRATA_Q81_FASTMATH_DIV, CUDA only); here it divides
// as every q8_1 quantizer of this port does, so the row's bytes are mmvq.cpp's.
inline void q8_put(QB* y, int i, float xi) {
    const float amax = warp_max(sycl::fabs(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = sycl::round(xi / d);
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = sycl::half2(sycl::half(q8_1_finite(d)), sycl::half(q8_1_finite(sum)));
}

// snapshot `row`'s slot when bit `row` of snaps is set (qwen4.cu's snap_of())
inline float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || row >= 32 || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(sycl::popcount(snaps & ((1u << row) - 1u))) * stride;
}

// qwen4.cu's block_sum_128(): the four warps' sums, added in order by every thread.  part: 4 floats.
inline float block_sum_128(float v, float* part, const sycl::nd_item<3>& it) {
    const int tid = (int) it.get_local_linear_id();
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    sync_block(it);
    const float tot = part[0] + part[1] + part[2] + part[3];
    sync_block(it);
    return tot;
}

// The state's update for `rows` tokens of one sequence, a sub-group a column (value row j of head h), its PER values
// a lane in registers: kernels.cu's gdn_state_reg_body() and qwen4.cu's q4_gdn_state_reg_kernel (the same order of
// sums: k = 0, 1, ... a lane, then the sub-group's), as basic.cpp's gdn_step() writes it.  A token's inputs are loaded
// while the token before it is taken.
template <int PER>
inline void state_reg(const Cu& c, const float* qkv, const float* decay, const float* share, float* s, float* out, int dim,
                      int n_head, int k_heads, int rows, float* snap, size_t stride, unsigned snaps) {
    const int per_head = dim / (c.dx() / WARP);
    const int h = c.bx() / per_head, hk = h % k_heads;
    const int j = (c.bx() % per_head) * (c.dx() / WARP) + c.tx() / WARP;
    const int lane = c.tx() & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    float* col = s + mine;
    float st[PER], qa[PER], ka[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) st[k] = col[lane + k * WARP];
    auto fetch = [&](int row, float* qq, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * rn;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qq[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
        v = x[2 * keys + size_t(h) * dim + j];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    float va = 0.0f, da = 0.0f, sa = 0.0f;
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = sycl::fma(da * st[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = sycl::fma(da, st[k], ka[k] * delta);
            st[k] = nv;
            if (m) m[lane + k * WARP] = nv;
            o = sycl::fma(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qa[k] = qb[k];
            ka[k] = kb[k];
        }
        va = vb, da = db, sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = st[k];
}

// state_reg() with COLS columns (value rows j0 .. j0 + COLS - 1 of head h) a sub-group in place of one: every column's
// arithmetic is state_reg()'s, step for step (the same fmas, the same warp_sum()s), so the state and the output have its
// bits.  A prompt's 4,096 columns then fit the card at once (one sub-group a column is several waves of sub-groups, each
// walking every token), the columns' chains run side by side, and a token's q and k are loaded once for COLS columns.
// No snapshots: the verify windows keep state_reg().
template <int PER, int COLS>
inline void state_reg_cols(const Cu& c, const float* qkv, const float* decay, const float* share, float* s, float* out,
                           int dim, int n_head, int k_heads, int rows) {
    const int sgs = c.dx() / WARP;                       // sub-groups a work-group
    const int per_head = dim / (COLS * sgs);             // work-groups a head
    const int h = c.bx() / per_head, hk = h % k_heads;
    const int j0 = ((c.bx() % per_head) * sgs + c.tx() / WARP) * COLS;
    const int lane = c.tx() & (WARP - 1);
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    float st[COLS][PER];
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
        const float* col = s + (size_t(h) * dim + j0 + i) * dim;
#pragma unroll
        for (int k = 0; k < PER; ++k) st[i][k] = col[lane + k * WARP];
    }
    // the row's inputs and output by pointers stepped a row at a time (no 64-bit index products in the loop)
    const float* xq = qkv + size_t(hk) * dim + lane;
    const float* xk = xq + keys;
    const float* xv = qkv + 2 * keys + size_t(h) * dim + j0;
    const float* pd = decay + h;
    const float* ps = share + h;
    float* po = out + size_t(h) * dim + j0 + lane;
    auto fetch = [&](float* qq, float* kk, float* vv, float& dc, float& sh) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qq[k] = xq[k * WARP];
            kk[k] = xk[k * WARP];
        }
#pragma unroll
        for (int i = 0; i < COLS; ++i) vv[i] = xv[i];
        dc = *pd;
        sh = *ps;
        xq += rn, xk += rn, xv += rn, pd += n_head, ps += n_head;
    };
    float qa[PER], ka[PER], va[COLS], da = 0.0f, sa = 0.0f;
    if (rows > 0) fetch(qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {   // a token's inputs are loaded while the token before it is taken
        float qb[PER], kb[PER], vb[COLS], db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(qb, kb, vb, db, sb);
        float sk[COLS];
#pragma unroll
        for (int i = 0; i < COLS; ++i) {
            sk[i] = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) sk[i] = sycl::fma(da * st[i][k], ka[k], sk[i]);
        }
#pragma unroll
        for (int i = 0; i < COLS; ++i) sk[i] = warp_sum(sk[i]);
        float o[COLS];
#pragma unroll
        for (int i = 0; i < COLS; ++i) {
            const float delta = (va[i] - sk[i]) * sa;
            o[i] = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const float nv = sycl::fma(da, st[i][k], ka[k] * delta);
                st[i][k] = nv;
                o[i] = sycl::fma(nv, qa[k], o[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < COLS; ++i) o[i] = warp_sum(o[i]);
        if (lane < COLS) {   // lane i writes column j0 + i
            float v = o[0];
#pragma unroll
            for (int i = 1; i < COLS; ++i) v = lane == i ? o[i] : v;
            *po = v;
        }
        po += d_inner;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qa[k] = qb[k];
            ka[k] = kb[k];
        }
#pragma unroll
        for (int i = 0; i < COLS; ++i) va[i] = vb[i];
        da = db, sa = sb;
    }
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
        float* col = s + (size_t(h) * dim + j0 + i) * dim;
#pragma unroll
        for (int k = 0; k < PER; ++k) col[lane + k * WARP] = st[i][k];
    }
}

template <class F> void per_switch(int per, F f) {
    switch (per) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 5: f(std::integral_constant<int, 5>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 7: f(std::integral_constant<int, 7>{}); break;
    default: f(std::integral_constant<int, 8>{}); break;
    }
}

// gdn_step()'s first two kernels (basic.cpp; kernels.cu's gdn_norm_kernel and gdn_gates_kernel): the heads' q and k
// normed in place, a work-group a token and key head; a token's decay and its share of the error, a head's.
void gdn_norm_gates(float* qkv, float* alpha, float* beta, const float* dt, const float* a, int dim, int n_head,
                    int k_heads, int rows, float norm_eps, void* stream) {
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head;
    with_local(stream, grid(rows * k_heads, 1, 1, dim), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int hk = c.bx() % k_heads, j = c.tx();
        float* x = qkv + size_t(c.bx() / k_heads) * row_n;
        float* qp = x + size_t(hk) * dim + j;
        float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
        const float qv = *qp, kv = *kp;
        const float qs = block_sum(qv * qv, part, it, dim);
        const float ks = block_sum(kv * kv, part, it, dim);
        *qp = qv / sycl::sqrt(qs + norm_eps) * (1.0f / sycl::sqrt(float(dim)));
        *kp = kv / sycl::sqrt(ks + norm_eps);
    });
    q(stream).parallel_for(sycl::range<1>(size_t(gates)), [=](sycl::id<1> id) {
        const int at = (int) id[0], h = at % n_head;
        const float g = alpha[at] + dt[h];
        alpha[at] = sycl::exp((g > 20.0f ? g : sycl::log(1.0f + sycl::exp(g))) * a[h]);
        beta[at] = sigmoid(beta[at]);
    });
}

// kernels.cu's gdn_out_kernel<true>: the output's norm, its weights and the sigmoid gate, a work-group a token and
// value head
void gdn_out_sigmoid(float* out, const float* z, const float* o_norm, int dim, int n_head, int rows, float norm_eps,
                     void* stream) {
    size_t pitch;   // a prompt's z may lie in q4_split_2d()'s source (q4_split_view.hpp)
    const float* zs = q4_split_view(z, size_t(n_head) * dim, &pitch);
    with_local(stream, grid(rows * n_head, 1, 1, dim), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const size_t at = size_t(c.bx()) * dim + c.tx();
        const float o = out[at];
        const float os = block_sum(o * o, part, it, dim);
        const int row = c.bx() / n_head, h = c.bx() - row * n_head;
        const float gate = zs[size_t(row) * pitch + size_t(h) * dim + c.tx()];
        out[at] = o / sycl::sqrt(os / float(dim) + norm_eps) * o_norm[c.tx()] * sigmoid(gate);
    });
}

// state_reg() of a read-only verify window (qwen4.cu's q4_gdn_state_reg_ro_kernel): the same loads, the same fmas and
// warp_sum()s in the same order, so the outputs have its bits, but the live state is only read and no snapshot is
// written.  q4_gdn_commit_all_layers() then takes the accepted rows' updates with the same arithmetic.
template <int PER>
inline void state_reg_ro(const Cu& c, const float* qkv, const float* decay, const float* share, const float* s,
                         float* out, int dim, int n_head, int k_heads, int rows) {
    const int per_head = dim / (c.dx() / WARP);
    const int h = c.bx() / per_head, hk = h % k_heads;
    const int j = (c.bx() % per_head) * (c.dx() / WARP) + c.tx() / WARP;
    const int lane = c.tx() & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    const float* col = s + mine;
    float st[PER], qa[PER], ka[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) st[k] = col[lane + k * WARP];
    auto fetch = [&](int row, float* qq, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * rn;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qq[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
        v = x[2 * keys + size_t(h) * dim + j];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    float va = 0.0f, da = 0.0f, sa = 0.0f;
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = sycl::fma(da * st[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float nv = sycl::fma(da, st[k], ka[k] * delta);
            st[k] = nv;
            o = sycl::fma(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            qa[k] = qb[k];
            ka[k] = kb[k];
        }
        va = vb, da = db, sa = sb;
    }
}

}  // namespace

// ---- q4_gdn_decode_fused: qwen4.cu's three kernels

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past_v, void* snap_state_v,
                         size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if ((snap_past_v || snap_state_v) && snap_fmt != kSnapF32)
        throw std::invalid_argument("q4_gdn_decode_fused: F32 snapshots only on SYCL");
    float* snap_past = static_cast<float*>(snap_past_v);
    float* snap_state = static_cast<float*>(snap_state_v);
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    // q4_gdn_conv_l2_gates_kernel: work-group b < conv_heads a head of the short convolution's channels (its q and k
    // heads normed, q scaled), work-group conv_heads the gates of every token and value head
    with_local(stream, grid(conv_heads + 1, 1, 1, s_dim), 4, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int b = c.bx(), d = c.tx();
        if (b == conv_heads) {
            const int total = rows * v_heads;
            for (int at = d; at < total; at += c.dx()) {
                const int t = at / v_heads;
                const int h = at - t * v_heads;
                const float* ba = beta_alpha + size_t(t) * size_t(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt[h];
                alpha_tmp[at] = sycl::exp((g > 20.0f ? g : sycl::log(1.0f + sycl::exp(g))) * a[h]);
                beta_tmp[at] = sigmoid(raw_b);
            }
            return;   // the whole work-group: the others' barriers are their own
        }
        const int d_inner = v_heads * s_dim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        const int ch = b * s_dim + d;
        const bool is_q = b < k_heads;
        const bool is_qk = b < 2 * k_heads;
        const float q_scale = 1.0f / sycl::sqrt(float(s_dim));
        const float* wc = conv_w + size_t(ch) * 4;
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float* st = past + size_t(ch) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int t = 0; t < rows; ++t) {
            const float v = qkv_gate[size_t(t) * qg_stride + ch];
            const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
            s0 = s1;
            s1 = s2;
            s2 = v;
            if (float* sp = snap_of(snap_past, stride, sn_p, t)) {
                float* dst = sp + size_t(ch) * 3;
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
            }
            float y = sum * sigmoid(sum);
            if (is_qk) {   // uniform over the work-group (a head of s_dim channels)
                const float ss = block_sum_128(y * y, part, it);
                y = y / sycl::sqrt(ss + eps);
                if (is_q) y *= q_scale;
            }
            qkv_tmp[size_t(t) * conv_dim + ch] = y;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
    });

    // q4_gdn_state_reg_kernel<4>: 128 work-items (4 columns) a work-group
    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    const float* qkv_c = qkv_tmp;
    const float* decay = alpha_tmp;
    const float* share = beta_tmp;
    q(stream).parallel_for(grid(blocks, 1, 1, threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
        state_reg<4>(Cu{it}, qkv_c, decay, share, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s);
    });

    // q4_gdn_out_sigmoid_quant_kernel: per-head norm, sigmoid(z) gate read from the strided qkv_gate, and the row's
    // q8_1 blocks for the output projection when out_xq is given; a work-group a token and value head
    QB* xq = (QB*) out_xq;
    with_local(stream, grid(rows * v_heads, 1, 1, s_dim), 4, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int bh = c.bx();
        const int t = bh / v_heads;
        const int h = bh - t * v_heads;
        const int d = c.tx();
        const int d_inner = v_heads * s_dim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        const size_t at = size_t(bh) * s_dim + d;
        const float o = out[at];
        const float os = block_sum_128(o * o, part, it);
        const float zz = qkv_gate[size_t(t) * qg_stride + size_t(conv_dim) + size_t(h) * s_dim + d];
        const float y = o / sycl::sqrt(os / float(s_dim) + eps) * o_norm[d] * sigmoid(zz);
        out[at] = y;
        if (xq) q8_put(xq + size_t(t) * (d_inner >> 5), h * s_dim + d, y);
    });
}


// ---- the read-only verify window (qwen4.cu's q4_gdn_decode_fused_ro and q4_gdn_commit_all_layers)
//
// q4_gdn_decode_fused() of a verify window that leaves the live `past` and `state` as they are: the short
// convolution stashes each row's raw input in ro_raw_qkv and its normed output in ro_qkv (with the gates in ro_alpha /
// ro_beta), and state_reg_ro() only reads the state.  Every output has q4_gdn_decode_fused()'s bits: each kernel below
// is the one above with its writes of the live state (and the snapshots) taken out.  After the check,
// q4_gdn_commit_all_layers() takes the accepted rows into every layer's past and state at once, with state_reg()'s
// arithmetic, so the state is what q4_gdn_decode_fused() leaves after those rows: no copy of the whole state back.

void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;

    // q4_gdn_conv_l2_gates_ro_kernel: q4_gdn_decode_fused()'s first kernel, the raw inputs stashed, past only read
    with_local(stream, grid(conv_heads + 1, 1, 1, s_dim), 4, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int b = c.bx(), d = c.tx();
        if (b == conv_heads) {
            const int total = rows * v_heads;
            for (int at = d; at < total; at += c.dx()) {
                const int t = at / v_heads;
                const int h = at - t * v_heads;
                const float* ba = beta_alpha + size_t(t) * size_t(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt[h];
                ro_alpha[at] = sycl::exp((g > 20.0f ? g : sycl::log(1.0f + sycl::exp(g))) * a[h]);
                ro_beta[at] = sigmoid(raw_b);
            }
            return;   // the whole work-group: the others' barriers are their own
        }
        const int d_inner = v_heads * s_dim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        const int ch = b * s_dim + d;
        const bool is_q = b < k_heads;
        const bool is_qk = b < 2 * k_heads;
        const float q_scale = 1.0f / sycl::sqrt(float(s_dim));
        const float* wc = conv_w + size_t(ch) * 4;
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        const float* st = past + size_t(ch) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int t = 0; t < rows; ++t) {
            const float v = qkv_gate[size_t(t) * qg_stride + ch];
            ro_raw_qkv[size_t(t) * conv_dim + ch] = v;
            const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
            s0 = s1;
            s1 = s2;
            s2 = v;
            float y = sum * sigmoid(sum);
            if (is_qk) {   // uniform over the work-group (a head of s_dim channels)
                const float ss = block_sum_128(y * y, part, it);
                y = y / sycl::sqrt(ss + eps);
                if (is_q) y *= q_scale;
            }
            ro_qkv[size_t(t) * conv_dim + ch] = y;
        }
    });

    // q4_gdn_state_reg_ro_kernel<4>: 128 work-items (4 columns) a work-group
    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    const float* qkv_c = ro_qkv;
    const float* decay = ro_alpha;
    const float* share = ro_beta;
    q(stream).parallel_for(grid(blocks, 1, 1, threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
        state_reg_ro<4>(Cu{it}, qkv_c, decay, share, state, out, s_dim, v_heads, k_heads, rows);
    });

    // q4_gdn_out_sigmoid_quant_kernel, as q4_gdn_decode_fused() launches it
    QB* xq = (QB*) out_xq;
    with_local(stream, grid(rows * v_heads, 1, 1, s_dim), 4, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int bh = c.bx();
        const int t = bh / v_heads;
        const int h = bh - t * v_heads;
        const int d = c.tx();
        const int d_inner = v_heads * s_dim;
        const size_t qg_stride = size_t(conv_dim + d_inner);
        const size_t at = size_t(bh) * s_dim + d;
        const float o = out[at];
        const float os = block_sum_128(o * o, part, it);
        const float zz = qkv_gate[size_t(t) * qg_stride + size_t(conv_dim) + size_t(h) * s_dim + d];
        const float y = o / sycl::sqrt(os / float(s_dim) + eps) * o_norm[d] * sigmoid(zz);
        out[at] = y;
        if (xq) q8_put(xq + size_t(t) * (d_inner >> 5), h * s_dim + d, y);
    });
}

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream) {
    if (n_layers <= 0 || n_keep <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    constexpr int PER = 4;   // s_dim / WARP values a lane, as q4_gdn_state_reg_kernel<4>
    const int columns = std::min(s_dim, 128 / WARP);
    const int state_blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int conv_heads = 2 * k_heads + v_heads;
    const int threads = columns * WARP;   // 128 == s_dim
    Q4CommitPath p{};
    if (path) p = *path;
    const bool use_path = path != nullptr;
    // q4_gdn_commit_all_layers_kernel<4>: work-group x < state_blocks 4 columns of a layer's state (state_reg()'s
    // layout), the rest a head of its conv channels; work-group y the layer
    q(stream).parallel_for(grid(unsigned(state_blocks + conv_heads), unsigned(n_layers), 1, unsigned(threads)),
                           [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu c{it};
        const Q4GdnRoLayer info = d_layers[c.by()];
        const int bx = c.bx();
        const int dim = s_dim, n_head = v_heads;
        if (bx >= state_blocks) {
            const int conv_dim = conv_heads * dim;
            const int cb = bx - state_blocks;
            if (cb >= conv_heads) return;
            const int ch = cb * dim + c.tx();
            float* st = info.past + size_t(ch) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            for (int step = 0; step < n_keep; ++step) {
                const int row = use_path ? (int) p.idx[step] : step;
                const float v = info.raw_qkv[size_t(row) * conv_dim + ch];
                s0 = s1;
                s1 = s2;
                s2 = v;
            }
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
            return;
        }
        const int per_head = dim / (c.dx() / WARP);
        const int h = bx / per_head, hk = h % k_heads;
        const int j = (bx % per_head) * (c.dx() / WARP) + c.tx() / WARP;
        const int lane = c.tx() & (WARP - 1);
        if (j >= dim) return;
        const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
        const size_t mine = (size_t(h) * dim + j) * dim;
        float* col = info.state + mine;
        float st[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) st[k] = col[lane + k * WARP];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? (int) p.idx[step] : step;
            const float* x = info.qkv + size_t(row) * rn;
            float ka[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) ka[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
            const float va = x[2 * keys + size_t(h) * dim + j];
            const float da = info.alpha[size_t(row) * n_head + h];
            const float sa = info.beta[size_t(row) * n_head + h];
            float sk = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) sk = sycl::fma(da * st[k], ka[k], sk);
            sk = warp_sum(sk);
            const float delta = (va - sk) * sa;
#pragma unroll
            for (int k = 0; k < PER; ++k) st[k] = sycl::fma(da, st[k], ka[k] * delta);
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) col[lane + k * WARP] = st[k];
    });
}


// ---- gdn_step() with the sigmoid output gate
//
// gdn_step()'s kernels as basic.cpp has them (the norm, the gates, the token-by-token update, the output's norm),
// with kernels.cu's gdn_out_kernel<true> as the last.  Not basic.cpp's chunked scan for a prompt batch (64 tokens or
// more, tf32 products): that is in basic.cpp's own namespace, so a prompt here takes the float recurrence, the order
// CUDA's gdn_step_impl<true> takes when it does not use its tensor-core path.

// basic.cpp's chunked scan (64 tokens a chunk, tf32 products on the XMX engines, float sums), a head of 128 values
void gdn_chunked_scan(const float* qkv, const float* decay, const float* share, float* s, float* out, int n_head,
                      int k_heads, int rows, void* stream);

namespace {
// A prompt's token-by-token update takes state_reg_cols<4, 4>: four columns a sub-group, the same bits as
// state_reg() (poly_tests/gdn_sig_test.cpp holds them bit for bit), about a quarter less time on an Arc B390.
// STRATA_SYCL_Q4_GDN_COLS=0 keeps state_reg() (also 2 or 8 columns, for the tests); q4_gdn_cols_force() (the tests)
// wins over the environment.
int g_gdn_cols_force = -1;
int q4_gdn_cols() {
    if (g_gdn_cols_force >= 0) return g_gdn_cols_force;
    static const int n = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_GDN_COLS");
        if (!v || !*v) return 4;
        const int c = std::atoi(v);
        return c == 2 || c == 4 || c == 8 ? c : 0;
    }();
    return n;
}

// STRATA_SYCL_Q4_GDN_CHUNK=1 (opt-in): a prompt batch of 64 tokens or more takes basic.cpp's chunked scan in place of
// the token-by-token recurrence.  Its products are tf32, so the logits are not the recurrence's bits.
bool q4_gdn_chunk_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_GDN_CHUNK");
        return v && v[0] == '1';
    }();
    return on;
}
}  // namespace

// For poly_tests/gdn_sig_test.cpp (declared there): 2, 4 or 8 takes state_reg_cols<N>, 0 state_reg(), whatever the
// environment says; -1 follows STRATA_SYCL_Q4_GDN_COLS again
void q4_gdn_cols_force(int v) { g_gdn_cols_force = v; }

void gdn_step_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
                      const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps,
                      void* stream, void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if (dim % WARP != 0 || dim > 256) throw std::invalid_argument("gdn_step: a head of 32 to 256 values, in 32s");
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("gdn_step_sigmoid: F32 snapshots only on SYCL");
    float* snap = static_cast<float*>(snap_v);
    if (rows <= 0) return;
    gdn_norm_gates(qkv, alpha, beta, dt, a, dim, n_head, k_heads, rows, norm_eps, stream);
    const int columns = std::min(dim, 1024 / WARP);
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    const unsigned sn = snap ? snaps : 0u;
    const float* decay = alpha;
    const float* share = beta;
    const float* qc = qkv;
    if (dim == 128 && !snap && rows >= 64 && q4_gdn_chunk_on()) {
        gdn_chunked_scan(qc, decay, share, s, out, n_head, k_heads, rows, stream);
    } else if (const int cols = q4_gdn_cols(); cols > 0 && !snap && dim == 128 && rows > 1) {
        constexpr int kSgs = 4;   // sub-groups a work-group
        const int wgs = n_head * (dim / (cols * kSgs));
        auto go = [&](auto cols_c) {
            constexpr int C = decltype(cols_c)::value;
            q(stream).parallel_for(grid(wgs, 1, 1, kSgs * WARP), [=](sycl::nd_item<3> it) STRATA_SG32 {
                state_reg_cols<4, C>(Cu{it}, qc, decay, share, s, out, dim, n_head, k_heads, rows);
            });
        };
        if (cols == 2) go(std::integral_constant<int, 2>{});
        else if (cols == 4) go(std::integral_constant<int, 4>{});
        else go(std::integral_constant<int, 8>{});
    } else {
        per_switch(dim / WARP, [&](auto per_c) {
            constexpr int PER = decltype(per_c)::value;
            q(stream).parallel_for(grid(blocks, 1, 1, threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
                state_reg<PER>(Cu{it}, qc, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, sn);
            });
        });
    }
    gdn_out_sigmoid(out, z, o_norm, dim, n_head, rows, norm_eps, stream);
}

// gdn_step_seqs_impl<true>: the norm, the gates and the output's norm over every row at once, the state's update a
// work-group row (dimension y) a sequence, on its own rows and state (snapshot after its first row when snap[k] is
// given).  The sequences' tables are read with constant indices only (dev.hpp's pick()).
void gdn_step_seqs_sigmoid(float* qkv, float* alpha, float* beta, const float* dt, const float* a,
                           const SeqStates& seqs, const float* z, const float* o_norm, float* out, int dim,
                           int n_head, int k_heads, int rows, float norm_eps, void* stream) {
    if (dim % WARP != 0 || dim > 256) throw std::invalid_argument("gdn_step_seqs: a head of 32 to 256 values, in 32s");
    if (seqs.n < 1 || seqs.n > SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs: 1 to 32 sequences");
    if (seqs.snap_fmt != kSnapF32) throw std::invalid_argument("gdn_step_seqs_sigmoid: F32 snapshots only on SYCL");
    if (rows <= 0) return;
    gdn_norm_gates(qkv, alpha, beta, dt, a, dim, n_head, k_heads, rows, norm_eps, stream);
    const int columns = std::min(dim, 1024 / WARP);
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    const SeqStates S = seqs;
    const float* decay = alpha;
    const float* share = beta;
    const float* qc = qkv;
    per_switch(dim / WARP, [&](auto per_c) {
        constexpr int PER = decltype(per_c)::value;
        q(stream).parallel_for(grid(blocks, unsigned(S.n), 1, threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const int k = c.by();
            const size_t row0 = size_t(pick(S.first, k));
            const size_t row_n = (2 * size_t(k_heads) + n_head) * dim, d_inner = size_t(dim) * n_head;
            float* sp = static_cast<float*>(pick(S.snap, k));
            state_reg<PER>(c, qc + row0 * row_n, decay + row0 * n_head, share + row0 * n_head, pick(S.state, k),
                           out + row0 * d_inner, dim, n_head, k_heads, pick(S.rows, k), sp, 0, sp ? 1u : 0u);
        });
    });
    gdn_out_sigmoid(out, z, o_norm, dim, n_head, rows, norm_eps, stream);
}

}  // namespace strata::poly

// ---- native_mmvq.hpp's B6 mode
//
// On CUDA a lab layout of the exact multi-column products (STRATA_B6_MMVQ_ROWS; bitwise the default layout's sums).
// The SYCL mmvq has one exact multi-column layout, so the mode is kept and returned (Qwen4 sets 2 and restores it)
// and changes nothing.
namespace strata::kernels {
namespace {
int g_b6_rows = -1;
}
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() {
    if (g_b6_rows < 0) {
        const char* v = std::getenv("STRATA_B6_MMVQ_ROWS");
        g_b6_rows = v ? std::atoi(v) : 0;
    }
    return g_b6_rows;
}
}  // namespace strata::kernels
