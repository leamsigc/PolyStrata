// metal/src/poly/dmtp.metal - Native Metal kernels for strata::poly::DmtpDrafter.
// Mirrors engine/src/poly/dmtp_ops.cuh + engine/src/poly/dmtp_poly.cu 1:1 on Apple Silicon:
//   - T1 prefix conditioner, hyper-connection stream init/norm/inject/mix/combine
//   - Two-tap grouped dynamic convolutions (prepare + fused finish/clamp/HC-combine)
//   - Partial NeoX RoPE (double-float angle reduction, accurate past 1M positions) + FP16/Q8_0 ring store
//   - Split-K zero-smem HD=256 GQA ring attention (FP16 & Q8_0) + fused sigmoid output gate & Q8 quant
//   - Multi-column fused Q8_0 / BF16 GEMMs (1..3 matrices, 1..8 cols)
//   - Register-only top-16 streaming + candidate selector walk with Leviathan Philox draw
#include <metal_stdlib>
using namespace metal;

constant int kHeadDim = 256;
constant int kMaxHc = 64;
constant int kMaxAttnChunks = 64;
constant int kTopBlocks = 64;
constant int kTopK = 16;

constant char kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct DmtpArgs {
    device void* p[16];
    long i64[6];
    int n[14];
    float f[4];
};

inline float dmtp_bf16f(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline float dmtp_load_f16(device const uchar* p) {
    const ushort u = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(u));
}

inline bool dmtp_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

inline void dmtp_topk_step3(thread float& bv, thread int& bi, thread int& bp, ushort o) {
    const float ov = simd_shuffle_xor(bv, o);
    const int oi = simd_shuffle_xor(bi, o);
    const int op = simd_shuffle_xor(bp, o);
    if (dmtp_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

inline void dmtp_quant_block(float v, int blk, int col, int K, device char* xq, device float* xd, uint lane) {
    const float amax = simd_max(fabs(v));
    const float d = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    const int q = clamp(int(rint(v * inv)), -127, 127);
    xq[ulong(col) * ulong(K) + ulong(blk) * 32ul + ulong(lane)] = char(q);
    if (lane == 0u) xd[ulong(col) * ulong(K >> 5) + ulong(blk)] = d;
}

// Double-float angle calculation + modulo 2*pi reduction so RoPE stays exact past 1M positions without fp64.
inline void dmtp_partial_rope_cos_sin(long pos, int pair_idx, device const float* inv_hi_tbl,
                                      device const float* inv_lo_tbl, thread float& cs_out, thread float& sn_out) {
    const float inv_hi = inv_hi_tbl[pair_idx];
    const float inv_lo = inv_lo_tbl[pair_idx];
    const float p_hi = float(pos & ~1023L);
    const float p_lo = float(pos & 1023L);
    const float hi0 = p_hi * inv_hi;
    const float err0 = fma(p_hi, inv_hi, -hi0);
    const float lo0 = fma(p_lo, inv_hi, fma(p_hi, inv_lo, p_lo * inv_lo + err0));
    const float s = hi0 + lo0;
    const float s_lo = lo0 - (s - hi0);

    const float two_pi_hi = 6.2831854820251465f;
    const float two_pi_lo = -1.7484555314695172e-7f;
    const float k = rint(s / two_pi_hi);
    const float r_hi = fma(-k, two_pi_hi, s);
    const float ang = r_hi + (s_lo - k * two_pi_lo);
    cs_out = cos(ang);
    sn_out = sin(ang);
}

// ============================================================================
// 1. Load-time weight conversion & staging helpers
// ============================================================================

kernel void dmtp_bf16_to_f32(constant DmtpArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    device const ushort* src = static_cast<device const ushort*>(a.p[0]);
    device float* dst = static_cast<device float*>(a.p[1]);
    dst[i] = dmtp_bf16f(src[i]) + a.f[0];
}

kernel void dmtp_f32_to_bf16(constant DmtpArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    device const float* src = static_cast<device const float*>(a.p[0]);
    device ushort* dst = static_cast<device ushort*>(a.p[1]);
    const uint u = as_type<uint>(src[i]);
    const uint r = u + 0x7FFFu + ((u >> 16u) & 1u);
    dst[i] = ushort(r >> 16u);
}

kernel void dmtp_bf16_to_q8_row(constant DmtpArgs& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device char* qs = static_cast<device char*>(a.p[1]) + ulong(b) * 32ul;
    device half* dpl = static_cast<device half*>(a.p[2]);
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = dmtp_bf16f(s[i]);
        amax = max(amax, fabs(v[i]));
    }
    const float d = min(amax / 127.0f, 65504.0f);
    dpl[b] = half(d);
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        qs[i] = char(clamp(int(rint(v[i] * inv)), -127, 127));
    }
}

kernel void dmtp_bf16_to_q4_cb(constant DmtpArgs& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device uchar* out = static_cast<device uchar*>(a.p[1]) + ulong(b) * 18ul;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = dmtp_bf16f(s[i]);
        const float av = fabs(v[i]);
        if (av > amax) {
            amax = av;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const ushort dbits = as_type<ushort>(half(d));
    out[0] = uchar(dbits & 0xffu);
    out[1] = uchar(dbits >> 8u);
    const float inv = d != 0.0f ? (1.0f / d) : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int q0 = clamp(int(v[i] * inv + 8.5f), 0, 15);
        const int q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
        out[2 + i] = uchar(q0 | (q1 << 4));
    }
}

kernel void dmtp_gather_rows(constant DmtpArgs& a [[buffer(0)]], uint r [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const long row_bytes = a.i64[0], n_rows = a.i64[1];
    if (long(r) >= n_rows) return;
    const int idx = static_cast<device const int*>(a.p[1])[r];
    device const uchar* s = static_cast<device const uchar*>(a.p[0]) + ulong(idx) * ulong(row_bytes);
    device uchar* d = static_cast<device uchar*>(a.p[2]) + ulong(r) * ulong(row_bytes);
    for (long i = long(tid); i < row_bytes; i += 256) d[i] = s[i];
}

kernel void dmtp_copy_i32(constant DmtpArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < a.n[0]) static_cast<device int*>(a.p[0])[i] = static_cast<device const int*>(a.p[1])[i];
}

kernel void dmtp_pack_outputs(constant DmtpArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const int n_dflash = a.n[0];
    device const int* t1_tok = static_cast<device const int*>(a.p[0]);
    device const float* t1_prob = static_cast<device const float*>(a.p[1]);
    device const int* d_ids = static_cast<device const int*>(a.p[2]);
    device const float* d_conf = static_cast<device const float*>(a.p[3]);
    device int* m_ids = static_cast<device int*>(a.p[4]);
    device float* m_conf = static_cast<device float*>(a.p[5]);
    if (i == 0u) {
        m_ids[0] = *t1_tok;
        m_conf[0] = *t1_prob;
    } else if (int(i) <= n_dflash) {
        m_ids[i] = d_ids[i - 1u];
        m_conf[i] = d_conf[i - 1u];
    }
}

kernel void dmtp_tap_copy_rows(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const int n = a.n[0];
    const long src_stride = a.i64[0], out_stride = a.i64[1];
    const int i = int(tg.x) * 256 + int(tid);
    const int r = int(tg.y);
    if (i >= n) return;
    device const float* src = static_cast<device const float*>(a.p[0]);
    device float* out = static_cast<device float*>(a.p[1]);
    out[ulong(r) * ulong(out_stride) + ulong(i)] = src[ulong(r) * ulong(src_stride) + ulong(i)];
}

inline void dmtp_k4_scale_min(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

kernel void dmtp_embed_gather(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint tok_type = uint(a.n[0]);
    const int n_embd = a.n[1];
    const long n_vocab = a.i64[0];
    const int r = int(tg.y);
    const int i = int(tg.x) * 256 + int(tid);
    if (i >= n_embd) return;
    device const uchar* tok_embd = static_cast<device const uchar*>(a.p[0]);
    device const int* tokens = static_cast<device const int*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    long tok = long(tokens[r]);
    if (tok < 0 || tok >= n_vocab) tok = 0;
    float v = 0.0f;
    if (tok_type == 0u) {
        v = reinterpret_cast<device const float*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)];
    } else if (tok_type == 1u) {
        v = float(reinterpret_cast<device const half*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)]);
    } else if (tok_type == 30u) {
        v = dmtp_bf16f(reinterpret_cast<device const ushort*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)]);
    } else if (tok_type == 2u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 18ul;
        const float d = dmtp_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = float(q - 8) * d;
    } else if (tok_type == 6u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 22ul;
        const float d = dmtp_load_f16(blk);
        const uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        const int j = i & 31, jl = j & 15;
        const uchar b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? int(((qh >> jl) & 1u) << 4u) : int(((qh >> (jl + 16)) & 1u) << 4u);
        v = float((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 34ul;
        const float d = dmtp_load_f16(blk);
        v = d * float(as_type<char>(blk[2 + (i & 31)]));
    } else if (tok_type == 12u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 144ul;
        const float d = dmtp_load_f16(blk), dmin = dmtp_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        dmtp_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 13u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 176ul;
        const float d = dmtp_load_f16(blk), dmin = dmtp_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        dmtp_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[48 + 32 * (sb >> 1) + l];
        const uchar qh = blk[16 + l];
        const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 14u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 210ul;
        const float d = dmtp_load_f16(blk + 208);
        const int rem = i & 255, half_i = rem >> 7, rem128 = rem & 127, q_grp = rem128 >> 5, l = rem128 & 31;
        device const uchar* ql = blk + half_i * 64;
        device const uchar* qh = blk + 128 + half_i * 32;
        device const char* sc = reinterpret_cast<device const char*>(blk + 192 + half_i * 8);
        const int is = l >> 4;
        int q = 0;
        if (q_grp == 0) q = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (q_grp == 2) q = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        else q = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        v = d * float(sc[is + q_grp * 2]) * float(q);
    } else if (tok_type == 20u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 18ul;
        const float d = dmtp_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * float(kIq4NlValues[q]);
    } else if (tok_type == 23u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 136ul;
        const float d = dmtp_load_f16(blk);
        const ushort sh = ushort(blk[2]) | (ushort(blk[3]) << 8u);
        const int rem = i & 255, ib = rem >> 5, j = rem & 31;
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        const uchar b = blk[8 + ib * 16 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = dl * float(kIq4NlValues[q]);
    }
    out[ulong(r) * ulong(n_embd) + uint(i)] = v;
}

kernel void dmtp_host_embed_fill(constant DmtpArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const int n_embd = a.n[0], B = a.n[1];
    if (int(i) >= n_embd) return;
    device const float* pair_emb = static_cast<device const float*>(a.p[0]);
    device const float* mask_rows = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    out[i] = pair_emb[i];
    out[ulong(n_embd) + ulong(i)] = pair_emb[ulong(n_embd) + ulong(i)];
    for (int r = 2; r < B; ++r) {
        out[ulong(r) * ulong(n_embd) + ulong(i)] = mask_rows[ulong(r - 2) * ulong(n_embd) + ulong(i)];
    }
}

// ============================================================================
// 2. Planar Q8 quant, context RMSNorm, SwiGLU, Conditioner, HC Mixers, DynConv2
// ============================================================================

kernel void dmtp_quant_rows(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const int K = a.n[0];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int col = int(tg.y);
    const uint lane = tid & 31u;
    if (blk * 32 >= K) return;
    device const float* x = static_cast<device const float*>(a.p[0]);
    device char* xq = static_cast<device char*>(a.p[1]);
    device float* xd = static_cast<device float*>(a.p[2]);
    const float v = x[ulong(col) * ulong(K) + ulong(blk) * 32ul + ulong(lane)];
    dmtp_quant_block(v, blk, col, K, xq, xd, lane);
}

kernel void dmtp_ctx_rms_quant(constant DmtpArgs& a [[buffer(0)]], uint col [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int N = a.n[0];
    const float eps = a.f[0];
    const uint warp = tid >> 5u, lane = tid & 31u;
    device const float* h = static_cast<device const float*>(a.p[0]) + ulong(col) * ulong(N);
    device const float* gamma = static_cast<device const float*>(a.p[1]);
    device float* xn = a.p[2] ? (static_cast<device float*>(a.p[2]) + ulong(col) * ulong(N)) : nullptr;
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);

    float ss = 0.0f;
    for (int i = int(tid); i < N; i += 256) {
        const float v = h[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float scale = rsqrt(tot / float(N) + eps);
    for (int blk = int(warp); blk * 32 < N; blk += 8) {
        const int i = blk * 32 + int(lane);
        const float v = h[i] * scale * gamma[i];
        if (xn) xn[i] = v;
        if (xq) dmtp_quant_block(v, blk, int(col), N, xq, xd, lane);
    }
}

kernel void dmtp_swiglu_quant(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int I = a.n[0];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int b = int(tg.y);
    const uint lane = tid & 31u;
    if (blk * 32 >= I) return;
    const ulong i = ulong(b) * ulong(I) + ulong(blk) * 32ul + ulong(lane);
    const float g = static_cast<device const float*>(a.p[0])[i];
    const float u = static_cast<device const float*>(a.p[1])[i];
    const float y = (g / (1.0f + exp(-g))) * u;
    if (a.p[2]) static_cast<device float*>(a.p[2])[i] = y;
    if (a.p[3]) dmtp_quant_block(y, blk, b, I, static_cast<device char*>(a.p[3]), static_cast<device float*>(a.p[4]), lane);
}

// Plain gamma RMSNorm (NO +1) for T1 prefix conditioner
kernel void dmtp_conditioner_norm(constant DmtpArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int N = a.n[0];
    const float eps = a.f[0];
    const uint warp = tid >> 5u, lane = tid & 31u;
    device const float* h = static_cast<device const float*>(a.p[0]);
    device const float* gamma = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);

    float ss = 0.0f;
    for (int i = int(tid); i < N; i += 256) {
        const float v = h[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(tot / float(N) + eps);
    for (int blk = int(warp); blk * 32 < N; blk += 8) {
        const int i = blk * 32 + int(lane);
        const float y = h[i] * inv * gamma[i];
        if (out) out[i] = y;
        if (xq) dmtp_quant_block(y, blk, 0, N, xq, xd, lane);
    }
}

kernel void dmtp_block_init(constant DmtpArgs& a [[buffer(0)]], uint bi [[threadgroup_position_in_grid]],
                            uint ti [[thread_index_in_threadgroup]]) {
    const int t1_slot = a.n[0], hc = a.n[1], N = a.n[2];
    const int cols = (N + 255) / 256;
    const int row = int(bi) / (hc * cols);
    const int s = (int(bi) / cols) % hc;
    const int c = (int(bi) % cols) * 256 + int(ti);
    if (c >= N) return;
    device const float* emb = static_cast<device const float*>(a.p[0]);
    device const float* delta = static_cast<device const float*>(a.p[1]);
    device float* x = static_cast<device float*>(a.p[2]);
    x[(ulong(row) * ulong(hc) + ulong(s)) * ulong(N) + ulong(c)] =
        emb[ulong(row) * ulong(N) + ulong(c)] + (row == t1_slot ? delta[c] : 0.0f);
}

// Per-branch zero-centered Gemma RMSNorm (adds 1.0f + gamma) + optional Q8 quant across hc*N
kernel void dmtp_hc_norm(constant DmtpArgs& a [[buffer(0)]], uint s_u [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int hc = a.n[0], N = a.n[1];
    const float eps = a.f[0];
    const int s = int(s_u);
    const int row = s / hc, st = s % hc;
    const uint warp = tid >> 5u, lane = tid & 31u;
    const ulong base = ulong(s) * ulong(N);
    const ulong gb = ulong(st) * ulong(N);
    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* gamma = static_cast<device const float*>(a.p[1]);
    device float* xhat = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);

    float ss = 0.0f;
    for (int i = int(tid); i < N; i += 256) {
        const float v = x[base + ulong(i)];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(tot / float(N) + eps);

    const int wide = hc * N;
    const int blk_off = st * (N >> 5);
    for (int blk = int(warp); blk * 32 < N; blk += 8) {
        const int i = blk * 32 + int(lane);
        const float y = x[base + ulong(i)] * inv * (1.0f + gamma[gb + ulong(i)]);
        xhat[base + ulong(i)] = y;
        if (xq) dmtp_quant_block(y, blk_off + blk, row, wide, xq, xd, lane);
    }
}

kernel void dmtp_inject_bf16(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int hc = a.n[0], wide = a.n[1];
    const int i = int(tg.x);
    const int t = int(tg.y);
    device const float4* x4 = reinterpret_cast<device const float4*>(
        static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(wide));
    device const ushort4* b4 = reinterpret_cast<device const ushort4*>(
        static_cast<device const ushort*>(a.p[1]) + ulong(i) * ulong(wide));
    device float* inj = static_cast<device float*>(a.p[2]);

    float sum = 0.0f;
    const int n4 = wide >> 2;
    for (int k = int(tid); k < n4; k += 256) {
        const ushort4 w = b4[k];
        const float4 wf = float4(dmtp_bf16f(w.x), dmtp_bf16f(w.y), dmtp_bf16f(w.z), dmtp_bf16f(w.w));
        sum += dot(wf, x4[k]);
    }
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) red[tid >> 5u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        inj[ulong(t) * ulong(hc) + ulong(i)] =
            (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    }
}

kernel void dmtp_gate_pre(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const int hc = a.n[0], lowrank = a.n[1];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int col = int(tg.y);
    const uint lane = tid & 31u;
    const int c = blk * 32 + int(lane);
    if (c >= lowrank) return;
    device const float* z = static_cast<device const float*>(a.p[0]);
    device float* out = static_cast<device float*>(a.p[1]);
    device char* xq = static_cast<device char*>(a.p[2]);
    device float* xd = static_cast<device float*>(a.p[3]);
    const float v = z[ulong(col) * ulong(lowrank) + ulong(c)] / float(hc);
    const float y = v / (1.0f + exp(-v));
    if (out) out[ulong(col) * ulong(lowrank) + ulong(c)] = y;
    if (xq) dmtp_quant_block(y, blk, col, lowrank, xq, xd, lane);
}

kernel void dmtp_mix_mean(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const int hc = a.n[0], N = a.n[1];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int t = int(tg.y);
    const uint lane = tid & 31u;
    const int c = blk * 32 + int(lane);
    if (c >= N) return;
    device const float* w = static_cast<device const float*>(a.p[0]);
    device const float* xhat = static_cast<device const float*>(a.p[1]);
    device float* mixed = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);
    float s = 0.0f;
    for (int k = 0; k < hc; ++k) {
        const ulong j = (ulong(t) * ulong(hc) + ulong(k)) * ulong(N) + ulong(c);
        s = fma(1.0f / (1.0f + exp(-w[j])), xhat[j], s);
    }
    const float y = s / float(hc);
    if (mixed) mixed[ulong(t) * ulong(N) + ulong(c)] = y;
    if (xq) dmtp_quant_block(y, blk, t, N, xq, xd, lane);
}

kernel void dmtp_dyn_conv2_prepare(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const int N = a.n[0], group = a.n[1], dyn_stride = a.n[2];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int b = int(tg.y);
    const uint lane = tid & 31u;
    const int c = blk * 32 + int(lane);
    if (c >= N) return;
    const int groups = N / group;
    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* out = static_cast<device float*>(a.p[3]);
    device char* xq = static_cast<device char*>(a.p[4]);
    device float* xd = static_cast<device float*>(a.p[5]);

    float acc = (base[c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(c / group)]) * x[ulong(b) * ulong(N) + ulong(c)];
    if (b >= 1) {
        acc = fma(base[N + c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(groups + c / group)],
                  x[ulong(b - 1) * ulong(N) + ulong(c)], acc);
    }
    if (out) out[ulong(b) * ulong(N) + ulong(c)] = acc;
    if (xq) dmtp_quant_block(acc, blk, b, N, xq, xd, lane);
}

kernel void dmtp_dyn_conv2_finish_combine(constant DmtpArgs& a [[buffer(0)]], uint b_u [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[kMaxHc];
    const int hc = a.n[0], N = a.n[1], group = a.n[2], dyn_stride = a.n[3];
    const float clamp_abs = a.f[0];
    const int b = int(b_u);
    const int groups = N / group;
    device const float* out_sub = static_cast<device const float*>(a.p[0]);
    device const float* dyn_finish = static_cast<device const float*>(a.p[1]);
    device const float* base_finish = static_cast<device const float*>(a.p[2]);
    device const float* inj = static_cast<device const float*>(a.p[3]);
    device float* x = static_cast<device float*>(a.p[4]);

    if (int(tid) < hc) gate[tid] = 2.0f / (1.0f + exp(-inj[ulong(b) * ulong(hc) + ulong(tid)] / float(hc)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(tid); c < N; c += 256) {
        float yv = (base_finish[c] + dyn_finish[ulong(b) * ulong(dyn_stride) + ulong(c / group)]) *
                   out_sub[ulong(b) * ulong(N) + ulong(c)];
        if (b >= 1) {
            yv = fma(base_finish[N + c] + dyn_finish[ulong(b) * ulong(dyn_stride) + ulong(groups + c / group)],
                     out_sub[ulong(b - 1) * ulong(N) + ulong(c)], yv);
        }
        if (clamp_abs > 0.0f) yv = clamp(yv, -clamp_abs, clamp_abs);
        for (int i = 0; i < hc; ++i) {
            const ulong idx = (ulong(b) * ulong(hc) + ulong(i)) * ulong(N) + ulong(c);
            x[idx] = fma(gate[i], yv, x[idx]);
        }
    }
}

// ============================================================================
// 3. Partial NeoX RoPE (rot=64 of HD=256) + Q/K Norm + FP16 / Q8_0 Ring Store
// ============================================================================

template <bool KV_Q8>
kernel void dmtp_block_qk_prepare_ring_kernel(constant DmtpArgs& a [[buffer(0)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    threadgroup float y[kHeadDim];
    const int b = int(tg.x);
    const int hh = int(tg.y);
    const int rot = a.n[0], n_head = a.n[1], n_kv = a.n[2];
    const float eps = a.f[0];
    const long cap = a.i64[0];
    device const int* pos_dev = static_cast<device const int*>(a.p[5]);
    const long p0 = pos_dev ? long(*pos_dev) : a.i64[1];
    const long pos = p0 + long(b);
    const int half_rot = rot >> 1;

    device const float* inv_hi = static_cast<device const float*>(a.p[12]);
    device const float* inv_lo = static_cast<device const float*>(a.p[13]);

    if (hh < n_head) {
        device const float* qfull = static_cast<device const float*>(a.p[0]);
        device const float* q_norm = static_cast<device const float*>(a.p[3]);
        device float* qo = static_cast<device float*>(a.p[6]);
        const ulong qoff = ((ulong(b) * ulong(n_head) + ulong(hh)) * 2ul) * ulong(kHeadDim) + ulong(d);
        const float x = qfull[qoff];
        const float ss = simd_sum(x * x);
        if ((d & 31u) == 0u) red[d >> 5u] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float v = x * rsqrt(tot / float(kHeadDim) + eps) * (1.0f + q_norm[d]);
        y[d] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float out_v = v;
        if (int(d) < rot) {
            const int pi = (int(d) < half_rot) ? int(d) : (int(d) - half_rot);
            float cs, sn;
            dmtp_partial_rope_cos_sin(pos, pi, inv_hi, inv_lo, cs, sn);
            out_v = (int(d) < half_rot) ? (v * cs - y[d + uint(half_rot)] * sn) : (v * cs + y[d - uint(half_rot)] * sn);
        }
        qo[(ulong(b) * ulong(n_head) + ulong(hh)) * ulong(kHeadDim) + ulong(d)] = out_v;
    } else {
        const int h = hh - n_head;
        device const float* kb = static_cast<device const float*>(a.p[1]);
        device const float* vb = static_cast<device const float*>(a.p[2]);
        device const float* k_norm = static_cast<device const float*>(a.p[4]);
        const ulong koff = (ulong(b) * ulong(n_kv) + ulong(h)) * ulong(kHeadDim) + ulong(d);
        const float x = kb[koff];
        const float ss = simd_sum(x * x);
        if ((d & 31u) == 0u) red[d >> 5u] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
        const float v = x * rsqrt(tot / float(kHeadDim) + eps) * (1.0f + k_norm[d]);
        y[d] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kv = v;
        if (int(d) < rot) {
            const int pi = (int(d) < half_rot) ? int(d) : (int(d) - half_rot);
            float cs, sn;
            dmtp_partial_rope_cos_sin(pos, pi, inv_hi, inv_lo, cs, sn);
            kv = (int(d) < half_rot) ? (v * cs - y[d + uint(half_rot)] * sn) : (v * cs + y[d - uint(half_rot)] * sn);
        }
        const float vv = vb[koff];
        const long slot = pos % cap;
        const ulong dst_off = (ulong(slot) * ulong(n_kv) + ulong(h)) * ulong(kHeadDim) + ulong(d);
        if (!KV_Q8) {
            static_cast<device half*>(a.p[7])[dst_off] = half(kv);
            static_cast<device half*>(a.p[8])[dst_off] = half(vv);
        } else {
            const uint blk = d >> 5u, lane = d & 31u;
            const float amax_k = simd_max(fabs(kv));
            const float dk = min(amax_k / 127.0f, 65504.0f / 127.0f);
            const float ik = dk > 0.0f ? (1.0f / dk) : 0.0f;
            static_cast<device char*>(a.p[7])[dst_off] = char(clamp(int(rint(kv * ik)), -127, 127));

            const float amax_v = simd_max(fabs(vv));
            const float dv = min(amax_v / 127.0f, 65504.0f / 127.0f);
            const float iv = dv > 0.0f ? (1.0f / dv) : 0.0f;
            static_cast<device char*>(a.p[9])[dst_off] = char(clamp(int(rint(vv * iv)), -127, 127));

            if (lane == 0u) {
                const ulong soff = (ulong(slot) * ulong(n_kv) + ulong(h)) * 8ul + ulong(blk);
                static_cast<device half*>(a.p[8])[soff] = half(dk);
                static_cast<device half*>(a.p[10])[soff] = half(dv);
            }
        }
    }
}

template [[host_name("dmtp_block_qk_prepare_ring_f16")]]
kernel decltype(dmtp_block_qk_prepare_ring_kernel<false>) dmtp_block_qk_prepare_ring_kernel<false>;
template [[host_name("dmtp_block_qk_prepare_ring_q8")]]
kernel decltype(dmtp_block_qk_prepare_ring_kernel<true>) dmtp_block_qk_prepare_ring_kernel<true>;

template <bool KV_Q8>
kernel void dmtp_ctx_kv_ring_store_kernel(constant DmtpArgs& a [[buffer(0)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    threadgroup float y[kHeadDim];
    const int r = int(tg.x);
    const int h = int(tg.y);
    const int rot = a.n[0], n_kv = a.n[1];
    const float eps = a.f[0];
    const long cap = a.i64[0];
    device const int* pos_dev = static_cast<device const int*>(a.p[3]);
    const long p0 = pos_dev ? long(*pos_dev) : a.i64[1];
    const long pos = p0 + long(r);
    const int half_rot = rot >> 1;

    device const float* kb = static_cast<device const float*>(a.p[0]);
    device const float* vb = static_cast<device const float*>(a.p[1]);
    device const float* k_norm = static_cast<device const float*>(a.p[2]);
    device const float* inv_hi = static_cast<device const float*>(a.p[8]);
    device const float* inv_lo = static_cast<device const float*>(a.p[9]);

    const ulong koff = (ulong(r) * ulong(n_kv) + ulong(h)) * ulong(kHeadDim) + ulong(d);
    const float x = kb[koff];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float v = x * rsqrt(tot / float(kHeadDim) + eps) * (1.0f + k_norm[d]);
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kv = v;
    if (int(d) < rot) {
        const int pi = (int(d) < half_rot) ? int(d) : (int(d) - half_rot);
        float cs, sn;
        dmtp_partial_rope_cos_sin(pos, pi, inv_hi, inv_lo, cs, sn);
        kv = (int(d) < half_rot) ? (v * cs - y[d + uint(half_rot)] * sn) : (v * cs + y[d - uint(half_rot)] * sn);
    }
    const float vv = vb[koff];
    const long slot = pos % cap;
    const ulong dst_off = (ulong(slot) * ulong(n_kv) + ulong(h)) * ulong(kHeadDim) + ulong(d);
    if (!KV_Q8) {
        static_cast<device half*>(a.p[4])[dst_off] = half(kv);
        static_cast<device half*>(a.p[5])[dst_off] = half(vv);
    } else {
        const uint blk = d >> 5u, lane = d & 31u;
        const float amax_k = simd_max(fabs(kv));
        const float dk = min(amax_k / 127.0f, 65504.0f / 127.0f);
        const float ik = dk > 0.0f ? (1.0f / dk) : 0.0f;
        static_cast<device char*>(a.p[4])[dst_off] = char(clamp(int(rint(kv * ik)), -127, 127));

        const float amax_v = simd_max(fabs(vv));
        const float dv = min(amax_v / 127.0f, 65504.0f / 127.0f);
        const float iv = dv > 0.0f ? (1.0f / dv) : 0.0f;
        static_cast<device char*>(a.p[6])[dst_off] = char(clamp(int(rint(vv * iv)), -127, 127));

        if (lane == 0u) {
            const ulong soff = (ulong(slot) * ulong(n_kv) + ulong(h)) * 8ul + ulong(blk);
            static_cast<device half*>(a.p[5])[soff] = half(dk);
            static_cast<device half*>(a.p[7])[soff] = half(dv);
        }
    }
}

template [[host_name("dmtp_ctx_kv_ring_store_f16")]]
kernel decltype(dmtp_ctx_kv_ring_store_kernel<false>) dmtp_ctx_kv_ring_store_kernel<false>;
template [[host_name("dmtp_ctx_kv_ring_store_q8")]]
kernel decltype(dmtp_ctx_kv_ring_store_kernel<true>) dmtp_ctx_kv_ring_store_kernel<true>;

// ============================================================================
// 4. Split-K Zero-SMEM HD=256 GQA Ring Attention (FP16 & Q8_0) + Fused Gate
// ============================================================================
// Grid: (n_tiles * B, kMaxAttnChunks), Threads: 128 (4 SIMD groups = 4 Q heads per TG).
// Each SIMD lane owns 8 dims (float4 a, b -> 32 * 8 = 256). ZERO threadgroup memory, ZERO barriers!

template <bool KV_Q8>
kernel void dmtp_attn_part_kernel(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const int n_tokens = a.n[0], n_head = a.n[1], n_kv = a.n[2], q_tiles = a.n[3];
    const float scale = a.f[0];
    const long cap = a.i64[0], window = a.i64[1], min_pos = a.i64[2];
    device const int* pos_dev = static_cast<device const int*>(a.p[5]);
    const long p0 = pos_dev ? long(*pos_dev) : a.i64[3];
    const long lo = (window > 0L) ? max(min_pos, p0 - window + 1L) : min_pos;
    const long hi = p0 + long(n_tokens);
    const long nkeys = hi - lo;

    const int tile_idx = int(tg.x) / n_tokens;
    const int tok = int(tg.x) - tile_idx * n_tokens;
    const int chunk = int(tg.y);
    const int sg = int(tid >> 5u);
    const uint lane = tid & 31u;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = n_head / n_kv;
    const int qh = kvh * gqa + qt * 4 + sg;
    if (qh >= n_head) return;

    device float* pbase =
        static_cast<device float*>(a.p[6]) + ((ulong(chunk) * ulong(n_tokens) + ulong(tok)) * ulong(n_head) + ulong(qh)) * 258ul;

    const long stride = max(1L, (nkeys + long(kMaxAttnChunks) - 1L) / long(kMaxAttnChunks));
    const long k_begin = lo + long(chunk) * stride;
    if (k_begin >= hi || nkeys <= 0L) {
        if (lane == 0u) {
            pbase[0] = -INFINITY;
            pbase[1] = 0.0f;
        }
        return;
    }
    const long k_end = min(hi, k_begin + stride);

    device const float* q = static_cast<device const float*>(a.p[0]);
    const ulong qoff = (ulong(tok) * ulong(n_head) + ulong(qh)) * ulong(kHeadDim) + ulong(lane) * 8ul;
    const float4 qa = (*reinterpret_cast<device const float4*>(q + qoff)) * scale;
    const float4 qb = (*reinterpret_cast<device const float4*>(q + qoff + 4ul)) * scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 oa = float4(0.0f);
    float4 ob = float4(0.0f);

    const uint blk = lane >> 2u;   // lane * 8 / 32 = lane / 4 (0..7)
    for (long key = k_begin; key < k_end; ++key) {
        const long slot = key % cap;
        const ulong off = (ulong(slot) * ulong(n_kv) + ulong(kvh)) * ulong(kHeadDim) + ulong(lane) * 8ul;
        float4 ka, kb, va, vb;
        if (!KV_Q8) {
            device const half* kf = static_cast<device const half*>(a.p[1]) + off;
            device const half* vf = static_cast<device const half*>(a.p[3]) + off;
            ka = float4(*reinterpret_cast<device const half4*>(kf));
            kb = float4(*reinterpret_cast<device const half4*>(kf + 4));
            va = float4(*reinterpret_cast<device const half4*>(vf));
            vb = float4(*reinterpret_cast<device const half4*>(vf + 4));
        } else {
            const ulong soff = (ulong(slot) * ulong(n_kv) + ulong(kvh)) * 8ul + ulong(blk);
            const float sk = float(static_cast<device const half*>(a.p[2])[soff]);
            const float sv = float(static_cast<device const half*>(a.p[4])[soff]);
            device const char* kc = static_cast<device const char*>(a.p[1]) + off;
            device const char* vc = static_cast<device const char*>(a.p[3]) + off;
            ka = float4(*reinterpret_cast<device const char4*>(kc)) * sk;
            kb = float4(*reinterpret_cast<device const char4*>(kc + 4)) * sk;
            va = float4(*reinterpret_cast<device const char4*>(vc)) * sv;
            vb = float4(*reinterpret_cast<device const char4*>(vc + 4)) * sv;
        }
        const float sc = simd_sum(dot(qa, ka) + dot(qb, kb));
        const float mn = max(m_i, sc);
        const float corr = (m_i == -INFINITY) ? 0.0f : exp(m_i - mn);
        const float p = exp(sc - mn);
        l_i = fma(l_i, corr, p);
        oa = fma(float4(p), va, oa * corr);
        ob = fma(float4(p), vb, ob * corr);
        m_i = mn;
    }

    if (lane == 0u) {
        pbase[0] = m_i;
        pbase[1] = l_i;
    }
    *reinterpret_cast<device float4*>(pbase + 2u + lane * 8u) = oa;
    *reinterpret_cast<device float4*>(pbase + 2u + lane * 8u + 4u) = ob;
}

template [[host_name("dmtp_attn_part_f16")]]
kernel decltype(dmtp_attn_part_kernel<false>) dmtp_attn_part_kernel<false>;
template [[host_name("dmtp_attn_part_q8")]]
kernel decltype(dmtp_attn_part_kernel<true>) dmtp_attn_part_kernel<true>;

// Merge split-K chunks, apply fused sigmoid output gate from qfull, and optionally quantize ga to Q8_0!
kernel void dmtp_attn_merge_gate(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint d [[thread_index_in_threadgroup]]) {
    const int n_tokens = a.n[0], n_head = a.n[1];
    const long window = a.i64[0], min_pos = a.i64[1];
    device const int* pos_dev = static_cast<device const int*>(a.p[1]);
    const long p0 = pos_dev ? long(*pos_dev) : a.i64[2];
    const long lo = (window > 0L) ? max(min_pos, p0 - window + 1L) : min_pos;
    const long nkeys = (p0 + long(n_tokens)) - lo;
    const long stride = max(1L, (nkeys + long(kMaxAttnChunks) - 1L) / long(kMaxAttnChunks));
    const int active_chunks = (nkeys <= 0L) ? 0 : int(min(long(kMaxAttnChunks), (nkeys + stride - 1L) / stride));

    const int h = int(tg.x);
    const int tok = int(tg.y);
    device const float* part = static_cast<device const float*>(a.p[0]);
    device const float* gate_q = static_cast<device const float*>(a.p[2]);
    device float* ga_out = static_cast<device float*>(a.p[3]);
    device char* xq = static_cast<device char*>(a.p[4]);
    device float* xd = static_cast<device float*>(a.p[5]);

    const ulong row_stride = ulong(n_tokens) * ulong(n_head) * 258ul;
    const ulong head_off = (ulong(tok) * ulong(n_head) + ulong(h)) * 258ul;

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) {
        M = max(M, part[ulong(c) * row_stride + head_off]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        device const float* p = part + ulong(c) * row_stride + head_off;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2u + d], w, o);
    }
    float val = L > 0.0f ? (o / L) : 0.0f;
    if (gate_q != nullptr) {
        const float gv = gate_q[((ulong(tok) * ulong(n_head) + ulong(h)) * 2ul + 1ul) * ulong(kHeadDim) + ulong(d)];
        val = val / (1.0f + exp(-gv));
    }
    if (ga_out != nullptr) {
        ga_out[(ulong(tok) * ulong(n_head) + ulong(h)) * ulong(kHeadDim) + ulong(d)] = val;
    }
    if (xq != nullptr) {
        dmtp_quant_block(val, h * (kHeadDim >> 5) + int(d >> 5u), tok, n_head * kHeadDim, xq, xd, d & 31u);
    }
}

// ============================================================================
// 5. Multi-Column Fused GEMMs (1..3 matrices, 1..8 cols, 4 SIMD groups = 4 rows/TG)
// ============================================================================

inline int dmtp_pick_seg(constant DmtpArgs& a, int row_g) {
    int s = 0;
    if (a.n[6] > 1 && row_g >= a.n[3]) s = 1;
    if (a.n[6] > 2 && row_g >= a.n[5]) s = 2;
    return s;
}

inline int dmtp_dot_i8x16(uint4 w_u, uint4 x_u) {
    const short4 w0 = short4(as_type<char4>(w_u.x)), x0 = short4(as_type<char4>(x_u.x));
    const short4 w1 = short4(as_type<char4>(w_u.y)), x1 = short4(as_type<char4>(x_u.y));
    const short4 w2 = short4(as_type<char4>(w_u.z)), x2 = short4(as_type<char4>(x_u.z));
    const short4 w3 = short4(as_type<char4>(w_u.w)), x3 = short4(as_type<char4>(x_u.w));
    const int4 p = int4(w0 * x0) + int4(w1 * x1) + int4(w2 * x2) + int4(w3 * x3);
    return (p.x + p.y) + (p.z + p.w);
}

template <int NSG>
kernel void dmtp_gemm_q8_t(constant DmtpArgs& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * NSG + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = dmtp_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const char* wq = static_cast<device const char*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(lane) * 16; start < n_in; start += 512) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        const uint4 wu = *reinterpret_cast<device const uint4*>(wq + start);
        for (int c = 0; c < ncols; ++c) {
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            acc[c] = fma(dw * dx, float(dmtp_dot_i8x16(wu, xu)), acc[c]);
        }
    }
    for (int c = 0; c < ncols; ++c) {
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

template [[host_name("dmtp_gemm_q8")]]   kernel decltype(dmtp_gemm_q8_t<4>) dmtp_gemm_q8_t<4>;
template [[host_name("dmtp_gemm_q8_2")]] kernel decltype(dmtp_gemm_q8_t<2>) dmtp_gemm_q8_t<2>;

// 4-warp split-K Q8_0 GEMM (1 row/TG, 128 threads) for small/medium projections on high-core-count GPUs.
kernel void dmtp_gemm_q8_k4(constant DmtpArgs& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[4][8];
    const int row_g = int(grp);
    if (row_g >= a.n[7]) return;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const int seg = dmtp_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const char* wq = static_cast<device const char*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(tid) * 16; start < n_in; start += 2048) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        const uint4 wu = *reinterpret_cast<device const uint4*>(wq + start);
        for (int c = 0; c < ncols; ++c) {
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            acc[c] = fma(dw * dx, float(dmtp_dot_i8x16(wu, xu)), acc[c]);
        }
    }
    for (int c = 0; c < ncols; ++c) {
        const float s = simd_sum(acc[c]);
        if (lane == 0u) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < ncols) {
        y[ulong(tid) * ulong(n_out) + ulong(local_row)] =
            (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
    }
}

kernel void dmtp_gemm_bf16(constant DmtpArgs& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = dmtp_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int n4 = n_in >> 2;

    device const ushort4* w4 = reinterpret_cast<device const ushort4*>(
        static_cast<device const ushort*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in));
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const float4* x4 = static_cast<device const float4*>(a.p[9]);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = int(lane); k < n4; k += 32) {
        const ushort4 u = w4[k];
        const float4 wf = float4(dmtp_bf16f(u.x), dmtp_bf16f(u.y), dmtp_bf16f(u.z), dmtp_bf16f(u.w));
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            acc[c] += dot(wf, x4[ulong(c) * ulong(n4) + ulong(k)]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

// ============================================================================
// 6. Top-16 Streaming + Candidate Selector Walk + Leviathan Philox Draw
// ============================================================================

kernel void dmtp_topk_part(constant DmtpArgs& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float wv[8];
    threadgroup int wi[8], wt[8];

    const int n = a.n[0];
    const int row = int(tg.x), blk = int(tg.y);
    const uint lane = tid & 31u, warp = tid >> 5u;
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    float lv[kTopK];
    int li[kTopK];
    for (int j = 0; j < kTopK; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
    }

    device const float* lrow = static_cast<device const float*>(a.p[0]) + ulong(row) * ulong(n);
    for (int i = c0 + int(tid); i < c1; i += 256) {
        float v = lrow[i];
        int id = i;
        if (!(v > lv[kTopK - 1])) continue;
        for (int j = 0; j < kTopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v;
                li[j] = id;
                v = tv;
                id = ti;
            }
        }
    }

    device float* cval = static_cast<device float*>(a.p[1]);
    device int* cidx = static_cast<device int*>(a.p[2]);
    for (int k = 0; k < kTopK; ++k) {
        float v = lv[0];
        int id = li[0];
        int who = int(tid);
        dmtp_topk_step3(v, id, who, 16);
        dmtp_topk_step3(v, id, who, 8);
        dmtp_topk_step3(v, id, who, 4);
        dmtp_topk_step3(v, id, who, 2);
        dmtp_topk_step3(v, id, who, 1);
        if (lane == 0u) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (dmtp_better(wv[w], wi[w], bv, bi)) {
                bv = wv[w];
                bi = wi[w];
                bw = wt[w];
            }
        }
        if (tid == 0u) {
            const ulong o = (ulong(row) * ulong(kTopBlocks) + ulong(blk)) * ulong(kTopK) + ulong(k);
            cval[o] = bv;
            cidx[o] = (bv == -INFINITY) ? -1 : bi;
        }
        if (int(tid) == bw) {
            for (int j = 0; j < kTopK - 1; ++j) {
                lv[j] = lv[j + 1];
                li[j] = li[j + 1];
            }
            lv[kTopK - 1] = -INFINITY;
            li[kTopK - 1] = 0x7fffffff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dmtp_topk_merge(constant DmtpArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int NC = kTopBlocks * kTopK;
    threadgroup float sv[NC];
    threadgroup int si[NC];
    threadgroup float wv[8];
    threadgroup int wi[8], wp[8];

    device const float* cval = static_cast<device const float*>(a.p[0]);
    device const int* cidx = static_cast<device const int*>(a.p[1]);
    device const int* idx_map = static_cast<device const int*>(a.p[2]);
    device float* val = static_cast<device float*>(a.p[3]);
    device int* tok = static_cast<device int*>(a.p[4]);

    for (int i = int(tid); i < NC; i += 256) {
        sv[i] = cval[ulong(row) * ulong(NC) + ulong(i)];
        si[i] = cidx[ulong(row) * ulong(NC) + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < kTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = int(tid); i < NC; i += 256) {
            if (si[i] >= 0 && dmtp_better(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        dmtp_topk_step3(bv, bi, bp, 16);
        dmtp_topk_step3(bv, bi, bp, 8);
        dmtp_topk_step3(bv, bi, bp, 4);
        dmtp_topk_step3(bv, bi, bp, 2);
        dmtp_topk_step3(bv, bi, bp, 1);
        if ((tid & 31u) == 0u) {
            wv[tid >> 5u] = bv;
            wi[tid >> 5u] = bi;
            wp[tid >> 5u] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w) {
                if (dmtp_better(wv[w], wi[w], v, ix)) {
                    v = wv[w];
                    ix = wi[w];
                    p = wp[w];
                }
            }
            if (p >= 0) si[p] = -1;
            val[row * uint(kTopK) + uint(k)] = v;
            tok[row * uint(kTopK) + uint(k)] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline float dmtp_q4row_at(device const uchar* row, int i) {
    device const uchar* blk = row + ulong(i >> 5) * 18ul;
    const float d = dmtp_load_f16(blk);
    const int j = i & 31;
    const uchar b = blk[2 + (j & 15)];
    return float(((j < 16) ? (b & 15) : (b >> 4)) - 8) * d;
}

inline float dmtp_philox_uniform(ulong seed, ulong counter) {
    uint k0 = uint(seed);
    uint k1 = uint(seed >> 32);
    uint c0 = uint(counter);
    uint c1 = uint(counter >> 32);
    uint c2 = 0u, c3 = 0u;
    for (int r = 0; r < 10; ++r) {
        const ulong p0 = ulong(0xD2511F53u) * ulong(c0);
        const ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);
        const uint lo0 = uint(p0), hi0 = uint(p0 >> 32);
        const uint lo1 = uint(p1), hi1 = uint(p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return float(c0 >> 8u) * (1.0f / 16777216.0f);
}

template <bool Q4>
kernel void dmtp_select_kernel(constant DmtpArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup int prev;

    device const float* hp = static_cast<device const float*>(a.p[0]);
    device const float* unary = static_cast<device const float*>(a.p[1]);
    device const int* tok = static_cast<device const int*>(a.p[2]);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* start_tok = static_cast<device const int*>(a.p[5]);
    device int* out_tok = static_cast<device int*>(a.p[6]);
    device float* out_prob = static_cast<device float*>(a.p[7]);
    device const int* draw_meta = static_cast<device const int*>(a.p[8]);
    device int* out_q_ids = static_cast<device int*>(a.p[9]);
    device float* out_q_p = static_cast<device float*>(a.p[10]);
    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1];

    const uint w = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        int anc = *start_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        prev = anc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < rows; ++i) {
        if (Q4) {
            device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
            vp[tid] = dmtp_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        } else {
            vp[tid] = dmtp_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && long(t) < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if (Q4) {
                    device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                    for (int e = 0; e < 8; ++e) acc = fma(dmtp_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                } else {
                    device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                        succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                    const ushort4 u0 = sr[0], u1 = sr[1];
                    const float4 s0 = float4(dmtp_bf16f(u0.x), dmtp_bf16f(u0.y), dmtp_bf16f(u0.z), dmtp_bf16f(u0.w));
                    const float4 s1 = float4(dmtp_bf16f(u1.x), dmtp_bf16f(u1.y), dmtp_bf16f(u1.z), dmtp_bf16f(u1.w));
                    const uint b0 = lane * 8u;
                    const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                    const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                    acc = dot(s0, v0) + dot(s1, v1);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) sc[j] = valid ? (unary[i * kTopK + j] + acc) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kTopK; ++j) {
                if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                    bv = sc[j];
                    bj = j;
                }
            }
            float z = 0.0f;
            for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : exp(sc[j] - bv);

            const float draw_temp = draw_meta ? as_type<float>(draw_meta[0]) : 0.0f;
            int pick = bj;
            if (draw_temp > 0.0f) {
                const ulong seed = ulong(uint(draw_meta[1])) | (ulong(uint(draw_meta[2])) << 32);
                const ulong counter = ulong(uint(draw_meta[3])) | (ulong(uint(draw_meta[4])) << 32);
                const float inv_t = 1.0f / draw_temp;
                float qw[kTopK];
                float zt = 0.0f;
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : exp((sc[j] - bv) * inv_t));
                    qw[j] = e;
                    zt += e;
                }
                if (zt > 0.0f) {
                    const float inv_zt = 1.0f / zt;
                    const float u = dmtp_philox_uniform(seed, counter + 1ul + ulong(i));
                    float cum = 0.0f;
                    int chosen = -1;
                    int last_pos = bj;
                    for (int j = 0; j < kTopK; ++j) {
                        const float pj = qw[j] * inv_zt;
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = pj;
                        if (pj > 0.0f) {
                            last_pos = j;
                            cum += pj;
                            if (chosen < 0 && u < cum) chosen = j;
                        }
                    }
                    pick = (chosen >= 0) ? chosen : last_pos;
                } else {
                    for (int j = 0; j < kTopK; ++j) {
                        if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                        if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                    }
                }
            }
            out_tok[i] = tok[i * kTopK + pick];
            out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (out_tok[i] >= 0 && long(out_tok[i]) < vocab_size) ? out_tok[i] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("dmtp_select_bf16")]] kernel decltype(dmtp_select_kernel<false>) dmtp_select_kernel<false>;
template [[host_name("dmtp_select_q4")]] kernel decltype(dmtp_select_kernel<true>) dmtp_select_kernel<true>;

struct alignas(16) DmtpPolyTreeSpec {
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

inline void dmtp_fill_linear_tree(device DmtpPolyTreeSpec* ts, int n) {
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    ts->n = char(n);
    ts->is_linear = 1;
    for (int i = 0; i < 6; ++i) ts->_pad[i] = 0;
    for (int b = 0; b < 8; ++b) {
        ts->parent[b] = (b == 0) ? char(-1) : char(b - 1);
        ts->depth[b] = char(b);
        ts->branch_slot[b] = char(-1);
        ts->mask[b] = ushort((1u << (b + 1)) - 1u);
        for (int d = 0; d < 8; ++d) ts->anc[b][d] = (d <= b) ? char(d) : char(0);
        ts->gdn_anc[b][0] = char(b - 3);
        ts->gdn_anc[b][1] = char(b - 2);
        ts->gdn_anc[b][2] = char(b - 1);
        ts->ple_anc[b][0] = char(b - 9);
        ts->ple_anc[b][1] = char(b - 6);
        ts->ple_anc[b][2] = char(b - 3);
    }
}

template <bool Q4>
kernel void dmtp_select_tree_kernel(constant DmtpArgs& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup float cand_prob[8][kTopK];
    threadgroup uchar cand_used[8][kTopK];
    threadgroup int raw_tok[8];
    threadgroup char raw_par[8];
    threadgroup char raw_dep[8];
    threadgroup char raw_nch[8];
    threadgroup float raw_prob[8];
    threadgroup int expand_u;
    threadgroup int ch[8][8];
    threadgroup int ch_cnt[8];
    threadgroup int stk[8];
    threadgroup int dfs_to_raw[8];
    threadgroup int raw_to_dfs[8];

    device const float* hp = static_cast<device const float*>(a.p[0]);
    device const float* unary = static_cast<device const float*>(a.p[1]);
    device const int* tok = static_cast<device const int*>(a.p[2]);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* start_tok = static_cast<device const int*>(a.p[5]);
    device int* out_tok = static_cast<device int*>(a.p[6]);
    device float* out_prob = static_cast<device float*>(a.p[7]);
    device const int* draw_meta = static_cast<device const int*>(a.p[8]);
    device int* out_q_ids = static_cast<device int*>(a.p[9]);
    device float* out_q_p = static_cast<device float*>(a.p[10]);
    device DmtpPolyTreeSpec* out_tree = static_cast<device DmtpPolyTreeSpec*>(a.p[11]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[12]);
    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1], max_width = a.n[2];
    const float tree_temp = a.f[0], depth_decay = a.f[1];

    const uint w = tid >> 5u, lane = tid & 31u;
    const float draw_temp = draw_meta ? as_type<float>(draw_meta[0]) : 0.0f;
    const bool use_tree = (rows >= 2 && rows <= 6 && tree_temp > 0.0f && max_width >= 2 && draw_temp <= 0.0f);

    if (!use_tree) {
        if (tid == 0u) {
            int anc = *start_tok;
            if (anc < 0 || long(anc) >= vocab_size) anc = 0;
            raw_tok[0] = anc;
            if (out_tree) dmtp_fill_linear_tree(out_tree, rows + 2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < rows; ++i) {
            const int prev = raw_tok[i];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = dmtp_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = dmtp_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[i * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(dmtp_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(dmtp_bf16f(u0.x), dmtp_bf16f(u0.y), dmtp_bf16f(u0.z), dmtp_bf16f(u0.w));
                        const float4 s1 = float4(dmtp_bf16f(u1.x), dmtp_bf16f(u1.y), dmtp_bf16f(u1.z), dmtp_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) sc[j] = valid ? (unary[i * kTopK + j] + acc) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int bj = 0;
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                        bv = sc[j];
                        bj = j;
                    }
                }
                float z = 0.0f;
                for (int j = 0; j < kTopK; ++j) z += (sc[j] == -INFINITY) ? 0.0f : exp(sc[j] - bv);
                int pick = bj;
                if (draw_temp > 0.0f) {
                    const ulong seed = ulong(uint(draw_meta[1])) | (ulong(uint(draw_meta[2])) << 32);
                    const ulong counter = ulong(uint(draw_meta[3])) | (ulong(uint(draw_meta[4])) << 32);
                    const float inv_t = 1.0f / draw_temp;
                    float qw[kTopK];
                    float zt = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        const float e = (sc[j] == -INFINITY) ? 0.0f : ((sc[j] == bv) ? 1.0f : exp((sc[j] - bv) * inv_t));
                        qw[j] = e;
                        zt += e;
                    }
                    if (zt > 0.0f) {
                        const float inv_zt = 1.0f / zt;
                        const float u = dmtp_philox_uniform(seed, counter + 1ul + ulong(i));
                        float cum = 0.0f;
                        int chosen = -1;
                        int last_pos = bj;
                        for (int j = 0; j < kTopK; ++j) {
                            const float pj = qw[j] * inv_zt;
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = pj;
                            if (pj > 0.0f) {
                                last_pos = j;
                                cum += pj;
                                if (chosen < 0 && u < cum) chosen = j;
                            }
                        }
                        pick = (chosen >= 0) ? chosen : last_pos;
                    } else {
                        for (int j = 0; j < kTopK; ++j) {
                            if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                            if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                        }
                    }
                }
                const int tk = tok[i * kTopK + pick];
                out_tok[i] = tk;
                out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
                if (i + 1 < 8) raw_tok[i + 1] = (tk >= 0 && long(tk) < vocab_size) ? tk : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        int t1 = *start_tok;
        if (t1 < 0 || long(t1) >= vocab_size) t1 = 0;
        raw_tok[0] = anc;
        raw_par[0] = char(-1);
        raw_dep[0] = char(0);
        raw_nch[0] = char(1);
        raw_prob[0] = 1.0f;
        raw_tok[1] = t1;
        raw_par[1] = char(0);
        raw_dep[1] = char(1);
        raw_nch[1] = char(0);
        raw_prob[1] = 1.0f;
        expand_u = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < rows; ++step) {
        const int u = expand_u;
        if (u >= 1) {
            const int s = int(raw_dep[u]) - 1;
            const int prev = raw_tok[u];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = dmtp_q4row_at(pr, int(tid)) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = dmtp_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[s * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(dmtp_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(dmtp_bf16f(u0.x), dmtp_bf16f(u0.y), dmtp_bf16f(u0.z), dmtp_bf16f(u0.w));
                        const float4 s1 = float4(dmtp_bf16f(u1.x), dmtp_bf16f(u1.y), dmtp_bf16f(u1.z), dmtp_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) sc[j] = valid ? (unary[s * kTopK + j] + acc) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float bv = sc[0];
                for (int j = 1; j < kTopK; ++j) {
                    if (sc[j] > bv) bv = sc[j];
                }
                float sum_e = 0.0f;
                float ex[kTopK];
                for (int j = 0; j < kTopK; ++j) {
                    const float e = (sc[j] == -INFINITY) ? 0.0f : exp((sc[j] - bv) * inv_tree_t);
                    ex[j] = e;
                    sum_e += e;
                }
                const float scale_p = (sum_e > 0.0f) ? ((raw_prob[u] * depth_decay) / sum_e) : 0.0f;
                for (int j = 0; j < kTopK; ++j) {
                    cand_prob[u][j] = (sc[j] == -INFINITY) ? -1.0f : (ex[j] * scale_p);
                    cand_used[u][j] = 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            int best_u = 1, best_c = 0;
            float best_p = -2.0f;
            for (int ui = 1; ui <= step + 1; ++ui) {
                if (int(raw_dep[ui]) - 1 >= rows || int(raw_nch[ui]) >= max_width) continue;
                for (int j = 0; j < kTopK; ++j) {
                    if (cand_used[ui][j]) continue;
                    const float p = cand_prob[ui][j];
                    if (p > best_p) {
                        best_p = p;
                        best_u = ui;
                        best_c = j;
                    }
                }
            }
            const int v = step + 2;
            const int s_par = int(raw_dep[best_u]) - 1;
            cand_used[best_u][best_c] = 1;
            raw_nch[best_u]++;
            int tk = tok[s_par * kTopK + best_c];
            if (tk < 0 || long(tk) >= vocab_size) tk = 0;
            raw_tok[v] = tk;
            raw_par[v] = char(best_u);
            raw_dep[v] = char(int(raw_dep[best_u]) + 1);
            raw_nch[v] = char(0);
            raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
            expand_u = (int(raw_dep[v]) - 1 < rows && step + 1 < rows) ? v : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const int n_nodes = rows + 2;
        for (int i = 0; i < 8; ++i) ch_cnt[i] = 0;
        for (int r = 1; r < n_nodes; ++r) {
            const int p = int(raw_par[r]);
            ch[p][ch_cnt[p]++] = r;
        }
        int top = 0, n_dfs = 0;
        stk[top++] = 0;
        while (top > 0) {
            const int r = stk[--top];
            raw_to_dfs[r] = n_dfs;
            dfs_to_raw[n_dfs] = r;
            ++n_dfs;
            for (int i = ch_cnt[r] - 1; i >= 0; --i) stk[top++] = ch[r][i];
        }
        if (out_tree) {
            out_tree->n = char(n_nodes);
            for (int i = 0; i < 6; ++i) out_tree->_pad[i] = 0;
            int next_bslot = 0;
            int is_lin = 1;
            for (int b = 0; b < 8; ++b) {
                if (b >= n_nodes) {
                    out_tree->parent[b] = char(-1);
                    out_tree->depth[b] = char(0);
                    out_tree->branch_slot[b] = char(-1);
                    out_tree->mask[b] = 0u;
                    for (int d = 0; d < 8; ++d) out_tree->anc[b][d] = 0;
                    for (int k = 0; k < 3; ++k) out_tree->gdn_anc[b][k] = char(-1);
                    for (int k = 0; k < 3; ++k) out_tree->ple_anc[b][k] = char(-1);
                    continue;
                }
                const int r = dfs_to_raw[b];
                if (b >= 2) {
                    out_tok[b - 2] = raw_tok[r];
                    out_prob[b - 2] = raw_prob[r];
                }
                const char par = (b == 0) ? char(-1) : char(raw_to_dfs[int(raw_par[r])]);
                const char dep = raw_dep[r];
                out_tree->parent[b] = par;
                out_tree->depth[b] = dep;
                if (b > 0 && par != b - 1) is_lin = 0;
                out_tree->branch_slot[b] = (ch_cnt[r] >= 2) ? char(next_bslot++) : char(-1);
                if (b == 0) {
                    out_tree->mask[0] = 1u;
                    out_tree->anc[0][0] = 0;
                    for (int d = 1; d < 8; ++d) out_tree->anc[0][d] = 0;
                } else {
                    out_tree->mask[b] = ushort(out_tree->mask[int(par)] | (1u << b));
                    for (int d = 0; d < int(dep); ++d) out_tree->anc[b][d] = out_tree->anc[int(par)][d];
                    out_tree->anc[b][int(dep)] = char(b);
                    for (int d = int(dep) + 1; d < 8; ++d) out_tree->anc[b][d] = 0;
                }
                out_tree->gdn_anc[b][0] = (dep >= 3) ? out_tree->anc[b][dep - 3] : char(dep - 3);
                out_tree->gdn_anc[b][1] = (dep >= 2) ? out_tree->anc[b][dep - 2] : char(dep - 2);
                out_tree->gdn_anc[b][2] = (dep >= 1) ? out_tree->anc[b][dep - 1] : char(dep - 1);
                out_tree->ple_anc[b][0] = (dep >= 9) ? out_tree->anc[b][dep - 9] : char(dep - 9);
                out_tree->ple_anc[b][1] = (dep >= 6) ? out_tree->anc[b][dep - 6] : char(dep - 6);
                out_tree->ple_anc[b][2] = (dep >= 3) ? out_tree->anc[b][dep - 3] : char(dep - 3);
            }
            out_tree->is_linear = char(is_lin);
        } else {
            for (int b = 2; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 2] = raw_tok[r];
                out_prob[b - 2] = raw_prob[r];
            }
        }
    }
}

template [[host_name("dmtp_select_tree_bf16")]] kernel decltype(dmtp_select_tree_kernel<false>) dmtp_select_tree_kernel<false>;
template [[host_name("dmtp_select_tree_q4")]] kernel decltype(dmtp_select_tree_kernel<true>) dmtp_select_tree_kernel<true>;
