// metal/src/poly/dflash2.metal - Native Metal kernels for strata::poly::DFlash2Drafter.
// Mirrors engine/src/poly/dflash2_poly.cu 1:1 with Apple Silicon optimizations (zero-smem GQA attention,
// register-only top-16 streaming, 4-SIMD-group multi-column Q8_0 / Q4_0 / BF16 fused GEMMs).
#include <metal_stdlib>
using namespace metal;

constant int kHd = 128;
constant int kAttnChunk = 64;
constant int kMaxAttnChunks = 33;
constant int kTopBlocks = 64;
constant int kTopK = 16;

constant char kIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct Df2Args {
    device void* p[14];
    long i64[4];
    int n[12];
    float f[4];
};

inline float df2_bf16f(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline bool df2_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

inline void df2_topk_step3(thread float& bv, thread int& bi, thread int& bp, ushort o) {
    const float ov = simd_shuffle_xor(bv, o);
    const int oi = simd_shuffle_xor(bi, o);
    const int op = simd_shuffle_xor(bp, o);
    if (df2_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

inline void df2_quant_block(float v, int blk, int col, int K, device char* xq, device float* xd, uint lane) {
    const float amax = simd_max(fabs(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = clamp(int(rint(v * inv)), -127, 127);
    xq[ulong(col) * ulong(K) + ulong(blk) * 32ul + ulong(lane)] = char(q);
    if (lane == 0u) xd[ulong(col) * ulong(K >> 5) + ulong(blk)] = d;
}

// ============================================================================
// Load-time weight conversion kernels (BF16 -> F32 / row-major planar Q8_0 / Q4_0)
// ============================================================================

kernel void df2_bf16_to_f32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    device const ushort* src = static_cast<device const ushort*>(a.p[0]);
    device float* dst = static_cast<device float*>(a.p[1]);
    dst[i] = df2_bf16f(src[i]) + a.f[0];
}

kernel void df2_add_const_f32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (long(i) >= a.i64[0]) return;
    static_cast<device float*>(a.p[0])[i] += a.f[0];
}

kernel void df2_bf16_to_q8_row(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device char* qs = static_cast<device char*>(a.p[1]) + ulong(b) * 32ul;
    device half* dpl = static_cast<device half*>(a.p[2]);
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        amax = max(amax, fabs(v[i]));
    }
    const float d = amax / 127.0f;
    dpl[b] = half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = clamp(int(rint(v[i] * inv)), -127, 127);
        qs[i] = char(q);
    }
}

kernel void df2_bf16_to_q4_row(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device uchar* qs = static_cast<device uchar*>(a.p[1]) + ulong(b) * 16ul;
    device half* dpl = static_cast<device half*>(a.p[2]);
    float v[32];
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
        const float av = fabs(v[i]);
        if (av > amax) {
            amax = av;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    dpl[b] = half(d);
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int q0 = clamp(int(v[i] * inv + 8.5f), 0, 15);
        const int q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
        qs[i] = uchar(q0 | (q1 << 4));
    }
}

kernel void df2_bf16_to_q4_cb(constant Df2Args& a [[buffer(0)]], uint b [[thread_position_in_grid]]) {
    if (long(b) >= a.i64[0]) return;
    device const ushort* s = static_cast<device const ushort*>(a.p[0]) + ulong(b) * 32ul;
    device uchar* out = static_cast<device uchar*>(a.p[1]) + ulong(b) * 18ul;
    float v[32];
    float amax = 0.0f, mx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        v[i] = df2_bf16f(s[i]);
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
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int q0 = clamp(int(v[i] * inv + 8.5f), 0, 15);
        const int q1 = clamp(int(v[i + 16] * inv + 8.5f), 0, 15);
        out[2 + i] = uchar(q0 | (q1 << 4));
    }
}

kernel void df2_gather_rows(constant Df2Args& a [[buffer(0)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const long row_bytes = a.i64[0], n_rows = a.i64[1];
    if (long(r) >= n_rows) return;
    const int idx = static_cast<device const int*>(a.p[1])[r];
    device const uchar* s = static_cast<device const uchar*>(a.p[0]) + ulong(idx) * ulong(row_bytes);
    device uchar* d = static_cast<device uchar*>(a.p[2]) + ulong(r) * ulong(row_bytes);
    for (long i = long(tid); i < row_bytes; i += 256) d[i] = s[i];
}

// ============================================================================
// Target token_embd gather, host embed fill, meta staging, and taps
// ============================================================================

inline void df2_k4_scale_min(int j, device const uchar* q, thread uchar& d, thread uchar& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6u) << 4u);
        m = (q[j + 4] >> 4u) | ((q[j] >> 6u) << 4u);
    }
}

inline float df2_load_f16(device const uchar* p) {
    const ushort u = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(u));
}

kernel void df2_embed_gather(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[1];
    const uint tok_type = uint(a.n[0]);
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
        v = df2_bf16f(reinterpret_cast<device const ushort*>(tok_embd)[ulong(tok) * ulong(n_embd) + uint(i)]);
    } else if (tok_type == 2u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 18ul;
        const float d = df2_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = float(q - 8) * d;
    } else if (tok_type == 6u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 22ul;
        const float d = df2_load_f16(blk);
        const uint qh = uint(blk[2]) | (uint(blk[3]) << 8u) | (uint(blk[4]) << 16u) | (uint(blk[5]) << 24u);
        const int j = i & 31, jl = j & 15;
        const uchar b = blk[6 + jl];
        const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
        const int hi1 = (j < 16) ? int(((qh >> jl) & 1u) << 4u) : int(((qh >> (jl + 16)) & 1u) << 4u);
        v = float((lo4 | hi1) - 16) * d;
    } else if (tok_type == 8u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 5) + ulong(i >> 5)) * 34ul;
        const float d = df2_load_f16(blk);
        v = d * float(as_type<char>(blk[2 + (i & 31)]));
    } else if (tok_type == 12u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 144ul;
        const float d = df2_load_f16(blk), dmin = df2_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        df2_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[16 + 32 * (sb >> 1) + l];
        const int qv = (sb & 1) ? (b >> 4) : (b & 15);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 13u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 176ul;
        const float d = df2_load_f16(blk), dmin = df2_load_f16(blk + 2);
        const int rem = i & 255, sb = rem >> 5, l = rem & 31;
        uchar s0, m0;
        df2_k4_scale_min(sb, blk + 4, s0, m0);
        const uchar b = blk[48 + 32 * (sb >> 1) + l];
        const uchar qh = blk[16 + l];
        const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
        v = d * float(s0) * float(qv) - dmin * float(m0);
    } else if (tok_type == 14u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 210ul;
        const float d = df2_load_f16(blk + 208);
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
        const float d = df2_load_f16(blk);
        const int j = i & 31;
        const uchar b = blk[2 + (j & 15)];
        const int q = (j < 16) ? (b & 15) : (b >> 4);
        v = d * float(kIq4NlValues[q]);
    } else if (tok_type == 23u) {
        device const uchar* blk = tok_embd + (ulong(tok) * ulong(n_embd >> 8) + ulong(i >> 8)) * 136ul;
        const float d = df2_load_f16(blk);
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

kernel void df2_host_embed_fill(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const int n_embd = a.n[0], rows = a.n[1];
    if (int(i) >= n_embd) return;
    device const float* anchor = static_cast<device const float*>(a.p[0]);
    device const float* mask = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    out[i] = anchor[i];
    const float mv = mask[i];
    for (int r = 1; r < rows; ++r) out[ulong(r) * ulong(n_embd) + ulong(i)] = mv;
}

kernel void df2_host_embed_fill_slots(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], B = a.n[1];
    const int i = int(tg.x) * 256 + int(tid);
    const int s = int(tg.y);
    if (i >= n_embd) return;
    device const float* anchors = static_cast<device const float*>(a.p[0]);
    device const float* mask = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    const ulong base = ulong(s * B) * ulong(n_embd) + ulong(i);
    out[base] = anchors[ulong(s) * ulong(n_embd) + ulong(i)];
    const float mv = mask[i];
    for (int r = 1; r < B; ++r) out[base + ulong(r) * ulong(n_embd)] = mv;
}

kernel void df2_host_embed_fill_batch(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], blk_sz = a.n[1];
    const int i = int(tg.x) * 256 + int(tid);
    const int s = int(tg.y);
    if (i >= n_embd) return;
    device const float* anchors = static_cast<device const float*>(a.p[0]);
    device const float* mask = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]);
    const ulong base_row = ulong(s) * ulong(blk_sz);
    out[base_row * ulong(n_embd) + ulong(i)] = anchors[ulong(s) * ulong(n_embd) + ulong(i)];
    const float mv = mask[i];
    for (int r = 1; r < blk_sz; ++r) out[(base_row + ulong(r)) * ulong(n_embd) + ulong(i)] = mv;
}

kernel void df2_gather_mask_rows(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0], B = a.n[1], ndraft = a.n[2];
    const int i = int(tg.x) * 256 + int(tid);
    const int out_r = int(tg.y);
    if (i >= n_embd) return;
    const int s = out_r / ndraft;
    const int j = out_r - s * ndraft;
    const int src_r = s * B + 1 + j;
    device const float* fn = static_cast<device const float*>(a.p[0]);
    device float* dst = static_cast<device float*>(a.p[1]);
    dst[ulong(out_r) * ulong(n_embd) + ulong(i)] = fn[ulong(src_r) * ulong(n_embd) + ulong(i)];
}

kernel void df2_copy_i32(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < a.n[0]) static_cast<device int*>(a.p[0])[i] = static_cast<device const int*>(a.p[1])[i];
}

kernel void df2_iota_pos(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < a.n[1]) static_cast<device int*>(a.p[0])[i] = a.n[0] + int(i);
}

kernel void df2_tap_hc_mean(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const int n = a.n[0], hc = a.n[1];
    const long out_stride = a.i64[0];
    const int i = int(tg.x) * 256 + int(tid);
    const int r = int(tg.y);
    if (i >= n) return;
    device const float* R = static_cast<device const float*>(a.p[0]);
    device float* out = static_cast<device float*>(a.p[1]);
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(ulong(r) * ulong(hc) + ulong(c)) * ulong(n) + ulong(i)];
    out[ulong(r) * ulong(out_stride) + ulong(i)] = s / float(hc);
}

kernel void df2_tap_copy_rows(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int n = a.n[0];
    const long src_stride = a.i64[0], out_stride = a.i64[1];
    const int r = int(tg.y);
    device const float* src = static_cast<device const float*>(a.p[0]) + ulong(r) * ulong(src_stride);
    device float* out = static_cast<device float*>(a.p[1]) + ulong(r) * ulong(out_stride);
    if (a.n[1] != 0) {
        const int i4 = int(tg.x) * 256 + int(tid);
        if (i4 < (n >> 2)) {
            reinterpret_cast<device float4*>(out)[i4] = reinterpret_cast<device const float4*>(src)[i4];
        }
        return;
    }
    const int i = int(tg.x) * 256 + int(tid);
    if (i < n) out[i] = src[i];
}

// ============================================================================
// Planar Q8 quantization + fused conv / rms / swiglu / rope / kv_ring
// ============================================================================

kernel void df2_f32_to_half(constant Df2Args& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(a.i64[0]);
    if (a.n[0] != 0) {
        const ulong n4 = total >> 2;
        if (ulong(gid) >= n4) return;
        const float4 v = static_cast<device const float4*>(a.p[0])[gid];
        static_cast<device half4*>(a.p[1])[gid] = half4(clamp(v, -65504.0f, 65504.0f));
    } else {
        if (ulong(gid) >= total) return;
        const float v = static_cast<device const float*>(a.p[0])[gid];
        static_cast<device half*>(a.p[1])[gid] = half(clamp(v, -65504.0f, 65504.0f));
    }
}

kernel void df2_quant_rows(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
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
    df2_quant_block(v, blk, col, K, xq, xd, lane);
}

kernel void df2_rms_quant(constant Df2Args& a [[buffer(0)]], uint col [[threadgroup_position_in_grid]],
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
    device half* xh = a.p[5] ? (static_cast<device half*>(a.p[5]) + ulong(col) * ulong(N)) : nullptr;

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
        if (xh) xh[i] = half(clamp(v, -65504.0f, 65504.0f));
        if (xq) df2_quant_block(v, blk, int(col), N, xq, xd, lane);
    }
}

kernel void df2_conv_quant(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const int H = a.n[0], group = a.n[1], dyn_stride = a.n[2], blk_len = a.n[3];
    const int blk = int(tg.x) * 8 + int(tid >> 5u);
    const int b = int(tg.y);
    const int local_b = (blk_len > 0) ? (b % blk_len) : b;
    const uint lane = tid & 31u;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + int(lane);
    const int groups = H / group;
    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* xc = static_cast<device float*>(a.p[3]);
    device char* xq = static_cast<device char*>(a.p[4]);
    device float* xd = static_cast<device float*>(a.p[5]);
    device half* xh = static_cast<device half*>(a.p[6]);

    float acc = 0.0f;
    for (int o = 0; o < 2; ++o) {
        if (local_b - o < 0) continue;
        const float k = base[o * H + c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(o * groups + c / group)];
        acc = fma(k, x[ulong(b - o) * ulong(H) + ulong(c)], acc);
    }
    if (xc) xc[ulong(b) * ulong(H) + ulong(c)] = acc;
    if (xh) xh[ulong(b) * ulong(H) + ulong(c)] = half(clamp(acc, -65504.0f, 65504.0f));
    if (xq) df2_quant_block(acc, blk, b, H, xq, xd, lane);
}

// 256 threads (8 warps), caches up to 12 blocks/warp (supports H <= 3072 in registers).
kernel void df2_conv_rms_quant(constant Df2Args& a [[buffer(0)]], uint b_u [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int b = int(b_u);
    const int H = a.n[0], group = a.n[1], dyn_stride = a.n[2], blk_len = a.n[3];
    const int local_b = (blk_len > 0) ? (b % blk_len) : b;
    const float eps = a.f[0];
    const int groups = H / group, nb = H >> 5;
    const uint warp = tid >> 5u, lane = tid & 31u;

    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* h = static_cast<device float*>(a.p[3]);
    device const float* gamma = static_cast<device const float*>(a.p[4]);
    device float* xn = static_cast<device float*>(a.p[5]);
    device char* xq = static_cast<device char*>(a.p[6]);
    device float* xd = static_cast<device float*>(a.p[7]);
    device half* xh = static_cast<device half*>(a.p[8]);

    float v[12];
    float ss = 0.0f;
    for (int j = 0; j < 12; ++j) {
        const int blk = int(warp) + j * 8;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + int(lane);
            float acc = 0.0f;
            for (int o = 0; o < 2; ++o) {
                if (local_b - o < 0) continue;
                const float k = base[o * H + c] + dyn[ulong(b) * ulong(dyn_stride) + ulong(o * groups + c / group)];
                acc = fma(k, x[ulong(b - o) * ulong(H) + ulong(c)], acc);
            }
            const ulong idx = ulong(b) * ulong(H) + ulong(c);
            const float val = h[idx] + acc;
            h[idx] = val;
            v[j] = val;
            ss = fma(val, val, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float scale = rsqrt(tot / float(H) + eps);
    for (int j = 0; j < 12; ++j) {
        const int blk = int(warp) + j * 8;
        if (blk < nb) {
            const int c = blk * 32 + int(lane);
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[ulong(b) * ulong(H) + ulong(c)] = y;
            if (xh) xh[ulong(b) * ulong(H) + ulong(c)] = half(clamp(y, -65504.0f, 65504.0f));
            if (xq) df2_quant_block(y, blk, b, H, xq, xd, lane);
        }
    }
}

// Opt-in cross-chip float4/half4/char4 vectorized conv_rms_quant (STRATA_METAL_DF2_CONV_VEC=1, default OFF).
// Dispatched when (H & 31) == 0, H <= 3072, group >= 4 power-of-two, (dyn_stride & 3) == 0,
// and aligned float4/half4/char4 pointers. Supports optional xn (FP32), xh (FP16), and xq+xd (planar Q8_0
// via exact 8-lane sub-warp simd_shuffle_xor reduction).
kernel void df2_conv_rms_quant_vec(constant Df2Args& a [[buffer(0)]], uint b_u [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[8];
    const int b = int(b_u);
    const int H = a.n[0], group = a.n[1], dyn_stride = a.n[2], blk_len = a.n[3];
    const int local_b = (blk_len > 0) ? (b % blk_len) : b;
    const float eps = a.f[0];
    const int n4 = H >> 2;
    const uint group_shift = ctz(uint(group));
    const int groups = H >> group_shift;
    const uint warp = tid >> 5u, lane = tid & 31u;
    const ulong row_off = ulong(b) * ulong(H);

    device const float* x = static_cast<device const float*>(a.p[0]);
    device const float* dyn = static_cast<device const float*>(a.p[1]) + ulong(b) * ulong(dyn_stride);
    device const float* base = static_cast<device const float*>(a.p[2]);
    device float* h = static_cast<device float*>(a.p[3]);
    device const float* gamma = static_cast<device const float*>(a.p[4]);
    device float* xn = static_cast<device float*>(a.p[5]);
    device char* xq = static_cast<device char*>(a.p[6]);
    device float* xd = static_cast<device float*>(a.p[7]);
    device half* xh = static_cast<device half*>(a.p[8]);

    float4 v[3];
    float ss = 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 3; ++j) {
        const int i4 = int(tid) + j * 256;
        v[j] = float4(0.0f);
        if (i4 < n4) {
            const int gi = (i4 << 2) >> group_shift;
            const ulong c4 = ulong(i4) * 4ul;
            const float d0 = dyn[gi];
            float4 acc = (*reinterpret_cast<device const float4*>(base + c4) + d0) *
                         (*reinterpret_cast<device const float4*>(x + row_off + c4));
            if (local_b > 0) {
                const float d1 = dyn[groups + gi];
                acc = fma(*reinterpret_cast<device const float4*>(base + ulong(H) + c4) + d1,
                          *reinterpret_cast<device const float4*>(x + (row_off - ulong(H)) + c4), acc);
            }
            const float4 val = (*reinterpret_cast<device const float4*>(h + row_off + c4)) + acc;
            *reinterpret_cast<device float4*>(h + row_off + c4) = val;
            v[j] = val;
            ss += dot(val, val);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float scale = rsqrt(tot / float(H) + eps);
#pragma clang loop unroll(full)
    for (int j = 0; j < 3; ++j) {
        const int i4 = int(tid) + j * 256;
        if (i4 < n4) {
            const ulong c4 = ulong(i4) * 4ul;
            const float4 g4 = *reinterpret_cast<device const float4*>(gamma + c4);
            const float4 y = (v[j] * scale) * g4;
            if (xn) *reinterpret_cast<device float4*>(xn + row_off + c4) = y;
            if (xh) *reinterpret_cast<device half4*>(xh + row_off + c4) = half4(clamp(y, -65504.0f, 65504.0f));
            if (xq) {
                float amax = max(max(fabs(y.x), fabs(y.y)), max(fabs(y.z), fabs(y.w)));
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                amax = max(amax, simd_shuffle_xor(amax, 2u));
                amax = max(amax, simd_shuffle_xor(amax, 4u));
                const float d = amax / 127.0f;
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const char4 q4 = char4(clamp(int4(rint(y * inv)), int4(-127), int4(127)));
                *reinterpret_cast<device char4*>(xq + row_off + c4) = q4;
                if ((lane & 7u) == 0u) xd[ulong(b) * ulong(H >> 5) + ulong(c4 >> 5)] = d;
            }
        }
    }
}

kernel void df2_swiglu_quant(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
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
    if (a.p[5]) static_cast<device half*>(a.p[5])[i] = half(clamp(y, -65504.0f, 65504.0f));
    if (a.p[3]) df2_quant_block(y, blk, b, I, static_cast<device char*>(a.p[3]), static_cast<device float*>(a.p[4]), lane);
}

// Double-float angle calculation + modulo 2*pi reduction so RoPE stays accurate across 1M+ positions without fp64.
kernel void df2_rope_table(constant Df2Args& a [[buffer(0)]], uint r [[threadgroup_position_in_grid]],
                           uint i [[thread_index_in_threadgroup]]) {
    if (int(r) >= a.n[0] || i >= 64u) return;
    const int pos = static_cast<device const int*>(a.p[0])[r];
    const float inv_hi = static_cast<device const float*>(a.p[1])[i];
    const float inv_lo = static_cast<device const float*>(a.p[2])[i];
    device float* table = static_cast<device float*>(a.p[3]);

    const float p_hi = float(pos & ~1023);
    const float p_lo = float(pos & 1023);
    // Double-float product: (p_hi + p_lo) * (inv_hi + inv_lo)
    const float hi0 = p_hi * inv_hi;
    const float err0 = fma(p_hi, inv_hi, -hi0);
    const float lo0 = fma(p_lo, inv_hi, fma(p_hi, inv_lo, p_lo * inv_lo + err0));
    const float s = hi0 + lo0;
    const float s_lo = lo0 - (s - hi0);

    // Modulo 2*pi in double-float
    const float two_pi_hi = 6.2831854820251465f;
    const float two_pi_lo = -1.7484555314695172e-7f;
    const float k = rint(s / two_pi_hi);
    const float r_hi = fma(-k, two_pi_hi, s);
    const float ang = r_hi + (s_lo - k * two_pi_lo);
    table[(r * 2u + 0u) * 64u + i] = cos(ang);
    table[(r * 2u + 1u) * 64u + i] = sin(ang);
}

kernel void df2_norm_rope_qk(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), hh = int(tg.y);
    const int q_heads = a.n[0], k_heads = a.n[1];
    const float eps = a.f[0];
    const bool isq = hh < q_heads;
    const int h = isq ? hh : (hh - q_heads);
    const int heads = isq ? q_heads : k_heads;
    device const float* in = static_cast<device const float*>(isq ? a.p[0] : a.p[1]);
    device const float* gamma = static_cast<device const float*>(isq ? a.p[2] : a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device float* out = static_cast<device float*>(isq ? a.p[5] : a.p[6]);

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = in[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gamma[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    out[idx] = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
}

kernel void df2_kv_ring(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int slots = a.n[0], heads = a.n[1];
    const float eps = a.f[0];
    device const float* kin = static_cast<device const float*>(a.p[0]);
    device const float* vin = static_cast<device const float*>(a.p[1]);
    device const float* gk = static_cast<device const float*>(a.p[2]);
    device const int* pos = static_cast<device const int*>(a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device float* kring = static_cast<device float*>(a.p[5]);
    device float* vring = static_cast<device float*>(a.p[6]);
    device long* tag = static_cast<device long*>(a.p[7]);
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);

    const int pr = pos[r];
    if (pr < 0) return;

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int slot = pr % slots;
    const ulong at = (ulong(h) * ulong(slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    kring[at] = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    vring[at] = vin[idx];
    if (tag != nullptr && h == 0 && d == 0u) tag[slot] = (long(*epoch_ptr) << 32) | long(pr);
}

kernel void df2_kv_ring_slots(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int slots = a.n[0], heads = a.n[1];
    const float eps = a.f[0];
    device const float* kin = static_cast<device const float*>(a.p[0]);
    device const float* vin = static_cast<device const float*>(a.p[1]);
    device const float* gk = static_cast<device const float*>(a.p[2]);
    device const int* pos = static_cast<device const int*>(a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device float* kring_all = static_cast<device float*>(a.p[5]);
    device float* vring_all = static_cast<device float*>(a.p[6]);
    device long* tag_all = static_cast<device long*>(a.p[7]);
    device const int* epoch_arr = static_cast<device const int*>(a.p[8]);
    device const int* ring_slot_arr = static_cast<device const int*>(a.p[9]);

    const int pr = pos[r];
    if (pr < 0) return;
    const int rs = ring_slot_arr[r];
    const ulong ring_kv_stride = ulong(heads) * ulong(slots) * ulong(kHd);
    device float* kring = kring_all + ulong(rs) * ring_kv_stride;
    device float* vring = vring_all + ulong(rs) * ring_kv_stride;
    device long* tag = tag_all ? (tag_all + ulong(rs) * ulong(slots)) : nullptr;

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int slot = pr % slots;
    const ulong at = (ulong(h) * ulong(slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    kring[at] = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    vring[at] = vin[idx];
    if (tag != nullptr && h == 0 && d == 0u) tag[slot] = (long(epoch_arr[r]) << 32) | long(pr);
}

// Opt-in FP16 KV ring storage kernels (STRATA_POLY_DF2_KV_FP16=1, default OFF).
kernel void df2_kv_ring_f16(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int slots = a.n[0], heads = a.n[1];
    const float eps = a.f[0];
    device const float* kin = static_cast<device const float*>(a.p[0]);
    device const float* vin = static_cast<device const float*>(a.p[1]);
    device const float* gk = static_cast<device const float*>(a.p[2]);
    device const int* pos = static_cast<device const int*>(a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device half* kring = static_cast<device half*>(a.p[5]);
    device half* vring = static_cast<device half*>(a.p[6]);
    device long* tag = static_cast<device long*>(a.p[7]);
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);

    const int pr = pos[r];
    if (pr < 0) return;

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int slot = pr % slots;
    const ulong at = (ulong(h) * ulong(slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    const float k_rot = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    kring[at] = half(clamp(k_rot, -65504.0f, 65504.0f));
    vring[at] = half(clamp(vin[idx], -65504.0f, 65504.0f));
    if (tag != nullptr && h == 0 && d == 0u) tag[slot] = (long(*epoch_ptr) << 32) | long(pr);
}

struct Df2KvRingBatchArgs {
    device const float* kin;
    device const float* vin;
    device const float* gk;
    device const int* pos;
    device const int* row_req;
    device const float* table;
    device const int* req_epoch;
    device half* kring[8];
    device half* vring[8];
    device long* tag[8];
    int slots;
    int heads;
    int n_reqs;
    int epoch_stride;
    int epoch_off;
    float eps;
};
static_assert(sizeof(Df2KvRingBatchArgs) == 272, "Df2KvRingBatchArgs size mismatch");

kernel void df2_kv_ring_batch_f16(constant Df2KvRingBatchArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int pr = a.pos[r];
    const int req = a.row_req[r];
    if (pr < 0 || req < 0 || req >= a.n_reqs) return;

    const ulong idx = (ulong(r) * ulong(a.heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = a.kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + a.eps) * a.gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = a.table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = a.table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int slot = pr % a.slots;
    const ulong at = (ulong(h) * ulong(a.slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    const float kr = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    a.kring[req][at] = half(clamp(kr, -65504.0f, 65504.0f));
    a.vring[req][at] = half(clamp(a.vin[idx], -65504.0f, 65504.0f));
    device long* tag = a.tag[req];
    if (tag != nullptr && h == 0 && d == 0u) {
        const int ep = a.req_epoch[req * a.epoch_stride + a.epoch_off];
        tag[slot] = (long(ep) << 32) | long(pr);
    }
}

kernel void df2_kv_ring_slots_f16(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint d [[thread_index_in_threadgroup]]) {
    threadgroup float red[4];
    threadgroup float y[kHd];
    const int r = int(tg.x), h = int(tg.y);
    const int slots = a.n[0], heads = a.n[1];
    const float eps = a.f[0];
    device const float* kin = static_cast<device const float*>(a.p[0]);
    device const float* vin = static_cast<device const float*>(a.p[1]);
    device const float* gk = static_cast<device const float*>(a.p[2]);
    device const int* pos = static_cast<device const int*>(a.p[3]);
    device const float* table = static_cast<device const float*>(a.p[4]);
    device half* kring_all = static_cast<device half*>(a.p[5]);
    device half* vring_all = static_cast<device half*>(a.p[6]);
    device long* tag_all = static_cast<device long*>(a.p[7]);
    device const int* epoch_arr = static_cast<device const int*>(a.p[8]);
    device const int* ring_slot_arr = static_cast<device const int*>(a.p[9]);

    const int pr = pos[r];
    if (pr < 0) return;
    const int rs = ring_slot_arr[r];
    const ulong ring_kv_stride = ulong(heads) * ulong(slots) * ulong(kHd);
    device half* kring = kring_all + ulong(rs) * ring_kv_stride;
    device half* vring = vring_all + ulong(rs) * ring_kv_stride;
    device long* tag = tag_all ? (tag_all + ulong(rs) * ulong(slots)) : nullptr;

    const ulong idx = (ulong(r) * ulong(heads) + ulong(h)) * ulong(kHd) + ulong(d);
    const float x = kin[idx];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) red[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = x * rsqrt((red[0] + red[1] + red[2] + red[3]) / float(kHd) + eps) * gk[d];
    y[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = d & 63u;
    const float c = table[(ulong(r) * 2ul + 0ul) * 64ul + i];
    const float sn = table[(ulong(r) * 2ul + 1ul) * 64ul + i];
    const int slot = pr % slots;
    const ulong at = (ulong(h) * ulong(slots) + ulong(slot)) * ulong(kHd) + ulong(d);
    const float k_rot = d < 64u ? (v * c - y[d + 64u] * sn) : (v * c + y[d - 64u] * sn);
    kring[at] = half(clamp(k_rot, -65504.0f, 65504.0f));
    vring[at] = half(clamp(vin[idx], -65504.0f, 65504.0f));
    if (tag != nullptr && h == 0 && d == 0u) tag[slot] = (long(epoch_arr[r]) << 32) | long(pr);
}

kernel void df2_save_spec_kv(constant Df2Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const int cnt = a.n[0];
    if (int(i) >= cnt) return;
    static_cast<device float*>(a.p[2])[i] = static_cast<device const float*>(a.p[0])[i];
    static_cast<device float*>(a.p[3])[i] = static_cast<device const float*>(a.p[1])[i];
}

// ============================================================================
// Zero-smem, zero-barrier GQA Attention (128 threads = 4 SIMD groups = 4 Q heads per (tile, row, chunk))
// ============================================================================

kernel void df2_attn_part(constant Df2Args& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const int ring_slots = a.n[0], window = a.n[1], n_heads = a.n[2], n_kv = a.n[3];
    const int q_tiles = a.n[4], n_blk = a.n[5], is_causal = a.n[6], n_spec = a.n[7];
    const int multi_slot = a.n[8];
    const int gqa = q_tiles * 4;
    const int n_tiles = n_kv * q_tiles;

    const int si = int(tg.z);
    const int tile_idx = int(tg.x) / n_blk;
    const int row = int(tg.x) - tile_idx * n_blk;
    const int row_g = si * n_blk + row;
    const int chunk = int(tg.y);
    const int sg = int(tid >> 5u);
    const uint lane = tid & 31u;

    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int qi = row * 4 + sg;
    const int qh = kvh * gqa + qt * 4 + sg;

    const int s = static_cast<device const int*>(a.p[5])[si];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    if (k_begin >= nkeys) return;

    const int ring_id = multi_slot ? static_cast<device const int*>(a.p[11])[si] : 0;
    const ulong ring_kv_stride = ulong(n_kv) * ulong(ring_slots) * ulong(kHd);
    const ulong part_slot_stride = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;

    device const float* q = static_cast<device const float*>(a.p[0]);
    device const float* kring = static_cast<device const float*>(a.p[1]) + ulong(ring_id) * ring_kv_stride;
    device const float* vring = static_cast<device const float*>(a.p[2]) + ulong(ring_id) * ring_kv_stride;
    device const float* kblk = static_cast<device const float*>(a.p[3]) + ulong(si * n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* vblk = static_cast<device const float*>(a.p[4]) + ulong(si * n_blk) * ulong(n_kv) * ulong(kHd);
    device float* part = static_cast<device float*>(a.p[6]) + ulong(si) * part_slot_stride;
    device const long* tag_base = static_cast<device const long*>(a.p[7]);
    device const long* tag = tag_base ? (tag_base + ulong(ring_id) * ulong(ring_slots)) : nullptr;
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);
    device const float* spec_k = static_cast<device const float*>(a.p[9]);
    device const float* spec_v = static_cast<device const float*>(a.p[10]);
    const long ep = tag != nullptr ? (long(epoch_ptr[si]) << 32) : 0L;

    const float scale = rsqrt(float(kHd));
    const float4 qv = (*reinterpret_cast<device const float4*>(
        q + (ulong(row_g) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(lane) * 4ul)) * scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 ov = float4(0.0f);

    const int k_end = min(k_begin + kAttnChunk, nkeys);
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);
    for (int k = k_begin; k < k_end; ++k) {
        bool ok = true;
        ulong off = 0;
        device const float* ksrc = kblk;
        device const float* vsrc = vblk;
        if (k < nctx) {
            const int p = lo + k;
            const int slot = p % ring_slots;
            if (window > 0 && p <= s + row - window) ok = false;
            if (ok && tag != nullptr && tag[slot] != (ep | long(p))) ok = false;
            off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(lane) * 4ul;
            ksrc = kring;
            vsrc = vring;
        } else if (k < nprev) {
            const int p = lo + k;
            if (window > 0 && p <= s + row - window) ok = false;
            off = (ulong(p - s_real) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
            ksrc = spec_k;
            vsrc = spec_v;
        } else {
            if (is_causal && (k - nprev) > row) ok = false;
            off = (ulong(k - nprev) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
        }
        if (!ok) continue;

        const float4 kv = *reinterpret_cast<device const float4*>(ksrc + off);
        const float sc = simd_sum(dot(qv, kv));
        const float mn = max(m_i, sc);
        const float corr = (m_i == -INFINITY) ? 0.0f : exp(m_i - mn);
        const float p = exp(sc - mn);
        l_i = l_i * corr + p;
        m_i = mn;

        const float4 vv = *reinterpret_cast<device const float4*>(vsrc + off);
        ov = fma(float4(p), vv, ov * corr);
    }

    device float* pbase = part + ((ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
    if (lane == 0u) {
        pbase[0] = m_i;
        pbase[1] = l_i;
    }
    *reinterpret_cast<device float4*>(pbase + 2u + lane * 4u) = ov;
}

// Opt-in FP16 KV ring attention partition kernel (STRATA_POLY_DF2_KV_FP16=1, default OFF).
// Mirrors df2_attn_part (single-slot and multi-slot), reading half4 from kring/vring while keeping
// spec_k/spec_v, kblk/vblk, QK dot, online softmax, and PV accumulation in FP32.
kernel void df2_attn_part_f16(constant Df2Args& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int ring_slots = a.n[0], window = a.n[1], n_heads = a.n[2], n_kv = a.n[3];
    const int q_tiles = a.n[4], n_blk = a.n[5], is_causal = a.n[6], n_spec = a.n[7];
    const int multi_slot = a.n[8];
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int si = int(tg.z);
    const int tile_idx = int(tg.x) / n_blk;
    const int row = int(tg.x) - tile_idx * n_blk;
    const int row_g = si * n_blk + row;
    const int chunk = int(tg.y);
    const int sg = int(tid >> 5u);
    const uint lane = tid & 31u;

    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int qi = row * 4 + sg;
    const int g = qt * 4 + sg;
    if (g >= gqa) return;
    const int qh = kvh * gqa + g;

    const int s = static_cast<device const int*>(a.p[5])[si];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    if (k_begin >= nkeys) return;

    const int ring_id = multi_slot ? static_cast<device const int*>(a.p[11])[si] : 0;
    const ulong ring_kv_stride = ulong(n_kv) * ulong(ring_slots) * ulong(kHd);
    const ulong part_slot_stride = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;

    device const float* q = static_cast<device const float*>(a.p[0]);
    device const half* kring = static_cast<device const half*>(a.p[1]) + ulong(ring_id) * ring_kv_stride;
    device const half* vring = static_cast<device const half*>(a.p[2]) + ulong(ring_id) * ring_kv_stride;
    device const float* kblk = static_cast<device const float*>(a.p[3]) + ulong(si * n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* vblk = static_cast<device const float*>(a.p[4]) + ulong(si * n_blk) * ulong(n_kv) * ulong(kHd);
    device float* part = static_cast<device float*>(a.p[6]) + ulong(si) * part_slot_stride;
    device const long* tag_base = static_cast<device const long*>(a.p[7]);
    device const long* tag = tag_base ? (tag_base + ulong(ring_id) * ulong(ring_slots)) : nullptr;
    device const int* epoch_ptr = static_cast<device const int*>(a.p[8]);
    device const float* spec_k = static_cast<device const float*>(a.p[9]);
    device const float* spec_v = static_cast<device const float*>(a.p[10]);
    const long ep = tag != nullptr ? (long(epoch_ptr[si]) << 32) : 0L;

    const float scale = rsqrt(float(kHd));
    const float4 qv = (*reinterpret_cast<device const float4*>(
        q + (ulong(row_g) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(lane) * 4ul)) * scale;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 ov = float4(0.0f);

    const int k_end = min(k_begin + kAttnChunk, nkeys);
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);
    for (int k = k_begin; k < k_end; ++k) {
        bool ok = true;
        float4 kv;
        float4 vv;
        if (k < nctx) {
            const int p = lo + k;
            const int slot = p % ring_slots;
            if (window > 0 && p <= s + row - window) ok = false;
            if (ok && tag != nullptr && tag[slot] != (ep | long(p))) ok = false;
            if (!ok) continue;
            const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(lane) * 4ul;
            kv = float4(*reinterpret_cast<device const half4*>(kring + off));
            vv = float4(*reinterpret_cast<device const half4*>(vring + off));
        } else if (k < nprev) {
            const int p = lo + k;
            if (window > 0 && p <= s + row - window) ok = false;
            if (!ok) continue;
            const ulong off = (ulong(p - s_real) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
            kv = *reinterpret_cast<device const float4*>(spec_k + off);
            vv = *reinterpret_cast<device const float4*>(spec_v + off);
        } else {
            if (is_causal && (k - nprev) > row) ok = false;
            if (!ok) continue;
            const ulong off = (ulong(k - nprev) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
            kv = *reinterpret_cast<device const float4*>(kblk + off);
            vv = *reinterpret_cast<device const float4*>(vblk + off);
        }

        const float sc = simd_sum(dot(qv, kv));
        const float mn = max(m_i, sc);
        const float corr = (m_i == -INFINITY) ? 0.0f : exp(m_i - mn);
        const float p = exp(sc - mn);
        l_i = l_i * corr + p;
        m_i = mn;

        ov = fma(float4(p), vv, ov * corr);
    }

    device float* pbase = part + ((ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
    if (lane == 0u) {
        pbase[0] = m_i;
        pbase[1] = l_i;
    }
    *reinterpret_cast<device float4*>(pbase + 2u + lane * 4u) = ov;
}

kernel void df2_attn_merge(constant Df2Args& a [[buffer(0)]], uint2 grp_xy [[threadgroup_position_in_grid]],
                           uint d [[thread_index_in_threadgroup]]) {
    const int window = a.n[0], n_heads = a.n[1], n_kv = a.n[2], q_tiles = a.n[3], n_blk = a.n[4];
    const uint grp = grp_xy.x;
    const int si = int(grp_xy.y);
    const int tile_idx = int(grp >> 5u);
    const int qi = int(grp & 31u);
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = q_tiles * 4;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2;
    const int g = qt * 4 + (qi & 3);
    if (row >= n_blk) return;
    const int row_g = si * n_blk + row;

    const int s = static_cast<device const int*>(a.p[1])[si];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
    active_chunks = clamp(active_chunks, 1, kMaxAttnChunks);

    const ulong part_slot_stride = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;
    device const float* part = static_cast<device const float*>(a.p[0]) + ulong(si) * part_slot_stride;
    device float* ao_out = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);
    device half* xh = static_cast<device half*>(a.p[5]);

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) {
        M = max(M, part[((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        device const float* p = part + ((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2u + d], w, o);
    }
    const float val = L > 0.0f ? (o / L) : 0.0f;
    const int qh = kvh * gqa + g;
    const ulong out_idx = (ulong(row_g) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(d);
    if (ao_out != nullptr) ao_out[out_idx] = val;
    if (xh != nullptr) xh[out_idx] = half(clamp(val, -65504.0f, 65504.0f));
    if (xq != nullptr) df2_quant_block(val, qh * (kHd >> 5) + int(d >> 5u), row_g, n_heads * kHd, xq, xd, d & 31u);
}

// Batched block-tiled B-row-shared GQA Attention (256 threads = 8 SGs = B rows x 4 Q heads/TG).
struct Df2AttnBatchArgs {
    device void* q;
    device void* kblk;
    device void* vblk;
    device void* meta;
    device void* part;
    device void* spec_k;
    device void* spec_v;
    device void* kring[8];
    device void* vring[8];
    device void* tag[8];
    int ring_slots;
    int window;
    int n_heads;
    int n_kv;
    int q_tiles;
    int n_blk;
    int is_causal;
    int n_spec;
    int n_reqs;
    int meta_stride;
    int s_off;
    int ep_off;
};
static_assert(sizeof(Df2AttnBatchArgs) == 296, "Df2AttnBatchArgs size mismatch");

kernel void df2_attn_part_batch_f16(constant Df2AttnBatchArgs& a [[buffer(0)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half4 s_k[8][32];
    threadgroup half4 s_v[8][32];
    threadgroup int   s_ok[8];

    const int ring_slots = a.ring_slots;
    const int window = a.window;
    const int n_heads = a.n_heads;
    const int n_kv = a.n_kv;
    const int q_tiles = a.q_tiles;
    const int n_blk = a.n_blk;
    const int is_causal = a.is_causal;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;

    const int req = int(tg.x) / n_tiles;
    const int tile_idx = int(tg.x) - req * n_tiles;
    const int chunk = int(tg.y);
    const int sg = int(tid >> 5u);
    const uint lane = tid & 31u;

    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int row = sg;
    const bool row_active = (row < n_blk);

    device const int* meta = static_cast<device const int*>(a.meta);
    const int s = meta[req * a.meta_stride + a.s_off];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nprev = s - lo;
    const int n_spec = (req == 0) ? a.n_spec : 0;
    const int s_real = s - n_spec;
    const int nctx = (s_real > lo) ? (s_real - lo) : 0;
    const int nkeys = nprev + n_blk;
    const int k_begin = chunk * kAttnChunk;
    if (k_begin >= nkeys) return;
    const int k_end = min(k_begin + kAttnChunk, nkeys);

    device const float* q = static_cast<device const float*>(a.q) +
                            ulong(req) * ulong(n_blk) * ulong(n_heads) * ulong(kHd);
    device const half* kring = static_cast<device const half*>(a.kring[req]);
    device const half* vring = static_cast<device const half*>(a.vring[req]);
    device const long* tag = static_cast<device const long*>(a.tag[req]);
    device const float* kblk = static_cast<device const float*>(a.kblk) +
                               ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* vblk = static_cast<device const float*>(a.vblk) +
                               ulong(req) * ulong(n_blk) * ulong(n_kv) * ulong(kHd);
    device const float* spec_k = static_cast<device const float*>(a.spec_k);
    device const float* spec_v = static_cast<device const float*>(a.spec_v);
    const long ep = (tag != nullptr) ? (long(meta[req * a.meta_stride + a.ep_off]) << 32) : 0L;

    const float scale = rsqrt(float(kHd));
    const int qh0 = kvh * gqa + qt * 4;
    float4 qv[4];
    float m_i[4];
    float l_i[4];
    float4 ov[4];
#pragma clang loop unroll(full)
    for (int g = 0; g < 4; ++g) {
        if (row_active && (qt * 4 + g) < gqa) {
            qv[g] = (*reinterpret_cast<device const float4*>(
                q + (ulong(row) * ulong(n_heads) + ulong(qh0 + g)) * ulong(kHd) + ulong(lane) * 4ul)) * scale;
        } else {
            qv[g] = float4(0.0f);
        }
        m_i[g] = -INFINITY;
        l_i[g] = 0.0f;
        ov[g] = float4(0.0f);
    }

    const int win_min_p = (window > 0) ? (s + row - window) : -1;
    const ulong kv_ring_base = ulong(kvh) * ulong(ring_slots);

    const int k_ring_end = min(k_end, nctx);
    if (k_begin < k_ring_end) {
        int slot_base = (lo + k_begin) % ring_slots;
        for (int kb = k_begin; kb < k_ring_end; kb += 8) {
            const int n_tile = min(8, k_ring_end - kb);
            int slot = slot_base + sg;
            if (slot >= ring_slots) slot -= ring_slots;
            if (sg < n_tile) {
                const int p = lo + kb + sg;
                int ok = 0;
                if (lane == 0u) ok = (tag == nullptr || tag[slot] == (ep | long(p))) ? 1 : 0;
                ok = simd_broadcast_first(ok);
                if (lane == 0u) s_ok[sg] = ok;
                if (ok != 0) {
                    const ulong off = (kv_ring_base + ulong(slot)) * ulong(kHd) + ulong(lane) * 4ul;
                    s_k[sg][lane] = *reinterpret_cast<device const half4*>(kring + off);
                    s_v[sg][lane] = *reinterpret_cast<device const half4*>(vring + off);
                }
            } else if (lane == 0u) {
                s_ok[sg] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_active) {
                for (int t = 0; t < n_tile; ++t) {
                    if (s_ok[t] == 0) continue;
                    const int p = lo + kb + t;
                    if (window > 0 && p <= win_min_p) continue;
                    const float4 kv = float4(s_k[t][lane]);
                    const float4 vv = float4(s_v[t][lane]);
#pragma clang loop unroll(full)
                    for (int g = 0; g < 4; ++g) {
                        const float sc = simd_sum(dot(qv[g], kv));
                        const float mn = max(m_i[g], sc);
                        const float corr = (m_i[g] == -INFINITY) ? 0.0f : exp(m_i[g] - mn);
                        const float pr = exp(sc - mn);
                        l_i[g] = l_i[g] * corr + pr;
                        m_i[g] = mn;
                        ov[g] = fma(float4(pr), vv, ov[g] * corr);
                    }
                }
            }
            if (kb + 8 < k_ring_end) threadgroup_barrier(mem_flags::mem_threadgroup);
            slot_base += 8;
            if (slot_base >= ring_slots) slot_base -= ring_slots;
        }
    }

    if (row_active && n_spec > 0) {
        const int k_spec_begin = max(k_begin, nctx);
        const int k_spec_end = min(k_end, nprev);
        for (int k = k_spec_begin; k < k_spec_end; ++k) {
            const int p = lo + k;
            if (window > 0 && p <= win_min_p) continue;
            const ulong off = (ulong(p - s_real) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
            const float4 kv = *reinterpret_cast<device const float4*>(spec_k + off);
            const float4 vv = *reinterpret_cast<device const float4*>(spec_v + off);
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const float sc = simd_sum(dot(qv[g], kv));
                const float mn = max(m_i[g], sc);
                const float corr = (m_i[g] == -INFINITY) ? 0.0f : exp(m_i[g] - mn);
                const float pr = exp(sc - mn);
                l_i[g] = l_i[g] * corr + pr;
                m_i[g] = mn;
                ov[g] = fma(float4(pr), vv, ov[g] * corr);
            }
        }
    }

    if (row_active) {
        const int k_blk_begin = max(k_begin, nprev);
        const int k_blk_end = is_causal ? min(k_end, nprev + row + 1) : k_end;
        for (int k = k_blk_begin; k < k_blk_end; ++k) {
            const ulong off = (ulong(k - nprev) * ulong(n_kv) + ulong(kvh)) * ulong(kHd) + ulong(lane) * 4ul;
            const float4 kv = *reinterpret_cast<device const float4*>(kblk + off);
            const float4 vv = *reinterpret_cast<device const float4*>(vblk + off);
#pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const float sc = simd_sum(dot(qv[g], kv));
                const float mn = max(m_i[g], sc);
                const float corr = (m_i[g] == -INFINITY) ? 0.0f : exp(m_i[g] - mn);
                const float pr = exp(sc - mn);
                l_i[g] = l_i[g] * corr + pr;
                m_i[g] = mn;
                ov[g] = fma(float4(pr), vv, ov[g] * corr);
            }
        }

        const ulong part_per_req = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;
        device float* part_req = static_cast<device float*>(a.part) + ulong(req) * part_per_req;
        const ulong chunk_tile_base = (ulong(chunk) * ulong(n_tiles) + ulong(tile_idx)) * 32ul;
#pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const int qi = row * 4 + g;
            device float* pbase = part_req + (chunk_tile_base + ulong(qi)) * 130ul;
            if (lane == 0u) {
                pbase[0] = m_i[g];
                pbase[1] = l_i[g];
            }
            *reinterpret_cast<device float4*>(pbase + 2u + lane * 4u) = ov[g];
        }
    }
}

kernel void df2_attn_merge_batch_f16(constant Df2Args& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint d [[thread_index_in_threadgroup]]) {
    const int window = a.n[0], n_heads = a.n[1], n_kv = a.n[2], q_tiles = a.n[3], n_blk = a.n[4];
    const int meta_stride = a.n[5], s_off = a.n[6];
    const int req = int(tg.y);
    const int q_per_tile = n_blk * 4;
    const int tile_idx = int(tg.x) / q_per_tile;
    const int qi = int(tg.x) - tile_idx * q_per_tile;
    const int kvh = tile_idx / q_tiles;
    const int qt = tile_idx - kvh * q_tiles;
    const int gqa = n_heads / n_kv;
    const int n_tiles = n_kv * q_tiles;
    const int row = qi >> 2;
    const int g = qt * 4 + (qi & 3);
    if (row >= n_blk || g >= gqa) return;

    device const int* meta = static_cast<device const int*>(a.p[1]);
    const int s = meta[req * meta_stride + s_off];
    const int lo = (window > 0 && s - (window - 1) > 0) ? (s - (window - 1)) : 0;
    const int nkeys = (s - lo) + n_blk;
    int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
    active_chunks = clamp(active_chunks, 1, kMaxAttnChunks);

    const ulong part_per_req = ulong(kMaxAttnChunks) * ulong(n_tiles) * 32ul * 130ul;
    device const float* part = static_cast<device const float*>(a.p[0]) + ulong(req) * part_per_req;
    device float* ao_out = static_cast<device float*>(a.p[2]);
    device char* xq = static_cast<device char*>(a.p[3]);
    device float* xd = static_cast<device float*>(a.p[4]);
    device half* xh = static_cast<device half*>(a.p[5]);

    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) {
        M = max(M, part[((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        device const float* p = part + ((ulong(c) * ulong(n_tiles) + ulong(tile_idx)) * 32ul + ulong(qi)) * 130ul;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : exp(mc - M);
        L += p[1] * w;
        o = fma(p[2u + d], w, o);
    }
    const float val = L > 0.0f ? (o / L) : 0.0f;
    const int qh = kvh * gqa + g;
    const int grow = req * n_blk + row;
    if (ao_out != nullptr) ao_out[(ulong(grow) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(d)] = val;
    if (xh != nullptr) xh[(ulong(grow) * ulong(n_heads) + ulong(qh)) * ulong(kHd) + ulong(d)] = half(clamp(val, -65504.0f, 65504.0f));
    if (xq != nullptr) df2_quant_block(val, qh * (kHd >> 5) + int(d >> 5u), grow, n_heads * kHd, xq, xd, d & 31u);
}

// ============================================================================
// Multi-Column Fused GEMMs (1..3 matrices, 1..8 cols, 4 SIMD groups = 4 rows/TG)
// ============================================================================

inline int df2_pick_seg(constant Df2Args& a, int row_g) {
    int s = 0;
    if (a.n[6] > 1 && row_g >= a.n[3]) s = 1;
    if (a.n[6] > 2 && row_g >= a.n[5]) s = 2;
    return s;
}

inline void df2_set_sg_h2(thread simdgroup_half8x8& m, half2 h) {
    m.thread_elements()[0] = h.x;
    m.thread_elements()[1] = h.y;
}

kernel void df2_gemm_q8(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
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
        const short4 w0 = short4(as_type<char4>(wu.x)), w1 = short4(as_type<char4>(wu.y));
        const short4 w2 = short4(as_type<char4>(wu.z)), w3 = short4(as_type<char4>(wu.w));
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const int4 p = int4(w0 * short4(as_type<char4>(xu.x)))
                         + int4(w1 * short4(as_type<char4>(xu.y)))
                         + int4(w2 * short4(as_type<char4>(xu.z)))
                         + int4(w3 * short4(as_type<char4>(xu.w)));
            const float s = float((p.x + p.y) + (p.z + p.w));
            acc[c] = fma(dw * dx, s, acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

// 2 warps = 2 rows/TG, 64 threads/TG. Doubles TG occupancy on wide Apple10 GPUs
// while preserving 128-bit coalesced uint4 weight reads per warp.
kernel void df2_gemm_q8_2(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 2 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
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
    if (ncols == 8) {
        for (int start = int(lane) * 16; start < n_in; start += 512) {
            const int blk = start >> 5;
            const float dw = float(wd[blk]);
            const uint4 wu = *reinterpret_cast<device const uint4*>(wq + start);
            const short4 w0 = short4(as_type<char4>(wu.x)), w1 = short4(as_type<char4>(wu.y));
            const short4 w2 = short4(as_type<char4>(wu.z)), w3 = short4(as_type<char4>(wu.w));
#pragma clang loop unroll(full)
            for (int c = 0; c < 8; ++c) {
                const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
                const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
                const int4 p = int4(w0 * short4(as_type<char4>(xu.x)))
                             + int4(w1 * short4(as_type<char4>(xu.y)))
                             + int4(w2 * short4(as_type<char4>(xu.z)))
                             + int4(w3 * short4(as_type<char4>(xu.w)));
                acc[c] = fma(dw * dx, float((p.x + p.y) + (p.z + p.w)), acc[c]);
            }
        }
#pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) {
            const float sum = simd_sum(acc[c]);
            if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
        }
    } else {
        for (int start = int(lane) * 16; start < n_in; start += 512) {
            const int blk = start >> 5;
            const float dw = float(wd[blk]);
            const uint4 wu = *reinterpret_cast<device const uint4*>(wq + start);
            const short4 w0 = short4(as_type<char4>(wu.x)), w1 = short4(as_type<char4>(wu.y));
            const short4 w2 = short4(as_type<char4>(wu.z)), w3 = short4(as_type<char4>(wu.w));
            for (int c = 0; c < 8; ++c) {
                if (c >= ncols) break;
                const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
                const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
                const int4 p = int4(w0 * short4(as_type<char4>(xu.x)))
                             + int4(w1 * short4(as_type<char4>(xu.y)))
                             + int4(w2 * short4(as_type<char4>(xu.z)))
                             + int4(w3 * short4(as_type<char4>(xu.w)));
                acc[c] = fma(dw * dx, float((p.x + p.y) + (p.z + p.w)), acc[c]);
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float sum = simd_sum(acc[c]);
            if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
        }
    }
}

// 4 warps = 1 row/TG split-K across 4 warps (128 threads/TG) for small-row projections (e.g. 256 rows).
kernel void df2_gemm_q8_k4(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[4][8];
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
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
        const short4 w0 = short4(as_type<char4>(wu.x)), w1 = short4(as_type<char4>(wu.y));
        const short4 w2 = short4(as_type<char4>(wu.z)), w3 = short4(as_type<char4>(wu.w));
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const int4 p = int4(w0 * short4(as_type<char4>(xu.x)))
                         + int4(w1 * short4(as_type<char4>(xu.y)))
                         + int4(w2 * short4(as_type<char4>(xu.z)))
                         + int4(w3 * short4(as_type<char4>(xu.w)));
            acc[c] = fma(dw * dx, float((p.x + p.y) + (p.z + p.w)), acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) red[sg][c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && int(lane) < ncols) {
        y[ulong(lane) * ulong(n_out) + ulong(local_row)] =
            (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
    }
}

// 256-K tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for planar Q8_0
// (1..3 fused segments, 4..8 cols, n_in % 256 == 0, every segment n_out % 8 == 0).
template<int NSG, int NT>
kernel void df2_gemm_q8_mma_t(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int total_rows = a.n[7];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb32 = n_in >> 5;
    const int nb256 = n_in >> 8;

    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    bool valid_nt[NT];
    bool any_valid = false;
    device const char* wq_row[NT];
    device const half* wd_row[NT];
    device float* y_out[NT];
    int n_out_nt[NT];
    int local_row0[NT];

#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        const int tile_row_g = (int(grp) * NSG * NT + int(sg) * NT + nt) * 8;
        valid_nt[nt] = (tile_row_g < total_rows);
        if (valid_nt[nt]) {
            any_valid = true;
            const int seg = df2_pick_seg(a, tile_row_g);
            n_out_nt[nt] = a.n[seg * 2];
            local_row0[nt] = tile_row_g - a.n[seg * 2 + 1];
            const int lrow = local_row0[nt] + int(fm);
            wq_row[nt] = static_cast<device const char*>(a.p[seg * 3 + 0]) + ulong(lrow) * ulong(n_in);
            wd_row[nt] = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(lrow) * ulong(nb32);
            y_out[nt] = static_cast<device float*>(a.p[seg * 3 + 2]);
        } else {
            n_out_nt[nt] = 0;
            local_row0[nt] = 0;
            wq_row[nt] = nullptr;
            wd_row[nt] = nullptr;
            y_out[nt] = nullptr;
        }
    }

    for (uint t = uint(ncols); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += uint(NSG * 32)) sx[t][k] = half(0);
        if (tid < 8u) sdx[tid][t] = 0.0f;
    }

    float acc0[NT], acc1[NT];
#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) { acc0[nt] = 0.0f; acc1[nt] = 0.0f; }

    const uint total_blks = uint(ncols) * 8u;
    const uint blks_per_iter = uint(NSG * 4);

    for (int ib = 0; ib < nb256; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += blks_per_iter) {
            const uint t = idx >> 3u, sub = idx & 7u;
            const int blk = ib * 8 + int(sub);
            const char4 q4 = *reinterpret_cast<device const char4*>(
                xq + ulong(t) * ulong(n_in) + ulong(blk) * 32ul + ulong(k4) * 4ul);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            if (k4 == 0u) sdx[sub][t] = xd[ulong(t) * ulong(nb32) + ulong(blk)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_valid) {
#pragma clang loop unroll(full)
            for (int sub = 0; sub < 8; ++sub) {
                const uint kbase = uint(sub * 32);
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                const int blk = ib * 8 + sub;
#pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt) {
                    if (!valid_nt[nt]) continue;
                    const uint2 wu = *reinterpret_cast<device const uint2*>(
                        wq_row[nt] + ulong(blk) * 32ul + ulong(q_lane_off));
                    const half4 h0 = half4(as_type<char4>(wu.x)), h1 = half4(as_type<char4>(wu.y));
                    simdgroup_half8x8 A0, A1, A2, A3;
                    df2_set_sg_h2(A0, h0.xy); df2_set_sg_h2(A1, h0.zw);
                    df2_set_sg_h2(A2, h1.xy); df2_set_sg_h2(A3, h1.zw);
                    simdgroup_float8x8 C;
                    simdgroup_multiply(C, A0, B0);
                    simdgroup_multiply_accumulate(C, A1, B1, C);
                    simdgroup_multiply_accumulate(C, A2, B2, C);
                    simdgroup_multiply_accumulate(C, A3, B3, C);
                    const float dw = float(wd_row[nt][blk]);
                    acc0[nt] = fma(dw * dx0, C.thread_elements()[0], acc0[nt]);
                    acc1[nt] = fma(dw * dx1, C.thread_elements()[1], acc1[nt]);
                }
            }
        }
        if (ib + 1 < nb256) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt) {
        if (valid_nt[nt]) {
            const int lrow = local_row0[nt] + int(fm);
            if (lrow < n_out_nt[nt]) {
                if (int(fn) < ncols)      y_out[nt][ulong(fn) * ulong(n_out_nt[nt]) + ulong(lrow)] = acc0[nt];
                if (int(fn + 1u) < ncols) y_out[nt][ulong(fn + 1u) * ulong(n_out_nt[nt]) + ulong(lrow)] = acc1[nt];
            }
        }
    }
}
template [[host_name("df2_gemm_q8_mma32")]] kernel decltype(df2_gemm_q8_mma_t<4, 1>) df2_gemm_q8_mma_t<4, 1>;
template [[host_name("df2_gemm_q8_mma64")]] kernel decltype(df2_gemm_q8_mma_t<4, 2>) df2_gemm_q8_mma_t<4, 2>;

// 32x64 tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA GEMM for multi-column context prefill
// (1..3 fused segments, arbitrary ncols >= 1, n_in % 64 == 0, 128 threads = 2x2 SIMD groups).
// Loads 32x64 weights (1 uint4/thread) and 64x64 activations (2 uint4/thread) per BK=64 (2 Q8_0 blocks) tile.
kernel void df2_gemm_q8_ctx_mma(constant Df2Args& a [[buffer(0)]], uint2 grp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kBkStride = 72u;
    threadgroup half  sw[32][kBkStride];
    threadgroup half  sx[64][kBkStride];
    threadgroup float sdw[32][2];
    threadgroup float sdx[64][2];

    const int total_rows = a.n[7];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb32 = n_in >> 5;
    const int nb64 = n_in >> 6;
    const int row0 = int(grp.x) * 32;
    const int col0 = int(grp.y) * 64;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint row_l = tid >> 2u;         // 0..31
    const uint k16 = (tid & 3u) * 16u;    // 0, 16, 32, 48
    const int rg_l = row0 + int(row_l);
    const bool valid_rl = (rg_l < total_rows);
    device const char* wq_l = nullptr;
    device const half* wd_l = nullptr;
    if (valid_rl) {
        const int seg_l = df2_pick_seg(a, rg_l);
        const int lr_l = rg_l - a.n[seg_l * 2 + 1];
        wq_l = static_cast<device const char*>(a.p[seg_l * 3 + 0]) + ulong(lr_l) * ulong(n_in);
        wd_l = static_cast<device const half*>(a.p[seg_l * 3 + 1]) + ulong(lr_l) * ulong(nb32);
    }

    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint sc_c = tid >> 1u;          // 0..63
    const uint sc_s = tid & 1u;           // 0..1
    const bool valid_sc = (col0 + int(sc_c) < ncols);

    float acc[2][4][2];
#pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
#pragma clang loop unroll(full)
        for (int tn = 0; tn < 4; ++tn) {
            acc[tm][tn][0] = 0.0f;
            acc[tm][tn][1] = 0.0f;
        }
    }

    for (int ib = 0; ib < nb64; ++ib) {
        const int blk0 = ib * 2;
        const ulong kbase = ulong(ib) * 64ul;

        if (valid_rl) {
            const uint4 wu = *reinterpret_cast<device const uint4*>(wq_l + kbase + ulong(k16));
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 0u])  = half4(as_type<char4>(wu.x));
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 4u])  = half4(as_type<char4>(wu.y));
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 8u])  = half4(as_type<char4>(wu.z));
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 12u]) = half4(as_type<char4>(wu.w));
        } else {
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 0u])  = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 4u])  = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 8u])  = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][k16 + 12u]) = half4(0);
        }
        if ((tid & 3u) < 2u) {
            sdw[row_l][tid & 3u] = valid_rl ? float(wd_l[blk0 + int(tid & 3u)]) : 0.0f;
        }

#pragma clang loop unroll(full)
        for (int p = 0; p < 2; ++p) {
            const uint cl = uint(p * 32) + row_l;
            const int cg = col0 + int(cl);
            if (cg < ncols) {
                const uint4 xu = *reinterpret_cast<device const uint4*>(
                    xq + ulong(cg) * ulong(n_in) + kbase + ulong(k16));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 0u])  = half4(as_type<char4>(xu.x));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 4u])  = half4(as_type<char4>(xu.y));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 8u])  = half4(as_type<char4>(xu.z));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 12u]) = half4(as_type<char4>(xu.w));
            } else {
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 0u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 4u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 8u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 12u]) = half4(0);
            }
        }
        sdx[sc_c][sc_s] = valid_sc ? xd[ulong(col0 + int(sc_c)) * ulong(nb32) + ulong(blk0 + int(sc_s))] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int sub = 0; sub < 2; ++sub) {
            const uint ks = uint(sub) * 32u;
            simdgroup_float8x8 C[2][4];
#pragma clang loop unroll(full)
            for (int k8 = 0; k8 < 4; ++k8) {
                const uint kk = ks + uint(k8) * 8u;
                simdgroup_half8x8 A[2];
                simdgroup_load(A[0], &sw[sg_m * 16u + 0u][kk], kBkStride, ulong2(0, 0), false);
                simdgroup_load(A[1], &sw[sg_m * 16u + 8u][kk], kBkStride, ulong2(0, 0), false);
                simdgroup_half8x8 B[4];
#pragma clang loop unroll(full)
                for (int tn = 0; tn < 4; ++tn) {
                    simdgroup_load(B[tn], &sx[sg_n * 32u + uint(tn) * 8u][kk], kBkStride, ulong2(0, 0), true);
                }
#pragma clang loop unroll(full)
                for (int tm = 0; tm < 2; ++tm) {
#pragma clang loop unroll(full)
                    for (int tn = 0; tn < 4; ++tn) {
                        if (k8 == 0) simdgroup_multiply(C[tm][tn], A[tm], B[tn]);
                        else         simdgroup_multiply_accumulate(C[tm][tn], A[tm], B[tn], C[tm][tn]);
                    }
                }
            }
            const float dw0 = sdw[sg_m * 16u + 0u + fm][sub];
            const float dw1 = sdw[sg_m * 16u + 8u + fm][sub];
#pragma clang loop unroll(full)
            for (int tn = 0; tn < 4; ++tn) {
                const uint cn = sg_n * 32u + uint(tn) * 8u + fn;
                const float dx0 = sdx[cn][sub];
                const float dx1 = sdx[cn + 1u][sub];
                acc[0][tn][0] = fma(dw0 * dx0, C[0][tn].thread_elements()[0], acc[0][tn][0]);
                acc[0][tn][1] = fma(dw0 * dx1, C[0][tn].thread_elements()[1], acc[0][tn][1]);
                acc[1][tn][0] = fma(dw1 * dx0, C[1][tn].thread_elements()[0], acc[1][tn][0]);
                acc[1][tn][1] = fma(dw1 * dx1, C[1][tn].thread_elements()[1], acc[1][tn][1]);
            }
        }
        if (ib + 1 < nb64) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
        const int rg = row0 + int(sg_m) * 16 + tm * 8 + int(fm);
        if (rg < total_rows) {
            const int seg = df2_pick_seg(a, rg);
            const int n_out = a.n[seg * 2];
            const int lrow = rg - a.n[seg * 2 + 1];
            device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
#pragma clang loop unroll(full)
            for (int tn = 0; tn < 4; ++tn) {
                const int cg = col0 + int(sg_n) * 32 + tn * 8 + int(fn);
                if (cg < ncols)     y[ulong(cg) * ulong(n_out) + ulong(lrow)] = acc[tm][tn][0];
                if (cg + 1 < ncols) y[ulong(cg + 1) * ulong(n_out) + ulong(lrow)] = acc[tm][tn][1];
            }
        }
    }
}

kernel void df2_gemm_q4(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const uchar* wq = static_cast<device const uchar*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in >> 1);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint hi_half = lane & 1u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(lane) * 16; start < n_in; start += 512) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        device const uchar4* wb = reinterpret_cast<device const uchar4*>(wq + ulong(blk) * 16ul);
        const uchar4 b0 = wb[0], b1 = wb[1], b2 = wb[2], b3 = wb[3];
        const float4 wf0 = hi_half ? (float4(b0 >> 4u) - 8.0f) : (float4(b0 & 15u) - 8.0f);
        const float4 wf1 = hi_half ? (float4(b1 >> 4u) - 8.0f) : (float4(b1 & 15u) - 8.0f);
        const float4 wf2 = hi_half ? (float4(b2 >> 4u) - 8.0f) : (float4(b2 & 15u) - 8.0f);
        const float4 wf3 = hi_half ? (float4(b3 >> 4u) - 8.0f) : (float4(b3 & 15u) - 8.0f);
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            device const char4* x4 = reinterpret_cast<device const char4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const float s = dot(wf0, float4(x4[0])) + dot(wf1, float4(x4[1])) +
                            dot(wf2, float4(x4[2])) + dot(wf3, float4(x4[3]));
            acc[c] = fma(dw * dx, s, acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
    }
}

// 2 warps = 2 rows/TG, 64 threads/TG. Coalesced 128-bit uint4 Q4_0 weight loads and exact FP32 float4 dot products
// (full-rate Apple GPU FP32 FMA; faster than int16/int32 dot on Apple Silicon).
kernel void df2_gemm_q4_2(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 2 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const uchar* wq = static_cast<device const uchar*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in >> 1);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint shift = (lane & 1u) << 2u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (ncols == 8) {
        for (int start = int(lane) * 16; start < n_in; start += 512) {
            const int blk = start >> 5;
            const float dw = float(wd[blk]);
            const uint4 wu = *reinterpret_cast<device const uint4*>(wq + ulong(blk) * 16ul);
            const uint4 nib = (wu >> shift) & 0x0F0F0F0Fu;
            const float4 w0 = float4(as_type<uchar4>(nib.x)) - 8.0f;
            const float4 w1 = float4(as_type<uchar4>(nib.y)) - 8.0f;
            const float4 w2 = float4(as_type<uchar4>(nib.z)) - 8.0f;
            const float4 w3 = float4(as_type<uchar4>(nib.w)) - 8.0f;
#pragma clang loop unroll(full)
            for (int c = 0; c < 8; ++c) {
                const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
                const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
                const float s = dot(w0, float4(as_type<char4>(xu.x)))
                              + dot(w1, float4(as_type<char4>(xu.y)))
                              + dot(w2, float4(as_type<char4>(xu.z)))
                              + dot(w3, float4(as_type<char4>(xu.w)));
                acc[c] = fma(dw * dx, s, acc[c]);
            }
        }
#pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) {
            const float sum = simd_sum(acc[c]);
            if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
        }
    } else {
        for (int start = int(lane) * 16; start < n_in; start += 512) {
            const int blk = start >> 5;
            const float dw = float(wd[blk]);
            const uint4 wu = *reinterpret_cast<device const uint4*>(wq + ulong(blk) * 16ul);
            const uint4 nib = (wu >> shift) & 0x0F0F0F0Fu;
            const float4 w0 = float4(as_type<uchar4>(nib.x)) - 8.0f;
            const float4 w1 = float4(as_type<uchar4>(nib.y)) - 8.0f;
            const float4 w2 = float4(as_type<uchar4>(nib.z)) - 8.0f;
            const float4 w3 = float4(as_type<uchar4>(nib.w)) - 8.0f;
            for (int c = 0; c < 8; ++c) {
                if (c >= ncols) break;
                const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
                const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
                const float s = dot(w0, float4(as_type<char4>(xu.x)))
                              + dot(w1, float4(as_type<char4>(xu.y)))
                              + dot(w2, float4(as_type<char4>(xu.z)))
                              + dot(w3, float4(as_type<char4>(xu.w)));
                acc[c] = fma(dw * dx, s, acc[c]);
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float sum = simd_sum(acc[c]);
            if (lane == 0u) y[ulong(c) * ulong(n_out) + ulong(local_row)] = sum;
        }
    }
}

// 4 warps = 1 row/TG split-K across 4 warps (128 threads/TG) for small-row Q4_0 projections (e.g. 256..512 rows).
kernel void df2_gemm_q4_k4(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[4][8];
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
    const int n_out = a.n[seg * 2];
    const int local_row = row_g - a.n[seg * 2 + 1];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb = n_in >> 5;

    device const uchar* wq = static_cast<device const uchar*>(a.p[seg * 3 + 0]) + ulong(local_row) * ulong(n_in >> 1);
    device const half* wd = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(local_row) * ulong(nb);
    device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint shift = (tid & 1u) << 2u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int start = int(tid) * 16; start < n_in; start += 2048) {
        const int blk = start >> 5;
        const float dw = float(wd[blk]);
        const uint4 wu = *reinterpret_cast<device const uint4*>(wq + ulong(blk) * 16ul);
        const uint4 nib = (wu >> shift) & 0x0F0F0F0Fu;
        const float4 w0 = float4(as_type<uchar4>(nib.x)) - 8.0f;
        const float4 w1 = float4(as_type<uchar4>(nib.y)) - 8.0f;
        const float4 w2 = float4(as_type<uchar4>(nib.z)) - 8.0f;
        const float4 w3 = float4(as_type<uchar4>(nib.w)) - 8.0f;
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float dx = xd[ulong(c) * ulong(nb) + ulong(blk)];
            const uint4 xu = *reinterpret_cast<device const uint4*>(xq + ulong(c) * ulong(n_in) + ulong(start));
            const float s = dot(w0, float4(as_type<char4>(xu.x)))
                          + dot(w1, float4(as_type<char4>(xu.y)))
                          + dot(w2, float4(as_type<char4>(xu.z)))
                          + dot(w3, float4(as_type<char4>(xu.w)));
            acc[c] = fma(dw * dx, s, acc[c]);
        }
    }
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        const float sum = simd_sum(acc[c]);
        if (lane == 0u) red[sg][c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && int(lane) < ncols) {
        y[ulong(lane) * ulong(n_out) + ulong(local_row)] =
            (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
    }
}

// 256-K tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA for planar Q4_0
// (1..3 fused segments, 4..8 cols, n_in % 256 == 0, every segment n_out % 8 == 0, 128 threads = 4 SIMD groups = 32 rows/TG).
kernel void df2_gemm_q4_mma32(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float sdx[8][8];

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    // Q4_0 block layout: elems 0..15 = low nibbles of bytes 0..15; elems 16..31 = high nibbles of bytes 0..15.
    // fn in {0,2,4,6} selects {lo[0..7], lo[8..15], hi[0..7], hi[8..15]}.
    const uint byte_off = ((fn >> 1u) & 1u) * 8u;
    const uint shift = (fn & 4u);
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int total_rows = a.n[7];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb32 = n_in >> 5;
    const int nb256 = n_in >> 8;

    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const int tile_row_g = (int(grp) * 4 + int(sg)) * 8;
    const bool valid_tile = (tile_row_g < total_rows);
    device const uchar* wq_row = nullptr;
    device const half* wd_row = nullptr;
    device float* y_out = nullptr;
    int n_out = 0;
    int local_row0 = 0;
    if (valid_tile) {
        const int seg = df2_pick_seg(a, tile_row_g);
        n_out = a.n[seg * 2];
        local_row0 = tile_row_g - a.n[seg * 2 + 1];
        const int lrow = local_row0 + int(fm);
        wq_row = static_cast<device const uchar*>(a.p[seg * 3 + 0]) + ulong(lrow) * ulong(n_in >> 1);
        wd_row = static_cast<device const half*>(a.p[seg * 3 + 1]) + ulong(lrow) * ulong(nb32);
        y_out = static_cast<device float*>(a.p[seg * 3 + 2]);
    }

    for (uint t = uint(ncols); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += 128u) sx[t][k] = half(0);
        if (tid < 8u) sdx[tid][t] = 0.0f;
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    const uint total_blks = uint(ncols) * 8u;

    for (int ib = 0; ib < nb256; ++ib) {
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += 16u) {
            const uint t = idx >> 3u, sub = idx & 7u;
            const int blk = ib * 8 + int(sub);
            const char4 q4 = *reinterpret_cast<device const char4*>(
                xq + ulong(t) * ulong(n_in) + ulong(blk) * 32ul + ulong(k4) * 4ul);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = half2(half(q4.x), half(q4.y));
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = half2(half(q4.z), half(q4.w));
            if (k4 == 0u) sdx[sub][t] = xd[ulong(t) * ulong(nb32) + ulong(blk)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tile) {
#pragma clang loop unroll(full)
            for (int sub = 0; sub < 8; ++sub) {
                const uint kbase = uint(sub * 32);
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
                simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
                simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
                simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
                const float dx0 = sdx[sub][fn], dx1 = sdx[sub][fn + 1u];
                const int blk = ib * 8 + sub;
                const uint2 wu = *reinterpret_cast<device const uint2*>(
                    wq_row + ulong(blk) * 16ul + ulong(byte_off));
                const uint2 nib = (wu >> shift) & 0x0F0F0F0Fu;
                const half4 h0 = half4(as_type<uchar4>(nib.x)) - half4(8.0h);
                const half4 h1 = half4(as_type<uchar4>(nib.y)) - half4(8.0h);
                simdgroup_half8x8 A0, A1, A2, A3;
                df2_set_sg_h2(A0, h0.xy); df2_set_sg_h2(A1, h0.zw);
                df2_set_sg_h2(A2, h1.xy); df2_set_sg_h2(A3, h1.zw);
                simdgroup_float8x8 C;
                simdgroup_multiply(C, A0, B0);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                const float dw = float(wd_row[blk]);
                acc0 = fma(dw * dx0, C.thread_elements()[0], acc0);
                acc1 = fma(dw * dx1, C.thread_elements()[1], acc1);
            }
        }
        if (ib + 1 < nb256) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_tile) {
        const int lrow = local_row0 + int(fm);
        if (lrow < n_out) {
            if (int(fn) < ncols)      y_out[ulong(fn) * ulong(n_out) + ulong(lrow)] = acc0;
            if (int(fn + 1u) < ncols) y_out[ulong(fn + 1u) * ulong(n_out) + ulong(lrow)] = acc1;
        }
    }
}

// 32x64 tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA GEMM for multi-column Q4_0 context prefill
// (1..3 fused segments, arbitrary ncols >= 1, n_in % 64 == 0, 128 threads = 2x2 SIMD groups).
// Unpacks 32x64 Q4_0 weights (1 uint2/thread -> 8 low + 8 high nibbles) and loads 64x64 activations (2 uint4/thread)
// per BK=64 (2 Q4_0 blocks) tile.
kernel void df2_gemm_q4_ctx_mma(constant Df2Args& a [[buffer(0)]], uint2 grp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint kBkStride = 72u;
    threadgroup half  sw[32][kBkStride];
    threadgroup half  sx[64][kBkStride];
    threadgroup float sdw[32][2];
    threadgroup float sdx[64][2];

    const int total_rows = a.n[7];
    const int n_in = a.n[8], ncols = a.n[9];
    const int nb32 = n_in >> 5;
    const int nb64 = n_in >> 6;
    const int row0 = int(grp.x) * 32;
    const int col0 = int(grp.y) * 64;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint sg_m = sg >> 1u, sg_n = sg & 1u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    const uint row_l = tid >> 2u;         // 0..31
    const uint sub_t = tid & 3u;          // 0..3
    const uint k16 = sub_t * 16u;         // 0, 16, 32, 48
    const uint blk_local = sub_t >> 1u;   // 0 or 1
    const uint byte_half = sub_t & 1u;    // 0 (bytes 0..7) or 1 (bytes 8..15)
    const uint lo_off = blk_local * 32u + byte_half * 8u;
    const uint hi_off = lo_off + 16u;

    const int rg_l = row0 + int(row_l);
    const bool valid_rl = (rg_l < total_rows);
    device const uchar* wq_l = nullptr;
    device const half* wd_l = nullptr;
    if (valid_rl) {
        const int seg_l = df2_pick_seg(a, rg_l);
        const int lr_l = rg_l - a.n[seg_l * 2 + 1];
        wq_l = static_cast<device const uchar*>(a.p[seg_l * 3 + 0]) + ulong(lr_l) * ulong(n_in >> 1);
        wd_l = static_cast<device const half*>(a.p[seg_l * 3 + 1]) + ulong(lr_l) * ulong(nb32);
    }

    device const char* xq = static_cast<device const char*>(a.p[9]);
    device const float* xd = static_cast<device const float*>(a.p[10]);

    const uint sc_c = tid >> 1u;          // 0..63
    const uint sc_s = tid & 1u;           // 0..1
    const bool valid_sc = (col0 + int(sc_c) < ncols);

    float acc[2][4][2];
#pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
#pragma clang loop unroll(full)
        for (int tn = 0; tn < 4; ++tn) {
            acc[tm][tn][0] = 0.0f;
            acc[tm][tn][1] = 0.0f;
        }
    }

    for (int ib = 0; ib < nb64; ++ib) {
        const int blk0 = ib * 2;
        const ulong kbase = ulong(ib) * 64ul;

        if (valid_rl) {
            const uint2 wu = *reinterpret_cast<device const uint2*>(
                wq_l + ulong(blk0 + int(blk_local)) * 16ul + ulong(byte_half) * 8ul);
            const uchar4 b0 = as_type<uchar4>(wu.x);
            const uchar4 b1 = as_type<uchar4>(wu.y);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][lo_off + 0u]) = half4(b0 & 15u) - half4(8.0h);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][lo_off + 4u]) = half4(b1 & 15u) - half4(8.0h);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][hi_off + 0u]) = half4(b0 >> 4u) - half4(8.0h);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][hi_off + 4u]) = half4(b1 >> 4u) - half4(8.0h);
        } else {
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][lo_off + 0u]) = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][lo_off + 4u]) = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][hi_off + 0u]) = half4(0);
            *reinterpret_cast<threadgroup half4*>(&sw[row_l][hi_off + 4u]) = half4(0);
        }
        if (sub_t < 2u) {
            sdw[row_l][sub_t] = valid_rl ? float(wd_l[blk0 + int(sub_t)]) : 0.0f;
        }

#pragma clang loop unroll(full)
        for (int p = 0; p < 2; ++p) {
            const uint cl = uint(p * 32) + row_l;
            const int cg = col0 + int(cl);
            if (cg < ncols) {
                const uint4 xu = *reinterpret_cast<device const uint4*>(
                    xq + ulong(cg) * ulong(n_in) + kbase + ulong(k16));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 0u])  = half4(as_type<char4>(xu.x));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 4u])  = half4(as_type<char4>(xu.y));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 8u])  = half4(as_type<char4>(xu.z));
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 12u]) = half4(as_type<char4>(xu.w));
            } else {
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 0u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 4u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 8u])  = half4(0);
                *reinterpret_cast<threadgroup half4*>(&sx[cl][k16 + 12u]) = half4(0);
            }
        }
        sdx[sc_c][sc_s] = valid_sc ? xd[ulong(col0 + int(sc_c)) * ulong(nb32) + ulong(blk0 + int(sc_s))] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int sub = 0; sub < 2; ++sub) {
            const uint ks = uint(sub) * 32u;
            simdgroup_float8x8 C[2][4];
#pragma clang loop unroll(full)
            for (int k8 = 0; k8 < 4; ++k8) {
                const uint kk = ks + uint(k8) * 8u;
                simdgroup_half8x8 A[2];
                simdgroup_load(A[0], &sw[sg_m * 16u + 0u][kk], kBkStride, ulong2(0, 0), false);
                simdgroup_load(A[1], &sw[sg_m * 16u + 8u][kk], kBkStride, ulong2(0, 0), false);
                simdgroup_half8x8 B[4];
#pragma clang loop unroll(full)
                for (int tn = 0; tn < 4; ++tn) {
                    simdgroup_load(B[tn], &sx[sg_n * 32u + uint(tn) * 8u][kk], kBkStride, ulong2(0, 0), true);
                }
#pragma clang loop unroll(full)
                for (int tm = 0; tm < 2; ++tm) {
#pragma clang loop unroll(full)
                    for (int tn = 0; tn < 4; ++tn) {
                        if (k8 == 0) simdgroup_multiply(C[tm][tn], A[tm], B[tn]);
                        else         simdgroup_multiply_accumulate(C[tm][tn], A[tm], B[tn], C[tm][tn]);
                    }
                }
            }
            const float dw0 = sdw[sg_m * 16u + 0u + fm][sub];
            const float dw1 = sdw[sg_m * 16u + 8u + fm][sub];
#pragma clang loop unroll(full)
            for (int tn = 0; tn < 4; ++tn) {
                const uint cn = sg_n * 32u + uint(tn) * 8u + fn;
                const float dx0 = sdx[cn][sub];
                const float dx1 = sdx[cn + 1u][sub];
                acc[0][tn][0] = fma(dw0 * dx0, C[0][tn].thread_elements()[0], acc[0][tn][0]);
                acc[0][tn][1] = fma(dw0 * dx1, C[0][tn].thread_elements()[1], acc[0][tn][1]);
                acc[1][tn][0] = fma(dw1 * dx0, C[1][tn].thread_elements()[0], acc[1][tn][0]);
                acc[1][tn][1] = fma(dw1 * dx1, C[1][tn].thread_elements()[1], acc[1][tn][1]);
            }
        }
        if (ib + 1 < nb64) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (int tm = 0; tm < 2; ++tm) {
        const int rg = row0 + int(sg_m) * 16 + tm * 8 + int(fm);
        if (rg < total_rows) {
            const int seg = df2_pick_seg(a, rg);
            const int n_out = a.n[seg * 2];
            const int lrow = rg - a.n[seg * 2 + 1];
            device float* y = static_cast<device float*>(a.p[seg * 3 + 2]);
#pragma clang loop unroll(full)
            for (int tn = 0; tn < 4; ++tn) {
                const int cg = col0 + int(sg_n) * 32 + tn * 8 + int(fn);
                if (cg < ncols)     y[ulong(cg) * ulong(n_out) + ulong(lrow)] = acc[tm][tn][0];
                if (cg + 1 < ncols) y[ulong(cg + 1) * ulong(n_out) + ulong(lrow)] = acc[tm][tn][1];
            }
        }
    }
}

kernel void df2_gemm_bf16(constant Df2Args& a [[buffer(0)]], uint grp [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const int row_g = int(grp) * 4 + int(sg);
    if (row_g >= a.n[7]) return;

    const int seg = df2_pick_seg(a, row_g);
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
        const float4 wf = float4(df2_bf16f(u.x), df2_bf16f(u.y), df2_bf16f(u.z), df2_bf16f(u.w));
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
// Top-16 Streaming + Candidate Selector Walk (<= 8 KiB TG memory)
// ============================================================================

kernel void df2_topk_part(constant Df2Args& a [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float wv[8];
    threadgroup int wi[8], wt[8];

    const int n = a.n[0];
    const int stride = (a.n[1] > 0) ? a.n[1] : n;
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

    device const float* lrow = static_cast<device const float*>(a.p[0]) + ulong(row) * ulong(stride);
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
        df2_topk_step3(v, id, who, 16);
        df2_topk_step3(v, id, who, 8);
        df2_topk_step3(v, id, who, 4);
        df2_topk_step3(v, id, who, 2);
        df2_topk_step3(v, id, who, 1);
        if (lane == 0u) {
            wv[warp] = v;
            wi[warp] = id;
            wt[warp] = who;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w) {
            if (df2_better(wv[w], wi[w], bv, bi)) {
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

kernel void df2_topk_merge(constant Df2Args& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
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
            if (si[i] >= 0 && df2_better(sv[i], si[i], bv, bi)) {
                bv = sv[i];
                bi = si[i];
                bp = i;
            }
        }
        df2_topk_step3(bv, bi, bp, 16);
        df2_topk_step3(bv, bi, bp, 8);
        df2_topk_step3(bv, bi, bp, 4);
        df2_topk_step3(bv, bi, bp, 2);
        df2_topk_step3(bv, bi, bp, 1);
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
                if (df2_better(wv[w], wi[w], v, ix)) {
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

inline float df2_q4row_at(device const uchar* row, int i) {
    device const uchar* blk = row + ulong(i >> 5) * 18ul;
    const float d = df2_load_f16(blk);
    const int j = i & 31;
    const uchar b = blk[2 + (j & 15)];
    return float(((j < 16) ? (b & 15) : (b >> 4)) - 8) * d;
}

template <bool Q4>
kernel void df2_select_kernel(constant Df2Args& a [[buffer(0)]], uint slot [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup int prev;

    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1];
    const float out_mult = a.f[0], softcap = a.f[1];
    device const float* hp = static_cast<device const float*>(a.p[0]) + ulong(slot) * ulong(rows) * ulong(rank);
    device const float* unary = static_cast<device const float*>(a.p[1]) + ulong(slot) * ulong(rows) * ulong(kTopK);
    device const int* tok = static_cast<device const int*>(a.p[2]) + ulong(slot) * ulong(rows) * ulong(kTopK);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]) + ulong(slot);
    device int* out_tok = static_cast<device int*>(a.p[6]) + ulong(slot) * 8ul;
    device float* out_prob = static_cast<device float*>(a.p[7]) + ulong(slot) * 8ul;

    const uint w = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        prev = anc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < rows; ++i) {
        if (Q4) {
            device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
            vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        } else {
            vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && long(t) < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if (Q4) {
                    device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                    for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                } else {
                    device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                        succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                    const ushort4 u0 = sr[0], u1 = sr[1];
                    const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                    const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                    const uint b0 = lane * 8u;
                    const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                    const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                    acc = dot(s0, v0) + dot(s1, v1);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * precise::tanh(s / softcap);
                sc[j] = s;
            }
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
            out_tok[i] = tok[i * kTopK + bj];
            out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (out_tok[i] >= 0 && long(out_tok[i]) < vocab_size) ? out_tok[i] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("df2_select_bf16")]] kernel decltype(df2_select_kernel<false>) df2_select_kernel<false>;
template [[host_name("df2_select_q4")]] kernel decltype(df2_select_kernel<true>) df2_select_kernel<true>;

struct alignas(16) Df2PolyTreeSpec {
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

inline void df2_fill_linear_tree(device Df2PolyTreeSpec* ts, int n) {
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
kernel void df2_select_tree_kernel(constant Df2Args& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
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
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]);
    device int* out_tok = static_cast<device int*>(a.p[6]);
    device float* out_prob = static_cast<device float*>(a.p[7]);
    device Df2PolyTreeSpec* out_tree = static_cast<device Df2PolyTreeSpec*>(a.p[8]);
    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1], max_width = a.n[2];
    const float out_mult = a.f[0], softcap = a.f[1], tree_temp = a.f[2], depth_decay = a.f[3];

    const uint w = tid >> 5u, lane = tid & 31u;
    const bool use_tree = (rows >= 2 && rows <= 7 && tree_temp > 0.0f && max_width >= 2);

    if (!use_tree) {
        if (tid == 0u) {
            int anc = *anchor_tok;
            if (anc < 0 || long(anc) >= vocab_size) anc = 0;
            raw_tok[0] = anc;
            if (out_tree) df2_fill_linear_tree(out_tree, rows + 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < rows; ++i) {
            const int prev = raw_tok[i];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[i * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                        const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) s = softcap * precise::tanh(s / softcap);
                    sc[j] = s;
                }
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
                const int tk = tok[i * kTopK + bj];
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
        raw_tok[0] = anc;
        raw_par[0] = char(-1);
        raw_dep[0] = char(0);
        raw_nch[0] = char(0);
        raw_prob[0] = 1.0f;
        expand_u = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < rows; ++step) {
        const int u = expand_u;
        if (u >= 0) {
            const int s = int(raw_dep[u]);
            const int prev = raw_tok[u];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[s * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                        const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    float val = valid ? (unary[s * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) val = softcap * precise::tanh(val / softcap);
                    sc[j] = val;
                }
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
            int best_u = 0, best_c = 0;
            float best_p = -2.0f;
            for (int ui = 0; ui <= step; ++ui) {
                if (int(raw_dep[ui]) >= rows || int(raw_nch[ui]) >= max_width) continue;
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
            const int v = step + 1;
            const int s_par = int(raw_dep[best_u]);
            cand_used[best_u][best_c] = 1;
            raw_nch[best_u]++;
            int tk = tok[s_par * kTopK + best_c];
            if (tk < 0 || long(tk) >= vocab_size) tk = 0;
            raw_tok[v] = tk;
            raw_par[v] = char(best_u);
            raw_dep[v] = char(s_par + 1);
            raw_nch[v] = char(0);
            raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
            expand_u = (int(raw_dep[v]) < rows && step + 1 < rows) ? v : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const int n_nodes = rows + 1;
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
                if (b > 0) {
                    out_tok[b - 1] = raw_tok[r];
                    out_prob[b - 1] = raw_prob[r];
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
            for (int b = 1; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 1] = raw_tok[r];
                out_prob[b - 1] = raw_prob[r];
            }
        }
    }
}

template [[host_name("df2_select_tree_bf16")]] kernel decltype(df2_select_tree_kernel<false>) df2_select_tree_kernel<false>;
template [[host_name("df2_select_tree_q4")]] kernel decltype(df2_select_tree_kernel<true>) df2_select_tree_kernel<true>;

struct alignas(16) MetalPolyTreeSpec16 {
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
static_assert(sizeof(MetalPolyTreeSpec16) == 448, "MetalPolyTreeSpec16 size mismatch");

inline void df2_fill_linear_tree16(device MetalPolyTreeSpec16* ts, int n) {
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    ts->n = uchar(n);
    ts->is_linear = 1;
    ts->max_branch_slot = 0;
    for (int i = 0; i < 5; ++i) ts->_pad[i] = 0;
    for (int i = 0; i < 8; ++i) ts->_tail_pad[i] = 0;
    for (int b = 0; b < 16; ++b) {
        if (b >= n) {
            ts->parent[b] = char(-1);
            ts->depth[b] = uchar(0);
            ts->branch_slot[b] = char(-1);
            ts->mask[b] = 0u;
            for (int d = 0; d < 16; ++d) ts->anc[b][d] = 0;
            for (int k = 0; k < 3; ++k) ts->gdn_anc[b][k] = char(-1);
            for (int k = 0; k < 3; ++k) ts->ple_anc[b][k] = char(-1);
            continue;
        }
        ts->parent[b] = (b == 0) ? char(-1) : char(b - 1);
        ts->depth[b] = uchar(b);
        ts->branch_slot[b] = char(-1);
        ts->mask[b] = ushort((1u << (b + 1)) - 1u);
        for (int d = 0; d < 16; ++d) ts->anc[b][d] = (d <= b) ? uchar(d) : uchar(0);
        ts->gdn_anc[b][0] = char(b - 3);
        ts->gdn_anc[b][1] = char(b - 2);
        ts->gdn_anc[b][2] = char(b - 1);
        ts->ple_anc[b][0] = char(b - 9);
        ts->ple_anc[b][1] = char(b - 6);
        ts->ple_anc[b][2] = char(b - 3);
    }
}

template <bool Q4>
inline void df2_score_candidates(int prev, int row_idx, int rank, long vocab_size,
                                 float out_mult, float softcap,
                                 device const float* hp, device const float* unary, device const int* tok,
                                 device const ushort* pred_cb, device const ushort* succ_cb,
                                 threadgroup float* vp, threadgroup float* sc, uint tid) {
    const uint w = tid >> 5u, lane = tid & 31u;
    if (Q4) {
        device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
        vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(row_idx) * ulong(rank) + ulong(tid)];
    } else {
        vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) *
                  hp[ulong(row_idx) * ulong(rank) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
        const int t = tok[row_idx * kTopK + j];
        const bool valid = t >= 0 && long(t) < vocab_size;
        float acc = 0.0f;
        if (valid) {
            if (Q4) {
                device const uchar* sr =
                    reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
            } else {
                device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                    succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                const ushort4 u0 = sr[0], u1 = sr[1];
                const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                const uint b0 = lane * 8u;
                const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                acc = dot(s0, v0) + dot(s1, v1);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float val = valid ? (unary[row_idx * kTopK + j] * out_mult + acc) : -INFINITY;
            if (valid && softcap > 0.0f) val = softcap * precise::tanh(val / softcap);
            sc[j] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool Q4>
kernel void df2_select_tree16_kernel(constant Df2Args& a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup float cand_prob[16][kTopK];
    threadgroup uchar cand_used[16][kTopK];
    threadgroup int raw_tok[16];
    threadgroup char raw_par[16];
    threadgroup uchar raw_dep[16];
    threadgroup uchar raw_nch[16];
    threadgroup float raw_prob[16];
    threadgroup int expand_u;
    threadgroup int n_actual;
    threadgroup uchar ch[16][16];
    threadgroup uchar ch_cnt[16];
    threadgroup uchar stk[16];
    threadgroup uchar dfs_to_raw[16];
    threadgroup uchar raw_to_dfs[16];

    device const float* hp = static_cast<device const float*>(a.p[0]);
    device const float* unary = static_cast<device const float*>(a.p[1]);
    device const int* tok = static_cast<device const int*>(a.p[2]);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]);
    device int* out_tok = static_cast<device int*>(a.p[6]);
    device float* out_prob = static_cast<device float*>(a.p[7]);
    device MetalPolyTreeSpec16* out_tree = static_cast<device MetalPolyTreeSpec16*>(a.p[8]);
    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1], max_width = a.n[2], target_nodes = a.n[3];
    const float out_mult = a.f[0], softcap = a.f[1], tree_temp = a.f[2], depth_decay = a.f[3];

    const bool use_tree = (rows >= 2 && rows <= 7 && target_nodes >= 2 && tree_temp > 0.0f && max_width >= 2);

    if (!use_tree) {
        const int lin_rows = clamp(min(rows, max(0, target_nodes - 1)), 0, 7);
        if (tid == 0u) {
            int anc = *anchor_tok;
            if (anc < 0 || long(anc) >= vocab_size) anc = 0;
            raw_tok[0] = anc;
            if (out_tree) df2_fill_linear_tree16(out_tree, lin_rows + 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < lin_rows; ++i) {
            df2_score_candidates<Q4>(raw_tok[i], i, rank, vocab_size, out_mult, softcap,
                                     hp, unary, tok, pred_cb, succ_cb, vp, sc, tid);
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
                const int tk = tok[i * kTopK + bj];
                out_tok[i] = tk;
                out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
                if (i + 1 < 16) raw_tok[i + 1] = (tk >= 0 && long(tk) < vocab_size) ? tk : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            for (int i = lin_rows; i < 16; ++i) {
                out_tok[i] = 0;
                out_prob[i] = 0.0f;
            }
        }
        return;
    }

    const int clamped_target = clamp(target_nodes, 2, 16);
    const int max_drafts_to_add = clamped_target - 1;
    const int width_cap = clamp(max_width, 2, 4);

    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        raw_tok[0] = anc;
        raw_par[0] = char(-1);
        raw_dep[0] = uchar(0);
        raw_nch[0] = uchar(0);
        raw_prob[0] = 1.0f;
        expand_u = 0;
        n_actual = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < max_drafts_to_add; ++step) {
        const int u = expand_u;
        if (u >= 0) {
            df2_score_candidates<Q4>(raw_tok[u], int(raw_dep[u]), rank, vocab_size, out_mult, softcap,
                                     hp, unary, tok, pred_cb, succ_cb, vp, sc, tid);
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
            int best_u = -1, best_c = -1;
            float best_p = -0.5f;
            const int cur_n = n_actual;
            for (int ui = 0; ui < cur_n; ++ui) {
                if (int(raw_dep[ui]) >= rows || int(raw_nch[ui]) >= width_cap) continue;
                for (int j = 0; j < kTopK; ++j) {
                    if (cand_used[ui][j]) continue;
                    const float p = cand_prob[ui][j];
                    if (p >= 0.0f && p > best_p) {
                        best_p = p;
                        best_u = ui;
                        best_c = j;
                    }
                }
            }
            if (best_u < 0) {
                expand_u = -1;
            } else {
                const int v = cur_n;
                const int s_par = int(raw_dep[best_u]);
                cand_used[best_u][best_c] = 1;
                raw_nch[best_u]++;
                int tk = tok[s_par * kTopK + best_c];
                if (tk < 0 || long(tk) >= vocab_size) tk = 0;
                raw_tok[v] = tk;
                raw_par[v] = char(best_u);
                raw_dep[v] = uchar(s_par + 1);
                raw_nch[v] = uchar(0);
                raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
                n_actual = v + 1;
                expand_u = (int(raw_dep[v]) < rows && step + 1 < max_drafts_to_add) ? v : -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_actual <= step + 1) break;
    }

    if (tid == 0u) {
        const int n_nodes = n_actual;
        for (int i = 0; i < 16; ++i) ch_cnt[i] = 0;
        for (int r = 1; r < n_nodes; ++r) {
            const int p = int(raw_par[r]);
            ch[p][ch_cnt[p]++] = uchar(r);
        }
        // Order each parent's children by descending probability (stable on index)
        for (int p = 0; p < n_nodes; ++p) {
            const int cnt = int(ch_cnt[p]);
            for (int i = 1; i < cnt; ++i) {
                const uchar key = ch[p][i];
                const float kp = raw_prob[int(key)];
                int j = i - 1;
                while (j >= 0 && raw_prob[int(ch[p][j])] < kp) {
                    ch[p][j + 1] = ch[p][j];
                    --j;
                }
                ch[p][j + 1] = key;
            }
        }
        int top = 0, n_dfs = 0;
        stk[top++] = 0;
        while (top > 0) {
            const int r = int(stk[--top]);
            raw_to_dfs[r] = uchar(n_dfs);
            dfs_to_raw[n_dfs] = uchar(r);
            ++n_dfs;
            for (int i = int(ch_cnt[r]) - 1; i >= 0; --i) stk[top++] = ch[r][i];
        }
        if (out_tree) {
            out_tree->n = uchar(n_dfs);
            for (int i = 0; i < 5; ++i) out_tree->_pad[i] = 0;
            for (int i = 0; i < 8; ++i) out_tree->_tail_pad[i] = 0;
            int next_bslot = 0;
            int is_lin = 1;
            for (int b = 0; b < 16; ++b) {
                if (b >= n_dfs) {
                    out_tree->parent[b] = char(-1);
                    out_tree->depth[b] = uchar(0);
                    out_tree->branch_slot[b] = char(-1);
                    out_tree->mask[b] = 0u;
                    for (int d = 0; d < 16; ++d) out_tree->anc[b][d] = 0;
                    for (int k = 0; k < 3; ++k) out_tree->gdn_anc[b][k] = char(-1);
                    for (int k = 0; k < 3; ++k) out_tree->ple_anc[b][k] = char(-1);
                    continue;
                }
                const int r = int(dfs_to_raw[b]);
                if (b > 0) {
                    out_tok[b - 1] = raw_tok[r];
                    out_prob[b - 1] = raw_prob[r];
                }
                const char par = (b == 0) ? char(-1) : char(raw_to_dfs[int(raw_par[r])]);
                const int dep = (b == 0) ? 0 : (int(out_tree->depth[int(par)]) + 1);
                out_tree->parent[b] = par;
                out_tree->depth[b] = uchar(dep);
                if (b > 0 && int(par) != b - 1) is_lin = 0;
                out_tree->branch_slot[b] = (int(ch_cnt[r]) >= 2) ? char(next_bslot++) : char(-1);
                if (b == 0) {
                    out_tree->mask[0] = 1u;
                    out_tree->anc[0][0] = 0;
                    for (int d = 1; d < 16; ++d) out_tree->anc[0][d] = 0;
                } else {
                    out_tree->mask[b] = ushort(out_tree->mask[int(par)] | (1u << b));
                    for (int d = 0; d < dep; ++d) out_tree->anc[b][d] = out_tree->anc[int(par)][d];
                    out_tree->anc[b][dep] = uchar(b);
                    for (int d = dep + 1; d < 16; ++d) out_tree->anc[b][d] = 0;
                }
                out_tree->gdn_anc[b][0] = (dep >= 3) ? char(out_tree->anc[b][dep - 3]) : char(dep - 3);
                out_tree->gdn_anc[b][1] = (dep >= 2) ? char(out_tree->anc[b][dep - 2]) : char(dep - 2);
                out_tree->gdn_anc[b][2] = (dep >= 1) ? char(out_tree->anc[b][dep - 1]) : char(dep - 1);
                out_tree->ple_anc[b][0] = (dep >= 9) ? char(out_tree->anc[b][dep - 9]) : char(dep - 9);
                out_tree->ple_anc[b][1] = (dep >= 6) ? char(out_tree->anc[b][dep - 6]) : char(dep - 6);
                out_tree->ple_anc[b][2] = (dep >= 3) ? char(out_tree->anc[b][dep - 3]) : char(dep - 3);
            }
            out_tree->is_linear = uchar(is_lin);
            out_tree->max_branch_slot = uchar(next_bslot);
        } else {
            for (int b = 1; b < n_dfs; ++b) {
                const int r = int(dfs_to_raw[b]);
                out_tok[b - 1] = raw_tok[r];
                out_prob[b - 1] = raw_prob[r];
            }
        }
        for (int i = max(0, n_dfs - 1); i < 16; ++i) {
            out_tok[i] = 0;
            out_prob[i] = 0.0f;
        }
    }
}

template [[host_name("df2_select_tree16_bf16")]] kernel decltype(df2_select_tree16_kernel<false>) df2_select_tree16_kernel<false>;
template [[host_name("df2_select_tree16_q4")]] kernel decltype(df2_select_tree16_kernel<true>) df2_select_tree16_kernel<true>;

// Batched candidate selector walk: 1 TG per request (grid = {n_reqs, 1, 1}, 256 threads/TG).
template <bool Q4>
kernel void df2_select_batch_kernel(constant Df2Args& a [[buffer(0)]],
                                    uint req [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float vp[256];
    threadgroup float sc[kTopK];
    threadgroup int prev;

    const long vocab_size = a.i64[0];
    const int rank = a.n[0], rows = a.n[1];
    const float out_mult = a.f[0], softcap = a.f[1];
    const ulong r_idx = ulong(req);

    device const float* hp = static_cast<device const float*>(a.p[0]) + r_idx * ulong(rows) * ulong(rank);
    device const float* unary = static_cast<device const float*>(a.p[1]) + r_idx * ulong(rows) * ulong(kTopK);
    device const int* tok = static_cast<device const int*>(a.p[2]) + r_idx * ulong(rows) * ulong(kTopK);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]) + r_idx * 4ul;
    device int* out_base = static_cast<device int*>(a.p[6]) + r_idx * 32ul;
    device int* out_tok = out_base;
    device float* out_prob = reinterpret_cast<device float*>(out_base) + 16ul;

    const uint w = tid >> 5u, lane = tid & 31u;
    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        prev = anc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = 0; i < rows; ++i) {
        if (Q4) {
            device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
            vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        } else {
            vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
            const int t = tok[i * kTopK + j];
            const bool valid = t >= 0 && long(t) < vocab_size;
            float acc = 0.0f;
            if (valid) {
                if (Q4) {
                    device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                    for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                } else {
                    device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                        succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                    const ushort4 u0 = sr[0], u1 = sr[1];
                    const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                    const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                    const uint b0 = lane * 8u;
                    const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                    const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                    acc = dot(s0, v0) + dot(s1, v1);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                if (valid && softcap > 0.0f) s = softcap * precise::tanh(s / softcap);
                sc[j] = s;
            }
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
            out_tok[i] = tok[i * kTopK + bj];
            out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
            prev = (out_tok[i] >= 0 && long(out_tok[i]) < vocab_size) ? out_tok[i] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("df2_select_batch_bf16")]] kernel decltype(df2_select_batch_kernel<false>) df2_select_batch_kernel<false>;
template [[host_name("df2_select_batch_q4")]] kernel decltype(df2_select_batch_kernel<true>) df2_select_batch_kernel<true>;

struct Df2MiniTreeParams {
    float tree_temp;
    float depth_decay;
    int tree_m;
    int max_width;
};
static_assert(sizeof(Df2MiniTreeParams) == 16, "Df2MiniTreeParams size mismatch");

// Batched mini-tree selector: 1 TG per request (grid = {n_reqs, 1, 1}, 256 threads/TG).
// Bounds each tree to kMaxN = 8 (tree_m in [4, 6]), max_width in [1, 2], max_branch_nodes <= 2.
template <bool Q4>
kernel void df2_select_mini_tree_batch_kernel(constant Df2Args& a [[buffer(0)]],
                                              uint req [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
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
    threadgroup int n_actual;
    threadgroup int n_branch_nodes;
    threadgroup int ch[8][8];
    threadgroup int ch_cnt[8];
    threadgroup int stk[8];
    threadgroup int dfs_to_raw[8];
    threadgroup int raw_to_dfs[8];

    const long vocab_size = a.i64[0];
    const int rank = a.n[0];
    const int nd = a.n[1];
    const float out_mult = a.f[0], softcap = a.f[1];
    const ulong r_idx = ulong(req);

    device const float* hp = static_cast<device const float*>(a.p[0]) + r_idx * ulong(nd) * ulong(rank);
    device const float* unary = static_cast<device const float*>(a.p[1]) + r_idx * ulong(nd) * ulong(kTopK);
    device const int* tok = static_cast<device const int*>(a.p[2]) + r_idx * ulong(nd) * ulong(kTopK);
    device const ushort* pred_cb = static_cast<device const ushort*>(a.p[3]);
    device const ushort* succ_cb = static_cast<device const ushort*>(a.p[4]);
    device const int* anchor_tok = static_cast<device const int*>(a.p[5]) + r_idx * 4ul;
    device int* out_base = static_cast<device int*>(a.p[6]) + r_idx * 32ul;
    device int* out_tok = out_base;
    device float* out_prob = reinterpret_cast<device float*>(out_base) + 16ul;
    device Df2PolyTreeSpec* out_tree =
        a.p[7] ? (static_cast<device Df2PolyTreeSpec*>(a.p[7]) + r_idx) : nullptr;
    device const Df2MiniTreeParams* params = static_cast<device const Df2MiniTreeParams*>(a.p[8]);

    const int tree_m = clamp(params->tree_m, 4, 6);
    const int max_width = clamp(params->max_width, 1, 2);
    const float tree_temp = params->tree_temp;
    const float depth_decay = params->depth_decay;
    const int n_tree_drafts = min(tree_m - 1, 7);
    const int max_depth = min(nd, n_tree_drafts);

    const uint w = tid >> 5u, lane = tid & 31u;
    const bool use_tree = (nd >= 2 && n_tree_drafts >= 2 && tree_temp > 0.0f && max_width >= 2);

    if (!use_tree) {
        const int lin_rows = max(0, max_depth);
        if (tid == 0u) {
            int anc = *anchor_tok;
            if (anc < 0 || long(anc) >= vocab_size) anc = 0;
            raw_tok[0] = anc;
            if (out_tree) df2_fill_linear_tree(out_tree, lin_rows + 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < lin_rows; ++i) {
            const int prev = raw_tok[i];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(i) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[i * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                        const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) s = softcap * precise::tanh(s / softcap);
                    sc[j] = s;
                }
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
                const int tk = tok[i * kTopK + bj];
                out_tok[i] = tk;
                out_prob[i] = z > 0.0f ? (1.0f / z) : 0.0f;
                if (i + 1 < 8) raw_tok[i + 1] = (tk >= 0 && long(tk) < vocab_size) ? tk : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            for (int i = lin_rows; i < 16; ++i) {
                out_tok[i] = 0;
                out_prob[i] = 0.0f;
            }
        }
        return;
    }

    if (tid == 0u) {
        int anc = *anchor_tok;
        if (anc < 0 || long(anc) >= vocab_size) anc = 0;
        raw_tok[0] = anc;
        raw_par[0] = char(-1);
        raw_dep[0] = char(0);
        raw_nch[0] = char(0);
        raw_prob[0] = 1.0f;
        expand_u = 0;
        n_actual = 1;
        n_branch_nodes = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_tree_t = 1.0f / tree_temp;
    for (int step = 0; step < n_tree_drafts; ++step) {
        const int u = expand_u;
        if (u >= 0) {
            const int s = int(raw_dep[u]);
            const int prev = raw_tok[u];
            if (Q4) {
                device const uchar* pr = reinterpret_cast<device const uchar*>(pred_cb) + ulong(prev) * ulong((rank >> 5) * 18);
                vp[tid] = df2_q4row_at(pr, int(tid)) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            } else {
                vp[tid] = df2_bf16f(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]) * hp[ulong(s) * ulong(rank) + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(w) * 2; j < int(w) * 2 + 2; ++j) {
                const int t = tok[s * kTopK + j];
                const bool valid = t >= 0 && long(t) < vocab_size;
                float acc = 0.0f;
                if (valid) {
                    if (Q4) {
                        device const uchar* sr = reinterpret_cast<device const uchar*>(succ_cb) + ulong(t) * ulong((rank >> 5) * 18);
                        for (int e = 0; e < 8; ++e) acc = fma(df2_q4row_at(sr, int(lane) * 8 + e), vp[lane * 8u + uint(e)], acc);
                    } else {
                        device const ushort4* sr = reinterpret_cast<device const ushort4*>(
                            succ_cb + ulong(t) * ulong(rank) + ulong(lane) * 8ul);
                        const ushort4 u0 = sr[0], u1 = sr[1];
                        const float4 s0 = float4(df2_bf16f(u0.x), df2_bf16f(u0.y), df2_bf16f(u0.z), df2_bf16f(u0.w));
                        const float4 s1 = float4(df2_bf16f(u1.x), df2_bf16f(u1.y), df2_bf16f(u1.z), df2_bf16f(u1.w));
                        const uint b0 = lane * 8u;
                        const float4 v0 = float4(vp[b0], vp[b0 + 1u], vp[b0 + 2u], vp[b0 + 3u]);
                        const float4 v1 = float4(vp[b0 + 4u], vp[b0 + 5u], vp[b0 + 6u], vp[b0 + 7u]);
                        acc = dot(s0, v0) + dot(s1, v1);
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0u) {
                    float val = valid ? (unary[s * kTopK + j] * out_mult + acc) : -INFINITY;
                    if (valid && softcap > 0.0f) val = softcap * precise::tanh(val / softcap);
                    sc[j] = val;
                }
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
            int best_u = -1, best_c = -1;
            float best_p = -1.0f;
            const int cur_n = n_actual;
            for (int ui = 0; ui < cur_n; ++ui) {
                if (int(raw_dep[ui]) >= max_depth || int(raw_nch[ui]) >= max_width ||
                    (int(raw_nch[ui]) == 1 && n_branch_nodes >= 2)) {
                    continue;
                }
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
            if (best_u < 0) {
                expand_u = -1;
            } else {
                const int v = cur_n;
                const int s_par = int(raw_dep[best_u]);
                if (int(raw_nch[best_u]) == 1) ++n_branch_nodes;
                cand_used[best_u][best_c] = 1;
                raw_nch[best_u]++;
                int tk = tok[s_par * kTopK + best_c];
                if (tk < 0 || long(tk) >= vocab_size) tk = 0;
                raw_tok[v] = tk;
                raw_par[v] = char(best_u);
                raw_dep[v] = char(s_par + 1);
                raw_nch[v] = char(0);
                raw_prob[v] = best_p > 0.0f ? best_p : 0.0f;
                n_actual = v + 1;
                expand_u = (int(raw_dep[v]) < max_depth && step + 1 < n_tree_drafts) ? v : -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (n_actual <= step + 1) break;
    }

    if (tid == 0u) {
        const int n_nodes = n_actual;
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
                if (b > 0) {
                    out_tok[b - 1] = raw_tok[r];
                    out_prob[b - 1] = raw_prob[r];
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
            for (int b = 1; b < n_nodes; ++b) {
                const int r = dfs_to_raw[b];
                out_tok[b - 1] = raw_tok[r];
                out_prob[b - 1] = raw_prob[r];
            }
        }
        for (int b = n_nodes; b <= 16; ++b) {
            out_tok[b - 1] = 0;
            out_prob[b - 1] = 0.0f;
        }
    }
}

template [[host_name("df2_select_mini_tree_batch_bf16")]]
kernel decltype(df2_select_mini_tree_batch_kernel<false>) df2_select_mini_tree_batch_kernel<false>;
template [[host_name("df2_select_mini_tree_batch_q4")]]
kernel decltype(df2_select_mini_tree_batch_kernel<true>) df2_select_mini_tree_batch_kernel<true>;

// Gather arbitrary batch context rows `row_map[0..C-1]` from batch_taps_dev into contiguous [C, tap_n].
kernel void df2_gather_taps_rows(constant Df2Args& a [[buffer(0)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const int tap_n = a.n[0];
    const int i = int(tg.x) * 256 + int(tid);
    if (i >= tap_n) return;
    const int r = int(tg.y);
    device const float* src = static_cast<device const float*>(a.p[0]);
    device const int* row_map = static_cast<device const int*>(a.p[1]);
    device float* dst = static_cast<device float*>(a.p[2]);
    const int src_row = row_map[r];
    dst[ulong(r) * ulong(tap_n) + ulong(i)] = src[ulong(src_row) * ulong(tap_n) + ulong(i)];
}
