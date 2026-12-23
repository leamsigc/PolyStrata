// metal/src/poly/qwen4.metal - Native Metal kernels for Qwen4 (general.architecture == "qwen4exp").
// Mirrors engine/src/poly/qwen4.cu for Apple Silicon (Metal).
#include <metal_stdlib>
using namespace metal;

struct Q4Args {
    device void* p[15];
    device const void* pfx_p[4];
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pfx_len;
    int pfx_blocks;
    int pad;
};
static_assert(sizeof(Q4Args) == 272, "Q4Args size mismatch");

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

static inline int q4_path_at(ulong lo, ulong hi, int step) {
    const ulong w = (step < 8) ? lo : hi;
    const uint sh = uint((step & 7) * 8);
    return int(char((w >> sh) & 0xFFul));
}

struct Q4GdnSeqsArgs {
    device void* p[10];
    device void* state[64];
    device void* snap[64];
    ulong stride;
    int first[64];
    int rows[64];
    int s_dim;
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    int snap_fmt;
};
static_assert(sizeof(Q4GdnSeqsArgs) == 1656, "Q4GdnSeqsArgs size mismatch");

constant int kIdxRawRing = 128;
constant int kQsaChunk = 64;
constant float kHalfMax = 65504.0f;

inline float q4_sig(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float4 q4_sig4(float4 x) { return 1.0f / (1.0f + exp(-x)); }

inline float q8_1_finite(float v) {
    return abs(v) > kHalfMax ? copysign(kHalfMax, v) : v;
}

inline void q8_put(device uchar* row_q, int elem_idx, float xi) {
    const float amax = simd_max(abs(xi));
    float sum = xi;
    for (uint k = 16u; k > 0u; k >>= 1u) sum += simd_shuffle_xor(sum, k);
    const float d = q8_1_finite(amax / 127.0f);
    char q = 0;
    if (amax != 0.0f && d != 0.0f) {
        const float rq = round(xi / d);
        q = char(clamp(rq, -127.0f, 127.0f));
    }
    device uchar* blk = row_q + ulong(elem_idx >> 5) * 36ul;
    reinterpret_cast<device char*>(blk + 4)[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        reinterpret_cast<device half*>(blk)[0] = half(d);
        reinterpret_cast<device half*>(blk)[1] = half(q8_1_finite(sum));
    }
}

// 8-lane sub-warp Q8_1 quantization: 8 consecutive lanes hold 4 consecutive floats each (32 floats = 1 Q8_1 block).
inline void q8_put4(device uchar* row_q, uint blk_idx, uint lane8, float4 y) {
    const float4 ay = abs(y);
    float amax = max(max(ay.x, ay.y), max(ay.z, ay.w));
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    float sum = (y.x + y.y) + (y.z + y.w);
    sum += simd_shuffle_xor(sum, 4u);
    sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 1u);
    const float d = q8_1_finite(amax / 127.0f);
    char4 q = char4(0);
    if (amax != 0.0f && d != 0.0f) {
        const float inv_d = 1.0f / d;
        const float4 rq = round(y * inv_d);
        q = char4(clamp(rq, float4(-127.0f), float4(127.0f)));
    }
    device uchar* blk = row_q + ulong(blk_idx) * 36ul;
    reinterpret_cast<device char4*>(blk + 4)[lane8] = q;
    if (lane8 == 0u) {
        reinterpret_cast<device half2*>(blk)[0] = half2(half(d), half(q8_1_finite(sum)));
    }
}

inline float block_sum_128(float v, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) part[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1] + part[2] + part[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float block_sum_256(float v, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) part[warp] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline ushort q4_snap_pack_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

#ifdef STRATA_GDN_BF16
inline float q4_gdn_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16u);
}
template <bool STATE_BF16>
inline float q4_gdn_state_load(device const float* base, ulong off) {
    if constexpr (STATE_BF16) {
        return q4_gdn_bf16_to_f32(reinterpret_cast<device const ushort*>(base)[off]);
    } else {
        return base[off];
    }
}
template <bool STATE_BF16>
inline void q4_gdn_state_store(device float* base, ulong off, float v) {
    if constexpr (STATE_BF16) {
        reinterpret_cast<device ushort*>(base)[off] = q4_snap_pack_bf16(v);
    } else {
        base[off] = v;
    }
}
#else
template <bool STATE_BF16>
inline float q4_gdn_state_load(device const float* base, ulong off) {
    return base[off];
}
template <bool STATE_BF16>
inline void q4_gdn_state_store(device float* base, ulong off, float v) {
    base[off] = v;
}
#endif

inline ushort q4_snap_pack_f16(float v, thread bool& ovf) {
    if (!(v >= -kHalfMax && v <= kHalfMax)) {
        ovf = true;
        v = isnan(v) ? 0.0f : (v > 0.0f ? kHalfMax : -kHalfMax);
    }
    return as_type<ushort>(half(v));
}

inline void q4_snap_mark_ovf(device void* ovf_ptr) {
    if (ovf_ptr) {
        atomic_fetch_or_explicit(static_cast<device atomic_uint*>(ovf_ptr), 1u, memory_order_relaxed);
    }
}

inline device void* snap_slot_of(device void* snap, ulong stride, uint snaps, int row, int snap_fmt) {
    if (!snap || row < 0 || row >= 32 || !((snaps >> uint(row)) & 1u)) return nullptr;
    const ulong slot_elems = ulong(popcount(snaps & ((1u << uint(row)) - 1u))) * stride;
    const ulong eb = (snap_fmt == 0) ? 4ul : 2ul;
    return static_cast<device uchar*>(snap) + slot_elems * eb;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
kernel void q4_gr_norm_kernel(constant Q4Args& a [[buffer(0)]],
                              uint b [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    const ulong w_off = ulong(c) * ulong(n_embd);

    device float* r_row = static_cast<device float*>(a.p[0]) + row_off;
    device const float* wn = static_cast<device const float*>(a.p[3]) + w_off;
    device float* xn_row = static_cast<device float*>(a.p[4]) + row_off;

    float gw = 0.0f;
    device const float* bo = nullptr;
    if (WRITE_PREV) {
        device const float* prev_inject = static_cast<device const float*>(a.p[2]);
        gw = 2.0f * q4_sig(prev_inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
        bo = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    }

    device uchar* q_base = nullptr;
    if (QUANT) {
        q_base = static_cast<device uchar*>(a.p[5]) +
                 (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd >> 5) * 36ul;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        float cached[8];
        int k = 0;
        for (int i = int(tid); i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if (WRITE_PREV) {
                v = fma(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fma(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part, tid);
        const float inv = rsqrt(total_ss / float(n_embd) + eps);
        k = 0;
        for (int i = int(tid); i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * wn[i];
            xn_row[i] = xi;
            if (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = int(tid); i < n_embd; i += 256) {
        float v = r_row[i];
        if (WRITE_PREV) {
            v = fma(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fma(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part, tid);
    const float inv = rsqrt(total_ss / float(n_embd) + eps);
    for (int i = int(tid); i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * wn[i];
        xn_row[i] = xi;
        if (QUANT) q8_put(q_base, i, xi);
    }
}

template [[host_name("q4_gr_norm_0_0")]] kernel decltype(q4_gr_norm_kernel<false, false>) q4_gr_norm_kernel<false, false>;
template [[host_name("q4_gr_norm_0_1")]] kernel decltype(q4_gr_norm_kernel<false, true>) q4_gr_norm_kernel<false, true>;
template [[host_name("q4_gr_norm_1_0")]] kernel decltype(q4_gr_norm_kernel<true, false>) q4_gr_norm_kernel<true, false>;
template [[host_name("q4_gr_norm_1_1")]] kernel decltype(q4_gr_norm_kernel<true, true>) q4_gr_norm_kernel<true, true>;

template <uint NW>
inline float q4_gr_reduce_tg(float4 ss4, threadgroup float* part, uint tid) {
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;
    const float ss = simd_sum((ss4.x + ss4.y) + (ss4.z + ss4.w));
    if (lane == 0u) part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
#pragma clang loop unroll(full)
    for (uint w = 0u; w < NW; ++w) tot += part[w];
    return tot;
}

// Vectorized float4 GR RMSNorm (+ optional fused residual write + optional 8-lane sub-warp Q8_1 quantization).
// Requires n_embd % 4 == 0 (and n_embd % 32 == 0 when QUANT == true), 16-byte aligned float buffers, 4-byte aligned xq.
// Grid: {rows * hc, 1, 1}, Threads: 256 (8 SIMD groups).
template <bool WRITE_PREV, bool QUANT>
kernel void q4_gr_norm_vec4_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint b [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const uint n4 = uint(n_embd) >> 2u;
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off4 = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n4);
    const ulong w_off4 = ulong(c) * ulong(n4);

    device float4* r4 = static_cast<device float4*>(a.p[0]) + row_off4;
    device const float4* wn4 = static_cast<device const float4*>(a.p[3]) + w_off4;
    device float4* xn4 = static_cast<device float4*>(a.p[4]) + row_off4;

    float gw = 0.0f;
    device const float4* bo4 = nullptr;
    if (WRITE_PREV) {
        device const float* prev_inject = static_cast<device const float*>(a.p[2]);
        gw = 2.0f * q4_sig(prev_inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
        bo4 = static_cast<device const float4*>(a.p[1]) + ulong(t) * ulong(n4);
    }

    device uchar* q_base = nullptr;
    if (QUANT) {
        q_base = static_cast<device uchar*>(a.p[5]) +
                 (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd >> 5) * 36ul;
    }

    const uint lane8 = tid & 7u;
    float4 ss4 = float4(0.0f);
    if (n4 <= 1024u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            float4 v = r4[i4];
            if (WRITE_PREV) {
                v = fma(bo4[i4], gw, v);
                r4[i4] = v;
            }
            cached[k] = v;
            ss4 = fma(v, v, ss4);
        }
        const float total_ss = q4_gr_reduce_tg<8u>(ss4, part, tid);
        const float inv = rsqrt(total_ss / float(n_embd) + eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 xi = (cached[k] * inv) * wn4[i4];
            xn4[i4] = xi;
            if (QUANT) q8_put4(q_base, i4 >> 3u, lane8, xi);
        }
        return;
    }

    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = r4[i4];
        if (WRITE_PREV) {
            v = fma(bo4[i4], gw, v);
            r4[i4] = v;
        }
        ss4 = fma(v, v, ss4);
    }
    const float total_ss = q4_gr_reduce_tg<8u>(ss4, part, tid);
    const float inv = rsqrt(total_ss / float(n_embd) + eps);
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 xi = (r4[i4] * inv) * wn4[i4];
        xn4[i4] = xi;
        if (QUANT) q8_put4(q_base, i4 >> 3u, lane8, xi);
    }
}

template [[host_name("q4_gr_norm_vec4_0_0")]] kernel decltype(q4_gr_norm_vec4_kernel<false, false>) q4_gr_norm_vec4_kernel<false, false>;
template [[host_name("q4_gr_norm_vec4_0_1")]] kernel decltype(q4_gr_norm_vec4_kernel<false, true>)  q4_gr_norm_vec4_kernel<false, true>;
template [[host_name("q4_gr_norm_vec4_1_0")]] kernel decltype(q4_gr_norm_vec4_kernel<true, false>)  q4_gr_norm_vec4_kernel<true, false>;
template [[host_name("q4_gr_norm_vec4_1_1")]] kernel decltype(q4_gr_norm_vec4_kernel<true, true>)   q4_gr_norm_vec4_kernel<true, true>;

// Vectorized float4 GR norm directly emitting FP16 halves to mq (eliminates poly_tohalf on gr_xn_)
// and optionally skipping gr_xn_ FP32 writes when NO_XN == true (writing 1/rms to inv_out[b]).
// Grid: {rows * hc, 1, 1}, Threads: 256.
template <bool WRITE_PREV, bool NO_XN>
kernel void q4_gr_norm_half_vec4_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint b [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const uint n4 = uint(n_embd) >> 2u;
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off4 = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n4);
    const ulong w_off4 = ulong(c) * ulong(n4);

    device float4* r4 = static_cast<device float4*>(a.p[0]) + row_off4;
    device const float4* wn4 = static_cast<device const float4*>(a.p[3]) + w_off4;
    device float4* xn4 = NO_XN ? nullptr : (static_cast<device float4*>(a.p[4]) + row_off4);
    device half4* mq4 = static_cast<device half4*>(a.p[5]) + row_off4;

    float gw = 0.0f;
    device const float4* bo4 = nullptr;
    if (WRITE_PREV) {
        device const float* prev_inject = static_cast<device const float*>(a.p[2]);
        gw = 2.0f * q4_sig(prev_inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
        bo4 = static_cast<device const float4*>(a.p[1]) + ulong(t) * ulong(n4);
    }

    float4 ss4 = float4(0.0f);
    if (n4 <= 1024u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            float4 v = r4[i4];
            if (WRITE_PREV) {
                v = fma(bo4[i4], gw, v);
                r4[i4] = v;
            }
            cached[k] = v;
            ss4 = fma(v, v, ss4);
        }
        const float total_ss = q4_gr_reduce_tg<8u>(ss4, part, tid);
        const float inv = rsqrt(total_ss / float(n_embd) + eps);
        if (NO_XN && tid == 0u) static_cast<device float*>(a.p[6])[b] = inv;
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 xi = (cached[k] * inv) * wn4[i4];
            if (!NO_XN) xn4[i4] = xi;
            mq4[i4] = half4(xi);
        }
        return;
    }

    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = r4[i4];
        if (WRITE_PREV) {
            v = fma(bo4[i4], gw, v);
            r4[i4] = v;
        }
        ss4 = fma(v, v, ss4);
    }
    const float total_ss = q4_gr_reduce_tg<8u>(ss4, part, tid);
    const float inv = rsqrt(total_ss / float(n_embd) + eps);
    if (NO_XN && tid == 0u) static_cast<device float*>(a.p[6])[b] = inv;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        const float4 xi = (r4[i4] * inv) * wn4[i4];
        if (!NO_XN) xn4[i4] = xi;
        mq4[i4] = half4(xi);
    }
}

template [[host_name("q4_gr_norm_half_vec4_0_0")]] kernel decltype(q4_gr_norm_half_vec4_kernel<false, false>) q4_gr_norm_half_vec4_kernel<false, false>;
template [[host_name("q4_gr_norm_half_vec4_0_1")]] kernel decltype(q4_gr_norm_half_vec4_kernel<false, true>)  q4_gr_norm_half_vec4_kernel<false, true>;
template [[host_name("q4_gr_norm_half_vec4_1_0")]] kernel decltype(q4_gr_norm_half_vec4_kernel<true, false>)  q4_gr_norm_half_vec4_kernel<true, false>;
template [[host_name("q4_gr_norm_half_vec4_1_1")]] kernel decltype(q4_gr_norm_half_vec4_kernel<true, true>)   q4_gr_norm_half_vec4_kernel<true, true>;

kernel void q4_gr_write_kernel(constant Q4Args& a [[buffer(0)]],
                               uint b [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    device const float* inject = static_cast<device const float*>(a.p[2]);
    const float gw = 2.0f * q4_sig(inject[ulong(t) * ulong(hc) + ulong(c)] / float(hc));
    device float* r_row = static_cast<device float*>(a.p[0]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    device const float* bo = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    for (int i = int(tid); i < n_embd; i += 256) {
        r_row[i] = fma(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
kernel void q4_gr_silu_kernel(constant Q4Args& a [[buffer(0)]],
                              uint t [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int hc_lr = a.n[0];
    const int hc = a.n[1];
    const float inv_hc = 1.0f / float(hc);
    device float* dst = static_cast<device float*>(a.p[1]) + ulong(t) * ulong(hc_lr);
    device const float* src = SPLIT
        ? (static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(hc_lr + hc))
        : static_cast<device const float*>(dst);
    device uchar* q_dst = QUANT
        ? (static_cast<device uchar*>(a.p[2]) + ulong(t) * ulong(hc_lr >> 5) * 36ul)
        : nullptr;

    if (SPLIT) {
        if (int(tid) < hc && a.p[3] != nullptr) {
            static_cast<device float*>(a.p[3])[ulong(t) * ulong(hc) + ulong(tid)] = src[hc_lr + int(tid)];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + int(tid);
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sig(v);
            dst[k] = y;
            if (QUANT) q8_put(q_dst, k, y);
        }
    }
}

template [[host_name("q4_gr_silu_0_0")]] kernel decltype(q4_gr_silu_kernel<false, false>) q4_gr_silu_kernel<false, false>;
template [[host_name("q4_gr_silu_0_1")]] kernel decltype(q4_gr_silu_kernel<false, true>) q4_gr_silu_kernel<false, true>;
template [[host_name("q4_gr_silu_1_0")]] kernel decltype(q4_gr_silu_kernel<true, false>) q4_gr_silu_kernel<true, false>;
template [[host_name("q4_gr_silu_1_1")]] kernel decltype(q4_gr_silu_kernel<true, true>) q4_gr_silu_kernel<true, true>;

template <bool QUANT, int HC_FIXED>
kernel void q4_gr_gate_mean_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint t [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const int n_embd = a.n[0];
    const int H = HC_FIXED > 0 ? HC_FIXED : a.n[1];
    const float inv_hc = 1.0f / float(H);
    const ulong base = ulong(t) * ulong(H) * ulong(n_embd);
    device const float* xn = static_cast<device const float*>(a.p[0]);
    device const float* gate = static_cast<device const float*>(a.p[1]);
    device float* out = static_cast<device float*>(a.p[2]) + ulong(t) * ulong(n_embd);
    device uchar* q_out = QUANT
        ? (static_cast<device uchar*>(a.p[3]) + ulong(t) * ulong(n_embd >> 5) * 36ul)
        : nullptr;

    for (int d = int(tid); d < n_embd; d += 256) {
        float acc = 0.0f;
        for (int c = 0; c < H; ++c) {
            const ulong idx = base + ulong(c) * ulong(n_embd) + ulong(d);
            acc = fma(xn[idx], q4_sig(gate[idx]), acc);
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if (QUANT) q8_put(q_out, d, y);
    }
}

template [[host_name("q4_gr_gate_mean_0_4")]] kernel decltype(q4_gr_gate_mean_kernel<false, 4>) q4_gr_gate_mean_kernel<false, 4>;
template [[host_name("q4_gr_gate_mean_1_4")]] kernel decltype(q4_gr_gate_mean_kernel<true, 4>) q4_gr_gate_mean_kernel<true, 4>;
template [[host_name("q4_gr_gate_mean_0_0")]] kernel decltype(q4_gr_gate_mean_kernel<false, 0>) q4_gr_gate_mean_kernel<false, 0>;
template [[host_name("q4_gr_gate_mean_1_0")]] kernel decltype(q4_gr_gate_mean_kernel<true, 0>) q4_gr_gate_mean_kernel<true, 0>;

// Vectorized float4 GR gate-mean + optional 8-lane sub-warp Q8_1 quantization (requires n_embd % 4 == 0,
// and n_embd % 32 == 0 when QUANT == true, with 16-byte aligned float buffers).
// Grid: {ceil((n_embd / 4) / threads), rows, 1}, Threads: 64 / 128 / 256 (multiple of 32).
template <bool QUANT, int HC_FIXED>
kernel void q4_gr_gate_mean_vec4_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint2 gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd4 = uint(a.n[0]) >> 2u;
    const uint c4 = gid.x;
    if (c4 >= n_embd4) return;
    const ulong t = ulong(gid.y);
    const int H = HC_FIXED > 0 ? HC_FIXED : a.n[1];
    const float inv_hc = 1.0f / float(H);
    const ulong s_stride = ulong(n_embd4);
    const ulong base = t * ulong(H) * s_stride + ulong(c4);

    device const float4* xn4 = static_cast<device const float4*>(a.p[0]);
    device const float4* gate4 = static_cast<device const float4*>(a.p[1]);
    device float4* out4 = static_cast<device float4*>(a.p[2]) + t * s_stride;

    float4 acc;
    if (HC_FIXED == 4) {
        const float4 g0 = gate4[base + 0ul * s_stride];
        const float4 x0 = xn4[base + 0ul * s_stride];
        const float4 g1 = gate4[base + 1ul * s_stride];
        const float4 x1 = xn4[base + 1ul * s_stride];
        acc = fma(x0, q4_sig4(g0), float4(0.0f));
        const float4 g2 = gate4[base + 2ul * s_stride];
        const float4 x2 = xn4[base + 2ul * s_stride];
        acc = fma(x1, q4_sig4(g1), acc);
        const float4 g3 = gate4[base + 3ul * s_stride];
        const float4 x3 = xn4[base + 3ul * s_stride];
        acc = fma(x2, q4_sig4(g2), acc);
        acc = fma(x3, q4_sig4(g3), acc);
    } else {
        acc = float4(0.0f);
        for (int c = 0; c < H; ++c) {
            const ulong idx = base + ulong(c) * s_stride;
            acc = fma(xn4[idx], q4_sig4(gate4[idx]), acc);
        }
    }
    const float4 y = acc * inv_hc;
    out4[c4] = y;
    if (QUANT) {
        device uchar* q_out = static_cast<device uchar*>(a.p[3]) + t * ulong(uint(a.n[0]) >> 5u) * 36ul;
        q8_put4(q_out, c4 >> 3u, lane & 7u, y);
    }
}

template [[host_name("q4_gr_gate_mean_vec4_0_4")]] kernel decltype(q4_gr_gate_mean_vec4_kernel<false, 4>) q4_gr_gate_mean_vec4_kernel<false, 4>;
template [[host_name("q4_gr_gate_mean_vec4_1_4")]] kernel decltype(q4_gr_gate_mean_vec4_kernel<true, 4>) q4_gr_gate_mean_vec4_kernel<true, 4>;
template [[host_name("q4_gr_gate_mean_vec4_0_0")]] kernel decltype(q4_gr_gate_mean_vec4_kernel<false, 0>) q4_gr_gate_mean_vec4_kernel<false, 0>;
template [[host_name("q4_gr_gate_mean_vec4_1_0")]] kernel decltype(q4_gr_gate_mean_vec4_kernel<true, 0>) q4_gr_gate_mean_vec4_kernel<true, 0>;

// Vectorized float4 GR gate-mean recomputing xn = (r * inv) * w_norm (bit-identical to q4_gr_norm_vec4_kernel)
// so gr_norm_half skips writing 128 MiB gr_xn_ FP32 buffer during prefill. Requires hc == 4.
template <bool QUANT>
kernel void q4_gr_gate_mean_r_vec4_kernel(constant Q4Args& a [[buffer(0)]],
                                          uint2 gid [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint n_embd4 = uint(a.n[0]) >> 2u;
    const uint c4 = gid.x;
    if (c4 >= n_embd4) return;
    const ulong t = ulong(gid.y);
    const ulong s_stride = ulong(n_embd4);
    const ulong base = t * 4ul * s_stride + ulong(c4);

    device const float4* r4 = static_cast<device const float4*>(a.p[0]);
    device const float* inv = static_cast<device const float*>(a.p[1]) + t * 4ul;
    device const float4* wn4 = static_cast<device const float4*>(a.p[2]);
    device const float4* gate4 = static_cast<device const float4*>(a.p[3]);
    device float4* out4 = static_cast<device float4*>(a.p[4]) + t * s_stride;

    const float4 x0 = (r4[base + 0ul * s_stride] * inv[0]) * wn4[0ul * s_stride + ulong(c4)];
    const float4 g0 = gate4[base + 0ul * s_stride];
    const float4 x1 = (r4[base + 1ul * s_stride] * inv[1]) * wn4[1ul * s_stride + ulong(c4)];
    const float4 g1 = gate4[base + 1ul * s_stride];
    float4 acc = fma(x0, q4_sig4(g0), float4(0.0f));
    const float4 x2 = (r4[base + 2ul * s_stride] * inv[2]) * wn4[2ul * s_stride + ulong(c4)];
    const float4 g2 = gate4[base + 2ul * s_stride];
    acc = fma(x1, q4_sig4(g1), acc);
    const float4 x3 = (r4[base + 3ul * s_stride] * inv[3]) * wn4[3ul * s_stride + ulong(c4)];
    const float4 g3 = gate4[base + 3ul * s_stride];
    acc = fma(x2, q4_sig4(g2), acc);
    acc = fma(x3, q4_sig4(g3), acc);

    const float4 y = acc * 0.25f;
    out4[c4] = y;
    if (QUANT) {
        device uchar* q_out = static_cast<device uchar*>(a.p[5]) + t * ulong(uint(a.n[0]) >> 5u) * 36ul;
        q8_put4(q_out, c4 >> 3u, lane & 7u, y);
    }
}
template [[host_name("q4_gr_gate_mean_r_vec4_0")]] kernel decltype(q4_gr_gate_mean_r_vec4_kernel<false>) q4_gr_gate_mean_r_vec4_kernel<false>;
template [[host_name("q4_gr_gate_mean_r_vec4_1")]] kernel decltype(q4_gr_gate_mean_r_vec4_kernel<true>)  q4_gr_gate_mean_r_vec4_kernel<true>;

// ---- 2. PLE N-gram Engram Kernels ----

kernel void q4_ple_gate_norm_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint b [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;
    const ulong row_off = (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    const ulong w_off = ulong(c) * ulong(n_embd);

    device const float* kr = static_cast<device const float*>(a.p[0]) + row_off;
    device const float* vr = static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd);
    device const float* hr = static_cast<device const float*>(a.p[2]) + row_off;
    device const float* w_nk = static_cast<device const float*>(a.p[3]) + w_off;
    device const float* w_nq = static_cast<device const float*>(a.p[4]) + w_off;
    device const float* w_nc = static_cast<device const float*>(a.p[5]) + w_off;
    device float* gated = static_cast<device float*>(a.p[6]) + row_off;
    device float* conv_in = static_cast<device float*>(a.p[7]) + row_off;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fma(kv, kv, ssk);
        ssq = fma(hv, hv, ssq);
    }
    const float inv_k = rsqrt(block_sum_256(ssk, part, tid) / float(n_embd) + eps);
    const float inv_q = rsqrt(block_sum_256(ssq, part, tid) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[d];
        const float qn = hr[d] * inv_q * w_nq[d];
        dot = fma(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part, tid) / sqrt(float(n_embd));
    const float mag = sqrt(max(abs(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sig(sgn * mag);

    float ssg = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[d] = gv;
        ssg = fma(gv, gv, ssg);
    }
    const float inv_g = rsqrt(block_sum_256(ssg, part, tid) / float(n_embd) + eps);
    for (int d = int(tid); d < n_embd; d += 256) {
        conv_in[d] = gated[d] * inv_g * w_nc[d];
    }
}

kernel void q4_ple_conv_res_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    const int conv_k = a.n[1];
    const int dil = a.n[2];
    const int rows = a.n[3];
    const int snap_fmt = a.n[5];
    if (int(c) >= channels) return;
    const int hlen = (conv_k - 1) * dil;
    float h[16];
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated = static_cast<device const float*>(a.p[1]);
    device const float* w_conv = static_cast<device const float*>(a.p[2]);
    device float* hist = static_cast<device float*>(a.p[3]);
    device float* hidden = static_cast<device float*>(a.p[4]);
    device void* snap = a.p[5];
    device void* snap_ovf = a.p[14];

    device float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);

    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fma(h[k * dil], wc[k], sum);
        }
        sum = fma(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (device void* sp = snap_slot_of(snap, a.stride, a.snaps, t, snap_fmt)) {
            const ulong off = ulong(c) * ulong(hlen);
            if (snap_fmt == 0) {
                device float* dst = static_cast<device float*>(sp) + off;
                for (int r = 0; r < hlen; ++r) dst[r] = h[r];
            } else if (snap_fmt == 1) {
                device ushort* dst = static_cast<device ushort*>(sp) + off;
                for (int r = 0; r < hlen; ++r) dst[r] = q4_snap_pack_f16(h[r], ovf);
            } else {
                device ushort* dst = static_cast<device ushort*>(sp) + off;
                for (int r = 0; r < hlen; ++r) dst[r] = q4_snap_pack_bf16(h[r]);
            }
        }
    }
    if (ovf) q4_snap_mark_ovf(snap_ovf);
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

kernel void q4_ple_conv_res_batch_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const int channels = a.n[0];
    const int conv_k = a.n[1];
    const int dil = a.n[2];
    const int c = int(group.x * 256u + tid);
    if (c >= channels) return;
    const int t = int(group.y);
    const int hlen = (conv_k - 1) * dil;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated = static_cast<device const float*>(a.p[1]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * ulong(conv_k);
    device const float* hc_ptr = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(hlen);
    device float* hidden = static_cast<device float*>(a.p[4]);

    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[ulong(p) * ulong(channels) + ulong(c)] : hc_ptr[hlen + p];
        sum = fma(x, wc[k], sum);
    }
    const ulong idx = ulong(t) * ulong(channels) + ulong(c);
    hidden[idx] += gated[idx] + sum * q4_sig(sum);
}

kernel void q4_ple_hist_update_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    const int hlen = a.n[1];
    const int rows = a.n[3];
    if (int(c) >= channels) return;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device float* hc_ptr = static_cast<device float*>(a.p[3]) + ulong(c) * ulong(hlen);
    float h[16];
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[ulong(p) * ulong(channels) + ulong(c)] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

inline void store_pool_val(device float* dst, uint idx, float v) {
    dst[idx] = v;
}
inline void store_pool_val(device half* dst, uint idx, float v) {
    dst[idx] = half(clamp(v, -kHalfMax, kHalfMax));
}
inline float4 load_pool_f4(device const float* p, uint off) {
    return *reinterpret_cast<device const float4*>(p + off);
}
inline float4 load_pool_f4(device const half* p, uint off) {
    return float4(*reinterpret_cast<device const half4*>(p + off));
}
inline half4 load_pool_h4(device const float* p, uint off) {
    const float4 kv = *reinterpret_cast<device const float4*>(p + off);
    return half4(clamp(kv, float4(-kHalfMax), float4(kHalfMax)));
}
inline half4 load_pool_h4(device const half* p, uint off) {
    return *reinterpret_cast<device const half4*>(p + off);
}

template <typename PoolT>
inline void pool_and_rope_block(
        device const float* raw_cur, device const float* raw_ring,
        device const float* w_k_norm, device PoolT* dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long p_end, long p0, long turn_first, device const int* block_axis3,
        float eps, uint d, threadgroup float* s_vec, threadgroup float* s_part) {
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_end - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (raw_cur + ulong(pk - p0) * ulong(idx_dim))
            : (raw_ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim));
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    const float ss = simd_sum(m * m);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = uint(n_rot) >> 1u;
    if (d < half_rot) {
        const float rp = block_axis3 ? float(block_axis3[(int(d) % sections) % 3]) : float(turn_first);
        const float theta = rp * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        store_pool_val(dst_pool, d, x0 * c - x1 * s);
        store_pool_val(dst_pool, d + half_rot, x0 * s + x1 * c);
    } else if (int(d) >= n_rot) {
        store_pool_val(dst_pool, d, s_vec[d]);
    }
}

template <typename PoolT>
kernel void q4_idx_store_pool_small_tmpl(constant Q4Args& a [[buffer(0)]],
                                         uint t [[threadgroup_position_in_grid]],
                                         uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int sections = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device float* idx_raw_ring = static_cast<device float*>(a.p[2]);
    device PoolT* idx_pool = static_cast<device PoolT*>(a.p[3]);
    device const long* at = static_cast<device const long*>(a.p[4]);
    device const int* block_axes = static_cast<device const int*>(a.p[5]);

    const long p0 = at ? at[0] : a.pos;
    const long t0 = at ? at[1] : a.turn0;
    const long p = p0 + long(t);
    const long pfx_b = long(a.pfx_blocks);
    if (pfx_b > 0 && p < pfx_b * long(idx_block)) return;

    if (p % long(idx_block) == long(idx_block - 1)) {
        const long b = p / long(idx_block);
        const long turn_first = t0 + long(t) - long(idx_block - 1);
        device const int* ax = block_axes ? (block_axes + ulong(t) * 3ul) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + ulong(b - pfx_b) * ulong(idx_dim),
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, d, s_vec, s_part);
    }
    idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
}
template [[host_name("q4_idx_store_pool_small_kernel")]]
kernel decltype(q4_idx_store_pool_small_tmpl<float>) q4_idx_store_pool_small_tmpl<float>;
template [[host_name("q4_idx_store_pool_small_f16_kernel")]]
kernel decltype(q4_idx_store_pool_small_tmpl<half>) q4_idx_store_pool_small_tmpl<half>;

template <typename PoolT>
kernel void q4_idx_pool_only_tmpl(constant Q4Args& a [[buffer(0)]],
                                  uint t [[threadgroup_position_in_grid]],
                                  uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int sections = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];

    const long p = a.pos + long(t);
    if (p % long(idx_block) != long(idx_block - 1)) return;
    const long b = p / long(idx_block);
    const long pfx_b = long(a.pfx_blocks);
    if (b < pfx_b) return;
    const long turn_first = a.turn0 + long(t) - long(idx_block - 1);
    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device const float* idx_raw_ring = static_cast<device const float*>(a.p[2]);
    device PoolT* idx_pool = static_cast<device PoolT*>(a.p[3]);
    device const int* block_axes = static_cast<device const int*>(a.p[5]);
    device const int* ax = block_axes ? (block_axes + ulong(t) * 3ul) : nullptr;

    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + ulong(b - pfx_b) * ulong(idx_dim),
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, a.pos, turn_first, ax, eps, d, s_vec, s_part);
}
template [[host_name("q4_idx_pool_only_kernel")]]
kernel decltype(q4_idx_pool_only_tmpl<float>) q4_idx_pool_only_tmpl<float>;
template [[host_name("q4_idx_pool_only_f16_kernel")]]
kernel decltype(q4_idx_pool_only_tmpl<half>) q4_idx_pool_only_tmpl<half>;

kernel void q4_idx_save_tail_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint d [[thread_index_in_threadgroup]]) {
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int rows = a.n[4];
    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device float* idx_raw_ring = static_cast<device float*>(a.p[2]);
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long p = a.pos + long(t);
        idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
    }
}

template <typename PoolT>
kernel void q4_qsa_score_tmpl(constant Q4Args& a [[buffer(0)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sQ[16 * 128];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_dim = a.n[3];
    const int idx_block = a.n[4];
    const int bpw = (a.n[6] > 0) ? a.n[6] : 1;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int b_base = int(group.x) * (8 * bpw) + int(warp);
    const int t = int(group.y);

    device const long* at = static_cast<device const long*>(a.p[3]);
    device float* score = static_cast<device float*>(a.p[2]);
    const long base_pos = at ? at[0] : a.pos;
    const bool uniform_committed = (a.n[7] != 0);
    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                      : ((base_pos + long(t) + 1l) / long(idx_block));

    device const float* qt = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(idx_heads * idx_dim);
    const bool use_sq = (idx_dim == 128 && idx_heads <= 16);
    if (use_sq) {
        const int n4 = (idx_heads * 128) >> 2;
        for (int i4 = int(tid); i4 < n4; i4 += 256) {
            *reinterpret_cast<threadgroup float4*>(sQ + i4 * 4) =
                *reinterpret_cast<device const float4*>(qt + ulong(i4) * 4ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const PoolT* k_pool = static_cast<device const PoolT*>(a.p[1]);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(a.pfx_p[0]);
    const int pfx_blocks = a.pfx_blocks;
    for (int bk = 0; bk < bpw; ++bk) {
        const int b = b_base + bk * 8;
        if (b >= max_blocks) return;
        if (long(b) >= nv) {
            if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            continue;
        }
        device const PoolT* kb = (pfx_blocks > 0 && b < pfx_blocks)
            ? (pfx_k_pool + ulong(b) * ulong(idx_dim))
            : (k_pool + ulong(b - pfx_blocks) * ulong(idx_dim));
        float total = 0.0f;
        if (use_sq) {
            const float4 k4 = load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<threadgroup const float4*>(sQ + h * 128 + int(lane * 4u));
                float d = dot(k4, q4);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else if (idx_dim == 128) {
            const float4 k4 = load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + lane * 4u);
                float d = dot(k4, q4);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h) * ulong(idx_dim);
                float d = 0.0f;
                for (int i = int(lane); i < idx_dim; i += 32) d = fma(float(kb[i]), qh[i], d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = total * inv_sqrt_d;
    }
}
template [[host_name("q4_qsa_score_kernel")]]
kernel decltype(q4_qsa_score_tmpl<float>) q4_qsa_score_tmpl<float>;
template [[host_name("q4_qsa_score_f16_kernel")]]
kernel decltype(q4_qsa_score_tmpl<half>) q4_qsa_score_tmpl<half>;

// High-throughput simdgroup_matrix batch QSA indexer scoring for idx_dim == 128.
// 128 threads = 4 simdgroups (2x2 layout of 8x16 sub-tiles -> 16x32 tile per TG).
// Grid: {ceil(max_blocks / 32), ceil(rows / 16), 1}, Threads: 128.
// Total TG memory = 8,704 (sK) + 4,352 (sQ) + 2,048 (sDot) = 15,104 B (<= 16 KB -> 2 TGs/core on Apple9).
template <typename PoolT>
kernel void q4_qsa_score_batch_mma_tmpl(constant Q4Args& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kStride = 136;  // 128 + 8 half -> 16-byte aligned rows, avoids TG bank conflicts
    threadgroup uint4 sK_raw[(32 * kStride) / 8];   // 8,704 B -> sK[32][136]
    threadgroup uint4 sQ_raw[(16 * kStride) / 8];   // 4,352 B -> sQ[16][136]
    threadgroup float4 sDot_raw[(16 * 32) / 4];     // 2,048 B -> sDot[16][32]

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];

    const int b0 = int(group.x * 32u);
    const int t0 = int(group.y * 16u);
    if (b0 >= max_blocks || t0 >= rows) return;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint sg_t = warp >> 1u;   // 0..1 -> 8 token rows per simdgroup
    const uint sg_b = warp & 1u;    // 0..1 -> 16 block cols per simdgroup
    const uint ti = sg_t * 8u + (lane >> 2u);
    const uint bi = sg_b * 16u + (lane & 3u) * 4u;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    device float* score = static_cast<device float*>(a.p[2]);
    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + 16, rows) - 1;
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(t_last) + 1l) / long(idx_block));

    // Causal early-out: entire tile lies beyond the last valid block for all rows in this tile.
    if (long(b0) >= nv_max) {
        const int t = t0 + int(ti);
        if (t < rows) {
            const ulong row_off = ulong(t) * ulong(score_stride);
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const int b = b0 + int(bi) + k;
                if (b < max_blocks) score[row_off + ulong(b)] = -INFINITY;
            }
        }
        return;
    }

    threadgroup half* sK = reinterpret_cast<threadgroup half*>(sK_raw);
    threadgroup half* sQ = reinterpret_cast<threadgroup half*>(sQ_raw);
    threadgroup float* sDot = reinterpret_cast<threadgroup float*>(sDot_raw);

    device const float* q_ptr = static_cast<device const float*>(a.p[0]);
    device const PoolT* k_pool = static_cast<device const PoolT*>(a.p[1]);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(a.pfx_p[0]);
    const int pfx_blocks = a.pfx_blocks;

    // Cooperative coalesced load of K_tile [32, 128] once across all heads (8 rows per warp, 4 elems per lane).
    // Zero-pad out-of-range or future causal blocks (b >= nv_max) so unwritten pool slots never inject NaN/Inf.
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        const uint b_loc = warp * 8u + r;
        const int b = b0 + int(b_loc);
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            device const PoolT* kb = (pfx_blocks > 0 && b < pfx_blocks)
                ? (pfx_k_pool + ulong(b) * 128ul)
                : (k_pool + ulong(b - pfx_blocks) * 128ul);
            kh = load_pool_h4(kb, lane * 4u);
        }
        *reinterpret_cast<threadgroup half4*>(sK + b_loc * uint(kStride) + lane * 4u) = kh;
    }

    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    threadgroup half* sq_sg = sQ + sg_t * 8u * uint(kStride);
    threadgroup half* sk0_sg = sK + (sg_b * 16u) * uint(kStride);
    threadgroup half* sk1_sg = sK + (sg_b * 16u + 8u) * uint(kStride);
    threadgroup float* sdot_sg0 = sDot + (sg_t * 8u) * 32u + (sg_b * 16u);
    threadgroup float* sdot_sg1 = sdot_sg0 + 8u;

    float4 tot = float4(0.0f);
    for (int h = 0; h < idx_heads; ++h) {
        // Cooperative coalesced load of Q_tile [16, 128] for head h (4 rows per warp, 4 floats per lane).
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            const uint t_loc = warp * 4u + r;
            const int t = t0 + int(t_loc);
            half4 qh = half4(0.0h);
            if (t < rows) {
                const float4 qv = *reinterpret_cast<device const float4*>(
                    q_ptr + ulong(t) * q_row_stride + ulong(h) * 128ul + lane * 4u);
                qh = half4(clamp(qv, float4(-kHalfMax), float4(kHalfMax)));
            }
            *reinterpret_cast<threadgroup half4*>(sQ + t_loc * uint(kStride) + lane * 4u) = qh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
        for (int d = 0; d < 128; d += 8) {
            simdgroup_half8x8 mq, mk0, mk1;
            simdgroup_load(mq, sq_sg + d, kStride, ulong2(0, 0), false);
            simdgroup_load(mk0, sk0_sg + d, kStride, ulong2(0, 0), true);
            simdgroup_load(mk1, sk1_sg + d, kStride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, mq, mk0, acc0);
            simdgroup_multiply_accumulate(acc1, mq, mk1, acc1);
        }
        simdgroup_store(acc0, sdot_sg0, 32, ulong2(0, 0), false);
        simdgroup_store(acc1, sdot_sg1, 32, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float4 d4 = *reinterpret_cast<threadgroup const float4*>(sDot + ti * 32u + bi);
        tot += select(float4(0.0f), d4, d4 > 0.0f);

        if (h + 1 < idx_heads) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int t = t0 + int(ti);
    if (t < rows) {
        const float inv_sqrt_d = rsqrt(128.0f);
        const long nv = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(t) + 1l) / long(idx_block));
        const ulong row_off = ulong(t) * ulong(score_stride);
        const float4 vals = tot * inv_sqrt_d;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const int b = b0 + int(bi) + k;
            if (b < max_blocks) {
                score[row_off + ulong(b)] = (long(b) >= nv) ? -INFINITY : vals[k];
            }
        }
    }
}
template [[host_name("q4_qsa_score_batch_mma")]]
kernel decltype(q4_qsa_score_batch_mma_tmpl<float>) q4_qsa_score_batch_mma_tmpl<float>;
template [[host_name("q4_qsa_score_batch_mma_f16")]]
kernel decltype(q4_qsa_score_batch_mma_tmpl<half>) q4_qsa_score_batch_mma_tmpl<half>;

inline uint order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint b = as_type<uint>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

kernel void q4_qsa_topk_kernel(constant Q4Args& a [[buffer(0)]],
                               uint qi [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int hist[256];
    threadgroup int s_wt[8];
    threadgroup int s_wt2[8];
    threadgroup int s_win[512];
    threadgroup uint s_cand[2048];
    threadgroup atomic_int s_cand_cnt;
    threadgroup int s_digit;
    threadgroup int s_above;
    threadgroup int s_chunk_tot;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = at ? (a.n[4] != 0 ? at[2 * int(qi)] : (at[0] + long(qi))) : (a.pos + long(qi));
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        if (tid == 0u) sel_count[qi] = n_kv;
        for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const int cnt_local = max(0, b1 - b0);
    const bool cached = (per <= 8);
    const bool aligned4 = ((ulong(score_stride) & 3ul) == 0ul);
    const int nv4 = nv >> 2;

    // Cache up to 8 order_keys per thread in registers (covers nv <= 2048) to avoid 6x DRAM reads.
    uint my_keys[8];
    if (cached) {
        for (int k = 0; k < cnt_local; ++k) {
            my_keys[k] = order_key(sc[b0 + k]);
        }
    }

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    uint prefix = 0u;
    int above = 0;
    bool use_cand = false;
    int n_cand = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        if (cached) {
            for (int k = 0; k < cnt_local; ++k) {
                const uint key = my_keys[k];
                if ((key & hi_mask) == (prefix & hi_mask)) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1, memory_order_relaxed);
                }
            }
        } else if (use_cand) {
            for (int i = int(tid); i < n_cand; i += 256) {
                const uint key = s_cand[i];
                if ((key & hi_mask) == (prefix & hi_mask)) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1, memory_order_relaxed);
                }
            }
        } else if (aligned4) {
            device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
            const uint p_hi = prefix & hi_mask;
            for (int i = int(tid); i < nv4; i += 256) {
                const float4 v = sc4[i];
                const uint k0 = order_key(v.x), k1 = order_key(v.y), k2 = order_key(v.z), k3 = order_key(v.w);
                if ((k0 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k0 >> uint(shift)) & 255u], 1, memory_order_relaxed);
                if ((k1 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k1 >> uint(shift)) & 255u], 1, memory_order_relaxed);
                if ((k2 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k2 >> uint(shift)) & 255u], 1, memory_order_relaxed);
                if ((k3 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k3 >> uint(shift)) & 255u], 1, memory_order_relaxed);
            }
            const int b_tail = (nv4 << 2) + int(tid);
            if (b_tail < nv) {
                const uint key = order_key(sc[b_tail]);
                if ((key & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1, memory_order_relaxed);
            }
        } else {
            const uint p_hi = prefix & hi_mask;
            for (int b = int(tid); b < nv; b += 256) {
                const uint key = order_key(sc[b]);
                if ((key & hi_mask) == p_hi) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel reverse-order prefix sum over 256 histogram bins (8 warps, ~10 cycles vs 256 serial iters!).
        const uint rev = 255u - tid;
        const int hval = atomic_load_explicit(&hist[rev], memory_order_relaxed);
        const int wp = simd_prefix_exclusive_sum(hval);
        if (lane == 31u) s_wt[warp] = wp + hval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cum_before = above + s_wt[warp] + wp;
        const int cum_after = cum_before + hval;
        if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
            s_digit = int(rev);
            s_above = cum_before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;

        // Compact surviving 16-bit-prefix candidates into TG memory after shift==16 so passes 8 & 0 read 0 DRAM!
        if (!cached && shift == 16) {
            const int bkt_cnt = atomic_load_explicit(&hist[s_digit], memory_order_relaxed);
            if (bkt_cnt > 0 && bkt_cnt <= 2048) {
                if (tid == 0u) atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint p16 = prefix & 0xffff0000u;
                if (aligned4) {
                    device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                    for (int i = int(tid); i < nv4; i += 256) {
                        const float4 v = sc4[i];
                        const uint k0 = order_key(v.x), k1 = order_key(v.y), k2 = order_key(v.z), k3 = order_key(v.w);
                        if ((k0 & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k0;
                        if ((k1 & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k1;
                        if ((k2 & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k2;
                        if ((k3 & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k3;
                    }
                    const int b_tail = (nv4 << 2) + int(tid);
                    if (b_tail < nv) {
                        const uint key = order_key(sc[b_tail]);
                        if ((key & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = key;
                    }
                } else {
                    for (int b = int(tid); b < nv; b += 256) {
                        const uint key = order_key(sc[b]);
                        if ((key & 0xffff0000u) == p16) s_cand[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = key;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);
                use_cand = true;
            }
        }
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;

    if (cached) {
        int gt = 0, eq = 0;
        for (int k = 0; k < cnt_local; ++k) {
            if (my_keys[k] > thr) ++gt;
            else if (my_keys[k] == thr) ++eq;
        }
        const int eq_p = simd_prefix_exclusive_sum(eq);
        if (lane == 31u) s_wt[warp] = eq_p + eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_off = s_wt[warp] + eq_p;
        int my_eq = eq_budget - eq_off;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel_blocks = gt + my_eq;

        const int sb_p = simd_prefix_exclusive_sum(sel_blocks);
        if (lane == 31u) s_wt2[warp] = sb_p + sel_blocks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt2[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt2[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int blk_off = s_wt2[warp] + sb_p;

        if (top_blocks <= 512) {
            int wp_blk = blk_off;
            int eq_left = my_eq;
            for (int k = 0; k < cnt_local; ++k) {
                if (my_keys[k] > thr) {
                    s_win[wp_blk++] = b0 + k;
                } else if (my_keys[k] == thr && eq_left > 0) {
                    --eq_left;
                    s_win[wp_blk++] = b0 + k;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int total_full = top_blocks * idx_block;
            for (int j = int(tid); j < total_full; j += 256) {
                out[j] = s_win[j / idx_block] * idx_block + (j % idx_block);
            }
        } else {
            int wpos = blk_off * idx_block;
            int eq_left = my_eq;
            for (int k = 0; k < cnt_local; ++k) {
                if (my_keys[k] > thr) {
                    const int base = (b0 + k) * idx_block;
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = base + c;
                } else if (my_keys[k] == thr && eq_left > 0) {
                    --eq_left;
                    const int base = (b0 + k) * idx_block;
                    for (int c = 0; c < idx_block; ++c) out[wpos++] = base + c;
                }
            }
        }
    } else {
        // Single-pass 100% coalesced chunk-of-256 selection (bit-exact ascending block order & tie breaking!).
        int eq_rem = eq_budget;
        int out_pos = 0;
        for (int c = 0; c < nv && out_pos < top_blocks; c += 256) {
            const int b = c + int(tid);
            const uint key = (b < nv) ? order_key(sc[b]) : 0u;
            const bool is_gt = (b < nv) && (key > thr);
            const bool is_eq = (b < nv) && (key == thr);
            const int packed = (is_gt ? 0x10000 : 0) | (is_eq ? 1 : 0);
            const int wp = simd_prefix_exclusive_sum(packed);
            if (lane == 31u) s_wt[warp] = wp + packed;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                const int wt = (lane < 8u) ? s_wt[lane] : 0;
                const int wpp = simd_prefix_exclusive_sum(wt);
                if (lane < 8u) s_wt[lane] = wpp;
                if (lane == 7u) s_chunk_tot = wpp + wt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int p_tot = s_wt[warp] + wp;
            const int gt_before = p_tot >> 16;
            const int eq_before = p_tot & 0xffff;
            if (is_gt || (is_eq && eq_before < eq_rem)) {
                const int slot = out_pos + gt_before + min(eq_before, eq_rem);
                if (top_blocks <= 512) {
                    s_win[slot] = b;
                } else {
                    const int base = b * idx_block;
                    for (int j = 0; j < idx_block; ++j) out[slot * idx_block + j] = base + j;
                }
            }
            const int ctot = s_chunk_tot;
            const int chunk_gt = ctot >> 16;
            const int chunk_eq = ctot & 0xffff;
            const int took_eq = min(chunk_eq, eq_rem);
            out_pos += chunk_gt + took_eq;
            eq_rem -= took_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (top_blocks <= 512) {
            const int total_full = top_blocks * idx_block;
            for (int j = int(tid); j < total_full; j += 256) {
                out[j] = s_win[j / idx_block] * idx_block + (j % idx_block);
            }
        }
    }
    if (int(tid) < n_tail) {
        out[top_blocks * idx_block + int(tid)] = nv * idx_block + int(tid);
    }
    if (tid == 0u) sel_count[qi] = top_blocks * idx_block + n_tail;
}

inline uint order_key_safe(float s) {
    const uint b = as_type<uint>(s);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    const uint b0 = ((b & 0x7fffffffu) == 0u) ? 0u : b;
    return (b0 & 0x80000000u) ? ~b0 : (b0 | 0x80000000u);
}

// Fast register-cached parallel QSA top-K for score_stride <= 4096 (0 serial 256-bin loops, 1 DRAM pass).
// Grid: {rows, 1, 1}, Threads: 256 (8 warps).
template <int MAX_PER>
kernel void q4_qsa_topk_small_kernel(constant Q4Args& a [[buffer(0)]],
                                     uint qi [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup int warp_tot[8];
    threadgroup int s_digit;
    threadgroup int s_above;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = at ? (a.n[4] != 0 ? at[2 * int(qi)] : (at[0] + long(qi))) : (a.pos + long(qi));
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        if (tid == 0u) sel_count[qi] = n_kv;
        for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const int per = (nv + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;
    const bool cached = (per <= MAX_PER);

    uint k_reg[MAX_PER];
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            k_reg[r] = (b < b1) ? order_key_safe(sc[b]) : 0u;
        }
    }

    uint prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        if (cached) {
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                if (r >= per) break;
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? k_reg[r] : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        } else {
            for (int r = 0; r < per; ++r) {
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? order_key_safe(sc[b]) : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O(1) parallel 256-bin descending prefix scan (tid 0 -> bin 255, tid 255 -> bin 0).
        const int h = int(atomic_load_explicit(&hist[255u - tid], memory_order_relaxed));
        const int w_inc = simd_prefix_inclusive_sum(h);
        if (lane == 31u) warp_tot[warp] = w_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w_off = 0;
        for (uint w = 0u; w < warp; ++w) w_off += warp_tot[w];
        const int cum_inc = above + w_off + w_inc;
        const int cum_exc = cum_inc - h;
        if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
            s_digit = 255 - int(tid);
            s_above = cum_exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b >= b1) break;
            const uint k = k_reg[r];
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            const uint k = order_key_safe(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    }

    // Parallel 256-thread exclusive prefix sum for eq (tie budget allocation, lowest block index wins).
    const int eq_w_exc = simd_prefix_exclusive_sum(eq);
    if (lane == 31u) warp_tot[warp] = eq_w_exc + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int eq_prefix = eq_w_exc;
    for (uint w = 0u; w < warp; ++w) eq_prefix += warp_tot[w];
    const int my_eq = clamp(eq_budget - eq_prefix, 0, eq);
    const int sel_blocks = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread exclusive prefix sum for sel_blocks (output write offset).
    const int sel_w_exc = simd_prefix_exclusive_sum(sel_blocks);
    if (lane == 31u) warp_tot[warp] = sel_w_exc + sel_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sel_prefix = sel_w_exc;
    for (uint w = 0u; w < warp; ++w) sel_prefix += warp_tot[w];

    int wpos = sel_prefix * idx_block;
    int eq_left = my_eq;
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b >= b1) break;
            const uint k = k_reg[r];
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            const uint k = order_key_safe(sc[b]);
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
    }
    for (int t = int(tid); t < n_tail; t += 256) {
        out[top_blocks * idx_block + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = top_blocks * idx_block + n_tail;
}
template [[host_name("q4_qsa_topk_small_4")]]  kernel decltype(q4_qsa_topk_small_kernel<4>)  q4_qsa_topk_small_kernel<4>;
template [[host_name("q4_qsa_topk_small_16")]] kernel decltype(q4_qsa_topk_small_kernel<16>) q4_qsa_topk_small_kernel<16>;

// 2-pass 11-bit radix QSA top-K for large contexts (4096 < score_stride, top_blocks <= 512, arbitrary nv).
// Pass 1 builds a 2048-bin histogram (top 11 bits) in 1 coalesced float4 DRAM pass; Pass 2 collects strictly-greater
// block IDs into s_gt[512] and target-bucket candidates into TG memory (<= 2048). Remaining 21 bits, lowest-ID tie
// breaking (reusing dead hist[0..2047] then s_cand_key[0..n_eq) for equal-score IDs), and 512-element bitonic sort
// all execute purely in TG memory (0 extra DRAM passes!).
// Automatically falls back to the exact 4-pass radix + chunk-of-256 path if target bucket > 2048 or top_blocks > 512.
// Grid: {rows, 1, 1}, Threads: 256 (8 warps). Total TG memory: 26,684 B (~26.1 KiB < 32 KiB).
kernel void q4_qsa_topk_large_2pass(constant Q4Args& a [[buffer(0)]],
                                    uint qi [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[2048];   // 8,192 B (also reused for eq IDs, TG radix hist[0..255], and fallback)
    threadgroup uint s_cand_key[2048];    // 8,192 B (also reused for tie-break IDs and fallback s_cand / s_win[512])
    threadgroup uint s_cand_id[2048];     // 8,192 B
    threadgroup uint s_gt[512];           // 2,048 B
    threadgroup int s_wt[8];              //    32 B
    threadgroup int s_target_bin;         //     4 B
    threadgroup int s_above;              //     4 B
    threadgroup int s_digit;              //     4 B
    threadgroup int s_chunk_tot;          //     4 B
    threadgroup atomic_int s_gt_cnt;      //     4 B
    threadgroup atomic_int s_cand_cnt;    //     4 B
    threadgroup atomic_int s_eq_cnt;      //     4 B

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = at ? (a.n[4] != 0 ? at[2 * int(qi)] : (at[0] + long(qi))) : (a.pos + long(qi));
    const int n_kv = int(p + 1l);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        if (tid == 0u) sel_count[qi] = n_kv;
        for (int j = int(tid); j < n_kv; j += 256) out[j] = j;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const bool aligned4 = ((ulong(score_stride) & 3ul) == 0ul) && (a.n[5] != 0);
    const int nv4 = nv >> 2;

    if (top_blocks > 0 && top_blocks <= 512) {
        // ---- Pass 1: 11-bit (2048-bin) histogram over sc[0..nv) ----
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            atomic_store_explicit(&hist[tid + j * 256u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (aligned4) {
            device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
            for (int i = int(tid); i < nv4; i += 256) {
                const float4 v = sc4[i];
                atomic_fetch_add_explicit(&hist[order_key_safe(v.x) >> 21u], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&hist[order_key_safe(v.y) >> 21u], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&hist[order_key_safe(v.z) >> 21u], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&hist[order_key_safe(v.w) >> 21u], 1u, memory_order_relaxed);
            }
            const int b_tail = (nv4 << 2) + int(tid);
            if (b_tail < nv) {
                atomic_fetch_add_explicit(&hist[order_key_safe(sc[b_tail]) >> 21u], 1u, memory_order_relaxed);
            }
        } else {
            for (int b = int(tid); b < nv; b += 256) {
                atomic_fetch_add_explicit(&hist[order_key_safe(sc[b]) >> 21u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel descending prefix sum over 2048 bins (each thread owns 8 consecutive reversed bins).
        const uint rev_base = tid * 8u;
        uint h8[8];
        int t_sum = 0;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint c = atomic_load_explicit(&hist[2047u - (rev_base + j)], memory_order_relaxed);
            h8[j] = c;
            t_sum += int(c);
        }
        const int wp = simd_prefix_exclusive_sum(t_sum);
        if (lane == 31u) s_wt[warp] = wp + t_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cur = s_wt[warp] + wp;
        if (cur < top_blocks && (cur + t_sum >= top_blocks || tid == 255u)) {
            for (uint j = 0u; j < 8u; ++j) {
                const int c = int(h8[j]);
                const int nxt = cur + c;
                const int bin = 2047 - int(rev_base + j);
                if (cur < top_blocks && (nxt >= top_blocks || bin == 0)) {
                    s_target_bin = bin;
                    s_above = cur;
                    break;
                }
                cur = nxt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int target_bin = s_target_bin;
        const int above = s_above;
        const uint bkt_cnt = atomic_load_explicit(&hist[uint(target_bin)], memory_order_relaxed);

        if (bkt_cnt <= 2048u) {
            // ---- Pass 2 (FINAL DRAM pass): collect bin > target_bin -> s_gt, bin == target_bin -> s_cand ----
            if (tid == 0u) {
                atomic_store_explicit(&s_gt_cnt, 0, memory_order_relaxed);
                atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint tbin = uint(target_bin);
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 256) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        const uint bin = k >> 21u;
                        if (bin > tbin) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b0 + lane4);
                        } else if (bin == tbin) {
                            const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                            s_cand_key[idx] = k;
                            s_cand_id[idx] = uint(b0 + lane4);
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv) {
                    const uint k = order_key_safe(sc[b_tail]);
                    const uint bin = k >> 21u;
                    if (bin > tbin) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b_tail);
                    } else if (bin == tbin) {
                        const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                        s_cand_key[idx] = k;
                        s_cand_id[idx] = uint(b_tail);
                    }
                }
            } else {
                for (int b = int(tid); b < nv; b += 256) {
                    const uint k = order_key_safe(sc[b]);
                    const uint bin = k >> 21u;
                    if (bin > tbin) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b);
                    } else if (bin == tbin) {
                        const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                        s_cand_key[idx] = k;
                        s_cand_id[idx] = uint(b);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);

            // ---- TG-only exact threshold resolution over remaining 21 bits (0 DRAM reads) ----
            uint prefix = tbin << 21u;
            int cur_above = above;

            // Sub-pass A (bits 20..13) & Sub-pass B (bits 12..5): 8-bit descending radix
            for (int pass = 0; pass < 2; ++pass) {
                const uint shift = (pass == 0) ? 13u : 5u;
                const uint hi_mask = (pass == 0) ? 0xFFE00000u : 0xFFFFE000u;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = int(tid); i < n_cand; i += 256) {
                    const uint k = s_cand_key[i];
                    if ((k & hi_mask) == prefix) {
                        atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint rev = 255u - tid;
                const int hval = int(atomic_load_explicit(&hist[rev], memory_order_relaxed));
                const int wp2 = simd_prefix_exclusive_sum(hval);
                if (lane == 31u) s_wt[warp] = wp2 + hval;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp == 0u) {
                    const int wt = (lane < 8u) ? s_wt[lane] : 0;
                    const int wpp = simd_prefix_exclusive_sum(wt);
                    if (lane < 8u) s_wt[lane] = wpp;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cum_before = cur_above + s_wt[warp] + wp2;
                const int cum_after = cum_before + hval;
                if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
                    s_digit = int(rev);
                    s_above = cum_before;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= uint(s_digit) << shift;
                cur_above = s_above;
            }

            // Sub-pass C (bits 4..0): 5-bit single-warp descending radix
            if (tid < 32u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < n_cand; i += 256) {
                const uint k = s_cand_key[i];
                if ((k & 0xFFFFFFE0u) == prefix) {
                    atomic_fetch_add_explicit(&hist[k & 31u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                const uint rev = 31u - lane;
                const int hval = int(atomic_load_explicit(&hist[rev], memory_order_relaxed));
                const int wp3 = simd_prefix_exclusive_sum(hval);
                const int cum_before = cur_above + wp3;
                const int cum_after = cum_before + hval;
                if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
                    s_digit = int(rev);
                    s_above = cum_before;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint thr = prefix | uint(s_digit);
            const int eq_budget = top_blocks - s_above;

            // Partition s_cand into k > thr (-> s_gt) and k == thr (-> hist[0..n_eq), reusing dead hist storage)
            if (tid == 0u) atomic_store_explicit(&s_eq_cnt, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < n_cand; i += 256) {
                const uint k = s_cand_key[i];
                if (k > thr) {
                    s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = s_cand_id[i];
                } else if (k == thr) {
                    const int idx = atomic_fetch_add_explicit(&s_eq_cnt, 1, memory_order_relaxed);
                    atomic_store_explicit(&hist[idx], s_cand_id[i], memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int n_eq = atomic_load_explicit(&s_eq_cnt, memory_order_relaxed);
            if (eq_budget > 0) {
                if (n_eq <= eq_budget) {
                    const int gt_base = atomic_load_explicit(&s_gt_cnt, memory_order_relaxed);
                    for (int i = int(tid); i < n_eq; i += 256) {
                        s_gt[gt_base + i] = atomic_load_explicit(&hist[i], memory_order_relaxed);
                    }
                } else {
                    // Move equal-score IDs out of hist[0..n_eq) into now-dead s_cand_key[0..n_eq) so hist[0..255]
                    // can run ascending 8-bit radix select over unique uint IDs (lowest ID wins ties!).
                    for (int i = int(tid); i < n_eq; i += 256) {
                        s_cand_key[i] = atomic_load_explicit(&hist[i], memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint id_prefix = 0u;
                    int below = 0;
                    const int start_shift = (nv <= 65536) ? 8 : ((nv <= 16777216) ? 16 : 24);
                    for (int shift = start_shift; shift >= 0; shift -= 8) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint hi_mask = (shift == start_shift) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
                        for (int i = int(tid); i < n_eq; i += 256) {
                            const uint id = s_cand_key[i];
                            if ((id & hi_mask) == id_prefix) {
                                atomic_fetch_add_explicit(&hist[(id >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const int hval = int(atomic_load_explicit(&hist[tid], memory_order_relaxed));
                        const int wpe = simd_prefix_exclusive_sum(hval);
                        if (lane == 31u) s_wt[warp] = wpe + hval;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (warp == 0u) {
                            const int wt = (lane < 8u) ? s_wt[lane] : 0;
                            const int wpp = simd_prefix_exclusive_sum(wt);
                            if (lane < 8u) s_wt[lane] = wpp;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const int cum_before = below + s_wt[warp] + wpe;
                        const int cum_after = cum_before + hval;
                        if (cum_before < eq_budget && (cum_after >= eq_budget || tid == 255u)) {
                            s_digit = int(tid);
                            s_above = cum_before;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        id_prefix |= uint(s_digit) << uint(shift);
                        below = s_above;
                    }
                    const uint id_thr = id_prefix;
                    for (int i = int(tid); i < n_eq; i += 256) {
                        const uint id = s_cand_key[i];
                        if (id <= id_thr) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = id;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ---- 512-element parallel bitonic sort ascending on s_gt[0..512) ----
            for (int j = int(tid); j < 512; j += 256) {
                if (j >= top_blocks) s_gt[j] = 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 2u; k <= 512u; k <<= 1u) {
                for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                    const uint pos = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                    const uint ix0 = pos;
                    const uint ix1 = pos + j;
                    const bool asc = ((ix0 & k) == 0u);
                    const uint v0 = s_gt[ix0];
                    const uint v1 = s_gt[ix1];
                    if ((v0 > v1) == asc) {
                        s_gt[ix0] = v1;
                        s_gt[ix1] = v0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // ---- Coalesced output write ----
            const int total_full = top_blocks * idx_block;
            for (int j = int(tid); j < total_full; j += 256) {
                out[j] = int(s_gt[j / idx_block]) * idx_block + (j % idx_block);
            }
            for (int t = int(tid); t < n_tail; t += 256) {
                out[total_full + t] = nv * idx_block + t;
            }
            if (tid == 0u) sel_count[qi] = total_full + n_tail;
            return;
        }
    }

    // ---- Exact fallback (bkt_cnt > 2048 or top_blocks > 512): 4-pass 8-bit radix + chunk-of-256 ----
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = 0u;
    int above = 0;
    bool use_cand = false;
    int n_cand = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        const uint p_hi = prefix & hi_mask;
        if (use_cand) {
            for (int i = int(tid); i < n_cand; i += 256) {
                const uint key = s_cand_key[i];
                if ((key & hi_mask) == p_hi) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                }
            }
        } else if (aligned4) {
            device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
            for (int i = int(tid); i < nv4; i += 256) {
                const float4 v = sc4[i];
                const uint k0 = order_key_safe(v.x), k1 = order_key_safe(v.y);
                const uint k2 = order_key_safe(v.z), k3 = order_key_safe(v.w);
                if ((k0 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k0 >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                if ((k1 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k1 >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                if ((k2 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k2 >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                if ((k3 & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(k3 >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
            const int b_tail = (nv4 << 2) + int(tid);
            if (b_tail < nv) {
                const uint key = order_key_safe(sc[b_tail]);
                if ((key & hi_mask) == p_hi) atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        } else {
            for (int b = int(tid); b < nv; b += 256) {
                const uint key = order_key_safe(sc[b]);
                if ((key & hi_mask) == p_hi) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rev = 255u - tid;
        const int hval = int(atomic_load_explicit(&hist[rev], memory_order_relaxed));
        const int wp = simd_prefix_exclusive_sum(hval);
        if (lane == 31u) s_wt[warp] = wp + hval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cum_before = above + s_wt[warp] + wp;
        const int cum_after = cum_before + hval;
        if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
            s_digit = int(rev);
            s_above = cum_before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;

        if (shift == 16) {
            const uint bkt16 = atomic_load_explicit(&hist[uint(s_digit)], memory_order_relaxed);
            if (bkt16 > 0u && bkt16 <= 2048u) {
                if (tid == 0u) atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint p16 = prefix & 0xffff0000u;
                if (aligned4) {
                    device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                    for (int i = int(tid); i < nv4; i += 256) {
                        const float4 v = sc4[i];
                        const uint k0 = order_key_safe(v.x), k1 = order_key_safe(v.y);
                        const uint k2 = order_key_safe(v.z), k3 = order_key_safe(v.w);
                        if ((k0 & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k0;
                        if ((k1 & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k1;
                        if ((k2 & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k2;
                        if ((k3 & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = k3;
                    }
                    const int b_tail = (nv4 << 2) + int(tid);
                    if (b_tail < nv) {
                        const uint key = order_key_safe(sc[b_tail]);
                        if ((key & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = key;
                    }
                } else {
                    for (int b = int(tid); b < nv; b += 256) {
                        const uint key = order_key_safe(sc[b]);
                        if ((key & 0xffff0000u) == p16) s_cand_key[atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed)] = key;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);
                use_cand = true;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    int eq_rem = top_blocks - above;
    int out_pos = 0;
    threadgroup int* s_win = reinterpret_cast<threadgroup int*>(s_cand_key);
    for (int c = 0; c < nv && out_pos < top_blocks; c += 256) {
        const int b = c + int(tid);
        const uint key = (b < nv) ? order_key_safe(sc[b]) : 0u;
        const bool is_gt = (b < nv) && (key > thr);
        const bool is_eq = (b < nv) && (key == thr);
        const int packed = (is_gt ? 0x10000 : 0) | (is_eq ? 1 : 0);
        const int wp = simd_prefix_exclusive_sum(packed);
        if (lane == 31u) s_wt[warp] = wp + packed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
            if (lane == 7u) s_chunk_tot = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int p_tot = s_wt[warp] + wp;
        const int gt_before = p_tot >> 16;
        const int eq_before = p_tot & 0xffff;
        if (is_gt || (is_eq && eq_before < eq_rem)) {
            const int slot = out_pos + gt_before + min(eq_before, eq_rem);
            if (top_blocks <= 512) {
                s_win[slot] = b;
            } else {
                const int base = b * idx_block;
                for (int j = 0; j < idx_block; ++j) out[slot * idx_block + j] = base + j;
            }
        }
        const int ctot = s_chunk_tot;
        const int chunk_gt = ctot >> 16;
        const int chunk_eq = ctot & 0xffff;
        const int took_eq = min(chunk_eq, eq_rem);
        out_pos += chunk_gt + took_eq;
        eq_rem -= took_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (top_blocks <= 512) {
        const int total_full = top_blocks * idx_block;
        for (int j = int(tid); j < total_full; j += 256) {
            out[j] = s_win[j / idx_block] * idx_block + (j % idx_block);
        }
    }
    for (int t = int(tid); t < n_tail; t += 256) {
        out[top_blocks * idx_block + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Register-cached 2-pass 8-bit radix QSA top-K over monotonic uint16_t scores (score_stride <= 1024).
// 1 DRAM pass (half bandwidth of FP32), exact ascending block_id tie-breaking, sel_cap clamping, 0 B scratch.
// Grid: {rows, 1, 1}, Threads: 256 (8 warps).
template <int MAX_PER>
kernel void q4_qsa_topk_u16_small_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint qi [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup int warp_tot[8];
    threadgroup int s_digit;
    threadgroup int s_above;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const ushort* score = static_cast<device const ushort*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = at ? (a.n[7] != 0 ? at[2 * int(qi)] : (at[0] + long(qi))) : (a.pos + long(qi));
    const int n_kv = max(0, int(p + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += 256) out[j] = j;
        return;
    }

    const int nv_eff = min(nv, score_stride);
    if (nv_eff <= top_blocks) {
        const int total_full = nv_eff * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += 256) out[j] = j;
        for (int t = int(tid); full_emit + t < out_cnt; t += 256) out[full_emit + t] = nv * idx_block + t;
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    device const ushort* sc = score + ulong(qi) * ulong(score_stride);
    const int per = (nv_eff + 255) / 256;
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, nv_eff);
    const bool cached = (per <= MAX_PER);

    ushort k_reg[MAX_PER];
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            k_reg[r] = (b < b1) ? ushort(min(32767u, uint(sc[b]))) : ushort(0u);
        }
    }

    uint prefix = 0u;
    int above = 0;
    for (int shift = 8; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask = (shift == 8) ? 0u : 0xFF00u;
        if (cached) {
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                if (r >= per) break;
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? uint(k_reg[r]) : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        } else {
            for (int r = 0; r < per; ++r) {
                const int b = b0 + r;
                const bool in_range = (b < b1);
                const uint k = in_range ? min(32767u, uint(sc[b])) : 0u;
                const bool valid = in_range && ((k & hi_mask) == prefix);
                const uint bin = valid ? ((k >> uint(shift)) & 255u) : 0xffffffffu;
                uint active = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid)));
                while (active != 0u) {
                    const uint leader = ctz(active);
                    const uint target = simd_shuffle(bin, ushort(leader));
                    const uint match = uint(static_cast<simd_vote::vote_t>(simd_ballot(valid && (bin == target)))) & active;
                    if (lane == leader) {
                        atomic_fetch_add_explicit(&hist[target], popcount(match), memory_order_relaxed);
                    }
                    active &= ~match;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int h = int(atomic_load_explicit(&hist[255u - tid], memory_order_relaxed));
        const int w_inc = simd_prefix_inclusive_sum(h);
        if (lane == 31u) warp_tot[warp] = w_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int w_off = 0;
        for (uint w = 0u; w < warp; ++w) w_off += warp_tot[w];
        const int cum_inc = above + w_off + w_inc;
        const int cum_exc = cum_inc - h;
        if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
            s_digit = 255 - int(tid);
            s_above = cum_exc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b >= b1) break;
            const uint k = uint(k_reg[r]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            const uint k = min(32767u, uint(sc[b]));
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
    }

    const int eq_w_exc = simd_prefix_exclusive_sum(eq);
    if (lane == 31u) warp_tot[warp] = eq_w_exc + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int eq_prefix = eq_w_exc;
    for (uint w = 0u; w < warp; ++w) eq_prefix += warp_tot[w];
    const int my_eq = clamp(eq_budget - eq_prefix, 0, eq);
    const int sel_blocks = gt + my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sel_w_exc = simd_prefix_exclusive_sum(sel_blocks);
    if (lane == 31u) warp_tot[warp] = sel_w_exc + sel_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sel_prefix = sel_w_exc;
    for (uint w = 0u; w < warp; ++w) sel_prefix += warp_tot[w];

    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    int wpos = sel_prefix * idx_block;
    int eq_left = my_eq;
    if (cached) {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b >= b1) break;
            const uint k = uint(k_reg[r]);
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < out_cnt) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < out_cnt) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            }
        }
    } else {
        for (int b = b0; b < b1; ++b) {
            const uint k = min(32767u, uint(sc[b]));
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < out_cnt) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) {
                    if (wpos < out_cnt) out[wpos] = b * idx_block + c;
                    ++wpos;
                }
            }
        }
    }
    for (int t = int(tid); t < n_tail; t += 256) {
        const int idx = total_full + t;
        if (idx < out_cnt) out[idx] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}
template [[host_name("q4_qsa_topk_u16_small_4")]]
kernel decltype(q4_qsa_topk_u16_small_kernel<4>) q4_qsa_topk_u16_small_kernel<4>;

// 2-pass 10-bit+5-bit radix QSA top-K over monotonic uint16_t scores for all score_stride > 1024.
// Zero-bucket register fast-path cuts hist[0] atomics to <= 8/TG; 14.4 KiB TGSM (< 16 KiB, 2 TGs/core),
// 0 B scratch, 27-bit block IDs, exact ascending block_id tie-breaking, sel_cap clamping.
// Grid: {rows, 1, 1}, Threads: 256 (8 warps).
kernel void q4_qsa_topk_u16_2pass(constant Q4Args& a [[buffer(0)]],
                                  uint qi [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[1024];   // 4,096 B
    threadgroup uint s_cand[2048];        // 8,192 B (packs ((k & 31u) << 27u) | uint(b))
    threadgroup uint s_gt[512];           // 2,048 B (sentinel 0xFFFFFFFFu; supports nv < 2^27)
    threadgroup int s_wt[8];              //    32 B
    threadgroup int s_target_bin;         //     4 B
    threadgroup int s_above;              //     4 B
    threadgroup int s_digit;              //     4 B
    threadgroup int s_chunk_tot;          //     4 B
    threadgroup atomic_int s_gt_cnt;      //     4 B
    threadgroup atomic_int s_cand_cnt;    //     4 B
    threadgroup atomic_int s_eq_cnt;      //     4 B
    static_assert(sizeof(atomic_uint) * 1024u + sizeof(uint) * 2048u + sizeof(uint) * 512u +
                  sizeof(int) * 12u + sizeof(atomic_int) * 3u <= 16384u,
                  "q4_qsa_topk_u16_2pass TGSM must be <= 16 KiB");

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const bool aligned8 = (a.n[5] != 0);
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const ushort* score = static_cast<device const ushort*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long p = at ? (a.n[7] != 0 ? at[2 * int(qi)] : (at[0] + long(qi))) : (a.pos + long(qi));
    const int n_kv = max(0, int(p + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += 256) out[j] = j;
        return;
    }

    const int nv_eff = min(nv, score_stride);
    if (nv_eff <= top_blocks) {
        const int total_full = nv_eff * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += 256) out[j] = j;
        for (int t = int(tid); full_emit + t < out_cnt; t += 256) out[full_emit + t] = nv * idx_block + t;
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    device const ushort* sc = score + ulong(qi) * ulong(score_stride);
    const int nv8 = nv_eff >> 3;

    // Pass 1: 10-bit coarse histogram (bin = min(32767u, uint(raw)) >> 5u) with zero-bucket register fast-path.
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        atomic_store_explicit(&hist[tid + j * 256u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_bin0 = 0u;
    if (aligned8) {
        device const uint4* sc8 = reinterpret_cast<device const uint4*>(sc);
        for (int i = int(tid); i < nv8; i += 256) {
            const uint4 v = sc8[i];
            const ushort4 lo4 = as_type<ushort4>(v.xy);
            const ushort4 hi4 = as_type<ushort4>(v.zw);
            const uint bs[8] = {
                min(32767u, uint(lo4.x)) >> 5u, min(32767u, uint(lo4.y)) >> 5u,
                min(32767u, uint(lo4.z)) >> 5u, min(32767u, uint(lo4.w)) >> 5u,
                min(32767u, uint(hi4.x)) >> 5u, min(32767u, uint(hi4.y)) >> 5u,
                min(32767u, uint(hi4.z)) >> 5u, min(32767u, uint(hi4.w)) >> 5u
            };
#pragma clang loop unroll(full)
            for (int l8 = 0; l8 < 8; ++l8) {
                const uint bin = bs[l8];
                if (bin == 0u) ++local_bin0;
                else atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        const int b_tail = (nv8 << 3) + int(tid);
        if (b_tail < nv_eff) {
            const uint bin = min(32767u, uint(sc[b_tail])) >> 5u;
            if (bin == 0u) ++local_bin0;
            else atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    } else {
        for (int b = int(tid); b < nv_eff; b += 256) {
            const uint bin = min(32767u, uint(sc[b])) >> 5u;
            if (bin == 0u) ++local_bin0;
            else atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
    const uint warp_b0 = simd_sum(local_bin0);
    if (lane == 0u && warp_b0 > 0u) {
        atomic_fetch_add_explicit(&hist[0], warp_b0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 1024-bin descending prefix scan (each tid scans 4 bins).
    const uint rev_base = tid * 4u;
    uint h4[4];
    int t_sum = 0;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = atomic_load_explicit(&hist[1023u - (rev_base + j)], memory_order_relaxed);
        h4[j] = c;
        t_sum += int(c);
    }
    const int wp = simd_prefix_exclusive_sum(t_sum);
    if (lane == 31u) s_wt[warp] = wp + t_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < 8u) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cur = s_wt[warp] + wp;
    if (cur < top_blocks && (cur + t_sum >= top_blocks || tid == 255u)) {
        for (uint j = 0u; j < 4u; ++j) {
            const int c = int(h4[j]);
            const int nxt = cur + c;
            const int bin = 1023 - int(rev_base + j);
            if (cur < top_blocks && (nxt >= top_blocks || bin == 0)) {
                s_target_bin = bin;
                s_above = cur;
                break;
            }
            cur = nxt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tbin = uint(s_target_bin);
    const int above = s_above;
    const uint bkt_cnt = atomic_load_explicit(&hist[tbin], memory_order_relaxed);

    // Pass 2 Fast Path: exact 2-DRAM-pass collection + in-TGSM 32-bin refinement + ascending ID tie-break + bitonic sort.
    if (top_blocks > 0 && top_blocks <= 512 && nv_eff < (1 << 27) && bkt_cnt <= 2048u) {
        if (tid == 0u) {
            atomic_store_explicit(&s_gt_cnt, 0, memory_order_relaxed);
            atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (aligned8) {
            device const uint4* sc8 = reinterpret_cast<device const uint4*>(sc);
            for (int i = int(tid); i < nv8; i += 256) {
                const uint4 v = sc8[i];
                const int b0 = i << 3;
                const ushort4 lo4 = as_type<ushort4>(v.xy);
                const ushort4 hi4 = as_type<ushort4>(v.zw);
                const uint ks[8] = {
                    min(32767u, uint(lo4.x)), min(32767u, uint(lo4.y)),
                    min(32767u, uint(lo4.z)), min(32767u, uint(lo4.w)),
                    min(32767u, uint(hi4.x)), min(32767u, uint(hi4.y)),
                    min(32767u, uint(hi4.z)), min(32767u, uint(hi4.w))
                };
#pragma clang loop unroll(full)
                for (int l8 = 0; l8 < 8; ++l8) {
                    const uint k = ks[l8];
                    const uint bin = k >> 5u;
                    if (bin > tbin) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b0 + l8);
                    } else if (bin == tbin) {
                        const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                        s_cand[idx] = ((k & 31u) << 27u) | uint(b0 + l8);
                    }
                }
            }
            const int b_tail = (nv8 << 3) + int(tid);
            if (b_tail < nv_eff) {
                const uint k = min(32767u, uint(sc[b_tail]));
                const uint bin = k >> 5u;
                if (bin > tbin) {
                    s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b_tail);
                } else if (bin == tbin) {
                    const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                    s_cand[idx] = ((k & 31u) << 27u) | uint(b_tail);
                }
            }
        } else {
            for (int b = int(tid); b < nv_eff; b += 256) {
                const uint k = min(32767u, uint(sc[b]));
                const uint bin = k >> 5u;
                if (bin > tbin) {
                    s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = uint(b);
                } else if (bin == tbin) {
                    const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                    s_cand[idx] = ((k & 31u) << 27u) | uint(b);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);

        // Refine exact 5-bit low digit thr_lo in [0..31] using hist[0..31] over s_cand.
        if (tid < 32u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < n_cand; i += 256) {
            atomic_fetch_add_explicit(&hist[s_cand[i] >> 27u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const uint rev = 31u - lane;
            const int hval = int(atomic_load_explicit(&hist[rev], memory_order_relaxed));
            const int wp3 = simd_prefix_exclusive_sum(hval);
            const int cum_before = above + wp3;
            const int cum_after = cum_before + hval;
            if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
                s_digit = int(rev);
                s_above = cum_before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thr_lo = uint(s_digit);
        const int eq_budget = top_blocks - s_above;

        if (tid == 0u) atomic_store_explicit(&s_eq_cnt, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < n_cand; i += 256) {
            const uint packed = s_cand[i];
            const uint lo = packed >> 27u;
            if (lo > thr_lo) {
                s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = packed & 0x07FFFFFFu;
            } else if (lo == thr_lo) {
                atomic_fetch_add_explicit(&s_eq_cnt, 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int n_eq = atomic_load_explicit(&s_eq_cnt, memory_order_relaxed);
        if (eq_budget > 0) {
            if (n_eq <= eq_budget) {
                for (int i = int(tid); i < n_cand; i += 256) {
                    const uint packed = s_cand[i];
                    if ((packed >> 27u) == thr_lo) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = packed & 0x07FFFFFFu;
                    }
                }
            } else {
                const int start_shift = (nv_eff > 16777216) ? 24 : ((nv_eff > 65536) ? 16 : 8);
                uint id_prefix = 0u;
                int below = 0;
                for (int shift = start_shift; shift >= 0; shift -= 8) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint hi_mask = (shift == start_shift) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
                    for (int i = int(tid); i < n_cand; i += 256) {
                        const uint packed = s_cand[i];
                        if ((packed >> 27u) == thr_lo) {
                            const uint id = packed & 0x07FFFFFFu;
                            if ((id & hi_mask) == id_prefix) {
                                atomic_fetch_add_explicit(&hist[(id >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int hval = int(atomic_load_explicit(&hist[tid], memory_order_relaxed));
                    const int wpe = simd_prefix_exclusive_sum(hval);
                    if (lane == 31u) s_wt[warp] = wpe + hval;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        const int wt = (lane < 8u) ? s_wt[lane] : 0;
                        const int wpp = simd_prefix_exclusive_sum(wt);
                        if (lane < 8u) s_wt[lane] = wpp;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const int cum_before = below + s_wt[warp] + wpe;
                    const int cum_after = cum_before + hval;
                    if (cum_before < eq_budget && (cum_after >= eq_budget || tid == 255u)) {
                        s_digit = int(tid);
                        s_above = cum_before;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    id_prefix |= uint(s_digit) << uint(shift);
                    below = s_above;
                }
                const uint id_thr = id_prefix;
                for (int i = int(tid); i < n_cand; i += 256) {
                    const uint packed = s_cand[i];
                    if ((packed >> 27u) == thr_lo) {
                        const uint id = packed & 0x07FFFFFFu;
                        if (id <= id_thr) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = id;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = int(tid); j < 512; j += 256) {
            if (j >= top_blocks) s_gt[j] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 2u; k <= 512u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const uint pos = ((tid & ~(j - 1u)) << 1u) | (tid & (j - 1u));
                const uint ix0 = pos;
                const uint ix1 = pos + j;
                const bool asc = ((ix0 & k) == 0u);
                const uint v0 = s_gt[ix0];
                const uint v1 = s_gt[ix1];
                if ((v0 > v1) == asc) {
                    s_gt[ix0] = v1;
                    s_gt[ix1] = v0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const int total_full = top_blocks * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += 256) {
            out[j] = int(s_gt[j / idx_block]) * idx_block + (j % idx_block);
        }
        for (int t = int(tid); t < n_tail; t += 256) {
            const int idx = total_full + t;
            if (idx < out_cnt) out[idx] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    // Pass 2 Fallback Path (bkt_cnt > 2048 || top_blocks > 512 || nv_eff >= 2^27):
    // 1 single 32-bin histogram over bin == tbin with register local_lo0/local_lo1 fast-path -> streaming selection.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint local_lo0 = 0u;
    uint local_lo1 = 0u;
    if (aligned8) {
        device const uint4* sc8 = reinterpret_cast<device const uint4*>(sc);
        for (int i = int(tid); i < nv8; i += 256) {
            const uint4 v = sc8[i];
            const ushort4 lo4 = as_type<ushort4>(v.xy);
            const ushort4 hi4 = as_type<ushort4>(v.zw);
            const uint ks[8] = {
                min(32767u, uint(lo4.x)), min(32767u, uint(lo4.y)),
                min(32767u, uint(lo4.z)), min(32767u, uint(lo4.w)),
                min(32767u, uint(hi4.x)), min(32767u, uint(hi4.y)),
                min(32767u, uint(hi4.z)), min(32767u, uint(hi4.w))
            };
#pragma clang loop unroll(full)
            for (int l8 = 0; l8 < 8; ++l8) {
                const uint k = ks[l8];
                if ((k >> 5u) == tbin) {
                    const uint lo = k & 31u;
                    if (lo == 0u) ++local_lo0;
                    else if (lo == 1u) ++local_lo1;
                    else atomic_fetch_add_explicit(&hist[lo], 1u, memory_order_relaxed);
                }
            }
        }
        const int b_tail = (nv8 << 3) + int(tid);
        if (b_tail < nv_eff) {
            const uint k = min(32767u, uint(sc[b_tail]));
            if ((k >> 5u) == tbin) {
                const uint lo = k & 31u;
                if (lo == 0u) ++local_lo0;
                else if (lo == 1u) ++local_lo1;
                else atomic_fetch_add_explicit(&hist[lo], 1u, memory_order_relaxed);
            }
        }
    } else {
        for (int b = int(tid); b < nv_eff; b += 256) {
            const uint k = min(32767u, uint(sc[b]));
            if ((k >> 5u) == tbin) {
                const uint lo = k & 31u;
                if (lo == 0u) ++local_lo0;
                else if (lo == 1u) ++local_lo1;
                else atomic_fetch_add_explicit(&hist[lo], 1u, memory_order_relaxed);
            }
        }
    }
    const uint warp_lo0 = simd_sum(local_lo0);
    const uint warp_lo1 = simd_sum(local_lo1);
    if (lane == 0u) {
        if (warp_lo0 > 0u) atomic_fetch_add_explicit(&hist[0], warp_lo0, memory_order_relaxed);
        if (warp_lo1 > 0u) atomic_fetch_add_explicit(&hist[1], warp_lo1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warp == 0u) {
        const uint rev = 31u - lane;
        const int hval = int(atomic_load_explicit(&hist[rev], memory_order_relaxed));
        const int wp3 = simd_prefix_exclusive_sum(hval);
        const int cum_before = above + wp3;
        const int cum_after = cum_before + hval;
        if (cum_before < top_blocks && (cum_after >= top_blocks || rev == 0u)) {
            s_digit = int(rev);
            s_above = cum_before;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thr = (tbin << 5u) | uint(s_digit);
    int eq_rem = top_blocks - s_above;
    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    const int full_emit = min(total_full, out_cnt);
    int out_pos = 0;
    threadgroup int* s_win = reinterpret_cast<threadgroup int*>(s_cand);
    for (int c = 0; c < nv_eff && out_pos < top_blocks; c += 256) {
        const int b = c + int(tid);
        const uint key = (b < nv_eff) ? min(32767u, uint(sc[b])) : 0u;
        const bool is_gt = (b < nv_eff) && (key > thr);
        const bool is_eq = (b < nv_eff) && (key == thr);
        const int packed = (is_gt ? 0x10000 : 0) | (is_eq ? 1 : 0);
        const int wp2 = simd_prefix_exclusive_sum(packed);
        if (lane == 31u) s_wt[warp] = wp2 + packed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 8u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 8u) s_wt[lane] = wpp;
            if (lane == 7u) s_chunk_tot = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int p_tot = s_wt[warp] + wp2;
        const int gt_before = p_tot >> 16;
        const int eq_before = p_tot & 0xffff;
        if (is_gt || (is_eq && eq_before < eq_rem)) {
            const int slot = out_pos + gt_before + min(eq_before, eq_rem);
            if (top_blocks <= 2048) {
                s_win[slot] = b;
            } else {
                const int base = b * idx_block;
                for (int j = 0; j < idx_block; ++j) {
                    const int oidx = slot * idx_block + j;
                    if (oidx < full_emit) out[oidx] = base + j;
                }
            }
        }
        const int ctot = s_chunk_tot;
        const int chunk_gt = ctot >> 16;
        const int chunk_eq = ctot & 0xffff;
        const int took_eq = min(chunk_eq, eq_rem);
        out_pos += chunk_gt + took_eq;
        eq_rem -= took_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (top_blocks <= 2048) {
        for (int j = int(tid); j < full_emit; j += 256) {
            out[j] = s_win[j / idx_block] * idx_block + (j % idx_block);
        }
    }
    for (int t = int(tid); t < n_tail; t += 256) {
        const int idx = total_full + t;
        if (idx < out_cnt) out[idx] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}

// ---- Opt-in Parallel Decode QSA Top-K (STRATA_METAL_QSA_TOPK_DECODE_PAR=1, default OFF) ----
// Monotone 11-bit bucket mapping tuned for Qwen4 ReLU QSA scores:
// bin 0 covers key < order_key_safe(0.0625f) (NaN/-Inf/negative/tiny positive),
// bins 1..2046 partition [0xBD800000, 0xC57E0000) in 2^16-key steps (~0.0625..4064),
// bin 2047 covers key >= 0xC57E0000 (huge positive and +Inf).
inline uint qsa_dp_bucket11(uint k) {
    if (k < 0xBD800000u) return 0u;
    const uint rel = (k - 0xBD800000u) >> 16u;
    return (rel < 2046u) ? (rel + 1u) : 2047u;
}

// 1-dispatch register-cached 11-bit zero-skip bucket + zero-sort bitset QSA top-K (stride 4097..16384).
// Covers nv_eff <= min(THREADS * MAX_PER, BIT_WORDS * 32) with 0 GPU scratch bytes, 0 DRAM re-reads,
// 0 bitonic sort, and 0 ID-radix passes.
// Grid: {rows, 1, 1}, Threads: THREADS (512 or 1024).
template <int THREADS, int MAX_PER, int BIT_WORDS>
kernel void q4_qsa_topk_dp_fast_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint qi [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    constexpr int WARPS = THREADS / 32;
    constexpr int HIST_PER = 2048 / THREADS;

    threadgroup uint s_hist_raw[2048];           // 8,192 B (atomic 11-bit hist; aliased as s_cand_key+s_cand_id or h8)
    threadgroup atomic_uint s_sub_hist[256];     // 1,024 B (sub-bucket refinement for tbin in 1..2047)
    threadgroup atomic_uint s_bits[BIT_WORDS];   // 1,024 B (256) or 2,048 B (512)
    threadgroup atomic_uint s_eq_bits[BIT_WORDS];// 1,024 B (256) or 2,048 B (512)
    threadgroup int s_wt[32];                    //   128 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_digit;
    threadgroup int s_exact;
    threadgroup atomic_int s_cand_cnt;
    threadgroup atomic_uint s_has_sub;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const bool aligned4 = (a.n[5] != 0);
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += THREADS) out[j] = j;
        return;
    }

    const int nv_eff = min(nv, score_stride);
    if (nv_eff <= top_blocks) {
        const int total_full = nv_eff * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += THREADS) out[j] = j;
        for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) out[full_emit + t] = nv * idx_block + t;
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    device const float* sc = score + ulong(qi) * ulong(score_stride);
    int per = (nv_eff + THREADS - 1) / THREADS;
    if (aligned4 && per > 4 && per < MAX_PER) {
        per = min(MAX_PER, (per + 3) & ~3);
    }
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, nv_eff);

    uint k_reg[MAX_PER];
    if (aligned4 && ((b0 & 3) == 0)) {
#pragma clang loop unroll(full)
        for (int q = 0; q < MAX_PER / 4; ++q) {
            const int b = b0 + q * 4;
            if (b + 4 <= b1) {
                const float4 v = *reinterpret_cast<device const float4*>(sc + b);
                k_reg[q * 4 + 0] = order_key_safe(v.x);
                k_reg[q * 4 + 1] = order_key_safe(v.y);
                k_reg[q * 4 + 2] = order_key_safe(v.z);
                k_reg[q * 4 + 3] = order_key_safe(v.w);
            } else {
                k_reg[q * 4 + 0] = (b + 0 < b1) ? order_key_safe(sc[b + 0]) : 0u;
                k_reg[q * 4 + 1] = (b + 1 < b1) ? order_key_safe(sc[b + 1]) : 0u;
                k_reg[q * 4 + 2] = (b + 2 < b1) ? order_key_safe(sc[b + 2]) : 0u;
                k_reg[q * 4 + 3] = (b + 3 < b1) ? order_key_safe(sc[b + 3]) : 0u;
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            k_reg[r] = (b < b1) ? order_key_safe(sc[b]) : 0u;
        }
    }

    threadgroup atomic_uint* s_hist = reinterpret_cast<threadgroup atomic_uint*>(s_hist_raw);
#pragma clang loop unroll(full)
    for (int j = 0; j < HIST_PER; ++j) {
        const uint bin = tid + uint(j * THREADS);
        if (bin != 0u) atomic_store_explicit(&s_hist[bin], 0u, memory_order_relaxed);
    }
    if (int(tid) < BIT_WORDS) {
        atomic_store_explicit(&s_bits[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&s_eq_bits[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
        atomic_store_explicit(&s_has_sub, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-skip 11-bit bucket histogram: skip all keys < 0xBD800000 (bin 0).
#pragma clang loop unroll(full)
    for (int r = 0; r < MAX_PER; ++r) {
        if (b0 + r < b1) {
            const uint k = k_reg[r];
            if (k >= 0xBD800000u) {
                atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k)], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix scan over bins 2047..1 (bin 0 treated as 0u).
    const uint rev_base = tid * uint(HIST_PER);
    uint h_loc[HIST_PER];
    int t_sum = 0;
#pragma clang loop unroll(full)
    for (int j = 0; j < HIST_PER; ++j) {
        const int bin = 2047 - int(rev_base + uint(j));
        const uint c = (bin > 0) ? atomic_load_explicit(&s_hist[uint(bin)], memory_order_relaxed) : 0u;
        h_loc[j] = c;
        t_sum += int(c);
    }
    const int wp = simd_prefix_exclusive_sum(t_sum);
    if (lane == 31u) s_wt[warp] = wp + t_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (int(lane) < WARPS) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (int(lane) < WARPS) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cur = s_wt[warp] + wp;
    if (tid == uint(THREADS - 1)) {
        s_total_nz = cur + t_sum;
    }
    if (cur < top_blocks && cur + t_sum >= top_blocks) {
        for (int j = 0; j < HIST_PER; ++j) {
            const int c = int(h_loc[j]);
            const int nxt = cur + c;
            const int bin = 2047 - int(rev_base + uint(j));
            if (bin > 0 && cur < top_blocks && nxt >= top_blocks) {
                s_target_bin = bin;
                s_above = cur;
                s_bkt_cnt = c;
                break;
            }
            cur = nxt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    int target_bin = s_target_bin;
    int above_b = s_above;
    int bkt_cnt = s_bkt_cnt;
    if (total_nz < top_blocks) {
        target_bin = 0;
        above_b = total_nz;
        bkt_cnt = nv_eff - total_nz;
    }

    const uint tbin = uint(target_bin);
    const int eq_need_total = top_blocks - above_b;
    bool exact_cut = false;
    int eq_budget = 0;

    if (bkt_cnt == eq_need_total) {
        // Fast case 1: exact bucket cut (zero candidate gather, zero sub-radix, zero eq_bits).
        exact_cut = true;
        eq_budget = 0;
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b < b1) {
                const uint k = k_reg[r];
                if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                    atomic_fetch_or_explicit(&s_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                }
            }
        }
    } else if (tbin != 0u && bkt_cnt <= 1024) {
        // Fast case 2: gather <= 1024 candidates into aliased s_hist_raw[0..2047] and refine in s_sub_hist[256].
        threadgroup uint* s_cand_key = s_hist_raw;
        threadgroup int* s_cand_id = reinterpret_cast<threadgroup int*>(s_hist_raw + 1024);
#pragma clang loop unroll(full)
        for (int r = 0; r < MAX_PER; ++r) {
            const int b = b0 + r;
            if (b < b1) {
                const uint k = k_reg[r];
                if (k >= 0xBD800000u) {
                    const uint bin = qsa_dp_bucket11(k);
                    if (bin > tbin) {
                        atomic_fetch_or_explicit(&s_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                    } else if (bin == tbin) {
                        const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                        s_cand_key[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                        s_cand_id[idx] = b;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);
        const int start_shift = (tbin == 2047u) ? 24 : 8;
        uint prefix = (tbin == 2047u) ? 0u : ((tbin - 1u) << 16u);
        int above_c = 0;
        for (int shift = start_shift; shift >= 0; shift -= 8) {
            if (tid < 256u) atomic_store_explicit(&s_sub_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi_mask = (shift == start_shift) ? 0u : (0xffffffffu << uint(shift + 8));
            const uint p_hi = prefix & hi_mask;
            for (int i = int(tid); i < n_cand; i += THREADS) {
                const uint rel = s_cand_key[i];
                if ((rel & hi_mask) == p_hi) {
                    atomic_fetch_add_explicit(&s_sub_hist[(rel >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int h_val = 0;
            int w_inc = 0;
            if (warp < 8u) {
                const uint rev = 255u - tid;
                h_val = int(atomic_load_explicit(&s_sub_hist[rev], memory_order_relaxed));
                w_inc = simd_prefix_inclusive_sum(h_val);
                if (lane == 31u) s_wt[warp] = w_inc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp < 8u) {
                int w_off = 0;
                for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                const int cum_inc = above_c + w_off + w_inc;
                const int cum_exc = cum_inc - h_val;
                if (cum_exc < eq_need_total && (cum_inc >= eq_need_total || tid == 255u)) {
                    s_digit = 255 - int(tid);
                    s_above = cum_exc;
                    s_exact = (cum_inc == eq_need_total) ? 1 : 0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= uint(s_digit) << uint(shift);
            above_c = s_above;
            exact_cut = (s_exact != 0);
            if (exact_cut) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint thr = prefix;
        eq_budget = exact_cut ? 0 : (eq_need_total - above_c);
        for (int i = int(tid); i < n_cand; i += THREADS) {
            const uint rel = s_cand_key[i];
            const uint id = uint(s_cand_id[i]);
            if (exact_cut ? (rel >= thr) : (rel > thr)) {
                atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
            } else if (!exact_cut && rel == thr) {
                atomic_fetch_or_explicit(&s_eq_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
            }
        }
    } else {
        // Case 3 (rare fallback): tbin == 0 or bkt_cnt > 1024.
        // For tbin == 0, detect uniform NaN-only (0u) or -Inf-only (0x007FFFFFu) sub-buckets in 1 pass.
        bool skip_radix = false;
        uint sub_thr = 0u;
        if (tbin == 0u) {
            uint sub_mask = 0u;
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                if (b0 + r < b1) {
                    const uint k = k_reg[r];
                    if (k < 0xBD800000u) {
                        sub_mask |= (k == 0u) ? 1u : ((k == 0x007FFFFFu) ? 2u : 4u);
                    }
                }
            }
            if (sub_mask != 0u) atomic_fetch_or_explicit(&s_has_sub, sub_mask, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint all_sub = atomic_load_explicit(&s_has_sub, memory_order_relaxed);
            if ((all_sub & 4u) == 0u && popcount(all_sub) == 1u) {
                skip_radix = true;
                sub_thr = (all_sub == 2u) ? 0x007FFFFFu : 0u;
            }
        }
        if (skip_radix) {
            exact_cut = false;
            eq_budget = eq_need_total;
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                const int b = b0 + r;
                if (b < b1) {
                    const uint k = k_reg[r];
                    if (k > sub_thr) {
                        atomic_fetch_or_explicit(&s_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                    } else if (k == sub_thr) {
                        atomic_fetch_or_explicit(&s_eq_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            // Exact 8-bank 4-pass MSB radix over k_reg[] reusing s_hist_raw (8,192 B).
            threadgroup atomic_uint* h8 = reinterpret_cast<threadgroup atomic_uint*>(s_hist_raw);
            const uint hbank = warp & 7u;
            uint prefix = 0u;
            int above_fb = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
#pragma clang loop unroll(full)
                for (int j = 0; j < HIST_PER; ++j) {
                    atomic_store_explicit(&h8[int(tid) + j * THREADS], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
                if (shift == 24) {
#pragma clang loop unroll(full)
                    for (int r = 0; r < MAX_PER; ++r) {
                        if (b0 + r < b1) {
                            atomic_fetch_add_explicit(&h8[hbank * 256u + (k_reg[r] >> 24u)], 1u, memory_order_relaxed);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    for (int r = 0; r < MAX_PER; ++r) {
                        if (b0 + r < b1) {
                            const uint k = k_reg[r];
                            if ((k & hi_mask) == prefix) {
                                atomic_fetch_add_explicit(&h8[hbank * 256u + ((k >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int h_val = 0;
                int w_inc = 0;
                if (warp < 8u) {
                    const uint rev = 255u - tid;
                    uint h_sum = 0u;
#pragma clang loop unroll(full)
                    for (uint hb = 0u; hb < 8u; ++hb) {
                        h_sum += atomic_load_explicit(&h8[hb * 256u + rev], memory_order_relaxed);
                    }
                    h_val = int(h_sum);
                    w_inc = simd_prefix_inclusive_sum(h_val);
                    if (lane == 31u) s_wt[warp] = w_inc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp < 8u) {
                    int w_off = 0;
                    for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                    const int cum_inc = above_fb + w_off + w_inc;
                    const int cum_exc = cum_inc - h_val;
                    if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
                        s_digit = 255 - int(tid);
                        s_above = cum_exc;
                        s_exact = (cum_inc == top_blocks) ? 1 : 0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= uint(s_digit) << uint(shift);
                above_fb = s_above;
                exact_cut = (s_exact != 0);
                if (exact_cut) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint thr = prefix;
            eq_budget = exact_cut ? 0 : (top_blocks - above_fb);
#pragma clang loop unroll(full)
            for (int r = 0; r < MAX_PER; ++r) {
                const int b = b0 + r;
                if (b < b1) {
                    const uint k = k_reg[r];
                    if (exact_cut ? (k >= thr) : (k > thr)) {
                        atomic_fetch_or_explicit(&s_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                    } else if (!exact_cut && k == thr) {
                        atomic_fetch_or_explicit(&s_eq_bits[uint(b) >> 5u], 1u << (uint(b) & 31u), memory_order_relaxed);
                    }
                }
            }
        }
    }

    // Zero-sort, zero-ID-radix tie-break + strictly ascending emit (each thread owns at most 1 bitset word).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint word = (int(tid) < BIT_WORDS) ? atomic_load_explicit(&s_bits[tid], memory_order_relaxed) : 0u;
    if (!exact_cut && eq_budget > 0) {
        const uint ew = (int(tid) < BIT_WORDS) ? atomic_load_explicit(&s_eq_bits[tid], memory_order_relaxed) : 0u;
        const int ec = int(popcount(ew));
        const int ewp = simd_prefix_exclusive_sum(ec);
        if (lane == 31u) s_wt[warp] = ewp + ec;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (int(lane) < WARPS) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (int(lane) < WARPS) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_exc = s_wt[warp] + ewp;
        const int take = clamp(eq_budget - eq_exc, 0, ec);
        if (take == ec) {
            word |= ew;
        } else if (take > 0) {
            uint keep = 0u;
            uint tmp = ew;
            for (int j = 0; j < take; ++j) {
                const uint lsb = tmp & (~tmp + 1u);
                keep |= lsb;
                tmp ^= lsb;
            }
            word |= keep;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int bc = (int(tid) < BIT_WORDS) ? int(popcount(word)) : 0;
    const int bwp = simd_prefix_exclusive_sum(bc);
    if (lane == 31u) s_wt[warp] = bwp + bc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (int(lane) < WARPS) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (int(lane) < WARPS) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int slot = s_wt[warp] + bwp;

    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    const int full_emit = min(total_full, out_cnt);
    const bool out_aligned4 = (idx_block == 4) && ((ulong(out) & 15ul) == 0ul);
    if (int(tid) < BIT_WORDS && word != 0u) {
        const int blk_base = int(tid) * 32;
        while (word != 0u) {
            const uint bit = ctz(word);
            word &= (word - 1u);
            const int base_idx = slot * idx_block;
            if (base_idx >= full_emit) break;
            const int b = blk_base + int(bit);
            if (out_aligned4 && base_idx + 4 <= full_emit) {
                const int b4 = b * 4;
                *reinterpret_cast<device int4*>(out + base_idx) = int4(b4, b4 + 1, b4 + 2, b4 + 3);
            } else {
                const int tok_base = b * idx_block;
                for (int c = 0; c < idx_block && base_idx + c < full_emit; ++c) {
                    out[base_idx + c] = tok_base + c;
                }
            }
            ++slot;
        }
    }
    for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) {
        out[full_emit + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}

template [[host_name("q4_qsa_topk_dp_fast_8")]]
kernel decltype(q4_qsa_topk_dp_fast_kernel<1024, 8, 256>) q4_qsa_topk_dp_fast_kernel<1024, 8, 256>;
template [[host_name("q4_qsa_topk_dp_fast_16")]]
kernel decltype(q4_qsa_topk_dp_fast_kernel<1024, 16, 512>) q4_qsa_topk_dp_fast_kernel<1024, 16, 512>;
template [[host_name("q4_qsa_topk_dp_fast_512_16")]]
kernel decltype(q4_qsa_topk_dp_fast_kernel<512, 16, 256>) q4_qsa_topk_dp_fast_kernel<512, 16, 256>;
template [[host_name("q4_qsa_topk_dp_fast_32")]]
kernel decltype(q4_qsa_topk_dp_fast_kernel<512, 32, 512>) q4_qsa_topk_dp_fast_kernel<512, 32, 512>;

// Stage 1 of opt-in parallel 2-stage decode QSA top-K (score_stride > 16384).
// Grid: {n_parts, rows, 1}, Threads: 256. TGSM: 8,192 B.
// Invariant: g_hist[qi * 2048 + 0] is never written by dp_hist and never read by dp_select (stays 0u forever).
// Bins 1..2047 start all-zero (guaranteed by init memset + Stage 2 exchange-to-zero).
kernel void q4_qsa_topk_dp_hist_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint s_hist[2048];

    const int score_stride = a.n[0];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[4];
    const bool aligned4 = (a.n[5] != 0);

    const int part = int(group.x);
    const int qi = int(group.y);

    device const float* score = static_cast<device const float*>(a.p[0]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device atomic_uint* g_hist = static_cast<device atomic_uint*>(a.p[4]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    const int nv_eff = min(nv, score_stride);
    if (nv <= top_blocks || nv_eff <= top_blocks) return;

    const int chunk = ((nv_eff + n_parts - 1) / n_parts + 3) & ~3;
    const int s0 = part * chunk;
    const int s1 = min(s0 + chunk, nv_eff);
    if (s0 >= s1) return;

#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const uint bin = tid + j * 256u;
        if (bin != 0u) atomic_store_explicit(&s_hist[bin], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* sc = score + ulong(qi) * ulong(score_stride) + ulong(s0);
    const int len = s1 - s0;
    const int len4 = len >> 2;
    if (aligned4 && ((s0 & 3) == 0)) {
        device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
        for (int i = int(tid); i < len4; i += 256) {
            const float4 v = sc4[i];
            const uint k0 = order_key_safe(v.x), k1 = order_key_safe(v.y);
            const uint k2 = order_key_safe(v.z), k3 = order_key_safe(v.w);
            if (k0 >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k0)], 1u, memory_order_relaxed);
            if (k1 >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k1)], 1u, memory_order_relaxed);
            if (k2 >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k2)], 1u, memory_order_relaxed);
            if (k3 >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k3)], 1u, memory_order_relaxed);
        }
        const int tail = (len4 << 2) + int(tid);
        if (tail < len) {
            const uint k = order_key_safe(sc[tail]);
            if (k >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k)], 1u, memory_order_relaxed);
        }
    } else {
        for (int i = int(tid); i < len; i += 256) {
            const uint k = order_key_safe(sc[i]);
            if (k >= 0xBD800000u) atomic_fetch_add_explicit(&s_hist[qsa_dp_bucket11(k)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row_base = ulong(qi) * 2048ul;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        const uint bin = tid + j * 256u;
        if (bin != 0u) {
            const uint c = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
            if (c != 0u) {
                atomic_fetch_add_explicit(&g_hist[row_base + ulong(bin)], c, memory_order_relaxed);
            }
        }
    }
}

// Stage 2 of opt-in parallel 2-stage decode QSA top-K (score_stride > 16384).
// Grid: {rows, 1, 1}, Threads: 512 (16 warps). TGSM: 25,704 B (< 32 KiB).
// Reads & zeroes bins 1..2047 of g_hist[qi] via atomic_exchange(..., 0u) (bin 0 is never written/read).
// Uses zero-sort bitset tie-break & int4 emit for nv_eff <= 65536; falls back to s_gt + bitonic/chunked
// emit for nv_eff > 65536 (full 32-bit block IDs).
kernel void q4_qsa_topk_dp_select_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint qi [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint s_cand_key_raw[2048];  // 8,192 B (aliased as s_eq_bits[2048] or h8_fb[8][256])
    threadgroup int s_cand_id[2048];        // 8,192 B (full 32-bit block IDs)
    threadgroup uint s_bits_raw[2048];      // 8,192 B (s_bits[2048] for nv_eff<=65536; s_gt[1024] for >65536)
    threadgroup atomic_uint s_hist[256];    // 1,024 B
    threadgroup int s_wt[16];               //    64 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_digit;
    threadgroup int s_exact;
    threadgroup int s_chunk_tot;
    threadgroup atomic_int s_gt_cnt;
    threadgroup atomic_int s_cand_cnt;
    threadgroup atomic_uint s_has_sub;

    const int score_stride = a.n[0];
    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const bool aligned4 = (a.n[5] != 0);
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const float* score = static_cast<device const float*>(a.p[0]);
    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device atomic_uint* g_hist = static_cast<device atomic_uint*>(a.p[4]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += 512) out[j] = j;
        return;
    }

    const int nv_eff = min(nv, score_stride);
    if (nv_eff <= top_blocks) {
        const int total_full = nv_eff * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += 512) out[j] = j;
        for (int t = int(tid); full_emit + t < out_cnt; t += 512) out[full_emit + t] = nv * idx_block + t;
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    const bool use_bitset = (nv_eff <= 65536);
    const int n_words = (nv_eff + 31) >> 5;
    threadgroup atomic_uint* s_bits = reinterpret_cast<threadgroup atomic_uint*>(s_bits_raw);
    if (use_bitset) {
        for (int w = int(tid); w < n_words; w += 512) {
            atomic_store_explicit(&s_bits[w], 0u, memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        atomic_store_explicit(&s_gt_cnt, 0, memory_order_relaxed);
        atomic_store_explicit(&s_cand_cnt, 0, memory_order_relaxed);
        atomic_store_explicit(&s_has_sub, 0u, memory_order_relaxed);
    }

    // Consume and reset bins 1..2047 in descending order before checking bkt_cnt (bin 0 is never touched).
    const ulong row_base = ulong(qi) * 2048ul;
    const uint rev_base = tid * 4u;
    uint h4[4];
    int t_sum = 0;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const int bin = 2047 - int(rev_base + j);
        const uint c = (bin > 0) ? atomic_exchange_explicit(&g_hist[row_base + ulong(bin)], 0u, memory_order_relaxed) : 0u;
        h4[j] = c;
        t_sum += int(c);
    }
    const int wp = simd_prefix_exclusive_sum(t_sum);
    if (lane == 31u) s_wt[warp] = wp + t_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (int(lane) < 16) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (int(lane) < 16) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int cur = s_wt[warp] + wp;
    if (tid == 511u) {
        s_total_nz = cur + t_sum;
    }
    if (cur < top_blocks && cur + t_sum >= top_blocks) {
        for (uint j = 0u; j < 4u; ++j) {
            const int c = int(h4[j]);
            const int nxt = cur + c;
            const int bin = 2047 - int(rev_base + j);
            if (bin > 0 && cur < top_blocks && nxt >= top_blocks) {
                s_target_bin = bin;
                s_above = cur;
                s_bkt_cnt = c;
                break;
            }
            cur = nxt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    int target_bin = s_target_bin;
    int above_b = s_above;
    int bkt_cnt = s_bkt_cnt;
    if (total_nz < top_blocks) {
        target_bin = 0;
        above_b = total_nz;
        bkt_cnt = nv_eff - total_nz;
    }

    const uint tbin = uint(target_bin);
    const int eq_need_total = top_blocks - above_b;
    device const float* sc = score + ulong(qi) * ulong(score_stride);
    const int nv4 = nv_eff >> 2;

    if (use_bitset) {
        threadgroup atomic_uint* s_eq_bits = reinterpret_cast<threadgroup atomic_uint*>(s_cand_key_raw);
        bool exact_cut = false;
        int eq_budget = 0;

        if (bkt_cnt == eq_need_total) {
            exact_cut = true;
            eq_budget = 0;
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 512) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                            const uint id = uint(b0 + lane4);
                            atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv_eff) {
                    const uint k = order_key_safe(sc[b_tail]);
                    if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                        const uint id = uint(b_tail);
                        atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    }
                }
            } else {
                for (int b = int(tid); b < nv_eff; b += 512) {
                    const uint k = order_key_safe(sc[b]);
                    if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                        const uint id = uint(b);
                        atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    }
                }
            }
        } else if (tbin != 0u && bkt_cnt <= 2048) {
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 512) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        if (k >= 0xBD800000u) {
                            const uint bin = qsa_dp_bucket11(k);
                            if (bin > tbin) {
                                const uint id = uint(b0 + lane4);
                                atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                            } else if (bin == tbin) {
                                const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                                s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                                s_cand_id[idx] = b0 + lane4;
                            }
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv_eff) {
                    const uint k = order_key_safe(sc[b_tail]);
                    if (k >= 0xBD800000u) {
                        const uint bin = qsa_dp_bucket11(k);
                        if (bin > tbin) {
                            const uint id = uint(b_tail);
                            atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                        } else if (bin == tbin) {
                            const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                            s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                            s_cand_id[idx] = b_tail;
                        }
                    }
                }
            } else {
                for (int b = int(tid); b < nv_eff; b += 512) {
                    const uint k = order_key_safe(sc[b]);
                    if (k >= 0xBD800000u) {
                        const uint bin = qsa_dp_bucket11(k);
                        if (bin > tbin) {
                            const uint id = uint(b);
                            atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                        } else if (bin == tbin) {
                            const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                            s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                            s_cand_id[idx] = b;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);
            const int start_shift = (tbin == 2047u) ? 24 : 8;
            uint prefix = (tbin == 2047u) ? 0u : ((tbin - 1u) << 16u);
            int above_c = 0;
            for (int shift = start_shift; shift >= 0; shift -= 8) {
                if (tid < 256u) atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint hi_mask = (shift == start_shift) ? 0u : (0xffffffffu << uint(shift + 8));
                const uint p_hi = prefix & hi_mask;
                for (int i = int(tid); i < n_cand; i += 512) {
                    const uint rel = s_cand_key_raw[i];
                    if ((rel & hi_mask) == p_hi) {
                        atomic_fetch_add_explicit(&s_hist[(rel >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int h_val = 0;
                int w_inc = 0;
                if (warp < 8u) {
                    const uint rev = 255u - tid;
                    h_val = int(atomic_load_explicit(&s_hist[rev], memory_order_relaxed));
                    w_inc = simd_prefix_inclusive_sum(h_val);
                    if (lane == 31u) s_wt[warp] = w_inc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp < 8u) {
                    int w_off = 0;
                    for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                    const int cum_inc = above_c + w_off + w_inc;
                    const int cum_exc = cum_inc - h_val;
                    if (cum_exc < eq_need_total && (cum_inc >= eq_need_total || tid == 255u)) {
                        s_digit = 255 - int(tid);
                        s_above = cum_exc;
                        s_exact = (cum_inc == eq_need_total) ? 1 : 0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= uint(s_digit) << uint(shift);
                above_c = s_above;
                exact_cut = (s_exact != 0);
                if (exact_cut) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint thr = prefix;
            eq_budget = exact_cut ? 0 : (eq_need_total - above_c);
            for (int i = int(tid); i < n_cand; i += 512) {
                const uint rel = s_cand_key_raw[i];
                if (exact_cut ? (rel >= thr) : (rel > thr)) {
                    const uint id = uint(s_cand_id[i]);
                    atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    s_cand_id[i] = -1;
                } else if (exact_cut || rel != thr) {
                    s_cand_id[i] = -1;
                }
            }
            if (!exact_cut && eq_budget > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int w = int(tid); w < n_words; w += 512) {
                    atomic_store_explicit(&s_eq_bits[w], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = int(tid); i < n_cand; i += 512) {
                    const int id = s_cand_id[i];
                    if (id >= 0) {
                        atomic_fetch_or_explicit(&s_eq_bits[uint(id) >> 5u], 1u << (uint(id) & 31u), memory_order_relaxed);
                    }
                }
            }
        } else {
            bool skip_radix = false;
            uint thr = 0u;
            if (tbin == 0u) {
                uint sub_mask = 0u;
                if (aligned4) {
                    device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                    for (int i = int(tid); i < nv4; i += 512) {
                        const float4 v = sc4[i];
                        const uint ks[4] = {
                            order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                        };
#pragma clang loop unroll(full)
                        for (int lane4 = 0; lane4 < 4; ++lane4) {
                            const uint k = ks[lane4];
                            if (k < 0xBD800000u) sub_mask |= (k == 0u) ? 1u : ((k == 0x007FFFFFu) ? 2u : 4u);
                        }
                    }
                    const int b_tail = (nv4 << 2) + int(tid);
                    if (b_tail < nv_eff) {
                        const uint k = order_key_safe(sc[b_tail]);
                        if (k < 0xBD800000u) sub_mask |= (k == 0u) ? 1u : ((k == 0x007FFFFFu) ? 2u : 4u);
                    }
                } else {
                    for (int b = int(tid); b < nv_eff; b += 512) {
                        const uint k = order_key_safe(sc[b]);
                        if (k < 0xBD800000u) sub_mask |= (k == 0u) ? 1u : ((k == 0x007FFFFFu) ? 2u : 4u);
                    }
                }
                if (sub_mask != 0u) atomic_fetch_or_explicit(&s_has_sub, sub_mask, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint all_sub = atomic_load_explicit(&s_has_sub, memory_order_relaxed);
                if ((all_sub & 4u) == 0u && popcount(all_sub) == 1u) {
                    skip_radix = true;
                    thr = (all_sub == 2u) ? 0x007FFFFFu : 0u;
                    exact_cut = false;
                    eq_budget = eq_need_total;
                }
            }
            if (!skip_radix) {
                threadgroup atomic_uint* h8_fb = reinterpret_cast<threadgroup atomic_uint*>(s_cand_key_raw);
                const uint hbank = warp & 7u;
                uint prefix = 0u;
                int above_fb = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
#pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        atomic_store_explicit(&h8_fb[tid + j * 512u], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
                    if (aligned4) {
                        device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                        for (int i = int(tid); i < nv4; i += 512) {
                            const float4 v = sc4[i];
                            const uint k0 = order_key_safe(v.x), k1 = order_key_safe(v.y);
                            const uint k2 = order_key_safe(v.z), k3 = order_key_safe(v.w);
                            if (shift == 24) {
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k0 >> 24u)], 1u, memory_order_relaxed);
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k1 >> 24u)], 1u, memory_order_relaxed);
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k2 >> 24u)], 1u, memory_order_relaxed);
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k3 >> 24u)], 1u, memory_order_relaxed);
                            } else {
                                if ((k0 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k0 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                                if ((k1 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k1 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                                if ((k2 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k2 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                                if ((k3 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k3 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                            }
                        }
                        const int b_tail = (nv4 << 2) + int(tid);
                        if (b_tail < nv_eff) {
                            const uint k = order_key_safe(sc[b_tail]);
                            if (shift == 24 || (k & hi_mask) == prefix) {
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                            }
                        }
                    } else {
                        for (int b = int(tid); b < nv_eff; b += 512) {
                            const uint k = order_key_safe(sc[b]);
                            if (shift == 24 || (k & hi_mask) == prefix) {
                                atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int h_val = 0;
                    int w_inc = 0;
                    if (warp < 8u) {
                        const uint rev = 255u - tid;
                        uint h_sum = 0u;
#pragma clang loop unroll(full)
                        for (uint hb = 0u; hb < 8u; ++hb) {
                            h_sum += atomic_load_explicit(&h8_fb[hb * 256u + rev], memory_order_relaxed);
                        }
                        h_val = int(h_sum);
                        w_inc = simd_prefix_inclusive_sum(h_val);
                        if (lane == 31u) s_wt[warp] = w_inc;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp < 8u) {
                        int w_off = 0;
                        for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                        const int cum_inc = above_fb + w_off + w_inc;
                        const int cum_exc = cum_inc - h_val;
                        if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
                            s_digit = 255 - int(tid);
                            s_above = cum_exc;
                            s_exact = (cum_inc == top_blocks) ? 1 : 0;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    prefix |= uint(s_digit) << uint(shift);
                    above_fb = s_above;
                    exact_cut = (s_exact != 0);
                    if (exact_cut) break;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                thr = prefix;
                eq_budget = exact_cut ? 0 : (top_blocks - above_fb);
            }
            if (!exact_cut && eq_budget > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int w = int(tid); w < n_words; w += 512) {
                    atomic_store_explicit(&s_eq_bits[w], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const bool need_eq = (!exact_cut && eq_budget > 0);
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 512) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        const uint id = uint(b0 + lane4);
                        if (exact_cut ? (k >= thr) : (k > thr)) {
                            atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                        } else if (need_eq && k == thr) {
                            atomic_fetch_or_explicit(&s_eq_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv_eff) {
                    const uint k = order_key_safe(sc[b_tail]);
                    const uint id = uint(b_tail);
                    if (exact_cut ? (k >= thr) : (k > thr)) {
                        atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    } else if (need_eq && k == thr) {
                        atomic_fetch_or_explicit(&s_eq_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    }
                }
            } else {
                for (int b = int(tid); b < nv_eff; b += 512) {
                    const uint k = order_key_safe(sc[b]);
                    const uint id = uint(b);
                    if (exact_cut ? (k >= thr) : (k > thr)) {
                        atomic_fetch_or_explicit(&s_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    } else if (need_eq && k == thr) {
                        atomic_fetch_or_explicit(&s_eq_bits[id >> 5u], 1u << (id & 31u), memory_order_relaxed);
                    }
                }
            }
        }

        // Contiguous 4-word/thread zero-sort tie-break + int4 coalesced ascending emit (512 * 4 = 2048 words).
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int w0 = int(tid) * 4;
        uint w_bits[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            w_bits[j] = (w0 + j < n_words) ? atomic_load_explicit(&s_bits[w0 + j], memory_order_relaxed) : 0u;
        }
        if (!exact_cut && eq_budget > 0) {
            uint w_eq[4];
            int ec_sum = 0;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint ew = (w0 + j < n_words) ? atomic_load_explicit(&s_eq_bits[w0 + j], memory_order_relaxed) : 0u;
                w_eq[j] = ew;
                ec_sum += int(popcount(ew));
            }
            const int ewp = simd_prefix_exclusive_sum(ec_sum);
            if (lane == 31u) s_wt[warp] = ewp + ec_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                const int wt = (int(lane) < 16) ? s_wt[lane] : 0;
                const int wpp = simd_prefix_exclusive_sum(wt);
                if (int(lane) < 16) s_wt[lane] = wpp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int eq_rem_base = eq_budget - (s_wt[warp] + ewp);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const int ecj = int(popcount(w_eq[j]));
                const int take = clamp(eq_rem_base, 0, ecj);
                if (take == ecj) {
                    w_bits[j] |= w_eq[j];
                } else if (take > 0) {
                    uint keep = 0u;
                    uint tmp = w_eq[j];
                    for (int t = 0; t < take; ++t) {
                        const uint lsb = tmp & (~tmp + 1u);
                        keep |= lsb;
                        tmp ^= lsb;
                    }
                    w_bits[j] |= keep;
                }
                eq_rem_base -= ecj;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int bc_sum = int(popcount(w_bits[0]) + popcount(w_bits[1]) +
                               popcount(w_bits[2]) + popcount(w_bits[3]));
        const int bwp = simd_prefix_exclusive_sum(bc_sum);
        if (lane == 31u) s_wt[warp] = bwp + bc_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (int(lane) < 16) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (int(lane) < 16) s_wt[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int slot = s_wt[warp] + bwp;

        const int total_full = top_blocks * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        const bool out_aligned4 = (idx_block == 4) && ((ulong(out) & 15ul) == 0ul);
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            uint w = w_bits[j];
            const int blk_base = (w0 + j) * 32;
            while (w != 0u) {
                const uint bit = ctz(w);
                w &= (w - 1u);
                const int base_idx = slot * idx_block;
                if (base_idx >= full_emit) break;
                const int b = blk_base + int(bit);
                if (out_aligned4 && base_idx + 4 <= full_emit) {
                    const int b4 = b * 4;
                    *reinterpret_cast<device int4*>(out + base_idx) = int4(b4, b4 + 1, b4 + 2, b4 + 3);
                } else {
                    const int tok_base = b * idx_block;
                    for (int c = 0; c < idx_block && base_idx + c < full_emit; ++c) {
                        out[base_idx + c] = tok_base + c;
                    }
                }
                ++slot;
            }
        }
        for (int t = int(tid); full_emit + t < out_cnt; t += 512) {
            out[full_emit + t] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    // nv_eff > 65536 fallback: alias s_gt[1024] onto s_bits_raw[0..1023] for full 32-bit block IDs.
    threadgroup int* s_gt = reinterpret_cast<threadgroup int*>(s_bits_raw);
    if (bkt_cnt == eq_need_total || (tbin != 0u && bkt_cnt <= 2048)) {
        if (bkt_cnt == eq_need_total) {
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 512) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b0 + lane4;
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv_eff) {
                    const uint k = order_key_safe(sc[b_tail]);
                    if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b_tail;
                    }
                }
            } else {
                for (int b = int(tid); b < nv_eff; b += 512) {
                    const uint k = order_key_safe(sc[b]);
                    if (tbin == 0u || (k >= 0xBD800000u && qsa_dp_bucket11(k) >= tbin)) {
                        s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b;
                    }
                }
            }
        } else {
            if (aligned4) {
                device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
                for (int i = int(tid); i < nv4; i += 512) {
                    const float4 v = sc4[i];
                    const int b0 = i << 2;
                    const uint ks[4] = {
                        order_key_safe(v.x), order_key_safe(v.y), order_key_safe(v.z), order_key_safe(v.w)
                    };
#pragma clang loop unroll(full)
                    for (int lane4 = 0; lane4 < 4; ++lane4) {
                        const uint k = ks[lane4];
                        if (k >= 0xBD800000u) {
                            const uint bin = qsa_dp_bucket11(k);
                            if (bin > tbin) {
                                s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b0 + lane4;
                            } else if (bin == tbin) {
                                const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                                s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                                s_cand_id[idx] = b0 + lane4;
                            }
                        }
                    }
                }
                const int b_tail = (nv4 << 2) + int(tid);
                if (b_tail < nv_eff) {
                    const uint k = order_key_safe(sc[b_tail]);
                    if (k >= 0xBD800000u) {
                        const uint bin = qsa_dp_bucket11(k);
                        if (bin > tbin) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b_tail;
                        } else if (bin == tbin) {
                            const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                            s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                            s_cand_id[idx] = b_tail;
                        }
                    }
                }
            } else {
                for (int b = int(tid); b < nv_eff; b += 512) {
                    const uint k = order_key_safe(sc[b]);
                    if (k >= 0xBD800000u) {
                        const uint bin = qsa_dp_bucket11(k);
                        if (bin > tbin) {
                            s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = b;
                        } else if (bin == tbin) {
                            const int idx = atomic_fetch_add_explicit(&s_cand_cnt, 1, memory_order_relaxed);
                            s_cand_key_raw[idx] = (tbin == 2047u) ? k : (k - 0xBD800000u);
                            s_cand_id[idx] = b;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int n_cand = atomic_load_explicit(&s_cand_cnt, memory_order_relaxed);
            const int start_shift = (tbin == 2047u) ? 24 : 8;
            uint prefix = (tbin == 2047u) ? 0u : ((tbin - 1u) << 16u);
            int above_c = 0;
            bool exact_cut = false;
            for (int shift = start_shift; shift >= 0; shift -= 8) {
                if (tid < 256u) atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint hi_mask = (shift == start_shift) ? 0u : (0xffffffffu << uint(shift + 8));
                const uint p_hi = prefix & hi_mask;
                for (int i = int(tid); i < n_cand; i += 512) {
                    const uint rel = s_cand_key_raw[i];
                    if ((rel & hi_mask) == p_hi) {
                        atomic_fetch_add_explicit(&s_hist[(rel >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int h_val = 0;
                int w_inc = 0;
                if (warp < 8u) {
                    const uint rev = 255u - tid;
                    h_val = int(atomic_load_explicit(&s_hist[rev], memory_order_relaxed));
                    w_inc = simd_prefix_inclusive_sum(h_val);
                    if (lane == 31u) s_wt[warp] = w_inc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (warp < 8u) {
                    int w_off = 0;
                    for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                    const int cum_inc = above_c + w_off + w_inc;
                    const int cum_exc = cum_inc - h_val;
                    if (cum_exc < eq_need_total && (cum_inc >= eq_need_total || tid == 255u)) {
                        s_digit = 255 - int(tid);
                        s_above = cum_exc;
                        s_exact = (cum_inc == eq_need_total) ? 1 : 0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= uint(s_digit) << uint(shift);
                above_c = s_above;
                exact_cut = (s_exact != 0);
                if (exact_cut) break;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint thr = prefix;
            for (int i = int(tid); i < n_cand; i += 512) {
                const uint rel = s_cand_key_raw[i];
                if (exact_cut ? (rel >= thr) : (rel > thr)) {
                    s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = s_cand_id[i];
                }
            }
            if (!exact_cut) {
                const int eq_budget = eq_need_total - above_c;
                if (eq_budget > 0) {
                    uint id_prefix = 0u;
                    int below = 0;
                    for (int shift = 24; shift >= 0; shift -= 8) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid < 256u) atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
                        for (int i = int(tid); i < n_cand; i += 512) {
                            if (s_cand_key_raw[i] == thr) {
                                const uint id = uint(s_cand_id[i]);
                                if ((id & hi_mask) == id_prefix) {
                                    atomic_fetch_add_explicit(&s_hist[(id >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        int h_val = 0;
                        int w_inc = 0;
                        if (warp < 8u) {
                            h_val = int(atomic_load_explicit(&s_hist[tid], memory_order_relaxed));
                            w_inc = simd_prefix_inclusive_sum(h_val);
                            if (lane == 31u) s_wt[warp] = w_inc;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (warp < 8u) {
                            int w_off = 0;
                            for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
                            const int cum_inc = below + w_off + w_inc;
                            const int cum_exc = cum_inc - h_val;
                            if (cum_exc < eq_budget && (cum_inc >= eq_budget || tid == 255u)) {
                                s_digit = int(tid);
                                s_above = cum_exc;
                                s_exact = (cum_inc == eq_budget) ? 1 : 0;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        id_prefix |= uint(s_digit) << uint(shift);
                        below = s_above;
                        if (s_exact != 0) {
                            id_prefix |= (shift > 0) ? ((1u << uint(shift)) - 1u) : 0u;
                            break;
                        }
                    }
                    const uint id_thr = id_prefix;
                    for (int i = int(tid); i < n_cand; i += 512) {
                        if (s_cand_key_raw[i] == thr) {
                            const uint id = uint(s_cand_id[i]);
                            if (id <= id_thr) {
                                s_gt[atomic_fetch_add_explicit(&s_gt_cnt, 1, memory_order_relaxed)] = int(id);
                            }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint N = (top_blocks <= 512) ? 512u : 1024u;
        for (int j = int(tid); j < int(N); j += 512) {
            if (j >= top_blocks) s_gt[j] = 0x7fffffff;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_n = N >> 1u;
        for (uint k = 2u; k <= N; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint pair = tid; pair < half_n; pair += 512u) {
                    const uint pos = ((pair & ~(j - 1u)) << 1u) | (pair & (j - 1u));
                    const uint ix0 = pos;
                    const uint ix1 = pos + j;
                    const bool asc = ((ix0 & k) == 0u);
                    const int v0 = s_gt[ix0];
                    const int v1 = s_gt[ix1];
                    if ((v0 > v1) == asc) {
                        s_gt[ix0] = v1;
                        s_gt[ix1] = v0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const int total_full = top_blocks * idx_block;
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += 512) {
            out[j] = s_gt[j / idx_block] * idx_block + (j % idx_block);
        }
        for (int t = int(tid); full_emit + t < out_cnt; t += 512) {
            out[full_emit + t] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    // Exact 8-bank 4-pass MSB radix + chunked scan fallback for nv_eff > 65536 and (tbin == 0 or bkt_cnt > 2048).
    threadgroup atomic_uint* h8_fb = reinterpret_cast<threadgroup atomic_uint*>(s_cand_key_raw);
    const uint hbank = warp & 7u;
    uint prefix = 0u;
    int above_fb = 0;
    bool exact_cut = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            atomic_store_explicit(&h8_fb[tid + j * 512u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xffffffffu << uint(shift + 8));
        if (aligned4) {
            device const float4* sc4 = reinterpret_cast<device const float4*>(sc);
            for (int i = int(tid); i < nv4; i += 512) {
                const float4 v = sc4[i];
                const uint k0 = order_key_safe(v.x), k1 = order_key_safe(v.y);
                const uint k2 = order_key_safe(v.z), k3 = order_key_safe(v.w);
                if (shift == 24) {
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k0 >> 24u)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k1 >> 24u)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k2 >> 24u)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + (k3 >> 24u)], 1u, memory_order_relaxed);
                } else {
                    if ((k0 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k0 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                    if ((k1 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k1 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                    if ((k2 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k2 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                    if ((k3 & hi_mask) == prefix) atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k3 >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                }
            }
            const int b_tail = (nv4 << 2) + int(tid);
            if (b_tail < nv_eff) {
                const uint k = order_key_safe(sc[b_tail]);
                if (shift == 24 || (k & hi_mask) == prefix) {
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                }
            }
        } else {
            for (int b = int(tid); b < nv_eff; b += 512) {
                const uint k = order_key_safe(sc[b]);
                if (shift == 24 || (k & hi_mask) == prefix) {
                    atomic_fetch_add_explicit(&h8_fb[hbank * 256u + ((k >> uint(shift)) & 255u)], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int h_val = 0;
        int w_inc = 0;
        if (warp < 8u) {
            const uint rev = 255u - tid;
            uint h_sum = 0u;
#pragma clang loop unroll(full)
            for (uint hb = 0u; hb < 8u; ++hb) {
                h_sum += atomic_load_explicit(&h8_fb[hb * 256u + rev], memory_order_relaxed);
            }
            h_val = int(h_sum);
            w_inc = simd_prefix_inclusive_sum(h_val);
            if (lane == 31u) s_wt[warp] = w_inc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp < 8u) {
            int w_off = 0;
            for (uint w = 0u; w < warp; ++w) w_off += s_wt[w];
            const int cum_inc = above_fb + w_off + w_inc;
            const int cum_exc = cum_inc - h_val;
            if (cum_exc < top_blocks && (cum_inc >= top_blocks || tid == 255u)) {
                s_digit = 255 - int(tid);
                s_above = cum_exc;
                s_exact = (cum_inc == top_blocks) ? 1 : 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= uint(s_digit) << uint(shift);
        above_fb = s_above;
        exact_cut = (s_exact != 0);
        if (exact_cut) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    int eq_rem = exact_cut ? 0 : (top_blocks - above_fb);
    int out_pos = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < nv_eff && out_pos < top_blocks; c += 512) {
        const int b = c + int(tid);
        const uint key = (b < nv_eff) ? order_key_safe(sc[b]) : 0u;
        const bool is_gt = (b < nv_eff) && (exact_cut ? (key >= thr) : (key > thr));
        const bool is_eq = (b < nv_eff) && (!exact_cut) && (key == thr);
        const int packed = (is_gt ? 0x10000 : 0) | (is_eq ? 1 : 0);
        const int wp2 = simd_prefix_exclusive_sum(packed);
        if (lane == 31u) s_wt[warp] = wp2 + packed;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (int(lane) < 16) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (int(lane) < 16) s_wt[lane] = wpp;
            if (lane == 15u) s_chunk_tot = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int p_tot = s_wt[warp] + wp2;
        const int gt_before = p_tot >> 16;
        const int eq_before = p_tot & 0xffff;
        if (is_gt || (is_eq && eq_before < eq_rem)) {
            const int slot = out_pos + gt_before + min(eq_before, eq_rem);
            s_gt[slot] = b;
        }
        const int ctot = s_chunk_tot;
        const int chunk_gt = ctot >> 16;
        const int chunk_eq = ctot & 0xffff;
        const int took_eq = min(chunk_eq, eq_rem);
        out_pos += chunk_gt + took_eq;
        eq_rem -= took_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    const int full_emit = min(total_full, out_cnt);
    for (int j = int(tid); j < full_emit; j += 512) {
        out[j] = s_gt[j / idx_block] * idx_block + (j % idx_block);
    }
    for (int t = int(tid); full_emit + t < out_cnt; t += 512) {
        out[full_emit + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}

// ---- Opt-in 2-Stage 8-Bank Zero-Bitset Parallel U16 Top-K (STRATA_METAL_QSA_DECODE_U16=1, stride > 16384) ----

inline uint qsa_pack_clamp_u16x2(uint raw) {
    const uint a = min(32767u, raw & 0xFFFFu);
    const uint b = min(32767u, raw >> 16u);
    return a | (b << 16u);
}

inline void qsa_u16_emit_block(device int* out, int slot, int blk, int idx_block,
                               int full_emit, bool out_aligned4) {
    const int out0 = slot * idx_block;
    if (out_aligned4 && out0 + 4 <= full_emit) {
        const int base = blk * 4;
        *reinterpret_cast<device int4*>(out + ulong(out0)) = int4(base, base + 1, base + 2, base + 3);
    } else {
        const int base = blk * idx_block;
        for (int c = 0; c < idx_block; ++c) {
            if (out0 + c < full_emit) out[out0 + c] = base + c;
        }
    }
}

template <int PACK_N>
inline void qsa_load_u16_packed(device const ushort* sc, int b0, int b1,
                                thread uint (&k_pack)[PACK_N]) {
    static_assert((PACK_N % 4) == 0, "PACK_N must be a multiple of 4");
    if (b0 >= b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) k_pack[p] = 0u;
        return;
    }
    const ulong addr0 = ulong(sc + b0);
    if (((addr0 & 15ul) == 0ul) && (b0 + 8 <= b1)) {
#pragma clang loop unroll(full)
        for (int q = 0; q < PACK_N / 4; ++q) {
            const int b = b0 + q * 8;
            if (b + 8 <= b1) {
                const uint4 v = *reinterpret_cast<device const uint4*>(sc + b);
                k_pack[q * 4 + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[q * 4 + 1] = qsa_pack_clamp_u16x2(v.y);
                k_pack[q * 4 + 2] = qsa_pack_clamp_u16x2(v.z);
                k_pack[q * 4 + 3] = qsa_pack_clamp_u16x2(v.w);
            } else {
#pragma clang loop unroll(full)
                for (int p = 0; p < 4; ++p) {
                    const int bp = b + p * 2;
                    const uint k0 = (bp + 0 < b1) ? min(32767u, uint(sc[bp + 0])) : 0u;
                    const uint k1 = (bp + 1 < b1) ? min(32767u, uint(sc[bp + 1])) : 0u;
                    k_pack[q * 4 + p] = k0 | (k1 << 16u);
                }
            }
        }
    } else if (((addr0 & 7ul) == 0ul) && (b0 + 4 <= b1)) {
#pragma clang loop unroll(full)
        for (int q = 0; q < PACK_N / 2; ++q) {
            const int b = b0 + q * 4;
            if (b + 4 <= b1) {
                const uint2 v = *reinterpret_cast<device const uint2*>(sc + b);
                k_pack[q * 2 + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[q * 2 + 1] = qsa_pack_clamp_u16x2(v.y);
            } else {
                const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
                const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
                const uint k2 = (b + 2 < b1) ? min(32767u, uint(sc[b + 2])) : 0u;
                const uint k3 = (b + 3 < b1) ? min(32767u, uint(sc[b + 3])) : 0u;
                k_pack[q * 2 + 0] = k0 | (k1 << 16u);
                k_pack[q * 2 + 1] = k2 | (k3 << 16u);
            }
        }
    } else if (((addr0 & 3ul) == 0ul) && (b0 + 4 <= b1)) {
        k_pack[0] = qsa_pack_clamp_u16x2(*reinterpret_cast<device const uint*>(sc + b0));
#pragma clang loop unroll(full)
        for (int p = 1; p + 1 < PACK_N; p += 2) {
            const int b = b0 + p * 2;
            if (b + 4 <= b1) {
                const uint2 v = *reinterpret_cast<device const uint2*>(sc + b);
                k_pack[p + 0] = qsa_pack_clamp_u16x2(v.x);
                k_pack[p + 1] = qsa_pack_clamp_u16x2(v.y);
            } else {
                const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
                const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
                const uint k2 = (b + 2 < b1) ? min(32767u, uint(sc[b + 2])) : 0u;
                const uint k3 = (b + 3 < b1) ? min(32767u, uint(sc[b + 3])) : 0u;
                k_pack[p + 0] = k0 | (k1 << 16u);
                k_pack[p + 1] = k2 | (k3 << 16u);
            }
        }
        {
            const int b = b0 + (PACK_N - 1) * 2;
            if (b + 2 <= b1) {
                k_pack[PACK_N - 1] = qsa_pack_clamp_u16x2(*reinterpret_cast<device const uint*>(sc + b));
            } else {
                const uint k0 = (b < b1) ? min(32767u, uint(sc[b])) : 0u;
                k_pack[PACK_N - 1] = k0;
            }
        }
    } else {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const int b = b0 + p * 2;
            const uint k0 = (b + 0 < b1) ? min(32767u, uint(sc[b + 0])) : 0u;
            const uint k1 = (b + 1 < b1) ? min(32767u, uint(sc[b + 1])) : 0u;
            k_pack[p] = k0 | (k1 << 16u);
        }
    }
}

// Stage 1: PART=4096, 256 threads (8 warps = 1 warp/bank -> zero cross-warp atomics),
// 8-bank 8b+7b + Zero-Bitset direct register emit (zero re-read of sc).
kernel void q4_qsa_topk_u16_part_4096_v2(constant Q4Args& a [[buffer(0)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr int PART = 4096;
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    constexpr int MAX_PER = 16;
    constexpr int PACK_N = 8;

    threadgroup atomic_uint s_hist[8][256];  // 8,192 B (1 bank per warp)
    threadgroup int s_wt[8];                 //    32 B
    threadgroup int s_wt_eq[8];              //    32 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_sub_lo;
    threadgroup int s_sub_above;
    threadgroup int s_sub_cnt;

    const int score_stride = a.n[0];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[4];
    const int part_idx = int(tg.x);
    const uint qi = tg.y;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const ushort* score = static_cast<device const ushort*>(a.p[0]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device ushort* part_keys = static_cast<device ushort*>(a.p[4]);
    device int* part_ids = static_cast<device int*>(a.p[5]);
    device int* part_cnt = static_cast<device int*>(a.p[6]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    if (nv <= top_blocks) return;

    const int nv_eff = min(nv, score_stride);
    const int p0 = part_idx * PART;
    const int n_here = max(0, min(PART, nv_eff - p0));
    const ulong p_off = ulong(qi) * ulong(n_parts) + ulong(part_idx);

    if (n_here <= 0 || top_blocks <= 0) {
        if (tid == 0u) part_cnt[p_off] = 0;
        return;
    }

    device const ushort* sc_p = score + ulong(qi) * ulong(score_stride) + ulong(p0);
    const ulong out_base = p_off * ulong(top_blocks);
    device ushort* out_keys = part_keys + out_base;
    device int* out_ids = part_ids + out_base;

    if (n_here <= top_blocks) {
        for (int i = int(tid); i < n_here; i += THREADS) {
            out_keys[i] = ushort(min(32767u, uint(sc_p[i])));
            out_ids[i] = p0 + i;
        }
        if (tid == 0u) part_cnt[p_off] = n_here;
        return;
    }

    int per = (n_here + THREADS - 1) / THREADS;
    if (per < MAX_PER) {
        if ((ulong(sc_p) & 15ul) == 0ul) per = min(MAX_PER, (per + 7) & ~7);
        else if ((ulong(sc_p) & 3ul) == 0ul) per = min(MAX_PER, (per + 3) & ~3);
    }
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, n_here);

    uint k_pack[PACK_N];
    qsa_load_u16_packed<PACK_N>(sc_p, b0, b1, k_pack);

    for (uint idx = tid; idx < 2048u; idx += uint(THREADS)) {
        atomic_store_explicit(&s_hist[idx >> 8u][idx & 255u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        s_sub_lo = 0;
        s_sub_above = 0;
        s_sub_cnt = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 < b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const uint pk = k_pack[p];
            const uint h0 = (pk & 0xFFFFu) >> 7u;
            const uint h1 = pk >> 23u;
            if (h0 != 0u) atomic_fetch_add_explicit(&s_hist[warp][h0], 1u, memory_order_relaxed);
            if (h1 != 0u) atomic_fetch_add_explicit(&s_hist[warp][h1], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bin = 255 - int(tid);
    uint c1 = 0u;
    if (bin > 0) {
#pragma clang loop unroll(full)
        for (int bk = 0; bk < 8; ++bk) {
            c1 += atomic_load_explicit(&s_hist[bk][uint(bin)], memory_order_relaxed);
        }
    }
    const int p1_c = int(c1);
    const int p1_wp = simd_prefix_exclusive_sum(p1_c);
    if (lane == 31u) s_wt[warp] = p1_wp + p1_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < 8u) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) s_wt[lane] = wpp;
        if (lane == 7u) s_total_nz = wpp + wt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int cur = s_wt[warp] + p1_wp;
        if (bin > 0 && cur < top_blocks && cur + p1_c >= top_blocks) {
            s_target_bin = bin;
            s_above = cur;
            s_bkt_cnt = p1_c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    const int tbin = (total_nz >= top_blocks) ? s_target_bin : 0;
    const int above = (total_nz >= top_blocks) ? s_above : total_nz;
    const int bkt_cnt = (total_nz >= top_blocks) ? s_bkt_cnt : (n_here - total_nz);
    bool exact_cut = (tbin > 0) && (above + bkt_cnt == top_blocks);
    uint thr = uint(tbin) << 7u;
    int eq_budget = 0;

    if (!exact_cut) {
        for (uint idx = tid; idx < 1024u; idx += uint(THREADS)) {
            atomic_store_explicit(&s_hist[idx >> 7u][idx & 127u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint utbin = uint(tbin);
        if (b0 < b1) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if ((k0 >> 7u) == utbin) {
                    const uint l0 = k0 & 127u;
                    if (l0 != 0u) atomic_fetch_add_explicit(&s_hist[warp][l0], 1u, memory_order_relaxed);
                }
                if ((k1 >> 7u) == utbin) {
                    const uint l1 = k1 & 127u;
                    if (l1 != 0u) atomic_fetch_add_explicit(&s_hist[warp][l1], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p2_c = 0;
        int p2_wp = 0;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            uint c = 0u;
            if (lo > 0) {
#pragma clang loop unroll(full)
                for (int bk = 0; bk < 8; ++bk) {
                    c += atomic_load_explicit(&s_hist[bk][uint(lo)], memory_order_relaxed);
                }
            }
            p2_c = int(c);
            p2_wp = simd_prefix_exclusive_sum(p2_c);
            if (lane == 31u) s_wt[warp] = p2_wp + p2_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 4u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 4u) s_wt[lane] = wpp;
            if (lane == 3u) s_total_nz = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem = top_blocks - above;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            const int cur = s_wt[warp] + p2_wp;
            if (lo > 0 && cur < rem && cur + p2_c >= rem) {
                s_sub_lo = lo;
                s_sub_above = cur;
                s_sub_cnt = p2_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sub_nz = s_total_nz;
        if (sub_nz >= rem) {
            thr = (uint(tbin) << 7u) | uint(s_sub_lo);
            eq_budget = rem - s_sub_above;
            exact_cut = (eq_budget == s_sub_cnt);
        } else {
            thr = uint(tbin) << 7u;
            eq_budget = rem - sub_nz;
            exact_cut = false;
        }
    }

    int my_gt = 0;
    int my_eq = 0;
    if (b0 < b1) {
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) ++my_gt;
                if ((pk >> 16u) >= thr) ++my_gt;
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr) ++my_gt; else if (k0 == thr) ++my_eq;
                if (k1 > thr) ++my_gt; else if (k1 == thr) ++my_eq;
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1) { if (k0 > 0u) ++my_gt; else ++my_eq; }
                if (b + 1 < b1) { if (k1 > 0u) ++my_gt; else ++my_eq; }
            }
        }
    }

    int take_eq = 0;
    if (!exact_cut && eq_budget > 0) {
        const int eq_wp = simd_prefix_exclusive_sum(my_eq);
        if (lane == 31u) s_wt_eq[warp] = eq_wp + my_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < uint(WARPS)) ? s_wt_eq[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < uint(WARPS)) s_wt_eq[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_before = s_wt_eq[warp] + eq_wp;
        take_eq = clamp(eq_budget - eq_before, 0, my_eq);
    }

    const int my_sel = exact_cut ? my_gt : (my_gt + take_eq);
    const int sel_wp = simd_prefix_exclusive_sum(my_sel);
    if (lane == 31u) s_wt[warp] = sel_wp + my_sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < uint(WARPS)) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < uint(WARPS)) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = s_wt[warp] + sel_wp;
    if (my_sel > 0) {
        int eq_left = take_eq;
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 >= thr) {
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b0 + p * 2;
                    ++slot;
                }
                if (k1 >= thr) {
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b0 + p * 2 + 1;
                    ++slot;
                }
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr || (k0 == thr && eq_left > 0)) {
                    if (k0 == thr) --eq_left;
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b0 + p * 2;
                    ++slot;
                }
                if (k1 > thr || (k1 == thr && eq_left > 0)) {
                    if (k1 == thr) --eq_left;
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b0 + p * 2 + 1;
                    ++slot;
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1 && (k0 > 0u || eq_left > 0)) {
                    if (k0 == 0u) --eq_left;
                    out_keys[slot] = ushort(k0);
                    out_ids[slot] = p0 + b + 0;
                    ++slot;
                }
                if (b + 1 < b1 && (k1 > 0u || eq_left > 0)) {
                    if (k1 == 0u) --eq_left;
                    out_keys[slot] = ushort(k1);
                    out_ids[slot] = p0 + b + 1;
                    ++slot;
                }
            }
        }
    }
    if (tid == 0u) part_cnt[p_off] = top_blocks;
}

// Stage 2: 8-bank 8b+7b + Zero-Bitset merge over contiguous partition outputs.
template <int THREADS, int MAX_PER>
kernel void q4_qsa_topk_u16_merge_v2_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint qi [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    static_assert((MAX_PER % 8) == 0, "MAX_PER must be a multiple of 8");
    constexpr int WARPS = THREADS / 32;
    constexpr int PACK_N = MAX_PER / 2;

    threadgroup atomic_uint s_hist[8][256];  // 8,192 B
    threadgroup int s_wt[32];                //   128 B
    threadgroup int s_wt_eq[32];             //   128 B
    threadgroup int s_target_bin;
    threadgroup int s_above;
    threadgroup int s_bkt_cnt;
    threadgroup int s_total_nz;
    threadgroup int s_sub_lo;
    threadgroup int s_sub_above;
    threadgroup int s_sub_cnt;

    const int sel_cap = a.n[1];
    const int top_blocks = a.n[2];
    const int idx_block = a.n[3];
    const int n_parts = a.n[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device int* sel_ids = static_cast<device int*>(a.p[1]);
    device int* sel_count = static_cast<device int*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);
    device const ushort* part_keys = static_cast<device const ushort*>(a.p[4]);
    device const int* part_ids = static_cast<device const int*>(a.p[5]);
    device const int* part_cnt = static_cast<device const int*>(a.p[6]);

    const long pos_q = (a.n[7] != 0) ? at[2 * int(qi)] : ((at ? at[0] : a.pos) + long(qi));
    const int n_kv = max(0, int(pos_q + 1l));
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    device int* out = sel_ids + ulong(qi) * ulong(sel_cap);

    if (nv <= top_blocks) {
        const int out_cnt = max(0, min(n_kv, sel_cap));
        if (tid == 0u) sel_count[qi] = out_cnt;
        for (int j = int(tid); j < out_cnt; j += THREADS) out[j] = j;
        return;
    }

    const ulong row_part_base = ulong(qi) * ulong(n_parts);
    int my_cnt = 0;
    for (int p = int(lane); p < n_parts; p += 32) {
        my_cnt += part_cnt[row_part_base + ulong(p)];
    }
    const int total_cand = simd_sum(my_cnt);

    const ulong cand_base = row_part_base * ulong(top_blocks);
    device const ushort* cand_keys = part_keys + cand_base;
    device const int* cand_ids = part_ids + cand_base;

    if (total_cand <= top_blocks || top_blocks <= 0) {
        const int total_full = (top_blocks <= 0) ? 0 : (total_cand * idx_block);
        const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
        const int full_emit = min(total_full, out_cnt);
        for (int j = int(tid); j < full_emit; j += THREADS) {
            out[j] = cand_ids[j / idx_block] * idx_block + (j % idx_block);
        }
        for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) {
            out[full_emit + t] = nv * idx_block + t;
        }
        if (tid == 0u) sel_count[qi] = out_cnt;
        return;
    }

    int per = (total_cand + THREADS - 1) / THREADS;
    if (per < MAX_PER) {
        if ((ulong(cand_keys) & 15ul) == 0ul) per = min(MAX_PER, (per + 7) & ~7);
        else if ((ulong(cand_keys) & 3ul) == 0ul) per = min(MAX_PER, (per + 3) & ~3);
    }
    const int b0 = int(tid) * per;
    const int b1 = min(b0 + per, total_cand);

    uint k_pack[PACK_N];
    qsa_load_u16_packed<PACK_N>(cand_keys, b0, b1, k_pack);

    for (uint idx = tid; idx < 2048u; idx += uint(THREADS)) {
        atomic_store_explicit(&s_hist[idx >> 8u][idx & 255u], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        s_target_bin = 0;
        s_above = 0;
        s_bkt_cnt = 0;
        s_total_nz = 0;
        s_sub_lo = 0;
        s_sub_above = 0;
        s_sub_cnt = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint bank = warp & 7u;
    if (b0 < b1) {
#pragma clang loop unroll(full)
        for (int p = 0; p < PACK_N; ++p) {
            const uint pk = k_pack[p];
            const uint h0 = (pk & 0xFFFFu) >> 7u;
            const uint h1 = pk >> 23u;
            if (h0 != 0u) atomic_fetch_add_explicit(&s_hist[bank][h0], 1u, memory_order_relaxed);
            if (h1 != 0u) atomic_fetch_add_explicit(&s_hist[bank][h1], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int p1_c = 0;
    int p1_wp = 0;
    if (tid < 256u) {
        const int bin = 255 - int(tid);
        uint c = 0u;
        if (bin > 0) {
#pragma clang loop unroll(full)
            for (int bk = 0; bk < 8; ++bk) {
                c += atomic_load_explicit(&s_hist[bk][uint(bin)], memory_order_relaxed);
            }
        }
        p1_c = int(c);
        p1_wp = simd_prefix_exclusive_sum(p1_c);
        if (lane == 31u) s_wt[warp] = p1_wp + p1_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (lane < 8u) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (lane < 8u) s_wt[lane] = wpp;
        if (lane == 7u) s_total_nz = wpp + wt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        const int bin = 255 - int(tid);
        const int cur = s_wt[warp] + p1_wp;
        if (bin > 0 && cur < top_blocks && cur + p1_c >= top_blocks) {
            s_target_bin = bin;
            s_above = cur;
            s_bkt_cnt = p1_c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_nz = s_total_nz;
    const int tbin = (total_nz >= top_blocks) ? s_target_bin : 0;
    const int above = (total_nz >= top_blocks) ? s_above : total_nz;
    const int bkt_cnt = (total_nz >= top_blocks) ? s_bkt_cnt : (total_cand - total_nz);
    bool exact_cut = (tbin > 0) && (above + bkt_cnt == top_blocks);
    uint thr = uint(tbin) << 7u;
    int eq_budget = 0;

    if (!exact_cut) {
        for (uint idx = tid; idx < 1024u; idx += uint(THREADS)) {
            atomic_store_explicit(&s_hist[idx >> 7u][idx & 127u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint utbin = uint(tbin);
        if (b0 < b1) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if ((k0 >> 7u) == utbin) {
                    const uint l0 = k0 & 127u;
                    if (l0 != 0u) atomic_fetch_add_explicit(&s_hist[bank][l0], 1u, memory_order_relaxed);
                }
                if ((k1 >> 7u) == utbin) {
                    const uint l1 = k1 & 127u;
                    if (l1 != 0u) atomic_fetch_add_explicit(&s_hist[bank][l1], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p2_c = 0;
        int p2_wp = 0;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            uint c = 0u;
            if (lo > 0) {
#pragma clang loop unroll(full)
                for (int bk = 0; bk < 8; ++bk) {
                    c += atomic_load_explicit(&s_hist[bk][uint(lo)], memory_order_relaxed);
                }
            }
            p2_c = int(c);
            p2_wp = simd_prefix_exclusive_sum(p2_c);
            if (lane == 31u) s_wt[warp] = p2_wp + p2_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (lane < 4u) ? s_wt[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (lane < 4u) s_wt[lane] = wpp;
            if (lane == 3u) s_total_nz = wpp + wt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem = top_blocks - above;
        if (tid < 128u) {
            const int lo = 127 - int(tid);
            const int cur = s_wt[warp] + p2_wp;
            if (lo > 0 && cur < rem && cur + p2_c >= rem) {
                s_sub_lo = lo;
                s_sub_above = cur;
                s_sub_cnt = p2_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int sub_nz = s_total_nz;
        if (sub_nz >= rem) {
            thr = (uint(tbin) << 7u) | uint(s_sub_lo);
            eq_budget = rem - s_sub_above;
            exact_cut = (eq_budget == s_sub_cnt);
        } else {
            thr = uint(tbin) << 7u;
            eq_budget = rem - sub_nz;
            exact_cut = false;
        }
    }

    int my_gt = 0;
    int my_eq = 0;
    if (b0 < b1) {
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) ++my_gt;
                if ((pk >> 16u) >= thr) ++my_gt;
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr) ++my_gt; else if (k0 == thr) ++my_eq;
                if (k1 > thr) ++my_gt; else if (k1 == thr) ++my_eq;
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1) { if (k0 > 0u) ++my_gt; else ++my_eq; }
                if (b + 1 < b1) { if (k1 > 0u) ++my_gt; else ++my_eq; }
            }
        }
    }

    int take_eq = 0;
    if (!exact_cut && eq_budget > 0) {
        const int eq_wp = simd_prefix_exclusive_sum(my_eq);
        if (lane == 31u) s_wt_eq[warp] = eq_wp + my_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            const int wt = (int(lane) < WARPS) ? s_wt_eq[lane] : 0;
            const int wpp = simd_prefix_exclusive_sum(wt);
            if (int(lane) < WARPS) s_wt_eq[lane] = wpp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int eq_before = s_wt_eq[warp] + eq_wp;
        take_eq = clamp(eq_budget - eq_before, 0, my_eq);
    }

    const int my_sel = exact_cut ? my_gt : (my_gt + take_eq);
    const int sel_wp = simd_prefix_exclusive_sum(my_sel);
    if (lane == 31u) s_wt[warp] = sel_wp + my_sel;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const int wt = (int(lane) < WARPS) ? s_wt[lane] : 0;
        const int wpp = simd_prefix_exclusive_sum(wt);
        if (int(lane) < WARPS) s_wt[lane] = wpp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int slot = s_wt[warp] + sel_wp;
    const int total_full = top_blocks * idx_block;
    const int out_cnt = max(0, min(total_full + n_tail, sel_cap));
    const int full_emit = min(total_full, out_cnt);
    const bool out_aligned4 = (idx_block == 4) && ((ulong(out) & 15ul) == 0ul);

    if (my_sel > 0) {
        int eq_left = take_eq;
        if (exact_cut) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                if ((pk & 0xFFFFu) >= thr) {
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2], idx_block, full_emit, out_aligned4);
                }
                if ((pk >> 16u) >= thr) {
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2 + 1], idx_block, full_emit, out_aligned4);
                }
            }
        } else if (thr > 0u) {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (k0 > thr || (k0 == thr && eq_left > 0)) {
                    if (k0 == thr) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2], idx_block, full_emit, out_aligned4);
                }
                if (k1 > thr || (k1 == thr && eq_left > 0)) {
                    if (k1 == thr) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b0 + p * 2 + 1], idx_block, full_emit, out_aligned4);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < PACK_N; ++p) {
                const int b = b0 + p * 2;
                const uint pk = k_pack[p];
                const uint k0 = pk & 0xFFFFu;
                const uint k1 = pk >> 16u;
                if (b + 0 < b1 && (k0 > 0u || eq_left > 0)) {
                    if (k0 == 0u) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b + 0], idx_block, full_emit, out_aligned4);
                }
                if (b + 1 < b1 && (k1 > 0u || eq_left > 0)) {
                    if (k1 == 0u) --eq_left;
                    qsa_u16_emit_block(out, slot++, cand_ids[b + 1], idx_block, full_emit, out_aligned4);
                }
            }
        }
    }

    for (int t = int(tid); full_emit + t < out_cnt; t += THREADS) {
        out[full_emit + t] = nv * idx_block + t;
    }
    if (tid == 0u) sel_count[qi] = out_cnt;
}

template [[host_name("q4_qsa_topk_u16_merge_v2_8")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<1024, 8>) q4_qsa_topk_u16_merge_v2_kernel<1024, 8>;
template [[host_name("q4_qsa_topk_u16_merge_v2_16")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<1024, 16>) q4_qsa_topk_u16_merge_v2_kernel<1024, 16>;
template [[host_name("q4_qsa_topk_u16_merge_v2_512_16")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<512, 16>) q4_qsa_topk_u16_merge_v2_kernel<512, 16>;
template [[host_name("q4_qsa_topk_u16_merge_v2_32")]]
kernel decltype(q4_qsa_topk_u16_merge_v2_kernel<512, 32>) q4_qsa_topk_u16_merge_v2_kernel<512, 32>;

// ---- Native Unrotated NVFP4-G16 KV Cache Codec (bit-exact with engine/src/poly/qwen4_kv_nvfp4.hpp) ----
// Pure register ALU bit-math decode (zero constant-array indexing in hot attend kernels, avoiding
// Apple Silicon constant-cache serialization on non-uniform per-lane lookups).

inline half nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half nvfp4_e2m1_to_half(uint nib) {
    const ushort bits = ushort(((nib & 8u) << 12u) | ((nib & 7u) << 9u));
    return as_type<half>(bits) * half(0x1.0p+14f);
}

inline half4 nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

// Exact IEEE-754 float32 reciprocals 1.0f / kv_nvfp4_ue4m3_to_f32(c) for c = 0x01..0x7E (0.0f for 0x00 and 0x7F).
// Avoids hardware reciprocal approximations under fast-math so store quantization is bit-exact across M1-M5.
constant float kNvfp4Ue4m3Inv[128] = {
                0.0f,        0x1.0p+9f,        0x1.0p+8f,   0x1.555556p+7f,        0x1.0p+7f,   0x1.99999ap+6f,   0x1.555556p+6f,   0x1.24924ap+6f,  // 0x00..0x07
           0x1.0p+6f,   0x1.c71c72p+5f,   0x1.99999ap+5f,   0x1.745d18p+5f,   0x1.555556p+5f,   0x1.3b13b2p+5f,   0x1.24924ap+5f,   0x1.111112p+5f,  // 0x08..0x0f
           0x1.0p+5f,   0x1.c71c72p+4f,   0x1.99999ap+4f,   0x1.745d18p+4f,   0x1.555556p+4f,   0x1.3b13b2p+4f,   0x1.24924ap+4f,   0x1.111112p+4f,  // 0x10..0x17
           0x1.0p+4f,   0x1.c71c72p+3f,   0x1.99999ap+3f,   0x1.745d18p+3f,   0x1.555556p+3f,   0x1.3b13b2p+3f,   0x1.24924ap+3f,   0x1.111112p+3f,  // 0x18..0x1f
           0x1.0p+3f,   0x1.c71c72p+2f,   0x1.99999ap+2f,   0x1.745d18p+2f,   0x1.555556p+2f,   0x1.3b13b2p+2f,   0x1.24924ap+2f,   0x1.111112p+2f,  // 0x20..0x27
           0x1.0p+2f,   0x1.c71c72p+1f,   0x1.99999ap+1f,   0x1.745d18p+1f,   0x1.555556p+1f,   0x1.3b13b2p+1f,   0x1.24924ap+1f,   0x1.111112p+1f,  // 0x28..0x2f
           0x1.0p+1f,   0x1.c71c72p+0f,   0x1.99999ap+0f,   0x1.745d18p+0f,   0x1.555556p+0f,   0x1.3b13b2p+0f,   0x1.24924ap+0f,   0x1.111112p+0f,  // 0x30..0x37
           0x1.0p+0f,   0x1.c71c72p-1f,   0x1.99999ap-1f,   0x1.745d18p-1f,   0x1.555556p-1f,   0x1.3b13b2p-1f,   0x1.24924ap-1f,   0x1.111112p-1f,  // 0x38..0x3f
           0x1.0p-1f,   0x1.c71c72p-2f,   0x1.99999ap-2f,   0x1.745d18p-2f,   0x1.555556p-2f,   0x1.3b13b2p-2f,   0x1.24924ap-2f,   0x1.111112p-2f,  // 0x40..0x47
           0x1.0p-2f,   0x1.c71c72p-3f,   0x1.99999ap-3f,   0x1.745d18p-3f,   0x1.555556p-3f,   0x1.3b13b2p-3f,   0x1.24924ap-3f,   0x1.111112p-3f,  // 0x48..0x4f
           0x1.0p-3f,   0x1.c71c72p-4f,   0x1.99999ap-4f,   0x1.745d18p-4f,   0x1.555556p-4f,   0x1.3b13b2p-4f,   0x1.24924ap-4f,   0x1.111112p-4f,  // 0x50..0x57
           0x1.0p-4f,   0x1.c71c72p-5f,   0x1.99999ap-5f,   0x1.745d18p-5f,   0x1.555556p-5f,   0x1.3b13b2p-5f,   0x1.24924ap-5f,   0x1.111112p-5f,  // 0x58..0x5f
           0x1.0p-5f,   0x1.c71c72p-6f,   0x1.99999ap-6f,   0x1.745d18p-6f,   0x1.555556p-6f,   0x1.3b13b2p-6f,   0x1.24924ap-6f,   0x1.111112p-6f,  // 0x60..0x67
           0x1.0p-6f,   0x1.c71c72p-7f,   0x1.99999ap-7f,   0x1.745d18p-7f,   0x1.555556p-7f,   0x1.3b13b2p-7f,   0x1.24924ap-7f,   0x1.111112p-7f,  // 0x68..0x6f
           0x1.0p-7f,   0x1.c71c72p-8f,   0x1.99999ap-8f,   0x1.745d18p-8f,   0x1.555556p-8f,   0x1.3b13b2p-8f,   0x1.24924ap-8f,   0x1.111112p-8f,  // 0x70..0x77
           0x1.0p-8f,   0x1.c71c72p-9f,   0x1.99999ap-9f,   0x1.745d18p-9f,   0x1.555556p-9f,   0x1.3b13b2p-9f,   0x1.24924ap-9f,             0.0f   // 0x78..0x7f
};

inline uchar nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return uchar(0u);
    if (x >= 448.0f) return uchar(0x7Eu);
    if (x < 0.015625f) {
        const float v = x * 512.0f;
        int n = int(v);
        const float f = v - float(n);
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return uchar(n);
    }
    const uint bits = as_type<uint>(x);
    const uint lsb = (bits >> 20u) & 1u;
    const uint rounded = bits + (0x7FFFFu + lsb);
    const uint exp = ((rounded >> 23u) & 0xFFu) - 120u;
    const uint mant = (rounded >> 20u) & 7u;
    const uint code = (exp << 3u) | mant;
    return uchar(code > 0x7Eu ? 0x7Eu : code);
}

inline uchar nvfp4_f32_to_e2m1(float x) {
    const uint sign = x < 0.0f ? 8u : 0u;
    const float a = x < 0.0f ? -x : x;
    uint mag;
    if (!(a > 0.25f))    mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return uchar(sign | mag);
}

// Quantize K (and optional V when grid.z == 2) into native NVFP4-G16 KV pools.
// Grid: {rows, n_kv, planes (1 or 2)}, Threads: ((head_dim + 31) & ~31).
kernel void q4_kv_store_nvfp4_kernel(constant Q4Args& a [[buffer(0)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const int n_kv = a.n[0];
    const int head_dim = a.n[1];
    const int row_off = a.n[2];
    const int ring = a.n[3];

    const ulong t = ulong(group.x);
    const int h = int(group.y);
    const bool is_v = group.z != 0u;

    device const long* at = static_cast<device const long*>(a.p[4]);
    const long base_row = at ? *at : a.pos;
    long dst_row = base_row + long(row_off) + long(t);
    if (a.pfx_len > 0) {
        if (dst_row < long(a.pfx_len)) return;
        dst_row -= long(a.pfx_len);
    }
    if (ring > 0) dst_row %= long(ring);

    device const float* src = static_cast<device const float*>(is_v ? a.p[1] : a.p[0]);
    const float x = (int(tid) < head_dim)
                        ? src[(t * ulong(n_kv) + ulong(h)) * ulong(head_dim) + ulong(tid)]
                        : 0.0f;
    float amax = fmax(0.0f, fabs(x));
    amax = fmax(amax, simd_shuffle_xor(amax, 8u));
    amax = fmax(amax, simd_shuffle_xor(amax, 4u));
    amax = fmax(amax, simd_shuffle_xor(amax, 2u));
    amax = fmax(amax, simd_shuffle_xor(amax, 1u));

    const uchar sc = nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float inv = (sc >= 0x7Fu) ? 0.0f : kNvfp4Ue4m3Inv[sc];
    const uchar q = nvfp4_f32_to_e2m1(x * inv);
    const uchar q_hi = uchar(simd_shuffle_xor(uint(q), 1u));

    if (int(tid) < head_dim) {
        const ulong packed_bytes = ulong(head_dim >> 1);
        const ulong head_bytes = packed_bytes + ulong(head_dim >> 4);
        device uchar* dst = static_cast<device uchar*>(is_v ? a.p[3] : a.p[2]) +
                            (ulong(dst_row) * ulong(n_kv) + ulong(h)) * head_bytes;
        if ((tid & 1u) == 0u) dst[tid >> 1u] = uchar(q | (q_hi << 4u));
        if ((tid & 15u) == 0u) dst[packed_bytes + ulong(tid >> 4u)] = sc;
    }
}

template <int KV_FMT, bool HAS_COW = false>
inline void load_k8(constant Q4Args& a, ulong row, int kvh, int n_kv, int dim, int d0, thread float* out8) {
    if (KV_FMT == 1) {
        const ulong cs = a.kv_rs;
        const ulong ss = cs >> 5;
        const int pfx_len = a.pfx_len;
        const int ring = a.n[5];
        const bool in_pfx = (pfx_len > 0 && int(row) < pfx_len);
        int r_idx = in_pfx ? int(row) : (int(row) - pfx_len);
        if (pfx_len > 0 && !in_pfx && ring > 0) r_idx %= ring;
        const ulong r = ulong(r_idx);
        device const char* codes = static_cast<device const char*>(in_pfx ? a.pfx_p[0] : a.p[3]);
        device const half* scales = static_cast<device const half*>(in_pfx ? a.pfx_p[1] : a.p[4]);
        device const char* cp = codes + r * cs + ulong(kvh * dim + d0);
        const float sc = float(scales[r * ss + ulong(kvh * (dim >> 5) + (d0 >> 5))]);
        const char4 c0 = *reinterpret_cast<device const char4*>(cp);
        const char4 c1 = *reinterpret_cast<device const char4*>(cp + 4);
        out8[0] = float(c0.x) * sc; out8[1] = float(c0.y) * sc; out8[2] = float(c0.z) * sc; out8[3] = float(c0.w) * sc;
        out8[4] = float(c1.x) * sc; out8[5] = float(c1.y) * sc; out8[6] = float(c1.z) * sc; out8[7] = float(c1.w) * sc;
    } else if (KV_FMT == 2) {
        const ulong packed_bytes = ulong(dim >> 1);
        const ulong head_bytes = packed_bytes + ulong(dim >> 4);
        device const uchar* pool = static_cast<device const uchar*>(a.p[1]);
        ulong r = row;
        if (HAS_COW) {
            const int pfx_len = a.pfx_len;
            const int ring = a.n[5];
            const bool in_pfx = (pfx_len > 0 && long(row) < long(pfx_len));
            long r_idx = in_pfx ? long(row) : (long(row) - long(pfx_len));
            if (pfx_len > 0 && !in_pfx && ring > 0) r_idx %= long(ring);
            pool = static_cast<device const uchar*>(in_pfx ? a.pfx_p[0] : a.p[1]);
            r = ulong(r_idx);
        }
        device const uchar* base = pool + (r * ulong(n_kv) + ulong(kvh)) * head_bytes;
        const half s = nvfp4_ue4m3_to_half(base[packed_bytes + ulong(d0 >> 4)]);
        uint w;
        if ((dim & 63) == 0) {
            w = *reinterpret_cast<device const uint*>(base + ulong(d0 >> 1));
        } else {
            device const uchar* p = base + ulong(d0 >> 1);
            w = uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
        }
        const half4 h0 = nvfp4_unpack4_half(w & 0xFFFFu, s);
        const half4 h1 = nvfp4_unpack4_half(w >> 16u, s);
        out8[0] = float(h0.x); out8[1] = float(h0.y); out8[2] = float(h0.z); out8[3] = float(h0.w);
        out8[4] = float(h1.x); out8[5] = float(h1.y); out8[6] = float(h1.z); out8[7] = float(h1.w);
    } else {
        device const half* kp = static_cast<device const half*>(a.p[1]) + row * ulong(n_kv * dim) + ulong(kvh * dim + d0);
        const half4 h0 = *reinterpret_cast<device const half4*>(kp);
        const half4 h1 = *reinterpret_cast<device const half4*>(kp + 4);
        out8[0] = float(h0.x); out8[1] = float(h0.y); out8[2] = float(h0.z); out8[3] = float(h0.w);
        out8[4] = float(h1.x); out8[5] = float(h1.y); out8[6] = float(h1.z); out8[7] = float(h1.w);
    }
}

template <int KV_FMT, bool HAS_COW = false>
inline float load_v1(constant Q4Args& a, ulong row, int kvh, int n_kv, int dim, int d) {
    if (KV_FMT == 1) {
        const ulong cs = a.v_rs;
        const ulong ss = cs >> 5;
        const int pfx_len = a.pfx_len;
        const int ring = a.n[5];
        const bool in_pfx = (pfx_len > 0 && int(row) < pfx_len);
        int r_idx = in_pfx ? int(row) : (int(row) - pfx_len);
        if (pfx_len > 0 && !in_pfx && ring > 0) r_idx %= ring;
        const ulong r = ulong(r_idx);
        device const char* codes = static_cast<device const char*>(in_pfx ? a.pfx_p[2] : a.p[5]);
        device const half* scales = static_cast<device const half*>(in_pfx ? a.pfx_p[3] : a.p[6]);
        const char code = codes[r * cs + ulong(kvh * dim + d)];
        const float sc = float(scales[r * ss + ulong(kvh * (dim >> 5) + (d >> 5))]);
        return float(code) * sc;
    } else if (KV_FMT == 2) {
        const ulong packed_bytes = ulong(dim >> 1);
        const ulong head_bytes = packed_bytes + ulong(dim >> 4);
        device const uchar* pool = static_cast<device const uchar*>(a.p[2]);
        ulong r = row;
        if (HAS_COW) {
            const int pfx_len = a.pfx_len;
            const int ring = a.n[5];
            const bool in_pfx = (pfx_len > 0 && long(row) < long(pfx_len));
            long r_idx = in_pfx ? long(row) : (long(row) - long(pfx_len));
            if (pfx_len > 0 && !in_pfx && ring > 0) r_idx %= long(ring);
            pool = static_cast<device const uchar*>(in_pfx ? a.pfx_p[2] : a.p[2]);
            r = ulong(r_idx);
        }
        device const uchar* base = pool + (r * ulong(n_kv) + ulong(kvh)) * head_bytes;
        const half s = nvfp4_ue4m3_to_half(base[packed_bytes + ulong(d >> 4)]);
        const uchar byte = base[ulong(d >> 1)];
        const uint nib = (d & 1) ? (uint(byte) >> 4u) : (uint(byte) & 0xFu);
        return float(nvfp4_e2m1_to_half(nib) * s);
    } else {
        return float(static_cast<device const half*>(a.p[2])[row * ulong(n_kv * dim) + ulong(kvh * dim + d)]);
    }
}

template <int KV_FMT, int G_MAX, bool HAS_COW = false>
kernel void q4_qsa_attend_split_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup float spt[kQsaChunk][G_MAX];
    threadgroup int scell[kQsaChunk];

    const int sel_cap = a.n[0];
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int chunk = int(group.x);
    const int kvh = int(group.y);
    const int qi = int(group.z);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* part_acc = static_cast<device float*>(a.p[9]);
    device float* part_m = static_cast<device float*>(a.p[10]);
    device float* part_l = static_cast<device float*>(a.p[11]);

    const int n_ids = (KV_FMT == 2) ? min(sel_count[qi], sel_cap) : sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const ulong ml_base = (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(n_chunks) + ulong(chunk);
    if (n_here <= 0) {
        if (int(tid) < G) {
            part_m[ml_base + ulong(tid) * ulong(n_chunks)] = -FLT_MAX;
            part_l[ml_base + ulong(tid) * ulong(n_chunks)] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < kQsaChunk) {
        int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
        if (cell >= 0 && ring > 0 && !((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len > 0)) cell %= ring;
        scell[tid] = cell;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = int(warp); c < n_here; c += 8) {
        const int icell = scell[c];
        if (KV_FMT == 2 && icell < 0) {
            if (lane == 0u) {
                for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
            }
            continue;
        }
        const ulong row = ulong(icell);
        float dot_acc[G_MAX];
#pragma clang loop unroll(full)
        for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
        for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<KV_FMT, HAS_COW>(a, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                              k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                              k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                              k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = simd_sum(dot_acc[h]);
            if (lane == 0u) sp[h][c] = s * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = int(warp); h < G; h += 8) {
        const float s0 = (int(lane) < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -FLT_MAX;
        const float m = simd_max(max(s0, s1));
        const float w0 = (int(lane) < n_here && (KV_FMT != 2 || s0 > -FLT_MAX * 0.5f)) ? exp(s0 - m) : 0.0f;
        const float w1 = (int(lane) + 32 < n_here && (KV_FMT != 2 || s1 > -FLT_MAX * 0.5f)) ? exp(s1 - m) : 0.0f;
        const float l = simd_sum(w0 + w1);
        if (int(lane) < n_here) spt[lane][h] = w0;
        if (int(lane) + 32 < n_here) spt[lane + 32u][h] = w1;
        if (lane == 0u) {
            part_m[ml_base + ulong(h) * ulong(n_chunks)] = m;
            part_l[ml_base + ulong(h) * ulong(n_chunks)] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < dim) {
        float acc[G_MAX];
#pragma clang loop unroll(full)
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const int icell = scell[c];
            if (KV_FMT == 2 && icell < 0) continue;
            const float v = load_v1<KV_FMT, HAS_COW>(a, ulong(icell), kvh, n_kv, dim, int(tid));
            for (int h = 0; h < G; ++h) acc[h] = fma(spt[c][h], v, acc[h]);
        }
        for (int h = 0; h < G; ++h) {
            const ulong slot = (ulong(qi) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_chunks) + ulong(chunk);
            part_acc[slot * ulong(dim) + tid] = acc[h];
        }
    }
}

template [[host_name("q4_qsa_attend_split_f16_8")]]       kernel decltype(q4_qsa_attend_split_kernel<0, 8, false>)  q4_qsa_attend_split_kernel<0, 8, false>;
template [[host_name("q4_qsa_attend_split_f16_16")]]      kernel decltype(q4_qsa_attend_split_kernel<0, 16, false>) q4_qsa_attend_split_kernel<0, 16, false>;
template [[host_name("q4_qsa_attend_split_q8_8")]]        kernel decltype(q4_qsa_attend_split_kernel<1, 8, false>)  q4_qsa_attend_split_kernel<1, 8, false>;
template [[host_name("q4_qsa_attend_split_q8_16")]]       kernel decltype(q4_qsa_attend_split_kernel<1, 16, false>) q4_qsa_attend_split_kernel<1, 16, false>;
template [[host_name("q4_qsa_attend_split_nvfp4_8")]]     kernel decltype(q4_qsa_attend_split_kernel<2, 8, false>)  q4_qsa_attend_split_kernel<2, 8, false>;
template [[host_name("q4_qsa_attend_split_nvfp4_16")]]    kernel decltype(q4_qsa_attend_split_kernel<2, 16, false>) q4_qsa_attend_split_kernel<2, 16, false>;
template [[host_name("q4_qsa_attend_split_nvfp4_cow_8")]]  kernel decltype(q4_qsa_attend_split_kernel<2, 8, true>)  q4_qsa_attend_split_kernel<2, 8, true>;
template [[host_name("q4_qsa_attend_split_nvfp4_cow_16")]] kernel decltype(q4_qsa_attend_split_kernel<2, 16, true>) q4_qsa_attend_split_kernel<2, 16, true>;

kernel void q4_qsa_merge_kernel(constant Q4Args& a [[buffer(0)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint d [[thread_index_in_threadgroup]]) {
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    if (int(d) >= dim) return;
    const int h = int(group.x);
    const int qi = int(group.y);
    const ulong base = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(n_chunks);

    device const float* part_acc = static_cast<device const float*>(a.p[9]);
    device const float* part_m = static_cast<device const float*>(a.p[10]);
    device const float* part_l = static_cast<device const float*>(a.p[11]);
    device float* out = static_cast<device float*>(a.p[12]);

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + ulong(k)];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + ulong(k)];
        if (lk > 0.0f) {
            const float alpha = exp(part_m[base + ulong(k)] - m_max);
            l_sum = fma(lk, alpha, l_sum);
            acc = fma(part_acc[(base + ulong(k)) * ulong(dim) + d], alpha, acc);
        }
    }
    out[(ulong(qi) * ulong(n_head) + ulong(h)) * ulong(dim) + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Fused QSA split-attend merge + sigmoid output gate + Q8_1 quantization (optional FP32 out when a.p[12] != nullptr).
// Grid: {n_head, rows, 1}, Threads: 256 (requires dim > 0 && dim <= 256 && (dim % 32) == 0).
kernel void q4_qsa_merge_gate_q8_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint d [[thread_index_in_threadgroup]]) {
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    if (int(d) >= dim) return;
    const int h = int(group.x);
    const int qi = int(group.y);
    const ulong base = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(n_chunks);

    device const float* part_acc = static_cast<device const float*>(a.p[9]);
    device const float* part_m = static_cast<device const float*>(a.p[10]);
    device const float* part_l = static_cast<device const float*>(a.p[11]);
    device float* out = static_cast<device float*>(a.p[12]);
    device const float* qg = static_cast<device const float*>(a.p[13]);
    device uchar* q8 = static_cast<device uchar*>(a.p[14]);

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + ulong(k)];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + ulong(k)];
        if (lk > 0.0f) {
            const float alpha = exp(part_m[base + ulong(k)] - m_max);
            l_sum = fma(lk, alpha, l_sum);
            acc = fma(part_acc[(base + ulong(k)) * ulong(dim) + d], alpha, acc);
        }
    }
    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    if (out != nullptr) {
        out[(ulong(qi) * ulong(n_head) + ulong(h)) * ulong(dim) + d] = val;
    }
    const ulong g_i = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(2 * dim) + ulong(dim + int(d));
    const float y = val / (1.0f + exp(-qg[g_i]));
    q8_put(q8 + ulong(qi) * ulong((n_head * dim) >> 5) * 36ul, h * dim + int(d), y);
}

// Fused QSA split-attend merge + sigmoid output gate -> clamped FP16 output.
// Grid: {n_head, rows, 1}, Threads: 256 (requires dim > 0 && dim <= 256).
kernel void q4_qsa_merge_gate_half_kernel(constant Q4Args& a [[buffer(0)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint d [[thread_index_in_threadgroup]]) {
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    if (int(d) >= dim) return;
    const int h = int(group.x);
    const int qi = int(group.y);
    const ulong base = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(n_chunks);

    device const float* part_acc = static_cast<device const float*>(a.p[9]);
    device const float* part_m = static_cast<device const float*>(a.p[10]);
    device const float* part_l = static_cast<device const float*>(a.p[11]);
    device const float* qg = static_cast<device const float*>(a.p[13]);
    device half* out_xh = static_cast<device half*>(a.p[14]);

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + ulong(k)];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + ulong(k)];
        if (lk > 0.0f) {
            const float alpha = exp(part_m[base + ulong(k)] - m_max);
            l_sum = fma(lk, alpha, l_sum);
            acc = fma(part_acc[(base + ulong(k)) * ulong(dim) + d], alpha, acc);
        }
    }
    const float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const ulong g_i = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(2 * dim) + ulong(dim + int(d));
    const float y = val / (1.0f + exp(-qg[g_i]));
    out_xh[(ulong(qi) * ulong(n_head) + ulong(h)) * ulong(dim) + d] = half(clamp(y, -65504.0f, 65504.0f));
}

template <int KV_FMT, int G_MAX, bool HAS_COW = false>
kernel void q4_qsa_attend_batch_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup int scell[kQsaChunk];
    threadgroup float s_m[G_MAX];
    threadgroup float s_l[G_MAX];
    threadgroup float s_alpha[G_MAX];

    const int sel_cap = a.n[0];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi = int(group.y);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const int n_ids = (KV_FMT == 2) ? min(sel_count[qi], sel_cap) : sel_count[qi];

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[G_MAX];
#pragma clang loop unroll(full)
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (int(tid) < kQsaChunk) {
            int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(sel_cap) + ulong(c0 + int(tid))] : -1;
            if (cell >= 0 && ring > 0 && !((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len > 0)) cell %= ring;
            scell[tid] = cell;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int c = int(warp); c < n_here; c += 8) {
            const int icell = scell[c];
            if (KV_FMT == 2 && icell < 0) {
                if (lane == 0u) {
                    for (int h = 0; h < G; ++h) sp[h][c] = -FLT_MAX;
                }
                continue;
            }
            const ulong row = ulong(icell);
            float dot_acc[G_MAX];
#pragma clang loop unroll(full)
            for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
            for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<KV_FMT, HAS_COW>(a, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                                  k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                                  k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                                  k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = simd_sum(dot_acc[h]);
                if (lane == 0u) sp[h][c] = s * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = int(warp); h < G; h += 8) {
            const float s0 = (int(lane) < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -FLT_MAX;
            const float m_chunk = simd_max(max(s0, s1));
            const float m_old = s_m[h];
            const float m_new = max(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f && (KV_FMT != 2 || m_new > -FLT_MAX * 0.5f)) ? exp(m_old - m_new) : 0.0f;
            const float w0 = (int(lane) < n_here && (KV_FMT != 2 || s0 > -FLT_MAX * 0.5f)) ? exp(s0 - m_new) : 0.0f;
            const float w1 = (int(lane) + 32 < n_here && (KV_FMT != 2 || s1 > -FLT_MAX * 0.5f)) ? exp(s1 - m_new) : 0.0f;
            const float l_chunk = simd_sum(w0 + w1);
            if (int(lane) < n_here) sp[h][lane] = w0;
            if (int(lane) + 32 < n_here) sp[h][lane + 32u] = w1;
            if (lane == 0u) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fma(s_l[h], alpha, l_chunk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                const int icell = scell[c];
                if (KV_FMT == 2 && icell < 0) continue;
                const float v = load_v1<KV_FMT, HAS_COW>(a, ulong(icell), kvh, n_kv, dim, int(tid));
                for (int h = 0; h < G; ++h) acc[h] = fma(sp[h][c], v, acc[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < dim) {
        device float* o_base = out + (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[ulong(h) * ulong(dim) + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

template [[host_name("q4_qsa_attend_batch_f16_8")]]       kernel decltype(q4_qsa_attend_batch_kernel<0, 8, false>)  q4_qsa_attend_batch_kernel<0, 8, false>;
template [[host_name("q4_qsa_attend_batch_f16_16")]]      kernel decltype(q4_qsa_attend_batch_kernel<0, 16, false>) q4_qsa_attend_batch_kernel<0, 16, false>;
template [[host_name("q4_qsa_attend_batch_q8_8")]]        kernel decltype(q4_qsa_attend_batch_kernel<1, 8, false>)  q4_qsa_attend_batch_kernel<1, 8, false>;
template [[host_name("q4_qsa_attend_batch_q8_16")]]       kernel decltype(q4_qsa_attend_batch_kernel<1, 16, false>) q4_qsa_attend_batch_kernel<1, 16, false>;
template [[host_name("q4_qsa_attend_batch_nvfp4_8")]]     kernel decltype(q4_qsa_attend_batch_kernel<2, 8, false>)  q4_qsa_attend_batch_kernel<2, 8, false>;
template [[host_name("q4_qsa_attend_batch_nvfp4_16")]]    kernel decltype(q4_qsa_attend_batch_kernel<2, 16, false>) q4_qsa_attend_batch_kernel<2, 16, false>;
template [[host_name("q4_qsa_attend_batch_nvfp4_cow_8")]]  kernel decltype(q4_qsa_attend_batch_kernel<2, 8, true>)  q4_qsa_attend_batch_kernel<2, 8, true>;
template [[host_name("q4_qsa_attend_batch_nvfp4_cow_16")]] kernel decltype(q4_qsa_attend_batch_kernel<2, 16, true>) q4_qsa_attend_batch_kernel<2, 16, true>;

// Vectorized GQA-4 online-softmax sparse QSA attention for head_dim == 256 (rows > 16 prefill / wide batch).
// Zero barriers inside the KV loop, register-resident Q (8 elems/lane), coalesced 16B K/V loads.
// Grid: {n_kv * n_gqa, rows, 1}, Threads: 128 (4 simdgroups), threadgroup(0): 4 * nh_tile * 258 * 4B.
template <bool IS_Q8>
kernel void q4_qsa_attend_batch_256_kernel(constant Q4Args& a [[buffer(0)]],
                                           threadgroup float* part [[threadgroup(0)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int sel_cap = a.n[0];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const float scale = a.f[0];

    const int per_kv = n_head / n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const int qi = int(group.y);
    const ulong head0 = ulong(qi) * ulong(n_head) + ulong(kh * per_kv + hp0);

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const int n_ids = sel_count[qi];

    const uint d0 = lane * 8u;
    if (n_ids <= 0) {
        if (sg < uint(nh_tile)) {
            device float* dst = out + (head0 + ulong(sg)) * 256ul + ulong(d0);
            *reinterpret_cast<device float4*>(dst) = float4(0.0f);
            *reinterpret_cast<device float4*>(dst + 4) = float4(0.0f);
        }
        return;
    }

    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint used = uint(clamp(n_ids, 1, int(groups)));
    if (used == 1u && sg != 0u) return;

    device const char* kc = IS_Q8 ? static_cast<device const char*>(a.p[3]) : nullptr;
    device const half* ks = IS_Q8 ? static_cast<device const half*>(a.p[4]) : nullptr;
    device const char* vc = IS_Q8 ? static_cast<device const char*>(a.p[5]) : nullptr;
    device const half* vs = IS_Q8 ? static_cast<device const half*>(a.p[6]) : nullptr;
    device const char* pfx_kc = IS_Q8 ? static_cast<device const char*>(a.pfx_p[0]) : nullptr;
    device const half* pfx_ks = IS_Q8 ? static_cast<device const half*>(a.pfx_p[1]) : nullptr;
    device const char* pfx_vc = IS_Q8 ? static_cast<device const char*>(a.pfx_p[2]) : nullptr;
    device const half* pfx_vs = IS_Q8 ? static_cast<device const half*>(a.pfx_p[3]) : nullptr;
    const int pfx_len = (IS_Q8 && a.pfx_len > 0) ? a.pfx_len : 0;
    device const half* k16 = IS_Q8 ? nullptr : static_cast<device const half*>(a.p[1]);
    device const half* v16 = IS_Q8 ? nullptr : static_cast<device const half*>(a.p[2]);
    const ulong k_cs = IS_Q8 ? a.kv_rs : 0ul;
    const ulong k_ss = k_cs >> 5;
    const ulong v_cs = IS_Q8 ? a.v_rs : 0ul;
    const ulong v_ss = v_cs >> 5;
    const uint sb = lane >> 2u;

    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    device const int* ids_row = sel_ids + ulong(qi) * ulong(sel_cap);
    for (int c = int(sg); sg < used && c < n_ids; c += int(used)) {
        int icell = ids_row[c];
        const bool in_pfx = (IS_Q8 && pfx_len > 0 && icell < pfx_len);
        if (IS_Q8 && pfx_len > 0) {
            if (!in_pfx) {
                icell -= pfx_len;
                if (ring > 0) icell %= ring;
            }
        } else if (ring > 0) {
            icell %= ring;
        }
        const ulong cell = ulong(icell);
        float4 k0, k1;
        if (IS_Q8) {
            device const char* kc_src = in_pfx ? pfx_kc : kc;
            device const half* ks_src = in_pfx ? pfx_ks : ks;
            const ulong koff = cell * k_cs + ulong(kh) * 256ul + ulong(d0);
            const uint2 kw = *reinterpret_cast<device const uint2*>(kc_src + koff);
            const float ksc = float(ks_src[cell * k_ss + ulong(kh) * 8ul + ulong(sb)]);
            k0 = float4(as_type<char4>(kw.x)) * ksc;
            k1 = float4(as_type<char4>(kw.y)) * ksc;
        } else {
            const ulong off_c = (cell * ulong(n_kv) + ulong(kh)) * 256ul + ulong(d0);
            k0 = float4(*reinterpret_cast<device const half4*>(k16 + off_c));
            k1 = float4(*reinterpret_cast<device const half4*>(k16 + off_c + 4ul));
        }

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        float4 v0, v1;
        if (IS_Q8) {
            device const char* vc_src = in_pfx ? pfx_vc : vc;
            device const half* vs_src = in_pfx ? pfx_vs : vs;
            const ulong voff = cell * v_cs + ulong(kh) * 256ul + ulong(d0);
            const uint2 vw = *reinterpret_cast<device const uint2*>(vc_src + voff);
            const float vsc = float(vs_src[cell * v_ss + ulong(kh) * 8ul + ulong(sb)]);
            v0 = float4(as_type<char4>(vw.x)) * vsc;
            v1 = float4(as_type<char4>(vw.y)) * vsc;
        } else {
            const ulong off_c = (cell * ulong(n_kv) + ulong(kh)) * 256ul + ulong(d0);
            v0 = float4(*reinterpret_cast<device const half4*>(v16 + off_c));
            v1 = float4(*reinterpret_cast<device const half4*>(v16 + off_c + 4ul));
        }
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            const float inv = denom[hp] > 0.0f ? (1.0f / denom[hp]) : 0.0f;
            device float* dst = out + (head0 + ulong(hp)) * 256ul + ulong(d0);
            *reinterpret_cast<device float4*>(dst) = acc0[hp] * inv;
            *reinterpret_cast<device float4*>(dst + 4) = acc1[hp] * inv;
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* vp_base = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) {
                m[ulong(hp) * used + sg] = maximum[hp];
                l[ulong(hp) * used + sg] = denom[hp];
            }
            threadgroup float* vp = vp_base + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0) = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[4];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        const float inv = total > 0.0f ? (1.0f / total) : 0.0f;
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = vp_base + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0), w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        device float* dst = out + (head0 + ulong(hp)) * 256ul + ulong(d0);
        *reinterpret_cast<device float4*>(dst) = s0 * inv;
        *reinterpret_cast<device float4*>(dst + 4) = s1 * inv;
    }
}
template [[host_name("q4_qsa_attend_batch_256_f16")]] kernel decltype(q4_qsa_attend_batch_256_kernel<false>) q4_qsa_attend_batch_256_kernel<false>;
template [[host_name("q4_qsa_attend_batch_256_q8")]]  kernel decltype(q4_qsa_attend_batch_256_kernel<true>)  q4_qsa_attend_batch_256_kernel<true>;

// Single-launch multi-sequence indexer store + pool (up to 64 rows across sequences, race-free for m <= kIdxRawRing - idx_block).
struct Q4IdxSeqsArgs {
    device void* p[4];        // [0]: idx_kraw, [1]: w_k_norm, [2]: at, [3]: unused
    device void* raw_ring[64];
    device void* pool[64];
    int pfx_blocks[64];
    uchar seq_first[64];
    int idx_dim, idx_block, n_rot, sections, rows, pad0;
    float theta_scale, eps;
};
static_assert(sizeof(Q4IdxSeqsArgs) == 1408, "Q4IdxSeqsArgs size mismatch");

template <typename PoolT>
kernel void q4_idx_store_pool_seqs_tmpl(constant Q4IdxSeqsArgs& a [[buffer(0)]],
                                        uint t [[threadgroup_position_in_grid]],
                                        uint d [[thread_index_in_threadgroup]]) {
    if (int(t) >= a.rows) return;
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int idx_dim = a.idx_dim;
    const int idx_block = a.idx_block;
    const int n_rot = a.n_rot;
    const int sections = a.sections;
    const float theta_scale = a.theta_scale;
    const float eps = a.eps;

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device const long* at = static_cast<device const long*>(a.p[2]);
    device float* ring_r = static_cast<device float*>(a.raw_ring[t]);
    device PoolT* pool_r = static_cast<device PoolT*>(a.pool[t]);

    const int rf = int(a.seq_first[t]);
    const long p0 = at[2 * rf];
    const long p = at[2 * int(t)];
    const long trn = at[2 * int(t) + 1];
    const long pfx_b = long(a.pfx_blocks[t]);
    if (pfx_b > 0 && p < pfx_b * long(idx_block)) return;

    if (p % long(idx_block) == long(idx_block - 1)) {
        const long b = p / long(idx_block);
        const long turn_first = trn - long(idx_block - 1);
        device const float* kraw_seq = idx_kraw + ulong(rf) * ulong(idx_dim);
        pool_and_rope_block(kraw_seq, ring_r, w_k_norm, pool_r + ulong(b - pfx_b) * ulong(idx_dim),
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, d, s_vec, s_part);
    }
    ring_r[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + d] = idx_kraw[ulong(t) * ulong(idx_dim) + d];
}
template [[host_name("q4_idx_store_pool_seqs_kernel")]]
kernel decltype(q4_idx_store_pool_seqs_tmpl<float>) q4_idx_store_pool_seqs_tmpl<float>;
template [[host_name("q4_idx_store_pool_seqs_f16_kernel")]]
kernel decltype(q4_idx_store_pool_seqs_tmpl<half>) q4_idx_store_pool_seqs_tmpl<half>;

// Single-launch multi-sequence QSA block scoring (up to 32 rows across sequences; per-row pool[t] and at[2*t]).
struct Q4QsaScoreSeqsArgs {
    device void* p[4];        // [0]: idx_q, [1]: score, [2]: at, [3]: unused
    device const void* pool[32];
    device const void* pfx_pool[32];
    int pfx_blocks[32];
    int max_blocks_row[32];
    int score_stride, max_blocks, idx_heads, idx_dim, idx_block, rows, bpw, pad;
};
static_assert(sizeof(Q4QsaScoreSeqsArgs) == 832, "Q4QsaScoreSeqsArgs size mismatch");

template <typename PoolT>
kernel void q4_qsa_score_seqs_tmpl(constant Q4QsaScoreSeqsArgs& a [[buffer(0)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sQ[16 * 128];
    const int t = int(group.y);
    if (t >= a.rows) return;

    const int score_stride = a.score_stride;
    const int max_blocks = a.max_blocks;
    const int idx_heads = a.idx_heads;
    const int idx_dim = a.idx_dim;
    const int idx_block = a.idx_block;
    const int bpw = (a.bpw > 0) ? a.bpw : 1;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int b_base = int(group.x) * (8 * bpw) + int(warp);

    device const long* at = static_cast<device const long*>(a.p[2]);
    device float* score = static_cast<device float*>(a.p[1]);
    const long p = at[2 * t];
    const long nv_raw = (p + 1l) / long(idx_block);
    const int mb_row = a.max_blocks_row[t];
    const long nv = (mb_row >= 0) ? min(nv_raw, long(mb_row)) : nv_raw;

    device const float* qt = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(idx_heads * idx_dim);
    const bool use_sq = (idx_dim == 128 && idx_heads <= 16);
    if (use_sq) {
        const int n4 = (idx_heads * 128) >> 2;
        for (int i4 = int(tid); i4 < n4; i4 += 256) {
            *reinterpret_cast<threadgroup float4*>(sQ + i4 * 4) =
                *reinterpret_cast<device const float4*>(qt + ulong(i4) * 4ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const PoolT* k_pool = static_cast<device const PoolT*>(a.pool[t]);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(a.pfx_pool[t]);
    const int pfx_b = a.pfx_blocks[t];
    for (int bk = 0; bk < bpw; ++bk) {
        const int b = b_base + bk * 8;
        if (b >= max_blocks) return;
        if (long(b) >= nv) {
            if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            continue;
        }
        device const PoolT* kb = (pfx_b > 0 && b < pfx_b)
            ? (pfx_k_pool + ulong(b) * ulong(idx_dim))
            : (k_pool + ulong(b - pfx_b) * ulong(idx_dim));
        float total = 0.0f;
        if (use_sq) {
            const float4 k4 = load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<threadgroup const float4*>(sQ + h * 128 + int(lane * 4u));
                float d = simd_sum(dot(k4, q4));
                total += (d > 0.0f ? d : 0.0f);
            }
        } else if (idx_dim == 128) {
            const float4 k4 = load_pool_f4(kb, lane * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h * 128) + lane * 4u);
                float d = simd_sum(dot(k4, q4));
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h * idx_dim);
                float d = 0.0f;
                for (int i = int(lane); i < idx_dim; i += 32) d = fma(qh[i], float(kb[i]), d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0u) score[ulong(t) * ulong(score_stride) + ulong(b)] = total * inv_sqrt_d;
    }
}
template [[host_name("q4_qsa_score_seqs_kernel")]]
kernel decltype(q4_qsa_score_seqs_tmpl<float>) q4_qsa_score_seqs_tmpl<float>;
template [[host_name("q4_qsa_score_seqs_f16_kernel")]]
kernel decltype(q4_qsa_score_seqs_tmpl<half>) q4_qsa_score_seqs_tmpl<half>;

struct Row256Q8 {
    uint2 raw;
    half sc;
};

struct Row256Nvfp4 {
    uint packed;   // 8 E2M1 nibbles (elems lane*8 .. lane*8+7)
    uchar sc;      // UE4M3 scale for group (lane >> 1)
};

inline Row256Q8 prefetch_row256_q8(device const char* q8_codes,
                                   device const half* q8_scales,
                                   device const char* pfx_q8_codes,
                                   device const half* pfx_q8_scales,
                                   int pfx_len, int sfx_ring,
                                   ulong cs, ulong ss,
                                   int cell, int kvh, uint lane) {
    if (cell < 0) return {uint2(0u), half(0.0h)};
    const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
    int r_idx = in_pfx ? cell : (cell - pfx_len);
    if (pfx_len > 0 && !in_pfx && sfx_ring > 0) r_idx %= sfx_ring;
    const ulong row = ulong(r_idx);
    device const char* kc = in_pfx ? pfx_q8_codes : q8_codes;
    device const half* ks = in_pfx ? pfx_q8_scales : q8_scales;
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return {
        *reinterpret_cast<device const uint2*>(kc + row * cs + col_off),
        ks[row * ss + ulong(kvh * 8) + ulong(lane >> 2u)]
    };
}

inline Row256Nvfp4 prefetch_row256_nvfp4(device const uchar* nv4,
                                         ulong row_bytes,
                                         int cell, int kvh, uint lane) {
    if (cell < 0) return {0u, uchar(0u)};
    device const uchar* base = nv4 + ulong(cell) * row_bytes + ulong(kvh) * 144ul;
    return {
        *reinterpret_cast<device const uint*>(base + ulong(lane) * 4ul),
        base[128ul + ulong(lane >> 1u)]
    };
}

inline Row256Nvfp4 prefetch_row256_nvfp4_cow(device const uchar* nv4,
                                             device const uchar* pfx_nv4,
                                             int pfx_len, int sfx_ring,
                                             ulong row_bytes,
                                             int cell, int kvh, uint lane) {
    if (cell < 0) return {0u, uchar(0u)};
    const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
    int r_idx = in_pfx ? cell : (cell - pfx_len);
    if (pfx_len > 0 && !in_pfx && sfx_ring > 0) r_idx %= sfx_ring;
    device const uchar* pool = in_pfx ? pfx_nv4 : nv4;
    device const uchar* base = pool + ulong(r_idx) * row_bytes + ulong(kvh) * 144ul;
    return {
        *reinterpret_cast<device const uint*>(base + ulong(lane) * 4ul),
        base[128ul + ulong(lane >> 1u)]
    };
}

inline uint4 prefetch_row256_f16(device const half* f16_ptr,
                                 ulong f16_rs,
                                 int cell, int kvh, uint lane) {
    if (cell < 0) return uint4(0u);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return *reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
}

inline void store_row256_q8(Row256Q8 b, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u) = half4(as_type<char4>(b.raw.x)) * b.sc;
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u + 4u) = half4(as_type<char4>(b.raw.y)) * b.sc;
}

inline void store_row256_nvfp4(Row256Nvfp4 b, threadgroup half* dst_row, uint lane) {
    const half s = nvfp4_ue4m3_to_half(b.sc);
    const uint p = b.packed;
    const half2 h04 = (as_type<half2>(((p & 0x00080008u) << 12u) | ((p & 0x00070007u) << 9u)) * half(0x1.0p+14f)) * s;
    const half2 h15 = (as_type<half2>(((p & 0x00800080u) << 8u)  | ((p & 0x00700070u) << 5u)) * half(0x1.0p+14f)) * s;
    const half2 h26 = (as_type<half2>(((p & 0x08000800u) << 4u)  | ((p & 0x07000700u) << 1u)) * half(0x1.0p+14f)) * s;
    const half2 h37 = (as_type<half2>((p & 0x80008000u)          | ((p & 0x70007000u) >> 3u)) * half(0x1.0p+14f)) * s;
    const uint4 out16 = uint4(
        as_type<uint>(half2(h04.x, h15.x)),
        as_type<uint>(half2(h26.x, h37.x)),
        as_type<uint>(half2(h04.y, h15.y)),
        as_type<uint>(half2(h26.y, h37.y)));
    *reinterpret_cast<threadgroup uint4*>(dst_row + lane * 8u) = out16;
}

inline void store_row256_f16(uint4 raw, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup uint4*>(dst_row + lane * 8u) = raw;
}

template <int KV_FMT, bool HAS_COW = false> struct Row256Buf;
template <bool HAS_COW> struct Row256Buf<0, HAS_COW> {
    using Type = uint4;
    static inline Type prefetch(device const void* p0, device const void*,
                                device const void*, device const void*, int, int,
                                ulong rs, ulong, int cell, int kvh, uint lane) {
        return prefetch_row256_f16(static_cast<device const half*>(p0), rs, cell, kvh, lane);
    }
    static inline void store(Type b, threadgroup half* dst_row, uint lane) {
        store_row256_f16(b, dst_row, lane);
    }
};
template <bool HAS_COW> struct Row256Buf<1, HAS_COW> {
    using Type = Row256Q8;
    static inline Type prefetch(device const void* p0, device const void* p1,
                                device const void* pfx_p0, device const void* pfx_p1,
                                int pfx_len, int sfx_ring,
                                ulong cs, ulong ss, int cell, int kvh, uint lane) {
        return prefetch_row256_q8(static_cast<device const char*>(p0), static_cast<device const half*>(p1),
                                  static_cast<device const char*>(pfx_p0), static_cast<device const half*>(pfx_p1),
                                  pfx_len, sfx_ring, cs, ss, cell, kvh, lane);
    }
    static inline void store(Type b, threadgroup half* dst_row, uint lane) {
        store_row256_q8(b, dst_row, lane);
    }
};
template <bool HAS_COW> struct Row256Buf<2, HAS_COW> {
    using Type = Row256Nvfp4;
    static inline Type prefetch(device const void* p0, device const void*,
                                device const void* pfx_p0, device const void*,
                                int pfx_len, int sfx_ring,
                                ulong rb, ulong, int cell, int kvh, uint lane) {
        if (HAS_COW) {
            return prefetch_row256_nvfp4_cow(static_cast<device const uchar*>(p0),
                                             static_cast<device const uchar*>(pfx_p0),
                                             pfx_len, sfx_ring, rb, cell, kvh, lane);
        }
        return prefetch_row256_nvfp4(static_cast<device const uchar*>(p0), rb, cell, kvh, lane);
    }
    static inline void store(Type b, threadgroup half* dst_row, uint lane) {
        store_row256_nvfp4(b, dst_row, lane);
    }
};

// High-throughput simdgroup_matrix batch attention for dim == 256, G <= 8.
// 128 threads = 4 warps; grid = (n_kv, rows, 1).
// When IS_DENSE == false: sparse QSA attention over sel_ids[qi, 0..n_ids-1].
// When IS_DENSE == true:  dense causal/whole NVFP4 attention over sequential cells [0..n_valid-1] (!at && !ml_out).
// Loads full 256-dim K/V rows coalesced across all 32 lanes (144 B NVFP4 / 256 B Q8 / 512 B FP16 per row,
// zero scatter, zero divergence) into a shared 16-row tile skv[16][264], software-pipelining
// the next 16 rows' device loads in registers while 16 back-to-back 8x8x8 MMAs execute on
// the current tile (2x2 key/dim split for Q*K^T, 64 dims/warp for P*V).
// Total TG memory = 16,224 B (<= 16 KB -> 2 concurrent TGs/core, padded strides avoid bank conflicts).
template <int KV_FMT, bool IS_DENSE = false, bool HAS_COW = false>
kernel void q4_qsa_attend_batch_mma_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kQStride = 264;   // 256 + 8 half -> 4 banks mod 32
    constexpr int kKvStride = 264;  // 256 + 8 half -> 4 banks mod 32 (16-byte aligned rows)
    constexpr int kPfStride = 64;   // 64 float
    constexpr int kPhStride = 72;   // 64 + 8 half -> 4 banks mod 32

    threadgroup half sq_h[8][kQStride];                  // 4,224 B
    threadgroup uint4 skv_raw[(16 * kKvStride) / 8];     // 8,448 B -> skv[16][264] + o_tmp
    threadgroup float sp_f[8][kPfStride];                // 2,048 B
    threadgroup uint4 sp_h_raw[(8 * kPhStride) / 8];     // 1,152 B -> sp_h[8][72] + sp_tmp[2][64]
    threadgroup int scell[kQsaChunk];                    //   256 B
    threadgroup float s_m[8];                            //    32 B
    threadgroup float s_l[8];                            //    32 B
    threadgroup float s_alpha[8];                        //    32 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_h_raw);
    threadgroup float* sp_tmp = reinterpret_cast<threadgroup float*>(sp_h_raw);

    const int n0 = a.n[0];  // sel_cap when !IS_DENSE; rows when IS_DENSE
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const bool whole = IS_DENSE && (a.n[6] != 0);
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi = int(group.y);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const int* sel_ids = IS_DENSE ? nullptr : static_cast<device const int*>(a.p[7]);
    device const int* sel_count = IS_DENSE ? nullptr : static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);
    const long n_ids = IS_DENSE
                           ? (whole ? (a.pos + long(n0)) : (a.pos + long(qi) + 1l))
                           : long((KV_FMT == 2) ? min(sel_count[qi], n0) : sel_count[qi]);

    device float* o_base = out + (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * 256ul;
    if (n_ids <= 0l) {
        for (int h = 0; h < G; ++h) {
            o_base[ulong(h) * 256ul + ulong(tid)] = 0.0f;
            o_base[ulong(h) * 256ul + ulong(tid) + 128ul] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * 256ul;
    for (int h = 0; h < 8; ++h) {
        if (h < G) {
            sq_h[h][tid] = half(q_base[ulong(h) * 256ul + ulong(tid)]);
            sq_h[h][tid + 128u] = half(q_base[ulong(h) * 256ul + ulong(tid) + 128ul]);
        } else {
            sq_h[h][tid] = half(0.0h);
            sq_h[h][tid + 128u] = half(0.0h);
        }
    }
    if (tid < 8u) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const void* k_p0 = (KV_FMT == 1) ? a.p[3] : a.p[1];
    device const void* k_p1 = (KV_FMT == 1) ? a.p[4] : nullptr;
    device const void* v_p0 = (KV_FMT == 1) ? a.p[5] : a.p[2];
    device const void* v_p1 = (KV_FMT == 1) ? a.p[6] : nullptr;
    device const void* pfx_k_p0 = (KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) ? a.pfx_p[0] : nullptr;
    device const void* pfx_k_p1 = (KV_FMT == 1) ? a.pfx_p[1] : nullptr;
    device const void* pfx_v_p0 = (KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) ? a.pfx_p[2] : nullptr;
    device const void* pfx_v_p1 = (KV_FMT == 1) ? a.pfx_p[3] : nullptr;
    const int pfx_len = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len > 0) ? a.pfx_len : 0;
    const int eff_ring = (pfx_len > 0) ? 0 : ring;
    const int sfx_ring = (pfx_len > 0) ? ring : 0;
    const ulong k_rs0 = (KV_FMT == 1) ? a.kv_rs : ((KV_FMT == 2) ? (ulong(n_kv) * 144ul) : (ulong(n_kv) * 256ul));
    const ulong k_rs1 = (KV_FMT == 1) ? (a.kv_rs >> 5) : 0ul;
    const ulong v_rs0 = (KV_FMT == 1) ? a.v_rs : ((KV_FMT == 2) ? (ulong(n_kv) * 144ul) : (ulong(n_kv) * 256ul));
    const ulong v_rs1 = (KV_FMT == 1) ? (a.v_rs >> 5) : 0ul;

    // Warp-private 528-float slice inside skv (2,112 B): holds all 8 O_acc tiles (512 floats) at once.
    threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(skv + warp * 4u * uint(kKvStride));
    const uint kh = warp >> 1u;
    const uint dh = warp & 1u;

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (long c0 = 0l; c0 < n_ids; c0 += long(kQsaChunk)) {
        const int n_here = int(min(long(kQsaChunk), n_ids - c0));
        if (int(tid) < kQsaChunk) {
            if (IS_DENSE) {
                long cell = (int(tid) < n_here) ? (c0 + long(tid)) : -1l;
                if (cell >= 0l && eff_ring > 0) cell %= long(eff_ring);
                scell[tid] = int(cell);
            } else {
                int cell = (int(tid) < n_here) ? sel_ids[ulong(qi) * ulong(n0) + ulong(c0 + long(tid))] : -1;
                if (cell >= 0 && eff_ring > 0) cell %= eff_ring;
                scell[tid] = cell;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: Q (8x256) * K_chunk^T (256x64) -> sp_f (8x64), software-pipelined 16 K rows/step.
        {
            typename Row256Buf<KV_FMT, HAS_COW>::Type k_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const int cell = scell[warp * 4u + r];
                k_buf[r] = Row256Buf<KV_FMT, HAS_COW>::prefetch(k_p0, k_p1, pfx_k_p0, pfx_k_p1, pfx_len, sfx_ring,
                                                                k_rs0, k_rs1, cell, kvh, lane);
            }

            for (int c_tile = 0; c_tile < n_here; c_tile += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    Row256Buf<KV_FMT, HAS_COW>::store(k_buf[r], skv + (warp * 4u + r) * uint(kKvStride), lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (c_tile + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const int cell = scell[uint(c_tile + 16) + warp * 4u + r];
                        k_buf[r] = Row256Buf<KV_FMT, HAS_COW>::prefetch(k_p0, k_p1, pfx_k_p0, pfx_k_p1, pfx_len, sfx_ring,
                                                                        k_rs0, k_rs1, cell, kvh, lane);
                    }
                }

                if (c_tile + int(kh) * 8 < n_here) {
                    simdgroup_float8x8 S_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    const int d_base = int(dh) * 128;
                    threadgroup half* sk_half = skv + kh * 8u * uint(kKvStride) + d_base;
#pragma clang loop unroll(full)
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, &sq_h[0][d_base + d], kQStride, ulong2(0, 0), false);
                        simdgroup_load(mk, sk_half + d, kKvStride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_acc, mq, mk, S_acc);
                    }
                    if (dh == 0u) {
                        simdgroup_store(S_acc, &sp_f[0][c_tile + int(kh) * 8], kPfStride, ulong2(0, 0), false);
                    } else {
                        simdgroup_store(S_acc, sp_tmp + kh * 64u, 8, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint mh = tid >> 4u;
                const uint mc = tid & 15u;
                if (c_tile + int(mc) < n_here) {
                    sp_f[mh][c_tile + int(mc)] += sp_tmp[(mc >> 3u) * 64u + mh * 8u + (mc & 7u)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 2: FP32 online softmax. Each of 4 warps handles 2 query heads.
        for (int hh = 0; hh < 2; ++hh) {
            const int h = int(warp) + hh * 4;
            if (h < G) {
                const bool v0 = (int(lane) < n_here) && (IS_DENSE || KV_FMT != 2 || scell[lane] >= 0);
                const bool v1 = (int(lane) + 32 < n_here) && (IS_DENSE || KV_FMT != 2 || scell[lane + 32u] >= 0);
                const float s0 = v0 ? (sp_f[h][lane] * scale) : -FLT_MAX;
                const float s1 = v1 ? (sp_f[h][lane + 32u] * scale) : -FLT_MAX;
                const float m_chunk = simd_max(max(s0, s1));
                const float m_old = s_m[h];
                const float m_new = max(m_old, m_chunk);
                const float alpha = (m_old > -FLT_MAX * 0.5f && (IS_DENSE || KV_FMT != 2 || m_new > -FLT_MAX * 0.5f)) ? exp(m_old - m_new) : 0.0f;
                const float w0 = v0 ? exp(s0 - m_new) : 0.0f;
                const float w1 = v1 ? exp(s1 - m_new) : 0.0f;
                const float l_chunk = simd_sum(w0 + w1);
                sp_h[h * kPhStride + int(lane)] = half(w0);
                sp_h[h * kPhStride + int(lane) + 32] = half(w1);
                if (lane == 0u) {
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = fma(s_l[h], alpha, l_chunk);
                }
            } else {
                sp_h[h * kPhStride + int(lane)] = half(0.0h);
                sp_h[h * kPhStride + int(lane) + 32] = half(0.0h);
                if (lane == 0u) s_alpha[h] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: P (8x64) * V_chunk (64x256) -> O_acc[0..7] (8x64 per warp).
        if (c0 > 0l) {
            bool need_rescale = false;
            for (int h = 0; h < G; ++h) {
                if (s_alpha[h] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[r0];
                const float a1 = s_alpha[r1];
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    o_tmp[j * 64u + lane] *= a0;
                    o_tmp[j * 64u + lane + 32u] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_load(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Software-pipelined 16 full V rows/step overlapping device prefetch with 16 back-to-back MMAs.
        {
            typename Row256Buf<KV_FMT, HAS_COW>::Type v_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const int cell = scell[warp * 4u + r];
                v_buf[r] = Row256Buf<KV_FMT, HAS_COW>::prefetch(v_p0, v_p1, pfx_v_p0, pfx_v_p1, pfx_len, sfx_ring,
                                                                v_rs0, v_rs1, cell, kvh, lane);
            }

            const uint d_warp = warp * 64u;
            for (int k0 = 0; k0 < n_here; k0 += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    Row256Buf<KV_FMT, HAS_COW>::store(v_buf[r], skv + (warp * 4u + r) * uint(kKvStride), lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (k0 + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const int cell = scell[uint(k0 + 16) + warp * 4u + r];
                        v_buf[r] = Row256Buf<KV_FMT, HAS_COW>::prefetch(v_p0, v_p1, pfx_v_p0, pfx_v_p1, pfx_len, sfx_ring,
                                                                        v_rs0, v_rs1, cell, kvh, lane);
                    }
                }

                simdgroup_half8x8 mp0;
                simdgroup_load(mp0, sp_h + k0, kPhStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + d_warp + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[j], mp0, mv, O_acc[j]);
                }
                if (k0 + 8 < n_here) {
                    simdgroup_half8x8 mp1;
                    simdgroup_load(mp1, sp_h + k0 + 8, kPhStride, ulong2(0, 0), false);
                    threadgroup half* sv1 = skv + 8u * uint(kKvStride) + d_warp;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sv1 + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[j], mp1, mv, O_acc[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Phase 4: Final output normalization O_acc[0..7] / s_l -> out (all 8 tiles at once).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const float inv_l0 = (int(r0) < G && s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
    const float inv_l1 = (int(r1) < G && s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint d_base = warp * 64u + c0_l;
    if (int(r0) < G) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_base[ulong(r0) * 256ul + ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
        }
    }
    if (int(r1) < G) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_base[ulong(r1) * 256ul + ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
        }
    }
}

template [[host_name("q4_qsa_attend_batch_mma_f16_8")]]       kernel decltype(q4_qsa_attend_batch_mma_kernel<0, false, false>) q4_qsa_attend_batch_mma_kernel<0, false, false>;
template [[host_name("q4_qsa_attend_batch_mma_q8_8")]]        kernel decltype(q4_qsa_attend_batch_mma_kernel<1, false, false>) q4_qsa_attend_batch_mma_kernel<1, false, false>;
template [[host_name("q4_qsa_attend_batch_mma_nvfp4_8")]]     kernel decltype(q4_qsa_attend_batch_mma_kernel<2, false, false>) q4_qsa_attend_batch_mma_kernel<2, false, false>;
template [[host_name("q4_qsa_attend_batch_mma_nvfp4_cow_8")]] kernel decltype(q4_qsa_attend_batch_mma_kernel<2, false, true>)  q4_qsa_attend_batch_mma_kernel<2, false, true>;
template [[host_name("q4_attend_nvfp4_batch_mma_8")]]         kernel decltype(q4_qsa_attend_batch_mma_kernel<2, true, false>)  q4_qsa_attend_batch_mma_kernel<2, true, false>;
template [[host_name("q4_attend_nvfp4_batch_mma_cow_8")]]     kernel decltype(q4_qsa_attend_batch_mma_kernel<2, true, true>)   q4_qsa_attend_batch_mma_kernel<2, true, true>;

// ---- Dense Causal / Whole Attention over Native NVFP4-G16 KV Pools ----

// Split-K dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_chunks, n_kv, rows), threads = 256.
template <int G_MAX, bool HAS_COW = false>
kernel void q4_attend_nvfp4_split_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup float spt[kQsaChunk][G_MAX];
    threadgroup float s_m[G_MAX];
    threadgroup float s_l[G_MAX];
    threadgroup float s_alpha[G_MAX];

    const int rows = a.n[0];
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const bool whole = a.n[6] != 0;
    const int keys_per_chunk = a.n[7];
    const float scale = a.f[0];

    const int chunk = int(group.x);
    const int kvh = int(group.y);
    const int qi = int(group.z);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const long* at = static_cast<device const long*>(a.p[7]);
    device float* part_acc = static_cast<device float*>(a.p[9]);
    device float* part_m = static_cast<device float*>(a.p[10]);
    device float* part_l = static_cast<device float*>(a.p[11]);

    const long base_pos = at ? *at : a.pos;
    const long n_valid = whole ? (base_pos + long(rows)) : (base_pos + long(qi) + 1l);
    const long c_start = long(chunk) * long(keys_per_chunk);
    const long c_end = min(n_valid, c_start + long(keys_per_chunk));

    const ulong ml_base = (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(n_chunks) + ulong(chunk);
    if (c_start >= c_end) {
        if (int(tid) < G) {
            part_m[ml_base + ulong(tid) * ulong(n_chunks)] = -INFINITY;
            part_l[ml_base + ulong(tid) * ulong(n_chunks)] = 0.0f;
        }
        return;
    }

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[G_MAX];
#pragma clang loop unroll(full)
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long c0 = c_start; c0 < c_end; c0 += long(kQsaChunk)) {
        const int n_here = int(min(long(kQsaChunk), c_end - c0));

        for (int c = int(warp); c < n_here; c += 8) {
            long cell = c0 + long(c);
            if (ring > 0 && !(HAS_COW && a.pfx_len > 0)) cell %= long(ring);
            const ulong row = ulong(cell);
            float dot_acc[G_MAX];
#pragma clang loop unroll(full)
            for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
            for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<2, HAS_COW>(a, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                                  k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                                  k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                                  k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = simd_sum(dot_acc[h]);
                if (lane == 0u) sp[h][c] = s * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = int(warp); h < G; h += 8) {
            const float s0 = (int(lane) < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -INFINITY;
            const float m_chunk = simd_max(max(s0, s1));
            const float m_old = s_m[h];
            const float m_new = max(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float w0 = (int(lane) < n_here && s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float w1 = (int(lane) + 32 < n_here && s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
            const float l_chunk = simd_sum(w0 + w1);
            if (int(lane) < n_here) spt[lane][h] = w0;
            if (int(lane) + 32 < n_here) spt[lane + 32u][h] = w1;
            if (lane == 0u) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fma(s_l[h], alpha, l_chunk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long cell = c0 + long(c);
                if (ring > 0 && !(HAS_COW && a.pfx_len > 0)) cell %= long(ring);
                const float v = load_v1<2, HAS_COW>(a, ulong(cell), kvh, n_kv, dim, int(tid));
                for (int h = 0; h < G; ++h) acc[h] = fma(spt[c][h], v, acc[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (int(tid) < G) {
        part_m[ml_base + ulong(tid) * ulong(n_chunks)] = s_m[tid];
        part_l[ml_base + ulong(tid) * ulong(n_chunks)] = s_l[tid];
    }
    if (int(tid) < dim) {
        for (int h = 0; h < G; ++h) {
            const ulong slot = (ulong(qi) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_chunks) + ulong(chunk);
            part_acc[slot * ulong(dim) + tid] = acc[h];
        }
    }
}

template [[host_name("q4_attend_nvfp4_split_8")]]      kernel decltype(q4_attend_nvfp4_split_kernel<8, false>)  q4_attend_nvfp4_split_kernel<8, false>;
template [[host_name("q4_attend_nvfp4_split_16")]]     kernel decltype(q4_attend_nvfp4_split_kernel<16, false>) q4_attend_nvfp4_split_kernel<16, false>;
template [[host_name("q4_attend_nvfp4_split_cow_8")]]  kernel decltype(q4_attend_nvfp4_split_kernel<8, true>)   q4_attend_nvfp4_split_kernel<8, true>;
template [[host_name("q4_attend_nvfp4_split_cow_16")]] kernel decltype(q4_attend_nvfp4_split_kernel<16, true>)  q4_attend_nvfp4_split_kernel<16, true>;

kernel void q4_attend_nvfp4_merge_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint d [[thread_index_in_threadgroup]]) {
    const int n_chunks = a.n[1];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    if (int(d) >= dim) return;
    const int h = int(group.x);
    const int qi = int(group.y);
    const ulong out_row = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base = out_row * ulong(n_chunks);

    device float* ml_out = static_cast<device float*>(a.p[8]);
    device const float* part_acc = static_cast<device const float*>(a.p[9]);
    device const float* part_m = static_cast<device const float*>(a.p[10]);
    device const float* part_l = static_cast<device const float*>(a.p[11]);
    device float* out = static_cast<device float*>(a.p[12]);

    float m_max = -INFINITY;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + ulong(k)];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + ulong(k)];
        if (lk > 0.0f && m_max > -INFINITY) {
            const float alpha = exp(part_m[base + ulong(k)] - m_max);
            l_sum = fma(lk, alpha, l_sum);
            acc = fma(part_acc[(base + ulong(k)) * ulong(dim) + d], alpha, acc);
        }
    }
    if (ml_out != nullptr && d == 0u) {
        ml_out[2ul * out_row + 0ul] = m_max;
        ml_out[2ul * out_row + 1ul] = l_sum;
    }
    out[out_row * ulong(dim) + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched dense causal/whole GQA kernel over native NVFP4-G16 KV: grid = (n_kv, rows), threads = 256.
template <int G_MAX, bool HAS_COW = false>
kernel void q4_attend_nvfp4_batch_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[G_MAX][256];
    threadgroup float sp[G_MAX][kQsaChunk];
    threadgroup float spt[kQsaChunk][G_MAX];
    threadgroup float s_m[G_MAX];
    threadgroup float s_l[G_MAX];
    threadgroup float s_alpha[G_MAX];

    const int rows = a.n[0];
    const int dim = a.n[2];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const bool whole = a.n[6] != 0;
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi = int(group.y);
    const int G = n_head / n_kv;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const long* at = static_cast<device const long*>(a.p[7]);
    device float* ml_out = static_cast<device float*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);

    const long base_pos = at ? *at : a.pos;
    const long n_valid = whole ? (base_pos + long(rows)) : (base_pos + long(qi) + 1l);

    device const float* q_base = static_cast<device const float*>(a.p[0]) +
                                 (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
    for (int i = int(tid); i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (int(tid) < G) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[G_MAX];
#pragma clang loop unroll(full)
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (long c0 = 0l; c0 < n_valid; c0 += long(kQsaChunk)) {
        const int n_here = int(min(long(kQsaChunk), n_valid - c0));

        for (int c = int(warp); c < n_here; c += 8) {
            long cell = c0 + long(c);
            if (ring > 0 && !(HAS_COW && a.pfx_len > 0)) cell %= long(ring);
            const ulong row = ulong(cell);
            float dot_acc[G_MAX];
#pragma clang loop unroll(full)
            for (int h = 0; h < G_MAX; ++h) dot_acc[h] = 0.0f;
            for (int d0 = int(lane) * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<2, HAS_COW>(a, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    dot_acc[h] += k8[0] * sq[h][d0 + 0] + k8[1] * sq[h][d0 + 1] +
                                  k8[2] * sq[h][d0 + 2] + k8[3] * sq[h][d0 + 3] +
                                  k8[4] * sq[h][d0 + 4] + k8[5] * sq[h][d0 + 5] +
                                  k8[6] * sq[h][d0 + 6] + k8[7] * sq[h][d0 + 7];
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = simd_sum(dot_acc[h]);
                if (lane == 0u) sp[h][c] = s * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = int(warp); h < G; h += 8) {
            const float s0 = (int(lane) < n_here) ? sp[h][lane] : -INFINITY;
            const float s1 = (int(lane) + 32 < n_here) ? sp[h][lane + 32u] : -INFINITY;
            const float m_chunk = simd_max(max(s0, s1));
            const float m_old = s_m[h];
            const float m_new = max(m_old, m_chunk);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float w0 = (int(lane) < n_here && s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float w1 = (int(lane) + 32 < n_here && s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
            const float l_chunk = simd_sum(w0 + w1);
            if (int(lane) < n_here) spt[lane][h] = w0;
            if (int(lane) + 32 < n_here) spt[lane + 32u][h] = w1;
            if (lane == 0u) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fma(s_l[h], alpha, l_chunk);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(tid) < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                long cell = c0 + long(c);
                if (ring > 0 && !(HAS_COW && a.pfx_len > 0)) cell %= long(ring);
                const float v = load_v1<2, HAS_COW>(a, ulong(cell), kvh, n_kv, dim, int(tid));
                for (int h = 0; h < G; ++h) acc[h] = fma(spt[c][h], v, acc[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (ml_out != nullptr && int(tid) < G) {
        const ulong out_row = ulong(qi) * ulong(n_head) + ulong(kvh * G) + ulong(tid);
        ml_out[2ul * out_row + 0ul] = s_m[tid];
        ml_out[2ul * out_row + 1ul] = s_l[tid];
    }
    if (int(tid) < dim) {
        device float* o_base = out + (ulong(qi) * ulong(n_head) + ulong(kvh * G)) * ulong(dim);
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[ulong(h) * ulong(dim) + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

template [[host_name("q4_attend_nvfp4_batch_8")]]      kernel decltype(q4_attend_nvfp4_batch_kernel<8, false>)  q4_attend_nvfp4_batch_kernel<8, false>;
template [[host_name("q4_attend_nvfp4_batch_16")]]     kernel decltype(q4_attend_nvfp4_batch_kernel<16, false>) q4_attend_nvfp4_batch_kernel<16, false>;
template [[host_name("q4_attend_nvfp4_batch_cow_8")]]  kernel decltype(q4_attend_nvfp4_batch_kernel<8, true>)   q4_attend_nvfp4_batch_kernel<8, true>;
template [[host_name("q4_attend_nvfp4_batch_cow_16")]] kernel decltype(q4_attend_nvfp4_batch_kernel<16, true>)  q4_attend_nvfp4_batch_kernel<16, true>;

// ---- 4. MTP (blk.40) Input Fusion & 2D Split ----

kernel void q4_mtp_eh_concat_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint b [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int hc = a.n[1];
    const float eps = a.f[0];
    const int t = int(b) / hc;
    const int c = int(b) - t * hc;

    device const float* er = static_cast<device const float*>(a.p[0]) + ulong(t) * ulong(n_embd);
    device const float* hr = static_cast<device const float*>(a.p[1]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(n_embd);
    device const float* w_enorm = static_cast<device const float*>(a.p[2]);
    device const float* wh = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(n_embd);
    device float* dst = static_cast<device float*>(a.p[4]) + (ulong(t) * ulong(hc) + ulong(c)) * ulong(2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = int(tid); d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fma(ev, ev, sse);
        ssh = fma(hv, hv, ssh);
    }
    const float inv_e = rsqrt(block_sum_256(sse, part, tid) / float(n_embd) + eps);
    const float inv_h = rsqrt(block_sum_256(ssh, part, tid) / float(n_embd) + eps);
    for (int d = int(tid); d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

kernel void q4_split_2d_kernel(constant Q4Args& a [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const int na = a.n[0];
    const int nb = a.n[1];
    const int width = na + nb;
    const int c = int(gid.x);
    if (c >= width) return;
    const ulong r = ulong(gid.y);
    const float v = static_cast<device const float*>(a.p[0])[r * ulong(width) + ulong(c)];
    if (c < na) static_cast<device float*>(a.p[1])[r * ulong(na) + ulong(c)] = v;
    else static_cast<device float*>(a.p[2])[r * ulong(nb) + ulong(c - na)] = v;
}

kernel void q4_split_2d_vec4_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    const uint na4 = uint(a.n[0]) >> 2u;
    const uint nb4 = uint(a.n[1]) >> 2u;
    const uint width4 = na4 + nb4;
    const uint c4 = gid.x;
    if (c4 >= width4) return;
    const ulong r = ulong(gid.y);
    const float4 v = static_cast<device const float4*>(a.p[0])[r * ulong(width4) + ulong(c4)];
    if (c4 < na4) static_cast<device float4*>(a.p[1])[r * ulong(na4) + ulong(c4)] = v;
    else static_cast<device float4*>(a.p[2])[r * ulong(nb4) + ulong(c4 - na4)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

kernel void q4_gdn_conv_l2_gates_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint b [[threadgroup_position_in_grid]],
                                        uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.n[0];
    const int v_heads = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const float eps = a.f[0];
    const int conv_heads = 2 * k_heads + v_heads;

    if (int(b) == conv_heads) {
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[5]);
        device float* beta_out = static_cast<device float*>(a.p[6]);
        device const float* dt = static_cast<device const float*>(a.p[7]);
        device const float* a_vec = static_cast<device const float*>(a.p[8]);
        const int total = rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    threadgroup float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * s_dim + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device float* st = static_cast<device float*>(a.p[3]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[4]);
    device void* snap_past = a.p[13];
    device void* snap_ovf = a.p[14];
    const int snap_fmt = a.n[5];

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    bool ovf = false;
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (device void* sp = snap_slot_of(snap_past, a.stride, a.snaps, t, snap_fmt)) {
            const ulong off = ulong(c) * 3ul;
            if (snap_fmt == 0) {
                device float* dst = static_cast<device float*>(sp) + off;
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
            } else if (snap_fmt == 1) {
                device ushort* dst = static_cast<device ushort*>(sp) + off;
                dst[0] = q4_snap_pack_f16(s0, ovf);
                dst[1] = q4_snap_pack_f16(s1, ovf);
                dst[2] = q4_snap_pack_f16(s2, ovf);
            } else {
                device ushort* dst = static_cast<device ushort*>(sp) + off;
                dst[0] = q4_snap_pack_bf16(s0);
                dst[1] = q4_snap_pack_bf16(s1);
                dst[2] = q4_snap_pack_bf16(s2);
            }
        }
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }
    if (ovf) q4_snap_mark_ovf(snap_ovf);
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// 4 columns (4 simdgroups = 128 threads) per threadgroup for s_dim == 128.
template <bool STATE_BF16>
kernel void q4_gdn_state_reg_128_kernel_t(constant Q4Args& a [[buffer(0)]],
                                          uint tg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const int per_head = dim / 4;   // 32 threadgroups per head
    const int h = int(tg) / per_head;
    const int hk = h % k_heads;
    const int j = (int(tg) % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[4]);
    device const float* decay = static_cast<device const float*>(a.p[5]);
    device const float* share = static_cast<device const float*>(a.p[6]);
    device float* s = static_cast<device float*>(a.p[9]);
    device float* out = static_cast<device float*>(a.p[11]);
    device void* snap = a.p[13];
    device void* snap_ovf = a.p[14];
    const int snap_fmt = a.n[5];

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + lane + uint(k) * 32u);

    bool ovf = false;
    for (int row = 0; row < rows; ++row) {
        device const float* x = qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k] = x[ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        }
        const float v = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(dc * c[k], kk[k], sk);
        sk = simd_sum(sk);
        const float delta = (v - sk) * sh;

        float o = 0.0f;
        device void* m = snap_slot_of(snap, a.stride, a.snaps, row, snap_fmt);
        device float* mf = (m && snap_fmt == 0 && !STATE_BF16) ? (static_cast<device float*>(m) + mine) : nullptr;
        device ushort* mh = (m && (snap_fmt != 0 || STATE_BF16)) ? (static_cast<device ushort*>(m) + mine) : nullptr;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint i = lane + uint(k) * 32u;
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            if (mf) mf[i] = nv;
            else if (mh) mh[i] = (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv);
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
    }
    if (ovf) q4_snap_mark_ovf(snap_ovf);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(s, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_128_kernel_t<true>) q4_gdn_state_reg_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_128_kernel")]]
kernel decltype(q4_gdn_state_reg_128_kernel_t<false>) q4_gdn_state_reg_128_kernel_t<false>;
#endif
template <bool QUANT>
kernel void q4_gdn_out_sigmoid_quant_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint bh [[threadgroup_position_in_grid]],
                                            uint d [[thread_index_in_threadgroup]]) {
    threadgroup float part[4];
    const int s_dim = a.n[0];
    const int v_heads = a.n[1];
    const int conv_dim = a.n[4];
    const float eps = a.f[0];
    const int t = int(bh) / v_heads;
    const int h = int(bh) - t * v_heads;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* o_norm = static_cast<device const float*>(a.p[10]);
    device float* out = static_cast<device float*>(a.p[11]);

    const ulong at = ulong(bh) * ulong(s_dim) + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part, d);
    const float z = qkv_gate[ulong(t) * qg_stride + ulong(conv_dim) + ulong(h * s_dim) + d];
    const float y = o * rsqrt(os / float(s_dim) + eps) * o_norm[d] * q4_sig(z);
    out[at] = y;
    if (QUANT) {
        device uchar* q_row = static_cast<device uchar*>(a.p[12]) + ulong(t) * ulong(d_inner >> 5) * 36ul;
        q8_put(q_row, h * s_dim + int(d), y);
    }
}

template [[host_name("q4_gdn_out_sigmoid_quant_0")]] kernel decltype(q4_gdn_out_sigmoid_quant_kernel<false>) q4_gdn_out_sigmoid_quant_kernel<false>;
template [[host_name("q4_gdn_out_sigmoid_quant_1")]] kernel decltype(q4_gdn_out_sigmoid_quant_kernel<true>) q4_gdn_out_sigmoid_quant_kernel<true>;

// Multi-sequence fused GDN decode kernels (Engine::step(), up to 16 sequences, s_dim == 128).
// Kernel 1: Conv4+SiLU + Q/K L2 norm per sequence + alpha/beta gates across all total_rows.
// Grid: {conv_heads + 1, n_seqs, 1}, Threads: 128.
kernel void q4_gdn_conv_l2_gates_seqs_kernel(constant Q4GdnSeqsArgs& a [[buffer(0)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.s_dim;
    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int total_rows = a.total_rows;
    const float eps = a.eps;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(group.x);
    const int si = int(group.y);

    if (b == conv_heads) {
        if (si != 0) return;
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[4]);
        device float* beta_out = static_cast<device float*>(a.p[5]);
        device const float* dt = static_cast<device const float*>(a.p[6]);
        device const float* a_vec = static_cast<device const float*>(a.p[7]);
        const int total = total_rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    if (si >= a.n_seqs) return;
    threadgroup float part[4];
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * s_dim + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    const int first = a.first[si];
    const int m = a.rows[si];
    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device float* st = static_cast<device float*>(a.state[si]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[3]);
    device void* snap_past = a.snap[si];
    device void* snap_ovf = a.p[9];
    const int snap_fmt = a.snap_fmt;

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    bool ovf = false;
    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        const float v = qkv_gate[ulong(row) * qg_stride + ulong(c)];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (snap_past != nullptr && t == 0) {
            const ulong off = ulong(c) * 3ul;
            if (snap_fmt == 0) {
                device float* dst = static_cast<device float*>(snap_past) + off;
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
            } else if (snap_fmt == 1) {
                device ushort* dst = static_cast<device ushort*>(snap_past) + off;
                dst[0] = q4_snap_pack_f16(s0, ovf);
                dst[1] = q4_snap_pack_f16(s1, ovf);
                dst[2] = q4_snap_pack_f16(s2, ovf);
            } else {
                device ushort* dst = static_cast<device ushort*>(snap_past) + off;
                dst[0] = q4_snap_pack_bf16(s0);
                dst[1] = q4_snap_pack_bf16(s1);
                dst[2] = q4_snap_pack_bf16(s2);
            }
        }
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(row) * ulong(conv_dim) + ulong(c)] = y;
    }
    if (ovf) q4_snap_mark_ovf(snap_ovf);
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Kernel 2: Register-resident state update for up to 16 sequences (4 columns = 128 threads per TG).
// Grid: {v_heads * 32, n_seqs, 1}, Threads: 128.
template <bool STATE_BF16>
kernel void q4_gdn_state_reg_128_seqs_kernel_t(constant Q4GdnSeqsArgs& a [[buffer(0)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int m = a.rows[si];
    const int tg = int(group.x);
    const int per_head = dim / 4;   // 32 threadgroups per head
    const int h = tg / per_head;
    const int hk = h % k_heads;
    const int j = (tg % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[3]);
    device const float* decay = static_cast<device const float*>(a.p[4]);
    device const float* share = static_cast<device const float*>(a.p[5]);
    device float* s = static_cast<device float*>(a.state[si]);
    device float* out = static_cast<device float*>(a.p[8]);
    device void* snap = a.snap[si];
    device void* snap_ovf = a.p[9];
    const int snap_fmt = a.snap_fmt;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + lane + uint(k) * 32u);

    bool ovf = false;
    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        device const float* x = qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k] = x[ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        }
        const float v = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(dc * c[k], kk[k], sk);
        sk = simd_sum(sk);
        const float delta = (v - sk) * sh;

        float o = 0.0f;
        const bool do_snap = (snap != nullptr && t == 0);
        device float* snf = (do_snap && snap_fmt == 0 && !STATE_BF16) ? (static_cast<device float*>(snap) + mine) : nullptr;
        device ushort* snh = (do_snap && (snap_fmt != 0 || STATE_BF16)) ? (static_cast<device ushort*>(snap) + mine) : nullptr;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint i = lane + uint(k) * 32u;
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            if (snf) snf[i] = nv;
            else if (snh) snh[i] = (snap_fmt == 1) ? q4_snap_pack_f16(nv, ovf) : q4_snap_pack_bf16(nv);
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
    }
    if (ovf) q4_snap_mark_ovf(snap_ovf);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(s, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_128_seqs_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_128_seqs_kernel_t<true>) q4_gdn_state_reg_128_seqs_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_128_seqs_kernel")]]
kernel decltype(q4_gdn_state_reg_128_seqs_kernel_t<false>) q4_gdn_state_reg_128_seqs_kernel_t<false>;
#endif
// ---- 6. Fused Shared-Expert Scalar Gate + In-Place Multiply ----

kernel void q4_shexp_gate_mul_kernel(constant Q4Args& a [[buffer(0)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    device const float* wg = static_cast<device const float*>(a.p[0]);
    device const float* xn = static_cast<device const float*>(a.p[1]) + ulong(row) * ulong(n_embd);
    device float* fo = static_cast<device float*>(a.p[2]) + ulong(row) * ulong(n_embd);
    float s = 0.0f;
    for (int i = int(tid); i < n_embd; i += 256) s = fma(wg[i], xn[i], s);
    const float dot = block_sum_256(s, part, tid);
    const float g = q4_sig(dot);
    for (int i = int(tid); i < n_embd; i += 256) fo[i] *= g;
}

kernel void q4_shexp_gate_mul_v4_kernel(constant Q4Args& a [[buffer(0)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[8];
    const int n_embd = a.n[0];
    const int n4 = n_embd >> 2;
    device const packed_float4* wg4 = reinterpret_cast<device const packed_float4*>(a.p[0]);
    device const packed_float4* xn4 = reinterpret_cast<device const packed_float4*>(
        static_cast<device const float*>(a.p[1]) + ulong(row) * ulong(n_embd));
    device packed_float4* fo4 = reinterpret_cast<device packed_float4*>(
        static_cast<device float*>(a.p[2]) + ulong(row) * ulong(n_embd));
    float s = 0.0f;
    for (int i = int(tid); i < n4; i += 256) s += dot(float4(wg4[i]), float4(xn4[i]));
    const float g = q4_sig(block_sum_256(s, part, tid));
    for (int i = int(tid); i < n4; i += 256) fo4[i] = packed_float4(float4(fo4[i]) * g);
}

// ---- 7. Fused GR Up-Projection + Sigmoid Gate + HC-4 Mean + Optional Q8_1 Quantization ----
// Supports hc == 4, hc_lr == 256, rows in 1..8, n_embd % 32 == 0, w_type in {Q6_K (14), Q4_K (12), Q8_0 (8)}.
// Supports direct FP32 lo (a.n[4] != 0, eliminating Q8_1 quantization of lo) or legacy Q8_1 lo (a.n[4] == 0).
// Grid: {n_embd / 32, 1, 1}. Each TG covers 32 channels (1 full Q8_1 block) so Q8_1 output needs zero atomics/fences.

struct q4_block_q8_0 {
    half d;
    char qs[32];
};

struct q4_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct q4_block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    half d;
};

// Decode (d, dmin) and (sc_lo, m_lo, sc_hi, m_hi) for 64-elem group j in 0..3 from ONE 128-bit header load.
static inline void q4_k4_hdr_decode(device const q4_block_q4_K* b, uint j,
                                    thread float& dl_lo, thread float& ml_lo,
                                    thread float& dl_hi, thread float& ml_hi) {
    const uint4 hdr = uint4(*reinterpret_cast<device const packed_uint4*>(b));
    const half2 dd = as_type<half2>(hdr.x);
    const float d = float(dd.x), dmin = float(dd.y);
    const uint sh16 = (j & 1u) * 16u;
    const uint u0 = hdr.y >> sh16;
    const uint u1 = hdr.z >> sh16;
    const uint u2 = hdr.w >> sh16;
    const uint sc_lo = (j < 2u) ? (u0 & 63u)          : ((u2 & 0xFu) | ((u0 & 0xC0u) >> 2u));
    const uint m_lo  = (j < 2u) ? (u1 & 63u)          : (((u2 >> 4u) & 0xFu) | ((u1 & 0xC0u) >> 2u));
    const uint sc_hi = (j < 2u) ? ((u0 >> 8u) & 63u)  : (((u2 >> 8u) & 0xFu) | ((u0 >> 10u) & 0x30u));
    const uint m_hi  = (j < 2u) ? ((u1 >> 8u) & 63u)  : (((u2 >> 12u) & 0xFu) | ((u1 >> 10u) & 0x30u));
    dl_lo = d * float(sc_lo);
    ml_lo = -dmin * float(m_lo);
    dl_hi = d * float(sc_hi);
    ml_hi = -dmin * float(m_hi);
}

// Helper: load one float4 of lo (from direct FP32 lo or legacy Q8_1 lo).
static inline float4 q4_load_lo4(device const uchar* lo_ptr, bool use_f32, uint t, uint idx4) {
    if (use_f32) {
        return float4(reinterpret_cast<device const packed_float4*>(lo_ptr)[ulong(t) * 64ul + ulong(idx4)]);
    }
    const uint blk = idx4 >> 3u;
    const uint q4i = idx4 & 7u;
    device const uchar* qb = lo_ptr + (ulong(t) * 8ul + ulong(blk)) * 36ul;
    const float d = float(*reinterpret_cast<device const half*>(qb));
    const char4 q = reinterpret_cast<device const char4*>(qb + 4u)[q4i];
    return d * float4(q);
}

// Helper: accumulate one 8-element-per-quadrant (32-element total) Q6_K slice into part[0..rows-1] from TG slo4.
template <int MAXR>
static inline void q4_q6k_dot_slice8(device const q4_block_q6_K* b, uint h, uint g,
                                     threadgroup const float4 (*slo4)[64], int rows,
                                     thread float* part) {
    const uint is = g >> 1u;
    const uint l0 = g * 8u;
    const uint base4 = h * 32u + g * 2u;
    const ushort4 ql0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + l0));
    const ushort4 ql1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + 32u + l0));
    const ushort4 qh0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qh + 32u * h + l0));
    const uint ql0_a = as_type<uint>(ql0.xy), ql0_b = as_type<uint>(ql0.zw);
    const uint ql1_a = as_type<uint>(ql1.xy), ql1_b = as_type<uint>(ql1.zw);
    const uint qh0_a = as_type<uint>(qh0.xy), qh0_b = as_type<uint>(qh0.zw);
    const float d = float(b->d);
    const float sc0 = d * float(b->scales[8u * h + is + 0u]);
    const float sc2 = d * float(b->scales[8u * h + is + 2u]);
    const float sc4 = d * float(b->scales[8u * h + is + 4u]);
    const float sc6 = d * float(b->scales[8u * h + is + 6u]);

    {
        const float4 wa = float4(as_type<char4>((ql0_a & 0x0F0F0F0Fu) | ((qh0_a & 0x03030303u) << 4u)) - char4(32));
        const float4 wb = float4(as_type<char4>((ql0_b & 0x0F0F0F0Fu) | ((qh0_b & 0x03030303u) << 4u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            part[t] = fma(sc0, dot(wa, slo4[t][base4 + 0u]) + dot(wb, slo4[t][base4 + 1u]), part[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>((ql1_a & 0x0F0F0F0Fu) | ((qh0_a & 0x0C0C0C0Cu) << 2u)) - char4(32));
        const float4 wb = float4(as_type<char4>((ql1_b & 0x0F0F0F0Fu) | ((qh0_b & 0x0C0C0C0Cu) << 2u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            part[t] = fma(sc2, dot(wa, slo4[t][base4 + 8u]) + dot(wb, slo4[t][base4 + 9u]), part[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>(((ql0_a >> 4u) & 0x0F0F0F0Fu) | (qh0_a & 0x30303030u)) - char4(32));
        const float4 wb = float4(as_type<char4>(((ql0_b >> 4u) & 0x0F0F0F0Fu) | (qh0_b & 0x30303030u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            part[t] = fma(sc4, dot(wa, slo4[t][base4 + 16u]) + dot(wb, slo4[t][base4 + 17u]), part[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>(((ql1_a >> 4u) & 0x0F0F0F0Fu) | ((qh0_a & 0xC0C0C0C0u) >> 2u)) - char4(32));
        const float4 wb = float4(as_type<char4>(((ql1_b >> 4u) & 0x0F0F0F0Fu) | ((qh0_b & 0xC0C0C0C0u) >> 2u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            part[t] = fma(sc6, dot(wa, slo4[t][base4 + 24u]) + dot(wb, slo4[t][base4 + 25u]), part[t]);
        }
    }
}

// Helper: accumulate one 16-byte Q4_K slice (16 low + 16 high elements) into part[0..rows-1] from TG slo4.
template <int MAXR>
static inline void q4_q4k_dot_slice16(device const q4_block_q4_K* b, uint j, uint h,
                                      float dl_lo, float ml_lo, float dl_hi, float ml_hi,
                                      threadgroup const float4 (*slo4)[64],
                                      threadgroup const float (*slo_sum16)[16],
                                      int rows, thread float* part) {
    const uint4 qv = uint4(*reinterpret_cast<device const packed_uint4*>(b->qs + j * 32u + h * 16u));
    const uint base_lo = j * 16u + h * 4u;
    const uint base_hi = base_lo + 8u;
    const uint sidx_lo = j * 4u + h;
    const uint sidx_hi = sidx_lo + 2u;
    {
        const float4 w0 = float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu));
        const float4 w2 = float4(as_type<uchar4>(qv.z & 0x0F0F0F0Fu));
        const float4 w3 = float4(as_type<uchar4>(qv.w & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            const float sdot = dot(w0, slo4[t][base_lo + 0u]) + dot(w1, slo4[t][base_lo + 1u])
                             + dot(w2, slo4[t][base_lo + 2u]) + dot(w3, slo4[t][base_lo + 3u]);
            part[t] = fma(dl_lo, sdot, fma(ml_lo, slo_sum16[t][sidx_lo], part[t]));
        }
    }
    {
        const float4 w0 = float4(as_type<uchar4>((qv.x >> 4u) & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>((qv.y >> 4u) & 0x0F0F0F0Fu));
        const float4 w2 = float4(as_type<uchar4>((qv.z >> 4u) & 0x0F0F0F0Fu));
        const float4 w3 = float4(as_type<uchar4>((qv.w >> 4u) & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            const float sdot = dot(w0, slo4[t][base_hi + 0u]) + dot(w1, slo4[t][base_hi + 1u])
                             + dot(w2, slo4[t][base_hi + 2u]) + dot(w3, slo4[t][base_hi + 3u]);
            part[t] = fma(dl_hi, sdot, fma(ml_hi, slo_sum16[t][sidx_hi], part[t]));
        }
    }
}

// Helper: accumulate one full 32-element Q8_0 block into part[0..rows-1] from TG slo4.
template <int MAXR>
static inline void q4_q80_dot_block(device const q4_block_q8_0* b, uint blk,
                                    threadgroup const float4 (*slo4)[64], int rows,
                                    thread float* part) {
    const float dw = float(b->d);
    device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs);
    const uint base4 = blk * 8u;
    float lp[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) lp[t] = 0.0f;
#pragma clang loop unroll(full)
    for (uint h = 0u; h < 2u; ++h) {
        const ushort4 u0 = ushort4(qp[2u * h + 0u]);
        const ushort4 u1 = ushort4(qp[2u * h + 1u]);
        const float4 w0 = float4(as_type<char4>(u0.xy));
        const float4 w1 = float4(as_type<char4>(u0.zw));
        const float4 w2 = float4(as_type<char4>(u1.xy));
        const float4 w3 = float4(as_type<char4>(u1.zw));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            lp[t] += dot(w0, slo4[t][base4 + h * 4u + 0u])
                   + dot(w1, slo4[t][base4 + h * 4u + 1u])
                   + dot(w2, slo4[t][base4 + h * 4u + 2u])
                   + dot(w3, slo4[t][base4 + h * 4u + 3u]);
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (t >= rows) break;
        part[t] = fma(dw, lp[t], part[t]);
    }
}

// Fused GR up-projection + parallel 4-lane sigmoid gate + HC-4 mean + optional Q8_1 quantization.
// Grid: {n_embd / 32, 1, 1}, Threads: 256 (8 SIMD groups = 32 channels x 8 lanes/ch).
// Decouples w_up GEMV from gr_xn * sigmoid(gate): all 4 streams issue back-to-back with zero exp()/gr_xn stalls,
// then lanes lid = 0..3 evaluate all 4 streams' gr_xn * sigmoid(gate) in parallel and reduce in 2 shuffles.
template <int WTYPE, bool QUANT, int MAXR>
kernel void q4_gr_up_gate_mean_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 slo4[MAXR][64];
    threadgroup float slo_sum16[WTYPE == 12 ? MAXR : 1][16];
    threadgroup float out_blk[MAXR][32];

    const int n_embd = a.n[0];
    const int rows = a.n[3];
    const bool use_f32 = (a.n[4] != 0);
    const int c0 = int(tg) * 32;

    device const uchar* w_up = static_cast<device const uchar*>(a.p[0]);
    device const uchar* lo_ptr = static_cast<device const uchar*>(a.p[1]);
    device const float* gr_xn = static_cast<device const float*>(a.p[2]);
    device float* out = static_cast<device float*>(a.p[3]);

    // Step 1: Stage FP32 lo (1 KiB/row, or dequantized legacy Q8_1 lo) into threadgroup float4 slo4[MAXR][64].
    {
        const uint idx4 = tid & 63u;
        const uint t0 = tid >> 6u;
        for (uint t = t0; t < uint(rows); t += 4u) {
            const float4 v = q4_load_lo4(lo_ptr, use_f32, t, idx4);
            slo4[t][idx4] = v;
            if (WTYPE == 12) {
                float s16 = (v.x + v.y) + (v.z + v.w);
                s16 += simd_shuffle_xor(s16, 2u);
                s16 += simd_shuffle_xor(s16, 1u);
                if ((idx4 & 3u) == 0u) slo_sum16[t][idx4 >> 2u] = s16;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Compute all 4 streams' gate projections back-to-back, routing stream s's dot to lane lid == s.
    const uint ch = tid >> 3u;
    const uint lid = tid & 7u;
    const int col = c0 + int(ch);

    float my_gate[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) my_gate[t] = 0.0f;

    for (uint s = 0u; s < 4u; ++s) {
        const ulong r = ulong(s) * ulong(n_embd) + ulong(col);
        float part[MAXR];
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) part[t] = 0.0f;

        if (WTYPE == 14) {
            device const q4_block_q6_K* b = reinterpret_cast<device const q4_block_q6_K*>(w_up) + r;
            q4_q6k_dot_slice8<MAXR>(b, lid >> 2u, lid & 3u, slo4, rows, part);
        } else if (WTYPE == 12) {
            device const q4_block_q4_K* b = reinterpret_cast<device const q4_block_q4_K*>(w_up) + r;
            const uint j = lid >> 1u, h = lid & 1u;
            float dl_lo, ml_lo, dl_hi, ml_hi;
            q4_k4_hdr_decode(b, j, dl_lo, ml_lo, dl_hi, ml_hi);
            q4_q4k_dot_slice16<MAXR>(b, j, h, dl_lo, ml_lo, dl_hi, ml_hi, slo4, slo_sum16, rows, part);
        } else {  // WTYPE == 8 (Q8_0)
            device const q4_block_q8_0* br = reinterpret_cast<device const q4_block_q8_0*>(w_up) + r * 8ul;
            q4_q80_dot_block<MAXR>(br + lid, lid, slo4, rows, part);
        }

#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            float p = part[t];
            p += simd_shuffle_xor(p, 4u);
            p += simd_shuffle_xor(p, 2u);
            p += simd_shuffle_xor(p, 1u);
            if (lid == s) my_gate[t] = p;
        }
    }

    // Parallel 4-lane sigmoid(gate) * gr_xn + 4-stream mean across lanes lid = 0..3.
    if (lid < 4u) {
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            const float xv = gr_xn[(ulong(t) * 4ul + ulong(lid)) * ulong(n_embd) + ulong(col)];
            float v = xv * q4_sig(my_gate[t]);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (lid == 0u) out_blk[t][ch] = v * 0.25f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Write out[t, c0..c0+31] and (optionally) quantize to Q8_1 with zero atomics/fences.
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    if (int(warp) < rows) {
        const float v = out_blk[warp][lane];
        out[ulong(warp) * ulong(n_embd) + ulong(c0) + ulong(lane)] = v;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[4]) + ulong(warp) * ulong(n_embd >> 5) * 36ul;
            q8_put(q_row, c0 + int(lane), v);
        }
    }
}

#define Q4_GR_UP_INST(name, wt) \
    template [[host_name("q4_gr_up_" #name "_r1_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, false, 1>) q4_gr_up_gate_mean_kernel<wt, false, 1>; \
    template [[host_name("q4_gr_up_" #name "_r1_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, true, 1>)  q4_gr_up_gate_mean_kernel<wt, true, 1>; \
    template [[host_name("q4_gr_up_" #name "_r2_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, false, 2>) q4_gr_up_gate_mean_kernel<wt, false, 2>; \
    template [[host_name("q4_gr_up_" #name "_r2_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, true, 2>)  q4_gr_up_gate_mean_kernel<wt, true, 2>; \
    template [[host_name("q4_gr_up_" #name "_r4_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, false, 4>) q4_gr_up_gate_mean_kernel<wt, false, 4>; \
    template [[host_name("q4_gr_up_" #name "_r4_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, true, 4>)  q4_gr_up_gate_mean_kernel<wt, true, 4>; \
    template [[host_name("q4_gr_up_" #name "_r8_0")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, false, 8>) q4_gr_up_gate_mean_kernel<wt, false, 8>; \
    template [[host_name("q4_gr_up_" #name "_r8_1")]] kernel decltype(q4_gr_up_gate_mean_kernel<wt, true, 8>)  q4_gr_up_gate_mean_kernel<wt, true, 8>;
Q4_GR_UP_INST(q6_K, 14)
Q4_GR_UP_INST(q8_0, 8)
Q4_GR_UP_INST(q4_K, 12)
#undef Q4_GR_UP_INST

// ---- 8. Lock-Free, Fence-Free Fused GR Down(+Inject) GEMV + Split + SiLU(/hc) ----
// Grid: {ceil(n_out / NR), 1, 1}, Threads: 128 (4 SIMD groups split-K across hc_dim).
// Shares xn_xq loads across NR output rows per TG and writes FP32 lo & inject with ZERO atomics/fences.
// When a caller also requests Q8_1 lo_xq, q4_gr_lo_q8_kernel runs as a tiny 1-TG-per-row follow-up kernel.

template <int MAX_T>
static inline void q4_down_q8_piece_multi(device const q4_block_q8_0* w_row, ulong blk, uint half_off,
                                          device const uchar* xn_xq, ulong xn_row_bytes,
                                          int rows, thread float* acc) {
    device const q4_block_q8_0* b = w_row + blk;
    const float dw = float(b->d);
    device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(b->qs + half_off);
    const ushort4 u0 = ushort4(wp[0]);
    const ushort4 u1 = ushort4(wp[1]);
    const float4 w0 = float4(as_type<char4>(u0.xy));
    const float4 w1 = float4(as_type<char4>(u0.zw));
    const float4 w2 = float4(as_type<char4>(u1.xy));
    const float4 w3 = float4(as_type<char4>(u1.zw));
    const ulong x_blk_off = blk * 36ul;
#pragma clang loop unroll(full)
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= rows) break;
        device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + x_blk_off;
        const float dx = float(*reinterpret_cast<device const half*>(xb));
        const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + half_off));
        const float s = dot(w0, float4(as_type<char4>(xu.x)))
                      + dot(w1, float4(as_type<char4>(xu.y)))
                      + dot(w2, float4(as_type<char4>(xu.z)))
                      + dot(w3, float4(as_type<char4>(xu.w)));
        acc[t] = fma(dw * dx, s, acc[t]);
    }
}

template <int MAX_T>
static inline void q4_down_q4k_row(device const q4_block_q4_K* b, uint blk, uint j, uint h,
                                   device const uchar* xn_xq, ulong xn_row_bytes,
                                   int rows, thread float* acc) {
    float dl_lo, ml_lo, dl_hi, ml_hi;
    q4_k4_hdr_decode(b, j, dl_lo, ml_lo, dl_hi, ml_hi);
    const uint4 qv = uint4(*reinterpret_cast<device const packed_uint4*>(b->qs + j * 32u + h * 16u));
    const ulong x_off_lo = ulong(blk * 8u + j * 2u) * 36ul;
    const ulong x_off_hi = x_off_lo + 36ul;
    {
        const float4 w0 = float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu));
        const float4 w2 = float4(as_type<uchar4>(qv.z & 0x0F0F0F0Fu));
        const float4 w3 = float4(as_type<uchar4>(qv.w & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + x_off_lo;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint4 xu = uint4(reinterpret_cast<device const packed_uint4*>(xb + 4u)[h]);
            const float4 x0 = float4(as_type<char4>(xu.x)), x1 = float4(as_type<char4>(xu.y));
            const float4 x2 = float4(as_type<char4>(xu.z)), x3 = float4(as_type<char4>(xu.w));
            const float xsum = dot((x0 + x1) + (x2 + x3), float4(1.0f));
            const float sdot = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
            acc[t] = fma(dx, fma(dl_lo, sdot, ml_lo * xsum), acc[t]);
        }
    }
    {
        const float4 w0 = float4(as_type<uchar4>((qv.x >> 4u) & 0x0F0F0F0Fu));
        const float4 w1 = float4(as_type<uchar4>((qv.y >> 4u) & 0x0F0F0F0Fu));
        const float4 w2 = float4(as_type<uchar4>((qv.z >> 4u) & 0x0F0F0F0Fu));
        const float4 w3 = float4(as_type<uchar4>((qv.w >> 4u) & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + x_off_hi;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint4 xu = uint4(reinterpret_cast<device const packed_uint4*>(xb + 4u)[h]);
            const float4 x0 = float4(as_type<char4>(xu.x)), x1 = float4(as_type<char4>(xu.y));
            const float4 x2 = float4(as_type<char4>(xu.z)), x3 = float4(as_type<char4>(xu.w));
            const float xsum = dot((x0 + x1) + (x2 + x3), float4(1.0f));
            const float sdot = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
            acc[t] = fma(dx, fma(dl_hi, sdot, ml_hi * xsum), acc[t]);
        }
    }
}

template <int MAX_T>
static inline void q4_down_q6k_row(device const q4_block_q6_K* b, uint blk, uint h, uint g,
                                   device const uchar* xn_xq, ulong xn_row_bytes,
                                   int rows, thread float* acc) {
    const uint is = g >> 1u;
    const uint l0 = g * 8u;
    const ushort4 ql0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + l0));
    const ushort4 ql1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + 32u + l0));
    const ushort4 qh0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qh + 32u * h + l0));
    const uint ql0_a = as_type<uint>(ql0.xy), ql0_b = as_type<uint>(ql0.zw);
    const uint ql1_a = as_type<uint>(ql1.xy), ql1_b = as_type<uint>(ql1.zw);
    const uint qh0_a = as_type<uint>(qh0.xy), qh0_b = as_type<uint>(qh0.zw);
    const float d = float(b->d);
    const float sc0 = d * float(b->scales[8u * h + is + 0u]);
    const float sc2 = d * float(b->scales[8u * h + is + 2u]);
    const float sc4 = d * float(b->scales[8u * h + is + 4u]);
    const float sc6 = d * float(b->scales[8u * h + is + 6u]);
    const ulong xb_base = ulong(blk * 8u + h * 4u) * 36ul;

    {
        const float4 wa = float4(as_type<char4>((ql0_a & 0x0F0F0F0Fu) | ((qh0_a & 0x03030303u) << 4u)) - char4(32));
        const float4 wb = float4(as_type<char4>((ql0_b & 0x0F0F0F0Fu) | ((qh0_b & 0x03030303u) << 4u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + xb_base + 0ul;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint2 xu = uint2(*reinterpret_cast<device const packed_uint2*>(xb + 4u + l0));
            acc[t] = fma(sc0 * dx, dot(wa, float4(as_type<char4>(xu.x))) + dot(wb, float4(as_type<char4>(xu.y))), acc[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>((ql1_a & 0x0F0F0F0Fu) | ((qh0_a & 0x0C0C0C0Cu) << 2u)) - char4(32));
        const float4 wb = float4(as_type<char4>((ql1_b & 0x0F0F0F0Fu) | ((qh0_b & 0x0C0C0C0Cu) << 2u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + xb_base + 36ul;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint2 xu = uint2(*reinterpret_cast<device const packed_uint2*>(xb + 4u + l0));
            acc[t] = fma(sc2 * dx, dot(wa, float4(as_type<char4>(xu.x))) + dot(wb, float4(as_type<char4>(xu.y))), acc[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>(((ql0_a >> 4u) & 0x0F0F0F0Fu) | (qh0_a & 0x30303030u)) - char4(32));
        const float4 wb = float4(as_type<char4>(((ql0_b >> 4u) & 0x0F0F0F0Fu) | (qh0_b & 0x30303030u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + xb_base + 72ul;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint2 xu = uint2(*reinterpret_cast<device const packed_uint2*>(xb + 4u + l0));
            acc[t] = fma(sc4 * dx, dot(wa, float4(as_type<char4>(xu.x))) + dot(wb, float4(as_type<char4>(xu.y))), acc[t]);
        }
    }
    {
        const float4 wa = float4(as_type<char4>(((ql1_a >> 4u) & 0x0F0F0F0Fu) | ((qh0_a & 0xC0C0C0C0u) >> 2u)) - char4(32));
        const float4 wb = float4(as_type<char4>(((ql1_b >> 4u) & 0x0F0F0F0Fu) | ((qh0_b & 0xC0C0C0C0u) >> 2u)) - char4(32));
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            device const uchar* xb = xn_xq + ulong(t) * xn_row_bytes + xb_base + 108ul;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint2 xu = uint2(*reinterpret_cast<device const packed_uint2*>(xb + 4u + l0));
            acc[t] = fma(sc6 * dx, dot(wa, float4(as_type<char4>(xu.x))) + dot(wb, float4(as_type<char4>(xu.y))), acc[t]);
        }
    }
}

template <int WTYPE, int MAX_T, int NR>
kernel void q4_gr_down_silu_kernel(constant Q4Args& a [[buffer(0)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const int hc_dim = a.n[0];
    const int hc_lr = a.n[1];
    const int hc = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    const uint o0 = tg * uint(NR);
    const int nr = min(NR, n_out - int(o0));

    device const uchar* w = static_cast<device const uchar*>(a.p[0]);
    device const uchar* xn_xq = static_cast<device const uchar*>(a.p[1]);
    device float* lo = static_cast<device float*>(a.p[2]);
    device float* inject = static_cast<device float*>(a.p[4]);
    const ulong per = (WTYPE == 8) ? ulong(hc_dim >> 5) : ulong(hc_dim >> 8);
    const ulong xn_row_bytes = ulong(hc_dim >> 5) * 36ul;

    float acc[NR][MAX_T];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) acc[r][t] = 0.0f;
    }

    if (WTYPE == 8) {
        // Contiguous 16-element stride across 128 threads (544-byte dense SIMD wave, zero cache-line skipping).
        device const q4_block_q8_0* w_q8 = reinterpret_cast<device const q4_block_q8_0*>(w) + ulong(o0) * per;
        if (MAX_T == 1) {
            for (int start = int(tid) * 16; start < hc_dim; start += 128 * 16) {
                const ulong blk = ulong(start >> 5);
                const uint half_off = uint(start & 16);
                device const uchar* xb = xn_xq + blk * 36ul;
                const float dx = float(*reinterpret_cast<device const half*>(xb));
                const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + half_off));
                const float4 x0 = float4(as_type<char4>(xu.x));
                const float4 x1 = float4(as_type<char4>(xu.y));
                const float4 x2 = float4(as_type<char4>(xu.z));
                const float4 x3 = float4(as_type<char4>(xu.w));
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    device const q4_block_q8_0* br = w_q8 + ulong(r) * per + blk;
                    device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(br->qs + half_off);
                    const ushort4 u0 = ushort4(wp[0]);
                    const ushort4 u1 = ushort4(wp[1]);
                    const float s = dot(float4(as_type<char4>(u0.xy)), x0)
                                  + dot(float4(as_type<char4>(u0.zw)), x1)
                                  + dot(float4(as_type<char4>(u1.xy)), x2)
                                  + dot(float4(as_type<char4>(u1.zw)), x3);
                    acc[r][0] = fma(float(br->d) * dx, s, acc[r][0]);
                }
            }
        } else if (MAX_T == 2) {
            for (int start = int(tid) * 16; start < hc_dim; start += 128 * 16) {
                const ulong blk = ulong(start >> 5);
                const uint half_off = uint(start & 16);
                device const uchar* xb0 = xn_xq + blk * 36ul;
                const float dx0 = float(*reinterpret_cast<device const half*>(xb0));
                const uint4 xu0 = uint4(*reinterpret_cast<device const packed_uint4*>(xb0 + 4u + half_off));
                const float4 x00 = float4(as_type<char4>(xu0.x)), x01 = float4(as_type<char4>(xu0.y));
                const float4 x02 = float4(as_type<char4>(xu0.z)), x03 = float4(as_type<char4>(xu0.w));
                device const uchar* xb1 = xb0 + xn_row_bytes;
                const float dx1 = float(*reinterpret_cast<device const half*>(xb1));
                const uint4 xu1 = uint4(*reinterpret_cast<device const packed_uint4*>(xb1 + 4u + half_off));
                const float4 x10 = float4(as_type<char4>(xu1.x)), x11 = float4(as_type<char4>(xu1.y));
                const float4 x12 = float4(as_type<char4>(xu1.z)), x13 = float4(as_type<char4>(xu1.w));
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    device const q4_block_q8_0* br = w_q8 + ulong(r) * per + blk;
                    device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(br->qs + half_off);
                    const ushort4 u0 = ushort4(wp[0]);
                    const ushort4 u1 = ushort4(wp[1]);
                    const float4 w0 = float4(as_type<char4>(u0.xy));
                    const float4 w1 = float4(as_type<char4>(u0.zw));
                    const float4 w2 = float4(as_type<char4>(u1.xy));
                    const float4 w3 = float4(as_type<char4>(u1.zw));
                    const float dw = float(br->d);
                    acc[r][0] = fma(dw * dx0, dot(w0, x00) + dot(w1, x01) + dot(w2, x02) + dot(w3, x03), acc[r][0]);
                    acc[r][1] = fma(dw * dx1, dot(w0, x10) + dot(w1, x11) + dot(w2, x12) + dot(w3, x13), acc[r][1]);
                }
            }
        } else {
            for (int start = int(tid) * 16; start < hc_dim; start += 128 * 16) {
                const ulong blk = ulong(start >> 5);
                const uint half_off = uint(start & 16);
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    q4_down_q8_piece_multi<MAX_T>(w_q8 + ulong(r) * per, blk, half_off, xn_xq, xn_row_bytes, rows, acc[r]);
                }
            }
        }
    } else if (WTYPE == 12) {
        const uint nchunks = uint(hc_dim >> 5); // 8 chunks per 256-elem block
        device const q4_block_q4_K* w_q4k = reinterpret_cast<device const q4_block_q4_K*>(w) + ulong(o0) * per;
        if (MAX_T == 1) {
            for (uint p = tid; p < nchunks; p += 128u) {
                const uint blk = p >> 3u;
                const uint j = (p >> 1u) & 3u;
                const uint h = p & 1u;
                const ulong x_off_lo = ulong(blk * 8u + j * 2u) * 36ul;
                device const uchar* xbl = xn_xq + x_off_lo;
                const float dxl = float(*reinterpret_cast<device const half*>(xbl));
                const uint4 xul = uint4(reinterpret_cast<device const packed_uint4*>(xbl + 4u)[h]);
                const float4 xl0 = float4(as_type<char4>(xul.x)), xl1 = float4(as_type<char4>(xul.y));
                const float4 xl2 = float4(as_type<char4>(xul.z)), xl3 = float4(as_type<char4>(xul.w));
                const float xsum_l = dot((xl0 + xl1) + (xl2 + xl3), float4(1.0f));

                device const uchar* xbh = xbl + 36ul;
                const float dxh = float(*reinterpret_cast<device const half*>(xbh));
                const uint4 xuh = uint4(reinterpret_cast<device const packed_uint4*>(xbh + 4u)[h]);
                const float4 xh0 = float4(as_type<char4>(xuh.x)), xh1 = float4(as_type<char4>(xuh.y));
                const float4 xh2 = float4(as_type<char4>(xuh.z)), xh3 = float4(as_type<char4>(xuh.w));
                const float xsum_h = dot((xh0 + xh1) + (xh2 + xh3), float4(1.0f));

#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    device const q4_block_q4_K* br = w_q4k + ulong(r) * per + ulong(blk);
                    float dl_l, ml_l, dl_h, ml_h;
                    q4_k4_hdr_decode(br, j, dl_l, ml_l, dl_h, ml_h);
                    const uint4 qv = uint4(*reinterpret_cast<device const packed_uint4*>(br->qs + j * 32u + h * 16u));
                    const float sdot_l = dot(float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu)), xl0)
                                       + dot(float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu)), xl1)
                                       + dot(float4(as_type<uchar4>(qv.z & 0x0F0F0F0Fu)), xl2)
                                       + dot(float4(as_type<uchar4>(qv.w & 0x0F0F0F0Fu)), xl3);
                    const float sdot_h = dot(float4(as_type<uchar4>((qv.x >> 4u) & 0x0F0F0F0Fu)), xh0)
                                       + dot(float4(as_type<uchar4>((qv.y >> 4u) & 0x0F0F0F0Fu)), xh1)
                                       + dot(float4(as_type<uchar4>((qv.z >> 4u) & 0x0F0F0F0Fu)), xh2)
                                       + dot(float4(as_type<uchar4>((qv.w >> 4u) & 0x0F0F0F0Fu)), xh3);
                    acc[r][0] = fma(dxl, fma(dl_l, sdot_l, ml_l * xsum_l),
                                fma(dxh, fma(dl_h, sdot_h, ml_h * xsum_h), acc[r][0]));
                }
            }
        } else {
            for (uint p = tid; p < nchunks; p += 128u) {
                const uint blk = p >> 3u;
                const uint j = (p >> 1u) & 3u;
                const uint h = p & 1u;
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    q4_down_q4k_row<MAX_T>(w_q4k + ulong(r) * per + ulong(blk), blk, j, h, xn_xq, xn_row_bytes, rows, acc[r]);
                }
            }
        }
    } else {  // WTYPE == 14 (Q6_K)
        const uint nchunks = uint(hc_dim >> 5); // 8 chunks per 256-elem block
        device const q4_block_q6_K* w_q6k = reinterpret_cast<device const q4_block_q6_K*>(w) + ulong(o0) * per;
        if (MAX_T == 1) {
            for (uint p = tid; p < nchunks; p += 128u) {
                const uint blk = p >> 3u;
                const uint sub = p & 7u;
                const uint h = sub >> 2u;
                const uint g = sub & 3u;
                const uint is = g >> 1u;
                const uint l0 = g * 8u;
                const ulong xb_base = ulong(blk * 8u + h * 4u) * 36ul;

                device const uchar* xb0 = xn_xq + xb_base;
                const float dx0 = float(*reinterpret_cast<device const half*>(xb0));
                const uint2 xu0 = uint2(*reinterpret_cast<device const packed_uint2*>(xb0 + 4u + l0));
                device const uchar* xb1 = xb0 + 36ul;
                const float dx1 = float(*reinterpret_cast<device const half*>(xb1));
                const uint2 xu1 = uint2(*reinterpret_cast<device const packed_uint2*>(xb1 + 4u + l0));
                device const uchar* xb2 = xb0 + 72ul;
                const float dx2 = float(*reinterpret_cast<device const half*>(xb2));
                const uint2 xu2 = uint2(*reinterpret_cast<device const packed_uint2*>(xb2 + 4u + l0));
                device const uchar* xb3 = xb0 + 108ul;
                const float dx3 = float(*reinterpret_cast<device const half*>(xb3));
                const uint2 xu3 = uint2(*reinterpret_cast<device const packed_uint2*>(xb3 + 4u + l0));

#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    device const q4_block_q6_K* br = w_q6k + ulong(r) * per + ulong(blk);
                    const ushort4 ql0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->ql + 64u * h + l0));
                    const ushort4 ql1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->ql + 64u * h + 32u + l0));
                    const ushort4 qh0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->qh + 32u * h + l0));
                    const uint ql0_a = as_type<uint>(ql0.xy), ql0_b = as_type<uint>(ql0.zw);
                    const uint ql1_a = as_type<uint>(ql1.xy), ql1_b = as_type<uint>(ql1.zw);
                    const uint qh0_a = as_type<uint>(qh0.xy), qh0_b = as_type<uint>(qh0.zw);
                    const float d = float(br->d);
                    float psum = 0.0f;
                    psum = fma(d * float(br->scales[8u * h + is + 0u]) * dx0,
                               dot(float4(as_type<char4>((ql0_a & 0x0F0F0F0Fu) | ((qh0_a & 0x03030303u) << 4u)) - char4(32)), float4(as_type<char4>(xu0.x)))
                             + dot(float4(as_type<char4>((ql0_b & 0x0F0F0F0Fu) | ((qh0_b & 0x03030303u) << 4u)) - char4(32)), float4(as_type<char4>(xu0.y))), psum);
                    psum = fma(d * float(br->scales[8u * h + is + 2u]) * dx1,
                               dot(float4(as_type<char4>((ql1_a & 0x0F0F0F0Fu) | ((qh0_a & 0x0C0C0C0Cu) << 2u)) - char4(32)), float4(as_type<char4>(xu1.x)))
                             + dot(float4(as_type<char4>((ql1_b & 0x0F0F0F0Fu) | ((qh0_b & 0x0C0C0C0Cu) << 2u)) - char4(32)), float4(as_type<char4>(xu1.y))), psum);
                    psum = fma(d * float(br->scales[8u * h + is + 4u]) * dx2,
                               dot(float4(as_type<char4>(((ql0_a >> 4u) & 0x0F0F0F0Fu) | (qh0_a & 0x30303030u)) - char4(32)), float4(as_type<char4>(xu2.x)))
                             + dot(float4(as_type<char4>(((ql0_b >> 4u) & 0x0F0F0F0Fu) | (qh0_b & 0x30303030u)) - char4(32)), float4(as_type<char4>(xu2.y))), psum);
                    psum = fma(d * float(br->scales[8u * h + is + 6u]) * dx3,
                               dot(float4(as_type<char4>(((ql1_a >> 4u) & 0x0F0F0F0Fu) | ((qh0_a & 0xC0C0C0C0u) >> 2u)) - char4(32)), float4(as_type<char4>(xu3.x)))
                             + dot(float4(as_type<char4>(((ql1_b >> 4u) & 0x0F0F0F0Fu) | ((qh0_b & 0xC0C0C0C0u) >> 2u)) - char4(32)), float4(as_type<char4>(xu3.y))), psum);
                    acc[r][0] += psum;
                }
            }
        } else if (MAX_T == 2) {
            for (uint p = tid; p < nchunks; p += 128u) {
                const uint blk = p >> 3u;
                const uint sub = p & 7u;
                const uint h = sub >> 2u;
                const uint g = sub & 3u;
                const uint is = g >> 1u;
                const uint l0 = g * 8u;
                const ulong xb_base = ulong(blk * 8u + h * 4u) * 36ul;

                device const uchar* xb0 = xn_xq + xb_base;
                const float dx0_0 = float(*reinterpret_cast<device const half*>(xb0));
                const uint2 xu0_0 = uint2(*reinterpret_cast<device const packed_uint2*>(xb0 + 4u + l0));
                const float dx1_0 = float(*reinterpret_cast<device const half*>(xb0 + 36ul));
                const uint2 xu1_0 = uint2(*reinterpret_cast<device const packed_uint2*>(xb0 + 40u + l0));
                const float dx2_0 = float(*reinterpret_cast<device const half*>(xb0 + 72ul));
                const uint2 xu2_0 = uint2(*reinterpret_cast<device const packed_uint2*>(xb0 + 76u + l0));
                const float dx3_0 = float(*reinterpret_cast<device const half*>(xb0 + 108ul));
                const uint2 xu3_0 = uint2(*reinterpret_cast<device const packed_uint2*>(xb0 + 112u + l0));

                device const uchar* xb1 = xb0 + xn_row_bytes;
                const float dx0_1 = float(*reinterpret_cast<device const half*>(xb1));
                const uint2 xu0_1 = uint2(*reinterpret_cast<device const packed_uint2*>(xb1 + 4u + l0));
                const float dx1_1 = float(*reinterpret_cast<device const half*>(xb1 + 36ul));
                const uint2 xu1_1 = uint2(*reinterpret_cast<device const packed_uint2*>(xb1 + 40u + l0));
                const float dx2_1 = float(*reinterpret_cast<device const half*>(xb1 + 72ul));
                const uint2 xu2_1 = uint2(*reinterpret_cast<device const packed_uint2*>(xb1 + 76u + l0));
                const float dx3_1 = float(*reinterpret_cast<device const half*>(xb1 + 108ul));
                const uint2 xu3_1 = uint2(*reinterpret_cast<device const packed_uint2*>(xb1 + 112u + l0));

#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    device const q4_block_q6_K* br = w_q6k + ulong(r) * per + ulong(blk);
                    const ushort4 ql0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->ql + 64u * h + l0));
                    const ushort4 ql1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->ql + 64u * h + 32u + l0));
                    const ushort4 qh0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(br->qh + 32u * h + l0));
                    const uint ql0_a = as_type<uint>(ql0.xy), ql0_b = as_type<uint>(ql0.zw);
                    const uint ql1_a = as_type<uint>(ql1.xy), ql1_b = as_type<uint>(ql1.zw);
                    const uint qh0_a = as_type<uint>(qh0.xy), qh0_b = as_type<uint>(qh0.zw);
                    const float d = float(br->d);
                    {
                        const float sc = d * float(br->scales[8u * h + is + 0u]);
                        const float4 wa = float4(as_type<char4>((ql0_a & 0x0F0F0F0Fu) | ((qh0_a & 0x03030303u) << 4u)) - char4(32));
                        const float4 wb = float4(as_type<char4>((ql0_b & 0x0F0F0F0Fu) | ((qh0_b & 0x03030303u) << 4u)) - char4(32));
                        acc[r][0] = fma(sc * dx0_0, dot(wa, float4(as_type<char4>(xu0_0.x))) + dot(wb, float4(as_type<char4>(xu0_0.y))), acc[r][0]);
                        acc[r][1] = fma(sc * dx0_1, dot(wa, float4(as_type<char4>(xu0_1.x))) + dot(wb, float4(as_type<char4>(xu0_1.y))), acc[r][1]);
                    }
                    {
                        const float sc = d * float(br->scales[8u * h + is + 2u]);
                        const float4 wa = float4(as_type<char4>((ql1_a & 0x0F0F0F0Fu) | ((qh0_a & 0x0C0C0C0Cu) << 2u)) - char4(32));
                        const float4 wb = float4(as_type<char4>((ql1_b & 0x0F0F0F0Fu) | ((qh0_b & 0x0C0C0C0Cu) << 2u)) - char4(32));
                        acc[r][0] = fma(sc * dx1_0, dot(wa, float4(as_type<char4>(xu1_0.x))) + dot(wb, float4(as_type<char4>(xu1_0.y))), acc[r][0]);
                        acc[r][1] = fma(sc * dx1_1, dot(wa, float4(as_type<char4>(xu1_1.x))) + dot(wb, float4(as_type<char4>(xu1_1.y))), acc[r][1]);
                    }
                    {
                        const float sc = d * float(br->scales[8u * h + is + 4u]);
                        const float4 wa = float4(as_type<char4>(((ql0_a >> 4u) & 0x0F0F0F0Fu) | (qh0_a & 0x30303030u)) - char4(32));
                        const float4 wb = float4(as_type<char4>(((ql0_b >> 4u) & 0x0F0F0F0Fu) | (qh0_b & 0x30303030u)) - char4(32));
                        acc[r][0] = fma(sc * dx2_0, dot(wa, float4(as_type<char4>(xu2_0.x))) + dot(wb, float4(as_type<char4>(xu2_0.y))), acc[r][0]);
                        acc[r][1] = fma(sc * dx2_1, dot(wa, float4(as_type<char4>(xu2_1.x))) + dot(wb, float4(as_type<char4>(xu2_1.y))), acc[r][1]);
                    }
                    {
                        const float sc = d * float(br->scales[8u * h + is + 6u]);
                        const float4 wa = float4(as_type<char4>(((ql1_a >> 4u) & 0x0F0F0F0Fu) | ((qh0_a & 0xC0C0C0C0u) >> 2u)) - char4(32));
                        const float4 wb = float4(as_type<char4>(((ql1_b >> 4u) & 0x0F0F0F0Fu) | ((qh0_b & 0xC0C0C0C0u) >> 2u)) - char4(32));
                        acc[r][0] = fma(sc * dx3_0, dot(wa, float4(as_type<char4>(xu3_0.x))) + dot(wb, float4(as_type<char4>(xu3_0.y))), acc[r][0]);
                        acc[r][1] = fma(sc * dx3_1, dot(wa, float4(as_type<char4>(xu3_1.x))) + dot(wb, float4(as_type<char4>(xu3_1.y))), acc[r][1]);
                    }
                }
            }
        } else {
            for (uint p = tid; p < nchunks; p += 128u) {
                const uint blk = p >> 3u;
                const uint sub = p & 7u;
                const uint h = sub >> 2u;
                const uint g = sub & 3u;
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (r >= nr) break;
                    q4_down_q6k_row<MAX_T>(w_q6k + ulong(r) * per + ulong(blk), blk, h, g, xn_xq, xn_row_bytes, rows, acc[r]);
                }
            }
        }
    }

    threadgroup float s_red[NR][MAX_T][4];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        if (r >= nr) break;
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= rows) break;
            const float ws = simd_sum(acc[r][t]);
            if (lane == 0u) s_red[r][t][warp] = ws;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(rows)) {
        const float inv_hc = 1.0f / float(hc);
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            if (r >= nr) break;
            const uint o = o0 + uint(r);
            const float sum = (s_red[r][tid][0] + s_red[r][tid][1]) + (s_red[r][tid][2] + s_red[r][tid][3]);
            if (o < uint(hc_lr)) {
                const float v = sum * inv_hc;
                lo[ulong(tid) * ulong(hc_lr) + ulong(o)] = v * q4_sig(v);
            } else if (inject != nullptr) {
                inject[ulong(tid) * ulong(hc) + ulong(o - uint(hc_lr))] = sum;
            }
        }
    }
}

// Tiny lock-free, fence-free follow-up kernel to quantize FP32 lo [rows, hc_lr] to Q8_1 when a caller requests lo_xq != nullptr.
// Grid: {rows, 1, 1}, Threads: 256 (8 SIMD groups calling q8_put directly).
kernel void q4_gr_lo_q8_kernel(constant Q4Args& a [[buffer(0)]],
                               uint t [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const int hc_lr = a.n[1];
    device const float* lo = static_cast<device const float*>(a.p[2]) + ulong(t) * ulong(hc_lr);
    device uchar* lo_xq = static_cast<device uchar*>(a.p[3]) + ulong(t) * ulong(hc_lr >> 5) * 36ul;
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + int(tid);
        if (k < hc_lr) {
            q8_put(lo_xq, k, lo[k]);
        }
    }
}

#define Q4_GR_DOWN_INST(name, wt) \
    template [[host_name("q4_gr_down_" #name "_r1")]] kernel decltype(q4_gr_down_silu_kernel<wt, 1, 2>) q4_gr_down_silu_kernel<wt, 1, 2>; \
    template [[host_name("q4_gr_down_" #name "_r2")]] kernel decltype(q4_gr_down_silu_kernel<wt, 2, 2>) q4_gr_down_silu_kernel<wt, 2, 2>; \
    template [[host_name("q4_gr_down_" #name "_r4")]] kernel decltype(q4_gr_down_silu_kernel<wt, 4, 2>) q4_gr_down_silu_kernel<wt, 4, 2>; \
    template [[host_name("q4_gr_down_" #name "_r8")]] kernel decltype(q4_gr_down_silu_kernel<wt, 8, 2>) q4_gr_down_silu_kernel<wt, 8, 2>;
Q4_GR_DOWN_INST(q8_0, 8)
Q4_GR_DOWN_INST(q4_K, 12)
Q4_GR_DOWN_INST(q6_K, 14)
#undef Q4_GR_DOWN_INST

// ---- 9. Fused Attention Output Sigmoid Gate + Q8_1 Quantization ----
// Mirrors q4_mul_sigmoid_q8_1_kernel in engine/src/poly/qwen4.cu.
// Grid: {ceil(n_head * head_dim / 256), rows, 1}, Threads: 256.

kernel void q4_mul_sigmoid_q8_1_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const int head_dim = a.n[0];
    const int n_head = a.n[1];
    const int d_inner = n_head * head_dim;
    const int idx = int(group.x * 256u + tid);
    if (idx >= d_inner) return;
    const int t = int(group.y);
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    device const float* att = static_cast<device const float*>(a.p[0]);
    device const float* qg = static_cast<device const float*>(a.p[1]);
    device uchar* q8 = static_cast<device uchar*>(a.p[2]);
    const ulong att_i = ulong(t) * ulong(d_inner) + ulong(idx);
    const ulong g_i = (ulong(t) * ulong(n_head) + ulong(h)) * ulong(2 * head_dim) + ulong(head_dim + d);
    const float y = att[att_i] / (1.0f + exp(-qg[g_i]));
    q8_put(q8 + ulong(t) * ulong(d_inner >> 5) * 36ul, idx, y);
}

// ---- 10. Opt-in Fully Fused 2-Kernel HC/GR Read (STRATA_METAL_GR_FUSED=1) ----
// Eliminates standalone q4_gr_norm_quant / q4_gr_write_norm_quant launches and gr_xn_ / q8_ round-trips.
// Kernel 1 (q4_gr_fused_down_<wtype>): 256 threads (8 SIMD groups) per (row_group, stream c).
//   Phase 1 stages RMS-normalized xn[t, c, 0..n_embd-1] into dynamic threadgroup half4 memory ONCE per 32 rows
//   (computing r_eff on the fly read-only on r_io and writing deterministic sum-of-squares ssg_buf[t * 4 + c] on tg.x == 0).
//   Phase 2 assigns 1 SIMD group per output row (4 sequential rows/warp = 32 rows/TG, zero NR register arrays),
//   accumulating per-stream dots directly from threadgroup SRAM into part_buf[((t * n_out + row) * 4) + c].
// Kernel 2 (q4_gr_fused_up_<wtype>): computes rs[t, c] = rsqrt(ssg / n_embd + eps), reduces part_buf across 4 streams ->
//   lo[t, 0..255] in threadgroup memory (and writes out_inj once on tg == 0), runs w_up GEMV across all 4 streams,
//   updates r_io once in place if apply, computes gated stream mean -> out_mixed, and fuses optional Q8_1 quantization.

template <int MAXR>
static inline void q4_bf16_dot_block32(device const ushort* row_p, uint blk,
                                       threadgroup const float4 (*slo4)[64], int rows,
                                       thread float* part) {
    device const packed_ushort4* wp = reinterpret_cast<device const packed_ushort4*>(row_p + blk * 32u);
    const uint base4 = blk * 8u;
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        const ushort4 u = ushort4(wp[k]);
        const float4 w = as_type<float4>(uint4(u) << 16u);
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (MAXR > 2 && t >= rows) break;
            part[t] += dot(w, slo4[t][base4 + k]);
        }
    }
}

template <int MAXR>
static inline void q4_f16_dot_block32(device const half* row_p, uint blk,
                                      threadgroup const float4 (*slo4)[64], int rows,
                                      thread float* part) {
    device const packed_half4* wp = reinterpret_cast<device const packed_half4*>(row_p + blk * 32u);
    const uint base4 = blk * 8u;
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        const float4 w = float4(wp[k]);
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (MAXR > 2 && t >= rows) break;
            part[t] += dot(w, slo4[t][base4 + k]);
        }
    }
}

// Kernel 1: TG-staged stream RMSNorm + 1-warp-per-row down(+inject) partial dots + deterministic ssg_buf on tg.x == 0.
// Grid: {ceil(n_rows_this / (4 * ROWS_PER_WARP)), 4, 1}, Threads: 128 (4 SIMD groups, 8 outputs/TG -> 132 TGs for 260 rows).
// Dynamic threadgroup(0): rows * n_embd * sizeof(half) bytes.
template <int WTYPE, int MAX_T, bool APPLY, int ROWS_PER_WARP, bool COMBINE = false>
kernel void q4_gr_fused_down_kernel(constant Q4Args& a [[buffer(0)]],
                                    threadgroup half4* s_xn4 [[threadgroup(0)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[4];

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const int row_base = a.n[5];
    const int n_rows_this = a.n[6];
    const bool do_ss = (a.n[7] != 0) && (tg.x == 0u);
    const float eps = a.f[0];

    const uint c = tg.y;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong hc_dim = ulong(n_embd) * 4ul;

    device const uchar* w_down = static_cast<device const uchar*>(a.p[0]);
    device const uchar* w_inj = static_cast<device const uchar*>(a.p[1]);
    device const float* r_base = static_cast<device const float*>(a.p[2]) + ulong(c) * ulong(n_embd);
    device const float* bo_base = (APPLY && !COMBINE) ? static_cast<device const float*>(a.p[3]) : nullptr;
    device float* fo_out_base = COMBINE ? static_cast<device float*>(a.p[3]) : nullptr;
    device const float* prev_inj = APPLY ? static_cast<device const float*>(a.p[4]) : nullptr;
    device const float* wn_c = static_cast<device const float*>(a.p[5]) + ulong(c) * ulong(n_embd);
    device float* part_buf = static_cast<device float*>(a.p[6]);
    device float* ssg_buf = static_cast<device float*>(a.p[7]);
    device const float* mc_sh_base = COMBINE ? static_cast<device const float*>(a.p[8]) : nullptr;
    device const float* mc_sg = COMBINE ? static_cast<device const float*>(a.p[9]) : nullptr;
    device const float* mc_d_base = COMBINE ? static_cast<device const float*>(a.p[10]) : nullptr;
    device const float* mc_w_base = COMBINE ? static_cast<device const float*>(a.p[11]) : nullptr;
    const int mc_used = COMBINE ? a.n[8] : 0;
    const bool write_fo = COMBINE && do_ss && (c == 0u);

    // Phase 1: Vectorized float4 RMSNorm of stream c into threadgroup half4 s_xn4[t * n4 + i4].
#pragma clang loop unroll(full)
    for (int t = 0; t < MAX_T; ++t) {
        if (MAX_T > 2 && t >= rows) break;
        device const float* r_row = r_base + ulong(t) * hc_dim;
        device const float* bo_row = (APPLY && !COMBINE) ? (bo_base + ulong(t) * ulong(n_embd)) : nullptr;
        device float* fo_out_row = COMBINE ? (fo_out_base + ulong(t) * ulong(n_embd)) : nullptr;
        device const float* sh_row = COMBINE ? (mc_sh_base + ulong(t) * ulong(n_embd)) : nullptr;
        device const float* d_row = COMBINE ? (mc_d_base + ulong(t) * ulong(mc_used) * ulong(n_embd)) : nullptr;
        device const float* w_row_mc = COMBINE ? (mc_w_base + ulong(t) * ulong(mc_used)) : nullptr;
        const float sh_g = COMBINE ? q4_sig(mc_sg[t]) : 0.0f;
        const float gwt = APPLY ? (2.0f * q4_sig(prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f)) : 0.0f;
        threadgroup half4* dst4 = s_xn4 + ulong(t) * ulong(n4);

        float ss = 0.0f;
        if (n4 <= 512u) {
            float4 cached[4];
            uint k = 0u;
            for (uint i4 = tid; i4 < n4; i4 += 128u, ++k) {
                float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
                if (APPLY) {
                    float4 b;
                    if (COMBINE) {
                        b = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u)) * sh_g;
                        float4 s4 = float4(0.0f);
                        for (int ek = 0; ek < mc_used; ++ek) {
                            const float4 dk = float4(*reinterpret_cast<device const packed_float4*>(
                                d_row + ulong(ek) * ulong(n_embd) + i4 * 4u));
                            s4 = fma(dk, w_row_mc[ek], s4);
                        }
                        b += s4;
                        if (write_fo) *reinterpret_cast<device packed_float4*>(fo_out_row + i4 * 4u) = packed_float4(b);
                    } else {
                        b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                    }
                    v = fma(b, gwt, v);
                }
                cached[k] = v;
                ss += dot(v, v);
            }
            const float total_ss = block_sum_128(ss, s_part, tid);
            if (do_ss && tid == 0u) ssg_buf[ulong(t) * 4ul + ulong(c)] = total_ss;
            const float rs = rsqrt(total_ss / float(n_embd) + eps);
            k = 0u;
            for (uint i4 = tid; i4 < n4; i4 += 128u, ++k) {
                const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
                dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-kHalfMax), float4(kHalfMax)));
            }
        } else {
            for (uint i4 = tid; i4 < n4; i4 += 128u) {
                float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
                if (APPLY) {
                    float4 b;
                    if (COMBINE) {
                        b = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u)) * sh_g;
                        float4 s4 = float4(0.0f);
                        for (int ek = 0; ek < mc_used; ++ek) {
                            const float4 dk = float4(*reinterpret_cast<device const packed_float4*>(
                                d_row + ulong(ek) * ulong(n_embd) + i4 * 4u));
                            s4 = fma(dk, w_row_mc[ek], s4);
                        }
                        b += s4;
                        if (write_fo) *reinterpret_cast<device packed_float4*>(fo_out_row + i4 * 4u) = packed_float4(b);
                    } else {
                        b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                    }
                    v = fma(b, gwt, v);
                }
                ss += dot(v, v);
            }
            const float total_ss = block_sum_128(ss, s_part, tid);
            if (do_ss && tid == 0u) ssg_buf[ulong(t) * 4ul + ulong(c)] = total_ss;
            const float rs = rsqrt(total_ss / float(n_embd) + eps);
            for (uint i4 = tid; i4 < n4; i4 += 128u) {
                float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
                if (APPLY) {
                    float4 b;
                    if (COMBINE) {
                        b = float4(*reinterpret_cast<device const packed_float4*>(sh_row + i4 * 4u)) * sh_g;
                        float4 s4 = float4(0.0f);
                        for (int ek = 0; ek < mc_used; ++ek) {
                            const float4 dk = float4(*reinterpret_cast<device const packed_float4*>(
                                d_row + ulong(ek) * ulong(n_embd) + i4 * 4u));
                            s4 = fma(dk, w_row_mc[ek], s4);
                        }
                        b += s4;
                    } else {
                        b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                    }
                    v = fma(b, gwt, v);
                }
                const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
                dst4[i4] = half4(clamp((v * rs) * wn, float4(-kHalfMax), float4(kHalfMax)));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 1 SIMD group per output row (ROWS_PER_WARP rows/warp), reading s_xn4 from TG SRAM.
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    constexpr int kRowsPerTg = 4 * ROWS_PER_WARP;

    if (WTYPE == 8 && MAX_T == 1 && (ROWS_PER_WARP == 2 || ROWS_PER_WARP == 4)) {
        const ulong nb32 = ulong(n_embd >> 5);
        const ulong row_nb32 = nb32 * 4ul;
        device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(w_down);
        device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(w_inj);
        int lr[ROWS_PER_WARP];
        bool has_r[ROWS_PER_WARP];
        device const q4_block_q8_0* wr[ROWS_PER_WARP];
        float acc_r[ROWS_PER_WARP];
#pragma clang loop unroll(full)
        for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
            lr[ri] = int(tg.x) * kRowsPerTg + ri * 4 + int(warp);
            has_r[ri] = (lr[ri] < n_rows_this);
            acc_r[ri] = 0.0f;
            if (has_r[ri]) {
                wr[ri] = (wi_b != nullptr && lr[ri] >= hc_lr)
                             ? (wi_b + ulong(lr[ri] - hc_lr) * row_nb32 + ulong(c) * nb32)
                             : (wd_b + ulong(lr[ri]) * row_nb32 + ulong(c) * nb32);
            } else {
                wr[ri] = wd_b + ulong(c) * nb32;
            }
        }
        if (has_r[0]) {
            const uint nhalves = uint(n_embd >> 4);
            for (uint p = lane; p < nhalves; p += 32u) {
                const uint blkA = p >> 1u, hA = p & 1u;
                threadgroup const half4* xp = s_xn4 + ulong(blkA * 8u + hA * 4u);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
#pragma clang loop unroll(full)
                for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
                    device const q4_block_q8_0* bA = wr[ri] + ulong(blkA);
                    const float dwA = float(bA->d);
                    device const packed_ushort4* qpA = reinterpret_cast<device const packed_ushort4*>(bA->qs + hA * 16u);
                    const ushort4 uA0 = ushort4(qpA[0]), uA1 = ushort4(qpA[1]);
                    const float s = dot(float4(as_type<char4>(uA0.xy)), x0) + dot(float4(as_type<char4>(uA0.zw)), x1)
                                  + dot(float4(as_type<char4>(uA1.xy)), x2) + dot(float4(as_type<char4>(uA1.zw)), x3);
                    acc_r[ri] = fma(dwA, s, acc_r[ri]);
                }
            }
#pragma clang loop unroll(full)
            for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
                const float tot = simd_sum(acc_r[ri]);
                if (lane == 0u && has_r[ri]) part_buf[ulong(row_base + lr[ri]) * 4ul + ulong(c)] = tot;
            }
        }
        return;
    }

    for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
        const int lr = int(tg.x) * kRowsPerTg + ri * 4 + int(warp);
        if (lr >= n_rows_this) break;

        float acc[MAX_T];
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

        if (WTYPE == 12) {
            const ulong nb256 = ulong(n_embd >> 8);
            const ulong row_nb256 = nb256 * 4ul;
            device const q4_block_q4_K* wd_b = reinterpret_cast<device const q4_block_q4_K*>(w_down);
            device const q4_block_q4_K* wi_b = reinterpret_cast<device const q4_block_q4_K*>(w_inj);
            device const q4_block_q4_K* w_row = (wi_b != nullptr && lr >= hc_lr)
                                                    ? (wi_b + ulong(lr - hc_lr) * row_nb256 + ulong(c) * nb256)
                                                    : (wd_b + ulong(lr) * row_nb256 + ulong(c) * nb256);
            const uint nchunks = uint(n_embd >> 5);
            for (uint p = lane; p < nchunks; p += 32u) {
                const uint blk = p >> 3u;
                const uint j = (p >> 1u) & 3u;
                const uint h = p & 1u;
                device const q4_block_q4_K* b = w_row + ulong(blk);
                float dl_lo, ml_lo, dl_hi, ml_hi;
                q4_k4_hdr_decode(b, j, dl_lo, ml_lo, dl_hi, ml_hi);
                const uint4 qv = uint4(*reinterpret_cast<device const packed_uint4*>(b->qs + j * 32u + h * 16u));
                const uint base_lo = blk * 64u + j * 16u + h * 4u;
                const uint base_hi = base_lo + 8u;
                {
                    const float4 w0 = float4(as_type<uchar4>(qv.x & 0x0F0F0F0Fu));
                    const float4 w1 = float4(as_type<uchar4>(qv.y & 0x0F0F0F0Fu));
                    const float4 w2 = float4(as_type<uchar4>(qv.z & 0x0F0F0F0Fu));
                    const float4 w3 = float4(as_type<uchar4>(qv.w & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base_lo);
                        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                        const float xsum = dot((x0 + x1) + (x2 + x3), float4(1.0f));
                        const float sdot = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
                        acc[t] = fma(dl_lo, sdot, fma(ml_lo, xsum, acc[t]));
                    }
                }
                {
                    const float4 w0 = float4(as_type<uchar4>((qv.x >> 4u) & 0x0F0F0F0Fu));
                    const float4 w1 = float4(as_type<uchar4>((qv.y >> 4u) & 0x0F0F0F0Fu));
                    const float4 w2 = float4(as_type<uchar4>((qv.z >> 4u) & 0x0F0F0F0Fu));
                    const float4 w3 = float4(as_type<uchar4>((qv.w >> 4u) & 0x0F0F0F0Fu));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base_hi);
                        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                        const float xsum = dot((x0 + x1) + (x2 + x3), float4(1.0f));
                        const float sdot = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
                        acc[t] = fma(dl_hi, sdot, fma(ml_hi, xsum, acc[t]));
                    }
                }
            }
        } else if (WTYPE == 14) {
            const ulong nb256 = ulong(n_embd >> 8);
            const ulong row_nb256 = nb256 * 4ul;
            device const q4_block_q6_K* wd_b = reinterpret_cast<device const q4_block_q6_K*>(w_down);
            device const q4_block_q6_K* wi_b = reinterpret_cast<device const q4_block_q6_K*>(w_inj);
            device const q4_block_q6_K* w_row = (wi_b != nullptr && lr >= hc_lr)
                                                    ? (wi_b + ulong(lr - hc_lr) * row_nb256 + ulong(c) * nb256)
                                                    : (wd_b + ulong(lr) * row_nb256 + ulong(c) * nb256);
            const uint nchunks = uint(n_embd >> 5);
            for (uint p = lane; p < nchunks; p += 32u) {
                const uint blk = p >> 3u;
                const uint sub = p & 7u;
                const uint h = sub >> 2u;
                const uint g = sub & 3u;
                const uint is = g >> 1u;
                const uint l0 = g * 8u;
                const uint base4 = blk * 64u + h * 32u + g * 2u;
                device const q4_block_q6_K* b = w_row + ulong(blk);
                const ushort4 ql0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + l0));
                const ushort4 ql1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->ql + 64u * h + 32u + l0));
                const ushort4 qh0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(b->qh + 32u * h + l0));
                const uint ql0_a = as_type<uint>(ql0.xy), ql0_b = as_type<uint>(ql0.zw);
                const uint ql1_a = as_type<uint>(ql1.xy), ql1_b = as_type<uint>(ql1.zw);
                const uint qh0_a = as_type<uint>(qh0.xy), qh0_b = as_type<uint>(qh0.zw);
                const float d = float(b->d);
                const float sc0 = d * float(b->scales[8u * h + is + 0u]);
                const float sc2 = d * float(b->scales[8u * h + is + 2u]);
                const float sc4 = d * float(b->scales[8u * h + is + 4u]);
                const float sc6 = d * float(b->scales[8u * h + is + 6u]);
                {
                    const float4 wa = float4(as_type<char4>((ql0_a & 0x0F0F0F0Fu) | ((qh0_a & 0x03030303u) << 4u)) - char4(32));
                    const float4 wb = float4(as_type<char4>((ql0_b & 0x0F0F0F0Fu) | ((qh0_b & 0x03030303u) << 4u)) - char4(32));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base4);
                        const float s = dot(wa, float4(xp[0])) + dot(wb, float4(xp[1]));
                        acc[t] = fma(sc0, s, acc[t]);
                    }
                }
                {
                    const float4 wa = float4(as_type<char4>((ql1_a & 0x0F0F0F0Fu) | ((qh0_a & 0x0C0C0C0Cu) << 2u)) - char4(32));
                    const float4 wb = float4(as_type<char4>((ql1_b & 0x0F0F0F0Fu) | ((qh0_b & 0x0C0C0C0Cu) << 2u)) - char4(32));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base4 + 8u);
                        const float s = dot(wa, float4(xp[0])) + dot(wb, float4(xp[1]));
                        acc[t] = fma(sc2, s, acc[t]);
                    }
                }
                {
                    const float4 wa = float4(as_type<char4>(((ql0_a >> 4u) & 0x0F0F0F0Fu) | (qh0_a & 0x30303030u)) - char4(32));
                    const float4 wb = float4(as_type<char4>(((ql0_b >> 4u) & 0x0F0F0F0Fu) | (qh0_b & 0x30303030u)) - char4(32));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base4 + 16u);
                        const float s = dot(wa, float4(xp[0])) + dot(wb, float4(xp[1]));
                        acc[t] = fma(sc4, s, acc[t]);
                    }
                }
                {
                    const float4 wa = float4(as_type<char4>(((ql1_a >> 4u) & 0x0F0F0F0Fu) | ((qh0_a & 0xC0C0C0C0u) >> 2u)) - char4(32));
                    const float4 wb = float4(as_type<char4>(((ql1_b >> 4u) & 0x0F0F0F0Fu) | ((qh0_b & 0xC0C0C0C0u) >> 2u)) - char4(32));
#pragma clang loop unroll(full)
                    for (int t = 0; t < MAX_T; ++t) {
                        if (MAX_T > 2 && t >= rows) break;
                        threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base4 + 24u);
                        const float s = dot(wa, float4(xp[0])) + dot(wb, float4(xp[1]));
                        acc[t] = fma(sc6, s, acc[t]);
                    }
                }
            }
        } else if (WTYPE == 8) {
            const ulong nb32 = ulong(n_embd >> 5);
            const ulong row_nb32 = nb32 * 4ul;
            device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(w_down);
            device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(w_inj);
            device const q4_block_q8_0* w_row = (wi_b != nullptr && lr >= hc_lr)
                                                    ? (wi_b + ulong(lr - hc_lr) * row_nb32 + ulong(c) * nb32)
                                                    : (wd_b + ulong(lr) * row_nb32 + ulong(c) * nb32);
            const uint nhalves = uint(n_embd >> 4);
            for (uint p = lane; p < nhalves; p += 32u) {
                const uint blk = p >> 1u;
                const uint h = p & 1u;
                device const q4_block_q8_0* b = w_row + ulong(blk);
                const float dw = float(b->d);
                device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs + h * 16u);
                const ushort4 u0 = ushort4(qp[0]);
                const ushort4 u1 = ushort4(qp[1]);
                const float4 w0 = float4(as_type<char4>(u0.xy));
                const float4 w1 = float4(as_type<char4>(u0.zw));
                const float4 w2 = float4(as_type<char4>(u1.xy));
                const float4 w3 = float4(as_type<char4>(u1.zw));
                const uint base4 = blk * 8u + h * 4u;
#pragma clang loop unroll(full)
                for (int t = 0; t < MAX_T; ++t) {
                    if (MAX_T > 2 && t >= rows) break;
                    threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(base4);
                    const float s = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]))
                                  + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
                    acc[t] = fma(dw, s, acc[t]);
                }
            }
        } else if (WTYPE == 30) {
            device const ushort* wd_b = reinterpret_cast<device const ushort*>(w_down);
            device const ushort* wi_b = reinterpret_cast<device const ushort*>(w_inj);
            device const ushort* w_row = (wi_b != nullptr && lr >= hc_lr)
                                             ? (wi_b + ulong(lr - hc_lr) * hc_dim + ulong(c) * ulong(n_embd))
                                             : (wd_b + ulong(lr) * hc_dim + ulong(c) * ulong(n_embd));
            const uint n8 = uint(n_embd >> 3);
            for (uint j = lane; j < n8; j += 32u) {
                const uint d = j * 8u;
                const ushort4 u0 = ushort4(*reinterpret_cast<device const packed_ushort4*>(w_row + d));
                const ushort4 u1 = ushort4(*reinterpret_cast<device const packed_ushort4*>(w_row + d + 4u));
                const float4 w0 = as_type<float4>(uint4(u0) << 16u);
                const float4 w1 = as_type<float4>(uint4(u1) << 16u);
#pragma clang loop unroll(full)
                for (int t = 0; t < MAX_T; ++t) {
                    if (MAX_T > 2 && t >= rows) break;
                    threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(j * 2u);
                    acc[t] += dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]));
                }
            }
        } else {  // WTYPE == 1 (F16)
            device const half* wd_b = reinterpret_cast<device const half*>(w_down);
            device const half* wi_b = reinterpret_cast<device const half*>(w_inj);
            device const half* w_row = (wi_b != nullptr && lr >= hc_lr)
                                           ? (wi_b + ulong(lr - hc_lr) * hc_dim + ulong(c) * ulong(n_embd))
                                           : (wd_b + ulong(lr) * hc_dim + ulong(c) * ulong(n_embd));
            const uint n8 = uint(n_embd >> 3);
            for (uint j = lane; j < n8; j += 32u) {
                const uint d = j * 8u;
                const float4 w0 = float4(*reinterpret_cast<device const packed_half4*>(w_row + d));
                const float4 w1 = float4(*reinterpret_cast<device const packed_half4*>(w_row + d + 4u));
#pragma clang loop unroll(full)
                for (int t = 0; t < MAX_T; ++t) {
                    if (MAX_T > 2 && t >= rows) break;
                    threadgroup const half4* xp = s_xn4 + ulong(t) * ulong(n4) + ulong(j * 2u);
                    acc[t] += dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]));
                }
            }
        }

        const uint g_r = uint(row_base + lr);
#pragma clang loop unroll(full)
        for (int t = 0; t < MAX_T; ++t) {
            if (MAX_T <= 2 || t < rows) {
                const float sum = simd_sum(acc[t]);
                if (lane == 0u) {
                    part_buf[((ulong(t) * ulong(n_out) + ulong(g_r)) * 4ul) + ulong(c)] = sum;
                }
            }
        }
    }
}

#define Q4_GR_FUSED_DOWN_INST(name, wt) \
    template [[host_name("q4_gr_fused_down_" #name "_r1_a0")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 1, false, 2, false>) q4_gr_fused_down_kernel<wt, 1, false, 2, false>; \
    template [[host_name("q4_gr_fused_down_" #name "_r1_a1")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 1, true,  2, false>) q4_gr_fused_down_kernel<wt, 1, true,  2, false>; \
    template [[host_name("q4_gr_fused_down_" #name "_r1_a1_mc")]] kernel decltype(q4_gr_fused_down_kernel<wt, 1, true,  2, true>)  q4_gr_fused_down_kernel<wt, 1, true,  2, true>; \
    template [[host_name("q4_gr_fused_down_" #name "_r2_a0")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 2, false, 2, false>) q4_gr_fused_down_kernel<wt, 2, false, 2, false>; \
    template [[host_name("q4_gr_fused_down_" #name "_r2_a1")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 2, true,  2, false>) q4_gr_fused_down_kernel<wt, 2, true,  2, false>; \
    template [[host_name("q4_gr_fused_down_" #name "_r4_a0")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 4, false, 2, false>) q4_gr_fused_down_kernel<wt, 4, false, 2, false>; \
    template [[host_name("q4_gr_fused_down_" #name "_r4_a1")]]    kernel decltype(q4_gr_fused_down_kernel<wt, 4, true,  2, false>) q4_gr_fused_down_kernel<wt, 4, true,  2, false>;
Q4_GR_FUSED_DOWN_INST(q4_K, 12)
Q4_GR_FUSED_DOWN_INST(q8_0, 8)
Q4_GR_FUSED_DOWN_INST(q6_K, 14)
Q4_GR_FUSED_DOWN_INST(bf16, 30)
Q4_GR_FUSED_DOWN_INST(f16,  1)
#undef Q4_GR_FUSED_DOWN_INST

// Kernel 2: Sum part_buf across 4 streams -> TG lo[0..255] + optional out_inj (tg.x == 0, per-row t = tg.y),
// up GEMV across all 4 streams, deferred r_io residual write (if apply), gated mean -> out_mixed + optional Q8_1.
// Grid: {n_embd / 32, rows, 1}, Threads: 256 (8 SIMD groups = 32 channels x 8 lanes/channel, 1 row/TG for high occupancy).
template <int WTYPE, bool QUANT>
kernel void q4_gr_fused_up_kernel(constant Q4Args& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 slo4[1][64];
    threadgroup float slo_sum16[1][16];
    threadgroup float out_blk[32];
    threadgroup float4 s_rs;
    threadgroup float4 s_gw;

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int n_out = a.n[4];
    const float eps = a.f[0];
    const int c0 = int(tg.x) * 32;
    const uint t = tg.y;

    device const uchar* w_up = static_cast<device const uchar*>(a.p[0]);
    device const float* part_buf = static_cast<device const float*>(a.p[1]);
    device const float* ssg_buf = static_cast<device const float*>(a.p[2]);
    device float* r_io = static_cast<device float*>(a.p[3]);
    device const float* block_out = static_cast<device const float*>(a.p[4]);
    device const float* prev_inj = static_cast<device const float*>(a.p[5]);
    device const float* w_norm = static_cast<device const float*>(a.p[6]);
    device float* out_mixed = static_cast<device float*>(a.p[7]);
    device float* out_inj = static_cast<device float*>(a.p[9]);
    const bool apply = (block_out != nullptr);

    // Step 0: Load ssg_buf[t] -> rs = rsqrt(ssg / n_embd + eps), and optional prev_inj[t] -> gw.
    if (tid == 0u) {
        const float4 ss4 = float4(*reinterpret_cast<device const packed_float4*>(ssg_buf + ulong(t) * 4ul));
        s_rs = rsqrt(ss4 / float(n_embd) + float4(eps));
        if (apply) {
            const float4 pi4 = float4(*reinterpret_cast<device const packed_float4*>(prev_inj + ulong(t) * 4ul));
            s_gw = 2.0f * q4_sig4(pi4 * 0.25f);
        }
    }

    // Step 1: Sum rs-scaled part_buf across 4 streams -> lo[0..255] in TG memory (and out_inj on tg.x == 0).
    {
        const float4 p4 = float4(*reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(tid)) * 4ul));
        const float v = ((p4.x + p4.y) + (p4.z + p4.w)) * 0.25f;
        const float y = v * q4_sig(v);
        reinterpret_cast<threadgroup float*>(slo4[0])[tid] = y;
        if (WTYPE == 12) {
            float s16 = y;
            s16 += simd_shuffle_xor(s16, 8u);
            s16 += simd_shuffle_xor(s16, 4u);
            s16 += simd_shuffle_xor(s16, 2u);
            s16 += simd_shuffle_xor(s16, 1u);
            if ((tid & 15u) == 0u) slo_sum16[0][tid >> 4u] = s16;
        }
    }
    if (tg.x == 0u && out_inj != nullptr && tid < 4u) {
        const float4 p4 = float4(*reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(hc_lr) + ulong(tid)) * 4ul));
        out_inj[ulong(t) * 4ul + ulong(tid)] = (p4.x + p4.y) + (p4.z + p4.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Up-projection GEMV across all 4 streams, routing stream s's gate to lane lid == s.
    const uint ch = tid >> 3u;
    const uint lid = tid & 7u;
    const int col = c0 + int(ch);

    float my_gate = 0.0f;
    if (WTYPE == 8) {
        // Stream 1 HC stream at a time without full unroll (minimal register pressure on Apple10).
        const uint base4 = lid * 8u;
        device const q4_block_q8_0* b_cur = reinterpret_cast<device const q4_block_q8_0*>(w_up) + ulong(col) * 8ul + ulong(lid);
        const ulong s_stride = ulong(n_embd) * 8ul;
        for (uint s = 0u; s < 4u; ++s) {
            device const q4_block_q8_0* b = b_cur + ulong(s) * s_stride;
            const float dw = float(b->d);
            device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs);
            float lp = 0.0f;
#pragma clang loop unroll(full)
            for (uint h = 0u; h < 2u; ++h) {
                const ushort4 u0 = ushort4(qp[2u * h + 0u]);
                const ushort4 u1 = ushort4(qp[2u * h + 1u]);
                lp += dot(float4(as_type<char4>(u0.xy)), slo4[0][base4 + h * 4u + 0u])
                    + dot(float4(as_type<char4>(u0.zw)), slo4[0][base4 + h * 4u + 1u])
                    + dot(float4(as_type<char4>(u1.xy)), slo4[0][base4 + h * 4u + 2u])
                    + dot(float4(as_type<char4>(u1.zw)), slo4[0][base4 + h * 4u + 3u]);
            }
            float p = dw * lp;
            p += simd_shuffle_xor(p, 4u);
            p += simd_shuffle_xor(p, 2u);
            p += simd_shuffle_xor(p, 1u);
            if (lid == s) my_gate = p;
        }
    } else for (uint s = 0u; s < 4u; ++s) {
        const ulong r = ulong(s) * ulong(n_embd) + ulong(col);
        float part[1] = {0.0f};

        if (WTYPE == 14) {
            device const q4_block_q6_K* b = reinterpret_cast<device const q4_block_q6_K*>(w_up) + r;
            q4_q6k_dot_slice8<1>(b, lid >> 2u, lid & 3u, slo4, 1, part);
        } else if (WTYPE == 12) {
            device const q4_block_q4_K* b = reinterpret_cast<device const q4_block_q4_K*>(w_up) + r;
            const uint j = lid >> 1u, h = lid & 1u;
            float dl_lo, ml_lo, dl_hi, ml_hi;
            q4_k4_hdr_decode(b, j, dl_lo, ml_lo, dl_hi, ml_hi);
            q4_q4k_dot_slice16<1>(b, j, h, dl_lo, ml_lo, dl_hi, ml_hi, slo4, slo_sum16, 1, part);
        } else if (WTYPE == 8) {
            device const q4_block_q8_0* br = reinterpret_cast<device const q4_block_q8_0*>(w_up) + r * 8ul;
            q4_q80_dot_block<1>(br + lid, lid, slo4, 1, part);
        } else if (WTYPE == 30) {
            device const ushort* br = reinterpret_cast<device const ushort*>(w_up) + r * 256ul;
            q4_bf16_dot_block32<1>(br, lid, slo4, 1, part);
        } else {  // WTYPE == 1 (F16)
            device const half* br = reinterpret_cast<device const half*>(w_up) + r * 256ul;
            q4_f16_dot_block32<1>(br, lid, slo4, 1, part);
        }

        float p = part[0];
        p += simd_shuffle_xor(p, 4u);
        p += simd_shuffle_xor(p, 2u);
        p += simd_shuffle_xor(p, 1u);
        if (lid == s) my_gate = p;
    }

    // Step 2b: Parallel 4-lane deferred r_io residual write (if apply), on-the-fly xn, sigmoid(gate), HC-4 mean.
    if (lid < 4u) {
        const float wn_val = w_norm[ulong(lid) * ulong(n_embd) + ulong(col)];
        const ulong r_idx = (ulong(t) * 4ul + ulong(lid)) * ulong(n_embd) + ulong(col);
        float rv = r_io[r_idx];
        if (apply) {
            const float bo_v = block_out[ulong(t) * ulong(n_embd) + ulong(col)];
            rv = fma(bo_v, s_gw[lid], rv);
            r_io[r_idx] = rv;
        }
        const float xv = rv * s_rs[lid] * wn_val;
        float v = xv * q4_sig(my_gate);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (lid == 0u) out_blk[ch] = v * 0.25f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Write out_mixed[t, c0..c0+31] and (if QUANT) quantize directly to Q8_1 with zero atomics/fences.
    if (tid < 32u) {
        const float v = out_blk[tid];
        out_mixed[ulong(t) * ulong(n_embd) + ulong(c0) + ulong(tid)] = v;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[8]) + ulong(t) * ulong(n_embd >> 5) * 36ul;
            q8_put(q_row, c0 + int(tid), v);
        }
    }
}

#define Q4_GR_FUSED_UP_INST(name, wt) \
    template [[host_name("q4_gr_fused_up_" #name "_r1_0")]] kernel decltype(q4_gr_fused_up_kernel<wt, false>) q4_gr_fused_up_kernel<wt, false>; \
    template [[host_name("q4_gr_fused_up_" #name "_r1_1")]] kernel decltype(q4_gr_fused_up_kernel<wt, true>)  q4_gr_fused_up_kernel<wt, true>;
Q4_GR_FUSED_UP_INST(q4_K, 12)
Q4_GR_FUSED_UP_INST(q8_0, 8)
Q4_GR_FUSED_UP_INST(q6_K, 14)
Q4_GR_FUSED_UP_INST(bf16, 30)
Q4_GR_FUSED_UP_INST(f16,  1)
#undef Q4_GR_FUSED_UP_INST

// High-MLP 512-thread (16 warps/TG, 4 streams IN PARALLEL, 0 sequential s=0..3 loop) Q8_0 GR fused up for r1!
// Grid: {n_embd / 32, m, 1}, Threads: 512 (32 cols x 4 streams x 4 lanes = 512).
template <bool QUANT>
kernel void q4_gr_fused_up_q8_0_r1_w512_kernel(constant Q4Args& a [[buffer(0)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 slo4[64];
    threadgroup float out_blk[32];
    threadgroup float4 s_rs;
    threadgroup float4 s_gw;

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int n_out = a.n[4];
    const float eps = a.f[0];
    const int c0 = int(tg.x) * 32;
    const uint t = tg.y;

    device const uchar* w_up = static_cast<device const uchar*>(a.p[0]);
    device const float* part_buf = static_cast<device const float*>(a.p[1]);
    device const float* ssg_buf = static_cast<device const float*>(a.p[2]);
    device float* r_io = static_cast<device float*>(a.p[3]);
    device const float* block_out = static_cast<device const float*>(a.p[4]);
    device const float* prev_inj = static_cast<device const float*>(a.p[5]);
    device const float* w_norm = static_cast<device const float*>(a.p[6]);
    device float* out_mixed = static_cast<device float*>(a.p[7]);
    device float* out_inj = static_cast<device float*>(a.p[9]);
    const bool apply = (block_out != nullptr);

    if (tid == 0u) {
        const float4 ss4 = float4(*reinterpret_cast<device const packed_float4*>(ssg_buf + ulong(t) * 4ul));
        s_rs = rsqrt(ss4 / float(n_embd) + float4(eps));
        if (apply) {
            const float4 pi4 = float4(*reinterpret_cast<device const packed_float4*>(prev_inj + ulong(t) * 4ul));
            s_gw = 2.0f * q4_sig4(pi4 * 0.25f);
        }
    }
    if (tid < 256u) {
        const float4 p4 = float4(*reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(tid)) * 4ul));
        const float v = ((p4.x + p4.y) + (p4.z + p4.w)) * 0.25f;
        reinterpret_cast<threadgroup float*>(slo4)[tid] = v * q4_sig(v);
    }
    if (tg.x == 0u && out_inj != nullptr && tid < 4u) {
        const float4 p4 = float4(*reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(hc_lr) + ulong(tid)) * 4ul));
        out_inj[ulong(t) * 4ul + ulong(tid)] = (p4.x + p4.y) + (p4.z + p4.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 cols x 4 streams x 4 lanes = 512 threads: ALL 4 HC streams read w_up simultaneously!
    // Within each 32-lane warp: 2 cols x 4 streams x 4 lanes.
    const uint ch = tid >> 4u;          // 0..31
    const uint s  = (tid >> 2u) & 3u;   // 0..3
    const uint l4 = tid & 3u;           // 0..3 (2 blocks per lane = 64 elements)
    const int col = c0 + int(ch);

    device const q4_block_q8_0* b0 = reinterpret_cast<device const q4_block_q8_0*>(w_up)
                                     + (ulong(s) * ulong(n_embd) + ulong(col)) * 8ul + ulong(l4 * 2u);
    float p = 0.0f;
#pragma clang loop unroll(full)
    for (uint bi = 0u; bi < 2u; ++bi) {
        device const q4_block_q8_0* b = b0 + bi;
        const float dw = float(b->d);
        device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs);
        const uint base4 = (l4 * 2u + bi) * 8u;
        const ushort4 u0 = ushort4(qp[0]), u1 = ushort4(qp[1]);
        const ushort4 u2 = ushort4(qp[2]), u3 = ushort4(qp[3]);
        const float lp = dot(float4(as_type<char4>(u0.xy)), slo4[base4 + 0u])
                       + dot(float4(as_type<char4>(u0.zw)), slo4[base4 + 1u])
                       + dot(float4(as_type<char4>(u1.xy)), slo4[base4 + 2u])
                       + dot(float4(as_type<char4>(u1.zw)), slo4[base4 + 3u])
                       + dot(float4(as_type<char4>(u2.xy)), slo4[base4 + 4u])
                       + dot(float4(as_type<char4>(u2.zw)), slo4[base4 + 5u])
                       + dot(float4(as_type<char4>(u3.xy)), slo4[base4 + 6u])
                       + dot(float4(as_type<char4>(u3.zw)), slo4[base4 + 7u]);
        p = fma(dw, lp, p);
    }
    p += simd_shuffle_xor(p, 2u);
    p += simd_shuffle_xor(p, 1u);

    // Lane l4 == 0 of each (ch, s) computes residual update + sigmoid gate; reduce across s=0..3 via shuffle (xor 8, 4)!
    float v = 0.0f;
    if (l4 == 0u) {
        const float wn_val = w_norm[ulong(s) * ulong(n_embd) + ulong(col)];
        const ulong r_idx = (ulong(t) * 4ul + ulong(s)) * ulong(n_embd) + ulong(col);
        float rv = r_io[r_idx];
        if (apply) {
            const float bo_v = block_out[ulong(t) * ulong(n_embd) + ulong(col)];
            rv = fma(bo_v, s_gw[s], rv);
            r_io[r_idx] = rv;
        }
        v = (rv * s_rs[s] * wn_val) * q4_sig(p);
    }
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    if (s == 0u && l4 == 0u) out_blk[ch] = v * 0.25f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const float ov = out_blk[tid];
        out_mixed[ulong(t) * ulong(n_embd) + ulong(c0) + ulong(tid)] = ov;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[8]) + ulong(t) * ulong(n_embd >> 5) * 36ul;
            q8_put(q_row, c0 + int(tid), ov);
        }
    }
}
template [[host_name("q4_gr_fused_up_q8_0_r1_w512_0")]] kernel decltype(q4_gr_fused_up_q8_0_r1_w512_kernel<false>) q4_gr_fused_up_q8_0_r1_w512_kernel<false>;
template [[host_name("q4_gr_fused_up_q8_0_r1_w512_1")]] kernel decltype(q4_gr_fused_up_q8_0_r1_w512_kernel<true>)  q4_gr_fused_up_q8_0_r1_w512_kernel<true>;

// ---- 11. Single-Pass Multi-Row (rows=2..8) MMA Hyper-Connections GR Read ----
// Eliminates 2x w_down chunking (16 KiB TG mem -> 4.2 KiB 256-K tiled, 0 threadgroup barriers!)
// and eliminates 8x redundant w_up weight reads in q4_gr_fused_up by running simdgroup_half8x8 -> float MMA.

static inline void q4_set_sg_h2(thread simdgroup_half8x8& m, half2 h) {
    m.thread_elements()[0] = h.x;
    m.thread_elements()[1] = h.y;
}

// Kernel 1 (MMA): 4-warp (128 threads/TG, 528 warps across 64 cores!) cooperative 256-K tiled Q8_0 down(+inject) MMA.
// Grid: {ceil(n_rows_this / 8), 4, 1}, Threads: 128 (4 warps split the 8 sub-blocks of each 256-K tile).
template <bool APPLY>
kernel void q4_gr_fused_down_q8_0_r8_mma_kernel(constant Q4Args& a [[buffer(0)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float s_acc[4][8][8];
    threadgroup float s_part[4];

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const int row_base = a.n[5];
    const int n_rows_this = a.n[6];
    const bool do_ss = (a.n[7] != 0) && (tg.x == 0u);
    const float eps = a.f[0];

    const uint c = tg.y;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong hc_dim = ulong(n_embd) * 4ul;
    const int nb256 = n_embd >> 8;
    const ulong nb32 = ulong(n_embd >> 5);
    const ulong row_nb32 = nb32 * 4ul;

    device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[1]);
    device const float* r_base = static_cast<device const float*>(a.p[2]) + ulong(c) * ulong(n_embd);
    device const float* bo_base = APPLY ? static_cast<device const float*>(a.p[3]) : nullptr;
    device const float* prev_inj = APPLY ? static_cast<device const float*>(a.p[4]) : nullptr;
    device const float* wn_c = static_cast<device const float*>(a.p[5]) + ulong(c) * ulong(n_embd);
    device float* part_buf = static_cast<device float*>(a.p[6]);
    device float* ssg_buf = static_cast<device float*>(a.p[7]);

    float rs[8];
    float gwt[8];
    for (int t = 0; t < rows; ++t) {
        device const float* r_row = r_base + ulong(t) * hc_dim;
        device const float* bo_row = APPLY ? (bo_base + ulong(t) * ulong(n_embd)) : nullptr;
        const float gw = APPLY ? (2.0f * q4_sig(prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f)) : 0.0f;
        gwt[t] = gw;
        float ss = 0.0f;
        for (uint i4 = tid; i4 < n4; i4 += 128u) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gw, v);
            }
            ss += dot(v, v);
        }
        const float total_ss = block_sum_128(ss, s_part, tid);
        if (do_ss && tid == 0u) ssg_buf[ulong(t) * 4ul + ulong(c)] = total_ss;
        rs[t] = rsqrt(total_ss / float(n_embd) + eps);
    }

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += 128u) sx[t][k] = half(0);
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int lr = int(tg.x) * 8 + int(fm);
    const bool valid_row = (lr < n_rows_this);
    const int lr_safe = valid_row ? lr : (n_rows_this - 1);
    device const q4_block_q8_0* w_row = (wi_b != nullptr && lr_safe >= hc_lr)
                                            ? (wi_b + ulong(lr_safe - hc_lr) * row_nb32 + ulong(c) * nb32)
                                            : (wd_b + ulong(lr_safe) * row_nb32 + ulong(c) * nb32);

    const uint total_blks = uint(rows) * 8u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ib = 0; ib < nb256; ++ib) {
        const uint blk4_base = uint(ib) * 64u;
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += 16u) {
            const uint t = idx >> 3u, sub = idx & 7u;
            const uint idx4 = blk4_base + sub * 8u + k4;
            device const float* r_row = r_base + ulong(t) * hc_dim;
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + idx4 * 4u));
            if (APPLY) {
                device const float* bo_row = bo_base + ulong(t) * ulong(n_embd);
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + idx4 * 4u));
                v = fma(b, gwt[t], v);
            }
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + idx4 * 4u));
            const half4 hv = half4(clamp((v * rs[t]) * wn, float4(-kHalfMax), float4(kHalfMax)));
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = hv.xy;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int ds = 0; ds < 2; ++ds) {
            const int sub = int(sg) * 2 + ds;
            const uint kbase = uint(sub * 32);
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
            simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
            simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
            simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
            device const q4_block_q8_0* blk = w_row + ulong(ib * 8 + sub);
            const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + q_lane_off));
            const half4 h0 = half4(as_type<char4>(u.xy)), h1 = half4(as_type<char4>(u.zw));
            simdgroup_half8x8 A0, A1, A2, A3;
            q4_set_sg_h2(A0, h0.xy); q4_set_sg_h2(A1, h0.zw);
            q4_set_sg_h2(A2, h1.xy); q4_set_sg_h2(A3, h1.zw);
            simdgroup_float8x8 C;
            simdgroup_multiply(C, A0, B0);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            const float dw = float(blk->d);
            acc0 = fma(dw, C.thread_elements()[0], acc0);
            acc1 = fma(dw, C.thread_elements()[1], acc1);
        }
        if (ib + 1 < nb256) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_acc[sg][fm][fn] = acc0;
    s_acc[sg][fm][fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && valid_row) {
        const uint g_r = uint(row_base + lr);
        if (int(fn) < rows) {
            const float tot0 = (s_acc[0][fm][fn] + s_acc[1][fm][fn]) + (s_acc[2][fm][fn] + s_acc[3][fm][fn]);
            part_buf[((ulong(fn) * ulong(n_out) + ulong(g_r)) * 4ul) + ulong(c)] = tot0;
        }
        if (int(fn + 1u) < rows) {
            const float tot1 = (s_acc[0][fm][fn + 1u] + s_acc[1][fm][fn + 1u]) + (s_acc[2][fm][fn + 1u] + s_acc[3][fm][fn + 1u]);
            part_buf[((ulong(fn + 1u) * ulong(n_out) + ulong(g_r)) * 4ul) + ulong(c)] = tot1;
        }
    }
}
// Kernel 1A: Single-pass RMSNorm + FP16 stage for GR down (reads r_io + bo + wn ONCE instead of 33x!).
// Grid: {rows, 4, 1}, Threads: 128.
template <bool APPLY>
kernel void q4_gr_norm_stage_h_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[4];
    const int n_embd = a.n[0];
    const float eps = a.f[0];
    const uint t = tg.x;
    const uint c = tg.y;
    const uint n4 = uint(n_embd) >> 2u;
    const ulong hc_dim = ulong(n_embd) * 4ul;

    device const float* r_row = static_cast<device const float*>(a.p[0]) + ulong(t) * hc_dim + ulong(c) * ulong(n_embd);
    device const float* bo_row = APPLY ? (static_cast<device const float*>(a.p[1]) + ulong(t) * ulong(n_embd)) : nullptr;
    device const float* prev_inj = APPLY ? static_cast<device const float*>(a.p[2]) : nullptr;
    device const float* wn_c = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(n_embd);
    device half4* dst4 = reinterpret_cast<device half4*>(
        static_cast<device half*>(a.p[4]) + (ulong(t) * 4ul + ulong(c)) * ulong(n_embd));
    device float* ssg_buf = static_cast<device float*>(a.p[5]);

    const float gwt = APPLY ? (2.0f * q4_sig(prev_inj[ulong(t) * 4ul + ulong(c)] * 0.25f)) : 0.0f;
    float ss = 0.0f;
    if (n4 <= 512u) {
        float4 cached[4];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 128u, ++k) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
            }
            cached[k] = v;
            ss += dot(v, v);
        }
        const float total_ss = block_sum_128(ss, s_part, tid);
        if (tid == 0u) ssg_buf[ulong(t) * 4ul + ulong(c)] = total_ss;
        const float rs = rsqrt(total_ss / float(n_embd) + eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 128u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((cached[k] * rs) * wn, float4(-kHalfMax), float4(kHalfMax)));
        }
    } else {
        for (uint i4 = tid; i4 < n4; i4 += 128u) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
            }
            ss += dot(v, v);
        }
        const float total_ss = block_sum_128(ss, s_part, tid);
        if (tid == 0u) ssg_buf[ulong(t) * 4ul + ulong(c)] = total_ss;
        const float rs = rsqrt(total_ss / float(n_embd) + eps);
        for (uint i4 = tid; i4 < n4; i4 += 128u) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
            }
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = half4(clamp((v * rs) * wn, float4(-kHalfMax), float4(kHalfMax)));
        }
    }
}
template [[host_name("q4_gr_norm_stage_h_a0")]] kernel decltype(q4_gr_norm_stage_h_kernel<false>) q4_gr_norm_stage_h_kernel<false>;
template [[host_name("q4_gr_norm_stage_h_a1")]] kernel decltype(q4_gr_norm_stage_h_kernel<true>)  q4_gr_norm_stage_h_kernel<true>;

// Kernel 1B (r1): Zero-barrier, zero-TG-mem 1-warp-per-row Q8_0 GR down reading L2/L1-hot staged xn_h.
// Grid: {n_rows_this, 4, 1} (1,040 TGs across 64 cores), Threads: 32.
kernel void q4_gr_down_q8_0_r1_staged(constant Q4Args& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int row_base = a.n[5];
    const int lr = int(tg.x);
    const uint c = tg.y;
    const uint nb32 = uint(n_embd >> 5);
    const ulong row_nb32 = ulong(nb32) * 4ul;

    device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[1]);
    device const half4* xn4 = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.p[2]) + ulong(c) * ulong(n_embd));
    device float* part_buf = static_cast<device float*>(a.p[6]);

    device const q4_block_q8_0* wr = (wi_b != nullptr && lr >= hc_lr)
                                         ? (wi_b + ulong(lr - hc_lr) * row_nb32 + ulong(c) * ulong(nb32))
                                         : (wd_b + ulong(lr) * row_nb32 + ulong(c) * ulong(nb32));
    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        device const q4_block_q8_0* b = wr + ulong(blk);
        device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs);
        device const half4* xp = xn4 + ulong(blk) * 8ul;
        const ushort4 u0 = ushort4(qp[0]), u1 = ushort4(qp[1]);
        const ushort4 u2 = ushort4(qp[2]), u3 = ushort4(qp[3]);
        const float s0 = dot(float4(as_type<char4>(u0.xy)), float4(xp[0]))
                       + dot(float4(as_type<char4>(u0.zw)), float4(xp[1]))
                       + dot(float4(as_type<char4>(u1.xy)), float4(xp[2]))
                       + dot(float4(as_type<char4>(u1.zw)), float4(xp[3]));
        const float s1 = dot(float4(as_type<char4>(u2.xy)), float4(xp[4]))
                       + dot(float4(as_type<char4>(u2.zw)), float4(xp[5]))
                       + dot(float4(as_type<char4>(u3.xy)), float4(xp[6]))
                       + dot(float4(as_type<char4>(u3.zw)), float4(xp[7]));
        acc = fma(float(b->d), s0 + s1, acc);
    }
    const float tot = simd_sum(acc);
    if (lane == 0u) part_buf[ulong(row_base + lr) * 4ul + ulong(c)] = tot;
}

// Kernel 1B (r8 coalesced): Zero-barrier, zero-TG-mem 1-warp-per-row Q8_0 GR down reading contiguous weight rows ONCE
// across all rows=2..8 (1,040 TGs across 64 cores -> ~800+ GB/s vs 127 GB/s strided 8-row MMA!).
kernel void q4_gr_down_q8_0_r8_staged(constant Q4Args& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const int row_base = a.n[5];
    const int lr = int(tg.x);
    const uint c = tg.y;
    const uint nb32 = uint(n_embd >> 5);
    const ulong row_nb32 = ulong(nb32) * 4ul;
    const ulong hc_dim4 = ulong(n_embd);

    device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[1]);
    device const half4* xn_base = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.p[2]) + ulong(c) * ulong(n_embd));
    device float* part_buf = static_cast<device float*>(a.p[6]);

    device const q4_block_q8_0* wr = (wi_b != nullptr && lr >= hc_lr)
                                         ? (wi_b + ulong(lr - hc_lr) * row_nb32 + ulong(c) * ulong(nb32))
                                         : (wd_b + ulong(lr) * row_nb32 + ulong(c) * ulong(nb32));
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint blk = lane; blk < nb32; blk += 32u) {
        device const q4_block_q8_0* b = wr + ulong(blk);
        const float dw = float(b->d);
        device const packed_ushort4* qp = reinterpret_cast<device const packed_ushort4*>(b->qs);
        const ushort4 u0 = ushort4(qp[0]), u1 = ushort4(qp[1]);
        const ushort4 u2 = ushort4(qp[2]), u3 = ushort4(qp[3]);
        const float4 w0 = float4(as_type<char4>(u0.xy)), w1 = float4(as_type<char4>(u0.zw));
        const float4 w2 = float4(as_type<char4>(u1.xy)), w3 = float4(as_type<char4>(u1.zw));
        const float4 w4 = float4(as_type<char4>(u2.xy)), w5 = float4(as_type<char4>(u2.zw));
        const float4 w6 = float4(as_type<char4>(u3.xy)), w7 = float4(as_type<char4>(u3.zw));
        for (int t = 0; t < rows; ++t) {
            device const half4* xp = xn_base + ulong(t) * hc_dim4 + ulong(blk) * 8ul;
            const float s0 = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]))
                           + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
            const float s1 = dot(w4, float4(xp[4])) + dot(w5, float4(xp[5]))
                           + dot(w6, float4(xp[6])) + dot(w7, float4(xp[7]));
            acc[t] = fma(dw, s0 + s1, acc[t]);
        }
    }
    for (int t = 0; t < rows; ++t) {
        const float tot = simd_sum(acc[t]);
        if (lane == 0u) part_buf[(ulong(t) * ulong(n_out) + ulong(row_base + lr)) * 4ul + ulong(c)] = tot;
    }
}

// Kernel 1B (r8 MMA): Zero-RMSNorm 4-warp split-sub MMA reading SLC-hot staged xn_h directly.
// Grid: {ceil(n_rows_this / 8), 4, 1}, Threads: 128.
kernel void q4_gr_fused_down_q8_0_r8_mma_staged(constant Q4Args& a [[buffer(0)]],
                                                uint2 tg [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half  sx[8][264];
    threadgroup float s_acc[4][8][8];

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const int row_base = a.n[5];
    const int n_rows_this = a.n[6];

    const uint c = tg.y;
    const ulong hc_dim = ulong(n_embd) * 4ul;
    const int nb256 = n_embd >> 8;
    const ulong nb32 = ulong(n_embd >> 5);
    const ulong row_nb32 = nb32 * 4ul;

    device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[1]);
    device const half* xn_base = static_cast<device const half*>(a.p[2]) + ulong(c) * ulong(n_embd);
    device float* part_buf = static_cast<device float*>(a.p[6]);

    for (uint t = uint(rows); t < 8u; ++t) {
        for (uint k = tid; k < 256u; k += 128u) sx[t][k] = half(0);
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint q_lane_off = fn * 4u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = ((k4 & 1u) << 4u) | (k4 & 6u);

    const int lr = int(tg.x) * 8 + int(fm);
    const bool valid_row = (lr < n_rows_this);
    const int lr_safe = valid_row ? lr : (n_rows_this - 1);
    device const q4_block_q8_0* w_row = (wi_b != nullptr && lr_safe >= hc_lr)
                                            ? (wi_b + ulong(lr_safe - hc_lr) * row_nb32 + ulong(c) * nb32)
                                            : (wd_b + ulong(lr_safe) * row_nb32 + ulong(c) * nb32);

    const uint total_blks = uint(rows) * 8u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int ib = 0; ib < nb256; ++ib) {
        const uint blk4_base = uint(ib) * 64u;
        for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += 16u) {
            const uint t = idx >> 3u, sub = idx & 7u;
            const uint idx4 = blk4_base + sub * 8u + k4;
            const half4 hv = *reinterpret_cast<device const half4*>(xn_base + ulong(t) * hc_dim + ulong(idx4) * 4ul);
            const uint sb = sub * 32u + perm_base;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb])      = hv.xy;
            *reinterpret_cast<threadgroup half2*>(&sx[t][sb + 8u]) = hv.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (int ds = 0; ds < 2; ++ds) {
            const int sub = int(sg) * 2 + ds;
            const uint kbase = uint(sub * 32);
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, &sx[0][kbase + 0u],  264, ulong2(0, 0), true);
            simdgroup_load(B1, &sx[0][kbase + 8u],  264, ulong2(0, 0), true);
            simdgroup_load(B2, &sx[0][kbase + 16u], 264, ulong2(0, 0), true);
            simdgroup_load(B3, &sx[0][kbase + 24u], 264, ulong2(0, 0), true);
            device const q4_block_q8_0* blk = w_row + ulong(ib * 8 + sub);
            const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + q_lane_off));
            const half4 h0 = half4(as_type<char4>(u.xy)), h1 = half4(as_type<char4>(u.zw));
            simdgroup_half8x8 A0, A1, A2, A3;
            q4_set_sg_h2(A0, h0.xy); q4_set_sg_h2(A1, h0.zw);
            q4_set_sg_h2(A2, h1.xy); q4_set_sg_h2(A3, h1.zw);
            simdgroup_float8x8 C;
            simdgroup_multiply(C, A0, B0);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            const float dw = float(blk->d);
            acc0 = fma(dw, C.thread_elements()[0], acc0);
            acc1 = fma(dw, C.thread_elements()[1], acc1);
        }
        if (ib + 1 < nb256) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    s_acc[sg][fm][fn] = acc0;
    s_acc[sg][fm][fn + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && valid_row) {
        const uint g_r = uint(row_base + lr);
        if (int(fn) < rows) {
            const float tot0 = (s_acc[0][fm][fn] + s_acc[1][fm][fn]) + (s_acc[2][fm][fn] + s_acc[3][fm][fn]);
            part_buf[((ulong(fn) * ulong(n_out) + ulong(g_r)) * 4ul) + ulong(c)] = tot0;
        }
        if (int(fn + 1u) < rows) {
            const float tot1 = (s_acc[0][fm][fn + 1u] + s_acc[1][fm][fn + 1u]) + (s_acc[2][fm][fn + 1u] + s_acc[3][fm][fn + 1u]);
            part_buf[((ulong(fn + 1u) * ulong(n_out) + ulong(g_r)) * 4ul) + ulong(c)] = tot1;
        }
    }
}

template [[host_name("q4_gr_fused_down_q8_0_r8_mma_a0")]] kernel decltype(q4_gr_fused_down_q8_0_r8_mma_kernel<false>) q4_gr_fused_down_q8_0_r8_mma_kernel<false>;
template [[host_name("q4_gr_fused_down_q8_0_r8_mma_a1")]] kernel decltype(q4_gr_fused_down_q8_0_r8_mma_kernel<true>)  q4_gr_fused_down_q8_0_r8_mma_kernel<true>;

// ---- GR V2 (rows == 1): Single-Pass FP32 norm_stage_f + Zero-Tail Pipelined down_direct + 4-Stream-Parallel up_v2 ----
// Inspired by upstream Niko1221/Strata metal/kernels/gr.metal (grd_acc_p double-unit pipelined loads & parallel stream gr_up_f, MIT).

// Kernel 2A: Single-pass in-place residual apply + per-stream RMSNorm -> FP32 xn_f.
// Grid: {1, 4, 1}, Threads: 256 (8 warps).
template <bool APPLY>
kernel void q4_gr_norm_stage_f_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_part[8];
    const int n_embd = a.n[0];
    const float eps = a.f[0];
    const uint c = tg.y;
    const uint n4 = uint(n_embd) >> 2u;

    device float* r_row = static_cast<device float*>(a.p[0]) + ulong(c) * ulong(n_embd);
    device const float* bo_row = APPLY ? static_cast<device const float*>(a.p[1]) : nullptr;
    device const float* prev_inj = APPLY ? static_cast<device const float*>(a.p[2]) : nullptr;
    device const float* wn_c = static_cast<device const float*>(a.p[3]) + ulong(c) * ulong(n_embd);
    device float4* dst4 = reinterpret_cast<device float4*>(
        static_cast<device float*>(a.p[4]) + ulong(c) * ulong(n_embd));
    const float gwt = APPLY ? (2.0f * q4_sig(prev_inj[c] * 0.25f)) : 0.0f;

    float ss = 0.0f;
    if (n4 <= 512u) {
        float4 cached[2];
        uint k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
                *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            }
            cached[k] = v;
            ss += dot(v, v);
        }
        const float total_ss = block_sum_256(ss, s_part, tid);
        const float rs = rsqrt(total_ss / float(n_embd) + eps);
        k = 0u;
        for (uint i4 = tid; i4 < n4; i4 += 256u, ++k) {
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = (cached[k] * rs) * wn;
        }
    } else {
        for (uint i4 = tid; i4 < n4; i4 += 256u) {
            float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            if (APPLY) {
                const float4 b = float4(*reinterpret_cast<device const packed_float4*>(bo_row + i4 * 4u));
                v = fma(b, gwt, v);
                *reinterpret_cast<device packed_float4*>(r_row + i4 * 4u) = packed_float4(v);
            }
            ss += dot(v, v);
        }
        const float total_ss = block_sum_256(ss, s_part, tid);
        const float rs = rsqrt(total_ss / float(n_embd) + eps);
        for (uint i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = float4(*reinterpret_cast<device const packed_float4*>(r_row + i4 * 4u));
            const float4 wn = float4(*reinterpret_cast<device const packed_float4*>(wn_c + i4 * 4u));
            dst4[i4] = (v * rs) * wn;
        }
    }
}
template [[host_name("q4_gr_norm_stage_f_a0")]] kernel decltype(q4_gr_norm_stage_f_kernel<false>) q4_gr_norm_stage_f_kernel<false>;
template [[host_name("q4_gr_norm_stage_f_a1")]] kernel decltype(q4_gr_norm_stage_f_kernel<true>)  q4_gr_norm_stage_f_kernel<true>;

// Kernel 2B: Zero-tail 2-block pipelined Q8_0 GR down(+inject) reading FP32 staged xn_f directly (rows == 1).
// Grid: {n_out, 1, 1}, Threads: 128 (1 warp per HC stream c = 0..3).
kernel void q4_gr_down_q8_0_direct_r1(constant Q4Args& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_st[4];
    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int row = int(tg);
    const uint c = tid >> 5u;
    const uint lane = tid & 31u;
    const uint nb32 = uint(n_embd >> 5);
    const ulong row_nb32 = ulong(nb32) * 4ul;

    device const q4_block_q8_0* wd_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const q4_block_q8_0* wi_b = reinterpret_cast<device const q4_block_q8_0*>(a.p[1]);
    device const float4* xn4_base =
        reinterpret_cast<device const float4*>(static_cast<device const float*>(a.p[2])) + ulong(c) * ulong(n_embd >> 2);
    device const q4_block_q8_0* wr = (wi_b != nullptr && row >= hc_lr)
                                         ? (wi_b + ulong(row - hc_lr) * row_nb32 + ulong(c) * ulong(nb32))
                                         : (wd_b + ulong(row) * row_nb32 + ulong(c) * ulong(nb32));

    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 64u) {
        if (blk + 32u < nb32) {
            device const q4_block_q8_0* b0 = wr + ulong(blk);
            device const q4_block_q8_0* b1 = wr + ulong(blk + 32u);
            device const packed_ushort4* qp0 = reinterpret_cast<device const packed_ushort4*>(b0->qs);
            device const packed_ushort4* qp1 = reinterpret_cast<device const packed_ushort4*>(b1->qs);
            const float dw0 = float(b0->d);
            const ushort4 u00 = ushort4(qp0[0]), u01 = ushort4(qp0[1]);
            const ushort4 u02 = ushort4(qp0[2]), u03 = ushort4(qp0[3]);
            const float dw1 = float(b1->d);
            const ushort4 u10 = ushort4(qp1[0]), u11 = ushort4(qp1[1]);
            const ushort4 u12 = ushort4(qp1[2]), u13 = ushort4(qp1[3]);
            device const float4* xp0 = xn4_base + ulong(blk) * 8ul;
            const float s0 = dot(float4(as_type<char4>(u00.xy)), xp0[0])
                           + dot(float4(as_type<char4>(u00.zw)), xp0[1])
                           + dot(float4(as_type<char4>(u01.xy)), xp0[2])
                           + dot(float4(as_type<char4>(u01.zw)), xp0[3])
                           + dot(float4(as_type<char4>(u02.xy)), xp0[4])
                           + dot(float4(as_type<char4>(u02.zw)), xp0[5])
                           + dot(float4(as_type<char4>(u03.xy)), xp0[6])
                           + dot(float4(as_type<char4>(u03.zw)), xp0[7]);
            acc = fma(dw0, s0, acc);
            device const float4* xp1 = xp0 + 256ul;
            const float s1 = dot(float4(as_type<char4>(u10.xy)), xp1[0])
                           + dot(float4(as_type<char4>(u10.zw)), xp1[1])
                           + dot(float4(as_type<char4>(u11.xy)), xp1[2])
                           + dot(float4(as_type<char4>(u11.zw)), xp1[3])
                           + dot(float4(as_type<char4>(u12.xy)), xp1[4])
                           + dot(float4(as_type<char4>(u12.zw)), xp1[5])
                           + dot(float4(as_type<char4>(u13.xy)), xp1[6])
                           + dot(float4(as_type<char4>(u13.zw)), xp1[7]);
            acc = fma(dw1, s1, acc);
        } else {
            device const q4_block_q8_0* b0 = wr + ulong(blk);
            device const packed_ushort4* qp0 = reinterpret_cast<device const packed_ushort4*>(b0->qs);
            const float dw0 = float(b0->d);
            const ushort4 u00 = ushort4(qp0[0]), u01 = ushort4(qp0[1]);
            const ushort4 u02 = ushort4(qp0[2]), u03 = ushort4(qp0[3]);
            device const float4* xp0 = xn4_base + ulong(blk) * 8ul;
            const float s0 = dot(float4(as_type<char4>(u00.xy)), xp0[0])
                           + dot(float4(as_type<char4>(u00.zw)), xp0[1])
                           + dot(float4(as_type<char4>(u01.xy)), xp0[2])
                           + dot(float4(as_type<char4>(u01.zw)), xp0[3])
                           + dot(float4(as_type<char4>(u02.xy)), xp0[4])
                           + dot(float4(as_type<char4>(u02.zw)), xp0[5])
                           + dot(float4(as_type<char4>(u03.xy)), xp0[6])
                           + dot(float4(as_type<char4>(u03.zw)), xp0[7]);
            acc = fma(dw0, s0, acc);
        }
    }

    const float ws = simd_sum(acc);
    if (lane == 0u) s_st[c] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float tot = (s_st[0] + s_st[1]) + (s_st[2] + s_st[3]);
        if (row < hc_lr) {
            const float v = tot * 0.25f;
            static_cast<device float*>(a.p[3])[row] = v * q4_sig(v);
        } else if (a.p[4] != nullptr) {
            static_cast<device float*>(a.p[4])[row - hc_lr] = tot;
        }
    }
}

// Kernel 2C: 4-stream-parallel 2-block pipelined Q8_0 GR up reading FP32 lo_buf + SLC-hot xn_f (rows == 1).
// Grid: {n_embd / 32, 1, 1}, Threads: 512 (16 warps: 4 streams x 4 channel groups x 8 channels/warp x 4 lanes/ch).
template <bool QUANT>
[[max_total_threads_per_threadgroup(512)]]
kernel void q4_gr_up_q8_0_v2_r1_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 slo4[64];
    threadgroup float s_out[4][32];

    const int n_embd = a.n[0];
    const int c0 = int(tg) * 32;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    device const q4_block_q8_0* w_up = reinterpret_cast<device const q4_block_q8_0*>(a.p[0]);
    device const float4* lo4 = reinterpret_cast<device const float4*>(a.p[1]);
    device const float* xn_f = static_cast<device const float*>(a.p[2]);
    device float* out_mixed = static_cast<device float*>(a.p[3]);

    if (tid < 64u) slo4[tid] = lo4[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s = sg >> 2u;
    const uint wg = sg & 3u;
    const uint ch = wg * 8u + (lane >> 2u);
    const uint li = lane & 3u;
    const int col = c0 + int(ch);
    const ulong r = ulong(s) * ulong(n_embd) + ulong(col);
    device const q4_block_q8_0* br = w_up + r * 8ul;
    device const q4_block_q8_0* b0 = br + ulong(li);
    device const q4_block_q8_0* b1 = br + ulong(li + 4u);
    device const packed_ushort4* qp0 = reinterpret_cast<device const packed_ushort4*>(b0->qs);
    device const packed_ushort4* qp1 = reinterpret_cast<device const packed_ushort4*>(b1->qs);
    const float dw0 = float(b0->d);
    const ushort4 u00 = ushort4(qp0[0]), u01 = ushort4(qp0[1]);
    const ushort4 u02 = ushort4(qp0[2]), u03 = ushort4(qp0[3]);
    const float dw1 = float(b1->d);
    const ushort4 u10 = ushort4(qp1[0]), u11 = ushort4(qp1[1]);
    const ushort4 u12 = ushort4(qp1[2]), u13 = ushort4(qp1[3]);

    const uint k0 = li * 8u;
    const uint k1 = (li + 4u) * 8u;
    const float s0 = dot(float4(as_type<char4>(u00.xy)), slo4[k0 + 0u])
                   + dot(float4(as_type<char4>(u00.zw)), slo4[k0 + 1u])
                   + dot(float4(as_type<char4>(u01.xy)), slo4[k0 + 2u])
                   + dot(float4(as_type<char4>(u01.zw)), slo4[k0 + 3u])
                   + dot(float4(as_type<char4>(u02.xy)), slo4[k0 + 4u])
                   + dot(float4(as_type<char4>(u02.zw)), slo4[k0 + 5u])
                   + dot(float4(as_type<char4>(u03.xy)), slo4[k0 + 6u])
                   + dot(float4(as_type<char4>(u03.zw)), slo4[k0 + 7u]);
    const float s1 = dot(float4(as_type<char4>(u10.xy)), slo4[k1 + 0u])
                   + dot(float4(as_type<char4>(u10.zw)), slo4[k1 + 1u])
                   + dot(float4(as_type<char4>(u11.xy)), slo4[k1 + 2u])
                   + dot(float4(as_type<char4>(u11.zw)), slo4[k1 + 3u])
                   + dot(float4(as_type<char4>(u12.xy)), slo4[k1 + 4u])
                   + dot(float4(as_type<char4>(u12.zw)), slo4[k1 + 5u])
                   + dot(float4(as_type<char4>(u13.xy)), slo4[k1 + 6u])
                   + dot(float4(as_type<char4>(u13.zw)), slo4[k1 + 7u]);
    float acc = fma(dw1, s1, dw0 * s0);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (li == 0u) {
        const float xv = xn_f[ulong(s) * ulong(n_embd) + ulong(col)];
        s_out[s][ch] = xv * q4_sig(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = ((s_out[0][lane] + s_out[1][lane]) + (s_out[2][lane] + s_out[3][lane])) * 0.25f;
        out_mixed[ulong(c0) + ulong(lane)] = v;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[4]);
            q8_put(q_row, c0 + int(lane), v);
        }
    }
}
template [[host_name("q4_gr_up_q8_0_v2_r1_0")]] kernel decltype(q4_gr_up_q8_0_v2_r1_kernel<false>) q4_gr_up_q8_0_v2_r1_kernel<false>;
template [[host_name("q4_gr_up_q8_0_v2_r1_1")]] kernel decltype(q4_gr_up_q8_0_v2_r1_kernel<true>)  q4_gr_up_q8_0_v2_r1_kernel<true>;

// Kernel 2 (MMA): 8-warp (256 threads/TG, 512 warps across 64 cores!) 2-way stream-parallel multi-row GR up MMA.
// Reads w_up ONCE across all rows=2..8 (up to 8x less DRAM traffic!) with 2x stream concurrency.
// Grid: {n_embd / 32, 1, 1}, Threads: 256 (4 channel groups x 2 stream pairs).
template <int WTYPE, bool QUANT>
kernel void q4_gr_fused_up_r8_mma_kernel(constant Q4Args& a [[buffer(0)]],
                                         uint tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half   slo[8][264];
    threadgroup float  ssx[WTYPE == 12 ? 8 : 1][8];
    threadgroup float  out_blk[2][8][32];
    threadgroup float4 s_rs[8];
    threadgroup float4 s_gw[8];

    const int n_embd = a.n[0];
    const int hc_lr = a.n[2];
    const int rows = a.n[3];
    const int n_out = a.n[4];
    const float eps = a.f[0];
    const int c0 = int(tg) * 32;

    device const uchar* w_up = static_cast<device const uchar*>(a.p[0]);
    device const float* part_buf = static_cast<device const float*>(a.p[1]);
    device const float* ssg_buf = static_cast<device const float*>(a.p[2]);
    device float* r_io = static_cast<device float*>(a.p[3]);
    device const float* block_out = static_cast<device const float*>(a.p[4]);
    device const float* prev_inj = static_cast<device const float*>(a.p[5]);
    device const float* w_norm = static_cast<device const float*>(a.p[6]);
    device float* out_mixed = static_cast<device float*>(a.p[7]);
    device float* out_inj = static_cast<device float*>(a.p[9]);
    const bool apply = (block_out != nullptr);

    const uint sg = tid >> 5u;
    const uint ch_sg = sg & 3u;
    const uint st_sg = sg >> 2u;
    const uint lane = tid & 31u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    const uint sub_in_sg = lane >> 3u;
    const uint k4 = lane & 7u;
    const uint perm_base = (WTYPE == 14) ? (((k4 & 4u) << 2u) | ((k4 & 3u) << 1u))
                                         : (((k4 & 1u) << 4u) | (k4 & 6u));

    if (tid < uint(rows)) {
        const float4 ss4 = float4(*reinterpret_cast<device const packed_float4*>(ssg_buf + ulong(tid) * 4ul));
        s_rs[tid] = rsqrt(ss4 / float(n_embd) + float4(eps));
        if (apply) {
            const float4 pi4 = float4(*reinterpret_cast<device const packed_float4*>(prev_inj + ulong(tid) * 4ul));
            s_gw[tid] = 2.0f * q4_sig4(pi4 * 0.25f);
        }
    }
    if (tg == 0u && out_inj != nullptr && tid < uint(rows) * 4u) {
        const uint t = tid >> 2u, s = tid & 3u;
        const float4 p4 = float4(*reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(hc_lr) + ulong(s)) * 4ul));
        out_inj[ulong(t) * 4ul + ulong(s)] = (p4.x + p4.y) + (p4.z + p4.w);
    }

    const uint total_blks = uint(rows) * 8u;
    for (uint idx = sg * 4u + sub_in_sg; idx < total_blks; idx += 32u) {
        const uint t = idx >> 3u, sub = idx & 7u;
        const uint k0 = sub * 32u + k4 * 4u;
        device const packed_float4* pb = reinterpret_cast<device const packed_float4*>(
            part_buf + (ulong(t) * ulong(n_out) + ulong(k0)) * 4ul);
        const float4 p0 = float4(pb[0]), p1 = float4(pb[1]), p2 = float4(pb[2]), p3 = float4(pb[3]);
        const float v0 = ((p0.x + p0.y) + (p0.z + p0.w)) * 0.25f;
        const float v1 = ((p1.x + p1.y) + (p1.z + p1.w)) * 0.25f;
        const float v2 = ((p2.x + p2.y) + (p2.z + p2.w)) * 0.25f;
        const float v3 = ((p3.x + p3.y) + (p3.z + p3.w)) * 0.25f;
        const float y0 = v0 * q4_sig(v0);
        const float y1 = v1 * q4_sig(v1);
        const float y2 = v2 * q4_sig(v2);
        const float y3 = v3 * q4_sig(v3);
        const half4 hv = half4(clamp(float4(y0, y1, y2, y3), float4(-kHalfMax), float4(kHalfMax)));
        const uint sb = sub * 32u + perm_base;
        *reinterpret_cast<threadgroup half2*>(&slo[t][sb])      = hv.xy;
        *reinterpret_cast<threadgroup half2*>(&slo[t][sb + 8u]) = hv.zw;
        if (WTYPE == 12) {
            float sv = (y0 + y1) + (y2 + y3);
            sv += simd_shuffle_xor(sv, 1);
            sv += simd_shuffle_xor(sv, 2);
            sv += simd_shuffle_xor(sv, 4);
            if (k4 == 0u) ssx[sub][t] = sv;
        }
    }
    for (uint t = uint(rows); t < 8u; ++t) {
        slo[t][tid] = half(0);
        if (WTYPE == 12 && tid < 8u) ssx[tid][t] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int o_ch = c0 + int(ch_sg * 8u + fm);
    const bool r0_ok = (int(fn) < rows);
    const bool r1_ok = (int(fn + 1u) < rows);
    const float bo0 = (apply && r0_ok) ? block_out[ulong(fn) * ulong(n_embd) + ulong(o_ch)] : 0.0f;
    const float bo1 = (apply && r1_ok) ? block_out[ulong(fn + 1u) * ulong(n_embd) + ulong(o_ch)] : 0.0f;
    float mean0 = 0.0f, mean1 = 0.0f;

    for (uint ds = 0u; ds < 2u; ++ds) {
        const uint s = st_sg * 2u + ds;
        const ulong w_row_idx = ulong(s) * ulong(n_embd) + ulong(o_ch);
        float gate0 = 0.0f, gate1 = 0.0f;

        if (WTYPE == 8) {
            const uint q_lane_off = fn * 4u;
            device const q4_block_q8_0* br = reinterpret_cast<device const q4_block_q8_0*>(w_up) + w_row_idx * 8ul;
#pragma clang loop unroll(full)
            for (int sub = 0; sub < 8; ++sub) {
                const uint kbase = uint(sub * 32);
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, &slo[0][kbase + 0u],  264, ulong2(0, 0), true);
                simdgroup_load(B1, &slo[0][kbase + 8u],  264, ulong2(0, 0), true);
                simdgroup_load(B2, &slo[0][kbase + 16u], 264, ulong2(0, 0), true);
                simdgroup_load(B3, &slo[0][kbase + 24u], 264, ulong2(0, 0), true);
                device const q4_block_q8_0* blk = br + sub;
                const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->qs + q_lane_off));
                const half4 h0 = half4(as_type<char4>(u.xy)), h1 = half4(as_type<char4>(u.zw));
                simdgroup_half8x8 A0, A1, A2, A3;
                q4_set_sg_h2(A0, h0.xy); q4_set_sg_h2(A1, h0.zw);
                q4_set_sg_h2(A2, h1.xy); q4_set_sg_h2(A3, h1.zw);
                simdgroup_float8x8 C;
                simdgroup_multiply(C, A0, B0);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                const float dw = float(blk->d);
                gate0 = fma(dw, C.thread_elements()[0], gate0);
                gate1 = fma(dw, C.thread_elements()[1], gate1);
            }
        } else if (WTYPE == 14) {
            const uint q16_off = fn * 2u;
            device const q4_block_q6_K* blk = reinterpret_cast<device const q4_block_q6_K*>(w_up) + w_row_idx;
            const float d_v = float(blk->d);
#pragma clang loop unroll(full)
            for (int p = 0; p < 2; ++p) {
#pragma clang loop unroll(full)
                for (int h16 = 0; h16 < 2; ++h16) {
                    const uint off16 = uint(h16) * 16u + q16_off;
                    const uint q0v = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + 64u * uint(p) + off16)));
                    const uint q1v = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->ql + 64u * uint(p) + 32u + off16)));
                    const uint qhv = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(blk->qh + 32u * uint(p) + off16)));
#pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        const uint sub = uint(p * 4 + q);
                        const uint kbase = sub * 32u + uint(h16) * 16u;
                        simdgroup_half8x8 B0, B1;
                        simdgroup_load(B0, &slo[0][kbase + 0u], 264, ulong2(0, 0), true);
                        simdgroup_load(B1, &slo[0][kbase + 8u], 264, ulong2(0, 0), true);
                        uint wu;
                        if (q == 0)      wu = (q0v & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4u);
                        else if (q == 1) wu = (q1v & 0x0F0F0F0Fu) | ((qhv & 0x0C0C0C0Cu) << 2u);
                        else if (q == 2) wu = ((q0v >> 4u) & 0x0F0F0F0Fu) | (qhv & 0x30303030u);
                        else             wu = ((q1v >> 4u) & 0x0F0F0F0Fu) | ((qhv & 0xC0C0C0C0u) >> 2u);
                        const half4 hv = half4(as_type<char4>(wu) - char4(32));
                        simdgroup_half8x8 A0, A1;
                        q4_set_sg_h2(A0, hv.xy); q4_set_sg_h2(A1, hv.zw);
                        simdgroup_float8x8 C;
                        simdgroup_multiply(C, A0, B0);
                        simdgroup_multiply_accumulate(C, A1, B1, C);
                        const float ds = d_v * float(blk->scales[uint(p * 8 + q * 2 + h16)]);
                        gate0 = fma(ds, C.thread_elements()[0], gate0);
                        gate1 = fma(ds, C.thread_elements()[1], gate1);
                    }
                }
            }
        } else {  // WTYPE == 12 (Q4_K)
            const uint q_lane_off = fn * 4u;
            device const q4_block_q4_K* blk = reinterpret_cast<device const q4_block_q4_K*>(w_up) + w_row_idx;
#pragma clang loop unroll(full)
            for (int gg = 0; gg < 4; ++gg) {
                float dl_lo, ml_lo, dl_hi, ml_hi;
                q4_k4_hdr_decode(blk, uint(gg), dl_lo, ml_lo, dl_hi, ml_hi);
                const uint2 qw = *reinterpret_cast<device const uint2*>(blk->qs + gg * 32 + q_lane_off);
                {
                    const uint sub = uint(2 * gg), kbase = uint(gg * 64);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &slo[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &slo[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &slo[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &slo[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const half4 h0 = half4(as_type<uchar4>(qw.x & 0x0F0F0F0Fu));
                    const half4 h1 = half4(as_type<uchar4>(qw.y & 0x0F0F0F0Fu));
                    simdgroup_half8x8 A0, A1, A2, A3;
                    q4_set_sg_h2(A0, h0.xy); q4_set_sg_h2(A1, h0.zw);
                    q4_set_sg_h2(A2, h1.xy); q4_set_sg_h2(A3, h1.zw);
                    simdgroup_float8x8 C;
                    simdgroup_multiply(C, A0, B0);
                    simdgroup_multiply_accumulate(C, A1, B1, C);
                    simdgroup_multiply_accumulate(C, A2, B2, C);
                    simdgroup_multiply_accumulate(C, A3, B3, C);
                    gate0 = fma(dl_lo, C.thread_elements()[0], fma(ml_lo, ssx[sub][fn], gate0));
                    gate1 = fma(dl_lo, C.thread_elements()[1], fma(ml_lo, ssx[sub][fn + 1u], gate1));
                }
                {
                    const uint sub = uint(2 * gg + 1), kbase = uint(gg * 64 + 32);
                    simdgroup_half8x8 B0, B1, B2, B3;
                    simdgroup_load(B0, &slo[0][kbase + 0u],  264, ulong2(0, 0), true);
                    simdgroup_load(B1, &slo[0][kbase + 8u],  264, ulong2(0, 0), true);
                    simdgroup_load(B2, &slo[0][kbase + 16u], 264, ulong2(0, 0), true);
                    simdgroup_load(B3, &slo[0][kbase + 24u], 264, ulong2(0, 0), true);
                    const half4 h0 = half4(as_type<uchar4>((qw.x >> 4u) & 0x0F0F0F0Fu));
                    const half4 h1 = half4(as_type<uchar4>((qw.y >> 4u) & 0x0F0F0F0Fu));
                    simdgroup_half8x8 A0, A1, A2, A3;
                    q4_set_sg_h2(A0, h0.xy); q4_set_sg_h2(A1, h0.zw);
                    q4_set_sg_h2(A2, h1.xy); q4_set_sg_h2(A3, h1.zw);
                    simdgroup_float8x8 C;
                    simdgroup_multiply(C, A0, B0);
                    simdgroup_multiply_accumulate(C, A1, B1, C);
                    simdgroup_multiply_accumulate(C, A2, B2, C);
                    simdgroup_multiply_accumulate(C, A3, B3, C);
                    gate0 = fma(dl_hi, C.thread_elements()[0], fma(ml_hi, ssx[sub][fn], gate0));
                    gate1 = fma(dl_hi, C.thread_elements()[1], fma(ml_hi, ssx[sub][fn + 1u], gate1));
                }
            }
        }

        const float wn_val = w_norm[w_row_idx];
        if (r0_ok) {
            const ulong r_idx = (ulong(fn) * 4ul + ulong(s)) * ulong(n_embd) + ulong(o_ch);
            float rv = r_io[r_idx];
            if (apply) {
                rv = fma(bo0, s_gw[fn][s], rv);
                r_io[r_idx] = rv;
            }
            mean0 = fma((rv * s_rs[fn][s]) * wn_val, q4_sig(gate0), mean0);
        }
        if (r1_ok) {
            const ulong r_idx = (ulong(fn + 1u) * 4ul + ulong(s)) * ulong(n_embd) + ulong(o_ch);
            float rv = r_io[r_idx];
            if (apply) {
                rv = fma(bo1, s_gw[fn + 1u][s], rv);
                r_io[r_idx] = rv;
            }
            mean1 = fma((rv * s_rs[fn + 1u][s]) * wn_val, q4_sig(gate1), mean1);
        }
    }

    if (r0_ok) out_blk[st_sg][fn][ch_sg * 8u + fm] = mean0;
    if (r1_ok) out_blk[st_sg][fn + 1u][ch_sg * 8u + fm] = mean1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(sg) < rows) {
        const float v = (out_blk[0][sg][lane] + out_blk[1][sg][lane]) * 0.25f;
        out_mixed[ulong(sg) * ulong(n_embd) + ulong(c0) + ulong(lane)] = v;
        if (QUANT) {
            device uchar* q_row = static_cast<device uchar*>(a.p[8]) + ulong(sg) * ulong(n_embd >> 5) * 36ul;
            q8_put(q_row, c0 + int(lane), v);
        }
    }
}

#define Q4_GR_FUSED_UP_MMA_INST(name, wt) \
    template [[host_name("q4_gr_fused_up_" #name "_r8_mma_0")]] kernel decltype(q4_gr_fused_up_r8_mma_kernel<wt, false>) q4_gr_fused_up_r8_mma_kernel<wt, false>; \
    template [[host_name("q4_gr_fused_up_" #name "_r8_mma_1")]] kernel decltype(q4_gr_fused_up_r8_mma_kernel<wt, true>)  q4_gr_fused_up_r8_mma_kernel<wt, true>;
Q4_GR_FUSED_UP_MMA_INST(q8_0, 8)
Q4_GR_FUSED_UP_MMA_INST(q6_K, 14)
Q4_GR_FUSED_UP_MMA_INST(q4_K, 12)
#undef Q4_GR_FUSED_UP_MMA_INST

// ---- 12. Multi-Sequence Batched Metal KV Store + Vectorized GQA-4 HD=256 Attention + Fused Sigmoid/Q8_1 ----
// Replaces 33 per-sequence dispatches/layer in batch=8 with 3 dispatches (kv_store + attend_seqs + join_sig_q8).

struct Q4KvSeqsArgs {
    device void* p[8];        // [0]: k/q, [1]: v/qg, [2]: at, [3]: scratch, [4]: out, [5]: q8_out, [6]: sel_ids, [7]: sel_count
    device void* k_data[32];
    device void* k_scales[32];
    device void* v_data[32];
    device void* v_scales[32];
    device const void* pfx_k_data[32];
    device const void* pfx_k_scales[32];
    device const void* pfx_v_data[32];
    device const void* pfx_v_scales[32];
    int pfx_len[32];
    int n_rows, kv_elems, n_head, n_kv, splits, is_q8, sel_cap, is_nvfp4;
    float scale;
    int head_dim;
};
static_assert(sizeof(Q4KvSeqsArgs) == 2280, "Q4KvSeqsArgs size mismatch");

// Grid: {kv_elems / 32, n_rows, 2} (z=0: K, z=1: V), Threads: 32.
kernel void q4_kv_store_seqs_kernel(constant Q4KvSeqsArgs& a [[buffer(0)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const int r = int(group.y);
    if (r >= a.n_rows) return;
    const uint blk = group.x;
    const uint col = blk * 32u + lane;
    if (int(col) >= a.kv_elems) return;
    const bool is_v = (group.z != 0u);
    long pos = static_cast<device const long*>(a.p[2])[2 * r];
    if (a.is_q8 && a.pfx_len[r] > 0) {
        if (pos < long(a.pfx_len[r])) return;
        pos -= long(a.pfx_len[r]);
    }
    device const float* src = static_cast<device const float*>(is_v ? a.p[1] : a.p[0]);
    const float x = src[ulong(r) * ulong(a.kv_elems) + ulong(col)];
    const ulong j = ulong(pos) * ulong(a.kv_elems) + ulong(col);
    if (a.is_q8) {
        const float d = simd_max(abs(x)) / 127.0f;
        device char* codes = static_cast<device char*>(is_v ? a.v_data[r] : a.k_data[r]);
        device half* scales = static_cast<device half*>(is_v ? a.v_scales[r] : a.k_scales[r]);
        codes[j] = char(d != 0.0f ? round(x / d) : 0.0f);
        if (lane == 0u) scales[j >> 5] = half(d);
    } else {
        device half* dst = static_cast<device half*>(is_v ? a.v_data[r] : a.k_data[r]);
        dst[j] = half(x);
    }
}

// Single-launch multi-sequence NVFP4-G16 K+V scatter store across up to 32 rows.
// Output bytes are 0-byte identical to q4_kv_store_nvfp4_kernel (144 B/head at head_dim == 256).
// Grid: {((head_dim + 31) / 32) * n_kv, n_rows, 2} (z=0: K, z=1: V), Threads: 32.
kernel void q4_kv_store_seqs_nvfp4_kernel(constant Q4KvSeqsArgs& a [[buffer(0)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const int r = int(group.y);
    if (r >= a.n_rows) return;
    const int head_dim = a.head_dim;
    const int n_kv = a.n_kv;
    const uint blocks_per_head = uint((head_dim + 31) >> 5);
    const int h = int(group.x / blocks_per_head);
    if (h >= n_kv) return;
    const long pos = static_cast<device const long*>(a.p[2])[2 * r];
    const long pfx = (a.pfx_len[r] > 0) ? long(a.pfx_len[r]) : 0l;
    if (pos < pfx) return;
    const uint blk = group.x % blocks_per_head;
    const uint d = blk * 32u + lane;
    const bool is_v = (group.z != 0u);

    device const float* src = static_cast<device const float*>(is_v ? a.p[1] : a.p[0]);
    const float x = (int(d) < head_dim)
                        ? src[(ulong(r) * ulong(n_kv) + ulong(h)) * ulong(head_dim) + ulong(d)]
                        : 0.0f;
    float amax = fmax(0.0f, fabs(x));
    amax = fmax(amax, simd_shuffle_xor(amax, 8u));
    amax = fmax(amax, simd_shuffle_xor(amax, 4u));
    amax = fmax(amax, simd_shuffle_xor(amax, 2u));
    amax = fmax(amax, simd_shuffle_xor(amax, 1u));

    const uchar sc = nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float inv = (sc >= 0x7Fu) ? 0.0f : kNvfp4Ue4m3Inv[sc];
    const uchar q = nvfp4_f32_to_e2m1(x * inv);
    const uchar q_hi = uchar(simd_shuffle_xor(uint(q), 1u));

    if (int(d) < head_dim) {
        const ulong phys_row = ulong(pos - pfx);
        const ulong packed_bytes = ulong(head_dim >> 1);
        const ulong head_bytes = packed_bytes + ulong(head_dim >> 4);
        device uchar* dst = static_cast<device uchar*>(is_v ? a.v_data[r] : a.k_data[r]) +
                            (phys_row * ulong(n_kv) + ulong(h)) * head_bytes;
        if ((lane & 1u) == 0u) dst[d >> 1u] = uchar(q | (q_hi << 4u));
        if ((lane & 15u) == 0u) dst[packed_bytes + ulong(d >> 4u)] = sc;
    }
}

// Multi-sequence vectorized GQA-4 split-K attention for head_dim == 256 (KV_FMT: 0=FP16, 1=Q8_0, 2=NVFP4-G16).
// Grid: {n_kv * n_gqa, n_rows, splits}, Threads: 32 * groups (groups = 4 for splits > 1, 2 for splits == 1).
template <int KV_FMT, bool HAS_COW = false>
kernel void q4_attend_seqs_256_kernel(constant Q4KvSeqsArgs& a [[buffer(0)]],
                                      threadgroup float* part [[threadgroup(0)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int t = int(group.y);
    if (t >= a.n_rows) return;
    const int per_kv = a.n_head / a.n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const ulong head0 = ulong(t) * ulong(a.n_head) + ulong(kh * per_kv + hp0);

    const long own = static_cast<device const long*>(a.p[2])[2 * t];
    long lo = 0l;
    long hi = own;
    const int splits = max(a.splits, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32l);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1l);
        lo = first;
    }
    if (lo > hi) {
        if (sg == 0u && lane == 0u) {
            for (int hp = 0; hp < nh_tile; ++hp) {
                device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                run[0] = -INFINITY;
                run[1] = 0.0f;
            }
        }
        return;
    }

    const long per = splits > 1 ? 8l : 128l;
    const uint used = uint(clamp((hi - lo + per) / per, 1l, long(groups)));
    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = (KV_FMT == 1) ? static_cast<device const char*>(a.k_data[t]) : nullptr;
    device const half* ks = (KV_FMT == 1) ? static_cast<device const half*>(a.k_scales[t]) : nullptr;
    device const char* vc = (KV_FMT == 1) ? static_cast<device const char*>(a.v_data[t]) : nullptr;
    device const half* vs = (KV_FMT == 1) ? static_cast<device const half*>(a.v_scales[t]) : nullptr;
    device const char* pfx_kc = (KV_FMT == 1) ? static_cast<device const char*>(a.pfx_k_data[t]) : nullptr;
    device const half* pfx_ks = (KV_FMT == 1) ? static_cast<device const half*>(a.pfx_k_scales[t]) : nullptr;
    device const char* pfx_vc = (KV_FMT == 1) ? static_cast<device const char*>(a.pfx_v_data[t]) : nullptr;
    device const half* pfx_vs = (KV_FMT == 1) ? static_cast<device const half*>(a.pfx_v_scales[t]) : nullptr;
    device const half* k16 = (KV_FMT == 0) ? static_cast<device const half*>(a.k_data[t]) : nullptr;
    device const half* v16 = (KV_FMT == 0) ? static_cast<device const half*>(a.v_data[t]) : nullptr;
    device const uchar* knv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.k_data[t]) : nullptr;
    device const uchar* vnv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.v_data[t]) : nullptr;
    device const uchar* knv4_pfx = (KV_FMT == 2 && HAS_COW) ? static_cast<device const uchar*>(a.pfx_k_data[t]) : nullptr;
    device const uchar* vnv4_pfx = (KV_FMT == 2 && HAS_COW) ? static_cast<device const uchar*>(a.pfx_v_data[t]) : nullptr;
    const long pfx_len = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len[t] > 0) ? long(a.pfx_len[t]) : 0l;

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
        const bool in_pfx = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && pfx_len > 0l && p < pfx_len);
        const ulong row_i = ulong(((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && pfx_len > 0l && !in_pfx) ? (p - pfx_len) : p);
        const ulong row_kv = row_i * ulong(a.n_kv) + ulong(kh);
        float4 k0, k1;
        if (KV_FMT == 1) {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            device const char* kc_src = in_pfx ? pfx_kc : kc;
            device const half* ks_src = in_pfx ? pfx_ks : ks;
            const uint2 kw = *reinterpret_cast<device const uint2*>(kc_src + off_c);
            const float ksc = float(ks_src[row_kv * 8ul + ulong(sb)]);
            k0 = float4(as_type<char4>(kw.x)) * ksc;
            k1 = float4(as_type<char4>(kw.y)) * ksc;
        } else if (KV_FMT == 2) {
            device const uchar* kbase = ((HAS_COW && in_pfx) ? knv4_pfx : knv4) + row_kv * 144ul;
            const half ksc = nvfp4_ue4m3_to_half(kbase[128u + (lane >> 1u)]);
            const uint kw = *reinterpret_cast<device const uint*>(kbase + ulong(lane * 4u));
            k0 = float4(nvfp4_unpack4_half(kw & 0xFFFFu, ksc));
            k1 = float4(nvfp4_unpack4_half(kw >> 16u, ksc));
        } else {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            k0 = float4(*reinterpret_cast<device const half4*>(k16 + off_c));
            k1 = float4(*reinterpret_cast<device const half4*>(k16 + off_c + 4ul));
        }

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * a.scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        float4 v0, v1;
        if (KV_FMT == 1) {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            device const char* vc_src = in_pfx ? pfx_vc : vc;
            device const half* vs_src = in_pfx ? pfx_vs : vs;
            const uint2 vw = *reinterpret_cast<device const uint2*>(vc_src + off_c);
            const float vsc = float(vs_src[row_kv * 8ul + ulong(sb)]);
            v0 = float4(as_type<char4>(vw.x)) * vsc;
            v1 = float4(as_type<char4>(vw.y)) * vsc;
        } else if (KV_FMT == 2) {
            device const uchar* vbase = ((HAS_COW && in_pfx) ? vnv4_pfx : vnv4) + row_kv * 144ul;
            const half vsc = nvfp4_ue4m3_to_half(vbase[128u + (lane >> 1u)]);
            const uint vw = *reinterpret_cast<device const uint*>(vbase + ulong(lane * 4u));
            v0 = float4(nvfp4_unpack4_half(vw & 0xFFFFu, vsc));
            v1 = float4(nvfp4_unpack4_half(vw >> 16u, vsc));
        } else {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            v0 = float4(*reinterpret_cast<device const half4*>(v16 + off_c));
            v1 = float4(*reinterpret_cast<device const half4*>(v16 + off_c + 4ul));
        }
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
            if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY; run[1] = denom[hp]; }
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
            threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[16];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
        if (lane == 0u) { run[0] = total > 0.0f ? top : -INFINITY; run[1] = total; }
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
        *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
    }
}
template [[host_name("q4_attend_seqs_256_f16")]]       kernel decltype(q4_attend_seqs_256_kernel<0, false>) q4_attend_seqs_256_kernel<0, false>;
template [[host_name("q4_attend_seqs_256_q8")]]        kernel decltype(q4_attend_seqs_256_kernel<1, false>) q4_attend_seqs_256_kernel<1, false>;
template [[host_name("q4_attend_seqs_256_nvfp4")]]     kernel decltype(q4_attend_seqs_256_kernel<2, false>) q4_attend_seqs_256_kernel<2, false>;
template [[host_name("q4_attend_seqs_256_nvfp4_cow")]] kernel decltype(q4_attend_seqs_256_kernel<2, true>)  q4_attend_seqs_256_kernel<2, true>;

// Multi-sequence vectorized GQA-4 split-K sparse/mixed QSA attention for head_dim == 256 (KV_FMT: 0=FP16, 1=Q8_0, 2=NVFP4-G16).
// Reads cell indices from sel_ids[t, 0..sel_count[t]-1]; feeds existing q4_attend_seqs_join_sig_q8_{0,1}.
// Grid: {n_kv * n_gqa, n_rows, splits}, Threads: 32 * groups.
template <int KV_FMT, bool HAS_COW = false>
kernel void q4_attend_seqs_256_qsa_kernel(constant Q4KvSeqsArgs& a [[buffer(0)]],
                                          threadgroup float* part [[threadgroup(0)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float sq[4][256];
    const int t = int(group.y);
    if (t >= a.n_rows) return;
    const int per_kv = a.n_head / a.n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int kh = int(group.x) / n_gqa;
    const int gt = int(group.x) % n_gqa;
    const int hp0 = gt * 4;
    const int nh_tile = min(4, per_kv - hp0);
    const ulong head0 = ulong(t) * ulong(a.n_head) + ulong(kh * per_kv + hp0);

    const int n_ids = static_cast<device const int*>(a.p[7])[t];
    long lo = 0l;
    long hi = long(n_ids) - 1l;
    const int splits = max(a.splits, 1);
    if (splits > 1) {
        const long span = max((hi - lo + long(splits)) / long(splits), 32l);
        const long first = lo + long(group.z) * span;
        hi = min(hi, first + span - 1l);
        lo = first;
    }
    if (lo > hi) {
        if (sg == 0u && lane == 0u) {
            for (int hp = 0; hp < nh_tile; ++hp) {
                device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
                run[0] = -INFINITY;
                run[1] = 0.0f;
            }
        }
        return;
    }

    const long per = splits > 1 ? 8l : 128l;
    const uint used = uint(clamp((hi - lo + per) / per, 1l, long(groups)));
    const uint tid = sg * 32u + lane;
    const uint nthreads = groups * 32u;
    for (int i = int(tid); i < nh_tile * 256; i += int(nthreads)) {
        sq[i >> 8][i & 255] = static_cast<device const float*>(a.p[0])[head0 * 256ul + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (used == 1u && sg != 0u) return;

    device const char* kc = (KV_FMT == 1) ? static_cast<device const char*>(a.k_data[t]) : nullptr;
    device const half* ks = (KV_FMT == 1) ? static_cast<device const half*>(a.k_scales[t]) : nullptr;
    device const char* vc = (KV_FMT == 1) ? static_cast<device const char*>(a.v_data[t]) : nullptr;
    device const half* vs = (KV_FMT == 1) ? static_cast<device const half*>(a.v_scales[t]) : nullptr;
    device const char* pfx_kc = (KV_FMT == 1) ? static_cast<device const char*>(a.pfx_k_data[t]) : nullptr;
    device const half* pfx_ks = (KV_FMT == 1) ? static_cast<device const half*>(a.pfx_k_scales[t]) : nullptr;
    device const char* pfx_vc = (KV_FMT == 1) ? static_cast<device const char*>(a.pfx_v_data[t]) : nullptr;
    device const half* pfx_vs = (KV_FMT == 1) ? static_cast<device const half*>(a.pfx_v_scales[t]) : nullptr;
    device const half* k16 = (KV_FMT == 0) ? static_cast<device const half*>(a.k_data[t]) : nullptr;
    device const half* v16 = (KV_FMT == 0) ? static_cast<device const half*>(a.v_data[t]) : nullptr;
    device const uchar* knv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.k_data[t]) : nullptr;
    device const uchar* vnv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.v_data[t]) : nullptr;
    device const uchar* knv4_pfx = (KV_FMT == 2 && HAS_COW) ? static_cast<device const uchar*>(a.pfx_k_data[t]) : nullptr;
    device const uchar* vnv4_pfx = (KV_FMT == 2 && HAS_COW) ? static_cast<device const uchar*>(a.pfx_v_data[t]) : nullptr;
    const int pfx_len = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len[t] > 0) ? a.pfx_len[t] : 0;
    device const int* ids_row = static_cast<device const int*>(a.p[6]) + ulong(t) * ulong(a.sel_cap);

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;
    float4 q0[4], q1[4];
    float4 acc0[4], acc1[4];
    float maximum[4], denom[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        maximum[hp] = -INFINITY;
        denom[hp] = 0.0f;
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        if (hp < nh_tile) {
            q0[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0]);
            q1[hp] = *reinterpret_cast<threadgroup const float4*>(&sq[hp][d0 + 4u]);
        } else {
            q0[hp] = float4(0.0f);
            q1[hp] = float4(0.0f);
        }
    }

    for (long p = lo + long(sg); sg < used && p <= hi; p += long(used)) {
        const int icell = ids_row[p];
        const bool in_pfx = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && pfx_len > 0 && icell < pfx_len);
        const ulong cell = ulong(((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && pfx_len > 0 && !in_pfx) ? (icell - pfx_len) : icell);
        const ulong row_kv = cell * ulong(a.n_kv) + ulong(kh);
        float4 k0, k1;
        if (KV_FMT == 1) {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            device const char* kc_src = in_pfx ? pfx_kc : kc;
            device const half* ks_src = in_pfx ? pfx_ks : ks;
            const uint2 kw = *reinterpret_cast<device const uint2*>(kc_src + off_c);
            const float ksc = float(ks_src[row_kv * 8ul + ulong(sb)]);
            k0 = float4(as_type<char4>(kw.x)) * ksc;
            k1 = float4(as_type<char4>(kw.y)) * ksc;
        } else if (KV_FMT == 2) {
            device const uchar* kbase = ((HAS_COW && in_pfx) ? knv4_pfx : knv4) + row_kv * 144ul;
            const half ksc = nvfp4_ue4m3_to_half(kbase[128u + (lane >> 1u)]);
            const uint kw = *reinterpret_cast<device const uint*>(kbase + ulong(lane * 4u));
            k0 = float4(nvfp4_unpack4_half(kw & 0xFFFFu, ksc));
            k1 = float4(nvfp4_unpack4_half(kw >> 16u, ksc));
        } else {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            k0 = float4(*reinterpret_cast<device const half4*>(k16 + off_c));
            k1 = float4(*reinterpret_cast<device const half4*>(k16 + off_c + 4ul));
        }

        float keep[4], weight[4];
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float s = simd_sum(dot(q0[hp], k0) + dot(q1[hp], k1)) * a.scale;
            const float next = max(maximum[hp], s);
            keep[hp] = exp(maximum[hp] - next);
            weight[hp] = exp(s - next);
            denom[hp] = fma(denom[hp], keep[hp], weight[hp]);
            maximum[hp] = next;
        }

        float4 v0, v1;
        if (KV_FMT == 1) {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            device const char* vc_src = in_pfx ? pfx_vc : vc;
            device const half* vs_src = in_pfx ? pfx_vs : vs;
            const uint2 vw = *reinterpret_cast<device const uint2*>(vc_src + off_c);
            const float vsc = float(vs_src[row_kv * 8ul + ulong(sb)]);
            v0 = float4(as_type<char4>(vw.x)) * vsc;
            v1 = float4(as_type<char4>(vw.y)) * vsc;
        } else if (KV_FMT == 2) {
            device const uchar* vbase = ((HAS_COW && in_pfx) ? vnv4_pfx : vnv4) + row_kv * 144ul;
            const half vsc = nvfp4_ue4m3_to_half(vbase[128u + (lane >> 1u)]);
            const uint vw = *reinterpret_cast<device const uint*>(vbase + ulong(lane * 4u));
            v0 = float4(nvfp4_unpack4_half(vw & 0xFFFFu, vsc));
            v1 = float4(nvfp4_unpack4_half(vw >> 16u, vsc));
        } else {
            const ulong off_c = row_kv * 256ul + ulong(d0);
            v0 = float4(*reinterpret_cast<device const half4*>(v16 + off_c));
            v1 = float4(*reinterpret_cast<device const half4*>(v16 + off_c + 4ul));
        }
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (hp >= nh_tile) break;
            const float kp = keep[hp], wt = weight[hp];
            acc0[hp] = fma(float4(wt), v0, acc0[hp] * kp);
            acc1[hp] = fma(float4(wt), v1, acc1[hp] * kp);
        }
    }

    if (used == 1u) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
            if (lane == 0u) { run[0] = denom[hp] > 0.0f ? maximum[hp] : -INFINITY; run[1] = denom[hp]; }
            *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(acc0[hp]);
            *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(acc1[hp]);
        }
        return;
    }

    threadgroup float* m = part;
    threadgroup float* l = part + nh_tile * used;
    threadgroup float* v = part + ((2u * uint(nh_tile) * used + 3u) & ~3u);
    if (sg < used) {
        for (int hp = 0; hp < nh_tile; ++hp) {
            if (lane == 0u) { m[ulong(hp) * used + sg] = maximum[hp]; l[ulong(hp) * used + sg] = denom[hp]; }
            threadgroup float* vp = v + (ulong(hp) * used + sg) * 256ul;
            *reinterpret_cast<threadgroup float4*>(vp + d0)      = acc0[hp];
            *reinterpret_cast<threadgroup float4*>(vp + d0 + 4u) = acc1[hp];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hp = int(sg); hp < nh_tile; hp += int(groups)) {
        float top = -INFINITY, total = 0.0f;
        float w[16];
        for (uint g = 0u; g < used; ++g) top = max(top, m[ulong(hp) * used + g]);
        for (uint g = 0u; g < used; ++g) {
            const float lg = l[ulong(hp) * used + g];
            w[g] = lg > 0.0f ? exp(m[ulong(hp) * used + g] - top) : 0.0f;
            total += lg * w[g];
        }
        device float* run = static_cast<device float*>(a.p[3]) + ((head0 + ulong(hp)) * ulong(splits) + ulong(group.z)) * 258ul;
        if (lane == 0u) { run[0] = total > 0.0f ? top : -INFINITY; run[1] = total; }
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (uint g = 0u; g < used; ++g) {
            if (w[g] != 0.0f) {
                threadgroup const float* vp = v + (ulong(hp) * used + g) * 256ul;
                s0 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0),      w[g], s0);
                s1 = fma(*reinterpret_cast<threadgroup const float4*>(vp + d0 + 4u), w[g], s1);
            }
        }
        *reinterpret_cast<device packed_float4*>(run + 2u + d0)      = packed_float4(s0);
        *reinterpret_cast<device packed_float4*>(run + 2u + d0 + 4u) = packed_float4(s1);
    }
}
template [[host_name("q4_attend_seqs_256_qsa_f16")]]       kernel decltype(q4_attend_seqs_256_qsa_kernel<0, false>) q4_attend_seqs_256_qsa_kernel<0, false>;
template [[host_name("q4_attend_seqs_256_qsa_q8")]]        kernel decltype(q4_attend_seqs_256_qsa_kernel<1, false>) q4_attend_seqs_256_qsa_kernel<1, false>;
template [[host_name("q4_attend_seqs_256_qsa_nvfp4")]]     kernel decltype(q4_attend_seqs_256_qsa_kernel<2, false>) q4_attend_seqs_256_qsa_kernel<2, false>;
template [[host_name("q4_attend_seqs_256_qsa_nvfp4_cow")]] kernel decltype(q4_attend_seqs_256_qsa_kernel<2, true>)  q4_attend_seqs_256_qsa_kernel<2, true>;

// Fused split-K attention merge + output sigmoid gate + optional Q8_1 quantization (head_dim == 256).
// Grid: {n_head, n_rows, 1}, Threads: 256 (1 thread per dim element -> 8 SIMD groups = 8 Q8_1 blocks).
template <bool QUANT>
kernel void q4_attend_seqs_join_sig_q8_kernel(constant Q4KvSeqsArgs& a [[buffer(0)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint d [[thread_index_in_threadgroup]]) {
    const int h = int(group.x);
    const int t = int(group.y);
    const int splits = max(a.splits, 1);
    device const float* run = static_cast<device const float*>(a.p[3]) + (ulong(t) * ulong(a.n_head) + ulong(h)) * ulong(splits) * 258ul;
    float top = -INFINITY, total = 0.0f;
    float w[32];
    for (int s = 0; s < splits; ++s) top = max(top, run[s * 258]);
    for (int s = 0; s < splits; ++s) {
        const float den = run[s * 258 + 1];
        const float ws = den > 0.0f ? exp(run[s * 258] - top) : 0.0f;
        w[s] = ws;
        total += den * ws;
    }
    const float inv_total = total > 0.0f ? 1.0f / total : 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        if (w[s] != 0.0f) sum = fma(run[s * 258 + 2 + int(d)], w[s], sum);
    }
    float val = sum * inv_total;
    device const float* qg = static_cast<device const float*>(a.p[1]);
    if (qg != nullptr) {
        const ulong g_i = (ulong(t) * ulong(a.n_head) + ulong(h)) * 512ul + 256ul + ulong(d);
        val = val / (1.0f + exp(-qg[g_i]));
    }
    if (QUANT) {
        const int d_inner = a.n_head * 256;
        device uchar* q8 = static_cast<device uchar*>(a.p[5]) + ulong(t) * ulong(d_inner >> 5) * 36ul;
        q8_put(q8, h * 256 + int(d), val);
    } else {
        device float* out = static_cast<device float*>(a.p[4]);
        out[(ulong(t) * ulong(a.n_head) + ulong(h)) * 256ul + ulong(d)] = val;
    }
}
template [[host_name("q4_attend_seqs_join_sig_q8_0")]] kernel decltype(q4_attend_seqs_join_sig_q8_kernel<false>) q4_attend_seqs_join_sig_q8_kernel<false>;
template [[host_name("q4_attend_seqs_join_sig_q8_1")]] kernel decltype(q4_attend_seqs_join_sig_q8_kernel<true>)  q4_attend_seqs_join_sig_q8_kernel<true>;

// ---- 13. Read-Only GDN & PLE Speculative Verify + Single-Launch Commit ----
// Eliminates per-layer GDN snapshot writes (~360 MiB/round) and rollback blits during DFlash2 / DMTP / Omni-Tree verify.

struct Q4GdnRoLayerMetal {
    device float* past;
    device float* state;
    device float* raw_qkv;
    device float* qkv;
    device float* alpha;
    device float* beta;
};

kernel void q4_ple_conv_res_ro_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    if (int(c) >= channels) return;
    const int conv_k = a.n[1];
    const int dil = a.n[2];
    const int rows = a.n[3];
    const int hlen = (conv_k - 1) * dil;

    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated = static_cast<device const float*>(a.p[1]);
    device const float* w_conv = static_cast<device const float*>(a.p[2]);
    device const float* hist = static_cast<device const float*>(a.p[3]);
    device float* ro_in = static_cast<device float*>(a.p[4]);
    device float* hidden = static_cast<device float*>(a.p[5]);

    float h[16];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    for (int t = 0; t < rows; ++t) {
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fma(h[k * dil], wc[k], sum);
        sum = fma(x_cur, wc[conv_k - 1], sum);
        hidden[idx] += gated[idx] + sum * q4_sig(sum);
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

kernel void q4_ple_hist_commit_kernel(constant Q4Args& a [[buffer(0)]],
                                      uint c [[thread_position_in_grid]]) {
    const int channels = a.n[0];
    if (int(c) >= channels) return;
    const int hlen = a.n[1];
    const int n_keep = a.n[2];
    const bool use_path = (a.n[3] != 0);

    device const float* ro_in = static_cast<device const float*>(a.p[0]);
    device float* hist = static_cast<device float*>(a.p[1]);

    float h[16];
    device float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? q4_path_at(a.stride, a.kv_rs, step) : step;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = ro_in[ulong(row) * ulong(channels) + ulong(c)];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

kernel void q4_gdn_conv_l2_gates_ro_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint b [[threadgroup_position_in_grid]],
                                           uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.n[0];
    const int v_heads = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const float eps = a.f[0];
    const int conv_heads = 2 * k_heads + v_heads;

    if (int(b) == conv_heads) {
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[6]);
        device float* beta_out = static_cast<device float*>(a.p[7]);
        device const float* dt = static_cast<device const float*>(a.p[8]);
        device const float* a_vec = static_cast<device const float*>(a.p[9]);
        const int total = rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    threadgroup float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * s_dim + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device const float* st = static_cast<device const float*>(a.p[3]) + ulong(c) * 3ul;
    device float* ro_raw_qkv = static_cast<device float*>(a.p[4]);
    device float* qkv_out = static_cast<device float*>(a.p[5]);

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        ro_raw_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = v;
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_128_kernel_t(constant Q4Args& a [[buffer(0)]],
                                             uint tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int rows = a.n[3];
    const int per_head = 32;
    const int h = int(tg) / per_head;
    const int hk = h % k_heads;
    const int j = (int(tg) % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[5]);
    device const float* decay = static_cast<device const float*>(a.p[6]);
    device const float* share = static_cast<device const float*>(a.p[7]);
    device const float* s = static_cast<device const float*>(a.p[10]);
    device float* out = static_cast<device float*>(a.p[11]);

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + lane + uint(k) * 32u);

    for (int row = 0; row < rows; ++row) {
        device const float* x = qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k] = x[ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        }
        const float v = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(dc * c[k], kk[k], sk);
        sk = simd_sum(sk);
        const float delta = (v - sk) * sh;

        float o = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_128_kernel_t<true>) q4_gdn_state_reg_ro_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_128_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_128_kernel_t<false>) q4_gdn_state_reg_ro_128_kernel_t<false>;
#endif

template <bool STATE_BF16>
kernel void q4_gdn_commit_all_layers_kernel_t(constant Q4Args& a [[buffer(0)]],
                                              uint2 tg [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    device const Q4GdnRoLayerMetal* layers = static_cast<device const Q4GdnRoLayerMetal*>(a.p[0]);
    const Q4GdnRoLayerMetal info = layers[tg.y];
    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int n_keep = a.n[3];
    const int state_blocks = a.n[4];
    const bool use_path = (a.n[5] != 0);

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + int(tid);
        device float* st = info.past + ulong(c) * 3ul;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? q4_path_at(a.stride, a.kv_rs, step) : step;
            const float v = info.raw_qkv[ulong(row) * ulong(conv_dim) + ulong(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int per_head = 32;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(info.state, mine + lane + uint(k) * 32u);

    for (int step = 0; step < n_keep; ++step) {
        const int row = use_path ? q4_path_at(a.stride, a.kv_rs, step) : step;
        device const float* x = info.qkv + ulong(row) * row_n;
        float ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) ka[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = info.alpha[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) c[k] = fma(da, c[k], ka[k] * delta);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(info.state, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_commit_all_layers_kernel_bf16")]]
kernel decltype(q4_gdn_commit_all_layers_kernel_t<true>) q4_gdn_commit_all_layers_kernel_t<true>;
#else
template [[host_name("q4_gdn_commit_all_layers_kernel")]]
kernel decltype(q4_gdn_commit_all_layers_kernel_t<false>) q4_gdn_commit_all_layers_kernel_t<false>;
#endif
// ---- Lattice-DDTree (B <= 8) Native Metal Kernels (unified with Track 2) ----

struct MetalPolyTreeSpec {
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


struct MetalKvCompactLayer {
    device void* k_primary;
    device void* v_primary;
    device void* k_aux;
    device void* v_aux;
    device void* k_q4;
    device void* v_q4;
};


kernel void q4_ple_conv_res_ro_tree_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint gid [[thread_position_in_grid]]) {
    const int channels = a.n[0], conv_k = a.n[1], dil = a.n[2], rows = a.n[3];
    const int c = int(gid);
    if (c >= channels) return;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated   = static_cast<device const float*>(a.p[1]);
    device const float* w_conv  = static_cast<device const float*>(a.p[2]);
    device const float* hist    = static_cast<device const float*>(a.p[3]);
    device float* ro_in         = static_cast<device float*>(a.p[4]);
    device float* hidden        = static_cast<device float*>(a.p[5]);
    device const MetalPolyTreeSpec* d_tree = static_cast<device const MetalPolyTreeSpec*>(a.p[6]);

    const int hlen = (conv_k - 1) * dil;
    float h[16];
    float xv[8];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < rows; ++t) {
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        xv[t] = x_cur;
        ro_in[idx] = x_cur;
    }
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    for (int t = 0; t < rows; ++t) {
        const int dep = int(d_tree->depth[t]);
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            const int lag = (conv_k - 1 - k) * dil;
            const float tap = (dep >= lag) ? xv[int(d_tree->anc[t][dep - lag])] : h[hlen + dep - lag];
            sum = fma(tap, wc[k], sum);
        }
        sum = fma(xv[t], wc[conv_k - 1], sum);
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;
    }
}


kernel void q4_tree_build_dense_sel_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint b [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    device const MetalPolyTreeSpec* d_tree = static_cast<device const MetalPolyTreeSpec*>(a.p[0]);
    device int* sel_ids                    = static_cast<device int*>(a.p[1]);
    device int* sel_count                  = static_cast<device int*>(a.p[2]);
    device const long* at                  = static_cast<device const long*>(a.p[3]);
    const int sel_cap = a.n[0];
    const int p0 = int(at ? at[0] : a.pos);
    device int* dst = sel_ids + ulong(b) * ulong(sel_cap);
    for (int k = int(tid); k < p0; k += 256) dst[k] = k;
    const int dep = int(d_tree->depth[b]);
    if (int(tid) <= dep) dst[p0 + int(tid)] = p0 + int(d_tree->anc[b][tid]);
    if (tid == 0u) sel_count[b] = p0 + dep + 1;
}

inline ushort q4_encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? ushort(0u) : ushort(1u);
    }
    const float clamped = min(sc, kHalfMax);
    return ushort(1u + uint(as_type<ushort>(half(clamped))));
}

kernel void q4_ple_conv_res_ro_tree16_kernel(constant Q4Args& a [[buffer(0)]],
                                             uint gid [[thread_position_in_grid]]) {
    const int channels = a.n[0], conv_k = a.n[1], dil = a.n[2], rows = a.n[3];
    const int c = int(gid);
    if (c >= channels) return;
    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated   = static_cast<device const float*>(a.p[1]);
    device const float* w_conv  = static_cast<device const float*>(a.p[2]);
    device const float* hist    = static_cast<device const float*>(a.p[3]);
    device float* ro_in         = static_cast<device float*>(a.p[4]);
    device float* hidden        = static_cast<device float*>(a.p[5]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[6]);

    const int hlen = (conv_k - 1) * dil;
    float h[16];
    float xv[16];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t = 0; t < rows; ++t) {
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        xv[t] = x_cur;
        ro_in[idx] = x_cur;
    }
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    const bool use_ple_anc = (conv_k == 4 && dil == 3);
    for (int t = 0; t < rows; ++t) {
        const int dep = int(d_tree->depth[t]);
        float sum = 0.0f;
        if (use_ple_anc) {
            for (int k = 0; k < 3; ++k) {
                const int pa = int(d_tree->ple_anc[t][k]);
                const float tap = (pa >= 0) ? xv[pa] : h[9 + pa];
                sum = fma(tap, wc[k], sum);
            }
        } else {
            for (int k = 0; k < conv_k - 1; ++k) {
                const int lag = (conv_k - 1 - k) * dil;
                const float tap = (dep >= lag) ? xv[int(d_tree->anc[t][dep - lag])] : h[hlen + dep - lag];
                sum = fma(tap, wc[k], sum);
            }
        }
        sum = fma(xv[t], wc[conv_k - 1], sum);
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;
    }
}

kernel void q4_tree16_build_dense_sel_kernel(constant Q4Args& a [[buffer(0)]],
                                             uint b [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[0]);
    device int* sel_ids                      = static_cast<device int*>(a.p[1]);
    device int* sel_count                    = static_cast<device int*>(a.p[2]);
    device const long* at                    = static_cast<device const long*>(a.p[3]);
    const int sel_cap = a.n[0];
    const int p0 = int(at ? at[0] : a.pos);
    const int lim0 = min(p0, sel_cap);
    device int* dst = sel_ids + ulong(b) * ulong(sel_cap);
    for (int k = int(tid); k < lim0; k += 256) dst[k] = k;
    const int dep = int(d_tree->depth[b]);
    if (int(tid) <= dep && p0 + int(tid) < sel_cap) {
        dst[p0 + int(tid)] = p0 + int(d_tree->anc[b][tid]);
    }
    if (tid == 0u) sel_count[b] = min(p0 + dep + 1, sel_cap);
}

template <typename PoolT>
inline void q4_tree16_norm_rope_store(float mean_val,
                                      device const float* w_k_norm,
                                      device PoolT* dst,
                                      threadgroup float* s_vec,
                                      threadgroup float* s_part,
                                      uint d, int idx_dim, int n_rot,
                                      long turn_first, float theta_scale, float eps) {
    const float ss = simd_sum(mean_val * mean_val);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = mean_val * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_rot = uint(n_rot) >> 1u;
    if (d < half_rot) {
        const float theta = float(turn_first) * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        store_pool_val(dst, d, x0 * c - x1 * s);
        store_pool_val(dst, d + half_rot, x0 * s + x1 * c);
    } else if (int(d) >= n_rot) {
        store_pool_val(dst, d, s_vec[d]);
    }
}

kernel void q4_tree16_idx_stash_pool_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint u_row [[threadgroup_position_in_grid]],
                                            uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int u = int(u_row);
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int rows = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];
    if (u >= rows || int(d) >= idx_dim) return;

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device const float* ring = static_cast<device const float*>(a.p[2]);
    device float* ro_kraw_dst = static_cast<device float*>(a.p[3]);
    device float* spec_pool_dst = static_cast<device float*>(a.p[4]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[5]);
    device const long* at = static_cast<device const long*>(a.p[6]);
    device long* tree_at_out = static_cast<device long*>(a.p[7]);

    ro_kraw_dst[ulong(u) * ulong(idx_dim) + ulong(d)] = idx_kraw[ulong(u) * ulong(idx_dim) + ulong(d)];

    const long p0 = at ? at[0] : a.pos;
    const long t0 = at ? at[1] : a.turn0;
    const int dep = int(d_tree->depth[u]);
    if (tree_at_out && d == 0u) {
        tree_at_out[2 * u] = p0 + long(dep);
        tree_at_out[2 * u + 1] = t0 + long(dep);
    }
    if (!spec_pool_dst) return;

    const long p_u = p0 + long(dep);
    if (p_u < long(idx_block - 1) || (p_u % long(idx_block)) != long(idx_block - 1)) return;

    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_u - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (idx_kraw + ulong(int(d_tree->anc[u][pk - p0])) * ulong(idx_dim))
            : (ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim));
        sum += src[d];
    }
    const long turn_first = t0 + long(dep) - long(idx_block - 1);
    q4_tree16_norm_rope_store(sum * (1.0f / float(idx_block)), w_k_norm,
                              spec_pool_dst + ulong(u) * ulong(idx_dim),
                              s_vec, s_part, d, idx_dim, n_rot, turn_first, theta_scale, eps);
}

template <bool U16_OUT>
kernel void q4_tree16_qsa_score_spec_tmpl(constant Q4Args& a [[buffer(0)]],
                                          uint b [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    const int u = int(b);
    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_dim = a.n[3];
    const int idx_block = a.n[4];
    const bool aligned16 = (a.n[5] != 0);
    const int rows = a.n[6];
    if (u >= rows) return;

    device const float* idx_q = static_cast<device const float*>(a.p[0]);
    device const float* spec_pool = static_cast<device const float*>(a.p[1]);
    device float* score_f32 = static_cast<device float*>(a.p[2]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[3]);
    device const long* at = static_cast<device const long*>(a.p[4]);

    const long p0 = at ? at[0] : a.pos;
    const int dep = int(d_tree->depth[u]);
    const long n_comm = p0 / long(idx_block);
    const long nv_u = (p0 + long(dep) + 1l) / long(idx_block);
    const long nv_cap = min(long(max_blocks), (p0 + long(rows)) / long(idx_block));
    const int n_span = int(max(0l, nv_cap - n_comm));
    if (n_span <= 0) return;

    const int w = int(tid >> 5u);
    const uint l = tid & 31u;
    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const float* qt = idx_q + ulong(u) * ulong(idx_heads * idx_dim);

    for (int s = w; s < n_span; s += 4) {
        const long blk = n_comm + long(s);
        if (blk >= long(max_blocks) || blk >= long(score_stride)) break;
        const int d_end = int((blk + 1l) * long(idx_block) - 1l - p0);
        if (blk >= nv_u || d_end < 0 || d_end > dep) {
            if (l == 0u) {
                if (U16_OUT) score_u16[ulong(u) * ulong(score_stride) + ulong(blk)] = ushort(0u);
                else score_f32[ulong(u) * ulong(score_stride) + ulong(blk)] = -INFINITY;
            }
            continue;
        }
        const int v = int(d_tree->anc[u][d_end]);
        device const float* kb = spec_pool + ulong(v) * ulong(idx_dim);
        float total = 0.0f;
        if (aligned16) {
            const float4 k4 = *reinterpret_cast<device const float4*>(kb + l * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + l * 4u);
                float d = dot(k4, q4);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h) * ulong(idx_dim);
                float d = 0.0f;
                for (int i = int(l); i < idx_dim; i += 32) d = fma(kb[i], qh[i], d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (l == 0u) {
            const float sc_val = total * inv_sqrt_d;
            if (U16_OUT) score_u16[ulong(u) * ulong(score_stride) + ulong(blk)] = q4_encode_qsa_score_u16(sc_val, false);
            else score_f32[ulong(u) * ulong(score_stride) + ulong(blk)] = sc_val;
        }
    }
}
template [[host_name("q4_tree16_qsa_score_spec_f32_kernel")]]
kernel decltype(q4_tree16_qsa_score_spec_tmpl<false>) q4_tree16_qsa_score_spec_tmpl<false>;
template [[host_name("q4_tree16_qsa_score_spec_u16_kernel")]]
kernel decltype(q4_tree16_qsa_score_spec_tmpl<true>) q4_tree16_qsa_score_spec_tmpl<true>;

kernel void q4_tree16_remap_sel_ids_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint b [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int s_has_invalid;
    const int u = int(b);
    const int sel_cap = a.n[0];
    const int rows = a.n[1];
    if (u >= rows) return;

    device int* sel_ids = static_cast<device int*>(a.p[0]);
    device int* sel_count = static_cast<device int*>(a.p[1]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[2]);
    device const long* at = static_cast<device const long*>(a.p[3]);

    if (tid == 0u) atomic_store_explicit(&s_has_invalid, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const long p0 = at ? at[0] : a.pos;
    const int dep = int(d_tree->depth[u]);
    const int cnt = min(sel_count[u], sel_cap);
    device int* dst = sel_ids + ulong(u) * ulong(sel_cap);
    for (int j = int(tid); j < cnt; j += 256) {
        const long c = long(dst[j]);
        if (c >= p0) {
            const long d = c - p0;
            if (d <= long(dep)) {
                dst[j] = int(p0 + long(int(d_tree->anc[u][d])));
            } else {
                dst[j] = -1;
                atomic_store_explicit(&s_has_invalid, 1, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u && atomic_load_explicit(&s_has_invalid, memory_order_relaxed) != 0) {
        int out_cnt = 0;
        for (int j = 0; j < cnt; ++j) {
            const int v = dst[j];
            if (v >= 0) dst[out_cnt++] = v;
        }
        sel_count[u] = out_cnt;
    }
}

template <typename PoolT>
kernel void q4_tree16_idx_commit_tmpl(constant Q4Args& a [[buffer(0)]],
                                      uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];

    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const int n_keep = a.n[3];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];
    if (n_keep <= 0 || idx_block <= 0 || int(d) >= idx_dim) return;

    device const float* kraw_src = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device float* idx_raw_ring = static_cast<device float*>(a.p[2]);
    device PoolT* idx_pool = static_cast<device PoolT*>(a.p[3]);

    const long p0 = a.pos;
    const long t0 = a.turn0;
    const long pfx_b = (a.pfx_blocks > 0) ? long(a.pfx_blocks) : 0l;
    if (pfx_b > 0 && p0 < pfx_b * long(idx_block)) return;

    for (int step = 0; step < n_keep; ++step) {
        const long p = p0 + long(step);
        if (p >= long(idx_block - 1) && (p % long(idx_block)) == long(idx_block - 1)) {
            const long b = p / long(idx_block);
            if (!(pfx_b > 0 && b < pfx_b)) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long pk = p - long(idx_block - 1 - k);
                    device const float* src;
                    if (pk >= p0) {
                        const int src_row = q4_path_at(a.stride, a.kv_rs, int(pk - p0));
                        src = kraw_src + ulong(src_row) * ulong(idx_dim);
                    } else {
                        src = idx_raw_ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim);
                    }
                    sum += src[d];
                }
                const long turn_first = t0 + long(step) - long(idx_block - 1);
                q4_tree16_norm_rope_store(sum * (1.0f / float(idx_block)), w_k_norm,
                                          idx_pool + ulong(b - pfx_b) * ulong(idx_dim),
                                          s_vec, s_part, d, idx_dim, n_rot, turn_first, theta_scale, eps);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        const int cur_row = q4_path_at(a.stride, a.kv_rs, step);
        idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + ulong(d)] =
            kraw_src[ulong(cur_row) * ulong(idx_dim) + ulong(d)];
    }
}
template [[host_name("q4_tree16_idx_commit_kernel")]]
kernel decltype(q4_tree16_idx_commit_tmpl<float>) q4_tree16_idx_commit_tmpl<float>;
template [[host_name("q4_tree16_idx_commit_f16_kernel")]]
kernel decltype(q4_tree16_idx_commit_tmpl<half>) q4_tree16_idx_commit_tmpl<half>;

kernel void q4_kv_compact_all_layers_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    device const MetalKvCompactLayer* layers = static_cast<device const MetalKvCompactLayer*>(a.p[0]);
    const MetalKvCompactLayer L = layers[gid.y];
    const int kv_mode = a.n[0], n_kv = a.n[1], head_dim = a.n[2], n_keep = a.n[3];
    const ulong tid = ulong(gid.x);
    const ulong stride = ulong(n_kv) * ulong(head_dim);
    const long pfx_len = long(a.pfx_len);
    if (pfx_len > 0l && a.pos < pfx_len) return;
    const long pos0 = (pfx_len > 0l) ? (a.pos - pfx_len) : a.pos;

    if (kv_mode == 0) {
        if (tid >= stride) return;
        device ushort* kp = static_cast<device ushort*>(L.k_primary);
        device ushort* vp = static_cast<device ushort*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = q4_path_at(a.stride, a.kv_rs, step);
            if (src == step) continue;
            kp[ulong(pos0 + step) * stride + tid] = kp[ulong(pos0 + src) * stride + tid];
            vp[ulong(pos0 + step) * stride + tid] = vp[ulong(pos0 + src) * stride + tid];
        }
    } else if (kv_mode == 1 || kv_mode == 3) {
        const ulong cs = a.v_rs ? a.v_rs : stride;
        const ulong ss = cs >> 5u;
        const ulong nb = stride >> 5u;
        if (tid < stride) {
            device char* kc = static_cast<device char*>(L.k_primary);
            device char* vc = static_cast<device char*>(L.v_primary);
            for (int step = 1; step < n_keep; ++step) {
                const int src = q4_path_at(a.stride, a.kv_rs, step);
                if (src == step) continue;
                kc[ulong(pos0 + step) * cs + tid] = kc[ulong(pos0 + src) * cs + tid];
                vc[ulong(pos0 + step) * cs + tid] = vc[ulong(pos0 + src) * cs + tid];
            }
        }
        if (tid < nb) {
            device ushort* ks = static_cast<device ushort*>(L.k_aux);
            device ushort* vs = static_cast<device ushort*>(L.v_aux);
            for (int step = 1; step < n_keep; ++step) {
                const int src = q4_path_at(a.stride, a.kv_rs, step);
                if (src == step) continue;
                ks[ulong(pos0 + step) * ss + tid] = ks[ulong(pos0 + src) * ss + tid];
                vs[ulong(pos0 + step) * ss + tid] = vs[ulong(pos0 + src) * ss + tid];
            }
            if (kv_mode == 3 && L.k_q4 && L.v_q4) {
                device uchar* kq = static_cast<device uchar*>(L.k_q4);
                device uchar* vq = static_cast<device uchar*>(L.v_q4);
                for (int step = 1; step < n_keep; ++step) {
                    const int src = q4_path_at(a.stride, a.kv_rs, step);
                    if (src == step) continue;
                    const ulong dst_off = (ulong(pos0 + step) * nb + tid) * 18ul;
                    const ulong src_off = (ulong(pos0 + src) * nb + tid) * 18ul;
                    for (ulong b = 0; b < 18ul; ++b) {
                        kq[dst_off + b] = kq[src_off + b];
                        vq[dst_off + b] = vq[src_off + b];
                    }
                }
            }
        }
    } else if (kv_mode == 2) {
        const ulong row_b = ulong(n_kv) * (ulong(head_dim >> 1) + ulong(head_dim >> 4));
        if (tid >= row_b) return;
        device uchar* kp = static_cast<device uchar*>(L.k_primary);
        device uchar* vp = static_cast<device uchar*>(L.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = q4_path_at(a.stride, a.kv_rs, step);
            if (src == step) continue;
            kp[ulong(pos0 + step) * row_b + tid] = kp[ulong(pos0 + src) * row_b + tid];
            vp[ulong(pos0 + step) * row_b + tid] = vp[ulong(pos0 + src) * row_b + tid];
        }
    }
}

kernel void q4_compact_rows_f32_kernel(constant Q4Args& a [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    const ulong row_floats = a.v_rs;
    const ulong i = ulong(gid);
    if (i >= row_floats) return;
    const int n_keep = a.n[0];
    device float* buf = static_cast<device float*>(a.p[0]);
    for (int step = 1; step < n_keep; ++step) {
        const int src = q4_path_at(a.stride, a.kv_rs, step);
        if (src == step) continue;
        buf[ulong(step) * row_floats + i] = buf[ulong(src) * row_floats + i];
    }
}


kernel void q4_gdn_conv_l2_gates_ro_tree_kernel(constant Q4Args& a [[buffer(0)]],
                                                uint b [[threadgroup_position_in_grid]],
                                                uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.n[0], k_heads = a.n[1], v_heads = a.n[2], rows = a.n[3];
    const float eps = a.f[0];
    const int conv_heads = 2 * k_heads + v_heads;
    device const float* qkv_gate   = static_cast<device const float*>(a.p[0]);
    device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
    device const float* conv_w     = static_cast<device const float*>(a.p[2]);
    device const float* past       = static_cast<device const float*>(a.p[3]);
    device float* ro_raw_qkv       = static_cast<device float*>(a.p[4]);
    device float* qkv_out          = static_cast<device float*>(a.p[5]);
    device float* alpha_out        = static_cast<device float*>(a.p[6]);
    device float* beta_out         = static_cast<device float*>(a.p[7]);
    device const float* dt         = static_cast<device const float*>(a.p[8]);
    device const float* av         = static_cast<device const float*>(a.p[9]);
    device const MetalPolyTreeSpec* d_tree = static_cast<device const MetalPolyTreeSpec*>(a.p[10]);

    if (int(b) == conv_heads) {
        const int total = rows * v_heads;
        for (int at = int(d); at < total; at += 128) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * av[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    threadgroup float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * s_dim + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = 1.0f / sqrt(float(s_dim));

    device const float* wc = conv_w + ulong(c) * 4ul;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    device const float* st = past + ulong(c) * 3ul;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[8];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        vr[t] = v;
        ro_raw_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = v;
    }

    for (int t = 0; t < rows; ++t) {
        const int a0 = int(d_tree->gdn_anc[t][0]);
        const int a1 = int(d_tree->gdn_anc[t][1]);
        const int a2 = int(d_tree->gdn_anc[t][2]);
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + vr[t] * w3;
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y = y / sqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_tree_128_kernel_t(constant Q4Args& a [[buffer(0)]],
                                                  uint bx [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_branch_c[3][4][128];
    const int dim = a.n[0], n_head = a.n[1], k_heads = a.n[2], rows = a.n[3];
    device const float* qkv   = static_cast<device const float*>(a.p[0]);
    device const float* decay = static_cast<device const float*>(a.p[1]);
    device const float* share = static_cast<device const float*>(a.p[2]);
    device const float* s     = static_cast<device const float*>(a.p[3]);
    device float* out         = static_cast<device float*>(a.p[4]);
    device const MetalPolyTreeSpec* d_tree = static_cast<device const MetalPolyTreeSpec*>(a.p[5]);

    const int per_head = dim / 4;
    const int h = int(bx) / per_head, hk = h % k_heads;
    const int j = (int(bx) % per_head) * 4 + int(tid >> 5u);
    const int lane = int(tid & 31u);
    if (j >= dim) return;
    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + ulong(lane + k * 32));

    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    for (int row = 0; row < rows; ++row) {
        if (is_tree && row > 0) {
            const int par = int(d_tree->parent[row]);
            if (par != row - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                for (int k = 0; k < 4; ++k) c[k] = s_branch_c[slot][k][tid];
            }
        }
        device const float* x = qkv + ulong(row) * row_n;
        float qa[4], ka[4];
        for (int k = 0; k < 4; ++k) {
            qa[k] = x[ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
            ka[k] = x[keys + ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
        }
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = share[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fma(nv, qa[k], o);
        }
        o = simd_sum(o);
        if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[row]);
            if (bslot >= 0) {
                for (int k = 0; k < 4; ++k) s_branch_c[bslot][k][tid] = c[k];
            }
        }
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_tree_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_tree_128_kernel_t<true>) q4_gdn_state_reg_ro_tree_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_tree_128_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_tree_128_kernel_t<false>) q4_gdn_state_reg_ro_tree_128_kernel_t<false>;
#endif

kernel void q4_gdn_conv_l2_gates_ro_tree16_kernel(constant Q4Args& a [[buffer(0)]],
                                                  uint b [[threadgroup_position_in_grid]],
                                                  uint ngx [[threadgroups_per_grid]],
                                                  uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.n[0], k_heads = a.n[1], v_heads = a.n[2], rows = a.n[3];
    const float eps = a.f[0];
    const int conv_heads = 2 * k_heads + v_heads;
    device const float* qkv_gate   = static_cast<device const float*>(a.p[0]);
    device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
    device const float* conv_w     = static_cast<device const float*>(a.p[2]);
    device const float* past       = static_cast<device const float*>(a.p[3]);
    device float* ro_raw_qkv       = static_cast<device float*>(a.p[4]);
    device float* qkv_out          = static_cast<device float*>(a.p[5]);
    device float* alpha_out        = static_cast<device float*>(a.p[6]);
    device float* beta_out         = static_cast<device float*>(a.p[7]);
    device const float* dt         = static_cast<device const float*>(a.p[8]);
    device const float* av         = static_cast<device const float*>(a.p[9]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[10]);

    if (int(b) == conv_heads) {
        const int total = rows * v_heads;
        for (int at = int(d); at < total; at += 128) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * av[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    threadgroup float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = int(b) * s_dim + int(d);
    const bool is_q = (int(b) < k_heads);
    const bool is_qk = (int(b) < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    device const float* wc = conv_w + ulong(c) * 4ul;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    device const float* st = past + ulong(c) * 3ul;
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[16];
    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[ulong(t) * qg_stride + ulong(c)];
        vr[t] = v;
        ro_raw_qkv[ulong(t) * ulong(conv_dim) + ulong(c)] = v;
    }

    for (int t = 0; t < rows; ++t) {
        const int a0 = int(d_tree->gdn_anc[t][0]);
        const int a1 = int(d_tree->gdn_anc[t][1]);
        const int a2 = int(d_tree->gdn_anc[t][2]);
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + vr[t] * w3;
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(t) * ulong(conv_dim) + ulong(c)] = y;
    }

    if (int(ngx) == conv_heads && !is_qk) {
        const int h = int(b) - 2 * k_heads;
        if (h < v_heads) {
            const float dt_h = dt[h];
            const float a_h = av[h];
            for (int t = int(d); t < rows; t += s_dim) {
                device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
                const float raw_b = ba[h];
                const float raw_a = ba[v_heads + h];
                const float g = raw_a + dt_h;
                const ulong at = ulong(t) * ulong(v_heads) + ulong(h);
                alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_h);
                beta_out[at] = q4_sig(raw_b);
            }
        }
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_tree16_128_kernel_t(constant Q4Args& a [[buffer(0)]],
                                                    uint bx [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_branch_c[7][4][128];
    const int dim = a.n[0], n_head = a.n[1], k_heads = a.n[2], rows = a.n[3];
    device const float* qkv   = static_cast<device const float*>(a.p[0]);
    device const float* decay = static_cast<device const float*>(a.p[1]);
    device const float* share = static_cast<device const float*>(a.p[2]);
    device const float* s     = static_cast<device const float*>(a.p[3]);
    device float* out         = static_cast<device float*>(a.p[4]);
    device const MetalPolyTreeSpec16* d_tree = static_cast<device const MetalPolyTreeSpec16*>(a.p[5]);

    const int per_head = dim / 4;
    const int h = int(bx) / per_head, hk = h % k_heads;
    const int j = (int(bx) % per_head) * 4 + int(tid >> 5u);
    const int lane = int(tid & 31u);
    if (j >= dim) return;
    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + ulong(lane + k * 32));

    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    const int n_valid = (d_tree != nullptr) ? min(rows, int(d_tree->n)) : rows;
    for (int row = 0; row < rows; ++row) {
        if (row >= n_valid) {
            if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = 0.0f;
            continue;
        }
        if (is_tree && row > 0) {
            const int par = int(d_tree->parent[row]);
            if (par >= 0 && par != row - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                if (slot >= 0 && slot < 7) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) c[k] = s_branch_c[slot][k][tid];
                }
            }
        }
        device const float* x = qkv + ulong(row) * row_n;
        float qa[4], ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            qa[k] = x[ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
            ka[k] = x[keys + ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
        }
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = share[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fma(nv, qa[k], o);
        }
        o = simd_sum(o);
        if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[row]);
            if (bslot >= 0 && bslot < 7) {
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) s_branch_c[bslot][k][tid] = c[k];
            }
        }
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_tree16_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_tree16_128_kernel_t<true>) q4_gdn_state_reg_ro_tree16_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_tree16_128_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_tree16_128_kernel_t<false>) q4_gdn_state_reg_ro_tree16_128_kernel_t<false>;
#endif

// ---- 14. Multi-Sequence Read-Only GDN Verify + Single-Launch Commit (up to 16 seqs, total_rows <= 64) ----

kernel void q4_gdn_conv_l2_gates_ro_seqs_kernel(constant Q4GdnSeqsArgs& a [[buffer(0)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.s_dim;
    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int total_rows = a.total_rows;
    const float eps = a.eps;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(group.x);
    const int si = int(group.y);

    if (b == conv_heads) {
        if (si != 0) return;
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[4]);
        device float* beta_out = static_cast<device float*>(a.p[5]);
        device const float* dt = static_cast<device const float*>(a.p[6]);
        device const float* a_vec = static_cast<device const float*>(a.p[7]);
        const int total = total_rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    if (si >= a.n_seqs) return;
    threadgroup float part[4];
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * s_dim + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = rsqrt(float(s_dim));

    const int first = a.first[si];
    const int m = a.rows[si];
    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device const float* st = static_cast<device const float*>(a.state[si]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[3]);
    device float* ro_raw_qkv = static_cast<device float*>(a.p[9]);

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        const float v = qkv_gate[ulong(row) * qg_stride + ulong(c)];
        ro_raw_qkv[ulong(row) * ulong(conv_dim) + ulong(c)] = v;
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y *= rsqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(row) * ulong(conv_dim) + ulong(c)] = y;
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_128_seqs_kernel_t(constant Q4GdnSeqsArgs& a [[buffer(0)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int m = a.rows[si];
    const int tg = int(group.x);
    const int per_head = dim / 4;
    const int h = tg / per_head;
    const int hk = h % k_heads;
    const int j = (tg % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[3]);
    device const float* decay = static_cast<device const float*>(a.p[4]);
    device const float* share = static_cast<device const float*>(a.p[5]);
    device const float* s = static_cast<device const float*>(a.state[si]);
    device float* out = static_cast<device float*>(a.p[8]);

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + lane + uint(k) * 32u);

    for (int t = 0; t < m; ++t) {
        const int row = first + t;
        device const float* x = qkv + ulong(row) * row_n;
        float q[4], kk[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            q[k] = x[ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
            kk[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        }
        const float v = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float dc = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sh = share[ulong(row) * ulong(n_head) + ulong(h)];

        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(dc * c[k], kk[k], sk);
        sk = simd_sum(sk);
        const float delta = (v - sk) * sh;

        float o = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(dc, c[k], kk[k] * delta);
            c[k] = nv;
            o = fma(nv, q[k], o);
        }
        o = simd_sum(o);
        if (lane == 0u) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_128_seqs_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_128_seqs_kernel_t<true>) q4_gdn_state_reg_ro_128_seqs_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_128_seqs_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_128_seqs_kernel_t<false>) q4_gdn_state_reg_ro_128_seqs_kernel_t<false>;
#endif

struct Q4GdnRoSeqLayerMetal {
    ulong past_off;
    ulong state_off;
    device float* raw_qkv;
    device float* qkv;
    device float* alpha;
    device float* beta;
};

struct Q4GdnCommitSeqsArgs {
    device const Q4GdnRoSeqLayerMetal* layers;
    device float* seq_state[16];
    int first[16];
    int keep[16];
    int n_layers, n_seqs, v_heads, k_heads, state_blocks, pad0;
};

template <bool STATE_BF16>
kernel void q4_gdn_commit_seqs_all_layers_kernel_t(constant Q4GdnCommitSeqsArgs& a [[buffer(0)]],
                                                   uint3 tg [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]]) {
    const int si = int(tg.z);
    if (si >= a.n_seqs) return;
    const int n_keep = a.keep[si];
    if (n_keep <= 0) return;
    const int first = a.first[si];

    const Q4GdnRoSeqLayerMetal info = a.layers[tg.y];
    device float* base = a.seq_state[si];
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int state_blocks = a.state_blocks;
    const int bx = int(tg.x);

    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + int(tid);
        device float* st = (base + info.past_off) + ulong(c) * 3ul;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const float v = info.raw_qkv[ulong(first + step) * ulong(conv_dim) + ulong(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int per_head = 32;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);
    device float* s_base = base + info.state_off;

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s_base, mine + lane + uint(k) * 32u);

    for (int step = 0; step < n_keep; ++step) {
        const int row = first + step;
        device const float* x = info.qkv + ulong(row) * row_n;
        float ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) ka[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = info.alpha[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) c[k] = fma(da, c[k], ka[k] * delta);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(s_base, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_commit_seqs_all_layers_kernel_bf16")]]
kernel decltype(q4_gdn_commit_seqs_all_layers_kernel_t<true>) q4_gdn_commit_seqs_all_layers_kernel_t<true>;
#else
template [[host_name("q4_gdn_commit_seqs_all_layers_kernel")]]
kernel decltype(q4_gdn_commit_seqs_all_layers_kernel_t<false>) q4_gdn_commit_seqs_all_layers_kernel_t<false>;
#endif

// ---- 15. Multi-Sequence 64-Way RO-PLE / RO-GDN Commit & Generic Metal Mini-Tree (B <= 8) ----

struct Q4PleRoSeqsArgs {
    device void* p[5];       // [0] conv_in, [1] gated, [2] w_conv, [3] ro_in, [4] hidden
    device void* hist[64];
    int first[64];
    int rows[64];
    int channels;
    int conv_k;
    int dil;
    int n_seqs;
    int total_rows;
    int _pad;
};
static_assert(sizeof(Q4PleRoSeqsArgs) == 1088, "Q4PleRoSeqsArgs size mismatch");

struct Q4PleCommitItemMetal {
    device float* hist;
    device const float* ro_in;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4PleCommitItemMetal) == 24, "Q4PleCommitItemMetal size mismatch");

struct Q4GdnRoCommitItemMetal {
    device float* past;
    device float* state;
    device const float* raw_qkv;
    device const float* qkv;
    device const float* alpha;
    device const float* beta;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4GdnRoCommitItemMetal) == 56, "Q4GdnRoCommitItemMetal size mismatch");

kernel void q4_ple_conv_res_ro_seqs_kernel(constant Q4PleRoSeqsArgs& a [[buffer(0)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int si = int(gid.y);
    const int channels = a.channels;
    if (c >= channels || si >= a.n_seqs) return;
    const int conv_k = a.conv_k;
    const int dil = a.dil;
    const int hlen = (conv_k - 1) * dil;
    const int first = a.first[si];
    const int srows = a.rows[si];

    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated   = static_cast<device const float*>(a.p[1]);
    device const float* w_conv  = static_cast<device const float*>(a.p[2]);
    device float* ro_in         = static_cast<device float*>(a.p[3]);
    device float* hidden        = static_cast<device float*>(a.p[4]);
    device const float* hist    = static_cast<device const float*>(a.hist[si]);

    float h[16];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int t = first + t_loc;
        const ulong idx = ulong(t) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        ro_in[idx] = x_cur;
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = fma(h[k * dil], wc[k], sum);
        sum = fma(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
    }
}

kernel void q4_ple_hist_commit_seqs_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int channels = a.n[0];
    if (c >= channels) return;
    const int hlen = a.n[1];
    device const Q4PleCommitItemMetal* items = static_cast<device const Q4PleCommitItemMetal*>(a.p[0]);
    const Q4PleCommitItemMetal info = items[gid.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 0) return;

    float h[16];
    device float* hc_ptr = info.hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = info.ro_in[ulong(step) * ulong(channels) + ulong(c)];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

template <bool STATE_BF16>
kernel void q4_gdn_commit_all_layers_seqs_kernel_t(constant Q4Args& a [[buffer(0)]],
                                                   uint2 tg [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]]) {
    device const Q4GdnRoCommitItemMetal* items = static_cast<device const Q4GdnRoCommitItemMetal*>(a.p[0]);
    const Q4GdnRoCommitItemMetal info = items[tg.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 0) return;

    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int state_blocks = a.n[4];

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + int(tid);
        device float* st = info.past + ulong(c) * 3ul;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const float v = info.raw_qkv[ulong(step) * ulong(conv_dim) + ulong(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int per_head = 32;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(info.state, mine + lane + uint(k) * 32u);

    for (int step = 0; step < n_keep; ++step) {
        device const float* x = info.qkv + ulong(step) * row_n;
        float ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) ka[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = info.alpha[ulong(step) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(step) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) c[k] = fma(da, c[k], ka[k] * delta);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(info.state, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_commit_all_layers_seqs_kernel_bf16")]]
kernel decltype(q4_gdn_commit_all_layers_seqs_kernel_t<true>) q4_gdn_commit_all_layers_seqs_kernel_t<true>;
#else
template [[host_name("q4_gdn_commit_all_layers_seqs_kernel")]]
kernel decltype(q4_gdn_commit_all_layers_seqs_kernel_t<false>) q4_gdn_commit_all_layers_seqs_kernel_t<false>;
#endif

static inline int q4_path8_at(ulong path_packed, int step) {
    return int((path_packed >> ulong(step * 8)) & 0xFFul);
}

struct Q4PleRoSeqsTreeArgs {
    device void* p[5];       // [0] conv_in, [1] gated, [2] w_conv, [3] ro_in, [4] hidden
    device const MetalPolyTreeSpec* d_trees;
    device void* hist[64];
    int first[64];
    int rows[64];
    int tree_idx[64];
    int channels;
    int conv_k;
    int dil;
    int n_seqs;
    int total_rows;
    int _pad;
};
static_assert(sizeof(Q4PleRoSeqsTreeArgs) == 1352, "Q4PleRoSeqsTreeArgs size mismatch");

struct Q4GdnRoSeqsTreeArgs {
    device void* p[10];      // [0] qkv_gate, [1] beta_alpha, [2] conv_w, [3] ro_qkv, [4] ro_alpha, [5] ro_beta, [6] dt, [7] a_vec, [8] out, [9] ro_raw_qkv
    device const MetalPolyTreeSpec* d_trees;
    device void* state[64];  // past in stage 1, state in stage 2
    int first[64];
    int rows[64];
    int tree_idx[64];
    int s_dim;
    int v_heads;
    int k_heads;
    int total_rows;
    int n_seqs;
    int conv_dim;
    float eps;
    int _pad;
};
static_assert(sizeof(Q4GdnRoSeqsTreeArgs) == 1400, "Q4GdnRoSeqsTreeArgs size mismatch");

struct Q4TreeSeqsArgs {
    device void* p[5];
    device const MetalPolyTreeSpec* d_trees;
    device void* rings[64];
    device const long* at;
    int first[64];
    int rows[64];
    int tree_idx[64];
    int n_seqs;
    int total_rows;
    int n[6];
    float f[2];
};
static_assert(sizeof(Q4TreeSeqsArgs) == 1376, "Q4TreeSeqsArgs size mismatch");

static inline bool q4_tree_find_seg(constant Q4TreeSeqsArgs& a, int r, thread int& out_si, thread int& out_u) {
    for (int si = 0; si < a.n_seqs; ++si) {
        const int f = a.first[si];
        const int srows = a.rows[si];
        if (r >= f && r < f + srows) {
            out_si = si;
            out_u = r - f;
            return true;
        }
    }
    return false;
}

struct Q4GdnRoCommitPathItemMetal {
    device float* past;
    device float* state;
    device const float* raw_qkv;
    device const float* qkv;
    device const float* alpha;
    device const float* beta;
    ulong path_packed;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4GdnRoCommitPathItemMetal) == 64, "Q4GdnRoCommitPathItemMetal size mismatch");

struct Q4PleCommitPathItemMetal {
    device float* hist;
    device const float* ro_in;
    ulong path_packed;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4PleCommitPathItemMetal) == 32, "Q4PleCommitPathItemMetal size mismatch");

struct Q4KvCompactSeqItemMetal {
    device void* k_primary;
    device void* v_primary;
    device void* k_aux;
    device void* v_aux;
    device void* k_q4;
    device void* v_q4;
    long pos0;
    long pfx_len;
    ulong path_packed;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4KvCompactSeqItemMetal) == 80, "Q4KvCompactSeqItemMetal size mismatch");

struct Q4QsaCommitSeqPathItemMetal {
    device const float* kraw_src;
    device const float* w_k_norm;
    device float* idx_raw_ring;
    device void* idx_pool;
    long pos0;
    long turn0;
    ulong path_packed;
    int idx_block;
    int pfx_blocks;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4QsaCommitSeqPathItemMetal) == 72, "Q4QsaCommitSeqPathItemMetal size mismatch");

struct Q4RowCompactSeqItemMetal {
    device float* row_base;
    ulong path_packed;
    int n_keep;
    int _pad;
};
static_assert(sizeof(Q4RowCompactSeqItemMetal) == 24, "Q4RowCompactSeqItemMetal size mismatch");

kernel void q4_ple_conv_res_ro_seqs_tree_kernel(constant Q4PleRoSeqsTreeArgs& a [[buffer(0)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int si = int(gid.y);
    const int channels = a.channels;
    if (c >= channels || si >= a.n_seqs) return;
    const int conv_k = a.conv_k;
    const int dil = a.dil;
    const int hlen = (conv_k - 1) * dil;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 8 || hlen <= 0 || hlen > 16 || first < 0 || first + srows > a.total_rows) return;

    device const float* conv_in = static_cast<device const float*>(a.p[0]);
    device const float* gated   = static_cast<device const float*>(a.p[1]);
    device const float* w_conv  = static_cast<device const float*>(a.p[2]);
    device float* ro_in         = static_cast<device float*>(a.p[3]);
    device float* hidden        = static_cast<device float*>(a.p[4]);
    device const float* hist    = static_cast<device const float*>(a.hist[si]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];

    float h[16];
    float xv[8];
    device const float* hc_ptr = hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const ulong idx = ulong(first + t_loc) * ulong(channels) + ulong(c);
        const float x_cur = conv_in[idx];
        xv[t_loc] = x_cur;
        ro_in[idx] = x_cur;
    }

    const bool is_lin = (d_tree->is_linear != 0);
    device const float* wc = w_conv + ulong(c) * ulong(conv_k);
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int dep = is_lin ? t_loc : int(d_tree->depth[t_loc]);
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            const int lag = (conv_k - 1 - k) * dil;
            const float tap = (dep >= lag)
                ? xv[is_lin ? (t_loc - lag) : int(d_tree->anc[t_loc][dep - lag])]
                : h[hlen + dep - lag];
            sum = fma(tap, wc[k], sum);
        }
        sum = fma(xv[t_loc], wc[conv_k - 1], sum);
        const ulong idx = ulong(first + t_loc) * ulong(channels) + ulong(c);
        const float act = sum * q4_sig(sum);
        hidden[idx] += gated[idx] + act;
    }
}

kernel void q4_gdn_conv_l2_gates_ro_seqs_tree_kernel(constant Q4GdnRoSeqsTreeArgs& a [[buffer(0)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint d [[thread_index_in_threadgroup]]) {
    const int s_dim = a.s_dim;
    const int v_heads = a.v_heads;
    const int k_heads = a.k_heads;
    const int total_rows = a.total_rows;
    const float eps = a.eps;
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = int(group.x);
    const int si = int(group.y);

    if (b == conv_heads) {
        if (si != 0) return;
        device const float* beta_alpha = static_cast<device const float*>(a.p[1]);
        device float* alpha_out = static_cast<device float*>(a.p[4]);
        device float* beta_out = static_cast<device float*>(a.p[5]);
        device const float* dt = static_cast<device const float*>(a.p[6]);
        device const float* a_vec = static_cast<device const float*>(a.p[7]);
        const int total = total_rows * v_heads;
        for (int at = int(d); at < total; at += s_dim) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            device const float* ba = beta_alpha + ulong(t) * ulong(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = exp((g > 20.0f ? g : log(1.0f + exp(g))) * a_vec[h]);
            beta_out[at] = q4_sig(raw_b);
        }
        return;
    }

    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 8 || first < 0 || first + srows > total_rows) return;

    threadgroup float part[4];
    const int conv_dim = a.conv_dim;
    const int d_inner = v_heads * s_dim;
    const ulong qg_stride = ulong(conv_dim + d_inner);
    const int c = b * s_dim + int(d);
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrt(float(s_dim));

    device const float* qkv_gate = static_cast<device const float*>(a.p[0]);
    device const float* wc = static_cast<device const float*>(a.p[2]) + ulong(c) * 4ul;
    device const float* st = static_cast<device const float*>(a.state[si]) + ulong(c) * 3ul;
    device float* qkv_out = static_cast<device float*>(a.p[3]);
    device float* ro_raw_qkv = static_cast<device float*>(a.p[9]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];

    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float st0 = st[0], st1 = st[1], st2 = st[2];

    float vr[8];
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int row = first + t_loc;
        const float v = qkv_gate[ulong(row) * qg_stride + ulong(c)];
        vr[t_loc] = v;
        ro_raw_qkv[ulong(row) * ulong(conv_dim) + ulong(c)] = v;
    }

    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        const int a0 = int(d_tree->gdn_anc[t_loc][0]);
        const int a1 = int(d_tree->gdn_anc[t_loc][1]);
        const int a2 = int(d_tree->gdn_anc[t_loc][2]);
        const float x0 = (a0 >= 0) ? vr[a0] : (a0 == -3 ? st0 : (a0 == -2 ? st1 : st2));
        const float x1 = (a1 >= 0) ? vr[a1] : (a1 == -2 ? st1 : st2);
        const float x2 = (a2 >= 0) ? vr[a2] : st2;
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + vr[t_loc] * w3;
        float y = sum * q4_sig(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part, d);
            y = y / sqrt(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[ulong(first + t_loc) * ulong(conv_dim) + ulong(c)] = y;
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_state_reg_ro_seqs_tree_128_kernel_t(constant Q4GdnRoSeqsTreeArgs& a [[buffer(0)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_branch_c[3][4][128];
    const int dim = 128;
    const int n_head = a.v_heads;
    const int k_heads = a.k_heads;
    const int si = int(group.y);
    if (si >= a.n_seqs) return;
    const int first = a.first[si];
    const int srows = a.rows[si];
    if (srows <= 0 || srows > 8) return;

    const int bx = int(group.x);
    const int per_head = dim / 4;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const int lane = int(tid & 31u);
    if (j >= dim) return;

    device const float* qkv = static_cast<device const float*>(a.p[3]);
    device const float* decay = static_cast<device const float*>(a.p[4]);
    device const float* share = static_cast<device const float*>(a.p[5]);
    device const float* s = static_cast<device const float*>(a.state[si]);
    device float* out = static_cast<device float*>(a.p[8]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(s, mine + ulong(lane + k * 32));

    const bool is_tree = (d_tree != nullptr && d_tree->is_linear == 0);
    for (int t_loc = 0; t_loc < srows; ++t_loc) {
        if (is_tree && t_loc > 0) {
            const int par = int(d_tree->parent[t_loc]);
            if (par != t_loc - 1) {
                const int slot = int(d_tree->branch_slot[par]);
                for (int k = 0; k < 4; ++k) c[k] = s_branch_c[slot][k][tid];
            }
        }
        const int row = first + t_loc;
        device const float* x = qkv + ulong(row) * row_n;
        float qa[4], ka[4];
        for (int k = 0; k < 4; ++k) {
            qa[k] = x[ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
            ka[k] = x[keys + ulong(hk) * ulong(dim) + ulong(lane + k * 32)];
        }
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = decay[ulong(row) * ulong(n_head) + ulong(h)];
        const float sa = share[ulong(row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float nv = fma(da, c[k], ka[k] * delta);
            c[k] = nv;
            o = fma(nv, qa[k], o);
        }
        o = simd_sum(o);
        if (lane == 0) out[ulong(row) * d_inner + ulong(h) * ulong(dim) + ulong(j)] = o;
        if (is_tree) {
            const int bslot = int(d_tree->branch_slot[t_loc]);
            if (bslot >= 0) {
                for (int k = 0; k < 4; ++k) s_branch_c[bslot][k][tid] = c[k];
            }
        }
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_state_reg_ro_seqs_tree_128_kernel_bf16")]]
kernel decltype(q4_gdn_state_reg_ro_seqs_tree_128_kernel_t<true>) q4_gdn_state_reg_ro_seqs_tree_128_kernel_t<true>;
#else
template [[host_name("q4_gdn_state_reg_ro_seqs_tree_128_kernel")]]
kernel decltype(q4_gdn_state_reg_ro_seqs_tree_128_kernel_t<false>) q4_gdn_state_reg_ro_seqs_tree_128_kernel_t<false>;
#endif

kernel void q4_tree_build_dense_sel_seqs_kernel(constant Q4TreeSeqsArgs& a [[buffer(0)]],
                                                uint b [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!q4_tree_find_seg(a, r, si, u)) return;

    device int* sel_ids = static_cast<device int*>(a.p[0]);
    device int* sel_count = static_cast<device int*>(a.p[1]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];
    const long cap = long(a.n[0]);
    const long p0 = a.at[2 * a.first[si]];
    const int dep = int(d_tree->depth[u]);
    const long lim0 = (p0 < cap) ? p0 : cap;
    device int* dst = sel_ids + ulong(r) * ulong(a.n[0]);
    for (long k = long(tid); k < lim0; k += 256l) dst[k] = int(k);
    if (int(tid) <= dep && p0 + long(tid) < cap) {
        dst[p0 + long(tid)] = int(p0 + long(int(d_tree->anc[u][tid])));
    }
    if (tid == 0u) {
        const long cnt = p0 + long(dep) + 1l;
        sel_count[r] = int((cnt < cap) ? cnt : cap);
    }
}

kernel void q4_tree_idx_stash_pool_seqs_kernel(constant Q4TreeSeqsArgs& a [[buffer(0)]],
                                               uint u_row [[threadgroup_position_in_grid]],
                                               uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];
    const int r = int(u_row);
    const int idx_dim = a.n[0];
    const int idx_block = a.n[1];
    const int n_rot = a.n[2];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];
    if (r >= a.total_rows || int(d) >= idx_dim) return;

    device const float* idx_kraw = static_cast<device const float*>(a.p[0]);
    device const float* w_k_norm = static_cast<device const float*>(a.p[1]);
    device float* ro_kraw_dst = static_cast<device float*>(a.p[2]);
    device float* spec_pool_dst = static_cast<device float*>(a.p[3]);

    ro_kraw_dst[ulong(r) * ulong(idx_dim) + ulong(d)] = idx_kraw[ulong(r) * ulong(idx_dim) + ulong(d)];
    if (!spec_pool_dst) return;

    int si = 0, u = 0;
    if (!q4_tree_find_seg(a, r, si, u)) return;

    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];
    device const float* ring = static_cast<device const float*>(a.rings[si]);
    device const float* idx_kraw_seg = idx_kraw + ulong(a.first[si]) * ulong(idx_dim);
    const long p0 = a.at[2 * a.first[si]];
    const long t0 = a.at[2 * a.first[si] + 1];
    const int dep = int(d_tree->depth[u]);
    const long p_u = p0 + long(dep);
    if (p_u < long(idx_block - 1) || (p_u % long(idx_block)) != long(idx_block - 1)) return;

    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long pk = p_u - long(idx_block - 1 - k);
        device const float* src = (pk >= p0)
            ? (idx_kraw_seg + ulong(int(d_tree->anc[u][pk - p0])) * ulong(idx_dim))
            : (ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim));
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    const float ss = simd_sum(m * m);
    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    if (lane == 0u) s_part[warp] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_warps = uint(idx_dim) >> 5u;
    float total_ss = 0.0f;
    for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const long turn_first = t0 + long(dep) - long(idx_block - 1);
    const uint half_rot = uint(n_rot) >> 1u;
    device float* dst = spec_pool_dst + ulong(r) * ulong(idx_dim);
    if (d < half_rot) {
        const float rp = float(turn_first);
        const float theta = rp * pow(theta_scale, float(d));
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);
        const float x0 = s_vec[d];
        const float x1 = s_vec[d + half_rot];
        dst[d] = x0 * c - x1 * s;
        dst[d + half_rot] = x0 * s + x1 * c;
    } else if (int(d) >= n_rot) {
        dst[d] = s_vec[d];
    }
}

kernel void q4_tree_qsa_score_spec_seqs_kernel(constant Q4TreeSeqsArgs& a [[buffer(0)]],
                                               uint b [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!q4_tree_find_seg(a, r, si, u)) return;

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_dim = a.n[3];
    const int idx_block = a.n[4];

    device const float* idx_q = static_cast<device const float*>(a.p[0]);
    device const float* spec_pool = static_cast<device const float*>(a.p[1]);
    device float* score = static_cast<device float*>(a.p[2]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];

    const long p0 = a.at[2 * a.first[si]];
    const int dep = int(d_tree->depth[u]);
    const long n_comm = p0 / long(idx_block);
    const long nv = (p0 + long(dep) + 1l) / long(idx_block);
    const int n_spec = int(nv - n_comm);
    if (n_spec <= 0) return;

    const int w = int(tid >> 5u);
    const uint l = tid & 31u;
    const float inv_sqrt_d = rsqrt(float(idx_dim));
    device const float* qt = idx_q + ulong(r) * ulong(idx_heads * idx_dim);
    const bool aligned16 = (a.n[5] != 0);

    for (int s = w; s < n_spec; s += 4) {
        const long blk = n_comm + long(s);
        if (blk >= long(max_blocks)) break;
        const int d_end = int((blk + 1l) * long(idx_block) - 1l - p0);
        if (d_end < 0 || d_end > dep) continue;
        const int v = int(d_tree->anc[u][d_end]);
        device const float* kb = spec_pool + ulong(a.first[si] + v) * ulong(idx_dim);
        float total = 0.0f;
        if (aligned16) {
            const float4 k4 = *reinterpret_cast<device const float4*>(kb + l * 4u);
            for (int h = 0; h < idx_heads; ++h) {
                const float4 q4 = *reinterpret_cast<device const float4*>(qt + ulong(h) * 128ul + l * 4u);
                float d = dot(k4, q4);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                device const float* qh = qt + ulong(h) * ulong(idx_dim);
                float d = 0.0f;
                for (int i = int(l); i < idx_dim; i += 32) d = fma(kb[i], qh[i], d);
                d = simd_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (l == 0u) score[ulong(r) * ulong(score_stride) + ulong(blk)] = total * inv_sqrt_d;
    }
}

kernel void q4_tree_remap_sel_ids_seqs_kernel(constant Q4TreeSeqsArgs& a [[buffer(0)]],
                                              uint b [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    const int r = int(b);
    if (r >= a.total_rows) return;
    int si = 0, u = 0;
    if (!q4_tree_find_seg(a, r, si, u)) return;

    device int* sel_ids = static_cast<device int*>(a.p[0]);
    device const int* sel_count = static_cast<device const int*>(a.p[1]);
    device const MetalPolyTreeSpec* d_tree = a.d_trees + a.tree_idx[si];
    const int sel_cap = a.n[0];
    const long p0 = a.at[2 * a.first[si]];
    const int dep = int(d_tree->depth[u]);
    const int cnt = min(sel_count[r], sel_cap);
    const int start = max(0, cnt - (dep + 1));
    device int* dst = sel_ids + ulong(r) * ulong(sel_cap);
    for (int j = start + int(tid); j < cnt; j += 32) {
        const long c = long(dst[j]);
        if (c >= p0 && (c - p0) <= long(dep)) {
            dst[j] = int(p0 + long(int(d_tree->anc[u][c - p0])));
        }
    }
}

template <bool STATE_BF16>
kernel void q4_gdn_commit_all_layers_seqs_path_kernel_t(constant Q4Args& a [[buffer(0)]],
                                                        uint2 tg [[threadgroup_position_in_grid]],
                                                        uint tid [[thread_index_in_threadgroup]]) {
    device const Q4GdnRoCommitPathItemMetal* items = static_cast<device const Q4GdnRoCommitPathItemMetal*>(a.p[0]);
    const Q4GdnRoCommitPathItemMetal info = items[tg.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 0) return;

    const int dim = 128;
    const int n_head = a.n[1];
    const int k_heads = a.n[2];
    const int state_blocks = a.n[4];

    const int bx = int(tg.x);
    if (bx >= state_blocks) {
        const int conv_heads = 2 * k_heads + n_head;
        const int conv_dim = conv_heads * dim;
        const int cb = bx - state_blocks;
        if (cb >= conv_heads) return;
        const int c = cb * dim + int(tid);
        device float* st = info.past + ulong(c) * 3ul;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int step = 0; step < n_keep; ++step) {
            const int src_row = q4_path8_at(info.path_packed, step);
            const float v = info.raw_qkv[ulong(src_row) * ulong(conv_dim) + ulong(c)];
            s0 = s1;
            s1 = s2;
            s2 = v;
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
        return;
    }

    const int per_head = 32;
    const int h = bx / per_head;
    const int hk = h % k_heads;
    const int j = (bx % per_head) * 4 + int(tid >> 5u);
    const uint lane = tid & 31u;
    if (j >= dim) return;

    const ulong keys = ulong(dim) * ulong(k_heads);
    const ulong d_inner = ulong(dim) * ulong(n_head);
    const ulong row_n = 2ul * keys + d_inner;
    const ulong mine = (ulong(h) * ulong(dim) + ulong(j)) * ulong(dim);

    float c[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) c[k] = q4_gdn_state_load<STATE_BF16>(info.state, mine + lane + uint(k) * 32u);

    for (int step = 0; step < n_keep; ++step) {
        const int src_row = q4_path8_at(info.path_packed, step);
        device const float* x = info.qkv + ulong(src_row) * row_n;
        float ka[4];
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) ka[k] = x[keys + ulong(hk) * ulong(dim) + lane + uint(k) * 32u];
        const float va = x[2ul * keys + ulong(h) * ulong(dim) + ulong(j)];
        const float da = info.alpha[ulong(src_row) * ulong(n_head) + ulong(h)];
        const float sa = info.beta[ulong(src_row) * ulong(n_head) + ulong(h)];
        float sk = 0.0f;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) sk = fma(da * c[k], ka[k], sk);
        sk = simd_sum(sk);
        const float delta = (va - sk) * sa;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) c[k] = fma(da, c[k], ka[k] * delta);
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) q4_gdn_state_store<STATE_BF16>(info.state, mine + lane + uint(k) * 32u, c[k]);
}
#ifdef STRATA_GDN_BF16
template [[host_name("q4_gdn_commit_all_layers_seqs_path_kernel_bf16")]]
kernel decltype(q4_gdn_commit_all_layers_seqs_path_kernel_t<true>) q4_gdn_commit_all_layers_seqs_path_kernel_t<true>;
#else
template [[host_name("q4_gdn_commit_all_layers_seqs_path_kernel")]]
kernel decltype(q4_gdn_commit_all_layers_seqs_path_kernel_t<false>) q4_gdn_commit_all_layers_seqs_path_kernel_t<false>;
#endif

kernel void q4_ple_hist_commit_seqs_path_kernel(constant Q4Args& a [[buffer(0)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int channels = a.n[0];
    if (c >= channels) return;
    const int hlen = a.n[1];
    device const Q4PleCommitPathItemMetal* items = static_cast<device const Q4PleCommitPathItemMetal*>(a.p[0]);
    const Q4PleCommitPathItemMetal info = items[gid.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 0) return;

    float h[16];
    device float* hc_ptr = info.hist + ulong(c) * ulong(hlen);
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
    for (int step = 0; step < n_keep; ++step) {
        const int src_row = q4_path8_at(info.path_packed, step);
        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = info.ro_in[ulong(src_row) * ulong(channels) + ulong(c)];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

kernel void q4_kv_compact_seqs_path_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    device const Q4KvCompactSeqItemMetal* items = static_cast<device const Q4KvCompactSeqItemMetal*>(a.p[0]);
    const Q4KvCompactSeqItemMetal info = items[gid.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 1 || info.pos0 < info.pfx_len) return;

    const int kv_mode = a.n[0], n_kv = a.n[1], head_dim = a.n[2];
    const ulong tid = ulong(gid.x);
    const ulong stride = ulong(n_kv) * ulong(head_dim);
    const long dst_pos = (info.pfx_len > 0) ? (info.pos0 - info.pfx_len) : info.pos0;

    if (kv_mode == 0) {
        if (tid >= stride) return;
        device ushort* kp = static_cast<device ushort*>(info.k_primary);
        device ushort* vp = static_cast<device ushort*>(info.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = q4_path8_at(info.path_packed, step);
            if (src == step) continue;
            kp[ulong(dst_pos + step) * stride + tid] = kp[ulong(dst_pos + src) * stride + tid];
            vp[ulong(dst_pos + step) * stride + tid] = vp[ulong(dst_pos + src) * stride + tid];
        }
    } else if (kv_mode == 1 || kv_mode == 3) {
        const ulong cs = a.v_rs ? a.v_rs : stride;
        const ulong ss = cs >> 5u;
        const ulong nb = stride >> 5u;
        if (tid < stride) {
            device char* kc = static_cast<device char*>(info.k_primary);
            device char* vc = static_cast<device char*>(info.v_primary);
            for (int step = 1; step < n_keep; ++step) {
                const int src = q4_path8_at(info.path_packed, step);
                if (src == step) continue;
                kc[ulong(dst_pos + step) * cs + tid] = kc[ulong(dst_pos + src) * cs + tid];
                vc[ulong(dst_pos + step) * cs + tid] = vc[ulong(dst_pos + src) * cs + tid];
            }
        }
        if (tid < nb) {
            device ushort* ks = static_cast<device ushort*>(info.k_aux);
            device ushort* vs = static_cast<device ushort*>(info.v_aux);
            for (int step = 1; step < n_keep; ++step) {
                const int src = q4_path8_at(info.path_packed, step);
                if (src == step) continue;
                ks[ulong(dst_pos + step) * ss + tid] = ks[ulong(dst_pos + src) * ss + tid];
                vs[ulong(dst_pos + step) * ss + tid] = vs[ulong(dst_pos + src) * ss + tid];
            }
            if (kv_mode == 3 && info.k_q4 && info.v_q4) {
                device uchar* kq = static_cast<device uchar*>(info.k_q4);
                device uchar* vq = static_cast<device uchar*>(info.v_q4);
                for (int step = 1; step < n_keep; ++step) {
                    const int src = q4_path8_at(info.path_packed, step);
                    if (src == step) continue;
                    const ulong dst_off = (ulong(dst_pos + step) * nb + tid) * 18ul;
                    const ulong src_off = (ulong(dst_pos + src) * nb + tid) * 18ul;
                    for (ulong b = 0; b < 18ul; ++b) {
                        kq[dst_off + b] = kq[src_off + b];
                        vq[dst_off + b] = vq[src_off + b];
                    }
                }
            }
        }
    } else if (kv_mode == 2) {
        const ulong row_b = ulong(n_kv) * (ulong(head_dim >> 1) + ulong(head_dim >> 4));
        if (tid >= row_b) return;
        device uchar* kp = static_cast<device uchar*>(info.k_primary);
        device uchar* vp = static_cast<device uchar*>(info.v_primary);
        for (int step = 1; step < n_keep; ++step) {
            const int src = q4_path8_at(info.path_packed, step);
            if (src == step) continue;
            kp[ulong(dst_pos + step) * row_b + tid] = kp[ulong(dst_pos + src) * row_b + tid];
            vp[ulong(dst_pos + step) * row_b + tid] = vp[ulong(dst_pos + src) * row_b + tid];
        }
    }
}

template <typename PoolT>
kernel void q4_qsa_idx_commit_seqs_path_tmpl(constant Q4Args& a [[buffer(0)]],
                                             uint item_idx [[threadgroup_position_in_grid]],
                                             uint d [[thread_index_in_threadgroup]]) {
    threadgroup float s_vec[256];
    threadgroup float s_part[8];

    const int idx_dim = a.n[0];
    const int n_rot = a.n[1];
    const float theta_scale = a.f[0];
    const float eps = a.f[1];
    if (int(d) >= idx_dim) return;

    device const Q4QsaCommitSeqPathItemMetal* items = static_cast<device const Q4QsaCommitSeqPathItemMetal*>(a.p[0]);
    const Q4QsaCommitSeqPathItemMetal info = items[item_idx];
    const int n_keep = info.n_keep;
    const int idx_block = info.idx_block;
    if (n_keep <= 0 || idx_block <= 0) return;
    const long p0 = info.pos0;
    const long t0 = info.turn0;
    if (info.pfx_blocks > 0 && p0 < long(info.pfx_blocks) * long(idx_block)) return;

    const uint lane = d & 31u;
    const uint warp = d >> 5u;
    const uint n_warps = uint(idx_dim) >> 5u;
    const uint half_rot = uint(n_rot) >> 1u;
    const long pfx_b = (info.pfx_blocks > 0) ? long(info.pfx_blocks) : 0l;

    for (int step = 0; step < n_keep; ++step) {
        const long p = p0 + long(step);
        if (p >= long(idx_block - 1) && (p % long(idx_block)) == long(idx_block - 1)) {
            const long b = p / long(idx_block);
            if (!(info.pfx_blocks > 0 && b < pfx_b)) {
                float sum = 0.0f;
                for (int k = 0; k < idx_block; ++k) {
                    const long pk = p - long(idx_block - 1 - k);
                    device const float* src;
                    if (pk >= p0) {
                        const int src_row = q4_path8_at(info.path_packed, int(pk - p0));
                        src = info.kraw_src + ulong(src_row) * ulong(idx_dim);
                    } else {
                        src = info.idx_raw_ring + ulong(pk & (kIdxRawRing - 1)) * ulong(idx_dim);
                    }
                    sum += src[d];
                }
                const float m = sum * (1.0f / float(idx_block));
                const float ss = simd_sum(m * m);
                if (lane == 0u) s_part[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float total_ss = 0.0f;
                for (uint w = 0u; w < n_warps; ++w) total_ss += s_part[w];
                const float inv = rsqrt(total_ss / float(idx_dim) + eps);
                s_vec[d] = m * inv * info.w_k_norm[d];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const long turn_first = t0 + long(step) - long(idx_block - 1);
                device PoolT* dst = static_cast<device PoolT*>(info.idx_pool) + ulong(b - pfx_b) * ulong(idx_dim);
                if (d < half_rot) {
                    const float rp = float(turn_first);
                    const float theta = rp * pow(theta_scale, float(d));
                    const float c = precise::cos(theta);
                    const float s = precise::sin(theta);
                    const float x0 = s_vec[d];
                    const float x1 = s_vec[d + half_rot];
                    store_pool_val(dst, d, x0 * c - x1 * s);
                    store_pool_val(dst, d + half_rot, x0 * s + x1 * c);
                } else if (int(d) >= n_rot) {
                    store_pool_val(dst, d, s_vec[d]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        const int cur_row = q4_path8_at(info.path_packed, step);
        info.idx_raw_ring[ulong(p & (kIdxRawRing - 1)) * ulong(idx_dim) + ulong(d)] =
            info.kraw_src[ulong(cur_row) * ulong(idx_dim) + ulong(d)];
    }
}
template [[host_name("q4_qsa_idx_commit_seqs_path_kernel")]]
kernel decltype(q4_qsa_idx_commit_seqs_path_tmpl<float>) q4_qsa_idx_commit_seqs_path_tmpl<float>;
template [[host_name("q4_qsa_idx_commit_seqs_path_f16_kernel")]]
kernel decltype(q4_qsa_idx_commit_seqs_path_tmpl<half>) q4_qsa_idx_commit_seqs_path_tmpl<half>;

kernel void q4_compact_rows_seqs_f32_kernel(constant Q4Args& a [[buffer(0)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    const ulong row_floats = a.v_rs;
    const ulong i = ulong(gid.x);
    if (i >= row_floats) return;
    device const Q4RowCompactSeqItemMetal* items = static_cast<device const Q4RowCompactSeqItemMetal*>(a.p[0]);
    const Q4RowCompactSeqItemMetal info = items[gid.y];
    const int n_keep = info.n_keep;
    if (n_keep <= 1 || !info.row_base) return;
    for (int step = 1; step < n_keep; ++step) {
        const int src = q4_path8_at(info.path_packed, step);
        if (src == step) continue;
        info.row_base[ulong(step) * row_floats + i] = info.row_base[ulong(src) * row_floats + i];
    }
}

// ---- Hybrid Metal file-backed host-KV 32-way set-associative block cache (--kv-block-cache) ----
// Each 64-bit entry in `ent[slot]` has little-endian layout { uint tag = blk + 1 (0 = empty), uint age = last clk }.
// Because probe and claim run in separate compute dispatches:
//   - probe reads `tag` (immutable during probe) and atomically updates `age` via 32-bit atomic_fetch_max;
//   - claim competes for victim ways via 32-bit strong CAS on `age` (old_age -> clk); once won, `age == clk` grants
//     exclusive ownership of that slot for the rest of claim so writing `tag` is race-free.
// Zero 64-bit atomics are used, ensuring full compatibility across MSL 3.2 (macOS 15) and MSL 4.0 (macOS 26).

inline bool q4_atomic_cas_i32_strong(device atomic_int* ptr, int expected, int desired) {
    int cur = expected;
    while (!atomic_compare_exchange_weak_explicit(ptr, &cur, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
        if (cur != expected) return false;
    }
    return true;
}

inline bool q4_atomic_cas_u32_strong(device atomic_uint* ptr, uint expected, uint desired) {
    uint cur = expected;
    while (!atomic_compare_exchange_weak_explicit(ptr, &cur, desired,
                                                  memory_order_relaxed, memory_order_relaxed)) {
        if (cur != expected) return false;
    }
    return true;
}

kernel void q4_hk_probe_kernel(constant Q4Args& a [[buffer(0)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    device const int* sel_ids = static_cast<device const int*>(a.p[0]);
    device const int* sel_count = static_cast<device const int*>(a.p[1]);
    device int* out_ids = static_cast<device int*>(a.p[2]);
    device atomic_uint* ent32 = static_cast<device atomic_uint*>(a.p[3]);
    device atomic_int* mark = static_cast<device atomic_int*>(a.p[4]);
    device int* miss_blk = static_cast<device int*>(a.p[5]);
    device atomic_int* counters_base = static_cast<device atomic_int*>(a.p[6]);
    device const long* at_ptr = static_cast<device const long*>(a.p[7]);

    const int sel_cap = a.n[0];
    const int n_call = a.n[1];
    const int slack = a.n[2];
    const int ring = a.n[3];
    const int sets = a.n[4];
    const int miss_cap = a.n[5];

    const uint clk = uint(atomic_load_explicit(&counters_base[12], memory_order_relaxed));
    if (tg.x == 0u && tg.y == 0u && tid == 0u) {
        atomic_store_explicit(&counters_base[13], int(clk), memory_order_relaxed);
    }
    device atomic_int* counters = counters_base + 4 * int(clk & 1u);

    const long ring_lo = (at_ptr != nullptr) ? max(0l, *at_ptr + long(n_call) - long(ring) + long(slack)) : a.pos;
    const int row = int(tg.y);
    const int n = sel_count[row];
    const int j = int(tg.x) * 256 + int(tid);
    if (j >= n) return;

    const ulong idx = ulong(row) * ulong(sel_cap) + ulong(j);
    const int cell = sel_ids[idx];
    device int* o = out_ids + idx;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if (long(cell) >= ring_lo) {
        *o = cell % ring;
        return;
    }
    const int blk = cell >> 2;
    const uint want = uint(blk) + 1u;
    const int set = blk % sets;
    const ulong set_base = ulong(set) * 32ul;
    for (int w = 0; w < 32; ++w) {
        const ulong slot_idx = set_base + ulong(w);
        const uint tag = atomic_load_explicit(&ent32[2ul * slot_idx], memory_order_relaxed);
        if (tag == want) {
            atomic_fetch_max_explicit(&ent32[2ul * slot_idx + 1ul], clk, memory_order_relaxed);
            *o = ring + int(slot_idx) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (q4_atomic_cas_i32_strong(&mark[blk], 0, -1)) {
        const int i = atomic_fetch_add_explicit(&counters[0], 1, memory_order_relaxed);
        if (i >= miss_cap) {
            atomic_store_explicit(&counters[2], 1, memory_order_relaxed);
            atomic_store_explicit(&mark[blk], 0, memory_order_relaxed);
            return;
        }
        miss_blk[i] = blk;
        atomic_store_explicit(&mark[blk], i + 1, memory_order_relaxed);
    }
}

kernel void q4_hk_claim_only_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    device atomic_uint* ent32 = static_cast<device atomic_uint*>(a.p[0]);
    device const int* miss_blk = static_cast<device const int*>(a.p[1]);
    device int* miss_slot = static_cast<device int*>(a.p[2]);
    device atomic_int* counters_base = static_cast<device atomic_int*>(a.p[3]);

    const int slots = a.n[0];
    const int sets = a.n[1];
    const int bypass = a.n[2];
    const int miss_cap = a.n[3];

    const uint clk = uint(atomic_load_explicit(&counters_base[12], memory_order_relaxed));
    device atomic_int* counters = counters_base + 4 * int(clk & 1u);
    if (atomic_load_explicit(&counters[2], memory_order_relaxed) != 0) return;
    const int raw_miss = atomic_load_explicit(&counters[0], memory_order_relaxed);
    const int n_miss = min(max(raw_miss, 0), miss_cap);
    const int gid = int(tg.x);
    if (gid >= n_miss) return;

    const int blk = miss_blk[gid];
    const uint want = uint(blk) + 1u;
    const int set = blk % sets;
    const ulong set_base = ulong(set) * 32ul;

    threadgroup ulong s_key[32];
    threadgroup int s_won;

    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint age = atomic_load_explicit(&ent32[2ul * (set_base + ulong(tid)) + 1ul], memory_order_relaxed);
        const bool evictable = (age < clk);
        s_key[tid] = evictable ? ((ulong(age) << 5) | ulong(tid)) : ~0ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16u) s_key[tid] = min(s_key[tid], s_key[tid + 16u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 8u) s_key[tid] = min(s_key[tid], s_key[tid + 8u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) s_key[tid] = min(s_key[tid], s_key[tid + 4u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u) s_key[tid] = min(s_key[tid], s_key[tid + 2u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) s_key[0] = min(s_key[0], s_key[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong best = s_key[0];
        if (best == ~0ul) {
            if (tid == 0u) {
                const int b = atomic_fetch_add_explicit(&counters[1], 1, memory_order_relaxed);
                if (b >= bypass) {
                    atomic_store_explicit(&counters[2], 2, memory_order_relaxed);
                    miss_slot[gid] = 0;
                } else {
                    miss_slot[gid] = slots + b;
                }
            }
            return;
        }
        const uint v = uint(best & 31ul);
        const uint old_age = uint(best >> 5);
        if (tid == 0u) {
            const ulong slot_idx = set_base + ulong(v);
            const bool ok = q4_atomic_cas_u32_strong(&ent32[2ul * slot_idx + 1ul], old_age, clk);
            if (ok) {
                atomic_store_explicit(&ent32[2ul * slot_idx], want, memory_order_relaxed);
                miss_slot[gid] = int(slot_idx);
            }
            s_won = ok ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_won != 0) return;
    }
    if (tid == 0u) {
        atomic_store_explicit(&counters[2], 3, memory_order_relaxed);
        miss_slot[gid] = 0;
    }
}

kernel void q4_hk_resolve_kernel(constant Q4Args& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    device const int* sel_ids = static_cast<device const int*>(a.p[0]);
    device const int* sel_count = static_cast<device const int*>(a.p[1]);
    device int* out_ids = static_cast<device int*>(a.p[2]);
    device const int* mark = static_cast<device const int*>(a.p[3]);
    device const int* miss_slot = static_cast<device const int*>(a.p[4]);

    const int sel_cap = a.n[0];
    const int ring = a.n[1];
    const int row = int(tg.y);
    const int j = int(tg.x) * 256 + int(tid);
    if (j >= sel_count[row]) return;
    const ulong idx = ulong(row) * ulong(sel_cap) + ulong(j);
    device int* o = out_ids + idx;
    if (*o != -2) return;
    const int cell = sel_ids[idx];
    *o = ring + miss_slot[mark[cell >> 2] - 1] * 4 + (cell & 3);
}

kernel void q4_hk_unmark_kernel(constant Q4Args& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    device int* mark = static_cast<device int*>(a.p[0]);
    device const int* miss_blk = static_cast<device const int*>(a.p[1]);
    device int* counters_base = static_cast<device int*>(a.p[2]);

    const int miss_cap = a.n[0];
    const int tg_size = a.n[1];
    const uint clk = uint(counters_base[13]);
    device const int* counters = counters_base + 4 * int(clk & 1u);
    const int raw_miss = counters[0];
    const int n_miss = min(max(raw_miss, 0), miss_cap);
    const int i = int(tg.x) * tg_size + int(tid);
    if (tg.x == 0u) {
        if (tid < 4u) counters_base[4 * int((clk & 1u) ^ 1u) + int(tid)] = 0;
        if (tid == 0u) {
            counters_base[12] = int(clk + 1u);
            if (counters[2] == 0) {
                device ulong* total_miss = reinterpret_cast<device ulong*>(counters_base + 8);
                device ulong* total_bypass = reinterpret_cast<device ulong*>(counters_base + 10);
                device ulong* total_calls = reinterpret_cast<device ulong*>(counters_base + 14);
                *total_miss += ulong(n_miss);
                *total_bypass += ulong(max(counters[1], 0));
                *total_calls += 1ul;
            }
        }
    }
    if (i < n_miss) mark[miss_blk[i]] = 0;
}

kernel void q4_hk_reset_kernel(constant Q4Args& a [[buffer(0)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    device int* counters_base = static_cast<device int*>(a.p[0]);
    if (tid < 8u || tid == 13u) counters_base[tid] = 0;
    if (tid == 12u) counters_base[12] = 1;
}
