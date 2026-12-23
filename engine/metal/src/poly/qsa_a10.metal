// metal/src/poly/qsa_a10.metal - High-occupancy 0-TGSM 0-barrier Apple10 QSA Attend
// (single-seq and multi-seq split kernels + warp-parallel merge kernels)
// and optional MPP shared-prefix QSA score kernels (compiled separately when POLY_QSA_A10_MPP is defined).
// Always compiled with fast_math = false (MTL::MathModeSafe) for exact -INFINITY / NaN-free guards.
#include <metal_stdlib>
using namespace metal;

constant float kQsaLog2E   = 1.4426950408889634f;
constant float kQsaLn2     = 0.6931471805599453f;
constant float kQsaHalfMax = 65504.0f;

// Pure register ALU NVFP4-G16 decode helpers (bit-exact with engine/metal/src/poly/qsa_mpp.metal).
inline half qsa_a10_nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 qsa_a10_nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct QsaA10SplitArgs {
    device const void* q;
    device const void* k_data;
    device const void* k_scales;
    device const void* v_data;
    device const void* v_scales;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    ulong              k_cs;
    ulong              v_cs;
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    int                ring;
    float              scale;
    int                pad;
};
static_assert(sizeof(QsaA10SplitArgs) == 128, "QsaA10SplitArgs size mismatch");

struct QsaA10SeqsSplitArgs {
    device const void* q;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    device const void* k_data[32];
    device const void* k_scales[32];
    device const void* v_data[32];
    device const void* v_scales[32];
    ulong              k_cs;
    ulong              v_cs;
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    float              scale;
};
static_assert(sizeof(QsaA10SeqsSplitArgs) == 1112, "QsaA10SeqsSplitArgs size mismatch");

struct QsaA10SeqsCowSplitArgs {
    device const void* q;
    device const void* sel_ids;
    device const void* sel_count;
    device void*       part_acc;
    device void*       part_m;
    device void*       part_l;
    device const void* k_data[32];
    device const void* k_scales[32];
    device const void* v_data[32];
    device const void* v_scales[32];
    device const void* pfx_k_data[32];
    device const void* pfx_k_scales[32];
    device const void* pfx_v_data[32];
    device const void* pfx_v_scales[32];
    ulong              k_cs;
    ulong              v_cs;
    int                pfx_len[32];
    int                sel_cap;
    int                n_splits;
    int                n_head;
    int                n_kv;
    int                rows;
    float              scale;
};
static_assert(sizeof(QsaA10SeqsCowSplitArgs) == 2264, "QsaA10SeqsCowSplitArgs size mismatch");

struct QsaA10MergeArgs {
    device const void* part_acc;
    device const void* part_m;
    device const void* part_l;
    device const void* qg;
    device void*       out_xh;
    device void*       out_f32;
    device void*       q8_out;
    int                n_splits;
    int                n_head;
    int                rows;
    int                pad;
};
static_assert(sizeof(QsaA10MergeArgs) == 72, "QsaA10MergeArgs size mismatch");

inline float qsa_a10_q8_1_finite(float v) {
    return abs(v) > kQsaHalfMax ? copysign(kQsaHalfMax, v) : v;
}

inline void qsa_a10_q8_put(device uchar* row_q, int elem_idx, float xi) {
    const float amax = simd_max(abs(xi));
    float sum = xi;
    for (uint k = 16u; k > 0u; k >>= 1u) sum += simd_shuffle_xor(sum, k);
    const float d = qsa_a10_q8_1_finite(amax / 127.0f);
    char q = 0;
    if (amax != 0.0f && d != 0.0f) {
        const float rq = round(xi / d);
        q = char(clamp(rq, -127.0f, 127.0f));
    }
    device uchar* blk = row_q + ulong(elem_idx >> 5) * 36ul;
    reinterpret_cast<device char*>(blk + 4)[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) {
        reinterpret_cast<device half*>(blk)[0] = half(d);
        reinterpret_cast<device half*>(blk)[1] = half(qsa_a10_q8_1_finite(sum));
    }
}

// Shared 0-TGSM 0-barrier split-attend core for dim == 256, G in [1, 16].
// KV_FMT: 0 = F16, 1 = Q8_0, 2 = NVFP4-G16 (144 B/head at dim == 256).
// Grid: {rows, n_kv, n_splits}, Threads: {32 * n_gqa, 1, 1}, n_gqa = (G + 3) / 4.
template <int KV_FMT, bool FULL4, bool HAS_RING, bool FAST_EXP = false, bool HAS_COW = false>
inline void q4_qsa_a10_attend_split_core(
    device const float* q_ptr,
    device const void*  k_data,
    device const void*  k_scales,
    device const void*  v_data,
    device const void*  v_scales,
    device const int*   sel_ids,
    device const int*   sel_count,
    device float*       part_acc,
    device float*       part_m,
    device float*       part_l,
    ulong k_cs, ulong v_cs,
    int sel_cap, int n_splits, int n_head, int n_kv, int rows, int ring, float scale,
    uint3 group, uint tid,
    device const void*  pfx_k_data   = nullptr,
    device const void*  pfx_k_scales = nullptr,
    device const void*  pfx_v_data   = nullptr,
    device const void*  pfx_v_scales = nullptr,
    int pfx_len = 0)
{
    const int qi       = int(group.x);
    const int kvh      = int(group.y);
    const int split_id = int(group.z);
    if (qi >= rows) return;

    const uint lane  = tid & 31u;
    const uint sg_id = tid >> 5u;
    const int  G     = n_head / n_kv;
    const int  h_off = int(sg_id) * 4;
    if (!FULL4 && h_off >= G) return;
    const int  h_cnt  = FULL4 ? 4 : min(4, G - h_off);
    const int  h_base = kvh * G + h_off;

    const int n_ids = clamp(sel_count[qi], 0, sel_cap);
    const int c_lo  = int((ulong(n_ids) * ulong(split_id)) / ulong(n_splits));
    const int c_hi  = int((ulong(n_ids) * ulong(split_id + 1)) / ulong(n_splits));

    if (c_lo >= c_hi) {
        if (lane == 0u) {
#pragma clang loop unroll(full)
            for (int hp = 0; hp < 4; ++hp) {
                if (FULL4 || hp < h_cnt) {
                    const ulong slot = (ulong(qi) * ulong(n_head) + ulong(h_base + hp)) * ulong(n_splits) + ulong(split_id);
                    part_m[slot] = -FLT_MAX;
                    part_l[slot] = 0.0f;
                }
            }
        }
        return;
    }

    const uint d0 = lane * 8u;
    const uint sb = lane >> 2u;

    // Load Q directly from FP32 into packed half4 registers (zero pack_q dispatch, zero TGSM).
    half4 q0_h[4];
    half4 q1_h[4];
    device const float* q_row = q_ptr + ulong(qi) * ulong(n_head) * 256ul;
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        if (FULL4 || hp < h_cnt) {
            device const float* qh = q_row + ulong(h_base + hp) * 256ul + ulong(d0);
            const float4 q0 = clamp(*reinterpret_cast<device const float4*>(qh),
                                    float4(-kQsaHalfMax), float4(kQsaHalfMax));
            const float4 q1 = clamp(*reinterpret_cast<device const float4*>(qh + 4),
                                    float4(-kQsaHalfMax), float4(kQsaHalfMax));
            q0_h[hp] = half4(q0);
            q1_h[hp] = half4(q1);
        } else {
            q0_h[hp] = half4(0.0h);
            q1_h[hp] = half4(0.0h);
        }
    }

    float4 acc0[4];
    float4 acc1[4];
    float  m[4];
    float  l[4];
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        acc0[hp] = float4(0.0f);
        acc1[hp] = float4(0.0f);
        m[hp]    = -INFINITY;
        l[hp]    = 0.0f;
    }

    const float scale_log2e = scale * kQsaLog2E;
    const ulong sel_row     = ulong(qi) * ulong(sel_cap);

    device const uchar* kc     = static_cast<device const uchar*>(k_data);
    device const half*  ks     = static_cast<device const half*>(k_scales);
    device const uchar* vc     = static_cast<device const uchar*>(v_data);
    device const half*  vs     = static_cast<device const half*>(v_scales);
    device const half*  k_f16  = static_cast<device const half*>(k_data);
    device const half*  v_f16  = static_cast<device const half*>(v_data);
    device const uchar* pfx_kc = HAS_COW ? static_cast<device const uchar*>(pfx_k_data) : kc;
    device const half*  pfx_ks = HAS_COW ? static_cast<device const half*>(pfx_k_scales) : ks;
    device const uchar* pfx_vc = HAS_COW ? static_cast<device const uchar*>(pfx_v_data) : vc;
    device const half*  pfx_vs = HAS_COW ? static_cast<device const half*>(pfx_v_scales) : vs;

    const ulong k_ss            = k_cs >> 5;
    const ulong v_ss            = v_cs >> 5;
    const ulong kv_head_off     = ulong(kvh) * 256ul;
    const ulong kvs_head_off    = ulong(kvh) * 8ul;
    const ulong kv_f16_stride   = ulong(n_kv) * 256ul;
    const ulong kv_nv4_head_off = ulong(kvh) * 144ul;
    const uint  nv4_sb          = lane >> 1u;

    // Main K_BLK = 4 software-pipelined loop.
    int c = c_lo;
    for (; c + 4 <= c_hi; c += 4) {
        int cell[4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            int cid = sel_ids[sel_row + ulong(c + b)];
            if (cid >= 0 && HAS_RING && ring > 0) cid %= ring;
            cell[b] = cid;
        }
        // Warp-uniform skip when all 4 slots are negative sentinels.
        if ((cell[0] & cell[1] & cell[2] & cell[3]) < 0) continue;

        // 1. Issue all 4 K loads back-to-back.
        uint2 kw[4];
        half  ksc[4];
        uint  knv[4];
        uchar knvs[4];
        half4 kh0[4];
        half4 kh1[4];
        bool  in_pfx_arr[4];
        ulong row_arr[4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (cell[b] >= 0) {
                if (HAS_COW && KV_FMT == 1) {
                    const bool  in_pfx = (pfx_len > 0 && cell[b] < pfx_len);
                    const ulong row    = ulong(in_pfx ? cell[b] : (cell[b] - pfx_len));
                    in_pfx_arr[b] = in_pfx;
                    row_arr[b]    = row;
                    device const uchar* kc_seg = in_pfx ? pfx_kc : kc;
                    device const half*  ks_seg = in_pfx ? pfx_ks : ks;
                    kw[b]  = *reinterpret_cast<device const uint2*>(kc_seg + row * k_cs + kv_head_off + ulong(d0));
                    ksc[b] = ks_seg[row * k_ss + kvs_head_off + ulong(sb)];
                } else {
                    const ulong row = ulong(cell[b]);
                    in_pfx_arr[b] = false;
                    row_arr[b]    = row;
                    if (KV_FMT == 1) {
                        kw[b]  = *reinterpret_cast<device const uint2*>(kc + row * k_cs + kv_head_off + ulong(d0));
                        ksc[b] = ks[row * k_ss + kvs_head_off + ulong(sb)];
                    } else if (KV_FMT == 2) {
                        device const uchar* kp = kc + row * k_cs + kv_nv4_head_off;
                        knv[b]  = *reinterpret_cast<device const uint*>(kp + ulong(lane * 4u));
                        knvs[b] = kp[128ul + ulong(nv4_sb)];
                    } else {
                        device const half* kp = k_f16 + row * kv_f16_stride + kv_head_off + ulong(d0);
                        kh0[b] = *reinterpret_cast<device const half4*>(kp);
                        kh1[b] = *reinterpret_cast<device const half4*>(kp + 4);
                    }
                }
            } else {
                in_pfx_arr[b] = false;
                row_arr[b]    = 0ul;
                if (KV_FMT == 1) {
                    kw[b]  = uint2(0u);
                    ksc[b] = half(0.0h);
                } else if (KV_FMT == 2) {
                    knv[b]  = 0u;
                    knvs[b] = uchar(0u);
                } else {
                    kh0[b] = half4(0.0h);
                    kh1[b] = half4(0.0h);
                }
            }
        }

        // 2. QK dot in FP32 with factored block scale (decode K once across all 4 heads).
        float s[4][4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (cell[b] >= 0) {
                float4 k0, k1;
                float ks_f = 1.0f;
                if (KV_FMT == 1) {
                    k0   = float4(as_type<char4>(kw[b].x));
                    k1   = float4(as_type<char4>(kw[b].y));
                    ks_f = float(ksc[b]);
                } else if (KV_FMT == 2) {
                    k0   = float4(qsa_a10_nvfp4_unpack4_half(knv[b] & 0xFFFFu, half(1.0h)));
                    k1   = float4(qsa_a10_nvfp4_unpack4_half(knv[b] >> 16u, half(1.0h)));
                    ks_f = float(qsa_a10_nvfp4_ue4m3_to_half(knvs[b]));
                } else {
                    k0 = float4(kh0[b]);
                    k1 = float4(kh1[b]);
                }
#pragma clang loop unroll(full)
                for (int hp = 0; hp < 4; ++hp) {
                    if (FULL4 || hp < h_cnt) {
                        float d = dot(float4(q0_h[hp]), k0) + dot(float4(q1_h[hp]), k1);
                        if (KV_FMT != 0) d *= ks_f;
                        s[b][hp] = simd_sum(d) * scale_log2e;
                    }
                }
            } else {
#pragma clang loop unroll(full)
                for (int hp = 0; hp < 4; ++hp) {
                    if (FULL4 || hp < h_cnt) {
                        s[b][hp] = -INFINITY;
                    }
                }
            }
        }

        // 3. Issue all 4 V loads BEFORE softmax exp2 to hide V latency.
        uint2 vw[4];
        half  vsc[4];
        uint  vnv[4];
        uchar vnvs[4];
        half4 vh0[4];
        half4 vh1[4];
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (cell[b] >= 0) {
                if (HAS_COW && KV_FMT == 1) {
                    const ulong row = row_arr[b];
                    device const uchar* vc_seg = in_pfx_arr[b] ? pfx_vc : vc;
                    device const half*  vs_seg = in_pfx_arr[b] ? pfx_vs : vs;
                    vw[b]  = *reinterpret_cast<device const uint2*>(vc_seg + row * v_cs + kv_head_off + ulong(d0));
                    vsc[b] = vs_seg[row * v_ss + kvs_head_off + ulong(sb)];
                } else {
                    const ulong row = ulong(cell[b]);
                    if (KV_FMT == 1) {
                        vw[b]  = *reinterpret_cast<device const uint2*>(vc + row * v_cs + kv_head_off + ulong(d0));
                        vsc[b] = vs[row * v_ss + kvs_head_off + ulong(sb)];
                    } else if (KV_FMT == 2) {
                        device const uchar* vp = vc + row * v_cs + kv_nv4_head_off;
                        vnv[b]  = *reinterpret_cast<device const uint*>(vp + ulong(lane * 4u));
                        vnvs[b] = vp[128ul + ulong(nv4_sb)];
                    } else {
                        device const half* vp = v_f16 + row * kv_f16_stride + kv_head_off + ulong(d0);
                        vh0[b] = *reinterpret_cast<device const half4*>(vp);
                        vh1[b] = *reinterpret_cast<device const half4*>(vp + 4);
                    }
                }
            } else {
                if (KV_FMT == 1) {
                    vw[b]  = uint2(0u);
                    vsc[b] = half(0.0h);
                } else if (KV_FMT == 2) {
                    vnv[b]  = 0u;
                    vnvs[b] = uchar(0u);
                } else {
                    vh0[b] = half4(0.0h);
                    vh1[b] = half4(0.0h);
                }
            }
        }

        // 4. Block-4 online softmax with warp-uniform rescale skip (overwrite s[b][hp] with weights).
#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (FULL4 || hp < h_cnt) {
                const float s0    = s[0][hp];
                const float s1    = s[1][hp];
                const float s2    = s[2][hp];
                const float s3    = s[3][hp];
                const float m_blk = max(max(s0, s1), max(s2, s3));
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                if (m_blk > -INFINITY) {
                    if (m_blk > m[hp]) {
                        if (l[hp] > 0.0f && (!FAST_EXP || m[hp] > -FLT_MAX)) {
                            const float rescale = FAST_EXP ? metal::fast::exp2(m[hp] - m_blk) : exp2(m[hp] - m_blk);
                            l[hp]    *= rescale;
                            acc0[hp] *= rescale;
                            acc1[hp] *= rescale;
                        }
                        m[hp] = m_blk;
                    }
                    w0 = (s0 > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s0 - m[hp]) : exp2(s0 - m[hp])) : 0.0f;
                    w1 = (s1 > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s1 - m[hp]) : exp2(s1 - m[hp])) : 0.0f;
                    w2 = (s2 > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s2 - m[hp]) : exp2(s2 - m[hp])) : 0.0f;
                    w3 = (s3 > -INFINITY) ? (FAST_EXP ? metal::fast::exp2(s3 - m[hp]) : exp2(s3 - m[hp])) : 0.0f;
                    l[hp] += (w0 + w1) + (w2 + w3);
                }
                s[0][hp] = w0;
                s[1][hp] = w1;
                s[2][hp] = w2;
                s[3][hp] = w3;
            }
        }

        // 5. PV accumulate with factored V scale (decode V once across all 4 heads).
#pragma clang loop unroll(full)
        for (int b = 0; b < 4; ++b) {
            if (cell[b] >= 0) {
                float4 v0, v1;
                float vs_f = 1.0f;
                if (KV_FMT == 1) {
                    v0   = float4(as_type<char4>(vw[b].x));
                    v1   = float4(as_type<char4>(vw[b].y));
                    vs_f = float(vsc[b]);
                } else if (KV_FMT == 2) {
                    v0   = float4(qsa_a10_nvfp4_unpack4_half(vnv[b] & 0xFFFFu, half(1.0h)));
                    v1   = float4(qsa_a10_nvfp4_unpack4_half(vnv[b] >> 16u, half(1.0h)));
                    vs_f = float(qsa_a10_nvfp4_ue4m3_to_half(vnvs[b]));
                } else {
                    v0 = float4(vh0[b]);
                    v1 = float4(vh1[b]);
                }
#pragma clang loop unroll(full)
                for (int hp = 0; hp < 4; ++hp) {
                    if (FULL4 || hp < h_cnt) {
                        const float wv = (KV_FMT != 0) ? (s[b][hp] * vs_f) : s[b][hp];
                        acc0[hp] = fma(wv, v0, acc0[hp]);
                        acc1[hp] = fma(wv, v1, acc1[hp]);
                    }
                }
            }
        }
    }

    // Scalar tail for remainder 0..3 tokens.
    for (; c < c_hi; ++c) {
        int cid = sel_ids[sel_row + ulong(c)];
        if (cid < 0) continue;
        if (HAS_RING && ring > 0) cid %= ring;

        float4 k0, k1, v0, v1;
        float ks_f = 1.0f, vs_f = 1.0f;
        if (HAS_COW && KV_FMT == 1) {
            const bool  in_pfx = (pfx_len > 0 && cid < pfx_len);
            const ulong row    = ulong(in_pfx ? cid : (cid - pfx_len));
            device const uchar* kc_seg = in_pfx ? pfx_kc : kc;
            device const half*  ks_seg = in_pfx ? pfx_ks : ks;
            device const uchar* vc_seg = in_pfx ? pfx_vc : vc;
            device const half*  vs_seg = in_pfx ? pfx_vs : vs;
            const uint2 kw = *reinterpret_cast<device const uint2*>(kc_seg + row * k_cs + kv_head_off + ulong(d0));
            ks_f = float(ks_seg[row * k_ss + kvs_head_off + ulong(sb)]);
            k0   = float4(as_type<char4>(kw.x));
            k1   = float4(as_type<char4>(kw.y));
            const uint2 vw = *reinterpret_cast<device const uint2*>(vc_seg + row * v_cs + kv_head_off + ulong(d0));
            vs_f = float(vs_seg[row * v_ss + kvs_head_off + ulong(sb)]);
            v0   = float4(as_type<char4>(vw.x));
            v1   = float4(as_type<char4>(vw.y));
        } else {
            const ulong row = ulong(cid);
            if (KV_FMT == 1) {
                const uint2 kw = *reinterpret_cast<device const uint2*>(kc + row * k_cs + kv_head_off + ulong(d0));
                ks_f = float(ks[row * k_ss + kvs_head_off + ulong(sb)]);
                k0   = float4(as_type<char4>(kw.x));
                k1   = float4(as_type<char4>(kw.y));
                const uint2 vw = *reinterpret_cast<device const uint2*>(vc + row * v_cs + kv_head_off + ulong(d0));
                vs_f = float(vs[row * v_ss + kvs_head_off + ulong(sb)]);
                v0   = float4(as_type<char4>(vw.x));
                v1   = float4(as_type<char4>(vw.y));
            } else if (KV_FMT == 2) {
                device const uchar* kp = kc + row * k_cs + kv_nv4_head_off;
                const uint kw = *reinterpret_cast<device const uint*>(kp + ulong(lane * 4u));
                ks_f = float(qsa_a10_nvfp4_ue4m3_to_half(kp[128ul + ulong(nv4_sb)]));
                k0   = float4(qsa_a10_nvfp4_unpack4_half(kw & 0xFFFFu, half(1.0h)));
                k1   = float4(qsa_a10_nvfp4_unpack4_half(kw >> 16u, half(1.0h)));
                device const uchar* vp = vc + row * v_cs + kv_nv4_head_off;
                const uint vw = *reinterpret_cast<device const uint*>(vp + ulong(lane * 4u));
                vs_f = float(qsa_a10_nvfp4_ue4m3_to_half(vp[128ul + ulong(nv4_sb)]));
                v0   = float4(qsa_a10_nvfp4_unpack4_half(vw & 0xFFFFu, half(1.0h)));
                v1   = float4(qsa_a10_nvfp4_unpack4_half(vw >> 16u, half(1.0h)));
            } else {
                device const half* kp = k_f16 + row * kv_f16_stride + kv_head_off + ulong(d0);
                k0 = float4(*reinterpret_cast<device const half4*>(kp));
                k1 = float4(*reinterpret_cast<device const half4*>(kp + 4));
                device const half* vp = v_f16 + row * kv_f16_stride + kv_head_off + ulong(d0);
                v0 = float4(*reinterpret_cast<device const half4*>(vp));
                v1 = float4(*reinterpret_cast<device const half4*>(vp + 4));
            }
        }

#pragma clang loop unroll(full)
        for (int hp = 0; hp < 4; ++hp) {
            if (FULL4 || hp < h_cnt) {
                float d = dot(float4(q0_h[hp]), k0) + dot(float4(q1_h[hp]), k1);
                if (KV_FMT != 0) d *= ks_f;
                const float sc = simd_sum(d) * scale_log2e;
                if (sc > m[hp]) {
                    if (l[hp] > 0.0f && (!FAST_EXP || m[hp] > -FLT_MAX)) {
                        const float rescale = FAST_EXP ? metal::fast::exp2(m[hp] - sc) : exp2(m[hp] - sc);
                        l[hp]    *= rescale;
                        acc0[hp] *= rescale;
                        acc1[hp] *= rescale;
                    }
                    m[hp] = sc;
                }
                const float w = (!FAST_EXP || sc > -INFINITY)
                    ? (FAST_EXP ? metal::fast::exp2(sc - m[hp]) : exp2(sc - m[hp]))
                    : 0.0f;
                l[hp]         += w;
                const float wv = (KV_FMT != 0) ? (w * vs_f) : w;
                acc0[hp] = fma(wv, v0, acc0[hp]);
                acc1[hp] = fma(wv, v1, acc1[hp]);
            }
        }
    }

    // Epilogue: store natural-log part_m, part_l, and coalesced float4 part_acc.
#pragma clang loop unroll(full)
    for (int hp = 0; hp < 4; ++hp) {
        if (FULL4 || hp < h_cnt) {
            const ulong slot    = (ulong(qi) * ulong(n_head) + ulong(h_base + hp)) * ulong(n_splits) + ulong(split_id);
            const bool  has_val = (l[hp] > 0.0f);
            if (lane == 0u) {
                part_m[slot] = has_val ? (m[hp] * kQsaLn2) : -FLT_MAX;
                part_l[slot] = has_val ? l[hp] : 0.0f;
            }
            if (has_val) {
                device float* dst = part_acc + slot * 256ul + ulong(d0);
                *reinterpret_cast<device float4*>(dst)     = acc0[hp];
                *reinterpret_cast<device float4*>(dst + 4) = acc1[hp];
            }
        }
    }
}

template <int KV_FMT, bool FULL4>
kernel void q4_qsa_a10_attend_split_kernel(constant QsaA10SplitArgs& a [[buffer(0)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    q4_qsa_a10_attend_split_core<KV_FMT, FULL4, true>(
        static_cast<device const float*>(a.q),
        a.k_data, a.k_scales, a.v_data, a.v_scales,
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, a.ring, a.scale,
        group, tid);
}

template [[host_name("q4_qsa_a10_attend_split_q8_full4")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<1, true>) q4_qsa_a10_attend_split_kernel<1, true>;
template [[host_name("q4_qsa_a10_attend_split_q8_gen")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<1, false>) q4_qsa_a10_attend_split_kernel<1, false>;
template [[host_name("q4_qsa_a10_attend_split_f16_full4")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<0, true>) q4_qsa_a10_attend_split_kernel<0, true>;
template [[host_name("q4_qsa_a10_attend_split_f16_gen")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<0, false>) q4_qsa_a10_attend_split_kernel<0, false>;
template [[host_name("q4_qsa_a10_attend_split_nvfp4_full4")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<2, true>) q4_qsa_a10_attend_split_kernel<2, true>;
template [[host_name("q4_qsa_a10_attend_split_nvfp4_gen")]]
kernel decltype(q4_qsa_a10_attend_split_kernel<2, false>) q4_qsa_a10_attend_split_kernel<2, false>;

template <int KV_FMT, bool FULL4>
kernel void q4_qsa_a10_attend_seqs_split_kernel(constant QsaA10SeqsSplitArgs& a [[buffer(0)]],
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    const int qi = int(group.x);
    if (qi >= a.rows) return;
    q4_qsa_a10_attend_split_core<KV_FMT, FULL4, false>(
        static_cast<device const float*>(a.q),
        a.k_data[qi], a.k_scales[qi], a.v_data[qi], a.v_scales[qi],
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, 0, a.scale,
        group, tid);
}

template [[host_name("q4_qsa_a10_attend_seqs_split_q8_full4")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_kernel<1, true>) q4_qsa_a10_attend_seqs_split_kernel<1, true>;
template [[host_name("q4_qsa_a10_attend_seqs_split_q8_gen")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_kernel<1, false>) q4_qsa_a10_attend_seqs_split_kernel<1, false>;
template [[host_name("q4_qsa_a10_attend_seqs_split_f16_full4")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_kernel<0, true>) q4_qsa_a10_attend_seqs_split_kernel<0, true>;
template [[host_name("q4_qsa_a10_attend_seqs_split_f16_gen")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_kernel<0, false>) q4_qsa_a10_attend_seqs_split_kernel<0, false>;

// Opt-in specialized full4 ring=0 fast::exp2 kernels (STRATA_METAL_QSA_A10_FEXP=1).
kernel void q4_qsa_a10_attend_split_q8_full4_fexp(constant QsaA10SplitArgs& a [[buffer(0)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    q4_qsa_a10_attend_split_core<1, true, false, true>(
        static_cast<device const float*>(a.q),
        a.k_data, a.k_scales, a.v_data, a.v_scales,
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, 0, a.scale,
        group, tid);
}

kernel void q4_qsa_a10_attend_split_nvfp4_full4_fexp(constant QsaA10SplitArgs& a [[buffer(0)]],
                                                     uint3 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
    q4_qsa_a10_attend_split_core<2, true, false, true>(
        static_cast<device const float*>(a.q),
        a.k_data, a.k_scales, a.v_data, a.v_scales,
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, 0, a.scale,
        group, tid);
}

kernel void q4_qsa_a10_attend_seqs_split_q8_full4_fexp(constant QsaA10SeqsSplitArgs& a [[buffer(0)]],
                                                       uint3 group [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
    const int qi = int(group.x);
    if (qi >= a.rows) return;
    q4_qsa_a10_attend_split_core<1, true, false, true>(
        static_cast<device const float*>(a.q),
        a.k_data[qi], a.k_scales[qi], a.v_data[qi], a.v_scales[qi],
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, 0, a.scale,
        group, tid);
}

// Opt-in 2-segment Q8_0 KV Copy-on-Write multi-seq split kernels (STRATA_METAL_QSA_A10_COW=1).
template <bool FULL4, bool FAST_EXP>
kernel void q4_qsa_a10_attend_seqs_split_q8_cow_kernel(constant QsaA10SeqsCowSplitArgs& a [[buffer(0)]],
                                                       uint3 group [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
    const int qi = int(group.x);
    if (qi >= a.rows) return;
    q4_qsa_a10_attend_split_core<1, FULL4, false, FAST_EXP, true>(
        static_cast<device const float*>(a.q),
        a.k_data[qi], a.k_scales[qi], a.v_data[qi], a.v_scales[qi],
        static_cast<device const int*>(a.sel_ids),
        static_cast<device const int*>(a.sel_count),
        static_cast<device float*>(a.part_acc),
        static_cast<device float*>(a.part_m),
        static_cast<device float*>(a.part_l),
        a.k_cs, a.v_cs, a.sel_cap, a.n_splits, a.n_head, a.n_kv, a.rows, 0, a.scale,
        group, tid,
        a.pfx_k_data[qi], a.pfx_k_scales[qi], a.pfx_v_data[qi], a.pfx_v_scales[qi],
        a.pfx_len[qi]);
}

template [[host_name("q4_qsa_a10_attend_seqs_split_q8_full4_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_q8_cow_kernel<true, false>)
    q4_qsa_a10_attend_seqs_split_q8_cow_kernel<true, false>;
template [[host_name("q4_qsa_a10_attend_seqs_split_q8_gen_cow")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_q8_cow_kernel<false, false>)
    q4_qsa_a10_attend_seqs_split_q8_cow_kernel<false, false>;
template [[host_name("q4_qsa_a10_attend_seqs_split_q8_full4_cow_fexp")]]
kernel decltype(q4_qsa_a10_attend_seqs_split_q8_cow_kernel<true, true>)
    q4_qsa_a10_attend_seqs_split_q8_cow_kernel<true, true>;

// Warp-parallel ungated FP32 merge: Grid {n_head, rows, 1}, Threads 32, 0 B TGSM, 0 barriers, n_splits in [1, 64].
kernel void q4_qsa_a10_merge_f32(constant QsaA10MergeArgs& a [[buffer(0)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    const int h        = int(group.x);
    const int qi       = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head   = a.n_head;
    const ulong base   = (ulong(qi) * ulong(n_head) + ulong(h)) * ulong(n_splits);
    const uint d0      = lane * 8u;

    device const float* part_acc = static_cast<device const float*>(a.part_acc);
    device const float* part_m   = static_cast<device const float*>(a.part_m);
    device const float* part_l   = static_cast<device const float*>(a.part_l);
    device float*       out_f32  = static_cast<device float*>(a.out_f32);
    device float*       out_dst  = out_f32 + (ulong(qi) * ulong(n_head) + ulong(h)) * 256ul + ulong(d0);

    const bool  v0 = (int(lane) < n_splits);
    const bool  v1 = (int(lane) + 32 < n_splits);
    const float m0 = v0 ? part_m[base + ulong(lane)] : -FLT_MAX;
    const float l0 = v0 ? part_l[base + ulong(lane)] : 0.0f;
    const float m1 = v1 ? part_m[base + ulong(lane + 32u)] : -FLT_MAX;
    const float l1 = v1 ? part_l[base + ulong(lane + 32u)] : 0.0f;

    const float m_max = simd_max(max(l0 > 0.0f ? m0 : -FLT_MAX, l1 > 0.0f ? m1 : -FLT_MAX));
    if (m_max <= -0.5f * FLT_MAX) {
        *reinterpret_cast<device float4*>(out_dst)     = float4(0.0f);
        *reinterpret_cast<device float4*>(out_dst + 4) = float4(0.0f);
        return;
    }

    const float a0    = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
    const float a1    = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
    const float l_sum = simd_sum(a0 * l0 + a1 * l1);
    if (!(l_sum > 0.0f)) {
        *reinterpret_cast<device float4*>(out_dst)     = float4(0.0f);
        *reinterpret_cast<device float4*>(out_dst + 4) = float4(0.0f);
        return;
    }

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    for (int k = 0; k < n_splits; ++k) {
        const float w = simd_broadcast((k < 32) ? a0 : a1, ushort(k & 31));
        if (w != 0.0f) {
            device const float* src = part_acc + (base + ulong(k)) * 256ul + ulong(d0);
            o0 = fma(w, *reinterpret_cast<device const float4*>(src),     o0);
            o1 = fma(w, *reinterpret_cast<device const float4*>(src + 4), o1);
        }
    }
    const float inv_l = 1.0f / l_sum;
    *reinterpret_cast<device float4*>(out_dst)     = o0 * inv_l;
    *reinterpret_cast<device float4*>(out_dst + 4) = o1 * inv_l;
}

// Warp-parallel gated FP16 merge (+ optional ungated FP32 out_f32):
// Grid {n_head, rows, 1}, Threads 32, 0 B TGSM, 0 barriers, n_splits in [1, 64].
kernel void q4_qsa_a10_merge_gate_half(constant QsaA10MergeArgs& a [[buffer(0)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    const int h        = int(group.x);
    const int qi       = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head   = a.n_head;
    const ulong head_i = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base   = head_i * ulong(n_splits);
    const uint d0      = lane * 8u;

    device const float* part_acc = static_cast<device const float*>(a.part_acc);
    device const float* part_m   = static_cast<device const float*>(a.part_m);
    device const float* part_l   = static_cast<device const float*>(a.part_l);
    device const float* qg       = static_cast<device const float*>(a.qg);
    device half*        out_xh   = static_cast<device half*>(a.out_xh);
    device float*       out_f32  = static_cast<device float*>(a.out_f32);

    device half* xh_dst = out_xh + head_i * 256ul + ulong(d0);

    const bool  v0 = (int(lane) < n_splits);
    const bool  v1 = (int(lane) + 32 < n_splits);
    const float m0 = v0 ? part_m[base + ulong(lane)] : -FLT_MAX;
    const float l0 = v0 ? part_l[base + ulong(lane)] : 0.0f;
    const float m1 = v1 ? part_m[base + ulong(lane + 32u)] : -FLT_MAX;
    const float l1 = v1 ? part_l[base + ulong(lane + 32u)] : 0.0f;

    const float m_max = simd_max(max(l0 > 0.0f ? m0 : -FLT_MAX, l1 > 0.0f ? m1 : -FLT_MAX));
    if (m_max <= -0.5f * FLT_MAX) {
        if (out_f32 != nullptr) {
            device float* f32_dst = out_f32 + head_i * 256ul + ulong(d0);
            *reinterpret_cast<device float4*>(f32_dst)     = float4(0.0f);
            *reinterpret_cast<device float4*>(f32_dst + 4) = float4(0.0f);
        }
        *reinterpret_cast<device half4*>(xh_dst)     = half4(0.0h);
        *reinterpret_cast<device half4*>(xh_dst + 4) = half4(0.0h);
        return;
    }

    const float a0    = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
    const float a1    = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
    const float l_sum = simd_sum(a0 * l0 + a1 * l1);
    if (!(l_sum > 0.0f)) {
        if (out_f32 != nullptr) {
            device float* f32_dst = out_f32 + head_i * 256ul + ulong(d0);
            *reinterpret_cast<device float4*>(f32_dst)     = float4(0.0f);
            *reinterpret_cast<device float4*>(f32_dst + 4) = float4(0.0f);
        }
        *reinterpret_cast<device half4*>(xh_dst)     = half4(0.0h);
        *reinterpret_cast<device half4*>(xh_dst + 4) = half4(0.0h);
        return;
    }

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    for (int k = 0; k < n_splits; ++k) {
        const float w = simd_broadcast((k < 32) ? a0 : a1, ushort(k & 31));
        if (w != 0.0f) {
            device const float* src = part_acc + (base + ulong(k)) * 256ul + ulong(d0);
            o0 = fma(w, *reinterpret_cast<device const float4*>(src),     o0);
            o1 = fma(w, *reinterpret_cast<device const float4*>(src + 4), o1);
        }
    }

    const float  inv_l = 1.0f / l_sum;
    const float4 val0  = o0 * inv_l;
    const float4 val1  = o1 * inv_l;
    if (out_f32 != nullptr) {
        device float* f32_dst = out_f32 + head_i * 256ul + ulong(d0);
        *reinterpret_cast<device float4*>(f32_dst)     = val0;
        *reinterpret_cast<device float4*>(f32_dst + 4) = val1;
    }

    device const float* g_src = qg + head_i * 512ul + 256ul + ulong(d0);
    const float4 g0 = *reinterpret_cast<device const float4*>(g_src);
    const float4 g1 = *reinterpret_cast<device const float4*>(g_src + 4);
    const float4 y0 = val0 / (float4(1.0f) + exp(-g0));
    const float4 y1 = val1 / (float4(1.0f) + exp(-g1));
    *reinterpret_cast<device half4*>(xh_dst)     = half4(clamp(y0, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
    *reinterpret_cast<device half4*>(xh_dst + 4) = half4(clamp(y1, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
}

// Fused merge + sigmoid gate + Q8_1 quant (+ optional ungated FP32 out_f32):
// Grid {n_head, rows, 1}, Threads 256 (8 warps = 8 Q8_1 blocks of 32 dims), 260 B TGSM, 1 barrier.
kernel void q4_qsa_a10_merge_gate_q8(constant QsaA10MergeArgs& a [[buffer(0)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_w[64];
    threadgroup float s_inv_l;

    const int h        = int(group.x);
    const int qi       = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head   = a.n_head;
    const ulong head_i = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base   = head_i * ulong(n_splits);

    device const float* part_acc = static_cast<device const float*>(a.part_acc);
    device const float* part_m   = static_cast<device const float*>(a.part_m);
    device const float* part_l   = static_cast<device const float*>(a.part_l);
    device const float* qg       = static_cast<device const float*>(a.qg);
    device float*       out_f32  = static_cast<device float*>(a.out_f32);
    device uchar*       q8_out   = static_cast<device uchar*>(a.q8_out);

    if (tid < 32u) {
        const bool  v0 = (int(tid) < n_splits);
        const bool  v1 = (int(tid) + 32 < n_splits);
        const float m0 = v0 ? part_m[base + ulong(tid)] : -FLT_MAX;
        const float l0 = v0 ? part_l[base + ulong(tid)] : 0.0f;
        const float m1 = v1 ? part_m[base + ulong(tid + 32u)] : -FLT_MAX;
        const float l1 = v1 ? part_l[base + ulong(tid + 32u)] : 0.0f;

        const float m_max = simd_max(max(l0 > 0.0f ? m0 : -FLT_MAX, l1 > 0.0f ? m1 : -FLT_MAX));
        if (m_max <= -0.5f * FLT_MAX) {
            if (v0) s_w[tid] = 0.0f;
            if (v1) s_w[tid + 32u] = 0.0f;
            if (tid == 0u) s_inv_l = 0.0f;
        } else {
            const float a0    = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
            const float a1    = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
            const float l_sum = simd_sum(a0 * l0 + a1 * l1);
            if (v0) s_w[tid] = a0;
            if (v1) s_w[tid + 32u] = a1;
            if (tid == 0u) s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_l = s_inv_l;
    float val = 0.0f;
    if (inv_l > 0.0f) {
        float acc = 0.0f;
        for (int k = 0; k < n_splits; ++k) {
            const float w = s_w[k];
            if (w != 0.0f) {
                acc = fma(w, part_acc[(base + ulong(k)) * 256ul + ulong(tid)], acc);
            }
        }
        val = acc * inv_l;
    }

    if (out_f32 != nullptr) {
        out_f32[head_i * 256ul + ulong(tid)] = val;
    }

    float y = 0.0f;
    if (inv_l > 0.0f) {
        const ulong g_i = head_i * 512ul + ulong(256u + tid);
        y = val / (1.0f + exp(-qg[g_i]));
    }
    qsa_a10_q8_put(q8_out + ulong(qi) * ulong((n_head * 256) >> 5) * 36ul, h * 256 + int(tid), y);
}

// ---- 8-warp (256-thread) merge v2 kernels (STRATA_METAL_QSA_A10_MERGE_V2=1, default OFF) ----
// Grid: {n_head, rows, 1}, Threads: 256, TGSM: 8,452 B, n_splits in [1, 64], FP32 part_acc.
inline void qsa_a10_merge_w8_accum(device const float* part_acc,
                                   device const float* part_m,
                                   device const float* part_l,
                                   ulong base, int n_splits,
                                   uint warp, uint lane,
                                   threadgroup float (&s_w)[64],
                                   threadgroup float& s_inv_l,
                                   threadgroup float (&s_acc)[8][256]) {
    if (warp == 0u) {
        const bool v0 = (int(lane) < n_splits);
        const bool v1 = (int(lane) + 32 < n_splits);
        const float m0 = v0 ? part_m[base + ulong(lane)] : -FLT_MAX;
        const float l0 = v0 ? part_l[base + ulong(lane)] : 0.0f;
        const float m1 = v1 ? part_m[base + ulong(lane + 32u)] : -FLT_MAX;
        const float l1 = v1 ? part_l[base + ulong(lane + 32u)] : 0.0f;

        const float m_max = simd_max(max(l0 > 0.0f ? m0 : -FLT_MAX, l1 > 0.0f ? m1 : -FLT_MAX));
        if (m_max <= -0.5f * FLT_MAX) {
            if (v0) s_w[lane] = 0.0f;
            if (v1) s_w[lane + 32u] = 0.0f;
            if (lane == 0u) s_inv_l = 0.0f;
        } else {
            const float a0 = (v0 && l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
            const float a1 = (v1 && l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
            const float l_sum = simd_sum(a0 * l0 + a1 * l1);
            if (v0) s_w[lane] = a0;
            if (v1) s_w[lane + 32u] = a1;
            if (lane == 0u) s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_inv_l > 0.0f) {
        const uint d0 = lane * 8u;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        for (int k = int(warp); k < n_splits; k += 8) {
            const float w = s_w[k];
            if (w != 0.0f) {
                device const float* src = part_acc + (base + ulong(k)) * 256ul + ulong(d0);
                o0 = fma(w, *reinterpret_cast<device const float4*>(src), o0);
                o1 = fma(w, *reinterpret_cast<device const float4*>(src + 4), o1);
            }
        }
        *reinterpret_cast<threadgroup float4*>(&s_acc[warp][d0]) = o0;
        *reinterpret_cast<threadgroup float4*>(&s_acc[warp][d0 + 4u]) = o1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float4 qsa_a10_merge_w8_reduce4(threadgroup const float (&s_acc)[8][256], uint d) {
    const float4 p0 = *reinterpret_cast<threadgroup const float4*>(&s_acc[0][d]);
    const float4 p1 = *reinterpret_cast<threadgroup const float4*>(&s_acc[1][d]);
    const float4 p2 = *reinterpret_cast<threadgroup const float4*>(&s_acc[2][d]);
    const float4 p3 = *reinterpret_cast<threadgroup const float4*>(&s_acc[3][d]);
    const float4 p4 = *reinterpret_cast<threadgroup const float4*>(&s_acc[4][d]);
    const float4 p5 = *reinterpret_cast<threadgroup const float4*>(&s_acc[5][d]);
    const float4 p6 = *reinterpret_cast<threadgroup const float4*>(&s_acc[6][d]);
    const float4 p7 = *reinterpret_cast<threadgroup const float4*>(&s_acc[7][d]);
    return ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
}

inline float qsa_a10_merge_w8_reduce1(threadgroup const float (&s_acc)[8][256], int d) {
    return ((s_acc[0][d] + s_acc[1][d]) + (s_acc[2][d] + s_acc[3][d])) +
           ((s_acc[4][d] + s_acc[5][d]) + (s_acc[6][d] + s_acc[7][d]));
}

kernel void q4_qsa_a10_merge_f32_w8(constant QsaA10MergeArgs& a [[buffer(0)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float s_acc[8][256];
    threadgroup float s_w[64];
    threadgroup float s_inv_l;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int h = int(group.x);
    const int qi = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head = a.n_head;
    const ulong head_i = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base = head_i * ulong(n_splits);

    qsa_a10_merge_w8_accum(
        static_cast<device const float*>(a.part_acc),
        static_cast<device const float*>(a.part_m),
        static_cast<device const float*>(a.part_l),
        base, n_splits, warp, lane, s_w, s_inv_l, s_acc);

    if (warp != 0u) return;
    const uint d0 = lane * 8u;
    device float* out_dst = static_cast<device float*>(a.out_f32) + head_i * 256ul + ulong(d0);
    const float inv_l = s_inv_l;
    if (!(inv_l > 0.0f)) {
        *reinterpret_cast<device float4*>(out_dst) = float4(0.0f);
        *reinterpret_cast<device float4*>(out_dst + 4) = float4(0.0f);
        return;
    }
    *reinterpret_cast<device float4*>(out_dst) = qsa_a10_merge_w8_reduce4(s_acc, d0) * inv_l;
    *reinterpret_cast<device float4*>(out_dst + 4) = qsa_a10_merge_w8_reduce4(s_acc, d0 + 4u) * inv_l;
}

kernel void q4_qsa_a10_merge_gate_half_w8(constant QsaA10MergeArgs& a [[buffer(0)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float s_acc[8][256];
    threadgroup float s_w[64];
    threadgroup float s_inv_l;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int h = int(group.x);
    const int qi = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head = a.n_head;
    const ulong head_i = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base = head_i * ulong(n_splits);

    qsa_a10_merge_w8_accum(
        static_cast<device const float*>(a.part_acc),
        static_cast<device const float*>(a.part_m),
        static_cast<device const float*>(a.part_l),
        base, n_splits, warp, lane, s_w, s_inv_l, s_acc);

    if (warp != 0u) return;
    const uint d0 = lane * 8u;
    device const float* qg = static_cast<device const float*>(a.qg);
    device half* out_xh = static_cast<device half*>(a.out_xh);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    device half* xh_dst = out_xh + head_i * 256ul + ulong(d0);

    const float inv_l = s_inv_l;
    if (!(inv_l > 0.0f)) {
        if (out_f32 != nullptr) {
            device float* f32_dst = out_f32 + head_i * 256ul + ulong(d0);
            *reinterpret_cast<device float4*>(f32_dst) = float4(0.0f);
            *reinterpret_cast<device float4*>(f32_dst + 4) = float4(0.0f);
        }
        *reinterpret_cast<device half4*>(xh_dst) = half4(0.0h);
        *reinterpret_cast<device half4*>(xh_dst + 4) = half4(0.0h);
        return;
    }

    const float4 val0 = qsa_a10_merge_w8_reduce4(s_acc, d0) * inv_l;
    const float4 val1 = qsa_a10_merge_w8_reduce4(s_acc, d0 + 4u) * inv_l;
    if (out_f32 != nullptr) {
        device float* f32_dst = out_f32 + head_i * 256ul + ulong(d0);
        *reinterpret_cast<device float4*>(f32_dst) = val0;
        *reinterpret_cast<device float4*>(f32_dst + 4) = val1;
    }

    device const float* g_src = qg + head_i * 512ul + 256ul + ulong(d0);
    const float4 g0 = *reinterpret_cast<device const float4*>(g_src);
    const float4 g1 = *reinterpret_cast<device const float4*>(g_src + 4);
    const float4 y0 = val0 / (float4(1.0f) + exp(-g0));
    const float4 y1 = val1 / (float4(1.0f) + exp(-g1));
    *reinterpret_cast<device half4*>(xh_dst) = half4(clamp(y0, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
    *reinterpret_cast<device half4*>(xh_dst + 4) = half4(clamp(y1, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
}

kernel void q4_qsa_a10_merge_gate_q8_w8(constant QsaA10MergeArgs& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float s_acc[8][256];
    threadgroup float s_w[64];
    threadgroup float s_inv_l;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const int h = int(group.x);
    const int qi = int(group.y);
    const int n_splits = a.n_splits;
    const int n_head = a.n_head;
    const ulong head_i = ulong(qi) * ulong(n_head) + ulong(h);
    const ulong base = head_i * ulong(n_splits);

    qsa_a10_merge_w8_accum(
        static_cast<device const float*>(a.part_acc),
        static_cast<device const float*>(a.part_m),
        static_cast<device const float*>(a.part_l),
        base, n_splits, warp, lane, s_w, s_inv_l, s_acc);

    device const float* qg = static_cast<device const float*>(a.qg);
    device float* out_f32 = static_cast<device float*>(a.out_f32);
    device uchar* q8_row = static_cast<device uchar*>(a.q8_out) +
                           ulong(qi) * ulong((n_head * 256) >> 5) * 36ul;
    const float inv_l = s_inv_l;

    const int dim_i = int(warp) * 32 + int(lane);
    float val = 0.0f;
    float y = 0.0f;
    if (inv_l > 0.0f) {
        val = qsa_a10_merge_w8_reduce1(s_acc, dim_i) * inv_l;
        y = val / (1.0f + exp(-qg[head_i * 512ul + ulong(256 + dim_i)]));
    }
    if (out_f32 != nullptr) out_f32[head_i * 256ul + ulong(dim_i)] = val;
    qsa_a10_q8_put(q8_row, h * 256 + dim_i, y);
}

#ifdef POLY_QSA_A10_MPP
// =================================================================================================
// Shared-Prefix Single-Tile QSA Score (compiled in separate "poly_qsa_a10_mpp" library,
// fast_math=false). Keeps pure-MSL "poly_qsa_a10" free of MPP dependencies.
// =================================================================================================

struct QsaA10SharedPfxArgs {
    device const void* idx_q;
    device void*       pfx_idx_pool;
    device void*       score;
    device void*       sfx_idx_pool[16];
    device const void* seg_at[16];
    long               seg_pos[16];
    int                seg_first[16];
    int                seg_rows[16];
    uchar              row_seg[32];
    uchar              row_off[32];
    int                score_stride;
    int                max_blocks;
    int                pfx_blocks;
    int                eff_pfx_blocks;
    int                idx_heads;
    int                idx_block;
    int                n_segs;
    int                total_rows;
    int                uniform_committed;
    int                pad;
};
static_assert(sizeof(QsaA10SharedPfxArgs) == 640, "QsaA10SharedPfxArgs size mismatch");

// Stage 1: Shared-Prefix Single-Tile QSA Score over columns [0, eff_pfx_blocks).
// Grid: {ceil(eff_pfx_blocks / 64), ceil(total_rows / 16), 1}, Threads: 128 (SG = 4).
template <bool F16_IDX, bool DEV_K>
kernel void q4_qsa_a10_score_shared_pfx_16x64_kernel(constant QsaA10SharedPfxArgs& a [[buffer(0)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     ushort tid [[thread_index_in_threadgroup]]) {
    static_assert(!DEV_K || F16_IDX, "DEV_K requires F16_IDX");
    constexpr int TM  = 16;
    constexpr int TN  = 64;
    constexpr int SG  = 4;
    constexpr int NTH = SG * 32;

    alignas(16) threadgroup half sK[DEV_K ? 1 : (TN * 128)];
    alignas(16) threadgroup half sQ[TM * 128];
    threadgroup long s_nv[TM];

    const int score_stride       = a.score_stride;
    const int eff_pfx_blocks     = a.eff_pfx_blocks;
    const int idx_heads          = a.idx_heads;
    const int idx_block          = a.idx_block;
    const int total_rows         = a.total_rows;
    const bool uniform_committed = (a.uniform_committed != 0);

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= eff_pfx_blocks || t0 >= total_rows) return;

    if (tid < ushort(TM)) {
        const int t = t0 + int(tid);
        long my_nv = 0l;
        if (t < total_rows) {
            const int seg = int(a.row_seg[t]);
            const int off = int(a.row_off[t]);
            device const long* at_p = static_cast<device const long*>(a.seg_at[seg]);
            const long base_pos = at_p ? at_p[0] : a.seg_pos[seg];
            my_nv = uniform_committed ? (base_pos / long(idx_block))
                                      : ((base_pos + long(off) + 1l) / long(idx_block));
        }
        s_nv[tid] = my_nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long nv_max = s_nv[0];
#pragma clang loop unroll(full)
    for (int r = 1; r < TM; ++r) nv_max = max(nv_max, s_nv[r]);

    device float* score = static_cast<device float*>(a.score);
    if (long(b0) >= nv_max) {
        const int r_lim = min(TM, total_rows - t0);
        if (b0 + TN <= eff_pfx_blocks && (score_stride & 3) == 0 && (ulong(score) & 15ul) == 0ul) {
            const int total_v4 = r_lim << 4;
            const float4 neg_inf4 = float4(-INFINITY);
            for (int v = int(tid); v < total_v4; v += NTH) {
                const int r  = v >> 4;
                const int c4 = v & 15;
                *reinterpret_cast<device float4*>(
                    score + ulong(t0 + r) * ulong(score_stride) + ulong(b0) + ulong(c4 << 2)) = neg_inf4;
            }
        } else {
            const int c_lim = min(TN, eff_pfx_blocks - b0);
            const int total = r_lim << 6;
            for (int idx = int(tid); idx < total; idx += NTH) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (c < c_lim) {
                    score[ulong(t0 + r) * ulong(score_stride) + ulong(b0 + c)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.idx_q);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    const float inv_sqrt_d = rsqrt(128.0f);

    if constexpr (DEV_K) {
        device half* pfx_k_pool_h = static_cast<device half*>(a.pfx_idx_pool);
        const int nv_eff = int(min(long(eff_pfx_blocks), nv_max));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
            pfx_k_pool_h, dextents<int32_t, 2>(128, nv_eff));
        auto tK = tK_all.slice(0, b0);
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int t_loc = idx4 >> 5;
                const int d4    = idx4 & 31;
                const int t     = t0 + t_loc;
                half4 qh = half4(0.0h);
                if (t < total_rows) {
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(t) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids   = cTot.get_multidimensional_index(i);
                const int  b     = b0 + int(ids[0]);
                const int  t_loc = int(ids[1]);
                const int  t     = t0 + t_loc;
                if (t < total_rows && b < eff_pfx_blocks) {
                    const bool masked = (long(b) >= s_nv[t_loc]);
                    score[ulong(t) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    } else {
        device const float* pfx_k_pool_f = static_cast<device const float*>(a.pfx_idx_pool);
        device const half*  pfx_k_pool_h = static_cast<device const half*>(a.pfx_idx_pool);
        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4    = idx4 & 31;
            const int b     = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < eff_pfx_blocks && long(b) < nv_max) {
                if constexpr (F16_IDX) {
                    kh = *reinterpret_cast<device const half4*>(pfx_k_pool_h + ulong(b) * 128ul + ulong(d4 * 4));
                } else {
                    const float4 kv = *reinterpret_cast<device const float4*>(
                        pfx_k_pool_f + ulong(b) * 128ul + ulong(d4 * 4));
                    kh = half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int t_loc = idx4 >> 5;
                const int d4    = idx4 & 31;
                const int t     = t0 + t_loc;
                half4 qh = half4(0.0h);
                if (t < total_rows) {
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(t) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids   = cTot.get_multidimensional_index(i);
                const int  b     = b0 + int(ids[0]);
                const int  t_loc = int(ids[1]);
                const int  t     = t0 + t_loc;
                if (t < total_rows && b < eff_pfx_blocks) {
                    const bool masked = (long(b) >= s_nv[t_loc]);
                    score[ulong(t) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_a10_score_shared_pfx_16x64")]]
kernel decltype(q4_qsa_a10_score_shared_pfx_16x64_kernel<false, false>) q4_qsa_a10_score_shared_pfx_16x64_kernel<false, false>;
template [[host_name("q4_qsa_a10_score_shared_pfx_16x64_f16idx")]]
kernel decltype(q4_qsa_a10_score_shared_pfx_16x64_kernel<true, false>) q4_qsa_a10_score_shared_pfx_16x64_kernel<true, false>;
template [[host_name("q4_qsa_a10_score_shared_pfx_16x64_f16idx_devk")]]
kernel decltype(q4_qsa_a10_score_shared_pfx_16x64_kernel<true, true>) q4_qsa_a10_score_shared_pfx_16x64_kernel<true, true>;

// Stage 2: Per-segment Suffix QSA Score over columns [pfx_blocks, max_blocks).
// Dispatched concurrently with Stage 1 in ParallelScope when max_blocks > pfx_blocks.
// Grid: {ceil((max_blocks - pfx_blocks) / 64), n_segs, 1}, Threads: 128 (SG = 4).
template <bool F16_IDX, bool DEV_K>
kernel void q4_qsa_a10_score_sfx_seqs_16x64_kernel(constant QsaA10SharedPfxArgs& a [[buffer(0)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   ushort tid [[thread_index_in_threadgroup]]) {
    static_assert(!DEV_K || F16_IDX, "DEV_K requires F16_IDX");
    constexpr int TM  = 16;
    constexpr int TN  = 64;
    constexpr int SG  = 4;
    constexpr int NTH = SG * 32;

    alignas(16) threadgroup half sK[DEV_K ? 1 : (TN * 128)];
    alignas(16) threadgroup half sQ[TM * 128];

    const int si = int(group.y);
    if (si >= a.n_segs) return;

    const int pfx_blocks = a.pfx_blocks;
    const int max_blocks = a.max_blocks;
    const int b0 = pfx_blocks + int(group.x) * TN;
    if (b0 >= max_blocks) return;

    const int first              = a.seg_first[si];
    const int s_rows             = a.seg_rows[si];
    const int score_stride       = a.score_stride;
    const int idx_heads          = a.idx_heads;
    const int idx_block          = a.idx_block;
    const bool uniform_committed = (a.uniform_committed != 0);

    device const long* at_p = static_cast<device const long*>(a.seg_at[si]);
    const long base_pos = at_p ? at_p[0] : a.seg_pos[si];
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(s_rows - 1) + 1l) / long(idx_block));

    device float* score = static_cast<device float*>(a.score);
    if (long(b0) >= nv_max) {
        if (b0 + TN <= max_blocks && (b0 & 3) == 0 && (score_stride & 3) == 0 && (ulong(score) & 15ul) == 0ul) {
            const int total_v4 = s_rows << 4;
            const float4 neg_inf4 = float4(-INFINITY);
            for (int v = int(tid); v < total_v4; v += NTH) {
                const int r  = v >> 4;
                const int c4 = v & 15;
                *reinterpret_cast<device float4*>(
                    score + ulong(first + r) * ulong(score_stride) + ulong(b0) + ulong(c4 << 2)) = neg_inf4;
            }
        } else {
            const int c_lim = min(TN, max_blocks - b0);
            const int total = s_rows << 6;
            for (int idx = int(tid); idx < total; idx += NTH) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (c < c_lim) {
                    score[ulong(first + r) * ulong(score_stride) + ulong(b0 + c)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.idx_q);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    const float inv_sqrt_d = rsqrt(128.0f);

    if constexpr (DEV_K) {
        device half* sfx_k_pool_h = static_cast<device half*>(a.sfx_idx_pool[si]);
        const int sfx_nv = int(min(long(max_blocks), nv_max)) - pfx_blocks;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(
            sfx_k_pool_h, dextents<int32_t, 2>(128, sfx_nv));
        auto tK = tK_all.slice(0, b0 - pfx_blocks);
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int r  = idx4 >> 5;
                const int d4 = idx4 & 31;
                half4 qh = half4(0.0h);
                if (r < s_rows) {
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(first + r) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int  b   = b0 + int(ids[0]);
                const int  r   = int(ids[1]);
                if (r < s_rows && b < max_blocks) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + long(r) + 1l) / long(idx_block));
                    const bool masked = (long(b) >= nv);
                    score[ulong(first + r) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    } else {
        device const float* sfx_k_pool_f = static_cast<device const float*>(a.sfx_idx_pool[si]);
        device const half*  sfx_k_pool_h = static_cast<device const half*>(a.sfx_idx_pool[si]);
        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4    = idx4 & 31;
            const int b     = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < max_blocks && long(b) < nv_max) {
                const ulong sfx_b = ulong(b - pfx_blocks);
                if constexpr (F16_IDX) {
                    kh = *reinterpret_cast<device const half4*>(sfx_k_pool_h + sfx_b * 128ul + ulong(d4 * 4));
                } else {
                    const float4 kv = *reinterpret_cast<device const float4*>(
                        sfx_k_pool_f + sfx_b * 128ul + ulong(d4 * 4));
                    kh = half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
                const int r  = idx4 >> 5;
                const int d4 = idx4 & 31;
                half4 qh = half4(0.0h);
                if (r < s_rows) {
                    const float4 qv = *reinterpret_cast<device const float4*>(
                        q_ptr + ulong(first + r) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
                    qh = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
                *reinterpret_cast<threadgroup half4*>(sQ + idx4 * 4) = qh;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
            if (h + 1 < idx_heads) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int  b   = b0 + int(ids[0]);
                const int  r   = int(ids[1]);
                if (r < s_rows && b < max_blocks) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + long(r) + 1l) / long(idx_block));
                    const bool masked = (long(b) >= nv);
                    score[ulong(first + r) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_a10_score_sfx_seqs_16x64")]]
kernel decltype(q4_qsa_a10_score_sfx_seqs_16x64_kernel<false, false>) q4_qsa_a10_score_sfx_seqs_16x64_kernel<false, false>;
template [[host_name("q4_qsa_a10_score_sfx_seqs_16x64_f16idx")]]
kernel decltype(q4_qsa_a10_score_sfx_seqs_16x64_kernel<true, false>) q4_qsa_a10_score_sfx_seqs_16x64_kernel<true, false>;
template [[host_name("q4_qsa_a10_score_sfx_seqs_16x64_f16idx_devk")]]
kernel decltype(q4_qsa_a10_score_sfx_seqs_16x64_kernel<true, true>) q4_qsa_a10_score_sfx_seqs_16x64_kernel<true, true>;
#endif  // POLY_QSA_A10_MPP
