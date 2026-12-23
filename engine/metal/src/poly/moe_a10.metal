// metal/src/poly/moe_a10.metal - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K):
//   - poly_a10_moe_group_sort_desc: 1-TG 256-thread descending-m MmvqIdsGroup builder (ascending expert_id tie-break)
//   - poly_a10_moe_gather_x_f16: legacy coalesced FP16 input gather ordered by grp->member
//   - poly_a10_moe_gu[_direct]_{q4_K,q5_K,q6_K}: unified 0-TGSM native half4 m==1 + superblock-hoisted Dual-SG
//     (8 SGs, 4 gate + 4 up, 1 acc/SG, 1 epilogue barrier) COOP_K4 matmul2d<16, 16, 32> m>=2 + SwiGLU -> FP16;
//     direct variant reads x_h[n_tok, ni] directly (m==1 direct row pointer, m>=2 per-SG sX tile aliased on red[sg])
//   - poly_a10_moe_dn[_w32|_w64]_{q4_K,q5_K,q6_K}: unified 0-TGSM native half4 m==1 + superblock-hoisted K_SG=2
//     COOP_K4 matmul2d<16, 16, 32> m>=2 down projection -> FP32 scattered by grp->member across NW in {1, 2, 4} tiles
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MmvqIdsGroup {
    int n_groups;
    int expert_id[256];
    int start[257];
    int member[256];
};
static_assert(sizeof(MmvqIdsGroup) == 3080, "MmvqIdsGroup size mismatch");

struct MoeA10GroupArgs {
    device void* p[2];   // 0: ids, 1: grp
    int count;
    int pad;
};
static_assert(sizeof(MoeA10GroupArgs) == 24, "MoeA10GroupArgs size mismatch");

struct MoeA10GatherArgs {
    device void* p[3];   // 0: x_h [n_tok, ni], 1: grp, 2: x_grp_h [count, ni]
    int ni;
    int count;
    int n_used;
    int pad;
};
static_assert(sizeof(MoeA10GatherArgs) == 40, "MoeA10GatherArgs size mismatch");

struct MoeA10Args {
    device void* p[4];   // 0: table, 1: grp, 2: x_in (x_h, x_grp_h, or mid_h), 3: y_out (mid_h or d_out)
    ulong row_bytes;
    ulong w_off;         // gu: gate_off (0), down: down_off (L.gu2())
    ulong up_off;        // gu: up_off (L.gu_bytes), down: 0
    int ni;
    int no;
    int n_groups_cap;
    int n_used;
};
static_assert(sizeof(MoeA10Args) == 72, "MoeA10Args size mismatch");

static inline uint moe_a10_rd32(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline float moe_a10_rdh(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

static inline float4 moe_a10_nib4(uint v, int hi) {
    const uint s = hi ? (v >> 4) : v;
    return float4(as_type<uchar4>(s & 0x0F0F0F0Fu));
}

static inline void moe_a10_scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        d = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Branchless SWAR unpack of all 8 (scale, min) pairs of a Q4_K/Q5_K superblock into native half4.
// block_q4_K (144 B) and block_q5_K (176 B) are 16-byte aligned, so bl + 4 is 4-byte aligned.
static inline void moe_a10_unpack_k45_all_scales(device const uchar* bl,
                                                 thread half4& d_lo, thread half4& d_hi,
                                                 thread half4& nm_lo, thread half4& nm_hi) {
    const half d_h  = *reinterpret_cast<device const half*>(bl);
    const half dm_h = *reinterpret_cast<device const half*>(bl + 2u);
    device const uint* sc_u = reinterpret_cast<device const uint*>(bl + 4u);
    const uint s0 = sc_u[0], s1 = sc_u[1], s2 = sc_u[2];
    const uint sc_lo4 = s0 & 0x3F3F3F3Fu;
    const uint mn_lo4 = s1 & 0x3F3F3F3Fu;
    const uint sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u);
    const uint mn_hi4 = ((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u);
    d_lo  = half4(as_type<uchar4>(sc_lo4)) * d_h;
    d_hi  = half4(as_type<uchar4>(sc_hi4)) * d_h;
    nm_lo = -(half4(as_type<uchar4>(mn_lo4)) * dm_h);
    nm_hi = -(half4(as_type<uchar4>(mn_hi4)) * dm_h);
}

// Branchless unpack of 4 sub-block scales+mins for iq in {0, 1} into packed uints (4 uchars each).
static inline void moe_a10_unpack_k45_iq_u(device const uchar* bl, uint iq,
                                           thread uint& sc_u, thread uint& mn_u) {
    device const ushort* a_sc = reinterpret_cast<device const ushort*>(bl + 4u) + iq;
    const ushort a0 = a_sc[0], a2 = a_sc[2], a4 = a_sc[4];
    const ushort s01 = a0 & 0x3F3Fu;
    const ushort m01 = a2 & 0x3F3Fu;
    const ushort s45 = (a4 & 0x0F0Fu) | ((a0 & 0xC0C0u) >> 2u);
    const ushort m45 = ((a4 >> 4u) & 0x0F0Fu) | ((a2 & 0xC0C0u) >> 2u);
    sc_u = uint(s01) | (uint(s45) << 16u);
    mn_u = uint(m01) | (uint(m45) << 16u);
}

template <int SUB>
static inline uint moe_a10_q5_hbit(uint qh) {
    if constexpr (SUB < 4)       return (qh << uint(4 - SUB)) & 0x10101010u;
    else if constexpr (SUB == 4) return qh & 0x10101010u;
    else                         return (qh >> uint(SUB - 4)) & 0x10101010u;
}

template <int QD>
static inline uint moe_a10_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int FMT, int SUB>
static inline void moe_a10_decode_k45_pair(uint qla, uint qlb, uint qha, uint qhb,
                                           half ds, half mn,
                                           thread half4& wa, thread half4& wb) {
    constexpr bool HI = (SUB & 1) != 0;
    uint qa = HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu);
    uint qb = HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu);
    if constexpr (FMT == 3) {
        qa |= moe_a10_q5_hbit<SUB>(qha);
        qb |= moe_a10_q5_hbit<SUB>(qhb);
    }
    wa = fma(half4(as_type<uchar4>(qa)), ds, mn);
    wb = fma(half4(as_type<uchar4>(qb)), ds, mn);
}

template <int QD>
static inline void moe_a10_decode_q6_pair(uint qla, uint qlb, uint qha, uint qhb,
                                          half dsa, half dsb,
                                          thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | moe_a10_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | moe_a10_q6_hbit<QD>(qhb);
    wa = (half4(as_type<uchar4>(qa)) - 32.0h) * dsa;
    wb = (half4(as_type<uchar4>(qb)) - 32.0h) * dsb;
}

// Generic paired 8-weight decoder fallback (used only if rw.get_capacity() / 2 != 8).
template <int FMT> struct MoeA10DecodeW8;

template <>
struct MoeA10DecodeW8<1> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 210ul;
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uchar* ql = bl + 64 * n + l + ((qd & 1) ? 32 : 0);
        device const uchar* qh = bl + 128 + 32 * n + l;
        const float d = moe_a10_rdh(bl + 208);
        device const char* sc = reinterpret_cast<device const char*>(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = moe_a10_rd32(ql), lb = moe_a10_rd32(ql + 16);
        const uint ha = moe_a10_rd32(qh), hb = moe_a10_rd32(qh + 16);
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }
};

template <>
struct MoeA10DecodeW8<2> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 144ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        moe_a10_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = moe_a10_rdh(bl) * s, m1 = moe_a10_rdh(bl + 2) * mm;
        device const uint* q = reinterpret_cast<device const uint*>(bl + 16 + 32 * c + l);
        a = half4(d1 * moe_a10_nib4(q[0], hi) - m1);
        b = half4(d1 * moe_a10_nib4(q[4], hi) - m1);
    }
};

template <>
struct MoeA10DecodeW8<3> {
    static inline void run(device const uchar* w_base, ulong row_bytes, int n_col, int k,
                           thread half4& a, thread half4& b) {
        device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(k >> 8) * 176ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        moe_a10_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = moe_a10_rdh(bl) * s, m1 = moe_a10_rdh(bl + 2) * mm;
        device const uint* qh = reinterpret_cast<device const uint*>(bl + 16 + l);
        device const uint* ql = reinterpret_cast<device const uint*>(bl + 48 + 32 * c + l);
        const uint sh = uint(2 * c + hi);
        const float4 ha = float4(as_type<uchar4>((qh[0] >> sh) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((qh[4] >> sh) & 0x01010101u)) * 16.0f;
        a = half4(d1 * (moe_a10_nib4(ql[0], hi) + ha) - m1);
        b = half4(d1 * (moe_a10_nib4(ql[4], hi) + hb) - m1);
    }
};

// ---- Fast Native half4 m==1 Dot Helpers (0-TGSM, 0 barriers) ----

static inline float moe_a10_dot_q6k_16lane_h4(device const uchar* bl, uint n6, uint l0, uint is,
                                              half4 x0, half4 x1, half4 x2, half4 x3) {
    const float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
    const char4 c0 = as_type<char4>(moe_a10_rd32(bl + 192u + 8u * n6));
    const char4 c1 = as_type<char4>(moe_a10_rd32(bl + 196u + 8u * n6));
    const float4 sc_f = is ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z);
    const uint ql0 = moe_a10_rd32(bl + 64u * n6 + l0);
    const uint ql1 = moe_a10_rd32(bl + 64u * n6 + 32u + l0);
    const uint qh  = moe_a10_rd32(bl + 128u + 32u * n6 + l0);
    const uint q0 = (ql0 & 0x0F0F0F0Fu)        | ((qh << 4u) & 0x30303030u);
    const uint q1 = (ql1 & 0x0F0F0F0Fu)        | ((qh << 2u) & 0x30303030u);
    const uint q2 = ((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    const uint q3 = ((ql1 >> 4u) & 0x0F0F0F0Fu) | ((qh >> 2u) & 0x30303030u);
    const half4 p0 = (half4(as_type<uchar4>(q0)) - 32.0h) * x0;
    const half4 p1 = (half4(as_type<uchar4>(q1)) - 32.0h) * x1;
    const half4 p2 = (half4(as_type<uchar4>(q2)) - 32.0h) * x2;
    const half4 p3 = (half4(as_type<uchar4>(q3)) - 32.0h) * x3;
    const float4 av = float4(
        float(p0.x + p0.y) + float(p0.z + p0.w),
        float(p1.x + p1.y) + float(p1.z + p1.w),
        float(p2.x + p2.y) + float(p2.z + p2.w),
        float(p3.x + p3.y) + float(p3.z + p3.w));
    return d_f * dot(sc_f, av);
}

template <int FMT>
static inline float moe_a10_dot_k45_8lane_h4(device const uchar* bl, uint iq, uint l0, uint q_off, uint sh_h,
                                             half4 x0a, half4 x0b, half4 x1a, half4 x1b,
                                             half4 x2a, half4 x2b, half4 x3a, half4 x3b,
                                             float4 sy_f) {
    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
    uint sc_u, mn_u;
    moe_a10_unpack_k45_iq_u(bl, iq, sc_u, mn_u);
    const uint2 q1w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off);
    const uint2 q2w = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off + 64u);
    half4 p0, p1, p2, p3;
    if constexpr (FMT == 2) {
        p0 = fma(half4(as_type<uchar4>(q1w.y & 0x0F0F0F0Fu)), x0b,
                 half4(as_type<uchar4>(q1w.x & 0x0F0F0F0Fu)) * x0a);
        p1 = fma(half4(as_type<uchar4>((q1w.y >> 4u) & 0x0F0F0F0Fu)), x1b,
                 half4(as_type<uchar4>((q1w.x >> 4u) & 0x0F0F0F0Fu)) * x1a);
        p2 = fma(half4(as_type<uchar4>(q2w.y & 0x0F0F0F0Fu)), x2b,
                 half4(as_type<uchar4>(q2w.x & 0x0F0F0F0Fu)) * x2a);
        p3 = fma(half4(as_type<uchar4>((q2w.y >> 4u) & 0x0F0F0F0Fu)), x3b,
                 half4(as_type<uchar4>((q2w.x >> 4u) & 0x0F0F0F0Fu)) * x3a);
    } else {
        const uint2 hw = (*reinterpret_cast<device const uint2*>(bl + 16u + l0)) >> sh_h;
        p0 = fma(half4(as_type<uchar4>((q1w.y & 0x0F0F0F0Fu)        | ((hw.y << 4u) & 0x10101010u))), x0b,
                 half4(as_type<uchar4>((q1w.x & 0x0F0F0F0Fu)        | ((hw.x << 4u) & 0x10101010u))) * x0a);
        p1 = fma(half4(as_type<uchar4>(((q1w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y << 3u) & 0x10101010u))), x1b,
                 half4(as_type<uchar4>(((q1w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x << 3u) & 0x10101010u))) * x1a);
        p2 = fma(half4(as_type<uchar4>((q2w.y & 0x0F0F0F0Fu)        | (hw.y & 0x10101010u))), x2b,
                 half4(as_type<uchar4>((q2w.x & 0x0F0F0F0Fu)        | (hw.x & 0x10101010u))) * x2a);
        p3 = fma(half4(as_type<uchar4>(((q2w.y >> 4u) & 0x0F0F0F0Fu) | ((hw.y >> 1u) & 0x10101010u))), x3b,
                 half4(as_type<uchar4>(((q2w.x >> 4u) & 0x0F0F0F0Fu) | ((hw.x >> 1u) & 0x10101010u))) * x3a);
    }
    const float4 av = float4(
        float(p0.x + p0.y) + float(p0.z + p0.w),
        float(p1.x + p1.y) + float(p1.z + p1.w),
        float(p2.x + p2.y) + float(p2.z + p2.w),
        float(p3.x + p3.y) + float(p3.z + p3.w));
    const float d_f  = float(*reinterpret_cast<device const half*>(bl));
    const float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
    return d_f * dot(float4(as_type<uchar4>(sc_u)), av) - dm_f * dot(float4(as_type<uchar4>(mn_u)), sy_f);
}

// 8 SGs (256 threads/TG), 16 outputs/TG -> NR=2 outputs/SG in 1 pass, 0-TGSM, 0 barriers.
template <int FMT>
static inline void moe_a10_gu_m1_body(device const uchar* wg_base,
                                      device const uchar* wu_base,
                                      ulong row_bytes,
                                      device const half* x_row,
                                      device half* h_row,
                                      int ni, int n_ff, int n0,
                                      ushort sg, ushort lane) {
    const int nb = ni >> 8;
    const int o0 = n0 + int(sg) * 2;
    const int o1 = o0 + 1;
    const bool v0 = (o0 < n_ff);
    const bool v1 = (o1 < n_ff);
    device const half4* x4 = reinterpret_cast<device const half4*>(x_row);

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if constexpr (FMT == 1) {
        const uint ix   = uint(lane & 1u);
        const uint ltid = uint(lane >> 1);
        const uint n6   = ltid >> 3;
        const uint l4   = ltid & 7u;
        const uint l0   = 4u * l4;
        const uint is   = l4 >> 2;
        for (int ib = int(ix); ib < nb; ib += 2) {
            device const half4* xb = x4 + ulong(ib) * 64ul;
            const half4 x0 = xb[32u * n6 + l4];
            const half4 x1 = xb[32u * n6 + 8u + l4];
            const half4 x2 = xb[32u * n6 + 16u + l4];
            const half4 x3 = xb[32u * n6 + 24u + l4];
            if (v0) {
                const ulong ro = ulong(o0) * row_bytes + ulong(ib) * 210ul;
                ag0 += moe_a10_dot_q6k_16lane_h4(wg_base + ro, n6, l0, is, x0, x1, x2, x3);
                au0 += moe_a10_dot_q6k_16lane_h4(wu_base + ro, n6, l0, is, x0, x1, x2, x3);
            }
            if (v1) {
                const ulong ro = ulong(o1) * row_bytes + ulong(ib) * 210ul;
                ag1 += moe_a10_dot_q6k_16lane_h4(wg_base + ro, n6, l0, is, x0, x1, x2, x3);
                au1 += moe_a10_dot_q6k_16lane_h4(wu_base + ro, n6, l0, is, x0, x1, x2, x3);
            }
        }
    } else {
        constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
        const uint ltid  = uint(lane >> 2);  // 0..7
        const uint ix    = uint(lane & 3u);  // 0..3 (4 superblocks in parallel)
        const uint iq    = ltid >> 2;        // 0..1
        const uint ir    = ltid & 3u;        // 0..3
        const uint l0    = 8u * ir;          // 0, 8, 16, 24
        const uint q_off = 32u * iq + l0;
        const uint sh_h  = 2u * iq;
        for (int ib = int(ix); ib < nb; ib += 4) {
            device const half4* xb = x4 + ulong(ib) * 64ul;
            const half4 x0a = xb[16u * iq + 2u * ir],            x0b = xb[16u * iq + 2u * ir + 1u];
            const half4 x1a = xb[16u * iq + 8u + 2u * ir],       x1b = xb[16u * iq + 8u + 2u * ir + 1u];
            const half4 x2a = xb[32u + 16u * iq + 2u * ir],      x2b = xb[32u + 16u * iq + 2u * ir + 1u];
            const half4 x3a = xb[32u + 16u * iq + 8u + 2u * ir], x3b = xb[32u + 16u * iq + 8u + 2u * ir + 1u];
            const half4 s0 = x0a + x0b, s1 = x1a + x1b, s2 = x2a + x2b, s3 = x3a + x3b;
            const float4 sy_f = float4(
                float(s0.x + s0.y) + float(s0.z + s0.w),
                float(s1.x + s1.y) + float(s1.z + s1.w),
                float(s2.x + s2.y) + float(s2.z + s2.w),
                float(s3.x + s3.y) + float(s3.z + s3.w));
            if (v0) {
                const ulong ro = ulong(o0) * row_bytes + ulong(ib) * SB_BYTES;
                ag0 += moe_a10_dot_k45_8lane_h4<FMT>(wg_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
                au0 += moe_a10_dot_k45_8lane_h4<FMT>(wu_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
            }
            if (v1) {
                const ulong ro = ulong(o1) * row_bytes + ulong(ib) * SB_BYTES;
                ag1 += moe_a10_dot_k45_8lane_h4<FMT>(wg_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
                au1 += moe_a10_dot_k45_8lane_h4<FMT>(wu_base + ro, iq, l0, q_off, sh_h, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, sy_f);
            }
        }
    }
    const float g0 = simd_sum(ag0), u0 = simd_sum(au0);
    const float g1 = simd_sum(ag1), u1 = simd_sum(au1);
    if (lane == 0u) {
        if (v0) h_row[ulong(o0)] = half(clamp((g0 / (1.0f + exp(-g0))) * u0, -65504.0f, 65504.0f));
        if (v1) h_row[ulong(o1)] = half(clamp((g1 / (1.0f + exp(-g1))) * u1, -65504.0f, 65504.0f));
    }
}

// 2 SGs (64 threads/TG), 16 outputs/TG -> 2 passes of NR=4 outputs/SG, 16 lanes/superblock, 0-TGSM, 0 barriers.
template <int FMT>
static inline void moe_a10_dn_m1_body(device const uchar* w_base,
                                      ulong row_bytes,
                                      device const half* h_row,
                                      device float* y_row,
                                      int ni, int no, int n0,
                                      ushort sg, ushort lane) {
    const int nb = ni >> 8;
    const uint ix = uint(lane & 1u);     // 0..1 (2 superblocks in parallel)
    const uint ltid = uint(lane >> 1);   // 0..15
    device const half4* h4 = reinterpret_cast<device const half4*>(h_row);
    const int sg_base = n0 + int(sg) * 8;

#pragma clang loop unroll(full)
    for (int pass = 0; pass < 2; ++pass) {
        const int o0 = sg_base + pass * 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int ib = int(ix); ib < nb; ib += 2) {
            device const half4* hb = h4 + ulong(ib) * 64ul;
            if constexpr (FMT == 1) {
                const uint n6 = ltid >> 3;
                const uint l4 = ltid & 7u;
                const uint l0 = 4u * l4;
                const uint is = l4 >> 2;
                const half4 x0 = hb[32u * n6 + l4];
                const half4 x1 = hb[32u * n6 + 8u + l4];
                const half4 x2 = hb[32u * n6 + 16u + l4];
                const half4 x3 = hb[32u * n6 + 24u + l4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const int o = o0 + r;
                    if (o < no) {
                        device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(ib) * 210ul;
                        acc[r] += moe_a10_dot_q6k_16lane_h4(bl, n6, l0, is, x0, x1, x2, x3);
                    }
                }
            } else {
                constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
                constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
                const uint iq = ltid >> 3;      // 0..1
                const uint ir = ltid & 7u;      // 0..7
                const uint l0 = 4u * ir;        // 0..28
                const uint q_off = 32u * iq + l0;
                const uint sh_h = 2u * iq;
                const half4 x0 = hb[16u * iq + ir];
                const half4 x1 = hb[16u * iq + 8u + ir];
                const half4 x2 = hb[32u + 16u * iq + ir];
                const half4 x3 = hb[32u + 16u * iq + 8u + ir];
                const float4 sy_f = float4(
                    float(x0.x + x0.y) + float(x0.z + x0.w),
                    float(x1.x + x1.y) + float(x1.z + x1.w),
                    float(x2.x + x2.y) + float(x2.z + x2.w),
                    float(x3.x + x3.y) + float(x3.z + x3.w));
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const int o = o0 + r;
                    if (o < no) {
                        device const uchar* bl = w_base + ulong(o) * row_bytes + ulong(ib) * SB_BYTES;
                        uint sc_u, mn_u;
                        moe_a10_unpack_k45_iq_u(bl, iq, sc_u, mn_u);
                        const uint q1w = *reinterpret_cast<device const uint*>(bl + QS_OFF + q_off);
                        const uint q2w = *reinterpret_cast<device const uint*>(bl + QS_OFF + q_off + 64u);
                        half4 p0, p1, p2, p3;
                        if constexpr (FMT == 2) {
                            p0 = half4(as_type<uchar4>(q1w & 0x0F0F0F0Fu)) * x0;
                            p1 = half4(as_type<uchar4>((q1w >> 4u) & 0x0F0F0F0Fu)) * x1;
                            p2 = half4(as_type<uchar4>(q2w & 0x0F0F0F0Fu)) * x2;
                            p3 = half4(as_type<uchar4>((q2w >> 4u) & 0x0F0F0F0Fu)) * x3;
                        } else {
                            const uint hw = (*reinterpret_cast<device const uint*>(bl + 16u + l0)) >> sh_h;
                            p0 = half4(as_type<uchar4>((q1w & 0x0F0F0F0Fu)        | ((hw << 4u) & 0x10101010u))) * x0;
                            p1 = half4(as_type<uchar4>(((q1w >> 4u) & 0x0F0F0F0Fu) | ((hw << 3u) & 0x10101010u))) * x1;
                            p2 = half4(as_type<uchar4>((q2w & 0x0F0F0F0Fu)        | (hw & 0x10101010u))) * x2;
                            p3 = half4(as_type<uchar4>(((q2w >> 4u) & 0x0F0F0F0Fu) | ((hw >> 1u) & 0x10101010u))) * x3;
                        }
                        const float4 av = float4(
                            float(p0.x + p0.y) + float(p0.z + p0.w),
                            float(p1.x + p1.y) + float(p1.z + p1.w),
                            float(p2.x + p2.y) + float(p2.z + p2.w),
                            float(p3.x + p3.y) + float(p3.z + p3.w));
                        const float d_f  = float(*reinterpret_cast<device const half*>(bl));
                        const float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
                        acc[r] += d_f * dot(float4(as_type<uchar4>(sc_u)), av) - dm_f * dot(float4(as_type<uchar4>(mn_u)), sy_f);
                    }
                }
            }
        }
        float4 out_f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) out_f[r] = simd_sum(acc[r]);
        if (lane == 0u) {
            if (((no & 3) == 0) && (o0 + 3 < no)) {
                *reinterpret_cast<device float4*>(y_row + ulong(o0)) = out_f;
            } else {
                for (int r = 0; r < 4; ++r) {
                    if (o0 + r < no) y_row[ulong(o0 + r)] = out_f[r];
                }
            }
        }
    }
}

// ---- Single-Accumulator Superblock-Hoisted Apple10 COOP_K4 matmul2d<16, 16, 32> Engine ----

template <bool C, typename T, typename F> struct MoeA10Select { using type = T; };
template <typename T, typename F> struct MoeA10Select<false, T, F> { using type = F; };

template <int FMT, bool DIRECT_X = false>
static inline void moe_a10_coop_1acc_run(device const uchar* w_base, ulong row_bytes,
                                         int no_lim, int n0, int ni, int rm,
                                         int sb_start, int sb_end,
                                         device half* x_ptr,
                                         threadgroup const int* s_tok,
                                         threadgroup float* red_slot,
                                         ushort lane) {
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX_dev(x_ptr, dextents<int32_t, 2>(ni, rm));
    threadgroup half* sX_sg = reinterpret_cast<threadgroup half*>(red_slot);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX_tg(
        sX_sg, dextents<int32_t, 2>(32, 16));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    using LeftSlice = typename MoeA10Select<DIRECT_X,
        decltype(tX_tg.slice(0, 0)), decltype(tX_dev.slice(0, 0))>::type;
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<LeftSlice>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    // For DIRECT_X, each SG cooperatively fills its private 16x32 FP16 tile aliased onto red_slot (1 KiB).
    // Row pointers and validity flags are hoisted once per r0 tile (4 rows/lane, 4 halfs/load = 8B coalesced).
    const uint r_off = uint(lane) >> 3u;
    const uint k4    = uint(lane) & 7u;
    const ulong k4_off = ulong(k4 * 4u);
    device const half* xp[4];
    bool rvalid[4];
    if constexpr (DIRECT_X) {
#pragma clang loop unroll(full)
        for (int ri = 0; ri < 4; ++ri) {
            const int r = ri * 4 + int(r_off);
            rvalid[ri] = (r < rm);
            xp[ri] = rvalid[ri] ? (x_ptr + ulong(s_tok[r]) * ulong(ni) + k4_off) : x_ptr;
        }
    }

#define MOE_A10_LOAD_SX_STEP(K0) \
    if constexpr (DIRECT_X) { \
        _Pragma("clang loop unroll(full)") \
        for (int ri = 0; ri < 4; ++ri) { \
            const half4 xv = rvalid[ri] \
                ? *reinterpret_cast<device const half4*>(xp[ri] + ulong(K0)) \
                : half4(0.0h); \
            reinterpret_cast<threadgroup half4*>(sX_sg + (ri * 4 + int(r_off)) * 32)[k4] = xv; \
        } \
    }

#define MOE_A10_RUN_OP_STEP(K0) \
    if constexpr (DIRECT_X) { \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        auto mA = tX_tg.slice(0, 0); \
        op.run(mA, rw, acc); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
    } else { \
        auto mA = tX_dev.slice(K0, 0); \
        op.run(mA, rw, acc); \
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1], l0 = ix0[0];
        const int ncol1 = n0 + ix1[1], l1 = ix1[0];
        const bool v0 = (ncol0 < no_lim);
        const bool v1 = (ncol1 < no_lim);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;

        for (int sb = sb_start; sb < sb_end; ++sb) {
            if constexpr (FMT == 1) {
                device const uchar* bl0 = wrow0 + ulong(sb) * 210ul;
                device const uchar* bl1 = wrow1 + ulong(sb) * 210ul;
                const half d0_h = v0 ? *reinterpret_cast<device const half*>(bl0 + 208u) : 0.0h;
                const half d1_h = v1 ? *reinterpret_cast<device const half*>(bl1 + 208u) : 0.0h;
#define MOE_A10_Q6_STEP(N6, QD, QL0A, QL0B, QL1A, QL1B, DS0A, DS0B, DS1A, DS1B) \
                { \
                    const int k0 = (sb << 8) + ((N6) << 7) + ((QD) << 5); \
                    MOE_A10_LOAD_SX_STEP(k0) \
                    half4 w0a, w0b, w1a, w1b; \
                    moe_a10_decode_q6_pair<QD>(QL0A, QL0B, qh0a, qh0b, DS0A, DS0B, w0a, w0b); \
                    moe_a10_decode_q6_pair<QD>(QL1A, QL1B, qh1a, qh1b, DS1A, DS1B, w1a, w1b); \
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    MOE_A10_RUN_OP_STEP(k0) \
                }
#define MOE_A10_Q6_HALF(N6) \
                { \
                    half4 ds0_lo = half4(0.0h), ds0_hi = half4(0.0h); \
                    half4 ds1_lo = half4(0.0h), ds1_hi = half4(0.0h); \
                    uint qh0a = 0u, qh0b = 0u, ql0_0a = 0u, ql0_0b = 0u, ql0_1a = 0u, ql0_1b = 0u; \
                    uint qh1a = 0u, qh1b = 0u, ql1_0a = 0u, ql1_0b = 0u, ql1_1a = 0u, ql1_1b = 0u; \
                    if (v0) { \
                        ds0_lo = half4(as_type<char4>(moe_a10_rd32(bl0 + 192u + 8u * uint(N6)))) * d0_h; \
                        ds0_hi = half4(as_type<char4>(moe_a10_rd32(bl0 + 196u + 8u * uint(N6)))) * d0_h; \
                        qh0a   = moe_a10_rd32(bl0 + 128u + 32u * uint(N6) + uint(l0)); \
                        qh0b   = moe_a10_rd32(bl0 + 144u + 32u * uint(N6) + uint(l0)); \
                        ql0_0a = moe_a10_rd32(bl0 + 64u * uint(N6) + uint(l0)); \
                        ql0_0b = moe_a10_rd32(bl0 + 64u * uint(N6) + 16u + uint(l0)); \
                        ql0_1a = moe_a10_rd32(bl0 + 64u * uint(N6) + 32u + uint(l0)); \
                        ql0_1b = moe_a10_rd32(bl0 + 64u * uint(N6) + 48u + uint(l0)); \
                    } \
                    if (v1) { \
                        ds1_lo = half4(as_type<char4>(moe_a10_rd32(bl1 + 192u + 8u * uint(N6)))) * d1_h; \
                        ds1_hi = half4(as_type<char4>(moe_a10_rd32(bl1 + 196u + 8u * uint(N6)))) * d1_h; \
                        qh1a   = moe_a10_rd32(bl1 + 128u + 32u * uint(N6) + uint(l1)); \
                        qh1b   = moe_a10_rd32(bl1 + 144u + 32u * uint(N6) + uint(l1)); \
                        ql1_0a = moe_a10_rd32(bl1 + 64u * uint(N6) + uint(l1)); \
                        ql1_0b = moe_a10_rd32(bl1 + 64u * uint(N6) + 16u + uint(l1)); \
                        ql1_1a = moe_a10_rd32(bl1 + 64u * uint(N6) + 32u + uint(l1)); \
                        ql1_1b = moe_a10_rd32(bl1 + 64u * uint(N6) + 48u + uint(l1)); \
                    } \
                    MOE_A10_Q6_STEP(N6, 0, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y) \
                    MOE_A10_Q6_STEP(N6, 1, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w) \
                    MOE_A10_Q6_STEP(N6, 2, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y) \
                    MOE_A10_Q6_STEP(N6, 3, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w) \
                }
                MOE_A10_Q6_HALF(0)
                MOE_A10_Q6_HALF(1)
#undef MOE_A10_Q6_HALF
#undef MOE_A10_Q6_STEP
            } else {
                constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
                constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
                device const uchar* bl0 = wrow0 + ulong(sb) * SB_BYTES;
                device const uchar* bl1 = wrow1 + ulong(sb) * SB_BYTES;
                half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h), nm0_lo = half4(0.0h), nm0_hi = half4(0.0h);
                half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h), nm1_lo = half4(0.0h), nm1_hi = half4(0.0h);
                uint qh0a = 0u, qh0b = 0u, qh1a = 0u, qh1b = 0u;
                if (v0) {
                    moe_a10_unpack_k45_all_scales(bl0, d0_lo, d0_hi, nm0_lo, nm0_hi);
                    if constexpr (FMT == 3) {
                        qh0a = *reinterpret_cast<device const uint*>(bl0 + 16u + uint(l0));
                        qh0b = *reinterpret_cast<device const uint*>(bl0 + 32u + uint(l0));
                    }
                }
                if (v1) {
                    moe_a10_unpack_k45_all_scales(bl1, d1_lo, d1_hi, nm1_lo, nm1_hi);
                    if constexpr (FMT == 3) {
                        qh1a = *reinterpret_cast<device const uint*>(bl1 + 16u + uint(l1));
                        qh1b = *reinterpret_cast<device const uint*>(bl1 + 32u + uint(l1));
                    }
                }
#define MOE_A10_K45_STEP(SUB, DS0, MN0, DS1, MN1) \
                { \
                    const int k0 = (sb << 8) + ((SUB) << 5); \
                    MOE_A10_LOAD_SX_STEP(k0) \
                    half4 w0a, w0b, w1a, w1b; \
                    moe_a10_decode_k45_pair<FMT, SUB>(ql0a, ql0b, qh0a, qh0b, DS0, MN0, w0a, w0b); \
                    moe_a10_decode_k45_pair<FMT, SUB>(ql1a, ql1b, qh1a, qh1b, DS1, MN1, w1a, w1b); \
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    MOE_A10_RUN_OP_STEP(k0) \
                }
#define MOE_A10_K45_C(C, SUB0, SUB1, DS0_0, MN0_0, DS1_0, MN1_0, DS0_1, MN0_1, DS1_1, MN1_1) \
                { \
                    uint ql0a = 0u, ql0b = 0u, ql1a = 0u, ql1b = 0u; \
                    if (v0) { \
                        ql0a = *reinterpret_cast<device const uint*>(bl0 + QS_OFF + 32u * C + uint(l0)); \
                        ql0b = *reinterpret_cast<device const uint*>(bl0 + QS_OFF + 16u + 32u * C + uint(l0)); \
                    } \
                    if (v1) { \
                        ql1a = *reinterpret_cast<device const uint*>(bl1 + QS_OFF + 32u * C + uint(l1)); \
                        ql1b = *reinterpret_cast<device const uint*>(bl1 + QS_OFF + 16u + 32u * C + uint(l1)); \
                    } \
                    MOE_A10_K45_STEP(SUB0, DS0_0, MN0_0, DS1_0, MN1_0) \
                    MOE_A10_K45_STEP(SUB1, DS0_1, MN0_1, DS1_1, MN1_1) \
                }
                MOE_A10_K45_C(0u, 0, 1, d0_lo.x, nm0_lo.x, d1_lo.x, nm1_lo.x, d0_lo.y, nm0_lo.y, d1_lo.y, nm1_lo.y)
                MOE_A10_K45_C(1u, 2, 3, d0_lo.z, nm0_lo.z, d1_lo.z, nm1_lo.z, d0_lo.w, nm0_lo.w, d1_lo.w, nm1_lo.w)
                MOE_A10_K45_C(2u, 4, 5, d0_hi.x, nm0_hi.x, d1_hi.x, nm1_hi.x, d0_hi.y, nm0_hi.y, d1_hi.y, nm1_hi.y)
                MOE_A10_K45_C(3u, 6, 7, d0_hi.z, nm0_hi.z, d1_hi.z, nm1_hi.z, d0_hi.w, nm0_hi.w, d1_hi.w, nm1_hi.w)
#undef MOE_A10_K45_C
#undef MOE_A10_K45_STEP
            }
        }
    } else {
        for (int k0 = (sb_start << 8); k0 < (sb_end << 8); k0 += 32) {
            MOE_A10_LOAD_SX_STEP(k0)
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < no_lim) MoeA10DecodeW8<FMT>::run(w_base, row_bytes, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            MOE_A10_RUN_OP_STEP(k0)
        }
    }
#undef MOE_A10_LOAD_SX_STEP
#undef MOE_A10_RUN_OP_STEP

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red_slot, dextents<int32_t, 2>(16, 16));
    acc.store(tRed);
}

// ---- Kernel 1: 1-TG 256-thread GPU descending-m MmvqIdsGroup builder (ascending expert_id tie-break) ----
kernel void poly_a10_moe_group_sort_desc(constant MoeA10GroupArgs& a [[buffer(0)]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_ids[256];
    threadgroup int s_gid[256];
    threadgroup int s_cnt[256];
    threadgroup int s_pos[256];
    threadgroup int s_rep_id[256];
    threadgroup int s_rep_cnt[256];
    threadgroup int s_rep_first[256];
    threadgroup int s_sg[8];

    const int count = a.count;
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const int* ids = static_cast<device const int*>(a.p[0]);
    device MmvqIdsGroup* g = static_cast<device MmvqIdsGroup*>(a.p[1]);

    const int my_id = (int(tid) < count) ? ids[tid] : -1;
    s_ids[tid] = my_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid = int(tid) < count && my_id >= 0;
    int first_idx = int(tid), rank = 0, gsize = 0;
    if (valid) {
        for (int j = 0; j < count; ++j) {
            if (s_ids[j] == my_id) {
                if (j < int(tid)) {
                    if (first_idx == int(tid)) first_idx = j;
                    ++rank;
                } else {
                    ++gsize;
                }
            }
        }
    }
    const int is_rep = (valid && first_idx == int(tid)) ? 1 : 0;
    const int rep_pre = simd_prefix_exclusive_sum(is_rep);
    const int rep_tot = simd_sum(is_rep);
    if (lane == 0u) s_sg[sg] = rep_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int ng = 0, sg_rep_base = 0;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) sg_rep_base += s_sg[s];
        ng += s_sg[s];
    }
    if (is_rep) {
        const int u = sg_rep_base + rep_pre;
        s_rep_id[u] = my_id;
        s_rep_cnt[u] = gsize;
        s_rep_first[u] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < ng) {
        const int my_c = s_rep_cnt[tid];
        const int my_e = s_rep_id[tid];
        int sorted_g = 0;
        for (int v = 0; v < ng; ++v) {
            const int vc = s_rep_cnt[v];
            if (vc > my_c || (vc == my_c && s_rep_id[v] < my_e)) ++sorted_g;
        }
        s_gid[s_rep_first[tid]] = sorted_g;
        s_cnt[sorted_g] = my_c;
        g->expert_id[sorted_g] = my_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int c0 = (int(tid) < ng) ? s_cnt[tid] : 0;
    const int p0 = simd_prefix_exclusive_sum(c0);
    const int tot0 = simd_sum(c0);
    if (lane == 0u) s_sg[sg] = tot0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_pos_base = 0;
    for (uint s = 0u; s < sg; ++s) sg_pos_base += s_sg[s];
    if (int(tid) < ng) {
        const int base_off = sg_pos_base + p0;
        s_pos[tid] = base_off;
        g->start[tid] = base_off;
    }
    if (tid == 0u) {
        g->n_groups = ng;
        int tot = 0;
        for (uint s = 0u; s < 8u; ++s) tot += s_sg[s];
        g->start[ng] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid) {
        const int my_g = s_gid[first_idx];
        g->member[s_pos[my_g] + rank] = int(tid);
    }
}

// ---- Kernel 2: Coalesced FP16 Input Gather ordered by grp->member ----
kernel void poly_a10_moe_gather_x_f16(constant MoeA10GatherArgs& a [[buffer(0)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg);
    if (c >= a.count) return;
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int total = grp->start[grp->n_groups];
    if (c >= total) return;
    const int slot = grp->member[c];
    const int tok = slot / a.n_used;
    const uint n8 = uint(a.ni >> 3);
    device const uint4* src = static_cast<device const uint4*>(a.p[0]) + ulong(tok) * ulong(n8);
    device uint4* dst = static_cast<device uint4*>(a.p[2]) + ulong(c) * ulong(n8);
    for (uint j = uint(tid); j < n8; j += 256u) {
        dst[j] = src[j];
    }
}

// ---- m==2 0-TGSM Register Path for Direct Gate+Up (Segmented x Loading, 0 Barriers) ----
// Processes each superblock in 4 sub-segments (1 sub-block per segment) to cap live activations
// (Q6_K: 4 regs, Q4_K/Q5_K: 8 regs) while decoding weights once across both rows.
template <int FMT>
static inline void moe_a10_k45_seg_pair_m2(device const uchar* bl,
                                           uint q_off_s, uint l0, uint sh_h,
                                           uint sub_idx, bool hi,
                                           uint sc_byte, uint mn_byte,
                                           half4 x0a, half4 x0b, half4 x1a, half4 x1b,
                                           float sy0, float sy1,
                                           thread float& acc0, thread float& acc1) {
    constexpr uint QS_OFF = (FMT == 2) ? 16u : 48u;
    const uint2 qw = *reinterpret_cast<device const uint2*>(bl + QS_OFF + q_off_s);
    uint qa = hi ? ((qw.x >> 4u) & 0x0F0F0F0Fu) : (qw.x & 0x0F0F0F0Fu);
    uint qb = hi ? ((qw.y >> 4u) & 0x0F0F0F0Fu) : (qw.y & 0x0F0F0F0Fu);
    if constexpr (FMT == 3) {
        const uint2 hw = (*reinterpret_cast<device const uint2*>(bl + 16u + l0)) >> sh_h;
        if (sub_idx == 0u) {
            qa |= (hw.x << 4u) & 0x10101010u;
            qb |= (hw.y << 4u) & 0x10101010u;
        } else if (sub_idx == 1u) {
            qa |= (hw.x << 3u) & 0x10101010u;
            qb |= (hw.y << 3u) & 0x10101010u;
        } else if (sub_idx == 2u) {
            qa |= hw.x & 0x10101010u;
            qb |= hw.y & 0x10101010u;
        } else {
            qa |= (hw.x >> 1u) & 0x10101010u;
            qb |= (hw.y >> 1u) & 0x10101010u;
        }
    }
    const half4 wa = half4(as_type<uchar4>(qa));
    const half4 wb = half4(as_type<uchar4>(qb));
    const half4 p0 = fma(wb, x0b, wa * x0a);
    const half4 p1 = fma(wb, x1b, wa * x1a);
    const float av0 = float(p0.x + p0.y) + float(p0.z + p0.w);
    const float av1 = float(p1.x + p1.y) + float(p1.z + p1.w);
    const float ds = float(*reinterpret_cast<device const half*>(bl)) * float(sc_byte);
    const float dm = float(*reinterpret_cast<device const half*>(bl + 2u)) * float(mn_byte);
    acc0 += ds * av0 - dm * sy0;
    acc1 += ds * av1 - dm * sy1;
}

static inline void moe_a10_q6k_seg_m2(device const uchar* bl,
                                      uint n6, uint l0, uint is, uint seg,
                                      half4 x0, half4 x1,
                                      thread float& acc0, thread float& acc1) {
    const uint ql = moe_a10_rd32(bl + 64u * n6 + ((seg & 1u) ? 32u : 0u) + l0);
    const uint qh = moe_a10_rd32(bl + 128u + 32u * n6 + l0);
    uint q;
    if (seg == 0u)      q = (ql & 0x0F0F0F0Fu)         | ((qh << 4u) & 0x30303030u);
    else if (seg == 1u) q = (ql & 0x0F0F0F0Fu)         | ((qh << 2u) & 0x30303030u);
    else if (seg == 2u) q = ((ql >> 4u) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    else                q = ((ql >> 4u) & 0x0F0F0F0Fu) | ((qh >> 2u) & 0x30303030u);
    const char sc = *reinterpret_cast<device const char*>(bl + 192u + 8u * n6 + 2u * seg + is);
    const float ds = float(*reinterpret_cast<device const half*>(bl + 208u)) * float(sc);
    const half4 w = half4(as_type<uchar4>(q)) - 32.0h;
    const half4 p0 = w * x0;
    const half4 p1 = w * x1;
    acc0 += ds * (float(p0.x + p0.y) + float(p0.z + p0.w));
    acc1 += ds * (float(p1.x + p1.y) + float(p1.z + p1.w));
}

template <int FMT>
static inline void moe_a10_gu_m2_reg_compute(device const uchar* wg_base,
                                             device const uchar* wu_base,
                                             ulong row_bytes,
                                             device const half* x_row0,
                                             device const half* x_row1,
                                             int ni, int n_ff, int n0,
                                             ushort sg, ushort lane,
                                             thread float& g0_r0, thread float& g0_r1,
                                             thread float& u0_r0, thread float& u0_r1,
                                             thread float& g1_r0, thread float& g1_r1,
                                             thread float& u1_r0, thread float& u1_r1,
                                             thread int& o0_out, thread bool& v0_out, thread bool& v1_out) {
    const int nb = ni >> 8;
    const int o0 = n0 + int(sg) * 2;
    const int o1 = o0 + 1;
    const bool v0 = (o0 < n_ff);
    const bool v1 = (o1 < n_ff);
    o0_out = o0;
    v0_out = v0;
    v1_out = v1;

    device const half4* xr0 = reinterpret_cast<device const half4*>(x_row0);
    device const half4* xr1 = reinterpret_cast<device const half4*>(x_row1);

    float ag0_0 = 0.0f, ag0_1 = 0.0f, au0_0 = 0.0f, au0_1 = 0.0f;
    float ag1_0 = 0.0f, ag1_1 = 0.0f, au1_0 = 0.0f, au1_1 = 0.0f;

    if constexpr (FMT == 1) {
        const uint ix   = uint(lane & 1u);
        const uint ltid = uint(lane >> 1);
        const uint n6   = ltid >> 3;
        const uint l4   = ltid & 7u;
        const uint l0   = 4u * l4;
        const uint is   = l4 >> 2;
        for (int ib = int(ix); ib < nb; ib += 2) {
            device const half4* xb0 = xr0 + ulong(ib) * 64ul;
            device const half4* xb1 = xr1 + ulong(ib) * 64ul;
#pragma clang loop unroll(full)
            for (uint seg = 0u; seg < 4u; ++seg) {
                const uint idx = 32u * n6 + seg * 8u + l4;
                const half4 x0 = xb0[idx];
                const half4 x1 = xb1[idx];
                if (v0) {
                    const ulong ro = ulong(o0) * row_bytes + ulong(ib) * 210ul;
                    moe_a10_q6k_seg_m2(wg_base + ro, n6, l0, is, seg, x0, x1, ag0_0, ag0_1);
                    moe_a10_q6k_seg_m2(wu_base + ro, n6, l0, is, seg, x0, x1, au0_0, au0_1);
                }
                if (v1) {
                    const ulong ro = ulong(o1) * row_bytes + ulong(ib) * 210ul;
                    moe_a10_q6k_seg_m2(wg_base + ro, n6, l0, is, seg, x0, x1, ag1_0, ag1_1);
                    moe_a10_q6k_seg_m2(wu_base + ro, n6, l0, is, seg, x0, x1, au1_0, au1_1);
                }
            }
        }
    } else {
        constexpr ulong SB_BYTES = (FMT == 2) ? 144ul : 176ul;
        const uint ltid  = uint(lane >> 2);
        const uint ix    = uint(lane & 3u);
        const uint iq    = ltid >> 2;
        const uint ir    = ltid & 3u;
        const uint l0    = 8u * ir;
        const uint q_off = 32u * iq + l0;
        const uint sh_h  = 2u * iq;
        for (int ib = int(ix); ib < nb; ib += 4) {
            device const half4* xb0 = xr0 + ulong(ib) * 64ul;
            device const half4* xb1 = xr1 + ulong(ib) * 64ul;
#pragma clang loop unroll(full)
            for (uint seg = 0u; seg < 4u; ++seg) {
                const uint idx = ((seg >= 2u) ? 32u : 0u) + 16u * iq + ((seg & 1u) ? 8u : 0u) + 2u * ir;
                const half4 x0a = xb0[idx], x0b = xb0[idx + 1u];
                const half4 x1a = xb1[idx], x1b = xb1[idx + 1u];
                const half4 s0 = x0a + x0b;
                const half4 s1 = x1a + x1b;
                const float sy0 = float(s0.x + s0.y) + float(s0.z + s0.w);
                const float sy1 = float(s1.x + s1.y) + float(s1.z + s1.w);
                const uint q_off_s = q_off + ((seg >= 2u) ? 64u : 0u);
                const bool hi = (seg & 1u) != 0u;
                const uint sh_sc = seg * 8u;
                if (v0) {
                    const ulong ro = ulong(o0) * row_bytes + ulong(ib) * SB_BYTES;
                    uint sc_u, mn_u;
                    moe_a10_unpack_k45_iq_u(wg_base + ro, iq, sc_u, mn_u);
                    moe_a10_k45_seg_pair_m2<FMT>(wg_base + ro, q_off_s, l0, sh_h, seg, hi,
                                                 (sc_u >> sh_sc) & 0xFFu, (mn_u >> sh_sc) & 0xFFu,
                                                 x0a, x0b, x1a, x1b, sy0, sy1, ag0_0, ag0_1);
                    moe_a10_unpack_k45_iq_u(wu_base + ro, iq, sc_u, mn_u);
                    moe_a10_k45_seg_pair_m2<FMT>(wu_base + ro, q_off_s, l0, sh_h, seg, hi,
                                                 (sc_u >> sh_sc) & 0xFFu, (mn_u >> sh_sc) & 0xFFu,
                                                 x0a, x0b, x1a, x1b, sy0, sy1, au0_0, au0_1);
                }
                if (v1) {
                    const ulong ro = ulong(o1) * row_bytes + ulong(ib) * SB_BYTES;
                    uint sc_u, mn_u;
                    moe_a10_unpack_k45_iq_u(wg_base + ro, iq, sc_u, mn_u);
                    moe_a10_k45_seg_pair_m2<FMT>(wg_base + ro, q_off_s, l0, sh_h, seg, hi,
                                                 (sc_u >> sh_sc) & 0xFFu, (mn_u >> sh_sc) & 0xFFu,
                                                 x0a, x0b, x1a, x1b, sy0, sy1, ag1_0, ag1_1);
                    moe_a10_unpack_k45_iq_u(wu_base + ro, iq, sc_u, mn_u);
                    moe_a10_k45_seg_pair_m2<FMT>(wu_base + ro, q_off_s, l0, sh_h, seg, hi,
                                                 (sc_u >> sh_sc) & 0xFFu, (mn_u >> sh_sc) & 0xFFu,
                                                 x0a, x0b, x1a, x1b, sy0, sy1, au1_0, au1_1);
                }
            }
        }
    }
    g0_r0 = simd_sum(ag0_0); g0_r1 = simd_sum(ag0_1);
    u0_r0 = simd_sum(au0_0); u0_r1 = simd_sum(au0_1);
    g1_r0 = simd_sum(ag1_0); g1_r1 = simd_sum(ag1_1);
    u1_r0 = simd_sum(au1_0); u1_r1 = simd_sum(au1_1);
}

// ---- Kernel 3: Unified Dual-SG COOP_K4 (m>=2) + 0-TGSM Native half4 (m==1) Gate+Up+SwiGLU -> FP16 ----
// 8 SGs (256 threads/TG): SGs 0..3 compute gate, SGs 4..7 compute up (1 acc/SG, 1 epilogue barrier).
// DIRECT_X=false reads pre-gathered x_grp_h[count, ni]; DIRECT_X=true reads x_h[n_tok, ni] directly.
// M2_REG=true (with DIRECT_X=true) routes m==2 through the opt-in 0-TGSM segmented register path.
template <int FMT, bool DIRECT_X, bool M2_REG = false>
kernel void poly_a10_moe_gu(constant MoeA10Args& a [[buffer(0)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n0 = int(tg.x) * 16;
    if (n0 >= a.no) return;

    device const uchar* slot_base = static_cast<device const uchar* device const*>(a.p[0])[eid];
    device const uchar* wg_base = slot_base + a.w_off;
    device const uchar* wu_base = slot_base + a.up_off;
    device half* x_base = static_cast<device half*>(a.p[2]);
    device half* h_ptr = static_cast<device half*>(a.p[3]) + ulong(s0) * ulong(a.no);

    if (m == 1) {
        device const half* x_row = DIRECT_X
            ? (x_base + ulong(grp->member[s0] / a.n_used) * ulong(a.ni))
            : (x_base + ulong(s0) * ulong(a.ni));
        moe_a10_gu_m1_body<FMT>(wg_base, wu_base, a.row_bytes, x_row, h_ptr, a.ni, a.no, n0, sg, lane);
        return;
    }
    if constexpr (DIRECT_X && M2_REG) {
        if (m == 2) {
            device const half* x_row0 = x_base + ulong(grp->member[s0] / a.n_used) * ulong(a.ni);
            device const half* x_row1 = x_base + ulong(grp->member[s0 + 1] / a.n_used) * ulong(a.ni);
            float g0_0, g0_1, u0_0, u0_1, g1_0, g1_1, u1_0, u1_1;
            int o0 = 0;
            bool v0 = false, v1 = false;
            moe_a10_gu_m2_reg_compute<FMT>(wg_base, wu_base, a.row_bytes, x_row0, x_row1,
                                           a.ni, a.no, n0, sg, lane,
                                           g0_0, g0_1, u0_0, u0_1, g1_0, g1_1, u1_0, u1_1,
                                           o0, v0, v1);
            if (lane == 0u) {
                device half* h_row1 = h_ptr + ulong(a.no);
                if (v0) {
                    h_ptr[ulong(o0)]  = half(clamp((g0_0 / (1.0f + exp(-g0_0))) * u0_0, -65504.0f, 65504.0f));
                    h_row1[ulong(o0)] = half(clamp((g0_1 / (1.0f + exp(-g0_1))) * u0_1, -65504.0f, 65504.0f));
                }
                if (v1) {
                    h_ptr[ulong(o0 + 1)]  = half(clamp((g1_0 / (1.0f + exp(-g1_0))) * u1_0, -65504.0f, 65504.0f));
                    h_row1[ulong(o0 + 1)] = half(clamp((g1_1 / (1.0f + exp(-g1_1))) * u1_1, -65504.0f, 65504.0f));
                }
            }
            return;
        }
    }

    constexpr int K_HALF = 4;
    // 16-byte aligned 8 KiB reduction buffer (aliased per-SG as 1 KiB half sX tile during DIRECT_X K-loop).
    threadgroup uint4 red_raw[2 * K_HALF][64];
    threadgroup int s_tok[DIRECT_X ? 16 : 1];
    const bool is_up = (int(sg) >= K_HALF);
    const int ksg = is_up ? (int(sg) - K_HALF) : int(sg);
    const int n_sb = a.ni >> 8;
    const int sb_start = (ksg * n_sb) / K_HALF;
    const int sb_end   = ((ksg + 1) * n_sb) / K_HALF;
    device const uchar* w_src = is_up ? wu_base : wg_base;
    const int tid = int(sg) * 32 + int(lane);
    threadgroup float* red_sg = reinterpret_cast<threadgroup float*>(red_raw[sg]);

    // Tile rows by 16 for M > 16 and duplicate-expert immunity.
    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = min(16, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (DIRECT_X) {
            if (tid < rm) {
                s_tok[tid] = grp->member[s0 + r0 + tid] / a.n_used;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        moe_a10_coop_1acc_run<FMT, DIRECT_X>(
            w_src, a.row_bytes, a.no, n0, a.ni, rm, sb_start, sb_end,
            DIRECT_X ? x_base : (x_base + ulong(s0 + r0) * ulong(a.ni)),
            s_tok, red_sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int tot_el = rm * 16;
        if (tid < tot_el) {
            float g_v = reinterpret_cast<threadgroup const float*>(red_raw[0])[tid];
            float u_v = reinterpret_cast<threadgroup const float*>(red_raw[K_HALF])[tid];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_HALF; ++s) {
                g_v += reinterpret_cast<threadgroup const float*>(red_raw[s])[tid];
                u_v += reinterpret_cast<threadgroup const float*>(red_raw[K_HALF + s])[tid];
            }
            const float res = (g_v / (1.0f + exp(-g_v))) * u_v;
            const int r = tid >> 4;
            const int f = tid & 15;
            if (n0 + f < a.no) {
                h_ptr[ulong(r0 + r) * ulong(a.no) + ulong(n0 + f)] = half(clamp(res, -65504.0f, 65504.0f));
            }
        }
    }
}

// ---- Kernel 4: Unified K_SG=2 COOP_K4 (m>=2) + 0-TGSM Native half4 (m==1) Down Projection -> FP32 ----
// NW in {1, 2, 4} independent 16-col K_SG=2 pairs (64, 128, or 256 threads/TG; 16, 32, or 64 output cols/TG).
// Scatters output rows back to d_out[grp->member[s0 + r]].
template <int FMT, int NW>
kernel void poly_a10_moe_dn(constant MoeA10Args& a [[buffer(0)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n_base = int(tg.x) * (NW * 16);
    if (n_base >= a.no) return;

    const int pair = int(sg) >> 1;      // 0 .. NW-1
    const int ksg  = int(sg) & 1;       // 0 .. 1
    const int n0   = n_base + pair * 16;
    const bool pair_active = (n0 < a.no);

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    device half* h_ptr = static_cast<device half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float* d_out = static_cast<device float*>(a.p[3]);

    if (m == 1) {
        if (pair_active) {
            const int slot = grp->member[s0];
            moe_a10_dn_m1_body<FMT>(w_base, a.row_bytes, h_ptr,
                                    d_out + ulong(slot) * ulong(a.no),
                                    a.ni, a.no, n0, ushort(ksg), lane);
        }
        return;
    }

    threadgroup float red[NW][2][256];  // 2 KiB (NW=1), 4 KiB (NW=2), 8 KiB (NW=4)
    const int n_sb = a.ni >> 8;
    const int sb_start = (ksg * n_sb) / 2;
    const int sb_end   = ((ksg + 1) * n_sb) / 2;
    const int pair_tid = ksg * 32 + int(lane);

    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = min(16, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pair_active) {
            moe_a10_coop_1acc_run<FMT, false>(
                w_base, a.row_bytes, a.no, n0, a.ni, rm, sb_start, sb_end,
                h_ptr + ulong(r0) * ulong(a.ni), nullptr, red[pair][ksg], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pair_active) {
            const int tot_el = rm * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[pair][0][it] + red[pair][1][it];
                    const int slot = grp->member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        }
    }
}

// ---- Kernel 5: TileQ6K_N8 Routed MoE Down Projection -> FP32 (NW in {1, 2, 4}; 16/32/64 cols/TG) ----
// Matches TileQ6K_N8 layout produced by repack_q6_k_to_n8_inplace_gpu (0 B extra VRAM).
//   m == 1: 2*NW SGs each own 1 full 8-row stripe (2*NW*8 = 16*NW cols/TG), 0 TGSM, 0 barriers.
//   m >= 2: NW pairs of K_SG=2 COOP_K4 matmul2d<16,16,32> with uint4 aligned loads, r0 += 16 loop.
static inline void moe_a10_q6_n8_row_setup(device const uchar* base, int row, int no_full, int nb, int sb0,
                                           thread device const uchar*& body_ptr, thread ulong& body_step,
                                           thread device const uchar*& d_ptr, thread ulong& d_step) {
    const int full_rows = no_full & ~7;
    if (row < full_rows) {
        const int g = row >> 3;
        const int tr = row & 7;
        device const uchar* tile0 = base + (ulong(g) * ulong(nb) + ulong(sb0)) * 1680ul;
        body_ptr  = tile0 + ulong(tr) * 208ul;
        body_step = 1680ul;
        d_ptr     = tile0 + 1664ul + ulong(tr) * 2ul;
        d_step    = 1680ul;
    } else {
        const int tail = no_full - full_rows;
        const int tr = row - full_rows;
        device const uchar* tail_base = base + ulong(full_rows) * ulong(nb) * 210ul;
        const ulong idx0 = ulong(sb0) * ulong(tail) + ulong(tr);
        body_ptr  = tail_base + idx0 * 208ul;
        body_step = ulong(tail) * 208ul;
        d_ptr     = tail_base + ulong(tail) * ulong(nb) * 208ul + idx0 * 2ul;
        d_step    = ulong(tail) * 2ul;
    }
}

template <int QD>
static inline void moe_a10_decode_q6_pair_n8_f(uint qla, uint qlb, uint qha, uint qhb,
                                               float dsa, float dsb,
                                               thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | moe_a10_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | moe_a10_q6_hbit<QD>(qhb);
    wa = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa);
    wb = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb);
}

static inline float moe_a10_dot_q6k_n8_16lane(device const uint4* body, half d_h,
                                              uint n6, uint is, uint q,
                                              float4 x0, float4 x1, float4 x2, float4 x3) {
    device const uint* ql_p = reinterpret_cast<device const uint*>(body + 4u * n6 + q);
    const uint ql_0 = ql_p[is];
    const uint ql_1 = ql_p[2u + is];
    const uint qh_w = reinterpret_cast<device const uint*>(body + 8u + q)[2u * n6 + is];
    const uint2 sc2 = reinterpret_cast<device const uint2*>(body + 12)[n6];
    const char4 c0 = as_type<char4>(sc2.x);
    const char4 c1 = as_type<char4>(sc2.y);
    const float4 sc_f = is ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z);

    const uint q0 = (ql_0 & 0x0F0F0F0Fu)         | ((qh_w << 4u) & 0x30303030u);
    const uint q1 = (ql_1 & 0x0F0F0F0Fu)         | ((qh_w << 2u) & 0x30303030u);
    const uint q2 = ((ql_0 >> 4u) & 0x0F0F0F0Fu) | (qh_w & 0x30303030u);
    const uint q3 = ((ql_1 >> 4u) & 0x0F0F0F0Fu) | ((qh_w >> 2u) & 0x30303030u);

    const float4 p0 = (float4(as_type<uchar4>(q0)) - 32.0f) * x0;
    const float4 p1 = (float4(as_type<uchar4>(q1)) - 32.0f) * x1;
    const float4 p2 = (float4(as_type<uchar4>(q2)) - 32.0f) * x2;
    const float4 p3 = (float4(as_type<uchar4>(q3)) - 32.0f) * x3;
    const float4 av = float4((p0.x + p0.y) + (p0.z + p0.w),
                             (p1.x + p1.y) + (p1.z + p1.w),
                             (p2.x + p2.y) + (p2.z + p2.w),
                             (p3.x + p3.y) + (p3.z + p3.w));
    return float(d_h) * dot(sc_f, av);
}

template <int NW>
kernel void poly_a10_moe_dn_n8(constant MoeA10Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    device const MmvqIdsGroup* grp = static_cast<device const MmvqIdsGroup*>(a.p[1]);
    const int g = int(tg.y);
    if (g >= grp->n_groups) return;
    const int s0 = grp->start[g];
    const int m = grp->start[g + 1] - s0;
    if (m <= 0) return;
    const int eid = grp->expert_id[g];
    if (eid < 0) return;
    const int n_base = int(tg.x) * (NW * 16);
    if (n_base >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.w_off;
    device half* h_ptr = static_cast<device half*>(a.p[2]) + ulong(s0) * ulong(a.ni);
    device float* d_out = static_cast<device float*>(a.p[3]);
    const int nb = a.ni >> 8;

    // m == 1: each of the 2*NW SGs owns 1 full 8-row TileQ6K_N8 stripe (16*NW cols/TG).
    if (m == 1) {
        const int stripe_row0 = n_base + int(sg) * 8;
        if (stripe_row0 >= a.no) return;
        const int slot = grp->member[s0];
        device float* y_row = d_out + ulong(slot) * ulong(a.no) + ulong(stripe_row0);
        device const half4* h4 = reinterpret_cast<device const half4*>(h_ptr);

        const uint ix   = uint(lane) >> 4u;
        const uint ltid = uint(lane) & 15u;
        const uint n6   = ltid >> 3u;
        const uint l4   = ltid & 7u;
        const uint is   = l4 >> 2u;
        const uint q    = l4 & 3u;

        float acc[8];
#pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

        if (stripe_row0 + 8 <= (a.no & ~7)) {
            device const uchar* tile = w_base + (ulong(stripe_row0 >> 3) * ulong(nb) + ulong(ix)) * 1680ul;
            for (int sb = int(ix); sb < nb; sb += 2) {
                device const half4* xb = h4 + ulong(sb) * 64ul + ulong(32u * n6);
                const float4 x0 = float4(xb[      l4]);
                const float4 x1 = float4(xb[ 8u + l4]);
                const float4 x2 = float4(xb[16u + l4]);
                const float4 x3 = float4(xb[24u + l4]);
                device const half* d_tile = reinterpret_cast<device const half*>(tile + 1664ul);
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(r) * 208ul);
                    acc[r] += moe_a10_dot_q6k_n8_16lane(body, d_tile[r], n6, is, q, x0, x1, x2, x3);
                }
                tile += 3360ul;
            }
        } else {
            for (int r = 0; r < 8; ++r) {
                if (stripe_row0 + r < a.no) {
                    device const uchar* bp = nullptr;
                    device const uchar* dp = nullptr;
                    ulong bs = 0ul, ds = 0ul;
                    moe_a10_q6_n8_row_setup(w_base, stripe_row0 + r, a.no, nb, int(ix), bp, bs, dp, ds);
                    for (int sb = int(ix); sb < nb; sb += 2) {
                        device const half4* xb = h4 + ulong(sb) * 64ul + ulong(32u * n6);
                        const float4 x0 = float4(xb[      l4]);
                        const float4 x1 = float4(xb[ 8u + l4]);
                        const float4 x2 = float4(xb[16u + l4]);
                        const float4 x3 = float4(xb[24u + l4]);
                        const half d_h = *reinterpret_cast<device const half*>(dp);
                        acc[r] += moe_a10_dot_q6k_n8_16lane(reinterpret_cast<device const uint4*>(bp),
                                                            d_h, n6, is, q, x0, x1, x2, x3);
                        bp += bs * 2ul;
                        dp += ds * 2ul;
                    }
                }
            }
        }
#pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) {
            const float tot = simd_sum(acc[r]);
            if (lane == 0u && stripe_row0 + r < a.no) y_row[r] = tot;
        }
        return;
    }

    // m >= 2: NW pairs of K_SG=2 COOP_K4 matmul2d<16,16,32>.
    const int pair = int(sg) >> 1;
    const int ksg  = int(sg) & 1;
    const int n0   = n_base + pair * 16;
    const bool pair_active = (n0 < a.no);
    const int sb_start = (ksg * nb) / 2;
    const int sb_end   = ((ksg + 1) * nb) / 2;
    const int pair_tid = ksg * 32 + int(lane);
    const int full_rows = a.no & ~7;

    threadgroup float red[NW][2][256];

    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    const uint16_t half_cap = rw.get_capacity() / 2;

    for (int r0 = 0; r0 < m; r0 += 16) {
        const int rm = min(16, m - r0);
        if (r0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pair_active) {
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
                h_ptr + ulong(r0) * ulong(a.ni), dextents<int32_t, 2>(a.ni, rm));
            auto mA0 = tX.slice(0, 0);
            auto acc = op.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            }

            if (half_cap == 8 && (n0 + 16 <= full_rows)) {
                const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
                const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
                const int wrow0 = n0 + ix0[1];
                const int wrow1 = n0 + ix1[1];
                const uint q0 = uint(ix0[0]) >> 2u;
                const uint q1 = uint(ix1[0]) >> 2u;
                const uint tr0 = uint(wrow0 & 7);
                const uint tr1 = uint(wrow1 & 7);
                device const uchar* tile0 = w_base + (ulong(wrow0 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
                device const uchar* tile1 = w_base + (ulong(wrow1 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;

#define MOE_A10_Q6N8_STEP(N6, QD, QL0A, QL0B, QH0A, QH0B, QL1A, QL1B, QH1A, QH1B, DS0A, DS0B, DS1A, DS1B) \
                { \
                    half4 w0a, w0b, w1a, w1b; \
                    moe_a10_decode_q6_pair_n8_f<QD>(QL0A, QL0B, QH0A, QH0B, DS0A, DS0B, w0a, w0b); \
                    moe_a10_decode_q6_pair_n8_f<QD>(QL1A, QL1B, QH1A, QH1B, DS1A, DS1B, w1a, w1b); \
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                    auto mA = tX.slice((sb << 8) + ((N6) << 7) + ((QD) << 5), 0); \
                    op.run(mA, rw, acc); \
                }

                for (int sb = sb_start; sb < sb_end; ++sb) {
                    const float d0_f = float(*reinterpret_cast<device const half*>(tile0 + 1664ul + ulong(tr0) * 2ul));
                    const float d1_f = float(*reinterpret_cast<device const half*>(tile1 + 1664ul + ulong(tr1) * 2ul));
                    device const uint4* body0 = reinterpret_cast<device const uint4*>(tile0 + ulong(tr0) * 208ul);
                    device const uint4* body1 = reinterpret_cast<device const uint4*>(tile1 + ulong(tr1) * 208ul);
                    const uint4 sc0 = body0[12];
                    const uint4 sc1 = body1[12];
                    const uint4 qh0 = body0[8u + q0];
                    const uint4 qh1 = body1[8u + q1];
                    {
                        const uint4 ql0 = body0[q0];
                        const uint4 ql1 = body1[q1];
                        const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                        const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                        const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                        const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                        MOE_A10_Q6N8_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                        MOE_A10_Q6N8_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                        MOE_A10_Q6N8_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                        MOE_A10_Q6N8_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                    }
                    {
                        const uint4 ql0 = body0[4u + q0];
                        const uint4 ql1 = body1[4u + q1];
                        const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                        const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                        const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                        const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                        MOE_A10_Q6N8_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                        MOE_A10_Q6N8_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                        MOE_A10_Q6N8_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                        MOE_A10_Q6N8_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                    }
                    tile0 += 1680ul;
                    tile1 += 1680ul;
                }
#undef MOE_A10_Q6N8_STEP
            } else {
                for (int sb = sb_start; sb < sb_end; ++sb) {
                    for (int n6 = 0; n6 < 2; ++n6) {
                        for (int qd = 0; qd < 4; ++qd) {
                            const int k0 = (sb << 8) + (n6 << 7) + (qd << 5);
#pragma clang loop unroll(full)
                            for (uint16_t i = 0; i < half_cap; i += 4) {
                                const auto ix = rw.get_multidimensional_index(i);
                                const int col = n0 + ix[1];
                                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                                if (col < a.no) {
                                    device const uchar* bp = nullptr;
                                    device const uchar* dp = nullptr;
                                    ulong bs = 0ul, ds = 0ul;
                                    moe_a10_q6_n8_row_setup(w_base, col, a.no, nb, sb, bp, bs, dp, ds);
                                    device const uint4* body = reinterpret_cast<device const uint4*>(bp);
                                    const float d_f = float(*reinterpret_cast<device const half*>(dp));
                                    const uint q = uint(ix[0]) >> 2u;
                                    const uint4 ql = body[4u * uint(n6) + q];
                                    const uint4 qhp = body[8u + q];
                                    const uint4 sc = body[12];
                                    const uint qla = (qd & 1) ? ql.z : ql.x;
                                    const uint qlb = (qd & 1) ? ql.w : ql.y;
                                    const uint qha = n6 ? qhp.z : qhp.x;
                                    const uint qhb = n6 ? qhp.w : qhp.y;
                                    const char4 sc4 = as_type<char4>(n6 ? ((qd >= 2) ? sc.w : sc.z) : ((qd >= 2) ? sc.y : sc.x));
                                    const float dsa = float((qd & 1) ? sc4.z : sc4.x) * d_f;
                                    const float dsb = float((qd & 1) ? sc4.w : sc4.y) * d_f;
                                    const uint sl = (qd >= 2) ? 4u : 0u;
                                    const uint shh = uint(2 * qd);
                                    const uint qa = ((qla >> sl) & 0x0F0F0F0Fu) | (((qha >> shh) & 0x03030303u) << 4u);
                                    const uint qb = ((qlb >> sl) & 0x0F0F0F0Fu) | (((qhb >> shh) & 0x03030303u) << 4u);
                                    w0 = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa);
                                    w1 = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb);
                                }
                                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                                const uint16_t j2 = i + half_cap;
                                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
                            }
                            auto mA = tX.slice(k0, 0);
                            op.run(mA, rw, acc);
                        }
                    }
                }
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
                red[pair][ksg], dextents<int32_t, 2>(16, 16));
            acc.store(tRed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pair_active) {
            const int tot_el = rm * 16;
            for (int it = pair_tid; it < tot_el; it += 64) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) {
                    const float sum = red[pair][0][it] + red[pair][1][it];
                    const int slot = grp->member[s0 + r0 + r];
                    d_out[ulong(slot) * ulong(a.no) + ulong(n0 + f)] = sum;
                }
            }
        }
    }
}

template [[host_name("poly_a10_moe_gu_q6_K")]]        kernel decltype(poly_a10_moe_gu<1, false>) poly_a10_moe_gu<1, false>;
template [[host_name("poly_a10_moe_gu_q4_K")]]        kernel decltype(poly_a10_moe_gu<2, false>) poly_a10_moe_gu<2, false>;
template [[host_name("poly_a10_moe_gu_q5_K")]]        kernel decltype(poly_a10_moe_gu<3, false>) poly_a10_moe_gu<3, false>;
template [[host_name("poly_a10_moe_gu_direct_q6_K")]]     kernel decltype(poly_a10_moe_gu<1, true>)        poly_a10_moe_gu<1, true>;
template [[host_name("poly_a10_moe_gu_direct_q4_K")]]     kernel decltype(poly_a10_moe_gu<2, true>)        poly_a10_moe_gu<2, true>;
template [[host_name("poly_a10_moe_gu_direct_q5_K")]]     kernel decltype(poly_a10_moe_gu<3, true>)        poly_a10_moe_gu<3, true>;
template [[host_name("poly_a10_moe_gu_direct_m2r_q6_K")]] kernel decltype(poly_a10_moe_gu<1, true, true>)  poly_a10_moe_gu<1, true, true>;
template [[host_name("poly_a10_moe_gu_direct_m2r_q4_K")]] kernel decltype(poly_a10_moe_gu<2, true, true>)  poly_a10_moe_gu<2, true, true>;
template [[host_name("poly_a10_moe_gu_direct_m2r_q5_K")]] kernel decltype(poly_a10_moe_gu<3, true, true>)  poly_a10_moe_gu<3, true, true>;
template [[host_name("poly_a10_moe_dn_q6_K")]]        kernel decltype(poly_a10_moe_dn<1, 1>)     poly_a10_moe_dn<1, 1>;
template [[host_name("poly_a10_moe_dn_q4_K")]]        kernel decltype(poly_a10_moe_dn<2, 1>)     poly_a10_moe_dn<2, 1>;
template [[host_name("poly_a10_moe_dn_q5_K")]]        kernel decltype(poly_a10_moe_dn<3, 1>)     poly_a10_moe_dn<3, 1>;
template [[host_name("poly_a10_moe_dn_w32_q6_K")]]    kernel decltype(poly_a10_moe_dn<1, 2>)     poly_a10_moe_dn<1, 2>;
template [[host_name("poly_a10_moe_dn_w32_q4_K")]]    kernel decltype(poly_a10_moe_dn<2, 2>)     poly_a10_moe_dn<2, 2>;
template [[host_name("poly_a10_moe_dn_w32_q5_K")]]    kernel decltype(poly_a10_moe_dn<3, 2>)     poly_a10_moe_dn<3, 2>;
template [[host_name("poly_a10_moe_dn_w64_q6_K")]]    kernel decltype(poly_a10_moe_dn<1, 4>)     poly_a10_moe_dn<1, 4>;
template [[host_name("poly_a10_moe_dn_w64_q4_K")]]    kernel decltype(poly_a10_moe_dn<2, 4>)     poly_a10_moe_dn<2, 4>;
template [[host_name("poly_a10_moe_dn_w64_q5_K")]]    kernel decltype(poly_a10_moe_dn<3, 4>)     poly_a10_moe_dn<3, 4>;
template [[host_name("poly_a10_moe_dn_n8_q6_K")]]     kernel decltype(poly_a10_moe_dn_n8<1>)     poly_a10_moe_dn_n8<1>;
template [[host_name("poly_a10_moe_dn_n8_w32_q6_K")]] kernel decltype(poly_a10_moe_dn_n8<2>)     poly_a10_moe_dn_n8<2>;
template [[host_name("poly_a10_moe_dn_n8_w64_q6_K")]] kernel decltype(poly_a10_moe_dn_n8<4>)     poly_a10_moe_dn_n8<4>;
