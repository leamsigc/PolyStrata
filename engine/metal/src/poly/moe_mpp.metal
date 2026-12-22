// metal/src/poly/moe_mpp.metal - Apple10 Metal 4 MPP COOP_K4 direct-dequant kernels for strata-poly:
//  1) Zero-sync GPU-planned MoE (poly_moe_plan_{hist,scan,clear,place} + poly_moe_gather_f16 +
//     poly_moe_gu6 + poly_moe_down6): 0 CPU-GPU syncs per layer, 0 TG weight staging, 0 K-loop barriers,
//     direct scatter of valid rows into dx_ (zero YE buffer, skips padding writes).
//  2) Direct-dequant COOP_K4 dense FP16 GEMM (poly_mm_k4_f16): fixes short-prompt n<128 & >64 MiB heads.
//  3) Direct-dequant COOP_K4 verify/batch Q8_1 GEMM (poly_mm_k4_q8): rows=4..16 single, indexed (row_ids),
//     and multi-matrix (kind==9), per-SG xa[SG][16*32] with ZERO threadgroup_barrier in K loop.
// Prepended by moe_mpp.cpp with metal_stdlib + strata-quant-common.h (GGML_COMMON_DECL_METAL / IMPL_METAL) + dequant.metal.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#define T_Q4_0    2
#define T_Q5_0    6
#define T_Q5_1    7
#define T_Q8_0    8
#define T_Q2_K    10
#define T_Q3_K    11
#define T_Q4_K    12
#define T_Q5_K    13
#define T_Q6_K    14
#define T_IQ2_XXS 16
#define T_IQ2_XS  17
#define T_IQ3_XXS 18
#define T_IQ4_NL  20
#define T_IQ3_S   21
#define T_IQ2_S   22
#define T_IQ4_XS  23
#define T_NVFP4   40

template <int F> struct mpp_fmt;
template <> struct mpp_fmt<T_Q4_0>    { enum { QK = 32,  BB = 18,  TAB = 1 }; };
template <> struct mpp_fmt<T_Q5_0>    { enum { QK = 32,  BB = 22,  TAB = 1 }; };
template <> struct mpp_fmt<T_Q5_1>    { enum { QK = 32,  BB = 24,  TAB = 1 }; };
template <> struct mpp_fmt<T_Q8_0>    { enum { QK = 32,  BB = 34,  TAB = 1 }; };
template <> struct mpp_fmt<T_Q2_K>    { enum { QK = 256, BB = 84,  TAB = 1 }; };
template <> struct mpp_fmt<T_Q3_K>    { enum { QK = 256, BB = 110, TAB = 1 }; };
template <> struct mpp_fmt<T_Q4_K>    { enum { QK = 256, BB = 144, TAB = 1 }; };
template <> struct mpp_fmt<T_Q5_K>    { enum { QK = 256, BB = 176, TAB = 1 }; };
template <> struct mpp_fmt<T_Q6_K>    { enum { QK = 256, BB = 210, TAB = 1 }; };
template <> struct mpp_fmt<T_NVFP4>   { enum { QK = 64,  BB = 36,  TAB = 1 }; };
template <> struct mpp_fmt<T_IQ4_NL>  { enum { QK = 32,  BB = 18,  TAB = 256 }; };
template <> struct mpp_fmt<T_IQ4_XS>  { enum { QK = 256, BB = 136, TAB = 256 }; };
template <> struct mpp_fmt<T_IQ3_XXS> { enum { QK = 256, BB = 98,  TAB = 256 + 32 }; };
template <> struct mpp_fmt<T_IQ3_S>   { enum { QK = 256, BB = 110, TAB = 512 + 32 }; };
template <> struct mpp_fmt<T_IQ2_XXS> { enum { QK = 256, BB = 66,  TAB = 512 + 32 }; };
template <> struct mpp_fmt<T_IQ2_XS>  { enum { QK = 256, BB = 74,  TAB = 1024 + 32 }; };
template <> struct mpp_fmt<T_IQ2_S>   { enum { QK = 256, BB = 82,  TAB = 2048 + 32 }; };

static inline half hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
static inline half4 hsat4(float4 v) { return half4(clamp(v, -65504.0f, 65504.0f)); }
static inline uint rd32(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16);
}
static inline float rdh(device const uchar* p) { return float(*reinterpret_cast<device const half*>(p)); }
static inline float4 nib4(uint v, int hi) {
    const uint s = hi ? (v >> 4) : v;
    return float4(as_type<uchar4>(s & 0x0F0F0F0Fu));
}
static inline void scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        d = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
static inline half4 w4_signed(uint g, uint s, float sc) {
    const uchar4 v = as_type<uchar4>(g);
    const float4 q = float4((s & 1u) ? -float(v[0]) : float(v[0]),
                            (s & 2u) ? -float(v[1]) : float(v[1]),
                            (s & 4u) ? -float(v[2]) : float(v[2]),
                            (s & 8u) ? -float(v[3]) : float(v[3]));
    return half4(q * sc);
}
constexpr constant static int8_t kvalues_fp4_i[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};
static inline float ue4m3_to_f32_half(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint exp = (uint(x) >> 3) & 0xFu, man = uint(x) & 0x7u;
    return exp == 0 ? float(man) * 0.0009765625f : as_type<float>(((exp + 119u) << 23) | (man << 20));
}

template <int F> static inline void load_tab(threadgroup uint*, ushort, ushort) {}
static inline void load_signs(threadgroup uint* tab, int at, ushort tid, ushort nth) {
    threadgroup uchar* s = reinterpret_cast<threadgroup uchar*>(tab + at);
    for (int i = int(tid); i < 128; i += int(nth)) s[i] = ksigns_iq2xs[i];
}
template <> inline void load_tab<T_IQ3_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 256; i += int(nth)) tab[i] = iq3xxs_grid[i];
    load_signs(tab, 256, tid, nth);
}
template <> inline void load_tab<T_IQ3_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 512; i += int(nth)) tab[i] = iq3s_grid[i];
    load_signs(tab, 512, tid, nth);
}
template <> inline void load_tab<T_IQ2_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 256; i += int(nth)) {
        tab[2 * i] = uint(iq2xxs_grid[i]);
        tab[2 * i + 1] = uint(iq2xxs_grid[i] >> 32);
    }
    load_signs(tab, 512, tid, nth);
}
template <> inline void load_tab<T_IQ2_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 512; i += int(nth)) {
        tab[2 * i] = uint(iq2xs_grid[i]);
        tab[2 * i + 1] = uint(iq2xs_grid[i] >> 32);
    }
    load_signs(tab, 1024, tid, nth);
}
template <> inline void load_tab<T_IQ2_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 1024; i += int(nth)) {
        tab[2 * i] = uint(iq2s_grid[i]);
        tab[2 * i + 1] = uint(iq2s_grid[i] >> 32);
    }
    load_signs(tab, 2048, tid, nth);
}
template <> inline void load_tab<T_IQ4_NL>(threadgroup uint* tab, ushort tid, ushort nth) {
    for (int i = int(tid); i < 256; i += int(nth))
        tab[i] = as_type<uint>(half2(half(kvalues_iq4nl[i & 15]), half(kvalues_iq4nl[i >> 4])));
}
template <> inline void load_tab<T_IQ4_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    load_tab<T_IQ4_NL>(tab, tid, nth);
}

// Paired 8-weight decoders W8<F>: decodes values k..k+3 -> a and k+16..k+19 -> b (k % 32 < 16) in one 32-group,
// matching Apple10's COOP_K4 right-input cooperative tensor layout (element i + cap/2 is (k + 16, n)).
template <int F> struct W8;

template <> struct W8<T_Q8_0> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 5) * 34;
        const float d = rdh(bl);
        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl + 2 + (k & 15));
        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
        a = half4(float4(as_type<char4>(va)) * d);
        b = half4(float4(as_type<char4>(vb)) * d);
    }
};
template <> struct W8<T_Q4_0> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 5) * 18;
        const float d = rdh(bl);
        device const ushort* p = reinterpret_cast<device const ushort*>(bl + 2 + (k & 15));
        const uint v = uint(p[0]) | (uint(p[1]) << 16);
        a = half4((nib4(v, 0) - 8.0f) * d);
        b = half4((nib4(v, 1) - 8.0f) * d);
    }
};
template <> struct W8<T_Q5_0> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 5) * 22;
        const float d = rdh(bl);
        const uint hb = rd32(bl + 2);
        const int j = k & 15;
        device const ushort* p = reinterpret_cast<device const ushort*>(bl + 6 + j);
        const uint v = uint(p[0]) | (uint(p[1]) << 16);
        float4 wa, wb;
        for (int c = 0; c < 4; ++c) {
            const uint qv = (v >> (8 * c)) & 0xFFu;
            wa[c] = float((int(qv & 15u) | int(((hb >> (j + c)) & 1u) << 4)) - 16) * d;
            wb[c] = float((int(qv >> 4) | int(((hb >> (j + 16 + c)) & 1u) << 4)) - 16) * d;
        }
        a = half4(wa);
        b = half4(wb);
    }
};
template <> struct W8<T_Q5_1> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 5) * 24;
        const float d = rdh(bl), m = rdh(bl + 2);
        const uint hb = *reinterpret_cast<device const uint*>(bl + 4);
        const int j = k & 15;
        const uint v = *reinterpret_cast<device const uint*>(bl + 8 + j);
        float4 wa, wb;
        for (int c = 0; c < 4; ++c) {
            const uint qv = (v >> (8 * c)) & 0xFFu;
            wa[c] = float(int(qv & 15u) | int(((hb >> (j + c)) & 1u) << 4)) * d + m;
            wb[c] = float(int(qv >> 4) | int(((hb >> (j + 16 + c)) & 1u) << 4)) * d + m;
        }
        a = half4(wa);
        b = half4(wb);
    }
};
template <> struct W8<T_Q2_K> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 84;
        const int j = k & 255, n = j >> 7, jj = j & 127, jg = jj >> 5, l = jj & 15;
        const uchar s1 = bl[8 * n + 2 * jg], s2 = bl[8 * n + 2 * jg + 1];
        const float d = rdh(bl + 80), dm = rdh(bl + 82);
        const float dl1 = d * float(s1 & 0xFu), ml1 = dm * float(s1 >> 4);
        const float dl2 = d * float(s2 & 0xFu), ml2 = dm * float(s2 >> 4);
        device const uint* q = reinterpret_cast<device const uint*>(bl + 16 + 32 * n + l);
        const uint sh = uint(2 * jg);
        const float4 qa = float4(as_type<uchar4>((q[0] >> sh) & 0x03030303u));
        const float4 qb = float4(as_type<uchar4>((q[4] >> sh) & 0x03030303u));
        a = half4(dl1 * qa - ml1);
        b = half4(dl2 * qb - ml2);
    }
};
template <> struct W8<T_Q3_K> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 110;
        const int j = k & 255, n = j >> 7, jj = j & 127, jg = jj >> 5, l = jj & 15;
        device const uchar* s = bl + 96;
        const int i1 = 8 * n + 2 * jg, i2 = i1 + 1;
        const int sc1 = (i1 < 8 ? (s[i1] & 0xF) : (s[i1 - 8] >> 4)) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int sc2 = (i2 < 8 ? (s[i2] & 0xF) : (s[i2 - 8] >> 4)) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(bl + 108);
        const float dl1 = d * float(sc1 - 32), dl2 = d * float(sc2 - 32);
        device const uchar* qs = bl + 32 + 32 * n + l;
        device const uchar* hm = bl + l;
        const uint bit = 1u << (4 * n + jg), sh = uint(2 * jg);
        float4 wa, wb;
        for (int c = 0; c < 4; ++c) {
            wa[c] = dl1 * float(int((qs[c] >> sh) & 3u) - ((hm[c] & bit) ? 0 : 4));
            wb[c] = dl2 * float(int((qs[16 + c] >> sh) & 3u) - ((hm[16 + c] & bit) ? 0 : 4));
        }
        a = half4(wa);
        b = half4(wb);
    }
};
template <> struct W8<T_Q4_K> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 144;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = rdh(bl) * s, m1 = rdh(bl + 2) * mm;
        device const uint* q = reinterpret_cast<device const uint*>(bl + 16 + 32 * c + l);
        a = half4(d1 * nib4(q[0], hi) - m1);
        b = half4(d1 * nib4(q[4], hi) - m1);
    }
};
template <> struct W8<T_Q5_K> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 176;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = rdh(bl) * s, m1 = rdh(bl + 2) * mm;
        device const uint* qh = reinterpret_cast<device const uint*>(bl + 16 + l);
        device const uint* ql = reinterpret_cast<device const uint*>(bl + 48 + 32 * c + l);
        const uint sh = uint(2 * c + hi);
        const float4 ha = float4(as_type<uchar4>((qh[0] >> sh) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((qh[4] >> sh) & 0x01010101u)) * 16.0f;
        a = half4(d1 * (nib4(ql[0], hi) + ha) - m1);
        b = half4(d1 * (nib4(ql[4], hi) + hb) - m1);
    }
};
template <> struct W8<T_Q6_K> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 210;
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uchar* ql = bl + 64 * n + l + ((qd & 1) ? 32 : 0);
        device const uchar* qh = bl + 128 + 32 * n + l;
        const float d = rdh(bl + 208);
        device const char* sc = reinterpret_cast<device const char*>(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = rd32(ql), lb = rd32(ql + 16);
        const uint ha = rd32(qh), hb = rd32(qh + 16);
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu)) | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu)) | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }
};
template <> struct W8<T_IQ4_XS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 136;
        const int j = k & 255, ib = j >> 5, o = j & 15;
        const uint sh = *reinterpret_cast<device const ushort*>(bl + 2);
        const int ls = int((bl[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | int(((sh >> (2 * ib)) & 3u) << 4);
        const float s = rdh(bl) * float(ls - 32);
        device const uchar* qs = bl + 8 + 16 * ib + o;
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const half2 w = as_type<half2>(tab[qs[c]]);
            qa[c] = float(w.x);
            qb[c] = float(w.y);
        }
        a = half4(qa * s);
        b = half4(qb * s);
    }
};
template <> struct W8<T_IQ4_NL> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 5) * 18;
        const float d = rdh(bl);
        device const uchar* qs = bl + 2 + (k & 15);
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const half2 w = as_type<half2>(tab[qs[c]]);
            qa[c] = float(w.x);
            qb[c] = float(w.y);
        }
        a = half4(qa * d);
        b = half4(qb * d);
    }
};
template <> struct W8<T_IQ3_XXS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 98;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint aux = rd32(bl + 2 + 64 + 4 * ib);
        threadgroup const uchar* ks = reinterpret_cast<threadgroup const uchar*>(tab + 256);
        const float sc = rdh(bl) * (0.5f + float(aux >> 28)) * 0.5f;
        device const uchar* qs = bl + 2 + 8 * ib + hh;
        const uint s0 = ks[(aux >> (7 * l)) & 127u];
        const uint s1 = ks[(aux >> (7 * (l + 2))) & 127u];
        a = w4_signed(tab[qs[2 * l]], hh ? (s0 >> 4) : s0, sc);
        b = w4_signed(tab[qs[2 * l + 4]], hh ? (s1 >> 4) : s1, sc);
    }
};
template <> struct W8<T_IQ3_S> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 110;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint qh = bl[66 + ib], scb = bl[106 + (ib >> 1)];
        const float sc = rdh(bl) * float(1 + 2 * ((scb >> (4 * (ib & 1))) & 15));
        const int l1 = l + 2;
        const uint i0 = hh ? (uint(bl[2 + 8 * ib + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u))
                           : (uint(bl[2 + 8 * ib + 2 * l]) | ((qh << (8 - 2 * l)) & 256u));
        const uint i1 = hh ? (uint(bl[2 + 8 * ib + 2 * l1 + 1]) | ((qh << (7 - 2 * l1)) & 256u))
                           : (uint(bl[2 + 8 * ib + 2 * l1]) | ((qh << (8 - 2 * l1)) & 256u));
        const uint s0 = bl[74 + 4 * ib + l], s1 = bl[74 + 4 * ib + l1];
        a = w4_signed(tab[i0], hh ? (s0 >> 4) : s0, sc);
        b = w4_signed(tab[i1], hh ? (s1 >> 4) : s1, sc);
    }
};
template <> struct W8<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 66;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint a0 = rd32(bl + 2 + 8 * ib), a1 = rd32(bl + 2 + 8 * ib + 4);
        threadgroup const uchar* ks = reinterpret_cast<threadgroup const uchar*>(tab + 512);
        const float sc = rdh(bl) * (0.5f + float(a1 >> 28)) * 0.25f;
        const uint i0 = (a0 >> (8 * l)) & 255u, i1 = (a0 >> (8 * (l + 2))) & 255u;
        const uint s0 = ks[(a1 >> (7 * l)) & 127u], s1 = ks[(a1 >> (7 * (l + 2))) & 127u];
        a = w4_signed(tab[2 * i0 + hh], hh ? (s0 >> 4) : s0, sc);
        b = w4_signed(tab[2 * i1 + hh], hh ? (s1 >> 4) : s1, sc);
    }
};
template <> struct W8<T_IQ2_XS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 74;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        device const ushort* q = reinterpret_cast<device const ushort*>(bl + 2) + 4 * ib;
        const uint v0 = q[l], v1 = q[l + 2];
        const uint scb = bl[66 + ib];
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float((scb >> (4 * (l >> 1))) & 15)) * 0.25f;
        const float sc1 = d * (0.5f + float((scb >> (4 * ((l + 2) >> 1))) & 15)) * 0.25f;
        threadgroup const uchar* ks = reinterpret_cast<threadgroup const uchar*>(tab + 1024);
        const uint s0 = ks[v0 >> 9], s1 = ks[v1 >> 9];
        a = w4_signed(tab[2 * (v0 & 511u) + hh], hh ? (s0 >> 4) : s0, sc0);
        b = w4_signed(tab[2 * (v1 & 511u) + hh], hh ? (s1 >> 4) : s1, sc1);
    }
};
template <> struct W8<T_IQ2_S> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 82;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint qh = bl[66 + ib], scb = bl[74 + ib];
        const float d = rdh(bl);
        const uint i0 = uint(bl[2 + 4 * ib + l]) | ((qh << (8 - 2 * l)) & 0x300u);
        const uint i1 = uint(bl[2 + 4 * ib + l + 2]) | ((qh << (8 - 2 * (l + 2))) & 0x300u);
        const uint s0 = bl[2 + 32 + 4 * ib + l], s1 = bl[2 + 32 + 4 * ib + l + 2];
        const float sc0 = d * (0.5f + float((scb >> (4 * (l >> 1))) & 15)) * 0.25f;
        const float sc1 = d * (0.5f + float((scb >> (4 * ((l + 2) >> 1))) & 15)) * 0.25f;
        a = w4_signed(tab[2 * i0 + hh], hh ? (s0 >> 4) : s0, sc0);
        b = w4_signed(tab[2 * i1 + hh], hh ? (s1 >> 4) : s1, sc1);
    }
};
template <> struct W8<T_NVFP4> {
    static inline void run(device const uchar* row, int k, threadgroup const uint*, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 6) * 36;
        const int s = (k & 63) >> 4, j = k & 15, hi = j >> 3, o = j & 7;
        const float sc0 = ue4m3_to_f32_half(bl[s]), sc1 = ue4m3_to_f32_half(bl[s + 1]);
        device const uchar* q0 = bl + 4 + 8 * s + o;
        device const uchar* q1 = bl + 4 + 8 * (s + 1) + o;
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            qa[c] = float(kvalues_fp4_i[hi ? (q0[c] >> 4) : (q0[c] & 15)]);
            qb[c] = float(kvalues_fp4_i[hi ? (q1[c] >> 4) : (q1[c] & 15)]);
        }
        a = half4(qa * sc0);
        b = half4(qb * sc1);
    }
};

// ---- 1. Zero-Sync GPU-Planned All-Cached MoE -----------------------------------------------------------------------
struct MoePlanArgs {
    device void* p[11];   // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:srt_ent, 8:xn, 9:XS, 10:pos
    uint n_ent;
    uint topk;
    uint n_expert;
    uint ms;              // group size in 16-row subtiles (1 or 4)
    uint n_blocks;
    uint block_th;        // threads per block for hist/place (<= 1024)
    uint n_embd;
    uint max_rows;
};

kernel void poly_moe_plan_hist(constant MoePlanArgs& a [[buffer(0)]],
                               uint3 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[1024];
    for (uint e = tid; e < a.n_expert; e += a.block_th)
        atomic_store_explicit(&h[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tg.x * a.block_th + tid;
    if (i < a.n_ent) {
        const int e = static_cast<device const int*>(a.p[0])[i];
        if (e >= 0 && uint(e) < a.n_expert)
            atomic_fetch_add_explicit(&h[uint(e)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* bcnt = static_cast<device uint*>(a.p[1]);
    for (uint e = tid; e < a.n_expert; e += a.block_th)
        bcnt[tg.x * a.n_expert + e] = atomic_load_explicit(&h[e], memory_order_relaxed);
}

kernel void poly_moe_plan_scan(constant MoePlanArgs& a [[buffer(0)]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32], s_tiles[32];
    if (tid < 32) { s_rows[tid] = 0u; s_tiles[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* bcnt = static_cast<device const uint*>(a.p[1]);
    device uint* boff = static_cast<device uint*>(a.p[2]);
    device uint* eoff = static_cast<device uint*>(a.p[3]);
    device int2* tiles = static_cast<device int2*>(a.p[4]);
    device uint* meta = static_cast<device uint*>(a.p[5]);

    const uint e = tid;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }
    const uint nsub = (tot + 15u) / 16u;
    const uint rows = nsub * 16u;
    const uint nt = (nsub + a.ms - 1u) / a.ms;
    const uint pr = simd_prefix_exclusive_sum(rows);
    const uint pt = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) { s_rows[sg] = pr + rows; s_tiles[sg] = pt + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0u, otile = 0u, all_rows = 0u, all_tiles = 0u;
    for (int i = 0; i < 32; ++i) {
        if (i < int(sg)) { orow += s_rows[i]; otile += s_tiles[i]; }
        all_rows += s_rows[i];
        all_tiles += s_tiles[i];
    }
    if (e < a.n_expert) {
        const uint r0 = orow + pr, t0 = otile + pt;
        eoff[e] = r0;
        for (uint k = 0u; k < nt; ++k) {
            const uint n = min(a.ms, nsub - k * a.ms);
            tiles[t0 + k] = int2(int(e | (n << 16)), int(r0 + k * a.ms * 16u));
        }
    }
    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
    }
}

kernel void poly_moe_clear_tok(constant MoePlanArgs& a [[buffer(0)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint all_rows = static_cast<device const uint*>(a.p[5])[1];
    if (gid < all_rows) {
        static_cast<device int*>(a.p[6])[gid] = -1;
        static_cast<device int*>(a.p[7])[gid] = -1;
    }
}

kernel void poly_moe_plan_place(constant MoePlanArgs& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint local_cnt[1024];
    for (uint e = tid; e < a.n_expert; e += a.block_th)
        atomic_store_explicit(&local_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tg.x * a.block_th + tid;
    if (i >= a.n_ent) return;
    device int* pos = static_cast<device int*>(a.p[10]);
    const int e = static_cast<device const int*>(a.p[0])[i];
    if (e < 0 || uint(e) >= a.n_expert) {
        if (pos) pos[i] = -1;
        return;
    }
    const uint rank = atomic_fetch_add_explicit(&local_cnt[uint(e)], 1u, memory_order_relaxed);
    const uint row = static_cast<device const uint*>(a.p[3])[uint(e)] +
                     static_cast<device const uint*>(a.p[2])[tg.x * a.n_expert + uint(e)] + rank;
    static_cast<device int*>(a.p[6])[row] = int(i / a.topk);
    static_cast<device int*>(a.p[7])[row] = int(i);
    if (pos) pos[i] = int(row);
}

kernel void poly_moe_gather_f16(constant MoePlanArgs& a [[buffer(0)]],
                                uint row [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    const uint all_rows = static_cast<device const uint*>(a.p[5])[1];
    if (row >= all_rows) return;
    const int tok = static_cast<device const int*>(a.p[6])[row];
    device const float4* xn4 = static_cast<device const float4*>(a.p[8]);
    device half4* xs4 = static_cast<device half4*>(a.p[9]);
    const uint n4 = a.n_embd >> 2;
    const ulong dst_base = ulong(row) * ulong(n4);
    if (tok >= 0) {
        const ulong src_base = ulong(tok) * ulong(n4);
        for (uint j = tid; j < n4; j += 256u) xs4[dst_base + j] = hsat4(xn4[src_base + j]);
    } else {
        for (uint j = tid; j < n4; j += 256u) xs4[dst_base + j] = half4(0.0h);
    }
}

struct MoeMppArgs {
    device void* p[6];   // 0:table (const uchar* const*), 1:in_f16 (XS/HS), 2:out (HS/dx_), 3:tiles, 4:meta, 5:srt_ent
    ulong up_off;        // byte offset from expert slot base to up weights (gu_bytes)
    ulong down_off;      // byte offset from expert slot base to down weights (gu2)
    uint gu_row;         // bytes per gate/up row
    uint d_row;          // bytes per down row
    uint n_embd;
    uint n_ff;
    float clamp_limit;
    uint pad;
};

template <int F, int MS, int TN, int SG>
kernel void poly_moe_gu6(constant MoeMppArgs& a [[buffer(0)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]],
                         ushort tid [[thread_index_in_threadgroup]]) {
    const uint all_tiles = static_cast<device const uint*>(a.p[4])[0];
    if (tg.y >= all_tiles) return;

    constexpr int TM = 16;
    constexpr int TK = 32;
    threadgroup float ot[SG][TM * TN];
    threadgroup uint tab[mpp_fmt<F>::TAB];
    if (mpp_fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, ushort(SG * 32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int2 tl = static_cast<device const int2*>(a.p[3])[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y;
    const int n0 = (int(tg.x) * SG + int(sg)) * TN;
    if (n0 >= int(a.n_ff)) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_base = E;
    device const uchar* u_base = E + a.up_off;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(int(a.n_embd), 1 << 30));
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ru = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tX.template slice<TK, TM>(0, row0);
#define PM6_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rg)>, float>()
    auto accg0 = PM6_DST;
    auto accu0 = PM6_DST;
    auto accg1 = PM6_DST;
    auto accu1 = PM6_DST;
    auto accg2 = PM6_DST;
    auto accu2 = PM6_DST;
    auto accg3 = PM6_DST;
    auto accu3 = PM6_DST;
#undef PM6_DST
    for (uint16_t i = 0; i < accg0.get_capacity(); ++i)
        if (accg0.is_valid_element(i)) {
            accg0[i] = 0.0f; accu0[i] = 0.0f;
            if (MS > 1) { accg1[i] = 0.0f; accu1[i] = 0.0f; }
            if (MS > 2) { accg2[i] = 0.0f; accu2[i] = 0.0f; }
            if (MS > 3) { accg3[i] = 0.0f; accu3[i] = 0.0f; }
        }

    for (int k0 = 0; k0 < int(a.n_embd); k0 += TK) {
        const uint16_t half_cap = rg.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rg.get_multidimensional_index(i);
            const int k = k0 + ix[0], n_col = n0 + ix[1];
            half4 wg = half4(0.0h), wu = half4(0.0h), wg2 = half4(0.0h), wu2 = half4(0.0h);
            if (n_col < int(a.n_ff)) {
                W8<F>::run(g_base + ulong(n_col) * a.gu_row, k, tab, wg, wg2);
                W8<F>::run(u_base + ulong(n_col) * a.gu_row, k, tab, wu, wu2);
            }
            rg[i] = wg.x; rg[i + 1] = wg.y; rg[i + 2] = wg.z; rg[i + 3] = wg.w;
            ru[i] = wu.x; ru[i + 1] = wu.y; ru[i + 2] = wu.z; ru[i + 3] = wu.w;
            const uint16_t j = i + half_cap;
            rg[j] = wg2.x; rg[j + 1] = wg2.y; rg[j + 2] = wg2.z; rg[j + 3] = wg2.w;
            ru[j] = wu2.x; ru[j + 1] = wu2.y; ru[j + 2] = wu2.z; ru[j + 3] = wu2.w;
        }
        tA = tX.template slice<TK, TM>(k0, row0);
        op.run(tA, rg, accg0);
        op.run(tA, ru, accu0);
        if (MS > 1 && nsub > 1) {
            tA = tX.template slice<TK, TM>(k0, row0 + 16);
            op.run(tA, rg, accg1);
            op.run(tA, ru, accu1);
        }
        if (MS > 2 && nsub > 2) {
            tA = tX.template slice<TK, TM>(k0, row0 + 32);
            op.run(tA, rg, accg2);
            op.run(tA, ru, accu2);
        }
        if (MS > 3 && nsub > 3) {
            tA = tX.template slice<TK, TM>(k0, row0 + 48);
            op.run(tA, rg, accg3);
            op.run(tA, ru, accu3);
        }
    }

    device half* HS = static_cast<device half*>(a.p[2]);
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot[sg], dextents<int32_t, 2>(TN, TM));
#define PM6_OUT(S, AG, AU) \
    if (MS > S && nsub > S) { \
        for (uint16_t i = 0; i < AG.get_capacity(); ++i) \
            if (AG.is_valid_element(i)) { \
                float g = AG[i], u = AU[i]; \
                if (do_clamp) { g = min(g, a.clamp_limit); u = clamp(u, -a.clamp_limit, a.clamp_limit); } \
                AG[i] = (g / (1.0f + exp(-g))) * u; \
            } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        AG.store(tO); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int it = int(lane); it < TM * TN; it += 32) { \
            const int m = it / TN, f = it - m * TN; \
            if (n0 + f < int(a.n_ff)) \
                HS[ulong(row0 + S * 16 + m) * a.n_ff + ulong(n0 + f)] = hsat(ot[sg][it]); \
        } \
    }
    PM6_OUT(0, accg0, accu0)
    PM6_OUT(1, accg1, accu1)
    PM6_OUT(2, accg2, accu2)
    PM6_OUT(3, accg3, accu3)
#undef PM6_OUT
}

template <int F, int MS, int TN, int SG>
kernel void poly_moe_down6(constant MoeMppArgs& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    const uint all_tiles = static_cast<device const uint*>(a.p[4])[0];
    if (tg.y >= all_tiles) return;

    constexpr int TM = 16;
    constexpr int TK = 32;
    threadgroup float ot[SG][TM * TN];
    threadgroup uint tab[mpp_fmt<F>::TAB];
    if (mpp_fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, ushort(SG * 32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int2 tl = static_cast<device const int2*>(a.p[3])[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y;
    const int n0 = (int(tg.x) * SG + int(sg)) * TN;
    if (n0 >= int(a.n_embd)) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_base = table[e] + a.down_off;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(int(a.n_ff), 1 << 30));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tH.template slice<TK, TM>(0, row0);
#define PM6_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>()
    auto acc0 = PM6_DST;
    auto acc1 = PM6_DST;
    auto acc2 = PM6_DST;
    auto acc3 = PM6_DST;
#undef PM6_DST
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if (MS > 1) acc1[i] = 0.0f;
            if (MS > 2) acc2[i] = 0.0f;
            if (MS > 3) acc3[i] = 0.0f;
        }

    for (int k0 = 0; k0 < int(a.n_ff); k0 += TK) {
        const uint16_t half_cap = rw.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rw.get_multidimensional_index(i);
            const int n_col = n0 + ix[1];
            half4 w = half4(0.0h), w2 = half4(0.0h);
            if (n_col < int(a.n_embd)) W8<F>::run(w_base + ulong(n_col) * a.d_row, k0 + ix[0], tab, w, w2);
            rw[i] = w.x; rw[i + 1] = w.y; rw[i + 2] = w.z; rw[i + 3] = w.w;
            const uint16_t j = i + half_cap;
            rw[j] = w2.x; rw[j + 1] = w2.y; rw[j + 2] = w2.z; rw[j + 3] = w2.w;
        }
        tA = tH.template slice<TK, TM>(k0, row0);
        op.run(tA, rw, acc0);
        if (MS > 1 && nsub > 1) { tA = tH.template slice<TK, TM>(k0, row0 + 16); op.run(tA, rw, acc1); }
        if (MS > 2 && nsub > 2) { tA = tH.template slice<TK, TM>(k0, row0 + 32); op.run(tA, rw, acc2); }
        if (MS > 3 && nsub > 3) { tA = tH.template slice<TK, TM>(k0, row0 + 48); op.run(tA, rw, acc3); }
    }

    device float* dx = static_cast<device float*>(a.p[2]);
    device const int* srt_ent = static_cast<device const int*>(a.p[5]);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot[sg], dextents<int32_t, 2>(TN, TM));
#define PM6_DN_OUT(S, ACC) \
    if (MS > S && nsub > S) { \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        ACC.store(tO); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int m = 0; m < TM; ++m) { \
            const int ent = srt_ent[row0 + S * 16 + m]; \
            if (ent >= 0) { \
                device float* dst = dx + ulong(ent) * a.n_embd + ulong(n0); \
                for (int f = int(lane); f < TN; f += 32) \
                    if (n0 + f < int(a.n_embd)) dst[f] = ot[sg][m * TN + f]; \
            } \
        } \
    }
    PM6_DN_OUT(0, acc0)
    PM6_DN_OUT(1, acc1)
    PM6_DN_OUT(2, acc2)
    PM6_DN_OUT(3, acc3)
#undef PM6_DN_OUT
}

// ---- 2. Direct-Dequant COOP_K4 Dense FP16 GEMM (short-prompt n < 128 & >64 MiB heads) ------------------------------
struct MmK4Args {
    device void* p[4];   // 0:w, 1:x_f16, 2:y, 3:ids (optional)
    ulong row_bytes;
    ulong ld;
    int ni, no, rows, pad;
};

template <int F, int MS, int TN, int SG>
kernel void poly_mm_k4_f16(constant MmK4Args& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    threadgroup uint tab[mpp_fmt<F>::TAB];
    if (mpp_fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, ushort(SG * 32));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r0 = int(tg.y) * (MS * TM);
    const int n0 = (int(tg.x) * SG + int(sg)) * TN;
    if (r0 >= a.rows || n0 >= a.no) return;
    const int nsub = min(MS, (a.rows - r0 + TM - 1) / TM);

    device const uchar* w_base = static_cast<device const uchar*>(a.p[0]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(static_cast<device half*>(a.p[1]), dextents<int32_t, 2>(a.ni, a.rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, r0);
#define DK4_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>()
    auto acc0 = DK4_DST;
    auto acc1 = DK4_DST;
    auto acc2 = DK4_DST;
    auto acc3 = DK4_DST;
#undef DK4_DST
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if (MS > 1) acc1[i] = 0.0f;
            if (MS > 2) acc2[i] = 0.0f;
            if (MS > 3) acc3[i] = 0.0f;
        }

    for (int k0 = 0; k0 < a.ni; k0 += TK) {
        const uint16_t half_cap = rw.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rw.get_multidimensional_index(i);
            const int n_col = n0 + ix[1];
            half4 w = half4(0.0h), w2 = half4(0.0h);
            if (n_col < a.no) W8<F>::run(w_base + ulong(n_col) * a.row_bytes, k0 + ix[0], tab, w, w2);
            rw[i] = w.x; rw[i + 1] = w.y; rw[i + 2] = w.z; rw[i + 3] = w.w;
            const uint16_t j = i + half_cap;
            rw[j] = w2.x; rw[j + 1] = w2.y; rw[j + 2] = w2.z; rw[j + 3] = w2.w;
        }
        { auto mA = tX.slice(k0, r0); op.run(mA, rw, acc0); }
        if (MS > 1 && nsub > 1) { auto mA = tX.slice(k0, r0 + 16); op.run(mA, rw, acc1); }
        if (MS > 2 && nsub > 2) { auto mA = tX.slice(k0, r0 + 32); op.run(mA, rw, acc2); }
        if (MS > 3 && nsub > 3) { auto mA = tX.slice(k0, r0 + 48); op.run(mA, rw, acc3); }
    }

    device float* y = static_cast<device float*>(a.p[2]);
    device const int* ids = static_cast<device const int*>(a.p[3]);
#define DK4_OUT(S, ACC) \
    if (MS > S && nsub > S) { \
        for (uint16_t i = 0; i < ACC.get_capacity(); ++i) \
            if (ACC.is_valid_element(i)) { \
                const auto ix = ACC.get_multidimensional_index(i); \
                const int r = r0 + S * 16 + ix[1], f = n0 + ix[0]; \
                if (r < a.rows && f < a.no) y[ulong(ids ? ids[r] : r) * a.ld + ulong(f)] = ACC[i]; \
            } \
    }
    DK4_OUT(0, acc0)
    DK4_OUT(1, acc1)
    DK4_OUT(2, acc2)
    DK4_OUT(3, acc3)
#undef DK4_OUT
}

#define PM_GU_(nm, F, M, N, S) template [[host_name("poly_moe_gu6_" #nm "_" #M "_" #N "_" #S)]] kernel decltype(poly_moe_gu6<F, M, N, S>) poly_moe_gu6<F, M, N, S>;
#define PM_DN_(nm, F, M, N, S) template [[host_name("poly_moe_down6_" #nm "_" #M "_" #N "_" #S)]] kernel decltype(poly_moe_down6<F, M, N, S>) poly_moe_down6<F, M, N, S>;
#define PM_F16_(nm, F, M, N, S) template [[host_name("poly_mm_k4_f16_" #nm "_" #M "_" #N "_" #S)]] kernel decltype(poly_mm_k4_f16<F, M, N, S>) poly_mm_k4_f16<F, M, N, S>;

#define PM_TYPE(nm, F) \
    PM_GU_(nm, F, 1, 16, 2) PM_GU_(nm, F, 2, 16, 4) PM_GU_(nm, F, 4, 16, 4) \
    PM_DN_(nm, F, 1, 32, 2) PM_DN_(nm, F, 2, 32, 4) PM_DN_(nm, F, 4, 32, 4) \
    PM_F16_(nm, F, 1, 16, 2) PM_F16_(nm, F, 2, 16, 2) PM_F16_(nm, F, 4, 16, 1) PM_F16_(nm, F, 4, 16, 2) PM_F16_(nm, F, 4, 32, 2)

#define PM_WIDE(nm, F) \
    PM_GU_(nm, F, 2, 32, 4) PM_GU_(nm, F, 4, 32, 4) \
    PM_DN_(nm, F, 2, 64, 2) PM_DN_(nm, F, 4, 64, 2)

PM_TYPE(q4_0, T_Q4_0)
PM_TYPE(q5_0, T_Q5_0)
PM_TYPE(q5_1, T_Q5_1) PM_WIDE(q5_1, T_Q5_1)
PM_TYPE(q8_0, T_Q8_0) PM_WIDE(q8_0, T_Q8_0)
PM_TYPE(q2_K, T_Q2_K)
PM_TYPE(q3_K, T_Q3_K)
PM_TYPE(q4_K, T_Q4_K) PM_WIDE(q4_K, T_Q4_K)
PM_TYPE(q5_K, T_Q5_K) PM_WIDE(q5_K, T_Q5_K)
PM_TYPE(q6_K, T_Q6_K) PM_WIDE(q6_K, T_Q6_K)
PM_TYPE(iq2_xxs, T_IQ2_XXS)
PM_TYPE(iq2_xs, T_IQ2_XS)
PM_TYPE(iq2_s, T_IQ2_S)
PM_TYPE(iq3_xxs, T_IQ3_XXS)
PM_TYPE(iq3_s, T_IQ3_S)
PM_TYPE(iq4_nl, T_IQ4_NL)
PM_TYPE(iq4_xs, T_IQ4_XS)
PM_TYPE(nvfp4, T_NVFP4)

// ---- 4. Threadgroup-staged MoE prefill GEMMs (poly_moe_gu_tg / poly_moe_down_tg), after mm.metal's poly_mm ----------
// One threadgroup takes one plan tile (row0, nsub*16 <= TM rows of expert e) and TN outputs.  Per TK values it decodes
// the TN x TK weights once with dequant.metal's block decoders into threadgroup memory as fp16 (gate and up both for
// gu), then matmul2d over execution_simdgroups<SG> multiplies the tile's fp16 rows, read where they lie, by them.  The
// activation tensor ends at the tile's last row and at K, so the slices read nothing past either.  A tile of at most
// TM/2 rows (an expert's short last tile) runs a TM/2-row matmul2d instead.
template <typename Block, int QK, void Deq(device const Block*, short, thread half4x4&)>
static inline void moe_tg_decode(threadgroup half* wb, device const uchar* w0, ulong row_bytes, int f0, int no,
                                 int k0, int K, int TN, int TK, ushort tid, int nth) {
    for (int it = tid; it < TN * (TK / 16); it += nth) {
        const int n = it / (TK / 16), kk = (it % (TK / 16)) * 16, k = k0 + kk;
        half4x4 v = half4x4(0.0h);
        if (f0 + n < no && k < K)
            Deq(reinterpret_cast<device const Block*>(w0 + ulong(f0 + n) * row_bytes) + k / QK, short((k % QK) / 16), v);
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(wb + n * TK + kk);
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
    }
}

// dequant.metal's dequantize_q4_K with d / 16 in fp32: ggml's d / 16.h flushes a small block scale's low bits (a
// subnormal half), which put the MoE parity cases past 5e-3; W8<T_Q4_K> keeps fp32 too.
template <typename type4x4>
void dequantize_q4_K_f32d(device const block_q4_K* xb, short il, thread type4x4& reg) {
    device const uchar* q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d = il < 2 ? float(xb->d) : float(xb->d) / 16.0f;
    const float dl = d * sc[0];
    const float ml = float(xb->dmin) * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) reg[i / 4][i % 4] = dl * (q[i] & mask) - ml;
}

// The tile's rows run in a TM-row matmul2d, or a TM/2-row one when they fit (an expert's last, short tile).
template <typename Block, int QK, void Deq(device const Block*, short, thread half4x4&), int TM, int TN, int TK, int SG>
static inline void moe_gu_tg_body(constant MoeMppArgs& a, threadgroup half* wg, threadgroup half* wu, int e, int row0,
                                  int rows, int f0, ushort tid) {
    const int K = int(a.n_embd), no = int(a.n_ff);
    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* g_base = table[e];
    device const uchar* u_base = table[e] + a.up_off;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K),
                                                                dextents<int32_t, 2>(K, rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG(wg, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU(wu, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tX.slice(0, 0);
    auto accg = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(tG)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
                                                               __tensor_ops_detail::__remove_addrspace_t<decltype(tG)>, float>();
    for (uint16_t i = 0; i < accg.get_capacity(); ++i)
        if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
    for (int k0 = 0; k0 < K; k0 += TK) {
        moe_tg_decode<Block, QK, Deq>(wg, g_base, a.gu_row, f0, no, k0, K, TN, TK, tid, SG * 32);
        moe_tg_decode<Block, QK, Deq>(wu, u_base, a.gu_row, f0, no, k0, K, TN, TK, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tX.slice(k0, 0);
        op.run(mA, tG, accg);
        op.run(mA, tU, accu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device half* HS = static_cast<device half*>(a.p[2]);
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    for (uint16_t i = 0; i < accg.get_capacity(); ++i)
        if (accg.is_valid_element(i)) {
            const auto ix = accg.get_multidimensional_index(i);   // (output, row)
            const int r = ix[1], f = f0 + ix[0];
            if (r < rows && f < no) {
                float g = accg[i], u = accu[i];
                if (do_clamp) { g = min(g, a.clamp_limit); u = clamp(u, -a.clamp_limit, a.clamp_limit); }
                HS[ulong(row0 + r) * ulong(no) + ulong(f)] = hsat((g / (1.0f + exp(-g))) * u);
            }
        }
}

template <typename Block, int QK, void Deq(device const Block*, short, thread half4x4&), int TM, int TN, int TK, int SG, bool EXACT_ROWS = false>
kernel void poly_moe_gu_tg(constant MoeMppArgs& a [[buffer(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    threadgroup half wg[TN * TK];
    threadgroup half wu[TN * TK];
    const int2 tl = static_cast<device const int2*>(a.p[3])[tg.y];
    const int e = tl.x & 0xFFFF, row0 = tl.y;
    const int rows = EXACT_ROWS ? min(TM, int(uint(tl.x) >> 16u)) : min(TM, (tl.x >> 16) * 16);
    const int f0 = int(tg.x) * TN;
    if (rows <= 0) return;
    if (TM >= 64 && rows <= TM / 2) moe_gu_tg_body<Block, QK, Deq, TM / 2, TN, TK, SG>(a, wg, wu, e, row0, rows, f0, tid);
    else moe_gu_tg_body<Block, QK, Deq, TM, TN, TK, SG>(a, wg, wu, e, row0, rows, f0, tid);
}

template <typename Block, int QK, void Deq(device const Block*, short, thread half4x4&), int TM, int TN, int TK, int SG, bool CONTIG_OUT = false>
static inline void moe_down_tg_body(constant MoeMppArgs& a, threadgroup half* wb, int e, int row0, int rows, int f0,
                                    ushort tid) {
    const int K = int(a.n_ff), no = int(a.n_embd);
    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_base = table[e] + a.down_off;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(static_cast<device half*>(a.p[1]) + ulong(row0) * ulong(K),
                                                                dextents<int32_t, 2>(K, rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(wb, dextents<int32_t, 2>(TK, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA0 = tH.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
                                                              __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TK) {
        moe_tg_decode<Block, QK, Deq>(wb, w_base, a.d_row, f0, no, k0, K, TN, TK, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tH.slice(k0, 0);
        op.run(mA, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (CONTIG_OUT) {
        // Coalesced hardware tensor store into contiguous sorted YE[row0 .. row0 + rows - 1, f0 .. min(f0 + TN, no) - 1].
        // Clamped by tY's (no, rows) extents so short tails (rows < TM) never clobber the next expert and odd no never overflows.
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(
            static_cast<device float*>(a.p[2]) + ulong(row0) * ulong(no),
            dextents<int32_t, 2>(no, rows));
        acc.store(tY.slice(f0, 0));
    } else {
        device float* dx = static_cast<device float*>(a.p[2]);
        device const int* srt_ent = static_cast<device const int*>(a.p[5]);
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);   // (output, row)
                const int r = ix[1], f = f0 + ix[0];
                if (r < rows && f < no) {
                    const int ent = srt_ent[row0 + r];
                    if (ent >= 0) dx[ulong(ent) * ulong(no) + ulong(f)] = acc[i];
                }
            }
    }
}

template <typename Block, int QK, void Deq(device const Block*, short, thread half4x4&), int TM, int TN, int TK, int SG, bool CONTIG_OUT = false, bool EXACT_ROWS = false>
kernel void poly_moe_down_tg(constant MoeMppArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    threadgroup half wb[TN * TK];
    const int2 tl = static_cast<device const int2*>(a.p[3])[tg.y];
    const int e = tl.x & 0xFFFF, row0 = tl.y;
    const int rows = EXACT_ROWS ? min(TM, int(uint(tl.x) >> 16u)) : min(TM, (tl.x >> 16) * 16);
    const int f0 = int(tg.x) * TN;
    if (rows <= 0) return;
    if (TM >= 64 && rows <= TM / 2) moe_down_tg_body<Block, QK, Deq, TM / 2, TN, TK, SG, CONTIG_OUT>(a, wb, e, row0, rows, f0, tid);
    else moe_down_tg_body<Block, QK, Deq, TM, TN, TK, SG, CONTIG_OUT>(a, wb, e, row0, rows, f0, tid);
}

struct MoeCombineArgs {
    device void* p[4];   // 0:YE, 1:pos, 2:d_wts, 3:fo
    uint n_tok;
    uint n_embd;
    uint topk;
    uint pad;
};

// Coalesced weighted combine from contiguous YE into fo (matches moe_sum's += semantics into existing fo_ + finite guard).
kernel void poly_moe_combine(constant MoeCombineArgs& a [[buffer(0)]],
                             uint gid [[thread_position_in_grid]]) {
    const ulong total = ulong(a.n_tok) * ulong(a.n_embd);
    if (ulong(gid) >= total) return;
    const uint t = gid / a.n_embd;
    const uint d = gid - t * a.n_embd;
    device const float* YE = static_cast<device const float*>(a.p[0]);
    device const int* pos = static_cast<device const int*>(a.p[1]);
    device const float* wts = static_cast<device const float*>(a.p[2]);
    device float* fo = static_cast<device float*>(a.p[3]);
    const ulong base = ulong(t) * ulong(a.topk);
    float s = 0.0f;
    if (a.topk == 8u) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const int r = pos[base + k];
            const float wv = wts[base + k];
            if (r >= 0 && wv != 0.0f) {
                const float ev = YE[ulong(r) * ulong(a.n_embd) + ulong(d)];
                if (isfinite(wv) && isfinite(ev)) s = fma(wv, ev, s);
            }
        }
    } else {
        for (uint k = 0u; k < a.topk; ++k) {
            const int r = pos[base + k];
            const float wv = wts[base + k];
            if (r >= 0 && wv != 0.0f) {
                const float ev = YE[ulong(r) * ulong(a.n_embd) + ulong(d)];
                if (isfinite(wv) && isfinite(ev)) s = fma(wv, ev, s);
            }
        }
    }
    fo[ulong(t) * ulong(a.n_embd) + ulong(d)] += s;
}

// poly_moe_{gu,down}_tg_<type>_<TM>_<TN>_<TK>_<SG>: gu (64,32,64,4), down (64,64,64,4) (moe_mpp.cpp's kTg* tiles).
#define PM_TG_GU_(name, QK, TM, TN, TK, SG) template [[host_name("poly_moe_gu_tg_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_moe_gu_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, false>) poly_moe_gu_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, false>;
#define PM_TG_GU_EXACT_(name, QK, TM, TN, TK, SG) template [[host_name("poly_moe_gu_tg_exact_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_moe_gu_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true>) poly_moe_gu_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true>;
#define PM_TG_DN_(name, QK, TM, TN, TK, SG) template [[host_name("poly_moe_down_tg_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, false, false>) poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, false, false>;
#define PM_TG_DN_YE_(name, QK, TM, TN, TK, SG) template [[host_name("poly_moe_down_tg_ye_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true, false>) poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true, false>;
#define PM_TG_DN_YE_EXACT_(name, QK, TM, TN, TK, SG) template [[host_name("poly_moe_down_tg_ye_exact_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] kernel decltype(poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true, true>) poly_moe_down_tg<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SG, true, true>;
#define dequantize_q4_K dequantize_q4_K_f32d
#define PM_TG(name, QK) PM_TG_GU_(name, QK, 64, 32, 64, 4) PM_TG_GU_EXACT_(name, QK, 64, 32, 64, 4) PM_TG_DN_(name, QK, 64, 64, 64, 4) PM_TG_DN_YE_(name, QK, 64, 64, 64, 4) PM_TG_DN_YE_EXACT_(name, QK, 64, 64, 64, 4)
PM_TG(q4_0, 32) PM_TG(q5_0, 32) PM_TG(q5_1, 32) PM_TG(q8_0, 32) PM_TG(nvfp4, 64)
PM_TG(q2_K, 256) PM_TG(q3_K, 256) PM_TG(q4_K, 256) PM_TG(q5_K, 256) PM_TG(q6_K, 256)
PM_TG(iq2_xxs, 256) PM_TG(iq2_xs, 256) PM_TG(iq2_s, 256) PM_TG(iq3_xxs, 256) PM_TG(iq3_s, 256)
PM_TG(iq4_nl, 32) PM_TG(iq4_xs, 256)
#undef dequantize_q4_K
