// metal/src/poly/moe_mpp_a10.metal - Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2:
//  1) Zero-sync unpadded GPU plan table with 5-bucket descending m_rows sort (M_CAP=128 shared by GU & Down):
//     poly_a10_moe_plan_hist_v2, poly_a10_moe_plan_scan_v2, poly_a10_moe_plan_place_v2
//  2) Coalesced FP16 activation frontends:
//     - mode=1 (zero gather):     poly_a10_moe_f32_to_f16 (xn -> xn_h, n rows only)
//     - mode=2 (unpadded gather): poly_a10_moe_gather_unpadded_{f16,h16} (xn / xn_h_pre -> unpadded xs_h)
//  3) 256-thread (SG=8) 8 x execution_simdgroup FP16 on-the-fly MPP v2 (4 threads/weight-row hoisted decoders):
//     - mode=1 GU: poly_a10_moe_gu_f16_tg_{q4_K,q5_K,q6_K,q8_0}  (16 KiB TGSM, direct indexed xn_h, tg x tg)
//     - mode=2 GU: poly_a10_moe_gu_f16_dev_{q4_K,q5_K,q6_K,q8_0} (16 KiB TGSM sG+sU, dev x tg xs_h, M_CAP=128, 64 barriers)
//     - Down:      poly_a10_moe_down_f16_{q4_K,q5_K,q6_K,q8_0}   ( 8 KiB TGSM = 4 TGs/core, dev x tg hs -> FP16 ye_h, M_CAP=128)
//     Per-SG independent tiles: TM=128 -> 4x2 (32x32x64), TM=64 -> 4x2 (16x32x64),
//                               TM=32  -> 2x4 (16x16x64), TM=16 -> 1x4 (16x16x64).
//  4) Vectorized deterministic FP16 combine:
//     poly_a10_moe_combine_f16 (half8 coalesced loads, strict k=0..topk-1 float4 fma, += or = into fo)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define A10_FMT_Q8_0 8
#define A10_FMT_Q4_K 12
#define A10_FMT_Q5_K 13
#define A10_FMT_Q6_K 14
#define A10_FMT_Q6_K_N8 114

static inline half a10_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
static inline half4 a10_hsat4(float4 v) { return half4(clamp(v, float4(-65504.0f), float4(65504.0f))); }

// Safe 2-byte-aligned 64-bit and 128-bit loads for Q6_K (210 B) and Q8_0 (34 B).
static inline uint2 a10_rd64_u16(device const uchar* p) {
    const ushort4 v = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
    return uint2(uint(v.x) | (uint(v.y) << 16u), uint(v.z) | (uint(v.w) << 16u));
}

static inline uint4 a10_rd128_u16(device const uchar* p) {
    const uint2 lo = a10_rd64_u16(p);
    const uint2 hi = a10_rd64_u16(p + 8u);
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

// Fast-math-safe SwiGLU with optional upper gate clamp and symmetric up clamp.
static inline float a10_swiglu(float g, float u, bool do_clamp, float clamp_limit) {
    if (do_clamp) {
        g = min(g, clamp_limit);
        u = clamp(u, -clamp_limit, clamp_limit);
    }
    const float gc = max(g, -80.0f);
    const float sig = (g > -80.0f) ? (g / (1.0f + exp(-gc))) : 0.0f;
    return sig * u;
}

static inline uint4 a10_pack_h8(half4 lo, half4 hi) {
    return uint4(as_type<uint>(lo.xy), as_type<uint>(lo.zw),
                 as_type<uint>(hi.xy), as_type<uint>(hi.zw));
}

// ---- 1. Zero-Sync Unpadded Bucket-Sorted Plan Kernels (M_CAP = 128) ------------------------------------------------

struct MoeA10PlanArgs {
    device void* p[8]; // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:pos
    uint n_ent;
    uint topk;
    uint n_expert;
    uint n_blocks;
    uint block_th;
    uint pad;
};

kernel void poly_a10_moe_plan_hist_v2(constant MoeA10PlanArgs& a [[buffer(0)]],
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

// Single-TG scan: exact unpadded eoff + 5-bucket descending m_rows tile list (M_CAP = 128).
// Buckets: [0: >64 (65..128), 1: ==64, 2: 33..63, 3: 17..32, 4: 1..16].
// Each tile entry is int4(expert_id, row0, m_rows, bucket_flag).
// meta[0] = all_tiles, meta[1] = total_rows.
kernel void poly_a10_moe_plan_scan_v2(constant MoeA10PlanArgs& a [[buffer(0)]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32];
    threadgroup uint s_b[5][32];
    if (tid < 32u) {
        s_rows[tid] = 0u;
        s_b[0][tid] = 0u; s_b[1][tid] = 0u; s_b[2][tid] = 0u; s_b[3][tid] = 0u; s_b[4][tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* bcnt = static_cast<device const uint*>(a.p[1]);
    device uint* boff       = static_cast<device uint*>(a.p[2]);
    device uint* eoff       = static_cast<device uint*>(a.p[3]);
    device int4* tiles      = static_cast<device int4*>(a.p[4]);
    device uint* meta       = static_cast<device uint*>(a.p[5]);

    const uint e = tid;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }

    // 1. Exact unpadded row prefix sum.
    const uint pr = simd_prefix_exclusive_sum(tot);
    if (lane == 31u) s_rows[sg] = pr + tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0u, all_rows = 0u;
    for (uint s = 0u; s < 32u; ++s) {
        if (s < uint(sg)) orow += s_rows[s];
        all_rows += s_rows[s];
    }
    const uint r0 = orow + pr;
    if (e < a.n_expert) eoff[e] = r0;

    // 2. M_CAP = 128 tiles in 5 descending buckets: [>64 (65..128), ==64, 33..63, 17..32, 1..16].
    const uint full_t = tot >> 7u;
    const uint rem_t  = tot & 127u;
    const uint g0_rem = (rem_t > 64u) ? 1u : 0u;
    const uint g0 = full_t + g0_rem;
    const uint g1 = (rem_t == 64u) ? 1u : 0u;
    const uint g2 = (rem_t > 32u && rem_t < 64u) ? 1u : 0u;
    const uint g3 = (rem_t > 16u && rem_t <= 32u) ? 1u : 0u;
    const uint g4 = (rem_t > 0u  && rem_t <= 16u) ? 1u : 0u;

    const uint pg0 = simd_prefix_exclusive_sum(g0);
    const uint pg1 = simd_prefix_exclusive_sum(g1);
    const uint pg2 = simd_prefix_exclusive_sum(g2);
    const uint pg3 = simd_prefix_exclusive_sum(g3);
    const uint pg4 = simd_prefix_exclusive_sum(g4);
    if (lane == 31u) {
        s_b[0][sg] = pg0 + g0;
        s_b[1][sg] = pg1 + g1;
        s_b[2][sg] = pg2 + g2;
        s_b[3][sg] = pg3 + g3;
        s_b[4][sg] = pg4 + g4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint og0 = 0u, og1 = 0u, og2 = 0u, og3 = 0u, og4 = 0u;
    uint tg0 = 0u, tg1 = 0u, tg2 = 0u, tg3 = 0u, tg4 = 0u;
    for (uint s = 0u; s < 32u; ++s) {
        if (s < uint(sg)) {
            og0 += s_b[0][s]; og1 += s_b[1][s]; og2 += s_b[2][s]; og3 += s_b[3][s]; og4 += s_b[4][s];
        }
        tg0 += s_b[0][s]; tg1 += s_b[1][s]; tg2 += s_b[2][s]; tg3 += s_b[3][s]; tg4 += s_b[4][s];
    }
    const uint all_tiles = tg0 + tg1 + tg2 + tg3 + tg4;
    if (e < a.n_expert) {
        for (uint k = 0u; k < full_t; ++k) {
            tiles[og0 + pg0 + k] = int4(int(e), int(r0 + k * 128u), 128, 0);
        }
        if (g0_rem != 0u) {
            tiles[og0 + pg0 + full_t] = int4(int(e), int(r0 + full_t * 128u), int(rem_t), 0);
        } else if (g1 != 0u) {
            tiles[tg0 + og1 + pg1] = int4(int(e), int(r0 + full_t * 128u), 64, 1);
        } else if (g2 != 0u) {
            tiles[tg0 + tg1 + og2 + pg2] = int4(int(e), int(r0 + full_t * 128u), int(rem_t), 2);
        } else if (g3 != 0u) {
            tiles[tg0 + tg1 + tg2 + og3 + pg3] = int4(int(e), int(r0 + full_t * 128u), int(rem_t), 3);
        } else if (g4 != 0u) {
            tiles[tg0 + tg1 + tg2 + tg3 + og4 + pg4] = int4(int(e), int(r0 + full_t * 128u), int(rem_t), 4);
        }
    }

    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
        meta[2] = 0u;
        meta[3] = 0u;
    }
}

kernel void poly_a10_moe_plan_place_v2(constant MoeA10PlanArgs& a [[buffer(0)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint local_cnt[1024];
    for (uint e = tid; e < a.n_expert; e += a.block_th)
        atomic_store_explicit(&local_cnt[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i = tg.x * a.block_th + tid;
    if (i >= a.n_ent) return;
    device int* pos = static_cast<device int*>(a.p[7]);
    const int e = static_cast<device const int*>(a.p[0])[i];
    if (e < 0 || uint(e) >= a.n_expert) {
        pos[i] = -1;
        return;
    }
    const uint rank = atomic_fetch_add_explicit(&local_cnt[uint(e)], 1u, memory_order_relaxed);
    const uint row = static_cast<device const uint*>(a.p[3])[uint(e)] +
                     static_cast<device const uint*>(a.p[2])[tg.x * a.n_expert + uint(e)] + rank;
    static_cast<device int*>(a.p[6])[row] = int(i / a.topk);
    pos[i] = int(row);
}

// ---- 2. Coalesced FP16 Activation Frontends ------------------------------------------------------------------------

struct MoeA10CvtArgs {
    device void* p[4]; // f32_to_f16: 0:src, 1:dst; gather_unpadded: 0:meta, 1:srt_tok, 2:src, 3:xs_h
    uint rows;
    uint cols;
    uint pad0;
    uint pad1;
};

// mode=1: convert n rows of FP32 xn -> FP16 xn_h (zero gather).
kernel void poly_a10_moe_f32_to_f16(constant MoeA10CvtArgs& a [[buffer(0)]],
                                    uint gid [[thread_position_in_grid]]) {
    const ulong total4 = (ulong(a.rows) * ulong(a.cols)) >> 2u;
    if (ulong(gid) >= total4) return;
    device const float4* src = static_cast<device const float4*>(a.p[0]);
    device half4* dst        = static_cast<device half4*>(a.p[1]);
    dst[gid] = a10_hsat4(src[gid]);
}

// mode=2: convert FP32 xn[srt_tok[row]] -> unpadded FP16 xs_h[row] (exact total_rows = meta[1], 0 padding rows).
// Grid: {n_ent, 1, 1}, 256 threads/TG -> 16-byte uint4 coalesced stores (1 pass at n_embd=2048).
kernel void poly_a10_moe_gather_unpadded_f16(constant MoeA10CvtArgs& a [[buffer(0)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    if (row >= total_rows) return;
    const int tok = static_cast<device const int*>(a.p[1])[row];
    const uint n8 = a.cols >> 3u;
    device uint4* dst8 = static_cast<device uint4*>(a.p[3]) + ulong(row) * ulong(n8);
    if (tok >= 0) {
        device const float4* src4 = static_cast<device const float4*>(a.p[2]) + ulong(tok) * ulong(n8 * 2u);
        for (uint j = uint(tid); j < n8; j += 256u) {
            dst8[j] = a10_pack_h8(a10_hsat4(src4[2u * j]), a10_hsat4(src4[2u * j + 1u]));
        }
    } else {
        for (uint j = uint(tid); j < n8; j += 256u) dst8[j] = uint4(0u);
    }
}

// mode=2 with xn_h_pre != nullptr: copy FP16 xn_h_pre[srt_tok[row]] -> unpadded FP16 xs_h[row].
kernel void poly_a10_moe_gather_unpadded_h16(constant MoeA10CvtArgs& a [[buffer(0)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    if (row >= total_rows) return;
    const int tok = static_cast<device const int*>(a.p[1])[row];
    const uint n8 = a.cols >> 3u;
    device uint4* dst8 = static_cast<device uint4*>(a.p[3]) + ulong(row) * ulong(n8);
    if (tok >= 0) {
        device const uint4* src8 = static_cast<device const uint4*>(a.p[2]) + ulong(tok) * ulong(n8);
        for (uint j = uint(tid); j < n8; j += 256u) dst8[j] = src8[j];
    } else {
        for (uint j = uint(tid); j < n8; j += 256u) dst8[j] = uint4(0u);
    }
}

// ---- 3. Hoisted Superblock Weight Decoders for SG=8 (256 th, 4 threads/row: w_row=tid>>2, sub4=tid&3) --------------

// Branchless SWAR unpack of all 8 (scale, -min) pairs of a Q4_K / Q5_K superblock into native half4.
// Nibbles are shifted in integer before conversion (never dividing d_h / 16.0h), matching moe_a10.metal.
static inline void a10_unpack_k45_scales_h4(device const uchar* bl,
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

template <int SUB>
static inline uint a10_q5_hbit(uint qh) {
    if constexpr (SUB < 4)       return (qh << uint(4 - SUB)) & 0x10101010u;
    else if constexpr (SUB == 4) return qh & 0x10101010u;
    else                         return (qh >> uint(SUB - 4)) & 0x10101010u;
}

template <int FMT> struct SbStateF16;

// Q4_K: 144 B/superblock (16-byte aligned). Scales unpacked ONCE per 256 elements; 1 uint2 load + 2 uint4 stores/step.
template <> struct SbStateF16<A10_FMT_Q4_K> {
    device const uchar* bl;
    half4 d_lo, d_hi, nm_lo, nm_hi;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl = w_row_base + ulong(sb) * 144ul;
        a10_unpack_k45_scales_h4(bl, d_lo, d_hi, nm_lo, nm_hi);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const half dl0 = (C == 0) ? d_lo.x  : (C == 1) ? d_lo.z  : (C == 2) ? d_hi.x  : d_hi.z;
        const half nm0 = (C == 0) ? nm_lo.x : (C == 1) ? nm_lo.z : (C == 2) ? nm_hi.x : nm_hi.z;
        const half dl1 = (C == 0) ? d_lo.y  : (C == 1) ? d_lo.w  : (C == 2) ? d_hi.y  : d_hi.w;
        const half nm1 = (C == 0) ? nm_lo.y : (C == 1) ? nm_lo.w : (C == 2) ? nm_hi.y : nm_hi.w;
        const uint2 q2 = *reinterpret_cast<device const uint2*>(bl + 16u + 32u * uint(C) + 8u * sub4);
        const half4 a0 = fma(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), dl0, nm0);
        const half4 a1 = fma(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), dl0, nm0);
        const half4 b0 = fma(half4(as_type<uchar4>((q2.x >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
        const half4 b1 = fma(half4(as_type<uchar4>((q2.y >> 4u) & 0x0F0F0F0Fu)), dl1, nm1);
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_pack_h8(b0, b1);
    }
};

// Q5_K: 176 B/superblock (16-byte aligned). Scales AND uint2 qh2 loaded ONCE per 256 elements (only 2 regs for qh!).
template <> struct SbStateF16<A10_FMT_Q5_K> {
    device const uchar* bl;
    half4 d_lo, d_hi, nm_lo, nm_hi;
    uint2 qh2;

    inline void load_sb(device const uchar* w_row_base, int sb, uint sub4) {
        bl = w_row_base + ulong(sb) * 176ul;
        a10_unpack_k45_scales_h4(bl, d_lo, d_hi, nm_lo, nm_hi);
        qh2 = *reinterpret_cast<device const uint2*>(bl + 16u + 8u * sub4);
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const half dl0 = (C == 0) ? d_lo.x  : (C == 1) ? d_lo.z  : (C == 2) ? d_hi.x  : d_hi.z;
        const half nm0 = (C == 0) ? nm_lo.x : (C == 1) ? nm_lo.z : (C == 2) ? nm_hi.x : nm_hi.z;
        const half dl1 = (C == 0) ? d_lo.y  : (C == 1) ? d_lo.w  : (C == 2) ? d_hi.y  : d_hi.w;
        const half nm1 = (C == 0) ? nm_lo.y : (C == 1) ? nm_lo.w : (C == 2) ? nm_hi.y : nm_hi.w;
        const uint2 q2 = *reinterpret_cast<device const uint2*>(bl + 48u + 32u * uint(C) + 8u * sub4);
        const half4 a0 = fma(half4(as_type<uchar4>((q2.x & 0x0F0F0F0Fu) | a10_q5_hbit<2 * C>(qh2.x))), dl0, nm0);
        const half4 a1 = fma(half4(as_type<uchar4>((q2.y & 0x0F0F0F0Fu) | a10_q5_hbit<2 * C>(qh2.y))), dl0, nm0);
        const half4 b0 = fma(half4(as_type<uchar4>(((q2.x >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * C + 1>(qh2.x))), dl1, nm1);
        const half4 b1 = fma(half4(as_type<uchar4>(((q2.y >> 4u) & 0x0F0F0F0Fu) | a10_q5_hbit<2 * C + 1>(qh2.y))), dl1, nm1);
        const uint o = 8u * sub4;
        *reinterpret_cast<threadgroup uint4*>(sW_row + o)       = a10_pack_h8(a0, a1);
        *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + o) = a10_pack_h8(b0, b1);
    }
};

// Q6_K: 210 B/superblock (2-byte aligned). ONLY the 8 half scales hoisted (zero ql/qh reg pressure!);
// each of the 4 threads/row decodes 16 weights/step via safe packed_ushort4 64-bit loads.
template <> struct SbStateF16<A10_FMT_Q6_K> {
    device const uchar* bl;
    half4 ds0, ds1;

    inline void load_sb(device const uchar* w_row_base, int sb, uint sub4) {
        bl = w_row_base + ulong(sb) * 210ul;
        const half d_h = *reinterpret_cast<device const half*>(bl + 208u);
        const uint4 sc = a10_rd128_u16(bl + 192u);
        const uint is = sub4 >> 1u; // 0 for l=0..15, 1 for l=16..31
        const char4 c0 = as_type<char4>(sc.x), c1 = as_type<char4>(sc.y);
        const char4 c2 = as_type<char4>(sc.z), c3 = as_type<char4>(sc.w);
        ds0 = (is != 0u ? half4(c0.y, c0.w, c1.y, c1.w) : half4(c0.x, c0.z, c1.x, c1.z)) * d_h;
        ds1 = (is != 0u ? half4(c2.y, c2.w, c3.y, c3.w) : half4(c2.x, c2.z, c3.x, c3.z)) * d_h;
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        constexpr uint n6 = uint(C >> 1);
        const uint l = 8u * sub4;
        device const uchar* p0 = bl + 64u * n6 + l;
        const uint2 ql0 = a10_rd64_u16(p0);
        const uint2 ql1 = a10_rd64_u16(p0 + 32u);
        const uint2 qh  = a10_rd64_u16(bl + 128u + 32u * n6 + l);
        const half4 ds = (C < 2) ? ds0 : ds1;
        if constexpr ((C & 1) == 0) {
            const half4 a0 = (half4(as_type<uchar4>((ql0.x & 0x0F0F0F0Fu) | ((qh.x << 4u) & 0x30303030u))) - 32.0h) * ds.x;
            const half4 a1 = (half4(as_type<uchar4>((ql0.y & 0x0F0F0F0Fu) | ((qh.y << 4u) & 0x30303030u))) - 32.0h) * ds.x;
            const half4 b0 = (half4(as_type<uchar4>((ql1.x & 0x0F0F0F0Fu) | ((qh.x << 2u) & 0x30303030u))) - 32.0h) * ds.y;
            const half4 b1 = (half4(as_type<uchar4>((ql1.y & 0x0F0F0F0Fu) | ((qh.y << 2u) & 0x30303030u))) - 32.0h) * ds.y;
            *reinterpret_cast<threadgroup uint4*>(sW_row + l)       = a10_pack_h8(a0, a1);
            *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + l) = a10_pack_h8(b0, b1);
        } else {
            const half4 a0 = (half4(as_type<uchar4>(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qh.x & 0x30303030u))) - 32.0h) * ds.z;
            const half4 a1 = (half4(as_type<uchar4>(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u))) - 32.0h) * ds.z;
            const half4 b0 = (half4(as_type<uchar4>(((ql1.x >> 4u) & 0x0F0F0F0Fu) | ((qh.x >> 2u) & 0x30303030u))) - 32.0h) * ds.w;
            const half4 b1 = (half4(as_type<uchar4>(((ql1.y >> 4u) & 0x0F0F0F0Fu) | ((qh.y >> 2u) & 0x30303030u))) - 32.0h) * ds.w;
            *reinterpret_cast<threadgroup uint4*>(sW_row + l)       = a10_pack_h8(a0, a1);
            *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + l) = a10_pack_h8(b0, b1);
        }
    }
};

// TileQ6K_N8: 16B-aligned 8-row superblock tiles (1680 B/tile: 8*208 B bodies + 8*2 B d scales).
// Replaces raw Q6_K unaligned packed_ushort4 loads with coalesced 128-bit uint4 loads (Down path only).
template <> struct SbStateF16<A10_FMT_Q6_K_N8> {
    device const uint4* body;
    half4 ds0, ds1;

    inline void load_sb_n8(device const uchar* w_base, int abs_row, int n_sb, int sb, uint sub4) {
        const uint g = uint(abs_row >> 3);
        const uint tr = uint(abs_row & 7);
        device const uchar* tile = w_base + (ulong(g) * ulong(n_sb) + ulong(sb)) * 1680ul;
        body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
        const half d_h = *reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul);
        const uint4 sc = body[12];
        const uint is = sub4 >> 1u;  // 0 for l=0..15, 1 for l=16..31
        const char4 c0 = as_type<char4>(sc.x), c1 = as_type<char4>(sc.y);
        const char4 c2 = as_type<char4>(sc.z), c3 = as_type<char4>(sc.w);
        ds0 = (is != 0u ? half4(c0.y, c0.w, c1.y, c1.w) : half4(c0.x, c0.z, c1.x, c1.z)) * d_h;
        ds1 = (is != 0u ? half4(c2.y, c2.w, c3.y, c3.w) : half4(c2.x, c2.z, c3.x, c3.z)) * d_h;
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        constexpr uint n6 = uint(C >> 1);
        const uint is = sub4 >> 1u;
        const uint q0 = (sub4 & 1u) * 2u;
        const uint q1 = q0 + 1u;
        const uint l  = 8u * sub4;

        const uint4 lv0 = body[4u * n6 + q0];
        const uint4 lv1 = body[4u * n6 + q1];
        const uint4 hv0 = body[8u + q0];
        const uint4 hv1 = body[8u + q1];
        const uint2 ql0 = is ? uint2(lv0.y, lv1.y) : uint2(lv0.x, lv1.x);
        const uint2 ql1 = is ? uint2(lv0.w, lv1.w) : uint2(lv0.z, lv1.z);
        const uint2 qh  = (n6 == 0u)
            ? (is ? uint2(hv0.y, hv1.y) : uint2(hv0.x, hv1.x))
            : (is ? uint2(hv0.w, hv1.w) : uint2(hv0.z, hv1.z));
        const half4 ds = (C < 2) ? ds0 : ds1;
        if constexpr ((C & 1) == 0) {
            const half4 a0 = (half4(as_type<uchar4>((ql0.x & 0x0F0F0F0Fu) | ((qh.x << 4u) & 0x30303030u))) - 32.0h) * ds.x;
            const half4 a1 = (half4(as_type<uchar4>((ql0.y & 0x0F0F0F0Fu) | ((qh.y << 4u) & 0x30303030u))) - 32.0h) * ds.x;
            const half4 b0 = (half4(as_type<uchar4>((ql1.x & 0x0F0F0F0Fu) | ((qh.x << 2u) & 0x30303030u))) - 32.0h) * ds.y;
            const half4 b1 = (half4(as_type<uchar4>((ql1.y & 0x0F0F0F0Fu) | ((qh.y << 2u) & 0x30303030u))) - 32.0h) * ds.y;
            *reinterpret_cast<threadgroup uint4*>(sW_row + l)       = a10_pack_h8(a0, a1);
            *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + l) = a10_pack_h8(b0, b1);
        } else {
            const half4 a0 = (half4(as_type<uchar4>(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qh.x & 0x30303030u))) - 32.0h) * ds.z;
            const half4 a1 = (half4(as_type<uchar4>(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qh.y & 0x30303030u))) - 32.0h) * ds.z;
            const half4 b0 = (half4(as_type<uchar4>(((ql1.x >> 4u) & 0x0F0F0F0Fu) | ((qh.x >> 2u) & 0x30303030u))) - 32.0h) * ds.w;
            const half4 b1 = (half4(as_type<uchar4>(((ql1.y >> 4u) & 0x0F0F0F0Fu) | ((qh.y >> 2u) & 0x30303030u))) - 32.0h) * ds.w;
            *reinterpret_cast<threadgroup uint4*>(sW_row + l)       = a10_pack_h8(a0, a1);
            *reinterpret_cast<threadgroup uint4*>(sW_row + 32u + l) = a10_pack_h8(b0, b1);
        }
    }
};

// Q8_0: 34 B per 32 elements (272 B per 256 elements, 2-byte aligned). Each sub4 owns 16 elements (half a block).
template <> struct SbStateF16<A10_FMT_Q8_0> {
    device const uchar* bl_sb;

    inline void load_sb(device const uchar* w_row_base, int sb, uint /*sub4*/) {
        bl_sb = w_row_base + ulong(sb) * 272ul;
    }

    template <int C>
    inline void decode_k64(threadgroup half* sW_row, uint sub4) const {
        const uint blk = uint(C) * 2u + (sub4 >> 1u);
        device const uchar* bl = bl_sb + ulong(blk) * 34ul;
        const half d_h = *reinterpret_cast<device const half*>(bl);
        device const uchar* qp = bl + 2u + 16u * (sub4 & 1u);
        const uint2 q0 = a10_rd64_u16(qp);
        const uint2 q1 = a10_rd64_u16(qp + 8u);
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(sW_row + 16u * sub4);
        dst[0] = a10_pack_h8(half4(as_type<char4>(q0.x)) * d_h, half4(as_type<char4>(q0.y)) * d_h);
        dst[1] = a10_pack_h8(half4(as_type<char4>(q1.x)) * d_h, half4(as_type<char4>(q1.y)) * d_h);
    }
};

// ---- 4. 8 x execution_simdgroup FP16 On-the-Fly MPP v2 Kernels (SG=8, 256 th/TG) -----------------------------------

struct MoeA10MppArgs {
    device void* p[6]; // 0:table, 1:in (xn_h / xs_h / hs), 2:out (hs / ye_h), 3:tiles, 4:meta, 5:srt_tok (mode=1 GU only)
    ulong up_off;
    ulong down_off;
    uint gu_row;
    uint d_row;
    uint n_embd;
    uint n_ff;
    float clamp_limit;
    uint pad;
};

// Shared coalesced uint4 epilogue writer for SG=8 (256 threads = 32 rows x 8 uint4s/row).
// Supports ROWS in {16, 32, 64}.
template <int ROWS>
static inline void a10_store_h_tile_sg8(threadgroup const half* s_out_h, device half* dst,
                                        int row0, int m_rows, int f0, uint stride_cols, ushort tid) {
    const uint r_sub = uint(tid) >> 3u;     // 0..31
    const uint c8    = uint(tid) & 7u;      // 0..7 (8 halfs = 16 bytes)
    const ulong s_u4 = ulong(stride_cols >> 3u);
    device uint4* dst4 = reinterpret_cast<device uint4*>(dst) + ulong(f0 >> 3);
    threadgroup const uint4* src4 = reinterpret_cast<threadgroup const uint4*>(s_out_h);
    if constexpr (ROWS <= 32) {
        if (int(r_sub) < m_rows) {
            dst4[ulong(row0 + int(r_sub)) * s_u4 + ulong(c8)] = src4[r_sub * 8u + c8];
        }
    } else {
#pragma clang loop unroll(full)
        for (uint rb = 0u; rb < uint(ROWS); rb += 32u) {
            const uint r = rb + r_sub;
            if (int(r) < m_rows) {
                dst4[ulong(row0 + int(r)) * s_u4 + ulong(c8)] = src4[r * 8u + c8];
            }
        }
    }
}

// Per-SG tile geometry for 8 independent execution_simdgroup instances covering TM x 64:
//   TM=128 -> 4x2 SGs (32x32x64); TM=64 -> 4x2 SGs (16x32x64);
//   TM=32  -> 2x4 SGs (16x16x64); TM=16 -> 1x4 SGs (16x16x64, sg < 4 active in MMA/epilogue).
template <int TM> struct Sg8TileCfg;
template <> struct Sg8TileCfg<128> {
    enum : int { kSgM = 32, kSgN = 32, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 1u) * 32; }
    static inline int cn0(ushort sg) { return int(sg & 1u) * 32; }
};
template <> struct Sg8TileCfg<64> {
    enum : int { kSgM = 16, kSgN = 32, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 1u) * 16; }
    static inline int cn0(ushort sg) { return int(sg & 1u) * 32; }
};
template <> struct Sg8TileCfg<32> {
    enum : int { kSgM = 16, kSgN = 16, kActiveSgs = 8 };
    static inline int rm0(ushort sg) { return int(sg >> 2u) * 16; }
    static inline int cn0(ushort sg) { return int(sg & 3u) * 16; }
};
template <> struct Sg8TileCfg<16> {
    enum : int { kSgM = 16, kSgN = 16, kActiveSgs = 4 };
    static inline int rm0(ushort /*sg*/) { return 0; }
    static inline int cn0(ushort sg) { return int(sg & 3u) * 16; }
};

// mode=1 GU: Zero-Gather 8 x execution_simdgroup tg x tg (SG=8, 256 th, 4 th/row, 16 KiB TGSM).
template <int FMT, int TM>
static inline void a10_gu_f16_tg_body(constant MoeA10MppArgs& a,
                                      threadgroup half* sX, threadgroup half* sW,
                                      int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0 = sg_active ? rm0 : 0;

    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;   // 0..63
    const uint sub4  = uint(tid) & 3u;    // 0..3

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    // Direct indexed xn_h pointers hoisted once before K-loop (256 threads = 32 rows x 8 uint4s/row).
    const uint r_sub = uint(tid) >> 3u;   // 0..31
    const uint k8    = uint(tid) & 7u;    // 0..7
    const ulong k_u4 = ulong(K >> 3);
    device const int* srt_tok = static_cast<device const int*>(a.p[5]);
    device const uint4* xn4   = static_cast<device const uint4*>(a.p[1]);
    constexpr int kBands = (TM > 32) ? 2 : 1;
    int tok_b[kBands];
    device const uint4* xp_b[kBands];
#pragma clang loop unroll(full)
    for (int b = 0; b < kBands; ++b) {
        const int r = b * 32 + int(r_sub);
        tok_b[b] = (r < m_rows) ? srt_tok[row0 + r] : -1;
        xp_b[b]  = (tok_b[b] >= 0) ? (xn4 + ulong(tok_b[b]) * k_u4 + ulong(k8)) : xn4;
    }
    threadgroup uint4* sX4 = reinterpret_cast<threadgroup uint4*>(sX);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tX(sX + sg_rm0 * 64, dextents<int32_t, 2>(64, kSgM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(sW + cn0 * 64, dextents<int32_t, 2>(64, kSgN));
    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tX)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
        }
    }

    threadgroup half* sW_row = sW + w_row * 64u;

#define A10_GU_TG_STEP(C) \
    { \
        const ulong k_off_u4 = ulong(sb * 32 + (C) * 8); \
        if constexpr (TM == 16) { \
            if (r_sub < 16u) sX4[r_sub * 8u + k8] = (tok_b[0] >= 0) ? xp_b[0][k_off_u4] : uint4(0u); \
        } else { \
            _Pragma("clang loop unroll(full)") \
            for (int b = 0; b < kBands; ++b) { \
                sX4[(uint(b) * 32u + r_sub) * 8u + k8] = (tok_b[b] >= 0) ? xp_b[b][k_off_u4] : uint4(0u); \
            } \
        } \
        sg_st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) op.run(tX, tW, accg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        su_st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) op.run(tX, tW, accu); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_GU_TG_STEP(0)
        A10_GU_TG_STEP(1)
        A10_GU_TG_STEP(2)
        A10_GU_TG_STEP(3)
    }
#undef A10_GU_TG_STEP

    // Epilogue: in-register SwiGLU -> alias sX (8 KiB) -> coalesced uint4 writes to HS.
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                if (r < TM && c < 64) {
                    sX[r * 64 + c] = a10_hsat(a10_swiglu(accg[i], accu[i], do_clamp, a.clamp_limit));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a10_store_h_tile_sg8<TM>(sX, static_cast<device half*>(a.p[2]), row0, m_rows, f0, a.n_ff, tid);
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_tg(constant MoeA10MppArgs& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    // Exactly 16 KiB TGSM, 256 threads/TG (SG=8, 4 th/row). Loops 2x64 on M_CAP=128 tiles.
    threadgroup half sX[64 * 64];
    threadgroup half sW[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    for (int sub = 0; sub < m_rows; sub += 64) {
        if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cur_m = min(64, m_rows - sub);
        const int cur_r0 = row0 + sub;
        if (cur_m <= 16)      a10_gu_f16_tg_body<FMT, 16>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
        else if (cur_m <= 32) a10_gu_f16_tg_body<FMT, 32>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
        else                  a10_gu_f16_tg_body<FMT, 64>(a, sX, sW, e, cur_r0, cur_m, f0, tid, sg);
    }
}

// mode=2 GU: Unpadded-Gather 8 x execution_simdgroup dev x tg (SG=8, 256 th, 4 th/row,
// 16 KiB TGSM sG+sU resident simultaneously -> HALF barriers, M_CAP=128 -> 2x weight reuse!).
template <int FMT, int TM>
static inline void a10_gu_f16_dev_body(constant MoeA10MppArgs& a,
                                       threadgroup half* sG, threadgroup half* sU,
                                       int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0  = sg_active ? rm0 : 0;
    const int sg_rows = sg_active ? min(kSgM, m_rows - rm0) : 1;

    const int K = int(a.n_embd);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;   // 0..63
    const uint sub4  = uint(tid) & 3u;    // 0..3

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    device const uchar* g_row = E + ulong(f0 + int(w_row)) * ulong(a.gu_row);
    device const uchar* u_row = E + a.up_off + ulong(f0 + int(w_row)) * ulong(a.gu_row);

    // Direct device tensor over unpadded xs_h (0 sX TGSM!).
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG(
        sG + cn0 * 64, dextents<int32_t, 2>(64, kSgN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU(
        sU + cn0 * 64, dextents<int32_t, 2>(64, kSgN));

    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tX.slice(0, 0);
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tG)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tU)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
        }
    }

    threadgroup half* sG_row = sG + w_row * 64u;
    threadgroup half* sU_row = sU + w_row * 64u;

#define A10_GU_DEV_STEP(C) \
    { \
        sg_st.template decode_k64<C>(sG_row, sub4); \
        su_st.template decode_k64<C>(sU_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) { \
            auto mA = tX.slice(sb * 256 + (C) * 64, 0); \
            op.run(mA, tG, accg); \
            op.run(mA, tU, accu); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        SbStateF16<FMT> sg_st, su_st;
        sg_st.load_sb(g_row, sb, sub4);
        su_st.load_sb(u_row, sb, sub4);
        A10_GU_DEV_STEP(0)
        A10_GU_DEV_STEP(1)
        A10_GU_DEV_STEP(2)
        A10_GU_DEV_STEP(3)
    }
#undef A10_GU_DEV_STEP

    // Epilogue: in-register SwiGLU -> alias sG (rows 0..63) + sU (rows 64..127) -> coalesced uint4 writes to HS.
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if (sg_active) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i) {
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                if (r < TM && c < 64) {
                    const half hv = a10_hsat(a10_swiglu(accg[i], accu[i], do_clamp, a.clamp_limit));
                    if constexpr (TM <= 64) {
                        sG[r * 64 + c] = hv;
                    } else {
                        if (r < 64) sG[r * 64 + c] = hv;
                        else        sU[(r - 64) * 64 + c] = hv;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* hs = static_cast<device half*>(a.p[2]);
    if constexpr (TM <= 64) {
        a10_store_h_tile_sg8<TM>(sG, hs, row0, m_rows, f0, a.n_ff, tid);
    } else {
        a10_store_h_tile_sg8<64>(sG, hs, row0, 64, f0, a.n_ff, tid);
        a10_store_h_tile_sg8<64>(sU, hs, row0 + 64, m_rows - 64, f0, a.n_ff, tid);
    }
}

template <int FMT>
kernel void poly_a10_moe_gu_f16_dev(constant MoeA10MppArgs& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    // Strictly 16 KiB TGSM (sG + sU resident together -> 64 barriers), 256 threads/TG, M_CAP=128.
    threadgroup half sG[64 * 64];
    threadgroup half sU[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    if (m_rows <= 16)      a10_gu_f16_dev_body<FMT, 16>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 32) a10_gu_f16_dev_body<FMT, 32>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 64) a10_gu_f16_dev_body<FMT, 64>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
    else                   a10_gu_f16_dev_body<FMT, 128>(a, sG, sU, e, row0, m_rows, f0, tid, sg);
}

// Shared Down (mode=1 & mode=2): 8 x execution_simdgroup dev x tg (SG=8, 256 th, 4 th/row,
// 8 KiB TGSM = 4 TGs/core on Apple10!, M_CAP=128 -> 2x weight reuse!).
template <int FMT, int TM>
static inline void a10_down_f16_body(constant MoeA10MppArgs& a, threadgroup half* sW,
                                     int e, int row0, int m_rows, int f0, ushort tid, ushort sg) {
    constexpr int kSgM = Sg8TileCfg<TM>::kSgM;
    constexpr int kSgN = Sg8TileCfg<TM>::kSgN;
    constexpr int kAct = Sg8TileCfg<TM>::kActiveSgs;
    const int rm0 = Sg8TileCfg<TM>::rm0(sg);
    const int cn0 = Sg8TileCfg<TM>::cn0(sg);
    const bool sg_active = (int(sg) < kAct) && (rm0 < m_rows);
    const int sg_rm0  = sg_active ? rm0 : 0;
    const int sg_rows = sg_active ? min(kSgM, m_rows - rm0) : 1;

    const int K = int(a.n_ff);
    const int n_sb = K >> 8;
    const uint w_row = uint(tid) >> 2u;   // 0..63
    const uint sub4  = uint(tid) & 3u;    // 0..3

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_down_base = table[e] + a.down_off;
    device const uchar* w_row_base = (FMT == A10_FMT_Q6_K_N8)
        ? w_down_base
        : (w_down_base + ulong(f0 + int(w_row)) * ulong(a.d_row));

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH(
        static_cast<device half*>(a.p[1]) + ulong(row0 + sg_rm0) * ulong(K),
        dextents<int32_t, 2>(K, sg_rows));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(
        sW + cn0 * 64, dextents<int32_t, 2>(64, kSgN));

    constexpr auto desc = matmul2d_descriptor(kSgM, kSgN, 64, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tH.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW)>, float>();
    if (sg_active) {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
    }

    threadgroup half* sW_row = sW + w_row * 64u;

#define A10_DN_F16_STEP(C) \
    { \
        st.template decode_k64<C>(sW_row, sub4); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (sg_active) { \
            auto mA = tH.slice(sb * 256 + (C) * 64, 0); \
            op.run(mA, tW, acc); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }

    for (int sb = 0; sb < n_sb; ++sb) {
        SbStateF16<FMT> st;
        if constexpr (FMT == A10_FMT_Q6_K_N8) {
            st.load_sb_n8(w_down_base, f0 + int(w_row), n_sb, sb, sub4);
        } else {
            st.load_sb(w_row_base, sb, sub4);
        }
        A10_DN_F16_STEP(0)
        A10_DN_F16_STEP(1)
        A10_DN_F16_STEP(2)
        A10_DN_F16_STEP(3)
    }
#undef A10_DN_F16_STEP

    // Epilogue: store clamped FP16 through aliased 8 KiB sW -> coalesced uint4 writes to YE_h.
    device half* ye_h = static_cast<device half*>(a.p[2]);
    if constexpr (TM <= 64) {
        if (sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r < TM && c < 64) sW[r * 64 + c] = a10_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_store_h_tile_sg8<TM>(sW, ye_h, row0, m_rows, f0, a.n_embd, tid);
    } else {
        // Two 64-row epilogue phases reuse the single 8 KiB sW buffer (strictly 8 KiB TGSM!).
        if (sg < 4u) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = rm0 + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r < 64 && c < 64) sW[r * 64 + c] = a10_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_store_h_tile_sg8<64>(sW, ye_h, row0, 64, f0, a.n_embd, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4u && sg_active) {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int r = (rm0 - 64) + int(ix[1]), c = cn0 + int(ix[0]);
                    if (r >= 0 && r < 64 && c < 64) sW[r * 64 + c] = a10_hsat(acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a10_store_h_tile_sg8<64>(sW, ye_h, row0 + 64, m_rows - 64, f0, a.n_embd, tid);
    }
}

template <int FMT>
kernel void poly_a10_moe_down_f16(constant MoeA10MppArgs& a [[buffer(0)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (tg.y >= static_cast<device const uint*>(a.p[4])[0]) return;
    // Strictly 8 KiB TGSM (4 TGs/core on Apple10!), 256 threads/TG (8 x execution_simdgroup), M_CAP=128.
    threadgroup half sW[64 * 64];
    const int4 tl = static_cast<device const int4*>(a.p[3])[tg.y];
    const int e = tl.x, row0 = tl.y, m_rows = tl.z, f0 = int(tg.x) * 64;
    if (m_rows <= 0) return;
    if (m_rows <= 16)      a10_down_f16_body<FMT, 16>(a, sW, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 32) a10_down_f16_body<FMT, 32>(a, sW, e, row0, m_rows, f0, tid, sg);
    else if (m_rows <= 64) a10_down_f16_body<FMT, 64>(a, sW, e, row0, m_rows, f0, tid, sg);
    else                   a10_down_f16_body<FMT, 128>(a, sW, e, row0, m_rows, f0, tid, sg);
}

// ---- 5. Vectorized Deterministic FP16 Combine ----------------------------------------------------------------------

struct MoeA10CombineArgs {
    device void* p[4]; // 0:ye_h, 1:pos, 2:d_wts, 3:fo
    uint n_tok;
    uint n_embd;
    uint topk;
    uint add_to_out;   // 1: fo += sum (default, matches moe_sum/poly_moe_combine), 0: fo = sum
};

// Grid: {n_tok, (n_embd/8 + 255) / 256, 1}, 256 threads/TG.
// Uniform pos/wts across all threads in TG; coalesced 16-byte uint4 (half8) loads from ye_h;
// strict deterministic k = 0 .. topk - 1 float4 fma with finite guard.
kernel void poly_a10_moe_combine_f16(constant MoeA10CombineArgs& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x;
    const uint n8 = a.n_embd >> 3u;
    const uint d8 = tg.y * 256u + uint(tid);
    if (t >= a.n_tok || d8 >= n8) return;

    device const uint4* ye8  = static_cast<device const uint4*>(a.p[0]);
    device const int* pos    = static_cast<device const int*>(a.p[1]);
    device const float* wts  = static_cast<device const float*>(a.p[2]);
    device float4* fo4       = static_cast<device float4*>(a.p[3]);

    const ulong base = ulong(t) * ulong(a.topk);
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (a.topk == 8u) {
#pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            const int r = pos[base + k];
            const float wv = wts[base + k];
            if (r >= 0 && wv != 0.0f && isfinite(wv)) {
                const uint4 raw = ye8[ulong(r) * ulong(n8) + ulong(d8)];
                const float4 e0 = float4(half4(as_type<half2>(raw.x), as_type<half2>(raw.y)));
                const float4 e1 = float4(half4(as_type<half2>(raw.z), as_type<half2>(raw.w)));
                acc0 = fma(float4(wv), select(float4(0.0f), e0, isfinite(e0)), acc0);
                acc1 = fma(float4(wv), select(float4(0.0f), e1, isfinite(e1)), acc1);
            }
        }
    } else {
        for (uint k = 0u; k < a.topk; ++k) {
            const int r = pos[base + k];
            const float wv = wts[base + k];
            if (r >= 0 && wv != 0.0f && isfinite(wv)) {
                const uint4 raw = ye8[ulong(r) * ulong(n8) + ulong(d8)];
                const float4 e0 = float4(half4(as_type<half2>(raw.x), as_type<half2>(raw.y)));
                const float4 e1 = float4(half4(as_type<half2>(raw.z), as_type<half2>(raw.w)));
                acc0 = fma(float4(wv), select(float4(0.0f), e0, isfinite(e0)), acc0);
                acc1 = fma(float4(wv), select(float4(0.0f), e1, isfinite(e1)), acc1);
            }
        }
    }

    const ulong o4 = ulong(t) * ulong(n8 * 2u) + ulong(d8 * 2u);
    if (a.add_to_out != 0u) {
        fo4[o4]      += acc0;
        fo4[o4 + 1u] += acc1;
    } else {
        fo4[o4]       = acc0;
        fo4[o4 + 1u]  = acc1;
    }
}

// ---- Explicit Kernel Instantiations --------------------------------------------------------------------------------

#define A10_MOE_INST(nm, FMT) \
    template [[host_name("poly_a10_moe_gu_f16_tg_" #nm)]]  kernel decltype(poly_a10_moe_gu_f16_tg<FMT>)  poly_a10_moe_gu_f16_tg<FMT>; \
    template [[host_name("poly_a10_moe_gu_f16_dev_" #nm)]] kernel decltype(poly_a10_moe_gu_f16_dev<FMT>) poly_a10_moe_gu_f16_dev<FMT>; \
    template [[host_name("poly_a10_moe_down_f16_" #nm)]]   kernel decltype(poly_a10_moe_down_f16<FMT>)   poly_a10_moe_down_f16<FMT>;

A10_MOE_INST(q4_K, A10_FMT_Q4_K)
A10_MOE_INST(q5_K, A10_FMT_Q5_K)
A10_MOE_INST(q6_K, A10_FMT_Q6_K)
A10_MOE_INST(q8_0, A10_FMT_Q8_0)
#undef A10_MOE_INST

template [[host_name("poly_a10_moe_down_f16_q6_K_n8")]] kernel decltype(poly_a10_moe_down_f16<A10_FMT_Q6_K_N8>) poly_a10_moe_down_f16<A10_FMT_Q6_K_N8>;

// ====================================================================================================================
// ---- 6. Mode 3 (opt-in): Ping-Pong SLC-Tiled Per-Row INT8 + 128x64 execution_simdgroups<4> NAX ---------------------
// ====================================================================================================================

// ---- 6.1. Expert-Grouped SLC Chunk Plan Scan (1 TG, 1024 th, n_expert <= 1024, M_CAP = 128, 4-bucket sort) ---------

struct MoeA10PlanSlcArgs {
    device void* p[10]; // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:pos, 8:ecnt, 9:chunk_meta
    uint n_ent;
    uint topk;
    uint n_expert;
    uint n_blocks;
    uint block_th;
    uint e_chunk;
};
static_assert(sizeof(MoeA10PlanSlcArgs) == 104, "MoeA10PlanSlcArgs size mismatch");

kernel void poly_a10_moe_plan_scan_slc(constant MoeA10PlanSlcArgs& a [[buffer(0)]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32];
    threadgroup uint s_tiles[32];
    threadgroup uint s_toff[1024];
    threadgroup uint s_tot[1024];
    threadgroup uint s_r0[1024];
    if (tid < 32u) {
        s_rows[tid]  = 0u;
        s_tiles[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* bcnt = static_cast<device const uint*>(a.p[1]);
    device uint* boff       = static_cast<device uint*>(a.p[2]);
    device uint* eoff       = static_cast<device uint*>(a.p[3]);
    device int4* tiles      = static_cast<device int4*>(a.p[4]);
    device uint* meta       = static_cast<device uint*>(a.p[5]);
    device uint* ecnt       = static_cast<device uint*>(a.p[8]);
    device uint2* cmeta     = static_cast<device uint2*>(a.p[9]);

    const uint e = tid;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
        ecnt[e] = tot;
    }

    const uint pr = simd_prefix_exclusive_sum(tot);
    if (lane == 31u) s_rows[sg] = pr + tot;
    const uint nt = (tot + 127u) >> 7u;
    const uint pt = simd_prefix_exclusive_sum(nt);
    if (lane == 31u) s_tiles[sg] = pt + nt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0u, all_rows = 0u;
    uint otile = 0u, all_tiles = 0u;
    for (uint s = 0u; s < 32u; ++s) {
        if (s < uint(sg)) {
            orow  += s_rows[s];
            otile += s_tiles[s];
        }
        all_rows  += s_rows[s];
        all_tiles += s_tiles[s];
    }

    const uint r0 = orow + pr;
    const uint tile_off = otile + pt;
    if (e < a.n_expert) {
        eoff[e]   = r0;
        s_toff[e] = tile_off;
        s_tot[e]  = tot;
        s_r0[e]   = r0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-chunk descending 4-bucket tile sort (b0: 97..128, b1: 65..96, b2: 33..64, b3: 1..32)
    // so heavy TM=128 tiles launch first and small <=32 tiles fill the tail wave.
    const uint n_chunks = (a.n_expert + a.e_chunk - 1u) / a.e_chunk;
    for (uint c = tid; c < n_chunks; c += 1024u) {
        const uint e0 = c * a.e_chunk;
        const uint e1 = min(a.n_expert, e0 + a.e_chunk);
        const uint t0 = s_toff[e0];
        const uint t1 = (e1 < a.n_expert) ? s_toff[e1] : all_tiles;
        cmeta[c] = uint2(t0, t1 - t0);
        uint w = t0;
        // Pass 0 (97..128): all full 128-row tiles + remainders in [97, 127]
        for (uint ee = e0; ee < e1; ++ee) {
            const uint t_e = s_tot[ee];
            const uint r_e = s_r0[ee];
            const int le   = int(ee - e0);
            const uint full_t = t_e >> 7u;
            const uint rem_t  = t_e & 127u;
            for (uint k = 0u; k < full_t; ++k) {
                tiles[w++] = int4(int(ee), int(r_e + k * 128u), 128, le);
            }
            if (rem_t > 96u) {
                tiles[w++] = int4(int(ee), int(r_e + full_t * 128u), int(rem_t), le);
            }
        }
        // Pass 1 (65..96)
        for (uint ee = e0; ee < e1; ++ee) {
            const uint t_e = s_tot[ee];
            const uint rem_t = t_e & 127u;
            if (rem_t > 64u && rem_t <= 96u) {
                const uint full_t = t_e >> 7u;
                tiles[w++] = int4(int(ee), int(s_r0[ee] + full_t * 128u), int(rem_t), int(ee - e0));
            }
        }
        // Pass 2 (33..64)
        for (uint ee = e0; ee < e1; ++ee) {
            const uint t_e = s_tot[ee];
            const uint rem_t = t_e & 127u;
            if (rem_t > 32u && rem_t <= 64u) {
                const uint full_t = t_e >> 7u;
                tiles[w++] = int4(int(ee), int(s_r0[ee] + full_t * 128u), int(rem_t), int(ee - e0));
            }
        }
        // Pass 3 (1..32)
        for (uint ee = e0; ee < e1; ++ee) {
            const uint t_e = s_tot[ee];
            const uint rem_t = t_e & 127u;
            if (rem_t > 0u && rem_t <= 32u) {
                const uint full_t = t_e >> 7u;
                tiles[w++] = int4(int(ee), int(s_r0[ee] + full_t * 128u), int(rem_t), int(ee - e0));
            }
        }
    }

    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
        meta[2] = 0u;
        meta[3] = 0u;
    }
}

// ---- 6.2. Per-Row Unpadded Activation Gather + INT8 Quantizers (f32 & h16) -----------------------------------------

struct MoeA10CvtI8Args {
    device void* p[5]; // 0:meta, 1:srt_tok, 2:src (f32/h16), 3:xs_i8, 4:xs_s
    uint rows;
    uint cols;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(MoeA10CvtI8Args) == 56, "MoeA10CvtI8Args size mismatch");

// Unpadded gather + per-row INT8 from FP32 xn.
// Host grid: {n_ent, 1, 1}, threads: 128 (cols <= 2048) or 256 (cols > 2048). 1-pass in regs for cols <= 4096.
kernel void poly_a10_moe_gather_unpadded_i8_row_f32(constant MoeA10CvtI8Args& a [[buffer(0)]],
                                                    uint row [[threadgroup_position_in_grid]],
                                                    ushort tid [[thread_index_in_threadgroup]],
                                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    if (row >= total_rows) return;
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[3]) + ulong(row) * ulong(a.cols);
    device float*  dst_s   = static_cast<device float*>(a.p[4]);
    const uint ntg = (a.cols <= 2048u) ? 128u : 256u;
    const uint nsg = ntg >> 5u;

    if (tok < 0) {
        if (tid == 0u) dst_s[row] = 0.0f;
        for (uint k = uint(tid) * 16u; k < a.cols; k += ntg * 16u) {
            *reinterpret_cast<device uint4*>(dst_row + k) = uint4(0u);
        }
        return;
    }

    threadgroup float s_max[8];
    device const float* src_row = static_cast<device const float*>(a.p[2]) + ulong(tok) * ulong(a.cols);

    if (a.cols <= 4096u) {
        const uint k0 = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.cols) {
            device const float4* sp = reinterpret_cast<device const float4*>(src_row + k0);
            f0 = select(float4(0.0f), sp[0], isfinite(sp[0]));
            f1 = select(float4(0.0f), sp[1], isfinite(sp[1]));
            f2 = select(float4(0.0f), sp[2], isfinite(sp[2]));
            f3 = select(float4(0.0f), sp[3], isfinite(sp[3]));
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_max[0];
        for (uint s = 1u; s < nsg; ++s) row_max = max(row_max, s_max[s]);
        if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
        float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
        if (k0 < a.cols) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += 4096u) {
        device const float4* sp = reinterpret_cast<device const float4*>(src_row + k);
        const float4 f0 = select(float4(0.0f), sp[0], isfinite(sp[0]));
        const float4 f1 = select(float4(0.0f), sp[1], isfinite(sp[1]));
        const float4 f2 = select(float4(0.0f), sp[2], isfinite(sp[2]));
        const float4 f3 = select(float4(0.0f), sp[3], isfinite(sp[3]));
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < 8u; ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += 4096u) {
        device const float4* sp = reinterpret_cast<device const float4*>(src_row + k);
        const float4 f0 = select(float4(0.0f), sp[0], isfinite(sp[0]));
        const float4 f1 = select(float4(0.0f), sp[1], isfinite(sp[1]));
        const float4 f2 = select(float4(0.0f), sp[2], isfinite(sp[2]));
        const float4 f3 = select(float4(0.0f), sp[3], isfinite(sp[3]));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

// Unpadded gather + per-row INT8 from FP16 xn_h_pre.
// Fast path cols == 2048: 1 SG (32 lanes) per row, 8 rows/TG (grid {(n_ent+7)/8,1,1}, 256 th/TG), 0 barriers, 0 TGSM!
// Generic path cols != 2048: grid {n_ent,1,1}, 128 th/TG (cols <= 2048) or 256 th/TG (cols > 2048).
kernel void poly_a10_moe_gather_unpadded_i8_row_h16(constant MoeA10CvtI8Args& a [[buffer(0)]],
                                                    uint tg_x [[threadgroup_position_in_grid]],
                                                    ushort tid [[thread_index_in_threadgroup]],
                                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    if (a.cols == 2048u) {
        const uint row = tg_x * 8u + uint(sg);
        if (row >= total_rows) return;
        const int tok = static_cast<device const int*>(a.p[1])[row];
        device uint4* dst16 = reinterpret_cast<device uint4*>(
            static_cast<device int8_t*>(a.p[3]) + ulong(row) * 2048ul);
        device float* dst_s = static_cast<device float*>(a.p[4]);
        if (tok < 0) {
            if (lane == 0u) dst_s[row] = 0.0f;
#pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) dst16[s * 32u + uint(lane)] = uint4(0u);
            return;
        }
        device const uint4* src8 = static_cast<device const uint4*>(a.p[2]) + ulong(tok) * 256ul;
        uint4 r0[4], r1[4];
        float amax = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            const uint c16 = s * 32u + uint(lane);
            r0[s] = src8[2u * c16];
            r1[s] = src8[2u * c16 + 1u];
            const half4 h0 = half4(as_type<half2>(r0[s].x), as_type<half2>(r0[s].y));
            const half4 h1 = half4(as_type<half2>(r0[s].z), as_type<half2>(r0[s].w));
            const half4 h2 = half4(as_type<half2>(r1[s].x), as_type<half2>(r1[s].y));
            const half4 h3 = half4(as_type<half2>(r1[s].z), as_type<half2>(r1[s].w));
            const half4 f0 = select(half4(0.0h), h0, isfinite(h0));
            const half4 f1 = select(half4(0.0h), h1, isfinite(h1));
            const half4 f2 = select(half4(0.0h), h2, isfinite(h2));
            const half4 f3 = select(half4(0.0h), h3, isfinite(h3));
            const half4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(amax, float(max(max(a4.x, a4.y), max(a4.z, a4.w))));
        }
        amax = simd_max(amax);
        if (lane == 0u) dst_s[row] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
        if (!isfinite(inv)) inv = 0.0f;
#pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            const uint c16 = s * 32u + uint(lane);
            const half4 h0 = half4(as_type<half2>(r0[s].x), as_type<half2>(r0[s].y));
            const half4 h1 = half4(as_type<half2>(r0[s].z), as_type<half2>(r0[s].w));
            const half4 h2 = half4(as_type<half2>(r1[s].x), as_type<half2>(r1[s].y));
            const half4 h3 = half4(as_type<half2>(r1[s].z), as_type<half2>(r1[s].w));
            const float4 f0 = float4(select(half4(0.0h), h0, isfinite(h0)));
            const float4 f1 = float4(select(half4(0.0h), h1, isfinite(h1)));
            const float4 f2 = float4(select(half4(0.0h), h2, isfinite(h2)));
            const float4 f3 = float4(select(half4(0.0h), h3, isfinite(h3)));
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            dst16[c16] = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    const uint row = tg_x;
    if (row >= total_rows) return;
    const int tok = static_cast<device const int*>(a.p[1])[row];
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[3]) + ulong(row) * ulong(a.cols);
    device float*  dst_s   = static_cast<device float*>(a.p[4]);
    const uint ntg = (a.cols <= 2048u) ? 128u : 256u;
    const uint nsg = ntg >> 5u;

    if (tok < 0) {
        if (tid == 0u) dst_s[row] = 0.0f;
        for (uint k = uint(tid) * 16u; k < a.cols; k += ntg * 16u) {
            *reinterpret_cast<device uint4*>(dst_row + k) = uint4(0u);
        }
        return;
    }

    threadgroup float s_max[8];
    device const half* src_row = static_cast<device const half*>(a.p[2]) + ulong(tok) * ulong(a.cols);
    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += ntg * 16u) {
        device const half4* sp = reinterpret_cast<device const half4*>(src_row + k);
        const half4 f0 = select(half4(0.0h), sp[0], isfinite(sp[0]));
        const half4 f1 = select(half4(0.0h), sp[1], isfinite(sp[1]));
        const half4 f2 = select(half4(0.0h), sp[2], isfinite(sp[2]));
        const half4 f3 = select(half4(0.0h), sp[3], isfinite(sp[3]));
        const half4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, float(max(max(a4.x, a4.y), max(a4.z, a4.w))));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < nsg; ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) dst_s[row] = row_max * (1.0f / 127.0f);
    float inv = (row_max > 0.0f && isfinite(row_max)) ? (127.0f / row_max) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.cols; k += ntg * 16u) {
        device const half4* sp = reinterpret_cast<device const half4*>(src_row + k);
        const float4 f0 = float4(select(half4(0.0h), sp[0], isfinite(sp[0])));
        const float4 f1 = float4(select(half4(0.0h), sp[1], isfinite(sp[1])));
        const float4 f2 = float4(select(half4(0.0h), sp[2], isfinite(sp[2])));
        const float4 f3 = float4(select(half4(0.0h), sp[3], isfinite(sp[3])));
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

// ---- 6.3. 0-Barrier 0-TGSM Per-Row INT8 Weight Decoders (GU & Down, skip empty experts) ----------------------------

struct MoeA10DqSlcArgs {
    device void* p[4]; // 0:table, 1:ecnt, 2:w_i8, 3:ws
    ulong up_off;
    ulong down_off;
    uint row_bytes;
    uint n_expert;
    uint e_begin;
    uint nr;
    uint nc;
    uint n_ff;
};
static_assert(sizeof(MoeA10DqSlcArgs) == 72, "MoeA10DqSlcArgs size mismatch");

static inline float a10_inv_amax_safe(float amax) {
    float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (!isfinite(inv)) inv = 0.0f;
    return inv;
}

static inline float a10_reduce_amax_8(float amax) {
    amax = max(amax, simd_shuffle_xor(amax, 4u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    return amax;
}

static inline uint a10_q5_hbit_dyn(uint qh, uint sb_idx) {
    return (sb_idx < 4u) ? ((qh << (4u - sb_idx)) & 0x10101010u)
                         : ((qh >> (sb_idx - 4u)) & 0x10101010u);
}

static inline uint4 a10_q5_hbit_dyn4(uint4 qh, uint sb_idx) {
    return uint4(a10_q5_hbit_dyn(qh.x, sb_idx), a10_q5_hbit_dyn(qh.y, sb_idx),
                 a10_q5_hbit_dyn(qh.z, sb_idx), a10_q5_hbit_dyn(qh.w, sb_idx));
}

static inline uint a10_q6_extract_word(uint ql, uint qh, uint q_part) {
    const uint lo4 = ((q_part >= 2u) ? (ql >> 4u) : ql) & 0x0F0F0F0Fu;
    const uint hi2 = (q_part == 0u) ? ((qh << 4u) & 0x30303030u)
                   : (q_part == 1u) ? ((qh << 2u) & 0x30303030u)
                   : (q_part == 2u) ? (qh & 0x30303030u)
                                    : ((qh >> 2u) & 0x30303030u);
    return lo4 | hi2;
}

static inline void a10_unpack_k45_scale_2(device const uchar* bl, uint sub4,
                                          thread float& dl0, thread float& nm0,
                                          thread float& dl1, thread float& nm1) {
    float d_f  = float(*reinterpret_cast<device const half*>(bl));
    float dm_f = float(*reinterpret_cast<device const half*>(bl + 2u));
    if (!isfinite(d_f))  d_f  = 0.0f;
    if (!isfinite(dm_f)) dm_f = 0.0f;
    device const uint* sc_u = reinterpret_cast<device const uint*>(bl + 4u);
    const uint s0 = sc_u[0], s1 = sc_u[1], s2 = sc_u[2];
    const uint sc_w = (sub4 < 2u) ? (s0 & 0x3F3F3F3Fu)
                                  : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2u) & 0x30303030u));
    const uint mn_w = (sub4 < 2u) ? (s1 & 0x3F3F3F3Fu)
                                  : (((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 >> 2u) & 0x30303030u));
    const uint sh = (sub4 & 1u) * 16u;
    dl0 = float((sc_w >> sh) & 0xFFu) * d_f;
    dl1 = float((sc_w >> (sh + 8u)) & 0xFFu) * d_f;
    nm0 = -(float((mn_w >> sh) & 0xFFu) * dm_f);
    nm1 = -(float((mn_w >> (sh + 8u)) & 0xFFu) * dm_f);
}

static inline void a10_u8_32_minmax(uint4 q0, uint4 q1, thread uchar& mn, thread uchar& mx) {
    const uchar4 a0 = as_type<uchar4>(q0.x), a1 = as_type<uchar4>(q0.y);
    const uchar4 a2 = as_type<uchar4>(q0.z), a3 = as_type<uchar4>(q0.w);
    const uchar4 b0 = as_type<uchar4>(q1.x), b1 = as_type<uchar4>(q1.y);
    const uchar4 b2 = as_type<uchar4>(q1.z), b3 = as_type<uchar4>(q1.w);
    const uchar4 lo = min(min(min(a0, a1), min(a2, a3)), min(min(b0, b1), min(b2, b3)));
    const uchar4 hi = max(max(max(a0, a1), max(a2, a3)), max(max(b0, b1), max(b2, b3)));
    mn = min(min(lo.x, lo.y), min(lo.z, lo.w));
    mx = max(max(hi.x, hi.y), max(hi.z, hi.w));
}

static inline int a10_q6_word_qmax(uint w) {
    const short4 a = abs(short4(as_type<uchar4>(w)) - short4(32));
    return int(max(max(a.x, a.y), max(a.z, a.w)));
}

static inline int a10_i8_32_qmax(uint4 q0, uint4 q1) {
    short4 m4 = max(max(abs(short4(as_type<char4>(q0.x))), abs(short4(as_type<char4>(q0.y)))),
                    max(abs(short4(as_type<char4>(q0.z))), abs(short4(as_type<char4>(q0.w)))));
    m4 = max(m4, max(max(abs(short4(as_type<char4>(q1.x))), abs(short4(as_type<char4>(q1.y)))),
                     max(abs(short4(as_type<char4>(q1.z))), abs(short4(as_type<char4>(q1.w))))));
    return int(max(max(m4.x, m4.y), max(m4.z, m4.w)));
}

static inline uint a10_pack_u4_affine(uint w, float dl_s, float nm_s) {
    return as_type<uint>(char4(clamp(rint(fma(float4(as_type<uchar4>(w)), dl_s, nm_s)),
                                     float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_pack_u16_affine(uint4 q, float dl_s, float nm_s) {
    return uint4(a10_pack_u4_affine(q.x, dl_s, nm_s),
                 a10_pack_u4_affine(q.y, dl_s, nm_s),
                 a10_pack_u4_affine(q.z, dl_s, nm_s),
                 a10_pack_u4_affine(q.w, dl_s, nm_s));
}

static inline uint a10_pack_q6_4(uint w, float sc) {
    const float4 f = float4(short4(as_type<uchar4>(w)) - short4(32)) * sc;
    return as_type<uint>(char4(clamp(rint(f), float4(-127.0f), float4(127.0f))));
}

static inline uint a10_pack_i8_4(uint w, float sc) {
    const float4 f = float4(as_type<char4>(w)) * sc;
    return as_type<uint>(char4(clamp(rint(f), float4(-127.0f), float4(127.0f))));
}

static inline uint4 a10_pack_i8_16(uint4 q, float sc) {
    return uint4(a10_pack_i8_4(q.x, sc), a10_pack_i8_4(q.y, sc),
                 a10_pack_i8_4(q.z, sc), a10_pack_i8_4(q.w, sc));
}

static inline float a10_q6_pair_amax(uint2 ql, uint2 qh, uint q_part, float ds) {
    const uint w0 = a10_q6_extract_word(ql.x, qh.x, q_part);
    const uint w1 = a10_q6_extract_word(ql.y, qh.y, q_part);
    return float(max(a10_q6_word_qmax(w0), a10_q6_word_qmax(w1))) * fabs(ds);
}

static inline uint2 a10_q6_pair_pack(uint2 ql, uint2 qh, uint q_part, float sc_f) {
    return uint2(a10_pack_q6_4(a10_q6_extract_word(ql.x, qh.x, q_part), sc_f),
                 a10_pack_q6_4(a10_q6_extract_word(ql.y, qh.y, q_part), sc_f));
}

// Single-pass-in-registers 4-lanes/superblock helper (used by GU n_sb==8 and Down n_sb==2 fast paths).
// REDUCE_32=true reduces across full 32-lane SG via simd_max; false reduces across 8-lane sub-SG via 3x xor.
template <int FMT, bool REDUCE_32>
static inline void a10_dq_i8_row_1pass_4th(device const uchar* w_base, int abs_row, int n_sb,
                                           uint sb, uint sub4, bool valid_row, bool write_scale,
                                           device int8_t* dst_sb, device float* dst_s) {
    if constexpr (FMT == A10_FMT_Q4_K) {
        float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
        uint4 lo0 = uint4(0u), lo1 = uint4(0u), hi0 = uint4(0u), hi1 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 144ul;
            a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
            device const uint4* qp = reinterpret_cast<device const uint4*>(bl + 16u + 32u * sub4);
            const uint4 raw0 = qp[0], raw1 = qp[1];
            lo0 = raw0 & uint4(0x0F0F0F0Fu);
            lo1 = raw1 & uint4(0x0F0F0F0Fu);
            hi0 = (raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
            hi1 = (raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu);
            uchar mn0, mx0, mn1, mx1;
            a10_u8_32_minmax(lo0, lo1, mn0, mx0);
            a10_u8_32_minmax(hi0, hi1, mn1, mx1);
            const float am0 = max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0)));
            const float am1 = max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1)));
            amax = max(am0, am1);
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float dl0_s = dl0 * inv, nm0_s = nm0 * inv;
            const float dl1_s = dl1 * inv, nm1_s = nm1 * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_pack_u16_affine(lo0, dl0_s, nm0_s);
            dst4[1] = a10_pack_u16_affine(lo1, dl0_s, nm0_s);
            dst4[2] = a10_pack_u16_affine(hi0, dl1_s, nm1_s);
            dst4[3] = a10_pack_u16_affine(hi1, dl1_s, nm1_s);
        }
    } else if constexpr (FMT == A10_FMT_Q5_K) {
        float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
        uint4 raw0 = uint4(0u), raw1 = uint4(0u), qh0 = uint4(0u), qh1 = uint4(0u);
        const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 176ul;
            a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
            device const uint4* qp  = reinterpret_cast<device const uint4*>(bl + 48u + 32u * sub4);
            device const uint4* qhp = reinterpret_cast<device const uint4*>(bl + 16u);
            raw0 = qp[0]; raw1 = qp[1];
            qh0  = qhp[0]; qh1 = qhp[1];
            uchar mn0, mx0, mn1, mx1;
            {
                const uint4 lo0 = (raw0 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb0);
                const uint4 lo1 = (raw1 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb0);
                a10_u8_32_minmax(lo0, lo1, mn0, mx0);
            }
            {
                const uint4 hi0 = ((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb1);
                const uint4 hi1 = ((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb1);
                a10_u8_32_minmax(hi0, hi1, mn1, mx1);
            }
            const float am0 = max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0)));
            const float am1 = max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1)));
            amax = max(am0, am1);
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float dl0_s = dl0 * inv, nm0_s = nm0 * inv;
            const float dl1_s = dl1 * inv, nm1_s = nm1 * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            {
                const uint4 lo0 = (raw0 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb0);
                const uint4 lo1 = (raw1 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb0);
                dst4[0] = a10_pack_u16_affine(lo0, dl0_s, nm0_s);
                dst4[1] = a10_pack_u16_affine(lo1, dl0_s, nm0_s);
            }
            {
                const uint4 hi0 = ((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb1);
                const uint4 hi1 = ((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb1);
                dst4[2] = a10_pack_u16_affine(hi0, dl1_s, nm1_s);
                dst4[3] = a10_pack_u16_affine(hi1, dl1_s, nm1_s);
            }
        }
    } else if constexpr (FMT == A10_FMT_Q6_K) {
        float4 ds0 = float4(0.0f), ds1 = float4(0.0f);
        uint2 ql0_0 = uint2(0u), ql1_0 = uint2(0u), qh_0 = uint2(0u);
        uint2 ql0_1 = uint2(0u), ql1_1 = uint2(0u), qh_1 = uint2(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* bl = w_base + ulong(sb) * 210ul;
            float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
            if (!isfinite(d_f)) d_f = 0.0f;
            const uint4 sc = a10_rd128_u16(bl + 192u);
            const uint is = sub4 >> 1u;
            const char4 c0 = as_type<char4>(sc.x), c1 = as_type<char4>(sc.y);
            const char4 c2 = as_type<char4>(sc.z), c3 = as_type<char4>(sc.w);
            ds0 = (is != 0u ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z)) * d_f;
            ds1 = (is != 0u ? float4(c2.y, c2.w, c3.y, c3.w) : float4(c2.x, c2.z, c3.x, c3.z)) * d_f;
            const uint l = 8u * sub4;
            ql0_0 = a10_rd64_u16(bl +   0u + l);
            ql1_0 = a10_rd64_u16(bl +  32u + l);
            qh_0  = a10_rd64_u16(bl + 128u + l);
            ql0_1 = a10_rd64_u16(bl +  64u + l);
            ql1_1 = a10_rd64_u16(bl +  96u + l);
            qh_1  = a10_rd64_u16(bl + 160u + l);
            amax = max(max(a10_q6_pair_amax(ql0_0, qh_0, 0u, ds0.x), a10_q6_pair_amax(ql1_0, qh_0, 1u, ds0.y)),
                       max(a10_q6_pair_amax(ql0_0, qh_0, 2u, ds0.z), a10_q6_pair_amax(ql1_0, qh_0, 3u, ds0.w)));
            amax = max(amax, max(max(a10_q6_pair_amax(ql0_1, qh_1, 0u, ds1.x), a10_q6_pair_amax(ql1_1, qh_1, 1u, ds1.y)),
                                 max(a10_q6_pair_amax(ql0_1, qh_1, 2u, ds1.z), a10_q6_pair_amax(ql1_1, qh_1, 3u, ds1.w))));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            device uint2* dst2 = reinterpret_cast<device uint2*>(dst_sb);
            dst2[ 0u + sub4] = a10_q6_pair_pack(ql0_0, qh_0, 0u, ds0.x * inv);
            dst2[ 4u + sub4] = a10_q6_pair_pack(ql1_0, qh_0, 1u, ds0.y * inv);
            dst2[ 8u + sub4] = a10_q6_pair_pack(ql0_0, qh_0, 2u, ds0.z * inv);
            dst2[12u + sub4] = a10_q6_pair_pack(ql1_0, qh_0, 3u, ds0.w * inv);
            dst2[16u + sub4] = a10_q6_pair_pack(ql0_1, qh_1, 0u, ds1.x * inv);
            dst2[20u + sub4] = a10_q6_pair_pack(ql1_1, qh_1, 1u, ds1.y * inv);
            dst2[24u + sub4] = a10_q6_pair_pack(ql0_1, qh_1, 2u, ds1.z * inv);
            dst2[28u + sub4] = a10_q6_pair_pack(ql1_1, qh_1, 3u, ds1.w * inv);
        }
    } else if constexpr (FMT == A10_FMT_Q6_K_N8) {
        uint4 ql0 = uint4(0u), ql1 = uint4(0u), qhp = uint4(0u);
        float4 ds0_lo = float4(0.0f), ds0_hi = float4(0.0f), ds1_lo = float4(0.0f), ds1_hi = float4(0.0f);
        float amax = 0.0f;
        if (valid_row) {
            const uint g  = uint(abs_row >> 3);
            const uint tr = uint(abs_row & 7);
            device const uchar* tile = w_base + (ulong(g) * ulong(n_sb) + ulong(sb)) * 1680ul;
            device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
            float d_f = float(*reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul));
            if (!isfinite(d_f)) d_f = 0.0f;
            ql0 = body[sub4];
            ql1 = body[4u + sub4];
            qhp = body[8u + sub4];
            const uint4 sc = body[12];
            ds0_lo = float4(as_type<char4>(sc.x)) * d_f;
            ds0_hi = float4(as_type<char4>(sc.y)) * d_f;
            ds1_lo = float4(as_type<char4>(sc.z)) * d_f;
            ds1_hi = float4(as_type<char4>(sc.w)) * d_f;
            amax = max(amax, float(a10_q6_word_qmax((ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u))) * fabs(ds0_lo.x));
            amax = max(amax, float(a10_q6_word_qmax((ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u))) * fabs(ds0_lo.y));
            amax = max(amax, float(a10_q6_word_qmax((ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u))) * fabs(ds0_lo.z));
            amax = max(amax, float(a10_q6_word_qmax((ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u))) * fabs(ds0_lo.w));
            amax = max(amax, float(a10_q6_word_qmax(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u)))        * fabs(ds0_hi.x));
            amax = max(amax, float(a10_q6_word_qmax(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u)))        * fabs(ds0_hi.y));
            amax = max(amax, float(a10_q6_word_qmax(((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u))) * fabs(ds0_hi.z));
            amax = max(amax, float(a10_q6_word_qmax(((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u))) * fabs(ds0_hi.w));
            amax = max(amax, float(a10_q6_word_qmax((ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u))) * fabs(ds1_lo.x));
            amax = max(amax, float(a10_q6_word_qmax((ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u))) * fabs(ds1_lo.y));
            amax = max(amax, float(a10_q6_word_qmax((ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u))) * fabs(ds1_lo.z));
            amax = max(amax, float(a10_q6_word_qmax((ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u))) * fabs(ds1_lo.w));
            amax = max(amax, float(a10_q6_word_qmax(((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u)))        * fabs(ds1_hi.x));
            amax = max(amax, float(a10_q6_word_qmax(((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u)))        * fabs(ds1_hi.y));
            amax = max(amax, float(a10_q6_word_qmax(((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u))) * fabs(ds1_hi.z));
            amax = max(amax, float(a10_q6_word_qmax(((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u))) * fabs(ds1_hi.w));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            device uint* dst_u = reinterpret_cast<device uint*>(dst_sb);
            dst_u[ 0u + sub4] = a10_pack_q6_4((ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u), ds0_lo.x * inv);
            dst_u[ 4u + sub4] = a10_pack_q6_4((ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u), ds0_lo.y * inv);
            dst_u[ 8u + sub4] = a10_pack_q6_4((ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u), ds0_lo.z * inv);
            dst_u[12u + sub4] = a10_pack_q6_4((ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u), ds0_lo.w * inv);
            dst_u[16u + sub4] = a10_pack_q6_4(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u),        ds0_hi.x * inv);
            dst_u[20u + sub4] = a10_pack_q6_4(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u),        ds0_hi.y * inv);
            dst_u[24u + sub4] = a10_pack_q6_4(((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u), ds0_hi.z * inv);
            dst_u[28u + sub4] = a10_pack_q6_4(((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u), ds0_hi.w * inv);
            dst_u[32u + sub4] = a10_pack_q6_4((ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u), ds1_lo.x * inv);
            dst_u[36u + sub4] = a10_pack_q6_4((ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u), ds1_lo.y * inv);
            dst_u[40u + sub4] = a10_pack_q6_4((ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u), ds1_lo.z * inv);
            dst_u[44u + sub4] = a10_pack_q6_4((ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u), ds1_lo.w * inv);
            dst_u[48u + sub4] = a10_pack_q6_4(((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u),        ds1_hi.x * inv);
            dst_u[52u + sub4] = a10_pack_q6_4(((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u),        ds1_hi.y * inv);
            dst_u[56u + sub4] = a10_pack_q6_4(((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u), ds1_hi.z * inv);
            dst_u[60u + sub4] = a10_pack_q6_4(((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u), ds1_hi.w * inv);
        }
    } else if constexpr (FMT == A10_FMT_Q8_0) {
        float d0 = 0.0f, d1 = 0.0f;
        uint4 q0 = uint4(0u), q1 = uint4(0u), q2 = uint4(0u), q3 = uint4(0u);
        float amax = 0.0f;
        if (valid_row) {
            device const uchar* b0 = w_base + ulong(sb) * 272ul + ulong(2u * sub4) * 34ul;
            device const uchar* b1 = b0 + 34u;
            d0 = float(*reinterpret_cast<device const half*>(b0));
            d1 = float(*reinterpret_cast<device const half*>(b1));
            if (!isfinite(d0)) d0 = 0.0f;
            if (!isfinite(d1)) d1 = 0.0f;
            q0 = a10_rd128_u16(b0 + 2u); q1 = a10_rd128_u16(b0 + 18u);
            q2 = a10_rd128_u16(b1 + 2u); q3 = a10_rd128_u16(b1 + 18u);
            amax = max(fabs(d0) * float(a10_i8_32_qmax(q0, q1)),
                       fabs(d1) * float(a10_i8_32_qmax(q2, q3)));
        }
        amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
        if (valid_row) {
            if (write_scale) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float sc0 = d0 * inv, sc1 = d1 * inv;
            device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
            dst4[0] = a10_pack_i8_16(q0, sc0);
            dst4[1] = a10_pack_i8_16(q1, sc0);
            dst4[2] = a10_pack_i8_16(q2, sc1);
            dst4[3] = a10_pack_i8_16(q3, sc1);
        }
    }
}

// Generic 2-pass helpers for arbitrary n_sb != 8 (GU) or n_sb != 2 (Down), 0 barriers, 0 TGSM.
template <int FMT>
static inline float a10_sb_amax_4th(device const uchar* w_base, int abs_row, int n_sb, uint sb, uint sub4) {
    if constexpr (FMT == A10_FMT_Q4_K) {
        device const uchar* bl = w_base + ulong(sb) * 144ul;
        float dl0, nm0, dl1, nm1;
        a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
        device const uint4* qp = reinterpret_cast<device const uint4*>(bl + 16u + 32u * sub4);
        const uint4 raw0 = qp[0], raw1 = qp[1];
        uchar mn0, mx0, mn1, mx1;
        a10_u8_32_minmax(raw0 & uint4(0x0F0F0F0Fu), raw1 & uint4(0x0F0F0F0Fu), mn0, mx0);
        a10_u8_32_minmax((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu), (raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu), mn1, mx1);
        return max(max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0))),
                   max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1))));
    } else if constexpr (FMT == A10_FMT_Q5_K) {
        device const uchar* bl = w_base + ulong(sb) * 176ul;
        float dl0, nm0, dl1, nm1;
        a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
        device const uint4* qp  = reinterpret_cast<device const uint4*>(bl + 48u + 32u * sub4);
        device const uint4* qhp = reinterpret_cast<device const uint4*>(bl + 16u);
        const uint4 raw0 = qp[0], raw1 = qp[1], qh0 = qhp[0], qh1 = qhp[1];
        const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
        uchar mn0, mx0, mn1, mx1;
        a10_u8_32_minmax((raw0 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb0),
                         (raw1 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb0), mn0, mx0);
        a10_u8_32_minmax(((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb1),
                         ((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb1), mn1, mx1);
        return max(max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0))),
                   max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1))));
    } else if constexpr (FMT == A10_FMT_Q6_K) {
        device const uchar* bl = w_base + ulong(sb) * 210ul;
        float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 sc = a10_rd128_u16(bl + 192u);
        const uint is = sub4 >> 1u;
        const char4 c0 = as_type<char4>(sc.x), c1 = as_type<char4>(sc.y);
        const char4 c2 = as_type<char4>(sc.z), c3 = as_type<char4>(sc.w);
        const float4 ds0 = (is != 0u ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z)) * d_f;
        const float4 ds1 = (is != 0u ? float4(c2.y, c2.w, c3.y, c3.w) : float4(c2.x, c2.z, c3.x, c3.z)) * d_f;
        const uint l = 8u * sub4;
        const uint2 ql0_0 = a10_rd64_u16(bl +   0u + l), ql1_0 = a10_rd64_u16(bl +  32u + l), qh_0 = a10_rd64_u16(bl + 128u + l);
        const uint2 ql0_1 = a10_rd64_u16(bl +  64u + l), ql1_1 = a10_rd64_u16(bl +  96u + l), qh_1 = a10_rd64_u16(bl + 160u + l);
        float am = max(max(a10_q6_pair_amax(ql0_0, qh_0, 0u, ds0.x), a10_q6_pair_amax(ql1_0, qh_0, 1u, ds0.y)),
                       max(a10_q6_pair_amax(ql0_0, qh_0, 2u, ds0.z), a10_q6_pair_amax(ql1_0, qh_0, 3u, ds0.w)));
        return max(am, max(max(a10_q6_pair_amax(ql0_1, qh_1, 0u, ds1.x), a10_q6_pair_amax(ql1_1, qh_1, 1u, ds1.y)),
                           max(a10_q6_pair_amax(ql0_1, qh_1, 2u, ds1.z), a10_q6_pair_amax(ql1_1, qh_1, 3u, ds1.w))));
    } else if constexpr (FMT == A10_FMT_Q6_K_N8) {
        const uint g  = uint(abs_row >> 3);
        const uint tr = uint(abs_row & 7);
        device const uchar* tile = w_base + (ulong(g) * ulong(n_sb) + ulong(sb)) * 1680ul;
        device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
        float d_f = float(*reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul));
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 ql0 = body[sub4], ql1 = body[4u + sub4], qhp = body[8u + sub4], sc = body[12];
        const float4 ds0_lo = float4(as_type<char4>(sc.x)) * d_f;
        const float4 ds0_hi = float4(as_type<char4>(sc.y)) * d_f;
        const float4 ds1_lo = float4(as_type<char4>(sc.z)) * d_f;
        const float4 ds1_hi = float4(as_type<char4>(sc.w)) * d_f;
        float am = 0.0f;
        am = max(am, float(a10_q6_word_qmax((ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u))) * fabs(ds0_lo.x));
        am = max(am, float(a10_q6_word_qmax((ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u))) * fabs(ds0_lo.y));
        am = max(am, float(a10_q6_word_qmax((ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u))) * fabs(ds0_lo.z));
        am = max(am, float(a10_q6_word_qmax((ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u))) * fabs(ds0_lo.w));
        am = max(am, float(a10_q6_word_qmax(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u)))        * fabs(ds0_hi.x));
        am = max(am, float(a10_q6_word_qmax(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u)))        * fabs(ds0_hi.y));
        am = max(am, float(a10_q6_word_qmax(((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u))) * fabs(ds0_hi.z));
        am = max(am, float(a10_q6_word_qmax(((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u))) * fabs(ds0_hi.w));
        am = max(am, float(a10_q6_word_qmax((ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u))) * fabs(ds1_lo.x));
        am = max(am, float(a10_q6_word_qmax((ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u))) * fabs(ds1_lo.y));
        am = max(am, float(a10_q6_word_qmax((ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u))) * fabs(ds1_lo.z));
        am = max(am, float(a10_q6_word_qmax((ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u))) * fabs(ds1_lo.w));
        am = max(am, float(a10_q6_word_qmax(((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u)))        * fabs(ds1_hi.x));
        am = max(am, float(a10_q6_word_qmax(((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u)))        * fabs(ds1_hi.y));
        am = max(am, float(a10_q6_word_qmax(((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u))) * fabs(ds1_hi.z));
        am = max(am, float(a10_q6_word_qmax(((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u))) * fabs(ds1_hi.w));
        return am;
    } else if constexpr (FMT == A10_FMT_Q8_0) {
        device const uchar* b0 = w_base + ulong(sb) * 272ul + ulong(2u * sub4) * 34ul;
        device const uchar* b1 = b0 + 34u;
        float d0 = float(*reinterpret_cast<device const half*>(b0));
        float d1 = float(*reinterpret_cast<device const half*>(b1));
        if (!isfinite(d0)) d0 = 0.0f;
        if (!isfinite(d1)) d1 = 0.0f;
        return max(fabs(d0) * float(a10_i8_32_qmax(a10_rd128_u16(b0 + 2u), a10_rd128_u16(b0 + 18u))),
                   fabs(d1) * float(a10_i8_32_qmax(a10_rd128_u16(b1 + 2u), a10_rd128_u16(b1 + 18u))));
    }
    return 0.0f;
}

template <int FMT>
static inline void a10_sb_quant_4th(device const uchar* w_base, int abs_row, int n_sb,
                                    uint sb, uint sub4, float inv, device int8_t* dst_sb) {
    if constexpr (FMT == A10_FMT_Q4_K) {
        device const uchar* bl = w_base + ulong(sb) * 144ul;
        float dl0, nm0, dl1, nm1;
        a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
        device const uint4* qp = reinterpret_cast<device const uint4*>(bl + 16u + 32u * sub4);
        const uint4 raw0 = qp[0], raw1 = qp[1];
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_pack_u16_affine(raw0 & uint4(0x0F0F0F0Fu), dl0 * inv, nm0 * inv);
        dst4[1] = a10_pack_u16_affine(raw1 & uint4(0x0F0F0F0Fu), dl0 * inv, nm0 * inv);
        dst4[2] = a10_pack_u16_affine((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu), dl1 * inv, nm1 * inv);
        dst4[3] = a10_pack_u16_affine((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu), dl1 * inv, nm1 * inv);
    } else if constexpr (FMT == A10_FMT_Q5_K) {
        device const uchar* bl = w_base + ulong(sb) * 176ul;
        float dl0, nm0, dl1, nm1;
        a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
        device const uint4* qp  = reinterpret_cast<device const uint4*>(bl + 48u + 32u * sub4);
        device const uint4* qhp = reinterpret_cast<device const uint4*>(bl + 16u);
        const uint4 raw0 = qp[0], raw1 = qp[1], qh0 = qhp[0], qh1 = qhp[1];
        const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_pack_u16_affine((raw0 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb0), dl0 * inv, nm0 * inv);
        dst4[1] = a10_pack_u16_affine((raw1 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb0), dl0 * inv, nm0 * inv);
        dst4[2] = a10_pack_u16_affine(((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb1), dl1 * inv, nm1 * inv);
        dst4[3] = a10_pack_u16_affine(((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb1), dl1 * inv, nm1 * inv);
    } else if constexpr (FMT == A10_FMT_Q6_K) {
        device const uchar* bl = w_base + ulong(sb) * 210ul;
        float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 sc = a10_rd128_u16(bl + 192u);
        const uint is = sub4 >> 1u;
        const char4 c0 = as_type<char4>(sc.x), c1 = as_type<char4>(sc.y);
        const char4 c2 = as_type<char4>(sc.z), c3 = as_type<char4>(sc.w);
        const float4 ds0 = (is != 0u ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z)) * (d_f * inv);
        const float4 ds1 = (is != 0u ? float4(c2.y, c2.w, c3.y, c3.w) : float4(c2.x, c2.z, c3.x, c3.z)) * (d_f * inv);
        const uint l = 8u * sub4;
        const uint2 ql0_0 = a10_rd64_u16(bl +   0u + l), ql1_0 = a10_rd64_u16(bl +  32u + l), qh_0 = a10_rd64_u16(bl + 128u + l);
        const uint2 ql0_1 = a10_rd64_u16(bl +  64u + l), ql1_1 = a10_rd64_u16(bl +  96u + l), qh_1 = a10_rd64_u16(bl + 160u + l);
        device uint2* dst2 = reinterpret_cast<device uint2*>(dst_sb);
        dst2[ 0u + sub4] = a10_q6_pair_pack(ql0_0, qh_0, 0u, ds0.x);
        dst2[ 4u + sub4] = a10_q6_pair_pack(ql1_0, qh_0, 1u, ds0.y);
        dst2[ 8u + sub4] = a10_q6_pair_pack(ql0_0, qh_0, 2u, ds0.z);
        dst2[12u + sub4] = a10_q6_pair_pack(ql1_0, qh_0, 3u, ds0.w);
        dst2[16u + sub4] = a10_q6_pair_pack(ql0_1, qh_1, 0u, ds1.x);
        dst2[20u + sub4] = a10_q6_pair_pack(ql1_1, qh_1, 1u, ds1.y);
        dst2[24u + sub4] = a10_q6_pair_pack(ql0_1, qh_1, 2u, ds1.z);
        dst2[28u + sub4] = a10_q6_pair_pack(ql1_1, qh_1, 3u, ds1.w);
    } else if constexpr (FMT == A10_FMT_Q6_K_N8) {
        const uint g  = uint(abs_row >> 3);
        const uint tr = uint(abs_row & 7);
        device const uchar* tile = w_base + (ulong(g) * ulong(n_sb) + ulong(sb)) * 1680ul;
        device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
        float d_f = float(*reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul));
        if (!isfinite(d_f)) d_f = 0.0f;
        const uint4 ql0 = body[sub4], ql1 = body[4u + sub4], qhp = body[8u + sub4], sc = body[12];
        const float s = d_f * inv;
        const float4 ds0_lo = float4(as_type<char4>(sc.x)) * s;
        const float4 ds0_hi = float4(as_type<char4>(sc.y)) * s;
        const float4 ds1_lo = float4(as_type<char4>(sc.z)) * s;
        const float4 ds1_hi = float4(as_type<char4>(sc.w)) * s;
        device uint* dst_u = reinterpret_cast<device uint*>(dst_sb);
        dst_u[ 0u + sub4] = a10_pack_q6_4((ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u), ds0_lo.x);
        dst_u[ 4u + sub4] = a10_pack_q6_4((ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u), ds0_lo.y);
        dst_u[ 8u + sub4] = a10_pack_q6_4((ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u), ds0_lo.z);
        dst_u[12u + sub4] = a10_pack_q6_4((ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u), ds0_lo.w);
        dst_u[16u + sub4] = a10_pack_q6_4(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u),        ds0_hi.x);
        dst_u[20u + sub4] = a10_pack_q6_4(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u),        ds0_hi.y);
        dst_u[24u + sub4] = a10_pack_q6_4(((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u), ds0_hi.z);
        dst_u[28u + sub4] = a10_pack_q6_4(((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u), ds0_hi.w);
        dst_u[32u + sub4] = a10_pack_q6_4((ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u), ds1_lo.x);
        dst_u[36u + sub4] = a10_pack_q6_4((ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u), ds1_lo.y);
        dst_u[40u + sub4] = a10_pack_q6_4((ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u), ds1_lo.z);
        dst_u[44u + sub4] = a10_pack_q6_4((ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u), ds1_lo.w);
        dst_u[48u + sub4] = a10_pack_q6_4(((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u),        ds1_hi.x);
        dst_u[52u + sub4] = a10_pack_q6_4(((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u),        ds1_hi.y);
        dst_u[56u + sub4] = a10_pack_q6_4(((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u), ds1_hi.z);
        dst_u[60u + sub4] = a10_pack_q6_4(((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u), ds1_hi.w);
    } else if constexpr (FMT == A10_FMT_Q8_0) {
        device const uchar* b0 = w_base + ulong(sb) * 272ul + ulong(2u * sub4) * 34ul;
        device const uchar* b1 = b0 + 34u;
        float d0 = float(*reinterpret_cast<device const half*>(b0));
        float d1 = float(*reinterpret_cast<device const half*>(b1));
        if (!isfinite(d0)) d0 = 0.0f;
        if (!isfinite(d1)) d1 = 0.0f;
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_pack_i8_16(a10_rd128_u16(b0 +  2u), d0 * inv);
        dst4[1] = a10_pack_i8_16(a10_rd128_u16(b0 + 18u), d0 * inv);
        dst4[2] = a10_pack_i8_16(a10_rd128_u16(b1 +  2u), d1 * inv);
        dst4[3] = a10_pack_i8_16(a10_rd128_u16(b1 + 18u), d1 * inv);
    }
}

// GU Per-Row Weight Decoder: nr = 2 * n_ff (Gate [0..n_ff), Up [n_ff..2*n_ff)), 8 rows/TG (1 SG = 32 lanes/row).
// Grid: {(2 * n_ff + 7) / 8, e_count, 1}, 256 th/TG. 0 barriers, 0 TGSM; skips empty experts at instruction #1.
template <int FMT>
kernel void poly_a10_moe_dq_i8_row_gu(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    const bool is_up = (row >= a.n_ff);
    const uint f = is_up ? (row - a.n_ff) : row;
    device const uchar* w_row_base = (is_up ? (E + a.up_off) : E) + ulong(f) * ulong(a.row_bytes);

    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;

    const uint n_sb = a.nc >> 8u;
    const uint sub4 = uint(lane) & 3u;
    if (n_sb == 8u) {
        const uint sb = uint(lane) >> 2u;
        a10_dq_i8_row_1pass_4th<FMT, true>(w_row_base, 0, 8, sb, sub4, true, lane == 0u,
                                           dst_row + ulong(sb) * 256ul, dst_s);
        return;
    }

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_sb_amax_4th<FMT>(w_row_base, 0, int(n_sb), sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_sb_quant_4th<FMT>(w_row_base, 0, int(n_sb), sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

// Down Per-Row Weight Decoder: nr = n_embd, nc = n_ff. 0 barriers, 0 TGSM; skips empty experts at instruction #1.
// Fast path n_sb == 2 (n_ff == 512): 32 rows/TG = 4 rows/SG = 8 lanes/row, grid {(n_embd+31)/32, e_count, 1}, 256 th/TG.
// Generic path n_sb != 2: 8 rows/TG = 1 SG/row, grid {(n_embd+7)/8, e_count, 1}, 256 th/TG.
template <int FMT>
kernel void poly_a10_moe_dq_i8_row_dn(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_down_base = table[e] + a.down_off;
    const uint n_sb = a.nc >> 8u;

    if (n_sb == 2u) {
        const uint row_in_sg = uint(lane) >> 3u; // 0..3
        const uint row = tg.x * 32u + uint(sg) * 4u + row_in_sg;
        const uint lane8 = uint(lane) & 7u;      // 0..7
        const uint sb   = lane8 >> 2u;           // 0..1
        const uint sub4 = lane8 & 3u;            // 0..3
        const bool valid_row = (row < a.nr);
        const uint safe_row = valid_row ? row : 0u;
        device const uchar* w_base = (FMT == A10_FMT_Q6_K_N8)
            ? w_down_base
            : (w_down_base + ulong(safe_row) * ulong(a.row_bytes));
        const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(safe_row);
        device int8_t* dst_sb = static_cast<device int8_t*>(a.p[2]) + out_row * 512ul + ulong(sb) * 256ul;
        device float*  dst_s  = static_cast<device float*>(a.p[3]) + out_row;
        a10_dq_i8_row_1pass_4th<FMT, false>(w_base, int(safe_row), 2, sb, sub4,
                                            valid_row, lane8 == 0u, dst_sb, dst_s);
        return;
    }

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;
    device const uchar* w_base = (FMT == A10_FMT_Q6_K_N8)
        ? w_down_base
        : (w_down_base + ulong(row) * ulong(a.row_bytes));
    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;
    const uint sub4 = uint(lane) & 3u;

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_sb_amax_4th<FMT>(w_base, int(row), int(n_sb), sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_sb_quant_4th<FMT>(w_base, int(row), int(n_sb), sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

// ---- 6.4. Unified SLC-Tiled Per-Row INT8 GEMM (32/64/96/128 x 64 execution_simdgroups<4> NAX + TGSM scale cache) ---

struct MoeA10GemmSlcArgs {
    device void* p[7]; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint nr;
    uint nc;
    uint chunk_idx;
    uint pad;
};
static_assert(sizeof(MoeA10GemmSlcArgs) == 72, "MoeA10GemmSlcArgs size mismatch");

template <int TM>
static inline void a10_gemm_i8_slc_body(constant MoeA10GemmSlcArgs& a,
                                        int row0, int m_rows, int local_e, int f0,
                                        threadgroup const float* s_xs,
                                        threadgroup const float* s_ws) {
    const int K  = int(a.nc);
    const int nr = int(a.nr);
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        static_cast<device int8_t*>(a.p[0]) + ulong(row0) * ulong(K),
        dextents<int32_t, 2>(K, m_rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        static_cast<device int8_t*>(a.p[1]) + ulong(local_e) * ulong(nr) * ulong(K),
        dextents<int32_t, 2>(K, nr));
    constexpr auto desc = matmul2d_descriptor(TM, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, f0);
    auto ci = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
    op.run(mA, mB, ci);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* out_h = static_cast<device half*>(a.p[4]) + ulong(row0) * ulong(nr) + ulong(f0);
    for (uint16_t i = 0; i < ci.get_capacity(); ++i) {
        if (ci.is_valid_element(i)) {
            const auto ix = ci.get_multidimensional_index(i);
            const int r = int(ix[1]);
            const int c = int(ix[0]);
            if (r < m_rows && (f0 + c) < nr) {
                out_h[ulong(r) * ulong(nr) + ulong(c)] = a10_hsat(float(ci[i]) * (s_xs[r] * s_ws[c]));
            }
        }
    }
}

template <int ROLE>
kernel void poly_a10_moe_gemm_i8_slc_role(constant MoeA10GemmSlcArgs& a [[buffer(0)]],
                                          uint3 tg [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]]) {
    const uint2 cm = static_cast<device const uint2*>(a.p[6])[a.chunk_idx];
    if (tg.y >= cm.y) return;
    const int4 tl = static_cast<device const int4*>(a.p[5])[cm.x + tg.y];
    const int row0 = tl.y, m_rows = tl.z, local_e = tl.w;
    const int f0 = int(tg.x) * 64;
    if (m_rows <= 0 || f0 >= int(a.nr)) return;

    threadgroup float s_xs[128];
    threadgroup float s_ws[64];
    if (int(tid) < m_rows) {
        s_xs[tid] = static_cast<device const float*>(a.p[2])[ulong(row0) + ulong(tid)];
    }
    if (int(tid) < 64 && (f0 + int(tid)) < int(a.nr)) {
        s_ws[tid] = static_cast<device const float*>(a.p[3])[ulong(local_e) * ulong(a.nr) + ulong(f0) + ulong(tid)];
    }

    if (m_rows <= 32)      a10_gemm_i8_slc_body<32>(a, row0, m_rows, local_e, f0, s_xs, s_ws);
    else if (m_rows <= 64) a10_gemm_i8_slc_body<64>(a, row0, m_rows, local_e, f0, s_xs, s_ws);
    else if (m_rows <= 96) a10_gemm_i8_slc_body<96>(a, row0, m_rows, local_e, f0, s_xs, s_ws);
    else                   a10_gemm_i8_slc_body<128>(a, row0, m_rows, local_e, f0, s_xs, s_ws);
}

// ---- 6.5. Fused SwiGLU + Optional Clamp -> Per-Row INT8 Quantizer (0-barrier fast path for n_ff == 512) ------------

struct MoeA10SwigluI8Args {
    device void* p[4]; // 0:meta, 1:gu_h ([total_rows, 2*n_ff]), 2:hs_i8 ([total_rows, n_ff]), 3:hs_s ([total_rows])
    uint n_ff;
    float clamp_limit;
    uint pad0;
    uint pad1;
};
static_assert(sizeof(MoeA10SwigluI8Args) == 48, "MoeA10SwigluI8Args size mismatch");

static inline float4 a10_swiglu4(float4 g, float4 u, bool do_clamp, float clamp_limit) {
    if (do_clamp) {
        g = min(g, float4(clamp_limit));
        u = clamp(u, float4(-clamp_limit), float4(clamp_limit));
    }
    const float4 gc  = max(g, float4(-80.0f));
    const float4 sig = select(float4(0.0f), g / (1.0f + exp(-gc)), g > float4(-80.0f));
    const float4 res = sig * u;
    return select(float4(0.0f), res, isfinite(res));
}

kernel void poly_a10_moe_swiglu_i8_row(constant MoeA10SwigluI8Args& a [[buffer(0)]],
                                       uint tg_x [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));

    if (a.n_ff == 512u) {
        const uint row = tg_x * 8u + uint(sg);
        if (row >= total_rows) return;
        device const uint4* g8 = static_cast<device const uint4*>(a.p[1]) + ulong(row) * 128ul;
        device const uint4* u8 = g8 + 64ul;
        const uint c0 = uint(lane) * 2u;
        const uint4 gr0 = g8[c0], gr1 = g8[c0 + 1u];
        const uint4 ur0 = u8[c0], ur1 = u8[c0 + 1u];
        const float4 f0 = a10_swiglu4(float4(half4(as_type<half2>(gr0.x), as_type<half2>(gr0.y))),
                                      float4(half4(as_type<half2>(ur0.x), as_type<half2>(ur0.y))),
                                      do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4(float4(half4(as_type<half2>(gr0.z), as_type<half2>(gr0.w))),
                                      float4(half4(as_type<half2>(ur0.z), as_type<half2>(ur0.w))),
                                      do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4(float4(half4(as_type<half2>(gr1.x), as_type<half2>(gr1.y))),
                                      float4(half4(as_type<half2>(ur1.x), as_type<half2>(ur1.y))),
                                      do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4(float4(half4(as_type<half2>(gr1.z), as_type<half2>(gr1.w))),
                                      float4(half4(as_type<half2>(ur1.z), as_type<half2>(ur1.w))),
                                      do_clamp, a.clamp_limit);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        float amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        amax = simd_max(amax);
        if (lane == 0u) static_cast<device float*>(a.p[3])[row] = amax * (1.0f / 127.0f);
        const float inv = a10_inv_amax_safe(amax);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        device uint4* dst16 = reinterpret_cast<device uint4*>(
            static_cast<device int8_t*>(a.p[2]) + ulong(row) * 512ul);
        dst16[lane] = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        return;
    }

    const uint row = tg_x;
    if (row >= total_rows) return;
    threadgroup float s_max[8];
    const ulong ff = ulong(a.n_ff);
    device const half* g_row = static_cast<device const half*>(a.p[1]) + ulong(row) * (2ul * ff);
    device const half* u_row = g_row + ff;
    device int8_t* dst_row   = static_cast<device int8_t*>(a.p[2]) + ulong(row) * ff;

    if (a.n_ff <= 4096u) {
        const uint k0 = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.n_ff) {
            device const half4* gp = reinterpret_cast<device const half4*>(g_row + k0);
            device const half4* up = reinterpret_cast<device const half4*>(u_row + k0);
            f0 = a10_swiglu4(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
            f1 = a10_swiglu4(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
            f2 = a10_swiglu4(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
            f3 = a10_swiglu4(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_max[0];
        for (uint s = 1u; s < 8u; ++s) row_max = max(row_max, s_max[s]);
        if (tid == 0u) static_cast<device float*>(a.p[3])[row] = row_max * (1.0f / 127.0f);
        const float inv = a10_inv_amax_safe(row_max);
        if (k0 < a.n_ff) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.n_ff; k += 4096u) {
        device const half4* gp = reinterpret_cast<device const half4*>(g_row + k);
        device const half4* up = reinterpret_cast<device const half4*>(u_row + k);
        const float4 f0 = a10_swiglu4(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < 8u; ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) static_cast<device float*>(a.p[3])[row] = row_max * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(row_max);
    for (uint k = uint(tid) * 16u; k < a.n_ff; k += 4096u) {
        device const half4* gp = reinterpret_cast<device const half4*>(g_row + k);
        device const half4* up = reinterpret_cast<device const half4*>(u_row + k);
        const float4 f0 = a10_swiglu4(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

#define A10_MOE_SLC_INST(nm, FMT) \
    template [[host_name("poly_a10_moe_dq_i8_row_gu_" #nm)]] kernel decltype(poly_a10_moe_dq_i8_row_gu<FMT>) poly_a10_moe_dq_i8_row_gu<FMT>; \
    template [[host_name("poly_a10_moe_dq_i8_row_dn_" #nm)]] kernel decltype(poly_a10_moe_dq_i8_row_dn<FMT>) poly_a10_moe_dq_i8_row_dn<FMT>;

A10_MOE_SLC_INST(q4_K, A10_FMT_Q4_K)
A10_MOE_SLC_INST(q5_K, A10_FMT_Q5_K)
A10_MOE_SLC_INST(q6_K, A10_FMT_Q6_K)
A10_MOE_SLC_INST(q8_0, A10_FMT_Q8_0)
#undef A10_MOE_SLC_INST

template [[host_name("poly_a10_moe_dq_i8_row_dn_q6_K_n8")]] kernel decltype(poly_a10_moe_dq_i8_row_dn<A10_FMT_Q6_K_N8>) poly_a10_moe_dq_i8_row_dn<A10_FMT_Q6_K_N8>;
template [[host_name("poly_a10_moe_gemm_i8_slc_gu")]] kernel decltype(poly_a10_moe_gemm_i8_slc_role<0>) poly_a10_moe_gemm_i8_slc_role<0>;
template [[host_name("poly_a10_moe_gemm_i8_slc_dn")]] kernel decltype(poly_a10_moe_gemm_i8_slc_role<1>) poly_a10_moe_gemm_i8_slc_role<1>;

// ====================================================================================================================
// ---- 7. Mode 4 (opt-in): SLC-Hot Persistent M_CAP=64 Per-Row INT8 + Static-K NAX + Coalesced Epilogue --------------
// ====================================================================================================================

// ---- 7.1. Parallel Expert-Grouped SLC4 Plan Scan (1 TG, scan_th = min(1024, max(32, align32(n_expert))), M_CAP=64) -

kernel void poly_a10_moe_plan_scan_slc4(constant MoeA10PlanSlcArgs& a [[buffer(0)]],
                                        ushort tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32];
    threadgroup uint s_tiles[32];
    threadgroup uint s_b0[32];
    threadgroup uint s_b1[32];
    threadgroup uint s_toff[1024];
    threadgroup uint s_big_off[1024];
    threadgroup uint s_sml_off[1024];
    if (tid < 32u) {
        s_rows[tid]  = 0u;
        s_tiles[tid] = 0u;
        s_b0[tid]    = 0u;
        s_b1[tid]    = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* bcnt = static_cast<device const uint*>(a.p[1]);
    device uint* boff       = static_cast<device uint*>(a.p[2]);
    device uint* eoff       = static_cast<device uint*>(a.p[3]);
    device int4* tiles      = static_cast<device int4*>(a.p[4]);
    device uint* meta       = static_cast<device uint*>(a.p[5]);
    device uint* ecnt       = static_cast<device uint*>(a.p[8]);
    device uint2* cmeta     = static_cast<device uint2*>(a.p[9]);

    const uint e = tid;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
        ecnt[e] = tot;
    }

    const uint full_t = tot >> 6u;
    const uint rem_t  = tot & 63u;
    const uint big_t  = full_t + ((rem_t > 32u) ? 1u : 0u);
    const uint sml_t  = (rem_t > 0u && rem_t <= 32u) ? 1u : 0u;
    const uint nt     = big_t + sml_t;

    const uint pr = simd_prefix_exclusive_sum(tot);
    const uint pt = simd_prefix_exclusive_sum(nt);
    const uint pb = simd_prefix_exclusive_sum(big_t);
    const uint ps = simd_prefix_exclusive_sum(sml_t);
    if (lane == 31u) {
        s_rows[sg]  = pr + tot;
        s_tiles[sg] = pt + nt;
        s_b0[sg]    = pb + big_t;
        s_b1[sg]    = ps + sml_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nsg = (a.n_expert + 31u) >> 5u;
    uint orow = 0u, all_rows = 0u;
    uint otile = 0u, all_tiles = 0u;
    uint obig = 0u, all_big = 0u;
    uint osml = 0u;
    for (uint s = 0u; s < nsg; ++s) {
        if (s < uint(sg)) {
            orow  += s_rows[s];
            otile += s_tiles[s];
            obig  += s_b0[s];
            osml  += s_b1[s];
        }
        all_rows  += s_rows[s];
        all_tiles += s_tiles[s];
        all_big   += s_b0[s];
    }

    const uint r0     = orow  + pr;
    const uint g_toff = otile + pt;
    const uint g_boff = obig  + pb;
    const uint g_soff = osml  + ps;
    if (e < a.n_expert) {
        eoff[e]      = r0;
        s_toff[e]    = g_toff;
        s_big_off[e] = g_boff;
        s_sml_off[e] = g_soff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% parallel per-expert tile emission: big tiles (>32) first, small tiles (1..32) trailing per chunk.
    if (e < a.n_expert) {
        const uint c   = e / a.e_chunk;
        const uint e0  = c * a.e_chunk;
        const uint e1  = min(a.n_expert, e0 + a.e_chunk);
        const uint ct0 = s_toff[e0];
        const uint ct1 = (e1 < a.n_expert) ? s_toff[e1] : all_tiles;
        const uint cb0 = s_big_off[e0];
        const uint cb1 = (e1 < a.n_expert) ? s_big_off[e1] : all_big;
        const uint c_big_tot = cb1 - cb0;
        const uint cs0 = s_sml_off[e0];
        if (e == e0) {
            cmeta[c] = uint2(ct0, ct1 - ct0);
        }
        const int le = int(e - e0);
        uint wb = ct0 + (g_boff - cb0);
        for (uint k = 0u; k < full_t; ++k) {
            tiles[wb++] = int4(int(e), int(r0 + k * 64u), 64, le);
        }
        if (rem_t > 32u) {
            tiles[wb++] = int4(int(e), int(r0 + full_t * 64u), int(rem_t), le);
        }
        if (sml_t != 0u) {
            tiles[ct0 + c_big_tot + (g_soff - cs0)] = int4(int(e), int(r0 + full_t * 64u), int(rem_t), le);
        }
    }

    if (tid == 0u) {
        meta[0] = all_tiles;
        meta[1] = all_rows;
        meta[2] = 0u;
        meta[3] = 0u;
    }
}

// ---- 7.2. Optimized Bit-Exact FP32 Per-Row INT8 Weight Decoders (mode=4, fast_math=false) --------------------------

kernel void poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                                 uint3 tg [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_down_base = table[e] + a.down_off;
    const uint n_sb = a.nc >> 8u;

    if (n_sb == 2u) {
        const uint row_in_sg = uint(lane) >> 3u; // 0..3
        const uint row = tg.x * 32u + uint(sg) * 4u + row_in_sg;
        const uint lane8 = uint(lane) & 7u;      // 0..7
        const uint sb   = lane8 >> 2u;           // 0..1
        const uint sub4 = lane8 & 3u;            // 0..3
        const bool valid_row = (row < a.nr);
        const uint safe_row = valid_row ? row : 0u;
        const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(safe_row);
        device int8_t* dst_sb = static_cast<device int8_t*>(a.p[2]) + out_row * 512ul + ulong(sb) * 256ul;
        device float*  dst_s  = static_cast<device float*>(a.p[3]) + out_row;

        uint w[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float4 ds0_lo = float4(0.0f), ds0_hi = float4(0.0f), ds1_lo = float4(0.0f), ds1_hi = float4(0.0f);
        float amax = 0.0f;
        if (valid_row) {
            const uint g  = uint(safe_row >> 3u);
            const uint tr = uint(safe_row & 7u);
            device const uchar* tile = w_down_base + (ulong(g) * 2ul + ulong(sb)) * 1680ul;
            device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr) * 208ul);
            float d_f = float(*reinterpret_cast<device const half*>(tile + 1664ul + ulong(tr) * 2ul));
            if (!isfinite(d_f)) d_f = 0.0f;
            const uint4 ql0 = body[sub4];
            const uint4 ql1 = body[4u + sub4];
            const uint4 qhp = body[8u + sub4];
            const uint4 sc  = body[12];
            ds0_lo = float4(as_type<char4>(sc.x)) * d_f;
            ds0_hi = float4(as_type<char4>(sc.y)) * d_f;
            ds1_lo = float4(as_type<char4>(sc.z)) * d_f;
            ds1_hi = float4(as_type<char4>(sc.w)) * d_f;

            w[ 0] = (ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u);
            w[ 1] = (ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u);
            w[ 2] = (ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u);
            w[ 3] = (ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u);
            w[ 4] = ((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u);
            w[ 5] = ((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u);
            w[ 6] = ((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u);
            w[ 7] = ((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u);
            w[ 8] = (ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u);
            w[ 9] = (ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u);
            w[10] = (ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u);
            w[11] = (ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u);
            w[12] = ((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u);
            w[13] = ((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u);
            w[14] = ((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u);
            w[15] = ((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u);

            const float4 qm0 = float4(a10_q6_word_qmax(w[ 0]), a10_q6_word_qmax(w[ 1]),
                                      a10_q6_word_qmax(w[ 2]), a10_q6_word_qmax(w[ 3])) * fabs(ds0_lo);
            const float4 qm1 = float4(a10_q6_word_qmax(w[ 4]), a10_q6_word_qmax(w[ 5]),
                                      a10_q6_word_qmax(w[ 6]), a10_q6_word_qmax(w[ 7])) * fabs(ds0_hi);
            const float4 qm2 = float4(a10_q6_word_qmax(w[ 8]), a10_q6_word_qmax(w[ 9]),
                                      a10_q6_word_qmax(w[10]), a10_q6_word_qmax(w[11])) * fabs(ds1_lo);
            const float4 qm3 = float4(a10_q6_word_qmax(w[12]), a10_q6_word_qmax(w[13]),
                                      a10_q6_word_qmax(w[14]), a10_q6_word_qmax(w[15])) * fabs(ds1_hi);
            const float4 qm = max(max(qm0, qm1), max(qm2, qm3));
            amax = max(max(qm.x, qm.y), max(qm.z, qm.w));
        }
        amax = a10_reduce_amax_8(amax);
        if (valid_row) {
            if (lane8 == 0u) *dst_s = amax * (1.0f / 127.0f);
            const float inv = a10_inv_amax_safe(amax);
            const float4 s0_lo = ds0_lo * inv;
            const float4 s0_hi = ds0_hi * inv;
            const float4 s1_lo = ds1_lo * inv;
            const float4 s1_hi = ds1_hi * inv;
            device uint* dst_u = reinterpret_cast<device uint*>(dst_sb);
            dst_u[ 0u + sub4] = a10_pack_q6_4(w[ 0], s0_lo.x);
            dst_u[ 4u + sub4] = a10_pack_q6_4(w[ 1], s0_lo.y);
            dst_u[ 8u + sub4] = a10_pack_q6_4(w[ 2], s0_lo.z);
            dst_u[12u + sub4] = a10_pack_q6_4(w[ 3], s0_lo.w);
            dst_u[16u + sub4] = a10_pack_q6_4(w[ 4], s0_hi.x);
            dst_u[20u + sub4] = a10_pack_q6_4(w[ 5], s0_hi.y);
            dst_u[24u + sub4] = a10_pack_q6_4(w[ 6], s0_hi.z);
            dst_u[28u + sub4] = a10_pack_q6_4(w[ 7], s0_hi.w);
            dst_u[32u + sub4] = a10_pack_q6_4(w[ 8], s1_lo.x);
            dst_u[36u + sub4] = a10_pack_q6_4(w[ 9], s1_lo.y);
            dst_u[40u + sub4] = a10_pack_q6_4(w[10], s1_lo.z);
            dst_u[44u + sub4] = a10_pack_q6_4(w[11], s1_lo.w);
            dst_u[48u + sub4] = a10_pack_q6_4(w[12], s1_hi.x);
            dst_u[52u + sub4] = a10_pack_q6_4(w[13], s1_hi.y);
            dst_u[56u + sub4] = a10_pack_q6_4(w[14], s1_hi.z);
            dst_u[60u + sub4] = a10_pack_q6_4(w[15], s1_hi.w);
        }
        return;
    }

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;
    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;
    const uint sub4 = uint(lane) & 3u;

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_sb_amax_4th<A10_FMT_Q6_K_N8>(w_down_base, int(row), int(n_sb), sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_sb_quant_4th<A10_FMT_Q6_K_N8>(w_down_base, int(row), int(n_sb), sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

template <bool REDUCE_32>
static inline void a10_dq_i8_row_1pass_4th_q5_v4(device const uchar* w_base, uint sb, uint sub4,
                                                 bool valid_row, bool write_scale,
                                                 device int8_t* dst_sb, device float* dst_s) {
    float dl0 = 0.0f, nm0 = 0.0f, dl1 = 0.0f, nm1 = 0.0f;
    uint4 lo0 = uint4(0u), lo1 = uint4(0u), hi0 = uint4(0u), hi1 = uint4(0u);
    float amax = 0.0f;
    if (valid_row) {
        device const uchar* bl = w_base + ulong(sb) * 176ul;
        a10_unpack_k45_scale_2(bl, sub4, dl0, nm0, dl1, nm1);
        device const uint4* qp  = reinterpret_cast<device const uint4*>(bl + 48u + 32u * sub4);
        device const uint4* qhp = reinterpret_cast<device const uint4*>(bl + 16u);
        const uint4 raw0 = qp[0], raw1 = qp[1];
        const uint4 qh0  = qhp[0], qh1 = qhp[1];
        const uint sb0 = 2u * sub4, sb1 = sb0 + 1u;
        lo0 = (raw0 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb0);
        lo1 = (raw1 & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb0);
        hi0 = ((raw0 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh0, sb1);
        hi1 = ((raw1 >> uint4(4u)) & uint4(0x0F0F0F0Fu)) | a10_q5_hbit_dyn4(qh1, sb1);
        uchar mn0, mx0, mn1, mx1;
        a10_u8_32_minmax(lo0, lo1, mn0, mx0);
        a10_u8_32_minmax(hi0, hi1, mn1, mx1);
        const float am0 = max(fabs(fma(dl0, float(mn0), nm0)), fabs(fma(dl0, float(mx0), nm0)));
        const float am1 = max(fabs(fma(dl1, float(mn1), nm1)), fabs(fma(dl1, float(mx1), nm1)));
        amax = max(am0, am1);
    }
    amax = REDUCE_32 ? simd_max(amax) : a10_reduce_amax_8(amax);
    if (valid_row) {
        if (write_scale) *dst_s = amax * (1.0f / 127.0f);
        const float inv = a10_inv_amax_safe(amax);
        const float dl0_s = dl0 * inv, nm0_s = nm0 * inv;
        const float dl1_s = dl1 * inv, nm1_s = nm1 * inv;
        device uint4* dst4 = reinterpret_cast<device uint4*>(dst_sb + ulong(sub4) * 64ul);
        dst4[0] = a10_pack_u16_affine(lo0, dl0_s, nm0_s);
        dst4[1] = a10_pack_u16_affine(lo1, dl0_s, nm0_s);
        dst4[2] = a10_pack_u16_affine(hi0, dl1_s, nm1_s);
        dst4[3] = a10_pack_u16_affine(hi1, dl1_s, nm1_s);
    }
}

kernel void poly_a10_moe_dq_i8_row_gu_q5_K_v4(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* E = table[e];
    const bool is_up = (row >= a.n_ff);
    const uint f = is_up ? (row - a.n_ff) : row;
    device const uchar* w_row_base = (is_up ? (E + a.up_off) : E) + ulong(f) * ulong(a.row_bytes);

    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;

    const uint n_sb = a.nc >> 8u;
    const uint sub4 = uint(lane) & 3u;
    if (n_sb == 8u) {
        const uint sb = uint(lane) >> 2u;
        a10_dq_i8_row_1pass_4th_q5_v4<true>(w_row_base, sb, sub4, true, lane == 0u,
                                            dst_row + ulong(sb) * 256ul, dst_s);
        return;
    }

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_sb_amax_4th<A10_FMT_Q5_K>(w_row_base, 0, int(n_sb), sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_sb_quant_4th<A10_FMT_Q5_K>(w_row_base, 0, int(n_sb), sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

kernel void poly_a10_moe_dq_i8_row_dn_q5_K_v4(constant MoeA10DqSlcArgs& a [[buffer(0)]],
                                              uint3 tg [[threadgroup_position_in_grid]],
                                              ushort sg [[simdgroup_index_in_threadgroup]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint local_e = tg.y;
    const uint e = a.e_begin + local_e;
    if (e >= a.n_expert || static_cast<device const uint*>(a.p[1])[e] == 0u) return;

    device const uchar* device const* table = static_cast<device const uchar* device const*>(a.p[0]);
    device const uchar* w_down_base = table[e] + a.down_off;
    const uint n_sb = a.nc >> 8u;

    if (n_sb == 2u) {
        const uint row_in_sg = uint(lane) >> 3u; // 0..3
        const uint row = tg.x * 32u + uint(sg) * 4u + row_in_sg;
        const uint lane8 = uint(lane) & 7u;      // 0..7
        const uint sb   = lane8 >> 2u;           // 0..1
        const uint sub4 = lane8 & 3u;            // 0..3
        const bool valid_row = (row < a.nr);
        const uint safe_row = valid_row ? row : 0u;
        device const uchar* w_base = w_down_base + ulong(safe_row) * ulong(a.row_bytes);
        const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(safe_row);
        device int8_t* dst_sb = static_cast<device int8_t*>(a.p[2]) + out_row * 512ul + ulong(sb) * 256ul;
        device float*  dst_s  = static_cast<device float*>(a.p[3]) + out_row;
        a10_dq_i8_row_1pass_4th_q5_v4<false>(w_base, sb, sub4, valid_row, lane8 == 0u, dst_sb, dst_s);
        return;
    }

    const uint row = tg.x * 8u + uint(sg);
    if (row >= a.nr) return;
    device const uchar* w_base = w_down_base + ulong(row) * ulong(a.row_bytes);
    const ulong out_row = ulong(local_e) * ulong(a.nr) + ulong(row);
    device int8_t* dst_row = static_cast<device int8_t*>(a.p[2]) + out_row * ulong(a.nc);
    device float*  dst_s   = static_cast<device float*>(a.p[3]) + out_row;
    const uint sub4 = uint(lane) & 3u;

    float amax = 0.0f;
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) amax = max(amax, a10_sb_amax_4th<A10_FMT_Q5_K>(w_base, int(row), int(n_sb), sb, sub4));
    }
    amax = simd_max(amax);
    if (lane == 0u) *dst_s = amax * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(amax);
    for (uint sb_base = 0u; sb_base < n_sb; sb_base += 8u) {
        const uint sb = sb_base + (uint(lane) >> 2u);
        if (sb < n_sb) a10_sb_quant_4th<A10_FMT_Q5_K>(w_base, int(row), int(n_sb), sb, sub4, inv, dst_row + ulong(sb) * 256ul);
    }
}

// ---- 7.3. Persistent SLC4 Per-Row INT8 GEMM (16/32/64 x 64 static-K NAX + 16 KiB TGSM coalesced epilogue) ---------

struct MoeA10GemmSlc4Args {
    device void* p[7]; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint nr;
    uint nc;
    uint chunk_idx;
    uint e_begin;
    uint grid_y;
    uint pad;
};
static_assert(sizeof(MoeA10GemmSlc4Args) == 80, "MoeA10GemmSlc4Args size mismatch");

template <int TM, int KSTATIC>
static inline void a10_gemm_i8_slc4_run(device int8_t* a_ptr, device int8_t* b_ptr,
                                        int K, int m_rows, int nr, int f0,
                                        threadgroup int32_t* s_i32) {
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(a_ptr, dextents<int32_t, 2>(K, m_rows));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_ptr, dextents<int32_t, 2>(K, nr));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tS(s_i32, dextents<int32_t, 2>(64, TM));
    auto mA = tA.slice(0, 0);
    auto mB = tB.slice(0, f0);
    if constexpr (KSTATIC > 0) {
        constexpr auto desc = matmul2d_descriptor(TM, 64, KSTATIC, false, true, false);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto ci = op.template get_destination_cooperative_tensor<
            __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
            __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
        op.run(mA, mB, ci);
        ci.store(tS);
    } else {
        constexpr auto desc = matmul2d_descriptor(TM, 64, dynamic_length_v<int>, false, true, false);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto ci = op.template get_destination_cooperative_tensor<
            __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
            __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, int32_t>();
        op.run(mA, mB, ci);
        ci.store(tS);
    }
}

template <int KSTATIC>
kernel void poly_a10_moe_gemm_i8_slc4(constant MoeA10GemmSlc4Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]]) {
    const uint2 cm = static_cast<device const uint2*>(a.p[6])[a.chunk_idx];
    const int f0 = int(tg.x) * 64;
    const int nr = int(a.nr);
    if (f0 >= nr) return;
    const int K = (KSTATIC > 0) ? KSTATIC : int(a.nc);

    threadgroup int4 s_i4[64 * 16];
    threadgroup int32_t* s_i32 = reinterpret_cast<threadgroup int32_t*>(s_i4);

    const uint r_sub = uint(tid) >> 3u; // 0..15
    const uint c8    = uint(tid) & 7u;  // 0..7 (8 halfs = 16 bytes)
    const ulong nr8  = ulong(nr >> 3);
    const bool col_ok = (f0 + int(c8) * 8) < nr;

    for (uint ti = tg.y; ti < cm.y; ti += a.grid_y) {
        if (ti > tg.y) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int4 tl = static_cast<device const int4*>(a.p[5])[cm.x + ti];
        const int row0 = tl.y, m_rows = tl.z, local_e = tl.x - int(a.e_begin);
        if (m_rows <= 0 || local_e < 0) continue;

        device int8_t* a_ptr = static_cast<device int8_t*>(a.p[0]) + ulong(row0) * ulong(K);
        device int8_t* b_ptr = static_cast<device int8_t*>(a.p[1]) + ulong(local_e) * ulong(nr) * ulong(K);

        uint lim;
        if (m_rows <= 16) {
            a10_gemm_i8_slc4_run<16, KSTATIC>(a_ptr, b_ptr, K, m_rows, nr, f0, s_i32);
            lim = 16u;
        } else if (m_rows <= 32) {
            a10_gemm_i8_slc4_run<32, KSTATIC>(a_ptr, b_ptr, K, m_rows, nr, f0, s_i32);
            lim = 32u;
        } else {
            a10_gemm_i8_slc4_run<64, KSTATIC>(a_ptr, b_ptr, K, m_rows, nr, f0, s_i32);
            lim = 64u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (col_ok) {
            device const float4* ws4 = reinterpret_cast<device const float4*>(
                static_cast<device const float*>(a.p[3]) + ulong(local_e) * ulong(nr) + ulong(f0));
            const float4 w0 = ws4[2u * c8];
            const float4 w1 = ws4[2u * c8 + 1u];
            device const float* xs = static_cast<device const float*>(a.p[2]) + ulong(row0);
            device uint4* dst8 = reinterpret_cast<device uint4*>(
                static_cast<device half*>(a.p[4]) + ulong(row0) * ulong(nr) + ulong(f0));
            for (uint rb = 0u; rb < lim; rb += 16u) {
                const uint r = rb + r_sub;
                if (int(r) < m_rows) {
                    const float x = xs[r];
                    const uint base4 = r * 16u + 2u * c8;
                    const half4 h0 = a10_hsat4(float4(s_i4[base4])      * (x * w0));
                    const half4 h1 = a10_hsat4(float4(s_i4[base4 + 1u]) * (x * w1));
                    dst8[ulong(r) * nr8 + ulong(c8)] = a10_pack_h8(h0, h1);
                }
            }
        }
    }
}

// ---- 7.4. Fused SwiGLU + Optional Clamp -> Per-Row INT8 Quantizer v4 (fast::exp2, fast_math=false) -----------------

static inline float4 a10_swiglu4_fast(float4 g, float4 u, bool do_clamp, float clamp_limit) {
    if (do_clamp) {
        g = min(g, float4(clamp_limit));
        u = clamp(u, float4(-clamp_limit), float4(clamp_limit));
    }
    constexpr float kNegLog2E = -1.4426950408889634f;
    const float4 gc  = max(g, float4(-80.0f));
    const float4 sig = select(float4(0.0f), g / (1.0f + fast::exp2(gc * kNegLog2E)), g > float4(-80.0f));
    const float4 res = sig * u;
    return select(float4(0.0f), res, isfinite(res));
}

kernel void poly_a10_moe_swiglu_i8_row_v4(constant MoeA10SwigluI8Args& a [[buffer(0)]],
                                          uint tg_x [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_rows = static_cast<device const uint*>(a.p[0])[1];
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));

    if (a.n_ff == 512u) {
        const uint row = tg_x * 8u + uint(sg);
        if (row >= total_rows) return;
        device const uint4* g8 = static_cast<device const uint4*>(a.p[1]) + ulong(row) * 128ul;
        device const uint4* u8 = g8 + 64ul;
        const uint c0 = uint(lane) * 2u;
        const uint4 gr0 = g8[c0], gr1 = g8[c0 + 1u];
        const uint4 ur0 = u8[c0], ur1 = u8[c0 + 1u];
        const float4 f0 = a10_swiglu4_fast(float4(half4(as_type<half2>(gr0.x), as_type<half2>(gr0.y))),
                                           float4(half4(as_type<half2>(ur0.x), as_type<half2>(ur0.y))),
                                           do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4_fast(float4(half4(as_type<half2>(gr0.z), as_type<half2>(gr0.w))),
                                           float4(half4(as_type<half2>(ur0.z), as_type<half2>(ur0.w))),
                                           do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4_fast(float4(half4(as_type<half2>(gr1.x), as_type<half2>(gr1.y))),
                                           float4(half4(as_type<half2>(ur1.x), as_type<half2>(ur1.y))),
                                           do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4_fast(float4(half4(as_type<half2>(gr1.z), as_type<half2>(gr1.w))),
                                           float4(half4(as_type<half2>(ur1.z), as_type<half2>(ur1.w))),
                                           do_clamp, a.clamp_limit);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        float amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        amax = simd_max(amax);
        if (lane == 0u) static_cast<device float*>(a.p[3])[row] = amax * (1.0f / 127.0f);
        const float inv = a10_inv_amax_safe(amax);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        device uint4* dst16 = reinterpret_cast<device uint4*>(
            static_cast<device int8_t*>(a.p[2]) + ulong(row) * 512ul);
        dst16[lane] = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        return;
    }

    const uint row = tg_x;
    if (row >= total_rows) return;
    threadgroup float s_max[8];
    const ulong ff = ulong(a.n_ff);
    device const half* g_row = static_cast<device const half*>(a.p[1]) + ulong(row) * (2ul * ff);
    device const half* u_row = g_row + ff;
    device int8_t* dst_row   = static_cast<device int8_t*>(a.p[2]) + ulong(row) * ff;

    if (a.n_ff <= 4096u) {
        const uint k0 = uint(tid) * 16u;
        float4 f0 = float4(0.0f), f1 = float4(0.0f), f2 = float4(0.0f), f3 = float4(0.0f);
        float amax = 0.0f;
        if (k0 < a.n_ff) {
            device const half4* gp = reinterpret_cast<device const half4*>(g_row + k0);
            device const half4* up = reinterpret_cast<device const half4*>(u_row + k0);
            f0 = a10_swiglu4_fast(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
            f1 = a10_swiglu4_fast(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
            f2 = a10_swiglu4_fast(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
            f3 = a10_swiglu4_fast(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
            const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            amax = max(max(a4.x, a4.y), max(a4.z, a4.w));
        }
        amax = simd_max(amax);
        if (lane == 0u) s_max[sg] = amax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = s_max[0];
        for (uint s = 1u; s < 8u; ++s) row_max = max(row_max, s_max[s]);
        if (tid == 0u) static_cast<device float*>(a.p[3])[row] = row_max * (1.0f / 127.0f);
        const float inv = a10_inv_amax_safe(row_max);
        if (k0 < a.n_ff) {
            const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
            const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
            *reinterpret_cast<device uint4*>(dst_row + k0) =
                uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
        }
        return;
    }

    float amax = 0.0f;
    for (uint k = uint(tid) * 16u; k < a.n_ff; k += 4096u) {
        device const half4* gp = reinterpret_cast<device const half4*>(g_row + k);
        device const half4* up = reinterpret_cast<device const half4*>(u_row + k);
        const float4 f0 = a10_swiglu4_fast(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4_fast(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4_fast(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4_fast(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
        const float4 a4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        amax = max(amax, max(max(a4.x, a4.y), max(a4.z, a4.w)));
    }
    amax = simd_max(amax);
    if (lane == 0u) s_max[sg] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = s_max[0];
    for (uint s = 1u; s < 8u; ++s) row_max = max(row_max, s_max[s]);
    if (tid == 0u) static_cast<device float*>(a.p[3])[row] = row_max * (1.0f / 127.0f);
    const float inv = a10_inv_amax_safe(row_max);
    for (uint k = uint(tid) * 16u; k < a.n_ff; k += 4096u) {
        device const half4* gp = reinterpret_cast<device const half4*>(g_row + k);
        device const half4* up = reinterpret_cast<device const half4*>(u_row + k);
        const float4 f0 = a10_swiglu4_fast(float4(gp[0]), float4(up[0]), do_clamp, a.clamp_limit);
        const float4 f1 = a10_swiglu4_fast(float4(gp[1]), float4(up[1]), do_clamp, a.clamp_limit);
        const float4 f2 = a10_swiglu4_fast(float4(gp[2]), float4(up[2]), do_clamp, a.clamp_limit);
        const float4 f3 = a10_swiglu4_fast(float4(gp[3]), float4(up[3]), do_clamp, a.clamp_limit);
        const char4 q0 = char4(clamp(rint(f0 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q1 = char4(clamp(rint(f1 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q2 = char4(clamp(rint(f2 * inv), float4(-127.0f), float4(127.0f)));
        const char4 q3 = char4(clamp(rint(f3 * inv), float4(-127.0f), float4(127.0f)));
        *reinterpret_cast<device uint4*>(dst_row + k) =
            uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }
}

template [[host_name("poly_a10_moe_gemm_i8_slc4_k512")]]  kernel decltype(poly_a10_moe_gemm_i8_slc4<512>)  poly_a10_moe_gemm_i8_slc4<512>;
template [[host_name("poly_a10_moe_gemm_i8_slc4_k2048")]] kernel decltype(poly_a10_moe_gemm_i8_slc4<2048>) poly_a10_moe_gemm_i8_slc4<2048>;
template [[host_name("poly_a10_moe_gemm_i8_slc4_dyn")]]   kernel decltype(poly_a10_moe_gemm_i8_slc4<0>)    poly_a10_moe_gemm_i8_slc4<0>;
