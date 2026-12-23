// metal/src/poly/dense_a10.metal - Apple10 Metal 4 Intra-TG + Single-Dispatch Cross-TG Split-K
// COOP_K4 matmul2d<16, TN, 32> Dense GEMM (Q8_0, Q6_K, Q4_K, Q5_K) with hoisted cooperative-tensor
// decoding, FP16 activation pass-through, multi-matrix single-dispatch fusion (count = 1..8), and
// fused SwiGLU->FP16 for strata-poly.
#include <metal_stdlib>
using namespace metal;
#ifdef POLY_DENSE_A10_MPP
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

struct DenseA10ConvArgs {
    device void* p[3];   // to_half: [0]=src_f32, [1]=dst_h
                         // swiglu_to_half: [0]=gate_f32, [1]=up_f32, [2]=dst_h
    ulong total;         // scalar element count (rows * cols)
    float clamp_limit;
    uint pad;
};
static_assert(sizeof(DenseA10ConvArgs) == 40, "DenseA10ConvArgs size mismatch");

struct DenseA10Args {
    device void* x_h;                       // half[rows, ni]
    device void* w[8];                      // weight matrices (same FMT and ni)
    device void* y[8];                      // float[rows, no[j]]
    coherent(device) device float* part_sk; // [kMaxSkTiles, sk, TM * TN] (used when SINGLE_SK)
    device atomic_uint* tile_arrive;        // [kMaxSkTiles] arrival counters (used when SINGLE_SK)
    ulong row_bytes;
    uint no[8];
    uint tile_off[9];                       // prefix sum of ceil(no[j] / TN); tile_off[count] == grid.x
    int ni;
    int rows;
    int count;
    int sk;
    uint arrive_stride;                     // 1u (4B default) or 32u (128B cacheline-padded)
};
static_assert(sizeof(DenseA10Args) == 248, "DenseA10Args size mismatch");
static_assert(sizeof(DenseA10Args) <= 512, "DenseA10Args exceeds 512B limit");

kernel void poly_a10_f32_to_half(constant DenseA10ConvArgs& a [[buffer(0)]],
                                 uint gid [[thread_position_in_grid]]) {
    const ulong total = a.total;
    if ((total & 3ul) == 0ul) {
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

kernel void poly_a10_swiglu_to_half(constant DenseA10ConvArgs& a [[buffer(0)]],
                                    uint gid [[thread_position_in_grid]]) {
    const ulong total = a.total;
    const bool do_clamp = (a.clamp_limit > 0.0f && isfinite(a.clamp_limit));
    if ((total & 3ul) == 0ul) {
        const ulong n4 = total >> 2;
        if (ulong(gid) >= n4) return;
        float4 g = static_cast<device const float4*>(a.p[0])[gid];
        float4 u = static_cast<device const float4*>(a.p[1])[gid];
        if (do_clamp) {
            g = min(g, float4(a.clamp_limit));
            u = clamp(u, float4(-a.clamp_limit), float4(a.clamp_limit));
        }
        const float4 res = (g / (1.0f + exp(-g))) * u;
        static_cast<device half4*>(a.p[2])[gid] = half4(clamp(res, -65504.0f, 65504.0f));
    } else {
        if (ulong(gid) >= total) return;
        float g = static_cast<device const float*>(a.p[0])[gid];
        float u = static_cast<device const float*>(a.p[1])[gid];
        if (do_clamp) {
            g = min(g, a.clamp_limit);
            u = clamp(u, -a.clamp_limit, a.clamp_limit);
        }
        const float res = (g / (1.0f + exp(-g))) * u;
        static_cast<device half*>(a.p[2])[gid] = half(clamp(res, -65504.0f, 65504.0f));
    }
}

struct DenseA10RepackQ6Args {
    device const uchar* src;     // raw Q6_K [src_rows, ni]
    device const int* row_idx;   // optional [n_rows] row gather indices (nullable -> identity)
    device uchar* dst;           // planar Q6_K [n_rows, ni] (in-place allowed when row_idx == nullptr && row_bytes <= 4096)
    ulong row_bytes;             // n_sb * 210
    int n_sb;                    // ni / 256 (multiple of 8)
    int n_rows;
};
static_assert(sizeof(DenseA10RepackQ6Args) == 40, "DenseA10RepackQ6Args size mismatch");

static inline uint a10_rd32(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline uint a10_rd32_tg(threadgroup const ushort* s, uint byte_off) {
    const uint u = byte_off >> 1u;
    return uint(s[u]) | (uint(s[u + 1u]) << 16u);
}

// Pure-Metal gather + 16B-aligned per-row SoA Planar Q6_K repack (0 extra bytes: n_sb * 210 B/row):
//   ql_plane: [0, n_sb*128)            (16B-aligned)
//   qh_plane: [n_sb*128, n_sb*192)     (16B-aligned)
//   sc_plane: [n_sb*192, n_sb*208)     (16B-aligned)
//   d_plane:  [n_sb*208, n_sb*210)     (16B-aligned when n_sb % 8 == 0)
// Grid: {n_rows, 1, 1}, Threads: 256.
kernel void poly_a10_repack_q6k_planar(constant DenseA10RepackQ6Args& a [[buffer(0)]],
                                       uint r [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    if (int(r) >= a.n_rows) return;
    const uint n_sb = uint(a.n_sb);
    const ulong row_bytes = a.row_bytes;
    const int src_r = (a.row_idx != nullptr) ? a.row_idx[r] : int(r);
    device const uchar* src_row = a.src + ulong(src_r) * row_bytes;
    device uchar* dst_row = a.dst + ulong(r) * row_bytes;

    device uint* dst_ql = reinterpret_cast<device uint*>(dst_row);
    device uint* dst_qh = reinterpret_cast<device uint*>(dst_row + ulong(n_sb) * 128ul);
    device uint* dst_sc = reinterpret_cast<device uint*>(dst_row + ulong(n_sb) * 192ul);
    device half* dst_d  = reinterpret_cast<device half*>(dst_row + ulong(n_sb) * 208ul);

    const bool in_place = (src_row == dst_row);
    threadgroup ushort s_row[2048];
    if (in_place) {
        const uint n_u16 = uint(row_bytes >> 1u);
        device const ushort* src_u16 = reinterpret_cast<device const ushort*>(src_row);
        for (uint i = tid; i < n_u16; i += 256u) s_row[i] = src_u16[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_sb * 32u; i += 256u) {
            const uint sb = i >> 5u;
            const uint off4 = (i & 31u) * 4u;
            dst_ql[i] = a10_rd32_tg(s_row, sb * 210u + off4);
        }
        for (uint i = tid; i < n_sb * 16u; i += 256u) {
            const uint sb = i >> 4u;
            const uint off4 = (i & 15u) * 4u;
            dst_qh[i] = a10_rd32_tg(s_row, sb * 210u + 128u + off4);
        }
        for (uint i = tid; i < n_sb * 4u; i += 256u) {
            const uint sb = i >> 2u;
            const uint off4 = (i & 3u) * 4u;
            dst_sc[i] = a10_rd32_tg(s_row, sb * 210u + 192u + off4);
        }
        for (uint sb = tid; sb < n_sb; sb += 256u) {
            dst_d[sb] = as_type<half>(s_row[(sb * 210u + 208u) >> 1u]);
        }
        return;
    }

    for (uint i = tid; i < n_sb * 32u; i += 256u) {
        const uint sb = i >> 5u;
        const uint off4 = (i & 31u) * 4u;
        dst_ql[i] = a10_rd32(src_row + ulong(sb) * 210ul + ulong(off4));
    }
    for (uint i = tid; i < n_sb * 16u; i += 256u) {
        const uint sb = i >> 4u;
        const uint off4 = (i & 15u) * 4u;
        dst_qh[i] = a10_rd32(src_row + ulong(sb) * 210ul + 128ul + ulong(off4));
    }
    for (uint i = tid; i < n_sb * 4u; i += 256u) {
        const uint sb = i >> 2u;
        const uint off4 = (i & 3u) * 4u;
        dst_sc[i] = a10_rd32(src_row + ulong(sb) * 210ul + 192ul + ulong(off4));
    }
    for (uint sb = tid; sb < n_sb; sb += 256u) {
        dst_d[sb] = *reinterpret_cast<device const half*>(src_row + ulong(sb) * 210ul + 208ul);
    }
}

#ifdef POLY_DENSE_A10_MPP

static inline float a10_rdh(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

static inline float4 a10_nib4(uint v, int hi) {
    const uint s = hi ? (v >> 4) : v;
    return float4(as_type<uchar4>(s & 0x0F0F0F0Fu));
}

static inline void a10_scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        d = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// COOP_K4 paired 8-weight decoders: decodes k..k+3 -> a and k+16..k+19 -> b (k % 32 < 16, 4-aligned).
// FMT: 0 = Q8_0, 1 = Q6_K, 2 = Q4_K, 3 = Q5_K, 4 = Planar Q6_K (16B-aligned per-row SoA), 5 = BF16, 6 = TileQ8_0_K8.
template <int FMT> struct DenseA10DecodeW8;

template <>
struct DenseA10DecodeW8<0> {
    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        device const uchar* bl = wrow + ulong(k >> 5) * 34ul;
        const half d = *reinterpret_cast<device const half*>(bl);
        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl + 2 + (k & 15));
        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
        a = half4(as_type<char4>(va)) * d;
        b = half4(as_type<char4>(vb)) * d;
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<1> {
    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        device const uchar* bl = wrow + ulong(k >> 8) * 210ul;
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uchar* ql = bl + 64 * n + l + ((qd & 1) ? 32 : 0);
        device const uchar* qh = bl + 128 + 32 * n + l;
        const float d = a10_rdh(bl + 208);
        device const char* sc = reinterpret_cast<device const char*>(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = a10_rd32(ql), lb = a10_rd32(ql + 16);
        const uint ha = a10_rd32(qh), hb = a10_rd32(qh + 16);
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<2> {
    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        device const uchar* bl = wrow + ulong(k >> 8) * 144ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        a10_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = a10_rdh(bl) * s, m1 = a10_rdh(bl + 2) * mm;
        device const uint* q = reinterpret_cast<device const uint*>(bl + 16 + 32 * c + l);
        a = half4(d1 * a10_nib4(q[0], hi) - m1);
        b = half4(d1 * a10_nib4(q[4], hi) - m1);
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<3> {
    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        device const uchar* bl = wrow + ulong(k >> 8) * 176ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        a10_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = a10_rdh(bl) * s, m1 = a10_rdh(bl + 2) * mm;
        device const uint* qh = reinterpret_cast<device const uint*>(bl + 16 + l);
        device const uint* ql = reinterpret_cast<device const uint*>(bl + 48 + 32 * c + l);
        const uint sh = uint(2 * c + hi);
        const float4 ha = float4(as_type<uchar4>((qh[0] >> sh) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((qh[4] >> sh) & 0x01010101u)) * 16.0f;
        a = half4(d1 * (a10_nib4(ql[0], hi) + ha) - m1);
        b = half4(d1 * (a10_nib4(ql[4], hi) + hb) - m1);
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<4> {
    static inline void run_row(device const uchar* wrow, int ni, int k,
                               thread half4& a, thread half4& b) {
        const ulong n_sb = ulong(ni >> 8);
        const ulong sb = ulong(k >> 8);
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uint* ql = reinterpret_cast<device const uint*>(
            wrow + sb * 128ul + ulong(64 * n + l + ((qd & 1) ? 32 : 0)));
        device const uint* qh = reinterpret_cast<device const uint*>(
            wrow + n_sb * 128ul + sb * 64ul + ulong(32 * n + l));
        const float d = float(*reinterpret_cast<device const half*>(wrow + n_sb * 208ul + sb * 2ul));
        device const char* sc = reinterpret_cast<device const char*>(wrow + n_sb * 192ul + sb * 16ul + ulong(8 * n));
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = ql[0], lb = ql[4];
        const uint ha = qh[0], hb = qh[4];
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                       | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int ni, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, ni, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<5> {
    static inline ushort4 rd_bf16x4(device const uchar* p, int k) {
        if ((k & 3) == 0) {
            return *reinterpret_cast<device const ushort4*>(p);
        }
        device const ushort* s = reinterpret_cast<device const ushort*>(p);
        return ushort4(s[0], s[1], s[2], s[3]);
    }

    static inline half4 bf16x4_to_half_preserve_nan(ushort4 u) {
        const float4 f = as_type<float4>(uint4(u) << 16u);
        const bool4 is_nan = ((uint4(u) & 0x7FFFu) > 0x7F80u);
        return half4(select(clamp(f, -65504.0f, 65504.0f), f, is_nan));
    }

    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        const ushort4 ua = rd_bf16x4(wrow + ulong(k) * 2ul, k);
        const ushort4 ub = rd_bf16x4(wrow + ulong(k + 16) * 2ul, k + 16);
        a = bf16x4_to_half_preserve_nan(ua);
        b = bf16x4_to_half_preserve_nan(ub);
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

template <>
struct DenseA10DecodeW8<6> {
    static inline void run_row(device const uchar* wrow, int k,
                               thread half4& a, thread half4& b) {
        const int sb = k >> 8;
        const uint blk = uint(k >> 5) & 7u;
        const uint p = blk >> 1u;
        const uint odd = blk & 1u;
        const uint q = uint(k & 15) >> 2u;
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
        const uint4 u = tile[4u * p + q];
        const half d = reinterpret_cast<device const half*>(tile + 16)[blk];
        a = half4(as_type<char4>(odd ? u.z : u.x)) * d;
        b = half4(as_type<char4>(odd ? u.w : u.y)) * d;
    }

    static inline void run(device const uchar* w_base, ulong row_bytes, int /*ni*/, int n_col, int k,
                           thread half4& a, thread half4& b) {
        run_row(w_base + ulong(n_col) * row_bytes, k, a, b);
    }
};

// Intra-TG + optional Single-Dispatch Atomic Cross-TG Split-K COOP_K4 matmul2d<16, TN, 32>:
// zero TGSM and zero barriers inside the K-loop, hoisted cooperative-tensor decoding for TN == 16,
// single threadgroup_barrier + coalesced reduction in the epilogue.
template <int FMT, int TN, int K_SG, bool SINGLE_SK, bool HOIST_TN32 = false>
kernel void poly_a10_ksg_coop(constant DenseA10Args& a [[buffer(0)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    constexpr int BLK_ALIGN = (FMT == 0 || FMT == 5 || FMT == 6) ? 32 : 256;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int m_tile = int(tg.z);
    const int r0 = m_tile * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni / BLK_ALIGN;
    const int k_start = ((split_id * n_blks) / total_splits) * BLK_ALIGN;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * BLK_ALIGN;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;
    if constexpr (TN == 16) {
        if (half_cap == 8) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + ix0[1], l0 = ix0[0];
            const int ncol1 = n0 + ix1[1], l1 = ix1[0];
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;

            if constexpr (FMT == 0) {
                device const uchar* bl0 = wrow0 + ulong(k_start >> 5) * 34ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 5) * 34ul;
                const ulong qoff0 = ulong(2 + (l0 & 15));
                const ulong qoff1 = ulong(2 + (l1 & 15));
                for (int k0 = k_start; k0 < k_end; k0 += TK) {
                    half4 w0a = half4(0.0h), w0b = half4(0.0h);
                    half4 w1a = half4(0.0h), w1b = half4(0.0h);
                    if (v0) {
                        const half d = *reinterpret_cast<device const half*>(bl0);
                        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl0 + qoff0);
                        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                        w0a = half4(as_type<char4>(va)) * d;
                        w0b = half4(as_type<char4>(vb)) * d;
                    }
                    if (v1) {
                        const half d = *reinterpret_cast<device const half*>(bl1);
                        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl1 + qoff1);
                        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                        w1a = half4(as_type<char4>(va)) * d;
                        w1b = half4(as_type<char4>(vb)) * d;
                    }
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA = tX.slice(k0, 0);
                    op.run(mA, rw, acc);
                    bl0 += 34ul;
                    bl1 += 34ul;
                }
            } else if constexpr (FMT == 1) {
                device const uchar* bl0 = wrow0 + ulong(k_start >> 8) * 210ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 8) * 210ul;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    const float d0 = v0 ? a10_rdh(bl0 + 208) : 0.0f;
                    const float d1 = v1 ? a10_rdh(bl1 + 208) : 0.0f;
#pragma clang loop unroll(full)
                    for (int n = 0; n < 2; ++n) {
                        uint l0a0 = 0u, l0b0 = 0u, l0a1 = 0u, l0b1 = 0u, h0a = 0u, h0b = 0u;
                        char4 s0_lo = char4(0), s0_hi = char4(0);
                        if (v0) {
                            device const uchar* ql = bl0 + 64 * n + l0;
                            device const uchar* qh = bl0 + 128 + 32 * n + l0;
                            l0a0 = a10_rd32(ql);      l0b0 = a10_rd32(ql + 16);
                            l0a1 = a10_rd32(ql + 32); l0b1 = a10_rd32(ql + 48);
                            h0a  = a10_rd32(qh);      h0b  = a10_rd32(qh + 16);
                            s0_lo = as_type<char4>(a10_rd32(bl0 + 192 + 8 * n));
                            s0_hi = as_type<char4>(a10_rd32(bl0 + 196 + 8 * n));
                        }
                        uint l1a0 = 0u, l1b0 = 0u, l1a1 = 0u, l1b1 = 0u, h1a = 0u, h1b = 0u;
                        char4 s1_lo = char4(0), s1_hi = char4(0);
                        if (v1) {
                            device const uchar* ql = bl1 + 64 * n + l1;
                            device const uchar* qh = bl1 + 128 + 32 * n + l1;
                            l1a0 = a10_rd32(ql);      l1b0 = a10_rd32(ql + 16);
                            l1a1 = a10_rd32(ql + 32); l1b1 = a10_rd32(ql + 48);
                            h1a  = a10_rd32(qh);      h1b  = a10_rd32(qh + 16);
                            s1_lo = as_type<char4>(a10_rd32(bl1 + 192 + 8 * n));
                            s1_hi = as_type<char4>(a10_rd32(bl1 + 196 + 8 * n));
                        }
#pragma clang loop unroll(full)
                        for (int qd = 0; qd < 4; ++qd) {
                            const uint sl = (qd >> 1) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            half4 w0a = half4(0.0h), w0b = half4(0.0h);
                            half4 w1a = half4(0.0h), w1b = half4(0.0h);
                            if (v0) {
                                const uint la = (qd & 1) ? l0a1 : l0a0;
                                const uint lb = (qd & 1) ? l0b1 : l0b0;
                                const char sca = (qd == 0) ? s0_lo.x : ((qd == 1) ? s0_lo.z : ((qd == 2) ? s0_hi.x : s0_hi.z));
                                const char scb = (qd == 0) ? s0_lo.y : ((qd == 1) ? s0_lo.w : ((qd == 2) ? s0_hi.y : s0_hi.w));
                                const float dsa = d0 * float(sca), dsb = d0 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0b >> shh) & 0x03030303u)) << 4);
                                w0a = half4(dsa * (float4(qa) - 32.0f));
                                w0b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            if (v1) {
                                const uint la = (qd & 1) ? l1a1 : l1a0;
                                const uint lb = (qd & 1) ? l1b1 : l1b0;
                                const char sca = (qd == 0) ? s1_lo.x : ((qd == 1) ? s1_lo.z : ((qd == 2) ? s1_hi.x : s1_hi.z));
                                const char scb = (qd == 0) ? s1_lo.y : ((qd == 1) ? s1_lo.w : ((qd == 2) ? s1_hi.y : s1_hi.w));
                                const float dsa = d1 * float(sca), dsb = d1 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1b >> shh) & 0x03030303u)) << 4);
                                w1a = half4(dsa * (float4(qa) - 32.0f));
                                w1b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                            const int k0 = k_sb + (4 * n + qd) * TK;
                            auto mA = tX.slice(k0, 0);
                            op.run(mA, rw, acc);
                        }
                    }
                    bl0 += 210ul;
                    bl1 += 210ul;
                }
            } else if constexpr (FMT == 4) {
                const ulong n_sb = ulong(a.ni >> 8);
                const ulong sb0 = ulong(k_start >> 8);
                device const uchar* ql_p0 = wrow0 + sb0 * 128ul + ulong(l0);
                device const uchar* ql_p1 = wrow1 + sb0 * 128ul + ulong(l1);
                device const uchar* qh_p0 = wrow0 + n_sb * 128ul + sb0 * 64ul + ulong(l0);
                device const uchar* qh_p1 = wrow1 + n_sb * 128ul + sb0 * 64ul + ulong(l1);
                device const uint2* sc_p0 = reinterpret_cast<device const uint2*>(wrow0 + n_sb * 192ul + sb0 * 16ul);
                device const uint2* sc_p1 = reinterpret_cast<device const uint2*>(wrow1 + n_sb * 192ul + sb0 * 16ul);
                device const half*  d_p0  = reinterpret_cast<device const half*>(wrow0 + n_sb * 208ul) + sb0;
                device const half*  d_p1  = reinterpret_cast<device const half*>(wrow1 + n_sb * 208ul) + sb0;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    const float d0 = v0 ? float(*d_p0) : 0.0f;
                    const float d1 = v1 ? float(*d_p1) : 0.0f;
#pragma clang loop unroll(full)
                    for (int n = 0; n < 2; ++n) {
                        uint l0a0 = 0u, l0b0 = 0u, l0a1 = 0u, l0b1 = 0u, h0a = 0u, h0b = 0u;
                        char4 s0_lo = char4(0), s0_hi = char4(0);
                        if (v0) {
                            device const uint* ql = reinterpret_cast<device const uint*>(ql_p0 + ulong(64 * n));
                            device const uint* qh = reinterpret_cast<device const uint*>(qh_p0 + ulong(32 * n));
                            l0a0 = ql[0]; l0b0 = ql[4];
                            l0a1 = ql[8]; l0b1 = ql[12];
                            h0a  = qh[0]; h0b  = qh[4];
                            const uint2 sc2 = sc_p0[n];
                            s0_lo = as_type<char4>(sc2.x);
                            s0_hi = as_type<char4>(sc2.y);
                        }
                        uint l1a0 = 0u, l1b0 = 0u, l1a1 = 0u, l1b1 = 0u, h1a = 0u, h1b = 0u;
                        char4 s1_lo = char4(0), s1_hi = char4(0);
                        if (v1) {
                            device const uint* ql = reinterpret_cast<device const uint*>(ql_p1 + ulong(64 * n));
                            device const uint* qh = reinterpret_cast<device const uint*>(qh_p1 + ulong(32 * n));
                            l1a0 = ql[0]; l1b0 = ql[4];
                            l1a1 = ql[8]; l1b1 = ql[12];
                            h1a  = qh[0]; h1b  = qh[4];
                            const uint2 sc2 = sc_p1[n];
                            s1_lo = as_type<char4>(sc2.x);
                            s1_hi = as_type<char4>(sc2.y);
                        }
#pragma clang loop unroll(full)
                        for (int qd = 0; qd < 4; ++qd) {
                            const uint sl = (qd >> 1) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            half4 w0a = half4(0.0h), w0b = half4(0.0h);
                            half4 w1a = half4(0.0h), w1b = half4(0.0h);
                            if (v0) {
                                const uint la = (qd & 1) ? l0a1 : l0a0;
                                const uint lb = (qd & 1) ? l0b1 : l0b0;
                                const char sca = (qd == 0) ? s0_lo.x : ((qd == 1) ? s0_lo.z : ((qd == 2) ? s0_hi.x : s0_hi.z));
                                const char scb = (qd == 0) ? s0_lo.y : ((qd == 1) ? s0_lo.w : ((qd == 2) ? s0_hi.y : s0_hi.w));
                                const float dsa = d0 * float(sca), dsb = d0 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0b >> shh) & 0x03030303u)) << 4);
                                w0a = half4(dsa * (float4(qa) - 32.0f));
                                w0b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            if (v1) {
                                const uint la = (qd & 1) ? l1a1 : l1a0;
                                const uint lb = (qd & 1) ? l1b1 : l1b0;
                                const char sca = (qd == 0) ? s1_lo.x : ((qd == 1) ? s1_lo.z : ((qd == 2) ? s1_hi.x : s1_hi.z));
                                const char scb = (qd == 0) ? s1_lo.y : ((qd == 1) ? s1_lo.w : ((qd == 2) ? s1_hi.y : s1_hi.w));
                                const float dsa = d1 * float(sca), dsb = d1 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1b >> shh) & 0x03030303u)) << 4);
                                w1a = half4(dsa * (float4(qa) - 32.0f));
                                w1b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                            const int k0 = k_sb + (4 * n + qd) * TK;
                            auto mA = tX.slice(k0, 0);
                            op.run(mA, rw, acc);
                        }
                    }
                    ql_p0 += 128ul; ql_p1 += 128ul;
                    qh_p0 += 64ul;  qh_p1 += 64ul;
                    sc_p0 += 2;     sc_p1 += 2;
                    ++d_p0;         ++d_p1;
                }
            } else if constexpr (FMT == 6) {
                if (((k_start | k_end) & 255) == 0) {
                    const uint q0 = uint(l0) >> 2u;
                    const uint q1 = uint(l1) >> 2u;
                    const int sb_start = k_start >> 8;
                    const int sb_end = k_end >> 8;
#define DA10_K8_COOP_PAIR(SB, P, D0A, D0B, D1A, D1B) \
                    { \
                        const uint4 u0 = v0 ? t0[4u * (P) + q0] : uint4(0u); \
                        const uint4 u1 = v1 ? t1[4u * (P) + q1] : uint4(0u); \
                        { \
                            const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                            const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                            const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                            const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                            auto mA = tX.slice(((SB) << 8) + ((2 * (P)) << 5), 0); \
                            op.run(mA, rw, acc); \
                        } \
                        { \
                            const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                            const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                            const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                            const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                            auto mA = tX.slice(((SB) << 8) + ((2 * (P) + 1) << 5), 0); \
                            op.run(mA, rw, acc); \
                        } \
                    }
                    for (int sb = sb_start; sb < sb_end; ++sb) {
                        device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                        device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                        half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h);
                        half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h);
                        if (v0) {
                            device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                            d0_lo = dp0[0]; d0_hi = dp0[1];
                        }
                        if (v1) {
                            device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                            d1_lo = dp1[0]; d1_hi = dp1[1];
                        }
                        DA10_K8_COOP_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                        DA10_K8_COOP_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                        DA10_K8_COOP_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                        DA10_K8_COOP_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                    }
#undef DA10_K8_COOP_PAIR
                } else {
                    for (int k0 = k_start; k0 < k_end; k0 += TK) {
                        half4 w0a = half4(0.0h), w0b = half4(0.0h);
                        half4 w1a = half4(0.0h), w1b = half4(0.0h);
                        if (v0) DenseA10DecodeW8<6>::run_row(wrow0, k0 + l0, w0a, w0b);
                        if (v1) DenseA10DecodeW8<6>::run_row(wrow1, k0 + l1, w1a, w1b);
                        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                        auto mA = tX.slice(k0, 0);
                        op.run(mA, rw, acc);
                    }
                }
            } else {
                for (int k0 = k_start; k0 < k_end; k0 += TK) {
                    half4 w0a = half4(0.0h), w0b = half4(0.0h);
                    half4 w1a = half4(0.0h), w1b = half4(0.0h);
                    if (v0) DenseA10DecodeW8<FMT>::run_row(wrow0, k0 + l0, w0a, w0b);
                    if (v1) DenseA10DecodeW8<FMT>::run_row(wrow1, k0 + l1, w1a, w1b);
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA = tX.slice(k0, 0);
                    op.run(mA, rw, acc);
                }
            }
        }
    } else if constexpr (TN == 32 && FMT == 0 && HOIST_TN32) {
        bool layout_ok = (half_cap == 16);
        if (layout_ok) {
#pragma clang loop unroll(full)
            for (uint16_t c = 0; c < 16; c += 4) {
                const auto ix_lo = rw.get_multidimensional_index(c);
                const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + 16));
                if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                    ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                    layout_ok = false;
                }
#pragma clang loop unroll(full)
                for (uint16_t d = 1; d < 4; ++d) {
                    const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                    const auto id_hi = rw.get_multidimensional_index(uint16_t(c + 16 + d));
                    if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                        id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                        layout_ok = false;
                    }
                }
            }
        }
        if (simd_all(layout_ok)) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
            const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
            const int ncol0 = n0 + int(ix0[1]);
            const int ncol1 = n0 + int(ix1[1]);
            const int ncol2 = n0 + int(ix2[1]);
            const int ncol3 = n0 + int(ix3[1]);
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const bool v2 = (ncol2 < cur_no);
            const bool v3 = (ncol3 < cur_no);
            const ulong k_off = ulong(k_start >> 5) * 34ul;
            device const uchar* bl0 = (v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl1 = (v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl2 = (v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl3 = (v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base) + k_off;
            const ulong qoff0 = ulong(2 + (int(ix0[0]) & 15));
            const ulong qoff1 = ulong(2 + (int(ix1[0]) & 15));
            const ulong qoff2 = ulong(2 + (int(ix2[0]) & 15));
            const ulong qoff3 = ulong(2 + (int(ix3[0]) & 15));
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 wa = half4(0.0h), wb = half4(0.0h);
                if (v0) {
                    const half d = *reinterpret_cast<device const half*>(bl0);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl0 + qoff0);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[0]  = wa.x; rw[1]  = wa.y; rw[2]  = wa.z; rw[3]  = wa.w;
                rw[16] = wb.x; rw[17] = wb.y; rw[18] = wb.z; rw[19] = wb.w;
                bl0 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v1) {
                    const half d = *reinterpret_cast<device const half*>(bl1);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl1 + qoff1);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[4]  = wa.x; rw[5]  = wa.y; rw[6]  = wa.z; rw[7]  = wa.w;
                rw[20] = wb.x; rw[21] = wb.y; rw[22] = wb.z; rw[23] = wb.w;
                bl1 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v2) {
                    const half d = *reinterpret_cast<device const half*>(bl2);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl2 + qoff2);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[8]  = wa.x; rw[9]  = wa.y; rw[10] = wa.z; rw[11] = wa.w;
                rw[24] = wb.x; rw[25] = wb.y; rw[26] = wb.z; rw[27] = wb.w;
                bl2 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v3) {
                    const half d = *reinterpret_cast<device const half*>(bl3);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl3 + qoff3);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[12] = wa.x; rw[13] = wa.y; rw[14] = wa.z; rw[15] = wa.w;
                rw[28] = wb.x; rw[29] = wb.y; rw[30] = wb.z; rw[31] = wb.w;
                bl3 += 34ul;

                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
            }
        }
    } else if constexpr (TN == 32 && FMT == 6) {
        if (((k_start | k_end) & 255) == 0) {
            bool layout_ok = (half_cap == 16);
            if (layout_ok) {
#pragma clang loop unroll(full)
                for (uint16_t c = 0; c < 16; c += 4) {
                    const auto ix_lo = rw.get_multidimensional_index(c);
                    const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + 16));
                    if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                        ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                        layout_ok = false;
                    }
#pragma clang loop unroll(full)
                    for (uint16_t d = 1; d < 4; ++d) {
                        const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                        const auto id_hi = rw.get_multidimensional_index(uint16_t(c + 16 + d));
                        if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                            id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                            layout_ok = false;
                        }
                    }
                }
            }
            if (simd_all(layout_ok)) {
                ran_hoisted = true;
                const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
                const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
                const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
                const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
                const int ncol0 = n0 + int(ix0[1]);
                const int ncol1 = n0 + int(ix1[1]);
                const int ncol2 = n0 + int(ix2[1]);
                const int ncol3 = n0 + int(ix3[1]);
                const bool v0 = (ncol0 < cur_no);
                const bool v1 = (ncol1 < cur_no);
                const bool v2 = (ncol2 < cur_no);
                const bool v3 = (ncol3 < cur_no);
                const uint q0 = uint(ix0[0]) >> 2u;
                const uint q1 = uint(ix1[0]) >> 2u;
                const uint q2 = uint(ix2[0]) >> 2u;
                const uint q3 = uint(ix3[0]) >> 2u;
                device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
                device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
                device const uchar* wrow2 = v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base;
                device const uchar* wrow3 = v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base;
                device const uchar* bl0 = wrow0 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl2 = wrow2 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl3 = wrow3 + ulong(k_start >> 8) * 272ul;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    device const uint4* t0 = reinterpret_cast<device const uint4*>(bl0);
                    device const uint4* t1 = reinterpret_cast<device const uint4*>(bl1);
                    device const uint4* t2 = reinterpret_cast<device const uint4*>(bl2);
                    device const uint4* t3 = reinterpret_cast<device const uint4*>(bl3);
#pragma clang loop unroll(disable)
                    for (int p = 0; p < 4; ++p) {
                        const half2 d0 = v0 ? reinterpret_cast<device const half2*>(t0 + 16)[p] : half2(0.0h);
                        const half2 d1 = v1 ? reinterpret_cast<device const half2*>(t1 + 16)[p] : half2(0.0h);
                        const half2 d2 = v2 ? reinterpret_cast<device const half2*>(t2 + 16)[p] : half2(0.0h);
                        const half2 d3 = v3 ? reinterpret_cast<device const half2*>(t3 + 16)[p] : half2(0.0h);
                        const uint4 u0 = v0 ? t0[4u * uint(p) + q0] : uint4(0u);
                        const uint4 u1 = v1 ? t1[4u * uint(p) + q1] : uint4(0u);
                        const uint4 u2 = v2 ? t2[4u * uint(p) + q2] : uint4(0u);
                        const uint4 u3 = v3 ? t3[4u * uint(p) + q3] : uint4(0u);
#define DA10_K8_TN32_STORE_HALF(OFF, UX, UY, D) \
                        { \
                            const half4 wa = half4(as_type<char4>((UX))) * (D); \
                            const half4 wb = half4(as_type<char4>((UY))) * (D); \
                            rw[(OFF)]      = wa.x; rw[(OFF) + 1]  = wa.y; rw[(OFF) + 2]  = wa.z; rw[(OFF) + 3]  = wa.w; \
                            rw[(OFF) + 16] = wb.x; rw[(OFF) + 17] = wb.y; rw[(OFF) + 18] = wb.z; rw[(OFF) + 19] = wb.w; \
                        }
                        DA10_K8_TN32_STORE_HALF(0,  u0.x, u0.y, d0.x)
                        DA10_K8_TN32_STORE_HALF(4,  u1.x, u1.y, d1.x)
                        DA10_K8_TN32_STORE_HALF(8,  u2.x, u2.y, d2.x)
                        DA10_K8_TN32_STORE_HALF(12, u3.x, u3.y, d3.x)
                        {
                            auto mA = tX.slice(k_sb + ((2 * p) << 5), 0);
                            op.run(mA, rw, acc);
                        }
                        DA10_K8_TN32_STORE_HALF(0,  u0.z, u0.w, d0.y)
                        DA10_K8_TN32_STORE_HALF(4,  u1.z, u1.w, d1.y)
                        DA10_K8_TN32_STORE_HALF(8,  u2.z, u2.w, d2.y)
                        DA10_K8_TN32_STORE_HALF(12, u3.z, u3.w, d3.y)
                        {
                            auto mA = tX.slice(k_sb + ((2 * p + 1) << 5), 0);
                            op.run(mA, rw, acc);
                        }
#undef DA10_K8_TN32_STORE_HALF
                    }
                    bl0 += 272ul;
                    bl1 += 272ul;
                    bl2 += 272ul;
                    bl3 += 272ul;
                }
            }
        }
    }
    if (!ran_hoisted) {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) DenseA10DecodeW8<FMT>::run(w_base, a.row_bytes, a.ni, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        const uint sk_tile_idx = tg.z * a.tile_off[a.count] + tg.x;
        const ulong tile_base = ulong(sk_tile_idx) * ulong(a.sk) * ulong(TM * TN);
        coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(TM * TN);

        for (int it = tid; it < tot_el; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const uint arr_idx = sk_tile_idx * a.arrive_stride;
        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[arr_idx], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[arr_idx], 0u, memory_order_relaxed);
        }
    }
}

// Register-level weight-reuse TM=32 variant for 17 <= rows <= 32 (grid.z == 1, 0 extra TGSM):
// loads each weight tile `rw` ONCE and runs two matmul2d<16, TN, 32> ops (rows 0..15 and rows 16..rows-1),
// reusing `red` sequentially for both 16-row tiles. Hoists Q6_K superblock d, sc, ql, and qh loads out of
// the 8-step TK=32 inner loop.
template <int FMT, int TN, int K_SG, bool SINGLE_SK, bool HOIST_TN32 = false>
kernel void poly_a10_ksg_coop_tm32(constant DenseA10Args& a [[buffer(0)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;
    constexpr int BLK_ALIGN = (FMT == 0 || FMT == 5 || FMT == 6) ? 32 : 256;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int tile_rows0 = min(TM, a.rows);
    const int tile_rows1 = min(TM, a.rows - TM);
    if (tile_rows0 <= 0 || tile_rows1 <= 0) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni / BLK_ALIGN;
    const int k_start = ((split_id * n_blks) / total_splits) * BLK_ALIGN;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * BLK_ALIGN;

    device const uchar* w_base = static_cast<device const uchar*>(a.w[j]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        static_cast<device half*>(a.x_h),
        dextents<int32_t, 2>(a.ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        static_cast<device half*>(a.x_h) + ulong(TM) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, tile_rows1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;
    if constexpr (TN == 16) {
        if (half_cap == 8) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + ix0[1], l0 = ix0[0];
            const int ncol1 = n0 + ix1[1], l1 = ix1[0];
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
            device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;

            if constexpr (FMT == 0) {
                device const uchar* bl0 = wrow0 + ulong(k_start >> 5) * 34ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 5) * 34ul;
                const ulong qoff0 = ulong(2 + (l0 & 15));
                const ulong qoff1 = ulong(2 + (l1 & 15));
                for (int k0 = k_start; k0 < k_end; k0 += TK) {
                    half4 w0a = half4(0.0h), w0b = half4(0.0h);
                    half4 w1a = half4(0.0h), w1b = half4(0.0h);
                    if (v0) {
                        const half d = *reinterpret_cast<device const half*>(bl0);
                        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl0 + qoff0);
                        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                        w0a = half4(as_type<char4>(va)) * d;
                        w0b = half4(as_type<char4>(vb)) * d;
                    }
                    if (v1) {
                        const half d = *reinterpret_cast<device const half*>(bl1);
                        device const ushort* q2 = reinterpret_cast<device const ushort*>(bl1 + qoff1);
                        const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                        const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                        w1a = half4(as_type<char4>(va)) * d;
                        w1b = half4(as_type<char4>(vb)) * d;
                    }
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA0 = tX0.slice(k0, 0);
                    auto mA1 = tX1.slice(k0, 0);
                    op.run(mA0, rw, acc0);
                    op.run(mA1, rw, acc1);
                    bl0 += 34ul;
                    bl1 += 34ul;
                }
            } else if constexpr (FMT == 1) {
                device const uchar* bl0 = wrow0 + ulong(k_start >> 8) * 210ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 8) * 210ul;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    const float d0 = v0 ? a10_rdh(bl0 + 208) : 0.0f;
                    const float d1 = v1 ? a10_rdh(bl1 + 208) : 0.0f;
#pragma clang loop unroll(full)
                    for (int n = 0; n < 2; ++n) {
                        uint l0a0 = 0u, l0b0 = 0u, l0a1 = 0u, l0b1 = 0u, h0a = 0u, h0b = 0u;
                        char4 s0_lo = char4(0), s0_hi = char4(0);
                        if (v0) {
                            device const uchar* ql = bl0 + 64 * n + l0;
                            device const uchar* qh = bl0 + 128 + 32 * n + l0;
                            l0a0 = a10_rd32(ql);      l0b0 = a10_rd32(ql + 16);
                            l0a1 = a10_rd32(ql + 32); l0b1 = a10_rd32(ql + 48);
                            h0a  = a10_rd32(qh);      h0b  = a10_rd32(qh + 16);
                            s0_lo = as_type<char4>(a10_rd32(bl0 + 192 + 8 * n));
                            s0_hi = as_type<char4>(a10_rd32(bl0 + 196 + 8 * n));
                        }
                        uint l1a0 = 0u, l1b0 = 0u, l1a1 = 0u, l1b1 = 0u, h1a = 0u, h1b = 0u;
                        char4 s1_lo = char4(0), s1_hi = char4(0);
                        if (v1) {
                            device const uchar* ql = bl1 + 64 * n + l1;
                            device const uchar* qh = bl1 + 128 + 32 * n + l1;
                            l1a0 = a10_rd32(ql);      l1b0 = a10_rd32(ql + 16);
                            l1a1 = a10_rd32(ql + 32); l1b1 = a10_rd32(ql + 48);
                            h1a  = a10_rd32(qh);      h1b  = a10_rd32(qh + 16);
                            s1_lo = as_type<char4>(a10_rd32(bl1 + 192 + 8 * n));
                            s1_hi = as_type<char4>(a10_rd32(bl1 + 196 + 8 * n));
                        }
#pragma clang loop unroll(full)
                        for (int qd = 0; qd < 4; ++qd) {
                            const uint sl = (qd >> 1) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            half4 w0a = half4(0.0h), w0b = half4(0.0h);
                            half4 w1a = half4(0.0h), w1b = half4(0.0h);
                            if (v0) {
                                const uint la = (qd & 1) ? l0a1 : l0a0;
                                const uint lb = (qd & 1) ? l0b1 : l0b0;
                                const char sca = (qd == 0) ? s0_lo.x : ((qd == 1) ? s0_lo.z : ((qd == 2) ? s0_hi.x : s0_hi.z));
                                const char scb = (qd == 0) ? s0_lo.y : ((qd == 1) ? s0_lo.w : ((qd == 2) ? s0_hi.y : s0_hi.w));
                                const float dsa = d0 * float(sca), dsb = d0 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0b >> shh) & 0x03030303u)) << 4);
                                w0a = half4(dsa * (float4(qa) - 32.0f));
                                w0b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            if (v1) {
                                const uint la = (qd & 1) ? l1a1 : l1a0;
                                const uint lb = (qd & 1) ? l1b1 : l1b0;
                                const char sca = (qd == 0) ? s1_lo.x : ((qd == 1) ? s1_lo.z : ((qd == 2) ? s1_hi.x : s1_hi.z));
                                const char scb = (qd == 0) ? s1_lo.y : ((qd == 1) ? s1_lo.w : ((qd == 2) ? s1_hi.y : s1_hi.w));
                                const float dsa = d1 * float(sca), dsb = d1 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1b >> shh) & 0x03030303u)) << 4);
                                w1a = half4(dsa * (float4(qa) - 32.0f));
                                w1b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                            const int k0 = k_sb + (4 * n + qd) * TK;
                            auto mA0 = tX0.slice(k0, 0);
                            auto mA1 = tX1.slice(k0, 0);
                            op.run(mA0, rw, acc0);
                            op.run(mA1, rw, acc1);
                        }
                    }
                    bl0 += 210ul;
                    bl1 += 210ul;
                }
            } else if constexpr (FMT == 4) {
                const ulong n_sb = ulong(a.ni >> 8);
                const ulong sb0 = ulong(k_start >> 8);
                device const uchar* ql_p0 = wrow0 + sb0 * 128ul + ulong(l0);
                device const uchar* ql_p1 = wrow1 + sb0 * 128ul + ulong(l1);
                device const uchar* qh_p0 = wrow0 + n_sb * 128ul + sb0 * 64ul + ulong(l0);
                device const uchar* qh_p1 = wrow1 + n_sb * 128ul + sb0 * 64ul + ulong(l1);
                device const uint2* sc_p0 = reinterpret_cast<device const uint2*>(wrow0 + n_sb * 192ul + sb0 * 16ul);
                device const uint2* sc_p1 = reinterpret_cast<device const uint2*>(wrow1 + n_sb * 192ul + sb0 * 16ul);
                device const half*  d_p0  = reinterpret_cast<device const half*>(wrow0 + n_sb * 208ul) + sb0;
                device const half*  d_p1  = reinterpret_cast<device const half*>(wrow1 + n_sb * 208ul) + sb0;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    const float d0 = v0 ? float(*d_p0) : 0.0f;
                    const float d1 = v1 ? float(*d_p1) : 0.0f;
#pragma clang loop unroll(full)
                    for (int n = 0; n < 2; ++n) {
                        uint l0a0 = 0u, l0b0 = 0u, l0a1 = 0u, l0b1 = 0u, h0a = 0u, h0b = 0u;
                        char4 s0_lo = char4(0), s0_hi = char4(0);
                        if (v0) {
                            device const uint* ql = reinterpret_cast<device const uint*>(ql_p0 + ulong(64 * n));
                            device const uint* qh = reinterpret_cast<device const uint*>(qh_p0 + ulong(32 * n));
                            l0a0 = ql[0]; l0b0 = ql[4];
                            l0a1 = ql[8]; l0b1 = ql[12];
                            h0a  = qh[0]; h0b  = qh[4];
                            const uint2 sc2 = sc_p0[n];
                            s0_lo = as_type<char4>(sc2.x);
                            s0_hi = as_type<char4>(sc2.y);
                        }
                        uint l1a0 = 0u, l1b0 = 0u, l1a1 = 0u, l1b1 = 0u, h1a = 0u, h1b = 0u;
                        char4 s1_lo = char4(0), s1_hi = char4(0);
                        if (v1) {
                            device const uint* ql = reinterpret_cast<device const uint*>(ql_p1 + ulong(64 * n));
                            device const uint* qh = reinterpret_cast<device const uint*>(qh_p1 + ulong(32 * n));
                            l1a0 = ql[0]; l1b0 = ql[4];
                            l1a1 = ql[8]; l1b1 = ql[12];
                            h1a  = qh[0]; h1b  = qh[4];
                            const uint2 sc2 = sc_p1[n];
                            s1_lo = as_type<char4>(sc2.x);
                            s1_hi = as_type<char4>(sc2.y);
                        }
#pragma clang loop unroll(full)
                        for (int qd = 0; qd < 4; ++qd) {
                            const uint sl = (qd >> 1) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            half4 w0a = half4(0.0h), w0b = half4(0.0h);
                            half4 w1a = half4(0.0h), w1b = half4(0.0h);
                            if (v0) {
                                const uint la = (qd & 1) ? l0a1 : l0a0;
                                const uint lb = (qd & 1) ? l0b1 : l0b0;
                                const char sca = (qd == 0) ? s0_lo.x : ((qd == 1) ? s0_lo.z : ((qd == 2) ? s0_hi.x : s0_hi.z));
                                const char scb = (qd == 0) ? s0_lo.y : ((qd == 1) ? s0_lo.w : ((qd == 2) ? s0_hi.y : s0_hi.w));
                                const float dsa = d0 * float(sca), dsb = d0 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h0b >> shh) & 0x03030303u)) << 4);
                                w0a = half4(dsa * (float4(qa) - 32.0f));
                                w0b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            if (v1) {
                                const uint la = (qd & 1) ? l1a1 : l1a0;
                                const uint lb = (qd & 1) ? l1b1 : l1b0;
                                const char sca = (qd == 0) ? s1_lo.x : ((qd == 1) ? s1_lo.z : ((qd == 2) ? s1_hi.x : s1_hi.z));
                                const char scb = (qd == 0) ? s1_lo.y : ((qd == 1) ? s1_lo.w : ((qd == 2) ? s1_hi.y : s1_hi.w));
                                const float dsa = d1 * float(sca), dsb = d1 * float(scb);
                                const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1a >> shh) & 0x03030303u)) << 4);
                                const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu))
                                               | (uint4(as_type<uchar4>((h1b >> shh) & 0x03030303u)) << 4);
                                w1a = half4(dsa * (float4(qa) - 32.0f));
                                w1b = half4(dsb * (float4(qb) - 32.0f));
                            }
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                            const int k0 = k_sb + (4 * n + qd) * TK;
                            auto mA0 = tX0.slice(k0, 0);
                            auto mA1 = tX1.slice(k0, 0);
                            op.run(mA0, rw, acc0);
                            op.run(mA1, rw, acc1);
                        }
                    }
                    ql_p0 += 128ul; ql_p1 += 128ul;
                    qh_p0 += 64ul;  qh_p1 += 64ul;
                    sc_p0 += 2;     sc_p1 += 2;
                    ++d_p0;         ++d_p1;
                }
            } else if constexpr (FMT == 6) {
                if (((k_start | k_end) & 255) == 0) {
                    const uint q0 = uint(l0) >> 2u;
                    const uint q1 = uint(l1) >> 2u;
                    const int sb_start = k_start >> 8;
                    const int sb_end = k_end >> 8;
#define DA10_TM32_K8_COOP_PAIR(SB, P, D0A, D0B, D1A, D1B) \
                    { \
                        const uint4 u0 = v0 ? t0[4u * (P) + q0] : uint4(0u); \
                        const uint4 u1 = v1 ? t1[4u * (P) + q1] : uint4(0u); \
                        { \
                            const half4 w0a = half4(as_type<char4>(u0.x)) * (D0A); \
                            const half4 w0b = half4(as_type<char4>(u0.y)) * (D0A); \
                            const half4 w1a = half4(as_type<char4>(u1.x)) * (D1A); \
                            const half4 w1b = half4(as_type<char4>(u1.y)) * (D1A); \
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                            const int k0 = ((SB) << 8) + ((2 * (P)) << 5); \
                            auto mA0 = tX0.slice(k0, 0); \
                            auto mA1 = tX1.slice(k0, 0); \
                            op.run(mA0, rw, acc0); \
                            op.run(mA1, rw, acc1); \
                        } \
                        { \
                            const half4 w0a = half4(as_type<char4>(u0.z)) * (D0B); \
                            const half4 w0b = half4(as_type<char4>(u0.w)) * (D0B); \
                            const half4 w1a = half4(as_type<char4>(u1.z)) * (D1B); \
                            const half4 w1b = half4(as_type<char4>(u1.w)) * (D1B); \
                            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
                            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
                            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
                            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
                            const int k0 = ((SB) << 8) + ((2 * (P) + 1) << 5); \
                            auto mA0 = tX0.slice(k0, 0); \
                            auto mA1 = tX1.slice(k0, 0); \
                            op.run(mA0, rw, acc0); \
                            op.run(mA1, rw, acc1); \
                        } \
                    }
                    for (int sb = sb_start; sb < sb_end; ++sb) {
                        device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0 + ulong(sb) * 272ul);
                        device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1 + ulong(sb) * 272ul);
                        half4 d0_lo = half4(0.0h), d0_hi = half4(0.0h);
                        half4 d1_lo = half4(0.0h), d1_hi = half4(0.0h);
                        if (v0) {
                            device const half4* dp0 = reinterpret_cast<device const half4*>(t0 + 16);
                            d0_lo = dp0[0]; d0_hi = dp0[1];
                        }
                        if (v1) {
                            device const half4* dp1 = reinterpret_cast<device const half4*>(t1 + 16);
                            d1_lo = dp1[0]; d1_hi = dp1[1];
                        }
                        DA10_TM32_K8_COOP_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                        DA10_TM32_K8_COOP_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                        DA10_TM32_K8_COOP_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                        DA10_TM32_K8_COOP_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
                    }
#undef DA10_TM32_K8_COOP_PAIR
                } else {
                    for (int k0 = k_start; k0 < k_end; k0 += TK) {
                        half4 w0a = half4(0.0h), w0b = half4(0.0h);
                        half4 w1a = half4(0.0h), w1b = half4(0.0h);
                        if (v0) DenseA10DecodeW8<6>::run_row(wrow0, k0 + l0, w0a, w0b);
                        if (v1) DenseA10DecodeW8<6>::run_row(wrow1, k0 + l1, w1a, w1b);
                        rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                        rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                        rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                        rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                        auto mA0 = tX0.slice(k0, 0);
                        auto mA1 = tX1.slice(k0, 0);
                        op.run(mA0, rw, acc0);
                        op.run(mA1, rw, acc1);
                    }
                }
            } else {
                for (int k0 = k_start; k0 < k_end; k0 += TK) {
                    half4 w0a = half4(0.0h), w0b = half4(0.0h);
                    half4 w1a = half4(0.0h), w1b = half4(0.0h);
                    if (v0) DenseA10DecodeW8<FMT>::run_row(wrow0, k0 + l0, w0a, w0b);
                    if (v1) DenseA10DecodeW8<FMT>::run_row(wrow1, k0 + l1, w1a, w1b);
                    rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                    rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                    rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                    rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                    auto mA0 = tX0.slice(k0, 0);
                    auto mA1 = tX1.slice(k0, 0);
                    op.run(mA0, rw, acc0);
                    op.run(mA1, rw, acc1);
                }
            }
        }
    } else if constexpr (TN == 32 && FMT == 0 && HOIST_TN32) {
        bool layout_ok = (half_cap == 16);
        if (layout_ok) {
#pragma clang loop unroll(full)
            for (uint16_t c = 0; c < 16; c += 4) {
                const auto ix_lo = rw.get_multidimensional_index(c);
                const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + 16));
                if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                    ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                    layout_ok = false;
                }
#pragma clang loop unroll(full)
                for (uint16_t d = 1; d < 4; ++d) {
                    const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                    const auto id_hi = rw.get_multidimensional_index(uint16_t(c + 16 + d));
                    if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                        id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                        layout_ok = false;
                    }
                }
            }
        }
        if (simd_all(layout_ok)) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
            const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
            const int ncol0 = n0 + int(ix0[1]);
            const int ncol1 = n0 + int(ix1[1]);
            const int ncol2 = n0 + int(ix2[1]);
            const int ncol3 = n0 + int(ix3[1]);
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const bool v2 = (ncol2 < cur_no);
            const bool v3 = (ncol3 < cur_no);
            const ulong k_off = ulong(k_start >> 5) * 34ul;
            device const uchar* bl0 = (v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl1 = (v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl2 = (v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base) + k_off;
            device const uchar* bl3 = (v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base) + k_off;
            const ulong qoff0 = ulong(2 + (int(ix0[0]) & 15));
            const ulong qoff1 = ulong(2 + (int(ix1[0]) & 15));
            const ulong qoff2 = ulong(2 + (int(ix2[0]) & 15));
            const ulong qoff3 = ulong(2 + (int(ix3[0]) & 15));
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 wa = half4(0.0h), wb = half4(0.0h);
                if (v0) {
                    const half d = *reinterpret_cast<device const half*>(bl0);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl0 + qoff0);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[0]  = wa.x; rw[1]  = wa.y; rw[2]  = wa.z; rw[3]  = wa.w;
                rw[16] = wb.x; rw[17] = wb.y; rw[18] = wb.z; rw[19] = wb.w;
                bl0 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v1) {
                    const half d = *reinterpret_cast<device const half*>(bl1);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl1 + qoff1);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[4]  = wa.x; rw[5]  = wa.y; rw[6]  = wa.z; rw[7]  = wa.w;
                rw[20] = wb.x; rw[21] = wb.y; rw[22] = wb.z; rw[23] = wb.w;
                bl1 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v2) {
                    const half d = *reinterpret_cast<device const half*>(bl2);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl2 + qoff2);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[8]  = wa.x; rw[9]  = wa.y; rw[10] = wa.z; rw[11] = wa.w;
                rw[24] = wb.x; rw[25] = wb.y; rw[26] = wb.z; rw[27] = wb.w;
                bl2 += 34ul;

                wa = half4(0.0h); wb = half4(0.0h);
                if (v3) {
                    const half d = *reinterpret_cast<device const half*>(bl3);
                    device const ushort* q2 = reinterpret_cast<device const ushort*>(bl3 + qoff3);
                    const uint va = uint(q2[0]) | (uint(q2[1]) << 16);
                    const uint vb = uint(q2[8]) | (uint(q2[9]) << 16);
                    wa = half4(as_type<char4>(va)) * d;
                    wb = half4(as_type<char4>(vb)) * d;
                }
                rw[12] = wa.x; rw[13] = wa.y; rw[14] = wa.z; rw[15] = wa.w;
                rw[28] = wb.x; rw[29] = wb.y; rw[30] = wb.z; rw[31] = wb.w;
                bl3 += 34ul;

                auto mA0 = tX0.slice(k0, 0);
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA0, rw, acc0);
                op.run(mA1, rw, acc1);
            }
        }
    } else if constexpr (TN == 32 && FMT == 6) {
        if (((k_start | k_end) & 255) == 0) {
            bool layout_ok = (half_cap == 16);
            if (layout_ok) {
#pragma clang loop unroll(full)
                for (uint16_t c = 0; c < 16; c += 4) {
                    const auto ix_lo = rw.get_multidimensional_index(c);
                    const auto ix_hi = rw.get_multidimensional_index(uint16_t(c + 16));
                    if ((ix_lo[0] & 3) != 0 || ix_lo[0] < 0 || ix_lo[0] >= 16 ||
                        ix_hi[0] != ix_lo[0] + 16 || ix_hi[1] != ix_lo[1]) {
                        layout_ok = false;
                    }
#pragma clang loop unroll(full)
                    for (uint16_t d = 1; d < 4; ++d) {
                        const auto id_lo = rw.get_multidimensional_index(uint16_t(c + d));
                        const auto id_hi = rw.get_multidimensional_index(uint16_t(c + 16 + d));
                        if (id_lo[0] != ix_lo[0] + int(d) || id_lo[1] != ix_lo[1] ||
                            id_hi[0] != ix_hi[0] + int(d) || id_hi[1] != ix_hi[1]) {
                            layout_ok = false;
                        }
                    }
                }
            }
            if (simd_all(layout_ok)) {
                ran_hoisted = true;
                const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
                const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
                const auto ix2 = rw.get_multidimensional_index(uint16_t(8));
                const auto ix3 = rw.get_multidimensional_index(uint16_t(12));
                const int ncol0 = n0 + int(ix0[1]);
                const int ncol1 = n0 + int(ix1[1]);
                const int ncol2 = n0 + int(ix2[1]);
                const int ncol3 = n0 + int(ix3[1]);
                const bool v0 = (ncol0 < cur_no);
                const bool v1 = (ncol1 < cur_no);
                const bool v2 = (ncol2 < cur_no);
                const bool v3 = (ncol3 < cur_no);
                const uint q0 = uint(ix0[0]) >> 2u;
                const uint q1 = uint(ix1[0]) >> 2u;
                const uint q2 = uint(ix2[0]) >> 2u;
                const uint q3 = uint(ix3[0]) >> 2u;
                device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
                device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;
                device const uchar* wrow2 = v2 ? (w_base + ulong(ncol2) * a.row_bytes) : w_base;
                device const uchar* wrow3 = v3 ? (w_base + ulong(ncol3) * a.row_bytes) : w_base;
                device const uchar* bl0 = wrow0 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl1 = wrow1 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl2 = wrow2 + ulong(k_start >> 8) * 272ul;
                device const uchar* bl3 = wrow3 + ulong(k_start >> 8) * 272ul;
                for (int k_sb = k_start; k_sb < k_end; k_sb += 256) {
                    device const uint4* t0 = reinterpret_cast<device const uint4*>(bl0);
                    device const uint4* t1 = reinterpret_cast<device const uint4*>(bl1);
                    device const uint4* t2 = reinterpret_cast<device const uint4*>(bl2);
                    device const uint4* t3 = reinterpret_cast<device const uint4*>(bl3);
#pragma clang loop unroll(disable)
                    for (int p = 0; p < 4; ++p) {
                        const half2 d0 = v0 ? reinterpret_cast<device const half2*>(t0 + 16)[p] : half2(0.0h);
                        const half2 d1 = v1 ? reinterpret_cast<device const half2*>(t1 + 16)[p] : half2(0.0h);
                        const half2 d2 = v2 ? reinterpret_cast<device const half2*>(t2 + 16)[p] : half2(0.0h);
                        const half2 d3 = v3 ? reinterpret_cast<device const half2*>(t3 + 16)[p] : half2(0.0h);
                        const uint4 u0 = v0 ? t0[4u * uint(p) + q0] : uint4(0u);
                        const uint4 u1 = v1 ? t1[4u * uint(p) + q1] : uint4(0u);
                        const uint4 u2 = v2 ? t2[4u * uint(p) + q2] : uint4(0u);
                        const uint4 u3 = v3 ? t3[4u * uint(p) + q3] : uint4(0u);
#define DA10_TM32_K8_TN32_STORE_HALF(OFF, UX, UY, D) \
                        { \
                            const half4 wa = half4(as_type<char4>((UX))) * (D); \
                            const half4 wb = half4(as_type<char4>((UY))) * (D); \
                            rw[(OFF)]      = wa.x; rw[(OFF) + 1]  = wa.y; rw[(OFF) + 2]  = wa.z; rw[(OFF) + 3]  = wa.w; \
                            rw[(OFF) + 16] = wb.x; rw[(OFF) + 17] = wb.y; rw[(OFF) + 18] = wb.z; rw[(OFF) + 19] = wb.w; \
                        }
                        DA10_TM32_K8_TN32_STORE_HALF(0,  u0.x, u0.y, d0.x)
                        DA10_TM32_K8_TN32_STORE_HALF(4,  u1.x, u1.y, d1.x)
                        DA10_TM32_K8_TN32_STORE_HALF(8,  u2.x, u2.y, d2.x)
                        DA10_TM32_K8_TN32_STORE_HALF(12, u3.x, u3.y, d3.x)
                        {
                            const int k0 = k_sb + ((2 * p) << 5);
                            auto mA0 = tX0.slice(k0, 0);
                            auto mA1 = tX1.slice(k0, 0);
                            op.run(mA0, rw, acc0);
                            op.run(mA1, rw, acc1);
                        }
                        DA10_TM32_K8_TN32_STORE_HALF(0,  u0.z, u0.w, d0.y)
                        DA10_TM32_K8_TN32_STORE_HALF(4,  u1.z, u1.w, d1.y)
                        DA10_TM32_K8_TN32_STORE_HALF(8,  u2.z, u2.w, d2.y)
                        DA10_TM32_K8_TN32_STORE_HALF(12, u3.z, u3.w, d3.y)
                        {
                            const int k1 = k_sb + ((2 * p + 1) << 5);
                            auto mA0 = tX0.slice(k1, 0);
                            auto mA1 = tX1.slice(k1, 0);
                            op.run(mA0, rw, acc0);
                            op.run(mA1, rw, acc1);
                        }
#undef DA10_TM32_K8_TN32_STORE_HALF
                    }
                    bl0 += 272ul;
                    bl1 += 272ul;
                    bl2 += 272ul;
                    bl3 += 272ul;
                }
            }
        }
    }
    if (!ran_hoisted) {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) DenseA10DecodeW8<FMT>::run(w_base, a.row_bytes, a.ni, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tX0.slice(k0, 0);
            auto mA1 = tX1.slice(k0, 0);
            op.run(mA0, rw, acc0);
            op.run(mA1, rw, acc1);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el0 = tile_rows0 * TN;
    const int tot_el1 = tile_rows1 * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        acc0.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el0; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        const uint sk_tile0 = tg.x;
        const uint sk_tile1 = a.tile_off[a.count] + tg.x;
        const ulong tile_base0 = ulong(sk_tile0) * ulong(a.sk) * ulong(TM * TN);
        const ulong tile_base1 = ulong(sk_tile1) * ulong(a.sk) * ulong(TM * TN);
        coherent(device) device float* p_slot0 = a.part_sk + tile_base0 + ulong(tg.y) * ulong(TM * TN);
        coherent(device) device float* p_slot1 = a.part_sk + tile_base1 + ulong(tg.y) * ulong(TM * TN);

        acc0.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el0; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            p_slot0[it] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el1; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot1[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        const uint arr_idx = sk_tile0 * a.arrive_stride;
        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[arr_idx], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el0; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = a.part_sk[tile_base0 + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += a.part_sk[tile_base0 + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base1 + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base1 + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[arr_idx], 0u, memory_order_relaxed);
        }
    }
}

#define A10_INST_D(tag, FMT, TN, KSG) \
    template [[host_name("poly_a10_ksg_coop_" #tag "_" #TN "_k" #KSG "_d")]] \
    kernel decltype(poly_a10_ksg_coop<FMT, TN, KSG, false>) poly_a10_ksg_coop<FMT, TN, KSG, false>; \
    template [[host_name("poly_a10_ksg_coop_tm32_" #tag "_" #TN "_k" #KSG "_d")]] \
    kernel decltype(poly_a10_ksg_coop_tm32<FMT, TN, KSG, false>) poly_a10_ksg_coop_tm32<FMT, TN, KSG, false>;

#define A10_INST_SK(tag, FMT, TN, KSG) \
    template [[host_name("poly_a10_ksg_coop_" #tag "_" #TN "_k" #KSG "_sk")]] \
    kernel decltype(poly_a10_ksg_coop<FMT, TN, KSG, true>) poly_a10_ksg_coop<FMT, TN, KSG, true>; \
    template [[host_name("poly_a10_ksg_coop_tm32_" #tag "_" #TN "_k" #KSG "_sk")]] \
    kernel decltype(poly_a10_ksg_coop_tm32<FMT, TN, KSG, true>) poly_a10_ksg_coop_tm32<FMT, TN, KSG, true>;

// Q8_0 (FMT=0)
A10_INST_D(q8_0, 0, 32, 4)
template [[host_name("poly_a10_ksg_coop_q8_0_32_k4_d_hoist")]]
kernel decltype(poly_a10_ksg_coop<0, 32, 4, false, true>) poly_a10_ksg_coop<0, 32, 4, false, true>;
template [[host_name("poly_a10_ksg_coop_tm32_q8_0_32_k4_d_hoist")]]
kernel decltype(poly_a10_ksg_coop_tm32<0, 32, 4, false, true>) poly_a10_ksg_coop_tm32<0, 32, 4, false, true>;
A10_INST_D(q8_0, 0, 16, 2)
A10_INST_D(q8_0, 0, 16, 4)
A10_INST_D(q8_0, 0, 16, 8)
A10_INST_SK(q8_0, 0, 16, 2)
A10_INST_SK(q8_0, 0, 16, 4)
A10_INST_SK(q8_0, 0, 16, 8)

// Q6_K (FMT=1)
A10_INST_D(q6_K, 1, 16, 2)
A10_INST_D(q6_K, 1, 16, 4)

// Q4_K (FMT=2)
A10_INST_D(q4_K, 2, 16, 2)
A10_INST_D(q4_K, 2, 16, 4)

// Q5_K (FMT=3)
A10_INST_D(q5_K, 3, 16, 2)
A10_INST_D(q5_K, 3, 16, 4)

// Planar Q6_K (FMT=4)
A10_INST_D(planar_q6_K, 4, 16, 2)
A10_INST_D(planar_q6_K, 4, 16, 4)

// BF16 (FMT=5, sk=1 only — safe inside ParallelScope alongside ws3)
template [[host_name("poly_a10_ksg_coop_bf16_16_k4_d")]]
kernel decltype(poly_a10_ksg_coop<5, 16, 4, false>) poly_a10_ksg_coop<5, 16, 4, false>;
template [[host_name("poly_a10_ksg_coop_bf16_16_k8_d")]]
kernel decltype(poly_a10_ksg_coop<5, 16, 8, false>) poly_a10_ksg_coop<5, 16, 8, false>;
template [[host_name("poly_a10_ksg_coop_bf16_32_k4_d")]]
kernel decltype(poly_a10_ksg_coop<5, 32, 4, false>) poly_a10_ksg_coop<5, 32, 4, false>;

// TileQ8_0_K8 (FMT=6)
A10_INST_D(q8_0_k8, 6, 32, 4)
A10_INST_D(q8_0_k8, 6, 16, 2)
A10_INST_D(q8_0_k8, 6, 16, 4)
A10_INST_D(q8_0_k8, 6, 16, 8)
A10_INST_SK(q8_0_k8, 6, 16, 2)
A10_INST_SK(q8_0_k8, 6, 16, 4)
A10_INST_SK(q8_0_k8, 6, 16, 8)

#undef A10_INST_D
#undef A10_INST_SK

#endif  // POLY_DENSE_A10_MPP

// =================================================================================================
// Line 25C': Pure-SIMT TileQ8_0_K8 Dense GEMM (exact ROWS preload_h, 0 TGSM for K_SG==1, fast_math)
// =================================================================================================

template <int K_SG, int ROWS>
static inline void da10_simt_k8_accum(constant DenseA10Args& a, int j, int n0,
                                      uint sg_k, ushort lane,
                                      thread float (&acc)[ROWS]) {
    const int nsb = a.ni >> 8;
    const ulong x4_stride = ulong(a.ni >> 2);
    const uint sb_l = uint(lane) >> 4u;    // 0..1
    const uint word = uint(lane) & 15u;    // 0..15
    const uint p = word >> 2u;             // 0..3
    const uint q = word & 3u;              // 0..3

    device const uchar* wrow = static_cast<device const uchar*>(a.w[j]) + ulong(n0) * a.row_bytes;
    device const half4* x4 = reinterpret_cast<device const half4*>(a.x_h);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int sb = int(sg_k) * 2 + int(sb_l); sb < nsb; sb += K_SG * 2) {
        const ulong sb_x_off = ulong(sb) * 64ul + ulong(16u * p) + ulong(q);
        half4 xa[ROWS], xb[ROWS], xc[ROWS], xd[ROWS];
#pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            device const half4* xp = x4 + ulong(r) * x4_stride + sb_x_off;
            xa[r] = xp[0];
            xb[r] = xp[4];
            xc[r] = xp[8];
            xd[r] = xp[12];
        }
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
        const uint4 u = tile[word];
        const half2 dp = reinterpret_cast<device const half2*>(tile + 16)[p];
        const float d0 = float(dp.x), d1 = float(dp.y);
        const float4 wa = float4(as_type<char4>(u.x));
        const float4 wb = float4(as_type<char4>(u.y));
        const float4 wc = float4(as_type<char4>(u.z));
        const float4 wd = float4(as_type<char4>(u.w));
#pragma clang loop unroll(full)
        for (int r = 0; r < ROWS; ++r) {
            const float s0 = dot(wa, float4(xa[r])) + dot(wb, float4(xb[r]));
            const float s1 = dot(wc, float4(xc[r])) + dot(wd, float4(xd[r]));
            acc[r] = fma(d0, s0, fma(d1, s1, acc[r]));
        }
    }
}

template <int ROWS>
kernel void poly_a10_dense_simt_k8_k1_t(constant DenseA10Args& a [[buffer(0)]],
                                        uint tg_x [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    int j = 0;
    int n0 = int(tg_x) * 4;
    if (a.count > 1) {
        for (; j + 1 < a.count && tg_x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg_x - a.tile_off[j]) * 4;
    }
    n0 += int(sg);
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    float acc[ROWS];
    da10_simt_k8_accum<1, ROWS>(a, j, n0, 0u, lane, acc);

    device float* out_base = static_cast<device float*>(a.y[j]);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) {
            out_base[ulong(r) * ulong(cur_no) + ulong(n0)] = s;
        }
    }
}

template <int ROWS>
kernel void poly_a10_dense_simt_k8_k4_t(constant DenseA10Args& a [[buffer(0)]],
                                        uint tg_x [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    int j = 0;
    int n0 = int(tg_x);
    if (a.count > 1) {
        for (; j + 1 < a.count && tg_x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg_x - a.tile_off[j]);
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    float acc[ROWS];
    da10_simt_k8_accum<4, ROWS>(a, j, n0, uint(sg), lane, acc);

    threadgroup float red[4][ROWS];
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) red[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && int(lane) < ROWS) {
        device float* out_base = static_cast<device float*>(a.y[j]);
        const float sum = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        out_base[ulong(lane) * ulong(cur_no) + ulong(n0)] = sum;
    }
}

#define DA10_INST_SIMT_K1(R) \
    template [[host_name("poly_a10_dense_simt_k8_k1_r" #R)]] \
    kernel decltype(poly_a10_dense_simt_k8_k1_t<R>) poly_a10_dense_simt_k8_k1_t<R>;

#define DA10_INST_SIMT_K4(R) \
    template [[host_name("poly_a10_dense_simt_k8_k4_r" #R)]] \
    kernel decltype(poly_a10_dense_simt_k8_k4_t<R>) poly_a10_dense_simt_k8_k4_t<R>;

DA10_INST_SIMT_K1(1)
DA10_INST_SIMT_K1(2)
DA10_INST_SIMT_K1(3)
DA10_INST_SIMT_K1(4)
DA10_INST_SIMT_K1(5)
DA10_INST_SIMT_K1(6)
DA10_INST_SIMT_K1(7)
DA10_INST_SIMT_K1(8)
DA10_INST_SIMT_K4(1)
DA10_INST_SIMT_K4(2)
DA10_INST_SIMT_K4(3)
DA10_INST_SIMT_K4(4)
DA10_INST_SIMT_K4(5)
DA10_INST_SIMT_K4(6)
DA10_INST_SIMT_K4(7)
DA10_INST_SIMT_K4(8)

#undef DA10_INST_SIMT_K1
#undef DA10_INST_SIMT_K4

#ifdef POLY_DENSE_A10_MPP

// ---- Clean-Room Apple10 LM Head Q6_K v2 (NW=4, K_SG=1, fast_math=true in poly_dense_a10_q6k_v2) ----
// Eliminates v1 bottlenecks on large-N Q6_K (e.g. 248,320 x 2048 & 106,299 x 2048):
//   1) SWAR uint bit-packing + char4(32) subtract -> half4 decode (6-7x fewer ALU ops; FP32 clamped ds
//      before half4 cast prevents NaN on extreme scales like d=600h, sc=127, q=32 even under fast_math).
//   2) K_SG=1 (0 threadgroup_barriers, 0 K-reduction TGSM): NW=4 independent SGs own 4 disjoint 16-col tiles
//      and share L1 tX.slice(k0, 0) across 64 cols/TG.
//   3) Raw Q6_K even/odd superblock pairing: 4B-aligned uint loads on even SBs (row_bytes % 4 == 0) and
//      2B-aligned packed_ushort2 loads on odd SBs; Planar Q6_K uses aligned uint + uint2 loads.
//   4) Two register-pressure variants with hoisted full_tile path (zero inner v0/v1 branches):
//      - PIPE=true  (Q6K_V2=1): 2-half-SB software pipelining (cur + nxt A10Q6Half)
//      - PIPE=false (Q6K_V2=2): low-register 1-half-SB (single cur A10Q6Half, 18 fewer live 32-bit regs)
//   5) Zero-TG-barrier epilogue via per-SG s_out[NW][256] + simdgroup_barrier + coalesced float4 stores.

template <bool ALIGN4>
static inline uint a10_rd32_raw(device const uchar* p) {
    if constexpr (ALIGN4) return *reinterpret_cast<device const uint*>(p);
    else                  return as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(p)));
}

template <int QD>
static inline uint a10_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int QD>
static inline void a10_q6_decode_pair_h(uint qla, uint qlb, uint qha, uint qhb,
                                        half dsa, half dsb,
                                        thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | a10_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | a10_q6_hbit<QD>(qhb);
    wa = half4(as_type<char4>(qa) - char4(32)) * dsa;
    wb = half4(as_type<char4>(qb) - char4(32)) * dsb;
}

struct A10Q6Half {
    uint l0a0, l0b0, l0a1, l0b1, h0a, h0b, s0_lo, s0_hi;
    uint l1a0, l1b0, l1a1, l1b1, h1a, h1b, s1_lo, s1_hi;
    float d0, d1;
};

template <bool ALIGN4, bool FULL_TILE, int N6>
static inline void a10_q6_load_raw_half(device const uchar* bl0, device const uchar* bl1,
                                        uint l0, uint l1, bool v0, bool v1,
                                        thread A10Q6Half& dst, float d0_in, float d1_in) {
    if constexpr (FULL_TILE) {
        if constexpr (N6 == 0) {
            dst.d0 = float(*reinterpret_cast<device const half*>(bl0 + 208u));
            dst.d1 = float(*reinterpret_cast<device const half*>(bl1 + 208u));
        } else {
            dst.d0 = d0_in;
            dst.d1 = d1_in;
        }
        device const uchar* ql0 = bl0 + 64u * uint(N6) + l0;
        device const uchar* qh0 = bl0 + 128u + 32u * uint(N6) + l0;
        dst.l0a0  = a10_rd32_raw<ALIGN4>(ql0);
        dst.l0b0  = a10_rd32_raw<ALIGN4>(ql0 + 16u);
        dst.l0a1  = a10_rd32_raw<ALIGN4>(ql0 + 32u);
        dst.l0b1  = a10_rd32_raw<ALIGN4>(ql0 + 48u);
        dst.h0a   = a10_rd32_raw<ALIGN4>(qh0);
        dst.h0b   = a10_rd32_raw<ALIGN4>(qh0 + 16u);
        dst.s0_lo = a10_rd32_raw<ALIGN4>(bl0 + 192u + 8u * uint(N6));
        dst.s0_hi = a10_rd32_raw<ALIGN4>(bl0 + 196u + 8u * uint(N6));

        device const uchar* ql1 = bl1 + 64u * uint(N6) + l1;
        device const uchar* qh1 = bl1 + 128u + 32u * uint(N6) + l1;
        dst.l1a0  = a10_rd32_raw<ALIGN4>(ql1);
        dst.l1b0  = a10_rd32_raw<ALIGN4>(ql1 + 16u);
        dst.l1a1  = a10_rd32_raw<ALIGN4>(ql1 + 32u);
        dst.l1b1  = a10_rd32_raw<ALIGN4>(ql1 + 48u);
        dst.h1a   = a10_rd32_raw<ALIGN4>(qh1);
        dst.h1b   = a10_rd32_raw<ALIGN4>(qh1 + 16u);
        dst.s1_lo = a10_rd32_raw<ALIGN4>(bl1 + 192u + 8u * uint(N6));
        dst.s1_hi = a10_rd32_raw<ALIGN4>(bl1 + 196u + 8u * uint(N6));
    } else {
        dst.l0a0 = 0u; dst.l0b0 = 0u; dst.l0a1 = 0u; dst.l0b1 = 0u;
        dst.h0a  = 0u; dst.h0b  = 0u; dst.s0_lo = 0u; dst.s0_hi = 0u;
        dst.d0   = 0.0f;
        if (v0) {
            if constexpr (N6 == 0) dst.d0 = float(*reinterpret_cast<device const half*>(bl0 + 208u));
            else                   dst.d0 = d0_in;
            device const uchar* ql0 = bl0 + 64u * uint(N6) + l0;
            device const uchar* qh0 = bl0 + 128u + 32u * uint(N6) + l0;
            dst.l0a0  = a10_rd32_raw<ALIGN4>(ql0);
            dst.l0b0  = a10_rd32_raw<ALIGN4>(ql0 + 16u);
            dst.l0a1  = a10_rd32_raw<ALIGN4>(ql0 + 32u);
            dst.l0b1  = a10_rd32_raw<ALIGN4>(ql0 + 48u);
            dst.h0a   = a10_rd32_raw<ALIGN4>(qh0);
            dst.h0b   = a10_rd32_raw<ALIGN4>(qh0 + 16u);
            dst.s0_lo = a10_rd32_raw<ALIGN4>(bl0 + 192u + 8u * uint(N6));
            dst.s0_hi = a10_rd32_raw<ALIGN4>(bl0 + 196u + 8u * uint(N6));
        }
        dst.l1a0 = 0u; dst.l1b0 = 0u; dst.l1a1 = 0u; dst.l1b1 = 0u;
        dst.h1a  = 0u; dst.h1b  = 0u; dst.s1_lo = 0u; dst.s1_hi = 0u;
        dst.d1   = 0.0f;
        if (v1) {
            if constexpr (N6 == 0) dst.d1 = float(*reinterpret_cast<device const half*>(bl1 + 208u));
            else                   dst.d1 = d1_in;
            device const uchar* ql1 = bl1 + 64u * uint(N6) + l1;
            device const uchar* qh1 = bl1 + 128u + 32u * uint(N6) + l1;
            dst.l1a0  = a10_rd32_raw<ALIGN4>(ql1);
            dst.l1b0  = a10_rd32_raw<ALIGN4>(ql1 + 16u);
            dst.l1a1  = a10_rd32_raw<ALIGN4>(ql1 + 32u);
            dst.l1b1  = a10_rd32_raw<ALIGN4>(ql1 + 48u);
            dst.h1a   = a10_rd32_raw<ALIGN4>(qh1);
            dst.h1b   = a10_rd32_raw<ALIGN4>(qh1 + 16u);
            dst.s1_lo = a10_rd32_raw<ALIGN4>(bl1 + 192u + 8u * uint(N6));
            dst.s1_hi = a10_rd32_raw<ALIGN4>(bl1 + 196u + 8u * uint(N6));
        }
    }
}

template <bool FULL_TILE, int N6>
static inline void a10_q6_load_planar_half(device const uchar* ql_p0, device const uchar* ql_p1,
                                           device const uchar* qh_p0, device const uchar* qh_p1,
                                           device const uint2* sc_p0, device const uint2* sc_p1,
                                           device const half* d_p0, device const half* d_p1,
                                           bool v0, bool v1,
                                           thread A10Q6Half& dst, float d0_in, float d1_in) {
    if constexpr (FULL_TILE) {
        if constexpr (N6 == 0) {
            dst.d0 = float(*d_p0);
            dst.d1 = float(*d_p1);
        } else {
            dst.d0 = d0_in;
            dst.d1 = d1_in;
        }
        device const uint* ql0 = reinterpret_cast<device const uint*>(ql_p0 + ulong(64 * N6));
        device const uint* qh0 = reinterpret_cast<device const uint*>(qh_p0 + ulong(32 * N6));
        dst.l0a0 = ql0[0]; dst.l0b0 = ql0[4]; dst.l0a1 = ql0[8]; dst.l0b1 = ql0[12];
        dst.h0a  = qh0[0]; dst.h0b  = qh0[4];
        const uint2 sc0 = sc_p0[N6];
        dst.s0_lo = sc0.x; dst.s0_hi = sc0.y;

        device const uint* ql1 = reinterpret_cast<device const uint*>(ql_p1 + ulong(64 * N6));
        device const uint* qh1 = reinterpret_cast<device const uint*>(qh_p1 + ulong(32 * N6));
        dst.l1a0 = ql1[0]; dst.l1b0 = ql1[4]; dst.l1a1 = ql1[8]; dst.l1b1 = ql1[12];
        dst.h1a  = qh1[0]; dst.h1b  = qh1[4];
        const uint2 sc1 = sc_p1[N6];
        dst.s1_lo = sc1.x; dst.s1_hi = sc1.y;
    } else {
        dst.l0a0 = 0u; dst.l0b0 = 0u; dst.l0a1 = 0u; dst.l0b1 = 0u;
        dst.h0a  = 0u; dst.h0b  = 0u; dst.s0_lo = 0u; dst.s0_hi = 0u;
        dst.d0   = 0.0f;
        if (v0) {
            if constexpr (N6 == 0) dst.d0 = float(*d_p0);
            else                   dst.d0 = d0_in;
            device const uint* ql0 = reinterpret_cast<device const uint*>(ql_p0 + ulong(64 * N6));
            device const uint* qh0 = reinterpret_cast<device const uint*>(qh_p0 + ulong(32 * N6));
            dst.l0a0 = ql0[0]; dst.l0b0 = ql0[4]; dst.l0a1 = ql0[8]; dst.l0b1 = ql0[12];
            dst.h0a  = qh0[0]; dst.h0b  = qh0[4];
            const uint2 sc0 = sc_p0[N6];
            dst.s0_lo = sc0.x; dst.s0_hi = sc0.y;
        }
        dst.l1a0 = 0u; dst.l1b0 = 0u; dst.l1a1 = 0u; dst.l1b1 = 0u;
        dst.h1a  = 0u; dst.h1b  = 0u; dst.s1_lo = 0u; dst.s1_hi = 0u;
        dst.d1   = 0.0f;
        if (v1) {
            if constexpr (N6 == 0) dst.d1 = float(*d_p1);
            else                   dst.d1 = d1_in;
            device const uint* ql1 = reinterpret_cast<device const uint*>(ql_p1 + ulong(64 * N6));
            device const uint* qh1 = reinterpret_cast<device const uint*>(qh_p1 + ulong(32 * N6));
            dst.l1a0 = ql1[0]; dst.l1b0 = ql1[4]; dst.l1a1 = ql1[8]; dst.l1b1 = ql1[12];
            dst.h1a  = qh1[0]; dst.h1b  = qh1[4];
            const uint2 sc1 = sc_p1[N6];
            dst.s1_lo = sc1.x; dst.s1_hi = sc1.y;
        }
    }
}

template <bool PLANAR>
static inline half a10_q6_decode_scalar(device const uchar* w_base, ulong row_bytes, int ni, int n_col, int k) {
    device const uchar* wrow = w_base + ulong(n_col) * row_bytes;
    const ulong sb = ulong(k >> 8);
    const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
    uchar ql_b, qh_b;
    char sc_b;
    float d_f;
    if constexpr (!PLANAR) {
        device const uchar* bl = wrow + sb * 210ul;
        ql_b = bl[64 * n + l + ((qd & 1) ? 32 : 0)];
        qh_b = bl[128 + 32 * n + l];
        sc_b = reinterpret_cast<device const char*>(bl + 192 + 8 * n)[2 * qd + ((l >= 16) ? 1 : 0)];
        d_f  = float(*reinterpret_cast<device const half*>(bl + 208));
    } else {
        const ulong n_sb = ulong(ni >> 8);
        ql_b = wrow[sb * 128ul + ulong(64 * n + l + ((qd & 1) ? 32 : 0))];
        qh_b = wrow[n_sb * 128ul + sb * 64ul + ulong(32 * n + l)];
        sc_b = reinterpret_cast<device const char*>(wrow + n_sb * 192ul + sb * 16ul + ulong(8 * n))[
            2 * qd + ((l >= 16) ? 1 : 0)];
        d_f  = float(*reinterpret_cast<device const half*>(wrow + n_sb * 208ul + sb * 2ul));
    }
    const uint lo4 = (qd >= 2) ? (uint(ql_b) >> 4u) : (uint(ql_b) & 0xFu);
    const uint hi2 = (uint(qh_b) >> uint(2 * qd)) & 3u;
    const int q6 = int(lo4 | (hi2 << 4u)) - 32;
    const half ds = half(clamp(d_f * float(sc_b), -65504.0f, 65504.0f));
    return half(q6) * ds;
}

template <int NW, bool PLANAR, bool PIPE>
kernel void poly_a10_nw_q6_K(constant DenseA10Args& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int cur_no = int(a.no[0]);
    const int n0 = (int(tg.x) * NW + int(sg)) * TN;
    if (n0 >= cur_no) return;

    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.rows - r0);
    if (tile_rows <= 0) return;

    const bool full_tile = (n0 + TN <= cur_no);

    device const uchar* w_base = static_cast<device const uchar*>(a.w[0]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t cap = rw.get_capacity();
    bool my_k4 = (cap == 16);
    if (my_k4) {
        const auto i0  = rw.get_multidimensional_index(uint16_t(0));
        const auto i4  = rw.get_multidimensional_index(uint16_t(4));
        const auto i8  = rw.get_multidimensional_index(uint16_t(8));
        const auto i12 = rw.get_multidimensional_index(uint16_t(12));
        my_k4 = ((i0[0] & 3) == 0) && (i0[0] >= 0 && i0[0] < 16) &&
                ((i4[0] & 3) == 0) && (i4[0] >= 0 && i4[0] < 16) &&
                (i8[0] == i0[0] + 16) && (i8[1] == i0[1]) &&
                (i12[0] == i4[0] + 16) && (i12[1] == i4[1]);
        for (uint16_t b = 0; b < 16 && my_k4; b += 4) {
            const auto ib = rw.get_multidimensional_index(b);
            for (uint16_t d = 1; d < 4; ++d) {
                const auto id = rw.get_multidimensional_index(uint16_t(b + d));
                if (id[0] != ib[0] + int(d) || id[1] != ib[1]) my_k4 = false;
            }
        }
    }
    const bool fast_k4 = simd_all(my_k4);

    if (fast_k4) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        const uint l0 = uint(ix0[0]);
        const uint l1 = uint(ix1[0]);
        const bool v0 = full_tile || (ncol0 < cur_no);
        const bool v1 = full_tile || (ncol1 < cur_no);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * a.row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * a.row_bytes) : w_base;

#define A10_Q6_STEP(QD, L0A, L0B, H0A, H0B, L1A, L1B, H1A, H1B, DS0A, DS0B, DS1A, DS1B, K0) \
        { \
            half4 w0a, w0b, w1a, w1b; \
            a10_q6_decode_pair_h<QD>(L0A, L0B, H0A, H0B, DS0A, DS0B, w0a, w0b); \
            a10_q6_decode_pair_h<QD>(L1A, L1B, H1A, H1B, DS1A, DS1B, w1a, w1b); \
            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            auto mA = tX.slice((K0), 0); \
            op.run(mA, rw, acc); \
        }

#define A10_Q6_EXEC_HALF(H, K_HALF) \
        { \
            const half4 ds0_lo = half4(clamp(float4(as_type<char4>((H).s0_lo)) * (H).d0, -65504.0f, 65504.0f)); \
            const half4 ds0_hi = half4(clamp(float4(as_type<char4>((H).s0_hi)) * (H).d0, -65504.0f, 65504.0f)); \
            const half4 ds1_lo = half4(clamp(float4(as_type<char4>((H).s1_lo)) * (H).d1, -65504.0f, 65504.0f)); \
            const half4 ds1_hi = half4(clamp(float4(as_type<char4>((H).s1_hi)) * (H).d1, -65504.0f, 65504.0f)); \
            A10_Q6_STEP(0, (H).l0a0, (H).l0b0, (H).h0a, (H).h0b, (H).l1a0, (H).l1b0, (H).h1a, (H).h1b, \
                        ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y, (K_HALF) + 0) \
            A10_Q6_STEP(1, (H).l0a1, (H).l0b1, (H).h0a, (H).h0b, (H).l1a1, (H).l1b1, (H).h1a, (H).h1b, \
                        ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w, (K_HALF) + 32) \
            A10_Q6_STEP(2, (H).l0a0, (H).l0b0, (H).h0a, (H).h0b, (H).l1a0, (H).l1b0, (H).h1a, (H).h1b, \
                        ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y, (K_HALF) + 64) \
            A10_Q6_STEP(3, (H).l0a1, (H).l0b1, (H).h0a, (H).h0b, (H).l1a1, (H).l1b1, (H).h1a, (H).h1b, \
                        ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w, (K_HALF) + 96) \
        }

#define A10_Q6_RUN_RAW(FULL_TILE) \
        { \
            const int n_sb = a.ni >> 8; \
            const bool base_row_a4 = ((reinterpret_cast<ulong>(w_base) & 3ul) == 0ul) && \
                                     ((a.row_bytes & 3ul) == 0ul); \
            device const uchar* bl0 = wrow0; \
            device const uchar* bl1 = wrow1; \
            if constexpr (PIPE) { \
                A10Q6Half cur, nxt; \
                if (base_row_a4 && ((n_sb & 1) == 0)) { \
                    a10_q6_load_raw_half<true, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                    for (int sb = 0; sb < n_sb; sb += 2) { \
                        const int k_even = sb << 8; \
                        a10_q6_load_raw_half<true, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, nxt, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_even) \
                        bl0 += 210ul; bl1 += 210ul; \
                        a10_q6_load_raw_half<false, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        A10_Q6_EXEC_HALF(nxt, k_even + 128) \
                        a10_q6_load_raw_half<false, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, nxt, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_even + 256) \
                        bl0 += 210ul; bl1 += 210ul; \
                        if (sb + 2 < n_sb) { \
                            a10_q6_load_raw_half<true, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        } \
                        A10_Q6_EXEC_HALF(nxt, k_even + 384) \
                    } \
                } else { \
                    a10_q6_load_raw_half<false, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                    for (int sb = 0; sb < n_sb; ++sb) { \
                        const int k_sb = sb << 8; \
                        a10_q6_load_raw_half<false, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, nxt, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_sb) \
                        bl0 += 210ul; bl1 += 210ul; \
                        if (sb + 1 < n_sb) { \
                            a10_q6_load_raw_half<false, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        } \
                        A10_Q6_EXEC_HALF(nxt, k_sb + 128) \
                    } \
                } \
            } else { \
                A10Q6Half cur; \
                if (base_row_a4 && ((n_sb & 1) == 0)) { \
                    for (int sb = 0; sb < n_sb; sb += 2) { \
                        const int k_even = sb << 8; \
                        a10_q6_load_raw_half<true, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        A10_Q6_EXEC_HALF(cur, k_even) \
                        a10_q6_load_raw_half<true, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, cur, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_even + 128) \
                        bl0 += 210ul; bl1 += 210ul; \
                        a10_q6_load_raw_half<false, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        A10_Q6_EXEC_HALF(cur, k_even + 256) \
                        a10_q6_load_raw_half<false, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, cur, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_even + 384) \
                        bl0 += 210ul; bl1 += 210ul; \
                    } \
                } else { \
                    for (int sb = 0; sb < n_sb; ++sb) { \
                        const int k_sb = sb << 8; \
                        a10_q6_load_raw_half<false, FULL_TILE, 0>(bl0, bl1, l0, l1, v0, v1, cur, 0.0f, 0.0f); \
                        A10_Q6_EXEC_HALF(cur, k_sb) \
                        a10_q6_load_raw_half<false, FULL_TILE, 1>(bl0, bl1, l0, l1, v0, v1, cur, cur.d0, cur.d1); \
                        A10_Q6_EXEC_HALF(cur, k_sb + 128) \
                        bl0 += 210ul; bl1 += 210ul; \
                    } \
                } \
            } \
        }

#define A10_Q6_RUN_PLANAR(FULL_TILE) \
        { \
            const int n_sb = a.ni >> 8; \
            const ulong n_sb_u = ulong(n_sb); \
            device const uchar* ql_p0 = wrow0 + ulong(l0); \
            device const uchar* ql_p1 = wrow1 + ulong(l1); \
            device const uchar* qh_p0 = wrow0 + n_sb_u * 128ul + ulong(l0); \
            device const uchar* qh_p1 = wrow1 + n_sb_u * 128ul + ulong(l1); \
            device const uint2* sc_p0 = reinterpret_cast<device const uint2*>(wrow0 + n_sb_u * 192ul); \
            device const uint2* sc_p1 = reinterpret_cast<device const uint2*>(wrow1 + n_sb_u * 192ul); \
            device const half*  d_p0  = reinterpret_cast<device const half*>(wrow0 + n_sb_u * 208ul); \
            device const half*  d_p1  = reinterpret_cast<device const half*>(wrow1 + n_sb_u * 208ul); \
            if constexpr (PIPE) { \
                A10Q6Half cur, nxt; \
                a10_q6_load_planar_half<FULL_TILE, 0>(ql_p0, ql_p1, qh_p0, qh_p1, sc_p0, sc_p1, d_p0, d_p1, \
                                                      v0, v1, cur, 0.0f, 0.0f); \
                for (int sb = 0; sb < n_sb; ++sb) { \
                    const int k_sb = sb << 8; \
                    a10_q6_load_planar_half<FULL_TILE, 1>(ql_p0, ql_p1, qh_p0, qh_p1, sc_p0, sc_p1, d_p0, d_p1, \
                                                          v0, v1, nxt, cur.d0, cur.d1); \
                    A10_Q6_EXEC_HALF(cur, k_sb) \
                    ql_p0 += 128ul; ql_p1 += 128ul; \
                    qh_p0 += 64ul;  qh_p1 += 64ul; \
                    sc_p0 += 2;     sc_p1 += 2; \
                    ++d_p0;         ++d_p1; \
                    if (sb + 1 < n_sb) { \
                        a10_q6_load_planar_half<FULL_TILE, 0>(ql_p0, ql_p1, qh_p0, qh_p1, sc_p0, sc_p1, d_p0, d_p1, \
                                                              v0, v1, cur, 0.0f, 0.0f); \
                    } \
                    A10_Q6_EXEC_HALF(nxt, k_sb + 128) \
                } \
            } else { \
                A10Q6Half cur; \
                for (int sb = 0; sb < n_sb; ++sb) { \
                    const int k_sb = sb << 8; \
                    a10_q6_load_planar_half<FULL_TILE, 0>(ql_p0, ql_p1, qh_p0, qh_p1, sc_p0, sc_p1, d_p0, d_p1, \
                                                          v0, v1, cur, 0.0f, 0.0f); \
                    A10_Q6_EXEC_HALF(cur, k_sb) \
                    a10_q6_load_planar_half<FULL_TILE, 1>(ql_p0, ql_p1, qh_p0, qh_p1, sc_p0, sc_p1, d_p0, d_p1, \
                                                          v0, v1, cur, cur.d0, cur.d1); \
                    A10_Q6_EXEC_HALF(cur, k_sb + 128) \
                    ql_p0 += 128ul; ql_p1 += 128ul; \
                    qh_p0 += 64ul;  qh_p1 += 64ul; \
                    sc_p0 += 2;     sc_p1 += 2; \
                    ++d_p0;         ++d_p1; \
                } \
            } \
        }

        if constexpr (!PLANAR) {
            if (full_tile) { A10_Q6_RUN_RAW(true) }
            else           { A10_Q6_RUN_RAW(false) }
        } else {
            if (full_tile) { A10_Q6_RUN_PLANAR(true) }
            else           { A10_Q6_RUN_PLANAR(false) }
        }

#undef A10_Q6_RUN_PLANAR
#undef A10_Q6_RUN_RAW
#undef A10_Q6_EXEC_HALF
#undef A10_Q6_STEP
    } else {
        for (int k0 = 0; k0 < a.ni; k0 += TK) {
            for (uint16_t i = 0; i < cap; ++i) {
                if (rw.is_valid_element(i)) {
                    const auto ix = rw.get_multidimensional_index(i);
                    const int n_col = n0 + ix[1];
                    rw[i] = (n_col < cur_no)
                                ? a10_q6_decode_scalar<PLANAR>(w_base, a.row_bytes, a.ni, n_col, k0 + ix[0])
                                : 0.0h;
                }
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup float s_out[NW][TM * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(
        s_out[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tOut);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[0]);
    if (full_tile) {
        const int tot_f4 = tile_rows * 4;
        const bool aligned16 = ((cur_no & 3) == 0) && ((reinterpret_cast<ulong>(out_base) & 15ul) == 0ul);
        if (aligned16) {
            for (int it = int(lane); it < tot_f4; it += 32) {
                const int r = it >> 2;
                const int c4 = (it & 3) << 2;
                const int off = r * TN + c4;
                const float4 v = float4(s_out[sg][off], s_out[sg][off + 1], s_out[sg][off + 2], s_out[sg][off + 3]);
                *reinterpret_cast<device float4*>(
                    out_base + ulong(r0 + r) * ulong(cur_no) + ulong(n0 + c4)) = v;
            }
        } else {
            for (int it = int(lane); it < tot_f4; it += 32) {
                const int r = it >> 2;
                const int c4 = (it & 3) << 2;
                const int off = r * TN + c4;
                const float4 v = float4(s_out[sg][off], s_out[sg][off + 1], s_out[sg][off + 2], s_out[sg][off + 3]);
                *reinterpret_cast<device packed_float4*>(
                    out_base + ulong(r0 + r) * ulong(cur_no) + ulong(n0 + c4)) = packed_float4(v);
            }
        }
    } else {
        const int tot_el = tile_rows * TN;
        for (int it = int(lane); it < tot_el; it += 32) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < cur_no) {
                out_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = s_out[sg][it];
            }
        }
    }
}

template [[host_name("poly_a10_nw4_q6_K_d")]]
kernel decltype(poly_a10_nw_q6_K<4, false, true>) poly_a10_nw_q6_K<4, false, true>;
template [[host_name("poly_a10_nw4_planar_q6_K_d")]]
kernel decltype(poly_a10_nw_q6_K<4, true, true>) poly_a10_nw_q6_K<4, true, true>;
template [[host_name("poly_a10_nw4_lopipe_q6_K_d")]]
kernel decltype(poly_a10_nw_q6_K<4, false, false>) poly_a10_nw_q6_K<4, false, false>;
template [[host_name("poly_a10_nw4_lopipe_planar_q6_K_d")]]
kernel decltype(poly_a10_nw_q6_K<4, true, false>) poly_a10_nw_q6_K<4, true, false>;

#endif  // POLY_DENSE_A10_MPP
