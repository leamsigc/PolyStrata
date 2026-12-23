// engine/metal/src/poly/repack.metal - Planar Q8_0 (legacy), TileQ8_0_K8, and TileQ6K_N8 repack,
// FP16 dequant, M=1 GEMV, Apple10 COOP_K4 matmul2d<16, 16, 32> GEMM, and raw GGML baselines.
//
// Compiled into two cached Metal libraries from this single file:
//   1. "poly_repack_q8"  (#ifndef POLY_REPACK_A10): pure MSL, M1-M5 compatible, zero MPP dependency.
//   2. "poly_repack_a10" (#ifdef  POLY_REPACK_A10): Apple10 Metal 4 MPP matmul2d<16, 16, 32> kernels only.

struct PlanarInplaceRepackArgs {
    device void* ptr;
    ulong exp_stride_bytes;
    int ni;
    int no;
    int n_exp;
    int pad;
};
static_assert(sizeof(PlanarInplaceRepackArgs) == 32, "PlanarInplaceRepackArgs size mismatch");

struct PlanarGemmF16Args {
    const device void* w;
    const device void* x;
    device void* y;
    const device void* ids;
    coherent(device) device float* part_sk;
    device atomic_uint* tile_arrive;
    ulong exp_stride_bytes;
    int ni;
    int no;
    int no_full;
    int rows;
    int sk;
    int n_active;
    int x_per_expert;
    int grid_x;
};
static_assert(sizeof(PlanarGemmF16Args) == 88, "PlanarGemmF16Args size mismatch");

static inline uint rpk_rd32_u16(device const uchar* p) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

static inline uint rpk_rd32_tg_u16(threadgroup const uchar* p) {
    threadgroup const ushort* s = reinterpret_cast<threadgroup const ushort*>(p);
    return uint(s[0]) | (uint(s[1]) << 16u);
}

// Constant-stride pointer setup for row `row` in TileQ6K_N8 with `no_full` rows and `nb = ni / 256` superblocks.
// Works identically for full 8-row stripes (step = 1680 B) and canonical tail (body_step = tail * 208, d_step = tail * 2).
static inline void rpk_q6_row_setup(device const uchar* base, int row, int no_full, int nb, int sb0,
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
static inline uint rpk_q6_hbit(uint qh) {
    if constexpr (QD == 0)      return (qh << 4u) & 0x30303030u;
    else if constexpr (QD == 1) return (qh << 2u) & 0x30303030u;
    else if constexpr (QD == 2) return qh & 0x30303030u;
    else                        return (qh >> 2u) & 0x30303030u;
}

template <int QD>
static inline void rpk_decode_q6_pair_h(uint qla, uint qlb, uint qha, uint qhb,
                                        float dsa, float dsb,
                                        thread half4& wa, thread half4& wb) {
    constexpr bool HI = (QD >= 2);
    const uint qa = (HI ? ((qla >> 4u) & 0x0F0F0F0Fu) : (qla & 0x0F0F0F0Fu)) | rpk_q6_hbit<QD>(qha);
    const uint qb = (HI ? ((qlb >> 4u) & 0x0F0F0F0Fu) : (qlb & 0x0F0F0F0Fu)) | rpk_q6_hbit<QD>(qhb);
    wa = half4((float4(as_type<uchar4>(qa)) - 32.0f) * dsa);
    wb = half4((float4(as_type<uchar4>(qb)) - 32.0f) * dsb);
}

#ifndef POLY_REPACK_A10

// ---- Legacy Planar Q8_0 [qs | d] Layout & Kernels (preserved byte-for-byte compatible) ----
// Memory layout for [no, ni] Planar Q8_0 (exact same byte count as GGUF block_q8_0: no * (ni/32) * 34 B):
//   Plane 0 (weights qs): offset 0,               no * ni bytes        (int8, 16-byte / 128-bit aligned per row & half-block)
//   Plane 1 (scales  d ): offset no * ni bytes,   no * (ni/32) * 2 B   (half, 32-byte aligned base, contiguous per row)
// Every 32-lane SIMD group issues 100% coalesced 128-bit uint4 loads across 512 contiguous weight bytes with zero gaps.

struct PlanarQ8Args {
    const device void* p[24];   // kind==0: p[0]=w, p[1]=x, p[2]=y; kind==8/9: p[3*j + 0..2] for j < count
    ulong xstride;
    ulong ystride;
    uint outputs[8];            // kind==9: per-matrix n_out (up to 8 matrices)
    int ni;
    int no;
    int rows;
    int count;
    int kind;                   // 0 = single matrix, 8 = native_mmvq_slots, 9 = native_mmvq_many (up to 8 matrices)
    int pad;
};
static_assert(sizeof(PlanarQ8Args) == 264, "PlanarQ8Args size mismatch");

struct PlanarRepackArgs {
    const device void* src;
    device void* dst;
    int ni;
    int no;
};

static inline bool map_planar_group(constant PlanarQ8Args& a, uint g, uint nr,
                                    thread device const uchar*& w0,
                                    thread device const uchar*& x0,
                                    thread device float*& y0,
                                    thread int& no,
                                    thread int& o0,
                                    thread ulong& xstride,
                                    thread ulong& ystride) {
    if (a.kind == 9) {
        for (int j = 0; j < a.count; ++j) {
            const uint m_no = a.outputs[j];
            const uint ng = (m_no + nr - 1u) / nr;
            if (g < ng) {
                w0 = static_cast<device const uchar*>(a.p[3 * j]);
                x0 = static_cast<device const uchar*>(a.p[3 * j + 1]);
                y0 = static_cast<device float*>(const_cast<device void*>(a.p[3 * j + 2]));
                no = int(m_no);
                o0 = int(g * nr);
                xstride = ulong(a.ni >> 5) * 36ul;
                ystride = ulong(m_no);
                return true;
            }
            g -= ng;
        }
        return false;
    }
    if (int(g * nr) >= a.no) return false;
    w0 = static_cast<device const uchar*>(a.p[0]);
    x0 = static_cast<device const uchar*>(a.p[1]);
    y0 = static_cast<device float*>(const_cast<device void*>(a.p[2]));
    no = a.no;
    o0 = int(g * nr);
    xstride = a.xstride;
    ystride = a.ystride;
    return true;
}

// GPU out-of-place repack: GGUF block_q8_0 [no, ni/32] (34 B/block) -> Planar Q8_0 [qs[no, ni] | d[no, ni/32]].
// Grid: {ceil(no * (ni/32) / 256), 1, 1}, Threads: 256. Each thread repacks 1 block (32 int8 + 1 half scale).
kernel void poly_repack_q8_0_to_planar(constant PlanarRepackArgs& a [[buffer(0)]],
                                       uint bid [[thread_position_in_grid]]) {
    const ulong nb = ulong(a.ni >> 5);
    const ulong total_blks = ulong(a.no) * nb;
    if (ulong(bid) >= total_blks) return;

    device const uchar* src_blk = static_cast<device const uchar*>(a.src) + ulong(bid) * 34ul;
    const half d = *reinterpret_cast<device const half*>(src_blk);
    device const packed_ushort4* sq = reinterpret_cast<device const packed_ushort4*>(src_blk + 2ul);
    const ushort4 u0 = ushort4(sq[0]);
    const ushort4 u1 = ushort4(sq[1]);
    const ushort4 u2 = ushort4(sq[2]);
    const ushort4 u3 = ushort4(sq[3]);

    device uchar* dst_base = static_cast<device uchar*>(a.dst);
    device uint4* dst_qs = reinterpret_cast<device uint4*>(dst_base + ulong(bid) * 32ul);
    dst_qs[0] = uint4(as_type<uint>(u0.xy), as_type<uint>(u0.zw), as_type<uint>(u1.xy), as_type<uint>(u1.zw));
    dst_qs[1] = uint4(as_type<uint>(u2.xy), as_type<uint>(u2.zw), as_type<uint>(u3.xy), as_type<uint>(u3.zw));

    device half* dst_d = reinterpret_cast<device half*>(dst_base + ulong(a.no) * ulong(a.ni));
    dst_d[bid] = d;
}

// Coalesced 128-bit dequantization of Planar Q8_0 [no, ni] -> FP16 [no, ni] for Mmq::mul() prefill GEMM.
// Grid: {ceil(no * (ni/16) / 256), 1, 1}, Threads: 256. Each thread processes 16 elements (one aligned uint4).
kernel void poly_dq_q8_0_planar(constant PlanarRepackArgs& a [[buffer(0)]],
                                uint tid [[thread_position_in_grid]]) {
    const ulong chunks = ulong(a.ni >> 4);
    const ulong total = ulong(a.no) * chunks;
    if (ulong(tid) >= total) return;

    device const uchar* src_base = static_cast<device const uchar*>(a.src);
    const uint4 wu = *reinterpret_cast<device const uint4*>(src_base + ulong(tid) * 16ul);
    device const half* d_plane = reinterpret_cast<device const half*>(src_base + ulong(a.no) * ulong(a.ni));
    const half d = d_plane[ulong(tid) >> 1u];

    device half4* dst = reinterpret_cast<device half4*>(a.dst) + ulong(tid) * 4ul;
    dst[0] = half4(as_type<char4>(wu.x)) * d;
    dst[1] = half4(as_type<char4>(wu.y)) * d;
    dst[2] = half4(as_type<char4>(wu.z)) * d;
    dst[3] = half4(as_type<char4>(wu.w)) * d;
}

// High-occupancy 4-SIMDgroup (128 threads/output) Planar Q8_0 GEMV for rows=1 (small/medium total_outputs <= 2048).
// All 128 threads read 2048 contiguous bytes via aligned 128-bit uint4 loads + exact short4 integer dots.
kernel void poly_mul_q8_0_planar_k4(constant PlanarQ8Args& a [[buffer(0)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    uint gx = group.x;
    int no = a.no;
    device const uchar* w0 = static_cast<device const uchar*>(a.p[0]);
    device const uchar* x0 = static_cast<device const uchar*>(a.p[1]);
    device float* out_y = static_cast<device float*>(const_cast<device void*>(a.p[2]));
    if (a.kind == 9) {
        uint mj = 0;
        while (mj + 1u < uint(a.count) && gx >= a.outputs[mj]) gx -= a.outputs[mj++];
        w0 = static_cast<device const uchar*>(a.p[3 * mj]);
        x0 = static_cast<device const uchar*>(a.p[3 * mj + 1]);
        out_y = static_cast<device float*>(const_cast<device void*>(a.p[3 * mj + 2]));
        no = int(a.outputs[mj]);
    }
    const ulong nb = ulong(a.ni >> 5);
    device const uchar* qs_row = w0 + ulong(gx) * ulong(a.ni);
    device const half* d_row = reinterpret_cast<device const half*>(w0 + ulong(no) * ulong(a.ni)) + ulong(gx) * nb;

    float acc = 0.0f;
    for (int start = int(tid) * 16; start < a.ni; start += 128 * 16) {
        const ulong ib = ulong(start >> 5);
        device const uchar* xb = x0 + ib * 36ul;
        const float dx = float(*reinterpret_cast<device const half*>(xb));
        const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + uint(start & 16)));
        const uint4 wu = *reinterpret_cast<device const uint4*>(qs_row + ulong(start));
        const int4 p = int4(short4(as_type<char4>(wu.x)) * short4(as_type<char4>(xu.x)))
                     + int4(short4(as_type<char4>(wu.y)) * short4(as_type<char4>(xu.y)))
                     + int4(short4(as_type<char4>(wu.z)) * short4(as_type<char4>(xu.z)))
                     + int4(short4(as_type<char4>(wu.w)) * short4(as_type<char4>(xu.w)));
        acc = fma(float(d_row[ib]) * dx, float((p.x + p.y) + (p.z + p.w)), acc);
    }
    const float ws = simd_sum(acc);
    if (lane == 0u) partial[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) out_y[gx] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

// Barrier-free multi-SIMDgroup Planar Q8_0 GEMV for rows=1 (kind==0 and kind==9).
template<int NSG, int NR>
kernel void poly_mul_q8_0_planar_fast_t(constant PlanarQ8Args& a [[buffer(0)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_planar_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int nb = a.ni >> 5;
    device const half* d_base = reinterpret_cast<device const half*>(w0 + ulong(no) * ulong(a.ni));
    device const uchar* qs_row[NR];
    device const half* d_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        const ulong row = ulong(min(o0 + r, no - 1));
        qs_row[r] = w0 + row * ulong(a.ni);
        d_row[r] = d_base + row * ulong(nb);
    }

    float sumf[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    const uint ib0 = lane >> 1u;
    const uint q_off = (lane & 1u) * 16u;
    for (int ib = int(ib0); ib < nb; ib += 16) {
        device const uchar* xb = x0 + ulong(ib) * 36ul;
        const float dx = float(*reinterpret_cast<device const half*>(xb));
        const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
        const short4 q0 = short4(as_type<char4>(xu.x)), q1 = short4(as_type<char4>(xu.y));
        const short4 q2 = short4(as_type<char4>(xu.z)), q3 = short4(as_type<char4>(xu.w));
        const ulong k_byte = ulong(ib) * 32ul + ulong(q_off);
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            const uint4 wu = *reinterpret_cast<device const uint4*>(qs_row[r] + k_byte);
            const int4 p = int4(short4(as_type<char4>(wu.x)) * q0)
                         + int4(short4(as_type<char4>(wu.y)) * q1)
                         + int4(short4(as_type<char4>(wu.z)) * q2)
                         + int4(short4(as_type<char4>(wu.w)) * q3);
            sumf[r] = fma(float(d_row[r][ib]) * dx, float((p.x + p.y) + (p.z + p.w)), sumf[r]);
        }
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        const float tot = simd_sum(sumf[r]);
        if (lane == 0u && o0 + r < no) out_y[o0 + r] = tot;
    }
}

template [[host_name("poly_mul_q8_0_planar_fast")]]  kernel decltype(poly_mul_q8_0_planar_fast_t<2, 2>) poly_mul_q8_0_planar_fast_t<2, 2>;
template [[host_name("poly_mul_q8_0_planar_fast4")]] kernel decltype(poly_mul_q8_0_planar_fast_t<4, 4>) poly_mul_q8_0_planar_fast_t<4, 4>;

// High-occupancy 4-SIMDgroup Planar Q8_0 multi-row GEMV for rows=2..8 (small/medium total_outputs <= 2048).
template<int MAXR>
kernel void poly_mulr2_q8_0_planar_k4_t(constant PlanarQ8Args& a [[buffer(0)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[MAXR][4];
    const uint warp = tid >> 5u, lane = tid & 31u;
    uint gx = group.x;
    int no = a.no;
    const int rows = a.rows;
    device const uchar* w0 = static_cast<device const uchar*>(a.p[0]);
    device const uchar* x0 = static_cast<device const uchar*>(a.p[1]);
    device float* out_y = static_cast<device float*>(const_cast<device void*>(a.p[2]));
    ulong xstride = a.xstride, ystride = a.ystride;
    if (a.kind == 9) {
        uint mj = 0;
        while (mj + 1u < uint(a.count) && gx >= a.outputs[mj]) gx -= a.outputs[mj++];
        w0 = static_cast<device const uchar*>(a.p[3 * mj]);
        x0 = static_cast<device const uchar*>(a.p[3 * mj + 1]);
        out_y = static_cast<device float*>(const_cast<device void*>(a.p[3 * mj + 2]));
        no = int(a.outputs[mj]);
        xstride = ulong(a.ni >> 5) * 36ul;
        ystride = ulong(no);
    }
    const ulong nb = ulong(a.ni >> 5);
    device const uchar* qs_row = w0 + ulong(gx) * ulong(a.ni);
    device const half* d_row = reinterpret_cast<device const half*>(w0 + ulong(no) * ulong(a.ni)) + ulong(gx) * nb;

    float acc[MAXR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) acc[t] = 0.0f;

    for (int start = int(tid) * 16; start < a.ni; start += 128 * 16) {
        const ulong ib = ulong(start >> 5);
        const uint4 wu = *reinterpret_cast<device const uint4*>(qs_row + ulong(start));
        const short4 w0v = short4(as_type<char4>(wu.x)), w1v = short4(as_type<char4>(wu.y));
        const short4 w2v = short4(as_type<char4>(wu.z)), w3v = short4(as_type<char4>(wu.w));
        const float dw = float(d_row[ib]);
#pragma clang loop unroll(full)
        for (int t = 0; t < MAXR; ++t) {
            if (t >= rows) break;
            device const uchar* xb = x0 + ulong(t) * xstride + ib * 36ul;
            const float dx = float(*reinterpret_cast<device const half*>(xb));
            const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + uint(start & 16)));
            const int4 p = int4(w0v * short4(as_type<char4>(xu.x)))
                         + int4(w1v * short4(as_type<char4>(xu.y)))
                         + int4(w2v * short4(as_type<char4>(xu.z)))
                         + int4(w3v * short4(as_type<char4>(xu.w)));
            acc[t] = fma(dw * dx, float((p.x + p.y) + (p.z + p.w)), acc[t]);
        }
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (t >= rows) break;
        const float ws = simd_sum(acc[t]);
        if (lane == 0u) partial[t][warp] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(rows)) out_y[ulong(tid) * ystride + gx] = (partial[tid][0] + partial[tid][1]) + (partial[tid][2] + partial[tid][3]);
}

template [[host_name("poly_mulr2_q8_0_planar_k4r4")]] kernel decltype(poly_mulr2_q8_0_planar_k4_t<4>) poly_mulr2_q8_0_planar_k4_t<4>;
template [[host_name("poly_mulr2_q8_0_planar_k4r8")]] kernel decltype(poly_mulr2_q8_0_planar_k4_t<8>) poly_mulr2_q8_0_planar_k4_t<8>;

// Barrier-free multi-SIMDgroup Planar Q8_0 multi-row GEMV for rows=2..8 (kind==0 and kind==9).
template<int NSG, int NR, int MAXR>
kernel void poly_mulr2_q8_0_planar_fast_t(constant PlanarQ8Args& a [[buffer(0)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0, ystride = 0;
    if (!map_planar_group(a, group.x * uint(NSG) + sg, uint(NR), w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nb = a.ni >> 5;
    device const half* d_base = reinterpret_cast<device const half*>(w0 + ulong(no) * ulong(a.ni));
    device const uchar* qs_row[NR];
    device const half* d_row[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) {
        const ulong row = ulong(min(o0 + r, no - 1));
        qs_row[r] = w0 + row * ulong(a.ni);
        d_row[r] = d_base + row * ulong(nb);
    }

    float sumf[MAXR][NR];
#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) sumf[t][r] = 0.0f;
    }

    const uint ib0 = lane >> 1u;
    const uint q_off = (lane & 1u) * 16u;
    for (int ib = int(ib0); ib < nb; ib += 16) {
        device const uchar* x_ib = x0 + ulong(ib) * 36ul;
        const ulong k_byte = ulong(ib) * 32ul + ulong(q_off);
        if (MAXR <= 4) {
            float dx[MAXR];
            short4 x0v[MAXR], x1v[MAXR], x2v[MAXR], x3v[MAXR];
#pragma clang loop unroll(full)
            for (int t = 0; t < MAXR; ++t) {
                device const uchar* xb = x_ib + ulong(min(t, rows - 1)) * xstride;
                dx[t] = float(*reinterpret_cast<device const half*>(xb));
                const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
                x0v[t] = short4(as_type<char4>(xu.x)); x1v[t] = short4(as_type<char4>(xu.y));
                x2v[t] = short4(as_type<char4>(xu.z)); x3v[t] = short4(as_type<char4>(xu.w));
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float dw = float(d_row[r][ib]);
                const uint4 wu = *reinterpret_cast<device const uint4*>(qs_row[r] + k_byte);
                const short4 w0v = short4(as_type<char4>(wu.x)), w1v = short4(as_type<char4>(wu.y));
                const short4 w2v = short4(as_type<char4>(wu.z)), w3v = short4(as_type<char4>(wu.w));
#pragma clang loop unroll(full)
                for (int t = 0; t < MAXR; ++t) {
                    const int4 p = int4(w0v * x0v[t]) + int4(w1v * x1v[t]) + int4(w2v * x2v[t]) + int4(w3v * x3v[t]);
                    sumf[t][r] = fma(dw * dx[t], float((p.x + p.y) + (p.z + p.w)), sumf[t][r]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const float dw = float(d_row[r][ib]);
                const uint4 wu = *reinterpret_cast<device const uint4*>(qs_row[r] + k_byte);
                const short4 w0v = short4(as_type<char4>(wu.x)), w1v = short4(as_type<char4>(wu.y));
                const short4 w2v = short4(as_type<char4>(wu.z)), w3v = short4(as_type<char4>(wu.w));
                for (int t = 0; t < rows; ++t) {
                    device const uchar* xb = x_ib + ulong(t) * xstride;
                    const float dx = float(*reinterpret_cast<device const half*>(xb));
                    const uint4 xu = uint4(*reinterpret_cast<device const packed_uint4*>(xb + 4u + q_off));
                    const int4 p = int4(w0v * short4(as_type<char4>(xu.x)))
                                 + int4(w1v * short4(as_type<char4>(xu.y)))
                                 + int4(w2v * short4(as_type<char4>(xu.z)))
                                 + int4(w3v * short4(as_type<char4>(xu.w)));
                    sumf[t][r] = fma(dw * dx, float((p.x + p.y) + (p.z + p.w)), sumf[t][r]);
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < MAXR; ++t) {
        if (t >= rows) break;
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            const float tot = simd_sum(sumf[t][r]);
            if (lane == 0u && o0 + r < no) out_y[ulong(t) * ystride + ulong(o0 + r)] = tot;
        }
    }
}

template [[host_name("poly_mulr2_q8_0_planar_fast_r2")]] kernel decltype(poly_mulr2_q8_0_planar_fast_t<2, 4, 2>) poly_mulr2_q8_0_planar_fast_t<2, 4, 2>;
template [[host_name("poly_mulr2_q8_0_planar_fast_r3")]] kernel decltype(poly_mulr2_q8_0_planar_fast_t<2, 2, 3>) poly_mulr2_q8_0_planar_fast_t<2, 2, 3>;
template [[host_name("poly_mulr2_q8_0_planar_fast_r4")]] kernel decltype(poly_mulr2_q8_0_planar_fast_t<2, 2, 4>) poly_mulr2_q8_0_planar_fast_t<2, 2, 4>;
template [[host_name("poly_mulr2_q8_0_planar_fast_r8")]] kernel decltype(poly_mulr2_q8_0_planar_fast_t<4, 1, 8>) poly_mulr2_q8_0_planar_fast_t<4, 1, 8>;

// =================================================================================================
// TileQ8_0_K8 & TileQ6K_N8 Pure-MSL Kernels (M1-M5 compatible, zero MPP dependency)
// =================================================================================================

// ---- 1. In-Place GPU Repack: GGUF block_q8_0 -> TileQ8_0_K8 (0 B extra VRAM, 0 B TGSM) ----
// Grid: {ceil(no * (ni/256) / 64), n_exp, 1}, Threads: 256 (8 simdgroups x 8 superblocks/sg).
// 4 consecutive lanes (q = lane & 3) in the same simdgroup read one 272B superblock via 2B-safe
// ushort loads, hit simdgroup_barrier(mem_device) unconditionally, and write coalesced uint4 + half2.
kernel void poly_repack_q8_0_k8_inplace(constant PlanarInplaceRepackArgs& a [[buffer(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const ulong nsb = ulong(a.ni >> 8);
    const ulong total_sb = ulong(a.no) * nsb;
    const ulong sb_idx = ulong(tg.x) * 64ul + ulong(tid >> 2u);
    const uint q = tid & 3u;
    const bool valid = (int(tg.y) < a.n_exp) && (sb_idx < total_sb);

    uint4 out_t[4];
    half2 out_d = half2(0.0h);
    device uchar* sb_ptr = nullptr;
    if (valid) {
        sb_ptr = static_cast<device uchar*>(a.ptr) + ulong(tg.y) * a.exp_stride_bytes + sb_idx * 272ul;
#pragma clang loop unroll(full)
        for (uint p = 0u; p < 4u; ++p) {
            device const uchar* b0 = sb_ptr + ulong(2u * p) * 34ul;
            device const uchar* b1 = b0 + 34ul;
            out_t[p] = uint4(
                rpk_rd32_u16(b0 + 2u + 4u * q),
                rpk_rd32_u16(b0 + 18u + 4u * q),
                rpk_rd32_u16(b1 + 2u + 4u * q),
                rpk_rd32_u16(b1 + 18u + 4u * q));
        }
        out_d = half2(*reinterpret_cast<device const half*>(sb_ptr + ulong(2u * q) * 34ul),
                      *reinterpret_cast<device const half*>(sb_ptr + ulong(2u * q + 1u) * 34ul));
    }

    simdgroup_barrier(mem_flags::mem_device);

    if (valid) {
        device uint4* dst = reinterpret_cast<device uint4*>(sb_ptr);
#pragma clang loop unroll(full)
        for (uint p = 0u; p < 4u; ++p) {
            dst[4u * p + q] = out_t[p];
        }
        reinterpret_cast<device half2*>(sb_ptr + 256ul)[q] = out_d;
    }
}

// ---- 2. In-Place GPU Repack: GGUF block_q6_K -> TileQ6K_N8 (0 B extra VRAM, nb <= 16 TGSM) ----
// Grid: {ceil(no / 8), n_exp, 1}, Threads: 256, dynamic TGSM = ceil16(min(8, no) * nb * 210 B).
// Each TG stages one 8-row stripe (or the canonical tail stripe) into TGSM and writes coalesced uint4.
kernel void poly_repack_q6_k_n8_inplace(constant PlanarInplaceRepackArgs& a [[buffer(0)]],
                                        threadgroup uchar* smem [[threadgroup(0)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const int row0 = int(tg.x) * 8;
    const int rows_in_stripe = min(8, max(0, a.no - row0));
    const int nb = a.ni >> 8;
    const bool valid = (int(tg.y) < a.n_exp) && (rows_in_stripe > 0);

    device uchar* stripe_ptr = nullptr;
    if (valid) {
        const ulong stripe_bytes = ulong(rows_in_stripe) * ulong(nb) * 210ul;
        stripe_ptr = static_cast<device uchar*>(a.ptr)
                   + ulong(tg.y) * a.exp_stride_bytes
                   + ulong(row0) * ulong(nb) * 210ul;
        if ((stripe_bytes & 15ul) == 0ul) {
            const uint n16 = uint(stripe_bytes >> 4u);
            device const uint4* src16 = reinterpret_cast<device const uint4*>(stripe_ptr);
            threadgroup uint4* dst16 = reinterpret_cast<threadgroup uint4*>(smem);
            for (uint i = tid; i < n16; i += 256u) {
                dst16[i] = src16[i];
            }
        } else {
            const uint n2 = uint(stripe_bytes >> 1u);
            device const ushort* src2 = reinterpret_cast<device const ushort*>(stripe_ptr);
            threadgroup ushort* dst2 = reinterpret_cast<threadgroup ushort*>(smem);
            for (uint i = tid; i < n2; i += 256u) {
                dst2[i] = src2[i];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    if (!valid) return;

    const uint r_cnt = uint(rows_in_stripe);
    const uint total_blocks = r_cnt * uint(nb);
    const uint total_words = total_blocks * 13u;

    for (uint bidx = tid; bidx < total_words; bidx += 256u) {
        const uint blk = bidx / 13u;
        const uint w = bidx - blk * 13u;
        const uint sb = blk / r_cnt;
        const uint tr = blk - sb * r_cnt;

        threadgroup const uchar* src_blk = smem + (ulong(tr) * ulong(nb) + ulong(sb)) * 210ul;
        uint4 val;
        if (w < 4u) {
            const uint q4 = w * 4u;
            val = uint4(rpk_rd32_tg_u16(src_blk +  0u + q4),
                        rpk_rd32_tg_u16(src_blk + 16u + q4),
                        rpk_rd32_tg_u16(src_blk + 32u + q4),
                        rpk_rd32_tg_u16(src_blk + 48u + q4));
        } else if (w < 8u) {
            const uint q4 = (w - 4u) * 4u;
            val = uint4(rpk_rd32_tg_u16(src_blk +  64u + q4),
                        rpk_rd32_tg_u16(src_blk +  80u + q4),
                        rpk_rd32_tg_u16(src_blk +  96u + q4),
                        rpk_rd32_tg_u16(src_blk + 112u + q4));
        } else if (w < 12u) {
            const uint q4 = (w - 8u) * 4u;
            val = uint4(rpk_rd32_tg_u16(src_blk + 128u + q4),
                        rpk_rd32_tg_u16(src_blk + 144u + q4),
                        rpk_rd32_tg_u16(src_blk + 160u + q4),
                        rpk_rd32_tg_u16(src_blk + 176u + q4));
        } else {
            val = uint4(rpk_rd32_tg_u16(src_blk + 192u),
                        rpk_rd32_tg_u16(src_blk + 196u),
                        rpk_rd32_tg_u16(src_blk + 200u),
                        rpk_rd32_tg_u16(src_blk + 204u));
        }

        device uint4* dst_body = (rows_in_stripe == 8)
            ? reinterpret_cast<device uint4*>(stripe_ptr + ulong(sb) * 1680ul + ulong(tr) * 208ul)
            : reinterpret_cast<device uint4*>(stripe_ptr + ulong(blk) * 208ul);
        dst_body[w] = val;
    }

    if (rows_in_stripe == 8) {
        for (uint sb = tid; sb < uint(nb); sb += 256u) {
            half4 d_lo, d_hi;
            d_lo.x = *reinterpret_cast<threadgroup const half*>(smem + (0ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_lo.y = *reinterpret_cast<threadgroup const half*>(smem + (1ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_lo.z = *reinterpret_cast<threadgroup const half*>(smem + (2ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_lo.w = *reinterpret_cast<threadgroup const half*>(smem + (3ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_hi.x = *reinterpret_cast<threadgroup const half*>(smem + (4ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_hi.y = *reinterpret_cast<threadgroup const half*>(smem + (5ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_hi.z = *reinterpret_cast<threadgroup const half*>(smem + (6ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            d_hi.w = *reinterpret_cast<threadgroup const half*>(smem + (7ul * ulong(nb) + ulong(sb)) * 210ul + 208ul);
            device half4* dst_d4 = reinterpret_cast<device half4*>(stripe_ptr + ulong(sb) * 1680ul + 1664ul);
            dst_d4[0] = d_lo;
            dst_d4[1] = d_hi;
        }
    } else {
        device half* dst_d = reinterpret_cast<device half*>(stripe_ptr + ulong(total_blocks) * 208ul);
        for (uint blk = tid; blk < total_blocks; blk += 256u) {
            const uint sb = blk / r_cnt;
            const uint tr = blk - sb * r_cnt;
            dst_d[blk] = *reinterpret_cast<threadgroup const half*>(
                smem + (ulong(tr) * ulong(nb) + ulong(sb)) * 210ul + 208ul);
        }
    }
}

// ---- 3. Coalesced FP16 Dequantization: TileQ8_0_K8 & TileQ6K_N8 -> FP16 [no, ni] ----

kernel void poly_dq_q8_0_k8(constant PlanarRepackArgs& a [[buffer(0)]],
                            uint gid [[thread_position_in_grid]]) {
    const ulong nsb = ulong(a.ni >> 8);
    const ulong total_words = ulong(a.no) * nsb * 16ul;
    if (ulong(gid) >= total_words) return;

    const ulong sb_global = ulong(gid) >> 4u;
    const uint word = gid & 15u;
    const uint p = word >> 2u;
    const uint q = word & 3u;

    device const uint4* tile = reinterpret_cast<device const uint4*>(
        static_cast<device const uchar*>(a.src) + sb_global * 272ul);
    const uint4 v = tile[word];
    device const half* d8 = reinterpret_cast<device const half*>(tile + 16);
    const half d0 = d8[2u * p];
    const half d1 = d8[2u * p + 1u];

    device half4* dst4 = reinterpret_cast<device half4*>(a.dst) + sb_global * 64ul;
    dst4[16u * p +       q] = half4(as_type<char4>(v.x)) * d0;
    dst4[16u * p +  4u + q] = half4(as_type<char4>(v.y)) * d0;
    dst4[16u * p +  8u + q] = half4(as_type<char4>(v.z)) * d1;
    dst4[16u * p + 12u + q] = half4(as_type<char4>(v.w)) * d1;
}

kernel void poly_dq_q6_k_n8(constant PlanarRepackArgs& a [[buffer(0)]],
                            uint gid [[thread_position_in_grid]]) {
    const int nb = a.ni >> 8;
    const ulong total = ulong(a.no) * ulong(nb) * 4ul;
    if (ulong(gid) >= total) return;

    const uint q = gid & 3u;
    const ulong blk_idx = ulong(gid) >> 2u;
    const int row = int(blk_idx / ulong(nb));
    const int sb = int(blk_idx - ulong(row) * ulong(nb));

    device const uchar* b_ptr = nullptr;
    device const uchar* d_ptr = nullptr;
    ulong b_step = 0ul, d_step = 0ul;
    rpk_q6_row_setup(static_cast<device const uchar*>(a.src), row, a.no, nb, sb, b_ptr, b_step, d_ptr, d_step);

    device const uint4* body = reinterpret_cast<device const uint4*>(b_ptr);
    const float d_f = float(*reinterpret_cast<device const half*>(d_ptr));
    const uint4 ql0 = body[q];
    const uint4 ql1 = body[4u + q];
    const uint4 qhp = body[8u + q];
    const uint4 sc  = body[12];

    device half4* dst4 = reinterpret_cast<device half4*>(a.dst) + blk_idx * 64ul;

    {
        const float4 ds_lo = float4(as_type<char4>(sc.x)) * d_f;
        const float4 ds_hi = float4(as_type<char4>(sc.y)) * d_f;
        dst4[ 0u + q] = half4((float4(as_type<uchar4>((ql0.x & 0x0F0F0F0Fu)        | ((qhp.x << 4u) & 0x30303030u))) - 32.0f) * ds_lo.x);
        dst4[ 4u + q] = half4((float4(as_type<uchar4>((ql0.y & 0x0F0F0F0Fu)        | ((qhp.y << 4u) & 0x30303030u))) - 32.0f) * ds_lo.y);
        dst4[ 8u + q] = half4((float4(as_type<uchar4>((ql0.z & 0x0F0F0F0Fu)        | ((qhp.x << 2u) & 0x30303030u))) - 32.0f) * ds_lo.z);
        dst4[12u + q] = half4((float4(as_type<uchar4>((ql0.w & 0x0F0F0F0Fu)        | ((qhp.y << 2u) & 0x30303030u))) - 32.0f) * ds_lo.w);
        dst4[16u + q] = half4((float4(as_type<uchar4>(((ql0.x >> 4u) & 0x0F0F0F0Fu) | (qhp.x & 0x30303030u)))       - 32.0f) * ds_hi.x);
        dst4[20u + q] = half4((float4(as_type<uchar4>(((ql0.y >> 4u) & 0x0F0F0F0Fu) | (qhp.y & 0x30303030u)))       - 32.0f) * ds_hi.y);
        dst4[24u + q] = half4((float4(as_type<uchar4>(((ql0.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.x >> 2u) & 0x30303030u))) - 32.0f) * ds_hi.z);
        dst4[28u + q] = half4((float4(as_type<uchar4>(((ql0.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.y >> 2u) & 0x30303030u))) - 32.0f) * ds_hi.w);
    }
    {
        const float4 ds_lo = float4(as_type<char4>(sc.z)) * d_f;
        const float4 ds_hi = float4(as_type<char4>(sc.w)) * d_f;
        dst4[32u + q] = half4((float4(as_type<uchar4>((ql1.x & 0x0F0F0F0Fu)        | ((qhp.z << 4u) & 0x30303030u))) - 32.0f) * ds_lo.x);
        dst4[36u + q] = half4((float4(as_type<uchar4>((ql1.y & 0x0F0F0F0Fu)        | ((qhp.w << 4u) & 0x30303030u))) - 32.0f) * ds_lo.y);
        dst4[40u + q] = half4((float4(as_type<uchar4>((ql1.z & 0x0F0F0F0Fu)        | ((qhp.z << 2u) & 0x30303030u))) - 32.0f) * ds_lo.z);
        dst4[44u + q] = half4((float4(as_type<uchar4>((ql1.w & 0x0F0F0F0Fu)        | ((qhp.w << 2u) & 0x30303030u))) - 32.0f) * ds_lo.w);
        dst4[48u + q] = half4((float4(as_type<uchar4>(((ql1.x >> 4u) & 0x0F0F0F0Fu) | (qhp.z & 0x30303030u)))       - 32.0f) * ds_hi.x);
        dst4[52u + q] = half4((float4(as_type<uchar4>(((ql1.y >> 4u) & 0x0F0F0F0Fu) | (qhp.w & 0x30303030u)))       - 32.0f) * ds_hi.y);
        dst4[56u + q] = half4((float4(as_type<uchar4>(((ql1.z >> 4u) & 0x0F0F0F0Fu) | ((qhp.z >> 2u) & 0x30303030u))) - 32.0f) * ds_hi.z);
        dst4[60u + q] = half4((float4(as_type<uchar4>(((ql1.w >> 4u) & 0x0F0F0F0Fu) | ((qhp.w >> 2u) & 0x30303030u))) - 32.0f) * ds_hi.w);
    }
}

// ---- 4. Single-Dispatch Deterministic Split-K GEMV Epilogue Helper ----
template <int NR, bool MOE>
static inline void rpk_gemv_epilogue(constant PlanarGemmF16Args& a,
                                     uint3 tg, ushort sg, ushort lane,
                                     int tg_o0, int o0, int e_idx, int m_row,
                                     thread const float (&acc)[NR],
                                     threadgroup float* s_own,
                                     threadgroup uint& s_arr) {
    float tot[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) tot[r] = simd_sum(acc[r]);

    if constexpr (MOE) {
        device float* y_out = static_cast<device float*>(a.y)
                            + (ulong(e_idx) * ulong(a.rows) + ulong(m_row)) * ulong(a.no);
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            if (lane == 0u && o0 + r < a.no) y_out[ulong(o0 + r)] = tot[r];
        }
        return;
    }

    device float* y_out = static_cast<device float*>(a.y) + ulong(m_row) * ulong(a.no);
    if (a.sk <= 1) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            if (lane == 0u && o0 + r < a.no) y_out[ulong(o0 + r)] = tot[r];
        }
        return;
    }

    const uint tile_idx = tg.z * uint(a.grid_x) + tg.x;
    const ulong tile_base = ulong(tile_idx) * ulong(a.sk) * ulong(4 * NR);
    coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(4 * NR);
    if (lane == 0u) {
#pragma clang loop unroll(full)
        for (int r = 0; r < NR; ++r) {
            const uint loc = uint(sg) * uint(NR) + uint(r);
            s_own[loc] = tot[r];
            p_slot[loc] = tot[r];
        }
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint tid = uint(sg) * 32u + uint(lane);
    if (tid == 0u) {
        s_arr = atomic_fetch_add_explicit(&a.tile_arrive[tile_idx], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_arr != uint(a.sk - 1)) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    if (tid < uint(4 * NR)) {
        const int col = tg_o0 + int(tid);
        if (col < a.no) {
            float sum = (int(tg.y) == 0) ? s_own[tid] : a.part_sk[tile_base + ulong(tid)];
            for (int s = 1; s < a.sk; ++s) {
                sum += (s == int(tg.y))
                           ? s_own[tid]
                           : a.part_sk[tile_base + ulong(s) * ulong(4 * NR) + ulong(tid)];
            }
            y_out[ulong(col)] = sum;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&a.tile_arrive[tile_idx], 0u, memory_order_relaxed);
    }
}

// ---- 5. M=1 (and non-Apple10 M=1..16 fallback) FP16 GEMV: TileQ8_0_K8 & Raw GGML Q8_0 ----
// Grid: {ceil(no / (4 * NR)), sk, rows}, Threads: 128 (4 simdgroups).
// 16 consecutive lanes read 16 contiguous uint4s (256 B) of one TileQ8_0_K8 superblock x 2 superblocks/iter.
template <int NR>
kernel void poly_gemv_q8_0_k8_f16_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int tg_o0 = int(tg.x) * (4 * NR);
    const int m_row = int(tg.z);
    if (tg_o0 >= a.no || m_row >= a.rows) return;
    const int o0 = tg_o0 + int(sg) * NR;

    threadgroup float s_own[4 * NR];
    threadgroup uint s_arr;

    const int nsb = a.ni >> 8;
    const int sb_start = (int(tg.y) * nsb) / a.sk;
    const int sb_end   = ((int(tg.y) + 1) * nsb) / a.sk;
    const ulong row_bytes = ulong(nsb) * 272ul;

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    device const half4* x4 = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.x) + ulong(m_row) * ulong(a.ni));

    const uint ix = uint(lane) >> 4u;    // 0..1 (2 superblocks in parallel)
    const uint ltid = uint(lane) & 15u;  // 0..15 (16 uint4 words per superblock)
    const uint p = ltid >> 2u;           // 0..3
    const uint q = ltid & 3u;            // 0..3

    float acc[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    if (o0 < a.no) {
        for (int sb = sb_start + int(ix); sb < sb_end; sb += 2) {
            device const half4* xb = x4 + ulong(sb) * 64ul + ulong(16u * p);
            const float4 x0a = float4(xb[      q]);
            const float4 x0b = float4(xb[ 4u + q]);
            const float4 x1a = float4(xb[ 8u + q]);
            const float4 x1b = float4(xb[12u + q]);
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const int row = o0 + r;
                if (row < a.no) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_base + ulong(row) * row_bytes + ulong(sb) * 272ul);
                    const uint4 v = tile[ltid];
                    device const half* d8 = reinterpret_cast<device const half*>(tile + 16);
                    const float d0 = float(d8[2u * p]);
                    const float d1 = float(d8[2u * p + 1u]);
                    const float4 p0 = fma(float4(as_type<char4>(v.y)), x0b, float4(as_type<char4>(v.x)) * x0a);
                    const float4 p1 = fma(float4(as_type<char4>(v.w)), x1b, float4(as_type<char4>(v.z)) * x1a);
                    acc[r] = fma(d0, (p0.x + p0.y) + (p0.z + p0.w),
                             fma(d1, (p1.x + p1.y) + (p1.z + p1.w), acc[r]));
                }
            }
        }
    }

    rpk_gemv_epilogue<NR, false>(a, tg, sg, lane, tg_o0, o0, 0, m_row, acc, s_own, s_arr);
}

template [[host_name("poly_gemv_q8_0_k8_f16_nr1")]] kernel decltype(poly_gemv_q8_0_k8_f16_t<1>) poly_gemv_q8_0_k8_f16_t<1>;
template [[host_name("poly_gemv_q8_0_k8_f16_nr2")]] kernel decltype(poly_gemv_q8_0_k8_f16_t<2>) poly_gemv_q8_0_k8_f16_t<2>;
template [[host_name("poly_gemv_q8_0_k8_f16_nr4")]] kernel decltype(poly_gemv_q8_0_k8_f16_t<4>) poly_gemv_q8_0_k8_f16_t<4>;

// Coalesced Q8_1-input GEMV for TileQ8_0_K8 (kind==0 single matrix, kind==9 multi-matrix count=1..8).
// Grid: {ceil(total_no / 4), 1, 1} (for kind==9: sum ceil(outputs[j]/1) -> ceil(sum/4)), Threads: 128 (4 SGs, 1 row/SG).
// 16 consecutive lanes read 16 contiguous uint4s (256 B) of one TileQ8_0_K8 superblock x 2 superblocks/iter.
template <int R>
kernel void poly_mmvq_q8_0_k8_q8_1_t(constant PlanarQ8Args& a [[buffer(0)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    device const uchar* w0 = nullptr;
    device const uchar* x0 = nullptr;
    device float* out_y = nullptr;
    int no = 0, o0 = 0;
    ulong xstride = 0ul, ystride = 0ul;
    if (!map_planar_group(a, group.x * 4u + sg, 1u, w0, x0, out_y, no, o0, xstride, ystride)) return;

    const int rows = a.rows;
    const int nsb = a.ni >> 8;
    const ulong row_bytes = ulong(nsb) * 272ul;
    device const uchar* wrow = w0 + ulong(o0) * row_bytes;

    const uint ix = lane >> 4u;
    const uint ltid = lane & 15u;
    const uint p = ltid >> 2u;
    const uint q = ltid & 3u;
    const ulong q_off_a = 4ul + ulong(4u * q);
    const ulong q_off_b = 20ul + ulong(4u * q);

    float acc[R];
#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;

    for (int sb = int(ix); sb < nsb; sb += 2) {
        device const uint4* tile = reinterpret_cast<device const uint4*>(wrow + ulong(sb) * 272ul);
        const uint4 v = tile[ltid];
        device const half* d8 = reinterpret_cast<device const half*>(tile + 16);
        const float d0 = float(d8[2u * p]);
        const float d1 = float(d8[2u * p + 1u]);
        const short4 w0a = short4(as_type<char4>(v.x));
        const short4 w0b = short4(as_type<char4>(v.y));
        const short4 w1a = short4(as_type<char4>(v.z));
        const short4 w1b = short4(as_type<char4>(v.w));
        const ulong blk0 = ulong(sb * 8 + int(2u * p));

#pragma clang loop unroll(full)
        for (int t = 0; t < R; ++t) {
            if (t >= rows) break;
            device const uchar* xb0 = x0 + ulong(t) * xstride + blk0 * 36ul;
            device const uchar* xb1 = xb0 + 36ul;
            const float dx0 = float(*reinterpret_cast<device const half*>(xb0));
            const float dx1 = float(*reinterpret_cast<device const half*>(xb1));
            const uint x0a = *reinterpret_cast<device const uint*>(xb0 + q_off_a);
            const uint x0b = *reinterpret_cast<device const uint*>(xb0 + q_off_b);
            const uint x1a = *reinterpret_cast<device const uint*>(xb1 + q_off_a);
            const uint x1b = *reinterpret_cast<device const uint*>(xb1 + q_off_b);
            const int4 p0 = int4(w0a * short4(as_type<char4>(x0a)))
                          + int4(w0b * short4(as_type<char4>(x0b)));
            const int4 p1 = int4(w1a * short4(as_type<char4>(x1a)))
                          + int4(w1b * short4(as_type<char4>(x1b)));
            acc[t] = fma(d0 * dx0, float((p0.x + p0.y) + (p0.z + p0.w)),
                     fma(d1 * dx1, float((p1.x + p1.y) + (p1.z + p1.w)), acc[t]));
        }
    }

#pragma clang loop unroll(full)
    for (int t = 0; t < R; ++t) {
        if (t >= rows) break;
        const float tot = simd_sum(acc[t]);
        if (lane == 0u && o0 < no) out_y[ulong(t) * ystride + ulong(o0)] = tot;
    }
}

template [[host_name("poly_mmvq_q8_0_k8_q8_1_r1")]] kernel decltype(poly_mmvq_q8_0_k8_q8_1_t<1>) poly_mmvq_q8_0_k8_q8_1_t<1>;
template [[host_name("poly_mmvq_q8_0_k8_q8_1_r2")]] kernel decltype(poly_mmvq_q8_0_k8_q8_1_t<2>) poly_mmvq_q8_0_k8_q8_1_t<2>;
template [[host_name("poly_mmvq_q8_0_k8_q8_1_r4")]] kernel decltype(poly_mmvq_q8_0_k8_q8_1_t<4>) poly_mmvq_q8_0_k8_q8_1_t<4>;
template [[host_name("poly_mmvq_q8_0_k8_q8_1_r8")]] kernel decltype(poly_mmvq_q8_0_k8_q8_1_t<8>) poly_mmvq_q8_0_k8_q8_1_t<8>;

template <int NR>
kernel void poly_gemv_raw_q8_0_f16_ref_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const int tg_o0 = int(tg.x) * (4 * NR);
    const int m_row = int(tg.z);
    if (tg_o0 >= a.no || m_row >= a.rows) return;
    const int o0 = tg_o0 + int(sg) * NR;

    threadgroup float s_own[4 * NR];
    threadgroup uint s_arr;

    const int nsb = a.ni >> 8;
    const int sb_start = (int(tg.y) * nsb) / a.sk;
    const int sb_end   = ((int(tg.y) + 1) * nsb) / a.sk;
    const ulong row_bytes = ulong(nsb) * 272ul;

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    device const half4* x4 = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.x) + ulong(m_row) * ulong(a.ni));

    const uint ix = uint(lane) >> 4u;
    const uint ltid = uint(lane) & 15u;
    const uint p = ltid >> 2u;
    const uint q = ltid & 3u;

    float acc[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    if (o0 < a.no) {
        for (int sb = sb_start + int(ix); sb < sb_end; sb += 2) {
            device const half4* xb = x4 + ulong(sb) * 64ul + ulong(16u * p);
            const float4 x0a = float4(xb[      q]);
            const float4 x0b = float4(xb[ 4u + q]);
            const float4 x1a = float4(xb[ 8u + q]);
            const float4 x1b = float4(xb[12u + q]);
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const int row = o0 + r;
                if (row < a.no) {
                    device const uchar* b0 = w_base + ulong(row) * row_bytes + ulong(sb) * 272ul + ulong(2u * p) * 34ul;
                    device const uchar* b1 = b0 + 34ul;
                    const float d0 = float(*reinterpret_cast<device const half*>(b0));
                    const float d1 = float(*reinterpret_cast<device const half*>(b1));
                    const uint v0a = rpk_rd32_u16(b0 + 2u + 4u * q);
                    const uint v0b = rpk_rd32_u16(b0 + 18u + 4u * q);
                    const uint v1a = rpk_rd32_u16(b1 + 2u + 4u * q);
                    const uint v1b = rpk_rd32_u16(b1 + 18u + 4u * q);
                    const float4 p0 = fma(float4(as_type<char4>(v0b)), x0b, float4(as_type<char4>(v0a)) * x0a);
                    const float4 p1 = fma(float4(as_type<char4>(v1b)), x1b, float4(as_type<char4>(v1a)) * x1a);
                    acc[r] = fma(d0, (p0.x + p0.y) + (p0.z + p0.w),
                             fma(d1, (p1.x + p1.y) + (p1.z + p1.w), acc[r]));
                }
            }
        }
    }

    rpk_gemv_epilogue<NR, false>(a, tg, sg, lane, tg_o0, o0, 0, m_row, acc, s_own, s_arr);
}

template [[host_name("poly_gemv_raw_q8_0_f16_ref_nr1")]] kernel decltype(poly_gemv_raw_q8_0_f16_ref_t<1>) poly_gemv_raw_q8_0_f16_ref_t<1>;
template [[host_name("poly_gemv_raw_q8_0_f16_ref_nr2")]] kernel decltype(poly_gemv_raw_q8_0_f16_ref_t<2>) poly_gemv_raw_q8_0_f16_ref_t<2>;
template [[host_name("poly_gemv_raw_q8_0_f16_ref_nr4")]] kernel decltype(poly_gemv_raw_q8_0_f16_ref_t<4>) poly_gemv_raw_q8_0_f16_ref_t<4>;

// ---- 6. M=1 (and non-Apple10 M=1..16 fallback) FP16 GEMV: TileQ6K_N8 & Raw GGML Q6_K ----
// Grid: {ceil(no / (4 * NR)), sk, MOE ? (n_active * rows) : rows}, Threads: 128 (4 simdgroups).
// 16 lanes/superblock (n6 in 0..1, is in 0..1, q in 0..3) x 2 superblocks/iter.

static inline float rpk_dot_q6k_n8_16lane(device const uint4* body, half d_h,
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

static inline float rpk_dot_q6k_raw_16lane(device const uchar* bl,
                                           uint n6, uint l0, uint is,
                                           float4 x0, float4 x1, float4 x2, float4 x3) {
    const float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
    const char4 c0 = as_type<char4>(rpk_rd32_u16(bl + 192u + 8u * n6));
    const char4 c1 = as_type<char4>(rpk_rd32_u16(bl + 196u + 8u * n6));
    const float4 sc_f = is ? float4(c0.y, c0.w, c1.y, c1.w) : float4(c0.x, c0.z, c1.x, c1.z);
    const uint ql0 = rpk_rd32_u16(bl + 64u * n6 + l0);
    const uint ql1 = rpk_rd32_u16(bl + 64u * n6 + 32u + l0);
    const uint qh  = rpk_rd32_u16(bl + 128u + 32u * n6 + l0);
    const uint q0 = (ql0 & 0x0F0F0F0Fu)         | ((qh << 4u) & 0x30303030u);
    const uint q1 = (ql1 & 0x0F0F0F0Fu)         | ((qh << 2u) & 0x30303030u);
    const uint q2 = ((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    const uint q3 = ((ql1 >> 4u) & 0x0F0F0F0Fu) | ((qh >> 2u) & 0x30303030u);

    const float4 p0 = (float4(as_type<uchar4>(q0)) - 32.0f) * x0;
    const float4 p1 = (float4(as_type<uchar4>(q1)) - 32.0f) * x1;
    const float4 p2 = (float4(as_type<uchar4>(q2)) - 32.0f) * x2;
    const float4 p3 = (float4(as_type<uchar4>(q3)) - 32.0f) * x3;
    const float4 av = float4((p0.x + p0.y) + (p0.z + p0.w),
                             (p1.x + p1.y) + (p1.z + p1.w),
                             (p2.x + p2.y) + (p2.z + p2.w),
                             (p3.x + p3.y) + (p3.z + p3.w));
    return d_f * dot(sc_f, av);
}

template <int NR, bool INDEXED, bool MOE>
kernel void poly_gemv_q6_k_n8_f16_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const int tg_o0 = int(tg.x) * (4 * NR);
    if (tg_o0 >= a.no) return;
    const int o0 = tg_o0 + int(sg) * NR;

    int e_idx = 0;
    int m_row = int(tg.z);
    if constexpr (MOE) {
        e_idx = int(tg.z) / a.rows;
        m_row = int(tg.z) - e_idx * a.rows;
        if (e_idx >= a.n_active) return;
    } else {
        if (m_row >= a.rows) return;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    if constexpr (MOE) {
        const int eid = static_cast<device const int*>(a.ids)[e_idx];
        if (eid < 0) {
            device float* y_out = static_cast<device float*>(a.y)
                                + (ulong(e_idx) * ulong(a.rows) + ulong(m_row)) * ulong(a.no);
            const uint tid = uint(sg) * 32u + uint(lane);
            if (tid < uint(4 * NR) && tg_o0 + int(tid) < a.no) {
                y_out[ulong(tg_o0 + int(tid))] = 0.0f;
            }
            return;
        }
        w_base += ulong(eid) * a.exp_stride_bytes;
    }

    threadgroup float s_own[MOE ? 1 : (4 * NR)];
    threadgroup uint s_arr;

    const int nb = a.ni >> 8;
    const int no_full = INDEXED ? a.no_full : a.no;
    const int sb_start = (int(tg.y) * nb) / a.sk;
    const int sb_end   = ((int(tg.y) + 1) * nb) / a.sk;

    const ulong x_off = (MOE && a.x_per_expert ? ulong(e_idx) * ulong(a.rows) : 0ul) + ulong(m_row);
    device const half4* x4 = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.x) + x_off * ulong(a.ni));

    const uint ix = uint(lane) >> 4u;
    const uint ltid = uint(lane) & 15u;
    const uint n6 = ltid >> 3u;
    const uint l4 = ltid & 7u;
    const uint is = l4 >> 2u;
    const uint q  = l4 & 3u;

    float acc[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    if (o0 < a.no) {
        const int full_rows = no_full & ~7;
        if (!INDEXED && (o0 + NR <= full_rows)) {
            // Fast full-stripe path: all NR rows share one 8-row TileQ6K_N8 stripe (o0 >> 3),
            // requiring only a single tile pointer with constant +3360 B stride (zero register pressure).
            const uint tr0 = uint(o0 & 7);
            device const uchar* tile = w_base + (ulong(o0 >> 3) * ulong(nb) + ulong(sb_start + int(ix))) * 1680ul;
            for (int sb = sb_start + int(ix); sb < sb_end; sb += 2) {
                device const half4* xb = x4 + ulong(sb) * 64ul + ulong(32u * n6);
                const float4 x0 = float4(xb[      l4]);
                const float4 x1 = float4(xb[ 8u + l4]);
                const float4 x2 = float4(xb[16u + l4]);
                const float4 x3 = float4(xb[24u + l4]);
                device const half* d_tile = reinterpret_cast<device const half*>(tile + 1664ul) + tr0;
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(tr0 + uint(r)) * 208ul);
                    acc[r] += rpk_dot_q6k_n8_16lane(body, d_tile[r], n6, is, q, x0, x1, x2, x3);
                }
                tile += 3360ul;
            }
        } else {
            device const uchar* b_ptr[NR];
            device const uchar* d_ptr[NR];
            ulong b_step[NR];
            ulong d_step[NR];
            bool rvalid[NR];
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const int out_col = o0 + r;
                int wrow = out_col;
                if constexpr (INDEXED) {
                    wrow = (out_col < a.no) ? static_cast<device const int*>(a.ids)[out_col] : -1;
                }
                rvalid[r] = (out_col < a.no) && (wrow >= 0) && (wrow < no_full);
                b_ptr[r] = w_base;
                d_ptr[r] = w_base;
                b_step[r] = 0ul;
                d_step[r] = 0ul;
                if (rvalid[r]) {
                    rpk_q6_row_setup(w_base, wrow, no_full, nb, sb_start + int(ix),
                                     b_ptr[r], b_step[r], d_ptr[r], d_step[r]);
                }
            }

            for (int sb = sb_start + int(ix); sb < sb_end; sb += 2) {
                device const half4* xb = x4 + ulong(sb) * 64ul + ulong(32u * n6);
                const float4 x0 = float4(xb[      l4]);
                const float4 x1 = float4(xb[ 8u + l4]);
                const float4 x2 = float4(xb[16u + l4]);
                const float4 x3 = float4(xb[24u + l4]);
#pragma clang loop unroll(full)
                for (int r = 0; r < NR; ++r) {
                    if (rvalid[r]) {
                        const half d_h = *reinterpret_cast<device const half*>(d_ptr[r]);
                        acc[r] += rpk_dot_q6k_n8_16lane(reinterpret_cast<device const uint4*>(b_ptr[r]),
                                                        d_h, n6, is, q, x0, x1, x2, x3);
                        b_ptr[r] += b_step[r] * 2ul;
                        d_ptr[r] += d_step[r] * 2ul;
                    }
                }
            }
        }
    }

    rpk_gemv_epilogue<NR, MOE>(a, tg, sg, lane, tg_o0, o0, e_idx, m_row, acc, s_own, s_arr);
}

template [[host_name("poly_gemv_q6_k_n8_f16_nr1")]]     kernel decltype(poly_gemv_q6_k_n8_f16_t<1, false, false>) poly_gemv_q6_k_n8_f16_t<1, false, false>;
template [[host_name("poly_gemv_q6_k_n8_f16_nr2")]]     kernel decltype(poly_gemv_q6_k_n8_f16_t<2, false, false>) poly_gemv_q6_k_n8_f16_t<2, false, false>;
template [[host_name("poly_gemv_q6_k_n8_f16_nr4")]]     kernel decltype(poly_gemv_q6_k_n8_f16_t<4, false, false>) poly_gemv_q6_k_n8_f16_t<4, false, false>;
template [[host_name("poly_gemv_q6_k_n8_f16_idx_nr1")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<1, true,  false>) poly_gemv_q6_k_n8_f16_t<1, true,  false>;
template [[host_name("poly_gemv_q6_k_n8_f16_idx_nr2")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<2, true,  false>) poly_gemv_q6_k_n8_f16_t<2, true,  false>;
template [[host_name("poly_gemv_q6_k_n8_f16_idx_nr4")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<4, true,  false>) poly_gemv_q6_k_n8_f16_t<4, true,  false>;
template [[host_name("poly_gemv_q6_k_n8_f16_moe_nr1")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<1, false, true>)  poly_gemv_q6_k_n8_f16_t<1, false, true>;
template [[host_name("poly_gemv_q6_k_n8_f16_moe_nr2")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<2, false, true>)  poly_gemv_q6_k_n8_f16_t<2, false, true>;
template [[host_name("poly_gemv_q6_k_n8_f16_moe_nr4")]] kernel decltype(poly_gemv_q6_k_n8_f16_t<4, false, true>)  poly_gemv_q6_k_n8_f16_t<4, false, true>;

// ---- 6b. TileQ6K_N8 Routed MoE Down with Q8_1 Input (M=1..3 / native_mmvq_ids fallback, pure MSL) ----
// Grid: {ceil(no / 32), count, 1}, Threads: 128 (4 simdgroups, each owns 1 full 8-row stripe).
struct PlanarIdsQ8_1Args {
    const device void* p[4];  // 0: table, 1: ids, 2: x_q8_1, 3: y
    ulong offset;
    ulong x_stride;
    ulong y_stride;
    int ni;
    int no;
    int count;
    int x_every;
};
static_assert(sizeof(PlanarIdsQ8_1Args) == 72, "PlanarIdsQ8_1Args size mismatch");

static inline float rpk_dot_q6k_n8_16lane_q8_1(device const uint4* body, half d_h,
                                               uint n6, uint is, uint q,
                                               device const uchar* x_sb) {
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

    const uint qb = 4u + 16u * is + 4u * q;
    const float dx0 = float(*reinterpret_cast<device const half*>(x_sb +   0ul));
    const float dx1 = float(*reinterpret_cast<device const half*>(x_sb +  36ul));
    const float dx2 = float(*reinterpret_cast<device const half*>(x_sb +  72ul));
    const float dx3 = float(*reinterpret_cast<device const half*>(x_sb + 108ul));
    const uint xu0 = *reinterpret_cast<device const uint*>(x_sb +   0ul + qb);
    const uint xu1 = *reinterpret_cast<device const uint*>(x_sb +  36ul + qb);
    const uint xu2 = *reinterpret_cast<device const uint*>(x_sb +  72ul + qb);
    const uint xu3 = *reinterpret_cast<device const uint*>(x_sb + 108ul + qb);

    const int4 w0 = int4(as_type<uchar4>(q0)) - 32;
    const int4 w1 = int4(as_type<uchar4>(q1)) - 32;
    const int4 w2 = int4(as_type<uchar4>(q2)) - 32;
    const int4 w3 = int4(as_type<uchar4>(q3)) - 32;
    const int4 x0 = int4(as_type<char4>(xu0));
    const int4 x1 = int4(as_type<char4>(xu1));
    const int4 x2 = int4(as_type<char4>(xu2));
    const int4 x3 = int4(as_type<char4>(xu3));

    const int s0 = (w0.x * x0.x + w0.y * x0.y) + (w0.z * x0.z + w0.w * x0.w);
    const int s1 = (w1.x * x1.x + w1.y * x1.y) + (w1.z * x1.z + w1.w * x1.w);
    const int s2 = (w2.x * x2.x + w2.y * x2.y) + (w2.z * x2.z + w2.w * x2.w);
    const int s3 = (w3.x * x3.x + w3.y * x3.y) + (w3.z * x3.z + w3.w * x3.w);

    const float sum = (sc_f.x * dx0 * float(s0) + sc_f.y * dx1 * float(s1))
                    + (sc_f.z * dx2 * float(s2) + sc_f.w * dx3 * float(s3));
    return float(d_h) * sum;
}

static inline void rpk_q6k_n8_stripe_q8_1(device const uchar* w_base,
                                          device const uchar* x_row,
                                          device float* y_row,
                                          int stripe_row0,
                                          int ni,
                                          int no,
                                          ushort lane) {
    const int nb = ni >> 8;
    const uint ix   = uint(lane) >> 4u;
    const uint ltid = uint(lane) & 15u;
    const uint n6   = ltid >> 3u;
    const uint l4   = ltid & 7u;
    const uint is   = l4 >> 2u;
    const uint q    = l4 & 3u;

    float acc[8];
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;

    if (stripe_row0 + 8 <= (no & ~7)) {
        device const uchar* tile = w_base + (ulong(stripe_row0 >> 3) * ulong(nb) + ulong(ix)) * 1680ul;
        for (int sb = int(ix); sb < nb; sb += 2) {
            device const uchar* x_sb = x_row + ulong(8 * sb + int(4u * n6)) * 36ul;
            device const half* d_tile = reinterpret_cast<device const half*>(tile + 1664ul);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                device const uint4* body = reinterpret_cast<device const uint4*>(tile + ulong(r) * 208ul);
                acc[r] += rpk_dot_q6k_n8_16lane_q8_1(body, d_tile[r], n6, is, q, x_sb);
            }
            tile += 3360ul;
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            if (stripe_row0 + r < no) {
                device const uchar* bp = nullptr;
                device const uchar* dp = nullptr;
                ulong bs = 0ul, ds = 0ul;
                rpk_q6_row_setup(w_base, stripe_row0 + r, no, nb, int(ix), bp, bs, dp, ds);
                for (int sb = int(ix); sb < nb; sb += 2) {
                    device const uchar* x_sb = x_row + ulong(8 * sb + int(4u * n6)) * 36ul;
                    const half d_h = *reinterpret_cast<device const half*>(dp);
                    acc[r] += rpk_dot_q6k_n8_16lane_q8_1(reinterpret_cast<device const uint4*>(bp),
                                                         d_h, n6, is, q, x_sb);
                    bp += bs * 2ul;
                    dp += ds * 2ul;
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) {
        const float tot = simd_sum(acc[r]);
        if (lane == 0u && stripe_row0 + r < no) y_row[r] = tot;
    }
}

kernel void poly_mul_q6_k_n8_ids_q8_1(constant PlanarIdsQ8_1Args& a [[buffer(0)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const int c = int(tg.y);
    if (c >= a.count) return;
    const int stripe_row0 = int(tg.x) * 32 + int(sg) * 8;
    if (stripe_row0 >= a.no) return;

    const int eid = static_cast<device const int*>(a.p[1])[c];
    device float* y_row = static_cast<device float*>(const_cast<device void*>(a.p[3]))
                        + ulong(c) * a.y_stride + ulong(stripe_row0);
    if (eid < 0) {
        if (lane < 8u && stripe_row0 + int(lane) < a.no) {
            y_row[lane] = 0.0f;
        }
        return;
    }

    device const uchar* w_base = static_cast<device const uchar* device const*>(a.p[0])[eid] + a.offset;
    const int x_idx = (a.x_every > 1) ? (c / a.x_every) : c;
    device const uchar* x_row = static_cast<device const uchar*>(a.p[2]) + ulong(x_idx) * a.x_stride;

    rpk_q6k_n8_stripe_q8_1(w_base, x_row, y_row, stripe_row0, a.ni, a.no, lane);
}

// ---- 6c. TileQ6K_N8 Direct & Multi-Slot Q8_1 GEMV (native_mmvq / native_mmvq_slots, pure MSL) ----
// Grid: {ceil(no / 32), rows (or count), 1}, Threads: 128 (4 simdgroups, each owns 1 full 8-row stripe).
kernel void poly_mul_q6_k_n8_mmvq_q8_1(constant PlanarQ8Args& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    const int row_m = int(tg.y);
    if (row_m >= a.rows) return;
    const int stripe_row0 = int(tg.x) * 32 + int(sg) * 8;
    if (stripe_row0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar*>(a.p[0]);
    device const uchar* x_row  = static_cast<device const uchar*>(a.p[1]) + ulong(row_m) * a.xstride;
    device float* y_row        = static_cast<device float*>(const_cast<device void*>(a.p[2]))
                               + ulong(row_m) * a.ystride + ulong(stripe_row0);
    rpk_q6k_n8_stripe_q8_1(w_base, x_row, y_row, stripe_row0, a.ni, a.no, lane);
}

kernel void poly_mul_q6_k_n8_mmvq_slots_q8_1(constant PlanarQ8Args& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const int s = int(tg.y);
    if (s >= a.count) return;
    const int stripe_row0 = int(tg.x) * 32 + int(sg) * 8;
    if (stripe_row0 >= a.no) return;

    device const uchar* w_base = static_cast<device const uchar*>(a.p[3 * s + 0]);
    device const uchar* x_row  = static_cast<device const uchar*>(a.p[3 * s + 1]);
    device float* y_row        = static_cast<device float*>(const_cast<device void*>(a.p[3 * s + 2]))
                               + ulong(stripe_row0);
    rpk_q6k_n8_stripe_q8_1(w_base, x_row, y_row, stripe_row0, a.ni, a.no, lane);
}

template <int NR, bool MOE>
kernel void poly_gemv_raw_q6_k_f16_ref_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const int tg_o0 = int(tg.x) * (4 * NR);
    if (tg_o0 >= a.no) return;
    const int o0 = tg_o0 + int(sg) * NR;

    int e_idx = 0;
    int m_row = int(tg.z);
    if constexpr (MOE) {
        e_idx = int(tg.z) / a.rows;
        m_row = int(tg.z) - e_idx * a.rows;
        if (e_idx >= a.n_active) return;
    } else {
        if (m_row >= a.rows) return;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    if constexpr (MOE) {
        const int eid = static_cast<device const int*>(a.ids)[e_idx];
        if (eid < 0) {
            device float* y_out = static_cast<device float*>(a.y)
                                + (ulong(e_idx) * ulong(a.rows) + ulong(m_row)) * ulong(a.no);
            const uint tid = uint(sg) * 32u + uint(lane);
            if (tid < uint(4 * NR) && tg_o0 + int(tid) < a.no) {
                y_out[ulong(tg_o0 + int(tid))] = 0.0f;
            }
            return;
        }
        w_base += ulong(eid) * a.exp_stride_bytes;
    }

    threadgroup float s_own[MOE ? 1 : (4 * NR)];
    threadgroup uint s_arr;

    const int nb = a.ni >> 8;
    const ulong row_bytes = ulong(nb) * 210ul;
    const int sb_start = (int(tg.y) * nb) / a.sk;
    const int sb_end   = ((int(tg.y) + 1) * nb) / a.sk;

    const ulong x_off = (MOE && a.x_per_expert ? ulong(e_idx) * ulong(a.rows) : 0ul) + ulong(m_row);
    device const half4* x4 = reinterpret_cast<device const half4*>(
        static_cast<device const half*>(a.x) + x_off * ulong(a.ni));

    const uint ix = uint(lane) >> 4u;
    const uint ltid = uint(lane) & 15u;
    const uint n6 = ltid >> 3u;
    const uint l4 = ltid & 7u;
    const uint l0 = 4u * l4;
    const uint is = l4 >> 2u;

    float acc[NR];
#pragma clang loop unroll(full)
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    if (o0 < a.no) {
        for (int sb = sb_start + int(ix); sb < sb_end; sb += 2) {
            device const half4* xb = x4 + ulong(sb) * 64ul + ulong(32u * n6);
            const float4 x0 = float4(xb[      l4]);
            const float4 x1 = float4(xb[ 8u + l4]);
            const float4 x2 = float4(xb[16u + l4]);
            const float4 x3 = float4(xb[24u + l4]);
#pragma clang loop unroll(full)
            for (int r = 0; r < NR; ++r) {
                const int row = o0 + r;
                if (row < a.no) {
                    device const uchar* bl = w_base + ulong(row) * row_bytes + ulong(sb) * 210ul;
                    acc[r] += rpk_dot_q6k_raw_16lane(bl, n6, l0, is, x0, x1, x2, x3);
                }
            }
        }
    }

    rpk_gemv_epilogue<NR, MOE>(a, tg, sg, lane, tg_o0, o0, e_idx, m_row, acc, s_own, s_arr);
}

template [[host_name("poly_gemv_raw_q6_k_f16_ref_nr1")]]     kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<1, false>) poly_gemv_raw_q6_k_f16_ref_t<1, false>;
template [[host_name("poly_gemv_raw_q6_k_f16_ref_nr2")]]     kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<2, false>) poly_gemv_raw_q6_k_f16_ref_t<2, false>;
template [[host_name("poly_gemv_raw_q6_k_f16_ref_nr4")]]     kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<4, false>) poly_gemv_raw_q6_k_f16_ref_t<4, false>;
template [[host_name("poly_gemv_raw_q6_k_f16_moe_ref_nr1")]] kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<1, true>)  poly_gemv_raw_q6_k_f16_ref_t<1, true>;
template [[host_name("poly_gemv_raw_q6_k_f16_moe_ref_nr2")]] kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<2, true>)  poly_gemv_raw_q6_k_f16_ref_t<2, true>;
template [[host_name("poly_gemv_raw_q6_k_f16_moe_ref_nr4")]] kernel decltype(poly_gemv_raw_q6_k_f16_ref_t<4, true>)  poly_gemv_raw_q6_k_f16_ref_t<4, true>;

#else  // POLY_REPACK_A10

// =================================================================================================
// Apple10 Metal 4 MPP matmul2d<16, 16, 32> COOP_K4 Kernels (M = 2..16)
// Compiled ONLY into "poly_repack_a10" on Apple10 GPUs with COOP_K4 support.
// =================================================================================================

template <int K_SG, bool MOE>
static inline void rpk_a10_epilogue(constant PlanarGemmF16Args& a,
                                    uint3 tg, ushort sg, ushort lane,
                                    int n0, int e_idx,
                                    threadgroup float (&red)[K_SG][256],
                                    threadgroup uint& s_arr) {
    constexpr int TN = 16;
    constexpr int TM_TN = 256;
    const int rows = a.rows;
    const int tot_el = rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (MOE) {
        device float* dst_out = static_cast<device float*>(a.y)
                              + ulong(e_idx) * ulong(rows) * ulong(a.no);
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
        return;
    }

    device float* dst_out = static_cast<device float*>(a.y);
    if (a.sk <= 1) {
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
        return;
    }

    const uint tile_idx = tg.x;
    const ulong tile_base = ulong(tile_idx) * ulong(a.sk) * ulong(TM_TN);
    coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(TM_TN);

    for (int it = tid; it < tot_el; it += NTH) {
        float sum = red[0][it];
#pragma clang loop unroll(full)
        for (int s = 1; s < K_SG; ++s) sum += red[s][it];
        red[0][it] = sum;
        p_slot[it] = sum;
    }

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0) {
        s_arr = atomic_fetch_add_explicit(&a.tile_arrive[tile_idx], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_arr != uint(a.sk - 1)) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    for (int it = tid; it < tot_el; it += NTH) {
        const int r = it >> 4;
        const int f = it & 15;
        if (n0 + f < a.no) {
            float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + ulong(it)];
            for (int s = 1; s < a.sk; ++s) {
                sum += (s == int(tg.y))
                           ? red[0][it]
                           : a.part_sk[tile_base + ulong(s) * ulong(TM_TN) + ulong(it)];
            }
            dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        atomic_store_explicit(&a.tile_arrive[tile_idx], 0u, memory_order_relaxed);
    }
}

// ---- 1. TileQ8_0_K8 Apple10 COOP_K4 matmul2d<16, 16, 32> ----
// Grid: {ceil(no / 16), sk, 1}, Threads: K_SG * 32.
// When sk > 1, performs single-dispatch deterministic cross-TG Split-K reduction via part_sk + tile_arrive.
template <int K_SG>
kernel void poly_a10_q8_0_k8_gemm_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    const int rows = a.rows;
    const int nsb = a.ni >> 8;
    const ulong row_bytes = ulong(nsb) * 272ul;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x)),
        dextents<int32_t, 2>(a.ni, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const bool v0 = (ncol0 < a.no);
        const bool v1 = (ncol1 < a.no);
        device const uchar* wrow0 = v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base;
        device const uchar* wrow1 = v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base;

#define RPK_A10_Q8K8_PAIR(SB, P, D0A, D0B, D1A, D1B) \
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

        if (nsb == 1 && K_SG == 2 && a.sk == 1) {
            device const uint4* t0 = reinterpret_cast<device const uint4*>(wrow0);
            device const uint4* t1 = reinterpret_cast<device const uint4*>(wrow1);
            if (sg == 0) {
                const half4 d0_lo = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[0] : half4(0.0h);
                const half4 d1_lo = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[0] : half4(0.0h);
                RPK_A10_Q8K8_PAIR(0, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                RPK_A10_Q8K8_PAIR(0, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
            } else {
                const half4 d0_hi = v0 ? reinterpret_cast<device const half4*>(t0 + 16)[1] : half4(0.0h);
                const half4 d1_hi = v1 ? reinterpret_cast<device const half4*>(t1 + 16)[1] : half4(0.0h);
                RPK_A10_Q8K8_PAIR(0, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                RPK_A10_Q8K8_PAIR(0, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
            }
        } else {
            const int sb_start = (split_id * nsb) / total_splits;
            const int sb_end   = ((split_id + 1) * nsb) / total_splits;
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
                RPK_A10_Q8K8_PAIR(sb, 0, d0_lo.x, d0_lo.y, d1_lo.x, d1_lo.y)
                RPK_A10_Q8K8_PAIR(sb, 1, d0_lo.z, d0_lo.w, d1_lo.z, d1_lo.w)
                RPK_A10_Q8K8_PAIR(sb, 2, d0_hi.x, d0_hi.y, d1_hi.x, d1_hi.y)
                RPK_A10_Q8K8_PAIR(sb, 3, d0_hi.z, d0_hi.w, d1_hi.z, d1_hi.w)
            }
        }
#undef RPK_A10_Q8K8_PAIR
    } else {
        const int n_blks = a.ni >> 5;
        const int b_start = (split_id * n_blks) / total_splits;
        const int b_end   = ((split_id + 1) * n_blks) / total_splits;
        for (int blk = b_start; blk < b_end; ++blk) {
            const int sb = blk >> 3;
            const uint p = uint(blk & 7) >> 1u;
            const uint odd = uint(blk) & 1u;
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < a.no) {
                    device const uint4* tile = reinterpret_cast<device const uint4*>(
                        w_base + ulong(n_col) * row_bytes + ulong(sb) * 272ul);
                    const uint q = uint(ix[0]) >> 2u;
                    const uint4 u = tile[4u * p + q];
                    const half d = reinterpret_cast<device const half*>(tile + 16)[blk & 7];
                    w0 = half4(as_type<char4>(odd ? u.z : u.x)) * d;
                    w1 = half4(as_type<char4>(odd ? u.w : u.y)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(blk << 5, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint s_arr;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    rpk_a10_epilogue<K_SG, false>(a, tg, sg, lane, n0, 0, red, s_arr);
}

template [[host_name("poly_a10_q8_0_k8_gemm_k2")]] kernel decltype(poly_a10_q8_0_k8_gemm_t<2>) poly_a10_q8_0_k8_gemm_t<2>;
template [[host_name("poly_a10_q8_0_k8_gemm_k4")]] kernel decltype(poly_a10_q8_0_k8_gemm_t<4>) poly_a10_q8_0_k8_gemm_t<4>;
template [[host_name("poly_a10_q8_0_k8_gemm_k8")]] kernel decltype(poly_a10_q8_0_k8_gemm_t<8>) poly_a10_q8_0_k8_gemm_t<8>;

// ---- 2. Apples-to-Apples Raw GGML Q8_0 Apple10 COOP_K4 Baseline ----
template <int K_SG>
kernel void poly_a10_raw_q8_0_gemm_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    const int rows = a.rows;
    const int n_blks = a.ni >> 5;
    const ulong row_bytes = ulong(n_blks) * 34ul;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int b_start = (split_id * n_blks) / total_splits;
    const int b_end   = ((split_id + 1) * n_blks) / total_splits;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        const_cast<device half*>(static_cast<device const half*>(a.x)),
        dextents<int32_t, 2>(a.ni, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        const uint l0 = uint(ix0[0]);
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < a.no);
        const bool v1 = (ncol1 < a.no);
        device const uchar* bl0 = (v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base) + ulong(b_start) * 34ul;
        device const uchar* bl1 = (v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base) + ulong(b_start) * 34ul;

        for (int blk = b_start; blk < b_end; ++blk) {
            half4 w0a = half4(0.0h), w0b = half4(0.0h);
            half4 w1a = half4(0.0h), w1b = half4(0.0h);
            if (v0) {
                const half d = *reinterpret_cast<device const half*>(bl0);
                const uint va = rpk_rd32_u16(bl0 + 2u + l0);
                const uint vb = rpk_rd32_u16(bl0 + 18u + l0);
                w0a = half4(as_type<char4>(va)) * d;
                w0b = half4(as_type<char4>(vb)) * d;
            }
            if (v1) {
                const half d = *reinterpret_cast<device const half*>(bl1);
                const uint va = rpk_rd32_u16(bl1 + 2u + l1);
                const uint vb = rpk_rd32_u16(bl1 + 18u + l1);
                w1a = half4(as_type<char4>(va)) * d;
                w1b = half4(as_type<char4>(vb)) * d;
            }
            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
            auto mA = tX.slice(blk << 5, 0);
            op.run(mA, rw, acc);
            bl0 += 34ul;
            bl1 += 34ul;
        }
    } else {
        for (int blk = b_start; blk < b_end; ++blk) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < a.no) {
                    device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(blk) * 34ul;
                    const half d = *reinterpret_cast<device const half*>(bl);
                    const uint va = rpk_rd32_u16(bl + 2u + uint(ix[0]));
                    const uint vb = rpk_rd32_u16(bl + 18u + uint(ix[0]));
                    w0 = half4(as_type<char4>(va)) * d;
                    w1 = half4(as_type<char4>(vb)) * d;
                }
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(blk << 5, 0);
            op.run(mA, rw, acc);
        }
    }

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint s_arr;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    rpk_a10_epilogue<K_SG, false>(a, tg, sg, lane, n0, 0, red, s_arr);
}

template [[host_name("poly_a10_raw_q8_0_gemm_k2")]] kernel decltype(poly_a10_raw_q8_0_gemm_t<2>) poly_a10_raw_q8_0_gemm_t<2>;
template [[host_name("poly_a10_raw_q8_0_gemm_k4")]] kernel decltype(poly_a10_raw_q8_0_gemm_t<4>) poly_a10_raw_q8_0_gemm_t<4>;
template [[host_name("poly_a10_raw_q8_0_gemm_k8")]] kernel decltype(poly_a10_raw_q8_0_gemm_t<8>) poly_a10_raw_q8_0_gemm_t<8>;

// ---- 3. TileQ6K_N8 Apple10 COOP_K4 matmul2d<16, 16, 32> (Dense, Indexed, MoE, TM32) ----
// Grid: {ceil(no / 16), sk, MOE ? n_active : 1}, Threads: K_SG * 32.
// When TM32 == true, processes rows 17..32 in a single weight pass using two 16x16 accumulators (sk forced 1).
template <int K_SG, bool INDEXED, bool MOE, bool TM32 = false>
kernel void poly_a10_q6_k_n8_gemm_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    const int e_idx = MOE ? int(tg.z) : 0;
    if constexpr (MOE) {
        if (e_idx >= a.n_active) return;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    if constexpr (MOE) {
        const int eid = static_cast<device const int*>(a.ids)[e_idx];
        if (eid < 0) {
            device float* dst_out = static_cast<device float*>(a.y)
                                  + ulong(e_idx) * ulong(a.rows) * ulong(a.no);
            const int tot_el = a.rows * TN;
            const int tid = int(sg) * 32 + int(lane);
            constexpr int NTH = K_SG * 32;
            for (int it = tid; it < tot_el; it += NTH) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = 0.0f;
            }
            return;
        }
        w_base += ulong(eid) * a.exp_stride_bytes;
    }

    const int rows = a.rows;
    const int rows0 = TM32 ? TM : rows;
    const int rows1 = TM32 ? max(1, rows - TM) : 1;
    const int nb = a.ni >> 8;
    const int no_full = INDEXED ? a.no_full : a.no;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;

    int sb_start = 0, sb_end = nb;
    bool do_n0 = true, do_n1 = true;
    if (nb == 1 && K_SG == 2 && a.sk == 1) {
        sb_start = 0;
        sb_end = 1;
        do_n0 = (sg == 0);
        do_n1 = (sg == 1);
    } else {
        sb_start = (split_id * nb) / total_splits;
        sb_end   = ((split_id + 1) * nb) / total_splits;
    }

    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x))
                       + (MOE && a.x_per_expert ? ulong(e_idx) * ulong(rows) * ulong(a.ni) : 0ul);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_ptr, dextents<int32_t, 2>(a.ni, rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        x_ptr + (TM32 ? ulong(TM) * ulong(a.ni) : 0ul), dextents<int32_t, 2>(a.ni, rows1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    if constexpr (TM32) {
        for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int col0 = n0 + ix0[1];
        const int col1 = n0 + ix1[1];
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;

        int wrow0 = col0;
        int wrow1 = col1;
        if constexpr (INDEXED) {
            wrow0 = (col0 < a.no) ? static_cast<device const int*>(a.ids)[col0] : -1;
            wrow1 = (col1 < a.no) ? static_cast<device const int*>(a.ids)[col1] : -1;
        }
        const bool v0 = (col0 < a.no) && (wrow0 >= 0) && (wrow0 < no_full);
        const bool v1 = (col1 < a.no) && (wrow1 >= 0) && (wrow1 < no_full);

#define RPK_A10_Q6_STEP(N6, QD, QL0A, QL0B, QH0A, QH0B, QL1A, QL1B, QH1A, QH1B, DS0A, DS0B, DS1A, DS1B) \
        { \
            half4 w0a, w0b, w1a, w1b; \
            rpk_decode_q6_pair_h<QD>(QL0A, QL0B, QH0A, QH0B, DS0A, DS0B, w0a, w0b); \
            rpk_decode_q6_pair_h<QD>(QL1A, QL1B, QH1A, QH1B, DS1A, DS1B, w1a, w1b); \
            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            const int k_s = (sb << 8) + ((N6) << 7) + ((QD) << 5); \
            auto mA = tX.slice(k_s, 0); \
            op.run(mA, rw, acc); \
            if constexpr (TM32) { \
                auto mA1 = tX1.slice(k_s, 0); \
                op.run(mA1, rw, acc1); \
            } \
        }

        const int full_rows = no_full & ~7;
        if (!INDEXED && (n0 + TN <= full_rows)) {
            // Fast full-stripe path: constant +1680 B tile stride, only 2 base pointers (zero stride regs).
            const uint tr0 = uint(wrow0 & 7);
            const uint tr1 = uint(wrow1 & 7);
            device const uchar* tile0 = w_base + (ulong(wrow0 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
            device const uchar* tile1 = w_base + (ulong(wrow1 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = float(*reinterpret_cast<device const half*>(tile0 + 1664ul + ulong(tr0) * 2ul));
                const float d1_f = float(*reinterpret_cast<device const half*>(tile1 + 1664ul + ulong(tr1) * 2ul));
                device const uint4* body0 = reinterpret_cast<device const uint4*>(tile0 + ulong(tr0) * 208ul);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(tile1 + ulong(tr1) * 208ul);
                const uint4 sc0 = body0[12];
                const uint4 sc1 = body1[12];
                const uint4 qh0 = body0[8u + q0];
                const uint4 qh1 = body1[8u + q1];

                if (do_n0) {
                    const uint4 ql0 = body0[q0];
                    const uint4 ql1 = body1[q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    RPK_A10_Q6_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                if (do_n1) {
                    const uint4 ql0 = body0[4u + q0];
                    const uint4 ql1 = body1[4u + q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    RPK_A10_Q6_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                tile0 += 1680ul;
                tile1 += 1680ul;
            }
        } else {
            device const uchar* b0_ptr = w_base;
            device const uchar* d0_ptr = w_base;
            ulong b0_step = 0ul, d0_step = 0ul;
            if (v0) rpk_q6_row_setup(w_base, wrow0, no_full, nb, sb_start, b0_ptr, b0_step, d0_ptr, d0_step);

            device const uchar* b1_ptr = w_base;
            device const uchar* d1_ptr = w_base;
            ulong b1_step = 0ul, d1_step = 0ul;
            if (v1) rpk_q6_row_setup(w_base, wrow1, no_full, nb, sb_start, b1_ptr, b1_step, d1_ptr, d1_step);

            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = v0 ? float(*reinterpret_cast<device const half*>(d0_ptr)) : 0.0f;
                const float d1_f = v1 ? float(*reinterpret_cast<device const half*>(d1_ptr)) : 0.0f;
                device const uint4* body0 = reinterpret_cast<device const uint4*>(b0_ptr);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(b1_ptr);
                const uint4 sc0 = v0 ? body0[12] : uint4(0u);
                const uint4 sc1 = v1 ? body1[12] : uint4(0u);
                const uint4 qh0 = v0 ? body0[8u + q0] : uint4(0u);
                const uint4 qh1 = v1 ? body1[8u + q1] : uint4(0u);

                if (do_n0) {
                    const uint4 ql0 = v0 ? body0[q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    RPK_A10_Q6_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                if (do_n1) {
                    const uint4 ql0 = v0 ? body0[4u + q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[4u + q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    RPK_A10_Q6_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                b0_ptr += b0_step; d0_ptr += d0_step;
                b1_ptr += b1_step; d1_ptr += d1_step;
            }
        }
#undef RPK_A10_Q6_STEP
    } else {
        for (int sb = sb_start; sb < sb_end; ++sb) {
            for (int n6 = 0; n6 < 2; ++n6) {
                if ((n6 == 0 && !do_n0) || (n6 == 1 && !do_n1)) continue;
                for (int qd = 0; qd < 4; ++qd) {
                    const int k0 = (sb << 8) + (n6 << 7) + (qd << 5);
#pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < half_cap; i += 4) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int col = n0 + ix[1];
                        int wrow = col;
                        if constexpr (INDEXED) {
                            wrow = (col < a.no) ? static_cast<device const int*>(a.ids)[col] : -1;
                        }
                        half4 w0 = half4(0.0h), w1 = half4(0.0h);
                        if (col < a.no && wrow >= 0 && wrow < no_full) {
                            device const uchar* bp = nullptr;
                            device const uchar* dp = nullptr;
                            ulong bs = 0ul, ds = 0ul;
                            rpk_q6_row_setup(w_base, wrow, no_full, nb, sb, bp, bs, dp, ds);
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
                    if constexpr (TM32) {
                        auto mA1 = tX1.slice(k0, 0);
                        op.run(mA1, rw, acc1);
                    }
                }
            }
        }
    }

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint s_arr;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (TM32) {
        device float* dst_out = static_cast<device float*>(a.y);
        const int tid = int(sg) * 32 + int(lane);
        constexpr int NTH = K_SG * 32;
        for (int it = tid; it < TM * TN; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rem_rows = max(0, rows - TM);
        const int tot_el1 = rem_rows * TN;
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(TM + r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        rpk_a10_epilogue<K_SG, MOE>(a, tg, sg, lane, n0, e_idx, red, s_arr);
    }
}

template [[host_name("poly_a10_q6_k_n8_gemm_k2")]]          kernel decltype(poly_a10_q6_k_n8_gemm_t<2, false, false, false>) poly_a10_q6_k_n8_gemm_t<2, false, false, false>;
template [[host_name("poly_a10_q6_k_n8_gemm_k4")]]          kernel decltype(poly_a10_q6_k_n8_gemm_t<4, false, false, false>) poly_a10_q6_k_n8_gemm_t<4, false, false, false>;
template [[host_name("poly_a10_q6_k_n8_gemm_idx_k2")]]      kernel decltype(poly_a10_q6_k_n8_gemm_t<2, true,  false, false>) poly_a10_q6_k_n8_gemm_t<2, true,  false, false>;
template [[host_name("poly_a10_q6_k_n8_gemm_idx_k4")]]      kernel decltype(poly_a10_q6_k_n8_gemm_t<4, true,  false, false>) poly_a10_q6_k_n8_gemm_t<4, true,  false, false>;
template [[host_name("poly_a10_q6_k_n8_gemm_moe_k2")]]      kernel decltype(poly_a10_q6_k_n8_gemm_t<2, false, true,  false>) poly_a10_q6_k_n8_gemm_t<2, false, true,  false>;
template [[host_name("poly_a10_q6_k_n8_gemm_moe_k4")]]      kernel decltype(poly_a10_q6_k_n8_gemm_t<4, false, true,  false>) poly_a10_q6_k_n8_gemm_t<4, false, true,  false>;
template [[host_name("poly_a10_q6_k_n8_gemm_tm32_k2")]]     kernel decltype(poly_a10_q6_k_n8_gemm_t<2, false, false, true>)  poly_a10_q6_k_n8_gemm_t<2, false, false, true>;
template [[host_name("poly_a10_q6_k_n8_gemm_tm32_k4")]]     kernel decltype(poly_a10_q6_k_n8_gemm_t<4, false, false, true>)  poly_a10_q6_k_n8_gemm_t<4, false, false, true>;
template [[host_name("poly_a10_q6_k_n8_gemm_tm32_idx_k2")]] kernel decltype(poly_a10_q6_k_n8_gemm_t<2, true,  false, true>)  poly_a10_q6_k_n8_gemm_t<2, true,  false, true>;
template [[host_name("poly_a10_q6_k_n8_gemm_tm32_idx_k4")]] kernel decltype(poly_a10_q6_k_n8_gemm_t<4, true,  false, true>)  poly_a10_q6_k_n8_gemm_t<4, true,  false, true>;

// ---- 3B. TileQ6K_N8 Full-Tile Overlap TM32 Kernel (non-indexed, non-MoE, 17 <= rows <= 32, sk == 1) ----
// Maps tX0 to rows [0, 16) and tX1 to rows [rows - 16, rows) so both matmul2d operands are always full 16 rows.
template <int K_SG>
kernel void poly_a10_q6_k_n8_gemm_tm32_ft1_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                             uint3 tg [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    const int rows = a.rows;
    if (rows <= TM || rows > 32) return;
    const int nb = a.ni >> 8;
    const int no_full = a.no;

    int sb_start = 0, sb_end = nb;
    bool do_n0 = true, do_n1 = true;
    if (nb == 1 && K_SG == 2) {
        sb_start = 0;
        sb_end = 1;
        do_n0 = (sg == 0);
        do_n1 = (sg == 1);
    } else {
        sb_start = (int(sg) * nb) / K_SG;
        sb_end   = ((int(sg) + 1) * nb) / K_SG;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x));

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        x_ptr, dextents<int32_t, 2>(a.ni, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        x_ptr + ulong(rows - TM) * ulong(a.ni), dextents<int32_t, 2>(a.ni, TM));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
    for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
        if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int col0 = n0 + ix0[1];
        const int col1 = n0 + ix1[1];
        const uint q0 = uint(ix0[0]) >> 2u;
        const uint q1 = uint(ix1[0]) >> 2u;
        const bool v0 = (col0 < a.no);
        const bool v1 = (col1 < a.no);

#define RPK_A10_Q6_FT1_STEP(N6, QD, QL0A, QL0B, QH0A, QH0B, QL1A, QL1B, QH1A, QH1B, DS0A, DS0B, DS1A, DS1B) \
        { \
            half4 w0a, w0b, w1a, w1b; \
            rpk_decode_q6_pair_h<QD>(QL0A, QL0B, QH0A, QH0B, DS0A, DS0B, w0a, w0b); \
            rpk_decode_q6_pair_h<QD>(QL1A, QL1B, QH1A, QH1B, DS1A, DS1B, w1a, w1b); \
            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            const int k_s = (sb << 8) + ((N6) << 7) + ((QD) << 5); \
            auto mA_0 = tX0.slice(k_s, 0); \
            op.run(mA_0, rw, acc0); \
            auto mA_1 = tX1.slice(k_s, 0); \
            op.run(mA_1, rw, acc1); \
        }

        const int full_rows = no_full & ~7;
        if (n0 + TN <= full_rows) {
            const uint tr0 = uint(col0 & 7);
            const uint tr1 = uint(col1 & 7);
            device const uchar* tile0 = w_base + (ulong(col0 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
            device const uchar* tile1 = w_base + (ulong(col1 >> 3) * ulong(nb) + ulong(sb_start)) * 1680ul;
            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = float(*reinterpret_cast<device const half*>(tile0 + 1664ul + ulong(tr0) * 2ul));
                const float d1_f = float(*reinterpret_cast<device const half*>(tile1 + 1664ul + ulong(tr1) * 2ul));
                device const uint4* body0 = reinterpret_cast<device const uint4*>(tile0 + ulong(tr0) * 208ul);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(tile1 + ulong(tr1) * 208ul);
                const uint4 sc0 = body0[12];
                const uint4 sc1 = body1[12];
                const uint4 qh0 = body0[8u + q0];
                const uint4 qh1 = body1[8u + q1];

                if (do_n0) {
                    const uint4 ql0 = body0[q0];
                    const uint4 ql1 = body1[q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    RPK_A10_Q6_FT1_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_FT1_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_FT1_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_FT1_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                if (do_n1) {
                    const uint4 ql0 = body0[4u + q0];
                    const uint4 ql1 = body1[4u + q1];
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    RPK_A10_Q6_FT1_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_FT1_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_FT1_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_FT1_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                tile0 += 1680ul;
                tile1 += 1680ul;
            }
        } else {
            device const uchar* b0_ptr = w_base;
            device const uchar* d0_ptr = w_base;
            ulong b0_step = 0ul, d0_step = 0ul;
            if (v0) rpk_q6_row_setup(w_base, col0, no_full, nb, sb_start, b0_ptr, b0_step, d0_ptr, d0_step);

            device const uchar* b1_ptr = w_base;
            device const uchar* d1_ptr = w_base;
            ulong b1_step = 0ul, d1_step = 0ul;
            if (v1) rpk_q6_row_setup(w_base, col1, no_full, nb, sb_start, b1_ptr, b1_step, d1_ptr, d1_step);

            for (int sb = sb_start; sb < sb_end; ++sb) {
                const float d0_f = v0 ? float(*reinterpret_cast<device const half*>(d0_ptr)) : 0.0f;
                const float d1_f = v1 ? float(*reinterpret_cast<device const half*>(d1_ptr)) : 0.0f;
                device const uint4* body0 = reinterpret_cast<device const uint4*>(b0_ptr);
                device const uint4* body1 = reinterpret_cast<device const uint4*>(b1_ptr);
                const uint4 sc0 = v0 ? body0[12] : uint4(0u);
                const uint4 sc1 = v1 ? body1[12] : uint4(0u);
                const uint4 qh0 = v0 ? body0[8u + q0] : uint4(0u);
                const uint4 qh1 = v1 ? body1[8u + q1] : uint4(0u);

                if (do_n0) {
                    const uint4 ql0 = v0 ? body0[q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.x)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.y)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.x)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.y)) * d1_f;
                    RPK_A10_Q6_FT1_STEP(0, 0, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_FT1_STEP(0, 1, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_FT1_STEP(0, 2, ql0.x, ql0.y, qh0.x, qh0.y, ql1.x, ql1.y, qh1.x, qh1.y, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_FT1_STEP(0, 3, ql0.z, ql0.w, qh0.x, qh0.y, ql1.z, ql1.w, qh1.x, qh1.y, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                if (do_n1) {
                    const uint4 ql0 = v0 ? body0[4u + q0] : uint4(0u);
                    const uint4 ql1 = v1 ? body1[4u + q1] : uint4(0u);
                    const float4 ds0_lo = float4(as_type<char4>(sc0.z)) * d0_f;
                    const float4 ds0_hi = float4(as_type<char4>(sc0.w)) * d0_f;
                    const float4 ds1_lo = float4(as_type<char4>(sc1.z)) * d1_f;
                    const float4 ds1_hi = float4(as_type<char4>(sc1.w)) * d1_f;
                    RPK_A10_Q6_FT1_STEP(1, 0, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y)
                    RPK_A10_Q6_FT1_STEP(1, 1, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w)
                    RPK_A10_Q6_FT1_STEP(1, 2, ql0.x, ql0.y, qh0.z, qh0.w, ql1.x, ql1.y, qh1.z, qh1.w, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y)
                    RPK_A10_Q6_FT1_STEP(1, 3, ql0.z, ql0.w, qh0.z, qh0.w, ql1.z, ql1.w, qh1.z, qh1.w, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w)
                }
                b0_ptr += b0_step; d0_ptr += d0_step;
                b1_ptr += b1_step; d1_ptr += d1_step;
            }
        }
#undef RPK_A10_Q6_FT1_STEP
    } else {
        for (int sb = sb_start; sb < sb_end; ++sb) {
            for (int n6 = 0; n6 < 2; ++n6) {
                if ((n6 == 0 && !do_n0) || (n6 == 1 && !do_n1)) continue;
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
                            rpk_q6_row_setup(w_base, col, no_full, nb, sb, bp, bs, dp, ds);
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
                    auto mA_0 = tX0.slice(k0, 0);
                    op.run(mA_0, rw, acc0);
                    auto mA_1 = tX1.slice(k0, 0);
                    op.run(mA_1, rw, acc1);
                }
            }
        }
    }

    threadgroup float red[K_SG][TM * TN];
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc0.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst_out = static_cast<device float*>(a.y);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;
    const bool full_vec =
        (n0 + TN <= a.no) && ((a.no & 3) == 0) && ((reinterpret_cast<ulong>(dst_out) & 15ul) == 0ul);

    if (full_vec) {
        constexpr int n_vec = TM * (TN / 4);
        const ulong row_stride4 = ulong(a.no >> 2);
        const ulong col4 = ulong(n0 >> 2);
        device float4* dst4 = reinterpret_cast<device float4*>(dst_out);
        for (int iv = tid; iv < n_vec; iv += NTH) {
            const int r = iv >> 2;
            const int c4 = iv & 3;
            const int it = iv << 2;
            float4 sum = float4(red[0][it], red[0][it + 1], red[0][it + 2], red[0][it + 3]);
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) {
                sum += float4(red[s][it], red[s][it + 1], red[s][it + 2], red[s][it + 3]);
            }
            dst4[ulong(r) * row_stride4 + col4 + ulong(c4)] = sum;
        }
    } else {
        for (int it = tid; it < TM * TN; it += NTH) {
            const int r = it >> 4;
            const int f = it & 15;
            if (n0 + f < a.no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc1.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int rem = rows - TM;
    const int r_off = 32 - rows;
    if (full_vec) {
        const int n_vec1 = rem * (TN / 4);
        const ulong row_stride4 = ulong(a.no >> 2);
        const ulong col4 = ulong(n0 >> 2);
        device float4* dst4 = reinterpret_cast<device float4*>(dst_out);
        for (int iv = tid; iv < n_vec1; iv += NTH) {
            const int r = iv >> 2;
            const int c4 = iv & 3;
            const int r_loc = r_off + r;
            const int it = (r_loc << 4) + (c4 << 2);
            float4 sum = float4(red[0][it], red[0][it + 1], red[0][it + 2], red[0][it + 3]);
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) {
                sum += float4(red[s][it], red[s][it + 1], red[s][it + 2], red[s][it + 3]);
            }
            dst4[ulong(TM + r) * row_stride4 + col4 + ulong(c4)] = sum;
        }
    } else {
        const int tot_el1 = rem * TN;
        for (int it_out = tid; it_out < tot_el1; it_out += NTH) {
            const int r = it_out >> 4;
            const int f = it_out & 15;
            if (n0 + f < a.no) {
                const int r_loc = r_off + r;
                const int it = (r_loc << 4) + f;
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                dst_out[ulong(TM + r) * ulong(a.no) + ulong(n0 + f)] = sum;
            }
        }
    }
}

template [[host_name("poly_a10_q6_k_n8_gemm_tm32_ft1_k2")]]
kernel decltype(poly_a10_q6_k_n8_gemm_tm32_ft1_t<2>) poly_a10_q6_k_n8_gemm_tm32_ft1_t<2>;

// ---- 4. Apples-to-Apples Raw GGML Q6_K Apple10 COOP_K4 Baseline (Dense & MoE) ----
template <int K_SG, bool MOE>
kernel void poly_a10_raw_q6_k_gemm_t(constant PlanarGemmF16Args& a [[buffer(0)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int TK = 32;

    const int n0 = int(tg.x) * TN;
    if (n0 >= a.no) return;

    const int e_idx = MOE ? int(tg.z) : 0;
    if constexpr (MOE) {
        if (e_idx >= a.n_active) return;
    }

    device const uchar* w_base = static_cast<device const uchar*>(a.w);
    if constexpr (MOE) {
        const int eid = static_cast<device const int*>(a.ids)[e_idx];
        if (eid < 0) {
            device float* dst_out = static_cast<device float*>(a.y)
                                  + ulong(e_idx) * ulong(a.rows) * ulong(a.no);
            const int tot_el = a.rows * TN;
            const int tid = int(sg) * 32 + int(lane);
            constexpr int NTH = K_SG * 32;
            for (int it = tid; it < tot_el; it += NTH) {
                const int r = it >> 4;
                const int f = it & 15;
                if (n0 + f < a.no) dst_out[ulong(r) * ulong(a.no) + ulong(n0 + f)] = 0.0f;
            }
            return;
        }
        w_base += ulong(eid) * a.exp_stride_bytes;
    }

    const int rows = a.rows;
    const int nb = a.ni >> 8;
    const ulong row_bytes = ulong(nb) * 210ul;
    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;

    int sb_start = 0, sb_end = nb;
    bool do_n0 = true, do_n1 = true;
    if (nb == 1 && K_SG == 2 && a.sk == 1) {
        sb_start = 0;
        sb_end = 1;
        do_n0 = (sg == 0);
        do_n1 = (sg == 1);
    } else {
        sb_start = (split_id * nb) / total_splits;
        sb_end   = ((split_id + 1) * nb) / total_splits;
    }

    device half* x_ptr = const_cast<device half*>(static_cast<device const half*>(a.x))
                       + (MOE && a.x_per_expert ? ulong(e_idx) * ulong(rows) * ulong(a.ni) : 0ul);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        x_ptr, dextents<int32_t, 2>(a.ni, rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;

    if (half_cap == 8) {
        const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
        const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
        const int ncol0 = n0 + ix0[1];
        const int ncol1 = n0 + ix1[1];
        const uint l0 = uint(ix0[0]);
        const uint l1 = uint(ix1[0]);
        const bool v0 = (ncol0 < a.no);
        const bool v1 = (ncol1 < a.no);
        device const uchar* bl0 = (v0 ? (w_base + ulong(ncol0) * row_bytes) : w_base) + ulong(sb_start) * 210ul;
        device const uchar* bl1 = (v1 ? (w_base + ulong(ncol1) * row_bytes) : w_base) + ulong(sb_start) * 210ul;

#define RPK_RAW_Q6_STEP(N6, QD, QL0A, QL0B, QL1A, QL1B, DS0A, DS0B, DS1A, DS1B) \
        { \
            half4 w0a, w0b, w1a, w1b; \
            rpk_decode_q6_pair_h<QD>(QL0A, QL0B, qh0a, qh0b, DS0A, DS0B, w0a, w0b); \
            rpk_decode_q6_pair_h<QD>(QL1A, QL1B, qh1a, qh1b, DS1A, DS1B, w1a, w1b); \
            rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w; \
            rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w; \
            rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w; \
            rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w; \
            auto mA = tX.slice((sb << 8) + ((N6) << 7) + ((QD) << 5), 0); \
            op.run(mA, rw, acc); \
        }
#define RPK_RAW_Q6_HALF(N6) \
        { \
            float4 ds0_lo = float4(0.0f), ds0_hi = float4(0.0f); \
            float4 ds1_lo = float4(0.0f), ds1_hi = float4(0.0f); \
            uint qh0a = 0u, qh0b = 0u, ql0_0a = 0u, ql0_0b = 0u, ql0_1a = 0u, ql0_1b = 0u; \
            uint qh1a = 0u, qh1b = 0u, ql1_0a = 0u, ql1_0b = 0u, ql1_1a = 0u, ql1_1b = 0u; \
            if (v0) { \
                ds0_lo = float4(as_type<char4>(rpk_rd32_u16(bl0 + 192u + 8u * uint(N6)))) * d0_f; \
                ds0_hi = float4(as_type<char4>(rpk_rd32_u16(bl0 + 196u + 8u * uint(N6)))) * d0_f; \
                qh0a   = rpk_rd32_u16(bl0 + 128u + 32u * uint(N6) + l0); \
                qh0b   = rpk_rd32_u16(bl0 + 144u + 32u * uint(N6) + l0); \
                ql0_0a = rpk_rd32_u16(bl0 + 64u * uint(N6) + l0); \
                ql0_0b = rpk_rd32_u16(bl0 + 64u * uint(N6) + 16u + l0); \
                ql0_1a = rpk_rd32_u16(bl0 + 64u * uint(N6) + 32u + l0); \
                ql0_1b = rpk_rd32_u16(bl0 + 64u * uint(N6) + 48u + l0); \
            } \
            if (v1) { \
                ds1_lo = float4(as_type<char4>(rpk_rd32_u16(bl1 + 192u + 8u * uint(N6)))) * d1_f; \
                ds1_hi = float4(as_type<char4>(rpk_rd32_u16(bl1 + 196u + 8u * uint(N6)))) * d1_f; \
                qh1a   = rpk_rd32_u16(bl1 + 128u + 32u * uint(N6) + l1); \
                qh1b   = rpk_rd32_u16(bl1 + 144u + 32u * uint(N6) + l1); \
                ql1_0a = rpk_rd32_u16(bl1 + 64u * uint(N6) + l1); \
                ql1_0b = rpk_rd32_u16(bl1 + 64u * uint(N6) + 16u + l1); \
                ql1_1a = rpk_rd32_u16(bl1 + 64u * uint(N6) + 32u + l1); \
                ql1_1b = rpk_rd32_u16(bl1 + 64u * uint(N6) + 48u + l1); \
            } \
            RPK_RAW_Q6_STEP(N6, 0, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_lo.x, ds0_lo.y, ds1_lo.x, ds1_lo.y) \
            RPK_RAW_Q6_STEP(N6, 1, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_lo.z, ds0_lo.w, ds1_lo.z, ds1_lo.w) \
            RPK_RAW_Q6_STEP(N6, 2, ql0_0a, ql0_0b, ql1_0a, ql1_0b, ds0_hi.x, ds0_hi.y, ds1_hi.x, ds1_hi.y) \
            RPK_RAW_Q6_STEP(N6, 3, ql0_1a, ql0_1b, ql1_1a, ql1_1b, ds0_hi.z, ds0_hi.w, ds1_hi.z, ds1_hi.w) \
        }

        for (int sb = sb_start; sb < sb_end; ++sb) {
            const float d0_f = v0 ? float(*reinterpret_cast<device const half*>(bl0 + 208u)) : 0.0f;
            const float d1_f = v1 ? float(*reinterpret_cast<device const half*>(bl1 + 208u)) : 0.0f;
            if (do_n0) RPK_RAW_Q6_HALF(0)
            if (do_n1) RPK_RAW_Q6_HALF(1)
            bl0 += 210ul;
            bl1 += 210ul;
        }
#undef RPK_RAW_Q6_HALF
#undef RPK_RAW_Q6_STEP
    } else {
        for (int sb = sb_start; sb < sb_end; ++sb) {
            for (int n6 = 0; n6 < 2; ++n6) {
                if ((n6 == 0 && !do_n0) || (n6 == 1 && !do_n1)) continue;
                for (int qd = 0; qd < 4; ++qd) {
                    const int k0 = (sb << 8) + (n6 << 7) + (qd << 5);
#pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < half_cap; i += 4) {
                        const auto ix = rw.get_multidimensional_index(i);
                        const int n_col = n0 + ix[1];
                        half4 w0 = half4(0.0h), w1 = half4(0.0h);
                        if (n_col < a.no) {
                            device const uchar* bl = w_base + ulong(n_col) * row_bytes + ulong(sb) * 210ul;
                            const uint l = uint(ix[0]);
                            device const uchar* qlp = bl + 64u * uint(n6) + ((qd & 1) ? 32u : 0u) + l;
                            device const uchar* qhp = bl + 128u + 32u * uint(n6) + l;
                            const float d_f = float(*reinterpret_cast<device const half*>(bl + 208u));
                            device const char* sc = reinterpret_cast<device const char*>(bl + 192u + 8u * uint(n6));
                            const float dsa = float(sc[2 * qd]) * d_f;
                            const float dsb = float(sc[1 + 2 * qd]) * d_f;
                            const uint la = rpk_rd32_u16(qlp), lb = rpk_rd32_u16(qlp + 16u);
                            const uint ha = rpk_rd32_u16(qhp), hb = rpk_rd32_u16(qhp + 16u);
                            const uint sl = (qd >= 2) ? 4u : 0u;
                            const uint shh = uint(2 * qd);
                            const uint qa = ((la >> sl) & 0x0F0F0F0Fu) | (((ha >> shh) & 0x03030303u) << 4u);
                            const uint qb = ((lb >> sl) & 0x0F0F0F0Fu) | (((hb >> shh) & 0x03030303u) << 4u);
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

    threadgroup float red[K_SG][TM * TN];
    threadgroup uint s_arr;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    rpk_a10_epilogue<K_SG, MOE>(a, tg, sg, lane, n0, e_idx, red, s_arr);
}

template [[host_name("poly_a10_raw_q6_k_gemm_k2")]]     kernel decltype(poly_a10_raw_q6_k_gemm_t<2, false>) poly_a10_raw_q6_k_gemm_t<2, false>;
template [[host_name("poly_a10_raw_q6_k_gemm_k4")]]     kernel decltype(poly_a10_raw_q6_k_gemm_t<4, false>) poly_a10_raw_q6_k_gemm_t<4, false>;
template [[host_name("poly_a10_raw_q6_k_gemm_moe_k2")]] kernel decltype(poly_a10_raw_q6_k_gemm_t<2, true>)  poly_a10_raw_q6_k_gemm_t<2, true>;
template [[host_name("poly_a10_raw_q6_k_gemm_moe_k4")]] kernel decltype(poly_a10_raw_q6_k_gemm_t<4, true>)  poly_a10_raw_q6_k_gemm_t<4, true>;

#endif  // POLY_REPACK_A10
