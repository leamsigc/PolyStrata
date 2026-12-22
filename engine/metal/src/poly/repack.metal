// engine/metal/src/poly/repack.metal - Planar Q8_0 repack, FP16 dequant, and 128-bit coalesced GEMV kernels.
//
// Memory layout for [no, ni] Planar Q8_0 (exact same byte count as GGUF block_q8_0: no * (ni/32) * 34 B):
//   Plane 0 (weights qs): offset 0,               no * ni bytes        (int8, 16-byte / 128-bit aligned per row & half-block)
//   Plane 1 (scales  d ): offset no * ni bytes,   no * (ni/32) * 2 B   (half, 32-byte aligned base, contiguous per row)
// Every 32-lane SIMD group issues 100% coalesced 128-bit uint4 loads across 512 contiguous weight bytes with zero gaps.

struct PlanarQ8Args {
    const device void* p[24];   // kind==0: p[0]=w, p[1]=x, p[2]=y; kind==9: p[3*j + 0..2] for j < count
    ulong xstride;
    ulong ystride;
    uint outputs[8];            // kind==9: per-matrix n_out (up to 8 matrices)
    int ni;
    int no;
    int rows;
    int count;
    int kind;                   // 0 = single matrix, 9 = native_mmvq_many (up to 8 matrices)
    int pad;
};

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
