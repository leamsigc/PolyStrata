// Pure Metal 3 (MSL 3.1) matrix-unit kernels for strata-poly: simdgroup_half8x8 and simdgroup_float8x8
// GEMM, standalone FP16 dequantization, and fused quantized dequant + GEMM for Apple7-Apple10 GPUs on
// macOS versions without Metal 4 MetalPerformancePrimitives.
// Prepended by quantized.cpp's block_source() (metal_stdlib + strata-quant-common.h + dequant.metal).

struct MmArgs {
    device void* p[7];   // weights (or null when p[6] is a pointer table), x (fp16), y (fp32), ids, bounds, from, at
    ulong stride;        // bytes from one matrix to the next
    ulong row_bytes;     // bytes of one matrix row
    ulong ld;            // floats from one row of y to the next
    int ni, no, total;   // a row's values, the matrices' rows, the call's rows
};

struct GemmArgs {
    device void* p[3];   // A (m x k), B (n x k), Y (m x n float)
    int m, n, k, pad;
};

// ---- 1. Standalone quantized -> FP16 matrix dequantization (poly_dq_m3_<type>) -----------------------------------

template<typename Block, int QK, void Deq(device const Block*, short, thread half4x4&)>
kernel void poly_dq_m3(constant MmArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint per = uint(a.ni) / 16u;
    const uint r = i / per;
    const uint k = (i % per) * 16u;
    if (r >= uint(a.no)) return;
    half4x4 v;
    Deq(reinterpret_cast<device const Block*>(static_cast<device const uchar*>(a.p[0]) + ulong(r) * a.row_bytes) + k / QK,
        short((k % QK) / 16), v);
    device half4* dst = reinterpret_cast<device half4*>(static_cast<device half*>(a.p[1]) + ulong(r) * ulong(a.ni) + k);
    dst[0] = v[0];
    dst[1] = v[1];
    dst[2] = v[2];
    dst[3] = v[3];
}

// ---- 2. Dense GEMM: Y[m, n] = A[m, k] * B[n, k]^T with FP32 accumulation (poly_gemm_m3_*) ------------------------

template<int TM, int TN, int SGM, int SGN>
kernel void poly_gemm_m3_f16(constant GemmArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 32;
    constexpr int STRIDE = TK + 8;   // 40 halfs = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 16 || SG_N == 32, "SG_N must be 16 or 32");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n) return;

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup half* sa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* sb = sa + TM * STRIDE;

    device const half* A = static_cast<device const half*>(a.p[0]);
    device const half* B = static_cast<device const half*>(a.p[1]);
    device float* Y = static_cast<device float*>(a.p[2]);

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (a.pad != 0 && r0 + TM <= a.m && f0 + TN <= a.n && (a.k % TK) == 0) {
        // Aligned interior fast path: 128-bit (uint4 = 8 halfs) coalesced loads, zero bounds checks or multiplies in K-loop.
        constexpr int kU4PerRow = TK / 8;            // 4 uint4s per row
        constexpr int kStrideU4 = STRIDE / 8;       // 5 uint4s per padded TGSM row
        constexpr int kRowsPerStep = NTH / kU4PerRow;
        const ulong row_u4 = ulong(a.k >> 3);
        const int m_tid = int(tid) / kU4PerRow;
        const int u4_col = int(tid) % kU4PerRow;
        device const uint4* a_ptr = reinterpret_cast<device const uint4*>(A + ulong(r0 + m_tid) * ulong(a.k)) + u4_col;
        device const uint4* b_ptr = reinterpret_cast<device const uint4*>(B + ulong(f0 + m_tid) * ulong(a.k)) + u4_col;
        threadgroup uint4* sa_u4 = reinterpret_cast<threadgroup uint4*>(sa) + m_tid * kStrideU4 + u4_col;
        threadgroup uint4* sb_u4 = reinterpret_cast<threadgroup uint4*>(sb) + m_tid * kStrideU4 + u4_col;

        for (int k0 = 0; k0 < a.k; k0 += TK) {
            #pragma unroll
            for (int r_off = 0; r_off < TM; r_off += kRowsPerStep) {
                if (r_off + m_tid < TM) {
                    sa_u4[r_off * kStrideU4] = a_ptr[ulong(r_off) * row_u4];
                }
            }
            #pragma unroll
            for (int n_off = 0; n_off < TN; n_off += kRowsPerStep) {
                if (n_off + m_tid < TN) {
                    sb_u4[n_off * kStrideU4] = b_ptr[ulong(n_off) * row_u4];
                }
            }
            a_ptr += kU4PerRow;
            b_ptr += kU4PerRow;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[RM];
                simdgroup_half8x8 mb[RN];
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                }
                #pragma unroll
                for (int im = 0; im < RM; ++im) {
                    #pragma unroll
                    for (int in = 0; in < RN; ++in) {
                        simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    for (int k0 = 0; k0 < a.k; k0 += TK) {
        if (k0 + TK <= a.k) {
            #pragma unroll
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                half4 v = half4(0.0h);
                if (r < a.m) {
                    v = half4(*reinterpret_cast<device const packed_half4*>(A + ulong(r) * ulong(a.k) + ulong(k0 + kk)));
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            #pragma unroll
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                half4 v = half4(0.0h);
                if (f < a.n) {
                    v = half4(*reinterpret_cast<device const packed_half4*>(B + ulong(f) * ulong(a.k) + ulong(k0 + kk)));
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        } else {
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (r < a.m) {
                    const ulong base = ulong(r) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = half4(*reinterpret_cast<device const packed_half4*>(A + base));
                    } else if (k < a.k) {
                        v[0] = A[base + 0u];
                        if (k + 1 < a.k) v[1] = A[base + 1u];
                        if (k + 2 < a.k) v[2] = A[base + 2u];
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sa + m * STRIDE + kk) = v;
            }
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                const int k = k0 + kk;
                half4 v = half4(0.0h);
                if (f < a.n) {
                    const ulong base = ulong(f) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = half4(*reinterpret_cast<device const packed_half4*>(B + base));
                    } else if (k < a.k) {
                        v[0] = B[base + 0u];
                        if (k + 1 < a.k) v[1] = B[base + 1u];
                        if (k + 2 < a.k) v[2] = B[base + 2u];
                    }
                }
                *reinterpret_cast<threadgroup half4*>(sb + n * STRIDE + kk) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + TM <= a.m && f0 + TN <= a.n) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    // Edge tile: stage one 8 x SG_N band per simdgroup through reused TGSM (safe for arbitrary m, n)
    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (SG_N == 32) {
            const int f = f_sg + int(lane);
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; ++dr) {
                    const int r = r_sg + im * 8 + dr;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[dr * 32 + int(lane)];
                    }
                }
            }
        } else {
            const int dr_sub = int(lane >> 4);
            const int dc = int(lane & 15u);
            const int f = f_sg + dc;
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; dr += 2) {
                    const int r = r_sg + im * 8 + dr + dr_sub;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[(dr + dr_sub) * 16 + dc];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Mode: 0 = float32, 1 = fp16 (half), 2 = bf16 (ushort bit-shifted to float32 — no MSL bfloat keyword for MSL 3.1 / Apple7).
template<int Mode>
static inline float m3_load1_f32(device const void* base, ulong idx) {
    if (Mode == 0) {
        return static_cast<device const float*>(base)[idx];
    } else if (Mode == 1) {
        return float(static_cast<device const half*>(base)[idx]);
    } else {
        const ushort u = static_cast<device const ushort*>(base)[idx];
        return as_type<float>(uint(u) << 16u);
    }
}

template<int Mode>
static inline float4 m3_load4_f32(device const void* base, ulong idx) {
    if (Mode == 0) {
        return float4(*reinterpret_cast<device const packed_float4*>(static_cast<device const float*>(base) + idx));
    } else if (Mode == 1) {
        return float4(half4(*reinterpret_cast<device const packed_half4*>(static_cast<device const half*>(base) + idx)));
    } else {
        const ushort4 u = ushort4(*reinterpret_cast<device const packed_ushort4*>(static_cast<device const ushort*>(base) + idx));
        return as_type<float4>(uint4(u) << 16u);
    }
}

template<int ModeA, int ModeB, int TM, int TN, int SGM, int SGN>
kernel void poly_gemm_m3_f32(constant GemmArgs& a [[buffer(0)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int TK = 16;
    constexpr int STRIDE = TK + 4;   // 20 floats = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(float));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 16 || SG_N == 32, "SG_N must be 16 or 32");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    const int r0 = int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= a.m || f0 >= a.n) return;

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup float* sa = reinterpret_cast<threadgroup float*>(smem);
    threadgroup float* sb = sa + TM * STRIDE;

    device const void* A = a.p[0];
    device const void* B = a.p[1];
    device float* Y = static_cast<device float*>(a.p[2]);

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < a.k; k0 += TK) {
        if (k0 + TK <= a.k) {
            #pragma unroll
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                float4 v = float4(0.0f);
                if (r < a.m) {
                    v = m3_load4_f32<ModeA>(A, ulong(r) * ulong(a.k) + ulong(k0 + kk));
                }
                *reinterpret_cast<threadgroup float4*>(sa + m * STRIDE + kk) = v;
            }
            #pragma unroll
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                float4 v = float4(0.0f);
                if (f < a.n) {
                    v = m3_load4_f32<ModeB>(B, ulong(f) * ulong(a.k) + ulong(k0 + kk));
                }
                *reinterpret_cast<threadgroup float4*>(sb + n * STRIDE + kk) = v;
            }
        } else {
            for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
                const int m = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int r = r0 + m;
                const int k = k0 + kk;
                float4 v = float4(0.0f);
                if (r < a.m) {
                    const ulong base = ulong(r) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = m3_load4_f32<ModeA>(A, base);
                    } else if (k < a.k) {
                        v[0] = m3_load1_f32<ModeA>(A, base + 0u);
                        if (k + 1 < a.k) v[1] = m3_load1_f32<ModeA>(A, base + 1u);
                        if (k + 2 < a.k) v[2] = m3_load1_f32<ModeA>(A, base + 2u);
                    }
                }
                *reinterpret_cast<threadgroup float4*>(sa + m * STRIDE + kk) = v;
            }
            for (int it = int(tid); it < TN * (TK / 4); it += NTH) {
                const int n = it / (TK / 4);
                const int kk = (it % (TK / 4)) * 4;
                const int f = f0 + n;
                const int k = k0 + kk;
                float4 v = float4(0.0f);
                if (f < a.n) {
                    const ulong base = ulong(f) * ulong(a.k) + ulong(k);
                    if (k + 4 <= a.k) {
                        v = m3_load4_f32<ModeB>(B, base);
                    } else if (k < a.k) {
                        v[0] = m3_load1_f32<ModeB>(B, base + 0u);
                        if (k + 1 < a.k) v[1] = m3_load1_f32<ModeB>(B, base + 1u);
                        if (k + 2 < a.k) v[2] = m3_load1_f32<ModeB>(B, base + 2u);
                    }
                }
                *reinterpret_cast<threadgroup float4*>(sb + n * STRIDE + kk) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_float8x8 ma[RM];
            simdgroup_float8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], sa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], sb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + TM <= a.m && f0 + TN <= a.n) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * ulong(a.n);
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], Y + row_off + ulong(f_sg + in * 8), ulong(a.n), ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (SG_N == 32) {
            const int f = f_sg + int(lane);
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; ++dr) {
                    const int r = r_sg + im * 8 + dr;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[dr * 32 + int(lane)];
                    }
                }
            }
        } else {
            const int dr_sub = int(lane >> 4);
            const int dc = int(lane & 15u);
            const int f = f_sg + dc;
            if (f < a.n) {
                #pragma unroll
                for (int dr = 0; dr < 8; dr += 2) {
                    const int r = r_sg + im * 8 + dr + dr_sub;
                    if (r < a.m) {
                        Y[ulong(r) * ulong(a.n) + ulong(f)] = sy[(dr + dr_sub) * 16 + dc];
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define GEMM_M3_F16(TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_half_half_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f16<TM, TN, SGM, SGN>) poly_gemm_m3_f16<TM, TN, SGM, SGN>;

#define GEMM_M3_F32(TAG, MA, MB, TM, TN, SGM, SGN, SG) \
    template [[host_name("poly_gemm_m3_" TAG "_" #TM "_" #TN "_" #SG)]] \
    kernel decltype(poly_gemm_m3_f32<MA, MB, TM, TN, SGM, SGN>) poly_gemm_m3_f32<MA, MB, TM, TN, SGM, SGN>;

#define GEMM_M3_F32_TILES(TAG, MA, MB) \
    GEMM_M3_F32(TAG, MA, MB, 16, 32, 1, 1, 1) \
    GEMM_M3_F32(TAG, MA, MB, 16, 64, 1, 2, 2) \
    GEMM_M3_F32(TAG, MA, MB, 32, 64, 2, 2, 4) \
    GEMM_M3_F32(TAG, MA, MB, 64, 32, 2, 2, 4) \
    GEMM_M3_F32(TAG, MA, MB, 64, 64, 2, 2, 4)

GEMM_M3_F16(16, 32, 1, 1, 1)
GEMM_M3_F16(16, 64, 1, 2, 2)
GEMM_M3_F16(32, 64, 2, 2, 4)
GEMM_M3_F16(64, 32, 2, 2, 4)
GEMM_M3_F16(64, 64, 2, 2, 4)

GEMM_M3_F32_TILES("half_bfloat", 1, 2)
GEMM_M3_F32_TILES("bfloat_bfloat", 2, 2)
GEMM_M3_F32_TILES("float", 0, 0)

// ---- 3. Fused quantized dequant + simdgroup_half8x8 GEMM (poly_mm_m3_* & poly_mm_m3_idx_*) -----------------------

template<typename Block, int QK, void Deq(device const Block*, short, thread half4x4&),
         int TM, int TN, int TK, int SGM, int SGN, bool BY_IDX>
kernel void poly_mm_m3(constant MmArgs& a [[buffer(0)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int SG = SGM * SGN;
    constexpr int NTH = SG * 32;
    constexpr int STRIDE = TK + 8;   // 40 halfs = 80 B: 16B-aligned, zero bank conflicts on transposed 8x8 load
    constexpr int SG_M = TM / SGM;
    constexpr int SG_N = TN / SGN;
    constexpr int RM = SG_M / 8;
    constexpr int RN = SG_N / 8;
    constexpr int kAbBytes = (TM + TN) * STRIDE * int(sizeof(half));
    constexpr int kStageBytes = SG * 8 * SG_N * int(sizeof(float));
    constexpr int kSmemBytes = (kAbBytes > kStageBytes) ? kAbBytes : kStageBytes;
    static_assert(TK == 32, "poly_mm_m3 expects TK == 32");
    static_assert(TM % (SGM * 8) == 0 && TN % (SGN * 8) == 0, "tile must divide evenly into 8x8 simdgroup blocks");
    static_assert(SG_N == 32, "poly_mm_m3 tiles use SG_N == 32 for full-simdgroup coalesced stores");
    static_assert(kSmemBytes <= 16384, "TGSM must stay <= 16 KiB for 2 concurrent TGs/core");

    device const int* bounds = static_cast<device const int*>(a.p[4]);
    const int e = int(tg.z);
    const int lo = bounds ? bounds[e] : 0;
    const int hi = bounds ? bounds[e + 1] : a.total;
    const int r0 = lo + int(tg.y) * TM;
    const int f0 = int(tg.x) * TN;
    if (r0 >= hi || f0 >= a.no) return;

    device const int* ids = static_cast<device const int*>(a.p[3]);
    device const int* from = BY_IDX ? static_cast<device const int*>(a.p[5]) : nullptr;
    device const long* at = static_cast<device const long*>(a.p[6]);
    device const uchar* base_e = a.p[0]
        ? (static_cast<device const uchar*>(a.p[0]) + (at ? ulong(at[e]) : ulong(e) * a.stride))
        : static_cast<device const uchar* device const*>(a.p[6])[e];
    device const uchar* w0 = base_e + ulong(f0) * a.row_bytes;
    device const half* x_base = static_cast<device const half*>(a.p[1]);
    device float* y = static_cast<device float*>(a.p[2]);

    threadgroup float4 smem[(kSmemBytes + 15) / 16];
    threadgroup half* xa = reinterpret_cast<threadgroup half*>(smem);
    threadgroup half* wb = xa + TM * STRIDE;

    const int sg_m = int(sg) / SGN;
    const int sg_n = int(sg) % SGN;
    const int r_sg = r0 + sg_m * SG_M;
    const int f_sg = f0 + sg_n * SG_N;

    simdgroup_float8x8 acc[RM][RN];
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < a.ni; k0 += TK) {
        #pragma unroll
        for (int it = int(tid); it < TN * (TK / 16); it += NTH) {
            const int n = it / (TK / 16);
            const int kk = (it % (TK / 16)) * 16;
            const int k = k0 + kk;
            half4x4 v = half4x4(0.0h);
            if (f0 + n < a.no) {
                Deq(reinterpret_cast<device const Block*>(w0 + ulong(n) * a.row_bytes) + k / QK,
                    short((k % QK) / 16), v);
            }
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(wb + n * STRIDE + kk);
            dst[0] = v[0];
            dst[1] = v[1];
            dst[2] = v[2];
            dst[3] = v[3];
        }
        #pragma unroll
        for (int it = int(tid); it < TM * (TK / 4); it += NTH) {
            const int m = it / (TK / 4);
            const int kk = (it % (TK / 4)) * 4;
            const int r = r0 + m;
            half4 xv = half4(0.0h);
            if (r < hi) {
                const int src = BY_IDX ? (from ? from[r] : r) : r;
                xv = *reinterpret_cast<device const half4*>(x_base + ulong(src) * ulong(a.ni) + ulong(k0 + kk));
            }
            *reinterpret_cast<threadgroup half4*>(xa + m * STRIDE + kk) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[RM];
            simdgroup_half8x8 mb[RN];
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                simdgroup_load(ma[im], xa + (sg_m * SG_M + im * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_load(mb[in], wb + (sg_n * SG_N + in * 8) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int im = 0; im < RM; ++im) {
                #pragma unroll
                for (int in = 0; in < RN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!ids && r0 + TM <= hi && f0 + TN <= a.no) {
        #pragma unroll
        for (int im = 0; im < RM; ++im) {
            const ulong row_off = ulong(r_sg + im * 8) * a.ld;
            #pragma unroll
            for (int in = 0; in < RN; ++in) {
                simdgroup_store(acc[im][in], y + row_off + ulong(f_sg + in * 8), a.ld, ulong2(0, 0), false);
            }
        }
        return;
    }

    threadgroup float* sy = reinterpret_cast<threadgroup float*>(smem) + int(sg) * (8 * SG_N);
    const int f = f_sg + int(lane);
    #pragma unroll
    for (int im = 0; im < RM; ++im) {
        #pragma unroll
        for (int in = 0; in < RN; ++in) {
            simdgroup_store(acc[im][in], sy + in * 8, SG_N, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int dr = 0; dr < 8; ++dr) {
            const int r = r_sg + im * 8 + dr;
            if (r < hi) {
                const ulong dst_row = ulong(ids ? ids[r] : r);
                if (f < a.no) {
                    y[dst_row * a.ld + ulong(f)] = sy[dr * 32 + int(lane)];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define MM3_(name, QK, TM, TN, TK, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] \
    kernel decltype(poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, false>) \
    poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, false>;

#define MM3_IDX_(name, QK, TM, TN, TK, SGM, SGN, SG) \
    template [[host_name("poly_mm_m3_idx_" #name "_" #TM "_" #TN "_" #TK "_" #SG)]] \
    kernel decltype(poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, true>) \
    poly_mm_m3<block_##name, QK, dequantize_##name<half4x4>, TM, TN, TK, SGM, SGN, true>;

#define MM3_TYPE(name, QK) \
    template [[host_name("poly_dq_m3_" #name)]] \
    kernel decltype(poly_dq_m3<block_##name, QK, dequantize_##name<half4x4>>) \
    poly_dq_m3<block_##name, QK, dequantize_##name<half4x4>>; \
    MM3_(name, QK, 8,  64, 32, 1, 2, 2) \
    MM3_(name, QK, 16, 64, 32, 1, 2, 2) \
    MM3_(name, QK, 16, 32, 32, 2, 1, 2) \
    MM3_(name, QK, 32, 64, 32, 2, 2, 4) \
    MM3_(name, QK, 64, 64, 32, 2, 2, 4) \
    MM3_IDX_(name, QK, 8,  64, 32, 1, 2, 2) \
    MM3_IDX_(name, QK, 16, 64, 32, 1, 2, 2) \
    MM3_IDX_(name, QK, 32, 64, 32, 2, 2, 4) \
    MM3_IDX_(name, QK, 64, 64, 32, 2, 2, 4)

MM3_TYPE(q4_0, 32)
MM3_TYPE(q4_1, 32)
MM3_TYPE(q5_0, 32)
MM3_TYPE(q5_1, 32)
MM3_TYPE(q8_0, 32)
MM3_TYPE(q2_0, 64)
MM3_TYPE(mxfp4, 32)
MM3_TYPE(nvfp4, 64)
MM3_TYPE(q2_K, 256)
MM3_TYPE(q3_K, 256)
MM3_TYPE(q4_K, 256)
MM3_TYPE(q5_K, 256)
MM3_TYPE(q6_K, 256)
MM3_TYPE(iq2_xxs, 256)
MM3_TYPE(iq2_xs, 256)
MM3_TYPE(iq3_xxs, 256)
MM3_TYPE(iq1_s, 256)
MM3_TYPE(iq4_nl, 32)
MM3_TYPE(iq3_s, 256)
MM3_TYPE(iq2_s, 256)
MM3_TYPE(iq4_xs, 256)
MM3_TYPE(iq1_m, 256)
