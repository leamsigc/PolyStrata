// Metal 4 matmul2d QSA indexer scoring & Streaming Union-Token QSA attention for Apple10 (M5 Ultra).
// 1) q4_qsa_score_mpp_{32x64,64x64_f16k} + q4_qsa_pack_k: direct cooperative-tensor ReLU accumulation
//    (no sDot TG roundtrip) with full device-pos (`at != nullptr`) support and packed FP16 k_pool_h for prefill.
// 2) q4_qsa_pack_q: packs float Q[rows, n_kv, G, 256] -> contiguous half Q_h[n_kv, rows_pad8, 8, 256] half,
//    freeing 16 KiB of threadgroup memory so attend runs FULL 256-dim matmul2d(kQR,32,256) & matmul2d(kQR,256,32)
//    with register-prefetched software pipelining.
// 3) q4_qsa_attend_union_split_mpp_{q8,f16,nvfp4}: groups kQT consecutive query tokens (4 for Split-K decode)
//    per TG and streams a kQT-way sorted merge of sel_ids in 32-token tiles — works for ANY
//    idx_block (1, 4, 8, 16, 32, 64) with zero union table TG memory and exact binary-search Split-K partitioning!
//    Automatically falls back to exact per-row matmul2d if sel_ids is unsorted, negative, or has duplicates.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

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

constant float kQsaHalfMax = 65504.0f;

// ---- 1. Metal 4 matmul2d QSA Indexer Scoring (supports at != nullptr!) ----

inline half4 qsa_mpp_load_k_h4(device const float* k_pool, ulong b, int d4) {
    const float4 kv = *reinterpret_cast<device const float4*>(k_pool + b * 128ul + ulong(d4 * 4));
    return half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
}
inline half4 qsa_mpp_load_k_h4(device const half* k_pool, ulong b, int d4) {
    return *reinterpret_cast<device const half4*>(k_pool + b * 128ul + ulong(d4 * 4));
}

inline ushort encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? ushort(0u) : ushort(1u);
    }
    const float clamped = min(sc, kQsaHalfMax);
    return ushort(1u + uint(as_type<ushort>(half(clamped))));
}

template <int TM, int TN, int SG, typename PoolT, bool U16_OUT = false>
kernel void q4_qsa_score_mpp_kernel(constant Q4Args& a [[buffer(0)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NTH = SG * 32;
    threadgroup half sK[TN * 128];
    threadgroup half sQ[TM * 128];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    device float* score = static_cast<device float*>(a.p[2]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if constexpr (U16_OUT) {
                if (t < rows && b < score_stride) {
                    score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
                }
            } else {
                if (t < rows && b < max_blocks) {
                    score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
                }
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.p[0]);
    device const PoolT* k_pool = static_cast<device const PoolT*>(a.p[1]);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(a.pfx_p[0]);
    const int pfx_blocks = a.pfx_blocks;

    for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
        const int b_loc = idx4 >> 5;
        const int d4 = idx4 & 31;
        const int b = b0 + b_loc;
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            if (pfx_blocks > 0 && b < pfx_blocks) {
                kh = qsa_mpp_load_k_h4(pfx_k_pool, ulong(b), d4);
            } else {
                kh = qsa_mpp_load_k_h4(k_pool, ulong(b - pfx_blocks), d4);
            }
        }
        *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
    }

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
        if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
    }

    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    for (int h = 0; h < idx_heads; ++h) {
        for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
            const int t_loc = idx4 >> 5;
            const int d4 = idx4 & 31;
            const int t = t0 + t_loc;
            half4 qh = half4(0.0h);
            if (t < rows) {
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

    const float inv_sqrt_d = rsqrt(128.0f);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
        if (cTot.is_valid_element(i)) {
            const auto ids = cTot.get_multidimensional_index(i);
            const int b = b0 + int(ids[0]);
            const int t = t0 + int(ids[1]);
            if constexpr (U16_OUT) {
                if (t < rows && b < score_stride) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + long(t) + 1l) / long(idx_block));
                    const bool masked = (b >= max_blocks) || (long(b) >= nv);
                    score_u16[ulong(t) * ulong(score_stride) + ulong(b)] =
                        encode_qsa_score_u16(cTot[i] * inv_sqrt_d, masked);
                }
            } else {
                if (t < rows && b < max_blocks) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + long(t) + 1l) / long(idx_block));
                    const bool masked = (long(b) >= nv);
                    score[ulong(t) * ulong(score_stride) + ulong(b)] =
                        masked ? -INFINITY : (cTot[i] * inv_sqrt_d);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_score_mpp_32x64")]]
kernel decltype(q4_qsa_score_mpp_kernel<32, 64, 4, float>) q4_qsa_score_mpp_kernel<32, 64, 4, float>;
template [[host_name("q4_qsa_score_mpp_16x32")]]
kernel decltype(q4_qsa_score_mpp_kernel<16, 32, 2, float>) q4_qsa_score_mpp_kernel<16, 32, 2, float>;
template [[host_name("q4_qsa_score_mpp_32x64_f16")]]
kernel decltype(q4_qsa_score_mpp_kernel<32, 64, 4, half>) q4_qsa_score_mpp_kernel<32, 64, 4, half>;
template [[host_name("q4_qsa_score_mpp_16x32_f16")]]
kernel decltype(q4_qsa_score_mpp_kernel<16, 32, 2, half>) q4_qsa_score_mpp_kernel<16, 32, 2, half>;
template [[host_name("q4_qsa_score_mpp_16x64_u16")]]
kernel decltype(q4_qsa_score_mpp_kernel<16, 64, 4, float, true>) q4_qsa_score_mpp_kernel<16, 64, 4, float, true>;
template [[host_name("q4_qsa_score_mpp_16x64_f16idx_u16")]]
kernel decltype(q4_qsa_score_mpp_kernel<16, 64, 4, half, true>) q4_qsa_score_mpp_kernel<16, 64, 4, half, true>;

// Planar idx_q packer: float idx_q[rows, idx_heads, 128] -> half idx_q_h[idx_heads, rows_pad64, 128].
// Grid: {ceil(rows_pad64 / 8), idx_heads, 1}, Threads: 256.
kernel void q4_qsa_pack_idx_q(constant Q4Args& a [[buffer(0)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]]) {
    const int idx_heads = a.n[2];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;
    const int t0 = int(group.x) * 8;
    const int h = int(group.y);
    if (t0 >= rows_pad64 || h >= idx_heads) return;

    device const float* q_in = static_cast<device const float*>(a.p[0]);
    device half* q_out = static_cast<device half*>(a.p[4]);

    const int r = int(tid >> 5u);
    const int d4 = int(tid & 31u);
    const int t = t0 + r;
    half4 qh = half4(0.0h);
    if (t < rows) {
        const ulong in_off = (ulong(t) * ulong(idx_heads) + ulong(h)) * 128ul + ulong(d4 * 4);
        const float4 qv = *reinterpret_cast<device const float4*>(q_in + in_off);
        qh = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
    }
    const ulong out_off = (ulong(h) * ulong(rows_pad64) + ulong(t)) * 128ul + ulong(d4 * 4);
    *reinterpret_cast<device half4*>(q_out + out_off) = qh;
}

// Opt-in 64x64 0-barrier-in-loop Metal 4 matmul2d QSA score (STRATA_METAL_QSA_SCORE_V3=1, SG=4,
// monotonic uint16_t output, reads planar device half idx_q_h from a.p[4]).
// - DEV_K == false: 16 KiB sK (2 TGs/core), 1 barrier total, 0 barriers inside the idx_heads loop.
// - DEV_K == true (F16_IDX): 0 B TGSM, 0 barriers total (direct device half tensor slice).
template <bool F16_IDX, bool DEV_K>
kernel void q4_qsa_score_mpp_64x64_kernel(constant Q4Args& a [[buffer(0)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          ushort tid [[thread_index_in_threadgroup]]) {
    static_assert(!DEV_K || F16_IDX, "q4_qsa_score_mpp_64x64_kernel DEV_K requires F16_IDX");
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 4;
    constexpr int NTH = SG * 32;
    threadgroup half sK[DEV_K ? 1 : (TN * 128)];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < score_stride) {
                score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
            }
        }
        return;
    }

    device half* idx_q_h = static_cast<device half*>(a.p[4]);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const float inv_sqrt_d = rsqrt(128.0f);

    if constexpr (DEV_K) {
        device half* k_pool_h = static_cast<device half*>(a.p[1]);
        const int nv_eff = int(min(long(max_blocks), nv_max));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(k_pool_h, dextents<int32_t, 2>(128, nv_eff));
        auto tK = tK_all.slice(0, b0);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
            idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int b = b0 + int(ids[0]);
                const int t = t0 + int(ids[1]);
                if (t < rows && b < score_stride) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + pos_off + long(t) + 1l) / long(idx_block));
                    const bool masked = (b >= max_blocks) || (long(b) >= nv);
                    score_u16[ulong(t) * ulong(score_stride) + ulong(b)] =
                        encode_qsa_score_u16(cTot[i] * inv_sqrt_d, masked);
                }
            }
        }
    } else {
        device const float* k_pool_f = static_cast<device const float*>(a.p[1]);
        device const half* k_pool_h = static_cast<device const half*>(a.p[1]);

        for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
            const int b_loc = idx4 >> 5;
            const int d4 = idx4 & 31;
            const int b = b0 + b_loc;
            half4 kh = half4(0.0h);
            if (b < max_blocks && long(b) < nv_max) {
                if constexpr (F16_IDX) {
                    kh = *reinterpret_cast<device const half4*>(k_pool_h + ulong(b) * 128ul + ulong(d4 * 4));
                } else {
                    const float4 kv = *reinterpret_cast<device const float4*>(
                        k_pool_f + ulong(b) * 128ul + ulong(d4 * 4));
                    kh = half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
                }
            }
            *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
            idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
        auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
        }
        for (int h = 0; h < idx_heads; ++h) {
            device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
            op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
                if (cDot.is_valid_element(i)) {
                    const float d = cDot[i];
                    if (d > 0.0f) cTot[i] += d;
                }
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
            if (cTot.is_valid_element(i)) {
                const auto ids = cTot.get_multidimensional_index(i);
                const int b = b0 + int(ids[0]);
                const int t = t0 + int(ids[1]);
                if (t < rows && b < score_stride) {
                    const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                      : ((base_pos + pos_off + long(t) + 1l) / long(idx_block));
                    const bool masked = (b >= max_blocks) || (long(b) >= nv);
                    score_u16[ulong(t) * ulong(score_stride) + ulong(b)] =
                        encode_qsa_score_u16(cTot[i] * inv_sqrt_d, masked);
                }
            }
        }
    }
}

template [[host_name("q4_qsa_score_mpp_64x64_sg4_u16")]]
kernel decltype(q4_qsa_score_mpp_64x64_kernel<false, false>) q4_qsa_score_mpp_64x64_kernel<false, false>;
template [[host_name("q4_qsa_score_mpp_64x64_sg4_f16idx_u16")]]
kernel decltype(q4_qsa_score_mpp_64x64_kernel<true, false>) q4_qsa_score_mpp_64x64_kernel<true, false>;
template [[host_name("q4_qsa_score_mpp_64x64_sg4_f16idx_devk_u16")]]
kernel decltype(q4_qsa_score_mpp_64x64_kernel<true, true>) q4_qsa_score_mpp_64x64_kernel<true, true>;

// Opt-in QSA Score V4 (STRATA_METAL_QSA_SCORE_V4=1, default OFF).
// Single cooperative tensor cDot + TGSM sD4[64*16] roundtrip -> 8 float4 register accumulators
// (eliminates cTot register pressure) + coalesced ushort4 epilogue with hoisted nv_min/nv_max fast path.
inline void q4_qsa_score_v4_store_epilogue(thread const float4 (&tot)[8],
                                           device ushort* score_u16,
                                           int score_stride,
                                           int max_blocks,
                                           int idx_block,
                                           int rows,
                                           int t0,
                                           int b0,
                                           long base_pos,
                                           long pos_off,
                                           long nv_min,
                                           bool uniform_committed,
                                           ushort tid) {
    const float inv_sqrt_d = rsqrt(128.0f);
    const bool all_unmasked = (b0 + 64 <= max_blocks) && (b0 + 64 <= score_stride) &&
                              (long(b0 + 64) <= nv_min) && (t0 + 64 <= rows);
    const bool vec4_ok = ((score_stride & 3) == 0) && ((ulong(score_u16) & 7ul) == 0ul);

    if (all_unmasked && vec4_ok) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int idx4 = k * 128 + int(tid);
            const int r = idx4 >> 4;
            const int c4 = idx4 & 15;
            const int t = t0 + r;
            const int b = b0 + (c4 << 2);
            const float4 fv = tot[k] * inv_sqrt_d;
            const ushort4 u4 = ushort4(
                encode_qsa_score_u16(fv.x, false),
                encode_qsa_score_u16(fv.y, false),
                encode_qsa_score_u16(fv.z, false),
                encode_qsa_score_u16(fv.w, false));
            *reinterpret_cast<device ushort4*>(score_u16 + ulong(t) * ulong(score_stride) + ulong(b)) = u4;
        }
    } else {
        const bool blk4 = (idx_block == 4) && ((base_pos + pos_off) >= 0l);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const int idx4 = k * 128 + int(tid);
            const int r = idx4 >> 4;
            const int c4 = idx4 & 15;
            const int t = t0 + r;
            const int b = b0 + (c4 << 2);
            if (t < rows && b < score_stride) {
                const long nv = uniform_committed
                    ? (base_pos / long(idx_block))
                    : (blk4 ? ((base_pos + pos_off + long(t) + 1l) >> 2)
                            : ((base_pos + pos_off + long(t) + 1l) / long(idx_block)));
                const float4 fv = tot[k] * inv_sqrt_d;
                const ushort u0 = encode_qsa_score_u16(fv.x, (b + 0 >= max_blocks) || (long(b + 0) >= nv));
                const ushort u1 = encode_qsa_score_u16(fv.y, (b + 1 >= max_blocks) || (long(b + 1) >= nv));
                const ushort u2 = encode_qsa_score_u16(fv.z, (b + 2 >= max_blocks) || (long(b + 2) >= nv));
                const ushort u3 = encode_qsa_score_u16(fv.w, (b + 3 >= max_blocks) || (long(b + 3) >= nv));
                device ushort* dst = score_u16 + ulong(t) * ulong(score_stride) + ulong(b);
                if (vec4_ok && b + 3 < score_stride) {
                    *reinterpret_cast<device ushort4*>(dst) = ushort4(u0, u1, u2, u3);
                } else {
                    dst[0] = u0;
                    if (b + 1 < score_stride) dst[1] = u1;
                    if (b + 2 < score_stride) dst[2] = u2;
                    if (b + 3 < score_stride) dst[3] = u3;
                }
            }
        }
    }
}

// V4 DevK kernel: 0 B sK, ONLY 16 KiB sD4[64 * 16].
kernel void q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16(constant Q4Args& a [[buffer(0)]],
                                                          uint2 group [[threadgroup_position_in_grid]],
                                                          ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 4;
    constexpr int NTH = SG * 32;
    threadgroup float4 sD4[TM * 16];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_min = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t0) + 1l) / long(idx_block));
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < score_stride) {
                score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
            }
        }
        return;
    }

    device half* idx_q_h = static_cast<device half*>(a.p[4]);
    device half* k_pool_h = static_cast<device half*>(a.p[1]);
    const int nv_eff = int(min(long(max_blocks), nv_max));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(k_pool_h, dextents<int32_t, 2>(128, nv_eff));
    auto tK = tK_all.slice(0, b0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
        idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
        reinterpret_cast<threadgroup float*>(sD4), dextents<int32_t, 2>(TN, TM));

    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();

    float4 tot[8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) tot[k] = float4(0.0f);

    for (int h = 0; h < idx_heads; ++h) {
        device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
        op.run(tQ, tK, cDot);
        cDot.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const float4 dv = sD4[k * 128 + int(tid)];
            tot[k] += select(float4(0.0f), dv, dv > float4(0.0f));
        }
        if (h + 1 < idx_heads) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    q4_qsa_score_v4_store_epilogue(tot, score_u16, score_stride, max_blocks, idx_block, rows,
                                   t0, b0, base_pos, pos_off, nv_min, uniform_committed, tid);
}

// V4 sK kernel: 16 KiB sK + 16 KiB sD4 = exact 32,768 B TGSM (supports F16_IDX and F32_IDX).
template <bool F16_IDX>
kernel void q4_qsa_score_mpp_v4_64x64_sk_kernel(constant Q4Args& a [[buffer(0)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 4;
    constexpr int NTH = SG * 32;
    threadgroup float4 sD4[TM * 16];
    threadgroup half sK[TN * 128];

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int rows_pad64 = (rows + 63) & ~63;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_min = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t0) + 1l) / long(idx_block));
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < score_stride) {
                score_u16[ulong(t) * ulong(score_stride) + ulong(b)] = ushort(0u);
            }
        }
        return;
    }

    device const float* k_pool_f = static_cast<device const float*>(a.p[1]);
    device const half* k_pool_h = static_cast<device const half*>(a.p[1]);

    for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
        const int b_loc = idx4 >> 5;
        const int d4 = idx4 & 31;
        const int b = b0 + b_loc;
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            if constexpr (F16_IDX) {
                kh = *reinterpret_cast<device const half4*>(k_pool_h + ulong(b) * 128ul + ulong(d4 * 4));
            } else {
                const float4 kv = *reinterpret_cast<device const float4*>(
                    k_pool_f + ulong(b) * 128ul + ulong(d4 * 4));
                kh = half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
            }
        }
        *reinterpret_cast<threadgroup half4*>(sK + idx4 * 4) = kh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* idx_q_h = static_cast<device half*>(a.p[4]);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(sK, dextents<int32_t, 2>(128, TN));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ0(
        idx_q_h + ulong(t0) * 128ul, dextents<int32_t, 2>(128, TM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
        reinterpret_cast<threadgroup float*>(sD4), dextents<int32_t, 2>(TN, TM));

    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();

    float4 tot[8];
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) tot[k] = float4(0.0f);

    for (int h = 0; h < idx_heads; ++h) {
        device half* qh_ptr = idx_q_h + (ulong(h) * ulong(rows_pad64) + ulong(t0)) * 128ul;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_ptr, dextents<int32_t, 2>(128, TM));
        op.run(tQ, tK, cDot);
        cDot.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            const float4 dv = sD4[k * 128 + int(tid)];
            tot[k] += select(float4(0.0f), dv, dv > float4(0.0f));
        }
        if (h + 1 < idx_heads) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    q4_qsa_score_v4_store_epilogue(tot, score_u16, score_stride, max_blocks, idx_block, rows,
                                   t0, b0, base_pos, pos_off, nv_min, uniform_committed, tid);
}

template [[host_name("q4_qsa_score_mpp_v4_64x64_sg4_u16")]]
kernel decltype(q4_qsa_score_mpp_v4_64x64_sk_kernel<false>) q4_qsa_score_mpp_v4_64x64_sk_kernel<false>;
template [[host_name("q4_qsa_score_mpp_v4_64x64_sg4_f16idx_u16")]]
kernel decltype(q4_qsa_score_mpp_v4_64x64_sk_kernel<true>) q4_qsa_score_mpp_v4_64x64_sk_kernel<true>;

// Pack k_pool[max_blocks, 128] (with optional 2-segment CoW prefix) -> contiguous k_pool_h[blocks_pad64, 128] half.
// Zero-pads b >= min(max_blocks, nv_max) so tK never reads OOB or unwritten future causal slots.
// Grid: {ceil(blocks_pad64 / 64), 1, 1}, Threads: 256.
template <typename PoolT>
kernel void q4_qsa_pack_k_kernel(constant Q4Args& a [[buffer(0)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    const int max_blocks = a.n[1];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int blocks_pad64 = a.n[6];
    const bool uniform_committed = (a.n[7] != 0);
    const int pfx_blocks = a.pfx_blocks;
    const int b0 = int(group) * 64;
    if (b0 >= blocks_pad64) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(rows - 1) + 1l) / long(idx_block));
    if (long(b0) >= nv_max) return;

    device const PoolT* k_pool = static_cast<device const PoolT*>(a.p[1]);
    device const PoolT* pfx_k_pool = static_cast<device const PoolT*>(a.pfx_p[0]);
    device half* k_pool_h = static_cast<device half*>(a.p[4]);
    for (int idx4 = int(tid); idx4 < 64 * 32; idx4 += 256) {
        const int b_loc = idx4 >> 5;
        const int d4 = idx4 & 31;
        const int b = b0 + b_loc;
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            if (pfx_blocks > 0 && b < pfx_blocks) {
                kh = qsa_mpp_load_k_h4(pfx_k_pool, ulong(b), d4);
            } else {
                kh = qsa_mpp_load_k_h4(k_pool, ulong(b - pfx_blocks), d4);
            }
        }
        *reinterpret_cast<device half4*>(k_pool_h + ulong(b) * 128ul + ulong(d4 * 4)) = kh;
    }
}

template [[host_name("q4_qsa_pack_k")]]
kernel decltype(q4_qsa_pack_k_kernel<float>) q4_qsa_pack_k_kernel<float>;
template [[host_name("q4_qsa_pack_k_f16")]]
kernel decltype(q4_qsa_pack_k_kernel<half>) q4_qsa_pack_k_kernel<half>;

// 64x64 8-SG Metal 4 matmul2d QSA indexer scoring reading pre-packed device half k_pool_h directly
// (0 TG memory for sK, 16 KiB sQ, avoids redundant FP32 k_pool DRAM reloads across t0 row tiles).
// Grid: {ceil(max_blocks / 64), ceil(rows / 64), 1}, Threads: 256.
kernel void q4_qsa_score_mpp_64x64_f16k(constant Q4Args& a [[buffer(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64;
    constexpr int TN = 64;
    constexpr int SG = 8;
    constexpr int NTH = SG * 32;
    threadgroup half sQ[TM * 128];  // 16,384 B

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= max_blocks || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    device float* score = static_cast<device float*>(a.p[2]);

    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + long(t_last) + 1l) / long(idx_block));

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < max_blocks) {
                score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.p[0]);
    device half* k_pool_h = static_cast<device half*>(a.p[4]);

    // Bound hardware tensor DMA height to valid blocks in [b0, min(max_blocks, nv_max)) so native FP16
    // idx_pool can be read directly with zero OOB reads on tail tiles and zero NaN reads on future slots.
    const int n_valid = int(min(long(TN), min(long(max_blocks), nv_max) - long(b0)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sQ, dextents<int32_t, 2>(128, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(k_pool_h + ulong(b0) * 128ul, dextents<int32_t, 2>(128, n_valid));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
        if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
    }

    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    for (int h = 0; h < idx_heads; ++h) {
        for (int idx4 = int(tid); idx4 < TM * 32; idx4 += NTH) {
            const int t_loc = idx4 >> 5;
            const int d4 = idx4 & 31;
            const int t = t0 + t_loc;
            half4 qh = half4(0.0h);
            if (t < rows) {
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

    const float inv_sqrt_d = rsqrt(128.0f);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
        if (cTot.is_valid_element(i)) {
            const auto ids = cTot.get_multidimensional_index(i);
            const int b = b0 + int(ids[0]);
            const int t = t0 + int(ids[1]);
            if (t < rows && b < max_blocks) {
                const long nv = uniform_committed ? (base_pos / long(idx_block))
                                                  : ((base_pos + long(t) + 1l) / long(idx_block));
                score[ulong(t) * ulong(score_stride) + ulong(b)] = (long(b) >= nv) ? -INFINITY : (cTot[i] * inv_sqrt_d);
            }
        }
    }
}

// ---- 1b. 1-Dispatch FP16-Index -> U16 QSA Decode Score (STRATA_METAL_QSA_DECODE_U16=1, opt-in) ----
// Reuses encode_qsa_score_u16() defined above.

template <int TM, int TN, int NTH>
inline void qsa_score_zero_tile_u16(device ushort* score_u16, int score_stride,
                                    int rows, int t0, int b0, ushort tid) {
    const int r_lim = min(TM, rows - t0);
    if (r_lim <= 0 || b0 >= score_stride) return;
    const bool vec4_ok = ((b0 & 3) == 0) && ((score_stride & 3) == 0) && ((ulong(score_u16) & 7ul) == 0ul);
    const bool vec2_ok = ((b0 & 1) == 0) && ((score_stride & 1) == 0) && ((ulong(score_u16) & 3ul) == 0ul);
    if (vec4_ok && b0 + TN <= score_stride) {
        constexpr int COLS4 = TN / 4;
        const int total_v4 = r_lim * COLS4;
        const ushort4 z4 = ushort4(0u);
        for (int v = int(tid); v < total_v4; v += NTH) {
            const int r = v / COLS4;
            const int c4 = v % COLS4;
            *reinterpret_cast<device ushort4*>(
                score_u16 + ulong(t0 + r) * ulong(score_stride) + ulong(b0 + (c4 << 2))) = z4;
        }
    } else if (vec2_ok && b0 + TN <= score_stride) {
        constexpr int COLS2 = TN / 2;
        const int total_v2 = r_lim * COLS2;
        const ushort2 z2 = ushort2(0u);
        for (int v = int(tid); v < total_v2; v += NTH) {
            const int r = v / COLS2;
            const int c2 = v % COLS2;
            *reinterpret_cast<device ushort2*>(
                score_u16 + ulong(t0 + r) * ulong(score_stride) + ulong(b0 + (c2 << 1))) = z2;
        }
    } else {
        const int c_lim = min(TN, score_stride - b0);
        for (int idx = int(tid); idx < r_lim * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            if (c < c_lim) {
                score_u16[ulong(t0 + r) * ulong(score_stride) + ulong(b0 + c)] = ushort(0u);
            }
        }
    }
}

template <int TM, int TN, int NTH>
inline void qsa_score_store_sout_u16(threadgroup const float4* sOut4,
                                     device ushort* score_u16,
                                     int score_stride, int max_blocks, int idx_block,
                                     int rows, int t0, int b0,
                                     long base_pos, long pos_off, long nv_min,
                                     bool uniform_committed, ushort tid) {
    constexpr int COLS4 = TN / 4;
    constexpr int TOTAL4 = TM * COLS4;
    constexpr int PER_T = TOTAL4 / NTH;
    const float inv_sqrt_d = rsqrt(128.0f);
    const bool vec4_ok = ((b0 & 3) == 0) && ((score_stride & 3) == 0) && ((ulong(score_u16) & 7ul) == 0ul);
    const bool vec2_ok = ((b0 & 1) == 0) && ((score_stride & 1) == 0) && ((ulong(score_u16) & 3ul) == 0ul);
    const bool cols_unmasked = (b0 + TN <= max_blocks) && (b0 + TN <= score_stride) && (long(b0 + TN) <= nv_min);

    if (cols_unmasked && vec4_ok) {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER_T; ++k) {
            const int idx4 = k * NTH + int(tid);
            const int r = idx4 / COLS4;
            const int c4 = idx4 % COLS4;
            const int t = t0 + r;
            if (t < rows) {
                const int b = b0 + (c4 << 2);
                const float4 fv = sOut4[idx4] * inv_sqrt_d;
                const ushort4 u4 = ushort4(
                    encode_qsa_score_u16(fv.x, false),
                    encode_qsa_score_u16(fv.y, false),
                    encode_qsa_score_u16(fv.z, false),
                    encode_qsa_score_u16(fv.w, false));
                *reinterpret_cast<device ushort4*>(score_u16 + ulong(t) * ulong(score_stride) + ulong(b)) = u4;
            }
        }
    } else if (cols_unmasked && vec2_ok) {
#pragma clang loop unroll(full)
        for (int k = 0; k < PER_T; ++k) {
            const int idx4 = k * NTH + int(tid);
            const int r = idx4 / COLS4;
            const int c4 = idx4 % COLS4;
            const int t = t0 + r;
            if (t < rows) {
                const int b = b0 + (c4 << 2);
                const float4 fv = sOut4[idx4] * inv_sqrt_d;
                device ushort* dst = score_u16 + ulong(t) * ulong(score_stride) + ulong(b);
                *reinterpret_cast<device ushort2*>(dst) = ushort2(
                    encode_qsa_score_u16(fv.x, false),
                    encode_qsa_score_u16(fv.y, false));
                *reinterpret_cast<device ushort2*>(dst + 2) = ushort2(
                    encode_qsa_score_u16(fv.z, false),
                    encode_qsa_score_u16(fv.w, false));
            }
        }
    } else {
        const bool blk4 = (idx_block == 4) && ((base_pos + pos_off + long(t0) + 1l) >= 0l);
#pragma clang loop unroll(full)
        for (int k = 0; k < PER_T; ++k) {
            const int idx4 = k * NTH + int(tid);
            const int r = idx4 / COLS4;
            const int c4 = idx4 % COLS4;
            const int t = t0 + r;
            const int b = b0 + (c4 << 2);
            if (t < rows && b < score_stride) {
                const long nv = uniform_committed
                    ? nv_min
                    : (blk4 ? ((base_pos + pos_off + long(t) + 1l) >> 2)
                            : ((base_pos + pos_off + long(t) + 1l) / long(idx_block)));
                const float4 fv = sOut4[idx4] * inv_sqrt_d;
                const ushort u0 = encode_qsa_score_u16(fv.x, (b + 0 >= max_blocks) || (long(b + 0) >= nv));
                const ushort u1 = encode_qsa_score_u16(fv.y, (b + 1 >= max_blocks) || (long(b + 1) >= nv));
                const ushort u2 = encode_qsa_score_u16(fv.z, (b + 2 >= max_blocks) || (long(b + 2) >= nv));
                const ushort u3 = encode_qsa_score_u16(fv.w, (b + 3 >= max_blocks) || (long(b + 3) >= nv));
                device ushort* dst = score_u16 + ulong(t) * ulong(score_stride) + ulong(b);
                if (vec4_ok && b + 4 <= score_stride) {
                    *reinterpret_cast<device ushort4*>(dst) = ushort4(u0, u1, u2, u3);
                } else {
                    dst[0] = u0;
                    if (b + 1 < score_stride) dst[1] = u1;
                    if (b + 2 < score_stride) dst[2] = u2;
                    if (b + 3 < score_stride) dst[3] = u3;
                }
            }
        }
    }
}

// 1-dispatch FP16-index -> U16 QSA Decode Score (single-segment):
// - Loads only valid_rows = min(TM, rows - t0) of Q into sQ[4 * TM * 128] (16 KiB for TM=16).
// - Zero barriers in head loop; aliases sBuf as sOut4 for coalesced ushort4/ushort2 store.
template <int TM, int TN, int SG>
kernel void q4_qsa_score_mpp_dec_devk_sqall_u16_kernel(constant Q4Args& a [[buffer(0)]],
                                                       uint2 group [[threadgroup_position_in_grid]],
                                                       ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NTH = SG * 32;
    static_assert(4 * TM * 16 >= TM * (TN / 4), "sBuf must fit sOut4");
    alignas(16) threadgroup float4 sBuf[4 * TM * 16];  // 16 KiB (TM=16)

    const int score_stride = a.n[0];
    const int max_blocks = a.n[1];
    const int idx_heads = a.n[2];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    if (idx_heads < 1 || idx_heads > 4) return;

    const int b0 = int(group.x) * TN;
    const int t0 = int(group.y) * TM;
    if (b0 >= score_stride || t0 >= rows) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long pos_off = long(a.n[6]);
    const bool uniform_committed = (a.n[7] != 0);
    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_min = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t0) + 1l) / long(idx_block));
    const long nv_max = uniform_committed ? (base_pos / long(idx_block))
                                          : ((base_pos + pos_off + long(t_last) + 1l) / long(idx_block));

    device ushort* score_u16 = static_cast<device ushort*>(a.p[2]);
    if (b0 >= max_blocks || long(b0) >= nv_max) {
        qsa_score_zero_tile_u16<TM, TN, NTH>(score_u16, score_stride, rows, t0, b0, tid);
        return;
    }

    threadgroup half* sQ = reinterpret_cast<threadgroup half*>(sBuf);
    device const float* q_ptr = static_cast<device const float*>(a.p[0]);
    const ulong q_row_stride = ulong(idx_heads) * 128ul;
    const int valid_rows = min(TM, rows - t0);
    const int n_valid4 = valid_rows * 32;
    for (int h = 0; h < idx_heads; ++h) {
        threadgroup half4* dst_h = reinterpret_cast<threadgroup half4*>(sQ + h * TM * 128);
        for (int idx4 = int(tid); idx4 < n_valid4; idx4 += NTH) {
            const int t_loc = idx4 >> 5;
            const int d4 = idx4 & 31;
            const float4 qv = *reinterpret_cast<device const float4*>(
                q_ptr + ulong(t0 + t_loc) * q_row_stride + ulong(h) * 128ul + ulong(d4 * 4));
            dst_h[idx4] = half4(clamp(qv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
        }
        if (valid_rows < TM) {
            for (int idx4 = n_valid4 + int(tid); idx4 < TM * 32; idx4 += NTH) {
                dst_h[idx4] = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* k_pool_h = static_cast<device half*>(a.p[1]);
    const int nv_eff = int(min(long(max_blocks), nv_max));

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK_all(k_pool_h, dextents<int32_t, 2>(128, nv_eff));
    auto tK = tK_all.slice(0, b0);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ0(sQ, dextents<int32_t, 2>(128, TM));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cDot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    auto cTot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cTot.get_capacity(); ++i) {
        if (cTot.is_valid_element(i)) cTot[i] = 0.0f;
    }
    for (int h = 0; h < idx_heads; ++h) {
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(
            sQ + h * TM * 128, dextents<int32_t, 2>(128, TM));
        op.run(tQ, tK, cDot);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cDot.get_capacity(); ++i) {
            if (cDot.is_valid_element(i)) {
                const float d = cDot[i];
                if (d > 0.0f) cTot[i] += d;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(
        reinterpret_cast<threadgroup float*>(sBuf), dextents<int32_t, 2>(TN, TM));
    cTot.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_score_store_sout_u16<TM, TN, NTH>(sBuf, score_u16, score_stride, max_blocks, idx_block,
                                          rows, t0, b0, base_pos, pos_off, nv_min, uniform_committed, tid);
}

template [[host_name("q4_qsa_score_mpp_dec_devk_sqall_u16_16x64")]]
kernel decltype(q4_qsa_score_mpp_dec_devk_sqall_u16_kernel<16, 64, 4>) q4_qsa_score_mpp_dec_devk_sqall_u16_kernel<16, 64, 4>;

// ---- 2. Pack Q[rows, n_kv, G, 256] float -> contiguous Q_h[n_kv, rows_pad8, 8, 256] half ----
// Grid: {n_kv, ceil(rows / 8), 1}, Threads: 256.
kernel void q4_qsa_pack_q(constant Q4Args& a [[buffer(0)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int rows = a.n[6];
    const int rows_pad = ((rows + 7) & ~7);
    const int G = n_head / n_kv;
    const int kvh = int(group.x);
    const int qi0 = int(group.y) * 8;
    if (qi0 >= rows) return;

    device const float* q_in = static_cast<device const float*>(a.p[0]);
    device half* q_out = static_cast<device half*>(a.p[13]) +
                         (ulong(kvh) * ulong(rows_pad) + ulong(qi0)) * 8ul * 256ul;

    for (int idx4 = int(tid); idx4 < 64 * 64; idx4 += 256) {
        const int r = idx4 >> 6;
        const int d4 = idx4 & 63;
        const int q = r >> 3;
        const int h = r & 7;
        half4 qh = half4(0.0h);
        if (qi0 + q < rows && h < G) {
            device const float* qr = q_in + (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * 256ul;
            qh = half4(clamp(*reinterpret_cast<device const float4*>(qr + d4 * 4),
                             float4(-kQsaHalfMax), float4(kQsaHalfMax)));
        }
        *reinterpret_cast<device half4*>(q_out + ulong(idx4) * 4ul) = qh;
    }
}

// ---- 3. Full-Dim 32x256 Software-Pipelined Streaming Union Metal 4 matmul2d QSA Attention ----

// Pure register ALU NVFP4-G16 decode helpers (bit-exact with engine/metal/src/poly/qwen4.metal).
inline half nvfp4_ue4m3_to_half(uchar c) {
    const ushort bits = (c < 0x7Fu) ? ushort(uint(c) << 7u) : ushort(0u);
    return as_type<half>(bits) * half(0x1.0p+8f);
}

inline half4 nvfp4_unpack4_half(uint p16, half sc) {
    const ushort4 bits = ushort4(
        ((p16 & 8u) << 12u) | ((p16 & 7u) << 9u),
        ((p16 & 0x80u) << 8u) | ((p16 & 0x70u) << 5u),
        ((p16 & 0x800u) << 4u) | ((p16 & 0x700u) << 1u),
        (p16 & 0x8000u) | ((p16 & 0x7000u) >> 3u));
    return (as_type<half4>(bits) * half(0x1.0p+14f)) * sc;
}

struct Q8HalfRow {
    uint2 raw;
    half sc;
};

struct Nvfp4HalfRow {
    uint packed;
    uchar sc_raw;
};

// KV_FMT: 0 = F16, 1 = Q8_0 (with optional 2-segment CoW prefix), 2 = NVFP4-G16 (144 B/head at dim == 256).
template <int KV_FMT, bool HAS_COW = false>
inline void prefetch_kv32x256_cells(device const half* f16_ptr, ulong f16_rs,
                                    device const char* q8_codes, device const half* q8_scales,
                                    device const char* pfx_q8_codes, device const half* pfx_q8_scales,
                                    int pfx_len, int sfx_ring,
                                    ulong cs, ulong ss,
                                    device const uchar* nv4_ptr, device const uchar* pfx_nv4_ptr, int n_kv,
                                    threadgroup const int* cells, int n_sub,
                                    int kvh, ushort tid,
                                    thread Q8HalfRow (&q8_buf)[4],
                                    thread uint4 (&f16_buf)[4],
                                    thread Nvfp4HalfRow (&nv4_buf)[4]) {
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    const ulong sc_off = ulong(kvh * 8) + ulong(lane >> 2u);
#pragma clang loop unroll(full)
    for (int rr = 0; rr < 4; ++rr) {
        const int r_loc = int(warp) * 4 + rr;
        const int cell = (r_loc < n_sub) ? cells[r_loc] : -1;
        if (cell >= 0) {
            if (KV_FMT == 1) {
                const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
                int r_idx = in_pfx ? cell : (cell - pfx_len);
                if (pfx_len > 0 && !in_pfx && sfx_ring > 0) r_idx %= sfx_ring;
                const ulong row = ulong(r_idx);
                device const char* kc = in_pfx ? pfx_q8_codes : q8_codes;
                device const half* ks = in_pfx ? pfx_q8_scales : q8_scales;
                q8_buf[rr].raw = *reinterpret_cast<device const uint2*>(kc + row * cs + col_off);
                q8_buf[rr].sc = ks[row * ss + sc_off];
            } else if (KV_FMT == 2) {
                if (HAS_COW) {
                    const bool in_pfx = (pfx_len > 0 && cell < pfx_len);
                    int r_idx = in_pfx ? cell : (cell - pfx_len);
                    if (pfx_len > 0 && !in_pfx && sfx_ring > 0) r_idx %= sfx_ring;
                    device const uchar* pool = in_pfx ? pfx_nv4_ptr : nv4_ptr;
                    device const uchar* base = pool + (ulong(r_idx) * ulong(n_kv) + ulong(kvh)) * 144ul;
                    nv4_buf[rr].packed = *reinterpret_cast<device const uint*>(base + ulong(lane * 4u));
                    nv4_buf[rr].sc_raw = base[128ul + ulong(lane >> 1u)];
                } else {
                    const ulong row = ulong(cell);
                    device const uchar* base = nv4_ptr + (row * ulong(n_kv) + ulong(kvh)) * 144ul;
                    nv4_buf[rr].packed = *reinterpret_cast<device const uint*>(base + ulong(lane * 4u));
                    nv4_buf[rr].sc_raw = base[128ul + ulong(lane >> 1u)];
                }
            } else {
                const ulong row = ulong(cell);
                f16_buf[rr] = *reinterpret_cast<device const uint4*>(f16_ptr + row * f16_rs + col_off);
            }
        } else {
            if (KV_FMT == 1) { q8_buf[rr].raw = uint2(0u); q8_buf[rr].sc = half(0.0h); }
            else if (KV_FMT == 2) { nv4_buf[rr].packed = 0u; nv4_buf[rr].sc_raw = uchar(0u); }
            else { f16_buf[rr] = uint4(0u); }
        }
    }
}

template <int KV_FMT>
inline void store_kv32x256(thread const Q8HalfRow (&q8_buf)[4],
                           thread const uint4 (&f16_buf)[4],
                           thread const Nvfp4HalfRow (&nv4_buf)[4],
                           threadgroup half* sKV, ushort tid) {
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
#pragma clang loop unroll(full)
    for (int rr = 0; rr < 4; ++rr) {
        const int r_loc = int(warp) * 4 + rr;
        threadgroup half* dst = sKV + r_loc * 256 + int(lane * 8u);
        if (KV_FMT == 1) {
            *reinterpret_cast<threadgroup half4*>(dst) = half4(as_type<char4>(q8_buf[rr].raw.x)) * q8_buf[rr].sc;
            *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(as_type<char4>(q8_buf[rr].raw.y)) * q8_buf[rr].sc;
        } else if (KV_FMT == 2) {
            const half s = nvfp4_ue4m3_to_half(nv4_buf[rr].sc_raw);
            const uint w = nv4_buf[rr].packed;
            *reinterpret_cast<threadgroup half4*>(dst) = nvfp4_unpack4_half(w & 0xFFFFu, s);
            *reinterpret_cast<threadgroup half4*>(dst + 4) = nvfp4_unpack4_half(w >> 16u, s);
        } else {
            *reinterpret_cast<threadgroup uint4*>(dst) = f16_buf[rr];
        }
    }
}

inline int lower_bound_dev(device const int* arr, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

inline void refill_lane_buf(device const int* my_ids, thread int& ptr, int end,
                            thread int (&buf)[4], thread int& b_idx, thread int& b_cnt, bool aligned4) {
    const int rem = end - ptr;
    if (rem <= 0) {
        b_idx = 0;
        b_cnt = 0;
        buf[0] = INT_MAX;
    } else if (aligned4 && rem >= 4 && ((ptr & 3) == 0)) {
        const int4 v = *reinterpret_cast<device const int4*>(my_ids + ptr);
        buf[0] = v.x;
        buf[1] = v.y;
        buf[2] = v.z;
        buf[3] = v.w;
        ptr += 4;
        b_idx = 0;
        b_cnt = 4;
    } else {
        const int c = min(rem, (aligned4 && (ptr & 3) != 0) ? (4 - (ptr & 3)) : 4);
        for (int i = 0; i < c; ++i) buf[i] = my_ids[ptr + i];
        ptr += c;
        b_idx = 0;
        b_cnt = c;
    }
}

inline int merge_tile32_warp0(device const int* my_ids, thread int& ptr, int end,
                              thread int (&buf)[4], thread int& b_idx, thread int& b_cnt,
                              bool aligned4, int ring, uint lane,
                              threadgroup int* s_cells, threadgroup uchar* s_qmask) {
    int n_sub = 0;
    while (n_sub < 32) {
        const int my_v = (lane < 4u && b_idx < b_cnt) ? buf[b_idx] : INT_MAX;
        const int mn = simd_min(my_v);
        if (mn == INT_MAX) break;
        const uint mask = uint(simd_vote::vote_t(simd_ballot(my_v == mn))) & 0xFu;
        int my_run = 32;
        if (lane < 4u && my_v == mn) {
            my_run = 1;
            if (b_idx + 1 < b_cnt && buf[b_idx + 1] == mn + 1) {
                my_run = 2;
                if (b_idx + 2 < b_cnt && buf[b_idx + 2] == mn + 2) {
                    my_run = 3;
                    if (b_idx + 3 < b_cnt && buf[b_idx + 3] == mn + 3) {
                        my_run = 4;
                    }
                }
            }
        }
        const int other_v = (lane < 4u && my_v != mn) ? my_v : INT_MAX;
        const int next_other = simd_min(other_v);
        const int max_gap = (next_other == INT_MAX) ? 32 : min(32, next_other - mn);
        const int step = min(min(simd_min(my_run), max_gap), 32 - n_sub);
        if (int(lane) < step) {
            int tok = mn + int(lane);
            if (ring > 0) tok %= ring;
            s_cells[n_sub + int(lane)] = tok;
            s_qmask[n_sub + int(lane)] = uchar(mask);
        }
        n_sub += step;
        if (lane < 4u && my_v == mn) {
            b_idx += step;
            if (b_idx >= b_cnt) {
                refill_lane_buf(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4);
            }
        }
    }
    return n_sub;
}

template <int KV_FMT, bool SPLIT_K, bool HAS_COW = false>
kernel void q4_qsa_attend_union_mpp_kernel(constant Q4Args& a [[buffer(0)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]]) {
    // Warp-0 SIMD-parallel run-length 4-way streaming merge: groups kQT=4 consecutive query tokens (32 rows),
    // works for ANY idx_block (1, 4, 8, 16, 32, 64) with 18.6 KiB TG mem and coalesced int4 sel_ids loads.
    // On idx_block >= 4 (Qwen4 uses idx_block=4), emits 4 consecutive tokens per SIMD step (8 steps per 32-tok tile).
    constexpr int kQT = 4;
    constexpr int kQR = 32;
    constexpr int kHeadsPerWarp = 4;
    threadgroup half sKV[32 * 256];            // 16,384 B (also holds float sS[32*32] during softmax)
    threadgroup half sP[kQR * 32];             //  2,048 B
    threadgroup int s_cells[32];               //    128 B
    threadgroup uchar s_qmask[32];             //     32 B
    threadgroup float s_m[kQR];                //    128 B
    threadgroup float s_l[kQR];                //    128 B
    threadgroup float s_alpha[kQR];            //    128 B
    threadgroup int s_n_ids[kQT];              //     16 B
    threadgroup int s_ptr[kQT];                //     16 B
    threadgroup int s_end[kQT];                //     16 B
    threadgroup int s_n_sub;                   //      4 B
    threadgroup atomic_uint s_sorted_ok;       //      4 B

    const int sel_cap = a.n[0];
    const int n_splits = a.n[1];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = a.n[5];
    const int rows = a.n[6];
    const int rows_pad = ((rows + 7) & ~7);
    const float scale = a.f[0];

    const int kvh = int(group.x);
    const int qi0 = int(group.y) * kQT;
    const int split_id = SPLIT_K ? int(group.z) : 0;
    const int qt_here = min(kQT, rows - qi0);
    if (qt_here <= 0) return;

    const int G = n_head / n_kv;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const uchar* k_nv4 = static_cast<device const uchar*>(a.p[1]);
    device const uchar* v_nv4 = static_cast<device const uchar*>(a.p[2]);
    device const uchar* pfx_k_nv4 = static_cast<device const uchar*>(a.pfx_p[0]);
    device const uchar* pfx_v_nv4 = static_cast<device const uchar*>(a.pfx_p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[3]);
    device const half* k_scales = static_cast<device const half*>(a.p[4]);
    device const char* v_codes = static_cast<device const char*>(a.p[5]);
    device const half* v_scales = static_cast<device const half*>(a.p[6]);
    device const char* pfx_k_codes = static_cast<device const char*>(a.pfx_p[0]);
    device const half* pfx_k_scales = static_cast<device const half*>(a.pfx_p[1]);
    device const char* pfx_v_codes = static_cast<device const char*>(a.pfx_p[2]);
    device const half* pfx_v_scales = static_cast<device const half*>(a.pfx_p[3]);
    const int pfx_len = ((KV_FMT == 1 || (KV_FMT == 2 && HAS_COW)) && a.pfx_len > 0) ? a.pfx_len : 0;
    const int eff_ring = (pfx_len > 0) ? 0 : ring;
    const int sfx_ring = (pfx_len > 0) ? ring : 0;
    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device half* q_h_base = static_cast<device half*>(a.p[13]) +
                            (ulong(kvh) * ulong(rows_pad) + ulong(qi0)) * 8ul * 256ul;

    const ulong k_cs = a.kv_rs;
    const ulong k_ss = k_cs >> 5;
    const ulong v_cs = a.v_rs;
    const ulong v_ss = v_cs >> 5;
    const ulong kv_f16_rs = ulong(n_kv) * 256ul;

    if (tid < uint(kQT)) {
        int ni = (int(tid) < qt_here) ? sel_count[qi0 + int(tid)] : 0;
        if (KV_FMT == 2) ni = max(0, min(ni, sel_cap));
        s_n_ids[tid] = ni;
    }
    if (tid < uint(kQR)) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    if (tid == 0u) atomic_store_explicit(&s_sorted_ok, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Verify strictly increasing non-negative sel_ids across all qt_here rows (100% true for q4_qsa_topk!).
    {
        bool local_ok = true;
        for (int q = 0; q < qt_here && local_ok; ++q) {
            const int ni = s_n_ids[q];
            device const int* ids_q = sel_ids + ulong(qi0 + q) * ulong(sel_cap);
            for (int j = int(tid); j < ni; j += 256) {
                const int v = ids_q[j];
                if (v < 0 || (j + 1 < ni && v >= ids_q[j + 1])) {
                    local_ok = false;
                    break;
                }
            }
        }
        if (!local_ok) atomic_store_explicit(&s_sorted_ok, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool use_union = (atomic_load_explicit(&s_sorted_ok, memory_order_relaxed) != 0u);

    // Initialize per-row [s_ptr, s_end) ranges (for Split-K, partition exact disjoint token-value intervals!).
    if (use_union && tid < uint(kQT)) {
        const int q = int(tid);
        if (q < qt_here) {
            const int ni = s_n_ids[q];
            if (!SPLIT_K || n_splits <= 1) {
                s_ptr[q] = 0;
                s_end[q] = ni;
            } else {
                int q_ref = 0;
                int n_ref = s_n_ids[0];
                for (int r = 1; r < qt_here; ++r) {
                    if (s_n_ids[r] > n_ref) {
                        n_ref = s_n_ids[r];
                        q_ref = r;
                    }
                }
                device const int* ids_ref = sel_ids + ulong(qi0 + q_ref) * ulong(sel_cap);
                const int lo_val = (split_id == 0 || n_ref <= 0)
                                       ? 0
                                       : ids_ref[int((long(n_ref) * long(split_id)) / long(n_splits))];
                const int hi_val = (split_id + 1 >= n_splits || n_ref <= 0)
                                       ? INT_MAX
                                       : ids_ref[int((long(n_ref) * long(split_id + 1)) / long(n_splits))];
                device const int* ids_q = sel_ids + ulong(qi0 + q) * ulong(sel_cap);
                s_ptr[q] = (lo_val == 0) ? 0 : lower_bound_dev(ids_q, ni, lo_val);
                s_end[q] = (hi_val == INT_MAX) ? ni : lower_bound_dev(ids_q, ni, hi_val);
            }
        } else {
            s_ptr[q] = 0;
            s_end[q] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(q_h_base, dextents<int32_t, 2>(256, kQR));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(256, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(32, kQR));
    threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);

    constexpr auto d_qk = matmul2d_descriptor(kQR, 32, 256, false, true, false);
    constexpr auto d_pv = matmul2d_descriptor(kQR, 256, 32, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<8>> op_qk;
    matmul2d<d_pv, execution_simdgroups<8>> op_pv;

    auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    Q8HalfRow q8_buf[4];
    uint4 f16_buf[4];
    Nvfp4HalfRow nv4_buf[4];

    if (use_union) {
        // Warp-0 4-lane SIMD-parallel run-length streaming merge: coalesced int4 loads, 4-tok/step on idx_block>=4!
        const bool aligned4 = ((ulong(sel_cap) & 3ul) == 0ul) && ((ulong(sel_ids) & 15ul) == 0ul);
        device const int* my_ids = (warp == 0u && int(lane) < qt_here)
            ? (sel_ids + ulong(qi0 + int(lane)) * ulong(sel_cap))
            : nullptr;
        int ptr = (warp == 0u && int(lane) < qt_here) ? s_ptr[lane] : 0;
        const int end = (warp == 0u && int(lane) < qt_here) ? s_end[lane] : 0;
        int buf[4];
        int b_idx = 0;
        int b_cnt = 0;
        if (warp == 0u) {
            if (lane < 4u) {
                refill_lane_buf(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4);
            }
            const int n0 = merge_tile32_warp0(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4, eff_ring, lane,
                                              s_cells, s_qmask);
            if (lane == 0u) s_n_sub = n0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        while (true) {
            const int n_sub = s_n_sub;
            if (n_sub == 0) break;

            // 1) Load & dequant K[32, 256] -> sKV, ONE full-dim matmul2d(kQR, 32, 256), overlap V prefetch!
            prefetch_kv32x256_cells<KV_FMT, HAS_COW>(k_f16, kv_f16_rs, k_codes, k_scales, pfx_k_codes, pfx_k_scales,
                                                     pfx_len, sfx_ring, k_cs, k_ss,
                                                     k_nv4, pfx_k_nv4, n_kv, s_cells, n_sub, kvh, tid,
                                                     q8_buf, f16_buf, nv4_buf);
            store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tKV, cS);
            prefetch_kv32x256_cells<KV_FMT, HAS_COW>(v_f16, kv_f16_rs, v_codes, v_scales, pfx_v_codes, pfx_v_scales,
                                                     pfx_len, sfx_ring, v_cs, v_ss,
                                                     v_nv4, pfx_v_nv4, n_kv, s_cells, n_sub, kvh, tid,
                                                     q8_buf, f16_buf, nv4_buf);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2) Scatter cS -> sS -> warp-parallel masked online softmax -> sP[kQR, 32]
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    const auto ids = cS.get_multidimensional_index(i);
                    sS[ids[1] * 32 + ids[0]] = cS[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int q_warp = int(warp * uint(kHeadsPerWarp)) >> 3;
            const bool tok_valid = (int(lane) < n_sub) && (((s_qmask[lane] >> uint(q_warp)) & 1u) != 0u);
            for (int rr = 0; rr < kHeadsPerWarp; ++rr) {
                const int r = int(warp) * kHeadsPerWarp + rr;
                const int h = r & 7;
                const bool valid = tok_valid && (h < G);
                const float sc = valid ? (sS[r * 32 + int(lane)] * scale) : -FLT_MAX;
                const float m_tile = simd_max(sc);
                const bool has_any = (m_tile > -FLT_MAX * 0.5f);
                const float m_old = s_m[r];
                const float m_new = has_any ? max(m_old, m_tile) : m_old;
                const float alpha = (has_any && m_old > -FLT_MAX * 0.5f) ? exp(m_old - m_new) : 1.0f;
                const float w = (valid && has_any) ? exp(sc - m_new) : 0.0f;
                const float l_tile = simd_sum(w);
                sP[r * 32 + int(lane)] = half(w);
                if (lane == 0u) {
                    s_alpha[r] = alpha;
                    s_m[r] = m_new;
                    if (has_any) s_l[r] = (m_old > -FLT_MAX * 0.5f) ? fma(s_l[r], alpha, l_tile) : l_tile;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3) Rescale cO in registers, store prefetched V -> sKV, ONE full-dim matmul2d(kQR, 256, 32)!
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    const auto ids = cO.get_multidimensional_index(i);
                    cO[i] *= s_alpha[ids[1]];
                }
            }
            store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_pv.run(tP, tKV, cO);
            // Prepare next 32-token union tile in Warp 0 before the shared bottom barrier!
            if (warp == 0u) {
                const int nn = merge_tile32_warp0(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4, eff_ring, lane,
                                                  s_cells, s_qmask);
                if (lane == 0u) s_n_sub = nn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // Exact per-row fallback for arbitrary/unsorted/duplicate/negative sel_ids (e.g. synthetic unit tests).
        for (int q_act = 0; q_act < qt_here; ++q_act) {
            const int ni = s_n_ids[q_act];
            const int n_tiles = (ni + 31) >> 5;
            const int t_begin = SPLIT_K ? ((n_tiles * split_id) / n_splits) : 0;
            const int t_end = SPLIT_K ? ((n_tiles * (split_id + 1)) / n_splits) : n_tiles;
            device const int* ids_q = sel_ids + ulong(qi0 + q_act) * ulong(sel_cap);

            for (int ti = t_begin; ti < t_end; ++ti) {
                const int c0 = ti * 32;
                const int n_sub = min(32, ni - c0);
                if (tid < 32u) {
                    int cell = (int(tid) < n_sub) ? ids_q[c0 + int(tid)] : -1;
                    if (cell >= 0 && eff_ring > 0) cell %= eff_ring;
                    s_cells[tid] = cell;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                prefetch_kv32x256_cells<KV_FMT, HAS_COW>(k_f16, kv_f16_rs, k_codes, k_scales, pfx_k_codes, pfx_k_scales,
                                                         pfx_len, sfx_ring, k_cs, k_ss,
                                                         k_nv4, pfx_k_nv4, n_kv, s_cells, n_sub, kvh, tid,
                                                         q8_buf, f16_buf, nv4_buf);
                store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                op_qk.run(tQ, tKV, cS);
                prefetch_kv32x256_cells<KV_FMT, HAS_COW>(v_f16, kv_f16_rs, v_codes, v_scales, pfx_v_codes, pfx_v_scales,
                                                         pfx_len, sfx_ring, v_cs, v_ss,
                                                         v_nv4, pfx_v_nv4, n_kv, s_cells, n_sub, kvh, tid,
                                                         q8_buf, f16_buf, nv4_buf);
                threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        const auto ids = cS.get_multidimensional_index(i);
                        sS[ids[1] * 32 + ids[0]] = cS[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int rr = 0; rr < kHeadsPerWarp; ++rr) {
                    const int r = int(warp) * kHeadsPerWarp + rr;
                    const int q = r >> 3;
                    const int h = r & 7;
                    const bool valid = (q == q_act && h < G && int(lane) < n_sub && s_cells[lane] >= 0);
                    const float sc = valid ? (sS[r * 32 + int(lane)] * scale) : -FLT_MAX;
                    const float m_tile = simd_max(sc);
                    const bool has_any = (m_tile > -FLT_MAX * 0.5f);
                    const float m_old = s_m[r];
                    const float m_new = has_any ? max(m_old, m_tile) : m_old;
                    const float alpha = (has_any && m_old > -FLT_MAX * 0.5f) ? exp(m_old - m_new) : 1.0f;
                    const float w = (valid && has_any) ? exp(sc - m_new) : 0.0f;
                    const float l_tile = simd_sum(w);
                    sP[r * 32 + int(lane)] = half(w);
                    if (lane == 0u) {
                        s_alpha[r] = alpha;
                        s_m[r] = m_new;
                        if (has_any) s_l[r] = (m_old > -FLT_MAX * 0.5f) ? fma(s_l[r], alpha, l_tile) : l_tile;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        const auto ids = cO.get_multidimensional_index(i);
                        cO[i] *= s_alpha[ids[1]];
                    }
                }
                store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                op_pv.run(tP, tKV, cO);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (SPLIT_K) {
        device float* part_acc = static_cast<device float*>(a.p[9]);
        device float* part_m = static_cast<device float*>(a.p[10]);
        device float* part_l = static_cast<device float*>(a.p[11]);
        if (tid < uint(kQR)) {
            const int q = int(tid >> 3u);
            const int h = int(tid & 7u);
            if (q < qt_here && h < G) {
                const ulong ml_idx = (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_splits) + ulong(split_id);
                part_m[ml_idx] = s_m[tid];
                part_l[ml_idx] = s_l[tid];
            }
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                const auto ids = cO.get_multidimensional_index(i);
                const int r = int(ids[1]);
                const int q = r >> 3;
                const int h = r & 7;
                if (q < qt_here && h < G) {
                    const ulong slot = (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * ulong(n_splits) + ulong(split_id);
                    part_acc[slot * 256ul + ulong(ids[0])] = cO[i];
                }
            }
        }
    } else {
        device float* out = static_cast<device float*>(a.p[9]);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                const auto ids = cO.get_multidimensional_index(i);
                const int r = int(ids[1]);
                const int q = r >> 3;
                const int h = r & 7;
                if (q < qt_here && h < G) {
                    const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                    const ulong base = (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * 256ul;
                    out[base + ulong(ids[0])] = cO[i] * inv_l;
                }
            }
        }
    }
}

template [[host_name("q4_qsa_attend_union_split_mpp_q8")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<1, true, false>) q4_qsa_attend_union_mpp_kernel<1, true, false>;
template [[host_name("q4_qsa_attend_union_split_mpp_f16")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<0, true, false>) q4_qsa_attend_union_mpp_kernel<0, true, false>;
template [[host_name("q4_qsa_attend_union_split_mpp_nvfp4")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<2, true, false>) q4_qsa_attend_union_mpp_kernel<2, true, false>;
template [[host_name("q4_qsa_attend_union_split_mpp_nvfp4_cow")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<2, true, true>) q4_qsa_attend_union_mpp_kernel<2, true, true>;

// ---- 4. Opt-in Apple10 4-Barrier Parallel-Merge Overlapped-Prefetch Metal 4 matmul2d QSA Prefill V3 ----
// STRATA_METAL_QSA_PREFILL_V3=1 (default OFF), STRATA_METAL_QSA_PREFILL_V3_FAST=1 (default OFF).
// kQT=2, kM=16, kNK=32, SG=8, device half Q from a.p[13], 19,956 B TGSM:
// - Zero-TGSM 32-lane O(log 32) simd_shuffle parallel merge (merge_tile_pmerge_warp0) + unified unsorted/dup/neg fallback.
// - 4-barrier register-prefetched KV pipeline (supports Q8_0, FP16, ring > 0, and ring == 0 fast specialization).
// - Separate sS (no aliasing with sKV), cS.store(tS), fast::exp2 online softmax with register m_run/l_run,
//   any_changed rescale skip, and single cO[16, 256] PV accumulator.

template <bool HAS_RING = true>
inline int merge_tile_pmerge_warp0(device const int* ids0, thread int& p0, int e0,
                                   device const int* ids1, thread int& p1, int e1,
                                   int eff_ring, uint lane,
                                   threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    const int x = (p0 + int(lane) < e0) ? ids0[p0 + int(lane)] : INT_MAX;
    const int y = (p1 + int(lane) < e1) ? ids1[p1 + int(lane)] : INT_MAX;
    const int x0 = simd_shuffle(x, 0u);
    const int y0 = simd_shuffle(y, 0u);
    if (x0 == INT_MAX && y0 == INT_MAX) return 0;

    // Exact branchless 5-shuffle lower_bound in y[0..31] for x (returns 0..32, all 32 lanes uniform).
    uint pb = 0u;
    if (simd_shuffle(y, ushort(pb | 16u)) < x) pb |= 16u;
    if (simd_shuffle(y, ushort(pb |  8u)) < x) pb |=  8u;
    if (simd_shuffle(y, ushort(pb |  4u)) < x) pb |=  4u;
    if (simd_shuffle(y, ushort(pb |  2u)) < x) pb |=  2u;
    if (simd_shuffle(y, ushort(pb |  1u)) < x) pb |=  1u;
    const int rb = (pb > 0u || y0 < x) ? int(pb + 1u) : 0;
    const int y_at_rb = simd_shuffle(y, ushort(rb & 31));
    const bool dup_b = (x != INT_MAX) && (rb < 32) && (y_at_rb == x);

    uint pa = 0u;
    if (simd_shuffle(x, ushort(pa | 16u)) < y) pa |= 16u;
    if (simd_shuffle(x, ushort(pa |  8u)) < y) pa |=  8u;
    if (simd_shuffle(x, ushort(pa |  4u)) < y) pa |=  4u;
    if (simd_shuffle(x, ushort(pa |  2u)) < y) pa |=  2u;
    if (simd_shuffle(x, ushort(pa |  1u)) < y) pa |=  1u;
    const int ra = (pa > 0u || x0 < y) ? int(pa + 1u) : 0;
    const int x_at_ra = simd_shuffle(x, ushort(ra & 31));
    const bool dup_a = (y != INT_MAX) && (ra < 32) && (x_at_ra == y);

    const uint lane_mask = (1u << lane) - 1u;
    const uint dup_a_mask = uint(simd_vote::vote_t(simd_ballot(dup_b)));
    const uint dup_b_mask = uint(simd_vote::vote_t(simd_ballot(dup_a)));
    const int out_a = int(lane) + rb - int(popcount(dup_a_mask & lane_mask));
    const int out_b = ra + int(lane) - int(popcount(dup_b_mask & lane_mask));

    const bool emit_a = (x != INT_MAX) && (out_a < 32);
    const bool emit_b = (y != INT_MAX) && (!dup_a) && (out_b < 32);
    const int n_a = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_a)))));
    const int n_b = int(popcount(uint(simd_vote::vote_t(simd_ballot(emit_b)))));
    const int n_sub = n_a + n_b;
    if (n_sub == 0) return 0;

    const int my_max = max(emit_a ? x : -1, emit_b ? y : -1);
    const int last_val = simd_max(my_max);
    p0 += int(popcount(uint(simd_vote::vote_t(simd_ballot(x <= last_val)))));
    p1 += int(popcount(uint(simd_vote::vote_t(simd_ballot(y <= last_val)))));

    if (emit_a) {
        int tok = x;
        if constexpr (HAS_RING) {
            if (eff_ring > 0) tok %= eff_ring;
        }
        dst_cells[out_a] = tok;
        dst_qmask[out_a] = dup_b ? uchar(3u) : uchar(1u);
    }
    if (emit_b) {
        int tok = y;
        if constexpr (HAS_RING) {
            if (eff_ring > 0) tok %= eff_ring;
        }
        dst_cells[out_b] = tok;
        dst_qmask[out_b] = uchar(2u);
    }
    return n_sub;
}

template <bool HAS_RING = true>
inline int next_tile_v3_warp0(bool use_merge,
                              device const int* sel_ids, int sel_cap, int qi0, int qt_here,
                              threadgroup const int* s_n_ids,
                              device const int* ids0, thread int& p0, int e0,
                              device const int* ids1, thread int& p1, int e1,
                              thread int& fb_q, thread int& fb_pos,
                              int eff_ring, uint lane,
                              threadgroup int* dst_cells, threadgroup uchar* dst_qmask) {
    if (use_merge) {
        return merge_tile_pmerge_warp0<HAS_RING>(ids0, p0, e0, ids1, p1, e1, eff_ring, lane, dst_cells, dst_qmask);
    }
    while (fb_q < qt_here && fb_pos >= s_n_ids[fb_q]) {
        ++fb_q;
        fb_pos = 0;
    }
    if (fb_q >= qt_here) return 0;
    const int n_sub = min(32, s_n_ids[fb_q] - fb_pos);
    if (int(lane) < n_sub) {
        device const int* ids_q = sel_ids + ulong(qi0 + fb_q) * ulong(sel_cap);
        int cell = ids_q[fb_pos + int(lane)];
        if (cell >= 0) {
            if constexpr (HAS_RING) {
                if (eff_ring > 0) cell %= eff_ring;
            }
            dst_cells[lane] = cell;
            dst_qmask[lane] = uchar(1u << uint(fb_q));
        } else {
            dst_cells[lane] = -1;
            dst_qmask[lane] = 0u;
        }
    }
    fb_pos += n_sub;
    return n_sub;
}

inline void softmax32_v3_multi(threadgroup const float* sS, threadgroup const uchar* qmask, int n_sub,
                               int G, int qt_here, float scale_log2, uint warp, uint lane,
                               thread float (&m_run)[2], thread float (&l_run)[2],
                               threadgroup half* sP, threadgroup float* s_alpha, threadgroup uint* s_sg_changed) {
    const int r0 = int(warp) * 2;
    const int q_idx = r0 >> 3;
    const bool tok_valid = (int(lane) < n_sub) && (((qmask[lane] >> uint(q_idx)) & 1u) != 0u) && (q_idx < qt_here);
    bool any_row_chg = false;
#pragma clang loop unroll(full)
    for (int rr = 0; rr < 2; ++rr) {
        const int r = r0 + rr;
        const int h = r & 7;
        const bool valid = tok_valid && (h < G);
        const float sc = valid ? (sS[r * 32 + int(lane)] * scale_log2) : -FLT_MAX;
        const float m_tile = simd_max(sc);
        const bool has_any = (m_tile > -FLT_MAX * 0.5f);
        const float m_old = m_run[rr];
        const bool m_old_valid = (m_old > -FLT_MAX * 0.5f);
        const bool chg = m_old_valid && has_any && (m_tile > m_old);
        const float m_new = has_any ? (m_old_valid ? max(m_old, m_tile) : m_tile) : m_old;
        const float alpha = chg ? fast::exp2(m_old - m_new) : 1.0f;
        const float w = (valid && has_any) ? fast::exp2(sc - m_new) : 0.0f;
        const float l_tile = simd_sum(w);
        sP[r * 32 + int(lane)] = half(w);
        m_run[rr] = m_new;
        if (has_any) {
            l_run[rr] = m_old_valid ? fma(l_run[rr], alpha, l_tile) : l_tile;
        }
        if (lane == 0u) s_alpha[r] = alpha;
        any_row_chg |= chg;
    }
    const uint sg_chg = simd_any(any_row_chg) ? 1u : 0u;
    if (lane == 0u) s_sg_changed[warp] = sg_chg;
}

// KV_FMT: 0 = F16, 1 = Q8_0, 2 = NVFP4-G16 (144 B/head at dim == 256).
template <int KV_FMT, bool HAS_RING = true>
kernel void q4_qsa_attend_batch_v3_mpp_kernel(constant Q4Args& a [[buffer(0)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int kQT = 2;
    constexpr int kM = 16;
    constexpr int kNK = 32;
    constexpr int SG = 8;
    constexpr int NTH = SG * 32;
    constexpr float kLog2E = 1.4426950408889634f;

    constexpr int kTgsmBytes =
        kNK * 256 * 2 +
        kM * kNK * 4 +
        kM * kNK * 2 +
        2 * kNK * 4 +
        2 * kNK +
        kM * 4 +
        kM * 4 +
        SG * 4 +
        kQT * 4 +
        2 * 4 +
        4;
    static_assert(kTgsmBytes <= 30720, "q4_qsa_attend_batch_v3_mpp_kernel TGSM must be <= 30 KiB");

    threadgroup uint4 sKV_raw[kNK * 32];
    threadgroup uint4 sS_raw[(kM * kNK) / 4];
    threadgroup uint4 sP_raw[(kM * kNK) / 8];
    threadgroup int s_cells[2][kNK];
    threadgroup uchar s_qmask[2][kNK];
    threadgroup float s_alpha[kM];
    threadgroup float s_l[kM];
    threadgroup uint s_sg_changed[SG];
    threadgroup int s_n_ids[kQT];
    threadgroup int s_n_sub[2];
    threadgroup atomic_uint s_sorted_ok;

    threadgroup half* sKV = reinterpret_cast<threadgroup half*>(sKV_raw);
    threadgroup float* sS = reinterpret_cast<threadgroup float*>(sS_raw);
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sP_raw);

    const int sel_cap = a.n[0];
    const int n_head = a.n[3];
    const int n_kv = a.n[4];
    const int ring = HAS_RING ? a.n[5] : 0;
    const int rows = a.n[6];
    const int rows_pad = ((rows + 7) & ~7);
    const float scale_log2 = a.f[0] * kLog2E;

    const int kvh = int(group.x);
    const int qi0 = int(group.y) * kQT;
    const int qt_here = min(kQT, rows - qi0);
    if (qt_here <= 0) return;

    const int G = n_head / n_kv;
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;

    device const int* sel_ids = static_cast<device const int*>(a.p[7]);
    device const int* sel_count = static_cast<device const int*>(a.p[8]);
    device float* out = static_cast<device float*>(a.p[9]);

    if (tid < 2u) {
        const int c = (int(tid) < qt_here) ? sel_count[qi0 + int(tid)] : 0;
        s_n_ids[tid] = clamp(c, 0, max(0, sel_cap));
    }
    if (tid == 0u) {
        atomic_store_explicit(&s_sorted_ok, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s_n_ids[0] <= 0 && s_n_ids[1] <= 0) {
        const int total = G * 256;
        for (int q = 0; q < qt_here; ++q) {
            device float* ob = out + (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G)) * 256ul;
            for (int idx = int(tid); idx < total; idx += NTH) {
                ob[ulong(idx)] = 0.0f;
            }
        }
        return;
    }

    device const half* k_f16 = (KV_FMT == 0) ? static_cast<device const half*>(a.p[1]) : nullptr;
    device const half* v_f16 = (KV_FMT == 0) ? static_cast<device const half*>(a.p[2]) : nullptr;
    device const uchar* k_nv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.p[1]) : nullptr;
    device const uchar* v_nv4 = (KV_FMT == 2) ? static_cast<device const uchar*>(a.p[2]) : nullptr;
    device const char* k_codes = (KV_FMT == 1) ? static_cast<device const char*>(a.p[3]) : nullptr;
    device const half* k_scales = (KV_FMT == 1) ? static_cast<device const half*>(a.p[4]) : nullptr;
    device const char* v_codes = (KV_FMT == 1) ? static_cast<device const char*>(a.p[5]) : nullptr;
    device const half* v_scales = (KV_FMT == 1) ? static_cast<device const half*>(a.p[6]) : nullptr;
    const int eff_ring = HAS_RING ? ring : 0;

    const ulong k_cs = (KV_FMT == 1) ? a.kv_rs : 0ul;
    const ulong k_ss = k_cs >> 5;
    const ulong v_cs = (KV_FMT == 1) ? a.v_rs : 0ul;
    const ulong v_ss = v_cs >> 5;
    const ulong kv_f16_rs = (KV_FMT == 0) ? (ulong(n_kv) * 256ul) : 0ul;

    device half* q_h_base = static_cast<device half*>(a.p[13]) +
                            (ulong(kvh) * ulong(rows_pad) + ulong(qi0)) * 8ul * 256ul;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(q_h_base, dextents<int32_t, 2>(256, kM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tKV(sKV, dextents<int32_t, 2>(256, kNK));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(kNK, kM));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sS, dextents<int32_t, 2>(kNK, kM));

    constexpr auto d_qk = matmul2d_descriptor(kM, kNK, 256, false, true, false);
    constexpr auto d_pv = matmul2d_descriptor(kM, 256, kNK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk, execution_simdgroups<SG>> op_qk;
    matmul2d<d_pv, execution_simdgroups<SG>> op_pv;

    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    {
        bool local_ok = true;
        for (int q = 0; q < qt_here && local_ok; ++q) {
            const int ni = s_n_ids[q];
            device const int* ids_q = sel_ids + ulong(qi0 + q) * ulong(sel_cap);
            for (int j = int(tid); j < ni; j += NTH) {
                const int v = ids_q[j];
                if (v < 0 || v == INT_MAX || (j + 1 < ni && v >= ids_q[j + 1])) {
                    local_ok = false;
                    break;
                }
            }
        }
        if (!local_ok) {
            atomic_store_explicit(&s_sorted_ok, 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool use_merge = (atomic_load_explicit(&s_sorted_ok, memory_order_relaxed) != 0u);

    device const int* ids0 = sel_ids + ulong(qi0) * ulong(sel_cap);
    device const int* ids1 = (qt_here > 1) ? (sel_ids + ulong(qi0 + 1) * ulong(sel_cap)) : nullptr;
    const int e0 = s_n_ids[0];
    const int e1 = s_n_ids[1];
    int p0 = 0;
    int p1 = 0;
    int fb_q = 0;
    int fb_pos = 0;

    if (warp == 0u) {
        const int n0 = next_tile_v3_warp0<HAS_RING>(use_merge, sel_ids, sel_cap, qi0, qt_here, s_n_ids,
                                                    ids0, p0, e0, ids1, p1, e1, fb_q, fb_pos,
                                                    eff_ring, lane, s_cells[0], s_qmask[0]);
        if (lane == 0u) s_n_sub[0] = n0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    int n_sub = s_n_sub[0];

    Q8HalfRow q8_buf[4];
    uint4 f16_buf[4];
    Nvfp4HalfRow nv4_buf[4];
    if (n_sub > 0) {
        prefetch_kv32x256_cells<KV_FMT>(k_f16, kv_f16_rs, k_codes, k_scales, nullptr, nullptr, 0, 0,
                                        k_cs, k_ss, k_nv4, nullptr, n_kv, s_cells[0], n_sub, kvh, tid,
                                        q8_buf, f16_buf, nv4_buf);
    }

    while (n_sub > 0) {
        store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto cS = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
            op_qk.run(tQ, tKV, cS);
            cS.store(tS);
        }
        prefetch_kv32x256_cells<KV_FMT>(v_f16, kv_f16_rs, v_codes, v_scales, nullptr, nullptr, 0, 0,
                                        v_cs, v_ss, v_nv4, nullptr, n_kv, s_cells[cur], n_sub, kvh, tid,
                                        q8_buf, f16_buf, nv4_buf);
        const int nxt = cur ^ 1;
        if (warp == 0u) {
            const int nn = next_tile_v3_warp0<HAS_RING>(use_merge, sel_ids, sel_cap, qi0, qt_here, s_n_ids,
                                                        ids0, p0, e0, ids1, p1, e1, fb_q, fb_pos,
                                                        eff_ring, lane, s_cells[nxt], s_qmask[nxt]);
            if (lane == 0u) s_n_sub[nxt] = nn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
        softmax32_v3_multi(sS, s_qmask[cur], n_sub, G, qt_here, scale_log2, warp, lane,
                           m_run, l_run, sP, s_alpha, s_sg_changed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_changed = 0u;
#pragma clang loop unroll(full)
        for (int sgi = 0; sgi < SG; ++sgi) any_changed |= s_sg_changed[sgi];
        if (any_changed != 0u) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    cO[i] *= s_alpha[cO.get_multidimensional_index(i)[1]];
                }
            }
        }
        op_pv.run(tP, tKV, cO);

        cur = nxt;
        n_sub = s_n_sub[cur];
        if (n_sub > 0) {
            prefetch_kv32x256_cells<KV_FMT>(k_f16, kv_f16_rs, k_codes, k_scales, nullptr, nullptr, 0, 0,
                                            k_cs, k_ss, k_nv4, nullptr, n_kv, s_cells[cur], n_sub, kvh, tid,
                                            q8_buf, f16_buf, nv4_buf);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#pragma clang loop unroll(full)
    for (int rr = 0; rr < 2; ++rr) {
        const int r = int(warp) * 2 + rr;
        if (lane == 0u) s_l[r] = l_run[rr];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            const int r = int(ids[1]);
            const int q = r >> 3;
            const int h = r & 7;
            if (q < qt_here && h < G) {
                const float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                const ulong base = (ulong(qi0 + q) * ulong(n_head) + ulong(kvh * G + h)) * 256ul;
                out[base + ulong(ids[0])] = cO[i] * inv_l;
            }
        }
    }
}

template [[host_name("q4_qsa_attend_batch_v3_mpp_q8_8")]]
kernel decltype(q4_qsa_attend_batch_v3_mpp_kernel<1, true>) q4_qsa_attend_batch_v3_mpp_kernel<1, true>;
template [[host_name("q4_qsa_attend_batch_v3_mpp_f16_8")]]
kernel decltype(q4_qsa_attend_batch_v3_mpp_kernel<0, true>) q4_qsa_attend_batch_v3_mpp_kernel<0, true>;
template [[host_name("q4_qsa_attend_batch_v3_mpp_nvfp4_8")]]
kernel decltype(q4_qsa_attend_batch_v3_mpp_kernel<2, true>) q4_qsa_attend_batch_v3_mpp_kernel<2, true>;
template [[host_name("q4_qsa_attend_batch_v3_mpp_q8_8_nopfx")]]
kernel decltype(q4_qsa_attend_batch_v3_mpp_kernel<1, false>) q4_qsa_attend_batch_v3_mpp_kernel<1, false>;
template [[host_name("q4_qsa_attend_batch_v3_mpp_nvfp4_8_nopfx")]]
kernel decltype(q4_qsa_attend_batch_v3_mpp_kernel<2, false>) q4_qsa_attend_batch_v3_mpp_kernel<2, false>;
