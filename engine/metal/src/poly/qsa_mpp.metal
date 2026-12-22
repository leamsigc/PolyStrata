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
    long pos;
    long turn0;
    ulong stride;
    ulong kv_rs;
    ulong v_rs;
    int n[12];
    uint snaps;
    float f[4];
    int pad;
};

constant float kQsaHalfMax = 65504.0f;

// ---- 1. Metal 4 matmul2d QSA Indexer Scoring (supports at != nullptr!) ----

inline half4 qsa_mpp_load_k_h4(device const float* k_pool, ulong b, int d4) {
    const float4 kv = *reinterpret_cast<device const float4*>(k_pool + b * 128ul + ulong(d4 * 4));
    return half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
}
inline half4 qsa_mpp_load_k_h4(device const half* k_pool, ulong b, int d4) {
    return *reinterpret_cast<device const half4*>(k_pool + b * 128ul + ulong(d4 * 4));
}

template <int TM, int TN, int SG, typename PoolT>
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

    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_max = (base_pos + long(t_last) + 1l) / long(idx_block);

    if (long(b0) >= nv_max) {
        for (int idx = int(tid); idx < TM * TN; idx += NTH) {
            const int r = idx / TN;
            const int c = idx % TN;
            const int t = t0 + r;
            const int b = b0 + c;
            if (t < rows && b < max_blocks) {
                score[ulong(t) * ulong(score_stride) + ulong(b)] = -INFINITY;
            }
        }
        return;
    }

    device const float* q_ptr = static_cast<device const float*>(a.p[0]);
    device const PoolT* k_pool = static_cast<device const PoolT*>(a.p[1]);

    for (int idx4 = int(tid); idx4 < TN * 32; idx4 += NTH) {
        const int b_loc = idx4 >> 5;
        const int d4 = idx4 & 31;
        const int b = b0 + b_loc;
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            kh = qsa_mpp_load_k_h4(k_pool, ulong(b), d4);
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
            if (t < rows && b < max_blocks) {
                const long nv = (base_pos + long(t) + 1l) / long(idx_block);
                score[ulong(t) * ulong(score_stride) + ulong(b)] = (long(b) >= nv) ? -INFINITY : (cTot[i] * inv_sqrt_d);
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

// Pack k_pool[max_blocks, 128] float -> contiguous k_pool_h[blocks_pad64, 128] half once per score call.
// Zero-pads b >= min(max_blocks, nv_max) so tK never reads OOB or unwritten future causal slots.
// Grid: {ceil(blocks_pad64 / 64), 1, 1}, Threads: 256.
kernel void q4_qsa_pack_k(constant Q4Args& a [[buffer(0)]],
                          uint group [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    const int max_blocks = a.n[1];
    const int idx_block = a.n[4];
    const int rows = a.n[5];
    const int blocks_pad64 = a.n[6];
    const int b0 = int(group) * 64;
    if (b0 >= blocks_pad64) return;

    device const long* at = static_cast<device const long*>(a.p[3]);
    const long base_pos = at ? at[0] : a.pos;
    const long nv_max = (base_pos + long(rows - 1) + 1l) / long(idx_block);
    if (long(b0) >= nv_max) return;

    device const float* k_pool = static_cast<device const float*>(a.p[1]);
    device half* k_pool_h = static_cast<device half*>(a.p[4]);
    for (int idx4 = int(tid); idx4 < 64 * 32; idx4 += 256) {
        const int b_loc = idx4 >> 5;
        const int d4 = idx4 & 31;
        const int b = b0 + b_loc;
        half4 kh = half4(0.0h);
        if (b < max_blocks && long(b) < nv_max) {
            const float4 kv = *reinterpret_cast<device const float4*>(k_pool + ulong(b) * 128ul + ulong(d4 * 4));
            kh = half4(clamp(kv, float4(-kQsaHalfMax), float4(kQsaHalfMax)));
        }
        *reinterpret_cast<device half4*>(k_pool_h + ulong(b) * 128ul + ulong(d4 * 4)) = kh;
    }
}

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

    const int t_last = min(t0 + TM, rows) - 1;
    const long nv_max = (base_pos + long(t_last) + 1l) / long(idx_block);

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
                const long nv = (base_pos + long(t) + 1l) / long(idx_block);
                score[ulong(t) * ulong(score_stride) + ulong(b)] = (long(b) >= nv) ? -INFINITY : (cTot[i] * inv_sqrt_d);
            }
        }
    }
}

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

// KV_FMT: 0 = F16, 1 = Q8_0, 2 = NVFP4-G16 (144 B/head at dim == 256).
template <int KV_FMT>
inline void prefetch_kv32x256_cells(device const half* f16_ptr, ulong f16_rs,
                                    device const char* q8_codes, device const half* q8_scales,
                                    ulong cs, ulong ss,
                                    device const uchar* nv4_ptr, int n_kv,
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
            const ulong row = ulong(cell);
            if (KV_FMT == 1) {
                q8_buf[rr].raw = *reinterpret_cast<device const uint2*>(q8_codes + row * cs + col_off);
                q8_buf[rr].sc = q8_scales[row * ss + sc_off];
            } else if (KV_FMT == 2) {
                device const uchar* base = nv4_ptr + (row * ulong(n_kv) + ulong(kvh)) * 144ul;
                nv4_buf[rr].packed = *reinterpret_cast<device const uint*>(base + ulong(lane * 4u));
                nv4_buf[rr].sc_raw = base[128ul + ulong(lane >> 1u)];
            } else {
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

template <int KV_FMT, bool SPLIT_K>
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
    device const char* k_codes = static_cast<device const char*>(a.p[3]);
    device const half* k_scales = static_cast<device const half*>(a.p[4]);
    device const char* v_codes = static_cast<device const char*>(a.p[5]);
    device const half* v_scales = static_cast<device const half*>(a.p[6]);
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
        int ptr = (warp == 0u && lane < 4u) ? s_ptr[lane] : 0;
        const int end = (warp == 0u && lane < 4u) ? s_end[lane] : 0;
        int buf[4];
        int b_idx = 0;
        int b_cnt = 0;
        if (warp == 0u) {
            if (lane < 4u) {
                refill_lane_buf(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4);
            }
            const int n0 = merge_tile32_warp0(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4, ring, lane,
                                              s_cells, s_qmask);
            if (lane == 0u) s_n_sub = n0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        while (true) {
            const int n_sub = s_n_sub;
            if (n_sub == 0) break;

            // 1) Load & dequant K[32, 256] -> sKV, ONE full-dim matmul2d(kQR, 32, 256), overlap V prefetch!
            prefetch_kv32x256_cells<KV_FMT>(k_f16, kv_f16_rs, k_codes, k_scales, k_cs, k_ss,
                                            k_nv4, n_kv, s_cells, n_sub, kvh, tid, q8_buf, f16_buf, nv4_buf);
            store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op_qk.run(tQ, tKV, cS);
            prefetch_kv32x256_cells<KV_FMT>(v_f16, kv_f16_rs, v_codes, v_scales, v_cs, v_ss,
                                            v_nv4, n_kv, s_cells, n_sub, kvh, tid, q8_buf, f16_buf, nv4_buf);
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
                const int nn = merge_tile32_warp0(my_ids, ptr, end, buf, b_idx, b_cnt, aligned4, ring, lane,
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
                    if (cell >= 0 && ring > 0) cell %= ring;
                    s_cells[tid] = cell;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                prefetch_kv32x256_cells<KV_FMT>(k_f16, kv_f16_rs, k_codes, k_scales, k_cs, k_ss,
                                                k_nv4, n_kv, s_cells, n_sub, kvh, tid, q8_buf, f16_buf, nv4_buf);
                store_kv32x256<KV_FMT>(q8_buf, f16_buf, nv4_buf, sKV, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                op_qk.run(tQ, tKV, cS);
                prefetch_kv32x256_cells<KV_FMT>(v_f16, kv_f16_rs, v_codes, v_scales, v_cs, v_ss,
                                                v_nv4, n_kv, s_cells, n_sub, kvh, tid, q8_buf, f16_buf, nv4_buf);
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
kernel decltype(q4_qsa_attend_union_mpp_kernel<1, true>) q4_qsa_attend_union_mpp_kernel<1, true>;
template [[host_name("q4_qsa_attend_union_split_mpp_f16")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<0, true>) q4_qsa_attend_union_mpp_kernel<0, true>;
template [[host_name("q4_qsa_attend_union_split_mpp_nvfp4")]]
kernel decltype(q4_qsa_attend_union_mpp_kernel<2, true>) q4_qsa_attend_union_mpp_kernel<2, true>;
