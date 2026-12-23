// metal/src/poly/gdn_mpp_v2.metal - Clean-room Apple10 Metal 4 fused zero-split_2d GDN prefill (dim == 128, chunk == 64).
//
// 1) poly_a10_gdn_wy_conv_norm_pack:
//    Grid {num_chunks, 2*keys + heads, 1}, 32 threads (1 warp, 0 TGSM, 0 TG barriers).
//    Reads strided qkv_src directly, runs 4-tap depthwise conv1d + SiLU + Q/K L2-norm + FP16 chunk packing.
//    Replaces 2x q4_split_2d + poly_conv + poly_gdn_wy_norm_pack.
// 2) poly_a10_gdn_wy_prepare_v2:
//    Grid {num_chunks, keys, 1}, 256 threads (8 SGs), 15.0 KiB TGSM (2 TGs/core on Apple10).
//    Reads strided a_src/b_src directly, computes shared Q@K^T and K@K^T ONCE per key head in FP32 cooperative
//    registers across all GQA value heads, uses simd_prefix_inclusive_sum for g_cum, fast exp ratio with safe
//    underflow fallback, 8x8 -> 16x16 -> 32x32 -> 64x64 hierarchical block triangular inversion, and matmul2d
//    for U and W.
// 3) poly_a10_gdn_update_past:
//    Grid {ceil(conv_dim / 128), 1, 1}, 128 threads. Overlaps in Stage 1's wave (0 extra barriers, 100% WAR-safe
//    after Stage 0) to write the final 3 raw rows of qkv_src into past[conv_dim, 3].
// 4) poly_a10_gdn_wy_state_scan_v2:
//    Grid {heads * 4, 1, 1} (v_tile = 32 -> 128 TGs = 2 TGs/core on 64-core Apple10), 128 threads (4 SGs),
//    12.5 KiB TGSM. Uses cooperative_tensor::store() (no manual TGSM scatter loops) and fuses O_raw =
//    pref*(Q@S) + M_qk@Delta directly inside the chunk loop while S and Delta are hot in TGSM, writing FP16
//    O_raw into the dead vh buffer (eliminating s_chunks and Delta DRAM roundtrips).
// 5) poly_a10_gdn_wy_out_norm_gate_v2:
//    Grid {num_chunks, heads, 1}, 128 threads (4 warps, 0 TGSM, 0 TG barriers).
//    Reads FP16 O_raw, applies per-head 128-dim RMSNorm + o_norm * sigmoid/silu(strided z_src), writes gated out.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GdnMppV2Args {
    // 0:qkv_src, 1:conv_w, 2:past, 3:a_src, 4:b_src, 5:dt, 6:a_vec,
    // 7:state, 8:o_norm, 9:z_src, 10:out,
    // 11:qh, 12:kh, 13:vh_oraw, 14:wh, 15:uh, 16:m_qk, 17:meta
    device void* p[18];
    int heads;
    int keys;
    int rows;
    int num_chunks;
    int qkv_stride;
    int z_stride;
    int ab_stride;
    float eps;
    int sigmoid_gate;
    int pad0;
};
static_assert(sizeof(GdnMppV2Args) == 184, "GdnMppV2Args size mismatch");

constant float kGdnV2HalfMax = 65504.0f;

// ---- Stage 0: Fused Strided Conv4 + SiLU + Q/K L2-Norm + FP16 Pack ----
// Grid: {num_chunks, 2 * keys + heads, 1}, Threads: 32 (1 warp, 0 TGSM, 0 barriers).
kernel void poly_a10_gdn_wy_conv_norm_pack(constant GdnMppV2Args& a [[buffer(0)]],
                                           uint2 tg [[threadgroup_position_in_grid]],
                                           ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int head = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const uint lane = uint(tid);
    const int ch = head * 128 + int(lane) * 4;
    const ulong qs = ulong(a.qkv_stride);

    device const float* qkv_src = static_cast<device const float*>(a.p[0]);
    device const float* conv_w = static_cast<device const float*>(a.p[1]);
    device const float* past = static_cast<device const float*>(a.p[2]);

    // Load 4-tap conv weights for this lane's 4 channels once into registers and transpose 4x4.
    const float4 wc0 = float4(*reinterpret_cast<device const packed_float4*>(conv_w + ulong(ch + 0) * 4ul));
    const float4 wc1 = float4(*reinterpret_cast<device const packed_float4*>(conv_w + ulong(ch + 1) * 4ul));
    const float4 wc2 = float4(*reinterpret_cast<device const packed_float4*>(conv_w + ulong(ch + 2) * 4ul));
    const float4 wc3 = float4(*reinterpret_cast<device const packed_float4*>(conv_w + ulong(ch + 3) * 4ul));
    const float4 w0 = float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 w1 = float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 w2 = float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 w3 = float4(wc0.w, wc1.w, wc2.w, wc3.w);

    // Initialize 3-row sliding register window (p0 = t-3, p1 = t-2, p2 = t-1).
    float4 p0, p1, p2;
    if (c == 0) {
        device const float* st0 = past + ulong(ch + 0) * 3ul;
        device const float* st1 = past + ulong(ch + 1) * 3ul;
        device const float* st2 = past + ulong(ch + 2) * 3ul;
        device const float* st3 = past + ulong(ch + 3) * 3ul;
        p0 = float4(st0[0], st1[0], st2[0], st3[0]);
        p1 = float4(st0[1], st1[1], st2[1], st3[1]);
        p2 = float4(st0[2], st1[2], st2[2], st3[2]);
    } else {
        p0 = float4(*reinterpret_cast<device const packed_float4*>(qkv_src + ulong(r0 - 3) * qs + ulong(ch)));
        p1 = float4(*reinterpret_cast<device const packed_float4*>(qkv_src + ulong(r0 - 2) * qs + ulong(ch)));
        p2 = float4(*reinterpret_cast<device const packed_float4*>(qkv_src + ulong(r0 - 1) * qs + ulong(ch)));
    }

    // Uniform head kind across all 32 lanes (0 = Q, 1 = K, 2 = V).
    int kind;
    device half* dst;
    if (head < a.keys) {
        kind = 0;
        dst = static_cast<device half*>(a.p[11]) + (ulong(c) * ulong(a.keys) + ulong(head)) * 8192ul;
    } else if (head < 2 * a.keys) {
        kind = 1;
        dst = static_cast<device half*>(a.p[12]) + (ulong(c) * ulong(a.keys) + ulong(head - a.keys)) * 8192ul;
    } else {
        kind = 2;
        dst = static_cast<device half*>(a.p[13]) + (ulong(c) * ulong(a.heads) + ulong(head - 2 * a.keys)) * 8192ul;
    }

    const float inv_sqrt_d = rsqrt(128.0f);
    for (int r = 0; r < 64; ++r) {
        const ulong dst_off = ulong(r) * 128ul + ulong(lane * 4u);
        if (r < len) {
            const float4 x = float4(*reinterpret_cast<device const packed_float4*>(
                qkv_src + ulong(r0 + r) * qs + ulong(ch)));
            float4 y = p0 * w0 + p1 * w1 + p2 * w2 + x * w3;
            p0 = p1;
            p1 = p2;
            p2 = x;
            y = y / (1.0f + exp(clamp(-y, float4(-80.0f), float4(80.0f))));
            if (kind < 2) {
                const float ss = simd_sum(dot(y, y));
                const float inv = (kind == 0) ? (rsqrt(ss + a.eps) * inv_sqrt_d) : rsqrt(ss + a.eps);
                y *= inv;
            }
            *reinterpret_cast<device half4*>(dst + dst_off) =
                half4(clamp(y, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
        } else {
            *reinterpret_cast<device half4*>(dst + dst_off) = half4(0.0h);
        }
    }
}

// ---- Stage 1b: Race-Free Past History Update (runs concurrently with Stage 1, 0 extra barriers) ----
// Grid: {ceil(conv_dim / 128), 1, 1}, Threads: 128.
kernel void poly_a10_gdn_update_past(constant GdnMppV2Args& a [[buffer(0)]],
                                     uint gid [[thread_position_in_grid]]) {
    const int conv_dim = (2 * a.keys + a.heads) * 128;
    if (int(gid) >= conv_dim) return;

    device const float* qkv_src = static_cast<device const float*>(a.p[0]);
    device float* past = static_cast<device float*>(a.p[2]);
    const ulong qs = ulong(a.qkv_stride);
    float v0, v1, v2;
    if (a.rows >= 3) {
        v0 = qkv_src[ulong(a.rows - 3) * qs + ulong(gid)];
        v1 = qkv_src[ulong(a.rows - 2) * qs + ulong(gid)];
        v2 = qkv_src[ulong(a.rows - 1) * qs + ulong(gid)];
    } else {
        device const float* st = past + ulong(gid) * 3ul;
        const int r0 = a.rows - 3;
        const int r1 = a.rows - 2;
        const int r2 = a.rows - 1;
        v0 = (r0 < 0) ? st[3 + r0] : qkv_src[ulong(r0) * qs + ulong(gid)];
        v1 = (r1 < 0) ? st[3 + r1] : qkv_src[ulong(r1) * qs + ulong(gid)];
        v2 = (r2 < 0) ? st[3 + r2] : qkv_src[ulong(r2) * qs + ulong(gid)];
    }
    device float* dst = past + ulong(gid) * 3ul;
    dst[0] = v0;
    dst[1] = v1;
    dst[2] = v2;
}

// ---- Stage 1: High-Occupancy GQA-Shared WY Prepare (15.0 KiB TGSM -> 2 TGs/core) ----
// Grid: {num_chunks, keys, 1}, Threads: 256 (8 SIMD groups).
kernel void poly_a10_gdn_wy_prepare_v2(constant GdnMppV2Args& a [[buffer(0)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]]) {
    // Total TGSM = 8,192 + 6,144 + 4*256 + 16 = 15,376 B (15.02 KiB <= 16 KiB).
    threadgroup half4 sM_raw[1024];     // 8,192 B: 64x64 half (M_qk staging -> L -> A^-1 -> M_solve)
    threadgroup float4 sBlk_raw[384];   // 6,144 B: reused for float sTmp[512] (L1/L2) and half sAinv/sCinv/sB[3*1024] (L3)
    threadgroup float g_cum[64];        //   256 B
    threadgroup float s_beta[64];       //   256 B
    threadgroup float s_pref[64];       //   256 B
    threadgroup float s_inv_pref[64];   //   256 B
    threadgroup float s_aux[4];         //    16 B

    threadgroup half* sM = reinterpret_cast<threadgroup half*>(sM_raw);
    threadgroup float* sTmp_f = reinterpret_cast<threadgroup float*>(sBlk_raw);
    threadgroup half* sAinv = reinterpret_cast<threadgroup half*>(sBlk_raw);
    threadgroup half* sCinv = sAinv + 1024;
    threadgroup half* sB = sAinv + 2048;

    const int c = int(tg.x);
    const int hk = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    device const float* a_src = static_cast<device const float*>(a.p[3]);
    device const float* b_src = static_cast<device const float*>(a.p[4]);
    device const float* dt = static_cast<device const float*>(a.p[5]);
    device const float* a_w = static_cast<device const float*>(a.p[6]);

    const ulong qk_off = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    device half* qh_c = static_cast<device half*>(a.p[11]) + qk_off;
    device half* kh_c = static_cast<device half*>(a.p[12]) + qk_off;

    // Compute shared Gram matrices K@K^T and Q@K^T ONCE per (chunk, hk) in cooperative FP16 registers
    // (|K@K^T| <= 1, |Q@K^T| <= 0.09 -> full FP16 precision, half the regs, hardware .store() to sM!).
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_c, dextents<int32_t, 2>(128, 64));
    constexpr auto d_gram = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<d_gram, execution_simdgroups<8>> op_gram;
    auto cGkk = op_gram.get_destination_cooperative_tensor<decltype(tK), decltype(tK), half>();
    auto cGqk = op_gram.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), half>();
    op_gram.run(tK, tK, cGkk);
    op_gram.run(tQ, tK, cGqk);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAinv(sAinv, dextents<int32_t, 2>(32, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tCinv(sCinv, dextents<int32_t, 2>(32, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(32, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tMs(sM, dextents<int32_t, 2>(64, 64));

    constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false);
    matmul2d<d32, execution_simdgroups<8>> op32;
    constexpr auto d_wu = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<d_wu, execution_simdgroups<8>> op_wu;

    const int gqa = a.heads / a.keys;
    const ulong ab_s = ulong(a.ab_stride);

    for (int g = 0; g < gqa; ++g) {
        // Strided GQA mapping matching recurrent.metal / gdn_mpp.metal: hk == h % a.keys.
        const int h = hk + g * a.keys;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device half* vh_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
        device half* wh_c = static_cast<device half*>(a.p[14]) + ch * 8192ul;
        device half* uh_c = static_cast<device half*>(a.p[15]) + ch * 8192ul;
        device half* mqk_c = static_cast<device half*>(a.p[16]) + ch * 4096ul;
        device float* meta_c = static_cast<device float*>(a.p[17]) + ch * 132ul;

        // Parallel gate evaluation + 2-warp simd_prefix_inclusive_sum for g_cum[0..63].
        if (tid < 64u) {
            const int r = int(tid);
            float gv = 0.0f;
            float bv = 0.0f;
            if (r < len) {
                const ulong row_ab = ulong(r0 + r) * ab_s;
                const float g_raw = a_src[row_ab + ulong(h)] + dt[h];
                gv = (g_raw > 20.0f ? g_raw : log(1.0f + exp(g_raw))) * a_w[h];
                bv = 1.0f / (1.0f + exp(-b_src[row_ab + ulong(h)]));
            }
            s_beta[r] = bv;
            const float pfx = simd_prefix_inclusive_sum(gv);
            g_cum[r] = (r < len) ? pfx : 0.0f;
            if (tid == 31u) s_aux[0] = pfx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const int r = int(tid);
            float gc = g_cum[r];
            if (tid >= 32u && r < len) {
                gc += s_aux[0];
                g_cum[r] = gc;
            }
            const float v_chk = (r < len) ? gc : 0.0f;
            const float w_min = simd_min(v_chk);
            const float w_max = simd_max(v_chk);
            if ((tid & 31u) == 0u) {
                const uint w = tid >> 5u;
                s_aux[w] = w_min;
                s_aux[2u + w] = w_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool fast_exp = (min(s_aux[0], s_aux[1]) > -40.0f) && (max(s_aux[2], s_aux[3]) < 40.0f);
        const float g_end = g_cum[len - 1];
        if (tid < 64u) {
            const int r = int(tid);
            const float pf = (r < len) ? exp(g_cum[r]) : 0.0f;
            s_pref[r] = pf;
            s_inv_pref[r] = (r < len && fast_exp) ? exp(-g_cum[r]) : 0.0f;
            meta_c[r] = pf;
            meta_c[64 + r] = (r < len) ? exp(g_end - g_cum[r]) : 0.0f;
            if (tid == 0u) meta_c[128] = exp(g_end);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1) Export M_qk = tril(exp(g_cum[r] - g_cum[col]) * (Q @ K^T)) directly via hardware cGqk.store(tMs) + half4.
        cGqk.store(tMs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            const int r = idx4 >> 4;
            const int c4 = (idx4 & 15) * 4;
            half4 out4 = half4(0.0h);
            if (r < len && c4 <= r) {
                const float4 gv = float4(*reinterpret_cast<threadgroup const half4*>(sM + idx4 * 4));
                float4 gam;
                if (fast_exp) {
                    const float4 inv4 = *reinterpret_cast<threadgroup const float4*>(s_inv_pref + c4);
                    gam = s_pref[r] * inv4;
                } else {
                    const float gr = g_cum[r];
                    const float4 gc4 = *reinterpret_cast<threadgroup const float4*>(g_cum + c4);
                    gam = exp(clamp(float4(gr) - gc4, float4(-80.0f), float4(80.0f)));
                }
                float4 mv = clamp(gam * gv, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax));
                if (c4 + 1 > r) mv.y = 0.0f;
                if (c4 + 2 > r) mv.z = 0.0f;
                if (c4 + 3 > r) mv.w = 0.0f;
                out4 = half4(mv);
            }
            *reinterpret_cast<device half4*>(mqk_c + idx4 * 4) = out4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Populate strictly lower-triangular L = tril_strict(beta[r] * exp(g_cum[r] - g_cum[col]) * (K @ K^T))
        //    via hardware cGkk.store(tMs) + coalesced in-place half4 transform.
        cGkk.store(tMs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            const int r = idx4 >> 4;
            const int c4 = (idx4 & 15) * 4;
            half4 lv4 = half4(0.0h);
            if (r < len && c4 < r) {
                const float4 gv = float4(*reinterpret_cast<threadgroup const half4*>(sM + idx4 * 4));
                float4 gam;
                if (fast_exp) {
                    const float4 inv4 = *reinterpret_cast<threadgroup const float4*>(s_inv_pref + c4);
                    gam = (s_beta[r] * s_pref[r]) * inv4;
                } else {
                    const float gr = g_cum[r];
                    const float4 gc4 = *reinterpret_cast<threadgroup const float4*>(g_cum + c4);
                    gam = s_beta[r] * exp(clamp(float4(gr) - gc4, float4(-80.0f), float4(80.0f)));
                }
                float4 lv = clamp(gam * gv, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax));
                if (c4 + 1 >= r) lv.y = 0.0f;
                if (c4 + 2 >= r) lv.z = 0.0f;
                if (c4 + 3 >= r) lv.w = 0.0f;
                lv4 = half4(lv);
            }
            *reinterpret_cast<threadgroup half4*>(sM + idx4 * 4) = lv4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a) Level 0: 8 parallel 8x8 diagonal block inversions (64 threads, max depth 7, 8 regs/thread).
        float inv[8];
        if (tid < 64u) {
            const int blk = int(tid >> 3u);
            const int col = int(tid & 7u);
            const int base = blk * 8;
            const int sub_len = clamp(len - base, 0, 8);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) inv[r] = 0.0f;
            if (col < sub_len) {
                inv[col] = 1.0f;
                for (int r = col + 1; r < sub_len; ++r) {
                    float s = 0.0f;
                    const int gr = base + r;
                    for (int k = col; k < r; ++k) {
                        s = fma(float(sM[gr * 64 + (base + k)]), inv[k], s);
                    }
                    inv[r] = -s;
                }
            }
        }
        // Barrier between reading L from sM and writing A_8^-1 back into sM prevents inter-column WAR races.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const int blk = int(tid >> 3u);
            const int col = int(tid & 7u);
            const int base = blk * 8;
            const int sub_len = clamp(len - base, 0, 8);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const float iv = (r < sub_len && col <= r) ? inv[r] : 0.0f;
                sM[(base + r) * 64 + (base + col)] = half(clamp(iv, -kGdnV2HalfMax, kGdnV2HalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b) Level 1 (8 -> 16): 4 off-diagonal 8x8 blocks in parallel (256 threads = 1 element/thread, 100% active).
        {
            const int pair = int(tid >> 6u);
            const int r = int((tid >> 3u) & 7u);
            const int col = int(tid & 7u);
            const int base = pair * 16;
            float t_val = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                t_val = fma(float(sM[(base + 8 + r) * 64 + (base + k)]),
                            float(sM[(base + k) * 64 + (base + col)]), t_val);
            }
            sTmp_f[tid] = t_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float x_val = 0.0f;
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                x_val = fma(float(sM[(base + 8 + r) * 64 + (base + 8 + k)]),
                            sTmp_f[pair * 64 + k * 8 + col], x_val);
            }
            sM[(base + 8 + r) * 64 + (base + col)] = half(clamp(-x_val, -kGdnV2HalfMax, kGdnV2HalfMax));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3c) Level 2 (16 -> 32): 2 off-diagonal 16x16 blocks in parallel (256 threads = 2 elements/thread, 100% active).
        {
            for (int pass = 0; pass < 2; ++pass) {
                const int e = int(tid) + pass * 256;
                const int half_id = e >> 8;
                const int r = (e >> 4) & 15;
                const int col = e & 15;
                const int base = half_id * 32;
                float t_val = 0.0f;
#pragma clang loop unroll(full)
                for (int k = 0; k < 16; ++k) {
                    t_val = fma(float(sM[(base + 16 + r) * 64 + (base + k)]),
                                float(sM[(base + k) * 64 + (base + col)]), t_val);
                }
                sTmp_f[e] = t_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int pass = 0; pass < 2; ++pass) {
                const int e = int(tid) + pass * 256;
                const int half_id = e >> 8;
                const int r = (e >> 4) & 15;
                const int col = e & 15;
                const int base = half_id * 32;
                float x_val = 0.0f;
#pragma clang loop unroll(full)
                for (int k = 0; k < 16; ++k) {
                    x_val = fma(float(sM[(base + 16 + r) * 64 + (base + 16 + k)]),
                                sTmp_f[half_id * 256 + k * 16 + col], x_val);
                }
                sM[(base + 16 + r) * 64 + (base + col)] = half(clamp(-x_val, -kGdnV2HalfMax, kGdnV2HalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3d) Level 3 (32 -> 64): pack 32x32 blocks (1 half4/thread!) and merge via Metal 4 MPP matmul2d(32,32,32).
        {
            const int r = int(tid >> 3u);
            const int c4 = int(tid & 7u) * 4;
            *reinterpret_cast<threadgroup half4*>(sAinv + int(tid) * 4) =
                *reinterpret_cast<threadgroup const half4*>(sM + r * 64 + c4);
            *reinterpret_cast<threadgroup half4*>(sCinv + int(tid) * 4) =
                *reinterpret_cast<threadgroup const half4*>(sM + (32 + r) * 64 + (32 + c4));
            *reinterpret_cast<threadgroup half4*>(sB + int(tid) * 4) =
                *reinterpret_cast<threadgroup const half4*>(sM + (32 + r) * 64 + c4);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cBA = op32.get_destination_cooperative_tensor<decltype(tB), decltype(tAinv), half>();
            op32.run(tB, tAinv, cBA);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cBA.store(tB);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cBL = op32.get_destination_cooperative_tensor<decltype(tCinv), decltype(tB), half>();
            op32.run(tCinv, tB, cBL);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cBL.store(tB);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Write bottom-left M_solve = (-Cinv * B * Ainv) * diag(beta) AND scale diagonal 32x32 blocks by diag(beta)
            // using 1 coalesced half4 per thread (zero get_multidimensional_index!).
            const float4 b_lo = *reinterpret_cast<threadgroup const float4*>(s_beta + c4);
            const float4 b_hi = *reinterpret_cast<threadgroup const float4*>(s_beta + 32 + c4);
            const float4 bl_v = float4(*reinterpret_cast<threadgroup const half4*>(sB + int(tid) * 4));
            const float4 a_v = float4(*reinterpret_cast<threadgroup const half4*>(sAinv + int(tid) * 4));
            const float4 c_v = float4(*reinterpret_cast<threadgroup const half4*>(sCinv + int(tid) * 4));
            const float4 bl_scaled = (32 + r < len) ? (-bl_v * b_lo) : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(sM + (32 + r) * 64 + c4) =
                half4(clamp(bl_scaled, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            *reinterpret_cast<threadgroup half4*>(sM + r * 64 + c4) =
                half4(clamp(a_v * b_lo, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            *reinterpret_cast<threadgroup half4*>(sM + (32 + r) * 64 + (32 + c4)) =
                half4(clamp(c_v * b_hi, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Export U = M_solve @ V and W = (M_solve * diag(pref)) @ K.
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(vh_c, dextents<int32_t, 2>(128, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tU_out(uh_c, dextents<int32_t, 2>(128, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_out(wh_c, dextents<int32_t, 2>(128, 64));
        op_wu.run(tMs, tV, tU_out);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            const int c4 = (idx4 & 15) * 4;
            const float4 pf4 = *reinterpret_cast<threadgroup const float4*>(s_pref + c4);
            const float4 mv = float4(*reinterpret_cast<threadgroup const half4*>(sM + idx4 * 4));
            *reinterpret_cast<threadgroup half4*>(sM + idx4 * 4) =
                half4(clamp(mv * pf4, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_wu.run(tMs, tK, tW_out);
        if (g + 1 < gqa) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Stage 2: v_tile=32 Fused-O_raw State Recurrence (12.5 KiB TGSM, 128 TGs = 2 TGs/core on 64-core Apple10) ----
// Grid: {heads * 4, 1, 1}, Threads: 128 (4 SIMD groups).
// Computes O_raw = pref * (Q @ S_prev) + M_qk @ Delta while S and Delta are hot in TGSM and writes O_raw into
// dead vh_oraw[c, h, 64, 128] (eliminating s_chunks and Delta DRAM roundtrips!).
#ifdef STRATA_GDN_BF16
inline ushort gdn_v2_f32_to_bf16_rtne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
#endif

template <bool STATE_BF16>
kernel void poly_a10_gdn_wy_state_scan_v2_t(constant GdnMppV2Args& a [[buffer(0)]],
                                            uint tg [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]]) {
    // Total TGSM = 8,192 + 4,096 + 256 + 256 = 12,800 B (12.5 KiB <= 16 KiB).
    threadgroup float4 Sh_raw[512];  // 8,192 B: half[128*32] (tSh) | float[64*32] (tWs_f32) | half[64*32]+half[64*32] (tO_h + tDhSuf)
    threadgroup half4 Dh_raw[512];   // 4,096 B: half[64*32] (U -> Delta)
    threadgroup float s_pref[64];    //   256 B
    threadgroup float s_suf[64];     //   256 B

    threadgroup half* Sh = reinterpret_cast<threadgroup half*>(Sh_raw);
    threadgroup float* Sh_f32 = reinterpret_cast<threadgroup float*>(Sh_raw);
    threadgroup half* Dh = reinterpret_cast<threadgroup half*>(Dh_raw);

    const uint c0 = tg * 32u;
    const int h = int(tg >> 2u);
    const int v_tile = int(tg & 3u);
    const int hk = h % a.keys;

    device float* state = static_cast<device float*>(a.p[7]);
    device half* qh_all = static_cast<device half*>(a.p[11]);
    device half* kh_all = static_cast<device half*>(a.p[12]);
    device half* oraw_all = static_cast<device half*>(a.p[13]);
    device half* wh_all = static_cast<device half*>(a.p[14]);
    device half* uh_all = static_cast<device half*>(a.p[15]);
    device half* mqk_all = static_cast<device half*>(a.p[16]);
    device const float* meta_all = static_cast<device const float*>(a.p[17]);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tSh(Sh, dextents<int32_t, 2>(32, 128));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tSh_f32(Sh_f32, dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tDhSuf(Sh, dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tDh(Dh, dextents<int32_t, 2>(32, 64));

    constexpr auto d_ws = matmul2d_descriptor(64, 32, 128, false, false, false);
    constexpr auto d_md = matmul2d_descriptor(64, 32, 64, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_up = matmul2d_descriptor(128, 32, 64, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_ws, execution_simdgroups<4>> op_ws;
    matmul2d<d_md, execution_simdgroups<4>> op_md;
    matmul2d<d_up, execution_simdgroups<4>> op_up;

    using DevT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TgT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cS = op_up.get_destination_cooperative_tensor<DevT, TgT, float>();
    auto cO = op_ws.get_destination_cooperative_tensor<DevT, TgT, float>();
    auto cWS = op_ws.get_destination_cooperative_tensor<DevT, TgT, float>();

    // Load initial state[h, v0..v0+31, 0..127] once into cooperative FP32 registers cS[k_dim, v_col].
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            const ulong elem = ulong(c0 + ids[0]) * 128ul + ulong(ids[1]);
#ifdef STRATA_GDN_BF16
            cS[i] = STATE_BF16 ? float(reinterpret_cast<device const bfloat*>(a.p[7])[elem]) : state[elem];
#else
            cS[i] = state[elem];
#endif
        }
    }

    for (int c = 0; c < a.num_chunks; ++c) {
        const int r0 = c * 64;
        const int len = min(64, a.rows - r0);
        const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device const float* meta = meta_all + ch * 132ul;

        if (tid < 64u) {
            s_pref[tid] = meta[tid];
            s_suf[tid] = meta[64 + tid];
        }
        const float chunk_decay = meta[128];

        // Pack FP32 cS -> TGSM half[128, 32] with FP16 clamp (cS remains full FP32 across chunks).
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                const auto ids = cS.get_multidimensional_index(i);
                Sh[ids[1] * 32 + ids[0]] = half(clamp(cS[i], -kGdnV2HalfMax, kGdnV2HalfMax));
            }
        }

        device const half* u_c = uh_all + ch * 8192ul + ulong(v_tile * 32);
        for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
            const int r = idx4 >> 3;
            const int d4 = idx4 & 7;
            *reinterpret_cast<threadgroup half4*>(Dh + idx4 * 4) =
                (r < len) ? *reinterpret_cast<device const half4*>(u_c + r * 128 + d4 * 4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute Q @ S_prev -> cO and W @ S_prev -> cWS while S_prev is hot in tSh.
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_all + qk_base, dextents<int32_t, 2>(128, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(wh_all + ch * 8192ul, dextents<int32_t, 2>(128, 64));
        op_ws.run(tQ, tSh, cO);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                const auto ids = cO.get_multidimensional_index(i);
                cO[i] *= s_pref[ids[1]];
            }
        }
        op_ws.run(tW, tSh, cWS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Store full-FP32 W @ S_prev into aliased Sh_f32[64, 32] via hardware .store(), then compute Delta = U - W@S.
        cWS.store(tSh_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
            const int r = idx4 >> 3;
            const float4 u4 = float4(*reinterpret_cast<threadgroup const half4*>(Dh + idx4 * 4));
            const float4 ws4 = *reinterpret_cast<threadgroup const float4*>(Sh_f32 + idx4 * 4);
            const float4 dv = (r < len) ? (u4 - ws4) : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(Dh + idx4 * 4) =
                half4(clamp(dv, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate M_qk @ Delta into cO while Delta is hot in tDh -> O_raw complete!
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tMq(mqk_all + ch * 4096ul, dextents<int32_t, 2>(64, 64));
        op_md.run(tMq, tDh, cO);
        cO.store(tSh_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced float4 -> half4 export of O_raw from Sh_f32[64, 32].
        device half* oraw_c = oraw_all + ch * 8192ul + ulong(v_tile * 32);
        for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
            const int r = idx4 >> 3;
            const int d4 = idx4 & 7;
            if (r < len) {
                const float4 ov = *reinterpret_cast<threadgroup const float4*>(Sh_f32 + idx4 * 4);
                *reinterpret_cast<device half4*>(oraw_c + r * 128 + d4 * 4) =
                    half4(clamp(ov, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Build Dh_suf into Sh[0..2047] and decay cS.
        for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
            const int r = idx4 >> 3;
            const half4 dv = *reinterpret_cast<threadgroup const half4*>(Dh + idx4 * 4);
            const half sf = (r < len) ? half(s_suf[r]) : half(0.0h);
            *reinterpret_cast<threadgroup half4*>(Sh + idx4 * 4) = dv * sf;
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] *= chunk_decay;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // State recurrence update: cS = exp(g_end) * cS + K^T @ Dh_suf.
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_all + qk_base, dextents<int32_t, 2>(128, 64));
        op_up.run(tK, tDhSuf, cS);
        if (c + 1 < a.num_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store final state[h, v0..v0+31, 0..127] once back to device memory.
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            const ulong elem = ulong(c0 + ids[0]) * 128ul + ulong(ids[1]);
#ifdef STRATA_GDN_BF16
            if (STATE_BF16) reinterpret_cast<device ushort*>(a.p[7])[elem] = gdn_v2_f32_to_bf16_rtne(cS[i]);
            else state[elem] = cS[i];
#else
            state[elem] = cS[i];
#endif
        }
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_wy_state_scan_v2_bf16")]]
kernel decltype(poly_a10_gdn_wy_state_scan_v2_t<true>) poly_a10_gdn_wy_state_scan_v2_t<true>;
#else
template [[host_name("poly_a10_gdn_wy_state_scan_v2")]]
kernel decltype(poly_a10_gdn_wy_state_scan_v2_t<false>) poly_a10_gdn_wy_state_scan_v2_t<false>;
#endif

// ---- Stage 2 (opt-in STRATA_METAL_GDN_WY_V3): v_tile=16 4-barrier TGSM-persistent State Recurrence ----
// Grid: {heads * 8, 1, 1}, Threads: 128 (4 SIMD groups), 22.5 KiB TGSM.
// Keeps FP32 state S[128, 16] persistent in TGSM (zero cooperative_tensor::get_multidimensional_index scalar loops),
// overlaps NAX matmuls into 2 bursts (4 barriers/chunk), and pre-scales BufB (Q@S) by s_pref in Step 3 so Step 5
// (O_raw export) only reads BufAB_4 (zero cross-chunk WAR hazards with next chunk's Step 1).
template <bool STATE_BF16>
kernel void poly_a10_gdn_wy_state_scan_v3_t(constant GdnMppV2Args& a [[buffer(0)]],
                                            uint tg [[threadgroup_position_in_grid]],
                                            ushort tid [[thread_index_in_threadgroup]]) {
    // Total TGSM = 8,192 + 8,192 + 4,096 + 2,048 + 256 + 256 = 23,040 B (22.5 KiB <= 32 KiB).
    threadgroup float4 S_f32_4[512];  // 8,192 B: persistent FP32 state S[128, 16]
    threadgroup float4 BufAB_4[512];  // 8,192 B: BufA[64, 16] (WS then MD) | BufB[64, 16] (QS -> pref*QS)
    threadgroup half4  Sh_4[512];     // 4,096 B: Sh[128, 16] (lower half reused as Dh_suf[64, 16])
    threadgroup half4  Dh_4[256];     // 2,048 B: u_c then Delta[64, 16]
    threadgroup float  s_pref[64];    //   256 B
    threadgroup float  s_suf[64];     //   256 B

    threadgroup float* S_f32 = reinterpret_cast<threadgroup float*>(S_f32_4);
    threadgroup float* BufA = reinterpret_cast<threadgroup float*>(BufAB_4);
    threadgroup float* BufB = BufA + 1024;
    threadgroup half*  Sh = reinterpret_cast<threadgroup half*>(Sh_4);
    threadgroup half*  Dh = reinterpret_cast<threadgroup half*>(Dh_4);

    const uint c0 = tg * 16u;
    const int h = int(tg >> 3u);
    const int v_tile = int(tg & 7u);
    const int hk = h % a.keys;

    device float* state = static_cast<device float*>(a.p[7]);
    device half* qh_all = static_cast<device half*>(a.p[11]);
    device half* kh_all = static_cast<device half*>(a.p[12]);
    device half* oraw_all = static_cast<device half*>(a.p[13]);
    device half* wh_all = static_cast<device half*>(a.p[14]);
    device half* uh_all = static_cast<device half*>(a.p[15]);
    device half* mqk_all = static_cast<device half*>(a.p[16]);
    device const float* meta_all = static_cast<device const float*>(a.p[17]);

    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tSh(Sh, dextents<int32_t, 2>(16, 128));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tDhSuf(Sh, dextents<int32_t, 2>(16, 64));
    tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline> tDh(Dh, dextents<int32_t, 2>(16, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tSf32(S_f32, dextents<int32_t, 2>(16, 128));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tBufA(BufA, dextents<int32_t, 2>(16, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tBufB(BufB, dextents<int32_t, 2>(16, 64));

    constexpr auto d_ws = matmul2d_descriptor(64, 16, 128, false, false, false);
    constexpr auto d_md = matmul2d_descriptor(64, 16, 64, false, false, false);
    constexpr auto d_up = matmul2d_descriptor(128, 16, 64, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_ws, execution_simdgroups<4>> op_ws;
    matmul2d<d_md, execution_simdgroups<4>> op_md;
    matmul2d<d_up, execution_simdgroups<4>> op_up;

    using DevT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TgT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cS = op_up.get_destination_cooperative_tensor<DevT, TgT, float>();

    // Load initial state[h, v0..v0+15, 0..127] (coalesced along k = tid) into TGSM S_f32[k * 16 + d].
    for (int d = 0; d < 16; ++d) {
        const ulong elem = ulong(c0 + uint(d)) * 128ul + ulong(tid);
#ifdef STRATA_GDN_BF16
        S_f32[int(tid) * 16 + d] =
            STATE_BF16 ? float(reinterpret_cast<device const bfloat*>(a.p[7])[elem]) : state[elem];
#else
        S_f32[int(tid) * 16 + d] = state[elem];
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0; c < a.num_chunks; ++c) {
        const int r0 = c * 64;
        const int len = min(64, a.rows - r0);
        const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device const float* meta = meta_all + ch * 132ul;

        // Step 1: Load chunk metadata, pack S_prev -> Sh_4 (clamped FP16), decay S_f32_4, and load u_c -> Dh_4.
        if (tid < 64u) {
            s_pref[tid] = meta[tid];
            s_suf[tid] = meta[64 + tid];
        }
        const float chunk_decay = meta[128];

        for (int idx4 = int(tid); idx4 < 512; idx4 += 128) {
            const float4 sv = S_f32_4[idx4];
            Sh_4[idx4] = half4(clamp(sv, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            S_f32_4[idx4] = sv * chunk_decay;
        }

        device const half* u_c = uh_all + ch * 8192ul + ulong(v_tile * 16);
        for (int idx4 = int(tid); idx4 < 256; idx4 += 128) {
            const int r = idx4 >> 2;
            const int d4 = idx4 & 3;
            Dh_4[idx4] = (r < len) ? *reinterpret_cast<device const half4*>(u_c + r * 128 + d4 * 4) : half4(0.0h);
        }
        // Barrier 1: sync s_pref, s_suf, Sh_4, S_f32_4, Dh_4 (and ensure prior chunk Step 5 finished BufAB_4 reads).
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: NAX Burst 1 — W @ S_prev -> BufA, Q @ S_prev -> BufB, and preload decayed S -> cS.
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_all + qk_base, dextents<int32_t, 2>(128, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(wh_all + ch * 8192ul, dextents<int32_t, 2>(128, 64));
        auto cWS = op_ws.get_destination_cooperative_tensor<DevT, TgT, float>();
        auto cO = op_ws.get_destination_cooperative_tensor<DevT, TgT, float>();
        op_ws.run(tW, tSh, cWS);
        op_ws.run(tQ, tSh, cO);
        cWS.store(tBufA);
        cO.store(tBufB);
        cS.load(tSf32);
        // Barrier 2: sync BufA/BufB and complete tSh/tSf32 reads before Step 3 overwrites Sh_4.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Fused Delta = U - W@S -> Dh_4, Dh_suf = Delta * s_suf -> Sh_4[0..255], and BufB *= s_pref.
        // Pre-scaling BufB here ensures Step 5 never reads s_pref, eliminating any cross-chunk WAR race.
        for (int idx4 = int(tid); idx4 < 256; idx4 += 128) {
            const int r = idx4 >> 2;
            const float4 u4 = float4(Dh_4[idx4]);
            const float4 ws4 = BufAB_4[idx4];
            const float4 dv = (r < len) ? (u4 - ws4) : float4(0.0f);
            const half4 dh = half4(clamp(dv, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            Dh_4[idx4] = dh;
            const half sf = (r < len) ? half(s_suf[r]) : half(0.0h);
            Sh_4[idx4] = dh * sf;
            BufAB_4[256 + idx4] = BufAB_4[256 + idx4] * s_pref[r];
        }
        // Barrier 3: sync Dh_4, Sh_4[0..255], BufB and complete BufA/s_pref/s_suf reads.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: NAX Burst 2 — M_qk @ Delta -> BufA, S_new = decay*S + K^T @ Dh_suf -> S_f32.
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tMq(mqk_all + ch * 4096ul, dextents<int32_t, 2>(64, 64));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_all + qk_base, dextents<int32_t, 2>(128, 64));
        auto cMD = op_md.get_destination_cooperative_tensor<DevT, TgT, float>();
        op_md.run(tMq, tDh, cMD);
        cMD.store(tBufA);
        op_up.run(tK, tDhSuf, cS);
        cS.store(tSf32);
        // Barrier 4: sync BufA (MD) for Step 5 and S_f32 for next chunk Step 1 / final state store;
        // complete tDh/tDhSuf reads before next chunk Step 1 overwrites Dh_4/Sh_4.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: Export O_raw = (pref * QS) + MD -> oraw_all.
        // No trailing barrier needed: Step 5 only reads BufAB_4, untouched until Step 2 after next chunk's Barrier 1.
        device half* oraw_c = oraw_all + ch * 8192ul + ulong(v_tile * 16);
        for (int idx4 = int(tid); idx4 < 256; idx4 += 128) {
            const int r = idx4 >> 2;
            if (r < len) {
                const int d4 = idx4 & 3;
                const float4 ov = BufAB_4[256 + idx4] + BufAB_4[idx4];
                *reinterpret_cast<device half4*>(oraw_c + r * 128 + d4 * 4) =
                    half4(clamp(ov, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
            }
        }
    }

    // Store final state[h, v0..v0+15, 0..127] (coalesced along k = tid) back to device memory.
    for (int d = 0; d < 16; ++d) {
        const ulong elem = ulong(c0 + uint(d)) * 128ul + ulong(tid);
        const float v = S_f32[int(tid) * 16 + d];
#ifdef STRATA_GDN_BF16
        if (STATE_BF16) reinterpret_cast<device ushort*>(a.p[7])[elem] = gdn_v2_f32_to_bf16_rtne(v);
        else state[elem] = v;
#else
        state[elem] = v;
#endif
    }
}

#ifdef STRATA_GDN_BF16
template [[host_name("poly_a10_gdn_wy_state_scan_v3_bf16")]]
kernel decltype(poly_a10_gdn_wy_state_scan_v3_t<true>) poly_a10_gdn_wy_state_scan_v3_t<true>;
#else
template [[host_name("poly_a10_gdn_wy_state_scan_v3")]]
kernel decltype(poly_a10_gdn_wy_state_scan_v3_t<false>) poly_a10_gdn_wy_state_scan_v3_t<false>;
#endif

// ---- Stage 3: Strided-z Fused RMSNorm + Gate Epilogue (0 TGSM, 0 barriers) ----
// Grid: {num_chunks, heads, 1}, Threads: 128 (4 warps; each warp handles 16 rows x 128 dims).
kernel void poly_a10_gdn_wy_out_norm_gate_v2(constant GdnMppV2Args& a [[buffer(0)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int h = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const uint warp = uint(tid) >> 5u;
    const uint lane = uint(tid) & 31u;

    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    const ulong inner = ulong(a.heads) * 128ul;
    const ulong zs = ulong(a.z_stride);
    const ulong head_off = ulong(h) * 128ul + ulong(lane * 4u);

    device const half* oraw_c = static_cast<device const half*>(a.p[13]) + ch * 8192ul;
    device const float* norm_ptr = static_cast<device const float*>(a.p[8]);
    device const float* z_ptr = static_cast<device const float*>(a.p[9]);
    device float* out_ptr = static_cast<device float*>(a.p[10]);

    const float4 nw = float4(*reinterpret_cast<device const packed_float4*>(norm_ptr + lane * 4u));
    const bool use_sig = (a.sigmoid_gate != 0);

    for (int r = int(warp); r < len; r += 4) {
        const float4 ov = float4(*reinterpret_cast<device const half4*>(oraw_c + ulong(r) * 128ul + ulong(lane * 4u)));
        const float ss = simd_sum(dot(ov, ov));
        const float inv = rsqrt(ss * (1.0f / 128.0f) + a.eps);
        const int t = r0 + r;
        const float4 zv = float4(*reinterpret_cast<device const packed_float4*>(z_ptr + ulong(t) * zs + head_off));
        const float4 g = use_sig ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        *reinterpret_cast<device float4*>(out_ptr + ulong(t) * inner + head_off) = ov * (inv * nw * g);
    }
}

// ---- Stage 3 (opt-in STRATA_METAL_GDN_V2_FP16_OUT): Direct clamped half4 output (0 TGSM, 0 barriers) ----
// Grid: {num_chunks, heads, 1}, Threads: 128 (4 warps; each warp handles 16 rows x 128 dims).
kernel void poly_a10_gdn_wy_out_norm_gate_v2_h16(constant GdnMppV2Args& a [[buffer(0)]],
                                                 uint2 tg [[threadgroup_position_in_grid]],
                                                 ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int h = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const uint warp = uint(tid) >> 5u;
    const uint lane = uint(tid) & 31u;

    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    const ulong inner = ulong(a.heads) * 128ul;
    const ulong zs = ulong(a.z_stride);
    const ulong head_off = ulong(h) * 128ul + ulong(lane * 4u);

    device const half* oraw_c = static_cast<device const half*>(a.p[13]) + ch * 8192ul;
    device const float* norm_ptr = static_cast<device const float*>(a.p[8]);
    device const float* z_ptr = static_cast<device const float*>(a.p[9]);
    device half* out_ptr = static_cast<device half*>(a.p[10]);

    const float4 nw = float4(*reinterpret_cast<device const packed_float4*>(norm_ptr + lane * 4u));
    const bool use_sig = (a.sigmoid_gate != 0);

    for (int r = int(warp); r < len; r += 4) {
        const float4 ov = float4(*reinterpret_cast<device const half4*>(oraw_c + ulong(r) * 128ul + ulong(lane * 4u)));
        const float ss = simd_sum(dot(ov, ov));
        const float inv = rsqrt(ss * (1.0f / 128.0f) + a.eps);
        const int t = r0 + r;
        const float4 zv = float4(*reinterpret_cast<device const packed_float4*>(z_ptr + ulong(t) * zs + head_off));
        const float4 g = use_sig ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        const float4 val = ov * (inv * nw * g);
        *reinterpret_cast<device half4*>(out_ptr + ulong(t) * inner + head_off) =
            half4(clamp(val, float4(-kGdnV2HalfMax), float4(kGdnV2HalfMax)));
    }
}
