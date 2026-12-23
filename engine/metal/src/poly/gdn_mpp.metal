// Chunked WY-representation Metal 4 matmul2d GDN prefill scan (dim == 128, chunk = 64).
// Stage 0 (poly_gdn_wy_norm_pack / poly_gdn_conv4_norm_pack + poly_gdn_conv4_state_update):
//   fused [conv1d(k=4) + SiLU +] Q/K L2-norm + FP16 packing of Q, K, V directly from strided proj.
// Stage 1 (poly_gdn_wy_prepare): parallel across (chunks x heads) — computes K@K^T and Q@K^T via matmul2d,
//   fuses gate softplus/sigmoid in log-decay space via 2-warp simd_prefix_inclusive_sum, 4-way parallel
//   16x16 FP32 lower-triangular inversion + block-recursive combine, and exports M_qk, U = M_solve @ V,
//   and W = (M_solve * diag(pref)) @ K via direct device matmul2d stores.
// Stage 2 (poly_gdn_wy_state_scan[_v32]): minimal 2-matmul sequential recurrence (W@S and K^T@Dh_suf only!),
//   heads*4 (v_tile=32, 12.25 KiB TG, <=40 GPU cores) or heads*2 (v_tile=64, 24.25 KiB TG, >40 GPU cores),
//   saving S_chunk and Delta in place.
// Stage 3 (poly_gdn_wy_out_fused): 100% parallel across (chunks*2 x heads) — computes
//   O = pref * (Q @ S_chunk) + M_qk @ Delta via matmul2d(32,128,128) + matmul2d(32,128,64) AND fuses
//   RMSNorm + sigmoid/silu gate directly before coalesced float4/half4 output write.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GdnMppArgs {
    // 0:qkv/proj, 1:alpha, 2:beta, 3:dt, 4:a_w, 5:state, 6:out, 7:z, 8:norm,
    // 9:qh, 10:kh, 11:vh, 12:wh, 13:uh_delta, 14:m_qk, 15:meta, 16:s_chunks,
    // 17:conv_state, 18:conv_w
    device void* p[19];
    int heads, keys, rows, num_chunks;
    float eps;
    int flags, z_stride, ab_stride;
    int x_stride, pad;
};

constant float kGdnHalfMax = 65504.0f;

// Stage 0 (post-conv): Grid {num_chunks, heads, 1}, Threads 256.
kernel void poly_gdn_wy_norm_pack(constant GdnMppArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int h = int(tg.y);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const ulong keys_d = ulong(a.keys) * 128ul;
    const ulong inner = ulong(a.heads) * 128ul;
    const ulong row_n = 2ul * keys_d + inner;

    device const float* qkv = static_cast<device const float*>(a.p[0]);
    device half* vh_out = static_cast<device half*>(a.p[11]) + (ulong(c) * ulong(a.heads) + ulong(h)) * 8192ul;
    const bool pack_qk = (h < a.keys);
    device half* qh_out = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(a.keys) + ulong(h)) * 8192ul;
    device half* kh_out = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(a.keys) + ulong(h)) * 8192ul;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const float inv_sqrt_d = rsqrt(128.0f);

    for (int r = int(warp); r < 64; r += 8) {
        const ulong dst_off = ulong(r) * 128ul + ulong(lane * 4u);
        if (r < len) {
            device const float* xr = qkv + ulong(r0 + r) * row_n;
            const float4 vv = *reinterpret_cast<device const float4*>(xr + 2ul * keys_d + ulong(h) * 128ul + lane * 4u);
            *reinterpret_cast<device half4*>(vh_out + dst_off) = half4(clamp(vv, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            if (pack_qk) {
                const float4 qv = *reinterpret_cast<device const float4*>(xr + ulong(h) * 128ul + lane * 4u);
                const float4 kv = *reinterpret_cast<device const float4*>(xr + keys_d + ulong(h) * 128ul + lane * 4u);
                const float qs = simd_sum(dot(qv, qv));
                const float ks = simd_sum(dot(kv, kv));
                const float qi = rsqrt(qs + a.eps) * inv_sqrt_d;
                const float ki = rsqrt(ks + a.eps);
                *reinterpret_cast<device half4*>(qh_out + dst_off) = half4(clamp(qv * qi, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
                *reinterpret_cast<device half4*>(kh_out + dst_off) = half4(clamp(kv * ki, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
            }
        } else {
            *reinterpret_cast<device half4*>(vh_out + dst_off) = half4(0.0h);
            if (pack_qk) {
                *reinterpret_cast<device half4*>(qh_out + dst_off) = half4(0.0h);
                *reinterpret_cast<device half4*>(kh_out + dst_off) = half4(0.0h);
            }
        }
    }
}

// Stage 0 (fused conv4 + SiLU + Q/K L2-norm + FP16 pack): Grid {num_chunks, heads + 2 * keys, 1}, Threads 32.
// Each 1-warp TG streams 64 rows through float4 registers (s0..s3), reading raw strided proj ONCE per row
// (plus 3 halo rows for c > 0, or conv_state for c == 0), with 0 bytes of threadgroup memory.
kernel void poly_gdn_conv4_norm_pack(constant GdnMppArgs& a [[buffer(0)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    const int c = int(tg.x);
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    const int grp = int(tg.y);
    const int keys = a.keys;
    const int heads = a.heads;
    const int conv_dim = (2 * keys + heads) * 128;
    const ulong eff_x_stride = ulong(a.x_stride > 0 ? a.x_stride : conv_dim);

    int kind = 0;
    int h = 0;
    int base_ch = 0;
    device half* dst_out = nullptr;
    if (grp < keys) {
        kind = 0;
        h = grp;
        base_ch = h * 128;
        dst_out = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(keys) + ulong(h)) * 8192ul;
    } else if (grp < 2 * keys) {
        kind = 1;
        h = grp - keys;
        base_ch = (keys + h) * 128;
        dst_out = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(keys) + ulong(h)) * 8192ul;
    } else {
        kind = 2;
        h = grp - 2 * keys;
        base_ch = (2 * keys + h) * 128;
        dst_out = static_cast<device half*>(a.p[11]) + (ulong(c) * ulong(heads) + ulong(h)) * 8192ul;
    }

    const uint lane = uint(tid);
    const uint c0 = uint(base_ch) + lane * 4u;
    device const float* proj = static_cast<device const float*>(a.p[0]);
    device const float* conv_state = static_cast<device const float*>(a.p[17]);
    device const float* conv_w = static_cast<device const float*>(a.p[18]);

    // conv_w[ch * 4 + tap]: load 4 float4s for channels c0..c0+3 and transpose in registers.
    const float4 cw0 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 0u) * 4ul);
    const float4 cw1 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 1u) * 4ul);
    const float4 cw2 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 2u) * 4ul);
    const float4 cw3 = *reinterpret_cast<device const float4*>(conv_w + ulong(c0 + 3u) * 4ul);
    const float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    float4 s0, s1, s2;
    if (r0 == 0) {
        device const float* st0 = conv_state + ulong(c0) * 3ul;
        s0 = float4(st0[0], st0[3], st0[6], st0[9]);
        s1 = float4(st0[1], st0[4], st0[7], st0[10]);
        s2 = float4(st0[2], st0[5], st0[8], st0[11]);
    } else {
        s0 = *reinterpret_cast<device const float4*>(proj + ulong(r0 - 3) * eff_x_stride + ulong(c0));
        s1 = *reinterpret_cast<device const float4*>(proj + ulong(r0 - 2) * eff_x_stride + ulong(c0));
        s2 = *reinterpret_cast<device const float4*>(proj + ulong(r0 - 1) * eff_x_stride + ulong(c0));
    }

    const float inv_sqrt_d = rsqrt(128.0f);
    for (int r = 0; r < 64; ++r) {
        const ulong dst_off = ulong(r) * 128ul + ulong(lane * 4u);
        if (r < len) {
            const float4 s3 = *reinterpret_cast<device const float4*>(proj + ulong(r0 + r) * eff_x_stride + ulong(c0));
            float4 y = fma(s3, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
            y = y / (1.0f + exp(-y));
            s0 = s1;
            s1 = s2;
            s2 = s3;
            if (kind == 0) {
                const float ss = simd_sum(dot(y, y));
                y *= rsqrt(ss + a.eps) * inv_sqrt_d;
            } else if (kind == 1) {
                const float ss = simd_sum(dot(y, y));
                y *= rsqrt(ss + a.eps);
            }
            *reinterpret_cast<device half4*>(dst_out + dst_off) = half4(clamp(y, float4(-kGdnHalfMax), float4(kGdnHalfMax)));
        } else {
            *reinterpret_cast<device half4*>(dst_out + dst_off) = half4(0.0h);
        }
    }
}

// Race-free conv_state update after poly_gdn_conv4_norm_pack (requires rows >= 3; guarded by rows >= 64).
// Grid: {(conv_dim + 255) / 256, 1, 1}, Threads: 256.
kernel void poly_gdn_conv4_state_update(constant GdnMppArgs& a [[buffer(0)]],
                                        uint ch [[thread_position_in_grid]]) {
    const uint conv_dim = uint(2 * a.keys + a.heads) * 128u;
    if (ch >= conv_dim) return;
    device const float* proj = static_cast<device const float*>(a.p[0]);
    device float* conv_state = static_cast<device float*>(a.p[17]);
    const ulong eff_x_stride = ulong(a.x_stride > 0 ? a.x_stride : int(conv_dim));
    const ulong base_r = ulong(a.rows - 3);
    device float* dst = conv_state + ulong(ch) * 3ul;
    dst[0] = proj[(base_r + 0ul) * eff_x_stride + ulong(ch)];
    dst[1] = proj[(base_r + 1ul) * eff_x_stride + ulong(ch)];
    dst[2] = proj[(base_r + 2ul) * eff_x_stride + ulong(ch)];
}

// Stage 1: Grid {num_chunks, heads, 1}, Threads 256 (8 SIMD groups).
// Computes K@K^T and Q@K^T via matmul2d, fuses gate softplus/sigmoid via 2-warp simd_prefix_inclusive_sum,
// 4-way parallel 16x16 FP32 diagonal inversion + 256-thread FP32 combine + matmul2d 32x32 combine.
kernel void poly_gdn_wy_prepare(constant GdnMppArgs& a [[buffer(0)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sGkk[64 * 64];     // 16,384 B (K@K^T)
    threadgroup float4 sWork4[512];      //  8,192 B (16B-aligned: FP32 L/inv scratch, then half sMsolve[64*64])
    threadgroup half sAinv[32 * 32];     //  2,048 B
    threadgroup half sCinv[32 * 32];     //  2,048 B
    threadgroup half sB[32 * 32];        //  2,048 B
    threadgroup float g_cum[64];         //    256 B
    threadgroup float s_beta[64];        //    256 B
    threadgroup float s_pref[64];        //    256 B
    threadgroup float s_g0_tot;          //      4 B

    threadgroup float* sWorkF = reinterpret_cast<threadgroup float*>(sWork4);
    threadgroup half* sMsolve = reinterpret_cast<threadgroup half*>(sWork4);

    const int c = int(tg.x);
    const int h = int(tg.y);
    const int hk = h % a.keys;
    const int r0 = c * 64;
    const int len = min(64, a.rows - r0);
    if (len <= 0) return;

    device const float* alpha = static_cast<device const float*>(a.p[1]);
    device const float* beta = static_cast<device const float*>(a.p[2]);
    device const float* dt = static_cast<device const float*>(a.p[3]);
    device const float* a_w = static_cast<device const float*>(a.p[4]);
    device half* qh_c = static_cast<device half*>(a.p[9]) + (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    device half* kh_c = static_cast<device half*>(a.p[10]) + (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    device half* vh_c = static_cast<device half*>(a.p[11]) + ch * 8192ul;
    device half* wh_c = static_cast<device half*>(a.p[12]) + ch * 8192ul;
    device half* uh_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
    device half* mqk_c = static_cast<device half*>(a.p[14]) + ch * 4096ul;
    device float* meta_c = static_cast<device float*>(a.p[15]) + ch * 132ul;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_c, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tGkk(sGkk, dextents<int32_t, 2>(64, 64));

    constexpr auto d_gram = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<d_gram, execution_simdgroups<8>> op_gram;

    const ulong ab_str = ulong(a.ab_stride > 0 ? a.ab_stride : a.heads);
    const int r16 = int(tid >> 4u);
    const int c16 = int(tid & 15u);

    // Compute K@K^T (into sGkk) and Q@K^T (into registers cGqk) back-to-back while kh_c is L1-hot,
    // then materialize meta_c + mqk_c in a scoped block so cGqk's registers are freed before inversion & op_wu.
    {
        op_gram.run(tK, tK, tGkk);
        auto cGqk = op_gram.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_gram.run(tQ, tK, cGqk);

        // 2-warp parallel inclusive prefix sum for g_cum[0..len).
        float g_pref = 0.0f;
        if (tid < 64u) {
            const int r = int(tid);
            float g_val = 0.0f;
            if (r < len) {
                const ulong gi = ulong(r0 + r) * ab_str + ulong(h);
                const float g = alpha[gi] + dt[h];
                g_val = (g > 20.0f ? g : log(1.0f + exp(g))) * a_w[h];
                s_beta[r] = 1.0f / (1.0f + exp(-beta[gi]));
            } else {
                s_beta[r] = 0.0f;
            }
            g_pref = simd_prefix_inclusive_sum(g_val);
            if (tid == 31u) s_g0_tot = g_pref;
            if (tid < 32u) g_cum[r] = (r < len) ? g_pref : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 32u && tid < 64u) {
            const int r = int(tid);
            g_cum[r] = (r < len) ? (g_pref + s_g0_tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_end = g_cum[len - 1];
        if (tid < 64u) {
            const int r = int(tid);
            const float pf = (r < len) ? exp(g_cum[r]) : 0.0f;
            s_pref[r] = pf;
            meta_c[r] = pf;
            meta_c[64 + r] = (r < len) ? exp(g_end - g_cum[r]) : 0.0f;
            if (tid == 0u) meta_c[128] = exp(g_end);
        }

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cGqk.get_capacity(); ++i) {
            if (cGqk.is_valid_element(i)) {
                const auto ids = cGqk.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int r = int(ids[1]);
                half v = half(0.0h);
                if (r < len && col <= r) {
                    const float gam = exp(g_cum[r] - g_cum[col]);
                    v = half(clamp(gam * cGqk[i], -kGdnHalfMax, kGdnHalfMax));
                }
                sMsolve[r * 64 + col] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx4 = int(tid); idx4 < 1024; idx4 += 256) {
            *reinterpret_cast<device half4*>(mqk_c + idx4 * 4) =
                *reinterpret_cast<threadgroup const half4*>(sMsolve + idx4 * 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 1: Build scaled lower-triangular L blocks from sGkk into sWorkF and sB.
    // sWorkF[0..1023]    = 4 diagonal 16x16 blocks D0..D3 (FP32)
    // sWorkF[1024..1279] = 16x16 sub-diagonal L10 (rows 16..31, cols 0..15, FP32)
    // sWorkF[1280..1535] = 16x16 sub-diagonal L32 (rows 48..63, cols 32..47, FP32)
    // sB[0..1023]        = 32x32 off-diagonal B   (rows 32..63, cols 0..31, FP16)
#pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const int gr = q * 16 + r16;
        const int gc = q * 16 + c16;
        float lv = 0.0f;
        if (gr < len && c16 < r16) {
            lv = s_beta[gr] * exp(g_cum[gr] - g_cum[gc]) * sGkk[gr * 64 + gc];
        }
        sWorkF[q * 256 + r16 * 16 + c16] = lv;
    }
    {
        const int gr10 = 16 + r16;
        float lv10 = 0.0f;
        if (gr10 < len) {
            lv10 = s_beta[gr10] * exp(g_cum[gr10] - g_cum[c16]) * sGkk[gr10 * 64 + c16];
        }
        sWorkF[1024 + r16 * 16 + c16] = lv10;

        const int gr32 = 48 + r16;
        const int gc32 = 32 + c16;
        float lv32 = 0.0f;
        if (gr32 < len) {
            lv32 = s_beta[gr32] * exp(g_cum[gr32] - g_cum[gc32]) * sGkk[gr32 * 64 + gc32];
        }
        sWorkF[1280 + r16 * 16 + c16] = lv32;
    }
    for (int idx = int(tid); idx < 1024; idx += 256) {
        const int br = idx >> 5;
        const int bc = idx & 31;
        const int gr = 32 + br;
        float lv = 0.0f;
        if (gr < len) {
            lv = s_beta[gr] * exp(g_cum[gr] - g_cum[bc]) * sGkk[gr * 64 + bc];
        }
        sB[idx] = half(clamp(lv, -kGdnHalfMax, kGdnHalfMax));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 4-way parallel 16x16 unit lower-triangular inversion (64 threads, max depth 15).
    float inv[16];
    if (tid < 64u) {
        const int q = int(tid >> 4u);
        const int col = int(tid & 15u);
        const int base = q * 16;
        const int sub_len = clamp(len - base, 0, 16);
        for (int r = 0; r < 16; ++r) inv[r] = 0.0f;
        if (col < sub_len) {
            inv[col] = 1.0f;
            for (int r = col + 1; r < sub_len; ++r) {
                float s = 0.0f;
                const int row_off = q * 256 + r * 16;
                for (int k = col; k < r; ++k) {
                    s = fma(sWorkF[row_off + k], inv[k], s);
                }
                inv[r] = -s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const int q = int(tid >> 4u);
        const int col = int(tid & 15u);
        for (int r = 0; r < 16; ++r) {
            sWorkF[q * 256 + r * 16 + col] = inv[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: 256-thread FP32 16x16 -> 32x32 block combine:
    //   T0 = L10 @ D0^-1 -> sWorkF[1536..1791], A10 = -D1^-1 @ T0
    //   T1 = L32 @ D2^-1 -> sWorkF[1792..2047], C10 = -D3^-1 @ T1
    {
        float t0 = 0.0f;
        if (16 + r16 < len) {
            const int row_off = 1024 + r16 * 16;
            for (int k = c16; k < 16; ++k) {
                t0 = fma(sWorkF[row_off + k], sWorkF[k * 16 + c16], t0);
            }
        }
        sWorkF[1536 + r16 * 16 + c16] = t0;

        float t1 = 0.0f;
        if (48 + r16 < len) {
            const int row_off = 1280 + r16 * 16;
            for (int k = c16; k < 16; ++k) {
                t1 = fma(sWorkF[row_off + k], sWorkF[512 + k * 16 + c16], t1);
            }
        }
        sWorkF[1792 + r16 * 16 + c16] = t1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a10 = 0.0f;
    if (16 + r16 < len) {
        const int row_off = 256 + r16 * 16;
        for (int k = 0; k <= r16; ++k) {
            a10 = fma(sWorkF[row_off + k], sWorkF[1536 + k * 16 + c16], a10);
        }
        a10 = -a10;
    }
    float c10 = 0.0f;
    if (48 + r16 < len) {
        const int row_off = 768 + r16 * 16;
        for (int k = 0; k <= r16; ++k) {
            c10 = fma(sWorkF[row_off + k], sWorkF[1792 + k * 16 + c16], c10);
        }
        c10 = -c10;
    }
    const float d0v = sWorkF[0 * 256 + int(tid)];
    const float d1v = sWorkF[1 * 256 + int(tid)];
    const float d2v = sWorkF[2 * 256 + int(tid)];
    const float d3v = sWorkF[3 * 256 + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sAinv[r16 * 32 + c16] = half(clamp(d0v, -kGdnHalfMax, kGdnHalfMax));
    sAinv[r16 * 32 + (16 + c16)] = half(0.0h);
    sAinv[(16 + r16) * 32 + c16] = half(clamp(a10, -kGdnHalfMax, kGdnHalfMax));
    sAinv[(16 + r16) * 32 + (16 + c16)] = half(clamp(d1v, -kGdnHalfMax, kGdnHalfMax));

    sCinv[r16 * 32 + c16] = half(clamp(d2v, -kGdnHalfMax, kGdnHalfMax));
    sCinv[r16 * 32 + (16 + c16)] = half(0.0h);
    sCinv[(16 + r16) * 32 + c16] = half(clamp(c10, -kGdnHalfMax, kGdnHalfMax));
    sCinv[(16 + r16) * 32 + (16 + c16)] = half(clamp(d3v, -kGdnHalfMax, kGdnHalfMax));

    const float b0 = s_beta[c16];
    const float b1 = s_beta[16 + c16];
    const float b2 = s_beta[32 + c16];
    const float b3 = s_beta[48 + c16];
    sMsolve[r16 * 64 + c16] = half(clamp(d0v * b0, -kGdnHalfMax, kGdnHalfMax));
    sMsolve[r16 * 64 + (16 + c16)] = half(0.0h);
    sMsolve[(16 + r16) * 64 + c16] = half(clamp(a10 * b0, -kGdnHalfMax, kGdnHalfMax));
    sMsolve[(16 + r16) * 64 + (16 + c16)] = half(clamp(d1v * b1, -kGdnHalfMax, kGdnHalfMax));
    sMsolve[r16 * 64 + (32 + c16)] = half(0.0h);
    sMsolve[r16 * 64 + (48 + c16)] = half(0.0h);
    sMsolve[(16 + r16) * 64 + (32 + c16)] = half(0.0h);
    sMsolve[(16 + r16) * 64 + (48 + c16)] = half(0.0h);
    sMsolve[(32 + r16) * 64 + (32 + c16)] = half(clamp(d2v * b2, -kGdnHalfMax, kGdnHalfMax));
    sMsolve[(32 + r16) * 64 + (48 + c16)] = half(0.0h);
    sMsolve[(48 + r16) * 64 + (32 + c16)] = half(clamp(c10 * b2, -kGdnHalfMax, kGdnHalfMax));
    sMsolve[(48 + r16) * 64 + (48 + c16)] = half(clamp(d3v * b3, -kGdnHalfMax, kGdnHalfMax));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: 32x32 -> 64x64 block combine for bottom-left quadrant: -C^-1 @ B @ A^-1 * diag(beta[0..31]).
    if (len > 32) {
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tAinv(sAinv, dextents<int32_t, 2>(32, 32));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tCinv(sCinv, dextents<int32_t, 2>(32, 32));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(sB, dextents<int32_t, 2>(32, 32));
        constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false);
        matmul2d<d32, execution_simdgroups<8>> op32;
        auto cBA = op32.get_destination_cooperative_tensor<decltype(tB), decltype(tAinv), float>();
        op32.run(tB, tAinv, cBA);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cBA.get_capacity(); ++i) {
            if (cBA.is_valid_element(i)) {
                const auto ids = cBA.get_multidimensional_index(i);
                sB[ids[1] * 32 + ids[0]] = half(clamp(cBA[i], -kGdnHalfMax, kGdnHalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cBL = op32.get_destination_cooperative_tensor<decltype(tCinv), decltype(tB), float>();
        op32.run(tCinv, tB, cBL);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cBL.get_capacity(); ++i) {
            if (cBL.is_valid_element(i)) {
                const auto ids = cBL.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int r = 32 + int(ids[1]);
                const float v = (r < len && col < len) ? (-cBL[i] * s_beta[col]) : 0.0f;
                sMsolve[r * 64 + col] = half(clamp(v, -kGdnHalfMax, kGdnHalfMax));
            }
        }
    } else {
        sMsolve[(32 + r16) * 64 + c16] = half(0.0h);
        sMsolve[(32 + r16) * 64 + (16 + c16)] = half(0.0h);
        sMsolve[(48 + r16) * 64 + c16] = half(0.0h);
        sMsolve[(48 + r16) * 64 + (16 + c16)] = half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV(vh_c, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tMs(sMsolve, dextents<int32_t, 2>(64, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tU_out(uh_c, dextents<int32_t, 2>(128, 64));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW_out(wh_c, dextents<int32_t, 2>(128, 64));
    constexpr auto d_wu = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<d_wu, execution_simdgroups<8>> op_wu;
    op_wu.run(tMs, tV, tU_out);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < 4096; idx += 256) {
        const int col = idx & 63;
        sMsolve[idx] = half(clamp(float(sMsolve[idx]) * s_pref[col], -kGdnHalfMax, kGdnHalfMax));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_wu.run(tMs, tK, tW_out);
}

#ifdef STRATA_GDN_BF16
inline ushort gdn_mpp_f32_to_bf16_rtne(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}
#endif

// Stage 2: Minimal 2-matmul sequential state recurrence (W@S and K^T@Dh_suf only).
// VT=64: Grid {heads * 2, 1, 1}, Threads 256, 24.25 KiB TG mem.
// VT=32: Grid {heads * 4, 1, 1}, Threads 256, 12.25 KiB TG mem.
// Saves S_chunk[c, h, 128, 128] (half) and overwrites uh_delta[c, h, 64, 128] with Delta (half).
template<int VT, bool STATE_BF16>
kernel void poly_gdn_wy_state_scan_impl(constant GdnMppArgs& a [[buffer(0)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int kTiles = 128 / VT;
    constexpr int kShift = (VT == 64) ? 1 : 2;
    constexpr int kV4 = VT / 4;
    constexpr int kV4Shift = (VT == 64) ? 4 : 3;

    threadgroup half Sh[128 * VT];  // 16,384 B (VT=64) or 8,192 B (VT=32); also reused for Dh_suf[64*VT]
    threadgroup half Dh[64 * VT];   //  8,192 B (VT=64) or 4,096 B (VT=32)
    threadgroup float s_suf[64];    //    256 B

    const uint c0 = tg * uint(VT);
    const int h = int(tg >> uint(kShift));
    const int v_tile = int(tg & uint(kTiles - 1));
    const int hk = h % a.keys;

    device float* state = static_cast<device float*>(a.p[5]);
    device half* kh_all = static_cast<device half*>(a.p[10]);
    device half* wh_all = static_cast<device half*>(a.p[12]);
    device half* uh_all = static_cast<device half*>(a.p[13]);
    device const float* meta_all = static_cast<device const float*>(a.p[15]);
    device half* schunk_all = static_cast<device half*>(a.p[16]);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tSh(Sh, dextents<int32_t, 2>(VT, 128));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tDhSuf(Sh, dextents<int32_t, 2>(VT, 64));

    constexpr auto d_ws = matmul2d_descriptor(64, VT, 128, false, false, false);
    constexpr auto d_up = matmul2d_descriptor(128, VT, 64, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_ws, execution_simdgroups<8>> op_ws;
    matmul2d<d_up, execution_simdgroups<8>> op_up;

    using DevT = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using TgT = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    auto cS = op_up.template get_destination_cooperative_tensor<DevT, TgT, float>();
    auto cWS = op_ws.template get_destination_cooperative_tensor<DevT, TgT, float>();

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            const ulong off = ulong(c0 + ids[0]) * 128ul + ulong(ids[1]);
#ifdef STRATA_GDN_BF16
            if constexpr (STATE_BF16) {
                const ushort b = reinterpret_cast<device const ushort*>(state)[off];
                cS[i] = as_type<float>(uint(b) << 16u);
            } else {
                cS[i] = state[off];
            }
#else
            cS[i] = state[off];
#endif
        }
    }

    for (int c = 0; c < a.num_chunks; ++c) {
        const int r0 = c * 64;
        const int len = min(64, a.rows - r0);
        const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
        const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
        device const float* meta = meta_all + ch * 132ul;

        if (tid < 64u) s_suf[tid] = meta[64 + tid];
        const float chunk_decay = meta[128];

#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                const auto ids = cS.get_multidimensional_index(i);
                Sh[ids[1] * VT + ids[0]] = half(clamp(cS[i], -kGdnHalfMax, kGdnHalfMax));
            }
        }
        device half* u_c = uh_all + ch * 8192ul + ulong(v_tile * VT);
        for (int idx4 = int(tid); idx4 < 64 * kV4; idx4 += 256) {
            const int r = idx4 >> kV4Shift;
            const int d4 = idx4 & (kV4 - 1);
            *reinterpret_cast<threadgroup half4*>(Dh + idx4 * 4) =
                (r < len) ? *reinterpret_cast<device const half4*>(u_c + r * 128 + d4 * 4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Export S_chunk[c, h, 128, 128] (coalesced half4) AND run W @ S.
        device half* s_out = schunk_all + ch * 16384ul + ulong(v_tile * VT);
        for (int idx4 = int(tid); idx4 < 128 * kV4; idx4 += 256) {
            const int k_row = idx4 >> kV4Shift;
            const int d4 = idx4 & (kV4 - 1);
            *reinterpret_cast<device half4*>(s_out + k_row * 128 + d4 * 4) =
                *reinterpret_cast<threadgroup const half4*>(Sh + idx4 * 4);
        }

        tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(wh_all + ch * 8192ul, dextents<int32_t, 2>(128, 64));
        op_ws.run(tW, tSh, cWS);
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
            if (cWS.is_valid_element(i)) {
                const auto ids = cWS.get_multidimensional_index(i);
                const int r = int(ids[1]);
                const int idx = r * VT + int(ids[0]);
                const float dv = (r < len) ? (float(Dh[idx]) - cWS[i]) : 0.0f;
                Dh[idx] = half(clamp(dv, -kGdnHalfMax, kGdnHalfMax));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Store Delta back to u_c (coalesced half4), build Dh_suf in Sh, and decay cS.
        for (int idx4 = int(tid); idx4 < 64 * kV4; idx4 += 256) {
            const int r = idx4 >> kV4Shift;
            const int d4 = idx4 & (kV4 - 1);
            const half4 dv = *reinterpret_cast<threadgroup const half4*>(Dh + idx4 * 4);
            *reinterpret_cast<device half4*>(u_c + r * 128 + d4 * 4) = dv;
            const half sf = (r < len) ? half(s_suf[r]) : half(0.0h);
            *reinterpret_cast<threadgroup half4*>(Sh + idx4 * 4) = dv * sf;
        }
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] *= chunk_decay;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(kh_all + qk_base, dextents<int32_t, 2>(128, 64));
        op_up.run(tK, tDhSuf, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
        if (cS.is_valid_element(i)) {
            const auto ids = cS.get_multidimensional_index(i);
            const ulong off = ulong(c0 + ids[0]) * 128ul + ulong(ids[1]);
#ifdef STRATA_GDN_BF16
            if constexpr (STATE_BF16) {
                reinterpret_cast<device ushort*>(state)[off] = gdn_mpp_f32_to_bf16_rtne(cS[i]);
            } else {
                state[off] = cS[i];
            }
#else
            state[off] = cS[i];
#endif
        }
    }
}
#ifdef STRATA_GDN_BF16
template [[host_name("poly_gdn_wy_state_scan_bf16")]] kernel decltype(poly_gdn_wy_state_scan_impl<64, true>) poly_gdn_wy_state_scan_impl<64, true>;
template [[host_name("poly_gdn_wy_state_scan_v32_bf16")]] kernel decltype(poly_gdn_wy_state_scan_impl<32, true>) poly_gdn_wy_state_scan_impl<32, true>;
#else
template [[host_name("poly_gdn_wy_state_scan")]] kernel decltype(poly_gdn_wy_state_scan_impl<64, false>) poly_gdn_wy_state_scan_impl<64, false>;
template [[host_name("poly_gdn_wy_state_scan_v32")]] kernel decltype(poly_gdn_wy_state_scan_impl<32, false>) poly_gdn_wy_state_scan_impl<32, false>;
#endif

// Stage 3: 100% parallel output + fused RMSNorm + sigmoid/silu gate.
// Grid: {num_chunks * 2, heads, 1}, Threads: 128 (4 SIMD groups), 16.1 KiB TG mem!
// Each TG owns 32 rows x all 128 value cols of one head -> computes O = pref*(Q@S) + M_qk@Delta,
// then runs warp-parallel RMSNorm + z-gate and writes coalesced float4 directly to out!
kernel void poly_gdn_wy_out_fused(constant GdnMppArgs& a [[buffer(0)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float sOut[32 * 128];  // 16,384 B

    const int c = int(tg.x >> 1u);
    const int r_half = int(tg.x & 1u);
    const int h = int(tg.y);
    const int hk = h % a.keys;
    const int r0 = c * 64 + r_half * 32;
    const int len = min(32, a.rows - r0);
    if (len <= 0) return;

    const ulong qk_base = (ulong(c) * ulong(a.keys) + ulong(hk)) * 8192ul;
    const ulong ch = ulong(c) * ulong(a.heads) + ulong(h);
    const ulong inner = ulong(a.heads) * 128ul;

    device half* qh_sub = static_cast<device half*>(a.p[9]) + qk_base + ulong(r_half * 32) * 128ul;
    device half* schunk = static_cast<device half*>(a.p[16]) + ch * 16384ul;
    device half* mqk_sub = static_cast<device half*>(a.p[14]) + ch * 4096ul + ulong(r_half * 32) * 64ul;
    device half* delta_c = static_cast<device half*>(a.p[13]) + ch * 8192ul;
    device const float* meta = static_cast<device const float*>(a.p[15]) + ch * 132ul + ulong(r_half * 32);
    device const float* z_ptr = static_cast<device const float*>(a.p[7]);
    device const float* norm_ptr = static_cast<device const float*>(a.p[8]);

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ(qh_sub, dextents<int32_t, 2>(128, 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tS(schunk, dextents<int32_t, 2>(128, 128));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tMq(mqk_sub, dextents<int32_t, 2>(64, 32));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tD(delta_c, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(sOut, dextents<int32_t, 2>(128, 32));

    constexpr auto d_qs = matmul2d_descriptor(32, 128, 128, false, false, false);
    constexpr auto d_md = matmul2d_descriptor(32, 128, 64, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qs, execution_simdgroups<4>> op_qs;
    matmul2d<d_md, execution_simdgroups<4>> op_md;

    auto cO = op_qs.get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
    op_qs.run(tQ, tS, cO);
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            cO[i] *= meta[ids[1]];
        }
    }
    op_md.run(tMq, tD, cO);
    // Scatter cO -> sOut (no device scatter!) so warps can RMSNorm + z-gate + coalesced float4 write!
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto ids = cO.get_multidimensional_index(i);
            sOut[ids[1] * 128 + ids[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 warps x 8 rows = 32 rows; each lane owns 4 contiguous dims (d = lane * 4).
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const float4 nw = *reinterpret_cast<device const float4*>(norm_ptr + lane * 4u);
    const ulong head_off = ulong(h) * 128ul + ulong(lane * 4u);
    const ulong z_str = ulong(a.z_stride > 0 ? a.z_stride : int(inner));
    const bool use_sig = (a.flags & 1) != 0;
    const bool out_f16 = (a.flags & 2) != 0;

    for (int r = int(warp); r < len; r += 4) {
        const float4 ov = *reinterpret_cast<threadgroup const float4*>(sOut + r * 128 + lane * 4u);
        const float ss = simd_sum(dot(ov, ov));
        const float inv = rsqrt(ss * (1.0f / 128.0f) + a.eps);
        const ulong row_off = ulong(r0 + r) * inner + head_off;
        const ulong z_off = ulong(r0 + r) * z_str + head_off;
        const float4 zv = *reinterpret_cast<device const float4*>(z_ptr + z_off);
        const float4 g = use_sig ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        const float4 res = ov * (inv * nw * g);
        if (out_f16) {
            *reinterpret_cast<device half4*>(static_cast<device half*>(a.p[6]) + row_off) = half4(res);
        } else {
            *reinterpret_cast<device float4*>(static_cast<device float*>(a.p[6]) + row_off) = res;
        }
    }
}
