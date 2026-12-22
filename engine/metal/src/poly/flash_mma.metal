// Pure Metal 3 simdgroup_matrix FlashAttention kernels (no Metal 4 / MetalPerformancePrimitives).
// Compiles cleanly under MSL 3.1 on Apple Silicon (macOS 14/15 and macOS 26+).
// Loads K and V directly from fp16 or q8_0 caches (with ring wrapping) into <= 16 KiB TGSM.
#include <metal_stdlib>
using namespace metal;

struct Args {   // attention.metal's
    device void* p[11]; long pos;
    int dim,heads,kv,rows,window,ring,whole,stride,rot,sections,kind;
    float scale,eps;
};

struct FlashRow256Q8 {
    uint2 raw;
    half sc;
};

inline long flash_key_cell(long c0, int rel, int n_here, int ring) {
    if (rel >= n_here) return -1L;
    const long pos_k = c0 + long(rel);
    return ring > 0 ? pos_k % long(ring) : pos_k;
}

inline FlashRow256Q8 flash_prefetch_row256_q8(device const char* q8_codes,
                                              device const half* q8_scales,
                                              ulong cs, ulong ss,
                                              long cell, int kvh, uint lane) {
    if (cell < 0L) return {uint2(0u), half(0.0h)};
    const ulong row = ulong(cell);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return {
        *reinterpret_cast<device const uint2*>(q8_codes + row * cs + col_off),
        q8_scales[row * ss + ulong(kvh * 8) + ulong(lane >> 2u)]
    };
}

inline uint4 flash_prefetch_row256_f16(device const half* f16_ptr,
                                       ulong f16_rs,
                                       long cell, int kvh, uint lane) {
    if (cell < 0L) return uint4(0u);
    const ulong col_off = ulong(kvh * 256) + ulong(lane * 8u);
    return *reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
}

inline void flash_store_row256_q8(FlashRow256Q8 b, threadgroup half* dst_row, uint lane) {
    const float sc = float(b.sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u) = half4(float4(as_type<char4>(b.raw.x)) * sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + lane * 8u + 4u) = half4(float4(as_type<char4>(b.raw.y)) * sc);
}

inline void flash_store_row256_f16(uint4 raw, threadgroup half* dst_row, uint lane) {
    *reinterpret_cast<threadgroup uint4*>(dst_row + lane * 8u) = raw;
}

// High-throughput simdgroup_matrix dense batch attention for dim == 256, 1 <= per <= 8.
// 128 threads = 4 warps; qt = 8 / per tokens packed per TG; grid = (kv, (rows + qt - 1) / qt, 1).
// Total TG memory = 15,968 B (<= 16 KB -> 2 concurrent TGs/core, +8 half bank-conflict-free strides).
template <bool IS_Q8>
kernel void poly_flash_256_mma(constant Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kQStride = 264;   // 256 + 8 half -> 4 banks mod 32
    constexpr int kKvStride = 264;  // 256 + 8 half -> 4 banks mod 32 (16-byte aligned rows)
    constexpr int kPfStride = 64;   // 64 float
    constexpr int kPhStride = 72;   // 64 + 8 half -> 4 banks mod 32

    threadgroup half sq_h[8][kQStride];                  // 4,224 B
    threadgroup uint4 skv_raw[(16 * kKvStride) / 8];     // 8,448 B -> skv[16][264] + o_tmp
    threadgroup float sp_f[8][kPfStride];                // 2,048 B
    threadgroup uint4 sp_h_raw[(8 * kPhStride) / 8];     // 1,152 B -> sp_h[8][72] + sp_tmp[2][64]
    threadgroup float s_m[8];                            //    32 B
    threadgroup float s_l[8];                            //    32 B
    threadgroup float s_alpha[8];                        //    32 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_h_raw);
    threadgroup float* sp_tmp = reinterpret_cast<threadgroup float*>(sp_h_raw);

    const int per = a.heads / a.kv;
    const int qt = 8 / per;
    const int kvh = int(tg.x);
    const int t0 = int(tg.y) * qt;
    const int n_tok = min(qt, a.rows - t0);
    const int active_rows = n_tok * per;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int m = 0; m < 8; ++m) {
        if (m < active_rows) {
            const int dt = m / per;
            const int h_loc = m % per;
            device const float* q_row = q + (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 256ul;
            sq_h[m][tid] = half(q_row[tid]);
            sq_h[m][tid + 128u] = half(q_row[tid + 128u]);
        } else {
            sq_h[m][tid] = half(0.0h);
            sq_h[m][tid + 128u] = half(0.0h);
        }
    }
    if (tid < 8u) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    const ulong f16_rs = ulong(a.kv) * 256ul;
    const ulong q8_cs = ulong(a.kv) * 256ul;
    const ulong q8_ss = ulong(a.kv) * 8ul;

    // Warp-private 528-float slice inside skv (2,112 B): holds all 8 O_acc tiles (512 floats) at once.
    threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(skv + warp * 4u * uint(kKvStride));
    const uint kh = warp >> 1u;
    const uint dh = warp & 1u;

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const long first_tg = a.window > 0 ? max(0L, a.pos + long(t0) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t0 + n_tok) - 1L);

    for (long c0 = first_tg; c0 <= last_tg; c0 += 64L) {
        const int n_here = int(min(64L, last_tg - c0 + 1L));

        // Phase 1: Q (8x256) * K_chunk^T (256x64) -> sp_f (8x64), software-pipelined 16 K rows/step.
        {
            FlashRow256Q8 kq_buf[4];
            uint4 kf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const long cell = flash_key_cell(c0, int(warp * 4u + r), n_here, a.ring);
                if (IS_Q8) kq_buf[r] = flash_prefetch_row256_q8(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, lane);
                else       kf_buf[r] = flash_prefetch_row256_f16(k_f16, f16_rs, cell, kvh, lane);
            }

            for (int c_tile = 0; c_tile < n_here; c_tile += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) flash_store_row256_q8(kq_buf[r], dst, lane);
                    else       flash_store_row256_f16(kf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (c_tile + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const long cell = flash_key_cell(c0, c_tile + 16 + int(warp * 4u + r), n_here, a.ring);
                        if (IS_Q8) kq_buf[r] = flash_prefetch_row256_q8(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, lane);
                        else       kf_buf[r] = flash_prefetch_row256_f16(k_f16, f16_rs, cell, kvh, lane);
                    }
                }

                if (c_tile + int(kh) * 8 < n_here) {
                    simdgroup_float8x8 S_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    const int d_base = int(dh) * 128;
                    threadgroup half* sk_half = skv + kh * 8u * uint(kKvStride) + d_base;
#pragma clang loop unroll(full)
                    for (int d = 0; d < 128; d += 8) {
                        simdgroup_half8x8 mq, mk;
                        simdgroup_load(mq, &sq_h[0][d_base + d], kQStride, ulong2(0, 0), false);
                        simdgroup_load(mk, sk_half + d, kKvStride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_acc, mq, mk, S_acc);
                    }
                    if (dh == 0u) {
                        simdgroup_store(S_acc, &sp_f[0][c_tile + int(kh) * 8], kPfStride, ulong2(0, 0), false);
                    } else {
                        simdgroup_store(S_acc, sp_tmp + kh * 64u, 8, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint mh = tid >> 4u;
                const uint mc = tid & 15u;
                if (c_tile + int(mc) < n_here) {
                    sp_f[mh][c_tile + int(mc)] += sp_tmp[(mc >> 3u) * 64u + mh * 8u + (mc & 7u)];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 2: FP32 online softmax. Each of 4 warps handles 2 packed query rows.
        for (int hh = 0; hh < 2; ++hh) {
            const int m = int(warp) + hh * 4;
            if (m < active_rows) {
                const int dt = m / per;
                const long own = a.pos + long(t0 + dt);
                const long lo_m = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
                const long hi_m = a.whole ? (a.pos + long(a.rows) - 1L) : own;
                const long k0_pos = c0 + long(lane);
                const long k1_pos = k0_pos + 32L;
                const bool valid0 = (int(lane) < n_here) && (k0_pos >= lo_m) && (k0_pos <= hi_m);
                const bool valid1 = (int(lane) + 32 < n_here) && (k1_pos >= lo_m) && (k1_pos <= hi_m);
                const float s0 = valid0 ? (sp_f[m][lane] * a.scale) : -INFINITY;
                const float s1 = valid1 ? (sp_f[m][lane + 32u] * a.scale) : -INFINITY;
                const float m_chunk = simd_max(max(s0, s1));
                float alpha = 1.0f;
                float w0 = 0.0f;
                float w1 = 0.0f;
                if (m_chunk != -INFINITY) {
                    const float m_old = s_m[m];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w0 = valid0 ? exp(s0 - m_new) : 0.0f;
                    w1 = valid1 ? exp(s1 - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        s_m[m] = m_new;
                        s_l[m] = fma(s_l[m], alpha, l_chunk);
                    }
                }
                sp_h[m * kPhStride + int(lane)] = half(w0);
                sp_h[m * kPhStride + int(lane) + 32] = half(w1);
                if (lane == 0u) s_alpha[m] = alpha;
            } else {
                sp_h[m * kPhStride + int(lane)] = half(0.0h);
                sp_h[m * kPhStride + int(lane) + 32] = half(0.0h);
                if (lane == 0u) s_alpha[m] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: P (8x64) * V_chunk (64x256) -> O_acc[0..7] (8x64 per warp).
        if (c0 > first_tg) {
            bool need_rescale = false;
            for (int m = 0; m < active_rows; ++m) {
                if (s_alpha[m] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[r0];
                const float a1 = s_alpha[r1];
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    o_tmp[j * 64u + lane] *= a0;
                    o_tmp[j * 64u + lane + 32u] *= a1;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_load(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Software-pipelined 16 full V rows/step overlapping device prefetch with 16 back-to-back MMAs.
        {
            FlashRow256Q8 vq_buf[4];
            uint4 vf_buf[4];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const long cell = flash_key_cell(c0, int(warp * 4u + r), n_here, a.ring);
                if (IS_Q8) vq_buf[r] = flash_prefetch_row256_q8(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, lane);
                else       vf_buf[r] = flash_prefetch_row256_f16(v_f16, f16_rs, cell, kvh, lane);
            }

            const uint d_warp = warp * 64u;
            for (int k0 = 0; k0 < n_here; k0 += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    threadgroup half* dst = skv + (warp * 4u + r) * uint(kKvStride);
                    if (IS_Q8) flash_store_row256_q8(vq_buf[r], dst, lane);
                    else       flash_store_row256_f16(vf_buf[r], dst, lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (k0 + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const long cell = flash_key_cell(c0, k0 + 16 + int(warp * 4u + r), n_here, a.ring);
                        if (IS_Q8) vq_buf[r] = flash_prefetch_row256_q8(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, lane);
                        else       vf_buf[r] = flash_prefetch_row256_f16(v_f16, f16_rs, cell, kvh, lane);
                    }
                }

                simdgroup_half8x8 mp0;
                simdgroup_load(mp0, sp_h + k0, kPhStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + d_warp + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[j], mp0, mv, O_acc[j]);
                }
                if (k0 + 8 < n_here) {
                    simdgroup_half8x8 mp1;
                    simdgroup_load(mp1, sp_h + k0 + 8, kPhStride, ulong2(0, 0), false);
                    threadgroup half* sv1 = skv + 8u * uint(kKvStride) + d_warp;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sv1 + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[j], mp1, mv, O_acc[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Phase 4: Final output normalization O_acc[0..7] / s_l -> out (all 8 tiles at once).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const float l0 = (int(r0) < active_rows) ? s_l[r0] : 0.0f;
    const float l1 = (int(r1) < active_rows) ? s_l[r1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        simdgroup_store(O_acc[j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = static_cast<device float*>(a.p[3]);
    const uint d_base = warp * 64u + c0_l;
    if (int(r0) < active_rows) {
        const int dt0 = int(r0) / per;
        const int h0 = int(r0) % per;
        device float* o_row0 = out + (ulong(t0 + dt0) * ulong(a.heads) + ulong(kvh * per + h0)) * 256ul;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_row0[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
        }
    }
    if (int(r1) < active_rows) {
        const int dt1 = int(r1) / per;
        const int h1 = int(r1) % per;
        device float* o_row1 = out + (ulong(t0 + dt1) * ulong(a.heads) + ulong(kvh * per + h1)) * 256ul;
#pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            o_row1[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
        }
    }
    if (a.p[10] && warp == 0u && int(lane) < active_rows) {
        const int m = int(lane);
        const int dt = m / per;
        const int h_loc = m % per;
        const float ls = s_l[m];
        device float* ml = static_cast<device float*>(a.p[10]) +
                           2ul * (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc));
        ml[0] = (ls > 0.0f) ? s_m[m] : -INFINITY;
        ml[1] = ls;
    }
}

template [[host_name("poly_flash_256_mma_0")]] kernel decltype(poly_flash_256_mma<false>) poly_flash_256_mma<false>;
template [[host_name("poly_flash_256_mma_1")]] kernel decltype(poly_flash_256_mma<true>) poly_flash_256_mma<true>;

// ---- Shared row helpers for D=64 and D=128 (8 elements/thread) ----

template <int D>
inline FlashRow256Q8 flash_prefetch_row_d_q8(device const char* q8_codes,
                                             device const half* q8_scales,
                                             ulong cs, ulong ss,
                                             long cell, int kvh, uint d8) {
    if (cell < 0L) return {uint2(0u), half(0.0h)};
    const ulong row = ulong(cell);
    const ulong col_off = ulong(kvh * D) + ulong(d8 * 8u);
    return {
        *reinterpret_cast<device const uint2*>(q8_codes + row * cs + col_off),
        q8_scales[row * ss + ulong(kvh * (D / 32)) + ulong(d8 >> 2u)]
    };
}

template <int D>
inline uint4 flash_prefetch_row_d_f16(device const half* f16_ptr,
                                      ulong f16_rs,
                                      long cell, int kvh, uint d8) {
    if (cell < 0L) return uint4(0u);
    const ulong col_off = ulong(kvh * D) + ulong(d8 * 8u);
    return *reinterpret_cast<device const uint4*>(f16_ptr + ulong(cell) * f16_rs + col_off);
}

inline void flash_store_row_d_q8(FlashRow256Q8 b, threadgroup half* dst_row, uint d8) {
    const float sc = float(b.sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + d8 * 8u) = half4(float4(as_type<char4>(b.raw.x)) * sc);
    *reinterpret_cast<threadgroup half4*>(dst_row + d8 * 8u + 4u) = half4(float4(as_type<char4>(b.raw.y)) * sc);
}

inline void flash_store_row_d_f16(uint4 raw, threadgroup half* dst_row, uint d8) {
    *reinterpret_cast<threadgroup uint4*>(dst_row + d8 * 8u) = raw;
}

// Pure Metal 3 simdgroup_matrix dense batch attention for dim == 64 (arbitrary per >= 1).
// 128 threads = 4 warps; each warp owns 8 packed query rows (32 rows/TG); KC = 32 keys/chunk.
// Grid = (kv * n_gqa, (rows + qt - 1) / qt, 1), where n_gqa = (per + 31) / 32, qt = 32 / min(per, 32).
// Total TG memory = 13,696 B (<= 16 KB -> 2 concurrent TGs/core, +8 half bank-conflict-free strides).
template <bool IS_Q8>
kernel void poly_flash_64_mma(constant Args& a [[buffer(0)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kM = 32;
    constexpr int kQStride = 72;    // 64 + 8 half (16-byte aligned, bank-conflict-free)
    constexpr int kKvStride = 72;   // 64 + 8 half
    constexpr int kPhStride = 40;   // 32 + 8 half

    threadgroup half sq_h[kM][kQStride];                 // 4,608 B
    threadgroup uint4 skv_raw[(32 * kKvStride) / 8];     // 4,608 B -> skv[32][72] + o_tmp (4 warps x 256 floats)
    threadgroup uint4 sp_raw[(kM * 32 * 4) / 16];        // 4,096 B -> per-warp disjoint sp_f[8][32] / sp_h[8][40]
    threadgroup float s_m[kM];                           //   128 B
    threadgroup float s_l[kM];                           //   128 B
    threadgroup float s_alpha[kM];                       //   128 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup float* sp_f = reinterpret_cast<threadgroup float*>(sp_raw);

    const int per = a.heads / a.kv;
    const int n_gqa = (per + kM - 1) / kM;
    const int g_step = min(per, kM);
    const int qt = kM / g_step;
    const int kvh = int(tg.x) / n_gqa;
    const int gt = int(tg.x) % n_gqa;
    const int hp0 = gt * kM;
    const int nh_tile = min(kM, per - hp0);
    const int t0 = int(tg.y) * qt;
    const int n_tok = min(qt, a.rows - t0);
    const int active_rows = n_tok * nh_tile;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int i = int(tid); i < kM * 64; i += 128) {
        const int m = i >> 6;
        const int d = i & 63;
        if (m < active_rows) {
            const int dt = m / nh_tile;
            const int h_loc = hp0 + (m % nh_tile);
            sq_h[m][d] = half(q[(ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 64ul + ulong(d)]);
        } else {
            sq_h[m][d] = half(0.0h);
        }
    }
    if (tid < uint(kM)) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    const ulong f16_rs = ulong(a.kv) * 64ul;
    const ulong q8_cs = ulong(a.kv) * 64ul;
    const ulong q8_ss = ulong(a.kv) * 2ul;

    threadgroup float* sp_f_w = sp_f + warp * 256u;
    threadgroup half* sp_h_w = reinterpret_cast<threadgroup half*>(sp_f_w);
    threadgroup float* o_tmp = reinterpret_cast<threadgroup float*>(skv_raw) + warp * 256u;
    const uint row_base = tid >> 3u;  // 0..15 (16 rows per pass, 2 passes = 32 rows)
    const uint d8 = tid & 7u;         // 0..7  (8 elements per thread)

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const long first_tg = a.window > 0 ? max(0L, a.pos + long(t0) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t0 + n_tok) - 1L);

    for (long c0 = first_tg; c0 <= last_tg; c0 += 32L) {
        const int n_here = int(min(32L, last_tg - c0 + 1L));

        // Load 32 K rows into skv[32][72].
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const uint rel = r * 16u + row_base;
            const long cell = flash_key_cell(c0, int(rel), n_here, a.ring);
            threadgroup half* dst = skv + rel * uint(kKvStride);
            if (IS_Q8) flash_store_row_d_q8(flash_prefetch_row_d_q8<64>(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, d8), dst, d8);
            else       flash_store_row_d_f16(flash_prefetch_row_d_f16<64>(k_f16, f16_rs, cell, kvh, d8), dst, d8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: Q_warp (8x64) * K_chunk^T (64x32) -> sp_f_w (8x32), warp-independent.
        simdgroup_float8x8 S_acc[4];
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            S_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
#pragma clang loop unroll(full)
        for (int d = 0; d < 64; d += 8) {
            simdgroup_half8x8 mq;
            simdgroup_load(mq, &sq_h[warp * 8u][d], kQStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, skv + uint(j) * 8u * uint(kKvStride) + uint(d), kKvStride, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], mq, mk, S_acc[j]);
            }
        }
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(S_acc[j], sp_f_w + uint(j) * 8u, 32, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: FP32 online softmax (warp-local over 8 rows x 32 keys), then stage P in-place into sp_h_w.
        half w_reg[8];
        for (int r = 0; r < 8; ++r) {
            const int m = int(warp * 8u) + r;
            float w = 0.0f;
            float alpha = 1.0f;
            if (m < active_rows) {
                const int dt = m / nh_tile;
                const long own = a.pos + long(t0 + dt);
                const long lo_m = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
                const long hi_m = a.whole ? (a.pos + long(a.rows) - 1L) : own;
                const long k_pos = c0 + long(lane);
                const bool valid = (int(lane) < n_here) && (k_pos >= lo_m) && (k_pos <= hi_m);
                const float s_val = valid ? (sp_f_w[uint(r) * 32u + lane] * a.scale) : -INFINITY;
                const float m_chunk = simd_max(s_val);
                if (m_chunk != -INFINITY) {
                    const float m_old = s_m[m];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w = valid ? exp(s_val - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w);
                    if (lane == 0u) {
                        s_m[m] = m_new;
                        s_l[m] = fma(s_l[m], alpha, l_chunk);
                    }
                }
            }
            w_reg[r] = half(w);
            if (lane == 0u) s_alpha[m] = alpha;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) {
            sp_h_w[uint(r) * uint(kPhStride) + lane] = w_reg[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch 32 V rows before optional O_acc rescale (overlaps DRAM read with TGSM rescale).
        FlashRow256Q8 vq_buf[2];
        uint4 vf_buf[2];
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            const long cell = flash_key_cell(c0, int(r * 16u + row_base), n_here, a.ring);
            if (IS_Q8) vq_buf[r] = flash_prefetch_row_d_q8<64>(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, d8);
            else       vf_buf[r] = flash_prefetch_row_d_f16<64>(v_f16, f16_rs, cell, kvh, d8);
        }

        // Phase 3a: Rescale O_acc[0..7] via o_tmp (aliases skv, 2 passes x 4 tiles/warp).
        if (c0 > first_tg) {
            bool need_rescale = false;
            for (int r = 0; r < 8; ++r) {
                const int m = int(warp * 8u) + r;
                if (m < active_rows && s_alpha[m] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[warp * 8u + r0];
                const float a1 = s_alpha[warp * 8u + r1];
                for (int pass = 0; pass < 2; ++pass) {
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_store(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        o_tmp[j * 64u + lane] *= a0;
                        o_tmp[j * 64u + lane + 32u] *= a1;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_load(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 3b: Store prefetched V rows into skv[32][72] and run P (8x32) * V (32x64).
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            threadgroup half* dst = skv + (r * 16u + row_base) * uint(kKvStride);
            if (IS_Q8) flash_store_row_d_q8(vq_buf[r], dst, d8);
            else       flash_store_row_d_f16(vf_buf[r], dst, d8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k0 = 0; k0 < n_here; k0 += 8) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sp_h_w + k0, kPhStride, ulong2(0, 0), false);
            threadgroup half* sv = skv + uint(k0) * uint(kKvStride);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sv + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(O_acc[j], mp, mv, O_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 4: Final normalization O_acc[0..7] / s_l -> out (2 passes x 4 tiles/warp via o_tmp).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const int m0 = int(warp * 8u + r0);
    const int m1 = int(warp * 8u + r1);
    const float l0 = (m0 < active_rows) ? s_l[m0] : 0.0f;
    const float l1 = (m1 < active_rows) ? s_l[m1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    device float* out = static_cast<device float*>(a.p[3]);
    for (int pass = 0; pass < 2; ++pass) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_base = uint(pass) * 32u + c0_l;
        if (m0 < active_rows) {
            const int dt0 = m0 / nh_tile;
            const int h0 = hp0 + (m0 % nh_tile);
            device float* o_row0 = out + (ulong(t0 + dt0) * ulong(a.heads) + ulong(kvh * per + h0)) * 64ul;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                o_row0[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
            }
        }
        if (m1 < active_rows) {
            const int dt1 = m1 / nh_tile;
            const int h1 = hp0 + (m1 % nh_tile);
            device float* o_row1 = out + (ulong(t0 + dt1) * ulong(a.heads) + ulong(kvh * per + h1)) * 64ul;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                o_row1[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.p[10] && warp == 0u && int(lane) < active_rows) {
        const int m = int(lane);
        const int dt = m / nh_tile;
        const int h_loc = hp0 + (m % nh_tile);
        const float ls = s_l[m];
        device float* ml = static_cast<device float*>(a.p[10]) +
                           2ul * (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc));
        ml[0] = (ls > 0.0f) ? s_m[m] : -INFINITY;
        ml[1] = ls;
    }
}

template [[host_name("poly_flash_64_mma_0")]] kernel decltype(poly_flash_64_mma<false>) poly_flash_64_mma<false>;
template [[host_name("poly_flash_64_mma_1")]] kernel decltype(poly_flash_64_mma<true>) poly_flash_64_mma<true>;

// Pure Metal 3 simdgroup_matrix dense batch attention for dim == 128 (arbitrary per >= 1).
// 128 threads = 4 warps (2 Q-halves x 2 D-halves); 16 packed query rows/TG; KC = 64 keys/chunk.
// Grid = (kv * n_gqa, (rows + qt - 1) / qt, 1), where n_gqa = (per + 15) / 16, qt = 16 / min(per, 16).
// Total TG memory = 15,296 B (<= 16 KB -> 2 concurrent TGs/core, +8 half bank-conflict-free strides).
template <bool IS_Q8>
kernel void poly_flash_128_mma(constant Args& a [[buffer(0)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr int kM = 16;
    constexpr int kQStride = 136;   // 128 + 8 half (16-byte aligned, bank-conflict-free)
    constexpr int kKvStride = 136;  // 128 + 8 half
    constexpr int kPfStride = 64;   // 64 float
    constexpr int kPhStride = 72;   // 64 + 8 half

    threadgroup half sq_h[kM][kQStride];                 // 4,352 B
    threadgroup uint4 skv_raw[(16 * kKvStride) / 8];     // 4,352 B -> skv[16][136]
    threadgroup float sp_f[kM][kPfStride];               // 4,096 B -> sp_f[16][64] + o_tmp (4 warps x 256 floats)
    threadgroup uint4 sp_h_raw[(kM * kPhStride) / 8];    // 2,304 B -> sp_h[16][72] + sp_tmp (2 qh x 2 tiles x 64 floats = 1,024 B)
    threadgroup float s_m[kM];                           //    64 B
    threadgroup float s_l[kM];                           //    64 B
    threadgroup float s_alpha[kM];                       //    64 B

    threadgroup half* skv = reinterpret_cast<threadgroup half*>(skv_raw);
    threadgroup half* sp_h = reinterpret_cast<threadgroup half*>(sp_h_raw);
    threadgroup float* sp_tmp = reinterpret_cast<threadgroup float*>(sp_h_raw);

    const int per = a.heads / a.kv;
    const int n_gqa = (per + kM - 1) / kM;
    const int g_step = min(per, kM);
    const int qt = kM / g_step;
    const int kvh = int(tg.x) / n_gqa;
    const int gt = int(tg.x) % n_gqa;
    const int hp0 = gt * kM;
    const int nh_tile = min(kM, per - hp0);
    const int t0 = int(tg.y) * qt;
    const int n_tok = min(qt, a.rows - t0);
    const int active_rows = n_tok * nh_tile;
    const uint lane = tid & 31u;
    const uint warp = tid >> 5u;

    device const float* q = static_cast<device const float*>(a.p[0]);
    for (int m = 0; m < kM; ++m) {
        if (m < active_rows) {
            const int dt = m / nh_tile;
            const int h_loc = hp0 + (m % nh_tile);
            device const float* q_row = q + (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc)) * 128ul;
            sq_h[m][tid] = half(q_row[tid]);
        } else {
            sq_h[m][tid] = half(0.0h);
        }
    }
    if (tid < uint(kM)) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* k_f16 = static_cast<device const half*>(a.p[1]);
    device const half* v_f16 = static_cast<device const half*>(a.p[2]);
    device const char* k_codes = static_cast<device const char*>(a.p[5]);
    device const half* k_scales = static_cast<device const half*>(a.p[6]);
    device const char* v_codes = static_cast<device const char*>(a.p[7]);
    device const half* v_scales = static_cast<device const half*>(a.p[8]);
    const ulong f16_rs = ulong(a.kv) * 128ul;
    const ulong q8_cs = ulong(a.kv) * 128ul;
    const ulong q8_ss = ulong(a.kv) * 4ul;

    threadgroup float* o_tmp = &sp_f[0][0] + warp * 256u;
    const uint qh = warp >> 1u;       // 0..1 (rows qh*8 .. qh*8+7)
    const uint dh = warp & 1u;        // 0..1 (d = dh*64 .. dh*64+63)
    const uint row_base = tid >> 4u;  // 0..7  (8 rows per pass, 2 passes = 16 rows)
    const uint d8 = tid & 15u;        // 0..15 (8 elements per thread)

    simdgroup_float8x8 O_acc[8];
#pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const long first_tg = a.window > 0 ? max(0L, a.pos + long(t0) - long(a.window) + 1L) : 0L;
    const long last_tg = a.whole ? (a.pos + long(a.rows) - 1L) : (a.pos + long(t0 + n_tok) - 1L);

    for (long c0 = first_tg; c0 <= last_tg; c0 += 64L) {
        const int n_here = int(min(64L, last_tg - c0 + 1L));

        // Phase 1: Q (16x128) * K_chunk^T (128x64) -> sp_f (16x64), software-pipelined 16 K rows/step.
        {
            FlashRow256Q8 kq_buf[2];
            uint4 kf_buf[2];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const long cell = flash_key_cell(c0, int(r * 8u + row_base), n_here, a.ring);
                if (IS_Q8) kq_buf[r] = flash_prefetch_row_d_q8<128>(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, d8);
                else       kf_buf[r] = flash_prefetch_row_d_f16<128>(k_f16, f16_rs, cell, kvh, d8);
            }

            const int d_base = int(dh) * 64;
            for (int c_tile = 0; c_tile < n_here; c_tile += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    threadgroup half* dst = skv + (r * 8u + row_base) * uint(kKvStride);
                    if (IS_Q8) flash_store_row_d_q8(kq_buf[r], dst, d8);
                    else       flash_store_row_d_f16(kf_buf[r], dst, d8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (c_tile + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 2u; ++r) {
                        const long cell = flash_key_cell(c0, c_tile + 16 + int(r * 8u + row_base), n_here, a.ring);
                        if (IS_Q8) kq_buf[r] = flash_prefetch_row_d_q8<128>(k_codes, k_scales, q8_cs, q8_ss, cell, kvh, d8);
                        else       kf_buf[r] = flash_prefetch_row_d_f16<128>(k_f16, f16_rs, cell, kvh, d8);
                    }
                }

                simdgroup_float8x8 S_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 S_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                const bool has_hi = (c_tile + 8 < n_here);
#pragma clang loop unroll(full)
                for (int d = 0; d < 64; d += 8) {
                    simdgroup_half8x8 mq, mk0;
                    simdgroup_load(mq, &sq_h[qh * 8u][d_base + d], kQStride, ulong2(0, 0), false);
                    simdgroup_load(mk0, skv + uint(d_base + d), kKvStride, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S_acc0, mq, mk0, S_acc0);
                    if (has_hi) {
                        simdgroup_half8x8 mk1;
                        simdgroup_load(mk1, skv + 8u * uint(kKvStride) + uint(d_base + d), kKvStride, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(S_acc1, mq, mk1, S_acc1);
                    }
                }
                if (dh == 0u) {
                    simdgroup_store(S_acc0, &sp_f[qh * 8u][c_tile], kPfStride, ulong2(0, 0), false);
                    if (has_hi) {
                        simdgroup_store(S_acc1, &sp_f[qh * 8u][c_tile + 8], kPfStride, ulong2(0, 0), false);
                    }
                } else {
                    simdgroup_store(S_acc0, sp_tmp + qh * 128u, 8, ulong2(0, 0), false);
                    if (has_hi) {
                        simdgroup_store(S_acc1, sp_tmp + qh * 128u + 64u, 8, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint mc = tid & 15u;
                const uint mh0 = tid >> 4u;
                if (c_tile + int(mc) < n_here) {
                    const uint tile_off = (mc >> 3u) * 64u + mh0 * 8u + (mc & 7u);
                    sp_f[mh0][c_tile + int(mc)] += sp_tmp[tile_off];
                    sp_f[mh0 + 8u][c_tile + int(mc)] += sp_tmp[128u + tile_off];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Phase 2: FP32 online softmax. Each of 4 warps handles 4 packed query rows.
        for (int hh = 0; hh < 4; ++hh) {
            const int m = int(warp) + hh * 4;
            if (m < active_rows) {
                const int dt = m / nh_tile;
                const long own = a.pos + long(t0 + dt);
                const long lo_m = a.window > 0 ? max(0L, own - long(a.window) + 1L) : 0L;
                const long hi_m = a.whole ? (a.pos + long(a.rows) - 1L) : own;
                const long k0_pos = c0 + long(lane);
                const long k1_pos = k0_pos + 32L;
                const bool valid0 = (int(lane) < n_here) && (k0_pos >= lo_m) && (k0_pos <= hi_m);
                const bool valid1 = (int(lane) + 32 < n_here) && (k1_pos >= lo_m) && (k1_pos <= hi_m);
                const float s0 = valid0 ? (sp_f[m][lane] * a.scale) : -INFINITY;
                const float s1 = valid1 ? (sp_f[m][lane + 32u] * a.scale) : -INFINITY;
                const float m_chunk = simd_max(max(s0, s1));
                float alpha = 1.0f;
                float w0 = 0.0f;
                float w1 = 0.0f;
                if (m_chunk != -INFINITY) {
                    const float m_old = s_m[m];
                    const float m_new = max(m_old, m_chunk);
                    alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
                    w0 = valid0 ? exp(s0 - m_new) : 0.0f;
                    w1 = valid1 ? exp(s1 - m_new) : 0.0f;
                    const float l_chunk = simd_sum(w0 + w1);
                    if (lane == 0u) {
                        s_m[m] = m_new;
                        s_l[m] = fma(s_l[m], alpha, l_chunk);
                    }
                }
                sp_h[m * kPhStride + int(lane)] = half(w0);
                sp_h[m * kPhStride + int(lane) + 32] = half(w1);
                if (lane == 0u) s_alpha[m] = alpha;
            } else {
                sp_h[m * kPhStride + int(lane)] = half(0.0h);
                sp_h[m * kPhStride + int(lane) + 32] = half(0.0h);
                if (lane == 0u) s_alpha[m] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3a: Rescale O_acc[0..7] via o_tmp (aliases sp_f, 2 passes x 4 tiles/warp, warp-disjoint).
        if (c0 > first_tg) {
            bool need_rescale = false;
            for (int r = 0; r < 8; ++r) {
                const int m = int(qh * 8u) + r;
                if (m < active_rows && s_alpha[m] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                const uint r0 = lane >> 3u;
                const uint r1 = (lane + 32u) >> 3u;
                const float a0 = s_alpha[qh * 8u + r0];
                const float a1 = s_alpha[qh * 8u + r1];
                for (int pass = 0; pass < 2; ++pass) {
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_store(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        o_tmp[j * 64u + lane] *= a0;
                        o_tmp[j * 64u + lane + 32u] *= a1;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_load(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Phase 3b: Software-pipelined 16 V rows/step -> P (16x64) * V (64x128) -> O_acc[0..7].
        {
            FlashRow256Q8 vq_buf[2];
            uint4 vf_buf[2];
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 2u; ++r) {
                const long cell = flash_key_cell(c0, int(r * 8u + row_base), n_here, a.ring);
                if (IS_Q8) vq_buf[r] = flash_prefetch_row_d_q8<128>(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, d8);
                else       vf_buf[r] = flash_prefetch_row_d_f16<128>(v_f16, f16_rs, cell, kvh, d8);
            }

            const uint d_warp = dh * 64u;
            threadgroup half* sp_h_q = sp_h + (qh * 8u) * uint(kPhStride);
            for (int k0 = 0; k0 < n_here; k0 += 16) {
#pragma clang loop unroll(full)
                for (uint r = 0u; r < 2u; ++r) {
                    threadgroup half* dst = skv + (r * 8u + row_base) * uint(kKvStride);
                    if (IS_Q8) flash_store_row_d_q8(vq_buf[r], dst, d8);
                    else       flash_store_row_d_f16(vf_buf[r], dst, d8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (k0 + 16 < n_here) {
#pragma clang loop unroll(full)
                    for (uint r = 0u; r < 2u; ++r) {
                        const long cell = flash_key_cell(c0, k0 + 16 + int(r * 8u + row_base), n_here, a.ring);
                        if (IS_Q8) vq_buf[r] = flash_prefetch_row_d_q8<128>(v_codes, v_scales, q8_cs, q8_ss, cell, kvh, d8);
                        else       vf_buf[r] = flash_prefetch_row_d_f16<128>(v_f16, f16_rs, cell, kvh, d8);
                    }
                }

                simdgroup_half8x8 mp0;
                simdgroup_load(mp0, sp_h_q + k0, kPhStride, ulong2(0, 0), false);
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, skv + d_warp + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O_acc[j], mp0, mv, O_acc[j]);
                }
                if (k0 + 8 < n_here) {
                    simdgroup_half8x8 mp1;
                    simdgroup_load(mp1, sp_h_q + k0 + 8, kPhStride, ulong2(0, 0), false);
                    threadgroup half* sv1 = skv + 8u * uint(kKvStride) + d_warp;
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, sv1 + uint(j) * 8u, kKvStride, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(O_acc[j], mp1, mv, O_acc[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Phase 4: Final normalization O_acc[0..7] / s_l -> out (2 passes x 4 tiles/warp via o_tmp).
    const uint r0 = lane >> 3u;
    const uint c0_l = lane & 7u;
    const uint r1 = (lane + 32u) >> 3u;
    const int m0 = int(qh * 8u + r0);
    const int m1 = int(qh * 8u + r1);
    const float l0 = (m0 < active_rows) ? s_l[m0] : 0.0f;
    const float l1 = (m1 < active_rows) ? s_l[m1] : 0.0f;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    device float* out = static_cast<device float*>(a.p[3]);
    for (int pass = 0; pass < 2; ++pass) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(O_acc[pass * 4 + j], o_tmp + uint(j) * 64u, 8, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_base = dh * 64u + uint(pass) * 32u + c0_l;
        if (m0 < active_rows) {
            const int dt0 = m0 / nh_tile;
            const int h0 = hp0 + (m0 % nh_tile);
            device float* o_row0 = out + (ulong(t0 + dt0) * ulong(a.heads) + ulong(kvh * per + h0)) * 128ul;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                o_row0[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane] * inv_l0;
            }
        }
        if (m1 < active_rows) {
            const int dt1 = m1 / nh_tile;
            const int h1 = hp0 + (m1 % nh_tile);
            device float* o_row1 = out + (ulong(t0 + dt1) * ulong(a.heads) + ulong(kvh * per + h1)) * 128ul;
#pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                o_row1[ulong(d_base + j * 8u)] = o_tmp[j * 64u + lane + 32u] * inv_l1;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (a.p[10] && warp == 0u && int(lane) < active_rows) {
        const int m = int(lane);
        const int dt = m / nh_tile;
        const int h_loc = hp0 + (m % nh_tile);
        const float ls = s_l[m];
        device float* ml = static_cast<device float*>(a.p[10]) +
                           2ul * (ulong(t0 + dt) * ulong(a.heads) + ulong(kvh * per + h_loc));
        ml[0] = (ls > 0.0f) ? s_m[m] : -INFINITY;
        ml[1] = ls;
    }
}

template [[host_name("poly_flash_128_mma_0")]] kernel decltype(poly_flash_128_mma<false>) poly_flash_128_mma<false>;
template [[host_name("poly_flash_128_mma_1")]] kernel decltype(poly_flash_128_mma<true>) poly_flash_128_mma<true>;
