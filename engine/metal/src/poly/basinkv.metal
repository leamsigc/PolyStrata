// metal/src/poly/basinkv.metal - Native Metal kernels for BasinKV sparse KV offload & lookahead prefetch
// for strata-poly on Apple Silicon (UMA).
//
// Mirrors engine/src/poly/basinkv.cu with 100% algorithmic & invariant parity:
//   - Shrunk-Box Quest INT8 outward-rounded index (1-ULP IEEE-754 guard) + scorer
//   - Fused SphereIndex INT4 randomized WHT index + scorer (D in {64, 128, 192, 256, 320, 512})
//   - Per-token INT8 and WHT-INT4 host KV quantize / dequantize (UVA zero-copy + staged fallback)
//   - Fused 1-launch Radix Top-K + Bitonic Sort + 1-hop successor co-fetch + LRS evict + rebind
//     (fits in <= 26 KiB threadgroup memory, well under Metal's 32 KiB per-threadgroup limit)
//   - Metal-graph-capturable single-token decode append + boundary flush/rotate/seal/zero/rebind
#include <metal_stdlib>
using namespace metal;

constant int   kMaxSparseSlots   = 2048;
constant int   kMaxTransferCap   = 64;
constant int   kInvalidSlot      = (-2147483647 - 1);
// Exact IEEE-754 float for (1.0 + 2^-20) / 127.0 = 0x1.020418p-7f (0x3c01020c)
constant float kQuestScaleFactor = 0.007874023169279099f;

// Mirrors BasinArgs in metal/src/poly/basinkv.cpp (256 bytes, inline in runtime Op::args).
struct BasinArgs {
    device void* p[20];
    long  i64[3];
    int   n[16];
    float f[2];
};

// ---- 32-lane SIMD-group primitives ----

inline float warp_sum_f32(float v) {
    for (ushort off = 16; off > 0; off >>= 1) v += simd_shuffle_down(v, off);
    return v;
}

inline float warp_max_all_f32(float v) {
    for (ushort off = 16; off > 0; off >>= 1) {
        float o = simd_shuffle_xor(v, off);
        if (isnan(o) || o > v) v = o;
    }
    return v;
}

inline uint b_ballot_32(bool pred) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}

inline long simd_shuffle_down_i64(long v, ushort delta) {
    ulong u = as_type<ulong>(v);
    uint lo = simd_shuffle_down(uint(u & 0xfffffffful), delta);
    uint hi = simd_shuffle_down(uint(u >> 32), delta);
    return as_type<long>((ulong(hi) << 32) | ulong(lo));
}

inline void atomic_add_u64(device uint* ctr_u32, uint val) {
    device atomic_uint* lo = reinterpret_cast<device atomic_uint*>(ctr_u32);
    device atomic_uint* hi = reinterpret_cast<device atomic_uint*>(ctr_u32 + 1);
    uint old_lo = atomic_fetch_add_explicit(lo, val, memory_order_relaxed);
    if (old_lo + val < old_lo) {
        atomic_fetch_add_explicit(hi, 1u, memory_order_relaxed);
    }
}

template <typename T>
inline float to_f32(T x);
template <> inline float to_f32<half>(half x)   { return float(x); }
template <> inline float to_f32<float>(float x) { return x; }

template <typename T>
inline float2 load_pair_f32(device const T* p) {
    return float2(to_f32(p[0]), to_f32(p[1]));
}

// Cross-tile WHT butterflies (specialized per D_CONST so C++14/MSL sees zero OOB array accesses)
template <int D_CONST>
inline void warp_wht_cross_tiles(thread float* v) { (void) v; }

template <>
inline void warp_wht_cross_tiles<128>(thread float* v) {
    for (int r = 0; r < 2; ++r) {
        float a = v[r], b = v[2 + r];
        v[r] = a + b;
        v[2 + r] = a - b;
    }
}

template <>
inline void warp_wht_cross_tiles<256>(thread float* v) {
    for (int r = 0; r < 2; ++r) {
        float a0 = v[r], b0 = v[2 + r];
        v[r] = a0 + b0; v[2 + r] = a0 - b0;
        float a1 = v[4 + r], b1 = v[6 + r];
        v[4 + r] = a1 + b1; v[6 + r] = a1 - b1;
    }
    for (int r = 0; r < 4; ++r) {
        float a = v[r], b = v[4 + r];
        v[r] = a + b; v[4 + r] = a - b;
    }
}

template <>
inline void warp_wht_cross_tiles<512>(thread float* v) {
    for (int base = 0; base < 16; base += 4) {
        for (int r = 0; r < 2; ++r) {
            float a = v[base + r], b = v[base + 2 + r];
            v[base + r] = a + b; v[base + 2 + r] = a - b;
        }
    }
    for (int base = 0; base < 16; base += 8) {
        for (int r = 0; r < 4; ++r) {
            float a = v[base + r], b = v[base + 4 + r];
            v[base + r] = a + b; v[base + 4 + r] = a - b;
        }
    }
    for (int r = 0; r < 8; ++r) {
        float a = v[r], b = v[8 + r];
        v[r] = a + b; v[8 + r] = a - b;
    }
}

// ---- In-register orthonormal Walsh-Hadamard Transform across a 32-lane SIMD group ----
// Full-D orthonormal WHT for power-of-2 D in {64, 128, 256, 512};
// 64-element block-diagonal orthonormal WHT for D in {192, 320}.
template <int D_CONST>
inline void warp_wht_inplace(thread float* v, uint lane) {
    constexpr int C = D_CONST / 64;
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c], b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }
    for (ushort mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & uint(mask)) != 0u;
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float o = simd_shuffle_xor(x, mask);
            v[i] = hi ? (o - x) : (x + o);
        }
    }
    warp_wht_cross_tiles<D_CONST>(v);
    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
    for (int i = 0; i < 2 * C; ++i) v[i] *= inv_sqrt;
}

inline void unpack_u32_to_8f(uint w, thread float* dst) {
    dst[0] = float(int((w      ) & 0xFu) - 8);
    dst[1] = float(int((w >>  4) & 0xFu) - 8);
    dst[2] = float(int((w >>  8) & 0xFu) - 8);
    dst[3] = float(int((w >> 12) & 0xFu) - 8);
    dst[4] = float(int((w >> 16) & 0xFu) - 8);
    dst[5] = float(int((w >> 20) & 0xFu) - 8);
    dst[6] = float(int((w >> 24) & 0xFu) - 8);
    dst[7] = float(int((w >> 28) & 0xFu) - 8);
}

// ---- Per-token INT8 and WHT-INT4 quantize / dequantize (1 SIMD group per token) ----

template <typename IN_T>
inline void quantize_token_int8_warp(
    device const IN_T* tk, device const IN_T* tv,
    device char* dtk, device char* dtv,
    device float* out_sk, device float* out_sv,
    int D, uint lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int d = int(lane); d < D; d += 32) {
        float fk = fabs(to_f32(tk[d]));
        float fv = fabs(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmax(mk / 127.0f, 1e-7f);
    float sv = fmax(mv / 127.0f, 1e-7f);
    float inv_sk = 1.0f / sk;
    float inv_sv = 1.0f / sv;
    if (lane == 0u) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 && ((ulong(dtk) | ulong(dtv)) & 3ul) == 0ul) {
        int vecs = D >> 2;
        device uint* dk4 = reinterpret_cast<device uint*>(dtk);
        device uint* dv4 = reinterpret_cast<device uint*>(dtv);
        for (int v = int(lane); v < vecs; v += 32) {
            int base = v << 2;
            uint pk = 0u, pv = 0u;
            for (int i = 0; i < 4; ++i) {
                char ck = char(int(fmin(fmax(rint(to_f32(tk[base + i]) * inv_sk), -127.0f), 127.0f)));
                char cv = char(int(fmin(fmax(rint(to_f32(tv[base + i]) * inv_sv), -127.0f), 127.0f)));
                pk |= uint(uchar(ck)) << uint(i * 8);
                pv |= uint(uchar(cv)) << uint(i * 8);
            }
            dk4[v] = pk;
            dv4[v] = pv;
        }
    } else {
        for (int d = int(lane); d < D; d += 32) {
            dtk[d] = char(int(fmin(fmax(rint(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f)));
            dtv[d] = char(int(fmin(fmax(rint(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f)));
        }
    }
}

template <typename IN_T, int D_CONST>
inline void quantize_vec_wht4_warp(
    device const IN_T* src, device const float* signs,
    device uchar* dst_packed, device float* out_scale, uint lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * int(lane);
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabs(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmax(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0u) *out_scale = scale;
    for (int c = 0; c < C; ++c) {
        int q0 = int(fmin(fmax(rint(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = int(fmin(fmax(rint(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + int(lane)] = uchar(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <int D_CONST>
inline void dequantize_vec_wht4_to_f16_warp(
    device const uchar* src_packed, float scale, device const float* signs,
    device half* dst, uint lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    for (int c = 0; c < C; ++c) {
        uchar b = src_packed[c * 32 + int(lane)];
        v[2 * c]     = float(int(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = float(int((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * int(lane);
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = half(v[2 * c] * s.x);
        dst[d0 + 1] = half(v[2 * c + 1] * s.y);
    }
}

// ---- Strict outward-rounding Quest INT8 sealer (warp 0 min, warp 1 max) ----

inline void seal_quest_int8_head_dev(
    device const float* k_min_f32, device const float* k_max_f32,
    device char* dst_min, device char* dst_max,
    device float* dst_smin, device float* dst_smax,
    int D, uint warp_id, uint lane
) {
    if (warp_id == 0u) {
        float mx = 0.0f;
        for (int d = int(lane); d < D; d += 32) {
            float a = fabs(k_min_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmax(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0u) *dst_smin = scale;
        for (int d = int(lane); d < D; d += 32) {
            float x = k_min_f32[d];
            float q = fmin(fmax(floor(x / scale), -127.0f), 127.0f);
            if (q * scale > x && q > -127.0f) q -= 1.0f;
            dst_min[d] = char(int(q));
        }
    } else if (warp_id == 1u) {
        float mx = 0.0f;
        for (int d = int(lane); d < D; d += 32) {
            float a = fabs(k_max_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmax(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0u) *dst_smax = scale;
        for (int d = int(lane); d < D; d += 32) {
            float x = k_max_f32[d];
            float q = fmin(fmax(ceil(x / scale), -127.0f), 127.0f);
            if (q * scale < x && q < 127.0f) q += 1.0f;
            dst_max[d] = char(int(q));
        }
    }
}

inline void seal_quest_int8_head_tg(
    threadgroup const float* k_min_f32, threadgroup const float* k_max_f32,
    device char* dst_min, device char* dst_max,
    device float* dst_smin, device float* dst_smax,
    int D, uint warp_id, uint lane
) {
    if (warp_id == 0u) {
        float mx = 0.0f;
        for (int d = int(lane); d < D; d += 32) {
            float a = fabs(k_min_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmax(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0u) *dst_smin = scale;
        for (int d = int(lane); d < D; d += 32) {
            float x = k_min_f32[d];
            float q = fmin(fmax(floor(x / scale), -127.0f), 127.0f);
            if (q * scale > x && q > -127.0f) q -= 1.0f;
            dst_min[d] = char(int(q));
        }
    } else if (warp_id == 1u) {
        float mx = 0.0f;
        for (int d = int(lane); d < D; d += 32) {
            float a = fabs(k_max_f32[d]);
            if (a > mx) mx = a;
        }
        mx = warp_max_all_f32(mx);
        float scale = fmax(mx * kQuestScaleFactor, 1e-30f);
        if (lane == 0u) *dst_smax = scale;
        for (int d = int(lane); d < D; d += 32) {
            float x = k_max_f32[d];
            float q = fmin(fmax(ceil(x / scale), -127.0f), 127.0f);
            if (q * scale < x && q < 127.0f) q += 1.0f;
            dst_max[d] = char(int(q));
        }
    }
}

// ---- Warp-level SphereIndex INT4 WHT sealer ----

template <typename T, int D_CONST>
inline void seal_sphere_block_warp(
    device const T* k_blk, long tok_stride,
    device const float* signs, int B, int rope_dim,
    device uchar* dst_packed, device float* dst_scale, device half* dst_radii,
    uint lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int t = 0; t < B; ++t) {
        device const T* row = k_blk + long(t) * tok_stride;
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * int(lane);
            float2 p = load_pair_f32<T>(row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / float(B);
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int t = 0; t < B; ++t) {
            device const T* row = k_blk + long(t) * tok_stride;
            float sr = 0.0f, sn = 0.0f;
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * int(lane);
                float2 p = load_pair_f32<T>(row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fma(df0, df0, sr);
                else sn = fma(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fma(df1, df1, sr);
                else sn = fma(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0u) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0u) {
        dst_radii[0] = half(fmin(fmax(sqrt(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = half(fmin(fmax(sqrt(max_sq_nope), 0.0f), 65504.0f));
    }

    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * int(lane);
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabs(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmax(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0u) *dst_scale = scale;
    for (int c = 0; c < C; ++c) {
        int q0 = int(fmin(fmax(rint(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = int(fmin(fmax(rint(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + int(lane)] = uchar(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

// ---- Bijection-preserving page table rebind (single KV head) ----

inline void rebind_slot(
    device int* g2c, device int* c2g,
    int W, int M, int slot, int new_blk
) {
    if (slot < 0 || slot >= W) return;
    int old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) c2g[old_cpu] = -1;
    if (new_blk >= 0 && new_blk < M) {
        int prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) g2c[prev_slot] = -1;
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

inline int canonical_ring_slot(int blk, int lstart, int local_blocks) {
    const int cap = local_blocks - 1;
    if (cap <= 0) return -1;
    int off = (blk - lstart) % cap;
    if (off < 0) off += cap;
    return lstart + off;
}

// ---- Tiny stream-ordered scalar / q-staging / copy / zero kernels ----

// Cold-tier block index. Static layout [H_kv, M] when the args carry no block table (p[19] == nullptr,
// the default path). Paged layout: block-major [P, H_kv] through block_table[blk] (n[15] = P);
// -1 when the logical block is not mapped.
inline long bkv_cold_idx(constant BasinArgs& a, int h, int blk, int H_kv, int M) {
    device const int* bt = static_cast<device const int*>(a.p[19]);
    if (bt == nullptr) return long(h) * long(M) + long(blk);
    const int phys = bt[blk];
    if (phys < 0 || phys >= a.n[15]) return -1L;
    return long(phys) * long(H_kv) + long(h);
}

kernel void bkv_set_scalars(constant BasinArgs& a [[buffer(0)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid == 0u) {
        if (a.p[0]) *static_cast<device int*>(a.p[0])  = a.n[0];
        if (a.p[1]) *static_cast<device long*>(a.p[1]) = a.i64[0];
        if (a.p[2]) *static_cast<device long*>(a.p[2]) = a.i64[1];
    }
}

kernel void bkv_stage_q_inc_step(constant BasinArgs& a [[buffer(0)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint nt  [[threads_per_threadgroup]]) {
    device float* dst_q = static_cast<device float*>(a.p[0]);
    device const float* src_q = static_cast<device const float*>(a.p[1]);
    device long* d_step = static_cast<device long*>(a.p[2]);
    const int n_elems = a.n[0];
    for (int i = int(tid); i < n_elems; i += int(nt)) dst_q[i] = src_q[i];
    if (tid == 0u && d_step) *d_step = (*d_step) + 1L;
}

kernel void bkv_fill_i32(constant BasinArgs& a [[buffer(0)]],
                         uint gid [[thread_position_in_grid]]) {
    const long i = long(gid);
    if (i < a.i64[0]) static_cast<device int*>(a.p[0])[i] = a.n[0];
}

kernel void bkv_copy_f32_to_f16_rows(constant BasinArgs& a [[buffer(0)]],
                                     uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid);
    if (idx >= a.i64[2]) return;
    const long row_elems = long(a.n[0]);
    const long src_i = a.i64[0] * row_elems + idx;
    const long dst_i = a.i64[1] * row_elems + idx;
    device const float* k_in = static_cast<device const float*>(a.p[0]);
    device const float* v_in = static_cast<device const float*>(a.p[1]);
    device half* hot_k = static_cast<device half*>(a.p[2]);
    device half* hot_v = static_cast<device half*>(a.p[3]);
    hot_k[dst_i] = half(k_in[src_i]);
    hot_v[dst_i] = half(v_in[src_i]);
}

kernel void bkv_recompute_tail_extrema(constant BasinArgs& a [[buffer(0)]],
                                       uint gid [[thread_position_in_grid]]) {
    const int H_kv = a.n[0];
    const int B    = a.n[1];
    const int D    = a.n[2];
    const int slot = a.n[3];
    const int valid_toks = a.n[4];
    const long total = long(H_kv) * long(D);
    const long idx = long(gid);
    if (idx >= total) return;

    device const half* hot_k = static_cast<device const half*>(a.p[0]);
    device float* tail_k_min = static_cast<device float*>(a.p[1]);
    device float* tail_k_max = static_cast<device float*>(a.p[2]);
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int h = int(idx / long(D));
    const int d = int(idx - long(h) * long(D));
    const long tok_stride = long(H_kv) * long(D);
    const long base = long(slot) * long(B) * tok_stride + long(h) * long(D) + long(d);
    float mn = float(hot_k[base]);
    float mx = mn;
    for (int t = 1; t < valid_toks; ++t) {
        float f = float(hot_k[base + long(t) * tok_stride]);
        mn = fmin(mn, f);
        mx = fmax(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

kernel void bkv_zero_f16_rows(constant BasinArgs& a [[buffer(0)]],
                              uint gid [[thread_position_in_grid]]) {
    const long idx = long(gid);
    if (idx >= a.i64[1]) return;
    const long dst_i = a.i64[0] * long(a.n[0]) + idx;
    static_cast<device half*>(a.p[0])[dst_i] = half(0.0f);
    static_cast<device half*>(a.p[1])[dst_i] = half(0.0f);
}

kernel void bkv_f16_to_f32(constant BasinArgs& a [[buffer(0)]],
                           uint gid [[thread_position_in_grid]]) {
    const long i = long(gid);
    if (i < a.i64[0]) {
        static_cast<device float*>(a.p[1])[i] = float(static_cast<device const half*>(a.p[0])[i]);
    }
}

// QSA index-block scores -> this pool's block scores, broadcast over the KV heads. The QSA indexer already
// sums its query heads into one scalar per idx_block tokens, so a block only needs the max of the `ratio`
// index blocks that tile it (16 / 4 = 4 for Qwen4).
kernel void bkv_qsa_to_basin_blocks(constant BasinArgs& a [[buffer(0)]],
                                    uint gid [[thread_position_in_grid]]) {
    const int b = int(gid);
    const int n_out_blocks = a.n[0];
    if (b >= n_out_blocks) return;
    const int n_qsa_blocks = a.n[1];
    const int out_stride   = a.n[2];
    const int ratio        = a.n[3];
    const int n_kv         = a.n[4];
    device const float* qsa = static_cast<device const float*>(a.p[0]);
    device float* out       = static_cast<device float*>(a.p[1]);
    const long lo = long(b) * long(ratio);
    long hi = lo + long(ratio);
    if (hi > long(n_qsa_blocks)) hi = long(n_qsa_blocks);
    float m = -INFINITY;
    for (long i = lo; i < hi; ++i) {
        const float v = qsa[i];
        if (v > m) m = v;
    }
    for (int h = 0; h < n_kv; ++h) out[long(h) * long(out_stride) + long(b)] = m;
}

// ---- 1. Shrunk-Box Quest INT8 Scorer (Fast Path D in {128, 256} + General Fallback) ----

template <int D_CONST>
inline void quest_load_fast(device const char* kmn, device const char* kmx,
                            float s_min, float s_max, uint lane,
                            thread float* fn, thread float* fx);

template <>
inline void quest_load_fast<128>(device const char* kmn, device const char* kmx,
                                 float s_min, float s_max, uint lane,
                                 thread float* fn, thread float* fx) {
    uint vn = reinterpret_cast<device const uint*>(kmn)[lane];
    uint vx = reinterpret_cast<device const uint*>(kmx)[lane];
    for (int k = 0; k < 4; ++k) {
        fn[k] = float(char((vn >> uint(k * 8)) & 0xffu)) * s_min;
        fx[k] = float(char((vx >> uint(k * 8)) & 0xffu)) * s_max;
    }
}

template <>
inline void quest_load_fast<256>(device const char* kmn, device const char* kmx,
                                 float s_min, float s_max, uint lane,
                                 thread float* fn, thread float* fx) {
    uint2 vn = reinterpret_cast<device const uint2*>(kmn)[lane];
    uint2 vx = reinterpret_cast<device const uint2*>(kmx)[lane];
    for (int k = 0; k < 4; ++k) {
        fn[k]     = float(char((vn.x >> uint(k * 8)) & 0xffu)) * s_min;
        fx[k]     = float(char((vx.x >> uint(k * 8)) & 0xffu)) * s_max;
        fn[k + 4] = float(char((vn.y >> uint(k * 8)) & 0xffu)) * s_min;
        fx[k + 4] = float(char((vx.y >> uint(k * 8)) & 0xffu)) * s_max;
    }
}

template <int D_CONST>
kernel void bkv_quest_score_fast_t(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kKW = D_CONST / 32;
    constexpr int kSmemHalf = 2048;

    threadgroup float smem_q_hi[kSmemHalf];
    threadgroup float smem_q_lo[kSmemHalf];

    const int H_q = a.n[0], H_kv = a.n[1], M = a.n[2], B = a.n[3], local_blocks = a.n[4];
    int elig_start = a.n[6], elig_end = a.n[7];
    const int reduce_mode = a.n[8];
    const int seq_len_back = a.n[9], resident_tokens = a.n[10];
    const float alpha = a.f[0];

    const int h = int(group.y);
    const int tile_start = int(group.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    device float* out_row = static_cast<device float*>(a.p[5]) + long(h) * long(M);
    device const int* d_seq_len_ptr = static_cast<device const int*>(a.p[6]);
    if (d_seq_len_ptr != nullptr) {
        int sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int b = tile_start + int(tid); b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    const int G = H_q / H_kv;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    device const float* q_base = static_cast<device const float*>(a.p[0]) + long(h) * long(G) * long(D_CONST);

    const int q_elems = G * D_CONST;
    for (int idx = int(tid); idx < q_elems; idx += 256) {
        int g = idx / D_CONST;
        int d = idx - g * D_CONST;
        int l = d / kKW;
        int k = d - l * kKW;
        float qf = q_base[idx];
        float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
        float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
        int sidx = (g * kKW + k) * 32 + l;
        smem_q_hi[sidx] = c_hi * qp + c_lo * qn;
        smem_q_lo[sidx] = c_hi * qn + c_lo * qp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    device const char* kmin_base = static_cast<device const char*>(a.p[1]) + long(h) * long(M) * long(D_CONST);
    device const char* kmax_base = static_cast<device const char*>(a.p[2]) + long(h) * long(M) * long(D_CONST);
    device const float* smin_base = static_cast<device const float*>(a.p[3]) + long(h) * long(M);
    device const float* smax_base = static_cast<device const float*>(a.p[4]) + long(h) * long(M);
    const float inv_g = 1.0f / float(G);

    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int b = tile_start + it * kWarps + int(warp_id);
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0u) out_row[b] = -INFINITY;
            continue;
        }
        device const char* kmn = kmin_base + long(b) * long(D_CONST);
        device const char* kmx = kmax_base + long(b) * long(D_CONST);
        float s_min = smin_base[b], s_max = smax_base[b];
        float fn[kKW], fx[kKW];
        quest_load_fast<D_CONST>(kmn, kmx, s_min, s_max, lane, fn, fx);
        float best = (reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int g = 0; g < G; ++g) {
            float acc = 0.0f;
            int base_s = g * kKW * 32 + int(lane);
            for (int k = 0; k < kKW; ++k) {
                acc = fma(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fma(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0u) {
                if (reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0u) out_row[b] = (reduce_mode == 0) ? best : (best * inv_g);
    }
}

template [[host_name("bkv_quest_score_128")]] kernel decltype(bkv_quest_score_fast_t<128>) bkv_quest_score_fast_t<128>;
template [[host_name("bkv_quest_score_256")]] kernel decltype(bkv_quest_score_fast_t<256>) bkv_quest_score_fast_t<256>;

kernel void bkv_quest_score_general(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int kWarps = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta = kWarps * kBlocksPerWarp;
    constexpr int kSmemHalf = 2048;

    threadgroup float smem_q_hi[kSmemHalf];
    threadgroup float smem_q_lo[kSmemHalf];

    const int H_q = a.n[0], H_kv = a.n[1], M = a.n[2], B = a.n[3], local_blocks = a.n[4], D = a.n[5];
    int elig_start = a.n[6], elig_end = a.n[7];
    const int reduce_mode = a.n[8];
    const int seq_len_back = a.n[9], resident_tokens = a.n[10];
    const float alpha = a.f[0];

    const int h = int(group.y);
    const int tile_start = int(group.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    device float* out_row = static_cast<device float*>(a.p[5]) + long(h) * long(M);
    device const int* d_seq_len_ptr = static_cast<device const int*>(a.p[6]);
    if (d_seq_len_ptr != nullptr) {
        int sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int b = tile_start + int(tid); b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    const int G = H_q / H_kv;
    int g_chunk = kSmemHalf / D;
    if (g_chunk > 8) g_chunk = 8;
    if (g_chunk < 1) g_chunk = 1;
    const float c_hi = 0.5f * (1.0f + alpha);
    const float c_lo = 0.5f * (1.0f - alpha);
    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;

    device const char* kmin_base = static_cast<device const char*>(a.p[1]) + long(h) * long(M) * long(D);
    device const char* kmax_base = static_cast<device const char*>(a.p[2]) + long(h) * long(M) * long(D);
    device const float* smin_base = static_cast<device const float*>(a.p[3]) + long(h) * long(M);
    device const float* smax_base = static_cast<device const float*>(a.p[4]) + long(h) * long(M);
    device const float* q_base    = static_cast<device const float*>(a.p[0]) + long(h) * long(G) * long(D);

    float out_val[kBlocksPerWarp];
    for (int it = 0; it < kBlocksPerWarp; ++it) out_val[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int g0 = 0; g0 < G; g0 += g_chunk) {
        int gc = G - g0;
        if (gc > g_chunk) gc = g_chunk;
        int q_elems = gc * D;
        for (int idx = int(tid); idx < q_elems; idx += 256) {
            float qf = q_base[long(g0) * long(D) + long(idx)];
            float qp = isnan(qf) ? qf : (qf > 0.0f ? qf : 0.0f);
            float qn = isnan(qf) ? qf : (qf < 0.0f ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int b = tile_start + it * kWarps + int(warp_id);
            if (b >= elig_start && b < elig_end) {
                device const char* kmn = kmin_base + long(b) * long(D);
                device const char* kmx = kmax_base + long(b) * long(D);
                float s_min = smin_base[b], s_max = smax_base[b];
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (int d = int(lane); d < D; d += 32) {
                    float fn = float(kmn[d]) * s_min;
                    float fx = float(kmx[d]) * s_max;
                    for (int g = 0; g < 8; ++g) {
                        if (g < gc) {
                            float av = acc[g];
                            av = fma(smem_q_hi[g * D + d], fx, av);
                            av = fma(smem_q_lo[g * D + d], fn, av);
                            acc[g] = av;
                        }
                    }
                }
                for (int g = 0; g < 8; ++g) {
                    if (g < gc) {
                        float val = warp_sum_f32(acc[g]);
                        if (lane == 0u) {
                            if (reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) out_val[it] = val;
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk < G) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        const float inv_g = 1.0f / float(G);
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int b = tile_start + it * kWarps + int(warp_id);
            if (b < tile_end) {
                out_row[b] = (b < elig_start || b >= elig_end)
                    ? -INFINITY
                    : ((reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g));
            }
        }
    }
}

// ---- 1b. Fused SphereIndex INT4 WHT Scorer ----

template <int D_CONST>
inline void sphere_unpack_block(device const uchar* p_blk, int gl, thread float* kv) {
    constexpr int C = D_CONST / 64;
    device const uint* p_u32 = reinterpret_cast<device const uint*>(p_blk);
    for (int u = 0; u < C; ++u) {
        unpack_u32_to_8f(p_u32[u * 8 + gl], kv + u * 8);
    }
}

template <>
inline void sphere_unpack_block<64>(device const uchar* p_blk, int gl, thread float* kv) {
    uint2 raw = reinterpret_cast<device const uint2*>(p_blk)[gl];
    unpack_u32_to_8f(raw.x, kv + 0);
    unpack_u32_to_8f(raw.y, kv + 8);
}

inline void sphere_unpack_u4(device const uchar* p_blk, int gl, thread float* kv) {
    uint4 raw = reinterpret_cast<device const uint4*>(p_blk)[gl];
    unpack_u32_to_8f(raw.x, kv + 0);
    unpack_u32_to_8f(raw.y, kv + 8);
    unpack_u32_to_8f(raw.z, kv + 16);
    unpack_u32_to_8f(raw.w, kv + 24);
}

template <>
inline void sphere_unpack_block<128>(device const uchar* p_blk, int gl, thread float* kv) {
    sphere_unpack_u4(p_blk, gl, kv);
}
template <>
inline void sphere_unpack_block<256>(device const uchar* p_blk, int gl, thread float* kv) {
    sphere_unpack_u4(p_blk, gl, kv);
}
template <>
inline void sphere_unpack_block<512>(device const uchar* p_blk, int gl, thread float* kv) {
    sphere_unpack_u4(p_blk, gl, kv);
}

template <int D_CONST>
kernel void bkv_sphere_score_t(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * (32 / SUBWARP);
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;
    constexpr int ELEMS = D_CONST / SUBWARP;
    constexpr int Q_TILE = (D_CONST <= 128) ? 32 : (D_CONST <= 256 ? 16 : (D_CONST == 320 ? 12 : 8));

    threadgroup float smem_q[Q_TILE * D_CONST];
    threadgroup float smem_qn_rope[Q_TILE];
    threadgroup float smem_qn_nope[Q_TILE];

    const int H_q = a.n[0], H_kv = a.n[1], M = a.n[2], B = a.n[3], local_blocks = a.n[4], rope_dim = a.n[5];
    int elig_start = a.n[6], elig_end = a.n[7];
    const int reduce_mode = a.n[8];
    const int seq_len_back = a.n[9], resident_tokens = a.n[10];
    const float beta = a.f[0];

    const int tile_start = int(group.x) * BLOCKS_PER_CTA;
    const int h_kv = int(group.y);
    if (h_kv >= H_kv || tile_start >= M) return;
    int tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    device float* out_row = static_cast<device float*>(a.p[5]) + long(h_kv) * long(M);
    device const int* d_seq_len_ptr = static_cast<device const int*>(a.p[6]);
    if (d_seq_len_ptr != nullptr) {
        int sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= resident_tokens) {
            elig_end = 0;
        } else {
            int nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int b = tile_start + int(tid); b < tile_end; b += 256) out_row[b] = -INFINITY;
        return;
    }

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    const int subwarp_id = int(tid) / SUBWARP;
    const int gl = int(tid) & (SUBWARP - 1);

    const int G = H_q / H_kv;
    const float inv_g = 1.0f / float(G);
    const bool use_beta = (beta != 0.0f);

    device const float* q_all = static_cast<device const float*>(a.p[0]);
    device const uchar* packed_base = static_cast<device const uchar*>(a.p[1]) + (long(h_kv) * long(M)) * long(D_CONST / 2);
    device const float* scale_base  = static_cast<device const float*>(a.p[2]) + long(h_kv) * long(M);
    device const half*  radii_base  = static_cast<device const half*>(a.p[3])  + (long(h_kv) * long(M)) * 2L;
    device const float* signs       = static_cast<device const float*>(a.p[4]);

    float best[ITERS];
    for (int it = 0; it < ITERS; ++it) best[it] = (reduce_mode == 0) ? -INFINITY : 0.0f;

    for (int q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        for (int ql = int(warp_id); ql < q_n; ql += NUM_WARPS) {
            int g = q0 + ql;
            device const float* q_vec = q_all + long(h_kv * G + g) * long(D_CONST);
            float v[2 * C];
            float sq_r = 0.0f, sq_n = 0.0f;
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * int(lane);
                float2 pq = load_pair_f32<float>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) sq_r = fma(pq.x, pq.x, sq_r);
                    else sq_n = fma(pq.x, pq.x, sq_n);
                    if (d0 + 1 < rope_dim) sq_r = fma(pq.y, pq.y, sq_r);
                    else sq_n = fma(pq.y, pq.y, sq_n);
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }
            if (use_beta) {
                sq_r = warp_sum_f32(sq_r);
                sq_n = warp_sum_f32(sq_n);
                if (lane == 0u) {
                    smem_qn_rope[ql] = sqrt(sq_r);
                    smem_qn_nope[ql] = sqrt(sq_n);
                }
            }
            warp_wht_inplace<D_CONST>(v, lane);
            threadgroup float* sq_dst = smem_q + ql * D_CONST;
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * int(lane);
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl, dst_k;
                    if (D_CONST == 64) {
                        dst_gl = d >> 4; dst_k = d & 15;
                    } else if (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5; dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7; dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int it = 0; it < ITERS; ++it) {
            int b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) out_row[b] = -INFINITY;
                continue;
            }
            device const uchar* p_blk = packed_base + long(b) * long(D_CONST / 2);
            float kv[ELEMS];
            sphere_unpack_block<D_CONST>(p_blk, gl, kv);
            float sc = 0.0f, rr = 0.0f, rn = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    device const half* rp = radii_base + long(b) * 2L;
                    rr = float(rp[0]);
                    rn = float(rp[1]);
                }
            }
            float cur = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                threadgroup const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
                for (int k = 0; k < ELEMS; ++k) acc = fma(sq_ptr[k * SUBWARP], kv[k], acc);
                for (ushort off = SUBWARP >> 1; off > 0; off >>= 1)
                    acc += simd_shuffle_xor(acc, off);
                if (gl == 0) {
                    float s = acc * sc;
                    if (use_beta) s = fma(beta, fma(smem_qn_rope[ql], rr, smem_qn_nope[ql] * rn), s);
                    if (reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(s) || s > cur) cur = s;
                    } else {
                        cur += s;
                    }
                }
            }
            best[it] = cur;
        }
        if (q0 + Q_TILE < G) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int it = 0; it < ITERS; ++it) {
        int b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0)
            out_row[b] = (reduce_mode == 0) ? best[it] : (best[it] * inv_g);
    }
}

#define INST_SPHERE_SCORE(D) \
    template [[host_name("bkv_sphere_score_" #D)]] kernel decltype(bkv_sphere_score_t<D>) bkv_sphere_score_t<D>;
INST_SPHERE_SCORE(64)
INST_SPHERE_SCORE(128)
INST_SPHERE_SCORE(192)
INST_SPHERE_SCORE(256)
INST_SPHERE_SCORE(320)
INST_SPHERE_SCORE(512)

// ---- 2. Fused 1-Launch Radix Top-K + Bitonic Sort + 1-Hop Co-Fetch + LRS Evict + Rebind ----

inline bool valid_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

inline float nextafter_neg_inf(float x) {
    if (x == 0.0f) return as_type<float>(0x80000001u);
    uint bits = as_type<uint>(x);
    bits = (x > 0.0f) ? (bits - 1u) : (bits + 1u);
    return as_type<float>(bits);
}

inline float effective_score(device const float* row, int b, int elig_start, bool cofetch) {
    float sc = row[b];
    if (!cofetch || b <= elig_start || !valid_score(sc)) return sc;
    float prev = row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafter_neg_inf(prev);
        if (prop > sc) sc = prop;
    }
    return sc;
}

inline uint f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint bits = as_type<uint>(f);
    uint mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

inline bool topk_better(uint ua, int ba, uint ub, int bb) {
    if (ba < 0) return false;
    if (bb < 0) return true;
    return (ua > ub) || (ua == ub && ba < bb);
}

inline bool victim_better(int ar, int ae, long al, int br, int be, long bl) {
    if (ar < 0) return false;
    if (br < 0) return true;
    if (ae != be) return ae > be;
    if (ae != 0) return ar < br;
    if (al != bl) return al < bl;
    return ar < br;
}

kernel void bkv_topk_evict_rebind(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 3-phase aliased threadgroup workspace: 24,576 B + ~1,772 B = ~26.3 KiB (< 32 KiB Metal limit).
    //   Phase 1 (Radix + Bitonic):  top_u[2048] @ 0..8192,      top_blk[2048] @ 8192..16384
    //   Phase 2 (Protect + Misses): top_slot[2048] @ 0..8192,   top_blk[2048] @ 8192..16384
    //   Phase 3 (Evict + Rebind):   sparse_g2c[2048] @ 0..8192, sparse_lrs[2048] @ 8192..24576
    threadgroup ulong s_buf[3072];
    threadgroup atomic_uint s_hist[256];
    threadgroup atomic_uint s_prot[64];
    threadgroup int   s_misses[kMaxTransferCap];
    threadgroup int   s_red_rel[8], s_red_empty[8];
    threadgroup long  s_red_lrs[8];
    threadgroup int   s_warp_gt[8], s_warp_eq[8];
    threadgroup uint  s_u[5]; // [0]=prefix, [1]=mask, [2]=remaining, [3]=n_greater, [4]=total_valid
    threadgroup int   s_i[6]; // [0]=gt_off, [1]=eq_off, [2]=cgt, [3]=ceq, [4]=n_miss, [5]=best_rel

    const int H_kv = a.n[0], M = a.n[1], W = a.n[2], B = a.n[3], local_blocks = a.n[4];
    const int sink = a.n[5], lstart = a.n[6], elig_start = a.n[7];
    int elig_end = a.n[8];
    const int C = a.n[9];
    const bool successor_cofetch = (a.n[10] != 0);
    const int seq_len_back = a.n[11];
    long step = a.i64[0];

    const int h = int(h_u);
    if (h >= H_kv) return;

    device const int* d_seq_len_ptr = static_cast<device const int*>(a.p[8]);
    device const long* d_step_ptr   = static_cast<device const long*>(a.p[9]);
    if (d_seq_len_ptr != nullptr) {
        int sl = *d_seq_len_ptr - seq_len_back;
        if (sl <= W * B) {
            elig_end = 0;
        } else {
            int nb = (sl + B - 1) / B;
            elig_end = nb - local_blocks;
            if (elig_end < 0) elig_end = 0;
            if (elig_end > M) elig_end = M;
        }
    }
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    const int s_cnt = lstart - sink;

    device int* src_cpu_blocks = static_cast<device int*>(a.p[4]);
    device int* dst_gpu_slots  = static_cast<device int*>(a.p[5]);
    device uchar* admit_valid  = static_cast<device uchar*>(a.p[6]);
    for (int j = int(tid); j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j]  = -1;
        admit_valid[h * C + j]    = 0;
    }

    const int n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    threadgroup uint* s_top_u   = reinterpret_cast<threadgroup uint*>(s_buf);
    threadgroup int*  s_top_blk = reinterpret_cast<threadgroup int*>(s_buf + 1024);

    device const float* score_row = static_cast<device const float*>(a.p[0]) + long(h) * long(M);

    // Pass 0 (bits 24..31)
    atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = elig_start + int(tid); b < elig_end; b += 256) {
        float sc = effective_score(score_row, b, elig_start, successor_cofetch);
        if (valid_score(sc)) {
            atomic_fetch_add_explicit(&s_hist[f32_to_ordered_u32(sc) >> 24], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot = 0u;
        for (int bin = 255; bin >= 0; --bin) tot += atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
        s_u[4] = tot;
        s_u[0] = 0u; s_u[1] = 0u; s_u[3] = 0u;
        s_u[2] = uint(K_req);
        if (tot > uint(K_req)) {
            uint acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint cnt = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                if (acc + cnt >= uint(K_req)) {
                    s_u[3] = acc;
                    s_u[2] = uint(K_req) - acc;
                    s_u[0] = uint(bin) << 24;
                    s_u[1] = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_valid = s_u[4];
    if (total_valid == 0u) return;

    int K_eff = 0;
    if (total_valid <= uint(K_req)) {
        K_eff = int(total_valid);
        if (tid == 0u) s_i[0] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int base = elig_start; base < elig_end; base += 256) {
            int b = base + int(tid);
            bool ok = false;
            uint u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) { ok = true; u = f32_to_ordered_u32(sc); }
            }
            uint wm = b_ballot_32(ok);
            int intra = int(popcount(wm & ((1u << lane) - 1u)));
            if (lane == 0u) s_warp_gt[warp_id] = int(popcount(wm));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int sum = 0;
                for (int w = 0; w < 8; ++w) { int c = s_warp_gt[w]; s_warp_gt[w] = sum; sum += c; }
                s_i[2] = s_i[0];
                s_i[0] += sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ok) {
                int dst = s_i[2] + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) { s_top_u[dst] = u; s_top_blk[dst] = b; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        K_eff = K_req;
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint cm = s_u[1], cp = s_u[0];
            for (int b = elig_start + int(tid); b < elig_end; b += 256) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    uint u = f32_to_ordered_u32(sc);
                    if ((u & cm) == cp) {
                        atomic_fetch_add_explicit(&s_hist[(u >> uint(shift)) & 0xffu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, rem = s_u[2];
                for (int bin = 255; bin >= 0; --bin) {
                    uint cnt = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                    if (acc + cnt >= rem) {
                        s_u[3] += acc;
                        s_u[2] = rem - acc;
                        s_u[0] |= (uint(bin) << uint(shift));
                        s_u[1] |= (0xffu << uint(shift));
                        break;
                    }
                    acc += cnt;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint thresh = s_u[0];
        const int n_gt = int(s_u[3]);
        const int n_eq_need = K_eff - n_gt;
        if (tid == 0u) { s_i[0] = 0; s_i[1] = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int base = elig_start; base < elig_end; base += 256) {
            int b = base + int(tid);
            bool is_gt = false, is_eq = false;
            uint u = 0u;
            if (b < elig_end) {
                float sc = effective_score(score_row, b, elig_start, successor_cofetch);
                if (valid_score(sc)) {
                    u = f32_to_ordered_u32(sc);
                    is_gt = (u > thresh);
                    is_eq = (u == thresh);
                }
            }
            uint mg = b_ballot_32(is_gt), me = b_ballot_32(is_eq);
            uint lm = (1u << lane) - 1u;
            int ig = int(popcount(mg & lm)), ie = int(popcount(me & lm));
            if (lane == 0u) { s_warp_gt[warp_id] = int(popcount(mg)); s_warp_eq[warp_id] = int(popcount(me)); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int sg = 0, se = 0;
                for (int w = 0; w < 8; ++w) {
                    int cg = s_warp_gt[w], ce = s_warp_eq[w];
                    s_warp_gt[w] = sg; s_warp_eq[w] = se;
                    sg += cg; se += ce;
                }
                s_i[2] = s_i[0]; s_i[0] += sg;
                s_i[3] = s_i[1]; s_i[1] += se;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_gt) {
                int dst = s_i[2] + s_warp_gt[warp_id] + ig;
                if (dst < n_gt) { s_top_u[dst] = u; s_top_blk[dst] = b; }
            }
            if (is_eq) {
                int eqi = s_i[3] + s_warp_eq[warp_id] + ie;
                if (eqi < n_eq_need) { int dst = n_gt + eqi; s_top_u[dst] = u; s_top_blk[dst] = b; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Parallel Bitonic Sort: descending score, ascending block id tie-break
    int P = 1;
    while (P < K_eff) P <<= 1;
    for (int i = K_eff + int(tid); i < P; i += 256) { s_top_u[i] = 0u; s_top_blk[i] = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = int(tid); idx < P; idx += 256) {
                int ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc = ((idx & k) == 0);
                    uint ua = s_top_u[idx], ub = s_top_u[ixj];
                    int  ba = s_top_blk[idx], bb = s_top_blk[ixj];
                    if (asc ? topk_better(ub, bb, ua, ba) : topk_better(ua, ba, ub, bb)) {
                        s_top_u[idx] = ub; s_top_blk[idx] = bb;
                        s_top_u[ixj] = ua; s_top_blk[ixj] = ba;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase 2: Protect hits (via s_prot bitmask) & collect misses into s_misses
    device int*  g2c     = static_cast<device int*>(a.p[1])  + long(h) * long(W);
    device int*  c2g     = static_cast<device int*>(a.p[2])  + long(h) * long(M);
    device long* lrs_row = static_cast<device long*>(a.p[3]) + long(h) * long(W);

    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (int(tid) < n_words) atomic_store_explicit(&s_prot[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int* s_top_slot = reinterpret_cast<threadgroup int*>(s_buf);
    for (int i = int(tid); i < K_eff; i += 256) {
        int blk = s_top_blk[i];
        int slot = (blk >= 0 && blk < M) ? c2g[blk] : kInvalidSlot;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomic_fetch_or_explicit(&s_prot[rel >> 5], 1u << uint(rel & 31), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int nm = 0;
        for (int i = 0; i < K_eff && nm < max_c; ++i) {
            int slot = s_top_slot[i];
            if (slot < 0 && slot != kInvalidSlot) s_misses[nm++] = s_top_blk[i];
        }
        s_i[4] = nm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Stage sparse page table & LRS (refreshing protected hits to `step`), evict LRS victims, rebind
    threadgroup int*  s_sparse_g2c = reinterpret_cast<threadgroup int*>(s_buf);
    threadgroup long* s_sparse_lrs = reinterpret_cast<threadgroup long*>(s_buf + 1024);
    for (int rel = int(tid); rel < s_cnt; rel += 256) {
        s_sparse_g2c[rel] = g2c[sink + rel];
        bool is_prot = (rel < kMaxSparseSlots) &&
                       ((atomic_load_explicit(&s_prot[rel >> 5], memory_order_relaxed) & (1u << uint(rel & 31))) != 0u);
        s_sparse_lrs[rel] = is_prot ? step : lrs_row[sink + rel];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_miss_total = s_i[4];
    uint admitted_local = 0u;
    for (int j = 0; j < n_miss_total; ++j) {
        int my_rel = -1, my_empty = 0;
        long my_lrs = (1L << 62);
        for (int rel = int(tid); rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots &&
                ((atomic_load_explicit(&s_prot[rel >> 5], memory_order_relaxed) & (1u << uint(rel & 31))) != 0u)) {
                continue;
            }
            int cur_cpu = s_sparse_g2c[rel];
            int ce = (cur_cpu < 0) ? 1 : 0;
            long cl = (ce != 0) ? 0L : s_sparse_lrs[rel];
            if (victim_better(rel, ce, cl, my_rel, my_empty, my_lrs)) {
                my_rel = rel; my_empty = ce; my_lrs = cl;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            int o_rel = simd_shuffle_down(my_rel, off);
            int o_emp = simd_shuffle_down(my_empty, off);
            long o_lrs = simd_shuffle_down_i64(my_lrs, off);
            if (victim_better(o_rel, o_emp, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel; my_empty = o_emp; my_lrs = o_lrs;
            }
        }
        if (lane == 0u) {
            s_red_rel[warp_id]   = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id]   = my_lrs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int br = -1, be = 0;
            long bl = (1L << 62);
            for (int w = 0; w < 8; ++w) {
                if (victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w], br, be, bl)) {
                    br = s_red_rel[w]; be = s_red_empty[w]; bl = s_red_lrs[w];
                }
            }
            s_i[5] = br;
            if (br >= 0) {
                int best_slot = sink + br;
                if (br < kMaxSparseSlots) {
                    atomic_fetch_or_explicit(&s_prot[br >> 5], 1u << uint(br & 31), memory_order_relaxed);
                }
                int old_cpu = s_sparse_g2c[br];
                if (old_cpu >= 0 && old_cpu < M) c2g[old_cpu] = -1;
                int new_cpu = s_misses[j];
                s_sparse_g2c[br] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[br] = step;
                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j]  = best_slot;
                admit_valid[h * C + j]    = 1;
                ++admitted_local;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_i[5] < 0) break;
    }

    if (tid == 0u && admitted_local > 0u && a.p[7] != nullptr) {
        atomic_add_u64(static_cast<device uint*>(a.p[7]), admitted_local);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int rel = int(tid); rel < s_cnt; rel += 256) {
        g2c[sink + rel]     = s_sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ---- 3. Zero-Copy UMA/UVA & Staged Host KV -> GPU Hot Slab Gather (NHD FP16) ----

kernel void bkv_uva_gather_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt  [[threads_per_threadgroup]]
) {
    const int H_kv = a.n[0], C = a.n[1], M = a.n[2], W = a.n[3], B = a.n[4], D = a.n[5];
    const int task = int(task_u);
    device const uchar* valid = static_cast<device const uchar*>(a.p[8]);
    if (task >= H_kv * C || valid[task] == 0) return;

    const int h  = task / C;
    const int sb = static_cast<device const int*>(a.p[6])[task];
    const int ds = static_cast<device const int*>(a.p[7])[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const long blk_elems = long(B) * long(D);
    const long src_idx = bkv_cold_idx(a, h, sb, H_kv, M);
    if (src_idx < 0) return;
    device const char* sk_src = static_cast<device const char*>(a.p[0]) + src_idx * blk_elems;
    device const char* sv_src = static_cast<device const char*>(a.p[1]) + src_idx * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + src_idx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + src_idx * long(B);

    const long tok_stride = long(H_kv) * long(D);
    const long dst_base = long(ds) * long(B) * tok_stride + long(h) * long(D);
    device half* dk = static_cast<device half*>(a.p[4]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[5]) + dst_base;

    if ((D & 3) == 0 && ((ulong(sk_src) | ulong(sv_src)) & 3ul) == 0ul) {
        const long vecs = blk_elems >> 2;
        device const uint* k4 = reinterpret_cast<device const uint*>(sk_src);
        device const uint* v4 = reinterpret_cast<device const uint*>(sv_src);
        for (long v = long(tid); v < vecs; v += long(nt)) {
            long base = v << 2;
            long tok = base / long(D);
            long d0  = base - tok * long(D);
            float ks = ks_ptr[tok], vs = vs_ptr[tok];
            uint pk = k4[v], pv = v4[v];
            long off = tok * tok_stride + d0;
            for (int i = 0; i < 4; ++i) {
                dk[off + i] = half(float(char((pk >> uint(i * 8)) & 0xffu)) * ks);
                dv[off + i] = half(float(char((pv >> uint(i * 8)) & 0xffu)) * vs);
            }
        }
    } else {
        for (long idx = long(tid); idx < blk_elems; idx += long(nt)) {
            long tok = idx / long(D), d = idx - tok * long(D);
            long off = tok * tok_stride + d;
            dk[off] = half(float(sk_src[idx]) * ks_ptr[tok]);
            dv[off] = half(float(sv_src[idx]) * vs_ptr[tok]);
        }
    }
}

template <int D_CONST>
kernel void bkv_uva_gather_wht4_t(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], C = a.n[1], M = a.n[2], W = a.n[3], B = a.n[4];
    const int task = int(task_u);
    device const uchar* valid = static_cast<device const uchar*>(a.p[8]);
    if (task >= H_kv * C || valid[task] == 0) return;

    const int h  = task / C;
    const int sb = static_cast<device const int*>(a.p[6])[task];
    const int ds = static_cast<device const int*>(a.p[7])[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int D_HALF = D_CONST / 2;
    const long blk_bytes = long(B) * long(D_HALF);
    const long src_idx = bkv_cold_idx(a, h, sb, H_kv, M);
    if (src_idx < 0) return;
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + src_idx * blk_bytes;
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + src_idx * blk_bytes;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + src_idx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + src_idx * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[9]);

    const long tok_stride = long(H_kv) * long(D_CONST);
    const long dst_base = long(ds) * long(B) * tok_stride + long(h) * long(D_CONST);
    device half* dk = static_cast<device half*>(a.p[4]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[5]) + dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + long(tok) * long(D_HALF), ks_ptr[tok],
                                                 signs, dk + long(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + long(tok) * long(D_HALF), vs_ptr[tok],
                                                 signs, dv + long(tok) * tok_stride, lane);
    }
}

#define INST_UVA_GATHER_WHT4(D) \
    template [[host_name("bkv_uva_gather_wht4_" #D)]] kernel decltype(bkv_uva_gather_wht4_t<D>) bkv_uva_gather_wht4_t<D>;
INST_UVA_GATHER_WHT4(64)
INST_UVA_GATHER_WHT4(128)
INST_UVA_GATHER_WHT4(192)
INST_UVA_GATHER_WHT4(256)
INST_UVA_GATHER_WHT4(320)
INST_UVA_GATHER_WHT4(512)

kernel void bkv_staged_gather_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt  [[threads_per_threadgroup]]
) {
    const int n_valid = a.n[0], H_kv = a.n[1], W = a.n[2], B = a.n[3], D = a.n[4];
    const int task = int(task_u);
    if (task >= n_valid) return;
    const int h  = static_cast<device const int*>(a.p[4])[task];
    const int ds = static_cast<device const int*>(a.p[5])[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const long blk_elems = long(B) * long(D);
    device const char* sk_src  = static_cast<device const char*>(a.p[0])  + long(task) * blk_elems;
    device const char* sv_src  = static_cast<device const char*>(a.p[1])  + long(task) * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + long(task) * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + long(task) * long(B);

    const long tok_stride = long(H_kv) * long(D);
    const long dst_base = long(ds) * long(B) * tok_stride + long(h) * long(D);
    device half* dk = static_cast<device half*>(a.p[6]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[7]) + dst_base;
    for (long idx = long(tid); idx < blk_elems; idx += long(nt)) {
        long tok = idx / long(D), d = idx - tok * long(D);
        long off = tok * tok_stride + d;
        dk[off] = half(float(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = half(float(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
kernel void bkv_staged_gather_wht4_t(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int n_valid = a.n[0], H_kv = a.n[1], W = a.n[2], B = a.n[3];
    const int task = int(task_u);
    if (task >= n_valid) return;
    const int h  = static_cast<device const int*>(a.p[4])[task];
    const int ds = static_cast<device const int*>(a.p[5])[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int D_HALF = D_CONST / 2;
    const long blk_bytes = long(B) * long(D_HALF);
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + long(task) * blk_bytes;
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + long(task) * blk_bytes;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + long(task) * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + long(task) * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[8]);

    const long tok_stride = long(H_kv) * long(D_CONST);
    const long dst_base = long(ds) * long(B) * tok_stride + long(h) * long(D_CONST);
    device half* dk = static_cast<device half*>(a.p[6]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[7]) + dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + long(tok) * long(D_HALF), ks_ptr[tok],
                                                 signs, dk + long(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + long(tok) * long(D_HALF), vs_ptr[tok],
                                                 signs, dv + long(tok) * tok_stride, lane);
    }
}

#define INST_STAGED_GATHER_WHT4(D) \
    template [[host_name("bkv_staged_gather_wht4_" #D)]] kernel decltype(bkv_staged_gather_wht4_t<D>) bkv_staged_gather_wht4_t<D>;
INST_STAGED_GATHER_WHT4(64)
INST_STAGED_GATHER_WHT4(128)
INST_STAGED_GATHER_WHT4(192)
INST_STAGED_GATHER_WHT4(256)
INST_STAGED_GATHER_WHT4(320)
INST_STAGED_GATHER_WHT4(512)

// ---- 4. 1-Launch Block-Boundary Flush + Ring Rotate + Seal + Zero + Rebind ----

kernel void bkv_flush_rotate_seal_quest_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], W = a.n[1], M = a.n[2], B = a.n[3], D = a.n[4];
    const int max_seq_len = a.n[6], local_blocks = a.n[7], lstart = a.n[8];
    const int cpu_M = a.n[9], cpu_dst_blk = a.n[10], static_pos = a.n[11];
    long step = a.i64[0];

    const int h = int(h_u);
    if (h >= H_kv) return;

    device const long* d_pos_ptr     = static_cast<device const long*>(a.p[16]);
    device const int*  d_seq_len_ptr = static_cast<device const int*>(a.p[17]);
    device const long* d_step_ptr    = static_cast<device const long*>(a.p[18]);

    int pos = static_pos;
    if (d_pos_ptr != nullptr) pos = int(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int prev_blk  = new_blk - 1;
    const int prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    if (new_blk > W) {
        device const int* g2c_chk = static_cast<device const int*>(a.p[6]) + long(h) * long(W);
        if (g2c_chk[new_slot] == new_blk) return;
    }
    const int ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    const long tok_stride = long(H_kv) * long(D);
    const long slot_stride = long(B) * tok_stride;
    const long head_off = long(h) * long(D);
    const long blk_elems = long(B) * long(D);

    device half* hot_k = static_cast<device half*>(a.p[0]);
    device half* hot_v = static_cast<device half*>(a.p[1]);

    // 1) Quantize & flush prev_slot -> pinned host (or non-UVA staging)
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const long src_base = long(prev_slot) * slot_stride + head_off;
        const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
        device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * blk_elems;
        device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * blk_elems;
        for (int t = int(warp_id); t < B; t += 8) {
            device const half* tk = hot_k + src_base + long(t) * tok_stride;
            device const half* tv = hot_v + src_base + long(t) * tok_stride;
            quantize_token_int8_warp<half>(tk, tv, dk + long(t) * long(D), dv + long(t) * long(D),
                                           sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    // 2) Copy prev_slot -> ring_slot when rotating into local ring
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const long src_base = long(prev_slot) * slot_stride + head_off;
        const long dst_base = long(ring_slot) * slot_stride + head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D), d = idx - t * long(D);
            long off = t * tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // 3) Seal completed block into Quest INT8 GPU index
    device const float* tail_k_min = static_cast<device const float*>(a.p[9]);
    device const float* tail_k_max = static_cast<device const float*>(a.p[10]);
    device char* idx_k_min = static_cast<device char*>(a.p[11]);
    device char* idx_k_max = static_cast<device char*>(a.p[12]);
    device float* idx_smin = static_cast<device float*>(a.p[13]);
    device float* idx_smax = static_cast<device float*>(a.p[14]);
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        const long bidx = long(h) * long(M) + long(prev_blk);
        seal_quest_int8_head_dev(
            tail_k_min + long(h) * long(D), tail_k_max + long(h) * long(D),
            idx_k_min + bidx * long(D), idx_k_max + bidx * long(D),
            idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 4) Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        const long dst_base = long(new_slot) * slot_stride + head_off;
        const half zf = half(0.0f);
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D), d = idx - t * long(D);
            long off = t * tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // 5) Rebind page tables (ring first, then new open slot)
    if (tid == 0u) {
        device int*  g2c = static_cast<device int*>(a.p[6]) + long(h) * long(W);
        device int*  c2g = static_cast<device int*>(a.p[7]) + long(h) * long(M);
        device long* lrs = static_cast<device long*>(a.p[8]) + long(h) * long(W);
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

template <int D_CONST>
kernel void bkv_flush_rotate_seal_wht_t(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], W = a.n[1], M = a.n[2], B = a.n[3], rope_dim = a.n[5];
    const int max_seq_len = a.n[6], local_blocks = a.n[7], lstart = a.n[8];
    const int cpu_M = a.n[9], cpu_dst_blk = a.n[10], static_pos = a.n[11];
    const bool is_sphere = (a.n[12] != 0);
    const bool is_wht4   = (a.n[13] != 0);
    long step = a.i64[0];

    const int h = int(h_u);
    if (h >= H_kv) return;

    device const long* d_pos_ptr     = static_cast<device const long*>(a.p[16]);
    device const int*  d_seq_len_ptr = static_cast<device const int*>(a.p[17]);
    device const long* d_step_ptr    = static_cast<device const long*>(a.p[18]);

    int pos = static_pos;
    if (d_pos_ptr != nullptr) pos = int(*d_pos_ptr);
    else if (d_seq_len_ptr != nullptr) pos = *d_seq_len_ptr;
    if (pos <= 0 || pos >= max_seq_len) return;
    const int new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int prev_blk  = new_blk - 1;
    const int prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    if (new_blk > W) {
        device const int* g2c_chk = static_cast<device const int*>(a.p[6]) + long(h) * long(W);
        if (g2c_chk[new_slot] == new_blk) return;
    }
    const int ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const uint warp_id = tid >> 5u;
    const uint lane = tid & 31u;
    const long tok_stride = long(H_kv) * long(D_CONST);
    const long slot_stride = long(B) * tok_stride;
    const long head_off = long(h) * long(D_CONST);
    const long blk_elems = long(B) * long(D_CONST);

    device half* hot_k = static_cast<device half*>(a.p[0]);
    device half* hot_v = static_cast<device half*>(a.p[1]);
    device const float* wht_signs = static_cast<device const float*>(a.p[15]);

    // 1) Quantize & flush prev_slot -> host KV
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const long src_base = long(prev_slot) * slot_stride + head_off;
        const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
        if (is_wht4) {
            constexpr int DH = D_CONST / 2;
            device uchar* dk = static_cast<device uchar*>(a.p[2]) + dst_blk_idx * (long(B) * long(DH));
            device uchar* dv = static_cast<device uchar*>(a.p[3]) + dst_blk_idx * (long(B) * long(DH));
            for (int t = int(warp_id); t < B; t += 8) {
                device const half* tk = hot_k + src_base + long(t) * tok_stride;
                device const half* tv = hot_v + src_base + long(t) * tok_stride;
                quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + long(t) * long(DH), sk_ptr + t, lane);
                quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + long(t) * long(DH), sv_ptr + t, lane);
            }
        } else {
            device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * blk_elems;
            device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * blk_elems;
            for (int t = int(warp_id); t < B; t += 8) {
                device const half* tk = hot_k + src_base + long(t) * tok_stride;
                device const half* tv = hot_v + src_base + long(t) * tok_stride;
                quantize_token_int8_warp<half>(tk, tv, dk + long(t) * long(D_CONST), dv + long(t) * long(D_CONST),
                                               sk_ptr + t, sv_ptr + t, D_CONST, lane);
            }
        }
    }

    // 2) Copy prev_slot -> ring_slot
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const long src_base = long(prev_slot) * slot_stride + head_off;
        const long dst_base = long(ring_slot) * slot_stride + head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D_CONST), d = idx - t * long(D_CONST);
            long off = t * tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // 3) Seal completed block into GPU index (BEFORE zeroing new_slot!)
    if (is_sphere) {
        device uchar* sp_packed = static_cast<device uchar*>(a.p[9]);
        if (sp_packed != nullptr && warp_id == 0u && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const long src_base = long(prev_slot) * slot_stride + head_off;
            const long bidx = long(h) * long(M) + long(prev_blk);
            device float* sp_scale  = static_cast<device float*>(a.p[10]);
            device half*  sp_radii  = static_cast<device half*>(a.p[11]);
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sp_packed + bidx * long(D_CONST / 2), sp_scale + bidx, sp_radii + bidx * 2L, lane);
        }
    } else {
        device const float* tail_k_min = static_cast<device const float*>(a.p[9]);
        device const float* tail_k_max = static_cast<device const float*>(a.p[10]);
        device char* idx_k_min = static_cast<device char*>(a.p[11]);
        device char* idx_k_max = static_cast<device char*>(a.p[12]);
        device float* idx_smin = static_cast<device float*>(a.p[13]);
        device float* idx_smax = static_cast<device float*>(a.p[14]);
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const long bidx = long(h) * long(M) + long(prev_blk);
            seal_quest_int8_head_dev(
                tail_k_min + long(h) * long(D_CONST), tail_k_max + long(h) * long(D_CONST),
                idx_k_min + bidx * long(D_CONST), idx_k_max + bidx * long(D_CONST),
                idx_smin + bidx, idx_smax + bidx, D_CONST, warp_id, lane);
        }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 4) Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        const long dst_base = long(new_slot) * slot_stride + head_off;
        const half zf = half(0.0f);
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D_CONST), d = idx - t * long(D_CONST);
            long off = t * tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // 5) Rebind page tables
    if (tid == 0u) {
        device int*  g2c = static_cast<device int*>(a.p[6]) + long(h) * long(W);
        device int*  c2g = static_cast<device int*>(a.p[7]) + long(h) * long(M);
        device long* lrs = static_cast<device long*>(a.p[8]) + long(h) * long(W);
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

#define INST_FLUSH_ROTATE_WHT(D) \
    template [[host_name("bkv_flush_rotate_seal_wht_" #D)]] kernel decltype(bkv_flush_rotate_seal_wht_t<D>) bkv_flush_rotate_seal_wht_t<D>;
INST_FLUSH_ROTATE_WHT(64)
INST_FLUSH_ROTATE_WHT(128)
INST_FLUSH_ROTATE_WHT(192)
INST_FLUSH_ROTATE_WHT(256)
INST_FLUSH_ROTATE_WHT(320)
INST_FLUSH_ROTATE_WHT(512)

// ---- 5. Single-Token Decode Append (Dynamic / Graph-Safe & Eager) ----

kernel void bkv_append_decode_token(
    constant BasinArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt  [[threads_per_threadgroup]]
) {
    const int static_pos  = a.n[0];
    const int H_kv        = a.n[1];
    const int W           = a.n[2];
    const int M           = a.n[3];
    const int B           = a.n[4];
    const int D           = a.n[5];
    const int max_seq_len = a.n[6];
    const long static_step = a.i64[0];

    device const long* d_pos_ptr  = static_cast<device const long*>(a.p[9]);
    device int*        d_seq_len  = static_cast<device int*>(a.p[10]);
    device const long* d_step_ptr = static_cast<device const long*>(a.p[11]);
    device long*       d_eff_pos  = static_cast<device long*>(a.p[12]);

    int pos = static_pos;
    if (d_pos_ptr != nullptr) pos = int(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    long step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int blk = pos / B;
    const int off = pos - blk * B;
    const int dst_slot = (blk < W) ? blk : (W - 1);
    const int dst_row  = dst_slot * B + off;
    const long total   = long(H_kv) * long(D);
    const long row_off = long(dst_row) * total;

    device half*  hot_k = static_cast<device half*>(a.p[0]);
    device half*  hot_v = static_cast<device half*>(a.p[1]);
    device float* tail_k_min = static_cast<device float*>(a.p[2]);
    device float* tail_k_max = static_cast<device float*>(a.p[3]);
    device int*   gpu_to_cpu = static_cast<device int*>(a.p[4]);
    device int*   cpu_to_gpu = static_cast<device int*>(a.p[5]);
    device long*  last_selected_step = static_cast<device long*>(a.p[6]);
    device const float* k_new = static_cast<device const float*>(a.p[7]);
    device const float* v_new = static_cast<device const float*>(a.p[8]);

    for (long idx = long(tid); idx < total; idx += long(nt)) {
        const half kv = half(k_new[idx]);
        const half vv = half(v_new[idx]);
        hot_k[row_off + idx] = kv;
        hot_v[row_off + idx] = vv;

        if (tail_k_min != nullptr) {
            const float f = float(kv);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fmin(tail_k_min[idx], f);
                tail_k_max[idx] = fmax(tail_k_max[idx], f);
            }
        }
        if (off == 0) {
            int h = int(idx / long(D));
            int d = int(idx - long(h) * long(D));
            if (d == 0) {
                rebind_slot(gpu_to_cpu + long(h) * long(W),
                            cpu_to_gpu + long(h) * long(M), W, M, dst_slot, blk);
                last_selected_step[long(h) * long(W) + dst_slot] = step;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = long(dst_row);
    }
}

// ---- 6. Prefill Block Quantize + Index Seal Kernels ----

kernel void bkv_prefill_seal_quest_i8(
    constant BasinArgs& a [[buffer(0)]],
    threadgroup float* smem_mm [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], D = a.n[4];
    const int blk0 = a.n[6], cpu_blk0 = a.n[7], n_blks = a.n[8], in_tok_offset = a.n[9];
    const bool write_host = (a.n[12] != 0);
    const int bi = int(group.x);
    const int h  = int(group.y);
    if (bi >= n_blks || h >= H_kv) return;

    const int blk     = blk0 + bi;
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const long in_tok_stride = long(H_kv) * long(D);
    const long in_blk_base   = long(in_tok_offset + bi * B) * in_tok_stride + long(h) * long(D);

    device const float* k_in = static_cast<device const float*>(a.p[0]);
    if (write_host) {
        const long dst_blk_idx = (a.p[19] != nullptr) ? bkv_cold_idx(a, h, blk, H_kv, cpu_M)
                                                       : long(h) * long(cpu_M) + long(cpu_blk0 + bi);
        if (dst_blk_idx < 0) return;
        device const float* v_in = static_cast<device const float*>(a.p[1]);
        device char*  dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D));
        device char*  dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D));
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);

        for (int t = int(warp_id); t < B; t += 8) {
            device const float* tk = k_in + in_blk_base + long(t) * in_tok_stride;
            device const float* tv = v_in + in_blk_base + long(t) * in_tok_stride;
            quantize_token_int8_warp<float>(tk, tv, dk + long(t) * long(D), dv + long(t) * long(D),
                                            sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    device char*  idx_k_min = static_cast<device char*>(a.p[6]);
    if (idx_k_min != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D;
        for (int d = int(tid); d < D; d += 256) {
            float mn = float(half(k_in[in_blk_base + d]));
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(half(k_in[in_blk_base + long(t) * in_tok_stride + d]));
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const long idx_blk = long(h) * long(M) + long(blk);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D), idx_k_max + idx_blk * long(D),
                                idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

template <int D_CONST>
kernel void bkv_prefill_seal_wht_t(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float smem_mm[2 * D_CONST];
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], rope_dim = a.n[5];
    const int blk0 = a.n[6], cpu_blk0 = a.n[7], n_blks = a.n[8], in_tok_offset = a.n[9];
    const bool is_sphere  = (a.n[10] != 0);
    const bool is_wht4    = (a.n[11] != 0);
    const bool write_host = (a.n[12] != 0);
    const int bi = int(group.x);
    const int h  = int(group.y);
    if (bi >= n_blks || h >= H_kv) return;

    const int blk     = blk0 + bi;
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const long in_tok_stride = long(H_kv) * long(D_CONST);
    const long in_blk_base   = long(in_tok_offset + bi * B) * in_tok_stride + long(h) * long(D_CONST);

    device const float* k_in = static_cast<device const float*>(a.p[0]);
    device const float* wht_signs = static_cast<device const float*>(a.p[10]);

    if (write_host) {
        const long dst_blk_idx = (a.p[19] != nullptr) ? bkv_cold_idx(a, h, blk, H_kv, cpu_M)
                                                       : long(h) * long(cpu_M) + long(cpu_blk0 + bi);
        if (dst_blk_idx < 0) return;
        device const float* v_in = static_cast<device const float*>(a.p[1]);
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
        if (is_wht4) {
            constexpr int DH = D_CONST / 2;
            device uchar* dk = static_cast<device uchar*>(a.p[2]) + dst_blk_idx * (long(B) * long(DH));
            device uchar* dv = static_cast<device uchar*>(a.p[3]) + dst_blk_idx * (long(B) * long(DH));
            for (int t = int(warp_id); t < B; t += 8) {
                device const float* tk = k_in + in_blk_base + long(t) * in_tok_stride;
                device const float* tv = v_in + in_blk_base + long(t) * in_tok_stride;
                quantize_vec_wht4_warp<float, D_CONST>(tk, wht_signs, dk + long(t) * long(DH), sk_ptr + t, lane);
                quantize_vec_wht4_warp<float, D_CONST>(tv, wht_signs, dv + long(t) * long(DH), sv_ptr + t, lane);
            }
        } else {
            device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D_CONST));
            device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D_CONST));
            for (int t = int(warp_id); t < B; t += 8) {
                device const float* tk = k_in + in_blk_base + long(t) * in_tok_stride;
                device const float* tv = v_in + in_blk_base + long(t) * in_tok_stride;
                quantize_token_int8_warp<float>(tk, tv, dk + long(t) * long(D_CONST), dv + long(t) * long(D_CONST),
                                                sk_ptr + t, sv_ptr + t, D_CONST, lane);
            }
        }
    }

    const long idx_blk = long(h) * long(M) + long(blk);
    if (is_sphere) {
        device uchar* sp_packed = static_cast<device uchar*>(a.p[6]);
        if (sp_packed != nullptr && warp_id == 0u) {
            device float* sp_scale  = static_cast<device float*>(a.p[7]);
            device half*  sp_radii  = static_cast<device half*>(a.p[8]);
            seal_sphere_block_warp<float, D_CONST>(
                k_in + in_blk_base, in_tok_stride, wht_signs, B, rope_dim,
                sp_packed + idx_blk * long(D_CONST / 2), sp_scale + idx_blk, sp_radii + idx_blk * 2L, lane);
        }
    } else if (a.p[6] != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D_CONST;
        for (int d = int(tid); d < D_CONST; d += 256) {
            float mn = float(half(k_in[in_blk_base + d]));
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(half(k_in[in_blk_base + long(t) * in_tok_stride + d]));
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device char*  idx_k_min = static_cast<device char*>(a.p[6]);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D_CONST), idx_k_max + idx_blk * long(D_CONST),
                                idx_smin + idx_blk, idx_smax + idx_blk, D_CONST, warp_id, lane);
    }
}

#define INST_PREFILL_SEAL_WHT(D) \
    template [[host_name("bkv_prefill_seal_wht_" #D)]] kernel decltype(bkv_prefill_seal_wht_t<D>) bkv_prefill_seal_wht_t<D>;
INST_PREFILL_SEAL_WHT(64)
INST_PREFILL_SEAL_WHT(128)
INST_PREFILL_SEAL_WHT(192)
INST_PREFILL_SEAL_WHT(256)
INST_PREFILL_SEAL_WHT(320)
INST_PREFILL_SEAL_WHT(512)

// Seal & quantize ONE full block already in FP16 hot_k/hot_v[src_slot] -> host[host_blk] & index[blk]

kernel void bkv_seal_hot_slot_quest_i8(
    constant BasinArgs& a [[buffer(0)]],
    threadgroup float* smem_mm [[threadgroup(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], D = a.n[4];
    const int src_slot = a.n[6], blk = a.n[7], host_blk = a.n[8];
    const int h = int(h_u);
    if (h >= H_kv) return;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const long tok_stride = long(H_kv) * long(D);
    const long src_base   = long(src_slot) * long(B) * tok_stride + long(h) * long(D);
    const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);

    device const half* hot_k = static_cast<device const half*>(a.p[0]);
    device const half* hot_v = static_cast<device const half*>(a.p[1]);
    device char*  dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D));
    device char*  dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D));
    device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
    device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);

    for (int t = int(warp_id); t < B; t += 8) {
        device const half* tk = hot_k + src_base + long(t) * tok_stride;
        device const half* tv = hot_v + src_base + long(t) * tok_stride;
        quantize_token_int8_warp<half>(tk, tv, dk + long(t) * long(D), dv + long(t) * long(D),
                                       sk_ptr + t, sv_ptr + t, D, lane);
    }

    device char*  idx_k_min = static_cast<device char*>(a.p[6]);
    if (idx_k_min != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D;
        for (int d = int(tid); d < D; d += 256) {
            float mn = float(hot_k[src_base + d]);
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(hot_k[src_base + long(t) * tok_stride + d]);
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const long idx_blk = long(h) * long(M) + long(blk);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D), idx_k_max + idx_blk * long(D),
                                idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

template <int D_CONST>
kernel void bkv_seal_hot_slot_wht_t(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float smem_mm[2 * D_CONST];
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], rope_dim = a.n[5];
    const int src_slot = a.n[6], blk = a.n[7], host_blk = a.n[8];
    const bool is_sphere = (a.n[9] != 0);
    const bool is_wht4   = (a.n[10] != 0);
    const int h = int(h_u);
    if (h >= H_kv) return;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const long tok_stride  = long(H_kv) * long(D_CONST);
    const long src_base    = long(src_slot) * long(B) * tok_stride + long(h) * long(D_CONST);
    const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);

    device const half* hot_k = static_cast<device const half*>(a.p[0]);
    device const half* hot_v = static_cast<device const half*>(a.p[1]);
    device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
    device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
    device const float* wht_signs = static_cast<device const float*>(a.p[10]);

    if (is_wht4) {
        constexpr int DH = D_CONST / 2;
        device uchar* dk = static_cast<device uchar*>(a.p[2]) + dst_blk_idx * (long(B) * long(DH));
        device uchar* dv = static_cast<device uchar*>(a.p[3]) + dst_blk_idx * (long(B) * long(DH));
        for (int t = int(warp_id); t < B; t += 8) {
            device const half* tk = hot_k + src_base + long(t) * tok_stride;
            device const half* tv = hot_v + src_base + long(t) * tok_stride;
            quantize_vec_wht4_warp<half, D_CONST>(tk, wht_signs, dk + long(t) * long(DH), sk_ptr + t, lane);
            quantize_vec_wht4_warp<half, D_CONST>(tv, wht_signs, dv + long(t) * long(DH), sv_ptr + t, lane);
        }
    } else {
        device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D_CONST));
        device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D_CONST));
        for (int t = int(warp_id); t < B; t += 8) {
            device const half* tk = hot_k + src_base + long(t) * tok_stride;
            device const half* tv = hot_v + src_base + long(t) * tok_stride;
            quantize_token_int8_warp<half>(tk, tv, dk + long(t) * long(D_CONST), dv + long(t) * long(D_CONST),
                                           sk_ptr + t, sv_ptr + t, D_CONST, lane);
        }
    }

    const long idx_blk = long(h) * long(M) + long(blk);
    if (is_sphere) {
        device uchar* sp_packed = static_cast<device uchar*>(a.p[6]);
        if (sp_packed != nullptr && warp_id == 0u) {
            device float* sp_scale  = static_cast<device float*>(a.p[7]);
            device half*  sp_radii  = static_cast<device half*>(a.p[8]);
            seal_sphere_block_warp<half, D_CONST>(
                hot_k + src_base, tok_stride, wht_signs, B, rope_dim,
                sp_packed + idx_blk * long(D_CONST / 2), sp_scale + idx_blk, sp_radii + idx_blk * 2L, lane);
        }
    } else if (a.p[6] != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D_CONST;
        for (int d = int(tid); d < D_CONST; d += 256) {
            float mn = float(hot_k[src_base + d]);
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(hot_k[src_base + long(t) * tok_stride + d]);
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device char*  idx_k_min = static_cast<device char*>(a.p[6]);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D_CONST), idx_k_max + idx_blk * long(D_CONST),
                                idx_smin + idx_blk, idx_smax + idx_blk, D_CONST, warp_id, lane);
    }
}

#define INST_SEAL_HOT_SLOT_WHT(D) \
    template [[host_name("bkv_seal_hot_slot_wht_" #D)]] kernel decltype(bkv_seal_hot_slot_wht_t<D>) bkv_seal_hot_slot_wht_t<D>;
INST_SEAL_HOT_SLOT_WHT(64)
INST_SEAL_HOT_SLOT_WHT(128)
INST_SEAL_HOT_SLOT_WHT(192)
INST_SEAL_HOT_SLOT_WHT(256)
INST_SEAL_HOT_SLOT_WHT(320)
INST_SEAL_HOT_SLOT_WHT(512)

// ---- 7. Materialize Logical Range [row0, row0 + count) -> Contiguous NHD FP16 ----

kernel void bkv_materialize_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 shape [[threads_per_threadgroup]]
) {
    const uint nt = shape.x;
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2], D = a.n[3];
    const int row0 = a.n[4], count = a.n[5], flushed_rows = a.n[6], tail_slot = a.n[7];
    const int r = int(group.x);
    const int h = int(group.y);
    if (r >= count || h >= H_kv) return;

    const int log_row = row0 + r;
    const long dst_off = (long(r) * long(H_kv) + long(h)) * long(D);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    if (log_row < flushed_rows) {
        const int blk = log_row / B;
        const int off = log_row - blk * B;
        const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
        if (bidx < 0) return;
        const long src_base = (bidx * long(B) + long(off)) * long(D);
        device const char*  cpu_k  = static_cast<device const char*>(a.p[0]);
        device const char*  cpu_v  = static_cast<device const char*>(a.p[1]);
        device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
        device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
        const float ks = cpu_sk[bidx * long(B) + long(off)];
        const float vs = cpu_sv[bidx * long(B) + long(off)];
        for (int d = int(tid); d < D; d += int(nt)) {
            dst_k[dst_off + d] = half(float(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = half(float(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int off = log_row - flushed_rows;
        const long hot_row = long(tail_slot) * long(B) + long(off);
        const long src_off = (hot_row * long(H_kv) + long(h)) * long(D);
        device const half* hot_k = static_cast<device const half*>(a.p[4]);
        device const half* hot_v = static_cast<device const half*>(a.p[5]);
        for (int d = int(tid); d < D; d += int(nt)) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

template <int D_CONST>
kernel void bkv_materialize_wht4_t(
    constant BasinArgs& a [[buffer(0)]],
    uint gx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2];
    const int row0 = a.n[4], count = a.n[5], flushed_rows = a.n[6], tail_slot = a.n[7];
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const int item = int(gx) * 8 + int(warp_id);
    const int total_items = count * H_kv;
    if (item >= total_items) return;

    const int r = item / H_kv;
    const int h = item - r * H_kv;
    const int log_row = row0 + r;
    const long dst_off = long(item) * long(D_CONST);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    if (log_row < flushed_rows) {
        constexpr int DH = D_CONST / 2;
        const int blk = log_row / B;
        const int off = log_row - blk * B;
        const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
        if (bidx < 0) return;
        const long src_base = (bidx * long(B) + long(off)) * long(DH);
        device const uchar* sk    = static_cast<device const uchar*>(a.p[0]) + src_base;
        device const uchar* sv    = static_cast<device const uchar*>(a.p[1]) + src_base;
        device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
        device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
        device const float* signs  = static_cast<device const float*>(a.p[8]);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * long(B) + long(off)], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * long(B) + long(off)], signs, dst_v + dst_off, lane);
    } else {
        const int off = log_row - flushed_rows;
        const long hot_row = long(tail_slot) * long(B) + long(off);
        const long src_off = (hot_row * long(H_kv) + long(h)) * long(D_CONST);
        device const half* hot_k = static_cast<device const half*>(a.p[4]);
        device const half* hot_v = static_cast<device const half*>(a.p[5]);
        for (int d = int(lane); d < D_CONST; d += 32) {
            dst_k[dst_off + d] = hot_k[src_off + d];
            dst_v[dst_off + d] = hot_v[src_off + d];
        }
    }
}

#define INST_MATERIALIZE_WHT4(D) \
    template [[host_name("bkv_materialize_wht4_" #D)]] kernel decltype(bkv_materialize_wht4_t<D>) bkv_materialize_wht4_t<D>;
INST_MATERIALIZE_WHT4(64)
INST_MATERIALIZE_WHT4(128)
INST_MATERIALIZE_WHT4(192)
INST_MATERIALIZE_WHT4(256)
INST_MATERIALIZE_WHT4(320)
INST_MATERIALIZE_WHT4(512)

// ---- 7b. Materialize Selected Flushed Logical Blocks block_ids[0..n_blocks) -> Contiguous NHD FP16 ----

kernel void bkv_materialize_blocks_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 shape [[threads_per_threadgroup]]
) {
    const uint nt = shape.x;
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2], D = a.n[3];
    const int n_blocks = a.n[4], flushed_blks = a.n[5];
    const int r = int(group.x);
    const int h = int(group.y);
    const int count = n_blocks * B;
    if (r >= count || h >= H_kv) return;

    const int out_blk = r / B;
    const int off = r - out_blk * B;
    device const int* block_ids = static_cast<device const int*>(a.p[4]);
    const int blk = block_ids[out_blk];
    if (blk < 0 || blk >= flushed_blks) return;

    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;

    const long dst_off = (long(r) * long(H_kv) + long(h)) * long(D);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    const long src_base = (bidx * long(B) + long(off)) * long(D);
    device const char*  cpu_k  = static_cast<device const char*>(a.p[0]);
    device const char*  cpu_v  = static_cast<device const char*>(a.p[1]);
    device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
    device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
    const float ks = cpu_sk[bidx * long(B) + long(off)];
    const float vs = cpu_sv[bidx * long(B) + long(off)];
    for (int d = int(tid); d < D; d += int(nt)) {
        dst_k[dst_off + d] = half(float(cpu_k[src_base + d]) * ks);
        dst_v[dst_off + d] = half(float(cpu_v[src_base + d]) * vs);
    }
}

template <int D_CONST>
kernel void bkv_materialize_blocks_wht4_t(
    constant BasinArgs& a [[buffer(0)]],
    uint gx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2];
    const int n_blocks = a.n[4], flushed_blks = a.n[5];
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const int item = int(gx) * 8 + int(warp_id);
    const int total_items = n_blocks * B * H_kv;
    if (item >= total_items) return;

    const int r = item / H_kv;
    const int h = item - r * H_kv;
    const int out_blk = r / B;
    const int off = r - out_blk * B;
    device const int* block_ids = static_cast<device const int*>(a.p[4]);
    const int blk = block_ids[out_blk];
    if (blk < 0 || blk >= flushed_blks) return;

    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;

    const long dst_off = long(item) * long(D_CONST);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    constexpr int DH = D_CONST / 2;
    const long src_base = (bidx * long(B) + long(off)) * long(DH);
    device const uchar* sk     = static_cast<device const uchar*>(a.p[0]) + src_base;
    device const uchar* sv     = static_cast<device const uchar*>(a.p[1]) + src_base;
    device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
    device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
    device const float* signs  = static_cast<device const float*>(a.p[8]);
    dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * long(B) + long(off)], signs, dst_k + dst_off, lane);
    dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * long(B) + long(off)], signs, dst_v + dst_off, lane);
}

#define INST_MATERIALIZE_BLOCKS_WHT4(D) \
    template [[host_name("bkv_materialize_blocks_wht4_" #D)]] kernel decltype(bkv_materialize_blocks_wht4_t<D>) bkv_materialize_blocks_wht4_t<D>;
INST_MATERIALIZE_BLOCKS_WHT4(64)
INST_MATERIALIZE_BLOCKS_WHT4(128)
INST_MATERIALIZE_BLOCKS_WHT4(192)
INST_MATERIALIZE_BLOCKS_WHT4(256)
INST_MATERIALIZE_BLOCKS_WHT4(320)
INST_MATERIALIZE_BLOCKS_WHT4(512)

// ---- 8. Re-seed Hot Slab from Host KV According to `gpu_to_cpu[H_kv, W]` ----

kernel void bkv_reseed_i8(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 shape [[threads_per_threadgroup]]
) {
    const uint nt = shape.x;
    const int H_kv = a.n[0], M = a.n[1], W = a.n[2], B = a.n[3], D = a.n[4], flushed_blks = a.n[5];
    const int slot = int(group.x);
    const int h    = int(group.y);
    if (slot >= W || h >= H_kv) return;

    const int blk = static_cast<device const int*>(a.p[4])[long(h) * long(W) + long(slot)];
    if (blk < 0 || blk >= flushed_blks) return;

    const long blk_elems = long(B) * long(D);
    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;
    device const char*  sk_src = static_cast<device const char*>(a.p[0])  + bidx * blk_elems;
    device const char*  sv_src = static_cast<device const char*>(a.p[1])  + bidx * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + bidx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + bidx * long(B);

    const long tok_stride = long(H_kv) * long(D);
    const long dst_base   = long(slot) * long(B) * tok_stride + long(h) * long(D);
    device half* dk = static_cast<device half*>(a.p[5]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[6]) + dst_base;
    for (long idx = long(tid); idx < blk_elems; idx += long(nt)) {
        long tok = idx / long(D), d = idx - tok * long(D);
        long off = tok * tok_stride + d;
        dk[off] = half(float(sk_src[idx]) * ks_ptr[tok]);
        dv[off] = half(float(sv_src[idx]) * vs_ptr[tok]);
    }
}

template <int D_CONST>
kernel void bkv_reseed_wht4_t(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], W = a.n[2], B = a.n[3], flushed_blks = a.n[5];
    const int slot = int(group.x);
    const int h    = int(group.y);
    if (slot >= W || h >= H_kv) return;

    const int blk = static_cast<device const int*>(a.p[4])[long(h) * long(W) + long(slot)];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int DH = D_CONST / 2;
    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + bidx * (long(B) * long(DH));
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + bidx * (long(B) * long(DH));
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + bidx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + bidx * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[7]);

    const long tok_stride = long(H_kv) * long(D_CONST);
    const long dst_base   = long(slot) * long(B) * tok_stride + long(h) * long(D_CONST);
    device half* dk = static_cast<device half*>(a.p[5]) + dst_base;
    device half* dv = static_cast<device half*>(a.p[6]) + dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk_src + long(tok) * long(DH), ks_ptr[tok],
                                                 signs, dk + long(tok) * tok_stride, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv_src + long(tok) * long(DH), vs_ptr[tok],
                                                 signs, dv + long(tok) * tok_stride, lane);
    }
}

#define INST_RESEED_WHT4(D) \
    template [[host_name("bkv_reseed_wht4_" #D)]] kernel decltype(bkv_reseed_wht4_t<D>) bkv_reseed_wht4_t<D>;
INST_RESEED_WHT4(64)
INST_RESEED_WHT4(128)
INST_RESEED_WHT4(192)
INST_RESEED_WHT4(256)
INST_RESEED_WHT4(320)
INST_RESEED_WHT4(512)

// ============================================================================
// ---- 9. Opt-in Q8_0 GPU Hot Slab Helpers & Kernels (P2-C) ----
// ============================================================================
// Layout matches strata::poly::Kvq8 (store_q8 / attend / attend_batch):
//   hot_{k,v}_q8    : char [W * B, H_kv, D]          (32-elem Q8_0 blocks along D)
//   hot_{k,v}_scale : half [W * B, H_kv, D / 32]     (1 FP16 scale = amax / 127 per 32 dims)
//   dequant(c, s)   = float(c) * float(s)

inline float2 load_q8_pair_f32(device const char* codes, device const half* scales, int d0) {
    const float sc = float(scales[d0 >> 5]);
    return float2(float(codes[d0]) * sc, float(codes[d0 + 1]) * sc);
}

inline void quantize_token_int8_from_q8_warp(
    device const char* tk_c, device const half* tk_s,
    device const char* tv_c, device const half* tv_s,
    device char* dtk, device char* dtv,
    device float* out_sk, device float* out_sv,
    int D, uint lane
) {
    float mk = 0.0f, mv = 0.0f;
    for (int d = int(lane); d < D; d += 32) {
        float fk = fabs(float(tk_c[d]) * float(tk_s[d >> 5]));
        float fv = fabs(float(tv_c[d]) * float(tv_s[d >> 5]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = warp_max_all_f32(mk);
    mv = warp_max_all_f32(mv);
    float sk = fmax(mk / 127.0f, 1e-7f);
    float sv = fmax(mv / 127.0f, 1e-7f);
    float inv_sk = 1.0f / sk;
    float inv_sv = 1.0f / sv;
    if (lane == 0u) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 && ((ulong(dtk) | ulong(dtv)) & 3ul) == 0ul) {
        int vecs = D >> 2;
        device uint* dk4 = reinterpret_cast<device uint*>(dtk);
        device uint* dv4 = reinterpret_cast<device uint*>(dtv);
        for (int v = int(lane); v < vecs; v += 32) {
            int base = v << 2;
            float ksc = float(tk_s[base >> 5]);
            float vsc = float(tv_s[base >> 5]);
            uint pk = 0u, pv = 0u;
            for (int i = 0; i < 4; ++i) {
                char ck = char(int(fmin(fmax(rint(float(tk_c[base + i]) * ksc * inv_sk), -127.0f), 127.0f)));
                char cv = char(int(fmin(fmax(rint(float(tv_c[base + i]) * vsc * inv_sv), -127.0f), 127.0f)));
                pk |= uint(uchar(ck)) << uint(i * 8);
                pv |= uint(uchar(cv)) << uint(i * 8);
            }
            dk4[v] = pk;
            dv4[v] = pv;
        }
    } else {
        for (int d = int(lane); d < D; d += 32) {
            float fk = float(tk_c[d]) * float(tk_s[d >> 5]);
            float fv = float(tv_c[d]) * float(tv_s[d >> 5]);
            dtk[d] = char(int(fmin(fmax(rint(fk * inv_sk), -127.0f), 127.0f)));
            dtv[d] = char(int(fmin(fmax(rint(fv * inv_sv), -127.0f), 127.0f)));
        }
    }
}

template <int D_CONST>
inline void quantize_vec_wht4_from_q8_warp(
    device const char* src_c, device const half* src_s,
    device const float* signs,
    device uchar* dst_packed, device float* out_scale, uint lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * int(lane);
        float2 p = load_q8_pair_f32(src_c, src_s, d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    float lm = 0.0f;
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabs(v[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmax(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0u) *out_scale = scale;
    for (int c = 0; c < C; ++c) {
        int q0 = int(fmin(fmax(rint(v[2 * c] / scale), -7.0f), 7.0f));
        int q1 = int(fmin(fmax(rint(v[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + int(lane)] = uchar(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

inline void dequantize_token_int8_to_q8_warp(
    device const char* sk_src, device const char* sv_src,
    float ks, float vs,
    device char* dk_c, device half* dk_s,
    device char* dv_c, device half* dv_s,
    int D, uint lane
) {
    const int n_groups = D >> 5;
    for (int g = 0; g < n_groups; ++g) {
        const int d = (g << 5) + int(lane);
        const float fk = float(sk_src[d]) * ks;
        const float fv = float(sv_src[d]) * vs;
        const float dk = simd_max(fabs(fk)) / 127.0f;
        const float dv = simd_max(fabs(fv)) / 127.0f;
        dk_c[d] = (dk > 0.0f) ? char(int(fmin(fmax(round(fk / dk), -127.0f), 127.0f))) : char(0);
        dv_c[d] = (dv > 0.0f) ? char(int(fmin(fmax(round(fv / dv), -127.0f), 127.0f))) : char(0);
        if (lane == 0u) {
            dk_s[g] = half(dk);
            dv_s[g] = half(dv);
        }
    }
}

// Zero-threadgroup-memory WHT-INT4 -> Q8_0 dequantizer:
// After warp_wht_inplace<D_CONST>, chunk c has lanes 0..15 holding dims c*64+[0..31] (group 2*c)
// and lanes 16..31 holding dims c*64+[32..63] (group 2*c+1), so 4 xor shuffles (8,4,2,1) compute
// exact per-32-element group amax in registers.
template <int D_CONST>
inline void dequantize_vec_wht4_to_q8_warp(
    device const uchar* src_packed, float scale, device const float* signs,
    device char* dst_c, device half* dst_s, uint lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    for (int c = 0; c < C; ++c) {
        uchar b = src_packed[c * 32 + int(lane)];
        v[2 * c]     = float(int(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = float(int((b >> 4) & 0xFu) - 8) * scale;
    }
    warp_wht_inplace<D_CONST>(v, lane);
    for (int c = 0; c < C; ++c) {
        const int d0 = c * 64 + 2 * int(lane);
        const float2 s = load_pair_f32<float>(signs + d0);
        const float x0 = v[2 * c] * s.x;
        const float x1 = v[2 * c + 1] * s.y;
        float m = fmax(fabs(x0), fabs(x1));
        for (ushort off = 8; off > 0; off >>= 1) {
            float o = simd_shuffle_xor(m, off);
            if (isnan(o) || o > m) m = o;
        }
        const float d = m / 127.0f;
        dst_c[d0]     = (d > 0.0f) ? char(int(fmin(fmax(round(x0 / d), -127.0f), 127.0f))) : char(0);
        dst_c[d0 + 1] = (d > 0.0f) ? char(int(fmin(fmax(round(x1 / d), -127.0f), 127.0f))) : char(0);
        if ((lane & 15u) == 0u) {
            dst_s[2 * c + int(lane >> 4u)] = half(d);
        }
    }
}

template <int D_CONST>
inline void seal_sphere_block_from_q8_warp(
    device const char* k_blk_c, device const half* k_blk_s,
    long tok_stride, long sc_tok_stride,
    device const float* signs, int B, int rope_dim,
    device uchar* dst_packed, device float* dst_scale, device half* dst_radii,
    uint lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;

    for (int t = 0; t < B; ++t) {
        device const char* row_c = k_blk_c + long(t) * tok_stride;
        device const half* row_s = k_blk_s + long(t) * sc_tok_stride;
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * int(lane);
            float2 p = load_q8_pair_f32(row_c, row_s, d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }
    const float inv_B = 1.0f / float(B);
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_B;

    float max_sq_rope = 0.0f, max_sq_nope = 0.0f;
    if (B > 1) {
        for (int t = 0; t < B; ++t) {
            device const char* row_c = k_blk_c + long(t) * tok_stride;
            device const half* row_s = k_blk_s + long(t) * sc_tok_stride;
            float sr = 0.0f, sn = 0.0f;
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * int(lane);
                float2 p = load_q8_pair_f32(row_c, row_s, d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) sr = fma(df0, df0, sr);
                else sn = fma(df0, df0, sn);
                if (d0 + 1 < rope_dim) sr = fma(df1, df1, sr);
                else sn = fma(df1, df1, sn);
            }
            sr = warp_sum_f32(sr);
            sn = warp_sum_f32(sn);
            if (lane == 0u) {
                if (isnan(sr) || sr > max_sq_rope) max_sq_rope = sr;
                if (isnan(sn) || sn > max_sq_nope) max_sq_nope = sn;
            }
        }
    }
    if (lane == 0u) {
        dst_radii[0] = half(fmin(fmax(sqrt(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = half(fmin(fmax(sqrt(max_sq_nope), 0.0f), 65504.0f));
    }

    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * int(lane);
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }
    warp_wht_inplace<D_CONST>(mu, lane);
    float lm = 0.0f;
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabs(mu[i]);
        if (isnan(a) || a > lm) lm = a;
    }
    float scale = fmax(warp_max_all_f32(lm) / 7.0f, 1e-30f);
    if (lane == 0u) *dst_scale = scale;
    for (int c = 0; c < C; ++c) {
        int q0 = int(fmin(fmax(rint(mu[2 * c] / scale), -7.0f), 7.0f));
        int q1 = int(fmin(fmax(rint(mu[2 * c + 1] / scale), -7.0f), 7.0f));
        dst_packed[c * 32 + int(lane)] = uchar(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

// ---- 9a. Q8_0 Row Copy / Dequant / Zero / Tail Extrema Kernels ----

template <typename IN_T>
kernel void bkv_copy_to_q8_rows_t(
    constant BasinArgs& a [[buffer(0)]],
    uint gx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const long g = long(gx) * 8L + long(warp_id);
    if (g >= a.i64[2]) return;

    const long row_groups = long(a.n[0] >> 5);
    const long src_g = a.i64[0] * row_groups + g;
    const long dst_g = a.i64[1] * row_groups + g;
    const long src_i = (src_g << 5) + long(lane);
    const long dst_i = (dst_g << 5) + long(lane);

    const float fk = to_f32(static_cast<device const IN_T*>(a.p[0])[src_i]);
    const float fv = to_f32(static_cast<device const IN_T*>(a.p[1])[src_i]);
    const float dk = simd_max(fabs(fk)) / 127.0f;
    const float dv = simd_max(fabs(fv)) / 127.0f;

    static_cast<device char*>(a.p[2])[dst_i] = (dk > 0.0f) ? char(int(fmin(fmax(round(fk / dk), -127.0f), 127.0f))) : char(0);
    static_cast<device char*>(a.p[3])[dst_i] = (dv > 0.0f) ? char(int(fmin(fmax(round(fv / dv), -127.0f), 127.0f))) : char(0);
    if (lane == 0u) {
        static_cast<device half*>(a.p[4])[dst_g] = half(dk);
        static_cast<device half*>(a.p[5])[dst_g] = half(dv);
    }
}

template [[host_name("bkv_copy_f32_to_q8_rows")]] kernel decltype(bkv_copy_to_q8_rows_t<float>) bkv_copy_to_q8_rows_t<float>;
template [[host_name("bkv_copy_f16_to_q8_rows")]] kernel decltype(bkv_copy_to_q8_rows_t<half>)  bkv_copy_to_q8_rows_t<half>;

kernel void bkv_dequant_q8_to_f16_rows(
    constant BasinArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    const long idx = long(gid);
    if (idx >= a.i64[2]) return;
    const long row_elems = long(a.n[0]);
    const long src_i = a.i64[0] * row_elems + idx;
    const long dst_i = a.i64[1] * row_elems + idx;
    const long src_g = src_i >> 5;
    device const char* kc = static_cast<device const char*>(a.p[0]);
    device const char* vc = static_cast<device const char*>(a.p[1]);
    device const half* ks = static_cast<device const half*>(a.p[2]);
    device const half* vs = static_cast<device const half*>(a.p[3]);
    static_cast<device half*>(a.p[4])[dst_i] = half(float(kc[src_i]) * float(ks[src_g]));
    static_cast<device half*>(a.p[5])[dst_i] = half(float(vc[src_i]) * float(vs[src_g]));
}

kernel void bkv_zero_q8_rows(
    constant BasinArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    const long idx = long(gid);
    if (idx >= a.i64[1]) return;
    const long dst_i = a.i64[0] * long(a.n[0]) + idx;
    static_cast<device char*>(a.p[0])[dst_i] = char(0);
    static_cast<device char*>(a.p[1])[dst_i] = char(0);
    if ((idx & 31L) == 0L) {
        const long dst_g = dst_i >> 5;
        static_cast<device half*>(a.p[2])[dst_g] = half(0.0f);
        static_cast<device half*>(a.p[3])[dst_g] = half(0.0f);
    }
}

kernel void bkv_recompute_tail_extrema_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    const int H_kv = a.n[0];
    const int B    = a.n[1];
    const int D    = a.n[2];
    const int slot = a.n[3];
    const int valid_toks = a.n[4];
    const long total = long(H_kv) * long(D);
    const long idx = long(gid);
    if (idx >= total) return;

    device const char* hot_k_q8    = static_cast<device const char*>(a.p[0]);
    device const half* hot_k_scale = static_cast<device const half*>(a.p[1]);
    device float* tail_k_min       = static_cast<device float*>(a.p[2]);
    device float* tail_k_max       = static_cast<device float*>(a.p[3]);
    if (valid_toks <= 0) {
        tail_k_min[idx] = 0.0f;
        tail_k_max[idx] = 0.0f;
        return;
    }
    const int h = int(idx / long(D));
    const int d = int(idx - long(h) * long(D));
    const int nb_head = D >> 5;
    const long tok_stride    = long(H_kv) * long(D);
    const long sc_tok_stride = long(H_kv) * long(nb_head);
    const long base    = long(slot) * long(B) * tok_stride + long(h) * long(D) + long(d);
    const long sc_base = long(slot) * long(B) * sc_tok_stride + long(h) * long(nb_head) + long(d >> 5);
    float mn = float(hot_k_q8[base]) * float(hot_k_scale[sc_base]);
    float mx = mn;
    for (int t = 1; t < valid_toks; ++t) {
        float f = float(hot_k_q8[base + long(t) * tok_stride]) * float(hot_k_scale[sc_base + long(t) * sc_tok_stride]);
        mn = fmin(mn, f);
        mx = fmax(mx, f);
    }
    tail_k_min[idx] = mn;
    tail_k_max[idx] = mx;
}

// ---- 9b. Q8_0 Single-Token Decode Append (Graph-Safe & Eager) ----

kernel void bkv_append_decode_token_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt  [[threads_per_threadgroup]]
) {
    const int static_pos  = a.n[0];
    const int H_kv        = a.n[1];
    const int W           = a.n[2];
    const int M           = a.n[3];
    const int B           = a.n[4];
    const int D           = a.n[5];
    const int max_seq_len = a.n[6];
    const long static_step = a.i64[0];

    device const long* d_pos_ptr  = static_cast<device const long*>(a.p[9]);
    device int*        d_seq_len  = static_cast<device int*>(a.p[10]);
    device const long* d_step_ptr = static_cast<device const long*>(a.p[11]);
    device long*       d_eff_pos  = static_cast<device long*>(a.p[12]);

    int pos = static_pos;
    if (d_pos_ptr != nullptr) pos = int(*d_pos_ptr);
    else if (static_pos < 0 && d_seq_len != nullptr) pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    long step = (d_step_ptr != nullptr) ? (*d_step_ptr) : static_step;

    const int blk = pos / B;
    const int off = pos - blk * B;
    const int dst_slot = (blk < W) ? blk : (W - 1);
    const int dst_row  = dst_slot * B + off;
    const long total      = long(H_kv) * long(D);
    const int  n_groups   = int(total >> 5);
    const long row_off    = long(dst_row) * total;
    const long sc_row_off = long(dst_row) * long(n_groups);

    device char*  hot_k_q8    = static_cast<device char*>(a.p[0]);
    device char*  hot_v_q8    = static_cast<device char*>(a.p[1]);
    device float* tail_k_min  = static_cast<device float*>(a.p[2]);
    device float* tail_k_max  = static_cast<device float*>(a.p[3]);
    device int*   gpu_to_cpu  = static_cast<device int*>(a.p[4]);
    device int*   cpu_to_gpu  = static_cast<device int*>(a.p[5]);
    device long*  last_selected_step = static_cast<device long*>(a.p[6]);
    device const float* k_new = static_cast<device const float*>(a.p[7]);
    device const float* v_new = static_cast<device const float*>(a.p[8]);
    device half*  hot_k_scale = static_cast<device half*>(a.p[13]);
    device half*  hot_v_scale = static_cast<device half*>(a.p[14]);

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const int  n_warps = int(nt >> 5u);

    for (int g = int(warp_id); g < n_groups; g += n_warps) {
        const long idx = (long(g) << 5) + long(lane);
        const float fk = k_new[idx];
        const float fv = v_new[idx];
        const float dk = simd_max(fabs(fk)) / 127.0f;
        const float dv = simd_max(fabs(fv)) / 127.0f;
        const half  sk = half(dk);
        const half  sv = half(dv);
        const char  ck = (dk > 0.0f) ? char(int(fmin(fmax(round(fk / dk), -127.0f), 127.0f))) : char(0);
        const char  cv = (dv > 0.0f) ? char(int(fmin(fmax(round(fv / dv), -127.0f), 127.0f))) : char(0);
        hot_k_q8[row_off + idx] = ck;
        hot_v_q8[row_off + idx] = cv;
        if (lane == 0u) {
            hot_k_scale[sc_row_off + long(g)] = sk;
            hot_v_scale[sc_row_off + long(g)] = sv;
        }
        if (tail_k_min != nullptr) {
            const float f = float(ck) * float(sk);
            if (off == 0) {
                tail_k_min[idx] = f;
                tail_k_max[idx] = f;
            } else {
                tail_k_min[idx] = fmin(tail_k_min[idx], f);
                tail_k_max[idx] = fmax(tail_k_max[idx], f);
            }
        }
    }
    if (off == 0) {
        for (int h = int(tid); h < H_kv; h += int(nt)) {
            rebind_slot(gpu_to_cpu + long(h) * long(W),
                        cpu_to_gpu + long(h) * long(M), W, M, dst_slot, blk);
            last_selected_step[long(h) * long(W) + dst_slot] = step;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (d_seq_len) *d_seq_len = pos + 1;
        if (d_eff_pos) *d_eff_pos = long(dst_row);
    }
}

// ---- 9c. Q8_0 UVA & Staged Host KV -> GPU Hot Slab Gather ----

kernel void bkv_uva_gather_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], C = a.n[1], M = a.n[2], W = a.n[3], B = a.n[4], D = a.n[5];
    const int task = int(task_u);
    device const uchar* valid = static_cast<device const uchar*>(a.p[8]);
    if (task >= H_kv * C || valid[task] == 0) return;

    const int h  = task / C;
    const int sb = static_cast<device const int*>(a.p[6])[task];
    const int ds = static_cast<device const int*>(a.p[7])[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    const long blk_elems = long(B) * long(D);
    const long src_idx = bkv_cold_idx(a, h, sb, H_kv, M);
    if (src_idx < 0) return;
    device const char*  sk_src = static_cast<device const char*>(a.p[0])  + src_idx * blk_elems;
    device const char*  sv_src = static_cast<device const char*>(a.p[1])  + src_idx * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + src_idx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + src_idx * long(B);

    const int  nb_head       = D >> 5;
    const long tok_stride    = long(H_kv) * long(D);
    const long sc_tok_stride = long(H_kv) * long(nb_head);
    const long dst_base      = long(ds) * long(B) * tok_stride + long(h) * long(D);
    const long sc_dst_base   = long(ds) * long(B) * sc_tok_stride + long(h) * long(nb_head);
    device char* dk_c = static_cast<device char*>(a.p[4])  + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[5])  + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[10]) + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[11]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + long(tok) * long(D), sv_src + long(tok) * long(D),
            ks_ptr[tok], vs_ptr[tok],
            dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride,
            dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride,
            D, lane);
    }
}

template <int D_CONST>
kernel void bkv_uva_gather_wht4_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], C = a.n[1], M = a.n[2], W = a.n[3], B = a.n[4];
    const int task = int(task_u);
    device const uchar* valid = static_cast<device const uchar*>(a.p[8]);
    if (task >= H_kv * C || valid[task] == 0) return;

    const int h  = task / C;
    const int sb = static_cast<device const int*>(a.p[6])[task];
    const int ds = static_cast<device const int*>(a.p[7])[task];
    if (h >= H_kv || sb < 0 || sb >= M || ds < 0 || ds >= W) return;

    constexpr int D_HALF  = D_CONST / 2;
    constexpr int NB_HEAD = D_CONST / 32;
    const long blk_bytes = long(B) * long(D_HALF);
    const long src_idx = bkv_cold_idx(a, h, sb, H_kv, M);
    if (src_idx < 0) return;
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + src_idx * blk_bytes;
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + src_idx * blk_bytes;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + src_idx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + src_idx * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[9]);

    const long tok_stride    = long(H_kv) * long(D_CONST);
    const long sc_tok_stride = long(H_kv) * long(NB_HEAD);
    const long dst_base      = long(ds) * long(B) * tok_stride + long(h) * long(D_CONST);
    const long sc_dst_base   = long(ds) * long(B) * sc_tok_stride + long(h) * long(NB_HEAD);
    device char* dk_c = static_cast<device char*>(a.p[4])  + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[5])  + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[10]) + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[11]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sk_src + long(tok) * long(D_HALF), ks_ptr[tok], signs,
                                                dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sv_src + long(tok) * long(D_HALF), vs_ptr[tok], signs,
                                                dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride, lane);
    }
}

#define INST_UVA_GATHER_WHT4_Q8(D) \
    template [[host_name("bkv_uva_gather_wht4_q8_" #D)]] kernel decltype(bkv_uva_gather_wht4_q8_t<D>) bkv_uva_gather_wht4_q8_t<D>;
INST_UVA_GATHER_WHT4_Q8(64)
INST_UVA_GATHER_WHT4_Q8(128)
INST_UVA_GATHER_WHT4_Q8(192)
INST_UVA_GATHER_WHT4_Q8(256)
INST_UVA_GATHER_WHT4_Q8(320)
INST_UVA_GATHER_WHT4_Q8(512)

kernel void bkv_staged_gather_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int n_valid = a.n[0], H_kv = a.n[1], W = a.n[2], B = a.n[3], D = a.n[4];
    const int task = int(task_u);
    if (task >= n_valid) return;
    const int h  = static_cast<device const int*>(a.p[4])[task];
    const int ds = static_cast<device const int*>(a.p[5])[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    const long blk_elems = long(B) * long(D);
    device const char*  sk_src = static_cast<device const char*>(a.p[0])  + long(task) * blk_elems;
    device const char*  sv_src = static_cast<device const char*>(a.p[1])  + long(task) * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + long(task) * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + long(task) * long(B);

    const int  nb_head       = D >> 5;
    const long tok_stride    = long(H_kv) * long(D);
    const long sc_tok_stride = long(H_kv) * long(nb_head);
    const long dst_base      = long(ds) * long(B) * tok_stride + long(h) * long(D);
    const long sc_dst_base   = long(ds) * long(B) * sc_tok_stride + long(h) * long(nb_head);
    device char* dk_c = static_cast<device char*>(a.p[6])  + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[7])  + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[9])  + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[10]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + long(tok) * long(D), sv_src + long(tok) * long(D),
            ks_ptr[tok], vs_ptr[tok],
            dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride,
            dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride,
            D, lane);
    }
}

template <int D_CONST>
kernel void bkv_staged_gather_wht4_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint task_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int n_valid = a.n[0], H_kv = a.n[1], W = a.n[2], B = a.n[3];
    const int task = int(task_u);
    if (task >= n_valid) return;
    const int h  = static_cast<device const int*>(a.p[4])[task];
    const int ds = static_cast<device const int*>(a.p[5])[task];
    if (h < 0 || h >= H_kv || ds < 0 || ds >= W) return;

    constexpr int D_HALF  = D_CONST / 2;
    constexpr int NB_HEAD = D_CONST / 32;
    const long blk_bytes = long(B) * long(D_HALF);
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + long(task) * blk_bytes;
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + long(task) * blk_bytes;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + long(task) * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + long(task) * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[8]);

    const long tok_stride    = long(H_kv) * long(D_CONST);
    const long sc_tok_stride = long(H_kv) * long(NB_HEAD);
    const long dst_base      = long(ds) * long(B) * tok_stride + long(h) * long(D_CONST);
    const long sc_dst_base   = long(ds) * long(B) * sc_tok_stride + long(h) * long(NB_HEAD);
    device char* dk_c = static_cast<device char*>(a.p[6])  + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[7])  + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[9])  + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[10]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sk_src + long(tok) * long(D_HALF), ks_ptr[tok], signs,
                                                dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sv_src + long(tok) * long(D_HALF), vs_ptr[tok], signs,
                                                dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride, lane);
    }
}

#define INST_STAGED_GATHER_WHT4_Q8(D) \
    template [[host_name("bkv_staged_gather_wht4_q8_" #D)]] kernel decltype(bkv_staged_gather_wht4_q8_t<D>) bkv_staged_gather_wht4_q8_t<D>;
INST_STAGED_GATHER_WHT4_Q8(64)
INST_STAGED_GATHER_WHT4_Q8(128)
INST_STAGED_GATHER_WHT4_Q8(192)
INST_STAGED_GATHER_WHT4_Q8(256)
INST_STAGED_GATHER_WHT4_Q8(320)
INST_STAGED_GATHER_WHT4_Q8(512)

// ---- 9d. Q8_0 1-Launch Block-Boundary Flush + Ring Rotate + Seal + Zero + Rebind ----
// Note: a.p[16]=hot_k_scale, a.p[17]=hot_v_scale, a.p[18]=(d_pos_ptr if a.n[14]!=0 else d_seq_len_ptr),
// a.p[19]=d_step_ptr so all pointers fit inside the 20-pointer BasinArgs budget.

kernel void bkv_flush_rotate_seal_quest_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], W = a.n[1], M = a.n[2], B = a.n[3], D = a.n[4];
    const int max_seq_len = a.n[6], local_blocks = a.n[7], lstart = a.n[8];
    const int cpu_M = a.n[9], cpu_dst_blk = a.n[10], static_pos = a.n[11];
    const bool pos_is_i64 = (a.n[14] != 0);
    long step = a.i64[0];

    const int h = int(h_u);
    if (h >= H_kv) return;

    device const long* d_step_ptr = static_cast<device const long*>(a.p[19]);

    int pos = static_pos;
    if (a.p[18] != nullptr) {
        pos = pos_is_i64 ? int(*static_cast<device const long*>(a.p[18]))
                         : (*static_cast<device const int*>(a.p[18]));
    }
    if (pos <= 0 || pos >= max_seq_len) return;
    const int new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int prev_blk  = new_blk - 1;
    const int prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    if (new_blk > W) {
        device const int* g2c_chk = static_cast<device const int*>(a.p[6]) + long(h) * long(W);
        if (g2c_chk[new_slot] == new_blk) return;
    }
    const int ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    const uint warp_id        = tid >> 5u;
    const uint lane           = tid & 31u;
    const int  nb_head        = D >> 5;
    const long tok_stride     = long(H_kv) * long(D);
    const long slot_stride    = long(B) * tok_stride;
    const long head_off       = long(h) * long(D);
    const long blk_elems      = long(B) * long(D);
    const long sc_tok_stride  = long(H_kv) * long(nb_head);
    const long sc_slot_stride = long(B) * sc_tok_stride;
    const long sc_head_off    = long(h) * long(nb_head);
    const long blk_scales     = long(B) * long(nb_head);

    device char* hot_k_q8    = static_cast<device char*>(a.p[0]);
    device char* hot_v_q8    = static_cast<device char*>(a.p[1]);
    device half* hot_k_scale = static_cast<device half*>(a.p[16]);
    device half* hot_v_scale = static_cast<device half*>(a.p[17]);

    // 1) Quantize & flush prev_slot -> host KV
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const long src_base    = long(prev_slot) * slot_stride + head_off;
        const long sc_src_base = long(prev_slot) * sc_slot_stride + sc_head_off;
        const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
        device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * blk_elems;
        device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * blk_elems;
        for (int t = int(warp_id); t < B; t += 8) {
            quantize_token_int8_from_q8_warp(
                hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
                hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
                dk + long(t) * long(D), dv + long(t) * long(D),
                sk_ptr + t, sv_ptr + t, D, lane);
        }
    }

    // 2) Copy prev_slot -> ring_slot (codes + scales)
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const long src_base    = long(prev_slot) * slot_stride + head_off;
        const long dst_base    = long(ring_slot) * slot_stride + head_off;
        const long sc_src_base = long(prev_slot) * sc_slot_stride + sc_head_off;
        const long sc_dst_base = long(ring_slot) * sc_slot_stride + sc_head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D), d = idx - t * long(D);
            long off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = hot_k_q8[src_base + off];
            hot_v_q8[dst_base + off] = hot_v_q8[src_base + off];
        }
        for (long idx = long(tid); idx < blk_scales; idx += 256L) {
            long t = idx / long(nb_head), g = idx - t * long(nb_head);
            long off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = hot_k_scale[sc_src_base + off];
            hot_v_scale[sc_dst_base + off] = hot_v_scale[sc_src_base + off];
        }
    }

    // 3) Seal completed block into Quest INT8 GPU index
    device const float* tail_k_min = static_cast<device const float*>(a.p[9]);
    device const float* tail_k_max = static_cast<device const float*>(a.p[10]);
    device char*  idx_k_min = static_cast<device char*>(a.p[11]);
    device char*  idx_k_max = static_cast<device char*>(a.p[12]);
    device float* idx_smin  = static_cast<device float*>(a.p[13]);
    device float* idx_smax  = static_cast<device float*>(a.p[14]);
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        const long bidx = long(h) * long(M) + long(prev_blk);
        seal_quest_int8_head_dev(
            tail_k_min + long(h) * long(D), tail_k_max + long(h) * long(D),
            idx_k_min + bidx * long(D), idx_k_max + bidx * long(D),
            idx_smin + bidx, idx_smax + bidx, D, warp_id, lane);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 4) Zero new_slot (codes + scales)
    if (new_slot >= 0 && new_slot < W) {
        const long dst_base    = long(new_slot) * slot_stride + head_off;
        const long sc_dst_base = long(new_slot) * sc_slot_stride + sc_head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D), d = idx - t * long(D);
            long off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = char(0);
            hot_v_q8[dst_base + off] = char(0);
        }
        const half zh = half(0.0f);
        for (long idx = long(tid); idx < blk_scales; idx += 256L) {
            long t = idx / long(nb_head), g = idx - t * long(nb_head);
            long off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = zh;
            hot_v_scale[sc_dst_base + off] = zh;
        }
    }

    // 5) Rebind page tables
    if (tid == 0u) {
        device int*  g2c = static_cast<device int*>(a.p[6]) + long(h) * long(W);
        device int*  c2g = static_cast<device int*>(a.p[7]) + long(h) * long(M);
        device long* lrs = static_cast<device long*>(a.p[8]) + long(h) * long(W);
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

template <int D_CONST>
kernel void bkv_flush_rotate_seal_wht_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], W = a.n[1], M = a.n[2], B = a.n[3], rope_dim = a.n[5];
    const int max_seq_len = a.n[6], local_blocks = a.n[7], lstart = a.n[8];
    const int cpu_M = a.n[9], cpu_dst_blk = a.n[10], static_pos = a.n[11];
    const bool is_sphere  = (a.n[12] != 0);
    const bool is_wht4    = (a.n[13] != 0);
    const bool pos_is_i64 = (a.n[14] != 0);
    long step = a.i64[0];

    const int h = int(h_u);
    if (h >= H_kv) return;

    device const long* d_step_ptr = static_cast<device const long*>(a.p[19]);

    int pos = static_pos;
    if (a.p[18] != nullptr) {
        pos = pos_is_i64 ? int(*static_cast<device const long*>(a.p[18]))
                         : (*static_cast<device const int*>(a.p[18]));
    }
    if (pos <= 0 || pos >= max_seq_len) return;
    const int new_blk = pos / B;
    if (pos != new_blk * B) return;
    if (d_step_ptr != nullptr) step = *d_step_ptr;

    const int prev_blk  = new_blk - 1;
    const int prev_slot = (new_blk < W) ? prev_blk : (W - 1);
    const int new_slot  = (new_blk < W) ? new_blk  : (W - 1);
    if (new_blk > W) {
        device const int* g2c_chk = static_cast<device const int*>(a.p[6]) + long(h) * long(W);
        if (g2c_chk[new_slot] == new_blk) return;
    }
    const int ring_slot = (new_blk < W) ? -1 : canonical_ring_slot(prev_blk, lstart, local_blocks);
    const int host_blk  = (cpu_dst_blk >= 0) ? cpu_dst_blk : prev_blk;

    constexpr int NB_HEAD = D_CONST / 32;
    const uint warp_id        = tid >> 5u;
    const uint lane           = tid & 31u;
    const long tok_stride     = long(H_kv) * long(D_CONST);
    const long slot_stride    = long(B) * tok_stride;
    const long head_off       = long(h) * long(D_CONST);
    const long blk_elems      = long(B) * long(D_CONST);
    const long sc_tok_stride  = long(H_kv) * long(NB_HEAD);
    const long sc_slot_stride = long(B) * sc_tok_stride;
    const long sc_head_off    = long(h) * long(NB_HEAD);
    const long blk_scales     = long(B) * long(NB_HEAD);

    device char* hot_k_q8         = static_cast<device char*>(a.p[0]);
    device char* hot_v_q8         = static_cast<device char*>(a.p[1]);
    device half* hot_k_scale      = static_cast<device half*>(a.p[16]);
    device half* hot_v_scale      = static_cast<device half*>(a.p[17]);
    device const float* wht_signs = static_cast<device const float*>(a.p[15]);

    // 1) Quantize & flush prev_slot -> host KV
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M && host_blk >= 0 && host_blk < cpu_M) {
        const long src_base    = long(prev_slot) * slot_stride + head_off;
        const long sc_src_base = long(prev_slot) * sc_slot_stride + sc_head_off;
        const long dst_blk_idx = long(h) * long(cpu_M) + long(host_blk);
        device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
        device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
        if (is_wht4) {
            constexpr int DH = D_CONST / 2;
            device uchar* dk = static_cast<device uchar*>(a.p[2]) + dst_blk_idx * (long(B) * long(DH));
            device uchar* dv = static_cast<device uchar*>(a.p[3]) + dst_blk_idx * (long(B) * long(DH));
            for (int t = int(warp_id); t < B; t += 8) {
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
                    wht_signs, dk + long(t) * long(DH), sk_ptr + t, lane);
                quantize_vec_wht4_from_q8_warp<D_CONST>(
                    hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
                    wht_signs, dv + long(t) * long(DH), sv_ptr + t, lane);
            }
        } else {
            device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * blk_elems;
            device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * blk_elems;
            for (int t = int(warp_id); t < B; t += 8) {
                quantize_token_int8_from_q8_warp(
                    hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
                    hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
                    dk + long(t) * long(D_CONST), dv + long(t) * long(D_CONST),
                    sk_ptr + t, sv_ptr + t, D_CONST, lane);
            }
        }
    }

    // 2) Copy prev_slot -> ring_slot (codes + scales)
    if (ring_slot >= 0 && ring_slot < W && ring_slot != prev_slot) {
        const long src_base    = long(prev_slot) * slot_stride + head_off;
        const long dst_base    = long(ring_slot) * slot_stride + head_off;
        const long sc_src_base = long(prev_slot) * sc_slot_stride + sc_head_off;
        const long sc_dst_base = long(ring_slot) * sc_slot_stride + sc_head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D_CONST), d = idx - t * long(D_CONST);
            long off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = hot_k_q8[src_base + off];
            hot_v_q8[dst_base + off] = hot_v_q8[src_base + off];
        }
        for (long idx = long(tid); idx < blk_scales; idx += 256L) {
            long t = idx / long(NB_HEAD), g = idx - t * long(NB_HEAD);
            long off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = hot_k_scale[sc_src_base + off];
            hot_v_scale[sc_dst_base + off] = hot_v_scale[sc_src_base + off];
        }
    }

    // 3) Seal completed block into GPU index (BEFORE zeroing new_slot!)
    if (is_sphere) {
        device uchar* sp_packed = static_cast<device uchar*>(a.p[9]);
        if (sp_packed != nullptr && warp_id == 0u && prev_slot >= 0 && prev_blk >= 0 && prev_blk < M) {
            const long src_base    = long(prev_slot) * slot_stride + head_off;
            const long sc_src_base = long(prev_slot) * sc_slot_stride + sc_head_off;
            const long bidx = long(h) * long(M) + long(prev_blk);
            device float* sp_scale  = static_cast<device float*>(a.p[10]);
            device half*  sp_radii  = static_cast<device half*>(a.p[11]);
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sp_packed + bidx * long(D_CONST / 2), sp_scale + bidx, sp_radii + bidx * 2L, lane);
        }
    } else {
        device const float* tail_k_min = static_cast<device const float*>(a.p[9]);
        device const float* tail_k_max = static_cast<device const float*>(a.p[10]);
        device char*  idx_k_min = static_cast<device char*>(a.p[11]);
        device char*  idx_k_max = static_cast<device char*>(a.p[12]);
        device float* idx_smin  = static_cast<device float*>(a.p[13]);
        device float* idx_smax  = static_cast<device float*>(a.p[14]);
        if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
            const long bidx = long(h) * long(M) + long(prev_blk);
            seal_quest_int8_head_dev(
                tail_k_min + long(h) * long(D_CONST), tail_k_max + long(h) * long(D_CONST),
                idx_k_min + bidx * long(D_CONST), idx_k_max + bidx * long(D_CONST),
                idx_smin + bidx, idx_smax + bidx, D_CONST, warp_id, lane);
        }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 4) Zero new_slot (codes + scales)
    if (new_slot >= 0 && new_slot < W) {
        const long dst_base    = long(new_slot) * slot_stride + head_off;
        const long sc_dst_base = long(new_slot) * sc_slot_stride + sc_head_off;
        for (long idx = long(tid); idx < blk_elems; idx += 256L) {
            long t = idx / long(D_CONST), d = idx - t * long(D_CONST);
            long off = t * tok_stride + d;
            hot_k_q8[dst_base + off] = char(0);
            hot_v_q8[dst_base + off] = char(0);
        }
        const half zh = half(0.0f);
        for (long idx = long(tid); idx < blk_scales; idx += 256L) {
            long t = idx / long(NB_HEAD), g = idx - t * long(NB_HEAD);
            long off = t * sc_tok_stride + g;
            hot_k_scale[sc_dst_base + off] = zh;
            hot_v_scale[sc_dst_base + off] = zh;
        }
    }

    // 5) Rebind page tables
    if (tid == 0u) {
        device int*  g2c = static_cast<device int*>(a.p[6]) + long(h) * long(W);
        device int*  c2g = static_cast<device int*>(a.p[7]) + long(h) * long(M);
        device long* lrs = static_cast<device long*>(a.p[8]) + long(h) * long(W);
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

#define INST_FLUSH_ROTATE_WHT_Q8(D) \
    template [[host_name("bkv_flush_rotate_seal_wht_q8_" #D)]] kernel decltype(bkv_flush_rotate_seal_wht_q8_t<D>) bkv_flush_rotate_seal_wht_q8_t<D>;
INST_FLUSH_ROTATE_WHT_Q8(64)
INST_FLUSH_ROTATE_WHT_Q8(128)
INST_FLUSH_ROTATE_WHT_Q8(192)
INST_FLUSH_ROTATE_WHT_Q8(256)
INST_FLUSH_ROTATE_WHT_Q8(320)
INST_FLUSH_ROTATE_WHT_Q8(512)

// ---- 9e. Q8_0 Seal Hot Slot -> Host KV & GPU Index ----

kernel void bkv_seal_hot_slot_quest_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    threadgroup float* smem_mm [[threadgroup(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], D = a.n[4];
    const int src_slot = a.n[6], blk = a.n[7], host_blk = a.n[8];
    const int h = int(h_u);
    if (h >= H_kv) return;

    const uint warp_id       = tid >> 5u;
    const uint lane          = tid & 31u;
    const int  nb_head       = D >> 5;
    const long tok_stride    = long(H_kv) * long(D);
    const long sc_tok_stride = long(H_kv) * long(nb_head);
    const long src_base      = long(src_slot) * long(B) * tok_stride + long(h) * long(D);
    const long sc_src_base   = long(src_slot) * long(B) * sc_tok_stride + long(h) * long(nb_head);
    const long dst_blk_idx   = long(h) * long(cpu_M) + long(host_blk);

    device const char* hot_k_q8    = static_cast<device const char*>(a.p[0]);
    device const char* hot_v_q8    = static_cast<device const char*>(a.p[1]);
    device const half* hot_k_scale = static_cast<device const half*>(a.p[11]);
    device const half* hot_v_scale = static_cast<device const half*>(a.p[12]);

    device char*  dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D));
    device char*  dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D));
    device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
    device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);

    for (int t = int(warp_id); t < B; t += 8) {
        quantize_token_int8_from_q8_warp(
            hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
            hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
            dk + long(t) * long(D), dv + long(t) * long(D),
            sk_ptr + t, sv_ptr + t, D, lane);
    }

    device char* idx_k_min = static_cast<device char*>(a.p[6]);
    if (idx_k_min != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D;
        for (int d = int(tid); d < D; d += 256) {
            const long g = long(d >> 5);
            float mn = float(hot_k_q8[src_base + d]) * float(hot_k_scale[sc_src_base + g]);
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(hot_k_q8[src_base + long(t) * tok_stride + d]) *
                          float(hot_k_scale[sc_src_base + long(t) * sc_tok_stride + g]);
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const long idx_blk = long(h) * long(M) + long(blk);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D), idx_k_max + idx_blk * long(D),
                                idx_smin + idx_blk, idx_smax + idx_blk, D, warp_id, lane);
    }
}

template <int D_CONST>
kernel void bkv_seal_hot_slot_wht_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint h_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float smem_mm[2 * D_CONST];
    const int H_kv = a.n[0], M = a.n[1], cpu_M = a.n[2], B = a.n[3], rope_dim = a.n[5];
    const int src_slot = a.n[6], blk = a.n[7], host_blk = a.n[8];
    const bool is_sphere = (a.n[9] != 0);
    const bool is_wht4   = (a.n[10] != 0);
    const int h = int(h_u);
    if (h >= H_kv) return;

    constexpr int NB_HEAD = D_CONST / 32;
    const uint warp_id       = tid >> 5u;
    const uint lane          = tid & 31u;
    const long tok_stride    = long(H_kv) * long(D_CONST);
    const long sc_tok_stride = long(H_kv) * long(NB_HEAD);
    const long src_base      = long(src_slot) * long(B) * tok_stride + long(h) * long(D_CONST);
    const long sc_src_base   = long(src_slot) * long(B) * sc_tok_stride + long(h) * long(NB_HEAD);
    const long dst_blk_idx   = long(h) * long(cpu_M) + long(host_blk);

    device const char* hot_k_q8    = static_cast<device const char*>(a.p[0]);
    device const char* hot_v_q8    = static_cast<device const char*>(a.p[1]);
    device const half* hot_k_scale = static_cast<device const half*>(a.p[11]);
    device const half* hot_v_scale = static_cast<device const half*>(a.p[12]);
    device const float* wht_signs  = static_cast<device const float*>(a.p[10]);

    device float* sk_ptr = static_cast<device float*>(a.p[4]) + dst_blk_idx * long(B);
    device float* sv_ptr = static_cast<device float*>(a.p[5]) + dst_blk_idx * long(B);
    if (is_wht4) {
        constexpr int DH = D_CONST / 2;
        device uchar* dk = static_cast<device uchar*>(a.p[2]) + dst_blk_idx * (long(B) * long(DH));
        device uchar* dv = static_cast<device uchar*>(a.p[3]) + dst_blk_idx * (long(B) * long(DH));
        for (int t = int(warp_id); t < B; t += 8) {
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
                wht_signs, dk + long(t) * long(DH), sk_ptr + t, lane);
            quantize_vec_wht4_from_q8_warp<D_CONST>(
                hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
                wht_signs, dv + long(t) * long(DH), sv_ptr + t, lane);
        }
    } else {
        device char* dk = static_cast<device char*>(a.p[2]) + dst_blk_idx * (long(B) * long(D_CONST));
        device char* dv = static_cast<device char*>(a.p[3]) + dst_blk_idx * (long(B) * long(D_CONST));
        for (int t = int(warp_id); t < B; t += 8) {
            quantize_token_int8_from_q8_warp(
                hot_k_q8 + src_base + long(t) * tok_stride, hot_k_scale + sc_src_base + long(t) * sc_tok_stride,
                hot_v_q8 + src_base + long(t) * tok_stride, hot_v_scale + sc_src_base + long(t) * sc_tok_stride,
                dk + long(t) * long(D_CONST), dv + long(t) * long(D_CONST),
                sk_ptr + t, sv_ptr + t, D_CONST, lane);
        }
    }

    const long idx_blk = long(h) * long(M) + long(blk);
    if (is_sphere) {
        device uchar* sp_packed = static_cast<device uchar*>(a.p[6]);
        if (sp_packed != nullptr && warp_id == 0u) {
            device float* sp_scale  = static_cast<device float*>(a.p[7]);
            device half*  sp_radii  = static_cast<device half*>(a.p[8]);
            seal_sphere_block_from_q8_warp<D_CONST>(
                hot_k_q8 + src_base, hot_k_scale + sc_src_base, tok_stride, sc_tok_stride,
                wht_signs, B, rope_dim,
                sp_packed + idx_blk * long(D_CONST / 2), sp_scale + idx_blk, sp_radii + idx_blk * 2L, lane);
        }
    } else if (a.p[6] != nullptr) {
        threadgroup float* s_min = smem_mm;
        threadgroup float* s_max = smem_mm + D_CONST;
        for (int d = int(tid); d < D_CONST; d += 256) {
            const long g = long(d >> 5);
            float mn = float(hot_k_q8[src_base + d]) * float(hot_k_scale[sc_src_base + g]);
            float mx = mn;
            for (int t = 1; t < B; ++t) {
                float f = float(hot_k_q8[src_base + long(t) * tok_stride + d]) *
                          float(hot_k_scale[sc_src_base + long(t) * sc_tok_stride + g]);
                mn = fmin(mn, f);
                mx = fmax(mx, f);
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device char*  idx_k_min = static_cast<device char*>(a.p[6]);
        device char*  idx_k_max = static_cast<device char*>(a.p[7]);
        device float* idx_smin  = static_cast<device float*>(a.p[8]);
        device float* idx_smax  = static_cast<device float*>(a.p[9]);
        seal_quest_int8_head_tg(s_min, s_max, idx_k_min + idx_blk * long(D_CONST), idx_k_max + idx_blk * long(D_CONST),
                                idx_smin + idx_blk, idx_smax + idx_blk, D_CONST, warp_id, lane);
    }
}

#define INST_SEAL_HOT_SLOT_WHT_Q8(D) \
    template [[host_name("bkv_seal_hot_slot_wht_q8_" #D)]] kernel decltype(bkv_seal_hot_slot_wht_q8_t<D>) bkv_seal_hot_slot_wht_q8_t<D>;
INST_SEAL_HOT_SLOT_WHT_Q8(64)
INST_SEAL_HOT_SLOT_WHT_Q8(128)
INST_SEAL_HOT_SLOT_WHT_Q8(192)
INST_SEAL_HOT_SLOT_WHT_Q8(256)
INST_SEAL_HOT_SLOT_WHT_Q8(320)
INST_SEAL_HOT_SLOT_WHT_Q8(512)

// ---- 9f. Q8_0 Materialize Logical Range -> Contiguous NHD FP16 ----

kernel void bkv_materialize_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 shape [[threads_per_threadgroup]]
) {
    const uint nt = shape.x;
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2], D = a.n[3];
    const int row0 = a.n[4], count = a.n[5], flushed_rows = a.n[6], tail_slot = a.n[7];
    const int r = int(group.x);
    const int h = int(group.y);
    if (r >= count || h >= H_kv) return;

    const int log_row = row0 + r;
    const long dst_off = (long(r) * long(H_kv) + long(h)) * long(D);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    if (log_row < flushed_rows) {
        const int blk = log_row / B;
        const int off = log_row - blk * B;
        const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
        if (bidx < 0) return;
        const long src_base = (bidx * long(B) + long(off)) * long(D);
        device const char*  cpu_k  = static_cast<device const char*>(a.p[0]);
        device const char*  cpu_v  = static_cast<device const char*>(a.p[1]);
        device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
        device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
        const float ks = cpu_sk[bidx * long(B) + long(off)];
        const float vs = cpu_sv[bidx * long(B) + long(off)];
        for (int d = int(tid); d < D; d += int(nt)) {
            dst_k[dst_off + d] = half(float(cpu_k[src_base + d]) * ks);
            dst_v[dst_off + d] = half(float(cpu_v[src_base + d]) * vs);
        }
    } else {
        const int off = log_row - flushed_rows;
        const int nb_head = D >> 5;
        const long hot_row = long(tail_slot) * long(B) + long(off);
        const long src_off = (hot_row * long(H_kv) + long(h)) * long(D);
        const long sc_off  = (hot_row * long(H_kv) + long(h)) * long(nb_head);
        device const char* hot_k_q8    = static_cast<device const char*>(a.p[4]);
        device const char* hot_v_q8    = static_cast<device const char*>(a.p[5]);
        device const half* hot_k_scale = static_cast<device const half*>(a.p[9]);
        device const half* hot_v_scale = static_cast<device const half*>(a.p[10]);
        for (int d = int(tid); d < D; d += int(nt)) {
            dst_k[dst_off + d] = half(float(hot_k_q8[src_off + d]) * float(hot_k_scale[sc_off + long(d >> 5)]));
            dst_v[dst_off + d] = half(float(hot_v_q8[src_off + d]) * float(hot_v_scale[sc_off + long(d >> 5)]));
        }
    }
}

template <int D_CONST>
kernel void bkv_materialize_wht4_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint gx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], B = a.n[2];
    const int row0 = a.n[4], count = a.n[5], flushed_rows = a.n[6], tail_slot = a.n[7];
    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    const int item = int(gx) * 8 + int(warp_id);
    const int total_items = count * H_kv;
    if (item >= total_items) return;

    const int r = item / H_kv;
    const int h = item - r * H_kv;
    const int log_row = row0 + r;
    const long dst_off = long(item) * long(D_CONST);
    device half* dst_k = static_cast<device half*>(a.p[6]);
    device half* dst_v = static_cast<device half*>(a.p[7]);

    if (log_row < flushed_rows) {
        constexpr int DH = D_CONST / 2;
        const int blk = log_row / B;
        const int off = log_row - blk * B;
        const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
        if (bidx < 0) return;
        const long src_base = (bidx * long(B) + long(off)) * long(DH);
        device const uchar* sk     = static_cast<device const uchar*>(a.p[0]) + src_base;
        device const uchar* sv     = static_cast<device const uchar*>(a.p[1]) + src_base;
        device const float* cpu_sk = static_cast<device const float*>(a.p[2]);
        device const float* cpu_sv = static_cast<device const float*>(a.p[3]);
        device const float* signs  = static_cast<device const float*>(a.p[8]);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sk, cpu_sk[bidx * long(B) + long(off)], signs, dst_k + dst_off, lane);
        dequantize_vec_wht4_to_f16_warp<D_CONST>(sv, cpu_sv[bidx * long(B) + long(off)], signs, dst_v + dst_off, lane);
    } else {
        constexpr int NB_HEAD = D_CONST / 32;
        const int off = log_row - flushed_rows;
        const long hot_row = long(tail_slot) * long(B) + long(off);
        const long src_off = (hot_row * long(H_kv) + long(h)) * long(D_CONST);
        const long sc_off  = (hot_row * long(H_kv) + long(h)) * long(NB_HEAD);
        device const char* hot_k_q8    = static_cast<device const char*>(a.p[4]);
        device const char* hot_v_q8    = static_cast<device const char*>(a.p[5]);
        device const half* hot_k_scale = static_cast<device const half*>(a.p[9]);
        device const half* hot_v_scale = static_cast<device const half*>(a.p[10]);
        for (int d = int(lane); d < D_CONST; d += 32) {
            dst_k[dst_off + d] = half(float(hot_k_q8[src_off + d]) * float(hot_k_scale[sc_off + long(d >> 5)]));
            dst_v[dst_off + d] = half(float(hot_v_q8[src_off + d]) * float(hot_v_scale[sc_off + long(d >> 5)]));
        }
    }
}

#define INST_MATERIALIZE_WHT4_Q8(D) \
    template [[host_name("bkv_materialize_wht4_q8_" #D)]] kernel decltype(bkv_materialize_wht4_q8_t<D>) bkv_materialize_wht4_q8_t<D>;
INST_MATERIALIZE_WHT4_Q8(64)
INST_MATERIALIZE_WHT4_Q8(128)
INST_MATERIALIZE_WHT4_Q8(192)
INST_MATERIALIZE_WHT4_Q8(256)
INST_MATERIALIZE_WHT4_Q8(320)
INST_MATERIALIZE_WHT4_Q8(512)

// ---- 9g. Q8_0 Re-seed Hot Slab from Host KV ----

kernel void bkv_reseed_i8_q8(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], W = a.n[2], B = a.n[3], D = a.n[4], flushed_blks = a.n[5];
    const int slot = int(group.x);
    const int h    = int(group.y);
    if (slot >= W || h >= H_kv) return;

    const int blk = static_cast<device const int*>(a.p[4])[long(h) * long(W) + long(slot)];
    if (blk < 0 || blk >= flushed_blks) return;

    const long blk_elems = long(B) * long(D);
    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;
    device const char*  sk_src = static_cast<device const char*>(a.p[0])  + bidx * blk_elems;
    device const char*  sv_src = static_cast<device const char*>(a.p[1])  + bidx * blk_elems;
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + bidx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + bidx * long(B);

    const int  nb_head       = D >> 5;
    const long tok_stride    = long(H_kv) * long(D);
    const long sc_tok_stride = long(H_kv) * long(nb_head);
    const long dst_base      = long(slot) * long(B) * tok_stride + long(h) * long(D);
    const long sc_dst_base   = long(slot) * long(B) * sc_tok_stride + long(h) * long(nb_head);
    device char* dk_c = static_cast<device char*>(a.p[5]) + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[6]) + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[8]) + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[9]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_token_int8_to_q8_warp(
            sk_src + long(tok) * long(D), sv_src + long(tok) * long(D),
            ks_ptr[tok], vs_ptr[tok],
            dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride,
            dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride,
            D, lane);
    }
}

template <int D_CONST>
kernel void bkv_reseed_wht4_q8_t(
    constant BasinArgs& a [[buffer(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int H_kv = a.n[0], M = a.n[1], W = a.n[2], B = a.n[3], flushed_blks = a.n[5];
    const int slot = int(group.x);
    const int h    = int(group.y);
    if (slot >= W || h >= H_kv) return;

    const int blk = static_cast<device const int*>(a.p[4])[long(h) * long(W) + long(slot)];
    if (blk < 0 || blk >= flushed_blks) return;

    constexpr int DH      = D_CONST / 2;
    constexpr int NB_HEAD = D_CONST / 32;
    const long bidx = bkv_cold_idx(a, h, blk, H_kv, M);
    if (bidx < 0) return;
    device const uchar* sk_src = static_cast<device const uchar*>(a.p[0]) + bidx * (long(B) * long(DH));
    device const uchar* sv_src = static_cast<device const uchar*>(a.p[1]) + bidx * (long(B) * long(DH));
    device const float* ks_ptr = static_cast<device const float*>(a.p[2]) + bidx * long(B);
    device const float* vs_ptr = static_cast<device const float*>(a.p[3]) + bidx * long(B);
    device const float* signs  = static_cast<device const float*>(a.p[7]);

    const long tok_stride    = long(H_kv) * long(D_CONST);
    const long sc_tok_stride = long(H_kv) * long(NB_HEAD);
    const long dst_base      = long(slot) * long(B) * tok_stride + long(h) * long(D_CONST);
    const long sc_dst_base   = long(slot) * long(B) * sc_tok_stride + long(h) * long(NB_HEAD);
    device char* dk_c = static_cast<device char*>(a.p[5]) + dst_base;
    device char* dv_c = static_cast<device char*>(a.p[6]) + dst_base;
    device half* dk_s = static_cast<device half*>(a.p[8]) + sc_dst_base;
    device half* dv_s = static_cast<device half*>(a.p[9]) + sc_dst_base;

    const uint warp_id = tid >> 5u;
    const uint lane    = tid & 31u;
    for (int tok = int(warp_id); tok < B; tok += 8) {
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sk_src + long(tok) * long(DH), ks_ptr[tok], signs,
                                                dk_c + long(tok) * tok_stride, dk_s + long(tok) * sc_tok_stride, lane);
        dequantize_vec_wht4_to_q8_warp<D_CONST>(sv_src + long(tok) * long(DH), vs_ptr[tok], signs,
                                                dv_c + long(tok) * tok_stride, dv_s + long(tok) * sc_tok_stride, lane);
    }
}

#define INST_RESEED_WHT4_Q8(D) \
    template [[host_name("bkv_reseed_wht4_q8_" #D)]] kernel decltype(bkv_reseed_wht4_q8_t<D>) bkv_reseed_wht4_q8_t<D>;
INST_RESEED_WHT4_Q8(64)
INST_RESEED_WHT4_Q8(128)
INST_RESEED_WHT4_Q8(192)
INST_RESEED_WHT4_Q8(256)
INST_RESEED_WHT4_Q8(320)
INST_RESEED_WHT4_Q8(512)

// ---- Paged shared cold-block pool: commit one flushed block ----
// Runs right after a flush_rotate_seal kernel that wrote the sealed block into this layer's
// one-block staging area ([H_kv, B, hd] codes + [H_kv, B] scales, the static layout with cpu_M = 1).
// On a block boundary it makes block_table[prev_blk] an exclusively owned physical block (reusing
// it when its refcount is 1, else popping the free stack and dropping one reference to the shared
// one) and copies the staging block into it. Early-exits on non-boundary steps. On an empty free
// stack it leaves the table unchanged and sets the sticky *pool_oom flag (host throws at next sync).
//   p[0..3] staging k, v, sk, sv   p[4..7] pool k, v, sk, sv   p[8] block_table   p[9] free_stack
//   p[10] free_top   p[11] refcount   p[12] pool_oom   p[13] d_pos (long) or nullptr
//   p[14] d_seq_len (int) or nullptr
//   n[0] static_pos  n[1] B  n[2] M  n[3] max_seq_len  n[4] P  n[5] block code bytes  n[6] block scales
kernel void bkv_paged_commit_block(constant BasinArgs& a [[buffer(0)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint nt  [[threads_per_threadgroup]]) {
    threadgroup int s_dst;
    int pos = a.n[0];
    if (a.p[13] != nullptr) pos = int(*static_cast<device const long*>(a.p[13]));
    else if (a.p[14] != nullptr) pos = *static_cast<device const int*>(a.p[14]);
    const int B = a.n[1], M = a.n[2], max_seq_len = a.n[3], P = a.n[4], W = a.n[7];
    if (pos <= 0 || pos >= max_seq_len || (pos % B) != 0) return;
    if (W > 0 && (pos / B) > W && a.p[15] != nullptr &&
        *static_cast<device const long*>(a.p[15]) == long(W - 1) * long(B) - 1L) return;
    const int prev_blk = pos / B - 1;
    if (prev_blk < 0 || prev_blk >= M) return;

    device int*        block_table = static_cast<device int*>(a.p[8]);
    device int*        free_stack  = static_cast<device int*>(a.p[9]);
    device atomic_int* free_top    = static_cast<device atomic_int*>(a.p[10]);
    device atomic_int* refcount    = static_cast<device atomic_int*>(a.p[11]);
    device atomic_int* pool_oom    = static_cast<device atomic_int*>(a.p[12]);

    if (tid == 0u) {
        const int old_phys = block_table[prev_blk];
        const bool old_ok = old_phys >= 0 && old_phys < P;
        int dst = -1;
        if (old_ok && atomic_load_explicit(&refcount[old_phys], memory_order_relaxed) == 1) {
            dst = old_phys;
        } else {
            const int top = atomic_fetch_sub_explicit(free_top, 1, memory_order_relaxed) - 1;
            if (top < 0) {
                atomic_fetch_add_explicit(free_top, 1, memory_order_relaxed);
                atomic_store_explicit(pool_oom, 1, memory_order_relaxed);
            } else {
                dst = free_stack[top];
                atomic_store_explicit(&refcount[dst], 1, memory_order_relaxed);
                block_table[prev_blk] = dst;
                if (old_ok) {
                    const int prev_rc = atomic_fetch_sub_explicit(&refcount[old_phys], 1, memory_order_relaxed);
                    if (prev_rc == 1) {
                        const int push = atomic_fetch_add_explicit(free_top, 1, memory_order_relaxed);
                        free_stack[push] = old_phys;
                    }
                }
            }
        }
        s_dst = dst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int dst = s_dst;
    if (dst < 0) return;

    const long code_words  = long(a.n[5]) >> 2;   // block code bytes are a multiple of 4
    const long scale_elems = long(a.n[6]);
    device const uint* sk = static_cast<device const uint*>(a.p[0]);
    device const uint* sv = static_cast<device const uint*>(a.p[1]);
    device uint* pk = static_cast<device uint*>(a.p[4]) + long(dst) * code_words;
    device uint* pv = static_cast<device uint*>(a.p[5]) + long(dst) * code_words;
    for (long i = long(tid); i < code_words; i += long(nt)) {
        pk[i] = sk[i];
        pv[i] = sv[i];
    }
    device const float* ssk = static_cast<device const float*>(a.p[2]);
    device const float* ssv = static_cast<device const float*>(a.p[3]);
    device float* psk = static_cast<device float*>(a.p[6]) + long(dst) * scale_elems;
    device float* psv = static_cast<device float*>(a.p[7]) + long(dst) * scale_elems;
    for (long i = long(tid); i < scale_elems; i += long(nt)) {
        psk[i] = ssk[i];
        psv[i] = ssv[i];
    }
}
