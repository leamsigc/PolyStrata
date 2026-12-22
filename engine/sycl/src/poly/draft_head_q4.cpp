// engine/sycl/src/poly/draft_head_q4.cpp - the opt-in 4-bit (Q4_0) draft LM head and the curated draft vocabulary's
// kernels (src/poly/draft_head_q4.cuh) on SYCL.
//
// Each kernel is a translation of draft_head_q4.cuh's of the same name: a CUDA block a work-group, a warp a sub-group
// of 32, the same work-group sizes and per-thread loops, and the same sums in the same order (dp4a is dot4(), the
// SPIR-V signed dot; the warp trees are xor exchanges over the sub-group).  The top-16 keeps CUDA's rules: higher value
// first, ties to the lower row.  Where nvcc contracts a statement's multiply-add into an fma, the fma is written out
// (sycl::fma) so the bits do not depend on icpx's contraction.  The layout of the planar head and the activation
// scratch is the one draft_head_q4.cuh's header describes.  launch_pdl is a plain launch here, pdl_wait/trigger none.
// q4_draft_head_indexed_gemv is in src/poly/qwen4.cu, not draft_head_q4.cuh, and is not translated here.
#include "dev.hpp"

#include "poly/draft_head_q4.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr float kInf = std::numeric_limits<float>::infinity();

template <class T> using Local = sycl::local_accessor<T, 1>;
template <class T> inline T* lptr(const Local<T>& a) { return a.template get_multi_ptr<sycl::access::decorated::no>().get(); }

inline size_t dhq4_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// CUDA's uint4: 16 bytes of nibbles, one 32-element block
struct alignas(16) U4 {
    uint32_t x, y, z, w;
};

constexpr int8_t kDhq4Iq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

inline float dhq4_f16_bytes(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return half_to_float(bits);
}

inline void dhq4_k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline int dhq4_warp_sum_i32(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += shfl_xor(x, o);
    return x;
}

inline float dhq4_warp_sum_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += shfl_xor(x, o);
    return x;
}

inline float dhq4_warp_max_f32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = sycl::fmax(x, shfl_xor(x, o));
    return x;
}

// dhq4_block_max_f32: the warps' maxima, thread 0 takes theirs in order, every thread gets it.  part: a float a warp.
inline float dhq4_block_max_f32(float x, float* part, const sycl::nd_item<3>& it) {
    const int t = (int) it.get_local_id(2);
    x = dhq4_warp_max_f32(x);
    if ((t & 31) == 0) part[t >> 5] = x;
    sync_block(it);
    if (t == 0) {
        float m = part[0];
        const int nw = (int) (it.get_local_range(2) >> 5);
        for (int w = 1; w < nw; ++w) m = sycl::fmax(m, part[w]);
        part[0] = m;
    }
    sync_block(it);
    const float res = part[0];
    sync_block(it);
    return res;
}

// dhq4_block_sum_f32: the warps' sums, thread 0 adds them in order from part[0], every thread gets it.
inline float dhq4_block_sum_f32(float x, float* part, const sycl::nd_item<3>& it) {
    const int t = (int) it.get_local_id(2);
    x = dhq4_warp_sum_f32(x);
    if ((t & 31) == 0) part[t >> 5] = x;
    sync_block(it);
    if (t == 0) {
        float s = part[0];
        const int nw = (int) (it.get_local_range(2) >> 5);
        for (int w = 1; w < nw; ++w) s += part[w];
        part[0] = s;
    }
    sync_block(it);
    const float res = part[0];
    sync_block(it);
    return res;
}

// Dequantize one 32-element block `b` of row `src_r` from any supported GGUF format into `v[32]`.
inline void dhq4_dequant_block32(const uint8_t* src, uint32_t src_type, int n_in, int64_t src_r, int b, float (&v)[32]) {
    const int nb = n_in >> 5;
    if (src_type == 0u) {   // F32
        const float* p = reinterpret_cast<const float*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = p[i];
    } else if (src_type == 1u) {   // F16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = half_to_float(p[i]);
    } else if (src_type == 30u) {   // BF16
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + (size_t) src_r * n_in + (size_t) b * 32u;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = bf16_to_float(p[i]);
    } else if (src_type == 6u) {   // Q5_0: 22 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 22u;
        const float d = dhq4_f16_bytes(blk);
        const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                            ((uint32_t) blk[5] << 24);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[6 + j];
            const int lo = (byte & 15) | (int) (((qh >> j) & 1u) << 4);
            const int hi = (byte >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            v[j] = d * (float) (lo - 16);
            v[j + 16] = d * (float) (hi - 16);
        }
    } else if (src_type == 8u) {   // Q8_0: 34 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 34u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * (float) (int8_t) blk[2 + i];
    } else if (src_type == 12u) {   // Q4_K: 144 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 144u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sb >> 1);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 15);
            v[l] = sycl::fma(sc, (float) qv, -mn);   // nvcc: sc * qv - mn contracted
        }
    } else if (src_type == 13u) {   // Q5_K: 176 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 176u;
        const float d = dhq4_f16_bytes(blk);
        const float dmin = dhq4_f16_bytes(blk + 2);
        uint8_t s0, m0;
        dhq4_k4_scale_min(sb, blk + 4, s0, m0);
        const float sc = d * (float) s0;
        const float mn = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sb >> 1);
        const uint8_t hmask = (uint8_t) (1u << sb);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((sb & 1) ? (qs[l] >> 4) : (qs[l] & 15)) + ((qh[l] & hmask) ? 16 : 0);
            v[l] = sycl::fma(sc, (float) qv, -mn);
        }
    } else if (src_type == 14u) {   // Q6_K: 210 B / 256
        const int sb = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 210u;
        const float d = dhq4_f16_bytes(blk + 208);
        const int half = sb >> 2, q_grp = sb & 3;
        const uint8_t* ql = blk + half * 64;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (q_grp & 1) ? ql[l + 32] : ql[l];
            const int q = ((q_grp & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * q_grp)) & 3) << 4);
            v[l] = d * (float) sc[(l >> 4) + 2 * q_grp] * (float) (q - 32);
        }
    } else if (src_type == 20u) {   // IQ4_NL: 18 B / 32
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        const float d = dhq4_f16_bytes(blk);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blk[2 + j];
            v[j] = d * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = d * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else if (src_type == 23u) {   // IQ4_XS: 136 B / 256
        const int ib = b & 7, super_b = b >> 3;
        const uint8_t* blk = src + ((size_t) src_r * (n_in >> 8) + (size_t) super_b) * 136u;
        const float d = dhq4_f16_bytes(blk);
        const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
        const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = blk + 8 + ib * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            v[j] = dl * (float) kDhq4Iq4Nl[byte & 15];
            v[j + 16] = dl * (float) kDhq4Iq4Nl[byte >> 4];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    }
}

// dhq4_pack_kernel's body: one work-item per 32-element output block.
inline void dhq4_pack_one(const uint8_t* src, uint32_t src_type, int n_in, int64_t src_rows, const int32_t* vocab_dev,
                          int64_t out_rows, U4* codes_u4, uint16_t* scales, int64_t bi) {
    const int nb = n_in >> 5;
    if (bi >= out_rows * nb) return;
    const int64_t out_r = bi / nb;
    const int b = (int) (bi % nb);
    const int64_t src_r = vocab_dev ? (int64_t) vocab_dev[out_r] : out_r;
    if (src_r < 0 || src_r >= src_rows) {
        codes_u4[bi] = U4{0u, 0u, 0u, 0u};
        scales[bi] = 0u;
        return;
    }

    if (src_type == 2u) {   // Already Q4_0: exact lossless repack into planar (codes, scales)
        const uint8_t* blk = src + ((size_t) src_r * nb + (size_t) b) * 18u;
        scales[bi] = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const uint8_t* q = blk + 2;
        uint32_t w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int o = k * 4;
            w[k] = (uint32_t) q[o] | ((uint32_t) q[o + 1] << 8) | ((uint32_t) q[o + 2] << 16) |
                   ((uint32_t) q[o + 3] << 24);
        }
        codes_u4[bi] = U4{w[0], w[1], w[2], w[3]};
        return;
    }

    float v[32];
    dhq4_dequant_block32(src, src_type, n_in, src_r, b, v);

    // ggml quantize_row_q4_0_ref: d = mx / -8.0f where |mx| = max |v_i|; q = clamp(floor(v / d + 8.5), 0, 15)
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float a = sycl::fabs(v[i]);
        if (a > amax) {
            amax = a;
            mx = v[i];
        }
    }
    const float d = mx / -8.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    scales[bi] = float_to_half(d);

    uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = (int) sycl::fma(v[i], inv, 8.5f);   // nvcc: v * inv + 8.5f contracted
        int q1 = (int) sycl::fma(v[i + 16], inv, 8.5f);
        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
        const uint32_t byte = (uint32_t) (q0 | (q1 << 4));
        w[i >> 2] |= byte << ((i & 3) * 8);
    }
    codes_u4[bi] = U4{w[0], w[1], w[2], w[3]};
}

// dhq4_quant_act_kernel: x[ncols][n_in] into planar int8 xq, float xd and int32 xsum_neg8 = -8 * sum(xq_block).
// Grid ((nb + 7) / 8, ncols), work-groups of 256 (8 sub-groups, one per 32-element block).
void dhq4_quant_act(const float* x, int n_in, int8_t* xq, float* xd, int32_t* xsum_neg8, int nc, void* stream) {
    const int nb = n_in >> 5;
    q(stream).parallel_for(grid((unsigned) ((nb + 7) / 8), (unsigned) nc, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu c{it};
        const int blk = c.bx() * 8 + (c.tx() >> 5);
        const int col = c.by();
        const int lane = c.tx() & 31;
        if (blk >= nb) return;   // a whole sub-group

        const float v = x[(size_t) col * n_in + (size_t) blk * 32u + lane];
        const float amax = dhq4_warp_max_f32(sycl::fabs(v));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qv = (int) sycl::rint(v * inv);   // __float2int_rn
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        xq[(size_t) col * n_in + (size_t) blk * 32u + lane] = (int8_t) qv;
        const int qsum = dhq4_warp_sum_i32(qv);
        if (lane == 0) {
            xd[(size_t) col * nb + blk] = d;
            xsum_neg8[(size_t) col * nb + blk] = -8 * qsum;
        }
    });
}

inline int dhq4_dp4a_block(const U4 w, const int32_t (&x)[8], int init_sum) {
    int s = init_sum;
    s = dot4((int) (w.x & 0x0F0F0F0Fu), x[0]) + s;
    s = dot4((int) (w.y & 0x0F0F0F0Fu), x[1]) + s;
    s = dot4((int) (w.z & 0x0F0F0F0Fu), x[2]) + s;
    s = dot4((int) (w.w & 0x0F0F0F0Fu), x[3]) + s;
    s = dot4((int) ((w.x >> 4) & 0x0F0F0F0Fu), x[4]) + s;
    s = dot4((int) ((w.y >> 4) & 0x0F0F0F0Fu), x[5]) + s;
    s = dot4((int) ((w.z >> 4) & 0x0F0F0F0Fu), x[6]) + s;
    s = dot4((int) ((w.w >> 4) & 0x0F0F0F0Fu), x[7]) + s;
    return s;
}

// dhq4_gemv_k2048_c1_kernel: one column at n_in == 2048, the quantized x in each work-item's registers, 8 sub-groups
// a work-group and 4 rows a sub-group.
void dhq4_gemv_k2048_c1(const U4* codes_u4, const uint16_t* scales, const int32_t* xq_i32, const float* xd,
                        const int32_t* xsum_neg8, int64_t n_rows, float scale, float* y, unsigned blocks, void* stream) {
    q(stream).parallel_for(grid(blocks, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        constexpr int kNb = 64;
        constexpr int kRowsPerWarp = 4;
        const Cu c{it};
        const int warp = c.tx() >> 5;
        const int lane = c.tx() & 31;
        const int64_t row0 = ((int64_t) c.bx() * 8 + warp) * kRowsPerWarp;
        if (row0 >= n_rows) return;   // a whole sub-group

        U4 w0[kRowsPerWarp], w1[kRowsPerWarp];
        uint16_t h0[kRowsPerWarp], h1[kRowsPerWarp];
#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
            const int64_t r = (row0 + u < n_rows) ? (row0 + u) : (n_rows - 1);
            w0[u] = codes_u4[(size_t) r * kNb + lane];
            w1[u] = codes_u4[(size_t) r * kNb + 32 + lane];
            h0[u] = scales[(size_t) r * kNb + lane];
            h1[u] = scales[(size_t) r * kNb + 32 + lane];
        }

        int32_t x0[8], x1[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x0[k] = xq_i32[(size_t) lane * 8 + k];
            x1[k] = xq_i32[(size_t) (lane + 32) * 8 + k];
        }
        const float xd0 = xd[lane];
        const float xd1 = xd[lane + 32];
        const int32_t xs0 = xsum_neg8[lane];
        const int32_t xs1 = xsum_neg8[lane + 32];

#pragma unroll
        for (int u = 0; u < kRowsPerWarp; ++u) {
            const int64_t r = row0 + u;
            if (r >= n_rows) break;
            const int s0 = dhq4_dp4a_block(w0[u], x0, xs0);
            const int s1 = dhq4_dp4a_block(w1[u], x1, xs1);
            const float d0 = half_to_float(h0[u]) * xd0;
            const float d1 = half_to_float(h1[u]) * xd1;
            float acc = sycl::fma(d0, (float) s0, d1 * (float) s1);
            acc = dhq4_warp_sum_f32(acc);
            if (lane == 0) y[r] = acc * scale;
        }
    });
}

// dhq4_gemv_nc_kernel<NC>: NC in 1..8 columns, any n_in % 32 == 0, K in tiles of 64 blocks staged in local memory as
// s_xq[NC][8][64]; 8 sub-groups a work-group, 4 rows a sub-group.
template <int NC>
void dhq4_gemv_nc(const U4* codes_u4, const uint16_t* scales, const int32_t* xq_i32, const float* xd,
                  const int32_t* xsum_neg8, int n_in, int64_t n_rows, float scale, float* y, unsigned blocks,
                  void* stream) {
    constexpr int kTileBlks = 64;
    q(stream).submit([&](sycl::handler& h) {
        Local<int32_t> l_xq(sycl::range<1>(NC * 8 * kTileBlks), h);
        Local<float> l_xd(sycl::range<1>(NC * kTileBlks), h);
        Local<int32_t> l_xs(sycl::range<1>(NC * kTileBlks), h);
        h.parallel_for(grid(blocks, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            constexpr int kRowsPerWarp = 4;
            int32_t* s_xq = lptr(l_xq);   // [c][w][tb]
            float* s_xd = lptr(l_xd);     // [c][tb]
            int32_t* s_xs = lptr(l_xs);   // [c][tb]
            const Cu cu{it};
            const int tid = cu.tx();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int nb = n_in >> 5;
            const int n_in_i32 = n_in >> 2;
            const int64_t row0 = ((int64_t) cu.bx() * 8 + warp) * kRowsPerWarp;

            float acc[kRowsPerWarp][NC];
#pragma unroll
            for (int u = 0; u < kRowsPerWarp; ++u)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[u][c] = 0.0f;

            for (int b0 = 0; b0 < nb; b0 += kTileBlks) {
                const int tile_nb = sycl::min(kTileBlks, nb - b0);
                const int tot_words = NC * tile_nb * 8;
                for (int i = tid; i < tot_words; i += 256) {
                    const int w = i & 7;
                    const int rem = i >> 3;
                    const int tb = rem % tile_nb;
                    const int c = rem / tile_nb;
                    s_xq[(c * 8 + w) * kTileBlks + tb] = xq_i32[(size_t) c * n_in_i32 + (size_t) (b0 + tb) * 8 + w];
                }
                const int tot_blks = NC * tile_nb;
                for (int i = tid; i < tot_blks; i += 256) {
                    const int tb = i % tile_nb;
                    const int c = i / tile_nb;
                    s_xd[c * kTileBlks + tb] = xd[(size_t) c * nb + (b0 + tb)];
                    s_xs[c * kTileBlks + tb] = xsum_neg8[(size_t) c * nb + (b0 + tb)];
                }
                sync_block(it);

                if (row0 < n_rows) {
#pragma unroll
                    for (int u = 0; u < kRowsPerWarp; ++u) {
                        const int64_t r = row0 + u;
                        if (r >= n_rows) break;
                        for (int tb = lane; tb < tile_nb; tb += 32) {
                            const size_t idx = (size_t) r * nb + (size_t) (b0 + tb);
                            const U4 w = codes_u4[idx];
                            const float dw = half_to_float(scales[idx]);
                            const int lo0 = (int) (w.x & 0x0F0F0F0Fu);
                            const int lo1 = (int) (w.y & 0x0F0F0F0Fu);
                            const int lo2 = (int) (w.z & 0x0F0F0F0Fu);
                            const int lo3 = (int) (w.w & 0x0F0F0F0Fu);
                            const int hi0 = (int) ((w.x >> 4) & 0x0F0F0F0Fu);
                            const int hi1 = (int) ((w.y >> 4) & 0x0F0F0F0Fu);
                            const int hi2 = (int) ((w.z >> 4) & 0x0F0F0F0Fu);
                            const int hi3 = (int) ((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                const int32_t* xc = s_xq + c * 8 * kTileBlks + tb;
                                int s = s_xs[c * kTileBlks + tb];
                                s = dot4(lo0, xc[0 * kTileBlks]) + s;
                                s = dot4(lo1, xc[1 * kTileBlks]) + s;
                                s = dot4(lo2, xc[2 * kTileBlks]) + s;
                                s = dot4(lo3, xc[3 * kTileBlks]) + s;
                                s = dot4(hi0, xc[4 * kTileBlks]) + s;
                                s = dot4(hi1, xc[5 * kTileBlks]) + s;
                                s = dot4(hi2, xc[6 * kTileBlks]) + s;
                                s = dot4(hi3, xc[7 * kTileBlks]) + s;
                                acc[u][c] = sycl::fma(dw * s_xd[c * kTileBlks + tb], (float) s, acc[u][c]);
                            }
                        }
                    }
                }
                if (b0 + kTileBlks < nb) sync_block(it);
            }

            if (row0 < n_rows) {
#pragma unroll
                for (int u = 0; u < kRowsPerWarp; ++u) {
                    const int64_t r = row0 + u;
                    if (r >= n_rows) break;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float s = dhq4_warp_sum_f32(acc[u][c]);
                        if (lane == 0) y[(size_t) c * n_rows + r] = s * scale;
                    }
                }
            }
        });
    });
}

// dhq4_gemv_topk_nc_kernel<NC>: NC in 1..8 columns, n_in <= 2048.  Each sub-group keeps a descending top-16 a column
// in lanes 0..15; the 8 sub-groups then merge in local memory, one sub-group a column writing
// cval[c][group][0..15] and cidx[c][group][0..15].  CUDA's union of the two staging areas is two arrays here.
template <int NC>
void dhq4_gemv_topk_nc(const U4* codes_u4, const uint16_t* scales, const int32_t* xq_i32, const float* xd,
                       const int32_t* xsum_neg8, int n_in, int64_t n_rows, int n_blocks, float scale, float* cval,
                       int32_t* cidx, void* stream) {
    constexpr int kTileBlks = 64;
    q(stream).submit([&](sycl::handler& h) {
        Local<int32_t> l_xq(sycl::range<1>(NC * 8 * kTileBlks), h);
        Local<float> l_xd(sycl::range<1>(NC * kTileBlks), h);
        Local<int32_t> l_xs(sycl::range<1>(NC * kTileBlks), h);
        Local<float> l_wv(sycl::range<1>(NC * 8 * 16), h);
        Local<int32_t> l_wi(sycl::range<1>(NC * 8 * 16), h);
        h.parallel_for(grid((unsigned) n_blocks, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            int32_t* s_xq = lptr(l_xq);   // [c][w][tb]
            float* s_xd = lptr(l_xd);     // [c][tb]
            int32_t* s_xs = lptr(l_xs);   // [c][tb]
            float* s_wv = lptr(l_wv);     // [c][warp][16]
            int32_t* s_wi = lptr(l_wi);   // [c][warp][16]
            const auto sg = it.get_sub_group();
            const Cu cu{it};
            const int tid = cu.tx();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int nb = n_in >> 5;
            const int n_in_i32 = n_in >> 2;

            const int tot_words = NC * nb * 8;
            for (int i = tid; i < tot_words; i += 256) {
                const int w = i & 7;
                const int rem = i >> 3;
                const int tb = rem % nb;
                const int c = rem / nb;
                s_xq[(c * 8 + w) * kTileBlks + tb] = xq_i32[(size_t) c * n_in_i32 + (size_t) tb * 8 + w];
            }
            const int tot_blks = NC * nb;
            for (int i = tid; i < tot_blks; i += 256) {
                const int tb = i % nb;
                const int c = i / nb;
                s_xd[c * kTileBlks + tb] = xd[(size_t) c * nb + tb];
                s_xs[c * kTileBlks + tb] = xsum_neg8[(size_t) c * nb + tb];
            }
            sync_block(it);

            float top_v[NC];
            int32_t top_i[NC];
            float min_v[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                top_v[c] = -kInf;
                top_i[c] = 0x7fffffff;
                min_v[c] = -kInf;
            }

            const int64_t chunk = (n_rows + n_blocks - 1) / n_blocks;
            const int64_t r_begin = (int64_t) cu.bx() * chunk;
            const int64_t r_end = sycl::min(r_begin + chunk, n_rows);

            for (int64_t r = r_begin + (int64_t) warp; r < r_end; r += 8) {
                float acc[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

                for (int tb = lane; tb < nb; tb += 32) {
                    const size_t idx = (size_t) r * nb + (size_t) tb;
                    const U4 w = codes_u4[idx];
                    const float dw = half_to_float(scales[idx]);
                    const int lo0 = (int) (w.x & 0x0F0F0F0Fu);
                    const int lo1 = (int) (w.y & 0x0F0F0F0Fu);
                    const int lo2 = (int) (w.z & 0x0F0F0F0Fu);
                    const int lo3 = (int) (w.w & 0x0F0F0F0Fu);
                    const int hi0 = (int) ((w.x >> 4) & 0x0F0F0F0Fu);
                    const int hi1 = (int) ((w.y >> 4) & 0x0F0F0F0Fu);
                    const int hi2 = (int) ((w.z >> 4) & 0x0F0F0F0Fu);
                    const int hi3 = (int) ((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int32_t* xc = s_xq + c * 8 * kTileBlks + tb;
                        int s = s_xs[c * kTileBlks + tb];
                        s = dot4(lo0, xc[0 * kTileBlks]) + s;
                        s = dot4(lo1, xc[1 * kTileBlks]) + s;
                        s = dot4(lo2, xc[2 * kTileBlks]) + s;
                        s = dot4(lo3, xc[3 * kTileBlks]) + s;
                        s = dot4(hi0, xc[4 * kTileBlks]) + s;
                        s = dot4(hi1, xc[5 * kTileBlks]) + s;
                        s = dot4(hi2, xc[6 * kTileBlks]) + s;
                        s = dot4(hi3, xc[7 * kTileBlks]) + s;
                        acc[c] = sycl::fma(dw * s_xd[c * kTileBlks + tb], (float) s, acc[c]);
                    }
                }

                // val and min_v are the same in every lane of the sub-group (xor butterfly), so the branches are
                // uniform and the exchanges inside them see the whole sub-group
                const int32_t ri = (int32_t) r;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float val = dhq4_warp_sum_f32(acc[c]) * scale;
                    if (val >= min_v[c]) {
                        const int32_t min_i = shfl(top_i[c], 15);
                        if (val > min_v[c] || ri < min_i) {
                            const bool beat = (lane < 16) && (val > top_v[c] || (val == top_v[c] && ri < top_i[c]));
                            // __ballot_sync & 0xFFFF, then __ffs - 1
                            const unsigned mask =
                                sycl::reduce_over_group(sg, beat ? (1u << lane) : 0u, sycl::bit_or<unsigned>()) & 0xFFFFu;
                            const int pos = mask ? (int) sycl::ctz(mask) : -1;
                            // __shfl_up_sync(.., 1): lane 0's value is never used
                            const float prev_v = sycl::shift_group_right(sg, top_v[c], 1);
                            const int32_t prev_i = sycl::shift_group_right(sg, top_i[c], 1);
                            if (lane == pos) {
                                top_v[c] = val;
                                top_i[c] = ri;
                            } else if (lane > pos && lane < 16) {
                                top_v[c] = prev_v;
                                top_i[c] = prev_i;
                            }
                            min_v[c] = shfl(top_v[c], 15);
                        }
                    }
                }
            }

            sync_block(it);
            if (lane < 16) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    s_wv[(c * 8 + warp) * 16 + lane] = top_v[c];
                    s_wi[(c * 8 + warp) * 16 + lane] = top_i[c];
                }
            }
            sync_block(it);

            if (warp < NC) {   // a whole sub-group
                int head = 0;
                for (int k = 0; k < 16; ++k) {
                    float bv = (lane < 8 && head < 16) ? s_wv[(warp * 8 + lane) * 16 + head] : -kInf;
                    int32_t bi = (lane < 8 && head < 16) ? s_wi[(warp * 8 + lane) * 16 + head] : 0x7fffffff;
                    int bwho = lane;
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        const float ov = shfl_xor(bv, o);
                        const int32_t oi = shfl_xor(bi, o);
                        const int owho = shfl_xor(bwho, o);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                            bwho = owho;
                        }
                    }
                    if (lane == 0) {
                        const size_t out_o = ((size_t) warp * n_blocks + cu.bx()) * 16u + (size_t) k;
                        cval[out_o] = bv;
                        cidx[out_o] = (bv == -kInf) ? -1 : bi;
                    }
                    if (lane == bwho && head < 16) ++head;
                }
            }
        });
    });
}

template <class W> inline float ldw(const W* w, size_t i);
template <> inline float ldw<float>(const float* w, size_t i) { return w[i]; }
template <> inline float ldw<sycl::half>(const sycl::half* w, size_t i) { return (float) w[i]; }
template <> inline float ldw<uint16_t>(const uint16_t* w, size_t i) { return bf16_to_float(w[i]); }

// indexed_float_head: y[t][row] = w[ids[row]] . x[t], one work-group a (row, t); grid (count, cols).
template <class W>
void indexed_float_head(const W* w, const int32_t* ids, const float* x, float* y, int width, int count, int cols,
                        int threads, void* stream) {
    q(stream).submit([&](sycl::handler& h) {
        Local<float> l_part(sycl::range<1>(32), h);
        h.parallel_for(grid((unsigned) count, (unsigned) cols, 1, (unsigned) threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            float* part = lptr(l_part);
            const int row = c.bx(), t = c.by();
            const W* wr = w + (size_t) ids[row] * width;
            const float* xr = x + (size_t) t * width;
            float acc = 0.0f;
            for (int i = c.tx(); i < width; i += c.dx()) acc = sycl::fma(ldw(wr, (size_t) i), xr[i], acc);
            acc = block_sum(acc, part, it, c.dx());
            if (c.tx() == 0) y[(size_t) t * count + row] = acc;
        });
    });
}

}  // namespace

void q4_draft_head_indexed_float(const void* w, uint32_t type, const int32_t* ids, const float* x,
                                 float* y, int width, int count, int cols, void* stream) {
    const int threads = width >= 128 ? sum_threads(width) : 32;
    if (type == 0)
        indexed_float_head(static_cast<const float*>(w), ids, x, y, width, count, cols, threads, stream);
    else if (type == 1)
        indexed_float_head(static_cast<const sycl::half*>(w), ids, x, y, width, count, cols, threads, stream);
    else
        indexed_float_head(static_cast<const uint16_t*>(w), ids, x, y, width, count, cols, threads, stream);
}

size_t q4_draft_head_bytes(int n_in, int64_t n_rows) {
    if (n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0)
        throw std::invalid_argument("q4_draft_head_bytes: n_in must be a positive multiple of 32 and n_rows > 0");
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const size_t scales_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 32) * sizeof(uint16_t));
    return codes_bytes + scales_bytes;
}

size_t q4_draft_head_act_bytes(int n_in, int max_cols) {
    if (n_in <= 0 || (n_in % 32) != 0 || max_cols <= 0)
        throw std::invalid_argument("q4_draft_head_act_bytes: n_in must be a positive multiple of 32 and max_cols > 0");
    const size_t nb = (size_t) (n_in / 32);
    const size_t xq_bytes = dhq4_align256((size_t) max_cols * (size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(float));
    const size_t xs_bytes = dhq4_align256((size_t) max_cols * nb * sizeof(int32_t));
    return xq_bytes + xd_bytes + xs_bytes;
}

void q4_draft_head_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, void* dst_q4, void* stream) {
    if (!head_src || !dst_q4 || n_in <= 0 || src_rows <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_pack: invalid pointer or shape");
    if (!q4_draft_head_type_supported(src_type))
        throw std::invalid_argument("q4_draft_head_pack: unsupported GGUF type " + std::to_string(src_type));
    const int align = q4_draft_head_type_align(src_type);
    if ((n_in % align) != 0)
        throw std::invalid_argument("q4_draft_head_pack: n_in=" + std::to_string(n_in) + " must be a multiple of " +
                                    std::to_string(align) + " for GGUF type " + std::to_string(src_type));
    if (!vocab_dev && out_rows > src_rows)
        throw std::invalid_argument("q4_draft_head_pack: out_rows exceeds src_rows");

    const size_t codes_bytes = dhq4_align256((size_t) out_rows * (size_t) (n_in / 2));
    U4* codes_u4 = reinterpret_cast<U4*>(dst_q4);
    uint16_t* scales = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst_q4) + codes_bytes);
    const int64_t total_blks = out_rows * (int64_t) (n_in / 32);
    const unsigned blocks = (unsigned) ((total_blks + 255) / 256);
    const uint8_t* src = static_cast<const uint8_t*>(head_src);
    q(stream).parallel_for(grid(blocks, 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int64_t bi = (int64_t) c.bx() * c.dx() + c.tx();
        dhq4_pack_one(src, src_type, n_in, src_rows, vocab_dev, out_rows, codes_u4, scales, bi);
    });
}

void q4_draft_head_gemv(const void* q4_head, const float* x, void* act_buf, float* y, int n_in, int64_t n_rows,
                        int ncols, float scale, void* stream) {
    if (!q4_head || !x || !act_buf || !y || n_in <= 0 || (n_in % 32) != 0 || n_rows <= 0 || ncols <= 0)
        throw std::invalid_argument("q4_draft_head_gemv: invalid pointer or shape");

    const int nb = n_in / 32;
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const U4* codes_u4 = reinterpret_cast<const U4*>(q4_head);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q4_head) + codes_bytes);

    int col0 = 0;
    while (col0 < ncols) {
        const int nc = std::min(8, ncols - col0);
        const size_t xq_bytes = dhq4_align256((size_t) nc * (size_t) n_in);
        const size_t xd_bytes = dhq4_align256((size_t) nc * (size_t) nb * sizeof(float));
        uint8_t* ab = static_cast<uint8_t*>(act_buf);
        int8_t* xq = reinterpret_cast<int8_t*>(ab);
        float* xd = reinterpret_cast<float*>(ab + xq_bytes);
        int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);

        const float* x_sub = x + (size_t) col0 * (size_t) n_in;
        float* y_sub = y + (size_t) col0 * (size_t) n_rows;

        dhq4_quant_act(x_sub, n_in, xq, xd, xs, nc, stream);

        const unsigned blocks = (unsigned) ((n_rows + 31) / 32);
        const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
        if (nc == 1 && n_in == 2048) {
            dhq4_gemv_k2048_c1(codes_u4, scales, xq_i32, xd, xs, n_rows, scale, y_sub, blocks, stream);
        } else {
            switch (nc) {
            case 1: dhq4_gemv_nc<1>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 2: dhq4_gemv_nc<2>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 3: dhq4_gemv_nc<3>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 4: dhq4_gemv_nc<4>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 5: dhq4_gemv_nc<5>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 6: dhq4_gemv_nc<6>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            case 7: dhq4_gemv_nc<7>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            default: dhq4_gemv_nc<8>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, scale, y_sub, blocks, stream); break;
            }
        }
        col0 += nc;
    }
}

void q4_draft_head_gemv_topk(const void* q4_head, const float* x, void* act_buf, float* cval, int32_t* cidx, int n_in,
                             int64_t n_rows, int ncols, int n_blocks, float scale, void* stream) {
    if (!q4_head || !x || !act_buf || !cval || !cidx || n_in <= 0 || (n_in % 32) != 0 || n_in > 2048 || n_rows <= 0 ||
        ncols <= 0 || ncols > 8 || n_blocks <= 0)
        throw std::invalid_argument("q4_draft_head_gemv_topk: invalid pointer or shape");

    const int nb = n_in / 32;
    const size_t codes_bytes = dhq4_align256((size_t) n_rows * (size_t) (n_in / 2));
    const U4* codes_u4 = reinterpret_cast<const U4*>(q4_head);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(q4_head) + codes_bytes);

    const size_t xq_bytes = dhq4_align256((size_t) ncols * (size_t) n_in);
    const size_t xd_bytes = dhq4_align256((size_t) ncols * (size_t) nb * sizeof(float));
    uint8_t* ab = static_cast<uint8_t*>(act_buf);
    int8_t* xq = reinterpret_cast<int8_t*>(ab);
    float* xd = reinterpret_cast<float*>(ab + xq_bytes);
    int32_t* xs = reinterpret_cast<int32_t*>(ab + xq_bytes + xd_bytes);

    dhq4_quant_act(x, n_in, xq, xd, xs, ncols, stream);

    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(xq);
    switch (ncols) {
    case 1: dhq4_gemv_topk_nc<1>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 2: dhq4_gemv_topk_nc<2>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 3: dhq4_gemv_topk_nc<3>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 4: dhq4_gemv_topk_nc<4>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 5: dhq4_gemv_topk_nc<5>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 6: dhq4_gemv_topk_nc<6>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    case 7: dhq4_gemv_topk_nc<7>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    default: dhq4_gemv_topk_nc<8>(codes_u4, scales, xq_i32, xd, xs, n_in, n_rows, n_blocks, scale, cval, cidx, stream); break;
    }
}

void q4_draft_head_gather_rows(const void* src, int64_t row_bytes, const int32_t* vocab_dev, int64_t out_rows,
                               void* dst, void* stream) {
    if (!src || !vocab_dev || !dst || row_bytes <= 0 || out_rows <= 0)
        throw std::invalid_argument("q4_draft_head_gather_rows: invalid pointer or shape");
    const uint8_t* s0 = static_cast<const uint8_t*>(src);
    uint8_t* d0 = static_cast<uint8_t*>(dst);
    q(stream).parallel_for(grid((unsigned) out_rows, 1, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int64_t r = (int64_t) c.bx();
        if (r >= out_rows) return;
        const uint8_t* s = s0 + (size_t) vocab_dev[r] * (size_t) row_bytes;
        uint8_t* d = d0 + (size_t) r * (size_t) row_bytes;
        for (int64_t i = c.tx(); i < row_bytes; i += c.dx()) d[i] = s[i];
    });
}

// dhq4_likeliest_remap_kernel: likeliest() (basic.cpp) with the token remapped, one work-group of 1024.  The values
// are visited in CUDA's order: four consecutive values a work-item (its float4 reads) when logits is 16-byte aligned,
// so the softmax sum adds in the same order; the argmax (the lowest index of the maximum) does not depend on it.
void q4_likeliest_remap(const float* logits, int n, const int32_t* vocab_dev, Likeliest* out, void* stream) {
    if (!logits || !out || n <= 0)
        throw std::invalid_argument("q4_likeliest_remap: invalid pointer or n");
    const int n4 = ((uintptr_t) logits & 15) == 0 ? n / 4 : 0;
    q(stream).submit([&](sycl::handler& h) {
        Local<float> l_part(sycl::range<1>(32), h);
        Local<int> l_first(sycl::range<1>(32), h);
        h.parallel_for(grid(1, 1, 1, 1024), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            float* part = lptr(l_part);
            int* first = lptr(l_first);
            const float* x = logits;
            float m = -kInf;
#pragma unroll 4
            for (int i = c.tx(); i < n4; i += c.dx()) {
                const float v0 = x[4 * i], v1 = x[4 * i + 1], v2 = x[4 * i + 2], v3 = x[4 * i + 3];
                m = sycl::fmax(m, sycl::fmax(sycl::fmax(v0, v1), sycl::fmax(v2, v3)));
            }
            for (int i = 4 * n4 + c.tx(); i < n; i += c.dx()) m = sycl::fmax(m, x[i]);
            m = dhq4_block_max_f32(m, part, it);
            int at = n;
            float sum = 0.0f;
            const auto one = [&](float v, int i) {
                if (v == m) at = sycl::min(at, i);
                if (v > m - 20.0f) sum += sycl::exp(v - m);
            };
#pragma unroll 4
            for (int i = c.tx(); i < n4; i += c.dx()) {
                one(x[4 * i], 4 * i);
                one(x[4 * i + 1], 4 * i + 1);
                one(x[4 * i + 2], 4 * i + 2);
                one(x[4 * i + 3], 4 * i + 3);
            }
            for (int i = 4 * n4 + c.tx(); i < n; i += c.dx()) one(x[i], i);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) at = sycl::min(at, shfl_xor(at, o));
            if ((c.tx() & 31) == 0) first[c.tx() >> 5] = at;
            sum = dhq4_block_sum_f32(sum, part, it);
            if (c.tx() != 0) return;
            for (int k = 1; k < c.dx() / 32; ++k) at = sycl::min(at, first[k]);
            const int idx = at < n ? at : 0;
            out->token = vocab_dev ? vocab_dev[idx] : idx;
            out->prob = (sum > 0.0f && sycl::isfinite(sum)) ? (1.0f / sum) : 0.0f;
        });
    });
}

}  // namespace strata::poly
