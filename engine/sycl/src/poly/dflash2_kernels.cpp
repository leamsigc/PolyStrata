// engine/sycl/src/poly/dflash2_kernels.cpp - the kernels of Qwen4's DFlash2 drafter (src/poly/dflash2_poly.cu) on SYCL.
//
// Each is a translation of dflash2_poly.cu's kernel of the same name: a CUDA block a work-group, a warp a sub-group of
// 32, and the same sums in the same order (the warp trees of df2_tsum and df2_wave_sum are xor exchanges over the
// sub-group, as on CUDA).  __expf is sycl::exp here (CUDA's is an approximation).  A draft only proposes tokens: the
// target checks each, so the drafter's arithmetic changes how many are accepted, never the text.  The CUDA file's
// tensor-core kernels attn_part_tc, kv_ring_bf16, gemm_tc and gemm_batch_tc have Xe dpas counterparts here
// (attn_part_xmx, kv_ring_bf16, gemm_xmx); gemm_bf16_tc, the gfx11 WMMA attention and select_tree (the tree mode, off
// on SYCL) are not translated, see the header.
#include "dflash2_kernels.hpp"

#include "dev.hpp"
#include "xe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

// the int8 dpas (8 x 16 x 32, signed A and B, int sums), as SYCL-TLA's SPIR-V path declares it; xe.hpp has the fp16 one
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL strata::poly::xe::i8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v,
                                                                                  strata::poly::xe::i8v,
                                                                                  strata::poly::xe::i8v, int32_t);
#else
inline strata::poly::xe::i8v __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int32_t, strata::poly::xe::s8v,
                                                                           strata::poly::xe::i8v, strata::poly::xe::i8v c,
                                                                           int32_t) { std::abort(); return c; }
#endif

namespace strata::poly::df2k {
namespace {

using namespace strata::sycl_dev;

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;
constexpr int kMaxAttnChunks = 33;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;
constexpr float kInf = std::numeric_limits<float>::infinity();

template <class T> using Local = sycl::local_accessor<T, 1>;
template <class T> inline T* ptr(const Local<T>& a) { return a.template get_multi_ptr<sycl::access::decorated::no>().get(); }

inline sycl::queue& Q(void* st) { return strata::gpu::sycl_queue(st); }
inline sycl::nd_range<3> G(unsigned gx, unsigned gy, unsigned bx) { return grid(gx, gy, 1, bx); }

inline float bf16f(uint16_t h) { return sycl::bit_cast<float>((uint32_t) h << 16); }
inline int f2i_rn(float x) { return (int) sycl::rint(x); }   // CUDA's __float2int_rn: to nearest, ties to even

template <int O> inline float xmov(float v) { return shfl_xor(v, O); }
template <int O> inline int xmov_i32(int v) { return shfl_xor(v, O); }

template <int O> inline float tplain(float x) {
    if constexpr (O >= 1) {
        x += xmov<O>(x);
        return tplain<O / 2>(x);
    } else {
        return x;
    }
}
inline float wave_sum(float v) { return tplain<16>(v); }
inline float wave_max(float v) {
    v = sycl::fmax(v, xmov<16>(v));
    v = sycl::fmax(v, xmov<8>(v));
    v = sycl::fmax(v, xmov<4>(v));
    v = sycl::fmax(v, xmov<2>(v));
    v = sycl::fmax(v, xmov<1>(v));
    return v;
}

constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }

template <int CNT, int O = 16> inline float tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + xmov<O>(send);
        }
        return tsum<H, O / 2>(v, lane);
    } else {
        return tplain<O>(v[0]);
    }
}
template <int P> inline int tsum_token(int lane) {
    constexpr int L = log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}
template <int P> inline int tsum_lane(int k) {
    constexpr int L = log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

template <int O> inline void topk_step3(float& bv, int& bi, int& bp) {
    const float ov = xmov<O>(bv);
    const int oi = xmov_i32<O>(bi);
    const int op = xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

inline bool better_cand(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// df2_philox_uniform: Philox-4x32-10 of (counter, the "DF2Q" stream tag) under the seed, its first word's top 24 bits
// as a float in [0, 1); integer arithmetic only, so the same draw as on CUDA
inline float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x44463251u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t) (seed & 0xffffffffull);
    uint32_t k1 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) c0 * 0xD2511F53ull;
        const uint64_t p1 = (uint64_t) c2 * 0xCD9E8D57ull;
        const uint32_t lo0 = (uint32_t) p0;
        const uint32_t hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo1 = (uint32_t) p1;
        const uint32_t hi1 = (uint32_t) (p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

// one 32-value block of row `col` to planar Q8 (the sub-group holds the block, a value a lane)
inline void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd, int lane) {
    const float amax = wave_max(sycl::fabs(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = f2i_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

inline void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline int iq4nl(int q) {   // kIq4NlValues[q]
    constexpr int8_t v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    int r = v[0];
#pragma unroll
    for (int k = 1; k < 16; ++k) r = k == q ? v[k] : r;
    return r;
}

inline float half_at(const uint8_t* p) { return half_to_float((uint16_t) (p[0] | (p[1] << 8))); }

inline float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = half_at(blk);
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

inline Seg pick_seg(const Segs& segs, int row_g) {
    Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int R> inline void reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const Seg& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = tsum<R>(vr, lane);
        const int r_out = tsum_token<R>(lane);
        if (lane == tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

}  // namespace

// ============================================================================ load-time conversion

void bf16_to_f32(unsigned gx, unsigned bx, void* st, const uint16_t* src, float* dst, size_t n, float add) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i < n) dst[i] = bf16f(src[i]) + add;
    });
}

void add_const_f32(unsigned gx, unsigned bx, void* st, float* dst, size_t n, float add) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i < n) dst[i] += add;
    });
}

void bf16_to_q8_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, int8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int64_t b = (int64_t) it.get_global_id(2);
        if (b >= n_blocks) return;
        const int nb = n_in / 32;
        const int64_t row = b / nb;
        const int blk = (int) (b % nb);
        const int64_t g = row / 8;
        const int r = (int) (row % 8), st_ = blk / 16, bi = blk % 16;
        const uint16_t* s = src + b * 32;
        float v[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16f(s[i]);
            amax = sycl::fmax(amax, sycl::fabs(v[i]));
        }
        const float d = amax / 127.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        dpl[g * 8 * nb + (int64_t) st_ * 128 + r * 16 + bi] = float_to_half(d);
        int8_t* o = qs + g * 8 * n_in + (int64_t) st_ * 4096 + r * 512 + bi * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = f2i_rn(v[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            o[i] = (int8_t) q;
        }
    });
}

void bf16_to_q4_tile(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* qs, uint16_t* dpl, int n_in,
                     int64_t n_blocks) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int64_t b = (int64_t) it.get_global_id(2);
        if (b >= n_blocks) return;
        const int nb = n_in / 32;
        const int64_t row = b / nb;
        const int blk = (int) (b % nb);
        const int64_t g = row / 8;
        const int r = (int) (row % 8), st_ = blk / 16, bi = blk % 16;
        const uint16_t* s = src + b * 32;
        float v[32];
        float amax = 0.0f, mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16f(s[i]);
            const float a = sycl::fabs(v[i]);
            if (a > amax) {
                amax = a;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t q[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int qi = (int) (v[i] * inv + 8.5f);
            if (qi < 0) qi = 0;
            if (qi > 15) qi = 15;
            q[i] = (uint8_t) qi;
        }
        dpl[g * 8 * nb + (int64_t) st_ * 128 + r * 16 + bi] = float_to_half(d);
        uint32_t wd[4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int base = half * 16;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t word = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t q_lo = q[base + w * 8 + p];
                    const uint32_t q_hi = q[base + w * 8 + 4 + p];
                    word |= (q_lo | (q_hi << 4)) << (p * 8);
                }
                wd[half * 2 + w] = word;
            }
        }
        uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st_ * 2048 + r * 256 + bi * 16;
        *reinterpret_cast<sycl::uint4*>(o) = sycl::uint4(wd[0], wd[1], wd[2], wd[3]);
    });
}

void bf16_to_q4_rows(unsigned gx, unsigned bx, void* st, const uint16_t* src, uint8_t* dst, int64_t n_blocks) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int64_t b = (int64_t) it.get_global_id(2);
        if (b >= n_blocks) return;
        const uint16_t* s = src + b * 32;
        float v[32];
        float amax = 0.0f, mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16f(s[i]);
            const float a = sycl::fabs(v[i]);
            if (a > amax) {
                amax = a;
                mx = v[i];
            }
        }
        const float d = mx / -8.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* out = dst + b * 18;
        const uint16_t d_bits = float_to_half(d);
        out[0] = (uint8_t) (d_bits & 0xffu);
        out[1] = (uint8_t) (d_bits >> 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int q0 = (int) (v[i] * inv + 8.5f);
            int q1 = (int) (v[i + 16] * inv + 8.5f);
            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
            out[2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    });
}

void gather_rows(unsigned gx, unsigned bx, void* st, const uint8_t* src, int64_t row_bytes, const int32_t* idx,
                 int64_t n_rows, uint8_t* dst) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int64_t r = cu.bx();
        if (r >= n_rows) return;
        const uint8_t* s = src + (int64_t) idx[r] * row_bytes;
        uint8_t* d = dst + r * row_bytes;
        for (int64_t i = cu.tx(); i < row_bytes; i += cu.dx()) d[i] = s[i];
    });
}

// ============================================================================ embeddings, metadata, taps

void embed_gather(unsigned gx, unsigned gy, unsigned bx, void* st, const uint8_t* tok_embd, uint32_t tok_type,
                  int64_t n_vocab, const int32_t* tokens, int n_embd, float* out) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int r = cu.by();
        const int i = cu.bx() * cu.dx() + cu.tx();
        if (i >= n_embd) return;
        int64_t tok = (int64_t) tokens[r];
        if (tok < 0 || tok >= n_vocab) tok = 0;
        float v = 0.0f;
        if (tok_type == 0u) {
            v = reinterpret_cast<const float*>(tok_embd)[tok * n_embd + i];
        } else if (tok_type == 1u) {
            v = half_to_float(reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i]);
        } else if (tok_type == 30u) {
            v = bf16f(reinterpret_cast<const uint16_t*>(tok_embd)[tok * n_embd + i]);
        } else if (tok_type == 2u) {   // Q4_0
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
            const float d = half_at(blk);
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = (float) (q - 8) * d;
        } else if (tok_type == 6u) {   // Q5_0
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 22u;
            const float d = half_at(blk);
            const uint32_t qh = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) |
                                ((uint32_t) blk[5] << 24);
            const int j = i & 31;
            const int jl = j & 15;
            const uint8_t b = blk[6 + jl];
            const int lo4 = (j < 16) ? (b & 15) : (b >> 4);
            const int hi1 = (j < 16) ? (((qh >> jl) & 1u) << 4) : (((qh >> (jl + 16)) & 1u) << 4);
            v = (float) ((lo4 | hi1) - 16) * d;
        } else if (tok_type == 8u) {   // Q8_0
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 34u;
            const float d = half_at(blk);
            v = d * (float) (int8_t) blk[2 + (i & 31)];
        } else if (tok_type == 12u) {   // Q4_K
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 144u;
            const float d = half_at(blk);
            const float dmin = half_at(blk + 2);
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0, m0;
            k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[16 + 32 * (sb >> 1) + l];
            const int qv = (sb & 1) ? (b >> 4) : (b & 15);
            v = d * (float) s0 * (float) qv - dmin * (float) m0;
        } else if (tok_type == 13u) {   // Q5_K
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 176u;
            const float d = half_at(blk);
            const float dmin = half_at(blk + 2);
            const int rem = i & 255, sb = rem >> 5, l = rem & 31;
            uint8_t s0, m0;
            k4_scale_min(sb, blk + 4, s0, m0);
            const uint8_t b = blk[48 + 32 * (sb >> 1) + l];
            const uint8_t qh = blk[16 + l];
            const int qv = ((sb & 1) ? (b >> 4) : (b & 15)) + ((qh & (1u << sb)) ? 16 : 0);
            v = d * (float) s0 * (float) qv - dmin * (float) m0;
        } else if (tok_type == 14u) {   // Q6_K
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 210u;
            const float d = half_at(blk + 208);
            const int rem = i & 255;
            const int half = rem >> 7;
            const int rem128 = rem & 127;
            const int q_grp = rem128 >> 5;
            const int l = rem128 & 31;
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            const int is = l >> 4;
            int q = 0;
            if (q_grp == 0) q = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            else if (q_grp == 1) q = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            else if (q_grp == 2) q = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            else q = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            v = d * (float) sc[is + q_grp * 2] * (float) q;
        } else if (tok_type == 20u) {   // IQ4_NL
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 5) + (i >> 5)) * 18u;
            const float d = half_at(blk);
            const int j = i & 31;
            const uint8_t b = blk[2 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = d * (float) iq4nl(q);
        } else if (tok_type == 23u) {   // IQ4_XS
            const uint8_t* blk = tok_embd + (tok * (n_embd >> 8) + (i >> 8)) * 136u;
            const float d = half_at(blk);
            const uint16_t sh = (uint16_t) blk[2] | ((uint16_t) blk[3] << 8);
            const int rem = i & 255, ib = rem >> 5, j = rem & 31;
            const int ls = ((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (float) (ls - 32);
            const uint8_t b = blk[8 + ib * 16 + (j & 15)];
            const int q = (j < 16) ? (b & 15) : (b >> 4);
            v = dl * (float) iq4nl(q);
        }
        out[(size_t) r * n_embd + i] = v;
    });
}

void host_embed_fill(unsigned gx, unsigned bx, void* st, const float* anchor_emb, const float* mask_emb, float* out,
                     int n_embd, int rows) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i >= n_embd) return;
        out[i] = anchor_emb[i];
        const float mv = mask_emb[i];
        for (int r = 1; r < rows; ++r) out[(size_t) r * n_embd + i] = mv;
    });
}

void copy_i32(unsigned gx, unsigned bx, void* st, int32_t* dst, const int32_t* src, int n) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_local_id(2);
        if (i < n) dst[i] = src[i];
    });
}

void iota_pos(unsigned gx, unsigned bx, void* st, int32_t* pos, int32_t pos0, int rows) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i < rows) pos[i] = pos0 + i;
    });
}

void tap_hc_mean(unsigned gx, unsigned gy, unsigned bx, void* st, const float* R, float* out, int64_t out_stride,
                 int n, int hc) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int i = cu.bx() * cu.dx() + cu.tx();
        const int r = cu.by();
        if (i >= n) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
        out[(size_t) r * out_stride + i] = s / (float) hc;
    });
}

void tap_copy_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* src, int64_t src_stride, float* out,
                   int64_t out_stride, int n) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int i = cu.bx() * cu.dx() + cu.tx();
        const int r = cu.by();
        if (i >= n) return;
        out[(size_t) r * out_stride + i] = src[(size_t) r * src_stride + i];
    });
}

// ============================================================================ quantization, norms, convolutions, rotations

void quant_rows(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, int K, int8_t* xq, float* xd) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int blk = cu.bx() * 8 + (cu.tx() >> 5), col = cu.by(), lane = cu.tx() & 31;
        if (blk * 32 >= K) return;
        quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd, lane);
    });
}

void rms_quant(unsigned gx, unsigned bx, void* st, const float* h, const float* gamma, float* xn, int N, float eps,
               int8_t* xq, float* xd) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(8), hd);
        hd.parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* red = ptr(lred);
            const int col = cu.bx(), tid = cu.tx(), warp = tid >> 5, lane = tid & 31;
            float ss = 0.0f;
            for (int i = tid; i < N; i += 256) {
                const float v = h[(size_t) col * N + i];
                ss += v * v;
            }
            ss = wave_sum(ss);
            if (lane == 0) red[warp] = ss;
            sync_block(it);
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) N + eps);
            for (int blk = warp; blk * 32 < N; blk += 8) {
                const int i = blk * 32 + lane;
                const float v = h[(size_t) col * N + i] * scale * gamma[i];
                if (xn) xn[(size_t) col * N + i] = v;
                if (xq) quant_block(v, blk, col, N, xq, xd, lane);
            }
        });
    });
}

void conv_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                const float* base, int H, int group, float* xc, int8_t* xq, float* xd) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int blk = cu.bx() * 8 + (cu.tx() >> 5), b = cu.by(), lane = cu.tx() & 31;
        if (blk * 32 >= H) return;
        const int c = blk * 32 + lane, groups = H / group;
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
            acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
        }
        if (xc) xc[(size_t) b * H + c] = acc;
        if (xq) quant_block(acc, blk, b, H, xq, xd, lane);
    });
}

void conv_rms_quant(unsigned gx, unsigned bx, void* st, const float* x, const float* dyn, int dyn_stride,
                    const float* base, float* h, const float* gamma, float* xn, int H, int group, float eps,
                    int8_t* xq, float* xd) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(32), hd);
        hd.parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* red = ptr(lred);
            const int b = cu.bx(), warp = cu.tx() >> 5, lane = cu.tx() & 31;
            const int groups = H / group, nb = H / 32;
            float v[3];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int blk = warp + j * 32;
                v[j] = 0.0f;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    float acc = 0.0f;
#pragma unroll
                    for (int o = 0; o < 2; ++o) {
                        if (b - o < 0) continue;
                        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                        acc = sycl::fma(k, x[(size_t) (b - o) * H + c], acc);
                    }
                    v[j] = h[(size_t) b * H + c] + acc;
                    h[(size_t) b * H + c] = v[j];
                    ss += v[j] * v[j];
                }
            }
            ss = wave_sum(ss);
            if (lane == 0) red[warp] = ss;
            sync_block(it);
            float tot = 0.0f;
            for (int w = 0; w < 32; ++w) tot += red[w];
            const float scale = sycl::rsqrt(tot / (float) H + eps);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int blk = warp + j * 32;
                if (blk < nb) {
                    const int c = blk * 32 + lane;
                    const float y = v[j] * scale * gamma[c];
                    if (xn) xn[(size_t) b * H + c] = y;
                    if (xq) quant_block(y, blk, b, H, xq, xd, lane);
                }
            }
        });
    });
}

void swiglu_quant(unsigned gx, unsigned gy, unsigned bx, void* st, const float* gate, const float* up, int I,
                  float* out, int8_t* xq, float* xd) {
    Q(st).parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int blk = cu.bx() * 8 + (cu.tx() >> 5), b = cu.by(), lane = cu.tx() & 31;
        if (blk * 32 >= I) return;
        const size_t i = (size_t) b * I + blk * 32 + lane;
        const float g = gate[i];
        const float y = g / (1.0f + sycl::exp(-g)) * up[i];
        if (out) out[i] = y;
        if (xq) quant_block(y, blk, b, I, xq, xd, lane);
    });
}

void rope_inv(unsigned gx, unsigned bx, void* st, double theta, double* inv) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_local_id(2);   // 64 work-items
        inv[i] = sycl::pow(theta, -(double) (2 * i) / (double) kHd);
    });
}

void rope_table_inv(unsigned gx, unsigned bx, void* st, const int32_t* pos, int rows, const double* inv_tab,
                    float* table) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) {
        const int r = (int) it.get_group(2), i = (int) it.get_local_id(2);   // 64 work-items
        if (r >= rows) return;
        const double inv = inv_tab[i];
        double ang = (double) pos[r] * inv;
        const double two_pi = 6.283185307179586476925286766559;
        ang -= two_pi * sycl::rint(ang / two_pi);   // [-pi, pi]
        const float a = (float) ang;
        table[(r * 2 + 0) * 64 + i] = sycl::cos(a);
        table[(r * 2 + 1) * 64 + i] = sycl::sin(a);
    });
}

void norm_rope_qk(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* k, const float* gq,
                  const float* gk, const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(4), hd), ly(sycl::range<1>(kHd), hd);
        hd.parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* red = ptr(lred);
            float* y = ptr(ly);
            const int r = cu.bx(), hh = cu.by(), d = cu.tx();
            const bool isq = hh < q_heads;
            const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
            const float* in = isq ? q : k;
            const float* gamma = isq ? gq : gk;
            float* out = isq ? qo : ko;
            const float x = in[((size_t) r * heads + h) * kHd + d];
            const float ss = wave_sum(x * x);
            if ((d & 31) == 0) red[d >> 5] = ss;
            sync_block(it);
            const float v = x * sycl::rsqrt((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gamma[d];
            y[d] = v;
            sync_block(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            out[((size_t) r * heads + h) * kHd + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        });
    });
}

void kv_ring(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
             const int32_t* pos, const float* table, float* kring, float* vring, int slots, int heads, float eps,
             int64_t* tag, const int32_t* epoch_ptr) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(4), hd), ly(sycl::range<1>(kHd), hd);
        hd.parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* red = ptr(lred);
            float* y = ptr(ly);
            const int r = cu.bx(), h = cu.by(), d = cu.tx();
            const float x = kin[((size_t) r * heads + h) * kHd + d];
            const float ss = wave_sum(x * x);
            if ((d & 31) == 0) red[d >> 5] = ss;
            sync_block(it);
            const float v = x * sycl::rsqrt((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gk[d];
            y[d] = v;
            sync_block(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * kHd + d;
            kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
            vring[at] = vin[((size_t) r * heads + h) * kHd + d];
            if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
        });
    });
}

// ============================================================================ attention

namespace {
constexpr int AS_F32 = 132;
constexpr int PS_F32 = 36;
}  // namespace

void attn_part_f32(unsigned gx, unsigned gy, unsigned bx, void* st, const float* q, const float* kring,
                   const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal,
                   float* part, const int64_t* tag, const int32_t* epoch_ptr) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<sycl::float4> lQs(sycl::range<1>(32 * AS_F32 / 4), hd), lKs(sycl::range<1>(32 * AS_F32 / 4), hd),
            lPs(sycl::range<1>(32 * PS_F32 / 4), hd);
        Local<float> lSc(sycl::range<1>(32 * 33), hd), lm(sycl::range<1>(32), hd), ll(sycl::range<1>(32), hd);
        Local<sycl::float4> lcorr(sycl::range<1>(8), hd);
        Local<unsigned char> lkvalid(sycl::range<1>(32), hd);
        hd.parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* Qs = reinterpret_cast<float*>(ptr(lQs));
            float* Ks = reinterpret_cast<float*>(ptr(lKs));
            float* Ps = reinterpret_cast<float*>(ptr(lPs));
            float* Sc = ptr(lSc);
            float* m_s = ptr(lm);
            float* l_s = ptr(ll);
            float* corr_s = reinterpret_cast<float*>(ptr(lcorr));
            unsigned char* kvalid = ptr(lkvalid);

            const int tile_idx = cu.bx(), chunk = cu.by(), tid = cu.tx();
            const int kvh = tile_idx / q_tiles;
            const int qt = tile_idx % q_tiles;
            const int gqa = n_heads / n_kv;
            const int n_tiles = n_kv * q_tiles;

            const int s = *anchor_pos;
            const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
            const int nctx = s - lo;
            const int nkeys = nctx + n_blk;
            const int k_begin = chunk * kAttnChunk;
            const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
            float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
            if (k_begin >= nkeys) return;

            const float scale = sycl::rsqrt((float) kHd);
            for (int i = tid; i < 32 * (kHd / 4); i += 128) {
                const int a = i / (kHd / 4), d4 = i % (kHd / 4);
                const int row = a >> 2, g = qt * 4 + (a & 3);
                sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                if (row < n_blk && g < gqa) {
                    v = *reinterpret_cast<const sycl::float4*>(q + ((size_t) row * n_heads + kvh * gqa + g) * kHd +
                                                               d4 * 4);
                    v *= scale;
                }
                *reinterpret_cast<sycl::float4*>(&Qs[a * AS_F32 + d4 * 4]) = v;
            }
            if (tid < 32) {
                m_s[tid] = -kInf;
                l_s[tid] = 0.0f;
            }
            float O[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

            const int qg_pv = tid >> 4, dg_pv = tid & 15;
            const int k_end = sycl::min(k_begin + kAttnChunk, nkeys);
            auto fetch = [&](int k0, sycl::float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4), k = k0 + t;
                    sycl::float4 v(0.f, 0.f, 0.f, 0.f);
                    if (k < nctx)
                        v = *reinterpret_cast<const sycl::float4*>(
                            ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d4 * 4);
                    else if (k < nkeys)
                        v = *reinterpret_cast<const sycl::float4*>(blk + ((size_t) (k - nctx) * n_kv + kvh) * kHd +
                                                                   d4 * 4);
                    reg[u] = v;
                }
            };
            auto put = [&](const sycl::float4 (&reg)[8]) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128, t = i / (kHd / 4), d4 = i % (kHd / 4);
                    *reinterpret_cast<sycl::float4*>(&Ks[t * AS_F32 + d4 * 4]) = reg[u];
                }
            };

            sycl::float4 kreg[8], vreg[8];
            fetch(k_begin, kreg, kring, kblk);
            for (int k0 = k_begin; k0 < k_end; k0 += 32) {
                sync_block(it);
                put(kreg);
                if (tid < 32) {
                    const int k = k0 + tid;
                    kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                                      ? 1
                                      : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
                }
                fetch(k0, vreg, vring, vblk);
                sync_block(it);
                if (tid < 64) {
                    const int qg = tid >> 3, kg = tid & 7;
                    float acc[4][4];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
                    for (int d = 0; d < kHd; d += 4) {
                        sycl::float4 qv[4], kv[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            qv[i] = *reinterpret_cast<const sycl::float4*>(&Qs[(qg * 4 + i) * AS_F32 + d]);
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            kv[j] = *reinterpret_cast<const sycl::float4*>(&Ks[(kg * 4 + j) * AS_F32 + d]);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] += qv[i].x() * kv[j].x() + qv[i].y() * kv[j].y() + qv[i].z() * kv[j].z() +
                                             qv[i].w() * kv[j].w();
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2, g = qt * 4 + (qi & 3);
                            bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
                            if (ok) {
                                if (k < nctx) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                                else if (is_causal) ok = (k - nctx) <= row;
                            }
                            Sc[qi * 33 + t] = ok ? acc[i][j] : -kInf;
                        }
                }
                sync_block(it);
                {
                    const int qi = tid >> 2, sub = tid & 3;
                    float v[8], tmax = -kInf;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        v[u] = Sc[qi * 33 + sub * 8 + u];
                        tmax = sycl::fmax(tmax, v[u]);
                    }
                    tmax = sycl::fmax(tmax, xmov<1>(tmax));
                    tmax = sycl::fmax(tmax, xmov<2>(tmax));
                    const float m_old = m_s[qi];
                    const float mn = sycl::fmax(m_old, tmax);
                    const float corr = (m_old == -kInf) ? 0.0f : sycl::exp(m_old - mn);
                    float psum = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float p = (v[u] == -kInf) ? 0.0f : sycl::exp(v[u] - mn);
                        Ps[(sub * 8 + u) * PS_F32 + qi] = p;
                        psum += p;
                    }
                    psum += xmov<1>(psum);
                    psum += xmov<2>(psum);
                    if (sub == 0) {
                        l_s[qi] = l_s[qi] * corr + psum;
                        m_s[qi] = mn;
                        corr_s[qi] = corr;
                    }
                }
                sync_block(it);
                put(vreg);
                if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
                sync_block(it);
                {
                    const sycl::float4 c4 = *reinterpret_cast<const sycl::float4*>(&corr_s[qg_pv * 4]);
                    const float cr[4] = {c4.x(), c4.y(), c4.z(), c4.w()};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
                    for (int t = 0; t < 32; ++t) {
                        const sycl::float4 p4 = *reinterpret_cast<const sycl::float4*>(&Ps[t * PS_F32 + qg_pv * 4]);
                        const sycl::float4 va = *reinterpret_cast<const sycl::float4*>(&Ks[t * AS_F32 + dg_pv * 8]);
                        const sycl::float4 vb =
                            *reinterpret_cast<const sycl::float4*>(&Ks[t * AS_F32 + dg_pv * 8 + 4]);
                        const float pv[4] = {p4.x(), p4.y(), p4.z(), p4.w()};
                        const float vv[8] = {va.x(), va.y(), va.z(), va.w(), vb.x(), vb.y(), vb.z(), vb.w()};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) O[i][j] = sycl::fma(pv[i], vv[j], O[i][j]);
                    }
                }
            }
            sync_block(it);
            if (tid < 32) {
                pbase[tid * 130] = m_s[tid];
                pbase[tid * 130 + 1] = l_s[tid];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j] = O[i][j];
            }
        });
    });
}

// ---------------------------------------------------------------------------- the XMX attention
// attn_part_tc and kv_ring_bf16 of the CUDA file on Xe's dpas (8 x 16 x 16, bf16 in, float sums): the same work-group
// grid (a tile of 32 queries = 8 block rows x 4 heads of one KV head, a chunk of 64 keys), the same part[] rows (m, l,
// the 128 unnormalized sums) for attn_merge, Q, K, V and the probabilities rounded to bf16 as the CUDA kernel does.  A
// work-group is 4 sub-groups of 16, one per 8 queries, each over the chunk's 64 keys at once (the CUDA kernel takes
// them 32 at a time with a running maximum: the same sums up to rounding).  The chunk's K goes to local memory as rows
// of bf16, V as pairs of keys (dpas's B for P x V).

namespace {
constexpr int kBf16AB = 0x1000 | 0x2000;   // MatrixAPackedBFloat16INTEL | MatrixBPackedBFloat16INTEL
constexpr int kKPitch = 68;                // a key's 128 bf16 as 64 dwords, + 4 against bank conflicts
inline uint16_t f2bf(float f) {            // to nearest, ties to even (CUDA's __float2bfloat16_rn)
    uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
inline uint32_t f2bf2(float lo, float hi) { return (uint32_t) f2bf(lo) | ((uint32_t) f2bf(hi) << 16); }

// QT: the query tiles of a KV head one work-group takes (1, or 2 = both tiles of a KV head with q_tiles 2, sharing the
// chunk's K and V in local memory: half the loads; each tile's sums are QT 1's, the same bits).
template <bool KV_BF16, int QT>
void attn_part_xmx_t(unsigned gx, unsigned gy, void* st, const float* q, const void* kring, const void* vring,
                     const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots, int window,
                     int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part, const int64_t* tag,
                     const int32_t* epoch_ptr) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<uint32_t> lK(sycl::range<1>(kAttnChunk * kKPitch), hd), lV(sycl::range<1>(kAttnChunk / 2 * kHd), hd);
        Local<unsigned char> lvalid(sycl::range<1>(kAttnChunk), hd);
        hd.parallel_for(G(gx / QT, gy, 64 * QT), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            using namespace strata::poly::xe;
            const Cu cu{it};
            uint32_t* Ks = ptr(lK);
            uint32_t* Vp = ptr(lV);
            unsigned char* kvalid = ptr(lvalid);
            const int chunk = cu.by(), tid = cu.tx();
            const int tile_idx = cu.bx() * QT + (tid >> 6);
            const int sgi = (tid >> 4) & 3, lane = tid & 15;
            const int kvh = tile_idx / q_tiles, qt = tile_idx % q_tiles;
            const int gqa = n_heads / n_kv, n_tiles = n_kv * q_tiles;
            const int s = *anchor_pos;
            const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
            const int nctx = s - lo;
            const int nkeys = nctx + n_blk;
            const int k_begin = chunk * kAttnChunk;
            const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
            float* const pbase = part + (((size_t) chunk * n_tiles + tile_idx) * 32) * 130;
            if (k_begin >= nkeys) return;

            // the chunk's keys: 32 pairs x 8 pieces of 16 dims; V as pairs of keys, a dword a dim
            auto load = [&](int k, int d0, uint32_t (&kw)[8], uint32_t (&vw)[8]) {
                if (k < nctx && KV_BF16) {
                    const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d0;
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(kring) + off);
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(vring) + off);
#pragma unroll
                    for (int j = 0; j < 8; ++j) kw[j] = kp[j], vw[j] = vp[j];
                } else if (k < nkeys) {
                    const float *kf, *vf;
                    if (k < nctx) {
                        const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kHd + d0;
                        kf = static_cast<const float*>(kring) + off;
                        vf = static_cast<const float*>(vring) + off;
                    } else {
                        const size_t off = ((size_t) (k - nctx) * n_kv + kvh) * kHd + d0;
                        kf = kblk + off;
                        vf = vblk + off;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) kw[j] = f2bf2(kf[2 * j], kf[2 * j + 1]), vw[j] = f2bf2(vf[2 * j], vf[2 * j + 1]);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) kw[j] = 0u, vw[j] = 0u;
                }
            };
            for (int i = tid; i < kAttnChunk / 2 * 8; i += 64 * QT) {
                const int p = i >> 3, d0 = (i & 7) * 16, t = 2 * p;
                uint32_t kw0[8], vw0[8], kw1[8], vw1[8];
                load(k_begin + t, d0, kw0, vw0);
                load(k_begin + t + 1, d0, kw1, vw1);
#pragma unroll
                for (int j = 0; j < 8; ++j) Ks[t * kKPitch + d0 / 2 + j] = kw0[j], Ks[(t + 1) * kKPitch + d0 / 2 + j] = kw1[j];
                uint32_t* vd = Vp + p * kHd + d0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vd[2 * j] = (vw0[j] & 0xffffu) | (vw1[j] << 16);
                    vd[2 * j + 1] = (vw0[j] >> 16) | (vw1[j] & 0xffff0000u);
                }
            }
            if (tid < kAttnChunk) {
                const int k = k_begin + tid;
                kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys)
                                  ? 1
                                  : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
            }
            sync_block(it);

            // this sub-group's 8 queries (qi = 8 sgi + r: block row qi / 4, head qt * 4 + r % 4), scaled, as dpas's A
            const float scale = sycl::rsqrt((float) kHd);
            s8v a[kHd / 16];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = (sgi * 8 + r) >> 2;
                const int g = qt * 4 + (r & 3);
                const float* qp = q + ((size_t) row * n_heads + kvh * gqa + g) * kHd + lane;
#pragma unroll
                for (int ks = 0; ks < kHd / 16; ++ks)
                    a[ks][r] = (short) f2bf(row < n_blk && g < gqa ? qp[ks * 16] * scale : 0.0f);
            }
            // S: lane = key nt * 16 + lane, element r = query
            f8v sc[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt] = 0.0f;
                const uint32_t* kr = Ks + (nt * 16 + lane) * kKPitch;
#pragma unroll
                for (int ks = 0; ks < kHd / 16; ++ks) {
                    i8v b;
#pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = (int) kr[ks * 8 + i];
                    sc[nt] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a[ks], b, sc[nt], kBf16AB);
                }
            }
            const auto sg = it.get_sub_group();
            float m[8], l[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = (sgi * 8 + r) >> 2;
                const int g = qt * 4 + (r & 3);
                float mx = -kInf;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int t = nt * 16 + lane, k = k_begin + t;
                    bool ok = (row < n_blk) && (g < gqa) && (k < nkeys);
                    if (ok) {
                        if (k < nctx) ok = (window <= 0 || (lo + k) > (s + row - window)) && (kvalid[t] != 0);
                        else if (is_causal) ok = (k - nctx) <= row;
                    }
                    if (!ok) sc[nt][r] = -kInf;
                    mx = sycl::fmax(mx, sc[nt][r]);
                }
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
                m[r] = mx;
            }
            s8v ap[4];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float v = sc[nt][r];
                    const float p = (v == -kInf) ? 0.0f : sycl::exp(v - m[r]);
                    ap[nt][r] = (short) f2bf(p);
                    sum += p;
                }
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                l[r] = sum;
            }
            // O = P x V: lane = dim dt * 16 + lane, element r = query
            float* prow = pbase + (size_t) (sgi * 8) * 130;
#pragma unroll
            for (int dt = 0; dt < kHd / 16; ++dt) {
                f8v o = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    i8v b;
#pragma unroll
                    for (int i = 0; i < 8; ++i) b[i] = (int) Vp[(kk * 8 + i) * kHd + dt * 16 + lane];
                    o = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, ap[kk], b, o, kBf16AB);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) prow[(size_t) r * 130 + 2 + dt * 16 + lane] = o[r];
            }
            if (lane < 8) {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (r == lane) prow[(size_t) r * 130] = m[r], prow[(size_t) r * 130 + 1] = l[r];
            }
        });
    });
}
}  // namespace

void attn_part_xmx(bool kv_bf16, unsigned gx, unsigned gy, void* st, const float* q, const void* kring,
                   const void* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos, int ring_slots,
                   int window, int n_heads, int n_kv, int q_tiles, int n_blk, int is_causal, float* part,
                   const int64_t* tag, const int32_t* epoch_ptr, int pair_arg) {
    // STRATA_SYCL_DF2_ATTN_PAIR=0: a work-group a query tile (each tile loads the chunk's K and V itself)
    static const bool pair_env = [] { const char* e = std::getenv("STRATA_SYCL_DF2_ATTN_PAIR"); return !(e && e[0] == '0'); }();
    const bool pair = pair_arg < 0 ? pair_env : pair_arg != 0;
#define STRATA_DF2_ATTN(B, T) attn_part_xmx_t<B, T>(gx, gy, st, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, \
                                window, n_heads, n_kv, q_tiles, n_blk, is_causal, part, tag, epoch_ptr)
    if (pair && q_tiles == 2 && gx % 2 == 0) {
        if (kv_bf16) STRATA_DF2_ATTN(true, 2); else STRATA_DF2_ATTN(false, 2);
    } else {
        if (kv_bf16) STRATA_DF2_ATTN(true, 1); else STRATA_DF2_ATTN(false, 1);
    }
#undef STRATA_DF2_ATTN
}

void kv_ring_bf16(unsigned gx, unsigned gy, unsigned bx, void* st, const float* kin, const float* vin, const float* gk,
                  const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int heads,
                  float eps, int64_t* tag, const int32_t* epoch_ptr) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(4), hd), ly(sycl::range<1>(kHd), hd);
        hd.parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* red = ptr(lred);
            float* y = ptr(ly);
            const int r = cu.bx(), h = cu.by(), d = cu.tx();
            const float x = kin[((size_t) r * heads + h) * kHd + d];
            const float ss = wave_sum(x * x);
            if ((d & 31) == 0) red[d >> 5] = ss;
            sync_block(it);
            const float v = x * sycl::rsqrt((red[0] + red[1] + red[2] + red[3]) / (float) kHd + eps) * gk[d];
            y[d] = v;
            sync_block(it);
            const int i = d & 63;
            const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
            const int slot = (int) (pos[r] % slots);
            const size_t at = ((size_t) h * slots + slot) * kHd + d;
            kring[at] = f2bf(d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
            vring[at] = f2bf(vin[((size_t) r * heads + h) * kHd + d]);
            if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
        });
    });
}

bool xmx_bf16(void* st) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    const sycl::device d = Q(st).get_device();
    for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>())
        if (c.atype == mx::matrix_type::bf16 && c.btype == mx::matrix_type::bf16 && c.nsize == 16 && c.ksize == 16)
            return true;
    return false;
}

void attn_merge(unsigned gx, unsigned bx, void* st, const float* part, const int32_t* anchor_pos, int window,
                int n_heads, int n_kv, int q_tiles, int n_blk, float* ao_out, int8_t* xq, float* xd) {
    Q(st).parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int a = cu.bx();
        const int tile_idx = a >> 5, qi = a & 31, d = cu.tx();
        const int kvh = tile_idx / q_tiles;
        const int qt = tile_idx % q_tiles;
        const int gqa = n_heads / n_kv;
        const int n_tiles = n_kv * q_tiles;
        const int row = qi >> 2, g = qt * 4 + (qi & 3);
        if (row >= n_blk || g >= gqa) return;

        const int s = *anchor_pos;
        const int lo = (window > 0 && s - (window - 1) > 0) ? s - (window - 1) : 0;
        const int nkeys = (s - lo) + n_blk;
        int active_chunks = (nkeys + kAttnChunk - 1) / kAttnChunk;
        if (active_chunks < 1) active_chunks = 1;
        if (active_chunks > kMaxAttnChunks) active_chunks = kMaxAttnChunks;

        float M = -kInf;
        for (int c = 0; c < active_chunks; ++c) M = sycl::fmax(M, part[(((size_t) c * n_tiles + tile_idx) * 32 + qi) * 130]);
        float L = 0.0f, o = 0.0f;
        for (int c = 0; c < active_chunks; ++c) {
            const float* p = part + (((size_t) c * n_tiles + tile_idx) * 32 + qi) * 130;
            const float mc = p[0];
            const float w = (mc == -kInf) ? 0.0f : sycl::exp(mc - M);
            L += p[1] * w;
            o = sycl::fma(p[2 + d], w, o);
        }
        const float val = L > 0.0f ? o / L : 0.0f;
        const int qh = kvh * gqa + g;
        if (ao_out != nullptr) ao_out[((size_t) row * n_heads + qh) * kHd + d] = val;
        if (xq != nullptr) quant_block(val, qh * (kHd / 32) + (d >> 5), row, n_heads * kHd, xq, xd, d & 31);
    });
}

// ============================================================================ products

namespace {

template <int WARPS, int R, int UNR>
void gemm8_rows_t(unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    Q(st).parallel_for(G(gx, 1, WARPS * 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        constexpr int SUBS = 8 / R;
        const int warp = cu.tx() >> 5, lane = cu.tx() & 31;
        const int wi = cu.bx() * WARPS + warp;
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        if (row_g >= segs.total_rows) return;
        const Seg sg = pick_seg(segs, row_g);
        const int row0 = row_g - sg.row0;
        const int nb = n_in / 32, steps = nb / 16;
        const sycl::int4* wq =
            reinterpret_cast<const sycl::int4*>(static_cast<const int8_t*>(sg.q) + (size_t) row0 * n_in) + lane +
            sub * R * 32;
        const uint16_t* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
        const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq) + lane;
        float acc[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
        for (int s = 0; s < steps; ++s) {
            sycl::int4 w[R];
            float dw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[r] = wq[(size_t) s * 256 + r * 32];
                dw[r] = half_to_float(wd[(size_t) s * 128 + r * 16]);
            }
            float xs[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + s * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const sycl::int4 x = xv[(size_t) c * (n_in / 16) + s * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = dot4(w[r].x(), x.x());
                    isum += dot4(w[r].y(), x.y());
                    isum += dot4(w[r].z(), x.z());
                    isum += dot4(w[r].w(), x.w());
                    acc[r][c] = sycl::fma(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
        reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
    });
}

template <int WARPS, int R, int UNR>
void gemm4_rows_t(unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd, int n_in, int ncols) {
    Q(st).parallel_for(G(gx, 1, WARPS * 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        constexpr int SUBS = 8 / R;
        const int warp = cu.tx() >> 5, lane = cu.tx() & 31;
        const int wi = cu.bx() * WARPS + warp;
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        if (row_g >= segs.total_rows) return;
        const Seg sg = pick_seg(segs, row_g);
        const int row0 = row_g - sg.row0;
        const int nb = n_in / 32, steps = nb / 16;
        const sycl::uint2* wq =
            reinterpret_cast<const sycl::uint2*>(static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (n_in / 2)) +
            lane + sub * R * 32;
        const uint16_t* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
        const sycl::int4* xv = reinterpret_cast<const sycl::int4*>(xq) + lane;
        float acc[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
        for (int s = 0; s < steps; ++s) {
            sycl::int4 w[R];
            float dw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const sycl::uint2 raw = wq[(size_t) s * 256 + r * 32];
                w[r] = sycl::int4((int) (raw.x() & 0x0F0F0F0Fu), (int) ((raw.x() >> 4) & 0x0F0F0F0Fu),
                                  (int) (raw.y() & 0x0F0F0F0Fu), (int) ((raw.y() >> 4) & 0x0F0F0F0Fu));
                dw[r] = half_to_float(wd[(size_t) s * 128 + r * 16]);
            }
            float xs[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + s * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const sycl::int4 x = xv[(size_t) c * (n_in / 16) + s * 32];
                int xsum = dot4(0x01010101, x.x());
                xsum += dot4(0x01010101, x.y());
                xsum += dot4(0x01010101, x.z());
                xsum += dot4(0x01010101, x.w());
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = dot4(w[r].x(), x.x());
                    isum += dot4(w[r].y(), x.y());
                    isum += dot4(w[r].z(), x.z());
                    isum += dot4(w[r].w(), x.w());
                    acc[r][c] = sycl::fma(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
                }
            }
        }
        reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
    });
}

// gemm_tc and gemm_batch_tc of the CUDA file on Xe's int8 dpas: a work-group of 4 sub-groups of 16 takes 16 rows (two
// of the 8-row tiles the weights are laid out in) and up to 8 * NCT columns; sub-group w blocks 4 w .. 4 w + 3 of each
// step of 16 (a lane reads its row's four in a row), and the four partial sums add as (0 + 1) + (2 + 3).  In a dpas
// the columns are A (8 rows of 32 int8, one 2D block load; rows past the last column read as zeros) and the weights B
// (lane = row, its block's 32 int8): a block's exact integer dot, then sum += (d_w * d_x) * dot, as gemm8_rows and
// gemm4_rows (Q4_0: the nibble minus 8, the CUDA kernels' u4 -> s8).
namespace {
constexpr int kS8AB = 0x1 | 0x2 | 0x10 | 0x20;   // signed, packed int8 A and B
inline uint32_t u4x4_to_s8x4(uint32_t q) { return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu); }

template <bool Q4, int NCT>
void gemm_xmx_t(unsigned gx, unsigned gy, void* st, const Segs& segs, const int8_t* xq, const float* xd, int n_in,
                int ncols) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lred(sycl::range<1>(3 * NCT * 8 * 16), hd);
        hd.parallel_for(G(gx, gy, 64), [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            using namespace strata::poly::xe;
            const Cu cu{it};
            float* red = ptr(lred);
            const int tid = cu.tx(), w = tid >> 4, lane = tid & 15;
            const int row_g = cu.bx() * 16, c_base = cu.by() * 8 * NCT;
            if (row_g >= segs.total_rows) return;
            const Seg sg = pick_seg(segs, row_g);
            const int row0 = row_g - sg.row0;
            const int nb = n_in / 32, steps = nb / 16;
            const int trow = row0 + (lane >> 3) * 8, tr = lane & 7;   // this lane's row: tile row0 or row0 + 8, row tr
            // sub-group w: blocks 4 w .. 4 w + 3 of each step (16 blocks), a lane's 4 blocks of its row in a row
            const uint8_t* wq = static_cast<const uint8_t*>(sg.q) + (size_t) trow * (Q4 ? n_in / 2 : n_in) +
                                tr * (Q4 ? 256 : 512) + w * (Q4 ? 64 : 128);
            const uint16_t* wd = sg.d + (size_t) trow * nb + tr * 16 + w * 4;
            float acc[NCT][8];
#pragma unroll
            for (int ct = 0; ct < NCT; ++ct)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[ct][r] = 0.0f;
            for (int stp = 0; stp < steps; ++stp) {
                i8v bw[4];
                if constexpr (Q4) {
                    const u4a* p = reinterpret_cast<const u4a*>(wq + (size_t) stp * 2048);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const u4a v = p[j];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            bw[j][2 * e] = (int) u4x4_to_s8x4(v[e] & 0x0F0F0F0Fu);
                            bw[j][2 * e + 1] = (int) u4x4_to_s8x4((v[e] >> 4) & 0x0F0F0F0Fu);
                        }
                    }
                } else {
                    const u4a* p = reinterpret_cast<const u4a*>(wq + (size_t) stp * 4096);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const u4a lo = p[2 * j], hi = p[2 * j + 1];
#pragma unroll
                        for (int e = 0; e < 4; ++e) bw[j][e] = (int) lo[e], bw[j][4 + e] = (int) hi[e];
                    }
                }
                const u2a dwr = *reinterpret_cast<const u2a*>(wd + (size_t) stp * 128);
                float dw[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) dw[j] = half_to_float((uint16_t) ((j & 1) ? dwr[j >> 1] >> 16 : dwr[j >> 1] & 0xffffu));
#pragma unroll
                for (int ct = 0; ct < NCT; ++ct) {
                    const int c0 = c_base + ct * 8;
                    if (c0 >= ncols) break;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int b = stp * 16 + w * 4 + j;
                        s8v a;   // columns c0 .. c0 + 7 (rows past ncols read as zeros), the block's 32 int8
                        i2v co;
                        co.x = b * 16;
                        co.y = c0;
                        __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 1, xq, n_in, ncols, n_in, co, &a);
                        i8v zero = 0;
                        const i8v d = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, a, bw[j], zero, kS8AB);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float dx = c0 + r < ncols ? xd[(size_t) (c0 + r) * nb + b] : 0.0f;
                            acc[ct][r] = sycl::fma(dw[j] * dx, (float) d[r], acc[ct][r]);
                        }
                    }
                }
            }
            if (w > 0) {
#pragma unroll
                for (int ct = 0; ct < NCT; ++ct)
#pragma unroll
                    for (int r = 0; r < 8; ++r) red[(((w - 1) * NCT + ct) * 8 + r) * 16 + lane] = acc[ct][r];
            }
            sync_block(it);
            if (w == 0) {
#pragma unroll
                for (int ct = 0; ct < NCT; ++ct) {
                    const int c0 = c_base + ct * 8;
                    if (c0 >= ncols) break;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (c0 + r >= ncols) break;
                        const float v = (acc[ct][r] + red[((0 * NCT + ct) * 8 + r) * 16 + lane]) +
                                        (red[((1 * NCT + ct) * 8 + r) * 16 + lane] + red[((2 * NCT + ct) * 8 + r) * 16 + lane]);
                        sg.y[(size_t) (c0 + r) * sg.n_out + row0 + lane] = v;
                    }
                }
            }
        });
    });
}
}  // namespace

template <int WARPS, int R>
void gemm_bf16_f32_t(unsigned gx, void* st, const Segs& segs, const float* x, int n_in, int ncols) {
    Q(st).parallel_for(G(gx, 1, WARPS * 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int warp = cu.tx() >> 5, lane = cu.tx() & 31;
        const int row_g = (cu.bx() * WARPS + warp) * R;
        if (row_g >= segs.total_rows) return;
        const Seg sg = pick_seg(segs, row_g);
        const int row0 = row_g - sg.row0;
        const uint16_t* wbase = static_cast<const uint16_t*>(sg.q) + (size_t) row0 * n_in;
        float acc[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
        const int n8 = n_in >> 3;
        for (int k8 = lane; k8 < n8; k8 += 32) {
            sycl::uint4 wraw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wraw[r] = *reinterpret_cast<const sycl::uint4*>(wbase + (size_t) r * n_in + k8 * 8);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c >= ncols) break;
                const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(x + (size_t) c * n_in + k8 * 8);
                const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(x + (size_t) c * n_in + k8 * 8 + 4);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = acc[r][c];
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].x() & 0xffffu)), xa.x(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].x() >> 16)), xa.y(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].y() & 0xffffu)), xa.z(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].y() >> 16)), xa.w(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].z() & 0xffffu)), xb.x(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].z() >> 16)), xb.y(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].w() & 0xffffu)), xb.z(), s);
                    s = sycl::fma(bf16f((uint16_t) (wraw[r].w() >> 16)), xb.w(), s);
                    acc[r][c] = s;
                }
            }
        }
        reduce_store_cols<R>(acc, lane, ncols, sg, row0);
    });
}

}  // namespace

void gemm8_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols) {
    if (W == 2 && R == 2 && U == 2) gemm8_rows_t<2, 2, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 4 && R == 1 && U == 8) gemm8_rows_t<4, 1, 8>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 8 && R == 2 && U == 2) gemm8_rows_t<8, 2, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 4 && R == 4 && U == 2) gemm8_rows_t<4, 4, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else throw std::invalid_argument("dflash2 sycl: no gemm8_rows variant for this (W, R, U)");
}

void gemm4_rows(int W, int R, int U, unsigned gx, void* st, const Segs& segs, const int8_t* xq, const float* xd,
                int n_in, int ncols) {
    if (W == 2 && R == 2 && U == 2) gemm4_rows_t<2, 2, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 2 && R == 2 && U == 1) gemm4_rows_t<2, 2, 1>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 1 && R == 1 && U == 1) gemm4_rows_t<1, 1, 1>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 4 && R == 1 && U == 8) gemm4_rows_t<4, 1, 8>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 8 && R == 2 && U == 2) gemm4_rows_t<8, 2, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else if (W == 4 && R == 4 && U == 2) gemm4_rows_t<4, 4, 2>(gx, st, segs, xq, xd, n_in, ncols);
    else throw std::invalid_argument("dflash2 sycl: no gemm4_rows variant for this (W, R, U)");
}

void gemm_bf16_f32(int W, int R, unsigned gx, void* st, const Segs& segs, const float* x, int n_in, int ncols) {
    if (W == 4 && R == 1) gemm_bf16_f32_t<4, 1>(gx, st, segs, x, n_in, ncols);
    else if (W == 4 && R == 2) gemm_bf16_f32_t<4, 2>(gx, st, segs, x, n_in, ncols);
    else throw std::invalid_argument("dflash2 sycl: no gemm_bf16_f32 variant for this (W, R)");
}

void gemm_xmx(bool q4, bool batch, unsigned gx, unsigned gy, void* st, const Segs& segs, const int8_t* xq,
              const float* xd, int n_in, int ncols) {
    if (q4) {
        if (batch) gemm_xmx_t<true, 8>(gx, gy, st, segs, xq, xd, n_in, ncols);
        else gemm_xmx_t<true, 1>(gx, gy, st, segs, xq, xd, n_in, ncols);
    } else {
        if (batch) gemm_xmx_t<false, 8>(gx, gy, st, segs, xq, xd, n_in, ncols);
        else gemm_xmx_t<false, 1>(gx, gy, st, segs, xq, xd, n_in, ncols);
    }
}

bool xmx_s8(void* st) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    const sycl::device d = Q(st).get_device();
    for (const auto& c : d.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>())
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 && c.nsize == 16 && c.ksize == 32)
            return true;
    return false;
}

// ============================================================================ top 16 and the selector

void topk_part(unsigned gx, unsigned gy, unsigned bx, void* st, const float* logits, int n, float* cval,
               int32_t* cidx) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lsv(sycl::range<1>(256 * (kTopK + 1)), hd), lwv(sycl::range<1>(8), hd);
        Local<int> lsi(sycl::range<1>(256 * (kTopK + 1)), hd), lwi(sycl::range<1>(8), hd), lwt(sycl::range<1>(8), hd);
        hd.parallel_for(G(gx, gy, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* sv = ptr(lsv);
            int* si = ptr(lsi);
            float* wv = ptr(lwv);
            int* wi = ptr(lwi);
            int* wt = ptr(lwt);
            const int row = cu.bx(), blk = cu.by(), tid = cu.tx();
            const int lane = tid & 31, warp = tid >> 5;
            const int cs = (n + kTopBlocks - 1) / kTopBlocks;
            const int c0 = blk * cs, c1 = sycl::min(c0 + cs, n);
            float lv[kTopK];
            int li[kTopK];
#pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                lv[j] = -kInf;
                li[j] = 0x7fffffff;
            }
            const float* lrow = logits + (size_t) row * n;
            for (int i = c0 + tid; i < c1; i += 256) {
                float v = lrow[i];
                int id = i;
                if (!(v > lv[kTopK - 1])) continue;
#pragma unroll
                for (int j = 0; j < kTopK; ++j) {
                    if (v > lv[j]) {
                        const float tv = lv[j];
                        const int ti = li[j];
                        lv[j] = v;
                        li[j] = id;
                        v = tv;
                        id = ti;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < kTopK; ++j) {
                sv[tid * (kTopK + 1) + j] = lv[j];
                si[tid * (kTopK + 1) + j] = li[j];
            }
            int head = 0;
            for (int k = 0; k < kTopK; ++k) {
                float v = head < kTopK ? sv[tid * (kTopK + 1) + head] : -kInf;
                int id = head < kTopK ? si[tid * (kTopK + 1) + head] : 0x7fffffff;
                int who = tid;
                topk_step3<16>(v, id, who);
                topk_step3<8>(v, id, who);
                topk_step3<4>(v, id, who);
                topk_step3<2>(v, id, who);
                topk_step3<1>(v, id, who);
                if (lane == 0) {
                    wv[warp] = v;
                    wi[warp] = id;
                    wt[warp] = who;
                }
                sync_block(it);
                float bv = wv[0];
                int bi = wi[0], bw = wt[0];
                for (int w = 1; w < 8; ++w) {
                    if (better_cand(wv[w], wi[w], bv, bi)) {
                        bv = wv[w];
                        bi = wi[w];
                        bw = wt[w];
                    }
                }
                if (tid == 0) {
                    const size_t o = ((size_t) row * kTopBlocks + blk) * kTopK + k;
                    cval[o] = bv;
                    cidx[o] = (bv == -kInf) ? -1 : bi;
                }
                if (tid == bw) ++head;
                sync_block(it);
            }
        });
    });
}

void topk_merge(unsigned gx, unsigned bx, void* st, const float* cval, const int32_t* cidx, const int32_t* idx_map,
                int n_blocks, float* val, int32_t* tok) {
    // the CUDA kernel's shared arrays are kMaxTopBlocks * kTopK long; these are the n_blocks * kTopK it uses
    const int nc = n_blocks * kTopK;
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lsv(sycl::range<1>((size_t) nc), hd), lwv(sycl::range<1>(8), hd);
        Local<int> lsi(sycl::range<1>((size_t) nc), hd), lwi(sycl::range<1>(8), hd), lwp(sycl::range<1>(8), hd);
        hd.parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* sv = ptr(lsv);
            int* si = ptr(lsi);
            float* wv = ptr(lwv);
            int* wi = ptr(lwi);
            int* wp = ptr(lwp);
            const int row = cu.bx(), tid = cu.tx();
            for (int i = tid; i < nc; i += 256) {
                sv[i] = cval[(size_t) row * nc + i];
                si[i] = cidx[(size_t) row * nc + i];
            }
            sync_block(it);
            for (int k = 0; k < kTopK; ++k) {
                float bv = -kInf;
                int bi = 0x7fffffff, bp = -1;
                for (int i = tid; i < nc; i += 256) {
                    if (si[i] >= 0 && better_cand(sv[i], si[i], bv, bi)) {
                        bv = sv[i];
                        bi = si[i];
                        bp = i;
                    }
                }
                topk_step3<16>(bv, bi, bp);
                topk_step3<8>(bv, bi, bp);
                topk_step3<4>(bv, bi, bp);
                topk_step3<2>(bv, bi, bp);
                topk_step3<1>(bv, bi, bp);
                if ((tid & 31) == 0) {
                    wv[tid >> 5] = bv;
                    wi[tid >> 5] = bi;
                    wp[tid >> 5] = bp;
                }
                sync_block(it);
                if (tid == 0) {
                    float v = wv[0];
                    int ix = wi[0], p = wp[0];
                    for (int w = 1; w < 8; ++w) {
                        if (better_cand(wv[w], wi[w], v, ix)) {
                            v = wv[w];
                            ix = wi[w];
                            p = wp[w];
                        }
                    }
                    if (p >= 0) si[p] = -1;
                    val[row * kTopK + k] = v;
                    tok[row * kTopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
                }
                sync_block(it);
            }
        });
    });
}

namespace {
template <bool Q4>
void select_t(unsigned gx, unsigned bx, void* st, const float* hp, const float* unary, const int32_t* tok,
              const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size, float out_mult,
              float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, const int32_t* draw_meta,
              int32_t* out_q_ids, float* out_q_p) {
    Q(st).submit([&](sycl::handler& hd) {
        Local<float> lvp(sycl::range<1>(256), hd), lsc(sycl::range<1>(kTopK), hd);
        Local<int> lprev(sycl::range<1>(1), hd);
        hd.parallel_for(G(gx, 1, bx), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* vp = ptr(lvp);
            float* sc = ptr(lsc);
            int* prev = ptr(lprev);
            const int tid = cu.tx(), w = tid >> 5, lane = tid & 31;
            if (tid == 0) {
                int a = *anchor_tok;
                if (a < 0 || (int64_t) a >= vocab_size) a = 0;
                prev[0] = a;
            }
            sync_block(it);
            for (int i = 0; i < rows; ++i) {
                if constexpr (Q4) {
                    vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev[0] * (rank / 32 * 18),
                                       tid) *
                              hp[(size_t) i * rank + tid];
                } else {
                    vp[tid] = bf16f(pred_cb[(size_t) prev[0] * rank + tid]) * hp[(size_t) i * rank + tid];
                }
                sync_block(it);
                for (int j = w * 2; j < w * 2 + 2; ++j) {
                    const int t = tok[i * kTopK + j];
                    const bool valid = t >= 0 && (int64_t) t < vocab_size;
                    float acc = 0.0f;
                    if (valid) {
                        if constexpr (Q4) {
                            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc = sycl::fma(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                        } else {
                            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                            const uint32_t u[4] = {raw.x(), raw.y(), raw.z(), raw.w()};
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                acc = sycl::fma(sycl::bit_cast<float>(u[e] << 16), vp[lane * 8 + e * 2], acc);
                                acc = sycl::fma(sycl::bit_cast<float>(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                            }
                        }
                    }
                    acc = wave_sum(acc);
                    if (lane == 0) {
                        float s = valid ? (unary[i * kTopK + j] * out_mult + acc) : -kInf;
                        if (valid && softcap > 0.0f) s = softcap * sycl::tanh(s / softcap);
                        sc[j] = s;
                    }
                }
                sync_block(it);
                if (tid == 0) {
                    int bj = 0;
                    float bv = sc[0];
                    for (int j = 1; j < kTopK; ++j) {
                        if (sc[j] > bv || (sc[j] == bv && tok[i * kTopK + j] < tok[i * kTopK + bj])) {
                            bv = sc[j];
                            bj = j;
                        }
                    }
                    float z = 0.0f;
                    for (int j = 0; j < kTopK; ++j) z += (sc[j] == -kInf) ? 0.0f : sycl::exp(sc[j] - bv);

                    const float draw_temp = draw_meta ? sycl::bit_cast<float>(draw_meta[0]) : 0.0f;
                    int pick = bj;
                    if (draw_temp > 0.0f) {
                        const uint64_t seed =
                            (uint64_t) (uint32_t) draw_meta[1] | ((uint64_t) (uint32_t) draw_meta[2] << 32);
                        const uint64_t counter =
                            (uint64_t) (uint32_t) draw_meta[3] | ((uint64_t) (uint32_t) draw_meta[4] << 32);
                        const float inv_t = 1.0f / draw_temp;
                        float qw[kTopK];
                        float zt = 0.0f;
                        for (int j = 0; j < kTopK; ++j) {
                            const float e = (sc[j] == -kInf) ? 0.0f : ((sc[j] == bv) ? 1.0f : sycl::exp((sc[j] - bv) * inv_t));
                            qw[j] = e;
                            zt += e;
                        }
                        if (zt > 0.0f) {
                            const float inv_zt = 1.0f / zt;
                            const float u = philox_uniform(seed, counter + (uint64_t) i);
                            float cum = 0.0f;
                            int chosen = -1;
                            int last_pos = bj;
                            for (int j = 0; j < kTopK; ++j) {
                                const float pj = qw[j] * inv_zt;
                                if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                                if (out_q_p) out_q_p[i * kTopK + j] = pj;
                                if (pj > 0.0f) {
                                    last_pos = j;
                                    cum += pj;
                                    if (chosen < 0 && u < cum) chosen = j;
                                }
                            }
                            pick = (chosen >= 0) ? chosen : last_pos;
                        } else {
                            for (int j = 0; j < kTopK; ++j) {
                                if (out_q_ids) out_q_ids[i * kTopK + j] = tok[i * kTopK + j];
                                if (out_q_p) out_q_p[i * kTopK + j] = (j == bj) ? 1.0f : 0.0f;
                            }
                        }
                    }
                    out_tok[i] = tok[i * kTopK + pick];
                    out_prob[i] = z > 0.0f ? 1.0f / z : 0.0f;
                    prev[0] = (out_tok[i] >= 0 && (int64_t) out_tok[i] < vocab_size) ? out_tok[i] : 0;
                }
                sync_block(it);
            }
        });
    });
}
}  // namespace

void select(bool q4, unsigned gx, unsigned bx, void* st, const float* hp, const float* unary, const int32_t* tok,
            const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int64_t vocab_size, float out_mult,
            float softcap, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, const int32_t* draw_meta,
            int32_t* out_q_ids, float* out_q_p) {
    if (q4)
        select_t<true>(gx, bx, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, vocab_size, out_mult, softcap,
                       anchor_tok, out_tok, out_prob, draw_meta, out_q_ids, out_q_p);
    else
        select_t<false>(gx, bx, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, vocab_size, out_mult, softcap,
                        anchor_tok, out_tok, out_prob, draw_meta, out_q_ids, out_q_p);
}

}  // namespace strata::poly::df2k
