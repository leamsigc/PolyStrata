// engine/sycl/src/poly/draft_head_screen.cpp - the 2-bit shortlist draft head (src/poly/draft_head_screen.cu) on SYCL.
//
// Each kernel is a translation of draft_head_screen.cu's kernel of the same name: a CUDA block a work-group, a warp a
// sub-group of 32, and the same per-thread loops, so a value is summed in the same order.  The screening kernel is the
// CUDA file's bit-exact DP4A path (its sm_75 and HIP path); the INT8 tensor-core path (mma.sync m16n8k32) is not
// translated, and both give the same integer dot products.  __expf is sycl::exp here (CUDA's is an approximation), so
// a probability may differ in its last bits.  The persistent grid of the screening kernel is capped at the device's
// compute units (CUDA: SMs times occupancy); each tile's candidates do not depend on which work-group scores it.
// PDL waits and triggers are no-ops on SYCL.  The candidates, the order of ties and the Philox "MTPQ" draw are CUDA's.
#include "dev.hpp"

#include "poly/draft_head_screen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr uint32_t kTypeF32 = 0u;
constexpr uint32_t kTypeF16 = 1u;
constexpr uint32_t kTypeQ8_0 = 8u;
constexpr uint32_t kTypeQ4_K = 12u;
constexpr uint32_t kTypeQ5_K = 13u;
constexpr uint32_t kTypeQ6_K = 14u;
constexpr uint32_t kTypeBF16 = 30u;

// CUDA's block_q8_1: half2 ds (d the low half), 32 codes
struct Q81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct alignas(16) U4 {   // CUDA's uint4
    uint32_t x, y, z, w;
};
struct alignas(8) F2 {    // CUDA's float2: a candidate's approximate logit and its row's bits
    float x, y;
};
static_assert(sizeof(U4) == 16 && sizeof(F2) == 8);

template <class T> using Local = sycl::local_accessor<T, 1>;
template <class T> inline T* lptr(const Local<T>& a) { return a.template get_multi_ptr<sycl::access::decorated::no>().get(); }

inline int64_t screen_tiles(int64_t n_rows) { return (n_rows + 31) / 32; }
constexpr int screen_nw4(int n_in) { return n_in / 64; }

inline uint16_t* screen_scales_ptr(void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<uint16_t*>(static_cast<char*>(screen) +
                                       (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * 16u);
}

inline const uint32_t* screen_scales_u32(const void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<const uint32_t*>(static_cast<const char*>(screen) +
                                             (size_t) screen_tiles(n_rows) * (size_t) screen_nw4(n_in) * 32u * 16u);
}

inline float ninf_f() { return sycl::bit_cast<float>(0xff800000u); }
inline float i2f(int v) { return sycl::bit_cast<float>(v); }   // __int_as_float
inline int f2i(float v) { return sycl::bit_cast<int>(v); }     // __float_as_int

inline void sc_k4_scale_min(int sub, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (sub < 4) {
        d = q[sub] & 63u;
        m = q[sub + 4] & 63u;
    } else {
        d = (q[sub + 4] & 0x0Fu) | ((q[sub - 4] >> 6) << 4);
        m = (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4);
    }
}

inline float sc_load_f16_unaligned(const uint8_t* p) {
    const uint16_t bits = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return half_to_float(bits);
}

// ============================================================================
// Dequantize one 32-weight group `g` of `src_row` for packing (all head types)
// ============================================================================

template <int N_IN, uint32_t TYPE>
inline void dequant_group32(const uint8_t* head, int64_t src_row, int g, float* w) {
    if constexpr (TYPE == kTypeF32) {
        const float* p = reinterpret_cast<const float*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = p[l];
    } else if constexpr (TYPE == kTypeF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = half_to_float(p[l]);
    } else if constexpr (TYPE == kTypeBF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(head) + src_row * N_IN + g * 32;
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = bf16_to_float(p[l]);
    } else if constexpr (TYPE == kTypeQ8_0) {
        constexpr int NB = N_IN / 32;
        const uint8_t* blk = head + ((size_t) src_row * NB + (size_t) g) * 34u;
        const float d = sc_load_f16_unaligned(blk);
#pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) blk[2 + l];
    } else if constexpr (TYPE == kTypeQ4_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 144u;
        const float d = sc_load_f16_unaligned(blk);
        const float dmin = sc_load_f16_unaligned(blk + 2);
        uint8_t s0, m0;
        sc_k4_scale_min(sub, blk + 4, s0, m0);
        const float ds = d * (float) s0;
        const float dm = dmin * (float) m0;
        const uint8_t* qs = blk + 16 + 32 * (sub >> 1);
        const int shift = (sub & 1) ? 4 : 0;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = (qs[l] >> shift) & 15;
            w[l] = ds * (float) qv - dm;
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 176u;
        const float d = sc_load_f16_unaligned(blk);
        const float dmin = sc_load_f16_unaligned(blk + 2);
        uint8_t s0, m0;
        sc_k4_scale_min(sub, blk + 4, s0, m0);
        const float ds = d * (float) s0;
        const float dm = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48 + 32 * (sub >> 1);
        const int shift = (sub & 1) ? 4 : 0;
        const uint8_t hmask = (uint8_t) (1u << sub);
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int qv = ((qs[l] >> shift) & 15) + ((qh[l] & hmask) ? 16 : 0);
            w[l] = ds * (float) qv - dm;
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        constexpr int NSB = N_IN / 256;
        const int sb = g >> 3, sub = g & 7;
        const int half = sub >> 2, quad = sub & 3;
        const uint8_t* blk = head + ((size_t) src_row * NSB + (size_t) sb) * 210u;
        const float d = sc_load_f16_unaligned(blk + 208);
        const uint8_t* ql = blk + half * 64 + ((quad & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const int lshift = (quad & 2) ? 4 : 0;
        const int hshift = 2 * quad;
        const float d0 = d * (float) sc[2 * quad + 0];
        const float d1 = d * (float) sc[2 * quad + 1];
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = (((ql[l] >> lshift) & 0xF) | (((qh[l] >> hshift) & 3) << 4)) - 32;
            w[l] = (l < 16 ? d0 : d1) * (float) q;
        }
    }
}

// ============================================================================
// 2-bit bit-plane packing (exact layout of Basalt head_proxy.cuh + zero-block guard)
// ============================================================================

inline int px_level(float w, float sh) {
    if (!(sh > 0.0f)) return 0;
    return sycl::min(3, sycl::max(0, (int) sycl::floor(w / sh + 2.0f)));
}

inline float round_half(float s) { return half_to_float(float_to_half(s)); }   // __half2float(__float2half(s))

// returns the group's fp16 scale bits; sh_out the scale the levels were fitted with
inline uint16_t px_fit_group(const float* w, float& sh_out) {
    float amax = 0.0f;
#pragma unroll
    for (int l = 0; l < 32; ++l) amax = sycl::fmax(amax, sycl::fabs(w[l]));
    if (!(amax > 1e-7f) || !sycl::isfinite(amax)) {
        sh_out = 0.0f;
        return float_to_half(0.0f);
    }
    float best_s = amax / 1.5f;
    float best_e = std::numeric_limits<float>::infinity();
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = round_half(s);
        if (!(sh > 0.0f)) continue;
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) px_level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    uint16_t hs = float_to_half(best_s);
    const float sh = half_to_float(hs);
    if (!(sh > 0.0f)) {
        sh_out = 0.0f;
        return float_to_half(0.0f);
    }
    sh_out = sh;
    // UNSHRINK (CUDA's px_fit_group<true>, the only one used)
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) px_level(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) {
        const float ratio = ww / wr;
        if (sycl::isfinite(ratio) && ratio > 0.0f) {
            const float stretched = sycl::fmin(sh * sycl::sqrt(ratio), 65504.0f);
            hs = float_to_half(stretched);
        }
    }
    return hs;
}

template <int N_IN>
inline void px_pack_group(const float* w, int64_t row, int g, U4* wq, uint16_t* sc) {
    constexpr int kNw4 = screen_nw4(N_IN);
    float sh = 0.0f;
    const uint16_t hs = px_fit_group(w, sh);
    const int tile = (int) (row >> 5), lane = (int) (row & 31), w4 = g >> 1, h = g & 1;
    uint32_t words[2] = {0u, 0u};
    if (sh > 0.0f) {
        for (int c = 0; c < 2; ++c)
            for (int ii = 0; ii < 4; ++ii)
                for (int bb = 0; bb < 4; ++bb)
                    words[c] |= (uint32_t) px_level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
    }
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = hs;
}

template <int N_IN, uint32_t TYPE>
void screen_pack_launch(sycl::queue& qq, unsigned blocks, const uint8_t* head, int64_t src_rows,
                        const int32_t* vocab_dev, int64_t out_rows, U4* wq, uint16_t* sc) {
    qq.parallel_for(grid(blocks, 1, 1, 128), [=](sycl::nd_item<3> it) STRATA_SG32 {
        constexpr int NB = N_IN / 32;
        const Cu cu{it};
        const int64_t i = (int64_t) cu.bx() * 128 + cu.tx();
        if (i >= out_rows * NB) return;
        const int64_t row = i / NB;
        const int g = (int) (i % NB);
        int64_t src_row = vocab_dev ? (int64_t) vocab_dev[row] : row;
        if (src_row < 0 || src_row >= src_rows) src_row = 0;
        float w[32];
        dequant_group32<N_IN, TYPE>(head, src_row, g, w);
        px_pack_group<N_IN>(w, row, g, wq, sc);
    });
}

// ============================================================================
// Exact FP32 row dot product for rescoring top-128 candidates against native head
// ============================================================================

template <int N_IN, uint32_t TYPE>
inline float rescore_row_f32(const uint8_t* head, int64_t src_row, const float* xs, int lane) {
    float acc = 0.0f;
    if constexpr (TYPE == kTypeF32) {
        const float* wp = reinterpret_cast<const float*>(head + (size_t) src_row * (size_t) N_IN * 4u);
        constexpr int N4 = N_IN / 4;
        for (int i = lane; i < N4; i += 32) {
            const float w0 = wp[4 * i + 0], w1 = wp[4 * i + 1], w2 = wp[4 * i + 2], w3 = wp[4 * i + 3];
            acc = sycl::fma(w0, xs[4 * i + 0], acc);
            acc = sycl::fma(w1, xs[4 * i + 1], acc);
            acc = sycl::fma(w2, xs[4 * i + 2], acc);
            acc = sycl::fma(w3, xs[4 * i + 3], acc);
        }
    } else if constexpr (TYPE == kTypeF16 || TYPE == kTypeBF16) {
        const U4* wp = reinterpret_cast<const U4*>(head + (size_t) src_row * (size_t) N_IN * 2u);
        constexpr int N8 = N_IN / 8;
        auto cv = [](uint32_t bits) {
            if constexpr (TYPE == kTypeF16) return half_to_float((uint16_t) bits);
            else return bf16_to_float((uint16_t) bits);
        };
        for (int i = lane; i < N8; i += 32) {
            const U4 raw = wp[i];
            const float* xa = xs + 8 * i;
            acc = sycl::fma(cv(raw.x & 0xffffu), xa[0], acc);
            acc = sycl::fma(cv(raw.x >> 16), xa[1], acc);
            acc = sycl::fma(cv(raw.y & 0xffffu), xa[2], acc);
            acc = sycl::fma(cv(raw.y >> 16), xa[3], acc);
            acc = sycl::fma(cv(raw.z & 0xffffu), xa[4], acc);
            acc = sycl::fma(cv(raw.z >> 16), xa[5], acc);
            acc = sycl::fma(cv(raw.w & 0xffffu), xa[6], acc);
            acc = sycl::fma(cv(raw.w >> 16), xa[7], acc);
        }
    } else if constexpr (TYPE == kTypeQ8_0) {
        constexpr int NB = N_IN / 32;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NB * 34u;
#pragma unroll 4
        for (int b = 0; b < NB; ++b) {
            const uint8_t* blk = rowp + (size_t) b * 34u;
            const float d = sc_load_f16_unaligned(blk);
            const int8_t q = (int8_t) blk[2 + lane];
            acc = sycl::fma(d * (float) q, xs[b * 32 + lane], acc);
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 144u;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 144u;
            const float d = sc_load_f16_unaligned(blk);
            const float dmin = sc_load_f16_unaligned(blk + 2);
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t s0, m0, s1, m1;
                sc_k4_scale_min(2 * pair, blk + 4, s0, m0);
                sc_k4_scale_min(2 * pair + 1, blk + 4, s1, m1);
                const uint8_t b = blk[16 + pair * 32 + lane];
                const float w0 = d * (float) s0 * (float) (b & 15) - dmin * (float) m0;
                const float w1 = d * (float) s1 * (float) (b >> 4) - dmin * (float) m1;
                acc = sycl::fma(w0, xb[(2 * pair) * 32 + lane], acc);
                acc = sycl::fma(w1, xb[(2 * pair + 1) * 32 + lane], acc);
            }
        }
    } else if constexpr (TYPE == kTypeQ5_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 176u;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 176u;
            const float d = sc_load_f16_unaligned(blk);
            const float dmin = sc_load_f16_unaligned(blk + 2);
            const uint8_t qh = blk[16 + lane];
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                uint8_t s0, m0, s1, m1;
                sc_k4_scale_min(2 * pair, blk + 4, s0, m0);
                sc_k4_scale_min(2 * pair + 1, blk + 4, s1, m1);
                const uint8_t b = blk[48 + pair * 32 + lane];
                const int q0 = (b & 15) + ((qh & (1u << (2 * pair))) ? 16 : 0);
                const int q1 = (b >> 4) + ((qh & (1u << (2 * pair + 1))) ? 16 : 0);
                const float w0 = d * (float) s0 * (float) q0 - dmin * (float) m0;
                const float w1 = d * (float) s1 * (float) q1 - dmin * (float) m1;
                acc = sycl::fma(w0, xb[(2 * pair) * 32 + lane], acc);
                acc = sycl::fma(w1, xb[(2 * pair + 1) * 32 + lane], acc);
            }
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        constexpr int NSB = N_IN / 256;
        const uint8_t* rowp = head + (size_t) src_row * (size_t) NSB * 210u;
        const int is = lane >> 4;
        for (int sb = 0; sb < NSB; ++sb) {
            const uint8_t* blk = rowp + (size_t) sb * 210u;
            const float d = sc_load_f16_unaligned(blk + 208);
            const float* xb = xs + sb * 256;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk + half * 64;
                const uint8_t* qh = blk + 128 + half * 32;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
                const uint8_t ql0 = ql[lane];
                const uint8_t ql1 = ql[32 + lane];
                const uint8_t qhv = qh[lane];
                const int q0 = ((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
                const int q1 = ((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
                const int q2 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32;
                const int q3 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32;
                const float* xh = xb + half * 128;
                acc = sycl::fma(d * (float) sc[is + 0] * (float) q0, xh[0 + lane], acc);
                acc = sycl::fma(d * (float) sc[is + 2] * (float) q1, xh[32 + lane], acc);
                acc = sycl::fma(d * (float) sc[is + 4] * (float) q2, xh[64 + lane], acc);
                acc = sycl::fma(d * (float) sc[is + 6] * (float) q3, xh[96 + lane], acc);
            }
        }
    }
    return warp_sum(acc);
}

// ============================================================================
// Candidate selection key & MSB-first 64-bit radix select
// ============================================================================

inline unsigned long long px_cand_key(F2 c) {
    const unsigned u = sycl::bit_cast<unsigned>(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) f2i(c.y));
}

template <int MAX_CAND>
struct TopShared {
    float wmax[16];
    int wcnt[16];
    int list[MAX_CAND];
    float lp[MAX_CAND];
    float ex[MAX_CAND];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

inline int local_add(int& x, int v) {
    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        a(x);
    return a.fetch_add(v);
}

template <int MAX_CAND>
inline unsigned long long px_radix_kth(TopShared<MAX_CAND>& f, int nc, const F2* cand, float lo, int want_k,
                                       const sycl::nd_item<3>& it) {
    const int tid = (int) it.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    const float ninf = ninf_f();
    auto sg = it.get_sub_group();
    if (tid == 0) {
        f.want = 0ull;
        f.need = want_k;
    }
    sync_block(it);
    unsigned long long mask = 0ull;
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) f.hist[tid] = 0;
        sync_block(it);
        const unsigned long long want = f.want;
        for (int i = tid; i < nc; i += 512) {
            const F2 c = cand[i];
            if (!(c.x > ninf && c.x >= lo)) continue;
            const unsigned long long key = px_cand_key(c);
            if ((key & mask) == want) local_add(f.hist[(int) ((key >> shift) & 255u)], 1);
        }
        sync_block(it);
        if (warp == 0) {
            int b[8], sum = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[j] = f.hist[255 - 8 * lane - j];
                sum += b[j];
            }
            int incl = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = sycl::shift_group_right(sg, incl, o);   // __shfl_up_sync
                if (lane >= o) incl += v;
            }
            const int need = f.need, excl = incl - sum;
            if (excl < need && incl >= need) {
                int a = excl, j = 0;
                while (j < 7 && a + b[j] < need) a += b[j++];
                f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                f.need = need - a;
            }
        }
        mask |= 255ull << shift;
        sync_block(it);
    }
    return f.want;
}

// ============================================================================
// Multi-Column 2-Bit Screening Kernel (CUDA's DP4A path)
// Templated on G = 1 (<=8 cols), G = 2 (<=16 cols), G = 4 (<=32 cols).
// ============================================================================

template <int N_IN, int G>
void screen_score_cols_launch(sycl::queue& qq, unsigned grid_x, const U4* wq, const uint32_t* sc, const Q81Block* x,
                              int nc, int n_rows, int64_t n_tiles, float head_scale, F2* cand) {
    constexpr int kCols = 8 * G;
    constexpr int kNw4 = screen_nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 96, "rows of whole uint4 quarters, NB <= 96");
    qq.submit([&](sycl::handler& hd) {
        // xs[NB][kCols], xdd[NB][kCols], red[4][kCols][32]
        Local<float> lmem(sycl::range<1>(2 * NB * kCols + 4 * kCols * 32), hd);
        hd.parallel_for(grid(grid_x, 1, 1, 128), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* xs = lptr(lmem);
            float* xdd = xs + NB * kCols;
            float* red = xdd + NB * kCols;
            auto XS = [&](int b, int c) -> float& { return xs[b * kCols + c]; };
            auto XDD = [&](int b, int c) -> float& { return xdd[b * kCols + c]; };
            auto RED = [&](int w, int c, int l) -> float& { return red[(w * kCols + c) * 32 + l]; };
            const int tid = cu.tx(), warp = tid >> 5, lane = tid & 31;
            const int gridx = cu.gx();
            const float ninf = ninf_f();
            auto sg = it.get_sub_group();

            int tile = cu.bx();
            U4 w[NW];
            uint32_t s[NW];
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = U4{0u, 0u, 0u, 0u};
                s[j] = 0u;
            }
            if (tile < n_tiles) {
                const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    w[j] = wq[base + (size_t) j * 32];
                    s[j] = sc[base + (size_t) j * 32];
                }
            }
            for (int i = tid; i < nc * NB; i += 128) {
                const int c = i / NB, b = i % NB;
                const int* q = reinterpret_cast<const int*>(x[(size_t) c * NB + b].qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum += dot4(0x01010101, q[k]);
                const float d8 = half_to_float(x[(size_t) c * NB + b].d);
                XDD(b, c) = d8;
                XS(b, c) = d8 * (float) sum;
            }
            for (int i = tid + nc * NB; i < kCols * NB; i += 128) {
                const int c = i / NB, b = i % NB;
                XDD(b, c) = 0.0f;
                XS(b, c) = 0.0f;
            }
            sync_block(it);

            for (; tile < n_tiles; tile += gridx) {
                U4 wn[NW];
                uint32_t sn[NW];
                const bool more = tile + gridx < n_tiles;
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    wn[j] = w[j];
                    sn[j] = s[j];
                }
                if (more) {
                    const size_t base = ((size_t) (tile + gridx) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
                    for (int j = 0; j < NW; ++j) {
                        wn[j] = wq[base + (size_t) j * 32];
                        sn[j] = sc[base + (size_t) j * 32];
                    }
                }
                float acc[kCols];
#pragma unroll
                for (int c = 0; c < kCols; ++c) acc[c] = 0.0f;
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    const int w4 = warp * NW + j;
                    const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int g = 2 * w4 + h;
                        const float sgs = half_to_float((uint16_t) (h ? (s[j] >> 16) : (s[j] & 0xffffu)));
                        const uint32_t v0 = ww[2 * h + 0];
                        const uint32_t v1 = ww[2 * h + 1];
                        // CUDA: for (c = 0; c < nc; ++c), each column's own sum in the same order
#pragma unroll
                        for (int c = 0; c < kCols; ++c) {
                            if (c >= nc) continue;
                            const int* q = reinterpret_cast<const int*>(x[(size_t) c * NB + g].qs);
                            int P = 0;
                            P += dot4((int) (v0 & 0x03030303u), q[0]);
                            P += dot4((int) ((v0 >> 2) & 0x03030303u), q[1]);
                            P += dot4((int) ((v0 >> 4) & 0x03030303u), q[2]);
                            P += dot4((int) ((v0 >> 6) & 0x03030303u), q[3]);
                            P += dot4((int) (v1 & 0x03030303u), q[4]);
                            P += dot4((int) ((v1 >> 2) & 0x03030303u), q[5]);
                            P += dot4((int) ((v1 >> 4) & 0x03030303u), q[6]);
                            P += dot4((int) ((v1 >> 6) & 0x03030303u), q[7]);
                            acc[c] += sgs * (XDD(g, c) * (float) P - 1.5f * XS(g, c));
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < kCols; ++c)
                    if (c < nc) RED(warp, c, lane) = acc[c];
                sync_block(it);
                const int row = tile * 32 + lane;
                for (int c = warp; c < nc; c += 4) {
                    float v = (RED(0, c, lane) + RED(1, c, lane) + RED(2, c, lane) + RED(3, c, lane)) * head_scale;
                    if (row >= n_rows || !sycl::isfinite(v)) v = ninf;
                    F2* out = cand + ((size_t) c * (size_t) n_tiles + (size_t) tile) * kScreenTopPer;
                    int rank = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const float vj = sycl::select_from_group(sg, v, j);
                        rank += (vj > v) || (vj == v && j < lane);
                    }
                    const int nf = sycl::reduce_over_group(sg, (v > ninf) ? 1 : 0, sycl::plus<int>());
                    if (v > ninf && rank < kScreenTopPer) out[rank] = F2{v, i2f(row)};
                    if (lane < kScreenTopPer && lane >= nf) out[lane] = F2{ninf, i2f(tile * 32)};
                }
                sync_block(it);
#pragma unroll
                for (int j = 0; j < NW; ++j) {
                    w[j] = wn[j];
                    s[j] = sn[j];
                }
            }
        });
    });
}

// ============================================================================
// Multi-Column Exact Rescoring + Top-K Selection Kernel (512 work-items = 16 sub-groups a column)
// ============================================================================

template <int N_IN, uint32_t TYPE>
void screen_topk_rescore_launch(sycl::queue& qq, unsigned ncols, const uint8_t* head, const float* x_f32,
                                int64_t n_tiles, const F2* cand_all, int k, float head_scale,
                                const int32_t* vocab_dev, float* out_val_all, int32_t* out_tok_all) {
    using TS = TopShared<kScreenTopCand>;
    qq.submit([&](sycl::handler& hd) {
        Local<float> lxs(sycl::range<1>(N_IN), hd);
        Local<TS> lf(sycl::range<1>(1), hd);
        hd.parallel_for(grid(ncols, 1, 1, 512), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* xs = lptr(lxs);
            TS& f = *lptr(lf);
            const int tid = cu.tx(), lane = tid & 31, warp = tid >> 5, col = cu.bx();
            const F2* cand = cand_all + (size_t) col * (size_t) n_tiles * kScreenTopPer;
            const float* xc = x_f32 + (size_t) col * N_IN;
            float* out_val = out_val_all + (size_t) col * k;
            int32_t* out_tok = out_tok_all + (size_t) col * k;
            const float ninf = ninf_f();

            if (tid == 0) f.cnt = 0;
            for (int i = tid; i < N_IN; i += 512) xs[i] = xc[i];

            const int nc = (int) (n_tiles * kScreenTopPer);
            float m = ninf;
            int vcnt = 0;
            for (int i = tid; i < nc; i += 512) {
                const float cx = cand[i].x;
                if (cx > ninf) {
                    m = sycl::fmax(m, cx);
                    ++vcnt;
                }
            }
            m = warp_max(m);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vcnt += shfl_xor(vcnt, o);
            if (lane == 0) {
                f.wmax[warp] = m;
                f.wcnt[warp] = vcnt;
            }
            sync_block(it);
            m = f.wmax[0];
            int valid_cnt = f.wcnt[0];
            for (int i = 1; i < 16; ++i) {
                m = sycl::fmax(m, f.wmax[i]);
                valid_cnt += f.wcnt[i];
            }

            float lo = m - kScreenTopWide;
            int total = 0;
            if (m > ninf && valid_cnt > 0) {
                for (int i = tid; i < nc; i += 512) {
                    const F2 c = cand[i];
                    if (c.x > ninf && c.x >= lo) {
                        const int p = local_add(f.cnt, 1);
                        if (p < kScreenTopCand) f.list[p] = f2i(c.y);
                    }
                }
                sync_block(it);
                total = f.cnt;

                // Peaked-distribution guard (as CUDA)
                const int min_want = sycl::min(sycl::max(k * 2, 32), sycl::min(kScreenTopCand, valid_cnt));
                if (total < min_want) {
                    lo = ninf;
                    total = valid_cnt;
                    if (valid_cnt <= kScreenTopCand) {
                        sync_block(it);   // every work-item has read f.cnt before it is reset
                        if (tid == 0) f.cnt = 0;
                        sync_block(it);
                        for (int i = tid; i < nc; i += 512) {
                            const F2 c = cand[i];
                            if (c.x > ninf) {
                                const int p = local_add(f.cnt, 1);
                                if (p < kScreenTopCand) f.list[p] = f2i(c.y);
                            }
                        }
                        sync_block(it);
                        total = f.cnt;
                    }
                }

                if (total > kScreenTopCand) {
                    const unsigned long long kth = px_radix_kth<kScreenTopCand>(f, nc, cand, lo, kScreenTopCand, it);
                    if (tid == 0) f.cnt = 0;
                    sync_block(it);
                    for (int i = tid; i < nc; i += 512) {
                        const F2 c = cand[i];
                        if (c.x > ninf && c.x >= lo && px_cand_key(c) >= kth) {
                            const int p = local_add(f.cnt, 1);
                            if (p < kScreenTopCand) f.list[p] = f2i(c.y);
                        }
                    }
                    sync_block(it);
                }
            }

            const int n = sycl::min(total, kScreenTopCand);
            for (int c = warp; c < n; c += 16) {
                const int r = f.list[c];
                const int64_t src_row = vocab_dev ? (int64_t) vocab_dev[r] : (int64_t) r;
                const float y = rescore_row_f32<N_IN, TYPE>(head, src_row, xs, lane) * head_scale;
                if (lane == 0) f.ex[c] = sycl::isfinite(y) ? y : ninf;
            }
            sync_block(it);

            if (tid < n) {
                const float v = f.ex[tid];
                const int r = f.list[tid];
                int rank = 0;
                for (int j = 0; j < n; ++j) rank += (f.ex[j] > v) || (f.ex[j] == v && f.list[j] < r);
                if (rank < k) {
                    out_val[rank] = v;
                    out_tok[rank] = vocab_dev ? vocab_dev[r] : r;
                }
            }
            for (int j = n + tid; j < k; j += 512) {
                out_val[j] = ninf;
                out_tok[j] = -1;
            }
        });
    });
}

// ============================================================================
// Single-Column Top-1 + Full-Vocab Softmax Probability (ready for MTP & DMTP)
// ============================================================================

template <int N_IN>
void screen_score_top1_launch(sycl::queue& qq, unsigned tiles, const U4* wq, const uint32_t* sc, const Q81Block* x,
                              int n_rows, float head_scale, F2* cand, F2* part) {
    constexpr int kNw4 = screen_nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    qq.submit([&](sycl::handler& hd) {
        Local<int> lxi(sycl::range<1>(N_IN / 4), hd);
        Local<float> lf(sycl::range<1>(2 * NB + 4 * 32), hd);   // xs[NB], xdd[NB], red[4][32]
        hd.parallel_for(grid(tiles, 1, 1, 128), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            int* xi = lptr(lxi);
            float* xs = lptr(lf);
            float* xdd = xs + NB;
            float* red = xdd + NB;
            const int tid = cu.tx(), warp = tid >> 5, lane = tid & 31;
            const int tile = cu.bx();
            const float ninf = ninf_f();
            const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;

            U4 w[NW];
            uint32_t s[NW];
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                w[j] = wq[base + (size_t) j * 32];
                s[j] = sc[base + (size_t) j * 32];
            }
            for (int i = tid; i < N_IN / 4; i += 128) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
            if (tid < NB) {
                const int* q = reinterpret_cast<const int*>(x[tid].qs);
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) sum += dot4(0x01010101, q[i]);
                const float d8 = half_to_float(x[tid].d);
                xdd[tid] = d8;
                xs[tid] = d8 * (float) sum;
            }
            sync_block(it);

            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const int w4 = warp * NW + j;
                const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * w4 + h;
                    int P = 0;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t v = ww[2 * h + c];
                        const int* x0 = &xi[g * 8 + c * 4];
                        P += dot4((int) (v & 0x03030303u), x0[0]);
                        P += dot4((int) ((v >> 2) & 0x03030303u), x0[1]);
                        P += dot4((int) ((v >> 4) & 0x03030303u), x0[2]);
                        P += dot4((int) ((v >> 6) & 0x03030303u), x0[3]);
                    }
                    const float sgs = half_to_float((uint16_t) (h ? (s[j] >> 16) : (s[j] & 0xffffu)));
                    acc += sgs * (xdd[g] * (float) P - 1.5f * xs[g]);
                }
            }
            red[warp * 32 + lane] = acc;
            sync_block(it);
            if (warp != 0) return;

            const int row = tile * 32 + lane;
            float v = (red[0 * 32 + lane] + red[1 * 32 + lane] + red[2 * 32 + lane] + red[3 * 32 + lane]) * head_scale;
            if (row >= n_rows || !sycl::isfinite(v)) v = ninf;
            const float m = warp_max(v);
            const float e = v > ninf ? sycl::exp(v - m) : 0.0f;
            const float esum = warp_sum(e);
            if (lane == 0) part[tile] = F2{m, esum};
            for (int k = 0; k < kScreenTop1Per; ++k) {
                float bv = v;
                int bi = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = shfl_xor(bv, o);
                    const int oi = shfl_xor(bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) cand[(size_t) tile * kScreenTop1Per + k] = F2{bv, i2f(tile * 32 + bi)};
                if (lane == bi) v = ninf;
            }
        });
    });
}

template <int N_IN, uint32_t TYPE>
void screen_final_top1_launch(sycl::queue& qq, const uint8_t* head, const float* x_f32, int n_tiles, const F2* cand,
                              const F2* part, float head_scale, const int32_t* vocab_dev, int32_t* out_id,
                              float* out_logit, float* out_prob) {
    using TS = TopShared<kScreenTop1Cand>;
    qq.submit([&](sycl::handler& hd) {
        Local<float> lxs(sycl::range<1>(N_IN), hd);
        Local<TS> lf(sycl::range<1>(1), hd);
        hd.parallel_for(grid(1, 1, 1, 512), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* xs = lptr(lxs);
            TS& f = *lptr(lf);
            const int tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
            const float ninf = ninf_f();

            if (tid == 0) f.cnt = 0;
            for (int i = tid; i < N_IN; i += 512) xs[i] = x_f32[i];

            const int nc = n_tiles * kScreenTop1Per;
            float m = ninf;
            for (int i = tid; i < nc; i += 512) m = sycl::fmax(m, cand[i].x);
            m = warp_max(m);
            if (lane == 0) f.wmax[warp] = m;
            sync_block(it);
            m = f.wmax[0];
            for (int i = 1; i < 16; ++i) m = sycl::fmax(m, f.wmax[i]);
            if (m == ninf) {
                if (tid == 0) {
                    if (out_id) *out_id = vocab_dev ? vocab_dev[0] : 0;
                    if (out_logit) *out_logit = ninf;
                    if (out_prob) *out_prob = 1.0f;
                }
                return;
            }

            const float lo = m - kScreenTop1Delta;
            for (int i = tid; i < nc; i += 512) {
                const F2 c = cand[i];
                if (c.x > ninf && c.x >= lo) {
                    const int p = local_add(f.cnt, 1);
                    if (p < kScreenTop1Cand) {
                        f.list[p] = f2i(c.y);
                        f.lp[p] = c.x;
                    }
                }
            }
            sync_block(it);
            const int total = f.cnt;
            if (total > kScreenTop1Cand) {
                const unsigned long long kth = px_radix_kth<kScreenTop1Cand>(f, nc, cand, lo, kScreenTop1Cand, it);
                if (tid == 0) f.cnt = 0;
                sync_block(it);
                for (int i = tid; i < nc; i += 512) {
                    const F2 c = cand[i];
                    if (c.x > ninf && c.x >= lo && px_cand_key(c) >= kth) {
                        const int p = local_add(f.cnt, 1);
                        if (p < kScreenTop1Cand) {
                            f.list[p] = f2i(c.y);
                            f.lp[p] = c.x;
                        }
                    }
                }
                sync_block(it);
            }

            const int n = sycl::min(total, kScreenTop1Cand);
            for (int c = warp; c < n; c += 16) {
                const int r = f.list[c];
                const int64_t src_row = vocab_dev ? (int64_t) vocab_dev[r] : (int64_t) r;
                const float y = rescore_row_f32<N_IN, TYPE>(head, src_row, xs, lane) * head_scale;
                if (lane == 0) f.ex[c] = sycl::isfinite(y) ? y : ninf;
            }
            sync_block(it);

            if (warp == 0) {
                float bv = ninf;
                int bi = 0x7fffffff;
                for (int c = lane; c < n; c += 32) {
                    if (f.ex[c] > bv || (f.ex[c] == bv && f.list[c] < bi)) {
                        bv = f.ex[c];
                        bi = f.list[c];
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = shfl_xor(bv, o);
                    const int oi = shfl_xor(bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    f.wmax[0] = bv;
                    f.cnt = bi;
                }
            }
            sync_block(it);

            const float bv = f.wmax[0];
            const int bi = f.cnt;
            if (!out_prob) {
                if (tid == 0) {
                    const int row_pick = bi < 0x7fffffff ? bi : 0;
                    if (out_id) *out_id = vocab_dev ? vocab_dev[row_pick] : row_pick;
                    if (out_logit) *out_logit = bv;
                }
                return;
            }

            float sum = 0.0f;
            for (int t = tid; t < n_tiles; t += 512) {
                const F2 p = part[t];
                if (p.y > 0.0f) sum += p.y * sycl::exp(p.x - bv);
            }
            for (int c = tid; c < n; c += 512) sum += sycl::exp(f.ex[c] - bv) - sycl::exp(f.lp[c] - bv);
            sum = warp_sum(sum);
            sync_block(it);
            if (lane == 0) f.wmax[warp] = sum;
            sync_block(it);
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 16; ++w) tot += f.wmax[w];
                tot = sycl::fmax(tot, 1.0f);
                const int row_pick = bi < 0x7fffffff ? bi : 0;
                if (out_id) *out_id = vocab_dev ? vocab_dev[row_pick] : row_pick;
                if (out_logit) *out_logit = bv;
                *out_prob = (bi < 0x7fffffff && tot > 0.0f) ? (1.0f / tot) : 1.0f;
            }
        });
    });
}

// ============================================================================
// Launch helpers
// ============================================================================

// CUDA: min(tiles, SMs x occupancy), cached per device.  Here the device's compute units.
unsigned persistent_score_grid(sycl::queue& qq, int64_t tiles) {
    static std::mutex mu;
    static std::vector<std::pair<sycl::device, int64_t>> cache;
    const sycl::device dev = qq.get_device();
    int64_t fit = 0;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& kv : cache) {
            if (kv.first == dev) {
                fit = kv.second;
                break;
            }
        }
    }
    if (fit <= 0) {
        fit = (int64_t) std::max<unsigned>(1u, dev.get_info<sycl::info::device::max_compute_units>());
        std::lock_guard<std::mutex> lk(mu);
        cache.push_back({dev, fit});
    }
    return (unsigned) std::min<int64_t>(tiles, fit);
}

// f(std::integral_constant<uint32_t, TYPE>) for a supported head type
template <class F> void by_type(uint32_t src_type, const char* what, F&& f) {
    switch (src_type) {
    case kTypeF32: f(std::integral_constant<uint32_t, kTypeF32>{}); break;
    case kTypeF16: f(std::integral_constant<uint32_t, kTypeF16>{}); break;
    case kTypeBF16: f(std::integral_constant<uint32_t, kTypeBF16>{}); break;
    case kTypeQ8_0: f(std::integral_constant<uint32_t, kTypeQ8_0>{}); break;
    case kTypeQ4_K: f(std::integral_constant<uint32_t, kTypeQ4_K>{}); break;
    case kTypeQ5_K: f(std::integral_constant<uint32_t, kTypeQ5_K>{}); break;
    case kTypeQ6_K: f(std::integral_constant<uint32_t, kTypeQ6_K>{}); break;
    default:
        throw std::invalid_argument(std::string(what) + ": unsupported GGUF type " + std::to_string(src_type));
    }
}

// f(std::integral_constant<int, N_IN>) for a supported width
template <class F> void by_width(int n_in, const char* what, F&& f) {
    switch (n_in) {
    case 512: f(std::integral_constant<int, 512>{}); break;
    case 1024: f(std::integral_constant<int, 1024>{}); break;
    case 2048: f(std::integral_constant<int, 2048>{}); break;
    case 3072: f(std::integral_constant<int, 3072>{}); break;
    default: throw std::invalid_argument(std::string(what) + ": unsupported n_in");
    }
}

template <int N_IN>
void dispatch_score_cols(sycl::queue& qq, const U4* wq, const uint32_t* sc, const Q81Block* xc, int nc, int n_rows,
                         int64_t tiles, float head_scale, F2* cc) {
    const unsigned gx = persistent_score_grid(qq, tiles);
    if (nc <= 8) screen_score_cols_launch<N_IN, 1>(qq, gx, wq, sc, xc, nc, n_rows, tiles, head_scale, cc);
    else if (nc <= 16) screen_score_cols_launch<N_IN, 2>(qq, gx, wq, sc, xc, nc, n_rows, tiles, head_scale, cc);
    else screen_score_cols_launch<N_IN, 4>(qq, gx, wq, sc, xc, nc, n_rows, tiles, head_scale, cc);
}

}  // namespace

void draft_head_screen_pack(const void* head_src, uint32_t src_type, int n_in, int64_t src_rows,
                            const int32_t* vocab_dev, int64_t out_rows, void* screen_dst, void* stream) {
    if (!draft_head_screen_supported(src_type, n_in)) {
        throw std::invalid_argument("draft_head_screen_pack: unsupported type/width");
    }
    if (!head_src || !screen_dst || src_rows <= 0 || out_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_pack: invalid pointers or row counts");
    }
    sycl::queue& qq = strata::gpu::sycl_queue(stream);
    const size_t total_bytes = draft_head_screen_bytes(n_in, out_rows);
    qq.memset(screen_dst, 0, total_bytes);
    const uint8_t* h = static_cast<const uint8_t*>(head_src);
    U4* wq = static_cast<U4*>(screen_dst);
    uint16_t* sc = screen_scales_ptr(screen_dst, out_rows, n_in);
    by_width(n_in, "draft_head_screen_pack", [&](auto wc) {
        constexpr int N_IN = decltype(wc)::value;
        const int64_t total = out_rows * (N_IN / 32);
        const unsigned blocks = (unsigned) ((total + 127) / 128);
        by_type(src_type, "draft_head_screen_pack", [&](auto tc) {
            constexpr uint32_t TYPE = decltype(tc)::value;
            screen_pack_launch<N_IN, TYPE>(qq, blocks, h, src_rows, vocab_dev, out_rows, wq, sc);
        });
    });
}

void draft_head_screen_topk(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, int ncols, int k, float head_scale,
                            const int32_t* vocab_dev, void* scratch, float* out_val, int32_t* out_tok, void* stream) {
    if (ncols <= 0) return;
    if (!draft_head_screen_supported(src_type, n_in)) {
        throw std::invalid_argument("draft_head_screen_topk: unsupported type/width");
    }
    if (k < 1 || k > kScreenTopCand || n_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_topk: invalid k or n_rows");
    }
    sycl::queue& qq = strata::gpu::sycl_queue(stream);
    const int64_t tiles = screen_tiles(n_rows);
    const U4* wq = static_cast<const U4*>(screen);
    const uint32_t* sc = screen_scales_u32(screen, n_rows, n_in);
    F2* cand = static_cast<F2*>(scratch);
    const size_t x_col_bytes = (size_t) (n_in / 32) * sizeof(Q81Block);
    const uint8_t* h = static_cast<const uint8_t*>(head_src);

    by_width(n_in, "draft_head_screen_topk", [&](auto wc) {
        constexpr int N_IN = decltype(wc)::value;
        for (int c0 = 0; c0 < ncols; c0 += kScreenTopCols) {
            const int nc = std::min(kScreenTopCols, ncols - c0);
            const Q81Block* xc =
                reinterpret_cast<const Q81Block*>(static_cast<const char*>(x_q8_1) + (size_t) c0 * x_col_bytes);
            F2* cc = cand + (size_t) c0 * (size_t) tiles * kScreenTopPer;
            dispatch_score_cols<N_IN>(qq, wq, sc, xc, nc, (int) n_rows, tiles, head_scale, cc);
        }
        by_type(src_type, "draft_head_screen_topk", [&](auto tc) {
            constexpr uint32_t TYPE = decltype(tc)::value;
            screen_topk_rescore_launch<N_IN, TYPE>(qq, (unsigned) ncols, h, x_f32, tiles, cand, k, head_scale,
                                                   vocab_dev, out_val, out_tok);
        });
    });
}

void draft_head_screen_top1(const void* screen, const void* head_src, uint32_t src_type, const void* x_q8_1,
                            const float* x_f32, int n_in, int64_t n_rows, float head_scale, const int32_t* vocab_dev,
                            void* scratch, int32_t* out_id, float* out_logit, float* out_prob, void* stream) {
    if (!draft_head_screen_supported(src_type, n_in) || n_rows <= 0) {
        throw std::invalid_argument("draft_head_screen_top1: unsupported type/width/rows");
    }
    sycl::queue& qq = strata::gpu::sycl_queue(stream);
    const uint8_t* h = static_cast<const uint8_t*>(head_src);
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    const int tiles = (int) screen_tiles(n_rows);
    F2* cand = static_cast<F2*>(scratch);
    F2* part = cand + (size_t) tiles * kScreenTop1Per;
    by_width(n_in, "draft_head_screen_top1", [&](auto wc) {
        constexpr int N_IN = decltype(wc)::value;
        screen_score_top1_launch<N_IN>(qq, (unsigned) tiles, static_cast<const U4*>(screen),
                                       screen_scales_u32(screen, n_rows, N_IN), xq, (int) n_rows, head_scale, cand,
                                       part);
        by_type(src_type, "draft_head_screen_top1", [&](auto tc) {
            constexpr uint32_t TYPE = decltype(tc)::value;
            screen_final_top1_launch<N_IN, TYPE>(qq, h, x_f32, tiles, cand, part, head_scale, vocab_dev, out_id,
                                                 out_logit, out_prob);
        });
    });
}

namespace {

inline float sc_mtp_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) (counter & 0xffffffffull);
    uint32_t c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = 0x4D545051u;   // "MTPQ" stream tag
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t) (seed & 0xffffffffull);
    uint32_t k1 = (uint32_t) (seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t) c0 * 0xD2511F53ull;
        const uint64_t p1 = (uint64_t) c2 * 0xCD9E8D57ull;
        const uint32_t lo0 = (uint32_t) p0, hi0 = (uint32_t) (p0 >> 32);
        const uint32_t lo1 = (uint32_t) p1, hi1 = (uint32_t) (p1 >> 32);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

}  // namespace

void draft_head_screen_sample_topk16(const float* top_val, const int32_t* top_tok, int k, float draw_temp,
                                     uint64_t seed, uint64_t counter, int32_t* out_id, float* out_prob,
                                     int32_t* out_q_ids, float* out_q_p, void* stream) {
    if (k < 1 || k > 16 || !top_val || !top_tok) {
        throw std::invalid_argument("draft_head_screen_sample_topk16: invalid k or pointers");
    }
    strata::gpu::sycl_queue(stream).submit([&](sycl::handler& hd) {
        Local<float> lsv(sycl::range<1>(16), hd), lsp(sycl::range<1>(16), hd);
        Local<int32_t> lst(sycl::range<1>(16), hd);
        hd.parallel_for(grid(1, 1, 1, 32), [=](sycl::nd_item<3> it) STRATA_SG32 {
            float* sv = lptr(lsv);
            float* sp = lptr(lsp);
            int32_t* st = lptr(lst);
            const int tid = (int) it.get_local_id(2);
            const float ninf = ninf_f();
            if (tid < 16) {
                const bool ok = (tid < k) && (top_tok[tid] >= 0) && sycl::isfinite(top_val[tid]);
                sv[tid] = ok ? top_val[tid] : ninf;
                st[tid] = ok ? top_tok[tid] : -1;
                sp[tid] = 0.0f;
            }
            sync_block(it);   // __syncwarp
            if (tid == 0) {
                int bj = 0;
                float bv = sv[0];
                for (int j = 1; j < 16; ++j) {
                    if (sv[j] > bv || (sv[j] == bv && st[j] >= 0 && (st[bj] < 0 || st[j] < st[bj]))) {
                        bv = sv[j];
                        bj = j;
                    }
                }
                int pick = bj;
                float pick_p = 1.0f;
                if (draw_temp > 0.0f && bv > ninf) {
                    const float inv_t = 1.0f / draw_temp;
                    float zt = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float e = (sv[j] > ninf) ? ((sv[j] == bv) ? 1.0f : sycl::exp((sv[j] - bv) * inv_t)) : 0.0f;
                        sp[j] = e;
                        zt += e;
                    }
                    if (zt > 0.0f) {
                        const float inv_zt = 1.0f / zt;
                        const float u = sc_mtp_philox_uniform(seed, counter);
                        float cum = 0.0f;
                        int chosen = -1;
                        int last_pos = bj;
                        for (int j = 0; j < 16; ++j) {
                            const float pj = sp[j] * inv_zt;
                            sp[j] = pj;
                            if (pj > 0.0f) {
                                last_pos = j;
                                cum += pj;
                                if (chosen < 0 && u < cum) chosen = j;
                            }
                        }
                        pick = (chosen >= 0) ? chosen : last_pos;
                        pick_p = sp[pick];
                    } else {
                        sp[bj] = 1.0f;
                    }
                } else if (bv > ninf) {
                    float z = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float e = (sv[j] > ninf) ? sycl::exp(sv[j] - bv) : 0.0f;
                        sp[j] = e;
                        z += e;
                    }
                    const float inv_z = (z > 0.0f) ? (1.0f / z) : 1.0f;
                    for (int j = 0; j < 16; ++j) sp[j] *= inv_z;
                    pick_p = sp[bj];
                }
                if (out_id) *out_id = (st[pick] >= 0) ? st[pick] : 0;
                if (out_prob) *out_prob = pick_p;
                if (out_q_ids && out_q_p) {
                    for (int j = 0; j < 16; ++j) {
                        out_q_ids[j] = st[j];
                        out_q_p[j] = sp[j];
                    }
                }
            }
        });
    });
}

}  // namespace strata::poly
