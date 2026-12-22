// engine/sycl/src/poly/inkling_draft.cpp - Inkling 2's drafter kernels (src/poly/inkling2_kernels.hpp, "the DSpark
// drafter" and "the DFlash2 drafter") on SYCL: the drafter layers' norms, rotations and attention over their own
// caches, the dynamic grouped convolutions, the 16 best candidates of a row and the selector's walk, and the bridge
// that takes the accepted window's next anchor on the card.  Each is a translation of src/poly/inkling2.cu's kernel of
// the same name, a CUDA block a work-group and a warp a sub-group of 32.  A draft only proposes tokens: the target
// checks each, so a drafter's arithmetic changes how many are accepted, never the text.
//
// The drafter's forward follows Basalt's src/models/inkling2/dspark.cpp and kernels/dspark.cu
// (github.com/jesdga95/basalt), which follow vLLM's Inkling 2 DSpark draft (Apache-2.0), as src/poly/inkling2.cu
// says; the kernels are this engine's own.  Basalt is under the MIT license:
// MIT License
// Copyright (c) 2026 Jesús Gulfo
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "dev.hpp"

#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr int kDsHead = 128;    // a drafter head's values
constexpr int kDsRows = 32;     // a kv head's query rows at most: 8 block rows of 4 heads (32 heads, 8 kv heads)
constexpr int kDsTile = 32;     // split alignment in keys
constexpr int kDsSplits = 64;   // splits at most
constexpr int kDsPart = kDsHead + 2;   // a row's part: its values' weighted sum, its max, its sum
constexpr int kDsSmTile = 16;   // keys a work-group holds in local memory at once
constexpr int kD2TopK = 16;     // candidates a position
constexpr int kD2MaxRank = 512;   // the selector's rank at most
constexpr int kDsDraftsMax = 7;   // a block's guesses at most
constexpr int kD2Cand = 96;       // the screened head's rows scored exactly
constexpr int kD2HeadBlocks = 72; // 32-value groups of a 2,304-value row

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

template <class T> using Local = sycl::local_accessor<T, 1>;
template <class T> inline T* ptr(const Local<T>& a) { return a.template get_multi_ptr<sycl::access::decorated::no>().get(); }

// a q8_1 block, as native_quantize_q8_1() writes it (mmvq.cpp)
struct QB {
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
// Value i of a row into its q8_1 blocks: mmvq.cpp's quantize_one(); a sub-group's 32 lanes hold one block.
inline void q8_put(QB* y, int i, float xi) {
    const float amax = warp_max(sycl::fabs(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = sycl::round(xi / d);
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = sycl::half2(sycl::half(q8_1_finite(d)), sycl::half(q8_1_finite(sum)));
}

inline long long ds_pos(const DsPos& p, int t) { return p.at ? p.at[2 * t] : p.pos0 + t; }

// x's head (a work-item a value of kDsHead) RMS-normed with w and rotated at pos (NeoX halves, base theta)
inline float norm_rotate(float xi, const float* w, float eps, float theta, long long pos, float* part, float* y,
                         const sycl::nd_item<3>& it, int i) {
    const float scale = 1.0f / sycl::sqrt(block_sum(xi * xi, part, it, kDsHead) / (float) kDsHead + eps);
    y[i] = xi * scale * w[i];
    sync_block(it);
    const int half = kDsHead / 2, k = i % half;
    const float freq = sycl::pow(theta, -2.0f * (float) k / (float) kDsHead), ang = (float) pos * freq;
    const float c = sycl::cos(ang), s = sycl::sin(ang);
    return i < half ? y[i] * c - y[i + half] * s : y[i - half] * s + y[i] * c;
}

// the span of keys a block's attention reads, and the keys of a split
inline void ds_span(const DsPos& p, int nb, int window, long long& lo, long long& nk, int& per) {
    const long long p0 = ds_pos(p, 0);
    lo = window > 0 ? sycl::max(0LL, p0 - (long long) window) : 0LL;
    nk = p0 + nb - lo;
    per = (int) (((nk + kDsSplits - 1) / kDsSplits + kDsTile - 1) / kDsTile * kDsTile);
}

// ds_part_kernel: work-group (g, s) takes kv head g's query rows (block row t's head g * grp + k as row t * grp + k,
// a sub-group a query row) over split s of the span with an online softmax; ds_join_kernel joins the splits.
template <bool HAS_TAGS>
void ds_part_launch(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, long long cap,
                    DsPos p, int nb, int window, int heads, int kv_heads, float scale, float* part, int R, void* stream) {
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<uint16_t> lk(sycl::range<1>(kDsSmTile * kDsHead), h), lv(sycl::range<1>(kDsSmTile * kDsHead), h);
        Local<long long> lcell(sycl::range<1>(kDsSmTile), h);
        Local<int> lvalid(sycl::range<1>(kDsSmTile), h);
        h.parallel_for(grid(kv_heads, kDsSplits, 1, 32, R), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            uint16_t* sk = ptr(lk);
            uint16_t* sv = ptr(lv);
            long long* s_cell = ptr(lcell);
            int* s_valid = ptr(lvalid);
            const int g = cu.bx(), s = cu.by(), lane = cu.tx(), r = cu.ty();
            const int grp = heads / kv_heads;
            long long lo, nk;
            int per;
            ds_span(p, nb, window, lo, nk, per);
            const long long k0 = (long long) s * per;
            if (k0 >= nk) return;   // (the whole work-group)
            const long long k1 = sycl::min(nk, k0 + per);
            const float* qr = q + ((size_t) (r / grp) * heads + g * grp + r % grp) * kDsHead + lane * 4;
            const float q0 = qr[0] * scale, q1 = qr[1] * scale, q2 = qr[2] * scale, q3 = qr[3] * scale;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float m = -kInf, l = 0.0f;
            const size_t cell_stride = (size_t) kv_heads * kDsHead, g_off = (size_t) g * kDsHead;
            const int tid = r * 32 + lane, nthreads = R * 32;
            const bool direct = !HAS_TAGS && (lo + k1 <= cap);
            for (long long kt = k0; kt < k1; kt += kDsSmTile) {
                const int n_t = (int) sycl::min((long long) kDsSmTile, k1 - kt);
                if constexpr (HAS_TAGS) {
                    if (tid < kDsSmTile) {
                        if (tid < n_t) {
                            const long long au = lo + kt + tid;
                            const long long cu_ = au % cap;
                            s_cell[tid] = cu_;
                            s_valid[tid] = tags[cu_] == au ? 1 : 0;
                        } else {
                            s_valid[tid] = 0;
                        }
                    }
                    sync_block(it);
                    for (int idx = tid; idx < n_t * (kDsHead / 8); idx += nthreads) {
                        const int u = idx >> 4, v8 = (idx & 15) * 8;
                        if (s_valid[u]) {
                            const size_t o = (size_t) s_cell[u] * cell_stride + g_off + v8;
                            *reinterpret_cast<sycl::uint4*>(sk + u * kDsHead + v8) = *reinterpret_cast<const sycl::uint4*>(keys + o);
                            *reinterpret_cast<sycl::uint4*>(sv + u * kDsHead + v8) = *reinterpret_cast<const sycl::uint4*>(vals + o);
                        }
                    }
                } else {
                    for (int idx = tid; idx < n_t * (kDsHead / 8); idx += nthreads) {
                        const int u = idx >> 4, v8 = (idx & 15) * 8;
                        const long long au = lo + kt + u;
                        const long long cu_ = direct ? au : au % cap;
                        const size_t o = (size_t) cu_ * cell_stride + g_off + v8;
                        *reinterpret_cast<sycl::uint4*>(sk + u * kDsHead + v8) = *reinterpret_cast<const sycl::uint4*>(keys + o);
                        *reinterpret_cast<sycl::uint4*>(sv + u * kDsHead + v8) = *reinterpret_cast<const sycl::uint4*>(vals + o);
                    }
                }
                sync_block(it);
                float ds[kDsSmTile];
                float tm = m;
#pragma unroll
                for (int u = 0; u < kDsSmTile; ++u) {
                    const bool ok = HAS_TAGS ? s_valid[u] != 0 : u < n_t;   // (the whole sub-group)
                    if (ok) {
                        const uint16_t* kp = sk + u * kDsHead + lane * 4;
                        const float d = warp_sum(q0 * half_to_float(kp[0]) + q1 * half_to_float(kp[1]) +
                                                 q2 * half_to_float(kp[2]) + q3 * half_to_float(kp[3]));
                        ds[u] = d;
                        tm = sycl::fmax(tm, d);
                    } else {
                        ds[u] = -kInf;
                    }
                }
                if (tm > -kInf) {
                    const float keep = m == -kInf ? 0.0f : sycl::exp(m - tm);
                    l *= keep;
                    a0 *= keep, a1 *= keep, a2 *= keep, a3 *= keep;
                    m = tm;
#pragma unroll
                    for (int u = 0; u < kDsSmTile; ++u) {
                        const bool ok = HAS_TAGS ? s_valid[u] != 0 : u < n_t;
                        if (ok) {
                            const float w = sycl::exp(ds[u] - m);
                            l += w;
                            const uint16_t* vp = sv + u * kDsHead + lane * 4;
                            a0 += w * half_to_float(vp[0]);
                            a1 += w * half_to_float(vp[1]);
                            a2 += w * half_to_float(vp[2]);
                            a3 += w * half_to_float(vp[3]);
                        }
                    }
                }
                sync_block(it);
            }
            float* out = part + ((size_t) g * kDsSplits + s) * kDsRows * kDsPart + r * kDsPart;
            out[lane * 4 + 0] = a0;
            out[lane * 4 + 1] = a1;
            out[lane * 4 + 2] = a2;
            out[lane * 4 + 3] = a3;
            if (lane == 0) out[kDsHead] = m, out[kDsHead + 1] = l;
        });
    });
}

// The 16 largest of row[lo, hi) (the ids are positions), in descending order (a tie: the lower id first), by one
// work-group of 256: each work-item keeps the 16 largest of its strided share, then 16 rounds take the group's best.
inline void d2_top16_range(const float* row, int lo, int hi, int32_t* out_i, float* out_v, float* sv, int* si,
                           float* wv, int* wi, int* wt, const sycl::nd_item<3>& it) {
    constexpr int W = kD2TopK + 1;
    const int tid = (int) it.get_local_id(2), lane = tid & 31, warp = tid >> 5;
    float lv[kD2TopK];
    int li[kD2TopK];
#pragma unroll
    for (int j = 0; j < kD2TopK; ++j) lv[j] = -kInf, li[j] = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        float v = row[i];
        int id = i;
        if (!(v > lv[kD2TopK - 1])) continue;   // ids rise along the stride, so an equal value is never earlier
#pragma unroll
        for (int j = 0; j < kD2TopK; ++j) {
            if (v > lv[j]) {
                const float tv = lv[j];
                const int ti = li[j];
                lv[j] = v, li[j] = id;
                v = tv, id = ti;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kD2TopK; ++j) sv[tid * W + j] = lv[j], si[tid * W + j] = li[j];
    int head = 0;   // this work-item's next unconsumed entry
    for (int r = 0; r < kD2TopK; ++r) {
        float v = head < kD2TopK ? sv[tid * W + head] : -kInf;
        int id = head < kD2TopK ? si[tid * W + head] : 0x7fffffff;
        int who = tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = shfl_xor(v, o);
            const int oi = shfl_xor(id, o);
            const int ow = shfl_xor(who, o);
            if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
        }
        if (lane == 0) wv[warp] = v, wi[warp] = id, wt[warp] = who;
        sync_block(it);
        float bv = wv[0];
        int bi = wi[0], bw = wt[0];
        for (int w = 1; w < 8; ++w)
            if (wv[w] > bv || (wv[w] == bv && wi[w] < bi)) bv = wv[w], bi = wi[w], bw = wt[w];
        if (tid == 0) out_i[r] = bi, out_v[r] = bv;
        if (tid == bw) ++head;
        sync_block(it);   // wv, wi, wt are free again
    }
}

inline void scr_k4_sc(int sb, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (sb < 4) {
        sc = q[sb] & 63u;
        m = q[sb + 4] & 63u;
    } else {
        sc = (q[sb + 4] & 0x0Fu) | ((q[sb - 4] & 0xC0u) >> 2);
        m = (q[sb + 4] >> 4) | ((q[sb] & 0xC0u) >> 2);
    }
}

// the head copies' layout (ds_screen_pack()): rows in tiles of 32, a copy row 2 bits a weight in uint4 words plus a
// half scale a 32-weight group; a tile keeps kScrPer candidates
constexpr int kScrPer = 4;
inline int64_t scr_tiles(int64_t n) { return (n + 31) / 32; }
constexpr int scr_nw4(int n_in) { return n_in / 64; }   // uint4 words of a copy row
inline size_t scr_bytes(int64_t n, int n_in) { return (size_t) scr_tiles(n) * scr_nw4(n_in) * 32 * (16 + 4); }
inline uint16_t* scr_scales(const void* copy, int64_t n, int n_in) {
    return (uint16_t*) ((char*) copy + (size_t) scr_tiles(n) * scr_nw4(n_in) * 32 * 16);
}
inline int64_t scr_token(int64_t r, int64_t tiles) { return (r & 31) * tiles + (r >> 5); }   // a copy row's token slot
inline int scr_level(float w, float sh) { return sycl::min(3, sycl::max(0, (int) sycl::floor(w / sh + 2.0f))); }

// A 32-weight group's scale for four levels: of a few candidates, the one of least squared error, then stretched by
// sqrt(|w|^2 / <w, w_hat>) (the least-squares copy scores the rows near the best low)
inline uint16_t scr_fit(const float* w, float& sh_out) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = sycl::fmax(amax, sycl::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = kInf;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = half_to_float(float_to_half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) scr_level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) best_e = e, best_s = s;
    }
    uint16_t hs = float_to_half(best_s);
    const float sh = half_to_float(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        const float r = ((float) scr_level(w[l], sh) - 1.5f) * sh;
        ww += w[l] * w[l];
        wr += w[l] * r;
    }
    if (wr > 0.0f) hs = float_to_half(sh * sycl::sqrt(ww / wr));
    return hs;
}

inline int dp4a(int a, int b, int c) { return c + dot4(a, b); }   // CUDA's __dp4a
inline float half_lo(sycl::half2 h) { return (float) h[0]; }
inline float half_hi(sycl::half2 h) { return (float) h[1]; }
inline float ld_half(const uint8_t* p) { return half_to_float(uint16_t(p[0] | (p[1] << 8))); }

// one uint4 word w4 of a copy row (a lane a row) added to the row's score acc
inline void scr_word(float& acc, sycl::uint4 w, uint32_t s, int w4, const int* xi, const float* xs, const float* xdd) {
    const uint32_t ww[4] = {w.x(), w.y(), w.z(), w.w()};
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int g = 2 * w4 + hh;
        int P = 0;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint32_t v = ww[2 * hh + c];
            const int* x0 = xi + g * 8 + c * 4;
            P = dp4a((int) (v & 0x03030303u), x0[0], P);
            P = dp4a((int) ((v >> 2) & 0x03030303u), x0[1], P);
            P = dp4a((int) ((v >> 4) & 0x03030303u), x0[2], P);
            P = dp4a((int) ((v >> 6) & 0x03030303u), x0[3], P);
        }
        const float sg = half_to_float((uint16_t) (hh ? (s >> 16) : (s & 0xffff)));
        acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
    }
}

// a Q8_0 / Q5_K / Q4_K head row of nb 32-value groups by a q8_1 row, on a sub-group
inline float scr_dot(const uint8_t* w, const QB* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.0f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * 34;
        const uint16_t* q16 = (const uint16_t*) (blk + 2);
        const int* xq = (const int*) x[b].qs;
        const int w0 = (int) q16[2 * k] | ((int) q16[2 * k + 1] << 16);
        const int w1 = (int) q16[2 * k + 2] | ((int) q16[2 * k + 3] << 16);
        const int sumi = dp4a(w1, xq[k + 1], dp4a(w0, xq[k], 0));
        s += ld_half(blk) * half_lo(x[b].ds) * (float) sumi;
    }
    return warp_sum(s);
}
inline float scr_dot_k(const uint8_t* w, const QB* x, int nb, int lane, bool k5) {
    float s = 0.0f;
    const size_t bb = k5 ? 176u : 144u;
    for (int g = lane; g < nb; g += 32) {
        const int blk_idx = g >> 3, sb = g & 7;
        const uint8_t* blk = w + (size_t) blk_idx * bb;
        const float d = ld_half(blk), dmin = ld_half(blk + 2);
        uint8_t s0, m0;
        scr_k4_sc(sb, blk + 4, s0, m0);
        const float dl = d * (float) s0, ml = dmin * (float) m0;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + (k5 ? 48 : 16) + 32 * (sb >> 1);
        const uint8_t ul = (uint8_t) (1u << sb);
        const int shift = (sb & 1) ? 4 : 0;
        const int* xq = (const int*) x[g].qs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int l0 = 4 * j;
            int qv = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = ((qs[l0 + b] >> shift) & 0x0F) + (k5 && (qh[l0 + b] & ul) ? 16 : 0);
                qv |= v << (8 * b);
            }
            sumi = dp4a(qv, xq[j], sumi);
        }
        s += dl * half_lo(x[g].ds) * (float) sumi - ml * half_hi(x[g].ds);
    }
    return warp_sum(s);
}

}  // namespace

// ---- the screened heads (DFlash2's ds2_screen_topk(); DSpark's ds_head_pick() is not on SYCL yet)

bool ds_screens(int n_embd, int rank) { return n_embd == 2304 && rank == 256; }
size_t ds_screen_bytes(int n_in, int64_t n_rows) { return scr_bytes(n_rows, n_in); }
int64_t ds_screen_rows(int64_t n_rows) { return scr_tiles(n_rows) * 32; }
size_t ds_screen_scratch_bytes(int64_t n_rows) { return (size_t) scr_tiles(n_rows) * (kScrPer + 1) * 2 * sizeof(float); }

// The head's 2-bit copy: a work-item a 32-weight group g of copy row `row` (the token scr_token() gives it, or its
// shortlist's), from the Q8_0 / Q4_K / Q5_K head
void ds_screen_pack(const void* wv, int n_in, int64_t n_rows, void* copy, void* stream, uint32_t type,
                    const int32_t* shortlist) {
    if (n_in != 2304 && n_in != 256) throw std::logic_error("ds_screen_pack: rows of 2,304 or 256");
    if (type != 8u && type != 12u && type != 13u) throw std::logic_error("ds_screen_pack: Q8_0, Q4_K or Q5_K");
    sycl_dev::q(stream).q.memset(copy, 0, scr_bytes(n_rows, n_in));   // the last tile's rows past n_rows score as zeros
    const int64_t tiles = scr_tiles(n_rows), NB = n_in / 32, kNw4 = scr_nw4(n_in);
    const int64_t total = tiles * 32 * NB;
    uint16_t* sc = scr_scales(copy, n_rows, n_in);
    const uint8_t* w_raw = static_cast<const uint8_t*>(wv);
    auto* wq = static_cast<uint32_t*>(copy);
    sycl_dev::q(stream).parallel_for(sycl::range<1>((size_t) ((total + 127) / 128 * 128)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        if (i >= total) return;
        const int64_t row = i / NB, slot = scr_token(row, tiles);
        const int g = (int) (i % NB);
        if (slot >= n_rows) return;   // past the vocabulary (or shortlist): zeros, masked when scored
        const int64_t tok = shortlist ? (int64_t) shortlist[slot] : slot;
        float w[32];
        if (type == 13u || type == 12u) {
            const bool k5 = type == 13u;
            const size_t bb = k5 ? 176u : 144u;
            const int blk_idx = g >> 3, sb = g & 7;
            const uint8_t* blk = w_raw + ((size_t) tok * (n_in / 256) + blk_idx) * bb;
            const float d = ld_half(blk), dmin = ld_half(blk + 2);
            uint8_t s0, m0;
            scr_k4_sc(sb, blk + 4, s0, m0);
            const float dl = d * (float) s0, ml = dmin * (float) m0;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + (k5 ? 48 : 16) + 32 * (sb >> 1);
            const uint8_t ul = (uint8_t) (1u << sb);
            const int shift = (sb & 1) ? 4 : 0;
            for (int l = 0; l < 32; ++l) {
                const int qv = ((qs[l] >> shift) & 0x0F) + (k5 && (qh[l] & ul) ? 16 : 0);
                w[l] = dl * (float) qv - ml;
            }
        } else {   // Q8_0
            const uint8_t* b = w_raw + ((size_t) tok * NB + g) * 34;
            const float d = ld_half(b);
            for (int l = 0; l < 32; ++l) w[l] = d * (float) (int8_t) b[2 + l];
        }
        float sh;
        const uint16_t hs = scr_fit(w, sh);
        const int64_t tile = row >> 5;
        const int lane = (int) (row & 31), w4 = g / 2, h = g & 1;
        uint32_t words[2] = {0u, 0u};
        for (int c = 0; c < 2; ++c)
            for (int ii = 0; ii < 4; ++ii)
                for (int bb = 0; bb < 4; ++bb)
                    words[c] |= (uint32_t) scr_level(w[c * 16 + 4 * ii + bb], sh) << (8 * bb + 2 * ii);
        uint32_t* wd = wq + (((size_t) tile * kNw4 + w4) * 32 + lane) * 4 + 2 * h;
        wd[0] = words[0];
        wd[1] = words[1];
        sc[(((size_t) tile * kNw4 + w4) * 32 + lane) * 2 + h] = hs;
    });
}

void ds_screen_order(const float* by_token, int64_t n_rows, float* by_row, void* stream) {
    const int64_t n = ds_screen_rows(n_rows), tiles = scr_tiles(n_rows);
    sycl_dev::q(stream).parallel_for(sycl::range<1>((size_t) ((n + 255) / 256 * 256)), [=](sycl::id<1> id) {
        const int64_t r = (int64_t) id[0];
        if (r >= n) return;
        const int64_t tok = scr_token(r, tiles);
        by_row[r] = tok < n_rows ? by_token[tok] : 0.0f;
    });
}

// approx[r][copy row] = the head copy's score of q8_1 row r of hq (r < rows): a work-group of 4 sub-groups takes
// kScrBaseTiles tiles of 32 copy rows, the sub-groups splitting a row's words, a lane a copy row; the copy is read once
// for all the rows
void ds_head_base(const DsScreen& hs, const void* hq, int rows, float* approx, void* stream) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds_head_base: 1 to 7 rows");
    constexpr int N_IN = 2304, NB = N_IN / 32, kNw4 = N_IN / 64, NW = kNw4 / 4, kScrBaseTiles = 4;

    const int64_t n_tiles = scr_tiles(hs.n_rows), n_pad = ds_screen_rows(hs.n_rows);
    const auto* wq = static_cast<const sycl::uint4*>(hs.head_sc);
    const auto* sc = reinterpret_cast<const uint32_t*>(scr_scales(hs.head_sc, hs.n_rows, N_IN));
    const QB* x = static_cast<const QB*>(hq);
    const unsigned groups_x = (unsigned) ((n_tiles + kScrBaseTiles - 1) / kScrBaseTiles);
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<int> lxi(sycl::range<1>(kDsDraftsMax * N_IN / 4), h);
        Local<float> lxs(sycl::range<1>(kDsDraftsMax * NB), h), lxd(sycl::range<1>(kDsDraftsMax * NB), h),
            lred(sycl::range<1>(kDsDraftsMax * 4 * 32), h);
        h.parallel_for(grid(groups_x, 1, 1, 128), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            int* xi = ptr(lxi);
            float* xs = ptr(lxs);
            float* xdd = ptr(lxd);
            float* red = ptr(lred);
            const int tid = cu.tx(), warp = tid >> 5, lane = tid & 31;
            for (int r = 0; r < rows; ++r) {   // the q8_1 rows: codes as ints, each block's scale and scaled code sum
                const QB* xr = x + (size_t) r * NB;
                for (int i = tid; i < NB * 8; i += 128) xi[r * (N_IN / 4) + i] = ((const int*) xr[i / 8].qs)[i % 8];
                for (int b = tid; b < NB; b += 128) {
                    const int* qv = (const int*) xr[b].qs;
                    int sum = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum = dp4a(0x01010101, qv[i], sum);
                    const float d8 = half_lo(xr[b].ds);
                    xdd[r * NB + b] = d8;
                    xs[r * NB + b] = d8 * (float) sum;
                }
            }
            const int64_t t_end = sycl::min(n_tiles, (int64_t) (cu.bx() + 1) * kScrBaseTiles);
            for (int64_t tile = (int64_t) cu.bx() * kScrBaseTiles; tile < t_end; ++tile) {
                const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
                // a word at a time into every row's score: one word and the row sums are live, not all NW words
                // (those spill on Xe); each row adds its words in the same order
                float acc[kDsDraftsMax];
#pragma unroll
                for (int r = 0; r < kDsDraftsMax; ++r) acc[r] = 0.0f;
                sync_block(it);   // the rows are in, and red is free again
                for (int j = 0; j < NW; ++j) {
                    const sycl::uint4 w = wq[base + (size_t) j * 32];
                    const uint32_t s = sc[base + (size_t) j * 32];
#pragma unroll
                    for (int r = 0; r < kDsDraftsMax; ++r)
                        if (r < rows)
                            scr_word(acc[r], w, s, warp * NW + j, xi + r * (N_IN / 4), xs + r * NB, xdd + r * NB);
                }
#pragma unroll
                for (int r = 0; r < kDsDraftsMax; ++r)
                    if (r < rows) red[(r * 4 + warp) * 32 + lane] = acc[r];
                sync_block(it);
                const int64_t row = tile * 32 + lane;
                for (int r = warp; r < rows; r += 4)
                    approx[r * n_pad + row] = red[(r * 4 + 0) * 32 + lane] + red[(r * 4 + 1) * 32 + lane] +
                                              red[(r * 4 + 2) * 32 + lane] + red[(r * 4 + 3) * 32 + lane];
            }
        });
    });
}

// ---- the drafter layers (both drafters)

void ds_rope(float* x, int heads, int rows, const float* w, float eps, float theta, const DsPos& p, uint16_t* cache,
             int64_t cap, const float* v, uint16_t* vcache, void* stream, long long* tags) {
    if (rows <= 0) return;
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<float> lp(sycl::range<1>(kDsHead / 32), h), ly(sycl::range<1>(kDsHead), h);
        h.parallel_for(grid(rows, heads, 1, kDsHead), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            const int t = cu.bx(), hh = cu.by(), i = cu.tx();
            float* row = x + ((size_t) t * heads + hh) * kDsHead;
            const long long pos = ds_pos(p, t);
            const float out = norm_rotate(row[i], w, eps, theta, pos, ptr(lp), ptr(ly), it, i);
            if (!cache) {
                row[i] = out;
                return;
            }
            const size_t cell = (size_t) (pos % cap) * heads * kDsHead + (size_t) hh * kDsHead + i;
            cache[cell] = float_to_half(out);
            if (v) vcache[cell] = float_to_half(v[((size_t) t * heads + hh) * kDsHead + i]);
            if (tags && hh == 0 && i == 0) tags[pos % cap] = pos;
        });
    });
}

void ds_rope_qkv(float* q, float* k, const float* v, int heads, int kv_heads, int rows, const float* qw,
                 const float* kw, float eps, float theta, const DsPos& p, uint16_t* kcache, uint16_t* vcache,
                 int64_t cap, long long* tags, void* stream) {
    if (rows <= 0) return;
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<float> lp(sycl::range<1>(kDsHead / 32), h), ly(sycl::range<1>(kDsHead), h);
        h.parallel_for(grid(rows, heads + kv_heads, 1, kDsHead), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            const int t = cu.bx(), b = cu.by(), i = cu.tx();
            const bool is_q = b < heads;
            const int hh = is_q ? b : b - heads;
            const int nh = is_q ? heads : kv_heads;
            float* row = (is_q ? q : k) + ((size_t) t * nh + hh) * kDsHead;
            const long long pos = ds_pos(p, t);
            const float out = norm_rotate(row[i], is_q ? qw : kw, eps, theta, pos, ptr(lp), ptr(ly), it, i);
            if (is_q) {
                row[i] = out;
                return;
            }
            const size_t cell = (size_t) (pos % cap) * kv_heads * kDsHead + (size_t) hh * kDsHead + i;
            kcache[cell] = float_to_half(out);
            if (v) vcache[cell] = float_to_half(v[((size_t) t * kv_heads + hh) * kDsHead + i]);
            if (tags && hh == 0 && i == 0) tags[pos % cap] = pos;
        });
    });
}

size_t ds_attend_floats(int kv_heads) { return (size_t) kv_heads * kDsSplits * kDsRows * kDsPart; }

void ds_attend(const float* q, const uint16_t* keys, const uint16_t* vals, const long long* tags, int64_t cap,
               const DsPos& p, int window, int rows, int heads, int kv_heads, float scale, float* part, float* out,
               void* stream, void* q8) {
    const int grp = heads / kv_heads, R = rows * grp;
    if (heads % kv_heads || R < 1 || R > kDsRows)
        throw std::logic_error("ds_attend: more query rows a kv head than it holds");
    if (tags)
        ds_part_launch<true>(q, keys, vals, tags, (long long) cap, p, rows, window, heads, kv_heads, scale, part, R, stream);
    else
        ds_part_launch<false>(q, keys, vals, tags, (long long) cap, p, rows, window, heads, kv_heads, scale, part, R, stream);
    // query row t (group x), head h (group y), a work-item a value: the splits' parts joined (+ optional q8_1)
    QB* y8 = static_cast<QB*>(q8);
    const DsPos pp = p;
    sycl_dev::q(stream).parallel_for(grid(rows, heads, 1, kDsHead), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int t = cu.bx(), hh = cu.by(), d = cu.tx();
        long long lo, nk;
        int per;
        ds_span(pp, rows, window, lo, nk, per);
        const int ns = (int) ((nk + per - 1) / per);
        const size_t step = (size_t) kDsRows * kDsPart;
        const float* in = part + (size_t) (hh / grp) * kDsSplits * step + (size_t) (t * grp + hh % grp) * kDsPart;
        float m = -kInf;
        for (int s = 0; s < ns; ++s) m = sycl::fmax(m, in[s * step + kDsHead]);
        float l = 0.0f, a = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float ms = in[s * step + kDsHead];
            const float w = ms == -kInf ? 0.0f : sycl::exp(ms - m);   // a split of cells that hold other positions
            l += w * in[s * step + kDsHead + 1];
            a += w * in[s * step + d];
        }
        const float yv = l > 0.0f ? a / l : 0.0f;
        const int idx = (t * heads + hh) * kDsHead + d;
        out[idx] = yv;
        if (y8) q8_put(y8, idx, yv);
    });
}

void ds_swiglu(float* g, const float* u, size_t n, void* stream) {
    sycl_dev::q(stream).parallel_for(grid(groups(n, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i < n) g[i] = g[i] / (1.0f + sycl::exp(-g[i])) * u[i];
    });
}

// ---- the DFlash2 drafter

void ds2_cat(const float* tap, size_t stride, int n, int rows, float* out, void* stream) {
    if (rows <= 0) return;
    sycl_dev::q(stream).parallel_for(grid(rows, 4, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int t = cu.bx(), k = cu.by();
        for (int i = cu.tx(); i < n; i += cu.dx()) out[((size_t) t * 4 + k) * n + i] = tap[(size_t) k * stride + (size_t) t * n + i];
    });
}

void ds2_block_in(float* x, const float* mask, int n, int rows, void* stream) {
    sycl_dev::q(stream).parallel_for(grid(groups((size_t) n, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i >= n) return;
        for (int t = 1; t < rows; ++t) x[(size_t) t * n + i] = mask[i];
    });
}

void ds2_conv(const float* hidden, const float* dyn, int dyn_row, const float* base, int side, int taps, int group,
              int n, int rows, const float* acc, float* out, void* stream) {
    sycl_dev::q(stream).parallel_for(grid(groups((size_t) n, 256), rows, 1, 256), [=](sycl::nd_item<3> it) {
        const Cu cu{it};
        const int t = cu.by();
        const int c = cu.bx() * cu.dx() + cu.tx();
        if (c >= n) return;
        const int g = c / group, gs = n / group;
        float sum = acc ? acc[(size_t) t * n + c] : 0.0f;
        for (int j = 0; j < taps && j <= t; ++j) {
            const float w = base[((size_t) side * taps + j) * n + c] + dyn[(size_t) t * dyn_row + (side * taps + j) * gs + g];
            sum = sycl::fma(w, hidden[(size_t) (t - j) * n + c], sum);
        }
        out[(size_t) t * n + c] = sum;
    });
}

namespace {
// split s of row r (groups x, y): the 16 largest of its share of the first n_valid logits into its slot of the
// partials.  The shares are contiguous ranges, so a tie still has the lower id first.
void topk_part(const float* logits, size_t stride, int n_valid, int rows, int32_t* pidx, float* pval, void* stream) {
    constexpr int W = kD2TopK + 1;
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<float> lsv(sycl::range<1>(256 * W), h), lwv(sycl::range<1>(8), h);
        Local<int> lsi(sycl::range<1>(256 * W), h), lwi(sycl::range<1>(8), h), lwt(sycl::range<1>(8), h);
        h.parallel_for(grid(rows, kDs2TopKSplits, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            const int r = cu.bx(), s = cu.by();
            const int chunk = (n_valid + kDs2TopKSplits - 1) / kDs2TopKSplits;
            const int lo = sycl::min(s * chunk, n_valid), hi = sycl::min(lo + chunk, n_valid);
            const size_t slot = ((size_t) r * kDs2TopKSplits + s) * kD2TopK;
            d2_top16_range(logits + (size_t) r * stride, lo, hi, pidx + slot, pval + slot, ptr(lsv), ptr(lsi), ptr(lwv),
                           ptr(lwi), ptr(lwt), it);
        });
    });
}
}  // namespace

void ds2_topk(const float* logits, size_t stride, int n_valid, int rows, int32_t* idx, float* val, int32_t* pidx,
              float* pval, void* stream) {
    topk_part(logits, stride, n_valid, rows, pidx, pval, stream);
    // row r (group x): the 16 largest of its kDs2TopKSplits * 16 partial candidates, in descending order (a tie: the
    // lower id first)
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        constexpr int N = kDs2TopKSplits * kD2TopK;
        Local<float> lcv(sycl::range<1>(N), h), lwv(sycl::range<1>(8), h);
        Local<int> lci(sycl::range<1>(N), h), lused(sycl::range<1>(N), h), lwi(sycl::range<1>(8), h), lwk(sycl::range<1>(8), h);
        h.parallel_for(grid(rows, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* cv = ptr(lcv);
            float* wv = ptr(lwv);
            int* ci = ptr(lci);
            int* used = ptr(lused);
            int* wi = ptr(lwi);
            int* wk = ptr(lwk);
            const int r = cu.bx(), tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
            for (int k = tid; k < N; k += 256) cv[k] = pval[(size_t) r * N + k], ci[k] = pidx[(size_t) r * N + k], used[k] = 0;
            sync_block(it);
            for (int round = 0; round < kD2TopK; ++round) {
                float bv = -kInf;
                int bi = 0x7fffffff, bk = -1;
                for (int k = tid; k < N; k += 256) {
                    if (used[k]) continue;
                    if (bk < 0 || cv[k] > bv || (cv[k] == bv && ci[k] < bi)) bv = cv[k], bi = ci[k], bk = k;
                }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = shfl_xor(bv, o);
                    const int oi = shfl_xor(bi, o);
                    const int ok = shfl_xor(bk, o);
                    if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi, bk = ok;
                }
                if (lane == 0) wv[warp] = bv, wi[warp] = bi, wk[warp] = bk;
                sync_block(it);
                if (tid == 0) {
                    float xv = wv[0];
                    int xi = wi[0], xk = wk[0];
                    for (int w = 1; w < 8; ++w)
                        if (wk[w] >= 0 && (xk < 0 || wv[w] > xv || (wv[w] == xv && wi[w] < xi))) xv = wv[w], xi = wi[w], xk = wk[w];
                    idx[(size_t) r * kD2TopK + round] = xi;
                    val[(size_t) r * kD2TopK + round] = xv;
                    used[xk] = 1;
                }
                sync_block(it);
            }
        });
    });
}

// ds2_topk() from the head copy's approximate scores: the per-split 16 best copy rows (topk_part() on approx), then a
// work-group a row: the kD2Cand best approximate rows scored exactly (head row . q8_1 row), the exact 16 largest in
// descending order (a tie: the lower token id first).  A row past the vocabulary (or shortlist) is never a candidate.
void ds2_screen_topk(const float* approx, int64_t n_pad, int64_t n_tok, int rows, const void* hq, const void* head_v,
                     int32_t* idx, float* val, int32_t* pidx, float* pval, void* stream, uint32_t head_type,
                     const int32_t* shortlist) {
    if (rows < 1 || rows > kDsDraftsMax) throw std::logic_error("ds2_screen_topk: 1 to 7 rows");
    if (head_type != 8u && head_type != 12u && head_type != 13u)
        throw std::logic_error("ds2_screen_topk: Q8_0, Q4_K or Q5_K");
    topk_part(approx, (size_t) n_pad, (int) n_pad, rows, pidx, pval, stream);
    const QB* hqb = static_cast<const QB*>(hq);
    const uint8_t* head = static_cast<const uint8_t*>(head_v);
    const int64_t tiles = scr_tiles(n_tok);
    const int ntok = (int) n_tok;
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        constexpr int N = kDs2TopKSplits * kD2TopK;
        Local<float> lcv(sycl::range<1>(N), h), lev(sycl::range<1>(kD2Cand), h), lwv(sycl::range<1>(8), h);
        Local<int> lct(sycl::range<1>(N), h), lused(sycl::range<1>(N), h), lcand(sycl::range<1>(kD2Cand), h),
            ltaken(sycl::range<1>(kD2Cand), h), lwk(sycl::range<1>(8), h);
        Local<QB> lxq(sycl::range<1>(kD2HeadBlocks), h);
        h.parallel_for(grid(rows, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* cv = ptr(lcv);
            float* ev = ptr(lev);
            float* wv = ptr(lwv);
            int* ct = ptr(lct);
            int* used = ptr(lused);
            int* cand = ptr(lcand);
            int* taken = ptr(ltaken);
            int* wk = ptr(lwk);
            QB* xq = ptr(lxq);
            const int r = cu.bx(), tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
            for (int k = tid; k < N; k += 256) {
                const int row = pidx[(size_t) r * N + k];
                const float v = pval[(size_t) r * N + k];
                const int64_t slot = row == 0x7fffffff ? -1 : scr_token(row, tiles);
                const bool ok = slot >= 0 && slot < ntok;
                cv[k] = ok ? v : -kInf;
                ct[k] = ok ? (shortlist ? shortlist[slot] : (int) slot) : -1;
                used[k] = 0;
            }
            for (int i = tid; i < kD2HeadBlocks * (int) sizeof(QB) / 4; i += 256)
                reinterpret_cast<int*>(xq)[i] = reinterpret_cast<const int*>(hqb + (size_t) r * kD2HeadBlocks)[i];
            sync_block(it);
            for (int round = 0; round < kD2Cand; ++round) {   // the kD2Cand best approximate rows
                float bv = -kInf;
                int bk = -1;
                for (int k = tid; k < N; k += 256)
                    if (!used[k] && ct[k] >= 0 && (bk < 0 || cv[k] > bv)) bv = cv[k], bk = k;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = shfl_xor(bv, o);
                    const int ok = shfl_xor(bk, o);
                    if (ok >= 0 && (bk < 0 || ov > bv || (ov == bv && ok < bk))) bv = ov, bk = ok;
                }
                if (lane == 0) wv[warp] = bv, wk[warp] = bk;
                sync_block(it);
                if (tid == 0) {
                    float xv = wv[0];
                    int xk = wk[0];
                    for (int w = 1; w < 8; ++w)
                        if (wk[w] >= 0 && (xk < 0 || wv[w] > xv || (wv[w] == xv && wk[w] < xk))) xv = wv[w], xk = wk[w];
                    cand[round] = xk >= 0 ? ct[xk] : -1;
                    if (xk >= 0) used[xk] = 1;
                    taken[round] = 0;
                }
                sync_block(it);
            }
            for (int c = warp; c < kD2Cand; c += 8) {   // exact scores, a sub-group a candidate
                const int tok = cand[c];
                float acc = -kInf;
                if (tok >= 0)
                    acc = head_type == 13u ? scr_dot_k(head + (size_t) tok * (kD2HeadBlocks / 8) * 176, xq, kD2HeadBlocks, lane, true)
                        : head_type == 12u ? scr_dot_k(head + (size_t) tok * (kD2HeadBlocks / 8) * 144, xq, kD2HeadBlocks, lane, false)
                                           : scr_dot(head + (size_t) tok * kD2HeadBlocks * 34, xq, kD2HeadBlocks, lane);
                if (lane == 0) ev[c] = acc;
            }
            sync_block(it);
            if (warp == 0) {   // the 16 largest exact scores, a tie to the lower token id
                for (int round = 0; round < kD2TopK; ++round) {
                    float bv = -kInf;
                    int bt = 0x7fffffff, bc = -1;
                    for (int c = lane; c < kD2Cand; c += 32) {
                        if (taken[c] || cand[c] < 0) continue;
                        if (bc < 0 || ev[c] > bv || (ev[c] == bv && cand[c] < bt)) bv = ev[c], bt = cand[c], bc = c;
                    }
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = shfl_xor(bv, o);
                        const int ot = shfl_xor(bt, o);
                        const int oc = shfl_xor(bc, o);
                        if (oc >= 0 && (bc < 0 || ov > bv || (ov == bv && ot < bt))) bv = ov, bt = ot, bc = oc;
                    }
                    if (lane == 0) {
                        idx[(size_t) r * kD2TopK + round] = bc >= 0 ? bt : 0x7fffffff;
                        val[(size_t) r * kD2TopK + round] = bv;
                        if (bc >= 0) taken[bc] = 1;
                    }
                    sycl::group_barrier(it.get_sub_group());
                }
            }
        });
    });
}

// The selector's walk, one work-group of 512 (a sub-group a candidate): draft s, from the 16 candidates of mask row
// s + 1 and the row's gate, scores candidate k as cap tanh((val + sum_r prev_cb[prev][r] gate[r] succ_cb[cand][r]) /
// cap), prev the token picked before it (the anchor for the first); the pick is the largest (the lower id of a tie)
// and its probability the softmax of the 16 scores.
void ds2_select(const int32_t* idx, const float* val, const float* gate, int rank, const uint16_t* prev_cb,
                const uint16_t* succ_cb, int steps, const long long* anchor, float cap, int n_tok, Likeliest* out,
                void* stream) {
    if (rank > kD2MaxRank) throw std::logic_error("ds2_select: the selector's rank is more than it holds");
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<float> lpred(sycl::range<1>(kD2MaxRank), h), lscore(sycl::range<1>(kD2TopK), h);
        Local<int> lprev(sycl::range<1>(1), h);
        h.parallel_for(grid(1, 1, 1, 512), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            float* pred = ptr(lpred);
            float* score = ptr(lscore);
            int* prev = ptr(lprev);
            const int tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
            if (tid == 0) prev[0] = (int) *anchor;
            sync_block(it);
            for (int s = 0; s < steps; ++s) {
                const int pv = prev[0];
                for (int r = tid; r < rank; r += 512) pred[r] = bf16_to_float(prev_cb[(size_t) pv * rank + r]) * gate[(size_t) s * rank + r];
                sync_block(it);
                const int cand = idx[s * kD2TopK + warp];
                const bool real = cand >= 0 && cand < n_tok;
                float dot = 0.0f;
                if (real)
                    for (int r = lane; r < rank; r += 32) dot = sycl::fma(pred[r], bf16_to_float(succ_cb[(size_t) cand * rank + r]), dot);
                dot = warp_sum(dot);
                if (lane == 0) {
                    const float x = val[s * kD2TopK + warp] + dot;
                    score[warp] = !real ? -kInf : cap > 0.0f ? cap * sycl::tanh(x / cap) : x;
                }
                sync_block(it);
                if (tid == 0) {
                    int best = 0;
                    for (int k = 1; k < kD2TopK; ++k)
                        if (score[k] > score[best] || (score[k] == score[best] && idx[s * kD2TopK + k] < idx[s * kD2TopK + best]))
                            best = k;
                    if (!(score[best] > -kInf)) {   // no candidate: a token that cannot be taken, with no confidence
                        out[s].token = pv;
                        out[s].prob = 0.0f;
                    } else {
                        float z = 0.0f;
                        for (int k = 0; k < kD2TopK; ++k) z += sycl::exp(score[k] - score[best]);
                        out[s].token = idx[s * kD2TopK + best];
                        out[s].prob = 1.0f / z;
                        prev[0] = out[s].token;
                    }
                }
                sync_block(it);
            }
        });
    });
}

// The single-sync bridge: the accepted window's length and next anchor from the greedy picks, the block's positions
// and anchor on the card, and the anchor's embedding row dequantized into out_y.
void ds_accept_embed(const Likeliest* picks, const int32_t* win_tok, int t, int64_t pos0, int max_rows,
                     long long* ds_at, const void* tok_embd_v, uint32_t tok_type, int n_embd, int n_vocab,
                     float* out_y, void* stream) {
    const auto* tok_embd = static_cast<const uint8_t*>(tok_embd_v);
    const long long p0 = (long long) pos0;
    sycl_dev::q(stream).submit([&](sycl::handler& h) {
        Local<int> la(sycl::range<1>(1), h);
        h.parallel_for(grid(1, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int tid = (int) it.get_local_id(2);
            int* s_anchor = ptr(la);
            if (tid == 0) {
                int right = 0;
                while (right < t - 1 && picks[right].token == win_tok[right + 1]) ++right;
                int a = picks[right].token;
                if (a < 0 || a >= n_vocab) a = 0;
                const long long next_pos = p0 + (long long) right + 1LL;
                for (int j = 0; j < max_rows; ++j) ds_at[2 * j] = next_pos + j;
                ds_at[2 * max_rows] = (long long) a;
                s_anchor[0] = a;
            }
            sync_block(it);
            const int64_t anchor = (int64_t) s_anchor[0];
            if (tok_type == 0u) {   // F32
                const float* row = reinterpret_cast<const float*>(tok_embd) + anchor * n_embd;
                for (int i = tid; i < n_embd; i += 256) out_y[i] = row[i];
            } else if (tok_type == 1u) {   // F16
                const uint16_t* row = reinterpret_cast<const uint16_t*>(tok_embd) + anchor * n_embd;
                for (int i = tid; i < n_embd; i += 256) out_y[i] = half_to_float(row[i]);
            } else if (tok_type == 30u) {   // BF16
                const uint16_t* row = reinterpret_cast<const uint16_t*>(tok_embd) + anchor * n_embd;
                for (int i = tid; i < n_embd; i += 256) out_y[i] = bf16_to_float(row[i]);
            } else if (tok_type == 8u) {   // Q8_0
                const uint8_t* row = tok_embd + anchor * (size_t) (n_embd / 32) * 34u;
                for (int i = tid; i < n_embd; i += 256) {
                    const uint8_t* blk = row + (size_t) (i >> 5) * 34u;
                    out_y[i] = half_to_float(uint16_t(blk[0] | (blk[1] << 8))) * (float) (int8_t) blk[2 + (i & 31)];
                }
            } else if (tok_type == 12u || tok_type == 13u) {   // Q4_K, Q5_K
                const bool k5 = tok_type == 13u;
                const size_t bb = k5 ? 176u : 144u;
                const uint8_t* row = tok_embd + anchor * (size_t) (n_embd / 256) * bb;
                for (int i = tid; i < n_embd; i += 256) {
                    const int blk_idx = i >> 8, rem = i & 255, sb = rem >> 5, l = rem & 31;
                    const uint8_t* blk = row + (size_t) blk_idx * bb;
                    const float d = half_to_float(uint16_t(blk[0] | (blk[1] << 8)));
                    const float dmin = half_to_float(uint16_t(blk[2] | (blk[3] << 8)));
                    uint8_t s0, m0;
                    scr_k4_sc(sb, blk + 4, s0, m0);
                    const uint8_t* qs = blk + (k5 ? 48 : 16) + 32 * (sb >> 1);
                    int qv = (sb & 1) ? (qs[l] >> 4) : (qs[l] & 0x0F);
                    if (k5 && (blk[16 + l] & (1u << sb))) qv += 16;
                    out_y[i] = d * (float) s0 * (float) qv - dmin * (float) m0;
                }
            }
        });
    });
}

}  // namespace strata::poly
