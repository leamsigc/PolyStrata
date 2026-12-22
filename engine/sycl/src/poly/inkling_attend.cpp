// engine/sycl/src/poly/inkling_attend.cpp - Inkling 2's attention-side kernels of src/poly/inkling2_kernels.hpp on
// SYCL: the fused Q/K/V step (ink_qkv, ink_qkv_rows, ink_qkv_win), the clips and head norms (ink_clip, ink_clips,
// ink_head_rms), the ring store (ink_store_ring) and the attention over an fp16 cache with its relative position bias
// and sink (ink_attend, ink_attend_rows and their sizes).  Each kernel is a translation of src/poly/inkling2.cu's of
// the same name, a CUDA block a work-group and a warp a sub-group of 32, with the sums in the same order.
//
// The fp16 cache only: the FP8, Q8_0 and Q4_0 caches (--kv fp8, q8_0, q4_0) stop with their name.  A prompt batch
// (ink_attend_batch) takes the flash kernel (flash_launch) or, with STRATA_INK_FLASH=0 or a shape it does not take,
// the token kernels over all its rows; attend_batch() on SYCL has no learned position bias, so every fp16 batch is
// taken here.  Neither rounds the weights to halves as CUDA's flash kernel rounds them.
#include "dev.hpp"

#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

// a launch whose work-groups need `floats` floats of local memory
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(std::max<size_t>(floats, 1)), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, lm.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// CUDA's block_max (inkling2.cu): the warps' maxima, then every thread takes them in order.  part: a float a warp.
template <class It> inline float block_max(float x, float* part, const It& it, int threads) {
    x = warp_max(x);
    const int t = (int) it.get_local_linear_id();
    if ((t & 31) == 0) part[t >> 5] = x;
    sync_block(it);
    float m = part[0];
    for (int k = 1; k < threads / WARP; ++k) m = sycl::fmax(m, part[k]);
    sync_block(it);
    return m;
}

// a q8_1 block, as native_quantize_q8_1() writes it (mmvq.cpp)
struct QB {
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

// Value i of a row into its q8_1 blocks: mmvq.cpp's quantize_one(), so the bytes native_quantize_q8_1() gives.  A
// sub-group's 32 lanes hold one block.
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }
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

inline int first_bit(unsigned b) { return (int) sycl::ctz(b) + 1; }   // CUDA's __ffs of a nonzero word

// ---- the convolutions' arithmetic, inkling2.cu's conv_value() and its state updates

inline float conv_value(const float* x, const float* state, const float* w, const float* dyn, int channels, int heads,
                        int taps, int t, int c, float norm) {
    float past[8];   // past[k]: the input k tokens back
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(taps - 1 + u) * channels + c];
    }
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[size_t(c) * taps + j];
    if (dyn) {
        const int head = c / (channels / heads);
        const float* d = dyn + (size_t(t) * heads + head) * taps;
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * d[lag];
    }
    return (past[0] + acc) * norm;
}

inline void conv_state_at(const float* x, float* state, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        state[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

inline void conv_state_into(const float* x, const float* state, float* out, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        out[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// ---- a head's clip and RMS, the whole work-group taking part (clip_head(), rms_head())

template <class It>
inline void clip_head(float* v, const float* sc, float thr, int dim, float alpha, float floor_, long long p, float* part,
                      const It& it) {
    const int tid = (int) it.get_local_linear_id(), nt = (int) it.get_local_range().size();
    float ss = 0.0f;
    for (int i = tid; i < dim; i += nt) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    const float tot = block_sum(ss, part, it, nt);
    float f = sycl::fmin(thr / (sycl::sqrt(tot) + 1e-6f), 1.0f);
    if (alpha > 0.0f) f *= 1.0f + alpha * sycl::log(sycl::fmax(1.0f, (float) (p + 1) / floor_));
    for (int i = tid; i < dim; i += nt) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

template <class It> inline void rms_head(float* v, int dim, float eps, float* part, const It& it) {
    const int tid = (int) it.get_local_linear_id(), nt = (int) it.get_local_range().size();
    float ss = 0.0f;
    for (int i = tid; i < dim; i += nt) ss += v[i] * v[i];
    const float f = 1.0f / sycl::sqrt(block_sum(ss, part, it, nt) / (float) dim + eps);
    for (int i = tid; i < dim; i += nt) v[i] *= f;
}

[[noreturn]] void no_cache(const char* what) {
    throw std::invalid_argument(std::string(what) + ": only an fp16 attention cache on SYCL (no --kv fp8, q8_0 or q4_0 yet)");
}

// ---- the fused Q/K/V step (ink_qkv): groups [0, n_head) Q's heads, then K's n_kv, V's n_kv, and the relative
// positions' n_head; 128 work-items

constexpr int kQkvThreads = 128;

template <class It>
inline void qkv_block(const InkQkv& a, int b, float k_norm, float v_norm, float* part, const It& it) {
    const long long p = a.at ? a.at[0] : (long long) a.pos;
    if (b < a.n_head) {
        clip_head(a.q + size_t(b) * a.dim, a.q_scale ? a.q_scale + size_t(b) * a.dim : nullptr, a.qk_thr, a.dim,
                  a.alpha, a.floor, p, part, it);
        return;
    }
    b -= a.n_head;
    if (b < 2 * a.n_kv) {
        const bool is_v = b >= a.n_kv;
        const int h = is_v ? b - a.n_kv : b, channels = a.n_kv * a.dim, i = (int) it.get_local_linear_id();
        const float* x = is_v ? a.vraw : a.kraw;
        float* state = is_v ? a.vstate : a.kstate;
        float* out = is_v ? a.v : a.k;
        if (i < a.dim) {
            const int c = h * a.dim + i;
            out[c] = conv_value(x, state, is_v ? a.vw : a.kw, is_v ? a.vdyn : a.kdyn, channels, a.n_kv, a.taps, 0, c,
                                is_v ? v_norm : k_norm);
            conv_state_at(x, state, channels, a.taps, 1, c);
        }
        float* head = out + size_t(h) * a.dim;
        if (is_v) rms_head(head, a.dim, a.eps, part, it);
        else clip_head(head, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, p, part, it);
        const long long row = a.ring > 0 ? p % a.ring : p;
        if (i < a.dim)
            (is_v ? a.vals : a.keys)[size_t(row) * channels + size_t(h) * a.dim + i] = float_to_half(head[i]);
        return;
    }
    b -= 2 * a.n_kv;
    clip_head(a.r + size_t(b) * a.n_rel, a.r_scale ? a.r_scale + size_t(b) * a.n_rel : nullptr, a.rel_thr, a.n_rel,
              a.alpha, a.floor, p, part, it);
}

void qkv_check(const InkQkv& a, const char* what) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1)
        throw std::invalid_argument(std::string(what) + ": heads of up to 128 values, 2 to 8 taps");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache(what);
}

float conv_norm(const float* dyn, int taps) { return 1.0f / std::sqrt((float) ((dyn ? 2 : 1) * taps + 1)); }

// ---- the attention over an fp16 cache: scores, softmax, values, join (inkling2.cu's ink_score_kernel,
// ink_softmax_kernel, ink_value_kernel, ink_join_kernel and their _rows forms)

constexpr int kMaxPer = 4;           // the most query heads on one key head
constexpr int kLaneHalves = 4;       // the most halves of a cache row's head a lane holds: heads of up to 128 values
constexpr int kScoreWarps = 8;       // a work-group of the score kernel
constexpr int kScoreKeys = 4;        // the keys a sub-group of it takes at once
constexpr int kValueKeys = 8;        // the same for the value kernel: a lane has a weight of the sub-group's each
constexpr size_t kValueShared = size_t(48) << 10;   // CUDA's shared memory a block has without asking: the parts' layout
constexpr int kAttnThreads = 1024;   // a work-group of the softmax kernel
constexpr int kScoreLanes = 32 / kScoreKeys;     // a key's lanes
constexpr int kScoreShares = 32 / kScoreLanes;   // a lane's shares of a score
constexpr int kScoreSteps = 8;                   // the most steps of kScoreKeys keys a sub-group takes
constexpr int kScoreLocal = kMaxPer * 128 + kMaxPer * 32 + kMaxPer;   // qs, rs, sinks
static_assert(kMaxPer * kValueKeys <= 32, "a sub-group's weights are a lane each");
static_assert(kScoreShares == 4, "a lane adds the butterfly's first two rounds itself");

inline void lane_halves(const uint16_t* head, int lane, int n, float* out) {
    const uint16_t* p = head + lane * n;
#pragma unroll
    for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? half_to_float(p[c]) : 0.0f;
}

inline long long pos_of(const InkAttn& a, int t) { return a.at ? a.at[2 * t] : a.pos + t; }
inline long long lo_of(const InkAttn& a, long long p) {
    return a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
}

// ink_score_kernel: the scores of a token's heads on one key head (group x) against a block of keys (group y).  A
// key's score is the sum of 32 shares (share j the bias's product for relative value j plus the dot of the query's
// values LH * j .. LH * j + LH - 1 with the key's), added as a butterfly over 32 lanes adds them; a lane takes the
// four shares of one key that sum first, so a sub-group makes four keys' scores at once.
template <int LH> void score_launch(const InkAttn& a, int m, int t0, int nk_max, int steps, void* stream) {
    const int keys = kScoreWarps * kScoreKeys * steps;
    with_local(stream, grid(m * a.n_kv, (nk_max + keys - 1) / keys, 1, kScoreWarps * 32), kScoreLocal,
               [=](sycl::nd_item<3> it, float* lm) {
        const Cu cu{it};
        float* qs = lm;
        float* rs = qs + kMaxPer * 128;
        float* sinks = rs + kMaxPer * 32;
        const int per = a.n_head / a.n_kv;
        const int tt = cu.bx() / a.n_kv, g = cu.bx() % a.n_kv, t = t0 + tt;
        const int tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
        const int sub = lane % kScoreLanes, mine = lane / kScoreLanes;
        const long long p = pos_of(a, t);
        const long long lo = lo_of(a, p);
        const int nk = (int) (p - lo + 1);
        const int jb = cu.by() * kScoreWarps * kScoreKeys * steps;
        if (jb >= nk) return;   // (the whole work-group)
        const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;
        for (int i = tid; i < per * a.dim; i += cu.dx()) qs[i] = a.q[head0 * a.dim + i] * a.scale;
        for (int i = tid; i < per * a.n_rel; i += cu.dx()) rs[i] = a.r[head0 * a.n_rel + i];
        if (tid < per) sinks[tid] = a.sink[head0 + tid];
        sync_block(it);
        float rr[kMaxPer][kScoreShares];
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
            for (int k = 0; k < kScoreShares; ++k) {
                const int vl = sub + kScoreLanes * k;
                rr[hp][k] = hp < per && vl < a.n_rel ? rs[hp * a.n_rel + vl] : 0.0f;
            }
        float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
        int j = jb + warp * kScoreKeys + mine;
        long long row = a.ring > 0 ? (lo + j) % a.ring : lo + j;
        for (int st = 0; st < steps; ++st) {
            const int jw = j - mine;   // the step's first key
            if (jw >= nk) break;       // (a whole sub-group)
            const bool here = j < nk;
            const long long dist = p - (lo + j);
            const bool far = p - (lo + jw + kScoreKeys - 1) >= a.extent;   // (the whole sub-group)
            float kx[kScoreShares][kLaneHalves], rb[kScoreShares];
#pragma unroll
            for (int k = 0; k < kScoreShares; ++k) {
                const int vl = sub + kScoreLanes * k;
                if (here) {
                    lane_halves(a.keys + (size_t(row) * a.n_kv + g) * a.dim, vl, LH, kx[k]);
                } else {
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) kx[k][c] = 0.0f;
                }
                rb[k] = !far && here && vl < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + vl] : 0.0f;
            }
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    float sh[kScoreShares];
#pragma unroll
                    for (int k = 0; k < kScoreShares; ++k) {
                        const int vl = sub + kScoreLanes * k;
                        float qv[kLaneHalves];
#pragma unroll
                        for (int c = 0; c < kLaneHalves; ++c) qv[c] = c < LH ? qs[hp * a.dim + vl * LH + c] : 0.0f;
                        // CUDA's order: q0 k0, the bias's product added by an fma, then the others by fmas in order
                        float d = sycl::fma(rb[k], rr[hp][k], qv[0] * kx[k][0]);
#pragma unroll
                        for (int c = 1; c < kLaneHalves; ++c) d = sycl::fma(qv[c], kx[k][c], d);
                        sh[k] = d;
                    }
                    float v = (sh[0] + sh[2]) + (sh[1] + sh[3]);
#pragma unroll
                    for (int o = kScoreLanes / 2; o > 0; o >>= 1) v += shfl_xor(v, o);
                    if (sub == 0 && here) s[size_t(hp) * nk_max + j] = v - sinks[hp];
                }
            }
            j += kScoreWarps * kScoreKeys;
            row += kScoreWarps * kScoreKeys;
            if (a.ring > 0)
                while (row >= a.ring) row -= a.ring;
        }
    });
}

// ink_score_rows_kernel (score_block()): ink_attend_rows()'s tokens, each over its own keys; a sub-group has
// kScoreKeys keys one after the other, its lanes reading a key side by side and summing across the sub-group
void score_rows_launch(const InkAttn& a, const InkAttnRows& c, int m, int t0, int nk_max, void* stream) {
    const int score_blocks = (nk_max + kScoreWarps * kScoreKeys - 1) / (kScoreWarps * kScoreKeys);
    with_local(stream, grid(m * a.n_kv, score_blocks, 1, kScoreWarps * 32), kScoreLocal,
               [=](sycl::nd_item<3> it, float* lm) {
        const Cu cu{it};
        float* qs = lm;
        float* rs = qs + kMaxPer * 128;
        float* sinks = rs + kMaxPer * 32;
        const int per = a.n_head / a.n_kv, lh = a.dim / 32;
        const int tt = cu.bx() / a.n_kv, g = cu.bx() % a.n_kv, t = t0 + tt;
        const uint16_t* keys = pick(c.keys, t);
        const int tid = cu.tx(), lane = tid & 31, warp = tid >> 5;
        const long long p = pos_of(a, t);
        const long long lo = lo_of(a, p);
        const int nk = (int) (p - lo + 1);
        if (cu.by() * kScoreWarps * kScoreKeys >= nk) return;   // (the whole work-group)
        const size_t head0 = size_t(t) * a.n_head + size_t(g) * per;
        for (int i = tid; i < per * a.dim; i += cu.dx()) qs[i] = a.q[head0 * a.dim + i] * a.scale;
        for (int i = tid; i < per * a.n_rel; i += cu.dx()) rs[i] = a.r[head0 * a.n_rel + i];
        if (tid < per) sinks[tid] = a.sink[head0 + tid];
        sync_block(it);
        const int j0 = (cu.by() * kScoreWarps + warp) * kScoreKeys, j1 = j0 + kScoreKeys < nk ? j0 + kScoreKeys : nk;
        if (j0 >= nk) return;   // (a whole sub-group; no barrier follows)
        float qv[kMaxPer][kLaneHalves], r[kMaxPer];
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp) {
#pragma unroll
            for (int cc = 0; cc < kLaneHalves; ++cc)
                qv[hp][cc] = hp < per && cc < lh ? qs[hp * a.dim + lane * lh + cc] : 0.0f;
            r[hp] = hp < per && lane < a.n_rel ? rs[hp * a.n_rel + lane] : 0.0f;
        }
        float* s = a.score + (size_t(tt) * a.n_head + size_t(g) * per) * nk_max;
        float k[kScoreKeys][kLaneHalves], rb[kScoreKeys];
        long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
#pragma unroll
        for (int u = 0; u < kScoreKeys; ++u) {
            if (j0 + u < j1) {
                lane_halves(keys + (size_t(row) * a.n_kv + g) * a.dim, lane, lh, k[u]);
                const long long dist = p - (lo + j0 + u);
                rb[u] = lane < a.n_rel && dist < a.extent ? a.rel_bias[size_t(dist) * a.n_rel + lane] : 0.0f;
                if (++row == a.ring) row = 0;
            }
        }
#pragma unroll
        for (int u = 0; u < kScoreKeys; ++u) {
            if (j0 + u < j1) {
#pragma unroll
                for (int hp = 0; hp < kMaxPer; ++hp) {
                    if (hp < per) {
                        float d = rb[u] * r[hp];
#pragma unroll
                        for (int cc = 0; cc < kLaneHalves; ++cc) d += qv[hp][cc] * k[u][cc];
                        d = warp_sum(d);
                        if (lane == 0) s[size_t(hp) * nk_max + j0 + u] = d - sinks[hp];
                    }
                }
            }
        }
    });
}

// ink_softmax_kernel: a token's head a work-group, the scores' softmax with its extra term of score 0.  The scores
// become the weights' numerators, and norm gets what they are divided by.
void softmax_launch(const InkAttn& a, int m, int t0, int nk_max, float* norm, void* stream) {
    with_local(stream, grid(m * a.n_head, 1, 1, kAttnThreads), kAttnThreads / WARP, [=](sycl::nd_item<3> it, float* part) {
        const Cu cu{it};
        const int tt = cu.bx() / a.n_head, h = cu.bx() % a.n_head, t = t0 + tt, tid = cu.tx();
        const long long p = pos_of(a, t);
        const long long lo = lo_of(a, p);
        const int nk = (int) (p - lo + 1);
        float* s = a.score + (size_t(tt) * a.n_head + h) * nk_max;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = tid; j < nk; j += cu.dx()) mx = sycl::fmax(mx, s[j]);
        mx = sycl::fmax(block_max(mx, part, it, cu.dx()), 0.0f);
        float sum = 0.0f;
        for (int j = tid; j < nk; j += cu.dx()) {
            s[j] = sycl::exp(s[j] - mx);
            sum += s[j];
        }
        sum = block_sum(sum, part, it, cu.dx());
        if (tid == 0) norm[cu.bx()] = sum + sycl::exp(-mx);
    });
}

// The value kernel's work-groups: as many sub-groups as have their sums in CUDA's 48 KiB of a block's shared memory.
int value_warps(int n_head, int n_kv, int dim) {
    return (int) std::min<size_t>(32, kValueShared / ((size_t) (n_head / n_kv) * dim * sizeof(float)));
}

// ink_value_kernel (value_block()): the values' sums under the weights for a token's heads on one key head (group
// x), a block of keys (group y), into parts.  A sub-group has kValueKeys values one at a time, read as the score
// kernel reads a key; a lane holds one of the sub-group's weights.  The sub-groups' sums are added in their order.
// A hardware sub-group does vv of those sub-groups one after the other, each with its own sums in its own place, so
// the sums and their order are the same and a work-group has vv times fewer threads.
template <int vv>
void value_launch_v(const InkAttn& a, const InkAttnRows* rows, int m, int t0, int nk_max, float* parts, int n_parts,
                    void* stream) {
    const int warps = value_warps(a.n_head, a.n_kv, a.dim), group = a.n_head / a.n_kv;
    InkAttnRows c{};
    const bool by_row = rows != nullptr;
    if (by_row) c = *rows;
    with_local(stream, grid(m * a.n_kv, n_parts, 1, warps / vv * 32), (size_t) warps * group * a.dim,
               [=](sycl::nd_item<3> it, float* sums) {
        const Cu cu{it};
        const int per = a.n_head / a.n_kv, lh = a.dim / 32;
        const int tt = cu.bx() / a.n_kv, g = cu.bx() % a.n_kv, t = t0 + tt;
        const uint16_t* vals = by_row ? pick(c.vals, t) : a.vals;
        const int tid = cu.tx(), lane = tid & 31, nw = warps;
        const long long p = pos_of(a, t);
        const long long lo = lo_of(a, p);
        const int nk = (int) (p - lo + 1);
        const size_t head0 = size_t(tt) * a.n_head + size_t(g) * per;
#pragma unroll
        for (int vw = 0; vw < vv; ++vw) {
            const int warp = (tid >> 5) * vv + vw;
            const int j0 = (cu.by() * nw + warp) * kValueKeys, j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
            const float* s = a.score + head0 * nk_max;
            const int mine = j0 + lane % kValueKeys;   // the key of this lane's weight, for head lane / kValueKeys
            const float weight =
                lane < per * kValueKeys && mine < nk ? s[size_t(lane / kValueKeys) * nk_max + mine] : 0.0f;
            float acc[kMaxPer][kLaneHalves];
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
                for (int cc = 0; cc < kLaneHalves; ++cc) acc[hp][cc] = 0.0f;
            long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
            float v[kValueKeys][kLaneHalves];
#pragma unroll
            for (int u = 0; u < kValueKeys; ++u) {
                if (j0 + u < j1) {
                    lane_halves(vals + (size_t(row) * a.n_kv + g) * a.dim, lane, lh, v[u]);
                    if (++row == a.ring) row = 0;
                }
            }
#pragma unroll
            for (int u = 0; u < kValueKeys; ++u) {
                // the shuffle is the whole sub-group's: j0 + u < j1 is the same for all its lanes
                if (j0 + u < j1) {
#pragma unroll
                    for (int hp = 0; hp < kMaxPer; ++hp) {
                        if (hp < per) {
                            const float w = shfl(weight, hp * kValueKeys + u);
#pragma unroll
                            for (int cc = 0; cc < kLaneHalves; ++cc) acc[hp][cc] += w * v[u][cc];
                        }
                    }
                }
            }
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
                for (int cc = 0; cc < kLaneHalves; ++cc)
                    if (hp < per && cc < lh) sums[(size_t(warp) * per + hp) * a.dim + lane * lh + cc] = acc[hp][cc];
        }
        sync_block(it);
        for (int e = tid; e < per * a.dim; e += cu.dx()) {   // value e % dim of head e / dim
            float total = 0.0f;
            for (int w = 0; w < nw; ++w) total += sums[size_t(w) * per * a.dim + e];
            parts[((head0 + e / a.dim) * n_parts + cu.by()) * a.dim + e % a.dim] = total;
        }
    });
}

// Two of the kernel's sub-groups a hardware sub-group: on an Arc B390 (UD-Q2_K_XL, 4096 tokens, a token's 48
// attentions) the value kernel took 2.27 -> 1.92 ms a token (1,024 keys 33.1 -> 27.3 us, 4,100 keys 110 -> 95); four
// and eight were slower.
void value_launch(const InkAttn& a, const InkAttnRows* rows, int m, int t0, int nk_max, float* parts, int n_parts,
                  void* stream) {
    if (value_warps(a.n_head, a.n_kv, a.dim) % 2 == 0)
        value_launch_v<2>(a, rows, m, t0, nk_max, parts, n_parts, stream);
    else value_launch_v<1>(a, rows, m, t0, nk_max, parts, n_parts, stream);
}

// ink_join_kernel (join_block()): a token's head a work-group, its first `mine` parts added in their order, over
// its softmax's norm, then the gate and with q8 the row quantized
void join_launch(const InkAttn& a, const InkAttnRows* rows, int m, int t0, const float* parts, int n_parts,
                 const float* norm, void* stream) {
    InkAttnRows c{};
    const bool by_row = rows != nullptr;
    if (by_row) c = *rows;
    q(stream).parallel_for(grid(m * a.n_head, 1, 1, 128), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int tt = cu.bx() / a.n_head, h = cu.bx() % a.n_head, t = t0 + tt;
        const int mine = by_row ? pick(c.parts, t) : n_parts;
        const float inv = 1.0f / norm[cu.bx()];
        const float* pt = parts + size_t(cu.bx()) * n_parts * a.dim;
        for (int i = cu.tx(); i < a.dim; i += cu.dx()) {
            float total = 0.0f;
            for (int k = 0; k < mine; ++k) total += pt[size_t(k) * a.dim + i];
            const size_t at = (size_t(t) * a.n_head + h) * a.dim + i;
            float v = total * inv;
            if (a.gate) v *= 1.0f / (1.0f + sycl::exp(-a.gate[at]));   // ink_mul_sigmoid_kernel's
            a.out[at] = v;
            if (a.q8) q8_put((QB*) a.q8, (int) at, v);   // one token's row, for the output product
        }
    });
}

// ink_score_kernel's steps for `rows` work-groups of up to nk_max keys: kScoreSteps when that still gives each Xe
// core kScoreFill work-groups, else the most that do, down to 1.  A key's score is the same bits in every shape.
// STRATA_INK_SCORE_STEPS=1, 2, 4 or 8 sets it, as on CUDA.
constexpr int kScoreFill = 2;
int score_steps(int rows, int nk_max, void* stream) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_INK_SCORE_STEPS");
        const int n = v ? std::atoi(v) : 0;
        return n == 1 || n == 2 || n == 4 || n == 8 ? n : 0;
    }();
    if (forced) return forced;
    static const int cores = [stream] {   // the Xe cores: 8 vector engines each
        const auto dev = strata::gpu::sycl_queue(stream).get_device();
        return std::max(1, (int) dev.get_info<sycl::info::device::max_compute_units>() / 8);
    }();
    int steps = kScoreSteps;
    for (; steps > 1; steps /= 2) {
        const long long keys = (long long) kScoreWarps * kScoreKeys * steps;
        if ((long long) rows * ((nk_max + keys - 1) / keys) >= (long long) kScoreFill * cores) break;
    }
    return steps;
}

// ink_attend(), or with rows ink_attend_rows()'s tokens over their own caches
void attend(const InkAttn& a, const InkAttnRows* rows, void* stream) {
    if (a.rows <= 0) return;
    if (a.n_kv < 1 || a.n_head % a.n_kv != 0 || a.n_head / a.n_kv > kMaxPer || (a.dim != 64 && a.dim != 128) ||
        a.n_rel < 1 || a.n_rel > 32)
        throw std::invalid_argument("ink_attend: heads of 64 or 128 values, up to 4 on a key head, up to 32 relative "
                                    "values");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache("ink_attend");
    const int64_t last = a.at ? a.room : a.pos + a.rows;
    if (a.at && a.room < 1) throw std::invalid_argument("ink_attend: positions on the card need the rows to size for");
    const int nk_max = (int) (a.window > 0 ? std::min<int64_t>(a.window, last) : last);
    const int n_parts = ink_attend_parts(a.n_head, a.n_kv, a.dim, a.window, last);
    const size_t per = ink_attend_floats(a.n_head, a.n_kv, a.dim, nk_max);
    if (a.score_n < per) throw std::logic_error("ink_attend: the scores of one token do not fit the scratch");
    const int chunk = (int) std::min<size_t>(a.score_n / per, (size_t) a.rows);
    float* norm = a.score + (size_t) chunk * a.n_head * nk_max;
    float* parts = norm + (size_t) chunk * a.n_head;
    for (int t0 = 0; t0 < a.rows; t0 += chunk) {
        const int m = std::min(chunk, a.rows - t0);
        if (rows) {
            score_rows_launch(a, *rows, m, t0, nk_max, stream);
        } else {
            const int steps = score_steps(m * a.n_kv, nk_max, stream);
            if (a.dim == 128) score_launch<4>(a, m, t0, nk_max, steps, stream);
            else score_launch<2>(a, m, t0, nk_max, steps, stream);
        }
        softmax_launch(a, m, t0, nk_max, norm, stream);
        value_launch(a, rows, m, t0, nk_max, parts, n_parts, stream);
        join_launch(a, rows, m, t0, parts, n_parts, norm, stream);
    }
}

}  // namespace

// ---- the Q/K/V step

void ink_qkv(const InkQkv& a, void* stream) {
    qkv_check(a, "ink_qkv");
    const float kn = conv_norm(a.kdyn, a.taps), vn = conv_norm(a.vdyn, a.taps);
    with_local(stream, grid(2 * a.n_head + 2 * a.n_kv, 1, 1, kQkvThreads), kQkvThreads / WARP,
               [=](sycl::nd_item<3> it, float* part) { qkv_block(a, (int) it.get_group(2), kn, vn, part, it); });
}

void ink_qkv_rows(const InkQkv& a, const InkQkvRows& r, int rows, void* stream) {
    qkv_check(a, "ink_qkv_rows");
    if (rows < 1 || rows > kInkRows || !a.at)
        throw std::invalid_argument("ink_qkv_rows: 1 to kInkRows tokens, positions on the card");
    const float kn = conv_norm(a.kdyn, a.taps), vn = conv_norm(a.vdyn, a.taps);
    // the rows' states and caches go with the launch's arguments (1 KiB of pointers), as CUDA passes them
    const InkQkvRows rr = r;
    with_local(stream, grid(2 * a.n_head + 2 * a.n_kv, rows, 1, kQkvThreads), kQkvThreads / WARP,
               [=](sycl::nd_item<3> it, float* part) {
        const int t = (int) it.get_group(1);
        InkQkv b = a;
        const size_t kv = size_t(b.n_kv) * b.dim, dyn = size_t(b.taps) * b.n_kv;
        b.q += size_t(t) * b.n_head * b.dim;
        b.r += size_t(t) * b.n_head * b.n_rel;
        b.kraw += t * kv;
        b.vraw += t * kv;
        if (b.kdyn) b.kdyn += t * dyn;
        if (b.vdyn) b.vdyn += t * dyn;
        b.k += t * kv;
        b.v += t * kv;
        b.kstate = pick(rr.kstate, t);
        b.vstate = pick(rr.vstate, t);
        b.keys = pick(rr.keys, t);
        b.vals = pick(rr.vals, t);
        b.at += 2 * t;
        qkv_block(b, (int) it.get_group(2), kn, vn, part, it);
    });
}

void ink_qkv_win(const InkQkv& a, int rows, float* ksnap, float* vsnap, size_t snap_stride, unsigned snap_bits,
                 void* stream) {
    if (a.dim > 128 || a.n_rel > 128 || a.taps < 2 || a.taps > 8 || a.n_kv < 1 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_qkv_win: heads of up to 128 values, 2 to 8 taps, 1 to 8 rows");
    if (a.kv8 || a.kvq8 || a.kvq4) no_cache("ink_qkv_win");
    const float kn = conv_norm(a.kdyn, a.taps), vn = conv_norm(a.vdyn, a.taps);
    with_local(stream, grid(2 * rows * a.n_head + 2 * a.n_kv, 1, 1, kQkvThreads), kQkvThreads / WARP,
               [=](sycl::nd_item<3> it, float* part) {
        int b = (int) it.get_group(2);
        if (b < rows * a.n_head) {
            const int row = b / a.n_head, head = b % a.n_head;
            const long long p = a.at ? a.at[2 * row] : (long long) a.pos + row;
            clip_head(a.q + (size_t(row) * a.n_head + head) * a.dim,
                      a.q_scale ? a.q_scale + size_t(head) * a.dim : nullptr, a.qk_thr, a.dim, a.alpha, a.floor, p,
                      part, it);
            return;
        }
        b -= rows * a.n_head;
        if (b < 2 * a.n_kv) {
            const bool is_v = b >= a.n_kv;
            const int h = is_v ? b - a.n_kv : b, channels = a.n_kv * a.dim, i = (int) it.get_local_linear_id();
            const float* x = is_v ? a.vraw : a.kraw;
            float* state = is_v ? a.vstate : a.kstate;
            const float* cw = is_v ? a.vw : a.kw;
            const float* dyn = is_v ? a.vdyn : a.kdyn;
            float* out = is_v ? a.v : a.k;
            const float cnorm = is_v ? vn : kn;
            uint16_t* cache = is_v ? a.vals : a.keys;
            for (int t = 0; t < rows; ++t) {
                if (i < a.dim) {
                    const int c = h * a.dim + i;
                    out[size_t(t) * channels + c] = conv_value(x, state, cw, dyn, channels, a.n_kv, a.taps, t, c, cnorm);
                }
                sync_block(it);
                float* head = out + (size_t(t) * a.n_kv + h) * a.dim;
                const long long pt = a.at ? a.at[2 * t] : (long long) a.pos + t;
                if (is_v) rms_head(head, a.dim, a.eps, part, it);
                else clip_head(head, nullptr, a.qk_thr, a.dim, 0.0f, 1.0f, pt, part, it);
                long long cell = (a.at ? a.at[0] : (long long) a.pos) + t;
                if (a.ring > 0) cell %= a.ring;
                if (i < a.dim) cache[size_t(cell) * channels + size_t(h) * a.dim + i] = float_to_half(head[i]);
                sync_block(it);
            }
            if (i < a.dim) {
                const int c = h * a.dim + i;
                float* snap = is_v ? vsnap : ksnap;
                if (snap && snap_bits) {
                    int k = 0;
                    for (unsigned sb = snap_bits; sb; sb &= sb - 1, ++k)
                        conv_state_into(x, state, snap + size_t(k) * snap_stride, channels, a.taps, first_bit(sb), c);
                }
                conv_state_at(x, state, channels, a.taps, rows, c);
            }
            return;
        }
        b -= 2 * a.n_kv;
        const int row = b / a.n_head, head = b % a.n_head;
        const long long p = a.at ? a.at[2 * row] : (long long) a.pos + row;
        clip_head(a.r + (size_t(row) * a.n_head + head) * a.n_rel,
                  a.r_scale ? a.r_scale + size_t(head) * a.n_rel : nullptr, a.rel_thr, a.n_rel, a.alpha, a.floor, p,
                  part, it);
    });
}

// ---- clips, head norms, the ring store

void ink_clip(float* x, const float* scale, float thr, int dim, int heads, int rows, int64_t pos, float alpha,
              float floor, void* stream, const long long* at) {
    if (rows <= 0) return;
    const long long p0 = (long long) pos;
    with_local(stream, grid(rows * heads, 1, 1, 128), 128 / WARP, [=](sycl::nd_item<3> it, float* part) {
        const int b = (int) it.get_group(2), row = b / heads, head = b % heads;
        clip_head(x + (size_t(row) * heads + head) * dim, scale ? scale + size_t(head) * dim : nullptr, thr, dim, alpha,
                  floor, at ? at[2 * row] : p0 + row, part, it);
    });
}

// ink_clips: a sub-group of 32 an item (a row's head of Q, K, V or R), 4 items a work-group, no barrier.  A lane
// holds the item's values lane + 32 k, the values work-item lane + 32 k of clip_head()'s and rms_head()'s 128 held, and
// their sum is block_sum()'s: each k's warp_sum(), then 0 + w0 + w1 + w2 + w3 in that order, so the same bits.
constexpr int kClipItems = 4;
constexpr int kClipHeld = 4;   // values a lane: heads of up to 128
void ink_clips(const InkClips& c, void* stream) {
    if (c.rows <= 0) return;
    if (c.kv8 || c.kvq8 || c.kvq4) no_cache("ink_clips");
    const int n = c.rows * (c.heads[0] + c.heads[1] + c.heads[2] + c.heads[3]);
    if (n <= 0) return;
    for (int j = 0; j < 4; ++j)
        if (c.heads[j] > 0 && c.dim[j] > kClipHeld * WARP) throw std::invalid_argument("ink_clips: heads of up to 128");
    q(stream).parallel_for(grid(groups(n, kClipItems), 1, 1, kClipItems * WARP), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int lane = (int) (it.get_local_id(2) & (WARP - 1));
        int b = (int) it.get_group(2) * kClipItems + (int) (it.get_local_id(2) / WARP), j = 0;
        if (b >= n) return;   // (a whole sub-group)
        while (j < 3 && b >= c.rows * pick(c.heads, j)) b -= c.rows * pick(c.heads, j++);
        const int heads = pick(c.heads, j), dim = pick(c.dim, j);
        const int row = b / heads, head = b % heads;
        float* v = pick(c.x, j) + (size_t(row) * heads + head) * dim;
        float x[kClipHeld];
        float w[kClipHeld];
        if (pick(c.rms, j)) {   // rms_head()
#pragma unroll
            for (int k = 0; k < kClipHeld; ++k) {
                const int i = lane + k * WARP;
                x[k] = i < dim ? v[i] : 0.0f;
                w[k] = warp_sum(i < dim ? 0.0f + x[k] * x[k] : 0.0f);
            }
            const float tot = (((0.0f + w[0]) + w[1]) + w[2]) + w[3];
            const float f = 1.0f / sycl::sqrt(tot / (float) dim + c.eps);
#pragma unroll
            for (int k = 0; k < kClipHeld; ++k) x[k] *= f;
        } else {   // clip_head()
            const float* sc = pick(c.scale, j) ? pick(c.scale, j) + size_t(head) * dim : nullptr;
#pragma unroll
            for (int k = 0; k < kClipHeld; ++k) {
                const int i = lane + k * WARP;
                x[k] = i < dim ? (sc ? v[i] * sc[i] : v[i]) : 0.0f;
                w[k] = warp_sum(i < dim ? 0.0f + x[k] * x[k] : 0.0f);
            }
            const float tot = (((0.0f + w[0]) + w[1]) + w[2]) + w[3];
            float f = sycl::fmin(pick(c.thr, j) / (sycl::sqrt(tot) + 1e-6f), 1.0f);
            const float alpha = pick(c.alpha, j);
            const long long p = c.at ? c.at[2 * row] : c.pos + row;
            if (alpha > 0.0f) f *= 1.0f + alpha * sycl::log(sycl::fmax(1.0f, (float) (p + 1) / pick(c.floor, j)));
#pragma unroll
            for (int k = 0; k < kClipHeld; ++k) x[k] *= f;
        }
#pragma unroll
        for (int k = 0; k < kClipHeld; ++k) {
            const int i = lane + k * WARP;
            if (i < dim) v[i] = x[k];
        }
        uint16_t* cache = pick(c.cache, j);
        if (!cache) return;
        long long cell = (c.at ? c.at[0] : c.pos) + row;
        if (c.ring > 0) cell %= c.ring;
        uint16_t* to = cache + (size_t) cell * heads * dim + (size_t) head * dim;
#pragma unroll
        for (int k = 0; k < kClipHeld; ++k) {
            const int i = lane + k * WARP;
            if (i < dim) to[i] = float_to_half(x[k]);
        }
    });
}

void ink_head_rms(float* x, int dim, int heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    with_local(stream, grid(rows * heads, 1, 1, 128), 128 / WARP, [=](sycl::nd_item<3> it, float* part) {
        rms_head(x + size_t(it.get_group(2)) * dim, dim, eps, part, it);
    });
}

void ink_store_ring(const float* x, uint16_t* cache, int n, int64_t pos, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * n;
    const long long p0 = (long long) pos;
    q(stream).parallel_for(grid(groups(total, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t idx = it.get_global_id(2);
        if (idx >= total) return;
        const long long t = (long long) (idx / n);
        cache[size_t((p0 + t) % ring) * n + idx % n] = float_to_half(x[idx]);
    });
}

// ---- the attention

size_t ink_attend_floats(int n_head, int n_kv, int dim, int64_t keys) {
    // a head's scores, its softmax's norm, and its values' sums a work-group of the value kernel
    const int64_t block = (int64_t) value_warps(n_head, n_kv, dim) * kValueKeys;
    return (size_t) n_head * ((size_t) keys + 1 + (size_t) ((keys + block - 1) / block) * dim);
}

int ink_attend_parts(int n_head, int n_kv, int dim, int window, int64_t last) {
    const int nk_max = (int) (window > 0 ? std::min<int64_t>(window, last) : last);
    const int warps = value_warps(n_head, n_kv, dim);
    return (nk_max + warps * kValueKeys - 1) / (warps * kValueKeys);
}

void ink_attend(const InkAttn& a, void* stream) { attend(a, nullptr, stream); }

void ink_attend_rows(const InkAttn& a, const InkAttnRows& c, void* stream) {
    if (a.rows > kInkRows || !a.at || a.q8)
        throw std::invalid_argument("ink_attend_rows: 1 to kInkRows tokens, positions on the card, no q8");
    for (int t = 0; t < a.rows; ++t)
        if (c.parts[t] < 1 || c.parts[t] > ink_attend_parts(a.n_head, a.n_kv, a.dim, a.window, a.room))
            throw std::invalid_argument("ink_attend_rows: a token's parts are more than the launch's");
    attend(a, &c, stream);
}

// A prompt batch: the flash kernel below, or the token kernels over all its rows (attend_batch() on SYCL has no
// learned position bias, so the host's other path for a batch would stop).  False only for the caches the host then
// refuses by name.
namespace {

// ---- a prompt's attention, one pass over the keys (flash_launch) ----
//
// A work-group takes one key head and kFlashRows query rows; its kFlashSg sub-groups of 16 take two rows each, with
// every query head on that key head (PER), so a tile of kFlashKeys keys and values in local memory serves 16 rows x
// PER heads.  Scores: lane j of a sub-group takes key j (and j + 16) against the sub-group's 2 x PER queries; the
// softmax is an online one, started from the extra term of score 0 (max 0, sum 1); values: a lane holds 8 of the 128
// values of each of its 2 x PER outputs.  All in floats.  The same scores, weights and output as attend()'s kernels up
// to the order of the sums (each key's score is q.k then + bias.r, then - sink).
constexpr int kFlashRows = 16;
constexpr int kFlashSg = 8;
constexpr int kFlashKeys = 32;
constexpr int kFlashKStride = 136;   // halves a key row in local memory: 128 and 8 more, against bank conflicts
constexpr int kFlashRel = 16;        // the relative values it takes (Inkling 2 Mini: 16)

inline void halves8(const sycl::half* p, float* out) {
    const sycl::vec<sycl::half, 8> v = *reinterpret_cast<const sycl::vec<sycl::half, 8>*>(p);
#pragma unroll
    for (int c = 0; c < 8; ++c) out[c] = (float) v[c];
}

template <int PER> void flash_launch(const InkAttn& a, void* stream) {
    constexpr int D = 128, RS = kFlashRows / kFlashSg;   // RS rows a sub-group
    const int blocks = (a.rows + kFlashRows - 1) / kFlashRows;
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> ks(sycl::range<1>(kFlashKeys * kFlashKStride), h);
        sycl::local_accessor<sycl::half, 1> vs(sycl::range<1>(kFlashKeys * D), h);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kFlashRows * PER * D), h);
        sycl::local_accessor<float, 1> rs(sycl::range<1>(kFlashRows * PER * kFlashRel), h);
        h.parallel_for(grid(a.n_kv, blocks, 1, kFlashSg * 16), grf256_sg16<sycl::nd_item<3>>([=](sycl::nd_item<3> it) {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(2), blk = (int) it.get_group(1), tid = (int) it.get_local_id(2);
            const int sgi = tid >> 4, lane = tid & 15;
            const int t0 = blk * kFlashRows, nrows = sycl::min(kFlashRows, a.rows - t0);
            sycl::half* K = ks.get_multi_ptr<sycl::access::decorated::no>().get();
            sycl::half* Vv = vs.get_multi_ptr<sycl::access::decorated::no>().get();
            float* Q = qs.get_multi_ptr<sycl::access::decorated::no>().get();
            float* R = rs.get_multi_ptr<sycl::access::decorated::no>().get();
            for (int i = tid; i < kFlashRows * PER * D; i += kFlashSg * 16) {
                const int rr = i / (PER * D), hp = (i / D) % PER, d = i % D;
                Q[i] = rr < nrows ? a.q[(size_t(t0 + rr) * a.n_head + size_t(g) * PER + hp) * D + d] * a.scale : 0.0f;
            }
            for (int i = tid; i < kFlashRows * PER * kFlashRel; i += kFlashSg * 16) {
                const int rr = i / (PER * kFlashRel), hp = (i / kFlashRel) % PER, k = i % kFlashRel;
                R[i] = rr < nrows && k < a.n_rel ? a.r[(size_t(t0 + rr) * a.n_head + size_t(g) * PER + hp) * a.n_rel + k]
                                                  : 0.0f;
            }
            long long p[RS], lo[RS];
            bool valid[RS];
            float sk[RS][PER], m[RS][PER], l[RS][PER], acc[RS][PER][8];
#pragma unroll
            for (int r = 0; r < RS; ++r) {
                const int row = sgi * RS + r;
                valid[r] = row < nrows;
                p[r] = a.pos + t0 + row;
                lo[r] = lo_of(a, p[r]);
#pragma unroll
                for (int hp = 0; hp < PER; ++hp) {
                    sk[r][hp] = valid[r] ? a.sink[size_t(t0 + row) * a.n_head + size_t(g) * PER + hp] : 0.0f;
                    m[r][hp] = 0.0f;   // the extra term: score 0, weight exp(0 - m)
                    l[r][hp] = 1.0f;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[r][hp][c] = 0.0f;
                }
            }
            const long long kfirst = lo_of(a, a.pos + t0), klast = a.pos + t0 + nrows - 1;
            const float ninf = -std::numeric_limits<float>::infinity();
            for (long long kb = kfirst; kb <= klast; kb += kFlashKeys) {
                sync_block(it);
                {   // the tile: a work-item a quarter of a key's and a value's row
                    const int key = tid >> 2, part = tid & 3;
                    const long long kp = kb + key;
                    sycl::vec<uint32_t, 4>* kd = reinterpret_cast<sycl::vec<uint32_t, 4>*>(K + key * kFlashKStride + part * 32);
                    sycl::vec<uint32_t, 4>* vd = reinterpret_cast<sycl::vec<uint32_t, 4>*>(Vv + key * D + part * 32);
                    if (kp <= klast) {
                        const long long slot = a.ring > 0 ? kp % a.ring : kp;
                        const size_t at = (size_t(slot) * a.n_kv + g) * D + part * 32;
                        const sycl::vec<uint32_t, 4>* kg = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a.keys + at);
                        const sycl::vec<uint32_t, 4>* vg = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a.vals + at);
#pragma unroll
                        for (int c = 0; c < 4; ++c) kd[c] = kg[c], vd[c] = vg[c];
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; ++c) kd[c] = sycl::vec<uint32_t, 4>(0u), vd[c] = sycl::vec<uint32_t, 4>(0u);
                    }
                }
                sync_block(it);
                bool any = false;
#pragma unroll
                for (int r = 0; r < RS; ++r) any = any || (valid[r] && kb <= p[r] && kb + kFlashKeys - 1 >= lo[r]);
                if (!any) continue;   // (the whole sub-group: no barrier until the loop's top)
                float s[2][RS][PER];
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = lane + 16 * jj;
                    float sum[RS][PER];
#pragma unroll
                    for (int r = 0; r < RS; ++r)
#pragma unroll
                        for (int hp = 0; hp < PER; ++hp) sum[r][hp] = 0.0f;
                    for (int d = 0; d < D; d += 8) {
                        float k8[8];
                        halves8(K + j * kFlashKStride + d, k8);
#pragma unroll
                        for (int r = 0; r < RS; ++r)
#pragma unroll
                            for (int hp = 0; hp < PER; ++hp) {
                                const float* qv = Q + ((sgi * RS + r) * PER + hp) * D + d;
#pragma unroll
                                for (int c = 0; c < 8; ++c) sum[r][hp] = sycl::fma(qv[c], k8[c], sum[r][hp]);
                            }
                    }
                    const long long kp = kb + j;
#pragma unroll
                    for (int r = 0; r < RS; ++r) {
                        const bool inside = valid[r] && kp >= lo[r] && kp <= p[r];
                        const long long dist = p[r] - kp;
                        if (inside && dist < a.extent) {
                            const float* tb = a.rel_bias + size_t(dist) * a.n_rel;
                            for (int i = 0; i < a.n_rel; ++i) {
                                const float b = tb[i];
#pragma unroll
                                for (int hp = 0; hp < PER; ++hp)
                                    sum[r][hp] = sycl::fma(b, R[((sgi * RS + r) * PER + hp) * kFlashRel + i], sum[r][hp]);
                            }
                        }
#pragma unroll
                        for (int hp = 0; hp < PER; ++hp) s[jj][r][hp] = inside ? sum[r][hp] - sk[r][hp] : ninf;
                    }
                }
                // the online softmax, then the values
#pragma unroll
                for (int r = 0; r < RS; ++r)
#pragma unroll
                    for (int hp = 0; hp < PER; ++hp) {
                        const float mt = sycl::reduce_over_group(sg, sycl::fmax(s[0][r][hp], s[1][r][hp]),
                                                                 sycl::maximum<float>());
                        const float mn = sycl::fmax(m[r][hp], mt);
                        const float corr = sycl::exp(m[r][hp] - mn);
                        s[0][r][hp] = sycl::exp(s[0][r][hp] - mn);
                        s[1][r][hp] = sycl::exp(s[1][r][hp] - mn);
                        l[r][hp] = l[r][hp] * corr +
                                   sycl::reduce_over_group(sg, s[0][r][hp] + s[1][r][hp], sycl::plus<float>());
                        m[r][hp] = mn;
#pragma unroll
                        for (int c = 0; c < 8; ++c) acc[r][hp][c] *= corr;
                    }
#pragma unroll
                for (int jj = 0; jj < 2; ++jj)
                    for (int jl = 0; jl < 16; ++jl) {
                        float v8[8];
                        halves8(Vv + (jj * 16 + jl) * D + lane * 8, v8);
#pragma unroll
                        for (int r = 0; r < RS; ++r)
#pragma unroll
                            for (int hp = 0; hp < PER; ++hp) {
                                const float w = sycl::select_from_group(sg, s[jj][r][hp], jl);
#pragma unroll
                                for (int c = 0; c < 8; ++c) acc[r][hp][c] = sycl::fma(w, v8[c], acc[r][hp][c]);
                            }
                    }
            }
#pragma unroll
            for (int r = 0; r < RS; ++r) {
                if (!valid[r]) continue;
                const int row = sgi * RS + r;
#pragma unroll
                for (int hp = 0; hp < PER; ++hp) {
                    const float inv = 1.0f / l[r][hp];
                    const size_t at = (size_t(t0 + row) * a.n_head + size_t(g) * PER + hp) * D + lane * 8;
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float v = acc[r][hp][c] * inv;
                        if (a.gate) v *= 1.0f / (1.0f + sycl::exp(-a.gate[at + c]));   // ink_mul_sigmoid_kernel's
                        a.out[at + c] = v;
                    }
                }
            }
        }));
    });
}

// STRATA_INK_FLASH=0: a prompt's attention by attend()'s kernels, a token at a time, as before flash_launch()
bool flash_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_INK_FLASH");
        return !(v && v[0] == '0');
    }();
    return on;
}

}  // namespace

bool ink_attend_batch(const InkAttn& a, void* stream) {
    if (a.kv8 || a.kvq4) return false;   // inkling2.cpp: "FP8 and Q4_0 caches need ink_attend_batch()"
    if (a.rows <= 0) return true;
    const int per = a.n_kv > 0 ? a.n_head / a.n_kv : 0;
    if (flash_on() && !a.kvq8 && !a.at && !a.q8 && a.dim == 128 && a.n_rel >= 1 && a.n_rel <= kFlashRel &&
        a.n_kv > 0 && a.n_head == per * a.n_kv && per >= 1 && per <= 4) {
        switch (per) {
            case 1: flash_launch<1>(a, stream); return true;
            case 2: flash_launch<2>(a, stream); return true;
            case 3: flash_launch<3>(a, stream); return true;
            default: flash_launch<4>(a, stream); return true;
        }
    }
    attend(a, nullptr, stream);
    return true;
}

bool ink_attend_batch_rows(const InkAttn& a, void* stream, int) { return ink_attend_batch(a, stream); }

int ink_flash_tokens(const InkAttn&) { return 0; }

bool ink_kv8_ok() { return false; }

}  // namespace strata::poly
