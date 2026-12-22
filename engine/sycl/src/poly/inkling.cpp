// engine/sycl/src/poly/inkling.cpp - Inkling 2's kernels other than attention (src/poly/inkling2_kernels.hpp) on
// SYCL: the residual mixes over the depth, the norms that quantize as they go, the loop controllers and their gates,
// the short convolutions, the routed experts' sums, and the small elementwise ones; and situ_rows(), the experts'
// activation.  Each is a translation of src/poly/inkling2.cu's kernel of the same name, a CUDA block a work-group and
// a warp a sub-group of 32, with the sums in the same order.  A row quantized in the launch that makes it has the
// bytes native_quantize_q8_1() gives it here (mmvq.cpp's quantize_one()), as on CUDA.  The attention's kernels are in
// inkling_attend.cpp.
#include "dev.hpp"

#include "poly/inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

// a launch whose work-groups need `floats` floats of local memory (CUDA's __shared__ arrays, carved by the kernel)
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> loc(sycl::range<1>(floats), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, loc.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// a launch without local memory or sub-group operations, a thread an item
template <class K> void plain(void* stream, sycl::nd_range<3> r, K k) {
    q(stream).parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 { k(it); });
}

inline int ffs1(unsigned b) { return sycl::ctz(b) + 1; }   // CUDA's __ffs() of a nonzero b

// A controller's weight: F32, or BF16 (--loop-bf16) widened as bf16_to_f32() does it.
inline float wval(const float* w, size_t i) { return w[i]; }
inline float wval(const uint16_t* w, size_t i) { return bf16_to_float(w[i]); }

struct QB {   // a q8_1 block, as native_quantize_q8_1() writes it
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

// Value i of a row into its q8_1 blocks, mmvq.cpp's quantize_one() arithmetic; a sub-group's 32 lanes hold one block.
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

// An RMS norm's scale as basic.cpp's rms_rows() and mmvq.cpp's native_add_rms_norm_q8_1() get it from icpx's
// default floating-point model (this file is built at -fp-model=precise): the mean a multiply by an approximate
// reciprocal of n fused with the add of eps, then an approximate reciprocal square root (IGC's math.inv, mad and
// math.rsqt on PTL).  The default model also builds native_add_rms_norm_q8_1()'s x * scale * w as (x * w) * scale,
// so add_rms_q8() writes it in that order.  A fused kernel's norm then has the bits of the kernels it replaces.
inline float rms_scale(float ss, int n, float eps) {
    return 1.0f / sycl::sqrt(sycl::fma(ss, sycl::native::recip(float(n)), eps));
}

// native_add_rms_norm_q8_1's norm (no add) of a row x, a thread over its values, into y and q
inline void add_rms_q8(const sycl::nd_item<3>& it, const float* x, const float* w, float* y, QB* q, int n, float eps,
                       float* part) {
    const int tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
    float ss = 0.0f;
    for (int i = tid; i < n; i += bd) {
        const float v = x[i];
        ss = sycl::fma(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    sync_block(it);
    float sum = 0.0f;
    for (int k = 0; k < bd / WARP; ++k) sum = sum + part[k];
    sync_block(it);
    const float scale = rms_scale(sum, n, eps);
    for (int i = tid; i < n; i += bd) {
        const float xi = x[i] * w[i] * scale;
        y[i] = xi;
        q8_put(q, i, xi);
    }
}

constexpr int kNormHeld = 4;   // the values a thread of a norm keeps: sum_threads() gives it at most 4 below 4,096

// add_rms_q8() of the H values a thread holds (value h is the row's tid + h * blockDim), the same arithmetic
template <int H>
inline void add_rms_q8_held(const sycl::nd_item<3>& it, const float (&v)[H], const float* w, float* y, QB* q, int n,
                            float eps, float* part) {
    const int tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
    float ss = 0.0f;
#pragma unroll
    for (int h = 0; h < H; ++h)
        if (tid + h * bd < n) ss = sycl::fma(v[h], v[h], ss);
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    sync_block(it);
    float sum = 0.0f;
    for (int k = 0; k < bd / WARP; ++k) sum = sum + part[k];
    sync_block(it);
    const float scale = rms_scale(sum, n, eps);
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int i = tid + h * bd;
        if (i < n) {
            const float xi = v[h] * w[i] * scale;
            y[i] = xi;
            q8_put(q, i, xi);
        }
    }
}

// ---- the residual mix over the depth ----

constexpr int kQueries = 4;
constexpr int kMixThreads = 1024;
constexpr int kMixSums = 1 + kQueries;   // a state's sum of squares, and its product with each query
constexpr int kMixWarps = kMixThreads / WARP;

struct MixArgs {
    const float* s[InkStates::kMax];
    int n;
    const float* query;
    int nq;
    float* out[kQueries];
    const float* norm_w;   // with norm_out: out[0]'s rms_norm()
    float* norm_out;
    float eps;
    QB* q8;     // and the norm quantized (one row)
    int ffn;    // the norm is native_add_rms_norm_q8_1()'s
};

// the mix kernels' local memory, in floats
struct MixLocal {
    float* part;    // [kMax * kMixSums][kMixWarps]
    float* whole;   // [kMax * kMixSums]
    float* coef;    // [kMax * kQueries]
    float* npart;   // [kMixWarps]
    float* swk;     // [16]
};
constexpr size_t kMixLocalFloats = InkStates::kMax * kMixSums * kMixWarps + InkStates::kMax * kMixSums +
                                   InkStates::kMax * kQueries + kMixWarps + 16;
inline MixLocal mix_local(float* l) {
    MixLocal m;
    m.part = l;
    m.whole = m.part + InkStates::kMax * kMixSums * kMixWarps;
    m.coef = m.whole + InkStates::kMax * kMixSums;
    m.npart = m.coef + InkStates::kMax * kQueries;
    m.swk = m.npart + kMixWarps;
    return m;
}

// A token a work-group (group(2) the row).  A thread has every kMixThreads-th value of the row and reads each query's
// and each state's once: the states' squares and their products with the queries are summed over the sub-group, then
// over the sub-groups in their order.
inline void mix_row(const sycl::nd_item<3>& it, const MixArgs& a, int n_embd, const MixLocal& L) {
    const size_t row = size_t(it.get_group(2)) * n_embd;
    const int tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2), lane = tid & 31, warp = tid >> 5;
    float sum[InkStates::kMax][kMixSums];
#pragma unroll
    for (int s = 0; s < InkStates::kMax; ++s)
#pragma unroll
        for (int k = 0; k < kMixSums; ++k) sum[s][k] = 0.0f;
    for (int i = tid; i < n_embd; i += bd) {
        float qv[kQueries];
#pragma unroll
        for (int j = 0; j < kQueries; ++j) qv[j] = j < a.nq ? a.query[size_t(j) * n_embd + i] : 0.0f;
#pragma unroll
        for (int s = 0; s < InkStates::kMax; ++s) {
            if (s < a.n) {
                const float v = a.s[s][row + i];
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < kQueries; ++j) sum[s][1 + j] += v * qv[j];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < InkStates::kMax; ++s) {
#pragma unroll
        for (int k = 0; k < kMixSums; ++k) {
            if (s < a.n && k <= a.nq) {   // uniform over the work-group
                const float w = warp_sum(sum[s][k]);
                if (lane == 0) L.part[(s * kMixSums + k) * kMixWarps + warp] = w;
            }
        }
    }
    sync_block(it);
    if (tid < a.n * kMixSums && tid % kMixSums <= a.nq) {
        float t = 0.0f;
        for (int w = 0; w < bd / 32; ++w) t += L.part[tid * kMixWarps + w];
        L.whole[tid] = t;
    }
    sync_block(it);
    if (tid < a.nq) {
        const int j = tid;
        const float sc = 1.0f / sycl::sqrt((float) n_embd);
        float v[InkStates::kMax], inv[InkStates::kMax];
        float m = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < a.n; ++s) {
            inv[s] = 1.0f / sycl::sqrt(L.whole[s * kMixSums] / (float) n_embd + 1e-6f);
            v[s] = L.whole[s * kMixSums + 1 + j] * inv[s] * sc;
            m = sycl::fmax(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < a.n; ++s) {
            v[s] = sycl::exp(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < a.n; ++s) L.coef[s * kQueries + j] = v[s] / total * inv[s];
    }
    sync_block(it);
    for (int i = tid; i < n_embd; i += bd) {
        float x[InkStates::kMax];
#pragma unroll
        for (int s = 0; s < InkStates::kMax; ++s) x[s] = s < a.n ? a.s[s][row + i] : 0.0f;
#pragma unroll
        for (int j = 0; j < kQueries; ++j) {
            if (j < a.nq) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < InkStates::kMax; ++s)
                    if (s < a.n) acc += L.coef[s * kQueries + j] * x[s];
                a.out[j][row + i] = acc;
            }
        }
    }
    if (a.norm_out && a.ffn) {
        add_rms_q8(it, a.out[0] + row, a.norm_w, a.norm_out + row, a.q8 + size_t(it.get_group(2)) * (n_embd / 32),
                   n_embd, a.eps, L.npart);
    } else if (a.norm_out) {   // rms_norm_kernel's arithmetic, a thread over the values it wrote
        float ss = 0.0f;
        for (int i = tid; i < n_embd; i += bd) {
            const float v = a.out[0][row + i];
            ss += v * v;
        }
        ss = block_sum(ss, L.npart, it, bd);
        const float scale = rms_scale(ss, n_embd, a.eps);
        for (int i = tid; i < n_embd; i += bd) {
            const float v = a.out[0][row + i];
            const float y = a.norm_w ? v * scale * a.norm_w[i] : v * scale;
            a.norm_out[row + i] = y;
            if (a.q8) q8_put(a.q8 + size_t(it.get_group(2)) * (n_embd / 32), i, y);
        }
    }
}

constexpr int kMixHeld = 3;   // the values of a row a thread of mix_held() holds: rows of up to 3 * kMixThreads

// mix_held()'s reduction, softmax, output writes and optional norm/q8, shared by mix_held, ink_conv_mix,
// ink_conv_mix_rows and ink_moe_conv_mix.  Every sum is mix_row()'s, term for term and in its order.
template <int NS, int NQ>
inline void mix_finish_held(const sycl::nd_item<3>& it, const MixArgs& a, const float (&x)[kMixHeld][NS],
                            float (&sum)[NS][1 + NQ], int n_embd, const MixLocal& L) {
    const size_t row = size_t(it.get_group(2)) * n_embd;
    const int tid = (int) it.get_local_id(2), lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
        for (int k = 0; k <= NQ; ++k) {
            const float w = warp_sum(sum[s][k]);
            if (lane == 0) L.part[(s * kMixSums + k) * kMixWarps + warp] = w;
        }
    }
    sync_block(it);
    if (tid < NS * kMixSums && tid % kMixSums <= NQ) {
        float t = 0.0f;
        for (int w = 0; w < kMixWarps; ++w) t += L.part[tid * kMixWarps + w];
        L.whole[tid] = t;
    }
    sync_block(it);
    if (tid < NQ) {
        const int j = tid;
        const float sc = 1.0f / sycl::sqrt((float) n_embd);
        float v[NS], inv[NS];
        float m = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < NS; ++s) {
            inv[s] = 1.0f / sycl::sqrt(L.whole[s * kMixSums] / (float) n_embd + 1e-6f);
            v[s] = L.whole[s * kMixSums + 1 + j] * inv[s] * sc;
            m = sycl::fmax(m, v[s]);
        }
        float total = 0.0f;
        for (int s = 0; s < NS; ++s) {
            v[s] = sycl::exp(v[s] - m);
            total += v[s];
        }
        for (int s = 0; s < NS; ++s) L.coef[s * kQueries + j] = v[s] / total * inv[s];
    }
    sync_block(it);
    float out0[kMixHeld];
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        out0[h] = 0.0f;
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < NS; ++s) acc += L.coef[s * kQueries + j] * x[h][s];
                a.out[j][row + i] = acc;
                if (j == 0) out0[h] = acc;
            }
        }
    }
    if (!a.norm_out) return;
    if (a.ffn) {   // add_rms_q8()'s arithmetic on the values written
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < kMixHeld; ++h)
            if (tid + h * kMixThreads < n_embd) ss = sycl::fma(out0[h], out0[h], ss);
        ss = warp_sum(ss);
        if (lane == 0) L.npart[warp] = ss;
        sync_block(it);
        float total = 0.0f;
        for (int k = 0; k < kMixWarps; ++k) total = total + L.npart[k];
        const float scale = rms_scale(total, n_embd, a.eps);
        QB* qb = a.q8 + size_t(it.get_group(2)) * (n_embd / 32);
#pragma unroll
        for (int h = 0; h < kMixHeld; ++h) {
            const int i = tid + h * kMixThreads;
            if (i < n_embd) {
                const float xi = out0[h] * a.norm_w[i] * scale;
                a.norm_out[row + i] = xi;
                q8_put(qb, i, xi);
            }
        }
        return;
    }
    // rms_norm_kernel's arithmetic, a thread over the values it wrote
    float ss = 0.0f;
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h)
        if (tid + h * kMixThreads < n_embd) ss += out0[h] * out0[h];
    ss = block_sum(ss, L.npart, it, kMixThreads);
    const float scale = rms_scale(ss, n_embd, a.eps);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
        if (i < n_embd) {
            const float v = out0[h];
            const float y = a.norm_w ? v * scale * a.norm_w[i] : v * scale;
            a.norm_out[row + i] = y;
            if (a.q8) q8_put(a.q8 + size_t(it.get_group(2)) * (n_embd / 32), i, y);
        }
    }
}

// mix_row() for NS states and NQ queries, a row of up to kMixHeld * kMixThreads values: a thread keeps the states'
// values it reads, and the outputs it writes, for what comes after instead of reading them again.  Every sum is
// mix_row()'s, term for term and in its order.
template <int NS, int NQ>
inline void mix_held(const sycl::nd_item<3>& it, const MixArgs& a, int n_embd, const MixLocal& L) {
    const size_t row = size_t(it.get_group(2)) * n_embd;
    const int tid = (int) it.get_local_id(2);
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
#pragma unroll
        for (int s = 0; s < NS; ++s) x[h][s] = 0.0f;
        if (i < n_embd) {
            float qv[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) qv[j] = a.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = a.s[s][row + i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * qv[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(it, a, x, sum, n_embd, L);
}

// mix_held() where it takes the row, else mix_row()
template <int NS, int NQ>
inline void mix_any(const sycl::nd_item<3>& it, const MixArgs& a, int n_embd, const MixLocal& L) {
    if (n_embd <= kMixHeld * kMixThreads) mix_held<NS, NQ>(it, a, n_embd, L);
    else mix_row(it, a, n_embd, L);
}

// f.template operator()<NS, NQ>() for a call's n states and nq queries
template <class F> void by_mix(int n, int nq, F&& f) {
    const auto go = [&](auto ns_c) {
        constexpr int NS = decltype(ns_c)::value;
        switch (nq) {
            case 1: f(ns_c, std::integral_constant<int, 1>{}); break;
            case 2: f(ns_c, std::integral_constant<int, 2>{}); break;
            case 3: f(ns_c, std::integral_constant<int, 3>{}); break;
            default: f(ns_c, std::integral_constant<int, 4>{}); break;
        }
        (void) NS;
    };
    switch (n) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        default: go(std::integral_constant<int, 6>{}); break;
    }
}

constexpr int kMixJobs = 12;
// ink_mix_many()'s jobs: the same states and number of queries, a query set and its outputs each (kept small: a
// kernel's arguments are passed by value)
struct MixMany {
    const float* s[InkStates::kMax];
    int n, nq;
    const float* query[kMixJobs];
    float* out[kMixJobs * kQueries];
};

// ---- the loop controllers ----

constexpr int kSet = 3;   // the controllers one launch takes

struct CatNormSet {
    const float* cur[kSet];
    const float* msg[kSet];
    float* out[kSet];
};

constexpr int kCatThreads = 256;   // ink_cat_norm_kernel's block

// Thread tid's shares of the squares of a row of cur and of msg: every kCatThreads-th value from tid.
inline void cat_squares(const float* cur, const float* msg, int n_embd, int tid, float& a, float& b) {
    a = 0.0f, b = 0.0f;
    for (int i = tid; i < n_embd; i += kCatThreads) {
        a += cur[i] * cur[i];
        b += msg[i] * msg[i];
    }
}

inline float cat_scale(float sum, int n_embd) { return 1.0f / sycl::sqrt(sum / (float) n_embd + 1e-6f); }

struct CtrlDown {
    const float* cur[kSet];
    const float* msg[kSet];
    const void* w[kSet];   // [2 * n_embd] an output, F32 or BF16
    float* y[kSet];
};

constexpr int kDownThreads = 512;   // ink_ctrl_down_kernel's block: half of gemv_set_kernel's
constexpr int kFastDownThreads = 256;

int g_fast_ctrl = -1;   // -1: STRATA_INK_FAST_CTRL decides (ink_set_fast_ctrl() for the kernel test)
bool fast_ctrl_on() {
    if (g_fast_ctrl < 0) {
        const char* v = std::getenv("STRATA_INK_FAST_CTRL");
        g_fast_ctrl = v != nullptr && v[0] == '1';
    }
    return g_fast_ctrl == 1;
}

// ink_ctrl_down_kernel: ink_cat_norm_kernel and then gemv_set_kernel's product with the controller's down matrix in
// one launch: output o of controller j (group x = j * rank + o) of token group y.  Thread t has the sums of
// gemv_set_kernel's threads t and t + 512, and the 32 sub-groups' sums are added in their order.
template <typename W> void ctrl_down(const CtrlDown& d, int n_embd, int rank, int count, int rows, void* stream) {
    // local: pa[8], pb[8], part[32]
    with_local(stream, grid(count * rank, rows, 1, kDownThreads), 48, [=](sycl::nd_item<3> it, float* l) {
        float* pa = l;
        float* pb = l + 8;
        float* part = l + 16;
        const int bx = (int) it.get_group(2), by = (int) it.get_group(1), tid = (int) it.get_local_id(2);
        const int j = bx / rank, o = bx % rank;
        const size_t row = size_t(by) * n_embd;
        const float* cur = pick(d.cur, j) + row;
        const float* msg = pick(d.msg, j) + row;
        if (tid < kCatThreads) {   // whole sub-groups
            float a, b;
            cat_squares(cur, msg, n_embd, tid, a, b);
            a = warp_sum(a);
            b = warp_sum(b);
            if ((tid & 31) == 0) pa[tid >> 5] = a, pb[tid >> 5] = b;
        }
        sync_block(it);
        float sa = 0.0f, sb = 0.0f;
        for (int k = 0; k < kCatThreads / WARP; ++k) sa += pa[k];
        for (int k = 0; k < kCatThreads / WARP; ++k) sb += pb[k];
        const float ia = cat_scale(sa, n_embd), ib = cat_scale(sb, n_embd);
        const W* wr = static_cast<const W*>(pick(d.w, j)) + size_t(o) * 2 * n_embd;
        const int n_in = 2 * n_embd;
        float acc0 = 0.0f, acc1 = 0.0f;   // gemv_set_kernel's threads tid and tid + kDownThreads
        for (int i = tid; i < n_in; i += 2 * kDownThreads) {
            const float x0 = i < n_embd ? cur[i] * ia : msg[i - n_embd] * ib;
            acc0 += wval(wr, i) * x0;
            const int i1 = i + kDownThreads;
            if (i1 < n_in) {
                const float x1 = i1 < n_embd ? cur[i1] * ia : msg[i1 - n_embd] * ib;
                acc1 += wval(wr, i1) * x1;
            }
        }
        acc0 = warp_sum(acc0);
        acc1 = warp_sum(acc1);
        if ((tid & 31) == 0) part[tid >> 5] = acc0, part[(tid >> 5) + kDownThreads / WARP] = acc1;
        sync_block(it);
        if (tid == 0) {
            float sum = 0.0f;
            for (int k = 0; k < 2 * kDownThreads / WARP; ++k) sum += part[k];
            pick(d.y, j)[size_t(by) * rank + o] = sum;
        }
    });
}

// ink_ctrl_down_rows_kernel: ROWS (2..8) tokens and OPW outputs a work-group, each down weight read once for the rows
// and each row read once for the outputs.  Each row's norm, products and sums are in ink_ctrl_down_kernel's order (the
// same bits): the norm's squares by thread tid % 256 of either half of the group, two rows at a time, and the 32
// sub-groups' sums of an output added in their order.
template <typename W, int ROWS, int OPW> void ctrl_down_rows(const CtrlDown& d, int n_embd, int rank, int count, void* stream) {
    constexpr int kParts = 2 * kDownThreads / WARP;   // 32
    // local: pa[ROWS * 8], pb[ROWS * 8], part[OPW * ROWS * 32], sia[ROWS], sib[ROWS]
    constexpr size_t kLocal = size_t(ROWS) * (16 + OPW * kParts + 2);
    with_local(stream, grid(count * rank / OPW, 1, 1, kDownThreads), kLocal, [=](sycl::nd_item<3> it, float* l) {
        float* pa = l;
        float* pb = l + ROWS * 8;
        float* part = l + ROWS * 16;
        float* sia = part + OPW * ROWS * kParts;
        float* sib = sia + ROWS;
        const int bx = (int) it.get_group(2), tid = (int) it.get_local_id(2);
        const int j = bx * OPW / rank, o0 = bx * OPW % rank;
        const float* cur_base = pick(d.cur, j);
        const float* msg_base = pick(d.msg, j);
        const int n_in = 2 * n_embd;
        const W* wr = static_cast<const W*>(pick(d.w, j)) + size_t(o0) * n_in;
        float* y_base = pick(d.y, j);
        const int lane = tid % kCatThreads;
        for (int r = tid / kCatThreads; r < ROWS; r += kDownThreads / kCatThreads) {
            const size_t roff = size_t(r) * n_embd;
            float a, b;
            cat_squares(cur_base + roff, msg_base + roff, n_embd, lane, a, b);
            a = warp_sum(a);
            b = warp_sum(b);
            if ((lane & 31) == 0) pa[r * 8 + (lane >> 5)] = a, pb[r * 8 + (lane >> 5)] = b;
        }
        sync_block(it);
        if (tid < ROWS) {
            float sa = 0.0f, sb = 0.0f;
            for (int k = 0; k < kCatThreads / WARP; ++k) sa += pa[tid * 8 + k];
            for (int k = 0; k < kCatThreads / WARP; ++k) sb += pb[tid * 8 + k];
            sia[tid] = cat_scale(sa, n_embd);
            sib[tid] = cat_scale(sb, n_embd);
        }
        sync_block(it);
        float ia[ROWS], ib[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ia[r] = sia[r], ib[r] = sib[r];
        float acc0[OPW][ROWS], acc1[OPW][ROWS];   // ink_ctrl_down_kernel's threads tid and tid + kDownThreads
#pragma unroll
        for (int u = 0; u < OPW; ++u)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc0[u][r] = 0.0f, acc1[u][r] = 0.0f;
        // thread tid's products at value i into acc[u][r]
        const auto take = [&](int i, float (&acc)[OPW][ROWS]) {
            float w[OPW];
#pragma unroll
            for (int u = 0; u < OPW; ++u) w[u] = wval(wr + size_t(u) * n_in, i);
            if (i < n_embd) {
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float x = cur_base[size_t(r) * n_embd + i] * ia[r];
#pragma unroll
                    for (int u = 0; u < OPW; ++u) acc[u][r] += w[u] * x;
                }
            } else {
                const int im = i - n_embd;
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const float x = msg_base[size_t(r) * n_embd + im] * ib[r];
#pragma unroll
                    for (int u = 0; u < OPW; ++u) acc[u][r] += w[u] * x;
                }
            }
        };
        for (int i = tid; i < n_in; i += 2 * kDownThreads) {
            take(i, acc0);
            if (i + kDownThreads < n_in) take(i + kDownThreads, acc1);
        }
#pragma unroll
        for (int u = 0; u < OPW; ++u)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const float a0 = warp_sum(acc0[u][r]);
                const float a1 = warp_sum(acc1[u][r]);
                float* pr = part + (u * ROWS + r) * kParts;
                if ((tid & 31) == 0) pr[tid >> 5] = a0, pr[(tid >> 5) + kDownThreads / WARP] = a1;
            }
        sync_block(it);
        if (tid < OPW * ROWS) {
            const int u = tid / ROWS, r = tid % ROWS;
            float sum = 0.0f;
            for (int k = 0; k < kParts; ++k) sum += part[tid * kParts + k];
            y_base[size_t(r) * rank + o0 + u] = sum;
        }
    });
}

// the outputs a work-group of ctrl_down_rows takes: 4 for a short window of three controllers, else 2 (PTL B390)
template <typename W, int ROWS> void ctrl_down_rows(const CtrlDown& d, int n_embd, int rank, int count, void* stream) {
    if (count >= 2 && ROWS <= 5 && rank % 4 == 0) ctrl_down_rows<W, ROWS, 4>(d, n_embd, rank, count, stream);
    else if (rank % 2 == 0) ctrl_down_rows<W, ROWS, 2>(d, n_embd, rank, count, stream);
    else ctrl_down_rows<W, ROWS, 1>(d, n_embd, rank, count, stream);
}

// STRATA_INK_FAST_CTRL=1 (opt-in, other bits): ink_ctrl_down_fast_kernel, one pass over cur and msg
template <typename W> void ctrl_down_fast(const CtrlDown& d, int n_embd, int rank, int count, int rows, void* stream) {
    with_local(stream, grid(count * rank, rows, 1, kFastDownThreads), kFastDownThreads / WARP * 4,
               [=](sycl::nd_item<3> it, float* part) {
        const int bx = (int) it.get_group(2), by = (int) it.get_group(1), tid = (int) it.get_local_id(2);
        const int j = bx / rank, o = bx % rank;
        const size_t row = size_t(by) * n_embd;
        const float* cur = pick(d.cur, j) + row;
        const float* msg = pick(d.msg, j) + row;
        const W* wl = static_cast<const W*>(pick(d.w, j)) + size_t(o) * 2 * n_embd;
        const W* wr = wl + n_embd;
        float dl = 0.0f, dr = 0.0f, cc = 0.0f, mm = 0.0f;
        for (int i = tid; i < n_embd; i += kFastDownThreads) {
            const float c = cur[i], m = msg[i];
            dl += wval(wl, i) * c;
            dr += wval(wr, i) * m;
            cc += c * c;
            mm += m * m;
        }
        dl = warp_sum(dl), dr = warp_sum(dr), cc = warp_sum(cc), mm = warp_sum(mm);
        if ((tid & 31) == 0) {
            float* p = part + (tid >> 5) * 4;
            p[0] = dl, p[1] = dr, p[2] = cc, p[3] = mm;
        }
        sync_block(it);
        if (tid == 0) {
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int w = 0; w < kFastDownThreads / WARP; ++w)
#pragma unroll
                for (int k = 0; k < 4; ++k) v[k] += part[w * 4 + k];
            pick(d.y, j)[size_t(by) * rank + o] = v[0] * cat_scale(v[2], n_embd) + v[1] * cat_scale(v[3], n_embd);
        }
    });
}

struct GateSet {
    const float* cur[kSet];
    const float* msg[kSet];
    const float* gain[kSet];
    const float* forget[kSet];
    float* out[kSet];
    int count;
};

inline float gate_value(float c, float msg, float gain, float forget) {
    return c - sycl::tanh(forget) * c + sycl::tanh(gain) * msg;
}

struct Control3 {
    const float* cur[3];
    const float* msg[3];
    const float* ch[3];
    const void* gw[3];   // F32 or BF16
    const void* fw[3];
    float* out[3];
    int count;
};

// ink_control3_gate_kernel: a sub-group value i of the three controllers: 6 products of rank values
// (gemv_set_warp_kernel's), then the gates
// control3_gate() for kGateRows tokens a sub-group, each weight read once for them: each token's products added in the
// same order, so the same bits (a window of guesses read the 6 matrices again for every token otherwise)
constexpr int kGateRows = 4;
template <typename W> void control3_gate_rows(const Control3& c, int n, int rank, int rows, void* stream) {
    plain(stream, grid((n + 7) / 8, (rows + kGateRows - 1) / kGateRows, 1, 256), [=](sycl::nd_item<3> it) {
        const int tid = (int) it.get_local_id(2);
        const int i = int(it.get_group(2)) * 8 + (tid >> 5), lane = tid & 31;
        if (i >= n) return;   // a whole sub-group
        const int t0 = int(it.get_group(1)) * kGateRows, nr = rows - t0 < kGateRows ? rows - t0 : kGateRows;
        float g[3][kGateRows] = {}, f[3][kGateRows] = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j >= c.count) break;
            const W* gr = static_cast<const W*>(c.gw[j]) + size_t(i) * rank;
            const W* fr = static_cast<const W*>(c.fw[j]) + size_t(i) * rank;
            const float* ch = c.ch[j] + size_t(t0) * rank;
            float ga[kGateRows] = {}, fa[kGateRows] = {};
            for (int k = lane; k < rank; k += 32) {
                const float gw = wval(gr, k), fw = wval(fr, k);
#pragma unroll
                for (int t = 0; t < kGateRows; ++t)
                    if (t < nr) {
                        ga[t] += gw * ch[size_t(t) * rank + k];
                        fa[t] += fw * ch[size_t(t) * rank + k];
                    }
            }
#pragma unroll
            for (int t = 0; t < kGateRows; ++t)
                if (t < nr) {
                    g[j][t] = 0.0f + warp_sum(ga[t]);
                    f[j][t] = 0.0f + warp_sum(fa[t]);
                }
        }
        if (lane != 0) return;
#pragma unroll
        for (int t = 0; t < kGateRows; ++t) {
            if (t >= nr) break;
            const size_t roff = size_t(t0 + t) * n;
            float cv[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (j < c.count) cv[j] = c.cur[j][roff + i];
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (j < c.count)
                    c.out[j][roff + i] = cv[j] - sycl::tanh(f[j][t]) * cv[j] + sycl::tanh(g[j][t]) * c.msg[j][roff + i];
        }
    });
}

template <typename W> void control3_gate(const Control3& c, int n, int rank, int rows, void* stream) {
    if (rows > 1) return control3_gate_rows<W>(c, n, rank, rows, stream);
    plain(stream, grid((n + 7) / 8, rows, 1, 256), [=](sycl::nd_item<3> it) {
        const int tid = (int) it.get_local_id(2);
        const int i = int(it.get_group(2)) * 8 + (tid >> 5), lane = tid & 31;
        if (i >= n) return;   // a whole sub-group
        const size_t roff = size_t(it.get_group(1)) * n, rch = size_t(it.get_group(1)) * rank;
        float g[3] = {0.0f, 0.0f, 0.0f}, f[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j >= c.count) break;
            const W* gr = static_cast<const W*>(c.gw[j]) + size_t(i) * rank;
            const W* fr = static_cast<const W*>(c.fw[j]) + size_t(i) * rank;
            const float* ch = c.ch[j] + rch;
            float ga = 0.0f, fa = 0.0f;
            for (int k = lane; k < rank; k += 32) {
                ga += wval(gr, k) * ch[k];
                fa += wval(fr, k) * ch[k];
            }
            g[j] = 0.0f + warp_sum(ga);
            f[j] = 0.0f + warp_sum(fa);
        }
        if (lane != 0) return;
        float cv[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (j < c.count) cv[j] = c.cur[j][roff + i];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (j < c.count) c.out[j][roff + i] = cv[j] - sycl::tanh(f[j]) * cv[j] + sycl::tanh(g[j]) * c.msg[j][roff + i];
    });
}

// ---- the short convolutions ----

// Token t's convolved value of channel c (ink_conv()).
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

// Channel c's state after a call of `rows` tokens: the last taps - 1 inputs, oldest first.
inline void conv_state_at(const float* x, float* state, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        state[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// Channel c's state after the first `rows` tokens of a call (conv_state_at()'s), from the state before the call into
// out, which may be elsewhere.
inline void conv_state_into(const float* x, const float* state, float* out, int channels, int taps, int rows, int c) {
    const int keep = taps - 1;
    for (int k = 0; k < keep; ++k) {
        const int u = rows - keep + k;
        out[size_t(k) * channels + c] = u >= 0 ? x[size_t(u) * channels + c] : state[size_t(keep + u) * channels + c];
    }
}

// the snapshots of the states after the tokens `bits` names, the j-th at snap + j * stride
inline void conv_snaps(const float* x, const float* state, float* snap, size_t stride, unsigned bits, int channels,
                       int taps, int c) {
    int j = 0;
    for (unsigned b = bits; b; b &= b - 1, ++j)
        conv_state_into(x, state, snap + size_t(j) * stride, channels, taps, ffs1(b), c);
}

// ink_conv_add()'s channel c of one token
inline void conv_add_at(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a,
                        int mode, int channels, int taps, float norm, int c) {
    const float y = conv_value(x, state, w, nullptr, channels, 1, taps, 0, c, norm);
    out[c] = y;
    conv_state_at(x, state, channels, taps, 1, c);
    if (mode == 0) {
        acc[c] = acc[c] + y * a;
    } else {
        if (mode == 1) keep[c] = acc[c];
        acc[c] = y;
    }
}

// the routed experts' weighted sum of a token's channel i (expert_weights_kernel's product, then moe_sum onto zeros)
inline float moe_sum_at(const float* x, const float* w, const float* scale, const int* ids, int n_used, int base,
                        int channels, int i) {
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const float wk = scale ? w[base + k] * scale[ids[base + k]] : w[base + k];
        s += wk * x[size_t(base + k) * channels + i];
    }
    return 0.0f + s;
}

struct ConvMixArgs {
    MixArgs m;
    const float* cx;
    float* state;
    const float* cw;
    float* ao;
    float* acc;
    float* keep;
    float a_scale;
    float cnorm;
    int mode;
    int taps;
};

// ink_conv_mix_kernel (rows false: one token, the state updated) and ink_conv_mix_rows_kernel (group x the token,
// the state read only)
template <int NS, int NQ, bool ROWS>
inline void conv_mix(const sycl::nd_item<3>& it, const ConvMixArgs& c, int n_embd, const MixLocal& L) {
    const int t = ROWS ? (int) it.get_group(2) : 0, tid = (int) it.get_local_id(2);
    const size_t row = size_t(t) * n_embd;
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    const bool fast4 = (c.taps == 4);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
#pragma unroll
        for (int s = 0; s < NS; ++s) x[h][s] = 0.0f;
        if (i < n_embd) {
            const float xt = c.cx[row + i];
            float cacc = 0.0f;
            if (!ROWS) {
                if (fast4) {
                    const sycl::float4 cw4 = reinterpret_cast<const sycl::float4*>(c.cw)[i];
                    const float s0 = c.state[i];
                    const float s1 = c.state[size_t(n_embd) + i];
                    const float s2 = c.state[size_t(2) * n_embd + i];
                    cacc += s0 * cw4.x();
                    cacc += s1 * cw4.y();
                    cacc += s2 * cw4.z();
                    cacc += xt * cw4.w();
                    c.state[i] = s1;
                    c.state[size_t(n_embd) + i] = s2;
                    c.state[size_t(2) * n_embd + i] = xt;
                } else {
                    for (int j = 0; j < c.taps - 1; ++j)
                        cacc += c.state[size_t(j) * n_embd + i] * c.cw[size_t(i) * c.taps + j];
                    cacc += xt * c.cw[size_t(i) * c.taps + (c.taps - 1)];
                    conv_state_at(c.cx, c.state, n_embd, c.taps, 1, i);
                }
            } else if (fast4) {
                const sycl::float4 cw4 = reinterpret_cast<const sycl::float4*>(c.cw)[i];
                const float p0 = t >= 3 ? c.cx[size_t(t - 3) * n_embd + i] : c.state[size_t(t) * n_embd + i];
                const float p1 = t >= 2 ? c.cx[size_t(t - 2) * n_embd + i] : c.state[size_t(t + 1) * n_embd + i];
                const float p2 = t >= 1 ? c.cx[size_t(t - 1) * n_embd + i] : c.state[size_t(t + 2) * n_embd + i];
                cacc += p0 * cw4.x();
                cacc += p1 * cw4.y();
                cacc += p2 * cw4.z();
                cacc += xt * cw4.w();
            } else {
                for (int j = 0; j < c.taps; ++j) {
                    const int u = t - (c.taps - 1 - j);
                    const float pv = u >= 0 ? c.cx[size_t(u) * n_embd + i] : c.state[size_t(c.taps - 1 + u) * n_embd + i];
                    cacc += pv * c.cw[size_t(i) * c.taps + j];
                }
            }
            const float y = (xt + cacc) * c.cnorm;
            c.ao[row + i] = y;
            const float old_r = c.acc[row + i];
            float new_r;
            if (c.mode == 0) {
                new_r = old_r + y * c.a_scale;
            } else {
                if (c.mode == 1) c.keep[row + i] = old_r;
                new_r = y;
            }
            c.acc[row + i] = new_r;
            float qv[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) qv[j] = c.m.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = (s == NS - 1) ? new_r : (c.mode == 1 && s == NS - 2) ? old_r : c.m.s[s][row + i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * qv[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(it, c.m, x, sum, n_embd, L);
}

struct MoeConvMixArgs {
    MixArgs m;
    const float* mx;
    const float* mw;
    const float* mscale;
    const int* mids;
    float* fo;
    float* state;
    const float* cw;
    float* fc;
    float* acc;
    float a_scale;
    float cnorm;
    int n_used;
    int taps;
};

template <int NS, int NQ>
inline void moe_conv_mix(const sycl::nd_item<3>& it, const MoeConvMixArgs& c, int n_embd, const MixLocal& L) {
    const int tid = (int) it.get_local_id(2);
    if (tid < c.n_used && tid < 16) L.swk[tid] = c.mscale ? c.mw[tid] * c.mscale[c.mids[tid]] : c.mw[tid];
    sync_block(it);
    float x[kMixHeld][NS];
    float sum[NS][1 + NQ];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int k = 0; k <= NQ; ++k) sum[s][k] = 0.0f;
    const bool fast4 = (c.taps == 4);
#pragma unroll
    for (int h = 0; h < kMixHeld; ++h) {
        const int i = tid + h * kMixThreads;
#pragma unroll
        for (int s = 0; s < NS; ++s) x[h][s] = 0.0f;
        if (i < n_embd) {
            float ms = 0.0f;
            for (int k = 0; k < c.n_used; ++k) {
                const float wk = k < 16 ? L.swk[k] : (c.mscale ? c.mw[k] * c.mscale[c.mids[k]] : c.mw[k]);
                ms += wk * c.mx[size_t(k) * n_embd + i];
            }
            const float f0 = 0.0f + ms;
            c.fo[i] = f0;
            float cacc = 0.0f;
            if (fast4) {
                const sycl::float4 cw4 = reinterpret_cast<const sycl::float4*>(c.cw)[i];
                const float s0 = c.state[i];
                const float s1 = c.state[size_t(n_embd) + i];
                const float s2 = c.state[size_t(2) * n_embd + i];
                cacc += s0 * cw4.x();
                cacc += s1 * cw4.y();
                cacc += s2 * cw4.z();
                cacc += f0 * cw4.w();
                c.state[i] = s1;
                c.state[size_t(n_embd) + i] = s2;
                c.state[size_t(2) * n_embd + i] = f0;
            } else {
                for (int j = 0; j < c.taps - 1; ++j)
                    cacc += c.state[size_t(j) * n_embd + i] * c.cw[size_t(i) * c.taps + j];
                cacc += f0 * c.cw[size_t(i) * c.taps + (c.taps - 1)];
                conv_state_at(c.fo, c.state, n_embd, c.taps, 1, i);
            }
            const float y = (f0 + cacc) * c.cnorm;
            c.fc[i] = y;
            const float new_r = c.acc[i] + y * c.a_scale;
            c.acc[i] = new_r;
            float qv[NQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) qv[j] = c.m.query[size_t(j) * n_embd + i];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float v = (s == NS - 1) ? new_r : c.m.s[s][i];
                x[h][s] = v;
                sum[s][0] += v * v;
#pragma unroll
                for (int j = 0; j < NQ; ++j) sum[s][1 + j] += v * qv[j];
            }
        }
    }
    mix_finish_held<NS, NQ>(it, c.m, x, sum, n_embd, L);
}

// the mix kernels' launch: kMixThreads a work-group and the mix's local memory
template <class K> void mix_launch(void* stream, unsigned gx, unsigned gy, K k) {
    with_local(stream, grid(gx, gy, 1, kMixThreads), kMixLocalFloats,
               [=](sycl::nd_item<3> it, float* l) { k(it, mix_local(l)); });
}

MixArgs mix_args(const InkStates& states, const float* query, int n_query, float* const* out) {
    MixArgs a{};
    for (int s = 0; s < states.n; ++s) a.s[s] = states.p[s];
    a.n = states.n;
    a.query = query;
    a.nq = n_query;
    for (int j = 0; j < n_query; ++j) a.out[j] = out[j];
    return a;
}

ConvMixArgs conv_mix_args(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep,
                          float a, int mode, int taps, const InkStates& states, const float* query, int n_query,
                          float* const* out, const float* norm_w, float* norm_out, float eps, void* q8, bool ffn) {
    ConvMixArgs c{};
    c.m = mix_args(states, query, n_query, out);
    c.m.norm_w = norm_w;
    c.m.norm_out = norm_out;
    c.m.eps = eps;
    c.m.q8 = (QB*) q8;
    c.m.ffn = ffn;
    c.cx = x;
    c.state = const_cast<float*>(state);
    c.cw = w;
    c.ao = ao;
    c.acc = acc;
    c.keep = keep;
    c.a_scale = a;
    c.cnorm = 1.0f / std::sqrt((float) (taps + 1));
    c.mode = mode;
    c.taps = taps;
    return c;
}

}  // namespace

// ---- the residual mixes ----

void ink_mix_norm(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries)
        throw std::invalid_argument("ink_mix: 1 to 6 states and 1 to 4 queries");
    if (rows <= 0) return;
    if (norm_out && sum_threads(n_embd) != kMixThreads)   // rms_norm()'s block must be this one
        throw std::invalid_argument("ink_mix_norm: a row of this width is normed by another block");
    MixArgs a = mix_args(states, query, n_query, out);
    a.norm_w = norm_w;
    a.norm_out = norm_out;
    a.eps = eps;
    a.q8 = (QB*) q8;
    a.ffn = ffn;
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_mix_norm: quantized norm needs norm_out and multiple-of-32 width");
    by_mix(a.n, a.nq, [&](auto ns, auto nq) {
        constexpr int NS = decltype(ns)::value, NQ = decltype(nq)::value;
        mix_launch(stream, (unsigned) rows, 1,
                   [=](sycl::nd_item<3> it, const MixLocal& L) { mix_any<NS, NQ>(it, a, n_embd, L); });
    });
}

void ink_mix_many(const InkStates& states, const float* const* query, int n_query, float* const* out, int jobs,
                  int n_embd, void* stream, int rows) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || jobs < 1 || jobs > kMixJobs)
        throw std::invalid_argument("ink_mix_many: 1 to 6 states, 1 to 4 queries, 1 to 12 jobs");
    if (rows <= 0) return;
    MixMany m{};
    for (int s = 0; s < states.n; ++s) m.s[s] = states.p[s];
    m.n = states.n;
    m.nq = n_query;
    for (int k = 0; k < jobs; ++k) {
        m.query[k] = query[k];
        for (int j = 0; j < n_query; ++j) m.out[k * kQueries + j] = out[k * n_query + j];
    }
    by_mix(m.n, m.nq, [&](auto ns, auto nq) {
        constexpr int NS = decltype(ns)::value, NQ = decltype(nq)::value;
        mix_launch(stream, (unsigned) rows, (unsigned) jobs, [=](sycl::nd_item<3> it, const MixLocal& L) {
            const int k = (int) it.get_group(1);
            MixArgs a{};
            for (int s = 0; s < InkStates::kMax; ++s) a.s[s] = m.s[s];
            a.n = m.n;
            a.query = m.query[k];
            a.nq = m.nq;
            for (int j = 0; j < kQueries; ++j) a.out[j] = m.out[k * kQueries + j];
            mix_any<NS, NQ>(it, a, n_embd, L);
        });
    });
}

void ink_mix(const InkStates& states, const float* query, int n_query, float* const* out, int n_embd, int rows,
             void* stream) {
    ink_mix_norm(states, query, n_query, out, n_embd, rows, nullptr, nullptr, 0.f, stream);
}

// ---- norms that quantize ----

void ink_norm_many_q8_rows(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count,
                           int n, int rows, float eps, void* stream) {
    if (count < 1 || count > 3 || n % 32 != 0) throw std::invalid_argument("ink_norm_many_q8: 1 to 3 rows of 32k");
    if (rows <= 0) return;
    struct NormMany {
        const float* x[3];
        const float* w[3];
        float* y[3];
        QB* q[3];
    } m{};
    for (int j = 0; j < count; ++j) {
        m.x[j] = x[j];
        m.w[j] = w[j];
        m.y[j] = y[j];
        m.q[j] = (QB*) q8[j];
    }
    // rms_norm_many_kernel's row (group x the row, group y the input), each value also quantized
    with_local(stream, grid(rows, count, 1, sum_threads(n)), 32, [=](sycl::nd_item<3> it, float* part) {
        const int bx = (int) it.get_group(2), by = (int) it.get_group(1);
        const int tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
        const size_t roff = size_t(bx) * n;
        const float* xr = pick(m.x, by) + roff;
        const float* wr = pick(m.w, by);
        float* yr = pick(m.y, by) + roff;
        QB* qr = pick(m.q, by) + size_t(bx) * (n / 32);
        if (n <= kNormHeld * bd) {   // the values read once and kept for the norm
            float v[kNormHeld];
            float ss = 0.0f;
#pragma unroll
            for (int h = 0; h < kNormHeld; ++h) {
                const int i = tid + h * bd;
                v[h] = 0.0f;
                if (i < n) {
                    v[h] = xr[i];
                    ss += v[h] * v[h];
                }
            }
            ss = block_sum(ss, part, it, bd);
            const float scale = rms_scale(ss, n, eps);
#pragma unroll
            for (int h = 0; h < kNormHeld; ++h) {
                const int i = tid + h * bd;
                if (i < n) {
                    const float yv = wr ? v[h] * scale * wr[i] : v[h] * scale;
                    yr[i] = yv;
                    q8_put(qr, i, yv);
                }
            }
            return;
        }
        float ss = 0.0f;
        for (int i = tid; i < n; i += bd) ss += xr[i] * xr[i];
        ss = block_sum(ss, part, it, bd);
        const float scale = rms_scale(ss, n, eps);
        for (int i = tid; i < n; i += bd) {
            const float yv = wr ? xr[i] * scale * wr[i] : xr[i] * scale;
            yr[i] = yv;
            q8_put(qr, i, yv);
        }
    });
}

void ink_norm_many_q8(const float* const* x, const float* const* w, float* const* y, void* const* q8, int count, int n,
                      float eps, void* stream) {
    ink_norm_many_q8_rows(x, w, y, q8, count, n, 1, eps, stream);
}

void ink_gate_norm_q8_rows(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                           const float* w, float* y, void* q8, int n, int rows, float eps, void* stream) {
    const int threads = sum_threads(n);
    if (n % 32 != 0 || threads != std::min(1024, std::max(threads, n)))   // add_rms_norm_q8_1's block is this one
        throw std::invalid_argument("ink_gate_norm_q8: not add_rms_norm_q8_1's block");
    if (rows <= 0) return;
    QB* qb = (QB*) q8;
    // ink_gate_kernel's values of row group x, then add_rms_q8() of them
    with_local(stream, grid(rows, 1, 1, threads), 32, [=](sycl::nd_item<3> it, float* part) {
        const int tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
        const size_t roff = size_t(it.get_group(2)) * n;
        const float* c_ = cur + roff;
        const float* m_ = msg + roff;
        const float* g_ = gain + roff;
        const float* f_ = forget + roff;
        float* o_ = out + roff;
        float* y_ = y + roff;
        QB* q_ = qb + size_t(it.get_group(2)) * (n / 32);
        if (n <= kNormHeld * bd) {   // the gated values kept for the norm
            float o[kNormHeld];
#pragma unroll
            for (int h = 0; h < kNormHeld; ++h) {
                const int i = tid + h * bd;
                o[h] = 0.0f;
                if (i < n) {
                    o[h] = gate_value(c_[i], m_[i], g_[i], f_[i]);
                    o_[i] = o[h];
                }
            }
            add_rms_q8_held(it, o, w, y_, q_, n, eps, part);
            return;
        }
        for (int i = tid; i < n; i += bd) o_[i] = gate_value(c_[i], m_[i], g_[i], f_[i]);
        add_rms_q8(it, o_, w, y_, q_, n, eps, part);
    });
}

void ink_gate_norm_q8(const float* cur, const float* msg, const float* gain, const float* forget, float* out,
                      const float* w, float* y, void* q8, int n, float eps, void* stream) {
    ink_gate_norm_q8_rows(cur, msg, gain, forget, out, w, y, q8, n, 1, eps, stream);
}

// ---- the loop controllers ----

void ink_cat_norm_set(const float* const* cur, const float* const* msg, float* const* out, int count, int n_embd,
                      int rows, void* stream) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_cat_norm_set: 1 to 3 pairs");
    if (rows <= 0) return;
    CatNormSet s{};
    for (int j = 0; j < count; ++j) {
        s.cur[j] = cur[j];
        s.msg[j] = msg[j];
        s.out[j] = out[j];
    }
    // a token's pair a work-group, group y the pair
    with_local(stream, grid(rows, count, 1, kCatThreads), kCatThreads / WARP, [=](sycl::nd_item<3> it, float* part) {
        const int by = (int) it.get_group(1), tid = (int) it.get_local_id(2), bd = (int) it.get_local_range(2);
        const float* cr = pick(s.cur, by);
        const float* mr = pick(s.msg, by);
        float* outp = pick(s.out, by);
        const size_t row = size_t(it.get_group(2)) * n_embd;
        float a, b;
        cat_squares(cr + row, mr + row, n_embd, tid, a, b);
        const float ia = cat_scale(block_sum(a, part, it, bd), n_embd);
        const float ib = cat_scale(block_sum(b, part, it, bd), n_embd);
        float* o = outp + 2 * row;
        for (int i = tid; i < n_embd; i += bd) {
            o[i] = cr[row + i] * ia;
            o[n_embd + i] = mr[row + i] * ib;
        }
    });
}

void ink_cat_norm(const float* cur, const float* msg, float* out, int n_embd, int rows, void* stream) {
    ink_cat_norm_set(&cur, &msg, &out, 1, n_embd, rows, stream);
}

void ink_set_fast_ctrl(bool on) { g_fast_ctrl = on ? 1 : 0; }

bool ink_ctrl_down(const float* const* cur, const float* const* msg, const void* const* down, float* const* ch,
                   int count, int n_embd, int rank, int rows, void* stream, bool bf16) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_ctrl_down: 1 to 3 controllers");
    if (sum_threads(2 * n_embd) != 1024) return false;   // gemv_set_kernel's block is another
    if (rows <= 0) return true;
    CtrlDown d{};
    for (int j = 0; j < count; ++j) {
        d.cur[j] = cur[j];
        d.msg[j] = msg[j];
        d.w[j] = down[j];
        d.y[j] = ch[j];
    }
    if (fast_ctrl_on()) {
        if (bf16) ctrl_down_fast<uint16_t>(d, n_embd, rank, count, rows, stream);
        else ctrl_down_fast<float>(d, n_embd, rank, count, rows, stream);
        return true;
    }
    static const bool down_rows_on = [] {
        const char* v = std::getenv("STRATA_INK_DOWN_ROWS");
        return v == nullptr || v[0] != '0';
    }();
    if (rows >= 2 && rows <= 8 && down_rows_on) {
        const auto go = [&](auto dummy_w) {
            using W = decltype(dummy_w);
            switch (rows) {
                case 2: ctrl_down_rows<W, 2>(d, n_embd, rank, count, stream); return;
                case 3: ctrl_down_rows<W, 3>(d, n_embd, rank, count, stream); return;
                case 4: ctrl_down_rows<W, 4>(d, n_embd, rank, count, stream); return;
                case 5: ctrl_down_rows<W, 5>(d, n_embd, rank, count, stream); return;
                case 6: ctrl_down_rows<W, 6>(d, n_embd, rank, count, stream); return;
                case 7: ctrl_down_rows<W, 7>(d, n_embd, rank, count, stream); return;
                default: ctrl_down_rows<W, 8>(d, n_embd, rank, count, stream); return;
            }
        };
        if (bf16) go(uint16_t{});
        else go(float{});
        return true;
    }
    if (bf16) ctrl_down<uint16_t>(d, n_embd, rank, count, rows, stream);
    else ctrl_down<float>(d, n_embd, rank, count, rows, stream);
    return true;
}

// HIP only on the host's side (lin_pair()'s hipblasSgemm bits): never taken here.
bool ink_ctrl_up_gate(const float*, const float*, const float*, const void*, const void*, float*, int, int, int, void*,
                      bool) {
    return false;
}

void ink_gate_set(const float* const* cur, const float* const* msg, const float* const* gain,
                  const float* const* forget, float* const* out, int count, size_t n, void* stream) {
    if (count < 1 || count > kSet) throw std::invalid_argument("ink_gate_set: 1 to 3 controllers");
    if (n == 0) return;
    GateSet s{};
    for (int j = 0; j < count; ++j) {
        s.cur[j] = cur[j];
        s.msg[j] = msg[j];
        s.gain[j] = gain[j];
        s.forget[j] = forget[j];
        s.out[j] = out[j];
    }
    s.count = count;
    // a value a thread, of every controller of the set: all its cur are read before an out is written
    plain(stream, grid(groups(n, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i >= n) return;
        float c[kSet] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < kSet; ++j)
            if (j < s.count) c[j] = s.cur[j][i];
#pragma unroll
        for (int j = 0; j < kSet; ++j)
            if (j < s.count) s.out[j][i] = gate_value(c[j], s.msg[j][i], s.gain[j][i], s.forget[j][i]);
    });
}

void ink_gate(const float* cur, const float* msg, const float* gain, const float* forget, float* out, size_t n,
              void* stream) {
    ink_gate_set(&cur, &msg, &gain, &forget, &out, 1, n, stream);
}

void ink_control3_gate_rows(const float* const* cur, const float* const* msg, const float* const* ch,
                            const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                            int rows, void* stream, int count, bool bf16) {
    if (rank >= 128) throw std::invalid_argument("ink_control3_gate: gemv_set() takes products this wide otherwise");
    if (count < 1 || count > 3) throw std::invalid_argument("ink_control3_gate: 1 to 3 controllers");
    if (rows <= 0) return;
    Control3 c{};
    c.count = count;
    for (int j = 0; j < count; ++j) {
        c.cur[j] = cur[j];
        c.msg[j] = msg[j];
        c.ch[j] = ch[j];
        c.gw[j] = gain_w[j];
        c.fw[j] = forget_w[j];
        c.out[j] = out[j];
    }
    if (bf16) control3_gate<uint16_t>(c, n, rank, rows, stream);
    else control3_gate<float>(c, n, rank, rows, stream);
}

void ink_control3_gate(const float* const* cur, const float* const* msg, const float* const* ch,
                       const void* const* gain_w, const void* const* forget_w, float* const* out, int n, int rank,
                       void* stream, int count, bool bf16) {
    ink_control3_gate_rows(cur, msg, ch, gain_w, forget_w, out, n, rank, 1, stream, count, bf16);
}

// ---- the short convolutions ----

void ink_conv_few(const InkConv& a, const InkConv& b, int channels, int heads, int taps, int rows, void* stream,
                  size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_few: 2 to 8 taps, 1 to 8 rows");
    InkConv ja = a, jb = b;   // ink_conv()'s norm, made on the host as it makes it
    ja.norm = 1.0f / std::sqrt((float) ((a.dyn ? 2 : 1) * taps + 1));
    jb.norm = 1.0f / std::sqrt((float) ((b.dyn ? 2 : 1) * taps + 1));
    // a channel a thread, job group y: ink_conv_kernel, ink_conv_snaps_kernel and ink_conv_state_kernel in turn, then
    // the stream's update ink_conv_add_kernel makes
    plain(stream, grid(groups(channels, 256), b.x ? 2 : 1, 1, 256), [=](sycl::nd_item<3> it) {
        const InkConv& j = it.get_group(1) ? jb : ja;
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        for (int t = 0; t < rows; ++t) {
            const size_t i = size_t(t) * channels + c;
            const float y = conv_value(j.x, j.state, j.w, j.dyn, channels, heads, taps, t, c, j.norm);
            j.out[i] = y;
            if (!j.acc) continue;
            if (j.mode == 0) {
                j.acc[i] = j.acc[i] + y * j.a;
            } else {
                if (j.mode == 1) j.keep[i] = j.acc[i];
                j.acc[i] = y;
            }
        }
        if (j.snap) conv_snaps(j.x, j.state, j.snap, snap_stride, snap_bits, channels, taps, c);
        conv_state_at(j.x, j.state, channels, taps, rows, c);
    });
}

void ink_conv(const float* x, float* state, const float* w, const float* dyn, float* out, int channels, int heads,
              int taps, int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv: 2 to 8 taps");
    if (rows <= 0) return;
    const float norm = 1.0f / std::sqrt((float) ((dyn ? 2 : 1) * taps + 1));
    if (rows <= kConvFew) {   // a window's
        InkConv j;
        j.x = x, j.state = state, j.w = w, j.dyn = dyn, j.out = out, j.snap = snap_bits ? snap : nullptr;
        ink_conv_few(j, InkConv{}, channels, heads, taps, rows, stream, snap_stride, snap_bits);
        return;
    }
    const size_t total = size_t(rows) * channels;
    plain(stream, grid(groups(total, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t idx = it.get_global_id(2);
        if (idx >= total) return;
        const int t = (int) (idx / channels), c = (int) (idx % channels);
        out[idx] = conv_value(x, state, w, dyn, channels, heads, taps, t, c, norm);
    });
    if (snap && snap_bits) {   // before the state is overwritten
        plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
            const int c = (int) it.get_global_id(2);
            if (c < channels) conv_snaps(x, state, snap, snap_stride, snap_bits, channels, taps, c);
        });
    }
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c < channels) conv_state_at(x, state, channels, taps, rows, c);
    });
}

void ink_conv_add(const float* x, float* state, const float* w, float* out, float* acc, float* keep, float a, int mode,
                  int channels, int taps, void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add: 2 to 8 taps");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c < channels) conv_add_at(x, state, w, out, acc, keep, a, mode, channels, taps, norm, c);
    });
}

void ink_conv_add_rows(const float* x, const InkStateRows& state, const float* w, float* out, float* acc, float* keep,
                       float a, int mode, int channels, int taps, int rows, void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_conv_add_rows: 2 to 8 taps");
    if (rows < 1 || rows > kInkRows) throw std::invalid_argument("ink_conv_add_rows: 1 to kInkRows tokens");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));   // ink_conv_add()'s
    const InkStateRows st = state;
    // token group y's channels, a row of them on, with its own state
    plain(stream, grid(groups(channels, 256), rows, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        const int r = (int) it.get_group(1);
        const size_t t = size_t(r) * channels;
        conv_add_at(x + t, pick(st.p, r), w, out + t, acc + t, keep ? keep + t : nullptr, a, mode, channels, taps, norm, c);
    });
}

void ink_moe_conv_add(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                      void* stream) {
    if (taps < 2 || taps > 8) throw std::invalid_argument("ink_moe_conv_add: 2 to 8 taps");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i >= channels) return;
        fo[i] = moe_sum_at(x, w, scale, ids, n_used, 0, channels, i);
        const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, 0, i, norm);
        out[i] = y;
        conv_state_at(fo, state, channels, taps, 1, i);
        acc[i] = acc[i] + y * a;
    });
}

void ink_moe_conv_add_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                           float* state, const float* cw, float* out, float* acc, float a, int channels, int taps,
                           int rows, void* stream, float* snap, size_t snap_stride, unsigned snap_bits) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_moe_conv_add_rows: 2 to 8 taps, 1 to 8 rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i >= channels) return;
        for (int t = 0; t < rows; ++t) {
            const size_t idx = size_t(t) * channels + i;
            fo[idx] = moe_sum_at(x, w, scale, ids, n_used, t * n_used, channels, i);
            const float y = conv_value(fo, state, cw, nullptr, channels, 1, taps, t, i, norm);
            out[idx] = y;
            acc[idx] = acc[idx] + y * a;
        }
        if (snap && snap_bits) conv_snaps(fo, state, snap, snap_stride, snap_bits, channels, taps, i);
        conv_state_at(fo, state, channels, taps, rows, i);
    });
}

void ink_moe_sum_rows(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      int channels, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = size_t(rows) * channels;
    plain(stream, grid(groups(total, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t idx = it.get_global_id(2);
        if (idx >= total) return;
        const int t = int(idx / channels), i = int(idx % channels);
        fo[idx] = moe_sum_at(x, w, scale, ids, n_used, t * n_used, channels, i);
    });
}

void ink_conv_state_update(const float* x, float* state, int channels, int taps, int rows, float* snap,
                           size_t snap_stride, unsigned snap_bits, void* stream) {
    if (taps < 2 || taps > 8 || rows < 1 || rows > kConvFew)
        throw std::invalid_argument("ink_conv_state_update: 2 to 8 taps, 1 to 8 rows");
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        if (snap && snap_bits) conv_snaps(x, state, snap, snap_stride, snap_bits, channels, taps, c);
        conv_state_at(x, state, channels, taps, rows, c);
    });
}

void ink_conv_state_update2(const float* x0, float* state0, float* snap0, int rows0, const float* x1, float* state1,
                            float* snap1, int rows1, int channels, int taps, size_t snap_stride, unsigned snap_bits,
                            void* stream) {
    if (taps < 2 || taps > 8 || rows0 < 1 || rows0 > kConvFew || rows1 < 1 || rows1 > kConvFew)
        throw std::invalid_argument("ink_conv_state_update2: 2 to 8 taps, 1 to 8 rows");
    plain(stream, grid(groups(channels, 256), 2, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        const bool one = it.get_group(1) != 0;
        const float* x = one ? x1 : x0;
        float* state = one ? state1 : state0;
        float* snap = one ? snap1 : snap0;
        const int rows = one ? rows1 : rows0;
        if (snap && snap_bits) conv_snaps(x, state, snap, snap_stride, snap_bits, channels, taps, c);
        conv_state_at(x, state, channels, taps, rows, c);
    });
}

void ink_conv_mix(const float* x, float* state, const float* w, float* ao, float* acc, float* keep, float a, int mode,
                  int taps, const InkStates& states, const float* query, int n_query, float* const* out, int n_embd,
                  const float* norm_w, float* norm_out, float eps, void* stream, void* q8, bool ffn) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_conv_mix: unsupported shape");
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_conv_mix: quantized norm requires norm_out and 32k width");
    const ConvMixArgs c = conv_mix_args(x, state, w, ao, acc, keep, a, mode, taps, states, query, n_query, out, norm_w,
                                        norm_out, eps, q8, ffn);
    by_mix(states.n, n_query, [&](auto ns, auto nq) {
        constexpr int NS = decltype(ns)::value, NQ = decltype(nq)::value;
        mix_launch(stream, 1, 1,
                   [=](sycl::nd_item<3> it, const MixLocal& L) { conv_mix<NS, NQ, false>(it, c, n_embd, L); });
    });
}

void ink_conv_mix_rows(const float* x, const float* state, const float* w, float* ao, float* acc, float* keep, float a,
                       int mode, int taps, const InkStates& states, const float* query, int n_query, float* const* out,
                       int n_embd, int rows, const float* norm_w, float* norm_out, float eps, void* stream, void* q8,
                       bool ffn) {
    if (rows <= 0) return;
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        rows > kConvFew || n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_conv_mix_rows: unsupported shape");
    if ((q8 || ffn) && (!norm_out || n_embd % 32 != 0 || (ffn && (!q8 || !norm_w))))
        throw std::invalid_argument("ink_conv_mix_rows: quantized norm requires norm_out and 32k width");
    const ConvMixArgs c = conv_mix_args(x, state, w, ao, acc, keep, a, mode, taps, states, query, n_query, out, norm_w,
                                        norm_out, eps, q8, ffn);
    by_mix(states.n, n_query, [&](auto ns, auto nq) {
        constexpr int NS = decltype(ns)::value, NQ = decltype(nq)::value;
        mix_launch(stream, (unsigned) rows, 1,
                   [=](sycl::nd_item<3> it, const MixLocal& L) { conv_mix<NS, NQ, true>(it, c, n_embd, L); });
    });
}

void ink_moe_conv_mix(const float* x, const float* w, const float* scale, const int* ids, int n_used, float* fo,
                      float* state, const float* cw, float* fc, float* acc, float a, int taps, const InkStates& states,
                      const float* query, int n_query, float* const* out, int n_embd, const float* norm_w,
                      float* norm_out, float eps, void* stream, void* q8) {
    if (states.n < 1 || states.n > InkStates::kMax || n_query < 1 || n_query > kQueries || taps < 2 || taps > 8 ||
        n_embd > kMixHeld * kMixThreads || sum_threads(n_embd) != kMixThreads)
        throw std::invalid_argument("ink_moe_conv_mix: unsupported shape");
    if (q8 && (!norm_out || n_embd % 32 != 0))
        throw std::invalid_argument("ink_moe_conv_mix: quantized norm requires norm_out and 32k width");
    MoeConvMixArgs c{};
    c.m = mix_args(states, query, n_query, out);
    c.m.norm_w = norm_w;
    c.m.norm_out = norm_out;
    c.m.eps = eps;
    c.m.q8 = (QB*) q8;
    c.m.ffn = 0;
    c.mx = x;
    c.mw = w;
    c.mscale = scale;
    c.mids = ids;
    c.fo = fo;
    c.state = state;
    c.cw = cw;
    c.fc = fc;
    c.acc = acc;
    c.a_scale = a;
    c.cnorm = 1.0f / std::sqrt((float) (taps + 1));
    c.n_used = n_used;
    c.taps = taps;
    by_mix(states.n, n_query, [&](auto ns, auto nq) {
        constexpr int NS = decltype(ns)::value, NQ = decltype(nq)::value;
        mix_launch(stream, 1, 1, [=](sycl::nd_item<3> it, const MixLocal& L) { moe_conv_mix<NS, NQ>(it, c, n_embd, L); });
    });
}

// ---- elementwise ----

void ink_mul_sigmoid(float* x, const float* gate, size_t n, void* stream) {
    if (n == 0) return;
    plain(stream, grid(groups(n, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i < n) x[i] *= 1.0f / (1.0f + sycl::exp(-gate[i]));
    });
}

void ink_softcap(float* logits, int n_keep, int n_all, int rows, float cap, void* stream) {
    if (rows <= 0) return;
    const size_t total = size_t(rows) * n_all;
    plain(stream, grid(groups(total, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t idx = it.get_global_id(2);
        if (idx >= total) return;
        logits[idx] = (int) (idx % n_all) < n_keep ? cap * sycl::tanh(logits[idx] / cap)
                                                   : -std::numeric_limits<float>::infinity();
    });
}

void ink_loopcd_extrap(float* dst, const float* ref, float omega, size_t n, void* stream) {
    if (n == 0 || omega == 0.0f) return;
    plain(stream, grid(groups(n, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const size_t i = it.get_global_id(2);
        if (i < n) {
            const float v = dst[i];
            dst[i] = v + omega * (v - ref[i]);
        }
    });
}

void ink_defer_add(const float* def, float* dst, const float* prev_w, float* prev_state, float* prev_snap,
                   size_t snap_stride, unsigned snap_bits, int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kConvFew || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add: 2 to 8 taps, 1 to 8 rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        if (!prev_w) {
            for (int t = 0; t < rows; ++t) {
                const size_t idx = size_t(t) * channels + c;
                dst[idx] += def[idx];
            }
            return;
        }
        float w_c[8], d_t[8];
        for (int j = 0; j < taps; ++j) w_c[j] = prev_w[size_t(c) * taps + j];
        for (int t = 0; t < rows; ++t) d_t[t] = def[size_t(t) * channels + c];
        for (int t = 0; t < rows; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < taps && k <= t; ++k) acc += d_t[t - k] * w_c[taps - 1 - k];
            dst[size_t(t) * channels + c] += (d_t[t] + acc) * norm;
        }
        const int keep = taps - 1;
        if (prev_state) {
            for (int k = 0; k < keep; ++k) {
                const int u = rows - keep + k;
                if (u >= 0) prev_state[size_t(k) * channels + c] += d_t[u];
            }
        }
        if (prev_snap && snap_bits) {
            int sidx = 0;
            for (unsigned b = snap_bits; b; b &= b - 1, ++sidx) {
                const int r_snap = ffs1(b);
                float* sp = prev_snap + size_t(sidx) * snap_stride;
                for (int k = 0; k < keep; ++k) {
                    const int u = r_snap - keep + k;
                    if (u >= 0) sp[size_t(k) * channels + c] += d_t[u];
                }
            }
        }
    });
}

void ink_defer_add_rows(const float* def, float* dst, const float* prev_w, const InkStateRows& prev_state,
                        int channels, int taps, int rows, void* stream) {
    if (rows < 1 || rows > kInkRows || taps < 2 || taps > 8)
        throw std::invalid_argument("ink_defer_add_rows: 2 to 8 taps, 1 to kInkRows rows");
    const float norm = 1.0f / std::sqrt((float) (taps + 1));
    const InkStateRows ps = prev_state;
    plain(stream, grid(groups(channels, 256), rows, 1, 256), [=](sycl::nd_item<3> it) {
        const int c = (int) it.get_global_id(2);
        if (c >= channels) return;
        const int t = (int) it.get_group(1);
        const size_t idx = size_t(t) * channels + c;
        const float d = def[idx];
        if (!prev_w) {
            dst[idx] += d;
            return;
        }
        const float y = d * (1.0f + prev_w[size_t(c) * taps + (taps - 1)]) * norm;
        dst[idx] += y;
        if (float* pt = pick(ps.p, t)) pt[size_t(taps - 2) * channels + c] += d;
    });
}

// ---- the experts' activation (SiTU) ----

void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float lb, void* stream, void* q8,
               const ExpertScales* scales) {
    if (rows <= 0) return;
    if (q8 && n % 32 != 0) throw std::invalid_argument("situ_rows: quantized rows of a multiple of 32");
    const ExpertScales s = scales ? *scales : ExpertScales{};
    QB* qb = (QB*) q8;
    // with q8: the rows also quantized, back to back as one vector (n a multiple of 32: a sub-group's values are a
    // block, and a work-group of 256 never spans two rows' blocks)
    plain(stream, grid(groups(n, 256), rows, 1, 256), [=](sycl::nd_item<3> it) {
        const int i = (int) it.get_global_id(2);
        if (i >= n) return;
        const int r = (int) it.get_group(1);
        const float* row = gate_up + size_t(r) * 2 * n;
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : pick(s.e, r);
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        const float g = row[i] * sg;
        float u = row[n + i] * su;
        if (lb > 0.0f) u = lb * sycl::tanh(u / lb);
        const float h = beta * sycl::tanh(g / beta) / (1.0f + sycl::exp(-g)) * u;
        out[size_t(r) * n + i] = h;
        if (qb) q8_put(qb, (int) (size_t(r) * n + i), h);
    });
}

// route_rows()'s gate 5 (basic.cpp hands it here): Inkling 2's sigmoid, as CUDA's route_kernel and Inkling2::route_by()
// take it.  Each gate is 1 / (1 + e^-x) with the exponential in double rounded to a float and the division rounded
// once; the pick is gate + bias (the 8 largest, ties to the lower expert); the weights are the gates over their sum plus
// 1e-20, rounded once.  On the Arc B390 float(sycl::exp(double)) in a kernel came out at a float's accuracy (7135 of
// 16384 weights an ulp off the host's in poly_sycl_inkling2), and at icpx's default model the compiler dropped a
// conversion's rounding as well (a pragma does not change that).  So this file, at -fp-model=precise, and an
// exponential and divisions of its own made of fma, products by powers of two and exact remainders.
namespace {
inline double gate5_exp(double y) {   // e^y to about an ulp of a double, for a float's range
    if (y > 200.0) return std::numeric_limits<double>::infinity();
    if (y < -200.0) return 0.0;
    const double k = sycl::rint(y * 1.4426950408889634);
    double r = sycl::fma(-k, 6.93147180559945286227e-01, y);
    r = sycl::fma(-k, 2.31904681384629955842e-17, r);   // |r| <= ln 2 / 2
    double e = 1.0 / 6227020800.0;                       // Taylor to r^13 / 13!: under 1e-17 of e^r there
    e = sycl::fma(e, r, 1.0 / 479001600.0);
    e = sycl::fma(e, r, 1.0 / 39916800.0);
    e = sycl::fma(e, r, 1.0 / 3628800.0);
    e = sycl::fma(e, r, 1.0 / 362880.0);
    e = sycl::fma(e, r, 1.0 / 40320.0);
    e = sycl::fma(e, r, 1.0 / 5040.0);
    e = sycl::fma(e, r, 1.0 / 720.0);
    e = sycl::fma(e, r, 1.0 / 120.0);
    e = sycl::fma(e, r, 1.0 / 24.0);
    e = sycl::fma(e, r, 1.0 / 6.0);
    e = sycl::fma(e, r, 0.5);
    e = sycl::fma(e, r, 1.0);
    e = sycl::fma(e, r, 1.0);
    return e * sycl::bit_cast<double>(uint64_t(int64_t(k) + 1023) << 52);   // times 2^k, exact
}
// a / b rounded once (a >= 0, b > 0, both finite): the float nearest the quotient.  The first guess may be a float
// division (the compiler takes float(double(a) / double(b)) for one, rightly, as the two are the same in IEEE), which
// the device rounds to within 2.5 ulps (OpenCL's bound); of the 7 floats around it the one with the least remainder
// wins, ties to the even one.
inline float gate5_div(float a, float b) {
    const float q = a / b;
    const uint32_t u = sycl::bit_cast<uint32_t>(q);
    float best = q;
    double best_r = sycl::fabs(double(a) - double(q) * double(b));   // exact: a float's product with a float in a double
    for (int s = -3; s <= 3; ++s) {
        const uint32_t v = u + uint32_t(s);
        if (s == 0 || (v & 0x7f800000u) == 0x7f800000u) continue;      // q itself; past the largest float
        const float c = sycl::bit_cast<float>(v);
        const double r = sycl::fabs(double(a) - double(c) * double(b));
        if (r < best_r || (r == best_r && (v & 1u) == 0u)) best = c, best_r = r;
    }
    return best;
}
inline float gate5_sigmoid(float x) {
    if ((sycl::bit_cast<uint32_t>(x) & 0x7fffffffu) > 0x7f800000u) return x;   // NaN stays NaN
    const float t = 1.0f + float(gate5_exp(-double(x)));
    if ((sycl::bit_cast<uint32_t>(t) & 0x7f800000u) == 0x7f800000u) return 0.0f;   // 1 / (1 + inf)
    return gate5_div(1.0f, t);
}
template <int PER>
void route_gate5_launch(const float* logits, int n_expert, int n_used, int rows, float in_scale, const float* bias,
                        const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) {
    const unsigned wg = unsigned((size_t(rows) * WARP + 255) / 256);
    q(stream).parallel_for(grid(wg, 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int row = int(it.get_global_id(2)) / WARP, lane = int(it.get_global_id(2)) % WARP;
        if (row >= rows) return;   // whole sub-groups
        const float* lg = logits + size_t(row) * n_expert;
        const float ninf = -std::numeric_limits<float>::infinity();
        float p[PER], pick[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            if (e < n_expert) {
                const float x = lg[e] * in_scale;
                p[k] = gate5_sigmoid(x);
                pick[k] = p[k] + (bias ? bias[e] : 0.0f);
                // as route_launch(): a NaN or -inf pick goes last with weight 0 (on the bits)
                const uint32_t u = sycl::bit_cast<uint32_t>(pick[k]);
                if ((u & 0x7fffffffu) > 0x7f800000u || u == 0xff800000u) pick[k] = -FLT_MAX, p[k] = 0.0f;
            } else {
                p[k] = ninf, pick[k] = ninf;
            }
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = ninf;
            int at = n_expert;
#pragma unroll
            for (int k = 0; k < PER; ++k)
                if (pick[k] > best) best = pick[k], at = lane + k * WARP;
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) {
                const float b = shfl_xor(best, o);
                const int a = shfl_xor(at, o);
                if (b > best || (b == best && a < at)) best = b, at = a;
            }
            if (at >= n_expert) at = j < n_expert ? j : 0;   // (more picks than experts)
            float pw = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k)
                if (lane + k * WARP == at) pw = p[k], pick[k] = ninf;
            pw = shfl(pw, at % WARP);
            if ((sycl::bit_cast<uint32_t>(pw) & 0x7f800000u) == 0x7f800000u) pw = 0.0f;   // NaN or an infinity
            sum += pw;
            if (lane == j) mine = pw, my_id = at;
        }
        if (lane >= n_used) return;
        float v = mine;
        if (norm) v = gate5_div(v, sum + 1e-20f);
        if (escale) v *= escale[my_id];
        if (w_scale != 0.0f) v *= w_scale;
        ids[size_t(row) * n_used + lane] = my_id;
        w[size_t(row) * n_used + lane] = v;
    });
}
}  // namespace

void route_rows_gate5(const float* logits, int n_expert, int n_used, int rows, float in_scale, const float* bias,
                      const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) {
    if (n_expert <= 2 * WARP) route_gate5_launch<2>(logits, n_expert, n_used, rows, in_scale, bias, escale, norm, w_scale, ids, w, stream);
    else if (n_expert <= 4 * WARP) route_gate5_launch<4>(logits, n_expert, n_used, rows, in_scale, bias, escale, norm, w_scale, ids, w, stream);
    else if (n_expert <= 8 * WARP) route_gate5_launch<8>(logits, n_expert, n_used, rows, in_scale, bias, escale, norm, w_scale, ids, w, stream);
    else route_gate5_launch<16>(logits, n_expert, n_used, rows, in_scale, bias, escale, norm, w_scale, ids, w, stream);
}

}  // namespace strata::poly
