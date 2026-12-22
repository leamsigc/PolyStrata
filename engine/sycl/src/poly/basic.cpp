// engine/sycl/src/poly/basic.cpp - the float kernels of include/strata/poly/kernels.hpp that
// a qwen35moe decode step runs (norms, small products, rotary embedding, the gated delta net, attention over an fp16
// or Q8_0 cache, activations, copies), on SYCL.  Each is a translation of src/poly/kernels.cu's kernel of the same
// name, a CUDA block a work-group and a warp a sub-group of 32, with the sums in the same order, except attend(),
// which is a flash-decoding kernel of its own (see there).
#include "dev.hpp"
#include "q4_split_view.hpp"

#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

// a launch whose work-groups need `floats` floats of local memory (CUDA's __shared__ float part[...])
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(floats), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, part.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

inline float ldw(const float* w, size_t i) { return w[i]; }
inline float ldw(const uint16_t* w, size_t i) { return bf16_to_float(w[i]); }

// gemv() for up to kGemvRows tokens a work-group, each weight read once for them: each token's sum the same products
// added in the same order (a thread's, then block_sum()), so the same bits.  A window of guesses read the matrix again
// for every token otherwise.  On an Arc B390, 5 tokens: 64 x 2304 53.4 -> 16.9 us, 2304 x 64 36.5 -> 29.8 us,
// 2304 x 128 69.5 -> 56.6 us (4 a work-group; 8 was slower for few outputs, 2 for many).
constexpr int kGemvRows = 4;
template <class W>
void gemv_rows(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    const int threads = n_in >= 128 ? sum_threads(n_in) : 32;
    with_local(stream, grid(n_out, (rows + kGemvRows - 1) / kGemvRows, 1, threads), 32, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int o = c.bx();
        const int tok0 = c.by() * kGemvRows, nr = rows - tok0 < kGemvRows ? rows - tok0 : kGemvRows;
        const W* wr = w + size_t(o) * n_in;
        const size_t x_tok = size_t(n_out / rows_per_x) * n_in;
        const float* x0 = x + (size_t(tok0) * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
        float acc[kGemvRows] = {};
        for (int i = c.tx(); i < n_in; i += c.dx()) {
            const float wv = ldw(wr, i);
#pragma unroll
            for (int t = 0; t < kGemvRows; ++t)
                if (t < nr) acc[t] += wv * x0[size_t(t) * x_tok + i];
        }
#pragma unroll
        for (int t = 0; t < kGemvRows; ++t)
            if (t < nr) {
                const float s = block_sum(acc[t], part, it, c.dx());
                if (c.tx() == 0) y[size_t(tok0 + t) * n_out + o] = s;
            }
    });
}

// One token's gemv() with a sub-group of 32 an output, 8 outputs a work-group, and no local memory or barrier; with two
// matrices (gemv_pair()) both in one launch, the second's outputs after the first's.  The sums are gemv()'s: gemv() has
// T threads an output (32 or sum_threads(n_in)), thread t adds w[i] * x[i] for i = t, t + T, ... and block_sum() then
// adds each warp's warp_sum() of those, warp 0 first.  Here lane l keeps thread 32 v + l's sum in acc[v] for each of
// the T / 32 warps v and adds their warp_sum()s in the same order, so every output has gemv()'s bits.  gemv() spends
// a work-group of up to 1,024 items and two barriers on an output: Qwen4's router (2048 x 256, BF16) took 19.5 us a
// launch on an Arc B390, against 9.2 us to read its weights.  STRATA_SYCL_GEMV_SG=0 runs gemv() (read at each call).
bool gemv_sg_on() {
    const char* v = std::getenv("STRATA_SYCL_GEMV_SG");
    return !(v && v[0] == '0');
}
constexpr int kSgOuts = 8;
template <class W, int NW>
void gemv_sg_nw(const W* w1, const W* w2, const float* x, float* y1, float* y2, int n_in, int n1, int n2, int per1,
                int per2, void* stream) {
    const int all = n1 + n2;
    const size_t items = size_t((all + kSgOuts - 1) / kSgOuts) * kSgOuts * WARP;
    q(stream).parallel_for(sycl::nd_range<1>(items, kSgOuts * WARP), [=](sycl::nd_item<1> it) STRATA_SG32 {
        const auto sg = it.get_sub_group();
        const int o = int(it.get_group(0)) * kSgOuts + int(sg.get_group_linear_id());
        if (o >= all) return;   // a whole sub-group: nothing below waits for another
        const int lane = int(sg.get_local_linear_id());
        const bool second = o >= n1;
        const int oo = second ? o - n1 : o;
        const W* wr = (second ? w2 : w1) + size_t(oo) * n_in;
        const float* xr = x + size_t(oo / (second ? per2 : per1)) * n_in;
        constexpr int T = NW * WARP;
        float acc[NW];
#pragma unroll
        for (int v = 0; v < NW; ++v) acc[v] = 0.0f;
        for (int base = 0; base < n_in; base += T)
#pragma unroll
            for (int v = 0; v < NW; ++v) {
                const int i = base + v * WARP + lane;
                if (i < n_in) acc[v] += ldw(wr, i) * xr[i];
            }
        float s = 0.0f;
#pragma unroll
        for (int v = 0; v < NW; ++v) s += warp_sum(acc[v]);
        if (lane == 0) (second ? y2 : y1)[oo] = s;
    });
}
// false where gemv()'s thread count has no instance here (it is 32, 128, 256, 512 or 1,024)
template <class W>
bool gemv_sg(const W* w1, const W* w2, const float* x, float* y1, float* y2, int n_in, int n1, int n2, int per1,
             int per2, void* stream) {
    if (n1 + n2 <= 0 || n_in <= 0 || !gemv_sg_on()) return false;
    switch (n_in >= 128 ? sum_threads(n_in) : 32) {
        case 32: gemv_sg_nw<W, 1>(w1, w2, x, y1, y2, n_in, n1, n2, per1, per2, stream); return true;
        case 128: gemv_sg_nw<W, 4>(w1, w2, x, y1, y2, n_in, n1, n2, per1, per2, stream); return true;
        case 256: gemv_sg_nw<W, 8>(w1, w2, x, y1, y2, n_in, n1, n2, per1, per2, stream); return true;
        case 512: gemv_sg_nw<W, 16>(w1, w2, x, y1, y2, n_in, n1, n2, per1, per2, stream); return true;
        case 1024: gemv_sg_nw<W, 32>(w1, w2, x, y1, y2, n_in, n1, n2, per1, per2, stream); return true;
        default: return false;
    }
}

// gemv_sg_nw() for R tokens of a window at once, each weight read once for them: token t's sums are gemv_sg_nw()'s
// (lane l keeps thread 32 v + l's sum in acc[t][v], then the warp_sum()s added v = 0 first), so gemv()'s bits, as
// gemv_rows() gives them, without its work-group of up to 1,024 items, local memory and barriers a token.  Work-groups'
// second index: the window's tokens R at a time.  STRATA_SYCL_GEMV_SG=0 runs gemv_rows().
template <class W, int NW, int R>
void gemv_sg_rows_nw(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    const size_t items = size_t((n_out + kSgOuts - 1) / kSgOuts) * kSgOuts * WARP;
    const unsigned tgroups = unsigned((rows + R - 1) / R);
    q(stream).parallel_for(sycl::nd_range<2>(sycl::range<2>(tgroups, items), sycl::range<2>(1, kSgOuts * WARP)),
                           [=](sycl::nd_item<2> it) STRATA_SG32 {
        const auto sg = it.get_sub_group();
        const int o = int(it.get_group(1)) * kSgOuts + int(sg.get_group_linear_id());
        if (o >= n_out) return;
        const int lane = int(sg.get_local_linear_id());
        const int tok0 = int(it.get_group(0)) * R, nr = sycl::min(R, rows - tok0);
        const W* wr = w + size_t(o) * n_in;
        const size_t x_tok = size_t(n_out / rows_per_x) * n_in;
        const float* x0 = x + (size_t(tok0) * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
        constexpr int T = NW * WARP;
        float acc[R][NW];
#pragma unroll
        for (int t = 0; t < R; ++t)
#pragma unroll
            for (int v = 0; v < NW; ++v) acc[t][v] = 0.0f;
        for (int base = 0; base < n_in; base += T)
#pragma unroll
            for (int v = 0; v < NW; ++v) {
                const int i = base + v * WARP + lane;
                if (i < n_in) {
                    const float wv = ldw(wr, i);
#pragma unroll
                    for (int t = 0; t < R; ++t)
                        if (t < nr) acc[t][v] += wv * x0[size_t(t) * x_tok + i];
                }
            }
#pragma unroll
        for (int t = 0; t < R; ++t)
            if (t < nr) {
                float s = 0.0f;
#pragma unroll
                for (int v = 0; v < NW; ++v) s += warp_sum(acc[t][v]);
                if (lane == 0) y[size_t(tok0 + t) * n_out + o] = s;
            }
    });
}
template <class W>
bool gemv_sg_rows(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    if (n_out <= 0 || n_in <= 0 || !gemv_sg_on()) return false;
    switch (n_in >= 128 ? sum_threads(n_in) : 32) {
        case 32: gemv_sg_rows_nw<W, 1, 4>(w, x, y, n_in, n_out, rows_per_x, rows, stream); return true;
        case 128: gemv_sg_rows_nw<W, 4, 4>(w, x, y, n_in, n_out, rows_per_x, rows, stream); return true;
        case 256: gemv_sg_rows_nw<W, 8, 4>(w, x, y, n_in, n_out, rows_per_x, rows, stream); return true;
        case 512: gemv_sg_rows_nw<W, 16, 4>(w, x, y, n_in, n_out, rows_per_x, rows, stream); return true;
        case 1024: gemv_sg_rows_nw<W, 32, 2>(w, x, y, n_in, n_out, rows_per_x, rows, stream); return true;
        default: return false;
    }
}

template <class W>
void gemv(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    // Which way, by the outputs (all give gemv()'s bits).  On an Arc B390, weights from DRAM: a sub-group an output reads
    // a wide matrix faster (2048 x 8192 BF16: one token 459 -> 327 us, two 645 -> 433), but leaves few outputs to few
    // sub-groups (2048 x 1: 4.0 -> 19.5 us; 2048 x 128 BF16: 11.2 -> 13.7) and, a window's tokens 4 a work-group, loses
    // to gemv_rows() below 2048 outputs (2048 x 512 BF16, 2 tokens: 47.5 against 50.9 us).
    static const bool pick = [] { const char* e = std::getenv("STRATA_SYCL_GEMV_PICK"); return !(e && e[0] == '0'); }();
    if (rows > 1) {
        if (pick && n_out >= 2048 && gemv_sg_rows(w, x, y, n_in, n_out, rows_per_x, rows, stream)) return;
        return gemv_rows(w, x, y, n_in, n_out, rows_per_x, rows, stream);
    }
    if (rows == 1 && (n_out >= 256 || !pick) &&
        gemv_sg(w, (const W*) nullptr, x, y, (float*) nullptr, n_in, n_out, 0, rows_per_x, 1, stream))
        return;
    const int threads = n_in >= 128 ? sum_threads(n_in) : 32;
    with_local(stream, grid(n_out, rows, 1, threads), 32, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int o = c.bx();
        const size_t tok = c.by();
        const W* wr = w + size_t(o) * n_in;
        const float* xr = x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
        float acc = 0.0f;
        for (int i = c.tx(); i < n_in; i += c.dx()) acc += ldw(wr, i) * xr[i];
        acc = block_sum(acc, part, it, c.dx());
        if (c.tx() == 0) y[tok * n_out + o] = acc;
    });
}

void rms_rows(const float* x, const float* w, float* y, int n, int rows, float eps, int y_stride, void* stream) {
    with_local(stream, grid(rows, 1, 1, sum_threads(n)), 32, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const float* xr = x + size_t(c.bx()) * n;
        float* yr = y + size_t(c.bx()) * y_stride;
        float ss = 0.0f;
        for (int i = c.tx(); i < n; i += c.dx()) ss += xr[i] * xr[i];
        ss = block_sum(ss, part, it, c.dx());
        const float scale = 1.0f / sycl::sqrt(ss / float(n) + eps);
        for (int i = c.tx(); i < n; i += c.dx()) yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
    });
}

}  // namespace

// ---- products

int sum_threads(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

// The SYCL build has no BLAS handle on the decode path; a prompt batch's products (gemm_f32, dsa_attend) are not
// ported yet and say so.  A non-null token keeps the callers' checks happy.
void* blas_create(void* stream) { return stream ? stream : reinterpret_cast<void*>(uintptr_t(1)); }
void blas_destroy(void*) {}

void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}
void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}
// one token: one launch of gemv_sg() for both; otherwise two launches of gemv's kernel.  An output's sum is the same
// as CUDA's pair kernel gives it either way.
void gemv_pair(int type, const void* w1, const void* w2, const float* x, float* y1, float* y2, int n_in, int n_out1,
               int n_out2, int rows, void* stream) {
    if (rows == 1 && (type == 1 ? gemv_sg((const uint16_t*) w1, (const uint16_t*) w2, x, y1, y2, n_in, n_out1, n_out2,
                                          n_out1, n_out2, stream)
                                : gemv_sg((const float*) w1, (const float*) w2, x, y1, y2, n_in, n_out1, n_out2, n_out1,
                                          n_out2, stream)))
        return;
    if (type == 1) {
        gemv((const uint16_t*) w1, x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv((const uint16_t*) w2, x, y2, n_in, n_out2, n_out2, rows, stream);
    } else {
        gemv((const float*) w1, x, y1, n_in, n_out1, n_out1, rows, stream);
        gemv((const float*) w2, x, y2, n_in, n_out2, n_out2, rows, stream);
    }
}
void gemv_set(const float* const* w, const float* const* x, float* const* y, const int* n_out, int count, int n_in,
              int rows, void* stream) {
    for (int m = 0; m < count; ++m) gemv(w[m], x[m], y[m], n_in, n_out[m], n_out[m], rows, stream);
}

// ---- norms

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    rms_rows(x, w, y, n, rows, eps, y_stride ? y_stride : n, stream);
}
void rms_norm_many(const float* const* x, const float* const* w, float* const* y, int count, int n, int rows, float eps,
                   void* stream) {
    for (int k = 0; k < count; ++k) rms_rows(x[k], w[k], y[k], n, rows, eps, n, stream);
}

// ---- caches

void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream) {
    const size_t all = size_t(n) * rows;
    uint16_t* dst = cache + size_t(pos) * n;
    q(stream).parallel_for(sycl::range<1>(all), [=](sycl::id<1> i) { dst[i] = float_to_half(x[i]); });
}
void store_f16_at(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring, void* stream) {
    const size_t all = size_t(n) * rows;
    q(stream).parallel_for(sycl::range<1>(all), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const long long row = ring > 0 ? (*at + (long long) (i / n)) % ring : *at + (long long) (i / n);
        cache[size_t(row) * n + i % n] = float_to_half(x[i]);
    });
}

// ---- elementwise

void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream) {
    q(stream).parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
        const float g = sycl::fmin(gate[i], limit);
        const float u = sycl::fmin(sycl::fmax(up[i], -limit), limit);
        out[i] = g / (1.0f + sycl::exp(-g)) * u;
    });
}

void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales) {
    ExpertScales s = scales ? *scales : ExpertScales{};
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
        const int r = (int) id[0], i = (int) id[1];
        const float* row = gate_up + size_t(r) * 2 * n;
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : s.e[r];
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        const float g = sycl::fmin(row[i] * sg, limit);
        const float u = sycl::fmin(sycl::fmax(row[n + i] * su, -limit), limit);
        out[size_t(r) * n + i] = g / (1.0f + sycl::exp(-g)) * u;
    });
}

// swiglu_clamp_rows' values quantized where they are made: a sub-group of 32 holds one q8_1 block and writes the
// bytes native_quantize_q8_1() (mmvq.cpp's quantize_one()) gives the float row
void swiglu_clamp_q8_rows(const float* gate_up, void* q8, int n, int rows, float limit, void* stream,
                          const ExpertScales* scales) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("swiglu_clamp_q8_rows: requires n % 32 == 0");
    struct QB {
        sycl::half2 ds;
        int8_t qs[32];
    };
    static_assert(sizeof(QB) == 36, "q8_1 block");
    QB* y = (QB*) q8;
    ExpertScales s = scales ? *scales : ExpertScales{};
    const unsigned per = 256, gx = unsigned((n + per - 1) / per);
    q(stream).parallel_for(grid(gx, unsigned(rows), 1, per), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu c{it};
        const int i = c.bx() * c.dx() + c.tx();
        if (i >= n) return;   // n % 32 == 0: a sub-group is all in or all out
        const int r = c.by();
        const float* row = gate_up + size_t(r) * 2 * n;
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : pick(s.e, r);   // pick(): no private copy of e[] (dev.hpp)
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        const float g = sycl::fmin(row[i] * sg, limit);
        const float u = sycl::fmin(sycl::fmax(row[n + i] * su, -limit), limit);
        const float h = g / (1.0f + sycl::exp(-g)) * u;
        const float amax = warp_max(sycl::fabs(h));
        const float sum = warp_sum(h);
        constexpr float kHalfMax = 65504.0f;
        const auto finite = [](float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; };
        const float d = finite(amax / 127.0f);
        int8_t qv = 0;
        if (amax != 0.0f) {
            const float rr = sycl::round(h / d);
            qv = (int8_t) (rr > 127.0f ? 127.0f : rr < -127.0f ? -127.0f : rr);
        }
        const size_t idx = size_t(r) * n + i;
        y[idx >> 5].qs[idx & 31] = qv;
        if ((idx & 31) == 0) y[idx >> 5].ds = sycl::half2(sycl::half(finite(d)), sycl::half(finite(sum)));
    });
}

void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    q(stream).parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) { acc[i] = add ? acc[i] + x[i] * a : x[i] * a; });
}

// pieces[0..n) copied by the card's threads, 16 bytes a work-item (stage(): an expert's bytes from the mapped mirror in
// host memory, which the card reads over the bus).  Four work-groups a piece, up to 1024 pieces a launch row, as CUDA's.
void gather_pieces(const GatherPiece* pieces, int n, void* stream) {
    if (n <= 0) return;
    const int rows = n < 1024 ? n : 1024;
    q(stream).parallel_for(sycl::nd_range<2>({size_t(rows), 4 * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
        for (int i = (int) it.get_group(0); i < n; i += rows) {
            const auto* src = static_cast<const sycl::uint4*>(pieces[i].src);
            auto* dst = static_cast<sycl::uint4*>(pieces[i].dst);
            const unsigned long long n16 = pieces[i].bytes / 16, step = 4 * 256;
            for (unsigned long long k = it.get_global_id(1); k < n16; k += step) dst[k] = src[k];
        }
    });
}
void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    const auto* a = static_cast<const uint32_t*>(x0);
    const auto* b = static_cast<const uint32_t*>(x1);
    auto* ya = static_cast<uint32_t*>(y0);
    auto* yb = static_cast<uint32_t*>(y1);
    if (n0 + n1 <= 0) return;
    q(stream).parallel_for(sycl::range<1>(size_t(n0 + n1)), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        if (i < n0) ya[i] = a[i];
        else yb[i - n0] = b[i - n0];
    });
}
void copy3(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, const void* x2, void* y2, int n2,
           void* stream) {
    copy2(x0, y0, n0, x1, y1, n1, stream);
    copy2(x2, y2, n2, nullptr, nullptr, 0, stream);
}

void add_scaled(const ScaledRows& rows, int count, int n, void* stream) {
    const ScaledRows r = rows;
    q(stream).parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        for (int k = 0; k < count; ++k) r.acc[k][i] = r.acc[k][i] + r.x[k][i] * r.w[k];
    });
}

void add_bias(const float* b, float* acc, int n, int rows, void* stream) {
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)),
                           [=](sycl::id<2> id) { acc[id[0] * n + id[1]] += b[id[1]]; });
}

void mul_sigmoid(float* acc, const float* g, int n, int rows, int g_stride, bool one_gate, void* stream) {
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
        const size_t r = id[0], i = id[1];
        acc[r * n + i] *= sigmoid(g[r * g_stride + (one_gate ? 0 : i)]);
    });
}

// ---- rotary embedding

void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq,
                    const int32_t* axes, int sections, const long long* at) {
    const long long p0 = (long long) pos;
    with_local(stream, grid(rows * heads, 1, 1, dim >= 256 ? 256 : 128), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const float* xr = x + size_t(c.bx()) * x_stride;
        float* yr = y + size_t(c.bx()) * dim;
        // eps < 0 skips per-head RMSNorm; n_rot < 0 rotates adjacent pairs (2j, 2j+1) (LLAMA_ROPE_TYPE_NORM).
        float scale = 1.0f;
        if (eps >= 0.0f) {
            float ss = 0.0f;
            for (int i = c.tx(); i < dim; i += c.dx()) ss += xr[i] * xr[i];
            ss = block_sum(ss, part, it, c.dx());
            scale = 1.0f / sycl::sqrt(ss / float(dim) + eps);
        }
        const int tok = c.bx() / heads;
        const float own = float((at ? *at : p0) + tok);
        const bool norm_pair = n_rot < 0;
        const int rot = norm_pair ? -n_rot : n_rot;
        const int half = rot / 2;
        for (int i = c.tx(); i < dim; i += c.dx()) {
            if (i >= rot) {
                yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
                continue;
            }
            const int j = norm_pair ? (i >> 1) : (i < half ? i : i - half);
            const bool first = norm_pair ? ((i & 1) == 0) : (i < half);
            const int i0 = norm_pair ? (2 * j) : j;
            const int i1 = norm_pair ? (2 * j + 1) : (j + half);
            const float p = axes ? float(axes[size_t(tok) * 3 + (j % sections) % 3]) : own;
            const float turn = p * sycl::pow(theta_scale, float(j));
            const float theta = freq ? turn / freq[j] : turn;
            const float x0 = w ? xr[i0] * scale * w[i0] : xr[i0] * scale;
            const float x1 = w ? xr[i1] * scale * w[i1] : xr[i1] * scale;
            yr[i] = first ? x0 * sycl::cos(theta) - x1 * sycl::sin(theta)
                          : x0 * sycl::sin(theta) + x1 * sycl::cos(theta);
        }
    });
}

// ---- sampling

void likeliest_rows(const float* logits, int n, int rows, Likeliest* out, void* stream) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(32), h);
        sycl::local_accessor<int, 1> first(sycl::range<1>(32), h);
        h.parallel_for(grid(rows, 1, 1, 1024), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const float* x = logits + size_t(c.bx()) * n;
            float* pp = part.get_multi_ptr<sycl::access::decorated::no>().get();
            float m = -std::numeric_limits<float>::infinity();
            for (int i = c.tx(); i < n; i += c.dx()) m = sycl::fmax(m, x[i]);
            m = warp_max(m);
            if ((c.tx() & 31) == 0) pp[c.tx() >> 5] = m;
            sync_block(it);
            m = pp[0];
            for (int k = 1; k < c.dx() / WARP; ++k) m = sycl::fmax(m, pp[k]);
            sync_block(it);
            int best = n;
            float sum = 0.0f;
            for (int i = c.tx(); i < n; i += c.dx()) {
                const float v = x[i];
                if (v == m) best = sycl::min(best, i);
                if (v > m - 20.0f) sum += sycl::exp(v - m);
            }
            for (int o = WARP / 2; o > 0; o >>= 1) best = sycl::min(best, shfl_xor(best, o));
            if ((c.tx() & 31) == 0) first[c.tx() >> 5] = best;
            sum = block_sum(sum, pp, it, c.dx());
            if (c.tx() != 0) return;
            for (int k = 1; k < c.dx() / WARP; ++k) best = sycl::min(best, first[k]);
            out[c.bx()].token = best < n ? best : 0;
            out[c.bx()].prob = (sum > 0.0f && sycl::isfinite(sum)) ? (1.0f / sum) : 0.0f;
        });
    });
}
void likeliest(const float* logits, int n, Likeliest* out, void* stream) { likeliest_rows(logits, n, 1, out, stream); }

// ---- the gated delta net (Qwen3.6's recurrent layers)

// The snapshots stay F32 on SYCL (snap_fmt kSnapF32): the models this port runs keep them so (supports_snap16()).
void conv4_silu(const float* x, float* state, const float* w, float* out, int channels, int rows, void* stream,
                void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("conv4_silu: F32 snapshots only on SYCL");
    float* snap = static_cast<float*>(snap_v);
    if (rows <= 0) return;
    size_t pitch;   // a prompt's rows may lie in q4_split_2d()'s source (q4_split_view.hpp)
    const float* xs = q4_split_view(x, size_t(channels), &pitch);
    q(stream).parallel_for(sycl::range<1>(size_t(channels)), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        const float* wc = w + 4 * size_t(c);
        float* st = state + size_t(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];
        for (int row = 0; row < rows; ++row) {
            const size_t at = size_t(row) * channels + c;
            const float v = xs[size_t(row) * pitch + c];
            const float y = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + v * wc[3];
            s0 = s1;
            s1 = s2;
            s2 = v;
            out[at] = y * sigmoid(y);
            if (snap && row < 32 && (snaps >> row & 1u)) {
                float* m = snap + size_t(sycl::popcount(snaps & ((1u << row) - 1u))) * stride + size_t(c) * 3;
                m[0] = s0;
                m[1] = s1;
                m[2] = s2;
            }
        }
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
    });
}

// ---- the gated delta net over a prompt batch, 64 tokens a chunk (Gated DeltaNet's chunked form; its products on the
// XMX engines in tf32, float sums).
// For value head h with state M (value rows j, key columns i) and a chunk's tokens t = 0..63, g_t the sum of the log
// decays up to t: L[t][s] = beta_t e^(g_t - g_s) k_t.k_s for s < t; (I + L) [U~ | W] = [beta V | beta e^g K];
// P[t][s] = q_t.k_s e^(g_t - g_s) for s <= t.  Then, chunk after chunk: U = U~ - W M^T, o_t = e^(g_t) M q_t + sum_s
// P[t][s] u_s, M = e^(g_63) M + sum_t e^(g_63 - g_t) u_t k_t^T.  Phase A1 (K K^T, Q K^T) and A2 (the forward
// substitution) take every chunk at once; phase B the chunks in turn, a work-group a head and 32 value rows.  The
// products round their operands to tf32 (10 bits): a token's output differs from the recurrence's by about 1e-3 of its
// size (poly_tests/gdn_test.cpp).  Padding tokens of the last chunk have no decay (log 0), no share and no key, so they
// change nothing.  On the Arc B390 (a 4096-token prompt, 30 layers of 4 batches) the three phases took 404 ms as
// they were first written and 316 ms as they are now, the same bits: phase A1 reads K and Q straight from qkv and
// keeps L and P out of local memory (33 KB of it a work-group instead of 116, three to a core instead of one), phase
// B reads a chunk once for 32 value rows instead of 16 and combines its sums in registers.

namespace {

constexpr int GC = 64;              // tokens a chunk
constexpr int GD = 128;             // a head's values
constexpr int GJ = 32;              // value rows a scan work-group: two tiles of 16
// floats a chunk and head: U~ | W (GC x 2 GD), P (GC x GC), g (GC), Q (GC x GD, a partial chunk's only, padded with
// nothing), Kd^T (GD x GC)
constexpr size_t GS_P = size_t(GC) * 2 * GD, GS_G = GS_P + size_t(GC) * GC, GS_Q = GS_G + GC, GS_KT = GS_Q + size_t(GC) * GD;
constexpr size_t GS_L = GS_KT + size_t(GD) * GC;   // L (GC x GC), from phase A1 to A2
constexpr size_t GSCR = GS_L + size_t(GC) * GC;

float* gdn_scratch(sycl::queue& q, size_t floats) {
    static float* p = nullptr;
    static size_t have = 0;
    if (floats > have) {
        q.wait();
        if (p) sycl::free(p, q);
        p = sycl::malloc_device<float>(floats, q);
        if (!p) throw std::runtime_error("gdn_step: no memory for the chunked scan");
        have = floats;
    }
    return p;
}

void gdn_chunked(const float* qkv, const float* decay, const float* share, float* s, float* out, int n_head, int k_heads,
                 int rows, void* stream) {
    const int chunks = (rows + GC - 1) / GC;
    const size_t keys = size_t(GD) * k_heads, d_inner = size_t(GD) * n_head, rn = 2 * keys + d_inner;
    Q qq = q(stream);
    float* scr = gdn_scratch(qq.q, size_t(chunks) * n_head * GSCR);
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using TA = mx::joint_matrix<sycl::sub_group, mx::precision::tf32, mx::use::a, 8, 8, mx::layout::row_major>;
    using TB = mx::joint_matrix<sycl::sub_group, mx::precision::tf32, mx::use::b, 8, 16, mx::layout::row_major>;
    using TC = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16>;
    // phase A: a work-group of 16 sub-groups of 16 a chunk and head.  K K^T and Q K^T on the XMX engines (tf32), K's
    // and Q's tiles straight from qkv (nothing past the chunk's last token), K^T in local memory; L and P scaled in
    // the sums' registers (an accumulator's element r is row r, its lane the column) on their way out.
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> kt(sycl::range<1>(GD * GC), h), gs(sycl::range<1>(GC), h), bs(sycl::range<1>(GC), h),
            es(sycl::range<1>(GC), h);
        h.parallel_for(sycl::nd_range<1>(size_t(chunks) * n_head * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            namespace ix = sycl::ext::intel::experimental::matrix;
            auto sg = it.get_sub_group();
            const int tid = int(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            const int c = int(it.get_group(0)) / n_head, hd = int(it.get_group(0)) % n_head, hk = hd % k_heads;
            const int r0 = c * GC, nv = sycl::min(GC, rows - r0);
            auto lp = [](float* p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); };
            auto gp = [](const float* p) {
                return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(const_cast<float*>(p));
            };
            auto rnd = [](float& x) { x = mx::round_to_tf32(x); };
            const float* xq = qkv + size_t(r0) * rn + size_t(hk) * GD;   // the chunk's queries; its keys at + keys
            for (int idx = tid; idx < GC * GD; idx += 256) {
                const int t = idx / GD, i = idx % GD;
                kt[i * GC + t] = t < nv ? xq[size_t(t) * rn + keys + i] : 0.0f;
            }
            if (tid < GC) {
                const bool ok = tid < nv;
                gs[tid] = ok ? sycl::log(sycl::fmax(decay[size_t(r0 + tid) * n_head + hd], 1e-30f)) : 0.0f;
                bs[tid] = ok ? share[size_t(r0 + tid) * n_head + hd] : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0)
                for (int t = 1; t < GC; ++t) gs[t] += gs[t - 1];
            sycl::group_barrier(it.get_group());
            if (tid < GC) es[tid] = sycl::exp(gs[GC - 1] - gs[tid]);
            float* sc = scr + (size_t(c) * n_head + hd) * GSCR;
            float* pp = sc + GS_P;
            // K K^T into L, Q K^T into P: tiles of 8 tokens x 16 keys, two a sub-group; those above the diagonal nothing
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
                const int tile = 2 * sgi + q2, mi = tile / 4, ni = tile % 4;
                TC akk, aqk;
                mx::joint_matrix_fill(sg, akk, 0.0f);
                mx::joint_matrix_fill(sg, aqk, 0.0f);
                if (16 * ni <= 8 * mi + 7)
                    for (int k = 0; k < GD / 8; ++k) {
                        TA ak, aq;
                        TB b;
                        ix::joint_matrix_load_checked(sg, ak, gp(xq + keys), rn, nv, GD, 8 * mi, 8 * k);
                        ix::joint_matrix_load_checked(sg, aq, gp(xq), rn, nv, GD, 8 * mi, 8 * k);
                        mx::joint_matrix_load(sg, b, lp(&kt[8 * k * GC + 16 * ni]), GC);
                        mx::joint_matrix_apply(sg, ak, rnd);
                        mx::joint_matrix_apply(sg, aq, rnd);
                        mx::joint_matrix_apply(sg, b, rnd);
                        mx::joint_matrix_mad(sg, akk, ak, b, akk);
                        mx::joint_matrix_mad(sg, aqk, aq, b, aqk);
                    }
                const int s2 = 16 * ni + lane;
                int r = 0;
                float* lo = sc + GS_L + size_t(8 * mi) * GC + s2;
                float* po = pp + size_t(8 * mi) * GC + s2;
                mx::joint_matrix_apply(sg, akk, aqk, [&](float& kk, float& qk) {
                    const int t = 8 * mi + r;
                    const float e = s2 <= t ? sycl::exp(gs[t] - gs[s2]) : 0.0f;
                    lo[size_t(r) * GC] = s2 < t ? bs[t] * e * kk : 0.0f;
                    po[size_t(r) * GC] = s2 <= t ? qk * e : 0.0f;
                    ++r;
                });
            }
            if (tid < GC) sc[GS_G + tid] = gs[tid];
            sycl::group_barrier(it.get_group());   // es, for every thread below
            // the scan's operands: a partial chunk's Q (nothing past its last token) and Kd^T[i][t] = k_t[i] e^(g_63 - g_t)
            for (int idx = tid; idx < GC * GD; idx += 256) {
                if (nv < GC) sc[GS_Q + idx] = idx / GD < nv ? xq[size_t(idx / GD) * rn + idx % GD] : 0.0f;
                sc[GS_KT + idx] = kt[idx] * es[idx % GC];
            }
        });
    });
    // phase A2: (I + L) [U~ | W] = [beta V | beta e^g K] by forward substitution, a thread a column, a work-group a
    // chunk and head (little local memory: many work-groups take turns hiding each other's waits)
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ls(sycl::range<1>(GC * GC), h), gs(sycl::range<1>(GC), h), bs(sycl::range<1>(GC), h);
        h.parallel_for(sycl::nd_range<1>(size_t(chunks) * n_head * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = int(it.get_local_id(0));
            const int c = int(it.get_group(0)) / n_head, hd = int(it.get_group(0)) % n_head, hk = hd % k_heads;
            const int r0 = c * GC, nv = sycl::min(GC, rows - r0);
            float* sc = scr + (size_t(c) * n_head + hd) * GSCR;
            for (int idx = tid; idx < GC * GC; idx += 256) ls[idx] = sc[GS_L + idx];
            if (tid < GC) {
                gs[tid] = sc[GS_G + tid];
                bs[tid] = tid < nv ? share[size_t(r0 + tid) * n_head + hd] : 0.0f;
            }
            sycl::group_barrier(it.get_group());
            const int col = tid, lane = tid % 16;
            const auto sg = it.get_sub_group();
            float xs[GC];
#pragma unroll
            for (int t = 0; t < GC; ++t) {
                float bv = 0.0f;
                if (t < nv) {
                    const float* x = qkv + size_t(r0 + t) * rn;
                    bv = col < GD ? bs[t] * x[2 * keys + size_t(hd) * GD + col] : bs[t] * sycl::exp(gs[t]) * x[keys + size_t(hk) * GD + col - GD];
                }
                float p4[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // four sums apart: four chains of products, not one
                // L's row t into the sub-group's lanes (GC / 16 reads of local memory, not t), each value then taken from
                // its lane: the same values in the same order (gdn_bench, 1024 rows: 3.55 -> 3.17 ms a call)
                float lr[GC / 16];
#pragma unroll
                for (int i = 0; i < GC / 16; ++i)
                    if (16 * i < t) lr[i] = ls[t * GC + 16 * i + lane];
#pragma unroll
                for (int s2 = 0; s2 < t; ++s2)
                    p4[s2 % 4] = sycl::fma(sycl::group_broadcast(sg, lr[s2 / 16], s2 % 16), xs[s2], p4[s2 % 4]);
                xs[t] = bv - ((p4[0] + p4[1]) + (p4[2] + p4[3]));
            }
#pragma unroll
            for (int t = 0; t < GC; ++t) sc[size_t(t) * 2 * GD + col] = xs[t];
        });
    });
    // phase B on the XMX engines (tf32 products, float sums): a work-group of 4 sub-groups a head and GJ value rows,
    // the chunks in turn, M^T (key rows i, value columns j) in local memory.  Each sub-group takes 16 tokens of both
    // column tiles, so a work-group reads a chunk's W, Q, P and Kd^T once for GJ values; U and the output come out of
    // the sums in registers (an accumulator's element r is row r, its lane the column).  A full chunk's Q is qkv's.
    constexpr int NT = GJ / 16;
    const int slices = GD / GJ;
    qq.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> mt(sycl::range<1>(GD * GJ), h), us(sycl::range<1>(GC * GJ), h), gs(sycl::range<1>(GC), h);
        h.parallel_for(sycl::nd_range<1>(size_t(n_head) * slices * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int tid = int(it.get_local_id(0)), sgi = tid / 16, lane = tid % 16;
            const int hd = int(it.get_group(0)) / slices, j0 = (int(it.get_group(0)) % slices) * GJ, hk = hd % k_heads;
            float* mh = s + size_t(hd) * GD * GD;
            auto lp = [](float* p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); };
            auto gp = [](const float* p) {
                return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(const_cast<float*>(p));
            };
            auto rnd = [](float& x) { x = mx::round_to_tf32(x); };
            for (int idx = tid; idx < GD * GJ; idx += 64) mt[idx] = mh[size_t(j0 + idx % GJ) * GD + idx / GJ];   // mt[i][j]
            for (int c = 0; c < chunks; ++c) {
                const int r0 = c * GC, nv = sycl::min(GC, rows - r0);
                const float* sc = scr + (size_t(c) * n_head + hd) * GSCR;
                const float* qsrc = nv < GC ? sc + GS_Q : qkv + size_t(r0) * rn + size_t(hk) * GD;
                const size_t qld = nv < GC ? size_t(GD) : rn;
                if (tid < GC) gs[tid] = sc[GS_G + tid];
                sycl::group_barrier(it.get_group());
                // U = U~ - W M^T and Q M^T, tokens 16 sgi .. 16 sgi + 15
                TC au[2][NT], aq[2][NT];
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < NT; ++n) mx::joint_matrix_fill(sg, au[m][n], 0.0f), mx::joint_matrix_fill(sg, aq[m][n], 0.0f);
                for (int k = 0; k < GD / 8; ++k) {
                    TB b[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        mx::joint_matrix_load(sg, b[n], lp(&mt[k * 8 * GJ + 16 * n]), GJ);
                        mx::joint_matrix_apply(sg, b[n], rnd);
                    }
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const int t0 = 16 * sgi + 8 * m;
                        TA aw, aqq;
                        mx::joint_matrix_load(sg, aw, gp(sc + size_t(t0) * 2 * GD + GD + 8 * k), 2 * GD);
                        mx::joint_matrix_load(sg, aqq, gp(qsrc + size_t(t0) * qld + 8 * k), qld);
                        mx::joint_matrix_apply(sg, aw, rnd);
                        mx::joint_matrix_apply(sg, aqq, rnd);
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            mx::joint_matrix_mad(sg, au[m][n], aw, b[n], au[m][n]);
                            mx::joint_matrix_mad(sg, aq[m][n], aqq, b[n], aq[m][n]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int t0 = 16 * sgi + 8 * m;
                        const float* ut = sc + size_t(t0) * 2 * GD + j0 + 16 * n + lane;
                        int r = 0;
                        mx::joint_matrix_apply(sg, au[m][n], [&](float& x) { x = ut[size_t(r++) * 2 * GD] - x; });
                        mx::joint_matrix_store(sg, au[m][n], lp(&us[t0 * GJ + 16 * n]), GJ, mx::layout::row_major);
                    }
                sycl::group_barrier(it.get_group());
                // o_t = e^(g_t) (Q M^T)_t + (P U)_t
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int mt8 = 2 * sgi + m;   // the token tile
                    TC ap[NT];
#pragma unroll
                    for (int n = 0; n < NT; ++n) mx::joint_matrix_fill(sg, ap[n], 0.0f);
                    for (int k = 0; k <= mt8; ++k) {   // P is nothing above its diagonal
                        TA a;
                        mx::joint_matrix_load(sg, a, gp(sc + GS_P + size_t(8 * mt8) * GC + 8 * k), GC);
                        mx::joint_matrix_apply(sg, a, rnd);
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            TB b;
                            mx::joint_matrix_load(sg, b, lp(&us[8 * k * GJ + 16 * n]), GJ);
                            mx::joint_matrix_apply(sg, b, rnd);
                            mx::joint_matrix_mad(sg, ap[n], a, b, ap[n]);
                        }
                    }
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        float* o = out + size_t(r0 + 8 * mt8) * d_inner + size_t(hd) * GD + j0 + 16 * n + lane;
                        int r = 0;
                        mx::joint_matrix_apply(sg, aq[m][n], ap[n], [&](float& qm, float& pu) {
                            const int t = 8 * mt8 + r;
                            if (t < nv) o[size_t(r) * d_inner] = sycl::fma(sycl::exp(gs[t]), qm, pu);
                            ++r;
                        });
                    }
                }
                // M^T = e^(g_63) M^T + Kd^T U, key rows 32 sgi .. 32 sgi + 31
                {
                    const float eg = sycl::exp(gs[GC - 1]);
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        const int i0 = 32 * sgi + 8 * ti;
                        TC am[NT];
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            mx::joint_matrix_load(sg, am[n], lp(&mt[i0 * GJ + 16 * n]), GJ, mx::layout::row_major);
                            mx::joint_matrix_apply(sg, am[n], [=](float& x) { x *= eg; });
                        }
                        for (int k = 0; k < GC / 8; ++k) {
                            TA a;
                            mx::joint_matrix_load(sg, a, gp(sc + GS_KT + size_t(i0) * GC + 8 * k), GC);
                            mx::joint_matrix_apply(sg, a, rnd);
#pragma unroll
                            for (int n = 0; n < NT; ++n) {
                                TB b;
                                mx::joint_matrix_load(sg, b, lp(&us[8 * k * GJ + 16 * n]), GJ);
                                mx::joint_matrix_apply(sg, b, rnd);
                                mx::joint_matrix_mad(sg, am[n], a, b, am[n]);
                            }
                        }
#pragma unroll
                        for (int n = 0; n < NT; ++n)
                            mx::joint_matrix_store(sg, am[n], lp(&mt[i0 * GJ + 16 * n]), GJ, mx::layout::row_major);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            for (int idx = tid; idx < GD * GJ; idx += 64) mh[size_t(j0 + idx % GJ) * GD + idx / GJ] = mt[idx];
        });
    });
}

inline bool gdn_chunk_on() {
    // STRATA_SYCL_GDN_CHUNK=0: the token-by-token recurrence (float sums) for prompt batches too.  The chunked scan's
    // products are tf32; on the Arc B390 it took a 4096-token prompt's TTFT from 3.76 to 3.41 s (resident service), with
    // the same top token as llama.cpp on every row compared and KL within 10% of the recurrence's.
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_GDN_CHUNK");
        return !(v && v[0] == '0');
    }();
    return on;
}

}  // namespace

// basic.cpp's chunked scan for another family's gated delta net (qwen4_gdn.cpp's gdn_step_sigmoid(), opt-in there):
// the same inputs as gdn_step()'s update (q and k normed, decay and share per token and head), a head of 128 values
void gdn_chunked_scan(const float* qkv, const float* decay, const float* share, float* s, float* out, int n_head,
                      int k_heads, int rows, void* stream) {
    gdn_chunked(qkv, decay, share, s, out, n_head, k_heads, rows, stream);
}

void gdn_step(float* qkv, float* alpha, float* beta, const float* dt, const float* a, float* s, const float* z,
              const float* o_norm, float* out, int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
              void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if (dim % WARP != 0 || dim > 256) throw std::invalid_argument("gdn_step: a head of 32 to 256 values, in 32s");
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("gdn_step: F32 snapshots only on SYCL");
    float* snap = static_cast<float*>(snap_v);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim;
    const int gates = rows * n_head, columns = std::min(dim, 1024 / WARP);
    // the heads' q and k, normed in place: a work-group a token and key head
    with_local(stream, grid(rows * k_heads, 1, 1, dim), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const int hk = c.bx() % k_heads, j = c.tx();
        float* x = qkv + size_t(c.bx() / k_heads) * row_n;
        float* qp = x + size_t(hk) * dim + j;
        float* kp = x + size_t(dim) * k_heads + size_t(hk) * dim + j;
        const float qv = *qp, kv = *kp;
        const float qs = block_sum(qv * qv, part, it, dim);
        const float ks = block_sum(kv * kv, part, it, dim);
        *qp = qv / sycl::sqrt(qs + norm_eps) * (1.0f / sycl::sqrt(float(dim)));
        *kp = kv / sycl::sqrt(ks + norm_eps);
    });
    // a token's decay and its share of the error, a head's
    q(stream).parallel_for(sycl::range<1>(size_t(gates)), [=](sycl::id<1> id) {
        const int at = (int) id[0], h = at % n_head;
        const float g = alpha[at] + dt[h];
        alpha[at] = sycl::exp((g > 20.0f ? g : sycl::log(1.0f + sycl::exp(g))) * a[h]);
        beta[at] = sigmoid(beta[at]);
    });
    // the state's update, a sub-group a column; s[i + dim * j] is key dimension i of column j.  The column stays in
    // registers for the call (PER values a lane, value i = lane + 32 k), and a token's inputs are loaded while the
    // token before it is taken, so a token waits on no memory.  The sums are gdn's order: k = 0, 1, ... a lane.
    const int blocks = n_head * ((dim + columns - 1) / columns), threads = columns * WARP;
    const unsigned sn = snap ? snaps : 0u;
    const float* decay = alpha;
    const float* share = beta;
    auto update = [&](auto per_c) {
        constexpr int PER = decltype(per_c)::value;
        q(stream).parallel_for(grid(blocks, 1, 1, threads), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const int per_head = dim / (c.dx() / WARP);
            const int h = c.bx() / per_head, hk = h % k_heads;
            const int j = (c.bx() % per_head) * (c.dx() / WARP) + c.tx() / WARP;
            const int lane = c.tx() & (WARP - 1);
            if (j >= dim) return;
            const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
            const size_t mine = (size_t(h) * dim + j) * dim;
            float* col = s + mine;
            float st[PER], kn[PER], qn[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) st[k] = col[lane + k * WARP];
            auto load = [&](int row, float* kq, float* qq, float& v, float& dc, float& sh) {
                const float* x = qkv + size_t(row) * rn;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    qq[k] = x[size_t(hk) * dim + lane + k * WARP];
                    kq[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
                }
                v = x[2 * keys + size_t(h) * dim + j];
                dc = decay[size_t(row) * n_head + h];
                sh = share[size_t(row) * n_head + h];
            };
            float v, dc, sh;
            load(0, kn, qn, v, dc, sh);
            for (int row = 0; row < rows; ++row) {
                float kn2[PER], qn2[PER], v2 = 0.0f, dc2 = 0.0f, sh2 = 0.0f;
                if (row + 1 < rows) load(row + 1, kn2, qn2, v2, dc2, sh2);
                float sk = 0.0f;
#pragma unroll
                for (int k = 0; k < PER; ++k) sk = sycl::fma(dc * st[k], kn[k], sk);
                sk = warp_sum(sk);
                const float d = (v - sk) * sh;
                float o = 0.0f;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    st[k] = sycl::fma(dc, st[k], kn[k] * d);
                    o = sycl::fma(st[k], qn[k], o);
                }
                if (snap && row < 32 && (sn >> row & 1u)) {
                    float* m = snap + size_t(sycl::popcount(sn & ((1u << row) - 1u))) * stride + mine;
#pragma unroll
                    for (int k = 0; k < PER; ++k) m[lane + k * WARP] = st[k];
                }
                o = warp_sum(o);
                if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    kn[k] = kn2[k];
                    qn[k] = qn2[k];
                }
                v = v2, dc = dc2, sh = sh2;
            }
#pragma unroll
            for (int k = 0; k < PER; ++k) col[lane + k * WARP] = st[k];
        });
    };
    if (dim == GD && !snap && rows >= GC && gdn_chunk_on())
        gdn_chunked(qkv, decay, share, s, out, n_head, k_heads, rows, stream);
    else switch (dim / WARP) {
    case 1: update(std::integral_constant<int, 1>{}); break;
    case 2: update(std::integral_constant<int, 2>{}); break;
    case 3: update(std::integral_constant<int, 3>{}); break;
    case 4: update(std::integral_constant<int, 4>{}); break;
    case 5: update(std::integral_constant<int, 5>{}); break;
    case 6: update(std::integral_constant<int, 6>{}); break;
    case 7: update(std::integral_constant<int, 7>{}); break;
    default: update(std::integral_constant<int, 8>{}); break;
    }
    // the output's norm, its weights and the gate: a work-group a token and value head
    with_local(stream, grid(rows * n_head, 1, 1, dim), 8, [=](sycl::nd_item<3> it, float* part) {
        const Cu c{it};
        const size_t at = size_t(c.bx()) * dim + c.tx();
        const float o = out[at];
        const float os = block_sum(o * o, part, it, dim);
        const float gate = z[at];
        out[at] = o / sycl::sqrt(os / float(dim) + norm_eps) * o_norm[c.tx()] * (gate * sigmoid(gate));
    });
}

// ---- attention over an fp16 or Q8_0 cache
//
// Flash decoding.  A work-group takes a token, a head and one of `splits` runs of the keys the token attends, with 8
// sub-groups of 32: sub-group g takes keys g, g + 8, ... of the run; a key's score is its lanes' products (a lane every
// 32nd value of the head) summed over the sub-group, and the sub-group keeps a running maximum, sum and weighted
// values (the online softmax).  The work-group merges its 8 sub-groups; with one run that is the output, with more the
// run's maximum, sum and values go to `score` and a second launch merges the runs.  The tokens do not interact, so a
// token comes out the same whatever tokens the call has beside it.  Not CUDA's order of sums: the results differ from
// the CUDA build's in the last bits.

namespace {

constexpr int ATT_SG = 8;           // sub-groups a work-group
constexpr int ATT_RUN_KEYS = 256;   // keys a run at least
constexpr int ATT_MAX_RUNS = 64;

// The keys r0, r0 + stride, ... up to r1 of one head into a running maximum m, sum l and weighted values acc (a lane's
// every 32nd value), U keys a step: their rows are loaded together, so the step waits for the memory once, not U times.
template <int PER, int U, bool PF = false>
inline void attend_keys(const float* qv, float* acc, float& m, float& l, long long r0, long long r1, int stride, int g,
                        int lane, int ring, float scale, const uint16_t* kc, const uint16_t* vc, size_t row_n, Kvq8 kq8,
                        Kvq8 vq8, size_t krs, size_t vrs) {
    constexpr int DIM = PER * WARP;
    const float ninf = -std::numeric_limits<float>::infinity();
    auto kval = [&](size_t row, int k) {
        const int i = g * DIM + lane + k * WARP;
        return kq8.codes ? float(kq8.codes[row * krs + i]) * half_to_float(kq8.scales[row * (krs / 32) + i / 32])
                         : half_to_float(kc[row * row_n + i]);
    };
    auto vval = [&](size_t row, int k) {
        const int i = g * DIM + lane + k * WARP;
        return vq8.codes ? float(vq8.codes[row * vrs + i]) * half_to_float(vq8.scales[row * (vrs / 32) + i / 32])
                         : half_to_float(vc[row * row_n + i]);
    };
    if constexpr (PF) {   // an fp16 cache, long runs: a step's K and V rows loaded together
        auto rowof = [&](long long key, int u) {
            const long long k = key + (long long) u * stride;
            return size_t(k <= r1 ? (ring > 0 ? k % ring : k) : (ring > 0 ? key % ring : key));
        };
        const size_t col = size_t(g * DIM + lane);
        uint16_t kh[U][PER], vh[U][PER];
        auto fetch = [&](long long key) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const size_t r = rowof(key, u) * row_n + col;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    kh[u][k] = kc[r + k * WARP];
                    vh[u][k] = vc[r + k * WARP];
                }
            }
        };
        if (r0 <= r1) fetch(r0);
        for (long long key = r0; key <= r1; key += (long long) stride * U) {
            bool ok[U];
            float sd[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                ok[u] = key + (long long) u * stride <= r1;
                sd[u] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < PER; ++k)
#pragma unroll
                for (int u = 0; u < U; ++u) sd[u] = sycl::fma(qv[k], half_to_float(kh[u][k]), sd[u]);
            float mn = m;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                sd[u] = ok[u] ? warp_sum(sd[u]) * scale : ninf;
                mn = sycl::fmax(mn, sd[u]);
            }
            const float f = sycl::exp(m - mn);
            float e[U];
            l *= f;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                e[u] = ok[u] ? sycl::exp(sd[u] - mn) : 0.0f;
                l += e[u];
            }
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                float a = acc[k] * f;
#pragma unroll
                for (int u = 0; u < U; ++u) a = sycl::fma(e[u], half_to_float(vh[u][k]), a);
                acc[k] = a;
            }
            m = mn;
            if (key + (long long) stride * U <= r1) fetch(key + (long long) stride * U);
        }
        return;
    }
    for (long long key = r0; key <= r1; key += (long long) stride * U) {
        size_t row[U];
        bool ok[U];
        float sd[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const long long k = key + (long long) u * stride;
            ok[u] = k <= r1;
            row[u] = size_t(ok[u] ? (ring > 0 ? k % ring : k) : (ring > 0 ? key % ring : key));
            sd[u] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < PER; ++k)
#pragma unroll
            for (int u = 0; u < U; ++u) sd[u] = sycl::fma(qv[k], kval(row[u], k), sd[u]);
        float mn = m;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            sd[u] = ok[u] ? warp_sum(sd[u]) * scale : ninf;
            mn = sycl::fmax(mn, sd[u]);
        }
        const float f = sycl::exp(m - mn);
        float e[U];
        l *= f;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            e[u] = ok[u] ? sycl::exp(sd[u] - mn) : 0.0f;
            l += e[u];
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            float a = acc[k] * f;
#pragma unroll
            for (int u = 0; u < U; ++u) a = sycl::fma(e[u], vval(row[u], k), a);
            acc[k] = a;
        }
        m = mn;
    }
}

// the runs of a token and head merged: their maxima, sums and values
template <int DIM>
void attend_join(float* out, int n_head, int rows, const float* sinks, float* ml_out, int splits, const float* part,
                 void* stream) {
    strata::sycl_dev::q(stream).parallel_for(grid(n_head, rows, 1, DIM < 256 ? DIM : 256), [=](sycl::nd_item<3> it) {
        const Cu c{it};
        const int hd = c.bx(), t = c.by();
        const size_t th = size_t(t) * n_head + hd;
        const float* pr = part + th * splits * (DIM + 2);
        float mx = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < splits; ++r) mx = sycl::fmax(mx, pr[r * (DIM + 2)]);
        if (sinks) mx = sycl::fmax(mx, sinks[hd]);
        float sum = 0.0f;
        for (int r = 0; r < splits; ++r)
            if (pr[r * (DIM + 2) + 1] > 0.0f) sum += pr[r * (DIM + 2) + 1] * sycl::exp(pr[r * (DIM + 2)] - mx);
        if (sinks) sum += sycl::exp(sinks[hd] - mx);
        for (int i = c.tx(); i < DIM; i += c.dx()) {
            float v = 0.0f;
            for (int r = 0; r < splits; ++r)
                if (pr[r * (DIM + 2) + 1] > 0.0f) v += pr[r * (DIM + 2) + 2 + i] * sycl::exp(pr[r * (DIM + 2)] - mx);
            out[th * DIM + i] = v / sum;
        }
        if (ml_out && c.tx() == 0) {
            ml_out[2 * th] = mx;
            ml_out[2 * th + 1] = sum;
        }
    });
}

template <int PER, bool PF = false>
void attend_kernel(const float* q, const uint16_t* kc, const uint16_t* vc, long long pos, int first, int rows, int all,
                   float* out, int n_head, int kv_heads, float scale, int window, int ring, bool whole, const long long* at,
                   Kvq8 kq8, Kvq8 vq8, const float* sinks, float* ml_out, int splits, long long span, float* part,
                   void* stream) {
    constexpr int DIM = PER * WARP;
    const size_t row_n = size_t(kv_heads) * DIM;
    const size_t krs = kq8.rs ? kq8.rs : row_n, vrs = vq8.rs ? vq8.rs : row_n;
    const int per = n_head / kv_heads;
    strata::sycl_dev::q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>(ATT_SG * 2), h);
        sycl::local_accessor<float, 1> lacc(sycl::range<1>(ATT_SG * DIM), h);
        h.parallel_for(grid(n_head, rows, splits, ATT_SG * WARP), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const int hd = c.bx(), t = c.by(), run = c.bz(), g = hd / per;
            const int sg = c.tx() / WARP, lane = c.tx() % WARP;
            // rows first .. first + rows - 1 of a call of `all`; run `run` is the span-key block `run` past the one of
            // the piece's first row's first key (attend_runs())
            const long long base = (at ? *at : pos) + first;
            const long long p = base + t;
            const long long hi = whole ? base - first + all - 1 : p;
            const long long lo = window > 0 && p >= window ? p - window + 1 : 0;
            const long long lo0 = window > 0 && base >= window ? base - window + 1 : 0;
            const long long b0 = (lo0 / span + run) * span;
            const long long r0 = sycl::max(lo, b0), r1 = sycl::min(hi, b0 + span - 1);
            const float* qr = q + (size_t(t) * n_head + hd) * DIM;
            float qv[PER], acc[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                qv[k] = qr[lane + k * WARP];
                acc[k] = 0.0f;
            }
            const float ninf = -std::numeric_limits<float>::infinity();
            float m = ninf, l = 0.0f;
            attend_keys<PER, 4, PF>(qv, acc, m, l, r0 + sg, r1, ATT_SG, g, lane, ring, scale, kc, vc, row_n, kq8, vq8, krs, vrs);
            if (lane == 0) {
                lm[2 * sg] = m;
                lm[2 * sg + 1] = l;
            }
#pragma unroll
            for (int k = 0; k < PER; ++k) lacc[sg * DIM + lane + k * WARP] = acc[k];
            sync_block(it);
            float mx = ninf;
            for (int k = 0; k < ATT_SG; ++k) mx = sycl::fmax(mx, lm[2 * k]);
            float sum = 0.0f;
            for (int k = 0; k < ATT_SG; ++k)
                if (lm[2 * k + 1] > 0.0f) sum += lm[2 * k + 1] * sycl::exp(lm[2 * k] - mx);
            // the run's maximum, sum and values; with one run they are merged here as attend_join() merges runs (the
            // same operations), so a row has the same bits whether its call had one run or more
            const bool last = splits == 1;
            float jm = mx;
            if (last && sinks) jm = sycl::fmax(jm, sinks[hd]);
            const float f = last && sum > 0.0f ? sycl::exp(mx - jm) : 1.0f;
            float js = last ? (sum > 0.0f ? sum * f : 0.0f) : sum;
            if (last && sinks) js += sycl::exp(sinks[hd] - jm);
            const size_t th = size_t(t) * n_head + hd;
            float* dst = last ? out + th * DIM : part + (th * splits + run) * (DIM + 2) + 2;
            for (int i = c.tx(); i < DIM; i += c.dx()) {
                float v = 0.0f;
                for (int k = 0; k < ATT_SG; ++k)
                    if (lm[2 * k + 1] > 0.0f) v += lacc[k * DIM + i] * sycl::exp(lm[2 * k] - mx);
                dst[i] = last ? (sum > 0.0f ? v * f : 0.0f) / js : v;
            }
            if (c.tx() == 0) {
                if (!last) {
                    dst[-2] = mx;
                    dst[-1] = sum;
                } else if (ml_out) {
                    ml_out[2 * th] = jm;
                    ml_out[2 * th + 1] = js;
                }
            }
        });
    });
    if (splits == 1) return;
    attend_join<DIM>(out, n_head, rows, sinks, ml_out, splits, part, stream);
}


// ---- the default for a decode step of ATT_DEC_FROM keys or more (STRATA_SYCL_ATTN_DEC=0: attend_kernel()): its
// attention with each key read once for its whole group.  A work-group takes one KV group and one run of keys, ATT_DEC_T keys a tile in local
// memory; its sub-groups are the group's query heads, each with every row of the call (R at most 4: a window of
// guesses).  The runs are merged by attend_join() as attend_kernel()'s are.
constexpr int ATT_DEC_T = 32;
constexpr int ATT_DEC_RUN = 512;     // keys a run at least (128: the join took 1.5 ms of a 32K token, 512: 0.4)
constexpr int ATT_DEC_MAX_RUNS = 256;
constexpr long long ATT_DEC_FROM = 2048;   // fewer keys: attend_kernel() (512 of them: 34.6 tok/s against 33.6)

// four sums across the sub-group of 32 at once: halves exchanged (16, then 8 apart), then a lane's one sum finished,
// then the four broadcast: 10 shuffles for the 20 of four warp_sum()s
inline void warp_sum4(const sycl::sub_group& sg, float* v) {
    const int lane = int(sg.get_local_linear_id());
    const bool h16 = lane & 16, h8 = lane & 8;
    float k0 = h16 ? v[2] : v[0], k1 = h16 ? v[3] : v[1];
    const float s0 = h16 ? v[0] : v[2], s1 = h16 ? v[1] : v[3];
    k0 += sycl::permute_group_by_xor(sg, s0, 16);
    k1 += sycl::permute_group_by_xor(sg, s1, 16);
    float k = h8 ? k1 : k0;
    k += sycl::permute_group_by_xor(sg, h8 ? k0 : k1, 8);
    k += sycl::permute_group_by_xor(sg, k, 4);
    k += sycl::permute_group_by_xor(sg, k, 2);
    k += sycl::permute_group_by_xor(sg, k, 1);
    v[0] = sycl::select_from_group(sg, k, 0);
    v[1] = sycl::select_from_group(sg, k, 8);
    v[2] = sycl::select_from_group(sg, k, 16);
    v[3] = sycl::select_from_group(sg, k, 24);
}

template <int PER, int R>
void attend_dec_kernel(const float* q, const uint16_t* kc, const uint16_t* vc, long long pos, int first, int rows, int all,
                       int n_head, int kv_heads, float scale, bool whole, const long long* at, int splits, long long span,
                       float* part, void* stream) {
    constexpr int DIM = PER * WARP, T = ATT_DEC_T, U = 4, C8 = DIM / 8;
    const size_t row_n = size_t(kv_heads) * DIM;
    const int per = n_head / kv_heads;
    strata::sycl_dev::q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> ks(sycl::range<1>(T * C8), h), vs(sycl::range<1>(T * C8), h);
        h.parallel_for(grid(kv_heads, splits, 1, per * WARP), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu c{it};
            const int g = c.bx(), run = c.by();
            const int sg = c.tx() / WARP, lane = c.tx() % WARP, nt = c.dx();
            const int hd = g * per + sg;
            // rows first .. first + rows - 1 of a call of `all`; run `run` is keys run * span .. (run + 1) * span - 1
            const long long base = (at ? *at : pos) + first;
            const long long hi = whole ? base - first + all - 1 : base + rows - 1;
            const long long r0 = (long long) run * span, r1 = sycl::min(hi, r0 + span - 1);
            const float ninf = -std::numeric_limits<float>::infinity();
            float qv[R][PER], acc[R][PER], m[R], l[R];
            long long top[R];
#pragma unroll
            for (int t = 0; t < R; ++t) {
                const float* qr = q + (size_t(sycl::min(t, rows - 1)) * n_head + hd) * DIM;
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    qv[t][k] = qr[lane * PER + k];
                    acc[t][k] = 0.0f;
                }
                m[t] = ninf;
                l[t] = 0.0f;
                top[t] = t < rows ? sycl::min(r1, whole ? hi : base + t) : -1;
            }
            // a lane takes values lane * 8 .. lane * 8 + 7 of a head: one 16-byte read of local memory a key
            auto unpack = [](const sycl::uint4& w, float* f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    f[2 * j] = half_to_float(uint16_t(w[j] & 0xFFFF));
                    f[2 * j + 1] = half_to_float(uint16_t(w[j] >> 16));
                }
            };
            for (long long tb = r0; tb <= r1; tb += T) {
                sync_block(it);
                for (int e = c.tx(); e < T * C8; e += nt) {
                    const long long kk = tb + e / C8;
                    const size_t at8 = (size_t(sycl::min(kk, r1)) * row_n + size_t(g) * DIM) / 8 + e % C8;
                    ks[e] = reinterpret_cast<const sycl::uint4*>(kc)[at8];
                    vs[e] = reinterpret_cast<const sycl::uint4*>(vc)[at8];
                }
                sync_block(it);
                for (int k0 = 0; k0 < T; k0 += U) {
                    float kv[U][PER], vv[U][PER];
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        unpack(ks[(k0 + u) * C8 + lane], kv[u]);
                        unpack(vs[(k0 + u) * C8 + lane], vv[u]);
                    }
#pragma unroll
                    for (int t = 0; t < R; ++t) {
                        if (tb + k0 > top[t]) continue;
                        float sd[U];
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            sd[u] = 0.0f;
#pragma unroll
                            for (int k = 0; k < PER; ++k) sd[u] = sycl::fma(qv[t][k], kv[u][k], sd[u]);
                        }
                        float mn = m[t];
                        warp_sum4(it.get_sub_group(), sd);
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            sd[u] = tb + k0 + u <= top[t] ? sd[u] * scale : ninf;
                            mn = sycl::fmax(mn, sd[u]);
                        }
                        const float f = sycl::exp(m[t] - mn);
                        l[t] *= f;
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            sd[u] = tb + k0 + u <= top[t] ? sycl::exp(sd[u] - mn) : 0.0f;
                            l[t] += sd[u];
                        }
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            float a = acc[t][k] * f;
#pragma unroll
                            for (int u = 0; u < U; ++u)
                                a = sycl::fma(sd[u], vv[u][k], a);
                            acc[t][k] = a;
                        }
                        m[t] = mn;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < R; ++t) {
                if (t >= rows) break;
                const size_t th = size_t(t) * n_head + hd;
                float* dst = part + (th * splits + run) * (DIM + 2);
#pragma unroll
                for (int k = 0; k < PER; ++k) dst[2 + lane * PER + k] = acc[t][k];
                if (lane == 0) {
                    dst[0] = m[t];
                    dst[1] = l[t];
                }
            }
        });
    });
}

bool attend_dec_on() {   // read at each call: attend_test compares both paths in one process
    const char* v = std::getenv("STRATA_SYCL_ATTN_DEC");
    return !(v && v[0] == '0');
}

}  // namespace

void attend(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows, float* score,
            int chunk, float* out, int dim, int n_head, int kv_heads, float scale, void* stream, int window, int ring,
            bool whole, const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8, const float* sinks,
            size_t part_floats, float* ml_out) {
    (void) part_floats;
    if (rows <= 0) return;
    if (n_head % kv_heads) throw std::invalid_argument("attend: heads in whole groups");
    // The runs of keys lie at fixed places: run r of a call is keys r * span .. (r + 1) * span - 1, the span
    // ATT_RUN_KEYS (ATT_DEC_RUN for attend_dec_kernel), doubled only past ATT_MAX_RUNS (ATT_DEC_MAX_RUNS) runs.  A row
    // then has the same bits alone, among a window's guesses or with a recording's room (keys beyond a row's last
    // leave its runs empty, and attend_join() skips them), as CUDA's attn_split_kernel's SPLIT_KEYS blocks do.  Only a
    // call whose keys cross a doubling (16K keys and on, 128K for attend_dec_kernel) parts from its rows alone.
    // `score` holds the partial results (its contract: chunk * n_head floats a key the call attends, or
    // score_floats); a call whose rows' runs do not fit at once goes in pieces of rows.
    const long long keys = at ? room : (long long) pos + rows;
    const size_t cap = score_floats ? score_floats : score ? size_t(std::max(chunk, 1)) * n_head * size_t(std::max(keys, 1LL)) : 0;
    const long long p = (long long) pos;
    const auto span_of = [&](long long base, long long most) {
        long long sp = base;
        while ((keys + sp - 1) / sp > most) sp *= 2;
        return sp;
    };
    // rows dec_from and on take attend_dec_kernel(): a row of ATT_DEC_FROM keys or more, as it would alone (with a
    // recording, or a block that attends to the call's last row, by the call's keys)
    int dec_from = rows;
    if (attend_dec_on() && dim == 256 && !kq8.codes && !vq8.codes && window <= 0 && ring <= 0 && n_head / kv_heads >= 8 &&
        n_head / kv_heads <= 32) {
        if (at || whole) dec_from = keys >= ATT_DEC_FROM ? 0 : rows;
        else dec_from = (int) std::clamp<long long>(ATT_DEC_FROM - 1 - p, 0, rows);   // row t has p + t + 1 keys
    }
    if (dec_from < rows) {
        const long long span = span_of(ATT_DEC_RUN, ATT_DEC_MAX_RUNS);
        const int dsp = (int) ((keys + span - 1) / span);
        const int piece = (int) std::min<size_t>(4, cap / (size_t(n_head) * (dim + 2) * dsp));
        if (piece >= 1) {
            for (int first = dec_from, c = 0; first < rows; first += c) {
                c = std::min(piece, rows - first);
                const float* qp = q + size_t(first) * n_head * dim;
                float* op = out + size_t(first) * n_head * dim;
                float* mp = ml_out ? ml_out + 2 * size_t(first) * n_head : nullptr;
                switch (c) {
                case 1: attend_dec_kernel<8, 1>(qp, kcache, vcache, p, first, c, rows, n_head, kv_heads, scale, whole, at, dsp, span, score, stream); break;
                case 2: attend_dec_kernel<8, 2>(qp, kcache, vcache, p, first, c, rows, n_head, kv_heads, scale, whole, at, dsp, span, score, stream); break;
                default: attend_dec_kernel<8, 4>(qp, kcache, vcache, p, first, c, rows, n_head, kv_heads, scale, whole, at, dsp, span, score, stream); break;
                }
                attend_join<256>(op, n_head, c, sinks, mp, dsp, score, stream);
            }
            if (dec_from == 0) return;
        } else {
            dec_from = rows;
        }
    }
    // rows 0 .. dec_from - 1: the runs from the block of the first row's first key to the last key's
    long long span = span_of(ATT_RUN_KEYS, ATT_MAX_RUNS);
    const auto runs_of = [&](long long sp) -> int {
        if (window <= 0) return (int) ((keys + sp - 1) / sp);
        // with a sliding window: a row's keys are at most window + the rows before it, past its first key's block
        const long long lo0 = !at && p >= window ? p - window + 1 : 0;
        const long long most = (keys + sp - 1) / sp - lo0 / sp;
        return (int) std::max<long long>(1, std::min<long long>(most, (window + dec_from - 1 + sp - 1) / sp + 1));
    };
    int sp = runs_of(span);
    // (a row whose runs do not fit even alone takes longer ones: rows that far into a buffer this small are not
    // found by the engines' calls)
    while (sp > 1 && cap < size_t(n_head) * (dim + 2) * sp) sp = runs_of(span *= 2);
    const int piece = sp > 1 ? (int) std::min<size_t>(dec_from, cap / (size_t(n_head) * (dim + 2) * sp)) : dec_from;
    // an fp16 cache whose runs are long (more than ATT_RUN_KEYS keys: past 16K of them at ATT_MAX_RUNS runs) reads a
    // step's K and V rows together (attend_keys<..., true>): 21.0 -> 14.9 ms of a token's 10 layers at 32K on an Arc
    // B390, the same bits.  Shorter runs keep the other loop, 3.1 ms against 3.3 at 4K.
#ifndef ATT_PF
#define ATT_PF 1
#endif
    const bool pf = ATT_PF && !kq8.codes && !vq8.codes && span > ATT_RUN_KEYS;
    for (int first = 0, c = 0; first < dec_from; first += c) {
        c = std::min(piece, dec_from - first);
        const float* qp = q + size_t(first) * n_head * dim;
        float* op = out + size_t(first) * n_head * dim;
        float* mp = ml_out ? ml_out + 2 * size_t(first) * n_head : nullptr;
        switch (dim) {
        case 64: attend_kernel<2>(qp, kcache, vcache, p, first, c, rows, op, n_head, kv_heads, scale, window, ring, whole, at, kq8, vq8, sinks, mp, sp, span, score, stream); break;
        case 128: attend_kernel<4>(qp, kcache, vcache, p, first, c, rows, op, n_head, kv_heads, scale, window, ring, whole, at, kq8, vq8, sinks, mp, sp, span, score, stream); break;
        case 256:
            if (pf) attend_kernel<8, true>(qp, kcache, vcache, p, first, c, rows, op, n_head, kv_heads, scale, window, ring, whole, at, kq8, vq8, sinks, mp, sp, span, score, stream);
            else attend_kernel<8>(qp, kcache, vcache, p, first, c, rows, op, n_head, kv_heads, scale, window, ring, whole, at, kq8, vq8, sinks, mp, sp, span, score, stream); break;
        case 512: attend_kernel<16>(qp, kcache, vcache, p, first, c, rows, op, n_head, kv_heads, scale, window, ring, whole, at, kq8, vq8, sinks, mp, sp, span, score, stream); break;
        default: throw std::invalid_argument("attend: SYCL takes heads of 64, 128, 256 or 512 values");
        }
    }
}

// ---- routing on the card (route_rows), the experts' sum

namespace {

// NaN and infinity tests on the bits: icpx's default floating-point model may take a comparison with NaN or an
// infinity as known (route_launch() and route_consensus_launch() below)
inline bool nan_or_ninf(float x) {   // CUDA's !(x > -INFINITY)
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (u & 0x7fffffffu) > 0x7f800000u || u == 0xff800000u;
}
inline bool finite_bits(float x) { return (sycl::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u; }
inline bool is_ninf(float x) { return sycl::bit_cast<uint32_t>(x) == 0xff800000u; }

template <int PER>
void route_launch(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                  const float* escale, bool norm, float w_scale, int32_t* ids, float* w, int bias_from_rank,
                  void* stream) {
    q(stream).parallel_for(grid(groups(size_t(rows) * WARP, 256), 1, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const int row = int(it.get_global_id(2)) / WARP, lane = int(it.get_global_id(2)) % WARP;
        if (row >= rows) return;   // whole sub-groups
        const float* lg = logits + size_t(row) * n_expert;
        const float ninf = -std::numeric_limits<float>::infinity();
        float p[PER], pick[PER];
        float mx = ninf;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            p[k] = e < n_expert ? lg[e] * in_scale : ninf;
            mx = sycl::fmax(mx, p[k]);
        }
        if (gate == 0) {   // softmax
            mx = warp_max(mx);
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                p[k] = lane + k * WARP < n_expert ? sycl::exp(p[k] - mx) : 0.0f;
                sum += p[k];
            }
            const float inv = 1.0f / warp_sum(sum);
#pragma unroll
            for (int k = 0; k < PER; ++k) p[k] *= inv;
        } else if (gate == 3) {   // the pick on the scores and the bias, the weights the sigmoid of the scores
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : ninf;
                p[k] = e < n_expert ? 1.0f / (1.0f + sycl::exp(-p[k])) : ninf;
            }
        } else if (gate == 4) {   // --cache-bias (kGateSoftmaxLogitAdd): the pick on the scaled scores and the bias;
                                  // the weights a softmax over the chosen experts' scores alone (below)
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : ninf;
            }
        } else {
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const float x = p[k];
                p[k] = gate == 1 ? 1.0f / (1.0f + sycl::exp(-x)) : sycl::sqrt(x > 20.0f ? x : sycl::log(1.0f + sycl::exp(x)));
            }
        }
        if (gate != 3 && gate != 4) {
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : ninf;
            }
        }
        // As CUDA's route_kernel: an expert whose score is NaN or -inf can still be picked (last, weight 0), so a row
        // never leaves the sentinel n_expert as an id, and under gate 4 a +inf score is FLT_MAX, so the chosen
        // experts' softmax gives it 1 and not 0 or NaN; finite scores are untouched.  The tests are on the bits, as
        // icpx's default floating-point model may take a comparison with NaN or an infinity as known.
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            if (e < n_expert) {
                if (nan_or_ninf(pick[k])) pick[k] = -FLT_MAX, p[k] = gate == 4 ? ninf : 0.0f;
                else if (gate == 4 && !finite_bits(p[k])) p[k] = FLT_MAX;
            }
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        const int k0 = (gate == 4 && bias_from_rank > 0) ? (bias_from_rank < n_used ? bias_from_rank : n_used) : 0;
        if (k0 > 0) {
            // --cache-bias-from-rank, as CUDA's route_kernel: slots [0, k0) pick on the unbiased scaled scores, the
            // rest on the biased scores among what is left, then the tail is sorted again by unbiased score (ties:
            // the lower expert)
            float raw_pick[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                raw_pick[k] = e < n_expert ? (!is_ninf(p[k]) ? p[k] : -FLT_MAX) : ninf;
            }
            for (int j = 0; j < n_used; ++j) {
                float best = ninf;
                int at = n_expert;
                if (j < k0) {
#pragma unroll
                    for (int k = 0; k < PER; ++k)
                        if (raw_pick[k] > best) best = raw_pick[k], at = lane + k * WARP;
                } else {
#pragma unroll
                    for (int k = 0; k < PER; ++k)
                        if (pick[k] > best) best = pick[k], at = lane + k * WARP;
                }
#pragma unroll
                for (int o = WARP / 2; o > 0; o >>= 1) {
                    const float b = shfl_xor(best, o);
                    const int a = shfl_xor(at, o);
                    if (b > best || (b == best && a < at)) best = b, at = a;
                }
                if (at >= n_expert) at = j < n_expert ? j : 0;
                float pw = ninf;
#pragma unroll
                for (int k = 0; k < PER; ++k)
                    if (lane + k * WARP == at) pw = p[k], raw_pick[k] = ninf, pick[k] = ninf;
                pw = shfl(pw, at % WARP);
                sum += pw;
                if (lane == j) mine = pw, my_id = at;
            }
            if (k0 < n_used) {
                float rem_v = (lane >= k0 && lane < n_used) ? mine : ninf;
                int rem_id = (lane >= k0 && lane < n_used) ? my_id : n_expert;
                float out_v = mine;
                int out_id = my_id;
                for (int s = k0; s < n_used; ++s) {
                    float best = rem_v;
                    int at = rem_id;
#pragma unroll
                    for (int o = WARP / 2; o > 0; o >>= 1) {
                        const float b = shfl_xor(best, o);
                        const int a = shfl_xor(at, o);
                        if (b > best || (b == best && a < at)) best = b, at = a;
                    }
                    if (lane == s) out_v = best, out_id = at;
                    if (rem_id == at) rem_v = ninf, rem_id = n_expert;
                }
                mine = out_v;
                my_id = out_id;
            }
        } else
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
            float pw = gate == 4 ? ninf : 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k)
                if (lane + k * WARP == at) pw = p[k], pick[k] = ninf;
            pw = shfl(pw, at % WARP);
            if (gate != 4 && (sycl::bit_cast<uint32_t>(pw) & 0x7f800000u) == 0x7f800000u) pw = 0.0f;   // NaN or an infinity
            sum += pw;
            if (lane == j) mine = pw, my_id = at;
        }
        if (gate == 4) {   // the chosen experts' softmax, as CUDA's route_kernel and Engine::route_cached() take it
            const bool finite = (sycl::bit_cast<uint32_t>(mine) & 0x7f800000u) != 0x7f800000u;
            const bool ok = lane < n_used && my_id >= 0 && my_id < n_expert && finite;
            float mx_c = ok ? mine : ninf;
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) mx_c = sycl::fmax(mx_c, shfl_xor(mx_c, o));
            const bool mx_finite = (sycl::bit_cast<uint32_t>(mx_c) & 0x7f800000u) != 0x7f800000u;
            const float wc = ok && mx_finite ? sycl::exp(mine - mx_c) : 0.0f;
            mine = wc;
            sum = warp_sum(wc);
        }
        if (lane >= n_used) return;
        if (my_id < 0 || my_id >= n_expert) {   // as CUDA's: an id in range with weight 0, never the sentinel
            ids[size_t(row) * n_used + lane] = 0;
            w[size_t(row) * n_used + lane] = 0.0f;
            return;
        }
        float v = mine;
        if (norm) v /= sycl::fmax(sum, 6.103515625e-5f);   // ggml's floor under the gate sum
        if (escale) v *= escale[my_id];
        if (w_scale != 0.0f) v *= w_scale;
        ids[size_t(row) * n_used + lane] = my_id;
        w[size_t(row) * n_used + lane] = v;
    });
}

}  // namespace

// gate 5, Inkling 2's sigmoid: inkling.cpp, at -fp-model=precise (see there)
void route_rows_gate5(const float* logits, int n_expert, int n_used, int rows, float in_scale, const float* bias,
                      const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream);

void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream,
                int gpu_route_top, float gpu_skip_weight, int gpu_skip_min, bool tail_renorm, uint32_t* skip_cnt,
                int bias_from_rank) {
    (void) gpu_skip_min;
    (void) tail_renorm;
    (void) skip_cnt;
    if (gpu_route_top > 0 || gpu_skip_weight > 0.f)
        throw std::invalid_argument("route_rows: GPU-native pruning is currently supported on Metal only");
    if (rows <= 0) return;
    if (n_expert > 16 * WARP || n_used > WARP || bias_from_rank < 0 || bias_from_rank > n_used)
        throw std::invalid_argument("route_rows: more than 512 experts, more than 32 a token, or bad bias_from_rank");
    if (gate == 5) {   // (CUDA's rank gate is gate 4's alone)
        route_rows_gate5(logits, n_expert, n_used, rows, in_scale, bias, escale, norm, w_scale, ids, w, stream);
        return;
    }
    const int r = bias_from_rank;
    if (n_expert <= 2 * WARP) route_launch<2>(logits, n_expert, n_used, rows, gate, in_scale, bias, escale, norm, w_scale, ids, w, r, stream);
    else if (n_expert <= 4 * WARP) route_launch<4>(logits, n_expert, n_used, rows, gate, in_scale, bias, escale, norm, w_scale, ids, w, r, stream);
    else if (n_expert <= 8 * WARP) route_launch<8>(logits, n_expert, n_used, rows, gate, in_scale, bias, escale, norm, w_scale, ids, w, r, stream);
    else route_launch<16>(logits, n_expert, n_used, rows, gate, in_scale, bias, escale, norm, w_scale, ids, w, r, stream);
}

namespace {

// CUDA's route_consensus_kernel: a work-group of up to 16 rows, a sub-group of 32 a row.  Pass 1 picks each row's
// unbiased Top-k0 and gathers every row's cold picks (no VRAM slot) into one set; pass 2 picks the rest of each row
// on the unbiased score plus vram_bias for an expert in VRAM or consensus_bias for one in that set; the tail is then
// sorted again by unbiased score, and the weights are the softmax over the chosen experts' unbiased scores.
template <int PER>
void route_consensus_launch(const float* logits, const void* const* slots, int n_expert, int n_used, int rows,
                            float in_scale, float vram_bias, float consensus_bias, int bias_from_rank, bool norm,
                            float w_scale, int32_t* ids, float* w, void* stream) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> forced(sycl::range<1>(32), h);   // up to 1024 experts
        h.parallel_for(grid(1, 1, 1, unsigned(rows) * WARP), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int tid = int(it.get_local_id(2));
            uint32_t* s_forced = forced.get_multi_ptr<sycl::access::decorated::no>().get();
            if (tid < 32) s_forced[tid] = 0u;
            sycl::group_barrier(it.get_group());
            const int row = tid / WARP, lane = tid % WARP;
            const int k0 = bias_from_rank < 0 ? 0 : (bias_from_rank < n_used ? bias_from_rank : n_used);
            const float ninf = -std::numeric_limits<float>::infinity();
            const float* lg = row < rows ? logits + size_t(row) * n_expert : nullptr;
            float p[PER], raw_p[PER];
            uint32_t picked_bits = 0u;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                float v = (row < rows && e < n_expert) ? lg[e] * in_scale : ninf;
                float rp = v;
                // as CUDA's: NaN and -inf stay pickable in p (never the sentinel id) with weight 0 in raw_p; +inf is
                // FLT_MAX in both, so the final softmax gives it 1; finite scores are untouched
                if (row < rows && e < n_expert) {
                    if (nan_or_ninf(v)) v = -FLT_MAX, rp = ninf;
                    else if (!finite_bits(v)) v = FLT_MAX, rp = FLT_MAX;
                }
                p[k] = v;
                raw_p[k] = rp;
            }
            float mine = 0.0f;
            int my_id = 0;
            for (int j = 0; j < k0; ++j) {
                float best = ninf;
                int at = n_expert;
#pragma unroll
                for (int k = 0; k < PER; ++k)
                    if (p[k] > best) best = p[k], at = lane + k * WARP;
#pragma unroll
                for (int o = WARP / 2; o > 0; o >>= 1) {
                    const float b = shfl_xor(best, o);
                    const int a = shfl_xor(at, o);
                    if (b > best || (b == best && a < at)) best = b, at = a;
                }
                if (at >= n_expert) at = j < n_expert ? j : 0;
                float pw = ninf;
#pragma unroll
                for (int k = 0; k < PER; ++k)
                    if (lane + k * WARP == at) pw = raw_p[k], p[k] = ninf, picked_bits |= (1u << k);
                pw = shfl(pw, at % WARP);
                if (lane == j) mine = pw, my_id = at;
                if (lane == 0 && row < rows && at < n_expert && !(slots != nullptr && slots[at] != nullptr))
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(s_forced[at >> 5])
                        .fetch_or(1u << (at & 31));
            }
            sycl::group_barrier(it.get_group());
            float pick[PER];
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int e = lane + k * WARP;
                if (row < rows && e < n_expert && !(picked_bits & (1u << k))) {
                    const bool in_vram = slots != nullptr && slots[e] != nullptr;
                    float bonus = 0.0f;
                    if (in_vram) bonus = vram_bias;
                    else if ((s_forced[e >> 5] >> (e & 31)) & 1u) bonus = consensus_bias;
                    float pk = raw_p[k] + bonus;
                    if (nan_or_ninf(pk)) pk = -FLT_MAX;
                    pick[k] = pk;
                } else {
                    pick[k] = ninf;
                }
            }
            for (int j = k0; j < n_used; ++j) {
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
                if (at >= n_expert) at = j < n_expert ? j : 0;
                float pw = ninf;
#pragma unroll
                for (int k = 0; k < PER; ++k)
                    if (lane + k * WARP == at) pw = raw_p[k], pick[k] = ninf;
                pw = shfl(pw, at % WARP);
                if (lane == j) mine = pw, my_id = at;
            }
            if (k0 < n_used) {
                float rem_v = (lane >= k0 && lane < n_used) ? mine : ninf;
                int rem_id = (lane >= k0 && lane < n_used) ? my_id : n_expert;
                float out_v = mine;
                int out_id = my_id;
                for (int s = k0; s < n_used; ++s) {
                    float best = rem_v;
                    int at = rem_id;
#pragma unroll
                    for (int o = WARP / 2; o > 0; o >>= 1) {
                        const float b = shfl_xor(best, o);
                        const int a = shfl_xor(at, o);
                        if (b > best || (b == best && a < at)) best = b, at = a;
                    }
                    if (lane == s) out_v = best, out_id = at;
                    if (rem_id == at) rem_v = ninf, rem_id = n_expert;
                }
                mine = out_v;
                my_id = out_id;
            }
            if (row >= rows) return;   // whole sub-groups
            const bool ok = lane < n_used && my_id >= 0 && my_id < n_expert && finite_bits(mine);
            float mx_c = ok ? mine : ninf;
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) mx_c = sycl::fmax(mx_c, shfl_xor(mx_c, o));
            const float wc = ok && finite_bits(mx_c) ? sycl::exp(mine - mx_c) : 0.0f;
            const float sum_c = warp_sum(wc);
            if (lane >= n_used) return;
            if (my_id < 0 || my_id >= n_expert) {   // a degenerate row: an id in range with weight 0
                ids[size_t(row) * n_used + lane] = 0;
                w[size_t(row) * n_used + lane] = 0.0f;
                return;
            }
            float v = wc;
            if (norm) v /= sycl::fmax(sum_c, 6.103515625e-5f);
            if (w_scale != 0.0f) v *= w_scale;
            ids[size_t(row) * n_used + lane] = my_id;
            w[size_t(row) * n_used + lane] = v;
        });
    });
}

}  // namespace

void route_rows_consensus(const float* logits, const void* const* slots, int n_expert, int n_used, int rows,
                          float in_scale, float vram_bias, float consensus_bias, int bias_from_rank, bool norm,
                          float w_scale, int32_t* ids, float* w, void* stream) {
    if (rows <= 0) return;
    if (n_expert < 1 || n_expert > 16 * WARP || n_used < 1 || n_used > WARP || n_used > n_expert ||
        bias_from_rank < 0 || bias_from_rank > n_used)
        throw std::invalid_argument("route_rows_consensus: invalid expert routing shape");
    constexpr int chunk = 16;   // CUDA's min(16, 1024 / WARP)
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int m = std::min(chunk, rows - r0);
        const float* lg = logits + size_t(r0) * size_t(n_expert);
        int32_t* out_ids = ids + size_t(r0) * size_t(n_used);
        float* out_w = w + size_t(r0) * size_t(n_used);
        if (n_expert <= 2 * WARP) route_consensus_launch<2>(lg, slots, n_expert, n_used, m, in_scale, vram_bias, consensus_bias, bias_from_rank, norm, w_scale, out_ids, out_w, stream);
        else if (n_expert <= 4 * WARP) route_consensus_launch<4>(lg, slots, n_expert, n_used, m, in_scale, vram_bias, consensus_bias, bias_from_rank, norm, w_scale, out_ids, out_w, stream);
        else if (n_expert <= 8 * WARP) route_consensus_launch<8>(lg, slots, n_expert, n_used, m, in_scale, vram_bias, consensus_bias, bias_from_rank, norm, w_scale, out_ids, out_w, stream);
        else route_consensus_launch<16>(lg, slots, n_expert, n_used, m, in_scale, vram_bias, consensus_bias, bias_from_rank, norm, w_scale, out_ids, out_w, stream);
    }
}

void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
        const size_t r = id[0], i = id[1], first = r * n_used;
        float s = 0.0f;
        for (int k = 0; k < n_used; ++k) s += w[first + k] * x[(first + k) * n + i];
        acc[r * n + i] += s;
    });
}

// moe_sum() of the experts' rows as halves (Mmq::mul_half()), the same order of sums
void moe_sum_half(const void* xh, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    const auto* x = static_cast<const sycl::half*>(xh);
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
        const size_t r = id[0], i = id[1], first = r * n_used;
        float s = 0.0f;
        for (int k = 0; k < n_used; ++k) s += w[first + k] * float(x[(first + k) * n + i]);
        acc[r * n + i] += s;
    });
}

void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) {
    q(stream).parallel_for(sycl::range<1>(size_t(rows)), [=](sycl::id<1> r) { w[r] *= scale[ids[r]]; });
}

// out = gelu(gate) * up, the tanh form ggml's CUDA backend computes
namespace {
inline float gelu(float x) {
    constexpr float c = 0.7978845608028654f, a = 0.044715f;
    return 0.5f * x * (1.0f + sycl::tanh(c * x * (1.0f + a * x * x)));
}
}  // namespace
void geglu(const float* gate, const float* up, float* out, int n, void* stream) {
    q(stream).parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) { out[i] = gelu(gate[i]) * up[i]; });
}
void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales) {
    ExpertScales s = scales ? *scales : ExpertScales{};
    q(stream).parallel_for(sycl::range<2>(size_t(rows), size_t(n)), [=](sycl::id<2> id) {
        const int r = (int) id[0], i = (int) id[1];
        const float* row = gate_up + size_t(r) * 2 * n;
        float sg = 1.0f, su = 1.0f;
        if (s.gate || s.up) {
            const int e = s.ids ? s.ids[r] : s.e[r];
            sg = s.gate ? s.gate[e] : 1.0f;
            su = s.up ? s.up[e] : 1.0f;
        }
        out[size_t(r) * n + i] = gelu(row[i] * sg) * (row[n + i] * su);
    });
}

}  // namespace strata::poly

namespace strata::poly {

// A prompt batch's attention: attend()'s kernel over all the call's tokens (a token's result is the one it gets
// alone).  No BLAS products and no learned position bias on SYCL yet.
bool attend_batch_mkl(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int rows, float* score,
                      size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads, float scale,
                      void* stream);   // blas.cpp

void attend_batch(void* blas, const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                  float* score, size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads, float scale,
                  void* stream, int window, int ring, bool whole, Kvq8 kq8, Kvq8 vq8, uint16_t* kwork, uint16_t* vwork,
                  size_t work_halves, const float* sinks, float* ml_out, const AttnBias* bias) {
    (void) blas, (void) work, (void) kwork, (void) vwork, (void) work_halves;
    if (bias && bias->table) throw std::runtime_error("attend_batch: no learned position bias on SYCL yet");
    if (kcache && vcache && !kq8.codes && !vq8.codes && !window && !ring && !whole && !sinks && !ml_out && !bias &&
        attend_batch_mkl(q, kcache, vcache, pos, rows, score, score_floats, work, out, dim, n_head, kv_heads, scale, stream))
        return;
    attend(q, kcache, vcache, pos, rows, score, rows, out, dim, n_head, kv_heads, scale, stream, window, ring, whole,
           nullptr, 0, score_floats, kq8, vq8, sinks, 0, ml_out);
}

}  // namespace strata::poly
