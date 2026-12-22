// poly_tests/inkling_parity.cpp - Inkling 2's Metal kernels (src/poly/inkling.metal) against CPU references written from
// inkling2.cu's arithmetic: the mixes, the attention with its bias by distance and sink (a token, a window's ring, a
// prompt batch, positions on the card), the one-token Q/K/V launch, the convolutions and clips of a call, SiTU and the
// loop controllers' gates.
#include "test_utils.hpp"
#include "inkling2_kernels.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>

using namespace strata::poly;
namespace kernels = strata::kernels;

namespace {

float sigm(float x) { return 1 / (1 + std::exp(-x)); }

uint16_t to_half(float f) {   // round to nearest even, the halves the caches hold
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int e = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e >= 31) return uint16_t(sign | 0x7c00);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        m |= 0x800000;
        const uint32_t shift = uint32_t(14 - e);
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1 && ((m & ((1u << (shift - 1)) - 1)) || (h & 1))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = uint32_t(e << 10) | (m >> 13);
    if ((m & 0x1000) && ((m & 0xfff) || (h & 1))) ++h;
    return uint16_t(sign | h);
}

float from_half(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    int e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ff, x;
    if (e == 0) {
        if (!m) x = sign;
        else {
            e = 1;
            while (!(m & 0x400)) m <<= 1, --e;
            x = sign | uint32_t(e - 15 + 127) << 23 | (m & 0x3ff) << 13;
        }
    } else if (e == 31) x = sign | 0x7f800000 | m << 13;
    else x = sign | uint32_t(e - 15 + 127) << 23 | m << 13;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ---- the mixes ----
void mix_ref(const std::vector<std::vector<float>>& s, const std::vector<float>& q, int nq, int n, int rows,
             std::vector<std::vector<float>>& out) {
    out.assign((size_t) nq, std::vector<float>((size_t) rows * n));
    for (int r = 0; r < rows; ++r) {
        std::vector<float> inv(s.size());
        std::vector<std::vector<float>> dot(s.size(), std::vector<float>((size_t) nq));
        for (size_t k = 0; k < s.size(); ++k) {
            double ss = 0;
            for (int i = 0; i < n; ++i) {
                const float v = s[k][(size_t) r * n + i];
                ss += v * v;
                for (int j = 0; j < nq; ++j) dot[k][(size_t) j] += v * q[(size_t) j * n + i];
            }
            inv[k] = 1 / std::sqrt(float(ss) / n + 1e-6f);
        }
        for (int j = 0; j < nq; ++j) {
            std::vector<float> v(s.size());
            float m = -INFINITY, total = 0;
            for (size_t k = 0; k < s.size(); ++k) m = std::max(m, v[k] = dot[k][(size_t) j] * inv[k] / std::sqrt(float(n)));
            for (size_t k = 0; k < s.size(); ++k) total += v[k] = std::exp(v[k] - m);
            for (int i = 0; i < n; ++i) {
                float acc = 0;
                for (size_t k = 0; k < s.size(); ++k) acc += v[k] / total * inv[k] * s[k][(size_t) r * n + i];
                out[(size_t) j][(size_t) r * n + i] = acc;
            }
        }
    }
}

void norm_ref(const float* x, const float* w, float* y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1 / std::sqrt(float(ss) / n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.f);
}

int mixes() {
    const int n = 2304, rows = 2, ns = 3, nq = 3;
    std::vector<std::vector<float>> s;
    for (int k = 0; k < ns; ++k) {
        auto v = values((size_t) rows * n, 1.f + k);
        for (size_t i = 0; i < v.size(); ++i) v[i] += 0.3f * std::cos(float(i * (k + 2)) * 0.011f);
        s.push_back(v);
    }
    auto q = values((size_t) nq * n, .05f), w = values(n, .9f);
    std::vector<std::vector<float>> ref;
    mix_ref(s, q, nq, n, rows, ref);
    Buffer S0(s[0]), S1(s[1]), S2(s[2]), Q(q), W(w), O0(rows * n * 4), O1(rows * n * 4), O2(rows * n * 4),
        N(rows * n * 4), Q8(kernels::native_q8_1_bytes(n));
    InkStates st;
    st.p[0] = S0.as(), st.p[1] = S1.as(), st.p[2] = S2.as(), st.n = 3;
    float* out[3] = {O0.as(), O1.as(), O2.as()};
    ink_mix_norm(st, Q.as(), nq, out, n, rows, W.as(), N.as(), 1e-6f, nullptr);
    int bad = compare(O0.read(rows * n), ref[0], "ink_mix out 0") + compare(O1.read(rows * n), ref[1], "ink_mix out 1") +
              compare(O2.read(rows * n), ref[2], "ink_mix out 2");
    std::vector<float> nref((size_t) rows * n);
    for (int r = 0; r < rows; ++r) norm_ref(ref[0].data() + r * n, w.data(), nref.data() + r * n, n, 1e-6f);
    bad += compare(N.read(rows * n), nref, "ink_mix_norm");
    // one row with its q8: the norm's rows quantized as native_quantize_q8_1() does it
    ink_mix_norm(st, Q.as(), 1, out, n, 1, W.as(), N.as(), 1e-6f, nullptr, Q8.as(), true);
    Buffer Q8b(kernels::native_q8_1_bytes(n));
    kernels::native_quantize_q8_1(N.as(), Q8b.as(), n, 1, nullptr);
    const auto a = Q8.read<uint8_t>(kernels::native_q8_1_bytes(n)), b = Q8b.read<uint8_t>(kernels::native_q8_1_bytes(n));
    const int q8bad = a != b;
    std::printf("ink_mix_norm q8: %s\n", q8bad ? "DIFFERS from native_quantize_q8_1" : "the same bytes");
    return bad + q8bad;
}

// ---- the attention ----
struct AttnCase {
    const char* name;
    int rows, pos, window, ring, extent;
    bool at;
    bool batch = false;   ///< ink_attend_batch(): the matrix units' kernel, q and the weights in fp16
    int nh = 6;
    int fmt = 0;          ///< 0 fp16, 1 fp8, 2 q8_0, 3 q4_0
};

int attention(const AttnCase& c) {
    const int nh = c.nh, nkv = 2, dim = 128, nrel = 16, per = nh / nkv;
    const int cells = c.ring ? c.ring : c.pos + c.rows;
    const float scale = 1 / std::sqrt(float(dim));
    auto q = values((size_t) c.rows * nh * dim, .6f), r = values((size_t) c.rows * nh * nrel, .4f),
         sink = values((size_t) c.rows * nh, 1.5f), bias = values((size_t) nrel * c.extent, .3f),
         gate = values((size_t) c.rows * nh * dim, 2.f);
    auto kf = values((size_t) cells * nkv * dim, .8f), vf = values((size_t) cells * nkv * dim, 1.1f);
    for (size_t i = 0; i < kf.size(); ++i) kf[i] += 0.2f * std::cos(float(i) * 0.013f);
    const size_t row_b = c.fmt == 0 ? size_t(nkv) * dim * 2
                       : c.fmt == 1 ? ink_kv8_row(nkv, dim)
                       : c.fmt == 2 ? ink_kvq8_row(nkv, dim)
                                    : ink_kvq4_row(nkv, dim);
    Buffer Q(q), R(r), SK(sink), B(bias), G(gate), K(size_t(cells) * row_b), V(size_t(cells) * row_b),
        O((size_t) c.rows * nh * dim * 4), SC(4 * 1024), AT(2 * c.rows * 8), Q8(kernels::native_q8_1_bytes(nh * dim));
    std::vector<float> kd(kf.size()), vd(vf.size());
    if (c.fmt == 0) {
        std::vector<uint16_t> kh(kf.size()), vh(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) {
            kh[i] = to_half(kf[i]); vh[i] = to_half(vf[i]);
            kd[i] = from_half(kh[i]); vd[i] = from_half(vh[i]);
        }
        K.put(kh.data(), kh.size() * 2);
        V.put(vh.data(), vh.size() * 2);
    } else {
        // Store through ink_clips (exercises GPU quantization) and decode on CPU for exact reference!
        Buffer KF(kf), VF(vf);
        InkClips cl;
        cl.x[0] = KF.as(), cl.x[1] = VF.as();
        cl.dim[0] = cl.dim[1] = dim;
        cl.heads[0] = cl.heads[1] = nkv;
        cl.thr[0] = 1e6f; cl.rms[1] = true; cl.eps = 1e-6f;
        cl.cache[0] = K.as<uint16_t>(); cl.cache[1] = V.as<uint16_t>();
        cl.rows = cells; cl.ring = 0;
        cl.kv8 = (c.fmt == 1); cl.kvq8 = (c.fmt == 2); cl.kvq4 = (c.fmt == 3);
        ink_clips(cl, nullptr);
        auto e4m3 = [](uint8_t u) -> float {
            uint32_t s = uint32_t(u >> 7) << 31, e = (u >> 3) & 15u, m = u & 7u;
            if (e == 0u) return m ? std::ldexp(float(m), -9) * (s ? -1.f : 1.f) : 0.f;
            if (e == 15u && m == 7u) return NAN;
            uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
            float f; std::memcpy(&f, &bits, 4); return f;
        };
        auto dec = [&](const std::vector<uint8_t>& raw, std::vector<float>& out) {
            for (int row = 0; row < cells; ++row) {
                const uint8_t* rp = raw.data() + size_t(row) * row_b;
                for (int h = 0; h < nkv; ++h)
                    for (int i = 0; i < dim; ++i) {
                        const size_t idx = (size_t(row) * nkv + h) * dim + i;
                        if (c.fmt == 1) {
                            float sc; std::memcpy(&sc, rp + size_t(nkv) * dim + size_t(h) * 4, 4);
                            out[idx] = e4m3(rp[size_t(h) * dim + i]) * sc;
                        } else if (c.fmt == 2) {
                            uint16_t sh; std::memcpy(&sh, rp + size_t(nkv) * dim + ((size_t(h) * dim + i) >> 5) * 2, 2);
                            out[idx] = float(int8_t(rp[size_t(h) * dim + i])) * from_half(sh);
                        } else {
                            const size_t blk = (size_t(h) * dim + i) >> 5;
                            uint16_t sh; std::memcpy(&sh, rp + size_t(nkv) * dim / 2 + blk * 2, 2);
                            const uint8_t byte = rp[blk * 16 + (i & 15)];
                            const int qv = ((i & 31) < 16 ? (byte & 15) : (byte >> 4)) - 8;
                            out[idx] = float(qv) * from_half(sh);
                        }
                    }
            }
        };
        dec(K.read<uint8_t>(size_t(cells) * row_b), kd);
        dec(V.read<uint8_t>(size_t(cells) * row_b), vd);
    }
    std::vector<float> ref((size_t) c.rows * nh * dim);
    for (int t = 0; t < c.rows; ++t) {
        const long p = c.pos + t, lo = c.window > 0 ? std::max<long>(0, p - c.window + 1) : 0;
        for (int h = 0; h < nh; ++h) {
            const int g = h / per;
            std::vector<double> sc;
            double m = 0;   // the extra term's score
            for (long j = lo; j <= p; ++j) {
                const size_t cell = size_t(c.ring ? j % c.ring : j);
                double d = 0;
                for (int i = 0; i < dim; ++i)
                    d += double(q[((size_t) t * nh + h) * dim + i]) * scale * kd[(cell * nkv + g) * dim + i];
                const long dist = p - j;
                if (dist < c.extent)
                    for (int i = 0; i < nrel; ++i) d += double(r[((size_t) t * nh + h) * nrel + i]) * bias[dist * nrel + i];
                d -= sink[(size_t) t * nh + h];
                sc.push_back(d);
                m = std::max(m, d);
            }
            double total = std::exp(-m);
            std::vector<double> acc(dim);
            for (long j = lo; j <= p; ++j) {
                const size_t cell = size_t(c.ring ? j % c.ring : j);
                const double w = std::exp(sc[size_t(j - lo)] - m);
                total += w;
                for (int i = 0; i < dim; ++i) acc[i] += w * vd[(cell * nkv + g) * dim + i];
            }
            for (int i = 0; i < dim; ++i) {
                const size_t at = ((size_t) t * nh + h) * dim + i;
                ref[at] = float(acc[i] / total) * sigm(gate[at]);
            }
        }
    }
    std::vector<long long> at(2 * (size_t) c.rows);
    for (int t = 0; t < c.rows; ++t) at[2 * t] = c.pos + t;
    AT.put(at.data(), at.size() * 8);
    InkAttn a;
    a.q = Q.as(), a.r = R.as(), a.sink = SK.as(), a.keys = K.as<uint16_t>(), a.vals = V.as<uint16_t>();
    a.rel_bias = B.as(), a.gate = G.as(), a.out = O.as(), a.score = SC.as(), a.score_n = 1024;
    a.pos = c.at ? 0 : c.pos, a.at = c.at ? AT.as<long long>() : nullptr, a.room = c.at ? c.pos + c.rows : 0;
    a.rows = c.rows, a.n_head = nh, a.n_kv = nkv, a.dim = dim, a.n_rel = nrel, a.extent = c.extent;
    a.window = c.window, a.ring = c.ring, a.scale = scale;
    a.kv8 = (c.fmt == 1); a.kvq8 = (c.fmt == 2); a.kvq4 = (c.fmt == 3);
    if (c.rows == 1) a.q8 = Q8.as();
    if (c.batch) {
        strata::gpu::metal::set_optimize(true);
        ink_attend_batch(a, nullptr);
        strata::gpu::metal::set_optimize(false);
    } else {
        ink_attend(a, nullptr);
    }
    int bad = compare(O.read(ref.size()), ref, c.name, c.batch ? 5e-3f : 2e-4f);
    if (c.rows == 1) {
        Buffer Q8b(kernels::native_q8_1_bytes(nh * dim));
        kernels::native_quantize_q8_1(O.as(), Q8b.as(), nh * dim, 1, nullptr);
        const size_t nb = kernels::native_q8_1_bytes(nh * dim);
        const bool same = Q8.read<uint8_t>(nb) == Q8b.read<uint8_t>(nb);
        std::printf("%s q8: %s\n", c.name, same ? "the same bytes" : "DIFFERS from native_quantize_q8_1");
        bad += !same;
    }
    return bad;
}

// ---- the convolutions ----
float conv_ref(const std::vector<float>& x, const std::vector<float>& state, const std::vector<float>& w, const float* dyn,
               int ch, int heads, int taps, int t, int c, float norm) {
    float past[8];
    for (int k = 0; k < taps; ++k) {
        const int u = t - k;
        past[k] = u >= 0 ? x[(size_t) u * ch + c] : state[(size_t) (taps - 1 + u) * ch + c];
    }
    float acc = 0;
    for (int j = 0; j < taps; ++j) acc += past[taps - 1 - j] * w[(size_t) c * taps + j];
    if (dyn) {
        const int head = c / (ch / heads);
        for (int lag = 0; lag < taps; ++lag) acc += past[lag] * dyn[((size_t) t * heads + head) * taps + lag];
    }
    return (past[0] + acc) * norm;
}

void state_ref(const std::vector<float>& x, std::vector<float>& state, int ch, int taps, int rows) {
    const int keep = taps - 1;
    std::vector<float> s = state;
    for (int k = 0; k < keep; ++k)
        for (int c = 0; c < ch; ++c) {
            const int u = rows - keep + k;
            s[(size_t) k * ch + c] = u >= 0 ? x[(size_t) u * ch + c] : state[(size_t) (keep + u) * ch + c];
        }
    state = s;
}

int convolutions(int rows) {
    const int heads = 8, dim = 128, ch = heads * dim, taps = 4;
    auto x = values((size_t) rows * ch, .9f), state = values((size_t) (taps - 1) * ch, .7f), w = values((size_t) ch * taps, .3f),
         dyn = values((size_t) rows * heads * taps, .2f);
    std::vector<float> out((size_t) rows * ch);
    const float norm = 1 / std::sqrt(float(2 * taps + 1));
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < ch; ++c) out[(size_t) t * ch + c] = conv_ref(x, state, w, dyn.data(), ch, heads, taps, t, c, norm);
    // snapshots after tokens 0 and 2
    std::vector<float> snap(2 * state.size());
    for (int k = 0; k < 2; ++k) {
        std::vector<float> s = state;
        state_ref(x, s, ch, taps, k == 0 ? 1 : 3);
        std::copy(s.begin(), s.end(), snap.begin() + (long) k * state.size());
    }
    std::vector<float> after = state;
    state_ref(x, after, ch, taps, rows);
    Buffer X(x), ST(state), W(w), D(dyn), O(out.size() * 4), SN(snap.size() * 4);
    ink_conv(X.as(), ST.as(), W.as(), D.as(), O.as(), ch, heads, taps, rows, nullptr, SN.as(), state.size(), 0b101u);
    char label[64];
    std::snprintf(label, sizeof label, "ink_conv %d rows", rows);
    int bad = compare(O.read(out.size()), out, label);
    std::snprintf(label, sizeof label, "ink_conv %d rows: state", rows);
    bad += compare(ST.read(after.size()), after, label);
    std::snprintf(label, sizeof label, "ink_conv %d rows: snapshots", rows);
    return bad + compare(SN.read(snap.size()), snap, label);
}

// ---- a convolution's add fused with the next mix (ink_conv_mix(), ink_conv_mix_rows()) ----
// Inkling 2 Mini's width; the launch fits the pipeline's threadgroup limit (832 on an M1 Max, 1,024 elsewhere).
int conv_mixes(int rows, int nq) {
    const int n = 2304, taps = 4, ns = 3;
    const float a = .5f, eps = 1e-6f, cnorm = 1 / std::sqrt(float(taps + 1));
    auto x = values((size_t) rows * n, .9f), state = values((size_t) (taps - 1) * n, .7f), w = values((size_t) n * taps, .3f),
         acc = values((size_t) rows * n, 1.2f), s0 = values((size_t) rows * n, 1.f), s1 = values((size_t) rows * n, 1.5f),
         q = values((size_t) nq * n, .05f), nw = values(n, .9f);
    std::vector<float> ao((size_t) rows * n), acc2 = acc;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < n; ++i) {
            const size_t k = (size_t) t * n + i;
            ao[k] = conv_ref(x, state, w, nullptr, n, 1, taps, t, i, cnorm);
            acc2[k] = acc[k] + ao[k] * a;
        }
    std::vector<std::vector<float>> ref;
    mix_ref({s0, s1, acc2}, q, nq, n, rows, ref);
    std::vector<float> nref((size_t) rows * n);
    for (int r = 0; r < rows; ++r) norm_ref(ref[0].data() + (size_t) r * n, nw.data(), nref.data() + (size_t) r * n, n, eps);
    const size_t bytes = (size_t) rows * n * 4;
    Buffer X(x), ST(state), W(w), AO(bytes), AC(acc), S0(s0), S1(s1), Q(q), NW(nw), N(bytes), O0(bytes), O1(bytes), O2(bytes);
    InkStates st;
    st.p[0] = S0.as(), st.p[1] = S1.as(), st.p[2] = AC.as(), st.n = ns;
    float* out[3] = {O0.as(), O1.as(), O2.as()};
    char label[64];
    const char* what = rows == 1 ? "ink_conv_mix" : "ink_conv_mix_rows";
    if (rows == 1)
        ink_conv_mix(X.as(), ST.as(), W.as(), AO.as(), AC.as(), nullptr, a, 0, taps, st, Q.as(), nq, out, n, NW.as(),
                     N.as(), eps, nullptr);
    else
        ink_conv_mix_rows(X.as(), ST.as(), W.as(), AO.as(), AC.as(), nullptr, a, 0, taps, st, Q.as(), nq, out, n, rows,
                          NW.as(), N.as(), eps, nullptr);
    std::snprintf(label, sizeof label, "%s %d rows, %d queries: conv", what, rows, nq);
    int bad = compare(AO.read(ao.size()), ao, label);
    std::snprintf(label, sizeof label, "%s %d rows, %d queries: acc", what, rows, nq);
    bad += compare(AC.read(acc2.size()), acc2, label);
    Buffer* outs[3] = {&O0, &O1, &O2};
    for (int j = 0; j < nq; ++j) {
        std::snprintf(label, sizeof label, "%s %d rows, %d queries: out %d", what, rows, nq, j);
        bad += compare(outs[j]->read(rows * n), ref[(size_t) j], label);
    }
    std::snprintf(label, sizeof label, "%s %d rows, %d queries: norm", what, rows, nq);
    bad += compare(N.read(nref.size()), nref, label);
    if (rows == 1) {
        std::vector<float> after = state;
        state_ref(x, after, n, taps, 1);
        std::snprintf(label, sizeof label, "%s: state", what);
        bad += compare(ST.read(after.size()), after, label);
    }
    return bad;
}

// ---- one token's Q, K and V (ink_qkv()) and a call's clips (ink_clips()) ----
void clip_ref(float* v, const float* sc, float thr, int dim, float alpha, float floor_, long p) {
    double ss = 0;
    for (int i = 0; i < dim; ++i) {
        const float y = sc ? v[i] * sc[i] : v[i];
        ss += y * y;
    }
    float f = std::min(thr / (std::sqrt(float(ss)) + 1e-6f), 1.f);
    if (alpha > 0) f *= 1 + alpha * std::log(std::max(1.f, float(p + 1) / floor_));
    for (int i = 0; i < dim; ++i) v[i] = (sc ? v[i] * sc[i] : v[i]) * f;
}

void rms_ref(float* v, int dim, float eps) {
    double ss = 0;
    for (int i = 0; i < dim; ++i) ss += v[i] * v[i];
    const float f = 1 / std::sqrt(float(ss) / dim + eps);
    for (int i = 0; i < dim; ++i) v[i] *= f;
}

int qkv() {
    const int nh = 6, nkv = 2, dim = 128, nrel = 16, taps = 4, ch = nkv * dim, ring = 40;
    const long pos = 9000;
    const float thr = 3.f, rthr = 2.f, alpha = .1f, floor_ = 8192.f, eps = 1e-6f;
    auto q = values((size_t) nh * dim, 2.f), qs = values((size_t) nh * dim, 1.f), r = values((size_t) nh * nrel, 3.f),
         rs = values((size_t) nh * nrel, .8f), kraw = values(ch, 1.3f), vraw = values(ch, .7f),
         kst = values((size_t) (taps - 1) * ch, .5f), vst = values((size_t) (taps - 1) * ch, .6f), kw = values((size_t) ch * taps, .4f),
         vw = values((size_t) ch * taps, .35f), kd = values((size_t) nkv * taps, .2f), vd = values((size_t) nkv * taps, .25f);
    std::vector<float> rq = q, rr = r, rk(ch), rv(ch), rkst = kst, rvst = vst;
    for (int h = 0; h < nh; ++h) clip_ref(rq.data() + h * dim, qs.data() + h * dim, thr, dim, alpha, floor_, pos);
    for (int h = 0; h < nh; ++h) clip_ref(rr.data() + h * nrel, rs.data() + h * nrel, rthr, nrel, alpha, floor_, pos);
    const float norm = 1 / std::sqrt(float(2 * taps + 1));
    for (int c = 0; c < ch; ++c) {
        rk[c] = conv_ref(kraw, kst, kw, kd.data(), ch, nkv, taps, 0, c, norm);
        rv[c] = conv_ref(vraw, vst, vw, vd.data(), ch, nkv, taps, 0, c, norm);
    }
    state_ref(kraw, rkst, ch, taps, 1);
    state_ref(vraw, rvst, ch, taps, 1);
    for (int h = 0; h < nkv; ++h) {
        clip_ref(rk.data() + h * dim, nullptr, thr, dim, 0, 1, pos);
        rms_ref(rv.data() + h * dim, dim, eps);
    }
    std::vector<float> keys((size_t) ring * ch), vals = keys;
    const size_t cell = size_t(pos % ring);
    for (int i = 0; i < ch; ++i) keys[cell * ch + i] = from_half(to_half(rk[i])), vals[cell * ch + i] = from_half(to_half(rv[i]));
    Buffer Q(q), QS(qs), R(r), RS(rs), KR(kraw), VR(vraw), KS(kst), VS(vst), KW(kw), VW(vw), KD(kd), VD(vd), K(ch * 4),
        V(ch * 4), KC((size_t) ring * ch * 2), VC((size_t) ring * ch * 2);
    std::vector<uint16_t> zeros((size_t) ring * ch);
    KC.put(zeros.data(), zeros.size() * 2);
    VC.put(zeros.data(), zeros.size() * 2);
    InkQkv a;
    a.q = Q.as(), a.q_scale = QS.as(), a.r = R.as(), a.r_scale = RS.as(), a.kraw = KR.as(), a.vraw = VR.as();
    a.kstate = KS.as(), a.vstate = VS.as(), a.kw = KW.as(), a.vw = VW.as(), a.kdyn = KD.as(), a.vdyn = VD.as();
    a.k = K.as(), a.v = V.as(), a.keys = KC.as<uint16_t>(), a.vals = VC.as<uint16_t>(), a.pos = pos;
    a.qk_thr = thr, a.rel_thr = rthr, a.alpha = alpha, a.floor = floor_, a.eps = eps;
    a.n_head = nh, a.n_kv = nkv, a.dim = dim, a.n_rel = nrel, a.taps = taps, a.ring = ring;
    ink_qkv(a, nullptr);
    int bad = compare(Q.read(rq.size()), rq, "ink_qkv q") + compare(R.read(rr.size()), rr, "ink_qkv r") +
              compare(K.read(ch), rk, "ink_qkv k") + compare(V.read(ch), rv, "ink_qkv v") +
              compare(KS.read(rkst.size()), rkst, "ink_qkv k state") + compare(VS.read(rvst.size()), rvst, "ink_qkv v state");
    const auto half_rows = [](const Buffer& b, size_t n) {
        std::vector<float> f(n);
        const auto h = b.read<uint16_t>(n);
        for (size_t i = 0; i < n; ++i) f[i] = from_half(h[i]);
        return f;
    };
    bad += compare(half_rows(KC, keys.size()), keys, "ink_qkv key cache") + compare(half_rows(VC, vals.size()), vals, "ink_qkv value cache");

    // the same clips for a call of 5 tokens (ink_clips()), positions on the card, the caches a ring
    const int rows = 5;
    auto q5 = values((size_t) rows * nh * dim, 2.f), k5 = values((size_t) rows * ch, 1.5f), v5 = values((size_t) rows * ch, .9f),
         r5 = values((size_t) rows * nh * nrel, 3.f);
    std::vector<float> eq = q5, ek = k5, ev = v5, er = r5, ekeys((size_t) ring * ch), evals = ekeys;
    const long p0 = 77;
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < nh; ++h) {
            clip_ref(eq.data() + ((size_t) t * nh + h) * dim, qs.data() + h * dim, thr, dim, alpha, floor_, p0 + t);
            clip_ref(er.data() + ((size_t) t * nh + h) * nrel, rs.data() + h * nrel, rthr, nrel, alpha, floor_, p0 + t);
        }
        for (int h = 0; h < nkv; ++h) {
            clip_ref(ek.data() + ((size_t) t * nkv + h) * dim, nullptr, thr, dim, 0, 1, p0 + t);
            rms_ref(ev.data() + ((size_t) t * nkv + h) * dim, dim, eps);
        }
        const size_t c5 = size_t((p0 + t) % ring);
        for (int i = 0; i < ch; ++i) {
            ekeys[c5 * ch + i] = from_half(to_half(ek[(size_t) t * ch + i]));
            evals[c5 * ch + i] = from_half(to_half(ev[(size_t) t * ch + i]));
        }
    }
    Buffer Q5(q5), K5(k5), V5(v5), R5(r5), AT(2 * rows * 8);
    std::vector<long long> at(2 * rows);
    for (int t = 0; t < rows; ++t) at[2 * t] = p0 + t;
    AT.put(at.data(), at.size() * 8);
    KC.put(zeros.data(), zeros.size() * 2);
    VC.put(zeros.data(), zeros.size() * 2);
    InkClips c;
    float* xs[4] = {Q5.as(), K5.as(), V5.as(), R5.as()};
    const float* scs[4] = {QS.as(), nullptr, nullptr, RS.as()};
    const float thrs[4] = {thr, thr, 0, rthr}, als[4] = {alpha, 0, 0, alpha}, fls[4] = {floor_, 1, 1, floor_};
    const int dims[4] = {dim, dim, dim, nrel}, hs[4] = {nh, nkv, nkv, nh};
    for (int j = 0; j < 4; ++j) {
        c.x[j] = xs[j], c.scale[j] = scs[j], c.thr[j] = thrs[j], c.alpha[j] = als[j], c.floor[j] = fls[j];
        c.dim[j] = dims[j], c.heads[j] = hs[j];
    }
    c.rms[2] = true, c.eps = eps, c.at = AT.as<long long>(), c.rows = rows, c.cache[1] = KC.as<uint16_t>();
    c.cache[2] = VC.as<uint16_t>(), c.ring = ring;
    ink_clips(c, nullptr);
    bad += compare(Q5.read(eq.size()), eq, "ink_clips q") + compare(K5.read(ek.size()), ek, "ink_clips k") +
           compare(V5.read(ev.size()), ev, "ink_clips v") + compare(R5.read(er.size()), er, "ink_clips r") +
           compare(half_rows(KC, ekeys.size()), ekeys, "ink_clips key ring") +
           compare(half_rows(VC, evals.size()), evals, "ink_clips value ring");
    return bad;
}

// ---- SiTU and the gates ----
int situ_gates() {
    const int n = 1152, rows = 3, experts = 5, rank = 64, ne = 2304;
    const float beta = 4, lb = 25;
    auto gu = values((size_t) rows * 2 * n, 9.f), gs = values(experts, .5f), us = values(experts, .7f);
    for (float& v : gs) v += 1.f;
    for (float& v : us) v += 1.f;
    const int ids[rows] = {4, 0, 2};
    std::vector<float> ref((size_t) rows * n);
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < n; ++i) {
            const float g = gu[(size_t) r * 2 * n + i] * gs[ids[r]];
            const float u = lb * std::tanh(gu[(size_t) r * 2 * n + n + i] * us[ids[r]] / lb);
            ref[(size_t) r * n + i] = beta * std::tanh(g / beta) * sigm(g) * u;
        }
    Buffer GU(gu), GS(gs), US(us), ID(sizeof ids), O(ref.size() * 4), Q8(kernels::native_q8_1_bytes(n, rows)),
        Q8b(kernels::native_q8_1_bytes(n, rows));
    ID.put(ids, sizeof ids);
    ExpertScales es;
    es.gate = GS.as(), es.up = US.as(), es.ids = ID.as<int32_t>();
    situ_rows(GU.as(), O.as(), n, rows, beta, lb, nullptr, Q8.as(), &es);
    int bad = compare(O.read(ref.size()), ref, "situ_rows", 1e-4f);
    kernels::native_quantize_q8_1(O.as(), Q8b.as(), n * rows, 1, nullptr);
    const size_t nb = kernels::native_q8_1_bytes(n, rows);
    const bool same = Q8.read<uint8_t>(nb) == Q8b.read<uint8_t>(nb);
    std::printf("situ_rows q8: %s\n", same ? "the same bytes" : "DIFFERS from native_quantize_q8_1");
    bad += !same;
    Buffer Q8_null(nb);
    situ_rows(GU.as(), nullptr, n, rows, beta, lb, nullptr, Q8_null.as(), &es);
    const bool same_null = Q8_null.read<uint8_t>(nb) == Q8.read<uint8_t>(nb);
    std::printf("situ_rows q8 (out=nullptr): %s\n", same_null ? "the same bytes" : "DIFFERS from out!=nullptr");
    bad += !same_null;

    // three controllers' gain and forget products and gates (ink_control3_gate()), one cur shared as out[0]
    auto cur = values(ne, 1.f), m0 = values(ne, .8f), m1 = values(ne, .9f), m2 = values(ne, 1.1f);
    std::vector<std::vector<float>> ch, gw, fw;
    for (int j = 0; j < 3; ++j) {
        ch.push_back(values(rank, .3f + .1f * j));
        gw.push_back(values((size_t) ne * rank, .05f * (j + 1)));
        fw.push_back(values((size_t) ne * rank, .04f * (j + 1)));
    }
    const std::vector<float>* msg[3] = {&m0, &m1, &m2};
    std::vector<std::vector<float>> want(3, std::vector<float>(ne));
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < ne; ++i) {
            float g = 0, f = 0;
            for (int k = 0; k < rank; ++k) {
                g += gw[j][(size_t) i * rank + k] * ch[j][k];
                f += fw[j][(size_t) i * rank + k] * ch[j][k];
            }
            want[j][i] = cur[i] - std::tanh(f) * cur[i] + std::tanh(g) * (*msg[j])[i];
        }
    Buffer C(cur), M0(m0), M1(m1), M2(m2), C0(ch[0]), C1(ch[1]), C2(ch[2]), G0(gw[0]), G1(gw[1]), G2(gw[2]), F0(fw[0]),
        F1(fw[1]), F2(fw[2]), O1(ne * 4), O2(ne * 4);
    const float* cs[3] = {C.as(), C.as(), C.as()};
    const float* ms[3] = {M0.as(), M1.as(), M2.as()};
    const float* chs[3] = {C0.as(), C1.as(), C2.as()};
    const void* gws[3] = {G0.as(), G1.as(), G2.as()};
    const void* fws[3] = {F0.as(), F1.as(), F2.as()};
    float* outs[3] = {C.as(), O1.as(), O2.as()};
    ink_control3_gate(cs, ms, chs, gws, fws, outs, ne, rank, nullptr, 3, false);
    bad += compare(C.read(ne), want[0], "ink_control3_gate 0", 1e-4f) + compare(O1.read(ne), want[1], "ink_control3_gate 1", 1e-4f) +
           compare(O2.read(ne), want[2], "ink_control3_gate 2", 1e-4f);

    // Vectorized ink_control3_gate_v4 & fallback: BF16 + F32, count = 1 & 3, rows = 1 & 3, aligned (2304) & odd (2307) n
    auto to_bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return uint16_t(u >> 16);
    };
    auto from_bf16 = [](uint16_t b) {
        uint32_t u = uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (int test_n : {2304, 2307}) {
        for (int test_rank : {64, 30}) {
            for (int test_rows : {1, 3}) {
                for (int test_count : {1, 3}) {
                    for (bool bf16 : {false, true}) {
                        auto c_in = values((size_t) test_rows * test_n, 1.0f);
                        std::vector<std::vector<float>> m_in(3), ch_in(3), gw_f(3), fw_f(3), exp_out(3);
                        std::vector<std::vector<uint16_t>> gw_b(3), fw_b(3);
                        for (int j = 0; j < test_count; ++j) {
                            m_in[j] = values((size_t) test_rows * test_n, 0.8f + 0.1f * j);
                            ch_in[j] = values((size_t) test_rows * test_rank, 0.3f + 0.1f * j);
                            gw_f[j] = values((size_t) test_n * test_rank, 0.05f * (j + 1));
                            fw_f[j] = values((size_t) test_n * test_rank, 0.04f * (j + 1));
                            gw_b[j].resize(gw_f[j].size());
                            fw_b[j].resize(fw_f[j].size());
                            for (size_t idx = 0; idx < gw_f[j].size(); ++idx) {
                                gw_b[j][idx] = to_bf16(gw_f[j][idx]);
                                fw_b[j][idx] = to_bf16(fw_f[j][idx]);
                            }
                            exp_out[j].resize((size_t) test_rows * test_n);
                            for (int r = 0; r < test_rows; ++r)
                                for (int i = 0; i < test_n; ++i) {
                                    double g = 0, f = 0;
                                    for (int k = 0; k < test_rank; ++k) {
                                        const float gv = bf16 ? from_bf16(gw_b[j][(size_t) i * test_rank + k])
                                                              : gw_f[j][(size_t) i * test_rank + k];
                                        const float fv = bf16 ? from_bf16(fw_b[j][(size_t) i * test_rank + k])
                                                              : fw_f[j][(size_t) i * test_rank + k];
                                        const float cv = ch_in[j][(size_t) r * test_rank + k];
                                        g += double(gv) * cv;
                                        f += double(fv) * cv;
                                    }
                                    const size_t pos = (size_t) r * test_n + i;
                                    exp_out[j][pos] = c_in[pos] - std::tanh(float(f)) * c_in[pos] +
                                                      std::tanh(float(g)) * m_in[j][pos];
                                }
                        }
                        Buffer dC(c_in), dM0(m_in[0]), dM1(test_count > 1 ? m_in[1] : m_in[0]),
                            dM2(test_count > 2 ? m_in[2] : m_in[0]);
                        Buffer dCh0(ch_in[0]), dCh1(test_count > 1 ? ch_in[1] : ch_in[0]),
                            dCh2(test_count > 2 ? ch_in[2] : ch_in[0]);
                        const size_t wb = (bf16 ? 2u : 4u) * (size_t) test_n * test_rank;
                        Buffer dG0(wb), dG1(wb), dG2(wb), dF0(wb), dF1(wb), dF2(wb);
                        Buffer* dGs[3] = {&dG0, &dG1, &dG2};
                        Buffer* dFs[3] = {&dF0, &dF1, &dF2};
                        for (int j = 0; j < test_count; ++j) {
                            if (bf16) {
                                dGs[j]->put(gw_b[j].data(), wb);
                                dFs[j]->put(fw_b[j].data(), wb);
                            } else {
                                dGs[j]->put(gw_f[j].data(), wb);
                                dFs[j]->put(fw_f[j].data(), wb);
                            }
                        }
                        Buffer dO1((size_t) test_rows * test_n * 4), dO2((size_t) test_rows * test_n * 4);
                        const float* p_cur[3] = {dC.as(), dC.as(), dC.as()};
                        const float* p_msg[3] = {dM0.as(), dM1.as(), dM2.as()};
                        const float* p_ch[3] = {dCh0.as(), dCh1.as(), dCh2.as()};
                        const void* p_gw[3] = {dG0.ptr, dG1.ptr, dG2.ptr};
                        const void* p_fw[3] = {dF0.ptr, dF1.ptr, dF2.ptr};
                        float* p_out[3] = {dC.as(), dO1.as(), dO2.as()};
                        ink_control3_gate_rows(p_cur, p_msg, p_ch, p_gw, p_fw, p_out, test_n, test_rank, test_rows,
                                               nullptr, test_count, bf16);
                        Buffer* p_bufs[3] = {&dC, &dO1, &dO2};
                        for (int j = 0; j < test_count; ++j) {
                            char lbl[96];
                            std::snprintf(lbl, sizeof lbl, "ink_control3_gate %s n=%d r=%d rows=%d c=%d j=%d",
                                          bf16 ? "bf16" : "f32", test_n, test_rank, test_rows, test_count, j);
                            bad += compare(p_bufs[j]->read((size_t) test_rows * test_n), exp_out[j], lbl, 1e-4f);
                        }
                    }
                }
            }
        }
    }

    // the controllers' norms and down products (ink_ctrl_down()), 2 rows, F32; then gemv_set() of their gain and
    // forget products
    const int rows2 = 2;
    auto c2 = values((size_t) rows2 * ne, 1.3f), g2 = values((size_t) rows2 * ne, .7f);
    std::vector<std::vector<float>> down, dref;
    for (int j = 0; j < 3; ++j) down.push_back(values((size_t) rank * 2 * ne, .02f * (j + 1)));
    for (int j = 0; j < 3; ++j) {
        std::vector<float> want2((size_t) rows2 * rank);
        for (int r = 0; r < rows2; ++r) {
            std::vector<float> cat(2 * (size_t) ne);
            norm_ref(c2.data() + (size_t) r * ne, nullptr, cat.data(), ne, 1e-6f);
            norm_ref(g2.data() + (size_t) r * ne, nullptr, cat.data() + ne, ne, 1e-6f);
            for (int o = 0; o < rank; ++o) {
                double acc = 0;
                for (int i = 0; i < 2 * ne; ++i) acc += down[j][(size_t) o * 2 * ne + i] * cat[i];
                want2[(size_t) r * rank + o] = float(acc);
            }
        }
        dref.push_back(want2);
    }
    Buffer CC(c2), GG(g2), D0(down[0]), D1(down[1]), D2(down[2]), H0(rows2 * rank * 4), H1(rows2 * rank * 4),
        H2(rows2 * rank * 4);
    const float* cc[3] = {CC.as(), CC.as(), CC.as()};
    const float* gg[3] = {GG.as(), GG.as(), GG.as()};
    const void* dd[3] = {D0.as(), D1.as(), D2.as()};
    float* hh[3] = {H0.as(), H1.as(), H2.as()};
    if (!ink_ctrl_down(cc, gg, dd, hh, 3, ne, rank, rows2, nullptr, false)) {
        std::printf("ink_ctrl_down: not taken\n");
        return bad + 1;
    }
    bad += compare(H0.read(rows2 * rank), dref[0], "ink_ctrl_down 0", 1e-4f) +
           compare(H1.read(rows2 * rank), dref[1], "ink_ctrl_down 1", 1e-4f) +
           compare(H2.read(rows2 * rank), dref[2], "ink_ctrl_down 2", 1e-4f);
    std::vector<float> gref((size_t) rows2 * ne);
    for (int r = 0; r < rows2; ++r)
        for (int i = 0; i < ne; ++i) {
            double acc = 0;
            for (int k = 0; k < rank; ++k) acc += gw[0][(size_t) i * rank + k] * dref[0][(size_t) r * rank + k];
            gref[(size_t) r * ne + i] = float(acc);
        }
    Buffer GO(rows2 * ne * 4), FO(rows2 * ne * 4);
    const float* sw[2] = {G0.as(), F0.as()};
    const float* sx[2] = {H0.as(), H0.as()};
    float* sy[2] = {GO.as(), FO.as()};
    const int so[2] = {ne, ne};
    gemv_set(sw, sx, sy, so, 2, rank, rows2, nullptr);
    bad += compare(GO.read(gref.size()), gref, "gemv_set", 1e-4f);
    return bad;
}

int loopcd_extrap() {
    const size_t n = 3 * 2304 + 17;
    const auto dst0 = values(n, 3.0f), ref0 = values(n, 2.5f);
    Buffer D(dst0), R(ref0);
    ink_loopcd_extrap(D.as(), R.as(), 0.0f, n, nullptr);
    int bad = compare(D.read(n), dst0, "ink_loopcd_extrap (omega 0 no-op)", 0.0f);
    const float omega = 0.2f;
    ink_loopcd_extrap(D.as(), R.as(), omega, n, nullptr);
    std::vector<float> want(n);
    for (size_t i = 0; i < n; ++i) want[i] = dst0[i] + omega * (dst0[i] - ref0[i]);
    bad += compare(D.read(n), want, "ink_loopcd_extrap (omega 0.2)", 1e-5f);
    return bad;
}

int defer_add() {
    const int ch = 2304, taps = 4, rows = 4;
    const float norm = 1.0f / std::sqrt(float(taps + 1));
    const auto def0 = values((size_t) rows * ch, 0.7f);
    const auto dst0 = values((size_t) rows * ch, 1.3f);
    const auto w0 = values((size_t) ch * taps, 0.5f);
    const auto st0 = values((size_t) (taps - 1) * ch, 0.9f);
    const unsigned snap_bits = 0b0101u;  // after row 0 and row 2
    const size_t snap_stride = (size_t) (taps - 1) * ch + 64;
    const auto sn0 = values(2 * snap_stride, 0.4f);

    // 1) exact f_conv injection + state + snapshot patch (and pinned host def buffer, matching Engine::h_cpu_def_)
    float* h_def = nullptr;
    if (strata::gpu::malloc_host(&h_def, def0.size() * sizeof(float)) != strata::gpu::kSuccess) {
        std::printf("ink_defer_add: malloc_host failed\n");
        return 1;
    }
    std::memcpy(h_def, def0.data(), def0.size() * sizeof(float));
    Buffer D(dst0), W(w0), ST(st0), SN(sn0);
    ink_defer_add(h_def, D.as(), W.as(), ST.as(), SN.as(), snap_stride, snap_bits, ch, taps, rows, nullptr);

    std::vector<float> dst_ref = dst0, st_ref = st0, sn_ref = sn0;
    for (int c = 0; c < ch; ++c) {
        for (int t = 0; t < rows; ++t) {
            float acc = 0.0f;
            for (int k = 0; k < taps && k <= t; ++k) acc += def0[(size_t) (t - k) * ch + c] * w0[(size_t) c * taps + (taps - 1 - k)];
            dst_ref[(size_t) t * ch + c] += (def0[(size_t) t * ch + c] + acc) * norm;
        }
        const int keep = taps - 1;
        for (int k = 0; k < keep; ++k) {
            const int u = rows - keep + k;
            if (u >= 0) st_ref[(size_t) k * ch + c] += def0[(size_t) u * ch + c];
        }
        const int snap_rows[2] = {1, 3};
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < keep; ++k) {
                const int u = snap_rows[s] - keep + k;
                if (u >= 0) sn_ref[(size_t) s * snap_stride + (size_t) k * ch + c] += def0[(size_t) u * ch + c];
            }
        }
    }
    int bad = compare(D.read(dst_ref.size()), dst_ref, "ink_defer_add exact dst", 1e-4f) +
              compare(ST.read(st_ref.size()), st_ref, "ink_defer_add exact state", 1e-4f) +
              compare(SN.read(sn_ref.size()), sn_ref, "ink_defer_add exact snap", 1e-4f);

    // 2) naive fo injection (prev_w == nullptr)
    Buffer D2(dst0);
    ink_defer_add(h_def, D2.as(), nullptr, nullptr, nullptr, 0, 0, ch, taps, rows, nullptr);
    std::vector<float> dst_fo = dst0;
    for (size_t i = 0; i < dst_fo.size(); ++i) dst_fo[i] += def0[i];
    bad += compare(D2.read(dst_fo.size()), dst_fo, "ink_defer_add naive", 1e-5f);

    // 3) multi-sequence ink_defer_add_rows (4 independent sequences)
    Buffer D3(dst0);
    Buffer S0(st0), S1(st0), S2(st0), S3(st0);
    InkStateRows sr{};
    sr.p[0] = S0.as(), sr.p[1] = S1.as(), sr.p[2] = S2.as(), sr.p[3] = S3.as();
    ink_defer_add_rows(h_def, D3.as(), W.as(), sr, ch, taps, rows, nullptr);
    std::vector<float> dr_ref = dst0;
    std::vector<std::vector<float>> sr_ref(rows, st0);
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < ch; ++c) {
            const size_t idx = (size_t) t * ch + c;
            dr_ref[idx] += def0[idx] * (1.0f + w0[(size_t) c * taps + (taps - 1)]) * norm;
            sr_ref[(size_t) t][(size_t) (taps - 2) * ch + c] += def0[idx];
        }
    }
    bad += compare(D3.read(dr_ref.size()), dr_ref, "ink_defer_add_rows dst", 1e-4f) +
           compare(S0.read(st0.size()), sr_ref[0], "ink_defer_add_rows st0", 1e-4f) +
           compare(S1.read(st0.size()), sr_ref[1], "ink_defer_add_rows st1", 1e-4f) +
           compare(S2.read(st0.size()), sr_ref[2], "ink_defer_add_rows st2", 1e-4f) +
           compare(S3.read(st0.size()), sr_ref[3], "ink_defer_add_rows st3", 1e-4f);

    strata::gpu::free_host(h_def);
    return bad;
}

int dflash2_metal() {
    int bad = 0;
    const int E = 2304, nb = 8, nd = 7, taps = 2, group = 16, groups = E / group, dyn_row = 2 * taps * groups;
    // 1. ds2_cat
    const size_t stride = (size_t) nb * E + 64;
    const auto tap = values(4 * stride, 1.0f);
    Buffer Tap(tap), Cat((size_t) nb * 4 * E * 4);
    ds2_cat(Tap.as(), stride, E, nb, Cat.as(), nullptr);
    std::vector<float> cat_ref((size_t) nb * 4 * E);
    for (int t = 0; t < nb; ++t)
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < E; ++i)
                cat_ref[((size_t) t * 4 + k) * E + i] = tap[(size_t) k * stride + (size_t) t * E + i];
    bad += compare(Cat.read(cat_ref.size()), cat_ref, "ds2_cat", 0.0f);

    // 2. ds2_block_in & ds2_conv (side 0 without acc, side 1 in-place with acc)
    const auto x0 = values((size_t) nb * E, 1.0f), mask = values(E, 0.8f);
    Buffer X(x0), M(mask);
    ds2_block_in(X.as(), M.as(), E, nb, nullptr);
    std::vector<float> x_ref = x0;
    for (int t = 1; t < nb; ++t)
        for (int i = 0; i < E; ++i) x_ref[(size_t) t * E + i] = mask[i];
    bad += compare(X.read(x_ref.size()), x_ref, "ds2_block_in", 0.0f);

    const auto dyn = values((size_t) nb * dyn_row, 0.3f), base = values((size_t) 2 * taps * E, 0.4f);
    const auto acc0 = values((size_t) nb * E, 0.9f);
    Buffer Dyn(dyn), Base(base), Acc(acc0), Out((size_t) nb * E * 4);
    ds2_conv(X.as(), Dyn.as(), dyn_row, Base.as(), 0, taps, group, E, nb, nullptr, Out.as(), nullptr);
    std::vector<float> conv_ref((size_t) nb * E, 0.0f);
    for (int t = 0; t < nb; ++t)
        for (int c = 0; c < E; ++c) {
            float s = 0.0f;
            for (int j = 0; j < taps && j <= t; ++j)
                s += (base[(size_t) j * E + c] + dyn[(size_t) t * dyn_row + j * groups + c / group]) *
                     x_ref[(size_t) (t - j) * E + c];
            conv_ref[(size_t) t * E + c] = s;
        }
    bad += compare(Out.read(conv_ref.size()), conv_ref, "ds2_conv side 0", 1e-4f);
    ds2_conv(Out.as(), Dyn.as(), dyn_row, Base.as(), 1, taps, group, E, nb, Acc.as(), Acc.as(), nullptr);
    std::vector<float> acc_ref = acc0;
    for (int t = 0; t < nb; ++t)
        for (int c = 0; c < E; ++c) {
            float s = acc0[(size_t) t * E + c];
            for (int j = 0; j < taps && j <= t; ++j)
                s += (base[(size_t) (taps + j) * E + c] + dyn[(size_t) t * dyn_row + (taps + j) * groups + c / group]) *
                     conv_ref[(size_t) (t - j) * E + c];
            acc_ref[(size_t) t * E + c] = s;
        }
    bad += compare(Acc.read(acc_ref.size()), acc_ref, "ds2_conv side 1 acc", 1e-4f);

    // 3. ds_attend with R = 32 (8 block rows x 4 query heads per kv head)
    const int heads = 32, kvh = 8, hd = 128, cap = 64, pos0 = 20;
    const auto q = values((size_t) nb * heads * hd, 0.5f);
    const auto k_f = values((size_t) cap * kvh * hd, 0.5f), v_f = values((size_t) cap * kvh * hd, 0.5f);
    std::vector<uint16_t> kh(k_f.size()), vh(v_f.size());
    for (size_t i = 0; i < k_f.size(); ++i) kh[i] = to_half(k_f[i]), vh[i] = to_half(v_f[i]);
    std::vector<long long> tags(cap, -1);
    for (int p = 0; p < pos0 + nb; ++p) tags[p % cap] = p;
    Buffer Q(q), KH(kh.size() * 2), VH(vh.size() * 2), TG(tags.size() * 8),
        Part(ds_attend_floats(kvh) * 4), Att((size_t) nb * heads * hd * 4);
    KH.put(kh.data(), kh.size() * 2);
    VH.put(vh.data(), vh.size() * 2);
    TG.put(tags.data(), tags.size() * 8);
    const float scale = 1.0f / std::sqrt(float(hd));
    ds_attend(Q.as(), KH.as<uint16_t>(), VH.as<uint16_t>(), TG.as<long long>(), cap, DsPos{nullptr, pos0}, 16, nb,
              heads, kvh, scale, Part.as(), Att.as(), nullptr);
    std::vector<float> att_ref((size_t) nb * heads * hd, 0.0f);
    const int lo = pos0 - 16;
    for (int t = 0; t < nb; ++t)
        for (int h = 0; h < heads; ++h) {
            const int g = h / (heads / kvh);
            std::vector<double> sc(pos0 + nb - lo);
            double mx = -1e30;
            for (int p = lo; p < pos0 + nb; ++p) {
                double d = 0;
                for (int i = 0; i < hd; ++i)
                    d += (double) q[((size_t) t * heads + h) * hd + i] *
                         from_half(kh[((size_t) (p % cap) * kvh + g) * hd + i]);
                d *= scale;
                sc[(size_t) (p - lo)] = d;
                mx = std::max(mx, d);
            }
            double z = 0;
            for (double& x : sc) z += (x = std::exp(x - mx));
            for (int i = 0; i < hd; ++i) {
                double acc = 0;
                for (int p = lo; p < pos0 + nb; ++p)
                    acc += sc[(size_t) (p - lo)] / z * from_half(vh[((size_t) (p % cap) * kvh + g) * hd + i]);
                att_ref[((size_t) t * heads + h) * hd + i] = float(acc);
            }
        }
    bad += compare(Att.read(att_ref.size()), att_ref, "ds_attend R=32 (8x4)", 2e-4f);

    // 4. ds2_topk + ds2_select
    const int n_tok = 4096, rank = 256;
    const auto logits = values((size_t) nd * n_tok, 8.0f);
    Buffer Log(logits), Tki(nd * 16 * 4), Tkv(nd * 16 * 4), Ptki(nd * kDs2TopKSplits * 16 * 4),
        Ptkv(nd * kDs2TopKSplits * 16 * 4);
    ds2_topk(Log.as(), n_tok, n_tok, nd, Tki.as<int32_t>(), Tkv.as(), Ptki.as<int32_t>(), Ptkv.as(), nullptr);
    const auto got_i = Tki.read<int32_t>(nd * 16);
    const auto got_v = Tkv.read(nd * 16);
    int top_bad = 0;
    for (int r = 0; r < nd; ++r) {
        std::vector<std::pair<float, int>> row(n_tok);
        for (int v = 0; v < n_tok; ++v) row[v] = {logits[(size_t) r * n_tok + v], v};
        std::partial_sort(row.begin(), row.begin() + 16, row.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        for (int k = 0; k < 16; ++k)
            if (got_i[r * 16 + k] != row[k].second || got_v[r * 16 + k] != row[k].first) ++top_bad;
    }
    std::printf("ds2_topk 7x4096: %s (%d mismatches)\n", top_bad ? "FAIL" : "ok", top_bad);
    bad += top_bad > 0;

    const auto gate = values((size_t) nd * rank, 0.5f);
    const auto pcb_f = values((size_t) n_tok * rank, 0.3f), scb_f = values((size_t) n_tok * rank, 0.3f);
    std::vector<uint16_t> pcb(pcb_f.size()), scb(scb_f.size());
    auto to_bf16 = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return uint16_t(u >> 16);
    };
    auto from_bf16 = [](uint16_t b) {
        uint32_t u = uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (size_t i = 0; i < pcb.size(); ++i) pcb[i] = to_bf16(pcb_f[i]), scb[i] = to_bf16(scb_f[i]);
    const long long anchor_v = 42;
    Buffer Gate(gate), Pcb(pcb.size() * 2), Scb(scb.size() * 2), Anc(8), Pick(nd * sizeof(Likeliest));
    Pcb.put(pcb.data(), pcb.size() * 2);
    Scb.put(scb.data(), scb.size() * 2);
    Anc.put(&anchor_v, 8);
    ds2_select(Tki.as<int32_t>(), Tkv.as(), Gate.as(), rank, Pcb.as<uint16_t>(), Scb.as<uint16_t>(), nd,
               Anc.as<long long>(), 30.0f, n_tok, Pick.as<Likeliest>(), nullptr);
    const auto picks = Pick.read<Likeliest>(nd);
    int prev = (int) anchor_v, sel_bad = 0;
    for (int s = 0; s < nd; ++s) {
        float sc[16];
        int best = 0;
        for (int k = 0; k < 16; ++k) {
            const int cand = got_i[s * 16 + k];
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r)
                dot += from_bf16(pcb[(size_t) prev * rank + r]) * gate[(size_t) s * rank + r] *
                       from_bf16(scb[(size_t) cand * rank + r]);
            sc[k] = 30.0f * std::tanh((got_v[s * 16 + k] + dot) / 30.0f);
            if (k > 0 && (sc[k] > sc[best] || (sc[k] == sc[best] && cand < got_i[s * 16 + best]))) best = k;
        }
        const int want_tok = got_i[s * 16 + best];
        if (picks[s].token != want_tok) ++sel_bad;
        prev = want_tok;
    }
    std::printf("ds2_select 7 steps: %s (%d mismatches)\n", sel_bad ? "FAIL" : "ok", sel_bad);
    bad += sel_bad > 0;
    return bad;
}

// Scoped residency check for ink_attend's split-join passes (`ink_attn_join_sg8`, `ink_attn_join_sg_rows`,
// `ink_attn_join`) when `c.gate` lives in its own dedicated allocation: every join dispatch must declare
// `c.gate` in its resource list (`r_p2`) for both direct and graph-captured replay.
int attention_scoped_gate() {
    struct ScopedGuard {
        ScopedGuard() { strata::gpu::metal::set_scoped_residency(true); }
        ~ScopedGuard() { strata::gpu::metal::set_scoped_residency(false); }
    } scoped_guard;

    int bad = 0;
    // 1. sg8 + ink_attn_join_sg8 (rows=1, splits>1, c.gate != nullptr, q8 != nullptr)
    bad += attention({"ink_attend scoped gate (sg8)", 1, 2999, 0, 0, 1024, false, false, 6, 0});
    // 2. sg_rows + ink_attn_join_sg_rows (rows=4, keys>2048, splits>1, c.gate != nullptr)
    bad += attention({"ink_attend scoped gate (sg_rows)", 4, 2400, 0, 0, 128, false, false, 6, 0});
    // 3. standard ink_attn + ink_attn_join (rows=16 > 8 skips fused/sg_rows/sg8, splits>1, c.gate != nullptr)
    bad += attention({"ink_attend scoped gate (join)", 16, 2999, 0, 0, 128, false, false, 6, 0});

    // 4. Graph-captured replay of sg8 + ink_attn_join_sg8 under scoped residency with dedicated c.gate buffer
    {
        const int rows = 1, pos = 2999, nh = 6, nkv = 2, dim = 128, nrel = 16, extent = 1024, per = nh / nkv;
        const float scale = 1.f / std::sqrt(float(dim));
        auto q = values((size_t) rows * nh * dim, .6f), r = values((size_t) rows * nh * nrel, .4f),
             sink = values((size_t) rows * nh, 1.5f), bias = values((size_t) nrel * extent, .3f),
             gate = values((size_t) rows * nh * dim, 2.f);
        auto kf = values((size_t) (pos + rows) * nkv * dim, .8f), vf = values((size_t) (pos + rows) * nkv * dim, 1.1f);
        std::vector<uint16_t> kh(kf.size()), vh(vf.size());
        std::vector<float> kd(kf.size()), vd(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) {
            kh[i] = to_half(kf[i]); vh[i] = to_half(vf[i]);
            kd[i] = from_half(kh[i]); vd[i] = from_half(vh[i]);
        }
        Buffer Q(q), R(r), SK(sink), B(bias), G(gate), K(kh.size() * 2), V(vh.size() * 2),
            O((size_t) rows * nh * dim * 4), SC(4 * 1024), AT(16), Q8(kernels::native_q8_1_bytes(nh * dim));
        K.put(kh.data(), kh.size() * 2);
        V.put(vh.data(), vh.size() * 2);
        long long at_vals[2] = {pos, pos};
        AT.put(at_vals, sizeof(at_vals));

        std::vector<float> ref((size_t) rows * nh * dim);
        for (int h = 0; h < nh; ++h) {
            const int g_idx = h / per;
            std::vector<double> sc;
            double m = 0;
            for (long j = 0; j <= pos; ++j) {
                double d = 0;
                for (int i = 0; i < dim; ++i)
                    d += double(q[(size_t) h * dim + i]) * scale * kd[((size_t) j * nkv + g_idx) * dim + i];
                const long dist = pos - j;
                if (dist < extent)
                    for (int i = 0; i < nrel; ++i) d += double(r[(size_t) h * nrel + i]) * bias[dist * nrel + i];
                d -= sink[(size_t) h];
                sc.push_back(d);
                m = std::max(m, d);
            }
            double total = std::exp(-m);
            std::vector<double> acc(dim);
            for (long j = 0; j <= pos; ++j) {
                const double w = std::exp(sc[(size_t) j] - m);
                total += w;
                for (int i = 0; i < dim; ++i) acc[i] += w * vd[((size_t) j * nkv + g_idx) * dim + i];
            }
            for (int i = 0; i < dim; ++i) ref[(size_t) h * dim + i] = float(acc[i] / total) * sigm(gate[(size_t) h * dim + i]);
        }

        InkAttn a;
        a.q = Q.as(), a.r = R.as(), a.sink = SK.as(), a.keys = K.as<uint16_t>(), a.vals = V.as<uint16_t>();
        a.rel_bias = B.as(), a.gate = G.as(), a.out = O.as(), a.score = SC.as(), a.score_n = 1024;
        a.pos = 0, a.at = AT.as<long long>(), a.room = pos + rows;
        a.rows = rows, a.n_head = nh, a.n_kv = nkv, a.dim = dim, a.n_rel = nrel, a.extent = extent;
        a.scale = scale, a.q8 = Q8.as();

        strata::gpu::Stream s = nullptr;
        ck(strata::gpu::stream_create(&s));
        strata::gpu::Graph graph = nullptr;
        strata::gpu::GraphExec exec = nullptr;
        ck(strata::gpu::begin_capture(s));
        ink_attend(a, s);
        ck(strata::gpu::end_capture(s, &graph));
        ck(strata::gpu::graph_instantiate(&exec, graph));
        ck(strata::gpu::graph_destroy(graph));
        ck(strata::gpu::graph_launch(exec, s));
        ck(strata::gpu::stream_synchronize(s));
        bad += compare(O.read(ref.size()), ref, "ink_attend scoped gate (sg8 graph)", 2e-4f);
        ck(strata::gpu::graph_exec_destroy(exec));
        ck(strata::gpu::stream_destroy(s));
    }
    return bad;
}

// Hostile NaN-poisoning & OOB safety across the full Inkling GPU-pruned MoE pipeline:
//   native_mmvq_ids (gate_up: poly_mul_*_k1 / poly_mul) -> situ_rows & situ_half_rows ->
//   native_mmvq_ids (down) -> ink_moe_conv_mix / ink_moe_conv_add / ink_moe_conv_add_rows / ink_moe_sum_rows /
//   moe_sum / expert_weights, with ids = {3, -1, 7, -1, 1, -1, -1, -1} and NaN-poisoned g_, q8_, d_ buffers.
int gpu_pruning_nan_safety() {
    int bad = 0;
    const int n_exp = 8, n_used = 8, n_embd = 512, n_ff = 512, taps = 4;
    const float beta = 1.7f, lb = 6.0f, qnan = std::numeric_limits<float>::quiet_NaN();
    const int32_t ids_pruned[n_used] = {3, -1, 7, -1, 1, -1, -1, -1};
    const float wts_pruned[n_used] = {0.5f, 0.0f, 0.3f, 0.0f, 0.2f, 0.0f, 0.0f, 0.0f};
    const int32_t ids_kept[3] = {3, 7, 1};
    const float wts_kept[3] = {0.5f, 0.3f, 0.2f};

    auto x_in = values(n_embd, 0.8f);
    auto gscale = values(n_exp, 0.4f), uscale = values(n_exp, 0.4f), dscale = values(n_exp, 0.4f);
    for (int e = 0; e < n_exp; ++e) { gscale[e] += 1.0f; uscale[e] += 1.0f; dscale[e] += 1.0f; }

    Buffer X(x_in), XQ(kernels::native_q8_1_bytes(n_embd, 1));
    kernels::native_quantize_q8_1(X.as(), XQ.ptr, n_embd, 1, nullptr);
    Buffer GS(gscale), US(uscale), DS(dscale);
    Buffer ID_P(sizeof(ids_pruned)), WT_P(sizeof(wts_pruned)), ID_K(sizeof(ids_kept)), WT_K(sizeof(wts_kept));
    ID_P.put(ids_pruned, sizeof(ids_pruned));
    WT_P.put(wts_pruned, sizeof(wts_pruned));
    ID_K.put(ids_kept, sizeof(ids_kept));
    WT_K.put(wts_kept, sizeof(wts_kept));

    const bool orig_opt = g::metal::optimize();
    // Test Q4_K (type 12 -> poly_mul_q4_K_k1 + poly_mul) and NVFP4 (type 40 -> poly_mul_nvfp4_k1 + poly_mul)
    for (int type : {12, 40}) {
        const size_t gu_bytes = kernels::native_mmvq_weight_bytes(type, n_embd, 2 * n_ff);
        const size_t d_bytes = kernels::native_mmvq_weight_bytes(type, n_ff, n_embd);
        const size_t slot_bytes = gu_bytes + d_bytes;
        std::vector<uint8_t> weights(size_t(n_exp) * slot_bytes);
        if (type == 40) {
            std::mt19937 rng(4040);
            for (size_t i = 0; i < weights.size(); ++i)
                weights[i] = uint8_t(i % 36 < 4 ? 0x20 + (rng() % 32) : rng());
        } else {
            const ggml_type gt = ggml_type(type);
            ggml_quantize_init(gt);
            std::vector<float> imp_e(n_embd, 1.0f), imp_f(n_ff, 1.0f);
            for (int e = 0; e < n_exp; ++e) {
                auto src_gu = values(size_t(2 * n_ff) * n_embd, 0.3f + 0.05f * e);
                auto src_d = values(size_t(n_embd) * n_ff, 0.25f + 0.04f * e);
                uint8_t* slot = weights.data() + size_t(e) * slot_bytes;
                ggml_quantize_chunk(gt, src_gu.data(), slot, 0, 2 * n_ff, n_embd, imp_e.data());
                ggml_quantize_chunk(gt, src_d.data(), slot + gu_bytes, 0, n_embd, n_ff, imp_f.data());
            }
        }
        Buffer W(weights.size());
        W.put(weights.data(), weights.size());
        std::vector<const void*> table(n_exp);
        for (int e = 0; e < n_exp; ++e) table[e] = static_cast<uint8_t*>(W.ptr) + size_t(e) * slot_bytes;
        Buffer TAB(table.size() * sizeof(void*));
        TAB.put(table.data(), table.size() * sizeof(void*));
        ck(g::metal::register_indirect(TAB.ptr, table.data(), table.size()));

        for (bool optimized : {true, false}) {
            g::metal::set_optimize(optimized);
            const char* tname = type == 40 ? "NVFP4" : "Q4_K";
            const char* mode = optimized ? "opt" : "plain";

            // 1) Reference run: ONLY the 3 kept experts {3, 7, 1}
            Buffer G_ref(size_t(3) * 2 * n_ff * 4), H_ref(size_t(3) * n_ff * 4),
                Q8_ref(kernels::native_q8_1_bytes(n_ff, 3)), D_ref(size_t(3) * n_embd * 4);
            kernels::MmvqIds gu_ref{TAB.as<const void*>(), ID_K.as<int32_t>(), 0, XQ.ptr,
                                    kernels::native_q8_1_bytes(n_embd), 3, G_ref.as(), size_t(2 * n_ff)};
            kernels::native_mmvq_ids(type, gu_ref, 3, n_embd, 2 * n_ff, nullptr);
            ExpertScales es_ref;
            es_ref.gate = GS.as(); es_ref.up = US.as(); es_ref.ids = ID_K.as<int32_t>();
            situ_rows(G_ref.as(), H_ref.as(), n_ff, 3, beta, lb, nullptr, Q8_ref.as(), &es_ref);
            kernels::MmvqIds dn_ref{TAB.as<const void*>(), ID_K.as<int32_t>(), gu_bytes, Q8_ref.ptr,
                                    kernels::native_q8_1_bytes(n_ff), 1, D_ref.as(), size_t(n_embd)};
            kernels::native_mmvq_ids(type, dn_ref, 3, n_ff, n_embd, nullptr);

            // 2) Pruned run: 8 slots with ids = {3, -1, 7, -1, 1, -1, -1, -1} and NaN-poisoned buffers!
            std::vector<float> nan_g(size_t(n_used) * 2 * n_ff, qnan);
            std::vector<float> nan_h(size_t(n_used) * n_ff, qnan);
            std::vector<float> nan_d(size_t(n_used) * n_embd, qnan);
            std::vector<uint8_t> nan_q8(kernels::native_q8_1_bytes(n_ff, n_used), 0xFF);
            Buffer G_pr(nan_g), H_f_pr(nan_h), Q8_pr(nan_q8.size()), D_pr(nan_d);
            Q8_pr.put(nan_q8.data(), nan_q8.size());
            kernels::MmvqIds gu_pr{TAB.as<const void*>(), ID_P.as<int32_t>(), 0, XQ.ptr,
                                   kernels::native_q8_1_bytes(n_embd), n_used, G_pr.as(), size_t(2 * n_ff)};
            kernels::native_mmvq_ids(type, gu_pr, n_used, n_embd, 2 * n_ff, nullptr);
            ExpertScales es_pr;
            es_pr.gate = GS.as(); es_pr.up = US.as(); es_pr.ids = ID_P.as<int32_t>();
            situ_rows(G_pr.as(), H_f_pr.as(), n_ff, n_used, beta, lb, nullptr, Q8_pr.as(), &es_pr);
            // Also verify situ_half_rows skips pruned rows without OOB on gate/up scales
            Buffer H_pr(size_t(n_used) * n_ff * 2);
            situ_half_rows(G_pr.as(), H_pr.ptr, n_ff, n_used, beta, lb, nullptr, &es_pr);
            kernels::MmvqIds dn_pr{TAB.as<const void*>(), ID_P.as<int32_t>(), gu_bytes, Q8_pr.ptr,
                                   kernels::native_q8_1_bytes(n_ff), 1, D_pr.as(), size_t(n_embd)};
            kernels::native_mmvq_ids(type, dn_pr, n_used, n_ff, n_embd, nullptr);

            // Verify downstream Inkling kernels with non-null mscale + NaN-poisoned pruned rows in D_pr:
            auto s0_v = values(n_embd, 0.7f), s1_v = values(n_embd, 0.9f), acc_v = values(n_embd, 1.1f);
            auto q_v = values(n_embd, 0.1f), st_v = values(size_t(taps - 1) * n_embd, 0.5f),
                 cw_v = values(size_t(n_embd) * taps, 0.3f), nw_v = values(n_embd, 0.8f);

            // 2a) ink_moe_conv_mix
            Buffer S0_r(s0_v), S1_r(s1_v), Acc_r(acc_v), Q_r(q_v), St_r(st_v), CW(cw_v), NW(nw_v);
            Buffer Fo_r(n_embd * 4), Fc_r(n_embd * 4), Mix_r(n_embd * 4), Norm_r(n_embd * 4);
            InkStates states_r; states_r.p[0] = S0_r.as(); states_r.p[1] = S1_r.as(); states_r.p[2] = Acc_r.as(); states_r.n = 3;
            float* out_r[1] = {Mix_r.as()};
            ink_moe_conv_mix(D_ref.as(), WT_K.as(), DS.as(), ID_K.as<int32_t>(), 3, Fo_r.as(), St_r.as(), CW.as(),
                             Fc_r.as(), Acc_r.as(), 1.0f, taps, states_r, Q_r.as(), 1, out_r, n_embd, NW.as(),
                             Norm_r.as(), 1e-6f, nullptr, nullptr);

            Buffer S0_p(s0_v), S1_p(s1_v), Acc_p(acc_v), St_p(st_v);
            Buffer Fo_p(n_embd * 4), Fc_p(n_embd * 4), Mix_p(n_embd * 4), Norm_p(n_embd * 4);
            InkStates states_p; states_p.p[0] = S0_p.as(); states_p.p[1] = S1_p.as(); states_p.p[2] = Acc_p.as(); states_p.n = 3;
            float* out_p[1] = {Mix_p.as()};
            ink_moe_conv_mix(D_pr.as(), WT_P.as(), DS.as(), ID_P.as<int32_t>(), n_used, Fo_p.as(), St_p.as(), CW.as(),
                             Fc_p.as(), Acc_p.as(), 1.0f, taps, states_p, Q_r.as(), 1, out_p, n_embd, NW.as(),
                             Norm_p.as(), 1e-6f, nullptr, nullptr);

            // In optimized mode, count=8 (512*8=4096 >= Apple9 k1_thresh=2048) dispatches poly_mul_q4_K_k1 while
            // the 3-expert reference (512*3=1536 < 2048) dispatches poly_mul_q4_K_1, differing only in FP reduction
            // order (~1e-5, matching quantized_parity.cpp's 1e-4f tolerance). Plain mode uses the exact same kernel.
            const float tol = optimized ? 1e-4f : 1e-6f;
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_conv_mix fo", tname, mode);
            bad += compare(Fo_p.read(n_embd), Fo_r.read(n_embd), lbl, tol);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_conv_mix mix", tname, mode);
            bad += compare(Mix_p.read(n_embd), Mix_r.read(n_embd), lbl, tol);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_conv_mix norm", tname, mode);
            bad += compare(Norm_p.read(n_embd), Norm_r.read(n_embd), lbl, tol);

            // 2b) ink_moe_conv_add
            Buffer Fo_ca_r(n_embd * 4), Fc_ca_r(n_embd * 4), St_ca_r(st_v), Acc_ca_r(acc_v);
            ink_moe_conv_add(D_ref.as(), WT_K.as(), DS.as(), ID_K.as<int32_t>(), 3, Fo_ca_r.as(), St_ca_r.as(),
                             CW.as(), Fc_ca_r.as(), Acc_ca_r.as(), 1.0f, n_embd, taps, nullptr);
            Buffer Fo_ca_p(n_embd * 4), Fc_ca_p(n_embd * 4), St_ca_p(st_v), Acc_ca_p(acc_v);
            ink_moe_conv_add(D_pr.as(), WT_P.as(), DS.as(), ID_P.as<int32_t>(), n_used, Fo_ca_p.as(), St_ca_p.as(),
                             CW.as(), Fc_ca_p.as(), Acc_ca_p.as(), 1.0f, n_embd, taps, nullptr);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_conv_add acc", tname, mode);
            bad += compare(Acc_ca_p.read(n_embd), Acc_ca_r.read(n_embd), lbl, tol);

            // 2c) ink_moe_conv_add_rows & ink_moe_sum_rows (1 row)
            Buffer Fo_sr_p(n_embd * 4);
            ink_moe_sum_rows(D_pr.as(), WT_P.as(), DS.as(), ID_P.as<int32_t>(), n_used, Fo_sr_p.as(), n_embd, 1, nullptr);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_sum_rows fo", tname, mode);
            bad += compare(Fo_sr_p.read(n_embd), Fo_r.read(n_embd), lbl, tol);

            Buffer Fo_car_p(n_embd * 4), Fc_car_p(n_embd * 4), St_car_p(st_v), Acc_car_p(acc_v);
            ink_moe_conv_add_rows(D_pr.as(), WT_P.as(), DS.as(), ID_P.as<int32_t>(), n_used, Fo_car_p.as(), St_car_p.as(),
                                  CW.as(), Fc_car_p.as(), Acc_car_p.as(), 1.0f, n_embd, taps, 1, nullptr, nullptr, 0, 0);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s ink_moe_conv_add_rows acc", tname, mode);
            bad += compare(Acc_car_p.read(n_embd), Acc_ca_r.read(n_embd), lbl, tol);

            // 2d) expert_weights + moe_sum (the non-Inkling moe_card() sum path)
            Buffer WT_ew(sizeof(wts_pruned)), Fo_ms_p(std::vector<float>(n_embd, 0.0f));
            WT_ew.put(wts_pruned, sizeof(wts_pruned));
            expert_weights(WT_ew.as(), DS.as(), ID_P.as<int32_t>(), n_used, nullptr);
            moe_sum(D_pr.as(), WT_ew.as(), Fo_ms_p.as(), n_embd, n_used, 1, nullptr);
            std::snprintf(lbl, sizeof lbl, "pruned %s %s expert_weights+moe_sum", tname, mode);
            bad += compare(Fo_ms_p.read(n_embd), Fo_r.read(n_embd), lbl, tol);
        }
    }
    g::metal::set_optimize(orig_opt);
    ggml_quantize_free();
    return bad;
}

// ---- Fused MoE gate_up + SiTU + Q8_1 (poly_mul_k1_gu_situ_q8) ----
int fused_gu_situ() {
    int bad = 0;
    const int ni = 2304, n_ff = 1152, n_exp = 6;
    const float beta = 4.0f, lb = 25.0f;
    const int test_types[] = {42, 40, 22, 21, 12, 13};   // Q2_0, NVFP4, IQ2_S, IQ3_S, Q4_K, Q5_K
    auto decode_q8_block = [](const uint8_t* blk, float& d, float& s, int8_t qs[32]) {
        uint16_t dh, sh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&sh, blk + 2, 2);
        d = from_half(dh);
        s = from_half(sh);
        std::memcpy(qs, blk + 4, 32);
    };
    auto check_q8 = [&](const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, int rows,
                        const char* label, bool exact_l8) -> int {
        const size_t nblk = (size_t) rows * (size_t) (n_ff / 32);
        int byte_diffs = 0, qs_bad = 0, meta_bad = 0, max_qdiff = 0;
        for (size_t i = 0; i < got.size(); ++i) byte_diffs += (got[i] != ref[i]);
        for (size_t b = 0; b < nblk; ++b) {
            float dg, sg, dr, sr;
            int8_t qg[32], qr[32];
            decode_q8_block(got.data() + b * 36, dg, sg, qg);
            decode_q8_block(ref.data() + b * 36, dr, sr, qr);
            if (!std::isfinite(dg) || !std::isfinite(sg) ||
                std::abs(dg - dr) > 1e-3f * (1.0f + std::abs(dr)) ||
                std::abs(sg - sr) > 1e-2f * (1.0f + std::abs(sr)))
                ++meta_bad;
            for (int k = 0; k < 32; ++k) {
                const int diff = std::abs(int(qg[k]) - int(qr[k]));
                max_qdiff = std::max(max_qdiff, diff);
                if (diff > (exact_l8 ? 0 : 1)) ++qs_bad;
            }
        }
        const int fail = (exact_l8 ? (byte_diffs > 0) : 0) + meta_bad + qs_bad;
        std::printf("%s: %s (byte_diffs=%d, meta_bad=%d, qs_bad=%d, max_qdiff=%d)\n",
                    label, fail ? "FAIL" : "ok", byte_diffs, meta_bad, qs_bad, max_qdiff);
        return fail;
    };

    const auto x_f = values((size_t) 2 * ni, 0.8f);
    Buffer dX(x_f), dXq(kernels::native_q8_1_bytes(ni, 2));
    kernels::native_quantize_q8_1(dX.as(), dXq.ptr, ni, 2, nullptr);
    const size_t xq_row = kernels::native_q8_1_bytes(ni, 1);

    auto gs = values(n_exp, 0.35f), us = values(n_exp, 0.45f);
    for (float& v : gs) v += 1.0f;
    for (float& v : us) v += 1.0f;
    Buffer dGS(gs), dUS(us);

    g::DeviceProp dp{};
    const bool is_a10 = g::get_device_properties(&dp, 0) == g::kSuccess && std::string_view(dp.gcnArchName) == "apple10";

    strata::gpu::metal::set_optimize(true);
    for (int type : test_types) {
        const size_t gu_bytes = kernels::native_mmvq_weight_bytes(type, ni, n_ff);
        const size_t row_b = kernels::native_mmvq_weight_bytes(type, ni, 1);
        const int sample_rows = 32;
        auto fill_matrix = [&](uint32_t seed) {
            std::vector<uint8_t> pat((size_t) sample_rows * row_b);
            if (type == 40) {
                std::mt19937 rng(seed);
                for (size_t i = 0; i < pat.size(); ++i) pat[i] = uint8_t(i % 36 < 4 ? 0x20 + rng() % 32 : rng());
            } else {
                auto t = ggml_type(type);
                ggml_quantize_init(t);
                auto src = values((size_t) sample_rows * ni, 0.4f + 0.05f * float(seed % 5));
                std::vector<float> imp(ni, 1.0f);
                ggml_quantize_chunk(t, src.data(), pat.data(), 0, sample_rows, ni, imp.data());
            }
            std::vector<uint8_t> full(gu_bytes);
            for (int r = 0; r < n_ff; ++r)
                std::memcpy(full.data() + (size_t) r * row_b, pat.data() + (size_t) (r % sample_rows) * row_b, row_b);
            return full;
        };

        // Allocate BOTH a fused [gate|up] arena and separate gate & up buffers (to exercise indirect_table2)
        std::vector<uint8_t> fused_host((size_t) n_exp * 2 * gu_bytes);
        std::vector<uint8_t> gate_host((size_t) n_exp * gu_bytes), up_host((size_t) n_exp * gu_bytes);
        for (int e = 0; e < n_exp; ++e) {
            auto gm = fill_matrix(uint32_t(type * 100 + e * 2));
            auto um = fill_matrix(uint32_t(type * 100 + e * 2 + 1));
            std::memcpy(fused_host.data() + (size_t) e * 2 * gu_bytes, gm.data(), gu_bytes);
            std::memcpy(fused_host.data() + (size_t) e * 2 * gu_bytes + gu_bytes, um.data(), gu_bytes);
            std::memcpy(gate_host.data() + (size_t) e * gu_bytes, gm.data(), gu_bytes);
            std::memcpy(up_host.data() + (size_t) e * gu_bytes, um.data(), gu_bytes);
        }
        Buffer dFused(fused_host.size()), dGate(gate_host.size()), dUp(up_host.size());
        dFused.put(fused_host.data(), fused_host.size());
        dGate.put(gate_host.data(), gate_host.size());
        dUp.put(up_host.data(), up_host.size());

        std::vector<const void*> h_tab_fused(n_exp), h_tab_g(n_exp), h_tab_u(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            h_tab_fused[e] = static_cast<const uint8_t*>(dFused.ptr) + (size_t) e * 2 * gu_bytes;
            h_tab_g[e] = static_cast<const uint8_t*>(dGate.ptr) + (size_t) e * gu_bytes;
            h_tab_u[e] = static_cast<const uint8_t*>(dUp.ptr) + (size_t) e * gu_bytes;
        }
        Buffer dTabFused(n_exp * sizeof(void*)), dTabG(n_exp * sizeof(void*)), dTabU(n_exp * sizeof(void*));
        dTabFused.put(h_tab_fused.data(), n_exp * sizeof(void*));
        dTabG.put(h_tab_g.data(), n_exp * sizeof(void*));
        dTabU.put(h_tab_u.data(), n_exp * sizeof(void*));
        ck(strata::gpu::metal::register_indirect(dTabFused.ptr, h_tab_fused.data(), h_tab_fused.size()));
        ck(strata::gpu::metal::register_indirect(dTabG.ptr, h_tab_g.data(), h_tab_g.size()));
        ck(strata::gpu::metal::register_indirect(dTabU.ptr, h_tab_u.data(), h_tab_u.size()));

        const int32_t ids16[16] = {3, 0, 5, 2, 1, 4, 0, 3, 2, 5, 1, 0, 4, 3, 2, 1};
        const int32_t ids8_neg[8] = {4, 1, 5, 0, 2, 3, 1, -1};
        Buffer dIds16(sizeof ids16), dIdsNeg(sizeof ids8_neg);
        dIds16.put(ids16, sizeof ids16);
        dIdsNeg.put(ids8_neg, sizeof ids8_neg);

        const size_t g_bytes = (size_t) 16 * 2 * n_ff * 4;
        const size_t q8_16_b = kernels::native_q8_1_bytes(n_ff, 16);
        Buffer dG(g_bytes), dQ8Ref(q8_16_b), dQ8Got(q8_16_b);

        // NVFP4 uses LPR=32 in native_mmvq_ids at ni=2304 (and Apple10 uses LPR=32 for all types), while fused uses
        // LPR=8 (0..1 Q8 step diff on rounding edge). All other K1 types at ni=2304 on Apple9 use LPR=8 in both!
        const bool exact_l8 = !is_a10 && (type != 40);
        for (int count : {8, 16}) {
            const size_t q8_b = kernels::native_q8_1_bytes(n_ff, count);
            for (bool with_scales : {false, true}) {
                // Reference unfused: native_mmvq_ids + situ_rows(out=nullptr, q8)
                const kernels::MmvqIds ref_gu{dTabFused.as<const void*>(), dIds16.as<int32_t>(), 0,
                                              dXq.ptr, xq_row, 8, dG.as(), (size_t) (2 * n_ff)};
                if (!kernels::native_mmvq_ids(type, ref_gu, count, ni, 2 * n_ff, nullptr)) { ++bad; continue; }
                ExpertScales es{};
                if (with_scales) { es.gate = dGS.as(); es.up = dUS.as(); es.ids = dIds16.as<int32_t>(); }
                situ_rows(dG.as(), nullptr, n_ff, count, beta, lb, nullptr, dQ8Ref.ptr, with_scales ? &es : nullptr);

                // (a) Fused gate_up (table_u == table_g, offset_u == gu_bytes)
                const MmvqIdsGuSitu a_fused{dTabFused.as<const void*>(), dTabFused.as<const void*>(),
                                            dIds16.as<int32_t>(), 0, gu_bytes, dXq.ptr, xq_row, 8,
                                            dQ8Got.ptr, with_scales ? dGS.as() : nullptr,
                                            with_scales ? dUS.as() : nullptr, beta, lb};
                if (!native_mmvq_ids_gu_situ_q8(type, a_fused, count, ni, n_ff, nullptr)) { ++bad; continue; }
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "gu_situ_q8 fused %s c=%d sc=%d",
                              ggml_type_name(ggml_type(type)), count, int(with_scales));
                bad += check_q8(dQ8Got.read<uint8_t>(q8_b), dQ8Ref.read<uint8_t>(q8_b), count, lbl, exact_l8);

                // (b) Split gate & up (table_u != table_g, two separate indirect tables!)
                const MmvqIdsGuSitu a_split{dTabG.as<const void*>(), dTabU.as<const void*>(),
                                            dIds16.as<int32_t>(), 0, 0, dXq.ptr, xq_row, 8,
                                            dQ8Got.ptr, with_scales ? dGS.as() : nullptr,
                                            with_scales ? dUS.as() : nullptr, beta, lb};
                if (!native_mmvq_ids_gu_situ_q8(type, a_split, count, ni, n_ff, nullptr)) { ++bad; continue; }
                std::snprintf(lbl, sizeof lbl, "gu_situ_q8 split %s c=%d sc=%d",
                              ggml_type_name(ggml_type(type)), count, int(with_scales));
                bad += check_q8(dQ8Got.read<uint8_t>(q8_b), dQ8Ref.read<uint8_t>(q8_b), count, lbl, exact_l8);
            }
        }

        // (c) Graph capture + ICB replay of split gate/up (verifies indirect_table + indirect_table2 inside Metal ICB)
        if (type == 42 || type == 12) {
            const size_t q8_8_b = kernels::native_q8_1_bytes(n_ff, 8);
            const kernels::MmvqIds ref_g{dTabFused.as<const void*>(), dIds16.as<int32_t>(), 0,
                                         dXq.ptr, xq_row, 8, dG.as(), (size_t) (2 * n_ff)};
            kernels::native_mmvq_ids(type, ref_g, 8, ni, 2 * n_ff, nullptr);
            situ_rows(dG.as(), nullptr, n_ff, 8, beta, lb, nullptr, dQ8Ref.ptr, nullptr);
            std::vector<uint8_t> zeros_q8(q8_8_b, 0);
            dQ8Got.put(zeros_q8.data(), q8_8_b);
            g::Stream st = nullptr;
            ck(g::stream_create(&st));
            ck(g::begin_capture(st));
            const MmvqIdsGuSitu a_icb{dTabG.as<const void*>(), dTabU.as<const void*>(),
                                      dIds16.as<int32_t>(), 0, 0, dXq.ptr, xq_row, 8,
                                      dQ8Got.ptr, nullptr, nullptr, beta, lb};
            native_mmvq_ids_gu_situ_q8(type, a_icb, 8, ni, n_ff, st);
            g::Graph gr = nullptr;
            ck(g::end_capture(st, &gr));
            g::GraphExec ex = nullptr;
            ck(g::graph_instantiate(&ex, gr));
            g::graph_destroy(gr);
            ck(g::graph_launch(ex, st));
            ck(g::stream_synchronize(st));
            ck(g::graph_exec_destroy(ex));
            ck(g::stream_destroy(st));
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "gu_situ_q8 split ICB %s", ggml_type_name(ggml_type(type)));
            bad += check_q8(dQ8Got.read<uint8_t>(q8_8_b), dQ8Ref.read<uint8_t>(q8_8_b), 8, lbl, exact_l8);
        }

        // (d) Negative id (-1) row skip test (composable with GPU tail-skip)
        const size_t q8_8_b = kernels::native_q8_1_bytes(n_ff, 8);
        const size_t q8_1_b = kernels::native_q8_1_bytes(n_ff, 1);
        std::vector<uint8_t> sentinel(q8_8_b, 0x5Au);
        dQ8Got.put(sentinel.data(), q8_8_b);
        const kernels::MmvqIds ref_7{dTabFused.as<const void*>(), dIdsNeg.as<int32_t>(), 0,
                                     dXq.ptr, xq_row, 8, dG.as(), (size_t) (2 * n_ff)};
        kernels::native_mmvq_ids(type, ref_7, 7, ni, 2 * n_ff, nullptr);
        situ_rows(dG.as(), nullptr, n_ff, 7, beta, lb, nullptr, dQ8Ref.ptr, nullptr);
        const MmvqIdsGuSitu a_neg{dTabG.as<const void*>(), dTabU.as<const void*>(),
                                  dIdsNeg.as<int32_t>(), 0, 0, dXq.ptr, xq_row, 8,
                                  dQ8Got.ptr, nullptr, nullptr, beta, lb};
        if (!native_mmvq_ids_gu_situ_q8(type, a_neg, 8, ni, n_ff, nullptr)) { ++bad; }
        else {
            auto got8 = dQ8Got.read<uint8_t>(q8_8_b);
            auto ref7 = dQ8Ref.read<uint8_t>(7 * q8_1_b);
            std::vector<uint8_t> got7(got8.begin(), got8.begin() + (ptrdiff_t) (7 * q8_1_b));
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "gu_situ_q8 neg-id active %s", ggml_type_name(ggml_type(type)));
            bad += check_q8(got7, ref7, 7, lbl, exact_l8);
            int touched = 0;
            for (size_t i = 7 * q8_1_b; i < q8_8_b; ++i) touched += (got8[i] != 0x5Au);
            std::printf("gu_situ_q8 neg-id skipped row %s: %s (%d bytes touched)\n",
                        ggml_type_name(ggml_type(type)), touched ? "FAIL" : "ok", touched);
            bad += (touched > 0);
        }

        const void* empty = nullptr;
        ck(strata::gpu::metal::register_indirect(dTabFused.ptr, &empty, 0));
        ck(strata::gpu::metal::register_indirect(dTabG.ptr, &empty, 0));
        ck(strata::gpu::metal::register_indirect(dTabU.ptr, &empty, 0));
    }
    strata::gpu::metal::set_optimize(false);
    ggml_quantize_free();
    return bad;
}

}  // namespace

int main() {
    int bad = mixes();
    // a token over the whole context, which ink_attend() splits into runs; a window's ring; a prompt batch; a recorded
    // call (positions on the card) over a ring; a short context
    bad += attention({"ink_attend: a token, 3,000 keys", 1, 2999, 0, 0, 1024, false});
    bad += attention({"ink_attend: a token, a window of 256 in a ring", 1, 700, 256, 260, 256, false});
    bad += attention({"ink_attend: a token, 20 keys", 1, 19, 0, 0, 1024, false});
    bad += attention({"ink_attend: a prompt batch of 40", 40, 100, 0, 0, 64, false});
    bad += attention({"ink_attend: 4 tokens, positions on the card, a ring", 4, 500, 128, 136, 128, true});
    bad += attention({"ink_attend_batch: 100 tokens after 300", 100, 300, 0, 0, 64, false, true});
    bad += attention({"ink_attend_batch: 70 tokens, a window of 128 in a ring", 70, 500, 128, 198, 128, false, true});
    // Native fp8 / q8_0 / q4_0 + ring > 0 + per = 4, 8 GQA
    for (int fmt : {1, 2, 3}) {
        const char* nm = fmt == 1 ? "fp8" : fmt == 2 ? "q8_0" : "q4_0";
        bad += attention({nm, 1, 700, 256, 260, 256, false, false, 6, fmt});
        bad += attention({nm, 4, 2400, 0, 0, 128, false, false, 6, fmt});
        bad += attention({nm, 70, 500, 128, 198, 128, false, true, 6, fmt});
    }
    bad += attention({"ink_attend: per=4 GQA", 1, 2400, 0, 0, 128, false, false, 8, 0});
    bad += attention({"ink_attend: per=8 GQA", 4, 2400, 0, 0, 128, false, false, 16, 0});
    bad += attention({"ink_attend_batch: per=8 GQA", 70, 500, 128, 198, 128, false, true, 16, 0});
    bad += attention_scoped_gate();
    bad += convolutions(5) + convolutions(40);
    bad += conv_mixes(1, 1) + conv_mixes(1, 3) + conv_mixes(4, 1) + conv_mixes(4, 3);
    bad += qkv();
    bad += situ_gates();
    bad += loopcd_extrap();
    bad += defer_add();
    bad += dflash2_metal();
    bad += gpu_pruning_nan_safety();
    bad += fused_gu_situ();
    std::printf("%s\n", bad ? "FAILED" : "all passed");
    return bad != 0;
}
