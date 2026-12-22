// engine/sycl/src/poly/qwen4.cpp - Qwen4's kernels (src/poly/qwen4_kernels.hpp) on SYCL other than the QSA indexer
// and attention, the GDN decode and the looped / two-bit draft head ones: the hyper-connections' gated residual read
// and write, the PLE n-gram engram's gate, norm and dilated convolution, the MTP block's input, and the fused GEMVs
// of the hyper-connections' down and up projections, the SwiGLU clamp, the MoE combine and the attention gate.  Each
// is a translation of src/poly/qwen4.cu's kernel of the same name, a CUDA block a work-group and a warp a sub-group of
// 32, with every sum, fma and reduction in the CUDA order.  A row quantized in the launch that makes it has the bytes
// native_quantize_q8_1() gives it here (mmvq.cpp's quantize_one()), as in inkling.cpp.
#include "dev.hpp"
#include "q4_split_view.hpp"

#include "poly/qwen4_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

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

// a launch without local memory, a thread an item
template <class K> void plain(void* stream, sycl::nd_range<3> r, K k) {
    q(stream).parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 { k(it); });
}

inline float q4_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// qwen4.cu's block_sum_256: the warps' sums, then the first warp adds the eight of them (lanes 8 to 31 add zero).
// part: 8 floats.
inline float block_sum_256(float v, float* part, const sycl::nd_item<3>& it) {
    const int tid = (int) it.get_local_id(2);
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    sync_block(it);
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    sync_block(it);
    const float tot = part[0];
    sync_block(it);
    return tot;
}

struct QB {   // a q8_1 block, as native_quantize_q8_1() writes it
    sycl::half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {   // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    sycl::half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {   // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    sycl::half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

// 16-byte loads (CUDA's uint4 / float4)
struct alignas(16) U4 { uint32_t x, y, z, w; };
struct alignas(16) F4 { float x, y, z, w; };

inline int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}

// For 4 packed unsigned 6-bit values in [0, 63], 4 packed signed int8 values (v - 32), as qwen4.cu computes it.
inline int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(float v) { return sycl::fabs(v) > kHalfMax ? sycl::copysign(kHalfMax, v) : v; }

// Value i of a row into its q8_1 blocks, mmvq.cpp's quantize_one() arithmetic; a sub-group's 32 lanes hold one block.
// (qwen4.cu divides with the fast-math division of native_mmvq.cu's quantizer, STRATA_Q81_FASTMATH_DIV; the SYCL
// quantizer, mmvq.cpp's, divides as written, so this one does too.)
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

inline float lo_ds(const QB* b) { return (float) b->ds[0]; }   // CUDA's __low2float(ds)

inline float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(sycl::popcount(snaps & ((1u << row) - 1u))) * stride;
}

// ---- 1. Fused gated residual ----

// q4_gr_norm_kernel: grid rows * hc, 256 a work-group.  part: 8 floats.
// HALF: xn's values also as Mmq::quantize() writes them (halves at xh, rows of hc * n_embd), the same roundings
// inv_out (HALF only): the row's 1 / rms at inv_out[t * hc + c] in place of xn's values (q4_gr_gate_mean_r() makes
// them again from r, the same products)
template <bool WRITE_PREV, bool QUANT, bool HALF = false>
void gr_norm(const sycl::nd_item<3>& it, float* part, float* r, const float* block_out, const float* prev_inject,
             const float* w_norm, float* xn, QB* xq, int n_embd, int hc, float eps, sycl::half* xh = nullptr,
             float* inv_out = nullptr) {
    const int b = (int) it.get_group(2);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = (int) it.get_local_id(2);
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        // each thread's up-to-8 elements in registers (no second read of r_row)
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = sycl::fma(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = sycl::fma(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part, it);
        const float inv = sycl::rsqrt(total_ss / float(n_embd) + eps);
        if (HALF && inv_out && tid == 0) inv_out[(size_t) t * hc + c] = inv;
        QB* q_base = nullptr;
        if constexpr (QUANT) q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        // WRITE_PREV false and the row sliced (launch_gr_norm: a few tokens): a work-group a 256 outputs (group(1)),
        // each with the whole row's sum as above; one work-group a row writes them all
        const int only = WRITE_PREV || it.get_group_range(1) == 1 ? -1 : (int) it.get_group(1);
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            if (only >= 0 && k != only) continue;   // n_embd % 32 == 0 when quantized: whole sub-groups
            const float xi = cached[k] * inv * wn[i];
            if (!HALF || !inv_out) xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
            if constexpr (HALF) xh[row_off + i] = sycl::half(sycl::clamp(xi, -65504.0f, 65504.0f));
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = sycl::fma(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = sycl::fma(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part, it);
    const float inv = sycl::rsqrt(total_ss / float(n_embd) + eps);
    if (HALF && inv_out && tid == 0) inv_out[(size_t) t * hc + c] = inv;
    QB* q_base = nullptr;
    if constexpr (QUANT) q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * wn[i];
        if (!HALF || !inv_out) xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
        if constexpr (HALF) xh[row_off + i] = sycl::half(sycl::clamp(xi, -65504.0f, 65504.0f));
    }
}

template <bool WRITE_PREV, bool QUANT, bool HALF = false>
void launch_gr_norm(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                    QB* xq, int n_embd, int hc, int rows, float eps, void* stream, sycl::half* xh = nullptr,
                    float* inv_out = nullptr) {
    // Without the residual's update, a row of up to 2048 values goes to one work-group a 256 outputs, each adding the
    // whole row's squares as the single work-group does (the same sum): 4 work-groups for a decode step's 4 streams
    // took 8 us on an Arc B390.  With it, a work-group's write would reach another's read of the row: one a row.  Only
    // for a few tokens (a decode step, a window): a prompt's rows fill the card already, and each slice reading the
    // whole row made 160 launches of a 4,096-token prompt 111 -> 432 ms.
    const unsigned slices = !WRITE_PREV && n_embd <= 2048 && rows <= 8 ? groups(size_t(n_embd), 256) : 1;
    with_local(stream, grid(unsigned(rows * hc), slices, 1, 256), 8, [=](const sycl::nd_item<3>& it, float* part) {
        gr_norm<WRITE_PREV, QUANT, HALF>(it, part, r, block_out, prev_inject, w_norm, xn, xq, n_embd, hc, eps, xh, inv_out);
    });
}

// q4_gr_silu_kernel: grid rows, 256 a work-group
template <bool SPLIT, bool QUANT>
void launch_gr_silu(const float* in, float* lo, QB* lo_xq, float* inject, int hc_lr, int hc, int rows, void* stream) {
    plain(stream, grid(unsigned(rows), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int t = (int) it.get_group(2);
        const int tid = (int) it.get_local_id(2);
        const float inv_hc = 1.0f / float(hc);
        const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
        float* dst = lo + (size_t) t * hc_lr;
        QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;
        if constexpr (SPLIT) {
            if (tid < hc && inject != nullptr) inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
        for (int k0 = 0; k0 < hc_lr; k0 += 256) {
            const int k = k0 + tid;
            if (k < hc_lr) {   // hc_lr % 32 == 0 when quantized: a sub-group is all in or all out
                const float v = src[k] * inv_hc;
                const float y = v * q4_sigmoid(v);
                dst[k] = y;
                if constexpr (QUANT) q8_put(q_dst, k, y);
            }
        }
    });
}

// q4_gr_gate_mean_kernel: grid rows, 256 a work-group.  inv (FROM_R): xn is not in memory; xn is r (read as `xn`),
// value c * n_embd + d of the row made again as gr_norm() made it, r * inv[t * hc + c] * w_norm[c * n_embd + d]
template <bool QUANT, int HC_FIXED, bool FROM_R = false>
void launch_gr_gate_mean(const float* xn, const float* gate, float* mixed, QB* mixed_xq, int n_embd, int hc, int rows,
                         void* stream, const float* inv = nullptr, const float* w_norm = nullptr) {
    // a work-group a 256 columns of a row (one for a decode step's row took 4.5 us on an Arc B390): each column's
    // value is the same products in the same order wherever it is made, and its q8_1 block the same 32 lanes'
    plain(stream, grid(groups(size_t(n_embd), 256), unsigned(rows), 1, 256), [=](const sycl::nd_item<3>& it) {
        const int t = (int) it.get_group(1);
        const int tid = (int) it.get_local_id(2);
        const int H = HC_FIXED > 0 ? HC_FIXED : hc;
        const float inv_hc = 1.0f / float(H);
        const size_t base = (size_t) t * H * n_embd;
        float* out = mixed + (size_t) t * n_embd;
        QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;
        // n_embd % 32 == 0 when quantized: a sub-group is all in or all out
        for (int d = (int) it.get_group(2) * 256 + tid; d < n_embd; d += (int) it.get_group_range(2) * 256) {
            float acc = 0.0f;
            if constexpr (FROM_R) {
                static_assert(HC_FIXED > 0, "the rebuilt xn takes a fixed stream count");
#pragma unroll
                for (int c = 0; c < HC_FIXED; ++c) {
                    const size_t idx = base + (size_t) c * n_embd + d;
                    const float xi = xn[idx] * inv[(size_t) t * HC_FIXED + c] * w_norm[(size_t) c * n_embd + d];
                    acc = sycl::fma(xi, q4_sigmoid(gate[idx]), acc);
                }
            } else if constexpr (HC_FIXED > 0) {
#pragma unroll
                for (int c = 0; c < HC_FIXED; ++c) {
                    const size_t idx = base + (size_t) c * n_embd + d;
                    acc = sycl::fma(xn[idx], q4_sigmoid(gate[idx]), acc);
                }
            } else {
                for (int c = 0; c < H; ++c) {
                    const size_t idx = base + (size_t) c * n_embd + d;
                    acc = sycl::fma(xn[idx], q4_sigmoid(gate[idx]), acc);
                }
            }
            const float y = acc * inv_hc;
            out[d] = y;
            if constexpr (QUANT) q8_put(q_out, d, y);
        }
    });
}

// ---- 2. PLE n-gram engram ----

// q4_ple_gate_norm_kernel: grid rows * hc, 256 a work-group.  part: 8 floats.
void ple_gate_norm(const sycl::nd_item<3>& it, float* part, const float* ple_k, const float* ple_v,
                   const float* hidden, const float* w_nk, const float* w_nq, const float* w_nc, float* gated,
                   float* conv_in, int n_embd, int hc, float eps) {
    const int b = (int) it.get_group(2);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = (int) it.get_local_id(2);
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = sycl::fma(kv, kv, ssk);
        ssq = sycl::fma(hv, hv, ssq);
    }
    const float inv_k = sycl::rsqrt(block_sum_256(ssk, part, it) / float(n_embd) + eps);
    const float inv_q = sycl::rsqrt(block_sum_256(ssq, part, it) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = sycl::fma(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part, it) / sycl::sqrt(float(n_embd));
    const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = sycl::fma(gv, gv, ssg);
    }
    const float inv_g = sycl::rsqrt(block_sum_256(ssg, part, it) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
}

// ple_conv_res_body: a thread a channel, the rows in order
inline void ple_conv_res_body(int c, const float* conv_in, const float* gated, const float* w_conv, float* hist,
                              float* hidden, int channels, int conv_k, int dil, int rows, float* snap, size_t stride,
                              unsigned snaps) {
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) sum = sycl::fma(h[k * dil], wc[k], sum);
        sum = sycl::fma(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (float* sp = snap_of(snap, stride, snaps, t)) {
            float* dst = sp + (size_t) c * hlen;
            for (int r = 0; r < hlen; ++r) dst[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

void launch_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv, float* hist, float* hidden,
                         int channels, int conv_k, int dil, int rows, float* snap, size_t stride, unsigned snaps,
                         void* stream) {
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int c = (int) (it.get_group(2) * 256 + it.get_local_id(2));
        ple_conv_res_body(c, conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
    });
}

// ---- 6. Fused MoE and gated-residual kernels ----

// ---- 6B. GR down(+inject) + SiLU(/hc) + Q8_1: q4_gr_down_silu_quant() below, from the unfused kernels ----

// Buffers of the composed GR kernels below, kept for the process: slot 0 the down projection's rows before the split,
// rows x (hc_lr + hc) floats; slot 1 the up projection's gates, rows x hc x n_embd.  A decode window's SYCL graph
// records these pointers, so a buffer is never freed and its growth neither waits on the queue (not allowed while it
// records) nor moves a buffer a recorded graph still uses: a larger request takes a new one and the old one stays.
// The first request takes room for 8 rows, the most the wrappers accept, so each buffer is allocated once.
float* gr_scratch(void* stream, size_t floats, size_t first, int slot) {
    static float* p[2] = {nullptr, nullptr};
    static size_t have[2] = {0, 0};
    if (floats > have[slot]) {
        const size_t n = std::max(floats, first);
        p[slot] = sycl::malloc_device<float>(n, strata::gpu::sycl_queue(stream));
        if (!p[slot]) throw std::runtime_error("the composed GR kernels: no memory for their rows");
        have[slot] = n;
    }
    return p[slot];
}

// ---- 6C. GR up + sigmoid gate + stream mean + Q8_1: the engine's lin() and q4_gr_gate_mean_quant() ----

// ---- 6D. Fused MoE combine (shared gate + routed sum) + GR tail write (+ DFlash2 tap) ----

template <bool HAS_TAP>
void launch_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d, const float* w,
                                 const float* down_scale, const int32_t* ids, const float* inject, float* tap_out,
                                 int64_t tap_stride, int n_embd, int n_used, int hc, int rows, void* stream) {
    plain(stream, grid(groups(n_embd, 128), unsigned(rows), 1, 128), [=](const sycl::nd_item<3>& it) {
        const int i = (int) (it.get_group(2) * 128 + it.get_local_id(2));
        if (i >= n_embd) return;
        const int t = (int) it.get_group(1);
        const size_t first = (size_t) t * (size_t) n_used;
        float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
        float s = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float wk = w[first + k];
            if (down_scale) wk *= down_scale[ids[first + k]];
            s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
        }
        fo_i += s;
        float tap_s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
            float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
            const float rv = sycl::fma(fo_i, gw, *rp);
            *rp = rv;
            if constexpr (HAS_TAP) tap_s += rv;
        }
        if constexpr (HAS_TAP) tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    });
}

}  // namespace

// ---- Host launch wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq)
        launch_gr_norm<false, true>(const_cast<float*>(r), nullptr, nullptr, w_norm, xn, (QB*) xq, n_embd, hc, rows, eps, stream);
    else
        launch_gr_norm<false, false>(const_cast<float*>(r), nullptr, nullptr, w_norm, xn, nullptr, n_embd, hc, rows, eps, stream);
}

void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void* stream, float* inv) {
    if (rows <= 0) return;
    auto* xh = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(mq) + mmq_halves_at(rows, int64_t(hc) * n_embd));
    launch_gr_norm<false, false, true>(const_cast<float*>(r), nullptr, nullptr, w_norm, xn, nullptr, n_embd, hc, rows, eps,
                                       stream, xh, inv);
}

void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void* stream, float* inv) {
    if (rows <= 0) return;
    auto* xh = reinterpret_cast<sycl::half*>(static_cast<uint8_t*>(mq) + mmq_halves_at(rows, int64_t(hc) * n_embd));
    launch_gr_norm<true, false, true>(r, block_out, prev_inject, w_norm, xn, nullptr, n_embd, hc, rows, eps, stream, xh, inv);
}

void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (hc != 4 || (mixed_xq && n_embd % 32 != 0)) throw std::invalid_argument("q4_gr_gate_mean_r: 4 streams, n_embd % 32");
    if (mixed_xq) launch_gr_gate_mean<true, 4, true>(r, gate, mixed, (QB*) mixed_xq, n_embd, 4, rows, stream, inv, w_norm);
    else launch_gr_gate_mean<false, 4, true>(r, gate, mixed, nullptr, n_embd, 4, rows, stream, inv, w_norm);
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    plain(stream, grid(unsigned(rows * hc), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int b = (int) it.get_group(2);
        const int t = b / hc;
        const int c = b - t * hc;
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
        float* r_row = r + ((size_t) t * hc + c) * n_embd;
        const float* bo = block_out + (size_t) t * n_embd;
        for (int i = (int) it.get_local_id(2); i < n_embd; i += 256) r_row[i] = sycl::fma(bo[i], gw, r_row[i]);
    });
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq)
        launch_gr_norm<true, true>(r, block_out, prev_inject, w_norm, xn, (QB*) xq, n_embd, hc, rows, eps, stream);
    else
        launch_gr_norm<true, false>(r, block_out, prev_inject, w_norm, xn, nullptr, n_embd, hc, rows, eps, stream);
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq) launch_gr_silu<true, true>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc, rows, stream);
    else launch_gr_silu<true, false>(lo_inj, lo, nullptr, inject, hc_lr, hc, rows, stream);
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq) launch_gr_silu<false, true>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc, rows, stream);
    else launch_gr_silu<false, false>(nullptr, lo, nullptr, nullptr, hc_lr, hc, rows, stream);
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4) launch_gr_gate_mean<true, 4>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4, rows, stream);
        else launch_gr_gate_mean<true, 0>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc, rows, stream);
    } else {
        if (hc == 4) launch_gr_gate_mean<false, 4>(xn, gate, mixed, nullptr, n_embd, 4, rows, stream);
        else launch_gr_gate_mean<false, 0>(xn, gate, mixed, nullptr, n_embd, hc, rows, stream);
    }
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    with_local(stream, grid(unsigned(rows * hc), 1, 1, 256), 8, [=](const sycl::nd_item<3>& it, float* part) {
        ple_gate_norm(it, part, ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd,
                      hc, eps);
    });
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap_v, size_t stride, unsigned snaps, int snap_fmt, uint32_t*) {
    if (snap_v && snap_fmt != kSnapF32) throw std::invalid_argument("q4_ple_conv_res: F32 snapshots only on SYCL");
    float* snap = static_cast<float*>(snap_v);
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        // q4_ple_conv_res_batch_kernel: a thread a (channel, row), then q4_ple_hist_update_kernel
        plain(stream, grid(groups(channels, 256), unsigned(rows), 1, 256), [=](const sycl::nd_item<3>& it) {
            const int c = (int) (it.get_group(2) * 256 + it.get_local_id(2));
            if (c >= channels) return;
            const int t = (int) it.get_group(1);
            const float* wc = w_conv + (size_t) c * conv_k;
            const float* hc_ptr = hist + (size_t) c * hlen;
            float sum = 0.0f;
            for (int k = 0; k < conv_k; ++k) {
                const int p = t - (conv_k - 1 - k) * dil;
                const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
                sum = sycl::fma(x, wc[k], sum);
            }
            const size_t idx = (size_t) t * channels + c;
            const float act = sum * q4_sigmoid(sum);
            hidden[idx] += gated[idx] + act;
        });
        plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
            const int c = (int) (it.get_group(2) * 256 + it.get_local_id(2));
            if (c >= channels) return;
            float h[16];
            float* hc_ptr = hist + (size_t) c * hlen;
            for (int r = 0; r < hlen; ++r) {
                const int p = rows - hlen + r;
                h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
            }
            for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
        });
    } else {
        launch_ple_conv_res(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps, stream);
    }
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    if (seqs.snap_fmt != kSnapF32) throw std::invalid_argument("q4_ple_conv_res_seqs: F32 snapshots only on SYCL");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    // CUDA launches the sequences as the grid's y; each sequence's work is independent of the others', so a launch a
    // sequence gives the same values (and keeps the kernel from copying the whole SeqStates for a run-time index).
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = (size_t) seqs.first[k] * channels;
        launch_ple_conv_res(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off, channels, conv_k, dil,
                            seqs.rows[k], static_cast<float*>(seqs.snap[k]), 0, seqs.snap[k] ? 1u : 0u, stream);
    }
}

// ---- the PLE convolution of a read-only verify window (qwen4.cu's q4_ple_conv_res_ro / q4_ple_hist_commit)
//
// q4_ple_conv_res_ro(): ple_conv_res_body() with `hist` only read and each row's input stashed in ro_in, so `hidden`
// gets its bits; q4_ple_hist_commit() then shifts the accepted rows' inputs into `hist`, as ple_conv_res_body() would
// have left it after those rows.

void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int c = (int) (it.get_group(2) * 256 + it.get_local_id(2));
        if (c >= channels) return;
        float h[16];
        const float* hc_ptr = hist + (size_t) c * hlen;
        for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
        const float* wc = w_conv + (size_t) c * conv_k;
        for (int t = 0; t < rows; ++t) {
            const size_t idx = (size_t) t * channels + c;
            const float x_cur = conv_in[idx];
            ro_in[idx] = x_cur;
            float sum = 0.0f;
            for (int k = 0; k < conv_k - 1; ++k) sum = sycl::fma(h[k * dil], wc[k], sum);
            sum = sycl::fma(x_cur, wc[conv_k - 1], sum);
            const float act = sum * q4_sigmoid(sum);
            hidden[idx] += gated[idx] + act;
            for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
            h[hlen - 1] = x_cur;
        }
    });
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    Q4CommitPath p{};
    if (path) p = *path;
    const bool use_path = path != nullptr;
    plain(stream, grid(groups(channels, 256), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int c = (int) (it.get_group(2) * 256 + it.get_local_id(2));
        if (c >= channels) return;
        float h[16];
        float* hc_ptr = hist + (size_t) c * hlen;
        for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];
        for (int step = 0; step < n_keep; ++step) {
            const int row = use_path ? (int) p.idx[step] : step;
            for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
            h[hlen - 1] = ro_in[(size_t) row * channels + c];
        }
        for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
    });
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    with_local(stream, grid(unsigned(rows * hc), 1, 1, 256), 8, [=](const sycl::nd_item<3>& it, float* part) {
        const int b = (int) it.get_group(2);
        const int t = b / hc;
        const int c = b - t * hc;
        const int tid = (int) it.get_local_id(2);
        const float* er = e + (size_t) t * n_embd;
        const float* hr = h + ((size_t) t * hc + c) * n_embd;
        const float* wh = w_hnorm + (size_t) c * n_embd;
        float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);
        float sse = 0.0f, ssh = 0.0f;
        for (int d = tid; d < n_embd; d += 256) {
            const float ev = er[d], hv = hr[d];
            sse = sycl::fma(ev, ev, sse);
            ssh = sycl::fma(hv, hv, ssh);
        }
        const float inv_e = sycl::rsqrt(block_sum_256(sse, part, it) / float(n_embd) + eps);
        const float inv_h = sycl::rsqrt(block_sum_256(ssh, part, it) / float(n_embd) + eps);
        for (int d = tid; d < n_embd; d += 256) {
            dst[d] = er[d] * inv_e * w_enorm[d];
            dst[n_embd + d] = hr[d] * inv_h * wh[d];
        }
    });
}

namespace {
// q4_split_view.hpp: the halves q4_split_2d() left in its source
struct SplitRecord {
    const float* in = nullptr;
    const float* half[2] = {nullptr, nullptr};
    size_t width[2] = {0, 0};
    size_t rows = 0;
    bool live[2] = {false, false};
};
SplitRecord g_split;
std::mutex g_split_mu;
}  // namespace

const float* q4_split_view(const float* p, size_t pitch, size_t* pitch_out, bool take) {
    *pitch_out = pitch;
    std::lock_guard<std::mutex> lock(g_split_mu);
    for (int k = 0; k < 2; ++k) {
        if (!g_split.live[k] || pitch != g_split.width[k]) continue;
        const float* h = g_split.half[k];
        if (p < h || p >= h + g_split.rows * g_split.width[k]) continue;
        const size_t off = size_t(p - h), row = off / pitch, col = off % pitch;
        const size_t stride = g_split.width[0] + g_split.width[1];
        if (take) g_split.live[k] = false;
        *pitch_out = stride;
        return g_split.in + row * stride + (k == 0 ? 0 : g_split.width[0]) + col;
    }
    return p;
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    {
        // the qkv | z split (its readers only read; beta | alpha, 32 + 32, is changed in place after: copied)
        static const bool view = [] { const char* e = std::getenv("STRATA_SYCL_Q4_SPLIT_VIEW"); return !(e && e[0] == '0'); }();
        std::lock_guard<std::mutex> lock(g_split_mu);
        // a copied split (beta | alpha, right after qkv | z) leaves the record alone: its readers have not run yet
        if (view && na >= 256 && nb >= 256) {
            g_split.in = in;
            g_split.half[0] = out_a;
            g_split.half[1] = out_b;
            g_split.width[0] = size_t(na);
            g_split.width[1] = size_t(nb);
            g_split.rows = size_t(rows);
            g_split.live[0] = g_split.live[1] = true;
            return;
        }
    }
    const size_t total = (size_t) rows * (na + nb);
    plain(stream, grid(groups(total, 256), 1, 1, 256), [=](const sycl::nd_item<3>& it) {
        const int width = na + nb;
        const size_t idx = it.get_group(2) * 256 + it.get_local_id(2);
        if (idx >= total) return;
        const int r = (int) (idx / width);
        const int c = (int) (idx - (size_t) r * width);
        const float v = in[idx];
        if (c < na) out_a[(size_t) r * na + c] = v;
        else out_b[(size_t) r * nb + (c - na)] = v;
    });
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8_, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    QB* q8 = (QB*) q8_;
    plain(stream, grid(groups(n, 256), unsigned(rows), 1, 256), [=](const sycl::nd_item<3>& it) {
        const int i = (int) (it.get_group(2) * 256 + it.get_local_id(2));
        if (i >= n) return;   // n % 32 == 0: a sub-group is all in or all out
        const size_t y = it.get_group(1);
        const size_t idx = y * (size_t) n + (size_t) i;
        const float g = sycl::fmin(gate[idx], limit);
        const float u = sycl::fmin(sycl::fmax(up[idx], -limit), limit);
        const float h = g / (1.0f + sycl::exp(-g)) * u;
        q8_put(q8 + y * (size_t) (n >> 5), i, h);
    });
}

// CUDA's q4_gr_down_*_kernel fuse the product with the split, SiLU and Q8_1 and add the product's sums in native_mmvq's
// order there.  This port's native_mmvq() and gemv_bf16() add in their own orders, which a fused copy would have to
// follow to give the same bits (qwen4_test compares the two paths); so the product here is those kernels' and the
// rest is q4_gr_split_silu_quant() / q4_gr_silu_quant(): what the engine runs when this returns false, bit for bit.
// CUDA's STRATA_POLY_GR_FAST (q4_gr_fast_override() for its tests): its GR down and up kernels need no counter and take
// Q4_K and Q5_K too.  The composed kernels here need no counter either, so with it they take a null one and those two
// formats, with the same kernels and bits; off by default, as on the CUDA cards it does not pick.
namespace {
std::atomic<int> g_gr_fast_override{-1};
bool gr_fast_active() {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}
// the formats native_mmvq() takes for a GR product of n_in inputs
bool gr_quant_type(int w_type, int n_in) {
    if (w_type == kTypeQ8_0_Id) return n_in % 32 == 0;
    if (w_type == kTypeQ6_K_Id) return n_in % 256 == 0;
    return gr_fast_active() && (w_type == 12 || w_type == 13) && n_in % 256 == 0;   // Q4_K, Q5_K
}
}  // namespace
void q4_gr_fast_override(int mode) { g_gr_fast_override.store(mode, std::memory_order_relaxed); }

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (lo_xq != nullptr && ((q8_cnt == nullptr && !gr_fast_active()) || lo_xq == xn_xq)) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const bool quant = w_type != kTypeBF16_Id;
    if (quant ? (!xn_xq || !gr_quant_type(w_type, hc_dim))
              : (w_type != kTypeBF16_Id || !xn_f32 || (hc_dim % 8) != 0))
        return false;
    float* y = has_inject ? gr_scratch(stream, size_t(rows) * n_out, size_t(8) * n_out, 0) : lo;
    if (quant) strata::kernels::native_mmvq(w_type, w, xn_xq, y, hc_dim, n_out, rows, stream);
    else gemv_bf16((const uint16_t*) w, xn_f32, y, hc_dim, n_out, n_out, rows, stream);
    if (has_inject) q4_gr_split_silu_quant(y, lo, lo_xq, inject, hc_lr, hc, rows, stream);
    else q4_gr_silu_quant(lo, lo_xq, hc_lr, hc, rows, stream);
    return true;
}

// GR up + sigmoid gate + stream mean (+ Q8_1), composed of the unfused kernels: the up projection (native_mmvq, or
// gemv_bf16) into a buffer of the gates and q4_gr_gate_mean_quant(), so the result has the engine's fallback bits.
// qwen4.cu's single kernel quantizes in the last work-group of each 32 columns, behind a device-scope fence and
// counter: on the B390 it took 70 us a call at a decode step's shape (Q8_0 [256, 8192], 1 row), the two launches 31 us.
bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned*,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || n_embd <= 0 || hc_lr <= 0) return false;
    if (mixed_xq != nullptr && (n_embd % 32) != 0) return false;
    const int hc_dim = n_embd * hc;
    const bool quant = w_type != kTypeBF16_Id;
    if (quant ? (!lo_xq || !gr_quant_type(w_type, hc_lr))
              : (w_type != kTypeBF16_Id || !lo_f32 || (hc_lr % 8) != 0))
        return false;
    float* gate = gr_scratch(stream, size_t(rows) * hc_dim, size_t(8) * hc_dim, 1);
    if (quant) strata::kernels::native_mmvq(w_type, w_up, lo_xq, gate, hc_lr, hc_dim, rows, stream);
    else gemv_bf16((const uint16_t*) w_up, lo_f32, gate, hc_lr, hc_dim, hc_dim, rows, stream);
    q4_gr_gate_mean_quant(xn, gate, mixed, mixed_xq, n_embd, hc, rows, stream);
    return true;
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (tap_out != nullptr)
        launch_moe_combine_gr_write<true>(r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used,
                                          hc, rows, stream);
    else
        launch_moe_combine_gr_write<false>(r, fo, sg, d, w, down_scale, ids, inject, nullptr, 0, n_embd, n_used, hc,
                                           rows, stream);
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8_, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    QB* q8 = (QB*) q8_;
    plain(stream, grid(groups(d_inner, 256), unsigned(rows), 1, 256), [=](const sycl::nd_item<3>& it) {
        const int idx = (int) (it.get_group(2) * 256 + it.get_local_id(2));
        if (idx >= d_inner) return;   // d_inner % 32 == 0: a sub-group is all in or all out
        const int t = (int) it.get_group(1);
        const int h = idx / head_dim;
        const int dd = idx - h * head_dim;
        const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
        const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) dd;
        const float y = att[att_i] * q4_sigmoid(qg[g_i]);
        q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
    });
}

}  // namespace strata::poly
