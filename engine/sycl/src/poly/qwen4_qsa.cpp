// engine/sycl/src/poly/qwen4_qsa.cpp - Qwen4's Query-Sparse Attention kernels of src/poly/qwen4_kernels.hpp on SYCL:
// the indexer's key ring and pooled block keys (q4_idx_store_pool, q4_idx_store_pool_seqs), the block scores
// (q4_qsa_score), the exact radix top-k of blocks (q4_qsa_topk) and the sparse GQA attention over the selected cells,
// fp16 or Q8_0 cache (q4_qsa_attend: the split-K decode kernel and its merge for up to 16 rows, else the single-pass
// batch kernel, with its eight-heads-a-KV-head instance).  Each kernel is a translation of src/poly/qwen4.cu's of the
// same name, a CUDA block a work-group and a warp a sub-group of 32, with the sums, maxima and softmax steps in the
// same order.  The top-k selects the same cells in the same order as CUDA's (its histogram counts are order-free).
//
// CUDA's float4 reads of the queries and weights in local memory are scalar reads here, of the same values in the
// same expression; nvcc contracts a statement's multiply-adds into fmas by default, and icpx at -fp-model=precise may
// contract differently within a statement, so a score need not have CUDA's last bit (the results are checked against
// llama.cpp and against the host references of qwen4_test.cu, not CUDA's bits).
#include "dev.hpp"
#include "xe.hpp"

#include "qwen4_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using namespace strata::sycl_dev;

constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;
constexpr float kFltMax = std::numeric_limits<float>::max();

unsigned groups(size_t n, unsigned per) { return unsigned((n + per - 1) / per); }

// a launch whose work-groups need `floats` floats and `ints` ints of local memory (CUDA's __shared__ arrays)
template <class K> void with_local(void* stream, sycl::nd_range<3> r, size_t floats, size_t ints, K k) {
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> lf(sycl::range<1>(std::max<size_t>(floats, 1)), h);
        sycl::local_accessor<int, 1> li(sycl::range<1>(std::max<size_t>(ints, 1)), h);
        h.parallel_for(r, [=](sycl::nd_item<3> it) STRATA_SG32 {
            k(it, lf.get_multi_ptr<sycl::access::decorated::no>().get(),
              li.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });
}

// attend_batch's eight-head value loop loads kVAhead cells' values before it takes them, the same fmas in the same
// order (poly_tests/pattn_test.cpp holds the bits): about a fifth less time for a prompt on an Arc B390.
// STRATA_SYCL_Q4_ATTN_VAHEAD=0 loads a cell's value as it takes it; q4_attn_vahead_force() (the tests) wins.
constexpr int kVAhead = 8;
int g_vahead_force = -1;
bool attn_v_ahead_host() {
    if (g_vahead_force >= 0) return g_vahead_force == 1;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_ATTN_VAHEAD");
        return !(v && v[0] == '0');
    }();
    return on;
}

// ---- the indexer's pooled keys ----

// pool_and_rope_block(): the mean of a block's idx_block raw keys, RMS-normed and rotated (IMRoPE) into its pool row.
// Work-group: idx_dim items (a multiple of 32, up to 256); s_vec 256 floats, s_part 8.
inline void pool_and_rope_block(const sycl::nd_item<3>& it, const float* raw_cur, const float* raw_ring,
                                const float* w_k_norm, float* dst_pool, int idx_dim, int idx_block, int n_rot,
                                float theta_scale, int sections, long long p_end, long long p0, long long turn_first,
                                const int32_t* block_axis3, float eps, float* s_vec, float* s_part) {
    const int d = (int) it.get_local_id(2);
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0) ? (raw_cur + (size_t) (pk - p0) * idx_dim)
                                      : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    sync_block(it);
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = sycl::rsqrt(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    sync_block(it);

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * sycl::pow(theta_scale, float(d));
        const float c = sycl::cos(theta), s = sycl::sin(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// ---- the sparse attention's cache reads (fp16 or Q8_0) ----

template <bool IS_Q8>
inline void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv, int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = half_to_float(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(cp[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = half_to_float(kp[j]);
    }
}

template <bool IS_Q8>
inline float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv, int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = half_to_float(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]);
        return float(code) * sc;
    } else {
        return half_to_float(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]);
    }
}

// a key's 8 dimensions d0..d0+7 against query head h's (local sq, rows of 256): CUDA's expression, left to right
inline float dot8(const float* k8, const float* qh) {
    return k8[0] * qh[0] + k8[1] * qh[1] + k8[2] * qh[2] + k8[3] * qh[3] + k8[4] * qh[4] + k8[5] * qh[5] +
           k8[6] * qh[6] + k8[7] * qh[7];
}

// q4_qsa_attend_split_kernel: a chunk of 64 selected cells of one KV head and one row; partial sums, maxima and
// totals for the merge.  Local floats: sq [G_MAX][256], sp [G_MAX][64], spt [64][G_MAX]; ints: scell [64].
template <bool IS_Q8, int G_MAX>
void attend_split(void* stream, const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* part_acc, float* part_m,
                  float* part_l, int n_chunks, int dim, int n_head, int n_kv, int rows, float scale, int ring) {
    constexpr size_t kSq = 0, kSp = kSq + size_t(G_MAX) * 256, kSpt = kSp + size_t(G_MAX) * kQsaChunk;
    constexpr size_t kFloats = kSpt + size_t(kQsaChunk) * G_MAX;
    with_local(stream, grid(n_chunks, n_kv, rows, 256), kFloats, kQsaChunk,
               [=](const sycl::nd_item<3>& it, float* lf, int* scell) {
        float* sq = lf + kSq;     // [G_MAX][256]
        float* sp = lf + kSp;     // [G_MAX][kQsaChunk]
        float* spt = lf + kSpt;   // [kQsaChunk][G_MAX]
        const Cu cu{it};
        const int chunk = cu.bx();
        const int kvh = cu.by();
        const int qi = cu.bz();
        const int G = n_head / n_kv;
        const int tid = cu.tx();
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int n_ids = sel_count[qi];
        const int c0 = chunk * kQsaChunk;
        const int n_here = sycl::min(kQsaChunk, n_ids - c0);

        const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
        if (n_here <= 0) {
            if (tid < G) {
                part_m[ml_base + (size_t) tid * n_chunks] = -kFltMax;
                part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
            }
            return;
        }

        const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int i = tid; i < G * dim; i += 256) sq[(i / dim) * 256 + (i % dim)] = q_base[i];
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        sync_block(it);

        // Phase 1: scores (8 sub-groups across cells; 32 lanes read 8 consecutive dims each)
        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) dot[h] += dot8(k8, sq + h * 256 + d0);
            }
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h * kQsaChunk + c] = s * scale;
                }
            }
        }
        sync_block(it);

        // Phase 2: the chunk's softmax (a sub-group a query head), weights also by key in spt
        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h * kQsaChunk + lane] : -kFltMax;
            const float s1 = (lane + 32 < n_here) ? sp[h * kQsaChunk + lane + 32] : -kFltMax;
            const float m = warp_max(sycl::fmax(s0, s1));
            const float w0 = (lane < n_here) ? sycl::exp(s0 - m) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? sycl::exp(s1 - m) : 0.0f;
            const float l = warp_sum(w0 + w1);
            if (lane < n_here) spt[lane * G_MAX + h] = w0;
            if (lane + 32 < n_here) spt[(lane + 32) * G_MAX + h] = w1;
            if (lane == 0) {
                part_m[ml_base + (size_t) h * n_chunks] = m;
                part_l[ml_base + (size_t) h * n_chunks] = l;
            }
        }
        sync_block(it);

        // Phase 3: the weighted V sum, an item an output dimension (CUDA's float4 and scalar paths: the same fmas)
        if (tid < dim) {
            float acc[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
            for (int c = 0; c < n_here; ++c) {
                const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) acc[h] = sycl::fma(spt[c * G_MAX + h], v, acc[h]);
            }
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
                    part_acc[slot * dim + tid] = acc[h];
                }
            }
        }
    });
}

// q4_qsa_merge_kernel: the chunks of a head and row merged; grid (n_head, rows), 256 items
void attend_merge(void* stream, const float* part_acc, const float* part_m, const float* part_l, float* out,
                  int n_chunks, int dim, int n_head, int rows) {
    q(stream).parallel_for(grid(n_head, rows, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int h = cu.bx();
        const int qi = cu.by();
        const int d = cu.tx();
        if (d >= dim) return;
        const size_t base = ((size_t) qi * n_head + h) * n_chunks;
        float m_max = -kFltMax;
        for (int k = 0; k < n_chunks; ++k) {
            const float mk = part_m[base + k];
            if (mk > m_max) m_max = mk;
        }
        float l_sum = 0.0f;
        float acc = 0.0f;
        for (int k = 0; k < n_chunks; ++k) {
            const float lk = part_l[base + k];
            if (lk > 0.0f) {
                const float alpha = sycl::exp(part_m[base + k] - m_max);
                l_sum = sycl::fma(lk, alpha, l_sum);
                acc = sycl::fma(part_acc[(base + k) * dim + d], alpha, acc);
            }
        }
        out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    });
}

// q4_qsa_attend_batch_kernel: all selected cells of one KV head and one row in one pass, online softmax over chunks
// of 64.  G8: eight query heads a KV head with the queries in registers and the transposed sub-group reduction.
// Local floats: sq [G_MAX][256], sp [G_MAX][64], spt [64][G_MAX], s_m, s_l, s_alpha [G_MAX]; ints: scell [64].
template <bool IS_Q8, int G_MAX, bool G8>
void attend_batch(void* stream, const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* out, int dim, int n_head,
                  int n_kv, int rows, float scale, int ring) {
    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    constexpr size_t kSq = 0, kSp = kSq + size_t(G_MAX) * 256, kSpt = kSp + size_t(G_MAX) * kQsaChunk;
    constexpr size_t kSm = kSpt + size_t(kQsaChunk) * G_MAX, kSl = kSm + G_MAX, kSa = kSl + G_MAX;
    constexpr size_t kFloats = kSa + G_MAX;
    const bool vahead = attn_v_ahead_host();
    auto body = [=](const sycl::nd_item<3>& it, float* lf, int* scell) {
        auto attn_v_ahead = [vahead] { return vahead; };
        float* sq = lf + kSq;
        float* sp = lf + kSp;
        float* spt = lf + kSpt;
        float* s_m = lf + kSm;
        float* s_l = lf + kSl;
        float* s_alpha = lf + kSa;
        const Cu cu{it};
        const int kvh = cu.bx();
        const int qi = cu.by();
        const int G = n_head / n_kv;
        const int tid = cu.tx();
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int n_ids = sel_count[qi];

        const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int i = tid; i < G * dim; i += 256) sq[(i / dim) * 256 + (i % dim)] = q_base[i];
        if (tid < G) {
            s_m[tid] = -kFltMax;
            s_l[tid] = 0.0f;
        }
        sync_block(it);

        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

        // Eight query heads a KV head: each lane keeps its eight dimensions of the eight queries in registers, and the
        // eight dot products are summed across the sub-group in one transposed reduction whose pairs are the ones
        // warp_sum() adds (xor 16, 8, 4, 2, 1), so every score has the general instance's bits.
        float qr[8][8];
        if constexpr (G8) {
            const int d0 = lane * 8;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
#pragma unroll
                for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h * 256 + d0 + j] : 0.0f;
            }
        }

        for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
            const int n_here = sycl::min(kQsaChunk, n_ids - c0);
            if (tid < kQsaChunk) {
                int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
                if (cell >= 0 && ring > 0) cell %= ring;
                scell[tid] = cell;
            }
            sync_block(it);

            if constexpr (G8) {
                for (int c = warp; c < n_here; c += 8) {
                    const size_t row = (size_t) scell[c];
                    float dot[8];
#pragma unroll
                    for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                    const int d0 = lane * 8;
                    if (d0 < dim) {
                        float k8[8];
                        load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                        for (int h = 0; h < 8; ++h) dot[h] += dot8(k8, qr[h]);
                    }
                    const bool b16 = (lane & 16) != 0;
                    float r4[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float keep = b16 ? dot[j + 4] : dot[j];
                        const float send = b16 ? dot[j] : dot[j + 4];
                        r4[j] = keep + shfl_xor(send, 16);
                    }
                    const bool b8 = (lane & 8) != 0;
                    float r2[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float keep = b8 ? r4[j + 2] : r4[j];
                        const float send = b8 ? r4[j] : r4[j + 2];
                        r2[j] = keep + shfl_xor(send, 8);
                    }
                    const bool b4 = (lane & 4) != 0;
                    const float t = (b4 ? r2[1] : r2[0]) + shfl_xor(b4 ? r2[0] : r2[1], 4);
                    // CUDA's last two steps (t += xor 2, then t += xor 1) are (t0 + t2) + (t1 + t3) over the four lanes
                    // of a head.  Written as two shuffle-and-add steps, the device compiler takes them for a clustered
                    // reduction and adds the four in another order (on an Arc B390, 1,478 of 4,096 test sums differed
                    // from the butterfly); gathered first and added as written, they give warp_sum()'s bits.
                    const int l0 = lane & ~3;
                    const float t0 = shfl(t, l0), t1 = shfl(t, l0 + 1), t2 = shfl(t, l0 + 2), t3 = shfl(t, l0 + 3);
                    if ((lane & 3) == 0)
                        sp[((b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)) * kQsaChunk + c] = ((t0 + t2) + (t1 + t3)) * scale;
                }
            } else {
                for (int c = warp; c < n_here; c += 8) {
                    const size_t row = (size_t) scell[c];
                    float dot[G_MAX];
#pragma unroll
                    for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                    for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                        float k8[8];
                        load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                        for (int h = 0; h < G_MAX; ++h)
                            if (h < G) dot[h] += dot8(k8, sq + h * 256 + d0);
                    }
#pragma unroll
                    for (int h = 0; h < G_MAX; ++h) {
                        if (h < G) {
                            const float s = warp_sum(dot[h]);
                            if (lane == 0) sp[h * kQsaChunk + c] = s * scale;
                        }
                    }
                }
            }
            sync_block(it);

            for (int h = warp; h < G; h += 8) {
                const float s0 = (lane < n_here) ? sp[h * kQsaChunk + lane] : -kFltMax;
                const float s1 = (lane + 32 < n_here) ? sp[h * kQsaChunk + lane + 32] : -kFltMax;
                const float m_chunk = warp_max(sycl::fmax(s0, s1));
                const float m_old = s_m[h];
                const float m_new = sycl::fmax(m_old, m_chunk);
                const float alpha = (m_old > -kFltMax * 0.5f) ? sycl::exp(m_old - m_new) : 0.0f;
                const float w0 = (lane < n_here) ? sycl::exp(s0 - m_new) : 0.0f;
                const float w1 = (lane + 32 < n_here) ? sycl::exp(s1 - m_new) : 0.0f;
                const float l_chunk = warp_sum(w0 + w1);
                if (lane < n_here) {
                    sp[h * kQsaChunk + lane] = w0;
                    spt[lane * G_MAX + h] = w0;
                }
                if (lane + 32 < n_here) {
                    sp[h * kQsaChunk + lane + 32] = w1;
                    spt[(lane + 32) * G_MAX + h] = w1;
                }
                if (lane == 0) {
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = sycl::fma(s_l[h], alpha, l_chunk);
                }
            }
            sync_block(it);

            if (tid < dim) {
#pragma unroll
                for (int h = 0; h < G_MAX; ++h)
                    if (h < G) acc[h] *= s_alpha[h];
                if constexpr (G8) {
                    int c = 0;
                    if (attn_v_ahead()) {   // kVAhead cells' values loaded first, then taken in order
                        for (; c + kVAhead <= n_here; c += kVAhead) {
                            float v[kVAhead];
#pragma unroll
                            for (int u = 0; u < kVAhead; ++u)
                                v[u] = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c + u], kvh, n_kv, dim, tid);
#pragma unroll
                            for (int u = 0; u < kVAhead; ++u) {
#pragma unroll
                                for (int h = 0; h < 8; ++h) acc[h] = sycl::fma(spt[(c + u) * 8 + h], v[u], acc[h]);
                            }
                        }
                    }
                    for (; c < n_here; ++c) {
                        const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                        for (int h = 0; h < 8; ++h) acc[h] = sycl::fma(spt[c * 8 + h], v, acc[h]);
                    }
                } else {
                    for (int c = 0; c < n_here; ++c) {
                        const float v = load_v1<IS_Q8>(vals, vq8, (size_t) scell[c], kvh, n_kv, dim, tid);
#pragma unroll
                        for (int h = 0; h < G_MAX; ++h)
                            if (h < G) acc[h] = sycl::fma(sp[h * kQsaChunk + c], v, acc[h]);
                    }
                }
            }
            sync_block(it);
        }

        if (tid < dim) {
            float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) {
                if (h < G) {
                    const float l = s_l[h];
                    o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
                }
            }
        }
    };
    with_local(stream, grid(n_kv, rows, 1, 256), kFloats, kQsaChunk, body);
}

// ---- the prompt's sparse attention on the fp16 dpas (STRATA_SYCL_Q4_PATTN=1, opt-in) ----
//
// attend_prompt_tile(): fp16 cache, 8 query heads a KV head, 256 dimensions, cells by sel_ids without a ring.  A
// work-group of 4 sub-groups of 16 per (4 rows, KV head) takes the union of the 4 rows' selections, so each K and V
// row read serves the four (at 4K the union of 4 rows is 1.10-1.29 times a row's cells, measured in the model).  The
// cells go in windows of 2,048: each row's selected cells of the window as a bitmap (local atomics, any order of
// sel_ids), their union as a list, 64 of its cells a step.
//  * Q.K: A = 8 heads x 16 dimensions of Q as fp16 hi + lo (x = hi + lo to ~22 bits), from a device buffer by 2D
//    block loads, which give the dpas's A in its registers (out of local memory each A took 8 moves); B = 16
//    dimensions x 16 cells of K (lane = cell: 32 contiguous bytes of its row), read once for the 4 rows; sums in
//    float.  A row's score of a cell is kept where the cell is in its bitmap.
//  * Softmax by column (one of the 4 rows' 8 heads, 32): the scores through local memory, [column][cell], two lanes
//    a column, 32 cells each, read 8 at a time; p = exp(s - m) rounded to fp16; the totals of those rounded p.
//  * P.V as O^T = V^T P^T: A = 8 dimensions x 16 cells of V (lane = cell: 16 contiguous bytes), B = 16 cells x 16
//    columns (two rows' 8 heads); sub-group s owns dimensions 64 s .. 64 s + 63, 2 x 8 float tiles in registers
//    (the 256-register mode).  The p and rescale buffers alternate between two halves, two barriers a step.
// Not the bits of attend_batch (fp16 p and products, another summation order): poly_tests/pattn_test.cpp holds it
// against a double reference (5.9e-5 and 8.8e-5 of the output's magnitude); STRATA_SYCL_Q4_PATTN=1 turns it on.
int g_pattn_force = -1;   // q4_sycl_pattn_force(): the tests' choice over the environment
bool pattn_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SYCL_Q4_PATTN");
        return v && v[0] == '1';
    }();
    return g_pattn_force >= 0 ? g_pattn_force != 0 : on;
}

// pattn_q16(): Q's fp16 hi and lo, [row][KV head][hi, lo][head][dim], in a device buffer of this file's own (grown
// when a launch needs more; the prompt's launches are not in graphs)
const uint16_t* pattn_q16(void* stream, const float* qp, int n_head, int n_kv, int rows) {
    constexpr int D = 256;
    static uint16_t* buf = nullptr;
    static size_t cap = 0;
    const size_t need = (size_t) rows * n_head * D * 2;
    sycl::queue& qq = q(stream).q;
    if (need > cap) {
        if (buf) {
            qq.wait();
            sycl::free(buf, qq);
        }
        buf = sycl::malloc_device<uint16_t>(need, qq);
        if (!buf) throw std::runtime_error("pattn_q16: out of device memory");
        cap = need;
    }
    uint16_t* dst = buf;
    const int G = n_head / n_kv;
    q(stream).parallel_for(sycl::range<1>((size_t) rows * n_head * D), [=](sycl::id<1> i) {
        const size_t e = i[0];
        const int d = int(e % D), h = int((e / D) % n_head);
        const size_t row = e / ((size_t) D * n_head);
        const int kvh = h / G, hd = h % G;
        const float x = qp[e];
        const sycl::half hi = sycl::half(x);
        const sycl::half lo = sycl::half(x - float(hi));
        const size_t at = (((row * n_kv + kvh) * 2) * G + hd) * D + d;
        dst[at] = sycl::bit_cast<uint16_t>(hi);
        dst[at + (size_t) G * D] = sycl::bit_cast<uint16_t>(lo);
    });
    return buf;
}

// the kernel with 256 registers a thread and sub-groups of 16, as its properties (get(properties_tag))
template <class F> struct PattnKernel {
    F f;
    void operator()(sycl::nd_item<1> it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
template <class F> void pattn_launch(sycl::handler& h, size_t groups, F body) {
    h.parallel_for(sycl::nd_range<1>(groups * 64, 64), PattnKernel<F>{body});
}

void attend_prompt_tile(void* stream, const float* qp, const uint16_t* keys, const uint16_t* vals,
                        const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, float* out, int n_head,
                        int n_kv, int rows, float scale) {
    constexpr int D = 256, G = 8, R = 4, NC = R * G, SS = 64, HC = SS / 2, WC = 2048, WW = WC / 32;
    const uint16_t* q16 = pattn_q16(stream, qp, n_head, n_kv, rows);
    const size_t tiles = size_t((rows + R - 1) / R);
    q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> l_sc(sycl::range<1>(NC * SS), h);         // [column][cell] scores
        sycl::local_accessor<uint16_t, 1> l_pt(sycl::range<1>(2 * NC * SS), h);  // [half][column][cell] fp16 p
        sycl::local_accessor<float, 1> l_al(sycl::range<1>(2 * NC), h);          // [half][column] rescale
        sycl::local_accessor<uint32_t, 1> l_bm(sycl::range<1>(R * WW), h);       // [row][word] the window's cells
        sycl::local_accessor<uint16_t, 1> l_ls(sycl::range<1>(WC), h);           // the union, window offsets
        sycl::local_accessor<int, 1> l_n(sycl::range<1>(1), h);
        pattn_launch(h, tiles * n_kv, [=](sycl::nd_item<1> it) {
            auto sg = it.get_sub_group();
            auto wg = it.get_group();
            const int s = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
            const int tid = int(it.get_local_id(0));
            const int tile = int(it.get_group(0)) / n_kv, kvh = int(it.get_group(0)) % n_kv;
            const int qi0 = tile * R;
            float* sc = l_sc.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* pt_all = l_pt.get_multi_ptr<sycl::access::decorated::no>().get();
            float* al_all = l_al.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* bm = l_bm.get_multi_ptr<sycl::access::decorated::no>().get();
            uint16_t* ls = l_ls.get_multi_ptr<sycl::access::decorated::no>().get();
            int* n_s = l_n.get_multi_ptr<sycl::access::decorated::no>().get();

            int cnt[R];
            int top = -1;   // the largest selected cell of the 4 rows
#pragma unroll
            for (int r = 0; r < R; ++r) {
                cnt[r] = (qi0 + r < rows) ? sel_count[qi0 + r] : 0;
                for (int i = tid; i < cnt[r]; i += 64) top = sycl::max(top, (int) sel_ids[(size_t) (qi0 + r) * sel_cap + i]);
            }
            top = sycl::reduce_over_group(wg, top, sycl::maximum<int>());
            const size_t kv_row = (size_t) n_kv * D;
            const int col = tid >> 1, hf = tid & 1;   // softmax: this lane's column and half of the step's cells
            float m_c = -kFltMax, l_c = 0.0f;
            xe::f8v acc_o[2][8];
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int t = 0; t < 8; ++t) acc_o[p][t] = 0.0f;
            int buf = 0;

            for (int w0 = 0; w0 <= top; w0 += WC) {
                sycl::group_barrier(wg);   // the last window's list and bitmaps are read
                for (int i = tid; i < R * WW; i += 64) bm[i] = 0u;
                sycl::group_barrier(wg);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    for (int i = tid; i < cnt[r]; i += 64) {
                        const int o = sel_ids[(size_t) (qi0 + r) * sel_cap + i] - w0;
                        if (o >= 0 && o < WC) {
                            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                a(bm[r * WW + (o >> 5)]);
                            a.fetch_or(1u << (o & 31));
                        }
                    }
                sycl::group_barrier(wg);
                static_assert(WW == 64, "a lane a bitmap word");
                const uint32_t u = bm[0 * WW + tid] | bm[1 * WW + tid] | bm[2 * WW + tid] | bm[3 * WW + tid];
                int at = sycl::exclusive_scan_over_group(wg, (int) sycl::popcount(u), sycl::plus<int>());
                for (uint32_t x = u; x != 0u; x &= x - 1u) ls[at++] = uint16_t(tid * 32 + sycl::ctz(x));
                if (tid == 63) n_s[0] = at;
                sycl::group_barrier(wg);
                const int n_u = n_s[0];

                for (int u0 = 0; u0 < n_u; u0 += SS, buf ^= 1) {
                    uint16_t* pt = pt_all + buf * (NC * SS);
                    float* al = al_all + buf * NC;
                    {   // Q.K: this sub-group's 16 cells for the 4 rows
                        const int j = u0 + s * 16 + lane;
                        const int o = j < n_u ? int(ls[j]) : -1;
                        const uint16_t* kp = keys + (size_t) (w0 + (o < 0 ? 0 : o)) * kv_row + (size_t) kvh * D;
                        xe::f8v acc[R];
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 1
                        for (int k2 = 0; k2 < D / 32; ++k2) {   // two k steps a 2D load
                            const xe::i8v b0 = *reinterpret_cast<const xe::i8v*>(kp + k2 * 32);
                            const xe::i8v b1 = *reinterpret_cast<const xe::i8v*>(kp + k2 * 32 + 16);
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const int qr = sycl::min(qi0 + r, rows - 1);
#pragma unroll
                                for (int lv = 0; lv < 2; ++lv) {
                                    const uint16_t* base = q16 + (((size_t) qr * n_kv + kvh) * 2 + lv) * (G * D);
                                    xe::i2v co;
                                    co.x = k2 * 32;
                                    co.y = 0;
                                    xe::u16x16 a;
                                    __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, base, D * 2, G, D * 2, co, &a);
                                    acc[r] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.lo), b0, acc[r], xe::kFp16AB);
                                    acc[r] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<xe::s8v>(a.hi), b1, acc[r], xe::kFp16AB);
                                }
                            }
                        }
                        float* scr = sc + s * 16 + lane;
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const bool in = o >= 0 && ((bm[r * WW + (o >> 5)] >> (o & 31)) & 1u);
#pragma unroll
                            for (int hd = 0; hd < G; ++hd) scr[(r * G + hd) * SS] = in ? acc[r][hd] * scale : -kFltMax;
                        }
                    }
                    sycl::group_barrier(wg);
                    {   // softmax of column col over cells HC hf .. HC hf + HC - 1
                        float xs[HC];
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            const sycl::vec<float, 8> v = *reinterpret_cast<const sycl::vec<float, 8>*>(sc + col * SS + hf * HC + c);
#pragma unroll
                            for (int e = 0; e < 8; ++e) xs[c + e] = v[e];
                        }
                        float mx = -kFltMax;
#pragma unroll
                        for (int c = 0; c < HC; ++c) mx = sycl::fmax(mx, xs[c]);
                        mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                        const float m_new = sycl::fmax(m_c, mx);
                        const float a = (m_c > -kFltMax * 0.5f) ? sycl::exp(m_c - m_new) : 0.0f;
                        float sum = 0.0f;
#pragma unroll
                        for (int c = 0; c < HC; c += 8) {
                            sycl::vec<uint16_t, 8> pv;
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float x = xs[c + e];
                                const sycl::half ph = sycl::half(x > -kFltMax * 0.5f ? sycl::exp(x - m_new) : 0.0f);
                                pv[e] = sycl::bit_cast<uint16_t>(ph);
                                sum += float(ph);
                            }
                            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pt + col * SS + hf * HC + c) = pv;
                        }
                        const float other = sycl::permute_group_by_xor(sg, sum, 1);
                        sum = hf == 0 ? sum + other : other + sum;   // (first half) + (second half) in both lanes
                        l_c = l_c * a + sum;
                        m_c = m_new;
                        if (hf == 0) al[col] = a;
                    }
                    sycl::group_barrier(wg);
                    // P.V: this sub-group's 64 dimensions, both column pairs
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float a = al[p * 16 + lane];
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc_o[p][t] *= a;
                    }
#pragma unroll 1
                    for (int kc = 0; kc < SS / 16; ++kc) {
                        const int j = u0 + kc * 16 + lane;
                        const int o = j < n_u ? int(ls[j]) : 0;
                        const uint16_t* vp = vals + (size_t) (w0 + o) * kv_row + (size_t) kvh * D + s * 64;
                        xe::i8v b[2];
#pragma unroll
                        for (int p = 0; p < 2; ++p) b[p] = *reinterpret_cast<const xe::i8v*>(pt + (p * 16 + lane) * SS + kc * 16);
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const xe::s8v a = *reinterpret_cast<const xe::s8v*>(vp + t * 8);
#pragma unroll
                            for (int p = 0; p < 2; ++p)
                                acc_o[p][t] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a, b[p], acc_o[p][t], xe::kFp16AB);
                        }
                    }
                }
            }

            // the totals by column through local memory (the score buffer, free after this barrier)
            sycl::group_barrier(wg);
            if (hf == 0) sc[col] = l_c;
            sycl::group_barrier(wg);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int c = p * 16 + lane, r = c / G, hd = c % G;
                if (qi0 + r >= rows) continue;
                const float l = sc[c];
                const float inv = l > 0.0f ? 1.0f / l : 0.0f;
                float* o = out + ((size_t) (qi0 + r) * n_head + (size_t) kvh * G + hd) * D + s * 64;
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    *reinterpret_cast<sycl::vec<float, 8>*>(o + t * 8) =
                        sycl::vec<float, 8>(acc_o[p][t][0] * inv, acc_o[p][t][1] * inv, acc_o[p][t][2] * inv, acc_o[p][t][3] * inv,
                                            acc_o[p][t][4] * inv, acc_o[p][t][5] * inv, acc_o[p][t][6] * inv, acc_o[p][t][7] * inv);
            }
        });
    });
}

// order_key(): a score's bits as an unsigned key that orders as the floats do (NaN lowest)
inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

bool g_qsa_g8 = true;   // q4_qsa_attend_g8(): tests compare the two batch instances

}  // namespace

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    const long long pos_l = (long long) pos, turn_l = (long long) turn0;
    if (rows <= kIdxRawRing - idx_block) {
        // q4_idx_store_pool_small_kernel: pools completed blocks and writes the raw keys to the ring in one launch
        with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
            float* s_vec = lf;
            float* s_part = lf + 256;
            const Cu cu{it};
            const int t = cu.bx();
            const int d = cu.tx();
            const long long p0 = at ? at[0] : pos_l;
            const long long t0 = at ? at[1] : turn_l;
            const long long p = p0 + t;
            if (p % idx_block == idx_block - 1) {
                const long long b = p / idx_block;
                const long long turn_first = t0 + t - (idx_block - 1);
                const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
                pool_and_rope_block(it, idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim, idx_dim,
                                    idx_block, n_rot, theta_scale, sections, p, p0, turn_first, ax, eps, s_vec, s_part);
            }
            idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
        });
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        // q4_idx_pool_only_kernel: completed blocks, the ring untouched
        with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
            float* s_vec = lf;
            float* s_part = lf + 256;
            const Cu cu{it};
            const int t = cu.bx();
            const long long p = pos_l + t;
            if (p % idx_block != idx_block - 1) return;
            const long long b = p / idx_block;
            const long long turn_first = turn_l + t - (idx_block - 1);
            const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
            pool_and_rope_block(it, idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim, idx_dim,
                                idx_block, n_rot, theta_scale, sections, p, pos_l, turn_first, ax, eps, s_vec, s_part);
        });
        // q4_idx_save_tail_kernel: the last idx_block - 1 raw keys into the ring
        q(stream).parallel_for(grid(1, 1, 1, idx_dim), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const int d = (int) it.get_local_id(2);
            const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
            const int first = rows - keep;
            for (int t = first; t < rows; ++t) {
                const long long p = pos_l + t;
                idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
            }
        });
    }
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    const Q4IdxSeqs sq = seqs;
    with_local(stream, grid(rows, 1, 1, idx_dim), 256 + 8, 0, [=](const sycl::nd_item<3>& it, float* lf, int*) {
        float* s_vec = lf;
        float* s_part = lf + 256;
        const Cu cu{it};
        const int r = cu.bx();
        const int d = cu.tx();
        const long long p = at[2 * r];
        const long long trn = at[2 * r + 1];
        float* ring = pick(sq.raw_ring, r);
        // A sequence in step() has 1 row, or 2 consecutive rows (r-1 and r) with --batch-mtp.
        const bool prev_same = (r > 0 && pick(sq.raw_ring, r > 0 ? r - 1 : 0) == ring);
        const long long p0 = prev_same ? at[2 * (r - 1)] : p;
        const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;
        if (p % idx_block == idx_block - 1) {
            const long long b = p / idx_block;
            const long long turn_first = trn - (idx_block - 1);
            pool_and_rope_block(it, raw_cur, ring, w_k_norm, pick(sq.pool, r) + (size_t) b * idx_dim, idx_dim,
                                idx_block, n_rot, theta_scale, sections, p, p0, turn_first, nullptr, eps, s_vec, s_part);
        }
        ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
    });
}

namespace {
// q4_qsa_score_batch_force() (poly_tests/qsa_score_test.cpp): 1 or 0 whatever STRATA_SYCL_Q4_IDX_BATCH says and
// however many rows, -1 follows the switch.  Below 8 rows (a verify window) the 8-token kernel leaves lanes idle and
// is slower on an Arc B390 (2 rows over 8,192 blocks: 149 us against 47), so those keep a sub-group a block and token.
int g_idx_batch_force = -1;
bool idx_batch_on(int rows) {
    if (g_idx_batch_force >= 0) return g_idx_batch_force != 0;
    if (rows < 8) return false;
    static const bool on = [] { const char* e = std::getenv("STRATA_SYCL_Q4_IDX_BATCH"); return !(e && e[0] == '0'); }();
    return on;
}
}  // namespace
void q4_qsa_score_batch_force(int v) { g_idx_batch_force = v; }

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    const long long pos_l = (long long) pos;
    if (idx_dim == 128 && idx_heads == 4 && rows > 1 && idx_batch_on(rows)) {
        // A prompt's scores (Qwen4: 4 heads of 128): a sub-group a block and 8 tokens, the 32 dots of the 8 tokens' 4
        // heads summed at once by warp_sums<32>() (31 exchanges in place of 160).  Each lane's part of a dot is the
        // kernel below's expression, each dot's sum warp_sum()'s additions, a token's heads added in the same order
        // from 0: the same bits as a sub-group a block and token.  On an Arc B390 a 1,024-token batch scored 8,192
        // blocks in 20.9 ms instead of 23.7 (STRATA_SYCL_Q4_IDX_BATCH=0 takes the kernel below).  Keeping 2
        // tokens' queries in registers for 16 blocks instead (a tenth of the loads) took 27.1 ms.
        constexpr int TT = 8;
        q(stream).parallel_for(grid(groups(max_blocks, 8), groups(rows, TT), 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
            const Cu cu{it};
            const int warp = cu.tx() >> 5;
            const int lane = cu.tx() & 31;
            const int b = cu.bx() * 8 + warp;
            const int t0 = cu.by() * TT;
            if (b >= max_blocks) return;
            const float* k4 = idx_pool + (size_t) b * 128 + lane * 4;
            const float kx = k4[0], ky = k4[1], kz = k4[2], kw = k4[3];
            float v[TT * 4];
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
                const int t = sycl::min(t0 + tt, rows - 1);
                const float* qt = idx_q + (size_t) t * 4 * 128 + lane * 4;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float* q4 = qt + h * 128;
                    v[tt * 4 + h] = kx * q4[0] + ky * q4[1] + kz * q4[2] + kw * q4[3];
                }
            }
            int col;
            const float d = warp_sums<TT * 4>(v, lane, col);   // col == lane: token lane / 4, head lane % 4
            const float rl = d > 0.0f ? d : 0.0f;
            const int first = lane & ~3;
            const float r0 = shfl(rl, first), r1 = shfl(rl, first + 1), r2 = shfl(rl, first + 2), r3 = shfl(rl, first + 3);
            if ((lane & 3) != 0) return;
            const int t = t0 + (lane >> 2);
            if (t >= rows) return;
            const long long p = (at ? at[0] : pos_l) + t;
            const long long nv = (p + 1) / idx_block;
            float total = 0.0f;
            total += r0;
            total += r1;
            total += r2;
            total += r3;
            score[(size_t) t * score_stride + b] =
                b >= nv ? -std::numeric_limits<float>::infinity() : total * sycl::rsqrt(float(idx_dim));
        });
        return;
    }
    // q4_qsa_score_kernel: a sub-group a block, score = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b])
    q(stream).parallel_for(grid(groups(max_blocks, 8), rows, 1, 256), [=](sycl::nd_item<3> it) STRATA_SG32 {
        const Cu cu{it};
        const int warp = cu.tx() >> 5;
        const int lane = cu.tx() & 31;
        const int b = cu.bx() * 8 + warp;
        const int t = cu.by();
        if (b >= max_blocks) return;
        const long long p = (at ? at[0] : pos_l) + t;
        const long long nv = (p + 1) / idx_block;
        if (b >= nv) {
            if (lane == 0) score[(size_t) t * score_stride + b] = -std::numeric_limits<float>::infinity();
            return;
        }
        const float* kb = idx_pool + (size_t) b * idx_dim;
        const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
        const float inv_sqrt_d = sycl::rsqrt(float(idx_dim));
        float total = 0.0f;
        if (idx_dim == 128) {
            const float* k4 = kb + lane * 4;
            const float kx = k4[0], ky = k4[1], kz = k4[2], kw = k4[3];
            for (int h = 0; h < idx_heads; ++h) {
                const float* q4 = qt + h * 128 + lane * 4;
                float d = kx * q4[0] + ky * q4[1] + kz * q4[2] + kw * q4[3];
                d = warp_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        } else {
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = qt + (size_t) h * idx_dim;
                float d = 0.0f;
                for (int i = lane; i < idx_dim; i += WARP) d = sycl::fma(kb[i], qh[i], d);
                d = warp_sum(d);
                total += (d > 0.0f ? d : 0.0f);
            }
        }
        if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
    });
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    const long long pos_l = (long long) pos;
    // q4_qsa_topk_kernel: a 4-pass 8-bit radix top-k over the complete blocks [0, nv), the selected cells in ascending
    // order, then the tail cells.  Local ints: hist [256], s_a [256], s_b [256], s_digit, s_above.
    with_local(stream, grid(rows, 1, 1, 256), 0, 3 * 256 + 2, [=](const sycl::nd_item<3>& it, float*, int* li) {
        int* hist = li;
        int* s_a = li + 256;
        int* s_b = li + 512;
        int* s_digit = li + 768;
        int* s_above = li + 769;
        const Cu cu{it};
        const int qi = cu.bx();
        const int tid = cu.tx();
        const long long p = (at ? at[0] : pos_l) + qi;
        const int n_kv = (int) (p + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* out = sel_ids + (size_t) qi * sel_cap;

        if (nv <= top_blocks) {
            if (tid == 0) sel_count[qi] = n_kv;
            for (int j = tid; j < n_kv; j += 256) out[j] = j;
            return;
        }

        const float* sc = score + (size_t) qi * score_stride;
        const int per = (nv + 255) / 256;
        const int b0 = tid * per;
        const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

        uint32_t prefix = 0u;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            sync_block(it);
            const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
            for (int b = b0; b < b1; ++b) {
                const uint32_t k = order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        h(hist[(k >> shift) & 255u]);
                    h.fetch_add(1);
                }
            }
            sync_block(it);
            if (tid == 0) {
                int cum = above, d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= top_blocks) break;
                    cum += hist[d];
                }
                *s_digit = d;
                *s_above = cum;
            }
            sync_block(it);
            prefix |= (uint32_t) *s_digit << shift;
            above = *s_above;
            sync_block(it);
        }

        const uint32_t thr = prefix;
        const int eq_budget = top_blocks - above;
        int gt = 0, eq = 0;
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if (k > thr) ++gt;
            else if (k == thr) ++eq;
        }
        s_a[tid] = gt;
        s_b[tid] = eq;
        sync_block(it);
        if (tid == 0) {
            int ag = 0, ae = 0;
            for (int i = 0; i < 256; ++i) {
                const int g = s_a[i], e = s_b[i];
                s_a[i] = ag;
                s_b[i] = ae;
                ag += g;
                ae += e;
            }
        }
        sync_block(it);
        int my_eq = eq_budget - s_b[tid];
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel_blocks = gt + my_eq;
        sync_block(it);
        s_a[tid] = sel_blocks;
        sync_block(it);
        if (tid == 0) {
            int a = 0;
            for (int i = 0; i < 256; ++i) {
                const int c = s_a[i];
                s_a[i] = a;
                a += c;
            }
        }
        sync_block(it);
        int wpos = s_a[tid] * idx_block;
        int eq_left = my_eq;
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            } else if (k == thr && eq_left > 0) {
                --eq_left;
                for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
            }
        }
        if (tid < n_tail) out[top_blocks * idx_block + tid] = nv * idx_block + tid;
        if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
    });
}

void q4_qsa_attend_g8(bool on) { g_qsa_g8 = on; }
// For poly_tests/pattn_test.cpp (declared there): 1 or 0 takes attend_prompt_tile() or not whatever the environment
// says; -1 follows STRATA_SYCL_Q4_PATTN again
void q4_sycl_pattn_force(int v) { g_pattn_force = v; }
// For poly_tests/pattn_test.cpp: 1 or 0 turns attend_batch's value read-ahead on or off; -1 follows the environment
void q4_attn_vahead_force(int v) { g_vahead_force = v; }

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        if (is_q8) {
            if (G <= 8)
                attend_split<true, 8>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, part_acc,
                                      part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
            else
                attend_split<true, 16>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, part_acc,
                                       part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
        } else {
            if (G <= 8)
                attend_split<false, 8>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, part_acc,
                                       part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
            else
                attend_split<false, 16>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, part_acc,
                                        part_m, part_l, n_chunks, dim, n_head, n_kv, rows, scale, ring);
        }
        attend_merge(stream, part_acc, part_m, part_l, out, n_chunks, dim, n_head, rows);
    } else {
        if (!is_q8 && G == 8 && dim == 256 && ring == 0 && pattn_on()) {
            attend_prompt_tile(stream, q, keys, vals, sel_ids, sel_cap, sel_count, out, n_head, n_kv, rows, scale);
            return;
        }
        if (G == 8 && g_qsa_g8) {
            if (is_q8)
                attend_batch<true, 8, true>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                            dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<false, 8, true>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                             dim, n_head, n_kv, rows, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                attend_batch<true, 8, false>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                             dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<true, 16, false>(stream, q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count, out,
                                              dim, n_head, n_kv, rows, scale, ring);
        } else {
            if (G <= 8)
                attend_batch<false, 8, false>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                              dim, n_head, n_kv, rows, scale, ring);
            else
                attend_batch<false, 16, false>(stream, q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count, out,
                                               dim, n_head, n_kv, rows, scale, ring);
        }
    }
}

}  // namespace strata::poly
