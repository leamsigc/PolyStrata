// engine/sycl/src/poly/blas.cpp - the F32 products of a prompt batch (gemm_f32) on oneMKL, and
// bf16_to_f32 for the BF16 matrices it takes as floats.  The handle blas_create() gives is the stream itself.
#include "dev.hpp"
#include "xe.hpp"

#include "strata/poly/kernels.hpp"

#include <oneapi/mkl/blas.hpp>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {

// y[t * n_out + o] = sum_i w[o * n_in + i] * x[(t * (n_out / rows_per_x) + o / rows_per_x) * n_in + i]: for each group
// of rows_per_x outputs one product, column-major: Y_g (per x rows) = W_g^T (per x n_in) * X_g (n_in x rows)
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    if (rows <= 0) return;
    void* stream = blas == reinterpret_cast<void*>(uintptr_t(1)) ? nullptr : blas;
    sycl::queue& qq = strata::sycl_dev::q(stream).q;
    const int per = rows_per_x > 0 ? rows_per_x : n_out, groups = n_out / per;
    using oneapi::mkl::transpose;
    try {
        for (int g = 0; g < groups; ++g) {
            oneapi::mkl::blas::column_major::gemm(qq, transpose::trans, transpose::nontrans, per, rows, n_in, 1.0f,
                                                                  w + size_t(g) * per * n_in, n_in, x + size_t(g) * n_in,
                                                                  int64_t(groups) * n_in, 0.0f, y + size_t(g) * per, n_out);
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("gemm_f32 (oneMKL): ") + e.what());
    }
}

namespace {

// S = Q K^T and the softmax without S in memory, for attend_batch_mkl's blocks of head dim 256: P exactly as oneMKL's
// S and the softmax kernel below give it.  Q is the dpas's A (8 rows x 16 d, a 2D load), K^T its B (lane = key, a
// transposed 2D load); the dpas adds d 16 at a time in order, as oneMKL's product does here (tools/probe/attn_fused.cpp
// and stats_tune.cpp: bit for bit at 512 to 32K keys).  Two kernels: fused_stats, one launch for all the call's blocks
// (a block alone has too few rows to fill the card), works out each row's max and 1 / sum in the softmax kernel's
// order; fused_p, a block's keys split among many sub-groups, writes P from them.
constexpr int kFusedChunk = 256;  // fused_p's keys a sub-group
constexpr int kFusedDim = 256;
constexpr int kFusedWG = 8;     // sub-groups a work-group: neighbouring tiles share K in one Xe core's cache

// attend_batch_mkl's blocks, as its loop makes them; host and card walk them alike
struct Blocks {
    int64_t pos, rows, n_head, fused_min;
    size_t score_floats;
    int kv_heads, group;
    bool fits(int64_t tb, int64_t keys) const { return size_t(n_head) * size_t(tb) * size_t(keys) * 3 / 2 + 64 <= score_floats; }
    int64_t tb_at(int64_t b0) const {
        int64_t tb = rows - b0;
        while (tb > 1 && !fits(tb, pos + b0 + tb)) tb = (tb + 1) / 2;
        return tb;
    }
    int64_t tiles(int64_t tb) const { return int64_t(kv_heads) * ((int64_t(group) * tb + 15) / 16); }
};

// each long block's rows' max and 1 / sum, at mi[2 * (n_head * b0 + r)]; qh holds a block's queries at n_head * b0 * dim.
// Q is the dpas's A (8 rows x 16 d), K^T its B (lane = key), 16 rows a sub-group (two of 8, of one kv group).  A row's
// 32 partial sums are the softmax kernel's lanes': lane l adds chain l on even 16-key tiles and chain l + 16 on odd
// ones, each in key order; then warp_sum's butterfly, 16 within the lane, 8, 4, 2, 1 across.  (Q as B with lane = row
// kept all 32 sums in a lane and spilled: 41.9 ms at 31744 of context, this 24.2; tools/probe/stats_tune.cpp.)
sycl::event fused_stats(sycl::queue& q, const Blocks bl, const sycl::half* qh, const sycl::half* K, int64_t ld_kv, float* mi,
                        int64_t total16) {
    constexpr int dim = kFusedDim;
    auto body = [=](sycl::nd_item<1> it) {
        using namespace xe;
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int64_t gs = int64_t(it.get_global_id(0)) / 16;
        if (gs >= total16) return;
        int64_t b0 = 0, sg0 = 0, tb = 0, per_g = 0;
        for (;;) {
            tb = bl.tb_at(b0);
            if (bl.pos + b0 + tb >= bl.fused_min) {
                per_g = (int64_t(bl.group) * tb + 15) / 16;
                const int64_t n = bl.kv_heads * per_g;
                if (gs < sg0 + n) break;
                sg0 += n;
            }
            b0 += tb;
        }
        const int64_t keys = bl.pos + b0 + tb, first = bl.pos + b0, gr = int64_t(bl.group) * tb, nrows = gr * bl.kv_heads;
        const int64_t j = gs - sg0;
        const int g = int(j / per_g);
        const int64_t in_g = (j % per_g) * 16, r0 = int64_t(g) * gr + in_g;
        const bool two = in_g + 8 < gr;
        const sycl::half* Kg = K + size_t(g) * dim;
        const sycl::half* qb = qh + size_t(bl.n_head) * b0 * dim;
        int nk[2][8], kmax = 0, kmin = 1 << 30;   // keys below kmin are every row's
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t row = sycl::min(r0 + 8 * h + r, nrows - 1);
                nk[h][r] = int(first + row % tb + 1);
                if (h == 0 || two) kmax = sycl::max(kmax, nk[h][r]), kmin = sycl::min(kmin, nk[h][r]);
            }
        const int kfull = kmin / 32 * 32;   // whole 32-key rounds with no key past a row's
        u16x16 a[2][dim / 32];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int d = 0; d < dim; d += 32) {
                i2v ca;
                ca.x = d;
                ca.y = int(r0 + 8 * h);
                __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, qb, dim * 2, int(nrows), dim * 2, ca, &a[h][d / 32]);
            }
        auto tile = [&](int k0, f8v* s) {   // S[row 8 h + r][k0 + lane] in s[h][r]
            s[0] = 0.0f;
            s[1] = 0.0f;
#pragma unroll
            for (int d = 0; d < dim; d += 32) {
                i8v b0v, b1v;
                i2v cb;
                cb.x = d / 2;
                cb.y = int(k0);
                __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, Kg, int(ld_kv * 2), int(keys), int(ld_kv * 2), cb, &b0v);
                cb.x = d / 2 + 8;
                __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, Kg, int(ld_kv * 2), int(keys), int(ld_kv * 2), cb, &b1v);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    s[h] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<s8v>(a[h][d / 32].lo), b0v, s[h], kFp16AB);
                    s[h] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<s8v>(a[h][d / 32].hi), b1v, s[h], kFp16AB);
                }
            }
        };
        float m[2][8];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 8; ++r) m[h][r] = -std::numeric_limits<float>::infinity();
        for (int k0 = 0; k0 < kfull; k0 += 16) {
            f8v s[2];
            tile(k0, s);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int r = 0; r < 8; ++r) m[h][r] = sycl::fmax(m[h][r], s[h][r]);
        }
        for (int k0 = kfull; k0 < kmax; k0 += 16) {
            f8v s[2];
            tile(k0, s);
            const int k = k0 + lane;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (k < nk[h][r]) m[h][r] = sycl::fmax(m[h][r], s[h][r]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 8; ++r) m[h][r] = sycl::reduce_over_group(sg, m[h][r], sycl::maximum<float>());
        float plo[2][8], phi[2][8];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 8; ++r) plo[h][r] = phi[h][r] = 0.0f;
        for (int k0 = 0; k0 < kfull; k0 += 32) {   // a 32-key round: chains lane, then lane + 16
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                f8v s[2];
                tile(k0 + 16 * half_, s);
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float e = sycl::exp(s[h][r] - m[h][r]);
                        if (half_ == 0) plo[h][r] += e;
                        else phi[h][r] += e;
                    }
            }
        }
        for (int k0 = kfull; k0 < kmax; k0 += 32) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int kk = k0 + 16 * half_;
                if (kk >= kmax) break;
                f8v s[2];
                tile(kk, s);
                const int k = kk + lane;
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        if (k < nk[h][r]) {
                            const float e = sycl::exp(s[h][r] - m[h][r]);
                            if (half_ == 0) plo[h][r] += e;
                            else phi[h][r] += e;
                        }
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float x = plo[h][r] + phi[h][r];   // o = 16: p[j] + p[j + 16]
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {   // p[j] + p[j + o], j < o
                    const float y = sycl::permute_group_by_xor(sg, x, o);
                    x = lane < o ? x + y : x;
                }
                const float sum = sycl::group_broadcast(sg, x, 0);
                const int64_t row = r0 + 8 * h + r;
                if ((h == 0 || two) && lane == 0) {
                    float* o = mi + 2 * size_t(bl.n_head * b0 + row);
                    o[0] = m[h][r];
                    o[1] = 1.0f / sum;
                }
            }
    };
    return q.parallel_for(sycl::nd_range<1>(size_t((total16 + kFusedWG - 1) / kFusedWG) * kFusedWG * 16, kFusedWG * 16),
                          strata::sycl_dev::grf256_sg16<sycl::nd_item<1>>(body));
}

// a block's P ([head][t][keys]) the other way round, so that a store writes a row's consecutive keys: Q is the dpas's
// A (8 rows x 16 d), K^T its B (lane = key, a transposed 2D load), as dense_dpas in mmvq.cpp (the same products, so
// the same bits as fused_stats' S).  A sub-group takes 16 rows (two of 8, of one kv group: a group's rows are a
// multiple of 8) and kFusedChunk keys, the rows' queries in registers.
sycl::event fused_p(sycl::queue& q, const sycl::half* qh, const sycl::half* K, int64_t ld_kv, int group, int kv_heads,
                    const float* mi, sycl::half* P, int64_t tb, int64_t keys, int64_t first) {
    const int64_t gr = int64_t(group) * tb, per_g = (gr + 15) / 16, nrows = gr * kv_heads;
    const int64_t chunks = (keys + kFusedChunk - 1) / kFusedChunk;
    auto body = [=](sycl::nd_item<1> it) {
        using namespace xe;
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int64_t gs = int64_t(it.get_global_id(0)) / 16, tiles = kv_heads * per_g;
        if (gs >= tiles * chunks) return;   // whole sub-groups
        const int64_t k1 = (gs / tiles) * kFusedChunk, j = gs % tiles;   // neighbours: the same keys, the next rows
        const int g = int(j / per_g);
        const int64_t in_g = (j % per_g) * 16, r0 = int64_t(g) * gr + in_g;
        const bool two = in_g + 8 < gr;   // the second 8 rows are the group's
        const sycl::half* Kg = K + size_t(g) * kFusedDim;
        const int64_t kend = sycl::min(k1 + int64_t(kFusedChunk), keys);
        // row 8 h + r's max, 1 / sum and keys in lane 8 h + r, each taken from its lane where used: 3 registers, not 48
        // (they spilled 1984 bytes; tools/probe/attn_k.cpp at 32K's blocks: 82.8 -> 76.5 ms, the same bits)
        const int64_t rowl = sycl::min(r0 + lane, nrows - 1);
        const float ml = mi[2 * size_t(rowl)], il = mi[2 * size_t(rowl) + 1];
        const int nkl = int(first + rowl % tb + 1);
        const int kmax = sycl::reduce_over_group(sg, nkl, sycl::maximum<int>());
        const int kmin = sycl::reduce_over_group(sg, lane < 8 || two ? nkl : (1 << 30), sycl::minimum<int>());
        auto M = [&](int h, int r) { return sycl::select_from_group(sg, ml, 8 * h + r); };
        auto INV = [&](int h, int r) { return sycl::select_from_group(sg, il, 8 * h + r); };
        auto NK = [&](int h, int r) { return sycl::select_from_group(sg, nkl, 8 * h + r); };
        u16x16 a[2][kFusedDim / 32];
        if (k1 < kmax) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int d = 0; d < kFusedDim; d += 32) {
                    i2v ca;
                    ca.x = d;
                    ca.y = int(r0 + 8 * h);
                    __spirv_Subgroup2DBlockLoadINTEL(2, 16, 8, 2, qh, kFusedDim * 2, int(nrows), kFusedDim * 2, ca, &a[h][d / 32]);
                }
        }
        for (int64_t k0 = k1; k0 < kend; k0 += 16) {
            f8v s[2] = {0.0f, 0.0f};
            if (k0 < kmax) {
#pragma unroll
                for (int d = 0; d < kFusedDim; d += 32) {
                    i8v b0, b1;
                    i2v cb;
                    cb.x = d / 2;
                    cb.y = int(k0);
                    __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, Kg, int(ld_kv * 2), int(keys), int(ld_kv * 2), cb, &b0);
                    cb.x = d / 2 + 8;
                    __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 16, 1, Kg, int(ld_kv * 2), int(keys), int(ld_kv * 2), cb, &b1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        s[h] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<s8v>(a[h][d / 32].lo), b0, s[h], kFp16AB);
                        s[h] = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, sycl::bit_cast<s8v>(a[h][d / 32].hi), b1, s[h], kFp16AB);
                    }
                }
            }
            const int k = int(k0) + lane;
            if (k >= keys) continue;
            if (k0 + 16 <= kmin) {   // every row has all 16 keys
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (h == 1 && !two) break;
#pragma unroll
                    for (int r = 0; r < 8; ++r) P[size_t(r0 + 8 * h + r) * keys + k] = sycl::half(sycl::exp(s[h][r] - M(h, r)) * INV(h, r));
                }
                continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h == 1 && !two) break;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    P[size_t(r0 + 8 * h + r) * keys + k] =
                        sycl::half(k < NK(h, r) ? sycl::exp(s[h][r] - M(h, r)) * INV(h, r) : 0.0f);
            }
        }
    };
    const int64_t n_sg = kv_heads * per_g * chunks;
    return q.parallel_for(sycl::nd_range<1>(size_t((n_sg + kFusedWG - 1) / kFusedWG) * kFusedWG * 16, kFusedWG * 16),
                          strata::sycl_dev::grf256_sg16<sycl::nd_item<1>>(body));
}

}  // namespace

// attend_batch() for fp16 caches, causal over the whole conversation (no window, ring, sinks or bias): oneMKL's
// products on the XMX engines, as the CUDA build's cuBLAS path.  The queries times scale go to halves in `work`; for
// a block of the call's tokens, a head's scores S = Q K^T (floats) and the softmax's weights P (halves, nothing for a
// key past the token's own row) lie in `score`, and O = P V goes to out.  A block takes the keys up to its last token.
// Returns false, having done nothing, where score cannot hold a block of one token.
bool attend_batch_mkl(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos, int rows, float* score,
                      size_t score_floats, float* work, float* out, int dim, int n_head, int kv_heads, float scale,
                      void* stream) {
    static const bool on = [] {   // STRATA_SYCL_ATTN_MKL=0: attend()'s kernel for a prompt batch too
        const char* v = std::getenv("STRATA_SYCL_ATTN_MKL");
        return !(v && v[0] == '0');
    }();
    if (!on || !score || !work || rows <= 0 || n_head % kv_heads) return false;
    const int64_t most_keys = pos + rows;
    const auto fits = [&](int64_t tb, int64_t keys) { return size_t(n_head) * size_t(tb) * size_t(keys) * 3 / 2 + 64 <= score_floats; };
    if (!fits(1, most_keys)) return false;
    strata::sycl_dev::Q qq = strata::sycl_dev::q(stream);
    sycl::queue& sq = qq.q;
    auto* qh = reinterpret_cast<sycl::half*>(work);
    const size_t nq = size_t(rows) * n_head * dim;
    const int group = n_head / kv_heads;
    float* ob = work + (nq + 1) / 2 + 16;   // the heads' outputs: work holds rows * n_head * (dim + dim / 2 + 3) + 1 floats
    const auto* kh = reinterpret_cast<const sycl::half*>(kc);
    const auto* vh = reinterpret_cast<const sycl::half*>(vc);
    const int64_t ld_kv = int64_t(kv_heads) * dim, ld_q = int64_t(n_head) * dim;
    using oneapi::mkl::transpose;
    namespace blas = oneapi::mkl::blas::column_major;
    // S and the softmax by the fused kernels above (the same P, no S in memory); STRATA_SYCL_ATTN_FUSED=0 takes oneMKL's
    // S and the softmax kernel instead.  Serve on the B390, TTFT with =0 -> default: a 4096-token prompt 2668 -> 2598
    // ms, 32768 tokens 46.4 -> 37.5 s; 512 tokens the same.  The 2D loads want the cache 64-byte aligned.
    static const int64_t fused_min = [] {
        const char* v = std::getenv("STRATA_SYCL_ATTN_FUSED");
        return v && v[0] == '0' ? std::numeric_limits<int64_t>::max() : int64_t(0);
    }();
    const bool fused_ok = dim == kFusedDim && int64_t(rows) * n_head >= 16 && reinterpret_cast<uintptr_t>(kh) % 64 == 0 && (ld_kv * 2) % 16 == 0 &&
                          ld_kv * 2 < (int64_t(1) << 24) && most_keys < (int64_t(1) << 24);
    // the block's queries times scale as halves, a head's tokens side by side: [head][token][dim], at qh + at
    const auto to_halves = [&](int64_t b0, int64_t tb, sycl::half* at) {
        const int64_t dd = dim, tbb = tb, ldq = ld_q;
        const float* qb = q + b0 * ld_q;
        qq.parallel_for(sycl::range<1>(size_t(n_head) * tb * dim), [=](sycl::id<1> id) {
            const int64_t i = int64_t(id[0]), h = i / (tbb * dd), t = (i / dd) % tbb, j = i % dd;
            at[i] = sycl::half(qb[t * ldq + h * dd + j] * scale);
        });
    };
    const Blocks bl{pos, rows, n_head, fused_ok ? fused_min : std::numeric_limits<int64_t>::max(), score_floats, kv_heads, group};
    float* mi = ob + nq;   // the long blocks' rows' max and 1 / sum: 2 rows * n_head floats past the outputs
    try {
        // the long blocks (the last ones: a block ends past the one before) take their queries all at once, each at
        // n_head * b0 * dim, and their rows' max and sum in one launch
        int64_t fused_sg = 0;
        for (int64_t b0 = 0; b0 < rows;) {
            const int64_t tb = bl.tb_at(b0);
            if (pos + b0 + tb >= bl.fused_min) {
                to_halves(b0, tb, qh + size_t(n_head) * b0 * dim);
                fused_sg += bl.tiles(tb);
            }
            b0 += tb;
        }
        if (fused_sg) {
            fused_stats(sq, bl, qh, kh, ld_kv, mi, fused_sg);
        }
        for (int64_t b0 = 0; b0 < rows;) {
            int64_t tb = rows - b0;
            while (tb > 1 && !fits(tb, pos + b0 + tb)) tb = (tb + 1) / 2;
            const int64_t keys = pos + b0 + tb;
            float* S = score;
            auto* P = reinterpret_cast<sycl::half*>(score + size_t(n_head) * tb * keys);
            const bool fused = keys >= bl.fused_min;
            if (!fused) to_halves(b0, tb, qh);
            if (fused) {
                fused_p(sq, qh + size_t(n_head) * b0 * dim, kh, ld_kv, group, kv_heads, mi + 2 * size_t(n_head) * b0,
                                        P, tb, keys, pos + b0);
            } else {
            // S (keys x tb, column-major: a token's scores side by side) for the group's heads in one product:
            // K_g (dim x keys)^T * [Q_h0 | Q_h1 | ...] (dim x group * tb).  (oneMKL's host time a call is more than a
            // head's product takes; its batched calls take more still.)
            for (int g = 0; g < kv_heads; ++g) {
                blas::gemm(sq, transpose::trans, transpose::nontrans, keys, int64_t(group) * tb, dim, 1.0f,
                                           kh + int64_t(g) * dim, ld_kv, qh + size_t(g) * group * tb * dim, dim, 0.0f,
                                           S + size_t(g) * group * tb * keys, keys);
            }
            // a sub-group a head and token: the softmax over the keys up to the token's row, the rest nothing
            const int64_t nrow = int64_t(n_head) * tb;
            const int64_t first = pos + b0;
            qq.parallel_for(sycl::nd_range<1>(size_t((nrow + 7) / 8) * 256, 256), [=](sycl::nd_item<1> it) STRATA_SG32 {
                const int64_t r = int64_t(it.get_global_id(0)) / 32;
                const int lane = int(it.get_local_id(0)) % 32;
                if (r >= nrow) return;   // whole sub-groups
                const int64_t t = r % tb, n_keys = first + t + 1;
                const float* sr = S + size_t(r) * keys;
                sycl::half* pr = P + size_t(r) * keys;
                float m = -std::numeric_limits<float>::infinity();
                for (int64_t k = lane; k < n_keys; k += 32) m = sycl::fmax(m, sr[k]);
                m = strata::sycl_dev::warp_max(m);
                float l = 0.0f;
                for (int64_t k = lane; k < n_keys; k += 32) l += sycl::exp(sr[k] - m);
                const float inv = 1.0f / strata::sycl_dev::warp_sum(l);
                for (int64_t k = lane; k < keys; k += 32) pr[k] = sycl::half(k < n_keys ? sycl::exp(sr[k] - m) * inv : 0.0f);
            });
            }
            // O for the group's heads in one product, V_g (dim x keys) * [P_h0 | P_h1 | ...] (keys x group * tb), a head
            // after the other in `work` past the queries, then into the tokens' rows of out
            for (int g = 0; g < kv_heads; ++g) {
                blas::gemm(sq, transpose::nontrans, transpose::nontrans, dim, int64_t(group) * tb, keys, 1.0f,
                                           vh + int64_t(g) * dim, ld_kv, P + size_t(g) * group * tb * keys, keys, 0.0f,
                                           ob + size_t(g) * group * dim * tb, dim);
            }
            {
                float* o = out + b0 * ld_q;
                const int64_t dd = dim, tbb = tb, ldq = ld_q;
                qq.parallel_for(sycl::range<1>(size_t(n_head) * tb * dim), [=](sycl::id<1> id) {
                    const int64_t i = int64_t(id[0]), h = i / (tbb * dd), t = (i / dd) % tbb, j = i % dd;
                    o[t * ldq + h * dd + j] = ob[i];
                });
            }
            b0 += tb;
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("attend_batch (oneMKL): ") + e.what());
    }
    return true;
}

void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    if (!n) return;
    strata::sycl_dev::q(stream).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { out[i] = strata::sycl_dev::bf16_to_float(w[i]); });
}

// n IEEE FP16 values as floats (an FP16 rollback snapshot's restore; exact)
void f16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    if (!n) return;
    strata::sycl_dev::q(stream).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        out[i] = float(sycl::bit_cast<sycl::half>(w[i]));
    });
}

}  // namespace strata::poly
