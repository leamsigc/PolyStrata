// src/poly/fattn.cu - see the header.  The kernel is fattn_mma.cuh's, launched here in place of llama.cpp's
// launch_fattn(): one CUDA block a tile of 64 query rows (8 tokens x 8 heads, or 4 x 16), attending to a whole
// block of keys. The stream-k fixup is never needed; each tile leaves its softmax max and sum behind
// (fattn_mma.cuh, change 2).  A build without llama.cpp (STRATA_POLY_OWN) has the same kernel cut down to this
// launch, from fattn_mma_d256.cuh.  Both builds compile this file with --use_fast_math, as llama.cpp's kernels are.
#include "fattn.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#if !defined(GGML_USE_HIP)
#include "strata/kernels/pdl.hpp"
#include <cuda_fp8.h>
#endif

#if !defined(GGML_USE_HIP) && !defined(STRATA_POLY_OWN)
#include "fattn_mma.cuh"
#elif !defined(GGML_USE_HIP)   // STRATA_POLY_OWN: no llama.cpp headers; the decode kernels below are this project's own
#include "fattn_mma_d256.cuh"
#define WARP_SIZE 32
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {

#if !defined(GGML_USE_HIP)
namespace {

constexpr int kD = 256, kCols = 64;

struct Setup {
    bool ok = false;
    int nwarps = 0, nbatch_fa = 0;
    size_t smem = 0;
};

int grid(long long n, int per) { return (int) ((n + per - 1) / per); }

#if !defined(STRATA_POLY_OWN)
// The launch's shape and shared memory as ggml_cuda_flash_attn_ext_mma_f16_case() works them out, for the
// current card.  Ampere or later: on Turing the kernel has no 64-column tile.
template <int Group>
Setup make_setup(int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    constexpr int kCols1 = kCols / Group, kCols2 = Group;
    const auto kKernel = flash_attn_ext_f16<kD, kD, kCols1, kCols2, false, false, false>;
    Setup r;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc)) return r;
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(kD, kD, kCols, cc);
    const int nbatch_K2 = ggml_cuda_fattn_mma_get_nbatch_K2(kD, kD, kCols, cc);
    const int nbatch_V2 = ggml_cuda_fattn_mma_get_nbatch_V2(kD, kD, kCols, cc);
    const int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(kD, kD, kCols, cc);
    const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(kD, kD, kCols, cc);
    const int nstages = ggml_cuda_fattn_mma_get_nstages(kD, kD, kCols1, kCols2, cc);
    r.nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(kD, kD, kCols, cc);
    r.nwarps = nthreads / WARP_SIZE;
    const int cols_per_warp = std::min(kCols, get_cols_per_warp(cc));
    // the tile's max and sum reach dst_meta only with one warp a query column (np == 1, fattn_mma.cuh change 2);
    // with more, the blocks of keys could not be merged
    if (r.nwarps * cols_per_warp != kCols) return r;
    const int stride_K = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_K2, cc);
    const int stride_V = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_V2, cc);
    const size_t kv1 = size_t(r.nbatch_fa) * std::max(stride_K, stride_V) * sizeof(half2);
    const size_t kv2 = size_t(r.nbatch_fa) * (stride_K + stride_V) * sizeof(half2);
    const size_t q = size_t(kCols) * (kD / 2 + 4) * sizeof(half2);
    const size_t mask = size_t(kCols1) * (r.nbatch_fa / 2 + 4) * sizeof(half2);
    const size_t combine = size_t(r.nwarps) * cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t kv = nstages <= 1 ? kv1 : kv2;
    r.smem = std::max(combine, q_in_reg ? std::max(q, kv + mask) : q + kv + mask);
    r.ok = cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) r.smem) == cudaSuccess;
    cudaGetLastError();
    return r;
}
#else
using fattn_d256::flash_attn_ext_f16;
using fattn_d256::init_fastdiv_values;

// fattn_mma_d256.cuh's launch, the same on every card it has an Ampere or later image for
template <int Group>
Setup make_setup(int) {
    const auto kKernel = flash_attn_ext_f16<kD, kD, kCols / Group, Group, false, false, false>;
    Setup r;
    if (!fattn_d256::runs_here(kKernel)) return r;
    r.nwarps = fattn_d256::kWarps;
    r.nbatch_fa = fattn_d256::kBatchFa;
    r.smem = fattn_d256::smem_bytes<kCols / Group>();
    r.ok = cudaFuncSetAttribute(kKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) r.smem) == cudaSuccess;
    cudaGetLastError();
    return r;
}
#endif   // !STRATA_POLY_OWN

// Each card's own, worked out the first time it asks: a layer split may put cards of different generations in one
// process, and cudaFuncSetAttribute() holds for the current card only.
template <int Group>
const Setup& setup() {
    static std::mutex mu;
    static Setup s[16];   // GGML_CUDA_MAX_DEVICES
    static bool done[16] = {};
    int d = 0;
    cudaGetDevice(&d);
    std::lock_guard<std::mutex> lock(mu);
    if (!done[d]) {
        s[d] = make_setup<Group>(d);
        done[d] = true;
    }
    return s[d];
}

// The scratch for a batch of n tokens: a block's results and their max and sum, the merged max and sum, the
// causal block's steps, then K and V side by side, each piece 16-byte aligned (offsets in floats).  rows: the keys
// a block takes, a whole number of steps and at most a grid's 65535 rows (dequant_kernel); 0 when the scratch
// cannot hold a block of n + nbatch_fa rows.
struct Layout {
    size_t part = 0, pmeta = 0, ameta = 0, kv_max = 0, kv = 0;
    long long rows = 0;
};

template <int Group>
Layout layout(int n, int dim, int n_head, int kv_heads, int nbatch_fa, size_t scratch_floats) {
    Layout L;
    const size_t heads = size_t(n) * n_head;
    size_t at = 0;
    auto take = [&](size_t floats) {
        const size_t p = at;
        at += (floats + 3) & ~size_t(3);
        return p;
    };
    L.part = take(heads * dim);
    L.pmeta = take(2 * heads);
    L.ameta = take(2 * heads);
    L.kv_max = take((size_t) grid(n, kCols / Group));
    L.kv = at;
    if (at >= scratch_floats) return L;
    // a row of K and one of V take kv_heads * dim floats together
    const size_t width = size_t(kv_heads) * dim;
    const long long rows =
        std::min<long long>((long long) ((scratch_floats - at) / width), 65535) / nbatch_fa * nbatch_fa;
    if (rows >= (long long) n + nbatch_fa) L.rows = rows;
    return L;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("fattn: ") + what + ": " + cudaGetErrorString(e));
}

// rows [row, row + valid) of a q8_0 cache (or an fp16 one, f16) as fp16, and zeros on to `blockIdx.y`'s last row:
// the kernel reads whole steps of keys, and the causal mask removes the zero rows' weights, but a NaN would get
// through it
__global__ void dequant_kernel(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                               const half* __restrict__ f16, half* __restrict__ out, int width, long long row,
                               int valid, size_t rs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int r = blockIdx.y;
    half x = __float2half(0.0f);
    if (r < valid) {
        const size_t at = size_t(row + r) * rs;   // rs: a row's values in the cache (Kvq8::rs), a multiple of 32
        x = f16 ? f16[at + i]
                : __float2half((float) codes[at + i] * __half2float(__ushort_as_half(scales[at / 32 + i / 32])));
    }
    out[size_t(r) * width + i] = x;
}

// rows [row, row + valid) of a native unrotated NVFP4-G16 cache as exact IEEE FP16, and zeros on to `blockIdx.y`'s
// last row. One thread per 16-element sub-block; every finite E2M1 * UE4M3 product has 0.0 rounding error in FP16.
__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ src, half* __restrict__ out, int kv_heads, int dim,
                                     long long row, int valid) {
    const int subs_per_head = dim >> 4;
    const int total_subs = kv_heads * subs_per_head;
    const int sub_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sub_idx >= total_subs) return;
    const int r = blockIdx.y;
    const int kvh = sub_idx / subs_per_head;
    const int sb = sub_idx % subs_per_head;
    half* dst = out + ((size_t) r * (size_t) kv_heads + (size_t) kvh) * (size_t) dim + (size_t) sb * 16;
    if (r < valid) {
        const size_t packed = (size_t) (dim >> 1);
        const size_t head_bytes = packed + (size_t) subs_per_head;
        const uint8_t* base = src + ((size_t) (row + r) * (size_t) kv_heads + (size_t) kvh) * head_bytes;
        const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed + sb));
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base + sb * 8));
        half2* dst2 = reinterpret_cast<half2*>(dst);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v0 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k)) & 0xFu) * sf;
            const float v1 = kv_nvfp4_e2m1_to_f32((raw.x >> (8 * k + 4)) & 0xFu) * sf;
            dst2[k] = __floats2half2_rn(v0, v1);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v0 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k)) & 0xFu) * sf;
            const float v1 = kv_nvfp4_e2m1_to_f32((raw.y >> (8 * k + 4)) & 0xFu) * sf;
            dst2[4 + k] = __floats2half2_rn(v0, v1);
        }
    } else {
        reinterpret_cast<uint4*>(dst)[0] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(dst)[1] = make_uint4(0, 0, 0, 0);
    }
}

// The last step of keys a tile of tokens reads in the causal block: token j sees the keys up to j + delta.
template <int Cols1>
__global__ void kv_max_kernel(int* __restrict__ kv_max, int tiles, int n, long long delta, int keys, int step) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tiles) return;
    const int j = t * Cols1 + Cols1 - 1 < n ? t * Cols1 + Cols1 - 1 : n - 1;
    const long long seen = (j + delta + 1 + step - 1) / step * step;
    kv_max[t] = seen < keys ? (int) seen : keys;
}

// A block of keys' results into what the blocks before it made of a token and head: each normalized by its own
// softmax sum, so each weighs in by its sum against the larger max.  One CUDA block a token and head.
__global__ void merge_kernel(float* __restrict__ out, float2* __restrict__ meta, const float* __restrict__ part,
                             const float2* __restrict__ pmeta, int dim) {
    const size_t row = blockIdx.x;
    const float2 a = meta[row], b = pmeta[row];
    const float top = fmaxf(a.x, b.x), wa = a.y * __expf(a.x - top), wb = b.y * __expf(b.x - top);
    const float inv = 1.0f / (wa + wb);
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        out[row * dim + d] = (out[row * dim + d] * wa + part[row * dim + d] * wb) * inv;
    __syncthreads();
    if (threadIdx.x == 0) meta[row] = make_float2(top, wa + wb);
}

// The q8 cache (kq8, vq8), the fp16 one (keys, vals), or the NVFP4-G16 one (knv4, vnv4): an fp16 cache's whole steps
// before pos are read where they lie, in one block, and only the last block is copied into the scratch.
template <int Group>
bool run(const float* q, Kvq8 kq8, Kvq8 vq8, const half* keys, const half* vals, int64_t pos, int n, float* out,
         int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream,
         const uint8_t* knv4 = nullptr, const uint8_t* vnv4 = nullptr) {
    if (n <= 0 || !fattn_fits(dim, n_head, kv_heads, n, scratch_floats)) return false;
    constexpr int kCols1 = kCols / Group;
    const auto kKernel = flash_attn_ext_f16<kD, kD, kCols1, Group, false, false, false>;
    const Setup& S = setup<Group>();
    const int width = kv_heads * dim, tiles = grid(n, kCols1);
    const size_t heads = size_t(n) * n_head;
    const Layout L = layout<Group>(n, dim, n_head, kv_heads, S.nbatch_fa, scratch_floats);
    if (L.rows == 0) return false;
    const long long rows = L.rows;
    float* part = scratch + L.part;
    float2* pmeta = (float2*) (scratch + L.pmeta);
    float2* ameta = (float2*) (scratch + L.ameta);
    int* kv_max = (int*) (scratch + L.kv_max);
    half* kw = (half*) (scratch + L.kv);
    half* vw = kw + size_t(rows) * width;

    const cudaStream_t s = (cudaStream_t) stream;
    const dim3 block(WARP_SIZE, S.nwarps);
    const uint3 ne01 = init_fastdiv_values((uint64_t) n);
    const int32_t nb01 = n_head * dim * (int) sizeof(float), nb02 = dim * (int) sizeof(float);
    const int32_t nb11 = width * (int) sizeof(half), nb12 = dim * (int) sizeof(half);
    const long long total = pos + n;
    const long long whole = pos / S.nbatch_fa * S.nbatch_fa;   // an fp16 cache's rows read in place
    for (long long k0 = 0, b = 0; k0 < total; ++b) {
        // Blocks of whole steps from the start, as long as what is left is more than a block; then the rest,
        // which holds the batch's own rows and starts at or before pos, so that every token sees a key of it.
        const bool last = keys ? k0 == whole : total - k0 <= rows;
        const long long m = last ? total - k0
                          : keys ? whole
                                 : std::min<long long>(rows, (pos - k0) / S.nbatch_fa * S.nbatch_fa);
        const int nk = grid(m, S.nbatch_fa) * S.nbatch_fa;
        const long long delta = pos - k0;
        const half* kb = kw;
        const half* vb = vw;
        if (keys && !last) {
            kb = keys, vb = vals;
        } else if (knv4) {
            const int total_subs = kv_heads * (dim >> 4);
            const int bdim = total_subs <= 32 ? 32 : 64;
            dequant_nvfp4_kernel<<<dim3(grid(total_subs, bdim), nk), bdim, 0, s>>>(knv4, kw, kv_heads, dim, k0, (int) m);
            dequant_nvfp4_kernel<<<dim3(grid(total_subs, bdim), nk), bdim, 0, s>>>(vnv4, vw, kv_heads, dim, k0, (int) m);
        } else {
            dequant_kernel<<<dim3(grid(width, 256), nk), 256, 0, s>>>(kq8.codes, kq8.scales, keys, kw, width, k0,
                                                                      (int) m, kq8.rs ? kq8.rs : size_t(width));
            dequant_kernel<<<dim3(grid(width, 256), nk), 256, 0, s>>>(vq8.codes, vq8.scales, vals, vw, width, k0,
                                                                      (int) m, vq8.rs ? vq8.rs : size_t(width));
        }
        if (last) kv_max_kernel<kCols1><<<grid(tiles, 128), 128, 0, s>>>(kv_max, tiles, n, delta, nk, S.nbatch_fa);
        float* dst = b == 0 ? out : part;
        float2* meta = b == 0 ? ameta : pmeta;
        kKernel<<<tiles * kv_heads, block, S.smem, s>>>(
            (const char*) q, (const char*) kb, (const char*) vb, nullptr, nullptr, last ? kv_max : nullptr, dst, meta,
            scale, 0.0f, 1.0f, 1.0f, 1u, 0.0f,
            dim, ne01, n_head, 1, nb01, nb02, nb01 * n,
            dim, nk, kv_heads, 1, nb11, nb12, (int64_t) nb11 * nk,
            nb11, nb12, (int64_t) nb11 * nk,
            n, 1, 1, (int32_t) (2 * delta), 0, 0);
        ck("attention");
        if (b > 0) merge_kernel<<<(unsigned) heads, dim, 0, s>>>(out, ameta, part, pmeta, dim);
        k0 += m;
    }
    ck("merge");
    return true;
}

// ---- decode (fdec_q8): a few tokens over the whole cache, split by keys, on the tensor cores ----

// keys a CUDA block takes, counted from the cache's first row.  1024 gave 4,833 tokens of context 5 blocks a group
// (16 in a launch recorded for 8,192), on a card with 188 multiprocessors: Qwen3.6 wrote 433 tokens/s after them
// at 24 GB with 1024, 477 with 256, 415 with 128.  Each split leaves its rows' results in the scratch, which is
// sized for the context (qwen35.cpp's chunk_): with 256 alone, a --max-context of 262,144 or more found no room and
// the kernel was off, and Qwen3.6 UD-Q3_K_M wrote 51-64 tokens/s after a 120K prompt on the PRO 6000 instead of
// 155-162.  Where 256 does not fit, a launch takes 1,024 keys a block (split_keys()).
constexpr int kSplits[] = {256, 1024};
constexpr int kTile = 64;      // keys a block takes at a time: 16 a warp
constexpr int kDecWarps = 4;
constexpr int kDecRows = 32;   // 4 tokens x 8 heads, or 2 x 16; the scratch has the same size

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// Two int8 of `w` (each with its top bit flipped) as a half2, exactly: 0x64XX is 1024 + XX.  sel 0x4140 takes
// bytes 0 and 1, 0x4342 bytes 2 and 3.
__device__ __forceinline__ uint32_t i8pair(uint32_t w, uint32_t sel) {
    uint32_t x = __byte_perm(w, 0x64646464u, sel);
    half2 h = __hsub2(*reinterpret_cast<half2*>(&x), __float2half2_rn(1152.0f));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t mul2(uint32_t x, half2 s) {
    half2 h = __hmul2(*reinterpret_cast<half2*>(&x), s);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint4 widen(uint2 v) { return make_uint4(v.x, v.y, 0u, 0u); }

__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i < 2 ? (i == 0 ? v.x : v.y) : (i == 2 ? v.z : v.w);
}

__device__ __forceinline__ float scale_of(const uint4& v, int b) {   // half b of 8
    const uint32_t w = b < 4 ? (b < 2 ? v.x : v.y) : (b < 6 ? v.z : v.w);
    return __half2float(__ushort_as_half((unsigned short) (b & 1 ? w >> 16 : w & 0xffff)));
}

// One CUDA block: the keys [split * keys, +keys) of group blockIdx.y for the launch's tokens (MT * 16 / Group
// at most, row = token * Group + head of the group), as flash attention: per tile of 64 keys, a warp scores 16
// (S = Q K^T, mma m16n8k16, the queries as halves, the key codes exact as halves and each 32-value block's scale
// applied to its sum in floats), the softmax max and sum go on per row, and a warp adds 64 of the 256 value
// dimensions (O += P V, the weights and the values as halves).  It leaves the rows' unnormalized results with
// their max and sum; fdec_merge_kernel adds the splits.  A row's arithmetic never depends on the other rows: a
// token comes out the same to the bit whatever tokens the launch has beside it.  The dimensions are numbered as
// suits the reads (a thread's 8 values of a block of K, its 8 dimensions of V), which the sums don't see.  F16: an
// fp16 cache (kc and vc are halves, no scales), read as it is.
template <int MT, bool F16, int Group>
__global__ void __launch_bounds__(kDecWarps * WARP_SIZE)
fdec_kernel(const float* __restrict__ q, const void* __restrict__ kc, const uint16_t* __restrict__ ks,
            const void* __restrict__ vc, const uint16_t* __restrict__ vs, long long pos,
            const long long* __restrict__ at, int first, int tokens, int total_tokens, bool whole, int n_head,
            int kv_heads, float scale, float* __restrict__ part, float* __restrict__ ml, size_t rs, int keys,
            const uint16_t* __restrict__ tree_mask) {
    constexpr int Q = MT * 16, QS = kD + 8, PS = kTile + 8;
    __shared__ __align__(16) half Qs[Q * QS];
    __shared__ __align__(16) half Ps[Q * PS];
    __shared__ float red[2][kDecWarps][Q];
    const int w = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE, g8 = lane / 4, t = lane % 4;
    const int grp = blockIdx.y, split = blockIdx.x;
    const long long base_pos = at ? *at : pos;
    const long long p0 = base_pos + first, last = whole ? (base_pos + total_tokens - 1) : (p0 + tokens - 1),
                    r0 = (long long) split * keys;
    if (r0 > last) return;
    const long long r1 = r0 + keys < last + 1 ? r0 + keys : last + 1;
    for (int i = threadIdx.x; i < Q * kD; i += blockDim.x) {
        const int row = i / kD, d = i % kD, tok = row / Group;
        const float x = tok < tokens ? q[((size_t) (first + tok) * n_head + grp * Group + row % Group) * kD + d] : 0.f;
        Qs[row * QS + d] = __float2half(x);
    }
    constexpr int E = F16 ? 2 : 1;                         // bytes a value
    constexpr uint32_t kZero = F16 ? 0u : 0x80808080u;     // a zero (a q8 code's once flipped)
    const size_t width = rs, swidth = rs / 32;             // a row's values in the cache (Kvq8::rs)
    const char* kg = (const char*) kc + (size_t) grp * kD * E;
    const char* vg = (const char*) vc + ((size_t) grp * kD + 64 * w + 8 * g8) * E;
    const uint16_t* ksg = F16 ? nullptr : ks + (size_t) grp * (kD / 32);
    const uint16_t* vsg = F16 ? nullptr : vs + (size_t) grp * (kD / 32) + (64 * w + 8 * g8) / 32;
    float m[MT][2], l[MT][2], o[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m[mt][0] = m[mt][1] = -INFINITY;
        l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[mt][j][0] = o[mt][j][1] = o[mt][j][2] = o[mt][j][3] = 0.f;
    }
    __syncthreads();
    for (long long tb = r0; tb < r1; tb += kTile) {
        // the reads first, all of them: K of the warp's 16 keys (n-tile nt: key 8 nt + g8; a thread 8 values of
        // each 32-value block), their scales (keys 8 nt + 2t + j), V of all 64 keys for the warp's dimensions.
        // q8 fills .x and .y (8 codes), fp16 all four words (8 halves).
        uint4 kx[2][8];
        uint4 ksc[2][2] = {};
        uint4 vx[4][4];
        uint16_t vsc[4][4] = {};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long key = tb + 16 * w + 8 * nt + g8;
#pragma unroll
            for (int b = 0; b < 8; ++b)
                kx[nt][b] = key > last ? make_uint4(kZero, kZero, kZero, kZero)
                          : F16 ? *reinterpret_cast<const uint4*>(kg + (key * width + 32 * b + 8 * t) * E)
                                : widen(*reinterpret_cast<const uint2*>(kg + key * width + 32 * b + 8 * t));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const long long k2 = tb + 16 * w + 8 * nt + 2 * t + j;
                if (!F16 && k2 <= last) ksc[nt][j] = *reinterpret_cast<const uint4*>(ksg + k2 * swidth);
            }
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const long long key = tb + 16 * kk + 2 * t + (i & 1) + 8 * (i >> 1);
                vx[kk][i] = key > last ? make_uint4(kZero, kZero, kZero, kZero)
                          : F16 ? *reinterpret_cast<const uint4*>(vg + key * width * E)
                                : widen(*reinterpret_cast<const uint2*>(vg + key * width));
                if (!F16 && key <= last) vsc[kk][i] = vsg[key * swidth];
            }
        // S = Q K^T, a 32-value block (two k-steps) at a time, then times the keys' scales of the block
        float s[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) s[mt][nt][0] = s[mt][nt][1] = s[mt][nt][2] = s[mt][nt][3] = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            float c[MT][2][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) c[mt][nt][0] = c[mt][nt][1] = c[mt][nt][2] = c[mt][nt][3] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int d = 32 * b + 8 * t + 4 * h;   // the thread's 4 dimensions of the step
                uint32_t bk[2][2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (F16) {
                        bk[nt][0] = h ? kx[nt][b].z : kx[nt][b].x;
                        bk[nt][1] = h ? kx[nt][b].w : kx[nt][b].y;
                    } else {
                        const uint32_t word = (h ? kx[nt][b].y : kx[nt][b].x) ^ 0x80808080u;
                        bk[nt][0] = i8pair(word, 0x4140);
                        bk[nt][1] = i8pair(word, 0x4342);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint2 lo = *reinterpret_cast<const uint2*>(&Qs[(mt * 16 + g8) * QS + d]);
                    const uint2 hi = *reinterpret_cast<const uint2*>(&Qs[(mt * 16 + g8 + 8) * QS + d]);
                    const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) mma16816(c[mt][nt], a, bk[nt][0], bk[nt][1]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float sc = F16 ? 1.f : scale_of(ksc[nt][j], b);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        s[mt][nt][j] += c[mt][nt][j] * sc;
                        s[mt][nt][2 + j] += c[mt][nt][2 + j] * sc;
                    }
                }
        }
        // the causal mask, the tile's max per row over the four warps, the new max
        float alpha[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r, tok = row / Group;
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const long long key = tb + 16 * w + 8 * nt + 2 * t + j;
                        float& x = s[mt][nt][2 * r + j];
                        const long long tok_last = whole ? last : (p0 + tok);
                        bool ok = tok < tokens && key <= tok_last;
                        if (ok && tree_mask && key >= base_pos) {
                            ok = ((tree_mask[first + tok] >> (int) (key - base_pos)) & 1u) != 0;
                        }
                        x = ok ? x * scale : -INFINITY;
                        mx = fmaxf(mx, x);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (t == 0) red[0][w][row] = mx;
            }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r;
                float top = m[mt][r];
#pragma unroll
                for (int k = 0; k < kDecWarps; ++k) top = fmaxf(top, red[0][k][row]);
                alpha[mt][r] = top == -INFINITY ? 1.f : expf(m[mt][r] - top);
                m[mt][r] = top;
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float x0 = s[mt][nt][2 * r], x1 = s[mt][nt][2 * r + 1];
                    const half2 p = __floats2half2_rn(x0 == -INFINITY ? 0.f : expf(x0 - top),
                                                      x1 == -INFINITY ? 0.f : expf(x1 - top));
                    sum += __low2float(p) + __high2float(p);
                    *reinterpret_cast<half2*>(&Ps[row * PS + 16 * w + 8 * nt + 2 * t]) = p;
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                if (t == 0) red[1][w][row] = sum;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[mt][j][2 * r] *= alpha[mt][r];
                    o[mt][j][2 * r + 1] *= alpha[mt][r];
                }
            }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = mt * 16 + g8 + 8 * r;
                float sum = 0.f;
#pragma unroll
                for (int k = 0; k < kDecWarps; ++k) sum += red[1][k][row];
                l[mt][r] = l[mt][r] * alpha[mt][r] + sum;
            }
        // O += P V: k-step kk is keys 16 kk.. of the tile; n-tile j column g8 is dimension 64 w + 8 g8 + j
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const half* p = &Ps[(mt * 16 + g8) * PS + 16 * kk + 2 * t];
                a[mt][0] = *reinterpret_cast<const uint32_t*>(p);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(p + 8 * PS);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(p + 8);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(p + 8 * PS + 8);
            }
            if constexpr (F16) {
                // n-tile j: half j % 2 of word j / 2 of the four keys' 8 halves
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t sel = j & 1 ? 0x7632 : 0x5410;
                    const uint32_t b0 = __byte_perm(word(vx[kk][0], j / 2), word(vx[kk][1], j / 2), sel);
                    const uint32_t b1 = __byte_perm(word(vx[kk][2], j / 2), word(vx[kk][3], j / 2), sel);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][j], a[mt], b0, b1);
                }
                continue;
            }
            const half2 s01 = __halves2half2(__ushort_as_half(vsc[kk][0]), __ushort_as_half(vsc[kk][1]));
            const half2 s89 = __halves2half2(__ushort_as_half(vsc[kk][2]), __ushort_as_half(vsc[kk][3]));
#pragma unroll
            for (int wd = 0; wd < 2; ++wd) {
                const uint32_t x0 = (wd ? vx[kk][0].y : vx[kk][0].x) ^ 0x80808080u;
                const uint32_t x1 = (wd ? vx[kk][1].y : vx[kk][1].x) ^ 0x80808080u;
                const uint32_t x2 = (wd ? vx[kk][2].y : vx[kk][2].x) ^ 0x80808080u;
                const uint32_t x3 = (wd ? vx[kk][3].y : vx[kk][3].x) ^ 0x80808080u;
                const uint32_t lo01 = __byte_perm(x0, x1, 0x5140), hi01 = __byte_perm(x0, x1, 0x7362);
                const uint32_t lo89 = __byte_perm(x2, x3, 0x5140), hi89 = __byte_perm(x2, x3, 0x7362);
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const uint32_t sel = jj & 1 ? 0x4342 : 0x4140;
                    const uint32_t b0 = mul2(i8pair(jj < 2 ? lo01 : hi01, sel), s01);
                    const uint32_t b1 = mul2(i8pair(jj < 2 ? lo89 : hi89, sel), s89);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(o[mt][4 * wd + jj], a[mt], b0, b1);
                }
            }
        }
        __syncthreads();   // Ps and red are the next tile's
    }
    // the rows' results: c0 of n-tile j is dimension 64 w + 16 t + j, c1 the one 8 on
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = mt * 16 + g8 + 8 * r;
            if (row / Group >= tokens) continue;
            const size_t idx = ((size_t) split * kv_heads + grp) * kDecRows + row;
            float4* dst = reinterpret_cast<float4*>(part + idx * kD + 64 * w + 16 * t);
            dst[0] = make_float4(o[mt][0][2 * r], o[mt][1][2 * r], o[mt][2][2 * r], o[mt][3][2 * r]);
            dst[1] = make_float4(o[mt][4][2 * r], o[mt][5][2 * r], o[mt][6][2 * r], o[mt][7][2 * r]);
            dst[2] = make_float4(o[mt][0][2 * r + 1], o[mt][1][2 * r + 1], o[mt][2][2 * r + 1], o[mt][3][2 * r + 1]);
            dst[3] = make_float4(o[mt][4][2 * r + 1], o[mt][5][2 * r + 1], o[mt][6][2 * r + 1], o[mt][7][2 * r + 1]);
            if (w == 0 && t == 0) {
                ml[2 * idx] = m[mt][r];
                ml[2 * idx + 1] = l[mt][r];
            }
        }
}

// The splits of a token and head added in their order, each by its sum against the largest max.  One CUDA block
// a head and token, a thread a dimension.  A token reads only the splits up to its own row.
template <int Group>
__global__ void fdec_merge_kernel(const float* __restrict__ part, const float* __restrict__ ml, float* __restrict__ out,
                                  long long pos, const long long* __restrict__ at, int first, int total_tokens,
                                  bool whole, int n_head, int kv_heads, float* __restrict__ ml_out, int keys) {
    const int h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x, grp = h / Group;
    const long long base_pos = at ? *at : pos;
    const long long p = whole ? (base_pos + total_tokens - 1) : (base_pos + first + tok);
    const int splits = int(p / keys) + 1, row = tok * Group + h % Group;
    float top = -INFINITY;
    for (int i = 0; i < splits; ++i) top = fmaxf(top, ml[2 * (((size_t) i * kv_heads + grp) * kDecRows + row)]);
    float sum = 0.f, acc = 0.f;
    for (int i = 0; i < splits; ++i) {
        const size_t idx = ((size_t) i * kv_heads + grp) * kDecRows + row;
        const float e = top == -INFINITY ? 0.f : expf(ml[2 * idx] - top);
        sum += ml[2 * idx + 1] * e;
        acc += part[idx * kD + d] * e;
    }
    const size_t out_row = (size_t) (first + tok) * n_head + h;
    if (ml_out && d == 0) {
        ml_out[2 * out_row + 0] = top;
        ml_out[2 * out_row + 1] = sum;
    }
    out[out_row * kD + d] = sum > 0.f ? acc / sum : 0.f;
}

// splits of `keys` keys up to `rows`, each with its results for kDecRows query rows and a max and a sum each
size_t fdec_floats(int rows, int kv_heads, int keys) {
    return (size_t) grid(rows, keys) * kv_heads * kDecRows * (kD + 2);
}

// The keys a split of `rows` takes: the first of kSplits whose results the scratch holds, or 0 for none.
int split_keys(int rows, int kv_heads, size_t scratch_floats) {
    for (const int keys : kSplits)
        if (fdec_floats(rows, kv_heads, keys) <= scratch_floats) return keys;
    return 0;
}

}  // namespace

bool fattn_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats) {
    if (dim != kD || kv_heads <= 0 || rows <= 0) return false;
    if (n_head == 8 * kv_heads) {
        const Setup& S = setup<8>();
        return S.ok && layout<8>(rows, dim, n_head, kv_heads, S.nbatch_fa, scratch_floats).rows > 0;
    }
    if (n_head == 16 * kv_heads) {
        const Setup& S = setup<16>();
        return S.ok && layout<16>(rows, dim, n_head, kv_heads, S.nbatch_fa, scratch_floats).rows > 0;
    }
    return false;
}

bool fattn_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, float* out, int dim, int n_head, int kv_heads,
              float scale, float* scratch, size_t scratch_floats, void* stream) {
    return kq8.codes && vq8.codes &&
           (n_head == 16 * kv_heads
                ? run<16>(q, kq8, vq8, nullptr, nullptr, pos, n, out, dim, n_head, kv_heads, scale, scratch,
                          scratch_floats, stream)
                : run<8>(q, kq8, vq8, nullptr, nullptr, pos, n, out, dim, n_head, kv_heads, scale, scratch,
                         scratch_floats, stream));
}

bool fattn_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, float* out, int dim,
               int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream) {
    return keys && vals &&
           (n_head == 16 * kv_heads
                ? run<16>(q, Kvq8{}, Kvq8{}, (const half*) keys, (const half*) vals, pos, n, out, dim, n_head,
                          kv_heads, scale, scratch, scratch_floats, stream)
                : run<8>(q, Kvq8{}, Kvq8{}, (const half*) keys, (const half*) vals, pos, n, out, dim, n_head,
                         kv_heads, scale, scratch, scratch_floats, stream));
}

bool fattn_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n, float* out,
                 int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (q4_qsa_v3_enabled() &&
        q4_fattn_nvfp4_v3(q, k_nvfp4, v_nvfp4, pos, n, out, dim, n_head, kv_heads, scale, stream)) {
        return true;
    }
#endif
    return k_nvfp4 && v_nvfp4 &&
           (n_head == 16 * kv_heads
                ? run<16>(q, Kvq8{}, Kvq8{}, nullptr, nullptr, pos, n, out, dim, n_head, kv_heads, scale, scratch,
                          scratch_floats, stream, k_nvfp4, v_nvfp4)
                : run<8>(q, Kvq8{}, Kvq8{}, nullptr, nullptr, pos, n, out, dim, n_head, kv_heads, scale, scratch,
                         scratch_floats, stream, k_nvfp4, v_nvfp4));
}

bool fdec_fits(int dim, int n_head, int kv_heads, int rows, size_t scratch_floats) {
    if (dim != kD || kv_heads <= 0 || (n_head != 8 * kv_heads && n_head != 16 * kv_heads) || rows <= 0) return false;
#if !defined(STRATA_POLY_OWN)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) && split_keys(rows, kv_heads, scratch_floats) > 0;
#else   // Ampere or later, which is what llama.cpp's ampere_mma_available() asks
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
           split_keys(rows, kv_heads, scratch_floats) > 0;
#endif
}

namespace {

// ---- Opt-in XOR-Swizzled HD=256 NTL=2 Dynamic SMEM Decode (STRATA_POLY_FDEC_XOR=1) ----
// Adapted from Basalt gqa_attn.cu (Apache-2.0 / MIT): XOR bank-swizzle `col ^ ((row & 7) << 3)` fits
// DecodeDynSmem<256, 2> in 49,408 B dynamic SMEM (2 CTAs/SM on sm_89 and sm_120) with PDL and supports
// FP16 (KV_MODE=0), PolyStrata Kvq8 (KV_MODE=1, 8 scales/head), and unrotated NVFP4-G16 (KV_MODE=2).

std::atomic<int> g_fdec_xor_override{-1};

bool fdec_xor_is_on() {
    const int ov = g_fdec_xor_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* s = std::getenv("STRATA_POLY_FDEC_XOR");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

bool fdec_xor_device_sm80(int dev) {
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
}

constexpr int kXorChunk = 32;

struct FdecXorDynSmem {
    half qs[32][kD];
    half ks[kXorChunk][kD];
    half vs[kXorChunk][kD];
    long long rhi[32];
};
static_assert(sizeof(FdecXorDynSmem) <= 49664, "FdecXorDynSmem fits 2 CTAs/SM in 100 KiB SMEM");

template <int NTL, bool Dyn>
struct FdecXorStaticSmem {
    half qs[16 * NTL][kD + 8];
    half ks[kXorChunk][kD + 8];
    half vs[kXorChunk][kD + 8];
    float ss[16 * NTL][kXorChunk + 1];
    float rm[16 * NTL], rl[16 * NTL], ra[16 * NTL];
    long long rhi[16 * NTL];
};
template <int NTL>
struct FdecXorStaticSmem<NTL, true> {};

template <bool Swizzle>
__device__ __forceinline__ int xor_smem_col(int row, int col) {
    if constexpr (Swizzle) return col ^ ((row & 7) << 3);
    else return col;
}

__device__ __forceinline__ float xor_neg_inf() { return -__int_as_float(0x7f800000); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned xor_smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void xor_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(xor_smem_u32(p)));
}
__device__ __forceinline__ void xor_ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(xor_smem_u32(p)));
}
__device__ __forceinline__ void xor_ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(xor_smem_u32(p)));
}
#endif

__device__ __forceinline__ uint32_t xor_e2m1x2_f16x2(uint32_t byte_val) {
    const uint32_t sel = ((byte_val & 7u) << 4) | (((byte_val >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
}

__device__ __forceinline__ half2 xor_ue4m3_to_h2(uint8_t sb) {
    const uint32_t clean = (sb < 0x7Fu) ? (uint32_t) sb : 0u;
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) clean, __NV_E4M3);
    const half2 h2 = *reinterpret_cast<const half2*>(&hr);
    return __half2half2(__low2half(h2));
}

__device__ __forceinline__ uint4 xor_decode_q8_8(uint2 raw, uint16_t sc_bits) {
    const half2 s2 = __half2half2(__ushort_as_half(sc_bits));
    const uint32_t w0 = raw.x ^ 0x80808080u;
    const uint32_t w1 = raw.y ^ 0x80808080u;
    return make_uint4(mul2(i8pair(w0, 0x4140), s2), mul2(i8pair(w0, 0x4342), s2),
                      mul2(i8pair(w1, 0x4140), s2), mul2(i8pair(w1, 0x4342), s2));
}

__device__ __forceinline__ uint4 xor_decode_nvfp4_8(uint32_t packed4, uint8_t sb) {
    const half2 s2 = xor_ue4m3_to_h2(sb);
    return make_uint4(mul2(xor_e2m1x2_f16x2(packed4), s2), mul2(xor_e2m1x2_f16x2(packed4 >> 8), s2),
                      mul2(xor_e2m1x2_f16x2(packed4 >> 16), s2), mul2(xor_e2m1x2_f16x2(packed4 >> 24), s2));
}

// KV_MODE: 0 = FP16, 1 = PolyStrata Kvq8 (8 scales/head), 2 = PolyStrata Unrotated NVFP4-G16 (144 B/head).
template <int KV_MODE, int NTL, int Group>
__global__ void __launch_bounds__(128, 2)
fdec_xor_kernel(const float* q, const void* kc, const uint16_t* ks_ptr, const void* vc, const uint16_t* vs_ptr,
                long long pos, const long long* at, int first, int tokens, int total_tokens, bool whole, int n_head,
                int kv_heads, float scale_log2, float* part, float* ml, size_t rs, int keys,
                const uint16_t* __restrict__ tree_mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kDyn = (NTL == 2);
    constexpr int LD = kDyn ? kD : (kD + 8);
    constexpr int R = 16 * NTL;
    constexpr int NT = kD / 32;   // 8 (for NTL == 1)
    constexpr int PL = kXorChunk + 8;

    __shared__ __align__(16) FdecXorStaticSmem<NTL, kDyn> st_smem;
    auto& sm = [&]() -> auto& {
        if constexpr (kDyn) {
            extern __shared__ __align__(16) unsigned char dyn_smem[];
            return *reinterpret_cast<FdecXorDynSmem*>(dyn_smem);
        } else {
            return st_smem;
        }
    }();
    auto& qs = sm.qs;
    auto& ks = sm.ks;
    auto& vs = sm.vs;
    auto& rhi = sm.rhi;
    [[maybe_unused]] half* const ps = &ks[0][0];
    static_assert(R * PL <= kXorChunk * LD, "fdec_xor: probabilities fit K tile");

    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int grp = blockIdx.y, split = blockIdx.x;
    const long long base_pos = at ? *at : pos;
    const long long p0 = base_pos + first;
    const long long last = whole ? (base_pos + total_tokens - 1) : (p0 + tokens - 1);
    const long long r0 = (long long) split * keys;
    if (r0 > last) return;
    const long long r1 = (r0 + keys < last + 1) ? (r0 + keys) : (last + 1);
    const float NEG = xor_neg_inf();

    if (tid < R) {
        const int tok = tid / Group;
        rhi[tid] = (tok < tokens) ? (whole ? (last + 1) : (p0 + tok + 1)) : 0LL;
        if constexpr (!kDyn) {
            st_smem.rm[tid] = NEG;
            st_smem.rl[tid] = 0.0f;
        }
    }
    for (int idx = tid; idx < R * kD; idx += 128) {
        const int i = idx / kD, d = idx - i * kD, tok = i / Group;
        const float v =
            (tok < tokens) ? q[((size_t) (first + tok) * n_head + (size_t) grp * Group + (i % Group)) * kD + d] : 0.0f;
        qs[i][xor_smem_col<kDyn>(i, d)] = __float2half_rn(v);
    }
    __syncthreads();

    long long tile_hi[NTL];
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
        tile_hi[j] = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) tile_hi[j] = max(tile_hi[j], rhi[16 * j + i]);
    }

    const size_t width = rs;
    const size_t swidth = rs >> 5;
    const size_t nv4_row_bytes = (size_t) kv_heads * 144;
    const size_t nv4_head_off = (size_t) grp * 144;

    constexpr int NI = (kXorChunk * kD / 8) / 128;   // 8 items per thread
    using Word = std::conditional_t<KV_MODE == 0, uint4, std::conditional_t<KV_MODE == 1, uint2, uint32_t>>;
    using ScType = std::conditional_t<KV_MODE == 2, uint8_t, uint16_t>;
    Word pk[NI], pv[NI];
    ScType psk[NI], psv[NI];
    unsigned pmask = 0;

    auto fetch = [&](long long c0) {
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128;
            const int cell = idx >> 5;
            const int d8 = (idx & 31) << 3;
            const long long key = c0 + cell;
            if (key < r1) {
                if constexpr (KV_MODE == 0) {
                    const size_t off = (size_t) key * width + (size_t) grp * kD + d8;
                    pk[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(kc) + off);
                    pv[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(vc) + off);
                } else if constexpr (KV_MODE == 1) {
                    const size_t off = (size_t) key * width + (size_t) grp * kD + d8;
                    const size_t soff = (size_t) key * swidth + (size_t) grp * 8 + (d8 >> 5);
                    pk[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kc) + off);
                    pv[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(vc) + off);
                    psk[j] = ks_ptr[soff];
                    psv[j] = vs_ptr[soff];
                } else {
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(kc) + (size_t) key * nv4_row_bytes + nv4_head_off;
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(vc) + (size_t) key * nv4_row_bytes + nv4_head_off;
                    pk[j] = *reinterpret_cast<const uint32_t*>(kp + (d8 >> 1));
                    pv[j] = *reinterpret_cast<const uint32_t*>(vp + (d8 >> 1));
                    psk[j] = kp[128 + (d8 >> 4)];
                    psv[j] = vp[128 + (d8 >> 4)];
                }
                pmask |= (1u << j);
            }
        }
    };

    auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128;
            const int cell = idx >> 5;
            const int d8 = (idx & 31) << 3;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (KV_MODE == 0) {
                    kw = pk[j];
                    vw = pv[j];
                } else if constexpr (KV_MODE == 1) {
                    kw = xor_decode_q8_8(pk[j], psk[j]);
                    vw = xor_decode_q8_8(pv[j], psv[j]);
                } else {
                    kw = xor_decode_nvfp4_8(pk[j], psk[j]);
                    vw = xor_decode_nvfp4_8(pv[j], psv[j]);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][xor_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][xor_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };

    [[maybe_unused]] float acc[kDyn ? 1 : NTL][kDyn ? 1 : NT][4];
    if constexpr (!kDyn) {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int n_i = 0; n_i < NT; ++n_i) acc[j][n_i][0] = acc[j][n_i][1] = acc[j][n_i][2] = acc[j][n_i][3] = 0.0f;
    }
    [[maybe_unused]] float acc2[kDyn ? kD / 16 : 1][4];
    [[maybe_unused]] float rmr[2] = {NEG, NEG}, rlr[2] = {0.0f, 0.0f};
    if constexpr (kDyn) {
#pragma unroll
        for (int n_i = 0; n_i < kD / 16; ++n_i) acc2[n_i][0] = acc2[n_i][1] = acc2[n_i][2] = acc2[n_i][3] = 0.0f;
    }

    fetch(r0);
    for (long long c0 = r0; c0 < r1; c0 += kXorChunk) {
        commit();
        __syncthreads();
        if (c0 + kXorChunk < r1) fetch(c0 + kXorChunk);

        if constexpr (kDyn) {
            const int j = warp >> 1, dh = warp & 1;
            if (c0 < tile_hi[j]) {
                float s[kXorChunk / 8][4];
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < kD; k += 16) {
                    unsigned a0, a1, a2, a3;
                    const int rq = 16 * j + (lane & 15);
                    xor_ldsm_x4(a0, a1, a2, a3, &qs[rq][xor_smem_col<true>(rq, k + (lane >> 4) * 8)]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                    for (int nc = 0; nc < kXorChunk / 8; ++nc) {
                        unsigned b0, b1;
                        const int rk = nc * 8 + (lane & 7);
                        xor_ldsm_x2(b0, b1, &ks[rk][xor_smem_col<true>(rk, k + ((lane >> 3) & 1) * 8)]);
                        mma16816(s[nc], af, b0, b1);
                    }
                }
                const int ia = 16 * j + g, ib = ia + 8;
                const uint16_t ma = (tree_mask && (ia / Group) < tokens) ? tree_mask[first + (ia / Group)] : 0xffffu;
                const uint16_t mb = (tree_mask && (ib / Group) < tokens) ? tree_mask[first + (ib / Group)] : 0xffffu;
                float mxa = NEG, mxb = NEG;
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const long long key = c0 + nc * 8 + 2 * c + e;
                        const bool oka =
                            (key < rhi[ia]) && (!tree_mask || key < base_pos || ((ma >> (int) (key - base_pos)) & 1u));
                        const bool okb =
                            (key < rhi[ib]) && (!tree_mask || key < base_pos || ((mb >> (int) (key - base_pos)) & 1u));
                        s[nc][e] = oka ? (s[nc][e] * scale_log2) : NEG;
                        s[nc][2 + e] = okb ? (s[nc][2 + e] * scale_log2) : NEG;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
                }
#pragma unroll
                for (int o_s = 1; o_s <= 2; o_s <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o_s));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o_s));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
                const float base_a = (mna == NEG) ? 0.0f : mna;
                const float base_b = (mnb == NEG) ? 0.0f : mnb;
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = (s[nc][q4] == NEG) ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? base_a : base_b));

                float l_cur[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e];
                        const float u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l_cur[hr] = w[0] + w[1];
                }
                const float ala = (rmr[0] == NEG || mna == NEG) ? (mna == NEG ? 1.0f : 0.0f) : exp2f(rmr[0] - mna);
                const float alb = (rmr[1] == NEG || mnb == NEG) ? (mnb == NEG ? 1.0f : 0.0f) : exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l_cur[0]);
                rlr[1] = fmaf(rlr[1], alb, l_cur[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n_i = 0; n_i < kD / 16; ++n_i) {
                    acc2[n_i][0] *= ala;
                    acc2[n_i][1] *= ala;
                    acc2[n_i][2] *= alb;
                    acc2[n_i][3] *= alb;
                }
                auto h2_pack = [](float lo, float hi) -> uint32_t {
                    const half2 h = __floats2half2_rn(lo, hi);
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
#pragma unroll
                for (int kk = 0; kk < kXorChunk / 16; ++kk) {
                    const uint32_t af[4] = {h2_pack(s[2 * kk][0], s[2 * kk][1]),
                                            h2_pack(s[2 * kk][2], s[2 * kk][3]),
                                            h2_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                            h2_pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
                    const int rv = kk * 16 + (lane & 15);
#pragma unroll
                    for (int n_i = 0; n_i < kD / 16; ++n_i) {
                        unsigned b0, b1;
                        xor_ldsm_x2_t(b0, b1, &vs[rv][xor_smem_col<true>(rv, dh * (kD / 2) + n_i * 8)]);
                        mma16816(acc2[n_i], af, b0, b1);
                    }
                }
            }
        } else {
            // NTL == 1: warp w scores cells 8*w .. 8*w+7 of tile 0.
            if (c0 < tile_hi[0]) {
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < kD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    xor_ldsm_x4(a0, a1, a2, a3, &qs[lane & 15][k + (lane >> 4) * 8]);
                    xor_ldsm_x2(b0, b1, &ks[warp * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
                    mma16816(s4, af, b0, b1);
                }
                st_smem.ss[g][warp * 8 + 2 * c] = s4[0];
                st_smem.ss[g][warp * 8 + 2 * c + 1] = s4[1];
                st_smem.ss[g + 8][warp * 8 + 2 * c] = s4[2];
                st_smem.ss[g + 8][warp * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            if (c0 < tile_hi[0]) {
                for (int i = warp; i < R; i += 4) {
                    const long long key = c0 + lane;
                    const uint16_t mi = (tree_mask && (i / Group) < tokens) ? tree_mask[first + (i / Group)] : 0xffffu;
                    const bool oki =
                        (key < rhi[i]) && (!tree_mask || key < base_pos || ((mi >> (int) (key - base_pos)) & 1u));
                    const float sv = oki ? (st_smem.ss[i][lane] * scale_log2) : NEG;
                    float mx = sv;
#pragma unroll
                    for (int o_s = 16; o_s > 0; o_s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o_s));
                    const float mold = st_smem.rm[i];
                    const float mnew = fmaxf(mold, mx);
                    __syncwarp();
                    const float base = (mnew == NEG) ? 0.0f : mnew;
                    const float p = (sv == NEG) ? 0.0f : exp2f(sv - base);
                    ps[i * PL + lane] = __float2half_rn(p);
                    float l_sum = p;
#pragma unroll
                    for (int o_s = 16; o_s > 0; o_s >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o_s);
                    if (lane == 0) {
                        const float alpha = (mold == NEG || mnew == NEG) ? (mnew == NEG ? 1.0f : 0.0f) : exp2f(mold - mnew);
                        st_smem.ra[i] = alpha;
                        st_smem.rl[i] = fmaf(st_smem.rl[i], alpha, l_sum);
                        st_smem.rm[i] = mnew;
                    }
                }
            }
            __syncthreads();
            if (c0 < tile_hi[0]) {
                const float ag = st_smem.ra[g], ag8 = st_smem.ra[g + 8];
#pragma unroll
                for (int n_i = 0; n_i < NT; ++n_i) {
                    acc[0][n_i][0] *= ag;
                    acc[0][n_i][1] *= ag;
                    acc[0][n_i][2] *= ag8;
                    acc[0][n_i][3] *= ag8;
                }
#pragma unroll
                for (int kk = 0; kk < kXorChunk; kk += 16) {
                    unsigned a0, a1, a2, a3;
                    xor_ldsm_x4(a0, a1, a2, a3, &ps[(lane & 15) * PL + kk + (lane >> 4) * 8]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                    for (int n_i = 0; n_i < NT; ++n_i) {
                        unsigned b0, b1;
                        xor_ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (kD / 4) + n_i * 8]);
                        mma16816(acc[0][n_i], af, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (kDyn) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = 16 * j + g + 8 * hr;
            if (row / Group >= tokens) continue;
            const size_t idx = ((size_t) split * kv_heads + grp) * kDecRows + row;
            if (dh == 0 && c == 0) {
                ml[2 * idx] = rmr[hr];
                ml[2 * idx + 1] = rlr[hr];
            }
            float* dst = part + idx * kD;
#pragma unroll
            for (int n_i = 0; n_i < kD / 16; ++n_i) {
                const int d = dh * (kD / 2) + n_i * 8 + 2 * c;
                dst[d] = acc2[n_i][2 * hr];
                dst[d + 1] = acc2[n_i][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = g + 8 * hr;
            if (row / Group >= tokens) continue;
            const size_t idx = ((size_t) split * kv_heads + grp) * kDecRows + row;
            if (warp == 0 && c == 0) {
                ml[2 * idx] = st_smem.rm[row];
                ml[2 * idx + 1] = st_smem.rl[row];
            }
            float* dst = part + idx * kD;
#pragma unroll
            for (int n_i = 0; n_i < NT; ++n_i) {
                const int d = warp * (kD / 4) + n_i * 8 + 2 * c;
                dst[d] = acc[0][n_i][2 * hr];
                dst[d + 1] = acc[0][n_i][2 * hr + 1];
            }
        }
    }
#endif
}

template <int Group>
__global__ void fdec_xor_merge_kernel(const float* part, const float* ml, float* out, long long pos,
                                      const long long* at, int first, int total_tokens, bool whole, int n_head,
                                      int kv_heads, float* ml_out, int keys) {
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    const int h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x, grp = h / Group;
    const long long base_pos = at ? *at : pos;
    const long long p = whole ? (base_pos + total_tokens - 1) : (base_pos + first + tok);
    const int splits = p >= 0 ? (int(p / keys) + 1) : 0;
    const int row = tok * Group + h % Group;
    const float NEG = xor_neg_inf();
    float top = NEG;
    for (int i = 0; i < splits; ++i) {
        const size_t idx = ((size_t) i * kv_heads + grp) * kDecRows + row;
        if (ml[2 * idx + 1] > 0.0f) top = fmaxf(top, ml[2 * idx]);
    }
    float sum = 0.0f, acc = 0.0f;
    for (int i = 0; i < splits; ++i) {
        const size_t idx = ((size_t) i * kv_heads + grp) * kDecRows + row;
        const float li = ml[2 * idx + 1];
        if (li <= 0.0f || top == NEG) continue;
        const float e = exp2f(ml[2 * idx] - top);
        sum += li * e;
        acc += part[idx * kD + d] * e;
    }
    const size_t out_row = (size_t) (first + tok) * n_head + h;
    if (ml_out && d == 0) {
        // Convert log2 max back to natural-log domain expected by merge_attn_piece().
        ml_out[2 * out_row + 0] = (top == NEG) ? NEG : (top * 0.6931471805599453f);
        ml_out[2 * out_row + 1] = sum;
    }
    out[out_row * kD + d] = sum > 0.0f ? acc / sum : 0.0f;
}

int fdec_xor_split_keys(int rows, int kv_heads, size_t scratch_floats) {
    const int n_chunks = grid(rows, kXorChunk);
    const int min_k = std::max(kXorChunk, ((n_chunks + 63) / 64) * kXorChunk);
    const int cands[6] = {min_k, 64, 128, 256, 512, 1024};
    for (int keys : cands) {
        if (keys < min_k) continue;
        if (fdec_floats(rows, kv_heads, keys) <= scratch_floats) return keys;
    }
    return split_keys(rows, kv_heads, scratch_floats);
}

template <int KV_MODE, int NTL, int Group>
bool ensure_fdec_xor_attr(int dev) {
    static std::atomic<int> state[64];
    const int st = state[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    constexpr size_t dyn_bytes = (NTL == 2) ? sizeof(FdecXorDynSmem) : 0;
    if constexpr (NTL == 2) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            (size_t) optin < dyn_bytes) {
            cudaGetLastError();
            state[dev].store(-1, std::memory_order_release);
            return false;
        }
        const cudaError_t err = cudaFuncSetAttribute(
            fdec_xor_kernel<KV_MODE, NTL, Group>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dyn_bytes);
        if (err != cudaSuccess) {
            cudaGetLastError();
            if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated)
                state[dev].store(-1, std::memory_order_release);
            return false;
        }
    }
    cudaFuncSetAttribute(fdec_xor_kernel<KV_MODE, NTL, Group>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();
    state[dev].store(1, std::memory_order_release);
    return true;
}

// ---- Ring-buffered / sliding-window HD=256 XOR-swizzled decode with pos_dev row_base_from (Basalt 230c9405 + #2019) ----

constexpr int kRingMaxSplits = 64;

struct FdecXorRingDynSmem {
    half qs[32][kD];
    half ks[kXorChunk][kD];
    half vs[kXorChunk][kD];
    long long rlo[32];
    long long rhi[32];
};
static_assert(sizeof(FdecXorRingDynSmem) <= 49664, "FdecXorRingDynSmem fits 2 CTAs/SM in 100 KiB SMEM");

template <int NTL, bool Dyn>
struct FdecXorRingStaticSmem {
    half qs[16 * NTL][kD + 8];
    half ks[kXorChunk][kD + 8];
    half vs[kXorChunk][kD + 8];
    float ss[16 * NTL][kXorChunk + 1];
    float rm[16 * NTL], rl[16 * NTL], ra[16 * NTL];
    long long rlo[16 * NTL];
    long long rhi[16 * NTL];
};
template <int NTL>
struct FdecXorRingStaticSmem<NTL, true> {};

// On-device sliding-window start chunk (Basalt 230c9405): matches host formula for both pos_dev and direct calls.
__device__ __forceinline__ long long ring_row_base_from(long long p0, long long window, long long min_pos) {
    const long long lo = (window > 0) ? max(min_pos, p0 - window + 1) : min_pos;
    return lo / kXorChunk;
}

// KV_MODE: 0 = FP16 ring, 1 = PolyStrata Kvq8 ring (8 FP16 scales per 256-dim head).
template <int KV_MODE, int NTL, int Group>
__global__ void __launch_bounds__(128, 2)
fdec_xor_ring_kernel(const float* q, const void* kc, const uint16_t* ks_ptr, const void* vc, const uint16_t* vs_ptr,
                     const int32_t* pos_dev, long long pos0_host, long long window, long long min_pos, long long cap,
                     int max_chunks, int n_tokens, int causal, int block_win, int n_head, int kv_heads,
                     float scale_log2, float* part, size_t rs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kDyn = (NTL == 2);
    constexpr int LD = kDyn ? kD : (kD + 8);
    constexpr int R = 16 * NTL;
    constexpr int NT = kD / 32;
    constexpr int PL = kXorChunk + 8;

    __shared__ __align__(16) FdecXorRingStaticSmem<NTL, kDyn> st_smem;
    auto& sm = [&]() -> auto& {
        if constexpr (kDyn) {
            extern __shared__ __align__(16) unsigned char dyn_smem[];
            return *reinterpret_cast<FdecXorRingDynSmem*>(dyn_smem);
        } else {
            return st_smem;
        }
    }();
    auto& qs = sm.qs;
    auto& ks = sm.ks;
    auto& vs = sm.vs;
    auto& rlo = sm.rlo;
    auto& rhi = sm.rhi;
    [[maybe_unused]] half* const ps = &ks[0][0];
    static_assert(R * PL <= kXorChunk * LD, "fdec_xor_ring: probabilities fit K tile");

    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int split = blockIdx.x, grp = blockIdx.y, gx = gridDim.x;
    const int M = n_tokens * Group;
    const int m0 = (int) blockIdx.z * R;
    const long long p0 = pos_dev ? (long long) (*pos_dev) : pos0_host;
    const long long base = ring_row_base_from(p0, window, min_pos);
    const float NEG = xor_neg_inf();

    if (tid < R) {
        const int m = m0 + tid;
        const int tok = m / Group;
        if (m < M) {
            rlo[tid] = (window > 0) ? max(min_pos, p0 + ((block_win && !causal) ? 0 : tok) - window + 1) : min_pos;
            rhi[tid] = causal ? (p0 + tok + 1) : (p0 + n_tokens);
        } else {
            rlo[tid] = 0LL;
            rhi[tid] = 0LL;
        }
        if constexpr (!kDyn) {
            st_smem.rm[tid] = NEG;
            st_smem.rl[tid] = 0.0f;
        }
    }
    __syncthreads();

    long long hi_max = 0, lo_min = (1LL << 60);
    long long tile_hi[NTL];
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
        tile_hi[j] = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = 16 * j + i;
            if (rhi[idx] > 0) {
                tile_hi[j] = max(tile_hi[j], rhi[idx]);
                lo_min = min(lo_min, rlo[idx]);
            }
        }
        hi_max = max(hi_max, tile_hi[j]);
    }
    const long long first_c0 = (base + split) * kXorChunk;
    if (hi_max <= 0 || first_c0 >= hi_max || split >= max_chunks) return;

    for (int idx = tid; idx < R * kD; idx += 128) {
        const int i = idx / kD, d = idx - i * kD, m = m0 + i;
        const float v = (m < M) ? q[((size_t) (m / Group) * n_head + (size_t) grp * Group + (m % Group)) * kD + d]
                                : 0.0f;
        qs[i][xor_smem_col<kDyn>(i, d)] = __float2half_rn(v);
    }
    __syncthreads();

    const size_t width = rs;
    const size_t swidth = rs >> 5;
    constexpr int NI = (kXorChunk * kD / 8) / 128;   // 8 items per thread
    using Word = std::conditional_t<KV_MODE == 0, uint4, uint2>;
    Word pk[NI], pv[NI];
    uint16_t psk[NI], psv[NI];
    unsigned pmask = 0;

    auto fetch = [&](long long c0) {
        const long long cell0 = c0 % cap;
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128;
            const int cell = idx >> 5;
            const int d8 = (idx & 31) << 3;
            const long long key = c0 + cell;
            if (key >= lo_min && key < hi_max) {
                long long ce = cell0 + cell;
                if (ce >= cap) ce = (cap >= kXorChunk) ? (ce - cap) : (ce % cap);
                if constexpr (KV_MODE == 0) {
                    const size_t off = (size_t) ce * width + (size_t) grp * kD + d8;
                    pk[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(kc) + off);
                    pv[j] = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(vc) + off);
                } else {
                    const size_t off = (size_t) ce * width + (size_t) grp * kD + d8;
                    const size_t soff = (size_t) ce * swidth + (size_t) grp * 8 + (d8 >> 5);
                    pk[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(kc) + off);
                    pv[j] = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(vc) + off);
                    psk[j] = ks_ptr[soff];
                    psv[j] = vs_ptr[soff];
                }
                pmask |= (1u << j);
            }
        }
    };

    auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128;
            const int cell = idx >> 5;
            const int d8 = (idx & 31) << 3;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (KV_MODE == 0) {
                    kw = pk[j];
                    vw = pv[j];
                } else {
                    kw = xor_decode_q8_8(pk[j], psk[j]);
                    vw = xor_decode_q8_8(pv[j], psv[j]);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][xor_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][xor_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };

    [[maybe_unused]] float acc[kDyn ? 1 : NTL][kDyn ? 1 : NT][4];
    if constexpr (!kDyn) {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int n_i = 0; n_i < NT; ++n_i) acc[j][n_i][0] = acc[j][n_i][1] = acc[j][n_i][2] = acc[j][n_i][3] = 0.0f;
    }
    [[maybe_unused]] float acc2[kDyn ? kD / 16 : 1][4];
    [[maybe_unused]] float rmr[2] = {NEG, NEG}, rlr[2] = {0.0f, 0.0f};
    if constexpr (kDyn) {
#pragma unroll
        for (int n_i = 0; n_i < kD / 16; ++n_i) acc2[n_i][0] = acc2[n_i][1] = acc2[n_i][2] = acc2[n_i][3] = 0.0f;
    }

    fetch(first_c0);
    for (int chunk = split; chunk < max_chunks; chunk += gx) {
        const long long c0 = (base + chunk) * kXorChunk;
        if (c0 >= hi_max) break;
        commit();
        __syncthreads();
        if (chunk + gx < max_chunks) {
            const long long c0_next = (base + chunk + gx) * kXorChunk;
            if (c0_next < hi_max) fetch(c0_next);
        }

        if constexpr (kDyn) {
            const int j = warp >> 1, dh = warp & 1;
            if (c0 < tile_hi[j]) {
                float s[kXorChunk / 8][4];
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < kD; k += 16) {
                    unsigned a0, a1, a2, a3;
                    const int rq = 16 * j + (lane & 15);
                    xor_ldsm_x4(a0, a1, a2, a3, &qs[rq][xor_smem_col<true>(rq, k + (lane >> 4) * 8)]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                    for (int nc = 0; nc < kXorChunk / 8; ++nc) {
                        unsigned b0, b1;
                        const int rk = nc * 8 + (lane & 7);
                        xor_ldsm_x2(b0, b1, &ks[rk][xor_smem_col<true>(rk, k + ((lane >> 3) & 1) * 8)]);
                        mma16816(s[nc], af, b0, b1);
                    }
                }
                const int ia = 16 * j + g, ib = ia + 8;
                float mxa = NEG, mxb = NEG;
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const long long key = c0 + nc * 8 + 2 * c + e;
                        const bool va = (key >= rlo[ia] && key < rhi[ia]);
                        const bool vb = (key >= rlo[ib] && key < rhi[ib]);
                        s[nc][e] = va ? (s[nc][e] * scale_log2) : NEG;
                        s[nc][2 + e] = vb ? (s[nc][2 + e] * scale_log2) : NEG;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
                }
#pragma unroll
                for (int o_s = 1; o_s <= 2; o_s <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o_s));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o_s));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
                const float base_a = (mna == NEG) ? 0.0f : mna;
                const float base_b = (mnb == NEG) ? 0.0f : mnb;
#pragma unroll
                for (int nc = 0; nc < kXorChunk / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = (s[nc][q4] == NEG) ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? base_a : base_b));

                float l_cur[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e];
                        const float u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l_cur[hr] = w[0] + w[1];
                }
                const float ala = (rmr[0] == NEG || mna == NEG) ? (mna == NEG ? 1.0f : 0.0f) : exp2f(rmr[0] - mna);
                const float alb = (rmr[1] == NEG || mnb == NEG) ? (mnb == NEG ? 1.0f : 0.0f) : exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l_cur[0]);
                rlr[1] = fmaf(rlr[1], alb, l_cur[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n_i = 0; n_i < kD / 16; ++n_i) {
                    acc2[n_i][0] *= ala;
                    acc2[n_i][1] *= ala;
                    acc2[n_i][2] *= alb;
                    acc2[n_i][3] *= alb;
                }
                auto h2_pack = [](float lo, float hi) -> uint32_t {
                    const half2 h = __floats2half2_rn(lo, hi);
                    return *reinterpret_cast<const uint32_t*>(&h);
                };
#pragma unroll
                for (int kk = 0; kk < kXorChunk / 16; ++kk) {
                    const uint32_t af[4] = {h2_pack(s[2 * kk][0], s[2 * kk][1]),
                                            h2_pack(s[2 * kk][2], s[2 * kk][3]),
                                            h2_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                            h2_pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
                    const int rv = kk * 16 + (lane & 15);
#pragma unroll
                    for (int n_i = 0; n_i < kD / 16; ++n_i) {
                        unsigned b0, b1;
                        xor_ldsm_x2_t(b0, b1, &vs[rv][xor_smem_col<true>(rv, dh * (kD / 2) + n_i * 8)]);
                        mma16816(acc2[n_i], af, b0, b1);
                    }
                }
            }
        } else {
            if (c0 < tile_hi[0]) {
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < kD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    xor_ldsm_x4(a0, a1, a2, a3, &qs[lane & 15][k + (lane >> 4) * 8]);
                    xor_ldsm_x2(b0, b1, &ks[warp * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
                    mma16816(s4, af, b0, b1);
                }
                st_smem.ss[g][warp * 8 + 2 * c] = s4[0];
                st_smem.ss[g][warp * 8 + 2 * c + 1] = s4[1];
                st_smem.ss[g + 8][warp * 8 + 2 * c] = s4[2];
                st_smem.ss[g + 8][warp * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            if (c0 < tile_hi[0]) {
                for (int i = warp; i < R; i += 4) {
                    const long long key = c0 + lane;
                    const float sv = (key >= rlo[i] && key < rhi[i]) ? (st_smem.ss[i][lane] * scale_log2) : NEG;
                    float mx = sv;
#pragma unroll
                    for (int o_s = 16; o_s > 0; o_s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o_s));
                    const float mold = st_smem.rm[i];
                    const float mnew = fmaxf(mold, mx);
                    __syncwarp();
                    const float base_m = (mnew == NEG) ? 0.0f : mnew;
                    const float p = (sv == NEG) ? 0.0f : exp2f(sv - base_m);
                    ps[i * PL + lane] = __float2half_rn(p);
                    float l_sum = p;
#pragma unroll
                    for (int o_s = 16; o_s > 0; o_s >>= 1) l_sum += __shfl_xor_sync(0xffffffffu, l_sum, o_s);
                    if (lane == 0) {
                        const float alpha = (mold == NEG || mnew == NEG) ? (mnew == NEG ? 1.0f : 0.0f) : exp2f(mold - mnew);
                        st_smem.ra[i] = alpha;
                        st_smem.rl[i] = fmaf(st_smem.rl[i], alpha, l_sum);
                        st_smem.rm[i] = mnew;
                    }
                }
            }
            __syncthreads();
            if (c0 < tile_hi[0]) {
                const float ag = st_smem.ra[g], ag8 = st_smem.ra[g + 8];
#pragma unroll
                for (int n_i = 0; n_i < NT; ++n_i) {
                    acc[0][n_i][0] *= ag;
                    acc[0][n_i][1] *= ag;
                    acc[0][n_i][2] *= ag8;
                    acc[0][n_i][3] *= ag8;
                }
#pragma unroll
                for (int kk = 0; kk < kXorChunk; kk += 16) {
                    unsigned a0, a1, a2, a3;
                    xor_ldsm_x4(a0, a1, a2, a3, &ps[(lane & 15) * PL + kk + (lane >> 4) * 8]);
                    const uint32_t af[4] = {a0, a1, a2, a3};
#pragma unroll
                    for (int n_i = 0; n_i < NT; ++n_i) {
                        unsigned b0, b1;
                        xor_ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (kD / 4) + n_i * 8]);
                        mma16816(acc[0][n_i], af, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (kDyn) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int m = m0 + 16 * j + g + 8 * hr;
            if (m >= M) continue;
            const int tok = m / Group;
            const int h = grp * Group + (m % Group);
            float* dst = part + (((size_t) tok * n_head + h) * gx + split) * (kD + 2);
            if (dh == 0 && c == 0) {
                dst[0] = rmr[hr];
                dst[1] = rlr[hr];
            }
#pragma unroll
            for (int n_i = 0; n_i < kD / 16; ++n_i) {
                const int d = dh * (kD / 2) + n_i * 8 + 2 * c;
                dst[2 + d] = acc2[n_i][2 * hr];
                dst[3 + d] = acc2[n_i][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = g + 8 * hr;
            const int m = m0 + row;
            if (m >= M) continue;
            const int tok = m / Group;
            const int h = grp * Group + (m % Group);
            float* dst = part + (((size_t) tok * n_head + h) * gx + split) * (kD + 2);
            if (warp == 0 && c == 0) {
                dst[0] = st_smem.rm[row];
                dst[1] = st_smem.rl[row];
            }
#pragma unroll
            for (int n_i = 0; n_i < NT; ++n_i) {
                const int d = warp * (kD / 4) + n_i * 8 + 2 * c;
                dst[2 + d] = acc[0][n_i][2 * hr];
                dst[3 + d] = acc[0][n_i][2 * hr + 1];
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(kD)
fdec_xor_ring_merge_kernel(const float* part, int n_head, int gx, const int32_t* pos_dev, long long pos0_host,
                           long long window, long long min_pos, int n_tokens, int causal, float* out,
                           const float* gate_q) {
    strata::kernels::pdl_trigger();
    strata::kernels::pdl_wait();
    const int h = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    const long long p0 = pos_dev ? (long long) (*pos_dev) : pos0_host;
    const long long base = ring_row_base_from(p0, window, min_pos);
    const long long hi_t = causal ? (p0 + tok + 1) : (p0 + n_tokens);
    const long long chunks = (hi_t + kXorChunk - 1) / kXorChunk - base;
    const int used = (int) max(1LL, min((long long) gx, chunks));
    const float* p = part + ((size_t) tok * n_head + h) * gx * (kD + 2);
    const float NEG = xor_neg_inf();
    float m = NEG;
    for (int b = 0; b < used; ++b) {
        const float* pb = p + (size_t) b * (kD + 2);
        if (pb[1] > 0.0f) m = fmaxf(m, pb[0]);
    }
    float l = 0.0f, a = 0.0f;
    if (m != NEG) {
        for (int b = 0; b < used; ++b) {
            const float* pb = p + (size_t) b * (kD + 2);
            if (pb[1] <= 0.0f) continue;
            const float w = exp2f(pb[0] - m);
            l = fmaf(pb[1], w, l);
            a = fmaf(pb[2 + d], w, a);
        }
    }
    float o = l > 0.0f ? (a / l) : 0.0f;
    const size_t out_i = ((size_t) tok * n_head + h) * kD + d;
    if (gate_q) {
        const float gv = gate_q[(((size_t) tok * n_head + h) * 2 + 1) * kD + d];
        o = o / (1.0f + expf(-gv));
    }
    out[out_i] = o;
}

template <int KV_MODE, int NTL, int Group>
bool ensure_fdec_xor_ring_attr(int dev) {
    static std::atomic<int> state[64];
    const int st = state[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    constexpr size_t dyn_bytes = (NTL == 2) ? sizeof(FdecXorRingDynSmem) : 0;
    if constexpr (NTL == 2) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            (size_t) optin < dyn_bytes) {
            cudaGetLastError();
            state[dev].store(-1, std::memory_order_release);
            return false;
        }
        const cudaError_t err = cudaFuncSetAttribute(
            fdec_xor_ring_kernel<KV_MODE, NTL, Group>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) dyn_bytes);
        if (err != cudaSuccess) {
            cudaGetLastError();
            if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated)
                state[dev].store(-1, std::memory_order_release);
            return false;
        }
    }
    cudaFuncSetAttribute(fdec_xor_ring_kernel<KV_MODE, NTL, Group>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();
    state[dev].store(1, std::memory_order_release);
    return true;
}

template <int KV_MODE, int Group>
bool run_dec_xor_ring(const float* q, const void* kc, const uint16_t* ks_ptr, const void* vc, const uint16_t* vs_ptr,
                      const FdecRingParams& p, int n, int dim, int n_head, int kv_heads, float scale, float* scratch,
                      size_t scratch_floats, float* out, const float* gate_q, void* stream, size_t rs = 0) {
    if (dim != kD || n <= 0 || kv_heads <= 0 || n_head != kv_heads * Group || !q || !kc || !vc || !out || p.cap <= 0)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (!fdec_xor_device_sm80(dev)) return false;
    int max_chunks = p.max_chunks;
    if (max_chunks <= 0) {
        if (p.window > 0) max_chunks = (int) ((p.window + n + kXorChunk - 1) / kXorChunk + 1);
        else max_chunks = (int) ((p.cap + kXorChunk - 1) / kXorChunk + 1);
    }
    const int gx = std::max(1, std::min(kRingMaxSplits, max_chunks));
    const size_t need = (size_t) n * (size_t) n_head * (size_t) gx * (size_t) (kD + 2);
    if (scratch_floats < need || !scratch) return false;
    if (!rs) rs = (size_t) kv_heads * (size_t) dim;
    const cudaStream_t s = (cudaStream_t) stream;
    const float scale_log2 = scale * 1.4426950408889634f;
    const int M = n * Group;
    const bool use_ntl2 = (M > 16) && ensure_fdec_xor_ring_attr<KV_MODE, 2, Group>(dev);
    if (use_ntl2) {
        const int z_tiles = (M + 31) / 32;
        const dim3 blocks((unsigned) gx, (unsigned) kv_heads, (unsigned) z_tiles);
        strata::kernels::launch_pdl(fdec_xor_ring_kernel<KV_MODE, 2, Group>, blocks, dim3(128),
                                    sizeof(FdecXorRingDynSmem), s, q, kc, ks_ptr, vc, vs_ptr, p.pos_dev,
                                    (long long) p.pos0, (long long) p.window, (long long) p.min_pos, (long long) p.cap,
                                    max_chunks, n, p.causal ? 1 : 0, p.block ? 1 : 0, n_head, kv_heads, scale_log2,
                                    scratch, rs);
    } else {
        if (!ensure_fdec_xor_ring_attr<KV_MODE, 1, Group>(dev)) return false;
        const int z_tiles = (M + 15) / 16;
        const dim3 blocks((unsigned) gx, (unsigned) kv_heads, (unsigned) z_tiles);
        strata::kernels::launch_pdl(fdec_xor_ring_kernel<KV_MODE, 1, Group>, blocks, dim3(128), 0, s, q, kc, ks_ptr, vc,
                                    vs_ptr, p.pos_dev, (long long) p.pos0, (long long) p.window, (long long) p.min_pos,
                                    (long long) p.cap, max_chunks, n, p.causal ? 1 : 0, p.block ? 1 : 0, n_head,
                                    kv_heads, scale_log2, scratch, rs);
    }
    strata::kernels::launch_pdl(fdec_xor_ring_merge_kernel, dim3((unsigned) n_head, (unsigned) n), dim3(kD), 0, s,
                                scratch, n_head, gx, p.pos_dev, (long long) p.pos0, (long long) p.window,
                                (long long) p.min_pos, n, p.causal ? 1 : 0, out, gate_q);
    ck("decode ring attention xor");
    return true;
}

template <int KV_MODE, int Group>
bool run_dec_xor(const float* q, const void* kc, const uint16_t* ks_ptr, const void* vc, const uint16_t* vs_ptr,
                 int64_t pos, int n, const long long* at, int room, float* out, int dim, int n_head, int kv_heads,
                 float scale, float* scratch, size_t scratch_floats, void* stream, bool whole, float* ml_out,
                 size_t rs = 0, const uint16_t* tree_mask = nullptr) {
    const int rows = (int) (at ? room : pos + n);
    if (n <= 0 || rows <= 0 || !kc || !vc || !fdec_fits(dim, n_head, kv_heads, rows, scratch_floats)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (!fdec_xor_device_sm80(dev)) return false;
    if (!rs) rs = (size_t) kv_heads * dim;
    const int keys = fdec_xor_split_keys(rows, kv_heads, scratch_floats);
    if (keys <= 0) return false;
    const int splits = grid(rows, keys);
    float* ml = scratch + (size_t) splits * kv_heads * kDecRows * kD;
    const cudaStream_t s = (cudaStream_t) stream;
    const float scale_log2 = scale * 1.4426950408889634f;
    constexpr int kDecTokens = kDecRows / Group;
    for (int first = 0; first < n; first += kDecTokens) {
        const int c = std::min(kDecTokens, n - first);
        const dim3 blocks(splits, kv_heads);
        if (c * Group <= 16) {
            if (!ensure_fdec_xor_attr<KV_MODE, 1, Group>(dev)) return false;
            strata::kernels::launch_pdl(fdec_xor_kernel<KV_MODE, 1, Group>, blocks, dim3(128), 0, s,
                                        q, kc, ks_ptr, vc, vs_ptr, (long long) pos, at, first, c, n, whole, n_head,
                                        kv_heads, scale_log2, scratch, ml, rs, keys, tree_mask);
        } else {
            if (!ensure_fdec_xor_attr<KV_MODE, 2, Group>(dev)) return false;
            strata::kernels::launch_pdl(fdec_xor_kernel<KV_MODE, 2, Group>, blocks, dim3(128), sizeof(FdecXorDynSmem), s,
                                        q, kc, ks_ptr, vc, vs_ptr, (long long) pos, at, first, c, n, whole, n_head,
                                        kv_heads, scale_log2, scratch, ml, rs, keys, tree_mask);
        }
        strata::kernels::launch_pdl(fdec_xor_merge_kernel<Group>, dim3(n_head, c), dim3(kD), 0, s,
                                    scratch, ml, out, (long long) pos, at, first, n, whole, n_head, kv_heads, ml_out,
                                    keys);
    }
    ck("decode attention xor");
    return true;
}

template <bool F16, int Group>
bool run_dec(const float* q, const void* kc, const uint16_t* ks, const void* vc, const uint16_t* vs, int64_t pos, int n,
             const long long* at, int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch,
             size_t scratch_floats, void* stream, bool whole, float* ml_out, size_t rs = 0,
             const uint16_t* tree_mask = nullptr) {
    if (fdec_xor_is_on()) {
        if (run_dec_xor<F16 ? 0 : 1, Group>(q, kc, ks, vc, vs, pos, n, at, room, out, dim, n_head, kv_heads, scale,
                                            scratch, scratch_floats, stream, whole, ml_out, rs, tree_mask)) {
            return true;
        }
    }
    const int rows = (int) (at ? room : pos + n);   // a recorded launch is sized for `room` rows
    if (n <= 0 || rows <= 0 || !kc || !vc || !fdec_fits(dim, n_head, kv_heads, rows, scratch_floats)) return false;
    if (!rs) rs = size_t(kv_heads) * dim;
    const int keys = split_keys(rows, kv_heads, scratch_floats), splits = grid(rows, keys);
    float* ml = scratch + (size_t) splits * kv_heads * kDecRows * kD;
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr int kDecTokens = kDecRows / Group;
    for (int first = 0; first < n; first += kDecTokens) {
        const int c = std::min(kDecTokens, n - first);
        const dim3 blocks(splits, kv_heads);
        const auto kernel = c * Group <= 16 ? fdec_kernel<1, F16, Group> : fdec_kernel<2, F16, Group>;
        kernel<<<blocks, kDecWarps * WARP_SIZE, 0, s>>>(q, kc, ks, vc, vs, (long long) pos, at, first, c, n, whole,
                                                        n_head, kv_heads, scale, scratch, ml, rs, keys, tree_mask);
        fdec_merge_kernel<Group><<<dim3(n_head, c), kD, 0, s>>>(scratch, ml, out, (long long) pos, at, first, n, whole,
                                                                n_head, kv_heads, ml_out, keys);
    }
    ck("decode attention");
    return true;
}

}  // namespace

bool fdec_q8(const float* q, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n, const long long* at, int room, float* out,
             int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats, void* stream,
             bool whole, float* ml_out, const uint16_t* tree_mask) {
    // the keys' and the values' rows are one stride apart: a layout either interleaves both or neither
    return kq8.scales && vq8.scales && kq8.rs == vq8.rs &&
           (n_head == 16 * kv_heads
                ? run_dec<false, 16>(q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, pos, n, at, room, out, dim,
                                     n_head, kv_heads, scale, scratch, scratch_floats, stream, whole, ml_out, kq8.rs,
                                     tree_mask)
                : run_dec<false, 8>(q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, pos, n, at, room, out, dim,
                                    n_head, kv_heads, scale, scratch, scratch_floats, stream, whole, ml_out, kq8.rs,
                                    tree_mask));
}

bool fdec_f16(const float* q, const uint16_t* keys, const uint16_t* vals, int64_t pos, int n, const long long* at,
              int room, float* out, int dim, int n_head, int kv_heads, float scale, float* scratch,
              size_t scratch_floats, void* stream, bool whole, float* ml_out, const uint16_t* tree_mask) {
    return n_head == 16 * kv_heads
               ? run_dec<true, 16>(q, keys, nullptr, vals, nullptr, pos, n, at, room, out, dim, n_head, kv_heads,
                                  scale, scratch, scratch_floats, stream, whole, ml_out, 0, tree_mask)
               : run_dec<true, 8>(q, keys, nullptr, vals, nullptr, pos, n, at, room, out, dim, n_head, kv_heads,
                                 scale, scratch, scratch_floats, stream, whole, ml_out, 0, tree_mask);
}

bool fdec_xor_enabled() { return fdec_xor_is_on(); }

void fdec_xor_override(int mode) { g_fdec_xor_override.store(mode, std::memory_order_relaxed); }

void fdec_xor_warmup(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
    }
    if (dev < 0 || dev >= 64 || !fdec_xor_device_sm80(dev)) return;
    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) restore = true;
    }
    // Pre-capture opt-in for 49,664 B dynamic SMEM across all HD=256 XOR decode specializations (#2019).
    (void) ensure_fdec_xor_attr<0, 1, 8>(dev);
    (void) ensure_fdec_xor_attr<0, 2, 8>(dev);
    (void) ensure_fdec_xor_attr<0, 1, 16>(dev);
    (void) ensure_fdec_xor_attr<0, 2, 16>(dev);
    (void) ensure_fdec_xor_attr<1, 1, 8>(dev);
    (void) ensure_fdec_xor_attr<1, 2, 8>(dev);
    (void) ensure_fdec_xor_attr<1, 1, 16>(dev);
    (void) ensure_fdec_xor_attr<1, 2, 16>(dev);
    (void) ensure_fdec_xor_attr<2, 1, 8>(dev);
    (void) ensure_fdec_xor_attr<2, 2, 8>(dev);
    (void) ensure_fdec_xor_attr<2, 1, 16>(dev);
    (void) ensure_fdec_xor_attr<2, 2, 16>(dev);
    (void) ensure_fdec_xor_ring_attr<0, 1, 8>(dev);
    (void) ensure_fdec_xor_ring_attr<0, 2, 8>(dev);
    (void) ensure_fdec_xor_ring_attr<0, 1, 16>(dev);
    (void) ensure_fdec_xor_ring_attr<0, 2, 16>(dev);
    (void) ensure_fdec_xor_ring_attr<1, 1, 8>(dev);
    (void) ensure_fdec_xor_ring_attr<1, 2, 8>(dev);
    (void) ensure_fdec_xor_ring_attr<1, 1, 16>(dev);
    (void) ensure_fdec_xor_ring_attr<1, 2, 16>(dev);
    if (restore) (void) cudaSetDevice(prev);
}

size_t fdec_xor_ring_scratch_floats(int n_head, int n, int max_splits) {
    if (n_head <= 0 || n <= 0) return 0;
    const int gx = std::max(1, std::min(kRingMaxSplits, max_splits));
    return (size_t) n * (size_t) n_head * (size_t) gx * (size_t) (kD + 2);
}

bool fdec_xor_ring_f16(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, const FdecRingParams& p, int n,
                       int dim, int n_head, int kv_heads, float scale, float* scratch, size_t scratch_floats,
                       float* out, const float* gate_q, void* stream) {
    if (!fdec_xor_is_on() || dim != kD || kv_heads <= 0) return false;
    if (n_head == 16 * kv_heads) {
        return run_dec_xor_ring<0, 16>(q, k_ring, nullptr, v_ring, nullptr, p, n, dim, n_head, kv_heads, scale,
                                       scratch, scratch_floats, out, gate_q, stream);
    }
    if (n_head == 8 * kv_heads) {
        return run_dec_xor_ring<0, 8>(q, k_ring, nullptr, v_ring, nullptr, p, n, dim, n_head, kv_heads, scale,
                                      scratch, scratch_floats, out, gate_q, stream);
    }
    return false;
}

bool fdec_xor_ring_q8(const float* q, Kvq8 k_ring, Kvq8 v_ring, const FdecRingParams& p, int n, int dim, int n_head,
                      int kv_heads, float scale, float* scratch, size_t scratch_floats, float* out,
                      const float* gate_q, void* stream) {
    if (!fdec_xor_is_on() || dim != kD || kv_heads <= 0 || !k_ring.codes || !k_ring.scales || !v_ring.codes ||
        !v_ring.scales || k_ring.rs != v_ring.rs)
        return false;
    if (n_head == 16 * kv_heads) {
        return run_dec_xor_ring<1, 16>(q, k_ring.codes, k_ring.scales, v_ring.codes, v_ring.scales, p, n, dim, n_head,
                                       kv_heads, scale, scratch, scratch_floats, out, gate_q, stream, k_ring.rs);
    }
    if (n_head == 8 * kv_heads) {
        return run_dec_xor_ring<1, 8>(q, k_ring.codes, k_ring.scales, v_ring.codes, v_ring.scales, p, n, dim, n_head,
                                      kv_heads, scale, scratch, scratch_floats, out, gate_q, stream, k_ring.rs);
    }
    return false;
}

bool fdec_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                const long long* at, int room, float* out, int dim, int n_head, int kv_heads, float scale,
                float* scratch, size_t scratch_floats, void* stream, bool whole, float* ml_out,
                const uint16_t* tree_mask) {
    if (!fdec_xor_is_on() || !k_nvfp4 || !v_nvfp4) return false;
    return n_head == 16 * kv_heads
               ? run_dec_xor<2, 16>(q, k_nvfp4, nullptr, v_nvfp4, nullptr, pos, n, at, room, out, dim, n_head, kv_heads,
                                    scale, scratch, scratch_floats, stream, whole, ml_out, 0, tree_mask)
               : run_dec_xor<2, 8>(q, k_nvfp4, nullptr, v_nvfp4, nullptr, pos, n, at, room, out, dim, n_head, kv_heads,
                                   scale, scratch, scratch_floats, stream, whole, ml_out, 0, tree_mask);
}

#else

bool fattn_fits(int, int, int, int, size_t) { return false; }

bool fdec_fits(int, int, int, int, size_t) { return false; }

bool fdec_xor_enabled() { return false; }

void fdec_xor_override(int) {}

void fdec_xor_warmup(int) {}

size_t fdec_xor_ring_scratch_floats(int, int, int) { return 0; }

bool fdec_xor_ring_f16(const float*, const uint16_t*, const uint16_t*, const FdecRingParams&, int, int, int, int, float,
                       float*, size_t, float*, const float*, void*) {
    return false;
}

bool fdec_xor_ring_q8(const float*, Kvq8, Kvq8, const FdecRingParams&, int, int, int, int, float, float*, size_t, float*,
                      const float*, void*) {
    return false;
}

bool fdec_nvfp4(const float*, const uint8_t*, const uint8_t*, int64_t, int, const long long*, int, float*, int, int,
                int, float, float*, size_t, void*, bool, float*, const uint16_t*) {
    return false;
}

bool fdec_q8(const float*, Kvq8, Kvq8, int64_t, int, const long long*, int, float*, int, int, int, float, float*, size_t,
             void*, bool, float*, const uint16_t*) {
    return false;
}

bool fdec_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, const long long*, int, float*, int, int, int,
              float, float*, size_t, void*, bool, float*, const uint16_t*) {
    return false;
}

bool fattn_q8(const float*, Kvq8, Kvq8, int64_t, int, float*, int, int, int, float, float*, size_t, void*) {
    return false;
}

bool fattn_f16(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, int, int, int, float, float*,
               size_t, void*) {
    return false;
}

bool fattn_nvfp4(const float*, const uint8_t*, const uint8_t*, int64_t, int, float*, int, int, int, float, float*,
                 size_t, void*) {
    return false;
}

#endif

}  // namespace strata::poly
