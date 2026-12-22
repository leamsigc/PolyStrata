// engine/sycl/src/poly/dev.hpp - what the SYCL kernels of strata-poly share.
//
// The kernels are translations of src/poly/kernels.cu and src/kernels/cuda/*.cu, kept close to the CUDA so that a
// value is summed in the same order (the engine's results are checked against the CUDA build's and llama.cpp's).  A
// CUDA warp is a sub-group of 32 here (Xe2 runs sub-groups of 16 and 32): warp_sum() then adds in the CUDA order.
#pragma once

#include <sycl/sycl.hpp>
// grf_size (blas.cpp, inkling_attend.cpp): sycl.hpp brings it in from oneAPI 2026.2, not in 2026.1 (backends.yml's)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>
#include <cstring>

namespace strata::gpu {
sycl::queue& sycl_queue(void* stream);   // runtime.cpp: the stream's in-order queue (nullptr: the default one)
}

#ifdef __SYCL_DEVICE_ONLY__
// SPV_KHR_integer_dot_product's signed 4x8-bit dot (the last argument 0 is PackedVectorFormat4x8Bit), which IGC emits
// as Xe's dp4a; it does not for the byte unpack and multiply-add form (no dp4a in that kernel's ISA on an Arc B390)
extern SYCL_EXTERNAL int __spirv_SDotKHR(int, int, int);
#endif

namespace strata::sycl_dev {

constexpr int WARP = 32;

// four signed bytes times four signed bytes, summed (CUDA's __dp4a(a, b, 0))
inline int dot4(int a, int b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __spirv_SDotKHR(a, b, 0);
#else
    return int(int8_t(a)) * int(int8_t(b)) + int(int8_t(a >> 8)) * int(int8_t(b >> 8)) +
           int(int8_t(a >> 16)) * int(int8_t(b >> 16)) + int(int8_t(a >> 24)) * int(int8_t(b >> 24));
#endif
}
#define STRATA_SG32 [[sycl::reqd_sub_group_size(32)]]

// The kernels' queue.
struct Q {
    sycl::queue& q;
    template <class R, class K> sycl::event parallel_for(R r, K k) { return q.parallel_for(r, k); }
    template <class F> sycl::event submit(F f) { return q.submit(f); }
};
inline Q q(void* stream) { return Q{strata::gpu::sycl_queue(stream)}; }

// __shfl_xor_sync over the sub-group of 32
template <class T> inline T shfl_xor(T x, int mask) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    return sycl::permute_group_by_xor(sg, x, mask);
}
template <class T> inline T shfl(T x, int lane) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    return sycl::select_from_group(sg, x, lane);
}
inline float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += shfl_xor(x, o);
    return x;
}
// warp_sum() of P values (P a power of two up to 32) at once, each the bits its own warp_sum() call gives: a reduce-scatter whose
// additions are warp_sum()'s own (at each of the first log2(P) levels a lane keeps half of the values and adds its
// partner's share of them, own + partner as warp_sum() does), then warp_sum()'s remaining levels.  P - 1 + 5 - log2(P)
// exchanges instead of 5 P.  On return `col` is the value the lane holds; the lanes with (lane & (WARP / P - 1)) == 0
// hold every value once (P = 32: lane k holds value k).
template <int P> inline float warp_sums(const float* v0, int lane, int& col) {
    float v[P];
#pragma unroll
    for (int k = 0; k < P; ++k) v[k] = v0[k];
    col = 0;
    int o = WARP / 2;
#pragma unroll
    for (int half = P / 2; half >= 1; half /= 2, o >>= 1) {
        const bool up = (lane & o) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k) {
            const float keep = up ? v[half + k] : v[k], send = up ? v[k] : v[half + k];
            v[k] = keep + shfl_xor(send, o);
        }
        col += up ? half : 0;
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += shfl_xor(x, o);
    return x;
}
// The first `cols` (1..8) of acc[] summed over the sub-group, store(j, sum) called once a column (warp_sum()'s bits).
template <int N, class S> inline void warp_sums_store(const float (&acc)[N], int cols, S store) {
    static_assert(N == 8, "warp_sums_store takes the 8 columns of a mmvq accumulator");
    const int lane = (int) sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id();
    int col = 0;
    float s;
    int mask;
    if (cols <= 1) { s = warp_sums<1>(acc, lane, col); mask = WARP - 1; }
    else if (cols <= 2) { s = warp_sums<2>(acc, lane, col); mask = WARP / 2 - 1; }
    else if (cols <= 4) { s = warp_sums<4>(acc, lane, col); mask = WARP / 4 - 1; }
    else { s = warp_sums<8>(acc, lane, col); mask = WARP / 8 - 1; }
    if ((lane & mask) == 0 && col < cols) store(col, s);
}
inline float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = sycl::fmax(x, shfl_xor(x, o));
    return x;
}
inline int lane_id() { return (int) sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id(); }
inline void sync_block(const sycl::nd_item<3>& it) { sycl::group_barrier(it.get_group()); }
inline void sync_block(const sycl::nd_item<1>& it) { sycl::group_barrier(it.get_group()); }

// CUDA's block_sum (kernels.cu): warp sums, then every thread adds the warps' sums in order.  part: a float a warp.
template <class It> inline float block_sum(float x, float* part, const It& it, int threads) {
    x = warp_sum(x);
    const int t = (int) it.get_local_linear_id();
    if ((t & 31) == 0) part[t >> 5] = x;
    sync_block(it);
    float s = 0.0f;
    for (int k = 0; k < threads / WARP; ++k) s += part[k];
    sync_block(it);
    return s;
}

inline float half_to_float(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }
inline uint16_t float_to_half(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }   // round to nearest even
inline float bf16_to_float(uint16_t b) { return sycl::bit_cast<float>(uint32_t(b) << 16); }

// Entry i of an array a kernel captured (a launch's per-row pointers): read with constant indices only.  Indexed at
// run time, the compiler copies the whole array into each work-item's private memory (InkAttnRows' 576 bytes made
// the value and join kernels of a single token take about 1 ms a launch on an Arc B390).
template <class T, int N> inline T pick(const T (&v)[N], int i) {
    T r = v[0];
#pragma unroll
    for (int k = 1; k < N; ++k) r = k == i ? v[k] : r;
    return r;
}

// CUDA's __expf etc. are approximations; the CUDA build of poly uses the full functions (no --use_fast_math) except
// where a kernel says so, and so does this port.
inline float silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// grid helpers: a CUDA launch <<<grid(x, y, z), block(bx, by, bz)>>> as a SYCL nd_range<3>.  SYCL's dimension 2 is
// CUDA's x.
inline sycl::nd_range<3> grid(unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by = 1, unsigned bz = 1) {
    return sycl::nd_range<3>(sycl::range<3>(size_t(gz) * bz, size_t(gy) * by, size_t(gx) * bx), sycl::range<3>(bz, by, bx));
}
struct Cu {   // blockIdx / threadIdx / blockDim / gridDim of a grid() item, CUDA's names
    const sycl::nd_item<3>& it;
    int bx() const { return (int) it.get_group(2); }
    int by() const { return (int) it.get_group(1); }
    int bz() const { return (int) it.get_group(0); }
    int tx() const { return (int) it.get_local_id(2); }
    int ty() const { return (int) it.get_local_id(1); }
    int tz() const { return (int) it.get_local_id(0); }
    int dx() const { return (int) it.get_local_range(2); }
    int dy() const { return (int) it.get_local_range(1); }
    int gx() const { return (int) it.get_group_range(2); }
    int gy() const { return (int) it.get_group_range(1); }
};

// A kernel with 256 registers a thread and sub-groups of 16:
//   q.parallel_for(range, grf256_sg16<sycl::nd_item<N>>(body))
// The kernel properties come from the functor's get(properties_tag); a properties argument to parallel_for is
// deprecated, and next to [[sycl::reqd_sub_group_size]] it warns (-Wignored-attributes).  The body is unchanged.
template <class It, class F> struct Grf256Sg16 {
    F f;
    void operator()(It it) const { f(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ex = sycl::ext::oneapi::experimental;
        return ex::properties{sycl::ext::intel::experimental::grf_size<256>, ex::sub_group_size<16>};
    }
};
template <class It, class F> inline Grf256Sg16<It, F> grf256_sg16(F f) { return {f}; }

}  // namespace strata::sycl_dev
