// metal/src/poly/dflash2_poly.cpp - Native Metal implementation of strata::poly::DFlash2Drafter.
//
// Mirrors engine/src/poly/dflash2_poly.cu 1:1 on Apple Silicon Metal:
//   - Direct HuggingFace config.json + model.safetensors loading with load-time GPU conversion to
//     row-major planar Q8_0 (default), Q4_0, or native BF16.
//   - Zero-copy reuse of target output.weight LM head via strata::kernels::native_mmvq.
//   - Full single-stream Metal ICB graph capture for n_new = 0..8.
#include "dflash2_poly.hpp"
#include "dflash2_ctx_mpp_test.hpp"
#include "dense_a10.hpp"
#include "dflash2_a10_test.hpp"
#include "draft_head_q4.hpp"
#include "qwen4_ple_mtp.hpp"
#include "repack.hpp"

#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "moe_mpp.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

constexpr int kHd = 128;
constexpr int kAttnChunk = 64;

// ============================================================================
// Opt-in Apple10 Metal 4 INT8 Context GEMM (STRATA_METAL_DF2_CTX_MPP, default OFF)
// ============================================================================
// matmul2d<32, 32, 32> int8 -> int32 with zero-barrier simd_shuffle scale broadcast
// and 16 KiB-capped intra-TG K_SG reduction (0 extra VRAM, 0 device atomics).
// Separate Metal 4 library so dflash2.metal stays free of MetalPerformancePrimitives.

std::atomic<int> g_override_df2_ctx_mpp{-1};

bool df2_ctx_mpp_flag_on_impl() noexcept {
    const int ov = g_override_df2_ctx_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_CTX_MPP") == 1);
    return env_on;
}

constexpr const char* kDf2CtxMppLibName = "poly_dflash2_ctx_mpp";

struct Df2CtxMppArgs {
    const void* w_q[3]{};       // int8_t[no[j], ni]
    const void* w_d[3]{};       // half[no[j], ni >> 5]
    void* y[3]{};               // float[ncols, no[j]]
    const void* x_q = nullptr;  // int8_t[ncols, ni]
    const void* x_d = nullptr;  // float[ncols, ni >> 5]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};     // per-matrix prefix sum of ceil(no[j] / 32); tile_off[n_mats] == grid.x
    int32_t n_mats = 1;
    int32_t ni = 0;
    int32_t ncols = 0;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(Df2CtxMppArgs) == 136);

const char* kDf2CtxMppMslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2CtxMppArgs {
    device const int8_t* w_q[3];
    device const half* w_d[3];
    device float* y[3];
    device const int8_t* x_q;
    device const float* x_d;
    uint no[4];
    uint tile_off[4];
    int n_mats;
    int ni;
    int ncols;
    uint pad0;
};
static_assert(sizeof(Df2CtxMppArgs) == 136, "Df2CtxMppArgs size mismatch");

template <int K_SG>
kernel void df2_ctx_mpp_i8_32_32(constant Df2CtxMppArgs& a [[buffer(0)]],
                                 uint3 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(K_SG == 2 || K_SG == 4 || K_SG == 8, "K_SG must be 2, 4, or 8");
    constexpr int TM = 32;
    constexpr int TN = 32;
    constexpr int TK = 32;
    constexpr int CAP = 32;
    constexpr int RED_SLOTS = (K_SG == 8) ? 4 : K_SG;

    int mat = 0;
    for (; mat + 1 < a.n_mats && tg.x >= a.tile_off[mat + 1]; ++mat) {}
    const int n0 = int(tg.x - a.tile_off[mat]) * TN;
    const int cur_no = int(a.no[mat]);
    if (n0 >= cur_no) return;
    const int m0 = int(tg.y) * TM;
    if (m0 >= a.ncols) return;

    const int nb = a.ni >> 5;
    const int b_s = (int(sg) * nb) / K_SG;
    const int b_e = ((int(sg) + 1) * nb) / K_SG;

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(a.x_q), dextents<int32_t, 2>(a.ni, a.ncols));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(a.w_q[mat]), dextents<int32_t, 2>(a.ni, cur_no));
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto tmp = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB0)>, int32_t>();

    const uint16_t cap = tmp.get_capacity();
    device const float* xd = a.x_d;
    device const half* wd = a.w_d[mat];
    const int r_lane = m0 + int(lane);
    const int c_lane = n0 + int(lane);
    const bool vr = (r_lane < a.ncols);
    const bool vc = (c_lane < cur_no);
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    threadgroup float red[RED_SLOTS][TM * TN];
    if (cap <= CAP) {
        ushort row_i[CAP];
        ushort col_i[CAP];
        float acc[CAP];
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            acc[i] = 0.0f;
            if (i < cap && tmp.is_valid_element(i)) {
                const auto ix = tmp.get_multidimensional_index(i);
                row_i[i] = ushort(ix[1]);
                col_i[i] = ushort(ix[0]);
            } else {
                row_i[i] = 0u;
                col_i[i] = 0u;
            }
        }

        for (int b = b_s; b < b_e; ++b) {
            const float xd0 = vr ? xd[ulong(r_lane) * ulong(nb) + ulong(b)] : 0.0f;
            const float wd0 = vc ? float(wd[ulong(c_lane) * ulong(nb) + ulong(b)]) : 0.0f;
            auto mA = tA.slice(b << 5, m0);
            auto mB = tB.slice(b << 5, n0);
            op.run(mA, mB, tmp);
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < CAP; ++i) {
                if (i < cap) {
                    const float sx = simd_shuffle(xd0, row_i[i]);
                    const float sw = simd_shuffle(wd0, col_i[i]);
                    if (tmp.is_valid_element(i)) {
                        acc[i] = fma(float(tmp[i]), sx * sw, acc[i]);
                    }
                }
            }
        }

        if constexpr (K_SG == 8) {
            if (sg < 4u) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < CAP; ++i) {
                    if (i < cap && tmp.is_valid_element(i)) {
                        red[sg][int(row_i[i]) * TN + int(col_i[i])] = acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= 4u) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < CAP; ++i) {
                    if (i < cap && tmp.is_valid_element(i)) {
                        red[sg - 4u][int(row_i[i]) * TN + int(col_i[i])] += acc[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < CAP; ++i) {
                if (i < cap && tmp.is_valid_element(i)) {
                    red[sg][int(row_i[i]) * TN + int(col_i[i])] = acc[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (int it = tid; it < RED_SLOTS * TM * TN; it += NTH) {
            red[it >> 10][it & 1023] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr int PASSES = (K_SG == 8) ? 2 : 1;
        for (int pass = 0; pass < PASSES; ++pass) {
            const bool active = (K_SG != 8) || (pass == 0 ? (sg < 4u) : (sg >= 4u));
            if (active) {
                const uint slot = (K_SG == 8 && pass == 1) ? uint(sg - 4u) : uint(sg);
                for (int b = b_s; b < b_e; ++b) {
                    const float xd0 = vr ? xd[ulong(r_lane) * ulong(nb) + ulong(b)] : 0.0f;
                    const float wd0 = vc ? float(wd[ulong(c_lane) * ulong(nb) + ulong(b)]) : 0.0f;
                    auto mA = tA.slice(b << 5, m0);
                    auto mB = tB.slice(b << 5, n0);
                    op.run(mA, mB, tmp);
                    for (uint16_t i = 0; i < cap; ++i) {
                        const bool v = tmp.is_valid_element(i);
                        ushort rl = 0u;
                        ushort cl = 0u;
                        if (v) {
                            const auto ix = tmp.get_multidimensional_index(i);
                            rl = ushort(ix[1]);
                            cl = ushort(ix[0]);
                        }
                        const float sx = simd_shuffle(xd0, rl);
                        const float sw = simd_shuffle(wd0, cl);
                        if (v) {
                            const int off = int(rl) * TN + int(cl);
                            red[slot][off] = fma(float(tmp[i]), sx * sw, red[slot][off]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int rm = min(TM, a.ncols - m0);
    const int tot = rm * TN;
    device float* y_out = a.y[mat];
    for (int it = tid; it < tot; it += NTH) {
        const int rl = it >> 5;
        const int cl = it & 31;
        const int c = n0 + cl;
        if (c < cur_no) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < RED_SLOTS; ++s) {
                sum += red[s][it];
            }
            y_out[ulong(m0 + rl) * ulong(cur_no) + ulong(c)] = sum;
        }
    }
}

template [[host_name("df2_ctx_mpp_i8_32_32_k2")]]
kernel decltype(df2_ctx_mpp_i8_32_32<2>) df2_ctx_mpp_i8_32_32<2>;
template [[host_name("df2_ctx_mpp_i8_32_32_k4")]]
kernel decltype(df2_ctx_mpp_i8_32_32<4>) df2_ctx_mpp_i8_32_32<4>;
template [[host_name("df2_ctx_mpp_i8_32_32_k8")]]
kernel decltype(df2_ctx_mpp_i8_32_32<8>) df2_ctx_mpp_i8_32_32<8>;
)MSL";

const std::string& df2_ctx_mpp_source_impl() {
    static const std::string src(kDf2CtxMppMslSource);
    return src;
}

bool df2_ctx_mpp_pipe_ok(const char* name, uint32_t need_threads) noexcept {
    try {
        std::string err;
        auto* p = strata::poly::metal_detail::pipeline(kDf2CtxMppLibName, df2_ctx_mpp_source_impl().c_str(),
                                       name, err, /*fast_math=*/true);
        return p != nullptr && gpu::metal::max_threads(p) >= need_threads;
    } catch (...) {
        return false;
    }
}

bool df2_ctx_mpp_pipelines_ready() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    static const bool ok =
        df2_ctx_mpp_pipe_ok("df2_ctx_mpp_i8_32_32_k2", 64u) &&
        df2_ctx_mpp_pipe_ok("df2_ctx_mpp_i8_32_32_k4", 128u) &&
        df2_ctx_mpp_pipe_ok("df2_ctx_mpp_i8_32_32_k8", 256u);
    return ok;
}

bool df2_ctx_mpp_enabled_impl() noexcept {
    return df2_ctx_mpp_flag_on_impl() && metal_detail::hw_topo().is_apple10 &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
           gpu::metal::optimize() && df2_ctx_mpp_pipelines_ready();
}

int select_df2_ctx_mpp_ksg(int n_in, uint32_t total_tiles_32, int ncols) noexcept {
    const int nb = n_in >> 5;
    if (nb < 2 || total_tiles_32 == 0u || ncols <= 0) return 0;
    const uint64_t grid_tgs = uint64_t(total_tiles_32) * uint64_t((ncols + 31) / 32);
    if (grid_tgs >= 400ULL) return 2;
    if (nb >= 8) return 8;
    if (nb >= 4) return 4;
    return 2;
}

bool dispatch_df2_ctx_mpp_q8(const void* const* w_q, const void* const* w_d,
                             const void* x_q, const void* x_d,
                             float* const* ys, const int* n_outs, int n_mats,
                             int n_in, int ncols, int k_sg_override, void* stream) {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp ||
        !gpu::metal::optimize()) return false;
    if (!w_q || !w_d || !x_q || !x_d || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 1 || n_in < 64 || (n_in & 31) != 0) return false;

    const int nb = n_in >> 5;
    Df2CtxMppArgs a{};
    a.x_q = x_q;
    a.x_d = x_d;
    a.n_mats = n_mats;
    a.ni = n_in;
    a.ncols = ncols;
    a.tile_off[0] = 0u;

    const void* ptrs[11]{};
    gpu::metal::Access modes[11]{};
    size_t sizes[11]{};
    size_t nres = 0;

    ptrs[nres] = x_q;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in);
    ptrs[nres] = x_d;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(nb) * 4u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + 31) / 32);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * 2u;
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }

    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    const int k_sg = (k_sg_override > 0) ? k_sg_override
                                         : select_df2_ctx_mpp_ksg(n_in, total_tiles, ncols);
    const char* kname = nullptr;
    if (k_sg == 2) kname = "df2_ctx_mpp_i8_32_32_k2";
    else if (k_sg == 4) kname = "df2_ctx_mpp_i8_32_32_k4";
    else if (k_sg == 8) kname = "df2_ctx_mpp_i8_32_32_k8";
    else return false;

    if (!df2_ctx_mpp_pipelines_ready()) return false;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                    2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in)});
    }

    const uint32_t gy = uint32_t((size_t(ncols) + 31u) / 32u);
    metal_detail::dispatch(kDf2CtxMppLibName, df2_ctx_mpp_source_impl(), kname, a, stream,
                           {total_tiles, gy, 1u}, uint32_t(k_sg * 32),
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}
constexpr int kMaxAttnChunks = 33;
constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;
constexpr int kTopChunkMax = 8192;

struct Df2Args {
    const void* p[14]{};
    int64_t i64[4]{};
    int n[12]{};
    float f[4]{};
};
static_assert(sizeof(Df2Args) == 208);

struct Df2AttnBatchArgs {
    const void* q = nullptr;
    const void* kblk = nullptr;
    const void* vblk = nullptr;
    const void* meta = nullptr;
    void* part = nullptr;
    const void* spec_k = nullptr;
    const void* spec_v = nullptr;
    const void* kring[8]{};
    const void* vring[8]{};
    const void* tag[8]{};
    int32_t ring_slots = 0;
    int32_t window = 0;
    int32_t n_heads = 0;
    int32_t n_kv = 0;
    int32_t q_tiles = 0;
    int32_t n_blk = 0;
    int32_t is_causal = 0;
    int32_t n_spec = 0;
    int32_t n_reqs = 0;
    int32_t meta_stride = 0;
    int32_t s_off = 0;
    int32_t ep_off = 0;
};
static_assert(sizeof(Df2AttnBatchArgs) == 296);

struct Df2KvRingBatchArgs {
    const void* kin = nullptr;
    const void* vin = nullptr;
    const void* gk = nullptr;
    const void* pos = nullptr;
    const void* row_req = nullptr;
    const void* table = nullptr;
    const void* req_epoch = nullptr;
    void* kring[8]{};
    void* vring[8]{};
    void* tag[8]{};
    int32_t slots = 0;
    int32_t heads = 0;
    int32_t n_reqs = 0;
    int32_t epoch_stride = 1;
    int32_t epoch_off = 0;
    float eps = 0.0f;
};
static_assert(sizeof(Df2KvRingBatchArgs) == 272);

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

inline uint32_t grid_div(int64_t n, uint32_t per) {
    return n > 0 ? uint32_t((uint64_t(n) + uint64_t(per) - 1ULL) / uint64_t(per)) : 0u;
}

inline bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

const std::string& df2_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_DFLASH2_SOURCE);
    return src;
}

void run_df2(const char* name, const Df2Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
             gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dflash2", df2_source(), name, a, stream, groups, threads, res);
}

void run_df2_attn_batch(const char* name, const Df2AttnBatchArgs& a, void* stream, gpu::metal::Grid groups,
                        uint32_t threads, gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dflash2", df2_source(), name, a, stream, groups, threads, res);
}

void run_df2_kv_ring_batch(const char* name, const Df2KvRingBatchArgs& a, void* stream, gpu::metal::Grid groups,
                           uint32_t threads, gpu::metal::Resources res) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_dflash2", df2_source(), name, a, stream, groups, threads, res);
}

bool df2_attn_batch_enabled() noexcept {
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_ATTN_BATCH") == 1;
}

bool df2_batch_early_commit_enabled() noexcept {
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_BATCH_EARLY_COMMIT") == 1;
}

// Opt-in / rollback switches for compact draft LM head (private Planar Q6_K, TileQ6K_N8, solo A10 head).
// (STRATA_METAL_DF2_COMPACT_HEAD is resolved inside bind_head() so non-Apple10 keeps 0 extra VRAM by default.)
bool df2_planar_head_enabled() noexcept {
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_PLANAR_HEAD") != 0;
}

bool df2_head_tile_q6k_n8_enabled() noexcept {
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_HEAD_TILE_Q6K_N8") == 1;
}

bool df2_a10_solo_head_enabled() noexcept {
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_A10_SOLO_HEAD") != 0;
}

// ============================================================================
// DFlash2 Turbo Suite opt-in flags & overrides (ALL default OFF = 0)
// ============================================================================
// STRATA_METAL_DF2_SPLITK is a rollback switch inside STRATA_METAL_DF2_A10:
// defaults to 1 when DF2_A10=1, 0 disables Split-K (forces sk=1), and is
// completely inactive when DF2_A10=0.

std::atomic<int> g_override_df2_a10{-1};
std::atomic<int> g_override_df2_splitk{-1};
std::atomic<int> g_override_df2_q8_v2{-1};
std::atomic<int> g_override_df2_conv_vec{-1};
std::atomic<int> g_override_df2_kv_fp16{-1};

bool df2_a10_flag_on() noexcept {
    const int ov = g_override_df2_a10.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_A10") == 1;
}

bool df2_splitk_flag_on() noexcept {
    const int ov = g_override_df2_splitk.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_SPLITK") != 0;
}

int df2_q8_v2_flag_val_impl() noexcept {
    const int ov = g_override_df2_q8_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return (ov == 1) ? 1 : 0;
    return (metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_Q8_V2") == 1) ? 1 : 0;
}

bool df2_conv_vec_enabled_impl() noexcept {
    const int ov = g_override_df2_conv_vec.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    return metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_CONV_VEC") == 1;
}

bool df2_kv_fp16_enabled_impl() noexcept {
    const int ov = g_override_df2_kv_fp16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 1;
    return metal_detail::parse_optional_bool_env("STRATA_POLY_DF2_KV_FP16") == 1;
}

bool df2_conv_rms_vec_eligible(int H, int group, int dyn_stride, const void* xq_out, const void* xd_out,
                               const void* p_x, const void* p_base, const void* p_rw,
                               const void* p_gamma, const void* p_xn, const void* p_xh) noexcept {
    if (H <= 0 || H > 3072 || (H & 31) != 0) return false;
    if (group < 4 || (group & (group - 1)) != 0 || (dyn_stride & 3) != 0) return false;
    const uintptr_t f4_mask =
        reinterpret_cast<uintptr_t>(p_x) | reinterpret_cast<uintptr_t>(p_base) |
        reinterpret_cast<uintptr_t>(p_rw) | reinterpret_cast<uintptr_t>(p_gamma) |
        reinterpret_cast<uintptr_t>(p_xn);
    if ((f4_mask & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(p_xh) & 7u) != 0u) return false;
    if (xq_out != nullptr) {
        if (xd_out == nullptr) return false;
        if (((reinterpret_cast<uintptr_t>(xq_out) | reinterpret_cast<uintptr_t>(xd_out)) & 3u) != 0u) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Apple10 Metal 4 COOP_K4 matmul2d<16, TN, 32> for Split-Planar Q8_0 GEMMs
// ============================================================================
// Compiled ONLY when STRATA_METAL_DF2_A10=1 on Apple10 + optimize. Keeps
// dflash2.metal free of MetalPerformancePrimitives so non-Apple10 builds incur
// 0 extra JIT or VRAM.

constexpr const char* kDf2A10LibName = "poly_dflash2_a10";
constexpr const char* kDf2A10Pipelines[] = {
    "df2_a10_q8_32_k4",
    "df2_a10_q8_16_k4",
    "df2_a10_q8_16_k8",
    "df2_a10_q8_16_k2",
    "df2_a10_q8_16_k2_sk",
    "df2_a10_q8_16_k4_sk",
    "df2_a10_q8_16_k8_sk",
};

constexpr uint32_t kDf2MaxSkTiles = 256u;
constexpr uint32_t kDf2MaxSk      = 4u;
constexpr size_t kDf2PartSkBytes  = size_t(kDf2MaxSkTiles) * size_t(kDf2MaxSk) * 16ULL * 16ULL * 4ULL;  // 1.0 MiB
constexpr size_t kDf2ArriveBytes  = size_t(kDf2MaxSkTiles) * sizeof(uint32_t);                           // 1 KiB
constexpr uint32_t kDf2MaxSkTilesPad = 256u;
constexpr uint32_t kDf2MaxSkPad      = 2u;                                                               // v2 Split-K uses sk=2 only
constexpr uint32_t kDf2ArrivePadStrideU32 = 32u;                                                         // 128B per tile
constexpr size_t kDf2PartSkPadBytes  = size_t(kDf2MaxSkTilesPad) * size_t(kDf2MaxSkPad) * 2ULL * 16ULL * 16ULL * 4ULL;  // 1.0 MiB
constexpr size_t kDf2ArrivePadBytes  = size_t(kDf2MaxSkTilesPad) * size_t(kDf2ArrivePadStrideU32) * sizeof(uint32_t);   // 32 KiB

// Lazy per-stream process-lifetime device scratch for DFlash2 single-dispatch Cross-TG Split-K.
// Mutex-protected per-stream map eliminates ARM64 DCLP races and isolates concurrent streams /
// multiple DFlash2Drafter instances. Guaranteed 0 bytes on non-Apple10 or when STRATA_METAL_DF2_A10=0.
struct Df2A10Scratch {
    struct StreamSlot {
        void* part_sk = nullptr;
        void* tile_arrive = nullptr;
        void* part_sk_pad = nullptr;
        void* tile_arrive_pad = nullptr;
    };
    std::mutex mu;
    std::unordered_map<void*, StreamSlot> slots;
    std::atomic<size_t> alloc_bytes{0};

    ~Df2A10Scratch() {
        bool any = false;
        for (const auto& kv : slots) {
            const StreamSlot& sl = kv.second;
            if (sl.part_sk || sl.tile_arrive || sl.part_sk_pad || sl.tile_arrive_pad) {
                any = true;
                break;
            }
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                const StreamSlot& sl = kv.second;
                if (sl.part_sk) gpu::free_device(sl.part_sk);
                if (sl.tile_arrive) gpu::free_device(sl.tile_arrive);
                if (sl.part_sk_pad) gpu::free_device(sl.part_sk_pad);
                if (sl.tile_arrive_pad) gpu::free_device(sl.tile_arrive_pad);
            }
        }
    }

    static bool zero_init(void* ptr, size_t bytes) noexcept {
        if (void* hv = gpu::host_view(ptr)) {
            std::memset(hv, 0, bytes);
            return true;
        }
        return gpu::memset_device(ptr, 0, bytes) == gpu::kSuccess;
    }

    bool ensure(void* stream, void** out_part, void** out_arrive) {
        std::lock_guard<std::mutex> lk(mu);
        StreamSlot& sl = slots[stream];
        if (sl.part_sk && sl.tile_arrive) {
            *out_part = sl.part_sk;
            *out_arrive = sl.tile_arrive;
            return true;
        }
        void* p_part = nullptr;
        void* p_arr = nullptr;
        const bool ok =
            gpu::malloc_device_raw(&p_part, kDf2PartSkBytes) == gpu::kSuccess &&
            gpu::malloc_device_raw(&p_arr, kDf2ArriveBytes) == gpu::kSuccess &&
            zero_init(p_arr, kDf2ArriveBytes);
        if (!ok) {
            if (p_part) gpu::free_device(p_part);
            if (p_arr) gpu::free_device(p_arr);
            return false;
        }
        sl.part_sk = p_part;
        sl.tile_arrive = p_arr;
        alloc_bytes.fetch_add(kDf2PartSkBytes + kDf2ArriveBytes, std::memory_order_relaxed);
        *out_part = p_part;
        *out_arrive = p_arr;
        return true;
    }

    bool ensure_pad(void* stream, void** out_part, void** out_arrive) {
        std::lock_guard<std::mutex> lk(mu);
        StreamSlot& sl = slots[stream];
        if (sl.part_sk_pad && sl.tile_arrive_pad) {
            *out_part = sl.part_sk_pad;
            *out_arrive = sl.tile_arrive_pad;
            return true;
        }
        void* p_part = nullptr;
        void* p_arr = nullptr;
        const bool ok =
            gpu::malloc_device_raw(&p_part, kDf2PartSkPadBytes) == gpu::kSuccess &&
            gpu::malloc_device_raw(&p_arr, kDf2ArrivePadBytes) == gpu::kSuccess &&
            zero_init(p_arr, kDf2ArrivePadBytes);
        if (!ok) {
            if (p_part) gpu::free_device(p_part);
            if (p_arr) gpu::free_device(p_arr);
            return false;
        }
        sl.part_sk_pad = p_part;
        sl.tile_arrive_pad = p_arr;
        alloc_bytes.fetch_add(kDf2PartSkPadBytes + kDf2ArrivePadBytes, std::memory_order_relaxed);
        *out_part = p_part;
        *out_arrive = p_arr;
        return true;
    }

    bool tile_arrive_all_zero() {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& kv : slots) {
            const StreamSlot& sl = kv.second;
            if (sl.tile_arrive) {
                const auto* hv = static_cast<const uint32_t*>(gpu::host_view(sl.tile_arrive));
                if (!hv) return false;
                for (uint32_t i = 0; i < kDf2MaxSkTiles; ++i) {
                    if (hv[i] != 0u) return false;
                }
            }
            if (sl.tile_arrive_pad) {
                const auto* hv = static_cast<const uint32_t*>(gpu::host_view(sl.tile_arrive_pad));
                if (!hv) return false;
                constexpr size_t n_u32 = kDf2ArrivePadBytes / sizeof(uint32_t);
                for (size_t i = 0; i < n_u32; ++i) {
                    if (hv[i] != 0u) return false;
                }
            }
        }
        return true;
    }
};

Df2A10Scratch& df2_a10_scratch() {
    static Df2A10Scratch s;
    return s;
}

struct Df2A10Args {
    const void* x_h = nullptr;    // half[ncols, ni]
    const void* w_q[3]{};         // int8_t[no[j], ni]
    const void* w_d[3]{};         // half[no[j], ni >> 5]
    void* y[3]{};                 // float[ncols, no[j]]
    void* part_sk = nullptr;      // coherent(device) float[kDf2MaxSkTiles, sk, 16 * 16]
    void* tile_arrive = nullptr;  // atomic_uint[kDf2MaxSkTiles]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};       // prefix sum of ceil(no[j] / TN); tile_off[n_mats] == grid.x
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 1;
    int32_t sk = 1;
};
static_assert(sizeof(Df2A10Args) == 144);

const char* kDf2A10MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2A10Args {
    device void* x_h;
    device void* w_q[3];
    device void* w_d[3];
    device void* y[3];
    coherent(device) device float* part_sk;
    device atomic_uint* tile_arrive;
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int sk;
};
static_assert(sizeof(Df2A10Args) == 144, "Df2A10Args size mismatch");

// COOP_K4 paired 8-weight decoder for split-planar Q8_0 (k % 32 < 16, 4-byte aligned):
// decodes k..k+3 -> a and k+16..k+19 -> b sharing the same 32-element half scale.
static inline void df2_a10_decode_w8(device const char* w_q, device const half* w_d,
                                     int ni, int n_col, int k,
                                     thread half4& a, thread half4& b) {
    const half d = w_d[ulong(n_col) * ulong(ni >> 5) + ulong(k >> 5)];
    device const char4* q4 = reinterpret_cast<device const char4*>(
        w_q + ulong(n_col) * ulong(ni) + ulong(k));
    a = half4(q4[0]) * d;
    b = half4(q4[4]) * d;
}

template <int TN, int K_SG, bool SINGLE_SK>
kernel void df2_a10_q8_coop(constant Df2A10Args& a [[buffer(0)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni >> 5;
    const int k_start = ((split_id * n_blks) / total_splits) * TK;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * TK;

    device const char* w_q = static_cast<device const char*>(a.w_q[j]);
    device const half* w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h), dextents<int32_t, 2>(a.ni, a.ncols));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;
    if constexpr (TN == 16) {
        if (half_cap == 8) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + ix0[1], l0 = ix0[0];
            const int ncol1 = n0 + ix1[1], l1 = ix1[0];
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const ulong nb_u = ulong(n_blks);
            const ulong ni_u = ulong(a.ni);
            const ulong b0 = ulong(k_start >> 5);
            device const char* wq0 = (v0 ? (w_q + ulong(ncol0) * ni_u) : w_q) + ulong(k_start) + ulong(l0);
            device const char* wq1 = (v1 ? (w_q + ulong(ncol1) * ni_u) : w_q) + ulong(k_start) + ulong(l1);
            device const half* wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
            device const half* wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;

            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) {
                    const half d = *wd0;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq0);
                    w0a = half4(q4[0]) * d;
                    w0b = half4(q4[4]) * d;
                }
                if (v1) {
                    const half d = *wd1;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq1);
                    w1a = half4(q4[0]) * d;
                    w1b = half4(q4[4]) * d;
                }
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
                wq0 += 32ul;
                wq1 += 32ul;
                ++wd0;
                ++wd1;
            }
        }
    }
    if (!ran_hoisted) {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) df2_a10_decode_w8(w_q, w_d, a.ni, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = a.ncols * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        const ulong tile_base = ulong(tg.x) * ulong(a.sk) * ulong(TM * TN);
        coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(TM * TN);

        for (int it = tid; it < tot_el; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[tg.x], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[tg.x], 0u, memory_order_relaxed);
        }
    }
}

#define DF2_A10_INST(TN, KSG) \
    template [[host_name("df2_a10_q8_" #TN "_k" #KSG)]] \
    kernel decltype(df2_a10_q8_coop<TN, KSG, false>) df2_a10_q8_coop<TN, KSG, false>;

#define DF2_A10_INST_SK(TN, KSG) \
    template [[host_name("df2_a10_q8_" #TN "_k" #KSG "_sk")]] \
    kernel decltype(df2_a10_q8_coop<TN, KSG, true>) df2_a10_q8_coop<TN, KSG, true>;

DF2_A10_INST(32, 4)
DF2_A10_INST(16, 4)
DF2_A10_INST(16, 8)
DF2_A10_INST(16, 2)
DF2_A10_INST_SK(16, 2)
DF2_A10_INST_SK(16, 4)
DF2_A10_INST_SK(16, 8)

#undef DF2_A10_INST
#undef DF2_A10_INST_SK
)MSL";

const std::string& df2_a10_source_impl() {
    static const std::string src(kDf2A10MslSource);
    return src;
}

bool df2_a10_pipelines_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10) return false;
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = df2_a10_source_impl();
            for (const char* k : kDf2A10Pipelines) {
                if (!strata::poly::metal_detail::pipeline(kDf2A10LibName, src.c_str(), k, err)) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool df2_a10_enabled_impl() noexcept {
    return metal_detail::hw_topo().is_apple10 && gpu::metal::optimize() &&
           df2_a10_flag_on() && metal_detail::coop_k4() && df2_a10_pipelines_ready();
}

struct Df2A10Cfg {
    int tn = 16;
    int k_sg = 2;
    int sk = 1;
};

Df2A10Cfg select_df2_a10_cfg(int n_in, int total_rows, uint32_t total_tiles_16) noexcept {
    if (total_rows >= 10240 && (n_in % (32 * 4)) == 0) return {32, 4, 1};
    if (total_rows >= 4096 && (n_in % (32 * 4)) == 0) return {16, 4, 1};
    if (df2_splitk_flag_on() && total_tiles_16 <= kDf2MaxSkTiles) {
        if (total_rows <= 2048 && n_in >= 8192 && 4u <= kDf2MaxSk && (n_in % (32 * 4 * 4)) == 0) {
            return {16, 4, 4};
        }
        if (total_rows <= 2048 && n_in >= 2048 && 2u <= kDf2MaxSk && (n_in % (32 * 8 * 2)) == 0) {
            return {16, 8, 2};
        }
    }
    if (total_rows <= 3072 && (n_in % (32 * 8)) == 0) return {16, 8, 1};
    if ((n_in % (32 * 4)) == 0) return {16, 4, 1};
    return {16, 2, 1};
}

bool valid_df2_a10_cfg(int tn, int k_sg, int sk) noexcept {
    if (sk < 1 || sk > int(kDf2MaxSk)) return false;
    if (sk == 1) {
        return (tn == 32 && k_sg == 4) || (tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8));
    }
    return tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8);
}

bool dispatch_df2_a10_q8_cfg(const void* const* w_q, const void* const* w_d, const void* x_h,
                             float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                             int tn, int k_sg, int sk, void* stream) {
    if (!df2_a10_enabled_impl()) return false;
    if (!w_q || !w_d || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || ncols < 4 || ncols > 16 || n_in <= 0) return false;
    if (!valid_df2_a10_cfg(tn, k_sg, sk)) return false;
    if ((n_in % (32 * k_sg * sk)) != 0) return false;

    const int nb = n_in >> 5;
    Df2A10Args a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.sk = sk;
    a.tile_off[0] = 0u;

    const void* ptrs[12]{};
    gpu::metal::Access modes[12]{};
    size_t sizes[12]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * 2u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * 2u;
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (sk > 1) {
        if (total_tiles > kDf2MaxSkTiles) return false;
        auto& sc = df2_a10_scratch();
        void* ps = nullptr;
        void* ar = nullptr;
        if (!sc.ensure(stream, &ps, &ar) || !ps || !ar) return false;
        a.part_sk = ps;
        a.tile_arrive = ar;
        ptrs[nres] = ps;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2PartSkBytes;
        ptrs[nres] = ar;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2ArriveBytes;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                    2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in)});
    }

    char kname[48];
    std::snprintf(kname, sizeof kname, "df2_a10_q8_%d_k%d%s", tn, k_sg, (sk > 1) ? "_sk" : "");
    metal_detail::dispatch(kDf2A10LibName, df2_a10_source_impl(), kname, a, stream,
                           {total_tiles, uint32_t(sk), 1u}, uint32_t(k_sg * 32),
                           {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

bool dispatch_df2_a10_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                         float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                         void* stream) {
    if (!n_outs || n_mats < 1 || n_mats > 3 || ncols < 4 || ncols > 16) return false;
    int total_rows = 0;
    uint32_t total_tiles_16 = 0u;
    for (int j = 0; j < n_mats; ++j) {
        if (n_outs[j] <= 0) return false;
        total_rows += n_outs[j];
        total_tiles_16 += uint32_t((n_outs[j] + 15) / 16);
    }
    const Df2A10Cfg cfg = select_df2_a10_cfg(n_in, total_rows, total_tiles_16);
    return dispatch_df2_a10_q8_cfg(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols,
                                   cfg.tn, cfg.k_sg, cfg.sk, stream);
}

// ============================================================================
// Separate Metal 4 library "poly_dflash2_a10_v2" (STRATA_METAL_DF2_Q8_V2)
// ============================================================================
// Compiled with fast_math=true ONLY when STRATA_METAL_DF2_Q8_V2=1 + DF2_A10=1
// on Apple10. Handles M in [17, 32] with cacheline-padded arrival counters.

constexpr const char* kDf2A10V2LibName = "poly_dflash2_a10_v2";

struct Df2A10V2Args {
    const void* x_h = nullptr;    // half[ncols, ni]
    const void* w_q[3]{};         // int8_t[no[j], ni]
    const void* w_d[3]{};         // half[no[j], ni >> 5]
    void* y[3]{};                 // float[ncols, no[j]]
    void* part_sk = nullptr;      // coherent(device) float[kDf2MaxSkTilesPad, 2*kDf2MaxSkPad, 16 * 16] (1.0 MiB)
    void* tile_arrive = nullptr;  // atomic_uint[kDf2MaxSkTilesPad * arrive_stride]
    uint32_t no[4]{};
    uint32_t tile_off[4]{};       // prefix sum of ceil(no[j] / TN); tile_off[n_mats] == grid.x
    int32_t ni = 0;
    int32_t ncols = 0;
    int32_t n_mats = 1;
    int32_t sk = 1;
    uint32_t arrive_stride = kDf2ArrivePadStrideU32;
    uint32_t pad0 = 0u;
};
static_assert(sizeof(Df2A10V2Args) == 152);

const char* kDf2A10V2MslSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Df2A10V2Args {
    device void* x_h;
    device void* w_q[3];
    device void* w_d[3];
    device void* y[3];
    coherent(device) device float* part_sk;
    device atomic_uint* tile_arrive;
    uint no[4];
    uint tile_off[4];
    int ni;
    int ncols;
    int n_mats;
    int sk;
    uint arrive_stride;
    uint pad0;
};
static_assert(sizeof(Df2A10V2Args) == 152, "Df2A10V2Args size mismatch");

static inline void df2_v2_decode_w8(device const char* w_q, device const half* w_d,
                                    int ni, int n_col, int k,
                                    thread half4& a, thread half4& b) {
    const half d = w_d[ulong(n_col) * ulong(ni >> 5) + ulong(k >> 5)];
    device const char4* q4 = reinterpret_cast<device const char4*>(
        w_q + ulong(n_col) * ulong(ni) + ulong(k));
    a = half4(q4[0]) * d;
    b = half4(q4[4]) * d;
}

template <int TN, int K_SG, bool SINGLE_SK>
kernel void df2_a10_q8_coop_pad(constant Df2A10V2Args& a [[buffer(0)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;

    const int r0 = int(tg.z) * TM;
    const int tile_rows = min(TM, a.ncols - r0);
    if (tile_rows <= 0) return;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni >> 5;
    const int k_start = ((split_id * n_blks) / total_splits) * TK;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * TK;

    device const char* w_q = static_cast<device const char*>(a.w_q[j]);
    device const half* w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX(
        static_cast<device half*>(a.x_h) + ulong(r0) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, tile_rows));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA0 = tX.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;
    if constexpr (TN == 16) {
        if (half_cap == 8) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + ix0[1], l0 = ix0[0];
            const int ncol1 = n0 + ix1[1], l1 = ix1[0];
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const ulong nb_u = ulong(n_blks);
            const ulong ni_u = ulong(a.ni);
            const ulong b0 = ulong(k_start >> 5);
            device const char* wq0 = (v0 ? (w_q + ulong(ncol0) * ni_u) : w_q) + ulong(k_start) + ulong(l0);
            device const char* wq1 = (v1 ? (w_q + ulong(ncol1) * ni_u) : w_q) + ulong(k_start) + ulong(l1);
            device const half* wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
            device const half* wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;

            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) {
                    const half d = *wd0;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq0);
                    w0a = half4(q4[0]) * d;
                    w0b = half4(q4[4]) * d;
                }
                if (v1) {
                    const half d = *wd1;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq1);
                    w1a = half4(q4[0]) * d;
                    w1b = half4(q4[4]) * d;
                }
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA = tX.slice(k0, 0);
                op.run(mA, rw, acc);
                wq0 += 32ul;
                wq1 += 32ul;
                ++wd0;
                ++wd1;
            }
        }
    }
    if (!ran_hoisted) {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) df2_v2_decode_w8(w_q, w_d, a.ni, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA = tX.slice(k0, 0);
            op.run(mA, rw, acc);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    acc.store(tRed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el = tile_rows * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        const uint sk_tile = tg.z * a.tile_off[a.n_mats] + tg.x;
        const ulong tile_base = ulong(sk_tile) * ulong(a.sk) * ulong(TM * TN);
        coherent(device) device float* p_slot = a.part_sk + tile_base + ulong(tg.y) * ulong(TM * TN);
        const uint arr_idx = sk_tile * a.arrive_stride;

        for (int it = tid; it < tot_el; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[arr_idx], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base + ulong(s) * ulong(TM * TN) + ulong(it)];
                }
                out_base[ulong(r0 + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[arr_idx], 0u, memory_order_relaxed);
        }
    }
}

template <int TN, int K_SG, bool SINGLE_SK>
kernel void df2_a10_q8_coop_pad_m32(constant Df2A10V2Args& a [[buffer(0)]],
                                    uint3 tg [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 16;
    constexpr int TK = 32;

    int j = 0;
    int n0 = int(tg.x) * TN;
    if (a.n_mats > 1) {
        for (; j + 1 < a.n_mats && tg.x >= a.tile_off[j + 1]; ++j) {}
        n0 = int(tg.x - a.tile_off[j]) * TN;
    }
    const int cur_no = int(a.no[j]);
    if (n0 >= cur_no) return;

    const int tile_rows0 = min(TM, a.ncols);
    const int tile_rows1 = min(TM, a.ncols - TM);
    if (tile_rows0 <= 0 || tile_rows1 <= 0) return;

    threadgroup float red[K_SG][TM * TN];

    const int split_id = int(tg.y) * K_SG + int(sg);
    const int total_splits = a.sk * K_SG;
    const int n_blks = a.ni >> 5;
    const int k_start = ((split_id * n_blks) / total_splits) * TK;
    const int k_end = (((split_id + 1) * n_blks) / total_splits) * TK;

    device const char* w_q = static_cast<device const char*>(a.w_q[j]);
    device const half* w_d = static_cast<device const half*>(a.w_d[j]);

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX0(
        static_cast<device half*>(a.x_h), dextents<int32_t, 2>(a.ni, tile_rows0));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX1(
        static_cast<device half*>(a.x_h) + ulong(TM) * ulong(a.ni),
        dextents<int32_t, 2>(a.ni, tile_rows1));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto mA_init = tX0.slice(0, 0);
    auto acc0 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA_init)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>();

    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            acc1[i] = 0.0f;
        }
    }

    const uint16_t half_cap = rw.get_capacity() / 2;
    bool ran_hoisted = false;
    if constexpr (TN == 16) {
        if (half_cap == 8) {
            ran_hoisted = true;
            const auto ix0 = rw.get_multidimensional_index(uint16_t(0));
            const auto ix1 = rw.get_multidimensional_index(uint16_t(4));
            const int ncol0 = n0 + ix0[1], l0 = ix0[0];
            const int ncol1 = n0 + ix1[1], l1 = ix1[0];
            const bool v0 = (ncol0 < cur_no);
            const bool v1 = (ncol1 < cur_no);
            const ulong nb_u = ulong(n_blks);
            const ulong ni_u = ulong(a.ni);
            const ulong b0 = ulong(k_start >> 5);
            device const char* wq0 = (v0 ? (w_q + ulong(ncol0) * ni_u) : w_q) + ulong(k_start) + ulong(l0);
            device const char* wq1 = (v1 ? (w_q + ulong(ncol1) * ni_u) : w_q) + ulong(k_start) + ulong(l1);
            device const half* wd0 = (v0 ? (w_d + ulong(ncol0) * nb_u) : w_d) + b0;
            device const half* wd1 = (v1 ? (w_d + ulong(ncol1) * nb_u) : w_d) + b0;

            for (int k0 = k_start; k0 < k_end; k0 += TK) {
                half4 w0a = half4(0.0h), w0b = half4(0.0h);
                half4 w1a = half4(0.0h), w1b = half4(0.0h);
                if (v0) {
                    const half d = *wd0;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq0);
                    w0a = half4(q4[0]) * d;
                    w0b = half4(q4[4]) * d;
                }
                if (v1) {
                    const half d = *wd1;
                    device const char4* q4 = reinterpret_cast<device const char4*>(wq1);
                    w1a = half4(q4[0]) * d;
                    w1b = half4(q4[4]) * d;
                }
                rw[0] = w0a.x; rw[1] = w0a.y; rw[2] = w0a.z; rw[3] = w0a.w;
                rw[8] = w0b.x; rw[9] = w0b.y; rw[10] = w0b.z; rw[11] = w0b.w;
                rw[4] = w1a.x; rw[5] = w1a.y; rw[6] = w1a.z; rw[7] = w1a.w;
                rw[12] = w1b.x; rw[13] = w1b.y; rw[14] = w1b.z; rw[15] = w1b.w;
                auto mA0 = tX0.slice(k0, 0);
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA0, rw, acc0);
                op.run(mA1, rw, acc1);
                wq0 += 32ul;
                wq1 += 32ul;
                ++wd0;
                ++wd1;
            }
        }
    } else if constexpr (TN == 32) {
        if (half_cap == 16) {
            ran_hoisted = true;
            const ulong nb_u = ulong(n_blks);
            const ulong ni_u = ulong(a.ni);
            const ulong b0 = ulong(k_start >> 5);
            device const char* wq_p[4];
            device const half* wd_p[4];
            bool vp[4];
#pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                const auto ix = rw.get_multidimensional_index(uint16_t(s * 4));
                const int ncol = n0 + ix[1];
                vp[s] = (ncol < cur_no);
                wq_p[s] = (vp[s] ? (w_q + ulong(ncol) * ni_u) : w_q) + ulong(k_start) + ulong(ix[0]);
                wd_p[s] = (vp[s] ? (w_d + ulong(ncol) * nb_u) : w_d) + b0;
            }
            for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    half4 w0 = half4(0.0h), w1 = half4(0.0h);
                    if (vp[s]) {
                        const half d = *wd_p[s];
                        device const char4* q4 = reinterpret_cast<device const char4*>(wq_p[s]);
                        w0 = half4(q4[0]) * d;
                        w1 = half4(q4[4]) * d;
                    }
                    const uint16_t i = uint16_t(s * 4);
                    rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                    const uint16_t j2 = i + uint16_t(16);
                    rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
                    wq_p[s] += 32ul;
                    ++wd_p[s];
                }
                auto mA0 = tX0.slice(k0, 0);
                auto mA1 = tX1.slice(k0, 0);
                op.run(mA0, rw, acc0);
                op.run(mA1, rw, acc1);
            }
        }
    }
    if (!ran_hoisted) {
        for (int k0 = k_start; k0 < k_end; k0 += TK) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < half_cap; i += 4) {
                const auto ix = rw.get_multidimensional_index(i);
                const int n_col = n0 + ix[1];
                half4 w0 = half4(0.0h), w1 = half4(0.0h);
                if (n_col < cur_no) df2_v2_decode_w8(w_q, w_d, a.ni, n_col, k0 + ix[0], w0, w1);
                rw[i] = w0.x; rw[i + 1] = w0.y; rw[i + 2] = w0.z; rw[i + 3] = w0.w;
                const uint16_t j2 = i + half_cap;
                rw[j2] = w1.x; rw[j2 + 1] = w1.y; rw[j2 + 2] = w1.z; rw[j2 + 3] = w1.w;
            }
            auto mA0 = tX0.slice(k0, 0);
            auto mA1 = tX1.slice(k0, 0);
            op.run(mA0, rw, acc0);
            op.run(mA1, rw, acc1);
        }
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tRed(
        red[sg], dextents<int32_t, 2>(TN, TM));
    device float* out_base = static_cast<device float*>(a.y[j]);
    const int tot_el0 = tile_rows0 * TN;
    const int tot_el1 = tile_rows1 * TN;
    const int tid = int(sg) * 32 + int(lane);
    constexpr int NTH = K_SG * 32;

    if constexpr (!SINGLE_SK) {
        acc0.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el0; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = red[0][it];
#pragma clang loop unroll(full)
                for (int s = 1; s < K_SG; ++s) sum += red[s][it];
                out_base[ulong(TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
    } else {
        threadgroup uint s_arr;
        constexpr ulong kPlane = ulong(TM * TN);
        const ulong tile_base = ulong(tg.x) * ulong(a.sk) * (2ul * kPlane);
        coherent(device) device float* p_slot0 = a.part_sk + tile_base + ulong(tg.y) * (2ul * kPlane);
        coherent(device) device float* p_slot1 = p_slot0 + kPlane;
        const uint arr_idx = tg.x * a.arrive_stride;

        acc0.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el0; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            p_slot0[it] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc1.store(tRed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = tid; it < tot_el1; it += NTH) {
            float sum = red[0][it];
#pragma clang loop unroll(full)
            for (int s = 1; s < K_SG; ++s) sum += red[s][it];
            red[0][it] = sum;
            p_slot1[it] = sum;
        }

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);

        if (tid == 0) {
            s_arr = atomic_fetch_add_explicit(&a.tile_arrive[arr_idx], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (s_arr != uint(a.sk - 1)) return;

        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

        for (int it = tid; it < tot_el0; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = a.part_sk[tile_base + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += a.part_sk[tile_base + ulong(s) * (2ul * kPlane) + ulong(it)];
                }
                out_base[ulong(r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }
        for (int it = tid; it < tot_el1; it += NTH) {
            const int r = it / TN;
            const int f = it - r * TN;
            if (n0 + f < cur_no) {
                float sum = (int(tg.y) == 0) ? red[0][it] : a.part_sk[tile_base + kPlane + ulong(it)];
                for (int s = 1; s < a.sk; ++s) {
                    sum += (s == int(tg.y))
                               ? red[0][it]
                               : a.part_sk[tile_base + ulong(s) * (2ul * kPlane) + kPlane + ulong(it)];
                }
                out_base[ulong(TM + r) * ulong(cur_no) + ulong(n0 + f)] = sum;
            }
        }

        threadgroup_barrier(mem_flags::mem_none);
        if (tid == 0) {
            atomic_store_explicit(&a.tile_arrive[arr_idx], 0u, memory_order_relaxed);
        }
    }
}

template [[host_name("df2_a10_q8_coop_pad_16_k8_sk")]]
kernel decltype(df2_a10_q8_coop_pad<16, 8, true>) df2_a10_q8_coop_pad<16, 8, true>;
template [[host_name("df2_a10_q8_coop_pad_m32_16_k8_sk")]]
kernel decltype(df2_a10_q8_coop_pad_m32<16, 8, true>) df2_a10_q8_coop_pad_m32<16, 8, true>;
template [[host_name("df2_a10_q8_coop_pad_m32_32_k4")]]
kernel decltype(df2_a10_q8_coop_pad_m32<32, 4, false>) df2_a10_q8_coop_pad_m32<32, 4, false>;
)MSL";

const std::string& df2_a10_v2_source_impl() {
    static const std::string src(kDf2A10V2MslSource);
    return src;
}

bool df2_v2_pipe_ok(const char* name, uint32_t need_threads) noexcept {
    try {
        std::string err;
        auto* p = strata::poly::metal_detail::pipeline(kDf2A10V2LibName, df2_a10_v2_source_impl().c_str(),
                                       name, err, /*fast_math=*/true);
        return p != nullptr && gpu::metal::max_threads(p) >= need_threads;
    } catch (...) {
        return false;
    }
}

bool df2_a10_v2_pipelines_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10) return false;
    static const bool ok =
        df2_v2_pipe_ok("df2_a10_q8_coop_pad_16_k8_sk", 256u) &&
        df2_v2_pipe_ok("df2_a10_q8_coop_pad_m32_16_k8_sk", 256u) &&
        df2_v2_pipe_ok("df2_a10_q8_coop_pad_m32_32_k4", 128u);
    return ok;
}

int df2_q8_v2_mode_impl() noexcept {
    if (df2_q8_v2_flag_val_impl() != 1) return 0;
    if (!df2_a10_enabled_impl()) return 0;
    if (!df2_a10_v2_pipelines_ready()) return 0;
    return 1;
}

int df2_a10_q8_v2_max_tile(int mode, int n_in, int total_rows, uint32_t total_tiles_16) noexcept {
    if (mode != 1) return 16;
    if (total_rows >= 10000 && (n_in % 128) == 0) return 32;
    if (total_rows >= 1024 && df2_splitk_flag_on() &&
        total_tiles_16 <= kDf2MaxSkTilesPad && (n_in % 512) == 0) {
        return 32;
    }
    if (total_rows < 1024 && df2_splitk_flag_on() &&
        total_tiles_16 * 2u <= kDf2MaxSkTilesPad && (n_in % 512) == 0) {
        return 32;
    }
    return 16;
}

struct Df2A10V2Plan {
    enum Kind { kNone = 0, kCoopPad = 1, kCoopPadM32 = 2 };
    Kind kind = kNone;
    int tn = 16;
    int k_sg = 8;
    int sk = 2;
};

Df2A10V2Plan df2_a10_q8_v2_select(int mode, int n_in, int total_rows, uint32_t total_tiles_16,
                                  int ncols) noexcept {
    Df2A10V2Plan p{};
    if (mode != 1 || n_in <= 0 || total_rows <= 0 || ncols <= 16 || ncols > 32) return p;

    if (total_rows >= 10000 && (n_in % 128) == 0) {
        return {Df2A10V2Plan::kCoopPadM32, 32, 4, 1};
    }
    if (total_rows >= 1024) {
        if (df2_splitk_flag_on() && total_tiles_16 <= kDf2MaxSkTilesPad && (n_in % 512) == 0) {
            return {Df2A10V2Plan::kCoopPadM32, 16, 8, 2};
        }
        return p;
    }
    if (df2_splitk_flag_on() && total_tiles_16 * 2u <= kDf2MaxSkTilesPad && (n_in % 512) == 0) {
        return {Df2A10V2Plan::kCoopPad, 16, 8, 2};
    }
    return p;
}

bool dispatch_df2_a10_q8_v2_kernel(const void* const* w_q, const void* const* w_d, const void* x_h,
                                   float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                                   int kind, int tn, int k_sg, int sk, void* stream) {
    if (!df2_a10_enabled_impl()) return false;
    if (!w_q || !w_d || !x_h || !ys || !n_outs) return false;
    if (n_mats < 1 || n_mats > 3 || n_in <= 0 || (n_in & 63) != 0) return false;

    const char* kname = nullptr;
    uint32_t m_tiles = 1u;
    if (kind == 0) {
        if (ncols < 4 || ncols > 32) return false;
        if (tn != 16 || k_sg != 8 || sk != int(kDf2MaxSkPad) || (n_in % 512) != 0) return false;
        m_tiles = uint32_t((ncols + 15) / 16);
        kname = "df2_a10_q8_coop_pad_16_k8_sk";
    } else if (kind == 1) {
        if (ncols < 17 || ncols > 32) return false;
        m_tiles = 1u;
        if (tn == 16 && k_sg == 8 && sk == int(kDf2MaxSkPad) && (n_in % 512) == 0) {
            kname = "df2_a10_q8_coop_pad_m32_16_k8_sk";
        } else if (tn == 32 && k_sg == 4 && sk == 1 && (n_in % 128) == 0) {
            kname = "df2_a10_q8_coop_pad_m32_32_k4";
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (!df2_a10_v2_pipelines_ready()) return false;
    const uint32_t threads = uint32_t(k_sg * 32);

    const int nb = n_in >> 5;
    Df2A10V2Args a{};
    a.x_h = x_h;
    a.ni = n_in;
    a.ncols = ncols;
    a.n_mats = n_mats;
    a.sk = sk;
    a.arrive_stride = (sk > 1) ? kDf2ArrivePadStrideU32 : 0u;
    a.tile_off[0] = 0u;

    const void* ptrs[12]{};
    gpu::metal::Access modes[12]{};
    size_t sizes[12]{};
    size_t nres = 0;

    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(ncols) * size_t(n_in) * 2u;

    uint64_t total_w_bytes = 0;
    uint64_t total_rows = 0;
    for (int j = 0; j < n_mats; ++j) {
        if (!w_q[j] || !w_d[j] || !ys[j] || n_outs[j] <= 0) return false;
        a.w_q[j] = w_q[j];
        a.w_d[j] = w_d[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tn - 1) / tn);

        const size_t q_b = size_t(n_outs[j]) * size_t(n_in);
        const size_t d_b = size_t(n_outs[j]) * size_t(nb) * 2u;
        const size_t y_b = size_t(ncols) * size_t(n_outs[j]) * 4u;
        ptrs[nres] = w_q[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = q_b;
        ptrs[nres] = w_d[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = d_b;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_w_bytes += q_b + d_b;
        total_rows += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[n_mats];
    if (total_tiles == 0u) return false;

    if (sk > 1) {
        const uint32_t sk_tiles_needed = total_tiles * m_tiles;
        if (sk != int(kDf2MaxSkPad) || sk_tiles_needed > kDf2MaxSkTilesPad) return false;
        auto& sc = df2_a10_scratch();
        void* ps_pad = nullptr;
        void* ar_pad = nullptr;
        if (!sc.ensure_pad(stream, &ps_pad, &ar_pad) || !ps_pad || !ar_pad) return false;
        a.part_sk = ps_pad;
        a.tile_arrive = ar_pad;
        ptrs[nres] = ps_pad;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2PartSkPadBytes;
        ptrs[nres] = ar_pad;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = kDf2ArrivePadBytes;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, total_w_bytes,
                                    2ULL * uint64_t(ncols) * total_rows * uint64_t(n_in)});
    }

    metal_detail::dispatch(kDf2A10V2LibName, df2_a10_v2_source_impl(), kname, a, stream,
                           {total_tiles, uint32_t(sk), m_tiles}, threads,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

bool dispatch_df2_a10_q8_v2(const void* const* w_q, const void* const* w_d, const void* x_h,
                            float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                            int mode, void* stream) {
    if (!n_outs || n_mats < 1 || n_mats > 3 || mode != 1) return false;
    int total_rows = 0;
    uint32_t total_tiles_16 = 0u;
    for (int j = 0; j < n_mats; ++j) {
        if (n_outs[j] <= 0) return false;
        total_rows += n_outs[j];
        total_tiles_16 += uint32_t((n_outs[j] + 15) / 16);
    }
    const Df2A10V2Plan plan = df2_a10_q8_v2_select(mode, n_in, total_rows, total_tiles_16, ncols);
    if (plan.kind == Df2A10V2Plan::kCoopPad) {
        return dispatch_df2_a10_q8_v2_kernel(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols,
                                             /*kind=*/0, plan.tn, plan.k_sg, plan.sk, stream);
    }
    if (plan.kind == Df2A10V2Plan::kCoopPadM32) {
        return dispatch_df2_a10_q8_v2_kernel(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols,
                                             /*kind=*/1, plan.tn, plan.k_sg, plan.sk, stream);
    }
    return false;
}

// ============================================================================
// Minimal zero-dependency JSON parser for config.json + safetensors header
// ============================================================================

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (i_ != s_.size()) {
            err = "unexpected trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && std::isspace((unsigned char) s_[i_])) ++i_;
    }

    bool parse_str(std::string& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++i_;
        out.clear();
        while (i_ < s_.size() && s_[i_] != '"') {
            if (s_[i_] == '\\') {
                ++i_;
                if (i_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char c = s_[i_++];
                switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i_ + 4 > s_.size()) {
                        err = "short \\u escape";
                        return false;
                    }
                    {
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                        }
                        if (cp < 0x80u) out.push_back((char) cp);
                        else out.push_back('?');
                    }
                    break;
                default: out.push_back(c); break;
                }
            } else {
                out.push_back(s_[i_++]);
            }
        }
        if (i_ >= s_.size()) {
            err = "unterminated string";
            return false;
        }
        ++i_;
        return true;
    }

    bool parse_val(JsonVal& out, std::string& err) {
        skip_ws();
        if (i_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str, err);
        }
        if (c == '{') {
            ++i_;
            out.type = JsonVal::kObj;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k, err)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') {
                    err = "expected ':'";
                    return false;
                }
                ++i_;
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != '}') {
                    err = "expected '}'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (c == '[') {
            ++i_;
            out.type = JsonVal::kArr;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                return true;
            }
            while (true) {
                JsonVal v;
                if (!parse_val(v, err)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    ++i_;
                    continue;
                }
                if (i_ >= s_.size() || s_[i_] != ']') {
                    err = "expected ']'";
                    return false;
                }
                ++i_;
                return true;
            }
        }
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            out.type = JsonVal::kBool;
            out.b = true;
            return true;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            out.type = JsonVal::kBool;
            out.b = false;
            return true;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            out.type = JsonVal::kNull;
            return true;
        }
        const char* start = s_.c_str() + i_;
        char* end = nullptr;
        const double d = std::strtod(start, &end);
        if (end == start) {
            err = "unexpected token in JSON";
            return false;
        }
        out.type = JsonVal::kNum;
        out.num = d;
        char* iend = nullptr;
        const long long iv = std::strtoll(start, &iend, 10);
        out.i64 = (iend == end) ? (int64_t) iv : (int64_t) std::llround(d);
        i_ = (size_t) (end - s_.c_str());
        return true;
    }
};

struct SafeTensorsFile {
    struct Entry {
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t begin = 0, end = 0;
        int64_t elements() const {
            int64_t n = 1;
            for (int64_t d : shape) n *= d;
            return n;
        }
    };
    std::string path;
    uint64_t data_base = 0, file_size = 0;
    std::unordered_map<std::string, Entry> tensors;

    bool open(const std::string& p, std::string& err) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "dflash2_poly: cannot open " + p;
            return false;
        }
        file_size = (uint64_t) f.tellg();
        if (file_size < 16) {
            err = "dflash2_poly: truncated safetensors file " + p;
            return false;
        }
        f.seekg(0);
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || 8 + hdr_len > file_size) {
            err = "dflash2_poly: invalid safetensors header length in " + p;
            return false;
        }
        data_base = 8 + hdr_len;
        std::string hdr((size_t) hdr_len, '\0');
        f.read(hdr.data(), (std::streamsize) hdr_len);
        if (!f) {
            err = "dflash2_poly: truncated safetensors header in " + p;
            return false;
        }
        JsonVal root;
        std::string jerr;
        if (!JsonParser(hdr).parse(root, jerr) || root.type != JsonVal::kObj) {
            err = "dflash2_poly: malformed safetensors JSON (" + jerr + ")";
            return false;
        }
        for (const auto& [k, v] : root.obj) {
            if (k == "__metadata__") continue;
            if (v.type != JsonVal::kObj) continue;
            Entry e;
            const JsonVal* dt = v.get("dtype");
            const JsonVal* sh = v.get("shape");
            const JsonVal* off = v.get("data_offsets");
            if (!dt || dt->type != JsonVal::kStr || !sh || sh->type != JsonVal::kArr || !off ||
                off->type != JsonVal::kArr || off->arr.size() != 2) {
                err = "dflash2_poly: bad tensor metadata for " + k;
                return false;
            }
            e.dtype = dt->str;
            for (const auto& d : sh->arr) e.shape.push_back(d.i64);
            e.begin = (uint64_t) off->arr[0].i64;
            e.end = (uint64_t) off->arr[1].i64;
            if (e.end < e.begin || data_base + e.end > file_size) {
                err = "dflash2_poly: out-of-bounds offset for tensor " + k;
                return false;
            }
            tensors.emplace(k, std::move(e));
        }
        return true;
    }

    const Entry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_into(std::ifstream& f, const Entry& e, std::vector<uint8_t>& buf, std::string& err) const {
        const size_t n = (size_t) (e.end - e.begin);
        buf.resize(n);
        f.seekg((std::streamoff) (data_base + e.begin));
        if (n > 0) f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) n);
        if (!f) {
            err = "dflash2_poly: failed reading tensor payload from " + path;
            return false;
        }
        return true;
    }
};

}  // namespace

// ============================================================================
// DFlash2Drafter::Impl
// ============================================================================

struct DFlash2Drafter::Impl {
    struct MatSlot {
        size_t off = 0;
        int n_out = 0;
        int n_in = 0;
        WeightQuant fmt = WeightQuant::kQ8_0;
    };

    struct LayerWeights {
        MatSlot q_proj, k_proj, v_proj, o_proj;
        MatSlot gate_proj, up_proj, down_proj;
        MatSlot attn_conv_proj, mlp_conv_proj;
        const float* input_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* mlp_conv_base = nullptr;
    };

    struct CtxBatch {
        static constexpr int kB = 256;
        int32_t* pos = nullptr;
        float* rt = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        uint16_t* xh = nullptr;
        size_t xh_elems = 0;
        float* fcy = nullptr;
        float* hctx = nullptr;
        float* kc = nullptr;
        float* vc = nullptr;
    };

    struct RuntimeModeKey {
        bool df2_a10 = false;
        bool df2_splitk = false;
        int df2_q8_v2 = 0;
        bool df2_conv_vec = false;
        bool kv_fp16 = false;
        bool tree16_on = false;
        int tree16_max_nodes = 8;
        bool operator==(const RuntimeModeKey& o) const noexcept {
            return df2_a10 == o.df2_a10 && df2_splitk == o.df2_splitk &&
                   df2_q8_v2 == o.df2_q8_v2 && df2_conv_vec == o.df2_conv_vec &&
                   kv_fp16 == o.kv_fp16 && tree16_on == o.tree16_on &&
                   tree16_max_nodes == o.tree16_max_nodes;
        }
        bool operator!=(const RuntimeModeKey& o) const noexcept { return !(*this == o); }
    };

    Config cfg;
    WeightQuant wquant = WeightQuant::kQ8_0;
    bool cb_q4 = false;
    bool loaded = false;
    bool bound_embed = false;
    bool bound_head = false;
    bool graphs_on = true;
    int device = -1;
    uint64_t vram = 0;
    int ndraft = 7;

    uint8_t* blob = nullptr;
    MatSlot fc_w;
    MatSlot sel_proj_w;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* pred_cb = nullptr;
    const uint16_t* succ_cb = nullptr;
    std::vector<LayerWeights> layers;

    enum class EmbedKind { kNone, kDeviceBuf, kCallback, kHostFn };
    EmbedKind embed_kind = EmbedKind::kNone;
    const void* tok_embd_dev = nullptr;
    uint32_t tok_embd_type = 0;
    int64_t tok_embd_vocab = 0;
    EmbedFn embed_fn;
    HostEmbedFn host_embed_fn;
    float* mask_emb_dev = nullptr;
    float* h_anchor_emb = nullptr;
    float* m_anchor_emb = nullptr;

    const void* head_w = nullptr;
    const void* orig_head_w = nullptr;
    uint32_t head_type = 0;
    int64_t n_dvocab = 0;
    float head_scale = 1.0f;
    bool head_indexed = false;
    bool head_planar_q6k = false;
    bool head_tile_q6k_n8 = false;
    int64_t head_pad_rows = 0;
    int64_t logits_cols = 0;
    int32_t* dvocab = nullptr;
    uint8_t* dhead = nullptr;
    uint16_t* xh_head = nullptr;
    size_t xh_head_elems = 0;
    size_t xh_head_bytes = 0;
    size_t dvocab_bytes = 0;
    size_t dhead_bytes = 0;
    size_t logits_bytes = 0;

    cudaStream_t cs = nullptr;
    cudaStream_t commit_cs = nullptr;
    cudaEvent_t ev_commit_done = nullptr;
    cudaEvent_t ev_a = nullptr;
    cudaEvent_t ev_b = nullptr;
    bool timing = false;
    bool ctx_pending = false;
    bool early_inflight = false;
    bool launched = false;
    Clock::time_point launch_t0{};

    cudaGraphExec_t exec[kMaxRows + 1] = {};
    const float* graph_taps = nullptr;
    cudaGraphExec_t commit_exec[kLandingRows + 1] = {};
    const float* commit_taps = nullptr;
    cudaGraphExec_t fused_exec[kMaxRows + 1] = {};
    const float* fused_taps = nullptr;
    cudaGraphExec_t exec_chain = nullptr;
    int graph_ctx_mpp = 0;
    RuntimeModeKey graph_mode{};
    bool graph_mode_valid = false;
    bool graphs_head_planar_q6k = false;
    bool graphs_head_tile_q6k_n8 = false;
    int64_t graphs_head_pad_rows = 0;
    bool graphs_planar_q6k_tm32_ft1 = false;

    bool head_is_planar_q6k_live() const noexcept {
        if (head_type != 14u || !poly::metal_planar_pack_registry_active()) return false;
        const void* check_w = (head_indexed || head_planar_q6k || head_tile_q6k_n8) ? orig_head_w : head_w;
        return check_w && poly::metal_planar_pack_query(check_w) == poly::PlanarPackFormat::Q6_K_N8;
    }

    void record_graphs_head_state() noexcept {
        graphs_head_planar_q6k = head_is_planar_q6k_live();
        graphs_head_tile_q6k_n8 = head_tile_q6k_n8;
        graphs_head_pad_rows = head_pad_rows;
        graphs_planar_q6k_tm32_ft1 = poly::metal_planar_q6k_tm32_ft1_enabled();
    }

    void invalidate_graphs_if_head_changed() {
        const bool live_planar = head_is_planar_q6k_live();
        const bool cur_ft1 = poly::metal_planar_q6k_tm32_ft1_enabled();
        if (graphs_head_planar_q6k != live_planar ||
            graphs_head_tile_q6k_n8 != head_tile_q6k_n8 ||
            graphs_head_pad_rows != head_pad_rows ||
            graphs_planar_q6k_tm32_ft1 != cur_ft1) {
            if (cs) (void) cudaStreamSynchronize(cs);
            if (commit_cs) (void) cudaStreamSynchronize(commit_cs);
            drop_graphs();
            graphs_head_planar_q6k = live_planar;
            graphs_head_tile_q6k_n8 = head_tile_q6k_n8;
            graphs_head_pad_rows = head_pad_rows;
            graphs_planar_q6k_tm32_ft1 = cur_ft1;
        }
    }

    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;
    int32_t* m_meta = nullptr;
    int32_t* d_cmeta = nullptr;
    int32_t* h_cmeta = nullptr;
    int32_t* m_cmeta = nullptr;
    int32_t* h_out = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;
    int32_t* h_acc = nullptr;
    int32_t* d_acc = nullptr;
    bool tree_on = false;
    float tree_temp = 1.0f;
    float tree_decay = 0.96f;
    int tree_max_width = 4;
    PolyTreeSpec* h_tree = nullptr;
    PolyTreeSpec* d_tree = nullptr;
    bool tree16_on = false;
    int tree16_max_nodes = 8;
    float tree16_temp = 1.0f;
    float tree16_decay = 0.96f;
    int tree16_max_width = 3;
    PolyTreeSpec16* h_tree16 = nullptr;
    PolyTreeSpec16* d_tree16 = nullptr;
    int32_t* d_slot_epochs = nullptr;   // persistent per-slot epochs [kMaxBatchSlots] for race-free async context

    struct SlotKv {
        uint8_t* kring[8] = {};
        uint8_t* vring[8] = {};
        int64_t* tag = nullptr;
        int32_t epoch = 0;
        bool owned = false;
    };

    struct BatchGraphKey {
        int n_reqs = 0;
        int nd = 0;
        uint32_t head_type = 0;
        bool head_indexed = false;
        bool head_planar_q6k = false;
        bool head_tile_q6k_n8 = false;
        int64_t head_pad_rows = 0;
        bool planar_q6k_tm32_ft1 = false;
        bool head_q6k_n8_reg = false;
        int64_t n_dvocab = 0;
        int embed_kind = 0;
        bool kv_fp16 = false;
        bool df2_attn_batch = false;
        bool df2_a10 = false;
        bool dense_a10 = false;
        int df2_q8_v2 = 0;
        bool df2_conv_vec = false;
        bool df2_ctx_mpp = false;
        bool par_sel_head = false;
        bool df2_mini_tree = false;
        int tree_m = 0;
        int slots[kMaxBatchReqs] = {};
        bool operator==(const BatchGraphKey& o) const noexcept {
            if (n_reqs != o.n_reqs || nd != o.nd || head_type != o.head_type ||
                head_indexed != o.head_indexed || head_planar_q6k != o.head_planar_q6k ||
                head_tile_q6k_n8 != o.head_tile_q6k_n8 || head_pad_rows != o.head_pad_rows ||
                planar_q6k_tm32_ft1 != o.planar_q6k_tm32_ft1 || head_q6k_n8_reg != o.head_q6k_n8_reg ||
                n_dvocab != o.n_dvocab || embed_kind != o.embed_kind ||
                kv_fp16 != o.kv_fp16 || df2_attn_batch != o.df2_attn_batch ||
                df2_a10 != o.df2_a10 || dense_a10 != o.dense_a10 ||
                df2_q8_v2 != o.df2_q8_v2 || df2_conv_vec != o.df2_conv_vec ||
                df2_ctx_mpp != o.df2_ctx_mpp || par_sel_head != o.par_sel_head ||
                df2_mini_tree != o.df2_mini_tree || tree_m != o.tree_m)
                return false;
            for (int i = 0; i < n_reqs; ++i) {
                if (slots[i] != o.slots[i]) return false;
            }
            return true;
        }
    };

    struct BatchGraphEntry {
        BatchGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        uint64_t last_use = 0;
    };

    struct BatchCommitGraphKey {
        const float* taps_dev = nullptr;
        int n_reqs = 0;
        int total_ctx = 0;
        bool kv_fp16 = false;
        bool df2_a10 = false;
        int df2_q8_v2 = 0;
        bool df2_ctx_mpp = false;
        int slots[kMaxBatchReqs] = {};
        bool operator==(const BatchCommitGraphKey& o) const noexcept {
            if (taps_dev != o.taps_dev || n_reqs != o.n_reqs || total_ctx != o.total_ctx ||
                kv_fp16 != o.kv_fp16 || df2_a10 != o.df2_a10 ||
                df2_q8_v2 != o.df2_q8_v2 || df2_ctx_mpp != o.df2_ctx_mpp)
                return false;
            for (int i = 0; i < n_reqs; ++i) {
                if (slots[i] != o.slots[i]) return false;
            }
            return true;
        }
    };

    struct BatchCommitGraphEntry {
        BatchCommitGraphKey key{};
        cudaGraphExec_t exec = nullptr;
        uint64_t last_use = 0;
    };

    struct BatchWork {
        static constexpr int kMaxBatchGraphs = 8;
        static constexpr int kMaxBatchCommitGraphs = 32;
        int cap_reqs = 0;
        int64_t logits_cols = 0;
        uint64_t vram_bytes = 0;
        BatchGraphEntry graphs[kMaxBatchGraphs]{};
        uint64_t graph_clock = 0;
        BatchCommitGraphEntry commit_graphs[kMaxBatchCommitGraphs]{};
        uint64_t commit_graph_clock = 0;
        // Mapped host/device metadata
        int32_t* h_ctx_map = nullptr;
        int32_t* d_ctx_map = nullptr;
        int32_t* h_ctx_pos = nullptr;
        int32_t* d_ctx_pos = nullptr;
        int32_t* h_ctx_req = nullptr;
        int32_t* d_ctx_req = nullptr;
        // Lazy dedicated mapped metadata (<= 288 B) for commit_batch_after() on commit_cs
        int32_t* h_bc_pos = nullptr;
        int32_t* d_bc_pos = nullptr;
        int32_t* h_bc_req = nullptr;
        int32_t* d_bc_req = nullptr;
        int32_t* h_bc_ep = nullptr;
        int32_t* d_bc_ep = nullptr;
        int32_t* h_blk_pos = nullptr;
        int32_t* d_blk_pos = nullptr;
        int32_t* h_blk_tok = nullptr;
        int32_t* d_blk_tok = nullptr;
        int32_t* h_slot_meta = nullptr;   // [cap_reqs * 4]: anchor, s, epoch, 0
        int32_t* d_slot_meta = nullptr;
        int32_t* h_out = nullptr;         // [cap_reqs * 32]: 16 toks + 16 probs per req
        int32_t* d_out = nullptr;
        struct MiniTreeParams {
            float tree_temp;
            float depth_decay;
            int32_t tree_m;
            int32_t max_width;
        };
        static_assert(sizeof(MiniTreeParams) == 16);
        PolyTreeSpec* h_mini_trees = nullptr;   // lazy [cap_reqs] mapped host/device (0 B when unused)
        PolyTreeSpec* d_mini_trees = nullptr;
        MiniTreeParams* h_tree_params = nullptr; // lazy [1] mapped host/device (0 B when unused)
        MiniTreeParams* d_tree_params = nullptr;
        float* h_anchors = nullptr;       // [cap_reqs * N] (allocated only for kHostFn)
        float* m_anchors = nullptr;
        // Device scratch
        float* ctx_taps = nullptr;
        float* rt_ctx = nullptr;
        uint8_t* xqc = nullptr;
        float* xdc = nullptr;
        float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
        float* rt_blk = nullptr;
        uint8_t* xqp = nullptr;
        float* xdp = nullptr;
        uint16_t* xh = nullptr;
        size_t xh_elems = 0;
        float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
        float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
        float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
        float *part = nullptr, *fn = nullptr, *fn_mask = nullptr;
        uint8_t* xq_head = nullptr;
        float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
        int32_t* toptok = nullptr;
        uint32_t* topscratch = nullptr;
    };

    float* landing = nullptr;
    float* batch_landing_buf = nullptr;
    uint8_t* kring[8] = {};
    uint8_t* vring[8] = {};
    float* spec_k[8] = {};
    float* spec_v[8] = {};
    bool chain_on = true;
    bool kv_fp16 = false;
    bool graph_attn_batch = false;
    int64_t* tag = nullptr;
    int32_t epoch = 0;
    SlotKv extra_slots[kMaxBatchSlots]{};
    BatchWork* batch_work = nullptr;

    size_t kv_ring_slot_bytes() const noexcept {
        return size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) *
               (kv_fp16 ? sizeof(uint16_t) : sizeof(float));
    }

    float* rope_inv_hi = nullptr;   // [64]
    float* rope_inv_lo = nullptr;   // [64]
    float* rt_ctx = nullptr;        // [kMaxRows * 128]
    float* rt_blk = nullptr;        // rt_ctx + kMaxRows * 128

    uint8_t* xq_head = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    uint16_t* xh_ctx = nullptr;
    uint16_t* xh_blk = nullptr;
    size_t xh_ctx_elems = 0;
    size_t xh_blk_elems = 0;

    float *fcy = nullptr, *hctx = nullptr, *kc = nullptr, *vc = nullptr;
    float *h = nullptr, *xn = nullptr, *xc = nullptr, *dyn = nullptr;
    float *q = nullptr, *qn = nullptr, *k = nullptr, *v = nullptr, *kblk = nullptr;
    float *ao = nullptr, *o = nullptr, *gate = nullptr, *up = nullptr, *swi = nullptr, *mlp = nullptr;
    float *part = nullptr, *fn = nullptr;
    float *logits = nullptr, *topval = nullptr, *hsel = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;

    CtxBatch* ctx_batch = nullptr;

    // Legacy contiguous multi-slot batched DFlash2 rings & scratch (init_slot_rings / draft_slots)
    static constexpr int kMsMaxSlots = 8;
    static constexpr int kMsMaxRings = 16;
    static constexpr int kMsMaxBlkRows = kMsMaxSlots * kMaxRows;     // 64
    static constexpr int kMsMaxHeadRows = kMsMaxSlots * kMaxDrafts;  // 56
    static constexpr int kMsMaxCtxRows = 32;
    int n_rings = 1;
    int32_t max_epoch = 1;
    int32_t ms_slot_epoch[kMsMaxRings] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    bool ms_ready = false;
    int32_t *h_ms_meta = nullptr, *m_ms_meta = nullptr, *d_ms_meta = nullptr;
    int32_t *h_ms_out = nullptr, *ms_out_tok = nullptr;
    float* ms_out_prob = nullptr;
    float *h_ms_anchor_emb = nullptr, *m_ms_anchor_emb = nullptr;
    float *ms_taps_cat = nullptr;
    float *ms_rt_ctx = nullptr, *ms_rt_blk = nullptr;
    uint8_t *ms_xqc = nullptr, *ms_xqp = nullptr, *ms_xq_head = nullptr;
    float *ms_xdc = nullptr, *ms_xdp = nullptr;
    uint16_t *ms_xh_ctx = nullptr, *ms_xh_blk = nullptr;
    size_t ms_xh_ctx_elems = 0, ms_xh_blk_elems = 0;
    float *ms_fcy = nullptr, *ms_hctx = nullptr, *ms_kc = nullptr, *ms_vc = nullptr;
    float *ms_h = nullptr, *ms_xn = nullptr, *ms_xc = nullptr, *ms_dyn = nullptr;
    float *ms_q = nullptr, *ms_qn = nullptr, *ms_k = nullptr, *ms_v = nullptr, *ms_kblk = nullptr;
    float *ms_ao = nullptr, *ms_o = nullptr, *ms_gate = nullptr, *ms_up = nullptr, *ms_swi = nullptr, *ms_mlp = nullptr;
    float *ms_part = nullptr, *ms_fn = nullptr, *ms_mask_fn = nullptr;
    float *ms_logits = nullptr, *ms_topval = nullptr, *ms_hsel = nullptr;
    uint16_t* ms_xh_head = nullptr;
    int32_t* ms_toptok = nullptr;
    uint32_t* ms_topscratch = nullptr;
    size_t ms_logits_bytes = 0;
    cudaGraphExec_t ms_blk_exec[kMsMaxSlots + 1][kMaxDrafts + 1] = {};
    cudaGraphExec_t ms_ctx_exec[kMsMaxCtxRows + 1] = {};

    void drop_ms_graphs() {
        for (int s = 0; s <= kMsMaxSlots; ++s) {
            for (int d = 0; d <= kMaxDrafts; ++d) {
                if (ms_blk_exec[s][d]) {
                    cudaGraphExecDestroy(ms_blk_exec[s][d]);
                    ms_blk_exec[s][d] = nullptr;
                }
            }
        }
        for (int n = 0; n <= kMsMaxCtxRows; ++n) {
            if (ms_ctx_exec[n]) {
                cudaGraphExecDestroy(ms_ctx_exec[n]);
                ms_ctx_exec[n] = nullptr;
            }
        }
    }

    void free_ms_scratch() {
        drop_ms_graphs();
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(d_ms_meta); d_ms_meta = nullptr;
        if (h_ms_meta) { cudaFreeHost(h_ms_meta); h_ms_meta = nullptr; m_ms_meta = nullptr; }
        if (h_ms_out) { cudaFreeHost(h_ms_out); h_ms_out = nullptr; ms_out_tok = nullptr; ms_out_prob = nullptr; }
        if (h_ms_anchor_emb) { cudaFreeHost(h_ms_anchor_emb); h_ms_anchor_emb = nullptr; m_ms_anchor_emb = nullptr; }
        fr(ms_taps_cat); fr(ms_rt_ctx); fr(ms_rt_blk);
        fr(ms_xqc); fr(ms_xqp); fr(ms_xq_head); fr(ms_xdc); fr(ms_xdp);
        fr(ms_xh_ctx); fr(ms_xh_blk);
        fr(ms_fcy); fr(ms_hctx); fr(ms_kc); fr(ms_vc);
        fr(ms_h); fr(ms_xn); fr(ms_xc); fr(ms_dyn);
        fr(ms_q); fr(ms_qn); fr(ms_k); fr(ms_v); fr(ms_kblk);
        fr(ms_ao); fr(ms_o); fr(ms_gate); fr(ms_up); fr(ms_swi); fr(ms_mlp);
        fr(ms_part); fr(ms_fn); fr(ms_mask_fn);
        fr(ms_logits); fr(ms_topval); fr(ms_hsel); fr(ms_xh_head); fr(ms_toptok); fr(ms_topscratch);
        ms_taps_cat = ms_rt_ctx = ms_rt_blk = ms_xdc = ms_xdp = nullptr;
        ms_xqc = ms_xqp = ms_xq_head = nullptr;
        ms_xh_ctx = ms_xh_blk = nullptr;
        ms_xh_ctx_elems = ms_xh_blk_elems = 0;
        ms_fcy = ms_hctx = ms_kc = ms_vc = ms_h = ms_xn = ms_xc = ms_dyn = nullptr;
        ms_q = ms_qn = ms_k = ms_v = ms_kblk = ms_ao = ms_o = ms_gate = ms_up = ms_swi = ms_mlp = nullptr;
        ms_part = ms_fn = ms_mask_fn = ms_logits = ms_topval = ms_hsel = nullptr;
        ms_xh_head = nullptr;
        ms_toptok = nullptr; ms_topscratch = nullptr;
        ms_logits_bytes = 0;
        ms_ready = false;
    }

    void drop_batch_graphs() {
        if (!batch_work) return;
        for (auto& g : batch_work->graphs) {
            if (g.exec) {
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
            g.key = BatchGraphKey{};
            g.last_use = 0;
        }
        batch_work->graph_clock = 0;
        for (auto& g : batch_work->commit_graphs) {
            if (g.exec) {
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
            g.key = BatchCommitGraphKey{};
            g.last_use = 0;
        }
        batch_work->commit_graph_clock = 0;
    }

    void drop_graphs() {
        drop_batch_graphs();
        drop_ms_graphs();
        for (auto& e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        graph_taps = nullptr;
        for (auto& e : commit_exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        commit_taps = nullptr;
        for (auto& e : fused_exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        fused_taps = nullptr;
        if (exec_chain) {
            cudaGraphExecDestroy(exec_chain);
            exec_chain = nullptr;
        }
        graphs_head_planar_q6k = false;
        graphs_head_tile_q6k_n8 = false;
        graphs_head_pad_rows = 0;
        graphs_planar_q6k_tm32_ft1 = false;
    }

    void sync_graph_ctx_mpp() {
        const int cur = (wquant == WeightQuant::kQ8_0 && df2_ctx_mpp_enabled_impl()) ? 1 : 0;
        if (graph_ctx_mpp != cur) {
            if (cs) (void) cudaStreamSynchronize(cs);
            if (commit_cs) (void) cudaStreamSynchronize(commit_cs);
            drop_graphs();
            graph_ctx_mpp = cur;
        }
    }

    void free_ctx_batch() {
        if (!ctx_batch) return;
        auto* cb = ctx_batch;
        ctx_batch = nullptr;
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(cb->pos);
        fr(cb->rt);
        fr(cb->xqc);
        fr(cb->xdc);
        fr(cb->xh);
        fr(cb->fcy);
        fr(cb->hctx);
        fr(cb->kc);
        fr(cb->vc);
        delete cb;
    }

    void free_extra_slots() {
        auto fr = [](void* p) { if (p) cudaFree(p); };
        for (int s = 1; s < kMaxBatchSlots; ++s) {
            if (!extra_slots[s].owned) continue;
            for (int l = 0; l < 8; ++l) {
                fr(extra_slots[s].kring[l]); extra_slots[s].kring[l] = nullptr;
                fr(extra_slots[s].vring[l]); extra_slots[s].vring[l] = nullptr;
            }
            fr(extra_slots[s].tag); extra_slots[s].tag = nullptr;
            extra_slots[s].epoch = 0;
            extra_slots[s].owned = false;
            write_slot_epoch_dev(s);
        }
    }

    void free_batch_work() {
        if (!batch_work) return;
        drop_batch_graphs();
        auto* bw = batch_work;
        batch_work = nullptr;
        if (vram >= bw->vram_bytes) vram -= bw->vram_bytes;
        auto fr = [](void* p) { if (p) cudaFree(p); };
        auto frh = [](void* p) { if (p) cudaFreeHost(p); };
        frh(bw->h_ctx_map);
        frh(bw->h_ctx_pos);
        frh(bw->h_ctx_req);
        frh(bw->h_bc_pos);
        frh(bw->h_bc_req);
        frh(bw->h_bc_ep);
        frh(bw->h_blk_pos);
        frh(bw->h_blk_tok);
        frh(bw->h_slot_meta);
        frh(bw->h_out);
        frh(bw->h_mini_trees);
        frh(bw->h_tree_params);
        frh(bw->h_anchors);
        fr(bw->ctx_taps); fr(bw->rt_ctx); fr(bw->xqc); fr(bw->xdc);
        fr(bw->fcy); fr(bw->hctx); fr(bw->kc); fr(bw->vc);
        fr(bw->rt_blk); fr(bw->xqp); fr(bw->xdp);
        fr(bw->xh); bw->xh = nullptr; bw->xh_elems = 0;
        fr(bw->h); fr(bw->xn); fr(bw->xc); fr(bw->dyn);
        fr(bw->q); fr(bw->qn); fr(bw->k); fr(bw->v); fr(bw->kblk);
        fr(bw->ao); fr(bw->o); fr(bw->gate); fr(bw->up); fr(bw->swi); fr(bw->mlp);
        fr(bw->part); fr(bw->fn); fr(bw->fn_mask);
        fr(bw->xq_head); fr(bw->logits); fr(bw->topval); fr(bw->hsel);
        fr(bw->toptok); fr(bw->topscratch);
        delete bw;
    }

    uint8_t* slot_kring(int slot, int l) { return (slot == 0) ? kring[l] : extra_slots[slot].kring[l]; }
    uint8_t* slot_vring(int slot, int l) { return (slot == 0) ? vring[l] : extra_slots[slot].vring[l]; }
    size_t kv_ring_bytes() const noexcept {
        return size_t(kRing) * size_t(cfg.num_kv_heads) * size_t(kHd) * (kv_fp16 ? sizeof(uint16_t) : sizeof(float));
    }
    int64_t* slot_tag(int slot) { return (slot == 0) ? tag : extra_slots[slot].tag; }
    int32_t& slot_epoch(int slot) { return (slot == 0) ? epoch : extra_slots[slot].epoch; }
    void write_slot_epoch_dev(int slot) {
        if (!d_slot_epochs || slot < 0 || slot >= kMaxBatchSlots) return;
        const int32_t ep = slot_epoch(slot);
        (void) cudaMemcpy(d_slot_epochs + slot, &ep, sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    bool ensure_slot(int slot, std::string& err) {
        if (slot < 0 || slot >= kMaxBatchSlots) {
            err = "dflash2_poly: slot index out of range";
            return false;
        }
        if (slot == 0 || extra_slots[slot].owned) return true;
        SlotKv& sk = extra_slots[slot];
        const size_t ring_bytes = kv_ring_bytes();
        const size_t tag_bytes = size_t(kRing) * sizeof(int64_t);
        size_t added = 0;
        bool ok = (cudaMalloc((void**) &sk.tag, tag_bytes) == cudaSuccess);
        if (ok) added += tag_bytes;
        for (int l = 0; ok && l < cfg.num_layers; ++l) {
            ok = (cudaMalloc((void**) &sk.kring[l], ring_bytes) == cudaSuccess) &&
                 (cudaMalloc((void**) &sk.vring[l], ring_bytes) == cudaSuccess);
            if (ok) added += 2u * ring_bytes;
        }
        if (!ok) {
            for (int l = 0; l < cfg.num_layers; ++l) {
                if (sk.kring[l]) { cudaFree(sk.kring[l]); sk.kring[l] = nullptr; }
                if (sk.vring[l]) { cudaFree(sk.vring[l]); sk.vring[l] = nullptr; }
            }
            if (sk.tag) { cudaFree(sk.tag); sk.tag = nullptr; }
            err = "dflash2_poly: failed allocating KV ring for batch slot " + std::to_string(slot);
            return false;
        }
        cudaMemset(sk.tag, 0xff, tag_bytes);
        for (int l = 0; l < cfg.num_layers; ++l) {
            cudaMemset(sk.kring[l], 0, ring_bytes);
            cudaMemset(sk.vring[l], 0, ring_bytes);
        }
        sk.epoch = 0;
        sk.owned = true;
        write_slot_epoch_dev(slot);
        vram += added;
        return true;
    }

    bool ensure_batch_mini_tree(BatchWork* bw, std::string& err) {
        if (!bw) return false;
        if (!bw->h_mini_trees) {
            void *hd = nullptr, *dd = nullptr;
            if (!alloc_mapped(size_t(bw->cap_reqs) * sizeof(PolyTreeSpec), &hd, &dd)) {
                err = "dflash2_poly: batch mini-tree spec alloc failed";
                return false;
            }
            bw->h_mini_trees = static_cast<PolyTreeSpec*>(hd);
            bw->d_mini_trees = static_cast<PolyTreeSpec*>(dd);
        }
        if (!bw->h_tree_params) {
            void *hd = nullptr, *dd = nullptr;
            if (!alloc_mapped(sizeof(BatchWork::MiniTreeParams), &hd, &dd)) {
                err = "dflash2_poly: batch mini-tree params alloc failed";
                return false;
            }
            bw->h_tree_params = static_cast<BatchWork::MiniTreeParams*>(hd);
            bw->d_tree_params = static_cast<BatchWork::MiniTreeParams*>(dd);
        }
        return true;
    }

    bool ensure_batch_ctx_req(BatchWork* bw, std::string& err) {
        if (!bw) return false;
        if (bw->h_ctx_req && bw->d_ctx_req) return true;
        void *hd = nullptr, *dd = nullptr;
        if (!alloc_mapped(size_t(kBatchLandingRows) * sizeof(int32_t), &hd, &dd)) {
            err = "dflash2_poly: failed allocating batch ctx_req mapped metadata";
            return false;
        }
        bw->h_ctx_req = static_cast<int32_t*>(hd);
        bw->d_ctx_req = static_cast<int32_t*>(dd);
        return true;
    }

    bool ensure_batch_commit_meta(BatchWork* bw, std::string& err) {
        if (!bw) return false;
        if (bw->h_bc_pos && bw->h_bc_req && bw->h_bc_ep) return true;
        auto map_alloc = [](int32_t** hp, int32_t** dp, size_t cnt) -> bool {
            if (*hp) return true;
            void *hd = nullptr, *dd = nullptr;
            if (!alloc_mapped(cnt * sizeof(int32_t), &hd, &dd)) return false;
            *hp = static_cast<int32_t*>(hd);
            *dp = static_cast<int32_t*>(dd);
            return true;
        };
        if (!map_alloc(&bw->h_bc_pos, &bw->d_bc_pos, size_t(kBatchLandingRows)) ||
            !map_alloc(&bw->h_bc_req, &bw->d_bc_req, size_t(kBatchLandingRows)) ||
            !map_alloc(&bw->h_bc_ep, &bw->d_bc_ep, size_t(kMaxBatchReqs))) {
            err = "dflash2_poly: failed allocating batch early-commit mapped metadata";
            return false;
        }
        return true;
    }

    bool ensure_batch_work(int n_reqs, std::string& err) {
        if (n_reqs < 1 || n_reqs > kMaxBatchReqs) {
            err = "dflash2_poly: draft_batch n_reqs out of range";
            return false;
        }
        const int64_t need_logits_cols = (this->logits_cols > 0) ? this->logits_cols : std::max<int64_t>(n_dvocab, 1);
        const bool want_xh = df2_a10_enabled_impl() || poly::metal_dense_a10_enabled() || head_tile_q6k_n8;
        const size_t N = size_t(cfg.hidden_size);
        const size_t I = size_t(cfg.intermediate_size);
        const size_t HQ = size_t(cfg.num_heads) * size_t(kHd);
        const size_t KV = size_t(cfg.num_kv_heads) * size_t(kHd);
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t DYN_R = 2u * size_t(cfg.conv_kernel_size) * (N / size_t(cfg.conv_group_size));
        const size_t R = size_t(cfg.selector_rank);
        const size_t B = size_t(cfg.block_size);
        const size_t cap_ctx = size_t(kBatchLandingRows);
        const size_t max_k_act = std::max({N, I, HQ});
        auto calc_xh_elems = [&](int cap_r) -> size_t {
            const size_t cap_M_r = size_t(cap_r) * B;
            const size_t cap_D_r = size_t(cap_r) * size_t(kMaxDrafts);
            return std::max({cap_M_r * max_k_act, cap_ctx * TAP_N, cap_D_r * N});
        };

        if (batch_work && batch_work->cap_reqs >= n_reqs) {
            if (batch_work->logits_cols < need_logits_cols) {
                if (early_inflight && commit_cs) {
                    (void) cudaStreamSynchronize(commit_cs);
                    early_inflight = false;
                }
                if (cs) cudaStreamSynchronize(cs);
                free_batch_work();
            } else {
                if (embed_kind == EmbedKind::kHostFn && !batch_work->h_anchors) {
                    void *hd = nullptr, *dd = nullptr;
                    const size_t ab = size_t(batch_work->cap_reqs) * N * sizeof(float);
                    if (!alloc_mapped(ab, &hd, &dd)) {
                        err = "dflash2_poly: batch host anchor alloc failed";
                        return false;
                    }
                    batch_work->h_anchors = static_cast<float*>(hd);
                    batch_work->m_anchors = static_cast<float*>(dd);
                }
                if (want_xh && !batch_work->xh) {
                    const size_t xh_el = calc_xh_elems(batch_work->cap_reqs);
                    const size_t xh_bytes = xh_el * sizeof(uint16_t);
                    if (cudaMalloc((void**) &batch_work->xh, xh_bytes) != cudaSuccess) {
                        err = "dflash2_poly: failed allocating BatchWork xh scratch";
                        return false;
                    }
                    batch_work->xh_elems = xh_el;
                    batch_work->vram_bytes += xh_bytes;
                    vram += xh_bytes;
                }
                if (poly::metal_dense_a10_enabled()) poly::warm_dense_a10_pipelines();
                return true;
            }
        }
        if (batch_work) {
            if (early_inflight && commit_cs) {
                (void) cudaStreamSynchronize(commit_cs);
                early_inflight = false;
            }
            if (cs) cudaStreamSynchronize(cs);
            free_batch_work();
        }
        const int cap = std::min(kMaxBatchReqs, std::max(4, n_reqs));
        const int64_t bw_logits_cols = need_logits_cols;
        auto* bw = new BatchWork();
        bw->cap_reqs = cap;
        bw->logits_cols = bw_logits_cols;

        const size_t cap_M = size_t(cap) * B;
        const size_t cap_D = size_t(cap) * size_t(kMaxDrafts);
        const size_t xh_el = calc_xh_elems(cap);
        const size_t gqa = size_t(cfg.num_heads / cfg.num_kv_heads);
        const size_t n_tiles = size_t(cfg.num_kv_heads) * ((gqa + 3u) / 4u);
        const size_t part_per_req = size_t(kMaxAttnChunks) * n_tiles * 32u * 130u;

        auto dev = [&](auto** p, size_t cnt) -> bool {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            const size_t bytes = cnt * sizeof(T);
            if (cudaMalloc((void**) p, bytes) != cudaSuccess) return false;
            bw->vram_bytes += bytes;
            return true;
        };
        auto map_alloc = [&](auto** hp, auto** dp, size_t cnt) -> bool {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*hp)>>;
            void *hd = nullptr, *dd = nullptr;
            if (!alloc_mapped(cnt * sizeof(T), &hd, &dd)) return false;
            *hp = static_cast<T*>(hd);
            *dp = static_cast<T*>(dd);
            return true;
        };

        bool ok =
            map_alloc(&bw->h_ctx_map, &bw->d_ctx_map, cap_ctx) &&
            map_alloc(&bw->h_ctx_pos, &bw->d_ctx_pos, cap_ctx) &&
            map_alloc(&bw->h_blk_pos, &bw->d_blk_pos, cap_M) &&
            map_alloc(&bw->h_blk_tok, &bw->d_blk_tok, cap_M) &&
            map_alloc(&bw->h_slot_meta, &bw->d_slot_meta, size_t(cap) * 4u) &&
            map_alloc(&bw->h_out, &bw->d_out, size_t(cap) * 32u) &&
            (embed_kind != EmbedKind::kHostFn || map_alloc(&bw->h_anchors, &bw->m_anchors, size_t(cap) * N)) &&
            dev(&bw->ctx_taps, cap_ctx * TAP_N) &&
            dev(&bw->rt_ctx, cap_ctx * 128u) &&
            dev(&bw->xqc, cap_ctx * TAP_N + 4096u) &&
            dev(&bw->xdc, cap_ctx * (TAP_N / 32u) + 64u) &&
            dev(&bw->fcy, cap_ctx * N) &&
            dev(&bw->hctx, cap_ctx * N) &&
            dev(&bw->kc, cap_ctx * KV) &&
            dev(&bw->vc, cap_ctx * KV) &&
            dev(&bw->rt_blk, cap_M * 128u) &&
            dev(&bw->xqp, cap_M * max_k_act + 4096u) &&
            dev(&bw->xdp, cap_M * (max_k_act / 32u) + 64u) &&
            (!want_xh || dev(&bw->xh, xh_el)) &&
            dev(&bw->h, cap_M * N) &&
            dev(&bw->xn, cap_M * N) &&
            dev(&bw->xc, cap_M * N) &&
            dev(&bw->dyn, cap_M * DYN_R) &&
            dev(&bw->q, cap_M * HQ) &&
            dev(&bw->qn, cap_M * HQ) &&
            dev(&bw->k, cap_M * KV) &&
            dev(&bw->v, cap_M * KV) &&
            dev(&bw->kblk, cap_M * KV) &&
            dev(&bw->ao, cap_M * HQ) &&
            dev(&bw->o, cap_M * N) &&
            dev(&bw->gate, cap_M * I) &&
            dev(&bw->up, cap_M * I) &&
            dev(&bw->swi, cap_M * I) &&
            dev(&bw->mlp, cap_M * N) &&
            dev(&bw->part, size_t(cap) * part_per_req) &&
            dev(&bw->fn, cap_M * N) &&
            dev(&bw->fn_mask, cap_D * N) &&
            dev(&bw->xq_head, kernels::native_q8_1_bytes((int) N, (int) cap_D) + 4096u) &&
            dev(&bw->logits, cap_D * size_t(bw_logits_cols)) &&
            dev(&bw->topscratch, cap_D * size_t(kTopBlocks) * size_t(kTopK) * 2u) &&
            dev(&bw->topval, cap_D * size_t(kTopK)) &&
            dev(&bw->toptok, cap_D * size_t(kTopK)) &&
            dev(&bw->hsel, cap_D * R);

        if (!ok) {
            batch_work = bw;
            vram += bw->vram_bytes;
            free_batch_work();
            err = "dflash2_poly: failed allocating BatchWork scratch";
            return false;
        }
        if (want_xh) bw->xh_elems = xh_el;
        vram += bw->vram_bytes;
        batch_work = bw;
        if (poly::metal_dense_a10_enabled()) poly::warm_dense_a10_pipelines();
        return true;
    }

    bool draft_batch_impl(DFlash2Drafter& self, const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                          bool mini_tree, int tree_m, int max_width, float tree_temp, float depth_decay,
                          int32_t* drafts_out, float* probs_out, int stride_drafts,
                          int* counts_out, PolyTreeSpec* trees_out, std::string& err,
                          int max_drafts_override);

    void release_all() {
        if (device < 0) return;
        if (commit_cs) cudaStreamSynchronize(commit_cs);
        early_inflight = false;
        if (cs) cudaStreamSynchronize(cs);
        ctx_pending = false;
        launched = false;
        drop_graphs();
        graph_ctx_mpp = 0;
        free_ms_scratch();
        free_ctx_batch();
        free_batch_work();
        free_extra_slots();
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(blob); blob = nullptr;
        fr(mask_emb_dev); mask_emb_dev = nullptr;
        if (h_anchor_emb) { cudaFreeHost(h_anchor_emb); h_anchor_emb = nullptr; m_anchor_emb = nullptr; }
        fr(dvocab); dvocab = nullptr;
        fr(dhead); dhead = nullptr;
        fr(xh_head); xh_head = nullptr;
        xh_head_elems = 0;
        xh_head_bytes = 0;
        orig_head_w = nullptr;
        head_planar_q6k = false;
        head_tile_q6k_n8 = false;
        head_pad_rows = 0;
        logits_cols = 0;
        fr(d_meta); d_meta = nullptr;
        if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; m_meta = nullptr; }
        fr(d_cmeta); d_cmeta = nullptr;
        if (h_cmeta) { cudaFreeHost(h_cmeta); h_cmeta = nullptr; m_cmeta = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; out_tok = nullptr; out_prob = nullptr; }
        if (h_acc) { cudaFreeHost(h_acc); h_acc = nullptr; d_acc = nullptr; }
        if (h_tree) { cudaFreeHost(h_tree); h_tree = nullptr; d_tree = nullptr; }
        if (h_tree16) { cudaFreeHost(h_tree16); h_tree16 = nullptr; d_tree16 = nullptr; }
        fr(d_slot_epochs); d_slot_epochs = nullptr;
        fr(landing); landing = nullptr;
        fr(batch_landing_buf); batch_landing_buf = nullptr;
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]); kring[l] = nullptr;
            fr(vring[l]); vring[l] = nullptr;
            fr(spec_k[l]); spec_k[l] = nullptr;
            fr(spec_v[l]); spec_v[l] = nullptr;
        }
        fr(tag); tag = nullptr;
        fr(rope_inv_hi); rope_inv_hi = nullptr;
        fr(rope_inv_lo); rope_inv_lo = nullptr;
        fr(rt_ctx); rt_ctx = nullptr; rt_blk = nullptr;
        fr(xq_head); xq_head = nullptr;
        fr(xqp); xqp = nullptr;
        fr(xdp); xdp = nullptr;
        fr(xqc); xqc = nullptr;
        fr(xdc); xdc = nullptr;
        fr(xh_ctx); xh_ctx = nullptr; xh_ctx_elems = 0;
        fr(xh_blk); xh_blk = nullptr; xh_blk_elems = 0;
        fr(fcy); fr(hctx); fr(kc); fr(vc);
        fr(h); fr(xn); fr(xc); fr(dyn);
        fr(q); fr(qn); fr(k); fr(v); fr(kblk);
        fr(ao); fr(o); fr(gate); fr(up); fr(swi); fr(mlp);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel);
        fr(toptok); fr(topscratch);
        fcy = hctx = kc = vc = h = xn = xc = dyn = q = qn = k = v = kblk = ao = o = gate = up = swi = mlp = part = fn =
            logits = topval = hsel = nullptr;
        toptok = nullptr;
        topscratch = nullptr;
        if (commit_cs) { cudaStreamDestroy(commit_cs); commit_cs = nullptr; }
        if (ev_commit_done) { cudaEventDestroy(ev_commit_done); ev_commit_done = nullptr; }
        if (cs) { cudaStreamDestroy(cs); cs = nullptr; }
        if (ev_a) { cudaEventDestroy(ev_a); ev_a = nullptr; }
        if (ev_b) { cudaEventDestroy(ev_b); ev_b = nullptr; }
        loaded = false;
        bound_embed = false;
        bound_head = false;
        dvocab_bytes = 0;
        dhead_bytes = 0;
        logits_bytes = 0;
        device = -1;
        vram = 0;
        kv_fp16 = false;
        graph_attn_batch = false;
        graph_mode = RuntimeModeKey{};
        graph_mode_valid = false;
        n_rings = 1;
        max_epoch = 1;
        for (int i = 0; i < kMsMaxRings; ++i) ms_slot_epoch[i] = 1;
    }

    ~Impl() { release_all(); }

    void launch_copy_meta_pair(int32_t* dst, const int32_t* src, cudaStream_t st) {
        Df2Args a;
        a.p[0] = dst;
        a.p[1] = src;
        a.n[0] = 32;
        const gpu::metal::Access modes[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[2] = {128, 128};
        run_df2("df2_copy_i32", a, st, {1, 1, 1}, 32, {a.p, 2, true, nullptr, modes, sizes});
    }

    void launch_copy_meta(cudaStream_t st) { launch_copy_meta_pair(d_meta, m_meta, st); }
    void launch_copy_cmeta(cudaStream_t st) { launch_copy_meta_pair(d_cmeta, m_cmeta, st); }

    void launch_rope_table(const int32_t* pos_dev, int rows, float* table_dev, cudaStream_t st) {
        Df2Args a;
        a.p[0] = pos_dev;
        a.p[1] = rope_inv_hi;
        a.p[2] = rope_inv_lo;
        a.p[3] = table_dev;
        a.n[0] = rows;
        const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[4] = {size_t(rows) * 4u, 256u, 256u, size_t(rows) * 128u * 4u};
        run_df2("df2_rope_table", a, st, {uint32_t(rows), 1, 1}, 64, {a.p, 4, true, nullptr, modes, sizes});
    }

    RuntimeModeKey current_runtime_mode() const noexcept {
        RuntimeModeKey k{};
        k.df2_a10 = (wquant == WeightQuant::kQ8_0) && df2_a10_enabled_impl();
        k.df2_splitk = k.df2_a10 && df2_splitk_flag_on();
        k.df2_q8_v2 = k.df2_a10 ? df2_q8_v2_mode_impl() : 0;
        k.df2_conv_vec = df2_conv_vec_enabled_impl();
        k.kv_fp16 = kv_fp16;
        k.tree16_on = tree16_on && d_tree16 != nullptr;
        k.tree16_max_nodes = k.tree16_on ? tree16_max_nodes : 0;
        return k;
    }

    bool ensure_xh_solo() {
        if (wquant != WeightQuant::kQ8_0 || !df2_a10_enabled_impl()) return false;
        if (xh_ctx && xh_blk) return true;
        const size_t N = size_t(cfg.hidden_size);
        const size_t I = size_t(cfg.intermediate_size);
        const size_t HQ = size_t(cfg.num_heads) * size_t(kHd);
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t max_k_act = std::max({TAP_N, I, HQ, N});
        const size_t ctx_el = size_t(kLandingRows) * TAP_N;
        const size_t blk_el = size_t(kMaxRows) * max_k_act;
        if (!xh_ctx) {
            if (cudaMalloc((void**) &xh_ctx, ctx_el * sizeof(uint16_t)) != cudaSuccess) return false;
            xh_ctx_elems = ctx_el;
            vram += ctx_el * sizeof(uint16_t);
        }
        if (!xh_blk) {
            if (cudaMalloc((void**) &xh_blk, blk_el * sizeof(uint16_t)) != cudaSuccess) return false;
            xh_blk_elems = blk_el;
            vram += blk_el * sizeof(uint16_t);
        }
        return true;
    }

    bool ensure_xh_ms() {
        if (wquant != WeightQuant::kQ8_0 || !df2_a10_enabled_impl()) return false;
        if (ms_xh_ctx && ms_xh_blk) return true;
        const size_t N = size_t(cfg.hidden_size);
        const size_t I = size_t(cfg.intermediate_size);
        const size_t HQ = size_t(cfg.num_heads) * size_t(kHd);
        const size_t TAP_N = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t x_max = std::max({N, I, HQ});
        const size_t ctx_el = size_t(kMsMaxCtxRows) * TAP_N;
        const size_t blk_el = size_t(kMsMaxBlkRows) * x_max;
        if (!ms_xh_ctx) {
            if (cudaMalloc((void**) &ms_xh_ctx, ctx_el * sizeof(uint16_t)) != cudaSuccess) return false;
            ms_xh_ctx_elems = ctx_el;
        }
        if (!ms_xh_blk) {
            if (cudaMalloc((void**) &ms_xh_blk, blk_el * sizeof(uint16_t)) != cudaSuccess) return false;
            ms_xh_blk_elems = blk_el;
        }
        return true;
    }

    bool ensure_ctx_batch_xh(CtxBatch* cb) {
        if (!cb || wquant != WeightQuant::kQ8_0 || !df2_a10_enabled_impl()) return false;
        if (cb->xh) return true;
        const size_t N = size_t(cfg.hidden_size);
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t el = size_t(CtxBatch::kB) * tap_n;
        if (cudaMalloc((void**) &cb->xh, el * sizeof(uint16_t)) != cudaSuccess) return false;
        cb->xh_elems = el;
        return true;
    }

    void sync_runtime_mode() {
        const RuntimeModeKey cur = current_runtime_mode();
        if (!graph_mode_valid || graph_mode != cur) {
            if (commit_cs) (void) cudaStreamSynchronize(commit_cs);
            early_inflight = false;
            if (cs) (void) cudaStreamSynchronize(cs);
            ctx_pending = false;
            drop_graphs();
            graph_mode = cur;
            graph_mode_valid = true;
        }
        if (cur.df2_a10) {
            (void) ensure_xh_solo();
            if (ms_ready) (void) ensure_xh_ms();
        }
    }

    bool can_a10_gemm(int ncols, int n_in, const uint16_t* xh_buf, size_t xh_cap) const noexcept {
        return xh_buf != nullptr && wquant == WeightQuant::kQ8_0 &&
               ncols >= 4 && (n_in & 63) == 0 && df2_a10_enabled_impl() &&
               size_t(ncols) * size_t(n_in) <= xh_cap;
    }

    void launch_f32_to_half(const float* src, uint16_t* dst, int64_t total, cudaStream_t st) {
        if (total <= 0) return;
        const bool vec4 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) &&
                          ((total & 3) == 0);
        Df2Args a;
        a.p[0] = src;
        a.p[1] = dst;
        a.i64[0] = total;
        a.n[0] = vec4 ? 1 : 0;
        const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[2] = {size_t(total) * 4u, size_t(total) * 2u};
        const int64_t items = vec4 ? (total >> 2) : total;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, sizes[0] + sizes[1], 0ULL});
        }
        run_df2("df2_f32_to_half", a, st, {grid_div(items, 256u), 1, 1}, 256,
                {a.p, 2, true, nullptr, modes, sizes});
    }

    void launch_quant_rows(const float* x, int K, uint8_t* xq, float* xd, int ncols, cudaStream_t st) {
        Df2Args a;
        a.p[0] = x;
        a.p[1] = xq;
        a.p[2] = xd;
        a.n[0] = K;
        const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[3] = {size_t(ncols) * size_t(K) * 4u, size_t(ncols) * size_t(K),
                                 size_t(ncols) * size_t(K >> 5) * 4u};
        run_df2("df2_quant_rows", a, st, {grid_div(K >> 5, 8), uint32_t(ncols), 1}, 256,
                {a.p, 3, true, nullptr, modes, sizes});
    }

    void launch_rms_quant(const float* hin, const float* gamma, float* xn_out, int N, float eps,
                          uint8_t* xq_out, float* xd_out, int ncols, cudaStream_t st,
                          uint16_t* xh_out = nullptr) {
        Df2Args a;
        a.p[0] = hin;
        a.p[1] = gamma;
        a.p[2] = xn_out;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.p[5] = xh_out;
        a.n[0] = N;
        a.f[0] = eps;
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {size_t(ncols) * size_t(N) * 4u, size_t(N) * 4u,
                                 xn_out ? size_t(ncols) * size_t(N) * 4u : 0u,
                                 xq_out ? size_t(ncols) * size_t(N) : 0u,
                                 xd_out ? size_t(ncols) * size_t(N >> 5) * 4u : 0u,
                                 xh_out ? size_t(ncols) * size_t(N) * 2u : 0u};
        run_df2("df2_rms_quant", a, st, {uint32_t(ncols), 1, 1}, 256,
                {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
    }

    void launch_conv_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                           int H, int group, float* xc_out, uint8_t* xq_out, float* xd_out, int B, cudaStream_t st,
                           int blk_len = 0, uint16_t* xh_out = nullptr) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = xc_out;
        a.p[4] = xq_out;
        a.p[5] = xd_out;
        a.p[6] = xh_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        a.n[3] = blk_len;
        const gpu::metal::Access modes[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W};
        const size_t sizes[7] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u,
                                 xc_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u,
                                 xh_out ? size_t(B) * size_t(H) * 2u : 0u};
        run_df2("df2_conv_quant", a, st, {grid_div(H >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, xh_out ? 7u : 6u, true, nullptr, modes, sizes});
    }

    void launch_conv_rms_quant(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                               float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                               uint8_t* xq_out, float* xd_out, int B, cudaStream_t st, int blk_len = 0,
                               uint16_t* xh_out = nullptr) {
        Df2Args a;
        a.p[0] = xin;
        a.p[1] = dyn_in;
        a.p[2] = base;
        a.p[3] = h_rw;
        a.p[4] = gamma;
        a.p[5] = xn_out;
        a.p[6] = xq_out;
        a.p[7] = xd_out;
        a.p[8] = xh_out;
        a.n[0] = H;
        a.n[1] = group;
        a.n[2] = dyn_stride;
        a.n[3] = blk_len;
        a.f[0] = eps;
        const gpu::metal::Access modes[9] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[9] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                                 2u * size_t(H) * 4u, size_t(B) * size_t(H) * 4u, size_t(H) * 4u,
                                 xn_out ? size_t(B) * size_t(H) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(H) : 0u,
                                 xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u,
                                 xh_out ? size_t(B) * size_t(H) * 2u : 0u};
        const bool use_vec = df2_conv_vec_enabled_impl() &&
                             df2_conv_rms_vec_eligible(H, group, dyn_stride, xq_out, xd_out,
                                                       xin, base, h_rw, gamma, xn_out, xh_out);
        run_df2(use_vec ? "df2_conv_rms_quant_vec" : "df2_conv_rms_quant", a, st, {uint32_t(B), 1, 1}, 256,
                {a.p, xh_out ? 9u : 8u, true, nullptr, modes, sizes});
    }

    void launch_swiglu_quant(const float* gin, const float* uin, int I, float* out_f,
                             uint8_t* xq_out, float* xd_out, int B, cudaStream_t st,
                             uint16_t* xh_out = nullptr) {
        Df2Args a;
        a.p[0] = gin;
        a.p[1] = uin;
        a.p[2] = out_f;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.p[5] = xh_out;
        a.n[0] = I;
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {size_t(B) * size_t(I) * 4u, size_t(B) * size_t(I) * 4u,
                                 out_f ? size_t(B) * size_t(I) * 4u : 0u,
                                 xq_out ? size_t(B) * size_t(I) : 0u,
                                 xd_out ? size_t(B) * size_t(I >> 5) * 4u : 0u,
                                 xh_out ? size_t(B) * size_t(I) * 2u : 0u};
        run_df2("df2_swiglu_quant", a, st, {grid_div(I >> 5, 8), uint32_t(B), 1}, 256,
                {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
    }

    void launch_gemm(const MatSlot* const* mats, float* const* outs, int n_mats, const float* f32_in,
                     const uint8_t* xq_in, const float* xd_in, int ncols, cudaStream_t st,
                     const uint16_t* xh_in = nullptr) {
        if (n_mats < 1 || n_mats > 3 || ncols < 1) throw std::invalid_argument("dflash2_poly: bad gemm args");
        const int n_in = mats[0]->n_in;
        const WeightQuant fmt = mats[0]->fmt;
        if (xh_in != nullptr && fmt == WeightQuant::kQ8_0 && ncols >= 4 && (n_in & 63) == 0 &&
            df2_a10_enabled_impl()) {
            const void* w_q[3]{};
            const void* w_d[3]{};
            int n_outs[3]{};
            int total_rows = 0;
            uint32_t total_tiles_16 = 0u;
            for (int i = 0; i < n_mats; ++i) {
                const MatSlot& m = *mats[i];
                if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
                const uint8_t* base = blob + m.off;
                w_q[i] = base;
                w_d[i] = base + size_t(m.n_out) * size_t(n_in);
                n_outs[i] = m.n_out;
                total_rows += m.n_out;
                total_tiles_16 += uint32_t((m.n_out + 15) / 16);
            }
            const int q8_v2_mode = df2_q8_v2_mode_impl();
            const int max_tile = (q8_v2_mode > 0)
                                     ? df2_a10_q8_v2_max_tile(q8_v2_mode, n_in, total_rows, total_tiles_16)
                                     : 16;
            auto dispatch_chunk = [&](int c0, int nc) {
                float* sub_outs[3]{};
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + size_t(c0) * size_t(n_outs[i]);
                const uint16_t* sub_xh = xh_in + size_t(c0) * size_t(n_in);
                if (q8_v2_mode > 0 && nc > 16) {
                    if (!dispatch_df2_a10_q8_v2(w_q, w_d, sub_xh, sub_outs, n_outs, n_mats, n_in, nc,
                                                q8_v2_mode, st)) {
                        throw std::runtime_error("dflash2_poly: apple10 q8 v2 gemm dispatch failed");
                    }
                } else {
                    if (!dispatch_df2_a10_q8(w_q, w_d, sub_xh, sub_outs, n_outs, n_mats, n_in, nc, st)) {
                        throw std::runtime_error("dflash2_poly: apple10 q8 gemm dispatch failed");
                    }
                }
            };
            if (ncols <= max_tile) {
                dispatch_chunk(0, ncols);
                return;
            }
            // Tile ncols > max_tile into chunks all in [4..max_tile] so dispatch never sees a <4 tail.
            for (int c0 = 0; c0 < ncols;) {
                const int rem = ncols - c0;
                const int nc = (rem <= max_tile) ? rem : ((rem < max_tile + 4) ? (rem / 2) : max_tile);
                dispatch_chunk(c0, nc);
                c0 += nc;
            }
            return;
        }
        static const bool df2_q4_fast = [] {
            const char* v = std::getenv("STRATA_METAL_DF2_Q4_FAST");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        const bool use_ctx_mma =
            (ncols > 8 && gpu::metal::optimize() && (n_in & 63) == 0 &&
             (fmt == WeightQuant::kQ8_0 || (fmt == WeightQuant::kQ4_0 && df2_q4_fast)));
        if (ncols > 8 && !use_ctx_mma) {
            const int nb = n_in >> 5;
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int nc = std::min(8, ncols - c0);
                float* sub_outs[3];
                for (int i = 0; i < n_mats; ++i) sub_outs[i] = outs[i] + size_t(c0) * size_t(mats[i]->n_out);
                launch_gemm(mats, sub_outs, n_mats,
                            f32_in ? (f32_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xq_in ? (xq_in + size_t(c0) * size_t(n_in)) : nullptr,
                            xd_in ? (xd_in + size_t(c0) * size_t(nb)) : nullptr, nc, st);
            }
            return;
        }

        Df2Args a;
        gpu::metal::Access modes[11]{};
        size_t sizes[11]{};
        int total_rows = 0;
        const int nb = n_in >> 5;
        for (int i = 0; i < n_mats; ++i) {
            const MatSlot& m = *mats[i];
            if (m.n_in != n_in || m.fmt != fmt) throw std::invalid_argument("dflash2_poly: mismatched gemm mats");
            const uint8_t* base = blob + m.off;
            const void* dptr = nullptr;
            size_t q_bytes = 0, d_bytes = 0;
            if (fmt == WeightQuant::kQ8_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else if (fmt == WeightQuant::kQ4_0) {
                q_bytes = size_t(m.n_out) * size_t(n_in >> 1);
                d_bytes = size_t(m.n_out) * size_t(nb) * 2u;
                dptr = base + q_bytes;
            } else {
                q_bytes = size_t(m.n_out) * size_t(n_in) * 2u;
            }
            a.p[i * 3 + 0] = base;
            a.p[i * 3 + 1] = dptr;
            a.p[i * 3 + 2] = outs[i];
            modes[i * 3 + 0] = gpu::metal::Access::R;
            modes[i * 3 + 1] = gpu::metal::Access::R;
            modes[i * 3 + 2] = gpu::metal::Access::W;
            sizes[i * 3 + 0] = q_bytes;
            sizes[i * 3 + 1] = d_bytes;
            sizes[i * 3 + 2] = size_t(ncols) * size_t(m.n_out) * 4u;
            a.n[i * 2 + 0] = m.n_out;
            a.n[i * 2 + 1] = total_rows;
            total_rows += m.n_out;
        }
        a.n[6] = n_mats;
        a.n[7] = total_rows;
        a.n[8] = n_in;
        a.n[9] = ncols;
        if (fmt == WeightQuant::kBF16) {
            a.p[9] = f32_in;
            modes[9] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in) * 4u;
        } else {
            a.p[9] = xq_in;
            a.p[10] = xd_in;
            modes[9] = gpu::metal::Access::R;
            modes[10] = gpu::metal::Access::R;
            sizes[9] = size_t(ncols) * size_t(n_in);
            sizes[10] = size_t(ncols) * size_t(nb) * 4u;
        }

        if (use_ctx_mma) {
            if (fmt == WeightQuant::kQ8_0 && df2_ctx_mpp_enabled_impl()) {
                const void* w_q[3]{};
                const void* w_d[3]{};
                int n_outs[3]{};
                for (int i = 0; i < n_mats; ++i) {
                    const MatSlot& m = *mats[i];
                    const uint8_t* base = blob + m.off;
                    const size_t q_bytes = size_t(m.n_out) * size_t(n_in);
                    w_q[i] = base;
                    w_d[i] = base + q_bytes;
                    n_outs[i] = m.n_out;
                }
                if (dispatch_df2_ctx_mpp_q8(w_q, w_d, xq_in, xd_in, outs, n_outs, n_mats, n_in, ncols,
                                            /*k_sg_override=*/0, st)) {
                    return;
                }
            }
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                uint64_t wb = 0;
                for (int i = 0; i < n_mats; ++i) wb += sizes[i * 3 + 0] + sizes[i * 3 + 1];
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, wb,
                                            2ULL * uint64_t(ncols) * uint64_t(total_rows) * uint64_t(n_in)});
            }
            const char* ctx_kname = (fmt == WeightQuant::kQ4_0) ? "df2_gemm_q4_ctx_mma" : "df2_gemm_q8_ctx_mma";
            run_df2(ctx_kname, a, st, {grid_div(total_rows, 32u), grid_div(ncols, 64u), 1}, 128u,
                    {a.p, 11u, true, nullptr, modes, sizes});
            return;
        }

        static const int df2_mma_env = [] {
            const char* v = std::getenv("STRATA_METAL_DF2_MMA");
            if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
            return -1;
        }();
        const char* kname = fmt == WeightQuant::kBF16 ? "df2_gemm_bf16"
                            : (fmt == WeightQuant::kQ4_0 ? "df2_gemm_q4" : "df2_gemm_q8");
        uint32_t rows_per_tg = 4u;
        uint32_t threads = 128u;
        if (fmt == WeightQuant::kQ8_0) {
            bool all_mult8 = true;
            for (int i = 0; i < n_mats; ++i) {
                if ((mats[i]->n_out & 7) != 0) {
                    all_mult8 = false;
                    break;
                }
            }
            const auto& topo = metal_detail::hw_topo();
            kname = metal_detail::df2_gemm_q8_kernel_name(
                topo, topo.host_ram_bytes, df2_mma_env, metal_detail::metal_autotune_enabled(),
                gpu::metal::optimize(), ncols, n_in, total_rows, all_mult8, &rows_per_tg, &threads);
        } else if (fmt == WeightQuant::kQ4_0 && df2_q4_fast && gpu::metal::optimize() && (n_in & 31) == 0) {
            if (ncols >= 4 && ncols <= 8 && n_in >= 256 && (n_in & 255) == 0) {
                bool all_mult8 = true;
                for (int i = 0; i < n_mats; ++i) {
                    if ((mats[i]->n_out & 7) != 0) {
                        all_mult8 = false;
                        break;
                    }
                }
                if (all_mult8) {
                    kname = "df2_gemm_q4_mma32";
                    rows_per_tg = 32u;
                    threads = 128u;
                }
            }
            if (rows_per_tg == 4u) {
                if (total_rows <= 512 && n_in >= 1024) {
                    kname = "df2_gemm_q4_k4";
                    rows_per_tg = 1u;
                    threads = 128u;
                } else {
                    kname = "df2_gemm_q4_2";
                    rows_per_tg = 2u;
                    threads = 64u;
                }
            }
        }
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            uint64_t wb = 0;
            for (int i = 0; i < n_mats; ++i) wb += sizes[i * 3 + 0] + sizes[i * 3 + 1];
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::DraftDs, wb,
                                        2ULL * uint64_t(ncols) * uint64_t(total_rows) * uint64_t(n_in)});
        }
        run_df2(kname, a, st, {grid_div(total_rows, rows_per_tg), 1, 1}, threads,
                {a.p, fmt == WeightQuant::kBF16 ? 10u : 11u, true, nullptr, modes, sizes});
    }

    bool can_attn_batch_f16() const noexcept {
        return df2_attn_batch_enabled() && kv_fp16 && cfg.head_dim == kHd &&
               cfg.block_size >= 1 && cfg.block_size <= kMaxRows && kRing >= 8 &&
               cfg.num_kv_heads >= 1 && cfg.num_heads >= cfg.num_kv_heads &&
               (cfg.num_heads % cfg.num_kv_heads) == 0 && ((cfg.num_heads / cfg.num_kv_heads) % 4) == 0;
    }

    void launch_attn_part_slot(int layer_idx, int slot, const float* qn_in, const float* kblk_in, const float* v_in,
                               const int32_t* s_dev, const int32_t* epoch_dev, float* part_out, cudaStream_t st,
                               int n_spec = 0) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;
        const int use_spec = (slot == 0) ? n_spec : 0;

        const size_t kv_ring_b = kv_ring_bytes();
        const size_t spec_b = size_t(std::max(1, B - 1)) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
        const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;

        Df2Args a;
        a.p[0] = qn_in;
        a.p[1] = slot_kring(slot, layer_idx);
        a.p[2] = slot_vring(slot, layer_idx);
        a.p[3] = kblk_in;
        a.p[4] = v_in;
        a.p[5] = s_dev;
        a.p[6] = part_out;
        a.p[7] = slot_tag(slot);
        a.p[8] = epoch_dev;
        a.p[9] = use_spec > 0 ? spec_k[layer_idx] : nullptr;
        a.p[10] = use_spec > 0 ? spec_v[layer_idx] : nullptr;
        a.n[0] = kRing;
        a.n[1] = win;
        a.n[2] = cfg.num_heads;
        a.n[3] = cfg.num_kv_heads;
        a.n[4] = q_tiles;
        a.n[5] = B;
        a.n[6] = causal;
        a.n[7] = use_spec;
        a.n[8] = 0;
        const gpu::metal::Access modes[11] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[11] = {
            size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u, kv_ring_b, kv_ring_b,
            size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
            size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
            4u, part_b, size_t(kRing) * 8u, 4u,
            use_spec > 0 ? spec_b : 0u, use_spec > 0 ? spec_b : 0u};
        run_df2(kv_fp16 ? "df2_attn_part_f16" : "df2_attn_part", a, st,
                {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), 1}, 128,
                {a.p, use_spec > 0 ? 11u : 9u, true, nullptr, modes, sizes});
    }

    void launch_attn_merge_slot(const float* part_in, const int32_t* s_dev, float* ao_out,
                                uint8_t* xq_out, float* xd_out, cudaStream_t st, uint16_t* xh_out = nullptr) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = (gqa + 3) / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int B = cfg.block_size;
        const int hq = cfg.num_heads * kHd;
        const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
        const bool bf16 = (wquant == WeightQuant::kBF16);
        const bool write_q8 = !bf16 && (xh_out == nullptr);

        Df2Args a;
        a.p[0] = part_in;
        a.p[1] = s_dev;
        a.p[2] = bf16 ? ao_out : nullptr;
        a.p[3] = write_q8 ? xq_out : nullptr;
        a.p[4] = write_q8 ? xd_out : nullptr;
        a.p[5] = xh_out;
        a.n[0] = win;
        a.n[1] = cfg.num_heads;
        a.n[2] = cfg.num_kv_heads;
        a.n[3] = q_tiles;
        a.n[4] = B;
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {part_b, 4u, bf16 ? size_t(B) * size_t(hq) * 4u : 0u,
                                 write_q8 ? size_t(B) * size_t(hq) : 0u,
                                 write_q8 ? size_t(B) * size_t(hq >> 5) * 4u : 0u,
                                 xh_out ? size_t(B) * size_t(hq) * 2u : 0u};
        run_df2("df2_attn_merge", a, st, {uint32_t(n_tiles * 32), 1, 1}, kHd,
                {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
    }

    void launch_attn_part_batch_f16(int layer_idx, const int* slots, int n_reqs,
                                    const float* qn_in, const float* kblk_in, const float* v_in,
                                    const int32_t* meta_dev, int meta_stride, int s_off, int ep_off,
                                    size_t meta_bytes, float* part_out, cudaStream_t st, int n_spec = 0) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int causal = cfg.is_causal ? 1 : 0;
        const int B = cfg.block_size;
        const int use_spec = (n_reqs == 1 && slots[0] == 0) ? n_spec : 0;

        const size_t kv_ring_b = kv_ring_bytes();
        const size_t spec_b = size_t(std::max(1, B - 1)) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;

        Df2AttnBatchArgs a{};
        a.q = qn_in;
        a.kblk = kblk_in;
        a.vblk = v_in;
        a.meta = meta_dev;
        a.part = part_out;
        a.spec_k = use_spec > 0 ? spec_k[layer_idx] : nullptr;
        a.spec_v = use_spec > 0 ? spec_v[layer_idx] : nullptr;
        for (int i = 0; i < n_reqs; ++i) {
            a.kring[i] = slot_kring(slots[i], layer_idx);
            a.vring[i] = slot_vring(slots[i], layer_idx);
            a.tag[i] = slot_tag(slots[i]);
        }
        a.ring_slots = kRing;
        a.window = win;
        a.n_heads = cfg.num_heads;
        a.n_kv = cfg.num_kv_heads;
        a.q_tiles = q_tiles;
        a.n_blk = B;
        a.is_causal = causal;
        a.n_spec = use_spec;
        a.n_reqs = n_reqs;
        a.meta_stride = meta_stride;
        a.s_off = s_off;
        a.ep_off = ep_off;

        const void* ptrs[32]{};
        gpu::metal::Access modes[32]{};
        size_t sizes[32]{};
        size_t nres = 0;
        auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
            if (!p) return;
            ptrs[nres] = p;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.q, gpu::metal::Access::R, size_t(n_reqs) * size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u);
        add_res(a.kblk, gpu::metal::Access::R, size_t(n_reqs) * size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u);
        add_res(a.vblk, gpu::metal::Access::R, size_t(n_reqs) * size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u);
        add_res(a.meta, gpu::metal::Access::R, meta_bytes);
        add_res(a.part, gpu::metal::Access::W, size_t(n_reqs) * part_per_req * 4u);
        if (use_spec > 0) {
            add_res(a.spec_k, gpu::metal::Access::R, spec_b);
            add_res(a.spec_v, gpu::metal::Access::R, spec_b);
        }
        for (int i = 0; i < n_reqs; ++i) {
            add_res(a.kring[i], gpu::metal::Access::R, kv_ring_b);
            add_res(a.vring[i], gpu::metal::Access::R, kv_ring_b);
            add_res(a.tag[i], gpu::metal::Access::R, size_t(kRing) * 8u);
        }
        run_df2_attn_batch("df2_attn_part_batch_f16", a, st,
                           {uint32_t(n_reqs * n_tiles), uint32_t(kMaxAttnChunks), 1u}, 256u,
                           {ptrs, nres, true, nullptr, modes, sizes});
    }

    void launch_attn_merge_batch(int n_reqs, const float* part_in, const int32_t* meta_dev,
                                 int meta_stride, int s_off, size_t meta_bytes,
                                 float* ao_out, uint8_t* xq_out, float* xd_out, cudaStream_t st,
                                 uint16_t* xh_out = nullptr) {
        const int gqa = cfg.num_heads / cfg.num_kv_heads;
        const int q_tiles = gqa / 4;
        const int n_tiles = cfg.num_kv_heads * q_tiles;
        const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
        const int B = cfg.block_size;
        const int hq = cfg.num_heads * kHd;
        const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
        const bool bf16 = (wquant == WeightQuant::kBF16);
        const bool write_q8 = !bf16 && (xh_out == nullptr);

        Df2Args a;
        a.p[0] = part_in;
        a.p[1] = meta_dev;
        a.p[2] = bf16 ? ao_out : nullptr;
        a.p[3] = write_q8 ? xq_out : nullptr;
        a.p[4] = write_q8 ? xd_out : nullptr;
        a.p[5] = xh_out;
        a.n[0] = win;
        a.n[1] = cfg.num_heads;
        a.n[2] = cfg.num_kv_heads;
        a.n[3] = q_tiles;
        a.n[4] = B;
        a.n[5] = meta_stride;
        a.n[6] = s_off;
        a.n[7] = n_reqs;

        const void* ptrs[6]{};
        gpu::metal::Access modes[6]{};
        size_t sizes[6]{};
        size_t nres = 0;
        auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
            if (!p) return;
            ptrs[nres] = p;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.p[0], gpu::metal::Access::R, size_t(n_reqs) * part_per_req * 4u);
        add_res(a.p[1], gpu::metal::Access::R, meta_bytes);
        add_res(a.p[2], gpu::metal::Access::W, bf16 ? size_t(n_reqs * B) * size_t(hq) * 4u : 0u);
        add_res(a.p[3], gpu::metal::Access::W, write_q8 ? size_t(n_reqs * B) * size_t(hq) : 0u);
        add_res(a.p[4], gpu::metal::Access::W, write_q8 ? size_t(n_reqs * B) * size_t(hq >> 5) * 4u : 0u);
        add_res(a.p[5], gpu::metal::Access::W, xh_out ? size_t(n_reqs * B) * size_t(hq) * 2u : 0u);
        run_df2("df2_attn_merge_batch_f16",
                a, st, {uint32_t(n_tiles * B * 4), uint32_t(n_reqs), 1u}, kHd,
                {ptrs, nres, true, nullptr, modes, sizes});
    }

    void launch_kv_ring_batch_f16(int layer_idx, const int* slots, int n_reqs, int total_ctx,
                                  const float* kin, const float* vin, const float* gk,
                                  const int32_t* pos_dev, const int32_t* row_req_dev, const float* table,
                                  const int32_t* req_epoch_dev, int epoch_stride, int epoch_off,
                                  size_t epoch_bytes, cudaStream_t st) {
        const int KV = cfg.num_kv_heads * kHd;
        const size_t kv_b = size_t(total_ctx) * size_t(KV) * 4u;
        const size_t kv_ring_b = kv_ring_bytes();

        Df2KvRingBatchArgs a{};
        a.kin = kin;
        a.vin = vin;
        a.gk = gk;
        a.pos = pos_dev;
        a.row_req = row_req_dev;
        a.table = table;
        a.req_epoch = req_epoch_dev;
        for (int i = 0; i < n_reqs; ++i) {
            a.kring[i] = slot_kring(slots[i], layer_idx);
            a.vring[i] = slot_vring(slots[i], layer_idx);
            a.tag[i] = (layer_idx == 0) ? slot_tag(slots[i]) : nullptr;
        }
        a.slots = kRing;
        a.heads = cfg.num_kv_heads;
        a.n_reqs = n_reqs;
        a.epoch_stride = epoch_stride;
        a.epoch_off = epoch_off;
        a.eps = cfg.rms_norm_eps;

        const void* ptrs[32]{};
        gpu::metal::Access modes[32]{};
        size_t sizes[32]{};
        size_t nres = 0;
        auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
            if (!p) return;
            ptrs[nres] = p;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.kin, gpu::metal::Access::R, kv_b);
        add_res(a.vin, gpu::metal::Access::R, kv_b);
        add_res(a.gk, gpu::metal::Access::R, size_t(kHd) * 4u);
        add_res(a.pos, gpu::metal::Access::R, size_t(total_ctx) * 4u);
        add_res(a.row_req, gpu::metal::Access::R, size_t(total_ctx) * 4u);
        add_res(a.table, gpu::metal::Access::R, size_t(total_ctx) * 128u * 4u);
        add_res(a.req_epoch, gpu::metal::Access::R, epoch_bytes);
        for (int i = 0; i < n_reqs; ++i) {
            add_res(a.kring[i], gpu::metal::Access::W, kv_ring_b);
            add_res(a.vring[i], gpu::metal::Access::W, kv_ring_b);
            if (a.tag[i]) add_res(a.tag[i], gpu::metal::Access::W, size_t(kRing) * 8u);
        }
        run_df2_kv_ring_batch("df2_kv_ring_batch_f16", a, st,
                              {uint32_t(total_ctx), uint32_t(cfg.num_kv_heads), 1u}, kHd,
                              {ptrs, nres, true, nullptr, modes, sizes});
    }

    void launch_attention(int layer_idx, cudaStream_t st, int n_spec = 0, int slot = 0, uint16_t* xh_out = nullptr) {
        if (can_attn_batch_f16()) {
            const int slots[1] = {slot};
            launch_attn_part_batch_f16(layer_idx, slots, 1, qn, kblk, v, d_meta, 0, 17, 18, 32u * 4u, part, st, n_spec);
            launch_attn_merge_batch(1, part, d_meta, 0, 17, 32u * 4u, ao, xqp, xdp, st, xh_out);
            return;
        }
        launch_attn_part_slot(layer_idx, slot, qn, kblk, v, d_meta + 17, d_meta + 18, part, st, n_spec);
        launch_attn_merge_slot(part, d_meta + 17, ao, xqp, xdp, st, xh_out);
    }

    bool record_context_kv(int n, const float* h_in, const uint8_t* xq_in, const float* xd_in, const int32_t* pos,
                           const float* rt, float* kc_buf, float* vc_buf, cudaStream_t st, std::string& err,
                           const int32_t* epoch_dev = nullptr, int ring_slot = 0, const uint16_t* xh_in = nullptr) {
        try {
            const int32_t* ep = epoch_dev ? epoch_dev : (d_meta + 18);
            const size_t kv_ring_b = kv_ring_bytes();
            const size_t kv_b = size_t(n) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            const bool use_ms_contig = (n_rings > 1);
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {kc_buf, vc_buf};
                launch_gemm(ms, os, 2, h_in, xq_in, xd_in, n, st, xh_in);

                Df2Args a;
                a.p[0] = kc_buf;
                a.p[1] = vc_buf;
                a.p[2] = L.k_norm;
                a.p[3] = pos;
                a.p[4] = rt;
                if (use_ms_contig) {
                    a.p[5] = kring[l] + size_t(ring_slot) * kv_ring_b;
                    a.p[6] = vring[l] + size_t(ring_slot) * kv_ring_b;
                    a.p[7] = (l == 0) ? (tag + size_t(ring_slot) * size_t(kRing)) : nullptr;
                } else {
                    a.p[5] = slot_kring(ring_slot, l);
                    a.p[6] = slot_vring(ring_slot, l);
                    a.p[7] = (l == 0) ? slot_tag(ring_slot) : nullptr;
                }
                a.p[8] = ep;
                a.n[0] = kRing;
                a.n[1] = cfg.num_kv_heads;
                a.f[0] = cfg.rms_norm_eps;
                const gpu::metal::Access modes[9] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                const size_t sizes[9] = {
                    kv_b, kv_b, size_t(kHd) * 4u, size_t(n) * 4u, size_t(n) * 128u * 4u,
                    kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                run_df2(kv_fp16 ? "df2_kv_ring_f16" : "df2_kv_ring", a, st,
                        {uint32_t(n), uint32_t(cfg.num_kv_heads), 1}, kHd,
                        {a.p, 9, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_context_with_meta(const float* taps, int n, const int32_t* meta_dev, cudaStream_t st, std::string& err,
                                  bool do_rope, int slot = 0) {
        try {
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            const bool a10_fc = can_a10_gemm(n, tap_n, xh_ctx, xh_ctx_elems);
            const bool a10_kv = can_a10_gemm(n, cfg.hidden_size, xh_ctx, xh_ctx_elems);
            if (do_rope) launch_rope_table(meta_dev + 0, n, rt_ctx, st);
            if (a10_fc) {
                launch_f32_to_half(taps, xh_ctx, int64_t(n) * int64_t(tap_n), st);
            } else if (!bf16) {
                launch_quant_rows(taps, tap_n, xqc, xdc, n, st);
            }
            const MatSlot* fcm[1] = {&fc_w};
            float* fco[1] = {fcy};
            launch_gemm(fcm, fco, 1, taps, xqc, xdc, n, st, a10_fc ? xh_ctx : nullptr);
            launch_rms_quant(fcy, hidden_norm, bf16 ? hctx : nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                             (bf16 || a10_kv) ? nullptr : xqc, (bf16 || a10_kv) ? nullptr : xdc, n, st,
                             a10_kv ? xh_ctx : nullptr);
            return record_context_kv(n, hctx, xqc, xdc, meta_dev + 0, rt_ctx, kc, vc, st, err, meta_dev + 18,
                                     slot, a10_kv ? xh_ctx : nullptr);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    bool record_context(const float* taps, int n, cudaStream_t st, std::string& err, bool do_rope, int slot = 0) {
        return record_context_with_meta(taps, n, d_meta, st, err, do_rope, slot);
    }

    bool record_block(cudaStream_t st, std::string& err, bool do_rope, bool save_spec_kv = false, int n_spec = 0,
                      int slot = 0) {
        try {
            const int B = cfg.block_size;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);

            if (do_rope) launch_rope_table(d_meta + 8, B, rt_blk, st);

            if (embed_kind == EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = tok_embd_dev;
                a.p[1] = d_meta + 24;
                a.p[2] = h;
                a.i64[0] = tok_embd_vocab;
                a.n[0] = (int) tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(B) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(B), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_meta + 24, B, h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = m_anchor_emb;
                a.p[1] = mask_emb_dev;
                a.p[2] = h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(N) * 4u, size_t(N) * 4u, size_t(B) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill", a, st, {grid_div(N, 256), 1, 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            const bool a10_blk = can_a10_gemm(B, N, xh_blk, xh_blk_elems) &&
                                 can_a10_gemm(B, cfg.num_heads * kHd, xh_blk, xh_blk_elems) &&
                                 can_a10_gemm(B, I, xh_blk, xh_blk_elems);
            const bool a10_sel = can_a10_gemm(ndraft, N, xh_blk, xh_blk_elems) &&
                                 (xh_blk_elems >= size_t(B) * size_t(N));

            launch_rms_quant(h, layers[0].input_norm, xn, N, cfg.rms_norm_eps,
                             (bf16 || a10_blk) ? nullptr : xqp, (bf16 || a10_blk) ? nullptr : xdp, B, st,
                             a10_blk ? xh_blk : nullptr);

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.attn_conv_base, N, G,
                                  bf16 ? xc : nullptr, (bf16 || a10_blk) ? nullptr : xqp,
                                  (bf16 || a10_blk) ? nullptr : xdp, B, st, 0, a10_blk ? xh_blk : nullptr);
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {q, k, v};
                    launch_gemm(m, y, 3, xc, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                {
                    Df2Args a;
                    a.p[0] = q;
                    a.p[1] = k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = rt_blk;
                    a.p[5] = qn;
                    a.p[6] = kblk;
                    a.n[0] = cfg.num_heads;
                    a.n[1] = cfg.num_kv_heads;
                    a.f[0] = cfg.rms_norm_eps;
                    const size_t qb = size_t(B) * size_t(cfg.num_heads) * size_t(kHd) * 4u;
                    const size_t kb = size_t(B) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(B) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(B), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                if (save_spec_kv && slot == 0 && B > 1 && spec_k[l] && spec_v[l]) {
                    const int cnt = (B - 1) * cfg.num_kv_heads * kHd;
                    Df2Args a;
                    a.p[0] = kblk;
                    a.p[1] = v;
                    a.p[2] = spec_k[l];
                    a.p[3] = spec_v[l];
                    a.n[0] = cnt;
                    const gpu::metal::Access modes[4] = {
                        gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sb = size_t(cnt) * 4u;
                    const size_t sizes[4] = {sb, sb, sb, sb};
                    run_df2("df2_save_spec_kv", a, st, {grid_div(cnt, 256), 1, 1}, 256,
                            {a.p, 4, true, nullptr, modes, sizes});
                }
                launch_attention(l, st, n_spec, slot, a10_blk ? xh_blk : nullptr);
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {o};
                    launch_gemm(m, y, 1, ao, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                launch_conv_rms_quant(o, dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, h,
                                      L.post_attn_norm, xn, N, G, cfg.rms_norm_eps,
                                      (bf16 || a10_blk) ? nullptr : xqp, (bf16 || a10_blk) ? nullptr : xdp, B, st,
                                      0, a10_blk ? xh_blk : nullptr);
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {dyn};
                    launch_gemm(m, y, 1, xn, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                launch_conv_quant(xn, dyn, dyn_stride, L.mlp_conv_base, N, G,
                                  bf16 ? xc : nullptr, (bf16 || a10_blk) ? nullptr : xqp,
                                  (bf16 || a10_blk) ? nullptr : xdp, B, st, 0, a10_blk ? xh_blk : nullptr);
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {gate, up};
                    launch_gemm(m, y, 2, xc, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                launch_swiglu_quant(gate, up, I, bf16 ? swi : nullptr,
                                    (bf16 || a10_blk) ? nullptr : xqp, (bf16 || a10_blk) ? nullptr : xdp, B, st,
                                    a10_blk ? xh_blk : nullptr);
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {mlp};
                    launch_gemm(m, y, 1, swi, xqp, xdp, B, st, a10_blk ? xh_blk : nullptr);
                }
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? xn : fn;
                const bool is_last = (l + 1 == cfg.num_layers);
                const bool write_xh_next = is_last ? a10_sel : a10_blk;
                const bool quant_next = (!bf16) && (!is_last) && (!a10_blk);
                launch_conv_rms_quant(mlp, dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, h,
                                      next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                      quant_next ? xqp : nullptr, quant_next ? xdp : nullptr, B, st,
                                      0, write_xh_next ? xh_blk : nullptr);
            }

            // ---- LM head + candidate selector over rows 1..ndraft ----
            const float* mask_rows = fn + N;
            if (!bf16 && !a10_sel) launch_quant_rows(mask_rows, N, xqp, xdp, ndraft, st);
            {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {hsel};
                launch_gemm(m, y, 1, mask_rows, xqp, xdp, ndraft, st, a10_sel ? (xh_blk + N) : nullptr);
            }

            const int64_t lcols = head_tile_q6k_n8 ? head_pad_rows : n_dvocab;
            if (head_tile_q6k_n8) {
                for (int r0 = 0; r0 < ndraft; r0 += 32) {
                    const int rc = std::min(32, ndraft - r0);
                    poly::planar_q6_n8_gemm_f32(
                        head_w, mask_rows + size_t(r0) * size_t(N),
                        logits + size_t(r0) * size_t(lcols),
                        N, (int) head_pad_rows, rc, st, poly::metal_fast_math_enabled());
                }
            } else if (head_type == 0u) {
                gemv_f32(static_cast<const float*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                         ndraft, st);
            } else if (head_type == 30u) {
                gemv_bf16(static_cast<const uint16_t*>(head_w), mask_rows, logits, N, (int) n_dvocab, (int) n_dvocab,
                          ndraft, st);
            } else {
                bool head_done = false;
                if (poly::metal_dense_a10_enabled() && df2_a10_solo_head_enabled() && !head_indexed &&
                    xh_head != nullptr && size_t(ndraft) * size_t(N) <= xh_head_elems &&
                    !(head_type == 8u && poly::metal_planar_q8_is_registered(head_w)) &&
                    (head_planar_q6k || n_dvocab >= 4096) &&
                    poly::metal_dense_a10_head_fits((int) head_type, N, (int) n_dvocab, ndraft, head_planar_q6k)) {
                    poly::metal_detail::dense_a10_f32_to_half_raw(mask_rows, xh_head, ndraft * N, st);
                    head_done = poly::metal_dense_a10_mul_f16_head(
                        (int) head_type, head_w, xh_head, logits, N, (int) n_dvocab, ndraft, head_planar_q6k, st);
                }
                if (!head_done) {
                    bool planar_done = false;
                    if (head_type == 14u && poly::metal_planar_pack_registry_active()) {
                        int64_t no_full = 0;
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            if (poly::metal_planar_pack_query_entry(idx_w, nullptr, &no_full) ==
                                poly::PlanarPackFormat::Q6_K_N8) {
                                poly::planar_q6_n8_gemm_f32_indexed(
                                    idx_w, dvocab, (int) n_dvocab, (int) no_full,
                                    mask_rows, logits, N, ndraft, st, poly::metal_fast_math_enabled());
                                planar_done = true;
                            }
                        } else if (poly::metal_planar_pack_query_entry(head_w, nullptr, &no_full) ==
                                   poly::PlanarPackFormat::Q6_K_N8) {
                            if (n_dvocab != no_full && ((n_dvocab & 7) != 0 || (no_full & 7) != 0)) {
                                poly::metal_planar_q6_n8_abort_unsupported("dflash2_solo(unaligned head slice)", head_w);
                            }
                            poly::planar_q6_n8_gemm_f32(
                                head_w, mask_rows, logits, N, (int) n_dvocab, ndraft, st,
                                poly::metal_fast_math_enabled());
                            planar_done = true;
                        }
                    }
                    if (!planar_done) {
                        kernels::native_quantize_q8_1(mask_rows, xq_head, N, ndraft, st);
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            const size_t x_row_b = kernels::native_q8_1_bytes(N);
                            for (int r0 = 0; r0 < ndraft; r0 += 8) {
                                const int rc = std::min(8, ndraft - r0);
                                mmvq_rows_indexed((int) head_type, idx_w, dvocab,
                                                  static_cast<const uint8_t*>(xq_head) + size_t(r0) * x_row_b,
                                                  logits + size_t(r0) * size_t(n_dvocab), N, (int) n_dvocab, rc, st);
                            }
                        } else {
                            kernels::native_mmvq((int) head_type, head_w, xq_head, logits, N, (int) n_dvocab, ndraft, st);
                        }
                    }
                }
            }
            if (head_scale != 1.0f) axpy(logits, head_scale, logits, (int) (ndraft * lcols), false, st);

            float* cval = reinterpret_cast<float*>(topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(topscratch + (size_t) ndraft * kTopBlocks * kTopK);
            const size_t top_tmp_b = size_t(ndraft) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) n_dvocab;
                a.n[1] = head_tile_q6k_n8 ? (int) head_pad_rows : 0;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(ndraft) * size_t(lcols) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(ndraft), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = dvocab;
                a.p[3] = topval;
                a.p[4] = toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, dvocab ? size_t(n_dvocab) * 4u : 0u,
                                         size_t(ndraft) * size_t(kTopK) * 4u, size_t(ndraft) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(ndraft), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = hsel;
                a.p[1] = topval;
                a.p[2] = toptok;
                a.p[3] = pred_cb;
                a.p[4] = succ_cb;
                a.p[5] = d_meta + 16;
                a.p[6] = out_tok;
                a.p[7] = out_prob;
                a.i64[0] = cfg.vocab_size;
                a.n[0] = cfg.selector_rank;
                a.n[1] = ndraft;
                a.f[0] = cfg.output_multiplier;
                a.f[1] = cfg.logit_softcap;
                const size_t cb_b = cb_q4 ? size_t(cfg.vocab_size) * size_t(cfg.selector_rank >> 5) * 18u
                                          : size_t(cfg.vocab_size) * size_t(cfg.selector_rank) * 2u;
                if (tree16_on && d_tree16) {
                    a.p[8] = d_tree16;
                    a.n[2] = tree16_max_width;
                    a.n[3] = tree16_max_nodes;
                    a.f[2] = tree16_temp;
                    a.f[3] = tree16_decay;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[9] = {
                        size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        cb_b, cb_b, 4u, 64u, 64u, sizeof(PolyTreeSpec16)};
                    run_df2(cb_q4 ? "df2_select_tree16_q4" : "df2_select_tree16_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 9, true, nullptr, modes, sizes});
                } else if (tree_on && d_tree) {
                    a.p[8] = d_tree;
                    a.n[2] = tree_max_width;
                    a.f[2] = tree_temp;
                    a.f[3] = tree_decay;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[9] = {
                        size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        cb_b, cb_b, 4u, 64u, 64u, sizeof(PolyTreeSpec)};
                    run_df2(cb_q4 ? "df2_select_tree_q4" : "df2_select_tree_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 9, true, nullptr, modes, sizes});
                } else {
                    const gpu::metal::Access modes[8] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[8] = {
                        size_t(ndraft) * size_t(cfg.selector_rank) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        size_t(ndraft) * size_t(kTopK) * 4u,
                        cb_b, cb_b, 4u, 64u, 64u};
                    run_df2(cb_q4 ? "df2_select_q4" : "df2_select_bf16", a, st, {1, 1, 1}, 256,
                            {a.p, 8, true, nullptr, modes, sizes});
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_round(const float* taps, int n_new, cudaStream_t st, std::string& err, int slot = 0) {
        const bool save_spec = (slot == 0) && chain_on && !tree_on && !tree16_on && cfg.block_size >= 2;
        launch_copy_meta(st);
        if (n_new > 0) {
            launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, st);
            if (!record_context(taps, n_new, st, err, false, slot)) return false;
            return record_block(st, err, false, save_spec, 0, slot);
        } else {
            launch_rope_table(d_meta + 8, cfg.block_size, rt_blk, st);
            return record_block(st, err, false, save_spec, 0, slot);
        }
    }

    bool record_round_chain(cudaStream_t st, std::string& err) {
        launch_copy_meta(st);
        launch_rope_table(d_meta + 8, cfg.block_size, rt_blk, st);
        return record_block(st, err, false, false, cfg.block_size - 1);
    }

    bool ensure_planar_q6_n8_head_scratch(cudaStream_t st, int rows) {
        if (!head_is_planar_q6k_live() && !head_tile_q6k_n8) {
            return true;
        }
        const size_t need_rows = size_t(std::max(32, rows));
        return poly::metal_planar_q6_n8_ensure_f16_scratch(st, need_rows * size_t(cfg.hidden_size));
    }

    bool capture_chain_graph(std::string& err) {
        if (exec_chain) return true;
        if (!ensure_planar_q6_n8_head_scratch(cs, cfg.block_size)) {
            err = "dflash2_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
            return false;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture(chain) failed";
            return false;
        }
        const bool ok = record_round_chain(cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec_chain, graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: chain graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        record_graphs_head_state();
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec_chain, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_graph(int n_new, const float* taps, std::string& err) {
        if (exec[n_new]) return true;
        if (!ensure_planar_q6_n8_head_scratch(cs, cfg.block_size)) {
            err = "dflash2_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
            return false;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: cudaStreamBeginCapture failed";
            return false;
        }
        const bool ok = record_round(taps, n_new, cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n_new], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        record_graphs_head_state();
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n_new], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_commit_graph(int n, const float* taps, std::string& err) {
        if (n < 1 || n > kLandingRows) return false;
        if (commit_exec[n] && commit_taps == taps) return true;
        if (commit_taps != taps) {
            for (auto& e : commit_exec) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
            commit_taps = taps;
        }
        if (cudaStreamBeginCapture(commit_cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: commit cudaStreamBeginCapture failed";
            return false;
        }
        launch_copy_cmeta(commit_cs);
        const bool ok = record_context_with_meta(taps, n, d_cmeta, commit_cs, err, true);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(commit_cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: commit graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(commit_exec[n], commit_cs);
        cudaStreamSynchronize(commit_cs);
        return true;
    }

    bool capture_fused_graph(int t, const float* taps, std::string& err) {
        if (t < 1 || t > kMaxRows) return false;
        if (fused_exec[t] && fused_taps == taps) return true;
        if (!ensure_planar_q6_n8_head_scratch(cs, cfg.block_size)) {
            err = "dflash2_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
            return false;
        }
        if (fused_taps != taps) {
            for (auto& e : fused_exec) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
            fused_taps = taps;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: fused cudaStreamBeginCapture failed";
            return false;
        }
        launch_rope_table(d_meta, 2 * kMaxRows, rt_ctx, cs);
        const bool save_spec = chain_on && !tree_on && !tree16_on && cfg.block_size >= 2;
        const bool ok = record_context_with_meta(taps, t, d_meta, cs, err, false) &&
                        record_block(cs, err, false, save_spec, 0);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&fused_exec[t], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: fused graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        record_graphs_head_state();
        cudaGraphDestroy(graph);
        cudaGraphUpload(fused_exec[t], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool ensure_ctx_batch() {
        if (ctx_batch) return true;
        auto* cb = new CtxBatch();
        constexpr int B = CtxBatch::kB;
        const size_t N = (size_t) cfg.hidden_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        const bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
                        dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
                        dev(&cb->fcy, (size_t) B * N) && dev(&cb->hctx, (size_t) B * N) &&
                        dev(&cb->kc, (size_t) B * cfg.num_kv_heads * kHd) &&
                        dev(&cb->vc, (size_t) B * cfg.num_kv_heads * kHd);
        if (!ok) {
            ctx_batch = cb;
            free_ctx_batch();
            return false;
        }
        ctx_batch = cb;
        return true;
    }

    bool ensure_ms_scratch(std::string& err) {
        const int64_t lcols = head_tile_q6k_n8 ? head_pad_rows : n_dvocab;
        const size_t need_logits = size_t(kMsMaxHeadRows) * size_t(std::max<int64_t>(lcols, 1)) * sizeof(float);
        if (ms_ready) {
            if (need_logits > ms_logits_bytes) {
                if (cs) (void) cudaStreamSynchronize(cs);
                drop_ms_graphs();
                if (ms_logits) { cudaFree(ms_logits); ms_logits = nullptr; ms_logits_bytes = 0; }
                if (cudaMalloc((void**) &ms_logits, need_logits) != cudaSuccess) {
                    err = "dflash2_poly: alloc ms_logits failed";
                    return false;
                }
                ms_logits_bytes = need_logits;
            }
            if (poly::metal_dense_a10_enabled() && !ms_xh_head) {
                if (cudaMalloc((void**) &ms_xh_head, size_t(kMsMaxHeadRows) * size_t(cfg.hidden_size) * sizeof(uint16_t)) !=
                    cudaSuccess) {
                    err = "dflash2_poly: alloc ms_xh_head failed";
                    return false;
                }
            }
            return true;
        }
        const size_t N = (size_t) cfg.hidden_size;
        const size_t I = (size_t) cfg.intermediate_size;
        const size_t tap_n = std::max<size_t>(cfg.tap_layers.size(), 1) * N;
        const size_t hq = (size_t) cfg.num_heads * kHd;
        const size_t hkv = (size_t) cfg.num_kv_heads * kHd;
        const size_t dyn_s = (size_t) (2 * cfg.conv_kernel_size * (cfg.hidden_size / cfg.conv_group_size));
        const size_t gqa = (size_t) (cfg.num_heads / cfg.num_kv_heads);
        const size_t n_tiles = (size_t) cfg.num_kv_heads * (gqa / 4);
        const size_t x_max = std::max({N, I, hq});
        const size_t xq_head_b = kernels::native_q8_1_bytes(cfg.hidden_size, kMsMaxHeadRows);
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            return cudaMalloc((void**) p, cnt * sizeof(T)) == cudaSuccess;
        };
        int32_t* m_out_tmp = nullptr;
        const bool ok =
            alloc_mapped(256 * sizeof(int32_t), (void**) &h_ms_meta, (void**) &m_ms_meta) &&
            dev(&d_ms_meta, 256) &&
            alloc_mapped(128 * sizeof(int32_t), (void**) &h_ms_out, (void**) &m_out_tmp) &&
            alloc_mapped(size_t(kMsMaxSlots) * N * sizeof(float), (void**) &h_ms_anchor_emb, (void**) &m_ms_anchor_emb) &&
            dev(&ms_taps_cat, size_t(kMsMaxCtxRows) * tap_n) &&
            dev(&ms_rt_ctx, size_t(kMsMaxCtxRows) * 128) &&
            dev(&ms_rt_blk, size_t(kMsMaxBlkRows) * 128) &&
            dev(&ms_xqc, size_t(kMsMaxCtxRows) * tap_n + 4096) &&
            dev(&ms_xdc, size_t(kMsMaxCtxRows) * (tap_n / 32) + 64) &&
            dev(&ms_xqp, size_t(kMsMaxBlkRows) * x_max + 4096) &&
            dev(&ms_xdp, size_t(kMsMaxBlkRows) * (x_max / 32) + 64) &&
            dev(&ms_xq_head, xq_head_b) &&
            dev(&ms_fcy, size_t(kMsMaxCtxRows) * N) &&
            dev(&ms_hctx, size_t(kMsMaxCtxRows) * N) &&
            dev(&ms_kc, size_t(kMsMaxCtxRows) * hkv) &&
            dev(&ms_vc, size_t(kMsMaxCtxRows) * hkv) &&
            dev(&ms_h, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_xn, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_xc, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_dyn, size_t(kMsMaxBlkRows) * dyn_s) &&
            dev(&ms_q, size_t(kMsMaxBlkRows) * hq) &&
            dev(&ms_qn, size_t(kMsMaxBlkRows) * hq) &&
            dev(&ms_k, size_t(kMsMaxBlkRows) * hkv) &&
            dev(&ms_v, size_t(kMsMaxBlkRows) * hkv) &&
            dev(&ms_kblk, size_t(kMsMaxBlkRows) * hkv) &&
            dev(&ms_ao, size_t(kMsMaxBlkRows) * hq) &&
            dev(&ms_o, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_gate, size_t(kMsMaxBlkRows) * I) &&
            dev(&ms_up, size_t(kMsMaxBlkRows) * I) &&
            dev(&ms_swi, size_t(kMsMaxBlkRows) * I) &&
            dev(&ms_mlp, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_part, size_t(kMsMaxSlots) * size_t(kMaxAttnChunks) * n_tiles * 32u * 130u) &&
            dev(&ms_fn, size_t(kMsMaxBlkRows) * N) &&
            dev(&ms_mask_fn, size_t(kMsMaxHeadRows) * N) &&
            (cudaMalloc((void**) &ms_logits, need_logits) == cudaSuccess) &&
            (!poly::metal_dense_a10_enabled() || dev(&ms_xh_head, size_t(kMsMaxHeadRows) * N)) &&
            dev(&ms_topval, size_t(kMsMaxHeadRows) * kTopK) &&
            dev(&ms_toptok, size_t(kMsMaxHeadRows) * kTopK) &&
            dev(&ms_topscratch, size_t(kMsMaxHeadRows) * kTopBlocks * kTopK * 2) &&
            dev(&ms_hsel, size_t(kMsMaxHeadRows) * (size_t) cfg.selector_rank);
        if (!ok) {
            free_ms_scratch();
            err = "dflash2_poly: alloc multi-slot scratch failed";
            return false;
        }
        ms_out_tok = m_out_tmp;
        ms_out_prob = reinterpret_cast<float*>(m_out_tmp + 64);
        ms_logits_bytes = need_logits;
        ms_ready = true;
        if (wquant == WeightQuant::kQ8_0 && df2_a10_enabled_impl()) {
            (void) ensure_xh_ms();
        }
        return true;
    }

    bool record_ms_context(int n_ctx, cudaStream_t st, std::string& err) {
        try {
            const int tap_n = (int) cfg.tap_layers.size() * cfg.hidden_size;
            const bool bf16 = (wquant == WeightQuant::kBF16);
            const bool a10_fc = can_a10_gemm(n_ctx, tap_n, ms_xh_ctx, ms_xh_ctx_elems);
            const bool a10_kv = can_a10_gemm(n_ctx, cfg.hidden_size, ms_xh_ctx, ms_xh_ctx_elems);
            {
                Df2Args a;
                a.p[0] = d_ms_meta;
                a.p[1] = m_ms_meta;
                a.n[0] = 96;
                const gpu::metal::Access modes[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
                const size_t sizes[2] = {96u * 4u, 96u * 4u};
                run_df2("df2_copy_i32", a, st, {1, 1, 1}, 96, {a.p, 2, true, nullptr, modes, sizes});
            }
            launch_rope_table(d_ms_meta + 0, n_ctx, ms_rt_ctx, st);
            if (a10_fc) {
                launch_f32_to_half(ms_taps_cat, ms_xh_ctx, int64_t(n_ctx) * int64_t(tap_n), st);
            } else if (!bf16) {
                launch_quant_rows(ms_taps_cat, tap_n, ms_xqc, ms_xdc, n_ctx, st);
            }
            {
                const MatSlot* fcm[1] = {&fc_w};
                float* fco[1] = {ms_fcy};
                launch_gemm(fcm, fco, 1, ms_taps_cat, ms_xqc, ms_xdc, n_ctx, st, a10_fc ? ms_xh_ctx : nullptr);
            }
            launch_rms_quant(ms_fcy, hidden_norm, bf16 ? ms_hctx : nullptr, cfg.hidden_size, cfg.rms_norm_eps,
                             (bf16 || a10_kv) ? nullptr : ms_xqc, (bf16 || a10_kv) ? nullptr : ms_xdc, n_ctx, st,
                             a10_kv ? ms_xh_ctx : nullptr);

            const size_t kv_all_ring_b = size_t(n_rings) * kv_ring_slot_bytes();
            const size_t tag_all_b = size_t(n_rings) * size_t(kRing) * 8u;
            const size_t kv_b = size_t(n_ctx) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {ms_kc, ms_vc};
                launch_gemm(ms, os, 2, ms_hctx, ms_xqc, ms_xdc, n_ctx, st, a10_kv ? ms_xh_ctx : nullptr);

                Df2Args a;
                a.p[0] = ms_kc;
                a.p[1] = ms_vc;
                a.p[2] = L.k_norm;
                a.p[3] = d_ms_meta + 0;    // ctx_pos[0..n_ctx-1]
                a.p[4] = ms_rt_ctx;
                a.p[5] = kring[l];
                a.p[6] = vring[l];
                a.p[7] = (l == 0) ? tag : nullptr;
                a.p[8] = d_ms_meta + 64;   // ctx_epoch[0..n_ctx-1]
                a.p[9] = d_ms_meta + 32;   // ctx_ring[0..n_ctx-1]
                a.n[0] = kRing;
                a.n[1] = cfg.num_kv_heads;
                a.f[0] = cfg.rms_norm_eps;
                const gpu::metal::Access modes[10] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R,
                    gpu::metal::Access::R};
                const size_t sizes[10] = {
                    kv_b, kv_b, size_t(kHd) * 4u, size_t(n_ctx) * 4u, size_t(n_ctx) * 128u * 4u,
                    kv_all_ring_b, kv_all_ring_b, (l == 0) ? tag_all_b : 0u,
                    size_t(n_ctx) * 4u, size_t(n_ctx) * 4u};
                run_df2(kv_fp16 ? "df2_kv_ring_slots_f16" : "df2_kv_ring_slots", a, st,
                        {uint32_t(n_ctx), uint32_t(cfg.num_kv_heads), 1}, kHd,
                        {a.p, 10, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool record_ms_block_and_select(int S, int nd, cudaStream_t st, std::string& err) {
        try {
            const int B = cfg.block_size;
            const int M = S * B;
            const int H_all = S * nd;
            const int N = cfg.hidden_size;
            const int I = cfg.intermediate_size;
            const int G = cfg.conv_group_size;
            const int dyn_stride = 2 * cfg.conv_kernel_size * (N / G);
            const int dyn_half = cfg.conv_kernel_size * (N / G);
            const bool bf16 = (wquant == WeightQuant::kBF16);
            const int gqa = cfg.num_heads / cfg.num_kv_heads;
            const int q_tiles = gqa / 4;
            const int n_tiles = cfg.num_kv_heads * q_tiles;
            const int win = cfg.use_sliding_window ? cfg.sliding_window : 0;
            const int causal = cfg.is_causal ? 1 : 0;

            {
                Df2Args a;
                a.p[0] = d_ms_meta + 96;
                a.p[1] = m_ms_meta + 96;
                a.n[0] = 160;
                const gpu::metal::Access modes[2] = {gpu::metal::Access::W, gpu::metal::Access::R};
                const size_t sizes[2] = {160u * 4u, 160u * 4u};
                run_df2("df2_copy_i32", a, st, {1, 1, 1}, 160, {a.p, 2, true, nullptr, modes, sizes});
            }

            launch_rope_table(d_ms_meta + 96, M, ms_rt_blk, st);

            if (embed_kind == EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = tok_embd_dev;
                a.p[1] = d_ms_meta + 160;
                a.p[2] = ms_h;
                a.i64[0] = tok_embd_vocab;
                a.n[0] = (int) tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(M) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(M), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(d_ms_meta + 160, M, ms_h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = m_ms_anchor_emb;
                a.p[1] = mask_emb_dev;
                a.p[2] = ms_h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(S) * size_t(N) * 4u, size_t(N) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill_slots", a, st, {grid_div(N, 256), uint32_t(S), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            const int hq = cfg.num_heads * kHd;
            const bool a10_ms_blk = can_a10_gemm(M, N, ms_xh_blk, ms_xh_blk_elems) &&
                                    can_a10_gemm(M, hq, ms_xh_blk, ms_xh_blk_elems) &&
                                    can_a10_gemm(M, I, ms_xh_blk, ms_xh_blk_elems);
            const bool a10_ms_sel = can_a10_gemm(H_all, N, ms_xh_blk, ms_xh_blk_elems);

            launch_rms_quant(ms_h, layers[0].input_norm, ms_xn, N, cfg.rms_norm_eps,
                             (bf16 || a10_ms_blk) ? nullptr : ms_xqp, (bf16 || a10_ms_blk) ? nullptr : ms_xdp, M, st,
                             a10_ms_blk ? ms_xh_blk : nullptr);

            const size_t kv_all_ring_b = size_t(n_rings) * kv_ring_slot_bytes();
            const size_t tag_all_b = size_t(n_rings) * size_t(kRing) * 8u;
            const size_t part_all_b = size_t(S) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;

            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {ms_dyn};
                    launch_gemm(m, y, 1, ms_xn, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                launch_conv_quant(ms_xn, ms_dyn, dyn_stride, L.attn_conv_base, N, G,
                                  bf16 ? ms_xc : nullptr, (bf16 || a10_ms_blk) ? nullptr : ms_xqp,
                                  (bf16 || a10_ms_blk) ? nullptr : ms_xdp, M, st, B,
                                  a10_ms_blk ? ms_xh_blk : nullptr);
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {ms_q, ms_k, ms_v};
                    launch_gemm(m, y, 3, ms_xc, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                {
                    Df2Args a;
                    a.p[0] = ms_q;
                    a.p[1] = ms_k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = ms_rt_blk;
                    a.p[5] = ms_qn;
                    a.p[6] = ms_kblk;
                    a.n[0] = cfg.num_heads;
                    a.n[1] = cfg.num_kv_heads;
                    a.f[0] = cfg.rms_norm_eps;
                    const size_t qb = size_t(M) * size_t(cfg.num_heads) * size_t(kHd) * 4u;
                    const size_t kb = size_t(M) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(M) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(M), uint32_t(cfg.num_heads + cfg.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                {
                    Df2Args a;
                    a.p[0] = ms_qn;
                    a.p[1] = kring[l];
                    a.p[2] = vring[l];
                    a.p[3] = ms_kblk;
                    a.p[4] = ms_v;
                    a.p[5] = d_ms_meta + 224;  // slot_s[0..S-1]
                    a.p[6] = ms_part;
                    a.p[7] = tag;
                    a.p[8] = d_ms_meta + 232;  // slot_epoch[0..S-1]
                    a.p[9] = nullptr;
                    a.p[10] = nullptr;
                    a.p[11] = d_ms_meta + 240; // slot_ring[0..S-1]
                    a.n[0] = kRing;
                    a.n[1] = win;
                    a.n[2] = cfg.num_heads;
                    a.n[3] = cfg.num_kv_heads;
                    a.n[4] = q_tiles;
                    a.n[5] = B;
                    a.n[6] = causal;
                    a.n[7] = 0;
                    a.n[8] = 1;                // multi_slot = 1
                    const gpu::metal::Access modes[12] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
                    const size_t sizes[12] = {
                        size_t(M) * size_t(cfg.num_heads) * size_t(kHd) * 4u, kv_all_ring_b, kv_all_ring_b,
                        size_t(M) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
                        size_t(M) * size_t(cfg.num_kv_heads) * size_t(kHd) * 4u,
                        size_t(S) * 4u, part_all_b, tag_all_b, size_t(S) * 4u,
                        0u, 0u, size_t(S) * 4u};
                    run_df2(kv_fp16 ? "df2_attn_part_f16" : "df2_attn_part", a, st,
                            {uint32_t(n_tiles * B), uint32_t(kMaxAttnChunks), uint32_t(S)}, 128,
                            {a.p, 12u, true, nullptr, modes, sizes});
                }
                {
                    const bool write_q8 = !bf16 && !a10_ms_blk;
                    Df2Args a;
                    a.p[0] = ms_part;
                    a.p[1] = d_ms_meta + 224;
                    a.p[2] = bf16 ? ms_ao : nullptr;
                    a.p[3] = write_q8 ? ms_xqp : nullptr;
                    a.p[4] = write_q8 ? ms_xdp : nullptr;
                    a.p[5] = a10_ms_blk ? ms_xh_blk : nullptr;
                    a.n[0] = win;
                    a.n[1] = cfg.num_heads;
                    a.n[2] = cfg.num_kv_heads;
                    a.n[3] = q_tiles;
                    a.n[4] = B;
                    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                                         gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sizes[6] = {part_all_b, size_t(S) * 4u,
                                             bf16 ? size_t(M) * size_t(hq) * 4u : 0u,
                                             write_q8 ? size_t(M) * size_t(hq) : 0u,
                                             write_q8 ? size_t(M) * size_t(hq >> 5) * 4u : 0u,
                                             a10_ms_blk ? size_t(M) * size_t(hq) * 2u : 0u};
                    run_df2("df2_attn_merge", a, st, {uint32_t(n_tiles * 32), uint32_t(S), 1}, kHd,
                            {a.p, a10_ms_blk ? 6u : 5u, true, nullptr, modes, sizes});
                }
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {ms_o};
                    launch_gemm(m, y, 1, ms_ao, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                launch_conv_rms_quant(ms_o, ms_dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, ms_h,
                                      L.post_attn_norm, ms_xn, N, G, cfg.rms_norm_eps,
                                      (bf16 || a10_ms_blk) ? nullptr : ms_xqp,
                                      (bf16 || a10_ms_blk) ? nullptr : ms_xdp, M, st, B,
                                      a10_ms_blk ? ms_xh_blk : nullptr);
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {ms_dyn};
                    launch_gemm(m, y, 1, ms_xn, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                launch_conv_quant(ms_xn, ms_dyn, dyn_stride, L.mlp_conv_base, N, G,
                                  bf16 ? ms_xc : nullptr, (bf16 || a10_ms_blk) ? nullptr : ms_xqp,
                                  (bf16 || a10_ms_blk) ? nullptr : ms_xdp, M, st, B,
                                  a10_ms_blk ? ms_xh_blk : nullptr);
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {ms_gate, ms_up};
                    launch_gemm(m, y, 2, ms_xc, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                launch_swiglu_quant(ms_gate, ms_up, I, bf16 ? ms_swi : nullptr,
                                    (bf16 || a10_ms_blk) ? nullptr : ms_xqp,
                                    (bf16 || a10_ms_blk) ? nullptr : ms_xdp, M, st,
                                    a10_ms_blk ? ms_xh_blk : nullptr);
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {ms_mlp};
                    launch_gemm(m, y, 1, ms_swi, ms_xqp, ms_xdp, M, st, a10_ms_blk ? ms_xh_blk : nullptr);
                }
                const float* next_gamma = (l + 1 < cfg.num_layers) ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = (l + 1 < cfg.num_layers) ? ms_xn : ms_fn;
                const bool is_last = (l + 1 == cfg.num_layers);
                const bool quant_next = (!bf16) && (!is_last) && (!a10_ms_blk);
                const bool write_xh_next = (!is_last) && a10_ms_blk;
                launch_conv_rms_quant(ms_mlp, ms_dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, ms_h,
                                      next_gamma, next_out, N, G, cfg.rms_norm_eps,
                                      quant_next ? ms_xqp : nullptr, quant_next ? ms_xdp : nullptr, M, st, B,
                                      write_xh_next ? ms_xh_blk : nullptr);
            }

            // Gather mask rows (s * B + 1 .. s * B + nd) -> ms_mask_fn[0..H_all-1]
            {
                Df2Args a;
                a.p[0] = ms_fn;
                a.p[1] = ms_mask_fn;
                a.n[0] = N;
                a.n[1] = B;
                a.n[2] = nd;
                const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[2] = {size_t(M) * size_t(N) * 4u, size_t(H_all) * size_t(N) * 4u};
                run_df2("df2_gather_mask_rows", a, st, {grid_div(N, 256), uint32_t(H_all), 1}, 256,
                        {a.p, 2, true, nullptr, modes, sizes});
            }

            if (a10_ms_sel) {
                launch_f32_to_half(ms_mask_fn, ms_xh_blk, int64_t(H_all) * int64_t(N), st);
            } else if (!bf16) {
                launch_quant_rows(ms_mask_fn, N, ms_xqp, ms_xdp, H_all, st);
            }
            {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {ms_hsel};
                launch_gemm(m, y, 1, ms_mask_fn, ms_xqp, ms_xdp, H_all, st, a10_ms_sel ? ms_xh_blk : nullptr);
            }

            const int64_t lcols = head_tile_q6k_n8 ? head_pad_rows : n_dvocab;
            if (head_tile_q6k_n8) {
                for (int r0 = 0; r0 < H_all; r0 += 32) {
                    const int rc = std::min(32, H_all - r0);
                    poly::planar_q6_n8_gemm_f32(
                        head_w, ms_mask_fn + size_t(r0) * size_t(N),
                        ms_logits + size_t(r0) * size_t(lcols),
                        N, (int) head_pad_rows, rc, st, poly::metal_fast_math_enabled());
                }
            } else if (head_type == 0u) {
                gemv_f32(static_cast<const float*>(head_w), ms_mask_fn, ms_logits, N, (int) n_dvocab, (int) n_dvocab,
                         H_all, st);
            } else if (head_type == 30u) {
                gemv_bf16(static_cast<const uint16_t*>(head_w), ms_mask_fn, ms_logits, N, (int) n_dvocab,
                          (int) n_dvocab, H_all, st);
            } else {
                bool head_done = false;
                if (poly::metal_dense_a10_enabled() && !head_indexed && ms_xh_head != nullptr &&
                    H_all <= kMsMaxHeadRows &&
                    !(head_type == 8u && poly::metal_planar_q8_is_registered(head_w)) &&
                    (head_planar_q6k || n_dvocab >= 4096)) {
                    const int max_r = poly::metal_a10_max_decode_rows();
                    bool all_chunks_ok = true;
                    for (int r0 = 0; r0 < H_all; r0 += max_r) {
                        const int rc = std::min(max_r, H_all - r0);
                        if (!poly::metal_dense_a10_head_fits((int) head_type, N, (int) n_dvocab, rc, head_planar_q6k)) {
                            all_chunks_ok = false;
                            break;
                        }
                    }
                    if (all_chunks_ok) {
                        bool ok_a10 = true;
                        for (int r0 = 0; r0 < H_all; r0 += max_r) {
                            const int rc = std::min(max_r, H_all - r0);
                            uint16_t* const xh_dst = ms_xh_head + size_t(r0) * size_t(N);
                            poly::metal_detail::dense_a10_f32_to_half_raw(
                                ms_mask_fn + size_t(r0) * size_t(N), xh_dst, rc * N, st);
                            if (!poly::metal_dense_a10_mul_f16_head(
                                    (int) head_type, head_w, xh_dst, ms_logits + size_t(r0) * size_t(n_dvocab),
                                    N, (int) n_dvocab, rc, head_planar_q6k, st)) {
                                ok_a10 = false;
                                break;
                            }
                        }
                        head_done = ok_a10;
                    }
                }
                if (!head_done) {
                    bool planar_done = false;
                    if (head_type == 14u && poly::metal_planar_pack_registry_active()) {
                        int64_t no_full = 0;
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            if (poly::metal_planar_pack_query_entry(idx_w, nullptr, &no_full) ==
                                poly::PlanarPackFormat::Q6_K_N8) {
                                poly::planar_q6_n8_gemm_f32_indexed(
                                    idx_w, dvocab, (int) n_dvocab, (int) no_full,
                                    ms_mask_fn, ms_logits, N, H_all, st, poly::metal_fast_math_enabled());
                                planar_done = true;
                            }
                        } else if (poly::metal_planar_pack_query_entry(head_w, nullptr, &no_full) ==
                                   poly::PlanarPackFormat::Q6_K_N8) {
                            if (n_dvocab != no_full && ((n_dvocab & 7) != 0 || (no_full & 7) != 0)) {
                                poly::metal_planar_q6_n8_abort_unsupported("dflash2_ms(unaligned head slice)", head_w);
                            }
                            poly::planar_q6_n8_gemm_f32(
                                head_w, ms_mask_fn, ms_logits, N, (int) n_dvocab, H_all, st,
                                poly::metal_fast_math_enabled());
                            planar_done = true;
                        }
                    }
                    if (!planar_done) {
                        kernels::native_quantize_q8_1(ms_mask_fn, ms_xq_head, N, H_all, st);
                        const size_t x_row_b = kernels::native_q8_1_bytes(N);
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            for (int r0 = 0; r0 < H_all; r0 += 8) {
                                const int rc = std::min(8, H_all - r0);
                                mmvq_rows_indexed((int) head_type, idx_w, dvocab,
                                                  static_cast<const uint8_t*>(ms_xq_head) + size_t(r0) * x_row_b,
                                                  ms_logits + size_t(r0) * size_t(n_dvocab), N, (int) n_dvocab, rc, st);
                            }
                        } else {
                            const int step = std::max(1, kernels::native_mmvq_max_rows((int) head_type, N, (int) n_dvocab));
                            for (int r0 = 0; r0 < H_all; r0 += step) {
                                const int rc = std::min(step, H_all - r0);
                                kernels::native_mmvq((int) head_type, head_w,
                                                     static_cast<const uint8_t*>(ms_xq_head) + size_t(r0) * x_row_b,
                                                     ms_logits + size_t(r0) * size_t(n_dvocab), N, (int) n_dvocab, rc, st);
                            }
                        }
                    }
                }
            }
            if (head_scale != 1.0f) axpy(ms_logits, head_scale, ms_logits, (int) (H_all * lcols), false, st);

            float* cval = reinterpret_cast<float*>(ms_topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(ms_topscratch + (size_t) H_all * kTopBlocks * kTopK);
            const size_t top_tmp_b = size_t(H_all) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = ms_logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) n_dvocab;
                a.n[1] = head_tile_q6k_n8 ? (int) head_pad_rows : 0;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(H_all) * size_t(lcols) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(H_all), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = dvocab;
                a.p[3] = ms_topval;
                a.p[4] = ms_toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, dvocab ? size_t(n_dvocab) * 4u : 0u,
                                         size_t(H_all) * size_t(kTopK) * 4u, size_t(H_all) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(H_all), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = ms_hsel;
                a.p[1] = ms_topval;
                a.p[2] = ms_toptok;
                a.p[3] = pred_cb;
                a.p[4] = succ_cb;
                a.p[5] = d_ms_meta + 248;  // slot_anchor[0..S-1]
                a.p[6] = ms_out_tok;
                a.p[7] = ms_out_prob;
                a.i64[0] = cfg.vocab_size;
                a.n[0] = cfg.selector_rank;
                a.n[1] = nd;
                a.f[0] = cfg.output_multiplier;
                a.f[1] = cfg.logit_softcap;
                const size_t cb_b = cb_q4 ? size_t(cfg.vocab_size) * size_t(cfg.selector_rank >> 5) * 18u
                                          : size_t(cfg.vocab_size) * size_t(cfg.selector_rank) * 2u;
                const gpu::metal::Access modes[8] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[8] = {
                    size_t(H_all) * size_t(cfg.selector_rank) * 4u,
                    size_t(H_all) * size_t(kTopK) * 4u,
                    size_t(H_all) * size_t(kTopK) * 4u,
                    cb_b, cb_b, size_t(S) * 4u, size_t(S) * 32u, size_t(S) * 32u};
                run_df2(cb_q4 ? "df2_select_q4" : "df2_select_bf16", a, st, {uint32_t(S), 1, 1}, 256,
                        {a.p, 8, true, nullptr, modes, sizes});
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    bool capture_ms_ctx_graph(int n_ctx, std::string& err) {
        if (n_ctx < 1 || n_ctx > kMsMaxCtxRows) return false;
        if (ms_ctx_exec[n_ctx]) return true;
        cudaStreamSynchronize(cs);
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: ms_ctx cudaStreamBeginCapture failed";
            return false;
        }
        const bool ok = record_ms_context(n_ctx, cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&ms_ctx_exec[n_ctx], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: ms_ctx graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(ms_ctx_exec[n_ctx], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool capture_ms_blk_graph(int S, int nd, std::string& err) {
        if (S < 1 || S > kMsMaxSlots || nd < 1 || nd > kMaxDrafts) return false;
        if (ms_blk_exec[S][nd]) return true;
        if (!ensure_planar_q6_n8_head_scratch(cs, S * nd)) {
            err = "dflash2_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
            return false;
        }
        cudaStreamSynchronize(cs);
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2_poly: ms_blk cudaStreamBeginCapture failed";
            return false;
        }
        const bool ok = record_ms_block_and_select(S, nd, cs, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            return false;
        }
        if (ce != cudaSuccess || cudaGraphInstantiate(&ms_blk_exec[S][nd], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2_poly: ms_blk graph capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        record_graphs_head_state();
        cudaGraphDestroy(graph);
        cudaGraphUpload(ms_blk_exec[S][nd], cs);
        cudaStreamSynchronize(cs);
        return true;
    }
};

// ============================================================================
// Public DFlash2Drafter implementation
// ============================================================================

DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
DFlash2Drafter::~DFlash2Drafter() { delete impl_; }

bool DFlash2Drafter::validate_taps(int target_n_layer, std::string& err) const {
    if (!impl_ || impl_->cfg.tap_layers.empty()) {
        err = "dflash2_poly: tap_layers is empty";
        return false;
    }
    for (size_t i = 0; i < impl_->cfg.tap_layers.size(); ++i) {
        const int t = impl_->cfg.tap_layers[i];
        if (t < 0 || (target_n_layer > 0 && t >= target_n_layer)) {
            err = "dflash2_poly: tap layer " + std::to_string(t) + " out of range [0, " +
                  std::to_string(target_n_layer) + ")";
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (impl_->cfg.tap_layers[j] == t) {
                err = "dflash2_poly: duplicate tap layer " + std::to_string(t);
                return false;
            }
        }
    }
    return true;
}

bool DFlash2Drafter::load(const std::string& path, int device, std::string& err, const LoadOptions& opts) {
    impl_->release_all();
    namespace fs = std::filesystem;
    std::string cfg_path, st_path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        cfg_path = (fs::path(path) / "config.json").string();
        st_path = (fs::path(path) / "model.safetensors").string();
    } else {
        st_path = path;
        cfg_path = (fs::path(path).parent_path() / "config.json").string();
    }

    std::string cfg_text;
    {
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) {
            err = "dflash2_poly: cannot open " + cfg_path;
            return false;
        }
        cfg_text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    JsonVal jcfg;
    std::string jerr;
    if (!JsonParser(cfg_text).parse(jcfg, jerr) || jcfg.type != JsonVal::kObj) {
        err = "dflash2_poly: malformed " + cfg_path + " (" + jerr + ")";
        return false;
    }

    Config& C = impl_->cfg;
    C = Config{};
    auto get_i = [&](const JsonVal& obj, const char* k, int def) -> int {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (int) v->i64 : def;
    };
    auto get_i64 = [&](const JsonVal& obj, const char* k, int64_t def) -> int64_t {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? v->i64 : def;
    };
    auto get_f = [&](const JsonVal& obj, const char* k, float def) -> float {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kNum) ? (float) v->num : def;
    };
    auto get_b = [&](const JsonVal& obj, const char* k, bool def) -> bool {
        const JsonVal* v = obj.get(k);
        return (v && v->type == JsonVal::kBool) ? v->b : def;
    };

    C.hidden_size = get_i(jcfg, "hidden_size", 0);
    C.num_layers = get_i(jcfg, "num_hidden_layers", 0);
    C.num_heads = get_i(jcfg, "num_attention_heads", 0);
    C.num_kv_heads = get_i(jcfg, "num_key_value_heads", 0);
    C.head_dim = get_i(jcfg, "head_dim", 128);
    C.intermediate_size = get_i(jcfg, "intermediate_size", 0);
    C.vocab_size = get_i64(jcfg, "draft_vocab_size", get_i64(jcfg, "vocab_size", 0));
    C.block_size = get_i(jcfg, "block_size", 8);
    C.sliding_window = get_i(jcfg, "sliding_window", 2048);
    C.use_sliding_window = get_b(jcfg, "use_sliding_window", true);
    C.is_causal = get_b(jcfg, "is_causal", false);
    C.use_gemma_norm = get_b(jcfg, "use_gemma_norm", false);
    C.rms_norm_eps = get_f(jcfg, "rms_norm_eps", 1e-6f);
    C.rope_theta = get_f(jcfg, "rope_theta", 10000.0f);
    if (const JsonVal* rs = jcfg.get("rope_scaling")) C.rope_theta = get_f(*rs, "rope_theta", C.rope_theta);
    if (const JsonVal* rp = jcfg.get("rope_parameters")) C.rope_theta = get_f(*rp, "rope_theta", C.rope_theta);

    const JsonVal* dc = jcfg.get("dflash_config");
    if (!dc || dc->type != JsonVal::kObj) {
        err = "dflash2_poly: config.json missing dflash_config object";
        return false;
    }
    C.block_size = get_i(*dc, "block_size", C.block_size);
    C.mask_token_id = get_i(*dc, "mask_token_id", -1);
    C.conv_kernel_size = get_i(*dc, "conv_kernel_size", 2);
    C.conv_group_size = get_i(*dc, "conv_group_size", 16);
    C.selector_rank = get_i(*dc, "selector_rank", 256);
    C.selector_top_k = get_i(*dc, "selector_top_k", 16);
    C.output_multiplier = get_f(*dc, "output_multiplier", 1.0f);
    C.logit_softcap = get_f(*dc, "final_logit_softcapping", 0.0f);
    if (const JsonVal* tl = dc->get("target_layer_ids"); tl && tl->type == JsonVal::kArr) {
        for (const auto& x : tl->arr) {
            if (x.type != JsonVal::kNum) {
                err = "dflash2_poly: non-numeric entry in target_layer_ids";
                return false;
            }
            C.tap_layers.push_back((int) x.i64);
        }
    }

    if (!validate_taps(opts.target_n_layer, err)) return false;
    if (opts.target_n_embd > 0 && C.hidden_size != opts.target_n_embd) {
        err = "dflash2_poly: hidden_size " + std::to_string(C.hidden_size) + " != target n_embd " +
              std::to_string(opts.target_n_embd);
        return false;
    }
    if (opts.target_n_vocab > 0 && C.vocab_size > opts.target_n_vocab) {
        err = "dflash2_poly: draft vocab " + std::to_string(C.vocab_size) + " > target n_vocab " +
              std::to_string(opts.target_n_vocab);
        return false;
    }
    if (C.hidden_size <= 0 || C.hidden_size % 512 != 0 || C.hidden_size > 3072 ||
        C.intermediate_size <= 0 || C.intermediate_size % 512 != 0 ||
        C.num_layers < 1 || C.num_layers > 8 || C.head_dim != kHd ||
        C.num_kv_heads < 1 || C.num_kv_heads > 16 || C.num_heads < C.num_kv_heads ||
        C.num_heads % C.num_kv_heads != 0 || ((C.num_heads / C.num_kv_heads) % 4) != 0 ||
        C.block_size < 2 || C.block_size > kMaxRows || C.conv_kernel_size != 2 ||
        C.conv_group_size <= 0 || C.hidden_size % C.conv_group_size != 0 ||
        ((2 * C.conv_kernel_size * (C.hidden_size / C.conv_group_size)) % 16) != 0 ||
        C.selector_rank != 256 || C.selector_top_k != kTopK ||
        (C.use_sliding_window && (C.sliding_window < C.block_size || C.sliding_window + 16 > kRing)) ||
        C.vocab_size <= 0 || C.mask_token_id < 0 || C.mask_token_id >= C.vocab_size) {
        err = "dflash2_poly: unsupported drafter geometry in " + cfg_path;
        return false;
    }

    WeightQuant wq = opts.quant;
    if (wq == WeightQuant::kAuto) {
        wq = WeightQuant::kQ8_0;
        if (const char* e = std::getenv("STRATA_POLY_DF2_QUANT"); e && *e) {
            if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0) wq = WeightQuant::kBF16;
            else if (std::strcmp(e, "q8_0") == 0 || std::strcmp(e, "Q8_0") == 0 || std::strcmp(e, "q8") == 0)
                wq = WeightQuant::kQ8_0;
            else if (std::strcmp(e, "q4_0") == 0 || std::strcmp(e, "Q4_0") == 0 || std::strcmp(e, "q4") == 0)
                wq = WeightQuant::kQ4_0;
        }
    }
    impl_->wquant = wq;
    impl_->cb_q4 = opts.codebook_q4;
    if (const char* e = std::getenv("STRATA_POLY_DF2_CB_Q4"); e && *e) impl_->cb_q4 = (e[0] == '1');

    SafeTensorsFile st;
    if (!st.open(st_path, err)) return false;

    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int DYN_R = 2 * C.conv_kernel_size * (N / C.conv_group_size);
    const int R = C.selector_rank;

    struct PlanItem {
        std::string name;
        enum Kind { kMat, kNormF32, kBaseF32, kCodebook } kind;
        int64_t rows = 0, cols = 0;
        size_t dst_off = 0, dst_bytes = 0;
        bool gemma_add1 = false;
    };
    std::vector<PlanItem> plan;
    size_t blob_bytes = 0;
    size_t max_src_bytes = 0;

    auto add_item = [&](const std::string& name, PlanItem::Kind kind, int64_t rows, int64_t cols,
                        bool gemma_add1 = false) -> bool {
        const SafeTensorsFile::Entry* e = st.find(name);
        if (!e) {
            err = "dflash2_poly: missing tensor '" + name + "' in " + st_path;
            return false;
        }
        if (e->dtype != "BF16" && e->dtype != "F32") {
            err = "dflash2_poly: tensor '" + name + "' has unsupported dtype " + e->dtype;
            return false;
        }
        if (e->elements() != rows * cols) {
            err = "dflash2_poly: tensor '" + name + "' element count mismatch (got " + std::to_string(e->elements()) +
                  ", expected " + std::to_string(rows * cols) + ")";
            return false;
        }
        const size_t src_b = (size_t) (e->end - e->begin);
        max_src_bytes = std::max(max_src_bytes, src_b);

        size_t dst_b = 0;
        if (kind == PlanItem::kMat) {
            if (wq == WeightQuant::kBF16) dst_b = (size_t) rows * (size_t) cols * 2u;
            else if (wq == WeightQuant::kQ8_0) dst_b = (size_t) rows * (size_t) (cols / 32) * 34u;
            else dst_b = (size_t) rows * (size_t) (cols / 32) * 18u;
        } else if (kind == PlanItem::kNormF32 || kind == PlanItem::kBaseF32) {
            dst_b = (size_t) rows * (size_t) cols * 4u;
        } else {
            dst_b = impl_->cb_q4 ? ((size_t) rows * (size_t) (cols / 32) * 18u) : ((size_t) rows * (size_t) cols * 2u);
        }
        blob_bytes = align256(blob_bytes);
        plan.push_back(PlanItem{name, kind, rows, cols, blob_bytes, dst_b, gemma_add1});
        blob_bytes += dst_b;
        return true;
    };

    const bool gn = C.use_gemma_norm;
    if (!add_item("fc.weight", PlanItem::kMat, N, TAP_N)) return false;
    if (!add_item("hidden_norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("norm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
    if (!add_item("candidate_selector.hidden_projection.weight", PlanItem::kMat, R, N)) return false;
    if (!add_item("candidate_selector.predecessor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;
    if (!add_item("candidate_selector.successor_codebook", PlanItem::kCodebook, C.vocab_size, R)) return false;

    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        if (!add_item(p + "input_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "post_attention_layernorm.weight", PlanItem::kNormF32, 1, N, gn)) return false;
        if (!add_item(p + "self_attn.q_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "self_attn.k_norm.weight", PlanItem::kNormF32, 1, kHd, gn)) return false;
        if (!add_item(p + "attention_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "mlp_conv.base_kernel", PlanItem::kBaseF32, 4, N)) return false;
        if (!add_item(p + "attention_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "mlp_conv.kernel_projection.weight", PlanItem::kMat, DYN_R, N)) return false;
        if (!add_item(p + "self_attn.q_proj.weight", PlanItem::kMat, HQ, N)) return false;
        if (!add_item(p + "self_attn.k_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.v_proj.weight", PlanItem::kMat, KV, N)) return false;
        if (!add_item(p + "self_attn.o_proj.weight", PlanItem::kMat, N, HQ)) return false;
        if (!add_item(p + "mlp.gate_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.up_proj.weight", PlanItem::kMat, I, N)) return false;
        if (!add_item(p + "mlp.down_proj.weight", PlanItem::kMat, N, I)) return false;
    }
    blob_bytes = align256(blob_bytes);

    impl_->device = device;
    if (cudaStreamCreate(&impl_->cs) != cudaSuccess || cudaStreamCreate(&impl_->commit_cs) != cudaSuccess ||
        cudaEventCreateWithFlags(&impl_->ev_commit_done, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2_poly: failed creating Metal streams/events";
        impl_->release_all();
        return false;
    }
    if (const char* e = std::getenv("STRATA_POLY_DF2_TIMING"); e && e[0] == '1') {
        impl_->timing = true;
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }

    if (cudaMalloc((void**) &impl_->blob, blob_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating " + std::to_string(blob_bytes >> 20) + " MiB weight arena";
        impl_->release_all();
        return false;
    }
    impl_->vram += blob_bytes;

    uint8_t* tmp_dev = nullptr;
    if (cudaMalloc((void**) &tmp_dev, max_src_bytes) != cudaSuccess) {
        err = "dflash2_poly: failed allocating upload staging buffer";
        impl_->release_all();
        return false;
    }
    struct TmpGuard {
        uint8_t* p;
        ~TmpGuard() { if (p) cudaFree(p); }
    } tmp_guard{tmp_dev};

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        err = "dflash2_poly: cannot reopen " + st_path;
        impl_->release_all();
        return false;
    }
    std::vector<uint8_t> hbuf;
    std::unordered_map<std::string, size_t> slot_off;
    try {
        for (const PlanItem& item : plan) {
            const SafeTensorsFile::Entry* e = st.find(item.name);
            if (!st.read_into(sf, *e, hbuf, err)) {
                impl_->release_all();
                return false;
            }
            const int64_t nel = item.rows * item.cols;
            uint8_t* dst = impl_->blob + item.dst_off;
            slot_off[item.name] = item.dst_off;

            if (item.kind == PlanItem::kNormF32 || item.kind == PlanItem::kBaseF32) {
                if (e->dtype == "F32") {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    if (item.gemma_add1) {
                        Df2Args a;
                        a.p[0] = dst;
                        a.i64[0] = nel;
                        a.f[0] = 1.0f;
                        const gpu::metal::Access m[1] = {gpu::metal::Access::RW};
                        const size_t sz[1] = {size_t(nel) * 4u};
                        run_df2("df2_add_const_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                                {a.p, 1, true, nullptr, m, sz});
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nel;
                    a.f[0] = item.gemma_add1 ? 1.0f : 0.0f;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nel) * 4u};
                    run_df2("df2_bf16_to_f32", a, impl_->cs, {grid_div(nel, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else if (item.kind == PlanItem::kCodebook) {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: codebook '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (!impl_->cb_q4) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sz[2] = {hbuf.size(), size_t(nblk) * 18u};
                    run_df2("df2_bf16_to_q4_cb", a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256,
                            {a.p, 2, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            } else {
                if (e->dtype != "BF16") {
                    err = "dflash2_poly: matrix '" + item.name + "' must be BF16";
                    impl_->release_all();
                    return false;
                }
                if (wq == WeightQuant::kBF16) {
                    if (cudaMemcpy(dst, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                } else {
                    if (cudaMemcpy(tmp_dev, hbuf.data(), hbuf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "dflash2_poly: upload failed for " + item.name;
                        impl_->release_all();
                        return false;
                    }
                    const int64_t nblk = nel / 32;
                    Df2Args a;
                    a.p[0] = tmp_dev;
                    a.p[1] = dst;
                    const size_t q_bytes = (wq == WeightQuant::kQ8_0) ? size_t(nel) : size_t(nel / 2);
                    a.p[2] = dst + q_bytes;
                    a.i64[0] = nblk;
                    const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                    const size_t sz[3] = {hbuf.size(), q_bytes, size_t(nblk) * 2u};
                    run_df2(wq == WeightQuant::kQ8_0 ? "df2_bf16_to_q8_row" : "df2_bf16_to_q4_row",
                            a, impl_->cs, {grid_div(nblk, 256), 1, 1}, 256, {a.p, 3, true, nullptr, m, sz});
                    cudaStreamSynchronize(impl_->cs);
                }
            }
        }
        cudaStreamSynchronize(impl_->cs);
    } catch (const std::exception& ex) {
        err = std::string("dflash2_poly: Metal conversion failed: ") + ex.what();
        impl_->release_all();
        return false;
    }

    auto mat_slot = [&](const std::string& name, int rows, int cols) {
        return Impl::MatSlot{slot_off.at(name), rows, cols, wq};
    };
    auto f32_ptr = [&](const std::string& name) -> const float* {
        return reinterpret_cast<const float*>(impl_->blob + slot_off.at(name));
    };

    impl_->fc_w = mat_slot("fc.weight", N, TAP_N);
    impl_->sel_proj_w = mat_slot("candidate_selector.hidden_projection.weight", R, N);
    impl_->hidden_norm = f32_ptr("hidden_norm.weight");
    impl_->final_norm = f32_ptr("norm.weight");
    impl_->pred_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.predecessor_codebook"));
    impl_->succ_cb = reinterpret_cast<const uint16_t*>(impl_->blob + slot_off.at("candidate_selector.successor_codebook"));

    impl_->layers.resize((size_t) C.num_layers);
    for (int l = 0; l < C.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Impl::LayerWeights& L = impl_->layers[(size_t) l];
        L.input_norm = f32_ptr(p + "input_layernorm.weight");
        L.post_attn_norm = f32_ptr(p + "post_attention_layernorm.weight");
        L.q_norm = f32_ptr(p + "self_attn.q_norm.weight");
        L.k_norm = f32_ptr(p + "self_attn.k_norm.weight");
        L.attn_conv_base = f32_ptr(p + "attention_conv.base_kernel");
        L.mlp_conv_base = f32_ptr(p + "mlp_conv.base_kernel");
        L.attn_conv_proj = mat_slot(p + "attention_conv.kernel_projection.weight", DYN_R, N);
        L.mlp_conv_proj = mat_slot(p + "mlp_conv.kernel_projection.weight", DYN_R, N);
        L.q_proj = mat_slot(p + "self_attn.q_proj.weight", HQ, N);
        L.k_proj = mat_slot(p + "self_attn.k_proj.weight", KV, N);
        L.v_proj = mat_slot(p + "self_attn.v_proj.weight", KV, N);
        L.o_proj = mat_slot(p + "self_attn.o_proj.weight", N, HQ);
        L.gate_proj = mat_slot(p + "mlp.gate_proj.weight", I, N);
        L.up_proj = mat_slot(p + "mlp.up_proj.weight", I, N);
        L.down_proj = mat_slot(p + "mlp.down_proj.weight", N, I);
    }

    auto dev_alloc = [&](auto** p, size_t cnt) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, cnt * sizeof(T)) != cudaSuccess) return false;
        impl_->vram += cnt * sizeof(T);
        return true;
    };
    const size_t B = kMaxRows;
    const size_t CL = kLandingRows;
    const size_t max_k_act = std::max<size_t>({(size_t) TAP_N, (size_t) I, (size_t) HQ, (size_t) N});
    const int n_tiles = C.num_kv_heads * ((C.num_heads / C.num_kv_heads) / 4);

    bool ok = dev_alloc(&impl_->d_meta, 32) &&
              dev_alloc(&impl_->d_cmeta, 32) &&
              dev_alloc(&impl_->xq_head, kernels::native_q8_1_bytes(N, kMaxRows) + 4096) &&
              dev_alloc(&impl_->xqp, B * max_k_act + 4096) &&
              dev_alloc(&impl_->xdp, B * (max_k_act / 32) + 64) &&
              dev_alloc(&impl_->xqc, CL * (size_t) TAP_N + 4096) &&
              dev_alloc(&impl_->xdc, CL * ((size_t) TAP_N / 32) + 64) &&
              dev_alloc(&impl_->rt_ctx, 2 * CL * 128) &&
              dev_alloc(&impl_->rope_inv_hi, 64) &&
              dev_alloc(&impl_->rope_inv_lo, 64) &&
              dev_alloc(&impl_->fcy, CL * N) &&
              dev_alloc(&impl_->hctx, CL * N) &&
              dev_alloc(&impl_->kc, CL * KV) &&
              dev_alloc(&impl_->vc, CL * KV) &&
              dev_alloc(&impl_->h, B * N) &&
              dev_alloc(&impl_->xn, B * N) &&
              dev_alloc(&impl_->xc, B * N) &&
              dev_alloc(&impl_->dyn, B * DYN_R) &&
              dev_alloc(&impl_->q, B * HQ) &&
              dev_alloc(&impl_->qn, B * HQ) &&
              dev_alloc(&impl_->k, B * KV) &&
              dev_alloc(&impl_->v, B * KV) &&
              dev_alloc(&impl_->kblk, B * KV) &&
              dev_alloc(&impl_->ao, B * HQ) &&
              dev_alloc(&impl_->o, B * N) &&
              dev_alloc(&impl_->gate, B * I) &&
              dev_alloc(&impl_->up, B * I) &&
              dev_alloc(&impl_->swi, B * I) &&
              dev_alloc(&impl_->mlp, B * N) &&
              dev_alloc(&impl_->part, (size_t) kMaxAttnChunks * (size_t) n_tiles * 32 * 130) &&
              dev_alloc(&impl_->fn, B * N) &&
              dev_alloc(&impl_->topval, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->toptok, (size_t) kMaxDrafts * kTopK) &&
              dev_alloc(&impl_->hsel, (size_t) kMaxDrafts * R) &&
              dev_alloc(&impl_->topscratch, (size_t) kMaxDrafts * kTopBlocks * kTopK * 2) &&
              dev_alloc(&impl_->landing, CL * (size_t) TAP_N) &&
              dev_alloc(&impl_->tag, (size_t) kRing) &&
              dev_alloc(&impl_->d_slot_epochs, (size_t) kMaxBatchSlots);
    {
        const char* ce = std::getenv("STRATA_POLY_DF2_CHAIN");
        impl_->chain_on = !(ce && ce[0] == '0') && C.block_size >= 2;
    }
    impl_->kv_fp16 = df2_kv_fp16_enabled_impl();
    const size_t ring_bytes = impl_->kv_ring_bytes();
    const size_t spec_elems = (size_t) std::max(1, C.block_size - 1) * (size_t) C.num_kv_heads * (size_t) kHd;
    for (int l = 0; ok && l < C.num_layers; ++l) {
        ok = dev_alloc(&impl_->kring[l], ring_bytes) &&
             dev_alloc(&impl_->vring[l], ring_bytes);
        if (ok && impl_->chain_on) {
            ok = dev_alloc(&impl_->spec_k[l], spec_elems) && dev_alloc(&impl_->spec_v[l], spec_elems);
        }
    }
    if (!ok) {
        err = "dflash2_poly: failed allocating scratch/ring buffers on Metal";
        impl_->release_all();
        return false;
    }

    void *hd = nullptr, *dd = nullptr;
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_meta = static_cast<int32_t*>(hd);
    impl_->m_meta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(32 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped commit meta allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_cmeta = static_cast<int32_t*>(hd);
    impl_->m_cmeta = static_cast<int32_t*>(dd);
    if (!alloc_mapped(64 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped output allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_out = static_cast<int32_t*>(hd);
    impl_->out_tok = static_cast<int32_t*>(dd);
    impl_->out_prob = reinterpret_cast<float*>(dd) + 16;
    if (!alloc_mapped(4 * sizeof(int32_t), &hd, &dd)) {
        err = "dflash2_poly: mapped accept allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_acc = static_cast<int32_t*>(hd);
    impl_->d_acc = static_cast<int32_t*>(dd);
    if (!alloc_mapped(sizeof(PolyTreeSpec), &hd, &dd)) {
        err = "dflash2_poly: mapped tree allocation failed";
        impl_->release_all();
        return false;
    }
    impl_->h_tree = static_cast<PolyTreeSpec*>(hd);
    impl_->d_tree = static_cast<PolyTreeSpec*>(dd);
    fill_linear_poly_tree(*impl_->h_tree, C.block_size);

    impl_->rt_blk = impl_->rt_ctx + B * 128;
    impl_->ndraft = C.block_size - 1;

    cudaMemset(impl_->rt_ctx, 0, 2 * CL * 128 * sizeof(float));
    cudaMemset(impl_->tag, 0xff, (size_t) kRing * sizeof(int64_t));
    cudaMemset(impl_->d_slot_epochs, 0, (size_t) kMaxBatchSlots * sizeof(int32_t));
    cudaMemset(impl_->xqp, 0, B * max_k_act + 4096);
    cudaMemset(impl_->xdp, 0, (B * (max_k_act / 32) + 64) * sizeof(float));
    cudaMemset(impl_->xqc, 0, CL * (size_t) TAP_N + 4096);
    cudaMemset(impl_->xdc, 0, (CL * ((size_t) TAP_N / 32) + 64) * sizeof(float));
    cudaMemset(impl_->landing, 0, CL * (size_t) TAP_N * sizeof(float));
    for (int l = 0; l < C.num_layers; ++l) {
        cudaMemset(impl_->kring[l], 0, ring_bytes);
        cudaMemset(impl_->vring[l], 0, ring_bytes);
        if (impl_->spec_k[l]) cudaMemset(impl_->spec_k[l], 0, spec_elems * sizeof(float));
        if (impl_->spec_v[l]) cudaMemset(impl_->spec_v[l], 0, spec_elems * sizeof(float));
    }
    impl_->graph_attn_batch = impl_->can_attn_batch_f16();

    float inv_hi[64], inv_lo[64];
    for (int i = 0; i < 64; ++i) {
        const double inv = std::pow((double) C.rope_theta, -(double) (2 * i) / (double) kHd);
        inv_hi[i] = (float) inv;
        inv_lo[i] = (float) (inv - (double) inv_hi[i]);
    }
    cudaMemcpy(impl_->rope_inv_hi, inv_hi, sizeof(inv_hi), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->rope_inv_lo, inv_lo, sizeof(inv_lo), cudaMemcpyHostToDevice);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: init sync failed";
        impl_->release_all();
        return false;
    }

    if (impl_->wquant == WeightQuant::kQ8_0) {
        (void) df2_ctx_mpp_enabled_impl();
    }
    impl_->graph_ctx_mpp = (impl_->wquant == WeightQuant::kQ8_0 && df2_ctx_mpp_enabled_impl()) ? 1 : 0;
    impl_->loaded = true;
    return true;
}

bool DFlash2Drafter::bind_device_embed(const void* tok_embd_dev, uint32_t tok_type, int64_t n_vocab, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_device_embed()";
        return false;
    }
    if (!tok_embd_dev || n_vocab < impl_->cfg.vocab_size) {
        err = "dflash2_poly: invalid device token_embd pointer or vocab size";
        return false;
    }
    switch (tok_type) {
    case 0u: case 1u: case 2u: case 6u: case 8u:
    case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
        break;
    default:
        err = "dflash2_poly: unsupported device token_embd GGUF type " + std::to_string(tok_type);
        return false;
    }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kDeviceBuf;
    impl_->tok_embd_dev = tok_embd_dev;
    impl_->tok_embd_type = tok_type;
    impl_->tok_embd_vocab = n_vocab;
    impl_->embed_fn = nullptr;
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_embed_fn(EmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_embed_fn()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty EmbedFn";
        return false;
    }
    impl_->drop_graphs();
    impl_->embed_kind = Impl::EmbedKind::kCallback;
    impl_->embed_fn = std::move(fn);
    impl_->host_embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_host_embed(HostEmbedFn fn, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_host_embed()";
        return false;
    }
    if (!fn) {
        err = "dflash2_poly: empty HostEmbedFn";
        return false;
    }
    impl_->drop_graphs();
    const size_t N = (size_t) impl_->cfg.hidden_size;
    if (!impl_->mask_emb_dev) {
        if (cudaMalloc((void**) &impl_->mask_emb_dev, N * sizeof(float)) != cudaSuccess) {
            err = "dflash2_poly: failed allocating mask embedding buffer";
            return false;
        }
        impl_->vram += N * sizeof(float);
    }
    if (!impl_->h_anchor_emb) {
        void *hd = nullptr, *dd = nullptr;
        if (!alloc_mapped(N * sizeof(float), &hd, &dd)) {
            err = "dflash2_poly: failed allocating mapped anchor embedding buffer";
            return false;
        }
        impl_->h_anchor_emb = static_cast<float*>(hd);
        impl_->m_anchor_emb = static_cast<float*>(dd);
    }
    std::vector<float> mask_row(N);
    fn(impl_->cfg.mask_token_id, mask_row.data());
    if (cudaMemcpy(impl_->mask_emb_dev, mask_row.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2_poly: failed uploading mask token embedding";
        return false;
    }
    impl_->embed_kind = Impl::EmbedKind::kHostFn;
    impl_->host_embed_fn = std::move(fn);
    impl_->embed_fn = nullptr;
    impl_->bound_embed = true;
    return true;
}

bool DFlash2Drafter::bind_head(const void* head_w_dev, uint32_t head_type, int64_t head_rows,
                               const std::vector<int32_t>& draft_vocab, std::string& err, float head_scale) {
    if (!impl_->loaded) {
        err = "dflash2_poly: load() must succeed before bind_head()";
        return false;
    }
    if (!head_w_dev || head_rows <= 0) {
        err = "dflash2_poly: invalid head_w_dev or head_rows";
        return false;
    }
    if (head_type != 0u && head_type != 30u && !kernels::native_mmvq_supported((int) head_type)) {
        err = "dflash2_poly: unsupported head GGUF type " + std::to_string(head_type);
        return false;
    }
    if (poly::metal_planar_pack_query(head_w_dev) != poly::PlanarPackFormat::None) {
        err = "dflash2_poly: bind_head requires raw (non-planar) head_w_dev before STRATA_METAL_PLANAR_Q6K repack";
        return false;
    }

    if (impl_->cs) (void) cudaStreamSynchronize(impl_->cs);
    if (impl_->commit_cs) (void) cudaStreamSynchronize(impl_->commit_cs);
    impl_->drop_graphs();
    impl_->bound_head = false;
    impl_->head_w = nullptr;
    impl_->orig_head_w = nullptr;
    impl_->head_indexed = false;
    impl_->head_planar_q6k = false;
    impl_->head_tile_q6k_n8 = false;
    impl_->head_pad_rows = 0;
    impl_->logits_cols = 0;
    impl_->n_dvocab = 0;
    if (impl_->xh_head) {
        cudaFree(impl_->xh_head);
        impl_->xh_head = nullptr;
        impl_->vram -= impl_->xh_head_bytes;
        impl_->xh_head_elems = 0;
        impl_->xh_head_bytes = 0;
    }
    if (impl_->dvocab) {
        cudaFree(impl_->dvocab);
        impl_->dvocab = nullptr;
        impl_->vram -= impl_->dvocab_bytes;
        impl_->dvocab_bytes = 0;
    }
    if (impl_->dhead) {
        cudaFree(impl_->dhead);
        impl_->dhead = nullptr;
        impl_->vram -= impl_->dhead_bytes;
        impl_->dhead_bytes = 0;
    }
    if (impl_->logits) {
        cudaFree(impl_->logits);
        impl_->logits = nullptr;
        impl_->vram -= impl_->logits_bytes;
        impl_->logits_bytes = 0;
    }

    const int N = impl_->cfg.hidden_size;
    const bool dense_a10_on = poly::metal_dense_a10_enabled();
    if (dense_a10_on) {
        poly::warm_dense_a10_pipelines();
    }

    auto rollback_head_allocs = [&]() noexcept {
        if (impl_->xh_head) {
            cudaFree(impl_->xh_head);
            impl_->xh_head = nullptr;
            impl_->vram -= impl_->xh_head_bytes;
            impl_->xh_head_elems = 0;
            impl_->xh_head_bytes = 0;
        }
        if (impl_->dhead) {
            cudaFree(impl_->dhead);
            impl_->dhead = nullptr;
            impl_->vram -= impl_->dhead_bytes;
            impl_->dhead_bytes = 0;
        }
        if (impl_->dvocab) {
            cudaFree(impl_->dvocab);
            impl_->dvocab = nullptr;
            impl_->vram -= impl_->dvocab_bytes;
            impl_->dvocab_bytes = 0;
        }
        impl_->head_indexed = false;
        impl_->head_planar_q6k = false;
        impl_->head_tile_q6k_n8 = false;
        impl_->head_pad_rows = 0;
        impl_->logits_cols = 0;
    };

    const void* active_head = head_w_dev;
    int64_t active_rows = head_rows;

    if (!draft_vocab.empty()) {
        for (int32_t id : draft_vocab) {
            if (id < 0 || id >= head_rows) {
                err = "dflash2_poly: draft_vocab id out of range";
                return false;
            }
        }
        const size_t dv_bytes = draft_vocab.size() * sizeof(int32_t);
        if (cudaMalloc((void**) &impl_->dvocab, dv_bytes) != cudaSuccess) {
            err = "dflash2_poly: failed allocating draft_vocab index buffer";
            return false;
        }
        cudaMemcpy(impl_->dvocab, draft_vocab.data(), dv_bytes, cudaMemcpyHostToDevice);
        impl_->vram += dv_bytes;
        impl_->dvocab_bytes = dv_bytes;
        active_rows = (int64_t) draft_vocab.size();

        const bool is_f32_bf16 = (head_type == 0u || head_type == 30u);
        const bool is_compact_quant =
            (head_type == 8u || head_type == 12u || head_type == 13u || head_type == 14u) &&
            !(head_type == 8u && poly::metal_planar_q8_is_registered(head_w_dev));
        const int compact_env = metal_detail::parse_optional_bool_env("STRATA_METAL_DF2_COMPACT_HEAD");
        const bool want_tile_q6k_n8_env = df2_head_tile_q6k_n8_enabled();
        const bool want_compact =
            is_f32_bf16 ||
            (is_compact_quant && (compact_env >= 0 ? (compact_env != 0) : (dense_a10_on || want_tile_q6k_n8_env)));

        if (!want_compact) {
            // Legacy zero-copy indexed head via mmvq_rows_indexed() (0 extra VRAM on non-Apple10 by default).
            active_head = head_w_dev;
            impl_->head_indexed = true;
        } else {
            const size_t row_bytes =
                (head_type == 0u) ? ((size_t) N * 4u)
                                  : ((head_type == 30u) ? ((size_t) N * 2u)
                                                        : (size_t) quant::row_bytes((int) head_type, N));
            if (row_bytes == 0u) {
                active_head = head_w_dev;
                impl_->head_indexed = true;
            } else {
                const bool tile_q6k_n8_hw_ok =
                    poly::metal_planar_pack_a10_available() ||
                    (gpu::metal::optimize() && metal_detail::hw_topo().gpu_gen >= 16 &&
                     poly::metal_planar_q6_n8_msl_ready());
                const bool want_tile_q6k_n8 =
                    (head_type == 14u) &&
                    want_tile_q6k_n8_env &&
                    tile_q6k_n8_hw_ok &&
                    (draft_vocab.size() >= 4096u) &&
                    (N >= 256) && ((N % 256) == 0) &&
                    !(poly::metal_planar_pack_registry_active() &&
                      poly::metal_planar_pack_query(head_w_dev) == poly::PlanarPackFormat::Q6_K_N8);
                int64_t pad_rows = (int64_t) draft_vocab.size();
                size_t dh_bytes = 0;
                bool size_ok = true;
                if (want_tile_q6k_n8) {
                    if ((int64_t) draft_vocab.size() > (std::numeric_limits<int64_t>::max() - 7LL)) {
                        size_ok = false;
                    } else {
                        pad_rows = ((int64_t) draft_vocab.size() + 7LL) & ~7LL;
                        if (size_t(pad_rows) > std::numeric_limits<size_t>::max() / row_bytes) {
                            size_ok = false;
                        } else {
                            dh_bytes = size_t(pad_rows) * row_bytes;
                        }
                    }
                } else {
                    if (draft_vocab.size() > std::numeric_limits<size_t>::max() / row_bytes) {
                        size_ok = false;
                    } else {
                        dh_bytes = draft_vocab.size() * row_bytes;
                    }
                }
                if (!size_ok) {
                    rollback_head_allocs();
                    err = "dflash2_poly: draft head buffer size overflow";
                    return false;
                }
                if (cudaMalloc((void**) &impl_->dhead, dh_bytes) != cudaSuccess) {
                    if (is_f32_bf16) {
                        rollback_head_allocs();
                        err = "dflash2_poly: draft head subset does not fit in VRAM";
                        return false;
                    }
                    // Tight VRAM fallback for quantized heads: keep legacy indexed path with 0 extra VRAM.
                    impl_->dhead = nullptr;
                    impl_->head_tile_q6k_n8 = false;
                    impl_->head_pad_rows = 0;
                    active_head = head_w_dev;
                    impl_->head_indexed = true;
                } else {
                    impl_->vram += dh_bytes;
                    impl_->dhead_bytes = dh_bytes;
                    if (want_tile_q6k_n8) {
                        try {
                            if (pad_rows > (int64_t) draft_vocab.size()) {
                                const size_t tail_off = draft_vocab.size() * row_bytes;
                                const size_t tail_bytes = size_t(pad_rows - (int64_t) draft_vocab.size()) * row_bytes;
                                const cudaError_t me = cudaMemsetAsync(impl_->dhead + tail_off, 0, tail_bytes, impl_->cs);
                                if (me != cudaSuccess) {
                                    throw std::runtime_error(std::string("cudaMemsetAsync tail failed: ") +
                                                             cudaGetErrorString(me));
                                }
                            }
                            Df2Args a;
                            a.p[0] = head_w_dev;
                            a.p[1] = impl_->dvocab;
                            a.p[2] = impl_->dhead;
                            a.i64[0] = (int64_t) row_bytes;
                            a.i64[1] = (int64_t) draft_vocab.size();
                            const gpu::metal::Access m[3] = {
                                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                            const size_t sz[3] = {0u, dv_bytes, draft_vocab.size() * row_bytes};
                            run_df2("df2_gather_rows", a, impl_->cs, {uint32_t(draft_vocab.size()), 1, 1}, 256,
                                    {a.p, 3, true, nullptr, m, sz});
                            poly::repack_q6_k_to_n8_inplace_gpu(impl_->dhead, N, pad_rows, impl_->cs);
                            const cudaError_t se = cudaStreamSynchronize(impl_->cs);
                            if (se != cudaSuccess) {
                                throw std::runtime_error(std::string("cudaStreamSynchronize failed: ") +
                                                         cudaGetErrorString(se));
                            }
                        } catch (const std::exception& ex) {
                            rollback_head_allocs();
                            err = std::string("dflash2_poly: TileQ6K_N8 draft head repack failed: ") + ex.what();
                            return false;
                        }
                        impl_->head_tile_q6k_n8 = true;
                        impl_->head_planar_q6k = false;
                        impl_->head_pad_rows = pad_rows;
                    } else {
                        const bool want_planar_q6k =
                            (head_type == 14u) &&
                            df2_planar_head_enabled() &&
                            dense_a10_on &&
                            (N >= 2048) && ((N % 2048) == 0);
                        bool packed_planar = false;
                        if (want_planar_q6k) {
                            try {
                                packed_planar = poly::metal_dense_a10_repack_q6k_planar(
                                    head_w_dev, impl_->dvocab, impl_->dhead, N, (int) draft_vocab.size(), impl_->cs);
                                if (packed_planar) cudaStreamSynchronize(impl_->cs);
                            } catch (const std::exception& ex) {
                                rollback_head_allocs();
                                err = std::string("dflash2_poly: planar Q6_K draft head repack failed: ") + ex.what();
                                return false;
                            }
                        }
                        if (packed_planar) {
                            impl_->head_planar_q6k = true;
                        } else {
                            try {
                                Df2Args a;
                                a.p[0] = head_w_dev;
                                a.p[1] = impl_->dvocab;
                                a.p[2] = impl_->dhead;
                                a.i64[0] = (int64_t) row_bytes;
                                a.i64[1] = (int64_t) draft_vocab.size();
                                const gpu::metal::Access m[3] = {
                                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                                const size_t sz[3] = {0u, dv_bytes, dh_bytes};
                                run_df2("df2_gather_rows", a, impl_->cs, {uint32_t(draft_vocab.size()), 1, 1}, 256,
                                        {a.p, 3, true, nullptr, m, sz});
                                cudaStreamSynchronize(impl_->cs);
                            } catch (const std::exception& ex) {
                                rollback_head_allocs();
                                err = std::string("dflash2_poly: draft head gather failed: ") + ex.what();
                                return false;
                            }
                            impl_->head_planar_q6k = false;
                        }
                    }
                    active_head = impl_->dhead;
                }
            }
        }
    }

    if ((active_rows + kTopBlocks - 1) / kTopBlocks > kTopChunkMax) {
        rollback_head_allocs();
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }
    const int64_t logits_cols = impl_->head_tile_q6k_n8 ? impl_->head_pad_rows : active_rows;
    if (logits_cols <= 0 ||
        size_t(logits_cols) > (std::numeric_limits<size_t>::max() / sizeof(float)) / size_t(kMaxDrafts)) {
        rollback_head_allocs();
        err = "dflash2_poly: draft logits buffer size overflow";
        return false;
    }
    if (dense_a10_on && impl_->cfg.block_size > 0 && N > 0) {
        const size_t xh_elems = size_t(impl_->cfg.block_size) * size_t(N);
        const size_t xh_bytes = xh_elems * sizeof(uint16_t);
        if (cudaMalloc((void**) &impl_->xh_head, xh_bytes) != cudaSuccess) {
            rollback_head_allocs();
            err = "dflash2_poly: failed allocating private Apple10 head FP16 scratch";
            return false;
        }
        impl_->vram += xh_bytes;
        impl_->xh_head_elems = xh_elems;
        impl_->xh_head_bytes = xh_bytes;
    }

    const size_t logits_bytes = (size_t) kMaxDrafts * (size_t) logits_cols * sizeof(float);
    if (cudaMalloc((void**) &impl_->logits, logits_bytes) != cudaSuccess) {
        rollback_head_allocs();
        err = "dflash2_poly: failed allocating draft logits buffer";
        return false;
    }
    impl_->vram += logits_bytes;
    impl_->logits_bytes = logits_bytes;
    impl_->logits_cols = logits_cols;
    impl_->head_w = active_head;
    impl_->orig_head_w = head_w_dev;
    impl_->head_type = head_type;
    impl_->n_dvocab = active_rows;
    impl_->head_scale = head_scale;
    impl_->bound_head = true;
    return true;
}

void DFlash2Drafter::reset() {
    if (!impl_->loaded) return;
    if (impl_->early_inflight) {
        (void) cudaStreamSynchronize(impl_->commit_cs);
        impl_->early_inflight = false;
    }
    if (impl_->ctx_pending) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
    }
    if (impl_->max_epoch >= INT32_MAX - 2) {
        cudaMemsetAsync(impl_->tag, 0xff, size_t(impl_->n_rings) * size_t(kRing) * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        impl_->max_epoch = 1;
        for (int i = 0; i < Impl::kMsMaxRings; ++i) impl_->ms_slot_epoch[i] = 1;
        impl_->epoch = 1;
        impl_->write_slot_epoch_dev(0);
        return;
    }
    impl_->epoch = ++impl_->max_epoch;
    impl_->ms_slot_epoch[0] = impl_->epoch;
    impl_->write_slot_epoch_dev(0);
}

bool DFlash2Drafter::early_commit_sync(std::string& err) {
    if (!impl_->early_inflight) return true;
    if (cudaStreamSynchronize(impl_->commit_cs) != cudaSuccess) {
        err = std::string("dflash2_poly: early_commit_sync: ") + cudaGetErrorString(cudaGetLastError());
        impl_->early_inflight = false;
        return false;
    }
    impl_->early_inflight = false;
    return true;
}

void DFlash2Drafter::wait_early_commit(void* stream) {
    if (!impl_->early_inflight || !impl_->ev_commit_done) return;
    (void) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), impl_->ev_commit_done, 0);
}

bool DFlash2Drafter::warm_commit(std::string& err) {
    if (!impl_->loaded || !impl_->commit_cs || !impl_->landing) {
        err = "dflash2_poly: warm_commit requires loaded drafter";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();
    impl_->sync_runtime_mode();
    const int max_cap = impl_->chain_on ? kLandingRows : kMaxRows;
    for (int i = 0; i < max_cap; ++i) impl_->h_cmeta[i] = i;
    impl_->h_cmeta[18] = impl_->epoch;
    if (impl_->graphs_on) {
        for (int n = 1; n <= max_cap; ++n) {
            if (!impl_->capture_commit_graph(n, impl_->landing, err)) return false;
        }
    }
    reset();
    return true;
}

bool DFlash2Drafter::commit_after(void* ev_after, const float* taps_dev, int n, int64_t pos0, std::string& err) {
    if (!impl_->loaded || !impl_->commit_cs) {
        err = "dflash2_poly: commit_after requires loaded drafter";
        return false;
    }
    if (n < 1 || n > kLandingRows || !taps_dev || pos0 < 0) {
        err = "dflash2_poly: invalid commit_after arguments";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();
    impl_->sync_runtime_mode();
    if (ev_after) {
        const cudaError_t we = cudaStreamWaitEvent(impl_->commit_cs, static_cast<cudaEvent_t>(ev_after), 0);
        if (we != cudaSuccess) {
            err = std::string("dflash2_poly: commit_after wait: ") + cudaGetErrorString(we);
            return false;
        }
    }
    for (int i = 0; i < kLandingRows; ++i) impl_->h_cmeta[i] = (i < n) ? (int32_t) (pos0 + i) : -1;
    impl_->h_cmeta[18] = impl_->epoch;
    if (impl_->graphs_on && impl_->commit_exec[n] && impl_->commit_taps == taps_dev) {
        const cudaError_t le = cudaGraphLaunch(impl_->commit_exec[n], impl_->commit_cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: commit graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        impl_->launch_copy_cmeta(impl_->commit_cs);
        if (!impl_->record_context_with_meta(taps_dev, n, impl_->d_cmeta, impl_->commit_cs, err, true)) return false;
    }
    const cudaError_t re = cudaEventRecord(impl_->ev_commit_done, impl_->commit_cs);
    if (re != cudaSuccess) {
        err = std::string("dflash2_poly: commit event record: ") + cudaGetErrorString(re);
        return false;
    }
    impl_->early_inflight = true;
    return true;
}

bool DFlash2Drafter::has_device_embed() const {
    return impl_->bound_embed && impl_->embed_kind != Impl::EmbedKind::kHostFn;
}

bool DFlash2Drafter::draft_fused_after_window(const float* taps_dev, int t, const void* d_picks,
                                              const int32_t* d_win_tok, int64_t pos0, void* target_stream,
                                              std::string& err) {
    if (!loaded() || !bound() || !has_device_embed()) {
        err = "dflash2_poly: fused draft requires device-side token embedding";
        return false;
    }
    if (t < 1 || t > kMaxRows || !taps_dev || !d_picks || !d_win_tok || pos0 < 0 || !target_stream) {
        err = "dflash2_poly: invalid fused draft arguments";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos0 + t > kRing) {
        err = "dflash2_poly: fused context exceeds ring capacity";
        return false;
    }
    if (!context_wait(err)) return false;
    impl_->sync_runtime_mode();
    wait_early_commit(target_stream);
    if (impl_->graphs_on) {
        impl_->sync_graph_ctx_mpp();
        impl_->invalidate_graphs_if_head_changed();
    }
    if (impl_->graphs_on && (!impl_->fused_exec[t] || impl_->fused_taps != taps_dev)) {
        // Pre-capture on idle drafter stream cs before queuing on target_stream.
        if (!early_commit_sync(err)) return false;
        if (!impl_->capture_fused_graph(t, taps_dev, err)) return false;
    }
    q4_df2_eval_accept(static_cast<const Likeliest*>(d_picks), d_win_tok, impl_->d_meta, impl_->d_acc, t, pos0,
                       impl_->epoch, impl_->cfg.mask_token_id, target_stream);
    cudaStream_t tst = static_cast<cudaStream_t>(target_stream);
    if (impl_->graphs_on && impl_->fused_exec[t] && impl_->fused_taps == taps_dev) {
        const cudaError_t le = cudaGraphLaunch(impl_->fused_exec[t], tst);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: fused graph launch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        const bool save_spec = impl_->chain_on && !impl_->tree_on && !impl_->tree16_on && impl_->cfg.block_size >= 2;
        impl_->launch_rope_table(impl_->d_meta, 2 * kMaxRows, impl_->rt_ctx, tst);
        if (!impl_->record_context_with_meta(taps_dev, t, impl_->d_meta, tst, err, false)) return false;
        if (!impl_->record_block(tst, err, false, save_spec, 0)) return false;
    }
    ++rounds;
    return true;
}

void DFlash2Drafter::read_fused_draft(int32_t* drafts, float* probs, int* right_out, int32_t* anchor_out) {
    impl_->early_inflight = false;
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = impl_->cfg.block_size - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts) drafts[i] = impl_->h_out[i];
            if (probs) probs[i] = hp[i];
        } else {
            if (drafts) drafts[i] = 0;
            if (probs) probs[i] = 0.0f;
        }
    }
    if (right_out && impl_->h_acc) *right_out = impl_->h_acc[0];
    if (anchor_out && impl_->h_acc) *anchor_out = impl_->h_acc[1];
}

bool DFlash2Drafter::context_wait(std::string& err) {
    if (!impl_->ctx_pending) return true;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_wait: ") + cudaGetErrorString(cudaGetLastError());
        impl_->ctx_pending = false;
        return false;
    }
    impl_->ctx_pending = false;
    return true;
}

bool DFlash2Drafter::context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (n > kLandingRows) {
        err = "dflash2_poly: context_async supports at most 16 rows";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    impl_->sync_runtime_mode();
    for (int i = 0; i < (int) n; ++i) impl_->h_meta[i] = (int32_t) (pos0 + i);
    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);
    if (!impl_->record_context(taps_dev, (int) n, impl_->cs, err, true)) return false;
    impl_->ctx_pending = true;
    return true;
}

bool DFlash2Drafter::context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (!context_wait(err)) return false;
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();
    impl_->sync_runtime_mode();
    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = impl_->epoch;
    impl_->launch_copy_meta(impl_->cs);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256,
                        {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            const bool a10_cb = (m >= 4 && m <= 32 && impl_->wquant == WeightQuant::kQ8_0 &&
                                 df2_a10_enabled_impl() && impl_->ensure_ctx_batch_xh(cb));
            const bool a10_fc = a10_cb && impl_->can_a10_gemm(m, tap_n, cb->xh, cb->xh_elems);
            const bool a10_kv = a10_cb && impl_->can_a10_gemm(m, N, cb->xh, cb->xh_elems);
            if (a10_fc) {
                impl_->launch_f32_to_half(src, cb->xh, int64_t(m) * int64_t(tap_n), impl_->cs);
            } else if (!bf16) {
                impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs, a10_fc ? cb->xh : nullptr);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, (bf16 || a10_kv) ? nullptr : cb->xqc,
                                    (bf16 || a10_kv) ? nullptr : cb->xdc, m, impl_->cs,
                                    a10_kv ? cb->xh : nullptr);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err, nullptr, /*ring_slot=*/0, a10_kv ? cb->xh : nullptr))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = impl_->epoch;
            impl_->launch_copy_meta(impl_->cs);
            if (!impl_->record_context(taps_dev + off * (int64_t) tap_n, m, impl_->cs, err, true)) return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::prepare(const float* taps_dev, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before prepare()";
        return false;
    }
    if (!impl_->graphs_on) return true;
    impl_->sync_graph_ctx_mpp();
    impl_->sync_runtime_mode();
    const Clock::time_point t0 = Clock::now();
    impl_->invalidate_graphs_if_head_changed();
    if (impl_->graph_taps != taps_dev) {
        impl_->drop_graphs();
        impl_->graph_taps = taps_dev;
        impl_->record_graphs_head_state();
    }
    for (int n = 0; n <= kMaxRows; ++n) {
        if (!impl_->capture_graph(n, taps_dev, err)) return false;
    }
    if (chain_supported()) {
        if (!impl_->capture_chain_graph(err)) return false;
    }
    ms_capture += ms_since(t0);
    return true;
}

bool DFlash2Drafter::draft_launch(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft()";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    if (!context_wait(err)) return false;
    impl_->sync_runtime_mode();
    wait_early_commit(impl_->cs);

    impl_->launch_t0 = Clock::now();
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    const int B = impl_->cfg.block_size;

    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->epoch;
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    (void) B;

    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    const bool use_graph = impl_->graphs_on && (n_new == 0 || taps_dev != nullptr);
    if (use_graph) {
        impl_->sync_graph_ctx_mpp();
        impl_->invalidate_graphs_if_head_changed();
        if (n_new > 0 && impl_->graph_taps != taps_dev) {
            impl_->drop_graphs();
            impl_->graph_taps = taps_dev;
            impl_->record_graphs_head_state();
        }
        if (!impl_->exec[n_new]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_graph(n_new, taps_dev, err)) return false;
            ms_capture += ms_since(tc);
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        const cudaError_t le = cudaGraphLaunch(impl_->exec[n_new], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    } else {
        if (impl_->timing) cudaEventRecord(impl_->ev_a, impl_->cs);
        if (!impl_->record_round(taps_dev, n_new, impl_->cs, err)) return false;
        if (impl_->timing) cudaEventRecord(impl_->ev_b, impl_->cs);
    }

    impl_->launched = true;
    return true;
}

bool DFlash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!impl_->launched) {
        err = "dflash2_poly: draft_finish() without draft_launch()";
        return false;
    }
    impl_->launched = false;
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    impl_->early_inflight = false;
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    if (impl_->tree16_on && impl_->h_tree16) {
        const int n_drafts = std::clamp(int(impl_->h_tree16->n) - 1, 0, PolyTreeSpec16::kMaxN - 1);
        const int k_max = std::max(impl_->cfg.block_size - 1,
                                   std::clamp(impl_->tree16_max_nodes - 1, 1, PolyTreeSpec16::kMaxN - 1));
        for (int i = 0; i < k_max; ++i) {
            if (i < n_drafts) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    } else {
        const int k_max = impl_->cfg.block_size - 1;
        for (int i = 0; i < k_max; ++i) {
            if (i < impl_->ndraft) {
                if (drafts) drafts[i] = impl_->h_out[i];
                if (probs) probs[i] = hp[i];
            } else {
                if (drafts) drafts[i] = 0;
                if (probs) probs[i] = 0.0f;
            }
        }
    }
    if (impl_->timing) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, impl_->ev_a, impl_->ev_b);
        ms_gpu += g;
    }
    ms_draft += ms_since(impl_->launch_t0);
    ++rounds;
    return true;
}

bool DFlash2Drafter::draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts,
                           float* probs, std::string& err) {
    return draft_launch(taps_dev, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool DFlash2Drafter::chain_supported() const {
    return impl_ && impl_->loaded && impl_->bound_embed && impl_->bound_head && impl_->chain_on &&
           !impl_->tree_on && !impl_->tree16_on && impl_->cfg.block_size >= 2;
}

bool DFlash2Drafter::draft_chain(int64_t pos_blk2, int32_t anchor_blk2, int32_t* drafts2, float* probs2,
                                 std::string& err) {
    if (!chain_supported()) {
        err = "dflash2_poly: chain draft not supported";
        return false;
    }
    if (impl_->launched) {
        err = "dflash2_poly: draft_chain() while Block 1 is still in-flight";
        return false;
    }
    const int B = impl_->cfg.block_size;
    if (pos_blk2 < B - 1) {
        err = "dflash2_poly: invalid pos_blk2";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && pos_blk2 + B > kRing) {
        err = "dflash2_poly: chain draft exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    impl_->sync_runtime_mode();
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (pos_blk2 + i);
    impl_->h_meta[16] = anchor_blk2;
    impl_->h_meta[17] = (int32_t) pos_blk2;
    impl_->h_meta[18] = impl_->epoch;
    impl_->h_meta[19] = 0;
    impl_->h_meta[24] = anchor_blk2;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor_blk2, impl_->h_anchor_emb);
    }
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();

    if (impl_->graphs_on) {
        impl_->invalidate_graphs_if_head_changed();
        if (!impl_->exec_chain) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_chain_graph(err)) return false;
            ms_capture += ms_since(tc);
        }
        const cudaError_t le = cudaGraphLaunch(impl_->exec_chain, impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: chain cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_round_chain(impl_->cs, err)) return false;
    }
    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: chain draft sync: ") + cudaGetErrorString(se);
        return false;
    }
    const float* hp = reinterpret_cast<const float*>(impl_->h_out) + 16;
    const int k_max = B - 1;
    for (int i = 0; i < k_max; ++i) {
        if (i < impl_->ndraft) {
            if (drafts2) drafts2[i] = impl_->h_out[i];
            if (probs2) probs2[i] = hp[i];
        } else {
            if (drafts2) drafts2[i] = 0;
            if (probs2) probs2[i] = 0.0f;
        }
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

void DFlash2Drafter::set_max_drafts(int n) {
    const int lim = impl_->loaded ? (impl_->cfg.block_size - 1) : kMaxDrafts;
    n = std::max(1, std::min(n, lim));
    if (n == impl_->ndraft) return;
    if (impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->ndraft = n;
}

int DFlash2Drafter::max_drafts() const { return impl_->ndraft; }

void DFlash2Drafter::set_tree_mode(bool on, float temp, float depth_decay, int max_width) {
    temp = std::clamp(temp, 0.05f, 4.0f);
    depth_decay = std::clamp(depth_decay, 0.50f, 1.0f);
    max_width = std::clamp(max_width, 1, 7);
    if (impl_->tree_on == on && impl_->tree_temp == temp && impl_->tree_decay == depth_decay &&
        impl_->tree_max_width == max_width)
        return;
    if (impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree_on = on;
    impl_->tree_temp = temp;
    impl_->tree_decay = depth_decay;
    impl_->tree_max_width = max_width;
}

bool DFlash2Drafter::tree_mode() const { return impl_->tree_on; }

const PolyTreeSpec* DFlash2Drafter::last_tree() const {
    return (impl_->tree_on && impl_->h_tree) ? impl_->h_tree : nullptr;
}

void DFlash2Drafter::set_tree16_mode(bool on, int max_nodes, float temp, float depth_decay, int max_width) {
    max_nodes = std::clamp(max_nodes, 2, PolyTreeSpec16::kMaxN);
    temp = std::clamp(temp, 0.05f, 4.0f);
    depth_decay = std::clamp(depth_decay, 0.50f, 1.0f);
    max_width = std::clamp(max_width, 2, 4);
    if (on && !impl_->h_tree16) {
        void *hd = nullptr, *dd = nullptr;
        if (!alloc_mapped(sizeof(PolyTreeSpec16), &hd, &dd)) {
            if (hd) cudaFreeHost(hd);
            return;
        }
        impl_->h_tree16 = static_cast<PolyTreeSpec16*>(hd);
        impl_->d_tree16 = static_cast<PolyTreeSpec16*>(dd);
        fill_linear_poly_tree16(impl_->h_tree16, max_nodes);
    }
    const bool eff_on = on && impl_->h_tree16 != nullptr;
    if (impl_->tree16_on == eff_on && impl_->tree16_max_nodes == max_nodes &&
        impl_->tree16_temp == temp && impl_->tree16_decay == depth_decay &&
        impl_->tree16_max_width == max_width)
        return;
    if (impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
    impl_->tree16_on = eff_on;
    impl_->tree16_max_nodes = max_nodes;
    impl_->tree16_temp = temp;
    impl_->tree16_decay = depth_decay;
    impl_->tree16_max_width = max_width;
}

bool DFlash2Drafter::tree16_mode() const { return impl_->tree16_on && impl_->h_tree16 != nullptr; }

const PolyTreeSpec16* DFlash2Drafter::last_tree16() const {
    return (impl_->tree16_on && impl_->h_tree16) ? impl_->h_tree16 : nullptr;
}

void DFlash2Drafter::set_graphs_enabled(bool on) {
    if (impl_->graphs_on == on) return;
    impl_->graphs_on = on;
    if (!on && impl_->device >= 0) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        impl_->drop_graphs();
    }
}

bool DFlash2Drafter::loaded() const { return impl_->loaded; }
bool DFlash2Drafter::bound() const { return impl_->bound_embed && impl_->bound_head; }
const DFlash2Drafter::Config& DFlash2Drafter::config() const { return impl_->cfg; }
DFlash2Drafter::WeightQuant DFlash2Drafter::weight_quant() const { return impl_->wquant; }
const char* DFlash2Drafter::weight_quant_name() const {
    switch (impl_->wquant) {
    case WeightQuant::kBF16: return "BF16";
    case WeightQuant::kQ8_0: return "Q8_0";
    case WeightQuant::kQ4_0: return "Q4_0";
    default: return "auto";
    }
}
bool DFlash2Drafter::codebook_q4() const { return impl_->cb_q4; }
int DFlash2Drafter::device() const { return impl_->device; }
uint64_t DFlash2Drafter::vram_bytes() const { return impl_->vram; }
float* DFlash2Drafter::landing() const { return impl_->landing; }
void* DFlash2Drafter::stream() const { return impl_->cs; }

bool DFlash2Drafter::debug_final_hidden(std::vector<float>& out, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->cfg.block_size * (size_t) impl_->cfg.hidden_size;
    out.resize(cnt);
    if (cudaMemcpy(out.data(), impl_->fn, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_final_hidden memcpy failed";
        return false;
    }
    return true;
}

bool DFlash2Drafter::debug_topk(std::vector<int32_t>& tok, std::vector<float>& val, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    const size_t cnt = (size_t) impl_->ndraft * kTopK;
    tok.resize(cnt);
    val.resize(cnt);
    if (cudaMemcpy(tok.data(), impl_->toptok, cnt * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(val.data(), impl_->topval, cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dflash2_poly: debug_topk memcpy failed";
        return false;
    }
    return true;
}

void DFlash2Drafter::tap_hc_mean(const float* hc_streams, float* out, int64_t out_stride, int n_embd, int hc,
                                 int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0) return;
    Df2Args a;
    a.p[0] = hc_streams;
    a.p[1] = out;
    a.i64[0] = out_stride;
    a.n[0] = n_embd;
    a.n[1] = hc;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {size_t(rows) * size_t(hc) * size_t(n_embd) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    run_df2("df2_tap_hc_mean", a, stream, {grid_div(n_embd, 256), uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

void DFlash2Drafter::tap_copy_rows(const float* src, int64_t src_stride, float* out, int64_t out_stride, int n_embd,
                                   int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Df2Args a;
    a.p[0] = src;
    a.p[1] = out;
    a.i64[0] = src_stride;
    a.i64[1] = out_stride;
    a.n[0] = n_embd;
    const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sz[2] = {(size_t(rows - 1) * size_t(src_stride) + size_t(n_embd)) * 4u,
                          (size_t(rows - 1) * size_t(out_stride) + size_t(n_embd)) * 4u};
    const bool vec4 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u &&
                      (n_embd & 3) == 0 && (src_stride & 3) == 0 && (out_stride & 3) == 0;
    a.n[1] = vec4 ? 1 : 0;
    const uint32_t gx = vec4 ? grid_div(n_embd >> 2, 256) : grid_div(n_embd, 256);
    run_df2("df2_tap_copy_rows", a, stream, {gx, uint32_t(rows), 1}, 256,
            {a.p, 2, true, nullptr, m, sz});
}

bool DFlash2Drafter::init_slot_rings(int n_slots, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (n_slots < 1 || n_slots > Impl::kMsMaxRings) {
        err = "dflash2_poly: invalid n_slots";
        return false;
    }
    if (n_slots <= impl_->n_rings) return true;
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    impl_->drop_graphs();

    const size_t ring_kv_b = impl_->kv_ring_bytes();
    const size_t new_kv_b = size_t(n_slots) * ring_kv_b;
    const size_t old_kv_b = size_t(impl_->n_rings) * ring_kv_b;
    const size_t new_tag_b = size_t(n_slots) * size_t(kRing) * sizeof(int64_t);
    const size_t old_tag_b = size_t(impl_->n_rings) * size_t(kRing) * sizeof(int64_t);

    uint8_t* nk[8] = {};
    uint8_t* nv[8] = {};
    int64_t* nt = nullptr;
    bool ok = (cudaMalloc((void**) &nt, new_tag_b) == cudaSuccess);
    for (int l = 0; ok && l < impl_->cfg.num_layers; ++l) {
        ok = (cudaMalloc((void**) &nk[l], new_kv_b) == cudaSuccess) &&
             (cudaMalloc((void**) &nv[l], new_kv_b) == cudaSuccess);
    }
    if (!ok) {
        if (nt) cudaFree(nt);
        for (int l = 0; l < impl_->cfg.num_layers; ++l) {
            if (nk[l]) cudaFree(nk[l]);
            if (nv[l]) cudaFree(nv[l]);
        }
        err = "dflash2_poly: failed to allocate multi-slot KV rings";
        return false;
    }
    cudaMemsetAsync(nt, 0xff, new_tag_b, impl_->cs);
    cudaMemcpyAsync(nt, impl_->tag, old_tag_b, cudaMemcpyDeviceToDevice, impl_->cs);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        cudaMemcpyAsync(nk[l], impl_->kring[l], old_kv_b, cudaMemcpyDeviceToDevice, impl_->cs);
        cudaMemcpyAsync(nv[l], impl_->vring[l], old_kv_b, cudaMemcpyDeviceToDevice, impl_->cs);
    }
    cudaStreamSynchronize(impl_->cs);

    cudaFree(impl_->tag);
    impl_->tag = nt;
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        cudaFree(impl_->kring[l]);
        cudaFree(impl_->vring[l]);
        impl_->kring[l] = nk[l];
        impl_->vring[l] = nv[l];
    }
    for (int s = impl_->n_rings; s < n_slots; ++s) {
        impl_->ms_slot_epoch[s] = ++impl_->max_epoch;
    }
    const size_t extra_b = size_t(n_slots - impl_->n_rings) *
                           (size_t(impl_->cfg.num_layers) * 2u * ring_kv_b + size_t(kRing) * sizeof(int64_t));
    impl_->vram += extra_b;
    impl_->n_rings = n_slots;
    return true;
}

int DFlash2Drafter::n_slot_rings() const { return impl_ ? impl_->n_rings : 0; }

void DFlash2Drafter::reset_slot(int slot) {
    if (!impl_->loaded || slot < 0) return;
    if (slot == 0) {
        reset();
        return;
    }
    if (impl_->n_rings > 1) {
        if (slot >= impl_->n_rings) return;
        if (impl_->early_inflight) {
            (void) cudaStreamSynchronize(impl_->commit_cs);
            impl_->early_inflight = false;
        }
        if (impl_->ctx_pending) {
            (void) cudaStreamSynchronize(impl_->cs);
            impl_->ctx_pending = false;
        }
        if (impl_->max_epoch >= INT32_MAX - 2) {
            cudaMemsetAsync(impl_->tag, 0xff, size_t(impl_->n_rings) * size_t(kRing) * sizeof(int64_t), impl_->cs);
            cudaStreamSynchronize(impl_->cs);
            impl_->max_epoch = 1;
            for (int i = 0; i < Impl::kMsMaxRings; ++i) impl_->ms_slot_epoch[i] = 1;
            impl_->epoch = 1;
            impl_->write_slot_epoch_dev(0);
            return;
        }
        impl_->ms_slot_epoch[slot] = ++impl_->max_epoch;
        return;
    }
    if (slot >= kMaxBatchSlots || !impl_->extra_slots[slot].owned) return;
    if (impl_->early_inflight) {
        (void) cudaStreamSynchronize(impl_->commit_cs);
        impl_->early_inflight = false;
    }
    if (impl_->ctx_pending || impl_->launched) {
        (void) cudaStreamSynchronize(impl_->cs);
        impl_->ctx_pending = false;
        impl_->launched = false;
    }
    int32_t& ep = impl_->extra_slots[slot].epoch;
    ++ep;
    if (ep == 0) {
        cudaMemsetAsync(impl_->extra_slots[slot].tag, 0xff, size_t(kRing) * sizeof(int64_t), impl_->cs);
        cudaStreamSynchronize(impl_->cs);
        ep = 1;
    }
    impl_->write_slot_epoch_dev(slot);
}

bool DFlash2Drafter::copy_slot_ring(int from_slot, int to_slot, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (from_slot < 0 || from_slot >= impl_->n_rings || to_slot < 0 || to_slot >= impl_->n_rings) {
        err = "dflash2_poly: copy_slot_ring out of range";
        return false;
    }
    if (from_slot == to_slot) return true;
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    const size_t ring_kv_b = impl_->kv_ring_bytes();
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        if (cudaMemcpyAsync(impl_->kring[l] + size_t(to_slot) * ring_kv_b,
                            impl_->kring[l] + size_t(from_slot) * ring_kv_b, ring_kv_b,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(impl_->vring[l] + size_t(to_slot) * ring_kv_b,
                            impl_->vring[l] + size_t(from_slot) * ring_kv_b, ring_kv_b,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
            err = "dflash2_poly: copy_slot_ring KV memcpy failed";
            return false;
        }
    }
    if (cudaMemcpyAsync(impl_->tag + size_t(to_slot) * size_t(kRing),
                        impl_->tag + size_t(from_slot) * size_t(kRing), size_t(kRing) * sizeof(int64_t),
                        cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot_ring tag memcpy failed";
        return false;
    }
    impl_->ms_slot_epoch[to_slot] = impl_->ms_slot_epoch[from_slot];
    if (to_slot == 0) {
        impl_->epoch = impl_->ms_slot_epoch[0];
        impl_->write_slot_epoch_dev(0);
    }
    return true;
}

bool DFlash2Drafter::copy_slot(int from_slot, int to_slot, std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: copy_slot requires loaded drafter";
        return false;
    }
    if (impl_->n_rings > 1) {
        return copy_slot_ring(from_slot, to_slot, err);
    }
    if (from_slot < 0 || from_slot >= kMaxBatchSlots || to_slot < 0 || to_slot >= kMaxBatchSlots) {
        err = "dflash2_poly: copy_slot index out of range";
        return false;
    }
    if (from_slot == to_slot) return true;
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot sync failed";
        return false;
    }
    if (from_slot > 0 && !impl_->extra_slots[from_slot].owned) {
        reset_slot(to_slot);
        return true;
    }
    if (!impl_->ensure_slot(to_slot, err)) return false;
    const size_t ring_bytes = impl_->kv_ring_bytes();
    const size_t tag_bytes = size_t(kRing) * sizeof(int64_t);
    for (int l = 0; l < impl_->cfg.num_layers; ++l) {
        if (cudaMemcpyAsync(impl_->slot_kring(to_slot, l), impl_->slot_kring(from_slot, l), ring_bytes,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess ||
            cudaMemcpyAsync(impl_->slot_vring(to_slot, l), impl_->slot_vring(from_slot, l), ring_bytes,
                            cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
            err = "dflash2_poly: copy_slot KV ring D2D copy failed";
            return false;
        }
    }
    if (cudaMemcpyAsync(impl_->slot_tag(to_slot), impl_->slot_tag(from_slot), tag_bytes,
                        cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot tag D2D copy failed";
        return false;
    }
    impl_->slot_epoch(to_slot) = impl_->slot_epoch(from_slot);
    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = "dflash2_poly: copy_slot final sync failed";
        return false;
    }
    impl_->write_slot_epoch_dev(to_slot);
    return true;
}

bool DFlash2Drafter::context_slot(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (slot == 0) return context(taps_dev, n, pos0, err);
    const bool use_ms = (impl_->n_rings > 1);
    if (slot < 0 || (use_ms ? (slot >= impl_->n_rings) : (slot >= kMaxBatchSlots))) {
        err = "dflash2_poly: context_slot out of range";
        return false;
    }
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();
    if (n <= 0) return true;
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->launched) {
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: context_slot inflight sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->launched = false;
    }
    if (!use_ms && !impl_->ensure_slot(slot, err)) return false;
    impl_->sync_runtime_mode();
    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
    const int32_t ep = use_ms ? impl_->ms_slot_epoch[slot] : impl_->slot_epoch(slot);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    impl_->h_meta[18] = ep;
    impl_->launch_copy_meta(impl_->cs);

    if (n > kMaxRows && impl_->ensure_ctx_batch()) {
        auto* cb = impl_->ctx_batch;
        constexpr int kB = Impl::CtxBatch::kB;
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256,
                        {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            const bool a10_cb = (m >= 4 && m <= 32 && impl_->wquant == WeightQuant::kQ8_0 &&
                                 df2_a10_enabled_impl() && impl_->ensure_ctx_batch_xh(cb));
            const bool a10_fc = a10_cb && impl_->can_a10_gemm(m, tap_n, cb->xh, cb->xh_elems);
            const bool a10_kv = a10_cb && impl_->can_a10_gemm(m, N, cb->xh, cb->xh_elems);
            if (a10_fc) {
                impl_->launch_f32_to_half(src, cb->xh, int64_t(m) * int64_t(tap_n), impl_->cs);
            } else if (!bf16) {
                impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs, a10_fc ? cb->xh : nullptr);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, (bf16 || a10_kv) ? nullptr : cb->xqc,
                                    (bf16 || a10_kv) ? nullptr : cb->xdc, m, impl_->cs,
                                    a10_kv ? cb->xh : nullptr);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc, impl_->cs,
                                          err, impl_->d_meta + 18, slot, a10_kv ? cb->xh : nullptr))
                return false;
            off += m;
        }
    } else {
        int64_t off = 0;
        while (off < n) {
            const int m = (int) std::min<int64_t>(kMaxRows, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            for (int i = 0; i < m; ++i) impl_->h_meta[i] = (int32_t) (pos0 + off + i);
            impl_->h_meta[18] = ep;
            impl_->launch_copy_meta(impl_->cs);
            impl_->launch_rope_table(impl_->d_meta + 0, m, impl_->rt_ctx, impl_->cs);
            const bool a10_fc = impl_->can_a10_gemm(m, tap_n, impl_->xh_ctx, impl_->xh_ctx_elems);
            const bool a10_kv = impl_->can_a10_gemm(m, N, impl_->xh_ctx, impl_->xh_ctx_elems);
            if (a10_fc) {
                impl_->launch_f32_to_half(src, impl_->xh_ctx, int64_t(m) * int64_t(tap_n), impl_->cs);
            } else if (!bf16) {
                impl_->launch_quant_rows(src, tap_n, impl_->xqc, impl_->xdc, m, impl_->cs);
            }
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {impl_->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, impl_->xqc, impl_->xdc, m, impl_->cs,
                               a10_fc ? impl_->xh_ctx : nullptr);
            impl_->launch_rms_quant(impl_->fcy, impl_->hidden_norm, bf16 ? impl_->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, (bf16 || a10_kv) ? nullptr : impl_->xqc,
                                    (bf16 || a10_kv) ? nullptr : impl_->xdc, m, impl_->cs,
                                    a10_kv ? impl_->xh_ctx : nullptr);
            if (!impl_->record_context_kv(m, impl_->hctx, impl_->xqc, impl_->xdc, impl_->d_meta + 0, impl_->rt_ctx,
                                          impl_->kc, impl_->vc, impl_->cs, err, impl_->d_meta + 18, slot,
                                          a10_kv ? impl_->xh_ctx : nullptr))
                return false;
            if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            off += m;
        }
    }

    if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
        err = std::string("dflash2_poly: context_slot sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    ms_ctx += ms_since(t0);
    return true;
}

bool DFlash2Drafter::context_slot_async(int slot, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    if (!impl_->loaded) { err = "dflash2_poly: not loaded"; return false; }
    if (slot < 0 || slot >= kMaxBatchSlots) { err = "dflash2_poly: context_slot_async index out of range"; return false; }
    if (n <= 0) return true;
    if (!taps_dev) { err = "dflash2_poly: context_slot_async null taps_dev"; return false; }
    if (pos0 < 0) { err = "dflash2_poly: negative pos0"; return false; }
    if (!impl_->cfg.use_sliding_window && pos0 + n > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err)) return false;
    if (impl_->launched) {
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: context_slot_async inflight sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->launched = false;
    }
    if (!impl_->ensure_slot(slot, err)) return false;
    if (!impl_->ensure_ctx_batch()) {
        err = "dflash2_poly: context_slot_async ctx_batch alloc failed";
        return false;
    }

    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);

    if (impl_->cfg.use_sliding_window && n > impl_->cfg.sliding_window) {
        const int64_t skip = n - impl_->cfg.sliding_window;
        taps_dev += skip * (int64_t) tap_n;
        pos0 += skip;
        n -= skip;
    }

    auto* cb = impl_->ctx_batch;
    constexpr int kB = Impl::CtxBatch::kB;
    int64_t off = 0;
    try {
        while (off < n) {
            const int m = (int) std::min<int64_t>(kB, n - off);
            const float* src = taps_dev + off * (int64_t) tap_n;
            impl_->ctx_pending = true;
            {
                Df2Args a;
                a.p[0] = cb->pos;
                a.n[0] = (int32_t) (pos0 + off);
                a.n[1] = m;
                const gpu::metal::Access md[1] = {gpu::metal::Access::W};
                const size_t sz[1] = {size_t(m) * 4u};
                run_df2("df2_iota_pos", a, impl_->cs, {grid_div(m, 256), 1, 1}, 256, {a.p, 1, true, nullptr, md, sz});
            }
            impl_->launch_rope_table(cb->pos, m, cb->rt, impl_->cs);
            if (!bf16) impl_->launch_quant_rows(src, tap_n, cb->xqc, cb->xdc, m, impl_->cs);
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {cb->fcy};
            impl_->launch_gemm(fcm, fco, 1, src, cb->xqc, cb->xdc, m, impl_->cs);
            impl_->launch_rms_quant(cb->fcy, impl_->hidden_norm, bf16 ? cb->hctx : nullptr, N,
                                    impl_->cfg.rms_norm_eps, bf16 ? nullptr : cb->xqc,
                                    bf16 ? nullptr : cb->xdc, m, impl_->cs);
            if (!impl_->record_context_kv(m, cb->hctx, cb->xqc, cb->xdc, cb->pos, cb->rt, cb->kc, cb->vc,
                                          impl_->cs, err, impl_->d_slot_epochs + slot, slot))
                return false;
            off += m;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void DFlash2Drafter::flush_async() {
    if (!impl_->loaded || !impl_->cs || !impl_->ctx_pending) return;
    (void) gpu::metal::submit(static_cast<gpu::Stream>(impl_->cs));
}

bool DFlash2Drafter::draft_slot(int slot, const float* taps_dev, int n_new, int64_t pos0, int32_t anchor,
                                int32_t* drafts, float* probs, std::string& err) {
    if (slot == 0) return draft(taps_dev, n_new, pos0, anchor, drafts, probs, err);
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft_slot()";
        return false;
    }
    if (slot < 0 || slot >= kMaxBatchSlots) {
        err = "dflash2_poly: draft_slot index out of range";
        return false;
    }
    if (n_new < 0 || n_new > kMaxRows) {
        err = "dflash2_poly: n_new must be in 0..8";
        return false;
    }
    if (n_new > 0 && taps_dev == nullptr) {
        err = "dflash2_poly: taps_dev is null with n_new > 0";
        return false;
    }
    const int64_t s = pos0 + n_new;
    if (pos0 < 0) {
        err = "dflash2_poly: negative pos0";
        return false;
    }
    if (!impl_->cfg.use_sliding_window && s > kRing) {
        err = "dflash2_poly: context length exceeds ring capacity with use_sliding_window=false";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->launched) {
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: draft_slot inflight sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->launched = false;
    }
    if (!impl_->ensure_slot(slot, err)) return false;

    impl_->launch_t0 = Clock::now();
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[i] = (int32_t) (i < n_new ? (pos0 + i) : pos0);
    for (int i = 0; i < kMaxRows; ++i) impl_->h_meta[8 + i] = (int32_t) (s + i);
    impl_->h_meta[16] = anchor;
    impl_->h_meta[17] = (int32_t) s;
    impl_->h_meta[18] = impl_->slot_epoch(slot);
    impl_->h_meta[24] = anchor;
    for (int i = 1; i < kMaxRows; ++i) impl_->h_meta[24 + i] = impl_->cfg.mask_token_id;
    if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
        impl_->host_embed_fn(anchor, impl_->h_anchor_emb);
    }

    if (!impl_->record_round(taps_dev, n_new, impl_->cs, err, slot)) return false;
    impl_->launched = true;
    return draft_finish(drafts, probs, err);
}

float* DFlash2Drafter::batch_landing(std::string& err) {
    if (!impl_->loaded) {
        err = "dflash2_poly: batch_landing requires loaded drafter";
        return nullptr;
    }
    if (!impl_->batch_landing_buf) {
        const size_t tap_n = std::max<size_t>(impl_->cfg.tap_layers.size(), 1) * size_t(impl_->cfg.hidden_size);
        const size_t bytes = size_t(kBatchLandingRows) * tap_n * sizeof(float);
        if (cudaMalloc((void**) &impl_->batch_landing_buf, bytes) != cudaSuccess) {
            err = "dflash2_poly: failed allocating batch_landing buffer";
            return nullptr;
        }
        impl_->vram += bytes;
    }
    return impl_->batch_landing_buf;
}

bool DFlash2Drafter::commit_batch_after(void* ev_after, const float* batch_taps_dev, const BatchSlotReq* reqs,
                                        int n_reqs, std::string& err) {
    if (!impl_->loaded || !impl_->commit_cs) {
        err = "dflash2_poly: commit_batch_after requires loaded drafter";
        return false;
    }
    if (!batch_taps_dev || !reqs || n_reqs < 1 || n_reqs > kMaxBatchReqs) {
        err = "dflash2_poly: commit_batch_after invalid arguments";
        return false;
    }
    const Config& C = impl_->cfg;
    if (C.use_sliding_window && (kRing - C.sliding_window) < kMaxRows) {
        err = "dflash2_poly: commit_batch_after insufficient ring slack for speculative window";
        return false;
    }
    int total_ctx = 0;
    int slots_arr[kMaxBatchReqs]{};
    for (int i = 0; i < n_reqs; ++i) {
        const auto& r = reqs[i];
        if (r.slot < 0 || r.slot >= kMaxBatchSlots) {
            err = "dflash2_poly: commit_batch_after slot out of range";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (reqs[j].slot == r.slot) {
                err = "dflash2_poly: commit_batch_after duplicate slot";
                return false;
            }
        }
        if (r.n_new < 0 || r.n_new > kMaxRows || r.pos0 < 0) {
            err = "dflash2_poly: commit_batch_after invalid n_new or pos0";
            return false;
        }
        if (!C.use_sliding_window && (r.pos0 + r.n_new) > kRing) {
            err = "dflash2_poly: commit_batch_after context length exceeds ring capacity";
            return false;
        }
        if (r.n_new > 0) {
            if (r.row_off != total_ctx) {
                err = "dflash2_poly: commit_batch_after requires contiguous row_off starting at 0";
                return false;
            }
            total_ctx += r.n_new;
        }
        slots_arr[i] = r.slot;
    }
    if (total_ctx < 1 || total_ctx > kBatchLandingRows) {
        err = "dflash2_poly: commit_batch_after total_ctx out of range";
        return false;
    }
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->launched) {
        if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
            err = std::string("dflash2_poly: commit_batch_after inflight sync: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        impl_->launched = false;
    }
    impl_->sync_runtime_mode();
    for (int i = 0; i < n_reqs; ++i) {
        if (!impl_->ensure_slot(reqs[i].slot, err)) return false;
    }
    if (!impl_->ensure_batch_work(n_reqs, err)) return false;
    auto* bw = impl_->batch_work;
    if (!impl_->ensure_batch_commit_meta(bw, err)) return false;

    int cur_ctx = 0;
    int ctx_off[kMaxBatchReqs]{};
    for (int i = 0; i < n_reqs; ++i) {
        ctx_off[i] = cur_ctx;
        bw->h_bc_ep[i] = impl_->slot_epoch(reqs[i].slot);
        for (int k = 0; k < reqs[i].n_new; ++k) {
            bw->h_bc_pos[cur_ctx] = (int32_t) (reqs[i].pos0 + k);
            bw->h_bc_req[cur_ctx] = i;
            ++cur_ctx;
        }
    }

    const int N = C.hidden_size;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const bool bf16 = (impl_->wquant == WeightQuant::kBF16);
    const bool a10_fc = impl_->can_a10_gemm(total_ctx, TAP_N, bw->xh, bw->xh_elems);
    const bool a10_kv = impl_->can_a10_gemm(total_ctx, N, bw->xh, bw->xh_elems);
    cudaStream_t st = impl_->commit_cs;

    auto emit_step_a = [&]() -> bool {
        impl_->launch_rope_table(bw->d_bc_pos, total_ctx, bw->rt_ctx, st);
        if (a10_fc) {
            impl_->launch_f32_to_half(batch_taps_dev, bw->xh, int64_t(total_ctx) * int64_t(TAP_N), st);
        } else if (!bf16) {
            impl_->launch_quant_rows(batch_taps_dev, TAP_N, bw->xqc, bw->xdc, total_ctx, st);
        }
        {
            const Impl::MatSlot* fcm[1] = {&impl_->fc_w};
            float* fco[1] = {bw->fcy};
            impl_->launch_gemm(fcm, fco, 1, batch_taps_dev, bw->xqc, bw->xdc, total_ctx, st,
                               a10_fc ? bw->xh : nullptr);
        }
        impl_->launch_rms_quant(bw->fcy, impl_->hidden_norm, bf16 ? bw->hctx : nullptr, N, C.rms_norm_eps,
                                (bf16 || a10_kv) ? nullptr : bw->xqc,
                                (bf16 || a10_kv) ? nullptr : bw->xdc,
                                total_ctx, st, a10_kv ? bw->xh : nullptr);

        const size_t kv_ring_b = impl_->kv_ring_bytes();
        for (int l = 0; l < C.num_layers; ++l) {
            const Impl::LayerWeights& L = impl_->layers[(size_t) l];
            const Impl::MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
            float* os[2] = {bw->kc, bw->vc};
            impl_->launch_gemm(ms, os, 2, bw->hctx, bw->xqc, bw->xdc, total_ctx, st,
                               a10_kv ? bw->xh : nullptr);
            if (impl_->kv_fp16) {
                impl_->launch_kv_ring_batch_f16(l, slots_arr, n_reqs, total_ctx,
                                                bw->kc, bw->vc, L.k_norm,
                                                bw->d_bc_pos, bw->d_bc_req, bw->rt_ctx,
                                                bw->d_bc_ep, 1, 0, size_t(n_reqs) * 4u, st);
            } else {
                for (int i = 0; i < n_reqs; ++i) {
                    const int nn = reqs[i].n_new;
                    if (nn <= 0) continue;
                    const int c0 = ctx_off[i];
                    const size_t kv_b = size_t(nn) * size_t(KV) * 4u;
                    Df2Args a;
                    a.p[0] = bw->kc + size_t(c0) * size_t(KV);
                    a.p[1] = bw->vc + size_t(c0) * size_t(KV);
                    a.p[2] = L.k_norm;
                    a.p[3] = bw->d_bc_pos + c0;
                    a.p[4] = bw->rt_ctx + size_t(c0) * 128u;
                    a.p[5] = impl_->slot_kring(reqs[i].slot, l);
                    a.p[6] = impl_->slot_vring(reqs[i].slot, l);
                    a.p[7] = (l == 0) ? impl_->slot_tag(reqs[i].slot) : nullptr;
                    a.p[8] = bw->d_bc_ep + i;
                    a.n[0] = kRing;
                    a.n[1] = C.num_kv_heads;
                    a.f[0] = C.rms_norm_eps;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                    const size_t sizes[9] = {
                        kv_b, kv_b, size_t(kHd) * 4u, size_t(nn) * 4u, size_t(nn) * 128u * 4u,
                        kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                    run_df2("df2_kv_ring", a, st, {uint32_t(nn), uint32_t(C.num_kv_heads), 1}, kHd,
                            {a.p, 9, true, nullptr, modes, sizes});
                }
            }
        }
        return true;
    };

    bool commit_dirty = false;
    struct DirtySyncGuard {
        cudaStream_t st;
        bool& dirty;
        ~DirtySyncGuard() {
            if (dirty && st) (void) cudaStreamSynchronize(st);
        }
    } dirty_sync{st, commit_dirty};

    try {
        Impl::BatchCommitGraphEntry* hit = nullptr;
        const bool want_graph = impl_->graphs_on && impl_->kv_fp16;
        if (want_graph) {
            Impl::BatchCommitGraphKey key{};
            key.taps_dev = batch_taps_dev;
            key.n_reqs = n_reqs;
            key.total_ctx = total_ctx;
            key.kv_fp16 = impl_->kv_fp16;
            key.df2_a10 = (impl_->wquant == WeightQuant::kQ8_0) && df2_a10_enabled_impl();
            key.df2_q8_v2 = key.df2_a10 ? df2_q8_v2_mode_impl() : 0;
            key.df2_ctx_mpp = (impl_->wquant == WeightQuant::kQ8_0) && df2_ctx_mpp_enabled_impl();
            for (int i = 0; i < n_reqs; ++i) key.slots[i] = reqs[i].slot;

            Impl::BatchCommitGraphEntry* victim = &bw->commit_graphs[0];
            for (auto& e : bw->commit_graphs) {
                if (e.exec && e.key == key) {
                    hit = &e;
                    break;
                }
                if (!e.exec) {
                    victim = &e;
                } else if (victim->exec && e.last_use < victim->last_use) {
                    victim = &e;
                }
            }
            if (!hit) {
                const Clock::time_point tc = Clock::now();
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool rec_ok = false;
                    try {
                        rec_ok = emit_step_a();
                    } catch (...) {
                        rec_ok = false;
                    }
                    cudaGraph_t graph = nullptr;
                    const cudaError_t ce = cudaStreamEndCapture(st, &graph);
                    cudaGraphExec_t gx = nullptr;
                    if (rec_ok && ce == cudaSuccess && graph &&
                        cudaGraphInstantiate(&gx, graph, 0) == cudaSuccess && gx) {
                        cudaGraphDestroy(graph);
                        if (victim->exec) {
                            cudaGraphExecDestroy(victim->exec);
                            victim->exec = nullptr;
                        }
                        victim->key = key;
                        victim->exec = gx;
                        hit = victim;
                        ms_capture += ms_since(tc);
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        if (gx) cudaGraphExecDestroy(gx);
                    }
                }
            }
        }

        commit_dirty = true;
        if (ev_after) {
            const cudaError_t we = cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_after), 0);
            if (we != cudaSuccess) {
                err = std::string("dflash2_poly: commit_batch_after wait: ") + cudaGetErrorString(we);
                return false;
            }
        }

        bool launched_graph = false;
        if (hit && hit->exec) {
            hit->last_use = ++bw->commit_graph_clock;
            if (cudaGraphLaunch(hit->exec, st) == cudaSuccess) {
                launched_graph = true;
            }
        }
        if (!launched_graph) {
            if (!emit_step_a()) return false;
        }
        const cudaError_t re = cudaEventRecord(impl_->ev_commit_done, st);
        if (re != cudaSuccess) {
            err = std::string("dflash2_poly: commit_batch_after event record: ") + cudaGetErrorString(re);
            return false;
        }
        (void) gpu::metal::submit(static_cast<gpu::Stream>(st));
        impl_->early_inflight = true;
        commit_dirty = false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool DFlash2Drafter::Impl::draft_batch_impl(
    DFlash2Drafter& self, const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
    bool mini_tree, int tree_m, int max_width, float tree_temp, float depth_decay,
    int32_t* drafts_out, float* probs_out, int stride_drafts,
    int* counts_out, PolyTreeSpec* trees_out, std::string& err,
    int max_drafts_override) {
    if (!self.loaded() || !self.bound()) {
        err = mini_tree ? "dflash2_poly: must load() and bind embed+head before draft_batch_mini_tree()"
                        : "dflash2_poly: must load() and bind embed+head before draft_batch()";
        return false;
    }
    if (!reqs || n_reqs < 1 || n_reqs > kMaxBatchReqs) {
        err = mini_tree ? "dflash2_poly: draft_batch_mini_tree requires 1..8 requests"
                        : "dflash2_poly: draft_batch requires 1..8 requests";
        return false;
    }
    const int clamped_tree_m = mini_tree ? std::clamp(tree_m, 4, 6) : 0;
    const int clamped_max_width = mini_tree ? std::clamp(max_width, 1, 2) : 0;
    const int nd = (max_drafts_override > 0)
                       ? std::min({max_drafts_override, stride_drafts, cfg.block_size - 1, kMaxDrafts})
                       : ndraft;
    const int min_stride = mini_tree ? std::max(nd, clamped_tree_m - 1) : nd;
    if (nd < 1 || stride_drafts < min_stride) {
        err = mini_tree ? "dflash2_poly: draft_batch_mini_tree stride_drafts < max(nd, tree_m - 1)"
                        : "dflash2_poly: draft_batch stride_drafts < nd";
        return false;
    }
    if (mini_tree && cfg.selector_rank != 256) {
        err = "dflash2_poly: draft_batch_mini_tree requires selector_rank == 256";
        return false;
    }

    int total_ctx = 0;
    int max_src_row = 0;
    int n_ctx_slots = 0;
    int slots_arr[kMaxBatchReqs]{};
    for (int i = 0; i < n_reqs; ++i) {
        const auto& r = reqs[i];
        if (r.slot < 0 || r.slot >= kMaxBatchSlots) {
            err = "dflash2_poly: draft_batch slot out of range";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (reqs[j].slot == r.slot) {
                err = "dflash2_poly: draft_batch duplicate slot";
                return false;
            }
        }
        if (r.n_new < 0 || r.n_new > kMaxRows || r.pos0 < 0) {
            err = "dflash2_poly: draft_batch invalid n_new or pos0";
            return false;
        }
        const int64_t s = r.pos0 + r.n_new;
        if (!cfg.use_sliding_window && s > kRing) {
            err = "dflash2_poly: draft_batch context length exceeds ring capacity";
            return false;
        }
        if (r.n_new > 0) {
            if (!batch_taps_dev || r.row_off < 0 || r.row_off + r.n_new > kBatchLandingRows) {
                err = "dflash2_poly: draft_batch invalid batch_taps_dev or row_off";
                return false;
            }
            max_src_row = std::max(max_src_row, r.row_off + r.n_new - 1);
            total_ctx += r.n_new;
            ++n_ctx_slots;
        }
        slots_arr[i] = r.slot;
    }
    if (total_ctx > kBatchLandingRows) {
        err = "dflash2_poly: draft_batch total n_new exceeds kBatchLandingRows";
        return false;
    }

    if (total_ctx > 0) {
        if (!self.early_commit_sync(err)) return false;
    }
    if (!self.context_wait(err)) return false;
    if (launched) {
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("dflash2_poly: draft_batch inflight sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        launched = false;
    }
    sync_runtime_mode();
    for (int i = 0; i < n_reqs; ++i) {
        if (!ensure_slot(reqs[i].slot, err)) return false;
    }
    if (!ensure_batch_work(n_reqs, err)) return false;
    if (mini_tree && !ensure_batch_mini_tree(batch_work, err)) return false;
    const bool wait_early = (total_ctx == 0 && early_inflight && ev_commit_done != nullptr);

    const Clock::time_point t0 = Clock::now();
    auto* bw = batch_work;
    const Config& C = cfg;
    const int B = C.block_size;
    const int N = C.hidden_size;
    const int I = C.intermediate_size;
    const int HQ = C.num_heads * kHd;
    const int KV = C.num_kv_heads * kHd;
    const int TAP_N = (int) C.tap_layers.size() * N;
    const int G = C.conv_group_size;
    const int dyn_stride = 2 * C.conv_kernel_size * (N / G);
    const int dyn_half = C.conv_kernel_size * (N / G);
    const int R = C.selector_rank;
    const int M = n_reqs * B;
    const int D = n_reqs * nd;
    const bool bf16 = (wquant == WeightQuant::kBF16);
    const int q8_v2_mode = (wquant == WeightQuant::kQ8_0 && df2_a10_enabled_impl()) ? df2_q8_v2_mode_impl() : 0;
    const bool allow_par_sel_head = (max_drafts_override > 0) || (q8_v2_mode > 0 && D > 16);
    cudaStream_t st = cs;

    const bool use_kv_ring_batch = kv_fp16 && df2_batch_early_commit_enabled();
    if (use_kv_ring_batch && total_ctx > 0) {
        if (!ensure_batch_ctx_req(bw, err)) return false;
    }

    if (mini_tree) {
        bw->h_tree_params->tree_temp = tree_temp;
        bw->h_tree_params->depth_decay = depth_decay;
        bw->h_tree_params->tree_m = clamped_tree_m;
        bw->h_tree_params->max_width = clamped_max_width;
    }

    int ctx_off[kMaxBatchReqs]{};
    {
        int cur_ctx = 0;
        for (int i = 0; i < n_reqs; ++i) {
            const auto& r = reqs[i];
            ctx_off[i] = cur_ctx;
            for (int k = 0; k < r.n_new; ++k) {
                bw->h_ctx_map[cur_ctx] = r.row_off + k;
                bw->h_ctx_pos[cur_ctx] = (int32_t) (r.pos0 + k);
                if (use_kv_ring_batch) bw->h_ctx_req[cur_ctx] = i;
                ++cur_ctx;
            }
            const int64_t s = r.pos0 + r.n_new;
            bw->h_slot_meta[i * 4 + 0] = r.anchor;
            bw->h_slot_meta[i * 4 + 1] = (int32_t) s;
            bw->h_slot_meta[i * 4 + 2] = slot_epoch(r.slot);
            bw->h_slot_meta[i * 4 + 3] = 0;
            for (int j = 0; j < B; ++j) {
                bw->h_blk_pos[i * B + j] = (int32_t) (s + j);
                bw->h_blk_tok[i * B + j] = (j == 0) ? r.anchor : C.mask_token_id;
            }
            if (embed_kind == EmbedKind::kHostFn) {
                host_embed_fn(r.anchor, bw->h_anchors + size_t(i) * size_t(N));
            }
        }
    }

    bool stream_dirty = false;
    struct DirtySyncGuard {
        cudaStream_t st;
        bool& dirty;
        ~DirtySyncGuard() {
            if (dirty && st) (void) cudaStreamSynchronize(st);
        }
    } dirty_sync{st, stream_dirty};

    try {
        // ---- Step A: Batched context ingest across all slots with n_new > 0 ----
        if (total_ctx > 0) {
            stream_dirty = true;
            {
                Df2Args a;
                a.p[0] = batch_taps_dev;
                a.p[1] = bw->d_ctx_map;
                a.p[2] = bw->ctx_taps;
                a.n[0] = TAP_N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(max_src_row + 1) * size_t(TAP_N) * 4u,
                                         size_t(total_ctx) * 4u,
                                         size_t(total_ctx) * size_t(TAP_N) * 4u};
                run_df2("df2_gather_taps_rows", a, st, {grid_div(TAP_N, 256), uint32_t(total_ctx), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            launch_rope_table(bw->d_ctx_pos, total_ctx, bw->rt_ctx, st);
            const bool a10_fc = can_a10_gemm(total_ctx, TAP_N, bw->xh, bw->xh_elems);
            const bool a10_kv = can_a10_gemm(total_ctx, N, bw->xh, bw->xh_elems);
            if (a10_fc) {
                launch_f32_to_half(bw->ctx_taps, bw->xh, int64_t(total_ctx) * int64_t(TAP_N), st);
            } else if (!bf16) {
                launch_quant_rows(bw->ctx_taps, TAP_N, bw->xqc, bw->xdc, total_ctx, st);
            }
            {
                const MatSlot* fcm[1] = {&fc_w};
                float* fco[1] = {bw->fcy};
                launch_gemm(fcm, fco, 1, bw->ctx_taps, bw->xqc, bw->xdc, total_ctx, st,
                            a10_fc ? bw->xh : nullptr);
            }
            launch_rms_quant(bw->fcy, hidden_norm, bf16 ? bw->hctx : nullptr, N, C.rms_norm_eps,
                             (bf16 || a10_kv) ? nullptr : bw->xqc,
                             (bf16 || a10_kv) ? nullptr : bw->xdc,
                             total_ctx, st, a10_kv ? bw->xh : nullptr);

            const size_t kv_ring_b = kv_ring_bytes();
            for (int l = 0; l < C.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                const MatSlot* ms[2] = {&L.k_proj, &L.v_proj};
                float* os[2] = {bw->kc, bw->vc};
                launch_gemm(ms, os, 2, bw->hctx, bw->xqc, bw->xdc, total_ctx, st,
                            a10_kv ? bw->xh : nullptr);

                if (use_kv_ring_batch) {
                    launch_kv_ring_batch_f16(l, slots_arr, n_reqs, total_ctx,
                                             bw->kc, bw->vc, L.k_norm,
                                             bw->d_ctx_pos, bw->d_ctx_req, bw->rt_ctx,
                                             bw->d_slot_meta, 4, 2, size_t(n_reqs) * 16u, st);
                } else {
                    gpu::metal::ParallelScope par_kv(static_cast<gpu::Stream>(st), n_ctx_slots > 1);
                    for (int i = 0; i < n_reqs; ++i) {
                        const int nn = reqs[i].n_new;
                        if (nn <= 0) continue;
                        const int c0 = ctx_off[i];
                        const size_t kv_b = size_t(nn) * size_t(KV) * 4u;
                        Df2Args a;
                        a.p[0] = bw->kc + size_t(c0) * size_t(KV);
                        a.p[1] = bw->vc + size_t(c0) * size_t(KV);
                        a.p[2] = L.k_norm;
                        a.p[3] = bw->d_ctx_pos + c0;
                        a.p[4] = bw->rt_ctx + size_t(c0) * 128u;
                        a.p[5] = slot_kring(reqs[i].slot, l);
                        a.p[6] = slot_vring(reqs[i].slot, l);
                        a.p[7] = (l == 0) ? slot_tag(reqs[i].slot) : nullptr;
                        a.p[8] = bw->d_slot_meta + i * 4 + 2;
                        a.n[0] = kRing;
                        a.n[1] = C.num_kv_heads;
                        a.f[0] = C.rms_norm_eps;
                        const gpu::metal::Access modes[9] = {
                            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                        const size_t sizes[9] = {
                            kv_b, kv_b, size_t(kHd) * 4u, size_t(nn) * 4u, size_t(nn) * 128u * 4u,
                            kv_ring_b, kv_ring_b, (l == 0) ? size_t(kRing) * 8u : 0u, 4u};
                        run_df2(kv_fp16 ? "df2_kv_ring_f16" : "df2_kv_ring", a, st,
                                {uint32_t(nn), uint32_t(C.num_kv_heads), 1}, kHd,
                                {a.p, 9, true, nullptr, modes, sizes});
                    }
                }
            }
        }

        // ---- Step B + Step C: Batched drafter forward (M = n_reqs * B) + LM Head / Top-K / Selector (D = n_reqs * nd) ----
        auto emit_step_bc = [&]() -> bool {
            launch_rope_table(bw->d_blk_pos, M, bw->rt_blk, st);

            if (embed_kind == EmbedKind::kDeviceBuf) {
                Df2Args a;
                a.p[0] = tok_embd_dev;
                a.p[1] = bw->d_blk_tok;
                a.p[2] = bw->h;
                a.i64[0] = tok_embd_vocab;
                a.n[0] = (int) tok_embd_type;
                a.n[1] = N;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {0u, size_t(M) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_embed_gather", a, st, {grid_div(N, 256), uint32_t(M), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else if (embed_kind == EmbedKind::kCallback) {
                embed_fn(bw->d_blk_tok, M, bw->h, st);
            } else if (embed_kind == EmbedKind::kHostFn) {
                Df2Args a;
                a.p[0] = bw->m_anchors;
                a.p[1] = mask_emb_dev;
                a.p[2] = bw->h;
                a.n[0] = N;
                a.n[1] = B;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(n_reqs) * size_t(N) * 4u, size_t(N) * 4u, size_t(M) * size_t(N) * 4u};
                run_df2("df2_host_embed_fill_batch", a, st, {grid_div(N, 256), uint32_t(n_reqs), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            } else {
                err = "dflash2_poly: embedding not bound";
                return false;
            }

            const bool a10_blk = can_a10_gemm(M, N, bw->xh, bw->xh_elems) &&
                                 can_a10_gemm(M, HQ, bw->xh, bw->xh_elems) &&
                                 can_a10_gemm(M, I, bw->xh, bw->xh_elems);
            const bool a10_sel = can_a10_gemm(D, N, bw->xh, bw->xh_elems);

            launch_rms_quant(bw->h, layers[0].input_norm, bw->xn, N, C.rms_norm_eps,
                             (bf16 || a10_blk) ? nullptr : bw->xqp,
                             (bf16 || a10_blk) ? nullptr : bw->xdp,
                             M, st, a10_blk ? bw->xh : nullptr);

            const size_t gqa = size_t(C.num_heads / C.num_kv_heads);
            const size_t n_tiles = size_t(C.num_kv_heads) * ((gqa + 3u) / 4u);
            const size_t part_per_req = size_t(kMaxAttnChunks) * n_tiles * 32u * 130u;

            for (int l = 0; l < C.num_layers; ++l) {
                const LayerWeights& L = layers[(size_t) l];
                {
                    const MatSlot* m[1] = {&L.attn_conv_proj};
                    float* y[1] = {bw->dyn};
                    launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                launch_conv_quant(bw->xn, bw->dyn, dyn_stride, L.attn_conv_base, N, G,
                                  bf16 ? bw->xc : nullptr,
                                  (bf16 || a10_blk) ? nullptr : bw->xqp,
                                  (bf16 || a10_blk) ? nullptr : bw->xdp,
                                  M, st, B, a10_blk ? bw->xh : nullptr);
                {
                    const MatSlot* m[3] = {&L.q_proj, &L.k_proj, &L.v_proj};
                    float* y[3] = {bw->q, bw->k, bw->v};
                    launch_gemm(m, y, 3, bw->xc, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                {
                    Df2Args a;
                    a.p[0] = bw->q;
                    a.p[1] = bw->k;
                    a.p[2] = L.q_norm;
                    a.p[3] = L.k_norm;
                    a.p[4] = bw->rt_blk;
                    a.p[5] = bw->qn;
                    a.p[6] = bw->kblk;
                    a.n[0] = C.num_heads;
                    a.n[1] = C.num_kv_heads;
                    a.f[0] = C.rms_norm_eps;
                    const size_t qb = size_t(M) * size_t(HQ) * 4u;
                    const size_t kb = size_t(M) * size_t(KV) * 4u;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {qb, kb, size_t(kHd) * 4u, size_t(kHd) * 4u,
                                             size_t(M) * 128u * 4u, qb, kb};
                    run_df2("df2_norm_rope_qk", a, st,
                            {uint32_t(M), uint32_t(C.num_heads + C.num_kv_heads), 1}, kHd,
                            {a.p, 7, true, nullptr, modes, sizes});
                }
                if (can_attn_batch_f16()) {
                    launch_attn_part_batch_f16(
                        l, slots_arr, n_reqs, bw->qn, bw->kblk, bw->v,
                        bw->d_slot_meta, 4, 1, 2, size_t(n_reqs) * 16u, bw->part, st, 0);
                    launch_attn_merge_batch(
                        n_reqs, bw->part, bw->d_slot_meta, 4, 1, size_t(n_reqs) * 16u,
                        bw->ao, bw->xqp, bw->xdp, st, a10_blk ? bw->xh : nullptr);
                } else {
                    {
                        gpu::metal::ParallelScope par_part(static_cast<gpu::Stream>(st), n_reqs > 1);
                        for (int i = 0; i < n_reqs; ++i) {
                            launch_attn_part_slot(
                                l, reqs[i].slot,
                                bw->qn + size_t(i) * size_t(B) * size_t(HQ),
                                bw->kblk + size_t(i) * size_t(B) * size_t(KV),
                                bw->v + size_t(i) * size_t(B) * size_t(KV),
                                bw->d_slot_meta + i * 4 + 1,
                                bw->d_slot_meta + i * 4 + 2,
                                bw->part + size_t(i) * part_per_req,
                                st);
                        }
                    }
                    {
                        gpu::metal::ParallelScope par_merge(static_cast<gpu::Stream>(st), n_reqs > 1);
                        for (int i = 0; i < n_reqs; ++i) {
                            launch_attn_merge_slot(
                                bw->part + size_t(i) * part_per_req,
                                bw->d_slot_meta + i * 4 + 1,
                                bw->ao + size_t(i) * size_t(B) * size_t(HQ),
                                bw->xqp + size_t(i) * size_t(B) * size_t(HQ),
                                bw->xdp + size_t(i) * size_t(B) * size_t(HQ >> 5),
                                st, a10_blk ? (bw->xh + size_t(i) * size_t(B) * size_t(HQ)) : nullptr);
                        }
                    }
                }
                {
                    const MatSlot* m[1] = {&L.o_proj};
                    float* y[1] = {bw->o};
                    launch_gemm(m, y, 1, bw->ao, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                launch_conv_rms_quant(bw->o, bw->dyn + dyn_half, dyn_stride, L.attn_conv_base + 2 * N, bw->h,
                                      L.post_attn_norm, bw->xn, N, G, C.rms_norm_eps,
                                      (bf16 || a10_blk) ? nullptr : bw->xqp,
                                      (bf16 || a10_blk) ? nullptr : bw->xdp,
                                      M, st, B, a10_blk ? bw->xh : nullptr);
                {
                    const MatSlot* m[1] = {&L.mlp_conv_proj};
                    float* y[1] = {bw->dyn};
                    launch_gemm(m, y, 1, bw->xn, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                launch_conv_quant(bw->xn, bw->dyn, dyn_stride, L.mlp_conv_base, N, G,
                                  bf16 ? bw->xc : nullptr,
                                  (bf16 || a10_blk) ? nullptr : bw->xqp,
                                  (bf16 || a10_blk) ? nullptr : bw->xdp,
                                  M, st, B, a10_blk ? bw->xh : nullptr);
                {
                    const MatSlot* m[2] = {&L.gate_proj, &L.up_proj};
                    float* y[2] = {bw->gate, bw->up};
                    launch_gemm(m, y, 2, bw->xc, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                launch_swiglu_quant(bw->gate, bw->up, I, bf16 ? bw->swi : nullptr,
                                    (bf16 || a10_blk) ? nullptr : bw->xqp,
                                    (bf16 || a10_blk) ? nullptr : bw->xdp,
                                    M, st, a10_blk ? bw->xh : nullptr);
                {
                    const MatSlot* m[1] = {&L.down_proj};
                    float* y[1] = {bw->mlp};
                    launch_gemm(m, y, 1, bw->swi, bw->xqp, bw->xdp, M, st, a10_blk ? bw->xh : nullptr);
                }
                const bool is_last = (l + 1 == C.num_layers);
                const float* next_gamma = !is_last ? layers[(size_t) (l + 1)].input_norm : final_norm;
                float* next_out = !is_last ? bw->xn : bw->fn;
                const bool quant_next = (!bf16) && (!is_last) && (!a10_blk);
                const bool write_xh_next = (!is_last) && a10_blk;
                launch_conv_rms_quant(bw->mlp, bw->dyn + dyn_half, dyn_stride, L.mlp_conv_base + 2 * N, bw->h,
                                      next_gamma, next_out, N, G, C.rms_norm_eps,
                                      quant_next ? bw->xqp : nullptr, quant_next ? bw->xdp : nullptr,
                                      M, st, B, write_xh_next ? bw->xh : nullptr);
            }

            {
                Df2Args a;
                a.p[0] = bw->fn;
                a.p[1] = bw->fn_mask;
                a.n[0] = N;
                a.n[1] = B;
                a.n[2] = nd;
                const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizes[2] = {size_t(M) * size_t(N) * 4u, size_t(D) * size_t(N) * 4u};
                run_df2("df2_gather_mask_rows", a, st, {grid_div(N, 256), uint32_t(D), 1}, 256,
                        {a.p, 2, true, nullptr, modes, sizes});
            }

            const int64_t lcols = head_tile_q6k_n8 ? head_pad_rows : n_dvocab;
            const int head_max_r = poly::metal_a10_max_decode_rows();
            auto batch_head_fits = [&](int r) noexcept -> bool {
                return poly::metal_dense_a10_head_fits((int) head_type, N, (int) n_dvocab, r, head_planar_q6k);
            };
            auto batch_head_chunk_rows = [&](int rem) noexcept -> int {
                int nc = std::min(head_max_r, rem);
                if (rem > head_max_r && !batch_head_fits(rem - head_max_r)) {
                    const int half = rem / 2;
                    if (half <= head_max_r && (rem - half) <= head_max_r &&
                        batch_head_fits(half) && batch_head_fits(rem - half)) {
                        nc = half;
                    }
                }
                return nc;
            };
            bool a10_head = false;
            if (head_tile_q6k_n8) {
                a10_head = (bw->xh != nullptr) && size_t(D) * size_t(N) <= bw->xh_elems &&
                           poly::metal_dense_a10_enabled();
            } else if (!head_indexed && head_type != 0u && head_type != 30u &&
                       poly::metal_dense_a10_enabled() && bw->xh != nullptr &&
                       size_t(D) * size_t(N) <= bw->xh_elems &&
                       !(head_type == 8u && poly::metal_planar_q8_is_registered(head_w)) &&
                       (head_planar_q6k || n_dvocab >= 4096)) {
                bool all_ok = (head_max_r > 0);
                for (int c0 = 0; all_ok && c0 < D;) {
                    const int nc = batch_head_chunk_rows(D - c0);
                    if (nc <= 0 || !batch_head_fits(nc)) {
                        all_ok = false;
                        break;
                    }
                    c0 += nc;
                }
                a10_head = all_ok;
            }

            if (a10_sel || a10_head) {
                launch_f32_to_half(bw->fn_mask, bw->xh, int64_t(D) * int64_t(N), st);
            }
            if (!bf16 && !a10_sel) {
                launch_quant_rows(bw->fn_mask, N, bw->xqp, bw->xdp, D, st);
            }
            const auto run_sel_proj = [&]() {
                const MatSlot* m[1] = {&sel_proj_w};
                float* y[1] = {bw->hsel};
                launch_gemm(m, y, 1, bw->fn_mask, bw->xqp, bw->xdp, D, st, a10_sel ? bw->xh : nullptr);
            };
            const int sel_max_tile =
                (a10_sel && q8_v2_mode > 0)
                    ? df2_a10_q8_v2_max_tile(q8_v2_mode, N, R, uint32_t((R + 15) / 16))
                    : 16;
            const bool sel_single_disp =
                a10_sel ? (D <= sel_max_tile)
                        : (D <= 8 || (wquant == WeightQuant::kQ8_0 && gpu::metal::optimize() && (N & 63) == 0));
            const bool par_sel_head_en = allow_par_sel_head && sel_single_disp;

            if (head_tile_q6k_n8) {
                if (a10_head) {
                    const bool head_single_disp = (D <= 32);
                    if (par_sel_head_en && head_single_disp) {
                        gpu::metal::ParallelScope par_head(static_cast<gpu::Stream>(st), true);
                        run_sel_proj();
                        poly::planar_q6_n8_gemm_f16(
                            head_w, bw->xh, bw->logits, N, (int) head_pad_rows, D, st,
                            poly::metal_fast_math_enabled());
                    } else {
                        run_sel_proj();
                        for (int c0 = 0; c0 < D; c0 += 32) {
                            const int nc = std::min(32, D - c0);
                            poly::planar_q6_n8_gemm_f16(
                                head_w, bw->xh + size_t(c0) * size_t(N),
                                bw->logits + size_t(c0) * size_t(lcols),
                                N, (int) head_pad_rows, nc, st, poly::metal_fast_math_enabled());
                        }
                    }
                } else {
                    run_sel_proj();
                    for (int c0 = 0; c0 < D; c0 += 32) {
                        const int nc = std::min(32, D - c0);
                        poly::planar_q6_n8_gemm_f32(
                            head_w, bw->fn_mask + size_t(c0) * size_t(N),
                            bw->logits + size_t(c0) * size_t(lcols),
                            N, (int) head_pad_rows, nc, st, poly::metal_fast_math_enabled());
                    }
                }
            } else if (head_type == 0u) {
                gpu::metal::ParallelScope par_head(static_cast<gpu::Stream>(st), par_sel_head_en);
                run_sel_proj();
                gemv_f32(static_cast<const float*>(head_w), bw->fn_mask, bw->logits, N, (int) n_dvocab,
                         (int) n_dvocab, D, st);
            } else if (head_type == 30u) {
                gpu::metal::ParallelScope par_head(static_cast<gpu::Stream>(st), par_sel_head_en);
                run_sel_proj();
                gemv_bf16(static_cast<const uint16_t*>(head_w), bw->fn_mask, bw->logits, N, (int) n_dvocab,
                          (int) n_dvocab, D, st);
            } else {
                bool head_done = false;
                bool sel_done = false;
                if (a10_head) {
                    const bool head_single_disp = (D <= head_max_r);
                    if (par_sel_head_en && head_single_disp) {
                        gpu::metal::ParallelScope par_head(static_cast<gpu::Stream>(st), true);
                        run_sel_proj();
                        sel_done = true;
                        head_done = poly::metal_dense_a10_mul_f16_head(
                            (int) head_type, head_w, bw->xh, bw->logits, N, (int) n_dvocab, D,
                            head_planar_q6k, st);
                    } else {
                        run_sel_proj();
                        sel_done = true;
                        head_done = true;
                        for (int c0 = 0; c0 < D;) {
                            const int nc = batch_head_chunk_rows(D - c0);
                            if (!poly::metal_dense_a10_mul_f16_head(
                                    (int) head_type, head_w, bw->xh + size_t(c0) * size_t(N),
                                    bw->logits + size_t(c0) * size_t(n_dvocab), N, (int) n_dvocab,
                                    nc, head_planar_q6k, st)) {
                                head_done = false;
                                break;
                            }
                            c0 += nc;
                        }
                    }
                }
                if (!head_done) {
                    bool planar_done = false;
                    if (head_type == 14u && poly::metal_planar_pack_registry_active()) {
                        int64_t no_full = 0;
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            if (poly::metal_planar_pack_query_entry(idx_w, nullptr, &no_full) ==
                                poly::PlanarPackFormat::Q6_K_N8) {
                                if (!sel_done) {
                                    run_sel_proj();
                                    sel_done = true;
                                }
                                poly::planar_q6_n8_gemm_f32_indexed(
                                    idx_w, dvocab, (int) n_dvocab, (int) no_full,
                                    bw->fn_mask, bw->logits, N, D, st, poly::metal_fast_math_enabled());
                                planar_done = true;
                            }
                        } else if (poly::metal_planar_pack_query_entry(head_w, nullptr, &no_full) ==
                                   poly::PlanarPackFormat::Q6_K_N8) {
                            if (n_dvocab != no_full && ((n_dvocab & 7) != 0 || (no_full & 7) != 0)) {
                                poly::metal_planar_q6_n8_abort_unsupported("dflash2_batch(unaligned head slice)", head_w);
                            }
                            if (!sel_done) {
                                run_sel_proj();
                                sel_done = true;
                            }
                            poly::planar_q6_n8_gemm_f32(
                                head_w, bw->fn_mask, bw->logits, N, (int) n_dvocab, D, st,
                                poly::metal_fast_math_enabled());
                            planar_done = true;
                        }
                    }
                    if (!planar_done) {
                        {
                            gpu::metal::ParallelScope par_q(static_cast<gpu::Stream>(st), !sel_done && par_sel_head_en);
                            if (!sel_done) {
                                run_sel_proj();
                                sel_done = true;
                            }
                            kernels::native_quantize_q8_1(bw->fn_mask, bw->xq_head, N, D, st);
                        }
                        const size_t xq_row_b = kernels::native_q8_1_bytes(N);
                        if (head_indexed || head_planar_q6k) {
                            const void* idx_w = head_planar_q6k ? orig_head_w : head_w;
                            for (int c0 = 0; c0 < D; c0 += 8) {
                                const int nc = std::min(8, D - c0);
                                mmvq_rows_indexed((int) head_type, idx_w, dvocab,
                                                  bw->xq_head + size_t(c0) * xq_row_b,
                                                  bw->logits + size_t(c0) * size_t(n_dvocab),
                                                  N, (int) n_dvocab, nc, st);
                            }
                        } else {
                            const int chunk_lim =
                                std::max(1, kernels::native_mmvq_max_rows((int) head_type, N, (int) n_dvocab));
                            for (int c0 = 0; c0 < D; c0 += chunk_lim) {
                                const int nc = std::min(chunk_lim, D - c0);
                                kernels::native_mmvq((int) head_type, head_w,
                                                     bw->xq_head + size_t(c0) * xq_row_b,
                                                     bw->logits + size_t(c0) * size_t(n_dvocab),
                                                     N, (int) n_dvocab, nc, st);
                            }
                        }
                    }
                }
            }
            if (head_scale != 1.0f) {
                axpy(bw->logits, head_scale, bw->logits, (int) (D * lcols), false, st);
            }

            float* cval = reinterpret_cast<float*>(bw->topscratch);
            int32_t* cidx = reinterpret_cast<int32_t*>(bw->topscratch + size_t(D) * size_t(kTopBlocks) * size_t(kTopK));
            const size_t top_tmp_b = size_t(D) * size_t(kTopBlocks) * size_t(kTopK) * 4u;
            {
                Df2Args a;
                a.p[0] = bw->logits;
                a.p[1] = cval;
                a.p[2] = cidx;
                a.n[0] = (int) n_dvocab;
                a.n[1] = head_tile_q6k_n8 ? (int) head_pad_rows : 0;
                const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[3] = {size_t(D) * size_t(lcols) * 4u, top_tmp_b, top_tmp_b};
                run_df2("df2_topk_part", a, st, {uint32_t(D), uint32_t(kTopBlocks), 1}, 256,
                        {a.p, 3, true, nullptr, modes, sizes});
            }
            {
                Df2Args a;
                a.p[0] = cval;
                a.p[1] = cidx;
                a.p[2] = dvocab;
                a.p[3] = bw->topval;
                a.p[4] = bw->toptok;
                const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                     gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t sizes[5] = {top_tmp_b, top_tmp_b, dvocab ? size_t(n_dvocab) * 4u : 0u,
                                         size_t(D) * size_t(kTopK) * 4u, size_t(D) * size_t(kTopK) * 4u};
                run_df2("df2_topk_merge", a, st, {uint32_t(D), 1, 1}, 256,
                        {a.p, 5, true, nullptr, modes, sizes});
            }
            {
                const size_t cb_b = cb_q4 ? size_t(C.vocab_size) * size_t(R >> 5) * 18u
                                          : size_t(C.vocab_size) * size_t(R) * 2u;
                if (mini_tree) {
                    Df2Args a;
                    a.p[0] = bw->hsel;
                    a.p[1] = bw->topval;
                    a.p[2] = bw->toptok;
                    a.p[3] = pred_cb;
                    a.p[4] = succ_cb;
                    a.p[5] = bw->d_slot_meta;
                    a.p[6] = bw->d_out;
                    a.p[7] = bw->d_mini_trees;
                    a.p[8] = bw->d_tree_params;
                    a.i64[0] = C.vocab_size;
                    a.n[0] = R;
                    a.n[1] = nd;
                    a.f[0] = C.output_multiplier;
                    a.f[1] = C.logit_softcap;
                    const gpu::metal::Access modes[9] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
                    const size_t sizes[9] = {
                        size_t(D) * size_t(R) * 4u,
                        size_t(D) * size_t(kTopK) * 4u,
                        size_t(D) * size_t(kTopK) * 4u,
                        cb_b, cb_b, size_t(n_reqs) * 16u, size_t(n_reqs) * 128u,
                        size_t(n_reqs) * sizeof(PolyTreeSpec),
                        sizeof(BatchWork::MiniTreeParams)};
                    run_df2(cb_q4 ? "df2_select_mini_tree_batch_q4" : "df2_select_mini_tree_batch_bf16",
                            a, st, {uint32_t(n_reqs), 1, 1}, 256, {a.p, 9, true, nullptr, modes, sizes});
                } else {
                    Df2Args a;
                    a.p[0] = bw->hsel;
                    a.p[1] = bw->topval;
                    a.p[2] = bw->toptok;
                    a.p[3] = pred_cb;
                    a.p[4] = succ_cb;
                    a.p[5] = bw->d_slot_meta;
                    a.p[6] = bw->d_out;
                    a.i64[0] = C.vocab_size;
                    a.n[0] = R;
                    a.n[1] = nd;
                    a.f[0] = C.output_multiplier;
                    a.f[1] = C.logit_softcap;
                    const gpu::metal::Access modes[7] = {
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                        gpu::metal::Access::W};
                    const size_t sizes[7] = {
                        size_t(D) * size_t(R) * 4u,
                        size_t(D) * size_t(kTopK) * 4u,
                        size_t(D) * size_t(kTopK) * 4u,
                        cb_b, cb_b, size_t(n_reqs) * 16u, size_t(n_reqs) * 128u};
                    run_df2(cb_q4 ? "df2_select_batch_q4" : "df2_select_batch_bf16", a, st,
                            {uint32_t(n_reqs), 1, 1}, 256, {a.p, 7, true, nullptr, modes, sizes});
                }
            }
            return true;
        };

        const bool want_graph = graphs_on && embed_kind != EmbedKind::kCallback;
        bool launched_graph = false;
        if (want_graph) {
            BatchGraphKey key{};
            key.n_reqs = n_reqs;
            key.nd = nd;
            key.head_type = head_type;
            key.head_indexed = head_indexed;
            key.head_planar_q6k = head_planar_q6k;
            key.head_tile_q6k_n8 = head_tile_q6k_n8;
            key.head_pad_rows = head_pad_rows;
            key.planar_q6k_tm32_ft1 = poly::metal_planar_q6k_tm32_ft1_enabled();
            key.head_q6k_n8_reg = head_is_planar_q6k_live();
            key.n_dvocab = n_dvocab;
            key.embed_kind = static_cast<int>(embed_kind);
            key.kv_fp16 = kv_fp16;
            key.df2_attn_batch = can_attn_batch_f16();
            key.df2_a10 = (wquant == WeightQuant::kQ8_0) && df2_a10_enabled_impl();
            key.dense_a10 = poly::metal_dense_a10_enabled();
            key.df2_q8_v2 = q8_v2_mode;
            key.df2_conv_vec = df2_conv_vec_enabled_impl();
            key.df2_ctx_mpp = (wquant == WeightQuant::kQ8_0) && df2_ctx_mpp_enabled_impl();
            key.par_sel_head = allow_par_sel_head;
            key.df2_mini_tree = mini_tree;
            key.tree_m = clamped_tree_m;
            for (int i = 0; i < n_reqs; ++i) key.slots[i] = reqs[i].slot;

            BatchGraphEntry* hit = nullptr;
            BatchGraphEntry* victim = &bw->graphs[0];
            for (auto& e : bw->graphs) {
                if (e.exec && e.key == key) {
                    hit = &e;
                    break;
                }
                if (!e.exec) {
                    victim = &e;
                } else if (victim->exec && e.last_use < victim->last_use) {
                    victim = &e;
                }
            }
            if (!hit) {
                if (!ensure_planar_q6_n8_head_scratch(st, D)) {
                    err = "dflash2_poly: failed to pre-allocate planar Q6_K_N8 FP16 scratch";
                    return false;
                }
                const Clock::time_point tc = Clock::now();
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool rec_ok = false;
                    try {
                        rec_ok = emit_step_bc();
                    } catch (...) {
                        rec_ok = false;
                    }
                    cudaGraph_t graph = nullptr;
                    const cudaError_t ce = cudaStreamEndCapture(st, &graph);
                    cudaGraphExec_t gx = nullptr;
                    if (rec_ok && ce == cudaSuccess && graph &&
                        cudaGraphInstantiate(&gx, graph, 0) == cudaSuccess && gx) {
                        cudaGraphDestroy(graph);
                        if (victim->exec) {
                            (void) cudaStreamSynchronize(st);
                            cudaGraphExecDestroy(victim->exec);
                            victim->exec = nullptr;
                        }
                        victim->key = key;
                        victim->exec = gx;
                        hit = victim;
                        self.ms_capture += ms_since(tc);
                    } else {
                        if (graph) cudaGraphDestroy(graph);
                        if (gx) cudaGraphExecDestroy(gx);
                    }
                }
            }
            if (wait_early) {
                const cudaError_t we = cudaStreamWaitEvent(st, ev_commit_done, 0);
                if (we != cudaSuccess) {
                    err = std::string("dflash2_poly: draft_batch wait early commit: ") + cudaGetErrorString(we);
                    return false;
                }
            }
            if (hit && hit->exec) {
                hit->last_use = ++bw->graph_clock;
                stream_dirty = true;
                if (cudaGraphLaunch(hit->exec, st) == cudaSuccess) {
                    launched_graph = true;
                }
            }
        } else if (wait_early) {
            const cudaError_t we = cudaStreamWaitEvent(st, ev_commit_done, 0);
            if (we != cudaSuccess) {
                err = std::string("dflash2_poly: draft_batch wait early commit: ") + cudaGetErrorString(we);
                return false;
            }
        }
        if (!launched_graph) {
            stream_dirty = true;
            if (!emit_step_bc()) return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    stream_dirty = false;
    const cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft_batch sync: ") + cudaGetErrorString(se);
        return false;
    }
    if (wait_early) early_inflight = false;
    for (int i = 0; i < n_reqs; ++i) {
        const int32_t* ht = bw->h_out + i * 32;
        const float* hp = reinterpret_cast<const float*>(ht) + 16;
        if (mini_tree) {
            const PolyTreeSpec& ts = bw->h_mini_trees[i];
            if (trees_out) trees_out[i] = ts;
            const int n_nodes = std::clamp(int(ts.n), 1, clamped_tree_m);
            const int n_drafts = std::max(0, n_nodes - 1);
            if (counts_out) counts_out[i] = n_nodes;
            for (int j = 0; j < stride_drafts; ++j) {
                if (j < n_drafts) {
                    if (drafts_out) drafts_out[i * stride_drafts + j] = ht[j];
                    if (probs_out) probs_out[i * stride_drafts + j] = hp[j];
                } else {
                    if (drafts_out) drafts_out[i * stride_drafts + j] = 0;
                    if (probs_out) probs_out[i * stride_drafts + j] = 0.0f;
                }
            }
        } else {
            for (int j = 0; j < stride_drafts; ++j) {
                if (j < nd) {
                    if (drafts_out) drafts_out[i * stride_drafts + j] = ht[j];
                    if (probs_out) probs_out[i * stride_drafts + j] = hp[j];
                } else {
                    if (drafts_out) drafts_out[i * stride_drafts + j] = 0;
                    if (probs_out) probs_out[i * stride_drafts + j] = 0.0f;
                }
            }
        }
    }
    self.ms_draft += ms_since(t0);
    self.rounds += n_reqs;
    return true;
}

bool DFlash2Drafter::draft_batch(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                                 int32_t* drafts_out, float* probs_out, int stride_drafts, std::string& err,
                                 int max_drafts_override) {
    if (!impl_) {
        err = "dflash2_poly: must load() and bind embed+head before draft_batch()";
        return false;
    }
    return impl_->draft_batch_impl(*this, batch_taps_dev, reqs, n_reqs,
                                   false, 0, 0, 0.0f, 0.0f,
                                   drafts_out, probs_out, stride_drafts,
                                   nullptr, nullptr, err, max_drafts_override);
}

bool DFlash2Drafter::draft_batch_mini_tree(const float* batch_taps_dev, const BatchSlotReq* reqs, int n_reqs,
                                           int tree_m, int max_width, float tree_temp, float depth_decay,
                                           int32_t* drafts_out, float* probs_out, int stride_drafts,
                                           int* counts_out, PolyTreeSpec* trees_out, std::string& err,
                                           int max_drafts_override) {
    if (!impl_) {
        err = "dflash2_poly: must load() and bind embed+head before draft_batch_mini_tree()";
        return false;
    }
    return impl_->draft_batch_impl(*this, batch_taps_dev, reqs, n_reqs,
                                   true, tree_m, max_width, tree_temp, depth_decay,
                                   drafts_out, probs_out, stride_drafts,
                                   counts_out, trees_out, err, max_drafts_override);
}

bool DFlash2Drafter::draft_slots(const SlotDraftItem* items, int n_items, int ndraft_req, std::string& err) {
    if (!loaded() || !bound()) {
        err = "dflash2_poly: must load() and bind embed+head before draft_slots()";
        return false;
    }
    if (!items || n_items < 1 || n_items > Impl::kMsMaxSlots) {
        err = "dflash2_poly: invalid draft_slots n_items";
        return false;
    }
    const int B = impl_->cfg.block_size;
    const int nd = std::max(1, std::min(ndraft_req, B - 1));
    if (!early_commit_sync(err) || !context_wait(err)) return false;
    if (impl_->graphs_on) impl_->sync_graph_ctx_mpp();
    if (!impl_->ensure_ms_scratch(err)) return false;
    impl_->sync_runtime_mode();

    const Clock::time_point t0 = Clock::now();
    const int N = impl_->cfg.hidden_size;
    const int tap_n = (int) impl_->cfg.tap_layers.size() * N;

    int total_ctx = 0;
    for (int s = 0; s < n_items; ++s) {
        const auto& it = items[s];
        if (it.slot < 0 || it.slot >= impl_->n_rings || it.pos0 < 0 || it.n_new < 0) {
            err = "dflash2_poly: invalid SlotDraftItem";
            return false;
        }
        if (it.n_new > 0 && !it.taps) {
            err = "dflash2_poly: null taps with n_new > 0";
            return false;
        }
        const int64_t end_pos = it.pos0 + it.n_new;
        if (!impl_->cfg.use_sliding_window && end_pos > kRing) {
            err = "dflash2_poly: draft_slots exceeds ring capacity";
            return false;
        }
        total_ctx += it.n_new;
    }

    // Step 1: Batched context update across all slots with pending taps (chunks of <= 32 rows).
    if (total_ctx > 0) {
        int cur_s = 0, cur_i = 0;
        int rem = total_ctx;
        while (rem > 0) {
            const int chunk = std::min(rem, Impl::kMsMaxCtxRows);
            int dst_r = 0;
            while (dst_r < chunk) {
                while (cur_s < n_items && cur_i >= items[cur_s].n_new) {
                    ++cur_s;
                    cur_i = 0;
                }
                const auto& it = items[cur_s];
                const int take = std::min(chunk - dst_r, it.n_new - cur_i);
                const size_t copy_b = size_t(take) * size_t(tap_n) * sizeof(float);
                if (cudaMemcpyAsync(impl_->ms_taps_cat + size_t(dst_r) * size_t(tap_n),
                                    it.taps + size_t(cur_i) * size_t(tap_n), copy_b,
                                    cudaMemcpyDeviceToDevice, impl_->cs) != cudaSuccess) {
                    err = "dflash2_poly: draft_slots tap gather failed";
                    return false;
                }
                const int32_t ep = impl_->ms_slot_epoch[it.slot];
                for (int k = 0; k < take; ++k) {
                    impl_->h_ms_meta[0 + dst_r + k] = (int32_t) (it.pos0 + cur_i + k);
                    impl_->h_ms_meta[32 + dst_r + k] = it.slot;
                    impl_->h_ms_meta[64 + dst_r + k] = ep;
                }
                dst_r += take;
                cur_i += take;
            }
            if (impl_->graphs_on) {
                if (!impl_->ms_ctx_exec[chunk]) {
                    const Clock::time_point tc = Clock::now();
                    if (!impl_->capture_ms_ctx_graph(chunk, err)) return false;
                    ms_capture += ms_since(tc);
                }
                const cudaError_t le = cudaGraphLaunch(impl_->ms_ctx_exec[chunk], impl_->cs);
                if (le != cudaSuccess) {
                    err = std::string("dflash2_poly: ms_ctx cudaGraphLaunch: ") + cudaGetErrorString(le);
                    return false;
                }
            } else {
                if (!impl_->record_ms_context(chunk, impl_->cs, err)) return false;
            }
            rem -= chunk;
            if (rem > 0) {
                if (cudaStreamSynchronize(impl_->cs) != cudaSuccess) {
                    err = "dflash2_poly: draft_slots ctx chunk sync failed";
                    return false;
                }
            }
        }
    }

    // Step 2: Populate disjoint block metadata [96..255] and run single batched block + LM head + select.
    for (int s = 0; s < n_items; ++s) {
        const auto& it = items[s];
        const int32_t s_len = (int32_t) (it.pos0 + it.n_new);
        for (int j = 0; j < B; ++j) {
            impl_->h_ms_meta[96 + s * B + j] = s_len + j;
            impl_->h_ms_meta[160 + s * B + j] = (j == 0) ? it.anchor : impl_->cfg.mask_token_id;
        }
        impl_->h_ms_meta[224 + s] = s_len;
        impl_->h_ms_meta[232 + s] = impl_->ms_slot_epoch[it.slot];
        impl_->h_ms_meta[240 + s] = it.slot;
        impl_->h_ms_meta[248 + s] = it.anchor;
        if (impl_->embed_kind == Impl::EmbedKind::kHostFn) {
            impl_->host_embed_fn(it.anchor, impl_->h_ms_anchor_emb + size_t(s) * size_t(N));
        }
    }

    if (impl_->graphs_on) {
        impl_->invalidate_graphs_if_head_changed();
        if (!impl_->ms_blk_exec[n_items][nd]) {
            const Clock::time_point tc = Clock::now();
            if (!impl_->capture_ms_blk_graph(n_items, nd, err)) return false;
            ms_capture += ms_since(tc);
        }
        const cudaError_t le = cudaGraphLaunch(impl_->ms_blk_exec[n_items][nd], impl_->cs);
        if (le != cudaSuccess) {
            err = std::string("dflash2_poly: ms_blk cudaGraphLaunch: ") + cudaGetErrorString(le);
            return false;
        }
    } else {
        if (!impl_->record_ms_block_and_select(n_items, nd, impl_->cs, err)) return false;
    }

    const cudaError_t se = cudaStreamSynchronize(impl_->cs);
    if (se != cudaSuccess) {
        err = std::string("dflash2_poly: draft_slots sync: ") + cudaGetErrorString(se);
        return false;
    }

    const float* hp = reinterpret_cast<const float*>(impl_->h_ms_out + 64);
    for (int s = 0; s < n_items; ++s) {
        for (int j = 0; j < nd; ++j) {
            if (items[s].drafts) items[s].drafts[j] = impl_->h_ms_out[s * 8 + j];
            if (items[s].probs) items[s].probs[j] = hp[s * 8 + j];
        }
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

namespace metal_detail {

void dispatch_df2_select_mini_tree_batch_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_meta,
    int32_t* out_buf, PolyTreeSpec* out_trees, int n_reqs, int64_t vocab_size,
    int rank, int nd, int tree_m, int max_width,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream) {
    if (rank != 256)
        throw std::invalid_argument("dispatch_df2_select_mini_tree_batch_test: requires rank == 256");
    if (n_reqs < 1 || n_reqs > DFlash2Drafter::kMaxBatchReqs)
        throw std::invalid_argument("dispatch_df2_select_mini_tree_batch_test: n_reqs must be 1..8");
    if (nd < 1 || nd > 7)
        throw std::invalid_argument("dispatch_df2_select_mini_tree_batch_test: nd must be 1..7");

    struct TestMiniTreeParams {
        float tree_temp;
        float depth_decay;
        int32_t tree_m;
        int32_t max_width;
    };
    static_assert(sizeof(TestMiniTreeParams) == 16);

    void* h_params = nullptr;
    void* d_params = nullptr;
    if (!alloc_mapped(sizeof(TestMiniTreeParams), &h_params, &d_params)) {
        if (h_params) cudaFreeHost(h_params);
        throw std::runtime_error("dispatch_df2_select_mini_tree_batch_test: alloc_mapped failed");
    }
    auto* pm = static_cast<TestMiniTreeParams*>(h_params);
    pm->tree_temp = tree_temp;
    pm->depth_decay = depth_decay;
    pm->tree_m = tree_m;
    pm->max_width = max_width;

    const int D = n_reqs * nd;
    Df2Args a;
    a.p[0] = hsel;
    a.p[1] = topval;
    a.p[2] = toptok;
    a.p[3] = pred_cb;
    a.p[4] = succ_cb;
    a.p[5] = anchor_meta;
    a.p[6] = out_buf;
    a.p[7] = out_trees;
    a.p[8] = d_params;
    a.i64[0] = vocab_size;
    a.n[0] = rank;
    a.n[1] = nd;
    a.f[0] = out_mult;
    a.f[1] = softcap;

    const size_t cb_b = codebook_q4 ? size_t(vocab_size) * size_t(rank >> 5) * 18u
                                    : size_t(vocab_size) * size_t(rank) * 2u;
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[9] = {
        size_t(D) * size_t(rank) * 4u,
        size_t(D) * size_t(DFlash2Drafter::kTopK) * 4u,
        size_t(D) * size_t(DFlash2Drafter::kTopK) * 4u,
        cb_b, cb_b,
        size_t(n_reqs) * 16u,
        size_t(n_reqs) * 128u,
        out_trees ? (size_t(n_reqs) * sizeof(PolyTreeSpec)) : 0u,
        sizeof(TestMiniTreeParams)};
    try {
        run_df2(codebook_q4 ? "df2_select_mini_tree_batch_q4" : "df2_select_mini_tree_batch_bf16",
                a, stream, {uint32_t(n_reqs), 1u, 1u}, 256u,
                {a.p, 9u, true, nullptr, modes, sizes});
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    } catch (...) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        cudaFreeHost(h_params);
        throw;
    }
    cudaFreeHost(h_params);
}

void dispatch_df2_select_tree16_test(
    bool codebook_q4, const float* hsel, const float* topval, const int32_t* toptok,
    const void* pred_cb, const void* succ_cb, const int32_t* anchor_tok,
    int32_t* out_tok, float* out_prob, PolyTreeSpec16* out_tree16, int64_t vocab_size,
    int rank, int rows, int max_width, int target_nodes,
    float out_mult, float softcap, float tree_temp, float depth_decay, void* stream) {
    if (rank != 256)
        throw std::invalid_argument("dispatch_df2_select_tree16_test: requires rank == 256");
    if (rows < 0 || rows > 7)
        throw std::invalid_argument("dispatch_df2_select_tree16_test: rows must be 0..7");

    Df2Args a;
    a.p[0] = hsel;
    a.p[1] = topval;
    a.p[2] = toptok;
    a.p[3] = pred_cb;
    a.p[4] = succ_cb;
    a.p[5] = anchor_tok;
    a.p[6] = out_tok;
    a.p[7] = out_prob;
    a.p[8] = out_tree16;
    a.i64[0] = vocab_size;
    a.n[0] = rank;
    a.n[1] = rows;
    a.n[2] = max_width;
    a.n[3] = target_nodes;
    a.f[0] = out_mult;
    a.f[1] = softcap;
    a.f[2] = tree_temp;
    a.f[3] = depth_decay;

    const size_t cb_b = codebook_q4 ? size_t(vocab_size) * size_t(rank >> 5) * 18u
                                    : size_t(vocab_size) * size_t(rank) * 2u;
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[9] = {
        size_t(std::max(rows, 1)) * size_t(rank) * 4u,
        size_t(std::max(rows, 1)) * size_t(DFlash2Drafter::kTopK) * 4u,
        size_t(std::max(rows, 1)) * size_t(DFlash2Drafter::kTopK) * 4u,
        cb_b, cb_b, 4u, 64u, 64u, out_tree16 ? sizeof(PolyTreeSpec16) : 0u};
    run_df2(codebook_q4 ? "df2_select_tree16_q4" : "df2_select_tree16_bf16",
            a, stream, {1u, 1u, 1u}, 256u,
            {a.p, out_tree16 ? 9u : 8u, true, nullptr, modes, sizes});
}

void df2_test_attn_legacy_f16(const float* q, const void* kring, const void* vring,
                              const float* kblk, const float* vblk,
                              const int32_t* s_dev, const int64_t* tag, const int32_t* ep_dev,
                              float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                              int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                              void* stream) {
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const int hq = n_heads * kHd;
    const size_t kv_ring_b = size_t(ring_slots) * size_t(n_kv) * size_t(kHd) * sizeof(uint16_t);
    const size_t part_b = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
    {
        Df2Args a;
        a.p[0] = q;
        a.p[1] = kring;
        a.p[2] = vring;
        a.p[3] = kblk;
        a.p[4] = vblk;
        a.p[5] = s_dev;
        a.p[6] = part;
        a.p[7] = tag;
        a.p[8] = ep_dev;
        a.n[0] = ring_slots;
        a.n[1] = window;
        a.n[2] = n_heads;
        a.n[3] = n_kv;
        a.n[4] = q_tiles;
        a.n[5] = n_blk;
        a.n[6] = is_causal;
        a.n[7] = 0;
        const gpu::metal::Access modes[9] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[9] = {
            size_t(n_blk) * size_t(hq) * 4u, kv_ring_b, kv_ring_b,
            size_t(n_blk) * size_t(n_kv) * size_t(kHd) * 4u,
            size_t(n_blk) * size_t(n_kv) * size_t(kHd) * 4u,
            4u, part_b, tag ? size_t(ring_slots) * 8u : 0u, ep_dev ? 4u : 0u};
        run_df2("df2_attn_part_f16", a, stream,
                {uint32_t(n_tiles * n_blk), uint32_t(kMaxAttnChunks), 1u}, 128u,
                {a.p, 9u, true, nullptr, modes, sizes});
    }
    {
        Df2Args a;
        a.p[0] = part;
        a.p[1] = s_dev;
        a.p[2] = ao_out;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.p[5] = xh_out;
        a.n[0] = window;
        a.n[1] = n_heads;
        a.n[2] = n_kv;
        a.n[3] = q_tiles;
        a.n[4] = n_blk;
        const gpu::metal::Access modes[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes[6] = {
            part_b, 4u,
            ao_out ? size_t(n_blk) * size_t(hq) * 4u : 0u,
            xq_out ? size_t(n_blk) * size_t(hq) : 0u,
            xd_out ? size_t(n_blk) * size_t(hq >> 5) * 4u : 0u,
            xh_out ? size_t(n_blk) * size_t(hq) * 2u : 0u};
        run_df2("df2_attn_merge", a, stream, {uint32_t(n_tiles * 32), 1u, 1u}, kHd,
                {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
    }
}

bool df2_test_attn_batch_f16(const float* q, const void* const* krings, const void* const* vrings,
                             const float* kblk, const float* vblk,
                             const int32_t* meta, int meta_stride, int s_off, int ep_off, size_t meta_bytes,
                             const int64_t* const* tags,
                             float* part, float* ao_out, void* xq_out, float* xd_out, void* xh_out,
                             int n_reqs, int ring_slots, int window, int n_heads, int n_kv, int n_blk, int is_causal,
                             void* stream) {
    if (n_reqs < 1 || n_reqs > DFlash2Drafter::kMaxBatchReqs || !krings || !vrings) return false;
    const int gqa = n_heads / n_kv;
    const int q_tiles = gqa / 4;
    const int n_tiles = n_kv * q_tiles;
    const int hq = n_heads * kHd;
    const size_t kv_ring_b = size_t(ring_slots) * size_t(n_kv) * size_t(kHd) * sizeof(uint16_t);
    const size_t part_per_req = size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u;
    {
        Df2AttnBatchArgs a{};
        a.q = q;
        a.kblk = kblk;
        a.vblk = vblk;
        a.meta = meta;
        a.part = part;
        for (int i = 0; i < n_reqs; ++i) {
            a.kring[i] = krings[i];
            a.vring[i] = vrings[i];
            a.tag[i] = tags ? tags[i] : nullptr;
        }
        a.ring_slots = ring_slots;
        a.window = window;
        a.n_heads = n_heads;
        a.n_kv = n_kv;
        a.q_tiles = q_tiles;
        a.n_blk = n_blk;
        a.is_causal = is_causal;
        a.n_spec = 0;
        a.n_reqs = n_reqs;
        a.meta_stride = meta_stride;
        a.s_off = s_off;
        a.ep_off = ep_off;

        const void* ptrs[32]{};
        gpu::metal::Access modes[32]{};
        size_t sizes[32]{};
        size_t nres = 0;
        auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
            if (!p) return;
            ptrs[nres] = p;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.q, gpu::metal::Access::R, size_t(n_reqs * n_blk) * size_t(hq) * 4u);
        add_res(a.kblk, gpu::metal::Access::R, size_t(n_reqs * n_blk) * size_t(n_kv) * size_t(kHd) * 4u);
        add_res(a.vblk, gpu::metal::Access::R, size_t(n_reqs * n_blk) * size_t(n_kv) * size_t(kHd) * 4u);
        add_res(a.meta, gpu::metal::Access::R, meta_bytes);
        add_res(a.part, gpu::metal::Access::W, size_t(n_reqs) * part_per_req * 4u);
        for (int i = 0; i < n_reqs; ++i) {
            add_res(a.kring[i], gpu::metal::Access::R, kv_ring_b);
            add_res(a.vring[i], gpu::metal::Access::R, kv_ring_b);
            add_res(a.tag[i], gpu::metal::Access::R, size_t(ring_slots) * 8u);
        }
        run_df2_attn_batch("df2_attn_part_batch_f16", a, stream,
                           {uint32_t(n_reqs * n_tiles), uint32_t(kMaxAttnChunks), 1u}, 256u,
                           {ptrs, nres, true, nullptr, modes, sizes});
    }
    {
        Df2Args a;
        a.p[0] = part;
        a.p[1] = meta;
        a.p[2] = ao_out;
        a.p[3] = xq_out;
        a.p[4] = xd_out;
        a.p[5] = xh_out;
        a.n[0] = window;
        a.n[1] = n_heads;
        a.n[2] = n_kv;
        a.n[3] = q_tiles;
        a.n[4] = n_blk;
        a.n[5] = meta_stride;
        a.n[6] = s_off;
        a.n[7] = n_reqs;

        const void* ptrs[6]{};
        gpu::metal::Access modes[6]{};
        size_t sizes[6]{};
        size_t nres = 0;
        auto add_res = [&](const void* p, gpu::metal::Access m, size_t sz) {
            if (!p) return;
            ptrs[nres] = p;
            modes[nres] = m;
            sizes[nres] = sz;
            ++nres;
        };
        add_res(a.p[0], gpu::metal::Access::R, size_t(n_reqs) * part_per_req * 4u);
        add_res(a.p[1], gpu::metal::Access::R, meta_bytes);
        add_res(a.p[2], gpu::metal::Access::W, ao_out ? size_t(n_reqs * n_blk) * size_t(hq) * 4u : 0u);
        add_res(a.p[3], gpu::metal::Access::W, xq_out ? size_t(n_reqs * n_blk) * size_t(hq) : 0u);
        add_res(a.p[4], gpu::metal::Access::W, xd_out ? size_t(n_reqs * n_blk) * size_t(hq >> 5) * 4u : 0u);
        add_res(a.p[5], gpu::metal::Access::W, xh_out ? size_t(n_reqs * n_blk) * size_t(hq) * 2u : 0u);
        run_df2("df2_attn_merge_batch_f16", a, stream,
                {uint32_t(n_tiles * n_blk * 4), uint32_t(n_reqs), 1u}, kHd,
                {ptrs, nres, true, nullptr, modes, sizes});
    }
    return true;
}

const std::string& df2_ctx_mpp_source() {
    return df2_ctx_mpp_source_impl();
}

bool df2_ctx_mpp_enabled() noexcept {
    return df2_ctx_mpp_enabled_impl();
}

void df2_ctx_mpp_set_override(int v) noexcept {
    g_override_df2_ctx_mpp.store(v, std::memory_order_relaxed);
}

int df2_ctx_mpp_pick_ksg(int n_in, const int* n_outs, int n_mats, int ncols) noexcept {
    if (!n_outs || n_mats < 1 || n_mats > 3 || n_in < 64 || (n_in & 31) != 0 || ncols <= 0) return 0;
    uint32_t total_tiles = 0u;
    for (int j = 0; j < n_mats; ++j) {
        if (n_outs[j] <= 0) return 0;
        total_tiles += uint32_t((n_outs[j] + 31) / 32);
    }
    return select_df2_ctx_mpp_ksg(n_in, total_tiles, ncols);
}

bool df2_ctx_mpp_gemm_q8(const void* const* w_q, const void* const* w_d,
                         const void* x_q, const void* x_d,
                         float* const* ys, const int* n_outs, int n_mats,
                         int n_in, int ncols, int k_sg_override, void* stream) {
    return dispatch_df2_ctx_mpp_q8(w_q, w_d, x_q, x_d, ys, n_outs, n_mats, n_in, ncols,
                                   k_sg_override, stream);
}

bool df2_is_apple10() noexcept {
    return hw_topo().is_apple10;
}

const std::string& df2_a10_source() {
    return df2_a10_source_impl();
}

const std::string& df2_a10_v2_source() {
    return df2_a10_v2_source_impl();
}

bool df2_a10_enabled() noexcept {
    return df2_a10_enabled_impl();
}

void df2_a10_set_override(int v) noexcept {
    g_override_df2_a10.store(v, std::memory_order_relaxed);
}

bool df2_splitk_enabled() noexcept {
    return df2_a10_enabled_impl() && df2_splitk_flag_on();
}

void df2_splitk_set_override(int v) noexcept {
    g_override_df2_splitk.store(v, std::memory_order_relaxed);
}

int df2_q8_v2_mode() noexcept {
    return df2_q8_v2_mode_impl();
}

int df2_q8_v2_flag_val() noexcept {
    return df2_q8_v2_flag_val_impl();
}

void df2_q8_v2_set_override(int v) noexcept {
    g_override_df2_q8_v2.store(v, std::memory_order_relaxed);
}

bool df2_conv_vec_enabled() noexcept {
    return df2_conv_vec_enabled_impl();
}

void df2_conv_vec_set_override(int v) noexcept {
    g_override_df2_conv_vec.store(v, std::memory_order_relaxed);
}

bool df2_kv_fp16_enabled() noexcept {
    return df2_kv_fp16_enabled_impl();
}

void df2_kv_fp16_set_override(int v) noexcept {
    g_override_df2_kv_fp16.store(v, std::memory_order_relaxed);
}

size_t df2_a10_scratch_allocated_bytes() noexcept {
    return df2_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool df2_a10_tile_arrive_all_zero() noexcept {
    try {
        return df2_a10_scratch().tile_arrive_all_zero();
    } catch (...) {
        return false;
    }
}

bool df2_a10_compile_all_pipelines() noexcept {
    return df2_a10_pipelines_ready();
}

bool df2_a10_v2_compile_all_pipelines() noexcept {
    return df2_a10_v2_pipelines_ready();
}

const char* df2_a10_pick_label(int n_in, int total_rows) noexcept {
    const uint32_t tiles16 = uint32_t((total_rows + 15) / 16);
    const Df2A10Cfg c = select_df2_a10_cfg(n_in, total_rows, tiles16);
    if (c.sk > 1) {
        if (c.k_sg == 8 && c.sk == 4) return "16_k8_s4";
        if (c.k_sg == 4 && c.sk == 4) return "16_k4_s4";
        if (c.k_sg == 2 && c.sk == 4) return "16_k2_s4";
        if (c.k_sg == 8 && c.sk == 2) return "16_k8_s2";
        if (c.k_sg == 4 && c.sk == 2) return "16_k4_s2";
        if (c.k_sg == 2 && c.sk == 2) return "16_k2_s2";
        return "16_sk";
    }
    if (c.tn == 32 && c.k_sg == 4) return "32_k4";
    if (c.tn == 16 && c.k_sg == 8) return "16_k8";
    if (c.tn == 16 && c.k_sg == 4) return "16_k4";
    return "16_k2";
}

const char* df2_a10_v2_pick_label(int mode, int n_in, int total_rows, int ncols) noexcept {
    const uint32_t tiles16 = (total_rows > 0) ? uint32_t((total_rows + 15) / 16) : 0u;
    const Df2A10V2Plan plan = df2_a10_q8_v2_select(mode, n_in, total_rows, tiles16, ncols);
    if (plan.kind == Df2A10V2Plan::kCoopPad) {
        return (ncols > 16) ? "pad_16_k8_s2_gz2" : "pad_16_k8_s2";
    }
    if (plan.kind == Df2A10V2Plan::kCoopPadM32) {
        if (plan.tn == 32 && plan.k_sg == 4) return "pad_m32_32_k4";
        return "pad_m32_16_k8_s2";
    }
    return "none";
}

bool df2_a10_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                     float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                     void* stream) {
    return dispatch_df2_a10_q8(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols, stream);
}

bool df2_a10_gemm_q8_cfg_sk(const void* const* w_q, const void* const* w_d, const void* x_h,
                            float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                            int tn, int k_sg, int sk, void* stream) {
    return dispatch_df2_a10_q8_cfg(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols, tn, k_sg, sk, stream);
}

bool df2_a10_v2_gemm_q8(const void* const* w_q, const void* const* w_d, const void* x_h,
                        float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                        int mode, void* stream) {
    if (!df2_a10_enabled_impl() || mode != 1) return false;
    if (!df2_a10_v2_pipelines_ready()) return false;
    return dispatch_df2_a10_q8_v2(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols, mode, stream);
}

bool df2_a10_v2_gemm_q8_explicit(const void* const* w_q, const void* const* w_d, const void* x_h,
                                 float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                                 int kind, int tn, int k_sg, int sk, void* stream) {
    return dispatch_df2_a10_q8_v2_kernel(w_q, w_d, x_h, ys, n_outs, n_mats, n_in, ncols,
                                         kind, tn, k_sg, sk, stream);
}

void df2_f32_to_half_raw(const float* src, void* dst_h, int64_t total, void* stream) {
    if (!src || !dst_h || total <= 0) return;
    const bool vec4 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst_h) & 7u) == 0u) &&
                      ((total & 3) == 0);
    Df2Args a;
    a.p[0] = src;
    a.p[1] = dst_h;
    a.i64[0] = total;
    a.n[0] = vec4 ? 1 : 0;
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {size_t(total) * 4u, size_t(total) * 2u};
    const int64_t items = vec4 ? (total >> 2) : total;
    run_df2("df2_f32_to_half", a, stream, {grid_div(items, 256u), 1, 1}, 256,
            {a.p, 2, true, nullptr, modes, sizes});
}

void df2_rms_quant_raw(const float* h, const float* gamma, float* xn_out, void* xq_out, float* xd_out,
                       void* xh_out, int N, float eps, int ncols, void* stream) {
    if (!h || !gamma || N <= 0 || ncols <= 0) return;
    Df2Args a;
    a.p[0] = h;
    a.p[1] = gamma;
    a.p[2] = xn_out;
    a.p[3] = xq_out;
    a.p[4] = xd_out;
    a.p[5] = xh_out;
    a.n[0] = N;
    a.f[0] = eps;
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[6] = {size_t(ncols) * size_t(N) * 4u, size_t(N) * 4u,
                             xn_out ? size_t(ncols) * size_t(N) * 4u : 0u,
                             xq_out ? size_t(ncols) * size_t(N) : 0u,
                             xd_out ? size_t(ncols) * size_t(N >> 5) * 4u : 0u,
                             xh_out ? size_t(ncols) * size_t(N) * 2u : 0u};
    run_df2("df2_rms_quant", a, stream, {uint32_t(ncols), 1, 1}, 256,
            {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
}

void df2_conv_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                        float* xc_out, void* xq_out, float* xd_out, void* xh_out,
                        int H, int group, int B, int blk_len, void* stream) {
    if (!xin || !dyn_in || !base || H <= 0 || B <= 0) return;
    Df2Args a;
    a.p[0] = xin;
    a.p[1] = dyn_in;
    a.p[2] = base;
    a.p[3] = xc_out;
    a.p[4] = xq_out;
    a.p[5] = xd_out;
    a.p[6] = xh_out;
    a.n[0] = H;
    a.n[1] = group;
    a.n[2] = dyn_stride;
    a.n[3] = blk_len;
    const gpu::metal::Access modes[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
    const size_t sizes[7] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                             2u * size_t(H) * 4u,
                             xc_out ? size_t(B) * size_t(H) * 4u : 0u,
                             xq_out ? size_t(B) * size_t(H) : 0u,
                             xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u,
                             xh_out ? size_t(B) * size_t(H) * 2u : 0u};
    run_df2("df2_conv_quant", a, stream, {grid_div(H >> 5, 8), uint32_t(B), 1}, 256,
            {a.p, xh_out ? 7u : 6u, true, nullptr, modes, sizes});
}

void df2_conv_rms_quant_raw(const float* xin, const float* dyn_in, int dyn_stride, const float* base,
                            float* h_rw, const float* gamma, float* xn_out, int H, int group, float eps,
                            void* xq_out, float* xd_out, void* xh_out, int B, int blk_len, bool use_vec,
                            void* stream) {
    if (!xin || !dyn_in || !base || !h_rw || !gamma || H <= 0 || B <= 0) return;
    Df2Args a;
    a.p[0] = xin;
    a.p[1] = dyn_in;
    a.p[2] = base;
    a.p[3] = h_rw;
    a.p[4] = gamma;
    a.p[5] = xn_out;
    a.p[6] = xq_out;
    a.p[7] = xd_out;
    a.p[8] = xh_out;
    a.n[0] = H;
    a.n[1] = group;
    a.n[2] = dyn_stride;
    a.n[3] = blk_len;
    a.f[0] = eps;
    const gpu::metal::Access modes[9] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[9] = {size_t(B) * size_t(H) * 4u, size_t(B) * size_t(dyn_stride) * 4u,
                             2u * size_t(H) * 4u, size_t(B) * size_t(H) * 4u, size_t(H) * 4u,
                             xn_out ? size_t(B) * size_t(H) * 4u : 0u,
                             xq_out ? size_t(B) * size_t(H) : 0u,
                             xd_out ? size_t(B) * size_t(H >> 5) * 4u : 0u,
                             xh_out ? size_t(B) * size_t(H) * 2u : 0u};
    const bool ok_vec = use_vec && df2_conv_rms_vec_eligible(H, group, dyn_stride, xq_out, xd_out,
                                                             xin, base, h_rw, gamma, xn_out, xh_out);
    run_df2(ok_vec ? "df2_conv_rms_quant_vec" : "df2_conv_rms_quant",
            a, stream, {uint32_t(B), 1u, 1u}, 256u,
            {a.p, xh_out ? 9u : 8u, true, nullptr, modes, sizes});
}

void df2_swiglu_quant_raw(const float* gate, const float* up, float* out_f, void* xq_out, float* xd_out,
                          void* xh_out, int I, int B, void* stream) {
    if (!gate || !up || I <= 0 || B <= 0) return;
    Df2Args a;
    a.p[0] = gate;
    a.p[1] = up;
    a.p[2] = out_f;
    a.p[3] = xq_out;
    a.p[4] = xd_out;
    a.p[5] = xh_out;
    a.n[0] = I;
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[6] = {size_t(B) * size_t(I) * 4u, size_t(B) * size_t(I) * 4u,
                             out_f ? size_t(B) * size_t(I) * 4u : 0u,
                             xq_out ? size_t(B) * size_t(I) : 0u,
                             xd_out ? size_t(B) * size_t(I >> 5) * 4u : 0u,
                             xh_out ? size_t(B) * size_t(I) * 2u : 0u};
    run_df2("df2_swiglu_quant", a, stream, {grid_div(I >> 5, 8), uint32_t(B), 1}, 256,
            {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
}

void df2_attn_merge_raw(const float* part, const int32_t* s_dev, float* ao_out, void* xq_out, float* xd_out,
                        void* xh_out, int win, int n_heads, int n_kv, int q_tiles, int B, int n_slots,
                        void* stream) {
    if (!part || !s_dev || n_heads <= 0 || n_kv <= 0 || q_tiles <= 0 || B <= 0 || n_slots <= 0) return;
    const int n_tiles = n_kv * q_tiles;
    const int hq = n_heads * kHd;
    const int M = n_slots * B;
    const size_t part_b = size_t(n_slots) * size_t(kMaxAttnChunks) * size_t(n_tiles) * 32u * 130u * 4u;
    Df2Args a;
    a.p[0] = part;
    a.p[1] = s_dev;
    a.p[2] = ao_out;
    a.p[3] = xq_out;
    a.p[4] = xd_out;
    a.p[5] = xh_out;
    a.n[0] = win;
    a.n[1] = n_heads;
    a.n[2] = n_kv;
    a.n[3] = q_tiles;
    a.n[4] = B;
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[6] = {part_b, size_t(n_slots) * 4u,
                             ao_out ? size_t(M) * size_t(hq) * 4u : 0u,
                             xq_out ? size_t(M) * size_t(hq) : 0u,
                             xd_out ? size_t(M) * size_t(hq >> 5) * 4u : 0u,
                             xh_out ? size_t(M) * size_t(hq) * 2u : 0u};
    run_df2("df2_attn_merge", a, stream, {uint32_t(n_tiles * 32), uint32_t(n_slots), 1}, kHd,
            {a.p, xh_out ? 6u : 5u, true, nullptr, modes, sizes});
}

void df2_baseline_quant_rows(const float* x, int n_in, void* xq, float* xd, int ncols, void* stream) {
    if (!x || !xq || !xd || n_in <= 0 || ncols <= 0) return;
    Df2Args a;
    a.p[0] = x;
    a.p[1] = xq;
    a.p[2] = xd;
    a.n[0] = n_in;
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {size_t(ncols) * size_t(n_in) * 4u, size_t(ncols) * size_t(n_in),
                             size_t(ncols) * size_t(n_in >> 5) * 4u};
    run_df2("df2_quant_rows", a, stream, {grid_div(n_in >> 5, 8), uint32_t(ncols), 1}, 256,
            {a.p, 3, true, nullptr, modes, sizes});
}

void df2_baseline_gemm_q8(const void* const* w_q, const void* const* w_d, const void* xq, const float* xd,
                          float* const* ys, const int* n_outs, int n_mats, int n_in, int ncols,
                          const char* kname, void* stream) {
    if (!w_q || !w_d || !xq || !xd || !ys || !n_outs || !kname || n_mats < 1 || n_mats > 3 || ncols < 1) return;
    Df2Args a;
    gpu::metal::Access modes[11]{};
    size_t sizes[11]{};
    int total_rows = 0;
    const int nb = n_in >> 5;
    for (int i = 0; i < n_mats; ++i) {
        a.p[i * 3 + 0] = w_q[i];
        a.p[i * 3 + 1] = w_d[i];
        a.p[i * 3 + 2] = ys[i];
        modes[i * 3 + 0] = gpu::metal::Access::R;
        modes[i * 3 + 1] = gpu::metal::Access::R;
        modes[i * 3 + 2] = gpu::metal::Access::W;
        sizes[i * 3 + 0] = size_t(n_outs[i]) * size_t(n_in);
        sizes[i * 3 + 1] = size_t(n_outs[i]) * size_t(nb) * 2u;
        sizes[i * 3 + 2] = size_t(ncols) * size_t(n_outs[i]) * 4u;
        a.n[i * 2 + 0] = n_outs[i];
        a.n[i * 2 + 1] = total_rows;
        total_rows += n_outs[i];
    }
    a.n[6] = n_mats;
    a.n[7] = total_rows;
    a.n[8] = n_in;
    a.n[9] = ncols;
    a.p[9] = xq;
    a.p[10] = xd;
    modes[9] = gpu::metal::Access::R;
    modes[10] = gpu::metal::Access::R;
    sizes[9] = size_t(ncols) * size_t(n_in);
    sizes[10] = size_t(ncols) * size_t(nb) * 4u;

    gpu::metal::Grid grid{grid_div(total_rows, 4u), 1u, 1u};
    uint32_t threads = 128u;
    if (std::strcmp(kname, "df2_gemm_q8_ctx_mma") == 0) {
        grid = {grid_div(total_rows, 32u), grid_div(ncols, 64u), 1u};
        threads = 128u;
    } else if (std::strcmp(kname, "df2_gemm_q8_mma64") == 0) {
        grid = {grid_div(total_rows, 64u), 1u, 1u};
        threads = 128u;
    } else if (std::strcmp(kname, "df2_gemm_q8_mma32") == 0) {
        grid = {grid_div(total_rows, 32u), 1u, 1u};
        threads = 128u;
    } else if (std::strcmp(kname, "df2_gemm_q8_2") == 0) {
        grid = {grid_div(total_rows, 2u), 1u, 1u};
        threads = 64u;
    } else if (std::strcmp(kname, "df2_gemm_q8_k4") == 0) {
        grid = {uint32_t(total_rows), 1u, 1u};
        threads = 128u;
    }
    run_df2(kname, a, stream, grid, threads, {a.p, 11u, true, nullptr, modes, sizes});
}

const char* df2_gemm_q8_kernel_name(const MetalHwTopo& topo, uint64_t ram_bytes, int env, bool autotune,
                                    bool optimize, int ncols, int n_in, int total_rows, bool all_mult8,
                                    uint32_t* rows_per_tg_out, uint32_t* threads_out) noexcept {
    auto emit = [&](const char* name, uint32_t rows_per_tg, uint32_t threads) noexcept {
        if (rows_per_tg_out) *rows_per_tg_out = rows_per_tg;
        if (threads_out) *threads_out = threads;
        return name;
    };
    if (!optimize || (n_in & 31) != 0) return emit("df2_gemm_q8", 4u, 128u);
    const bool a9_m4_tier = !topo.is_apple10 && topo.gpu_gen >= 16 && topo.gpu_cores >= 8 &&
                            topo.gpu_cores <= 16 && ram_bytes > 0 && ram_bytes <= (uint64_t(24) << 30);
    const bool df2_mma = (env >= 0) ? (env != 0) : (autotune && (topo.is_apple10 || a9_m4_tier));
    if (df2_mma && ncols >= 4 && ncols <= 8 && n_in >= 256 && (n_in & 255) == 0 && all_mult8) {
        if (topo.is_apple10) {
            // Apple10 keeps mma64 >= 8192 only, avoiding mma32's 32B/row strided cache-line bottleneck.
            if (total_rows >= 8192) return emit("df2_gemm_q8_mma64", 64u, 128u);
        } else {
            // Apple9 M4: mma64 (80.68 GB/s) >= 4096, mma32 (67.17 GB/s) for 512..4095 vs scalar _2 (21.88 GB/s).
            if (total_rows >= 4096) return emit("df2_gemm_q8_mma64", 64u, 128u);
            if (total_rows >= 512) return emit("df2_gemm_q8_mma32", 32u, 128u);
        }
    }
    if (total_rows <= 512 && n_in >= 1024) return emit("df2_gemm_q8_k4", 1u, 128u);
    return emit("df2_gemm_q8_2", 2u, 64u);
}

}  // namespace metal_detail

}  // namespace strata::poly
