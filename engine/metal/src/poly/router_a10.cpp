// metal/src/poly/router_a10.cpp - Apple10 Metal 4 COOP_K4 BF16/F32 Router + Shared-Expert Gate
// and 1-TG 256-thread Fused Top-K Softmax Routing + Descending-m MmvqIdsGroup Builder.
#include "router_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_router_a10";
constexpr const char* kLibNameV3 = "poly_router_a10_v3";
constexpr int kMaxRouterTiles = 32;  // Up to 512 experts (32 * 16)
constexpr int kMaxRouterMTiles = 2;  // Up to 32 rows (2 * 16)
constexpr int kMaxRouterSk = 4;
constexpr size_t kTileArriveStrideU32 = 32ULL;  // 128 B cache-line stride per tile (zero false sharing in v2)
constexpr size_t kPartSkTileBytes = size_t(kMaxRouterTiles) * size_t(kMaxRouterSk) * 256ULL * 4ULL; // 128 KiB / 16-row tile
constexpr size_t kTileArriveTileBytes = size_t(kMaxRouterTiles) * kTileArriveStrideU32 * 4ULL;      // 4 KiB / 16-row tile

std::atomic<int> g_override_router_a10{-1};
std::atomic<int> g_override_bitmap_sort{-1};
std::atomic<int> g_override_route_desc_v3{-1};
std::atomic<int> g_override_router_v2{-1};
std::atomic<int> g_override_router_v3{-1};
std::atomic<int> g_override_router_sk{-1};

bool router_a10_flag_on() noexcept {
    const int ov = g_override_router_a10.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_ROUTER_A10") != 0;
    }();
    return env_on;
}

bool router_a10_bitmap_sort_flag_on() noexcept {
    const int ov = g_override_bitmap_sort.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_ROUTER_A10_BITMAP_SORT") != 0;
    }();
    return env_on;
}

bool router_a10_route_desc_v3_flag_on() noexcept {
    const int ov = g_override_route_desc_v3.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_ROUTE_DESC_V3") == 1;
    }();
    return env_on;
}

bool router_a10_v2_flag_on() noexcept {
    const int ov = g_override_router_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_ROUTER_A10_V2") == 1;
    }();
    return env_on;
}

bool router_a10_v3_flag_on() noexcept {
    const int ov = g_override_router_v3.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_ROUTER_A10_V3") == 1;
    }();
    return env_on;
}

int parse_router_a10_sk_val(long v) noexcept {
    if (v == 1 || v == 2 || v == 4) return int(v);
    return 0;
}

int router_a10_sk_flag_val() noexcept {
    const int ov = g_override_router_sk.load(std::memory_order_relaxed);
    if (ov >= 0) return parse_router_a10_sk_val(long(ov));
    static const int env_sk = [] {
        const char* raw = std::getenv("STRATA_METAL_ROUTER_A10_SK");
        if (!raw || !*raw) return 0;
        char* end = nullptr;
        const long v = std::strtol(raw, &end, 10);
        if (end == raw || (end && *end != '\0')) return 0;
        return parse_router_a10_sk_val(v);
    }();
    return env_sk;
}

struct RouterA10Args {
    const void* w_gate = nullptr;
    const float* w_sh_gate = nullptr;
    const void* x_h = nullptr;
    const float* xn = nullptr;
    float* rl_out = nullptr;
    float* sg_out = nullptr;
    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    int32_t n_embd = 0;
    int32_t n_expert = 0;
    int32_t rows = 0;
    int32_t sk = 1;
};
static_assert(sizeof(RouterA10Args) == 80);

struct RouterA10V3Args {
    const void* w_gate = nullptr;
    const float* w_sh_gate = nullptr;
    const void* x_h = nullptr;
    const float* xn = nullptr;
    float* rl_out = nullptr;
    float* sg_out = nullptr;
    int32_t n_embd = 0;
    int32_t n_expert = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(RouterA10V3Args) == 64);

const char* kRouterA10V3MslSource = R"MSL(
// Clean-room 0-atomic, 0-scratch coalesced SIMT router + parallel per-row sh_gate
// (compiled into separate Metal library "poly_router_a10_v3" with fast_math=true).
#include <metal_stdlib>
using namespace metal;

struct RouterA10V3Args {
    device const void* w_gate;      // BF16 (ushort) or F32 (float) [n_expert, n_embd]
    device const float* w_sh_gate;  // F32 [n_embd], nullable
    device const half* x_h;         // FP16 [rows, n_embd]
    device const float* xn;         // F32 [rows, n_embd], nullable (used for w_sh_gate)
    device float* rl_out;           // F32 [rows, n_expert]
    device float* sg_out;           // F32 [rows], nullable
    int n_embd;
    int n_expert;
    int rows;
    int pad;
};
static_assert(sizeof(RouterA10V3Args) == 64, "RouterA10V3Args size mismatch");

template <bool IS_BF16, int R_MAX, int K_SG, int N_PER_TG>
kernel void poly_a10_router_shgate_v3(constant RouterA10V3Args& a [[buffer(0)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int THREADS = K_SG * 32;
    threadgroup float red[K_SG][N_PER_TG][R_MAX];

    const uint tid = uint(sg) * 32u + uint(lane);
    const int r0 = int(tg.y) * R_MAX;
    const int rm = min(R_MAX, a.rows - r0);
    if (rm <= 0) return;

    const int n_expert_tgs = (a.n_expert + N_PER_TG - 1) / N_PER_TG;

    // Parallel per-row shared-expert gate TGs (1 scalar accumulator -> 0 stack spill, 0-ULP tree sum).
    if (int(tg.x) >= n_expert_tgs) {
        const int local_r = int(tg.x) - n_expert_tgs;
        if (local_r >= rm || a.w_sh_gate == nullptr || a.sg_out == nullptr) return;
        const int row = r0 + local_r;

        const int n4 = a.n_embd >> 2;
        device const float4* w4 = reinterpret_cast<device const float4*>(a.w_sh_gate);
        float acc = 0.0f;
        if (a.xn != nullptr) {
            device const float4* x4 = reinterpret_cast<device const float4*>(a.xn) + ulong(row) * ulong(n4);
            for (int i = int(tid); i < n4; i += THREADS) {
                acc += dot(w4[i], x4[i]);
            }
        } else {
            device const half4* x4h = reinterpret_cast<device const half4*>(a.x_h) + ulong(row) * ulong(n4);
            for (int i = int(tid); i < n4; i += THREADS) {
                acc += dot(w4[i], float4(x4h[i]));
            }
        }

        const float s = simd_sum(acc);
        if (lane == 0u) red[sg][0][0] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            if constexpr (K_SG == 4) {
                a.sg_out[row] = (red[0][0][0] + red[1][0][0]) + (red[2][0][0] + red[3][0][0]);
            } else {
                a.sg_out[row] = red[0][0][0] + red[1][0][0];
            }
        }
        return;
    }

    const int e0 = int(tg.x) * N_PER_TG;
    if (e0 >= a.n_expert) return;

    if constexpr (N_PER_TG == 1) {
        float acc[R_MAX];
#pragma clang loop unroll(full)
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

        if constexpr (IS_BF16) {
            const int n8 = a.n_embd >> 3;
            device const uint4* w16 = reinterpret_cast<device const uint4*>(
                static_cast<device const ushort*>(a.w_gate) + ulong(e0) * ulong(a.n_embd));
            device const uint4* xh16 = reinterpret_cast<device const uint4*>(
                a.x_h + ulong(r0) * ulong(a.n_embd));
            for (int i = int(tid); i < n8; i += THREADS) {
                const uint4 wu = w16[i];
                const float4 w0 = as_type<float4>(
                    uint4(wu.x << 16u, wu.x & 0xFFFF0000u, wu.y << 16u, wu.y & 0xFFFF0000u));
                const float4 w1 = as_type<float4>(
                    uint4(wu.z << 16u, wu.z & 0xFFFF0000u, wu.w << 16u, wu.w & 0xFFFF0000u));
#pragma clang loop unroll(full)
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rm) {
                        const uint4 xu = xh16[ulong(r) * ulong(n8) + ulong(i)];
                        acc[r] += dot(w0, float4(as_type<half4>(xu.xy))) +
                                  dot(w1, float4(as_type<half4>(xu.zw)));
                    }
                }
            }
        } else {
            const int n4 = a.n_embd >> 2;
            device const float4* w4 = reinterpret_cast<device const float4*>(
                static_cast<device const float*>(a.w_gate) + ulong(e0) * ulong(a.n_embd));
            device const half4* xh4 = reinterpret_cast<device const half4*>(
                a.x_h + ulong(r0) * ulong(a.n_embd));
            for (int i = int(tid); i < n4; i += THREADS) {
                const float4 wf = w4[i];
#pragma clang loop unroll(full)
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rm) {
                        acc[r] += dot(wf, float4(xh4[ulong(r) * ulong(n4) + ulong(i)]));
                    }
                }
            }
        }

#pragma clang loop unroll(full)
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rm) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u) red[sg][0][r] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < rm) {
            float sum;
            if constexpr (K_SG == 4) {
                sum = (red[0][0][tid] + red[1][0][tid]) + (red[2][0][tid] + red[3][0][tid]);
            } else {
                sum = red[0][0][tid] + red[1][0][tid];
            }
            a.rl_out[ulong(r0 + int(tid)) * ulong(a.n_expert) + ulong(e0)] = sum;
        }
    } else {
        const int e1 = e0 + 1;
        const bool has_e1 = (e1 < a.n_expert);
        float acc0[R_MAX];
        float acc1[R_MAX];
#pragma clang loop unroll(full)
        for (int r = 0; r < R_MAX; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        if constexpr (IS_BF16) {
            const int n8 = a.n_embd >> 3;
            device const ushort* w_base = static_cast<device const ushort*>(a.w_gate);
            device const uint4* w16_0 = reinterpret_cast<device const uint4*>(w_base + ulong(e0) * ulong(a.n_embd));
            device const uint4* w16_1 = reinterpret_cast<device const uint4*>(
                w_base + ulong(has_e1 ? e1 : e0) * ulong(a.n_embd));
            device const uint4* xh16 = reinterpret_cast<device const uint4*>(
                a.x_h + ulong(r0) * ulong(a.n_embd));
            for (int i = int(tid); i < n8; i += THREADS) {
                const uint4 wu0 = w16_0[i];
                const float4 w0a = as_type<float4>(
                    uint4(wu0.x << 16u, wu0.x & 0xFFFF0000u, wu0.y << 16u, wu0.y & 0xFFFF0000u));
                const float4 w0b = as_type<float4>(
                    uint4(wu0.z << 16u, wu0.z & 0xFFFF0000u, wu0.w << 16u, wu0.w & 0xFFFF0000u));
                float4 w1a = float4(0.0f), w1b = float4(0.0f);
                if (has_e1) {
                    const uint4 wu1 = w16_1[i];
                    w1a = as_type<float4>(
                        uint4(wu1.x << 16u, wu1.x & 0xFFFF0000u, wu1.y << 16u, wu1.y & 0xFFFF0000u));
                    w1b = as_type<float4>(
                        uint4(wu1.z << 16u, wu1.z & 0xFFFF0000u, wu1.w << 16u, wu1.w & 0xFFFF0000u));
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rm) {
                        const uint4 xu = xh16[ulong(r) * ulong(n8) + ulong(i)];
                        const float4 x0 = float4(as_type<half4>(xu.xy));
                        const float4 x1 = float4(as_type<half4>(xu.zw));
                        acc0[r] += dot(w0a, x0) + dot(w0b, x1);
                        if (has_e1) acc1[r] += dot(w1a, x0) + dot(w1b, x1);
                    }
                }
            }
        } else {
            const int n4 = a.n_embd >> 2;
            device const float* w_base = static_cast<device const float*>(a.w_gate);
            device const float4* w4_0 = reinterpret_cast<device const float4*>(w_base + ulong(e0) * ulong(a.n_embd));
            device const float4* w4_1 = reinterpret_cast<device const float4*>(
                w_base + ulong(has_e1 ? e1 : e0) * ulong(a.n_embd));
            device const half4* xh4 = reinterpret_cast<device const half4*>(
                a.x_h + ulong(r0) * ulong(a.n_embd));
            for (int i = int(tid); i < n4; i += THREADS) {
                const float4 wf0 = w4_0[i];
                const float4 wf1 = has_e1 ? w4_1[i] : float4(0.0f);
#pragma clang loop unroll(full)
                for (int r = 0; r < R_MAX; ++r) {
                    if (r < rm) {
                        const float4 xf = float4(xh4[ulong(r) * ulong(n4) + ulong(i)]);
                        acc0[r] += dot(wf0, xf);
                        if (has_e1) acc1[r] += dot(wf1, xf);
                    }
                }
            }
        }

#pragma clang loop unroll(full)
        for (int r = 0; r < R_MAX; ++r) {
            if (r < rm) {
                const float s0 = simd_sum(acc0[r]);
                if (lane == 0u) red[sg][0][r] = s0;
                if (has_e1) {
                    const float s1 = simd_sum(acc1[r]);
                    if (lane == 0u) red[sg][1][r] = s1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < rm) {
            float sum0 = 0.0f;
            if constexpr (K_SG == 4) {
                sum0 = (red[0][0][tid] + red[1][0][tid]) + (red[2][0][tid] + red[3][0][tid]);
            } else {
                sum0 = red[0][0][tid] + red[1][0][tid];
            }
            a.rl_out[ulong(r0 + int(tid)) * ulong(a.n_expert) + ulong(e0)] = sum0;
            if (has_e1) {
                float sum1 = 0.0f;
                if constexpr (K_SG == 4) {
                    sum1 = (red[0][1][tid] + red[1][1][tid]) + (red[2][1][tid] + red[3][1][tid]);
                } else {
                    sum1 = red[0][1][tid] + red[1][1][tid];
                }
                a.rl_out[ulong(r0 + int(tid)) * ulong(a.n_expert) + ulong(e1)] = sum1;
            }
        }
    }
}

#define ROUTER_V3_INST(NAME, BF16, RMAX, KSG, NP) \
    template [[host_name(NAME)]] \
    kernel decltype(poly_a10_router_shgate_v3<BF16, RMAX, KSG, NP>) \
        poly_a10_router_shgate_v3<BF16, RMAX, KSG, NP>;

ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r4",       true,   4, 4, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r8",       true,   8, 4, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r16",      true,  16, 4, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r4",        false,  4, 4, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r8",        false,  8, 4, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r16",       false, 16, 4, 1)

ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r8_k2",    true,   8, 2, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r16_k2",   true,  16, 2, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r8_k2",     false,  8, 2, 1)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r16_k2",    false, 16, 2, 1)

ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r8_n2k4",  true,   8, 4, 2)
ROUTER_V3_INST("poly_a10_router_shgate_v3_bf16_r16_n2k4", true,  16, 4, 2)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r8_n2k4",   false,  8, 4, 2)
ROUTER_V3_INST("poly_a10_router_shgate_v3_f32_r16_n2k4",  false, 16, 4, 2)

#undef ROUTER_V3_INST
)MSL";

struct RouterA10RouteGroupArgs {
    const float* logits = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    void* grp = nullptr;
    int32_t experts = 0;
    int32_t used = 0;
    int32_t rows = 0;
    float in_scale = 1.0f;
    float w_scale = 0.0f;
    int32_t pad = 0;
};
static_assert(sizeof(RouterA10RouteGroupArgs) == 56);

// Lazy, process-lifetime device scratch (128 KiB + 4 KiB for 1x16-row tile under A10_BATCH_R32=0,
// 256 KiB + 8 KiB for 2x16-row tiles under A10_BATCH_R32=1, with 128 B cache-line stride per tile_arrive
// counter; 0 bytes on non-Apple10 or when disabled).
// Never calls free_device() during execution or Metal ICB graph capture; any superseded 1-tile pointers
// stay alive in `retired` until process exit.
struct RouterScratchSnap {
    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
};

struct RouterA10Scratch {
    std::mutex mu;
    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    std::vector<void*> retired;
    std::atomic<uint32_t> ready_m_tiles{0};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~RouterA10Scratch() {
        if (part_sk || tile_arrive || !retired.empty()) {
            gpu::device_synchronize();
            if (part_sk) gpu::free_device(part_sk);
            if (tile_arrive) gpu::free_device(tile_arrive);
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure(uint32_t need_m_tiles = 0u, void* stream = nullptr, RouterScratchSnap* out = nullptr) {
        const uint32_t pref = metal_a10_batch_r32_enabled() ? uint32_t(kMaxRouterMTiles) : 1u;
        const uint32_t target = std::min(uint32_t(kMaxRouterMTiles), std::max(need_m_tiles, pref));
        if (!out && ready_m_tiles.load(std::memory_order_acquire) >= target) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready_m_tiles.load(std::memory_order_relaxed) >= target) {
            if (out) {
                out->part_sk = part_sk;
                out->tile_arrive = tile_arrive;
            }
            return part_sk != nullptr && tile_arrive != nullptr;
        }
        if (failed) return false;
        // Never allocate/reallocate scratch while capturing a Metal ICB graph.
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        const size_t part_b = size_t(target) * kPartSkTileBytes;
        const size_t arrive_b = size_t(target) * kTileArriveTileBytes;
        void* p_part = nullptr;
        void* p_arrive = nullptr;
        if (gpu::malloc_device_raw(&p_part, part_b) != gpu::kSuccess ||
            gpu::malloc_device_raw(&p_arrive, arrive_b) != gpu::kSuccess) {
            // Keep any partial allocation until process exit rather than calling free_device() mid-capture.
            size_t extra = 0;
            if (p_part)   { retired.push_back(p_part);   extra += part_b; }
            if (p_arrive) { retired.push_back(p_arrive); extra += arrive_b; }
            alloc_bytes.fetch_add(extra, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        // Zero-initialize tile_arrive once at creation; last-arriving TG resets each counter back to 0u.
        if (void* hv = gpu::host_view(p_arrive)) {
            std::memset(hv, 0, arrive_b);
        } else if (gpu::memset_device(p_arrive, 0, arrive_b) != gpu::kSuccess) {
            retired.push_back(p_part);
            retired.push_back(p_arrive);
            alloc_bytes.fetch_add(part_b + arrive_b, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        if (part_sk) retired.push_back(part_sk);
        if (tile_arrive) retired.push_back(tile_arrive);
        part_sk = p_part;
        tile_arrive = p_arrive;
        alloc_bytes.fetch_add(part_b + arrive_b, std::memory_order_relaxed);
        ready_m_tiles.store(target, std::memory_order_release);
        if (out) {
            out->part_sk = part_sk;
            out->tile_arrive = tile_arrive;
        }
        return true;
    }
};

RouterA10Scratch& router_a10_scratch() {
    static RouterA10Scratch s;
    return s;
}

bool router_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::router_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_router_shgate_bf16", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool dispatch_route_group_desc(const char* kname, const float* logits, int experts, int used, int rows,
                               float in_scale, float w_scale,
                               int32_t* d_ids, float* d_wts, void* group_buf, void* stream,
                               uint32_t threads = 256u) {
    if (!logits || !d_ids || !d_wts || !group_buf) return false;
    if (experts < 1 || experts > 256 || used < 1 || used > 32 || used > experts) return false;
    if (rows < 1 || rows > 32 || int64_t(rows) * int64_t(used) > 256) return false;

    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(kLibName, metal_detail::router_a10_source().c_str(), kname, err);
    if (!pipe || gpu::metal::max_threads(pipe) < threads) return false;

    RouterA10RouteGroupArgs a{};
    a.logits = logits;
    a.ids = d_ids;
    a.weights = d_wts;
    a.grp = group_buf;
    a.experts = experts;
    a.used = used;
    a.rows = rows;
    a.in_scale = in_scale;
    a.w_scale = w_scale;

    const size_t logits_b = 4ULL * size_t(rows) * size_t(experts);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(used);
    const size_t wts_b = 4ULL * size_t(rows) * size_t(used);
    const size_t grp_b = kernels::kMmvqIdsGroupBytes;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    uint64_t(logits_b + ids_b + wts_b + grp_b), 0ULL});
    }
    const void* ptrs[4] = {logits, d_ids, d_wts, group_buf};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {logits_b, ids_b, wts_b, grp_b};
    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {1u, 1u, 1u}, {threads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, 4u, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& router_a10_source() {
    static const std::string src = read_source(STRATA_POLY_ROUTER_A10_SOURCE);
    return src;
}

const std::string& router_a10_v3_source() {
    static const std::string src(kRouterA10V3MslSource);
    return src;
}

size_t router_a10_scratch_allocated_bytes() noexcept {
    return router_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool router_a10_read_tile_arrive(uint32_t* out, size_t count, size_t stride_u32) noexcept {
    if (!out || count == 0 || stride_u32 == 0) return false;
    auto& sc = router_a10_scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    const uint32_t m_tiles = sc.ready_m_tiles.load(std::memory_order_relaxed);
    const size_t total_u32 = size_t(m_tiles) * size_t(kMaxRouterTiles) * kTileArriveStrideU32;
    if (m_tiles == 0u || !sc.tile_arrive) return false;
    if (count > total_u32 || (count - 1) > (total_u32 - 1) / stride_u32) return false;
    const size_t span_u32 = (count - 1) * stride_u32 + 1;
    if (const auto* hv = static_cast<const uint32_t*>(gpu::host_view(sc.tile_arrive))) {
        if (stride_u32 == 1) {
            std::memcpy(out, hv, count * sizeof(uint32_t));
        } else {
            for (size_t i = 0; i < count; ++i) out[i] = hv[i * stride_u32];
        }
        return true;
    }
    if (stride_u32 == 1) {
        return gpu::memcpy_sync(out, sc.tile_arrive, count * sizeof(uint32_t), gpu::kDeviceToHost) == gpu::kSuccess;
    }
    std::vector<uint32_t> tmp(span_u32, 0u);
    if (gpu::memcpy_sync(tmp.data(), sc.tile_arrive, span_u32 * sizeof(uint32_t), gpu::kDeviceToHost) != gpu::kSuccess) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) out[i] = tmp[i * stride_u32];
    return true;
}

bool router_a10_route_group_desc_raw(const float* logits, int experts, int used, int rows,
                                     float in_scale, float w_scale,
                                     int32_t* d_ids, float* d_wts, void* group_buf, void* stream) {
    return dispatch_route_group_desc("poly_a10_route_group_desc", logits, experts, used, rows,
                                     in_scale, w_scale, d_ids, d_wts, group_buf, stream);
}

bool router_a10_route_group_desc_v2_raw(const float* logits, int experts, int used, int rows,
                                        float in_scale, float w_scale,
                                        int32_t* d_ids, float* d_wts, void* group_buf, void* stream) {
    return dispatch_route_group_desc("poly_a10_route_group_desc_v2", logits, experts, used, rows,
                                     in_scale, w_scale, d_ids, d_wts, group_buf, stream);
}

bool router_a10_route_group_desc_v3_raw(const float* logits, int experts, int used, int rows,
                                        float in_scale, float w_scale,
                                        int32_t* d_ids, float* d_wts, void* group_buf, void* stream,
                                        int force_max_c) {
    if (force_max_c != 0 && force_max_c != 16 && force_max_c != 32) return false;
    const bool fit_r16 = (rows <= 16 && int64_t(rows) * int64_t(used) <= 128);
    const bool use_r16 = (force_max_c == 16) ? fit_r16 : (force_max_c == 0 && fit_r16);
    if (force_max_c == 16 && !fit_r16) return false;
    const char* kname = use_r16 ? "poly_a10_route_group_desc_v3_r16"
                                : "poly_a10_route_group_desc_v3_r32";
    const uint32_t threads = use_r16 ? 512u : 1024u;
    return dispatch_route_group_desc(kname, logits, experts, used, rows,
                                     in_scale, w_scale, d_ids, d_wts, group_buf, stream, threads);
}

bool router_a10_shgate_sk_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                              const void* x_h, const float* xn, float* rl_out, float* sg_out,
                              int n_embd, int n_expert, int rows, int sk, void* stream) {
    if (!metal_router_a10_enabled()) return false;
    if (!w_gate || !x_h || !rl_out) return false;
    if ((w_sh_gate != nullptr) != (sg_out != nullptr)) return false;
    if (rows < 1 || rows > metal_a10_max_decode_rows()) return false;
    if (n_expert < 1 || n_expert > kMaxRouterTiles * 16) return false;
    if (sk != 1 && sk != 2 && sk != 4) return false;
    if (n_embd < 128 * sk || (n_embd % (128 * sk)) != 0) return false;

    const int n_tiles = (n_expert + 15) / 16;
    const uint32_t m_tiles = uint32_t((rows + 15) / 16);
    if (n_tiles > kMaxRouterTiles || m_tiles == 0u || m_tiles > uint32_t(kMaxRouterMTiles)) return false;
    const bool has_sh = (w_sh_gate != nullptr && sg_out != nullptr);

    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    if (sk > 1) {
        auto& sc = router_a10_scratch();
        RouterScratchSnap snap{};
        if (!sc.ensure(m_tiles, stream, &snap) || !snap.part_sk || !snap.tile_arrive) return false;
        part_sk = snap.part_sk;
        tile_arrive = snap.tile_arrive;
    }

    RouterA10Args a{};
    a.w_gate = w_gate;
    a.w_sh_gate = has_sh ? w_sh_gate : nullptr;
    a.x_h = x_h;
    a.xn = has_sh ? xn : nullptr;
    a.rl_out = rl_out;
    a.sg_out = has_sh ? sg_out : nullptr;
    a.part_sk = part_sk;
    a.tile_arrive = tile_arrive;
    a.n_embd = n_embd;
    a.n_expert = n_expert;
    a.rows = rows;
    a.sk = sk;

    const void* ptrs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nres = 0;

    const size_t wg_b = (gate_is_bf16 ? 2ULL : 4ULL) * size_t(n_expert) * size_t(n_embd);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_embd);
    const size_t rl_b = 4ULL * size_t(rows) * size_t(n_expert);
    ptrs[nres] = w_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wg_b;
    ptrs[nres] = x_h;    modes[nres] = gpu::metal::Access::R; sizes[nres++] = xh_b;
    ptrs[nres] = rl_out; modes[nres] = gpu::metal::Access::W; sizes[nres++] = rl_b;

    uint64_t prof_bytes = uint64_t(wg_b + xh_b + rl_b);
    if (has_sh) {
        const size_t wsh_b = 4ULL * size_t(n_embd);
        const size_t sg_b = 4ULL * size_t(rows);
        ptrs[nres] = w_sh_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wsh_b;
        ptrs[nres] = sg_out;    modes[nres] = gpu::metal::Access::W; sizes[nres++] = sg_b;
        prof_bytes += uint64_t(wsh_b + sg_b);
        if (xn != nullptr) {
            const size_t xn_b = 4ULL * size_t(rows) * size_t(n_embd);
            ptrs[nres] = xn; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
            prof_bytes += uint64_t(xn_b);
        }
    }
    if (sk > 1) {
        const size_t part_b = size_t(m_tiles) * size_t(n_tiles) * size_t(sk) * 256ULL * 4ULL;
        const size_t arrive_b = size_t(m_tiles) * size_t(n_tiles) * 4ULL;
        ptrs[nres] = part_sk;     modes[nres] = gpu::metal::Access::RW; sizes[nres++] = part_b;
        ptrs[nres] = tile_arrive; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = arrive_b;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({
            gpu::metal::ProfCat::GemvDecode,
            prof_bytes,
            2ULL * uint64_t(rows) * uint64_t(n_expert + (has_sh ? 1 : 0)) * uint64_t(n_embd)});
    }

    const char* kname = gate_is_bf16 ? "poly_a10_router_shgate_bf16" : "poly_a10_router_shgate_f32";
    dispatch(kLibName, router_a10_source(), kname, a, stream,
             {uint32_t(n_tiles + (has_sh ? 1 : 0)), uint32_t(sk), m_tiles}, 128u,
             {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

bool router_a10_shgate_v2_sk_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                                 const void* x_h, const float* xn, float* rl_out, float* sg_out,
                                 int n_embd, int n_expert, int rows, int sk, void* stream) {
    if (!metal_router_a10_enabled()) return false;
    if (!w_gate || !x_h || !rl_out) return false;
    if ((w_sh_gate != nullptr) != (sg_out != nullptr)) return false;
    if (rows < 1 || rows > metal_a10_max_decode_rows()) return false;
    if (n_expert < 1 || n_expert > kMaxRouterTiles * 16) return false;
    if (sk != 1 && sk != 2 && sk != 4) return false;
    if (n_embd < 128 * sk || (n_embd % (128 * sk)) != 0) return false;

    const int n_tiles = (n_expert + 15) / 16;
    const bool tm32 = (rows > 16);
    const uint32_t m_tiles = tm32 ? 2u : 1u;
    if (n_tiles > kMaxRouterTiles) return false;
    const bool has_sh = (w_sh_gate != nullptr && sg_out != nullptr);
    const bool use_sk = (sk > 1);
    const int k_sg = (!use_sk && (n_embd % 256) == 0) ? 8 : 4;

    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    if (use_sk) {
        auto& sc = router_a10_scratch();
        RouterScratchSnap snap{};
        if (!sc.ensure(m_tiles, stream, &snap) || !snap.part_sk || !snap.tile_arrive) return false;
        part_sk = snap.part_sk;
        tile_arrive = snap.tile_arrive;
    }

    RouterA10Args a{};
    a.w_gate = w_gate;
    a.w_sh_gate = has_sh ? w_sh_gate : nullptr;
    a.x_h = x_h;
    a.xn = has_sh ? xn : nullptr;
    a.rl_out = rl_out;
    a.sg_out = has_sh ? sg_out : nullptr;
    a.part_sk = part_sk;
    a.tile_arrive = tile_arrive;
    a.n_embd = n_embd;
    a.n_expert = n_expert;
    a.rows = rows;
    a.sk = sk;

    const void* ptrs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nres = 0;

    const size_t wg_b = (gate_is_bf16 ? 2ULL : 4ULL) * size_t(n_expert) * size_t(n_embd);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_embd);
    const size_t rl_b = 4ULL * size_t(rows) * size_t(n_expert);
    ptrs[nres] = w_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wg_b;
    ptrs[nres] = x_h;    modes[nres] = gpu::metal::Access::R; sizes[nres++] = xh_b;
    ptrs[nres] = rl_out; modes[nres] = gpu::metal::Access::W; sizes[nres++] = rl_b;

    uint64_t prof_bytes = uint64_t(wg_b + xh_b + rl_b);
    if (has_sh) {
        const size_t wsh_b = 4ULL * size_t(n_embd);
        const size_t sg_b = 4ULL * size_t(rows);
        ptrs[nres] = w_sh_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wsh_b;
        ptrs[nres] = sg_out;    modes[nres] = gpu::metal::Access::W; sizes[nres++] = sg_b;
        prof_bytes += uint64_t(wsh_b + sg_b);
        if (xn != nullptr) {
            const size_t xn_b = 4ULL * size_t(rows) * size_t(n_embd);
            ptrs[nres] = xn; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
            prof_bytes += uint64_t(xn_b);
        }
    }
    if (use_sk) {
        const size_t part_b = size_t(m_tiles) * size_t(n_tiles) * size_t(sk) * 256ULL * 4ULL;
        const size_t arrive_b = size_t(n_tiles) * kTileArriveStrideU32 * 4ULL;
        ptrs[nres] = part_sk;     modes[nres] = gpu::metal::Access::RW; sizes[nres++] = part_b;
        ptrs[nres] = tile_arrive; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = arrive_b;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({
            gpu::metal::ProfCat::GemvDecode,
            prof_bytes,
            2ULL * uint64_t(rows) * uint64_t(n_expert + (has_sh ? 1 : 0)) * uint64_t(n_embd)});
    }

    const char* kname = nullptr;
    if (use_sk) {
        if (gate_is_bf16) {
            kname = tm32 ? "poly_a10_router_shgate_v2_bf16_k4_r32_sk" : "poly_a10_router_shgate_v2_bf16_k4_r16_sk";
        } else {
            kname = tm32 ? "poly_a10_router_shgate_v2_f32_k4_r32_sk" : "poly_a10_router_shgate_v2_f32_k4_r16_sk";
        }
    } else if (k_sg == 8) {
        if (gate_is_bf16) {
            kname = tm32 ? "poly_a10_router_shgate_v2_bf16_k8_r32" : "poly_a10_router_shgate_v2_bf16_k8_r16";
        } else {
            kname = tm32 ? "poly_a10_router_shgate_v2_f32_k8_r32" : "poly_a10_router_shgate_v2_f32_k8_r16";
        }
    } else {
        if (gate_is_bf16) {
            kname = tm32 ? "poly_a10_router_shgate_v2_bf16_k4_r32" : "poly_a10_router_shgate_v2_bf16_k4_r16";
        } else {
            kname = tm32 ? "poly_a10_router_shgate_v2_f32_k4_r32" : "poly_a10_router_shgate_v2_f32_k4_r16";
        }
    }

    const uint32_t sh_tgs = has_sh ? (tm32 ? 2u : 1u) : 0u;
    dispatch(kLibName, router_a10_source(), kname, a, stream,
             {uint32_t(n_tiles) + sh_tgs, uint32_t(sk), 1u}, uint32_t(k_sg * 32),
             {ptrs, nres, true, nullptr, modes, sizes}, /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

bool router_a10_shgate_v3_raw(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                              const void* x_h, const float* xn, float* rl_out, float* sg_out,
                              int n_embd, int n_expert, int rows, void* stream, int variant) {
    if (!w_gate || !x_h || !rl_out) return false;
    if ((w_sh_gate != nullptr) != (sg_out != nullptr)) return false;
    if ((reinterpret_cast<uintptr_t>(w_gate) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_h) & 15u) != 0u)
        return false;
    if (w_sh_gate && (reinterpret_cast<uintptr_t>(w_sh_gate) & 15u) != 0u) return false;
    if (xn && (reinterpret_cast<uintptr_t>(xn) & 15u) != 0u) return false;
    if (rows < 1 || rows > 32) return false;
    if (n_expert < 1 || n_expert > kMaxRouterTiles * 16) return false;
    if (n_embd < 128 || (n_embd % 128) != 0) return false;
    if (variant < 0 || variant > 4) return false;

    const bool has_sh = (w_sh_gate != nullptr && sg_out != nullptr);
    const bool r8 = (rows <= 8);
    int r_tile = 4;
    const char* kname = nullptr;
    if (variant == 0) {
        r_tile = 4;
        kname = gate_is_bf16 ? "poly_a10_router_shgate_v3_bf16_r4"
                             : "poly_a10_router_shgate_v3_f32_r4";
    } else if (variant == 1) {
        r_tile = r8 ? 8 : 16;
        if (gate_is_bf16) {
            kname = r8 ? "poly_a10_router_shgate_v3_bf16_r8_k2" : "poly_a10_router_shgate_v3_bf16_r16_k2";
        } else {
            kname = r8 ? "poly_a10_router_shgate_v3_f32_r8_k2" : "poly_a10_router_shgate_v3_f32_r16_k2";
        }
    } else if (variant == 2) {
        r_tile = r8 ? 8 : 16;
        if (gate_is_bf16) {
            kname = r8 ? "poly_a10_router_shgate_v3_bf16_r8_n2k4" : "poly_a10_router_shgate_v3_bf16_r16_n2k4";
        } else {
            kname = r8 ? "poly_a10_router_shgate_v3_f32_r8_n2k4" : "poly_a10_router_shgate_v3_f32_r16_n2k4";
        }
    } else if (variant == 3) {
        r_tile = 8;
        kname = gate_is_bf16 ? "poly_a10_router_shgate_v3_bf16_r8"
                             : "poly_a10_router_shgate_v3_f32_r8";
    } else {
        r_tile = 16;
        kname = gate_is_bf16 ? "poly_a10_router_shgate_v3_bf16_r16"
                             : "poly_a10_router_shgate_v3_f32_r16";
    }

    const uint32_t m_tiles = uint32_t((rows + r_tile - 1) / r_tile);
    const int n_per_tg = (variant == 2) ? 2 : 1;
    const uint32_t threads = (variant == 1) ? 64u : 128u;
    const uint32_t n_expert_tgs = uint32_t((n_expert + n_per_tg - 1) / n_per_tg);
    const uint32_t sh_tgs = has_sh ? uint32_t(std::min(r_tile, rows)) : 0u;

    RouterA10V3Args a{};
    a.w_gate = w_gate;
    a.w_sh_gate = has_sh ? w_sh_gate : nullptr;
    a.x_h = x_h;
    a.xn = has_sh ? xn : nullptr;
    a.rl_out = rl_out;
    a.sg_out = has_sh ? sg_out : nullptr;
    a.n_embd = n_embd;
    a.n_expert = n_expert;
    a.rows = rows;
    a.pad = 0;

    const void* ptrs[6]{};
    gpu::metal::Access modes[6]{};
    size_t sizes[6]{};
    size_t nres = 0;

    const size_t wg_b = (gate_is_bf16 ? 2ULL : 4ULL) * size_t(n_expert) * size_t(n_embd);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_embd);
    const size_t rl_b = 4ULL * size_t(rows) * size_t(n_expert);
    ptrs[nres] = w_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wg_b;
    ptrs[nres] = x_h;    modes[nres] = gpu::metal::Access::R; sizes[nres++] = xh_b;
    ptrs[nres] = rl_out; modes[nres] = gpu::metal::Access::W; sizes[nres++] = rl_b;

    uint64_t prof_bytes = uint64_t(wg_b + xh_b + rl_b);
    if (has_sh) {
        const size_t wsh_b = 4ULL * size_t(n_embd);
        const size_t sg_b = 4ULL * size_t(rows);
        ptrs[nres] = w_sh_gate; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wsh_b;
        ptrs[nres] = sg_out;    modes[nres] = gpu::metal::Access::W; sizes[nres++] = sg_b;
        prof_bytes += uint64_t(wsh_b + sg_b);
        if (xn != nullptr) {
            const size_t xn_b = 4ULL * size_t(rows) * size_t(n_embd);
            ptrs[nres] = xn; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
            prof_bytes += uint64_t(xn_b);
        }
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({
            gpu::metal::ProfCat::GemvDecode,
            prof_bytes,
            2ULL * uint64_t(rows) * uint64_t(n_expert + (has_sh ? 1 : 0)) * uint64_t(n_embd)});
    }

    dispatch(kLibNameV3, router_a10_v3_source(), kname, a, stream,
             {n_expert_tgs + sh_tgs, m_tiles, 1u}, threads,
             {ptrs, nres, true, nullptr, modes, sizes}, /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

}  // namespace metal_detail

bool metal_router_a10_enabled() noexcept {
    if (!router_a10_flag_on()) return false;
    if (!metal_dense_a10_enabled()) return false;
    return router_a10_ready();
}

void metal_router_a10_set_override(int v) noexcept {
    g_override_router_a10.store(v, std::memory_order_relaxed);
}

bool metal_router_a10_bitmap_sort_enabled() noexcept {
    return metal_router_a10_enabled() && router_a10_bitmap_sort_flag_on();
}

void metal_router_a10_set_bitmap_sort_override(int v) noexcept {
    g_override_bitmap_sort.store(v, std::memory_order_relaxed);
}

bool metal_router_a10_route_desc_v3_enabled() noexcept {
    return metal_router_a10_enabled() && router_a10_route_desc_v3_flag_on();
}

void metal_router_a10_route_desc_v3_set_override(int v) noexcept {
    g_override_route_desc_v3.store(v, std::memory_order_relaxed);
}

bool metal_router_a10_v2_enabled() noexcept {
    return metal_router_a10_enabled() && router_a10_v2_flag_on();
}

void metal_router_a10_set_v2_override(int v) noexcept {
    g_override_router_v2.store(v, std::memory_order_relaxed);
}

bool metal_router_a10_v3_enabled() noexcept {
    return metal_router_a10_enabled() && router_a10_v3_flag_on();
}

void metal_router_a10_v3_set_override(int v) noexcept {
    g_override_router_v3.store(v, std::memory_order_relaxed);
}

int metal_router_a10_sk_setting() noexcept {
    return router_a10_sk_flag_val();
}

void metal_router_a10_set_sk_override(int v) noexcept {
    g_override_router_sk.store(v, std::memory_order_relaxed);
}

void warm_router_a10_pipelines() {
    if (!metal_router_a10_enabled()) return;
    static const bool warmed_route = [] {
        const auto& src = metal_detail::router_a10_source();
        std::string err;
        static constexpr const char* kRouteKernels[] = {
            "poly_a10_route_group_desc",
            "poly_a10_route_group_desc_v2",
        };
        for (const char* k : kRouteKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        return true;
    }();
    (void) warmed_route;

    if (metal_router_a10_route_desc_v3_enabled()) {
        static const bool warmed_route_v3 = [] {
            const auto& src = metal_detail::router_a10_source();
            std::string err;
            static constexpr const char* kRouteV3Kernels[] = {
                "poly_a10_route_group_desc_v3_r16",
                "poly_a10_route_group_desc_v3_r32",
            };
            for (const char* k : kRouteV3Kernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
            return true;
        }();
        (void) warmed_route_v3;
    }

    if (metal_router_a10_v3_enabled()) {
        static const bool warmed_v3 = [] {
            const auto& src = metal_detail::router_a10_v3_source();
            std::string err;
            static constexpr const char* kV3Kernels[] = {
                "poly_a10_router_shgate_v3_bf16_r4",
                "poly_a10_router_shgate_v3_f32_r4",
            };
            for (const char* k : kV3Kernels) {
                strata::poly::metal_detail::pipeline(kLibNameV3, src.c_str(), k, err, /*fast_math=*/true);
            }
            return true;
        }();
        (void) warmed_v3;
        return;
    }

    static const bool warmed_v1 = [] {
        const auto& src = metal_detail::router_a10_source();
        std::string err;
        static constexpr const char* kKernels[] = {
            "poly_a10_router_shgate_bf16",
            "poly_a10_router_shgate_f32",
        };
        for (const char* k : kKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        (void) router_a10_scratch().ensure();
        return true;
    }();
    (void) warmed_v1;
    if (metal_router_a10_v2_enabled()) {
        static const bool warmed_v2 = [] {
            const auto& src = metal_detail::router_a10_source();
            std::string err;
            static constexpr const char* kV2Kernels[] = {
                "poly_a10_router_shgate_v2_bf16_k8_r16",
                "poly_a10_router_shgate_v2_f32_k8_r16",
                "poly_a10_router_shgate_v2_bf16_k8_r32",
                "poly_a10_router_shgate_v2_f32_k8_r32",
                "poly_a10_router_shgate_v2_bf16_k4_r16",
                "poly_a10_router_shgate_v2_f32_k4_r16",
                "poly_a10_router_shgate_v2_bf16_k4_r32",
                "poly_a10_router_shgate_v2_f32_k4_r32",
                "poly_a10_router_shgate_v2_bf16_k4_r16_sk",
                "poly_a10_router_shgate_v2_f32_k4_r16_sk",
                "poly_a10_router_shgate_v2_bf16_k4_r32_sk",
                "poly_a10_router_shgate_v2_f32_k4_r32_sk",
            };
            for (const char* k : kV2Kernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/true);
            }
            return true;
        }();
        (void) warmed_v2;
    }
}

int metal_router_a10_select_sk(int n_embd) noexcept {
    const int sk_cfg = router_a10_sk_flag_val();
    if (router_a10_v2_flag_on()) {
        if (sk_cfg == 0 || sk_cfg == 1) return 1;
        if (sk_cfg == 2) return (n_embd > 0 && (n_embd % 256) == 0) ? 2 : 1;
        if (sk_cfg == 4) {
            if (n_embd > 0 && (n_embd % 512) == 0) return 4;
            if (n_embd > 0 && (n_embd % 256) == 0) return 2;
            return 1;
        }
        return 1;
    }
    if (sk_cfg == 1) return 1;
    if (sk_cfg == 2) return (n_embd > 0 && (n_embd % 256) == 0) ? 2 : 1;
    if (n_embd > 0 && (n_embd % 512) == 0) return 4;
    if (n_embd > 0 && (n_embd % 256) == 0) return 2;
    return 1;
}

bool metal_router_a10_fits(int gate_type, int n_embd, int n_expert, int rows) noexcept {
    if (!metal_router_a10_enabled()) return false;
    if (gate_type != 0 && gate_type != 30) return false;
    if (rows < metal_a10_small_n_moe_min_rows() || rows > metal_a10_max_decode_rows()) return false;
    if (n_expert < 1 || n_expert > kMaxRouterTiles * 16) return false;
    if (n_embd < 128 || (n_embd % 128) != 0) return false;
    return true;
}

bool metal_router_a10_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                             const void* x_h, const float* xn, float* rl_out, float* sg_out,
                             int n_embd, int n_expert, int rows, void* stream) {
    const int gate_type = gate_is_bf16 ? 30 : 0;
    if (!metal_router_a10_fits(gate_type, n_embd, n_expert, rows)) return false;
    if (router_a10_v3_flag_on()) {
        return metal_detail::router_a10_shgate_v3_raw(w_gate, gate_is_bf16, w_sh_gate, x_h, xn,
                                                      rl_out, sg_out, n_embd, n_expert, rows, stream, /*variant=*/0);
    }
    const int sk = metal_router_a10_select_sk(n_embd);
    if (router_a10_v2_flag_on()) {
        return metal_detail::router_a10_shgate_v2_sk_raw(w_gate, gate_is_bf16, w_sh_gate, x_h, xn,
                                                         rl_out, sg_out, n_embd, n_expert, rows, sk, stream);
    }
    return metal_detail::router_a10_shgate_sk_raw(w_gate, gate_is_bf16, w_sh_gate, x_h, xn,
                                                  rl_out, sg_out, n_embd, n_expert, rows, sk, stream);
}

bool metal_router_a10_route_group_fits(int experts, int used, int rows, int gate,
                                       bool norm, bool has_bias, bool has_escale) noexcept {
    if (!metal_router_a10_enabled()) return false;
    if (gate != 0 || !norm || has_bias || has_escale) return false;
    if (experts < 1 || experts > 256) return false;
    if (used < 1 || used > 32 || used > experts) return false;
    if (rows < 1 || rows > 32) return false;
    if (int64_t(rows) * int64_t(used) > 256) return false;
    return true;
}

bool metal_router_a10_route_group_desc(const float* logits, int experts, int used, int rows,
                                       float in_scale, float w_scale,
                                       int32_t* d_ids, float* d_wts, void* group_buf, void* stream) {
    if (!metal_router_a10_route_group_fits(experts, used, rows, /*gate=*/0, /*norm=*/true,
                                           /*has_bias=*/false, /*has_escale=*/false)) {
        return false;
    }
    if (router_a10_route_desc_v3_flag_on()) {
        if (metal_detail::router_a10_route_group_desc_v3_raw(logits, experts, used, rows, in_scale, w_scale,
                                                             d_ids, d_wts, group_buf, stream)) {
            return true;
        }
    }
    if (router_a10_bitmap_sort_flag_on()) {
        return metal_detail::router_a10_route_group_desc_v2_raw(logits, experts, used, rows, in_scale, w_scale,
                                                                d_ids, d_wts, group_buf, stream);
    }
    return metal_detail::router_a10_route_group_desc_raw(logits, experts, used, rows, in_scale, w_scale,
                                                         d_ids, d_wts, group_buf, stream);
}

}  // namespace strata::poly
