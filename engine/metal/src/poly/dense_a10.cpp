// metal/src/poly/dense_a10.cpp - Apple10 Metal 4 Intra-TG + Single-Dispatch Cross-TG Split-K
// COOP_K4 matmul2d<16, TN, 32> Dense GEMM (Q8_0, Q6_K, Q4_K, Q5_K) with FP16 activation
// pass-through, multi-matrix single-dispatch fusion (count = 1..8), and fused SwiGLU->FP16.
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_dense_a10";
constexpr const char* kSimtLibName = "poly_dense_a10_simt";
constexpr const char* kQ6kV2LibName = "poly_dense_a10_q6k_v2";
constexpr size_t kXhMainTileBytes = 16ULL * 8192ULL * 2ULL;                                     // 256 KiB / 16-row tile
constexpr size_t kXhShTileBytes   = 16ULL * 4096ULL * 2ULL;                                     // 128 KiB / 16-row tile
constexpr uint32_t kMaxSkTiles    = 256u;
constexpr uint32_t kMaxMTiles     = 2u;                                                         // up to 2 x 16-row tiles (rows <= 32)
constexpr uint32_t kMaxSk         = 4u;
constexpr size_t kPartSkTileBytes = size_t(kMaxSkTiles) * size_t(kMaxSk) * 16ULL * 16ULL * 4ULL; // 1.0 MiB / 16-row tile
constexpr size_t kArriveTileBytes = size_t(kMaxSkTiles) * sizeof(uint32_t);                      // 1 KiB / 16-row tile
constexpr uint32_t kArriveStrideU32 = 32u;                                                       // 128B cacheline stride when PAD_ARRIVE=1

std::atomic<int> g_override_dense_a10{-1};
std::atomic<int> g_override_splitk_a10{-1};
std::atomic<int> g_override_batch_r32{-1};
std::atomic<int> g_override_tm32{-1};
std::atomic<int> g_override_tm32_large{-1};
std::atomic<int> g_override_q6k_v2{-1};
std::atomic<int> g_override_tn32_hoist{-1};
std::atomic<int> g_override_fast_math{-1};
std::atomic<int> g_override_pad_arrive{-1};
std::atomic<int> g_override_no_sk2{-1};
std::atomic<int> g_override_bf16{-1};
std::atomic<int> g_override_bf16_k8_r16{-1};
std::atomic<int> g_override_bf16_k8_r32{-1};
std::atomic<int> g_override_simt_k8{-1};

bool dense_a10_flag_on() noexcept {
    const int ov = g_override_dense_a10.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10") == 1;
    }();
    return env_on;
}

bool splitk_a10_flag_on_impl() noexcept {
    const int ov = g_override_splitk_a10.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_SPLITK_A10") != 0;
    }();
    return env_on;
}

bool a10_batch_r32_flag_on_impl() noexcept {
    const int ov = g_override_batch_r32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_A10_BATCH_R32") != 0;
    }();
    return env_on;
}

bool dense_a10_tm32_flag_on_impl() noexcept {
    const int ov = g_override_tm32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_TM32") == 1;
    }();
    return env_on;
}

bool dense_a10_tm32_large_flag_on_impl() noexcept {
    const int ov = g_override_tm32_large.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_TM32_LARGE") == 1;
    }();
    return env_on;
}

int parse_q6k_v2_val(long v) noexcept {
    return (v == 1 || v == 2) ? int(v) : 0;
}

int dense_a10_q6k_v2_flag_val_impl() noexcept {
    const int ov = g_override_q6k_v2.load(std::memory_order_relaxed);
    if (ov >= 0) return parse_q6k_v2_val(long(ov));
    static const int env_val = [] {
        const char* raw = std::getenv("STRATA_METAL_DENSE_A10_Q6K_V2");
        char* end = nullptr;
        const long v = (raw && *raw) ? std::strtol(raw, &end, 10) : 0;
        if (!raw || !*raw || end == raw || (end && *end != '\0')) return 0;
        return parse_q6k_v2_val(v);
    }();
    return env_val;
}

bool dense_a10_tn32_hoist_flag_on_impl() noexcept {
    const int ov = g_override_tn32_hoist.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_TN32_HOIST") == 1;
    }();
    return env_on;
}

bool dense_a10_fast_math_flag_on_impl() noexcept {
    const int ov = g_override_fast_math.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_FAST_MATH") == 1;
    }();
    return env_on;
}

bool dense_a10_pad_arrive_flag_on_impl() noexcept {
    const int ov = g_override_pad_arrive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_PAD_ARRIVE") == 1;
    }();
    return env_on;
}

int parse_no_sk2_val(long v) noexcept {
    return (v == 1 || v == 2) ? int(v) : 0;
}

int parse_no_sk2_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    if (std::strcmp(raw, "m17") == 0 || std::strcmp(raw, "M17") == 0) return 2;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return 0;
    return parse_no_sk2_val(v);
}

int dense_a10_no_sk2_flag_val_impl() noexcept {
    const int ov = g_override_no_sk2.load(std::memory_order_relaxed);
    if (ov >= 0) return parse_no_sk2_val(long(ov));
    static const int env_val = [] {
        return parse_no_sk2_env(std::getenv("STRATA_METAL_DENSE_A10_NO_SK2"));
    }();
    return env_val;
}

bool dense_a10_bf16_flag_on_impl() noexcept {
    const int ov = g_override_bf16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_BF16") == 1;
    }();
    return env_on;
}

bool dense_a10_bf16_k8_r16_flag_on_impl() noexcept {
    const int ov = g_override_bf16_k8_r16.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_BF16_K8_R16") == 1;
    }();
    return env_on;
}

bool dense_a10_bf16_k8_r32_flag_on_impl() noexcept {
    const int ov = g_override_bf16_k8_r32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_BF16_K8_R32") == 1;
    }();
    return env_on;
}

bool dense_a10_simt_k8_flag_on_impl() noexcept {
    const int ov = g_override_simt_k8.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_SIMT_K8") == 1;
    }();
    return env_on;
}

std::atomic<int> g_override_a10_small_n{-1};

int parse_a10_small_n_val(long v) noexcept {
    if (v <= 0) return 0;
    if (v >= 3) return 3;
    return int(v);
}

int parse_a10_small_n_env(const char* raw) noexcept {
    if (!raw || !*raw) return 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return 0;
    return parse_a10_small_n_val(v);
}

int a10_small_n_flag_val_impl() noexcept {
    const int ov = g_override_a10_small_n.load(std::memory_order_relaxed);
    if (ov >= 0) return parse_a10_small_n_val(long(ov));
    static const int env_val = [] {
        return parse_a10_small_n_env(std::getenv("STRATA_METAL_A10_SMALL_N"));
    }();
    return env_val;
}

std::atomic<int> g_override_step_parallel_wave{-1};
std::atomic<int> g_override_widem_verify{-1};

bool step_parallel_wave_flag_on_impl() noexcept {
    const int ov = g_override_step_parallel_wave.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_STEP_PARALLEL_WAVE") == 1;
    }();
    return env_on;
}

bool widem_verify_flag_on_impl() noexcept {
    const int ov = g_override_widem_verify.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_WIDEM_VERIFY") == 1;
    }();
    return env_on;
}

constexpr const char* kSimtK8Kernels[] = {
    "poly_a10_dense_simt_k8_k1_r1",
    "poly_a10_dense_simt_k8_k1_r2",
    "poly_a10_dense_simt_k8_k1_r3",
    "poly_a10_dense_simt_k8_k1_r4",
    "poly_a10_dense_simt_k8_k1_r5",
    "poly_a10_dense_simt_k8_k1_r6",
    "poly_a10_dense_simt_k8_k1_r7",
    "poly_a10_dense_simt_k8_k1_r8",
    "poly_a10_dense_simt_k8_k4_r1",
    "poly_a10_dense_simt_k8_k4_r2",
    "poly_a10_dense_simt_k8_k4_r3",
    "poly_a10_dense_simt_k8_k4_r4",
    "poly_a10_dense_simt_k8_k4_r5",
    "poly_a10_dense_simt_k8_k4_r6",
    "poly_a10_dense_simt_k8_k4_r7",
    "poly_a10_dense_simt_k8_k4_r8",
};

bool valid_simt_k8_cfg(int nr_out, int k_sg, int r_cap) noexcept {
    return nr_out == 1 && (k_sg == 1 || k_sg == 4) && r_cap >= 1 && r_cap <= 8;
}

void pick_default_simt_k8_cfg(int ni, int64_t total_no, int rows,
                              int& nr_out, int& k_sg, int& r_cap) noexcept {
    nr_out = 1;
    r_cap = rows;
    k_sg = (total_no <= 2048 && ni >= 2048) ? 4 : 1;
}

bool dense_a10_simt_k8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_simt_source();
            for (const char* k : kSimtK8Kernels) {
                auto* pipe = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), k, err, /*fast_math=*/true);
                if (!pipe || gpu::metal::max_threads(pipe) < 128u) {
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

bool dense_a10_util_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_simt_source();
            auto* p0 = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), "poly_a10_f32_to_half", err, /*fast_math=*/false);
            auto* p1 = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), "poly_a10_swiglu_to_half", err, /*fast_math=*/false);
            return p0 != nullptr && p1 != nullptr &&
                   gpu::metal::max_threads(p0) >= 256u &&
                   gpu::metal::max_threads(p1) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const char* dense_a10_type_tag(int type) noexcept {
    switch (type) {
    case 8:  return "q8_0";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 30: return dense_a10_bf16_flag_on_impl() ? "bf16" : nullptr;
    default: return nullptr;
    }
}

int dense_a10_blk_align(int type) noexcept {
    return (type == 8 || type == 30) ? 32 : 256;
}

struct DenseA10ConvArgs {
    const void* p[3]{};
    uint64_t total = 0;
    float clamp_limit = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(DenseA10ConvArgs) == 40);

struct DenseA10RepackQ6Args {
    const void* src = nullptr;
    const int32_t* row_idx = nullptr;
    void* dst = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_sb = 0;
    int32_t n_rows = 0;
};
static_assert(sizeof(DenseA10RepackQ6Args) == 40);

struct DenseA10Args {
    const void* x_h = nullptr;
    const void* w[8]{};
    void* y[8]{};
    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    uint64_t row_bytes = 0;
    uint32_t no[8]{};
    uint32_t tile_off[9]{};
    int32_t ni = 0;
    int32_t rows = 0;
    int32_t count = 1;
    int32_t sk = 1;
    uint32_t arrive_stride = 1u;
};
static_assert(sizeof(DenseA10Args) == 248);
static_assert(sizeof(DenseA10Args) <= 512);

// Fixed, non-aliasing, process-lifetime device scratch (1409 KiB for 1x16-row tile under A10_BATCH_R32=0,
// 2818 KiB for 2x16-row tiles under A10_BATCH_R32=1; 0 bytes on non-Apple10 or when disabled).
// Never calls free_device() during execution or Metal ICB graph capture; any superseded pointers
// (e.g. if a unit test toggles override 0->1 after warm-up) stay alive in `retired` until process exit.
struct DenseA10Scratch {
    std::mutex mu;
    std::atomic<void*> xh_main{nullptr};
    std::atomic<void*> xh_sh{nullptr};
    std::atomic<void*> part_sk{nullptr};
    std::atomic<void*> tile_arrive{nullptr};
    std::vector<void*> retired;
    std::atomic<uint32_t> ready_m_tiles{0};
    std::atomic<uint32_t> ready_arrive_stride{0};
    std::atomic<size_t> active_arrive_bytes{0};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~DenseA10Scratch() {
        void* p_main = xh_main.load(std::memory_order_relaxed);
        void* p_sh   = xh_sh.load(std::memory_order_relaxed);
        void* p_part = part_sk.load(std::memory_order_relaxed);
        void* p_arr  = tile_arrive.load(std::memory_order_relaxed);
        const bool any = p_main || p_sh || p_part || p_arr || !retired.empty();
        if (any) {
            gpu::device_synchronize();
            if (p_main) gpu::free_device(p_main);
            if (p_sh) gpu::free_device(p_sh);
            if (p_part) gpu::free_device(p_part);
            if (p_arr) gpu::free_device(p_arr);
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure(uint32_t need_m_tiles = 0u, uint32_t need_arrive_stride = 0u, void* stream = nullptr) {
        const uint32_t pref = a10_batch_r32_flag_on_impl() ? kMaxMTiles : 1u;
        const uint32_t target = std::min(kMaxMTiles, std::max(need_m_tiles, pref));
        const uint32_t pref_stride = dense_a10_pad_arrive_flag_on_impl() ? kArriveStrideU32 : 1u;
        const uint32_t target_stride = std::max(need_arrive_stride, pref_stride);
        if (ready_m_tiles.load(std::memory_order_acquire) >= target &&
            ready_arrive_stride.load(std::memory_order_acquire) >= target_stride) {
            return true;
        }
        std::lock_guard<std::mutex> lk(mu);
        const uint32_t cur_tiles = ready_m_tiles.load(std::memory_order_relaxed);
        const uint32_t cur_stride = ready_arrive_stride.load(std::memory_order_relaxed);
        if (cur_tiles >= target && cur_stride >= target_stride) return true;
        if (failed) return false;
        // Never allocate/reallocate scratch while capturing a Metal ICB graph.
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        const uint32_t new_tiles = std::max(cur_tiles, target);
        const uint32_t new_stride = std::max(cur_stride, target_stride);
        const bool grow_tiles = (cur_tiles < new_tiles);
        const size_t xh_main_b = grow_tiles ? (size_t(new_tiles) * kXhMainTileBytes) : 0ULL;
        const size_t xh_sh_b   = grow_tiles ? (size_t(new_tiles) * kXhShTileBytes)   : 0ULL;
        const size_t part_b    = grow_tiles ? (size_t(new_tiles) * kPartSkTileBytes) : 0ULL;
        const size_t arrive_b  = size_t(new_tiles) * size_t(kMaxSkTiles) * size_t(new_stride) * sizeof(uint32_t);
        void* p_main = nullptr;
        void* p_sh = nullptr;
        void* p_part = nullptr;
        void* p_arr = nullptr;
        bool alloc_ok = true;
        if (grow_tiles) {
            alloc_ok =
                gpu::malloc_device_raw(&p_main, xh_main_b) == gpu::kSuccess &&
                gpu::malloc_device_raw(&p_sh, xh_sh_b) == gpu::kSuccess &&
                gpu::malloc_device_raw(&p_part, part_b) == gpu::kSuccess;
        }
        if (alloc_ok) {
            alloc_ok = (gpu::malloc_device_raw(&p_arr, arrive_b) == gpu::kSuccess);
        }
        bool init_ok = false;
        if (alloc_ok) {
            if (void* hv = gpu::host_view(p_arr)) {
                std::memset(hv, 0, arrive_b);
                init_ok = true;
            } else if (stream != nullptr) {
                init_ok = (gpu::memset_async(p_arr, 0, arrive_b, static_cast<gpu::Stream>(stream)) == gpu::kSuccess);
            } else {
                init_ok = (gpu::memset_device(p_arr, 0, arrive_b) == gpu::kSuccess);
            }
        }
        if (!alloc_ok || !init_ok) {
            // Keep any partial allocation until process exit rather than calling free_device() mid-capture.
            size_t extra = 0;
            if (p_main) { retired.push_back(p_main); extra += xh_main_b; }
            if (p_sh)   { retired.push_back(p_sh);   extra += xh_sh_b; }
            if (p_part) { retired.push_back(p_part); extra += part_b; }
            if (p_arr)  { retired.push_back(p_arr);  extra += arrive_b; }
            alloc_bytes.fetch_add(extra, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        if (grow_tiles) {
            if (void* old = xh_main.load(std::memory_order_relaxed)) retired.push_back(old);
            if (void* old = xh_sh.load(std::memory_order_relaxed)) retired.push_back(old);
            if (void* old = part_sk.load(std::memory_order_relaxed)) retired.push_back(old);
            xh_main.store(p_main, std::memory_order_release);
            xh_sh.store(p_sh, std::memory_order_release);
            part_sk.store(p_part, std::memory_order_release);
        }
        if (void* old = tile_arrive.load(std::memory_order_relaxed)) retired.push_back(old);
        tile_arrive.store(p_arr, std::memory_order_release);
        alloc_bytes.fetch_add(xh_main_b + xh_sh_b + part_b + arrive_b, std::memory_order_relaxed);
        active_arrive_bytes.store(arrive_b, std::memory_order_release);
        ready_arrive_stride.store(new_stride, std::memory_order_release);
        ready_m_tiles.store(new_tiles, std::memory_order_release);
        return true;
    }
};

DenseA10Scratch& dense_a10_scratch() {
    static DenseA10Scratch s;
    return s;
}

// Lightweight standalone FP16 activation scratch for pure-SIMT TileQ8_0_K8 on Apple9+ (M4+)
// when metal_dense_a10_enabled() is false. Allocates only xh_main (512 KiB) + xh_sh (256 KiB),
// never part_sk / tile_arrive, and stays strictly 0 bytes when STRATA_METAL_DENSE_A10_SIMT_K8 is off.
constexpr size_t kSimtXhMainBytes = 512ULL * 1024ULL;
constexpr size_t kSimtXhShBytes   = 256ULL * 1024ULL;

struct DenseSimtXhScratch {
    std::mutex mu;
    std::atomic<void*> xh_main{nullptr};
    std::atomic<void*> xh_sh{nullptr};
    std::vector<void*> retired;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~DenseSimtXhScratch() {
        void* p_main = xh_main.load(std::memory_order_relaxed);
        void* p_sh   = xh_sh.load(std::memory_order_relaxed);
        if (p_main || p_sh || !retired.empty()) {
            gpu::device_synchronize();
            if (p_main) gpu::free_device(p_main);
            if (p_sh) gpu::free_device(p_sh);
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure(void* stream = nullptr) {
        if (ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (ready.load(std::memory_order_relaxed)) return true;
        if (failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p_main = nullptr;
        void* p_sh = nullptr;
        const bool ok =
            gpu::malloc_device_raw(&p_main, kSimtXhMainBytes) == gpu::kSuccess &&
            gpu::malloc_device_raw(&p_sh, kSimtXhShBytes) == gpu::kSuccess;
        if (!ok) {
            size_t extra = 0;
            if (p_main) { retired.push_back(p_main); extra += kSimtXhMainBytes; }
            if (p_sh)   { retired.push_back(p_sh);   extra += kSimtXhShBytes; }
            alloc_bytes.fetch_add(extra, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        xh_main.store(p_main, std::memory_order_release);
        xh_sh.store(p_sh, std::memory_order_release);
        alloc_bytes.fetch_add(kSimtXhMainBytes + kSimtXhShBytes, std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

DenseSimtXhScratch& dense_simt_xh_scratch() {
    static DenseSimtXhScratch s;
    return s;
}

bool dense_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_q8_0_16_k4_d", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool dense_a10_q6k_v2_probe_mode(int mode) noexcept {
    try {
        std::string err;
        const auto& src = metal_detail::dense_a10_source();
        constexpr uint32_t kNeedThreads = 128u;  // NW = 4
        const char* k_raw = (mode == 2) ? "poly_a10_nw4_lopipe_q6_K_d" : "poly_a10_nw4_q6_K_d";
        const char* k_pl  = (mode == 2) ? "poly_a10_nw4_lopipe_planar_q6_K_d" : "poly_a10_nw4_planar_q6_K_d";
        auto* p_raw = strata::poly::metal_detail::pipeline(kQ6kV2LibName, src.c_str(), k_raw, err, /*fast_math=*/true);
        auto* p_pl  = strata::poly::metal_detail::pipeline(kQ6kV2LibName, src.c_str(), k_pl, err, /*fast_math=*/true);
        return p_raw != nullptr && p_pl != nullptr &&
               gpu::metal::max_threads(p_raw) >= kNeedThreads &&
               gpu::metal::max_threads(p_pl) >= kNeedThreads;
    } catch (...) {
        return false;
    }
}

bool dense_a10_q6k_v2_ready(int mode) noexcept {
    if (mode == 1) {
        static const bool ok1 = dense_a10_q6k_v2_probe_mode(1);
        return ok1;
    }
    if (mode == 2) {
        static const bool ok2 = dense_a10_q6k_v2_probe_mode(2);
        return ok2;
    }
    return false;
}

struct DenseA10Cfg {
    int tn = 16;
    int k_sg = 2;
    int sk = 1;
};

DenseA10Cfg select_cfg(int type, int ni, int total_no, uint32_t total_tiles_16, int rows) noexcept {
    if (type == 30) {
        // BF16 always runs sk=1 (never touches part_sk / tile_arrive) so it is safe inside ParallelScope.
        const int k8_max_r = dense_a10_bf16_k8_r32_flag_on_impl()
                                 ? 32
                                 : (dense_a10_bf16_k8_r16_flag_on_impl() ? 16 : 8);
        if (rows <= k8_max_r && total_no <= 1024 && (ni % (32 * 8)) == 0) {
            return {16, 8, 1};
        }
        if (total_no >= 4096) {
            return {32, 4, 1};
        }
        return {16, 4, 1};
    }
    if (type == 8) {
        if (rows >= 17 && rows <= 32 && dense_a10_tm32_large_flag_on_impl() &&
            total_no >= 8192 && ni >= 1024 && (ni % (32 * 4)) == 0) {
            return {32, 4, 1};
        }
        if (total_no >= 10240 && ni >= 1024 && (ni % (32 * 4)) == 0) {
            return {32, 4, 1};
        }
        if (total_no >= 4096 && (ni % (32 * 4)) == 0) {
            return {16, 4, 1};
        }
        if (splitk_a10_flag_on_impl() && total_tiles_16 <= kMaxSkTiles) {
            if (total_no <= 512 && ni >= 4096 && 4u <= kMaxSk && (ni % (32 * 8 * 4)) == 0) {
                return {16, 8, 4};
            }
            if (total_no <= 2048 && ni >= 2048 && 2u <= kMaxSk && (ni % (32 * 8 * 2)) == 0) {
                const int no_sk2 = dense_a10_no_sk2_flag_val_impl();
                if (no_sk2 == 1 || (no_sk2 == 2 && rows >= 17)) return {16, 8, 1};
                return {16, 8, 2};
            }
        }
        if (total_no <= 2048 && ni >= 512 && (ni % (32 * 8)) == 0) {
            return {16, 8, 1};
        }
        if ((ni % (32 * 4)) == 0 && ni >= 1024) {
            return {16, 4, 1};
        }
        return {16, 2, 1};
    }
    // Q6_K, Q4_K, Q5_K
    if (total_no >= 65536) {
        if (type == 14 && rows >= 17 && rows <= 32 && dense_a10_tm32_flag_on_impl() && (ni % (256 * 4)) == 0) {
            return {16, 4, 1};
        }
        return {16, 2, 1};
    }
    if ((ni % (256 * 4)) == 0) {
        return {16, 4, 1};
    }
    return {16, 2, 1};
}

bool valid_instantiation(int type, int tn, int k_sg, bool single_sk) noexcept {
    if (type == 8) {
        if (!single_sk) {
            return (tn == 32 && k_sg == 4) || (tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8));
        }
        return tn == 16 && (k_sg == 2 || k_sg == 4 || k_sg == 8);
    }
    if (type == 12 || type == 13 || type == 14) {
        return !single_sk && tn == 16 && (k_sg == 2 || k_sg == 4);
    }
    if (type == 30) {
        return !single_sk && ((tn == 16 && (k_sg == 4 || k_sg == 8)) || (tn == 32 && k_sg == 4));
    }
    return false;
}

bool dispatch_many_cfg(int type, const void* const* ws, const void* x_h, float* const* ys,
                       const int* n_outs, int count, int ni, int rows, DenseA10Cfg cfg, void* stream,
                       bool planar_q6k = false, bool explicit_cfg = false) {
    const char* tag = planar_q6k ? "planar_q6_K" : dense_a10_type_tag(type);
    const int max_rows = metal_a10_max_decode_rows();
    if (!tag || !ws || !x_h || !ys || !n_outs || count < 1 || count > 8 || rows < 1 || rows > max_rows || ni <= 0) {
        return false;
    }
    bool all_k8 = false;
    if (type == 8 && metal_planar_pack_registry_active()) {
        int n_k8 = 0;
        for (int j = 0; j < count; ++j) {
            if (!ws[j]) return false;
            const auto fmt = metal_planar_pack_query(ws[j]);
            if (fmt == PlanarPackFormat::Q8_0_K8) {
                ++n_k8;
            } else if (fmt != PlanarPackFormat::None) {
                return false;
            }
        }
        if (n_k8 > 0 && n_k8 < count) return false;
        if (n_k8 == count) {
            all_k8 = true;
            if (ni < 256 || (ni % 256) != 0) return false;
            for (int j = 0; j < count; ++j) {
                if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
            }
            if (!explicit_cfg && rows >= 1 && rows <= 8 && metal_dense_a10_simt_k8_enabled() &&
                (reinterpret_cast<uintptr_t>(x_h) & 7ULL) == 0ULL) {
                int64_t total_no = 0;
                for (int j = 0; j < count; ++j) {
                    if (!ys[j] || n_outs[j] <= 0) return false;
                    total_no += int64_t(n_outs[j]);
                }
                int nr_out = 1, k_sg = 4, r_cap = 8;
                pick_default_simt_k8_cfg(ni, total_no, rows, nr_out, k_sg, r_cap);
                return metal_detail::dense_a10_simt_k8_raw(
                    ws, x_h, ys, n_outs, count, ni, rows, nr_out, k_sg, r_cap, stream);
            }
            tag = "q8_0_k8";
        }
    }
    if (type == 30 && (!metal_dense_a10_bf16_enabled() || cfg.sk != 1 || ni < 128 || (ni % 128) != 0)) {
        return false;
    }
    if (planar_q6k && (type != 14 || count != 1 || ni < 2048 || (ni % 2048) != 0 || cfg.sk != 1)) {
        return false;
    }
    const int blk_align = dense_a10_blk_align(type);
    if (cfg.sk < 1 || cfg.sk > int(kMaxSk)) return false;
    if (!valid_instantiation(type, cfg.tn, cfg.k_sg, cfg.sk > 1)) return false;
    if ((ni % (blk_align * cfg.k_sg * cfg.sk)) != 0) return false;

    const uint64_t row_bytes = (type == 30) ? (uint64_t(ni) * 2ULL) : quant::row_bytes(type, ni);
    if (row_bytes == 0ULL) return false;
    DenseA10Args a{};
    a.x_h = x_h;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.rows = rows;
    a.count = count;
    a.sk = cfg.sk;
    a.tile_off[0] = 0u;

    const void* ptrs[19]{};
    gpu::metal::Access modes[19]{};
    size_t sizes[19]{};
    size_t nres = 0;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = x_bytes;

    uint64_t total_w_bytes = 0;
    uint64_t total_y_bytes = 0;
    uint64_t total_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] <= 0) return false;
        if (type == 30 && (reinterpret_cast<uintptr_t>(ws[j]) & 7u) != 0u) return false;
        a.w[j] = ws[j];
        a.y[j] = static_cast<void*>(ys[j]);
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + cfg.tn - 1) / cfg.tn);

        const size_t w_b = size_t(row_bytes) * size_t(n_outs[j]);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        total_w_bytes += w_b;
        total_no += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[count];
    if (total_tiles == 0u) return false;

    for (int j = 0; j < count; ++j) {
        const size_t y_b = size_t(rows) * size_t(n_outs[j]) * 4ULL;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_y_bytes += y_b;
    }

    const bool use_tm32 =
        (type != 30) && (rows >= 17 && rows <= 32) &&
        (dense_a10_tm32_flag_on_impl() ||
         (dense_a10_tm32_large_flag_on_impl() && type == 8 && cfg.tn == 32 && cfg.k_sg == 4 && cfg.sk == 1));
    const uint32_t m_tiles = uint32_t((rows + 15) / 16);
    if (m_tiles == 0u || m_tiles > kMaxMTiles) return false;

    const uint32_t arrive_stride = dense_a10_pad_arrive_flag_on_impl() ? kArriveStrideU32 : 1u;
    a.arrive_stride = arrive_stride;
    if (cfg.sk > 1) {
        if (total_tiles > kMaxSkTiles) return false;
        auto& sc = dense_a10_scratch();
        if (!sc.ensure(m_tiles, arrive_stride, stream)) return false;
        void* const part_sk_ptr = sc.part_sk.load(std::memory_order_acquire);
        void* const tile_arrive_ptr = sc.tile_arrive.load(std::memory_order_acquire);
        if (!part_sk_ptr || !tile_arrive_ptr) return false;
        a.part_sk = part_sk_ptr;
        a.tile_arrive = tile_arrive_ptr;
        ptrs[nres] = part_sk_ptr;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = size_t(m_tiles) * kPartSkTileBytes;
        ptrs[nres] = tile_arrive_ptr;
        modes[nres] = gpu::metal::Access::RW;
        sizes[nres++] = size_t(m_tiles) * size_t(kMaxSkTiles) * size_t(arrive_stride) * sizeof(uint32_t);
    }

    const uint32_t grid_z = use_tm32 ? 1u : m_tiles;
    const uint32_t threads = uint32_t(cfg.k_sg * 32);
    const bool use_hoist =
        (!planar_q6k && !all_k8 && type == 8 && cfg.tn == 32 && cfg.k_sg == 4 && cfg.sk == 1 &&
         dense_a10_tn32_hoist_flag_on_impl());
    // BF16 relies on IEEE clamp/select for ±Inf and NaN preservation; keep fast_math=false for type=30.
    const bool fast_math = (type == 30) ? false : dense_a10_fast_math_flag_on_impl();
    char kname[96];
    std::snprintf(kname, sizeof kname,
                  use_tm32 ? "poly_a10_ksg_coop_tm32_%s_%d_k%d_%s%s"
                           : "poly_a10_ksg_coop_%s_%d_k%d_%s%s",
                  tag, cfg.tn, cfg.k_sg, (cfg.sk > 1) ? "sk" : "d",
                  use_hoist ? "_hoist" : "");
    std::string err;
    auto* pipe = strata::poly::metal_detail::pipeline(kLibName, metal_detail::dense_a10_source().c_str(), kname, err, fast_math);
    if (!pipe || gpu::metal::max_threads(pipe) < threads) {
        return false;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    total_w_bytes + x_bytes + total_y_bytes,
                                    2ULL * uint64_t(rows) * uint64_t(ni) * total_no});
    }

    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {total_tiles, uint32_t(cfg.sk), grid_z}, {threads, 1u, 1u},
                                         /*threadgroup_bytes=*/0u, {ptrs, nres, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

bool dispatch_q6k_v2(const void* w, const void* x_h, float* y,
                     int ni, int no, int rows, int mode, bool planar_q6k, void* stream) {
    const int max_rows = metal_a10_max_decode_rows();
    if (!w || !x_h || !y || no <= 0 || rows < 1 || rows > max_rows) return false;
    if (mode != 1 && mode != 2) return false;
    if (!dense_a10_q6k_v2_ready(mode)) return false;
    if (planar_q6k) {
        if (ni < 2048 || (ni % 2048) != 0) return false;
    } else {
        if (ni < 256 || (ni % 256) != 0) return false;
    }
    const uint32_t m_tiles = uint32_t((rows + 15) / 16);
    if (m_tiles == 0u || m_tiles > kMaxMTiles) return false;

    constexpr uint32_t kNw = 4u;
    const uint64_t row_bytes = quant::row_bytes(14, ni);
    const uint32_t total_tiles_16 = uint32_t((no + 15) / 16);
    if (total_tiles_16 == 0u) return false;
    const uint32_t grid_x = (total_tiles_16 + kNw - 1u) / kNw;

    DenseA10Args a{};
    a.x_h = x_h;
    a.w[0] = w;
    a.y[0] = static_cast<void*>(y);
    a.row_bytes = row_bytes;
    a.no[0] = uint32_t(no);
    a.tile_off[0] = 0u;
    a.tile_off[1] = total_tiles_16;
    a.ni = ni;
    a.rows = rows;
    a.count = 1;
    a.sk = 1;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    const size_t w_bytes = size_t(row_bytes) * size_t(no);
    const size_t y_bytes = size_t(rows) * size_t(no) * 4ULL;
    const void* ptrs[3] = {x_h, w, static_cast<void*>(y)};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {x_bytes, w_bytes, y_bytes};

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    w_bytes + x_bytes + y_bytes,
                                    2ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(no)});
    }

    const char* kname = nullptr;
    if (mode == 2) kname = planar_q6k ? "poly_a10_nw4_lopipe_planar_q6_K_d" : "poly_a10_nw4_lopipe_q6_K_d";
    else           kname = planar_q6k ? "poly_a10_nw4_planar_q6_K_d" : "poly_a10_nw4_q6_K_d";

    metal_detail::dispatch(kQ6kV2LibName, metal_detail::dense_a10_source(), kname, a, stream,
                           {grid_x, 1u, m_tiles}, kNw * 32u,
                           {ptrs, 3u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0, /*fast_math=*/true);
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& dense_a10_simt_source() {
    static const std::string src = read_source(STRATA_POLY_DENSE_A10_SOURCE);
    return src;
}

const std::string& dense_a10_source() {
    static const std::string src = std::string("#define POLY_DENSE_A10_MPP 1\n") + dense_a10_simt_source();
    return src;
}

size_t dense_a10_scratch_allocated_bytes() noexcept {
    return dense_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t dense_simt_k8_scratch_allocated_bytes() noexcept {
    return dense_simt_xh_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void dense_a10_f32_to_half_raw(const float* src, void* dst_h, int total, void* stream) {
    if (!src || !dst_h || total <= 0) return;
    DenseA10ConvArgs a{};
    a.p[0] = src;
    a.p[1] = dst_h;
    a.total = uint64_t(total);

    const size_t src_b = size_t(total) * 4ULL;
    const size_t dst_b = size_t(total) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, src_b + dst_b, 0ULL});
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_b, dst_b};
    const uint64_t items = ((a.total & 3ULL) == 0ULL) ? (a.total >> 2) : a.total;
    dispatch(kSimtLibName, dense_a10_simt_source(), "poly_a10_f32_to_half", a, stream,
             {uint32_t((items + 255ULL) / 256ULL), 1u, 1u}, 256u,
             {a.p, 2u, true, nullptr, modes, sizes});
}

void dense_a10_swiglu_to_half_raw(const float* gate, const float* up, void* dst_h, int total,
                                  float clamp_limit, void* stream) {
    if (!gate || !up || !dst_h || total <= 0) return;
    DenseA10ConvArgs a{};
    a.p[0] = gate;
    a.p[1] = up;
    a.p[2] = dst_h;
    a.total = uint64_t(total);
    a.clamp_limit = (std::isfinite(clamp_limit) && clamp_limit > 0.0f) ? clamp_limit : 0.0f;

    const size_t in_b = size_t(total) * 4ULL;
    const size_t dst_b = size_t(total) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, 2ULL * in_b + dst_b, 4ULL * uint64_t(total)});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {in_b, in_b, dst_b};
    const uint64_t items = ((a.total & 3ULL) == 0ULL) ? (a.total >> 2) : a.total;
    dispatch(kSimtLibName, dense_a10_simt_source(), "poly_a10_swiglu_to_half", a, stream,
             {uint32_t((items + 255ULL) / 256ULL), 1u, 1u}, 256u,
             {a.p, 3u, true, nullptr, modes, sizes});
}

bool dense_a10_mul_f16_cfg(int type, const void* w, const void* x_h, float* y,
                           int ni, int no, int rows, int tn, int k_sg, int sk, void* stream) {
    if (!metal_dense_a10_enabled()) return false;
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return dispatch_many_cfg(type, ws, x_h, ys, n_outs, 1, ni, rows, {tn, k_sg, sk}, stream,
                             /*planar_q6k=*/false, /*explicit_cfg=*/true);
}

bool dense_a10_mul_many_f16_cfg(int type, const void* const* ws, const void* x_h, float* const* ys,
                                const int* n_outs, int count, int ni, int rows,
                                int tn, int k_sg, int sk, void* stream) {
    if (!metal_dense_a10_enabled()) return false;
    return dispatch_many_cfg(type, ws, x_h, ys, n_outs, count, ni, rows, {tn, k_sg, sk}, stream,
                             /*planar_q6k=*/false, /*explicit_cfg=*/true);
}

bool dense_a10_mul_f16_planar_q6k_cfg(const void* w_planar, const void* x_h, float* y,
                                      int ni, int no, int rows, int k_sg, void* stream) {
    if (!metal_dense_a10_enabled()) return false;
    const void* ws[1] = {w_planar};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return dispatch_many_cfg(14, ws, x_h, ys, n_outs, 1, ni, rows, {16, k_sg, 1}, stream, /*planar_q6k=*/true);
}

bool dense_a10_mul_f16_q6k_v2_cfg(const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, int mode, bool planar_q6k, void* stream) {
    if (!metal_dense_a10_enabled()) return false;
    return dispatch_q6k_v2(w, x_h, y, ni, no, rows, mode, planar_q6k, stream);
}

bool splitk_a10_flag_on() noexcept {
    return splitk_a10_flag_on_impl();
}

bool dense_a10_tm32_flag_on() noexcept {
    return dense_a10_tm32_flag_on_impl();
}

bool dense_a10_tm32_large_flag_on() noexcept {
    return dense_a10_tm32_large_flag_on_impl();
}

int dense_a10_q6k_v2_flag_val() noexcept {
    return dense_a10_q6k_v2_flag_val_impl();
}

bool dense_a10_tn32_hoist_flag_on() noexcept {
    return dense_a10_tn32_hoist_flag_on_impl();
}

bool dense_a10_fast_math_flag_on() noexcept {
    return dense_a10_fast_math_flag_on_impl();
}

bool dense_a10_pad_arrive_flag_on() noexcept {
    return dense_a10_pad_arrive_flag_on_impl();
}

int dense_a10_no_sk2_flag_val() noexcept {
    return dense_a10_no_sk2_flag_val_impl();
}

bool dense_a10_bf16_flag_on() noexcept {
    return dense_a10_bf16_flag_on_impl();
}

bool dense_a10_bf16_k8_r16_flag_on() noexcept {
    return dense_a10_bf16_k8_r16_flag_on_impl();
}

bool dense_a10_bf16_k8_r32_flag_on() noexcept {
    return dense_a10_bf16_k8_r32_flag_on_impl();
}

bool dense_a10_simt_k8_flag_on() noexcept {
    return dense_a10_simt_k8_flag_on_impl();
}

int parse_a10_small_n_str(const char* raw) noexcept {
    return parse_a10_small_n_env(raw);
}

int a10_small_n_flag_val() noexcept {
    return a10_small_n_flag_val_impl();
}

bool step_parallel_wave_flag_on() noexcept {
    return step_parallel_wave_flag_on_impl();
}

bool widem_verify_flag_on() noexcept {
    return widem_verify_flag_on_impl();
}

bool dense_a10_simt_k8_raw(const void* const* ws, const void* x_h, float* const* ys,
                           const int* n_outs, int count, int ni, int rows,
                           int nr_out, int k_sg, int r_cap, void* stream) {
    if (!ws || !x_h || !ys || !n_outs || count < 1 || count > 8 || rows < 1 || rows > 8) return false;
    if (ni < 256 || (ni % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x_h) & 7ULL) != 0ULL) return false;
    if (!valid_simt_k8_cfg(nr_out, k_sg, r_cap) || r_cap != rows) return false;
    if (!metal_planar_pack_registry_active()) return false;

    const int tile_cols = (k_sg == 1) ? 4 : 1;
    const uint64_t row_bytes = quant::row_bytes(8, ni);
    if (row_bytes == 0ULL) return false;
    DenseA10Args a{};
    a.x_h = x_h;
    a.row_bytes = row_bytes;
    a.ni = ni;
    a.rows = rows;
    a.count = count;
    a.sk = 1;
    a.tile_off[0] = 0u;

    const void* ptrs[17]{};
    gpu::metal::Access modes[17]{};
    size_t sizes[17]{};
    size_t nres = 0;

    const size_t x_bytes = size_t(rows) * size_t(ni) * 2ULL;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = x_bytes;

    uint64_t total_w_bytes = 0;
    uint64_t total_y_bytes = 0;
    uint64_t total_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || !ys[j] || n_outs[j] <= 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        if (metal_planar_pack_query(ws[j]) != PlanarPackFormat::Q8_0_K8) return false;
        a.w[j] = ws[j];
        a.y[j] = static_cast<void*>(ys[j]);
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j + 1] = a.tile_off[j] + uint32_t((n_outs[j] + tile_cols - 1) / tile_cols);
        const size_t w_b = size_t(row_bytes) * size_t(n_outs[j]);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = w_b;
        total_w_bytes += w_b;
        total_no += uint64_t(n_outs[j]);
    }
    const uint32_t total_tiles = a.tile_off[count];
    if (total_tiles == 0u) return false;

    for (int j = 0; j < count; ++j) {
        const size_t y_b = size_t(rows) * size_t(n_outs[j]) * sizeof(float);
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = y_b;
        total_y_bytes += y_b;
    }

    char kname[64];
    std::snprintf(kname, sizeof kname, "poly_a10_dense_simt_k8_k%d_r%d", k_sg, rows);
    const uint32_t threads = 128u;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    total_w_bytes + x_bytes + total_y_bytes,
                                    2ULL * uint64_t(rows) * uint64_t(ni) * total_no});
    }
    dispatch(kSimtLibName, dense_a10_simt_source(), kname, a, stream,
             {total_tiles, 1u, 1u}, threads, {ptrs, nres, true, nullptr, modes, sizes},
             /*threadgroup_bytes=*/0u, /*fast_math=*/true);
    return true;
}

uint32_t dense_a10_arrive_stride() noexcept {
    return dense_a10_scratch().ready_arrive_stride.load(std::memory_order_acquire);
}

const char* dense_a10_pick_label(int type, int ni, int total_no, int rows) noexcept {
    const int q6v2 = dense_a10_q6k_v2_flag_val_impl();
    if (q6v2 > 0 && type == 14 && total_no >= 4096 && rows >= 12) {
        return (q6v2 == 2) ? "nw4_lopipe" : "nw4_pipe";
    }
    const uint32_t tiles16 = (total_no > 0) ? uint32_t((total_no + 15) / 16) : 0u;
    const DenseA10Cfg c = select_cfg(type, ni, total_no, tiles16, rows);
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

bool dense_a10_tile_arrive_all_zero() noexcept {
    auto& sc = dense_a10_scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t bytes = sc.active_arrive_bytes.load(std::memory_order_relaxed);
    void* const arr_ptr = sc.tile_arrive.load(std::memory_order_relaxed);
    if (bytes == 0u || !arr_ptr) return true;
    const auto* hv = static_cast<const uint32_t*>(gpu::host_view(arr_ptr));
    if (!hv) return false;
    const size_t n_u32 = bytes / sizeof(uint32_t);
    for (size_t i = 0; i < n_u32; ++i) {
        if (hv[i] != 0u) return false;
    }
    return true;
}

}  // namespace metal_detail

bool metal_dense_a10_enabled() noexcept {
    if (!dense_a10_flag_on()) return false;
    if (!metal_detail::is_apple10()) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::coop_k4()) return false;
    return dense_a10_ready();
}

void metal_dense_a10_set_override(int v) noexcept {
    g_override_dense_a10.store(v, std::memory_order_relaxed);
}

bool metal_splitk_a10_enabled() noexcept {
    return metal_dense_a10_enabled() && splitk_a10_flag_on_impl();
}

void metal_splitk_a10_set_override(int v) noexcept {
    g_override_splitk_a10.store(v, std::memory_order_relaxed);
}

bool metal_a10_batch_r32_enabled() noexcept {
    return metal_dense_a10_enabled() && a10_batch_r32_flag_on_impl();
}

void metal_a10_batch_r32_set_override(int v) noexcept {
    g_override_batch_r32.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_tm32_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_tm32_flag_on_impl();
}

void metal_dense_a10_tm32_set_override(int v) noexcept {
    g_override_tm32.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_tm32_large_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_tm32_large_flag_on_impl();
}

void metal_dense_a10_tm32_large_set_override(int v) noexcept {
    g_override_tm32_large.store(v, std::memory_order_relaxed);
}

int metal_dense_a10_q6k_v2_mode() noexcept {
    const int flag = dense_a10_q6k_v2_flag_val_impl();
    if (flag <= 0) return 0;
    if (!metal_dense_a10_enabled()) return 0;
    if (!dense_a10_q6k_v2_ready(flag)) return 0;
    return flag;
}

void metal_dense_a10_q6k_v2_set_override(int v) noexcept {
    g_override_q6k_v2.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_tn32_hoist_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_tn32_hoist_flag_on_impl();
}

void metal_dense_a10_tn32_hoist_set_override(int v) noexcept {
    g_override_tn32_hoist.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_fast_math_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_fast_math_flag_on_impl();
}

void metal_dense_a10_fast_math_set_override(int v) noexcept {
    g_override_fast_math.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_pad_arrive_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_pad_arrive_flag_on_impl();
}

void metal_dense_a10_pad_arrive_set_override(int v) noexcept {
    g_override_pad_arrive.store(v, std::memory_order_relaxed);
}

int metal_dense_a10_no_sk2_mode() noexcept {
    return metal_dense_a10_enabled() ? dense_a10_no_sk2_flag_val_impl() : 0;
}

void metal_dense_a10_no_sk2_set_override(int v) noexcept {
    g_override_no_sk2.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_bf16_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_bf16_flag_on_impl();
}

void metal_dense_a10_bf16_set_override(int v) noexcept {
    g_override_bf16.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_bf16_k8_r16_enabled() noexcept {
    return metal_dense_a10_bf16_enabled() && dense_a10_bf16_k8_r16_flag_on_impl();
}

void metal_dense_a10_bf16_k8_r16_set_override(int v) noexcept {
    g_override_bf16_k8_r16.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_bf16_k8_r32_enabled() noexcept {
    return metal_dense_a10_bf16_enabled() && dense_a10_bf16_k8_r32_flag_on_impl();
}

void metal_dense_a10_bf16_k8_r32_set_override(int v) noexcept {
    g_override_bf16_k8_r32.store(v, std::memory_order_relaxed);
}

bool metal_dense_a10_simt_k8_enabled() noexcept {
    return metal_dense_a10_enabled() && dense_a10_simt_k8_flag_on_impl() && dense_a10_simt_k8_ready();
}

void metal_dense_a10_simt_k8_set_override(int v) noexcept {
    g_override_simt_k8.store(v, std::memory_order_relaxed);
}

bool metal_dense_simt_k8_standalone_enabled() noexcept {
    if (metal_dense_a10_enabled()) return false;
    if (!gpu::metal::optimize()) return false;
    if (metal_detail::hw_topo().gpu_gen < 16) return false;
    if (!dense_a10_simt_k8_flag_on_impl()) return false;
    return dense_a10_simt_k8_ready() && dense_a10_util_ready();
}

int metal_a10_small_n_mode() noexcept {
    if (!gpu::metal::optimize()) return 0;
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 || topo.gpu_gen < 17) return 0;
    return a10_small_n_flag_val_impl();
}

void metal_a10_small_n_set_override(int v) noexcept {
    g_override_a10_small_n.store(v, std::memory_order_relaxed);
}

int metal_a10_small_n_moe_min_rows() noexcept {
    const int mode = metal_a10_small_n_mode();
    if (mode >= 3) return 1;
    if (mode == 2) return 2;
    return 4;
}

bool metal_dense_simt_k8_small_n_enabled() noexcept {
    if (metal_dense_simt_k8_standalone_enabled()) return true;
    return metal_a10_small_n_mode() >= 1 &&
           metal_dense_a10_enabled() &&
           metal_dense_a10_simt_k8_enabled() &&
           dense_a10_simt_k8_ready() &&
           dense_a10_util_ready();
}

bool metal_dense_simt_k8_fits(int type, const void* w, int ni, int no, int rows) noexcept {
    const bool standalone = metal_dense_simt_k8_standalone_enabled();
    const bool a10_small = !standalone &&
                           metal_a10_small_n_mode() >= 1 &&
                           metal_dense_a10_enabled() &&
                           metal_dense_a10_simt_k8_enabled() &&
                           dense_a10_simt_k8_ready() &&
                           dense_a10_util_ready();
    if (!standalone && !a10_small) return false;
    const int max_rows = standalone ? 8 : 3;
    if (type != 8 || !w || no <= 0 || rows < 1 || rows > max_rows) return false;
    if (ni < 256 || (ni % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w) & 15ULL) != 0ULL) return false;
    const size_t cap_main = standalone
        ? kSimtXhMainBytes
        : (size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes);
    if (uint64_t(rows) * uint64_t(ni) * 2ULL > cap_main) return false;
    if (!metal_planar_pack_registry_active()) return false;
    return metal_planar_pack_query(w) == PlanarPackFormat::Q8_0_K8;
}

bool metal_dense_simt_k8_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept {
    const bool standalone = metal_dense_simt_k8_standalone_enabled();
    const bool a10_small = !standalone &&
                           metal_a10_small_n_mode() >= 1 &&
                           metal_dense_a10_enabled() &&
                           metal_dense_a10_simt_k8_enabled() &&
                           dense_a10_simt_k8_ready() &&
                           dense_a10_util_ready();
    if (!standalone && !a10_small) return false;
    const int max_rows = standalone ? 8 : 3;
    if (type != 8 || !ws || !n_outs || count < 1 || count > 8 || rows < 1 || rows > max_rows) return false;
    if (ni < 256 || (ni % 256) != 0) return false;
    const size_t cap_main = standalone
        ? kSimtXhMainBytes
        : (size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes);
    if (uint64_t(rows) * uint64_t(ni) * 2ULL > cap_main) return false;
    if (!metal_planar_pack_registry_active()) return false;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || n_outs[j] <= 0) return false;
        if ((reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        if (metal_planar_pack_query(ws[j]) != PlanarPackFormat::Q8_0_K8) return false;
    }
    return true;
}

bool metal_dense_a10_bf16_fits(int type, int ni, int no, int rows) noexcept {
    if (type != 30 || !metal_dense_a10_bf16_enabled()) return false;
    if (ni < 128 || (ni % 128) != 0 || no < 1) return false;
    if (rows < 1 || rows > metal_a10_max_decode_rows()) return false;
    const size_t cap_main = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes;
    return uint64_t(rows) * uint64_t(ni) * 2ULL <= cap_main;
}

bool metal_dense_a10_bf16_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept {
    if (type != 30 || !metal_dense_a10_bf16_enabled()) return false;
    if (!n_outs || count < 1 || count > 8 || rows < 1 || rows > metal_a10_max_decode_rows()) return false;
    int64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (n_outs[j] <= 0) return false;
        sum_no += n_outs[j];
    }
    if (sum_no <= 0 || sum_no > INT_MAX) return false;
    return metal_dense_a10_bf16_fits(type, ni, int(sum_no), rows);
}

int metal_a10_max_decode_rows() noexcept {
    return metal_a10_batch_r32_enabled() ? 32 : 16;
}

bool metal_step_parallel_wave_enabled() noexcept {
    if (!step_parallel_wave_flag_on_impl()) return false;
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 || topo.gpu_gen < 17) return false;
    return metal_dense_a10_enabled();
}

void metal_step_parallel_wave_set_override(int v) noexcept {
    g_override_step_parallel_wave.store(v, std::memory_order_relaxed);
}

bool metal_widem_verify_enabled() noexcept {
    if (!widem_verify_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    const auto& topo = metal_detail::hw_topo();
    if (!topo.is_apple10 || topo.gpu_gen < 17) return false;
    return true;
}

void metal_widem_verify_set_override(int v) noexcept {
    g_override_widem_verify.store(v, std::memory_order_relaxed);
}

void warm_dense_a10_pipelines() {
    if (!metal_dense_a10_enabled()) {
        if (metal_dense_simt_k8_standalone_enabled()) {
            (void) dense_simt_xh_scratch().ensure(nullptr);
        }
        return;
    }
    static const bool warmed = [] {
        const auto& simt_src = metal_detail::dense_a10_simt_source();
        const auto& src = metal_detail::dense_a10_source();
        std::string err;
        static constexpr const char* kUtilKernels[] = {
            "poly_a10_f32_to_half",
            "poly_a10_swiglu_to_half",
            "poly_a10_repack_q6k_planar",
        };
        for (const char* k : kUtilKernels) {
            strata::poly::metal_detail::pipeline(kSimtLibName, simt_src.c_str(), k, err);
        }
        static constexpr const char* kKernels[] = {
            "poly_a10_ksg_coop_q8_0_32_k4_d",
            "poly_a10_ksg_coop_q8_0_16_k2_d",
            "poly_a10_ksg_coop_q8_0_16_k4_d",
            "poly_a10_ksg_coop_q8_0_16_k8_d",
            "poly_a10_ksg_coop_q8_0_16_k2_sk",
            "poly_a10_ksg_coop_q8_0_16_k4_sk",
            "poly_a10_ksg_coop_q8_0_16_k8_sk",
            "poly_a10_ksg_coop_q6_K_16_k2_d",
            "poly_a10_ksg_coop_q6_K_16_k4_d",
            "poly_a10_ksg_coop_q4_K_16_k2_d",
            "poly_a10_ksg_coop_q4_K_16_k4_d",
            "poly_a10_ksg_coop_q5_K_16_k2_d",
            "poly_a10_ksg_coop_q5_K_16_k4_d",
            "poly_a10_ksg_coop_planar_q6_K_16_k2_d",
            "poly_a10_ksg_coop_planar_q6_K_16_k4_d",
        };
        for (const char* k : kKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        if (dense_a10_tm32_flag_on_impl() && a10_batch_r32_flag_on_impl()) {
            static constexpr const char* kTm32Kernels[] = {
                "poly_a10_ksg_coop_tm32_q8_0_32_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k2_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k8_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k2_sk",
                "poly_a10_ksg_coop_tm32_q8_0_16_k4_sk",
                "poly_a10_ksg_coop_tm32_q8_0_16_k8_sk",
                "poly_a10_ksg_coop_tm32_q6_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q6_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_q4_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q4_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_q5_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q5_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_planar_q6_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_planar_q6_K_16_k4_d",
            };
            for (const char* k : kTm32Kernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
        }
        (void) dense_a10_scratch().ensure();
        return true;
    }();
    (void) warmed;
    if (dense_a10_q6k_v2_flag_val_impl() > 0) {
        static const bool warmed_q6k_v2 = [] {
            (void) dense_a10_q6k_v2_ready(1);
            (void) dense_a10_q6k_v2_ready(2);
            return true;
        }();
        (void) warmed_q6k_v2;
    }
    if (dense_a10_fast_math_flag_on_impl()) {
        const auto& src = metal_detail::dense_a10_source();
        std::string err;
        static constexpr const char* kFmGemmKernels[] = {
            "poly_a10_ksg_coop_q8_0_32_k4_d",
            "poly_a10_ksg_coop_q8_0_16_k2_d",
            "poly_a10_ksg_coop_q8_0_16_k4_d",
            "poly_a10_ksg_coop_q8_0_16_k8_d",
            "poly_a10_ksg_coop_q8_0_16_k2_sk",
            "poly_a10_ksg_coop_q8_0_16_k4_sk",
            "poly_a10_ksg_coop_q8_0_16_k8_sk",
            "poly_a10_ksg_coop_q6_K_16_k2_d",
            "poly_a10_ksg_coop_q6_K_16_k4_d",
            "poly_a10_ksg_coop_q4_K_16_k2_d",
            "poly_a10_ksg_coop_q4_K_16_k4_d",
            "poly_a10_ksg_coop_q5_K_16_k2_d",
            "poly_a10_ksg_coop_q5_K_16_k4_d",
            "poly_a10_ksg_coop_planar_q6_K_16_k2_d",
            "poly_a10_ksg_coop_planar_q6_K_16_k4_d",
        };
        for (const char* k : kFmGemmKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/true);
        }
        if (dense_a10_tm32_flag_on_impl() && a10_batch_r32_flag_on_impl()) {
            static constexpr const char* kFmTm32Kernels[] = {
                "poly_a10_ksg_coop_tm32_q8_0_32_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k2_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k8_d",
                "poly_a10_ksg_coop_tm32_q8_0_16_k2_sk",
                "poly_a10_ksg_coop_tm32_q8_0_16_k4_sk",
                "poly_a10_ksg_coop_tm32_q8_0_16_k8_sk",
                "poly_a10_ksg_coop_tm32_q6_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q6_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_q4_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q4_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_q5_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_q5_K_16_k4_d",
                "poly_a10_ksg_coop_tm32_planar_q6_K_16_k2_d",
                "poly_a10_ksg_coop_tm32_planar_q6_K_16_k4_d",
            };
            for (const char* k : kFmTm32Kernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/true);
            }
        }
    }
    if (dense_a10_tn32_hoist_flag_on_impl()) {
        const auto& src = metal_detail::dense_a10_source();
        const bool fm = dense_a10_fast_math_flag_on_impl();
        std::string err;
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_q8_0_32_k4_d_hoist", err, fm);
        if (dense_a10_tm32_flag_on_impl() && a10_batch_r32_flag_on_impl()) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_tm32_q8_0_32_k4_d_hoist", err, fm);
        }
    }
    if (dense_a10_tm32_large_flag_on_impl() && a10_batch_r32_flag_on_impl()) {
        const auto& src = metal_detail::dense_a10_source();
        std::string err;
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_tm32_q8_0_32_k4_d", err);
        if (dense_a10_fast_math_flag_on_impl()) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_tm32_q8_0_32_k4_d", err,
                                 /*fast_math=*/true);
        }
        if (dense_a10_tn32_hoist_flag_on_impl()) {
            const bool fm = dense_a10_fast_math_flag_on_impl();
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_ksg_coop_tm32_q8_0_32_k4_d_hoist", err, fm);
        }
    }
    if (dense_a10_pad_arrive_flag_on_impl()) {
        (void) dense_a10_scratch().ensure(0u, kArriveStrideU32, nullptr);
    }
    if (dense_a10_bf16_flag_on_impl()) {
        const auto& src = metal_detail::dense_a10_source();
        std::string err;
        static constexpr const char* kBf16Kernels[] = {
            "poly_a10_ksg_coop_bf16_16_k4_d",
            "poly_a10_ksg_coop_bf16_16_k8_d",
            "poly_a10_ksg_coop_bf16_32_k4_d",
        };
        for (const char* k : kBf16Kernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
        }
    }
    const int q8k8_mode = metal_planar_q8_k8_mode();
    const bool want_dense_q8k8 = (q8k8_mode == kPlanarQ8K8Dense ||
                                  q8k8_mode == kPlanarQ8K8DenseNarrow ||
                                  q8k8_mode == kPlanarQ8K8All);
    if (want_dense_q8k8 && dense_a10_simt_k8_flag_on_impl()) {
        (void) dense_a10_simt_k8_ready();
        (void) dense_a10_util_ready();
    }
    if (want_dense_q8k8) {
        const auto& src = metal_detail::dense_a10_source();
        std::string err;
        const bool fm = dense_a10_fast_math_flag_on_impl();
        static constexpr const char* kQ8K8Kernels[] = {
            "poly_a10_ksg_coop_q8_0_k8_32_k4_d",
            "poly_a10_ksg_coop_q8_0_k8_16_k2_d",
            "poly_a10_ksg_coop_q8_0_k8_16_k4_d",
            "poly_a10_ksg_coop_q8_0_k8_16_k8_d",
            "poly_a10_ksg_coop_q8_0_k8_16_k2_sk",
            "poly_a10_ksg_coop_q8_0_k8_16_k4_sk",
            "poly_a10_ksg_coop_q8_0_k8_16_k8_sk",
        };
        for (const char* k : kQ8K8Kernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
            if (fm) strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/true);
        }
        if ((dense_a10_tm32_flag_on_impl() || dense_a10_tm32_large_flag_on_impl()) &&
            a10_batch_r32_flag_on_impl()) {
            static constexpr const char* kQ8K8Tm32Kernels[] = {
                "poly_a10_ksg_coop_tm32_q8_0_k8_32_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k2_d",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k4_d",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k8_d",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k2_sk",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k4_sk",
                "poly_a10_ksg_coop_tm32_q8_0_k8_16_k8_sk",
            };
            for (const char* k : kQ8K8Tm32Kernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (fm) strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/true);
            }
        }
    }
}

bool metal_dense_a10_fits(int type, int ni, int no, int rows) noexcept {
    // BF16 (type=30) must stay opt-in via metal_dense_a10_bf16_fits() so existing lin_half callers are unaffected.
    if (type == 30) return false;
    if (!metal_dense_a10_enabled()) return false;
    if (rows < 4 || rows > metal_a10_max_decode_rows()) return false;
    if (!dense_a10_type_tag(type)) return false;
    const int blk_align = dense_a10_blk_align(type);
    if (ni <= 0 || no <= 0 || (ni % (blk_align * 2)) != 0) return false;
    const size_t cap_main = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes;
    if (uint64_t(rows) * uint64_t(ni) * 2ULL > cap_main) return false;
    if (type == 8) {
        return ni >= 512 && no >= 256;
    }
    if (type == 14 && no >= 65536) {
        return ni >= 512 && rows >= 9;
    }
    return ni >= 512 && no >= 512;
}

bool metal_dense_a10_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept {
    // BF16 (type=30) must stay opt-in via metal_dense_a10_bf16_many_fits() so existing lin_pair/lin_mixed callers are unaffected.
    if (type == 30) return false;
    if (!metal_dense_a10_enabled()) return false;
    if (!n_outs || count < 1 || count > 8 || rows < 4 || rows > metal_a10_max_decode_rows()) return false;
    int64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (n_outs[j] <= 0) return false;
        sum_no += n_outs[j];
    }
    if (sum_no <= 0 || sum_no > INT_MAX) return false;
    if (count > 1 && sum_no < 512) return false;
    if (count > 1 && type == 14 && sum_no >= 65536 && rows < 9) return false;
    return metal_dense_a10_fits(type, ni, int(sum_no), rows);
}

bool metal_dense_a10_planar_q6k_fits(int ni, int no, int rows) noexcept {
    if (!metal_dense_a10_enabled()) return false;
    if (rows < 1 || rows > metal_a10_max_decode_rows()) return false;
    if (ni < 2048 || (ni % 2048) != 0 || no <= 0) return false;
    const size_t cap_main = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes;
    if (uint64_t(rows) * uint64_t(ni) * 2ULL > cap_main) return false;
    return true;
}

bool metal_dense_a10_head_fits(int type, int ni, int no, int rows, bool planar_q6k) noexcept {
    if (planar_q6k) {
        return type == 14 && metal_dense_a10_planar_q6k_fits(ni, no, rows);
    }
    if (type == 14 && no >= 65536) {
        if (!metal_dense_a10_enabled()) return false;
        if (rows < 4 || rows > metal_a10_max_decode_rows()) return false;
        if (ni < 512 || (ni % 512) != 0) return false;
        const size_t cap_main = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhMainTileBytes;
        return uint64_t(rows) * uint64_t(ni) * 2ULL <= cap_main;
    }
    return metal_dense_a10_fits(type, ni, no, rows);
}

void* metal_dense_a10_to_half(const float* x, int ni, int rows, void* stream, bool use_sh_slot) {
    if (!x || ni <= 0) return nullptr;
    if (!metal_dense_a10_enabled()) {
        if (!metal_dense_simt_k8_standalone_enabled() || rows < 1 || rows > 8) return nullptr;
        const size_t need = size_t(rows) * size_t(ni) * 2ULL;
        const size_t cap = use_sh_slot ? kSimtXhShBytes : kSimtXhMainBytes;
        if (need > cap) return nullptr;
        auto& sc = dense_simt_xh_scratch();
        if (!sc.ensure(stream)) return nullptr;
        void* dst = use_sh_slot ? sc.xh_sh.load(std::memory_order_acquire)
                                : sc.xh_main.load(std::memory_order_acquire);
        if (!dst) return nullptr;
        metal_detail::dense_a10_f32_to_half_raw(x, dst, rows * ni, stream);
        return dst;
    }
    if (rows < 1 || rows > metal_a10_max_decode_rows()) return nullptr;
    const size_t need = size_t(rows) * size_t(ni) * 2ULL;
    const size_t tile_b = use_sh_slot ? kXhShTileBytes : kXhMainTileBytes;
    const size_t cap = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * tile_b;
    if (need > cap) return nullptr;
    const uint32_t need_tiles = (need > tile_b) ? 2u : 1u;
    auto& sc = dense_a10_scratch();
    if (!sc.ensure(need_tiles, 0u, stream)) return nullptr;
    void* dst = use_sh_slot ? sc.xh_sh.load(std::memory_order_acquire)
                            : sc.xh_main.load(std::memory_order_acquire);
    if (!dst) return nullptr;
    metal_detail::dense_a10_f32_to_half_raw(x, dst, rows * ni, stream);
    return dst;
}

void* metal_dense_a10_xh_buf(int ni, int rows, bool use_sh_slot, void* stream) {
    if (!metal_dense_a10_enabled() || ni <= 0 || rows < 1 || rows > 32) return nullptr;
    const size_t need = size_t(rows) * size_t(ni) * 2ULL;
    const size_t tile_b = use_sh_slot ? kXhShTileBytes : kXhMainTileBytes;
    const size_t cap = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * tile_b;
    if (need > cap) return nullptr;
    const uint32_t need_tiles = (need > tile_b) ? 2u : 1u;
    auto& sc = dense_a10_scratch();
    if (!sc.ensure(need_tiles, 0u, stream)) return nullptr;
    return use_sh_slot ? sc.xh_sh.load(std::memory_order_acquire)
                       : sc.xh_main.load(std::memory_order_acquire);
}

void* metal_dense_a10_swiglu_to_half(const float* gate, const float* up, int n_ff, int rows,
                                     float clamp_limit, void* stream) {
    if (!gate || !up || n_ff <= 0) return nullptr;
    if (!metal_dense_a10_enabled()) {
        if (!metal_dense_simt_k8_standalone_enabled() || rows < 1 || rows > 8) return nullptr;
        const size_t need = size_t(rows) * size_t(n_ff) * 2ULL;
        if (need > kSimtXhShBytes) return nullptr;
        auto& sc = dense_simt_xh_scratch();
        if (!sc.ensure(stream)) return nullptr;
        void* const xh_sh_ptr = sc.xh_sh.load(std::memory_order_acquire);
        if (!xh_sh_ptr) return nullptr;
        metal_detail::dense_a10_swiglu_to_half_raw(gate, up, xh_sh_ptr, rows * n_ff, clamp_limit, stream);
        return xh_sh_ptr;
    }
    if (rows < 1 || rows > metal_a10_max_decode_rows()) {
        return nullptr;
    }
    const size_t need = size_t(rows) * size_t(n_ff) * 2ULL;
    const size_t cap = size_t(metal_a10_batch_r32_enabled() ? kMaxMTiles : 1u) * kXhShTileBytes;
    if (need > cap) return nullptr;
    const uint32_t need_tiles = (need > kXhShTileBytes) ? 2u : 1u;
    auto& sc = dense_a10_scratch();
    if (!sc.ensure(need_tiles, 0u, stream)) return nullptr;
    void* const xh_sh_ptr = sc.xh_sh.load(std::memory_order_acquire);
    if (!xh_sh_ptr) return nullptr;
    metal_detail::dense_a10_swiglu_to_half_raw(gate, up, xh_sh_ptr, rows * n_ff, clamp_limit, stream);
    return xh_sh_ptr;
}

bool metal_dense_a10_mul_f16(int type, const void* w, const void* x_h, float* y,
                             int ni, int no, int rows, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return metal_dense_a10_mul_many_f16(type, ws, x_h, ys, n_outs, 1, ni, rows, stream);
}

bool metal_dense_a10_mul_many_f16(int type, const void* const* ws, const void* x_h, float* const* ys,
                                  const int* n_outs, int count, int ni, int rows, void* stream) {
    if (type == 14 && count == 1 && ws && ws[0] && x_h && ys && ys[0] && n_outs &&
        metal_planar_pack_registry_active()) {
        int64_t n_in_reg = 0, n_out_reg = 0;
        if (metal_planar_pack_query_entry(ws[0], &n_in_reg, &n_out_reg) == PlanarPackFormat::Q6_K_N8) {
            if (rows < 1 || rows > 32 || (n_outs[0] & 7) != 0 || (n_out_reg & 7) != 0) return false;
            planar_q6_n8_gemm_f16(ws[0], x_h, ys[0], ni, n_outs[0], rows, stream, metal_fast_math_enabled());
            return true;
        }
    }
    if (type == 8 && ws && x_h && ys && n_outs && count >= 1 && count <= 8 &&
        metal_planar_pack_registry_active()) {
        int n_k8 = 0;
        for (int j = 0; j < count; ++j) {
            if (!ws[j]) return false;
            const auto fmt = metal_planar_pack_query(ws[j]);
            if (fmt == PlanarPackFormat::Q8_0_K8) ++n_k8;
            else if (fmt != PlanarPackFormat::None) return false;
        }
        if (n_k8 > 0 && n_k8 < count) return false;
        if (n_k8 == count && rows >= 1 && rows <= 8 &&
            (metal_dense_a10_simt_k8_enabled() || metal_dense_simt_k8_standalone_enabled()) &&
            ni >= 256 && (ni % 256) == 0 && (reinterpret_cast<uintptr_t>(x_h) & 7ULL) == 0ULL) {
            int64_t total_no = 0;
            bool ok_args = true;
            for (int j = 0; j < count; ++j) {
                if (!ys[j] || n_outs[j] <= 0 || (reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) {
                    ok_args = false;
                    break;
                }
                total_no += int64_t(n_outs[j]);
            }
            if (!ok_args) return false;
            int nr_out = 1, k_sg = 4, r_cap = 8;
            pick_default_simt_k8_cfg(ni, total_no, rows, nr_out, k_sg, r_cap);
            return metal_detail::dense_a10_simt_k8_raw(
                ws, x_h, ys, n_outs, count, ni, rows, nr_out, k_sg, r_cap, stream);
        }
    }
    const bool fits = (type == 30)
        ? metal_dense_a10_bf16_many_fits(type, ni, n_outs, count, rows)
        : metal_dense_a10_many_fits(type, ni, n_outs, count, rows);
    if (!fits) return false;
    const int q6v2 = metal_dense_a10_q6k_v2_mode();
    if (q6v2 > 0 && type == 14 && count == 1 && n_outs[0] >= 4096 && rows >= 12) {
        if (dispatch_q6k_v2(ws[0], x_h, ys[0], ni, n_outs[0], rows, q6v2, /*planar_q6k=*/false, stream)) {
            return true;
        }
    }
    int total_no = 0;
    uint32_t total_tiles_16 = 0;
    for (int j = 0; j < count; ++j) {
        total_no += n_outs[j];
        total_tiles_16 += uint32_t((n_outs[j] + 15) / 16);
    }
    const DenseA10Cfg cfg = select_cfg(type, ni, total_no, total_tiles_16, rows);
    return dispatch_many_cfg(type, ws, x_h, ys, n_outs, count, ni, rows, cfg, stream);
}

bool metal_dense_a10_mul_f16_planar_q6k(const void* w_planar, const void* x_h, float* y,
                                        int ni, int no, int rows, void* stream) {
    if (!metal_dense_a10_planar_q6k_fits(ni, no, rows)) return false;
    const int q6v2 = metal_dense_a10_q6k_v2_mode();
    if (q6v2 > 0 && no >= 4096) {
        if (dispatch_q6k_v2(w_planar, x_h, y, ni, no, rows, q6v2, /*planar_q6k=*/true, stream)) {
            return true;
        }
    }
    const uint32_t total_tiles_16 = uint32_t((no + 15) / 16);
    DenseA10Cfg cfg = select_cfg(14, ni, no, total_tiles_16, rows);
    cfg.sk = 1;  // Planar Q6_K instantiates sk == 1 only.
    const void* ws[1] = {w_planar};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return dispatch_many_cfg(14, ws, x_h, ys, n_outs, 1, ni, rows, cfg, stream, /*planar_q6k=*/true);
}

bool metal_dense_a10_mul_f16_head(int type, const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, bool planar_q6k, void* stream) {
    if (planar_q6k) {
        return (type == 14) && metal_dense_a10_mul_f16_planar_q6k(w, x_h, y, ni, no, rows, stream);
    }
    if (type == 14 && w && x_h && y && metal_planar_pack_registry_active()) {
        int64_t n_in_reg = 0, n_out_reg = 0;
        if (metal_planar_pack_query_entry(w, &n_in_reg, &n_out_reg) == PlanarPackFormat::Q6_K_N8) {
            if (rows < 1 || rows > 32 || (no & 7) != 0 || (n_out_reg & 7) != 0) return false;
            planar_q6_n8_gemm_f16(w, x_h, y, ni, no, rows, stream, metal_fast_math_enabled());
            return true;
        }
    }
    if (!metal_dense_a10_head_fits(type, ni, no, rows, false)) return false;
    const int q6v2 = metal_dense_a10_q6k_v2_mode();
    if (q6v2 > 0 && type == 14 && no >= 4096 && rows >= 12) {
        if (dispatch_q6k_v2(w, x_h, y, ni, no, rows, q6v2, /*planar_q6k=*/false, stream)) {
            return true;
        }
    }
    const uint32_t total_tiles_16 = uint32_t((no + 15) / 16);
    const DenseA10Cfg cfg = select_cfg(type, ni, no, total_tiles_16, rows);
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return dispatch_many_cfg(type, ws, x_h, ys, n_outs, 1, ni, rows, cfg, stream, /*planar_q6k=*/false);
}

bool metal_dense_a10_repack_q6k_planar(const void* src_q6k, const int32_t* row_idx,
                                       void* dst_planar, int ni, int n_rows, void* stream) {
    if (!src_q6k || !dst_planar || n_rows <= 0 || ni < 2048 || (ni % 2048) != 0) return false;
    const uint64_t row_bytes = quant::row_bytes(14, ni);
    if (row_bytes == 0ULL) return false;
    const bool in_place = (src_q6k == dst_planar);
    if (in_place && (row_idx != nullptr || row_bytes > 4096ULL)) return false;

    DenseA10RepackQ6Args a{};
    a.src = src_q6k;
    a.row_idx = row_idx;
    a.dst = dst_planar;
    a.row_bytes = row_bytes;
    a.n_sb = ni / 256;
    a.n_rows = n_rows;

    const size_t dst_b = size_t(n_rows) * size_t(row_bytes);
    const size_t src_b = row_idx ? 0ULL : dst_b;
    const size_t idx_b = row_idx ? (size_t(n_rows) * sizeof(int32_t)) : 0ULL;
    const void* ptrs[3]{};
    gpu::metal::Access modes[3]{};
    size_t sizes[3]{};
    size_t nres = 0;
    if (in_place) {
        ptrs[nres] = dst_planar; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = dst_b;
    } else {
        ptrs[nres] = src_q6k; modes[nres] = gpu::metal::Access::R; sizes[nres++] = src_b;
        if (row_idx) {
            ptrs[nres] = row_idx; modes[nres] = gpu::metal::Access::R; sizes[nres++] = idx_b;
        }
        ptrs[nres] = dst_planar; modes[nres] = gpu::metal::Access::W; sizes[nres++] = dst_b;
    }
    metal_detail::dispatch(kSimtLibName, metal_detail::dense_a10_simt_source(), "poly_a10_repack_q6k_planar", a, stream,
                           {uint32_t(n_rows), 1u, 1u}, 256u,
                           {ptrs, nres, true, nullptr, modes, sizes});
    return true;
}

}  // namespace strata::poly
