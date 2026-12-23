// metal/src/poly/gr_a10.cpp - Apple10 Metal 4 Gated Residual (Q8_0) host launcher &
// lazy process-lifetime scratch (~1.82 MiB on Apple10 when enabled; 0 bytes otherwise).
#include "gr_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gr_a10";
constexpr const char* kSimtLibName = "poly_gr_a10_simt";
constexpr int kMaxRows = 32;
constexpr int kMaxV1Rows = 16;
constexpr int kMaxEmbd = 4096;
constexpr int kMaxHcLr = 256;
constexpr int kMaxDownNTiles = 32;
constexpr int kMaxV5DownTiles = kMaxHcLr / 16;                                                   // 16 tiles for hc_lr <= 256
constexpr uint32_t kDownArriveTilesGz2 = uint32_t(kMaxDownNTiles);                               // 32 tiles for V5_GZ2
constexpr int kMaxDownSK = 8;
constexpr uint32_t kDownArriveStridePad = 32u;                                                   // 128B cacheline stride when PAD_ARRIVE=1

constexpr size_t kXnHBytes           = size_t(kMaxRows) * 4ULL * size_t(kMaxEmbd) * 2ULL;        // 1024 KiB
constexpr size_t kLoHBytes           = size_t(kMaxRows) * size_t(kMaxHcLr) * 2ULL;               // 16 KiB
constexpr size_t kDownPartBytes      = size_t(kMaxDownNTiles) * size_t(kMaxDownSK) * 512ULL * 4ULL;// 512 KiB (same as v1; covers m16 & m32)
constexpr size_t kDownArriveBytes    = size_t(kMaxDownNTiles) * sizeof(uint32_t);                // 128 B (default OFF)
constexpr size_t kDownArriveBytesPad = size_t(kMaxV5DownTiles) * size_t(kDownArriveStridePad) * sizeof(uint32_t); // 2 KiB (PAD_ARRIVE=1)
constexpr size_t kPartSsBytes        = size_t(kMaxRows) * 4ULL * size_t(kMaxEmbd / 128) * 4ULL;  // 16 KiB
constexpr size_t kOutXhBytes         = size_t(kMaxRows) * size_t(kMaxEmbd) * 2ULL;               // 256 KiB

std::atomic<int> g_override_gr_a10{-1};
std::atomic<int> g_override_gr_a10_v3{-1};
std::atomic<int> g_override_gr_a10_v3_norm{-1};
std::atomic<int> g_override_gr_a10_v5{-1};
std::atomic<int> g_override_gr_a10_v5_sk{-1};
std::atomic<int> g_override_gr_a10_pad_arrive{-1};
std::atomic<int> g_override_gr_a10_v5_gz2{-1};
std::atomic<int> g_override_gr_a10_down_inj_simt_k8{-1};

bool gr_a10_flag_on() noexcept {
    const int ov = g_override_gr_a10.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10");
        return v < 0 ? true : (v != 0);
    }();
    return env_on;
}

bool gr_a10_v3_flag_on() noexcept {
    const int ov = g_override_gr_a10_v3.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_V3");
        return v < 0 ? true : (v != 0);
    }();
    return env_on;
}

bool gr_a10_v3_norm_flag_on() noexcept {
    const int ov = g_override_gr_a10_v3_norm.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_V3_NORM");
        return v < 0 ? true : (v != 0);
    }();
    return env_on;
}

bool gr_a10_v5_flag_on() noexcept {
    const int ov = g_override_gr_a10_v5.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_V5");
        return v > 0;
    }();
    return env_on;
}

int gr_a10_v5_sk_pref() noexcept {
    const int ov = g_override_gr_a10_v5_sk.load(std::memory_order_relaxed);
    if (ov == 4 || ov == 8) return ov;
    static const int env_sk = [] {
        int sk = 8;
        if (const char* raw = std::getenv("STRATA_METAL_GR_A10_V5_SK")) {
            const int v = std::atoi(raw);
            if (v == 4 || v == 8) sk = v;
        }
        return sk;
    }();
    return env_sk;
}

bool gr_a10_pad_arrive_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_pad_arrive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_PAD_ARRIVE") == 1;
    }();
    return env_on;
}

bool gr_a10_v5_gz2_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_v5_gz2.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_V5_GZ2") == 1;
    }();
    return env_on;
}

bool gr_a10_down_inj_simt_k8_flag_on_impl() noexcept {
    const int ov = g_override_gr_a10_down_inj_simt_k8.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8") == 1;
    }();
    return env_on;
}

struct GrA10NormArgs {
    const void* r_io = nullptr;
    const void* block_out = nullptr;
    const void* prev_inj = nullptr;
    const void* w_norm = nullptr;
    void* xn_h = nullptr;
    int32_t n_embd = 0;
    int32_t rows = 0;
    float eps = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(GrA10NormArgs) == 56);

struct GrA10DownArgs {
    const void* w_down = nullptr;
    const void* w_inj = nullptr;
    void* xn_h = nullptr;
    void* lo_h = nullptr;
    float* out_inj = nullptr;
    void* down_part = nullptr;
    void* down_arrive = nullptr;
    uint64_t row_bytes = 0;
    int32_t hc_dim = 0;
    int32_t hc_lr = 0;
    int32_t n_out = 0;
    int32_t rows = 0;
    int32_t sk = 1;
    uint32_t arrive_stride = 1u;
};
static_assert(sizeof(GrA10DownArgs) == 88);

struct GrA10UpArgs {
    const void* w_up = nullptr;
    void* lo_h = nullptr;
    const void* xn_h = nullptr;
    float* out_mixed = nullptr;
    void* out_xh = nullptr;
    uint64_t row_bytes = 0;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GrA10UpArgs) == 64);

struct GrA10MoeCombineSsArgs {
    float* r_io = nullptr;
    const float* sh_fo = nullptr;
    const float* sg = nullptr;
    const float* moe_d = nullptr;
    const float* moe_w = nullptr;
    const float* prev_inj = nullptr;
    float* tap_dst = nullptr;
    float* out_part_ss = nullptr;
    int64_t tap_stride = 0;
    int32_t n_embd = 0;
    int32_t n_used = 0;
    int32_t rows = 0;
    int32_t n_tiles = 0;
};
static_assert(sizeof(GrA10MoeCombineSsArgs) == 88);

struct GrA10ApplyNormArgs {
    const float* r_io = nullptr;
    const float* w_norm = nullptr;
    const float* part_ss = nullptr;
    void* xn_h = nullptr;
    int32_t n_embd = 0;
    int32_t n_tiles = 0;
    int32_t rows = 0;
    float eps = 0.0f;
};
static_assert(sizeof(GrA10ApplyNormArgs) == 48);

struct GrA10InjV5Args {
    const void* w_inj = nullptr;
    const void* xn_h = nullptr;
    float* out_inj = nullptr;
    uint64_t row_bytes = 0;
    int32_t hc_dim = 0;
    int32_t hc = 0;
    int32_t rows = 0;
    int32_t pad = 0;
};
static_assert(sizeof(GrA10InjV5Args) == 48);

// Fixed, non-aliasing, process-lifetime device scratch (~1.82 MiB on Apple10 when enabled;
// strictly 0 bytes on non-Apple10 or when disabled).
// Never calls free_device() during execution or Metal ICB graph capture.
struct GrA10Scratch {
    std::mutex mu;
    void* xn_h = nullptr;
    void* lo_h = nullptr;
    void* down_part = nullptr;
    std::atomic<void*> down_arrive{nullptr};
    void* part_ss = nullptr;
    void* out_xh = nullptr;
    std::vector<void*> retired;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<uint32_t> ready_arrive_stride{0};
    std::atomic<uint32_t> ready_arrive_tiles{0};
    std::atomic<size_t> active_arrive_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~GrA10Scratch() {
        void* p_arr = down_arrive.load(std::memory_order_relaxed);
        const bool any = xn_h || lo_h || down_part || p_arr || part_ss || out_xh || !retired.empty();
        if (any) {
            gpu::device_synchronize();
            if (xn_h) gpu::free_device(xn_h);
            if (lo_h) gpu::free_device(lo_h);
            if (down_part) gpu::free_device(down_part);
            if (p_arr) gpu::free_device(p_arr);
            if (part_ss) gpu::free_device(part_ss);
            if (out_xh) gpu::free_device(out_xh);
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure(uint32_t need_arrive_stride = 0u, void* stream = nullptr, uint32_t need_arrive_tiles = 0u) {
        const uint32_t pref_stride = gr_a10_pad_arrive_flag_on_impl() ? kDownArriveStridePad : 1u;
        const uint32_t target_stride = std::max(need_arrive_stride, pref_stride);
        const uint32_t pref_tiles =
            (gr_a10_v5_flag_on() && gr_a10_v5_gz2_flag_on_impl())
                ? kDownArriveTilesGz2
                : uint32_t(kMaxV5DownTiles);
        const uint32_t target_tiles = std::min(uint32_t(kMaxDownNTiles), std::max(need_arrive_tiles, pref_tiles));
        // kDownArriveBytes (128 B) already covers all kMaxDownNTiles (32) entries when stride == 1u;
        // only enforce ready_arrive_tiles >= target_tiles when a 128B-padded stride is requested.
        if (ready.load(std::memory_order_acquire) &&
            ready_arrive_stride.load(std::memory_order_acquire) >= target_stride &&
            (target_stride < kDownArriveStridePad ||
             ready_arrive_tiles.load(std::memory_order_acquire) >= target_tiles)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(mu);
        const bool is_ready = ready.load(std::memory_order_relaxed);
        const uint32_t cur_stride = ready_arrive_stride.load(std::memory_order_relaxed);
        const uint32_t cur_tiles = ready_arrive_tiles.load(std::memory_order_relaxed);
        const bool tiles_ok = (target_stride < kDownArriveStridePad) || (cur_tiles >= target_tiles);
        if (is_ready && cur_stride >= target_stride && tiles_ok) return true;
        if (failed) return false;
        // Never allocate/reallocate scratch while capturing a Metal ICB graph.
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }

        auto zero_buf = [stream](void* ptr, size_t bytes) -> bool {
            if (void* hv = gpu::host_view(ptr)) {
                std::memset(hv, 0, bytes);
                return true;
            }
            if (stream != nullptr) {
                return gpu::memset_async(ptr, 0, bytes, static_cast<gpu::Stream>(stream)) == gpu::kSuccess;
            }
            return gpu::memset_device(ptr, 0, bytes) == gpu::kSuccess;
        };

        const uint32_t new_stride = std::max(cur_stride, target_stride);
        const uint32_t new_tiles = (new_stride >= kDownArriveStridePad)
                                       ? std::max(cur_tiles, target_tiles)
                                       : std::max(cur_tiles, uint32_t(kMaxV5DownTiles));
        const size_t arr_b = (new_stride >= kDownArriveStridePad)
                                 ? (size_t(new_tiles) * size_t(kDownArriveStridePad) * sizeof(uint32_t))
                                 : kDownArriveBytes;

        if (!is_ready) {
            void* p_xn = nullptr;
            void* p_lo = nullptr;
            void* p_part = nullptr;
            void* p_arr = nullptr;
            void* p_pss = nullptr;
            void* p_xh = nullptr;
            bool ok = (gpu::malloc_device_raw(&p_xn, kXnHBytes) == gpu::kSuccess) &&
                      (gpu::malloc_device_raw(&p_lo, kLoHBytes) == gpu::kSuccess) &&
                      (gpu::malloc_device_raw(&p_part, kDownPartBytes) == gpu::kSuccess) &&
                      (gpu::malloc_device_raw(&p_arr, arr_b) == gpu::kSuccess) &&
                      (gpu::malloc_device_raw(&p_pss, kPartSsBytes) == gpu::kSuccess) &&
                      (gpu::malloc_device_raw(&p_xh, kOutXhBytes) == gpu::kSuccess);
            if (ok) {
                ok = zero_buf(p_arr, arr_b);
            }
            size_t b = 0;
            if (p_xn)   b += kXnHBytes;
            if (p_lo)   b += kLoHBytes;
            if (p_part) b += kDownPartBytes;
            if (p_arr)  b += arr_b;
            if (p_pss)  b += kPartSsBytes;
            if (p_xh)   b += kOutXhBytes;
            if (!ok) {
                if (p_xn)   retired.push_back(p_xn);
                if (p_lo)   retired.push_back(p_lo);
                if (p_part) retired.push_back(p_part);
                if (p_arr)  retired.push_back(p_arr);
                if (p_pss)  retired.push_back(p_pss);
                if (p_xh)   retired.push_back(p_xh);
                alloc_bytes.fetch_add(b, std::memory_order_relaxed);
                failed = true;
                return false;
            }
            xn_h = p_xn;
            lo_h = p_lo;
            down_part = p_part;
            part_ss = p_pss;
            out_xh = p_xh;
            down_arrive.store(p_arr, std::memory_order_release);
            alloc_bytes.fetch_add(b, std::memory_order_relaxed);
            active_arrive_bytes.store(arr_b, std::memory_order_release);
            ready_arrive_tiles.store(new_tiles, std::memory_order_release);
            ready_arrive_stride.store(new_stride, std::memory_order_release);
            ready.store(true, std::memory_order_release);
            return true;
        }

        // Base scratch already ready; upgrade down_arrive (stride 4B -> 128B and/or tiles 16 -> 32), retiring old buffer.
        void* p_arr = nullptr;
        bool ok = (gpu::malloc_device_raw(&p_arr, arr_b) == gpu::kSuccess);
        if (ok) {
            ok = zero_buf(p_arr, arr_b);
        }
        if (!ok) {
            if (p_arr) {
                retired.push_back(p_arr);
                alloc_bytes.fetch_add(arr_b, std::memory_order_relaxed);
            }
            failed = true;
            return false;
        }
        if (void* old = down_arrive.load(std::memory_order_relaxed)) retired.push_back(old);
        down_arrive.store(p_arr, std::memory_order_release);
        alloc_bytes.fetch_add(arr_b, std::memory_order_relaxed);
        active_arrive_bytes.store(arr_b, std::memory_order_release);
        ready_arrive_tiles.store(new_tiles, std::memory_order_release);
        ready_arrive_stride.store(new_stride, std::memory_order_release);
        return true;
    }
};

GrA10Scratch& gr_a10_scratch() {
    static GrA10Scratch s;
    return s;
}

// Lightweight standalone scratch (~324 KiB) for pure-SIMT TileQ8_0_K8 GR on Apple9+ (M4+)
// when metal_gr_a10_enabled() is false. Covers rows <= 8 only (xn_h 256 KiB + lo_h 4 KiB +
// out_xh 64 KiB); never allocates down_part, down_arrive, or part_ss. Strictly 0 bytes when OFF.
constexpr int kSimtK8MaxRows = 8;
constexpr size_t kSimtK8XnHBytes   = size_t(kSimtK8MaxRows) * 4ULL * size_t(kMaxEmbd) * 2ULL;  // 256 KiB
constexpr size_t kSimtK8LoHBytes   = size_t(kSimtK8MaxRows) * size_t(kMaxHcLr) * 2ULL;         // 4 KiB
constexpr size_t kSimtK8OutXhBytes = size_t(kSimtK8MaxRows) * size_t(kMaxEmbd) * 2ULL;         // 64 KiB

struct GrSimtK8Scratch {
    std::mutex mu;
    void* xn_h = nullptr;
    void* lo_h = nullptr;
    void* out_xh = nullptr;
    std::vector<void*> retired;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> ready{false};
    bool failed = false;

    ~GrSimtK8Scratch() {
        if (xn_h || lo_h || out_xh || !retired.empty()) {
            gpu::device_synchronize();
            if (xn_h) gpu::free_device(xn_h);
            if (lo_h) gpu::free_device(lo_h);
            if (out_xh) gpu::free_device(out_xh);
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
        void* p_xn = nullptr;
        void* p_lo = nullptr;
        void* p_xh = nullptr;
        const bool ok =
            gpu::malloc_device_raw(&p_xn, kSimtK8XnHBytes) == gpu::kSuccess &&
            gpu::malloc_device_raw(&p_lo, kSimtK8LoHBytes) == gpu::kSuccess &&
            gpu::malloc_device_raw(&p_xh, kSimtK8OutXhBytes) == gpu::kSuccess;
        if (!ok) {
            size_t b = 0;
            if (p_xn) { retired.push_back(p_xn); b += kSimtK8XnHBytes; }
            if (p_lo) { retired.push_back(p_lo); b += kSimtK8LoHBytes; }
            if (p_xh) { retired.push_back(p_xh); b += kSimtK8OutXhBytes; }
            alloc_bytes.fetch_add(b, std::memory_order_relaxed);
            failed = true;
            return false;
        }
        xn_h = p_xn;
        lo_h = p_lo;
        out_xh = p_xh;
        alloc_bytes.fetch_add(kSimtK8XnHBytes + kSimtK8LoHBytes + kSimtK8OutXhBytes,
                              std::memory_order_relaxed);
        ready.store(true, std::memory_order_release);
        return true;
    }
};

GrSimtK8Scratch& gr_simt_k8_scratch() {
    static GrSimtK8Scratch s;
    return s;
}

bool gr_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_down_q8_0", err, false) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gr_a10_v3_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_down_v3_fast_q8_0_m16", err, true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

constexpr const char* kV5SimtKernels[] = {
    "poly_a10_gr_inj_v5_q8_0",
    "poly_a10_gr_inj_v5_q8_k8",
};

constexpr const char* kV5MppKernels[] = {
    "poly_a10_gr_down_v5_q8_0_m16",
    "poly_a10_gr_down_v5_q8_0_m32",
    "poly_a10_gr_down_v5_q8_k8_m16",
    "poly_a10_gr_down_v5_q8_k8_m32",
    "poly_a10_gr_up_v5_q8_0",
    "poly_a10_gr_up_v5_q8_k8",
};

bool gr_a10_v5_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& simt_src = metal_detail::gr_a10_simt_source();
            for (const char* k : kV5SimtKernels) {
                if (strata::poly::metal_detail::pipeline(kSimtLibName, simt_src.c_str(), k, err, true) == nullptr) {
                    return false;
                }
            }
            const auto& src = metal_detail::gr_a10_source();
            for (const char* k : kV5MppKernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, true) == nullptr) {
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

constexpr const char* kV5Gz2SimtKernels[] = {
    "poly_a10_gr_inj_v5_q8_0_r4",
    "poly_a10_gr_inj_v5_q8_k8_r4",
};

constexpr const char* kV5Gz2MppKernels[] = {
    "poly_a10_gr_down_v5_q8_0_gz2",
    "poly_a10_gr_down_v5_q8_k8_gz2",
    "poly_a10_gr_up_v5_q8_0_gz2",
    "poly_a10_gr_up_v5_q8_k8_gz2",
};

bool gr_a10_v5_gz2_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& simt_src = metal_detail::gr_a10_simt_source();
            for (const char* k : kV5Gz2SimtKernels) {
                if (strata::poly::metal_detail::pipeline(kSimtLibName, simt_src.c_str(), k, err, true) == nullptr) {
                    return false;
                }
            }
            const auto& src = metal_detail::gr_a10_source();
            for (const char* k : kV5Gz2MppKernels) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, true) == nullptr) {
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

struct SimtK8KernelSpec {
    const char* name;
    uint32_t min_threads;
};

constexpr SimtK8KernelSpec kSimtK8Kernels[] = {
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r1", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r2", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r3", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r4", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r5", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_r6", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg8_r7", 256u},
    {"poly_a10_gr_down_inj_simt_k8_ksg8_r8", 256u},
    {"poly_a10_gr_down_inj_simt_k8_ksg4_m8", 128u},
    {"poly_a10_gr_down_inj_simt_k8_ksg2_m4",  64u},
    {"poly_a10_gr_up_simt_k8_r1",            256u},
    {"poly_a10_gr_up_simt_k8_r2",            256u},
    {"poly_a10_gr_up_simt_k8_r3",            256u},
    {"poly_a10_gr_up_simt_k8_r4",            256u},
    {"poly_a10_gr_up_simt_k8_r5",            256u},
    {"poly_a10_gr_up_simt_k8_r6",            256u},
    {"poly_a10_gr_up_simt_k8_r7",            256u},
    {"poly_a10_gr_up_simt_k8_r8",            256u},
};

bool gr_a10_simt_k8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_a10_simt_source();
            for (const auto& k : kSimtK8Kernels) {
                auto* p = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), k.name, err, true);
                if (p == nullptr || gpu::metal::max_threads(p) < k.min_threads) {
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

bool gr_a10_norm_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_a10_simt_source();
            auto* p0 = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), "poly_a10_gr_norm_write_h_a0", err, false);
            auto* p1 = strata::poly::metal_detail::pipeline(kSimtLibName, src.c_str(), "poly_a10_gr_norm_write_h_a1", err, false);
            return p0 != nullptr && p1 != nullptr &&
                   gpu::metal::max_threads(p0) >= 256u &&
                   gpu::metal::max_threads(p1) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

int select_down_sk(int hc_dim) noexcept {
    if ((hc_dim % (32 * 4 * 8)) == 0) return 8;
    if ((hc_dim % (32 * 4 * 4)) == 0) return 4;
    return 1;
}

int select_down_v5_sk(int hc_dim, int sk_pref) noexcept {
    const int nsb = hc_dim / 256;
    if (sk_pref == 8 && nsb >= 8) return 8;
    if (nsb >= 4) return 4;
    return 1;
}

bool gr_a10_base_shape_fits(int w_down_type, int w_inj_type, const void* w_inj, bool has_inject,
                            int w_up_type, int n_embd, int hc, int hc_lr) noexcept {
    if (hc != 4) return false;
    if (hc_lr <= 0 || hc_lr > kMaxHcLr || (hc_lr % 32) != 0) return false;
    if (n_embd < 32 || n_embd > kMaxEmbd || (n_embd % 32) != 0) return false;
    if (w_down_type != 8 || w_up_type != 8) return false;
    if (has_inject && w_inj != nullptr && w_inj_type != 8) return false;
    const int n_out = hc_lr + (has_inject ? hc : 0);
    if ((n_out + 15) / 16 > kMaxDownNTiles) return false;
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& gr_a10_simt_source() {
    static const std::string src = read_source(STRATA_POLY_GR_A10_SOURCE);
    return src;
}

const std::string& gr_a10_source() {
    static const std::string src = std::string("#define POLY_GR_A10_MPP 1\n") + gr_a10_simt_source();
    return src;
}

size_t gr_a10_scratch_allocated_bytes() noexcept {
    return gr_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t gr_simt_k8_scratch_allocated_bytes() noexcept {
    return gr_simt_k8_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

const uint32_t* gr_a10_down_arrive_ptr() noexcept {
    return static_cast<const uint32_t*>(gr_a10_scratch().down_arrive.load(std::memory_order_acquire));
}

uint32_t gr_a10_down_arrive_stride() noexcept {
    return gr_a10_scratch().ready_arrive_stride.load(std::memory_order_acquire);
}

uint32_t gr_a10_down_arrive_tiles() noexcept {
    return gr_a10_scratch().ready_arrive_tiles.load(std::memory_order_acquire);
}

bool gr_a10_down_arrive_all_zero() noexcept {
    auto& sc = gr_a10_scratch();
    std::lock_guard<std::mutex> lk(sc.mu);
    const size_t bytes = sc.active_arrive_bytes.load(std::memory_order_relaxed);
    void* const p = sc.down_arrive.load(std::memory_order_relaxed);
    if (bytes == 0u || !p) return true;
    const auto* hv = static_cast<const uint32_t*>(gpu::host_view(p));
    if (!hv) return false;
    const size_t n_u32 = bytes / sizeof(uint32_t);
    for (size_t i = 0; i < n_u32; ++i) {
        if (hv[i] != 0u) return false;
    }
    return true;
}

bool gr_a10_pad_arrive_flag_on() noexcept {
    return gr_a10_pad_arrive_flag_on_impl();
}

bool gr_a10_v5_gz2_flag_on() noexcept {
    return gr_a10_v5_gz2_flag_on_impl();
}

bool gr_a10_down_inj_simt_k8_flag_on() noexcept {
    return gr_a10_down_inj_simt_k8_flag_on_impl();
}

void gr_a10_norm_write_h_raw(float* r_io, const float* block_out, const float* prev_inject,
                             const float* w_norm, void* xn_h,
                             int n_embd, int rows, float eps, void* stream) {
    if (!r_io || !w_norm || !xn_h || n_embd <= 0 || (n_embd & 3) != 0 || rows <= 0) return;
    if ((block_out != nullptr) != (prev_inject != nullptr)) return;
    const bool apply = (block_out != nullptr);

    GrA10NormArgs a{};
    a.r_io = r_io;
    a.block_out = block_out;
    a.prev_inj = prev_inject;
    a.w_norm = w_norm;
    a.xn_h = xn_h;
    a.n_embd = n_embd;
    a.rows = rows;
    a.eps = eps;

    const size_t r_b = 4ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t bo_b = apply ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
    const size_t inj_b = apply ? (4ULL * size_t(rows) * 4ULL) : 0ULL;
    const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
    const size_t xn_b = 2ULL * size_t(rows) * 4ULL * size_t(n_embd);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = (apply ? (2ULL * r_b + bo_b + inj_b) : r_b) + wn_b + xn_b;
        const uint64_t flops = (apply ? 6ULL : 4ULL) * uint64_t(rows) * 4ULL * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, bytes, flops});
    }

    if (apply) {
        const void* ptrs[5] = {r_io, block_out, prev_inject, w_norm, xn_h};
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R,  gpu::metal::Access::W};
        const size_t sizes[5] = {r_b, bo_b, inj_b, wn_b, xn_b};
        dispatch(kSimtLibName, gr_a10_simt_source(), "poly_a10_gr_norm_write_h_a1", a, stream,
                 {uint32_t(rows), 4u, 1u}, 256u, {ptrs, 5u, true, nullptr, modes, sizes});
    } else {
        const void* ptrs[3] = {r_io, w_norm, xn_h};
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[3] = {r_b, wn_b, xn_b};
        dispatch(kSimtLibName, gr_a10_simt_source(), "poly_a10_gr_norm_write_h_a0", a, stream,
                 {uint32_t(rows), 4u, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes});
    }
}

void gr_a10_moe_combine_gr_write_ss_raw(float* r_io, const float* sh_fo, const float* sg,
                                        const float* moe_d, const float* moe_w, const float* prev_inj,
                                        float* tap_dst, int64_t tap_stride, float* out_part_ss,
                                        int n_embd, int n_used, int rows, void* stream) {
    if (!r_io || !sh_fo || !sg || !moe_d || !moe_w || !prev_inj) return;
    if (n_embd < 128 || n_embd > kMaxEmbd || (n_embd % 128) != 0) return;
    if (n_used < 1 || n_used > 32 || rows < 1) return;

    const int n_tiles = n_embd / 128;
    GrA10MoeCombineSsArgs a{};
    a.r_io = r_io;
    a.sh_fo = sh_fo;
    a.sg = sg;
    a.moe_d = moe_d;
    a.moe_w = moe_w;
    a.prev_inj = prev_inj;
    a.tap_dst = tap_dst;
    a.out_part_ss = out_part_ss;
    a.tap_stride = tap_stride;
    a.n_embd = n_embd;
    a.n_used = n_used;
    a.rows = rows;
    a.n_tiles = n_tiles;

    const size_t r_b = 4ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t fo_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t sg_b = 4ULL * size_t(rows);
    const size_t d_b = 4ULL * size_t(rows) * size_t(n_used) * size_t(n_embd);
    const size_t w_b = 4ULL * size_t(rows) * size_t(n_used);
    const size_t inj_b = 4ULL * size_t(rows) * 4ULL;
    const size_t ss_b = out_part_ss ? (4ULL * size_t(rows) * 4ULL * size_t(n_tiles)) : 0ULL;
    const size_t tap_b = tap_dst ? (4ULL * ((size_t(rows - 1) * size_t(tap_stride)) + size_t(n_embd))) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    uint64_t(2ULL * r_b + fo_b + sg_b + d_b + w_b + inj_b + ss_b + tap_b),
                                    uint64_t(rows) * uint64_t(n_embd) * uint64_t(2 * n_used + 16)});
    }

    const void* ptrs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nres = 0;
    ptrs[nres] = r_io;     modes[nres] = gpu::metal::Access::RW; sizes[nres++] = r_b;
    ptrs[nres] = sh_fo;    modes[nres] = gpu::metal::Access::R;  sizes[nres++] = fo_b;
    ptrs[nres] = sg;       modes[nres] = gpu::metal::Access::R;  sizes[nres++] = sg_b;
    ptrs[nres] = moe_d;    modes[nres] = gpu::metal::Access::R;  sizes[nres++] = d_b;
    ptrs[nres] = moe_w;    modes[nres] = gpu::metal::Access::R;  sizes[nres++] = w_b;
    ptrs[nres] = prev_inj; modes[nres] = gpu::metal::Access::R;  sizes[nres++] = inj_b;
    if (out_part_ss) {
        ptrs[nres] = out_part_ss; modes[nres] = gpu::metal::Access::W; sizes[nres++] = ss_b;
    }
    if (tap_dst) {
        ptrs[nres] = tap_dst; modes[nres] = gpu::metal::Access::W; sizes[nres++] = tap_b;
    }
    const char* kname = tap_dst ? "poly_a10_moe_combine_gr_write_ss_1" : "poly_a10_moe_combine_gr_write_ss_0";
    dispatch(kSimtLibName, gr_a10_simt_source(), kname, a, stream,
             {uint32_t(n_tiles), uint32_t(rows), 1u}, 32u,
             {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_a10_apply_norm_h_raw(const float* r_io, const float* w_norm, const float* part_ss,
                             void* xn_h, int n_embd, int rows, float eps, void* stream) {
    if (!r_io || !w_norm || !part_ss || !xn_h) return;
    if (n_embd < 128 || n_embd > kMaxEmbd || (n_embd % 128) != 0 || rows < 1) return;

    const int n_tiles = n_embd / 128;
    GrA10ApplyNormArgs a{};
    a.r_io = r_io;
    a.w_norm = w_norm;
    a.part_ss = part_ss;
    a.xn_h = xn_h;
    a.n_embd = n_embd;
    a.n_tiles = n_tiles;
    a.rows = rows;
    a.eps = eps;

    const size_t r_b = 4ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
    const size_t ss_b = 4ULL * size_t(rows) * 4ULL * size_t(n_tiles);
    const size_t xn_b = 2ULL * size_t(rows) * 4ULL * size_t(n_embd);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    uint64_t(r_b + wn_b + ss_b + xn_b),
                                    2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd)});
    }

    const void* ptrs[4] = {r_io, w_norm, part_ss, xn_h};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {r_b, wn_b, ss_b, xn_b};
    dispatch(kSimtLibName, gr_a10_simt_source(), "poly_a10_gr_apply_norm_h", a, stream,
             {uint32_t(n_tiles), uint32_t(rows), 4u}, 32u,
             {ptrs, 4u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_a10_inj_v5_raw(bool is_k8, const void* w_inj, const void* xn_h, float* out_inj,
                       int hc_dim, int hc, int rows, void* stream, bool use_r4) {
    if (!w_inj || !xn_h || !out_inj) return;
    if (hc <= 0 || rows <= 0 || hc_dim < 256 || (hc_dim % 256) != 0) return;
    if (is_k8 && (reinterpret_cast<uintptr_t>(w_inj) & 15ULL) != 0ULL) return;

    const uint64_t rb = quant::row_bytes(8, hc_dim);
    GrA10InjV5Args a{};
    a.w_inj = w_inj;
    a.xn_h = xn_h;
    a.out_inj = out_inj;
    a.row_bytes = rb;
    a.hc_dim = hc_dim;
    a.hc = hc;
    a.rows = rows;

    const size_t w_b = size_t(rb) * size_t(hc);
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
    const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(w_b + xn_b + inj_b),
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(hc_dim)});
    }
    const void* ptrs[3] = {w_inj, xn_h, out_inj};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {w_b, xn_b, inj_b};
    const bool r4 = use_r4 && rows > 16;
    const char* kname = r4
                            ? (is_k8 ? "poly_a10_gr_inj_v5_q8_k8_r4" : "poly_a10_gr_inj_v5_q8_0_r4")
                            : (is_k8 ? "poly_a10_gr_inj_v5_q8_k8" : "poly_a10_gr_inj_v5_q8_0");
    const uint32_t grid_y = r4 ? uint32_t((rows + 3) / 4) : 1u;
    dispatch(kSimtLibName, gr_a10_simt_source(), kname, a, stream,
             {uint32_t(hc), grid_y, 1u}, 256u,
             {ptrs, 3u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_a10_down_inj_simt_k8_raw(const void* w_down, const void* w_inj, bool has_inject,
                                 const void* xn_h, void* lo_h, float* out_inj,
                                 int hc_dim, int hc, int hc_lr, int rows, void* stream) {
    if (!w_down || !xn_h || !lo_h) return;
    if (hc_dim < 256 || (hc_dim % 256) != 0 || hc_lr <= 0 || rows <= 0) return;
    const bool need_inj = has_inject && (out_inj != nullptr);
    if (need_inj && hc != 4) return;
    if ((reinterpret_cast<uintptr_t>(w_down) & 15ULL) != 0ULL) return;
    if ((reinterpret_cast<uintptr_t>(xn_h) & 7ULL) != 0ULL) return;
    const void* eff_w_inj = need_inj ? w_inj : nullptr;
    if (eff_w_inj && (reinterpret_cast<uintptr_t>(eff_w_inj) & 15ULL) != 0ULL) return;

    const int n_out = need_inj ? (hc_lr + hc) : hc_lr;
    const uint64_t rb = quant::row_bytes(8, hc_dim);

    GrA10DownArgs ad{};
    ad.w_down = w_down;
    ad.w_inj = eff_w_inj;
    ad.xn_h = const_cast<void*>(xn_h);
    ad.lo_h = lo_h;
    ad.out_inj = need_inj ? out_inj : nullptr;
    ad.row_bytes = rb;
    ad.hc_dim = hc_dim;
    ad.hc_lr = hc_lr;
    ad.n_out = n_out;
    ad.rows = rows;
    ad.sk = 1;
    ad.arrive_stride = 1u;

    const size_t w0_b = size_t(rb) * size_t(eff_w_inj ? hc_lr : n_out);
    const size_t w1_b = eff_w_inj ? (size_t(rb) * size_t(hc)) : 0ULL;
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t inj_b = need_inj ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(w0_b + w1_b + xn_b + lo_b + inj_b),
                                    2ULL * uint64_t(rows) * uint64_t(n_out) * uint64_t(hc_dim)});
    }

    const void* ptrs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nres = 0;
    ptrs[nres] = w_down; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w0_b;
    if (eff_w_inj) {
        ptrs[nres] = eff_w_inj; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w1_b;
    }
    ptrs[nres] = xn_h; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
    ptrs[nres] = lo_h; modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_b;
    if (need_inj) {
        ptrs[nres] = out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
    }

    static constexpr const char* kSmallR[8] = {
        "poly_a10_gr_down_inj_simt_k8_ksg4_r1", "poly_a10_gr_down_inj_simt_k8_ksg4_r2",
        "poly_a10_gr_down_inj_simt_k8_ksg4_r3", "poly_a10_gr_down_inj_simt_k8_ksg4_r4",
        "poly_a10_gr_down_inj_simt_k8_ksg4_r5", "poly_a10_gr_down_inj_simt_k8_ksg4_r6",
        "poly_a10_gr_down_inj_simt_k8_ksg8_r7", "poly_a10_gr_down_inj_simt_k8_ksg8_r8",
    };

    const char* kname = nullptr;
    uint32_t grid_y = 1u;
    uint32_t threads = 128u;
    if (rows <= 6) {
        kname = kSmallR[rows - 1];
        grid_y = 1u;
        threads = 128u;
    } else if (rows <= 8) {
        kname = kSmallR[rows - 1];
        grid_y = 1u;
        threads = 256u;
    } else if (rows <= 16) {
        kname = "poly_a10_gr_down_inj_simt_k8_ksg4_m8";
        grid_y = uint32_t((rows + 7) / 8);
        threads = 128u;
    } else {
        kname = "poly_a10_gr_down_inj_simt_k8_ksg2_m4";
        grid_y = uint32_t((rows + 3) / 4);
        threads = 64u;
    }
    dispatch(kSimtLibName, gr_a10_simt_source(), kname, ad, stream,
             {uint32_t(n_out), grid_y, 1u}, threads,
             {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_a10_up_simt_k8_raw(const void* w_up, const void* lo_h, const void* xn_h,
                           float* out_mixed, void* out_xh,
                           int n_embd, int hc_lr, int rows, void* stream) {
    if (!w_up || !lo_h || !xn_h || !out_mixed) return;
    if (n_embd <= 0 || hc_lr < 256 || (hc_lr % 256) != 0 || rows < 1 || rows > 8) return;
    if ((reinterpret_cast<uintptr_t>(w_up) & 15ULL) != 0ULL) return;
    if ((reinterpret_cast<uintptr_t>(lo_h) & 7ULL) != 0ULL) return;

    const uint64_t up_rb = quant::row_bytes(8, hc_lr);
    const int hc_dim = 4 * n_embd;

    GrA10UpArgs au{};
    au.w_up = w_up;
    au.lo_h = const_cast<void*>(lo_h);
    au.xn_h = xn_h;
    au.out_mixed = out_mixed;
    au.out_xh = out_xh;
    au.row_bytes = up_rb;
    au.n_embd = n_embd;
    au.hc_lr = hc_lr;
    au.rows = rows;

    const size_t up_b = size_t(up_rb) * size_t(hc_dim);
    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t xh_b = out_xh ? (2ULL * size_t(rows) * size_t(n_embd)) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(up_b + lo_b + xn_b + out_b + xh_b),
                                    2ULL * uint64_t(rows) * uint64_t(hc_dim) * uint64_t(hc_lr)});
    }

    const void* ptrs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nres = 0;
    ptrs[nres] = w_up;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = up_b;
    ptrs[nres] = lo_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = lo_b;
    ptrs[nres] = xn_h;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
    ptrs[nres] = out_mixed; modes[nres] = gpu::metal::Access::W; sizes[nres++] = out_b;
    if (out_xh) {
        ptrs[nres] = out_xh; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xh_b;
    }

    static constexpr const char* kUpR[8] = {
        "poly_a10_gr_up_simt_k8_r1", "poly_a10_gr_up_simt_k8_r2",
        "poly_a10_gr_up_simt_k8_r3", "poly_a10_gr_up_simt_k8_r4",
        "poly_a10_gr_up_simt_k8_r5", "poly_a10_gr_up_simt_k8_r6",
        "poly_a10_gr_up_simt_k8_r7", "poly_a10_gr_up_simt_k8_r8",
    };

    dispatch(kSimtLibName, gr_a10_simt_source(), kUpR[rows - 1], au, stream,
             {uint32_t((n_embd + 15) / 16), 1u, 1u}, 256u,
             {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

}  // namespace metal_detail

bool metal_gr_a10_enabled() noexcept {
    if (!metal_dense_a10_enabled()) return false;
    if (!gr_a10_flag_on()) return false;
    return gr_a10_ready();
}

void metal_gr_a10_set_override(int v) noexcept {
    g_override_gr_a10.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_v3_enabled() noexcept {
    if (!metal_gr_a10_enabled()) return false;
    if (!gr_a10_v3_flag_on()) return false;
    return gr_a10_v3_ready();
}

void metal_gr_a10_v3_set_override(int v) noexcept {
    g_override_gr_a10_v3.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_v3_norm_enabled() noexcept {
    if (!metal_gr_a10_v3_enabled()) return false;
    return gr_a10_v3_norm_flag_on();
}

void metal_gr_a10_v3_norm_set_override(int v) noexcept {
    g_override_gr_a10_v3_norm.store(v, std::memory_order_relaxed);
}

bool gr_a10_v5_enabled() noexcept {
    if (!metal_gr_a10_enabled()) return false;
    if (!gr_a10_v5_flag_on()) return false;
    return gr_a10_v5_ready();
}

void metal_gr_a10_set_v5_override(int v) noexcept {
    g_override_gr_a10_v5.store(v, std::memory_order_relaxed);
}

int metal_gr_a10_v5_sk() noexcept {
    return gr_a10_v5_sk_pref();
}

void metal_gr_a10_set_v5_sk_override(int v) noexcept {
    g_override_gr_a10_v5_sk.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_pad_arrive_enabled() noexcept {
    return metal_gr_a10_enabled() && gr_a10_pad_arrive_flag_on_impl();
}

void metal_gr_a10_set_pad_arrive_override_for_test(int v) noexcept {
    g_override_gr_a10_pad_arrive.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_v5_gz2_enabled() noexcept {
    return gr_a10_v5_enabled() && gr_a10_v5_gz2_flag_on_impl() && gr_a10_v5_gz2_ready();
}

void metal_gr_a10_set_v5_gz2_override(int v) noexcept {
    g_override_gr_a10_v5_gz2.store(v, std::memory_order_relaxed);
}

bool metal_gr_a10_down_inj_simt_k8_enabled() noexcept {
    if (!metal_gr_a10_enabled()) return false;
    if (!gr_a10_down_inj_simt_k8_flag_on_impl()) return false;
    return gr_a10_simt_k8_ready();
}

void metal_gr_a10_set_down_inj_simt_k8_override(int v) noexcept {
    g_override_gr_a10_down_inj_simt_k8.store(v, std::memory_order_relaxed);
}

bool metal_gr_simt_k8_standalone_enabled() noexcept {
    if (metal_gr_a10_enabled()) return false;
    if (!gpu::metal::optimize()) return false;
    if (metal_detail::hw_topo().gpu_gen < 16) return false;
    if (!gr_a10_down_inj_simt_k8_flag_on_impl()) return false;
    return gr_a10_simt_k8_ready() && gr_a10_norm_ready();
}

void warm_gr_a10_pipelines() {
    if (!metal_gr_a10_enabled()) {
        if (metal_gr_simt_k8_standalone_enabled()) {
            (void) gr_simt_k8_scratch().ensure(nullptr);
        }
        return;
    }
    static const bool warmed = [] {
        const auto& simt_src = metal_detail::gr_a10_simt_source();
        const auto& src = metal_detail::gr_a10_source();
        std::string err;
        static constexpr const char* kV1SimtKernels[] = {
            "poly_a10_gr_norm_write_h_a0",
            "poly_a10_gr_norm_write_h_a1",
        };
        for (const char* k : kV1SimtKernels) {
            strata::poly::metal_detail::pipeline(kSimtLibName, simt_src.c_str(), k, err, false);
        }
        static constexpr const char* kV1MppKernels[] = {
            "poly_a10_gr_down_q8_0",
            "poly_a10_gr_up_q8_0",
        };
        for (const char* k : kV1MppKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
        }
        static constexpr const char* kV3SimtKernels[] = {
            "poly_a10_moe_combine_gr_write_ss_0",
            "poly_a10_moe_combine_gr_write_ss_1",
            "poly_a10_gr_apply_norm_h",
        };
        for (const char* k : kV3SimtKernels) {
            strata::poly::metal_detail::pipeline(kSimtLibName, simt_src.c_str(), k, err, true);
        }
        static constexpr const char* kV3MppKernels[] = {
            "poly_a10_gr_down_v3_fast_q8_0_m16",
            "poly_a10_gr_down_v3_fast_q8_0_m32",
            "poly_a10_gr_up_v3a_q8_0",
        };
        for (const char* k : kV3MppKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, true);
        }
        (void) gr_a10_scratch().ensure();
        return true;
    }();
    (void) warmed;
    if (gr_a10_v5_flag_on() || gr_a10_down_inj_simt_k8_flag_on_impl() ||
        metal_planar_pack_enabled() || metal_planar_pack_registry_active()) {
        (void) gr_a10_v5_ready();
    }
    if (gr_a10_down_inj_simt_k8_flag_on_impl()) {
        (void) gr_a10_simt_k8_ready();
    }
    if (gr_a10_v5_flag_on() && gr_a10_v5_gz2_flag_on_impl()) {
        (void) gr_a10_v5_gz2_ready();
        (void) gr_a10_scratch().ensure(
            gr_a10_pad_arrive_flag_on_impl() ? kDownArriveStridePad : 1u,
            nullptr, kDownArriveTilesGz2);
    }
    if (gr_a10_pad_arrive_flag_on_impl()) {
        (void) gr_a10_scratch().ensure(kDownArriveStridePad, nullptr);
    }
}

bool metal_gr_a10_fits(int w_down_type, int w_inj_type, const void* w_inj, bool has_inject,
                       int w_up_type, int n_embd, int hc, int hc_lr, int rows) noexcept {
    if (!metal_gr_a10_enabled()) return false;
    if (!gr_a10_base_shape_fits(w_down_type, w_inj_type, w_inj, has_inject, w_up_type, n_embd, hc, hc_lr)) {
        return false;
    }
    const int hc_dim = hc * n_embd;
    const bool wide_rows =
        metal_gr_a10_v3_enabled() ||
        ((gr_a10_v5_enabled() || (metal_gr_a10_down_inj_simt_k8_enabled() && gr_a10_v5_ready())) &&
         (hc_lr % 16) == 0 && hc_dim >= 256 && (hc_dim % 256) == 0);
    if (wide_rows) {
        if (rows < 1 || rows > kMaxRows) return false;
    } else {
        if (rows < 4 || rows > kMaxV1Rows) return false;
    }
    return true;
}

bool metal_gr_a10_moe_combine_gr_write_ss(float* r_io, const float* sh_fo, const float* sg,
                                          const float* moe_d, const float* moe_w, const float* prev_inj,
                                          float* tap_dst, int64_t tap_stride,
                                          int n_embd, int n_used, int hc, int rows, void* stream) {
    if (!metal_gr_a10_v3_norm_enabled()) return false;
    if (!r_io || !sh_fo || !sg || !moe_d || !moe_w || !prev_inj) return false;
    if (hc != 4 || n_embd < 128 || n_embd > kMaxEmbd || (n_embd % 128) != 0) return false;
    if (rows < 1 || rows > kMaxRows || n_used < 1 || n_used > 32) return false;
    if (tap_dst && rows > 1 && tap_stride < n_embd) return false;
    if (r_io == sh_fo || r_io == moe_d) return false;

    auto& sc = gr_a10_scratch();
    if (!sc.ensure(0u, stream) || !sc.part_ss) return false;

    metal_detail::gr_a10_moe_combine_gr_write_ss_raw(
        r_io, sh_fo, sg, moe_d, moe_w, prev_inj, tap_dst, tap_stride,
        static_cast<float*>(sc.part_ss), n_embd, n_used, rows, stream);
    return true;
}

bool metal_gr_a10_read(int w_down_type, const void* w_down,
                       int w_inj_type, const void* w_inj,
                       bool has_inject,
                       int w_up_type, const void* w_up,
                       float* r_io,
                       const float* block_out,
                       const float* prev_inject,
                       const float* w_norm,
                       float* out_mixed,
                       float* out_inj,
                       void** out_xh_ptr,
                       int n_embd, int hc, int hc_lr, int rows, float eps,
                       void* stream,
                       bool use_cached_part_ss) {
    if (out_xh_ptr) *out_xh_ptr = nullptr;
    const bool a10_on = metal_gr_a10_enabled();
    const bool simt_standalone = !a10_on && metal_gr_simt_k8_standalone_enabled();
    if (!a10_on && !simt_standalone) return false;
    if (!w_down || !w_up || !r_io || !w_norm || !out_mixed) return false;
    if ((block_out != nullptr) != (prev_inject != nullptr)) return false;

    const bool apply = (block_out != nullptr);
    const bool need_inj = has_inject && (out_inj != nullptr);
    const void* eff_w_inj = need_inj ? w_inj : nullptr;
    float* eff_out_inj = need_inj ? out_inj : nullptr;

    if (!gr_a10_base_shape_fits(w_down_type, w_inj_type, eff_w_inj, need_inj, w_up_type, n_embd, hc, hc_lr)) {
        return false;
    }
    if (rows < 1 || rows > kMaxRows) return false;

    if (apply && need_inj && eff_out_inj == prev_inject) return false;
    if (out_mixed == r_io || (apply && (out_mixed == block_out || r_io == block_out))) return false;

    const int hc_dim = hc * n_embd;
    const uint64_t down_row_bytes = quant::row_bytes(8, hc_dim);
    const void* const v5_w_inj =
        need_inj ? (eff_w_inj ? eff_w_inj
                              : static_cast<const void*>(static_cast<const uint8_t*>(w_down) +
                                                         size_t(hc_lr) * size_t(down_row_bytes)))
                 : nullptr;

    const PlanarPackFormat fmt_down = metal_planar_pack_query(w_down);
    const PlanarPackFormat fmt_up = metal_planar_pack_query(w_up);
    const PlanarPackFormat fmt_inj = need_inj ? metal_planar_pack_query(v5_w_inj) : PlanarPackFormat::None;
    auto fmt_supported = [](PlanarPackFormat f) noexcept {
        return f == PlanarPackFormat::None || f == PlanarPackFormat::Q8_0_K8;
    };
    if (!fmt_supported(fmt_down) || !fmt_supported(fmt_up) || (need_inj && !fmt_supported(fmt_inj))) {
        return false;
    }

    const bool down_k8 = (fmt_down == PlanarPackFormat::Q8_0_K8);
    const bool up_k8 = (fmt_up == PlanarPackFormat::Q8_0_K8);
    const bool inj_k8 = need_inj && (fmt_inj == PlanarPackFormat::Q8_0_K8);
    const bool any_k8 = down_k8 || up_k8 || inj_k8;

    if (down_k8 && (hc_dim < 256 || (hc_dim % 256) != 0 || (reinterpret_cast<uintptr_t>(w_down) & 15ULL) != 0ULL)) {
        return false;
    }
    if (inj_k8 && (hc_dim < 256 || (hc_dim % 256) != 0 || (reinterpret_cast<uintptr_t>(v5_w_inj) & 15ULL) != 0ULL)) {
        return false;
    }
    if (up_k8 && (hc_lr < 256 || (hc_lr % 256) != 0 || (reinterpret_cast<uintptr_t>(w_up) & 15ULL) != 0ULL)) {
        return false;
    }

    if (simt_standalone) {
        if (rows > kSimtK8MaxRows || use_cached_part_ss) return false;
        if (!down_k8 || !up_k8 || (need_inj && !inj_k8)) return false;
        auto& sc = gr_simt_k8_scratch();
        if (!sc.ensure(stream) || !sc.xn_h || !sc.lo_h || !sc.out_xh) return false;
        metal_detail::gr_a10_norm_write_h_raw(
            r_io, block_out, prev_inject, w_norm, sc.xn_h, n_embd, rows, eps, stream);
        metal_detail::gr_a10_down_inj_simt_k8_raw(
            w_down, eff_w_inj, need_inj, sc.xn_h, sc.lo_h, eff_out_inj,
            hc_dim, hc, hc_lr, rows, stream);
        void* const dst_xh = out_xh_ptr ? sc.out_xh : nullptr;
        metal_detail::gr_a10_up_simt_k8_raw(
            w_up, sc.lo_h, sc.xn_h, out_mixed, dst_xh, n_embd, hc_lr, rows, stream);
        if (out_xh_ptr) *out_xh_ptr = dst_xh;
        return true;
    }

    const bool v5_shape_ok =
        (rows >= 1 && rows <= kMaxRows && (hc_lr % 16) == 0 && hc_dim >= 256 && (hc_dim % 256) == 0);
    const bool want_v5 = gr_a10_v5_enabled() || any_k8 || metal_gr_a10_down_inj_simt_k8_enabled();
    const bool use_v5 = want_v5 && v5_shape_ok && gr_a10_v5_ready();
    if (any_k8 && !use_v5) {
        // Never misread TileQ8_0_K8 weights via raw Q8_0 v1/v3 kernels.
        return false;
    }

    const bool use_v3 = metal_gr_a10_v3_enabled();
    if (!use_v5 && !use_v3 && (rows < 4 || rows > kMaxV1Rows)) {
        return false;
    }

    const int n_out = need_inj ? (hc_lr + hc) : hc_lr;
    const int n_tiles = use_v5 ? (hc_lr / 16) : ((n_out + 15) / 16);
    const int sk = use_v5 ? select_down_v5_sk(hc_dim, gr_a10_v5_sk_pref()) : select_down_sk(hc_dim);
    if (n_tiles < 1 || n_tiles > kMaxDownNTiles || sk < 1 || sk > kMaxDownSK) {
        return false;
    }

    const bool use_gz2 =
        use_v5 && gr_a10_v5_flag_on() && gr_a10_v5_gz2_flag_on_impl() &&
        rows > 16 && rows <= 32 &&
        (n_tiles * 2 <= kMaxDownNTiles) && gr_a10_v5_gz2_ready();
    const uint32_t v5_arrive_stride =
        (use_v5 && gr_a10_pad_arrive_flag_on_impl() &&
         (use_gz2 ? (2 * n_tiles <= kMaxDownNTiles) : (n_tiles <= kMaxV5DownTiles)))
            ? kDownArriveStridePad
            : 1u;

    auto& sc = gr_a10_scratch();
    if (!sc.ensure(v5_arrive_stride, stream, use_gz2 ? uint32_t(2 * n_tiles) : 0u)) {
        return false;
    }
    void* const down_arrive_ptr = sc.down_arrive.load(std::memory_order_acquire);
    if (!sc.xn_h || !sc.lo_h || !sc.down_part || !down_arrive_ptr || !sc.part_ss || !sc.out_xh) {
        return false;
    }

    // Kernel 1: RMSNorm (+ optional residual write) -> sc.xn_h (1-dispatch norm UNCHANGED for v3 & v5)
    const bool use_apply_norm =
        use_cached_part_ss && !apply && metal_gr_a10_v3_norm_enabled() &&
        (n_embd % 128) == 0 && n_embd <= kMaxEmbd;
    if (use_apply_norm) {
        metal_detail::gr_a10_apply_norm_h_raw(
            r_io, w_norm, static_cast<const float*>(sc.part_ss), sc.xn_h, n_embd, rows, eps, stream);
    } else {
        metal_detail::gr_a10_norm_write_h_raw(
            r_io, block_out, prev_inject, w_norm, sc.xn_h, n_embd, rows, eps, stream);
    }

    // Kernel 2: Down (+Inject) -> sc.lo_h (+eff_out_inj)
    const size_t xn_b = 2ULL * size_t(rows) * size_t(hc_dim);
    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t inj_b = need_inj ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;
    const size_t split_elems = (!use_gz2 && (use_v5 || use_v3) && rows > 16) ? 512ULL : 256ULL;
    const size_t part_b = (sk > 1)
                              ? (size_t(use_gz2 ? (2 * n_tiles) : n_tiles) * size_t(sk) * split_elems * 4ULL)
                              : 0ULL;
    const size_t arr_b = (sk > 1) ? (size_t(n_tiles) * sizeof(uint32_t)) : 0ULL;

    const bool use_simt_k8_down_inj =
        metal_gr_a10_down_inj_simt_k8_enabled() &&
        down_k8 && (!need_inj || inj_k8) &&
        hc_dim >= 256 && (hc_dim % 256) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down) & 15ULL) == 0ULL &&
        (!need_inj || (reinterpret_cast<uintptr_t>(v5_w_inj) & 15ULL) == 0ULL);

    if (use_simt_k8_down_inj) {
        metal_detail::gr_a10_down_inj_simt_k8_raw(
            w_down, eff_w_inj, need_inj, sc.xn_h, sc.lo_h, eff_out_inj,
            hc_dim, hc, hc_lr, rows, stream);
    } else if (use_v5) {
        const size_t w0_b = size_t(down_row_bytes) * size_t(hc_lr);
        const size_t v5_arr_b =
            (sk > 1) ? (size_t(use_gz2 ? (2 * n_tiles) : n_tiles) * size_t(v5_arrive_stride) * sizeof(uint32_t)) : 0ULL;
        gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), need_inj);
        if (need_inj) {
            // Enqueue tiny 4-TG pure-SIMT inject FIRST so it rides the front of Wave 1 with 0 tail wave.
            metal_detail::gr_a10_inj_v5_raw(inj_k8, v5_w_inj, sc.xn_h, eff_out_inj, hc_dim, hc, rows, stream,
                                            /*use_r4=*/use_gz2);
        }
        {
            GrA10DownArgs ad{};
            ad.w_down = w_down;
            ad.w_inj = nullptr;
            ad.xn_h = sc.xn_h;
            ad.lo_h = sc.lo_h;
            ad.out_inj = nullptr;
            ad.down_part = (sk > 1) ? sc.down_part : nullptr;
            ad.down_arrive = (sk > 1) ? down_arrive_ptr : nullptr;
            ad.row_bytes = down_row_bytes;
            ad.hc_dim = hc_dim;
            ad.hc_lr = hc_lr;
            ad.n_out = hc_lr;
            ad.rows = rows;
            ad.sk = sk;
            ad.arrive_stride = v5_arrive_stride;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                            uint64_t(w0_b + xn_b + lo_b),
                                            2ULL * uint64_t(rows) * uint64_t(hc_lr) * uint64_t(hc_dim)});
            }
            const void* ptrs[5]{};
            gpu::metal::Access modes[5]{};
            size_t sizes[5]{};
            size_t nres = 0;
            ptrs[nres] = w_down;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = w0_b;
            ptrs[nres] = sc.xn_h; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
            ptrs[nres] = sc.lo_h; modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_b;
            if (sk > 1) {
                ptrs[nres] = sc.down_part;    modes[nres] = gpu::metal::Access::RW; sizes[nres++] = part_b;
                ptrs[nres] = down_arrive_ptr; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = v5_arr_b;
            }
            const char* down_k = use_gz2
                                     ? (down_k8 ? "poly_a10_gr_down_v5_q8_k8_gz2" : "poly_a10_gr_down_v5_q8_0_gz2")
                                     : (down_k8
                                            ? (rows > 16 ? "poly_a10_gr_down_v5_q8_k8_m32" : "poly_a10_gr_down_v5_q8_k8_m16")
                                            : (rows > 16 ? "poly_a10_gr_down_v5_q8_0_m32" : "poly_a10_gr_down_v5_q8_0_m16"));
            const uint32_t down_gz = use_gz2 ? 2u : 1u;
            metal_detail::dispatch(kLibName, metal_detail::gr_a10_source(), down_k, ad, stream,
                                   {uint32_t(n_tiles), uint32_t(sk), down_gz}, 128u,
                                   {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
        }
    } else {
        const size_t w0_b = size_t(down_row_bytes) * size_t(eff_w_inj ? hc_lr : n_out);
        const size_t w1_b = eff_w_inj ? (size_t(down_row_bytes) * size_t(hc)) : 0ULL;

        GrA10DownArgs ad{};
        ad.w_down = w_down;
        ad.w_inj = eff_w_inj;
        ad.xn_h = sc.xn_h;
        ad.lo_h = sc.lo_h;
        ad.out_inj = eff_out_inj;
        ad.down_part = (sk > 1) ? sc.down_part : nullptr;
        ad.down_arrive = (sk > 1) ? down_arrive_ptr : nullptr;
        ad.row_bytes = down_row_bytes;
        ad.hc_dim = hc_dim;
        ad.hc_lr = hc_lr;
        ad.n_out = n_out;
        ad.rows = rows;
        ad.sk = sk;
        ad.arrive_stride = 1u;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                        uint64_t(w0_b + w1_b + xn_b + lo_b + inj_b),
                                        2ULL * uint64_t(rows) * uint64_t(n_out) * uint64_t(hc_dim)});
        }
        const void* ptrs[7]{};
        gpu::metal::Access modes[7]{};
        size_t sizes[7]{};
        size_t nres = 0;
        ptrs[nres] = w_down; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w0_b;
        if (eff_w_inj) {
            ptrs[nres] = eff_w_inj; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w1_b;
        }
        ptrs[nres] = sc.xn_h; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
        ptrs[nres] = sc.lo_h; modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_b;
        if (eff_out_inj) {
            ptrs[nres] = eff_out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
        }
        if (sk > 1) {
            ptrs[nres] = sc.down_part;    modes[nres] = gpu::metal::Access::RW; sizes[nres++] = part_b;
            ptrs[nres] = down_arrive_ptr; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = arr_b;
        }
        const char* down_k = use_v3
                                 ? (rows > 16 ? "poly_a10_gr_down_v3_fast_q8_0_m32" : "poly_a10_gr_down_v3_fast_q8_0_m16")
                                 : "poly_a10_gr_down_q8_0";
        metal_detail::dispatch(kLibName, metal_detail::gr_a10_source(), down_k, ad, stream,
                               {uint32_t(n_tiles), uint32_t(sk), 1u}, 128u,
                               {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/use_v3);
    }

    // Kernel 3: Single-dispatch 4-stream Q8_0 / TileQ8_0_K8 up + gate-mean -> out_mixed (+ optional direct FP16 out_xh)
    void* const dst_xh = out_xh_ptr ? sc.out_xh : nullptr;
    const bool use_simt_k8_up =
        metal_gr_a10_down_inj_simt_k8_enabled() &&
        up_k8 && rows <= 8 &&
        hc_lr >= 256 && (hc_lr % 256) == 0 &&
        (reinterpret_cast<uintptr_t>(w_up) & 15ULL) == 0ULL;

    if (use_simt_k8_up) {
        metal_detail::gr_a10_up_simt_k8_raw(
            w_up, sc.lo_h, sc.xn_h, out_mixed, dst_xh, n_embd, hc_lr, rows, stream);
    } else {
        const uint64_t up_row_bytes = quant::row_bytes(8, hc_lr);
        const size_t up_b = size_t(up_row_bytes) * size_t(hc_dim);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const size_t xh_b = out_xh_ptr ? (2ULL * size_t(rows) * size_t(n_embd)) : 0ULL;

        GrA10UpArgs au{};
        au.w_up = w_up;
        au.lo_h = sc.lo_h;
        au.xn_h = sc.xn_h;
        au.out_mixed = out_mixed;
        au.out_xh = dst_xh;
        au.row_bytes = up_row_bytes;
        au.n_embd = n_embd;
        au.hc_lr = hc_lr;
        au.rows = rows;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                        uint64_t(up_b + lo_b + xn_b + out_b + xh_b),
                                        2ULL * uint64_t(rows) * uint64_t(hc_dim) * uint64_t(hc_lr)});
        }
        const void* ptrs[5]{};
        gpu::metal::Access modes[5]{};
        size_t sizes[5]{};
        size_t nres = 0;
        ptrs[nres] = w_up;      modes[nres] = gpu::metal::Access::R; sizes[nres++] = up_b;
        ptrs[nres] = sc.lo_h;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = lo_b;
        ptrs[nres] = sc.xn_h;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = xn_b;
        ptrs[nres] = out_mixed; modes[nres] = gpu::metal::Access::W; sizes[nres++] = out_b;
        if (dst_xh) {
            ptrs[nres] = dst_xh; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xh_b;
        }
        const char* up_k = use_gz2
                               ? (up_k8 ? "poly_a10_gr_up_v5_q8_k8_gz2" : "poly_a10_gr_up_v5_q8_0_gz2")
                               : (use_v5
                                      ? (up_k8 ? "poly_a10_gr_up_v5_q8_k8" : "poly_a10_gr_up_v5_q8_0")
                                      : (use_v3 ? "poly_a10_gr_up_v3a_q8_0" : "poly_a10_gr_up_q8_0"));
        const uint32_t up_threads = (use_v5 || use_v3) ? 256u : 128u;
        const uint32_t up_gz = use_gz2 ? 2u : 1u;
        metal_detail::dispatch(kLibName, metal_detail::gr_a10_source(), up_k, au, stream,
                               {uint32_t((n_embd + 15) / 16), 1u, up_gz}, up_threads,
                               {ptrs, nres, true, nullptr, modes, sizes}, 0u, /*fast_math=*/(use_v5 || use_v3));
    }

    if (out_xh_ptr) *out_xh_ptr = dst_xh;
    return true;
}

}  // namespace strata::poly
