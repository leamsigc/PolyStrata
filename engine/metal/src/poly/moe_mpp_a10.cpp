// metal/src/poly/moe_mpp_a10.cpp - Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2:
// STRATA_METAL_PREFILL_A10_MOE switch, zero-sync lazy scratch,
// and 256-thread (SG=8) 8 x execution_simdgroup dispatch orchestration:
//   mode=1: Zero-Gather FP16 (gu_f16_tg 16 KiB + down_f16 8 KiB, M_CAP=128)
//   mode=2: Unpadded-Gather dev x tg FP16 (default; gather_unpadded + gu_f16_dev 16 KiB sG+sU + down_f16 8 KiB, M_CAP=128)
//   mode=3: Opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (M_CAP=128, 0 extra VRAM)
//   mode=4: Opt-in SLC-Hot Persistent M_CAP=64 Per-Row INT8 + static-K 16/32/64x64 NAX + coalesced epilogue (<= mode=3 VRAM)
#include "moe_mpp_a10.hpp"
#include "gr_mpp_i8.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_mpp_a10";
// Default active mode on Apple10 when STRATA_METAL_PREFILL_A10=1 and STRATA_METAL_PREFILL_A10_MOE is unset.
constexpr int kDefaultActiveMode = 2;

std::atomic<int> g_override_mode{-1};

int parse_prefill_a10_moe_env() noexcept {
    const char* raw = std::getenv("STRATA_METAL_PREFILL_A10_MOE");
    if (!raw || !*raw) return -1;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "tg" || s == "nogather") return 1;
    if (s == "2" || s == "dev" || s == "gather") return 2;
    if (s == "3" || s == "i8" || s == "int8") return 3;
    if (s == "4" || s == "i8v4" || s == "slc4") return 4;
    return 0;
}

int env_prefill_a10_moe_mode() noexcept {
    static const int val = parse_prefill_a10_moe_env();
    return val;
}

const char* a10_moe_type_tag(int t) noexcept {
    switch (t) {
    case 8:  return "q8_0";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    default: return nullptr;
    }
}

bool a10_moe_off_aligned(int type, size_t off) noexcept {
    if (type == 12 || type == 13) return (off & 15ULL) == 0ULL;
    if (type == 8 || type == 14)  return (off & 1ULL) == 0ULL;
    return false;
}

bool a10_moe_shape_fits(int gu_type, int d_type, int n_expert, int n_embd, int n_ff) noexcept {
    if (!a10_moe_type_tag(gu_type) || !a10_moe_type_tag(d_type)) return false;
    if (n_expert <= 0 || n_expert > 1024) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff < 256 || (n_ff % 256) != 0) return false;
    return true;
}

bool is_small_mem_mac() noexcept {
    static const bool small = [] {
        gpu::DeviceProp prop{};
        return gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
               prop.totalGlobalMem <= (size_t(24) << 30);
    }();
    return small;
}

bool moe_mpp_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_plan_scan_v2", err, false) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_combine_f16", err, false) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_f16_tg_q4_K", err, true) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_f16_dev_q4_K", err, true) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q4_K", err, true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_scan_slc", 1024u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_f32", 256u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_h16", 256u, false) &&
                   ok_p("poly_a10_moe_swiglu_i8_row", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_gemm_i8_slc_gu", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc_dn", 128u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_q6_n8_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8", err, false);
            return p != nullptr && gpu::metal::max_threads(p) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_v4_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_hist_v2", 512u, false) &&
                   ok_p("poly_a10_moe_plan_place_v2", 512u, false) &&
                   ok_p("poly_a10_moe_plan_scan_slc4", 1024u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_f32", 256u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_h16", 256u, false) &&
                   ok_p("poly_a10_moe_swiglu_i8_row_v4", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q5_K_v4", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q5_K_v4", 256u, false) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_k512", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_k2048", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_dyn", 128u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_v4_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_q6_n8_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4", err, false);
            return p != nullptr && gpu::metal::max_threads(p) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

static size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

// Lazily allocated prefill-only device scratch. Growth retires prior slabs without freeing them mid-flight
// (protecting concurrent readers/leases), and release() synchronizes and frees all slabs once active_leases == 0.
struct MoeMppA10Scratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<std::pair<void*, size_t>> retired;
    size_t retired_bytes = 0;
    bool has_sole_stream = false;
    void* sole_stream = nullptr;
    bool multi_stream = false;
    uint32_t active_leases = 0;
    std::atomic<size_t> alloc_bytes{0};

    struct Lease {
        MoeMppA10Scratch* store = nullptr;
        void* ptr = nullptr;
        Lease() = default;
        Lease(MoeMppA10Scratch* st, void* p) noexcept : store(st), ptr(p) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : store(o.store), ptr(o.ptr) {
            o.store = nullptr;
            o.ptr = nullptr;
        }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                reset();
                store = o.store;
                ptr = o.ptr;
                o.store = nullptr;
                o.ptr = nullptr;
            }
            return *this;
        }
        void reset() noexcept {
            if (store && ptr) store->end_lease();
            store = nullptr;
            ptr = nullptr;
        }
        ~Lease() { reset(); }
        explicit operator bool() const noexcept { return ptr != nullptr; }
    };

    ~MoeMppA10Scratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (const auto& r : retired) gpu::free_device(r.first);
        }
    }

    void end_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases > 0) --active_leases;
    }

    void free_retired_locked() {
        for (const auto& r : retired) gpu::free_device(r.first);
        retired.clear();
        retired_bytes = 0;
    }

    Lease ensure_leased(size_t need, void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (!multi_stream) {
            if (!has_sole_stream) {
                has_sole_stream = true;
                sole_stream = stream;
            } else if (sole_stream != stream) {
                multi_stream = true;
            }
        }
        if (need <= bytes && buf) {
            ++active_leases;
            return Lease{this, buf};
        }
        const size_t exact = align256(need);
        const size_t prev_bytes = bytes;
        size_t grow = std::max<size_t>(exact, prev_bytes * size_t(2));
        void* next = nullptr;
        if (gpu::malloc_device_raw(&next, grow) != gpu::kSuccess) {
            if (grow > exact) {
                grow = exact;
                if (gpu::malloc_device_raw(&next, grow) != gpu::kSuccess) return {};
            } else {
                return {};
            }
        }
        if (buf) {
            retired.emplace_back(buf, bytes);
            retired_bytes += bytes;
        }
        buf = next;
        bytes = grow;
        alloc_bytes.store(bytes + retired_bytes, std::memory_order_release);
        ++active_leases;
        return Lease{this, buf};
    }

    void release(void* stream) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases > 0) return;
        if (!buf && retired.empty()) return;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
        if (multi_stream || (has_sole_stream && sole_stream != stream)) {
            gpu::device_synchronize();
        } else {
            gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
        }
        if (buf) {
            gpu::free_device(buf);
            buf = nullptr;
            bytes = 0;
        }
        if (!retired.empty()) free_retired_locked();
        has_sole_stream = false;
        sole_stream = nullptr;
        multi_stream = false;
        alloc_bytes.store(0, std::memory_order_release);
    }
};

MoeMppA10Scratch& moe_mpp_a10_scratch() {
    static MoeMppA10Scratch s;
    return s;
}

struct MoeA10PlanArgs {
    const void* p[8]{};
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t n_blocks = 0;
    uint32_t block_th = 256;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10PlanArgs) == 88);

struct MoeA10PlanSlcArgs {
    const void* p[10]{}; // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:pos, 8:ecnt, 9:chunk_meta
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t n_blocks = 0;
    uint32_t block_th = 256;
    uint32_t e_chunk = 1;
};
static_assert(sizeof(MoeA10PlanSlcArgs) == 104);

struct MoeA10CvtArgs {
    const void* p[4]{};
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10CvtArgs) == 48);

struct MoeA10CvtI8Args {
    const void* p[5]{};
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10CvtI8Args) == 56);

struct MoeA10MppArgs {
    const void* p[6]{};
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint32_t gu_row = 0;
    uint32_t d_row = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    float clamp_limit = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10MppArgs) == 88);

struct MoeA10DqSlcArgs {
    const void* p[4]{}; // 0:table, 1:ecnt, 2:w_i8, 3:ws
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint32_t row_bytes = 0;
    uint32_t n_expert = 0;
    uint32_t e_begin = 0;
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t n_ff = 0;
};
static_assert(sizeof(MoeA10DqSlcArgs) == 72);

struct MoeA10GemmSlcArgs {
    const void* p[7]{}; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t chunk_idx = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10GemmSlcArgs) == 72);

struct MoeA10GemmSlc4Args {
    const void* p[7]{}; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t chunk_idx = 0;
    uint32_t e_begin = 0;
    uint32_t grid_y = 1;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10GemmSlc4Args) == 80);

struct MoeA10SwigluI8Args {
    const void* p[4]{}; // 0:meta, 1:gu_h, 2:hs_i8, 3:hs_s
    uint32_t n_ff = 0;
    float clamp_limit = 0.0f;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10SwigluI8Args) == 48);

struct MoeA10CombineArgs {
    const void* p[4]{};
    uint32_t n_tok = 0;
    uint32_t n_embd = 0;
    uint32_t topk = 0;
    uint32_t add_to_out = 1;
};
static_assert(sizeof(MoeA10CombineArgs) == 48);

struct SlcChunkCfg {
    int e_chunk = 0;
    int n_slots = 0;      // 2 = ping-pong double-buffered DQ/GEMM overlap; 1 = single-buffered
    size_t gu_slot_b = 0; // exact 256B-aligned bytes per GU weight slot (w_i8 + ws)
    size_t dn_slot_b = 0; // exact 256B-aligned bytes per Down weight slot (w_i8 + ws)
};

struct ChunkLayout {
    int eff_mode = 2;     // 1, 2, 3, or 4 (mode=3/4 fall back to eff_mode=2 on small/ineligible chunks)
    SlcChunkCfg slc{};    // eff_mode=3/4 only: e_chunk, n_slots (1 or 2), slot byte strides
    uint32_t n_ent = 0;
    uint32_t block_th = 256;
    uint32_t n_blocks = 0;
    uint32_t max_tiles = 0;
    size_t bcnt_b = 0;
    size_t boff_b = 0;
    size_t eoff_b = 0;
    size_t ecnt_b = 0;  // eff_mode=3/4 only: uint32_t[n_expert]
    size_t tiles_b = 0;
    size_t cmeta_b = 0; // eff_mode=3: uint2[n_expert]; eff_mode=4: uint2[n_chunks]
    size_t meta_b = 0;
    size_t stok_b = 0;
    size_t pos_b = 0;
    size_t x_buf_b = 0; // mode=1: xn_h (0 if xn_h_pre); mode=2: xs_h; mode=3/4: xs_i8 (aliased as w_dn during Down)
    size_t xs_s_b = 0;  // eff_mode=3/4 only: per-row activation scales for xs_i8
    size_t hs_b = 0;    // mode=1,2: hs_h; mode=3/4: hs_i8 (mode=4: [hs..ye_h+(ye_h_b-gu_h_b)) aliased as w_gu)
    size_t hs_s_b = 0;  // eff_mode=3/4 only: per-row activation scales for hs_i8
    size_t ye_h_b = 0;  // mode=3: [0..gu_h_b)=gu_h; mode=4: [ye_h_b-gu_h_b..ye_h_b)=gu_h; overwritten by Down -> ye_h
    size_t gu_h_b = 0;  // eff_mode=3/4 only: align256(n_ent * 2 * n_ff * 2)
    size_t total_b = 0;
};

constexpr int kDefaultSlcMinRows = 2560;
std::atomic<int> g_slc_min_n_override{-1};

SlcChunkCfg compute_slc_plan(int n_expert, int n_used, int n_embd, int n_ff, int n) noexcept {
    SlcChunkCfg cfg{};
    const int ov = g_slc_min_n_override.load(std::memory_order_acquire);
    const int min_n = (ov >= 0) ? ov : kDefaultSlcMinRows;
    if (n < min_n) return cfg;
    if ((2 * n_ff) >= n_embd) return cfg;
    if (((2 * n_ff) % 64) != 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return cfg;
    const size_t n_ent    = size_t(int64_t(n) * int64_t(n_used));
    const size_t xs_i8_b  = align256(n_ent * size_t(n_embd));
    const size_t ye_h_b   = align256(n_ent * size_t(n_embd) * sizeof(uint16_t));
    const size_t gu_h_b   = align256(n_ent * size_t(2 * n_ff) * sizeof(uint16_t));
    const size_t avail_gu = (ye_h_b > gu_h_b) ? (ye_h_b - gu_h_b) : 0ULL;
    const size_t avail_dn = xs_i8_b;
    auto gu_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(2 * n_ff) * size_t(n_embd)) +
               align256(size_t(ec) * size_t(2 * n_ff) * sizeof(float));
    };
    auto dn_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(n_embd) * size_t(n_ff)) +
               align256(size_t(ec) * size_t(n_embd) * sizeof(float));
    };
    const size_t exp_gu_b = gu_need(1);
    const size_t exp_dn_b = dn_need(1);

    // 1. Prefer ping-pong double-buffered (n_slots = 2) so DQ(c+1) overlaps concurrently with GEMM(c).
    constexpr int kMaxDoubleBufChunk = 12;
    if (avail_gu >= 2ULL * exp_gu_b && avail_dn >= 2ULL * exp_dn_b) {
        int ec = std::min({kMaxDoubleBufChunk, n_expert,
                           int((avail_gu / 2ULL) / exp_gu_b), int((avail_dn / 2ULL) / exp_dn_b)});
        while (ec > 0) {
            const size_t gsb = gu_need(ec);
            const size_t dsb = dn_need(ec);
            if (2ULL * gsb <= avail_gu && 2ULL * dsb <= avail_dn) {
                cfg.e_chunk   = ec;
                cfg.n_slots   = 2;
                cfg.gu_slot_b = gsb;
                cfg.dn_slot_b = dsb;
                return cfg;
            }
            --ec;
        }
    }

    // 2. Fallback to single-buffered (n_slots = 1) when only 1 slot fits (e.g. n=256).
    if (avail_gu >= exp_gu_b && avail_dn >= exp_dn_b) {
        int ec = std::min({16, n_expert, int(avail_gu / exp_gu_b), int(avail_dn / exp_dn_b)});
        while (ec > 0) {
            const size_t gsb = gu_need(ec);
            const size_t dsb = dn_need(ec);
            if (gsb <= avail_gu && dsb <= avail_dn) {
                cfg.e_chunk   = ec;
                cfg.n_slots   = 1;
                cfg.gu_slot_b = gsb;
                cfg.dn_slot_b = dsb;
                return cfg;
            }
            --ec;
        }
    }
    return cfg;
}

SlcChunkCfg compute_slc4_plan(int n_expert, int n_used, int n_embd, int n_ff, int n) noexcept {
    SlcChunkCfg cfg{};
    const int ov = g_slc_min_n_override.load(std::memory_order_acquire);
    const int min_n = (ov >= 0) ? ov : kDefaultSlcMinRows;
    if (n < min_n) return cfg;
    if ((2 * n_ff) >= n_embd) return cfg;
    if (((2 * n_ff) % 64) != 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return cfg;

    const size_t n_ent    = size_t(int64_t(n) * int64_t(n_used));
    const size_t xs_i8_b  = align256(n_ent * size_t(n_embd));
    const size_t xs_s_b   = align256(n_ent * sizeof(float));
    const size_t hs_b     = align256(n_ent * size_t(n_ff));
    const size_t hs_s_b   = align256(n_ent * sizeof(float));
    const size_t ye_h_b   = align256(n_ent * size_t(n_embd) * sizeof(uint16_t));
    const size_t gu_h_b   = align256(n_ent * size_t(2 * n_ff) * sizeof(uint16_t));
    const size_t avail_gu = hs_b + hs_s_b + ((ye_h_b > gu_h_b) ? (ye_h_b - gu_h_b) : 0ULL);
    const size_t avail_dn = xs_i8_b + xs_s_b;

    auto gu_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(2 * n_ff) * size_t(n_embd)) +
               align256(size_t(ec) * size_t(2 * n_ff) * sizeof(float));
    };
    auto dn_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(n_embd) * size_t(n_ff)) +
               align256(size_t(ec) * size_t(n_embd) * sizeof(float));
    };

    // 1. Prefer ping-pong double-buffered (n_slots = 2) so DQ(c+1) overlaps concurrently with GEMM(c).
    constexpr int kMaxSlc4DoubleChunk = 16;
    for (int ec = std::min(kMaxSlc4DoubleChunk, n_expert); ec >= 1; --ec) {
        const size_t gsb = gu_need(ec);
        const size_t dsb = dn_need(ec);
        if (2ULL * gsb <= avail_gu && 2ULL * dsb <= avail_dn) {
            cfg.e_chunk   = ec;
            cfg.n_slots   = 2;
            cfg.gu_slot_b = gsb;
            cfg.dn_slot_b = dsb;
            return cfg;
        }
    }

    // 2. Fallback to single-buffered (n_slots = 1) when only 1 slot fits (e.g. small test chunks).
    constexpr int kMaxSlc4SingleChunk = 16;
    for (int ec = std::min(kMaxSlc4SingleChunk, n_expert); ec >= 1; --ec) {
        const size_t gsb = gu_need(ec);
        const size_t dsb = dn_need(ec);
        if (gsb <= avail_gu && dsb <= avail_dn) {
            cfg.e_chunk   = ec;
            cfg.n_slots   = 1;
            cfg.gu_slot_b = gsb;
            cfg.dn_slot_b = dsb;
            return cfg;
        }
    }
    return cfg;
}

ChunkLayout compute_layout(int mode, int n_expert, int n_used, int n_embd, int n_ff, int n,
                           bool has_xn_h_pre) noexcept {
    ChunkLayout l{};
    l.n_ent = uint32_t(int64_t(n) * int64_t(n_used));
    l.block_th = 256u;
    l.n_blocks = (l.n_ent + l.block_th - 1u) / l.block_th;
    const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), l.n_ent);
    l.max_tiles = act_exp_max + l.n_ent / 128u + 1u;

    if (mode == 3) {
        l.slc = compute_slc_plan(n_expert, n_used, n_embd, n_ff, n);
        l.eff_mode = (l.slc.e_chunk >= 1) ? 3 : 2;
    } else if (mode == 4) {
        l.slc = compute_slc4_plan(n_expert, n_used, n_embd, n_ff, n);
        l.eff_mode = (l.slc.e_chunk >= 1) ? 4 : 2;
    } else {
        l.eff_mode = mode;
    }

    if (l.eff_mode == 4) {
        l.block_th = (l.n_ent >= 512u) ? 512u : 256u;
        l.n_blocks = (l.n_ent + l.block_th - 1u) / l.block_th;
        l.max_tiles = act_exp_max + l.n_ent / 64u + 1u;
    }

    l.bcnt_b  = align256(size_t(l.n_blocks) * size_t(n_expert) * sizeof(uint32_t));
    l.boff_b  = l.bcnt_b;
    l.eoff_b  = align256(size_t(n_expert) * sizeof(uint32_t));
    l.tiles_b = align256(size_t(l.max_tiles) * 4ULL * sizeof(int32_t));
    l.meta_b  = 256ULL;
    l.stok_b  = align256(size_t(l.n_ent) * sizeof(int32_t));
    l.pos_b   = align256(size_t(l.n_ent) * sizeof(int32_t));
    if (l.eff_mode == 3 || l.eff_mode == 4) {
        l.ecnt_b  = align256(size_t(n_expert) * sizeof(uint32_t));
        const size_t cmeta_cnt = (l.eff_mode == 4)
            ? size_t((n_expert + l.slc.e_chunk - 1) / l.slc.e_chunk)
            : size_t(n_expert);
        l.cmeta_b = align256(cmeta_cnt * 2ULL * sizeof(uint32_t));
        l.x_buf_b = align256(size_t(l.n_ent) * size_t(n_embd));
        l.xs_s_b  = align256(size_t(l.n_ent) * sizeof(float));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff));
        l.hs_s_b  = align256(size_t(l.n_ent) * sizeof(float));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
        l.gu_h_b  = align256(size_t(l.n_ent) * size_t(2 * n_ff) * sizeof(uint16_t));
    } else if (l.eff_mode == 2) {
        l.x_buf_b = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff) * sizeof(uint16_t));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
    } else {
        l.x_buf_b = has_xn_h_pre ? 0ULL : align256(size_t(n) * size_t(n_embd) * sizeof(uint16_t));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff) * sizeof(uint16_t));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
    }
    l.total_b = l.bcnt_b + l.boff_b + l.eoff_b + l.ecnt_b + l.tiles_b + l.cmeta_b + l.meta_b +
                l.stok_b + l.pos_b + l.x_buf_b + l.xs_s_b + l.hs_b + l.hs_s_b + l.ye_h_b;
    return l;
}

void run_chunk(uint8_t* base, const ChunkLayout& l,
               const void* const* table, int gu_type, int d_type,
               size_t up_off, size_t down_off, int n_expert, int n_used,
               int n_embd, int n_ff, int n, float clamp_limit,
               const float* xn, const void* xn_h_pre,
               const int32_t* ids, const float* d_wts, float* fo,
               bool add_to_out, bool planar_q6_n8, void* stream) {
    const int mode = l.eff_mode;
    size_t off = 0;
    auto take = [&](size_t sz) -> void* {
        if (sz == 0) return nullptr;
        void* p = base + off;
        off += sz;
        return p;
    };
    void* bcnt    = take(l.bcnt_b);
    void* boff    = take(l.boff_b);
    void* eoff    = take(l.eoff_b);
    void* ecnt    = take(l.ecnt_b);
    void* tiles   = take(l.tiles_b);
    void* cmeta   = take(l.cmeta_b);
    void* meta    = take(l.meta_b);
    void* srt_tok = take(l.stok_b);
    void* pos     = take(l.pos_b);
    void* x_buf   = take(l.x_buf_b);
    void* xs_s    = take(l.xs_s_b);
    void* hs      = take(l.hs_b);
    void* hs_s    = take(l.hs_s_b);
    void* ye_h    = take(l.ye_h_b);

    const auto& src = metal_detail::moe_mpp_a10_source();
    const size_t ids_b = size_t(l.n_ent) * sizeof(int32_t);
    const size_t xn_b  = size_t(n) * size_t(n_embd) * sizeof(float);
    const size_t xnh_b = size_t(n) * size_t(n_embd) * sizeof(uint16_t);
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);

    MoeA10PlanArgs pa{};
    pa.p[0] = ids;
    pa.p[1] = bcnt;
    pa.p[2] = boff;
    pa.p[3] = eoff;
    pa.p[4] = tiles;
    pa.p[5] = meta;
    pa.p[6] = srt_tok;
    pa.p[7] = pos;
    pa.n_ent = l.n_ent;
    pa.topk = uint32_t(n_used);
    pa.n_expert = uint32_t(n_expert);
    pa.n_blocks = l.n_blocks;
    pa.block_th = l.block_th;

    // 1. Histogram
    {
        const void* r[2] = {ids, bcnt};
        const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[2] = {ids_b, l.bcnt_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_hist_v2", pa, stream,
                               {l.n_blocks, 1u, 1u}, l.block_th, {r, 2, true, nullptr, m, sz}, 0, false);
    }
    // 2. Scan (mode=1,2: 5-bucket M_CAP=128; mode=3: expert-grouped SLC chunks M_CAP=128; mode=4: parallel M_CAP=64)
    if (mode == 3) {
        MoeA10PlanSlcArgs psa{};
        psa.p[0] = ids;
        psa.p[1] = bcnt;
        psa.p[2] = boff;
        psa.p[3] = eoff;
        psa.p[4] = tiles;
        psa.p[5] = meta;
        psa.p[6] = srt_tok;
        psa.p[7] = pos;
        psa.p[8] = ecnt;
        psa.p[9] = cmeta;
        psa.n_ent = l.n_ent;
        psa.topk = uint32_t(n_used);
        psa.n_expert = uint32_t(n_expert);
        psa.n_blocks = l.n_blocks;
        psa.block_th = l.block_th;
        psa.e_chunk = uint32_t(l.slc.e_chunk);
        const void* r[7] = {bcnt, boff, eoff, tiles, meta, ecnt, cmeta};
        const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
        const size_t sz[7] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b, l.ecnt_b, l.cmeta_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_slc", psa, stream,
                               {1u, 1u, 1u}, 1024u, {r, 7, true, nullptr, m, sz}, 0, false);
    } else if (mode == 4) {
        MoeA10PlanSlcArgs psa{};
        psa.p[0] = ids;
        psa.p[1] = bcnt;
        psa.p[2] = boff;
        psa.p[3] = eoff;
        psa.p[4] = tiles;
        psa.p[5] = meta;
        psa.p[6] = srt_tok;
        psa.p[7] = pos;
        psa.p[8] = ecnt;
        psa.p[9] = cmeta;
        psa.n_ent = l.n_ent;
        psa.topk = uint32_t(n_used);
        psa.n_expert = uint32_t(n_expert);
        psa.n_blocks = l.n_blocks;
        psa.block_th = l.block_th;
        psa.e_chunk = uint32_t(l.slc.e_chunk);
        const uint32_t scan_th = std::min<uint32_t>(
            1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
        const void* r[7] = {bcnt, boff, eoff, tiles, meta, ecnt, cmeta};
        const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
        const size_t sz[7] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b, l.ecnt_b, l.cmeta_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_slc4", psa, stream,
                               {1u, 1u, 1u}, scan_th, {r, 7, true, nullptr, m, sz}, 0, false);
    } else {
        const uint32_t scan_th = std::min<uint32_t>(
            1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
        const void* r[5] = {bcnt, boff, eoff, tiles, meta};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[5] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_v2", pa, stream,
                               {1u, 1u, 1u}, scan_th, {r, 5, true, nullptr, m, sz}, 0, false);
    }
    // 3. Place exact unpadded srt_tok + pos (no clear_tok needed!)
    {
        const void* r[5] = {ids, boff, eoff, srt_tok, pos};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[5] = {ids_b, l.boff_b, l.eoff_b, l.stok_b, l.pos_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_place_v2", pa, stream,
                               {l.n_blocks, 1u, 1u}, l.block_th, {r, 5, true, nullptr, m, sz}, 0, false);
    }

    const uint32_t gu_row = uint32_t(quant::row_bytes(gu_type, n_embd));
    const uint32_t d_row  = uint32_t(quant::row_bytes(d_type, n_ff));
    const uint64_t est_e  = std::min<uint64_t>(uint64_t(n_expert), uint64_t(l.n_ent));

    if (mode == 3) {
        // 4. Unpadded coalesced per-row INT8 activation gather -> (xs_i8, xs_s)
        {
            const bool from_h16 = (xn_h_pre != nullptr);
            MoeA10CvtI8Args ca{};
            ca.p[0] = meta;
            ca.p[1] = srt_tok;
            ca.p[2] = from_h16 ? xn_h_pre : static_cast<const void*>(xn);
            ca.p[3] = x_buf;
            ca.p[4] = xs_s;
            ca.rows = l.n_ent;
            ca.cols = uint32_t(n_embd);
            const size_t src_b = from_h16 ? xnh_b : xn_b;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * (from_h16 ? 3ULL : 5ULL) +
                                   uint64_t(l.n_ent) * 4ULL;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const void* r[5] = {meta, srt_tok, ca.p[2], x_buf, xs_s};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W};
            const size_t sz[5] = {l.meta_b, l.stok_b, src_b, l.x_buf_b, l.xs_s_b};
            uint32_t gx = l.n_ent;
            uint32_t th = (n_embd <= 2048) ? 128u : 256u;
            if (from_h16 && n_embd == 2048) {
                gx = (l.n_ent + 7u) / 8u;
                th = 256u;
            }
            metal_detail::dispatch(kLibName, src,
                                   from_h16 ? "poly_a10_moe_gather_unpadded_i8_row_h16"
                                            : "poly_a10_moe_gather_unpadded_i8_row_f32",
                                   ca, stream, {gx, 1u, 1u}, th, {r, 5, true, nullptr, m, sz}, 0, false);
        }

        const int e_chunk = l.slc.e_chunk;
        const int n_slots = l.slc.n_slots;
        const int n_chunks = (n_expert + e_chunk - 1) / e_chunk;
        const uint32_t gu_nr = uint32_t(2 * n_ff);
        const uint32_t dn_nr = uint32_t(n_embd);
        uint8_t* gu_h_ptr = static_cast<uint8_t*>(ye_h);
        uint8_t* w_gu_base = gu_h_ptr + l.gu_h_b;
        uint8_t* w_dn_base = static_cast<uint8_t*>(x_buf);
        const std::string dq_gu_kname = std::string("poly_a10_moe_dq_i8_row_gu_") + a10_moe_type_tag(gu_type);
        const std::string dq_dn_kname = planar_q6_n8
            ? std::string("poly_a10_moe_dq_i8_row_dn_q6_K_n8")
            : (std::string("poly_a10_moe_dq_i8_row_dn_") + a10_moe_type_tag(d_type));

        const uint64_t tot_gu_dq_b = (2ULL * uint64_t(gu_row) * uint64_t(n_ff) +
                                      uint64_t(gu_nr) * uint64_t(n_embd) +
                                      uint64_t(gu_nr) * 4ULL) * est_e;
        const uint64_t tot_gu_gemm_b = uint64_t(gu_nr) * uint64_t(n_embd) * est_e +
                                       uint64_t(l.n_ent) * uint64_t(n_embd) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(gu_nr);
        const uint64_t tot_gu_flops = 4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd);

        // 5. SLC-tiled Gate+Up chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap when n_slots == 2.
        auto dispatch_gu_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = gu_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = gu_nr;
            da.nc = uint32_t(n_embd);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_gu_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            const uint32_t gx = (gu_nr + 7u) / 8u;
            metal_detail::dispatch(kLibName, src, dq_gu_kname.c_str(), da, stream,
                                   {gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_gu_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10GemmSlcArgs ga{};
            ga.p[0] = x_buf;
            ga.p[1] = w_i8;
            ga.p[2] = xs_s;
            ga.p[3] = w_s;
            ga.p[4] = gu_h_ptr;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = gu_nr;
            ga.nc = uint32_t(n_embd);
            ga.chunk_idx = uint32_t(c);
            if (prof) {
                const uint64_t b  = (tot_gu_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_gu_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, fl});
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.x_buf_b, w_i8_b, l.xs_s_b, w_s_b, l.gu_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = gu_nr / 64u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, uint32_t(e_count) + l.n_ent / 128u);
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_gemm_i8_slc_gu", ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_gu_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_gemm(c);
                if (c + 1 < n_chunks) dispatch_gu_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_dq(c);
                dispatch_gu_gemm(c);
            }
        }

        // 6. 0-barrier SwiGLU + optional clamp + per-row INT8 quantizer: gu_h -> (hs_i8, hs_s)
        {
            MoeA10SwigluI8Args sa{};
            sa.p[0] = meta;
            sa.p[1] = gu_h_ptr;
            sa.p[2] = hs;
            sa.p[3] = hs_s;
            sa.n_ff = uint32_t(n_ff);
            sa.clamp_limit = clamp_limit;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * (2ULL * uint64_t(gu_nr) + uint64_t(n_ff) + 4ULL);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {l.meta_b, l.gu_h_b, l.hs_b, l.hs_s_b};
            const uint32_t gx = (n_ff == 512) ? ((l.n_ent + 7u) / 8u) : l.n_ent;
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_swiglu_i8_row", sa, stream,
                                   {gx, 1u, 1u}, 256u, {sa.p, 4u, true, nullptr, m, sz}, 0, false);
        }

        const uint64_t tot_dn_dq_b = (uint64_t(d_row) * uint64_t(n_embd) +
                                      uint64_t(dn_nr) * uint64_t(n_ff) +
                                      uint64_t(dn_nr) * 4ULL) * est_e;
        const uint64_t tot_dn_gemm_b = uint64_t(dn_nr) * uint64_t(n_ff) * est_e +
                                       uint64_t(l.n_ent) * uint64_t(n_ff) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(dn_nr);
        const uint64_t tot_dn_flops = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff);
        const uint32_t dn_dq_gx = (n_ff == 512) ? ((dn_nr + 31u) / 32u) : ((dn_nr + 7u) / 8u);

        // 7. SLC-tiled Down chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into dead xs_i8 -> ye_h.
        auto dispatch_dn_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = d_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = dn_nr;
            da.nc = uint32_t(n_ff);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_dn_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            metal_detail::dispatch(kLibName, src, dq_dn_kname.c_str(), da, stream,
                                   {dn_dq_gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_dn_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10GemmSlcArgs ga{};
            ga.p[0] = hs;
            ga.p[1] = w_i8;
            ga.p[2] = hs_s;
            ga.p[3] = w_s;
            ga.p[4] = ye_h;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = dn_nr;
            ga.nc = uint32_t(n_ff);
            ga.chunk_idx = uint32_t(c);
            if (prof) {
                const uint64_t b  = (tot_dn_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_dn_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, fl});
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.hs_b, w_i8_b, l.hs_s_b, w_s_b, l.ye_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = dn_nr / 64u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, uint32_t(e_count) + l.n_ent / 128u);
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_gemm_i8_slc_dn", ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_dn_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_gemm(c);
                if (c + 1 < n_chunks) dispatch_dn_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_dq(c);
                dispatch_dn_gemm(c);
            }
        }
    } else if (mode == 4) {
        // 4. Unpadded coalesced per-row INT8 activation gather -> (xs_i8, xs_s)
        {
            const bool from_h16 = (xn_h_pre != nullptr);
            MoeA10CvtI8Args ca{};
            ca.p[0] = meta;
            ca.p[1] = srt_tok;
            ca.p[2] = from_h16 ? xn_h_pre : static_cast<const void*>(xn);
            ca.p[3] = x_buf;
            ca.p[4] = xs_s;
            ca.rows = l.n_ent;
            ca.cols = uint32_t(n_embd);
            const size_t src_b = from_h16 ? xnh_b : xn_b;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * (from_h16 ? 3ULL : 5ULL) +
                                   uint64_t(l.n_ent) * 4ULL;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const void* r[5] = {meta, srt_tok, ca.p[2], x_buf, xs_s};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W};
            const size_t sz[5] = {l.meta_b, l.stok_b, src_b, l.x_buf_b, l.xs_s_b};
            uint32_t gx = l.n_ent;
            uint32_t th = (n_embd <= 2048) ? 128u : 256u;
            if (from_h16 && n_embd == 2048) {
                gx = (l.n_ent + 7u) / 8u;
                th = 256u;
            }
            metal_detail::dispatch(kLibName, src,
                                   from_h16 ? "poly_a10_moe_gather_unpadded_i8_row_h16"
                                            : "poly_a10_moe_gather_unpadded_i8_row_f32",
                                   ca, stream, {gx, 1u, 1u}, th, {r, 5, true, nullptr, m, sz}, 0, false);
        }

        const int e_chunk = l.slc.e_chunk;
        const int n_slots = l.slc.n_slots;
        const int n_chunks = (n_expert + e_chunk - 1) / e_chunk;
        const uint32_t gu_nr = uint32_t(2 * n_ff);
        const uint32_t dn_nr = uint32_t(n_embd);
        uint8_t* gu_h_ptr = static_cast<uint8_t*>(ye_h) + (l.ye_h_b - l.gu_h_b);
        uint8_t* w_gu_base = static_cast<uint8_t*>(hs);
        uint8_t* w_dn_base = static_cast<uint8_t*>(x_buf);
        const std::string dq_gu_kname = (gu_type == 13)
            ? std::string("poly_a10_moe_dq_i8_row_gu_q5_K_v4")
            : (std::string("poly_a10_moe_dq_i8_row_gu_") + a10_moe_type_tag(gu_type));
        const std::string dq_dn_kname = planar_q6_n8
            ? std::string("poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4")
            : ((d_type == 13)
                ? std::string("poly_a10_moe_dq_i8_row_dn_q5_K_v4")
                : (std::string("poly_a10_moe_dq_i8_row_dn_") + a10_moe_type_tag(d_type)));
        const char* gemm_gu_kname = (n_embd == 2048) ? "poly_a10_moe_gemm_i8_slc4_k2048"
                                  : (n_embd == 512)  ? "poly_a10_moe_gemm_i8_slc4_k512"
                                                     : "poly_a10_moe_gemm_i8_slc4_dyn";
        const char* gemm_dn_kname = (n_ff == 512)  ? "poly_a10_moe_gemm_i8_slc4_k512"
                                  : (n_ff == 2048) ? "poly_a10_moe_gemm_i8_slc4_k2048"
                                                   : "poly_a10_moe_gemm_i8_slc4_dyn";
        auto slc4_gy = [&](int e_count) -> uint32_t {
            const uint32_t est = uint32_t(e_count) +
                uint32_t((uint64_t(l.n_ent) * uint64_t(e_count)) / (uint64_t(n_expert) * 64ULL)) + 16u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, std::max<uint32_t>(32u, est));
            return std::max<uint32_t>(1u, gy);
        };

        const uint64_t tot_gu_dq_b = (2ULL * uint64_t(gu_row) * uint64_t(n_ff) +
                                      uint64_t(gu_nr) * uint64_t(n_embd) +
                                      uint64_t(gu_nr) * 4ULL) * est_e;
        const uint64_t tot_gu_gemm_b = uint64_t(gu_nr) * uint64_t(n_embd) * est_e +
                                       uint64_t(l.n_ent) * uint64_t(n_embd) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(gu_nr);
        const uint64_t tot_gu_flops = 4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd);

        // 5. SLC-hot Gate+Up chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into [hs .. gu_h_ptr) when n_slots == 2.
        auto dispatch_gu_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = gu_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = gu_nr;
            da.nc = uint32_t(n_embd);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_gu_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            const uint32_t gx = (gu_nr + 7u) / 8u;
            metal_detail::dispatch(kLibName, src, dq_gu_kname.c_str(), da, stream,
                                   {gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_gu_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            const uint32_t gy = slc4_gy(e_count);
            MoeA10GemmSlc4Args ga{};
            ga.p[0] = x_buf;
            ga.p[1] = w_i8;
            ga.p[2] = xs_s;
            ga.p[3] = w_s;
            ga.p[4] = gu_h_ptr;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = gu_nr;
            ga.nc = uint32_t(n_embd);
            ga.chunk_idx = uint32_t(c);
            ga.e_begin = uint32_t(e_begin);
            ga.grid_y = gy;
            if (prof) {
                const uint64_t b  = (tot_gu_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_gu_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, fl});
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.x_buf_b, w_i8_b, l.xs_s_b, w_s_b, l.gu_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = gu_nr / 64u;
            metal_detail::dispatch(kLibName, src, gemm_gu_kname, ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_gu_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_gemm(c);
                if (c + 1 < n_chunks) dispatch_gu_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_dq(c);
                dispatch_gu_gemm(c);
            }
        }

        // 6. 0-barrier SwiGLU v4 (fast::exp2, fast_math=false) + optional clamp -> (hs_i8, hs_s)
        {
            MoeA10SwigluI8Args sa{};
            sa.p[0] = meta;
            sa.p[1] = gu_h_ptr;
            sa.p[2] = hs;
            sa.p[3] = hs_s;
            sa.n_ff = uint32_t(n_ff);
            sa.clamp_limit = clamp_limit;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * (2ULL * uint64_t(gu_nr) + uint64_t(n_ff) + 4ULL);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {l.meta_b, l.gu_h_b, l.hs_b, l.hs_s_b};
            const uint32_t gx = (n_ff == 512) ? ((l.n_ent + 7u) / 8u) : l.n_ent;
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_swiglu_i8_row_v4", sa, stream,
                                   {gx, 1u, 1u}, 256u, {sa.p, 4u, true, nullptr, m, sz}, 0, false);
        }

        const uint64_t tot_dn_dq_b = (uint64_t(d_row) * uint64_t(n_embd) +
                                      uint64_t(dn_nr) * uint64_t(n_ff) +
                                      uint64_t(dn_nr) * 4ULL) * est_e;
        const uint64_t tot_dn_gemm_b = uint64_t(dn_nr) * uint64_t(n_ff) * est_e +
                                       uint64_t(l.n_ent) * uint64_t(n_ff) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(dn_nr);
        const uint64_t tot_dn_flops = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff);
        const uint32_t dn_dq_gx = (n_ff == 512) ? ((dn_nr + 31u) / 32u) : ((dn_nr + 7u) / 8u);

        // 7. SLC-hot Down chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into [x_buf .. hs) -> ye_h.
        auto dispatch_dn_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = d_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = dn_nr;
            da.nc = uint32_t(n_ff);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_dn_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            metal_detail::dispatch(kLibName, src, dq_dn_kname.c_str(), da, stream,
                                   {dn_dq_gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_dn_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            const uint32_t gy = slc4_gy(e_count);
            MoeA10GemmSlc4Args ga{};
            ga.p[0] = hs;
            ga.p[1] = w_i8;
            ga.p[2] = hs_s;
            ga.p[3] = w_s;
            ga.p[4] = ye_h;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = dn_nr;
            ga.nc = uint32_t(n_ff);
            ga.chunk_idx = uint32_t(c);
            ga.e_begin = uint32_t(e_begin);
            ga.grid_y = gy;
            if (prof) {
                const uint64_t b  = (tot_dn_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_dn_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, fl});
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.hs_b, w_i8_b, l.hs_s_b, w_s_b, l.ye_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = dn_nr / 64u;
            metal_detail::dispatch(kLibName, src, gemm_dn_kname, ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_dn_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_gemm(c);
                if (c + 1 < n_chunks) dispatch_dn_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_dq(c);
                dispatch_dn_gemm(c);
            }
        }
    } else {
    // 4. Activation frontend:
    //    mode=1: coalesced xn -> xn_h (n rows only; skipped if xn_h_pre != nullptr)
    //    mode=2: unpadded coalesced xn (or xn_h_pre) -> xs_h (exact total_rows = n_ent; skips f32_to_f16)
    const void* gu_x_ptr = nullptr;
    size_t gu_x_bytes = 0;
    if (mode == 2) {
        const bool from_h16 = (xn_h_pre != nullptr);
        MoeA10CvtArgs ca{};
        ca.p[0] = meta;
        ca.p[1] = srt_tok;
        ca.p[2] = from_h16 ? xn_h_pre : static_cast<const void*>(xn);
        ca.p[3] = x_buf;
        ca.rows = l.n_ent;
        ca.cols = uint32_t(n_embd);
        const size_t src_b = from_h16 ? xnh_b : xn_b;
        if (prof) {
            const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * (from_h16 ? 4ULL : 6ULL);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, b, 0ULL});
        }
        const void* r[4] = {meta, srt_tok, ca.p[2], x_buf};
        const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[4] = {l.meta_b, l.stok_b, src_b, l.x_buf_b};
        metal_detail::dispatch(kLibName, src,
                               from_h16 ? "poly_a10_moe_gather_unpadded_h16" : "poly_a10_moe_gather_unpadded_f16",
                               ca, stream, {l.n_ent, 1u, 1u}, 256u, {r, 4, true, nullptr, m, sz}, 0, false);
        gu_x_ptr = x_buf;
        gu_x_bytes = l.x_buf_b;
    } else if (xn_h_pre != nullptr) {
        gu_x_ptr = xn_h_pre;
        gu_x_bytes = xnh_b;
    } else {
        MoeA10CvtArgs ca{};
        ca.p[0] = xn;
        ca.p[1] = x_buf;
        ca.rows = uint32_t(n);
        ca.cols = uint32_t(n_embd);
        if (prof) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                        uint64_t(xn_b + xnh_b), 0ULL});
        }
        const void* r[2] = {xn, x_buf};
        const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[2] = {xn_b, l.x_buf_b};
        const uint64_t total4 = (uint64_t(n) * uint64_t(n_embd)) >> 2ULL;
        const uint32_t gx = uint32_t((total4 + 255ULL) / 256ULL);
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_f32_to_f16", ca, stream,
                               {gx, 1u, 1u}, 256u, {r, 2, true, nullptr, m, sz}, 0, false);
        gu_x_ptr = x_buf;
        gu_x_bytes = l.x_buf_b;
    }

    // 5. Fused Gate + Up + SwiGLU -> HS (FP16), 8 x execution_simdgroup (256 th/TG, 4 th/row, M_CAP=128)
    {
        MoeA10MppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = gu_x_ptr;
        ma.p[2] = hs;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = (mode == 1) ? srt_tok : nullptr;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t b = 2ULL * uint64_t(gu_row) * uint64_t(n_ff) * est_e +
                               2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) +
                               2ULL * uint64_t(l.n_ent) * uint64_t(n_ff);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd)});
        }
        const gpu::metal::Access m[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[6] = {
            size_t(n_expert) * sizeof(void*), gu_x_bytes, l.hs_b,
            l.tiles_b, l.meta_b, l.stok_b};
        const std::string kname = std::string(mode == 2 ? "poly_a10_moe_gu_f16_dev_" : "poly_a10_moe_gu_f16_tg_") +
                                  a10_moe_type_tag(gu_type);
        const uint32_t gx = uint32_t(n_ff / 64);
        metal_detail::dispatch(kLibName, src, kname.c_str(), ma, stream,
                               {gx, l.max_tiles, 1u}, 256u,
                               {ma.p, mode == 1 ? 6u : 5u, true, table, m, sz, true}, 0, true);
    }

    // 6. Down projection -> FP16 YE_h: 8 x execution_simdgroup dev x tg (8 KiB TGSM = 4 TGs/core, 256 th/TG, M_CAP=128)
    {
        MoeA10MppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = hs;
        ma.p[2] = ye_h;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = nullptr;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t b = uint64_t(d_row) * uint64_t(n_embd) * est_e +
                               2ULL * uint64_t(l.n_ent) * uint64_t(n_ff) +
                               2ULL * uint64_t(l.n_ent) * uint64_t(n_embd);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff)});
        }
        const gpu::metal::Access m[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[5] = {
            size_t(n_expert) * sizeof(void*), l.hs_b, l.ye_h_b,
            l.tiles_b, l.meta_b};
        const std::string kname = planar_q6_n8
            ? std::string("poly_a10_moe_down_f16_q6_K_n8")
            : (std::string("poly_a10_moe_down_f16_") + a10_moe_type_tag(d_type));
        const uint32_t gx = uint32_t(n_embd / 64);
        metal_detail::dispatch(kLibName, src, kname.c_str(), ma, stream,
                               {gx, l.max_tiles, 1u}, 256u,
                               {ma.p, 5u, true, table, m, sz, true}, 0, true);
    }
    }

    // 7. Vectorized deterministic FP16 combine -> fo (+= when add_to_out)
    {
        MoeA10CombineArgs ca{};
        ca.p[0] = ye_h;
        ca.p[1] = pos;
        ca.p[2] = d_wts;
        ca.p[3] = fo;
        ca.n_tok = uint32_t(n);
        ca.n_embd = uint32_t(n_embd);
        ca.topk = uint32_t(n_used);
        ca.add_to_out = add_to_out ? 1u : 0u;
        const size_t wts_b = size_t(l.n_ent) * sizeof(float);
        const size_t fo_b  = size_t(n) * size_t(n_embd) * sizeof(float);
        if (prof) {
            const uint64_t b = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) +
                               (add_to_out ? 8ULL : 4ULL) * uint64_t(n) * uint64_t(n_embd) +
                               8ULL * uint64_t(l.n_ent);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b,
                                        2ULL * uint64_t(n_embd) * uint64_t(l.n_ent)});
        }
        const gpu::metal::Access m[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            add_to_out ? gpu::metal::Access::RW : gpu::metal::Access::W};
        const size_t sz[4] = {l.ye_h_b, l.pos_b, wts_b, fo_b};
        const uint32_t n8 = uint32_t(n_embd >> 3);
        const uint32_t gy = (n8 + 255u) / 256u;
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_combine_f16", ca, stream,
                               {uint32_t(n), gy, 1u}, 256u, {ca.p, 4u, true, nullptr, m, sz}, 0, false);
    }
}

bool execute_mode(int mode, const void* const* table, int gu_type, int d_type,
                  size_t up_off, size_t down_off, int n_expert, int n_used,
                  int n_embd, int n_ff, int n, float clamp_limit,
                  const float* xn, const int32_t* ids,
                  const float* d_wts, float* fo, void* stream,
                  const void* xn_h_pre, bool add_to_out, bool unchunked, bool planar_q6_n8) {
    if (mode != 1 && mode != 2 && mode != 3 && mode != 4) return false;
    if (!table || !ids || !d_wts || !fo || (!xn && !xn_h_pre)) return false;
    if (n < 16 || n_used <= 0) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    if (!a10_moe_shape_fits(gu_type, d_type, n_expert, n_embd, n_ff)) return false;
    if (!a10_moe_off_aligned(gu_type, up_off)) return false;
    if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
        if (mode == 4 ? !moe_mpp_a10_i8_v4_q6_n8_ready()
                      : (mode == 3 ? !moe_mpp_a10_i8_q6_n8_ready() : !moe_mpp_a10_q6_n8_ready())) {
            return false;
        }
    } else if (!a10_moe_off_aligned(d_type, down_off)) {
        return false;
    }
    if (mode == 4 ? !moe_mpp_a10_i8_v4_ready()
                  : (mode == 3 ? !moe_mpp_a10_i8_ready() : !moe_mpp_a10_ready())) {
        return false;
    }

    const int max_by_ent = std::max(1, 65536 / std::max(1, n_used));
    const int max_n = (!unchunked && is_small_mem_mac()) ? std::min(256, max_by_ent) : max_by_ent;
    const int peak_m = std::min(n, max_n);
    const ChunkLayout peak_l = compute_layout(mode, n_expert, n_used, n_embd, n_ff, peak_m, xn_h_pre != nullptr);
    size_t peak_need = peak_l.total_b;
    const int tail_m = (n > max_n) ? (n % max_n) : 0;
    if (tail_m > 0) {
        const ChunkLayout tail_l = compute_layout(mode, n_expert, n_used, n_embd, n_ff, tail_m, xn_h_pre != nullptr);
        peak_need = std::max(peak_need, tail_l.total_b);
    }
    auto scratch_lease = moe_mpp_a10_scratch().ensure_leased(peak_need, stream);
    uint8_t* base = static_cast<uint8_t*>(scratch_lease.ptr);
    if (!base) return false;

    for (int off = 0; off < n; off += max_n) {
        const int m = std::min(max_n, n - off);
        const ChunkLayout cl = (m == peak_m)
            ? peak_l
            : compute_layout(mode, n_expert, n_used, n_embd, n_ff, m, xn_h_pre != nullptr);
        run_chunk(base, cl, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                  n_embd, n_ff, m, clamp_limit,
                  xn ? (xn + size_t(off) * size_t(n_embd)) : nullptr,
                  xn_h_pre ? (static_cast<const uint16_t*>(xn_h_pre) + size_t(off) * size_t(n_embd)) : nullptr,
                  ids + size_t(off) * size_t(n_used),
                  d_wts + size_t(off) * size_t(n_used),
                  fo + size_t(off) * size_t(n_embd),
                  add_to_out, planar_q6_n8, stream);
    }
    return true;
}

}  // namespace

namespace metal_detail {

const std::string& moe_mpp_a10_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_MPP_A10_SOURCE);
    return src;
}

size_t moe_mpp_a10_scratch_allocated_bytes() noexcept {
    return moe_mpp_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void set_moe_mpp_a10_i8_min_n_for_test(int min_n) noexcept {
    g_slc_min_n_override.store(min_n, std::memory_order_release);
}

bool moe_mpp_a10_run_mode(int mode, const void* const* table, int gu_type, int d_type,
                          size_t up_off, size_t down_off, int n_expert, int n_used,
                          int n_embd, int n_ff, int n, float clamp_limit,
                          const float* xn, const int32_t* ids,
                          const float* d_wts, float* fo, void* stream,
                          const void* xn_h_pre, bool add_to_out, bool unchunked, bool planar_q6_n8) {
    return execute_mode(mode, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                        n_embd, n_ff, n, clamp_limit, xn, ids, d_wts, fo, stream,
                        xn_h_pre, add_to_out, unchunked, planar_q6_n8);
}

}  // namespace metal_detail

int metal_moe_mpp_a10_mode() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return 0;
    if (!metal_detail::metal_prefill_a10_enabled()) return 0;
    const int ov = g_override_mode.load(std::memory_order_acquire);
    int want = (ov >= 0) ? ov : env_prefill_a10_moe_mode();
    if (want < 0) want = kDefaultActiveMode;
    if (want == 1 || want == 2) return moe_mpp_a10_ready() ? want : 0;
    if (want == 3) return moe_mpp_a10_i8_ready() ? 3 : 0;
    if (want == 4) return moe_mpp_a10_i8_v4_ready() ? 4 : 0;
    return 0;
}

bool metal_moe_mpp_a10_enabled() noexcept {
    return metal_moe_mpp_a10_mode() > 0;
}

void metal_moe_mpp_a10_set_override(int mode) noexcept {
    g_override_mode.store(mode, std::memory_order_release);
}

bool metal_moe_mpp_a10_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff,
                                 bool planar_q6_n8) noexcept {
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return false;
    if (planar_q6_n8) {
        if (d_type != 14) return false;
        if (mode == 4 ? !moe_mpp_a10_i8_v4_q6_n8_ready()
                      : (mode == 3 ? !moe_mpp_a10_i8_q6_n8_ready() : !moe_mpp_a10_q6_n8_ready())) {
            return false;
        }
    }
    return a10_moe_shape_fits(gu_type, d_type, n_expert, n_embd, n_ff);
}

void warm_moe_mpp_a10_pipelines() {
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return;
    const auto& src = metal_detail::moe_mpp_a10_source();
    std::string err;
    if (mode == 4) {
        for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_slc4",
                              "poly_a10_moe_plan_scan_v2", "poly_a10_moe_plan_place_v2",
                              "poly_a10_moe_combine_f16",
                              "poly_a10_moe_gather_unpadded_i8_row_f32",
                              "poly_a10_moe_gather_unpadded_i8_row_h16",
                              "poly_a10_moe_swiglu_i8_row_v4",
                              "poly_a10_moe_gather_unpadded_f16",
                              "poly_a10_moe_gather_unpadded_h16"}) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
        }
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_k512", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_k2048", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_dyn", err, true);
        for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
            const bool is_q5 = (std::string_view(t) == "q5_K");
            const std::string dq_gu = is_q5 ? std::string("poly_a10_moe_dq_i8_row_gu_q5_K_v4")
                                            : (std::string("poly_a10_moe_dq_i8_row_gu_") + t);
            const std::string dq_dn = is_q5 ? std::string("poly_a10_moe_dq_i8_row_dn_q5_K_v4")
                                            : (std::string("poly_a10_moe_dq_i8_row_dn_") + t);
            const std::string fb_gu = std::string("poly_a10_moe_gu_f16_dev_") + t;
            const std::string fb_dn = std::string("poly_a10_moe_down_f16_") + t;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_gu.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_dn.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_gu.c_str(), err, true);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_dn.c_str(), err, true);
        }
        if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4", err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
        }
        return;
    }
    if (mode == 3) {
        for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_slc",
                              "poly_a10_moe_plan_scan_v2", "poly_a10_moe_plan_place_v2",
                              "poly_a10_moe_combine_f16",
                              "poly_a10_moe_gather_unpadded_i8_row_f32",
                              "poly_a10_moe_gather_unpadded_i8_row_h16",
                              "poly_a10_moe_swiglu_i8_row",
                              "poly_a10_moe_gather_unpadded_f16",
                              "poly_a10_moe_gather_unpadded_h16"}) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
        }
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc_gu", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc_dn", err, true);
        for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
            const std::string dq_gu = std::string("poly_a10_moe_dq_i8_row_gu_") + t;
            const std::string dq_dn = std::string("poly_a10_moe_dq_i8_row_dn_") + t;
            const std::string fb_gu = std::string("poly_a10_moe_gu_f16_dev_") + t;
            const std::string fb_dn = std::string("poly_a10_moe_down_f16_") + t;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_gu.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_dn.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_gu.c_str(), err, true);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_dn.c_str(), err, true);
        }
        if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8", err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
        }
        return;
    }
    for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_v2",
                          "poly_a10_moe_plan_place_v2", "poly_a10_moe_combine_f16"}) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
    }
    if (mode == 2) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gather_unpadded_f16", err, false);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gather_unpadded_h16", err, false);
    } else {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_f32_to_f16", err, false);
    }
    const char* gu_pfx = (mode == 2) ? "poly_a10_moe_gu_f16_dev_" : "poly_a10_moe_gu_f16_tg_";
    for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
        const std::string gu_k = std::string(gu_pfx) + t;
        const std::string dn_k = std::string("poly_a10_moe_down_f16_") + t;
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), gu_k.c_str(), err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dn_k.c_str(), err, true);
    }
    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
    }
}

void metal_moe_mpp_a10_release_scratch(void* stream) noexcept {
    moe_mpp_a10_scratch().release(stream);
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 3 || mode == 4 ||
        metal_detail::dense_i8_splitk_small_n_enabled() ||
        metal_gr_prefill_i8_enabled()) {
        metal_detail::dq_store_release_uncaptured(stream);
    }
}

bool metal_moe_mpp_a10_run(const void* const* table, int gu_type, int d_type,
                           size_t up_off, size_t down_off, int n_expert, int n_used,
                           int n_embd, int n_ff, int n, float clamp_limit,
                           const float* xn, const int32_t* ids,
                           const float* d_wts, float* fo, void* stream,
                           const void* xn_h_pre, bool add_to_out, bool planar_q6_n8) {
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return false;
    return execute_mode(mode, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                        n_embd, n_ff, n, clamp_limit, xn, ids, d_wts, fo, stream,
                        xn_h_pre, add_to_out, /*unchunked=*/false, planar_q6_n8);
}

}  // namespace strata::poly
