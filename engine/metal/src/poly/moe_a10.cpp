// metal/src/poly/moe_a10.cpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K) using
// descending-m GPU group sort, direct FP16 input read (optional legacy gather rollback),
// unified Dual-SG COOP_K4 gate+up+SwiGLU->FP16 with 0-TGSM native half4 m==1 path, and
// wide K_SG=2 COOP_K4 down->FP32 (16/32/64 cols/TG) with m==1 path.
#include "moe_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "repack.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_a10";
constexpr size_t kXGrpBytes = 128ULL * 4096ULL * 2ULL;  // 1 MiB (allocated lazily only when NOGATHER=0)
constexpr size_t kMidBytes  = 128ULL * 2048ULL * 2ULL;  // 512 KiB (e.g. rr<=256, n_ff_exp<=1024 or rr<=128, n_ff_exp<=2048)

std::atomic<int> g_override_moe_a10_nogather{-1};
std::atomic<int> g_override_moe_a10_dn_wide{-1};

int normalize_dn_wide(int v) noexcept {
    if (v == 32) return 32;
    if (v == 64) return 64;
    return 16;
}

const char* moe_a10_type_tag(int type) noexcept {
    switch (type) {
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    default: return nullptr;
    }
}

bool moe_a10_offset_aligned(int type, uint64_t off) noexcept {
    return (type == 14) ? ((off & 1ULL) == 0ULL) : ((off & 7ULL) == 0ULL);
}

bool metal_moe_a10_gu_m2r_enabled() noexcept {
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_MOE_A10_GU_M2R") == 1;
    }();
    return env_on;
}

struct MoeA10GroupArgs {
    const void* p[2]{};
    int32_t count = 0;
    int32_t pad = 0;
};
static_assert(sizeof(MoeA10GroupArgs) == 24);

struct MoeA10GatherArgs {
    const void* p[3]{};
    int32_t ni = 0;
    int32_t count = 0;
    int32_t n_used = 8;
    int32_t pad = 0;
};
static_assert(sizeof(MoeA10GatherArgs) == 40);

struct MoeA10Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t w_off = 0;
    uint64_t up_off = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t n_groups_cap = 0;
    int32_t n_used = 8;
};
static_assert(sizeof(MoeA10Args) == 72);

// Fixed, non-aliasing, process-lifetime device scratch (512 KiB mid_h by default; +1.0 MiB x_grp_h
// lazily allocated only if the legacy gather_x_f16 path is invoked; 0 bytes on non-Apple10 or disabled).
// Never calls free_device() during execution or Metal ICB graph capture.
struct MoeA10Scratch {
    std::mutex mu;
    void* x_grp_h = nullptr;
    void* mid_h = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> mid_ready{false};
    std::atomic<bool> xgrp_ready{false};
    bool mid_failed = false;
    bool xgrp_failed = false;

    ~MoeA10Scratch() {
        if (x_grp_h || mid_h) {
            gpu::device_synchronize();
            if (x_grp_h) gpu::free_device(x_grp_h);
            if (mid_h) gpu::free_device(mid_h);
        }
    }

    bool ensure_mid(void* stream = nullptr) {
        if (mid_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (mid_ready.load(std::memory_order_relaxed)) return true;
        if (mid_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_mid = nullptr;
        if (gpu::malloc_device_raw(&p_mid, kMidBytes) != gpu::kSuccess) {
            mid_failed = true;
            return false;
        }
        mid_h = p_mid;
        alloc_bytes.fetch_add(kMidBytes, std::memory_order_relaxed);
        mid_ready.store(true, std::memory_order_release);
        return true;
    }

    bool ensure_xgrp(void* stream = nullptr) {
        if (xgrp_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (xgrp_ready.load(std::memory_order_relaxed)) return true;
        if (xgrp_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_xgrp = nullptr;
        if (gpu::malloc_device_raw(&p_xgrp, kXGrpBytes) != gpu::kSuccess) {
            xgrp_failed = true;
            return false;
        }
        x_grp_h = p_xgrp;
        alloc_bytes.fetch_add(kXGrpBytes, std::memory_order_relaxed);
        xgrp_ready.store(true, std::memory_order_release);
        return true;
    }

    bool ensure(bool need_xgrp = false, void* stream = nullptr) {
        if (!ensure_mid(stream)) return false;
        if (need_xgrp && !ensure_xgrp(stream)) return false;
        return true;
    }
};

MoeA10Scratch& moe_a10_scratch() {
    static MoeA10Scratch s;
    return s;
}

bool moe_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_direct_q4_K", err) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dn_w32_q4_K", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& moe_a10_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_SOURCE);
    return src;
}

size_t moe_a10_scratch_allocated_bytes() noexcept {
    return moe_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void metal_moe_a10_set_nogather_override(int v) noexcept {
    g_override_moe_a10_nogather.store(v, std::memory_order_relaxed);
}

void metal_moe_a10_set_dn_wide_override(int v) noexcept {
    g_override_moe_a10_dn_wide.store(v, std::memory_order_relaxed);
}

bool moe_a10_nogather_enabled() noexcept {
    const int ov = g_override_moe_a10_nogather.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return parse_optional_bool_env("STRATA_METAL_MOE_A10_NOGATHER") != 0;
    }();
    return env_on;
}

int moe_a10_dn_wide_cols() noexcept {
    const int ov = g_override_moe_a10_dn_wide.load(std::memory_order_relaxed);
    if (ov >= 0) return normalize_dn_wide(ov);
    static const int env_cols = [] {
        const char* raw = std::getenv("STRATA_METAL_MOE_A10_DN_WIDE");
        if (!raw || !raw[0]) return 16;
        char* end = nullptr;
        const long val = std::strtol(raw, &end, 10);
        if (end == raw) return 16;
        return normalize_dn_wide(int(val));
    }();
    return env_cols;
}

void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream) {
    if (!ids || !group_buf || count <= 0 || count > 256) return;
    MoeA10GroupArgs a{};
    a.p[0] = ids;
    a.p[1] = group_buf;
    a.count = count;

    const size_t ids_b = 4ULL * size_t(count);
    const size_t grp_b = kernels::kMmvqIdsGroupBytes;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, uint64_t(ids_b + grp_b), 0ULL});
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {ids_b, grp_b};
    dispatch(kLibName, moe_a10_source(), "poly_a10_moe_group_sort_desc", a, stream,
             {1u, 1u, 1u}, 256u, {a.p, 2u, true, nullptr, modes, sizes});
}

void moe_a10_gather_x_f16_raw(const void* x_h, const void* group_buf, void* x_grp_h,
                              int n_tok, int count, int n_embd, int n_used, void* stream) {
    if (!x_h || !group_buf || !x_grp_h || n_tok <= 0 || count <= 0 || count > 256 ||
        n_embd <= 0 || (n_embd % 8) != 0 || n_used <= 0) {
        return;
    }
    MoeA10GatherArgs a{};
    a.p[0] = x_h;
    a.p[1] = group_buf;
    a.p[2] = x_grp_h;
    a.ni = n_embd;
    a.count = count;
    a.n_used = n_used;

    const size_t x_b = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t grp_b = kernels::kMmvqIdsGroupBytes;
    const size_t xgrp_b = size_t(count) * size_t(n_embd) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, uint64_t(2ULL * xgrp_b + grp_b), 0ULL});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {x_b, grp_b, xgrp_b};
    dispatch(kLibName, moe_a10_source(), "poly_a10_moe_gather_x_f16", a, stream,
             {uint32_t(count), 1u, 1u}, 256u, {a.p, 3u, true, nullptr, modes, sizes});
}

bool moe_a10_gu_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                    const void* group_buf, const void* x_grp_h, void* mid_h,
                    int n_embd, int n_ff_exp, int count, int n_used, void* stream) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = moe_a10_type_tag(gu_type);
    if (!tag || !table || !group_buf || !x_grp_h || !mid_h) return false;
    if (count <= 0 || count > 256 || n_used < 1) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 1) return false;
    if (!moe_a10_offset_aligned(gu_type, gate_off) || !moe_a10_offset_aligned(gu_type, up_off)) return false;

    const uint64_t row_bytes = quant::row_bytes(gu_type, n_embd);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = x_grp_h;
    a.p[3] = mid_h;
    a.row_bytes = row_bytes;
    a.w_off = gate_off;
    a.up_off = up_off;
    a.ni = n_embd;
    a.no = n_ff_exp;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t xgrp_b = size_t(count) * size_t(n_embd) * 2ULL;
    const size_t mid_b  = size_t(count) * size_t(n_ff_exp) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t w_b = 2ULL * row_bytes * uint64_t(n_ff_exp) * uint64_t(count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    w_b + uint64_t(xgrp_b) + uint64_t(mid_b),
                                    4ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, xgrp_b, mid_b};

    char kname[48];
    std::snprintf(kname, sizeof kname, "poly_a10_moe_gu_%s", tag);
    dispatch(kLibName, moe_a10_source(), kname, a, stream,
             {uint32_t((n_ff_exp + 15) / 16), uint32_t(count), 1u}, 256u,
             {a.p, 4u, true, table, modes, sizes, true});
    return true;
}

bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = moe_a10_type_tag(gu_type);
    if (!tag || !table || !group_buf || !x_h || !mid_h) return false;
    if (n_tok <= 0 || count <= 0 || count > 256 || n_used < 1 || int64_t(count) > int64_t(n_tok) * int64_t(n_used)) {
        return false;
    }
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 1) return false;
    if (!moe_a10_offset_aligned(gu_type, gate_off) || !moe_a10_offset_aligned(gu_type, up_off)) return false;

    const uint64_t row_bytes = quant::row_bytes(gu_type, n_embd);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = x_h;
    a.p[3] = mid_h;
    a.row_bytes = row_bytes;
    a.w_off = gate_off;
    a.up_off = up_off;
    a.ni = n_embd;
    a.no = n_ff_exp;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t x_b   = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t w_b = 2ULL * row_bytes * uint64_t(n_ff_exp) * uint64_t(count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    w_b + uint64_t(x_b) + uint64_t(mid_b),
                                    4ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, x_b, mid_b};

    char kname[48];
    std::snprintf(kname, sizeof kname,
                  metal_moe_a10_gu_m2r_enabled() ? "poly_a10_moe_gu_direct_m2r_%s" : "poly_a10_moe_gu_direct_%s",
                  tag);
    dispatch(kLibName, moe_a10_source(), kname, a, stream,
             {uint32_t((n_ff_exp + 15) / 16), uint32_t(count), 1u}, 256u,
             {a.p, 4u, true, table, modes, sizes, true});
    return true;
}

bool moe_a10_down_wide_raw(int d_type, const void* const* table, uint64_t down_off,
                           const void* group_buf, const void* mid_h, float* d_out,
                           int n_ff_exp, int n_embd, int count, int n_used, int wide_cols, void* stream,
                           bool planar_q6_n8) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = moe_a10_type_tag(d_type);
    if (!tag || !table || !group_buf || !mid_h || !d_out) return false;
    if (count <= 0 || count > 256 || n_used < 1) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 1) return false;
    if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
    } else if (!moe_a10_offset_aligned(d_type, down_off)) {
        return false;
    }

    const int cols = normalize_dn_wide(wide_cols);
    const int nw = cols / 16;
    const uint64_t row_bytes = quant::row_bytes(d_type, n_ff_exp);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = mid_h;
    a.p[3] = d_out;
    a.row_bytes = row_bytes;
    a.w_off = down_off;
    a.up_off = 0ULL;
    a.ni = n_ff_exp;
    a.no = n_embd;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t w_b = row_bytes * uint64_t(n_embd) * uint64_t(count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    w_b + uint64_t(mid_b) + uint64_t(out_b),
                                    2ULL * uint64_t(count) * uint64_t(n_ff_exp) * uint64_t(n_embd)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, mid_b, out_b};

    char kname[64];
    if (planar_q6_n8) {
        if (nw == 1)      std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_n8_q6_K");
        else if (nw == 2) std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_n8_w32_q6_K");
        else              std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_n8_w64_q6_K");
    } else {
        if (nw == 1)      std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_%s", tag);
        else if (nw == 2) std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_w32_%s", tag);
        else              std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_w64_%s", tag);
    }
    dispatch(kLibName, moe_a10_source(), kname, a, stream,
             {uint32_t((n_embd + cols - 1) / cols), uint32_t(count), 1u}, uint32_t(nw * 64),
             {a.p, 4u, true, table, modes, sizes, true});
    return true;
}

bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8) {
    return moe_a10_down_wide_raw(d_type, table, down_off, group_buf, mid_h, d_out,
                                 n_ff_exp, n_embd, count, n_used, moe_a10_dn_wide_cols(), stream,
                                 planar_q6_n8);
}

}  // namespace metal_detail

bool metal_moe_a10_enabled() noexcept {
    if (!metal_dense_a10_enabled()) return false;
    return moe_a10_ready();
}

void warm_moe_a10_pipelines() {
    if (!metal_moe_a10_enabled()) return;
    static const bool warmed_pipes = [] {
        const auto& src = metal_detail::moe_a10_source();
        std::string err;
        static constexpr const char* kKernels[] = {
            "poly_a10_moe_group_sort_desc",
            "poly_a10_moe_gather_x_f16",
            "poly_a10_moe_gu_q4_K",
            "poly_a10_moe_gu_q5_K",
            "poly_a10_moe_gu_q6_K",
            "poly_a10_moe_gu_direct_q4_K",
            "poly_a10_moe_gu_direct_q5_K",
            "poly_a10_moe_gu_direct_q6_K",
            "poly_a10_moe_dn_q4_K",
            "poly_a10_moe_dn_q5_K",
            "poly_a10_moe_dn_q6_K",
            "poly_a10_moe_dn_w32_q4_K",
            "poly_a10_moe_dn_w32_q5_K",
            "poly_a10_moe_dn_w32_q6_K",
            "poly_a10_moe_dn_w64_q4_K",
            "poly_a10_moe_dn_w64_q5_K",
            "poly_a10_moe_dn_w64_q6_K",
        };
        for (const char* k : kKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        return true;
    }();
    (void) warmed_pipes;
    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        static const bool warmed_n8 = [] {
            const auto& src = metal_detail::moe_a10_source();
            std::string err;
            for (const char* k : {"poly_a10_moe_dn_n8_q6_K",
                                  "poly_a10_moe_dn_n8_w32_q6_K",
                                  "poly_a10_moe_dn_n8_w64_q6_K"}) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
            return true;
        }();
        (void) warmed_n8;
    }
    if (metal_moe_a10_gu_m2r_enabled()) {
        static const bool warmed_gu_m2r = [] {
            const auto& src = metal_detail::moe_a10_source();
            std::string err;
            for (const char* k : {"poly_a10_moe_gu_direct_m2r_q4_K",
                                  "poly_a10_moe_gu_direct_m2r_q5_K",
                                  "poly_a10_moe_gu_direct_m2r_q6_K"}) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
            }
            return true;
        }();
        (void) warmed_gu_m2r;
    }
    (void) moe_a10_scratch().ensure(!metal_detail::moe_a10_nogather_enabled());
}

bool metal_moe_a10_fits(int gu_type, int d_type, int n_embd, int n_ff_exp, int n_tok, int n_used) noexcept {
    if (!metal_moe_a10_enabled()) return false;
    if (!moe_a10_type_tag(gu_type) || !moe_a10_type_tag(d_type)) return false;
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (!metal_detail::moe_a10_nogather_enabled() && uint64_t(rr) * uint64_t(n_embd) * 2ULL > kXGrpBytes) {
        return false;
    }
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    return true;
}

void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream) {
    if (!metal_moe_a10_enabled()) return;
    metal_detail::moe_a10_group_sort_desc_raw(ids, count, group_buf, stream);
}

bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream) {
    if (!metal_moe_a10_enabled() || !moe_a10_type_tag(gu_type)) return false;
    if (!table || !group_buf || !x_h || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (!moe_a10_offset_aligned(gu_type, up_off)) return false;

    auto& sc = moe_a10_scratch();
    if (metal_detail::moe_a10_nogather_enabled()) {
        if (!sc.ensure(false, stream) || !sc.mid_h) return false;
        return metal_detail::moe_a10_gu_direct_raw(gu_type, table, 0ULL, up_off, group_buf, x_h, sc.mid_h,
                                                   n_embd, n_ff_exp, n_tok, int(rr), n_used, stream);
    }
    if (uint64_t(rr) * uint64_t(n_embd) * 2ULL > kXGrpBytes) return false;
    if (!sc.ensure(true, stream) || !sc.x_grp_h || !sc.mid_h) return false;
    metal_detail::moe_a10_gather_x_f16_raw(x_h, group_buf, sc.x_grp_h, n_tok, int(rr), n_embd, n_used, stream);
    return metal_detail::moe_a10_gu_raw(gu_type, table, 0ULL, up_off, group_buf, sc.x_grp_h, sc.mid_h,
                                        n_embd, n_ff_exp, int(rr), n_used, stream);
}

bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8) {
    if (!metal_moe_a10_enabled() || !moe_a10_type_tag(d_type)) return false;
    if (!table || !group_buf || !d_out || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 256 || (n_embd % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
    } else if (!moe_a10_offset_aligned(d_type, down_off)) {
        return false;
    }

    auto& sc = moe_a10_scratch();
    if (!sc.ensure(false, stream) || !sc.mid_h) return false;
    return metal_detail::moe_a10_down_raw(d_type, table, down_off, group_buf, sc.mid_h, d_out,
                                          n_ff_exp, n_embd, int(rr), n_used, stream, planar_q6_n8);
}

}  // namespace strata::poly
