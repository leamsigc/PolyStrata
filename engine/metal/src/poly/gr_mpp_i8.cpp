// metal/src/poly/gr_mpp_i8.cpp - Apple10 Metal 4 prefill Gated Residual host launchers & policy gates.
// Zero extra persistent VRAM: reuses Qwen4's existing gr_lo_, gr_lo_inj_, gr_gate_, and mqx_ buffers.
#include "gr_mpp_i8.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gr_mpp_i8";

std::atomic<int> g_override_gr_mpp{-1};
std::atomic<int> g_override_gr_prefill_i8{-1};
std::atomic<int> g_override_gr_prefill_i8_v2{-1};

inline size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

bool gr_mpp_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_mpp_i8_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_f16", err,
                                        /*fast_math=*/true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

static constexpr const char* kI8SafeKernels[] = {
    "poly_a10_gr_norm_half_4s_i8",
    "poly_a10_gr_norm_half_4s_i8_xn",
    "poly_a10_gr_write_norm_half_4s_i8",
    "poly_a10_gr_write_norm_half_4s_i8_xn",
    "poly_a10_gr_split_silu_i8_k256",
    "poly_a10_gr_silu_i8_k256",
    "poly_a10_dequant_q8_0_to_i8_k256",
    "poly_a10_dequant_q8_0_k8_to_i8_k256",
};

bool gr_mpp_i8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_mpp_i8_source();
            for (const char* k : kI8SafeKernels) {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
                if (!p || gpu::metal::max_threads(p) < 256u) return false;
            }
            auto* pmpp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8", err,
                                              /*fast_math=*/true);
            return pmpp != nullptr && gpu::metal::max_threads(pmpp) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gr_mpp_i8_v2_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::gr_mpp_i8_source();
            auto* pmpp = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8_v2", err,
                                              /*fast_math=*/true);
            return pmpp != nullptr && gpu::metal::max_threads(pmpp) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

struct GrMppNorm4sArgs {
    void* r_io = nullptr;
    const void* block_out = nullptr;
    const void* prev_inj = nullptr;
    const void* w_norm = nullptr;
    void* xn_out = nullptr;
    void* mq_out = nullptr;
    void* inv_out = nullptr;
    int32_t n_embd = 0;
    int32_t rows = 0;
    float eps = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppNorm4sArgs) == 72);

struct GrMppSiluArgs {
    const void* src = nullptr;
    void* lo_h = nullptr;
    void* out_inj = nullptr;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppSiluArgs) == 40);

struct GrMppDqArgs {
    const void* w_q8 = nullptr;
    void* dst_h = nullptr;
    uint64_t row_bytes = 0;
    int32_t no = 0;
    int32_t ni = 0;
};
static_assert(sizeof(GrMppDqArgs) == 32);

struct GrMppUpArgs {
    void* lo_h = nullptr;
    void* w_up_h = nullptr;
    const void* xn_h = nullptr;
    void* out_mixed = nullptr;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppUpArgs) == 48);

struct GrMppNorm4sI8Args {
    void* r_io = nullptr;
    const void* block_out = nullptr;
    const void* prev_inj = nullptr;
    const void* w_norm = nullptr;
    void* xn_out = nullptr;
    void* mq_out = nullptr;
    void* inv_out = nullptr;
    void* x_i8_out = nullptr;
    void* xs_out = nullptr;
    int32_t n_embd = 0;
    int32_t rows = 0;
    float eps = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppNorm4sI8Args) == 88);

struct GrMppSiluI8Args {
    const void* src = nullptr;
    void* lo_i8 = nullptr;
    void* lo_s = nullptr;
    void* out_inj = nullptr;
    int32_t hc_lr = 0;
    int32_t hc = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppSiluI8Args) == 48);

struct GrMppDqI8Args {
    const void* w_q8 = nullptr;
    void* dst_i8 = nullptr;
    void* dst_s = nullptr;
    uint64_t row_bytes = 0;
    int32_t no = 0;
    int32_t ni = 0;
};
static_assert(sizeof(GrMppDqI8Args) == 40);

struct GrMppUpI8Args {
    void* lo_i8 = nullptr;
    const void* lo_s = nullptr;
    void* w_up_i8 = nullptr;
    const void* w_up_s = nullptr;
    const void* xn_h = nullptr;
    void* out_mixed = nullptr;
    int32_t n_embd = 0;
    int32_t hc_lr = 0;
    int32_t rows = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GrMppUpI8Args) == 64);

void launch_norm_half_4s_i8(bool write_prev, float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* mq, void* x_i8, void* xs,
                            int n_embd, int rows, float eps, void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 || n_embd > 2048) return;
    if (!r || !w_norm || !mq || !x_i8 || !xs) return;
    if (write_prev && (!block_out || !prev_inject)) return;
    const bool no_xn = (inv != nullptr);
    if (!no_xn && !xn) return;

    GrMppNorm4sI8Args a{};
    a.r_io = r;
    a.block_out = write_prev ? block_out : nullptr;
    a.prev_inj = write_prev ? prev_inject : nullptr;
    a.w_norm = w_norm;
    a.xn_out = no_xn ? nullptr : xn;
    a.mq_out = mq;
    a.inv_out = inv;
    a.x_i8_out = x_i8;
    a.xs_out = xs;
    a.n_embd = n_embd;
    a.rows = rows;
    a.eps = eps;

    const size_t hc_rows = size_t(rows) * 4ULL;
    const size_t r_b = 4ULL * hc_rows * size_t(n_embd);
    const size_t bo_b = write_prev ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
    const size_t inj_b = write_prev ? (4ULL * hc_rows) : 0ULL;
    const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
    const size_t xn_b = no_xn ? 0ULL : r_b;
    const size_t mq_b = 2ULL * hc_rows * size_t(n_embd);
    const size_t inv_b = no_xn ? (4ULL * hc_rows) : 0ULL;
    const size_t x_i8_b = hc_rows * size_t(n_embd);
    const size_t xs_b = 4ULL * size_t(rows);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes =
            (write_prev ? (2ULL * r_b + bo_b + inj_b) : r_b) + wn_b + xn_b + mq_b + inv_b + x_i8_b + xs_b;
        const uint64_t flops = (write_prev ? 8ULL : 7ULL) * uint64_t(hc_rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, bytes, flops});
    }

    const void* ptrs[9]{};
    gpu::metal::Access modes[9]{};
    size_t sizes[9]{};
    size_t nres = 0;
    ptrs[nres] = r; modes[nres] = write_prev ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[nres++] = r_b;
    if (write_prev) {
        ptrs[nres] = block_out;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = bo_b;
        ptrs[nres] = prev_inject; modes[nres] = gpu::metal::Access::R; sizes[nres++] = inj_b;
    }
    ptrs[nres] = w_norm; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wn_b;
    if (!no_xn) {
        ptrs[nres] = xn; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xn_b;
    }
    ptrs[nres] = mq; modes[nres] = gpu::metal::Access::W; sizes[nres++] = mq_b;
    if (no_xn) {
        ptrs[nres] = inv; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inv_b;
    }
    ptrs[nres] = x_i8; modes[nres] = gpu::metal::Access::W; sizes[nres++] = x_i8_b;
    ptrs[nres] = xs;   modes[nres] = gpu::metal::Access::W; sizes[nres++] = xs_b;

    const char* kname = write_prev
        ? (no_xn ? "poly_a10_gr_write_norm_half_4s_i8" : "poly_a10_gr_write_norm_half_4s_i8_xn")
        : (no_xn ? "poly_a10_gr_norm_half_4s_i8" : "poly_a10_gr_norm_half_4s_i8_xn");
    metal_detail::dispatch(kLibName, metal_detail::gr_mpp_i8_source(), kname, a, stream,
                           {uint32_t(rows), 1u, 1u}, 256u, {ptrs, nres, true, nullptr, modes, sizes});
}

void launch_norm_half_4s(bool write_prev, bool allow_i8, float* r, const float* block_out, const float* prev_inject,
                         const float* w_norm, float* xn, void* mq,
                         int n_embd, int rows, float eps, void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 || n_embd > 2048) return;
    if (!r || !w_norm || !mq) return;
    if (write_prev && (!block_out || !prev_inject)) return;
    const bool no_xn = (inv != nullptr);
    if (!no_xn && !xn) return;

    if (allow_i8) {
        metal_detail::DenseI8PrequantSlot slot{};
        const int64_t nc = int64_t(4) * int64_t(n_embd);
        if (metal_detail::dense_i8_prepare_prequant_row_x(mq, int64_t(rows), nc, stream, slot)) {
            launch_norm_half_4s_i8(write_prev, r, block_out, prev_inject, w_norm, xn, mq,
                                   slot.x_i8, slot.xs, n_embd, rows, eps, stream, inv);
            metal_detail::dense_i8_commit_prequant_row_x(mq, int64_t(rows), nc, stream, slot);
            return;
        }
    }
    metal_detail::dense_i8_clear_prequant_for_x(mq);

    GrMppNorm4sArgs a{};
    a.r_io = r;
    a.block_out = write_prev ? block_out : nullptr;
    a.prev_inj = write_prev ? prev_inject : nullptr;
    a.w_norm = w_norm;
    a.xn_out = no_xn ? nullptr : xn;
    a.mq_out = mq;
    a.inv_out = inv;
    a.n_embd = n_embd;
    a.rows = rows;
    a.eps = eps;

    const size_t hc_rows = size_t(rows) * 4ULL;
    const size_t r_b = 4ULL * hc_rows * size_t(n_embd);
    const size_t bo_b = write_prev ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
    const size_t inj_b = write_prev ? (4ULL * hc_rows) : 0ULL;
    const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
    const size_t xn_b = no_xn ? 0ULL : r_b;
    const size_t mq_b = 2ULL * hc_rows * size_t(n_embd);
    const size_t inv_b = no_xn ? (4ULL * hc_rows) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = (write_prev ? (2ULL * r_b + bo_b + inj_b) : r_b) + wn_b + xn_b + mq_b + inv_b;
        const uint64_t flops = (write_prev ? 6ULL : 5ULL) * uint64_t(hc_rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, bytes, flops});
    }

    const void* ptrs[7]{};
    gpu::metal::Access modes[7]{};
    size_t sizes[7]{};
    size_t nres = 0;
    ptrs[nres] = r; modes[nres] = write_prev ? gpu::metal::Access::RW : gpu::metal::Access::R; sizes[nres++] = r_b;
    if (write_prev) {
        ptrs[nres] = block_out;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = bo_b;
        ptrs[nres] = prev_inject; modes[nres] = gpu::metal::Access::R; sizes[nres++] = inj_b;
    }
    ptrs[nres] = w_norm; modes[nres] = gpu::metal::Access::R; sizes[nres++] = wn_b;
    if (!no_xn) {
        ptrs[nres] = xn; modes[nres] = gpu::metal::Access::W; sizes[nres++] = xn_b;
    }
    ptrs[nres] = mq; modes[nres] = gpu::metal::Access::W; sizes[nres++] = mq_b;
    if (no_xn) {
        ptrs[nres] = inv; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inv_b;
    }

    const char* kname = write_prev
        ? (no_xn ? "poly_a10_gr_write_norm_half_4s" : "poly_a10_gr_write_norm_half_4s_xn")
        : (no_xn ? "poly_a10_gr_norm_half_4s" : "poly_a10_gr_norm_half_4s_xn");
    metal_detail::dispatch(kLibName, metal_detail::gr_mpp_i8_source(), kname, a, stream,
                           {uint32_t(rows), 1u, 1u}, 256u, {ptrs, nres, true, nullptr, modes, sizes});
}

void launch_silu_h(bool split, const float* src, void* lo_h, float* out_inj,
                   int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0 || hc_lr <= 0 || (hc_lr & 3) != 0 || hc <= 0) return;
    if (!src || !lo_h || static_cast<const void*>(src) == lo_h) return;

    GrMppSiluArgs a{};
    a.src = src;
    a.lo_h = lo_h;
    a.out_inj = split ? out_inj : nullptr;
    a.hc_lr = hc_lr;
    a.hc = hc;
    a.rows = rows;

    const size_t src_b = 4ULL * size_t(rows) * size_t(split ? (hc_lr + hc) : hc_lr);
    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t inj_b = (split && out_inj) ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, uint64_t(src_b + lo_b + inj_b),
                                    4ULL * uint64_t(rows) * uint64_t(hc_lr)});
    }

    const void* ptrs[3]{};
    gpu::metal::Access modes[3]{};
    size_t sizes[3]{};
    size_t nres = 0;
    ptrs[nres] = src;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = src_b;
    ptrs[nres] = lo_h; modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_b;
    if (split && out_inj) {
        ptrs[nres] = out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
    }

    const uint32_t gx = uint32_t((size_t(rows) + 3ULL) / 4ULL);
    metal_detail::dispatch(kLibName, metal_detail::gr_mpp_i8_source(),
                           split ? "poly_a10_gr_split_silu_h" : "poly_a10_gr_silu_h",
                           a, stream, {gx, 1u, 1u}, 256u, {ptrs, nres, true, nullptr, modes, sizes});
}

void launch_silu_i8_k256(bool split, const float* src, void* lo_i8, void* lo_s, float* out_inj,
                         int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0 || hc_lr < 256 || (hc_lr % 256) != 0 || hc <= 0) return;
    if (!src || !lo_i8 || !lo_s || static_cast<const void*>(src) == lo_i8) return;

    GrMppSiluI8Args a{};
    a.src = src;
    a.lo_i8 = lo_i8;
    a.lo_s = lo_s;
    a.out_inj = split ? out_inj : nullptr;
    a.hc_lr = hc_lr;
    a.hc = hc;
    a.rows = rows;

    const size_t ngrp = size_t(hc_lr >> 8);
    const size_t src_b = 4ULL * size_t(rows) * size_t(split ? (hc_lr + hc) : hc_lr);
    const size_t lo_i8_b = size_t(rows) * size_t(hc_lr);
    const size_t lo_s_b = 4ULL * size_t(rows) * ngrp;
    const size_t inj_b = (split && out_inj) ? (4ULL * size_t(rows) * size_t(hc)) : 0ULL;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, uint64_t(src_b + lo_i8_b + lo_s_b + inj_b),
                                    6ULL * uint64_t(rows) * uint64_t(hc_lr)});
    }

    const void* ptrs[4]{};
    gpu::metal::Access modes[4]{};
    size_t sizes[4]{};
    size_t nres = 0;
    ptrs[nres] = src;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = src_b;
    ptrs[nres] = lo_i8; modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_i8_b;
    ptrs[nres] = lo_s;  modes[nres] = gpu::metal::Access::W; sizes[nres++] = lo_s_b;
    if (split && out_inj) {
        ptrs[nres] = out_inj; modes[nres] = gpu::metal::Access::W; sizes[nres++] = inj_b;
    }

    const uint64_t total_grps = uint64_t(rows) * uint64_t(ngrp);
    const uint32_t gx = uint32_t((total_grps + 7ULL) / 8ULL);
    metal_detail::dispatch(kLibName, metal_detail::gr_mpp_i8_source(),
                           split ? "poly_a10_gr_split_silu_i8_k256" : "poly_a10_gr_silu_i8_k256",
                           a, stream, {gx, 1u, 1u}, 256u, {ptrs, nres, true, nullptr, modes, sizes});
}

}  // namespace

namespace metal_detail {

const std::string& gr_mpp_i8_source() {
    static const std::string src = read_source(STRATA_POLY_GR_MPP_I8_SOURCE);
    return src;
}

bool prefill_a10_gr_flag_on() noexcept {
    const int ov = g_override_gr_mpp.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const int v = parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GR");
        return v < 0 ? true : (v != 0);
    }();
    return env_on;
}

bool gr_prefill_i8_flag_on() noexcept {
    const int ov = g_override_gr_prefill_i8.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8") == 1);
    return env_on;
}

bool gr_prefill_i8_v2_flag_on() noexcept {
    const int ov = g_override_gr_prefill_i8_v2.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = (parse_optional_bool_env("STRATA_METAL_GR_PREFILL_I8_V2") == 1);
    return env_on;
}

void gr_mpp_norm_half_4s_raw(const float* r, const float* w_norm, float* xn, void* mq,
                             int n_embd, int rows, float eps, void* stream, float* inv) {
    launch_norm_half_4s(/*write_prev=*/false, /*allow_i8=*/false, const_cast<float*>(r), nullptr, nullptr,
                        w_norm, xn, mq, n_embd, rows, eps, stream, inv);
}

void gr_mpp_write_norm_half_4s_raw(float* r, const float* block_out, const float* prev_inject,
                                   const float* w_norm, float* xn, void* mq,
                                   int n_embd, int rows, float eps, void* stream, float* inv) {
    launch_norm_half_4s(/*write_prev=*/true, /*allow_i8=*/false, r, block_out, prev_inject,
                        w_norm, xn, mq, n_embd, rows, eps, stream, inv);
}

void gr_mpp_norm_half_4s_i8_raw(const float* r, const float* w_norm, float* xn, void* mq,
                                void* x_i8, void* xs, int n_embd, int rows, float eps, void* stream,
                                float* inv) {
    launch_norm_half_4s_i8(/*write_prev=*/false, const_cast<float*>(r), nullptr, nullptr,
                           w_norm, xn, mq, x_i8, xs, n_embd, rows, eps, stream, inv);
}

void gr_mpp_write_norm_half_4s_i8_raw(float* r, const float* block_out, const float* prev_inject,
                                      const float* w_norm, float* xn, void* mq, void* x_i8, void* xs,
                                      int n_embd, int rows, float eps, void* stream, float* inv) {
    launch_norm_half_4s_i8(/*write_prev=*/true, r, block_out, prev_inject,
                           w_norm, xn, mq, x_i8, xs, n_embd, rows, eps, stream, inv);
}

void gr_mpp_split_silu_h_raw(const float* lo_inj, void* lo_h, float* out_inj,
                             int hc_lr, int hc, int rows, void* stream) {
    launch_silu_h(/*split=*/true, lo_inj, lo_h, out_inj, hc_lr, hc, rows, stream);
}

void gr_mpp_silu_h_raw(const float* lo, void* lo_h,
                       int hc_lr, int hc, int rows, void* stream) {
    launch_silu_h(/*split=*/false, lo, lo_h, nullptr, hc_lr, hc, rows, stream);
}

void gr_mpp_dequant_q8_0_to_half_raw(const void* w_q8, void* dst_h, int no, int ni, void* stream) {
    if (!w_q8 || !dst_h || no <= 0 || ni <= 0 || (ni & 31) != 0) return;

    const uint64_t rb = quant::row_bytes(8, ni);
    GrMppDqArgs a{};
    a.w_q8 = w_q8;
    a.dst_h = dst_h;
    a.row_bytes = rb;
    a.no = no;
    a.ni = ni;

    const size_t w_b = size_t(rb) * size_t(no);
    const size_t dst_b = 2ULL * size_t(no) * size_t(ni);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(w_b + dst_b), 0ULL});
    }

    const void* ptrs[2] = {w_q8, dst_h};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {w_b, dst_b};
    const uint64_t total_blks = uint64_t(no) * uint64_t(ni >> 5);
    const uint32_t gx = uint32_t((total_blks + 255ULL) / 256ULL);
    dispatch(kLibName, gr_mpp_i8_source(), "poly_a10_dequant_q8_0_to_half", a, stream,
             {gx, 1u, 1u}, 256u, {ptrs, 2u, true, nullptr, modes, sizes});
}

void gr_mpp_up_gate_mean_f16_raw(const void* lo_h, const void* w_up_h, const void* xn_h,
                                 float* out_mixed, int n_embd, int hc_lr, int rows, void* stream) {
    if (!lo_h || !w_up_h || !xn_h || !out_mixed) return;
    if (rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 || hc_lr <= 0 || (hc_lr & 31) != 0) return;

    GrMppUpArgs a{};
    a.lo_h = const_cast<void*>(lo_h);
    a.w_up_h = const_cast<void*>(w_up_h);
    a.xn_h = xn_h;
    a.out_mixed = out_mixed;
    a.n_embd = n_embd;
    a.hc_lr = hc_lr;
    a.rows = rows;

    const size_t lo_b = 2ULL * size_t(rows) * size_t(hc_lr);
    const size_t w_b = 2ULL * 4ULL * size_t(n_embd) * size_t(hc_lr);
    const size_t xn_b = 2ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t flops = 2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd) * uint64_t(hc_lr);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, uint64_t(lo_b + w_b + xn_b + out_b), flops});
    }

    const void* ptrs[4] = {lo_h, w_up_h, xn_h, out_mixed};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {lo_b, w_b, xn_b, out_b};
    const uint32_t gx = uint32_t((size_t(n_embd) + 63ULL) / 64ULL);
    const uint32_t gy = uint32_t((size_t(rows) + 31ULL) / 32ULL);
    dispatch(kLibName, gr_mpp_i8_source(), "poly_a10_gr_up_gate_mean_mpp_f16", a, stream,
             {gx, gy, 1u}, 128u, {ptrs, 4u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_mpp_split_silu_i8_k256_raw(const float* lo_inj, void* lo_i8, void* lo_s, float* out_inj,
                                   int hc_lr, int hc, int rows, void* stream) {
    launch_silu_i8_k256(/*split=*/true, lo_inj, lo_i8, lo_s, out_inj, hc_lr, hc, rows, stream);
}

void gr_mpp_silu_i8_k256_raw(const float* lo, void* lo_i8, void* lo_s,
                             int hc_lr, int hc, int rows, void* stream) {
    launch_silu_i8_k256(/*split=*/false, lo, lo_i8, lo_s, nullptr, hc_lr, hc, rows, stream);
}

void gr_mpp_dequant_q8_0_to_i8_k256_raw(const void* w_q8, void* dst_i8, void* dst_s,
                                        int no, int ni, void* stream, bool is_k8) {
    if (!w_q8 || !dst_i8 || !dst_s || no <= 0 || ni < 256 || (ni % 256) != 0) return;
    if (is_k8 && (reinterpret_cast<uintptr_t>(w_q8) & 15u) != 0u) return;

    const uint64_t rb = quant::row_bytes(8, ni);
    GrMppDqI8Args a{};
    a.w_q8 = w_q8;
    a.dst_i8 = dst_i8;
    a.dst_s = dst_s;
    a.row_bytes = rb;
    a.no = no;
    a.ni = ni;

    const size_t ngrp = size_t(ni >> 8);
    const size_t w_b = size_t(rb) * size_t(no);
    const size_t dst_i8_b = size_t(no) * size_t(ni);
    const size_t dst_s_b = 4ULL * size_t(no) * ngrp;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(w_b + dst_i8_b + dst_s_b), 0ULL});
    }

    const void* ptrs[3] = {w_q8, dst_i8, dst_s};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {w_b, dst_i8_b, dst_s_b};
    const uint64_t total_grps = uint64_t(no) * uint64_t(ngrp);
    const uint32_t gx = uint32_t((total_grps + 7ULL) / 8ULL);
    const char* kname = is_k8 ? "poly_a10_dequant_q8_0_k8_to_i8_k256" : "poly_a10_dequant_q8_0_to_i8_k256";
    dispatch(kLibName, gr_mpp_i8_source(), kname, a, stream,
             {gx, 1u, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes});
}

void gr_mpp_up_gate_mean_i8_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream) {
    if (!lo_i8 || !lo_s || !w_up_i8 || !w_up_s || !xn_h || !out_mixed) return;
    if (rows <= 0 || n_embd <= 0 || (n_embd & 3) != 0 || hc_lr < 256 || (hc_lr % 256) != 0) return;

    GrMppUpI8Args a{};
    a.lo_i8 = const_cast<void*>(lo_i8);
    a.lo_s = lo_s;
    a.w_up_i8 = const_cast<void*>(w_up_i8);
    a.w_up_s = w_up_s;
    a.xn_h = xn_h;
    a.out_mixed = out_mixed;
    a.n_embd = n_embd;
    a.hc_lr = hc_lr;
    a.rows = rows;

    const size_t ngrp = size_t(hc_lr >> 8);
    const size_t lo_i8_b = size_t(rows) * size_t(hc_lr);
    const size_t lo_s_b = 4ULL * size_t(rows) * ngrp;
    const size_t w_i8_b = 4ULL * size_t(n_embd) * size_t(hc_lr);
    const size_t w_s_b = 4ULL * 4ULL * size_t(n_embd) * ngrp;
    const size_t xn_b = 2ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t flops = 2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd) * uint64_t(hc_lr);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,
                                    uint64_t(lo_i8_b + lo_s_b + w_i8_b + w_s_b + xn_b + out_b), flops});
    }

    const void* ptrs[6] = {lo_i8, lo_s, w_up_i8, w_up_s, xn_h, out_mixed};
    const gpu::metal::Access modes[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[6] = {lo_i8_b, lo_s_b, w_i8_b, w_s_b, xn_b, out_b};
    const uint32_t gx = uint32_t((size_t(n_embd) + 63ULL) / 64ULL);
    const uint32_t gy = uint32_t((size_t(rows) + 63ULL) / 64ULL);
    dispatch(kLibName, gr_mpp_i8_source(), "poly_a10_gr_up_gate_mean_mpp_i8", a, stream,
             {gx, gy, 1u}, 128u, {ptrs, 6u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

void gr_mpp_up_gate_mean_i8_v2_raw(const void* lo_i8, const void* lo_s, const void* w_up_i8, const void* w_up_s,
                                   const void* xn_h, float* out_mixed, int n_embd, int hc_lr, int rows, void* stream) {
    if (!lo_i8 || !lo_s || !w_up_i8 || !w_up_s || !xn_h || !out_mixed) return;
    if (rows <= 0 || n_embd <= 0 || (n_embd & 7) != 0 || hc_lr != 256) return;
    if (((uintptr_t(xn_h) | uintptr_t(w_up_s) | uintptr_t(out_mixed)) & 15u) != 0u) return;

    GrMppUpI8Args a{};
    a.lo_i8 = const_cast<void*>(lo_i8);
    a.lo_s = lo_s;
    a.w_up_i8 = const_cast<void*>(w_up_i8);
    a.w_up_s = w_up_s;
    a.xn_h = xn_h;
    a.out_mixed = out_mixed;
    a.n_embd = n_embd;
    a.hc_lr = hc_lr;
    a.rows = rows;

    const size_t lo_i8_b = size_t(rows) * 256ULL;
    const size_t lo_s_b = 4ULL * size_t(rows);
    const size_t w_i8_b = 4ULL * size_t(n_embd) * 256ULL;
    const size_t w_s_b = 4ULL * 4ULL * size_t(n_embd);
    const size_t xn_b = 2ULL * size_t(rows) * 4ULL * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t flops = 2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd) * 256ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,
                                    uint64_t(lo_i8_b + lo_s_b + w_i8_b + w_s_b + xn_b + out_b), flops});
    }

    const void* ptrs[6] = {lo_i8, lo_s, w_up_i8, w_up_s, xn_h, out_mixed};
    const gpu::metal::Access modes[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[6] = {lo_i8_b, lo_s_b, w_i8_b, w_s_b, xn_b, out_b};
    const uint32_t gx = uint32_t((size_t(n_embd) + 63ULL) / 64ULL);
    const uint32_t gy = uint32_t((size_t(rows) + 63ULL) / 64ULL);
    dispatch(kLibName, gr_mpp_i8_source(), "poly_a10_gr_up_gate_mean_mpp_i8_v2", a, stream,
             {gx, gy, 1u}, 128u, {ptrs, 6u, true, nullptr, modes, sizes}, 0u, /*fast_math=*/true);
}

}  // namespace metal_detail

bool metal_prefill_a10_gr_enabled() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    if (!metal_detail::metal_prefill_a10_enabled()) return false;
    if (!metal_detail::prefill_a10_gr_flag_on()) return false;
    return gr_mpp_ready();
}

void metal_prefill_a10_gr_set_override(int v) noexcept {
    g_override_gr_mpp.store(v, std::memory_order_release);
}

bool metal_gr_prefill_i8_enabled() noexcept {
    if (!metal_prefill_a10_gr_enabled()) return false;
    if (!metal_detail::gr_prefill_i8_flag_on()) return false;
    return gr_mpp_i8_ready();
}

void metal_gr_prefill_i8_set_override(int v) noexcept {
    g_override_gr_prefill_i8.store(v, std::memory_order_release);
}

bool metal_gr_prefill_i8_v2_enabled() noexcept {
    if (!metal_gr_prefill_i8_enabled()) return false;
    if (!metal_detail::gr_prefill_i8_v2_flag_on()) return false;
    return gr_mpp_i8_v2_ready();
}

void metal_gr_prefill_i8_v2_set_override(int v) noexcept {
    g_override_gr_prefill_i8_v2.store(v, std::memory_order_release);
}

void warm_gr_mpp_i8_pipelines() {
    if (!metal_prefill_a10_gr_enabled()) return;
    static const bool warmed = [] {
        const auto& src = metal_detail::gr_mpp_i8_source();
        std::string err;
        static constexpr const char* kSafeKernels[] = {
            "poly_a10_gr_norm_half_4s",
            "poly_a10_gr_norm_half_4s_xn",
            "poly_a10_gr_write_norm_half_4s",
            "poly_a10_gr_write_norm_half_4s_xn",
            "poly_a10_gr_split_silu_h",
            "poly_a10_gr_silu_h",
            "poly_a10_dequant_q8_0_to_half",
        };
        for (const char* k : kSafeKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
        }
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_f16", err, /*fast_math=*/true);
        return true;
    }();
    (void) warmed;
    if (metal_gr_prefill_i8_enabled()) {
        static const bool warmed_i8 = [] {
            const auto& src = metal_detail::gr_mpp_i8_source();
            std::string err;
            for (const char* k : kI8SafeKernels) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false);
            }
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8", err, /*fast_math=*/true);
            return true;
        }();
        (void) warmed_i8;
    }
    if (metal_gr_prefill_i8_v2_enabled()) {
        static const bool warmed_i8_v2 = [] {
            const auto& src = metal_detail::gr_mpp_i8_source();
            std::string err;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_gr_up_gate_mean_mpp_i8_v2", err, /*fast_math=*/true);
            return true;
        }();
        (void) warmed_i8_v2;
    }
}

bool metal_gr_mpp_norm_half_4s(const float* r, const float* w_norm, float* xn, void* mq,
                               int n_embd, int hc, int rows, float eps, void* stream, float* inv) {
    const bool no_xn = (inv != nullptr);
    const bool eligible =
        metal_prefill_a10_gr_enabled() &&
        hc == 4 && n_embd > 0 && (n_embd & 3) == 0 && n_embd <= 2048 && rows > 0 &&
        r != nullptr && w_norm != nullptr && mq != nullptr &&
        (no_xn || xn != nullptr) &&
        (((uintptr_t(r) | uintptr_t(w_norm) | (!no_xn ? uintptr_t(xn) : 0u)) & 15u) == 0u) &&
        ((uintptr_t(mq) & 7u) == 0u);
    if (!eligible) {
        metal_detail::dense_i8_clear_prequant_for_x(mq);
        return false;
    }

    launch_norm_half_4s(/*write_prev=*/false, /*allow_i8=*/metal_gr_prefill_i8_enabled(),
                        const_cast<float*>(r), nullptr, nullptr, w_norm, xn, mq,
                        n_embd, rows, eps, stream, inv);
    return true;
}

bool metal_gr_mpp_write_norm_half_4s(float* r, const float* block_out, const float* prev_inject,
                                     const float* w_norm, float* xn, void* mq,
                                     int n_embd, int hc, int rows, float eps, void* stream, float* inv) {
    const bool no_xn = (inv != nullptr);
    const bool eligible =
        metal_prefill_a10_gr_enabled() &&
        hc == 4 && n_embd > 0 && (n_embd & 3) == 0 && n_embd <= 2048 && rows > 0 &&
        r != nullptr && block_out != nullptr && prev_inject != nullptr && w_norm != nullptr && mq != nullptr &&
        (no_xn || xn != nullptr) &&
        (((uintptr_t(r) | uintptr_t(block_out) | uintptr_t(w_norm) | (!no_xn ? uintptr_t(xn) : 0u)) & 15u) == 0u) &&
        ((uintptr_t(mq) & 7u) == 0u);
    if (!eligible) {
        metal_detail::dense_i8_clear_prequant_for_x(mq);
        return false;
    }

    launch_norm_half_4s(/*write_prev=*/true, /*allow_i8=*/metal_gr_prefill_i8_enabled(),
                        r, block_out, prev_inject, w_norm, xn, mq,
                        n_embd, rows, eps, stream, inv);
    return true;
}

bool metal_gr_mpp_up_gate_mean(bool has_split, const float* lo_in, void* lo_h_scratch, float* out_inj,
                               const void* w_up_q8, void* w_up_h_scratch, const void* xn_h,
                               float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (!metal_prefill_a10_gr_enabled()) return false;
    if (!lo_in || !lo_h_scratch || !w_up_q8 || !w_up_h_scratch || !xn_h || !out_mixed) return false;
    if (hc != 4 || n_embd <= 0 || (n_embd & 3) != 0 || hc_lr <= 0 || (hc_lr & 31) != 0 || rows <= 0) return false;
    if (size_t(rows) * 2ULL < size_t(hc_lr)) return false;
    const PlanarPackFormat w_up_fmt =
        metal_planar_pack_registry_active() ? metal_planar_pack_query(w_up_q8) : PlanarPackFormat::None;
    if (w_up_fmt != PlanarPackFormat::None && w_up_fmt != PlanarPackFormat::Q8_0_K8) return false;
    if (w_up_fmt == PlanarPackFormat::Q8_0_K8 &&
        (hc_lr < 256 || (hc_lr % 256) != 0 || (reinterpret_cast<uintptr_t>(w_up_q8) & 15u) != 0u)) {
        return false;
    }

    // Non-aliasing checks between reused scratch buffers and outputs.
    const void* p_lo_in = static_cast<const void*>(lo_in);
    const void* p_mix = static_cast<const void*>(out_mixed);
    const void* p_inj = static_cast<const void*>(out_inj);
    if (p_lo_in == lo_h_scratch || lo_h_scratch == w_up_h_scratch || lo_h_scratch == xn_h ||
        w_up_h_scratch == xn_h || p_mix == lo_h_scratch || p_mix == w_up_h_scratch || p_mix == xn_h) {
        return false;
    }
    if (has_split && p_inj != nullptr && (p_inj == p_lo_in || p_inj == lo_h_scratch || p_inj == w_up_h_scratch)) {
        return false;
    }

    // Alignment guards for vectorized half4 / float4 loads & stores.
    if (((uintptr_t(lo_h_scratch) | uintptr_t(w_up_h_scratch) | uintptr_t(xn_h)) & 7u) != 0u) return false;
    if ((uintptr_t(out_mixed) & 15u) != 0u) return false;

    // Opt-in zero-TGSM, zero-barrier INT8 GR up+gate-mean (STRATA_METAL_GR_PREFILL_I8=1).
    if (metal_gr_prefill_i8_enabled() && hc_lr >= 256 && (hc_lr % 256) == 0) {
        const size_t ngrp = size_t(hc_lr / 256);
        const size_t lo_i8_raw = size_t(rows) * size_t(hc_lr);
        const size_t lo_i8_b = align256(lo_i8_raw);
        const size_t lo_s_raw = size_t(rows) * ngrp * sizeof(float);
        const size_t lo_cap_min = size_t(rows) * size_t(hc_lr) * 2ULL;

        const size_t w_i8_raw = 4ULL * size_t(n_embd) * size_t(hc_lr);
        const size_t w_i8_b = align256(w_i8_raw);
        const size_t w_s_raw = 4ULL * size_t(n_embd) * ngrp * sizeof(float);
        const size_t w_cap_min = 2ULL * 4ULL * size_t(n_embd) * size_t(hc_lr);

        if (lo_i8_b + lo_s_raw <= lo_cap_min && w_i8_b + w_s_raw <= w_cap_min) {
            void* lo_i8 = lo_h_scratch;
            void* lo_s = static_cast<uint8_t*>(lo_h_scratch) + lo_i8_b;
            void* w_i8 = w_up_h_scratch;
            void* w_s = static_cast<uint8_t*>(w_up_h_scratch) + w_i8_b;

            // Step A1: (Split +) scaled SiLU -> K=256 INT8 + scales in lo_h_scratch
            launch_silu_i8_k256(has_split, lo_in, lo_i8, lo_s, out_inj, hc_lr, hc, rows, stream);

            // Step A2: Q8_0 / TileQ8_0_K8 -> K=256 INT8 + scales in w_up_h_scratch
            metal_detail::gr_mpp_dequant_q8_0_to_i8_k256_raw(
                w_up_q8, w_i8, w_s, 4 * n_embd, hc_lr, stream, w_up_fmt == PlanarPackFormat::Q8_0_K8);

            // Step A3: INT8 MPP up+gate-mean -> out_mixed (V2 64x64x256 TGSM-staged when opted in & eligible, else V1)
            if (metal_gr_prefill_i8_v2_enabled() && hc_lr == 256 && (n_embd & 7) == 0 &&
                ((uintptr_t(xn_h) | uintptr_t(w_s) | uintptr_t(out_mixed)) & 15u) == 0u) {
                metal_detail::gr_mpp_up_gate_mean_i8_v2_raw(
                    lo_i8, lo_s, w_i8, w_s, xn_h, out_mixed, n_embd, hc_lr, rows, stream);
            } else {
                metal_detail::gr_mpp_up_gate_mean_i8_raw(
                    lo_i8, lo_s, w_i8, w_s, xn_h, out_mixed, n_embd, hc_lr, rows, stream);
            }
            return true;
        }
    }

    // Step A: (Split +) scaled SiLU -> FP16 lo_h inside non-aliasing scratch (gr_lo_ or gr_lo_inj_)
    launch_silu_h(has_split, lo_in, lo_h_scratch, out_inj, hc_lr, hc, rows, stream);

    // Step B: Dequantize Q8_0 / TileQ8_0_K8 w_up [4 * n_embd, hc_lr] -> FP16 w_up_h inside gr_gate_
    if (w_up_fmt == PlanarPackFormat::Q8_0_K8) {
        planar_q8_k8_dq_to_f16(w_up_q8, w_up_h_scratch, int64_t(4) * int64_t(n_embd), int64_t(hc_lr), stream);
    } else {
        metal_detail::gr_mpp_dequant_q8_0_to_half_raw(w_up_q8, w_up_h_scratch, 4 * n_embd, hc_lr, stream);
    }

    // Step C: Fused 4-stream Metal 4 MPP up-projection + sigmoid gate-mean -> out_mixed
    metal_detail::gr_mpp_up_gate_mean_f16_raw(lo_h_scratch, w_up_h_scratch, xn_h, out_mixed,
                                              n_embd, hc_lr, rows, stream);
    return true;
}

}  // namespace strata::poly
