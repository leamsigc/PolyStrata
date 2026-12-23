// metal/src/poly/moe_i8.cpp - Batched multi-expert INT8 MoE orchestration for --moe-agg on Apple10 Metal 4
// Neural Accelerators (0 extra large memory: strictly reuses dq_store <= 64 MiB).
#include "moe_i8.hpp"
#include "quantized.hpp"
#include "launch.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strata::poly::metal_detail {
namespace {

struct MoeI8Env {
    MoeI8Mode mode = MoeI8Mode::Off;
    bool force = false;
    int min_rows = 128;
};

std::string to_lower_copy(const char* raw) {
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

MoeI8Env parse_moe_i8_env() {
    MoeI8Env cfg{};
    if (const char* raw = std::getenv("STRATA_METAL_MOE_I8"); raw && *raw) {
        const std::string s = to_lower_copy(raw);
        if (s == "0" || s == "off" || s == "false" || s == "no") {
            cfg.mode = MoeI8Mode::Off;
        } else if (s == "1" || s == "on" || s == "true" || s == "row") {
            cfg.mode = MoeI8Mode::Row;
        } else if (s == "gu") {
            cfg.mode = MoeI8Mode::GuOnly;
        } else if (s == "k256") {
            cfg.mode = MoeI8Mode::K256Down;
        } else {
            throw std::runtime_error(
                std::string("invalid STRATA_METAL_MOE_I8 (expected 0/off/false/no, 1/on/true/row, gu, or k256): ") +
                raw);
        }
    }
    if (const char* raw = std::getenv("STRATA_METAL_MOE_I8_MIN_ROWS"); raw && *raw) {
        if (!std::isdigit(static_cast<unsigned char>(raw[0]))) {
            throw std::runtime_error(
                std::string("invalid STRATA_METAL_MOE_I8_MIN_ROWS (expected integer >= 0): ") + raw);
        }
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(raw, &end, 10);
        if (errno != 0 || end == raw || *end != '\0' || v < 0 || v > INT_MAX) {
            throw std::runtime_error(
                std::string("invalid STRATA_METAL_MOE_I8_MIN_ROWS (expected integer >= 0): ") + raw);
        }
        cfg.min_rows = (v == 0) ? 0 : std::max<int>(int(v), 64);
    }
    if (const char* raw = std::getenv("STRATA_METAL_MOE_I8_FORCE"); raw && *raw) {
        const std::string s = to_lower_copy(raw);
        if (s == "1" || s == "on" || s == "true" || s == "yes") {
            cfg.force = true;
        } else if (s == "0" || s == "off" || s == "false" || s == "no") {
            cfg.force = false;
        } else {
            throw std::runtime_error(
                std::string("invalid STRATA_METAL_MOE_I8_FORCE (expected 0/1/off/on/false/true): ") + raw);
        }
    }
    return cfg;
}

const MoeI8Env& moe_i8_env() {
    static const MoeI8Env cfg = parse_moe_i8_env();
    return cfg;
}

std::atomic<int> g_override_mode{-1};
std::atomic<bool> g_override_force{false};
std::atomic<int> g_override_min_rows{-1};

const std::string& moe_i8_source() {
    static const std::string src =
        "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
        read_source(STRATA_POLY_QUANT_COMMON) + read_source(STRATA_POLY_DEQUANT_SOURCE) +
        read_source(STRATA_POLY_MOE_I8_SOURCE);
    return src;
}

bool moe_i8_ready() {
    static const bool ok = [] {
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_moe_i8", moe_i8_source().c_str(), "poly_gemm_i8_row_moe_64_64", err) !=
               nullptr;
    }();
    return ok;
}

const char* moe_i8_type_name(int t) noexcept {
    switch (t) {
    case 8:  return "q8_0";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 16: return "iq2_xxs";
    case 17: return "iq2_xs";
    case 18: return "iq3_xxs";
    case 21: return "iq3_s";
    case 22: return "iq2_s";
    default: return nullptr;
    }
}

inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }

struct GatherI8RowArgs {
    const void* p[4]{};  // src_x, tok_ids, dst_i8, dst_s
    int cols = 0, sub_rows = 0, n_tok = 0, pad = 0;
};
static_assert(sizeof(GatherI8RowArgs) == 48);

struct HalfToI8MoeArgs {
    const void* p[3]{};  // src_half, dst_i8, dst_s
    int rows = 0, cols = 0;
};
static_assert(sizeof(HalfToI8MoeArgs) == 32);

struct DqMoeArgs {
    const void* p[6]{};  // w_base, at, ptrs, w_i8, ws, bounds
    uint64_t w_stride = 0;
    uint64_t row_bytes = 0;
    int nr = 0, nc = 0, m_chunk = 0, pad = 0;
};
static_assert(sizeof(DqMoeArgs) == 80);

struct SwigluI8Args {
    const void* p[3]{};  // gu_f32, dst_i8, dst_s
    int ff = 0, sub_rows = 0;
    float limit = 0.0f;
    int pad = 0;
};
static_assert(sizeof(SwigluI8Args) == 40);

struct GemmI8MoeArgs {
    const void* p[6]{};  // x_i8, w_i8, xs, ws, y, bounds
    int nr = 0, nc = 0, ld = 0, m_chunk = 0;
};
static_assert(sizeof(GemmI8MoeArgs) == 64);

// Shared chunked dequant + GEMM loop for both gu (row) and down (row or k256).
// Caller has already written X_i8 + Xs into dq_store at [0, x_part).
void dispatch_chunked_dq_and_gemm(const void* w_base, const int64_t* d_at, const uint64_t* d_ptrs,
                                  const uint8_t* const* h_ptrs, size_t w_stride, int type, int64_t nr, int64_t nc,
                                  const void* x_i8, const void* xs, void* w_i8, void* ws,
                                  size_t w_i8_one_raw, size_t ws_one_raw,
                                  const int32_t* d_bounds, const int* h_slice_len,
                                  int m_sub, int sub_rows, float* y, int64_t ld,
                                  size_t max_e, bool is_k256, void* stream) {
    const char* tname = moe_i8_type_name(type);
    const uint64_t row_bytes = quant::row_bytes(type, nc);
    const size_t w_one_bytes = size_t(row_bytes) * size_t(nr);
    const size_t n_blk = is_k256 ? size_t(nc / 256) : 1u;
    const size_t x_i8_raw = size_t(sub_rows) * size_t(nc);
    const size_t xs_raw = size_t(sub_rows) * n_blk * sizeof(float);
    const size_t y_bytes = 4ULL * ((size_t(sub_rows - 1) * size_t(ld)) + size_t(nr));
    const std::string dq_kname = std::string(is_k256 ? "poly_dq_i8_k256_moe_" : "poly_dq_i8_row_moe_") + tname;
    const uint32_t dq_gx = is_k256
        ? uint32_t((uint64_t(nr) * uint64_t(n_blk) + 15ULL) / 16ULL)
        : uint32_t(nr);
    const auto& src = moe_i8_source();
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    constexpr size_t kMaxRefs = 48;
    static_assert(kMaxRefs >= 4 + 32);
    max_e = std::min<size_t>(max_e, kMaxRefs - 4);
    if (max_e == 0) return;

    for (int e0 = 0; e0 < m_sub; e0 += int(max_e)) {
        const int chunk_e = std::min<int>(int(max_e), m_sub - e0);
        int chunk_max_rows = 0;
        int active_e = 0;
        int64_t chunk_rows = 0;
        for (int j = 0; j < chunk_e; ++j) {
            const int len = h_slice_len[e0 + j];
            if (len > 0) {
                chunk_max_rows = std::max(chunk_max_rows, len);
                ++active_e;
                chunk_rows += len;
            }
        }
        if (chunk_max_rows <= 0) continue;

        const size_t wi_chunk_bytes = size_t(chunk_e) * w_i8_one_raw;
        const size_t ws_chunk_bytes = size_t(chunk_e) * ws_one_raw;
        const int32_t* chunk_bounds = d_bounds + e0;

        // 1. Dequantize chunk_e experts -> W_i8 + Ws in dq_store.
        {
            DqMoeArgs da{};
            const void* w_base_chunk = nullptr;
            if (d_at) {
                w_base_chunk = w_base;
                da.p[0] = w_base_chunk;
                da.p[1] = d_at + e0;
                da.p[2] = nullptr;
                da.w_stride = 0;
            } else if (d_ptrs) {
                da.p[0] = nullptr;
                da.p[1] = nullptr;
                da.p[2] = d_ptrs + e0;
                da.w_stride = 0;
            } else {
                w_base_chunk = static_cast<const uint8_t*>(w_base) + size_t(e0) * w_stride;
                da.p[0] = w_base_chunk;
                da.p[1] = nullptr;
                da.p[2] = nullptr;
                da.w_stride = w_stride;
            }
            da.p[3] = w_i8;
            da.p[4] = ws;
            da.p[5] = chunk_bounds;
            da.row_bytes = row_bytes;
            da.nr = int(nr);
            da.nc = int(nc);
            da.m_chunk = chunk_e;
            da.pad = 0;

            const void* refs[kMaxRefs]{};
            gpu::metal::Access modes[kMaxRefs]{};
            size_t sizes[kMaxRefs]{};
            size_t nref = 0;
            auto add_ref = [&](const void* ptr, gpu::metal::Access mode, size_t sz) {
                if (!ptr) return;
                if (nref >= kMaxRefs) throw std::logic_error("moe_i8: metal resource refs overflow");
                refs[nref] = ptr;
                modes[nref] = mode;
                sizes[nref] = sz;
                ++nref;
            };
            add_ref(w_i8, gpu::metal::Access::W, wi_chunk_bytes);
            add_ref(ws, gpu::metal::Access::W, ws_chunk_bytes);
            add_ref(chunk_bounds, gpu::metal::Access::R, size_t(chunk_e + 1) * sizeof(int32_t));
            if (d_at) {
                add_ref(w_base_chunk, gpu::metal::Access::R, 0);
                add_ref(d_at + e0, gpu::metal::Access::R, size_t(chunk_e) * sizeof(int64_t));
            } else if (d_ptrs) {
                add_ref(d_ptrs + e0, gpu::metal::Access::R, size_t(chunk_e) * sizeof(uint64_t));
                for (int j = 0; j < chunk_e; ++j) {
                    if (h_slice_len[e0 + j] > 0 && h_ptrs[e0 + j] != nullptr) {
                        add_ref(h_ptrs[e0 + j], gpu::metal::Access::R, w_one_bytes);
                    }
                }
            } else {
                const size_t span = (chunk_e > 1)
                    ? (size_t(chunk_e - 1) * w_stride + w_one_bytes)
                    : w_one_bytes;
                add_ref(w_base_chunk, gpu::metal::Access::R, span);
            }

            if (prof) {
                const uint64_t bytes = uint64_t(active_e) * (uint64_t(w_one_bytes) + uint64_t(w_i8_one_raw) + uint64_t(ws_one_raw));
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 0});
            }
            dispatch("poly_moe_i8", src, dq_kname.c_str(), da, stream,
                     {dq_gx, uint32_t(chunk_e), 1u}, 256u, {refs, nref, true, nullptr, modes, sizes});
        }

        // 2. Batched INT8 GEMM over chunk_e experts.
        {
            GemmI8MoeArgs ga{};
            ga.p[0] = x_i8;
            ga.p[1] = w_i8;
            ga.p[2] = xs;
            ga.p[3] = ws;
            ga.p[4] = y;
            ga.p[5] = chunk_bounds;
            ga.nr = int(nr);
            ga.nc = int(nc);
            ga.ld = int(ld);
            ga.m_chunk = chunk_e;

            const bool use_128 = (chunk_max_rows >= 128 && nr >= 512);
            const int tm = use_128 ? 128 : 64;
            constexpr int tn = 64;
            const char* kname = is_k256
                ? (use_128 ? "poly_gemm_i8_k256_moe_128_64" : "poly_gemm_i8_k256_moe_64_64")
                : (use_128 ? "poly_gemm_i8_row_moe_128_64" : "poly_gemm_i8_row_moe_64_64");

            if (prof) {
                const uint64_t bytes = uint64_t(chunk_rows) * uint64_t(nc) +
                                       uint64_t(active_e) * uint64_t(w_i8_one_raw) +
                                       uint64_t(chunk_rows) * uint64_t(n_blk) * 4ULL +
                                       uint64_t(active_e) * uint64_t(ws_one_raw) +
                                       4ULL * uint64_t(chunk_rows) * uint64_t(nr);
                const uint64_t flops = 2ULL * uint64_t(chunk_rows) * uint64_t(nr) * uint64_t(nc);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
            }
            const gpu::metal::Access modes[6] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::R
            };
            const size_t sizes[6] = {
                x_i8_raw, wi_chunk_bytes, xs_raw, ws_chunk_bytes, y_bytes,
                size_t(chunk_e + 1) * sizeof(int32_t)
            };
            const uint32_t gx = uint32_t((uint64_t(nr) + uint64_t(tn) - 1ULL) / uint64_t(tn));
            const uint32_t gy = uint32_t((uint64_t(chunk_max_rows) + uint64_t(tm) - 1ULL) / uint64_t(tm));
            dispatch("poly_moe_i8", src, kname, ga, stream, {gx, gy, uint32_t(chunk_e)}, 128u,
                     {ga.p, 6, true, nullptr, modes, sizes});
        }
    }
}

}  // namespace

void moe_i8_validate_env() {
    (void) parse_moe_i8_env();
}

void set_moe_i8_override_for_test(int mode, bool force, int min_rows) {
    if (mode < 0) {
        g_override_force.store(false, std::memory_order_relaxed);
        g_override_min_rows.store(min_rows, std::memory_order_relaxed);
        g_override_mode.store(-1, std::memory_order_relaxed);
        return;
    }
    g_override_force.store(force, std::memory_order_relaxed);
    g_override_min_rows.store(min_rows, std::memory_order_relaxed);
    g_override_mode.store(mode, std::memory_order_relaxed);
}

MoeI8Mode metal_moe_i8_mode() noexcept {
    MoeI8Mode m = MoeI8Mode::Off;
    bool force = false;
    const int ov = g_override_mode.load(std::memory_order_relaxed);
    if (ov >= 0) {
        if (ov == 1) m = MoeI8Mode::Row;
        else if (ov == 2) m = MoeI8Mode::GuOnly;
        else if (ov == 3) m = MoeI8Mode::K256Down;
        else m = MoeI8Mode::Off;
        force = g_override_force.load(std::memory_order_relaxed);
    } else {
        try {
            const auto& env = moe_i8_env();
            m = env.mode;
            force = env.force;
        } catch (...) {
            return MoeI8Mode::Off;
        }
    }
    if (m == MoeI8Mode::Off) return MoeI8Mode::Off;
    if (!(is_apple10() || force)) return MoeI8Mode::Off;
    if (!mm_gemm_ready() || mm_backend() != MmBackend::Metal4Mpp || !moe_i8_ready()) return MoeI8Mode::Off;
    return m;
}

bool metal_moe_i8_active() noexcept {
    return metal_moe_i8_mode() != MoeI8Mode::Off;
}

int metal_moe_i8_min_rows() noexcept {
    const int ov = g_override_min_rows.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    try {
        return moe_i8_env().min_rows;
    } catch (...) {
        return 128;
    }
}

bool metal_moe_i8_type_supported(int ggml_type) noexcept {
    return moe_i8_type_name(ggml_type) != nullptr;
}

bool metal_moe_i8_can_run(int gu_type, int down_type, int64_t gu_rows, int64_t n_embd, int64_t ff,
                          bool mixed) noexcept {
    const MoeI8Mode mode = metal_moe_i8_mode();
    if (mode == MoeI8Mode::Off || mixed) return false;
    if (metal_moe_i8_min_rows() <= 0) return false;
    const bool gu_ok =
        metal_moe_i8_type_supported(gu_type) && gu_rows > 0 && n_embd > 0 && n_embd <= 131072 &&
        (n_embd % 64) == 0 && quant::type_info(gu_type) != nullptr &&
        (n_embd % quant::type_info(gu_type)->blck) == 0;
    const bool down_k256 = (mode == MoeI8Mode::K256Down);
    const bool down_ok =
        (mode != MoeI8Mode::GuOnly) && metal_moe_i8_type_supported(down_type) && n_embd > 0 && ff > 0 &&
        (down_k256 ? ((ff % 256) == 0) : ((ff % 64) == 0 && ff <= 131072)) &&
        quant::type_info(down_type) != nullptr &&
        (ff % quant::type_info(down_type)->blck) == 0;
    return gu_ok || down_ok;
}

void warm_moe_i8_pipelines() {
    const MoeI8Mode mode = metal_moe_i8_mode();
    if (mode == MoeI8Mode::Off) return;
    const auto& src = moe_i8_source();
    std::string err;
    for (const char* k : {"poly_gather_i8_row", "poly_gemm_i8_row_moe_64_64", "poly_gemm_i8_row_moe_128_64"}) {
        strata::poly::metal_detail::pipeline("poly_moe_i8", src.c_str(), k, err);
    }
    if (mode == MoeI8Mode::Row) {
        strata::poly::metal_detail::pipeline("poly_moe_i8", src.c_str(), "poly_swiglu_clamp_i8_row", err);
    } else if (mode == MoeI8Mode::K256Down) {
        for (const char* k : {"poly_swiglu_clamp_i8_k256",
                              "poly_gemm_i8_k256_moe_64_64", "poly_gemm_i8_k256_moe_128_64"}) {
            strata::poly::metal_detail::pipeline("poly_moe_i8", src.c_str(), k, err);
        }
    }
    for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0", "iq3_xxs", "iq3_s", "iq2_xxs", "iq2_xs", "iq2_s"}) {
        const std::string r = std::string("poly_dq_i8_row_moe_") + t;
        strata::poly::metal_detail::pipeline("poly_moe_i8", src.c_str(), r.c_str(), err);
        if (mode == MoeI8Mode::K256Down) {
            const std::string k = std::string("poly_dq_i8_k256_moe_") + t;
            strata::poly::metal_detail::pipeline("poly_moe_i8", src.c_str(), k.c_str(), err);
        }
    }
}

bool metal_moe_i8_gu(const MoeI8GuParams& p) {
    if (metal_moe_i8_mode() == MoeI8Mode::Off) return false;
    if (p.m_sub <= 0 || p.sub_rows <= 0 || p.nr <= 0 || p.nc <= 0 || p.ld < p.nr || p.n_tok <= 0) return false;
    if (p.nc > 131072 || (p.nc % 64) != 0) return false;
    if (!metal_moe_i8_type_supported(p.type)) return false;
    const auto* ti = quant::type_info(p.type);
    if (!ti || (p.nc % ti->blck) != 0) return false;
    if (!p.src_x_f16 || !p.d_tok_ids || !p.d_bounds || !p.h_slice_len || !p.y) return false;
    if (p.d_at && p.d_ptrs) return false;
    if (p.d_ptrs) {
        if (!p.h_ptrs) return false;
        for (int j = 0; j < p.m_sub; ++j) {
            if (p.h_slice_len[j] > 0 && p.h_ptrs[j] == nullptr) return false;
        }
    } else if (!p.w_base) {
        return false;
    }

    const size_t kDqMax = dq_store_max_bytes();
    const size_t u_rows = size_t(p.sub_rows);
    const size_t u_nr = size_t(p.nr);
    const size_t u_nc = size_t(p.nc);
    if (u_rows > kDqMax / u_nc || u_nr > kDqMax / u_nc) return false;
    const size_t x_i8_raw = u_rows * u_nc;
    const size_t xs_raw = u_rows * sizeof(float);
    const size_t x_i8_b = align256(x_i8_raw);
    const size_t xs_b = align256(xs_raw);
    if (x_i8_b > kDqMax || xs_b > kDqMax - x_i8_b) return false;
    const size_t x_part = x_i8_b + xs_b;
    const size_t w_i8_one_raw = u_nr * u_nc;
    const size_t ws_one_raw = u_nr * sizeof(float);

    auto total_need = [&](size_t e_cnt) -> size_t {
        if (e_cnt == 0) return x_part;
        if (w_i8_one_raw > kDqMax / e_cnt || ws_one_raw > kDqMax / e_cnt) return kDqMax + 1u;
        const size_t wi_b = align256(e_cnt * w_i8_one_raw);
        const size_t ws_b = align256(e_cnt * ws_one_raw);
        if (wi_b > kDqMax - x_part || ws_b > kDqMax - x_part - wi_b) return kDqMax + 1u;
        return x_part + wi_b + ws_b;
    };
    size_t max_e = std::min<size_t>(16u, size_t(p.m_sub));
    while (max_e > 0 && total_need(max_e) > kDqMax) --max_e;
    if (max_e < 1u) return false;

    const size_t need = total_need(max_e);
    DqStoreLease dq_lease = dq_store_ensure_leased(need, p.stream);
    void* base = dq_lease.ptr;
    if (!base) return false;

    uint8_t* p_base = static_cast<uint8_t*>(base);
    void* x_i8 = p_base;
    void* xs = p_base + x_i8_b;
    void* w_i8 = p_base + x_part;
    void* ws = p_base + x_part + align256(max_e * w_i8_one_raw);

    // Step 1: Fused gather + per-row INT8 quantize ONCE for all sub_rows.
    {
        GatherI8RowArgs ga{};
        ga.p[0] = p.src_x_f16;
        ga.p[1] = p.d_tok_ids;
        ga.p[2] = x_i8;
        ga.p[3] = xs;
        ga.cols = int(p.nc);
        ga.sub_rows = p.sub_rows;
        ga.n_tok = p.n_tok;
        ga.pad = 0;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = 2ULL * uint64_t(u_rows) * uint64_t(u_nc) + uint64_t(x_i8_raw) + uint64_t(xs_raw);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 0});
        }
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[4] = {
            2ULL * size_t(p.n_tok) * u_nc,
            4ULL * u_rows,
            x_i8_raw,
            xs_raw
        };
        dispatch("poly_moe_i8", moe_i8_source(), "poly_gather_i8_row", ga, p.stream,
                 {uint32_t(p.sub_rows), 1u, 1u}, 256u, {ga.p, 4, true, nullptr, modes, sizes});
    }

    // Step 2: Chunked multi-expert dequant + INT8 GEMM.
    dispatch_chunked_dq_and_gemm(p.w_base, p.d_at, p.d_ptrs, p.h_ptrs, p.w_stride, p.type, p.nr, p.nc,
                                 x_i8, xs, w_i8, ws, w_i8_one_raw, ws_one_raw,
                                 p.d_bounds, p.h_slice_len, p.m_sub, p.sub_rows, p.y, p.ld,
                                 max_e, /*is_k256=*/false, p.stream);
    return true;
}

bool metal_moe_i8_down(const MoeI8DownParams& p) {
    const MoeI8Mode mode = metal_moe_i8_mode();
    if (mode == MoeI8Mode::Off || mode == MoeI8Mode::GuOnly) return false;
    const bool is_k256 = (mode == MoeI8Mode::K256Down);
    if (p.m_sub <= 0 || p.sub_rows <= 0 || p.nr <= 0 || p.nc <= 0 || p.ld < p.nr) return false;
    if (is_k256 ? ((p.nc % 256) != 0) : ((p.nc % 64) != 0 || p.nc > 131072)) return false;
    if (!metal_moe_i8_type_supported(p.type)) return false;
    const auto* ti = quant::type_info(p.type);
    if (!ti || (p.nc % ti->blck) != 0) return false;
    if (!p.gu_f32 && !p.src_f16) return false;
    if (!p.d_bounds || !p.h_slice_len || !p.y) return false;
    if (p.d_at && p.d_ptrs) return false;
    if (p.d_ptrs) {
        if (!p.h_ptrs) return false;
        for (int j = 0; j < p.m_sub; ++j) {
            if (p.h_slice_len[j] > 0 && p.h_ptrs[j] == nullptr) return false;
        }
    } else if (!p.w_base) {
        return false;
    }

    const size_t kDqMax = dq_store_max_bytes();
    const size_t n_blk = is_k256 ? size_t(p.nc / 256) : 1u;
    const size_t u_rows = size_t(p.sub_rows);
    const size_t u_nr = size_t(p.nr);
    const size_t u_nc = size_t(p.nc);
    if (u_rows > kDqMax / u_nc || u_nr > kDqMax / u_nc) return false;
    const size_t x_i8_raw = u_rows * u_nc;
    const size_t xs_raw = u_rows * n_blk * sizeof(float);
    const size_t x_i8_b = align256(x_i8_raw);
    const size_t xs_b = align256(xs_raw);
    if (x_i8_b > kDqMax || xs_b > kDqMax - x_i8_b) return false;
    const size_t x_part = x_i8_b + xs_b;
    const size_t w_i8_one_raw = u_nr * u_nc;
    const size_t ws_one_raw = u_nr * n_blk * sizeof(float);

    auto total_need = [&](size_t e_cnt) -> size_t {
        if (e_cnt == 0) return x_part;
        if (w_i8_one_raw > kDqMax / e_cnt || ws_one_raw > kDqMax / e_cnt) return kDqMax + 1u;
        const size_t wi_b = align256(e_cnt * w_i8_one_raw);
        const size_t ws_b = align256(e_cnt * ws_one_raw);
        if (wi_b > kDqMax - x_part || ws_b > kDqMax - x_part - wi_b) return kDqMax + 1u;
        return x_part + wi_b + ws_b;
    };
    size_t max_e = std::min<size_t>(32u, size_t(p.m_sub));
    while (max_e > 0 && total_need(max_e) > kDqMax) --max_e;
    if (max_e < 1u) return false;

    const size_t need = total_need(max_e);
    DqStoreLease dq_lease = dq_store_ensure_leased(need, p.stream);
    void* base = dq_lease.ptr;
    if (!base) return false;

    uint8_t* p_base = static_cast<uint8_t*>(base);
    void* x_i8 = p_base;
    void* xs = p_base + x_i8_b;
    void* w_i8 = p_base + x_part;
    void* ws = p_base + x_part + align256(max_e * w_i8_one_raw);

    // Step 1: Quantize intermediate activations ONCE for all sub_rows.
    if (p.gu_f32) {
        SwigluI8Args sa{};
        sa.p[0] = p.gu_f32;
        sa.p[1] = x_i8;
        sa.p[2] = xs;
        sa.ff = int(p.nc);
        sa.sub_rows = p.sub_rows;
        sa.limit = p.clamp_limit;
        sa.pad = 0;
        const char* kname = is_k256 ? "poly_swiglu_clamp_i8_k256" : "poly_swiglu_clamp_i8_row";
        const uint32_t gx = is_k256
            ? uint32_t((uint64_t(u_rows) * uint64_t(n_blk) + 15ULL) / 16ULL)
            : uint32_t(p.sub_rows);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = 8ULL * uint64_t(u_rows) * uint64_t(u_nc) + uint64_t(x_i8_raw) + uint64_t(xs_raw);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 5ULL * uint64_t(u_rows) * uint64_t(u_nc)});
        }
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[3] = {8ULL * u_rows * u_nc, x_i8_raw, xs_raw};
        dispatch("poly_moe_i8", moe_i8_source(), kname, sa, p.stream, {gx, 1u, 1u}, 256u,
                 {sa.p, 3, true, nullptr, modes, sizes});
    } else {
        HalfToI8MoeArgs ha{};
        ha.p[0] = p.src_f16;
        ha.p[1] = x_i8;
        ha.p[2] = xs;
        ha.rows = p.sub_rows;
        ha.cols = int(p.nc);
        const char* kname = is_k256 ? "poly_half_to_i8_k256_moe" : "poly_half_to_i8_row_moe";
        const uint32_t gx = is_k256
            ? uint32_t((uint64_t(u_rows) * uint64_t(n_blk) + 15ULL) / 16ULL)
            : uint32_t(p.sub_rows);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = 2ULL * uint64_t(u_rows) * uint64_t(u_nc) + uint64_t(x_i8_raw) + uint64_t(xs_raw);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 0});
        }
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[3] = {2ULL * u_rows * u_nc, x_i8_raw, xs_raw};
        dispatch("poly_moe_i8", moe_i8_source(), kname, ha, p.stream, {gx, 1u, 1u}, 256u,
                 {ha.p, 3, true, nullptr, modes, sizes});
    }

    // Step 2: Chunked multi-expert dequant + INT8 GEMM.
    dispatch_chunked_dq_and_gemm(p.w_base, p.d_at, p.d_ptrs, p.h_ptrs, p.w_stride, p.type, p.nr, p.nc,
                                 x_i8, xs, w_i8, ws, w_i8_one_raw, ws_one_raw,
                                 p.d_bounds, p.h_slice_len, p.m_sub, p.sub_rows, p.y, p.ld,
                                 max_e, is_k256, p.stream);
    return true;
}

void moe_i8_gather_row_for_test(const void* src_f16, const int32_t* d_tok_ids, int8_t* dst_i8, float* dst_s,
                                int cols, int sub_rows, int n_tok, void* stream) {
    if (cols <= 0 || (cols % 16) != 0 || sub_rows <= 0 || n_tok <= 0)
        throw std::invalid_argument("moe_i8_gather_row_for_test: invalid shape");
    GatherI8RowArgs ga{};
    ga.p[0] = src_f16;
    ga.p[1] = d_tok_ids;
    ga.p[2] = dst_i8;
    ga.p[3] = dst_s;
    ga.cols = cols;
    ga.sub_rows = sub_rows;
    ga.n_tok = n_tok;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t sizes[4] = {
        2ULL * size_t(n_tok) * size_t(cols),
        4ULL * size_t(sub_rows),
        size_t(sub_rows) * size_t(cols),
        4ULL * size_t(sub_rows)
    };
    dispatch("poly_moe_i8", moe_i8_source(), "poly_gather_i8_row", ga, stream,
             {uint32_t(sub_rows), 1u, 1u}, 256u, {ga.p, 4, true, nullptr, modes, sizes});
}

void moe_i8_swiglu_clamp_for_test(const float* gu_f32, int8_t* dst_i8, float* dst_s,
                                  int ff, int sub_rows, float limit, bool k256, void* stream) {
    if (ff <= 0 || sub_rows <= 0 || (k256 ? (ff % 256) != 0 : (ff % 16) != 0))
        throw std::invalid_argument("moe_i8_swiglu_clamp_for_test: invalid shape");
    SwigluI8Args sa{};
    sa.p[0] = gu_f32;
    sa.p[1] = dst_i8;
    sa.p[2] = dst_s;
    sa.ff = ff;
    sa.sub_rows = sub_rows;
    sa.limit = limit;
    const size_t n_blk = k256 ? size_t(ff / 256) : 1u;
    const char* kname = k256 ? "poly_swiglu_clamp_i8_k256" : "poly_swiglu_clamp_i8_row";
    const uint32_t gx = k256
        ? uint32_t((uint64_t(sub_rows) * uint64_t(n_blk) + 15ULL) / 16ULL)
        : uint32_t(sub_rows);
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t sizes[3] = {
        8ULL * size_t(sub_rows) * size_t(ff),
        size_t(sub_rows) * size_t(ff),
        4ULL * size_t(sub_rows) * n_blk
    };
    dispatch("poly_moe_i8", moe_i8_source(), kname, sa, stream, {gx, 1u, 1u}, 256u,
             {sa.p, 3, true, nullptr, modes, sizes});
}

}  // namespace strata::poly::metal_detail
