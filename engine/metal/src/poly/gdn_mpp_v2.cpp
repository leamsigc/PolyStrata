// metal/src/poly/gdn_mpp_v2.cpp - Host dispatcher and policy gate for Apple10 Metal 4
// fused zero-split_2d GDN prefill (STRATA_METAL_PREFILL_A10_GDN, STRATA_METAL_GDN_WY_V3).
#include "gdn_mpp_v2.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_gdn_mpp_v2";
constexpr const char* kLibNameBf16 = "poly_gdn_mpp_v2_bf16";

constexpr const char* kPipelines[] = {
    "poly_a10_gdn_wy_conv_norm_pack",
    "poly_a10_gdn_update_past",
    "poly_a10_gdn_wy_prepare_v2",
    "poly_a10_gdn_wy_state_scan_v2",
    "poly_a10_gdn_wy_out_norm_gate_v2",
};

constexpr const char* kPipelineH16 = "poly_a10_gdn_wy_out_norm_gate_v2_h16";
constexpr const char* kPipelineScanBf16 = "poly_a10_gdn_wy_state_scan_v2_bf16";
constexpr const char* kPipelineScanV3 = "poly_a10_gdn_wy_state_scan_v3";
constexpr const char* kPipelineScanV3Bf16 = "poly_a10_gdn_wy_state_scan_v3_bf16";

std::atomic<int> g_override_prefill_a10_gdn{-1};
std::atomic<int> g_override_fp16_out{-1};
std::atomic<int> g_override_wy_v3{-1};

bool prefill_a10_gdn_env() noexcept {
    static const bool enabled = []() noexcept {
        const int v = metal_detail::parse_optional_bool_env("STRATA_METAL_PREFILL_A10_GDN");
        // Default ON (1) when STRATA_METAL_PREFILL_A10=1 on Apple10; explicit 0 disables.
        return (v < 0) ? true : (v != 0);
    }();
    return enabled;
}

bool gdn_v2_fp16_out_env() noexcept {
    static const bool enabled = []() noexcept {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_V2_FP16_OUT") == 1;
    }();
    return enabled;
}

bool fp16_out_selected() noexcept {
    const int ov = g_override_fp16_out.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : gdn_v2_fp16_out_env();
}

bool gdn_wy_v3_env() noexcept {
    static const bool enabled = []() noexcept {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_GDN_WY_V3") == 1;
    }();
    return enabled;
}

bool gdn_wy_v3_selected() noexcept {
    const int ov = g_override_wy_v3.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : gdn_wy_v3_env();
}

bool gdn_mpp_v2_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            for (const char* fn : kPipelines) {
                if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fn, err) == nullptr) {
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

bool gdn_mpp_v2_h16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineH16, err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const std::string& gdn_mpp_v2_bf16_source() {
    static const std::string src = []() -> std::string {
        const std::string& base = metal_detail::gdn_mpp_v2_source();
        if (base.empty()) return {};
        return std::string("#define STRATA_GDN_BF16 1\n") + base;
    }();
    return src;
}

bool gdn_mpp_v2_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineScanBf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v3_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = metal_detail::gdn_mpp_v2_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kPipelineScanV3, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool gdn_mpp_v3_bf16_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = gdn_mpp_v2_bf16_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline(kLibNameBf16, src.c_str(), kPipelineScanV3Bf16, err, /*fast_math=*/false);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

inline size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

struct GdnMppV2Args {
    // 0:qkv_src, 1:conv_w, 2:past, 3:a_src, 4:b_src, 5:dt, 6:a_vec,
    // 7:state, 8:o_norm, 9:z_src, 10:out,
    // 11:qh, 12:kh, 13:vh_oraw, 14:wh, 15:uh, 16:m_qk, 17:meta
    const void* p[18];
    int32_t heads;
    int32_t keys;
    int32_t rows;
    int32_t num_chunks;
    int32_t qkv_stride;
    int32_t z_stride;
    int32_t ab_stride;
    float eps;
    int32_t sigmoid_gate;
    int32_t pad0;
};
static_assert(sizeof(GdnMppV2Args) == 184);

bool gdn_mpp_v2_dispatch(const float* qkv_src, int qkv_stride,
                         const float* z_src, int z_stride,
                         const float* a_src, const float* b_src, int ab_stride,
                         const float* conv_w, float* past,
                         const float* dt, const float* a_vec, float* state,
                         const float* o_norm, void* out_ptr, bool out_h16,
                         void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream, bool state_bf16) {
    if (s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0 || rows <= 0) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (qkv_stride < conv_dim || z_stride < d_inner || ab_stride < v_heads) return false;
    if (!qkv_src || !z_src || !a_src || !b_src || !conv_w || !past || !dt || !a_vec || !state || !o_norm || !out_ptr ||
        !work) {
        return false;
    }
    if (out_h16 && (reinterpret_cast<uintptr_t>(out_ptr) & 7u) != 0u) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0 || work_bytes < total_ws) return false;
    if (!gdn_mpp_v2_ready()) return false;
    if (out_h16 && !gdn_mpp_v2_h16_ready()) return false;
    const bool use_v3 = gdn_wy_v3_selected() && (state_bf16 ? gdn_mpp_v3_bf16_ready() : gdn_mpp_v3_ready());
    if (state_bf16 && !use_v3 && !gdn_mpp_v2_bf16_ready()) return false;

    const int num_chunks = (rows + 63) / 64;
    const size_t nc = size_t(num_chunks);
    const size_t qk_b = align256(nc * size_t(k_heads) * 8192ULL * 2ULL);
    const size_t vuw_b = align256(nc * size_t(v_heads) * 8192ULL * 2ULL);
    const size_t mqk_b = align256(nc * size_t(v_heads) * 4096ULL * 2ULL);

    auto* base = static_cast<uint8_t*>(work);
    void* qh = base;
    void* kh = base + qk_b;
    void* vh_oraw = base + 2ULL * qk_b;
    void* wh = base + 2ULL * qk_b + vuw_b;
    void* uh = base + 2ULL * qk_b + 2ULL * vuw_b;
    void* m_qk = base + 2ULL * qk_b + 3ULL * vuw_b;
    void* meta = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b;

    const GdnMppV2Args ma{
        {qkv_src, conv_w, past, a_src, b_src, dt, a_vec, state, o_norm, z_src, out_ptr,
         qh, kh, vh_oraw, wh, uh, m_qk, meta},
        v_heads, k_heads, rows, num_chunks, qkv_stride, z_stride, ab_stride, eps,
        sigmoid_gate ? 1 : 0, 0
    };

    const size_t qkv_span_b = (size_t(rows - 1) * size_t(qkv_stride) + size_t(conv_dim)) * sizeof(float);
    const size_t z_span_b = (size_t(rows - 1) * size_t(z_stride) + size_t(d_inner)) * sizeof(float);
    const size_t a_span_b = (size_t(rows - 1) * size_t(ab_stride) + size_t(v_heads)) * sizeof(float);
    const size_t b_span_b = a_span_b;
    const size_t conv_w_b = size_t(conv_dim) * 4ULL * sizeof(float);
    const size_t past_b = size_t(conv_dim) * 3ULL * sizeof(float);
    const size_t head_b = size_t(v_heads) * sizeof(float);
    const size_t state_b = size_t(v_heads) * 128ULL * 128ULL * (state_bf16 ? sizeof(uint16_t) : sizeof(float));
    const size_t norm_b = 128ULL * sizeof(float);
    const size_t out_elem_b = out_h16 ? sizeof(uint16_t) : sizeof(float);
    const size_t out_b = size_t(rows) * size_t(d_inner) * out_elem_b;

    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);
    const std::string& src = metal_detail::gdn_mpp_v2_source();

    // Stage 0: Fused strided conv4 + SiLU + Q/K L2-norm + FP16 pack.
    if (prof) {
        const uint64_t b = uint64_t(rows) * uint64_t(conv_dim) * 4ULL + uint64_t(conv_w_b) +
                           2ULL * uint64_t(qk_b) + uint64_t(vuw_b);
        const uint64_t fl = uint64_t(rows) * (10ULL * uint64_t(conv_dim) + 4ULL * uint64_t(2 * k_heads) * 128ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, b, fl});
    }
    {
        const void* r0[4] = {qkv_src, conv_w, past, base};
        const gpu::metal::Access m0[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s0[4] = {qkv_span_b, conv_w_b, past_b, total_ws};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_conv_norm_pack", ma, stream,
                 {uint32_t(num_chunks), uint32_t(2 * k_heads + v_heads), 1u}, 32u,
                 {r0, 4, true, nullptr, m0, s0});
    }

    // Stage 1: GQA-shared high-occupancy WY prepare (15.0 KiB TGSM -> 2 TGs/core).
    if (prof) {
        const uint64_t gram_fl = 4ULL * uint64_t(num_chunks) * uint64_t(k_heads) * 64ULL * 64ULL * 128ULL;
        const uint64_t wu_fl = 4ULL * uint64_t(num_chunks) * uint64_t(v_heads) * 64ULL * 64ULL * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, total_ws, gram_fl + wu_fl});
    }
    {
        const void* rp[5] = {a_src, b_src, dt, a_vec, base};
        const gpu::metal::Access mp[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW};
        const size_t sp[5] = {a_span_b, b_span_b, head_b, head_b, total_ws};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_wy_prepare_v2", ma, stream,
                 {uint32_t(num_chunks), uint32_t(k_heads), 1u}, 256u,
                 {rp, 5, true, nullptr, mp, sp});
    }

    // Stage 1b: Race-free past update (disjoint resources from Stage 1 -> overlaps in Stage 1's wave, 0 extra barriers).
    if (prof) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::ConvMix, 2ULL * uint64_t(past_b), 0ULL});
    }
    {
        const void* ru[2] = {qkv_src, past};
        const gpu::metal::Access mu[2] = {gpu::metal::Access::R,
                                          rows >= 3 ? gpu::metal::Access::W : gpu::metal::Access::RW};
        const size_t su[2] = {qkv_span_b, past_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_gdn_update_past", ma, stream,
                 {uint32_t((conv_dim + 127) / 128), 1u, 1u}, 128u,
                 {ru, 2, true, nullptr, mu, su});
    }

    // Stage 2: State recurrence (V2: v_tile=32, heads*4 TGs; V3 opt-in: v_tile=16, heads*8 TGs, 4 barriers/chunk).
    if (prof) {
        const uint64_t fl = 7ULL * uint64_t(rows) * uint64_t(v_heads) * 128ULL * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, total_ws + 2ULL * state_b, fl});
    }
    {
        const void* rs[2] = {base, state};
        const gpu::metal::Access ms[2] = {gpu::metal::Access::RW, gpu::metal::Access::RW};
        const size_t ss[2] = {total_ws, state_b};
        const char* scan_lib = state_bf16 ? kLibNameBf16 : kLibName;
        const std::string& scan_src = state_bf16 ? gdn_mpp_v2_bf16_source() : src;
        const char* scan_fn = use_v3
            ? (state_bf16 ? kPipelineScanV3Bf16 : kPipelineScanV3)
            : (state_bf16 ? kPipelineScanBf16 : "poly_a10_gdn_wy_state_scan_v2");
        const uint32_t scan_tgs = use_v3 ? uint32_t(v_heads * 8) : uint32_t(v_heads * 4);
        metal_detail::dispatch(scan_lib, scan_src, scan_fn, ma, stream,
                 {scan_tgs, 1u, 1u}, 128u,
                 {rs, 2, true, nullptr, ms, ss});
    }

    // Stage 3: Strided-z fused RMSNorm + sigmoid/silu gate epilogue.
    if (prof) {
        const uint64_t b = uint64_t(rows) * uint64_t(d_inner) * (2ULL + 4ULL + uint64_t(out_elem_b));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, b, 6ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    {
        const void* ro[4] = {base, z_src, o_norm, out_ptr};
        const gpu::metal::Access mo[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t so[4] = {total_ws, z_span_b, norm_b, out_b};
        const char* out_fn = out_h16 ? kPipelineH16 : "poly_a10_gdn_wy_out_norm_gate_v2";
        metal_detail::dispatch(kLibName, src, out_fn, ma, stream,
                 {uint32_t(num_chunks), uint32_t(v_heads), 1u}, 128u,
                 {ro, 4, true, nullptr, mo, so});
    }

    return true;
}

}  // namespace

void metal_prefill_a10_gdn_set_override(int mode) noexcept {
    g_override_prefill_a10_gdn.store(mode, std::memory_order_release);
}

bool metal_prefill_a10_gdn_enabled() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    if (!metal_detail::metal_prefill_a10_enabled()) return false;
    const int ov = g_override_prefill_a10_gdn.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : prefill_a10_gdn_env();
}

void metal_gdn_mpp_v2_fp16_out_set_override(int mode) noexcept {
    g_override_fp16_out.store(mode, std::memory_order_release);
}

bool metal_gdn_mpp_v2_fp16_out_enabled() noexcept {
    return metal_prefill_a10_gdn_enabled() && fp16_out_selected();
}

void metal_gdn_wy_v3_set_override(int mode) noexcept {
    g_override_wy_v3.store(mode, std::memory_order_release);
}

bool metal_gdn_wy_v3_enabled() noexcept {
    return metal_prefill_a10_gdn_enabled() && gdn_wy_v3_selected();
}

void warm_gdn_mpp_v2_pipelines() {
    if (!metal_prefill_a10_gdn_enabled()) return;
    if (!gdn_mpp_v2_ready()) return;
    if (fp16_out_selected()) (void) gdn_mpp_v2_h16_ready();
    if (gdn_wy_v3_selected()) (void) gdn_mpp_v3_ready();
}

namespace metal_detail {

const std::string& gdn_mpp_v2_source() {
    static const std::string src = []() -> std::string {
        try {
            return read_source(STRATA_POLY_GDN_MPP_V2_SOURCE);
        } catch (...) {
            return {};
        }
    }();
    return src;
}

size_t gdn_mpp_v2_work_bytes(int rows, int v_heads, int k_heads) noexcept {
    if (rows <= 0 || v_heads <= 0 || k_heads <= 0) return 0;
    const size_t nc = size_t((rows + 63) / 64);
    const size_t qk_b = align256(nc * size_t(k_heads) * 8192ULL * 2ULL);
    const size_t vuw_b = align256(nc * size_t(v_heads) * 8192ULL * 2ULL);
    const size_t mqk_b = align256(nc * size_t(v_heads) * 4096ULL * 2ULL);
    const size_t meta_b = align256(nc * size_t(v_heads) * 132ULL * 4ULL);
    // vh is reused in place for O_raw in Stage 2/3, eliminating s_chunks completely.
    return 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b;
}

bool gdn_mpp_v2_prefill_raw(const float* qkv_src, int qkv_stride,
                            const float* z_src, int z_stride,
                            const float* a_src, const float* b_src, int ab_stride,
                            const float* conv_w, float* past,
                            const float* dt, const float* a_vec, float* state,
                            const float* o_norm, float* out,
                            void* work, size_t work_bytes,
                            int s_dim, int v_heads, int k_heads, int rows, float eps,
                            bool sigmoid_gate, void* stream, bool state_bf16) {
    return gdn_mpp_v2_dispatch(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                               conv_w, past, dt, a_vec, state, o_norm, out, /*out_h16=*/false,
                               work, work_bytes, s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

bool gdn_mpp_v2_prefill_h16_raw(const float* qkv_src, int qkv_stride,
                                const float* z_src, int z_stride,
                                const float* a_src, const float* b_src, int ab_stride,
                                const float* conv_w, float* past,
                                const float* dt, const float* a_vec, float* state,
                                const float* o_norm, void* out_h,
                                void* work, size_t work_bytes,
                                int s_dim, int v_heads, int k_heads, int rows, float eps,
                                bool sigmoid_gate, void* stream, bool state_bf16) {
    metal_detail::dense_i8_clear_prequant_for_x(out_h);
    return gdn_mpp_v2_dispatch(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                               conv_w, past, dt, a_vec, state, o_norm, out_h, /*out_h16=*/true,
                               work, work_bytes, s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

}  // namespace metal_detail

bool metal_gdn_mpp_v2_prefill(const float* qkv_src, int qkv_stride,
                              const float* z_src, int z_stride,
                              const float* a_src, const float* b_src, int ab_stride,
                              const float* conv_w, float* past,
                              const float* dt, const float* a_vec, float* state,
                              const float* o_norm, float* out,
                              int s_dim, int v_heads, int k_heads, int rows, float eps,
                              bool sigmoid_gate, void* stream, bool state_bf16) {
    if (rows < 16 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (!metal_prefill_a10_gdn_enabled()) return false;
    if (!gdn_mpp_v2_ready()) return false;
    if (state_bf16 && !(gdn_wy_v3_selected() && gdn_mpp_v3_bf16_ready()) && !gdn_mpp_v2_bf16_ready()) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0) return false;
    void* work = metal_detail::gdn_mpp_store_ensure(total_ws);
    if (!work) return false;
    return metal_detail::gdn_mpp_v2_prefill_raw(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                                conv_w, past, dt, a_vec, state, o_norm, out,
                                                work, total_ws,
                                                s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream, state_bf16);
}

bool metal_gdn_mpp_v2_prefill_h16(const float* qkv_src, int qkv_stride,
                                  const float* z_src, int z_stride,
                                  const float* a_src, const float* b_src, int ab_stride,
                                  const float* conv_w, float* past,
                                  const float* dt, const float* a_vec, float* state,
                                  const float* o_norm, void* out_h,
                                  int s_dim, int v_heads, int k_heads, int rows, float eps,
                                  bool sigmoid_gate, void* stream, bool state_bf16) {
    if (rows < 16 || s_dim != 128 || v_heads <= 0 || k_heads <= 0 || (v_heads % k_heads) != 0) return false;
    if (!metal_gdn_mpp_v2_fp16_out_enabled()) return false;
    if (!out_h || (reinterpret_cast<uintptr_t>(out_h) & 7u) != 0u) return false;
    if (!gdn_mpp_v2_ready() || !gdn_mpp_v2_h16_ready()) return false;
    if (state_bf16 && !(gdn_wy_v3_selected() && gdn_mpp_v3_bf16_ready()) && !gdn_mpp_v2_bf16_ready()) return false;
    const size_t total_ws = metal_detail::gdn_mpp_v2_work_bytes(rows, v_heads, k_heads);
    if (total_ws == 0) return false;
    void* work = metal_detail::gdn_mpp_store_ensure(total_ws);
    if (!work) return false;
    return metal_detail::gdn_mpp_v2_prefill_h16_raw(qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                                    conv_w, past, dt, a_vec, state, o_norm, out_h,
                                                    work, total_ws,
                                                    s_dim, v_heads, k_heads, rows, eps, sigmoid_gate, stream,
                                                    state_bf16);
}

}  // namespace strata::poly
