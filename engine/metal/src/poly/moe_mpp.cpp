// metal/src/poly/moe_mpp.cpp - Apple10 Metal 4 MPP COOP_K4 runtime probe, zero-sync GPU-planned MoE,
// and direct-dequant dense/verify GEMM launchers for strata-poly.
#include "moe_mpp.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/types.hpp"
#include "launch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace strata::poly::metal_detail {
namespace {

std::atomic<int> g_override_moe_mpp{-1};
std::atomic<int> g_override_mpp_verify{-1};
std::atomic<int> g_override_moe_min{-1};
std::atomic<int> g_override_gemm64{-1};
std::atomic<int> g_override_moe_combine{-1};
std::atomic<int> g_override_agg_mpp_tg{-1};

bool env_flag_default0(const char* name) {
    const char* v = std::getenv(name);
    return v && std::string_view(v) == "1";
}

// STRATA_METAL_AGG_MPP_TG: unset / auto / 1 -> enabled; 0 -> disabled (for clean A/B rollback).
bool agg_mpp_tg_enabled() noexcept {
    const int ov = g_override_agg_mpp_tg.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_AGG_MPP_TG");
        if (!v || !*v) return true;
        auto eq = [&](const char* lit) noexcept {
            for (size_t i = 0;; ++i) {
                unsigned char a = static_cast<unsigned char>(v[i]);
                unsigned char b = static_cast<unsigned char>(lit[i]);
                if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
                if (a != b) return false;
                if (b == 0) return true;
            }
        };
        return !(eq("0") || eq("off") || eq("false") || eq("no"));
    }();
    return on;
}

// STRATA_METAL_MOE_MPP_TG=0 puts metal_moe_mpp_run back on poly_moe_gu6/down6 (A/B); default 1
bool moe_mpp_tg_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_MOE_MPP_TG");
        return !(v && std::string_view(v) == "0");
    }();
    return on;
}

// The threadgroup-staged prefill tile (moe_mpp.metal's poly_moe_{gu,down}_tg): rows, outputs, values a step, SIMD groups
// gu: gate and up tiles of 32 outputs each (16 KB of fp16 weights a step, as 64 outputs of poly_mm); down: 64 outputs.
// Measured on the M5 Ultra (Qwen4-35B-A3B UD-Q4_K_XL, 4K prefill): gu 64 outputs, TK=32, TM=128 and SG=2 were slower.
constexpr uint32_t kTgTM = 64, kTgTK = 64, kTgSG = 4, kTgGuTN = 32, kTgDnTN = 64;

int moe_verify_min_rows() {
    const int ov = g_override_moe_min.load(std::memory_order_relaxed);
    if (ov > 0) return std::clamp(ov, 4, 64);
    static const int val = [] {
        const char* v = std::getenv("STRATA_METAL_MPP_MOE_MIN");
        if (v && *v) {
            const int parsed = std::atoi(v);
            if (parsed >= 4 && parsed <= 64) return parsed;
        }
        return 8;
    }();
    return val;
}

const char* mpp_type_name(int t) noexcept {
    switch (t) {
    case 2:  return "q4_0";
    case 6:  return "q5_0";
    case 7:  return "q5_1";
    case 8:  return "q8_0";
    case 10: return "q2_K";
    case 11: return "q3_K";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 16: return "iq2_xxs";
    case 17: return "iq2_xs";
    case 18: return "iq3_xxs";
    case 20: return "iq4_nl";
    case 21: return "iq3_s";
    case 22: return "iq2_s";
    case 23: return "iq4_xs";
    case 40: return "nvfp4";
    default: return nullptr;
    }
}

const std::string& moe_mpp_source() {
    static const std::string src =
        "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n" +
        read_source(STRATA_POLY_QUANT_COMMON) + read_source(STRATA_POLY_DEQUANT_SOURCE) +
        read_source(STRATA_POLY_MOE_MPP_SOURCE);
    return src;
}

bool moe_mpp_ready() {
    static const bool ok = [] {
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_moe_mpp", moe_mpp_source().c_str(), "poly_moe_plan_scan", err) != nullptr;
    }();
    return ok;
}

bool moe_mpp_tg_exact_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = moe_mpp_source();
            const bool gu_ok = strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(),
                                                    "poly_moe_gu_tg_exact_q4_K_64_32_64_4", err) != nullptr;
            const bool dn_ok = strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(),
                                                    "poly_moe_down_tg_ye_exact_q4_K_64_64_64_4", err) != nullptr;
            return gu_ok && dn_ok;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const char* kCoopProbeSource = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct CoopProbeArgs { device int* out; };
template <int TN>
kernel void poly_coop_layout(constant CoopProbeArgs& a [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16, TN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    const int cap = int(r.get_capacity());
    for (uint16_t i = 0; i < r.get_capacity() && i < 128; ++i) {
        const auto ix = r.get_multidimensional_index(i);
        device int* o = a.out + (int(lane) * 128 + int(i)) * 4;
        o[0] = ix[0];
        o[1] = ix[1];
        o[2] = cap;
        o[3] = 0;
    }
}
template [[host_name("poly_coop_layout_16")]] kernel decltype(poly_coop_layout<16>) poly_coop_layout<16>;
template [[host_name("poly_coop_layout_32")]] kernel decltype(poly_coop_layout<32>) poly_coop_layout<32>;
template [[host_name("poly_coop_layout_64")]] kernel decltype(poly_coop_layout<64>) poly_coop_layout<64>;
)MSL";

bool probe_coop_k4_hw() {
    if (!is_apple10()) return false;
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    std::string err;
    const char* tiles[3] = {"poly_coop_layout_16", "poly_coop_layout_32", "poly_coop_layout_64"};
    MTL::ComputePipelineState* pipes[3]{};
    for (int t = 0; t < 3; ++t) {
        pipes[t] = strata::poly::metal_detail::pipeline("poly_coop_probe", kCoopProbeSource, tiles[t], err);
        if (!pipes[t]) return false;
    }
    constexpr size_t kInts = 32 * 128 * 4;
    // Process-lifetime RAII buffer: never call free_device() inside probe_coop_k4_hw() because free_device()
    // runs synchronize_all(true) across every stream and would deadlock an in-flight Metal doorbell.
    struct CoopProbeBuf {
        void* ptr = nullptr;
        explicit CoopProbeBuf(size_t bytes) {
            if (gpu::malloc_device_raw(&ptr, bytes) != gpu::kSuccess) ptr = nullptr;
        }
        ~CoopProbeBuf() {
            if (ptr) {
                gpu::device_synchronize();
                gpu::free_device(ptr);
            }
        }
    };
    static CoopProbeBuf probe_buf(kInts * sizeof(int));
    void* dev_buf = probe_buf.ptr;
    if (!dev_buf) return false;
    gpu::Stream st = nullptr;
    if (gpu::stream_create(&st) != gpu::kSuccess) return false;
    struct CoopProbeArgs { const void* out; };
    std::vector<int> host(kInts, 0);
    bool ok = true;
    for (int t = 0; t < 3 && ok; ++t) {
        if (gpu::memset_async(dev_buf, 0, kInts * sizeof(int), st) != gpu::kSuccess) {
            ok = false;
            break;
        }
        CoopProbeArgs a{dev_buf};
        const void* ptrs[1] = {dev_buf};
        const gpu::metal::Access modes[1] = {gpu::metal::Access::W};
        const size_t sizes[1] = {kInts * sizeof(int)};
        if (gpu::metal::dispatch(st, pipes[t], &a, sizeof(a), {1, 1, 1}, {32, 1, 1}, 0,
                                 {ptrs, 1, true, nullptr, modes, sizes}) != gpu::kSuccess ||
            gpu::memcpy_async(host.data(), dev_buf, kInts * sizeof(int), gpu::kDeviceToHost, st) != gpu::kSuccess ||
            gpu::stream_synchronize(st) != gpu::kSuccess) {
            ok = false;
            break;
        }
        for (int l = 0; l < 32 && ok; ++l) {
            const int* q = host.data() + l * 128 * 4;
            const int cap = q[2];
            if (cap <= 0 || cap > 128 || (cap % 8) != 0) {
                ok = false;
                break;
            }
            for (int i = 0; i + 3 < cap && ok; i += 4) {
                if ((q[i * 4] & 3) != 0) {
                    ok = false;
                    break;
                }
                for (int j = 1; j < 4; ++j) {
                    if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) {
                        ok = false;
                        break;
                    }
                }
            }
            for (int i = 0; i < cap / 2 && ok; i += 4) {
                if (q[(i + cap / 2) * 4] != q[i * 4] + 16 ||
                    q[(i + cap / 2) * 4 + 1] != q[i * 4 + 1] ||
                    (q[i * 4] & 31) >= 16) {
                    ok = false;
                    break;
                }
            }
        }
    }
    gpu::stream_destroy(st);
    return ok;
}

struct MoeMppScratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~MoeMppScratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    // A grown scratch's old buffer is freed before the caller encodes anything with the new one.  free_device()
    // first flushes every stream's pending command buffer and waits for all submitted work (synchronize_all), so
    // nothing in flight still reads it; and an allocation a recorded graph's dispatch names stays held by that graph
    // (the runtime disposes it only when the graph lets go).  While `stream` is capturing, the old buffers stay in
    // `retired` and are freed at the next call outside a capture.  Growth happens a few times a process.
    // may_sync=false (the verify hook, which can run inside a doorbell step whose encodeWait a synchronize_all would
    // deadlock against) only retires; a later prompt pass (may_sync) frees them.
    void* ensure(size_t need, void* stream, bool may_sync) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        if (may_sync && !retired.empty() && !gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            for (void* p : retired) gpu::free_device(p);
            retired.clear();
        }
        return buf;
    }
};

MoeMppScratch& moe_mpp_scratch() {
    static MoeMppScratch s;
    return s;
}

bool is_small_mem_mac() {
    static const bool small = [] {
        gpu::DeviceProp prop{};
        return gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
               prop.totalGlobalMem <= (size_t(24) << 30);
    }();
    return small;
}

struct MoePlanArgs {
    const void* p[11]{};
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t ms = 1;
    uint32_t n_blocks = 0;
    uint32_t block_th = 1024;
    uint32_t n_embd = 0;
    uint32_t max_rows = 0;
};
static_assert(sizeof(MoePlanArgs) == 120);

struct MoeMppArgs {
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
static_assert(sizeof(MoeMppArgs) == 88);

struct MoeCombineArgs {
    const void* p[4]{};
    uint32_t n_tok = 0;
    uint32_t n_embd = 0;
    uint32_t topk = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeCombineArgs) == 48);

struct MmK4Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t ld = 0;
    int ni = 0, no = 0, rows = 0, pad = 0;
};
static_assert(sizeof(MmK4Args) == 64);

static size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

bool run_moe_mpp_chunk(const void* const* table, int gu_type, int d_type,
                       size_t up_off, size_t down_off, int n_expert, int n_used,
                       int n_embd, int n_ff, int n, float clamp_limit,
                       const float* xn, const int32_t* ids, float* dx,
                       const float* d_wts, float* fo, void* stream, bool tg,
                       bool may_sync) {
    const int64_t n_ent64 = int64_t(n) * int64_t(n_used);
    if (n_ent64 <= 0 || n_ent64 > 65536) return false;
    const bool use_combine = tg && d_wts != nullptr && fo != nullptr;
    const uint32_t n_ent = uint32_t(n_ent64);
    const uint32_t avg_r = n_ent / std::max<uint32_t>(1u, uint32_t(n_expert));
    const uint32_t ms = tg ? kTgTM / 16u : ((n <= 32 || avg_r <= 4u) ? 1u : ((avg_r <= 24u) ? 2u : 4u));
    const uint32_t block_th = 256u;
    const uint32_t n_blocks = (n_ent + block_th - 1u) / block_th;
    const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), n_ent);
    const uint32_t max_rows = ((n_ent + 15u * act_exp_max + 15u) / 16u) * 16u;
    const uint32_t max_tiles = act_exp_max + n_ent / (16u * ms) + 1u;

    const size_t bcnt_b = align256(size_t(n_blocks) * size_t(n_expert) * sizeof(uint32_t));
    const size_t boff_b = bcnt_b;
    const size_t eoff_b = align256(size_t(n_expert) * sizeof(uint32_t));
    const size_t tiles_b = align256(size_t(max_tiles) * 2ULL * sizeof(int32_t));
    const size_t meta_b = 256ULL;
    const size_t stok_b = align256(size_t(max_rows) * sizeof(int32_t));
    const size_t sent_b = stok_b;
    const size_t pos_b = use_combine ? align256(size_t(n_ent) * sizeof(int32_t)) : 0ULL;
    const size_t xs_b = align256(size_t(max_rows) * size_t(n_embd) * sizeof(uint16_t));
    const size_t hs_b = align256(size_t(max_rows) * size_t(n_ff) * sizeof(uint16_t));
    const size_t ye_b = use_combine ? align256(size_t(max_rows) * size_t(n_embd) * sizeof(float)) : 0ULL;
    const size_t total_b = bcnt_b + boff_b + eoff_b + tiles_b + meta_b + stok_b + sent_b + pos_b + xs_b + hs_b + ye_b;

    uint8_t* base = static_cast<uint8_t*>(moe_mpp_scratch().ensure(total_b, stream, may_sync));
    if (!base) return false;
    size_t off = 0;
    auto take = [&](size_t sz) -> void* { void* p = base + off; off += sz; return p; };
    void* bcnt = take(bcnt_b);
    void* boff = take(boff_b);
    void* eoff = take(eoff_b);
    void* tiles = take(tiles_b);
    void* meta = take(meta_b);
    void* srt_tok = take(stok_b);
    void* srt_ent = take(sent_b);
    void* pos = use_combine ? take(pos_b) : nullptr;
    void* xs = take(xs_b);
    void* hs = take(hs_b);
    void* ye = use_combine ? take(ye_b) : nullptr;

    const auto& src = moe_mpp_source();
    MoePlanArgs pa{};
    pa.p[0] = ids;
    pa.p[1] = bcnt;
    pa.p[2] = boff;
    pa.p[3] = eoff;
    pa.p[4] = tiles;
    pa.p[5] = meta;
    pa.p[6] = srt_tok;
    pa.p[7] = srt_ent;
    pa.p[8] = xn;
    pa.p[9] = xs;
    pa.p[10] = pos;
    pa.n_ent = n_ent;
    pa.topk = uint32_t(n_used);
    pa.n_expert = uint32_t(n_expert);
    pa.ms = ms;
    pa.n_blocks = n_blocks;
    pa.block_th = block_th;
    pa.n_embd = uint32_t(n_embd);
    pa.max_rows = max_rows;

    const size_t ids_b = size_t(n_ent) * sizeof(int32_t);
    const size_t xn_b = size_t(n) * size_t(n_embd) * sizeof(float);
    const size_t dx_b = size_t(n_ent) * size_t(n_embd) * sizeof(float);
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);

    // 1. poly_moe_plan_hist
    {
        const void* r[2] = {ids, bcnt};
        const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[2] = {ids_b, bcnt_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_hist", pa, stream,
                 {n_blocks, 1u, 1u}, block_th, {r, 2, true, nullptr, m, sz});
    }
    // 2. poly_moe_plan_scan
    {
        const uint32_t scan_th = std::min<uint32_t>(1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
        const void* r[5] = {bcnt, boff, eoff, tiles, meta};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[5] = {bcnt_b, boff_b, eoff_b, tiles_b, meta_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_scan", pa, stream,
                 {1u, 1u, 1u}, scan_th, {r, 5, true, nullptr, m, sz});
    }
    // 3a. poly_moe_clear_tok
    {
        const void* r[3] = {meta, srt_tok, srt_ent};
        const gpu::metal::Access m[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[3] = {meta_b, stok_b, sent_b};
        dispatch("poly_moe_mpp", src, "poly_moe_clear_tok", pa, stream,
                 {(max_rows + 255u) / 256u, 1u, 1u}, 256u, {r, 3, true, nullptr, m, sz});
    }
    // 3b. poly_moe_plan_place
    {
        const void* r[6] = {ids, boff, eoff, srt_tok, srt_ent, pos};
        const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[6] = {ids_b, boff_b, eoff_b, stok_b, sent_b, pos_b};
        dispatch("poly_moe_mpp", src, "poly_moe_plan_place", pa, stream,
                 {n_blocks, 1u, 1u}, block_th, {r, use_combine ? 6u : 5u, true, nullptr, m, sz});
    }
    // 4. poly_moe_gather_f16
    if (prof) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                    uint64_t(n_ent) * uint64_t(n_embd) * 6ULL, 0ULL});
    }
    {
        const void* r[4] = {meta, srt_tok, xn, xs};
        const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[4] = {meta_b, stok_b, xn_b, xs_b};
        dispatch("poly_moe_mpp", src, "poly_moe_gather_f16", pa, stream,
                 {max_rows, 1u, 1u}, 256u, {r, 4, true, nullptr, m, sz});
    }

    const uint32_t gu_row = uint32_t(quant::row_bytes(gu_type, n_embd));
    const uint32_t d_row = uint32_t(quant::row_bytes(d_type, n_ff));
    auto is_wide_type = [](int t) { return t == 7 || t == 8 || t == 12 || t == 13 || t == 14; };
    const bool wide_gu = (ms >= 2u) && (n_ff >= 256) && is_wide_type(gu_type);
    const bool wide_dn = (ms >= 2u) && (n_embd >= 512) && is_wide_type(d_type);
    const uint32_t gu_tn = wide_gu ? 32u : 16u;
    const uint32_t gu_sg = (ms == 1u) ? 2u : 4u;
    const uint32_t dn_tn = wide_dn ? 64u : 32u;
    const uint32_t dn_sg = (ms == 1u || wide_dn) ? 2u : 4u;

    // 5. poly_moe_gu (fused Gate + Up + SwiGLU -> HS fp16)
    {
        MoeMppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = xs;
        ma.p[2] = hs;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = srt_ent;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t est_e = std::min<uint64_t>(uint64_t(n_expert), uint64_t(n_ent));
            const uint64_t b = 2ULL * uint64_t(gu_row) * uint64_t(n_ff) * est_e +
                               2ULL * uint64_t(n_ent) * uint64_t(n_embd) +
                               2ULL * uint64_t(n_ent) * uint64_t(n_ff);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        4ULL * uint64_t(n_ent) * uint64_t(n_ff) * uint64_t(n_embd)});
        }
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[5] = {size_t(n_expert) * sizeof(void*), xs_b, hs_b, tiles_b, meta_b};
        const std::string kname = tg
            ? std::string("poly_moe_gu_tg_") + mpp_type_name(gu_type) + "_" + std::to_string(kTgTM) + "_" +
                  std::to_string(kTgGuTN) + "_" + std::to_string(kTgTK) + "_" + std::to_string(kTgSG)
            : std::string("poly_moe_gu6_") + mpp_type_name(gu_type) + "_" +
                  std::to_string(ms) + "_" + std::to_string(gu_tn) + "_" + std::to_string(gu_sg);
        const uint32_t gx = tg ? (uint32_t(n_ff) + kTgGuTN - 1u) / kTgGuTN
                               : (uint32_t(n_ff) + gu_tn * gu_sg - 1u) / (gu_tn * gu_sg);
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, stream,
                 {gx, max_tiles, 1u}, (tg ? kTgSG : gu_sg) * 32u, {ma.p, 5, true, table, m, sz, true});
    }

    // 6. poly_moe_down (coalesced sorted YE + poly_moe_combine when use_combine, else scatter into dx_)
    {
        MoeMppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = hs;
        ma.p[2] = use_combine ? ye : static_cast<void*>(dx);
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = use_combine ? nullptr : srt_ent;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        if (prof) {
            const uint64_t est_e = std::min<uint64_t>(uint64_t(n_expert), uint64_t(n_ent));
            const uint64_t b = uint64_t(d_row) * uint64_t(n_embd) * est_e +
                               2ULL * uint64_t(n_ent) * uint64_t(n_ff) +
                               4ULL * uint64_t(n_ent) * uint64_t(n_embd);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b,
                                        2ULL * uint64_t(n_ent) * uint64_t(n_embd) * uint64_t(n_ff)});
        }
        const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[6] = {size_t(n_expert) * sizeof(void*), hs_b, use_combine ? ye_b : dx_b, tiles_b, meta_b, sent_b};
        const std::string kname = use_combine
            ? std::string("poly_moe_down_tg_ye_") + mpp_type_name(d_type) + "_" + std::to_string(kTgTM) + "_" +
                  std::to_string(kTgDnTN) + "_" + std::to_string(kTgTK) + "_" + std::to_string(kTgSG)
            : (tg
                ? std::string("poly_moe_down_tg_") + mpp_type_name(d_type) + "_" + std::to_string(kTgTM) + "_" +
                      std::to_string(kTgDnTN) + "_" + std::to_string(kTgTK) + "_" + std::to_string(kTgSG)
                : std::string("poly_moe_down6_") + mpp_type_name(d_type) + "_" +
                      std::to_string(ms) + "_" + std::to_string(dn_tn) + "_" + std::to_string(dn_sg));
        const uint32_t gx = tg ? (uint32_t(n_embd) + kTgDnTN - 1u) / kTgDnTN
                               : (uint32_t(n_embd) + dn_tn * dn_sg - 1u) / (dn_tn * dn_sg);
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, stream,
                 {gx, max_tiles, 1u}, (tg ? kTgSG : dn_sg) * 32u,
                 {ma.p, use_combine ? 5u : 6u, true, table, m, sz, true});
    }

    // 7. poly_moe_combine (coalesced weighted sum from YE[pos[t, k], d] added into fo[t, d])
    if (use_combine) {
        MoeCombineArgs ca{};
        ca.p[0] = ye;
        ca.p[1] = pos;
        ca.p[2] = d_wts;
        ca.p[3] = fo;
        ca.n_tok = uint32_t(n);
        ca.n_embd = uint32_t(n_embd);
        ca.topk = uint32_t(n_used);
        const size_t wts_b = size_t(n_ent) * sizeof(float);
        const size_t fo_b = size_t(n) * size_t(n_embd) * sizeof(float);
        if (prof) {
            const uint64_t b = 4ULL * uint64_t(n_embd) * uint64_t(n) * (uint64_t(n_used) + 2ULL) +
                               8ULL * uint64_t(n_ent);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b,
                                        2ULL * uint64_t(n_embd) * uint64_t(n) * uint64_t(n_used)});
        }
        const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t sz[4] = {ye_b, pos_b, wts_b, fo_b};
        const uint64_t total_elems = uint64_t(n) * uint64_t(n_embd);
        const uint32_t gx = uint32_t((total_elems + 255ULL) / 256ULL);
        dispatch("poly_moe_mpp", src, "poly_moe_combine", ca, stream,
                 {gx, 1u, 1u}, 256u, {ca.p, 4u, true, nullptr, m, sz});
    }
    return true;
}

int moe_mpp_env_mode() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_MOE_MPP");
    return env;
}

}  // namespace

bool coop_k4() {
    if (mm_backend() != MmBackend::Metal4Mpp) return false;
    static const bool ok = probe_coop_k4_hw();
    return ok;
}

bool moe_mpp_enabled() {
    if (mm_backend() != MmBackend::Metal4Mpp) return false;
    const int ov = g_override_moe_mpp.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const int env = moe_mpp_env_mode();
    if (env >= 0) return env != 0;
    return auto_moe_mpp(hw_topo(), gpu::metal::optimize()) && coop_k4();
}

bool moe_mpp_explicit() {
    if (g_override_moe_mpp.load(std::memory_order_relaxed) >= 0) return true;
    return moe_mpp_env_mode() >= 0;
}

OnlineBanditPick pick_moe_dq(OnlineTwoWayBandit& tuner, int gu_type, int d_type, int experts, int embd, int ff) {
    if (!gpu::metal::optimize() || !metal_autotune_enabled() || hw_topo().gpu_cores < 16 ||
        metal_moe_mpp_ready_for(gu_type, d_type, experts, embd, ff))
        return {};
    return tuner.pick();
}

bool gemm64_enabled() {
    if (mm_backend() != MmBackend::Metal4Mpp) return false;
    const int ov = g_override_gemm64.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_GEMM64");
        if (!v || !*v) return -1;
        return std::string_view(v) == "1" ? 1 : 0;
    }();
    if (env >= 0) return env == 1;
    return moe_mpp_enabled() || mpp_verify_enabled();
}

bool moe_mpp_combine_enabled() {
    const int ov = g_override_moe_combine.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_MOE_MPP_COMBINE");
        return !(v && std::string_view(v) == "0");
    }();
    return on;
}

bool mpp_verify_enabled() {
    const int ov = g_override_mpp_verify.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool on = env_flag_default0("STRATA_METAL_MPP_VERIFY");
    return on;
}

void set_mpp_overrides_for_test(int moe_mpp, int mpp_verify, int moe_min_rows,
                                int gemm64, int moe_combine, int agg_mpp_tg) {
    g_override_moe_mpp.store(moe_mpp, std::memory_order_relaxed);
    g_override_mpp_verify.store(mpp_verify, std::memory_order_relaxed);
    g_override_moe_min.store(moe_min_rows, std::memory_order_relaxed);
    g_override_gemm64.store(gemm64, std::memory_order_relaxed);
    g_override_moe_combine.store(moe_combine, std::memory_order_relaxed);
    g_override_agg_mpp_tg.store(agg_mpp_tg, std::memory_order_relaxed);
}

bool metal_moe_mpp_tg_subbatch_ready(int gu_type, int d_type, int n_embd, int n_ff) noexcept {
    if (mm_backend() != MmBackend::Metal4Mpp || !gpu::metal::optimize()) return false;
    if (!agg_mpp_tg_enabled()) return false;
    // Static TK=64 in matmul2d requires both K dims (n_embd for gu, n_ff for down) to be multiples of 64.
    if (n_embd <= 0 || (n_embd % 64) != 0 || n_ff <= 0 || (n_ff % 64) != 0) return false;
    if (!mpp_k4_type_supported(gu_type) || !mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    if (!gi || !di || (n_embd % gi->blck) != 0 || (n_ff % di->blck) != 0) return false;
    return moe_mpp_tg_exact_ready();
}

bool metal_moe_mpp_tg_subbatch(const MoeMppTgSubbatchParams& p) {
    if (!metal_moe_mpp_tg_subbatch_ready(p.gu_type, p.d_type, p.n_embd, p.n_ff)) return false;
    if (!p.d_gu_ptrs || !p.d_dn_ptrs || !p.h_gu_ptrs || !p.h_dn_ptrs) return false;
    if (!p.x_f16 || !p.hs_f16 || !p.dx_f32 || !p.d_tiles || !p.d_meta) return false;
    if (p.m_sub <= 0 || p.m_sub > 65535 || p.sub_rows <= 0 || p.n_tiles <= 0) return false;

    const char* gu_tname = mpp_type_name(p.gu_type);
    const char* dn_tname = mpp_type_name(p.d_type);
    if (!gu_tname || !dn_tname) return false;

    std::vector<const void*> uniq_gu;
    std::vector<const void*> uniq_dn;
    uniq_gu.reserve(size_t(p.m_sub));
    uniq_dn.reserve(size_t(p.m_sub));
    uint64_t active_gu = 0;
    uint64_t active_dn = 0;
    for (int j = 0; j < p.m_sub; ++j) {
        if (p.h_gu_ptrs[j]) {
            uniq_gu.push_back(p.h_gu_ptrs[j]);
            ++active_gu;
        }
        if (p.h_dn_ptrs[j]) {
            uniq_dn.push_back(p.h_dn_ptrs[j] + p.down_off);
            ++active_dn;
        }
    }
    if (active_gu == 0 || active_dn == 0) return false;
    std::sort(uniq_gu.begin(), uniq_gu.end());
    uniq_gu.erase(std::unique(uniq_gu.begin(), uniq_gu.end()), uniq_gu.end());
    std::sort(uniq_dn.begin(), uniq_dn.end());
    uniq_dn.erase(std::unique(uniq_dn.begin(), uniq_dn.end()), uniq_dn.end());

    const uint32_t gu_row = uint32_t(quant::row_bytes(p.gu_type, p.n_embd));
    const uint32_t d_row = uint32_t(quant::row_bytes(p.d_type, p.n_ff));
    const size_t gu_span = p.up_off + size_t(gu_row) * size_t(p.n_ff);
    const size_t dn_w_bytes = size_t(d_row) * size_t(p.n_embd);

    const size_t ptrs_b = size_t(p.m_sub) * sizeof(uint64_t);
    const size_t x_b = size_t(p.sub_rows) * size_t(p.n_embd) * sizeof(uint16_t);
    const size_t hs_b = size_t(p.sub_rows) * size_t(p.n_ff) * sizeof(uint16_t);
    const size_t dx_b = size_t(p.sub_rows) * size_t(p.n_embd) * sizeof(float);
    const size_t tiles_b = size_t(p.n_tiles) * 2ULL * sizeof(int32_t);
    const size_t meta_b = sizeof(uint32_t);

    const auto& src = moe_mpp_source();
    const bool prof = __builtin_expect(gpu::metal::prof_level() > 0, 0);

    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;
    std::vector<size_t> sizes;
    const size_t max_refs = 5u + std::max(uniq_gu.size(), uniq_dn.size());
    refs.reserve(max_refs);
    modes.reserve(max_refs);
    sizes.reserve(max_refs);
    auto add_ref = [&](const void* ptr, gpu::metal::Access mode, size_t sz) {
        refs.push_back(ptr);
        modes.push_back(mode);
        sizes.push_back(sz);
    };

    // 1. poly_moe_gu_tg_exact (fused Gate + Up + SwiGLU -> hs_f16)
    {
        MoeMppArgs ma{};
        ma.p[0] = p.d_gu_ptrs;
        ma.p[1] = p.x_f16;
        ma.p[2] = p.hs_f16;
        ma.p[3] = p.d_tiles;
        ma.p[4] = p.d_meta;
        ma.p[5] = nullptr;
        ma.up_off = uint64_t(p.up_off);
        ma.down_off = uint64_t(p.down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(p.n_embd);
        ma.n_ff = uint32_t(p.n_ff);
        ma.clamp_limit = p.clamp_limit;

        refs.clear();
        modes.clear();
        sizes.clear();
        add_ref(ma.p[0], gpu::metal::Access::R, ptrs_b);
        add_ref(ma.p[1], gpu::metal::Access::R, x_b);
        add_ref(ma.p[2], gpu::metal::Access::W, hs_b);
        add_ref(ma.p[3], gpu::metal::Access::R, tiles_b);
        add_ref(ma.p[4], gpu::metal::Access::R, meta_b);
        for (const void* ptr : uniq_gu) add_ref(ptr, gpu::metal::Access::R, gu_span);

        if (prof) {
            const uint64_t b = 2ULL * uint64_t(p.sub_rows) * (uint64_t(p.n_embd) + uint64_t(p.n_ff)) +
                               active_gu * uint64_t(gu_span);
            const uint64_t f = 4ULL * uint64_t(p.sub_rows) * uint64_t(p.n_ff) * uint64_t(p.n_embd);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, f});
        }
        const std::string kname = std::string("poly_moe_gu_tg_exact_") + gu_tname + "_" +
                                  std::to_string(kTgTM) + "_" + std::to_string(kTgGuTN) + "_" +
                                  std::to_string(kTgTK) + "_" + std::to_string(kTgSG);
        const uint32_t gx = (uint32_t(p.n_ff) + kTgGuTN - 1u) / kTgGuTN;
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, p.stream,
                 {gx, uint32_t(p.n_tiles), 1u}, kTgSG * 32u,
                 {refs.data(), refs.size(), true, nullptr, modes.data(), sizes.data()});
    }

    // 2. poly_moe_down_tg_ye_exact (coalesced hardware store -> dx_f32)
    {
        MoeMppArgs ma{};
        ma.p[0] = p.d_dn_ptrs;
        ma.p[1] = p.hs_f16;
        ma.p[2] = p.dx_f32;
        ma.p[3] = p.d_tiles;
        ma.p[4] = p.d_meta;
        ma.p[5] = nullptr;
        ma.up_off = uint64_t(p.up_off);
        ma.down_off = uint64_t(p.down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(p.n_embd);
        ma.n_ff = uint32_t(p.n_ff);
        ma.clamp_limit = p.clamp_limit;

        refs.clear();
        modes.clear();
        sizes.clear();
        add_ref(ma.p[0], gpu::metal::Access::R, ptrs_b);
        add_ref(ma.p[1], gpu::metal::Access::R, hs_b);
        add_ref(ma.p[2], gpu::metal::Access::W, dx_b);
        add_ref(ma.p[3], gpu::metal::Access::R, tiles_b);
        add_ref(ma.p[4], gpu::metal::Access::R, meta_b);
        for (const void* ptr : uniq_dn) add_ref(ptr, gpu::metal::Access::R, dn_w_bytes);

        if (prof) {
            const uint64_t b = 2ULL * uint64_t(p.sub_rows) * uint64_t(p.n_ff) +
                               4ULL * uint64_t(p.sub_rows) * uint64_t(p.n_embd) +
                               active_dn * uint64_t(dn_w_bytes);
            const uint64_t f = 2ULL * uint64_t(p.sub_rows) * uint64_t(p.n_embd) * uint64_t(p.n_ff);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, f});
        }
        const std::string kname = std::string("poly_moe_down_tg_ye_exact_") + dn_tname + "_" +
                                  std::to_string(kTgTM) + "_" + std::to_string(kTgDnTN) + "_" +
                                  std::to_string(kTgTK) + "_" + std::to_string(kTgSG);
        const uint32_t gx = (uint32_t(p.n_embd) + kTgDnTN - 1u) / kTgDnTN;
        dispatch("poly_moe_mpp", src, kname.c_str(), ma, p.stream,
                 {gx, uint32_t(p.n_tiles), 1u}, kTgSG * 32u,
                 {refs.data(), refs.size(), true, nullptr, modes.data(), sizes.data()});
    }

    return true;
}

bool mpp_k4_type_supported(int t) noexcept { return mpp_type_name(t) != nullptr; }

bool mpp_dense_mul_f16(const void* w, int type, int64_t nr, int64_t nc, const void* x_f16,
                       const int32_t* ids, int64_t total, float* y, int64_t ld, void* stream) {
    if (mm_backend() != MmBackend::Metal4Mpp || !mpp_verify_enabled() || !gpu::metal::optimize() || !coop_k4() ||
        !moe_mpp_ready())
        return false;
    if (nr <= 0 || nc <= 0 || total <= 0 || (nc % 32) != 0) return false;
    const char* tname = mpp_type_name(type);
    if (!tname) return false;
    const auto* info = quant::type_info(type);
    if (!info || (nc % info->blck) != 0) return false;

    const int ms = (total <= 16) ? 1 : ((total <= 32) ? 2 : 4);
    int tn = 16, sg = 2;
    if (ms == 4) {
        if (nr <= 1024) { tn = 16; sg = 1; }
        else if (nr <= 2048) { tn = 16; sg = 2; }
        else { tn = 32; sg = 2; }
    }
    MmK4Args a{};
    a.p[0] = w;
    a.p[1] = x_f16;
    a.p[2] = y;
    a.p[3] = ids;
    a.row_bytes = quant::row_bytes(type, nc);
    a.ld = uint64_t(ld);
    a.ni = int(nc);
    a.no = int(nr);
    a.rows = int(total);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(a.row_bytes) * uint64_t(nr) + 2ULL * uint64_t(total) * uint64_t(nc) +
                           4ULL * uint64_t(total) * uint64_t(nr);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, b, 2ULL * uint64_t(total) * uint64_t(nr) * uint64_t(nc)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t y_b = ids ? 0ULL : (4ULL * ((size_t(total - 1) * size_t(ld)) + size_t(nr)));
    const size_t sizes[4] = {
        size_t(a.row_bytes) * size_t(nr),
        2ULL * size_t(total) * size_t(nc),
        y_b,
        ids ? 4ULL * size_t(total) : 0ULL
    };
    const std::string kname = std::string("poly_mm_k4_f16_") + tname + "_" + std::to_string(ms) + "_" +
                              std::to_string(tn) + "_" + std::to_string(sg);
    const uint32_t gx = uint32_t((nr + int64_t(tn * sg) - 1) / int64_t(tn * sg));
    const uint32_t gy = uint32_t((total + int64_t(ms * 16) - 1) / int64_t(ms * 16));
    dispatch("poly_moe_mpp", moe_mpp_source(), kname.c_str(), a, stream,
             {gx, gy, 1u}, uint32_t(sg * 32), {a.p, ids ? 4u : 3u, true, nullptr, modes, sizes});
    return true;
}

void warm_moe_mpp_pipelines() {
    if (mm_backend() != MmBackend::Metal4Mpp) return;
    if (!(moe_mpp_enabled() || mpp_verify_enabled() || gemm64_enabled())) return;
    if (!coop_k4()) return;
    if ((moe_mpp_enabled() || mpp_verify_enabled()) && moe_mpp_ready()) {
        const auto& src = moe_mpp_source();
        std::string err;
        for (const char* k : {"poly_moe_plan_hist", "poly_moe_plan_scan", "poly_moe_clear_tok",
                              "poly_moe_plan_place", "poly_moe_gather_f16", "poly_moe_combine"}) {
            strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(), k, err);
        }
        if (moe_mpp_enabled()) {
            if (moe_mpp_tg_enabled()) {
                const std::string gu_suf = "_" + std::to_string(kTgTM) + "_" + std::to_string(kTgGuTN) + "_" +
                                           std::to_string(kTgTK) + "_" + std::to_string(kTgSG);
                const std::string dn_suf = "_" + std::to_string(kTgTM) + "_" + std::to_string(kTgDnTN) + "_" +
                                           std::to_string(kTgTK) + "_" + std::to_string(kTgSG);
                const char* dn_pfx = moe_mpp_combine_enabled() ? "poly_moe_down_tg_ye_" : "poly_moe_down_tg_";
                for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0", "iq3_xxs", "iq3_s", "iq4_xs", "nvfp4"}) {
                    const std::string gu_k = std::string("poly_moe_gu_tg_") + t + gu_suf;
                    const std::string dn_k = std::string(dn_pfx) + t + dn_suf;
                    strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(), gu_k.c_str(), err);
                    strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(), dn_k.c_str(), err);
                }
            } else {
                for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0", "iq3_xxs", "iq3_s"}) {
                    const std::string_view tv(t);
                    const bool wide = (tv == "q4_K" || tv == "q5_K" || tv == "q6_K" || tv == "q8_0");
                    const std::string gu_k = std::string("poly_moe_gu6_") + t + (wide ? "_4_32_4" : "_4_16_4");
                    const std::string dn_k = std::string("poly_moe_down6_") + t + (wide ? "_4_64_2" : "_4_32_4");
                    strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(), gu_k.c_str(), err);
                    strata::poly::metal_detail::pipeline("poly_moe_mpp", src.c_str(), dn_k.c_str(), err);
                }
            }
        }
    }
}

}  // namespace strata::poly::metal_detail

namespace strata::poly {

bool metal_moe_mpp_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff) noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp || !metal_detail::moe_mpp_enabled() ||
        !gpu::metal::optimize() || !metal_detail::coop_k4() || !metal_detail::moe_mpp_ready())
        return false;
    if (n_expert <= 0 || n_expert > 1024 || n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0)
        return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    return gi && di && (n_embd % gi->blck) == 0 && (n_ff % di->blck) == 0;
}

bool metal_moe_mpp_run(const void* const* table, int gu_type, int d_type,
                       size_t up_off, size_t down_off, int n_expert, int n_used,
                       int n_embd, int n_ff, int n, float clamp_limit,
                       const float* xn, const int32_t* ids, float* dx, void* stream,
                       const float* d_wts, float* fo, bool* combined) {
    if (combined) *combined = false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp || !metal_detail::moe_mpp_enabled() ||
        !gpu::metal::optimize() || !metal_detail::coop_k4() || !metal_detail::moe_mpp_ready())
        return false;
    const bool use_tg = metal_detail::moe_mpp_tg_enabled();
    const bool use_combine = use_tg && d_wts != nullptr && fo != nullptr && metal_detail::moe_mpp_combine_enabled();
    if (!table || !xn || !ids || (!use_combine && !dx) || n <= 0 || n_used <= 0 || n_expert <= 0 || n_expert > 1024)
        return false;
    metal_planar_q6_n8_guard_table("metal_moe_mpp_run", d_type, table, down_off, n_expert, nullptr);
    if (n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0) return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    if (!gi || !di || (n_embd % gi->blck) != 0 || (n_ff % di->blck) != 0) return false;

    // On <= 24 GiB Apple10 Macs, sub-chunk n to keep MoeMppScratch bounded with 0 CPU syncs.
    const int max_n = metal_detail::is_small_mem_mac() ? 256 : std::max(1, 65536 / std::max(1, n_used));
    for (int off = 0; off < n; off += max_n) {
        const int m = std::min(max_n, n - off);
        if (!metal_detail::run_moe_mpp_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                                             n_embd, n_ff, m, clamp_limit,
                                             xn + size_t(off) * size_t(n_embd),
                                             ids + size_t(off) * size_t(n_used),
                                             dx ? (dx + size_t(off) * size_t(n_used) * size_t(n_embd)) : nullptr,
                                             use_combine ? (d_wts + size_t(off) * size_t(n_used)) : nullptr,
                                             use_combine ? (fo + size_t(off) * size_t(n_embd)) : nullptr,
                                             stream, use_tg, /*may_sync=*/true)) {
            return false;
        }
    }
    if (combined) *combined = use_combine;
    return true;
}

bool metal_moe_mpp_verify_run(const void* const* table, int gu_type, int d_type,
                              size_t up_off, size_t down_off, int n_expert, int n_used,
                              int n_embd, int n_ff, int n, float clamp_limit,
                              const float* xn, const int32_t* ids, float* dx, void* stream) {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp || !metal_detail::mpp_verify_enabled() ||
        n < metal_detail::moe_verify_min_rows())
        return false;
    if (!gpu::metal::optimize() || !metal_detail::coop_k4() || !metal_detail::moe_mpp_ready()) return false;
    if (!table || !xn || !ids || !dx || n_used <= 0 || n_expert <= 0 || n_expert > 1024) return false;
    metal_planar_q6_n8_guard_table("metal_moe_mpp_verify_run", d_type, table, down_off, n_expert, nullptr);
    if (n_embd <= 0 || (n_embd % 32) != 0 || n_ff <= 0 || (n_ff % 16) != 0) return false;
    if (!metal_detail::mpp_k4_type_supported(gu_type) || !metal_detail::mpp_k4_type_supported(d_type)) return false;
    const auto* gi = quant::type_info(gu_type);
    const auto* di = quant::type_info(d_type);
    if (!gi || !di || (n_embd % gi->blck) != 0 || (n_ff % di->blck) != 0) return false;

    return metal_detail::run_moe_mpp_chunk(table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                                           n_embd, n_ff, n, clamp_limit, xn, ids, dx, nullptr, nullptr, stream, false,
                                           /*may_sync=*/false);
}

}  // namespace strata::poly
