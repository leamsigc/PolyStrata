// engine/metal/src/poly/repack.cpp - Load-time Planar Q8_0 (legacy), TileQ8_0_K8, and TileQ6K_N8
// repack, registry, hard guards, and Metal dispatchers.
#include "repack.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "quantized.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

struct PlanarQ8Args {
    const void* p[24]{};
    uint64_t xstride = 0;
    uint64_t ystride = 0;
    uint32_t outputs[8]{};
    int ni = 0;
    int no = 0;
    int rows = 1;
    int count = 1;
    int kind = 0;
    int pad = 0;
};
static_assert(sizeof(PlanarQ8Args) == 264);

struct PlanarRepackArgs {
    const void* src = nullptr;
    void* dst = nullptr;
    int ni = 0;
    int no = 0;
};
static_assert(sizeof(PlanarRepackArgs) == 24);

struct PlanarInplaceRepackArgs {
    void* ptr = nullptr;
    uint64_t exp_stride_bytes = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t n_exp = 1;
    int32_t pad = 0;
};
static_assert(sizeof(PlanarInplaceRepackArgs) == 32);

struct PlanarGemmF16Args {
    const void* w = nullptr;
    const void* x = nullptr;
    void* y = nullptr;
    const void* ids = nullptr;
    void* part_sk = nullptr;
    void* tile_arrive = nullptr;
    uint64_t exp_stride_bytes = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t no_full = 0;
    int32_t rows = 1;
    int32_t sk = 1;
    int32_t n_active = 1;
    int32_t x_per_expert = 0;
    int32_t grid_x = 1;
};
static_assert(sizeof(PlanarGemmF16Args) == 88);

struct PlanarIdsQ8_1Args {
    const void* p[4]{};
    uint64_t offset = 0;
    uint64_t x_stride = 0;
    uint64_t y_stride = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t count = 0;
    int32_t x_every = 1;
};
static_assert(sizeof(PlanarIdsQ8_1Args) == 72);

struct PlanarEntry {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    size_t elem_bytes = 0;
    size_t stride_bytes = 0;  // 0 = contiguous [lo, hi)
    PlanarPackFormat fmt = PlanarPackFormat::Q8_0_Legacy;
    int64_t n_in = 0;
    int64_t n_out = 0;
};

struct PlanarRegistry {
    std::mutex mu;
    std::vector<PlanarEntry> entries;
    std::atomic<bool> active_all{false};
    std::atomic<bool> active_legacy_q8{false};
};

PlanarRegistry& registry() {
    static PlanarRegistry r;
    return r;
}

void refresh_registry_flags_locked(PlanarRegistry& r) noexcept {
    bool any_legacy = false;
    for (const auto& e : r.entries) {
        if (e.fmt == PlanarPackFormat::Q8_0_Legacy) {
            any_legacy = true;
            break;
        }
    }
    r.active_all.store(!r.entries.empty(), std::memory_order_release);
    r.active_legacy_q8.store(any_legacy, std::memory_order_release);
}

const std::string& repack_raw_source() {
    static const std::string raw = metal_detail::read_source(STRATA_POLY_REPACK_SOURCE);
    return raw;
}

const std::string& repack_source() {
    static const std::string src =
        std::string("#include <metal_stdlib>\nusing namespace metal;\n") +
        repack_raw_source();
    return src;
}

const std::string& repack_a10_source() {
    static const std::string src =
        std::string("#define POLY_REPACK_A10 1\n"
                    "#include <metal_stdlib>\n"
                    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                    "using namespace metal;\n"
                    "using namespace mpp::tensor_ops;\n") +
        repack_raw_source();
    return src;
}

bool env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && std::string_view(v) == "1";
}

std::atomic<int> g_override_planar_q6k_tm32_ft1{-1};

uint32_t planar_fast_grid_x(const PlanarQ8Args& a, uint32_t nr, uint32_t nsg) {
    uint32_t total_sg = 0;
    if (a.kind == 9) {
        for (int j = 0; j < a.count; ++j) total_sg += (a.outputs[j] + nr - 1u) / nr;
    } else {
        total_sg = (uint32_t(a.no) + nr - 1u) / nr;
    }
    return (total_sg + nsg - 1u) / nsg;
}

inline uint32_t cpu_rd32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

inline void cpu_wr32(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(uint32_t));
}

void repack_q8_0_sb_to_k8(const uint8_t* src_sb, uint8_t* dst_sb) noexcept {
    uint32_t tmp_t[64];
    uint16_t tmp_d[8];
    for (uint32_t p = 0; p < 4u; ++p) {
        const uint8_t* b0 = src_sb + size_t(2u * p) * 34ULL;
        const uint8_t* b1 = b0 + 34ULL;
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint32_t base = (4u * p + q) * 4u;
            tmp_t[base + 0u] = cpu_rd32(b0 + 2u + 4u * q);
            tmp_t[base + 1u] = cpu_rd32(b0 + 18u + 4u * q);
            tmp_t[base + 2u] = cpu_rd32(b1 + 2u + 4u * q);
            tmp_t[base + 3u] = cpu_rd32(b1 + 18u + 4u * q);
        }
    }
    for (uint32_t b = 0; b < 8u; ++b) {
        std::memcpy(&tmp_d[b], src_sb + size_t(b) * 34ULL, sizeof(uint16_t));
    }
    std::memcpy(dst_sb, tmp_t, 256ULL);
    std::memcpy(dst_sb + 256ULL, tmp_d, 16ULL);
}

void repack_q6_k_block_body(const uint8_t* src_blk, uint8_t* dst_body) noexcept {
    const uint8_t* ql = src_blk;
    const uint8_t* qh = src_blk + 128ULL;
    const uint8_t* sc = src_blk + 192ULL;
    for (uint32_t q = 0; q < 4u; ++q) {
        const uint32_t q4 = 4u * q;
        uint8_t* w0 = dst_body + size_t(q) * 16ULL;
        cpu_wr32(w0 +  0u, cpu_rd32(ql +  0u + q4));
        cpu_wr32(w0 +  4u, cpu_rd32(ql + 16u + q4));
        cpu_wr32(w0 +  8u, cpu_rd32(ql + 32u + q4));
        cpu_wr32(w0 + 12u, cpu_rd32(ql + 48u + q4));

        uint8_t* w1 = dst_body + size_t(4u + q) * 16ULL;
        cpu_wr32(w1 +  0u, cpu_rd32(ql +  64u + q4));
        cpu_wr32(w1 +  4u, cpu_rd32(ql +  80u + q4));
        cpu_wr32(w1 +  8u, cpu_rd32(ql +  96u + q4));
        cpu_wr32(w1 + 12u, cpu_rd32(ql + 112u + q4));

        uint8_t* wh = dst_body + size_t(8u + q) * 16ULL;
        cpu_wr32(wh +  0u, cpu_rd32(qh +  0u + q4));
        cpu_wr32(wh +  4u, cpu_rd32(qh + 16u + q4));
        cpu_wr32(wh +  8u, cpu_rd32(qh + 32u + q4));
        cpu_wr32(wh + 12u, cpu_rd32(qh + 48u + q4));
    }
    std::memcpy(dst_body + 192ULL, sc, 16ULL);
}

void repack_q6_k_stripe_to_n8(const uint8_t* src_stripe, uint8_t* dst_stripe,
                              size_t nb, size_t rows_in_stripe) noexcept {
    if (rows_in_stripe == 8ULL) {
        for (size_t sb = 0; sb < nb; ++sb) {
            uint8_t* tile = dst_stripe + sb * 1680ULL;
            for (size_t tr = 0; tr < 8ULL; ++tr) {
                const uint8_t* blk = src_stripe + (tr * nb + sb) * 210ULL;
                repack_q6_k_block_body(blk, tile + tr * 208ULL);
                std::memcpy(tile + 1664ULL + tr * 2ULL, blk + 208ULL, sizeof(uint16_t));
            }
        }
    } else {
        uint8_t* d_base = dst_stripe + rows_in_stripe * nb * 208ULL;
        for (size_t sb = 0; sb < nb; ++sb) {
            for (size_t tr = 0; tr < rows_in_stripe; ++tr) {
                const size_t idx = sb * rows_in_stripe + tr;
                const uint8_t* blk = src_stripe + (tr * nb + sb) * 210ULL;
                repack_q6_k_block_body(blk, dst_stripe + idx * 208ULL);
                std::memcpy(d_base + idx * 2ULL, blk + 208ULL, sizeof(uint16_t));
            }
        }
    }
}

// Lazily allocated per-stream ring of single-dispatch deterministic Split-K scratch slots.
// Each stream gets its own non-aliasing buffers (no cross-stream race), and a 4-slot ring avoids
// aliasing between back-to-back sk > 1 dispatches inside a single ParallelScope(stream, true).
// Never allocated during repack (guarantees 0 B live/peak GPU delta during repack).
struct PlanarSplitKScratch {
    static constexpr size_t kRingSlots = 4ULL;
    static constexpr size_t kMaxArriveTiles = 1024ULL;
    static constexpr size_t kSlotPartBytes = 8ULL * 16ULL * 512ULL * sizeof(float);  // 256 KiB
    static constexpr size_t kSlotArriveBytes = kMaxArriveTiles * sizeof(uint32_t);   // 4 KiB

    struct Slot {
        void* part = nullptr;
        void* arrive = nullptr;
        size_t part_bytes = 0;
        size_t arrive_bytes = 0;
    };

    struct StreamRing {
        void* part_base = nullptr;
        void* arrive_base = nullptr;
        uint32_t cursor = 0;
        bool failed = false;
    };

    std::mutex mu;
    std::unordered_map<void*, StreamRing> by_stream;
    std::vector<void*> retired;

    ~PlanarSplitKScratch() {
        bool any = !retired.empty();
        for (const auto& kv : by_stream) {
            if (kv.second.part_base || kv.second.arrive_base) any = true;
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : by_stream) {
                if (kv.second.part_base) gpu::free_device(kv.second.part_base);
                if (kv.second.arrive_base) gpu::free_device(kv.second.arrive_base);
            }
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool acquire(void* stream, size_t need_part_bytes, size_t need_tiles, Slot& out) {
        if (need_part_bytes > kSlotPartBytes || need_tiles > kMaxArriveTiles) return false;
        std::lock_guard<std::mutex> lk(mu);
        auto& ring = by_stream[stream];
        if (ring.failed) return false;
        if (!ring.part_base || !ring.arrive_base) {
            if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
            const size_t total_part = kRingSlots * kSlotPartBytes;
            const size_t total_arrive = kRingSlots * kSlotArriveBytes;
            void* p_part = nullptr;
            void* p_arr = nullptr;
            const bool alloc_ok =
                gpu::malloc_device_raw(&p_part, total_part) == gpu::kSuccess &&
                gpu::malloc_device_raw(&p_arr, total_arrive) == gpu::kSuccess;
            bool init_ok = false;
            if (alloc_ok) {
                if (void* hv = gpu::host_view(p_arr)) {
                    std::memset(hv, 0, total_arrive);
                    init_ok = true;
                } else {
                    init_ok = (gpu::memset_device(p_arr, 0, total_arrive) == gpu::kSuccess);
                }
            }
            if (!alloc_ok || !init_ok) {
                if (p_part) retired.push_back(p_part);
                if (p_arr) retired.push_back(p_arr);
                ring.failed = true;
                return false;
            }
            ring.part_base = p_part;
            ring.arrive_base = p_arr;
        }
        const uint32_t idx = (ring.cursor++) & uint32_t(kRingSlots - 1ULL);
        out.part = static_cast<uint8_t*>(ring.part_base) + size_t(idx) * kSlotPartBytes;
        out.arrive = static_cast<uint8_t*>(ring.arrive_base) + size_t(idx) * kSlotArriveBytes;
        out.part_bytes = kSlotPartBytes;
        out.arrive_bytes = kSlotArriveBytes;
        return true;
    }
};

PlanarSplitKScratch& planar_sk_scratch() {
    static PlanarSplitKScratch s;
    return s;
}

int select_planar_sk(int ni, int no) noexcept {
    if (no <= 512 && ni >= 2048) {
        const int nsb = ni / 256;
        if (nsb >= 16) return 8;
        if (nsb >= 4)  return 4;
    }
    return 1;
}

int select_gemv_nr(int no) noexcept {
    if (no <= 32) return 1;
    if (no <= 512) return 2;
    return 4;
}

int select_a10_q8_ksg(int ni, int no, int sk) noexcept {
    const int nsb = ni / 256;
    if (nsb == 1) return 2;
    const int sb_per_sk = nsb / sk;
    if (sk == 1 && no <= 2048 && sb_per_sk >= 8) return 8;
    if (sb_per_sk >= 4) return 4;
    return 2;
}

int select_a10_q6_ksg(int ni, int /*no*/, int sk) noexcept {
    const int nb = ni / 256;
    if (nb == 1) return 2;
    const int sb_per_sk = nb / sk;
    if (sb_per_sk >= 4) return 4;
    return 2;
}

}  // namespace

bool metal_planar_q8_enabled() noexcept {
    static const bool on = env_is_one("STRATA_METAL_PLANAR_Q8");
    return on;
}

bool metal_fast_math_enabled() noexcept {
    static const bool on = env_is_one("STRATA_METAL_FAST_MATH");
    return on;
}

bool metal_planar_q8_allowed(bool metal_optimize, bool has_dense_requant, bool warn) noexcept {
    if (!metal_planar_q8_enabled()) return false;
    const char* reason = nullptr;
    if (!metal_optimize) reason = "--no-metal-optimize";
    else if (has_dense_requant) reason = "--dense-requant";
    else if (env_is_one("STRATA_METAL_MPP_VERIFY")) reason = "STRATA_METAL_MPP_VERIFY=1";
    else if (env_is_one("STRATA_METAL_MOE_MPP")) reason = "STRATA_METAL_MOE_MPP=1";
    if (reason) {
        if (warn) {
            std::fprintf(stderr,
                         "strata-poly: disabling STRATA_METAL_PLANAR_Q8=1 (mutually exclusive with %s)\n",
                         reason);
        }
        return false;
    }
    return true;
}

bool metal_planar_q8_shape_eligible(int64_t n_in, int64_t n_out) noexcept {
    if (n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) return false;
    if (n_in < 256 || n_out < 32) return false;
    // Ensure FP16 dequant fits inside Mmq::mul()'s 64 MiB kDqMax buffer for prompt prefill.
    constexpr uint64_t kDqMaxBytes = 64ULL << 20;
    return uint64_t(n_in) * uint64_t(n_out) * 2ULL <= kDqMaxBytes;
}

bool metal_planar_q8_registry_active() noexcept {
    return registry().active_legacy_q8.load(std::memory_order_acquire);
}

void metal_planar_q8_register(const void* dev_ptr, size_t bytes, int64_t n_in, int64_t n_out) {
    if (!dev_ptr || bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    const uintptr_t hi = lo + bytes;
    if (hi < lo) {
        throw std::invalid_argument("metal_planar_q8_register: address range overflow");
    }
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::lower_bound(r.entries.begin(), r.entries.end(), lo,
                               [](const PlanarEntry& e, uintptr_t addr) { return e.lo < addr; });
    if (it != r.entries.end() && it->lo == lo) {
        if (it->fmt != PlanarPackFormat::Q8_0_Legacy) {
            throw std::invalid_argument("metal_planar_q8_register: conflicting planar pack format at address");
        }
        auto nxt = std::next(it);
        if (nxt != r.entries.end() && nxt->lo < hi) {
            throw std::invalid_argument("metal_planar_q8_register: updated range overlaps next entry");
        }
        it->hi = hi;
        it->n_in = n_in;
        it->n_out = n_out;
    } else {
        if (it != r.entries.begin() && std::prev(it)->hi > lo) {
            throw std::invalid_argument("metal_planar_q8_register: overlapping address range");
        }
        if (it != r.entries.end() && it->lo < hi) {
            throw std::invalid_argument("metal_planar_q8_register: overlapping address range");
        }
        r.entries.insert(it, PlanarEntry{lo, hi, bytes, 0ULL, PlanarPackFormat::Q8_0_Legacy, n_in, n_out});
    }
    refresh_registry_flags_locked(r);
}

void metal_planar_q8_unregister(const void* dev_ptr) {
    if (!dev_ptr) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::lower_bound(r.entries.begin(), r.entries.end(), lo,
                               [](const PlanarEntry& e, uintptr_t addr) { return e.lo < addr; });
    if (it != r.entries.end() && it->lo == lo && it->fmt == PlanarPackFormat::Q8_0_Legacy) {
        r.entries.erase(it);
    }
    refresh_registry_flags_locked(r);
}

void metal_planar_q8_unregister_range(const void* base, size_t bytes) {
    metal_planar_pack_unregister_range(base, bytes);
}

void metal_planar_q8_clear_registry() {
    metal_planar_pack_clear_registry();
}

bool metal_planar_q8_is_registered(const void* dev_ptr) noexcept {
    if (!dev_ptr) return false;
    if (!registry().active_legacy_q8.load(std::memory_order_acquire)) return false;
    return metal_planar_pack_query(dev_ptr) == PlanarPackFormat::Q8_0_Legacy;
}

[[noreturn]] void metal_planar_q8_abort_unsupported(const char* entry_point, const void* ptr) noexcept {
    std::fprintf(stderr,
                 "FATAL: Planar Q8_0 tensor %p passed to non-planar Metal dispatch entry '%s'. "
                 "Aborting to prevent silent misread (disable with STRATA_METAL_PLANAR_Q8=0).\n",
                 ptr, entry_point ? entry_point : "<unknown>");
    std::fflush(stderr);
    std::abort();
}

void repack_q8_0_to_planar_cpu(const void* src_gguf, void* dst_planar, int64_t n_in, int64_t n_out) {
    if (!src_gguf || !dst_planar || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        throw std::invalid_argument("repack_q8_0_to_planar_cpu: bad arguments");
    }
    const size_t nb = size_t(n_in / 32);
    const size_t total_blks = size_t(n_out) * nb;
    const uint8_t* src = static_cast<const uint8_t*>(src_gguf);
    uint8_t* dst_qs = static_cast<uint8_t*>(dst_planar);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_qs + total_blks * 32ULL);
    for (size_t k = 0; k < total_blks; ++k) {
        const uint8_t* blk = src + k * 34ULL;
        uint16_t d = 0;
        std::memcpy(&d, blk, sizeof(uint16_t));
        dst_d[k] = d;
        std::memcpy(dst_qs + k * 32ULL, blk + 2ULL, 32ULL);
    }
}

void repack_q8_0_to_planar_inplace(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream) {
    if (!dev_ptr || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        throw std::invalid_argument("repack_q8_0_to_planar_inplace: bad arguments");
    }
    if (stream) {
        auto rc = gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    } else {
        auto rc = gpu::device_synchronize();
        if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    }
    uint8_t* base = static_cast<uint8_t*>(gpu::host_view(dev_ptr));
    if (!base) throw std::runtime_error("repack_q8_0_to_planar_inplace: buffer has no unified host_view");
    // Invariant: for every block k >= 0, output qs[k] writes [32*k, 32*k + 32) while input block k+1 begins at
    // 34*(k+1) > 32*(k+1), so left-to-right compaction never overwrites any unread GGUF block!
    const size_t nb = size_t(n_in / 32);
    const size_t total_blks = size_t(n_out) * nb;
    std::vector<uint16_t> scales(total_blks);
    for (size_t k = 0; k < total_blks; ++k) {
        const uint8_t* blk = base + k * 34ULL;
        uint16_t d = 0;
        std::memcpy(&d, blk, sizeof(uint16_t));
        scales[k] = d;
        std::memmove(base + k * 32ULL, blk + 2ULL, 32ULL);
    }
    std::memcpy(base + total_blks * 32ULL, scales.data(), total_blks * sizeof(uint16_t));
}

void repack_q8_0_to_planar_gpu(const void* src_dev, void* dst_dev, int64_t n_in, int64_t n_out, void* stream) {
    if (!src_dev || !dst_dev || src_dev == dst_dev || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        throw std::invalid_argument("repack_q8_0_to_planar_gpu: bad arguments (must be out-of-place)");
    }
    PlanarRepackArgs a;
    a.src = src_dev;
    a.dst = dst_dev;
    a.ni = int(n_in);
    a.no = int(n_out);
    const size_t bytes = size_t(n_out) * size_t(n_in / 32) * 34ULL;
    const void* refs[2] = {src_dev, dst_dev};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {bytes, bytes};
    const uint64_t total_blks = uint64_t(n_out) * uint64_t(n_in / 32);
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_repack_q8_0_to_planar", a, stream,
                           {uint32_t((total_blks + 255ULL) / 256ULL), 1u, 1u}, 256u,
                           {refs, 2u, true, nullptr, modes, sizes});
}

void planar_q8_dq_to_f16(const void* w_planar, void* dst_f16, int64_t nr, int64_t nc, void* stream) {
    if (!w_planar || !dst_f16 || nr <= 0 || nc <= 0 || (nc % 32) != 0) {
        throw std::invalid_argument("planar_q8_dq_to_f16: bad shape");
    }
    PlanarRepackArgs a;
    a.src = w_planar;
    a.dst = dst_f16;
    a.ni = int(nc);
    a.no = int(nr);
    const size_t w_b = size_t(nr) * size_t(nc / 32) * 34ULL;
    const size_t dst_b = size_t(nr) * size_t(nc) * 2ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(w_b) + uint64_t(dst_b), 0});
    }
    const void* refs[2] = {w_planar, dst_f16};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {w_b, dst_b};
    const uint64_t chunks = uint64_t(nr) * uint64_t(nc / 16);
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_dq_q8_0_planar", a, stream,
                           {uint32_t((chunks + 255ULL) / 256ULL), 1u, 1u}, 256u,
                           {refs, 2u, true, nullptr, modes, sizes});
}

namespace {

void dispatch_planar_q8_impl(const PlanarQ8Args& a, uint64_t total_outputs, const gpu::metal::Resources& res,
                             void* stream, bool fast_math) {
    const uint64_t nr4_thresh = metal_detail::topo_planar_q8_nr4_min(metal_detail::hw_topo().gpu_cores);
    const char* kname = nullptr;
    uint32_t gx = 1;
    uint32_t threads = 32;

    if (a.rows == 1) {
        if (total_outputs <= 2048ULL && a.ni >= 1024) {
            kname = "poly_mul_q8_0_planar_k4";
            gx = uint32_t(total_outputs);
            threads = 128u;
        } else {
            const uint32_t nr = total_outputs >= nr4_thresh ? 4u : 2u;
            const uint32_t nsg = nr == 4u ? 4u : 2u;
            kname = nr == 4u ? "poly_mul_q8_0_planar_fast4" : "poly_mul_q8_0_planar_fast";
            gx = planar_fast_grid_x(a, nr, nsg);
            threads = nsg * 32u;
        }
    } else if (total_outputs <= 2048ULL && a.ni >= 1024 && a.rows <= 8) {
        kname = a.rows <= 4 ? "poly_mulr2_q8_0_planar_k4r4" : "poly_mulr2_q8_0_planar_k4r8";
        gx = uint32_t(total_outputs);
        threads = 128u;
    } else {
        const uint32_t nr = a.rows > 4 ? 1u : (a.rows == 2 ? 4u : 2u);
        const uint32_t nsg = a.rows > 4 ? 4u : 2u;
        kname = a.rows == 2 ? "poly_mulr2_q8_0_planar_fast_r2"
                            : (a.rows == 3 ? "poly_mulr2_q8_0_planar_fast_r3"
                                           : (a.rows == 4 ? "poly_mulr2_q8_0_planar_fast_r4"
                                                          : "poly_mulr2_q8_0_planar_fast_r8"));
        gx = planar_fast_grid_x(a, nr, nsg);
        threads = nsg * 32u;
    }

    metal_detail::dispatch("poly_repack_q8", repack_source(), kname, a, stream, {gx, 1u, 1u}, threads, res, 0,
                           fast_math);
}

}  // namespace

void planar_q8_mmvq(const void* w_planar, const void* x_q8_1, float* y, int ni, int no, int rows, void* stream,
                    bool fast_math) {
    if (!w_planar || !x_q8_1 || !y || ni <= 0 || no <= 0 || (ni % 32) != 0 || rows < 1 || rows > 8) {
        throw std::invalid_argument("planar_q8_mmvq: bad arguments");
    }
    PlanarQ8Args a;
    a.p[0] = w_planar;
    a.p[1] = x_q8_1;
    a.p[2] = y;
    a.ni = ni;
    a.no = no;
    a.rows = rows;
    a.count = 1;
    a.kind = 0;
    a.xstride = kernels::native_q8_1_bytes(ni);
    a.ystride = uint64_t(no);

    const size_t w_b = size_t(no) * size_t(ni / 32) * 34ULL;
    const size_t x_b = kernels::native_q8_1_bytes(ni, rows);
    const size_t y_b = 4ULL * size_t(no) * size_t(rows);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, uint64_t(w_b) + uint64_t(x_b) + uint64_t(y_b),
                                    2ULL * uint64_t(no) * uint64_t(ni) * uint64_t(rows)});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {w_b, x_b, y_b};
    dispatch_planar_q8_impl(a, uint64_t(no), {a.p, 3u, true, nullptr, modes, sizes, true}, stream, fast_math);
}

void planar_q8_mmvq_many(const kernels::NativeMmvqMany& m, int ni, int rows, void* stream, bool fast_math) {
    if (m.count < 1 || m.count > 8 || ni <= 0 || (ni % 32) != 0 || rows < 1 || rows > 8) {
        throw std::invalid_argument("planar_q8_mmvq_many: bad arguments");
    }
    PlanarQ8Args a;
    a.ni = ni;
    a.rows = rows;
    a.count = m.count;
    a.kind = 9;
    a.xstride = kernels::native_q8_1_bytes(ni);

    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    uint64_t total_no = 0;
    const size_t row_b = size_t(ni / 32) * 34ULL;
    const size_t x_b = kernels::native_q8_1_bytes(ni, rows);
    for (int j = 0; j < m.count; ++j) {
        a.p[3 * j + 0] = m.w[j];
        a.p[3 * j + 1] = m.x_q8_1[j];
        a.p[3 * j + 2] = m.y[j];
        a.outputs[j] = uint32_t(m.n_out[j]);
        total_no += uint64_t(m.n_out[j]);
        modes[3 * j + 0] = gpu::metal::Access::R;
        modes[3 * j + 1] = gpu::metal::Access::R;
        modes[3 * j + 2] = gpu::metal::Access::W;
        sizes[3 * j + 0] = row_b * size_t(m.n_out[j]);
        sizes[3 * j + 1] = x_b;
        sizes[3 * j + 2] = 4ULL * size_t(m.n_out[j]) * size_t(rows);
    }
    a.no = int(total_no);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = uint64_t(row_b) * total_no + uint64_t(x_b) + 4ULL * total_no * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes,
                                    2ULL * total_no * uint64_t(ni) * uint64_t(rows)});
    }
    dispatch_planar_q8_impl(a, total_no, {a.p, size_t(3 * m.count), true, nullptr, modes, sizes, true}, stream,
                            fast_math);
}

// =================================================================================================
// TileQ8_0_K8 & TileQ6K_N8 Repack Library, Registry, Dequant, GEMV/GEMM & Raw Baselines
// =================================================================================================

bool metal_planar_pack_enabled() noexcept {
    return env_is_one("STRATA_METAL_PLANAR_PACK");
}

bool metal_planar_pack_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant, bool warn) noexcept {
    if (!metal_planar_pack_enabled()) return false;
    const char* reason = nullptr;
    if (!metal_optimize) reason = "--no-metal-optimize";
    else if (!all_cached) reason = "non-all-cached weights";
    else if (has_dense_requant) reason = "--dense-requant";
    else if (env_is_one("STRATA_METAL_PLANAR_Q8")) reason = "STRATA_METAL_PLANAR_Q8=1";
    else if (env_is_one("STRATA_METAL_MPP_VERIFY")) reason = "STRATA_METAL_MPP_VERIFY=1";
    if (reason) {
        if (warn) {
            std::fprintf(stderr,
                         "strata-poly: disabling STRATA_METAL_PLANAR_PACK=1 (mutually exclusive with %s)\n",
                         reason);
        }
        return false;
    }
    return true;
}

bool metal_planar_q8_k8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept {
    if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15ULL) != 0ULL) return false;
    return n_in >= 256 && (n_in % 256) == 0 && n_out >= 1;
}

bool metal_planar_q6_n8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept {
    if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15ULL) != 0ULL) return false;
    return n_in >= 256 && (n_in % 256) == 0 && n_out >= 1;
}

bool metal_planar_pack_a10_available() noexcept {
    if (!metal_detail::is_apple10()) return false;
    if (!metal_detail::coop_k4()) return false;
    static const bool ok = [] {
        try {
            std::string err;
            return strata::poly::metal_detail::pipeline("poly_repack_a10", repack_a10_source().c_str(),
                                        "poly_a10_q8_0_k8_gemm_k2", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool metal_planar_q6_n8_msl_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = repack_source();
            static constexpr const char* kKernels[3] = {
                "poly_repack_q6_k_n8_inplace",
                "poly_gemv_q6_k_n8_f16_nr4",
                "poly_gemv_q6_k_n8_f16_idx_nr4",
            };
            for (const char* k : kKernels) {
                if (strata::poly::metal_detail::pipeline("poly_repack_q8", src.c_str(), k, err) == nullptr) {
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

bool metal_planar_pack_registry_active() noexcept {
    return registry().active_all.load(std::memory_order_acquire);
}

void metal_planar_pack_register(const void* dev_ptr, size_t bytes, PlanarPackFormat fmt,
                                int64_t n_in, int64_t n_out) {
    metal_planar_pack_register_strided(dev_ptr, bytes, 0ULL, 1, fmt, n_in, n_out);
}

void metal_planar_pack_register_strided(const void* dev_ptr, size_t elem_bytes, size_t stride_bytes,
                                        int64_t n_exp, PlanarPackFormat fmt,
                                        int64_t n_in, int64_t n_out) {
    if (fmt == PlanarPackFormat::None) {
        throw std::invalid_argument("metal_planar_pack_register: format must not be None");
    }
    if (!dev_ptr || elem_bytes == 0 || n_exp <= 0) return;
    if (n_exp > 1) {
        if (stride_bytes < elem_bytes) {
            throw std::invalid_argument("metal_planar_pack_register_strided: stride_bytes < elem_bytes");
        }
        const size_t steps = size_t(n_exp - 1);
        if (steps > (SIZE_MAX - elem_bytes) / stride_bytes) {
            throw std::invalid_argument("metal_planar_pack_register_strided: span overflow");
        }
    }
    const size_t eff_stride = (n_exp > 1) ? stride_bytes : 0ULL;
    const size_t span_bytes = (n_exp > 1) ? (size_t(n_exp - 1) * stride_bytes + elem_bytes) : elem_bytes;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    const uintptr_t hi = lo + span_bytes;
    if (hi < lo) {
        throw std::invalid_argument("metal_planar_pack_register: address range overflow");
    }
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::lower_bound(r.entries.begin(), r.entries.end(), lo,
                               [](const PlanarEntry& e, uintptr_t addr) { return e.lo < addr; });
    if (it != r.entries.end() && it->lo == lo) {
        if (it->hi == hi && it->elem_bytes == elem_bytes && it->stride_bytes == eff_stride &&
            it->fmt == fmt && it->n_in == n_in && it->n_out == n_out) {
            return;  // idempotent
        }
        throw std::invalid_argument("metal_planar_pack_register: conflicting entry at address");
    }
    if (it != r.entries.begin() && std::prev(it)->hi > lo) {
        throw std::invalid_argument("metal_planar_pack_register: overlapping address range");
    }
    if (it != r.entries.end() && it->lo < hi) {
        throw std::invalid_argument("metal_planar_pack_register: overlapping address range");
    }
    r.entries.insert(it, PlanarEntry{lo, hi, elem_bytes, eff_stride, fmt, n_in, n_out});
    refresh_registry_flags_locked(r);
}

void metal_planar_pack_unregister_range(const void* base, size_t bytes) {
    if (!base || bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + bytes;
    if (hi < lo) {
        throw std::invalid_argument("metal_planar_pack_unregister_range: address range overflow");
    }
    auto& r = registry();
    if (!r.active_all.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(r.mu);
    r.entries.erase(std::remove_if(r.entries.begin(), r.entries.end(),
                                   [lo, hi](const PlanarEntry& e) { return e.lo >= lo && e.hi <= hi; }),
                    r.entries.end());
    refresh_registry_flags_locked(r);
}

void metal_planar_pack_clear_registry() {
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.entries.clear();
    r.active_all.store(false, std::memory_order_release);
    r.active_legacy_q8.store(false, std::memory_order_release);
}

PlanarPackFormat metal_planar_pack_query_entry(const void* dev_ptr, int64_t* n_in_out,
                                               int64_t* n_out_out) noexcept {
    if (!dev_ptr) return PlanarPackFormat::None;
    auto& r = registry();
    if (!r.active_all.load(std::memory_order_acquire)) return PlanarPackFormat::None;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dev_ptr);
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::upper_bound(r.entries.begin(), r.entries.end(), addr,
                               [](uintptr_t a, const PlanarEntry& e) { return a < e.lo; });
    if (it == r.entries.begin()) return PlanarPackFormat::None;
    --it;
    if (addr < it->lo || addr >= it->hi) return PlanarPackFormat::None;
    if (it->stride_bytes != 0ULL && ((addr - it->lo) % it->stride_bytes) >= it->elem_bytes) {
        return PlanarPackFormat::None;
    }
    if (n_in_out) *n_in_out = it->n_in;
    if (n_out_out) *n_out_out = it->n_out;
    return it->fmt;
}

PlanarPackFormat metal_planar_pack_query(const void* dev_ptr) noexcept {
    return metal_planar_pack_query_entry(dev_ptr, nullptr, nullptr);
}

int metal_planar_q8_k8_mode() noexcept {
    const char* raw = std::getenv("STRATA_METAL_PLANAR_Q8_K8");
    if (!raw || !*raw) return kPlanarQ8K8Off;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return kPlanarQ8K8Off;
    if (s == "hc") return kPlanarQ8K8Hc;
    if (s == "dense") return kPlanarQ8K8Dense;
    if (s == "dense_narrow" || s == "narrow") return kPlanarQ8K8DenseNarrow;
    if (s == "1" || s == "all") return kPlanarQ8K8All;
    return kPlanarQ8K8Off;
}

bool metal_planar_q8_k8_env_allowed(bool metal_optimize, bool has_dense_requant, bool warn) noexcept {
    const char* reason = nullptr;
    if (!metal_optimize) reason = "--no-metal-optimize";
    else if (has_dense_requant) reason = "--dense-requant";
    else if (metal_planar_q8_enabled()) reason = "STRATA_METAL_PLANAR_Q8=1";
    if (reason) {
        if (warn) {
            if (metal_planar_q8_k8_mode() == kPlanarQ8K8Off) {
                std::fprintf(stderr,
                             "strata-poly: disabling TileQ8_0_K8 repack (mutually exclusive with %s)\n",
                             reason);
            } else {
                std::fprintf(stderr,
                             "strata-poly: disabling STRATA_METAL_PLANAR_Q8_K8 (mutually exclusive with %s)\n",
                             reason);
            }
        }
        return false;
    }
    return true;
}

bool metal_planar_q8_k8_allowed(bool metal_optimize, bool has_dense_requant, bool warn) noexcept {
    if (metal_planar_q8_k8_mode() == kPlanarQ8K8Off) return false;
    return metal_planar_q8_k8_env_allowed(metal_optimize, has_dense_requant, warn);
}

[[noreturn]] void metal_planar_q8_k8_abort_unsupported(const char* entry_point, const void* ptr) noexcept {
    std::fprintf(stderr,
                 "FATAL: TileQ8_0_K8 tensor %p passed to non-planar Metal dispatch entry '%s'. "
                 "Aborting to prevent silent misread (disable with STRATA_METAL_PLANAR_Q8_K8=0).\n",
                 ptr, entry_point ? entry_point : "<unknown>");
    std::fflush(stderr);
    std::abort();
}

namespace {

const char* select_q8_k8_mmvq_kernel(int rows) noexcept {
    if (rows <= 1) return "poly_mmvq_q8_0_k8_q8_1_r1";
    if (rows == 2) return "poly_mmvq_q8_0_k8_q8_1_r2";
    if (rows <= 4) return "poly_mmvq_q8_0_k8_q8_1_r4";
    return "poly_mmvq_q8_0_k8_q8_1_r8";
}

}  // namespace

void planar_q8_k8_mmvq(const void* w_k8, const void* x_q8_1, float* y, int ni, int no, int rows, void* stream) {
    if (!w_k8 || !x_q8_1 || !y || ni < 256 || (ni % 256) != 0 || no <= 0 || rows <= 0) {
        throw std::invalid_argument("planar_q8_k8_mmvq: bad arguments");
    }
    if ((reinterpret_cast<uintptr_t>(w_k8) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q8_k8_mmvq: w_k8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3ULL) != 0ULL) {
        throw std::invalid_argument("planar_q8_k8_mmvq: x_q8_1 must be 4-byte aligned");
    }
    const size_t x_row = kernels::native_q8_1_bytes(ni);
    const size_t w_b = size_t(no) * size_t(ni / 256) * 272ULL;
    const uint32_t gx = uint32_t((uint64_t(no) + 3ULL) / 4ULL);
    for (int at = 0; at < rows; at += 8) {
        const int chunk = std::min(8, rows - at);
        PlanarQ8Args a{};
        a.p[0] = w_k8;
        a.p[1] = static_cast<const uint8_t*>(x_q8_1) + size_t(at) * x_row;
        a.p[2] = y + size_t(at) * size_t(no);
        a.xstride = x_row;
        a.ystride = uint64_t(no);
        a.ni = ni;
        a.no = no;
        a.rows = chunk;
        a.count = 1;
        a.kind = 0;

        const size_t x_b = x_row * size_t(chunk);
        const size_t y_b = 4ULL * size_t(no) * size_t(chunk);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, uint64_t(w_b) + uint64_t(x_b) + uint64_t(y_b),
                                        2ULL * uint64_t(no) * uint64_t(ni) * uint64_t(chunk)});
        }
        const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[3] = {w_b, x_b, y_b};
        metal_detail::dispatch("poly_repack_q8", repack_source(), select_q8_k8_mmvq_kernel(chunk), a, stream,
                               {gx, 1u, 1u}, 128u, {a.p, 3u, true, nullptr, modes, sizes, true}, 0,
                               /*fast_math=*/false);
    }
}

void planar_q8_k8_mmvq_many(const kernels::NativeMmvqMany& m, int ni, int rows, void* stream) {
    if (m.count < 1 || m.count > 8 || ni < 256 || (ni % 256) != 0 || rows <= 0) {
        throw std::invalid_argument("planar_q8_k8_mmvq_many: bad arguments");
    }
    uint64_t total_no = 0;
    for (int j = 0; j < m.count; ++j) {
        if (!m.w[j] || !m.x_q8_1[j] || !m.y[j] || m.n_out[j] <= 0) {
            throw std::invalid_argument("planar_q8_k8_mmvq_many: null pointer or non-positive n_out");
        }
        if ((reinterpret_cast<uintptr_t>(m.w[j]) & 15ULL) != 0ULL) {
            throw std::invalid_argument("planar_q8_k8_mmvq_many: w_k8 must be 16-byte aligned");
        }
        if ((reinterpret_cast<uintptr_t>(m.x_q8_1[j]) & 3ULL) != 0ULL) {
            throw std::invalid_argument("planar_q8_k8_mmvq_many: x_q8_1 must be 4-byte aligned");
        }
        total_no += uint64_t(m.n_out[j]);
    }
    const size_t row_b = size_t(ni / 256) * 272ULL;
    const size_t x_row = kernels::native_q8_1_bytes(ni);
    const uint32_t gx = uint32_t((total_no + 3ULL) / 4ULL);
    for (int at = 0; at < rows; at += 8) {
        const int chunk = std::min(8, rows - at);
        PlanarQ8Args a{};
        a.ni = ni;
        a.no = int(total_no);
        a.rows = chunk;
        a.count = m.count;
        a.kind = 9;
        a.xstride = x_row;

        gpu::metal::Access modes[24]{};
        size_t sizes[24]{};
        const size_t x_b = x_row * size_t(chunk);
        for (int j = 0; j < m.count; ++j) {
            a.p[3 * j + 0] = m.w[j];
            a.p[3 * j + 1] = static_cast<const uint8_t*>(m.x_q8_1[j]) + size_t(at) * x_row;
            a.p[3 * j + 2] = m.y[j] + size_t(at) * size_t(m.n_out[j]);
            a.outputs[j] = uint32_t(m.n_out[j]);
            modes[3 * j + 0] = gpu::metal::Access::R;
            modes[3 * j + 1] = gpu::metal::Access::R;
            modes[3 * j + 2] = gpu::metal::Access::W;
            sizes[3 * j + 0] = row_b * size_t(m.n_out[j]);
            sizes[3 * j + 1] = x_b;
            sizes[3 * j + 2] = 4ULL * size_t(m.n_out[j]) * size_t(chunk);
        }
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(row_b) * total_no + uint64_t(x_b) + 4ULL * total_no * uint64_t(chunk);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes,
                                        2ULL * total_no * uint64_t(ni) * uint64_t(chunk)});
        }
        metal_detail::dispatch("poly_repack_q8", repack_source(), select_q8_k8_mmvq_kernel(chunk), a, stream,
                               {gx, 1u, 1u}, 128u, {a.p, size_t(3 * m.count), true, nullptr, modes, sizes, true}, 0,
                               /*fast_math=*/false);
    }
}

int metal_planar_q6k_mode() noexcept {
    const char* raw = std::getenv("STRATA_METAL_PLANAR_Q6K");
    if (!raw || !*raw) return kPlanarQ6KOff;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return kPlanarQ6KOff;
    if (s == "moe") return kPlanarQ6KMoe;
    if (s == "head") return kPlanarQ6KHead;
    if (s == "1" || s == "all") return kPlanarQ6KAll;
    return kPlanarQ6KOff;
}

namespace metal_detail {
bool planar_q6k_tm32_ft1_flag_on() noexcept {
    const int ov = g_override_planar_q6k_tm32_ft1.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = env_is_one("STRATA_METAL_PLANAR_Q6K_TM32_FT1");
    return env_on;
}
}  // namespace metal_detail

bool metal_planar_q6k_tm32_ft1_enabled() noexcept {
    return metal_planar_pack_a10_available() && metal_detail::planar_q6k_tm32_ft1_flag_on();
}

void metal_planar_q6k_tm32_ft1_set_override(int v) noexcept {
    g_override_planar_q6k_tm32_ft1.store(v, std::memory_order_relaxed);
}

int metal_planar_q6k_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                             bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                             bool has_sme_runner, bool warn) noexcept {
    int mode = metal_planar_q6k_mode();
    if (mode == kPlanarQ6KOff) return kPlanarQ6KOff;
    const char* reason = nullptr;
    if (!metal_optimize) reason = "--no-metal-optimize";
    else if (has_dense_requant) reason = "--dense-requant";
    else if (is_split) reason = "multi-card split";
    else if (env_is_one("STRATA_METAL_PLANAR_Q8")) reason = "STRATA_METAL_PLANAR_Q8=1";
    else if (env_is_one("STRATA_METAL_MPP_VERIFY")) reason = "STRATA_METAL_MPP_VERIFY=1";
    if (reason) {
        if (warn) {
            std::fprintf(stderr,
                         "strata-poly: disabling STRATA_METAL_PLANAR_Q6K (%s)\n",
                         reason);
        }
        return kPlanarQ6KOff;
    }
    const bool a10_ok = metal_planar_pack_a10_available();
    if ((mode & kPlanarQ6KMoe) != 0) {
        const char* moe_reason = nullptr;
        if (!a10_ok) moe_reason = "non-Apple10 or COOP_K4 unavailable";
        else if (!big_ram_ok) moe_reason = "small-RAM Mac cap active (<=24 GiB)";
        else if (!all_cached) moe_reason = "non-all-cached weights";
        else if (!moe_a10_ok) moe_reason = "metal_moe_a10_enabled() is false";
        else if (!moe_mpp_a10_ok) moe_reason = "metal_moe_mpp_a10_enabled() is false (prefill TileQ6K_N8 MoE runner unavailable)";
        else if (has_sme_runner) moe_reason = "STRATA_HAS_METAL_SME runner active";
        if (moe_reason) {
            if (warn) {
                std::fprintf(stderr,
                             "strata-poly: disabling STRATA_METAL_PLANAR_Q6K moe path (%s)\n",
                             moe_reason);
            }
            mode &= ~kPlanarQ6KMoe;
        }
    }
    if ((mode & kPlanarQ6KHead) != 0) {
        const bool head_hw_ok =
            a10_ok || (metal_detail::hw_topo().gpu_gen >= 16 && metal_planar_q6_n8_msl_ready());
        if (!head_hw_ok) {
            if (warn) {
                std::fprintf(stderr,
                             "strata-poly: disabling STRATA_METAL_PLANAR_Q6K head path (%s)\n",
                             metal_detail::hw_topo().gpu_gen >= 16
                                 ? "TileQ6K_N8 MSL pipeline probe failed"
                                 : "requires Apple9+ (M4+) or Apple10 GPU");
            }
            mode &= ~kPlanarQ6KHead;
        }
    }
    return mode;
}

[[noreturn]] void metal_planar_q6_n8_abort_unsupported(const char* entry_point, const void* ptr) noexcept {
    std::fprintf(stderr,
                 "FATAL: TileQ6K_N8 tensor %p passed to non-planar Metal dispatch entry '%s'. "
                 "Aborting to prevent silent misread (disable with STRATA_METAL_PLANAR_Q6K=0).\n",
                 ptr, entry_point ? entry_point : "<unknown>");
    std::fflush(stderr);
    std::abort();
}

void metal_planar_q6_n8_guard_table(const char* entry_point, int ggml_type,
                                    const void* const* table_dev, uint64_t offset,
                                    int n_entries, const int32_t* ids_dev) noexcept {
    if (__builtin_expect(ggml_type == 14 && table_dev != nullptr && metal_planar_pack_registry_active(), 0)) {
        const void* const* hv = static_cast<const void* const*>(gpu::host_view(table_dev));
        if (!hv) return;
        if (ids_dev != nullptr) {
            // Do not read ids_dev on CPU: native_mmvq_ids passes an asynchronously written GPU buffer
            // and routed slot count (not n_expert). All n_expert_ entries in a layer are repacked
            // atomically together, so checking hv[0] covers the entire table without a CPU/GPU race or OOB read.
            (void) ids_dev;
            if (n_entries > 0) {
                const uint8_t* p = static_cast<const uint8_t*>(hv[0]);
                if (p && metal_planar_pack_query(p + offset) == PlanarPackFormat::Q6_K_N8) {
                    metal_planar_q6_n8_abort_unsupported(entry_point, p + offset);
                }
            }
            return;
        }
        const int lim = std::min(std::max(0, n_entries), 256);
        for (int i = 0; i < lim; ++i) {
            const uint8_t* p = static_cast<const uint8_t*>(hv[i]);
            if (p && metal_planar_pack_query(p + offset) == PlanarPackFormat::Q6_K_N8) {
                metal_planar_q6_n8_abort_unsupported(entry_point, p + offset);
            }
        }
    }
}

void repack_q8_0_to_k8_cpu(const void* src_gguf, void* dst_k8, int64_t n_in, int64_t n_out) {
    if (!src_gguf || !dst_k8 || n_in < 256 || (n_in % 256) != 0 || n_out <= 0) {
        throw std::invalid_argument("repack_q8_0_to_k8_cpu: bad arguments");
    }
    const size_t nsb = size_t(n_in / 256);
    const size_t total_sb = size_t(n_out) * nsb;
    const uint8_t* src = static_cast<const uint8_t*>(src_gguf);
    uint8_t* dst = static_cast<uint8_t*>(dst_k8);
    for (size_t s = 0; s < total_sb; ++s) {
        repack_q8_0_sb_to_k8(src + s * 272ULL, dst + s * 272ULL);
    }
}

void repack_q8_0_to_k8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out) {
    repack_q8_0_to_k8_cpu(buf, buf, n_in, n_out);
}

void repack_q6_k_to_n8_cpu(const void* src_gguf, void* dst_n8, int64_t n_in, int64_t n_out) {
    if (!src_gguf || !dst_n8 || n_in < 256 || (n_in % 256) != 0 || n_out <= 0) {
        throw std::invalid_argument("repack_q6_k_to_n8_cpu: bad arguments");
    }
    if (src_gguf == dst_n8) {
        repack_q6_k_to_n8_inplace_cpu(dst_n8, n_in, n_out);
        return;
    }
    const size_t nb = size_t(n_in / 256);
    const size_t full_stripes = size_t(n_out) / 8ULL;
    const size_t tail = size_t(n_out) & 7ULL;
    const uint8_t* src = static_cast<const uint8_t*>(src_gguf);
    uint8_t* dst = static_cast<uint8_t*>(dst_n8);
    const size_t stripe_bytes = nb * 1680ULL;
    for (size_t g = 0; g < full_stripes; ++g) {
        repack_q6_k_stripe_to_n8(src + g * stripe_bytes, dst + g * stripe_bytes, nb, 8ULL);
    }
    if (tail > 0) {
        const size_t tail_off = full_stripes * stripe_bytes;
        repack_q6_k_stripe_to_n8(src + tail_off, dst + tail_off, nb, tail);
    }
}

void repack_q6_k_to_n8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out) {
    if (!buf || n_in < 256 || (n_in % 256) != 0 || n_out <= 0) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_cpu: bad arguments");
    }
    const size_t nb = size_t(n_in / 256);
    const size_t full_stripes = size_t(n_out) / 8ULL;
    const size_t tail = size_t(n_out) & 7ULL;
    uint8_t* base = static_cast<uint8_t*>(buf);
    const size_t max_rows = std::min<size_t>(8ULL, size_t(n_out));
    std::vector<uint8_t> scratch(max_rows * nb * 210ULL);
    const size_t stripe_bytes = nb * 1680ULL;
    for (size_t g = 0; g < full_stripes; ++g) {
        uint8_t* ptr = base + g * stripe_bytes;
        std::memcpy(scratch.data(), ptr, stripe_bytes);
        repack_q6_k_stripe_to_n8(scratch.data(), ptr, nb, 8ULL);
    }
    if (tail > 0) {
        const size_t tail_off = full_stripes * stripe_bytes;
        const size_t tail_bytes = tail * nb * 210ULL;
        uint8_t* ptr = base + tail_off;
        std::memcpy(scratch.data(), ptr, tail_bytes);
        repack_q6_k_stripe_to_n8(scratch.data(), ptr, nb, tail);
    }
}

void repack_q8_0_to_k8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp, size_t exp_stride_bytes) {
    if (!dev_ptr || n_in < 256 || (n_in % 256) != 0 || n_out <= 0 || n_exp <= 0) {
        throw std::invalid_argument("repack_q8_0_to_k8_inplace_gpu: bad arguments");
    }
    if ((reinterpret_cast<uintptr_t>(dev_ptr) & 15ULL) != 0ULL) {
        throw std::invalid_argument("repack_q8_0_to_k8_inplace_gpu: dev_ptr must be 16-byte aligned");
    }
    const size_t expert_bytes = size_t(n_out) * size_t(n_in / 256) * 272ULL;
    const size_t stride = (exp_stride_bytes == 0) ? expert_bytes : exp_stride_bytes;
    if (stride < expert_bytes) {
        throw std::invalid_argument("repack_q8_0_to_k8_inplace_gpu: exp_stride_bytes < expert_bytes");
    }
    if ((stride & 15ULL) != 0ULL) {
        throw std::invalid_argument("repack_q8_0_to_k8_inplace_gpu: exp_stride_bytes must be 16-byte aligned");
    }

    PlanarInplaceRepackArgs a{};
    a.ptr = dev_ptr;
    a.exp_stride_bytes = stride;
    a.ni = int32_t(n_in);
    a.no = int32_t(n_out);
    a.n_exp = int32_t(n_exp);

    const uint64_t total_sb = uint64_t(n_out) * uint64_t(n_in / 256);
    const size_t span_bytes = (n_exp > 1) ? (size_t(n_exp - 1) * stride + expert_bytes) : expert_bytes;
    const void* refs[1] = {dev_ptr};
    const gpu::metal::Access modes[1] = {gpu::metal::Access::RW};
    const size_t sizes[1] = {span_bytes};
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_repack_q8_0_k8_inplace", a, stream,
                           {uint32_t((total_sb + 63ULL) / 64ULL), uint32_t(n_exp), 1u}, 256u,
                           {refs, 1u, true, nullptr, modes, sizes});
}

void repack_q6_k_to_n8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp, size_t exp_stride_bytes) {
    if (!dev_ptr || n_in < 256 || (n_in % 256) != 0 || n_out <= 0 || n_exp <= 0) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_gpu: bad arguments");
    }
    if ((reinterpret_cast<uintptr_t>(dev_ptr) & 15ULL) != 0ULL) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_gpu: dev_ptr must be 16-byte aligned");
    }
    const size_t nb = size_t(n_in / 256);
    const size_t expert_bytes = size_t(n_out) * nb * 210ULL;
    if (exp_stride_bytes != 0 && (exp_stride_bytes & 15ULL) != 0ULL) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_gpu: exp_stride_bytes must be 16-byte aligned");
    }
    const size_t stride = (exp_stride_bytes == 0) ? expert_bytes : exp_stride_bytes;
    if (stride < expert_bytes) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_gpu: exp_stride_bytes < expert_bytes");
    }
    if (n_exp > 1 && (stride & 15ULL) != 0ULL) {
        throw std::invalid_argument("repack_q6_k_to_n8_inplace_gpu: 3D exp_stride_bytes must be 16-byte aligned");
    }

    if (nb > 16ULL) {
        if (stream) {
            auto rc = gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
        } else {
            auto rc = gpu::device_synchronize();
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
        }
        uint8_t* base = static_cast<uint8_t*>(gpu::host_view(dev_ptr));
        if (!base) {
            throw std::runtime_error("repack_q6_k_to_n8_inplace_gpu: buffer has no unified host_view for nb > 16 fallback");
        }
        for (int64_t e = 0; e < n_exp; ++e) {
            repack_q6_k_to_n8_inplace_cpu(base + size_t(e) * stride, n_in, n_out);
        }
        return;
    }

    PlanarInplaceRepackArgs a{};
    a.ptr = dev_ptr;
    a.exp_stride_bytes = stride;
    a.ni = int32_t(n_in);
    a.no = int32_t(n_out);
    a.n_exp = int32_t(n_exp);

    const uint32_t n_stripes = uint32_t((n_out + 7) / 8);
    const size_t max_stripe_bytes = std::min<size_t>(8ULL, size_t(n_out)) * nb * 210ULL;
    const size_t tg_bytes = (max_stripe_bytes + 15ULL) & ~15ULL;
    const size_t span_bytes = (n_exp > 1) ? (size_t(n_exp - 1) * stride + expert_bytes) : expert_bytes;
    const void* refs[1] = {dev_ptr};
    const gpu::metal::Access modes[1] = {gpu::metal::Access::RW};
    const size_t sizes[1] = {span_bytes};
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_repack_q6_k_n8_inplace", a, stream,
                           {n_stripes, uint32_t(n_exp), 1u}, 256u,
                           {refs, 1u, true, nullptr, modes, sizes}, tg_bytes);
}

void planar_q8_k8_dq_to_f16(const void* w_k8, void* dst_f16, int64_t nr, int64_t nc, void* stream) {
    if (!w_k8 || !dst_f16 || nr <= 0 || nc < 256 || (nc % 256) != 0) {
        throw std::invalid_argument("planar_q8_k8_dq_to_f16: bad shape");
    }
    if ((reinterpret_cast<uintptr_t>(w_k8) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q8_k8_dq_to_f16: w_k8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(dst_f16) & 7ULL) != 0ULL) {
        throw std::invalid_argument("planar_q8_k8_dq_to_f16: dst_f16 must be 8-byte aligned");
    }
    PlanarRepackArgs a{};
    a.src = w_k8;
    a.dst = dst_f16;
    a.ni = int(nc);
    a.no = int(nr);
    const size_t w_b = size_t(nr) * size_t(nc / 256) * 272ULL;
    const size_t dst_b = size_t(nr) * size_t(nc) * 2ULL;
    const void* refs[2] = {w_k8, dst_f16};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {w_b, dst_b};
    const uint64_t total_words = uint64_t(nr) * uint64_t(nc / 256) * 16ULL;
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_dq_q8_0_k8", a, stream,
                           {uint32_t((total_words + 255ULL) / 256ULL), 1u, 1u}, 256u,
                           {refs, 2u, true, nullptr, modes, sizes});
}

void planar_q6_n8_dq_to_f16(const void* w_n8, void* dst_f16, int64_t nr, int64_t nc, void* stream) {
    if (!w_n8 || !dst_f16 || nr <= 0 || nc < 256 || (nc % 256) != 0) {
        throw std::invalid_argument("planar_q6_n8_dq_to_f16: bad shape");
    }
    if ((reinterpret_cast<uintptr_t>(w_n8) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_dq_to_f16: w_n8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(dst_f16) & 7ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_dq_to_f16: dst_f16 must be 8-byte aligned");
    }
    PlanarRepackArgs a{};
    a.src = w_n8;
    a.dst = dst_f16;
    a.ni = int(nc);
    a.no = int(nr);
    const size_t w_b = size_t(nr) * size_t(nc / 256) * 210ULL;
    const size_t dst_b = size_t(nr) * size_t(nc) * 2ULL;
    const void* refs[2] = {w_n8, dst_f16};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {w_b, dst_b};
    const uint64_t total_items = uint64_t(nr) * uint64_t(nc / 256) * 4ULL;
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_dq_q6_k_n8", a, stream,
                           {uint32_t((total_items + 255ULL) / 256ULL), 1u, 1u}, 256u,
                           {refs, 2u, true, nullptr, modes, sizes});
}

namespace {

void dispatch_q8_f16_impl(bool is_planar, const void* w, const void* x_f16, float* y_f32,
                          int ni, int no, int rows, void* stream, bool fast_math) {
    if (!w || !x_f16 || !y_f32 || ni < 256 || (ni % 256) != 0 || no <= 0 || rows < 1 || rows > 16) {
        throw std::invalid_argument("planar/raw q8_0 gemm_f16: bad arguments");
    }
    if (is_planar && (reinterpret_cast<uintptr_t>(w) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q8_k8_gemm_f16: w_k8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 7ULL) != 0ULL) {
        throw std::invalid_argument("planar/raw q8_0 gemm_f16: x_f16 must be 8-byte aligned");
    }

    const bool use_a10 = (rows >= 2 && metal_planar_pack_a10_available());
    const int nr = use_a10 ? 0 : select_gemv_nr(no);
    const uint32_t gx = use_a10 ? uint32_t((no + 15) / 16) : uint32_t((no + 4 * nr - 1) / (4 * nr));

    int sk = select_planar_sk(ni, no);
    PlanarSplitKScratch::Slot sk_slot{};
    if (sk > 1) {
        const size_t need_tiles = use_a10 ? size_t(gx) : (size_t(rows) * size_t(gx));
        const size_t tile_el = use_a10 ? 256ULL : size_t(4 * nr);
        const size_t need_part_bytes = need_tiles * size_t(sk) * tile_el * sizeof(float);
        if (!planar_sk_scratch().acquire(stream, need_part_bytes, need_tiles, sk_slot)) {
            sk = 1;
        }
    }

    PlanarGemmF16Args a{};
    a.w = w;
    a.x = x_f16;
    a.y = y_f32;
    a.part_sk = (sk > 1) ? sk_slot.part : nullptr;
    a.tile_arrive = (sk > 1) ? sk_slot.arrive : nullptr;
    a.ni = ni;
    a.no = no;
    a.no_full = no;
    a.rows = rows;
    a.sk = sk;
    a.n_active = 1;
    a.grid_x = int32_t(gx);

    const size_t w_b = size_t(no) * size_t(ni / 256) * 272ULL;
    const size_t x_b = size_t(rows) * size_t(ni) * 2ULL;
    const size_t y_b = size_t(rows) * size_t(no) * sizeof(float);
    const void* refs[5] = {w, x_f16, y_f32, a.part_sk, a.tile_arrive};
    const gpu::metal::Access modes[5] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::RW};
    const size_t sizes[5] = {w_b, x_b, y_b, sk_slot.part_bytes, sk_slot.arrive_bytes};
    const size_t nres = (sk > 1) ? 5u : 3u;

    if (use_a10) {
        const int ksg = select_a10_q8_ksg(ni, no, sk);
        char kname[64];
        std::snprintf(kname, sizeof kname,
                      is_planar ? "poly_a10_q8_0_k8_gemm_k%d" : "poly_a10_raw_q8_0_gemm_k%d",
                      ksg);
        metal_detail::dispatch("poly_repack_a10", repack_a10_source(), kname, a, stream,
                               {gx, uint32_t(sk), 1u}, uint32_t(ksg * 32),
                               {refs, nres, true, nullptr, modes, sizes}, 0, fast_math);
    } else {
        char kname[64];
        std::snprintf(kname, sizeof kname,
                      is_planar ? "poly_gemv_q8_0_k8_f16_nr%d" : "poly_gemv_raw_q8_0_f16_ref_nr%d",
                      nr);
        metal_detail::dispatch("poly_repack_q8", repack_source(), kname, a, stream,
                               {gx, uint32_t(sk), uint32_t(rows)}, 128u,
                               {refs, nres, true, nullptr, modes, sizes}, 0, fast_math);
    }
}

void dispatch_q6_f16_impl(bool is_planar, bool is_indexed, const void* w,
                          const int32_t* row_ids, int no, int no_full,
                          const void* x_f16, float* y_f32,
                          int ni, int rows, void* stream, bool fast_math) {
    if (!w || !x_f16 || !y_f32 || ni < 256 || (ni % 256) != 0 || no <= 0 || no_full <= 0 || rows < 1 || rows > 32) {
        throw std::invalid_argument("planar/raw q6_k gemm_f16: bad arguments");
    }
    if (rows > 16 && !is_planar) {
        throw std::invalid_argument("raw q6_k gemm_f16_ref: rows > 16 not supported");
    }
    if (is_planar && (reinterpret_cast<uintptr_t>(w) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_gemm_f16: w_n8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 7ULL) != 0ULL) {
        throw std::invalid_argument("planar/raw q6_k gemm_f16: x_f16 must be 8-byte aligned");
    }
    if (is_indexed) {
        if (!row_ids) throw std::invalid_argument("planar_q6_n8_gemm_f16_indexed: row_ids must not be null");
        if ((reinterpret_cast<uintptr_t>(row_ids) & 3ULL) != 0ULL) {
            throw std::invalid_argument("planar_q6_n8_gemm_f16_indexed: row_ids must be 4-byte aligned");
        }
    }

    const bool use_a10 = (rows >= 2 && metal_planar_pack_a10_available());
    const bool use_a10_tm32 = use_a10 && is_planar && (rows > 16);
    const bool use_a10_tm32_ft1 =
        use_a10_tm32 && !is_indexed && rows <= 32 &&
        no >= 16 && (no & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(y_f32) & 15ULL) == 0ULL &&
        metal_planar_q6k_tm32_ft1_enabled();
    const int nr = use_a10 ? 0 : select_gemv_nr(no);
    const uint32_t gx = use_a10 ? uint32_t((no + 15) / 16) : uint32_t((no + 4 * nr - 1) / (4 * nr));

    int sk = (rows > 16) ? 1 : select_planar_sk(ni, no);
    PlanarSplitKScratch::Slot sk_slot{};
    if (sk > 1) {
        const size_t need_tiles = use_a10 ? size_t(gx) : (size_t(rows) * size_t(gx));
        const size_t tile_el = use_a10 ? 256ULL : size_t(4 * nr);
        const size_t need_part_bytes = need_tiles * size_t(sk) * tile_el * sizeof(float);
        if (!planar_sk_scratch().acquire(stream, need_part_bytes, need_tiles, sk_slot)) {
            sk = 1;
        }
    }

    PlanarGemmF16Args a{};
    a.w = w;
    a.x = x_f16;
    a.y = y_f32;
    a.ids = row_ids;
    a.part_sk = (sk > 1) ? sk_slot.part : nullptr;
    a.tile_arrive = (sk > 1) ? sk_slot.arrive : nullptr;
    a.ni = ni;
    a.no = no;
    a.no_full = no_full;
    a.rows = rows;
    a.sk = sk;
    a.n_active = 1;
    a.grid_x = int32_t(gx);

    const size_t w_b = size_t(no_full) * size_t(ni / 256) * 210ULL;
    const size_t x_b = size_t(rows) * size_t(ni) * 2ULL;
    const size_t y_b = size_t(rows) * size_t(no) * sizeof(float);
    const void* refs[6]{};
    gpu::metal::Access modes[6]{};
    size_t sizes[6]{};
    size_t nres = 0;
    refs[nres] = w;     modes[nres] = gpu::metal::Access::R; sizes[nres++] = w_b;
    refs[nres] = x_f16; modes[nres] = gpu::metal::Access::R; sizes[nres++] = x_b;
    refs[nres] = y_f32; modes[nres] = gpu::metal::Access::W; sizes[nres++] = y_b;
    if (is_indexed) {
        refs[nres] = row_ids; modes[nres] = gpu::metal::Access::R; sizes[nres++] = size_t(no) * sizeof(int32_t);
    }
    if (sk > 1) {
        refs[nres] = a.part_sk;     modes[nres] = gpu::metal::Access::RW; sizes[nres++] = sk_slot.part_bytes;
        refs[nres] = a.tile_arrive; modes[nres] = gpu::metal::Access::RW; sizes[nres++] = sk_slot.arrive_bytes;
    }

    if (use_a10) {
        if (use_a10_tm32_ft1) {
            constexpr int ksg = 2;
            metal_detail::dispatch("poly_repack_a10", repack_a10_source(),
                                   "poly_a10_q6_k_n8_gemm_tm32_ft1_k2", a, stream,
                                   {gx, 1u, 1u}, uint32_t(ksg * 32),
                                   {refs, nres, true, nullptr, modes, sizes}, 0, fast_math);
            return;
        }
        const int ksg = select_a10_q6_ksg(ni, no, sk);
        char kname[64];
        if (is_planar) {
            if (use_a10_tm32) {
                std::snprintf(kname, sizeof kname,
                              is_indexed ? "poly_a10_q6_k_n8_gemm_tm32_idx_k%d" : "poly_a10_q6_k_n8_gemm_tm32_k%d",
                              ksg);
            } else {
                std::snprintf(kname, sizeof kname,
                              is_indexed ? "poly_a10_q6_k_n8_gemm_idx_k%d" : "poly_a10_q6_k_n8_gemm_k%d",
                              ksg);
            }
        } else {
            std::snprintf(kname, sizeof kname, "poly_a10_raw_q6_k_gemm_k%d", ksg);
        }
        metal_detail::dispatch("poly_repack_a10", repack_a10_source(), kname, a, stream,
                               {gx, uint32_t(sk), 1u}, uint32_t(ksg * 32),
                               {refs, nres, true, nullptr, modes, sizes}, 0, fast_math);
    } else {
        char kname[64];
        if (is_planar) {
            std::snprintf(kname, sizeof kname,
                          is_indexed ? "poly_gemv_q6_k_n8_f16_idx_nr%d" : "poly_gemv_q6_k_n8_f16_nr%d",
                          nr);
        } else {
            std::snprintf(kname, sizeof kname, "poly_gemv_raw_q6_k_f16_ref_nr%d", nr);
        }
        metal_detail::dispatch("poly_repack_q8", repack_source(), kname, a, stream,
                               {gx, uint32_t(sk), uint32_t(rows)}, 128u,
                               {refs, nres, true, nullptr, modes, sizes}, 0, fast_math);
    }
}

void dispatch_q6_moe_f16_impl(bool is_planar, const void* w_3d, size_t exp_stride_bytes,
                              const int32_t* expert_ids, int n_active,
                              const void* x_f16, float* y_f32,
                              int ni, int no, int rows, void* stream,
                              bool fast_math, bool x_per_expert) {
    if (!w_3d || !expert_ids || !x_f16 || !y_f32 || n_active <= 0 ||
        ni < 256 || (ni % 256) != 0 || no <= 0 || rows < 1 || rows > 16) {
        throw std::invalid_argument("planar/raw q6_k moe_gemm_f16: bad arguments");
    }
    if (is_planar && (reinterpret_cast<uintptr_t>(w_3d) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_moe_gemm_f16: w_n8_3d must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_f16) & 7ULL) != 0ULL) {
        throw std::invalid_argument("planar/raw q6_k moe_gemm_f16: x_f16 must be 8-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(expert_ids) & 3ULL) != 0ULL) {
        throw std::invalid_argument("planar/raw q6_k moe_gemm_f16: expert_ids must be 4-byte aligned");
    }
    const size_t expert_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
    const size_t stride = (exp_stride_bytes == 0) ? expert_bytes : exp_stride_bytes;
    if (stride < expert_bytes) {
        throw std::invalid_argument("planar/raw q6_k moe_gemm_f16: exp_stride_bytes < expert_bytes");
    }
    if (is_planar && (stride & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_moe_gemm_f16: exp_stride_bytes must be 16-byte aligned");
    }

    PlanarGemmF16Args a{};
    a.w = w_3d;
    a.x = x_f16;
    a.y = y_f32;
    a.ids = expert_ids;
    a.exp_stride_bytes = stride;
    a.ni = ni;
    a.no = no;
    a.no_full = no;
    a.rows = rows;
    a.sk = 1;
    a.n_active = n_active;
    a.x_per_expert = x_per_expert ? 1 : 0;

    const size_t x_b = size_t(x_per_expert ? n_active : 1) * size_t(rows) * size_t(ni) * 2ULL;
    const size_t y_b = size_t(n_active) * size_t(rows) * size_t(no) * sizeof(float);
    const size_t ids_b = size_t(n_active) * sizeof(int32_t);
    const void* refs[4] = {w_3d, x_f16, y_f32, expert_ids};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {0ULL, x_b, y_b, ids_b};  // w_3d size=0 spans full backing allocation

    if (rows >= 2 && metal_planar_pack_a10_available()) {
        const int ksg = select_a10_q6_ksg(ni, no, 1);
        char kname[64];
        std::snprintf(kname, sizeof kname,
                      is_planar ? "poly_a10_q6_k_n8_gemm_moe_k%d" : "poly_a10_raw_q6_k_gemm_moe_k%d",
                      ksg);
        const uint32_t gx = uint32_t((no + 15) / 16);
        metal_detail::dispatch("poly_repack_a10", repack_a10_source(), kname, a, stream,
                               {gx, 1u, uint32_t(n_active)}, uint32_t(ksg * 32),
                               {refs, 4u, true, nullptr, modes, sizes}, 0, fast_math);
    } else {
        const int nr = select_gemv_nr(no);
        char kname[64];
        std::snprintf(kname, sizeof kname,
                      is_planar ? "poly_gemv_q6_k_n8_f16_moe_nr%d" : "poly_gemv_raw_q6_k_f16_moe_ref_nr%d",
                      nr);
        const uint32_t gx = uint32_t((no + 4 * nr - 1) / (4 * nr));
        metal_detail::dispatch("poly_repack_q8", repack_source(), kname, a, stream,
                               {gx, 1u, uint32_t(n_active * rows)}, 128u,
                               {refs, 4u, true, nullptr, modes, sizes}, 0, fast_math);
    }
}

}  // namespace

void planar_q8_k8_gemm_f16(const void* w_k8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math) {
    dispatch_q8_f16_impl(true, w_k8, x_f16, y_f32, ni, no, rows, stream, fast_math);
}

void raw_ggml_q8_0_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math) {
    dispatch_q8_f16_impl(false, w_ggml, x_f16, y_f32, ni, no, rows, stream, fast_math);
}

void planar_q6_n8_gemm_f16(const void* w_n8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math) {
    dispatch_q6_f16_impl(true, false, w_n8, nullptr, no, no, x_f16, y_f32, ni, rows, stream, fast_math);
}

void planar_q6_n8_gemm_f16_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const void* x_f16, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math) {
    dispatch_q6_f16_impl(true, true, w_n8, row_ids, n_sel, no_full, x_f16, y_f32, ni, rows, stream, fast_math);
}

void raw_ggml_q6_k_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math) {
    dispatch_q6_f16_impl(false, false, w_ggml, nullptr, no, no, x_f16, y_f32, ni, rows, stream, fast_math);
}

void planar_q6_n8_moe_gemm_f16(const void* w_n8_3d, size_t exp_stride_bytes,
                               const int32_t* expert_ids, int n_active,
                               const void* x_f16, float* y_f32,
                               int ni, int no, int rows, void* stream,
                               bool fast_math, bool x_per_expert) {
    dispatch_q6_moe_f16_impl(true, w_n8_3d, exp_stride_bytes, expert_ids, n_active,
                             x_f16, y_f32, ni, no, rows, stream, fast_math, x_per_expert);
}

void raw_ggml_q6_k_moe_gemm_f16_ref(const void* w_ggml_3d, size_t exp_stride_bytes,
                                    const int32_t* expert_ids, int n_active,
                                    const void* x_f16, float* y_f32,
                                    int ni, int no, int rows, void* stream,
                                    bool fast_math, bool x_per_expert) {
    dispatch_q6_moe_f16_impl(false, w_ggml_3d, exp_stride_bytes, expert_ids, n_active,
                             x_f16, y_f32, ni, no, rows, stream, fast_math, x_per_expert);
}

void planar_q6_n8_ids_q8_1(const void* const* table, const int32_t* ids, uint64_t offset,
                           const void* x_q8_1, size_t x_stride, int x_every,
                           float* y, size_t y_stride, int count, int ni, int no,
                           void* stream, bool fast_math) {
    if (!table || !ids || !x_q8_1 || !y || count < 0 || ni < 256 || (ni % 256) != 0 || no <= 0) {
        throw std::invalid_argument("planar_q6_n8_ids_q8_1: bad arguments");
    }
    if (count == 0) return;
    if ((offset & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_ids_q8_1: offset must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3ULL) != 0ULL || (x_stride & 3ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_ids_q8_1: x_q8_1/x_stride must be 4-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(ids) & 3ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_ids_q8_1: ids must be 4-byte aligned");
    }
    const size_t min_x_stride = kernels::native_q8_1_bytes(ni);
    if (x_stride < min_x_stride || y_stride < size_t(no)) {
        throw std::invalid_argument("planar_q6_n8_ids_q8_1: stride too small");
    }
    PlanarIdsQ8_1Args a{};
    a.p[0] = table;
    a.p[1] = ids;
    a.p[2] = x_q8_1;
    a.p[3] = y;
    a.offset = offset;
    a.x_stride = x_stride;
    a.y_stride = y_stride;
    a.ni = ni;
    a.no = no;
    a.count = count;
    a.x_every = (x_every > 1) ? x_every : 1;

    const int x_rows = (count + a.x_every - 1) / a.x_every;
    const size_t x_b = size_t(x_rows - 1) * x_stride + min_x_stride;
    const size_t y_b = 4ULL * (size_t(count - 1) * y_stride + size_t(no));
    const size_t ids_b = 4ULL * size_t(count);
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, ids_b, x_b, y_b};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t w_b = uint64_t(no) * uint64_t(ni / 256) * 210ULL * uint64_t(count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + uint64_t(x_b) + uint64_t(y_b),
                                    2ULL * uint64_t(count) * uint64_t(ni) * uint64_t(no)});
    }
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_mul_q6_k_n8_ids_q8_1", a, stream,
                           {uint32_t((no + 31) / 32), uint32_t(count), 1u}, 128u,
                           {a.p, 4u, true, table, modes, sizes, true}, 0, fast_math);
}

void planar_q6_n8_mmvq(const void* w_n8, const void* x_q8_1, float* y, int ni, int no, int rows,
                       void* stream, bool fast_math) {
    if (!w_n8 || !x_q8_1 || !y || ni <= 0 || (ni % 256) != 0 || no <= 0 || rows <= 0) {
        throw std::invalid_argument("planar_q6_n8_mmvq: bad arguments");
    }
    if ((reinterpret_cast<uintptr_t>(w_n8) & 15ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_mmvq: w_n8 must be 16-byte aligned");
    }
    if ((reinterpret_cast<uintptr_t>(x_q8_1) & 3ULL) != 0ULL) {
        throw std::invalid_argument("planar_q6_n8_mmvq: x_q8_1 must be 4-byte aligned");
    }
    if (metal_planar_pack_registry_active()) {
        int64_t n_out_reg = 0;
        if (metal_planar_pack_query_entry(w_n8, nullptr, &n_out_reg) == PlanarPackFormat::Q6_K_N8 &&
            n_out_reg > 0 && no != n_out_reg && ((n_out_reg & 7) != 0 || (no & 7) != 0)) {
            metal_planar_q6_n8_abort_unsupported("planar_q6_n8_mmvq(unaligned row slice)", w_n8);
        }
    }
    const size_t x_row = kernels::native_q8_1_bytes(ni);
    const size_t w_b = size_t(no) * size_t(ni / 256) * 210ULL;
    const size_t x_b = kernels::native_q8_1_bytes(ni, rows);
    const size_t y_b = 4ULL * size_t(no) * size_t(rows);

    PlanarQ8Args a{};
    a.p[0] = w_n8;
    a.p[1] = x_q8_1;
    a.p[2] = y;
    a.xstride = x_row;
    a.ystride = uint64_t(no);
    a.ni = ni;
    a.no = no;
    a.rows = rows;
    a.count = 1;
    a.kind = 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(w_b) + uint64_t(x_b) + uint64_t(y_b),
                                    2ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(no)});
    }
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {w_b, x_b, y_b};
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_mul_q6_k_n8_mmvq_q8_1", a, stream,
                           {uint32_t((no + 31) / 32), uint32_t(rows), 1u}, 128u,
                           {a.p, 3u, true, nullptr, modes, sizes, true}, 0, fast_math);
}

void planar_q6_n8_mmvq_slots(const kernels::MmvqSlots& a, int count, int ni, int no,
                             void* stream, bool fast_math) {
    if (count <= 0) return;
    if (count > 8 || ni <= 0 || (ni % 256) != 0 || no <= 0) {
        throw std::invalid_argument("planar_q6_n8_mmvq_slots: bad arguments");
    }
    for (int i = 0; i < count; ++i) {
        if (!a.w[i] || !a.x[i] || !a.y[i]) {
            throw std::invalid_argument("planar_q6_n8_mmvq_slots: null slot pointer");
        }
        if ((reinterpret_cast<uintptr_t>(a.w[i]) & 15ULL) != 0ULL) {
            throw std::invalid_argument("planar_q6_n8_mmvq_slots: w_n8 must be 16-byte aligned");
        }
        if ((reinterpret_cast<uintptr_t>(a.x[i]) & 3ULL) != 0ULL) {
            throw std::invalid_argument("planar_q6_n8_mmvq_slots: x_q8_1 must be 4-byte aligned");
        }
    }
    if (metal_planar_pack_registry_active()) {
        for (int i = 0; i < count; ++i) {
            int64_t n_out_reg = 0;
            if (metal_planar_pack_query_entry(a.w[i], nullptr, &n_out_reg) == PlanarPackFormat::Q6_K_N8 &&
                n_out_reg > 0 && no != n_out_reg && ((n_out_reg & 7) != 0 || (no & 7) != 0)) {
                metal_planar_q6_n8_abort_unsupported("planar_q6_n8_mmvq_slots(unaligned row slice)", a.w[i]);
            }
        }
    }
    const size_t w_b = size_t(no) * size_t(ni / 256) * 210ULL;
    const size_t x_b = kernels::native_q8_1_bytes(ni, 1);
    const size_t y_b = 4ULL * size_t(no);

    PlanarQ8Args q{};
    q.ni = ni;
    q.no = no;
    q.rows = count;
    q.count = count;
    q.kind = 8;

    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    for (int i = 0; i < count; ++i) {
        q.p[3 * i + 0] = a.w[i];
        q.p[3 * i + 1] = a.x[i];
        q.p[3 * i + 2] = a.y[i];
        modes[3 * i + 0] = gpu::metal::Access::R;
        modes[3 * i + 1] = gpu::metal::Access::R;
        modes[3 * i + 2] = gpu::metal::Access::W;
        sizes[3 * i + 0] = w_b;
        sizes[3 * i + 1] = x_b;
        sizes[3 * i + 2] = y_b;
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(count) * (uint64_t(w_b) + uint64_t(x_b) + uint64_t(y_b));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, b,
                                    2ULL * uint64_t(count) * uint64_t(ni) * uint64_t(no)});
    }
    metal_detail::dispatch("poly_repack_q8", repack_source(), "poly_mul_q6_k_n8_mmvq_slots_q8_1", q, stream,
                           {uint32_t((no + 31) / 32), uint32_t(count), 1u}, 128u,
                           {q.p, size_t(3 * count), true, nullptr, modes, sizes, true}, 0, fast_math);
}

namespace {

// Tiny lazily-allocated per-stream FP16 activation staging ring for FP32 -> FP16 head fallbacks
// when metal_dense_a10_to_half is unavailable (0 B allocated when STRATA_METAL_PLANAR_Q6K is off).
struct PlanarF16XScratch {
    static constexpr size_t kRingSlots = 4ULL;
    struct StreamRing {
        void* base = nullptr;
        size_t slot_bytes = 0;
        uint32_t cursor = 0;
    };
    std::mutex mu;
    std::unordered_map<void*, StreamRing> by_stream;
    std::vector<void*> retired;

    ~PlanarF16XScratch() {
        bool any = !retired.empty();
        for (const auto& kv : by_stream) {
            if (kv.second.base) any = true;
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : by_stream) {
                if (kv.second.base) gpu::free_device(kv.second.base);
            }
            for (void* p : retired) {
                if (p) gpu::free_device(p);
            }
        }
    }

    bool ensure_locked(StreamRing& ring, void* stream, size_t need_bytes) noexcept {
        const size_t aligned = (need_bytes + 255ULL) & ~255ULL;
        if (ring.base && aligned <= ring.slot_bytes) return true;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        const size_t next_slot = std::max<size_t>(aligned, std::max<size_t>(ring.slot_bytes * 2ULL, 128ULL << 10));
        if (next_slot > SIZE_MAX / kRingSlots) return false;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, next_slot * kRingSlots) != gpu::kSuccess) return false;
        if (ring.base) retired.push_back(ring.base);
        ring.base = p;
        ring.slot_bytes = next_slot;
        return true;
    }

    bool ensure(void* stream, size_t need_bytes) noexcept {
        try {
            std::lock_guard<std::mutex> lk(mu);
            return ensure_locked(by_stream[stream], stream, need_bytes);
        } catch (...) {
            return false;
        }
    }

    void* acquire(void* stream, size_t need_bytes) {
        std::lock_guard<std::mutex> lk(mu);
        auto& ring = by_stream[stream];
        if (!ensure_locked(ring, stream, need_bytes)) return nullptr;
        const uint32_t idx = (ring.cursor++) & uint32_t(kRingSlots - 1ULL);
        return static_cast<uint8_t*>(ring.base) + size_t(idx) * ring.slot_bytes;
    }
};

PlanarF16XScratch& planar_f16_x_scratch() {
    static PlanarF16XScratch s;
    return s;
}

void* convert_f32_x_to_f16(const float* x_f32, int ni, int rows, void* stream) {
    if (!x_f32 || ni <= 0 || rows <= 0) return nullptr;
    const size_t need = size_t(rows) * size_t(ni) * sizeof(uint16_t);
    // Always use per-stream ring scratch (avoids cross-stream aliasing on DenseA10Scratch::xh_main).
    void* xh = planar_f16_x_scratch().acquire(stream, need);
    if (!xh) {
        throw std::runtime_error("planar_q6_n8_gemm_f32: failed to acquire per-stream FP16 activation scratch");
    }
    metal_detail::to_half(x_f32, xh, ni, ni, rows, stream);
    return xh;
}

}  // namespace

bool metal_planar_q6_n8_ensure_f16_scratch(void* stream, size_t elems) noexcept {
    if (elems == 0 || elems > SIZE_MAX / sizeof(uint16_t)) return false;
    return planar_f16_x_scratch().ensure(stream, elems * sizeof(uint16_t));
}

void planar_q6_n8_gemm_f32(const void* w_n8, const float* x_f32, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math) {
    if (!w_n8 || !x_f32 || !y_f32 || ni < 256 || (ni % 256) != 0 || no <= 0 || rows <= 0) {
        throw std::invalid_argument("planar_q6_n8_gemm_f32: bad arguments");
    }
    if (metal_planar_pack_registry_active()) {
        int64_t n_out_reg = 0;
        if (metal_planar_pack_query_entry(w_n8, nullptr, &n_out_reg) == PlanarPackFormat::Q6_K_N8 &&
            n_out_reg > 0 && no != n_out_reg && ((n_out_reg & 7) != 0 || (no & 7) != 0)) {
            metal_planar_q6_n8_abort_unsupported("planar_q6_n8_gemm_f32(unaligned row slice)", w_n8);
        }
    }
    for (int at = 0; at < rows; at += 32) {
        const int chunk = std::min(32, rows - at);
        void* xh = convert_f32_x_to_f16(x_f32 + size_t(at) * size_t(ni), ni, chunk, stream);
        planar_q6_n8_gemm_f16(w_n8, xh, y_f32 + size_t(at) * size_t(no), ni, no, chunk, stream, fast_math);
    }
}

void planar_q6_n8_gemm_f32_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const float* x_f32, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math) {
    if (!w_n8 || !row_ids || !x_f32 || !y_f32 || ni < 256 || (ni % 256) != 0 ||
        n_sel <= 0 || no_full <= 0 || rows <= 0) {
        throw std::invalid_argument("planar_q6_n8_gemm_f32_indexed: bad arguments");
    }
    for (int at = 0; at < rows; at += 32) {
        const int chunk = std::min(32, rows - at);
        void* xh = convert_f32_x_to_f16(x_f32 + size_t(at) * size_t(ni), ni, chunk, stream);
        planar_q6_n8_gemm_f16_indexed(w_n8, row_ids, n_sel, no_full, xh,
                                      y_f32 + size_t(at) * size_t(n_sel), ni, chunk, stream, fast_math);
    }
}

namespace metal_detail {

bool verify_planar_pack_a10_pipelines_compile(std::string* err_out) {
#if defined(__APPLE__)
    if (__builtin_available(macOS 26.0, *)) {
        static constexpr const char* kKernels[21] = {
            "poly_a10_q8_0_k8_gemm_k2",
            "poly_a10_q8_0_k8_gemm_k4",
            "poly_a10_q8_0_k8_gemm_k8",
            "poly_a10_raw_q8_0_gemm_k2",
            "poly_a10_raw_q8_0_gemm_k4",
            "poly_a10_raw_q8_0_gemm_k8",
            "poly_a10_q6_k_n8_gemm_k2",
            "poly_a10_q6_k_n8_gemm_k4",
            "poly_a10_q6_k_n8_gemm_idx_k2",
            "poly_a10_q6_k_n8_gemm_idx_k4",
            "poly_a10_q6_k_n8_gemm_moe_k2",
            "poly_a10_q6_k_n8_gemm_moe_k4",
            "poly_a10_q6_k_n8_gemm_tm32_k2",
            "poly_a10_q6_k_n8_gemm_tm32_k4",
            "poly_a10_q6_k_n8_gemm_tm32_idx_k2",
            "poly_a10_q6_k_n8_gemm_tm32_idx_k4",
            "poly_a10_q6_k_n8_gemm_tm32_ft1_k2",
            "poly_a10_raw_q6_k_gemm_k2",
            "poly_a10_raw_q6_k_gemm_k4",
            "poly_a10_raw_q6_k_gemm_moe_k2",
            "poly_a10_raw_q6_k_gemm_moe_k4",
        };
        const auto& src = repack_a10_source();
        for (bool fm : {false, true}) {
            for (const char* k : kKernels) {
                std::string err;
                if (!strata::poly::metal_detail::pipeline("poly_repack_a10", src.c_str(), k, err, fm)) {
                    if (err_out) *err_out = std::string(k) + " (fm=" + (fm ? "1" : "0") + "): " + err;
                    return false;
                }
            }
        }
        return true;
    }
#endif
    if (err_out) *err_out = "skipped (macOS < 26.0)";
    return true;
}

}  // namespace metal_detail

}  // namespace strata::poly
