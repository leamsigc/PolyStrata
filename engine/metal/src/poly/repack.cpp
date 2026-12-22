// engine/metal/src/poly/repack.cpp - Load-time Planar Q8_0 repack, registry, hard guards, and Metal dispatchers.
#include "repack.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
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

struct PlanarEntry {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    int64_t n_in = 0;
    int64_t n_out = 0;
};

struct PlanarRegistry {
    std::mutex mu;
    std::vector<PlanarEntry> entries;
    std::atomic<bool> active{false};
};

PlanarRegistry& registry() {
    static PlanarRegistry r;
    return r;
}

const std::string& repack_source() {
    static const std::string src =
        std::string("#include <metal_stdlib>\nusing namespace metal;\n") +
        metal_detail::read_source(STRATA_POLY_REPACK_SOURCE);
    return src;
}

bool env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && std::string_view(v) == "1";
}

uint32_t planar_fast_grid_x(const PlanarQ8Args& a, uint32_t nr, uint32_t nsg) {
    uint32_t total_sg = 0;
    if (a.kind == 9) {
        for (int j = 0; j < a.count; ++j) total_sg += (a.outputs[j] + nr - 1u) / nr;
    } else {
        total_sg = (uint32_t(a.no) + nr - 1u) / nr;
    }
    return (total_sg + nsg - 1u) / nsg;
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
    return registry().active.load(std::memory_order_acquire);
}

void metal_planar_q8_register(const void* dev_ptr, size_t bytes, int64_t n_in, int64_t n_out) {
    if (!dev_ptr || bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    const uintptr_t hi = lo + bytes;
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::lower_bound(r.entries.begin(), r.entries.end(), lo,
                               [](const PlanarEntry& e, uintptr_t addr) { return e.lo < addr; });
    if (it != r.entries.end() && it->lo == lo) {
        it->hi = hi;
        it->n_in = n_in;
        it->n_out = n_out;
    } else {
        r.entries.insert(it, PlanarEntry{lo, hi, n_in, n_out});
    }
    r.active.store(true, std::memory_order_release);
}

void metal_planar_q8_unregister(const void* dev_ptr) {
    if (!dev_ptr) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(dev_ptr);
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::lower_bound(r.entries.begin(), r.entries.end(), lo,
                               [](const PlanarEntry& e, uintptr_t addr) { return e.lo < addr; });
    if (it != r.entries.end() && it->lo == lo) r.entries.erase(it);
    r.active.store(!r.entries.empty(), std::memory_order_release);
}

void metal_planar_q8_unregister_range(const void* base, size_t bytes) {
    if (!base || bytes == 0) return;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + bytes;
    auto& r = registry();
    if (!r.active.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(r.mu);
    r.entries.erase(std::remove_if(r.entries.begin(), r.entries.end(),
                                   [lo, hi](const PlanarEntry& e) { return e.lo >= lo && e.hi <= hi; }),
                    r.entries.end());
    r.active.store(!r.entries.empty(), std::memory_order_release);
}

void metal_planar_q8_clear_registry() {
    auto& r = registry();
    std::lock_guard<std::mutex> lk(r.mu);
    r.entries.clear();
    r.active.store(false, std::memory_order_release);
}

bool metal_planar_q8_is_registered(const void* dev_ptr) noexcept {
    if (!dev_ptr) return false;
    auto& r = registry();
    if (!r.active.load(std::memory_order_acquire)) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dev_ptr);
    std::lock_guard<std::mutex> lk(r.mu);
    auto it = std::upper_bound(r.entries.begin(), r.entries.end(), addr,
                               [](uintptr_t a, const PlanarEntry& e) { return a < e.lo; });
    if (it == r.entries.begin()) return false;
    --it;
    return addr >= it->lo && addr < it->hi;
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

}  // namespace strata::poly
