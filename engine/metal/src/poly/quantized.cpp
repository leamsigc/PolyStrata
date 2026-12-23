// PolyStrata projections on the GGUF block decoders of dequant.metal. All dispatch
// and graph ownership stays in PolyStrata's Metal runtime.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "draft_head_q4.hpp"
#include "strata/quant/types.hpp"
#include "launch.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "moe_mpp.hpp"
#include "moe_mpp_a10.hpp"
#include "moe_i8.hpp"
#include "dense_a10.hpp"
#include "gr_mpp_i8.hpp"
#include "metal_balanced_budget.hpp"
#include "mmq.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <vector>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
namespace strata::poly::metal_detail {
namespace {
// The block structs and tables (the quant header in its Metal mode) and the block decoders, ahead of a kernel file
std::string block_source() {
    return "#include <metal_stdlib>\nusing namespace metal;\n#define GGML_COMMON_DECL_METAL\n#define GGML_COMMON_IMPL_METAL\n"+
           read_source(STRATA_POLY_QUANT_COMMON)+read_source(STRATA_POLY_DEQUANT_SOURCE);
}
int64_t block_values(int t) { return quant::type_info(t)->blck; }
std::string quant_source() { return block_source()+read_source(STRATA_POLY_QUANT_SOURCE); }
enum class MmBackendPref : int { Auto = 0, M4 = 1, M3 = 2, Scalar = 3 };
MmBackendPref mm_backend_env_pref() {
    static const MmBackendPref pref = [] {
        const char* raw = std::getenv("STRATA_METAL_MM_BACKEND");
        if (!raw || !*raw) return MmBackendPref::Auto;
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "auto") return MmBackendPref::Auto;
        if (s == "m4") return MmBackendPref::M4;
        if (s == "m3") return MmBackendPref::M3;
        if (s == "scalar") return MmBackendPref::Scalar;
        std::fprintf(stderr,
                     "strata-poly: warning: invalid STRATA_METAL_MM_BACKEND='%s' "
                     "(expected auto|m4|m3|scalar), falling back to auto\n",
                     raw);
        return MmBackendPref::Auto;
    }();
    return pref;
}
std::atomic<int> g_mm_backend_override{-1};
// Metal 4 MPP matrix library (mm.metal), probed once.
bool mm_m4_ready() {
    static const bool ready=[] {
        try {
            std::string error;
            return strata::poly::metal_detail::pipeline("poly_mm",mm_source().c_str(),"poly_mm_q4_K_64_64_64_4",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
// Pure Metal 3 simdgroup matrix library (mm_m3.metal), probed once.
bool mm_m3_ready() {
    static const bool ready=[] {
        try {
            std::string error;
            return strata::poly::metal_detail::pipeline("poly_mm_m3",mm_m3_source().c_str(),"poly_mm_m3_q4_K_64_64_32_4",error)!=nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ready;
}
bool mm_ready() {
    return mm_backend()!=MmBackend::None;
}
}   // (out of the anonymous namespace: quantized.hpp declares it for the other poly sources)
const std::string& mm_source() {
    static const std::string source=block_source()+read_source(STRATA_POLY_MM_SOURCE);
    return source;
}
const std::string& mm_m3_source() {
    static const std::string source=block_source()+read_source(STRATA_POLY_MM_M3_SOURCE);
    return source;
}
void set_mm_backend_for_test(int mode) noexcept {
    g_mm_backend_override.store(mode,std::memory_order_release);
}
MmBackend mm_backend() {
    const int ov=g_mm_backend_override.load(std::memory_order_acquire);
    if(ov==0) return MmBackend::None;
    if(ov==1) return mm_m3_ready()?MmBackend::Metal3Simdgroup:MmBackend::None;
    if(ov==2) return mm_m4_ready()?MmBackend::Metal4Mpp:MmBackend::None;
    switch(mm_backend_env_pref()) {
    case MmBackendPref::Scalar: return MmBackend::None;
    case MmBackendPref::M3: return mm_m3_ready()?MmBackend::Metal3Simdgroup:MmBackend::None;
    case MmBackendPref::M4: return mm_m4_ready()?MmBackend::Metal4Mpp:MmBackend::None;
    case MmBackendPref::Auto:
    default:
        if(mm_m4_ready()) return MmBackend::Metal4Mpp;
        if(mm_m3_ready()) return MmBackend::Metal3Simdgroup;
        return MmBackend::None;
    }
}
const char* mm_backend_name() {
    switch(mm_backend()) {
    case MmBackend::Metal4Mpp: return "m4";
    case MmBackend::Metal3Simdgroup: return "m3";
    case MmBackend::None: return "scalar";
    }
    return "scalar";
}
bool is_apple10() {
    return hw_topo().is_apple10;
}
namespace {
uint64_t nr4_min() {
    static const uint64_t env_lim=[] {
        if(const char* v=std::getenv("STRATA_METAL_NR4_MIN"); v && *v) {
            char* end=nullptr;
            const long long parsed=std::strtoll(v,&end,10);
            if(end!=v && *end=='\0' && parsed>0) return uint64_t(parsed);
        }
        return 0ULL;
    }();
    if(env_lim>0) return env_lim;
    return topo_nr4_min(hw_topo().gpu_cores);
}
struct K1Config {
    bool enabled=false;
    bool disabled=false;
    int nr=4;
    int lpr=32;
};
const K1Config& k1_config() {
    static const K1Config cfg=[] {
        K1Config c;
        const char* ek1=std::getenv("STRATA_METAL_K1");
        const char* enr=std::getenv("STRATA_METAL_K1_NR");
        const char* elpr=std::getenv("STRATA_METAL_K1_LPR");
        if(ek1 && std::string_view(ek1)=="0") { c.disabled=true; return c; }
        int lpr=32,nr=0;
        if(elpr && *elpr) {
            const int v=std::atoi(elpr);
            if(v==8 || v==32) { lpr=v; c.enabled=true; }
        }
        if(enr && *enr) {
            const int v=std::atoi(enr);
            if(v==2 || v==4 || v==8) { nr=v; c.enabled=true; }
        }
        if(ek1 && std::string_view(ek1)=="1") c.enabled=true;
        if(c.enabled) {
            c.lpr=lpr;
            if(lpr==8) c.nr=(nr==2 || nr==4)?nr:4;
            else c.nr=(nr==4 || nr==8)?nr:4;
        }
        return c;
    }();
    return cfg;
}
bool k1_supported(int t) {
    switch(t) {
    case 8: case 12: case 13: case 14: case 16: case 17: case 18: case 19:
    case 20: case 21: case 22: case 23: case 39: case 40: case 42: return true;
    default: return false;
    }
}
enum class K09Mode { Auto, Off, On };
K09Mode k09_mode() {
    static const K09Mode mode=[] {
        const char* v=std::getenv("STRATA_METAL_K09");
        if(v && std::string_view(v)=="0") return K09Mode::Off;
        if(v && std::string_view(v)=="1") return K09Mode::On;
        return K09Mode::Auto;
    }();
    return mode;
}
bool k09_active(int t) {
    const K09Mode m=k09_mode();
    if(m==K09Mode::Off) return false;
    if(!gpu::metal::optimize() || !k1_supported(t)) return false;
    // Preserve high-bandwidth short4 fast decode kernels for Q4_K/Q5_K/Q6_K in Auto mode.
    if(m==K09Mode::Auto && (t==12 || t==13 || t==14)) return false;
    return m==K09Mode::On || !is_apple10();
}
struct GuSituArgs {   // quantized.metal's GuSituArgs
    const void* p[7]{};
    uint64_t xstride=0,offset_g=0,offset_u=0;
    int ni=0,n_ff=0,count=0,every=1;
    float beta=0.0f,lb=0.0f;
};
static_assert(sizeof(GuSituArgs)==104);
struct MmTile { int tm=64,tn=64,tk=64,sg=4; };   // mm.metal's tile: rows, outputs, values a step, SIMD groups
struct MArgs {   // mm.metal's MmArgs
    const void* p[7]{};
    uint64_t stride=0,row_bytes=0,ld=0;
    int ni=0,no=0,total=0;
};
static_assert(sizeof(MArgs)==96);
struct GArgs {   // mm.metal's GemmArgs
    const void* p[3]{};
    int m=0,n=0,k=0,pad=0;
};
static_assert(sizeof(GArgs)==40);
struct DqI8Args {   // mm.metal's DqI8Args
    const void* p[3]{};
    uint64_t row_bytes=0;
    int ni=0,no=0;
};
static_assert(sizeof(DqI8Args)==40);
struct HalfToI8Args {   // mm.metal's HalfToI8Args
    const void* p[3]{};
    int rows=0,cols=0;
};
static_assert(sizeof(HalfToI8Args)==32);
struct GemmI8Args {   // mm.metal's GemmI8Args
    const void* p[5]{};
    int m=0,n=0,k=0,pad=0;
};
static_assert(sizeof(GemmI8Args)==56);
struct GemmI8SplitKArgs {   // mm.metal's GemmI8SplitKArgs
    const void* p[6]{};
    int m=0,n=0,k=0,sk=0;
};
static_assert(sizeof(GemmI8SplitKArgs)==64);
struct GuSwigluArgs {   // quantized.metal's GuSwigluArgs
    const void* p[5]{};
    uint64_t xstride=0,offset_g=0,offset_u=0;
    int ni=0,n_ff=0,count=0,every=1;
};
static_assert(sizeof(GuSwigluArgs)==80);
struct NormQ8Args {   // quantized.metal's NormQ8Args
    const void* p[5]{};
    int n=0,rows=0;
    float eps=0.0f;
    int kind=0;
};
static_assert(sizeof(NormQ8Args)==56);
struct DenseGuSwigluArgs {   // quantized.metal's DenseGuSwigluArgs
    const void* p[4]{};
    uint64_t xstride=0;
    int ni=0,n_ff=0,rows=0,pad=0;
};
static_assert(sizeof(DenseGuSwigluArgs)==56);
// The fp16 copy of a dense matrix (poly_dq) that poly_gemm reads: grown in geometric power-of-2 buckets
// (1, 2, 4, 8, 16, 32, 64 MiB) up to kDqMax so retired slabs (kept until process exit so live GraphExec ICB
// args_buf pointers never dangle) stay strictly bounded (< kDqMax, <= 63 MiB worst case).  Larger matrices
// than kDqMax bytes of halves (an output head) and calls of fewer than kDqRows rows stay with poly_mm.
constexpr size_t kDqMax=size_t(64)<<20;
struct DqStore {
    std::mutex mu;
    void* buf=nullptr;
    size_t cap=0;
    size_t retired_bytes=0;
    bool pinned_by_capture=false;
    bool has_sole_stream=false;
    void* sole_stream=nullptr;
    bool multi_stream=false;
    uint32_t active_leases=0;
    std::atomic<size_t> cap_atomic{0};
    std::atomic<size_t> retired_atomic{0};
    std::vector<void*> retired;

    struct Lease {
        DqStore* store = nullptr;
        void* ptr = nullptr;
        Lease() = default;
        Lease(DqStore* st, void* p) noexcept : store(st), ptr(p) {}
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

    ~DqStore() {
        if(buf || !retired.empty()) {
            gpu::device_synchronize();
            if(buf) gpu::free_device(buf);
            for(void* p:retired) gpu::free_device(p);
        }
    }
    void end_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if(active_leases>0) --active_leases;
    }
    void* ensure_locked(size_t need, void* s, bool pin_unknown_stream) {
        if(need==0 || need>kDqMax) return nullptr;
        if(gpu::stream_capturing(static_cast<gpu::Stream>(s))) {
            pinned_by_capture=true;
        }
        if(pin_unknown_stream) {
            pinned_by_capture=true;
            multi_stream=true;
        } else if(!multi_stream) {
            if(!has_sole_stream) {
                has_sole_stream=true;
                sole_stream=s;
            } else if(sole_stream!=s) {
                multi_stream=true;
            }
        }
        if(buf && cap>=need) return buf;
        size_t alloc_bytes=size_t(1u)<<20;
        while(alloc_bytes<need && alloc_bytes<kDqMax) alloc_bytes<<=1;
        if(alloc_bytes>kDqMax) alloc_bytes=kDqMax;
        void* next=nullptr;
        if(gpu::malloc_device_raw(&next,alloc_bytes)!=gpu::kSuccess) return nullptr;
        if(buf) {
            retired.push_back(buf);
            retired_bytes+=cap;
            retired_atomic.store(retired_bytes, std::memory_order_release);
        }
        buf=next;
        cap=alloc_bytes;
        cap_atomic.store(cap, std::memory_order_release);
        return buf;
    }
    void* ensure(size_t need, void* s, bool pin_unknown_stream) {
        if(need==0 || need>kDqMax) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        return ensure_locked(need, s, pin_unknown_stream);
    }
    Lease ensure_leased(size_t need, void* s) {
        if(need==0 || need>kDqMax) return {};
        std::lock_guard<std::mutex> lk(mu);
        void* p = ensure_locked(need, s, /*pin_unknown_stream=*/false);
        if(p) ++active_leases;
        return Lease{this, p};
    }
    void release_uncaptured(void* s) {
        std::lock_guard<std::mutex> lk(mu);
        if(pinned_by_capture || gpu::stream_capturing(static_cast<gpu::Stream>(s))) return;
        if(active_leases>0) return;
        if(!buf && retired.empty()) return;
        if(multi_stream || (has_sole_stream && sole_stream!=s)) {
            gpu::device_synchronize();
        } else {
            gpu::stream_synchronize(static_cast<gpu::Stream>(s));
        }
        if(buf) {
            gpu::free_device(buf);
            buf=nullptr;
        }
        for(void* p:retired) gpu::free_device(p);
        retired.clear();
        cap=0;
        retired_bytes=0;
        has_sole_stream=false;
        sole_stream=nullptr;
        multi_stream=false;
        cap_atomic.store(0, std::memory_order_release);
        retired_atomic.store(0, std::memory_order_release);
        strata::poly::invalidate_dense_i8_x_cache();
    }
    void reset_capture_pin_for_test() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        pinned_by_capture=false;
    }
};
DqStore& dq_store() {
    static DqStore s;
    return s;
}
// Bounded scratch (<= 8 MiB, geometric power-of-2 growth) for Split-K dense GEMM partial sums;
// kept separate from DqStore so Split-K never invalidates dense FP16/INT8 scratch caches.
constexpr size_t kSplitKMax=size_t(8)<<20;
struct SplitKStore {
    std::mutex mu;
    void* buf=nullptr;
    size_t cap=0;
    std::vector<void*> retired;
    ~SplitKStore() {
        if(buf || !retired.empty()) {
            gpu::device_synchronize();
            if(buf) gpu::free_device(buf);
            for(void* p:retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        if(need==0 || need>kSplitKMax) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if(buf && cap>=need) return buf;
        size_t alloc_bytes=size_t(1u)<<20;
        while(alloc_bytes<need && alloc_bytes<kSplitKMax) alloc_bytes<<=1;
        if(alloc_bytes>kSplitKMax) alloc_bytes=kSplitKMax;
        void* next=nullptr;
        if(gpu::malloc_device_raw(&next,alloc_bytes)!=gpu::kSuccess) return nullptr;
        if(buf) retired.push_back(buf);
        buf=next;
        cap=alloc_bytes;
        return buf;
    }
};
SplitKStore& splitk_store() {
    static SplitKStore s;
    return s;
}
struct DqCacheCfg {
    bool enabled = false;
    bool i8_enabled = true;
    size_t cap_bytes = 0;
};
uint64_t dq_host_ram_bytes() {
#if defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) return mem;
#endif
    gpu::DeviceProp prop{};
    if (gpu::get_device_properties(&prop, 0) == gpu::kSuccess) return uint64_t(prop.totalGlobalMem);
    return 0;
}
DqCacheCfg parse_dq_cache_env() {
    DqCacheCfg cfg{};
    if (const char* raw = std::getenv("STRATA_METAL_DQ_CACHE"); raw && *raw) {
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "1" || s == "true" || s == "on" || s == "yes") cfg.enabled = true;
        else if (s == "0" || s == "false" || s == "off" || s == "no") cfg.enabled = false;
        else throw std::runtime_error(std::string("invalid STRATA_METAL_DQ_CACHE (expected 0/1/false/true/off/on): ") + raw);
    } else {
        cfg.enabled = metal_autotune_enabled();
    }
    if (const char* raw = std::getenv("STRATA_METAL_DQ_CACHE_I8"); raw && *raw) {
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "1" || s == "true" || s == "on" || s == "yes") cfg.i8_enabled = true;
        else if (s == "0" || s == "false" || s == "off" || s == "no") cfg.i8_enabled = false;
        else throw std::runtime_error(std::string("invalid STRATA_METAL_DQ_CACHE_I8 (expected 0/1/false/true/off/on): ") + raw);
    }
    const uint64_t ram = hw_topo().host_ram_bytes ? hw_topo().host_ram_bytes : dq_host_ram_bytes();
    size_t mib = (ram > 0 && ram <= (uint64_t(12) << 30)) ? 64u
               : (ram > 0 && ram <= (uint64_t(24) << 30)) ? 96u
                                                         : 128u;
    if (const char* raw = std::getenv("STRATA_METAL_DQ_CACHE_MIB"); raw && *raw) {
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(raw, &end, 10);
        if (errno != 0 || end == raw || *end != '\0' || v < 0 || v > 4096)
            throw std::runtime_error(std::string("invalid STRATA_METAL_DQ_CACHE_MIB (expected integer in 0..4096): ") + raw);
        mib = static_cast<size_t>(v);
    }
    cfg.cap_bytes = mib << 20;
    return cfg;
}
// Bounded layer-local dense FP16/INT8 dequant cache (STRATA_METAL_DQ_CACHE=1): reuses a single Metal arena across
// layers so multi-pack prefill dequantizes each dense weight once per layer instead of once per pack. Metal's
// per-range hazard tracker orders the next layer's poly_dq writes after the prior layer's GEMM reads without sync.
bool dq_cache_i8_enabled() noexcept;
struct LayerDqCache {
    struct Key {
        const void* w = nullptr;
        int type = 0;
        int64_t nr = 0;
        int64_t nc = 0;
        int fmt = 0;  // 0 = FP16, 1 = INT8_ROW, 2 = INT8_K256
        bool operator==(const Key& o) const {
            return w == o.w && type == o.type && nr == o.nr && nc == o.nc && fmt == o.fmt;
        }
    };
    struct Entry {
        Key key;
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    std::atomic<void*> active_stream{nullptr};
    std::atomic<bool> i8_enabled{true};
    std::mutex mu;
    void* owner_stream = nullptr;
    void* arena = nullptr;
    size_t arena_cap = 0;
    size_t cursor = 0;
    bool layer_enabled = false;
    std::vector<Entry> entries;
    uint64_t hits = 0;
    uint64_t misses = 0;

    ~LayerDqCache() {
        if (arena) {
            gpu::device_synchronize();
            gpu::free_device(arena);
            arena = nullptr;
        }
    }
    bool is_active_for(void* s) const noexcept {
        return s != nullptr && active_stream.load(std::memory_order_acquire) == s;
    }
    void begin_layer(void* s) {
        const DqCacheCfg cfg = parse_dq_cache_env();
        std::lock_guard<std::mutex> lk(mu);
        if (!s) return;
        // Paused layers still own their entries until resume or end_read.
        if (owner_stream && owner_stream != s) return;
        entries.clear();
        cursor = 0;
        layer_enabled = false;
        i8_enabled.store(cfg.i8_enabled, std::memory_order_release);
        if (!cfg.enabled || cfg.cap_bytes == 0 || !gpu::metal::optimize() || !mm_ready()) {
            active_stream.store(nullptr, std::memory_order_release);
            owner_stream = nullptr;
            return;
        }
        if (!arena || arena_cap != cfg.cap_bytes) {
            if (arena) {
                gpu::free_device(arena);
                arena = nullptr;
                arena_cap = 0;
            }
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, cfg.cap_bytes) != gpu::kSuccess || !next) {
                active_stream.store(nullptr, std::memory_order_release);
                owner_stream = nullptr;
                return;
            }
            arena = next;
            arena_cap = cfg.cap_bytes;
        }
        owner_stream = s;
        layer_enabled = true;
        active_stream.store(s, std::memory_order_release);
    }
    void pause(void* s) {
        std::lock_guard<std::mutex> lk(mu);
        if (s != nullptr && owner_stream == s) {
            active_stream.store(nullptr, std::memory_order_release);
        }
    }
    void resume(void* s) {
        std::lock_guard<std::mutex> lk(mu);
        if (s != nullptr && owner_stream == s && layer_enabled && arena && arena_cap > 0) {
            active_stream.store(s, std::memory_order_release);
        }
    }
    void end_read(void* s) {
        std::lock_guard<std::mutex> lk(mu);
        if (s != nullptr && owner_stream != s) return;
        layer_enabled = false;
        active_stream.store(nullptr, std::memory_order_release);
        owner_stream = nullptr;
        entries.clear();
        cursor = 0;
    }
    void free_arena(void* s) {
        std::lock_guard<std::mutex> lk(mu);
        if (s && owner_stream && owner_stream != s) return;
        layer_enabled = false;
        active_stream.store(nullptr, std::memory_order_release);
        owner_stream = nullptr;
        entries.clear();
        cursor = 0;
        if (arena) {
            gpu::free_device(arena);
            arena = nullptr;
            arena_cap = 0;
        }
    }
    void* lookup_or_alloc(void* s, const Key& k, size_t bytes, bool& hit) {
        std::lock_guard<std::mutex> lk(mu);
        if (!s || owner_stream != s || active_stream.load(std::memory_order_relaxed) != s || !arena) return nullptr;
        if (k.fmt != 0 && !dq_cache_i8_enabled()) return nullptr;
        for (const Entry& e : entries) {
            if (e.key == k) {
                hit = true;
                ++hits;
                return e.ptr;
            }
        }
        const size_t off = (cursor + 255u) & ~size_t(255u);
        if (off > arena_cap || bytes > arena_cap - off) return nullptr;
        void* ptr = static_cast<uint8_t*>(arena) + off;
        cursor = off + bytes;
        entries.push_back({k, ptr, bytes});
        hit = false;
        ++misses;
        return ptr;
    }
    void rollback_alloc(void* s, const Key& k, void* ptr) {
        std::lock_guard<std::mutex> lk(mu);
        if (!s || owner_stream != s || !arena) return;
        for (size_t i = entries.size(); i > 0; --i) {
            if (entries[i - 1].key == k && entries[i - 1].ptr == ptr) {
                if (i == entries.size()) {
                    cursor = static_cast<size_t>(static_cast<uint8_t*>(ptr) - static_cast<uint8_t*>(arena));
                }
                entries.erase(entries.begin() + ptrdiff_t(i - 1));
                if (misses > 0) --misses;
                return;
            }
        }
    }
    DqCacheStats stats() {
        std::lock_guard<std::mutex> lk(mu);
        return {hits, misses, arena_cap, cursor, active_stream.load(std::memory_order_relaxed) != nullptr};
    }
    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu);
        hits = 0;
        misses = 0;
    }
};
LayerDqCache& layer_dq_cache() {
    static LayerDqCache c;
    return c;
}
std::atomic<int> dq_cache_i8_override{-1};
bool dq_cache_i8_enabled() noexcept {
    const int ov = dq_cache_i8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return layer_dq_cache().i8_enabled.load(std::memory_order_acquire);
}
struct MoEProfStats { uint64_t act_exp,act_rows; };
MoEProfStats moe_prof_stats(const int32_t* bounds,int n,int64_t total,int64_t max_rows,bool has_from,void* s) {
    if(!bounds) return {1ULL,uint64_t(total)};
    if(gpu::metal::prof_level()>=2) {
        gpu::stream_synchronize(static_cast<gpu::Stream>(s));
        if(const auto* hb=static_cast<const int32_t*>(gpu::host_view(bounds))) {
            uint64_t ae=0,ar=0;
            bool ok=hb[0]>=0;
            for(int e=0;e<n && ok;++e) {
                const int32_t d=hb[e+1]-hb[e];
                if(d<0) { ok=false; break; }
                if(d>0) { ar+=uint64_t(d); ++ae; }
            }
            if(ok && (has_from || ar<=uint64_t(total))) return {ae,ar};
        }
    }
    const uint64_t ae=std::min<uint64_t>(uint64_t(n),has_from?uint64_t(n)*uint64_t(max_rows):uint64_t(total));
    const uint64_t ar=has_from?std::min<uint64_t>(uint64_t(total)*8ULL,uint64_t(n)*uint64_t(max_rows))
                              :std::min<uint64_t>(uint64_t(total),uint64_t(n)*uint64_t(max_rows));
    return {ae,ar};
}
constexpr int64_t kDqRows=128;
thread_local bool g_suppress_dense_i8 = false;
struct PrefillA10Env {
    bool master = false;
    bool dense = true;
};
const PrefillA10Env& prefill_a10_env() noexcept {
    static const PrefillA10Env cfg = []() noexcept {
        PrefillA10Env c;
        c.master = (parse_optional_bool_env("STRATA_METAL_PREFILL_A10") == 1);
        const int ed = parse_optional_bool_env("STRATA_METAL_PREFILL_A10_DENSE");
        c.dense = (ed < 0) ? true : (ed != 0);
        return c;
    }();
    return cfg;
}
std::atomic<int> prefill_a10_override_master{-1};
std::atomic<int> prefill_a10_override_dense{-1};
std::atomic<bool> prefill_a10_override_force{false};
std::atomic<int> dense_i8_row_tile_override{int(DenseI8RowTile::Auto)};
bool dense_i8_splitk_small_n_env() noexcept {
    static const bool on = (parse_optional_bool_env("STRATA_METAL_DENSE_I8_SPLITK_SMALL_N") == 1);
    return on;
}
std::atomic<int> dense_i8_splitk_small_n_override{-1};
std::atomic<int> dq_store_release_override{-1};
enum class DenseI8Mode : int { Off = 0, K256 = 1, Row = 2 };
struct DenseI8Env {
    DenseI8Mode mode = DenseI8Mode::Off;
    bool explicit_off = false;
    bool has_min_n = false;
    bool has_min_k = false;
    bool force = false;
    int min_n = 1024;
    int min_k = 1024;
    int max_k = 0;
};
const DenseI8Env& dense_i8_env() {
    static const DenseI8Env cfg = [] {
        DenseI8Env c;
        if (const char* v = std::getenv("STRATA_METAL_DENSE_I8"); v && *v) {
            const std::string_view sv(v);
            if (sv == "1" || sv == "on" || sv == "true" || sv == "row" || sv == "fullk") c.mode = DenseI8Mode::Row;
            else if (sv == "k256") c.mode = DenseI8Mode::K256;
            else c.explicit_off = true;
        }
        if (const char* f = std::getenv("STRATA_METAL_DENSE_I8_FORCE"); f && std::string_view(f) == "1") {
            c.force = true;
        }
        auto parse_env_nonneg = [](const char* name, int def, bool* was_set = nullptr) -> int {
            if (const char* v = std::getenv(name); v && *v) {
                char* end = nullptr;
                const long long parsed = std::strtoll(v, &end, 10);
                if (end != v && *end == '\0' && parsed >= 0 && parsed <= INT32_MAX) {
                    if (was_set) *was_set = true;
                    return int(parsed);
                }
            }
            return def;
        };
        c.min_n = parse_env_nonneg("STRATA_METAL_DENSE_I8_MIN_N", 1024, &c.has_min_n);
        c.min_k = parse_env_nonneg("STRATA_METAL_DENSE_I8_MIN_K", 1024, &c.has_min_k);
        c.max_k = parse_env_nonneg("STRATA_METAL_DENSE_I8_MAX_K", 0);
        return c;
    }();
    return cfg;
}
struct DenseI8Config {
    DenseI8Mode mode = DenseI8Mode::Off;
    int min_n = 1024;
    int min_k = 1024;
    int max_k = 0;
};
std::atomic<int> dense_i8_override_mode{-1};
std::atomic<bool> dense_i8_override_force{false};
std::atomic<int> dense_i8_override_min_n{-1};
std::atomic<int> dense_i8_override_min_k{-1};
std::atomic<int> dense_i8_override_max_k{-1};
DenseI8Config dense_i8_active_config() {
    const auto& env = dense_i8_env();
    DenseI8Config cfg{};
    const int ov = dense_i8_override_mode.load(std::memory_order_relaxed);
    if (ov == 0) return cfg;
    const bool prefill_a10_dense = metal_prefill_a10_dense_enabled();
    const bool promote_a10 = (ov < 0) && (env.mode == DenseI8Mode::Off) && !env.explicit_off && prefill_a10_dense;
    if (ov < 0 && env.mode == DenseI8Mode::Off && !promote_a10) return cfg;
    cfg.min_n = (!env.has_min_n && prefill_a10_dense && ov < 0) ? 256 : env.min_n;
    cfg.min_k = (!env.has_min_k && prefill_a10_dense && ov < 0) ? 512 : env.min_k;
    cfg.max_k = env.max_k;
    const int ov_min_n = dense_i8_override_min_n.load(std::memory_order_relaxed);
    const int ov_min_k = dense_i8_override_min_k.load(std::memory_order_relaxed);
    const int ov_max_k = dense_i8_override_max_k.load(std::memory_order_relaxed);
    if (ov_min_n >= 0) cfg.min_n = ov_min_n;
    if (ov_min_k >= 0) cfg.min_k = ov_min_k;
    if (ov_max_k >= 0) cfg.max_k = ov_max_k;
    DenseI8Mode m = DenseI8Mode::Off;
    bool force = false;
    if (ov >= 0) {
        if (ov == 1) m = DenseI8Mode::K256;
        else if (ov == 2) m = DenseI8Mode::Row;
        else m = DenseI8Mode::Off;
        force = dense_i8_override_force.load(std::memory_order_relaxed);
    } else if (promote_a10) {
        m = DenseI8Mode::Row;
        force = true;  // metal_prefill_a10_dense_enabled() already checked is_apple10() || test force
    } else {
        m = env.mode;
        force = env.force || prefill_a10_dense;
    }
    if (m != DenseI8Mode::Off && (is_apple10() || force) && mm_backend() == MmBackend::Metal4Mpp) cfg.mode = m;
    return cfg;
}
inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
bool dense_i8_xcache_env() {
    static const bool on = parse_optional_bool_env("STRATA_METAL_DENSE_I8_XCACHE") != 0;
    return on;
}
thread_local uint64_t g_dense_i8_x_epoch = 0;
// Only the metadata is thread-local. All threads share DqStore, so any writer
// must invalidate earlier copies even if they belong to another thread.
std::atomic<uint64_t> dense_i8_scratch_gen{0};
std::atomic<int> dense_i8_xcache_override{-1};
bool dense_i8_xcache_enabled() noexcept {
    const int ov = dense_i8_xcache_override.load(std::memory_order_relaxed);
    return ov >= 0 ? ov != 0 : dense_i8_xcache_env();
}
struct DenseI8XCache {
    uint64_t gen = 0;
    uint64_t epoch = 0;
    bool prequant_pending = false;
    const void* x = nullptr;
    int64_t m = 0;
    int64_t k = 0;
    DenseI8Mode mode = DenseI8Mode::Off;
    void* stream = nullptr;
    void* base = nullptr;
    size_t x_part = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};
DenseI8XCache& dense_i8_x_cache() {
    static thread_local DenseI8XCache c;
    return c;
}
bool metal_gemm_auto_tile_env() {
    static const int env = parse_optional_bool_env("STRATA_METAL_GEMM_AUTO_TILE");
    if (env >= 0) return env != 0;
    return metal_prefill_fuse_enabled();
}
std::atomic<int> gemm_auto_tile_override_mode{-1};
std::atomic<bool> gemm_auto_tile_override_force{false};
bool metal_gemm_auto_tile_active() {
    const int ov = gemm_auto_tile_override_mode.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    const bool on = (ov > 0) ? true : metal_gemm_auto_tile_env();
    const bool force = (ov > 0) && gemm_auto_tile_override_force.load(std::memory_order_relaxed);
    return on && (is_apple10() || force);
}
bool metal_gemm_splitk_env() {
    static const int env = parse_optional_bool_env("STRATA_METAL_GEMM_SPLITK");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled();
}
std::atomic<int> gemm_splitk_override_mode{-1};
bool metal_gemm_splitk_active() {
    if (!gpu::metal::optimize()) return false;
    const int ov = gemm_splitk_override_mode.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return metal_gemm_splitk_env();
}
bool metal_mm_16x32_env() {
    static const int env = parse_optional_bool_env("STRATA_METAL_MM_16X32");
    if (env >= 0) return env != 0;
    return metal_prefill_fuse_enabled();
}
std::atomic<int> mm_16x32_override{-1};
bool metal_mm_16x32_enabled() {
    const int ov = mm_16x32_override.load(std::memory_order_relaxed);
    return (ov >= 0) ? (ov != 0) : metal_mm_16x32_env();
}
}
namespace {
bool use_gemm_64() {
    static const bool on=[] {
        const char* v=std::getenv("STRATA_METAL_GEMM_64");
        if(v && *v) return std::string(v)=="1";
        return !is_apple10();
    }();
    return on;
}
bool is_valid_mm_tile(const MmTile& t) {
    return (t.tm==128 && t.tn==64 && t.tk==64 && t.sg==4) ||
           (t.tm==64 && t.tn==64 && t.tk==64 && t.sg==4) ||
           (t.tm==32 && t.tn==64 && t.tk==64 && t.sg==2) ||
           (t.tm==32 && t.tn==64 && t.tk==64 && t.sg==4) ||
           (t.tm==64 && t.tn==64 && t.tk==32 && t.sg==4) ||
           (t.tm==32 && t.tn==64 && t.tk==32 && t.sg==2) ||
           (t.tm==16 && t.tn==64 && t.tk==64 && t.sg==2) ||
           (t.tm==16 && t.tn==32 && t.tk==64 && t.sg==2) ||
           (t.tm==16 && t.tn==64 && t.tk==32 && t.sg==2);
}
bool mm_128_supported(int type) {
    // Only heavy LUT quants benefit from TM=128 (halving LUT dequant cost); K-quants/Q8_0
    // run faster on double-buffered 64x64x64 with 2x higher threadgroup occupancy across M5 cores.
    return type == 17 || type == 18 || type == 23;
}
bool parse_mm_tile(const char* s,MmTile& out) {
    if(!s || !*s) return false;
    MmTile t{};
    char extra=0;
    const bool ok=(std::sscanf(s,"%d,%d,%d,%d %c",&t.tm,&t.tn,&t.tk,&t.sg,&extra)==4) ||
                  (std::sscanf(s,"%dx%dx%dx%d %c",&t.tm,&t.tn,&t.tk,&t.sg,&extra)==4);
    if(!ok || !is_valid_mm_tile(t)) return false;
    out=t;
    return true;
}
struct OptMmTile { bool set=false; MmTile tile{}; };
OptMmTile read_env_mm_tile(const char* env_name) {
    OptMmTile r{};
    r.set=parse_mm_tile(std::getenv(env_name),r.tile);
    return r;
}
const OptMmTile& env_mm_tile() {
    static const OptMmTile r=read_env_mm_tile("STRATA_METAL_MM_TILE");
    return r;
}
const OptMmTile& env_mm_tile_32() {
    static const OptMmTile r=read_env_mm_tile("STRATA_METAL_MM_TILE_32");
    return r;
}
const OptMmTile& env_mm_tile_16() {
    static const OptMmTile r=read_env_mm_tile("STRATA_METAL_MM_TILE_16");
    return r;
}
MmTile default_mm_tile() {
    const auto& e=env_mm_tile();
    return e.set?e.tile:MmTile{};
}
bool mm_allowed=!(std::getenv("STRATA_METAL_MM") && std::string(std::getenv("STRATA_METAL_MM"))=="0");
MmTile mm_tile=default_mm_tile();
bool mm_tile_forced=false;
}
void allow_mm_rows(bool on) { mm_allowed=on; }
void set_mm_tile(const char* tile) {
    if(tile) {
        mm_tile=MmTile{};
        if(std::sscanf(tile,"%d,%d,%d,%d",&mm_tile.tm,&mm_tile.tn,&mm_tile.tk,&mm_tile.sg)!=4)
            std::sscanf(tile,"%dx%dx%dx%d",&mm_tile.tm,&mm_tile.tn,&mm_tile.tk,&mm_tile.sg);
        mm_tile_forced=true;
    } else {
        mm_tile=default_mm_tile();
        mm_tile_forced=false;
    }
}
void set_dense_i8_mode(int mode, bool force_non_a10, int min_n, int min_k, int max_k) {
    dense_i8_override_force.store(force_non_a10, std::memory_order_relaxed);
    dense_i8_override_min_n.store(min_n, std::memory_order_relaxed);
    dense_i8_override_min_k.store(min_k, std::memory_order_relaxed);
    dense_i8_override_max_k.store(max_k, std::memory_order_relaxed);
    dense_i8_override_mode.store(mode, std::memory_order_relaxed);
}
void set_gemm_auto_tile_mode(int mode, bool force_non_a10) {
    gemm_auto_tile_override_force.store(force_non_a10, std::memory_order_relaxed);
    gemm_auto_tile_override_mode.store(mode, std::memory_order_relaxed);
}
void set_gemm_splitk_mode(int mode) {
    gemm_splitk_override_mode.store(mode, std::memory_order_relaxed);
}
void set_mm_16x32_mode(int mode) {
    mm_16x32_override.store(mode, std::memory_order_relaxed);
}
void set_dq_cache_i8_enabled_for_test(int mode) {
    dq_cache_i8_override.store(mode, std::memory_order_relaxed);
}
bool metal_prefill_a10_enabled() noexcept {
    if (!gpu::metal::optimize()) return false;
    const int ov = prefill_a10_override_master.load(std::memory_order_acquire);
    const bool want = (ov >= 0) ? (ov != 0) : prefill_a10_env().master;
    if (!want) return false;
    const bool force = (ov > 0) && prefill_a10_override_force.load(std::memory_order_acquire);
    return is_apple10() || force;
}
bool metal_prefill_a10_dense_enabled() noexcept {
    if (!metal_prefill_a10_enabled()) return false;
    const int ov = prefill_a10_override_dense.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : prefill_a10_env().dense;
}
void set_prefill_a10_for_test(int master, int dense, bool force_non_a10) noexcept {
    prefill_a10_override_force.store(force_non_a10, std::memory_order_release);
    prefill_a10_override_dense.store(dense, std::memory_order_release);
    prefill_a10_override_master.store(master, std::memory_order_release);
}
void set_dense_i8_row_tile_for_test(DenseI8RowTile tile) noexcept {
    dense_i8_row_tile_override.store(int(tile), std::memory_order_relaxed);
}
bool dense_i8_splitk_small_n_enabled() noexcept {
    const int ov = dense_i8_splitk_small_n_override.load(std::memory_order_acquire);
    return (ov >= 0) ? (ov != 0) : dense_i8_splitk_small_n_env();
}
void set_dense_i8_splitk_small_n_for_test(int mode) noexcept {
    dense_i8_splitk_small_n_override.store(mode, std::memory_order_release);
}
void* dq_store_ensure(size_t bytes) {
    if (bytes == 0 || bytes > kDqMax) return nullptr;
    void* p = dq_store().ensure(bytes, nullptr, /*pin_unknown_stream=*/true);
    if (p) invalidate_dense_i8_x_cache();
    return p;
}
void* dq_store_ensure(size_t bytes, void* s) {
    if (bytes == 0 || bytes > kDqMax) return nullptr;
    void* p = dq_store().ensure(bytes, s, /*pin_unknown_stream=*/false);
    if (p) invalidate_dense_i8_x_cache();
    return p;
}
DqStoreLease dq_store_ensure_leased(size_t bytes, void* s) {
    if (bytes == 0 || bytes > kDqMax) return {};
    DqStore::Lease l = dq_store().ensure_leased(bytes, s);
    if (!l) return {};
    invalidate_dense_i8_x_cache();
    void* p = l.ptr;
    l.store = nullptr;
    l.ptr = nullptr;
    return DqStoreLease{p, true};
}
size_t dq_store_max_bytes() noexcept { return kDqMax; }
size_t dq_store_cap_bytes() noexcept {
    return dq_store().cap_atomic.load(std::memory_order_acquire);
}
size_t dq_store_retired_bytes() noexcept {
    return dq_store().retired_atomic.load(std::memory_order_acquire);
}
void dq_store_release_uncaptured(void* s) noexcept {
    try {
        dq_store().release_uncaptured(s);
    } catch (...) {
    }
}
bool dq_store_release_on_end_read_enabled() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_DQ_STORE_RELEASE");
    const int ov = dq_store_release_override.load(std::memory_order_acquire);
    const int mode = (ov >= 0) ? ov : env;
    const uint64_t ram = hw_topo().host_ram_bytes ? hw_topo().host_ram_bytes : dq_host_ram_bytes();
    const bool legacy_955 = metal_moe_mpp_a10_mode() >= 3 ||
                            dense_i8_splitk_small_n_enabled() ||
                            metal_gr_prefill_i8_enabled();
    return metal_dq_store_release_enabled_calc(ram, mode, legacy_955);
}
void set_dq_store_release_for_test(int mode) noexcept {
    dq_store_release_override.store(mode, std::memory_order_release);
}
void dq_store_end_lease() noexcept {
    dq_store().end_lease();
}
void dq_store_reset_capture_pin_for_test() noexcept {
    dq_store().reset_capture_pin_for_test();
}
ScopedSuppressDenseI8::ScopedSuppressDenseI8(bool suppress) noexcept : prev(g_suppress_dense_i8) {
    if (suppress) g_suppress_dense_i8 = true;
}
ScopedSuppressDenseI8::~ScopedSuppressDenseI8() noexcept {
    g_suppress_dense_i8 = prev;
}
bool parse_mm_tile_str(const char* s, int& tm, int& tn, int& tk, int& sg) {
    MmTile t{};
    if (!parse_mm_tile(s, t)) return false;
    tm = t.tm; tn = t.tn; tk = t.tk; sg = t.sg;
    return true;
}
bool dense_i8_x_cache_active() noexcept {
    return dense_i8_active_config().mode != DenseI8Mode::Off && dense_i8_xcache_enabled();
}
uint64_t dense_i8_x_cache_hits() noexcept {
    return dense_i8_x_cache().hits;
}
uint64_t dense_i8_x_cache_misses() noexcept {
    return dense_i8_x_cache().misses;
}
void dense_i8_clear_prequant_for_x(const void* x) noexcept {
    auto& xc = dense_i8_x_cache();
    xc.prequant_pending = false;
    if (x != nullptr && xc.x == x) {
        xc.epoch = 0;
        dense_i8_scratch_gen.fetch_add(1, std::memory_order_release);
    }
}
bool dense_i8_prepare_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                     DenseI8PrequantSlot& out) noexcept {
    out = {};
    try {
        if (!x || g_suppress_dense_i8 || gpu::stream_capturing(static_cast<gpu::Stream>(stream)) ||
            !dense_i8_xcache_enabled()) {
            return false;
        }
        const DenseI8Config cfg = dense_i8_active_config();
        if (cfg.mode != DenseI8Mode::Row || total < kDqRows || nc <= 0 || nc > 131072 || (nc % 64) != 0) {
            return false;
        }
        if (nc < int64_t(cfg.min_k) || (cfg.max_k > 0 && nc > int64_t(cfg.max_k))) {
            return false;
        }
        const size_t u_tot = size_t(total);
        const size_t u_nc = size_t(nc);
        if (u_nc > kDqMax / u_tot) return false;
        const size_t x_i8_raw = u_tot * u_nc;
        if (u_tot > kDqMax / sizeof(float)) return false;
        const size_t xs_raw = u_tot * sizeof(float);
        const size_t x_i8_b = align256(x_i8_raw);
        const size_t xs_b = align256(xs_raw);
        if (x_i8_b > kDqMax || xs_b > kDqMax - x_i8_b) return false;
        const size_t x_part = x_i8_b + xs_b;
        DqStore::Lease lease = dq_store().ensure_leased(x_part, stream);
        if (!lease) return false;
        void* base = lease.ptr;
        const uint64_t gen = dense_i8_scratch_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
        auto& xc = dense_i8_x_cache();
        xc.epoch = 0;
        xc.prequant_pending = false;
        xc.gen = gen;
        out.base = base;
        out.x_i8 = base;
        out.xs = static_cast<uint8_t*>(base) + x_i8_b;
        out.x_part = x_part;
        out.prep_gen = gen;
        out.leased = true;
        lease.store = nullptr;
        lease.ptr = nullptr;
        return true;
    } catch (...) {
        out = {};
        return false;
    }
}
void dense_i8_commit_prequant_row_x(const void* x, int64_t total, int64_t nc, void* stream,
                                    const DenseI8PrequantSlot& slot) noexcept {
    if (!slot.base || !x || slot.x_part == 0) return;
    if (dense_i8_scratch_gen.load(std::memory_order_acquire) != slot.prep_gen) return;
    auto& xc = dense_i8_x_cache();
    xc.gen = slot.prep_gen;
    xc.epoch = g_dense_i8_x_epoch;
    xc.prequant_pending = (g_dense_i8_x_epoch == 0);
    xc.x = x;
    xc.m = total;
    xc.k = nc;
    xc.mode = DenseI8Mode::Row;
    xc.stream = stream;
    xc.base = slot.base;
    xc.x_part = slot.x_part;
}
bool mm_rows(int64_t cols) {
    if(!mm_allowed || cols<=0 || !gpu::metal::optimize()) return false;
    const MmBackend b=mm_backend();
    if(b==MmBackend::Metal4Mpp) return mm_tile.tk>0 && cols%mm_tile.tk==0;
    if(b==MmBackend::Metal3Simdgroup) return (cols%32)==0;
    return false;
}
namespace {
const void* dq_to_half_cached_impl(const void* w, int type, int64_t nr, int64_t nc, void* s, DqStore::Lease* out_lease) {
    if(!w || nr<=0 || nc<=0 || nr>INT32_MAX || nc>INT32_MAX) return nullptr;
    if(type==1) return w;
    const auto pack_fmt=__builtin_expect(poly::metal_planar_pack_registry_active(),0)
                            ? poly::metal_planar_pack_query(w)
                            : poly::PlanarPackFormat::None;
    if(type==14 && pack_fmt==poly::PlanarPackFormat::Q6_K_N8) {
        poly::metal_planar_q6_n8_abort_unsupported("dq_to_half_cached", w);
    }
    if(!mm_rows(nc) || (nc%16)!=0) return nullptr;
    if(uint64_t(nr) > uint64_t(kDqMax/2) / uint64_t(nc)) return nullptr;
    const size_t half_bytes=size_t(nr)*size_t(nc)*2;
    const bool is_planar_q8=(type==8 && pack_fmt==poly::PlanarPackFormat::Q8_0_Legacy);
    const bool is_planar_q8_k8=(type==8 && pack_fmt==poly::PlanarPackFormat::Q8_0_K8);
    if(is_planar_q8_k8 && (nc<256 || (nc%256)!=0)) return nullptr;
    const bool is_any_planar_q8=(is_planar_q8 || is_planar_q8_k8);
    const char* qname=is_any_planar_q8?nullptr:quant_name(type);
    if(!is_any_planar_q8 && (!qname || (nc%block_values(type))!=0)) return nullptr;

    void* cur_dq=nullptr;
    bool dq_hit=false;
    const LayerDqCache::Key key{w,type,nr,nc,0};
    if(__builtin_expect(layer_dq_cache().is_active_for(s),0) && !gpu::stream_capturing(static_cast<gpu::Stream>(s))) {
        cur_dq=layer_dq_cache().lookup_or_alloc(s,key,half_bytes,dq_hit);
    }
    const bool in_layer_cache=cur_dq!=nullptr;
    if(!cur_dq) {
        if(out_lease) {
            *out_lease=dq_store().ensure_leased(half_bytes,s);
            cur_dq=out_lease->ptr;
            if(cur_dq) invalidate_dense_i8_x_cache();
        } else {
            cur_dq=dq_store_ensure(half_bytes,s);
        }
    }
    if(!cur_dq) return nullptr;
    if(!dq_hit) {
        try {
            if(is_planar_q8_k8) {
                poly::planar_q8_k8_dq_to_f16(w,cur_dq,nr,nc,s);
            } else if(is_planar_q8) {
                poly::planar_q8_dq_to_f16(w,cur_dq,nr,nc,s);
            } else {
                MArgs m;m.p[0]=w;m.p[1]=cur_dq;m.row_bytes=quant::row_bytes(type,nc);m.ni=int(nc);m.no=int(nr);
                const uint64_t threads=uint64_t(nr)*uint64_t(nc/16);
                if(__builtin_expect(gpu::metal::prof_level()>0,0))
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,uint64_t(m.row_bytes)*uint64_t(nr)+2ULL*uint64_t(nr)*uint64_t(nc),0});
                const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
                const size_t sizes[2]={size_t(m.row_bytes)*size_t(nr),half_bytes};
                const bool is_m3=(mm_backend()==MmBackend::Metal3Simdgroup);
                const char* dq_lib=is_m3?"poly_mm_m3":"poly_mm";
                const std::string& dq_src=is_m3?mm_m3_source():mm_source();
                const std::string dq_name=std::string(is_m3?"poly_dq_m3_":"poly_dq_")+qname;
                dispatch(dq_lib,dq_src,dq_name.c_str(),m,s,
                         {uint32_t((threads+255)/256),1,1},256,{m.p,2,true,nullptr,modes,sizes});
            }
        } catch (...) {
            if(in_layer_cache) layer_dq_cache().rollback_alloc(s,key,cur_dq);
            throw;
        }
    }
    return cur_dq;
}
}
const void* dq_to_half_cached(const void* w, int type, int64_t nr, int64_t nc, void* s) {
    return dq_to_half_cached_impl(w, type, nr, nc, s, nullptr);
}
const void* dq_to_half_cached_leased(const void* w, int type, int64_t nr, int64_t nc, void* s, DqStoreLease& lease) {
    lease.reset();
    DqStore::Lease internal_lease;
    const void* p = dq_to_half_cached_impl(w, type, nr, nc, s, &internal_lease);
    if (internal_lease) {
        void* lp = internal_lease.ptr;
        internal_lease.store = nullptr;
        internal_lease.ptr = nullptr;
        lease = DqStoreLease{lp, true};
    }
    return p;
}
bool mm_gemm_ready() { return mm_allowed && gpu::metal::optimize() && mm_ready(); }
bool mm_gemm_ex(const void* a,const void* b,float* y,int m,int n,int k,GemmPrec prec,void* s) {
    if(!mm_allowed || m<=0 || n<=0 || k<=0 || !gpu::metal::optimize()) return false;
    const MmBackend backend=mm_backend();
    if(backend==MmBackend::None) return false;
    GArgs g;g.p[0]=a;g.p[1]=b;g.p[2]=y;g.m=m;g.n=n;g.k=k;
    const uint64_t eb=prec==GemmPrec::F32?4ULL:2ULL;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t bytes=eb*(uint64_t(m)*k+uint64_t(k)*n)+4ULL*uint64_t(m)*n;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,bytes,2ULL*uint64_t(m)*n*k});
    }
    const gpu::metal::Access modes[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[3]={size_t(eb)*size_t(m)*size_t(k),size_t(eb)*size_t(k)*size_t(n),4ULL*size_t(m)*size_t(n)};
    if(backend==MmBackend::Metal3Simdgroup) {
        const bool aligned16=(((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b))&15u)==0) && ((k&7)==0);
        g.pad=aligned16?1:0;
        int tm=64,tn=64,sg=4;
        if(n<=32) {
            tm=16;tn=32;sg=1;
        } else if(m<=16 || n<=128) {
            tm=16;tn=64;sg=2;
        } else if(m<=32) {
            tm=32;tn=64;sg=4;
        } else if(n<=512) {
            const uint64_t tgs_64_64=((uint64_t(m)+63ULL)/64ULL)*((uint64_t(n)+63ULL)/64ULL);
            if(tgs_64_64<topo_gemm_min_tgs(hw_topo().gpu_cores)) {
                tm=64;tn=32;sg=4;
            }
        }
        const char* pfx=prec==GemmPrec::F32?"poly_gemm_m3_float_":
                        prec==GemmPrec::F16?"poly_gemm_m3_half_half_":
                        prec==GemmPrec::F16_BF16?"poly_gemm_m3_half_bfloat_":"poly_gemm_m3_bfloat_bfloat_";
        const std::string name=std::string(pfx)+std::to_string(tm)+"_"+std::to_string(tn)+"_"+std::to_string(sg);
        dispatch("poly_mm_m3",mm_m3_source(),name.c_str(),g,s,{uint32_t((n+tn-1)/tn),uint32_t((m+tm-1)/tm),1},
                 uint32_t(sg*32),{g.p,3,true,nullptr,modes,sizes});
        return true;
    }
    if(metal_gemm_splitk_active() && (prec==GemmPrec::F16 || prec==GemmPrec::F16_BF16) &&
       !gpu::stream_capturing(static_cast<gpu::Stream>(s)) &&
       m>=128 && m<=512 && n>128 && k>=2048) {
        int ks=0;
        int sk_tm=64,sk_tn=64,sk_sg=4;
        const size_t out_bytes=4ULL*size_t(m)*size_t(n);
        if(is_apple10()) {
            if(n<=2048 && k>=2*n && uint64_t(m)*uint64_t(k)*2ULL<=(8ULL<<20)) {
                const uint64_t target_tgs=topo_gemm_min_tgs(hw_topo().gpu_cores);
                const uint64_t base_tgs=((uint64_t(m)+63ULL)/64ULL)*((uint64_t(n)+63ULL)/64ULL);
                if(base_tgs<target_tgs) {
                    for(int cand:{2,4,8}) {
                        if((k%(cand*256))!=0) continue;
                        if(size_t(cand)*out_bytes>kSplitKMax) continue;
                        ks=cand;
                        if(base_tgs*uint64_t(cand)>=target_tgs*2ULL) break;
                    }
                    sk_tm=64;sk_tn=64;sk_sg=4;
                }
            }
        } else if(n<=384 && k>=4096 && k>=16*n) {
            if((k%1024)==0 && size_t(4)*out_bytes<=kSplitKMax) {
                ks=4;
            } else if((k%512)==0 && size_t(2)*out_bytes<=kSplitKMax) {
                ks=2;
            }
            sk_tm=64;sk_tn=32;sk_sg=4;
        }
        if(ks>=2) {
            const size_t part_bytes=size_t(ks)*out_bytes;
            if(void* part=splitk_store().ensure(part_bytes)) {
                GArgs sk_g=g;
                sk_g.p[2]=part;
                sk_g.pad=ks;
                const size_t sk_sizes[3]={sizes[0],sizes[1],part_bytes};
                const char* sk_pfx=prec==GemmPrec::F16?"poly_gemm_half_half_sk_":"poly_gemm_half_bfloat_sk_";
                const std::string sk_name=std::string(sk_pfx)+std::to_string(sk_tm)+"_"+std::to_string(sk_tn)+"_"+
                                          std::to_string(sk_sg);
                dispatch("poly_mm",mm_source(),sk_name.c_str(),sk_g,s,
                         {uint32_t((n+sk_tn-1)/sk_tn),uint32_t((m+sk_tm-1)/sk_tm),uint32_t(ks)},
                         uint32_t(sk_sg*32),{sk_g.p,3,true,nullptr,modes,sk_sizes});
                if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Other,part_bytes+uint64_t(out_bytes),0});
                }
                GArgs r{};
                r.p[0]=part;r.p[1]=y;r.p[2]=nullptr;r.m=m;r.n=n;r.k=k;r.pad=ks;
                const gpu::metal::Access r_modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
                const size_t r_sizes[2]={part_bytes,out_bytes};
                const uint32_t r_grid_x=uint32_t((((uint64_t(m)*uint64_t(n)+3ULL)/4ULL)+255ULL)/256ULL);
                dispatch("poly_mm",mm_source(),"poly_gemm_sk_reduce",r,s,{r_grid_x,1,1},256,
                         {r.p,2,true,nullptr,r_modes,r_sizes});
                return true;
            }
        }
    }
    int tm=64,tn=64,sg=4;
    const bool force_auto_tile = gemm_auto_tile_override_mode.load(std::memory_order_relaxed) > 0 &&
                                 gemm_auto_tile_override_force.load(std::memory_order_relaxed);
    if(prec==GemmPrec::F32) {
        tn=n<=32?32:64;
    } else if(n<=32) {
        tm=16;tn=32;sg=1;
    } else if(n<=128) {
        tm=16;tn=64;sg=2;
    } else if(m>=128 && n>=128 && (!use_gemm_64() || force_auto_tile) && metal_gemm_auto_tile_active()) {
        const uint64_t min_tgs=topo_gemm_min_tgs(hw_topo().gpu_cores);
        const uint64_t tgs_128_64=((uint64_t(m)+127ULL)/128ULL)*((uint64_t(n)+63ULL)/64ULL);
        if(tgs_128_64<min_tgs) {
            const uint64_t tgs_64_64=((uint64_t(m)+63ULL)/64ULL)*((uint64_t(n)+63ULL)/64ULL);
            if(metal_prefill_a10_dense_enabled() && tgs_64_64>=min_tgs) {
                tm=64;tn=64;sg=4;
            } else if(n<=512) {
                const uint64_t tgs_64_32=((uint64_t(m)+63ULL)/64ULL)*((uint64_t(n)+31ULL)/32ULL);
                if(is_apple10()) {
                    if(tgs_64_32<min_tgs || m>=1024) {
                        tm=16;tn=64;sg=2;
                    } else {
                        tm=64;tn=32;sg=2;
                    }
                } else if(tgs_64_32>=min_tgs) {
                    tm=64;tn=32;sg=4;
                } else {
                    tm=64;tn=64;sg=4;
                }
            } else {
                tm=64;tn=64;sg=4;
            }
        } else {
            tm=128;tn=64;sg=4;
        }
    } else if(!use_gemm_64() && gemm64_enabled() && coop_k4()) {
        if(n<=512 && m<=1024) {
            tm=64;tn=32;sg=is_apple10()?2:4;
        } else if(m<=1024 || n<=2048) {
            tm=64;tn=64;sg=4;
        } else {
            tm=128;tn=64;sg=4;
        }
    } else if(m>=128 && n>=128 && !use_gemm_64()) {
        tm=128;tn=64;sg=4;
    }
    const char* pfx=prec==GemmPrec::F32?"poly_gemm_float_":
                    prec==GemmPrec::F16?"poly_gemm_half_half_":
                    prec==GemmPrec::F16_BF16?"poly_gemm_half_bfloat_":"poly_gemm_bfloat_bfloat_";
    const std::string name=prec==GemmPrec::F32
        ? std::string(pfx)+"64_"+std::to_string(tn)+"_4"
        : std::string(pfx)+std::to_string(tm)+"_"+std::to_string(tn)+"_"+std::to_string(sg);
    dispatch("poly_mm",mm_source(),name.c_str(),g,s,{uint32_t((n+tn-1)/tn),uint32_t((m+tm-1)/tm),1},uint32_t(sg*32),
             {g.p,3,true,nullptr,modes,sizes});
    return true;
}
bool mm_gemm(const void* a,const void* b,float* y,int m,int n,int k,bool f32,void* s) {
    return mm_gemm_ex(a,b,y,m,n,k,f32?GemmPrec::F32:GemmPrec::F16,s);
}
void to_half(const float* x,void* out_h,int64_t cols,int64_t ld,int64_t rows,void* s) {
    if(rows<=0 || cols<=0) return;
    dense_i8_clear_prequant_for_x(out_h);
    QArgs a;a.p[0]=x;a.p[1]=out_h;a.ni=int(cols);a.rows=int(rows);a.xstride=ld;
    static const auto source=quant_source();
    const uint32_t threads=uint32_t(std::clamp<int64_t>(cols/4,1,256));
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,6ULL*uint64_t(cols)*rows,0});
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t x_b=rows>1?4ULL*((size_t(rows-1)*size_t(ld))+size_t(cols)):4ULL*size_t(cols);
    const size_t sizes[2]={x_b,2ULL*size_t(cols)*size_t(rows)};
    dispatch("poly_quantized",source,"poly_tohalf",a,s,{uint32_t((cols/4+threads-1)/threads),uint32_t(rows),1},threads,
             {a.p,2,true,nullptr,modes,sizes});
}
// M5 Ultra (Apple10) decode fast paths: default ON on apple10, opt-in on older Macs; STRATA_METAL_M5_DECODE=0/1 overrides.
namespace {
std::atomic<int> g_m5_decode_override{-1};
std::atomic<int> g_iq4xs_fast_override{-1};
std::atomic<int> g_q8_decode_v2_override{-1};
std::atomic<int> g_q8_fast_mode_override{-1};
}
void set_m5_decode_for_test(int mode) noexcept {
    g_m5_decode_override.store(mode, std::memory_order_release);
}
bool metal_m5_decode_enabled() {
    const int ov = g_m5_decode_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_M5_DECODE");
    if (env >= 0) return env != 0;
    return is_apple10();
}
// Apple10 lossless MMA + zero-barrier constant-LUT kernels for IQ3_XXS (18) and IQ3_S (21).
bool metal_iq3_mma_enabled() {
    static const int env = parse_optional_bool_env("STRATA_METAL_IQ3_MMA");
    const bool want = (env >= 0) ? (env != 0) : metal_autotune_enabled();
    return want && is_apple10();
}
// Specialized multi-row fast_r* / mma256 / 1r4 decode kernels for IQ4_XS (23):
// default ON on Apple10 > 24 GiB and verified Apple9 M4 (gpu_gen>=16, 8..16 GPU cores, <= 24 GiB RAM)
// when STRATA_METAL_AUTOTUNE is enabled; default OFF on unmeasured Apple9/older and Apple10 <= 24 GiB;
// STRATA_METAL_IQ4XS_FAST=0/1 overrides.
void set_iq4xs_fast_for_test(int mode) noexcept {
    g_iq4xs_fast_override.store(mode, std::memory_order_release);
}
bool metal_iq4xs_fast_enabled() {
    const int ov = g_iq4xs_fast_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_IQ4XS_FAST");
    if (env >= 0) return env != 0;
    const auto& topo = hw_topo();
    const uint64_t ram = topo.host_ram_bytes ? topo.host_ram_bytes : dq_host_ram_bytes();
    if (topo.is_apple10) return ram > (uint64_t(24) << 30);
    return metal_autotune_enabled() && topo.gpu_gen >= 16 &&
           topo.gpu_cores >= 8 && topo.gpu_cores <= 16 &&
           ram > 0 && ram <= (uint64_t(24) << 30);
}
// Apple10 4-warp K-split 256-K lossless MMA for Q8_0 (8 outputs/TG, 128 threads/TG).
bool metal_q8_ks4_enabled() {
    static const int env = parse_optional_bool_env("STRATA_METAL_Q8_KS4");
    const bool want = (env >= 0) ? (env != 0) : metal_autotune_enabled();
    return want && is_apple10() && gpu::metal::optimize();
}
// Q8_0 decode GEMV V2: STRATA_METAL_Q8_DECODE_V2 (0=off, 1=on, unset=autotune && is_apple10())
// and STRATA_METAL_Q8_FAST_MODE (0=fast2, 1=fast4_2 <4,2>, 2=fast4 <4,4>; default 2 when V2 active).
void set_q8_decode_v2_for_test(int mode, int fast_mode) noexcept {
    g_q8_decode_v2_override.store(mode, std::memory_order_release);
    g_q8_fast_mode_override.store(fast_mode, std::memory_order_release);
}
bool metal_q8_decode_v2_enabled() noexcept {
    const int ov = g_q8_decode_v2_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = parse_optional_bool_env("STRATA_METAL_Q8_DECODE_V2");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled() && is_apple10();
}
int metal_q8_fast_mode() noexcept {
    const int ov = g_q8_fast_mode_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov;
    static const int env_mode = [] {
        const char* v = std::getenv("STRATA_METAL_Q8_FAST_MODE");
        if (!v || !*v) return -1;
        const int parsed = std::atoi(v);
        return (parsed == 0 || parsed == 1 || parsed == 2) ? parsed : -1;
    }();
    if (env_mode >= 0) return env_mode;
    return metal_q8_decode_v2_enabled() ? 2 : 0;
}
// GPU expert deduplication table size: 256 on >=16 GPU cores (M1-M5 Pro/Max/Ultra) or Apple10 under autotune
// (supports batch=4..8 MoE grouping with 0 extra memory), 64 on 7-14c Base Macs; explicit STRATA_METAL_DEDUP_256 overrides.
int metal_dedup_max_count() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_DEDUP_256");
    if (env >= 0) return env ? 256 : 64;
    const bool use_256 = metal_autotune_enabled() ? (hw_topo().gpu_cores >= 16 || is_apple10()) : is_apple10();
    return use_256 ? 256 : 64;
}
// Metal k1/k1g/k1_gu_swiglu_q8 control for Q8_0 (8), Q5_K (13), and Q6_K (14) MoE experts:
// - default: "2" (selective) on Apple10, "0" (OFF) on older Macs; explicit STRATA_METAL_Q568_K1=0/1/2 overrides.
// - "0": OFF.
// - "1": force all three including ungrouped k1.
// - "2" / "selective": measured-faster selective mode on M5 Ultra — Q5_K/Q6_K/Q8_0 use fused gu_swiglu_q8,
//   grouped k1g is used for Q5_K/Q8_0 at count>=16 and for Q6_K at count>=32.
int metal_q568_k1_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_METAL_Q568_K1");
        if (!v || !*v) return is_apple10() ? 2 : 0;
        if (std::string_view(v) == "0") return 0;
        if (std::string_view(v) == "2" || std::string_view(v) == "selective") return 2;
        return 1;
    }();
    return mode;
}
uint32_t fast_grid_x(const QArgs& a,uint32_t nr,uint32_t nsg) {
    uint32_t total_sg=0;
    if(a.kind==9) {
        const uint64_t packed[4]={a.stride,a.xstride,a.ystride,a.offset};
        for(int j=0;j<a.count;++j) {
            const uint32_t nj=uint32_t(packed[j/2]>>(32*(j%2)));
            total_sg+=(nj+nr-1u)/nr;
        }
    } else {
        total_sg=(uint32_t(a.no)+nr-1u)/nr;
    }
    return (total_sg+nsg-1u)/nsg;
}
void qrun(const std::string& name,const QArgs& a,void* s,gpu::metal::Grid groups,size_t w_bytes) {
    static const auto source=quant_source();
    const bool mul=name.starts_with("poly_mul_");
    const bool f16=name.starts_with("poly_mul_f16_") || (mul && a.kind==3);
    std::string kernel=(mul && a.kind==3 && !name.starts_with("poly_mul_f16_"))
        ? ("poly_mul_f16_"+name.substr(9)) : name;
    const uint64_t total_outputs=uint64_t(groups.x)*groups.y*groups.z;
    // groups.x: the outputs. Use four per threadgroup above the core-count threshold
    // (overridable via STRATA_METAL_NR4_MIN). Fewer outputs leave the GPU too few threadgroups
    // (a dense 2,304 x 4,096 matrix: 13% slower on the M5 Ultra), so there 1 (poly_mv_bench).  Q5_1 always 1: its
    // 4 were 8% slower on Qwen3.6's experts and no faster on Inkling 2's.
    const uint64_t nr4_thresh=nr4_min();
    const int nr=mul && name!="poly_mul_q5_1" && name!="poly_mul_f16_q5_1" && total_outputs>=nr4_thresh?4:1;
    if(mul && nr==1) kernel+="_1";
    const uint64_t packed[4]={a.stride,a.xstride,a.ystride,a.offset};
    if(mul && a.kind==9) {   // native_mmvq_many: each matrix's outputs in groups of nr
        groups.x=0;
        for(int j=0;j<a.count;++j) groups.x+=(uint32_t(packed[j/2]>>(32*(j%2)))+nr-1)/nr;
    }
    else if(mul) groups.x=(groups.x+nr-1)/nr;
    const bool indirect = mul && !f16 && (a.kind==1 || a.kind==4 || a.kind==5);
    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    size_t nptrs=6;
    if(name.starts_with("poly_quantize")) {
        nptrs=4;
        modes[0]=gpu::metal::Access::R; modes[1]=gpu::metal::Access::W;
        modes[2]=gpu::metal::Access::R; modes[3]=gpu::metal::Access::R;
        const bool has_ids=a.p[2]!=nullptr;
        const size_t row_w=a.kind==2?2ULL*size_t(a.ni):size_t(a.ni);
        const size_t xb=has_ids?0ULL:(a.rows>1?4ULL*((size_t(a.rows-1)*a.xstride)+row_w):4ULL*row_w);
        sizes[0]=xb;
        sizes[1]=size_t(a.ni/32)*36ULL*size_t(a.rows);
        sizes[2]=has_ids?4ULL*size_t(a.rows):0ULL;
        sizes[3]=a.p[3]?(has_ids?0ULL:4ULL*size_t(a.ni)*size_t(a.rows)):0ULL;
    } else if(a.kind==8 || a.kind==9) {
        nptrs=size_t(3*a.count);
        const size_t x_b=size_t(a.ni/32)*36ULL*size_t(a.kind==9?a.rows:1);
        for(int j=0;j<a.count;++j) {
            modes[3*j]=gpu::metal::Access::R; modes[3*j+1]=gpu::metal::Access::R; modes[3*j+2]=gpu::metal::Access::W;
            const size_t no_j=a.kind==8?size_t(a.no):size_t(uint32_t(packed[j/2]>>(32*(j%2))));
            sizes[3*j]=w_bytes && a.kind==8?w_bytes:0;
            sizes[3*j+1]=x_b;
            sizes[3*j+2]=4ULL*no_j*size_t(a.kind==9?a.rows:1);
        }
    } else {
        for(int j=0;j<6;++j) modes[j]=gpu::metal::Access::R;
        modes[2]=gpu::metal::Access::W;
        sizes[0]=w_bytes;
        if(f16 || a.kind==3) {
            sizes[1]=a.rows>1?(size_t(a.rows-1)*size_t(a.xstride)+2ULL*size_t(a.ni)):(a.rows>0?2ULL*size_t(a.ni):0ULL);
            sizes[2]=a.rows>0?4ULL*((size_t(a.rows-1)*size_t(a.ystride))+size_t(a.no)):0ULL;
        } else if(a.kind==0) {
            sizes[1]=size_t(a.ni/32)*36ULL*size_t(a.rows);
            sizes[2]=4ULL*size_t(a.no)*size_t(a.rows);
            if(mul && a.p[3]) {
                sizes[0]=0ULL;
                sizes[3]=4ULL*size_t(a.no);
            }
        } else if(a.kind==1 || a.kind==2 || a.kind==6 || a.kind==7) {
            sizes[2]=(a.kind!=1 && a.p[3])?0ULL:4ULL*((size_t(std::max(a.rows,1)-1)*size_t(a.ystride))+size_t(a.no));
        }
    }
    uint32_t threads = 32;
    if(name=="poly_mul_q8_0" && (a.kind==0 || a.kind==9) && a.rows==1 && groups.y==1 && groups.z==1 &&
       nr==1 && a.ni>=2048 && (a.ni%2048)==0 && total_outputs<2048 && is_apple10() && gpu::metal::optimize()) {
        // On high-core-count Apple10 (64-core M5 Ultra), small/medium Q8_0 matrices (< 2048 outputs, ni >= 2048,
        // e.g. beta_alpha, GR down, sh_gate+sh_up) saturate DRAM bandwidth with 4-SG split-K _k4.
        kernel="poly_mul_q8_0_k4";
        threads=128;
    } else if(metal_m5_decode_enabled() && metal_q8_decode_v2_enabled() && name=="poly_mul_q8_0" && (a.kind==0 || a.kind==9) && a.rows==1 &&
       groups.y==1 && groups.z==1 && total_outputs>=1024ULL && total_outputs<=2048ULL && a.ni>=512 && gpu::metal::optimize()) {
        const int fm_mode = metal_q8_fast_mode();
        if(fm_mode == 2) {
            kernel = "poly_mul_q8_0_fast4";
            groups.x = fast_grid_x(a,4u,4u);
            threads = 128u;
        } else if(fm_mode == 0) {
            kernel = "poly_mul_q8_0_fast2";
            groups.x = fast_grid_x(a,2u,1u);
            threads = 32u;
        } else {
            // 4-SG x 2-row zero-barrier fast4_2 (128..256 TGs, full 64-core waves + 4-SG coalescing).
            kernel = "poly_mul_q8_0_fast4_2";
            groups.x = fast_grid_x(a,2u,4u);
            threads = 128u;
        }
    } else if(metal_m5_decode_enabled() && name=="poly_mul_q8_0" && (a.kind==0 || a.kind==9) && a.rows==1 &&
       groups.y==1 && groups.z==1 && total_outputs>=2048ULL && a.ni>=2048 && gpu::metal::optimize()) {
        // On 64-core Apple10: >= 2048 outputs with ni >= 2048 (e.g. o_proj) -> fast4 (NR=4, NSG=4 -> 128+ TGs, ~830 GB/s).
        kernel = "poly_mul_q8_0_fast4";
        groups.x = fast_grid_x(a,4u,4u);
        threads = 128u;
    } else if(metal_m5_decode_enabled() && (name=="poly_mul_q8_0" || name=="poly_mul_q6_K") && (a.kind==0 || a.kind==9) && a.rows==1 &&
       groups.y==1 && groups.z==1 && total_outputs<=2048ULL && (name=="poly_mul_q8_0" ? a.ni>=512 : a.ni>=1024) && gpu::metal::optimize()) {
        // 1-SG/row (bit-exact with _fast and _fast4 -> preserves native_mmvq_many bit-exact parity) with 1 row/TG
        // to saturate all 64 Apple10 cores on medium projections (wo=2048) with 0 barriers.
        kernel = name + "_fast1";
        groups.x = fast_grid_x(a,1u,1u);
        threads = 32u;
    } else if((name=="poly_mul_q5_K" || name=="poly_mul_q6_K" || name=="poly_mul_q4_K" || name=="poly_mul_q8_0") &&
       (a.kind==0 || a.kind==9) && a.rows==1 && groups.y==1 && groups.z==1 && gpu::metal::optimize()) {
        if(name=="poly_mul_q5_K" && total_outputs>=nr4_thresh && metal_m5_decode_enabled()) {
            kernel = "poly_mul_q5_K_fast4_a10";
            groups.x = fast_grid_x(a,2u,4u);
            threads = 128u;
        } else {
            const uint32_t nr_f = total_outputs>=nr4_thresh ? 4u : 2u;
            const uint32_t nsg_f = (nr_f==4u && name!="poly_mul_q5_K") ? 4u : 2u;
            kernel = name + (nr_f==4u ? "_fast4" : "_fast");
            groups.x = fast_grid_x(a,nr_f,nsg_f);
            threads = nsg_f * 32u;
        }
    }
    const bool fm = poly::metal_fast_math_enabled() &&
                    (kernel.rfind("poly_mul_", 0) == 0 || kernel.rfind("poly_mulr_", 0) == 0 ||
                     kernel.rfind("poly_mulr2_", 0) == 0) &&
                    kernel.find("gu_swiglu") == std::string::npos;
    dispatch("poly_quantized",source,kernel.c_str(),a,s,groups,threads,
             {a.p,nptrs,true,indirect?a.p[0]:nullptr,modes,sizes,true},0,fm);
}
// The types whose dot poly_mulr2 has split (quantized.metal: split_q8_0, split_q6_K and the DeqDot types'): each
// weight piece decoded once for all the rows.  The others take poly_mulr, which decodes it again for each row.
bool mulr2_type(int t) {
    switch(t) {
    case 8: case 14: case 40:                                              // q8_0, q6_K, nvfp4
    case 2: case 3: case 6: case 7: case 39: case 10: case 11: case 12: case 13: // q4_0 q4_1 q5_0 q5_1 mxfp4 q2_K q3_K q4_K q5_K
    case 17: case 18: case 20: case 21: case 23: case 29: return true;     // iq2_xs iq3_xxs iq4_nl iq3_s iq4_xs iq1_m
    default: return false;
    }
}
// 256-K superblock-tiled lossless simdgroup_half8x8 -> simdgroup_float8x8 MMA gate (NSG=4, NT=2, 64 outputs/TG):
// Scaled by physical GPU core count via topo_mma256_nt2_min_no(C) so every Apple Silicon die saturates its cores.
// - Q4_K / Q5_K: rows>=2 on Apple9, rows>=3 on Apple10; Q6_K / IQ4_XS: rows>=3; Q8_0: rows>=4 (smaller rows use fast_r2/r3).
bool use_mma256(int type,int rows,uint32_t total_no,int ni) {
    const bool a10 = is_apple10();
    const uint32_t min_no = topo_mma256_nt2_min_no(hw_topo().gpu_cores);
    if(total_no<min_no || (ni%256)!=0 || rows>8) return false;
    if(type==12 || type==13) return rows>=(a10?3:2);
    if(type==14 || (type==23 && metal_iq4xs_fast_enabled())) return rows>=3;
    if(type==8)  return rows>=4;
    return false;
}
// Apple10 MMA256 tile selector (STRATA_METAL_M5_DECODE=1):
// Returns NT (2 for _mma256 [64 out/TG], 1 for _mma256_32 [32 out/TG], 0 for none).
int mma256_nt(int type,int rows,uint32_t total_no,int ni) {
    if((ni%256)!=0 || rows>8) return 0;
    const bool a10 = is_apple10();
    const int cores = hw_topo().gpu_cores;
    const uint32_t nt2_min = topo_mma256_nt2_min_no(cores);
    const uint32_t nt1_min = topo_mma256_nt1_min_no(cores);
    const bool iq4xs = (type==23 && metal_iq4xs_fast_enabled());
    if(!a10) {
        if(total_no<nt2_min) return 0;
        if(type==12 || type==13) return rows>=2 ? 2 : 0;
        if(type==14 || iq4xs) return rows>=3 ? 2 : 0;
        if(type==8)  return rows>=4 ? 2 : 0;
        return 0;
    }
    if(metal_iq3_mma_enabled() && (type==18 || type==21)) {
        if(total_no>=nt2_min) return rows>=3 ? 2 : (rows>=2 ? 1 : 0);
        if(total_no>=nt1_min) return rows>=3 ? 1 : 0;
        if(total_no>=512u)    return rows>=4 ? 1 : 0;
        return 0;
    }
    if(total_no>=nt2_min) {
        if(type==12 || type==13 || type==14 || iq4xs) return rows>=3 ? 2 : 0;
        if(type==8) return rows>=4 ? 2 : 0;
        return 0;
    }
    if(total_no>=nt1_min) {
        if(type==12 || type==13 || type==14 || iq4xs) return rows>=3 ? 1 : 0;
        if(type==8) return rows>=4 ? 1 : 0;
        return 0;
    }
    if(total_no>=2048u && (type==12 || type==13 || type==14 || iq4xs) && rows>=4) return 1;
    return 0;
}
bool use_fast_mulr2(int type,int rows,uint32_t total_no) {
    if(!(type==13 || type==14 || type==12 || type==8 || (type==23 && metal_iq4xs_fast_enabled())) || rows>8) return false;
    // On high-core-count GPUs (>=32 cores), small matrices underfill with multi-output/TG fast_r* vs 1-out/TG k4r4/1r4.
    const uint32_t min_no = topo_fast_mulr2_min_no(hw_topo().gpu_cores);
    if(min_no>0 && total_no<min_no) return false;
    return true;
}
// native_mmvq() of 2 to 8 rows: uses 256-K lossless MMA for large matrices and specialized low-reg fast SIMD
// kernels (_fast_r2/r3/r4/r8) for small matrices or rows=2..3 where SIMD already saturates DRAM bandwidth.
void mulr_run(int type,const QArgs& a,void* s,size_t w_bytes) {
    static const auto source=quant_source();
    const bool indexed = a.kind==0 && a.p[3]!=nullptr;
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={indexed?0ULL:w_bytes,size_t(a.ni/32)*36ULL*size_t(a.rows),4ULL*size_t(a.no)*size_t(a.rows),
                           indexed?4ULL*size_t(a.no):0ULL,0,0};
    const bool r2=mulr2_type(type);
    const bool m5=metal_m5_decode_enabled();
    const bool fm=poly::metal_fast_math_enabled();
    if(gpu::metal::optimize()) {
        const int nt = (m5 || (metal_iq3_mma_enabled() && (type==18 || type==21)))
                           ? mma256_nt(type,a.rows,uint32_t(a.no),a.ni)
                           : (use_mma256(type,a.rows,uint32_t(a.no),a.ni) ? 2 : 0);
        if(nt) {
            const std::string kname = std::string("poly_mulr2_") + quant_name(type) + (nt==1 ? "_mma256_32" : "_mma256");
            dispatch("poly_quantized",source,kname.c_str(),a,s,{fast_grid_x(a,uint32_t(nt*8),4u),1,1},128u,
                     {a.p,6,true,nullptr,modes,sizes,true},0,fm);
            return;
        }
        if(m5 && type==8 && a.no==2048 && (a.ni%256)==0 && a.rows>=5 && a.rows<=8 && metal_q8_ks4_enabled()) {
            dispatch("poly_quantized",source,"poly_mulr2_q8_0_mma256_ks4",a,s,{fast_grid_x(a,8u,1u),1,1},128u,
                     {a.p,6,true,nullptr,modes,sizes,true},0,fm);
            return;
        }
        if(m5 && type==8 && uint32_t(a.no)<=2048u && a.ni>=1024 && a.rows>=2 && a.rows<=8) {
            const char* kname = a.rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8";
            dispatch("poly_quantized",source,kname,a,s,{uint32_t(a.no),1,1},128u,
                     {a.p,6,true,nullptr,modes,sizes,true},0,fm);
            return;
        }
        if(use_fast_mulr2(type,a.rows,uint32_t(a.no))) {
            const bool r8_4 = m5 && a.rows>4;
            const char* rsuf = a.rows==2 ? "_fast_r2" : (a.rows==3 ? "_fast_r3" : (a.rows==4 ? "_fast_r4" : (r8_4 ? "_fast_r8_4" : "_fast_r8")));
            const uint32_t nr_f = r8_4 ? 1u : ((a.rows==2 && (type==14 || type==8 || type==23)) ? 4u : 2u);
            const uint32_t nsg_f = r8_4 ? 4u : 2u;
            const std::string kname = std::string("poly_mulr2_") + quant_name(type) + rsuf;
            dispatch("poly_quantized",source,kname.c_str(),a,s,{fast_grid_x(a,nr_f,nsg_f),1,1},nsg_f*32u,
                     {a.p,6,true,nullptr,modes,sizes,true},0,fm);
            return;
        }
    }
    if(type==8 && a.rows<=8) {
        const bool k4 = a.ni>=2048 && (a.ni%2048)==0 && a.no<=1024 && gpu::metal::optimize();
        const char* kname = k4 ? (a.rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8")
                               : (a.rows<=4 ? "poly_mulr2_q8_0_1r4" : "poly_mulr2_q8_0_1");
        dispatch("poly_quantized",source,kname,a,s,{uint32_t(a.no),1,1},
                 k4?128u:32u,{a.p,6,true,nullptr,modes,sizes,true},0,fm);
        return;
    }
    if((type==12 || type==13 || type==14 || (type==23 && metal_iq4xs_fast_enabled())) && a.rows<=4) {
        const std::string k=std::string("poly_mulr2_")+quant_name(type)+"_1r4";
        dispatch("poly_quantized",source,k.c_str(),a,s,{uint32_t(a.no),1,1},32,
                 {a.p,6,true,nullptr,modes,sizes,true},0,fm);
        return;
    }
    const int nr=!r2 && type!=7 && a.no>=8192?4:1;
    const std::string kernel=std::string(r2?"poly_mulr2_":"poly_mulr_")+quant_name(type)+(nr==1?"_1":"");
    dispatch("poly_quantized",source,kernel.c_str(),a,s,{uint32_t((a.no+nr-1)/nr),1,1},32,
             {a.p,6,true,nullptr,modes,sizes,true},0,fm);
}
// Apple10 16-row tiles (mulr16): the _mma256 / k4 kernels with a second 8-row B tile, the weights read once for
// rows 9..16 instead of once per 8-row chunk.  Autotune selects mode 1 by default.
// 0 off; 1 takes it where it measured faster; "all" on every shape a kernel exists for (the parity tests'
// and tuning's).  Apple9 and the unoptimized path never take it.  0: off, 1: measured shapes, 2: all.
int mulr16_mode() {
    if(!is_apple10() || !gpu::metal::optimize()) return 0;
    static const int env=[] {
        const char* v=std::getenv("STRATA_METAL_MULR16");
        if(!v || !*v) return -1;
        std::string s(v);
        for(char& ch:s) ch=static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if(s=="0" || s=="off" || s=="false" || s=="no") return 0;
        if(s=="1" || s=="on" || s=="true" || s=="yes") return 1;
        if(s=="all" || s=="2") return 2;
        return 0;
    }();
    if(env>=0) return env;
    return metal_autotune_enabled() ? 1 : 0;
}
// The r16 kernel for a dense 9..16-row product, by the shape thresholds mulr_run() uses at 8 rows; nullptr for none
// (other types, ni % 256 != 0, Q8_0 below the k4 / mma256 shapes).  nt: outputs per SIMD group / 8 (0 for k4r16).
// With 1 only where the matrix is too large for the second 8-row launch to find it in the cache: measured on M5
// Ultra (poly_mv_bench rows16), one 16-row launch was slower than two 8-row ones (0.58x..0.94x) on every Qwen4 dense
// shape up to 2048x12288, and faster at every row count 9..16 from Q8_0 2048x65536 (136 MiB, 1.23x..1.45x) and
// Q6_K 2048x131072 (210 MiB, 1.06x..1.23x; the 2048x248320 LM head 1.07x..1.25x).  Q8_0 2048x32768 (68 MiB) and
// Q6_K 4096x49152 (158 MiB) were still slower at 9 rows; Q4_K and Q5_K were slower or even at 9 rows on every shape
// measured, up to 2048x248320, so they stay off.
struct Mulr16Plan {
    const char* name = nullptr;
    uint32_t nr = 0;
    uint32_t nsg = 0;
    bool needs_same_x = false;
};
Mulr16Plan mulr16_plan(int type,int ni,int no,int mode) {
    if(!mode) return {};
    if(mode==1) {
        if((type!=8 && type!=14) || (ni%256)!=0) return {};
        const uint64_t bytes=uint64_t(quant::row_bytes(type,ni))*uint64_t(no);
        if(!((type==8 && bytes>=(128ULL<<20)) || (type==14 && bytes>=(192ULL<<20)))) return {};
    }
    const int nt=mma256_nt(type,8,uint32_t(no),ni);
    if(nt) {
        const uint32_t nr = uint32_t(nt * 8);
        switch(type) {
        case 8:  return {nt==1 ? "poly_mulr2_q8_0_mma256_32_r16" : "poly_mulr2_q8_0_mma256_r16", nr, 4u, true};
        case 12: return {nt==1 ? "poly_mulr2_q4_K_mma256_32_r16" : "poly_mulr2_q4_K_mma256_r16", nr, 4u, true};
        case 13: return {nt==1 ? "poly_mulr2_q5_K_mma256_32_r16" : "poly_mulr2_q5_K_mma256_r16", nr, 4u, true};
        // Q6_K NT=1 (_32_r16) halves register pressure and measured faster across all shapes (LM head 1.25x vs 1.21x).
        case 14: return {"poly_mulr2_q6_K_mma256_32_r16", 8u, 4u, true};
        case 18: return {nt==1 ? "poly_mulr2_iq3_xxs_mma256_32_r16" : "poly_mulr2_iq3_xxs_mma256_r16", nr, 4u, true};
        case 21: return {nt==1 ? "poly_mulr2_iq3_s_mma256_32_r16" : "poly_mulr2_iq3_s_mma256_r16", nr, 4u, true};
        default: return {};
        }
    }
    // For Q8_0 no==2048, concurrent 2x ks4 (38.5 us) beats single-launch ks4_r16 (60.6 us) in mode==1;
    // mode==2 ("all") still exposes ks4_r16 for parity testing and tuning.
    if(type==8 && (ni%256)==0 && uint32_t(no)==2048u && metal_q8_ks4_enabled()) {
        return {"poly_mulr2_q8_0_mma256_ks4_r16", 8u, 1u, false};
    }
    if(type==8 && uint32_t(no)<=2048u && ni>=1024) return {"poly_mulr2_q8_0_k4r16", 1u, 1u, false};
    return {};
}
// native_mmvq() of 9 to 16 rows on a plain dense matrix; false (nothing dispatched) when no r16 kernel applies.
bool mulr16_run(int type,const QArgs& a,void* s,size_t w_bytes) {
    if(a.kind!=0 || a.p[3]!=nullptr || a.rows<9 || a.rows>16) return false;
    const Mulr16Plan plan=mulr16_plan(type,a.ni,a.no,mulr16_mode());
    if(!plan.name) return false;
    static const auto source=quant_source();
    const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t sizes[6]={w_bytes,size_t(a.ni/32)*36ULL*size_t(a.rows),4ULL*size_t(a.no)*size_t(a.rows),0,0,0};
    const bool fm=poly::metal_fast_math_enabled();
    dispatch("poly_quantized",source,plan.name,a,s,{fast_grid_x(a,plan.nr,plan.nsg),1,1},128u,
             {a.p,6,true,nullptr,modes,sizes,true},0,fm);
    return true;
}
const char* quant_name(int t) {
    switch(t) {
#define Q(id,name) case id:return #name;
    Q(2,q4_0) Q(3,q4_1) Q(6,q5_0) Q(7,q5_1) Q(8,q8_0) Q(10,q2_K) Q(11,q3_K) Q(12,q4_K) Q(13,q5_K)
    Q(14,q6_K) Q(16,iq2_xxs) Q(17,iq2_xs) Q(18,iq3_xxs) Q(19,iq1_s) Q(20,iq4_nl) Q(21,iq3_s)
    Q(22,iq2_s) Q(23,iq4_xs) Q(29,iq1_m) Q(39,mxfp4) Q(40,nvfp4) Q(42,q2_0)
#undef Q
    default:return nullptr;
    }
}
// Metal k1/k1g/k1_gu_swiglu_q8 fast paths for IQ3_S (type 21) and IQ2_XXS (type 16).
// Default ON under STRATA_METAL_AUTOTUNE=1; explicit STRATA_METAL_IQ3S_K1=0/1 overrides.
bool metal_iq3s_k1_enabled() {
    static const int env = parse_optional_bool_env("STRATA_METAL_IQ3S_K1");
    if (env >= 0) return env != 0;
    return metal_autotune_enabled();
}
namespace {
std::atomic<int> g_fused_norm_q8_override{-1};
std::atomic<int> g_dense_gu_swiglu_override{-1};
}
void set_fused_norm_q8_for_test(int mode) noexcept {
    g_fused_norm_q8_override.store(mode, std::memory_order_release);
}
void set_dense_gu_swiglu_for_test(int mode) noexcept {
    g_dense_gu_swiglu_override.store(mode, std::memory_order_release);
}
bool fused_norm_q8_enabled() noexcept {
    const int ov = g_fused_norm_q8_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = parse_optional_bool_env("STRATA_METAL_FUSED_NORM_Q8") != 0;
    return on;
}
bool dense_gu_swiglu_enabled() noexcept {
    const int ov = g_dense_gu_swiglu_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = parse_optional_bool_env("STRATA_METAL_DENSE_GU_SWIGLU") != 0;
    return on;
}
void launch_add_rms_norm_q(float* x, const float* add, const float* w, float* y, void* q,
                           int n, int rows, float eps, int kind, void* s) {
    static const auto source = quant_source();
    NormQ8Args a;
    a.p[0] = x;
    a.p[1] = add;
    a.p[2] = w;
    a.p[3] = y;
    a.p[4] = q;
    a.n = n;
    a.rows = rows;
    a.eps = eps;
    a.kind = kind;
    const size_t x_b = 4ULL * size_t(n) * size_t(rows);
    const size_t q_b = q ? (kind == 0 ? size_t(n / 32) * 36ULL * size_t(rows)
                                      : 2ULL * size_t(n) * size_t(rows))
                         : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = uint64_t(x_b) + (add ? 2ULL * uint64_t(x_b) : 0ULL) +
                               (w ? 4ULL * uint64_t(n) : 0ULL) + (y ? uint64_t(x_b) : 0ULL) +
                               uint64_t(q_b);
        const uint64_t flops = ((add ? 1ULL : 0ULL) + 4ULL + (q && kind == 0 ? 2ULL : 0ULL)) *
                               uint64_t(n) * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, bytes, flops});
    }
    const bool x_eq_y = (x == y);
    const bool x_written = (add != nullptr) || x_eq_y;
    const bool add_written = (add != nullptr) && ((add == x) || (add == y));
    const gpu::metal::Access modes[5] = {
        x_written ? gpu::metal::Access::RW : gpu::metal::Access::R,
        add_written ? gpu::metal::Access::RW : gpu::metal::Access::R,
        gpu::metal::Access::R,
        x_eq_y ? gpu::metal::Access::RW : gpu::metal::Access::W,
        gpu::metal::Access::W
    };
    const size_t sizes[5] = {
        x_b,
        add ? x_b : 0ULL,
        w ? 4ULL * size_t(n) : 0ULL,
        y ? x_b : 0ULL,
        q_b
    };
    const uint32_t threads = std::min<uint32_t>(256u, std::max<uint32_t>(32u, uint32_t(n / 32) * 32u));
    dispatch("poly_quantized", source, "poly_add_rms_norm_q8_1", a, s,
             {uint32_t(rows), 1, 1}, threads, {a.p, 5, true, nullptr, modes, sizes});
}
void axpy_rows(const float* add, float* x, int n, int rows, void* s) {
    const int64_t max_rows = std::max<int64_t>(1, int64_t(std::numeric_limits<int>::max()) / int64_t(n));
    for (int64_t r = 0; r < int64_t(rows); ) {
        const int64_t chunk = std::min<int64_t>(int64_t(rows) - r, max_rows);
        const size_t off = size_t(r) * size_t(n);
        poly::axpy(add + off, 1.0f, x + off, int(chunk * int64_t(n)), true, s);
        r += chunk;
    }
}
void add_rms_norm_half(float* x, const float* add, const float* w, float* y, void* y_half,
                       int n, int rows, float eps, void* s) {
    if (rows <= 0 || n <= 0) return;
    if (!x) throw std::invalid_argument("add_rms_norm_half: null x");
    if (y_half && (n % 4) != 0)
        throw std::invalid_argument("add_rms_norm_half: n must be a multiple of 4 when y_half is non-null");
    if (y_half && !y)
        throw std::invalid_argument("add_rms_norm_half: y must be non-null when y_half is non-null");
    if (gpu::metal::optimize() && fused_norm_q8_enabled() && (n % 32) == 0) {
        if (y_half) dense_i8_clear_prequant_for_x(y_half);
        launch_add_rms_norm_q(x, add, w, y, y_half, n, rows, eps, 1, s);
        return;
    }
    if (add) axpy_rows(add, x, n, rows, s);
    if (y) poly::rms_norm(x, w, y, n, rows, eps, s);
    if (y_half) to_half(y, y_half, n, n, rows, s);
}
bool dense_gu_swiglu_q8_supported(int ggml_type, int ni, int n_ff, int rows) {
    if (ggml_type != 8 && ggml_type != 12 && ggml_type != 13 && ggml_type != 14) return false;
    if (!gpu::metal::optimize() || !dense_gu_swiglu_enabled()) return false;
    return rows >= 1 && rows <= 8 && ni > 0 && (ni % 256) == 0 && n_ff > 0 && (n_ff % 32) == 0;
}
namespace {
bool launch_dense_gu_glu_q8(int ggml_type, const void* w_gate, const void* w_up,
                            const void* x_q8_1, void* q8_out,
                            int rows, int ni, int n_ff, bool gelu, void* s) {
    if (!dense_gu_swiglu_q8_supported(ggml_type, ni, n_ff, rows)) return false;
    if (!w_gate || !w_up || !x_q8_1 || !q8_out) return false;
    if (poly::metal_planar_pack_registry_active() &&
        (poly::metal_planar_pack_query(w_gate) != poly::PlanarPackFormat::None ||
         poly::metal_planar_pack_query(w_up) != poly::PlanarPackFormat::None))
        return false;
    static const auto source = quant_source();
    const size_t w_b = quant::row_bytes(ggml_type, ni) * size_t(n_ff);
    const size_t x_row_b = size_t(ni / 32) * 36ULL;
    const size_t x_b = x_row_b * size_t(rows);
    const size_t q_b = size_t(n_ff / 32) * 36ULL * size_t(rows);
    DenseGuSwigluArgs g;
    g.p[0] = w_gate;
    g.p[1] = w_up;
    g.p[2] = x_q8_1;
    g.p[3] = q8_out;
    g.xstride = x_row_b;
    g.ni = ni;
    g.n_ff = n_ff;
    g.rows = rows;
    g.pad = 0;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 2ULL * uint64_t(w_b) + uint64_t(x_b) + uint64_t(q_b);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, b,
                                    4ULL * uint64_t(rows) * uint64_t(ni) * uint64_t(n_ff)});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t sizes[4] = {w_b, w_b, x_b, q_b};
    const std::string k = std::string(gelu ? "poly_dense_gu_geglu_q8_" : "poly_dense_gu_swiglu_q8_") +
                          quant_name(ggml_type) + (rows == 1 ? "_r1" : "_mma");
    dispatch("poly_quantized", source, k.c_str(), g, s, {uint32_t(n_ff / 32), 1, 1}, 128u,
             {g.p, 4, true, nullptr, modes, sizes});
    return true;
}
}
bool dense_gu_swiglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                        const void* x_q8_1, void* q8_out,
                        int rows, int ni, int n_ff, void* s) {
    return launch_dense_gu_glu_q8(ggml_type, w_gate, w_up, x_q8_1, q8_out, rows, ni, n_ff, false, s);
}
bool dense_gu_geglu_q8(int ggml_type, const void* w_gate, const void* w_up,
                       const void* x_q8_1, void* q8_out,
                       int rows, int ni, int n_ff, void* s) {
    return launch_dense_gu_glu_q8(ggml_type, w_gate, w_up, x_q8_1, q8_out, rows, ni, n_ff, true, s);
}
}
namespace strata::kernels {
using namespace poly::metal_detail;
bool native_mmvq_supported(int t) noexcept { return quant_name(t); }
int native_mmvq_max_rows(int type,int ni,int no) {
    return native_mmvq_supported(type) && ni>0 && no>0 && mulr16_plan(type,ni,no,mulr16_mode()).name ? 16 : 8;
}
bool native_mmvq_ids_supported(int t) { return native_mmvq_supported(t); }
size_t native_q8_1_bytes(int n,int rows) {
    if(n<=0 || n%32 || rows<=0) throw std::invalid_argument("Q8_1 shape");
    return size_t(n/32)*36*rows;
}
size_t native_mmvq_weight_bytes(int t,int ni,int no) {
    if(!native_mmvq_supported(t) || ni<=0 || no<=0 || ni%block_values(t)) throw std::invalid_argument("Metal quantized matrix shape");
    return quant::row_bytes(t,ni)*no;
}
void native_quantize_q8_1(const float* x,void* q,int n,int rows,void* s) {
    native_q8_1_bytes(n,rows);
    QArgs a;a.p[0]=x;a.p[1]=q;a.ni=n;a.rows=rows;a.xstride=n;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,4ULL*uint64_t(n)*rows+native_q8_1_bytes(n,rows),2ULL*uint64_t(n)*rows});
    qrun("poly_quantize",a,s,{uint32_t(n/32),uint32_t(rows),1});
}
void native_swiglu_quantize_q8_1(const float* gate,const float* up,void* q,int n,int rows,void* s) {
    native_q8_1_bytes(n,rows);
    QArgs a;a.p[0]=gate;a.p[1]=q;a.p[3]=up;a.ni=n;a.rows=rows;a.xstride=n;a.kind=1;
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,8ULL*uint64_t(n)*rows+native_q8_1_bytes(n,rows),4ULL*uint64_t(n)*rows});
    qrun("poly_quantize",a,s,{uint32_t(n/32),uint32_t(rows),1});
}
void native_add_rms_norm_q8_1(float* x,const float* add,const float* w,float* y,void* q,int n,int rows,float eps,int,void* s) {
    if(rows<=0 || n<=0) return;
    if(!x) throw std::invalid_argument("native_add_rms_norm_q8_1: null x");
    if(q && (n%32)!=0)
        throw std::invalid_argument("native_add_rms_norm_q8_1: n must be a multiple of 32 when q is non-null");
    const bool use_fused = gpu::metal::optimize() && fused_norm_q8_enabled() && (n%32)==0;
    if(!use_fused && q && !y)
        throw std::invalid_argument("native_add_rms_norm_q8_1 fallback requires y when q is non-null");
    if(use_fused) {
        launch_add_rms_norm_q(x,add,w,y,q,n,rows,eps,0,s);
        return;
    }
    if(add) axpy_rows(add,x,n,rows,s);
    if(y) poly::rms_norm(x,w,y,n,rows,eps,s);
    if(q) native_quantize_q8_1(y,q,n,rows,s);
}
void native_mmvq(int type,const void* w,const void* x,float* y,int ni,int no,int rows,void* s) {
    const size_t w_b=native_mmvq_weight_bytes(type,ni,no);
    if(__builtin_expect(type==8 && poly::metal_planar_q8_registry_active() && poly::metal_planar_q8_is_registered(w),0)) {
        const size_t x_row=native_q8_1_bytes(ni);
        const bool fm=poly::metal_fast_math_enabled();
        for(int at=0; at<rows; at+=8) {
            const int chunk=std::min(8,rows-at);
            poly::planar_q8_mmvq(w,static_cast<const uint8_t*>(x)+size_t(at)*x_row,
                                 y+size_t(at)*size_t(no),ni,no,chunk,s,fm);
        }
        return;
    }
    if(__builtin_expect(type==8 && poly::metal_planar_pack_registry_active() &&
                        poly::metal_planar_pack_query(w)==poly::PlanarPackFormat::Q8_0_K8,0)) {
        poly::planar_q8_k8_mmvq(w,x,y,ni,no,rows,s);
        return;
    }
    if(__builtin_expect(type==14 && poly::metal_planar_pack_registry_active() &&
                        poly::metal_planar_pack_query(w)==poly::PlanarPackFormat::Q6_K_N8,0)) {
        poly::planar_q6_n8_mmvq(w,x,y,ni,no,rows,s,poly::metal_fast_math_enabled());
        return;
    }
    QArgs a;a.p[0]=w;a.p[1]=x;a.p[2]=y;a.ni=ni;a.no=no;a.rows=rows;a.xstride=native_q8_1_bytes(ni);a.ystride=no;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(type,ni))*no+native_q8_1_bytes(ni,rows)+4ULL*uint64_t(no)*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(rows)*ni*no});
    }
    if(rows>=2 && rows<=8 && gpu::metal::optimize()) {   // the weights read once for the rows (poly_mulr, poly_mulr2)
        mulr_run(type,a,s,w_b);
        return;
    }
    if(rows>=9 && rows<=16 && mulr16_run(type,a,s,w_b)) return;   // Apple10: the weights read once for 16 rows
    if(rows==1 && uint64_t(no)>=nr4_min() && k09_active(type)) {
        static const auto source=quant_source();
        const bool l8=(ni%512!=0 && ni%128==0);
        const int tg_out=l8?16:4;
        const std::string kernel=std::string("poly_mul_k0_")+quant_name(type)+(l8?"_4_l8":"_4");
        const gpu::metal::Access modes[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W};
        const size_t sizes[3]={w_b,size_t(ni/32)*36ULL,4ULL*size_t(no)};
        dispatch("poly_quantized",source,kernel.c_str(),a,s,{uint32_t((no+tg_out-1)/tg_out),1,1},32,
                 {a.p,3,true,nullptr,modes,sizes,true},0,poly::metal_fast_math_enabled());
        return;
    }
    qrun(std::string("poly_mul_")+quant_name(type),a,s,{uint32_t(no),uint32_t(rows),1},w_b);
}
bool native_mmvq_slots(int t,const MmvqSlots& a,int count,int ni,int no,void* s) {
    if(!native_mmvq_supported(t) || count<0 || count>8) return false;
    if(!count) return true;
    for(int i=0;i<count;++i) {
        poly::metal_planar_q8_guard("native_mmvq_slots",t,a.w[i]);
        poly::metal_planar_q8_k8_guard("native_mmvq_slots",t,a.w[i]);
    }
    if(__builtin_expect(t==14 && poly::metal_planar_pack_registry_active(),0)) {
        int n_q6_n8=0;
        for(int i=0;i<count;++i) {
            if(poly::metal_planar_pack_query(a.w[i])==poly::PlanarPackFormat::Q6_K_N8) ++n_q6_n8;
        }
        if(n_q6_n8==count) {
            poly::planar_q6_n8_mmvq_slots(a,count,ni,no,s,poly::metal_fast_math_enabled());
            return true;
        }
        if(n_q6_n8>0) {
            for(int i=0;i<count;++i) native_mmvq(t,a.w[i],a.x[i],a.y[i],ni,no,1,s);
            return true;
        }
    }
    if(!gpu::metal::optimize()) {
        for(int i=0;i<count;++i) native_mmvq(t,a.w[i],a.x[i],a.y[i],ni,no,1,s);
        return true;
    }
    const size_t w_b=native_mmvq_weight_bytes(t,ni,no);
    QArgs q; q.ni=ni; q.no=no; q.rows=count; q.count=count; q.ystride=1; q.kind=8;
    for(int i=0;i<count;++i) { q.p[3*i]=a.w[i]; q.p[3*i+1]=a.x[i]; q.p[3*i+2]=a.y[i]; }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(count)*(uint64_t(quant::row_bytes(t,ni))*no+native_q8_1_bytes(ni,1)+4ULL*no);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(count)*ni*no});
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{uint32_t(no),uint32_t(count),1},w_b);
    return true;
}
void native_mmvq_ids_group(const int32_t* ids,int count,void* group_buf,void* s) {
    if(!ids || !group_buf || count<=0 || count>metal_dedup_max_count()) return;
    static const auto source=quant_source();
    QArgs q; q.p[0]=ids; q.p[1]=group_buf; q.rows=count;
    const gpu::metal::Access modes[2]={gpu::metal::Access::R,gpu::metal::Access::W};
    const size_t sizes[2]={4ULL*size_t(count),kMmvqIdsGroupBytes};
    dispatch("poly_quantized",source,"poly_mmvq_ids_group",q,s,{1,1,1},256,{q.p,2,true,nullptr,modes,sizes});
}
bool native_mmvq_ids(int t,const MmvqIds& a,int count,int ni,int no,void* s) {
    return native_mmvq_ids(t,a,count,ni,no,s,count);
}
bool native_mmvq_ids(int t,const MmvqIds& a,int count,int ni,int no,void* s,int picks_per_seq) {
    if(!native_mmvq_supported(t)) return false;
    if(!count) return true;
    poly::metal_planar_q6_n8_guard_table("native_mmvq_ids",t,a.table,a.offset,count,a.ids);
    native_mmvq_weight_bytes(t,ni,no);
    QArgs q;q.p[0]=a.table;q.p[1]=a.x;q.p[2]=a.y;q.p[3]=a.ids;q.ni=ni;q.no=no;q.rows=count;
    q.xstride=a.x_stride;q.ystride=a.y_stride;q.offset=a.offset;q.every=a.x_every;q.kind=1;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*no*uint64_t(count)+native_q8_1_bytes(ni,count)+4ULL*uint64_t(no)*count;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(count)*ni*no});
    }
    const auto& k1=k1_config();
    const bool grouped = a.group_buf && a.group_ready && count>1 && count<=metal_dedup_max_count();
    const bool k1_force = k1.enabled && (k1.lpr!=8 || ni%128==0);
    const bool nvfp4_l8 = (t==40) && !grouped && !k1.disabled && !is_apple10() &&
                          ni%512!=0 && ni%128==0 && ni<=1536;
    const bool iq3s_k1 = (t==16 || t==21) && metal_iq3s_k1_enabled();
    const int q568_mode = metal_q568_k1_mode();
    const bool q568_k1 = (q568_mode==1 && (t==8 || t==13 || t==14)) ||
                         (q568_mode==2 && grouped && ((t==8 || t==13) ? (count>=16) : (t==14 && count>=32)));
    const bool k56_k1_fast = !k1_force && !grouped && metal_m5_decode_enabled() &&
                             (t==13 || t==14) && (ni%256)==0 && (no%4)==0 &&
                             gpu::metal::optimize() && uint64_t(no)*count>=nr4_min();
    if(k56_k1_fast) {
        static const auto source=quant_source();
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),0,0};
        const char* kname = (t==13) ? "poly_mul_q5_K_k1_fast" : "poly_mul_q6_K_k1_fast";
        dispatch("poly_quantized",source,kname,q,s,
                 {uint32_t((uint32_t(no)+7u)/8u),uint32_t(count),1},128u,
                 {q.p,6,true,q.p[0],modes,sizes,true},0,poly::metal_fast_math_enabled());
        return true;
    }
    const bool iq3_k1g_mma = !k1_force && grouped && metal_iq3_mma_enabled() &&
                             (t==18 || t==21) && (ni%256)==0 && gpu::metal::optimize();
    if(iq3_k1g_mma) {
        static const auto source=quant_source();
        q.p[4]=a.group_buf;
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),
                               kernels::kMmvqIdsGroupBytes,0};
        const char* kname = (t==18) ? "poly_mul_iq3_xxs_k1g_mma" : "poly_mul_iq3_s_k1g_mma";
        dispatch("poly_quantized",source,kname,q,s,
                 {uint32_t((uint32_t(no)+31u)/32u),uint32_t(count),1},128u,
                 {q.p,6,true,q.p[0],modes,sizes,true},0,poly::metal_fast_math_enabled());
        return true;
    }
    const bool k56_k1g_mma = !k1_force && grouped && metal_m5_decode_enabled() &&
                             (t==13 || t==14) && (ni%256)==0 && (no%8)==0 &&
                             gpu::metal::optimize() && uint64_t(no)*count>=nr4_min();
    if(k56_k1g_mma) {
        static const auto source=quant_source();
        q.p[4]=a.group_buf;
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),
                               kernels::kMmvqIdsGroupBytes,0};
        const char* kname = (t==13) ? "poly_mul_q5_K_k1g_mma" : "poly_mul_q6_K_k1g_mma";
        dispatch("poly_quantized",source,kname,q,s,
                 {uint32_t((uint32_t(no)+31u)/32u),uint32_t(count),1},128u,
                 {q.p,6,true,q.p[0],modes,sizes,true},0,poly::metal_fast_math_enabled());
        return true;
    }
    if(!k1_force && (t==12 || t==17 || t==18 || t==22 || (t==40 && !nvfp4_l8) || iq3s_k1 || q568_k1) &&
       no%4==0 && gpu::metal::optimize() && uint64_t(no)*count>=nr4_min()) {
        static const auto source=quant_source();
        if(grouped) q.p[4]=a.group_buf;
        const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                           gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
        const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),
                               grouped?kMmvqIdsGroupBytes:0,0};
        const bool iq_type = (t==16 || t==17 || t==18 || t==21 || t==22);
        const bool small_ni_iq = metal_m5_decode_enabled() && iq_type && ni<=512;
        const uint32_t nsg_k1 = (t==40) ? 1u : ((t==12 || t==13 || t==14 || t==8 || small_ni_iq) ? 4u : 8u);
        const uint32_t nr_k1 = (iq_type && !small_ni_iq) ? 8u : 4u;
        const uint32_t out_per_tg = nsg_k1 * nr_k1;
        const char* suf = small_ni_iq ? (grouped ? "_k1gs" : "_k1s") : (grouped ? "_k1g" : "_k1");
        const std::string k=std::string("poly_mul_")+quant_name(t)+suf;
        dispatch("poly_quantized",source,k.c_str(),q,s,
                 {uint32_t((uint32_t(no)+out_per_tg-1u)/out_per_tg),uint32_t(count),1},nsg_k1*32u,
                 {q.p,6,true,q.p[0],modes,sizes,true},0,poly::metal_fast_math_enabled());
        return true;
    }
    if(!k1.disabled && k1_supported(t) && gpu::metal::optimize()) {
        int nr=0,lpr=0;
        if(k1.enabled) {
            if(k1.lpr!=8 || ni%128==0) { nr=k1.nr; lpr=k1.lpr; }
        } else if(!is_apple10() && uint64_t(no)*picks_per_seq>=nr4_min()) {
            nr=4;
            lpr=(ni%512!=0 && ni%128==0 && (ni<=1536 || (t!=20 && t!=40)))?8:32;
        }
        if(nr) {
            static const auto source=quant_source();
            const int tg_out=lpr==8?4*nr:nr;
            const std::string kernel=std::string("poly_mul_k1_")+quant_name(t)+"_"+std::to_string(nr)+(lpr==8?"_l8":"");
            const gpu::metal::Access modes[6]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                               gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R};
            const size_t sizes[6]={0,0,4ULL*((size_t(count-1)*size_t(a.y_stride))+size_t(no)),4ULL*size_t(count),0,0};
            dispatch("poly_quantized",source,kernel.c_str(),q,s,
                     {uint32_t((no+tg_out-1)/tg_out),uint32_t(count),1},32,{q.p,6,true,q.p[0],modes,sizes,true},
                     0,poly::metal_fast_math_enabled());
            return true;
        }
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{uint32_t(no),uint32_t(count),1});return true;
}
// Any type poly_mul has: the matrices' outputs one after another in one launch (kind 9), each output the sum
// native_mmvq() gives it
bool native_mmvq_many_fits(int t,const NativeMmvqMany& m,int ni) {
    if(!native_mmvq_supported(t) || m.count<1 || m.count>8 || ni<=0 || ni%block_values(t)) return false;
    for(int j=0;j<m.count;++j) if(!m.w[j] || !m.x_q8_1[j] || !m.y[j] || m.n_out[j]<=0) return false;
    return true;
}
void native_mmvq_many(int t,const NativeMmvqMany& m,int ni,void* s) {
    if(!native_mmvq_many_fits(t,m,ni)) throw std::invalid_argument("native_mmvq_many: not these matrices");
    if(__builtin_expect(t==8 && poly::metal_planar_q8_registry_active(),0)) {
        int n_planar=0;
        for(int j=0;j<m.count;++j) if(poly::metal_planar_q8_is_registered(m.w[j])) ++n_planar;
        if(n_planar==m.count) {
            poly::planar_q8_mmvq_many(m,ni,1,s,poly::metal_fast_math_enabled());
            return;
        }
        if(n_planar>0) {
            for(int j=0;j<m.count;++j) native_mmvq(t,m.w[j],m.x_q8_1[j],m.y[j],ni,m.n_out[j],1,s);
            return;
        }
    }
    if(__builtin_expect(t==8 && poly::metal_planar_pack_registry_active(),0)) {
        int n_k8=0;
        for(int j=0;j<m.count;++j)
            if(poly::metal_planar_pack_query(m.w[j])==poly::PlanarPackFormat::Q8_0_K8) ++n_k8;
        if(n_k8==m.count) {
            poly::planar_q8_k8_mmvq_many(m,ni,1,s);
            return;
        }
        if(n_k8>0) {
            for(int j=0;j<m.count;++j) native_mmvq(t,m.w[j],m.x_q8_1[j],m.y[j],ni,m.n_out[j],1,s);
            return;
        }
    }
    if(__builtin_expect(t==14 && poly::metal_planar_pack_registry_active(),0)) {
        for(int j=0;j<m.count;++j) poly::metal_planar_q6_n8_guard("native_mmvq_many",t,m.w[j]);
    }
    QArgs q;q.ni=ni;q.rows=1;q.count=m.count;q.kind=9;
    uint64_t packed[4]={};   // n_out[j], 32 bits each, in the four 64-bit fields kind 9 does not otherwise read
    uint32_t total=0;
    for(int j=0;j<m.count;++j) {
        q.p[3*j]=m.w[j];q.p[3*j+1]=m.x_q8_1[j];q.p[3*j+2]=m.y[j];
        packed[j/2]|=uint64_t(uint32_t(m.n_out[j]))<<(32*(j%2));
        total+=uint32_t(m.n_out[j]);
    }
    q.stride=packed[0];q.xstride=packed[1];q.ystride=packed[2];q.offset=packed[3];
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*total+native_q8_1_bytes(ni,m.count)+4ULL*total;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(ni)*total});
    }
    if(uint64_t(total)>=nr4_min() && k09_active(t)) {
        static const auto source=quant_source();
        const bool l8=(ni%512!=0 && ni%128==0);
        const uint32_t tg_out=l8?16u:4u;
        uint32_t gx=0;
        for(int j=0;j<m.count;++j) gx+=(uint32_t(m.n_out[j])+tg_out-1)/tg_out;
        gpu::metal::Access modes[24]{};
        size_t sizes[24]{};
        const size_t x_b=size_t(ni/32)*36ULL;
        for(int j=0;j<m.count;++j) {
            modes[3*j]=gpu::metal::Access::R; modes[3*j+1]=gpu::metal::Access::R; modes[3*j+2]=gpu::metal::Access::W;
            sizes[3*j]=0; sizes[3*j+1]=x_b; sizes[3*j+2]=4ULL*size_t(m.n_out[j]);
        }
        const std::string kernel=std::string("poly_mul_k9_")+quant_name(t)+(l8?"_4_l8":"_4");
        dispatch("poly_quantized",source,kernel.c_str(),q,s,{gx,1,1},32,
                 {q.p,size_t(3*q.count),true,nullptr,modes,sizes,true},0,poly::metal_fast_math_enabled());
        return;
    }
    qrun(std::string("poly_mul_")+quant_name(t),q,s,{total,1,1});
}
bool native_mmvq_many_rows_fits(int t,const NativeMmvqMany& m,int ni,int rows) {
    if(rows==1) return native_mmvq_many_fits(t,m,ni);
    if(!mulr2_type(t) || !gpu::metal::optimize() || !native_mmvq_many_fits(t,m,ni)) return false;
    if(rows>=2 && rows<=8) return true;
    if(rows>=9 && rows<=16 && mulr16_mode()>0) {
        uint64_t total=0;
        bool same_x=true;
        for(int j=0;j<m.count;++j) {
            total+=uint64_t(m.n_out[j]);
            if(m.x_q8_1[j]!=m.x_q8_1[0]) same_x=false;
        }
        if(total>uint64_t(INT32_MAX)) return false;
        const Mulr16Plan plan=mulr16_plan(t,ni,int(total),mulr16_mode());
        return plan.name!=nullptr && (!plan.needs_same_x || same_x);
    }
    return false;
}
void native_mmvq_many_rows(int t,const NativeMmvqMany& m,int ni,int rows,void* s) {
    if(rows==1) { native_mmvq_many(t,m,ni,s); return; }
    if(!native_mmvq_many_rows_fits(t,m,ni,rows)) throw std::invalid_argument("native_mmvq_many_rows: not these matrices");
    if(__builtin_expect(t==8 && poly::metal_planar_q8_registry_active(),0)) {
        int n_planar=0;
        for(int j=0;j<m.count;++j) if(poly::metal_planar_q8_is_registered(m.w[j])) ++n_planar;
        if(n_planar==m.count) {
            const size_t x_row=native_q8_1_bytes(ni);
            for(int at=0; at<rows; at+=8) {
                const int chunk=std::min(8,rows-at);
                NativeMmvqMany mc=m;
                for(int j=0;j<m.count;++j) {
                    mc.x_q8_1[j]=static_cast<const uint8_t*>(m.x_q8_1[j])+size_t(at)*x_row;
                    mc.y[j]=m.y[j]+size_t(at)*size_t(m.n_out[j]);
                }
                poly::planar_q8_mmvq_many(mc,ni,chunk,s,poly::metal_fast_math_enabled());
            }
            return;
        }
        if(n_planar>0) {
            for(int j=0;j<m.count;++j) native_mmvq(t,m.w[j],m.x_q8_1[j],m.y[j],ni,m.n_out[j],rows,s);
            return;
        }
    }
    if(__builtin_expect(t==8 && poly::metal_planar_pack_registry_active(),0)) {
        int n_k8=0;
        for(int j=0;j<m.count;++j)
            if(poly::metal_planar_pack_query(m.w[j])==poly::PlanarPackFormat::Q8_0_K8) ++n_k8;
        if(n_k8==m.count) {
            poly::planar_q8_k8_mmvq_many(m,ni,rows,s);
            return;
        }
        if(n_k8>0) {
            for(int j=0;j<m.count;++j) native_mmvq(t,m.w[j],m.x_q8_1[j],m.y[j],ni,m.n_out[j],rows,s);
            return;
        }
    }
    if(__builtin_expect(t==14 && poly::metal_planar_pack_registry_active(),0)) {
        for(int j=0;j<m.count;++j) poly::metal_planar_q6_n8_guard("native_mmvq_many_rows",t,m.w[j]);
    }
    QArgs q;q.ni=ni;q.rows=rows;q.count=m.count;q.kind=9;
    uint64_t packed[4]={};
    uint32_t total=0;
    for(int j=0;j<m.count;++j) {
        q.p[3*j]=m.w[j];q.p[3*j+1]=m.x_q8_1[j];q.p[3*j+2]=m.y[j];
        packed[j/2]|=uint64_t(uint32_t(m.n_out[j]))<<(32*(j%2));
        total+=uint32_t(m.n_out[j]);
    }
    q.stride=packed[0];q.xstride=packed[1];q.ystride=packed[2];q.offset=packed[3];
    static const auto source=quant_source();
    int nr=1;
    std::string kernel=std::string("poly_mulr2_")+quant_name(t)+"_1";
    uint32_t threads=32;
    uint32_t gx=0;
    bool same_x=true;
    for(int j=0;j<m.count;++j) if(m.x_q8_1[j]!=m.x_q8_1[0]) same_x=false;
    const bool m5 = metal_m5_decode_enabled();
    if(rows>=9 && rows<=16) {
        const Mulr16Plan plan=mulr16_plan(t,ni,int(total),mulr16_mode());
        kernel = plan.name;
        threads = 128u;
        gx = fast_grid_x(q,plan.nr,plan.nsg);
    } else {
        const int mma_nt = (gpu::metal::optimize() && same_x)
            ? ((m5 || (metal_iq3_mma_enabled() && (t==18 || t==21))) ? mma256_nt(t,rows,total,ni) : (use_mma256(t,rows,total,ni) ? 2 : 0))
            : 0;
        if(mma_nt) {
            kernel = std::string("poly_mulr2_") + quant_name(t) + (mma_nt==1 ? "_mma256_32" : "_mma256");
            threads = 128u;
            gx = fast_grid_x(q,uint32_t(mma_nt*8),4u);
        } else if(m5 && same_x && t==8 && total==2048u && (ni%256)==0 && rows>=5 && rows<=8 && metal_q8_ks4_enabled()) {
            kernel = "poly_mulr2_q8_0_mma256_ks4";
            threads = 128u;
            gx = fast_grid_x(q,8u,1u);
        } else if(m5 && gpu::metal::optimize() && t==8 && total<=2048u && ni>=1024 && rows>=2 && rows<=8) {
            kernel = rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8";
            threads = 128u;
            gx = total;
        } else if(gpu::metal::optimize() && use_fast_mulr2(t,rows,total)) {
            const bool r8_4 = m5 && rows>4;
            const char* rsuf = rows==2 ? "_fast_r2" : (rows==3 ? "_fast_r3" : (rows==4 ? "_fast_r4" : (r8_4 ? "_fast_r8_4" : "_fast_r8")));
            const uint32_t nr_f = r8_4 ? 1u : ((rows==2 && (t==14 || t==8 || t==23)) ? 4u : 2u);
            const uint32_t nsg_f = r8_4 ? 4u : 2u;
            kernel = std::string("poly_mulr2_") + quant_name(t) + rsuf;
            threads = nsg_f * 32u;
            gx = fast_grid_x(q,nr_f,nsg_f);
        } else if(t==8 && rows<=8) {
            if(ni>=2048 && (ni%2048)==0 && total<=1024 && gpu::metal::optimize()) {
                kernel = rows<=4 ? "poly_mulr2_q8_0_k4r4" : "poly_mulr2_q8_0_k4r8";
                threads = 128;
            } else if(rows<=4) {
                kernel="poly_mulr2_q8_0_1r4";
            }
            for(int j=0;j<m.count;++j) gx+=(uint32_t(m.n_out[j])+nr-1)/nr;
        } else {
            if((t==12 || t==13 || t==14 || (t==23 && metal_iq4xs_fast_enabled())) && rows<=4) kernel=std::string("poly_mulr2_")+quant_name(t)+"_1r4";
            for(int j=0;j<m.count;++j) gx+=(uint32_t(m.n_out[j])+nr-1)/nr;
        }
    }
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t b=uint64_t(quant::row_bytes(t,ni))*total+native_q8_1_bytes(ni,rows)*uint64_t(m.count)+4ULL*uint64_t(total)*rows;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*uint64_t(rows)*ni*total});
    }
    gpu::metal::Access modes[24]{};
    size_t sizes[24]{};
    const size_t x_b=native_q8_1_bytes(ni,rows);
    for(int j=0;j<m.count;++j) {
        modes[3*j]=gpu::metal::Access::R; modes[3*j+1]=gpu::metal::Access::R; modes[3*j+2]=gpu::metal::Access::W;
        sizes[3*j]=0; sizes[3*j+1]=x_b; sizes[3*j+2]=4ULL*size_t(m.n_out[j])*size_t(rows);
    }
    dispatch("poly_quantized",source,kernel.c_str(),q,s,{gx,1,1},threads,{q.p,size_t(3*q.count),true,nullptr,modes,sizes,true},
             0,poly::metal_fast_math_enabled());
}
}
namespace strata::poly {
using namespace metal_detail;
template <typename R>
concept HasIndirectTable2 = requires(R& r) { r.indirect_table2; };
bool native_mmvq_ids_gu_swiglu_q8_supported(int t) {
    if((t==18 || t==21) && metal_iq3_mma_enabled()) return true;
    if((t==16 || t==21) && metal_iq3s_k1_enabled()) return true;
    if(metal_q568_k1_mode() > 0 && (t==8 || t==13 || t==14)) return true;
    return t==12 || t==17 || t==18 || t==22 || t==40;
}
bool native_mmvq_ids_gu_swiglu_q8(int t,const MmvqIdsGuSwiglu& a,int count,int ni,int n_ff,void* s) {
    if(!native_mmvq_ids_gu_swiglu_q8_supported(t) || count<0 || ni<=0 || n_ff<=0 ||
       (ni%block_values(t))!=0 || (n_ff%32)!=0 || a.x_every<=0 ||
       !a.table || !a.ids || !a.x || !a.q8_out || !gpu::metal::optimize())
        return false;
    if(!count) return true;
    static const auto source=quant_source();
    const bool grouped = a.group_buf && a.group_ready && count>1 && count<=metal_dedup_max_count();
    GuSwigluArgs g;
    g.p[0]=a.table;
    g.p[1]=a.x;
    g.p[2]=a.q8_out;
    g.p[3]=a.ids;
    g.p[4]=grouped?a.group_buf:nullptr;
    g.xstride=a.x_stride;
    g.offset_g=a.gate_offset;
    g.offset_u=a.up_offset;
    g.ni=ni;
    g.n_ff=n_ff;
    g.count=count;
    g.every=a.x_every;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t x_rows=uint64_t((count-1)/a.x_every+1);
        const uint64_t b=2ULL*uint64_t(quant::row_bytes(t,ni))*uint64_t(n_ff)*uint64_t(count)+
                         kernels::native_q8_1_bytes(ni,int(x_rows))+kernels::native_q8_1_bytes(n_ff,count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,4ULL*uint64_t(count)*uint64_t(ni)*uint64_t(n_ff)});
    }
    const gpu::metal::Access modes[5]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R};
    const size_t x_b=size_t((count-1)/a.x_every)*size_t(a.x_stride)+kernels::native_q8_1_bytes(ni,1);
    const size_t sizes[5]={0,x_b,kernels::native_q8_1_bytes(n_ff,count),4ULL*size_t(count),
                           grouped?kernels::kMmvqIdsGroupBytes:0};
    std::string k=std::string("poly_mul_")+quant_name(t)+(grouped?"_k1g_gu_swiglu_q8":"_k1_gu_swiglu_q8");
    uint32_t threads=256u;
    if(metal_iq3_mma_enabled() && (t==18 || t==21) && (ni%256)==0) {
        if(grouped) {
            k = std::string("poly_mul_") + quant_name(t) + "_k1g_gu_swiglu_q8_mma";
            threads = 128u;
        } else {
            k = std::string("poly_mul_") + quant_name(t) + "_k1c_gu_swiglu_q8";
            threads = 256u;
        }
    } else if(metal_m5_decode_enabled()) {
        if(!grouped && (t==12 || t==13) && (ni%256)==0) {
            k += "_fast";
        } else if(grouped && (t==8 || t==12 || t==13 || t==14) && (ni%256)==0) {
            k += "_mma";
            threads = 128u;
        } else if(t==17 || t==22) {
            k = std::string("poly_mul_") + quant_name(t) + (grouped ? "_k1gc_gu_swiglu_q8" : "_k1c_gu_swiglu_q8");
        }
    }
    dispatch("poly_quantized",source,k.c_str(),g,s,{uint32_t(n_ff/32),uint32_t(count),1},threads,
             {g.p,grouped?5u:4u,true,g.p[0],modes,sizes,true});
    return true;
}
bool native_mmvq_ids_gu_situ_q8_supported(int t) { return k1_supported(t); }
bool native_mmvq_ids_gu_situ_q8(int t,const MmvqIdsGuSitu& a,int count,int ni,int n_ff,void* s) {
    if(!k1_supported(t) || count<0 || ni<=0 || n_ff<=0 || (ni%128)!=0 || (ni%block_values(t))!=0 ||
       (n_ff%32)!=0 || a.x_every<=0 || !(a.beta>0.0f) || !a.table_g || !a.ids || !a.x || !a.q8_out)
        return false;
    if(!count) return true;
    static const auto source=quant_source();
    GuSituArgs g;
    g.p[0]=a.table_g;
    g.p[1]=a.x;
    g.p[2]=a.q8_out;
    g.p[3]=a.ids;
    g.p[4]=a.gate_s;
    g.p[5]=a.up_s;
    g.p[6]=a.table_u?a.table_u:a.table_g;
    g.xstride=a.x_stride;
    g.offset_g=a.offset_g;
    g.offset_u=a.offset_u;
    g.ni=ni;
    g.n_ff=n_ff;
    g.count=count;
    g.every=a.x_every;
    g.beta=a.beta;
    g.lb=a.lb;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const uint64_t x_rows=uint64_t((count-1)/a.x_every+1);
        const uint64_t b=2ULL*uint64_t(quant::row_bytes(t,ni))*uint64_t(n_ff)*uint64_t(count)+
                         kernels::native_q8_1_bytes(ni,int(x_rows))+kernels::native_q8_1_bytes(n_ff,count);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,4ULL*uint64_t(count)*uint64_t(ni)*uint64_t(n_ff)});
    }
    const void* ind2=(g.p[6]!=g.p[0])?g.p[6]:nullptr;
    const gpu::metal::Access modes[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                       gpu::metal::Access::R};
    const size_t x_b=size_t((count-1)/a.x_every)*size_t(a.x_stride)+kernels::native_q8_1_bytes(ni,1);
    const size_t sizes[7]={0,x_b,kernels::native_q8_1_bytes(n_ff,count),4ULL*size_t(count),0,0,0};
    const std::string kernel=std::string("poly_mul_k1_gu_situ_q8_")+quant_name(t)+"_l8";
    gpu::metal::Resources res{g.p,ind2?7u:6u,true,g.p[0],modes,sizes,true};
    if (ind2) {
        auto set_ind2 = [](auto& r, const void* t) {
            if constexpr (HasIndirectTable2<std::remove_reference_t<decltype(r)>>) {
                r.indirect_table2 = t;
            } else {
                (void) t;
                r.complete = false; // conservative barrier & full residency until upstream Strata adds indirect_table2
            }
        };
        set_ind2(res, ind2);
    }
    dispatch("poly_quantized",source,kernel.c_str(),g,s,{uint32_t(n_ff/32),uint32_t(count),1},128,res);
    return true;
}
// The products' pipelines (every type, both tiles) made at load: about 3 ms from Metal's cache, 0.3 s the first time
// after an update.  Made on the way in the first request, poly_mul's two kernels a type kept LFM2.5 UD-IQ2_M's first
// prompt at 0.20-0.22 s in 8 of 8 starts, where the engine before them read it in 0.16-0.17 s in about half.
Mmq::Mmq() {
    static const auto source=quant_source();
    std::string error;
    for(int t=0;t<64;++t) if(quant_name(t))
        for(const char* tile:{"","_1"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),(std::string("poly_mul_")+quant_name(t)+tile).c_str(),error);
    for(const char* k:{"poly_mul_q8_0_fast","poly_mul_q8_0_fast2","poly_mul_q8_0_fast4_2","poly_mul_q8_0_fast4",
                       "poly_mulr2_q8_0_fast_r2","poly_mulr2_q8_0_fast_r3","poly_mulr2_q8_0_fast_r4","poly_mulr2_q8_0_fast_r8","poly_mulr2_q8_0_mma256",
                       "poly_mul_q8_0_k4","poly_mulr2_q8_0_k4r4","poly_mulr2_q8_0_k4r8",
                       "poly_mulr2_q8_0_1r4","poly_mulr2_q8_0_1",
                       "poly_mul_q4_K_fast","poly_mul_q4_K_fast4",
                       "poly_mulr2_q4_K_fast_r2","poly_mulr2_q4_K_fast_r3","poly_mulr2_q4_K_fast_r4","poly_mulr2_q4_K_fast_r8","poly_mulr2_q4_K_mma256",
                       "poly_mulr2_q4_K_1r4","poly_mulr2_q4_K_1",
                       "poly_mul_q5_K_fast","poly_mul_q5_K_fast4",
                       "poly_mulr2_q5_K_fast_r2","poly_mulr2_q5_K_fast_r3","poly_mulr2_q5_K_fast_r4","poly_mulr2_q5_K_fast_r8","poly_mulr2_q5_K_mma256",
                       "poly_mulr2_q5_K_1r4","poly_mulr2_q5_K_1","poly_mulr2_q5_K_mma",
                       "poly_mul_q6_K_fast","poly_mul_q6_K_fast4",
                       "poly_mulr2_q6_K_fast_r2","poly_mulr2_q6_K_fast_r3","poly_mulr2_q6_K_fast_r4","poly_mulr2_q6_K_fast_r8","poly_mulr2_q6_K_mma256",
                       "poly_mulr2_q6_K_1r4","poly_mulr2_q6_K_1",
                       "poly_mmvq_ids_group",
                       "poly_mul_nvfp4_k1","poly_mul_q4_K_k1",
                       "poly_mul_iq2_s_k1","poly_mul_iq2_xs_k1","poly_mul_iq3_xxs_k1",
                       "poly_mul_nvfp4_k1g","poly_mul_q4_K_k1g",
                       "poly_mul_iq2_s_k1g","poly_mul_iq2_xs_k1g","poly_mul_iq3_xxs_k1g",
                       "poly_mul_nvfp4_k1_gu_swiglu_q8","poly_mul_q4_K_k1_gu_swiglu_q8",
                       "poly_mul_iq2_s_k1_gu_swiglu_q8","poly_mul_iq2_xs_k1_gu_swiglu_q8","poly_mul_iq3_xxs_k1_gu_swiglu_q8",
                       "poly_mul_nvfp4_k1g_gu_swiglu_q8","poly_mul_q4_K_k1g_gu_swiglu_q8",
                       "poly_mul_iq2_s_k1g_gu_swiglu_q8","poly_mul_iq2_xs_k1g_gu_swiglu_q8","poly_mul_iq3_xxs_k1g_gu_swiglu_q8",
                       "poly_add_rms_norm_q8_1",
                       "poly_dense_gu_swiglu_q8_q4_K_r1","poly_dense_gu_swiglu_q8_q4_K_mma",
                       "poly_dense_gu_swiglu_q8_q5_K_r1","poly_dense_gu_swiglu_q8_q5_K_mma",
                       "poly_dense_gu_swiglu_q8_q6_K_r1","poly_dense_gu_swiglu_q8_q6_K_mma",
                       "poly_dense_gu_swiglu_q8_q8_0_r1","poly_dense_gu_swiglu_q8_q8_0_mma",
                       "poly_dense_gu_geglu_q8_q4_K_r1","poly_dense_gu_geglu_q8_q4_K_mma",
                       "poly_dense_gu_geglu_q8_q5_K_r1","poly_dense_gu_geglu_q8_q5_K_mma",
                       "poly_dense_gu_geglu_q8_q6_K_r1","poly_dense_gu_geglu_q8_q6_K_mma",
                       "poly_dense_gu_geglu_q8_q8_0_r1","poly_dense_gu_geglu_q8_q8_0_mma"})
        strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
    if(metal_iq4xs_fast_enabled()) {
        for(const char* k:{"poly_mulr2_iq4_xs_fast_r2","poly_mulr2_iq4_xs_fast_r3","poly_mulr2_iq4_xs_fast_r4",
                           "poly_mulr2_iq4_xs_fast_r8","poly_mulr2_iq4_xs_mma256","poly_mulr2_iq4_xs_1r4",
                           "poly_mulr2_iq4_xs_1"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
    }
    if(metal_iq3s_k1_enabled()) {
        for(const char* k:{"poly_mul_iq2_xxs_k1","poly_mul_iq3_s_k1",
                           "poly_mul_iq2_xxs_k1g","poly_mul_iq3_s_k1g",
                           "poly_mul_iq2_xxs_k1_gu_swiglu_q8","poly_mul_iq3_s_k1_gu_swiglu_q8",
                           "poly_mul_iq2_xxs_k1g_gu_swiglu_q8","poly_mul_iq3_s_k1g_gu_swiglu_q8"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        if(metal_m5_decode_enabled()) {
            for(const char* k:{"poly_mul_iq2_xxs_k1s","poly_mul_iq3_s_k1s",
                               "poly_mul_iq2_xxs_k1gs","poly_mul_iq3_s_k1gs"})
                strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        }
    }
    if(metal_q568_k1_mode() > 0) {
        for(const char* k:{"poly_mul_q5_K_k1","poly_mul_q6_K_k1","poly_mul_q8_0_k1",
                           "poly_mul_q5_K_k1g","poly_mul_q6_K_k1g","poly_mul_q8_0_k1g",
                           "poly_mul_q5_K_k1_gu_swiglu_q8","poly_mul_q6_K_k1_gu_swiglu_q8","poly_mul_q8_0_k1_gu_swiglu_q8",
                           "poly_mul_q5_K_k1g_gu_swiglu_q8","poly_mul_q6_K_k1g_gu_swiglu_q8","poly_mul_q8_0_k1g_gu_swiglu_q8"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
    }
    if(metal_m5_decode_enabled()) {
        for(const char* k:{"poly_mul_q8_0_fast1","poly_mul_q6_K_fast1","poly_mul_q5_K_fast4_a10",
                           "poly_mul_q5_K_k1_fast","poly_mul_q6_K_k1_fast",
                           "poly_mul_q4_K_k1_gu_swiglu_q8_fast","poly_mul_q5_K_k1_gu_swiglu_q8_fast",
                           "poly_mul_q4_K_k1g_gu_swiglu_q8_mma","poly_mul_q5_K_k1g_gu_swiglu_q8_mma",
                           "poly_mul_q8_0_k1g_gu_swiglu_q8_mma","poly_mul_q6_K_k1g_gu_swiglu_q8_mma",
                           "poly_mul_q5_K_k1g_mma","poly_mul_q6_K_k1g_mma",
                           "poly_mul_iq2_xs_k1c_gu_swiglu_q8","poly_mul_iq2_s_k1c_gu_swiglu_q8",
                           "poly_mulr2_q8_0_mma256_32","poly_mulr2_q4_K_mma256_32",
                           "poly_mulr2_q5_K_mma256_32","poly_mulr2_q6_K_mma256_32",
                           "poly_mulr2_q8_0_fast_r8_4","poly_mulr2_q4_K_fast_r8_4",
                           "poly_mulr2_q5_K_fast_r8_4","poly_mulr2_q6_K_fast_r8_4",
                           "poly_mul_iq2_s_k1s","poly_mul_iq2_xs_k1s","poly_mul_iq3_xxs_k1s",
                           "poly_mul_iq2_s_k1gs","poly_mul_iq2_xs_k1gs","poly_mul_iq3_xxs_k1gs"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        if(metal_iq4xs_fast_enabled()) {
            for(const char* k:{"poly_mulr2_iq4_xs_mma256_32","poly_mulr2_iq4_xs_fast_r8_4"})
                strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        }
    }
    if(metal_iq3_mma_enabled()) {
        for(const char* k:{"poly_mul_iq3_xxs_k1c_gu_swiglu_q8","poly_mul_iq3_s_k1c_gu_swiglu_q8",
                           "poly_mul_iq3_xxs_k1g_gu_swiglu_q8_mma","poly_mul_iq3_s_k1g_gu_swiglu_q8_mma",
                           "poly_mul_iq3_xxs_k1g_mma","poly_mul_iq3_s_k1g_mma",
                           "poly_mulr2_iq3_xxs_mma256","poly_mulr2_iq3_xxs_mma256_32",
                           "poly_mulr2_iq3_s_mma256","poly_mulr2_iq3_s_mma256_32"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
    }
    if(metal_q8_ks4_enabled()) {
        strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),"poly_mulr2_q8_0_mma256_ks4",error);
        if(mulr16_mode() > 0)
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),"poly_mulr2_q8_0_mma256_ks4_r16",error);
    }
    if(mulr16_mode() > 0) {
        for(const char* k:{"poly_mulr2_q8_0_mma256_r16","poly_mulr2_q8_0_mma256_32_r16","poly_mulr2_q8_0_k4r16",
                           "poly_mulr2_q4_K_mma256_r16","poly_mulr2_q4_K_mma256_32_r16",
                           "poly_mulr2_q5_K_mma256_r16","poly_mulr2_q5_K_mma256_32_r16",
                           "poly_mulr2_q6_K_mma256_r16","poly_mulr2_q6_K_mma256_32_r16"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        if(metal_iq3_mma_enabled()) {
            for(const char* k:{"poly_mulr2_iq3_xxs_mma256_r16","poly_mulr2_iq3_xxs_mma256_32_r16",
                               "poly_mulr2_iq3_s_mma256_r16","poly_mulr2_iq3_s_mma256_32_r16"})
                strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),k,error);
        }
    }
    if(!is_apple10() && !k1_config().disabled) {
        for(const char* name:{"q2_0","iq1_s","iq2_s","iq2_xxs","iq2_xs","iq3_s","iq3_xxs",
                              "iq4_nl","iq4_xs","nvfp4","q5_K","q4_K"})
            for(const char* suffix:{"_4","_4_l8"})
                strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),
                                     (std::string("poly_mul_k1_")+name+suffix).c_str(),error);
    }
    if(k09_mode()==K09Mode::On || (k09_mode()==K09Mode::Auto && !is_apple10())) {
        for(const char* name:{"q8_0","q4_K","q5_K","q6_K","q2_0","nvfp4","iq4_nl","iq4_xs","iq3_s","iq2_s"})
            for(const char* pfx:{"poly_mul_k0_","poly_mul_k9_"})
                for(const char* suffix:{"_4","_4_l8"})
                    strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),
                                         (std::string(pfx)+name+suffix).c_str(),error);
    }
    if(!(std::getenv("STRATA_METAL_FUSED_GU_SITU") && std::string_view(std::getenv("STRATA_METAL_FUSED_GU_SITU"))=="0")) {
        for(const char* name:{"q2_0","iq1_s","iq2_s","iq2_xxs","iq2_xs","iq3_s","iq3_xxs",
                              "iq4_nl","iq4_xs","nvfp4","q5_K","q4_K","q6_K","q8_0"})
            strata::poly::metal_detail::pipeline("poly_quantized",source.c_str(),
                                 (std::string("poly_mul_k1_gu_situ_q8_")+name+"_l8").c_str(),error);
    }
    const DenseI8Mode i8_mode = dense_i8_active_config().mode;
    if(i8_mode != DenseI8Mode::Off && mm_gemm_ready() && mm_backend() == MmBackend::Metal4Mpp) {
        if(i8_mode == DenseI8Mode::K256) {
            for(const char* k:{"poly_half_to_i8_k256","poly_gemm_i8_k256_64_64",
                               "poly_gemm_i8_k256_128_32","poly_gemm_i8_k256_32_128"})
                strata::poly::metal_detail::pipeline("poly_mm",mm_source().c_str(),k,error);
        } else {
            for(const char* k:{"poly_half_to_i8_row","poly_gemm_i8_row_64_32_4",
                               "poly_gemm_i8_row_64_64_4","poly_gemm_i8_row_128_64_4"})
                strata::poly::metal_detail::pipeline("poly_mm",mm_source().c_str(),k,error);
            if(metal_prefill_a10_dense_enabled() || dense_i8_splitk_small_n_enabled()) {
                for(const char* k:{"poly_gemm_i8_row_splitk_64_64_4",
                                   "poly_gemm_i8_row_splitk_128_64_4",
                                   "poly_gemm_i8_splitk_reduce"})
                    strata::poly::metal_detail::pipeline("poly_mm",mm_source().c_str(),k,error);
            }
        }
    }
    if(gpu::metal::optimize()) {
        const MmBackend backend = mm_backend();
        if(backend == MmBackend::Metal4Mpp) {
            warm_moe_i8_pipelines();
            warm_moe_mpp_pipelines();
            poly::warm_dense_a10_pipelines();
            if(gemm64_enabled() && coop_k4()) {
                const auto& mmsrc=mm_source();
                for(const char* k:{"poly_gemm_half_half_64_32_4","poly_gemm_half_half_64_64_4","poly_gemm_half_half_128_64_4"})
                    strata::poly::metal_detail::pipeline("poly_mm",mmsrc.c_str(),k,error);
            }
            if(is_apple10()) {
                const auto& mmsrc=mm_source();
                strata::poly::metal_detail::pipeline("poly_mm",mmsrc.c_str(),"poly_gemm_half_half_64_32_2",error);
                prewarm_gdn_mpp();
                prewarm_qsa_mpp();
                prewarm_gr_mpp();
            }
            if(metal_gemm_splitk_active()) {
                const auto& mmsrc=mm_source();
                for(const char* k:{"poly_gemm_half_half_sk_64_64_4","poly_gemm_half_half_sk_64_32_4",
                                   "poly_gemm_half_bfloat_sk_64_64_4","poly_gemm_half_bfloat_sk_64_32_4",
                                   "poly_gemm_sk_reduce"})
                    strata::poly::metal_detail::pipeline("poly_mm",mmsrc.c_str(),k,error);
            }
        } else if(backend == MmBackend::Metal3Simdgroup) {
            const auto& m3src=mm_m3_source();
            for(const char* k:{"poly_gemm_m3_half_half_16_32_1","poly_gemm_m3_half_half_16_64_2",
                               "poly_gemm_m3_half_half_32_64_4","poly_gemm_m3_half_half_64_32_4",
                               "poly_gemm_m3_half_half_64_64_4",
                               "poly_gemm_m3_half_bfloat_16_32_1","poly_gemm_m3_half_bfloat_16_64_2",
                               "poly_gemm_m3_half_bfloat_64_64_4",
                               "poly_gemm_m3_float_64_32_4","poly_gemm_m3_float_64_64_4"})
                strata::poly::metal_detail::pipeline("poly_mm_m3",m3src.c_str(),k,error);
            for(const char* t:{"q4_K","q5_K","q6_K","q8_0","iq3_xxs","iq3_s","iq4_xs","nvfp4"}) {
                strata::poly::metal_detail::pipeline("poly_mm_m3",m3src.c_str(),(std::string("poly_dq_m3_")+t).c_str(),error);
                for(const char* tile:{"_8_64_32_2","_16_64_32_2","_32_64_32_4","_64_64_32_4"})
                    strata::poly::metal_detail::pipeline("poly_mm_m3",m3src.c_str(),(std::string("poly_mm_m3_")+t+tile).c_str(),error);
            }
        }
    }
}
Mmq::~Mmq() = default;
bool Mmq::fits(int t,int64_t rows,int64_t cols) {
    return kernels::native_mmvq_supported(t) && rows>0 && rows<=INT32_MAX && cols>0 && cols<=INT32_MAX && cols%block_values(t)==0;
}
// room for either form of the rows: q8_1, or fp16 on the matrix-unit path (mm_rows())
size_t Mmq::q8_bytes(int64_t rows,int64_t cols) {
    return std::max(kernels::native_q8_1_bytes(int(cols),int(rows)),size_t(rows)*size_t(cols)*2);
}
void Mmq::quantize(const float* x,const int32_t* ids,void* q,int,int64_t cols,int64_t ld,int64_t rows,void* s) {
    dense_i8_clear_prequant_for_x(q);
    QArgs a;a.p[0]=x;a.p[1]=q;a.p[2]=ids;a.ni=int(cols);a.rows=int(rows);a.xstride=ld;
    if(mm_rows(cols)) {
        static const auto source=quant_source();
        const uint32_t threads=uint32_t(std::min<int64_t>(256,cols/4));
        if(__builtin_expect(gpu::metal::prof_level()>0,0))
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,6ULL*uint64_t(cols)*rows,0});
        const gpu::metal::Access modes[3]={gpu::metal::Access::R,gpu::metal::Access::W,gpu::metal::Access::R};
        const size_t x_b=ids?0ULL:(rows>1?4ULL*((size_t(rows-1)*size_t(ld))+size_t(cols)):4ULL*size_t(cols));
        const size_t sizes[3]={x_b,2ULL*size_t(cols)*size_t(rows),ids?4ULL*size_t(rows):0ULL};
        dispatch("poly_quantized",source,"poly_tohalf",a,s,{uint32_t((cols/4+threads-1)/threads),uint32_t(rows),1},threads,
                 {a.p,3,true,nullptr,modes,sizes});
        return;
    }
    if(__builtin_expect(gpu::metal::prof_level()>0,0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,4ULL*uint64_t(cols)*rows+kernels::native_q8_1_bytes(int(cols),int(rows)),2ULL*uint64_t(cols)*rows});
    qrun("poly_quantize",a,s,{uint32_t(cols/32),uint32_t(rows),1});
}
bool Mmq::reads_by_index(int,int64_t cols) {
    static const bool on = std::getenv("STRATA_METAL_MM_INDEXED") && std::string(std::getenv("STRATA_METAL_MM_INDEXED")) == "1";
    const int align = (mm_backend() == MmBackend::Metal3Simdgroup) ? 32 : 64;
    return on && mm_rows(cols) && cols % align == 0;
}
bool Mmq::int8(int,int64_t) { return false; }   // rows in q8_1 or fp16 here, never gemm_iq_i8_quantize's
bool Mmq::nvfp4(int,int64_t) { return false; }
bool Mmq::nvfp4_fast() { return false; }
namespace {
bool is_apple9_iq_sg2_type(int type) {
    return type == 16 || type == 17 || type == 18 || type == 19 ||
           type == 21 || type == 22 || type == 23 || type == 29;
}
void mm_mul_launch(const void* w,const int64_t* at,int type,int64_t nr,int64_t nc,size_t stride,int n,const void* x,
                   const int32_t* bounds,const int32_t* ids,int64_t total,int64_t max_rows,float* y,int64_t ld,void* s,
                   const int32_t* from) {
    MArgs m;m.p[0]=w;m.p[1]=x;m.p[2]=y;m.p[3]=ids;m.p[4]=bounds;m.p[5]=from;m.p[6]=at;
    m.stride=stride;m.row_bytes=quant::row_bytes(type,nc);m.ld=uint64_t(ld);m.ni=int(nc);m.no=int(nr);m.total=int(total);
    const int64_t rows=bounds?max_rows:total;
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const auto st=moe_prof_stats(bounds,n,total,max_rows,from!=nullptr,s);
        const uint64_t b=uint64_t(m.row_bytes)*nr*st.act_exp+2ULL*st.act_rows*nc+4ULL*st.act_rows*nr;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill,b,2ULL*st.act_rows*nr*nc});
    }
    const gpu::metal::Access modes[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::W,
                                       gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                       gpu::metal::Access::R};
    const size_t x_b=from?0ULL:2ULL*size_t(total)*size_t(nc);
    const size_t y_b=(from || ids)?0ULL:(4ULL*((size_t(total-1)*size_t(ld))+size_t(nr)));
    const size_t sizes[7]={(bounds || at)?0ULL:size_t(m.row_bytes)*size_t(nr),x_b,y_b,
                           ids?(from?0ULL:4ULL*size_t(total)):0ULL,bounds?4ULL*size_t(n+1):0ULL,0ULL,
                           at?size_t(n)*sizeof(int64_t):0ULL};
    if(mm_backend()==MmBackend::Metal3Simdgroup) {
        MmTile t{64,64,32,4};
        if(rows<=8) {
            t=MmTile{8,64,32,2};
        } else if(rows<=16) {
            t=(!from && nr<=32)?MmTile{16,32,32,2}:MmTile{16,64,32,2};
        } else if(rows<=32) {
            t=MmTile{32,64,32,4};
        } else {
            t=MmTile{64,64,32,4};
        }
        if(mm_tile_forced && mm_tile.tk==32) {
            const bool valid_m3=
                (mm_tile.tm==8 && mm_tile.tn==64 && mm_tile.sg==2) ||
                (mm_tile.tm==16 && mm_tile.tn==64 && mm_tile.sg==2) ||
                (mm_tile.tm==32 && mm_tile.tn==64 && mm_tile.sg==4) ||
                (mm_tile.tm==64 && mm_tile.tn==64 && mm_tile.sg==4) ||
                (!from && mm_tile.tm==16 && mm_tile.tn==32 && mm_tile.sg==2);
            if(valid_m3) t=mm_tile;
        }
        const std::string name=std::string(from?"poly_mm_m3_idx_":"poly_mm_m3_")+quant_name(type)+"_"+
                               std::to_string(t.tm)+"_"+std::to_string(t.tn)+"_"+
                               std::to_string(t.tk)+"_"+std::to_string(t.sg);
        const void* indirect_tbl=(w==nullptr && at!=nullptr)?static_cast<const void*>(at):nullptr;
        dispatch("poly_mm_m3",mm_m3_source(),name.c_str(),m,s,
                 {uint32_t((nr+t.tn-1)/t.tn),uint32_t((rows+t.tm-1)/t.tm),uint32_t(bounds?n:1)},uint32_t(32*t.sg),
                 {m.p,7,true,indirect_tbl,modes,sizes,true});
        return;
    }
    // Before Apple10, use two SIMD groups for IQ tiles, including indexed expert rows.
    // Only the non-indexed path has the smaller 16x32 weight tile.
    MmTile t=mm_tile;
    if(from) {
        // (64,64,64,4), (32,64,64,4), (32,64,64,2), and (16,64,64,2) are instantiated for poly_mm_idx.
        if(!is_apple10() && is_apple9_iq_sg2_type(type))
            t=rows<=16?MmTile{16,64,64,2}:MmTile{32,64,64,2};
        else
            t=MmTile{rows<=16?16:rows<=32?32:64,64,64,rows<=16?2:4};
        if(mm_tile_forced && mm_tile.tn==64 && mm_tile.tk==64 &&
           ((mm_tile.tm==16 && mm_tile.sg==2) || (mm_tile.tm==32 && (mm_tile.sg==2 || mm_tile.sg==4)) ||
            (mm_tile.tm==64 && mm_tile.sg==4)))
            t=mm_tile;
    } else if(!mm_tile_forced) {
        const bool default_tile=!env_mm_tile().set && (t.tm==64 && t.tn==64 && t.tk==64 && t.sg==4);
        if(rows<=16) {
            const auto& e16=env_mm_tile_16();
            if(e16.set && nc%e16.tile.tk==0) t=e16.tile;
            else if(default_tile && nc%64==0)
                t=metal_mm_16x32_enabled()?MmTile{16,32,64,2}:MmTile{16,64,64,2};
        } else if(rows<=32) {
            const auto& e32=env_mm_tile_32();
            if(e32.set && nc%e32.tile.tk==0) t=e32.tile;
            else if(default_tile) {
                t=(!is_apple10() && is_apple9_iq_sg2_type(type))?MmTile{32,64,64,2}:MmTile{32,64,64,4};
            }
        } else if(default_tile && bounds!=nullptr && !is_apple10() && is_apple9_iq_sg2_type(type)) {
            t=MmTile{32,64,64,2};
        } else if(rows>64 && is_apple10() && mm_128_supported(type) &&
                  t.tm==64 && t.tn==64 && t.tk==64 && t.sg==4 && nc%64==0) {
            t.tm=128;
        }
    }
    // Only the three MM_TRY types have a 128-row shader, even with an explicit tile override.
    if(t.tm==128 && !mm_128_supported(type)) t.tm=64;
    const std::string name=std::string(from?"poly_mm_idx_":"poly_mm_")+quant_name(type)+"_"+std::to_string(t.tm)+"_"+std::to_string(t.tn)+"_"+
                           std::to_string(t.tk)+"_"+std::to_string(t.sg);
    dispatch("poly_mm",mm_source(),name.c_str(),m,s,
             {uint32_t((nr+t.tn-1)/t.tn),uint32_t((rows+t.tm-1)/t.tm),uint32_t(bounds?n:1)},uint32_t(32*t.sg),
             {m.p,7,true,(w==nullptr && at!=nullptr)?static_cast<const void*>(at):nullptr,modes,sizes,true});
}
bool try_dense_i8_mul(const DenseI8Config& cfg, const void* w, int type, int64_t nr, int64_t nc,
                      const void* x, int64_t total, float* y, void* s, bool is_q8_k8 = false) {
    if (g_suppress_dense_i8) return false;
    if (cfg.mode == DenseI8Mode::Off || total < kDqRows || nr <= 0 || nc <= 0) return false;
    if (nr < int64_t(cfg.min_n) || nc < int64_t(cfg.min_k)) return false;
    if (cfg.max_k > 0 && nc > int64_t(cfg.max_k)) return false;
    if (is_q8_k8 && (type != 8 || (nc % 256) != 0 || (reinterpret_cast<uintptr_t>(w) & 15ULL) != 0ULL)) return false;
    const bool is_k256 = (cfg.mode == DenseI8Mode::K256);
    if (!is_k256 && nc > 131072) return false;  // 133144 * 127 * 127 > INT32_MAX
    if (is_k256 ? (nc % 256) != 0 : (nc % 64) != 0) return false;
    const char* qname = is_q8_k8 ? "q8_0_k8" : quant_name(type);
    if (!qname) return false;

    const size_t n_scales = is_k256 ? size_t(nc / 256) : size_t(1);
    const size_t u_nr = size_t(nr), u_nc = size_t(nc), u_tot = size_t(total);
    auto mul_le_max = [](size_t a, size_t b, size_t& out) -> bool {
        if (a > 0 && b > kDqMax / a) return false;
        out = a * b;
        return out <= kDqMax;
    };
    size_t w_i8_raw = 0, ws_raw = 0, x_i8_raw = 0, xs_raw = 0;
    size_t nr_sc = 0, tot_sc = 0;
    if (!mul_le_max(u_nr, u_nc, w_i8_raw)) return false;
    if (!mul_le_max(u_nr, n_scales, nr_sc) || !mul_le_max(nr_sc, sizeof(float), ws_raw)) return false;
    if (!mul_le_max(u_tot, u_nc, x_i8_raw)) return false;
    if (!mul_le_max(u_tot, n_scales, tot_sc) || !mul_le_max(tot_sc, sizeof(float), xs_raw)) return false;
    const size_t x_i8_b = align256(x_i8_raw);
    const size_t xs_b = align256(xs_raw);
    const size_t w_i8_b = align256(w_i8_raw);
    const size_t ws_b = align256(ws_raw);
    if (x_i8_b > kDqMax || xs_b > kDqMax - x_i8_b) return false;
    const size_t x_part = x_i8_b + xs_b;
    if (w_i8_b > kDqMax || ws_b > kDqMax - w_i8_b) return false;
    const size_t w_part = w_i8_b + ws_b;

    int gemm_tm = 64, gemm_tn = 64, gemm_sk = 1;
    const char* gemm_kname = nullptr;
    if (is_k256) {
        if (nr <= 512) {
            gemm_tm = 128; gemm_tn = 32;
            gemm_kname = "poly_gemm_i8_k256_128_32";
        } else if (total >= 256 && nr <= 2048) {
            gemm_tm = 32; gemm_tn = 128;
            gemm_kname = "poly_gemm_i8_k256_32_128";
        } else {
            gemm_tm = 64; gemm_tn = 64;
            gemm_kname = "poly_gemm_i8_k256_64_64";
        }
    } else {
        const auto tile_ov = static_cast<DenseI8RowTile>(dense_i8_row_tile_override.load(std::memory_order_relaxed));
        const bool can_splitk = (nc >= 512 && (nc % 256) == 0);
        if (tile_ov == DenseI8RowTile::T64x32) {
            gemm_tm = 64; gemm_tn = 32; gemm_kname = "poly_gemm_i8_row_64_32_4";
        } else if (tile_ov == DenseI8RowTile::T64x64) {
            gemm_tm = 64; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_64_64_4";
        } else if (tile_ov == DenseI8RowTile::T128x64) {
            gemm_tm = 128; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_128_64_4";
        } else if (tile_ov == DenseI8RowTile::SplitK2_64x64 && can_splitk) {
            gemm_tm = 64; gemm_tn = 64; gemm_sk = 2; gemm_kname = "poly_gemm_i8_row_splitk_64_64_4";
        } else if (tile_ov == DenseI8RowTile::SplitK2_128x64 && can_splitk) {
            gemm_tm = 128; gemm_tn = 64; gemm_sk = 2; gemm_kname = "poly_gemm_i8_row_splitk_128_64_4";
        } else if (metal_prefill_a10_dense_enabled()) {
            const uint64_t gpu_cores = uint64_t(std::max(hw_topo().gpu_cores, 1));
            const uint64_t min_tgs = topo_gemm_min_tgs(hw_topo().gpu_cores);
            const uint64_t tgs_128_64 = ((uint64_t(u_tot) + 127ULL) / 128ULL) * ((uint64_t(u_nr) + 63ULL) / 64ULL);
            const uint64_t tgs_64_64 = ((uint64_t(u_tot) + 63ULL) / 64ULL) * ((uint64_t(u_nr) + 63ULL) / 64ULL);
            const bool splitk_small_n =
                dense_i8_splitk_small_n_enabled() &&
                total >= 256 && nr <= 512 && nc >= 4096 && can_splitk &&
                (tgs_128_64 * 2ULL) >= min_tgs &&
                (tgs_128_64 < min_tgs || (tgs_128_64 < min_tgs * 2ULL && (tgs_128_64 % gpu_cores) != 0ULL));
            if (splitk_small_n) {
                gemm_tm = 128; gemm_tn = 64; gemm_sk = 2; gemm_kname = "poly_gemm_i8_row_splitk_128_64_4";
            } else if (total >= 256 && tgs_128_64 >= min_tgs) {
                gemm_tm = 128; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_128_64_4";
            } else if (tgs_64_64 >= min_tgs) {
                gemm_tm = 64; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_64_64_4";
            } else if (nr <= 512 && nc >= 2048 && (nc % 256) == 0 && (tgs_64_64 * 2ULL) >= min_tgs) {
                gemm_tm = 64; gemm_tn = 64; gemm_sk = 2; gemm_kname = "poly_gemm_i8_row_splitk_64_64_4";
            } else if (nr <= 512) {
                gemm_tm = 64; gemm_tn = 32; gemm_kname = "poly_gemm_i8_row_64_32_4";
            } else {
                gemm_tm = 64; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_64_64_4";
            }
        } else {
            if (nr <= 512) {
                gemm_tm = 64; gemm_tn = 32;
                gemm_kname = "poly_gemm_i8_row_64_32_4";
            } else if (nr <= 1024 || total < 256) {
                gemm_tm = 64; gemm_tn = 64;
                gemm_kname = "poly_gemm_i8_row_64_64_4";
            } else {
                gemm_tm = 128; gemm_tn = 64;
                gemm_kname = "poly_gemm_i8_row_128_64_4";
            }
        }
    }

    size_t part_raw = 0, part_b = 0;
    auto disable_splitk = [&]() {
        gemm_sk = 1;
        part_raw = 0;
        part_b = 0;
        const uint64_t min_tgs = topo_gemm_min_tgs(hw_topo().gpu_cores);
        const uint64_t tgs_128_64 = ((uint64_t(u_tot) + 127ULL) / 128ULL) * ((uint64_t(u_nr) + 63ULL) / 64ULL);
        if (metal_prefill_a10_dense_enabled() && total >= 256 && tgs_128_64 >= min_tgs) {
            gemm_tm = 128; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_128_64_4";
        } else if (nr <= 512) {
            gemm_tm = 64; gemm_tn = 32; gemm_kname = "poly_gemm_i8_row_64_32_4";
        } else {
            gemm_tm = 64; gemm_tn = 64; gemm_kname = "poly_gemm_i8_row_64_64_4";
        }
    };
    if (gemm_sk > 1) {
        size_t mn_elems = 0, sk_mn = 0;
        if (!mul_le_max(u_tot, u_nr, mn_elems) ||
            !mul_le_max(mn_elems, size_t(gemm_sk), sk_mn) ||
            !mul_le_max(sk_mn, sizeof(int32_t), part_raw)) {
            disable_splitk();
        } else {
            part_b = align256(part_raw);
            if (part_b > kDqMax) disable_splitk();
        }
    }

    const bool use_w_cache = dq_cache_i8_enabled() && layer_dq_cache().is_active_for(s) &&
                             !gpu::stream_capturing(static_cast<gpu::Stream>(s));
    bool w_hit = false;
    const LayerDqCache::Key w_key{w, type, nr, nc, is_k256 ? 2 : 1};
    void* w_buf = use_w_cache ? layer_dq_cache().lookup_or_alloc(s, w_key, w_part, w_hit) : nullptr;

    DqStore::Lease dq_lease;
    void* base = nullptr;
    void* x_i8 = nullptr;
    void* xs   = nullptr;
    void* w_i8 = nullptr;
    void* ws   = nullptr;
    void* part_buf = nullptr;
    if (w_buf != nullptr) {
        // Case A: W_i8 + Ws live in LayerDqCache arena; allocate ONLY X_i8 + Xs (+ optional Split-K partials) in dq_store().
        if (gemm_sk > 1 && part_b > kDqMax - x_part) disable_splitk();
        dq_lease = dq_store().ensure_leased(x_part + part_b, s);
        base = dq_lease.ptr;
        if (!base) {
            if (!w_hit) layer_dq_cache().rollback_alloc(s, w_key, w_buf);
            return false;
        }
        uint8_t* p_base = static_cast<uint8_t*>(base);
        x_i8 = p_base;
        xs   = p_base + x_i8_b;
        w_i8 = w_buf;
        ws   = static_cast<uint8_t*>(w_buf) + w_i8_b;
        part_buf = (gemm_sk > 1) ? (p_base + x_part) : nullptr;
    } else {
        // Case B: DqCache inactive, capturing, or arena full -> fall back to dq_store().
        if (w_part > kDqMax - x_part) return false;
        if (gemm_sk > 1 && part_b > kDqMax - (x_part + w_part)) disable_splitk();
        dq_lease = dq_store().ensure_leased(x_part + w_part + part_b, s);
        base = dq_lease.ptr;
        if (!base) return false;
        uint8_t* p_base = static_cast<uint8_t*>(base);
        x_i8 = p_base;
        xs   = p_base + x_i8_b;
        w_i8 = p_base + x_part;
        ws   = p_base + x_part + w_i8_b;
        part_buf = (gemm_sk > 1) ? (p_base + x_part + w_part) : nullptr;
        w_hit = false;
    }

    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(s));
    const uint64_t cur_epoch = (g_dense_i8_x_epoch && !capturing) ? g_dense_i8_x_epoch : 0;
    auto& xc = dense_i8_x_cache();
    const bool xcache_on = cur_epoch != 0 && dense_i8_xcache_enabled();
    const bool match_key = (x == xc.x && total == xc.m && nc == xc.k && cfg.mode == xc.mode &&
                            s == xc.stream && base == xc.base && x_part == xc.x_part &&
                            xc.gen == dense_i8_scratch_gen.load(std::memory_order_acquire));
    const bool epoch_hit = xcache_on && cur_epoch == xc.epoch && match_key;
    const bool pending_hit = !capturing && dense_i8_xcache_enabled() && xc.prequant_pending && match_key;
    const bool x_hit = epoch_hit || pending_hit;
    if (x_hit) {
        ++xc.hits;
        if (pending_hit) {
            xc.prequant_pending = false;
            xc.epoch = cur_epoch;
        }
    } else {
        ++xc.misses;
        xc.epoch = 0;
        xc.prequant_pending = false;
        xc.gen = dense_i8_scratch_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    const uint64_t row_bytes = quant::row_bytes(type, nc);

    // 1. Dequantize W -> W_i8 + Ws (skipped on LayerDqCache HIT; Case B writes strictly at offset >= x_part)
    if (!w_hit) {
        DqI8Args da;
        da.p[0] = w;
        da.p[1] = w_i8;
        da.p[2] = ws;
        da.row_bytes = row_bytes;
        da.ni = int(nc);
        da.no = int(nr);
        const std::string kname = std::string(is_k256 ? "poly_dq_i8_k256_" : "poly_dq_i8_row_") + qname;
        const uint32_t gx = is_k256
            ? uint32_t((uint64_t(u_nr) * uint64_t(n_scales) + 15ULL) / 16ULL)
            : uint32_t(u_nr);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = row_bytes * uint64_t(u_nr) + uint64_t(w_i8_raw) + uint64_t(ws_raw);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 0});
        }
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[3] = {size_t(row_bytes) * u_nr, w_i8_raw, ws_raw};
        const uint32_t dq_tg = (dense_i8_splitk_small_n_enabled() && !is_k256 && nc <= 2048) ? 128u : 256u;
        try {
            dispatch("poly_mm", mm_source(), kname.c_str(), da, s, {gx, 1, 1}, dq_tg,
                     {da.p, 3, true, nullptr, modes, sizes});
        } catch (...) {
            if (w_buf) layer_dq_cache().rollback_alloc(s, w_key, w_buf);
            throw;
        }
    }

    // 2. Quantize X (fp16) -> X_i8 + Xs (skipped on alias-safe epoch cache HIT)
    if (!x_hit) {
        HalfToI8Args ha;
        ha.p[0] = x;
        ha.p[1] = x_i8;
        ha.p[2] = xs;
        ha.rows = int(total);
        ha.cols = int(nc);
        const char* kname = is_k256 ? "poly_half_to_i8_k256" : "poly_half_to_i8_row";
        const uint32_t gx = is_k256
            ? uint32_t((uint64_t(u_tot) * uint64_t(n_scales) + 15ULL) / 16ULL)
            : uint32_t(u_tot);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = 2ULL * uint64_t(u_tot) * uint64_t(u_nc) + uint64_t(x_i8_raw) + uint64_t(xs_raw);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, bytes, 0});
        }
        const gpu::metal::Access modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
        };
        const size_t sizes[3] = {2ULL * u_tot * u_nc, x_i8_raw, xs_raw};
        const uint32_t h2i_tg = (dense_i8_splitk_small_n_enabled() && !is_k256 && nc <= 2048) ? 128u : 256u;
        dispatch("poly_mm", mm_source(), kname, ha, s, {gx, 1, 1}, h2i_tg,
                 {ha.p, 3, true, nullptr, modes, sizes});
        if (xcache_on) {
            xc.epoch = cur_epoch;
            xc.prequant_pending = false;
            xc.x = x;
            xc.m = total;
            xc.k = nc;
            xc.mode = cfg.mode;
            xc.stream = s;
            xc.base = base;
            xc.x_part = x_part;
        }
    }

    // 3. INT8 GEMM: Y = (X_i8 * Xs) @ (W_i8 * Ws)^T
    if (gemm_sk > 1) {
        GemmI8SplitKArgs sa;
        sa.p[0] = x_i8;
        sa.p[1] = w_i8;
        sa.p[2] = xs;
        sa.p[3] = ws;
        sa.p[4] = y;
        sa.p[5] = part_buf;
        sa.m = int(total);
        sa.n = int(nr);
        sa.k = int(nc);
        sa.sk = gemm_sk;

        constexpr int sg = 4;
        const uint32_t gx = uint32_t((uint64_t(u_nr) + uint64_t(gemm_tn) - 1ULL) / uint64_t(gemm_tn));
        const uint32_t gy = uint32_t((uint64_t(u_tot) + uint64_t(gemm_tm) - 1ULL) / uint64_t(gemm_tm));
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(x_i8_raw) + uint64_t(w_i8_raw) + uint64_t(part_raw);
            const uint64_t flops = 2ULL * uint64_t(u_tot) * uint64_t(u_nr) * uint64_t(u_nc);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
        }
        const void* r1[3] = {x_i8, w_i8, part_buf};
        const gpu::metal::Access m1[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s1[3] = {x_i8_raw, w_i8_raw, part_raw};
        dispatch("poly_mm", mm_source(), gemm_kname, sa, s, {gx, gy, uint32_t(gemm_sk)}, uint32_t(sg * 32),
                 {r1, 3, true, nullptr, m1, s1});

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(part_raw) + uint64_t(xs_raw) + uint64_t(ws_raw) +
                                   4ULL * uint64_t(u_tot) * uint64_t(u_nr);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, 0ULL});
        }
        const void* r2[4] = {xs, ws, part_buf, y};
        const gpu::metal::Access m2[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
        };
        const size_t s2[4] = {xs_raw, ws_raw, part_raw, 4ULL * u_tot * u_nr};
        const uint32_t rgx = uint32_t((uint64_t(u_nr) + 63ULL) / 64ULL);
        const uint32_t rgy = uint32_t((uint64_t(u_tot) + 3ULL) / 4ULL);
        dispatch("poly_mm", mm_source(), "poly_gemm_i8_splitk_reduce", sa, s, {rgx, rgy, 1}, 256u,
                 {r2, 4, true, nullptr, m2, s2});
    } else {
        GemmI8Args ga;
        ga.p[0] = x_i8;
        ga.p[1] = w_i8;
        ga.p[2] = xs;
        ga.p[3] = ws;
        ga.p[4] = y;
        ga.m = int(total);
        ga.n = int(nr);
        ga.k = int(nc);
        ga.pad = 0;

        constexpr int sg = 4;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(x_i8_raw) + uint64_t(w_i8_raw) +
                                   uint64_t(xs_raw) + uint64_t(ws_raw) +
                                   4ULL * uint64_t(u_tot) * uint64_t(u_nr);
            const uint64_t flops = 2ULL * uint64_t(u_tot) * uint64_t(u_nr) * uint64_t(u_nc);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
        }
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W
        };
        const size_t sizes[5] = {x_i8_raw, w_i8_raw, xs_raw, ws_raw, 4ULL * u_tot * u_nr};
        const uint32_t gx = uint32_t((uint64_t(u_nr) + uint64_t(gemm_tn) - 1ULL) / uint64_t(gemm_tn));
        const uint32_t gy = uint32_t((uint64_t(u_tot) + uint64_t(gemm_tm) - 1ULL) / uint64_t(gemm_tm));
        dispatch("poly_mm", mm_source(), gemm_kname, ga, s, {gx, gy, 1}, uint32_t(sg * 32),
                 {ga.p, 5, true, nullptr, modes, sizes});
    }
    return true;
}
}
void Mmq::mul(const void* w,int type,int64_t nr,int64_t nc,size_t stride,int n,const void* x,
              const int32_t* bounds,const int32_t* ids,int64_t total,int64_t max_rows,float* y,int64_t ld,void* s,
              const int32_t* from) {
    if(n<=0 || total<=0 || max_rows<=0) return;
    if(!fits(type,nr,nc)) throw std::invalid_argument("Metal MMQ shape");
    const int idx_align=(mm_backend()==MmBackend::Metal3Simdgroup)?32:64;
    if(from && (!mm_rows(nc) || nc%idx_align!=0 || !bounds)) throw std::logic_error("Metal MMQ reads no rows by index");
    const size_t half_bytes=size_t(nr)*size_t(nc)*2;
    if(__builtin_expect(type==8 && poly::metal_planar_q8_registry_active() && poly::metal_planar_q8_is_registered(w),0)) {
        dense_i8_x_cache().prequant_pending = false;
        if(bounds || ids || from || ld!=nr) {
            poly::metal_planar_q8_abort_unsupported("Mmq::mul(batched/indexed)",w);
        }
        if(mm_rows(nc)) {
            if(half_bytes>kDqMax) poly::metal_planar_q8_abort_unsupported("Mmq::mul(half_bytes>kDqMax)",w);
            DqStore::Lease dq_lease=dq_store().ensure_leased(half_bytes,s);
            void* cur_dq=dq_lease.ptr;
            if(cur_dq) invalidate_dense_i8_x_cache();
            if(!cur_dq) poly::metal_planar_q8_abort_unsupported("Mmq::mul(dq_store OOM)",w);
            poly::planar_q8_dq_to_f16(w,cur_dq,nr,nc,s);
            mm_gemm(x,cur_dq,y,int(total),int(nr),int(nc),false,s);
            return;
        }
        const size_t x_row=kernels::native_q8_1_bytes(int(nc));
        const bool fm=poly::metal_fast_math_enabled();
        for(int64_t at=0; at<total; at+=8) {
            const int chunk=int(std::min<int64_t>(8,total-at));
            poly::planar_q8_mmvq(w,static_cast<const uint8_t*>(x)+size_t(at)*x_row,
                                 y+size_t(at)*size_t(nr),int(nc),int(nr),chunk,s,fm);
        }
        return;
    }
    if(__builtin_expect(type==8 && poly::metal_planar_pack_registry_active() &&
                        poly::metal_planar_pack_query(w)==poly::PlanarPackFormat::Q8_0_K8,0)) {
        if(bounds || ids || from || ld!=nr || n!=1) {
            dense_i8_x_cache().prequant_pending = false;
            poly::metal_planar_q8_k8_abort_unsupported("Mmq::mul(batched/indexed/strided)",w);
        }
        if(mm_rows(nc)) {
            if(const DenseI8Config i8_cfg=dense_i8_active_config();
               i8_cfg.mode!=DenseI8Mode::Off &&
               try_dense_i8_mul(i8_cfg,w,type,nr,nc,x,total,y,s,/*is_q8_k8=*/true)) {
                return;
            }
            dense_i8_x_cache().prequant_pending = false;
            if(half_bytes>kDqMax) poly::metal_planar_q8_k8_abort_unsupported("Mmq::mul(half_bytes>kDqMax)",w);
            void* cur_dq=nullptr;
            bool dq_hit=false;
            const LayerDqCache::Key key{w,type,nr,nc,0};
            if(__builtin_expect(layer_dq_cache().is_active_for(s),0) && !gpu::stream_capturing(static_cast<gpu::Stream>(s))) {
                cur_dq=layer_dq_cache().lookup_or_alloc(s,key,half_bytes,dq_hit);
            }
            const bool in_layer_cache=cur_dq!=nullptr;
            DqStore::Lease dq_lease;
            if(!cur_dq) {
                dq_lease=dq_store().ensure_leased(half_bytes,s);
                cur_dq=dq_lease.ptr;
                if(cur_dq) invalidate_dense_i8_x_cache();
            }
            if(!cur_dq) poly::metal_planar_q8_k8_abort_unsupported("Mmq::mul(dq_store OOM)",w);
            if(!dq_hit) {
                try {
                    poly::planar_q8_k8_dq_to_f16(w,cur_dq,nr,nc,s);
                } catch (...) {
                    if(in_layer_cache) layer_dq_cache().rollback_alloc(s,key,cur_dq);
                    throw;
                }
            }
            mm_gemm(x,cur_dq,y,int(total),int(nr),int(nc),false,s);
            return;
        }
        dense_i8_x_cache().prequant_pending = false;
        poly::planar_q8_k8_mmvq(w,x,y,int(nc),int(nr),int(total),s);
        return;
    }
    if(__builtin_expect(type==14 && poly::metal_planar_pack_registry_active(),0)) {
        int64_t n_in_reg=0, n_out_reg=0;
        if(poly::metal_planar_pack_query_entry(w,&n_in_reg,&n_out_reg)==poly::PlanarPackFormat::Q6_K_N8) {
            dense_i8_x_cache().prequant_pending = false;
            if(bounds || ids || from || ld!=nr || n!=1) {
                poly::metal_planar_q6_n8_abort_unsupported("Mmq::mul(batched/indexed/strided)",w);
            }
            if((nr&7)!=0 || (n_out_reg&7)!=0) {
                poly::metal_planar_q6_n8_abort_unsupported("Mmq::mul(unaligned row slice)",w);
            }
            if(!mm_rows(nc)) {
                poly::metal_planar_q6_n8_abort_unsupported("Mmq::mul(non-FP16 input)",w);
            }
            const bool fm=poly::metal_fast_math_enabled();
            for(int64_t at=0; at<total; at+=32) {
                const int chunk=int(std::min<int64_t>(32,total-at));
                poly::planar_q6_n8_gemm_f16(
                    w,static_cast<const uint16_t*>(x)+size_t(at)*size_t(nc),
                    y+size_t(at)*size_t(nr),int(nc),int(nr),chunk,s,fm);
            }
            return;
        }
    }
    if(const DenseI8Config i8_cfg=dense_i8_active_config();
       i8_cfg.mode!=DenseI8Mode::Off && mm_rows(nc) && !bounds && !ids && !from && n==1 && ld==nr &&
       try_dense_i8_mul(i8_cfg,w,type,nr,nc,x,total,y,s)) {
        return;
    }
    dense_i8_x_cache().prequant_pending = false;
    if(mm_rows(nc) && !bounds && !ids && ld==nr && total>=kDqRows && half_bytes<=kDqMax) {
        DqStore::Lease dq_lease;
        if(const void* cur_dq=dq_to_half_cached_impl(w,type,nr,nc,s,&dq_lease)) {
            mm_gemm(x,cur_dq,y,int(total),int(nr),int(nc),false,s);
            return;
        }
    }
    if(mm_rows(nc)) {   // TM rows of one matrix and TN outputs a threadgroup, the rows past a matrix's bounds idle
        // STRATA_METAL_MPP_VERIFY=1 (off by default) also sends the dense prompt products here, so it changes dense
        // prefill arithmetic as well as verification.
        if(mm_backend()==MmBackend::Metal4Mpp && !bounds && !from && n==1 &&
           mpp_dense_mul_f16(w,type,nr,nc,x,ids,total,y,ld,s)) return;
        mm_mul_launch(w,nullptr,type,nr,nc,stride,n,x,bounds,ids,total,max_rows,y,ld,s,from);
        return;
    }
    const bool opt=gpu::metal::optimize(), flat=opt && bounds && total<max_rows*n;
    QArgs a;a.p[0]=w;a.p[1]=x;a.p[2]=y;a.p[3]=ids;a.p[4]=bounds;a.ni=int(nc);a.no=int(nr);a.rows=int(total);a.count=n;
    a.xstride=kernels::native_q8_1_bytes(int(nc));a.ystride=ld;a.stride=stride;a.kind=flat?7:(opt?6:2);
    if(__builtin_expect(gpu::metal::prof_level()>0,0)) {
        const auto st=moe_prof_stats(bounds,n,total,max_rows,false,s);
        const uint64_t b=uint64_t(quant::row_bytes(type,nc))*nr*st.act_exp+kernels::native_q8_1_bytes(int(nc),int(total))+4ULL*st.act_rows*nr;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,b,2ULL*st.act_rows*nr*nc});
    }
    qrun(std::string("poly_mul_")+quant_name(type),a,s,{uint32_t(nr),uint32_t(flat?total:(opt?max_rows:total)),uint32_t(flat?1:n)});
}
void Mmq::mul_at(const void* w,const int64_t* at,int type,int64_t nr,int64_t nc,int n,const void* x,
                 const int32_t* bounds,const int32_t* ids,int64_t total,int64_t max_rows,float* y,int64_t ld,void* s,
                 const int32_t* from) {
    if(n<=0 || total<=0 || max_rows<=0) return;
    if(w) {
        poly::metal_planar_q8_guard("Mmq::mul_at",type,w);
        poly::metal_planar_q8_k8_guard("Mmq::mul_at",type,w);
        poly::metal_planar_q6_n8_guard("Mmq::mul_at",type,w);
    }
    const bool m3=(mm_backend()==MmBackend::Metal3Simdgroup);
    if(!fits(type,nr,nc) || !mm_rows(nc) || !bounds || !at)
        throw std::invalid_argument("Metal MMQ mul_at shape");
    if(from && nc%(m3?32:64)!=0) throw std::logic_error("Metal MMQ reads no rows by index");
    mm_mul_launch(w,at,type,nr,nc,0,n,x,bounds,ids,total,max_rows,y,ld,s,from);
}
}
namespace strata::poly::metal_detail {
int metal_mulr16_mode() { return mulr16_mode(); }
DqCacheStats dq_cache_stats() {
    DqCacheStats result = layer_dq_cache().stats();
    result.i8_enabled = dq_cache_i8_enabled();
    return result;
}
void dq_cache_reset_stats() { layer_dq_cache().reset_stats(); }
}
namespace strata::poly {
void dq_cache_validate_env() { (void) metal_detail::parse_dq_cache_env(); }
uint64_t dense_i8_x_epoch() noexcept {
    return metal_detail::g_dense_i8_x_epoch;
}
void set_dense_i8_x_epoch(uint64_t epoch) noexcept {
    metal_detail::g_dense_i8_x_epoch = epoch;
}
void invalidate_dense_i8_x_cache() noexcept {
    metal_detail::dense_i8_scratch_gen.fetch_add(1, std::memory_order_release);
    metal_detail::dense_i8_x_cache().prequant_pending = false;
}
void invalidate_dense_i8_x_cache_if(uint64_t epoch) noexcept {
    auto& xc = metal_detail::dense_i8_x_cache();
    if (xc.epoch == epoch) {
        xc.epoch = 0;
        xc.prequant_pending = false;
    }
}
void clear_dense_i8_prequant() noexcept {
    metal_detail::dense_i8_x_cache().prequant_pending = false;
}
void set_dense_i8_x_cache_enabled(bool on) noexcept {
    metal_detail::dense_i8_xcache_override.store(on ? 1 : 0, std::memory_order_relaxed);
    if (!on) invalidate_dense_i8_x_cache();
}
void dq_cache_begin_layer(void* s) { metal_detail::layer_dq_cache().begin_layer(s); }
void dq_cache_pause(void* s) { metal_detail::layer_dq_cache().pause(s); }
void dq_cache_resume(void* s) { metal_detail::layer_dq_cache().resume(s); }
void dq_cache_end_read(void* s) { metal_detail::layer_dq_cache().end_read(s); }
void dq_cache_free(void* s) {
    metal_detail::layer_dq_cache().free_arena(s);
    if (metal_detail::dq_store_release_on_end_read_enabled()) {
        metal_detail::dq_store_release_uncaptured(s);
    }
}
bool mm_rows_active(int64_t cols) { return metal_detail::mm_rows(cols); }
void mmvq_rows_indexed(int ggml_type, const void* weights, const int32_t* row_ids, const void* x_q8_1, float* y,
                       int n_in, int n_out, int rows, void* stream) {
    const char* type_name = metal_detail::quant_name(ggml_type);
    if (!type_name || !weights || !row_ids || !x_q8_1 || !y || n_out <= 0 || rows <= 0 || rows > 8 || n_in <= 0)
        throw std::invalid_argument("mmvq_rows_indexed: unsupported type or shape");
    metal_planar_q8_guard("mmvq_rows_indexed", ggml_type, weights);
    metal_planar_q8_k8_guard("mmvq_rows_indexed", ggml_type, weights);
    metal_planar_q6_n8_guard("mmvq_rows_indexed", ggml_type, weights);
    const size_t w_b = kernels::native_mmvq_weight_bytes(ggml_type, n_in, n_out);
    const size_t x_row_b = kernels::native_q8_1_bytes(n_in);
    metal_detail::QArgs a;
    a.p[0] = weights;
    a.p[1] = x_q8_1;
    a.p[2] = y;
    a.p[3] = row_ids;
    a.ni = n_in;
    a.no = n_out;
    a.rows = rows;
    a.xstride = x_row_b;
    a.ystride = uint64_t(n_out);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = uint64_t(quant::row_bytes(ggml_type, n_in)) * uint64_t(n_out) +
                           4ULL * uint64_t(n_out) +
                           kernels::native_q8_1_bytes(n_in, rows) + 4ULL * uint64_t(n_out) * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, b,
                                    2ULL * uint64_t(rows) * uint64_t(n_in) * uint64_t(n_out)});
    }
    if (rows >= 2 && rows <= 8 && gpu::metal::optimize()) {
        metal_detail::mulr_run(ggml_type, a, stream, w_b);
        return;
    }
    metal_detail::qrun(std::string("poly_mul_") + type_name, a, stream,
                       {uint32_t(n_out), uint32_t(rows), 1}, w_b);
}
void swiglu_rows_quantize_q8_1(const float* gate_up, void* q, int n, int rows, void* s) {
    if (rows <= 0 || n <= 0) return;
    kernels::native_q8_1_bytes(n, rows);
    metal_detail::QArgs a;
    a.p[0] = gate_up; a.p[1] = q; a.ni = n; a.rows = rows; a.xstride = 2ULL * uint64_t(n); a.kind = 2;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0))
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                    8ULL * uint64_t(n) * rows + kernels::native_q8_1_bytes(n, rows),
                                    4ULL * uint64_t(n) * rows});
    metal_detail::qrun("poly_quantize", a, s, {uint32_t(n / 32), uint32_t(rows), 1});
}
}
