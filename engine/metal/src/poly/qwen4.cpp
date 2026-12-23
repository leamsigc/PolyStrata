// metal/src/poly/qwen4.cpp - Native Metal host launchers for Qwen4 (qwen4_kernels.hpp, qwen4.metal).
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qsa_a10.hpp"
#include "gdn_a10.hpp"
#include "gr_mpp_i8.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 128;

struct Q4Args {
    const void* p[15]{};
    const void* pfx_p[4]{};
    int64_t pos = 0;
    int64_t turn0 = 0;
    uint64_t stride = 0;
    uint64_t kv_rs = 0;
    uint64_t v_rs = 0;
    int n[12]{};
    uint32_t snaps = 0;
    float f[4]{};
    int32_t pfx_len = 0;
    int32_t pfx_blocks = 0;
    int32_t pad = 0;
};
static_assert(sizeof(Q4Args) == 272);

struct Q4GdnSeqsArgs {
    const void* p[10]{};
    const void* state[Q4GdnMutSeqs::kMaxSeqs]{};
    const void* snap[Q4GdnMutSeqs::kMaxSeqs]{};
    uint64_t stride = 0;
    int first[Q4GdnMutSeqs::kMaxSeqs]{};
    int rows[Q4GdnMutSeqs::kMaxSeqs]{};
    int s_dim = 0;
    int v_heads = 0;
    int k_heads = 0;
    int total_rows = 0;
    int n_seqs = 0;
    int conv_dim = 0;
    float eps = 0.0f;
    int snap_fmt = 0;
};
static_assert(sizeof(Q4GdnSeqsArgs) == 1656);
static_assert(sizeof(Q4GdnSeqsArgs) < 4096);

struct Q4PleRoSeqsArgs {
    const void* p[5]{};
    const void* hist[Q4PleRoSeqs::kMaxSeqs]{};
    int first[Q4PleRoSeqs::kMaxSeqs]{};
    int rows[Q4PleRoSeqs::kMaxSeqs]{};
    int channels = 0;
    int conv_k = 0;
    int dil = 0;
    int n_seqs = 0;
    int total_rows = 0;
    int _pad = 0;
};
static_assert(sizeof(Q4PleRoSeqsArgs) == 1088);
static_assert(sizeof(Q4PleRoSeqsArgs) < 4096);

struct Q4PleRoSeqsTreeArgs {
    const void* p[5]{};
    const PolyTreeSpec* d_trees = nullptr;
    const void* hist[Q4PleRoSeqs::kMaxSeqs]{};
    int first[Q4PleRoSeqs::kMaxSeqs]{};
    int rows[Q4PleRoSeqs::kMaxSeqs]{};
    int tree_idx[Q4PleRoSeqs::kMaxSeqs]{};
    int channels = 0;
    int conv_k = 0;
    int dil = 0;
    int n_seqs = 0;
    int total_rows = 0;
    int _pad = 0;
};
static_assert(sizeof(Q4PleRoSeqsTreeArgs) == 1352);
static_assert(sizeof(Q4PleRoSeqsTreeArgs) < 4096);

struct Q4GdnRoSeqsTreeArgs {
    const void* p[10]{};
    const PolyTreeSpec* d_trees = nullptr;
    const void* state[Q4GdnRoSeqs::kMaxSeqs]{};
    int first[Q4GdnRoSeqs::kMaxSeqs]{};
    int rows[Q4GdnRoSeqs::kMaxSeqs]{};
    int tree_idx[Q4GdnRoSeqs::kMaxSeqs]{};
    int s_dim = 0;
    int v_heads = 0;
    int k_heads = 0;
    int total_rows = 0;
    int n_seqs = 0;
    int conv_dim = 0;
    float eps = 0.0f;
    int _pad = 0;
};
static_assert(sizeof(Q4GdnRoSeqsTreeArgs) == 1400);
static_assert(sizeof(Q4GdnRoSeqsTreeArgs) < 4096);

struct Q4TreeSeqsArgs {
    const void* p[5]{};
    const PolyTreeSpec* d_trees = nullptr;
    const void* rings[Q4TreeSeqsDesc::kMaxSeqs]{};
    const long long* at = nullptr;
    int first[Q4TreeSeqsDesc::kMaxSeqs]{};
    int rows[Q4TreeSeqsDesc::kMaxSeqs]{};
    int tree_idx[Q4TreeSeqsDesc::kMaxSeqs]{};
    int n_seqs = 0;
    int total_rows = 0;
    int n[6]{};
    float f[2]{};
};
static_assert(sizeof(Q4TreeSeqsArgs) == 1376);
static_assert(sizeof(Q4TreeSeqsArgs) < 4096);

template <typename Item>
struct CommitTableRing {
    enum { kSlots = 8 };
    std::mutex mu;
    void* tbl[kSlots]{};
    size_t cap[kSlots]{};
    int next = 0;
    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;
    std::unordered_map<const void*, size_t> seen;

    ~CommitTableRing() {
        bool any = false;
        for (void* p : tbl) if (p) any = true;
        if (any) {
            (void) gpu::device_synchronize();
            for (void* p : tbl) if (p) (void) gpu::free_device(p);
        }
    }

    Item* acquire(int n_items, size_t min_items, size_t ref_reserve, void* stream,
                  const char* fn, void*& out_dev_tbl) {
        const int slot = next++ & (kSlots - 1);
        const size_t need = size_t(n_items) * sizeof(Item);
        if (!tbl[slot] || cap[slot] < need) {
            if (tbl[slot]) {
                gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
                gpu::free_device(tbl[slot]);
                tbl[slot] = nullptr;
                cap[slot] = 0;
            }
            void* p = nullptr;
            const size_t alloc_b = std::max<size_t>(need, min_items * sizeof(Item));
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess)
                throw std::runtime_error(std::string(fn) + ": Metal table alloc failed");
            tbl[slot] = p;
            cap[slot] = alloc_b;
        }
        out_dev_tbl = tbl[slot];
        refs.clear();
        modes.clear();
        seen.clear();
        seen.reserve(ref_reserve);
        add_ref(tbl[slot], gpu::metal::Access::R);
        return static_cast<Item*>(gpu::host_view(tbl[slot]));
    }

    void add_ref(const void* ptr, gpu::metal::Access acc) {
        if (!ptr) return;
        auto [it, inserted] = seen.emplace(ptr, refs.size());
        if (inserted) {
            refs.push_back(ptr);
            modes.push_back(acc);
        } else if (acc == gpu::metal::Access::RW || modes[it->second] != acc) {
            modes[it->second] = gpu::metal::Access::RW;
        }
    }
};

inline void validate_path8_bytes(uint64_t path_packed, int n_keep, bool require_strict_inc, const char* fn) {
    int prev = -1;
    for (int step = 0; step < n_keep; ++step) {
        const int v = int((path_packed >> (step * 8)) & 0xFFu);
        if (v >= 8) throw std::invalid_argument(std::string(fn) + ": path byte out of range 0..7");
        if (require_strict_inc && (v < step || v <= prev))
            throw std::invalid_argument(std::string(fn) + ": path must be strictly increasing with path[j] >= j");
        prev = v;
    }
}

inline bool is_identity_path8(uint64_t path_packed, int n_keep) noexcept {
    for (int step = 0; step < n_keep; ++step) {
        if (int((path_packed >> (step * 8)) & 0xFFu) != step) return false;
    }
    return true;
}

inline void* map_metal_dev_ptr(const void* ptr) {
    if (!ptr) return nullptr;
    void* m = nullptr;
    const auto rc = gpu::host_device_pointer_raw(&m, const_cast<void*>(ptr));
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return m;
}

inline uint32_t grid_div(size_t n, uint32_t per) {
    return uint32_t((n + size_t(per) - 1) / size_t(per));
}

inline size_t q8_bytes(int cols, int rows) {
    return size_t(cols >> 5) * 36ULL * size_t(rows);
}

const std::string& qwen4_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_QWEN4_SOURCE);
    return src;
}

const std::string& qsa_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_QWEN4_SOURCE);
            p.replace_filename("qsa_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}

bool qsa_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_32x64", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_16x32", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_32x64_f16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_16x32_f16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_k", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_k_f16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_score_mpp_64x64_f16k", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_q", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_q8", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_f16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_nvfp4", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_union_split_mpp_nvfp4_cow", err) != nullptr;
    }();
    return ok;
}

struct QsaMppStore {
    explicit QsaMppStore(size_t max_bytes) : max_bytes_(max_bytes) {}
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    size_t retired_bytes = 0;
    size_t max_bytes_;
    std::atomic<size_t> alloc_bytes_{0};
    bool captured_in_graph_ = false;
    void* sole_stream_ = nullptr;
    bool multi_stream_ = false;
    uint32_t active_leases_ = 0;
    std::vector<void*> retired;
    struct Lease {
        QsaMppStore* store = nullptr;
        void* ptr = nullptr;
        Lease() = default;
        Lease(QsaMppStore* st, void* p) noexcept : store(st), ptr(p) {}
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
    ~QsaMppStore() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void end_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases_ > 0) --active_leases_;
    }
    Lease ensure_leased(size_t need, void* stream) {
        if (need == 0 || need > max_bytes_) return {};
        std::lock_guard<std::mutex> lk(mu);
        if (stream == nullptr || gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            captured_in_graph_ = true;
        }
        if (stream != nullptr) {
            if (sole_stream_ == nullptr) sole_stream_ = stream;
            else if (sole_stream_ != stream) multi_stream_ = true;
        } else {
            multi_stream_ = true;
        }
        if (buf && bytes >= need) {
            ++active_leases_;
            return Lease{this, buf};
        }
        size_t alloc_bytes = size_t(64u) << 10;
        while (alloc_bytes < need && alloc_bytes < max_bytes_) alloc_bytes <<= 1;
        if (alloc_bytes > max_bytes_) alloc_bytes = max_bytes_;
        void* next = nullptr;
        if (gpu::malloc_device_raw(&next, alloc_bytes) != gpu::kSuccess) {
            (void) gpu::get_last_error();
            return {};
        }
        if (buf) {
            retired.push_back(buf);
            retired_bytes += bytes;
        }
        buf = next;
        bytes = alloc_bytes;
        alloc_bytes_.store(bytes + retired_bytes, std::memory_order_release);
        ++active_leases_;
        return Lease{this, buf};
    }
    size_t allocated_bytes() const noexcept {
        return alloc_bytes_.load(std::memory_order_acquire);
    }
    void release_uncaptured(void* stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases_ > 0) return;
        if (!buf && retired.empty()) return;
        if (captured_in_graph_) return;
        if (stream == nullptr || gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
        if (multi_stream_ || (sole_stream_ != nullptr && sole_stream_ != stream)) {
            gpu::device_synchronize();
        } else {
            gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
        }
        if (buf) {
            gpu::free_device(buf);
            buf = nullptr;
        }
        for (void* p : retired) gpu::free_device(p);
        retired.clear();
        bytes = 0;
        retired_bytes = 0;
        sole_stream_ = nullptr;
        multi_stream_ = false;
        alloc_bytes_.store(0, std::memory_order_release);
    }
    void reset_capture_pin_for_test() {
        std::lock_guard<std::mutex> lk(mu);
        captured_in_graph_ = false;
    }
};
QsaMppStore& qsa_mpp_store() {
    static QsaMppStore s(size_t(32u) << 20);
    return s;
}

QsaMppStore& qsa_mpp_k_store() {
    static QsaMppStore s(size_t(64u) << 20);
    return s;
}

// Persistent per-stream scratch for 2-stage U16 partitioned q4_qsa_topk_decode_u16 (score_stride > 16384 only).
// Lazily allocated so <= 64K contexts allocate 0 extra bytes; retired pointers stay alive until
// process exit (or explicit uncaptured release) so Metal Graph / ICB captured gpuAddress pointers stay valid.
struct QsaTopkPartScratch {
    struct Slot {
        void* base = nullptr;
        size_t cap = 0;
        int in_flight = 0;
    };
    std::mutex mu;
    std::unordered_map<void*, Slot> slots;
    std::vector<void*> retired;
    int total_in_flight = 0;
    bool captured_in_graph = false;
    std::atomic<size_t> total_alloc_bytes{0};

    ~QsaTopkPartScratch() {
        bool any = false;
        for (const auto& kv : slots) {
            if (kv.second.base) any = true;
        }
        if (any || !retired.empty()) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                if (kv.second.base) gpu::free_device(kv.second.base);
            }
            for (void* p : retired) gpu::free_device(p);
        }
    }

    void* acquire(void* st, size_t need, bool capturing = false) {
        std::lock_guard<std::mutex> lock(mu);
        if (capturing) captured_in_graph = true;
        auto it = slots.find(st);
        if (it != slots.end() && it->second.base && it->second.cap >= need) {
            ++it->second.in_flight;
            ++total_in_flight;
            return it->second.base;
        }
        const size_t alloc_b = (need + 255u) & ~size_t(255u);
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) return nullptr;
        Slot& sl = slots[st];
        if (sl.base) retired.push_back(sl.base);
        sl.base = p;
        sl.cap = alloc_b;
        ++sl.in_flight;
        ++total_in_flight;
        total_alloc_bytes.fetch_add(alloc_b, std::memory_order_relaxed);
        return sl.base;
    }

    void release_ref(void* st) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = slots.find(st);
        if (it != slots.end() && it->second.in_flight > 0) {
            --it->second.in_flight;
            --total_in_flight;
        }
    }

    void release(void* stream) {
        if (!stream) return;
        void* old_base = nullptr;
        size_t freed_cap = 0;
        std::vector<void*> retired_to_free;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (captured_in_graph) return;
            auto it = slots.find(stream);
            if (it == slots.end() || it->second.in_flight > 0) return;
            old_base = it->second.base;
            freed_cap = it->second.cap;
            slots.erase(it);
            if (total_in_flight == 0 && !retired.empty()) {
                retired_to_free.swap(retired);
            }
            if (slots.empty() && retired.empty()) {
                total_alloc_bytes.store(0u, std::memory_order_relaxed);
            } else if (freed_cap > 0) {
                const size_t cur = total_alloc_bytes.load(std::memory_order_relaxed);
                total_alloc_bytes.store(cur >= freed_cap ? (cur - freed_cap) : 0u, std::memory_order_relaxed);
            }
        }
        if (!retired_to_free.empty()) {
            (void) gpu::device_synchronize();
            if (old_base) gpu::free_device(old_base);
            for (void* p : retired_to_free) {
                if (p) gpu::free_device(p);
            }
        } else if (old_base) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            gpu::free_device(old_base);
        }
    }
};

QsaTopkPartScratch& qsa_topk_part_scratch() {
    static QsaTopkPartScratch s;
    return s;
}

// Persistent zero-initialized per-stream histogram scratch for STRATA_METAL_QSA_TOPK_DECODE_PAR=1.
// Fixed 128 KiB per stream (16 rows x 2048 uint32 bins). Lazily allocated only on the first
// uncaptured call with rows in 1..16 and score_stride > 16384; Stage 2 resets active bins via
// atomic_exchange(..., 0u) so the buffer remains zeroed across calls and ICB graph replays.
struct QsaTopkDpScratch {
    static constexpr size_t kDpBins = 2048ULL;
    static constexpr size_t kDpMaxRows = 16ULL;
    static constexpr size_t kDpBytes = kDpMaxRows * kDpBins * sizeof(uint32_t);  // 131072 B (128 KiB)

    struct Slot {
        void* base = nullptr;
        bool needs_zero = false;
    };
    std::mutex mu;
    std::unordered_map<void*, Slot> slots;
    std::atomic<size_t> total_alloc_bytes{0};
    bool captured_in_graph = false;

    ~QsaTopkDpScratch() {
        bool any = false;
        for (const auto& kv : slots) {
            if (kv.second.base) any = true;
        }
        if (any) {
            gpu::device_synchronize();
            for (const auto& kv : slots) {
                if (kv.second.base) gpu::free_device(kv.second.base);
            }
        }
    }

    void* acquire(void* st, bool capturing) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = slots.find(st);
        if (it != slots.end() && it->second.base) {
            if (it->second.needs_zero) {
                if (capturing) return nullptr;
                if (gpu::memset_async(it->second.base, 0, kDpBytes, static_cast<gpu::Stream>(st)) != gpu::kSuccess) {
                    return nullptr;
                }
                it->second.needs_zero = false;
            }
            if (capturing) captured_in_graph = true;
            return it->second.base;
        }
        if (capturing) return nullptr;
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kDpBytes) != gpu::kSuccess) return nullptr;
        if (gpu::memset_async(p, 0, kDpBytes, static_cast<gpu::Stream>(st)) != gpu::kSuccess) {
            (void) gpu::free_device(p);
            return nullptr;
        }
        slots[st] = Slot{p, false};
        total_alloc_bytes.fetch_add(kDpBytes, std::memory_order_relaxed);
        return p;
    }

    void mark_dirty(void* st) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = slots.find(st);
        if (it != slots.end() && it->second.base) {
            it->second.needs_zero = true;
        }
    }

    void reset_after_partial_launch(void* st, bool capturing) {
        std::lock_guard<std::mutex> lock(mu);
        auto it = slots.find(st);
        if (it == slots.end() || !it->second.base) return;
        it->second.needs_zero = true;
        if (!capturing &&
            gpu::memset_async(it->second.base, 0, kDpBytes, static_cast<gpu::Stream>(st)) == gpu::kSuccess) {
            it->second.needs_zero = false;
        }
    }

    void release(void* stream) {
        if (!stream) return;
        void* old_base = nullptr;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (captured_in_graph) return;
            auto it = slots.find(stream);
            if (it == slots.end()) return;
            old_base = it->second.base;
            slots.erase(it);
            if (old_base) {
                const size_t cur = total_alloc_bytes.load(std::memory_order_relaxed);
                total_alloc_bytes.store(cur >= kDpBytes ? (cur - kDpBytes) : 0u, std::memory_order_relaxed);
            }
        }
        if (old_base) {
            (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
            gpu::free_device(old_base);
        }
    }
};

QsaTopkDpScratch& qsa_topk_dp_scratch() {
    static QsaTopkDpScratch s;
    return s;
}

uint32_t qwen4_pipe_max_threads(const char* name) noexcept {
    try {
        std::string err;
        auto* p = strata::poly::metal_detail::pipeline("poly_qwen4", qwen4_source().c_str(), name, err);
        return p ? gpu::metal::max_threads(p) : 0u;
    } catch (...) {
        return 0u;
    }
}

struct QsaTopkDpCaps {
    bool ready = false;
    bool f1024_8 = false;
    bool f1024_16 = false;
    bool f512_16 = false;
    bool f512_32 = false;
    bool hist_ok = false;
    bool sel_ok = false;
};

const QsaTopkDpCaps& qsa_topk_dp_caps() noexcept {
    static const QsaTopkDpCaps caps = [] {
        QsaTopkDpCaps c{};
        c.f1024_8 = qwen4_pipe_max_threads("q4_qsa_topk_dp_fast_8") >= 1024u;
        c.f1024_16 = qwen4_pipe_max_threads("q4_qsa_topk_dp_fast_16") >= 1024u;
        if (!(c.f1024_8 && c.f1024_16)) {
            c.f512_16 = qwen4_pipe_max_threads("q4_qsa_topk_dp_fast_512_16") >= 512u;
            c.f512_32 = qwen4_pipe_max_threads("q4_qsa_topk_dp_fast_32") >= 512u;
        }
        c.hist_ok = qwen4_pipe_max_threads("q4_qsa_topk_dp_hist_kernel") >= 256u;
        c.sel_ok = qwen4_pipe_max_threads("q4_qsa_topk_dp_select_kernel") >= 512u;
        c.ready = ((c.f1024_8 && c.f1024_16) || (c.f512_16 && c.f512_32)) && c.hist_ok && c.sel_ok;
        return c;
    }();
    return caps;
}

bool qsa_dec_u16_score_ready() noexcept {
    static const bool ok = [] {
        try {
            const std::string& src = qsa_mpp_source();
            if (src.empty()) return false;
            std::string err;
            auto* p = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(),
                                           "q4_qsa_score_mpp_dec_devk_sqall_u16_16x64", err);
            return p != nullptr && gpu::metal::max_threads(p) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

struct QsaDecU16TopkPartCaps {
    bool ready = false;
    bool m1024_8 = false;
    bool m1024_16 = false;
    bool m512_16 = false;
    bool m512_32 = false;
};

const QsaDecU16TopkPartCaps& qsa_dec_u16_topk_part_caps() noexcept {
    static const QsaDecU16TopkPartCaps caps = [] {
        QsaDecU16TopkPartCaps c{};
        if (qwen4_pipe_max_threads("q4_qsa_topk_u16_part_4096_v2") < 256u) return c;
        c.m1024_8 = qwen4_pipe_max_threads("q4_qsa_topk_u16_merge_v2_8") >= 1024u;
        c.m1024_16 = qwen4_pipe_max_threads("q4_qsa_topk_u16_merge_v2_16") >= 1024u;
        if (!(c.m1024_8 && c.m1024_16)) {
            c.m512_16 = qwen4_pipe_max_threads("q4_qsa_topk_u16_merge_v2_512_16") >= 512u;
            c.m512_32 = qwen4_pipe_max_threads("q4_qsa_topk_u16_merge_v2_32") >= 512u;
        }
        c.ready = (c.m1024_8 && c.m1024_16) || (c.m512_16 && c.m512_32);
        return c;
    }();
    return caps;
}

bool qsa_decode_u16_ready() noexcept {
    static const bool ok = [] {
        return qsa_dec_u16_score_ready() && qsa_dec_u16_topk_part_caps().ready;
    }();
    return ok;
}

bool qsa_mpp_enabled() {
    const char* v = std::getenv("STRATA_METAL_QSA_MPP");
    if (v && *v) return std::string_view(v) != "0";
    return metal_detail::hw_topo().is_apple10;
}

std::atomic<int> g_qsa_topk_part_release_override{-1};
std::atomic<int> g_qsa_prefill_v3_override{-1};
std::atomic<int> g_qsa_prefill_v3_fast_override{-1};
std::atomic<int> g_qsa_score_v3_override{-1};
std::atomic<int> g_qsa_score_v4_override{-1};

bool qsa_topk_part_release_enabled_impl() noexcept {
    const int ov = g_qsa_topk_part_release_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_PART_RELEASE") == 1;
    return on;
}

bool qsa_prefill_v3_enabled() noexcept {
    const int ov = g_qsa_prefill_v3_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_PREFILL_V3") == 1;
    return on;
}

bool qsa_prefill_v3_fast_enabled() noexcept {
    const int ov = g_qsa_prefill_v3_fast_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_PREFILL_V3_FAST") == 1;
    return on;
}

bool qsa_score_v3_enabled_impl() noexcept {
    const int ov = g_qsa_score_v3_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_V3") == 1;
    return on;
}

bool qsa_score_v4_enabled_impl() noexcept {
    const int ov = g_qsa_score_v4_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const bool on = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_SCORE_V4") == 1;
    return on;
}

bool qsa_mpp_v3_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        auto* p_pack = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_q", err);
        auto* p_q8   = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_batch_v3_mpp_q8_8", err);
        auto* p_f16  = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_batch_v3_mpp_f16_8", err);
        return p_pack != nullptr && p_q8 != nullptr && p_f16 != nullptr &&
               gpu::metal::max_threads(p_pack) >= 256u &&
               gpu::metal::max_threads(p_q8) >= 256u &&
               gpu::metal::max_threads(p_f16) >= 256u;
    }();
    return ok;
}

bool qsa_mpp_v3_fast_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        auto* p_nopfx = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(),
                                             "q4_qsa_attend_batch_v3_mpp_q8_8_nopfx", err);
        return p_nopfx != nullptr && gpu::metal::max_threads(p_nopfx) >= 256u;
    }();
    return ok;
}

bool qsa_mpp_v3_nvfp4_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        auto* p_pack = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_q", err);
        auto* p_nv4  = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_attend_batch_v3_mpp_nvfp4_8", err);
        return p_pack != nullptr && p_nv4 != nullptr &&
               gpu::metal::max_threads(p_pack) >= 256u &&
               gpu::metal::max_threads(p_nv4) >= 256u;
    }();
    return ok;
}

bool qsa_mpp_v3_nvfp4_fast_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        auto* p_nopfx = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(),
                                             "q4_qsa_attend_batch_v3_mpp_nvfp4_8_nopfx", err);
        return p_nopfx != nullptr && gpu::metal::max_threads(p_nopfx) >= 256u;
    }();
    return ok;
}

bool qsa_pack_idx_q_ready() {
    static const bool ok = [] {
        const std::string& src = qsa_mpp_source();
        if (src.empty()) return false;
        std::string err;
        auto* p = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), "q4_qsa_pack_idx_q", err);
        return p != nullptr && gpu::metal::max_threads(p) >= 256u;
    }();
    return ok;
}

enum QsaScoreV3Slot : int {
    kScoreV3_32x64_F32 = 0,
    kScoreV3_32x64_F16 = 1,
    kScoreV3_64x64_F32 = 2,
    kScoreV3_64x64_F16 = 3,
    kScoreV3_64x64_DevK = 4,
    kScoreV3_16x64_F32 = 5,
    kScoreV3_16x64_F16 = 6,
    kScoreV4_64x64_F32 = 7,
    kScoreV4_64x64_F16 = 8,
    kScoreV4_64x64_DevK = 9,
    kScoreV3_Count = 10,
};

constexpr const char* kQsaScoreV3KernelNames[kScoreV3_Count] = {
    "q4_qsa_score_mpp_32x64",
    "q4_qsa_score_mpp_32x64_f16",
    "q4_qsa_score_mpp_64x64_sg4_u16",
    "q4_qsa_score_mpp_64x64_sg4_f16idx_u16",
    "q4_qsa_score_mpp_64x64_sg4_f16idx_devk_u16",
    "q4_qsa_score_mpp_16x64_u16",
    "q4_qsa_score_mpp_16x64_f16idx_u16",
    "q4_qsa_score_mpp_v4_64x64_sg4_u16",
    "q4_qsa_score_mpp_v4_64x64_sg4_f16idx_u16",
    "q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16",
};

bool qsa_score_v3_slot_ready(QsaScoreV3Slot slot) {
    struct ReadySlot {
        std::atomic<int> v{-1};
    };
    static ReadySlot cache[kScoreV3_Count];
    const int idx = int(slot);
    const int cached = cache[idx].v.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) return cached != 0;
    const std::string& src = qsa_mpp_source();
    bool ok = false;
    if (!src.empty()) {
        std::string err;
        auto* p = strata::poly::metal_detail::pipeline("poly_qsa_mpp", src.c_str(), kQsaScoreV3KernelNames[idx], err);
        ok = (p != nullptr && gpu::metal::max_threads(p) >= 128u);
    }
    cache[idx].v.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

bool qsa_score_v3_u16_ready_for(bool f16_idx) {
    struct ReadySlot {
        std::atomic<int> v{-1};
    };
    static ReadySlot cache[2];
    const int idx = f16_idx ? 1 : 0;
    const int cached = cache[idx].v.load(std::memory_order_acquire);
    if (__builtin_expect(cached >= 0, 1)) return cached != 0;
    const bool ok = qsa_pack_idx_q_ready() &&
                    qsa_score_v3_slot_ready(f16_idx ? kScoreV3_16x64_F16 : kScoreV3_16x64_F32) &&
                    qsa_score_v3_slot_ready(f16_idx ? kScoreV3_64x64_F16 : kScoreV3_64x64_F32) &&
                    (!f16_idx || qsa_score_v3_slot_ready(kScoreV3_64x64_DevK));
    cache[idx].v.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

bool qsa_topk_v3_u16_ready() {
    static const bool ok = [] {
        std::string err;
        auto* p4 = strata::poly::metal_detail::pipeline("poly_qwen4", qwen4_source().c_str(), "q4_qsa_topk_u16_small_4", err);
        auto* p2 = strata::poly::metal_detail::pipeline("poly_qwen4", qwen4_source().c_str(), "q4_qsa_topk_u16_2pass", err);
        return p4 != nullptr && p2 != nullptr &&
               gpu::metal::max_threads(p4) >= 256u &&
               gpu::metal::max_threads(p2) >= 256u;
    }();
    return ok;
}

std::atomic<bool> g_qsa_nvfp4_tc{true};

void prewarm_qsa_mpp_impl() {
    if (gpu::metal::optimize() && qsa_mpp_enabled()) (void) qsa_mpp_ready();
    q4_qsa_a10_warm_pipelines();
    if (q4_metal_qsa_decode_u16_enabled()) (void) qsa_decode_u16_ready();
    if (gpu::metal::optimize() && metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
        qsa_prefill_v3_enabled()) {
        const bool want_nvfp4 = g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled();
        (void) qsa_mpp_v3_ready();
        if (want_nvfp4) (void) qsa_mpp_v3_nvfp4_ready();
        if (qsa_prefill_v3_fast_enabled()) {
            (void) qsa_mpp_v3_fast_ready();
            if (want_nvfp4) (void) qsa_mpp_v3_nvfp4_fast_ready();
        }
    }
    if (gpu::metal::optimize() && metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
        qsa_score_v3_enabled_impl()) {
        (void) qsa_score_v3_u16_ready_for(/*f16_idx=*/true);
        if (qsa_score_v4_enabled_impl()) {
            (void) qsa_score_v3_slot_ready(kScoreV4_64x64_F16);
            (void) qsa_score_v3_slot_ready(kScoreV4_64x64_DevK);
        }
        (void) qsa_topk_v3_u16_ready();
    }
}

template <class Args>
void run_qsa_mpp(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
                 gpu::metal::Resources res) {
    metal_detail::dispatch("poly_qsa_mpp", qsa_mpp_source(), name, a, stream, groups, threads, res);
}

const std::string& gr_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_QWEN4_SOURCE);
            p.replace_filename("gr_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}

bool gr_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = gr_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return strata::poly::metal_detail::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_pack_lo", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_up_mean_mpp_f16", err) != nullptr &&
               strata::poly::metal_detail::pipeline("poly_gr_mpp", src.c_str(), "q4_gr_up_mean_mpp_bf16", err) != nullptr;
    }();
    return ok;
}

struct GrMppStore {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~GrMppStore() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        return buf;
    }
};
GrMppStore& gr_mpp_store() {
    static GrMppStore s;
    return s;
}

bool gr_up_mpp_enabled() noexcept {
    const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_FUSED");
    if (env >= 0) return env != 0;
    return q4_metal_gr_fused_enabled();
}

void prewarm_gr_mpp_impl() {
    if (gpu::metal::optimize() && gr_up_mpp_enabled() && metal_detail::hw_topo().is_apple10) (void) gr_mpp_ready();
}

template <class Args>
void run_gr_mpp(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
                gpu::metal::Resources res) {
    metal_detail::dispatch("poly_gr_mpp", gr_mpp_source(), name, a, stream, groups, threads, res);
}

const std::string& qwen4_bf16_source() {
    static const std::string src = std::string("#define STRATA_GDN_BF16 1\n") + qwen4_source();
    return src;
}

template <class Args>
void run(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
         gpu::metal::Resources res, size_t tg_bytes = 0) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qwen4", qwen4_source(), name, a, stream, groups, threads, res, tg_bytes);
}

template <class Args>
void run_bf16(const char* name, const Args& a, void* stream, gpu::metal::Grid groups, uint32_t threads,
              gpu::metal::Resources res, size_t tg_bytes = 0) {
    if (!groups.x || !groups.y || !groups.z) return;
    metal_detail::dispatch("poly_qwen4_gdn_bf16", qwen4_bf16_source(), name, a, stream, groups, threads, res, tg_bytes);
}

void pack_commit_path(const Q4CommitPath* path, uint64_t& lo, uint64_t& hi) {
    lo = 0;
    hi = 0;
    if (!path) return;
    for (int i = 0; i < 8; ++i) lo |= uint64_t(uint8_t(path->idx[i])) << (i * 8);
    for (int i = 0; i < 8; ++i) hi |= uint64_t(uint8_t(path->idx[8 + i])) << (i * 8);
}

inline void append_unique_ref(const void** refs, gpu::metal::Access* modes, size_t* sizes, size_t& nr,
                              const void* ptr, gpu::metal::Access mode, size_t bytes) noexcept {
    if (!ptr) return;
    for (size_t i = 0; i < nr; ++i) {
        if (refs[i] == ptr) {
            if (modes[i] != mode) modes[i] = gpu::metal::Access::RW;
            if (sizes[i] == 0ULL || bytes == 0ULL) sizes[i] = 0ULL;
            else if (bytes > sizes[i]) sizes[i] = bytes;
            return;
        }
    }
    refs[nr] = ptr;
    modes[nr] = mode;
    sizes[nr] = bytes;
    ++nr;
}

void q4_kv_store_nvfp4_impl(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                            int n_kv, int head_dim, int64_t pos, const long long* at, int rows, int ring,
                            void* stream, int64_t prefix_len) {
    if (rows <= 0) return;
    if (prefix_len < 0 || prefix_len > INT_MAX)
        throw std::invalid_argument("q4_kv_store_nvfp4: invalid prefix_len");
    if (prefix_len > 0 && !at && pos + int64_t(rows) <= prefix_len) return;
    if (n_kv <= 0 || head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || !k || !k_nvfp4)
        throw std::invalid_argument("q4_kv_store_nvfp4: invalid geometry or null K buffers");
    int row_off = 0;
    if (ring > 0 && rows > ring) {
        row_off = rows - ring;
        const size_t skip = size_t(row_off) * size_t(n_kv) * size_t(head_dim);
        k += skip;
        if (v) v += skip;
        rows = ring;
    }
    const uint32_t planes = (v != nullptr && v_nvfp4 != nullptr) ? 2u : 1u;
    const uint32_t bdim = uint32_t((head_dim + 31) & ~31);

    Q4Args a;
    a.p[0] = k;
    a.p[1] = (planes == 2u) ? v : nullptr;
    a.p[2] = k_nvfp4;
    a.p[3] = (planes == 2u) ? v_nvfp4 : nullptr;
    a.p[4] = at;
    a.pos = pos;
    a.pfx_len = int32_t(prefix_len);
    a.n[0] = n_kv;
    a.n[1] = head_dim;
    a.n[2] = row_off;
    a.n[3] = ring;

    const size_t in_plane_b = 4ULL * size_t(rows) * size_t(n_kv) * size_t(head_dim);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t out_b = uint64_t(planes) * uint64_t(rows) * uint64_t(kv_nvfp4_bytes_per_row(n_kv, head_dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, uint64_t(planes) * uint64_t(in_plane_b) + out_b, 0ULL});
    }

    const void* refs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nr = 0;
    append_unique_ref(refs, modes, sizes, nr, k, gpu::metal::Access::R, in_plane_b);
    append_unique_ref(refs, modes, sizes, nr, k_nvfp4, gpu::metal::Access::W, 0ULL);
    if (planes == 2u) {
        append_unique_ref(refs, modes, sizes, nr, v, gpu::metal::Access::R, in_plane_b);
        append_unique_ref(refs, modes, sizes, nr, v_nvfp4, gpu::metal::Access::W, 0ULL);
    }
    if (at != nullptr) {
        append_unique_ref(refs, modes, sizes, nr, at, gpu::metal::Access::R, 8ULL);
    }
    run("q4_kv_store_nvfp4_kernel", a, stream, {uint32_t(rows), uint32_t(n_kv), planes}, bdim,
        {refs, nr, true, nullptr, modes, sizes});
}

}  // namespace

// ---- 1. Fused Gated Residual Kernels ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const void* refs[4] = {r, w_norm, xn, xq};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[4] = {4ULL * hc_rows * size_t(n_embd), 4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd), xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = 8ULL * hc_rows * uint64_t(n_embd) + 4ULL * uint64_t(hc) * uint64_t(n_embd) +
                           (xq ? uint64_t(sizes[3]) : 0ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, 4ULL * hc_rows * uint64_t(n_embd)});
    }
    const bool aligned16 = ((uintptr_t(r) | uintptr_t(w_norm) | uintptr_t(xn)) & 15u) == 0u;
    const bool aligned_q = !xq || ((uintptr_t(xq) & 3u) == 0u);
    if (n_embd > 0 && (n_embd & 3) == 0 && aligned16 && aligned_q) {
        run(xq ? "q4_gr_norm_vec4_0_1" : "q4_gr_norm_vec4_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
            {refs, xq ? 4u : 3u, true, nullptr, modes, sizes});
        return;
    }
    run(xq ? "q4_gr_norm_0_1" : "q4_gr_norm_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {refs, xq ? 4u : 3u, true, nullptr, modes, sizes});
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = inject;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[3] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[3] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc)};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    8ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) + sizes[1],
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd)});
    }
    run("q4_gr_write_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = prev_inject;
    a.p[3] = w_norm;
    a.p[4] = xn;
    a.p[5] = xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[6] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t hc_rows = size_t(rows) * size_t(hc);
    const size_t sizes[6] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * hc_rows,
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * hc_rows * size_t(n_embd),
                             xq ? q8_bytes(n_embd, int(hc_rows)) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    12ULL * hc_rows * uint64_t(n_embd) + sizes[1] + sizes[3] + sizes[5],
                                    6ULL * hc_rows * uint64_t(n_embd)});
    }
    const bool aligned16 = ((uintptr_t(r) | uintptr_t(block_out) | uintptr_t(w_norm) | uintptr_t(xn)) & 15u) == 0u;
    const bool aligned_q = !xq || ((uintptr_t(xq) & 3u) == 0u);
    if (n_embd > 0 && (n_embd & 3) == 0 && aligned16 && aligned_q) {
        run(xq ? "q4_gr_norm_vec4_1_1" : "q4_gr_norm_vec4_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
            {a.p, xq ? 6u : 5u, true, nullptr, modes, sizes});
        return;
    }
    run(xq ? "q4_gr_norm_1_1" : "q4_gr_norm_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {a.p, xq ? 6u : 5u, true, nullptr, modes, sizes});
}

size_t mmq_halves_at(int64_t, int64_t) { return 0; }

void q4_gr_norm_half(const float* r, const float* w_norm, float* xn, void* mq, int n_embd, int hc, int rows, float eps,
                     void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0) return;
    if (rows >= 16 && hc == 4) {
        if (metal_gr_mpp_norm_half_4s(r, w_norm, xn, mq, n_embd, hc, rows, eps, stream, inv)) return;
    } else {
        metal_detail::dense_i8_clear_prequant_for_x(mq);
    }
    const bool no_xn = (inv != nullptr);
    Q4Args a;
    a.p[0] = r;
    a.p[3] = w_norm;
    a.p[4] = no_xn ? nullptr : xn;
    a.p[5] = mq;
    a.p[6] = inv;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const size_t hc_rows = size_t(rows) * size_t(hc);
    const void* refs[5] = {r, w_norm, no_xn ? nullptr : xn, mq, inv};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(hc) * size_t(n_embd),
                             no_xn ? 0ULL : 4ULL * hc_rows * size_t(n_embd),
                             2ULL * hc_rows * size_t(n_embd),
                             no_xn ? 4ULL * hc_rows : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4],
                                    5ULL * hc_rows * uint64_t(n_embd)});
    }
    run(no_xn ? "q4_gr_norm_half_vec4_0_1" : "q4_gr_norm_half_vec4_0_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {refs, 5u, true, nullptr, modes, sizes});
}

void q4_gr_write_norm_half(float* r, const float* block_out, const float* prev_inject, const float* w_norm, float* xn,
                           void* mq, int n_embd, int hc, int rows, float eps, void* stream, float* inv) {
    if (rows <= 0 || n_embd <= 0) return;
    if (rows >= 16 && hc == 4) {
        if (metal_gr_mpp_write_norm_half_4s(r, block_out, prev_inject, w_norm, xn, mq, n_embd, hc, rows, eps, stream, inv)) {
            return;
        }
    } else {
        metal_detail::dense_i8_clear_prequant_for_x(mq);
    }
    const bool no_xn = (inv != nullptr);
    Q4Args a;
    a.p[0] = r;
    a.p[1] = block_out;
    a.p[2] = prev_inject;
    a.p[3] = w_norm;
    a.p[4] = no_xn ? nullptr : xn;
    a.p[5] = mq;
    a.p[6] = inv;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const size_t hc_rows = size_t(rows) * size_t(hc);
    const gpu::metal::Access modes[7] = {gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
    const size_t sizes[7] = {4ULL * hc_rows * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * hc_rows,
                             4ULL * size_t(hc) * size_t(n_embd),
                             no_xn ? 0ULL : 4ULL * hc_rows * size_t(n_embd),
                             2ULL * hc_rows * size_t(n_embd),
                             no_xn ? 4ULL * hc_rows : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    8ULL * hc_rows * uint64_t(n_embd) + sizes[1] + sizes[3] + sizes[4] + sizes[5] + sizes[6],
                                    6ULL * hc_rows * uint64_t(n_embd)});
    }
    run(no_xn ? "q4_gr_norm_half_vec4_1_1" : "q4_gr_norm_half_vec4_1_0", a, stream, {uint32_t(rows * hc), 1, 1}, 256,
        {a.p, 7u, true, nullptr, modes, sizes});
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[0] = lo_inj;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.p[3] = inject;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc_lr + hc),
                             4ULL * size_t(rows) * size_t(hc_lr),
                             lo_xq ? q8_bytes(hc_lr, rows) : 0ULL,
                             inject ? 4ULL * size_t(rows) * size_t(hc) : 0ULL};
    run(lo_xq ? "q4_gr_silu_1_1" : "q4_gr_silu_1_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {a.p, 4, true, nullptr, modes, sizes});
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    (void) lo_bf16;
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    Q4Args a;
    a.p[1] = lo;
    a.p[2] = lo_xq;
    a.n[0] = hc_lr;
    a.n[1] = hc;

    const void* refs[2] = {lo, lo_xq};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sizes[2] = {4ULL * size_t(rows) * size_t(hc_lr), lo_xq ? q8_bytes(hc_lr, rows) : 0ULL};
    run(lo_xq ? "q4_gr_silu_0_1" : "q4_gr_silu_0_0", a, stream, {uint32_t(rows), 1, 1}, 256,
        {refs, lo_xq ? 2u : 1u, true, nullptr, modes, sizes});
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = xn;
    a.p[1] = gate;
    a.p[2] = mixed;
    a.p[3] = mixed_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             mixed_xq ? q8_bytes(n_embd, rows) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + sizes[1] + sizes[2] + sizes[3];
        const uint64_t fl = (3ULL * uint64_t(hc) + 1ULL) * uint64_t(rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, fl});
    }
    const bool aligned16 = ((uintptr_t(xn) | uintptr_t(gate) | uintptr_t(mixed)) & 15u) == 0u;
    const bool aligned_q = !mixed_xq || ((uintptr_t(mixed_xq) & 3u) == 0u);
    if ((n_embd & 3) == 0 && aligned16 && aligned_q) {
        const uint32_t n_embd4 = uint32_t(n_embd >> 2);
        const uint32_t threads = (n_embd4 <= 64u) ? 64u : ((n_embd4 <= 128u) ? 128u : 256u);
        const char* name = mixed_xq ? (hc == 4 ? "q4_gr_gate_mean_vec4_1_4" : "q4_gr_gate_mean_vec4_1_0")
                                    : (hc == 4 ? "q4_gr_gate_mean_vec4_0_4" : "q4_gr_gate_mean_vec4_0_0");
        run(name, a, stream, {grid_div(size_t(n_embd4), threads), uint32_t(rows), 1}, threads,
            {a.p, mixed_xq ? 4u : 3u, true, nullptr, modes, sizes});
        return;
    }
    const char* name = mixed_xq ? (hc == 4 ? "q4_gr_gate_mean_1_4" : "q4_gr_gate_mean_1_0")
                                : (hc == 4 ? "q4_gr_gate_mean_0_4" : "q4_gr_gate_mean_0_0");
    run(name, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, mixed_xq ? 4u : 3u, true, nullptr, modes, sizes});
}

void q4_gr_gate_mean_r(const float* r, const float* inv, const float* w_norm, const float* gate, float* mixed,
                       void* mixed_xq, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (hc != 4 || (n_embd & 3) != 0)
        throw std::invalid_argument("q4_gr_gate_mean_r: requires hc == 4 and n_embd % 4 == 0");
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_r: quantized path requires n_embd % 32 == 0");
    Q4Args a;
    a.p[0] = r;
    a.p[1] = inv;
    a.p[2] = w_norm;
    a.p[3] = gate;
    a.p[4] = mixed;
    a.p[5] = mixed_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;

    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[6] = {4ULL * size_t(rows) * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * 4ULL,
                             4ULL * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * 4ULL * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(n_embd),
                             mixed_xq ? q8_bytes(n_embd, rows) : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t b = sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4] + sizes[5];
        const uint64_t fl = (5ULL * 4ULL + 1ULL) * uint64_t(rows) * uint64_t(n_embd);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, b, fl});
    }
    const uint32_t n_embd4 = uint32_t(n_embd >> 2);
    const uint32_t threads = (n_embd4 <= 64u) ? 64u : ((n_embd4 <= 128u) ? 128u : 256u);
    run(mixed_xq ? "q4_gr_gate_mean_r_vec4_1" : "q4_gr_gate_mean_r_vec4_0", a, stream,
        {grid_div(size_t(n_embd4), threads), uint32_t(rows), 1}, threads,
        {a.p, mixed_xq ? 6u : 5u, true, nullptr, modes, sizes});
}

bool q4_gr_up_mean_mpp_try(int w_type, const void* w_up, const float* gr_lo,
                           const float* r, const float* gr_inv, const float* w_norm,
                           float* out_mixed, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (!gpu::metal::optimize() || !gr_up_mpp_enabled() || !metal_detail::hw_topo().is_apple10 || !gr_mpp_ready())
        return false;
    if (hc != 4 || hc_lr != 256 || rows < 32 || n_embd <= 0 || (n_embd % 64) != 0)
        return false;
    if (!w_up || !gr_lo || !r || !gr_inv || !w_norm || !out_mixed)
        return false;
    if (out_mixed == r || out_mixed == gr_lo || out_mixed == gr_inv || out_mixed == w_norm)
        return false;
    if (((uintptr_t(gr_lo)) & 15u) != 0u)
        return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream)))
        return false;

    const bool is_bf16 = (w_type == 30);
    metal_detail::DqStoreLease w_dq_lease;
    const void* w_dev = is_bf16
                            ? w_up
                            : metal_detail::dq_to_half_cached_leased(w_up, w_type,
                                                                     int64_t(hc) * int64_t(n_embd),
                                                                     int64_t(hc_lr), stream, w_dq_lease);
    if (!w_dev) return false;

    const int rows_pad64 = (rows + 63) & ~63;
    const size_t lo_f_b = 4ULL * size_t(rows) * 256ULL;
    const size_t lo_h_b = 2ULL * size_t(rows_pad64) * 256ULL;
    void* gr_lo_h = gr_mpp_store().ensure(lo_h_b);
    if (!gr_lo_h) return false;

    struct GrMppQ4Args {
        const void* p[15]{};
        int64_t pos = 0;
        int64_t turn0 = 0;
        uint64_t stride = 0;
        uint64_t kv_rs = 0;
        uint64_t v_rs = 0;
        int n[12]{};
        uint32_t snaps = 0;
        float f[4]{};
        int pad = 0;
    };
    static_assert(sizeof(GrMppQ4Args) == 232);

    {
        GrMppQ4Args ap;
        ap.p[0] = gr_lo;
        ap.p[1] = gr_lo_h;
        ap.n[1] = rows;
        ap.n[2] = rows_pad64;
        const gpu::metal::Access modes_p[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes_p[2] = {lo_f_b, lo_h_b};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(lo_f_b + lo_h_b), 0ULL});
        }
        run_gr_mpp("q4_gr_pack_lo", ap, stream, {grid_div(size_t(rows_pad64), 4u), 1u, 1u}, 256u,
                   {ap.p, 2u, true, nullptr, modes_p, sizes_p});
    }

    {
        GrMppQ4Args a;
        a.p[0] = gr_lo_h;
        a.p[1] = w_dev;
        a.p[2] = r;
        a.p[3] = gr_inv;
        a.p[4] = w_norm;
        a.p[5] = out_mixed;
        a.n[0] = n_embd;
        a.n[1] = rows;
        a.n[2] = rows_pad64;

        const size_t w_b = 2ULL * 4ULL * size_t(n_embd) * 256ULL;
        const size_t r_b = 4ULL * size_t(rows) * 4ULL * size_t(n_embd);
        const size_t inv_b = 4ULL * size_t(rows) * 4ULL;
        const size_t wn_b = 4ULL * 4ULL * size_t(n_embd);
        const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
        const gpu::metal::Access modes[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sizes[6] = {lo_h_b, w_b, r_b, inv_b, wn_b, out_b};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = uint64_t(r_b + w_b + lo_h_b + inv_b + wn_b + out_b);
            const uint64_t flops = 2ULL * uint64_t(rows) * 4ULL * uint64_t(n_embd) * 256ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
        }
        run_gr_mpp(is_bf16 ? "q4_gr_up_mean_mpp_bf16" : "q4_gr_up_mean_mpp_f16", a, stream,
                   {uint32_t(n_embd / 64), uint32_t((rows + 63) / 64), 1u}, 256u,
                   {a.p, 6u, true, nullptr, modes, sizes});
    }
    return true;
}

// ---- 2. PLE N-gram Engram (blk.1) ----

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = ple_k;
    a.p[1] = ple_v;
    a.p[2] = hidden;
    a.p[3] = w_norm_key;
    a.p[4] = w_norm_query;
    a.p[5] = w_norm_conv;
    a.p[6] = gated;
    a.p[7] = conv_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[8] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t full = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t w_sz = 4ULL * size_t(hc) * size_t(n_embd);
    const size_t sizes[8] = {full, 4ULL * size_t(rows) * size_t(n_embd), full, w_sz, w_sz, w_sz, full, full};
    run("q4_ple_gate_norm_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 8, true, nullptr, modes, sizes});
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, void* snap, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    Q4Args a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = hist;
    a.p[4] = hidden;
    a.p[5] = snap;
    a.p[14] = ovf;
    a.stride = stride;
    a.n[0] = channels;
    a.n[1] = conv_k;
    a.n[2] = dil;
    a.n[3] = rows;
    a.n[5] = snap_fmt;
    a.snaps = snaps;

    const size_t ch_rows = 4ULL * size_t(rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    const size_t w_b = 4ULL * size_t(channels) * size_t(conv_k);
    if (rows >= 32 && (!snap || !snaps)) {
        const gpu::metal::Access m1[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s1[5] = {ch_rows, ch_rows, w_b, hist_b, ch_rows};
        run("q4_ple_conv_res_batch_kernel", a, stream, {grid_div(size_t(channels), 256), uint32_t(rows), 1}, 256,
            {a.p, 5, true, nullptr, m1, s1});
        Q4Args ah = a;
        ah.n[1] = hlen;
        const void* r2[2] = {conv_in, hist};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {ch_rows, hist_b};
        run("q4_ple_hist_update_kernel", ah, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {r2, 2, true, nullptr, m2, s2});
    } else {
        const void* r[7] = {conv_in, gated, w_conv, hist, hidden, snap, ovf};
        const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::RW, gpu::metal::Access::W,
                                         gpu::metal::Access::RW};
        const size_t sz[7] = {ch_rows, ch_rows, w_b, hist_b, ch_rows, 0ULL, ovf ? 4ULL : 0ULL};
        run("q4_ple_conv_res_kernel", a, stream, {grid_div(size_t(channels), 256), 1, 1}, 256,
            {r, ovf ? 7u : (snap ? 6u : 5u), true, nullptr, m, sz});
    }
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    for (int k = 0; k < seqs.n; ++k) {
        const size_t off = size_t(seqs.first[k]) * size_t(channels);
        q4_ple_conv_res(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                        channels, conv_k, dil, seqs.rows[k], stream, seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u,
                        seqs.snap_fmt, seqs.snap_ovf);
    }
}

// ---- 3. QSA Indexer & Sparse GQA Attention ----

namespace {

void q4_idx_store_pool_impl(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, void* idx_pool,
                            bool pool_f16, int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                            int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                            const long long* at, const int32_t* block_axes, int32_t pfx_blocks) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (pfx_blocks < 0) throw std::invalid_argument("q4_idx_store_pool: negative pfx_blocks");
    if (!at && pfx_blocks > 0 && pos < int64_t(pfx_blocks) * int64_t(idx_block))
        throw std::logic_error("q4_idx_store_pool: pos < pfx_len");
    Q4Args a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = idx_raw_ring;
    a.p[3] = idx_pool;
    a.p[4] = at;
    a.p[5] = block_axes;
    a.pos = pos;
    a.turn0 = turn0;
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = sections;
    a.n[4] = rows;
    a.f[0] = theta_scale;
    a.f[1] = eps;
    a.pfx_blocks = pfx_blocks;

    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t norm_b = 4ULL * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    const size_t at_b = at ? 16ULL : 0ULL;
    const size_t ax_b = block_axes ? 12ULL * size_t(rows) : 0ULL;

    if (rows <= kIdxRawRing - idx_block) {
        const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW,
                                             gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[6] = {kraw_b, norm_b, ring_b, 0ULL, at_b, ax_b};
        run(pool_f16 ? "q4_idx_store_pool_small_f16_kernel" : "q4_idx_store_pool_small_kernel", a, stream,
            {uint32_t(rows), 1, 1}, uint32_t(idx_dim), {a.p, 6, true, nullptr, modes, sizes});
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        const gpu::metal::Access m1[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t s1[6] = {kraw_b, norm_b, ring_b, 0ULL, 0ULL, ax_b};
        run(pool_f16 ? "q4_idx_pool_only_f16_kernel" : "q4_idx_pool_only_kernel", a, stream,
            {uint32_t(rows), 1, 1}, uint32_t(idx_dim), {a.p, 6, true, nullptr, m1, s1});
        const void* r2[2] = {idx_kraw, idx_raw_ring};
        const gpu::metal::Access m2[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
        const size_t s2[2] = {kraw_b, ring_b};
        run("q4_idx_save_tail_kernel", a, stream, {1, 1, 1}, uint32_t(idx_dim), {r2, 2, true, nullptr, m2, s2});
    }
}

struct Q4IdxSeqsArgs {
    const void* p[4]{};
    void* raw_ring[Q4IdxSeqs::kMax]{};
    void* pool[Q4IdxSeqs::kMax]{};
    int32_t pfx_blocks[Q4IdxSeqs::kMax]{};
    uint8_t seq_first[Q4IdxSeqs::kMax]{};
    int idx_dim = 0, idx_block = 0, n_rot = 0, sections = 0, rows = 0, pad0 = 0;
    float theta_scale = 0.0f, eps = 0.0f;
};
static_assert(sizeof(Q4IdxSeqsArgs) == 1408);

struct Q4QsaScoreSeqsArgs {
    const void* p[4]{};
    const void* pool[32]{};
    const void* pfx_pool[32]{};
    int32_t pfx_blocks[32]{};
    int32_t max_blocks_row[32]{};
    int score_stride = 0, max_blocks = 0, idx_heads = 0, idx_dim = 0, idx_block = 0, rows = 0, bpw = 1, pad = 0;
};
static_assert(sizeof(Q4QsaScoreSeqsArgs) == 832);

void q4_idx_store_pool_seqs_impl(const float* idx_kraw, const float* w_k_norm, float* const* raw_rings,
                                 void* const* pools, bool pool_f16, const long long* at, int idx_dim, int idx_block,
                                 int n_rot, float theta_scale, int sections, int rows, float eps, void* stream,
                                 const int32_t* pfx_blocks) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    if (!at) throw std::invalid_argument("q4_idx_store_pool_seqs: requires device `at`");

    Q4IdxSeqsArgs a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = at;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.n_rot = n_rot;
    a.sections = sections;
    a.rows = rows;
    a.theta_scale = theta_scale;
    a.eps = eps;

    const void* refs[3 + 2 * Q4IdxSeqs::kMax]{};
    gpu::metal::Access modes[3 + 2 * Q4IdxSeqs::kMax]{};
    size_t sizes[3 + 2 * Q4IdxSeqs::kMax]{};
    size_t nr = 0;
    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);
    refs[nr] = idx_kraw; modes[nr] = gpu::metal::Access::R; sizes[nr++] = kraw_b;
    refs[nr] = w_k_norm; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 4ULL * size_t(idx_dim);
    refs[nr] = at;       modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows);

    uint8_t cur_first = 0;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && raw_rings[r] != raw_rings[r - 1]) cur_first = uint8_t(r);
        a.raw_ring[r] = raw_rings[r];
        a.pool[r] = pools[r];
        a.pfx_blocks[r] = pfx_blocks ? pfx_blocks[r] : 0;
        if (a.pfx_blocks[r] < 0) throw std::invalid_argument("q4_idx_store_pool_seqs: negative pfx_blocks");
        a.seq_first[r] = cur_first;
        if (r == int(cur_first)) {
            refs[nr] = raw_rings[r]; modes[nr] = gpu::metal::Access::RW; sizes[nr++] = ring_b;
            refs[nr] = pools[r];     modes[nr] = gpu::metal::Access::W;  sizes[nr++] = 0ULL;
        }
    }
    run(pool_f16 ? "q4_idx_store_pool_seqs_f16_kernel" : "q4_idx_store_pool_seqs_kernel", a, stream,
        {uint32_t(rows), 1u, 1u}, uint32_t(idx_dim), {refs, nr, true, nullptr, modes, sizes});
}

void q4_qsa_score_seqs_metal_impl(const float* idx_q, const void* const* pools, bool pool_f16, float* score,
                                  int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                  const long long* at, int rows, void* stream,
                                  const void* const* pfx_pools, const int32_t* pfx_blocks,
                                  const int32_t* max_blocks_row) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (rows > Q4MetalKvSeqs::kMax) throw std::invalid_argument("q4_qsa_score_seqs_metal: rows > 32");
    if (!idx_q || !pools || !score || !at) throw std::invalid_argument("q4_qsa_score_seqs_metal: null arg");

    const int bpw = (rows <= 8 && max_blocks >= 512) ? 4 : 1;
    Q4QsaScoreSeqsArgs a;
    a.p[0] = idx_q;
    a.p[1] = score;
    a.p[2] = at;
    a.score_stride = score_stride;
    a.max_blocks = max_blocks;
    a.idx_heads = idx_heads;
    a.idx_dim = idx_dim;
    a.idx_block = idx_block;
    a.rows = rows;
    a.bpw = bpw;

    const void* refs[3 + 2 * Q4MetalKvSeqs::kMax]{};
    gpu::metal::Access modes[3 + 2 * Q4MetalKvSeqs::kMax]{};
    size_t sizes[3 + 2 * Q4MetalKvSeqs::kMax]{};
    size_t nr = 0;
    const size_t iq_b = 4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim);
    const size_t sc_b = 4ULL * size_t(rows) * size_t(score_stride);
    refs[nr] = idx_q; modes[nr] = gpu::metal::Access::R; sizes[nr++] = iq_b;
    refs[nr] = score; modes[nr] = gpu::metal::Access::W; sizes[nr++] = sc_b;
    refs[nr] = at;    modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows);
    for (int r = 0; r < rows; ++r) {
        a.pool[r] = pools[r];
        a.pfx_blocks[r] = pfx_blocks ? pfx_blocks[r] : 0;
        a.pfx_pool[r] = (a.pfx_blocks[r] > 0 && pfx_pools) ? pfx_pools[r] : nullptr;
        a.max_blocks_row[r] = max_blocks_row ? max_blocks_row[r] : -1;
        if (a.pfx_blocks[r] < 0) throw std::invalid_argument("q4_qsa_score_seqs_metal: negative pfx_blocks");
        if (a.pfx_blocks[r] > 0 && !a.pfx_pool[r])
            throw std::invalid_argument("q4_qsa_score_seqs_metal: null pfx_pool with pfx_blocks > 0");
        if (r == 0 || pools[r] != pools[r - 1]) {
            refs[nr] = pools[r]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
        }
        if (a.pfx_pool[r] && (r == 0 || a.pfx_pool[r] != a.pfx_pool[r - 1])) {
            refs[nr] = a.pfx_pool[r]; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t pool_b = (pool_f16 ? 2ULL : 4ULL) * uint64_t(max_blocks) * uint64_t(idx_dim) * uint64_t(rows);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, iq_b + pool_b + sc_b,
                                    2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim)});
    }
    run(pool_f16 ? "q4_qsa_score_seqs_f16_kernel" : "q4_qsa_score_seqs_kernel", a, stream,
        {grid_div(size_t(max_blocks), uint32_t(8 * bpw)), uint32_t(rows), 1u}, 256u,
        {refs, nr, true, nullptr, modes, sizes});
}

void q4_qsa_score_impl(const float* idx_q, const void* idx_pool, bool pool_f16, float* score, int score_stride,
                       int max_blocks, int idx_heads, int idx_dim, int idx_block,
                       int64_t pos, int rows, void* stream, const long long* at,
                       const QsaKv2Seg* pfx, bool uniform_committed) {
    if (rows <= 0 || max_blocks <= 0) return;
    const bool has_pfx = (pfx != nullptr && pfx->pfx_blocks > 0);
    if (has_pfx && !pfx->idx_pool)
        throw std::invalid_argument("q4_qsa_score: null pfx->idx_pool with pfx_blocks > 0");
    Q4Args a;
    a.p[0] = idx_q;
    a.p[1] = idx_pool;
    a.p[2] = score;
    a.p[3] = at;
    if (has_pfx) {
        a.pfx_p[0] = pfx->idx_pool;
        a.pfx_blocks = pfx->pfx_blocks;
    }
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = rows;
    a.n[7] = uniform_committed ? 1 : 0;

    const void* refs[5] = {idx_q, idx_pool, score, at, has_pfx ? pfx->idx_pool : nullptr};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::R,
                                         gpu::metal::Access::R};
    const size_t sizes[5] = {4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim),
                             0ULL,
                             4ULL * size_t(rows) * size_t(score_stride),
                             at ? 8ULL : 0ULL,
                             0ULL};
    const size_t n_refs = has_pfx ? 5u : (at ? 4u : 3u);
    const uint64_t score_fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * uint64_t(idx_dim);
    auto push_score_hint = [&](uint64_t k_bytes) {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + k_bytes + sizes[2], score_fl});
        }
    };
    const uint64_t k_elem_b = pool_f16 ? 2ULL : 4ULL;
    const bool aligned16 = ((uintptr_t(idx_q) | uintptr_t(idx_pool) | (has_pfx ? uintptr_t(pfx->idx_pool) : 0u)) & 15u) == 0u;
    if (gpu::metal::optimize() && rows >= 2 && (rows >= 4 || max_blocks >= 512) && idx_dim == 128 &&
        idx_heads >= 1 && idx_heads <= 16 && idx_block > 0 && aligned16) {
        if (qsa_mpp_enabled() && qsa_mpp_ready()) {
            if (rows >= 32 && max_blocks >= 64) {
                if (pool_f16 && !has_pfx) {
                    a.p[4] = idx_pool;
                    push_score_hint(2ULL * uint64_t(max_blocks) * 128ULL);
                    const void* rsc[4] = {idx_q, idx_pool, score, at};
                    const gpu::metal::Access msc[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                       gpu::metal::Access::W, gpu::metal::Access::R};
                    const size_t ssc[4] = {sizes[0], 0ULL, sizes[2], at ? 8ULL : 0ULL};
                    run_qsa_mpp("q4_qsa_score_mpp_64x64_f16k", a, stream,
                                {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 64), 1}, 256,
                                {rsc, at ? 4u : 3u, true, nullptr, msc, ssc});
                    return;
                }
                const int blocks_pad64 = (max_blocks + 63) & ~63;
                const size_t kh_b = size_t(blocks_pad64) * 128ULL * 2ULL;
                if (auto kh_lease = qsa_mpp_k_store().ensure_leased(kh_b, stream)) {
                    void* kh = kh_lease.ptr;
                    a.p[4] = kh;
                    a.n[6] = blocks_pad64;

                    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                        const uint64_t pk_b = k_elem_b * uint64_t(max_blocks) * 128ULL + uint64_t(kh_b);
                        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, pk_b, 0ULL});
                    }
                    const void* rpk[4] = {idx_pool, kh, at, has_pfx ? pfx->idx_pool : nullptr};
                    const gpu::metal::Access mpk[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                                       gpu::metal::Access::R, gpu::metal::Access::R};
                    const size_t spk[4] = {0ULL, kh_b, at ? 8ULL : 0ULL, 0ULL};
                    run_qsa_mpp(pool_f16 ? "q4_qsa_pack_k_f16" : "q4_qsa_pack_k", a, stream,
                                {grid_div(size_t(blocks_pad64), 64), 1, 1}, 256,
                                {rpk, has_pfx ? 4u : (at ? 3u : 2u), true, nullptr, mpk, spk});

                    push_score_hint(uint64_t(kh_b));
                    const void* rsc[5] = {idx_q, idx_pool, score, kh, at};
                    const gpu::metal::Access msc[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                       gpu::metal::Access::W, gpu::metal::Access::R,
                                                       gpu::metal::Access::R};
                    const size_t ssc[5] = {sizes[0], 0ULL, sizes[2], kh_b, at ? 8ULL : 0ULL};
                    run_qsa_mpp("q4_qsa_score_mpp_64x64_f16k", a, stream,
                                {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 64), 1}, 256,
                                {rsc, at ? 5u : 4u, true, nullptr, msc, ssc});
                    return;
                }
            }
            push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
            if (rows > 16) {
                run_qsa_mpp(pool_f16 ? "q4_qsa_score_mpp_32x64_f16" : "q4_qsa_score_mpp_32x64", a, stream,
                            {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), 32), 1}, 128,
                            {refs, n_refs, true, nullptr, modes, sizes});
            } else {
                run_qsa_mpp(pool_f16 ? "q4_qsa_score_mpp_16x32_f16" : "q4_qsa_score_mpp_16x32", a, stream,
                            {grid_div(size_t(max_blocks), 32), grid_div(size_t(rows), 16), 1}, 64,
                            {refs, n_refs, true, nullptr, modes, sizes});
            }
            return;
        }
        push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
        run(pool_f16 ? "q4_qsa_score_batch_mma_f16" : "q4_qsa_score_batch_mma", a, stream,
            {grid_div(size_t(max_blocks), 32), grid_div(size_t(rows), 16), 1}, 128,
            {refs, n_refs, true, nullptr, modes, sizes});
        return;
    }
    push_score_hint(k_elem_b * uint64_t(max_blocks) * uint64_t(idx_dim));
    const int bpw = (max_blocks >= 512) ? 4 : 1;
    a.n[6] = bpw;
    run(pool_f16 ? "q4_qsa_score_f16_kernel" : "q4_qsa_score_kernel", a, stream,
        {grid_div(size_t(max_blocks), size_t(8 * bpw)), uint32_t(rows), 1}, 256,
        {refs, has_pfx ? 5u : 4u, true, nullptr, modes, sizes});
}

}  // namespace

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes, int32_t pfx_blocks) {
    q4_idx_store_pool_impl(idx_kraw, w_k_norm, idx_raw_ring, idx_pool, false, idx_dim, idx_block, n_rot,
                           theta_scale, sections, pos, turn0, rows, eps, stream, at, block_axes, pfx_blocks);
}

void q4_idx_store_pool_f16(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, uint16_t* idx_pool_f16,
                           int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                           int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                           const long long* at, const int32_t* block_axes, int32_t pfx_blocks) {
    q4_idx_store_pool_impl(idx_kraw, w_k_norm, idx_raw_ring, idx_pool_f16, true, idx_dim, idx_block, n_rot,
                           theta_scale, sections, pos, turn0, rows, eps, stream, at, block_axes, pfx_blocks);
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream, const int32_t* pfx_blocks) {
    void* pools[Q4IdxSeqs::kMax]{};
    const int n = std::min(rows, Q4IdxSeqs::kMax);
    for (int r = 0; r < n; ++r) pools[r] = seqs.pool[r];
    q4_idx_store_pool_seqs_impl(idx_kraw, w_k_norm, seqs.raw_ring, pools, false, at, idx_dim, idx_block, n_rot,
                                theta_scale, sections, rows, eps, stream, pfx_blocks);
}

void q4_idx_store_pool_seqs_f16(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqsF16& seqs,
                                const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                                int sections, int rows, float eps, void* stream, const int32_t* pfx_blocks) {
    void* pools[Q4IdxSeqsF16::kMax]{};
    const int n = std::min(rows, Q4IdxSeqsF16::kMax);
    for (int r = 0; r < n; ++r) pools[r] = seqs.pool[r];
    q4_idx_store_pool_seqs_impl(idx_kraw, w_k_norm, seqs.raw_ring, pools, true, at, idx_dim, idx_block, n_rot,
                                theta_scale, sections, rows, eps, stream, pfx_blocks);
}

void q4_qsa_score_seqs_metal(const float* idx_q, const float* const* pools, float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                             int rows, void* stream,
                             const float* const* pfx_pools, const int32_t* pfx_blocks,
                             const int32_t* max_blocks_row) {
    const void* vpools[Q4MetalKvSeqs::kMax]{};
    const void* vpfx[Q4MetalKvSeqs::kMax]{};
    if (rows > 0) {
        const int n = std::min(rows, Q4MetalKvSeqs::kMax);
        if (pools) for (int r = 0; r < n; ++r) vpools[r] = pools[r];
        if (pfx_pools) for (int r = 0; r < n; ++r) vpfx[r] = pfx_pools[r];
    }
    q4_qsa_score_seqs_metal_impl(idx_q, pools ? vpools : nullptr, false, score, score_stride, max_blocks,
                                 idx_heads, idx_dim, idx_block, at, rows, stream,
                                 pfx_pools ? vpfx : nullptr, pfx_blocks, max_blocks_row);
}

void q4_qsa_score_seqs_metal_f16(const float* idx_q, const uint16_t* const* pools, float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block, const long long* at,
                                 int rows, void* stream,
                                 const uint16_t* const* pfx_pools, const int32_t* pfx_blocks,
                                 const int32_t* max_blocks_row) {
    const void* vpools[Q4MetalKvSeqs::kMax]{};
    const void* vpfx[Q4MetalKvSeqs::kMax]{};
    if (rows > 0) {
        const int n = std::min(rows, Q4MetalKvSeqs::kMax);
        if (pools) for (int r = 0; r < n; ++r) vpools[r] = pools[r];
        if (pfx_pools) for (int r = 0; r < n; ++r) vpfx[r] = pfx_pools[r];
    }
    q4_qsa_score_seqs_metal_impl(idx_q, pools ? vpools : nullptr, true, score, score_stride, max_blocks,
                                 idx_heads, idx_dim, idx_block, at, rows, stream,
                                 pfx_pools ? vpfx : nullptr, pfx_blocks, max_blocks_row);
}

bool q4_qsa_topk_decode_par_try(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                                int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                                void* stream, const long long* at, bool per_row_at) {
    if (!q4_metal_qsa_topk_decode_par_enabled() || !gpu::metal::optimize()) return false;
    if (rows < 1 || rows > 16 || score_stride <= 4096 || top_blocks < 1 || top_blocks > 1024 || idx_block <= 0) {
        return false;
    }
    if (per_row_at && !at) return false;
    const auto& caps = qsa_topk_dp_caps();
    if (!caps.ready) return false;

    const size_t score_b = 4ULL * size_t(rows) * size_t(score_stride);
    const size_t sel_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t at_b = at ? (per_row_at ? (16ULL * size_t(rows)) : 8ULL) : 0ULL;
    const int aligned4 = (((uintptr_t(score) & 15u) == 0u) && ((score_stride & 3) == 0)) ? 1 : 0;

    if (score_stride <= 16384) {
        const char* kname = nullptr;
        uint32_t threads = 0u;
        if (score_stride <= 8192) {
            if (caps.f1024_8) { kname = "q4_qsa_topk_dp_fast_8"; threads = 1024u; }
            else if (caps.f512_16) { kname = "q4_qsa_topk_dp_fast_512_16"; threads = 512u; }
        } else {
            if (caps.f1024_16) { kname = "q4_qsa_topk_dp_fast_16"; threads = 1024u; }
            else if (caps.f512_32) { kname = "q4_qsa_topk_dp_fast_32"; threads = 512u; }
        }
        if (!kname) return false;

        Q4Args a;
        a.p[0] = score;
        a.p[1] = sel_ids;
        a.p[2] = sel_count;
        a.p[3] = at;
        a.pos = pos;
        a.n[0] = score_stride;
        a.n[1] = sel_cap;
        a.n[2] = top_blocks;
        a.n[3] = idx_block;
        a.n[5] = aligned4;
        a.n[7] = per_row_at ? 1 : 0;

        const void* refs[4]{score, sel_ids, sel_count, at};
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R
        };
        const size_t sizes[4] = {score_b, sel_b, cnt_b, at_b};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b + sel_b, 0ULL});
        }
        run(kname, a, stream, {uint32_t(rows), 1u, 1u}, threads,
            {refs, at ? 4u : 3u, true, nullptr, modes, sizes});
        return true;
    }

    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    void* g_hist = qsa_topk_dp_scratch().acquire(stream, capturing);
    if (!g_hist) return false;

    int n_parts = (64 + rows - 1) / rows;
    if (score_stride >= 32768) n_parts = std::max(n_parts, 16);
    n_parts = std::min({n_parts, 64, std::max(1, (score_stride + 255) / 256)});
    const size_t hist_b = size_t(rows) * QsaTopkDpScratch::kDpBins * sizeof(uint32_t);

    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.p[4] = g_hist;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[4] = n_parts;
    a.n[5] = aligned4;
    a.n[7] = per_row_at ? 1 : 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b + hist_b, 0ULL});
    }
    const void* r1[3]{score, g_hist, at};
    const gpu::metal::Access m1[3] = {
        gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::R
    };
    const size_t s1[3] = {score_b, hist_b, at_b};
    run("q4_qsa_topk_dp_hist_kernel", a, stream,
        {uint32_t(n_parts), uint32_t(rows), 1u}, 256u,
        {r1, at ? 3u : 2u, true, nullptr, m1, s1});

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b + hist_b + sel_b + cnt_b, 0ULL});
    }
    const void* r2[5]{score, sel_ids, sel_count, g_hist, at};
    const gpu::metal::Access m2[5] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::RW, gpu::metal::Access::R
    };
    const size_t s2[5] = {score_b, sel_b, cnt_b, hist_b, at_b};
    try {
        run("q4_qsa_topk_dp_select_kernel", a, stream,
            {uint32_t(rows), 1u, 1u}, 512u,
            {r2, at ? 5u : 4u, true, nullptr, m2, s2});
    } catch (...) {
        if (!capturing) {
            qsa_topk_dp_scratch().reset_after_partial_launch(stream, false);
        } else {
            qsa_topk_dp_scratch().mark_dirty(stream);
        }
        throw;
    }
    return true;
}

void q4_qsa_topk_seqs_metal(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                            int top_blocks, int idx_block, const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (!score || !sel_ids || !sel_count || !at) throw std::invalid_argument("q4_qsa_topk_seqs_metal: null arg");
    if (q4_qsa_topk_decode_par_try(score, score_stride, sel_ids, sel_cap, sel_count,
                                   top_blocks, idx_block, 0, rows, stream, at, /*per_row_at=*/true)) {
        return;
    }
    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = 0;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[4] = 1;  // per_row_at: read at[2 * qi]
    a.n[5] = ((uintptr_t(score) & 15u) == 0u) ? 1 : 0;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                             4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows),
                             16ULL * size_t(rows)};
    const char* kname = "q4_qsa_topk_kernel";
    if (gpu::metal::optimize()) {
        if (score_stride <= 4096) {
            kname = (score_stride <= 1024) ? "q4_qsa_topk_small_4" : "q4_qsa_topk_small_16";
        } else if (top_blocks > 0 && top_blocks <= 512 && idx_block > 0) {
            kname = "q4_qsa_topk_large_2pass";
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1] + sizes[2], 0ULL});
    }
    run(kname, a, stream, {uint32_t(rows), 1u, 1u}, 256u, {a.p, 4u, true, nullptr, modes, sizes});
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at,
                  const QsaKv2Seg* pfx, bool uniform_committed) {
    q4_qsa_score_impl(idx_q, idx_pool, false, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                      pos, rows, stream, at, pfx, uniform_committed);
}

void q4_qsa_score_f16(const float* idx_q, const uint16_t* idx_pool_f16, float* score, int score_stride,
                      int max_blocks, int idx_heads, int idx_dim, int idx_block,
                      int64_t pos, int rows, void* stream, const long long* at,
                      const QsaKv2Seg* pfx, bool uniform_committed) {
    q4_qsa_score_impl(idx_q, idx_pool_f16, true, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
                      pos, rows, stream, at, pfx, uniform_committed);
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (q4_qsa_topk_decode_par_try(score, score_stride, sel_ids, sel_cap, sel_count,
                                   top_blocks, idx_block, pos, rows, stream, at, /*per_row_at=*/false)) {
        return;
    }
    if (q4_metal_qsa_topk_small_enabled() && gpu::metal::optimize() &&
        score_stride > 0 && score_stride <= 4096 && top_blocks > 0 && idx_block > 0) {
        Q4Args a;
        a.p[0] = score;
        a.p[1] = sel_ids;
        a.p[2] = sel_count;
        a.p[3] = at;
        a.pos = pos;
        a.n[0] = score_stride;
        a.n[1] = sel_cap;
        a.n[2] = top_blocks;
        a.n[3] = idx_block;

        const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                                 4ULL * size_t(rows) * size_t(sel_cap),
                                 4ULL * size_t(rows),
                                 at ? 8ULL : 0ULL};
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1], 0ULL});
        }
        const char* kname = (score_stride <= 1024) ? "q4_qsa_topk_small_4" : "q4_qsa_topk_small_16";
        run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 4, true, nullptr, modes, sizes});
        return;
    }
    Q4Args a;
    a.p[0] = score;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[5] = ((uintptr_t(score) & 15u) == 0u) ? 1 : 0;

    const gpu::metal::Access modes[4] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(rows) * size_t(score_stride),
                             4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows),
                             at ? 8ULL : 0ULL};
    const char* kname = (gpu::metal::optimize() && score_stride > 4096 && top_blocks > 0 &&
                         top_blocks <= 512 && idx_block > 0)
        ? "q4_qsa_topk_large_2pass"
        : "q4_qsa_topk_kernel";
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, sizes[0] + sizes[1], 0ULL});
    }
    run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 4, true, nullptr, modes, sizes});
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                   const QsaKv2Seg* pfx) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const bool has_pfx = (is_q8 && pfx != nullptr && pfx->pfx_len > 0);
    if (has_pfx && (!pfx->k.codes || !pfx->k.scales || !pfx->v.codes || !pfx->v.scales))
        throw std::invalid_argument("q4_qsa_attend: null pfx Q8 plane with pfx_len > 0");
    if (!has_pfx && metal_qsa_a10_fast_enabled() &&
        q4_qsa_a10_attend(q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
                          nullptr, nullptr, out, nullptr, part_buf, part_floats,
                          dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2 * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    if (has_pfx) {
        a.pfx_p[0] = pfx->k.codes;
        a.pfx_p[1] = pfx->k.scales;
        a.pfx_p[2] = pfx->v.codes;
        a.pfx_p[3] = pfx->v.scales;
        a.pfx_len = pfx->pfx_len;
    }
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    if (!has_pfx && qsa_prefill_v3_enabled() && metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
        rows > 16 && dim == 256 && G <= 8 && gpu::metal::optimize() &&
        ((uintptr_t(q) & 15u) == 0u) && ((uintptr_t(sel_ids) & 3u) == 0u) &&
        metal_detail::q4_qsa_attend_v3_raw(q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
                                           out, part_buf, part_floats, dim, n_head, n_kv, rows,
                                           scale, ring, stream)) {
        return;
    }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                    : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        if (rows >= 4 && dim == 256 && G <= 8 && gpu::metal::optimize() && qsa_mpp_enabled() && qsa_mpp_ready()) {
            const size_t rows_pad = size_t((rows + 7) & ~7);
            const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
            if (auto qh_lease = qsa_mpp_store().ensure_leased(qh_b, stream)) {
                void* qh = qh_lease.ptr;
                const int n_splits = std::min(8, std::max(1, n_chunks));
                const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
                const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
                float* part_acc = part_buf;
                float* part_m = part_buf + acc_s;
                float* part_l = part_m + ml_s;
                a.n[1] = n_splits;
                a.p[9] = part_acc;
                a.p[10] = part_m;
                a.p[11] = part_l;
                a.p[12] = out;
                a.p[13] = qh;

                const void* rp[2] = {q, qh};
                const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sp[2] = {q_b, qh_b};
                run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                            {rp, 2, true, nullptr, mp, sp});

                const void* r1[18] = {
                    a.p[0], a.p[1], a.p[2], a.p[3], a.p[4], a.p[5], a.p[6], a.p[7], a.p[8],
                    a.p[9], a.p[10], a.p[11], a.p[12], a.p[13],
                    a.pfx_p[0], a.pfx_p[1], a.pfx_p[2], a.pfx_p[3]
                };
                const gpu::metal::Access m1[18] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::W, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
                };
                const size_t s1[18] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                                       4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, 0ULL, qh_b,
                                       0ULL, 0ULL, 0ULL, 0ULL};
                const char* kunion = is_q8 ? "q4_qsa_attend_union_split_mpp_q8" : "q4_qsa_attend_union_split_mpp_f16";
                run_qsa_mpp(kunion, a, stream,
                            {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                            {r1, has_pfx ? 18u : 14u, true, nullptr, m1, s1});

                const void* r2[4] = {part_acc, part_m, part_l, out};
                const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                  gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t s2[4] = {4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, q_b};
                run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                    {r2, 4, true, nullptr, m2, s2});
                return;
            }
        }
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        a.p[9] = part_acc;
        a.p[10] = part_m;
        a.p[11] = part_l;
        a.p[12] = out;

        const void* r1[16] = {
            a.p[0], a.p[1], a.p[2], a.p[3], a.p[4], a.p[5], a.p[6], a.p[7], a.p[8],
            a.p[9], a.p[10], a.p[11],
            a.pfx_p[0], a.pfx_p[1], a.pfx_p[2], a.pfx_p[3]
        };
        const gpu::metal::Access m1[16] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
        };
        const size_t s1[16] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                               4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats,
                               0ULL, 0ULL, 0ULL, 0ULL};
        const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                                   : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
        run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
            {r1, has_pfx ? 16u : 12u, true, nullptr, m1, s1});

        const void* r2[4] = {part_acc, part_m, part_l, out};
        const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t s2[4] = {4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats, q_b};
        run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
            {r2, 4, true, nullptr, m2, s2});
    } else {
        a.p[9] = out;
        const void* rb[14] = {
            a.p[0], a.p[1], a.p[2], a.p[3], a.p[4], a.p[5], a.p[6], a.p[7], a.p[8], a.p[9],
            a.pfx_p[0], a.pfx_p[1], a.pfx_p[2], a.pfx_p[3]
        };
        const gpu::metal::Access m[14] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
        };
        const size_t s[14] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b, q_b,
                              0ULL, 0ULL, 0ULL, 0ULL};
        const bool use_mma = (dim == 256 && G <= 8 && gpu::metal::optimize());
        const char* kbatch = use_mma
            ? (is_q8 ? "q4_qsa_attend_batch_mma_q8_8" : "q4_qsa_attend_batch_mma_f16_8")
            : (is_q8 ? (G <= 8 ? "q4_qsa_attend_batch_q8_8" : "q4_qsa_attend_batch_q8_16")
                     : (G <= 8 ? "q4_qsa_attend_batch_f16_8" : "q4_qsa_attend_batch_f16_16"));
        run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256,
            {rb, has_pfx ? 14u : 10u, true, nullptr, m, s});
    }
}

bool q4_qsa_attend_gated_try(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                             const QsaKv2Seg* pfx) {
    if (!q4_metal_qsa_merge_gate_q8_enabled() || !gpu::metal::optimize()) return false;
    if (rows < 1 || rows > 16 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16) return false;
    if (!q || !sel_ids || !sel_count || !qg || !q8 || !part_buf) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (is_q8 && (!kq8.scales || !vq8.scales)) return false;
    if (!is_q8 && (!keys || !vals)) return false;
    const bool has_pfx = (is_q8 && pfx != nullptr && pfx->pfx_len > 0);
    if (has_pfx && (!pfx->k.codes || !pfx->k.scales || !pfx->v.codes || !pfx->v.scales)) return false;

    if (!has_pfx && metal_qsa_a10_fast_enabled() &&
        q4_qsa_a10_attend(q, keys, vals, kq8, vq8, sel_ids, sel_cap, sel_count,
                          qg, nullptr, out, q8, part_buf, part_floats,
                          dim, n_head, n_kv, rows, scale, ring, stream)) {
        return true;
    }

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t qg_b = 2ULL * q_b;
    const size_t q8_b = q8_bytes(n_head * dim, rows);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);

    auto launch_merge = [&](int chunks, float* part_acc, float* part_m, float* part_l,
                            size_t acc_f, size_t ml_f) {
        Q4Args am;
        am.p[9] = part_acc;
        am.p[10] = part_m;
        am.p[11] = part_l;
        am.p[12] = out;
        am.p[13] = qg;
        am.p[14] = q8;
        am.n[1] = chunks;
        am.n[2] = dim;
        am.n[3] = n_head;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        4ULL * (acc_f + 2ULL * ml_f) + qg_b + q8_b + (out ? q_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(dim)});
        }
        if (out != nullptr) {
            const void* r2[6] = {part_acc, part_m, part_l, out, qg, q8};
            const gpu::metal::Access m2[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[6] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, q_b, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 6u, true, nullptr, m2, s2});
        } else {
            const void* r2[5] = {part_acc, part_m, part_l, qg, q8};
            const gpu::metal::Access m2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[5] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 5u, true, nullptr, m2, s2});
        }
    };

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;
    if (part_floats < need_floats) return false;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    if (has_pfx) {
        a.pfx_p[0] = pfx->k.codes;
        a.pfx_p[1] = pfx->k.scales;
        a.pfx_p[2] = pfx->v.codes;
        a.pfx_p[3] = pfx->v.scales;
        a.pfx_len = pfx->pfx_len;
    }
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    if (rows >= 4 && dim == 256 && G <= 8 && qsa_mpp_enabled() && qsa_mpp_ready()) {
        const size_t rows_pad = size_t((rows + 7) & ~7);
        const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
        if (auto qh_lease = qsa_mpp_store().ensure_leased(qh_b, stream)) {
            void* qh = qh_lease.ptr;
            const int n_splits = std::min(8, std::max(1, n_chunks));
            const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
            const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_s;
            float* part_l = part_m + ml_s;
            a.n[1] = n_splits;
            a.p[9] = part_acc;
            a.p[10] = part_m;
            a.p[11] = part_l;
            a.p[12] = nullptr;
            a.p[13] = qh;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                            : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                            4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
            }
            const void* rp[2] = {q, qh};
            const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sp[2] = {q_b, qh_b};
            run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                        {rp, 2, true, nullptr, mp, sp});

            const void* r1[18] = {
                a.p[0], a.p[1], a.p[2], a.p[3], a.p[4], a.p[5], a.p[6], a.p[7], a.p[8],
                a.p[9], a.p[10], a.p[11], a.p[12], a.p[13],
                a.pfx_p[0], a.pfx_p[1], a.pfx_p[2], a.pfx_p[3]
            };
            const gpu::metal::Access m1[18] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
            };
            const size_t s1[18] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                                   4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, 0ULL, qh_b,
                                   0ULL, 0ULL, 0ULL, 0ULL};
            const char* kunion = is_q8 ? "q4_qsa_attend_union_split_mpp_q8" : "q4_qsa_attend_union_split_mpp_f16";
            run_qsa_mpp(kunion, a, stream,
                        {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                        {r1, has_pfx ? 18u : 14u, true, nullptr, m1, s1});

            launch_merge(n_splits, part_acc, part_m, part_l, acc_s, ml_s);
            return true;
        }
    }

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = is_q8 ? (2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16))
                                    : (4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * q_b + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }
    const void* r1[16] = {
        a.p[0], a.p[1], a.p[2], a.p[3], a.p[4], a.p[5], a.p[6], a.p[7], a.p[8],
        a.p[9], a.p[10], a.p[11],
        a.pfx_p[0], a.pfx_p[1], a.pfx_p[2], a.pfx_p[3]
    };
    const gpu::metal::Access m1[16] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R
    };
    const size_t s1[16] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                           4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats,
                           0ULL, 0ULL, 0ULL, 0ULL};
    const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                               : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
    run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
        {r1, has_pfx ? 16u : 12u, true, nullptr, m1, s1});

    launch_merge(n_chunks, part_acc, part_m, part_l, acc_floats, ml_floats);
    return true;
}

void q4_qsa_attend_nvfp4_tc(bool on) {
    g_qsa_nvfp4_tc.store(on, std::memory_order_relaxed);
}

void q4_kv_store_nvfp4(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                       int n_kv, int head_dim, int64_t pos, int rows, void* stream, int ring,
                       int64_t prefix_len) {
    q4_kv_store_nvfp4_impl(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, pos, nullptr, rows, ring, stream, prefix_len);
}

void q4_kv_store_nvfp4_at(const float* k, const float* v, uint8_t* k_nvfp4, uint8_t* v_nvfp4,
                          int n_kv, int head_dim, const long long* at, int rows, int ring, void* stream,
                          int64_t prefix_len) {
    if (rows <= 0) return;
    if (!at) throw std::invalid_argument("q4_kv_store_nvfp4_at: null at");
    q4_kv_store_nvfp4_impl(k, v, k_nvfp4, v_nvfp4, n_kv, head_dim, 0, at, rows, ring, stream, prefix_len);
}

void q4_qsa_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                         const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                         float* out, float* part_buf, size_t part_floats,
                         int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                         const QsaKv2Seg* pfx) {
    if (rows <= 0) return;
    if (!q || !out || !sel_count || sel_cap < 0 || (sel_cap > 0 && !sel_ids))
        throw std::invalid_argument("q4_qsa_attend_nvfp4: null pointer or negative sel_cap");
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry");
    const int G = n_head / n_kv;
    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16)
        throw std::invalid_argument("q4_qsa_attend_nvfp4: unsupported head geometry");
    if (has_cow) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4)
            throw std::invalid_argument("q4_qsa_attend_nvfp4: null NVFP4 prefix pools");
    } else if (!k_nvfp4 || !v_nvfp4) {
        throw std::invalid_argument("q4_qsa_attend_nvfp4: null NVFP4 pools");
    }

    if (!has_cow && metal_qsa_a10_fast_enabled() &&
        q4_qsa_a10_attend_nvfp4_try(q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                                    nullptr, nullptr, out, nullptr, part_buf, part_floats,
                                    dim, n_head, n_kv, rows, scale, ring, stream)) {
        return;
    }

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.pfx_p[0] = has_cow ? pfx->k_nvfp4 : nullptr;
    a.pfx_p[2] = has_cow ? pfx->v_nvfp4 : nullptr;
    a.pfx_len = has_cow ? pfx->pfx_len : 0;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(std::max(sel_cap, 0));
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t pfx_b = has_cow ? size_t(pfx->pfx_len) * kv_nvfp4_bytes_per_row(n_kv, dim) : 0ULL;

    auto push_pack_hint = [&](size_t qh_b) {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_b) + uint64_t(qh_b), 0ULL});
        }
    };
    auto push_attn_hint = [&]() {
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t kv_b = 2ULL * uint64_t(std::max(sel_cap, 0)) * uint64_t(n_kv) *
                                  uint64_t(kv_nvfp4_bytes_per_head(dim));
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                        4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(std::max(sel_cap, 0)) *
                                            uint64_t(dim)});
        }
    };

    if (rows <= 16 && n_chunks > 0 && part_buf != nullptr) {
        if (rows >= 2 && dim == 256 && G <= 8 && gpu::metal::optimize() &&
            g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled() && qsa_mpp_ready()) {
            const int n_splits = std::min(8, std::max(1, n_chunks));
            const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
            const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
            if (part_floats >= acc_s + 2ULL * ml_s) {
                const size_t rows_pad = size_t((rows + 7) & ~7);
                const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
                if (auto qh_lease = qsa_mpp_store().ensure_leased(qh_b, stream)) {
                    void* qh = qh_lease.ptr;
                    float* part_acc = part_buf;
                    float* part_m = part_buf + acc_s;
                    float* part_l = part_m + ml_s;
                    a.n[1] = n_splits;
                    a.p[9] = part_acc;
                    a.p[10] = part_m;
                    a.p[11] = part_l;
                    a.p[12] = out;
                    a.p[13] = qh;

                    push_pack_hint(qh_b);
                    const void* rp[2] = {q, qh};
                    const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t sp[2] = {q_b, qh_b};
                    run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                                {rp, 2u, true, nullptr, mp, sp});

                    push_attn_hint();
                    const void* r1[11]{};
                    gpu::metal::Access m1[11]{};
                    size_t s1[11]{};
                    size_t nr1 = 0;
                    append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
                    append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
                    append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
                    if (has_cow) {
                        append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
                        append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
                    }
                    append_unique_ref(r1, m1, s1, nr1, sel_ids, gpu::metal::Access::R, ids_b);
                    append_unique_ref(r1, m1, s1, nr1, sel_count, gpu::metal::Access::R, cnt_b);
                    append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, 4ULL * acc_s);
                    append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, 4ULL * ml_s);
                    append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, 4ULL * ml_s);
                    append_unique_ref(r1, m1, s1, nr1, qh, gpu::metal::Access::R, qh_b);
                    run_qsa_mpp(has_cow ? "q4_qsa_attend_union_split_mpp_nvfp4_cow"
                                        : "q4_qsa_attend_union_split_mpp_nvfp4",
                                a, stream,
                                {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                                {r1, nr1, true, nullptr, m1, s1});

                    const void* r2[4] = {part_acc, part_m, part_l, out};
                    const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                      gpu::metal::Access::R, gpu::metal::Access::W};
                    const size_t s2[4] = {4ULL * acc_s, 4ULL * ml_s, 4ULL * ml_s, q_b};
                    run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                        {r2, 4u, true, nullptr, m2, s2});
                    return;
                }
            }
        }
        if (part_floats >= need_floats) {
            float* part_acc = part_buf;
            float* part_m = part_buf + acc_floats;
            float* part_l = part_m + ml_floats;
            a.p[9] = part_acc;
            a.p[10] = part_m;
            a.p[11] = part_l;
            a.p[12] = out;

            push_attn_hint();
            const void* r1[10]{};
            gpu::metal::Access m1[10]{};
            size_t s1[10]{};
            size_t nr1 = 0;
            append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
            append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
            append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
            if (has_cow) {
                append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
                append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
            }
            append_unique_ref(r1, m1, s1, nr1, sel_ids, gpu::metal::Access::R, ids_b);
            append_unique_ref(r1, m1, s1, nr1, sel_count, gpu::metal::Access::R, cnt_b);
            append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, 4ULL * acc_floats);
            append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, 4ULL * ml_floats);
            append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, 4ULL * ml_floats);
            const char* ksplit = has_cow
                ? ((G <= 8) ? "q4_qsa_attend_split_nvfp4_cow_8" : "q4_qsa_attend_split_nvfp4_cow_16")
                : ((G <= 8) ? "q4_qsa_attend_split_nvfp4_8" : "q4_qsa_attend_split_nvfp4_16");
            run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
                {r1, nr1, true, nullptr, m1, s1});

            const void* r2[4] = {part_acc, part_m, part_l, out};
            const gpu::metal::Access m2[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[4] = {4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats, q_b};
            run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 4u, true, nullptr, m2, s2});
            return;
        }
    }

    if (!has_cow && rows > 16 && dim == 256 && G <= 8 && gpu::metal::optimize() &&
        g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled() &&
        qsa_prefill_v3_enabled() && metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
        metal_detail::q4_qsa_attend_v3_nvfp4_raw(q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                                                 out, part_buf, part_floats, dim, n_head, n_kv, rows,
                                                 scale, ring, stream)) {
        return;
    }

    push_attn_hint();
    a.p[9] = out;
    const void* r[8]{};
    gpu::metal::Access m[8]{};
    size_t s[8]{};
    size_t nr = 0;
    append_unique_ref(r, m, s, nr, q, gpu::metal::Access::R, q_b);
    append_unique_ref(r, m, s, nr, k_nvfp4, gpu::metal::Access::R, 0ULL);
    append_unique_ref(r, m, s, nr, v_nvfp4, gpu::metal::Access::R, 0ULL);
    if (has_cow) {
        append_unique_ref(r, m, s, nr, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
        append_unique_ref(r, m, s, nr, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
    }
    if (sel_ids != nullptr && sel_cap > 0) {
        append_unique_ref(r, m, s, nr, sel_ids, gpu::metal::Access::R, ids_b);
    }
    append_unique_ref(r, m, s, nr, sel_count, gpu::metal::Access::R, cnt_b);
    append_unique_ref(r, m, s, nr, out, gpu::metal::Access::W, q_b);
    const bool use_mma = (dim == 256 && G <= 8 && gpu::metal::optimize() &&
                          g_qsa_nvfp4_tc.load(std::memory_order_relaxed));
    const char* kbatch = has_cow
        ? (use_mma ? "q4_qsa_attend_batch_mma_nvfp4_cow_8"
                   : (G <= 8 ? "q4_qsa_attend_batch_nvfp4_cow_8" : "q4_qsa_attend_batch_nvfp4_cow_16"))
        : (use_mma ? "q4_qsa_attend_batch_mma_nvfp4_8"
                   : (G <= 8 ? "q4_qsa_attend_batch_nvfp4_8" : "q4_qsa_attend_batch_nvfp4_16"));
    run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256,
        {r, nr, true, nullptr, m, s});
}

bool q4_qsa_attend_nvfp4_gated_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                   float* out, const float* qg, void* q8, float* part_buf, size_t part_floats,
                                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                                   const QsaKv2Seg* pfx) {
    if (!q4_metal_qsa_merge_gate_q8_enabled() || !gpu::metal::optimize()) return false;
    if (rows < 1 || rows > 16 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16) return false;
    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (!q || !sel_ids || !sel_count || !qg || !q8 || !part_buf) return false;
    if (has_cow) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4) return false;
    } else if (!k_nvfp4 || !v_nvfp4) {
        return false;
    }

    if (!has_cow && metal_qsa_a10_fast_enabled() &&
        q4_qsa_a10_attend_nvfp4_try(q, k_nvfp4, v_nvfp4, sel_ids, sel_cap, sel_count,
                                    qg, nullptr, out, q8, part_buf, part_floats,
                                    dim, n_head, n_kv, rows, scale, ring, stream)) {
        return true;
    }

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t qg_b = 2ULL * q_b;
    const size_t q8_b = q8_bytes(n_head * dim, rows);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t pfx_b = has_cow ? size_t(pfx->pfx_len) * kv_nvfp4_bytes_per_row(n_kv, dim) : 0ULL;

    auto launch_merge = [&](int chunks, float* part_acc, float* part_m, float* part_l,
                            size_t acc_f, size_t ml_f) {
        Q4Args am;
        am.p[9] = part_acc;
        am.p[10] = part_m;
        am.p[11] = part_l;
        am.p[12] = out;
        am.p[13] = qg;
        am.p[14] = q8;
        am.n[1] = chunks;
        am.n[2] = dim;
        am.n[3] = n_head;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        4ULL * (acc_f + 2ULL * ml_f) + qg_b + q8_b + (out ? q_b : 0ULL),
                                        3ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(dim)});
        }
        if (out != nullptr) {
            const void* r2[6] = {part_acc, part_m, part_l, out, qg, q8};
            const gpu::metal::Access m2[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[6] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, q_b, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 6u, true, nullptr, m2, s2});
        } else {
            const void* r2[5] = {part_acc, part_m, part_l, qg, q8};
            const gpu::metal::Access m2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t s2[5] = {4ULL * acc_f, 4ULL * ml_f, 4ULL * ml_f, qg_b, q8_b};
            run("q4_qsa_merge_gate_q8_kernel", am, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
                {r2, 5u, true, nullptr, m2, s2});
        }
    };

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t need_floats = acc_floats + 2ULL * ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.pfx_p[0] = has_cow ? pfx->k_nvfp4 : nullptr;
    a.pfx_p[2] = has_cow ? pfx->v_nvfp4 : nullptr;
    a.pfx_len = has_cow ? pfx->pfx_len : 0;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    if (rows >= 2 && dim == 256 && G <= 8 &&
        g_qsa_nvfp4_tc.load(std::memory_order_relaxed) && qsa_mpp_enabled() && qsa_mpp_ready()) {
        const int n_splits = std::min(8, std::max(1, n_chunks));
        const size_t acc_s = size_t(rows) * size_t(n_head) * size_t(n_splits) * size_t(dim);
        const size_t ml_s = size_t(rows) * size_t(n_head) * size_t(n_splits);
        if (part_floats >= acc_s + 2ULL * ml_s) {
            const size_t rows_pad = size_t((rows + 7) & ~7);
            const size_t qh_b = size_t(n_kv) * rows_pad * 8ULL * 256ULL * 2ULL;
            if (auto qh_lease = qsa_mpp_store().ensure_leased(qh_b, stream)) {
                void* qh = qh_lease.ptr;
                float* part_acc = part_buf;
                float* part_m = part_buf + acc_s;
                float* part_l = part_m + ml_s;
                a.n[1] = n_splits;
                a.p[9] = part_acc;
                a.p[10] = part_m;
                a.p[11] = part_l;
                a.p[12] = nullptr;
                a.p[13] = qh;

                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, uint64_t(q_b) + uint64_t(qh_b), 0ULL});
                }
                const void* rp[2] = {q, qh};
                const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sp[2] = {q_b, qh_b};
                run_qsa_mpp("q4_qsa_pack_q", a, stream, {uint32_t(n_kv), grid_div(size_t(rows), 8), 1}, 256,
                            {rp, 2u, true, nullptr, mp, sp});

                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    const uint64_t kv_b = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) *
                                          uint64_t(kv_nvfp4_bytes_per_head(dim));
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                                4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) *
                                                    uint64_t(dim)});
                }
                const void* r1[11]{};
                gpu::metal::Access m1[11]{};
                size_t s1[11]{};
                size_t nr1 = 0;
                append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
                append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
                append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
                if (has_cow) {
                    append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
                    append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
                }
                append_unique_ref(r1, m1, s1, nr1, sel_ids, gpu::metal::Access::R, ids_b);
                append_unique_ref(r1, m1, s1, nr1, sel_count, gpu::metal::Access::R, cnt_b);
                append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, 4ULL * acc_s);
                append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, 4ULL * ml_s);
                append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, 4ULL * ml_s);
                append_unique_ref(r1, m1, s1, nr1, qh, gpu::metal::Access::R, qh_b);
                run_qsa_mpp(has_cow ? "q4_qsa_attend_union_split_mpp_nvfp4_cow"
                                    : "q4_qsa_attend_union_split_mpp_nvfp4",
                            a, stream,
                            {uint32_t(n_kv), grid_div(size_t(rows), 4), uint32_t(n_splits)}, 256,
                            {r1, nr1, true, nullptr, m1, s1});

                launch_merge(n_splits, part_acc, part_m, part_l, acc_s, ml_s);
                return true;
            }
        }
    }

    if (part_floats < need_floats) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_b = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(kv_nvfp4_bytes_per_head(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
    }
    const void* r1[10]{};
    gpu::metal::Access m1[10]{};
    size_t s1[10]{};
    size_t nr1 = 0;
    append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
    append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
    append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
    if (has_cow) {
        append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
        append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
    }
    append_unique_ref(r1, m1, s1, nr1, sel_ids, gpu::metal::Access::R, ids_b);
    append_unique_ref(r1, m1, s1, nr1, sel_count, gpu::metal::Access::R, cnt_b);
    append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, 4ULL * acc_floats);
    append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, 4ULL * ml_floats);
    append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, 4ULL * ml_floats);
    const char* ksplit = has_cow
        ? ((G <= 8) ? "q4_qsa_attend_split_nvfp4_cow_8" : "q4_qsa_attend_split_nvfp4_cow_16")
        : ((G <= 8) ? "q4_qsa_attend_split_nvfp4_8" : "q4_qsa_attend_split_nvfp4_16");
    run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
        {r1, nr1, true, nullptr, m1, s1});

    launch_merge(n_chunks, part_acc, part_m, part_l, acc_floats, ml_floats);
    return true;
}

void q4_attend_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                     int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                     int dim, int n_head, int n_kv, float scale, void* stream,
                     bool whole, const long long* at, int room, int ring, float* ml_out,
                     const QsaKv2Seg* pfx) {
    if (rows <= 0) return;
    if (!q || !out)
        throw std::invalid_argument("q4_attend_nvfp4: null q or out");
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry");
    const int G = n_head / n_kv;
    const bool has_cow = (pfx != nullptr && pfx->pfx_len > 0);
    if (dim <= 0 || dim > 256 || (dim % kKvNvfp4Group) != 0 || G < 1 || G > 16)
        throw std::invalid_argument("q4_attend_nvfp4: unsupported head geometry");
    if (has_cow) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4)
            throw std::invalid_argument("q4_attend_nvfp4: null NVFP4 prefix pools");
    } else if (!k_nvfp4 || !v_nvfp4) {
        throw std::invalid_argument("q4_attend_nvfp4: null NVFP4 pools");
    }
    if (at && room < 1)
        throw std::invalid_argument("q4_attend_nvfp4: device position `at` requires room >= 1");

    const int64_t max_keys = at ? int64_t(room) : (pos + int64_t(rows));
    int keys_per_chunk = kQsaChunk;
    int n_chunks = 0;
    bool use_split = false;
    if (rows <= 16 && part_buf != nullptr && max_keys > 0) {
        while (keys_per_chunk <= 4096) {
            const int64_t nc = (max_keys + keys_per_chunk - 1) / keys_per_chunk;
            if (nc <= 65535) {
                const size_t need = size_t(rows) * size_t(n_head) * size_t(nc) * size_t(dim + 2);
                if (need <= part_floats) {
                    n_chunks = int(nc);
                    use_split = true;
                    break;
                }
            }
            keys_per_chunk <<= 1;
        }
    }

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ml_out_b = ml_out ? (8ULL * size_t(rows) * size_t(n_head)) : 0ULL;
    const size_t pfx_b = has_cow ? size_t(pfx->pfx_len) * kv_nvfp4_bytes_per_row(n_kv, dim) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_rows = uint64_t(std::max<int64_t>(max_keys, 0));
        const uint64_t kv_b = 2ULL * kv_rows * uint64_t(n_kv) * uint64_t(kv_nvfp4_bytes_per_head(dim));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_b,
                                    4ULL * uint64_t(rows) * uint64_t(n_head) * kv_rows * uint64_t(dim)});
    }

    Q4Args a;
    a.p[0] = q;
    a.p[1] = k_nvfp4;
    a.p[2] = v_nvfp4;
    a.p[7] = at;
    a.p[8] = ml_out;
    a.pfx_p[0] = has_cow ? pfx->k_nvfp4 : nullptr;
    a.pfx_p[2] = has_cow ? pfx->v_nvfp4 : nullptr;
    a.pfx_len = has_cow ? pfx->pfx_len : 0;
    a.pos = pos;
    a.n[0] = rows;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = whole ? 1 : 0;
    a.n[7] = keys_per_chunk;
    a.f[0] = scale;

    if (use_split) {
        const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
        const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        a.p[9] = part_acc;
        a.p[10] = part_m;
        a.p[11] = part_l;
        a.p[12] = out;

        const void* r1[9]{};
        gpu::metal::Access m1[9]{};
        size_t s1[9]{};
        size_t nr1 = 0;
        append_unique_ref(r1, m1, s1, nr1, q, gpu::metal::Access::R, q_b);
        append_unique_ref(r1, m1, s1, nr1, k_nvfp4, gpu::metal::Access::R, 0ULL);
        append_unique_ref(r1, m1, s1, nr1, v_nvfp4, gpu::metal::Access::R, 0ULL);
        if (has_cow) {
            append_unique_ref(r1, m1, s1, nr1, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
            append_unique_ref(r1, m1, s1, nr1, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
        }
        if (at != nullptr) {
            append_unique_ref(r1, m1, s1, nr1, at, gpu::metal::Access::R, 8ULL);
        }
        append_unique_ref(r1, m1, s1, nr1, part_acc, gpu::metal::Access::W, 4ULL * acc_floats);
        append_unique_ref(r1, m1, s1, nr1, part_m, gpu::metal::Access::W, 4ULL * ml_floats);
        append_unique_ref(r1, m1, s1, nr1, part_l, gpu::metal::Access::W, 4ULL * ml_floats);

        const char* ksplit = has_cow
            ? ((G <= 8) ? "q4_attend_nvfp4_split_cow_8" : "q4_attend_nvfp4_split_cow_16")
            : ((G <= 8) ? "q4_attend_nvfp4_split_8" : "q4_attend_nvfp4_split_16");
        run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256,
            {r1, nr1, true, nullptr, m1, s1});

        const void* r2[5]{};
        gpu::metal::Access m2[5]{};
        size_t s2[5]{};
        size_t nr2 = 0;
        r2[nr2] = part_acc; m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * acc_floats;
        r2[nr2] = part_m;   m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * ml_floats;
        r2[nr2] = part_l;   m2[nr2] = gpu::metal::Access::R; s2[nr2++] = 4ULL * ml_floats;
        r2[nr2] = out;      m2[nr2] = gpu::metal::Access::W; s2[nr2++] = q_b;
        if (ml_out != nullptr) {
            r2[nr2] = ml_out; m2[nr2] = gpu::metal::Access::W; s2[nr2++] = ml_out_b;
        }
        run("q4_attend_nvfp4_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1}, 256,
            {r2, nr2, true, nullptr, m2, s2});
        return;
    }

    a.p[9] = out;
    const void* r[8]{};
    gpu::metal::Access m[8]{};
    size_t s[8]{};
    size_t nr = 0;
    append_unique_ref(r, m, s, nr, q, gpu::metal::Access::R, q_b);
    append_unique_ref(r, m, s, nr, k_nvfp4, gpu::metal::Access::R, 0ULL);
    append_unique_ref(r, m, s, nr, v_nvfp4, gpu::metal::Access::R, 0ULL);
    if (has_cow) {
        append_unique_ref(r, m, s, nr, pfx->k_nvfp4, gpu::metal::Access::R, pfx_b);
        append_unique_ref(r, m, s, nr, pfx->v_nvfp4, gpu::metal::Access::R, pfx_b);
    }
    append_unique_ref(r, m, s, nr, out, gpu::metal::Access::W, q_b);
    if (at != nullptr) {
        append_unique_ref(r, m, s, nr, at, gpu::metal::Access::R, 8ULL);
    }
    if (ml_out != nullptr) {
        append_unique_ref(r, m, s, nr, ml_out, gpu::metal::Access::W, ml_out_b);
    }
    const bool use_mma = (dim == 256 && G <= 8 && !at && !ml_out && gpu::metal::optimize() &&
                          g_qsa_nvfp4_tc.load(std::memory_order_relaxed));
    const char* kbatch = has_cow
        ? (use_mma ? "q4_attend_nvfp4_batch_mma_cow_8"
                   : (G <= 8 ? "q4_attend_nvfp4_batch_cow_8" : "q4_attend_nvfp4_batch_cow_16"))
        : (use_mma ? "q4_attend_nvfp4_batch_mma_8"
                   : (G <= 8 ? "q4_attend_nvfp4_batch_8" : "q4_attend_nvfp4_batch_16"));
    run(kbatch, a, stream, {uint32_t(n_kv), uint32_t(rows), 1}, use_mma ? 128 : 256,
        {r, nr, true, nullptr, m, s});
}

// ---- 4. MTP (blk.40) Input Fusion & Split ----

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    Q4Args a;
    a.p[0] = e;
    a.p[1] = h;
    a.p[2] = w_enorm;
    a.p[3] = w_hnorm;
    a.p[4] = eh_in;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.f[0] = eps;

    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[5] = {4ULL * size_t(rows) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(n_embd),
                             4ULL * size_t(hc) * size_t(n_embd),
                             4ULL * size_t(rows) * size_t(hc) * size_t(2 * n_embd)};
    run("q4_mtp_eh_concat_kernel", a, stream, {uint32_t(rows * hc), 1, 1}, 256, {a.p, 5, true, nullptr, modes, sizes});
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0 || na + nb <= 0) return;
    Q4Args a;
    a.p[0] = in;
    a.p[1] = out_a;
    a.p[2] = out_b;
    a.n[0] = na;
    a.n[1] = nb;
    a.n[2] = rows;

    const size_t width = size_t(na) + size_t(nb);
    const size_t total = size_t(rows) * width;
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[3] = {4ULL * total, 4ULL * size_t(rows) * size_t(na), 4ULL * size_t(rows) * size_t(nb)};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, 8ULL * uint64_t(total), 0ULL});
    }
    const bool aligned16 = ((uintptr_t(in) | uintptr_t(out_a) | uintptr_t(out_b)) & 15u) == 0u;
    if (na >= 0 && nb >= 0 && (na & 3) == 0 && (nb & 3) == 0 && aligned16) {
        const size_t width4 = width >> 2;
        const uint32_t threads = width4 < 256 ? uint32_t(((width4 + 31) / 32) * 32) : 256u;
        run("q4_split_2d_vec4_kernel", a, stream, {grid_div(width4, threads), uint32_t(rows), 1}, threads,
            {a.p, 3, true, nullptr, modes, sizes});
        return;
    }
    run("q4_split_2d_kernel", a, stream, {grid_div(width, 256), uint32_t(rows), 1}, 256,
        {a.p, 3, true, nullptr, modes, sizes});
}

// ---- 5. Fused GDN Decode ----

namespace metal_detail {

void q4_gdn_conv_l2_gates_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                 const float* dt, const float* a_vec,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                 void* snap_past, size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_conv_l2_gates_launch: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    void* ovf1 = (snap_past && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = qkv_tmp;
    a.p[5] = alpha_tmp;
    a.p[6] = beta_tmp;
    a.p[7] = dt;
    a.p[8] = a_vec;
    a.p[13] = snap_past;
    a.p[14] = ovf1;
    a.stride = stride;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.n[5] = snap_fmt;
    a.snaps = snap_past ? snaps : 0u;
    a.f[0] = eps;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qg_b + qkv_b + past_b * 2ULL,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    const void* r1[11] = {qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a_vec, snap_past,
                          ovf1};
    const gpu::metal::Access m1[11] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                       gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W,
                                       gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
                                       gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t s1[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, gate_b, gate_b, head_b, head_b, 0ULL,
                           ovf1 ? 4ULL : 0ULL};
    run("q4_gdn_conv_l2_gates_kernel", a, stream, {uint32_t(conv_heads + 1), 1, 1}, uint32_t(s_dim),
        {r1, ovf1 ? 11u : (snap_past ? 10u : 9u), true, nullptr, m1, s1});
}

void q4_gdn_conv_l2_gates_ro_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                    const float* past, float* ro_raw_qkv, float* ro_qkv,
                                    float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_conv_l2_gates_ro_launch: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = ro_raw_qkv;
    a.p[5] = ro_qkv;
    a.p[6] = ro_alpha;
    a.p[7] = ro_beta;
    a.p[8] = dt;
    a.p[9] = a_vec;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.f[0] = eps;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * ab_b,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    const void* refs1[10] = {qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta, dt, a_vec};
    const gpu::metal::Access modes1[10] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes1[10] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, ab_b, ab_b, vh_b, vh_b};
    run("q4_gdn_conv_l2_gates_ro_kernel", a, stream, {uint32_t(conv_heads + 1), 1u, 1u}, uint32_t(s_dim),
        {refs1, 10u, true, nullptr, modes1, sizes1});
}

void q4_gdn_conv_l2_gates_ro_tree16_launch(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                           const float* past, float* ro_raw_qkv, float* ro_qkv,
                                           float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                           const PolyTreeSpec16* d_tree,
                                           int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 16)
        throw std::invalid_argument("q4_gdn_conv_l2_gates_ro_tree16_launch: requires s_dim==128 and rows<=16");
    if (!d_tree)
        throw std::invalid_argument("q4_gdn_conv_l2_gates_ro_tree16_launch: d_tree must be non-null");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = past;
    a.p[4] = ro_raw_qkv;
    a.p[5] = ro_qkv;
    a.p[6] = ro_alpha;
    a.p[7] = ro_beta;
    a.p[8] = dt;
    a.p[9] = a_vec;
    a.p[10] = d_tree;
    a.n[0] = s_dim;
    a.n[1] = k_heads;
    a.n[2] = v_heads;
    a.n[3] = rows;
    a.f[0] = eps;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + ba_b + cw_b + past_b + 2ULL * qkv_b + 2ULL * gate_b,
                                    10ULL * uint64_t(rows) * uint64_t(conv_dim)});
    }
    const gpu::metal::Access m1[11] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t s1[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, gate_b, gate_b, head_b, head_b,
                           sizeof(PolyTreeSpec16)};
    const uint32_t n_tg = (conv_heads >= 2 * k_heads + v_heads && v_heads > 0)
        ? uint32_t(conv_heads) : uint32_t(conv_heads + 1);
    run("q4_gdn_conv_l2_gates_ro_tree16_kernel", a, stream, {n_tg, 1u, 1u}, 128u,
        {a.p, 11u, true, nullptr, m1, s1});
}

}  // namespace metal_detail

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a_vec, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, void* snap_past, void* snap_state,
                         size_t stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf,
                         bool state_bf16) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;
    void* ovf2 = (snap_state && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;

    // 1) Conv4+SiLU + Q/K L2 norm + alpha/beta gates
    metal_detail::q4_gdn_conv_l2_gates_launch(qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp,
                                              dt, a_vec, s_dim, v_heads, k_heads, rows, eps, stream,
                                              snap_past, stride, snaps, snap_fmt, snap_ovf);

    Q4Args a;
    a.p[0] = qkv_gate;
    a.p[4] = qkv_tmp;
    a.p[5] = alpha_tmp;
    a.p[6] = beta_tmp;
    a.p[9] = state;
    a.p[10] = o_norm;
    a.p[11] = out;
    a.p[12] = out_xq;
    a.p[13] = snap_state;
    a.p[14] = ovf2;
    a.stride = stride;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.n[5] = snap_fmt;
    a.snaps = snap_state ? snaps : 0u;
    a.f[0] = eps;

    // 2) Register-resident state update (4 columns = 128 threads per TG)
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, state_b * 2ULL + qkv_b + out_b,
                                    6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[7] = {qkv_tmp, alpha_tmp, beta_tmp, state, out, snap_state, ovf2};
        const gpu::metal::Access m2[7] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W, gpu::metal::Access::W,
                                          gpu::metal::Access::RW};
        const size_t s2[7] = {qkv_b, gate_b, gate_b, state_b, out_b, 0ULL, ovf2 ? 4ULL : 0ULL};
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_128_kernel_bf16", a, stream, {uint32_t(v_heads * (s_dim / 4)), 1, 1}, 128,
                     {r2, ovf2 ? 7u : (snap_state ? 6u : 5u), true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_128_kernel", a, stream, {uint32_t(v_heads * (s_dim / 4)), 1, 1}, 128,
                {r2, ovf2 ? 7u : (snap_state ? 6u : 5u), true, nullptr, m2, s2});
        }
    }

    // 3) Per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, out_b * 2ULL + qg_b + xq_b,
                                    6ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    {
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1, 1}, uint32_t(s_dim),
            {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_gdn_decode_fused_seqs_64(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnMutSeqs& segs, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                                 const float* dt, const float* a_vec, const float* o_norm,
                                 float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream, size_t stride, bool state_bf16) {
    if (total_rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_64: requires s_dim == 128");
    const int n_seqs = segs.n;
    if (n_seqs < 1 || n_seqs > Q4GdnMutSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_64: requires 1..64 sequences");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_64: quantized path requires v_heads * s_dim % 32 == 0");

    for (int si = 0; si < n_seqs; ++si) {
        if (segs.first[si] < 0 || segs.rows[si] < 1 || segs.first[si] + segs.rows[si] > total_rows ||
            !segs.past[si] || !segs.state[si]) {
            throw std::invalid_argument("q4_gdn_decode_fused_seqs_64: invalid sequence span or state pointer");
        }
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;

    Q4GdnSeqsArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = qkv_tmp;
    a.p[4] = alpha_tmp;
    a.p[5] = beta_tmp;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    bool conv_has_snap = false;
    for (int si = 0; si < n_seqs; ++si) conv_has_snap = conv_has_snap || (segs.snap_past[si] != nullptr);
    void* conv_ovf = (conv_has_snap && segs.snap_fmt == 1) ? static_cast<void*>(segs.snap_ovf) : nullptr;
    a.p[9] = conv_ovf;
    a.stride = stride;
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = n_seqs;
    a.conv_dim = conv_dim;
    a.eps = eps;
    a.snap_fmt = segs.snap_fmt;

    // 1) Conv4+SiLU + Q/K L2 norm per sequence + alpha/beta gates
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = segs.past[si];
        a.snap[si] = segs.snap_past[si];
        a.first[si] = segs.first[si];
        a.rows[si] = segs.rows[si];
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + qkv_b + past_b * 2ULL * uint64_t(n_seqs),
                                    10ULL * uint64_t(total_rows) * uint64_t(conv_dim)});
    }
    {
        const void* r1[10 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        gpu::metal::Access m1[10 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        size_t s1[10 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r1[cnt] = ptr;
            m1[cnt] = acc;
            s1[cnt] = sz;
            ++cnt;
        };
        add(qkv_gate, gpu::metal::Access::R, qg_b);
        add(beta_alpha, gpu::metal::Access::R, ba_b);
        add(conv_w, gpu::metal::Access::R, cw_b);
        add(qkv_tmp, gpu::metal::Access::W, qkv_b);
        add(alpha_tmp, gpu::metal::Access::W, gate_b);
        add(beta_tmp, gpu::metal::Access::W, gate_b);
        add(dt, gpu::metal::Access::R, head_b);
        add(a_vec, gpu::metal::Access::R, head_b);
        for (int si = 0; si < n_seqs; ++si) add(segs.past[si], gpu::metal::Access::RW, past_b);
        const size_t snap_past_b = (segs.snap_fmt == 0 ? 4ULL : 2ULL) * size_t(conv_dim) * 3ULL;
        for (int si = 0; si < n_seqs; ++si)
            if (segs.snap_past[si]) add(segs.snap_past[si], gpu::metal::Access::W, snap_past_b);
        if (conv_ovf) add(conv_ovf, gpu::metal::Access::RW, 4ULL);
        run("q4_gdn_conv_l2_gates_seqs_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(n_seqs), 1}, uint32_t(s_dim),
            {r1, cnt, true, nullptr, m1, s1});
    }

    // 2) Register-resident state update per sequence (4 columns = 128 threads per TG)
    bool delta_has_snap = false;
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = segs.state[si];
        a.snap[si] = segs.snap_state[si];
        delta_has_snap = delta_has_snap || (segs.snap_state[si] != nullptr);
    }
    void* delta_ovf = (delta_has_snap && segs.snap_fmt == 1) ? static_cast<void*>(segs.snap_ovf) : nullptr;
    a.p[9] = delta_ovf;
    a.snap_fmt = segs.snap_fmt;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,
                                    state_b * 2ULL * uint64_t(n_seqs) + qkv_b + out_b,
                                    6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[6 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        gpu::metal::Access m2[6 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        size_t s2[6 + 2 * Q4GdnMutSeqs::kMaxSeqs]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r2[cnt] = ptr;
            m2[cnt] = acc;
            s2[cnt] = sz;
            ++cnt;
        };
        add(qkv_tmp, gpu::metal::Access::R, qkv_b);
        add(alpha_tmp, gpu::metal::Access::R, gate_b);
        add(beta_tmp, gpu::metal::Access::R, gate_b);
        add(out, gpu::metal::Access::W, out_b);
        for (int si = 0; si < n_seqs; ++si) add(segs.state[si], gpu::metal::Access::RW, state_b);
        const size_t snap_state_b =
            ((segs.snap_fmt == 0 && !state_bf16) ? 4ULL : 2ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
        for (int si = 0; si < n_seqs; ++si)
            if (segs.snap_state[si]) add(segs.snap_state[si], gpu::metal::Access::W, snap_state_b);
        if (delta_ovf) add(delta_ovf, gpu::metal::Access::RW, 4ULL);
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_128_seqs_kernel_bf16", a, stream,
                     {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1}, 128,
                     {r2, cnt, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_128_seqs_kernel", a, stream,
                {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1}, 128,
                {r2, cnt, true, nullptr, m2, s2});
        }
    }

    // 3) Reuse existing per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, out_b * 2ULL + qg_b + xq_b,
                                    6ULL * uint64_t(total_rows) * uint64_t(d_inner)});
    }
    {
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
            {uint32_t(total_rows * v_heads), 1, 1}, uint32_t(s_dim),
            {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_gdn_decode_fused_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                              const SeqStates& conv, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                              const float* dt, const float* a_vec, const SeqStates& delta, const float* o_norm,
                              float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int total_rows,
                              float eps, void* stream, size_t stride, bool state_bf16) {
    if (total_rows <= 0) return;
    const int n_seqs = conv.n;
    if (n_seqs < 1 || n_seqs > SeqStates::kMax || delta.n != n_seqs)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs: requires 1..32 sequences with matching conv/delta counts");
    Q4GdnMutSeqs segs;
    segs.n = n_seqs;
    segs.snap_fmt = conv.snap_fmt;
    segs.snap_ovf = conv.snap_ovf ? conv.snap_ovf : delta.snap_ovf;
    for (int si = 0; si < n_seqs; ++si) {
        if (conv.first[si] != delta.first[si] || conv.rows[si] != delta.rows[si])
            throw std::invalid_argument("q4_gdn_decode_fused_seqs: mismatched conv/delta sequence span");
        segs.first[si] = conv.first[si];
        segs.rows[si] = conv.rows[si];
        segs.past[si] = conv.state[si];
        segs.state[si] = delta.state[si];
        segs.snap_past[si] = conv.snap[si];
        segs.snap_state[si] = delta.snap[si];
    }
    q4_gdn_decode_fused_seqs_64(qkv_gate, beta_alpha, conv_w, segs, qkv_tmp, alpha_tmp, beta_tmp,
                                dt, a_vec, o_norm, out, out_xq, s_dim, v_heads, k_heads, total_rows,
                                eps, stream, stride, state_bf16);
}

void q4_shexp_gate_mul(const float* w_gate, const float* xn, float* fo, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    Q4Args a;
    a.p[0] = w_gate;
    a.p[1] = xn;
    a.p[2] = fo;
    a.n[0] = n_embd;
    const size_t w_b = 4ULL * size_t(n_embd);
    const size_t row_b = 4ULL * size_t(rows) * size_t(n_embd);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem, w_b + row_b * 3ULL,
                                    3ULL * uint64_t(rows) * uint64_t(n_embd)});
    }
    static const int m5_decode_env = [] {
        const char* v = std::getenv("STRATA_METAL_M5_DECODE");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    const bool m5_decode = m5_decode_env >= 0 ? (m5_decode_env != 0) : metal_detail::hw_topo().is_apple10;
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[3] = {w_b, row_b, row_b};
    const char* kname = (m5_decode && gpu::metal::optimize() && (n_embd & 3) == 0)
                            ? "q4_shexp_gate_mul_v4_kernel"
                            : "q4_shexp_gate_mul_kernel";
    run(kname, a, stream, {uint32_t(rows), 1, 1}, 256, {a.p, 3, true, nullptr, modes, sizes});
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* gr_xn, float* out, void* out_xq, unsigned* /*q8_cnt*/,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    metal_planar_q8_guard("q4_gr_up_gate_mean_quant", w_type, w_up);
    if (__builtin_expect(metal_planar_pack_registry_active(), 0)) {
        const auto fmt = metal_planar_pack_query(w_up);
        if (fmt == PlanarPackFormat::Q8_0_K8 || fmt == PlanarPackFormat::Q6_K_N8) return false;
    }
    if (rows <= 0 || rows > 64 || hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0) return false;
    if (!w_up || (!lo_f32 && !lo_xq) || !gr_xn || !out) return false;
    if (w_type != 14 && w_type != 8 && w_type != 12) return false;
    if (rows > 8) {
        const size_t lo_q8_row = q8_bytes(hc_lr, 1);
        const size_t out_xq_row = q8_bytes(n_embd, 1);
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int m = std::min(8, rows - r0);
            if (!q4_gr_up_gate_mean_quant(
                    w_type, w_up,
                    lo_xq ? (static_cast<const uint8_t*>(lo_xq) + size_t(r0) * lo_q8_row) : nullptr,
                    lo_f32 ? (lo_f32 + size_t(r0) * size_t(hc_lr)) : nullptr,
                    gr_xn + size_t(r0) * size_t(hc) * size_t(n_embd),
                    out + size_t(r0) * size_t(n_embd),
                    out_xq ? (static_cast<uint8_t*>(out_xq) + size_t(r0) * out_xq_row) : nullptr,
                    nullptr, n_embd, hc, hc_lr, m, stream)) {
                return false;
            }
        }
        return true;
    }
    const bool use_f32 = (lo_f32 != nullptr);

    const char* wname = nullptr;
    size_t row_bytes = 0;
    if (w_type == 14) {
        wname = "q6_K";
        row_bytes = 210ULL;
    } else if (w_type == 8) {
        wname = "q8_0";
        row_bytes = 8ULL * 34ULL;
    } else if (w_type == 12) {
        wname = "q4_K";
        row_bytes = 144ULL;
    } else {
        return false;
    }

    const char* rsuf = (rows == 1) ? "_r1_" : ((rows == 2) ? "_r2_" : ((rows <= 4) ? "_r4_" : "_r8_"));
    const std::string kname = std::string("q4_gr_up_") + wname + rsuf + (out_xq ? "1" : "0");

    Q4Args a;
    a.p[0] = w_up;
    a.p[1] = use_f32 ? static_cast<const void*>(lo_f32) : lo_xq;
    a.p[2] = gr_xn;
    a.p[3] = out;
    a.p[4] = out_xq;
    a.n[0] = n_embd;
    a.n[1] = hc;
    a.n[2] = hc_lr;
    a.n[3] = rows;
    a.n[4] = use_f32 ? 1 : 0;

    const size_t w_b = row_bytes * size_t(hc) * size_t(n_embd);
    const size_t lo_b = use_f32 ? (4ULL * size_t(rows) * size_t(hc_lr)) : q8_bytes(hc_lr, rows);
    const size_t xn_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t xq_b = out_xq ? q8_bytes(n_embd, rows) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + lo_b + xn_b + out_b + xq_b,
                                    2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr)});
    }
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {w_b, lo_b, xn_b, out_b, xq_b};
    run(kname.c_str(), a, stream, {uint32_t(n_embd / 32), 1, 1}, 256,
        {a.p, out_xq ? 5u : 4u, true, nullptr, modes, sizes});
    return true;
}

bool q4_gr_up_gate_mean_quant(const void* w_up, int w_type, const void* lo_q8, const float* gr_xn,
                              float* out, void* out_xq, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    return q4_gr_up_gate_mean_quant(w_type, w_up, lo_q8, nullptr, gr_xn, out, out_xq, nullptr,
                                    n_embd, hc, hc_lr, rows, stream);
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* /*xn_f32*/,
                           float* lo, void* lo_xq, float* inject, unsigned* /*q8_cnt*/,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    metal_planar_q8_guard("q4_gr_down_silu_quant", w_type, w);
    if (__builtin_expect(metal_planar_pack_registry_active(), 0)) {
        const auto fmt = metal_planar_pack_query(w);
        if (fmt == PlanarPackFormat::Q8_0_K8 || fmt == PlanarPackFormat::Q6_K_N8) return false;
    }
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0 || hc_dim <= 0)
        return false;
    if (!w || !xn_xq || !lo) return false;
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;

    const char* wname = nullptr;
    size_t row_bytes = 0;
    if (w_type == 8) {
        if ((hc_dim % 32) != 0) return false;
        wname = "q8_0";
        row_bytes = size_t(hc_dim >> 5) * 34ULL;
    } else if (w_type == 12) {
        if ((hc_dim % 256) != 0) return false;
        wname = "q4_K";
        row_bytes = size_t(hc_dim >> 8) * 144ULL;
    } else if (w_type == 14) {
        if ((hc_dim % 256) != 0) return false;
        wname = "q6_K";
        row_bytes = size_t(hc_dim >> 8) * 210ULL;
    } else {
        return false;
    }

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const char* rsuf = (rows == 1) ? "_r1" : ((rows == 2) ? "_r2" : ((rows <= 4) ? "_r4" : "_r8"));
    const std::string kname = std::string("q4_gr_down_") + wname + rsuf;

    Q4Args a;
    a.p[0] = w;
    a.p[1] = xn_xq;
    a.p[2] = lo;
    a.p[3] = lo_xq;
    a.p[4] = has_inject ? inject : nullptr;
    a.n[0] = hc_dim;
    a.n[1] = hc_lr;
    a.n[2] = hc;
    a.n[3] = rows;
    a.n[4] = n_out;

    const size_t w_b = row_bytes * size_t(n_out);
    const size_t xn_b = q8_bytes(hc_dim, rows);
    const size_t lo_b = 4ULL * size_t(rows) * size_t(hc_lr);
    const size_t inj_b = (has_inject && inject) ? 4ULL * size_t(rows) * size_t(hc) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, w_b + xn_b + lo_b + inj_b,
                                    2ULL * uint64_t(rows) * uint64_t(n_out) * uint64_t(hc_dim)});
    }
    const void* refs[4] = {w, xn_xq, lo, (has_inject && inject) ? inject : nullptr};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[4] = {w_b, xn_b, lo_b, inj_b};
    run(kname.c_str(), a, stream, {grid_div(size_t(n_out), 2u), 1, 1}, 128,
        {refs, (has_inject && inject) ? 4u : 3u, true, nullptr, modes, sizes});

    if (lo_xq != nullptr) {
        const size_t lo_xq_b = q8_bytes(hc_lr, rows);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, lo_b + lo_xq_b,
                                        2ULL * uint64_t(rows) * uint64_t(hc_lr)});
        }
        const void* qrefs[2] = {lo, lo_xq};
        const gpu::metal::Access qmodes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t qsizes[2] = {lo_b, lo_xq_b};
        run("q4_gr_lo_q8_kernel", a, stream, {uint32_t(rows), 1, 1}, 256,
            {qrefs, 2u, true, nullptr, qmodes, qsizes});
    }
    return true;
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner <= 0 || (d_inner % 32) != 0)
        throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    Q4Args a;
    a.p[0] = att;
    a.p[1] = qg;
    a.p[2] = q8;
    a.n[0] = head_dim;
    a.n[1] = n_head;

    const size_t att_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t qg_b = 8ULL * size_t(rows) * size_t(d_inner);
    const size_t q8_b = q8_bytes(d_inner, rows);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, att_b * 2ULL + q8_b,
                                    3ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    const gpu::metal::Access modes[3] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[3] = {att_b, qg_b, q8_b};
    run("q4_mul_sigmoid_q8_1_kernel", a, stream, {grid_div(size_t(d_inner), 256), uint32_t(rows), 1}, 256,
        {a.p, 3u, true, nullptr, modes, sizes});
}

namespace {

bool fused_down_type_info(int w_type, int n_embd, int hc, const char*& name, size_t& row_bytes) noexcept {
    const int hc_dim = hc * n_embd;
    if (w_type == 12) {
        if ((n_embd % 256) != 0) return false;
        name = "q4_K";
        row_bytes = size_t(hc_dim >> 8) * 144ULL;
        return true;
    }
    if (w_type == 8) {
        if ((n_embd % 32) != 0) return false;
        name = "q8_0";
        row_bytes = size_t(hc_dim >> 5) * 34ULL;
        return true;
    }
    if (w_type == 14) {
        if ((n_embd % 256) != 0) return false;
        name = "q6_K";
        row_bytes = size_t(hc_dim >> 8) * 210ULL;
        return true;
    }
    if (w_type == 30) {
        if ((n_embd % 32) != 0) return false;
        name = "bf16";
        row_bytes = size_t(hc_dim) * 2ULL;
        return true;
    }
    if (w_type == 1) {
        if ((n_embd % 32) != 0) return false;
        name = "f16";
        row_bytes = size_t(hc_dim) * 2ULL;
        return true;
    }
    return false;
}

bool fused_up_type_info(int w_type, int hc_lr, const char*& name, size_t& row_bytes) noexcept {
    if (hc_lr != 256) return false;
    if (w_type == 12) {
        name = "q4_K";
        row_bytes = 144ULL;
        return true;
    }
    if (w_type == 8) {
        name = "q8_0";
        row_bytes = 8ULL * 34ULL;
        return true;
    }
    if (w_type == 14) {
        name = "q6_K";
        row_bytes = 210ULL;
        return true;
    }
    if (w_type == 30) {
        name = "bf16";
        row_bytes = 256ULL * 2ULL;
        return true;
    }
    if (w_type == 1) {
        name = "f16";
        row_bytes = 256ULL * 2ULL;
        return true;
    }
    return false;
}

}  // namespace

bool q4_metal_gr_fused_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_GR_FUSED");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

bool q4_metal_parallel_waves_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_PARALLEL_WAVES");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

bool q4_metal_fused_epilogue_enabled() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_METAL_FUSED_EPILOGUE");
        if (v != nullptr && *v) return std::strcmp(v, "1") == 0 ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
}

namespace {
std::atomic<int> g_gr_v2_override{-1};
std::atomic<int> g_qsa_topk_small_override{-1};
std::atomic<int> g_qsa_merge_gate_q8_override{-1};
std::atomic<int> g_qsa_topk_decode_par_override{-1};
std::atomic<int> g_qsa_decode_u16_override{-1};
}  // namespace

void set_gr_v2_for_test(int mode) noexcept { g_gr_v2_override.store(mode, std::memory_order_release); }
void set_qsa_topk_small_for_test(int mode) noexcept {
    g_qsa_topk_small_override.store(mode, std::memory_order_release);
}
void set_qsa_merge_gate_q8_for_test(int mode) noexcept {
    g_qsa_merge_gate_q8_override.store(mode, std::memory_order_release);
}
void set_qsa_topk_decode_par_for_test(int mode) noexcept {
    g_qsa_topk_decode_par_override.store(mode, std::memory_order_release);
}
void set_qsa_decode_u16_for_test(int mode) noexcept {
    g_qsa_decode_u16_override.store(mode, std::memory_order_release);
}

bool q4_metal_gr_v2_enabled() noexcept {
    const int ov = g_gr_v2_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_GR_V2");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

bool q4_metal_qsa_topk_small_enabled() noexcept {
    const int ov = g_qsa_topk_small_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_SMALL");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

bool q4_metal_qsa_merge_gate_q8_enabled() noexcept {
    const int ov = g_qsa_merge_gate_q8_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_MERGE_GATE_Q8");
    if (env >= 0) return env != 0;
    return metal_detail::metal_autotune_enabled() && metal_detail::metal_m5_decode_enabled();
}

bool q4_metal_qsa_topk_decode_par_enabled() noexcept {
    if (!gpu::metal::optimize()) return false;
    const int ov = g_qsa_topk_decode_par_override.load(std::memory_order_acquire);
    if (__builtin_expect(ov >= 0, 0)) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_DECODE_PAR");
    return env == 1;
}

bool q4_metal_qsa_decode_u16_enabled() noexcept {
    if (!gpu::metal::optimize() || !metal_detail::hw_topo().is_apple10 || !qsa_mpp_enabled()) return false;
    const int ov = g_qsa_decode_u16_override.load(std::memory_order_acquire);
    bool on = false;
    if (__builtin_expect(ov >= 0, 0)) {
        on = (ov != 0);
    } else {
        static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_DECODE_U16");
        on = (env == 1);
    }
    if (!on) return false;
    return qsa_mpp_ready() && qsa_decode_u16_ready();
}

Q4GrFusedScratch q4_gr_fused_scratch_size(int n_embd, int hc, int hc_lr, int max_rows) noexcept {
    Q4GrFusedScratch s{};
    if (n_embd <= 0 || (n_embd % 32) != 0 || hc != 4 || hc_lr != 256 || max_rows < 1 || max_rows > 8)
        return s;
    const size_t chunk = size_t(std::min(max_rows, 4));
    s.part_floats = chunk * size_t(hc_lr + hc) * size_t(hc);
    s.ssg_floats = chunk * size_t(hc);
    return s;
}

bool q4_gr_fused_read(int w_down_type, const void* w_down,
                      int w_inj_type, const void* w_inj,
                      bool has_inject,
                      int w_up_type, const void* w_up,
                      float* r_io,
                      const float* block_out,
                      const float* prev_inject,
                      const float* w_norm,
                      float* out_mixed,
                      void* out_xq,
                      float* out_inj,
                      float* part_buf,
                      float* ssg_buf,
                      int n_embd, int hc, int hc_lr, int rows, float eps,
                      void* stream,
                      const Q4GrMoeCombine* moe_combine) {
    metal_planar_q8_guard("q4_gr_fused_read(w_down)", w_down_type, w_down);
    if (w_inj) metal_planar_q8_guard("q4_gr_fused_read(w_inj)", w_inj_type, w_inj);
    metal_planar_q8_guard("q4_gr_fused_read(w_up)", w_up_type, w_up);
    if (__builtin_expect(metal_planar_pack_registry_active(), 0)) {
        auto is_packed_tile = [](const void* ptr) noexcept {
            if (!ptr) return false;
            const auto fmt = metal_planar_pack_query(ptr);
            return fmt == PlanarPackFormat::Q8_0_K8 || fmt == PlanarPackFormat::Q6_K_N8;
        };
        if (is_packed_tile(w_down) || is_packed_tile(w_inj) || is_packed_tile(w_up)) return false;
    }

    if (rows < 1 || rows > 64 || hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0)
        return false;
    if (rows > 8) {
        if (moe_combine != nullptr) return false;
        const size_t xq_row_b = out_xq ? (size_t(n_embd >> 5) * 36ULL) : 0ULL;
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int m = std::min(8, rows - r0);
            if (!q4_gr_fused_read(w_down_type, w_down, w_inj_type, w_inj, has_inject, w_up_type, w_up,
                                  r_io + size_t(r0) * size_t(hc) * size_t(n_embd),
                                  block_out ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr,
                                  prev_inject ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr,
                                  w_norm,
                                  out_mixed + size_t(r0) * size_t(n_embd),
                                  out_xq ? (static_cast<uint8_t*>(out_xq) + size_t(r0) * xq_row_b) : nullptr,
                                  out_inj ? (out_inj + size_t(r0) * size_t(hc)) : nullptr,
                                  part_buf, ssg_buf, n_embd, hc, hc_lr, m, eps, stream, nullptr)) {
                return false;
            }
        }
        return true;
    }
    if (!w_down || !w_up || !r_io || !w_norm || !out_mixed || !part_buf || !ssg_buf)
        return false;
    if ((block_out != nullptr) != (prev_inject != nullptr))
        return false;

    const bool apply = (block_out != nullptr);
    const bool do_combine = (moe_combine != nullptr);
    if (do_combine) {
        if (!apply || rows != 1 || !moe_combine->sh_fo || !moe_combine->sg || !moe_combine->moe_d ||
            !moe_combine->moe_w || moe_combine->n_used <= 0 || moe_combine->sh_fo == block_out)
            return false;
    }
    const bool need_inj = has_inject && (out_inj != nullptr);
    const void* eff_w_inj = need_inj ? w_inj : nullptr;
    float* eff_out_inj = need_inj ? out_inj : nullptr;

    if (apply && need_inj && eff_out_inj == prev_inject) return false;
    if (part_buf == ssg_buf) return false;
    if (out_mixed == r_io || (apply && (out_mixed == block_out || r_io == block_out))) return false;

    const char* down_name = nullptr;
    size_t down_row_bytes = 0;
    if (!fused_down_type_info(w_down_type, n_embd, hc, down_name, down_row_bytes))
        return false;

    const char* inj_name = nullptr;
    size_t inj_row_bytes = 0;
    if (eff_w_inj != nullptr && !fused_down_type_info(w_inj_type, n_embd, hc, inj_name, inj_row_bytes))
        return false;

    const char* up_name = nullptr;
    size_t up_row_bytes = 0;
    if (!fused_up_type_info(w_up_type, hc_lr, up_name, up_row_bytes))
        return false;

    // Dynamic threadgroup memory for Kernel 1: chunk_rows * n_embd * sizeof(half) + 64 B s_part <= 32 KiB.
    // Cap chunk size dynamically so larger n_embd (e.g. 4096 -> max_chunk=3) still succeeds for rows=1..8.
    const size_t row_tg_bytes = size_t(n_embd) * sizeof(uint16_t);
    const int tg_max_rows = int((32768ULL - 64ULL) / row_tg_bytes);
    if (tg_max_rows < 1)
        return false;
    const int max_chunk = std::min({rows, 4, tg_max_rows});

    const int n_out = need_inj ? (hc_lr + hc) : hc_lr;
    const size_t wn_b = 4ULL * size_t(hc) * size_t(n_embd);
    const size_t up_b = up_row_bytes * size_t(hc) * size_t(n_embd);
    const char* asuf = do_combine ? "_a1_mc" : (apply ? "_a1" : "_a0");
    const bool sep_diff_type = (eff_w_inj != nullptr && w_inj_type != w_down_type);

    // Persistent per-stream Metal GR staging scratch keyed by stream pointer so concurrent
    // streams never alias xn_f/xn_h/lo_buf/part/ssg. Never frees grown old pointers so
    // Metal Graph / ICB captured gpuAddress pointers stay valid forever.
    struct GrStageScratch {
        struct Slot {
            void* base = nullptr;
            size_t cap = 0;
        };
        std::mutex mu;
        std::unordered_map<void*, Slot> slots;
        void* ensure(void* st, size_t need) {
            std::lock_guard<std::mutex> lock(mu);
            Slot& sl = slots[st];
            if (sl.base && sl.cap >= need) return sl.base;
            const size_t alloc_b = std::max<size_t>(need, 512ULL * 1024ULL);
            void* p = nullptr;
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) return nullptr;
            // Intentionally keep old pointer if ever grown to avoid invalidating any prior graph.
            sl.base = p;
            sl.cap = alloc_b;
            return sl.base;
        }
    };
    static GrStageScratch g_gr_stage;

    // GR V2 (Q8_0, strictly rows == 1 && !do_combine):
    // - Kernel 2A (q4_gr_norm_stage_f_{a0,a1}): single-pass in-place residual + RMSNorm -> FP32 xn_f.
    // - Kernel 2B (q4_gr_down_q8_0_direct_r1): 260-TG zero-tail 2-block pipelined down(+inject) -> lo_buf + out_inj.
    // - Kernel 2C (q4_gr_up_q8_0_v2_r1_{0,1}): 64-TG x 512-thread 4-stream-parallel 2-block pipelined up -> out_mixed (+Q8_1).
    const bool want_gr_v2 = q4_metal_gr_v2_enabled() && gpu::metal::optimize() &&
                            rows == 1 && !do_combine && hc == 4 && hc_lr == 256 &&
                            (n_embd % 256) == 0 && w_down_type == 8 && w_up_type == 8 &&
                            (!eff_w_inj || w_inj_type == 8);
    if (want_gr_v2) {
        const size_t xn_bytes = size_t(hc) * size_t(n_embd) * sizeof(float);
        const size_t lo_off = (xn_bytes + 255u) & ~size_t(255u);
        const size_t lo_bytes = size_t(hc_lr) * sizeof(float);
        if (void* stage_base = g_gr_stage.ensure(stream, lo_off + lo_bytes + 256u)) {
            float* xn_f = reinterpret_cast<float*>(stage_base);
            float* lo_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + lo_off);

            const size_t r_b = 4ULL * size_t(hc) * size_t(n_embd);
            const size_t bo_b = apply ? (4ULL * size_t(n_embd)) : 0ULL;
            const size_t inj_b = 4ULL * size_t(hc);
            const size_t out_b = 4ULL * size_t(n_embd);
            const size_t xq_b = out_xq ? q8_bytes(n_embd, 1) : 0ULL;

            // Kernel 2A
            Q4Args an;
            an.p[0] = r_io;
            an.p[1] = block_out;
            an.p[2] = apply ? prev_inject : nullptr;
            an.p[3] = w_norm;
            an.p[4] = xn_f;
            an.n[0] = n_embd;
            an.f[0] = eps;
            if (apply) {
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                                2ULL * r_b + bo_b + inj_b + wn_b + xn_bytes,
                                                6ULL * uint64_t(hc) * uint64_t(n_embd)});
                }
                const void* refsn[5] = {r_io, block_out, prev_inject, w_norm, xn_f};
                const gpu::metal::Access modesn[5] = {
                    gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R,  gpu::metal::Access::W};
                const size_t sizesn[5] = {r_b, bo_b, inj_b, wn_b, xn_bytes};
                run("q4_gr_norm_stage_f_a1", an, stream, {1u, 4u, 1u}, 256u,
                    {refsn, 5u, true, nullptr, modesn, sizesn});
            } else {
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                                r_b + wn_b + xn_bytes,
                                                4ULL * uint64_t(hc) * uint64_t(n_embd)});
                }
                const void* refsn[3] = {r_io, w_norm, xn_f};
                const gpu::metal::Access modesn[3] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t sizesn[3] = {r_b, wn_b, xn_bytes};
                run("q4_gr_norm_stage_f_a0", an, stream, {1u, 4u, 1u}, 256u,
                    {refsn, 3u, true, nullptr, modesn, sizesn});
            }

            // Kernel 2B
            const size_t w0_b = down_row_bytes * size_t(eff_w_inj ? hc_lr : n_out);
            const size_t w1_b = eff_w_inj ? (inj_row_bytes * size_t(hc)) : 0ULL;
            Q4Args ad;
            ad.p[0] = w_down;
            ad.p[1] = eff_w_inj;
            ad.p[2] = xn_f;
            ad.p[3] = lo_buf;
            ad.p[4] = eff_out_inj;
            ad.n[0] = n_embd;
            ad.n[2] = hc_lr;
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                            w0_b + w1_b + xn_bytes + lo_bytes + (need_inj ? inj_b : 0ULL),
                                            2ULL * uint64_t(n_out) * uint64_t(hc) * uint64_t(n_embd)});
            }
            const gpu::metal::Access modesd[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesd[5] = {w0_b, w1_b, xn_bytes, lo_bytes, need_inj ? inj_b : 0ULL};
            run("q4_gr_down_q8_0_direct_r1", ad, stream, {uint32_t(n_out), 1u, 1u}, 128u,
                {ad.p, need_inj ? 5u : 4u, true, nullptr, modesd, sizesd});

            // Kernel 2C
            Q4Args au;
            au.p[0] = w_up;
            au.p[1] = lo_buf;
            au.p[2] = xn_f;
            au.p[3] = out_mixed;
            au.p[4] = out_xq;
            au.n[0] = n_embd;
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                            up_b + lo_bytes + xn_bytes + out_b + xq_b,
                                            2ULL * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr)});
            }
            const gpu::metal::Access modesu[5] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesu[5] = {up_b, lo_bytes, xn_bytes, out_b, xq_b};
            run(out_xq ? "q4_gr_up_q8_0_v2_r1_1" : "q4_gr_up_q8_0_v2_r1_0", au, stream,
                {uint32_t(n_embd / 32), 1u, 1u}, 512u,
                {au.p, out_xq ? 5u : 4u, true, nullptr, modesu, sizesu});
            return true;
        }
    }

    // Single-pass decoupled norm + coalesced Q8_0 GR down/up fast path on Apple10+:
    if (rows >= 5 && rows <= 8 && !do_combine && (n_embd % 256) == 0 && w_down_type == 8 &&
        (w_up_type == 8 || w_up_type == 12 || w_up_type == 14) && gpu::metal::optimize()) {
        const size_t xn_bytes = size_t(rows) * size_t(hc) * size_t(n_embd) * sizeof(uint16_t);
        const size_t part_b = 4ULL * size_t(rows) * size_t(n_out) * size_t(hc);
        const size_t ssg_b = 4ULL * size_t(rows) * size_t(hc);
        const size_t xn_off = 0;
        const size_t part_off = (xn_bytes + 255u) & ~size_t(255u);
        const size_t ssg_off = (part_off + part_b + 255u) & ~size_t(255u);
        if (void* stage_base = g_gr_stage.ensure(stream, ssg_off + ssg_b + 256u)) {
            void* xn_h = static_cast<uint8_t*>(stage_base) + xn_off;
            float* part_r8 = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + part_off);
            float* ssg_r8 = reinterpret_cast<float*>(static_cast<uint8_t*>(stage_base) + ssg_off);

            const size_t r_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
            const size_t bo_b = apply ? (4ULL * size_t(rows) * size_t(n_embd)) : 0ULL;
            const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
            const size_t out_b = 4ULL * size_t(rows) * size_t(n_embd);
            const size_t xq_b = out_xq ? q8_bytes(n_embd, rows) : 0ULL;

            Q4Args an;
            an.p[0] = r_io;
            an.p[1] = block_out;
            an.p[2] = prev_inject;
            an.p[3] = w_norm;
            an.p[4] = xn_h;
            an.p[5] = ssg_r8;
            an.n[0] = n_embd;
            an.f[0] = eps;
            const void* refsn[6] = {r_io, block_out, prev_inject, w_norm, xn_h, ssg_r8};
            const gpu::metal::Access modesn[6] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizesn[6] = {r_b, bo_b, apply ? inj_b : 0ULL, wn_b, xn_bytes, ssg_b};
            run(apply ? "q4_gr_norm_stage_h_a1" : "q4_gr_norm_stage_h_a0", an, stream, {uint32_t(rows), 4u, 1u}, 128u,
                {refsn, 6u, true, nullptr, modesn, sizesn});

            const void* wp1 = sep_diff_type ? nullptr : eff_w_inj;
            const int n_rows_down = sep_diff_type ? hc_lr : n_out;
            const size_t w0_b = down_row_bytes * size_t(wp1 ? hc_lr : n_rows_down);
            const size_t w1_b = wp1 ? (down_row_bytes * size_t(hc)) : 0ULL;

            Q4Args a;
            a.p[0] = w_down;
            a.p[1] = wp1;
            a.p[2] = xn_h;
            a.p[6] = part_r8;
            a.n[0] = n_embd;
            a.n[1] = hc;
            a.n[2] = hc_lr;
            a.n[3] = rows;
            a.n[4] = n_out;
            a.n[5] = 0;
            a.n[6] = n_rows_down;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = w0_b + w1_b + xn_bytes + part_b;
                const uint64_t flops = 2ULL * uint64_t(rows) * uint64_t(n_rows_down) * uint64_t(hc) * uint64_t(n_embd);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs[7] = {w_down, wp1, xn_h, nullptr, nullptr, nullptr, part_r8};
            const gpu::metal::Access modes[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sizes[7] = {w0_b, w1_b, xn_bytes, 0ULL, 0ULL, 0ULL, part_b};
            if (rows == 1) {
                run("q4_gr_down_q8_0_r1_staged", a, stream, {uint32_t(n_rows_down), 4u, 1u}, 32u,
                    {refs, 7u, true, nullptr, modes, sizes});
            } else {
                run("q4_gr_down_q8_0_r8_staged", a, stream, {uint32_t(n_rows_down), 4u, 1u}, 32u,
                    {refs, 7u, true, nullptr, modes, sizes});
            }

            if (sep_diff_type) {
                const int inj_chunk = std::min({rows, 4, tg_max_rows});
                const gpu::metal::Access modes_i[8] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                for (int r0 = 0; r0 < rows; r0 += inj_chunk) {
                    const int m = std::min(inj_chunk, rows - r0);
                    const char* rsuf = (m == 1) ? "_r1" : ((m == 2) ? "_r2" : "_r4");
                    const std::string ki = std::string("q4_gr_fused_down_") + inj_name + rsuf + asuf;
                    float* r_ch = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
                    const float* bo_ch = apply ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
                    const float* pinj_ch = apply ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr;
                    float* part_ch = part_r8 + size_t(r0) * size_t(n_out) * size_t(hc);
                    Q4Args ai;
                    ai.p[0] = eff_w_inj; ai.p[1] = nullptr; ai.p[2] = r_ch; ai.p[3] = bo_ch;
                    ai.p[4] = pinj_ch; ai.p[5] = w_norm; ai.p[6] = part_ch; ai.p[7] = nullptr;
                    ai.n[0] = n_embd; ai.n[1] = hc; ai.n[2] = hc_lr; ai.n[3] = m;
                    ai.n[4] = n_out; ai.n[5] = hc_lr; ai.n[6] = hc; ai.n[7] = 0;
                    ai.f[0] = eps;
                    const size_t wi_b = inj_row_bytes * size_t(hc);
                    const size_t rc_b = 4ULL * size_t(m) * size_t(hc) * size_t(n_embd);
                    const size_t boc_b = apply ? (4ULL * size_t(m) * size_t(n_embd)) : 0ULL;
                    const size_t injc_b = 4ULL * size_t(m) * size_t(hc);
                    const size_t partc_b = 4ULL * size_t(m) * size_t(n_out) * size_t(hc);
                    const void* rfi[8] = {eff_w_inj, nullptr, r_ch, bo_ch, pinj_ch, w_norm, part_ch, nullptr};
                    const size_t szi[8] = {wi_b, 0ULL, rc_b, boc_b, apply ? injc_b : 0ULL, wn_b, partc_b, 0ULL};
                    run(ki.c_str(), ai, stream, {grid_div(size_t(hc), 8u), 4u, 1u}, 128u,
                        {rfi, 8u, true, nullptr, modes_i, szi}, size_t(m) * size_t(n_embd) * sizeof(uint16_t));
                }
            }

            const std::string kname2 = std::string("q4_gr_fused_up_") + up_name + "_r8_mma" + (out_xq ? "_1" : "_0");
            Q4Args a2;
            a2.p[0] = w_up;
            a2.p[1] = part_r8;
            a2.p[2] = ssg_r8;
            a2.p[3] = r_io;
            a2.p[4] = block_out;
            a2.p[5] = prev_inject;
            a2.p[6] = w_norm;
            a2.p[7] = out_mixed;
            a2.p[8] = out_xq;
            a2.p[9] = eff_out_inj;
            a2.n[0] = n_embd;
            a2.n[1] = hc;
            a2.n[2] = hc_lr;
            a2.n[3] = rows;
            a2.n[4] = n_out;
            a2.f[0] = eps;

            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = up_b + part_b + ssg_b + (apply ? 2ULL * r_b : r_b) + bo_b + wn_b + out_b + xq_b +
                                       (need_inj ? inj_b : 0ULL);
                const uint64_t flops = 2ULL * uint64_t(rows) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs2[10] = {w_up, part_r8, ssg_r8, r_io, block_out, prev_inject, w_norm,
                                     out_mixed, out_xq, eff_out_inj};
            const gpu::metal::Access modes2[10] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                apply ? gpu::metal::Access::RW : gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizes2[10] = {up_b, part_b, ssg_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b,
                                       out_b, xq_b, need_inj ? inj_b : 0ULL};
            run(kname2.c_str(), a2, stream, {uint32_t(n_embd / 32), 1u, 1u}, 256u,
                {refs2, 10u, true, nullptr, modes2, sizes2});
            return true;
        }
    }

    // Process rows in chunks of up to max_chunk (<= 4) so wide n_embd reuses the 4-row TG/scratch layout cleanly.
    for (int r0 = 0; r0 < rows; r0 += max_chunk) {
        const int m = std::min(max_chunk, rows - r0);
        float* r_chunk = r_io + size_t(r0) * size_t(hc) * size_t(n_embd);
        const float* bo_chunk = apply ? (block_out + size_t(r0) * size_t(n_embd)) : nullptr;
        const float* pinj_chunk = apply ? (prev_inject + size_t(r0) * size_t(hc)) : nullptr;
        float* mix_chunk = out_mixed + size_t(r0) * size_t(n_embd);
        void* xq_chunk = out_xq ? (static_cast<uint8_t*>(out_xq) + size_t(r0) * size_t(n_embd >> 5) * 36ULL) : nullptr;
        float* oinj_chunk = eff_out_inj ? (eff_out_inj + size_t(r0) * size_t(hc)) : nullptr;

        const size_t down_tg_bytes = size_t(m) * size_t(n_embd) * sizeof(uint16_t);
        const size_t r_b = 4ULL * size_t(m) * size_t(hc) * size_t(n_embd);
        const size_t bo_b = apply ? (4ULL * size_t(m) * size_t(n_embd)) : 0ULL;
        const size_t inj_b = 4ULL * size_t(m) * size_t(hc);
        const size_t part_b = 4ULL * size_t(m) * size_t(n_out) * size_t(hc);
        const size_t ssg_b = 4ULL * size_t(m) * size_t(hc);
        const size_t out_b = 4ULL * size_t(m) * size_t(n_embd);
        const size_t xq_b = xq_chunk ? q8_bytes(n_embd, m) : 0ULL;
        const char* rsuf = (m == 1) ? "_r1" : ((m == 2) ? "_r2" : "_r4");

        auto launch_down = [&](const char* wname, size_t w_rb, const void* wp0, const void* wp1,
                               size_t wp0_rows, size_t wp1_rows, int row_base, int n_rows_this, bool write_ssg) {
            const std::string kname = std::string("q4_gr_fused_down_") + wname + rsuf + asuf;
            Q4Args a;
            a.p[0] = wp0;
            a.p[1] = wp1;
            a.p[2] = r_chunk;
            a.p[3] = bo_chunk;
            a.p[4] = pinj_chunk;
            a.p[5] = w_norm;
            a.p[6] = part_buf;
            a.p[7] = write_ssg ? ssg_buf : nullptr;
            a.n[0] = n_embd;
            a.n[1] = hc;
            a.n[2] = hc_lr;
            a.n[3] = m;
            a.n[4] = n_out;
            a.n[5] = row_base;
            a.n[6] = n_rows_this;
            a.n[7] = write_ssg ? 1 : 0;
            a.f[0] = eps;

            const size_t w0_b = w_rb * wp0_rows;
            const size_t w1_b = wp1 ? (w_rb * wp1_rows) : 0ULL;
            if (do_combine) {
                a.p[8] = moe_combine->sh_fo;
                a.p[9] = moe_combine->sg;
                a.p[10] = moe_combine->moe_d;
                a.p[11] = moe_combine->moe_w;
                a.n[8] = moe_combine->n_used;
                const size_t d_b = 4ULL * size_t(m) * size_t(moe_combine->n_used) * size_t(n_embd);
                const size_t mw_b = 4ULL * size_t(m) * size_t(moe_combine->n_used);
                const size_t sg_b = 4ULL * size_t(m);
                if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                    const uint64_t bytes = w0_b + w1_b + r_b + bo_b + d_b + mw_b + sg_b + wn_b + part_b +
                                           (write_ssg ? (ssg_b + bo_b) : 0ULL);
                    const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n_rows_this) * uint64_t(hc) * uint64_t(n_embd);
                    gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
                }
                const void* refs[12] = {wp0, wp1, r_chunk, write_ssg ? bo_chunk : nullptr, pinj_chunk, w_norm,
                                        part_buf, write_ssg ? ssg_buf : nullptr,
                                        moe_combine->sh_fo, moe_combine->sg, moe_combine->moe_d, moe_combine->moe_w};
                const gpu::metal::Access modes[12] = {
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                    write_ssg ? gpu::metal::Access::W : gpu::metal::Access::R,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                    gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
                const size_t sizes[12] = {w0_b, w1_b, r_b, write_ssg ? bo_b : 0ULL, inj_b, wn_b, part_b,
                                          write_ssg ? ssg_b : 0ULL, bo_b, sg_b, d_b, mw_b};
                run(kname.c_str(), a, stream, {grid_div(size_t(n_rows_this), 8u), 4u, 1u}, 128u,
                    {refs, 12u, true, nullptr, modes, sizes}, down_tg_bytes);
                return;
            }
            if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
                const uint64_t bytes = w0_b + w1_b + r_b + bo_b + wn_b + part_b + (write_ssg ? ssg_b : 0ULL);
                const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n_rows_this) * uint64_t(hc) * uint64_t(n_embd);
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
            }
            const void* refs[8] = {wp0, wp1, r_chunk, bo_chunk, pinj_chunk, w_norm, part_buf,
                                   write_ssg ? ssg_buf : nullptr};
            const gpu::metal::Access modes[8] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sizes[8] = {w0_b, w1_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b, part_b,
                                     write_ssg ? ssg_b : 0ULL};
            run(kname.c_str(), a, stream, {grid_div(size_t(n_rows_this), 8u), 4u, 1u}, 128u,
                {refs, 8u, true, nullptr, modes, sizes}, down_tg_bytes);
        };

        if (!sep_diff_type) {
            const size_t wp0_rows = eff_w_inj ? size_t(hc_lr) : size_t(n_out);
            const size_t wp1_rows = eff_w_inj ? size_t(hc) : 0ULL;
            launch_down(down_name, down_row_bytes, w_down, eff_w_inj, wp0_rows, wp1_rows, 0, n_out, true);
        } else {
            launch_down(down_name, down_row_bytes, w_down, nullptr, size_t(hc_lr), 0ULL, 0, hc_lr, true);
            launch_down(inj_name, inj_row_bytes, eff_w_inj, nullptr, size_t(hc), 0ULL, hc_lr, hc, false);
        }

        // Kernel 2: fused scale/reduce -> TG lo + out_inj + w_up GEMV + optional r_io write + gated mean + optional Q8_1
        // Dispatched with grid.y = m (1 row/TG) for high occupancy (64*m TGs) and 4x lower register pressure.
        const bool use_up_w512 = (w_up_type == 8 && gpu::metal::optimize());
        const std::string kname2 = use_up_w512
            ? (std::string("q4_gr_fused_up_q8_0_r1_w512") + (xq_chunk ? "_1" : "_0"))
            : (std::string("q4_gr_fused_up_") + up_name + "_r1" + (xq_chunk ? "_1" : "_0"));
        Q4Args a2;
        a2.p[0] = w_up;
        a2.p[1] = part_buf;
        a2.p[2] = ssg_buf;
        a2.p[3] = r_chunk;
        a2.p[4] = bo_chunk;
        a2.p[5] = pinj_chunk;
        a2.p[6] = w_norm;
        a2.p[7] = mix_chunk;
        a2.p[8] = xq_chunk;
        a2.p[9] = oinj_chunk;
        a2.n[0] = n_embd;
        a2.n[1] = hc;
        a2.n[2] = hc_lr;
        a2.n[3] = m;
        a2.n[4] = n_out;
        a2.f[0] = eps;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t bytes = up_b + part_b + ssg_b + (apply ? 2ULL * r_b : r_b) + bo_b + wn_b + out_b + xq_b +
                                   (need_inj ? inj_b : 0ULL);
            const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(hc) * uint64_t(n_embd) * uint64_t(hc_lr);
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode, bytes, flops});
        }
        const void* refs2[10] = {w_up, part_buf, ssg_buf, r_chunk, bo_chunk, pinj_chunk, w_norm,
                                 mix_chunk, xq_chunk, oinj_chunk};
        const gpu::metal::Access modes2[10] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            apply ? gpu::metal::Access::RW : gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sizes2[10] = {up_b, part_b, ssg_b, r_b, bo_b, apply ? inj_b : 0ULL, wn_b,
                                   out_b, xq_b, need_inj ? inj_b : 0ULL};
        run(kname2.c_str(), a2, stream, {uint32_t(n_embd / 32), uint32_t(m), 1u}, use_up_w512 ? 512u : 256u,
            {refs2, 10u, true, nullptr, modes2, sizes2});
    }
    return true;
}

namespace {

struct Q4EpilogueArgs {
    const void* p[10]{};
    int64_t tap_stride = 0;
    int n[6]{};
};
static_assert(sizeof(Q4EpilogueArgs) == 112);

const std::string& epilogue_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_EPILOGUE_SOURCE);
    return src;
}

}  // namespace

void q4_router_plus_shgate(const void* w_gate, bool gate_is_bf16, const float* w_sh_gate,
                           const float* xn, float* rl_out, float* sg_out,
                           int n_embd, int n_expert, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_expert <= 0) return;
    if (!w_gate || !w_sh_gate || !xn || !rl_out || !sg_out) {
        throw std::invalid_argument("q4_router_plus_shgate: null pointer");
    }
    Q4EpilogueArgs a;
    a.p[0] = w_gate;
    a.p[1] = w_sh_gate;
    a.p[2] = xn;
    a.p[3] = rl_out;
    a.p[4] = sg_out;
    a.n[0] = n_embd;
    a.n[1] = n_expert;
    a.n[2] = rows;
    a.n[3] = gate_is_bf16 ? 1 : 0;

    const size_t wg_b = (gate_is_bf16 ? 2ULL : 4ULL) * size_t(n_expert) * size_t(n_embd);
    const size_t wsh_b = 4ULL * size_t(n_embd);
    const size_t xn_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t rl_b = 4ULL * size_t(rows) * size_t(n_expert);
    const size_t sg_b = 4ULL * size_t(rows);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemvDecode,
                                    uint64_t(wg_b + wsh_b + xn_b + rl_b + sg_b),
                                    2ULL * uint64_t(rows) * uint64_t(n_expert + 1) * uint64_t(n_embd)});
    }
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
    const size_t sizes[5] = {wg_b, wsh_b, xn_b, rl_b, sg_b};
    metal_detail::dispatch("poly_qwen4_epilogue", epilogue_source(), "q4_router_plus_shgate_kernel", a, stream,
                           {uint32_t(n_expert + 1), (rows >= 2 && rows <= 8) ? 1u : uint32_t(rows), 1u}, 128u,
                           {a.p, 5u, true, nullptr, modes, sizes});
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_used <= 0 || hc <= 0) return;
    if (!r || !fo || !sg || !d || !w || !inject) {
        throw std::invalid_argument("q4_moe_combine_gr_write: null pointer");
    }
    Q4EpilogueArgs a;
    a.p[0] = r;
    a.p[1] = fo;
    a.p[2] = sg;
    a.p[3] = d;
    a.p[4] = w;
    a.p[5] = down_scale;
    a.p[6] = ids;
    a.p[7] = inject;
    a.p[8] = tap_out;
    a.tap_stride = tap_stride;
    a.n[0] = n_embd;
    a.n[1] = n_used;
    a.n[2] = hc;
    a.n[3] = rows;

    const size_t r_b = 4ULL * size_t(rows) * size_t(hc) * size_t(n_embd);
    const size_t fo_b = 4ULL * size_t(rows) * size_t(n_embd);
    const size_t sg_b = 4ULL * size_t(rows);
    const size_t d_b = 4ULL * size_t(rows) * size_t(n_used) * size_t(n_embd);
    const size_t w_b = 4ULL * size_t(rows) * size_t(n_used);
    const size_t inj_b = 4ULL * size_t(rows) * size_t(hc);
    const size_t tap_b = tap_out ? 4ULL * ((size_t(rows - 1) * size_t(tap_stride)) + size_t(n_embd)) : 0ULL;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::NormElem,
                                    uint64_t(2ULL * r_b + fo_b + sg_b + d_b + w_b + inj_b + tap_b),
                                    uint64_t(rows) * uint64_t(n_embd) * uint64_t(2 * n_used + 2 * hc)});
    }
    const gpu::metal::Access modes[9] = {
        gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W};
    const size_t sizes[9] = {r_b, fo_b, sg_b, d_b, w_b, 0ULL, ids ? w_b : 0ULL, inj_b, tap_b};
    const char* kname = tap_out ? "q4_moe_combine_gr_write_1" : "q4_moe_combine_gr_write_0";
    metal_detail::dispatch("poly_qwen4_epilogue", epilogue_source(), kname, a, stream,
                           {grid_div(size_t(n_embd), 32u), uint32_t(rows), 1u}, 32u,
                           {a.p, tap_out ? 9u : 8u, true, nullptr, modes, sizes});
}

namespace {

struct Q4KvSeqsArgs {
    const void* p[8]{};
    void* k_data[32]{};
    void* k_scales[32]{};
    void* v_data[32]{};
    void* v_scales[32]{};
    const void* pfx_k_data[32]{};
    const void* pfx_k_scales[32]{};
    const void* pfx_v_data[32]{};
    const void* pfx_v_scales[32]{};
    int32_t pfx_len[32]{};
    int n_rows = 0, kv_elems = 0, n_head = 0, n_kv = 0, splits = 1, is_q8 = 0, sel_cap = 0, is_nvfp4 = 0;
    float scale = 0.0f;
    int head_dim = 0;
};
static_assert(sizeof(Q4KvSeqsArgs) == 2280);

void* q4_attend_seqs_scratch(size_t& out_floats) {
    static void* scratch = nullptr;
    static bool tried = false;
    constexpr size_t kSplitFloats = size_t(4) << 20;
    if (!tried) {
        tried = true;
        if (gpu::malloc_device_raw(&scratch, kSplitFloats * 4ULL) != gpu::kSuccess) scratch = nullptr;
    }
    out_floats = kSplitFloats;
    return scratch;
}

}  // namespace

bool q4_metal_batch_nvfp4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_METAL_BATCH_NVFP4");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

void q4_kv_store_seqs_metal(const float* k, const float* v, const Q4MetalKvSeqs& seqs, const long long* at,
                            int kv_elems, void* stream, int head_dim) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || kv_elems <= 0) return;
    if (seqs.is_q8 && seqs.is_nvfp4)
        throw std::invalid_argument("q4_kv_store_seqs_metal: is_q8 and is_nvfp4 are mutually exclusive");
    if (seqs.is_nvfp4) {
        if (head_dim <= 0 || head_dim > 1024 || (head_dim % kKvNvfp4Group) != 0 || (kv_elems % head_dim) != 0)
            throw std::invalid_argument("q4_kv_store_seqs_metal: invalid NVFP4 head_dim or kv_elems");
        const int n_kv = kv_elems / head_dim;
        Q4KvSeqsArgs a;
        a.p[0] = k;
        a.p[1] = v;
        a.p[2] = at;
        a.n_rows = seqs.n_rows;
        a.kv_elems = kv_elems;
        a.n_kv = n_kv;
        a.is_nvfp4 = 1;
        a.head_dim = head_dim;

        const void* refs[70]{};
        gpu::metal::Access modes[70]{};
        size_t sizes[70]{};
        size_t nr = 0;
        const size_t in_b = 4ULL * size_t(seqs.n_rows) * size_t(kv_elems);
        append_unique_ref(refs, modes, sizes, nr, k, gpu::metal::Access::R, in_b);
        append_unique_ref(refs, modes, sizes, nr, v, gpu::metal::Access::R, in_b);
        append_unique_ref(refs, modes, sizes, nr, at, gpu::metal::Access::R, 16ULL * size_t(seqs.n_rows));
        for (int r = 0; r < seqs.n_rows; ++r) {
            if (seqs.pfx_len[r] < 0)
                throw std::invalid_argument("q4_kv_store_seqs_metal: negative pfx_len");
            if (!seqs.k_data[r] || !seqs.v_data[r]) {
                if (seqs.pfx_len[r] == 0)
                    throw std::invalid_argument("q4_kv_store_seqs_metal: null NVFP4 buffer");
            }
            a.k_data[r] = seqs.k_data[r];
            a.v_data[r] = seqs.v_data[r];
            a.pfx_len[r] = seqs.pfx_len[r];
            append_unique_ref(refs, modes, sizes, nr, seqs.k_data[r], gpu::metal::Access::W, 0ULL);
            append_unique_ref(refs, modes, sizes, nr, seqs.v_data[r], gpu::metal::Access::W, 0ULL);
        }
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t out_b = 2ULL * uint64_t(seqs.n_rows) * uint64_t(kv_nvfp4_bytes_per_row(n_kv, head_dim));
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, 2ULL * uint64_t(in_b) + out_b, 0ULL});
        }
        const uint32_t blocks_per_head = uint32_t((head_dim + 31) / 32);
        run("q4_kv_store_seqs_nvfp4_kernel", a, stream,
            {blocks_per_head * uint32_t(n_kv), uint32_t(seqs.n_rows), 2u}, 32u,
            {refs, nr, true, nullptr, modes, sizes});
        return;
    }
    if (seqs.is_q8 && (kv_elems % 32) != 0) throw std::invalid_argument("q4_kv_store_seqs_metal: kv_elems % 32");
    Q4KvSeqsArgs a;
    a.p[0] = k;
    a.p[1] = v;
    a.p[2] = at;
    a.n_rows = seqs.n_rows;
    a.kv_elems = kv_elems;
    a.is_q8 = seqs.is_q8;

    const void* refs[136]{};
    gpu::metal::Access modes[136]{};
    size_t sizes[136]{};
    size_t nr = 0;
    const size_t in_b = 4ULL * size_t(seqs.n_rows) * size_t(kv_elems);
    append_unique_ref(refs, modes, sizes, nr, k, gpu::metal::Access::R, in_b);
    append_unique_ref(refs, modes, sizes, nr, v, gpu::metal::Access::R, in_b);
    append_unique_ref(refs, modes, sizes, nr, at, gpu::metal::Access::R, 16ULL * size_t(seqs.n_rows));
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        a.pfx_len[r] = seqs.is_q8 ? seqs.pfx_len[r] : 0;
        if (a.pfx_len[r] < 0) throw std::invalid_argument("q4_kv_store_seqs_metal: negative pfx_len");
        append_unique_ref(refs, modes, sizes, nr, seqs.k_data[r], gpu::metal::Access::W, 0ULL);
        append_unique_ref(refs, modes, sizes, nr, seqs.v_data[r], gpu::metal::Access::W, 0ULL);
        if (seqs.is_q8) {
            append_unique_ref(refs, modes, sizes, nr, seqs.k_scales[r], gpu::metal::Access::W, 0ULL);
            append_unique_ref(refs, modes, sizes, nr, seqs.v_scales[r], gpu::metal::Access::W, 0ULL);
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t out_b = seqs.is_q8 ? (uint64_t(kv_elems / 32) * 34ULL * uint64_t(seqs.n_rows) * 2ULL)
                                          : (2ULL * uint64_t(kv_elems) * uint64_t(seqs.n_rows) * 2ULL);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::KvCopy, 2ULL * uint64_t(in_b) + out_b, 0ULL});
    }
    run("q4_kv_store_seqs_kernel", a, stream,
        {uint32_t((kv_elems + 31) / 32), uint32_t(seqs.n_rows), 2u}, 32u,
        {refs, nr, true, nullptr, modes, sizes});
}

bool q4_attend_seqs_256_metal(const float* q, const Q4MetalKvSeqs& seqs, const long long* at, int max_room,
                              float* out, const float* qg, void* q8_out, int n_head, int n_kv, float scale,
                              void* stream) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || n_kv <= 0 || (n_head % n_kv) != 0) return false;
    if (seqs.is_q8 && seqs.is_nvfp4) return false;
    if (!q || !at || (!out && !q8_out)) return false;

    size_t kSplitFloats = 0;
    void* scratch = q4_attend_seqs_scratch(kSplitFloats);
    const size_t min_split_floats = size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    if (!scratch || kSplitFloats < min_split_floats) return false;

    const int64_t keys = std::max<int64_t>(max_room / 2, 1);
    int splits = 1;
    if (keys >= 64) {
        splits = int(std::min<int64_t>((keys + 127) / 128, 32));
        splits = int(std::min<size_t>(size_t(splits), kSplitFloats / min_split_floats));
        splits = std::max(splits, 1);
    }

    const int per_kv = n_head / n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int nh_tile = std::min(per_kv, 4);
    const int groups = (splits > 1) ? 4 : 2;
    const size_t shared = (size_t(groups) * size_t(nh_tile) * 258ULL * 4ULL + 31ULL) / 16ULL * 16ULL;

    Q4KvSeqsArgs a;
    a.p[0] = q;
    a.p[1] = qg;
    a.p[2] = at;
    a.p[3] = scratch;
    a.p[4] = out;
    a.p[5] = q8_out;
    a.n_rows = seqs.n_rows;
    a.kv_elems = n_kv * 256;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.splits = splits;
    a.is_q8 = seqs.is_q8;
    a.is_nvfp4 = seqs.is_nvfp4;
    a.head_dim = 256;
    a.scale = scale;

    const void* refs1[264]{};
    gpu::metal::Access modes1[264]{};
    size_t sizes1[264]{};
    size_t nr1 = 0;
    const size_t q_b = 4ULL * size_t(seqs.n_rows) * size_t(n_head) * 256ULL;
    const size_t at_b = 16ULL * size_t(seqs.n_rows);
    const size_t scr_b = 4ULL * size_t(splits) * size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    append_unique_ref(refs1, modes1, sizes1, nr1, q, gpu::metal::Access::R, q_b);
    append_unique_ref(refs1, modes1, sizes1, nr1, at, gpu::metal::Access::R, at_b);
    append_unique_ref(refs1, modes1, sizes1, nr1, scratch, gpu::metal::Access::W, scr_b);
    bool any_nv4_cow = false;
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        if (seqs.is_nvfp4) {
            if (seqs.pfx_len[r] < 0) return false;
            a.pfx_len[r] = seqs.pfx_len[r];
            if (a.pfx_len[r] > 0) {
                if (!seqs.pfx_k_data[r] || !seqs.pfx_v_data[r]) return false;
                a.pfx_k_data[r] = seqs.pfx_k_data[r];
                a.pfx_v_data[r] = seqs.pfx_v_data[r];
                any_nv4_cow = true;
                const size_t pfx_b = size_t(a.pfx_len[r]) * kv_nvfp4_bytes_per_row(n_kv, 256);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_data[r], gpu::metal::Access::R, pfx_b);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_data[r], gpu::metal::Access::R, pfx_b);
            } else if (!seqs.k_data[r] || !seqs.v_data[r]) {
                return false;
            }
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
        } else if (seqs.is_q8) {
            if (seqs.pfx_len[r] < 0) return false;
            a.pfx_len[r] = seqs.pfx_len[r];
            if (a.pfx_len[r] > 0) {
                if (!seqs.pfx_k_data[r] || !seqs.pfx_k_scales[r] || !seqs.pfx_v_data[r] || !seqs.pfx_v_scales[r]) return false;
                a.pfx_k_data[r] = seqs.pfx_k_data[r];
                a.pfx_k_scales[r] = seqs.pfx_k_scales[r];
                a.pfx_v_data[r] = seqs.pfx_v_data[r];
                a.pfx_v_scales[r] = seqs.pfx_v_scales[r];
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_data[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_scales[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_data[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_scales[r], gpu::metal::Access::R, 0ULL);
            }
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_scales[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_scales[r], gpu::metal::Access::R, 0ULL);
        } else {
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_bytes = seqs.is_nvfp4
                                      ? (uint64_t(keys) * uint64_t(n_kv) * 144ULL * 2ULL * uint64_t(seqs.n_rows))
                                      : (seqs.is_q8 ? (uint64_t(keys) * uint64_t(n_kv) * 272ULL * 2ULL * uint64_t(seqs.n_rows))
                                                    : (4ULL * uint64_t(keys) * uint64_t(n_kv) * 256ULL * uint64_t(seqs.n_rows)));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_bytes,
                                    4ULL * uint64_t(seqs.n_rows) * uint64_t(n_head) * uint64_t(keys) * 256ULL});
    }
    const char* k1 = seqs.is_nvfp4 ? (any_nv4_cow ? "q4_attend_seqs_256_nvfp4_cow" : "q4_attend_seqs_256_nvfp4")
                                   : (seqs.is_q8 ? "q4_attend_seqs_256_q8" : "q4_attend_seqs_256_f16");
    run(k1, a, stream, {uint32_t(n_kv * n_gqa), uint32_t(seqs.n_rows), uint32_t(splits)},
        uint32_t(32 * groups), {refs1, nr1, true, nullptr, modes1, sizes1}, shared);

    const bool do_q8 = (q8_out != nullptr);
    const size_t qg_b = qg ? (2ULL * q_b) : 0ULL;
    const size_t q8_b = do_q8 ? q8_bytes(n_head * 256, seqs.n_rows) : 0ULL;
    const void* refs2[4] = {scratch, qg, do_q8 ? static_cast<const void*>(q8_out) : static_cast<const void*>(out), nullptr};
    const gpu::metal::Access modes2[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes2[4] = {scr_b, qg_b, do_q8 ? q8_b : q_b, 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, scr_b + qg_b + (do_q8 ? q8_b : q_b), 0ULL});
    }
    const char* k2 = do_q8 ? "q4_attend_seqs_join_sig_q8_1" : "q4_attend_seqs_join_sig_q8_0";
    run(k2, a, stream, {uint32_t(n_head), uint32_t(seqs.n_rows), 1u}, 256u,
        {refs2, 3u, true, nullptr, modes2, sizes2});
    return true;
}

bool q4_attend_seqs_256_qsa_metal(const float* q, const Q4MetalKvSeqs& seqs, const int32_t* sel_ids, int sel_cap,
                                  const int32_t* sel_count, int max_sel, float* out, const float* qg, void* q8_out,
                                  int n_head, int n_kv, float scale, void* stream) {
    if (seqs.n_rows <= 0 || seqs.n_rows > Q4MetalKvSeqs::kMax || n_kv <= 0 || (n_head % n_kv) != 0) return false;
    if (seqs.is_q8 && seqs.is_nvfp4) return false;
    if (!q || !sel_ids || !sel_count || sel_cap <= 0 || (!out && !q8_out)) return false;

    size_t kSplitFloats = 0;
    void* scratch = q4_attend_seqs_scratch(kSplitFloats);
    const size_t min_split_floats = size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    if (!scratch || kSplitFloats < min_split_floats) return false;

    const int64_t keys = std::max<int64_t>(max_sel, 1);
    int splits = 1;
    if (keys >= 64) {
        splits = int(std::min<int64_t>((keys + 127) / 128, 32));
        splits = int(std::min<size_t>(size_t(splits), kSplitFloats / min_split_floats));
        splits = std::max(splits, 1);
    }

    const int per_kv = n_head / n_kv;
    const int n_gqa = (per_kv + 3) / 4;
    const int nh_tile = std::min(per_kv, 4);
    const int groups = (splits > 1) ? 4 : 2;
    const size_t shared = (size_t(groups) * size_t(nh_tile) * 258ULL * 4ULL + 31ULL) / 16ULL * 16ULL;

    Q4KvSeqsArgs a;
    a.p[0] = q;
    a.p[1] = qg;
    a.p[3] = scratch;
    a.p[4] = out;
    a.p[5] = q8_out;
    a.p[6] = sel_ids;
    a.p[7] = sel_count;
    a.n_rows = seqs.n_rows;
    a.kv_elems = n_kv * 256;
    a.n_head = n_head;
    a.n_kv = n_kv;
    a.splits = splits;
    a.is_q8 = seqs.is_q8;
    a.is_nvfp4 = seqs.is_nvfp4;
    a.head_dim = 256;
    a.sel_cap = sel_cap;
    a.scale = scale;

    const void* refs1[266]{};
    gpu::metal::Access modes1[266]{};
    size_t sizes1[266]{};
    size_t nr1 = 0;
    const size_t q_b = 4ULL * size_t(seqs.n_rows) * size_t(n_head) * 256ULL;
    const size_t ids_b = 4ULL * size_t(seqs.n_rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(seqs.n_rows);
    const size_t scr_b = 4ULL * size_t(splits) * size_t(seqs.n_rows) * size_t(n_head) * 258ULL;
    append_unique_ref(refs1, modes1, sizes1, nr1, q, gpu::metal::Access::R, q_b);
    append_unique_ref(refs1, modes1, sizes1, nr1, sel_ids, gpu::metal::Access::R, ids_b);
    append_unique_ref(refs1, modes1, sizes1, nr1, sel_count, gpu::metal::Access::R, cnt_b);
    append_unique_ref(refs1, modes1, sizes1, nr1, scratch, gpu::metal::Access::W, scr_b);
    bool any_nv4_cow = false;
    for (int r = 0; r < seqs.n_rows; ++r) {
        a.k_data[r] = seqs.k_data[r];
        a.k_scales[r] = seqs.k_scales[r];
        a.v_data[r] = seqs.v_data[r];
        a.v_scales[r] = seqs.v_scales[r];
        if (seqs.is_nvfp4) {
            if (seqs.pfx_len[r] < 0) return false;
            a.pfx_len[r] = seqs.pfx_len[r];
            if (a.pfx_len[r] > 0) {
                if (!seqs.pfx_k_data[r] || !seqs.pfx_v_data[r]) return false;
                a.pfx_k_data[r] = seqs.pfx_k_data[r];
                a.pfx_v_data[r] = seqs.pfx_v_data[r];
                any_nv4_cow = true;
                const size_t pfx_b = size_t(a.pfx_len[r]) * kv_nvfp4_bytes_per_row(n_kv, 256);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_data[r], gpu::metal::Access::R, pfx_b);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_data[r], gpu::metal::Access::R, pfx_b);
            } else if (!seqs.k_data[r] || !seqs.v_data[r]) {
                return false;
            }
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
        } else if (seqs.is_q8) {
            if (seqs.pfx_len[r] < 0) return false;
            a.pfx_len[r] = seqs.pfx_len[r];
            if (a.pfx_len[r] > 0) {
                if (!seqs.pfx_k_data[r] || !seqs.pfx_k_scales[r] || !seqs.pfx_v_data[r] || !seqs.pfx_v_scales[r]) return false;
                a.pfx_k_data[r] = seqs.pfx_k_data[r];
                a.pfx_k_scales[r] = seqs.pfx_k_scales[r];
                a.pfx_v_data[r] = seqs.pfx_v_data[r];
                a.pfx_v_scales[r] = seqs.pfx_v_scales[r];
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_data[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_k_scales[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_data[r], gpu::metal::Access::R, 0ULL);
                append_unique_ref(refs1, modes1, sizes1, nr1, a.pfx_v_scales[r], gpu::metal::Access::R, 0ULL);
            }
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_scales[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_scales[r], gpu::metal::Access::R, 0ULL);
        } else {
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.k_data[r], gpu::metal::Access::R, 0ULL);
            append_unique_ref(refs1, modes1, sizes1, nr1, seqs.v_data[r], gpu::metal::Access::R, 0ULL);
        }
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kv_bytes = seqs.is_nvfp4
                                      ? (uint64_t(keys) * uint64_t(n_kv) * 144ULL * 2ULL * uint64_t(seqs.n_rows))
                                      : (seqs.is_q8 ? (uint64_t(keys) * uint64_t(n_kv) * 272ULL * 2ULL * uint64_t(seqs.n_rows))
                                                    : (4ULL * uint64_t(keys) * uint64_t(n_kv) * 256ULL * uint64_t(seqs.n_rows)));
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, 2ULL * uint64_t(q_b) + kv_bytes + ids_b,
                                    4ULL * uint64_t(seqs.n_rows) * uint64_t(n_head) * uint64_t(keys) * 256ULL});
    }
    const char* k1 = seqs.is_nvfp4 ? (any_nv4_cow ? "q4_attend_seqs_256_qsa_nvfp4_cow" : "q4_attend_seqs_256_qsa_nvfp4")
                                   : (seqs.is_q8 ? "q4_attend_seqs_256_qsa_q8" : "q4_attend_seqs_256_qsa_f16");
    run(k1, a, stream, {uint32_t(n_kv * n_gqa), uint32_t(seqs.n_rows), uint32_t(splits)},
        uint32_t(32 * groups), {refs1, nr1, true, nullptr, modes1, sizes1}, shared);

    const bool do_q8 = (q8_out != nullptr);
    const size_t qg_b = qg ? (2ULL * q_b) : 0ULL;
    const size_t q8_b = do_q8 ? q8_bytes(n_head * 256, seqs.n_rows) : 0ULL;
    const void* refs2[4] = {scratch, qg, do_q8 ? static_cast<const void*>(q8_out) : static_cast<const void*>(out), nullptr};
    const gpu::metal::Access modes2[4] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes2[4] = {scr_b, qg_b, do_q8 ? q8_b : q_b, 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, scr_b + qg_b + (do_q8 ? q8_b : q_b), 0ULL});
    }
    const char* k2 = do_q8 ? "q4_attend_seqs_join_sig_q8_1" : "q4_attend_seqs_join_sig_q8_0";
    run(k2, a, stream, {uint32_t(n_head), uint32_t(seqs.n_rows), 1u}, 256u,
        {refs2, 3u, true, nullptr, modes2, sizes2});
    return true;
}

void q4_ple_conv_res_ro(const float* conv_in, const float* gated, const float* w_conv,
                        const float* hist, float* ro_in, float* hidden,
                        int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_ro: hist_len must be 1..16");
    Q4Args a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = hist;
    a.p[4] = ro_in;
    a.p[5] = hidden;
    a.n[0] = channels;
    a.n[1] = conv_k;
    a.n[2] = dil;
    a.n[3] = rows;
    const size_t row_b = 4ULL * size_t(rows) * size_t(channels);
    const void* refs[6] = {conv_in, gated, w_conv, hist, ro_in, hidden};
    const gpu::metal::Access modes[6] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW};
    const size_t sizes[6] = {row_b, row_b, 4ULL * size_t(channels) * size_t(conv_k),
                             4ULL * size_t(channels) * size_t(hlen), row_b, row_b};
    run("q4_ple_conv_res_ro_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {refs, 6u, true, nullptr, modes, sizes});
}

void q4_ple_hist_commit(const float* ro_in, float* hist, int channels, int conv_k, int dil,
                        int n_keep, const Q4CommitPath* path, void* stream) {
    if (n_keep <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_hist_commit: hist_len must be 1..16");
    if (path && n_keep > 16) throw std::invalid_argument("q4_ple_hist_commit: path supports n_keep <= 16");
    Q4Args a;
    a.p[0] = ro_in;
    a.p[1] = hist;
    pack_commit_path(path, a.stride, a.kv_rs);
    a.n[0] = channels;
    a.n[1] = hlen;
    a.n[2] = n_keep;
    a.n[3] = path ? 1 : 0;
    const void* refs[2] = {ro_in, hist};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[2] = {0ULL, 4ULL * size_t(channels) * size_t(hlen)};
    run("q4_ple_hist_commit_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {refs, 2u, true, nullptr, modes, sizes});
}

void q4_gdn_decode_fused_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                            const float* dt, const float* a_vec, const float* state, const float* o_norm,
                            float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                            float eps, void* stream, bool state_bf16) {
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_ro: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;

    metal_detail::q4_gdn_conv_l2_gates_ro_launch(qkv_gate, beta_alpha, conv_w, past,
                                                 ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
                                                 dt, a_vec, s_dim, v_heads, k_heads, rows, eps, stream);

    Q4Args a;
    a.p[5] = ro_qkv;
    a.p[6] = ro_alpha;
    a.p[7] = ro_beta;
    a.p[10] = state;
    a.p[11] = out;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = rows;
    a.n[4] = conv_dim;
    a.f[0] = eps;

    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    const uint32_t blocks = uint32_t(v_heads * (s_dim / 4));
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, st_b + qkv_b + 2ULL * ab_b + out_b,
                                    6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    const void* refs2[5] = {ro_qkv, ro_alpha, ro_beta, state, out};
    const gpu::metal::Access modes2[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes2[5] = {qkv_b, ab_b, ab_b, st_b, out_b};
    if (state_bf16) {
        run_bf16("q4_gdn_state_reg_ro_128_kernel_bf16", a, stream, {blocks, 1u, 1u}, 128u,
                 {refs2, 5u, true, nullptr, modes2, sizes2});
    } else {
        run("q4_gdn_state_reg_ro_128_kernel", a, stream, {blocks, 1u, 1u}, 128u,
            {refs2, 5u, true, nullptr, modes2, sizes2});
    }

    // Reuse existing q4_gdn_out_sigmoid_quant_kernel (expects o_norm at p[10], out at p[11], out_xq at p[12]).
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qg_b + out_b + on_b + (out_xq ? xq_b : out_b),
                                    4ULL * uint64_t(rows) * uint64_t(d_inner)});
    }
    const void* refs3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access modes3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t sizes3[4] = {qg_b, on_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {refs3, out_xq ? 4u : 3u, true, nullptr, modes3, sizes3});
}

namespace {

bool same_gdn_ro_layers(const std::vector<Q4GdnRoLayer>& cached,
                        const Q4GdnRoLayer* cur, int n_layers) noexcept {
    if (static_cast<int>(cached.size()) != n_layers) return false;
    for (int i = 0; i < n_layers; ++i) {
        const Q4GdnRoLayer& a = cached[size_t(i)];
        const Q4GdnRoLayer& b = cur[i];
        if (a.past != b.past || a.state != b.state || a.raw_qkv != b.raw_qkv ||
            a.qkv != b.qkv || a.alpha != b.alpha || a.beta != b.beta) {
            return false;
        }
    }
    return true;
}

bool same_kv_compact_layers(const std::vector<Q4KvCompactLayer>& cached,
                            const Q4KvCompactLayer* cur, int n_layers) noexcept {
    if (static_cast<int>(cached.size()) != n_layers) return false;
    for (int i = 0; i < n_layers; ++i) {
        const Q4KvCompactLayer& a = cached[size_t(i)];
        const Q4KvCompactLayer& b = cur[i];
        if (a.k_primary != b.k_primary || a.v_primary != b.v_primary ||
            a.k_aux != b.k_aux || a.v_aux != b.v_aux ||
            a.k_q4 != b.k_q4 || a.v_q4 != b.v_q4) {
            return false;
        }
    }
    return true;
}

template <class Entry>
struct MappedLayerTableCache {
    std::mutex mu;
    const Entry* src = nullptr;
    int n = 0;
    std::vector<Entry> host_copy;
    void* dev_tbl = nullptr;
    size_t cap = 0;
    void* sole_stream = nullptr;
    bool multi_stream = false;
    bool pinned_by_capture = false;
    bool has_host_mapped = false;
    std::vector<void*> retired;
    std::vector<const void*> refs;
    std::vector<gpu::metal::Access> modes;

    ~MappedLayerTableCache() {
        if (dev_tbl || !retired.empty()) {
            (void) gpu::device_synchronize();
            if (dev_tbl) (void) gpu::free_device(dev_tbl);
            for (void* p : retired) (void) gpu::free_device(p);
        }
    }

    void invalidate() noexcept {
        host_copy.clear();
        src = nullptr;
        n = 0;
        has_host_mapped = false;
    }

    Entry* prepare_write(int n_layers, void* stream, bool capturing, const char* fn_name) {
        invalidate();
        const size_t need = size_t(n_layers) * sizeof(Entry);
        const size_t alloc_b = std::max<size_t>(need, 64ULL * sizeof(Entry));
        if (!capturing) {
            if (dev_tbl != nullptr || !retired.empty()) {
                if (multi_stream || (dev_tbl != nullptr && sole_stream != stream)) {
                    (void) gpu::device_synchronize();
                } else {
                    (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
                }
            }
            for (void* p : retired) (void) gpu::free_device(p);
            retired.clear();
            if (dev_tbl && (cap < need || pinned_by_capture)) {
                (void) gpu::free_device(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            if (!dev_tbl) {
                void* p = nullptr;
                if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                    throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
                }
                dev_tbl = p;
                cap = alloc_b;
                pinned_by_capture = false;
            }
        } else {
            if (dev_tbl != nullptr) {
                retired.push_back(dev_tbl);
                dev_tbl = nullptr;
                cap = 0;
                pinned_by_capture = false;
            }
            void* p = nullptr;
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess) {
                throw std::runtime_error(std::string(fn_name) + ": Metal table alloc failed");
            }
            dev_tbl = p;
            cap = alloc_b;
        }
        sole_stream = stream;
        multi_stream = false;
        auto* dst = static_cast<Entry*>(gpu::host_view(dev_tbl));
        if (!dst) {
            throw std::runtime_error(std::string(fn_name) + ": Metal table has no host_view");
        }
        return dst;
    }

    void note_use(void* stream, bool capturing) noexcept {
        if (capturing) {
            pinned_by_capture = true;
        }
        if (sole_stream != stream) {
            multi_stream = true;
        }
    }
};

}  // namespace

namespace {

void q4_gdn_commit_all_layers_impl(const Q4GdnRoLayer* h_layers, const Q4GdnRoLayer* cache_key, int n_layers,
                                   int s_dim, int v_heads, int k_heads, int n_keep,
                                   const Q4CommitPath* path, void* stream, bool try_v2,
                                   bool state_bf16) {
    if (n_layers <= 0 || n_keep <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_all_layers: requires s_dim == 128");
    if (!h_layers) throw std::runtime_error("q4_gdn_commit_all_layers: null host layer table");

    static MappedLayerTableCache<Q4GdnRoLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == cache_key && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_gdn_ro_layers(cache.host_copy, h_layers, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "q4_gdn_commit_all_layers");
        auto map_f = [&](float* ptr) -> float* {
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return static_cast<float*>(m);
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(1u + size_t(n_layers) * 6u);
        cache.modes.reserve(1u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].past    = map_f(h_layers[i].past);
            dst[i].state   = map_f(h_layers[i].state);
            dst[i].raw_qkv = map_f(h_layers[i].raw_qkv);
            dst[i].qkv     = map_f(h_layers[i].qkv);
            dst[i].alpha   = map_f(h_layers[i].alpha);
            dst[i].beta    = map_f(h_layers[i].beta);
            cache.refs.push_back(h_layers[i].past);    cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].state);   cache.modes.push_back(gpu::metal::Access::RW);
            cache.refs.push_back(h_layers[i].raw_qkv); cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].qkv);     cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].alpha);   cache.modes.push_back(gpu::metal::Access::R);
            cache.refs.push_back(h_layers[i].beta);    cache.modes.push_back(gpu::metal::Access::R);
        }
        cache.src = cache_key;
        cache.n = n_layers;
        cache.host_copy.assign(h_layers, h_layers + n_layers);
    }
    cache.note_use(stream, capturing);

    bool aligned_v2 = try_v2 && (s_dim == 128) && (k_heads > 0) && (v_heads > 0) &&
                      ((k_heads & 3) == 0) && ((v_heads & 3) == 0) && ((v_heads % k_heads) == 0) &&
                      (!path || n_keep <= 16);
    if (aligned_v2) {
        const auto* dev_tbl_view = static_cast<const Q4GdnRoLayer*>(gpu::host_view(cache.dev_tbl));
        if (!dev_tbl_view) {
            aligned_v2 = false;
        } else {
            for (int i = 0; i < n_layers; ++i) {
                const uintptr_t p16 = uintptr_t(dev_tbl_view[i].past) |
                                      uintptr_t(dev_tbl_view[i].raw_qkv) | uintptr_t(dev_tbl_view[i].qkv);
                const uintptr_t smask = state_bf16 ? 7u : 15u;
                if ((p16 & 15u) != 0u || (uintptr_t(dev_tbl_view[i].state) & smask) != 0u) {
                    aligned_v2 = false;
                    break;
                }
            }
        }
    }

    if (aligned_v2) {
        uint64_t path_lo = 0, path_hi = 0;
        pack_commit_path(path, path_lo, path_hi);
        if (metal_detail::gdn_a10_commit_all_layers_v2_dispatch(
                cache.dev_tbl, path_lo, path_hi, n_layers, s_dim, v_heads, k_heads, n_keep,
                path != nullptr, cache.refs.data(),
                reinterpret_cast<const uint8_t*>(cache.modes.data()), cache.refs.size(), stream,
                state_bf16)) {
            return;
        }
    }

    if (path && n_keep > 16) throw std::invalid_argument("q4_gdn_commit_all_layers: path supports n_keep <= 16");
    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4Args a;
    a.p[0] = cache.dev_tbl;
    pack_commit_path(path, a.stride, a.kv_rs);
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[3] = n_keep;
    a.n[4] = state_blocks;
    a.n[5] = path ? 1 : 0;

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t st_b = (state_bf16 ? 2ULL : 4ULL) * uint64_t(n_layers) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(n_layers) * uint64_t(n_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    if (state_bf16) {
        run_bf16("q4_gdn_commit_all_layers_kernel_bf16", a, stream,
                 {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), 1u}, 128u,
                 {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr});
    } else {
        run("q4_gdn_commit_all_layers_kernel", a, stream,
            {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), 1u}, 128u,
            {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr});
    }
}

}  // namespace

void q4_gdn_commit_all_layers(const Q4GdnRoLayer* d_layers, int n_layers,
                              int s_dim, int v_heads, int k_heads, int n_keep,
                              const Q4CommitPath* path, void* stream, bool state_bf16) {
    if (n_layers <= 0 || n_keep <= 0) return;
    const auto* h_layers = static_cast<const Q4GdnRoLayer*>(gpu::host_view(d_layers));
    if (!h_layers) throw std::runtime_error("q4_gdn_commit_all_layers: d_layers has no Metal host_view");
    q4_gdn_commit_all_layers_impl(h_layers, d_layers, n_layers, s_dim, v_heads, k_heads, n_keep, path, stream,
                                  metal_gdn_commit_v2_enabled(), state_bf16);
}

void q4_gdn_commit_all_layers_host(const Q4GdnRoLayer* h_layers, int n_layers,
                                   int s_dim, int v_heads, int k_heads, int n_keep,
                                   const Q4CommitPath* path, void* stream, bool state_bf16) {
    q4_gdn_commit_all_layers_impl(h_layers, nullptr, n_layers, s_dim, v_heads, k_heads, n_keep, path, stream,
                                  metal_gdn_commit_v2_enabled(), state_bf16);
}

namespace metal_detail {
void q4_gdn_commit_all_layers_v2_raw(const Q4GdnRoLayer* d_layers, int n_layers,
                                     int s_dim, int v_heads, int k_heads, int n_keep,
                                     const Q4CommitPath* path, void* stream, bool state_bf16) {
    if (n_layers <= 0 || n_keep <= 0) return;
    const auto* h_layers = static_cast<const Q4GdnRoLayer*>(gpu::host_view(d_layers));
    if (!h_layers) throw std::runtime_error("q4_gdn_commit_all_layers_v2_raw: d_layers has no Metal host_view");
    q4_gdn_commit_all_layers_impl(h_layers, d_layers, n_layers, s_dim, v_heads, k_heads, n_keep, path, stream, true,
                                  state_bf16);
}
}  // namespace metal_detail

void q4_gdn_decode_fused_seqs_ro(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const SeqStates& conv, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha,
                                 float* ro_beta, const float* dt, const float* a_vec, const SeqStates& delta,
                                 const float* o_norm, float* out, void* out_xq, int s_dim, int v_heads, int k_heads,
                                 int total_rows, float eps, void* stream, bool state_bf16) {
    if (total_rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires s_dim == 128");
    const int n_seqs = conv.n;
    if (n_seqs < 1 || n_seqs > 16 || delta.n != n_seqs)
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: requires 1..16 sequences");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: quantized path requires d_inner % 32 == 0");

    for (int si = 0; si < n_seqs; ++si) {
        if (conv.first[si] != delta.first[si] || conv.rows[si] != delta.rows[si] ||
            conv.first[si] < 0 || conv.rows[si] < 1 || conv.first[si] + conv.rows[si] > total_rows ||
            !conv.state[si] || !delta.state[si]) {
            throw std::invalid_argument("q4_gdn_decode_fused_seqs_ro: invalid sequence span or state pointer");
        }
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t norm_b = 4ULL * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;

    Q4GdnSeqsArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = ro_qkv;
    a.p[4] = ro_alpha;
    a.p[5] = ro_beta;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    a.p[9] = ro_raw_qkv;
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = n_seqs;
    a.conv_dim = conv_dim;
    a.eps = eps;

    // 1) Read-only Conv4+SiLU + Q/K L2 norm + alpha/beta gates + raw/qkv/ab stash
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = conv.state[si];
        a.first[si] = conv.first[si];
        a.rows[si] = conv.rows[si];
    }
    {
        const void* r1[32]{};
        gpu::metal::Access m1[32]{};
        size_t s1[32]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r1[cnt] = ptr; m1[cnt] = acc; s1[cnt] = sz; ++cnt;
        };
        add(qkv_gate, gpu::metal::Access::R, qg_b);
        add(beta_alpha, gpu::metal::Access::R, ba_b);
        add(conv_w, gpu::metal::Access::R, cw_b);
        add(ro_qkv, gpu::metal::Access::W, qkv_b);
        add(ro_raw_qkv, gpu::metal::Access::W, qkv_b);
        add(ro_alpha, gpu::metal::Access::W, gate_b);
        add(ro_beta, gpu::metal::Access::W, gate_b);
        add(dt, gpu::metal::Access::R, head_b);
        add(a_vec, gpu::metal::Access::R, head_b);
        for (int si = 0; si < n_seqs; ++si) add(conv.state[si], gpu::metal::Access::R, past_b);
        run("q4_gdn_conv_l2_gates_ro_seqs_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(n_seqs), 1u}, uint32_t(s_dim),
            {r1, cnt, true, nullptr, m1, s1});
    }

    // 2) Read-only register-resident GDN state recurrence across all sequences
    for (int si = 0; si < n_seqs; ++si) {
        a.state[si] = delta.state[si];
    }
    {
        const void* r2[24]{};
        gpu::metal::Access m2[24]{};
        size_t s2[24]{};
        size_t cnt = 0;
        const auto add = [&](const void* ptr, gpu::metal::Access acc, size_t sz) {
            r2[cnt] = ptr; m2[cnt] = acc; s2[cnt] = sz; ++cnt;
        };
        add(ro_qkv, gpu::metal::Access::R, qkv_b);
        add(ro_alpha, gpu::metal::Access::R, gate_b);
        add(ro_beta, gpu::metal::Access::R, gate_b);
        add(out, gpu::metal::Access::W, out_b);
        for (int si = 0; si < n_seqs; ++si) add(delta.state[si], gpu::metal::Access::R, state_b);
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_ro_128_seqs_kernel_bf16", a, stream,
                     {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1u}, 128u,
                     {r2, cnt, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_ro_128_seqs_kernel", a, stream,
                {uint32_t(v_heads * (s_dim / 4)), uint32_t(n_seqs), 1u}, 128u,
                {r2, cnt, true, nullptr, m2, s2});
        }
    }

    // 3) Per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization
    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                      gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t s3[4] = {qg_b, norm_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(total_rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
}

namespace {

struct Q4GdnCommitSeqsArgs {
    const void* layers = nullptr;
    float* seq_state[16]{};
    int first[16]{};
    int keep[16]{};
    int n_layers = 0, n_seqs = 0, v_heads = 0, k_heads = 0, state_blocks = 0, pad0 = 0;
};
static_assert(sizeof(Q4GdnCommitSeqsArgs) == 288);

}  // namespace

void q4_gdn_commit_seqs_all_layers(const Q4GdnRoSeqLayer* h_layers, int n_layers, float* const* seq_states,
                                   const int* first, const int* keep, int n_seqs,
                                   int s_dim, int v_heads, int k_heads, void* stream,
                                   bool state_bf16) {
    if (n_layers <= 0 || n_seqs <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: requires s_dim == 128");
    if (n_seqs > 16) throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: n_seqs > 16");
    if (!h_layers || !seq_states || !first || !keep)
        throw std::invalid_argument("q4_gdn_commit_seqs_all_layers: null arg");

    struct MappedSeqRoCache {
        int n = 0;
        const float* raw0 = nullptr;
        uint64_t past0_off = ~uint64_t(0);
        void* dev_tbl = nullptr;
        size_t cap = 0;
        std::vector<const void*> base_res;
        std::vector<gpu::metal::Access> base_modes;
    };
    static MappedSeqRoCache cache;
    if (cache.n != n_layers || cache.raw0 != h_layers[0].raw_qkv || cache.past0_off != h_layers[0].past_off ||
        !cache.dev_tbl) {
        const size_t need = size_t(n_layers) * sizeof(Q4GdnRoSeqLayer);
        if (!cache.dev_tbl || cache.cap < need) {
            void* p = nullptr;
            const size_t alloc_b = std::max<size_t>(need, 64ULL * sizeof(Q4GdnRoSeqLayer));
            if (gpu::malloc_device_raw(&p, alloc_b) != gpu::kSuccess)
                throw std::runtime_error("q4_gdn_commit_seqs_all_layers: Metal table alloc failed");
            cache.dev_tbl = p;
            cache.cap = alloc_b;
        }
        auto map_f = [](float* ptr) -> float* {
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            return static_cast<float*>(m);
        };
        auto* dst = static_cast<Q4GdnRoSeqLayer*>(gpu::host_view(cache.dev_tbl));
        cache.base_res.clear();
        cache.base_modes.clear();
        cache.base_res.push_back(cache.dev_tbl);
        cache.base_modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].past_off  = h_layers[i].past_off;
            dst[i].state_off = h_layers[i].state_off;
            dst[i].raw_qkv   = map_f(h_layers[i].raw_qkv);
            dst[i].qkv       = map_f(h_layers[i].qkv);
            dst[i].alpha     = map_f(h_layers[i].alpha);
            dst[i].beta      = map_f(h_layers[i].beta);
            cache.base_res.push_back(h_layers[i].raw_qkv); cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].qkv);     cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].alpha);   cache.base_modes.push_back(gpu::metal::Access::R);
            cache.base_res.push_back(h_layers[i].beta);    cache.base_modes.push_back(gpu::metal::Access::R);
        }
        cache.n = n_layers;
        cache.raw0 = h_layers[0].raw_qkv;
        cache.past0_off = h_layers[0].past_off;
    }

    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4GdnCommitSeqsArgs a;
    a.layers = cache.dev_tbl;
    a.n_layers = n_layers;
    a.n_seqs = n_seqs;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.state_blocks = state_blocks;

    std::vector<const void*> res = cache.base_res;
    std::vector<gpu::metal::Access> modes = cache.base_modes;
    res.reserve(res.size() + size_t(n_seqs));
    modes.reserve(modes.size() + size_t(n_seqs));
    for (int si = 0; si < n_seqs; ++si) {
        a.seq_state[si] = seq_states[si];
        a.first[si] = first[si];
        a.keep[si] = keep[si];
        res.push_back(seq_states[si]);
        modes.push_back(gpu::metal::Access::RW);
    }
    if (state_bf16) {
        run_bf16("q4_gdn_commit_seqs_all_layers_kernel_bf16", a, stream,
                 {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), uint32_t(n_seqs)}, 128u,
                 {res.data(), res.size(), true, nullptr, modes.data(), nullptr});
    } else {
        run("q4_gdn_commit_seqs_all_layers_kernel", a, stream,
            {uint32_t(state_blocks + conv_heads), uint32_t(n_layers), uint32_t(n_seqs)}, 128u,
            {res.data(), res.size(), true, nullptr, modes.data(), nullptr});
    }
}


// ---- Lattice-DDTree (B <= 8) Native Metal Launchers (unified with Track 2) ----


void q4_ple_conv_res_ro_tree(const float* conv_in, const float* gated, const float* w_conv,
                             const float* hist, float* ro_in, float* hidden,
                             const PolyTreeSpec* d_tree, int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16 || rows > 8) throw std::invalid_argument("q4_ple_conv_res_ro_tree: invalid shape");
    Q4Args a;
    a.p[0] = conv_in; a.p[1] = gated; a.p[2] = w_conv;
    a.p[3] = hist; a.p[4] = ro_in; a.p[5] = hidden; a.p[6] = d_tree;
    a.n[0] = channels; a.n[1] = conv_k; a.n[2] = dil; a.n[3] = rows;
    const size_t rc_b = 4ULL * size_t(rows) * size_t(channels);
    const gpu::metal::Access modes[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[7] = {rc_b, rc_b, 4ULL * size_t(channels) * size_t(conv_k),
                             4ULL * size_t(channels) * size_t(hlen), rc_b, rc_b, sizeof(PolyTreeSpec)};
    run("q4_ple_conv_res_ro_tree_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {a.p, 7u, true, nullptr, modes, sizes});
}


void q4_tree_build_dense_sel(const PolyTreeSpec* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                             int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || sel_cap <= 0) return;
    Q4Args a;
    a.p[0] = d_tree; a.p[1] = sel_ids; a.p[2] = sel_count; a.p[3] = at;
    a.pos = pos;
    a.n[0] = sel_cap;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {sizeof(PolyTreeSpec), 4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows), at ? 16ULL * size_t(rows) : 0ULL};
    run("q4_tree_build_dense_sel_kernel", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
        {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
}


void q4_ple_conv_res_ro_tree16(const float* conv_in, const float* gated, const float* w_conv,
                               const float* hist, float* ro_in, float* hidden,
                               const PolyTreeSpec16* d_tree, int channels, int conv_k, int dil, int rows, void* stream) {
    if (rows <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16 || rows > 16 || !d_tree)
        throw std::invalid_argument("q4_ple_conv_res_ro_tree16: invalid shape");
    Q4Args a;
    a.p[0] = conv_in; a.p[1] = gated; a.p[2] = w_conv;
    a.p[3] = hist; a.p[4] = ro_in; a.p[5] = hidden; a.p[6] = d_tree;
    a.n[0] = channels; a.n[1] = conv_k; a.n[2] = dil; a.n[3] = rows;
    const size_t rc_b = 4ULL * size_t(rows) * size_t(channels);
    const gpu::metal::Access modes[7] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW, gpu::metal::Access::R};
    const size_t sizes[7] = {rc_b, rc_b, 4ULL * size_t(channels) * size_t(conv_k),
                             4ULL * size_t(channels) * size_t(hlen), rc_b, rc_b, sizeof(PolyTreeSpec16)};
    run("q4_ple_conv_res_ro_tree16_kernel", a, stream, {grid_div(size_t(channels), 256u), 1u, 1u}, 256u,
        {a.p, 7u, true, nullptr, modes, sizes});
}


void q4_tree16_build_dense_sel(const PolyTreeSpec16* d_tree, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                               int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || sel_cap <= 0) return;
    if (rows > 16 || !d_tree || !sel_ids || !sel_count)
        throw std::invalid_argument("q4_tree16_build_dense_sel: invalid args");
    Q4Args a;
    a.p[0] = d_tree; a.p[1] = sel_ids; a.p[2] = sel_count; a.p[3] = at;
    a.pos = pos;
    a.n[0] = sel_cap;
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R};
    const size_t sizes[4] = {sizeof(PolyTreeSpec16), 4ULL * size_t(rows) * size_t(sel_cap),
                             4ULL * size_t(rows), at ? 16ULL * size_t(rows) : 0ULL};
    run("q4_tree16_build_dense_sel_kernel", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
        {a.p, at ? 4u : 3u, true, nullptr, modes, sizes});
}


void q4_tree16_idx_stash_pool(const float* idx_kraw, const float* w_k_norm, const float* idx_raw_ring,
                              float* ro_kraw_dst, float* spec_pool_dst, const PolyTreeSpec16* d_tree,
                              long long* tree_at_out, int idx_dim, int idx_block, int n_rot, float theta_scale,
                              int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                              const long long* at) {
    if (rows <= 0) return;
    if (rows > 16 || !d_tree)
        throw std::invalid_argument("q4_tree16_idx_stash_pool: invalid rows or null d_tree");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim & 31) != 0)
        throw std::invalid_argument("q4_tree16_idx_stash_pool: idx_dim must be a multiple of 32 up to 256");
    if (idx_block <= 0 || idx_block > 32)
        throw std::invalid_argument("q4_tree16_idx_stash_pool: idx_block must be 1..32");
    if (!idx_kraw || !ro_kraw_dst)
        throw std::invalid_argument("q4_tree16_idx_stash_pool: idx_kraw and ro_kraw_dst must be non-null");
    if (spec_pool_dst && (!w_k_norm || !idx_raw_ring))
        throw std::invalid_argument("q4_tree16_idx_stash_pool: missing pooling buffers");

    Q4Args a;
    a.p[0] = idx_kraw;
    a.p[1] = w_k_norm;
    a.p[2] = idx_raw_ring;
    a.p[3] = ro_kraw_dst;
    a.p[4] = spec_pool_dst;
    a.p[5] = d_tree;
    a.p[6] = at;
    a.p[7] = tree_at_out;
    a.pos = pos;
    a.turn0 = turn0;
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = rows;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const size_t kraw_b = 4ULL * size_t(rows) * size_t(idx_dim);
    const void* refs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nr = 0;
    refs[nr] = idx_kraw;    modes[nr] = gpu::metal::Access::R; sizes[nr++] = kraw_b;
    if (w_k_norm)      { refs[nr] = w_k_norm;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = 4ULL * size_t(idx_dim); }
    if (idx_raw_ring)  { refs[nr] = idx_raw_ring;  modes[nr] = gpu::metal::Access::R; sizes[nr++] = 4ULL * 32ULL * size_t(idx_dim); }
    refs[nr] = ro_kraw_dst; modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b;
    if (spec_pool_dst) { refs[nr] = spec_pool_dst; modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b; }
    refs[nr] = d_tree;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = sizeof(PolyTreeSpec16);
    if (at)            { refs[nr] = at;            modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows); }
    if (tree_at_out)   { refs[nr] = tree_at_out;   modes[nr] = gpu::metal::Access::W; sizes[nr++] = 16ULL * size_t(rows); }

    run("q4_tree16_idx_stash_pool_kernel", a, stream, {uint32_t(rows), 1u, 1u}, uint32_t(idx_dim),
        {refs, nr, true, nullptr, modes, sizes});
}


void q4_tree16_qsa_score_spec(const float* idx_q, const float* spec_pool, void* score,
                              const PolyTreeSpec16* d_tree, int score_stride, int max_blocks,
                              int idx_heads, int idx_dim, int idx_block, int64_t pos, int rows,
                              bool score_is_u16, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (rows > 16 || !idx_q || !spec_pool || !score || !d_tree)
        throw std::invalid_argument("q4_tree16_qsa_score_spec: invalid args");
    if (score_stride <= 0 || idx_heads <= 0 || idx_dim <= 0 || idx_block <= 0)
        throw std::invalid_argument("q4_tree16_qsa_score_spec: invalid shape");

    const bool aligned16 = (idx_dim == 128) &&
                           (((uintptr_t(idx_q) | uintptr_t(spec_pool)) & 15u) == 0u);
    Q4Args a;
    a.p[0] = idx_q;
    a.p[1] = spec_pool;
    a.p[2] = score;
    a.p[3] = d_tree;
    a.p[4] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = aligned16 ? 1 : 0;
    a.n[6] = rows;

    const void* refs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nr = 0;
    refs[nr] = idx_q;     modes[nr] = gpu::metal::Access::R;  sizes[nr++] = 4ULL * size_t(rows) * size_t(idx_heads) * size_t(idx_dim);
    refs[nr] = spec_pool; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = 4ULL * size_t(rows) * size_t(idx_dim);
    refs[nr] = score;     modes[nr] = gpu::metal::Access::RW; sizes[nr++] = (score_is_u16 ? 2ULL : 4ULL) * size_t(rows) * size_t(score_stride);
    refs[nr] = d_tree;    modes[nr] = gpu::metal::Access::R;  sizes[nr++] = sizeof(PolyTreeSpec16);
    if (at) { refs[nr] = at; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows); }

    run(score_is_u16 ? "q4_tree16_qsa_score_spec_u16_kernel" : "q4_tree16_qsa_score_spec_f32_kernel",
        a, stream, {uint32_t(rows), 1u, 1u}, 128u, {refs, nr, true, nullptr, modes, sizes});
}


void q4_tree16_remap_sel_ids(int32_t* sel_ids, int32_t* sel_count, const PolyTreeSpec16* d_tree,
                             int sel_cap, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || sel_cap <= 0) return;
    if (rows > 16 || !sel_ids || !sel_count || !d_tree)
        throw std::invalid_argument("q4_tree16_remap_sel_ids: invalid args");

    Q4Args a;
    a.p[0] = sel_ids;
    a.p[1] = sel_count;
    a.p[2] = d_tree;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = sel_cap;
    a.n[1] = rows;

    const void* refs[4]{};
    gpu::metal::Access modes[4]{};
    size_t sizes[4]{};
    size_t nr = 0;
    refs[nr] = sel_ids;   modes[nr] = gpu::metal::Access::RW; sizes[nr++] = 4ULL * size_t(rows) * size_t(sel_cap);
    refs[nr] = sel_count; modes[nr] = gpu::metal::Access::RW; sizes[nr++] = 4ULL * size_t(rows);
    refs[nr] = d_tree;    modes[nr] = gpu::metal::Access::R;  sizes[nr++] = sizeof(PolyTreeSpec16);
    if (at) { refs[nr] = at; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(rows); }

    run("q4_tree16_remap_sel_ids_kernel", a, stream, {uint32_t(rows), 1u, 1u}, 256u,
        {refs, nr, true, nullptr, modes, sizes});
}


void q4_tree16_idx_commit(const float* ro_kraw_src, const float* w_k_norm, float* idx_raw_ring,
                          void* idx_pool, bool pool_f16, int idx_dim, int idx_block, int n_rot,
                          float theta_scale, float eps, int64_t pos0, int64_t turn0, int n_keep,
                          Q4CommitPath path, void* stream, int32_t pfx_blocks) {
    if (n_keep <= 0) return;
    if (n_keep > 16)
        throw std::invalid_argument("q4_tree16_idx_commit: n_keep must be <= 16");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim & 31) != 0)
        throw std::invalid_argument("q4_tree16_idx_commit: idx_dim must be a multiple of 32 up to 256");
    if (idx_block <= 0 || n_keep > 32 - idx_block)
        throw std::invalid_argument("q4_tree16_idx_commit: requires idx_block >= 1 and n_keep <= 32 - idx_block");
    if (pos0 < 0 || pfx_blocks < 0)
        throw std::invalid_argument("q4_tree16_idx_commit: pos0 and pfx_blocks must be >= 0");
    if (!ro_kraw_src || !w_k_norm || !idx_raw_ring || !idx_pool)
        throw std::invalid_argument("q4_tree16_idx_commit: null buffer");

    Q4Args a;
    a.p[0] = ro_kraw_src;
    a.p[1] = w_k_norm;
    a.p[2] = idx_raw_ring;
    a.p[3] = idx_pool;
    a.pos = pos0;
    a.turn0 = turn0;
    pack_commit_path(&path, a.stride, a.kv_rs);
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = n_keep;
    a.pfx_blocks = pfx_blocks;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const void* refs[4] = {ro_kraw_src, w_k_norm, idx_raw_ring, idx_pool};
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::RW, gpu::metal::Access::RW};
    const size_t sizes[4] = {0ULL, 4ULL * size_t(idx_dim), 4ULL * 32ULL * size_t(idx_dim), 0ULL};
    run(pool_f16 ? "q4_tree16_idx_commit_f16_kernel" : "q4_tree16_idx_commit_kernel",
        a, stream, {1u, 1u, 1u}, uint32_t(idx_dim),
        {refs, 4u, true, nullptr, modes, sizes});
}


void q4_kv_compact_all_layers(const Q4KvCompactLayer* d_layers, int n_layers, int kv_mode,
                              int n_kv, int head_dim, size_t q8_rs, int64_t pos0, int n_keep,
                              Q4CommitPath path, void* stream, int64_t pfx_len) {
    if (n_layers <= 0 || n_keep <= 1) return;
    if (pfx_len < 0) throw std::invalid_argument("q4_kv_compact_all_layers: negative pfx_len");
    if (pfx_len > 0 && pos0 < pfx_len) return;
    const auto* hl = static_cast<const Q4KvCompactLayer*>(gpu::host_view(d_layers));
    if (!hl) throw std::runtime_error("q4_kv_compact_all_layers: d_layers has no Metal host_view");

    static MappedLayerTableCache<Q4KvCompactLayer> cache;
    std::lock_guard<std::mutex> lk(cache.mu);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    const bool hit = (!cache.has_host_mapped && cache.src == d_layers && cache.n == n_layers &&
                      cache.dev_tbl != nullptr && same_kv_compact_layers(cache.host_copy, hl, n_layers));
    if (!hit) {
        auto* dst = cache.prepare_write(n_layers, stream, capturing, "q4_kv_compact_all_layers");
        auto map_p = [&](void* ptr) -> void* {
            if (!ptr) return nullptr;
            void* m = nullptr;
            auto rc = gpu::host_device_pointer_raw(&m, ptr);
            if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
            if (m != ptr) cache.has_host_mapped = true;
            return m;
        };
        cache.refs.clear();
        cache.modes.clear();
        cache.refs.reserve(1u + size_t(n_layers) * 6u);
        cache.modes.reserve(1u + size_t(n_layers) * 6u);
        cache.refs.push_back(cache.dev_tbl);
        cache.modes.push_back(gpu::metal::Access::R);
        for (int i = 0; i < n_layers; ++i) {
            dst[i].k_primary = map_p(hl[i].k_primary);
            dst[i].v_primary = map_p(hl[i].v_primary);
            dst[i].k_aux     = map_p(hl[i].k_aux);
            dst[i].v_aux     = map_p(hl[i].v_aux);
            dst[i].k_q4      = map_p(hl[i].k_q4);
            dst[i].v_q4      = map_p(hl[i].v_q4);
            for (void* raw : {hl[i].k_primary, hl[i].v_primary, hl[i].k_aux, hl[i].v_aux, hl[i].k_q4, hl[i].v_q4}) {
                if (raw) { cache.refs.push_back(raw); cache.modes.push_back(gpu::metal::Access::RW); }
            }
        }
        cache.src = d_layers;
        cache.n = n_layers;
        cache.host_copy.assign(hl, hl + n_layers);
    }
    cache.note_use(stream, capturing);

    const size_t elems = size_t(n_kv) * size_t(head_dim);
    Q4Args a;
    a.p[0] = cache.dev_tbl;
    a.pos = pos0;
    pack_commit_path(&path, a.stride, a.kv_rs);
    a.v_rs = uint64_t(q8_rs);
    a.pfx_len = int32_t(pfx_len);
    a.n[0] = kv_mode; a.n[1] = n_kv; a.n[2] = head_dim; a.n[3] = n_keep;
    run("q4_kv_compact_all_layers_kernel", a, stream, {grid_div(elems, 256u), uint32_t(n_layers), 1u}, 256u,
        {cache.refs.data(), cache.refs.size(), true, nullptr, cache.modes.data(), nullptr});
}

void q4_compact_rows_f32(float* buf, size_t row_floats, int n_keep, Q4CommitPath path, void* stream) {
    if (!buf || row_floats == 0 || n_keep <= 1) return;
    Q4Args a;
    a.p[0] = buf;
    pack_commit_path(&path, a.stride, a.kv_rs);
    a.v_rs = uint64_t(row_floats);
    a.n[0] = n_keep;
    const gpu::metal::Access modes[1] = {gpu::metal::Access::RW};
    const size_t sizes[1] = {0ULL};
    run("q4_compact_rows_f32_kernel", a, stream, {grid_div(row_floats, 256u), 1u, 1u}, 256u,
        {a.p, 1u, true, nullptr, modes, sizes});
}


void q4_gdn_decode_fused_ro_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                 const float* dt, const float* a_vec, const float* state, const float* o_norm,
                                 float* out, void* out_xq, const PolyTreeSpec* d_tree,
                                 int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                 bool state_bf16) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 8) throw std::invalid_argument("q4_gdn_decode_fused_ro_tree: requires s_dim==128 and rows<=8");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t head_b = 4ULL * size_t(v_heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    {
        Q4Args a;
        a.p[0] = qkv_gate; a.p[1] = beta_alpha; a.p[2] = conv_w; a.p[3] = past;
        a.p[4] = ro_raw_qkv; a.p[5] = ro_qkv; a.p[6] = ro_alpha; a.p[7] = ro_beta;
        a.p[8] = dt; a.p[9] = a_vec; a.p[10] = d_tree;
        a.n[0] = s_dim; a.n[1] = k_heads; a.n[2] = v_heads; a.n[3] = rows;
        a.f[0] = eps;
        const gpu::metal::Access m1[11] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t s1[11] = {qg_b, ba_b, cw_b, past_b, qkv_b, qkv_b, gate_b, gate_b, head_b, head_b, sizeof(PolyTreeSpec)};
        run("q4_gdn_conv_l2_gates_ro_tree_kernel", a, stream, {uint32_t(conv_heads + 1), 1u, 1u}, 128u,
            {a.p, 11u, true, nullptr, m1, s1});
    }
    {
        Q4Args a;
        a.p[0] = ro_qkv; a.p[1] = ro_alpha; a.p[2] = ro_beta; a.p[3] = state; a.p[4] = out; a.p[5] = d_tree;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[2] = k_heads; a.n[3] = rows;
        const gpu::metal::Access m2[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t s2[6] = {qkv_b, gate_b, gate_b, state_b, out_b, sizeof(PolyTreeSpec)};
        const int blocks = v_heads * (s_dim / 4);
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_ro_tree_128_kernel_bf16", a, stream, {uint32_t(blocks), 1u, 1u}, 128u,
                     {a.p, 6u, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_ro_tree_128_kernel", a, stream, {uint32_t(blocks), 1u, 1u}, 128u,
                {a.p, 6u, true, nullptr, m2, s2});
        }
    }
    {
        Q4Args a;
        a.p[0] = qkv_gate; a.p[10] = o_norm; a.p[11] = out; a.p[12] = out_xq;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[4] = conv_dim;
        a.f[0] = eps;
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, 4ULL * size_t(s_dim), out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1u, 1u}, 128u, {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}

void q4_gdn_decode_fused_ro_tree16(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                   const float* past, float* ro_raw_qkv, float* ro_qkv, float* ro_alpha, float* ro_beta,
                                   const float* dt, const float* a_vec, const float* state, const float* o_norm,
                                   float* out, void* out_xq, const PolyTreeSpec16* d_tree,
                                   int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                                   bool state_bf16) {
    if (rows <= 0) return;
    if (s_dim != 128 || rows > 16)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_tree16: requires s_dim==128 and rows<=16");
    if (!d_tree) throw std::invalid_argument("q4_gdn_decode_fused_ro_tree16: d_tree must be non-null");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_b = 4ULL * size_t(rows) * size_t(conv_dim + d_inner);
    const size_t qkv_b = 4ULL * size_t(rows) * size_t(conv_dim);
    const size_t gate_b = 4ULL * size_t(rows) * size_t(v_heads);
    const size_t state_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(rows) * size_t(d_inner);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, rows) : 0ULL;

    metal_detail::q4_gdn_conv_l2_gates_ro_tree16_launch(
        qkv_gate, beta_alpha, conv_w, past, ro_raw_qkv, ro_qkv, ro_alpha, ro_beta,
        dt, a_vec, d_tree, s_dim, v_heads, k_heads, rows, eps, stream);

    {
        Q4Args a;
        a.p[0] = ro_qkv; a.p[1] = ro_alpha; a.p[2] = ro_beta; a.p[3] = state; a.p[4] = out; a.p[5] = d_tree;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[2] = k_heads; a.n[3] = rows;
        const gpu::metal::Access m2[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R};
        const size_t s2[6] = {qkv_b, gate_b, gate_b, state_b, out_b, sizeof(PolyTreeSpec16)};
        const int blocks = v_heads * (s_dim / 4);
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, state_b + qkv_b + 2ULL * gate_b + out_b,
                                        6ULL * uint64_t(rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
        }
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_ro_tree16_128_kernel_bf16", a, stream, {uint32_t(blocks), 1u, 1u}, 128u,
                     {a.p, 6u, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_ro_tree16_128_kernel", a, stream, {uint32_t(blocks), 1u, 1u}, 128u,
                {a.p, 6u, true, nullptr, m2, s2});
        }
    }
    {
        Q4Args a;
        a.p[0] = qkv_gate; a.p[10] = o_norm; a.p[11] = out; a.p[12] = out_xq;
        a.n[0] = s_dim; a.n[1] = v_heads; a.n[4] = conv_dim;
        a.f[0] = eps;
        const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
        const gpu::metal::Access m3[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW, gpu::metal::Access::W};
        const size_t s3[4] = {qg_b, 4ULL * size_t(s_dim), out_b, xq_b};
        run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a, stream,
            {uint32_t(rows * v_heads), 1u, 1u}, 128u, {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
    }
}


// ---- Multi-Sequence 64-Way RO-PLE / RO-GDN & Generic Metal Mini-Tree (B <= 8) Launchers ----

namespace {

inline int fill_tree_seqs_args(Q4TreeSeqsArgs& a, const Q4TreeSeqsDesc& desc, int total_rows, const char* fn) {
    if (desc.n_seqs <= 0 || desc.n_seqs > Q4TreeSeqsDesc::kMaxSeqs)
        throw std::invalid_argument(std::string(fn) + ": desc.n_seqs must be 1..kMaxSeqs");
    if (!desc.d_trees)
        throw std::invalid_argument(std::string(fn) + ": desc.d_trees must be non-null");
    if (!desc.at)
        throw std::invalid_argument(std::string(fn) + ": desc.at must be non-null");
    a.n_seqs = desc.n_seqs;
    a.total_rows = total_rows;
    a.d_trees = static_cast<const PolyTreeSpec*>(map_metal_dev_ptr(desc.d_trees));
    a.at = static_cast<const long long*>(map_metal_dev_ptr(desc.at));
    int max_tree_idx = 0;
    for (int si = 0; si < desc.n_seqs; ++si) {
        if (desc.first[si] < 0 || desc.rows[si] < 1 || desc.rows[si] > 8 ||
            desc.first[si] + desc.rows[si] > total_rows)
            throw std::invalid_argument(std::string(fn) + ": invalid segment range");
        if (desc.tree_idx[si] < 0)
            throw std::invalid_argument(std::string(fn) + ": tree_idx must be >= 0");
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = desc.first[si] + desc.rows[si];
            const int end_j = desc.first[sj] + desc.rows[sj];
            if (!(end_i <= desc.first[sj] || end_j <= desc.first[si]))
                throw std::invalid_argument(std::string(fn) + ": overlapping segments");
        }
        a.first[si] = desc.first[si];
        a.rows[si] = desc.rows[si];
        a.tree_idx[si] = desc.tree_idx[si];
        if (desc.tree_idx[si] > max_tree_idx) max_tree_idx = desc.tree_idx[si];
    }
    return max_tree_idx;
}

}  // namespace

void q4_ple_conv_res_ro_seqs(const float* conv_in, const float* gated, const float* w_conv,
                             const Q4PleRoSeqs& segs, float* ro_in, float* hidden,
                             int channels, int conv_k, int dil, int total_rows, void* stream) {
    if (total_rows <= 0 || channels <= 0 || segs.n <= 0) return;
    if (segs.n > Q4PleRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs: segs.n exceeds kMaxSeqs");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs: hist_len must be 1..16");

    Q4PleRoSeqsArgs a;
    a.p[0] = conv_in;
    a.p[1] = gated;
    a.p[2] = w_conv;
    a.p[3] = ro_in;
    a.p[4] = hidden;
    a.channels = channels;
    a.conv_k = conv_k;
    a.dil = dil;
    a.n_seqs = segs.n;
    a.total_rows = total_rows;

    const void* refs[5 + Q4PleRoSeqs::kMaxSeqs]{};
    gpu::metal::Access modes[5 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t sizes[5 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t nr = 0;
    const size_t row_b = 4ULL * size_t(total_rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    refs[nr] = conv_in; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = gated;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = w_conv;  modes[nr] = gpu::metal::Access::R;  sizes[nr++] = 4ULL * size_t(channels) * size_t(conv_k);
    refs[nr] = ro_in;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = row_b;
    refs[nr] = hidden;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = row_b;
    for (int si = 0; si < segs.n; ++si) {
        if (segs.first[si] < 0 || segs.rows[si] < 1 || segs.first[si] + segs.rows[si] > total_rows || !segs.hist[si])
            throw std::invalid_argument("q4_ple_conv_res_ro_seqs: invalid segment range or null hist");
        a.first[si] = segs.first[si];
        a.rows[si] = segs.rows[si];
        a.hist[si] = map_metal_dev_ptr(segs.hist[si]);
        refs[nr] = segs.hist[si];
        modes[nr] = gpu::metal::Access::R;
        sizes[nr++] = hist_b;
    }
    run("q4_ple_conv_res_ro_seqs_kernel", a, stream,
        {grid_div(size_t(channels), 256u), uint32_t(segs.n), 1u}, 256u,
        {refs, nr, true, nullptr, modes, sizes});
}

void q4_ple_hist_commit_seqs(const Q4PleCommitItem* items, int n_items,
                             int channels, int conv_k, int dil, void* stream) {
    if (!items || n_items <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_hist_commit_seqs: hist_len must be 1..16");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_ple_hist_commit_seqs: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4PleCommitItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 16u, size_t(n_items) * 2u + 1u, stream,
                             "q4_ple_hist_commit_seqs", dev_tbl);
    int active = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].n_keep = it.n_keep;
        dst[i]._pad = 0;
        if (it.n_keep <= 0) {
            dst[i].hist = nullptr;
            dst[i].ro_in = nullptr;
            continue;
        }
        ++active;
        dst[i].hist  = static_cast<float*>(map_metal_dev_ptr(it.hist));
        dst[i].ro_in = static_cast<const float*>(map_metal_dev_ptr(it.ro_in));
        ring.add_ref(it.hist, gpu::metal::Access::RW);
        ring.add_ref(it.ro_in, gpu::metal::Access::R);
    }
    if (active == 0) return;

    Q4Args a;
    a.p[0] = dev_tbl;
    a.n[0] = channels;
    a.n[1] = hlen;
    run("q4_ple_hist_commit_seqs_kernel", a, stream,
        {grid_div(size_t(channels), 256u), uint32_t(n_items), 1u}, 256u,
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
}

void q4_gdn_decode_fused_ro_seqs(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                 const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                                 float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                 const float* o_norm, float* out, void* out_xq,
                                 int s_dim, int v_heads, int k_heads, int total_rows,
                                 float eps, void* stream, bool state_bf16) {
    if (total_rows <= 0 || segs.n <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs: requires s_dim == 128");
    if (segs.n > Q4GdnRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs: segs.n exceeds kMaxSeqs");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs: out_xq requires v_heads * s_dim % 32 == 0");

    for (int si = 0; si < segs.n; ++si) {
        if (segs.first[si] < 0 || segs.rows[si] < 1 || segs.first[si] + segs.rows[si] > total_rows ||
            !segs.past[si] || !segs.state[si])
            throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs: invalid segment range or null state");
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;

    Q4GdnSeqsArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = ro_qkv;
    a.p[4] = ro_alpha;
    a.p[5] = ro_beta;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    a.p[9] = ro_raw_qkv;
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    for (int si = 0; si < segs.n; ++si) {
        a.state[si] = segs.past[si];
        a.first[si] = segs.first[si];
        a.rows[si] = segs.rows[si];
    }
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,
                                    qg_b + ba_b + cw_b + past_b * uint64_t(segs.n) + 2ULL * qkv_b + 2ULL * ab_b,
                                    10ULL * uint64_t(total_rows) * uint64_t(conv_dim)});
    }
    {
        const void* r1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s1[9 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r1[nr] = qkv_gate;   m1[nr] = gpu::metal::Access::R; s1[nr++] = qg_b;
        r1[nr] = beta_alpha; m1[nr] = gpu::metal::Access::R; s1[nr++] = ba_b;
        r1[nr] = conv_w;     m1[nr] = gpu::metal::Access::R; s1[nr++] = cw_b;
        r1[nr] = ro_qkv;     m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_raw_qkv; m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_alpha;   m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = ro_beta;    m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = dt;         m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = a_vec;      m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        for (int si = 0; si < segs.n; ++si) {
            r1[nr] = segs.past[si]; m1[nr] = gpu::metal::Access::R; s1[nr++] = past_b;
        }
        run("q4_gdn_conv_l2_gates_ro_seqs_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(segs.n), 1u}, uint32_t(s_dim),
            {r1, nr, true, nullptr, m1, s1});
    }

    for (int si = 0; si < segs.n; ++si) a.state[si] = segs.state[si];
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,
                                    st_b * uint64_t(segs.n) + qkv_b + 2ULL * ab_b + out_b,
                                    6ULL * uint64_t(total_rows) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    {
        const void* r2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s2[4 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r2[nr] = ro_qkv;   m2[nr] = gpu::metal::Access::R; s2[nr++] = qkv_b;
        r2[nr] = ro_alpha; m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = ro_beta;  m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = out;      m2[nr] = gpu::metal::Access::W; s2[nr++] = out_b;
        for (int si = 0; si < segs.n; ++si) {
            r2[nr] = segs.state[si]; m2[nr] = gpu::metal::Access::R; s2[nr++] = st_b;
        }
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_ro_128_seqs_kernel_bf16", a, stream,
                     {uint32_t(v_heads * (s_dim / 4)), uint32_t(segs.n), 1u}, 128u,
                     {r2, nr, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_ro_128_seqs_kernel", a, stream,
                {uint32_t(v_heads * (s_dim / 4)), uint32_t(segs.n), 1u}, 128u,
                {r2, nr, true, nullptr, m2, s2});
        }
    }

    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                      gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t s3[4] = {qg_b, on_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(total_rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
}

void q4_gdn_decode_fused_ro_seqs_tree(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                                      const Q4GdnRoSeqsTree& segs, float* ro_raw_qkv, float* ro_qkv,
                                      float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                                      const float* o_norm, float* out, void* out_xq,
                                      int s_dim, int v_heads, int k_heads, int total_rows,
                                      float eps, void* stream, bool state_bf16) {
    if (total_rows <= 0 || segs.base.n <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: requires s_dim == 128");
    if (segs.base.n > Q4GdnRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: segs.base.n exceeds kMaxSeqs");
    if (!segs.d_trees)
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: segs.d_trees must be non-null");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    if (out_xq && (d_inner % 32 != 0))
        throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: out_xq requires v_heads * s_dim % 32 == 0");

    int max_tree_idx = 0;
    for (int si = 0; si < segs.base.n; ++si) {
        if (segs.base.first[si] < 0 || segs.base.rows[si] < 1 || segs.base.rows[si] > 8 ||
            segs.base.first[si] + segs.base.rows[si] > total_rows ||
            !segs.base.past[si] || !segs.base.state[si])
            throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: invalid segment range or null state");
        if (segs.tree_idx[si] < 0)
            throw std::invalid_argument("q4_gdn_decode_fused_ro_seqs_tree: tree_idx must be >= 0");
        if (segs.tree_idx[si] > max_tree_idx) max_tree_idx = segs.tree_idx[si];
    }

    const size_t qg_b = 4ULL * size_t(total_rows) * size_t(conv_dim + d_inner);
    const size_t ba_b = 4ULL * size_t(total_rows) * size_t(2 * v_heads);
    const size_t cw_b = 4ULL * size_t(conv_dim) * 4ULL;
    const size_t past_b = 4ULL * size_t(conv_dim) * 3ULL;
    const size_t qkv_b = 4ULL * size_t(total_rows) * size_t(conv_dim);
    const size_t ab_b = 4ULL * size_t(total_rows) * size_t(v_heads);
    const size_t vh_b = 4ULL * size_t(v_heads);
    const size_t st_b = (state_bf16 ? 2ULL : 4ULL) * size_t(v_heads) * size_t(s_dim) * size_t(s_dim);
    const size_t out_b = 4ULL * size_t(total_rows) * size_t(d_inner);
    const size_t on_b = 4ULL * size_t(s_dim);
    const size_t xq_b = out_xq ? q8_bytes(d_inner, total_rows) : 0ULL;
    const size_t tree_b = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec);

    Q4GdnRoSeqsTreeArgs a;
    a.p[0] = qkv_gate;
    a.p[1] = beta_alpha;
    a.p[2] = conv_w;
    a.p[3] = ro_qkv;
    a.p[4] = ro_alpha;
    a.p[5] = ro_beta;
    a.p[6] = dt;
    a.p[7] = a_vec;
    a.p[8] = out;
    a.p[9] = ro_raw_qkv;
    a.d_trees = static_cast<const PolyTreeSpec*>(map_metal_dev_ptr(segs.d_trees));
    a.s_dim = s_dim;
    a.v_heads = v_heads;
    a.k_heads = k_heads;
    a.total_rows = total_rows;
    a.n_seqs = segs.base.n;
    a.conv_dim = conv_dim;
    a.eps = eps;

    for (int si = 0; si < segs.base.n; ++si) {
        a.state[si] = map_metal_dev_ptr(segs.base.past[si]);
        a.first[si] = segs.base.first[si];
        a.rows[si] = segs.base.rows[si];
        a.tree_idx[si] = segs.tree_idx[si];
    }
    {
        const void* r1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s1[10 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r1[nr] = qkv_gate;     m1[nr] = gpu::metal::Access::R; s1[nr++] = qg_b;
        r1[nr] = beta_alpha;   m1[nr] = gpu::metal::Access::R; s1[nr++] = ba_b;
        r1[nr] = conv_w;       m1[nr] = gpu::metal::Access::R; s1[nr++] = cw_b;
        r1[nr] = ro_qkv;       m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_raw_qkv;   m1[nr] = gpu::metal::Access::W; s1[nr++] = qkv_b;
        r1[nr] = ro_alpha;     m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = ro_beta;      m1[nr] = gpu::metal::Access::W; s1[nr++] = ab_b;
        r1[nr] = dt;           m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = a_vec;        m1[nr] = gpu::metal::Access::R; s1[nr++] = vh_b;
        r1[nr] = segs.d_trees; m1[nr] = gpu::metal::Access::R; s1[nr++] = tree_b;
        for (int si = 0; si < segs.base.n; ++si) {
            r1[nr] = segs.base.past[si]; m1[nr] = gpu::metal::Access::R; s1[nr++] = past_b;
        }
        run("q4_gdn_conv_l2_gates_ro_seqs_tree_kernel", a, stream,
            {uint32_t(conv_heads + 1), uint32_t(segs.base.n), 1u}, uint32_t(s_dim),
            {r1, nr, true, nullptr, m1, s1});
    }

    for (int si = 0; si < segs.base.n; ++si) a.state[si] = map_metal_dev_ptr(segs.base.state[si]);
    {
        const void* r2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        gpu::metal::Access m2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t s2[5 + Q4GdnRoSeqs::kMaxSeqs]{};
        size_t nr = 0;
        r2[nr] = ro_qkv;       m2[nr] = gpu::metal::Access::R; s2[nr++] = qkv_b;
        r2[nr] = ro_alpha;     m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = ro_beta;      m2[nr] = gpu::metal::Access::R; s2[nr++] = ab_b;
        r2[nr] = out;          m2[nr] = gpu::metal::Access::W; s2[nr++] = out_b;
        r2[nr] = segs.d_trees; m2[nr] = gpu::metal::Access::R; s2[nr++] = tree_b;
        for (int si = 0; si < segs.base.n; ++si) {
            r2[nr] = segs.base.state[si]; m2[nr] = gpu::metal::Access::R; s2[nr++] = st_b;
        }
        if (state_bf16) {
            run_bf16("q4_gdn_state_reg_ro_seqs_tree_128_kernel_bf16", a, stream,
                     {uint32_t(v_heads * (s_dim / 4)), uint32_t(segs.base.n), 1u}, 128u,
                     {r2, nr, true, nullptr, m2, s2});
        } else {
            run("q4_gdn_state_reg_ro_seqs_tree_128_kernel", a, stream,
                {uint32_t(v_heads * (s_dim / 4)), uint32_t(segs.base.n), 1u}, 128u,
                {r2, nr, true, nullptr, m2, s2});
        }
    }

    Q4Args a3;
    a3.p[0] = qkv_gate;
    a3.p[10] = o_norm;
    a3.p[11] = out;
    a3.p[12] = out_xq;
    a3.n[0] = s_dim;
    a3.n[1] = v_heads;
    a3.n[4] = conv_dim;
    a3.f[0] = eps;
    const void* r3[4] = {qkv_gate, o_norm, out, out_xq};
    const gpu::metal::Access m3[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                      gpu::metal::Access::RW, gpu::metal::Access::W};
    const size_t s3[4] = {qg_b, on_b, out_b, xq_b};
    run(out_xq ? "q4_gdn_out_sigmoid_quant_1" : "q4_gdn_out_sigmoid_quant_0", a3, stream,
        {uint32_t(total_rows * v_heads), 1u, 1u}, uint32_t(s_dim),
        {r3, out_xq ? 4u : 3u, true, nullptr, m3, s3});
}

void q4_gdn_commit_all_layers_seqs(const Q4GdnRoCommitItem* items, int n_items,
                                   int s_dim, int v_heads, int k_heads, void* stream,
                                   bool state_bf16) {
    if (!items || n_items <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_commit_all_layers_seqs: requires s_dim == 128");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_gdn_commit_all_layers_seqs: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4GdnRoCommitItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 128u, size_t(n_items) * 6u + 1u, stream,
                             "q4_gdn_commit_all_layers_seqs", dev_tbl);
    int active = 0;
    int total_keep = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].n_keep = it.n_keep;
        dst[i]._pad = 0;
        if (it.n_keep <= 0) {
            dst[i].past = dst[i].state = nullptr;
            dst[i].raw_qkv = dst[i].qkv = dst[i].alpha = dst[i].beta = nullptr;
            continue;
        }
        ++active;
        total_keep += it.n_keep;
        dst[i].past    = static_cast<float*>(map_metal_dev_ptr(it.past));
        dst[i].state   = static_cast<float*>(map_metal_dev_ptr(it.state));
        dst[i].raw_qkv = static_cast<const float*>(map_metal_dev_ptr(it.raw_qkv));
        dst[i].qkv     = static_cast<const float*>(map_metal_dev_ptr(it.qkv));
        dst[i].alpha   = static_cast<const float*>(map_metal_dev_ptr(it.alpha));
        dst[i].beta    = static_cast<const float*>(map_metal_dev_ptr(it.beta));
        ring.add_ref(it.past,    gpu::metal::Access::RW);
        ring.add_ref(it.state,   gpu::metal::Access::RW);
        ring.add_ref(it.raw_qkv, gpu::metal::Access::R);
        ring.add_ref(it.qkv,     gpu::metal::Access::R);
        ring.add_ref(it.alpha,   gpu::metal::Access::R);
        ring.add_ref(it.beta,    gpu::metal::Access::R);
    }
    if (active == 0) return;

    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4Args a;
    a.p[0] = dev_tbl;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[4] = state_blocks;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t st_b =
            (state_bf16 ? 2ULL : 4ULL) * uint64_t(active) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(total_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    if (state_bf16) {
        run_bf16("q4_gdn_commit_all_layers_seqs_kernel_bf16", a, stream,
                 {uint32_t(state_blocks + conv_heads), uint32_t(n_items), 1u}, 128u,
                 {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
    } else {
        run("q4_gdn_commit_all_layers_seqs_kernel", a, stream,
            {uint32_t(state_blocks + conv_heads), uint32_t(n_items), 1u}, 128u,
            {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
    }
}

void q4_ple_conv_res_ro_seqs_tree(const float* conv_in, const float* gated, const float* w_conv,
                                  const Q4PleRoSeqsTree& segs, float* ro_in, float* hidden,
                                  int channels, int conv_k, int dil, int total_rows, void* stream) {
    if (total_rows <= 0 || channels <= 0 || segs.base.n <= 0) return;
    if (segs.base.n > Q4PleRoSeqs::kMaxSeqs)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: segs.base.n exceeds kMaxSeqs");
    if (!segs.d_trees)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: segs.d_trees must be non-null");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: hist_len must be 1..16");
    if (!conv_in || !gated || !w_conv || !ro_in || !hidden)
        throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: null tensor buffer");

    Q4PleRoSeqsTreeArgs a;
    a.p[0] = map_metal_dev_ptr(conv_in);
    a.p[1] = map_metal_dev_ptr(gated);
    a.p[2] = map_metal_dev_ptr(w_conv);
    a.p[3] = map_metal_dev_ptr(ro_in);
    a.p[4] = map_metal_dev_ptr(hidden);
    a.d_trees = static_cast<const PolyTreeSpec*>(map_metal_dev_ptr(segs.d_trees));
    a.channels = channels;
    a.conv_k = conv_k;
    a.dil = dil;
    a.n_seqs = segs.base.n;
    a.total_rows = total_rows;

    const void* refs[6 + Q4PleRoSeqs::kMaxSeqs]{};
    gpu::metal::Access modes[6 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t sizes[6 + Q4PleRoSeqs::kMaxSeqs]{};
    size_t nr = 0;
    const size_t row_b = 4ULL * size_t(total_rows) * size_t(channels);
    const size_t hist_b = 4ULL * size_t(channels) * size_t(hlen);
    refs[nr] = conv_in; modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = gated;   modes[nr] = gpu::metal::Access::R;  sizes[nr++] = row_b;
    refs[nr] = w_conv;  modes[nr] = gpu::metal::Access::R;  sizes[nr++] = 4ULL * size_t(channels) * size_t(conv_k);
    refs[nr] = ro_in;   modes[nr] = gpu::metal::Access::W;  sizes[nr++] = row_b;
    refs[nr] = hidden;  modes[nr] = gpu::metal::Access::RW; sizes[nr++] = row_b;

    int max_tree_idx = 0;
    for (int si = 0; si < segs.base.n; ++si) {
        if (segs.base.first[si] < 0 || segs.base.rows[si] < 1 || segs.base.rows[si] > 8 ||
            segs.base.first[si] + segs.base.rows[si] > total_rows || !segs.base.hist[si])
            throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: invalid segment range or null hist");
        if (segs.tree_idx[si] < 0)
            throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: tree_idx must be >= 0");
        for (int sj = 0; sj < si; ++sj) {
            const int end_i = segs.base.first[si] + segs.base.rows[si];
            const int end_j = segs.base.first[sj] + segs.base.rows[sj];
            if (!(end_i <= segs.base.first[sj] || end_j <= segs.base.first[si]))
                throw std::invalid_argument("q4_ple_conv_res_ro_seqs_tree: overlapping segments");
        }
        a.first[si] = segs.base.first[si];
        a.rows[si] = segs.base.rows[si];
        a.tree_idx[si] = segs.tree_idx[si];
        a.hist[si] = map_metal_dev_ptr(segs.base.hist[si]);
        if (segs.tree_idx[si] > max_tree_idx) max_tree_idx = segs.tree_idx[si];
        refs[nr] = segs.base.hist[si];
        modes[nr] = gpu::metal::Access::R;
        sizes[nr++] = hist_b;
    }
    refs[nr] = segs.d_trees;
    modes[nr] = gpu::metal::Access::R;
    sizes[nr++] = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec);

    run("q4_ple_conv_res_ro_seqs_tree_kernel", a, stream,
        {grid_div(size_t(channels), 256u), uint32_t(segs.base.n), 1u}, 256u,
        {refs, nr, true, nullptr, modes, sizes});
}

void q4_tree_build_dense_sel_seqs(const Q4TreeSeqsDesc& desc, int32_t* sel_ids, int sel_cap,
                                  int32_t* sel_count, int total_rows, void* stream) {
    if (total_rows <= 0 || sel_cap <= 0 || desc.n_seqs <= 0) return;
    if (!sel_ids || !sel_count)
        throw std::invalid_argument("q4_tree_build_dense_sel_seqs: sel_ids and sel_count must be non-null");

    Q4TreeSeqsArgs a;
    const int max_tree_idx = fill_tree_seqs_args(a, desc, total_rows, "q4_tree_build_dense_sel_seqs");
    a.p[0] = map_metal_dev_ptr(sel_ids);
    a.p[1] = map_metal_dev_ptr(sel_count);
    a.n[0] = sel_cap;

    const void* refs[4] = {sel_ids, sel_count, desc.d_trees, desc.at};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(total_rows) * size_t(sel_cap),
                             4ULL * size_t(total_rows),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec),
                             16ULL * size_t(total_rows)};
    run("q4_tree_build_dense_sel_seqs_kernel", a, stream,
        {uint32_t(total_rows), 1u, 1u}, 256u,
        {refs, 4u, true, nullptr, modes, sizes});
}

void q4_tree_idx_stash_pool_seqs(const float* idx_kraw, const float* w_k_norm, const float* const* idx_raw_rings,
                                 float* ro_kraw_dst, float* spec_pool_dst, const Q4TreeSeqsDesc& desc,
                                 int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                                 int total_rows, float eps, void* stream) {
    if (total_rows <= 0 || desc.n_seqs <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: idx_dim must be a multiple of 32 up to 256");
    if (idx_block < 1)
        throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: idx_block must be >= 1");
    if (!idx_kraw || !ro_kraw_dst)
        throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: idx_kraw and ro_kraw_dst must be non-null");
    if (spec_pool_dst && (!w_k_norm || !idx_raw_rings))
        throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: missing pooling buffers");
    if (spec_pool_dst && idx_block > kIdxRawRing)
        throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: idx_block exceeds ring size");

    Q4TreeSeqsArgs a;
    const int max_tree_idx = fill_tree_seqs_args(a, desc, total_rows, "q4_tree_idx_stash_pool_seqs");
    a.p[0] = map_metal_dev_ptr(idx_kraw);
    a.p[1] = map_metal_dev_ptr(w_k_norm);
    a.p[2] = map_metal_dev_ptr(ro_kraw_dst);
    a.p[3] = map_metal_dev_ptr(spec_pool_dst);
    a.n[0] = idx_dim;
    a.n[1] = idx_block;
    a.n[2] = n_rot;
    a.n[3] = sections;
    a.f[0] = theta_scale;
    a.f[1] = eps;

    const size_t kraw_b = 4ULL * size_t(total_rows) * size_t(idx_dim);
    const size_t norm_b = 4ULL * size_t(idx_dim);
    const size_t ring_b = 4ULL * size_t(kIdxRawRing) * size_t(idx_dim);

    const void* refs[6 + Q4TreeSeqsDesc::kMaxSeqs]{};
    gpu::metal::Access modes[6 + Q4TreeSeqsDesc::kMaxSeqs]{};
    size_t sizes[6 + Q4TreeSeqsDesc::kMaxSeqs]{};
    size_t nr = 0;
    refs[nr] = idx_kraw;     modes[nr] = gpu::metal::Access::R; sizes[nr++] = kraw_b;
    refs[nr] = ro_kraw_dst;  modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b;
    refs[nr] = desc.d_trees; modes[nr] = gpu::metal::Access::R; sizes[nr++] = size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec);
    refs[nr] = desc.at;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = 16ULL * size_t(total_rows);
    if (spec_pool_dst) {
        refs[nr] = w_k_norm;      modes[nr] = gpu::metal::Access::R; sizes[nr++] = norm_b;
        refs[nr] = spec_pool_dst; modes[nr] = gpu::metal::Access::W; sizes[nr++] = kraw_b;
        for (int si = 0; si < desc.n_seqs; ++si) {
            if (!idx_raw_rings[si])
                throw std::invalid_argument("q4_tree_idx_stash_pool_seqs: null idx_raw_rings entry");
            a.rings[si] = map_metal_dev_ptr(idx_raw_rings[si]);
            bool dup = false;
            for (size_t k = 6; k < nr; ++k) {
                if (refs[k] == idx_raw_rings[si]) { dup = true; break; }
            }
            if (!dup) {
                refs[nr] = idx_raw_rings[si];
                modes[nr] = gpu::metal::Access::R;
                sizes[nr++] = ring_b;
            }
        }
    }

    run("q4_tree_idx_stash_pool_seqs_kernel", a, stream,
        {uint32_t(total_rows), 1u, 1u}, uint32_t(idx_dim),
        {refs, nr, true, nullptr, modes, sizes});
}

void q4_tree_qsa_score_spec_seqs(const float* idx_q, const float* spec_pool, float* score,
                                 const Q4TreeSeqsDesc& desc, int score_stride, int max_blocks,
                                 int idx_heads, int idx_dim, int idx_block, int total_rows, void* stream) {
    if (total_rows <= 0 || max_blocks <= 0 || desc.n_seqs <= 0 || !spec_pool) return;
    if (!idx_q || !score)
        throw std::invalid_argument("q4_tree_qsa_score_spec_seqs: idx_q and score must be non-null");
    if (idx_block < 1 || idx_dim < 1 || idx_heads < 1 || score_stride < 1)
        throw std::invalid_argument("q4_tree_qsa_score_spec_seqs: invalid shape");

    Q4TreeSeqsArgs a;
    const int max_tree_idx = fill_tree_seqs_args(a, desc, total_rows, "q4_tree_qsa_score_spec_seqs");
    a.p[0] = map_metal_dev_ptr(idx_q);
    a.p[1] = map_metal_dev_ptr(spec_pool);
    a.p[2] = map_metal_dev_ptr(score);
    a.n[0] = score_stride;
    a.n[1] = max_blocks;
    a.n[2] = idx_heads;
    a.n[3] = idx_dim;
    a.n[4] = idx_block;
    a.n[5] = ((idx_dim == 128) && (((uintptr_t(a.p[0]) | uintptr_t(a.p[1])) & 15u) == 0u)) ? 1 : 0;

    const void* refs[5] = {idx_q, spec_pool, score, desc.d_trees, desc.at};
    const gpu::metal::Access modes[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::RW, gpu::metal::Access::R,
                                         gpu::metal::Access::R};
    const size_t sizes[5] = {4ULL * size_t(total_rows) * size_t(idx_heads) * size_t(idx_dim),
                             4ULL * size_t(total_rows) * size_t(idx_dim),
                             4ULL * size_t(total_rows) * size_t(score_stride),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec),
                             16ULL * size_t(total_rows)};
    run("q4_tree_qsa_score_spec_seqs_kernel", a, stream,
        {uint32_t(total_rows), 1u, 1u}, 128u,
        {refs, 5u, true, nullptr, modes, sizes});
}

void q4_tree_remap_sel_ids_seqs(int32_t* sel_ids, const int32_t* sel_count, const Q4TreeSeqsDesc& desc,
                                int sel_cap, int total_rows, void* stream) {
    if (total_rows <= 0 || sel_cap <= 0 || desc.n_seqs <= 0) return;
    if (!sel_ids || !sel_count)
        throw std::invalid_argument("q4_tree_remap_sel_ids_seqs: sel_ids and sel_count must be non-null");

    Q4TreeSeqsArgs a;
    const int max_tree_idx = fill_tree_seqs_args(a, desc, total_rows, "q4_tree_remap_sel_ids_seqs");
    a.p[0] = map_metal_dev_ptr(sel_ids);
    a.p[1] = map_metal_dev_ptr(sel_count);
    a.n[0] = sel_cap;

    const void* refs[4] = {sel_ids, sel_count, desc.d_trees, desc.at};
    const gpu::metal::Access modes[4] = {gpu::metal::Access::RW, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::R};
    const size_t sizes[4] = {4ULL * size_t(total_rows) * size_t(sel_cap),
                             4ULL * size_t(total_rows),
                             size_t(max_tree_idx + 1) * sizeof(PolyTreeSpec),
                             16ULL * size_t(total_rows)};
    run("q4_tree_remap_sel_ids_seqs_kernel", a, stream,
        {uint32_t(total_rows), 1u, 1u}, 32u,
        {refs, 4u, true, nullptr, modes, sizes});
}

void q4_gdn_commit_all_layers_seqs_path(const Q4GdnRoCommitPathItem* items, int n_items,
                                        int s_dim, int v_heads, int k_heads, void* stream,
                                        bool state_bf16) {
    if (!items || n_items <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_commit_all_layers_seqs_path: requires s_dim == 128");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_gdn_commit_all_layers_seqs_path: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4GdnRoCommitPathItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 128u, size_t(n_items) * 6u + 1u, stream,
                             "q4_gdn_commit_all_layers_seqs_path", dev_tbl);
    int active = 0;
    int total_keep = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].n_keep = it.n_keep;
        dst[i]._pad = 0;
        dst[i].path_packed = it.path_packed;
        if (it.n_keep <= 0) {
            dst[i].past = dst[i].state = nullptr;
            dst[i].raw_qkv = dst[i].qkv = dst[i].alpha = dst[i].beta = nullptr;
            continue;
        }
        if (it.n_keep > 8)
            throw std::invalid_argument("q4_gdn_commit_all_layers_seqs_path: n_keep must be <= 8");
        validate_path8_bytes(it.path_packed, it.n_keep, /*require_strict_inc=*/false,
                             "q4_gdn_commit_all_layers_seqs_path");
        if (!it.past || !it.state || !it.raw_qkv || !it.qkv || !it.alpha || !it.beta)
            throw std::invalid_argument("q4_gdn_commit_all_layers_seqs_path: null buffer in active item");
        ++active;
        total_keep += it.n_keep;
        dst[i].past    = static_cast<float*>(map_metal_dev_ptr(it.past));
        dst[i].state   = static_cast<float*>(map_metal_dev_ptr(it.state));
        dst[i].raw_qkv = static_cast<const float*>(map_metal_dev_ptr(it.raw_qkv));
        dst[i].qkv     = static_cast<const float*>(map_metal_dev_ptr(it.qkv));
        dst[i].alpha   = static_cast<const float*>(map_metal_dev_ptr(it.alpha));
        dst[i].beta    = static_cast<const float*>(map_metal_dev_ptr(it.beta));
        ring.add_ref(it.past,    gpu::metal::Access::RW);
        ring.add_ref(it.state,   gpu::metal::Access::RW);
        ring.add_ref(it.raw_qkv, gpu::metal::Access::R);
        ring.add_ref(it.qkv,     gpu::metal::Access::R);
        ring.add_ref(it.alpha,   gpu::metal::Access::R);
        ring.add_ref(it.beta,    gpu::metal::Access::R);
    }
    if (active == 0) return;

    const int state_blocks = v_heads * (s_dim / 4);
    const int conv_heads = 2 * k_heads + v_heads;
    Q4Args a;
    a.p[0] = dev_tbl;
    a.n[0] = s_dim;
    a.n[1] = v_heads;
    a.n[2] = k_heads;
    a.n[4] = state_blocks;
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t st_b =
            (state_bf16 ? 2ULL : 4ULL) * uint64_t(active) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, 2ULL * st_b,
                                    4ULL * uint64_t(total_keep) * uint64_t(v_heads) * uint64_t(s_dim) * uint64_t(s_dim)});
    }
    if (state_bf16) {
        run_bf16("q4_gdn_commit_all_layers_seqs_path_kernel_bf16", a, stream,
                 {uint32_t(state_blocks + conv_heads), uint32_t(n_items), 1u}, 128u,
                 {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
    } else {
        run("q4_gdn_commit_all_layers_seqs_path_kernel", a, stream,
            {uint32_t(state_blocks + conv_heads), uint32_t(n_items), 1u}, 128u,
            {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
    }
}

void q4_ple_hist_commit_seqs_path(const Q4PleCommitPathItem* items, int n_items,
                                  int channels, int conv_k, int dil, void* stream) {
    if (!items || n_items <= 0 || channels <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16)
        throw std::invalid_argument("q4_ple_hist_commit_seqs_path: hist_len must be 1..16");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_ple_hist_commit_seqs_path: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4PleCommitPathItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 16u, size_t(n_items) * 2u + 1u, stream,
                             "q4_ple_hist_commit_seqs_path", dev_tbl);
    int active = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].n_keep = it.n_keep;
        dst[i]._pad = 0;
        dst[i].path_packed = it.path_packed;
        if (it.n_keep <= 0) {
            dst[i].hist = nullptr;
            dst[i].ro_in = nullptr;
            continue;
        }
        if (it.n_keep > 8)
            throw std::invalid_argument("q4_ple_hist_commit_seqs_path: n_keep must be <= 8");
        validate_path8_bytes(it.path_packed, it.n_keep, /*require_strict_inc=*/false,
                             "q4_ple_hist_commit_seqs_path");
        if (!it.hist || !it.ro_in)
            throw std::invalid_argument("q4_ple_hist_commit_seqs_path: null buffer in active item");
        ++active;
        dst[i].hist  = static_cast<float*>(map_metal_dev_ptr(it.hist));
        dst[i].ro_in = static_cast<const float*>(map_metal_dev_ptr(it.ro_in));
        ring.add_ref(it.hist,  gpu::metal::Access::RW);
        ring.add_ref(it.ro_in, gpu::metal::Access::R);
    }
    if (active == 0) return;

    Q4Args a;
    a.p[0] = dev_tbl;
    a.n[0] = channels;
    a.n[1] = hlen;
    run("q4_ple_hist_commit_seqs_path_kernel", a, stream,
        {grid_div(size_t(channels), 256u), uint32_t(n_items), 1u}, 256u,
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
}

void q4_kv_compact_seqs_path(const Q4KvCompactSeqItem* items, int n_items, int kv_mode,
                             int n_kv, int head_dim, size_t q8_rs, void* stream) {
    if (!items || n_items <= 0) return;
    if (kv_mode != 0 && kv_mode != 1 && kv_mode != 2 && kv_mode != 3)
        throw std::invalid_argument("q4_kv_compact_seqs_path: kv_mode must be 0, 1, 2, or 3");
    if (n_kv <= 0 || head_dim <= 0)
        throw std::invalid_argument("q4_kv_compact_seqs_path: n_kv and head_dim must be > 0");
    const size_t elems = size_t(n_kv) * size_t(head_dim);
    if ((kv_mode == 1 || kv_mode == 3) && (elems % 32u) != 0u)
        throw std::invalid_argument("q4_kv_compact_seqs_path: n_kv * head_dim must be divisible by 32 for Q8/Q4");
    if (kv_mode == 2 && (head_dim % kKvNvfp4Group) != 0)
        throw std::invalid_argument("q4_kv_compact_seqs_path: head_dim must be divisible by 16 for NVFP4");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_kv_compact_seqs_path: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4KvCompactSeqItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 64u, size_t(n_items) * 6u + 1u, stream,
                             "q4_kv_compact_seqs_path", dev_tbl);
    int active = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].pos0 = it.pos0;
        dst[i].pfx_len = it.pfx_len;
        dst[i].path_packed = it.path_packed;
        dst[i]._pad = 0;
        if (it.n_keep <= 1) {
            dst[i].n_keep = 0;
            dst[i].k_primary = dst[i].v_primary = nullptr;
            dst[i].k_aux = dst[i].v_aux = nullptr;
            dst[i].k_q4 = dst[i].v_q4 = nullptr;
            continue;
        }
        if (it.n_keep > 8)
            throw std::invalid_argument("q4_kv_compact_seqs_path: n_keep must be <= 8");
        validate_path8_bytes(it.path_packed, it.n_keep, /*require_strict_inc=*/true,
                             "q4_kv_compact_seqs_path");
        if (it.pos0 < 0 || it.pfx_len < 0)
            throw std::invalid_argument("q4_kv_compact_seqs_path: pos0 and pfx_len must be >= 0");
        if (it.pos0 < it.pfx_len || is_identity_path8(it.path_packed, it.n_keep)) {
            dst[i].n_keep = 0;
            dst[i].k_primary = dst[i].v_primary = nullptr;
            dst[i].k_aux = dst[i].v_aux = nullptr;
            dst[i].k_q4 = dst[i].v_q4 = nullptr;
            continue;
        }
        if (!it.k_primary || !it.v_primary)
            throw std::invalid_argument("q4_kv_compact_seqs_path: null primary KV buffer");
        if ((kv_mode == 1 || kv_mode == 3) && (!it.k_aux || !it.v_aux))
            throw std::invalid_argument("q4_kv_compact_seqs_path: null aux scale buffer");
        ++active;
        dst[i].n_keep    = it.n_keep;
        dst[i].k_primary = map_metal_dev_ptr(it.k_primary);
        dst[i].v_primary = map_metal_dev_ptr(it.v_primary);
        dst[i].k_aux     = (kv_mode == 1 || kv_mode == 3) ? map_metal_dev_ptr(it.k_aux) : nullptr;
        dst[i].v_aux     = (kv_mode == 1 || kv_mode == 3) ? map_metal_dev_ptr(it.v_aux) : nullptr;
        const bool has_q4 = (kv_mode == 3 && it.k_q4 && it.v_q4);
        dst[i].k_q4      = has_q4 ? map_metal_dev_ptr(it.k_q4) : nullptr;
        dst[i].v_q4      = has_q4 ? map_metal_dev_ptr(it.v_q4) : nullptr;
        ring.add_ref(it.k_primary, gpu::metal::Access::RW);
        ring.add_ref(it.v_primary, gpu::metal::Access::RW);
        if (kv_mode == 1 || kv_mode == 3) {
            ring.add_ref(it.k_aux, gpu::metal::Access::RW);
            ring.add_ref(it.v_aux, gpu::metal::Access::RW);
        }
        if (has_q4) {
            ring.add_ref(it.k_q4, gpu::metal::Access::RW);
            ring.add_ref(it.v_q4, gpu::metal::Access::RW);
        }
    }
    if (active == 0) return;

    Q4Args a;
    a.p[0] = dev_tbl;
    a.v_rs = uint64_t(q8_rs);
    a.n[0] = kv_mode;
    a.n[1] = n_kv;
    a.n[2] = head_dim;
    const size_t grid_elems = (kv_mode == 2) ? kv_nvfp4_bytes_per_row(n_kv, head_dim) : elems;
    run("q4_kv_compact_seqs_path_kernel", a, stream,
        {grid_div(grid_elems, 256u), uint32_t(n_items), 1u}, 256u,
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
}

void q4_qsa_idx_commit_seqs_path(const Q4QsaCommitSeqPathItem* items, int n_items,
                                 int idx_dim, int n_rot, float theta_scale, int sections,
                                 float eps, void* stream, bool pool_f16) {
    if (!items || n_items <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % kWarp) != 0)
        throw std::invalid_argument("q4_qsa_idx_commit_seqs_path: idx_dim must be a multiple of 32 up to 256");
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_qsa_idx_commit_seqs_path: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4QsaCommitSeqPathItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 64u, size_t(n_items) * 4u + 1u, stream,
                             "q4_qsa_idx_commit_seqs_path", dev_tbl);
    int active = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].pos0 = it.pos0;
        dst[i].turn0 = it.turn0;
        dst[i].path_packed = it.path_packed;
        dst[i].idx_block = it.idx_block;
        dst[i].pfx_blocks = it.pfx_blocks;
        dst[i]._pad = 0;
        if (it.n_keep <= 0) {
            dst[i].n_keep = 0;
            dst[i].kraw_src = dst[i].w_k_norm = nullptr;
            dst[i].idx_raw_ring = nullptr;
            dst[i].idx_pool = nullptr;
            continue;
        }
        if (it.n_keep > 8)
            throw std::invalid_argument("q4_qsa_idx_commit_seqs_path: n_keep must be <= 8");
        validate_path8_bytes(it.path_packed, it.n_keep, /*require_strict_inc=*/false,
                             "q4_qsa_idx_commit_seqs_path");
        if (it.idx_block < 1 || it.n_keep > kIdxRawRing - it.idx_block)
            throw std::invalid_argument("q4_qsa_idx_commit_seqs_path: requires idx_block >= 1 and n_keep <= kIdxRawRing - idx_block");
        if (it.pos0 < 0 || it.pfx_blocks < 0)
            throw std::invalid_argument("q4_qsa_idx_commit_seqs_path: pos0 and pfx_blocks must be >= 0");
        if (it.pfx_blocks > 0 && it.pos0 < int64_t(it.pfx_blocks) * int64_t(it.idx_block)) {
            dst[i].n_keep = 0;
            dst[i].kraw_src = dst[i].w_k_norm = nullptr;
            dst[i].idx_raw_ring = nullptr;
            dst[i].idx_pool = nullptr;
            continue;
        }
        if (!it.kraw_src || !it.w_k_norm || !it.idx_raw_ring || !it.idx_pool)
            throw std::invalid_argument("q4_qsa_idx_commit_seqs_path: null buffer in active item");
        ++active;
        dst[i].n_keep       = it.n_keep;
        dst[i].kraw_src     = static_cast<const float*>(map_metal_dev_ptr(it.kraw_src));
        dst[i].w_k_norm     = static_cast<const float*>(map_metal_dev_ptr(it.w_k_norm));
        dst[i].idx_raw_ring = static_cast<float*>(map_metal_dev_ptr(it.idx_raw_ring));
        dst[i].idx_pool     = map_metal_dev_ptr(it.idx_pool);
        ring.add_ref(it.kraw_src,     gpu::metal::Access::R);
        ring.add_ref(it.w_k_norm,     gpu::metal::Access::R);
        ring.add_ref(it.idx_raw_ring, gpu::metal::Access::RW);
        ring.add_ref(it.idx_pool,     gpu::metal::Access::RW);
    }
    if (active == 0) return;

    Q4Args a;
    a.p[0] = dev_tbl;
    a.n[0] = idx_dim;
    a.n[1] = n_rot;
    a.n[2] = sections;
    a.f[0] = theta_scale;
    a.f[1] = eps;
    run(pool_f16 ? "q4_qsa_idx_commit_seqs_path_f16_kernel" : "q4_qsa_idx_commit_seqs_path_kernel",
        a, stream, {uint32_t(n_items), 1u, 1u}, uint32_t(idx_dim),
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
}

void q4_compact_rows_seqs_f32(const Q4RowCompactSeqItem* items, int n_items,
                              size_t row_floats, void* stream) {
    if (!items || n_items <= 0 || row_floats == 0) return;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        throw std::logic_error("q4_compact_rows_seqs_f32: graph capture is not supported for host-staged commit ring");
    }

    static CommitTableRing<Q4RowCompactSeqItem> ring;
    std::lock_guard<std::mutex> lk(ring.mu);
    void* dev_tbl = nullptr;
    auto* dst = ring.acquire(n_items, 16u, size_t(n_items) + 1u, stream,
                             "q4_compact_rows_seqs_f32", dev_tbl);
    int active = 0;
    for (int i = 0; i < n_items; ++i) {
        const auto& it = items[i];
        dst[i].path_packed = it.path_packed;
        dst[i]._pad = 0;
        if (it.n_keep <= 1) {
            dst[i].n_keep = 0;
            dst[i].row_base = nullptr;
            continue;
        }
        if (it.n_keep > 8)
            throw std::invalid_argument("q4_compact_rows_seqs_f32: n_keep must be <= 8");
        validate_path8_bytes(it.path_packed, it.n_keep, /*require_strict_inc=*/true,
                             "q4_compact_rows_seqs_f32");
        if (is_identity_path8(it.path_packed, it.n_keep)) {
            dst[i].n_keep = 0;
            dst[i].row_base = nullptr;
            continue;
        }
        if (!it.row_base)
            throw std::invalid_argument("q4_compact_rows_seqs_f32: null row_base in active item");
        ++active;
        dst[i].n_keep   = it.n_keep;
        dst[i].row_base = static_cast<float*>(map_metal_dev_ptr(it.row_base));
        ring.add_ref(it.row_base, gpu::metal::Access::RW);
    }
    if (active == 0) return;

    Q4Args a;
    a.p[0] = dev_tbl;
    a.v_rs = uint64_t(row_floats);
    run("q4_compact_rows_seqs_f32_kernel", a, stream,
        {grid_div(row_floats, 256u), uint32_t(n_items), 1u}, 256u,
        {ring.refs.data(), ring.refs.size(), true, nullptr, ring.modes.data(), nullptr});
}

bool q4_metal_qsa_topk_part_release_enabled() noexcept {
    return qsa_topk_part_release_enabled_impl();
}

void set_qsa_topk_part_release_for_test(int mode) noexcept {
    g_qsa_topk_part_release_override.store(mode, std::memory_order_release);
}

void metal_qsa_topk_part_release_scratch(void* stream) {
    qsa_mpp_store().release_uncaptured(stream);
    qsa_mpp_k_store().release_uncaptured(stream);
    qsa_topk_part_scratch().release(stream);
}

bool q4_metal_qsa_score_v3_enabled() noexcept {
    return qsa_score_v3_enabled_impl();
}

void set_qsa_score_v3_for_test(int mode) noexcept {
    g_qsa_score_v3_override.store(mode, std::memory_order_release);
}

bool q4_qsa_score_v3_u16_ready(bool f16_idx) {
    return gpu::metal::optimize() &&
           metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp &&
           qsa_score_v3_u16_ready_for(f16_idx) &&
           qsa_topk_v3_u16_ready();
}
namespace metal_detail {

const std::string& qsa_mpp_source() {
    return ::strata::poly::qsa_mpp_source();
}

// force_path:
//   0  = production auto (rows < 32 -> 16x64_u16; rows >= 32 && pool_f16 -> 64x64_devk_u16;
//        else 64x64_sg4_u16; prefers V4 slots when STRATA_METAL_QSA_SCORE_V4=1 and ready, else V3)
//   1  = force V3 64x64_sg4[_f16idx]_u16 (sK path)
//   2  = force V3 64x64_sg4_f16idx_devk_u16 (requires pool_f16)
//   3  = force V3 16x64[_f16idx]_u16
//   4  = force V4 64x64_sg4[_f16idx]_u16 (sK path)
//   5  = force V4 64x64_sg4_f16idx_devk_u16 (requires pool_f16)
//  -1  = baseline 32x64[_f16] FP32 (direct dispatch for parity reference & microbenchmark)
bool q4_qsa_score_v3_raw(const float* idx_q, const void* idx_pool, bool pool_f16, void* score_out,
                         int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at,
                         bool uniform_committed, void* idx_qh_scratch,
                         size_t idx_qh_scratch_bytes, int force_path) {
    if (rows <= 0 || max_blocks <= 0) return true;
    if (!idx_q || !idx_pool || !score_out || idx_dim != 128 || idx_heads < 1 || idx_heads > 16 ||
        idx_block <= 0 || score_stride < max_blocks) {
        return false;
    }
    const bool aligned16 = ((uintptr_t(idx_q) | uintptr_t(idx_pool)) & 15u) == 0u;
    if (!aligned16) return false;

    int path = force_path;
    if (path == 0) {
        if (rows < 32) path = 3;
        else if (pool_f16) path = 2;
        else path = 1;
    }
    if ((path == 2 || path == 5) && !pool_f16) return false;

    const bool is_f32_base = (path == -1);
    QsaScoreV3Slot slot = kScoreV3_Count;
    if (path == -1) {
        slot = pool_f16 ? kScoreV3_32x64_F16 : kScoreV3_32x64_F32;
    } else if (path == 3) {
        slot = pool_f16 ? kScoreV3_16x64_F16 : kScoreV3_16x64_F32;
    } else if (path == 5) {
        slot = kScoreV4_64x64_DevK;
    } else if (path == 4) {
        slot = pool_f16 ? kScoreV4_64x64_F16 : kScoreV4_64x64_F32;
    } else if (path == 2) {
        if (force_path == 0 && qsa_score_v4_enabled_impl() && qsa_score_v3_slot_ready(kScoreV4_64x64_DevK)) {
            slot = kScoreV4_64x64_DevK;
        } else {
            slot = kScoreV3_64x64_DevK;
        }
    } else if (path == 1) {
        const QsaScoreV3Slot v4_sk = pool_f16 ? kScoreV4_64x64_F16 : kScoreV4_64x64_F32;
        if (force_path == 0 && qsa_score_v4_enabled_impl() && qsa_score_v3_slot_ready(v4_sk)) {
            slot = v4_sk;
        } else {
            slot = pool_f16 ? kScoreV3_64x64_F16 : kScoreV3_64x64_F32;
        }
    } else {
        return false;
    }
    if (!qsa_score_v3_slot_ready(slot)) return false;
    const char* kname = kQsaScoreV3KernelNames[int(slot)];

    const uint64_t k_elem_b = pool_f16 ? 2ULL : 4ULL;
    const uint64_t out_elem_b = is_f32_base ? 4ULL : 2ULL;

    if (path == -1 || path == 3) {
        Q4Args a;
        a.p[0] = idx_q;
        a.p[1] = idx_pool;
        a.p[2] = score_out;
        a.p[3] = at;
        a.pos = pos;
        a.n[0] = score_stride;
        a.n[1] = max_blocks;
        a.n[2] = idx_heads;
        a.n[3] = idx_dim;
        a.n[4] = idx_block;
        a.n[5] = rows;
        a.n[7] = uniform_committed ? 1 : 0;

        const size_t q_b = 4ULL * size_t(rows) * size_t(idx_heads) * 128ULL;
        const size_t sc_b = out_elem_b * size_t(rows) * size_t(score_stride);
        const void* refs[4]{};
        gpu::metal::Access modes[4]{};
        size_t sizes[4]{};
        size_t nr = 0;
        refs[nr] = idx_q;     modes[nr] = gpu::metal::Access::R; sizes[nr++] = q_b;
        refs[nr] = idx_pool;  modes[nr] = gpu::metal::Access::R; sizes[nr++] = 0ULL;
        refs[nr] = score_out; modes[nr] = gpu::metal::Access::W; sizes[nr++] = sc_b;
        if (at) { refs[nr] = at; modes[nr] = gpu::metal::Access::R; sizes[nr++] = 8ULL; }

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t k_b = k_elem_b * uint64_t(max_blocks) * 128ULL;
            const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_b + k_b + sc_b, fl});
        }
        const size_t tm = is_f32_base ? 32ULL : 16ULL;
        run_qsa_mpp(kname, a, stream, {grid_div(size_t(max_blocks), 64), grid_div(size_t(rows), tm), 1u},
                    128u, {refs, nr, true, nullptr, modes, sizes});
        return true;
    }

    if (!qsa_pack_idx_q_ready()) return false;

    const size_t row_qh_bytes = size_t(idx_heads) * 128ULL * 2ULL;
    const size_t rows_pad64 = size_t((rows + 63) & ~63);
    const size_t need_qh_bytes = rows_pad64 * row_qh_bytes;
    void* qh = nullptr;
    QsaMppStore::Lease qh_lease;
    int chunk_cap = 0;
    if (idx_qh_scratch != nullptr && ((uintptr_t(idx_qh_scratch) & 15u) == 0u) &&
        idx_qh_scratch_bytes >= need_qh_bytes) {
        qh = idx_qh_scratch;
        chunk_cap = rows;
    } else if (idx_qh_scratch != nullptr && ((uintptr_t(idx_qh_scratch) & 15u) == 0u) &&
               idx_qh_scratch_bytes >= 64ULL * row_qh_bytes) {
        qh = idx_qh_scratch;
        chunk_cap = int((idx_qh_scratch_bytes / row_qh_bytes) & ~size_t(63u));
    } else {
        constexpr size_t kMaxStoreBytes = 4ULL * 1024ULL * 1024ULL;
        const size_t max_rows_store = std::max<size_t>(64ULL, (kMaxStoreBytes / row_qh_bytes) & ~size_t(63u));
        chunk_cap = int(std::min<size_t>(rows_pad64, max_rows_store));
        qh_lease = qsa_mpp_store().ensure_leased(size_t(chunk_cap) * row_qh_bytes, stream);
        qh = qh_lease.ptr;
        if (!qh) return false;
    }

    for (int row_off = 0; row_off < rows; row_off += chunk_cap) {
        const int m = std::min(chunk_cap, rows - row_off);
        const size_t m_pad64 = size_t((m + 63) & ~63);
        const size_t q_sub_b = 4ULL * size_t(m) * size_t(idx_heads) * 128ULL;
        const size_t qh_b = m_pad64 * row_qh_bytes;
        const size_t sc_sub_b = out_elem_b * size_t(m) * size_t(score_stride);
        const float* q_sub = idx_q + size_t(row_off) * size_t(idx_heads) * 128ULL;
        void* score_sub = static_cast<uint8_t*>(score_out) + size_t(row_off) * size_t(score_stride) * out_elem_b;

        Q4Args ap;
        ap.p[0] = q_sub;
        ap.p[4] = qh;
        ap.n[2] = idx_heads;
        ap.n[5] = m;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_sub_b + qh_b, 0ULL});
        }
        const void* rp[2] = {q_sub, qh};
        const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sp[2] = {q_sub_b, qh_b};
        run_qsa_mpp("q4_qsa_pack_idx_q", ap, stream, {grid_div(m_pad64, 8), uint32_t(idx_heads), 1u}, 256u,
                    {rp, 2, true, nullptr, mp, sp});

        Q4Args as;
        as.p[1] = idx_pool;
        as.p[2] = score_sub;
        as.p[3] = at;
        as.p[4] = qh;
        as.pos = (at || uniform_committed) ? pos : (pos + int64_t(row_off));
        as.n[0] = score_stride;
        as.n[1] = max_blocks;
        as.n[2] = idx_heads;
        as.n[3] = idx_dim;
        as.n[4] = idx_block;
        as.n[5] = m;
        as.n[6] = at ? row_off : 0;
        as.n[7] = uniform_committed ? 1 : 0;

        const void* rs[4]{};
        gpu::metal::Access ms[4]{};
        size_t ss[4]{};
        size_t nrs = 0;
        rs[nrs] = qh;        ms[nrs] = gpu::metal::Access::R; ss[nrs++] = qh_b;
        rs[nrs] = idx_pool;  ms[nrs] = gpu::metal::Access::R; ss[nrs++] = 0ULL;
        rs[nrs] = score_sub; ms[nrs] = gpu::metal::Access::W; ss[nrs++] = sc_sub_b;
        if (at) { rs[nrs] = at; ms[nrs] = gpu::metal::Access::R; ss[nrs++] = 8ULL; }

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            const uint64_t k_b = k_elem_b * uint64_t(max_blocks) * 128ULL;
            const uint64_t fl = 2ULL * uint64_t(m) * uint64_t(max_blocks) * uint64_t(idx_heads) * 128ULL;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, qh_b + k_b + sc_sub_b, fl});
        }
        run_qsa_mpp(kname, as, stream, {grid_div(size_t(max_blocks), 64), grid_div(size_t(m), 64), 1u}, 128u,
                    {rs, nrs, true, nullptr, ms, ss});
    }
    return true;
}

namespace {

enum class QsaV3KvFmt { F16, Q8, Nvfp4 };

bool q4_qsa_attend_v3_impl(const float* q, QsaV3KvFmt fmt,
                           const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                           const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                           const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                           float* out, float* part_buf, size_t part_floats,
                           int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return true;
    if (!q || !sel_ids || !sel_count || !out || sel_cap < 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) {
        return false;
    }
    const int G = n_head / n_kv;
    if (dim != 256 || G < 1 || G > 8 || !gpu::metal::optimize()) return false;
    if (((uintptr_t(q) & 15u) != 0u) || ((uintptr_t(sel_ids) & 3u) != 0u)) return false;

    const char* kv3 = nullptr;
    uint64_t kv_b_per_row = 0ULL;
    if (fmt == QsaV3KvFmt::Q8) {
        if (!kq8.codes || !vq8.codes || !kq8.scales || !vq8.scales) return false;
        if ((((uintptr_t(kq8.codes) | uintptr_t(vq8.codes)) & 7u) != 0u) ||
            (((uintptr_t(kq8.scales) | uintptr_t(vq8.scales)) & 1u) != 0u)) {
            return false;
        }
        if (!qsa_mpp_v3_ready()) return false;
        kv3 = "q4_qsa_attend_batch_v3_mpp_q8_8";
        if (ring == 0 && qsa_prefill_v3_fast_enabled() && qsa_mpp_v3_fast_ready()) {
            kv3 = "q4_qsa_attend_batch_v3_mpp_q8_8_nopfx";
        }
        kv_b_per_row = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim + dim / 16);
    } else if (fmt == QsaV3KvFmt::Nvfp4) {
        if (!k_nvfp4 || !v_nvfp4) return false;
        if (((uintptr_t(k_nvfp4) | uintptr_t(v_nvfp4)) & 3u) != 0u) return false;
        if (!qsa_mpp_v3_nvfp4_ready()) return false;
        kv3 = "q4_qsa_attend_batch_v3_mpp_nvfp4_8";
        if (ring == 0 && qsa_prefill_v3_fast_enabled() && qsa_mpp_v3_nvfp4_fast_ready()) {
            kv3 = "q4_qsa_attend_batch_v3_mpp_nvfp4_8_nopfx";
        }
        kv_b_per_row = 2ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(kv_nvfp4_bytes_per_head(dim));
    } else {
        if (!keys || !vals) return false;
        if (((uintptr_t(keys) | uintptr_t(vals)) & 15u) != 0u) return false;
        if (!qsa_mpp_v3_ready()) return false;
        kv3 = "q4_qsa_attend_batch_v3_mpp_f16_8";
        kv_b_per_row = 4ULL * uint64_t(sel_cap) * uint64_t(n_kv) * uint64_t(dim);
    }

    Q4Args a;
    a.p[1] = (fmt == QsaV3KvFmt::F16) ? static_cast<const void*>(keys)
           : (fmt == QsaV3KvFmt::Nvfp4 ? static_cast<const void*>(k_nvfp4) : nullptr);
    a.p[2] = (fmt == QsaV3KvFmt::F16) ? static_cast<const void*>(vals)
           : (fmt == QsaV3KvFmt::Nvfp4 ? static_cast<const void*>(v_nvfp4) : nullptr);
    a.p[3] = (fmt == QsaV3KvFmt::Q8) ? kq8.codes : nullptr;
    a.p[4] = (fmt == QsaV3KvFmt::Q8) ? kq8.scales : nullptr;
    a.p[5] = (fmt == QsaV3KvFmt::Q8) ? vq8.codes : nullptr;
    a.p[6] = (fmt == QsaV3KvFmt::Q8) ? vq8.scales : nullptr;
    a.kv_rs = (fmt == QsaV3KvFmt::Q8) ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = (fmt == QsaV3KvFmt::Q8) ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = 1;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.f[0] = scale;

    constexpr int kPartChunkCap = 4096;
    constexpr int kStoreChunkCap = 256;
    const size_t row_qh_bytes = size_t(n_kv) * 8ULL * 256ULL * 2ULL;
    const size_t row_qh_floats = row_qh_bytes / sizeof(float);
    const size_t min_qh_floats = 8ULL * row_qh_floats;
    int chunk_cap = 0;
    void* qh = nullptr;
    QsaMppStore::Lease qh_lease;
    if (part_buf != nullptr && ((uintptr_t(part_buf) & 15u) == 0u) && part_floats >= min_qh_floats) {
        const size_t max_rows_in_part = (part_floats / row_qh_floats) & ~size_t(7u);
        chunk_cap = int(std::min<size_t>(size_t(kPartChunkCap), max_rows_in_part));
        qh = part_buf;
    } else {
        chunk_cap = std::max(8, std::min(kStoreChunkCap, (512 / std::max(1, n_kv)) & ~7));
        const size_t qh_alloc_b = size_t(chunk_cap) * row_qh_bytes;
        qh_lease = qsa_mpp_store().ensure_leased(qh_alloc_b, stream);
        qh = qh_lease.ptr;
        if (!qh) return false;
    }

    for (int row_off = 0; row_off < rows; row_off += chunk_cap) {
        const int m_chunk = std::min(chunk_cap, rows - row_off);
        const size_t rows_pad = size_t((m_chunk + 7) & ~7);
        const size_t qh_b = rows_pad * row_qh_bytes;
        const float* q_sub = q + size_t(row_off) * size_t(n_head) * size_t(dim);
        float* out_sub = out + size_t(row_off) * size_t(n_head) * size_t(dim);
        const int32_t* ids_sub = sel_ids + size_t(row_off) * size_t(sel_cap);
        const int32_t* cnt_sub = sel_count + size_t(row_off);
        const size_t q_sub_b = 4ULL * size_t(m_chunk) * size_t(n_head) * size_t(dim);
        const size_t ids_sub_b = 4ULL * size_t(m_chunk) * size_t(sel_cap);
        const size_t cnt_sub_b = 4ULL * size_t(m_chunk);

        Q4Args ac = a;
        ac.p[0] = q_sub;
        ac.p[7] = ids_sub;
        ac.p[8] = cnt_sub;
        ac.p[9] = out_sub;
        ac.p[10] = nullptr;
        ac.p[11] = nullptr;
        ac.p[12] = nullptr;
        ac.p[13] = qh;
        ac.n[6] = m_chunk;

        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_sub_b + qh_b, 0ULL});
        }
        const void* rp[2] = {q_sub, qh};
        const gpu::metal::Access mp[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sp[2] = {q_sub_b, qh_b};
        run_qsa_mpp("q4_qsa_pack_q", ac, stream, {uint32_t(n_kv), grid_div(size_t(m_chunk), 8), 1}, 256,
                    {rp, 2, true, nullptr, mp, sp});

        ac.p[0] = nullptr;
        if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention,
                                        qh_b + q_sub_b + kv_b_per_row * uint64_t(m_chunk),
                                        4ULL * uint64_t(m_chunk) * uint64_t(n_head) * uint64_t(sel_cap) * uint64_t(dim)});
        }
        const gpu::metal::Access m1[14] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::R,
            gpu::metal::Access::R, gpu::metal::Access::R
        };
        const size_t s1[14] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_sub_b, cnt_sub_b,
                               q_sub_b, 0ULL, 0ULL, 0ULL, qh_b};
        run_qsa_mpp(kv3, ac, stream, {uint32_t(n_kv), grid_div(size_t(m_chunk), 2u), 1}, 256u,
                    {ac.p, 14u, true, nullptr, m1, s1});
    }
    return true;
}

}  // namespace

bool q4_qsa_attend_v3_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                          float* out, float* part_buf, size_t part_floats,
                          int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    const QsaV3KvFmt fmt = (kq8.codes != nullptr && vq8.codes != nullptr) ? QsaV3KvFmt::Q8 : QsaV3KvFmt::F16;
    return q4_qsa_attend_v3_impl(q, fmt, keys, vals, kq8, vq8, nullptr, nullptr, sel_ids, sel_cap, sel_count,
                                 out, part_buf, part_floats, dim, n_head, n_kv, rows, scale, ring, stream);
}

bool q4_qsa_attend_v3_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                float* out, float* part_buf, size_t part_floats,
                                int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    return q4_qsa_attend_v3_impl(q, QsaV3KvFmt::Nvfp4, nullptr, nullptr, {}, {}, k_nvfp4, v_nvfp4,
                                 sel_ids, sel_cap, sel_count, out, part_buf, part_floats,
                                 dim, n_head, n_kv, rows, scale, ring, stream);
}

void set_qsa_prefill_v3_for_test(int mode) noexcept {
    g_qsa_prefill_v3_override.store(mode, std::memory_order_release);
}
void set_qsa_prefill_v3_fast_for_test(int mode) noexcept {
    g_qsa_prefill_v3_fast_override.store(mode, std::memory_order_release);
}
bool q4_qsa_prefill_v3_enabled() noexcept {
    return qsa_prefill_v3_enabled();
}
bool q4_qsa_prefill_v3_fast_enabled() noexcept {
    return qsa_prefill_v3_fast_enabled();
}
bool qsa_score_v4_enabled() noexcept {
    return qsa_score_v4_enabled_impl();
}
void set_qsa_score_v4_for_test(int mode) noexcept {
    g_qsa_score_v4_override.store(mode, std::memory_order_release);
}
size_t q4_qsa_mpp_store_bytes() noexcept {
    return qsa_mpp_store().allocated_bytes();
}
size_t q4_qsa_mpp_k_store_bytes() noexcept {
    return qsa_mpp_k_store().allocated_bytes();
}
void q4_qsa_mpp_reset_capture_pin_for_test() noexcept {
    qsa_mpp_store().reset_capture_pin_for_test();
    qsa_mpp_k_store().reset_capture_pin_for_test();
}
void prewarm_qsa_mpp() {
    prewarm_qsa_mpp_impl();
}
void prewarm_gr_mpp() {
    prewarm_gr_mpp_impl();
}

size_t q4_qsa_topk_dp_scratch_bytes() noexcept {
    return qsa_topk_dp_scratch().total_alloc_bytes.load(std::memory_order_relaxed);
}

void release_qsa_topk_dp_scratch(void* stream) {
    qsa_topk_dp_scratch().release(stream);
}

size_t q4_qsa_topk_part_scratch_bytes() noexcept {
    return qsa_topk_part_scratch().total_alloc_bytes.load(std::memory_order_relaxed);
}

void release_qsa_topk_part_scratch(void* stream) {
    qsa_topk_part_scratch().release(stream);
}

bool q4_qsa_decode_u16_score_raw(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score_u16,
                                 int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at,
                                 bool uniform_committed) {
    if (rows <= 0 || max_blocks <= 0) return true;
    if (!idx_q || !idx_pool_f16 || !score_u16 || rows > 16 || idx_dim != 128 || idx_heads < 1 || idx_heads > 4 ||
        idx_block <= 0 || score_stride < max_blocks) {
        return false;
    }
    if (((uintptr_t(idx_q) | uintptr_t(idx_pool_f16)) & 15u) != 0u) return false;
    if ((uintptr_t(score_u16) & 1u) != 0u) return false;
    if (!qsa_dec_u16_score_ready()) return false;

    const size_t q_b = 4ULL * size_t(rows) * size_t(idx_heads) * 128ULL;
    const size_t sc_b = 2ULL * size_t(rows) * size_t(score_stride);

    Q4Args as;
    as.p[0] = idx_q;
    as.p[1] = idx_pool_f16;
    as.p[2] = score_u16;
    as.p[3] = at;
    as.pos = pos;
    as.n[0] = score_stride;
    as.n[1] = max_blocks;
    as.n[2] = idx_heads;
    as.n[3] = idx_dim;
    as.n[4] = idx_block;
    as.n[5] = rows;
    as.n[6] = 0;
    as.n[7] = uniform_committed ? 1 : 0;

    const void* rs[4]{idx_q, idx_pool_f16, score_u16, at};
    const gpu::metal::Access ms[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t ss[4] = {q_b, 0ULL, sc_b, at ? 8ULL : 0ULL};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t kb = 2ULL * uint64_t(max_blocks) * 128ULL;
        const uint64_t fl = 2ULL * uint64_t(rows) * uint64_t(max_blocks) * uint64_t(idx_heads) * 128ULL;
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, q_b + kb + sc_b, fl});
    }
    run_qsa_mpp("q4_qsa_score_mpp_dec_devk_sqall_u16_16x64", as, stream,
                {grid_div(size_t(score_stride), 64u), grid_div(size_t(rows), 16u), 1u},
                128u, {rs, at ? 4u : 3u, true, nullptr, ms, ss});
    return true;
}

bool q4_qsa_decode_u16_topk_raw(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                                int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                                void* stream, const long long* at, bool per_row_at) {
    if (rows <= 0) return true;
    if (!score_u16 || !sel_ids || !sel_count || rows < 1 || rows > 32 || sel_cap < 0 ||
        score_stride <= 16384 || top_blocks < 1 || top_blocks > 1024 || idx_block <= 0) {
        return false;
    }
    if (per_row_at && !at) return false;

    const auto& caps = qsa_dec_u16_topk_part_caps();
    if (!caps.ready) return false;
    const int n_parts = (score_stride + 4095) / 4096;
    if (n_parts < 1 || n_parts > 64) return false;
    const size_t max_cand = size_t(n_parts) * size_t(top_blocks);
    if (max_cand > 16384ULL) return false;

    const char* merge_name = nullptr;
    uint32_t merge_threads = 0u;
    if (max_cand <= 8192ULL && caps.m1024_8) {
        merge_name = "q4_qsa_topk_u16_merge_v2_8";
        merge_threads = 1024u;
    } else if (caps.m1024_16) {
        merge_name = "q4_qsa_topk_u16_merge_v2_16";
        merge_threads = 1024u;
    } else if (max_cand <= 8192ULL && caps.m512_16) {
        merge_name = "q4_qsa_topk_u16_merge_v2_512_16";
        merge_threads = 512u;
    } else if (caps.m512_32) {
        merge_name = "q4_qsa_topk_u16_merge_v2_32";
        merge_threads = 512u;
    } else {
        return false;
    }

    const size_t score_b = 2ULL * size_t(rows) * size_t(score_stride);
    const size_t sel_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_out_b = 4ULL * size_t(rows);
    const size_t at_b = at ? (per_row_at ? (16ULL * size_t(rows)) : 8ULL) : 0ULL;

    const size_t cand_elems = size_t(rows) * max_cand;
    const size_t keys_b = cand_elems * sizeof(uint16_t);
    const size_t ids_off = (keys_b + 255u) & ~size_t(255u);
    const size_t ids_b = cand_elems * sizeof(int32_t);
    const size_t cnt_off = (ids_off + ids_b + 255u) & ~size_t(255u);
    const size_t cnt_b = size_t(rows) * size_t(n_parts) * sizeof(int32_t);
    const bool capturing = gpu::stream_capturing(static_cast<gpu::Stream>(stream));
    void* base = qsa_topk_part_scratch().acquire(stream, cnt_off + cnt_b, capturing);
    if (!base) return false;
    struct PartScratchGuard {
        void* st;
        ~PartScratchGuard() { qsa_topk_part_scratch().release_ref(st); }
    } scratch_guard{stream};

    auto* raw = static_cast<uint8_t*>(base);
    uint16_t* part_keys = reinterpret_cast<uint16_t*>(raw);
    int32_t* part_ids = reinterpret_cast<int32_t*>(raw + ids_off);
    int32_t* part_cnt = reinterpret_cast<int32_t*>(raw + cnt_off);

    Q4Args a;
    a.p[0] = score_u16;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.p[4] = part_keys;
    a.p[5] = part_ids;
    a.p[6] = part_cnt;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[4] = n_parts;
    a.n[7] = per_row_at ? 1 : 0;

    const void* r1[5]{score_u16, part_keys, part_ids, part_cnt, at};
    const gpu::metal::Access m1[5] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
        gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t s1[5] = {score_b, keys_b, ids_b, cnt_b, at_b};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b + keys_b + ids_b + cnt_b, 0ULL});
    }
    run("q4_qsa_topk_u16_part_4096_v2", a, stream, {uint32_t(n_parts), uint32_t(rows), 1u}, 256u,
        {r1, at ? 5u : 4u, true, nullptr, m1, s1});

    const void* r2[6]{part_keys, part_ids, part_cnt, sel_ids, sel_count, at};
    const gpu::metal::Access m2[6] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::R
    };
    const size_t s2[6] = {keys_b, ids_b, cnt_b, sel_b, cnt_out_b, at_b};
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, keys_b + ids_b + cnt_b + sel_b + cnt_out_b, 0ULL});
    }
    run(merge_name, a, stream, {uint32_t(rows), 1u, 1u}, merge_threads,
        {r2, at ? 6u : 5u, true, nullptr, m2, s2});
    return true;
}

void q4_qsa_merge_raw(const float* part_acc, const float* part_m, const float* part_l,
                      float* out, int n_chunks, int dim, int n_head, int rows, void* stream) {
    if (rows <= 0 || n_chunks <= 0 || dim <= 0 || dim > 256 || n_head <= 0) return;
    Q4Args a;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;
    a.p[12] = out;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    const size_t acc_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t out_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const void* r[4]{part_acc, part_m, part_l, out};
    const gpu::metal::Access m[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t s[4] = {acc_b, ml_b, ml_b, out_b};
    run("q4_qsa_merge_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1u}, 256u,
        {r, 4u, true, nullptr, m, s});
}

void q4_qsa_merge_gate_half_raw(const float* part_acc, const float* part_m, const float* part_l,
                                const float* qg, void* out_xh, int n_chunks, int dim, int n_head,
                                int rows, void* stream) {
    if (rows <= 0 || n_chunks <= 0 || dim <= 0 || dim > 256 || n_head <= 0) return;
    Q4Args a;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;
    a.p[13] = qg;
    a.p[14] = out_xh;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    const size_t acc_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(n_chunks);
    const size_t qg_b = 8ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t xh_b = 2ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const void* r[5]{part_acc, part_m, part_l, qg, out_xh};
    const gpu::metal::Access m[5] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t s[5] = {acc_b, ml_b, ml_b, qg_b, xh_b};
    run("q4_qsa_merge_gate_half_kernel", a, stream, {uint32_t(n_head), uint32_t(rows), 1u}, 256u,
        {r, 5u, true, nullptr, m, s});
}

bool q4_qsa_attend_gated_half_raw(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                                  const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                  const float* qg, void* out_xh, float* part_buf, size_t part_floats,
                                  int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows < 1 || rows > 16 || sel_cap <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16) return false;
    if (!q || !sel_ids || !sel_count || !qg || !out_xh || !part_buf) return false;
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    if (is_q8 && (!kq8.scales || !vq8.scales)) return false;
    if (!is_q8 && (!keys || !vals)) return false;

    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks) * size_t(dim);
    const size_t ml_floats = size_t(rows) * size_t(n_head) * size_t(n_chunks);
    if (part_floats < acc_floats + 2ULL * ml_floats) return false;

    float* part_acc = part_buf;
    float* part_m = part_buf + acc_floats;
    float* part_l = part_m + ml_floats;

    Q4Args a;
    a.p[0] = q;
    a.p[1] = is_q8 ? nullptr : keys;
    a.p[2] = is_q8 ? nullptr : vals;
    a.p[3] = is_q8 ? kq8.codes : nullptr;
    a.p[4] = is_q8 ? kq8.scales : nullptr;
    a.p[5] = is_q8 ? vq8.codes : nullptr;
    a.p[6] = is_q8 ? vq8.scales : nullptr;
    a.p[7] = sel_ids;
    a.p[8] = sel_count;
    a.p[9] = part_acc;
    a.p[10] = part_m;
    a.p[11] = part_l;
    a.kv_rs = is_q8 ? (kq8.rs ? kq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.v_rs = is_q8 ? (vq8.rs ? vq8.rs : size_t(n_kv) * size_t(dim)) : 0ULL;
    a.n[0] = sel_cap;
    a.n[1] = n_chunks;
    a.n[2] = dim;
    a.n[3] = n_head;
    a.n[4] = n_kv;
    a.n[5] = ring;
    a.n[6] = rows;
    a.f[0] = scale;

    const size_t q_b = 4ULL * size_t(rows) * size_t(n_head) * size_t(dim);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const gpu::metal::Access m1[12] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::R, gpu::metal::Access::R,
        gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t s1[12] = {q_b, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, ids_b, cnt_b,
                           4ULL * acc_floats, 4ULL * ml_floats, 4ULL * ml_floats};
    const char* ksplit = is_q8 ? (G <= 8 ? "q4_qsa_attend_split_q8_8" : "q4_qsa_attend_split_q8_16")
                               : (G <= 8 ? "q4_qsa_attend_split_f16_8" : "q4_qsa_attend_split_f16_16");
    run(ksplit, a, stream, {uint32_t(n_chunks), uint32_t(n_kv), uint32_t(rows)}, 256u,
        {a.p, 12u, true, nullptr, m1, s1});

    q4_qsa_merge_gate_half_raw(part_acc, part_m, part_l, qg, out_xh, n_chunks, dim, n_head, rows, stream);
    return true;
}

}  // namespace metal_detail

bool q4_qsa_decode_u16_supported(int score_stride, int max_blocks, int idx_heads, int idx_dim,
                                 int idx_block, int top_blocks, int rows) noexcept {
    if (!q4_metal_qsa_decode_u16_enabled()) return false;
    if (rows < 1 || rows > 16 || max_blocks <= 16384 || score_stride < max_blocks || (score_stride & 7) != 0) {
        return false;
    }
    if (idx_heads != 4 || idx_dim != 128 || idx_block != 4 || top_blocks < 1 || top_blocks > 1024) {
        return false;
    }
    const int n_parts = (score_stride + 4095) / 4096;
    if (n_parts < 1 || n_parts > 64) return false;
    const size_t max_cand = size_t(n_parts) * size_t(top_blocks);
    if (max_cand > 16384ULL) return false;
    if (!qsa_decode_u16_ready()) return false;
    const auto& caps = qsa_dec_u16_topk_part_caps();
    return (max_cand <= 8192ULL && (caps.m1024_8 || caps.m512_16)) || caps.m1024_16 || caps.m512_32;
}

bool q4_qsa_score_decode_u16(const float* idx_q, const uint16_t* idx_pool_f16, uint16_t* score_u16,
                             int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at,
                             bool uniform_committed) {
    if (!q4_metal_qsa_decode_u16_enabled()) return false;
    if (rows < 1 || rows > 16 || max_blocks <= 16384 || score_stride < max_blocks || (score_stride & 7) != 0) {
        return false;
    }
    if (idx_heads != 4 || idx_dim != 128 || idx_block != 4) return false;
    return metal_detail::q4_qsa_decode_u16_score_raw(
        idx_q, idx_pool_f16, score_u16, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        pos, rows, stream, at, uniform_committed);
}

bool q4_qsa_topk_decode_u16(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                            int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                            void* stream, const long long* at, bool per_row_at) {
    if (!q4_metal_qsa_decode_u16_enabled()) return false;
    if (rows < 1 || rows > 16 || score_stride <= 16384 || (score_stride & 7) != 0) return false;
    if (top_blocks < 1 || top_blocks > 1024 || idx_block != 4) return false;
    return metal_detail::q4_qsa_decode_u16_topk_raw(
        score_u16, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block,
        pos, rows, stream, at, per_row_at);
}

bool q4_qsa_score_v3_u16(const float* idx_q, const void* idx_pool, bool pool_f16, uint16_t* score_u16,
                         int score_stride, int max_blocks, int idx_heads, int idx_dim, int idx_block,
                         int64_t pos, int rows, void* stream, const long long* at,
                         bool uniform_committed, void* idx_qh_scratch, size_t idx_qh_scratch_bytes) {
    return metal_detail::q4_qsa_score_v3_raw(
        idx_q, idx_pool, pool_f16, score_u16, score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows,
        stream, at, uniform_committed, idx_qh_scratch, idx_qh_scratch_bytes, /*force_path=*/0);
}

bool q4_qsa_topk_v3_u16(const uint16_t* score_u16, int score_stride, int32_t* sel_ids, int sel_cap,
                        int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                        void* stream, const long long* at, bool per_row_at) {
    if (rows <= 0) return true;
    if (!score_u16 || !sel_ids || !sel_count || score_stride <= 0 || sel_cap < 0 ||
        top_blocks <= 0 || idx_block <= 0 || !qsa_topk_v3_u16_ready()) {
        return false;
    }
    const size_t score_b = 2ULL * size_t(rows) * size_t(score_stride);
    const size_t sel_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t at_b = at ? (per_row_at ? (16ULL * size_t(rows)) : 8ULL) : 0ULL;

    Q4Args a;
    a.p[0] = score_u16;
    a.p[1] = sel_ids;
    a.p[2] = sel_count;
    a.p[3] = at;
    a.pos = pos;
    a.n[0] = score_stride;
    a.n[1] = sel_cap;
    a.n[2] = top_blocks;
    a.n[3] = idx_block;
    a.n[5] = (((uintptr_t(score_u16) & 15u) == 0u) && ((score_stride & 7) == 0)) ? 1 : 0;
    a.n[7] = per_row_at ? 1 : 0;

    const void* refs[4]{};
    gpu::metal::Access modes[4]{};
    size_t sizes[4]{};
    size_t nr = 0;
    refs[nr] = score_u16; modes[nr] = gpu::metal::Access::R; sizes[nr++] = score_b;
    refs[nr] = sel_ids;   modes[nr] = gpu::metal::Access::W; sizes[nr++] = sel_b;
    refs[nr] = sel_count; modes[nr] = gpu::metal::Access::W; sizes[nr++] = cnt_b;
    if (at) { refs[nr] = at; modes[nr] = gpu::metal::Access::R; sizes[nr++] = at_b; }

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Attention, score_b + sel_b + cnt_b, 0ULL});
    }
    const char* kname = (score_stride <= 1024) ? "q4_qsa_topk_u16_small_4" : "q4_qsa_topk_u16_2pass";
    run(kname, a, stream, {uint32_t(rows), 1u, 1u}, 256u, {refs, nr, true, nullptr, modes, sizes});
    return true;
}


// ---- Hybrid Metal file-backed host-KV 32-way set-associative block cache (--kv-block-cache) ----

namespace {

void launch_hk_unmark(const Q4HkScratch& S, int unmark_n, int miss_cap, void* stream) {
    const int cap = std::min(std::max(miss_cap, 0), S.miss_cap);
    const int clamped = std::min(std::max(unmark_n, 0), cap);
    const uint32_t tg_size = (clamped == 0) ? 32u : 256u;
    const uint32_t groups = (clamped == 0) ? 1u : grid_div(size_t(clamped), tg_size);
    const size_t miss_b = 4ULL * size_t(S.miss_cap);
    Q4Args a;
    a.p[0] = S.mark;
    a.p[1] = S.miss_blk;
    a.p[2] = S.counters;
    a.n[0] = cap;
    a.n[1] = int(tg_size);
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::W, gpu::metal::Access::R, gpu::metal::Access::RW};
    const size_t sizes[3] = {0ULL, miss_b, 64ULL};
    run("q4_hk_unmark_kernel", a, stream, {groups, 1u, 1u}, tg_size,
        {a.p, 3u, true, nullptr, modes, sizes});
}

}  // namespace

int q4_hk_probe_claim(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                      long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                      uint64_t* ent, const Q4HkScratch& S, void* stream, bool* overflow_out) {
    if (overflow_out) *overflow_out = false;
    if (rows <= 0) return 0;
    if (sel_cap <= 0 || ring <= 0 || slots < 32 || (slots % 32) != 0 || bypass < 0 ||
        !sel_ids || !sel_count || !out_ids || !ent || !S.mark || !S.miss_blk || !S.miss_slot || !S.counters) {
        throw std::invalid_argument("q4_hk_probe_claim: invalid arguments or null buffers");
    }
    const int sets = slots / 32;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) {
        throw std::invalid_argument("q4_hk_probe_claim: more rows than scratch holds");
    }
    const int effective_miss_cap = std::min(S.miss_cap, max_miss);
    const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
    const size_t cnt_b = 4ULL * size_t(rows);
    const size_t ent_b = 8ULL * size_t(slots);
    const size_t miss_b = 4ULL * size_t(S.miss_cap);

    {
        Q4Args a;
        a.p[0] = sel_ids;
        a.p[1] = sel_count;
        a.p[2] = out_ids;
        a.p[3] = ent;
        a.p[4] = S.mark;
        a.p[5] = S.miss_blk;
        a.p[6] = S.counters;
        a.p[7] = at;
        a.pos = int64_t(ring_lo);
        a.n[0] = sel_cap;
        a.n[1] = n_call;
        a.n[2] = slack;
        a.n[3] = ring;
        a.n[4] = sets;
        a.n[5] = effective_miss_cap;
        const gpu::metal::Access modes[8] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::RW, gpu::metal::Access::RW, gpu::metal::Access::W,
            gpu::metal::Access::RW, gpu::metal::Access::R};
        const size_t sizes[8] = {ids_b, cnt_b, ids_b, ent_b, 0ULL, miss_b, 64ULL, at ? 8ULL : 0ULL};
        run("q4_hk_probe_kernel", a, stream, {grid_div(size_t(sel_cap), 256u), uint32_t(rows), 1u}, 256u,
            {a.p, at ? 8u : 7u, true, nullptr, modes, sizes});
    }
    {
        Q4Args a;
        a.p[0] = ent;
        a.p[1] = S.miss_blk;
        a.p[2] = S.miss_slot;
        a.p[3] = S.counters;
        a.n[0] = slots;
        a.n[1] = sets;
        a.n[2] = bypass;
        a.n[3] = effective_miss_cap;
        const gpu::metal::Access modes[4] = {
            gpu::metal::Access::RW, gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::RW};
        const size_t sizes[4] = {ent_b, miss_b, miss_b, 64ULL};
        run("q4_hk_claim_only_kernel", a, stream, {uint32_t(effective_miss_cap), 1u, 1u}, 32u,
            {a.p, 4u, true, nullptr, modes, sizes});
    }
    const auto rc = gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
    if (rc != gpu::kSuccess) {
        throw std::runtime_error(std::string("q4_hk_probe_claim: ") + gpu::error_string(rc));
    }
    const auto* counters = static_cast<const int32_t*>(gpu::host_view(S.counters));
    if (!counters) {
        throw std::runtime_error("q4_hk_probe_claim: missing Metal host_view for counters");
    }
    const uint32_t clk = uint32_t(counters[13]);
    const int32_t* cur = counters + 4 * int(clk & 1u);
    const int raw_miss = cur[0];
    const int err = cur[2];
    if (err != 0) {
        // Leave mark[], next-parity counters, and ent[] (which may hold tags whose cold rows were never filled)
        // clean so callers/tests can safely retry with a smaller slice or recover.
        launch_hk_unmark(S, std::clamp(raw_miss, 0, effective_miss_cap), effective_miss_cap, stream);
        q4_hk_clear(ent, slots, stream);
        (void) gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
        if (overflow_out && (err == 2 || err == 3)) {
            *overflow_out = true;
            return -1;
        }
        if (err == 1) {
            throw std::runtime_error("q4_hk_probe_claim: distinct missed blocks (" + std::to_string(raw_miss) +
                                     ") exceeded miss_cap (" + std::to_string(effective_miss_cap) + ")");
        }
        if (err == 2) {
            throw std::runtime_error("q4_hk_probe_claim: bypass slots exhausted (" + std::to_string(cur[1]) +
                                     " > bypass " + std::to_string(bypass) + ")");
        }
        throw std::runtime_error("q4_hk_probe_claim: claim contention exceeded 64 retries");
    }
    return raw_miss;
}

void q4_hk_resolve_unmark(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                          int ring, const Q4HkScratch& S, void* stream, int n_miss) {
    if (rows <= 0) return;
    if (sel_cap <= 0 || ring <= 0 || !sel_ids || !sel_count || !out_ids ||
        !S.mark || !S.miss_blk || !S.miss_slot || !S.counters) {
        throw std::invalid_argument("q4_hk_resolve_unmark: invalid arguments or null buffers");
    }
    const int max_miss = rows * (sel_cap / 4 + 2);
    const int effective_miss_cap = std::min(S.miss_cap, max_miss);
    if (n_miss != 0) {
        const size_t ids_b = 4ULL * size_t(rows) * size_t(sel_cap);
        const size_t cnt_b = 4ULL * size_t(rows);
        const size_t miss_b = 4ULL * size_t(S.miss_cap);
        Q4Args a;
        a.p[0] = sel_ids;
        a.p[1] = sel_count;
        a.p[2] = out_ids;
        a.p[3] = S.mark;
        a.p[4] = S.miss_slot;
        a.n[0] = sel_cap;
        a.n[1] = ring;
        const gpu::metal::Access modes[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::RW,
            gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sizes[5] = {ids_b, cnt_b, ids_b, 0ULL, miss_b};
        run("q4_hk_resolve_kernel", a, stream, {grid_div(size_t(sel_cap), 256u), uint32_t(rows), 1u}, 256u,
            {a.p, 5u, true, nullptr, modes, sizes});
    }
    launch_hk_unmark(S, n_miss >= 0 ? std::min(n_miss, effective_miss_cap) : effective_miss_cap, effective_miss_cap,
                     stream);
}

void q4_hk_reset_counters(const Q4HkScratch& S, void* stream) {
    if (!S.counters) return;
    Q4Args a;
    a.p[0] = S.counters;
    const gpu::metal::Access modes[1] = {gpu::metal::Access::W};
    const size_t sizes[1] = {64ULL};
    run("q4_hk_reset_kernel", a, stream, {1u, 1u, 1u}, 16u,
        {a.p, 1u, true, nullptr, modes, sizes});
}

void q4_hk_totals(const Q4HkScratch& S, unsigned long long* misses, unsigned long long* bypassed,
                  unsigned long long* calls) {
    if (!S.counters) {
        if (misses) *misses = 0;
        if (bypassed) *bypassed = 0;
        if (calls) *calls = 0;
        return;
    }
    const auto rc = gpu::device_synchronize();
    if (rc != gpu::kSuccess) {
        throw std::runtime_error(std::string("q4_hk_totals: ") + gpu::error_string(rc));
    }
    const auto* c = static_cast<const int32_t*>(gpu::host_view(S.counters));
    if (!c) {
        throw std::runtime_error("q4_hk_totals: missing Metal host_view for counters");
    }
    uint64_t m = 0, b = 0, cl = 0;
    std::memcpy(&m, c + 8, sizeof(m));
    std::memcpy(&b, c + 10, sizeof(b));
    std::memcpy(&cl, c + 14, sizeof(cl));
    if (misses) *misses = m;
    if (bypassed) *bypassed = b;
    if (calls) *calls = cl;
}

void q4_hk_clear(uint64_t* ent, int slots, void* stream) {
    if (!ent || slots <= 0) return;
    const auto rc = gpu::memset_async(ent, 0, size_t(slots) * sizeof(uint64_t), static_cast<gpu::Stream>(stream));
    if (rc != gpu::kSuccess) {
        throw std::runtime_error(std::string("q4_hk_clear: ") + gpu::error_string(rc));
    }
}

bool q4_hk_supported() { return true; }

}  // namespace strata::poly
