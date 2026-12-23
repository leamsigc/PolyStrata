#include "engine.hpp"
#include "cold_lut_cache.hpp"
#include "gguf_types.hpp"
#include "inkling2.hpp"
#include "mmq.hpp"
#include "qwen35.hpp"
#include "qwen4.hpp"
#include "runtime.hpp"
#include "strata/gpu/metal.hpp"
#include "../src/poly/bell_compat.hpp"
#include "../src/poly/hw_topo.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <unistd.h>

namespace g = strata::gpu;
using strata::poly::Layer;
static void ck(g::Error e) { if (e != g::kSuccess) throw std::runtime_error(g::error_string(e)); }
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
static constexpr uint32_t kTestQ8_0 = 8; // GGML_TYPE_Q8_0

// Exercise the real engine allocation, sequence and graph machinery without a model or memory-pressure
// dependency. Only the host-memory reading and architecture-specific operations are replaced.
class MemoryEngine final : public strata::poly::Engine {
public:
    std::optional<uint64_t> host = uint64_t(64) << 30;
    std::optional<uint64_t> small_host;
    uint64_t total_ram = uint64_t(64) << 30;
    std::optional<size_t> mock_metal_used;
    size_t mock_host_extra = 0;
    Engine::MetalVmStats mock_vm_stats{0, 0, 0, 0, true};
    bool manual_clock = false;
    uint64_t mock_now_ms = 100000;
    mutable unsigned vm_stats_calls = 0;
    std::function<void(size_t)> on_resize;
    std::function<void(int)> on_layer_head;
    bool fail_rebind = false;
    bool mock_cache = false;
    bool supports_card_cache_bias = false;
    bool bell_defer_ok = true;
    unsigned resizes = 0;
    size_t resized_to = 0;
    void *key = nullptr, *value = nullptr, *draft_key = nullptr, *draft_idx = nullptr, *ring = nullptr;
    size_t key_row_bytes_ = 8;
    size_t val_row_bytes_ = 4;
    bool with_draft_ = false;
    bool with_kv_cow_ = false;
    std::vector<uint8_t> dummy_exp_backing;
    std::vector<float> warmup_tok_table_;

    explicit MemoryEngine(bool balanced = true, bool whole = false,
                          size_t key_row_bytes = 8, size_t val_row_bytes = 4,
                          bool with_draft = false, bool with_kv_cow = false)
        : key_row_bytes_(key_row_bytes), val_row_bytes_(val_row_bytes),
          with_draft_(with_draft), with_kv_cow_(with_kv_cow) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = !whole;
        opt_.max_context = 12288;
        opt_.gpu_experts = false;
        draft_ = with_draft;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        state_n_ = 4;
        state_dev_n_ = state_n_;
        state_ = static_cast<float*>(dmalloc(16, "test state"));
        layers_.resize(1);
        alloc_caches(); cover(1); seqs_.resize(1);
    }
    void grow(int64_t rows) { cover(rows); }
    size_t test_trim_card_kv(int64_t end) { return trim_card_kv(end); }
    size_t test_release_card_kv() { return release_card_kv(); }
    void test_zero_draft_gap(int64_t from, int64_t to) {
        zero_draft_gap(from, to);
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void* test_kv_cow_pfx_ptr(size_t idx) const {
        return const_cast<void*>(kv_cow_buf_view(bound_, idx).pfx);
    }
    void* test_buf_ptr(size_t idx) const { return idx < bufs_.size() ? bufs_[idx].p : nullptr; }
    size_t test_buf_cap(size_t idx) const { return idx < bufs_.size() ? bufs_[idx].capacity : 0; }
    bool supports_kv_cow_prefix() const override { return with_kv_cow_; }
    int64_t kv_cow_idx_block() const override { return with_kv_cow_ ? 4 : 0; }
    int64_t kv_cow_min_len() const override { return 0; }
    size_t test_projected_step_kv_bytes(const int* seqs, int n, const int32_t* guesses = nullptr,
                                        const int* multi_n_drafts = nullptr) const {
        return projected_step_kv_bytes(seqs, n, guesses, multi_n_drafts);
    }
    bool test_ensure_vram_for_kv(size_t more, bool allow_reclaim = true,
                                 strata::poly::MetalPendingFreeSnapshot* persist = nullptr) {
        return ensure_vram_for_kv(more, allow_reclaim, persist);
    }
    int64_t ahead_pos_for_test() const { return ahead_pos_; }
    void set_ahead_pos_for_test(int64_t p) { ahead_pos_ = p; }
    size_t pending_wired_bytes() const { return metal_pending_free_.freed_bytes; }
    void install_pending_for_test(const strata::poly::MetalPendingFreeSnapshot& s) { metal_pending_free_ = s; }
    void clear_pending_for_test() { metal_pending_free_ = {}; }
    void set_kv_resident_for_test(int r) { opt_.kv_resident = r; }
    size_t capacity() const { return bufs_[0].capacity; }
    size_t allocations() const { return dev_allocs_.size(); }
    int64_t covered() const { return kv_rows_; }
    size_t headroom() { return metal_host_headroom(); }
    bool pending_free_active() const { return metal_pending_free_.has_pending(); }
    size_t host_reserve() const { return metal_host_reserve(); }
    size_t small_cap() const { return metal_small_ram_cap(); }
    bool test_predict_partial_cache() const { return metal_predict_partial_cache(); }
    void configure_auto_window_fixture(int n_exp, size_t mat_bytes, int expert_cap = -1) {
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = n_exp;
        expert_cap_ = expert_cap;
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
    }
    size_t host_footprint() const { return metal_host_footprint_bytes(); }
    size_t planned_pool() const { return metal_planned_pool_bytes(); }
    int64_t auto_ram_mib(size_t budget_bytes) const { return metal_auto_ram_experts_mib(budget_bytes); }
    int test_default_stage_mib(bool lend) const { return default_stage_mib(lend); }
    int test_moe_stage_min_rows() const { return moe_stage_min_rows(); }
    bool test_batched(int n) const { return batched(layers_[0], n); }
    void set_pool_bytes(size_t b) { pool_bytes_ = b; }
    void set_cold_lut(size_t bytes, size_t reserved, bool mapped) {
        cold_lut_bytes_ = bytes;
        cold_lut_reserved_ = reserved;
        cold_lut_mapped_ = mapped ? std::make_unique<strata::poly::ColdLutMapping>() : nullptr;
    }
    void set_ram_experts_mib(int64_t m) { opt_.ram_experts_mib = m; }
    void set_pool_uncached(bool v) { opt_.pool_uncached = v; pool_uncached_ = v; }
    void set_stage_mib(int m) { opt_.stage_mib = m; }
    std::pair<size_t, size_t> test_plan_pool_sizes(size_t want, const std::vector<size_t>& cls_bytes,
                                                   const std::vector<size_t>& outside_cnt) {
        pool_sizes_.clear();
        std::vector<size_t> outside_bytes;
        outside_bytes.reserve(cls_bytes.size());
        for (size_t c = 0; c < cls_bytes.size(); ++c) {
            pool_sizes_.push_back({cls_bytes[c], 0, 0, 0, 0, 0, 0});
            outside_bytes.push_back(cls_bytes[c] * outside_cnt[c]);
        }
        size_t slots = 0, bytes = 0;
        plan_pool_sizes(want, outside_bytes, outside_cnt, slots, bytes);
        return {slots, bytes};
    }
    const std::vector<PoolSize>& test_pool_sizes() const { return pool_sizes_; }
    void set_batched_fixture(bool enable_mmq, bool in_step, bool windowed, bool block_pass, bool all_cached = false) {
        if (enable_mmq && !mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        if (!enable_mmq) mmq_.reset();
        n_moe_ = 1;
        n_expert_ = 4;
        cached_ = all_cached ? 4 : 1;
        layers_[0].moe = true;
        layers_[0].mmq = enable_mmq;
        in_step_ = in_step;
        windowed_ = windowed;
        block_pass_ = block_pass;
    }
    void set_trim_fixture(int n_exp, const std::vector<uint8_t*>& slots, bool answered = true) {
        n_moe_ = 1;
        n_expert_ = n_exp;
        opt_.ram_experts_mib = 0;   // select all resident slots in held so every slot is exercised
        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.exp_gate = L.exp_up = L.exp_down = nullptr;
        L.gu_bytes = L.u_bytes = L.d_bytes = 0;
        L.gu_stride = L.u_stride = 0;
        L.slot = slots;
        use_.assign((size_t) n_exp, answered ? 1 : 0);
        recent_.clear();
        prior_.clear();
        trim_dropped_slot_.clear();
        trim_drop_calls_ = 0;
        mapper_done_.store(true, std::memory_order_release);
    }
    void set_trim_slot(int e, uint8_t* ptr) { layers_[0].slot[(size_t) e] = ptr; }
    void test_invalidate_trim_dropped(int il, int e) { invalidate_trim_dropped(il, e); }
    void set_mapper_done(bool done) { mapper_done_.store(done, std::memory_order_release); }
    uint64_t test_trim_drop_calls() const { return trim_drop_calls_; }
    const std::vector<const uint8_t*>& test_trim_dropped_slot() const { return trim_dropped_slot_; }
    using Engine::MetalVmStats;
    static std::optional<uint64_t> eval_small_ram_vm(std::optional<uint64_t> file_backed,
                                                     uint64_t total,
                                                     uint64_t wired,
                                                     uint64_t reclaim,
                                                     uint64_t comp = 0,
                                                     uint64_t swap = 0,
                                                     uint32_t pressure_level = 0) {
        return metal_small_ram_avail_from_vm(file_backed, total, wired, reclaim, comp, swap, pressure_level);
    }
    static size_t eval_small_ram_cap_for(uint64_t total, uint64_t swap, bool growing = true,
                                         uint32_t pressure_level = 0,
                                         bool severe_swap_thrash = false) {
        return metal_small_ram_cap_for(total, swap, growing, pressure_level, severe_swap_thrash);
    }
    static bool eval_swap_is_growing(const MetalVmStats& vm, uint64_t prev_swap, uint64_t low_swap,
                                     uint64_t prev_swapout = UINT64_MAX) {
        return metal_swap_is_growing(vm, prev_swap, low_swap, prev_swapout);
    }
    static bool eval_pool_reseed_allowed(bool backed_off, size_t avail, size_t min_free, uint64_t total_ram,
                                         const MetalVmStats& vm, uint64_t prev_swap, uint64_t low_swap,
                                         const char** reason_out = nullptr,
                                         uint64_t prev_swapout = UINT64_MAX,
                                         bool in_place = false) {
        return metal_pool_reseed_allowed(backed_off, avail, min_free, total_ram, vm, prev_swap, low_swap, reason_out,
                                         prev_swapout, in_place);
    }
    static int eval_adaptive_swap_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                      uint64_t min_free_bytes, int in_flight) {
        return adaptive_swap_trade_cap(base_cap, avail_bytes, min_free_bytes, in_flight);
    }
    void set_reseed_fixture(size_t min_free, int64_t prows) {
        host_min_free_bytes_ = min_free;
        prompt_rows_ = prows;
        n_expert_ = 4;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].slot.assign(4, nullptr);
        prompt_use_.assign(4, 10.f);
        pool_uncached_ = true;
        rekeep_backed_off_ = false;
    }
    void setup_bounded_reseed_pool(size_t min_free, size_t n_slots, size_t slot_bytes) {
        set_reseed_fixture(min_free, 4096);
        n_expert_ = (int) n_slots;
        layers_[0].slot.assign(n_slots, nullptr);
        layers_[0].gu_bytes = slot_bytes / 3;
        layers_[0].u_bytes = slot_bytes / 3;
        layers_[0].d_bytes = slot_bytes - 2 * (slot_bytes / 3);
        layers_[0].gu_stride = layers_[0].gu_bytes;
        layers_[0].u_stride = layers_[0].u_bytes;
        dummy_exp_backing.assign(n_slots * slot_bytes, 0x5A);
        layers_[0].exp_gate = dummy_exp_backing.data();
        layers_[0].exp_up = dummy_exp_backing.data();
        layers_[0].exp_down = dummy_exp_backing.data();
        prompt_use_.assign(n_slots, 0.f);
        for (size_t e = 0; e < n_slots; ++e) prompt_use_[e] = float(100 - e);
        pool_sizes_.clear();
        pool_sizes_.push_back({slot_bytes, 0, 0, n_slots, 0, 0, n_slots});
        pool_size_of_.assign(layers_.size(), 0);
        pool_bytes_ = n_slots * slot_bytes;
        pool_ = std::make_unique<uint8_t[]>(pool_bytes_);
        pool_of_.assign(layers_.size() * n_slots, -1);
        pool_who_.assign(n_slots, -1);
        pool_prot_.assign(n_slots, 0);
        pool_pin_.assign(n_slots, 0);
        pool_tick_.assign(n_slots, 0);
        pool_ref_.assign(n_slots, 0);
        pool_state_ = std::make_unique<std::atomic<uint8_t>[]>(n_slots);
        for (size_t i = 0; i < n_slots; ++i) pool_state_[i].store(0, std::memory_order_relaxed);
        if (!workers_) workers_ = std::make_shared<strata::poly::Workers>(1);
    }
    void set_pool_reseed_inplace_env(int v) { metal_pool_reseed_inplace_env_ = v; }
    void set_swap_baseline(uint64_t prev_swap, uint64_t low_swap, uint64_t prev_swapout = UINT64_MAX) {
        metal_swap_prev_bytes_ = prev_swap;
        metal_swap_low_bytes_ = low_swap;
        metal_swapout_prev_bytes_ = prev_swapout;
        metal_swapout_window_base_bytes_ = prev_swapout;
        metal_calm_swap_samples_ = 0;
        metal_calm_swap_last_ms_ = UINT64_MAX;
    }
    uint64_t swap_prev() const { return metal_swap_prev_bytes_; }
    uint64_t swap_low() const { return metal_swap_low_bytes_; }
    uint64_t swapout_prev() const { return metal_swapout_prev_bytes_; }
    int calm_swap_samples() const { return metal_calm_swap_samples_; }
    const char* rekeep_backoff_reason() const { return rekeep_backoff_reason_; }
    void refill_with_limit(size_t limit) {
        recorded_ = true;
        metal_cache_limit_ = limit;
        if (!metal_slabs_.empty()) {
            metal_release_all_slabs();
        } else if (exp_) {
            std::erase(dev_allocs_, exp_);
            ck(cudaFree(exp_));
            exp_ = nullptr;
        }
        cached_ = 0;
        exp_at_ = 0;
        metal_cache_bytes_ = 0;
        layers_[0].slot.assign((size_t) n_expert_, nullptr);
        fill_expert_cache();
        metal_cache_limit_ = SIZE_MAX;
    }
    size_t slab_count() const { return metal_slabs_.size(); }
    bool is_all_cached() const { return all_cached(); }
    const std::vector<MetalExpertSlab>& slabs() const { return metal_slabs_; }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    size_t test_compute_target(bool for_runtime_mind = false) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void test_resize_cache(size_t limit) { metal_resize_cache(limit); }
    void set_max_vram_mib(int mib) { opt_.max_vram_mib = mib; }
    size_t test_shrink_slabs(size_t target) { return metal_shrink_cache(target); }
    int test_grow_slabs(size_t target, int max_slabs = 0, const std::function<bool()>& y = {}) {
        return metal_grow_cache(target, max_slabs, y);
    }
    void test_recycle_slot(int e) {
        uint8_t* p = layers_[0].slot[(size_t) e];
        if (!p) return;
        layers_[0].slot[(size_t) e] = nullptr;
        --cached_;
        exp_at_ = exp_at_ >= layers_[0].slot_bytes ? exp_at_ - layers_[0].slot_bytes : 0;
        const int t = layers_[0].trade;
        if (t >= 0) {
            if ((size_t) t >= metal_free_slots_.size()) metal_free_slots_.resize((size_t) t + 1);
            metal_free_slots_[(size_t) t].push_back(p);
        }
    }
    uint8_t* slot_ptr(int e) const { return layers_[0].slot[(size_t) e]; }
    size_t layer_slot_bytes() const { return layers_[0].slot_bytes; }
    void set_expert_use(int e, int64_t u) { use_[(size_t) e] = u; }
    void set_expert_recent(int e, float r) {
        if (recent_.size() < (size_t) n_expert_) recent_.assign((size_t) n_expert_, 0.f);
        recent_[(size_t) e] = r;
    }
    void slab_pattern_fixture(int n_exp, size_t mat_bytes) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-slab-arena-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true;
        opt_.expert_swaps = 0;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = 0;
        exp_at_ = 0;
        recorded_ = false;
        metal_cache_limit_ = SIZE_MAX;
        metal_cache_bytes_ = 0;
        dummy_exp_backing.resize(3 * (size_t) n_exp * mat_bytes);
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t gb = (uint8_t) (0x10 + (e & 0x3F));
            const uint8_t ub = (uint8_t) (0x50 + (e & 0x3F));
            const uint8_t db = (uint8_t) (0x90 + (e & 0x3F));
            uint8_t* g_dst = dummy_exp_backing.data() + (size_t) e * mat_bytes;
            uint8_t* u_dst = dummy_exp_backing.data() + (size_t) (n_exp + e) * mat_bytes;
            uint8_t* d_dst = dummy_exp_backing.data() + (size_t) (2 * n_exp + e) * mat_bytes;
            std::memset(g_dst, gb, mat_bytes);
            std::memset(u_dst, ub, mat_bytes);
            std::memset(d_dst, db, mat_bytes);
            // Tag first and last bytes with expert index so any truncation or mis-copy fails immediately.
            g_dst[0] = (uint8_t) e; g_dst[mat_bytes - 1] = (uint8_t) (e ^ 0xA5);
            u_dst[0] = (uint8_t) (e ^ 0x33); u_dst[mat_bytes - 1] = (uint8_t) (e ^ 0x5A);
            d_dst[0] = (uint8_t) (e ^ 0x77); d_dst[mat_bytes - 1] = (uint8_t) (e ^ 0xC3);
        }
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
        L.exp_gate = dummy_exp_backing.data();
        L.exp_up = dummy_exp_backing.data() + (size_t) n_exp * mat_bytes;
        L.exp_down = dummy_exp_backing.data() + (size_t) (2 * n_exp) * mat_bytes;
        L.slot.assign((size_t) n_exp, nullptr);
        use_.assign((size_t) n_exp, 0);
        recent_.assign((size_t) n_exp, 0.f);
        fill_expert_cache();
    }
    bool verify_expert_bytes(int e) const {
        const Layer& L = layers_[0];
        const uint8_t* s = L.slot[(size_t) e];
        if (!s) return false;
        const uint8_t* hv = static_cast<const uint8_t*>(g::host_view(s));
        if (!hv) return false;
        const uint8_t* g_exp = L.exp_gate + (size_t) e * L.gu_stride;
        const uint8_t* u_exp = L.exp_up + (size_t) e * L.u_stride;
        const uint8_t* d_exp = L.exp_down + (size_t) e * L.d_bytes;
        return std::memcmp(hv, g_exp, L.gu_bytes) == 0 &&
               std::memcmp(hv + L.gu_bytes, u_exp, L.u_bytes) == 0 &&
               std::memcmp(hv + L.gu2(), d_exp, L.d_bytes) == 0;
    }
    void* test_stream() const { return st_; }
    void* test_dmalloc(size_t b, const char* w) { return dmalloc(b, w); }
    unsigned growth_samples() const { return metal_growth_samples_; }
    uint64_t last_shrink_ms() const { return metal_last_shrink_ms_; }
    uint64_t last_mid_poll_ms() const { return metal_last_mid_poll_ms_; }
    uint64_t last_growth_sample_ms() const { return metal_last_growth_sample_ms_; }
    bool rekeep_backed_off_flag() const { return rekeep_backed_off_; }
    size_t last_reseed_fills() const { return last_pool_reseed_fills_; }
    size_t last_reseed_bytes() const { return last_pool_reseed_bytes_; }
    void call_rekeep() { rekeep(); }
    void call_pool_reseed() { pool_reseed(); }
    uint64_t reseed_skips() const { return pool_reseed_skips_; }
    int64_t current_prompt_rows() const { return prompt_rows_; }
    void set_cache_bytes(size_t b) { metal_cache_bytes_ = b; }
    void policy_fixture() {
        mock_cache = true; opt_.gpu_experts = true; n_moe_ = 1; n_expert_ = 2;
        cached_ = 0; metal_cache_bytes_ = size_t(1) << 20;
    }
    void attach_mock_exp(size_t cache_bytes) {
        policy_fixture();
        if (!exp_) exp_ = static_cast<uint8_t*>(dmalloc(256, "test mock expert allocation"));
        metal_cache_bytes_ = cache_bytes;
        freeze_experts_ = false;
    }
    bool mind(bool allow_grow = true, bool mid_gen = false) {
        if (!manual_clock) mock_now_ms += 60000;
        return metal_mind_memory(allow_grow, mid_gen);
    }
    bool mind_at(uint64_t t_ms, bool allow_grow = true) {
        manual_clock = true;
        mock_now_ms = t_ms;
        return metal_mind_memory(allow_grow, !allow_grow);
    }
    bool mind_at(uint64_t t_ms, bool allow_grow, bool mid_gen) {
        manual_clock = true;
        mock_now_ms = t_ms;
        return metal_mind_memory(allow_grow, mid_gen);
    }
    bool mind_card_at(uint64_t t_ms, bool allow_grow = true) {
        manual_clock = true;
        mock_now_ms = t_ms;
        return mind_card_vram(allow_grow, !allow_grow);
    }
    bool mind_card_at(uint64_t t_ms, bool allow_grow, bool mid_gen) {
        manual_clock = true;
        mock_now_ms = t_ms;
        return mind_card_vram(allow_grow, mid_gen);
    }
    void freeze_policy() { freeze_experts_ = true; }
    void small_cache_fill_fixture(int n_exp, size_t mat_bytes, size_t fake_scratch_floats = 0,
                                  size_t fake_state_floats = 4, bool alloc_h_state = false, int swaps = 0) {
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-small-cache-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true;
        opt_.expert_swaps = swaps;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = 0;
        exp_at_ = 0;
        scratch_at_ = fake_scratch_floats;
        state_n_ = fake_state_floats;
        state_dev_n_ = state_n_;
        if (alloc_h_state && !h_state_) {
            h_state_bytes_ = 16;
            h_state_ = static_cast<uint8_t*>(hmalloc(h_state_bytes_, "test h_state"));
        }
        recorded_ = false;
        metal_cache_limit_ = SIZE_MAX;
        metal_cache_bytes_ = 0;
        dummy_exp_backing.assign((size_t) n_exp * mat_bytes, 0);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = mat_bytes;
        L.gu_stride = L.u_stride = mat_bytes;
        L.exp_gate = dummy_exp_backing.data();
        L.exp_up = dummy_exp_backing.data();
        L.exp_down = dummy_exp_backing.data();
        L.slot.assign((size_t) n_exp, nullptr);
        use_.assign((size_t) n_exp, 0);
        fill_expert_cache();
    }
    void bell_fixture() {
        opt_.metal_optimize = true;
        opt_.gpu_experts = true;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        n_moe_ = 1;
        n_expert_ = 2;
        cached_ = 1;
        n_used_ = 2;
        buf_rows_ = 32;
        metal_bell_ready_ = true;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(dmalloc(sizeof(strata::poly::MetalBellSlot), "test bell"));
        d_slots_ = static_cast<void**>(dmalloc(2 * sizeof(void*), "test slots"));
    }
    void set_bell_cache(int n_moe, int n_expert, int cached) {
        n_moe_ = n_moe;
        n_expert_ = n_expert;
        cached_ = cached;
    }
    int test_bell_chunk() const { return metal_bell_chunk_size(); }
    bool allow_record = true;
    bool allow_direct = false;
    void set_defer_rank(int r) { opt_.defer_rank = r; }
    void set_in_step(bool v) { in_step_ = v; }
    void set_workers_count(int n) { workers_ = std::make_shared<strata::poly::Workers>(n); }
    bool test_bell_on(int n) const { return bell_on(n); }
    bool metal_bell_defer_ok() const override { return bell_defer_ok; }
    bool can_record(int) const override { return allow_record; }
    bool can_direct_bell(int) const override { return allow_direct; }
    void fill(unsigned char byte) {
        for (const auto& b : bufs_) ck(g::memset_async(b.p, byte, b.capacity, static_cast<g::Stream>(st_)));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void check_prefix(size_t key_bytes, unsigned char byte) {
        std::vector<unsigned char> result(key_bytes);
        ck(g::memcpy_sync(result.data(), key, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "old KV contents changed");
        result.resize(17);
        ck(g::memcpy_sync(result.data(), ring, result.size(), g::kDeviceToHost));
        require(std::all_of(result.begin(), result.end(), [=](auto v) { return v == byte; }), "fixed ring changed");
    }
    void add_sequence() {
        seqs_.resize(2); park_bound(); bound_ = 1; pos_ = kv_rows_ = kv_reach_ = 0;
        state_ = static_cast<float*>(dmalloc(16, "test sequence state"));
        alloc_caches(); cover(1); park_bound(); take_bound(0);
    }
    void select(int seq) { hold(seq); }
    void set_position(int64_t pos) { pos_ = pos; }
    void check_other_capacity() {
        bool rejected = false;
        try { (void) seq_buf(1, static_cast<char*>(key) + 5000 * 8); }
        catch (const std::logic_error&) { rejected = true; }
        require(rejected, "seq_buf accepted an offset past destination allocation");
    }
    void cache_graph(void* resource = nullptr) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph; g::GraphExec exec;
        ck(g::begin_capture(s)); ck(g::memset_async(resource ? resource : key, 9, 8, s)); ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph)); ck(g::graph_destroy(graph)); graphs_.push_back(exec);
        auto& l = layers_[0];
        l.heads = l.shared = l.tail = l.card_moe = {exec}; l.rows_heads[{1}] = exec;
        passes_[{1}] = exec; tail_ = exec;
        metal_bell_chunk_slots_[exec] = {0, 1};
        for (auto& q : seqs_) { q.heads = {{exec}}; q.passes[{1}] = exec; q.tail = exec; }
    }
    void check_graphs_empty() {
        require(graphs_.empty() && passes_.empty() && metal_bell_chunk_slots_.empty() && !tail_,
                "engine graph survived relocation");
        const auto& l = layers_[0];
        require(l.heads.empty() && l.shared.empty() && l.tail.empty() && l.card_moe.empty() && l.rows_heads.empty(),
                "layer graph survived relocation");
        for (const auto& q : seqs_) require(q.heads.empty() && q.passes.empty() && !q.tail, "parked graph survived relocation");
    }
    void freeze_with_cache() {
        exp_ = static_cast<uint8_t*>(dmalloc(256, "test frozen expert allocation"));
        metal_cache_bytes_ = 256; freeze_experts_ = true;
    }
    void warmup_kv_oom_fixture() {
        opt_.graphs = true;
        opt_.dump = false;
        opt_.max_context = 12288;
        pos_ = 0;
        n_vocab_ = 16;
        rows_ = 1;
        kv_rows_ = 0;
        kv_reach_ = 0;
        bufs_[0].capacity = 0;
        attach_mock_exp(size_t(1024) << 20);
        host = 0;
        recorded_ = true;
        stats_.tokens = 77;
        use_ = {3, 5};
        recent_ = {1.25f, 2.5f};
        picks_ = true;
        picks_has_logits_ = true;
        eval_picks_ = true;
        eval_picks_keep_logits_ = true;
    }
    void warmup_picks_throw_fixture() {
        opt_.graphs = true;
        opt_.dump = false;
        opt_.max_context = 12288;
        opt_.window = 1;
        opt_.gpu_experts = false;
        pos_ = 0;
        n_embd_ = 64;
        n_vocab_ = 16;
        n_layer_ = 1;
        lo_ = 0;
        hi_ = 1;
        rows_ = 1;
        layers_.resize(1);
        layers_[0].moe = false;
        layers_[0].fixed = false;
        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(n_embd_) * sizeof(float);
        warmup_tok_table_.assign(size_t(n_vocab_) * size_t(n_embd_), 0.1f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(warmup_tok_table_.data());
        r_ = static_cast<float*>(dmalloc(size_t(n_embd_) * sizeof(float), "warmup r"));
        xn_ = static_cast<float*>(dmalloc(size_t(n_embd_) * sizeof(float), "warmup xn"));
        h_r_ = static_cast<float*>(hmalloc(size_t(n_embd_) * sizeof(float), "warmup h_r"));
        at_ = static_cast<long long*>(dmalloc(2 * sizeof(long long), "warmup at"));
        h_at_ = static_cast<long long*>(hmalloc(2 * sizeof(long long), "warmup h_at"));
        logits_ = static_cast<float*>(dmalloc(size_t(n_vocab_) * sizeof(float), "warmup logits"));
        h_logits_ = static_cast<float*>(hmalloc(size_t(n_vocab_) * sizeof(float), "warmup h_logits"));
        d_picks_ = static_cast<strata::poly::Likeliest*>(dmalloc(sizeof(strata::poly::Likeliest), "warmup d_picks"));
        h_picks_ = static_cast<strata::poly::Likeliest*>(hmalloc(sizeof(strata::poly::Likeliest), "warmup h_picks"));
        float* head_w = static_cast<float*>(dmalloc(size_t(n_vocab_) * size_t(n_embd_) * sizeof(float), "warmup head"));
        std::memset(g::host_view(head_w), 0, size_t(n_vocab_) * size_t(n_embd_) * sizeof(float));
        output_ = {head_w, 0u, n_embd_, n_vocab_, 1.0f};
        freeze_experts_ = false;
        recorded_ = true;
        stats_.tokens = 99;
        use_ = {11, 13};
        recent_ = {0.5f, 3.5f};
    }
    bool test_freeze_experts() const { return freeze_experts_; }
    bool test_recorded() const { return recorded_; }
    bool test_picks() const { return picks_; }
    bool test_picks_has_logits() const { return picks_has_logits_; }
    bool test_eval_picks() const { return eval_picks_; }
    bool test_eval_picks_keep_logits() const { return eval_picks_keep_logits_; }
    const std::vector<int64_t>& test_use() const { return use_; }
    const std::vector<float>& test_recent() const { return recent_; }
    static bool test_metal_gpu_embed_enabled() noexcept { return metal_gpu_embed_enabled(); }
    void set_cache_bias(float b) { opt_.cache_bias = b; }
    bool test_picks_like_alone() const { return picks_like_alone(); }
    bool card_cache_bias() const override { return supports_card_cache_bias; }
    void picks_fixture() {
        n_used_ = 4;
        opt_.dump = false;
        h_wts_ = static_cast<float*>(hmalloc(16 * sizeof(float), "test h_wts"));
        d_slots_ = static_cast<void**>(dmalloc(4 * sizeof(void*), "test slots"));
    }
    void legacy_cache_fixture() {
        // A valid empty GGUF supplies only the file-size query in fill_expert_cache(); no weights are loaded.
        const auto path = std::filesystem::temp_directory_path() /
                          ("poly-metal-memory-growth-" + std::to_string(getpid()) + ".gguf");
        const uint64_t header[] = {(uint64_t(3) << 32) | 0x46554747, 0, 0, 0};
        { std::ofstream out(path, std::ios::binary); out.write(reinterpret_cast<const char*>(header), sizeof(header)); }
        try { gg_ = std::make_unique<strata::poly::Shards>(path.string()); }
        catch (...) { std::filesystem::remove(path); throw; }
        std::filesystem::remove(path);
        opt_.gpu_experts = true; n_moe_ = n_expert_ = cached_ = 1;
        exp_ = static_cast<uint8_t*>(dmalloc(1024, "test legacy expert allocation"));
        metal_cache_bytes_ = 1024; layers_[0].slot = {exp_};
        cache_graph(exp_);
    }
protected:
    MetalVmStats metal_vm_stats() const override {
        ++vm_stats_calls;
        return mock_vm_stats;
    }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    std::optional<uint64_t> metal_host_available() const override { return host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override { return small_host ? small_host : host; }
    uint64_t metal_host_total_bytes() const override { return total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_metal_used ? *mock_metal_used : Engine::metal_current_allocated_bytes();
    }
    size_t host_extra_bytes() const override { return mock_host_extra; }
    void metal_resize_cache(size_t limit) override {
        if (!mock_cache) { Engine::metal_resize_cache(limit); return; }
        ++resizes; resized_to = limit; metal_cache_bytes_ = limit;
        if (on_resize) on_resize(limit);
    }
    void alloc_caches() override {
        {
            const bool cow = with_kv_cow_;
            alloc_for_kv_cow_ = cow;
            key = kv_alloc(key_row_bytes_, 1);
            if (fail_rebind && again_ != SIZE_MAX) {
                alloc_for_kv_cow_ = false;
                fail_rebind = false;
                throw std::runtime_error("injected rebind failure");
            }
            value = kv_alloc(val_row_bytes_, cow ? 4 : 2);
            if (with_draft_) {
                alloc_for_draft_ = true;
                draft_key = kv_alloc(val_row_bytes_, 1);
                if (cow) draft_idx = kv_alloc(val_row_bytes_, 4);
                alloc_for_draft_ = false;
            }
            alloc_for_kv_cow_ = false;
        }
        ring = seq_alloc(17, "test fixed ring");
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 4; }
    size_t card_row_bytes() const override { return 10; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    bool bells() const override { return true; }
    void layer_head(Layer&, int il, int) override {
        if (on_layer_head) on_layer_head(il);
    }
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

// Standalone harness verifying Qwen4/Qwen35-style slots_moved() + route_card() gate=4 parity against
// Engine::route_cached(), cache_bias == 0 non-allocation, prompt-batch & all_cached() fallbacks, and
// in-place cache_b_ updates with Metal graph replay across dynamic expert swaps.
class CacheBiasRouteEngine final : public strata::poly::Engine {
public:
    static constexpr int kLayers = 2;
    static constexpr int kExperts = 16;
    static constexpr int kUsed = 4;
    static constexpr int kMaxRows = strata::poly::kStageRows;

    CacheBiasRouteEngine() {
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        n_layer_ = kLayers;
        n_moe_ = kLayers;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        layers_.resize(kLayers);
        for (int il = 0; il < kLayers; ++il) {
            layers_[il].moe = true;
            layers_[il].slot.assign(kExperts, nullptr);
        }
        dummy_slot_ = static_cast<uint8_t*>(dmalloc(64, "test dummy slot"));
        rl_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kExperts * sizeof(float), "test rl"));
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(int32_t), "test d_ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(kMaxRows) * kUsed * sizeof(float), "test d_wts"));
        set_cached_ranges({{0, 4}, {4, 8}});
    }

    bool card_cache_bias() const override { return true; }
    const float* cache_bias_ptr() const { return cache_b_; }

    void set_cache_bias(float cb) {
        opt_.cache_bias = cb;
        if (cb > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
    }

    void set_cached_ranges(const std::vector<std::pair<int, int>>& ranges) {
        cached_ = 0;
        for (int il = 0; il < kLayers; ++il) {
            std::fill(layers_[il].slot.begin(), layers_[il].slot.end(), nullptr);
            for (int e = ranges[il].first; e < ranges[il].second; ++e) {
                layers_[il].slot[e] = dummy_slot_;
                ++cached_;
            }
        }
    }

    void notify_slots_moved() { slots_moved(); }

    void upload_logits(const std::vector<float>& logits) {
        h2d(rl_, logits.data(), logits.size() * sizeof(float));
        sync_st("test logits");
    }

    void run_gpu_route(int il, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false");
        sync_st("test route_card");
        read_outputs(n, ids, w);
    }

    g::GraphExec capture_gpu_route(int il, int n) {
        auto s = static_cast<g::Stream>(st_);
        g::Graph graph;
        g::GraphExec exec;
        ck(g::begin_capture(s));
        require(route_card(il, n, d_ids_, d_wts_), "route_card returned false during capture");
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));
        return exec;
    }

    void replay_gpu_route(g::GraphExec exec, int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ck(g::graph_launch(exec, static_cast<g::Stream>(st_)));
        sync_st("test route_card replay");
        read_outputs(n, ids, w);
    }

    void run_cpu_route(int il, const std::vector<float>& logits, int n, bool use_cached,
                       std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.assign(size_t(n) * kUsed, -1);
        w.assign(size_t(n) * kUsed, 0.f);
        std::vector<float> tmp(2 * kExperts, 0.f);
        for (int r = 0; r < n; ++r) {
            const float* row = logits.data() + size_t(r) * kExperts;
            int* rid = ids.data() + size_t(r) * kUsed;
            float* rw = w.data() + size_t(r) * kUsed;
            if (use_cached) route_cached(layers_[il], il, row, -1, rid, rw, tmp.data());
            else route(il, row, -1, rid, rw, tmp.data());
        }
    }

protected:
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = (size_t) n_expert_;
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "test cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        sync_st("cache bias");
    }

    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, n_expert_, n_used_, n, strata::poly::kGateSoftmaxLogitAdd, 1.f,
                                     cache_b_ + (size_t) il * n_expert_, nullptr, true, 0.f, ids, w, st_);
            return true;
        }
        strata::poly::route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
        return true;
    }

    void route(int, const float* logits, int32_t, int* ids, float* w, float* tmp) const override {
        float* probs = tmp;
        float mx = logits[0];
        for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
        double all = 0.0;
        for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
        const float inv = float(1.0 / all);
        float sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (probs[e] > probs[best]) best = e;
            ids[k] = best;
            w[k] = probs[best] * inv;
            sum += w[k];
            probs[best] = -1.f;
        }
        const float denom = std::max(sum, 6.103515625e-5f);
        for (int k = 0; k < n_used_; ++k) w[k] /= denom;
    }

    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void alloc_caches() override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    void read_outputs(int n, std::vector<int32_t>& ids, std::vector<float>& w) {
        ids.resize(size_t(n) * kUsed);
        w.resize(size_t(n) * kUsed);
        ck(g::memcpy_sync(ids.data(), d_ids_, ids.size() * sizeof(int32_t), g::kDeviceToHost));
        ck(g::memcpy_sync(w.data(), d_wts_, w.size() * sizeof(float), g::kDeviceToHost));
    }

    uint8_t* dummy_slot_ = nullptr;
    float* cache_b_ = nullptr;
};

// Minimal Engine subclass verifying frequency-aware gradual shrink_host_ram(target_bytes) and Metal
// unified-memory direct zero-blit Engine::stage().
class HostShrinkEngine final : public strata::poly::Engine {
public:
    static constexpr int kExperts = 6;
    static constexpr size_t kMatBytes = size_t(64) << 10;   // 64 KiB per matrix (4 macOS pages)
    static constexpr size_t kExpBytes = 3 * kMatBytes;      // 192 KiB per expert

    HostShrinkEngine() {
        opt_.gpu_experts = true;
        opt_.ram_experts_mib = -2;
        n_embd_ = 64;
        n_ff_exp_ = 64;
        n_expert_ = kExperts;
        n_used_ = 2;
        n_layer_ = 1;
        n_moe_ = 1;
        lo_ = 0;
        hi_ = 1;
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        workers_ = std::make_shared<strata::poly::Workers>(2);

        backing_.resize((size_t) kExperts * kExpBytes);
        for (int e = 0; e < kExperts; ++e) {
            std::memset(backing_.data() + (size_t) e * kMatBytes, 0x10 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (kExperts + e) * kMatBytes, 0x30 + e, kMatBytes);
            std::memset(backing_.data() + (size_t) (2 * kExperts + e) * kMatBytes, 0x50 + e, kMatBytes);
        }

        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_type = L.u_type = L.d_type = kTestQ8_0;
        L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
        L.gu_stride = L.u_stride = kMatBytes;
        L.gu_step = L.gu2();
        L.exp_gate = backing_.data();
        L.exp_up = backing_.data() + (size_t) kExperts * kMatBytes;
        L.exp_down = backing_.data() + (size_t) (2 * kExperts) * kMatBytes;
        L.slot.assign(kExperts, nullptr);
        L.slot[4] = static_cast<uint8_t*>(dmalloc(256, "test vram slot"));   // VRAM-cached: must never be dropped

        // Distinct scores: coldest -> hottest among droppable {0..3}: e=2 (0.005), e=1 (0.2), e=3 (2.0), e=0 (5.01).
        // e=4 is VRAM-cached and e=5 is locked (both have score 0.0f so any bug ignoring slot/locked would pick them first).
        recent_ = {5.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
        use_ = {10, 200, 5, 0, 0, 0};
        locked_ = {0, 0, 0, 0, 0, 1};
        locks_ready_.store(true, std::memory_order_release);

        stage_bytes_ = 2 * kExpBytes;
        stage_ = static_cast<uint8_t*>(dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"));
        seqs_.resize(1);
    }

    bool pages_dropped_latched() const { return host_pages_dropped_; }
    bool host_dropped_empty() const { return host_dropped_.empty(); }
    uint8_t dropped_at(int e) const {
        return (size_t) e < host_dropped_.size() ? host_dropped_[(size_t) e] : 0;
    }
    void set_kept_all() { kept_.assign(kExperts, 1); }
    void clear_kept() { kept_.clear(); }
    void mark_reused(int il, size_t e) { clear_host_dropped(il, e); }
    void run_stage(const int32_t* experts, int m) {
        std::memset(g::host_view(stage_), 0xAA, stage_bytes_ + 256 + strata::poly::kTail);
        stage(layers_[0], experts, m, st_);
    }
    const uint8_t* stage_host_bytes() const { return static_cast<const uint8_t*>(g::host_view(stage_)); }
    bool has_stage_pins() const { return h_stage_[0] != nullptr || h_stage_[1] != nullptr; }
    size_t layer_gu_step() const { return layers_[0].gu_step; }

protected:
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 64; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> backing_;
};

// Minimal real-Engine fixture with 12 layers (layer 0 dense, layers 1..10 MoE, layer 11 dense) and real Q8_0
// experts (50% cached in VRAM, 50% cold on CPU) to verify bounded chunked Metal Doorbell recording, replay,
// --defer-rank cross-chunk deferral, whole_first_layers(), invalidation, rec_short_ fallback, bell_pending_
// unwinding, and STRATA_METAL_BELL=0 fallback.
class BellChunkEngine final : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 4, kUsed = 2, kLayers = 12, kMoeLayers = 10;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;          // 2 blocks * 34 B = 68 B
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;    // 64 * 68 = 4352 B
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;
    int first_layers_ = 0;

    BellChunkEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = true;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = 16;
        n_layer_ = kLayers;
        lo_ = 0;
        hi_ = kLayers;
        rows_ = 4;
        buf_rows_ = 32;
        n_moe_ = kMoeLayers;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        defer_aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming)); ev_ = ev;
        ev_row_[0] = ev;

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(n_vocab_) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.05f * std::sin(float(i) * 0.37f + 0.13f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "bell g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "bell h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "bell d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "bell rl"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "bell xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "bell q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "bell ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "bell wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kLayers) * kExperts * sizeof(void*), "bell slots"));
        at_ = static_cast<long long*>(dmalloc(size_t(rows_) * 2 * sizeof(long long), "bell at"));
        h_at_stride_ = size_t(rows_) * 2;
        h_at_ = static_cast<long long*>(hmalloc(2 * h_at_stride_ * sizeof(long long), "bell h_at"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "bell h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_cpu"));
        for (int p = 0; p < 2; ++p) {
            h_x_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_x_def"));
            h_cpu_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "bell h_cpu_def"));
        }

        metal_bell_slots_ = kMoeLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot), "bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "bell fids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "bell cpu"));
        h_bell_cpu_ = static_cast<float*>(g::host_view(d_bell_cpu_));
        metal_bell_ready_ = true;

        auto fill_q8_matrix = [](uint8_t* dst, int seed) {
            const uint16_t fp16_small = 0x2400; // 2^-6 = 0.015625
            for (int row = 0; row < kFf; ++row) {
                for (int blk = 0; blk < kEmbd / 32; ++blk) {
                    uint8_t* b = dst + (size_t(row) * (kEmbd / 32) + size_t(blk)) * 34;
                    std::memcpy(b, &fp16_small, 2);
                    for (int q = 0; q < 32; ++q) {
                        const int v = ((seed * 17 + row * 7 + blk * 13 + q * 3) % 15) - 7;
                        b[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
        };

        host_exp_.assign(size_t(kLayers) * kExperts * 3 * kMatBytes, 0);
        const size_t total_cached = size_t(kMoeLayers) * 2;
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "bell exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(kLayers);
        clamp_exp_.assign(kLayers, INFINITY);
        clamp_shexp_.assign(kLayers, INFINITY);
        use_.assign(size_t(kLayers) * kExperts, 0);
        dense_bias_.resize(kLayers, nullptr);
        route_logits_.resize(kLayers, nullptr);
        route_logits_host_.resize(kLayers);

        size_t arena_off = 0;
        for (int il = 0; il < kLayers; ++il) {
            Layer& L = layers_[il];
            L.fixed = true;
            std::vector<float> bias(kEmbd);
            for (int i = 0; i < kEmbd; ++i) bias[i] = 0.01f * float(il + 1) * std::cos(float(i) * 0.29f + float(il));
            dense_bias_[il] = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "bell dense bias"));
            std::memcpy(g::host_view(dense_bias_[il]), bias.data(), kEmbd * sizeof(float));

            if (il == 0 || il == kLayers - 1) {
                L.moe = false;
                continue;
            }
            L.moe = true;
            L.gu_type = L.u_type = L.d_type = kTestQ8_0;
            L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
            L.gu_stride = L.u_stride = kMatBytes;
            L.slot_bytes = kSlotBytes;
            L.slot.assign(kExperts, nullptr);

            uint8_t* layer_base = host_exp_.data() + size_t(il) * kExperts * 3 * kMatBytes;
            L.exp_gate = layer_base;
            L.exp_up = layer_base + size_t(kExperts) * kMatBytes;
            L.exp_down = layer_base + size_t(2 * kExperts) * kMatBytes;

            for (int e = 0; e < kExperts; ++e) {
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_gate) + size_t(e) * kMatBytes, il * 31 + e * 3 + 1);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_up) + size_t(e) * kMatBytes, il * 31 + e * 3 + 2);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_down) + size_t(e) * kMatBytes, il * 31 + e * 3 + 3);
            }
            for (int e = 0; e < 2; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[e] = dst;
                ++cached_;
            }

            route_logits_host_[il].resize(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                const bool odd = ((il + r) & 1) != 0;
                float* row = route_logits_host_[il].data() + size_t(r) * kExperts;
                row[0] = odd ? 1.0f : 4.0f;
                row[1] = odd ? 4.0f : 1.0f;
                row[2] = odd ? 0.5f : 3.0f;
                row[3] = odd ? 3.0f : 0.5f;
            }
            route_logits_[il] = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "bell rlogits"));
            std::memcpy(g::host_view(route_logits_[il]), route_logits_host_[il].data(),
                        size_t(rows_) * kExperts * sizeof(float));
        }
        seqs_.resize(1);
    }

    std::vector<float> run_and_read(int32_t tok, int defer_rank, int first_layers = 0) {
        opt_.defer_rank = defer_rank;
        eval_wants_logits_ = true;
        first_layers_ = first_layers;
        const int32_t tokens[1] = {tok};
        run(tokens, 1);
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        std::vector<float> out(kEmbd);
        ck(g::memcpy_sync(out.data(), r_, out.size() * sizeof(float), g::kDeviceToHost));
        return out;
    }
    size_t pass_count() const { return passes_.size(); }
    size_t chunk_slot_count() const { return metal_bell_chunk_slots_.size(); }
    std::vector<std::pair<int, int>> sorted_chunk_slots() const {
        std::vector<std::pair<int, int>> out;
        for (const auto& [gptr, range] : metal_bell_chunk_slots_) out.push_back(range);
        std::sort(out.begin(), out.end());
        return out;
    }
    void invalidate() { metal_invalidate_graphs(); }
    void reset_stats() { stats_ = {}; }
    void reset_use() { std::fill(use_.begin(), use_.end(), 0); }
    int64_t total_use(int e) const {
        int64_t s = 0;
        for (int il = 0; il < kLayers; ++il)
            if (layers_[il].moe) s += use_[size_t(il) * kExperts + size_t(e)];
        return s;
    }
    void set_rec_short(bool v) {
        rec_short_ = v;
        if (!v) rec_off_ = 0;
    }
    void set_fail_after_first_chunk(bool v) { fail_after_first_chunk_ = v; }
    void set_throw_on_launch(int nth) { throw_on_launch_ = nth; launch_count_ = 0; saw_bell_pending_on_throw_ = false; }
    bool saw_bell_pending_on_throw() const { return saw_bell_pending_on_throw_; }
    bool test_bell_pending() const { return bell_pending(); }
    bool has_null_pass() const {
        for (const auto& [k, g] : passes_)
            if (!g) return true;
        return false;
    }
    size_t graph_count() const { return graphs_.size(); }

protected:
    void on_end_capture() override {
        if (fail_after_first_chunk_) {
            rec_short_ = true;
            fail_after_first_chunk_ = false;
        }
    }
    void on_graph_launch() override {
        ++launch_count_;
        if (throw_on_launch_ > 0 && launch_count_ == throw_on_launch_) {
            saw_bell_pending_on_throw_ = bell_pending();
            throw_on_launch_ = 0;
            throw std::runtime_error("injected mid-pass launch failure");
        }
    }
    int whole_first_layers() const override { return first_layers_; }
    bool bells() const override { return true; }
    bool metal_bell_defer_ok() const override { return true; }
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = size_t(n_expert_);
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "bell cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

    void layer_head(Layer& L, int il, int n) override {
        if (!L.moe) {
            for (int r = 0; r < n; ++r)
                strata::poly::axpy(dense_bias_[il], 1.0f, r_ + size_t(r) * kEmbd, kEmbd, true, st_);
            return;
        }
        strata::poly::copy2(r_, xn_, n * kEmbd, route_logits_[il], rl_, n * kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, n, st_);
        if (!(whole_rec_ && bell_)) {
            strata::poly::copy2(rl_, h_rl_, n * kExperts, xn_, h_x_, n * kEmbd, st_);
        }
    }
    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
            strata::poly::route_rows_consensus(rl_, d_slots_ + size_t(il) * kExperts, kExperts, kUsed, n, 1.0f,
                                               opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true,
                                               0.0f, ids, w, st_);
            return true;
        }
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, kExperts, kUsed, n, strata::poly::kGateSoftmaxLogitAdd, 1.0f,
                                     cache_b_ + size_t(il) * kExperts, nullptr, true, 0.0f, ids, w, st_, 0, 0.0f, 2,
                                     false, nullptr, opt_.cache_bias_from_rank);
            return true;
        }
        strata::poly::route_rows(rl_, kExperts, kUsed, n, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f, ids, w, st_);
        return true;
    }
    void route(int, const float* logits, int32_t, int* ids, float* w, float*) const override {
        float mx = logits[0];
        for (int e = 1; e < kExperts; ++e) mx = std::max(mx, logits[e]);
        float p[kExperts];
        float sum = 0.f;
        for (int e = 0; e < kExperts; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
        for (int e = 0; e < kExperts; ++e) p[e] /= sum;
        int ord[kExperts] = {0, 1, 2, 3};
        std::sort(ord, ord + kExperts, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) { ids[k] = ord[k]; w[k] = p[ord[k]]; wsum += w[k]; }
        for (int k = 0; k < kUsed; ++k) w[k] /= wsum;
    }
    void moe_shared(const Layer&, int, int n) override {
        ck(g::memset_async(fo_, 0, size_t(n) * kEmbd * sizeof(float), static_cast<g::Stream>(st_)));
    }
    void layer_tail(Layer&, int, int n) override {
        strata::poly::axpy(fo_, 1.0f, r_, n * kEmbd, true, st_);
    }

private:
    bool fail_after_first_chunk_ = false;
    int throw_on_launch_ = 0;
    int launch_count_ = 0;
    bool saw_bell_pending_on_throw_ = false;
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    std::vector<float*> dense_bias_;
    std::vector<float*> route_logits_;
    std::vector<std::vector<float>> route_logits_host_;
    float* cache_b_ = nullptr;
};

// Minimal real-Engine fixture for Engine::step() Metal Doorbell: 12 layers (0 dense, 1..10 MoE, 11 dense),
// 4 sequences, real Q8_0 experts (50% cached in VRAM, 50% cold on CPU), verifying chunked & unchunked whole-pass
// recording, direct fallback on recording failure, bell_defer_ on vs off, bell_pending_ unwind recovery,
// --cache-bias fallback, and trim_step_graphs() eviction cleanup + partial chunk eviction recovery.
class StepBellEngine final : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 4, kUsed = 2, kLayers = 12, kMoeLayers = 10;
    static constexpr int kVocab = 16, kSeqs = 4;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;

    bool tail_by_rows_flag = false;
    bool bell_defer_ok_flag = true;

    StepBellEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = true;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.batch = kSeqs - 1;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = kVocab;
        n_layer_ = kLayers;
        lo_ = 0;
        hi_ = kLayers;
        rows_ = 8;
        buf_rows_ = 32;
        n_moe_ = kMoeLayers;
        kv_rows_ = 64;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        defer_aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        for (int k = 0; k < 2; ++k) {
            g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming));
            ev_row_[k] = ev;
        }
        ev_ = ev_row_[0];

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(kVocab) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.05f * std::sin(float(i) * 0.37f + 0.13f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "step fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "step g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "step h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "step d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "step rl"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "step xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "step q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "step ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "step wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kLayers) * kExperts * sizeof(void*), "step slots"));
        at_ = static_cast<long long*>(dmalloc(size_t(rows_) * 2 * sizeof(long long), "step at"));
        h_at_stride_ = size_t(rows_) * 2;
        h_at_ = static_cast<long long*>(hmalloc(2 * h_at_stride_ * sizeof(long long), "step h_at"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "step h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_cpu"));
        h_ids_ = static_cast<int32_t*>(hmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "step h_ids"));
        h_wts_ = static_cast<float*>(hmalloc(size_t(rows_) * kUsed * sizeof(float), "step h_wts"));
        for (int p = 0; p < 2; ++p) {
            h_x_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_x_def"));
            h_cpu_def_[p] = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "step h_cpu_def"));
        }

        wlogits_rows_ = rows_;
        wlogits_ = static_cast<float*>(dmalloc(size_t(rows_) * kVocab * sizeof(float), "step wlogits"));
        h_wlogits_ = static_cast<float*>(hmalloc(size_t(rows_) * kVocab * sizeof(float), "step h_wlogits"));
        d_picks_ = static_cast<strata::poly::Likeliest*>(
            dmalloc(size_t(rows_) * sizeof(strata::poly::Likeliest), "step d_picks"));
        h_picks_ = static_cast<strata::poly::Likeliest*>(
            hmalloc(size_t(rows_) * sizeof(strata::poly::Likeliest), "step h_picks"));

        float* head_w = static_cast<float*>(dmalloc(size_t(kVocab) * kEmbd * sizeof(float), "step head"));
        float* h_head = static_cast<float*>(g::host_view(head_w));
        for (int v = 0; v < kVocab; ++v)
            for (int c = 0; c < kEmbd; ++c)
                h_head[size_t(v) * kEmbd + c] = 0.12f * std::cos(float(v * 7 + c * 5) * 0.19f + 0.1f);
        output_ = {head_w, 0u, kEmbd, kVocab, 1.0f};

        metal_bell_slots_ = kMoeLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot), "step bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(kMoeLayers) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(
            dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "step bell ids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "step bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "step bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "step bell cpu"));
        h_bell_cpu_ = static_cast<float*>(g::host_view(d_bell_cpu_));
        metal_bell_ready_ = true;

        auto fill_q8_matrix = [](uint8_t* dst, int seed) {
            const uint16_t fp16_small = 0x2400; // 2^-6 = 0.015625
            for (int row = 0; row < kFf; ++row) {
                for (int blk = 0; blk < kEmbd / 32; ++blk) {
                    uint8_t* b = dst + (size_t(row) * (kEmbd / 32) + size_t(blk)) * 34;
                    std::memcpy(b, &fp16_small, 2);
                    for (int q = 0; q < 32; ++q) {
                        const int v = ((seed * 17 + row * 7 + blk * 13 + q * 3) % 15) - 7;
                        b[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
        };

        host_exp_.assign(size_t(kLayers) * kExperts * 3 * kMatBytes, 0);
        const size_t total_cached = size_t(kMoeLayers) * 2;
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "step exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(kLayers);
        clamp_exp_.assign(kLayers, INFINITY);
        clamp_shexp_.assign(kLayers, INFINITY);
        use_.assign(size_t(kLayers) * kExperts, 0);
        dense_bias_.resize(kLayers, nullptr);
        route_logits_.resize(kLayers, nullptr);

        size_t arena_off = 0;
        for (int il = 0; il < kLayers; ++il) {
            Layer& L = layers_[il];
            L.fixed = true;
            std::vector<float> bias(kEmbd);
            for (int i = 0; i < kEmbd; ++i) bias[i] = 0.01f * float(il + 1) * std::cos(float(i) * 0.29f + float(il));
            dense_bias_[il] = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "step dense bias"));
            std::memcpy(g::host_view(dense_bias_[il]), bias.data(), kEmbd * sizeof(float));

            if (il == 0 || il == kLayers - 1) {
                L.moe = false;
                continue;
            }
            L.moe = true;
            L.gu_type = L.u_type = L.d_type = kTestQ8_0;
            L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
            L.gu_stride = L.u_stride = kMatBytes;
            L.slot_bytes = kSlotBytes;
            L.slot.assign(kExperts, nullptr);

            uint8_t* layer_base = host_exp_.data() + size_t(il) * kExperts * 3 * kMatBytes;
            L.exp_gate = layer_base;
            L.exp_up = layer_base + size_t(kExperts) * kMatBytes;
            L.exp_down = layer_base + size_t(2 * kExperts) * kMatBytes;

            for (int e = 0; e < kExperts; ++e) {
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_gate) + size_t(e) * kMatBytes, il * 31 + e * 3 + 1);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_up) + size_t(e) * kMatBytes, il * 31 + e * 3 + 2);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_down) + size_t(e) * kMatBytes, il * 31 + e * 3 + 3);
            }
            for (int e = 0; e < 2; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[e] = dst;
                ++cached_;
            }

            std::vector<float> rl(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                const bool odd = ((il + r) & 1) != 0;
                float* row = rl.data() + size_t(r) * kExperts;
                row[0] = odd ? 1.0f : 4.0f;
                row[1] = odd ? 4.0f : 1.0f;
                row[2] = odd ? 0.5f : 3.0f;
                row[3] = odd ? 3.0f : 0.5f;
            }
            route_logits_[il] = static_cast<float*>(dmalloc(rl.size() * sizeof(float), "step rlogits"));
            std::memcpy(g::host_view(route_logits_[il]), rl.data(), rl.size() * sizeof(float));
        }
        seqs_.resize(kSeqs);
        for (int s = 0; s < kSeqs; ++s) {
            seqs_[s].pos = 0;
            seqs_[s].kv_rows = 64;
            seqs_[s].kv_reach = 0;
        }
    }

    void reset_positions() {
        pos_ = 0;
        for (auto& q : seqs_) q.pos = 0;
    }

    std::vector<float> step_and_read(const std::vector<int>& seqs, const std::vector<int32_t>& toks, int defer_rank) {
        reset_positions();
        opt_.defer_rank = defer_rank;
        step(seqs.data(), toks.data(), int(seqs.size()));
        std::vector<float> out(seqs.size() * kVocab);
        for (size_t i = 0; i < seqs.size(); ++i)
            std::memcpy(out.data() + i * kVocab, logits_of(int(i)), kVocab * sizeof(float));
        return out;
    }

    void invalidate() { metal_invalidate_graphs(); }
    void reset_stats() { stats_ = {}; }
    void reset_use() { std::fill(use_.begin(), use_.end(), 0); }
    int64_t total_use(int e) const {
        int64_t s = 0;
        for (int il = 0; il < kLayers; ++il)
            if (layers_[il].moe) s += use_[size_t(il) * kExperts + size_t(e)];
        return s;
    }
    void set_rec_short(bool v) {
        rec_short_ = v;
        if (!v) rec_off_ = 0;
    }
    void set_fail_after_first_chunk(bool v) { fail_after_first_chunk_ = v; }
    void set_throw_on_launch(int nth) { throw_on_launch_ = nth; launch_count_ = 0; saw_bell_pending_on_throw_ = false; }
    bool saw_bell_pending_on_throw() const { return saw_bell_pending_on_throw_; }
    bool test_bell_pending() const { return bell_pending(); }
    void set_workers(int threads) { workers_ = std::make_shared<strata::poly::Workers>(threads); }
    bool test_in_step_bell_on(int n, int defer_rank) {
        const int prev_defer = opt_.defer_rank;
        const bool prev_step = in_step_;
        opt_.defer_rank = defer_rank;
        in_step_ = true;
        const bool ok = bell_on(n);
        in_step_ = prev_step;
        opt_.defer_rank = prev_defer;
        return ok;
    }
    void set_cache_bias(float cb, int from_rank = 0, float cons_bias = 0.f) {
        opt_.cache_bias = cb;
        opt_.cache_bias_from_rank = from_rank;
        opt_.consensus_bias = cons_bias;
        if (cb > 0.f || cons_bias > 0.f) bias_rl_.assign(kExperts, 0.f);
        else bias_rl_.clear();
        if (cb > 0.f) slots_moved();
    }
    bool test_consensus_active(int il, int n, bool in_step, bool in_step_guesses) {
        const bool prev_s = in_step_, prev_g = in_step_guesses_;
        in_step_ = in_step;
        in_step_guesses_ = in_step_guesses;
        const bool ok = consensus_routing_active(il, n);
        in_step_ = prev_s;
        in_step_guesses_ = prev_g;
        return ok;
    }
    void set_consensus_test_logits(bool enable) {
        for (int il = 0; il < kLayers; ++il) {
            if (!layers_[il].moe) continue;
            std::vector<float> rl(size_t(rows_) * kExperts);
            for (int r = 0; r < rows_; ++r) {
                float* row = rl.data() + size_t(r) * kExperts;
                if (enable) {
                    if (r == 0) {
                        // Row 0: cold e2 (5.0) is Top-1 -> enters C_forced; VRAM e0 (3.5) is #2.
                        row[0] = 3.5f; row[1] = 1.0f; row[2] = 5.0f; row[3] = 0.5f;
                    } else {
                        // Rows 1..3: VRAM e0 (5.0) is Top-1; cold e3 (3.0) beats cold e2 (2.0) without consensus,
                        // but with consensus_bias=1.5 e2 gets 3.5 > 3.0 and converges onto row 0's forced e2!
                        row[0] = 5.0f; row[1] = 0.5f; row[2] = 2.0f; row[3] = 3.0f;
                    }
                } else {
                    const bool odd = ((il + r) & 1) != 0;
                    row[0] = odd ? 1.0f : 4.0f;
                    row[1] = odd ? 4.0f : 1.0f;
                    row[2] = odd ? 0.5f : 3.0f;
                    row[3] = odd ? 3.0f : 0.5f;
                }
            }
            std::memcpy(g::host_view(route_logits_[il]), rl.data(), rl.size() * sizeof(float));
        }
    }
    size_t step_pass_count() const { return step_passes_.size(); }
    size_t step_used_count() const { return step_used_.size(); }
    size_t chunk_slot_count() const { return metal_bell_chunk_slots_.size(); }
    size_t graph_count() const { return graphs_.size(); }
    bool has_null_step_pass() const {
        for (const auto& [k, g] : step_passes_)
            if (!g) return true;
        return false;
    }
    std::vector<std::pair<int, int>> sorted_chunk_slots() const {
        std::vector<std::pair<int, int>> out;
        for (const auto& [gptr, range] : metal_bell_chunk_slots_) out.push_back(range);
        std::sort(out.begin(), out.end());
        return out;
    }
    void run_trim_step_graphs(size_t keep, bool all) { trim_step_graphs(keep, all); }
    // Simulate partial chunk corruption: drop one chunk from step_passes_ (destroying it) or erase a slot entry.
    void corrupt_remove_middle_chunk() {
        for (auto it = step_passes_.begin(); it != step_passes_.end(); ++it) {
            if (!it->second) continue;
            auto sit = metal_bell_chunk_slots_.find(it->second);
            if (sit != metal_bell_chunk_slots_.end() && sit->second.first > 0) {
                void* g = it->second;
                step_passes_.erase(it);
                graphs_.erase(std::remove(graphs_.begin(), graphs_.end(), g), graphs_.end());
                rec_made_.erase(g);
                step_used_.erase(g);
                metal_bell_chunk_slots_.erase(g);
                ck(g::graph_exec_destroy(static_cast<g::GraphExec>(g)));
                return;
            }
        }
    }
    void corrupt_erase_one_chunk_slot() {
        if (!metal_bell_chunk_slots_.empty()) metal_bell_chunk_slots_.erase(metal_bell_chunk_slots_.begin());
    }

    // Opt-in helper to test --batch-mtp + --defer-rank >= 0 + recorded Metal Doorbell + rollback.
    void enable_batch_mtp_for_test() {
        if (guesses_ready_) return;
        opt_.batch_mtp = true;
        opt_.batch_mtp_mode = strata::poly::BatchMtpMode::kOn;
        draft_ = true;
        block_layer_ = true;
        rec_n_ = kEmbd;
        rec_dev_n_ = rec_n_;
        state_n_ = rec_n_ + kEmbd;
        state_dev_n_ = state_n_;
        const size_t state_floats = state_n_ + size_t(rows_) * kEmbd;
        for (int s = 0; s < kSeqs; ++s) {
            seqs_[s].state = static_cast<float*>(dmalloc(state_floats * sizeof(float), "step seq state"));
            std::memset(g::host_view(seqs_[s].state), 0, state_floats * sizeof(float));
        }
        state_ = seqs_[0].state;
        hn_ = state_ + rec_n_;
        snap_dtype_ = strata::poly::SnapDtype::kF32;
        snap_stride_ = rec_n_;
        step_snap_slots_ = kSeqs;
        step_snap_ = static_cast<float*>(dmalloc(size_t(kSeqs) * snap_stride_ * sizeof(float), "step snap"));
        snap_ = step_snap_;
        step_h_rows_ = 2 * kSeqs;
        step_h_ = static_cast<float*>(dmalloc(size_t(2 * kSeqs) * kEmbd * sizeof(float), "step h"));
        h_guesses_ = static_cast<strata::poly::Likeliest*>(
            hmalloc(size_t(kSeqs) * sizeof(strata::poly::Likeliest), "step guesses"));
        guesses_ready_ = true;
    }
    std::vector<float> step_guesses_and_read(const std::vector<int>& seqs, const std::vector<int32_t>& toks,
                                             const std::vector<int32_t>& guesses, int defer_rank,
                                             const std::vector<int>& kept) {
        reset_positions();
        opt_.defer_rank = defer_rank;
        step(seqs.data(), toks.data(), int(seqs.size()), guesses.data());
        int total_rows = 0;
        for (int32_t gtok : guesses) total_rows += (gtok >= 0 ? 2 : 1);
        std::vector<float> out(size_t(total_rows) * kVocab);
        for (int r = 0; r < total_rows; ++r)
            std::memcpy(out.data() + size_t(r) * kVocab, logits_of(r), kVocab * sizeof(float));
        if (!kept.empty()) {
            keep_step(kept.data());
            ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        }
        return out;
    }
    std::vector<float> read_seq_state_rec(int seq) {
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        std::vector<float> v(kEmbd);
        const float* p = (seq == bound_) ? state_ : seqs_[size_t(seq)].state;
        std::memcpy(v.data(), g::host_view(p), size_t(kEmbd) * sizeof(float));
        return v;
    }
    std::vector<float> tok_embed_ref(int32_t tok) const {
        std::vector<float> v(kEmbd);
        std::memcpy(v.data(), tok_table_.data() + size_t(tok) * kEmbd, size_t(kEmbd) * sizeof(float));
        return v;
    }
    void set_win_for_test(int w) { win_ = w; }
    void clear_step_seqs_for_test() { step_seqs_.clear(); step_snap_idx_.clear(); }
    bool last_in_step_guesses() const { return last_in_step_guesses_; }
    int last_can_record_n() const { return last_can_record_n_; }

    // Test Engine::run() window() halves branch with 16-bit FP16 snapshots (tight 3 * snap_stride_ * 2B allocation).
    std::vector<float> test_window_halves_fp16(const std::vector<int32_t>& toks4, int keep_n) {
        enable_batch_mtp_for_test();
        metal_invalidate_graphs();
        bind(0);
        reset_positions();
        opt_.defer_rank = -1;
        opt_.window = 4;
        snap_places_ = 3;
        snap_dtype_ = strata::poly::SnapDtype::kFP16;
        snap_stride_ = (rec_n_ + 15u) & ~size_t(15u);
        const size_t tight_bytes = size_t(snap_places_) * snap_stride_ * sizeof(uint16_t);
        snap_ = static_cast<float*>(dmalloc(tight_bytes, "tight fp16 win snap"));
        step_snap_ = snap_;
        if (!tok_fp16_dev_) {
            tok_fp16_dev_ = static_cast<uint16_t*>(
                dmalloc(size_t(kVocab) * kEmbd * sizeof(uint16_t), "tok fp16 table"));
            uint16_t* hv = static_cast<uint16_t*>(g::host_view(tok_fp16_dev_));
            for (size_t i = 0; i < tok_table_.size(); ++i) {
                const _Float16 h = static_cast<_Float16>(tok_table_[i]);
                std::memcpy(hv + i, &h, sizeof(uint16_t));
            }
        }
        const bool prev_draft = draft_;
        draft_ = false;
        halves_ = true;
        halves_snap_at_seen_.clear();
        window(toks4.data(), int(toks4.size()));
        keep(keep_n);
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
        halves_ = false;
        draft_ = prev_draft;
        snap_dtype_ = strata::poly::SnapDtype::kF32;
        snap_stride_ = rec_n_;
        snap_ = static_cast<float*>(dmalloc(size_t(kSeqs) * snap_stride_ * sizeof(float), "step snap restore"));
        step_snap_ = snap_;
        return read_seq_state_rec(0);
    }
    const std::vector<const void*>& halves_snap_at_seen() const { return halves_snap_at_seen_; }
    size_t fp16_snap_stride_bytes() const { return ((kEmbd + 15u) & ~size_t(15u)) * sizeof(uint16_t); }
    std::vector<float> tok_embed_fp16_ref(int32_t tok) const {
        std::vector<float> v(kEmbd);
        for (int i = 0; i < kEmbd; ++i)
            v[i] = static_cast<float>(static_cast<_Float16>(tok_table_[size_t(tok) * kEmbd + i]));
        return v;
    }

protected:
    void on_end_capture() override {
        if (fail_after_first_chunk_) {
            rec_short_ = true;
            fail_after_first_chunk_ = false;
        }
    }
    void on_graph_launch() override {
        ++launch_count_;
        if (throw_on_launch_ > 0 && launch_count_ == throw_on_launch_) {
            saw_bell_pending_on_throw_ = bell_pending();
            throw_on_launch_ = 0;
            throw std::runtime_error("injected mid-pass launch failure");
        }
    }
    bool bells() const override { return true; }
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return guesses_ready_; }
    bool tail_by_rows() const override { return tail_by_rows_flag; }
    bool metal_bell_defer_ok() const override { return bell_defer_ok_flag; }
    bool can_record(int n) const override {
        last_can_record_n_ = n;
        return true;
    }
    void draft_rows_of(const Row*, const int32_t*, int, strata::poly::Likeliest*, float*) override {}
    void slots_moved() override {
        if (!(opt_.cache_bias > 0.f)) return;
        const size_t ne = size_t(n_expert_);
        std::vector<float> b(layers_.size() * ne, 0.f);
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe) continue;
            const size_t nslot = std::min(ne, L.slot.size());
            for (size_t e = 0; e < nslot; ++e)
                if (L.slot[e]) b[il * ne + e] = opt_.cache_bias;
        }
        if (!cache_b_) cache_b_ = static_cast<float*>(dmalloc(b.size() * sizeof(float), "step cache_b"));
        h2d(cache_b_, b.data(), b.size() * sizeof(float));
        ck(g::stream_synchronize(static_cast<g::Stream>(st_)));
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return guesses_ready_ ? kEmbd : 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void output_rows(int r0, int m, float* dst) override {
        strata::poly::copy2(r_ + size_t(r0) * kEmbd, dst, m * kEmbd, nullptr, nullptr, 0, st_);
    }
    void save_layer(int, int64_t, uint8_t*) override {}

    void layer_head(Layer& L, int il, int n) override {
        if (il == 0) {
            last_in_step_guesses_ = in_step_guesses_;
            if (guesses_ready_ && rows_of_) {
                for (int r = 0; r < n; ++r) {
                    float* st_dst = seq_state(rows_of_[r].seq, state_);
                    strata::poly::copy2(r_ + size_t(r) * kEmbd, st_dst, kEmbd, nullptr, nullptr, 0, st_);
                    if (rows_of_[r].snap) {
                        strata::poly::copy2(st_dst, rows_of_[r].snap, kEmbd, nullptr, nullptr, 0, st_);
                    }
                }
            } else if (guesses_ready_ && !rows_of_ && snap_bits_ != 0 && snap_at_ != nullptr &&
                       snap_dtype_ == strata::poly::SnapDtype::kFP16 && tok_fp16_dev_ && tok_) {
                halves_snap_at_seen_.push_back(snap_at_);
                size_t slot = 0;
                for (int r = 0; r < n; ++r) {
                    if ((snap_bits_ >> r) & 1u) {
                        void* dst = snap_ptr(snap_at_, slot * snap_stride_);
                        ck(g::memcpy_async(dst, tok_fp16_dev_ + size_t(tok_[r]) * kEmbd,
                                           size_t(kEmbd) * sizeof(uint16_t), g::kDeviceToDevice,
                                           static_cast<g::Stream>(st_)));
                        ++slot;
                    }
                }
            }
        }
        if (!L.moe) {
            for (int r = 0; r < n; ++r)
                strata::poly::axpy(dense_bias_[il], 1.0f, r_ + size_t(r) * kEmbd, kEmbd, true, st_);
            return;
        }
        const int r0 = (rows_of_ && n_rows_of_ > 0 && rows_of_[0].seq >= 0 && rows_of_[0].seq + n <= rows_)
                           ? rows_of_[0].seq
                           : 0;
        strata::poly::copy2(r_, xn_, n * kEmbd, route_logits_[il] + size_t(r0) * kExperts, rl_, n * kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, n, st_);
        strata::poly::copy2(rl_, h_rl_, n * kExperts, xn_, h_x_, n * kEmbd, st_);
    }
    bool route_card(int il, int n, int32_t* ids, float* w) override {
        if (consensus_routing_active(il, n) && d_slots_ && !h_slots_.empty()) {
            strata::poly::route_rows_consensus(rl_, d_slots_ + size_t(il) * kExperts, kExperts, kUsed, n, 1.0f,
                                               opt_.cache_bias, opt_.consensus_bias, opt_.cache_bias_from_rank, true,
                                               0.0f, ids, w, st_);
            return true;
        }
        if (opt_.cache_bias > 0.f && cache_b_ && !all_cached() && n < strata::poly::kStageRows) {
            strata::poly::route_rows(rl_, kExperts, kUsed, n, strata::poly::kGateSoftmaxLogitAdd, 1.0f,
                                     cache_b_ + size_t(il) * kExperts, nullptr, true, 0.0f, ids, w, st_, 0, 0.0f, 2,
                                     false, nullptr, opt_.cache_bias_from_rank);
            return true;
        }
        strata::poly::route_rows(rl_, kExperts, kUsed, n, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f, ids, w, st_);
        return true;
    }
    void route(int, const float* logits, int32_t, int* ids, float* w, float*) const override {
        float mx = logits[0];
        for (int e = 1; e < kExperts; ++e) mx = std::max(mx, logits[e]);
        float p[kExperts];
        float sum = 0.f;
        for (int e = 0; e < kExperts; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
        for (int e = 0; e < kExperts; ++e) p[e] /= sum;
        int ord[kExperts] = {0, 1, 2, 3};
        std::sort(ord, ord + kExperts, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) { ids[k] = ord[k]; w[k] = p[ord[k]]; wsum += w[k]; }
        for (int k = 0; k < kUsed; ++k) w[k] /= wsum;
    }
    void moe_shared(const Layer&, int, int n) override {
        ck(g::memset_async(fo_, 0, size_t(n) * kEmbd * sizeof(float), static_cast<g::Stream>(st_)));
    }
    void layer_tail(Layer&, int, int n) override {
        strata::poly::axpy(fo_, 1.0f, r_, n * kEmbd, true, st_);
    }

private:
    bool fail_after_first_chunk_ = false;
    int throw_on_launch_ = 0;
    int launch_count_ = 0;
    bool saw_bell_pending_on_throw_ = false;
    bool guesses_ready_ = false;
    bool last_in_step_guesses_ = false;
    mutable int last_can_record_n_ = 0;
    uint16_t* tok_fp16_dev_ = nullptr;
    std::vector<const void*> halves_snap_at_seen_;
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    std::vector<float*> dense_bias_;
    std::vector<float*> route_logits_;
    float* cache_b_ = nullptr;
};

// Minimal real-Engine fixture for Track R4-2: 1-slot Metal Doorbell in draft_step() for il = n_layer_
// with partial VRAM cache (8/16 experts cached, n_used = 8), exercising 0 misses, partial misses, all 8 misses,
// chained i = 0/1/2 draft steps, il = n_layer_ stats/use/recent bounds, metal_bell_ring_layer failure fallback,
// and exception-safety bell_unwind() before bell_serve().
class BatchMtpGateEngine final : public strata::poly::Engine {
public:
    struct Config {
        bool can_batch_mtp = true;
        bool enable_batch_mtp = true;
        bool can_snap16 = false;
        strata::poly::BatchMtpMode batch_mtp_mode = strata::poly::BatchMtpMode::kOff;
        strata::poly::SnapDtype snap_dtype = strata::poly::SnapDtype::kF32;
        int batch_mtp_max_seqs = 2;
        float batch_mtp_min_hit = 0.60f;
        int defer_rank = -1;
        int window = 4;
        int batch = 3;
    };
    Config cfg;
    explicit BatchMtpGateEngine(const Config& c) : cfg(c) {
        opt_.batch_mtp = cfg.enable_batch_mtp;
        opt_.batch_mtp_mode = cfg.batch_mtp_mode;
        opt_.batch_mtp_max_seqs = cfg.batch_mtp_max_seqs;
        opt_.batch_mtp_min_hit = cfg.batch_mtp_min_hit;
        opt_.snap_dtype = cfg.snap_dtype;
        opt_.defer_rank = cfg.defer_rank;
        opt_.batch = cfg.batch;
        opt_.window = cfg.window;
        opt_.max_context = 64;
        opt_.prompt_batch = 32;
        opt_.gpu_experts = false;
        n_embd_ = 64;
        n_ff_exp_ = 64;
        n_expert_ = 4;
        n_used_ = 1;
        n_vocab_ = 16;
        n_layer_ = 1;
        n_moe_ = 1;
        lo_ = 0;
        hi_ = 1;
        draft_ = true;
        block_layer_ = true;
        layers_.resize(1);
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        alloc();
    }
    bool snap_is_shared() const { return snap_ != nullptr && step_snap_ != nullptr && snap_ == step_snap_; }
    size_t snap_alloc_bytes() const { return snap_alloc_bytes_; }
    strata::poly::SnapDtype actual_snap_dtype() const { return snap_dtype_; }
    uint64_t snap_ovf_fallbacks() const { return snap_ovf_fallbacks_; }
    bool has_snap_ovf_buf() const { return d_snap_ovf_ != nullptr && h_snap_ovf_ != nullptr; }
    const void* snap_base_ptr() const { return step_snap_ ? step_snap_ : snap_; }
    void simulate_snap_ovf_and_check() {
        if (h_snap_ovf_) *h_snap_ovf_ = 1u;
        check_snap_overflow_and_fallback();
    }
    uint32_t read_snap_ovf() const { return h_snap_ovf_ ? *h_snap_ovf_ : 0u; }
    void set_all_cached_for_test(bool all) { cached_ = all ? (n_moe_ * n_expert_) : 0; }
    void set_defer_rank_for_test(int r) { opt_.defer_rank = r; }
    bool test_should_draft(int active_seqs) { return should_draft_step(active_seqs); }
    void test_record_step(int64_t d_gpu, int64_t d_cpu, double d_cpu_ms, double step_ms) {
        record_gate_step_stats(d_gpu, d_cpu, d_cpu_ms, step_ms);
    }
    void test_record_accept(int offered, int accepted) { record_gate_accept(offered, accepted); }

protected:
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return cfg.can_batch_mtp; }
    bool supports_snap16() const override { return cfg.can_snap16; }
    size_t recurrent_floats() const override { return 128; }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return n_embd_; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

class DraftBellEngine final : public strata::poly::Engine {
public:
    static constexpr int kEmbd = 64, kFf = 64, kExperts = 16, kUsed = 8, kTrunkLayers = 2, kDraftLayer = 2, kVocab = 16;
    static constexpr size_t kQ8RowBytes = (kEmbd / 32) * 34;
    static constexpr size_t kMatBytes = size_t(kFf) * kQ8RowBytes;
    static constexpr size_t kSlotBytes = ((3 * kMatBytes + 256 + 7) / 8) * 8;

    bool fail_route_card = false;
    bool throw_after_moe_card = false;
    bool last_used_bell = false;

    ~DraftBellEngine() override { n_swap_ = 0; }

    DraftBellEngine() {
        opt_.metal_optimize = true;
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = false;
        opt_.max_context = 64;
        opt_.window = 4;
        opt_.draft = true;
        opt_.draft_vocab = kVocab;
        opt_.expert_swaps = 0;
        opt_.cache_bias = 0.f;
        opt_.dump = false;
        freeze_experts_ = true;

        n_embd_ = kEmbd;
        n_ff_exp_ = kFf;
        n_expert_ = kExperts;
        n_used_ = kUsed;
        n_vocab_ = kVocab;
        n_layer_ = kTrunkLayers;
        lo_ = 0;
        hi_ = kTrunkLayers;
        rows_ = 4;
        buf_rows_ = 32;
        n_moe_ = kTrunkLayers + 1;
        draft_ = true;
        block_layer_ = true;
        kv_rows_ = 64;

        workers_ = std::make_shared<strata::poly::Workers>(2);
        aside_ = std::make_unique<strata::poly::Aside>();
        route_tmp_.resize(size_t(2 * kExperts));
        g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
        g::Event ev; ck(g::event_create(&ev, g::kEventDisableTiming)); ev_ = ev;
        ev_row_[0] = ev;

        tok_type_ = 0; // kTypeF32
        tok_row_ = size_t(kEmbd) * sizeof(float);
        tok_table_.resize(size_t(kVocab) * kEmbd);
        for (size_t i = 0; i < tok_table_.size(); ++i)
            tok_table_[i] = 0.08f * std::sin(float(i) * 0.41f + 0.17f);
        tok_embd_ = reinterpret_cast<const uint8_t*>(tok_table_.data());

        // State + hn_ (row 0 = model output, row 1 = draft own output).
        rec_n_ = 0;
        rec_dev_n_ = 0;
        state_n_ = kEmbd;
        state_dev_n_ = state_n_;
        state_ = static_cast<float*>(dmalloc(size_t(1 + rows_) * kEmbd * sizeof(float), "draft state"));
        hn_ = state_;
        float* h_hn = static_cast<float*>(g::host_view(hn_));
        for (int i = 0; i < kEmbd; ++i) h_hn[i] = 0.04f * std::cos(float(i) * 0.23f + 0.3f);
        h_guess_ = static_cast<strata::poly::Likeliest*>(hmalloc(sizeof(strata::poly::Likeliest), "draft guess"));

        cur_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft cur"));
        r_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft r"));
        xn_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft xn"));
        fo_ = static_cast<float*>(dmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft fo"));
        g_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * 2 * kFf * sizeof(float), "draft g"));
        h_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kFf * sizeof(float), "draft h"));
        d_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * kEmbd * sizeof(float), "draft d"));
        rl_ = static_cast<float*>(dmalloc(size_t(rows_) * kExperts * sizeof(float), "draft rl"));
        logits_ = static_cast<float*>(dmalloc(size_t(kVocab) * sizeof(float), "draft logits"));
        xq_ = dmalloc(size_t(rows_) * strata::kernels::native_q8_1_bytes(kEmbd), "draft xq");
        q8_ = dmalloc(size_t(rows_) * kUsed * strata::kernels::native_q8_1_bytes(kFf), "draft q8");
        d_ids_ = static_cast<int32_t*>(dmalloc(size_t(rows_) * kUsed * sizeof(int32_t), "draft ids"));
        d_wts_ = static_cast<float*>(dmalloc(size_t(rows_) * kUsed * sizeof(float), "draft wts"));
        d_slots_ = static_cast<void**>(dmalloc(size_t(kTrunkLayers + 1) * kExperts * sizeof(void*), "draft slots"));
        h_r_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_r"));
        h_rl_ = static_cast<float*>(hmalloc(size_t(rows_) * kExperts * sizeof(float), "draft h_rl"));
        h_x_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_x"));
        h_cpu_ = static_cast<float*>(hmalloc(size_t(rows_) * kEmbd * sizeof(float), "draft h_cpu"));

        // Shared-expert contribution vector (non-zero so we verify shared + GPU + CPU accumulation into fo_).
        shared_vec_ = static_cast<float*>(dmalloc(kEmbd * sizeof(float), "draft shared"));
        float* h_sh = static_cast<float*>(g::host_view(shared_vec_));
        for (int i = 0; i < kEmbd; ++i) h_sh[i] = 0.03f * std::sin(float(i) * 0.19f - 0.5f);

        // Output head matrix [kEmbd, kVocab] F32.
        float* head_w = static_cast<float*>(dmalloc(size_t(kVocab) * kEmbd * sizeof(float), "draft head"));
        float* h_head = static_cast<float*>(g::host_view(head_w));
        for (int v = 0; v < kVocab; ++v)
            for (int c = 0; c < kEmbd; ++c)
                h_head[size_t(v) * kEmbd + c] = 0.15f * std::cos(float(v * 11 + c * 3) * 0.17f);
        output_ = {head_w, 0u, kEmbd, kVocab, 1.0f};

        // Metal doorbell buffers (>= 1 slot).
        metal_bell_slots_ = kTrunkLayers;
        d_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(
            dmalloc(size_t(metal_bell_slots_) * sizeof(strata::poly::MetalBellSlot), "draft bell meta"));
        h_metal_bell_ = static_cast<strata::poly::MetalBellSlot*>(g::host_view(d_metal_bell_));
        std::memset(h_metal_bell_, 0, size_t(metal_bell_slots_) * sizeof(strata::poly::MetalBellSlot));
        d_bell_ids_ = static_cast<int32_t*>(dmalloc(size_t(strata::poly::kMetalBellMaxJobs) * sizeof(int32_t), "draft bell ids"));
        const size_t bell_row_bytes = size_t(strata::poly::kMetalBellMaxRows) * kEmbd * sizeof(float);
        for (int p = 0; p < 2; ++p) {
            d_bell_x_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell x"));
            h_bell_x_[p] = static_cast<float*>(g::host_view(d_bell_x_[p]));
            d_bell_cpu_def_[p] = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell def"));
            h_bell_cpu_def_[p] = static_cast<float*>(g::host_view(d_bell_cpu_def_[p]));
        }
        d_bell_cpu_ = static_cast<float*>(dmalloc(bell_row_bytes, "draft bell cpu"));
        h_bell_cpu_ = static_cast<float*>(g::host_view(d_bell_cpu_));
        metal_bell_ready_ = true;

        auto fill_q8_matrix = [](uint8_t* dst, int seed) {
            const uint16_t fp16_small = 0x2400; // 2^-6 = 0.015625
            for (int row = 0; row < kFf; ++row) {
                for (int blk = 0; blk < kEmbd / 32; ++blk) {
                    uint8_t* b = dst + (size_t(row) * (kEmbd / 32) + size_t(blk)) * 34;
                    std::memcpy(b, &fp16_small, 2);
                    for (int q = 0; q < 32; ++q) {
                        const int v = ((seed * 19 + row * 7 + blk * 11 + q * 5) % 15) - 7;
                        b[2 + q] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    }
                }
            }
        };

        const size_t n_layers_total = size_t(kTrunkLayers + 1);
        host_exp_.assign(n_layers_total * kExperts * 3 * kMatBytes, 0);
        const size_t total_cached = n_layers_total * 8; // 8/16 experts cached per layer (50%)
        exp_ = static_cast<uint8_t*>(dmalloc(total_cached * kSlotBytes + 256, "draft exp arena"));
        std::memset(g::host_view(exp_), 0, total_cached * kSlotBytes + 256);

        layers_.resize(n_layers_total);
        clamp_exp_.assign(n_layers_total, INFINITY);
        clamp_shexp_.assign(n_layers_total, INFINITY);
        use_.assign(n_layers_total * kExperts, 0);
        recent_.assign(n_layers_total * kExperts, 0.f);
        n_swap_ = 1; // verify recent_ bounds & updates alongside use_

        size_t arena_off = 0;
        for (int il = 0; il < (int) n_layers_total; ++il) {
            Layer& L = layers_[(size_t) il];
            L.fixed = true;
            L.moe = true;
            L.gu_type = L.u_type = L.d_type = kTestQ8_0;
            L.gu_bytes = L.u_bytes = L.d_bytes = kMatBytes;
            L.gu_stride = L.u_stride = kMatBytes;
            L.slot_bytes = kSlotBytes;
            L.slot.assign(kExperts, nullptr);

            uint8_t* layer_base = host_exp_.data() + size_t(il) * kExperts * 3 * kMatBytes;
            L.exp_gate = layer_base;
            L.exp_up = layer_base + size_t(kExperts) * kMatBytes;
            L.exp_down = layer_base + size_t(2 * kExperts) * kMatBytes;

            for (int e = 0; e < kExperts; ++e) {
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_gate) + size_t(e) * kMatBytes, il * 53 + e * 3 + 1);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_up) + size_t(e) * kMatBytes, il * 53 + e * 3 + 2);
                fill_q8_matrix(const_cast<uint8_t*>(L.exp_down) + size_t(e) * kMatBytes, il * 53 + e * 3 + 3);
            }
            for (int e = 0; e < 8; ++e) {
                uint8_t* dst = exp_ + arena_off;
                arena_off += kSlotBytes;
                uint8_t* hv = static_cast<uint8_t*>(g::host_view(dst));
                std::memcpy(hv, L.exp_gate + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + kMatBytes, L.exp_up + size_t(e) * kMatBytes, kMatBytes);
                std::memcpy(hv + 2 * kMatBytes, L.exp_down + size_t(e) * kMatBytes, kMatBytes);
                L.slot[(size_t) e] = dst;
                ++cached_;
            }
        }
        draft_rl_ = static_cast<float*>(dmalloc(kExperts * sizeof(float), "draft rl src"));
        seqs_.resize(1);
    }

    // Configure draft router logits to select `n_cold` cold experts (8..8+n_cold-1) and `8 - n_cold` cached (0..).
    void set_draft_misses(int n_cold) {
        float* dst = static_cast<float*>(g::host_view(draft_rl_));
        for (int e = 0; e < kExperts; ++e) dst[e] = -4.0f - 0.05f * float(e);
        const int n_cached = kUsed - n_cold;
        for (int i = 0; i < n_cached; ++i) dst[i] = 5.0f - 0.1f * float(i);
        for (int i = 0; i < n_cold; ++i) dst[8 + i] = 4.5f - 0.1f * float(i);
    }
    void reset_counters() {
        stats_ = {};
        std::fill(use_.begin(), use_.end(), 0);
        std::fill(recent_.begin(), recent_.end(), 0.f);
    }
    void shrink_use_and_recent_to_trunk() {
        use_.assign(size_t(kTrunkLayers) * kExperts, 0);
        recent_.assign(size_t(kTrunkLayers) * kExperts, 0.f);
    }
    void restore_use_and_recent_full() {
        use_.assign(size_t(kTrunkLayers + 1) * kExperts, 0);
        recent_.assign(size_t(kTrunkLayers + 1) * kExperts, 0.f);
    }
    void reset_draft_card() { layers_[kDraftLayer].card = -1; }
    int8_t draft_card_state() const { return layers_[kDraftLayer].card; }
    int64_t use_at(int il, int e) const { return use_[size_t(il) * kExperts + size_t(e)]; }
    float recent_at(int il, int e) const { return recent_[size_t(il) * kExperts + size_t(e)]; }
    bool all_trunk_use_zero() const {
        for (size_t i = 0; i < size_t(kTrunkLayers) * kExperts; ++i)
            if (use_[i] != 0 || recent_[i] != 0.f) return false;
        return true;
    }
    bool bell_state_clean() const {
        return !draft_bell_pending_ && !bell_ && !bell_defer_ &&
               metal_bell_slot_ == -1 && metal_bell_prev_slot_ == -1 && metal_bell_active_slots_ == 0;
    }
    int64_t ahead_pos() const { return ahead_pos_; }
    int32_t ahead_tok() const { return ahead_tok_; }
    std::vector<float> read_logits() const {
        std::vector<float> out(kVocab);
        ck(g::memcpy_sync(out.data(), logits_, out.size() * sizeof(float), g::kDeviceToHost));
        return out;
    }

protected:
    bool bells() const override { return true; }
    bool metal_bell_defer_ok() const override { return true; }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return kEmbd; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

    bool route_card(int, int n, int32_t* ids, float* w) override {
        if (fail_route_card) return false;
        strata::poly::route_rows(rl_, kExperts, kUsed, n, /*gate=*/0, 1.0f, nullptr, nullptr, true, 1.0f, ids, w, st_);
        return true;
    }
    void route(int, const float* logits, int32_t, int* ids, float* w, float*) const override {
        float mx = logits[0];
        for (int e = 1; e < kExperts; ++e) mx = std::max(mx, logits[e]);
        float p[kExperts];
        float sum = 0.f;
        for (int e = 0; e < kExperts; ++e) { p[e] = std::exp(logits[e] - mx); sum += p[e]; }
        for (int e = 0; e < kExperts; ++e) p[e] /= sum;
        int ord[kExperts];
        for (int e = 0; e < kExperts; ++e) ord[e] = e;
        std::sort(ord, ord + kExperts, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        float wsum = 0.f;
        for (int k = 0; k < kUsed; ++k) { ids[k] = ord[k]; w[k] = p[ord[k]]; wsum += w[k]; }
        for (int k = 0; k < kUsed; ++k) w[k] /= wsum;
    }
    void moe_shared(const Layer&, int, int) override {
        strata::poly::copy2(shared_vec_, fo_, kEmbd, nullptr, nullptr, 0, st_);
    }

    // Mirrors Qwen4::draft_step() 1-slot Metal Doorbell ordering & fallback protocol directly on Engine::draft().
    void draft_step(int32_t token, int i) override {
        last_used_bell = false;
        Layer& L = layers_[(size_t) n_layer_];
        float* own = hn_ + kEmbd;
        float* direct_cur = static_cast<float*>(g::host_view(cur_));
        input(token, pos_ + i, direct_cur);
        // Combine token embedding + previous residual (hn_ for i==0, own for i>0) into r_ and xn_.
        strata::poly::copy2(cur_, r_, kEmbd, nullptr, nullptr, 0, st_);
        strata::poly::axpy(i == 0 ? hn_ : own, 0.5f, r_, kEmbd, true, st_);
        strata::poly::copy2(r_, xn_, kEmbd, draft_rl_, rl_, kExperts, st_);
        strata::kernels::native_quantize_q8_1(xn_, xq_, kEmbd, 1, st_);
        strata::poly::copy2(rl_, h_rl_, kExperts, xn_, h_x_, kEmbd, st_);

        const bool draft_bell = !all_cached() && bell_on(1) && card_moe(1) && L.card != 0 &&
                                metal_bell_slots_ >= 1 &&
                                strata::kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                strata::kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                strata::kernels::native_mmvq_ids_supported((int) L.d_type);
        const bool draft_card = (all_cached() && card_moe(1) && L.card != 0 &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.gu_type) &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.u_type) &&
                                 strata::kernels::native_mmvq_ids_supported((int) L.d_type)) || draft_bell;
        if (draft_bell) {
            bell_ = true;
            bell_defer_ = false;
            metal_bell_base_ = strata::poly::metal_bell::begin_pass(static_cast<g::Stream>(st_), 1);
            metal_bell_active_slots_ = 1;
            if (metal_bell_ring_layer(L, n_layer_, 1, 0, /*defer_cur=*/false)) {
                metal_bell_slot_ = 0;
                metal_bell_prev_slot_ = -1;
                draft_bell_pending_ = true;
                bell_counts_ |= true;
                last_used_bell = true;
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                moe_card(L, n_layer_, 1);
                metal_bell_slot_ = -1;
                metal_bell_prev_slot_ = -1;
                if (throw_after_moe_card) throw std::runtime_error("injected draft_step failure before bell_serve");
            } else {
                metal_bell_active_slots_ = 0;
                bell_ = false;
                draft_bell_pending_ = false;
                ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
                moe_shared(L, n_layer_, 1);
                tok_ = nullptr;
                if (moe(L, n_layer_, 1)) moe_add(1);
            }
        } else {
            if (!draft_card) ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
            moe_shared(L, n_layer_, 1);
            tok_ = nullptr;
            if (!(draft_card && moe_card(L, n_layer_, 1))) {
                if (draft_card) ck(g::event_record(static_cast<g::Event>(ev_), static_cast<g::Stream>(st_)));
                if (moe(L, n_layer_, 1)) moe_add(1);
            }
        }
        strata::poly::axpy(fo_, 1.0f, r_, kEmbd, true, st_);
        strata::poly::copy2(r_, own, kEmbd, nullptr, nullptr, 0, st_);
        lin(output_, r_, logits_, 1);
    }

private:
    std::vector<float> tok_table_;
    std::vector<uint8_t> host_exp_;
    float* shared_vec_ = nullptr;
    float* draft_rl_ = nullptr;
};


int main() {
    try {
        g::metal::set_scoped_residency(true);
        {
            MemoryEngine e;
            require(e.capacity() == 4096 * 8 && e.covered() == 4096, "balanced KV is not initially 4096 rows");
            e.fill(23); e.add_sequence(); e.cache_graph();
            auto old_key = e.key, old_ring = e.ring;
            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192 && e.key != old_key, "KV did not relocate to 8192 rows");
            require(e.ring == old_ring, "fixed allocation relocated");
            e.check_prefix(4096 * 8, 23); e.check_graphs_empty(); e.check_other_capacity();
            e.set_position(6000); e.copy_seq(0, 1); e.select(1);
            require(e.capacity() == 8192 * 8, "copied sequence did not grow");
            e.check_prefix(4096 * 8, 23);
            e.select(0); require(e.key != old_key, "sequence rebind restored retired pointer");
        }
        {
            MemoryEngine e; e.fill(31);
            const auto old = e.key; const size_t count = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key != old && e.capacity() == 8192 * 8 && e.covered() == 4096,
                    "failed rebind after sequential migration did not rebind live KV or preserve kv_rows_");
            require(e.allocations() == count, "failed relocation leaked allocations");
            e.check_prefix(4096 * 8, 31);
            e.grow(4097);
            require(e.covered() == 8192, "retry after failed rebind did not advance kv_rows_");
            e.check_prefix(4096 * 8, 31);
        }
        {
            MemoryEngine e; e.fill(29);
            const auto old = e.key; const size_t count = e.allocations();
            const auto allocated = g::metal::testing::allocated_bytes();
            g::metal::testing::fail_allocation_after(1); // first new KV succeeds, the second fails
            bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key != old && e.capacity() == 8192 * 8 && e.covered() == 4096,
                    "mid-loop allocation failure did not keep migrated buffer live or preserve kv_rows_");
            require(e.allocations() == count && g::metal::testing::allocated_bytes() == allocated + (size_t(4096 * 8)),
                    "mid-loop allocation failure leaked a replacement buffer");
            e.check_prefix(4096 * 8, 29);
            e.grow(4097);
            require(e.covered() == 8192, "retry after partial sequential migration did not complete");
            e.check_prefix(4096 * 8, 29);
        }
        {
            MemoryEngine e; e.fill(17); e.freeze_with_cache(); e.host = uint64_t(4) << 30;
            const auto old = e.key; bool failed = false;
            try { e.grow(4097); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == old && e.covered() == 4096, "frozen cache OOM changed old pointers");
            e.check_prefix(4096 * 8, 17);
            require(e.headroom() == 0, "host reserve was not applied");
            e.host = (uint64_t(4) << 30) + 123;
            require(e.headroom() == 123, "host reserve was counted twice");
            e.host.reset(); require(e.headroom() == SIZE_MAX, "unknown memory did not use GPU fallback");
        }
        {
            MemoryEngine e; e.policy_fixture();
            // Sub-512 MiB shrink deficit is absorbed by shrink hysteresis; >= 512 MiB (or target == 0) shrinks immediately.
            e.set_cache_bytes(size_t(1024) << 20);
            e.host = (uint64_t(4) << 30) - (uint64_t(256) << 20);
            require(!e.mind() && e.resizes == 0, "sub-512 MiB deficit should not thrash cache");
            e.host = (uint64_t(4) << 30) - (uint64_t(600) << 20);
            require(e.mind() && e.resizes == 1 && e.resized_to == (size_t(424) << 20),
                    "pressure >= 512 MiB did not immediately shrink by the host reserve deficit");
            e.host = (uint64_t(4) << 30) + (uint64_t(900) << 20);
            require(!e.mind() && !e.mind() && e.resizes == 1,
                    "sub-1024 MiB (512 headroom + 512 margin) growth delta should not thrash cache");
            e.host = (uint64_t(4) << 30) + (uint64_t(1024) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "cache grew on its first high-headroom observation");
            e.host = (uint64_t(4) << 30) + (uint64_t(64) << 10);
            require(!e.mind(), "small headroom changed the cache");
            e.host = (uint64_t(4) << 30) + (uint64_t(1024) << 20) + 1;
            require(!e.mind() && e.resizes == 1, "low headroom did not reset growth hysteresis");
            require(e.mind() && e.resizes == 2, "two high-headroom boundaries did not grow the cache");
            e.freeze_policy(); e.host = 0;
            require(!e.mind() && e.resizes == 2, "memory pressure resized frozen experts");
        }
        {
            // Adaptive <= 24 GiB balanced Metal budget: 1.5 GiB reserve on <= 16 GiB, total_ram/8 on (16, 24] GiB,
            // 48% hard Metal working-set cap on <= 24 GiB, and 100% unchanged 4 GiB / no cap above 24 GiB or unknown.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            MemoryEngine e;
            e.total_ram = 0;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    "unknown RAM did not keep 4 GiB reserve and uncapped working set");
            e.total_ram = 24 * kGiB + 1;
            require(e.host_reserve() == 4 * kGiB && e.small_cap() == SIZE_MAX,
                    ">24 GiB RAM did not keep 4 GiB reserve and uncapped working set");

            // 16 GiB Apple Silicon Mac
            const size_t cap16 = size_t((16 * kGiB / 100) * 48 + ((16 * kGiB % 100) * 48) / 100);
            e.total_ram = 16 * kGiB;
            require(e.host_reserve() == 1536 * kMiB, "16 GiB Mac host reserve is not 1.5 GiB");
            require(e.small_cap() == cap16, "16 GiB Mac working-set cap is not 48% of RAM");

            // Busy 16 GB desktop (~2.6 GiB dense+KV used, ~3.5 GiB available host): gets 2.0 GiB headroom (not 0!)
            const size_t used_dense = size_t(2600) * kMiB;
            e.mock_metal_used = used_dense;
            e.host = 3584 * kMiB;
            require(e.headroom() == 3584 * kMiB - 1536 * kMiB,
                    "16 GiB busy desktop did not apply 1.5 GiB host reserve");

            // Quiet 16 GB desktop (~9 GiB available host): clamped to 48% hard Metal cap (7.68 GiB - 2.6 GiB)
            e.host = 9 * kGiB;
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB quiet desktop was not clamped by 48% Metal working-set cap");

            // Over-cap Metal usage: 0 headroom even with ample host RAM
            e.mock_metal_used = 8 * kGiB;
            e.host = 6 * kGiB;
            require(e.headroom() == 0, "16 GiB over-cap Metal usage did not yield 0 headroom");

            // Host reading unavailable on 16 GiB Mac still enforces the 48% cap
            e.mock_metal_used = used_dense;
            e.host.reset();
            require(e.headroom() == cap16 - used_dense,
                    "16 GiB unknown host memory did not enforce 48% Metal working-set cap");

            // metal_mind_memory() on 16 GiB Mac: host-reserve shrink (with 512 MiB hysteresis), 48%-cap shrink,
            // 2-sample hysteresis for small gaps (< 1 GiB), and 1-sample fast recovery for severe underfill (>= 1 GiB).
            MemoryEngine p16;
            p16.total_ram = 16 * kGiB;
            p16.policy_fixture();
            p16.set_cache_bytes(size_t(1024) * kMiB);
            p16.mock_metal_used = used_dense + size_t(1024) * kMiB;
            p16.host = 1536 * kMiB - 256 * kMiB;
            require(!p16.mind() && p16.resizes == 0, "16 GiB sub-512 MiB dip should not thrash cache");
            p16.host = 1536 * kMiB - 600 * kMiB;
            require(p16.mind() && p16.resizes == 1 && p16.resized_to == (size_t(424) * kMiB),
                    "16 GiB pressure >= 512 MiB did not shrink by 1.5 GiB host-reserve deficit");

            // Exceeding 48% cap by >= 512 MiB shrinks cache immediately even when host memory looks plentiful
            // (while small < 512 MiB overshoot stays quiet to avoid SSD reload ping-pong).
            p16.set_cache_bytes(size_t(5500) * kMiB);
            p16.mock_metal_used = used_dense + size_t(5500) * kMiB;
            p16.host = 6 * kGiB;
            require(!p16.mind() && p16.resizes == 1, "16 GiB small (<512 MiB) cap overshoot should not thrash cache");
            const size_t over_cache = size_t(5900) * kMiB;
            p16.set_cache_bytes(over_cache);
            p16.mock_metal_used = used_dense + over_cache;
            require(p16.mind() && p16.resizes == 2 && p16.resized_to == cap16 - used_dense,
                    "16 GiB metal_mind_memory did not shrink cache to 48% cap");

            // Small fluctuation (< 1 GiB gap, e.g. 850 MiB) on 16 GiB Mac stays inside the 512 MiB grow headroom +
            // 512 MiB growth margin deadband; a >= 1024 MiB gap requires 2 consecutive samples (and resets on dip)
            // and grows leaving >= 512 MiB safety headroom below cap16 - used_dense.
            const size_t small_gap_cache = (cap16 - used_dense) - size_t(850) * kMiB;
            p16.set_cache_bytes(small_gap_cache);
            p16.mock_metal_used = used_dense + small_gap_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && !p16.mind() && p16.resizes == 2,
                    "16 GiB cache grew inside 512 MiB headroom + 512 MiB growth deadband");
            const size_t growable_cache = (cap16 - used_dense) - size_t(1200) * kMiB;
            p16.set_cache_bytes(growable_cache);
            p16.mock_metal_used = used_dense + growable_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2,
                    "16 GiB cache grew on first sample instead of requiring 2-sample confirmation");
            p16.host = 1536 * kMiB + 64 * kMiB; // dip below growth margin resets debounce
            require(!p16.mind() && p16.resizes == 2, "16 GiB low headroom should not resize");
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 2, "16 GiB dip did not reset 2-sample growth debounce");
            require(p16.mind() && p16.resizes == 3 &&
                        p16.resized_to == (cap16 - used_dense) - strata::poly::kMetalGrowHeadroomBytes,
                    "16 GiB cache did not grow cleanly with 512 MiB safety headroom on second consecutive sample");

            // Large under-fill (>= 2 GiB gap) on <= 24 GiB Mac still requires 2 calm samples and grows in damped
            // 1 GiB steps (never bypassing confirmation or slamming full cap in one shot).
            const size_t underfilled_cache = size_t(2700) * kMiB;
            p16.set_cache_bytes(underfilled_cache);
            p16.mock_metal_used = used_dense + underfilled_cache;
            p16.host = 8 * kGiB;
            require(!p16.mind() && p16.resizes == 3,
                    "16 GiB Mac must not bypass 2-sample confirmation on large underfill");
            require(p16.mind() && p16.resizes == 4 &&
                        p16.resized_to == underfilled_cache + strata::poly::kMetalMaxGrowStepBytes,
                    "16 GiB under-fill did not recover in damped 1 GiB step on 2nd healthy sample");
            // Post-refill cushion (256 MiB below cap) stays quiet without thrashing.
            p16.set_cache_bytes((cap16 - used_dense) - size_t(256) * kMiB);
            p16.mock_metal_used = used_dense + ((cap16 - used_dense) - size_t(256) * kMiB);
            require(!p16.mind() && p16.resizes == 4, "post-refill cushion triggered spurious resize");

            // 24 GiB Apple Silicon Mac: host reserve = 24 / 8 = 3 GiB, cap = 48% of 24 GiB (~11.52 GiB)
            const size_t cap24 = size_t((24 * kGiB / 100) * 48 + ((24 * kGiB % 100) * 48) / 100);
            e.total_ram = 24 * kGiB;
            e.mock_metal_used = 3 * kGiB;
            require(e.host_reserve() == 3 * kGiB, "24 GiB Mac host reserve is not 3 GiB");
            require(e.small_cap() == cap24, "24 GiB Mac working-set cap is not 48% of RAM");
            e.host = 5 * kGiB;
            require(e.headroom() == 2 * kGiB, "24 GiB Mac did not apply 3 GiB host reserve");
            e.host = 14 * kGiB;
            require(e.headroom() == cap24 - 3 * kGiB, "24 GiB Mac was not clamped by 48% cap");

            // STRATA_METAL_HOST_RESERVE_MIB override
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            } env_guard("STRATA_METAL_HOST_RESERVE_MIB");
            e.total_ram = 16 * kGiB;
            setenv("STRATA_METAL_HOST_RESERVE_MIB", "2048", 1);
            require(e.host_reserve() == 2 * kGiB, "STRATA_METAL_HOST_RESERVE_MIB override was ignored");
            unsetenv("STRATA_METAL_HOST_RESERVE_MIB");
            require(e.host_reserve() == 1536 * kMiB, "unsetting STRATA_METAL_HOST_RESERVE_MIB did not restore 1.5 GiB");
        }
        {
            // <= 24 GiB balanced Metal small-RAM availability helper (wired <= 55% vs > 55% guard),
            // fill_expert_cache() reduced 128 MiB initial cushion, and metal_mind_memory() consistency.
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            const uint64_t total16 = 16 * kGiB;
            const uint64_t wired55 = (total16 / 100) * 55 + ((total16 % 100) * 55) / 100;

            // Healthy 16 GiB Mac (wired 18% <= 55%): uses reclaimable (free + purgeable + inactive).
            const auto healthy = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 2932 * kMiB, 4062 * kMiB);
            require(healthy && *healthy == 4062 * kMiB,
                    "healthy <= 24 GiB Mac did not count reclaimable inactive pages");

            // Exact 55% boundary still allows reclaimable; 55% + 1 byte triggers strict file-backed fallback.
            const auto at55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55, 4062 * kMiB);
            require(at55 && *at55 == 4062 * kMiB, "wired == 55% wrongly triggered fallback");
            const auto over55 = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, wired55 + 1, 4062 * kMiB);
            require(over55 && *over55 == 1200 * kMiB,
                    "wired > 55% did not fall back strictly to conservative file-backed availability");

            // Overlapping reclaimable pages cannot exceed non_wired (total - wired).
            const auto clamped = MemoryEngine::eval_small_ram_vm(1200 * kMiB, total16, 8 * kGiB, 10 * kGiB);
            require(clamped && *clamped == 8 * kGiB, "reclaimable was not bounded by non_wired");

            // Unknown conservative availability stays unknown (triggers 48% cap fallback).
            const auto unknown = MemoryEngine::eval_small_ram_vm(std::nullopt, total16, 2 * kGiB, 4 * kGiB);
            require(!unknown.has_value(), "unknown file-backed availability did not stay unknown");

            // Consistency between metal_host_headroom() and metal_mind_memory() on 16 GiB Mac:
            // conservative file-backed is below 1.5 GiB reserve (would have given 0 headroom / shrunk cache),
            // while small-RAM reclaimable is healthy (4,062 MiB).
            MemoryEngine s16;
            s16.total_ram = total16;
            s16.mock_metal_used = 2939 * kMiB;
            s16.host = 1200 * kMiB;
            s16.small_host = 4062 * kMiB;
            require(s16.effective_host_avail_bytes() == s16.small_host,
                    "small balanced host policy must count reclaimable memory");
            require(s16.headroom() == 4062 * kMiB - 1536 * kMiB,
                    "16 GiB headroom did not use metal_small_ram_host_avail()");

            MemoryEngine m16;
            m16.total_ram = total16;
            m16.policy_fixture();
            const size_t held = 2000 * kMiB;
            m16.set_cache_bytes(held);
            m16.mock_metal_used = 2939 * kMiB + held;
            m16.host = 300 * kMiB;        // conservative file-backed would demand immediate shrink!
            m16.small_host = 1600 * kMiB; // reclaimable stays above 1,536 MiB reserve
            require(!m16.mind() && m16.resizes == 0,
                    "16 GiB metal_mind_memory() inconsistently shrank cache using conservative host_available()");

            // Small-RAM dip < 512 MiB (336 MiB) stays quiet via shrink hysteresis; >= 512 MiB (636 MiB) shrinks immediately.
            m16.small_host = 1200 * kMiB;
            require(!m16.mind() && m16.resizes == 0,
                    "16 GiB metal_mind_memory() thrashed cache on 336 MiB (<512 MiB) dip");
            m16.small_host = 900 * kMiB;
            require(m16.mind() && m16.resizes == 1 && m16.resized_to == (900 * kMiB + held - 1536 * kMiB),
                    "16 GiB metal_mind_memory() did not shrink under >= 512 MiB small-RAM pressure");

            // > 24 GiB Macs stay 100% unchanged: ignore small_host and use metal_host_available() strictly.
            MemoryEngine big;
            big.total_ram = 32 * kGiB;
            big.host = 5 * kGiB;
            big.small_host = 12 * kGiB;
            require(big.effective_host_avail_bytes() == big.host, "large hosts must use system availability");
            require(big.headroom() == 1 * kGiB, "> 24 GiB Mac wrongly used small-RAM availability");

            // fill_expert_cache() reduced 128 MiB initial cushion on <= 24 GiB vs unchanged 512 MiB on > 24 GiB:
            // with 200 MiB headroom and 384 MiB total experts (above 128 MiB, below 512 MiB, triggering arena < all),
            // 16 GiB caches experts (~72 MiB arena -> 1 expert) while 32 GiB leaves 0.
            MemoryEngine f16;
            f16.total_ram = total16;
            f16.mock_metal_used = 2 * kGiB;
            f16.host = 1000 * kMiB;
            f16.small_host = (1536 + 200) * kMiB; // headroom = 200 MiB
            f16.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f16.cached_experts() == 1,
                    "16 GiB fill_expert_cache() did not apply reduced 128 MiB initial cushion");

            MemoryEngine f32;
            f32.total_ram = 32 * kGiB;
            f32.host = (4096 + 200) * kMiB; // headroom = 200 MiB (< 512 MiB >24 GiB cushion)
            f32.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20);
            require(f32.cached_experts() == 0,
                    "> 24 GiB fill_expert_cache() did not preserve 512 MiB initial cushion");

            // Fix 1: fill_expert_cache() must NOT double-count already-allocated scratch_ / state_ and must
            // reserve kSwapPins (2) swap buffers instead of 64 * slot_max_. With 300 MiB headroom, 400 MiB
            // already-allocated scratch_, 60 MiB already-allocated state_ (h_state_ already allocated), and
            // default swaps (-1 -> 64), the old double-count subtracted > 1,000 MiB and cached 0 experts;
            // fixed code reserves only 2 * 48 MiB + 128 MiB = 224 MiB -> fits 1 expert (48 MiB).
            MemoryEngine f_nodbl;
            f_nodbl.total_ram = total16;
            f_nodbl.mock_metal_used = 2 * kGiB;
            f_nodbl.host = 1000 * kMiB;
            f_nodbl.small_host = (1536 + 300) * kMiB; // headroom = 300 MiB
            f_nodbl.small_cache_fill_fixture(/*n_exp=*/8, /*mat_bytes=*/size_t(16) << 20,
                                             /*fake_scratch_floats=*/size_t(100) << 20, // 400 MiB already allocated
                                             /*fake_state_floats=*/size_t(15) << 20,    // 60 MiB already allocated
                                             /*alloc_h_state=*/true, /*swaps=*/-1);
            require(f_nodbl.cached_experts() == 1,
                    "fill_expert_cache() double-counted scratch_/state_ or over-reserved 64 swap pins");

            // Fix 1b: default stage_mib caps at 128 MiB on <= 24 GiB balanced Metal, honors explicit --stage-mib,
            // and leaves > 24 GiB and legacy Metal unchanged (2048 MiB).
            {
                MemoryEngine s16_d(true), s24_d(true), s32_d(true), s16_leg(false);
                s16_d.total_ram = 16 * kGiB;
                s24_d.total_ram = 24 * kGiB;
                s32_d.total_ram = 32 * kGiB;
                s16_leg.total_ram = 16 * kGiB;
                require(s16_d.test_default_stage_mib(false) == 128,
                        "16 GiB balanced Metal default stage_mib should be 128");
                require(s24_d.test_default_stage_mib(false) == 128,
                        "24 GiB balanced Metal default stage_mib should be 128");
                require(s32_d.test_default_stage_mib(false) == 2048,
                        "> 24 GiB balanced Metal default stage_mib must stay 2048");
                require(s16_leg.test_default_stage_mib(false) == 2048,
                        "legacy Metal default stage_mib must stay 2048");
                s16_d.set_stage_mib(64);
                require(s16_d.test_default_stage_mib(false) == 64,
                        "explicit --stage-mib 64 must override balanced Metal default");
                s16_d.set_stage_mib(256);
                require(s16_d.test_default_stage_mib(false) == 256,
                        "explicit --stage-mib 256 must override balanced Metal default");
            }

            // Fix 2: <= 24 GiB cap accounts for strata-poly's non-Metal host buffers (pool_ + PLE cache + cold_lut)
            // and bounds auto ram_experts_mib so total process footprint stays <= 48% RAM.
            {
                const size_t cap16 = size_t((16 * kGiB / 100) * 48 + ((16 * kGiB % 100) * 48) / 100);
                MemoryEngine h16;
                h16.total_ram = 16 * kGiB;
                h16.mock_metal_used = 2200 * kMiB;
                h16.set_pool_bytes(128 * kMiB);
                h16.mock_host_extra = 76 * kMiB; // Qwen4 PleReader row cache
                h16.host = 9 * kGiB;
                h16.small_host = 9 * kGiB;
                require(h16.host_footprint() == 204 * kMiB, "metal_host_footprint_bytes mismatch");
                require(h16.headroom() == cap16 - (2200 + 204) * kMiB,
                        "16 GiB headroom did not deduct pool_ + PLE host footprint from 48% cap");

                h16.set_cold_lut(10 * kGiB, 256 * kMiB, true);
                require(h16.host_footprint() == (204 + 256) * kMiB &&
                            h16.headroom() == cap16 - (2200 + 204 + 256) * kMiB,
                        "mapped LUT should charge only its preferred pages against the Metal cap");
                h16.set_cold_lut(10 * kGiB, 0, true);
                require(h16.host_footprint() == 204 * kMiB, "mapped LUT with no preferred pages charged host RAM");
                h16.set_cold_lut(256 * kMiB, 256 * kMiB + strata::poly::kColdLutAlignBytes, false);
                require(h16.host_footprint() == (204 + 256) * kMiB, "heap LUT should charge its packed bytes");
                h16.set_cold_lut(SIZE_MAX, SIZE_MAX, false);
                require(h16.host_footprint() == SIZE_MAX, "Metal host footprint overflowed");
                h16.set_cold_lut(0, 0, false);

                // metal_mind_memory() shrinks cache when Metal + host footprint exceeds 48% cap by >= 512 MiB.
                h16.policy_fixture();
                h16.set_cache_bytes(5600 * kMiB);
                h16.mock_metal_used = 2200 * kMiB + 5600 * kMiB; // 140 MiB overshoot (<512 MiB deadband)
                require(!h16.mind() && h16.resizes == 0, "140 MiB cap overshoot should be absorbed by shrink hysteresis");
                const size_t big_cache = 6000 * kMiB;
                h16.set_cache_bytes(big_cache);
                h16.mock_metal_used = 2200 * kMiB + big_cache; // 540 MiB overshoot (>= 512 MiB)
                require(h16.mind() && h16.resizes == 1 && h16.resized_to == cap16 - (2200 + 204) * kMiB,
                        "16 GiB metal_mind_memory() did not shrink to keep Metal + host footprint <= 48% cap");

                // Auto ram_experts_mib bounds on <= 16 GiB, 24 GiB, and > 24 GiB.
                require(h16.auto_ram_mib(0) == 512, "16 GiB default auto ram_experts_mib should be 512 MiB");
                h16.set_pool_uncached(true);
                require(h16.auto_ram_mib(0) == 256, "16 GiB uncached auto ram_experts_mib should be 256 MiB");
                h16.set_pool_uncached(false);

                h16.total_ram = 24 * kGiB;
                require(h16.auto_ram_mib(0) == 512 && h16.auto_ram_mib(4 * kGiB) == 1024,
                        "24 GiB auto ram_experts_mib should clamp to [512, 1024] MiB");
                h16.set_pool_uncached(true);
                require(h16.auto_ram_mib(4 * kGiB) == 512,
                        "24 GiB uncached auto ram_experts_mib should cap at 512 MiB");
                h16.set_pool_uncached(false);

                h16.total_ram = 32 * kGiB;
                require(h16.auto_ram_mib(0) == 1024 && h16.auto_ram_mib(4 * kGiB) == 4096,
                        "> 24 GiB auto ram_experts_mib must remain unchanged");

                // Mixed-quant multi-size-class pool_bytes_ must stay bounded near `want` (~128 MiB for
                // ram_experts_mib=512) instead of multiplying 64 slots * 12 classes (~890 MiB), while
                // keeping >= 1 slot per class so dynamic VRAM shrinks never leave a class with 0 pool slots.
                {
                    const size_t want_128 = 128 * kMiB;
                    const std::vector<size_t> cls12 = {
                        970 * 1024,  1024 * 1024, 1080 * 1024, 1120 * 1024, 1160 * 1024, 1200 * 1024,
                        1240 * 1024, 1280 * 1024, 1340 * 1024, 1400 * 1024, 1460 * 1024, 1520 * 1024,
                    };
                    const std::vector<size_t> out12 = {0, 0, 2, 10, 400, 500, 600, 700, 800, 900, 1000, 1100};
                    auto [slots12, bytes12] = h16.test_plan_pool_sizes(want_128, cls12, out12);
                    require(bytes12 > 0 && bytes12 <= want_128,
                            "12-class mixed-quant pool_bytes_ must stay <= 128 MiB (no 64*12=890 MiB overshoot)");
                    require(bytes12 >= 100 * kMiB && slots12 >= 60,
                            "12-class mixed-quant pool should still utilize its ~128 MiB budget");
                    for (size_t c = 0; c < cls12.size(); ++c) {
                        const auto& z = h16.test_pool_sizes()[c];
                        require(z.n >= 4 && z.prot_max <= z.n,
                                "each mixed-quant class must keep >= 4 shrink-safe slots with valid prot_max");
                    }
                    require(h16.test_pool_sizes()[0].n == 5 && h16.test_pool_sizes()[1].n == 5,
                            "0-outside classes in 12-class model should receive only the shrink-safe floor");

                    auto [slots1_tiny, bytes1_tiny] = h16.test_plan_pool_sizes(16 * kMiB, {1160 * 1024}, {500});
                    require(slots1_tiny == 64 && bytes1_tiny == 64 * 1160 * 1024,
                            "single-class pool must keep exact legacy 64-slot floor");
                    auto [slots1_128, bytes1_128] = h16.test_plan_pool_sizes(want_128, {1160 * 1024}, {500});
                    require(slots1_128 == want_128 / (1160 * 1024) && bytes1_128 <= want_128,
                            "single-class pool with 128 MiB want must match want / slot_bytes");

                    std::vector<size_t> cls32(32, 1500 * 1024);
                    std::vector<size_t> out32(32, 200);
                    auto [slots32, bytes32] = h16.test_plan_pool_sizes(want_128, cls32, out32);
                    require(bytes32 <= want_128 && slots32 >= 32,
                            "32-class mixed-quant pool must step down floor to stay <= 128 MiB");
                    for (const auto& z : h16.test_pool_sizes())
                        require(z.n >= 1 && z.prot_max <= z.n, "every class must retain >= 1 slot for shrink safety");
                }
            }

            // Fix 4: 17..31 token prompt routing on Metal avoids the pure-CPU Engine::moe() cliff by entering
            // batched() / moe_rows() for prefill while keeping 1..16 on GPU doorbell and decode/step/window/block at 32.
            {
                MemoryEngine b;
                b.set_batched_fixture(/*enable_mmq=*/true, /*in_step=*/false, /*windowed=*/false, /*block_pass=*/false);
                require(b.test_moe_stage_min_rows() == strata::poly::kMetalBellMaxRows + 1,
                        "Metal prefill moe_stage_min_rows() must be kMetalBellMaxRows + 1 (17)");
                require(!b.test_batched(1) && !b.test_batched(8) && !b.test_batched(16),
                        "1..16 tokens must stay on Metal doorbell / decode path");
                require(b.test_batched(17) && b.test_batched(26) && b.test_batched(31) && b.test_batched(32),
                        "17..32 prompt tokens must route to batched moe_rows() on Metal");

                // in_step_, windowed_, block_pass_, and all_cached() must stay at kStageRows (32).
                b.set_batched_fixture(true, /*in_step=*/true, false, false);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26) && b.test_batched(32),
                        "in_step_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, /*windowed=*/true, false);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26),
                        "windowed_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, false, /*block_pass=*/true);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26),
                        "block_pass_ must keep kStageRows (32) threshold");
                b.set_batched_fixture(true, false, false, false, /*all_cached=*/true);
                require(b.test_moe_stage_min_rows() == strata::poly::kStageRows && !b.test_batched(26) && b.test_batched(32),
                        "all_cached() must keep kStageRows (32) threshold");
                b.set_batched_fixture(/*enable_mmq=*/false, false, false, false);
                require(!b.test_batched(26) && !b.test_batched(32),
                        "disabled mmq_ must keep batched() false");
            }

            // Fix 1C: Engine::trim() skips redundant drop_pages() for unchanged resident slots, honors invalidation
            // and eviction/re-upload to the same address, and bypasses the latch while mapper_ is still running.
            {
                MemoryEngine t;
                uint8_t dummy_slots[4]{};
                t.set_trim_fixture(4, {&dummy_slots[0], &dummy_slots[1], &dummy_slots[2], nullptr});

                // 1st trim() with mapper_done_=true drops the 3 resident slots and latches their pointers
                t.trim();
                require(t.test_trim_drop_calls() == 3, "1st trim() must drop all 3 resident slots once");
                require(t.test_trim_dropped_slot().size() == 4 &&
                        t.test_trim_dropped_slot()[0] == &dummy_slots[0] &&
                        t.test_trim_dropped_slot()[1] == &dummy_slots[1] &&
                        t.test_trim_dropped_slot()[2] == &dummy_slots[2] &&
                        t.test_trim_dropped_slot()[3] == nullptr,
                        "1st trim() must record dropped pointers for resident slots and nullptr for cold slots");

                // 2nd trim() with unchanged slots makes 0 drop_pages() calls
                t.trim();
                require(t.test_trim_drop_calls() == 3, "2nd trim() with unchanged slots must skip drop_pages()");

                // Explicit invalidation forces re-drop on the invalidated slot only
                t.test_invalidate_trim_dropped(0, 1);
                require(t.test_trim_dropped_slot()[1] == nullptr, "invalidate_trim_dropped must clear slot 1");
                t.trim();
                require(t.test_trim_drop_calls() == 4 && t.test_trim_dropped_slot()[1] == &dummy_slots[1],
                        "trim() after invalidation must re-drop only the invalidated slot");

                // Eviction (slot -> nullptr) clears latch during trim(), so re-upload to the SAME address re-drops
                t.set_trim_slot(2, nullptr);
                t.trim();
                require(t.test_trim_drop_calls() == 4 && t.test_trim_dropped_slot()[2] == nullptr,
                        "trim() must clear trim_dropped_slot_ for evicted slot");
                t.set_trim_slot(2, &dummy_slots[2]);
                t.trim();
                require(t.test_trim_drop_calls() == 5 && t.test_trim_dropped_slot()[2] == &dummy_slots[2],
                        "trim() must re-drop an expert re-uploaded into the same slot address");

                // While mapper_ is active (mapper_done_=false), trim() must NOT skip or latch trim_dropped_slot_
                t.set_mapper_done(false);
                t.trim();
                require(t.test_trim_drop_calls() == 8 &&
                        t.test_trim_dropped_slot()[0] == nullptr &&
                        t.test_trim_dropped_slot()[1] == nullptr &&
                        t.test_trim_dropped_slot()[2] == nullptr,
                        "trim() while mapper_done_=false must drop all resident slots and clear their latch");
                t.trim();
                require(t.test_trim_drop_calls() == 11,
                        "repeated trim() while mapper_done_=false must keep dropping until mapper_ finishes");

                // Once mapper_ completes, next trim() drops once & latches, and the following trim() skips all
                t.set_mapper_done(true);
                t.trim();
                require(t.test_trim_drop_calls() == 14 &&
                        t.test_trim_dropped_slot()[0] == &dummy_slots[0] &&
                        t.test_trim_dropped_slot()[1] == &dummy_slots[1] &&
                        t.test_trim_dropped_slot()[2] == &dummy_slots[2],
                        "1st trim() after mapper_ finishes must drop and latch all resident slots");
                t.trim();
                require(t.test_trim_drop_calls() == 14,
                        "2nd trim() after mapper_ finishes must skip all latched slots");
            }
        }
        {
            MemoryEngine legacy(false), whole(true, true);
            require(legacy.capacity() == 12288 * 8 && whole.capacity() == 12288 * 8, "legacy/whole KV changed");
            require(legacy.release_kv() == 0 && whole.release_kv() == 0,
                    "release_kv() must be a no-op on non-balanced/whole KV");
            const auto before = g::metal::testing::allocated_bytes();
            legacy.legacy_cache_fixture(); legacy.resize_cache(-1); legacy.check_graphs_empty();
            require(g::metal::testing::allocated_bytes() == before, "legacy cache resize retained the retired arena");
        }
        {
            // Engine::release_kv() on Metal balanced: precondition, shrink/free accounting, graph invalidation, rollback.
            MemoryEngine e;
            const size_t min_cap = e.capacity();
            const size_t base_allocs = e.allocations();
            const size_t base_bytes = g::metal::testing::allocated_bytes();
            require(e.release_kv() == 0, "release_kv() at minimum capacity must return 0");

            e.grow(4097);
            require(e.capacity() == 8192 * 8 && e.covered() == 8192, "expected balanced KV growth before release_kv()");
            // key = kv_alloc(8, 1) grew +4096*8, value = kv_alloc(4, 2) grew +(4096/2)*4
            const size_t expected_freed = (8192 - 4096) * 8 + ((8192 - 4096) / 2) * 4;
            const size_t grown_bytes = g::metal::testing::allocated_bytes();
            require(grown_bytes == base_bytes + expected_freed, "unexpected grown byte accounting");

            e.set_position(123);
            bool rejected = false;
            try { (void) e.release_kv(); } catch (const std::logic_error&) { rejected = true; }
            require(rejected, "release_kv() must reject a non-reset sequence (pos_ != 0)");

            e.reset();
            e.cache_graph();
            const size_t freed = e.release_kv();
            require(freed == expected_freed, "release_kv() did not report exact freed Metal balanced bytes");
            require(e.capacity() == min_cap && e.covered() == 4096, "release_kv() did not shrink back to min_rows");
            require(e.allocations() == base_allocs && g::metal::testing::allocated_bytes() == base_bytes,
                    "release_kv() leaked allocations or bytes");
            e.check_graphs_empty();
            require(e.release_kv() == 0, "second release_kv() must return 0");

            // Rollback on rebind failure and allocation failure during release_kv() shrink.
            e.grow(4097);
            const auto grown_key = e.key;
            const size_t grown_allocs = e.allocations();
            e.fail_rebind = true;
            bool failed = false;
            try { (void) e.release_kv(); } catch (const std::runtime_error&) { failed = true; }
            require(failed && e.key == grown_key && e.capacity() == 8192 * 8 && e.covered() == 8192,
                    "failed release_kv() rebind mutated live KV");
            require(e.allocations() == grown_allocs && g::metal::testing::allocated_bytes() == grown_bytes,
                    "failed release_kv() rebind leaked buffers");

            g::metal::testing::fail_allocation_after(1);
            failed = false;
            try { (void) e.release_kv(); } catch (const std::runtime_error&) { failed = true; }
            g::metal::testing::fail_allocation_after(-1);
            require(failed && e.key == grown_key && e.capacity() == 8192 * 8 && e.covered() == 8192,
                    "failed release_kv() allocation mutated live KV");
            require(e.allocations() == grown_allocs && g::metal::testing::allocated_bytes() == grown_bytes,
                    "failed release_kv() allocation leaked buffers");
        }
        {
            // GPU --cache-bias contract: card_cache_bias() capability reporting & picks_like_alone() gating.
            strata::poly::Qwen4 q4;
            strata::poly::Qwen35 q35;
            strata::poly::Inkling2 ink;
            require(static_cast<const strata::poly::Engine&>(q4).card_cache_bias(),
                    "Qwen4 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(q35).card_cache_bias(),
                    "Qwen35 must report card_cache_bias() == true");
            require(static_cast<const strata::poly::Engine&>(ink).card_cache_bias(),
                    "Inkling2 must report card_cache_bias() == true");

            MemoryEngine e;
            e.picks_fixture();
            require(!static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "base Engine / MemoryEngine must default card_cache_bias() == false");
            e.set_cache_bias(0.0f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main bell_on(1) and picks_like_alone() stay false");
            e.set_cache_bias(0.5f);
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "picks_like_alone() must stay false with cache_bias > 0 when card_cache_bias() is false");
            e.supports_card_cache_bias = true;
            require(static_cast<const strata::poly::Engine&>(e).card_cache_bias(),
                    "overridden card_cache_bias() must report true");
            require(!e.test_bell_on(1) && !e.test_picks_like_alone(),
                    "on Metal origin/main picks_like_alone() remains gated by bell_on(1)");
        }
        {
            // End-to-end Qwen4-style slots_moved() + route_card() gate=4 parity, non-allocation at cache_bias == 0,
            // prompt-batch & all_cached() fallbacks, and in-place pointer stability across dynamic expert swaps.
            auto route_close = [](const std::vector<int32_t>& a_id, const std::vector<float>& a_w,
                                  const std::vector<int32_t>& b_id, const std::vector<float>& b_w) {
                if (a_id != b_id || a_w.size() != b_w.size()) return false;
                for (size_t i = 0; i < a_w.size(); ++i)
                    if (!std::isfinite(a_w[i]) || std::abs(a_w[i] - b_w[i]) > 3e-5f * (1.0f + std::abs(b_w[i])))
                        return false;
                return true;
            };

            CacheBiasRouteEngine eng;
            std::vector<float> logits(size_t(CacheBiasRouteEngine::kMaxRows) * CacheBiasRouteEngine::kExperts);
            for (int r = 0; r < CacheBiasRouteEngine::kMaxRows; ++r) {
                for (int e = 0; e < CacheBiasRouteEngine::kExperts; ++e) {
                    // Highest raw scores sit on experts 12..15 (uncached initially), while cached experts 0..3 / 4..7
                    // sit 1.5 below them so cache_bias = 2.5f deterministically shifts picks without affecting weights.
                    logits[size_t(r) * CacheBiasRouteEngine::kExperts + size_t(e)] =
                        0.15f * float(e) + 0.05f * std::sin(float(r * 13 + e * 5));
                }
            }
            eng.upload_logits(logits);

            // 1. cache_bias == 0.0f: slots_moved() must never allocate cache_b_, and route_card() stays unbiased.
            eng.set_cache_bias(0.0f);
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == nullptr, "cache_bias == 0.0f unexpectedly allocated cache_b_");
            std::vector<int32_t> g_ids, c_ids, unbiased_ids0;
            std::vector<float> g_w, c_w, unbiased_w0;
            eng.run_gpu_route(0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, false, unbiased_ids0, unbiased_w0);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "cache_bias == 0.0f route_card() diverged from unbiased CPU route()");

            // 2. cache_bias = 2.5f with partial cache: allocates cache_b_, shifts picks to cached experts,
            //    and matches Engine::route_cached() across layers and batch sizes < kStageRows.
            eng.set_cache_bias(2.5f);
            eng.notify_slots_moved();
            const float* cb_ptr = eng.cache_bias_ptr();
            require(cb_ptr != nullptr, "slots_moved() did not allocate cache_b_ for cache_bias > 0");
            std::vector<int32_t> biased_ids0;
            std::vector<float> biased_w0;
            for (int il = 0; il < CacheBiasRouteEngine::kLayers; ++il) {
                for (int n : {1, 2}) {
                    eng.run_gpu_route(il, n, g_ids, g_w);
                    eng.run_cpu_route(il, logits, n, true, c_ids, c_w);
                    require(route_close(g_ids, g_w, c_ids, c_w),
                            "cache_bias > 0 route_card() diverged from Engine::route_cached()");
                    if (il == 0 && n == 2) {
                        biased_ids0 = g_ids;
                        biased_w0 = g_w;
                        require(biased_ids0 != unbiased_ids0,
                                "cache_bias = 2.5f did not alter expert picks relative to unbiased baseline");
                    }
                }
            }

            // 3. Prompt batch (n == kStageRows) and all_cached() must both fall back to unbiased gate == 0.
            eng.run_gpu_route(0, strata::poly::kStageRows, g_ids, g_w);
            eng.run_cpu_route(0, logits, strata::poly::kStageRows, false, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "n >= kStageRows prompt batch did not fall back to unbiased route()");

            eng.set_cached_ranges({{0, CacheBiasRouteEngine::kExperts}, {0, CacheBiasRouteEngine::kExperts}});
            eng.run_gpu_route(0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, unbiased_ids0, unbiased_w0),
                    "all_cached() did not fall back to unbiased route()");
            eng.set_cached_ranges({{0, 4}, {4, 8}});

            // 4. Capture a Metal graph using route_card(), then dynamically swap cached experts and call slots_moved().
            //    cache_b_ must keep the exact same GPU pointer (updated in place) so replaying the recorded graph
            //    picks the new post-swap cached experts and matches post-swap Engine::route_cached()!
            g::GraphExec exec0 = eng.capture_gpu_route(0, 2);
            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            require(route_close(g_ids, g_w, biased_ids0, biased_w0),
                    "pre-swap recorded route_card() graph mismatch");

            eng.set_cached_ranges({{8, 12}, {0, 4}});
            eng.notify_slots_moved();
            require(eng.cache_bias_ptr() == cb_ptr,
                    "slots_moved() reallocated cache_b_ instead of updating in place");

            eng.replay_gpu_route(exec0, 2, g_ids, g_w);
            eng.run_cpu_route(0, logits, 2, true, c_ids, c_w);
            require(g_ids != biased_ids0, "dynamic expert swap did not change cache-biased routing picks");
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap recorded route_card() graph diverged from Engine::route_cached()");

            eng.run_gpu_route(1, 2, g_ids, g_w);
            eng.run_cpu_route(1, logits, 2, true, c_ids, c_w);
            require(route_close(g_ids, g_w, c_ids, c_w),
                    "post-swap layer 1 route_card() diverged from Engine::route_cached()");
            ck(g::graph_exec_destroy(exec0));
        }
        {
            // Verify frequency-aware gradual Engine::shrink_host_ram(target_bytes) and Metal direct zero-blit stage().
            HostShrinkEngine eng;
            constexpr size_t kE = HostShrinkEngine::kExpBytes;
            constexpr size_t kM = HostShrinkEngine::kMatBytes;

            // target == 0 must be a no-op.
            require(eng.shrink_host_ram(0) == 0 && eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "shrink_host_ram(0) unexpectedly dropped pages or mutated state");

            // Partial shrink (> 1 expert) drops ONLY the 2 coldest experts (e=2 then e=1), leaving hottest untouched.
            const size_t f1 = eng.shrink_host_ram(kE + 1);
            require(f1 == 2 * kE, "first partial shrink_host_ram did not free exactly 2 coldest experts");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "first partial shrink_host_ram dropped wrong expert set");
            require(!eng.pages_dropped_latched(),
                    "partial shrink_host_ram prematurely latched host_pages_dropped_");

            // Second partial shrink drops the next coldest (e=3) without re-dropping e=2 or e=1.
            const size_t f2 = eng.shrink_host_ram(kE);
            require(f2 == kE, "second partial shrink_host_ram freed wrong byte count");
            require(eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(0) == 0 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "second partial shrink_host_ram did not advance to next coldest expert");
            require(!eng.pages_dropped_latched(),
                    "second partial shrink_host_ram latched before hottest expert was dropped");

            // Third partial shrink drops the last droppable expert (e=0) and latches host_pages_dropped_.
            const size_t f3 = eng.shrink_host_ram(kE);
            require(f3 == kE && eng.dropped_at(0) == 1 && eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0 &&
                        eng.pages_dropped_latched(),
                    "final partial shrink_host_ram did not drop last droppable expert and latch");
            require(eng.shrink_host_ram(kE) == 0,
                    "latched mild shrink_host_ram unexpectedly dropped pages again");

            // Emergency SIZE_MAX shrink bypasses the latch and re-drops all 4 eligible experts
            // (covering OS mmap readahead / re-faulted pages), while still respecting L.slot[4] and
            // locked_[5]. All 4 were already dropped above, so the re-drop counts no new bytes.
            const size_t f_emerg = eng.shrink_host_ram(SIZE_MAX);
            require(f_emerg == 0 && eng.pages_dropped_latched() &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "emergency shrink_host_ram(SIZE_MAX) recounted already-dropped experts");

            // clear_host_dropped(il, e) after host_pages_dropped_ == true resets the latch so a subsequent mild
            // shrink can drop the re-faulted expert again.
            eng.mark_reused(0, 1);
            require(!eng.pages_dropped_latched() && eng.dropped_at(1) == 0,
                    "clear_host_dropped() did not reset host_pages_dropped_ and host_dropped_[1]");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(1) == 1 && eng.pages_dropped_latched(),
                    "mild shrink_host_ram after clear_host_dropped() did not drop re-faulted expert and re-latch");

            // Metal direct zero-blit Engine::stage() writes directly to host_view(stage_) with no h_stage_ bounce
            // buffers, zeroes kTail, and clears host_dropped_ for staged experts.
            const int32_t stage_ids[2] = {2, 0};
            eng.run_stage(stage_ids, 2);
            require(!eng.has_stage_pins(), "Metal direct stage() unexpectedly allocated h_stage_ bounce buffers");
            require(eng.dropped_at(2) == 0 && eng.dropped_at(0) == 0 && !eng.pages_dropped_latched(),
                    "stage() did not clear host_dropped_ and unlatch for re-staged experts");
            const uint8_t* sb = eng.stage_host_bytes();
            const size_t step = eng.layer_gu_step();
            const size_t down_at = strata::poly::pad(2 * step);
            auto all_eq = [](const uint8_t* p, size_t n, uint8_t v) {
                for (size_t i = 0; i < n; ++i)
                    if (p[i] != v) return false;
                return true;
            };
            require(all_eq(sb + 0 * step, kM, 0x10 + 2) &&
                        all_eq(sb + 0 * step + kM, kM, 0x30 + 2) &&
                        all_eq(sb + 1 * step, kM, 0x10 + 0) &&
                        all_eq(sb + 1 * step + kM, kM, 0x30 + 0) &&
                        all_eq(sb + down_at + 0 * kM, kM, 0x50 + 2) &&
                        all_eq(sb + down_at + 1 * kM, kM, 0x50 + 0) &&
                        all_eq(sb + down_at + 2 * kM, strata::poly::kTail, 0),
                    "Metal direct stage() output bytes or zeroed kTail mismatch");

            // note_host_ram_ok() clears host_dropped_ and resets latch; full SIZE_MAX drops all 4 droppable experts
            // while respecting VRAM-cached L.slot[4] and locked_[5], and mild shrink afterwards returns 0.
            eng.note_host_ram_ok();
            require(eng.host_dropped_empty() && !eng.pages_dropped_latched(),
                    "note_host_ram_ok() did not clear host_dropped_ and host_pages_dropped_");
            const size_t f_all = eng.shrink_host_ram(SIZE_MAX);
            require(f_all == 4 * kE && eng.pages_dropped_latched(),
                    "shrink_host_ram(SIZE_MAX) did not drop all 4 droppable experts while respecting slot/locked");
            require(eng.shrink_host_ram(kE) == 0,
                    "mild shrink_host_ram after SIZE_MAX did not respect host_pages_dropped_ latch");

            // Also verify kept_ branch (without pool_) orders coldest-first without re-dropping on mild shrink,
            // while emergency SIZE_MAX re-drops all 4 eligible experts but only counts the 2 not yet dropped.
            eng.note_host_ram_ok();
            eng.set_kept_all();
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 0 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not drop coldest expert first");
            require(eng.shrink_host_ram(kE) == kE && eng.dropped_at(2) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(3) == 0 && eng.dropped_at(0) == 0,
                    "kept_ gradual shrink did not advance to second coldest expert");
            require(eng.shrink_host_ram(SIZE_MAX) == 2 * kE &&
                        eng.dropped_at(0) == 1 && eng.dropped_at(1) == 1 &&
                        eng.dropped_at(2) == 1 && eng.dropped_at(3) == 1 &&
                        eng.dropped_at(4) == 0 && eng.dropped_at(5) == 0,
                    "kept_ emergency shrink_host_ram(SIZE_MAX) did not drop all 4 eligible experts");
            eng.clear_kept();
        }
        // Fatal GPU error classification (`is_fatal_gpu_error_text` / `is_fatal_gpu_error_message` + `ck`) and `kv_fmt_name`.
        {
            using strata::poly::FatalGpuError;
            using strata::poly::KvFmt;
            using strata::poly::is_fatal_gpu_error_message;
            using strata::poly::is_fatal_gpu_error_text;
            using strata::poly::kv_fmt_name;

            require(!is_fatal_gpu_error_text(nullptr), "null text classified as fatal");
            require(!is_fatal_gpu_error_text(""), "empty text classified as fatal");
            require(!is_fatal_gpu_error_message(nullptr), "null message classified as fatal");
            require(!is_fatal_gpu_error_message(""), "empty message classified as fatal");
            for (const char* benign : {"no error", "out of memory", "invalid argument", "device not ready",
                                       "operation not supported on Metal", "prompt exceeds context", "uncorrectable"}) {
                require(!is_fatal_gpu_error_text(benign), "recoverable error misclassified as fatal text");
                require(!is_fatal_gpu_error_message(benign), "recoverable error misclassified as fatal message");
            }
            for (const char* host_err : {"cannot open /tmp/device lost/m.gguf",
                                         "CANNOT OPEN /tmp/device lost/m.gguf",
                                         "cannot write /tmp/uncorrectable ecc/profile.txt",
                                         "bad shm picture segment: device lost",
                                         "the prompt mentions device lost",
                                         "prompt mentions command buffer failed",
                                         "expected: GEN <max_new> (device lost)",
                                         "unsupported model: /tmp/device lost/model.gguf"}) {
                require(!is_fatal_gpu_error_message(host_err), "host/file/request error misclassified as fatal GPU");
            }
            for (const char* fatal : {"command buffer failed", "COMMAND BUFFER FAILED",
                                      "SYCL kernel or command failed", "eval: sycl kernel or command failed",
                                      "eval: an illegal memory access was encountered",
                                      "cudaStreamSynchronize: Illegal Address", "unspecified launch failure",
                                      "launch failure", "hardware exception", "illegal instruction",
                                      "misaligned address", "eval: uncorrectable ECC error encountered",
                                      "launch timed out", "device-side assert triggered",
                                      "device lost", "context is destroyed"}) {
                require(is_fatal_gpu_error_text(fatal), "fatal GPU error phrase not detected in text");
                require(is_fatal_gpu_error_message(fatal), "fatal GPU error phrase not detected in message");
            }

            // ck(cudaSuccess) does not throw
            strata::poly::ck(cudaSuccess, "noop");

            // ck(kErrorLaunchFailure) throws FatalGpuError ("command buffer failed")
            bool threw_fatal = false;
            try {
                strata::poly::ck(g::kErrorLaunchFailure, "eval");
            } catch (const FatalGpuError& e) {
                threw_fatal = std::string(e.what()) == "eval: command buffer failed";
            }
            require(threw_fatal, "ck(kErrorLaunchFailure) did not throw FatalGpuError with expected message");

            // ck(kErrorMemoryAllocation) and ck(kErrorInvalidValue) throw plain std::runtime_error, NOT FatalGpuError
            for (const auto& tc : std::vector<std::pair<g::Error, const char*>>{
                     {g::kErrorMemoryAllocation, "alloc: out of memory"},
                     {g::kErrorInvalidValue, "alloc: invalid argument"}}) {
                bool threw_plain = false;
                try {
                    strata::poly::ck(tc.first, "alloc");
                } catch (const FatalGpuError&) {
                    require(false, "recoverable error unexpectedly threw FatalGpuError");
                } catch (const std::runtime_error& e) {
                    threw_plain = std::string(e.what()) == tc.second;
                }
                require(threw_plain, "recoverable error did not throw plain std::runtime_error with expected message");
            }

            // kv_fmt_name maps every KvFmt enum value accurately
            require(std::string(kv_fmt_name(KvFmt::kFp16)) == "fp16", "kv_fmt_name(kFp16)");
            require(std::string(kv_fmt_name(KvFmt::kQ8_0)) == "q8_0", "kv_fmt_name(kQ8_0)");
            require(std::string(kv_fmt_name(KvFmt::kQ4_0)) == "q4_0", "kv_fmt_name(kQ4_0)");
            require(std::string(kv_fmt_name(KvFmt::kFp8)) == "fp8", "kv_fmt_name(kFp8)");
            require(std::string(kv_fmt_name(KvFmt::kInt8)) == "int8", "kv_fmt_name(kInt8)");
            require(std::string(kv_fmt_name(KvFmt::kInt8K)) == "int8k", "kv_fmt_name(kInt8K)");
            require(std::string(kv_fmt_name(KvFmt::kNvfp4)) == "nvfp4", "kv_fmt_name(kNvfp4)");
            require(std::string(kv_fmt_name(KvFmt::kAuto)) == "fp16", "kv_fmt_name(kAuto) default");
        }
        // Split Metal whole-pass chunk recording: partial `made` chunks must be destroyed and removed from
        // `graphs_`/`rec_made_` (and `passes_` left empty) when a later chunk throws or returns nullptr.
        {
            class SplitChunkCleanupEngine final : public strata::poly::Engine {
            public:
                bool throw_on_layer1 = false;
                bool null_after_layer0 = false;
                int reset_calls = 0;
                int layers_ran = 0;
                float pass_buf[4] = {1.f, 2.f, 3.f, 4.f};
                void* scratch = nullptr;

                SplitChunkCleanupEngine() {
                    opt_.metal_balanced = false;
                    opt_.kv_grow = false;
                    opt_.max_context = 16;
                    opt_.window = 1;
                    opt_.graphs = true;
                    opt_.gpu_experts = false;
                    metal_whole_chunk_ = 1;
                    n_layer_ = 3;
                    lo_ = 0;
                    hi_ = 3;
                    n_embd_ = 4;
                    rows_ = 1;
                    n_moe_ = 0;
                    n_expert_ = 0;
                    n_used_ = 0;
                    cached_ = 0;
                    g::Stream stream; ck(g::stream_create(&stream)); st_ = stream;
                    scratch = dmalloc(64, "test split chunk scratch");
                    d_slots_ = static_cast<void**>(dmalloc(16, "test split chunk slots"));
                    h_r_ = static_cast<float*>(hmalloc(4 * sizeof(float), "test h_r"));
                    r_ = static_cast<float*>(dmalloc(4 * sizeof(float), "test r"));
                    h_at_ = static_cast<int64_t*>(hmalloc(2 * sizeof(int64_t), "test h_at"));
                    at_ = static_cast<int64_t*>(dmalloc(2 * sizeof(int64_t), "test at"));
                    pass_ = pass_buf;
                    pass_at_ = 0;
                    layers_.resize(3);
                    for (auto& l : layers_) {
                        l.fixed = true;
                        l.moe = false;
                    }
                    seqs_.resize(1);
                }

                void run_one() {
                    int32_t tok = 1;
                    run(&tok, 1);
                }
                void set_rec_off(int v) { rec_off_ = v; }
                size_t graph_count() const { return graphs_.size(); }
                size_t rec_made_count() const { return rec_made_.size(); }
                size_t pass_count() const { return passes_.size(); }
                bool moe_left_dirty() const { return moe_left_ || moe_left_scale_ != nullptr; }

            protected:
                void alloc_caches() override {}
                void load_geometry() override {}
                void load_layer(int) override {}
                size_t recurrent_floats() const override { return 0; }
                size_t card_row_bytes() const override { return 0; }
                void save_card_rows(int64_t, int64_t, uint8_t*) override {}
                void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
                void assign_scratch() override {}
                int widest() const override { return 1; }
                int streams() const override { return 1; }
                void reset_call() override { ++reset_calls; }
                void layer_head(Layer&, int il, int) override {
                    ++layers_ran;
                    ck(g::memset_async(scratch, il + 1, 16, static_cast<g::Stream>(st_)));
                    if (il == 0) {
                        moe_left_ = true;
                        moe_left_scale_ = pass_buf;
                        if (null_after_layer0 && !direct_) rec_off_ = 1;
                    }
                    if (il == 1 && throw_on_layer1) {
                        throw std::runtime_error("injected split chunk 1 failure");
                    }
                }
                void layer_tail(Layer&, int, int) override {}
                void output_rows(int, int, float*) override {}
                void route(int, const float*, int32_t, int*, float*, float*) const override {}
                void moe_shared(const Layer&, int, int) override {}
                void save_layer(int, int64_t, uint8_t*) override {}
            };

            SplitChunkCleanupEngine split;
            // 1) Exception on chunk 1: chunk 0's recorded Metal graph must be destroyed and rolled back.
            split.throw_on_layer1 = true;
            bool caught = false;
            try {
                split.run_one();
            } catch (const std::runtime_error& e) {
                caught = std::string(e.what()) == "injected split chunk 1 failure";
            }
            require(caught, "expected split chunk 1 exception");
            require(split.graph_count() == 0, "chunk 0 graph leaked in graphs_ after chunk 1 throw");
            require(split.rec_made_count() == 0, "chunk 0 graph leaked in rec_made_ after chunk 1 throw");
            require(split.pass_count() == 0, "passes_ not empty after chunk 1 throw");
            require(!split.moe_left_dirty(), "moe_left_ not reset after chunk 1 throw");
            require(split.reset_calls >= 2, "reset_call() was not invoked on chunk 1 throw rollback");

            // 2) nullptr return on chunk 1 (!ok): chunk 0's graph destroyed, falls back cleanly to run_direct.
            split.throw_on_layer1 = false;
            split.null_after_layer0 = true;
            split.layers_ran = 0;
            split.run_one();
            require(split.graph_count() == 0, "chunk 0 graph leaked in graphs_ after chunk 1 nullptr");
            require(split.rec_made_count() == 0, "chunk 0 graph leaked in rec_made_ after chunk 1 nullptr");
            require(split.pass_count() == 0, "passes_ not empty after chunk 1 nullptr fallback");
            require(split.layers_ran == 4, "expected 1 recorded layer + 3 direct fallback layers");

            // 3) Clean split recording succeeds and caches all 3 chunk graphs.
            split.null_after_layer0 = false;
            split.set_rec_off(0);
            split.run_one();
            require(split.graph_count() == 3, "expected 3 recorded split chunk graphs");
            require(split.rec_made_count() == 3, "expected 3 rec_made_ entries");
            require(split.pass_count() == 3, "expected 3 passes_ entries");
        }
        if constexpr (!strata::poly::metal_bell::kHasNativeBell<g::Stream>) {
            std::puts("Metal doorbell tests: SKIP (native Metal bell API not available)");
            MemoryEngine e;
            e.bell_fixture();
            require(!e.test_bell_on(1) && !e.test_bell_on(8),
                    "bell_on() must remain false when native Metal bell API is unavailable");
        } else {
        {
            // Metal doorbell --defer-rank gating: Inkling2 defaults to exact deferral (defer_inject_fo_==false),
            // so metal_bell_defer_ok() must return false and prevent bell_on() from hijacking Inkling2 onto fo_.
            strata::poly::Inkling2 ink;
            strata::poly::Qwen4 q4;
            require(!static_cast<const strata::poly::Engine&>(ink).metal_bell_defer_ok(),
                    "Inkling2 default exact deferral must not report metal_bell_defer_ok()");
            require(static_cast<const strata::poly::Engine&>(q4).metal_bell_defer_ok(),
                    "Qwen4 must report metal_bell_defer_ok()");

            MemoryEngine e;
            e.bell_fixture();
            e.set_defer_rank(-1);
            e.bell_defer_ok = false;
            require(e.test_bell_on(1) && e.test_bell_on(8),
                    "bell_on() must stay enabled when --defer-rank is off even if metal_bell_defer_ok() is false");
            e.set_defer_rank(0);
            require(!e.test_bell_on(1) && !e.test_bell_on(8),
                    "bell_on() must be disabled when --defer-rank >= 0 and metal_bell_defer_ok() is false");
            e.set_defer_rank(1);
            require(!e.test_bell_on(1) && !e.test_bell_on(8),
                    "bell_on() must be disabled for --defer-rank=1 when metal_bell_defer_ok() is false");
            e.bell_defer_ok = true;
            require(e.test_bell_on(1) && e.test_bell_on(8),
                    "bell_on() must stay enabled when --defer-rank >= 0 and metal_bell_defer_ok() is true");
        }
        {
            // Metal Doorbell cache-coverage floor (>= 10% cached) + STRATA_METAL_BELL / FORCE / CHUNK env guards.
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE"), g_chunk("STRATA_METAL_BELL_CHUNK");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL_CHUNK");

            MemoryEngine e;
            e.bell_fixture();
            e.set_bell_cache(10, 10, 0);
            require(!e.test_bell_on(1) && !e.test_bell_on(8), "0 cached experts must disable Metal doorbell");
            e.set_bell_cache(10, 10, 9);
            require(!e.test_bell_on(1), "< 10% cached experts (9/100) must disable Metal doorbell");
            e.set_bell_cache(10, 10, 10);
            require(e.test_bell_on(1) && e.test_bell_on(8), "10% cached experts (10/100) must enable Metal doorbell");
            e.set_bell_cache(10, 10, 100);
            require(!e.test_bell_on(1), "100% cached experts (all_cached) must disable Metal doorbell");
            e.set_bell_cache(0, 10, 0);
            require(!e.test_bell_on(1), "n_moe_ == 0 must disable Metal doorbell");

            // STRATA_METAL_BELL_FORCE=1 bypasses cache floor (even at 0 cached experts)
            e.set_bell_cache(10, 10, 0);
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            require(e.test_bell_on(1), "STRATA_METAL_BELL_FORCE=1 did not bypass cache-coverage floor");

            // STRATA_METAL_BELL=0 unconditionally disables doorbell, even with FORCE=1 and 50% cached
            e.set_bell_cache(10, 10, 50);
            setenv("STRATA_METAL_BELL", "0", 1);
            require(!e.test_bell_on(1), "STRATA_METAL_BELL=0 did not override FORCE=1 and cached experts");
            unsetenv("STRATA_METAL_BELL_FORCE");
            require(!e.test_bell_on(1), "STRATA_METAL_BELL=0 did not disable Metal doorbell");
            unsetenv("STRATA_METAL_BELL");
            require(e.test_bell_on(1), "unsetting STRATA_METAL_BELL did not re-enable Metal doorbell");

            // STRATA_METAL_BELL_CHUNK adaptive default (>= 25% cached -> 20, < 25% cached -> 8) & env parsing/clamping
            e.set_bell_cache(0, 100, 0);
            require(e.test_bell_chunk() == 8, "n_moe == 0 default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 100);
            require(e.test_bell_chunk() == 8, "10% cached default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 249);
            require(e.test_bell_chunk() == 8, "< 25% cached (249/1000) default STRATA_METAL_BELL_CHUNK must be 8");
            e.set_bell_cache(10, 100, 250);
            require(e.test_bell_chunk() == 20, "== 25% cached (250/1000) default STRATA_METAL_BELL_CHUNK must be 20");
            e.set_bell_cache(10, 100, 500);
            require(e.test_bell_chunk() == 20, "> 25% cached (500/1000) default STRATA_METAL_BELL_CHUNK must be 20");

            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            require(e.test_bell_chunk() == 0, "STRATA_METAL_BELL_CHUNK=0 must disable chunking");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            require(e.test_bell_chunk() == 4, "STRATA_METAL_BELL_CHUNK=4 must return 4");
            setenv("STRATA_METAL_BELL_CHUNK", "1", 1);
            require(e.test_bell_chunk() == 1, "STRATA_METAL_BELL_CHUNK=1 must return 1");
            setenv("STRATA_METAL_BELL_CHUNK", "64", 1);
            require(e.test_bell_chunk() == 64, "STRATA_METAL_BELL_CHUNK=64 must return 64");
            setenv("STRATA_METAL_BELL_CHUNK", "256", 1);
            require(e.test_bell_chunk() == 64, "STRATA_METAL_BELL_CHUNK > 64 must clamp to 64");
            setenv("STRATA_METAL_BELL_CHUNK", "-5", 1);
            require(e.test_bell_chunk() == 20, "negative STRATA_METAL_BELL_CHUNK must fall back to adaptive default 20");
            setenv("STRATA_METAL_BELL_CHUNK", "bad", 1);
            require(e.test_bell_chunk() == 20, "invalid STRATA_METAL_BELL_CHUNK must fall back to adaptive default 20");
            e.set_bell_cache(10, 100, 249);
            require(e.test_bell_chunk() == 8, "invalid STRATA_METAL_BELL_CHUNK (< 25% cached) must fall back to 8");
        }
        {
            // End-to-end Engine::run() bounded chunked Metal Doorbell parity (with non-MoE layers,
            // --defer-rank cross-chunk deferral, whole_first_layers() > 0, replay, rec_short_ fallback,
            // bell_pending_ unwind recovery, invalidation, and STRATA_METAL_BELL=0 fallback).
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE"), g_chunk("STRATA_METAL_BELL_CHUNK");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");

            auto vec_exact = [](const std::vector<float>& a, const std::vector<float>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (a[i] != b[i]) return false;
                return true;
            };
            auto vec_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) return false;
                return true;
            };

            BellChunkEngine eng;
            const auto warm = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after warmup");
            require(std::any_of(warm.begin(), warm.end(), [](float v) { return v != 0.f; }),
                    "BellChunkEngine warmup produced all zeros");

            // Reference: unchunked single-CB doorbell (STRATA_METAL_BELL_CHUNK=0) for defer_rank=-1 and defer_rank=1.
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            const auto ref_nodef = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after unchunked doorbell");
            const auto ref_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after unchunked deferred doorbell");
            require(vec_close(warm, ref_nodef, 1e-5f), "unchunked whole-pass doorbell diverged from layer-by-layer");

            // Chunked doorbell (STRATA_METAL_BELL_CHUNK=4 -> 3 chunks for 10 MoE layers: [0,4), [4,8), [8,10)).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "bell_pending_ remained set after chunked doorbell");
            require(eng.took_record(), "chunked doorbell did not record on first whole pass");
            require(eng.pass_count() == 3 && eng.chunk_slot_count() == 3,
                    "10 MoE layers with chunk=4 did not record 3 chunk graphs");
            const std::vector<std::pair<int, int>> want_slots = {{0, 4}, {4, 8}, {8, 10}};
            require(eng.sorted_chunk_slots() == want_slots,
                    "chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(chunk_nodef_1, ref_nodef),
                    "chunked doorbell (defer_rank=-1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 0,
                    "chunked doorbell (defer_rank=-1) expert stats mismatch");

            const auto chunk_nodef_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending(),
                    "chunked doorbell replay re-recorded or left bell_pending_ set");
            require(vec_exact(chunk_nodef_2, ref_nodef),
                    "chunked doorbell replay was not bit-exact with unchunked doorbell");

            // Mid-pass throw while chunk 0's final slot is still pending (bell_pending_ == true):
            // BellOff must invoke bell_unwind() so AGX never wedges and bell_pending_ clears cleanly.
            eng.set_throw_on_launch(2);
            bool threw_mid = false;
            try {
                (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            } catch (const std::runtime_error&) {
                threw_mid = true;
            }
            require(threw_mid && eng.saw_bell_pending_on_throw(),
                    "mid-pass throw did not observe bell_pending_ == true before unwind");
            require(!eng.test_bell_pending(), "bell_pending_ remained set after BellOff unwind");
            const auto after_unwind = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && vec_exact(after_unwind, ref_nodef),
                    "chunked doorbell after mid-pass unwind was not bit-exact");

            // Cross-chunk --defer-rank=1 deferral across boundaries 3->4 and 7->8 (bit-exact with unchunked!).
            eng.reset_stats();
            const auto chunk_def_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(eng.took_record() && !eng.test_bell_pending(), "chunked deferred doorbell did not record cleanly");
            require(vec_exact(chunk_def_1, ref_def),
                    "chunked doorbell (--defer-rank=1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 9,
                    "chunked doorbell (--defer-rank=1) deferred expert accounting mismatch");
            const auto chunk_def_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.took_record() && !eng.test_bell_pending() && vec_exact(chunk_def_2, ref_def),
                    "chunked doorbell (--defer-rank=1) replay mismatch");

            // Single-slot chunk edge case (STRATA_METAL_BELL_CHUNK=1 -> s1 - s0 == 1 for every chunk).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "1", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk1_nodef_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending(), "chunk=1 doorbell did not record cleanly");
            require(eng.pass_count() == 10 && eng.chunk_slot_count() == 10 && !eng.has_null_pass(),
                    "10 MoE layers with chunk=1 did not record 10 single-slot chunk graphs");
            std::vector<std::pair<int, int>> want_single_slots;
            for (int s = 0; s < 10; ++s) want_single_slots.emplace_back(s, s + 1);
            require(eng.sorted_chunk_slots() == want_single_slots,
                    "chunk=1 slot ranges did not match [0,1)..[9,10)");
            require(vec_exact(chunk1_nodef_1, ref_nodef),
                    "chunk=1 doorbell (defer_rank=-1) was not bit-exact with unchunked doorbell");
            const auto chunk1_nodef_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && vec_exact(chunk1_nodef_2, ref_nodef),
                    "chunk=1 doorbell (defer_rank=-1) replay mismatch");

            eng.reset_stats();
            const auto chunk1_def_1 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(eng.took_record(), "chunk=1 deferred doorbell did not record");
            require(vec_exact(chunk1_def_1, ref_def),
                    "chunk=1 doorbell (--defer-rank=1) was not bit-exact with unchunked doorbell");
            require(eng.stats().gpu_experts == 10 && eng.stats().cpu_experts == 10 && eng.stats().deferred_experts == 9,
                    "chunk=1 doorbell (--defer-rank=1) deferred expert accounting mismatch");
            const auto chunk1_def_2 = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(!eng.took_record() && vec_exact(chunk1_def_2, ref_def),
                    "chunk=1 doorbell (--defer-rank=1) replay mismatch");

            // Safe OOM / rec_short_ fallback in chunk_pass (both before chunk 0 and mid-loop after chunk 0).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            (void) eng.took_record();
            const size_t graphs_before_oom = eng.graph_count();

            eng.set_rec_short(true);
            const auto fallback_initial = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending(),
                    "rec_short_=true unexpectedly recorded chunk graphs or left bell_pending_ set");
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "rec_short_=true left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "rec_short_=true leaked recorded graphs");
            require(vec_close(fallback_initial, ref_nodef, 1e-5f),
                    "rec_short_=true run_direct fallback diverged from unchunked doorbell");

            eng.set_rec_short(false);
            eng.set_fail_after_first_chunk(true);
            const auto fallback_mid = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "mid-loop rec_short_ left bell_pending_ set");
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0 && !eng.has_null_pass(),
                    "mid-loop rec_short_ left stale or null entries in passes_/metal_bell_chunk_slots_");
            require(eng.graph_count() == graphs_before_oom,
                    "mid-loop rec_short_ leaked partial chunk graph");
            require(vec_close(fallback_mid, ref_nodef, 1e-5f),
                    "mid-loop rec_short_ run_direct fallback diverged from unchunked doorbell");

            eng.set_rec_short(false);
            (void) eng.took_record();
            const auto recovered = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending(), "clearing rec_short_ did not resume chunked recording");
            require(eng.pass_count() == 3 && eng.chunk_slot_count() == 3 && !eng.has_null_pass(),
                    "resumed chunked doorbell did not record 3 chunk graphs");
            require(eng.sorted_chunk_slots() == want_slots,
                    "resumed chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(recovered, ref_nodef),
                    "resumed chunked doorbell was not bit-exact with unchunked doorbell");

            // first > 0 (whole_first_layers() == 3) with bell_ == true serves per chunk and stays bit-exact.
            eng.invalidate();
            require(eng.pass_count() == 0 && eng.chunk_slot_count() == 0,
                    "metal_invalidate_graphs() did not clear chunk slot metadata");
            (void) eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3);
            const auto first_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1, /*first_layers=*/3);
            require(!eng.test_bell_pending(), "whole_first_layers > 0 left bell_pending_ set");
            require(eng.pass_count() == 4 && eng.chunk_slot_count() == 4,
                    "12 layers with whole_first_layers=3 did not record 4 chunk graphs");
            require(vec_exact(first_def, ref_def),
                    "whole_first_layers > 0 per-chunk doorbell serve was not bit-exact");

            // STRATA_METAL_BELL=0 falls back cleanly to standard synchronous host routing.
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto nobell_nodef = eng.run_and_read(/*tok=*/3, /*defer_rank=*/-1);
            require(vec_close(nobell_nodef, ref_nodef, 1e-5f),
                    "STRATA_METAL_BELL=0 synchronous host fallback diverged from doorbell");
            const auto nobell_def = eng.run_and_read(/*tok=*/3, /*defer_rank=*/1);
            require(vec_close(nobell_def, ref_def, 1e-5f),
                    "STRATA_METAL_BELL=0 deferred host fallback diverged from deferred doorbell");
        }
        {
            // Engine::step() Metal Doorbell: chunked & unchunked whole-pass recording, direct fallback on recording
            // failure, bell_defer_ on vs off, bell_pending_ unwind recovery, --cache-bias fallback, and
            // trim_step_graphs() eviction cleanup.
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE"), g_chunk("STRATA_METAL_BELL_CHUNK");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL_CHUNK");

            auto vec_exact = [](const std::vector<float>& a, const std::vector<float>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (a[i] != b[i]) return false;
                return true;
            };
            auto vec_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) return false;
                return true;
            };

            const std::vector<int> seqs4 = {0, 1, 2, 3};
            const std::vector<int32_t> toks4 = {1, 3, 5, 7};
            const std::vector<int> seqs2 = {0, 2};
            const std::vector<int32_t> toks2 = {2, 6};

            StepBellEngine eng;
            // 0) Verify in_step_ Metal Doorbell gating without STRATA_METAL_BELL_FORCE=1 (< 12 workers vs >= 12 vs defer):
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "in_step_ bell_on(2) must be false when defer_rank < 0 and workers < 12 without FORCE=1");
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be true when defer_rank >= 0, !tail_by_rows(), and metal_bell_defer_ok()");
            eng.tail_by_rows_flag = true;
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be false when tail_by_rows() is true and workers < 12");
            eng.tail_by_rows_flag = false;
            eng.bell_defer_ok_flag = false;
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/0),
                    "in_step_ bell_on(2) must be false when metal_bell_defer_ok() is false");
            eng.bell_defer_ok_flag = true;
            eng.set_workers(12);
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "in_step_ bell_on(2) must be true when workers >= 12 even with defer_rank < 0");
            eng.set_workers(2);
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            require(eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "STRATA_METAL_BELL_FORCE=1 must enable in_step_ bell_on(2) for < 12 workers");
            setenv("STRATA_METAL_BELL", "0", 1);
            require(!eng.test_in_step_bell_on(2, /*defer_rank=*/-1),
                    "STRATA_METAL_BELL=0 must still override STRATA_METAL_BELL_FORCE=1 during in_step_");

            // Synchronous CPU references (STRATA_METAL_BELL=0) for defer_rank=-1 and defer_rank=1.
            unsetenv("STRATA_METAL_BELL_FORCE");
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto cpu_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            const auto cpu_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(std::any_of(cpu_nodef.begin(), cpu_nodef.end(), [](float v) { return v != 0.f; }),
                    "StepBellEngine CPU reference produced all zeros");

            // 1) Unchunked Metal Doorbell in step() (STRATA_METAL_BELL_CHUNK=0): Step 1 warmup -> Step 2 record -> Step 3 replay.
            //    Set STRATA_METAL_BELL_FORCE=1 to exercise non-deferred step() Metal Doorbell with 2 workers.
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            eng.invalidate();
            eng.reset_stats();
            const auto warm = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.test_bell_pending(), "step() layer-by-layer Metal doorbell left bell_pending_ set");
            require(vec_close(warm, cpu_nodef, 1e-4f), "step() layer-by-layer Metal doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() layer-by-layer Metal doorbell stats mismatch");

            (void) eng.took_record();
            eng.reset_stats();
            const auto unchunk_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && eng.took_record() && eng.step_pass_count() == 1 &&
                        eng.chunk_slot_count() == 0,
                    "step() unchunked Metal doorbell did not record single whole pass cleanly");
            require(vec_close(unchunk_nodef, cpu_nodef, 1e-4f), "step() unchunked doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() unchunked doorbell stats mismatch");

            const auto unchunk_nodef_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending() && vec_exact(unchunk_nodef_rep, unchunk_nodef),
                    "step() unchunked doorbell replay mismatch");

            // Unchunked with bell_defer_ ON (--defer-rank 1): 9 layers defer rank-1 misses across 4 rows (36 deferred).
            eng.reset_stats();
            const auto unchunk_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(eng.took_record() && !eng.test_bell_pending(), "step() unchunked deferred doorbell did not record cleanly");
            require(vec_close(unchunk_def, cpu_def, 1e-4f), "step() unchunked deferred doorbell diverged from CPU reference");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 36,
                    "step() unchunked deferred doorbell stats mismatch");

            // 2) Chunked Metal Doorbell in step() (STRATA_METAL_BELL_CHUNK=4 -> 3 chunks: [0,4), [4,8), [8,10)).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            eng.reset_stats();
            const auto chunk_nodef = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending(), "step() chunked doorbell did not record cleanly");
            require(eng.step_pass_count() == 3 && eng.chunk_slot_count() == 3 && !eng.has_null_step_pass(),
                    "step() chunked doorbell did not record 3 chunk graphs");
            const std::vector<std::pair<int, int>> want_slots = {{0, 4}, {4, 8}, {8, 10}};
            require(eng.sorted_chunk_slots() == want_slots,
                    "step() chunked doorbell slot ranges did not match [0,4), [4,8), [8,10)");
            require(vec_exact(chunk_nodef, unchunk_nodef),
                    "step() chunked doorbell (defer_rank=-1) was not bit-exact with unchunked");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() chunked doorbell (defer_rank=-1) stats mismatch");

            const auto chunk_nodef_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending() && vec_exact(chunk_nodef_rep, unchunk_nodef),
                    "step() chunked doorbell replay mismatch");

            // Mid-pass throw while chunk 0's final slot is still pending (bell_pending_ == true):
            // BellOff must invoke bell_unwind() so AGX never wedges and bell_pending_ clears cleanly.
            eng.set_throw_on_launch(2);
            bool threw_mid = false;
            try {
                (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            } catch (const std::runtime_error&) {
                threw_mid = true;
            }
            require(threw_mid && eng.saw_bell_pending_on_throw(),
                    "step() mid-pass throw did not observe bell_pending_ == true before unwind");
            require(!eng.test_bell_pending(), "step() bell_pending_ remained set after BellOff unwind");
            const auto after_unwind = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && vec_exact(after_unwind, unchunk_nodef),
                    "step() chunked doorbell after mid-pass unwind was not bit-exact");

            // Chunked with bell_defer_ ON (--defer-rank 1): runs without STRATA_METAL_BELL_FORCE=1 even with 2 workers!
            unsetenv("STRATA_METAL_BELL_FORCE");
            eng.reset_stats();
            const auto chunk_def = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(eng.took_record() && !eng.test_bell_pending(), "step() chunked deferred doorbell did not record cleanly");
            require(vec_exact(chunk_def, unchunk_def),
                    "step() chunked doorbell (--defer-rank=1) was not bit-exact with unchunked");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 36,
                    "step() chunked doorbell (--defer-rank=1) stats mismatch");
            const auto chunk_def_rep = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(!eng.took_record() && !eng.test_bell_pending() && vec_exact(chunk_def_rep, unchunk_def),
                    "step() chunked doorbell (--defer-rank=1) replay mismatch");
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);

            // 3) Direct fallback on recording failure (initial rec_short_ and mid-loop failure after chunk 0).
            eng.invalidate();
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1); // rediscover L.card = 1
            (void) eng.took_record();
            const size_t graphs_before_fail = eng.graph_count();

            eng.set_rec_short(true);
            eng.reset_stats();
            const auto fb_init = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending() && eng.step_pass_count() == 0 &&
                        eng.chunk_slot_count() == 0 && !eng.has_null_step_pass() &&
                        eng.graph_count() == graphs_before_fail,
                    "step() initial rec_short_ fallback leaked graphs or left stale entries");
            require(vec_close(fb_init, unchunk_nodef, 1e-5f),
                    "step() initial rec_short_ direct fallback diverged from unchunked doorbell");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40 && eng.stats().deferred_experts == 0,
                    "step() initial rec_short_ direct fallback stats mismatch");

            eng.set_rec_short(false);
            eng.set_fail_after_first_chunk(true);
            eng.reset_stats();
            const auto fb_mid = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 &&
                        !eng.has_null_step_pass() && eng.graph_count() == graphs_before_fail,
                    "step() mid-loop recording failure leaked partial chunk graph");
            require(vec_close(fb_mid, unchunk_nodef, 1e-5f),
                    "step() mid-loop direct fallback diverged from unchunked doorbell");

            // Unchunked direct fallback when rec_short_ == true.
            (void) eng.took_record();   // clear sticky recorded_ from fb_mid's chunk 0 capture
            setenv("STRATA_METAL_BELL_CHUNK", "0", 1);
            eng.set_rec_short(true);
            eng.reset_stats();
            const auto fb_unchunk = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(!eng.took_record() && !eng.test_bell_pending() && eng.step_pass_count() == 0 &&
                        !eng.has_null_step_pass() && eng.graph_count() == graphs_before_fail,
                    "step() unchunked rec_short_ fallback leaked graphs or stored null pass");
            require(vec_close(fb_unchunk, unchunk_nodef, 1e-5f),
                    "step() unchunked direct fallback diverged from unchunked doorbell");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40,
                    "step() unchunked direct fallback stats mismatch");

            // Recovery after clearing rec_short_.
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.set_rec_short(false);
            (void) eng.took_record();
            const auto recovered = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.took_record() && !eng.test_bell_pending() && eng.step_pass_count() == 3 &&
                        eng.chunk_slot_count() == 3 && vec_exact(recovered, unchunk_nodef),
                    "step() did not resume chunked recording cleanly after rec_short_ cleared");

            // 4) --cache-bias > 0 disables Metal Doorbell in Engine::step() and falls back to CPU route_cached().
            eng.invalidate();
            eng.set_cache_bias(2.5f);
            require(!eng.test_in_step_bell_on(4, /*defer_rank=*/-1) &&
                        !eng.test_in_step_bell_on(4, /*defer_rank=*/0),
                    "in_step_ bell_on() must stay disabled when opt_.cache_bias > 0");
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto cb_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 80 && eng.stats().cpu_experts == 0,
                    "step() CPU cache_bias did not shift cold picks onto cached experts");

            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.reset_stats();
            const auto cb_fallback = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 &&
                        eng.stats().gpu_experts == 80 && eng.stats().cpu_experts == 0,
                    "step() with cache_bias > 0 did not stay off Metal doorbell and match CPU route_cached()");
            require(vec_close(cb_fallback, cb_cpu, 1e-4f),
                    "step() cache_bias fallback diverged from CPU route_cached()");
            eng.set_cache_bias(0.f);

            // 4b) Rank-Gated --cache-bias-from-rank 1 + Two-Pass Batch-Consensus (--consensus-bias) + Contract S1!
            eng.set_consensus_test_logits(true);
            // Rank-gated: cache_bias=3.0 from_rank=1 keeps Row 0's cold Top-1 (e2=5.0) unbiased while shifting
            // rows 1..3's tail slot from cold e3 (3.0) to VRAM e1 (0.5 + 3.0 = 3.5): 10 layers * (1 cold + 7 VRAM).
            eng.invalidate();
            eng.set_cache_bias(3.0f, /*from_rank=*/1, /*cons_bias=*/0.f);
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto rg_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.stats().gpu_experts == 70 && eng.stats().cpu_experts == 10,
                    "step() CPU rank-gated cache_bias did not protect Row 0 cold Top-1");

            // Like --cache-bias, --cache-bias-from-rank keeps step() off the Metal doorbell (bell_on()), so with the
            // doorbell enabled the host route must give the same answer.
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.reset_stats();
            const auto rg_fallback = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 && eng.stats().gpu_experts == 70 &&
                        eng.stats().cpu_experts == 10,
                    "step() with rank-gated cache_bias did not stay off Metal doorbell");
            require(vec_close(rg_fallback, rg_cpu, 1e-4f),
                    "step() rank-gated cache_bias fallback diverged from CPU route_cached()");

            // Pure batch-consensus: cache_bias=0.0, from_rank=1, consensus_bias=1.5 -> Row 0 forces e2 into C_forced,
            // pulling rows 1..3's tail from e3 to e2 (proves exact expert-count convergence on both CPU & Metal GPU).
            eng.invalidate();
            eng.set_cache_bias(0.f, /*from_rank=*/0, /*cons_bias=*/0.f);
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_use();
            const auto unb_cons_logits = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.total_use(0) == 40 && eng.total_use(2) == 10 && eng.total_use(3) == 30,
                    "step() unbiased consensus baseline expert counts mismatch");

            eng.invalidate();
            eng.set_cache_bias(0.f, /*from_rank=*/1, /*cons_bias=*/1.5f);
            require(eng.test_consensus_active(1, 4, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be true for in_step_ && !in_step_guesses_ && R>=2");
            require(!eng.test_consensus_active(1, 4, /*in_step=*/true, /*in_step_guesses=*/true),
                    "Contract S1 violated: consensus_routing_active must be false when in_step_guesses_ is true");
            require(!eng.test_consensus_active(1, 1, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false for R == 1");
            require(!eng.test_consensus_active(1, 4, /*in_step=*/false, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false outside step()");
            require(!eng.test_consensus_active(12, 4, /*in_step=*/true, /*in_step_guesses=*/false),
                    "consensus_routing_active must be false for draft layer il >= n_layer_");

            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            eng.reset_use();
            const auto cons_cpu = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.total_use(0) == 40 && eng.total_use(2) == 40 && eng.total_use(3) == 0 &&
                        !vec_exact(cons_cpu, unb_cons_logits),
                    "step() CPU batch-consensus routing did not redirect rows 1..3 onto C_forced");
            require(eng.stats().gpu_experts == 40 && eng.stats().cpu_experts == 40,
                    "step() CPU batch-consensus stats mismatch");

            // --consensus-bias also keeps step() off the Metal doorbell; the host route is the answer there too.
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.reset_stats();
            eng.reset_use();
            const auto cons_fallback = eng.step_and_read(seqs4, toks4, /*defer_rank=*/-1);
            require(eng.step_pass_count() == 0 && eng.chunk_slot_count() == 0 && eng.stats().gpu_experts == 40 &&
                        eng.stats().cpu_experts == 40 && eng.total_use(0) == 40 && eng.total_use(2) == 40 &&
                        eng.total_use(3) == 0,
                    "step() with batch-consensus did not stay off Metal doorbell on C_forced");
            require(vec_close(cons_fallback, cons_cpu, 1e-4f),
                    "step() batch-consensus fallback diverged from CPU route_consensus()");

            eng.set_consensus_test_logits(false);
            eng.set_cache_bias(0.f, 0, 0.f);

            // 5) tail_by_rows() == true: bell_defer_ stays off, record_step()/step_used_ tracks chunks,
            //    trim_step_graphs() evicts chunk sets atomically + erases metal_bell_chunk_slots_,
            //    and partial eviction/missing slot metadata recovers cleanly without throwing or leaking.
            eng.invalidate();
            eng.tail_by_rows_flag = true;
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            (void) eng.step_and_read(seqs4, toks4, /*defer_rank=*/1); // rediscover L.card = 1
            eng.run_trim_step_graphs(0, /*all=*/true);                // clear warmup rows_heads/rows_tails from step_used_
            eng.reset_stats();
            const auto tbr_4 = eng.step_and_read(seqs4, toks4, /*defer_rank=*/1);
            require(!eng.test_bell_pending() && eng.stats().deferred_experts == 0 && eng.stats().gpu_experts == 40 &&
                        eng.stats().cpu_experts == 40,
                    "step() with tail_by_rows() unexpectedly enabled bell_defer_ or left bell_pending_ set");
            require(vec_exact(tbr_4, unchunk_nodef), "step() tail_by_rows() chunked doorbell diverged");
            require(eng.step_pass_count() == 3 && eng.step_used_count() == 3 && eng.chunk_slot_count() == 3,
                    "step() tail_by_rows() did not track chunk graphs in step_used_ and metal_bell_chunk_slots_");

            // Record a second 3-chunk pass for seqs2 (total 6 chunks across 2 passes).
            const auto tbr_2 = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && eng.step_pass_count() == 6 && eng.step_used_count() == 6 &&
                        eng.chunk_slot_count() == 6,
                    "step() tail_by_rows() did not record second 3-chunk pass");

            // trim_step_graphs(keep=4, all=false) tries to evict 2 of the older 3-chunk pass -> atomic sibling
            // eviction must drop all 3 chunks of the older pass and clean metal_bell_chunk_slots_ completely!
            eng.run_trim_step_graphs(4, /*all=*/false);
            require(eng.step_pass_count() == 3 && eng.step_used_count() == 3 && eng.chunk_slot_count() == 3,
                    "trim_step_graphs() did not evict older chunk set atomically and clean metal_bell_chunk_slots_");

            // Partial chunk corruption (missing middle chunk): step() must purge remaining chunks and re-record cleanly!
            eng.corrupt_remove_middle_chunk();
            require(eng.step_pass_count() == 2 && eng.chunk_slot_count() == 2,
                    "test setup did not remove middle chunk");
            const auto tbr_2_rebuilt = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && vec_exact(tbr_2_rebuilt, tbr_2) && eng.step_pass_count() == 3 &&
                        eng.chunk_slot_count() == 3 && eng.step_used_count() == 3,
                    "step() did not cleanly recover from partial chunk eviction");

            // Missing metal_bell_chunk_slots_ entry: step() must purge and re-record cleanly without throwing!
            eng.corrupt_erase_one_chunk_slot();
            const auto tbr_2_rebuilt2 = eng.step_and_read(seqs2, toks2, /*defer_rank=*/-1);
            require(!eng.test_bell_pending() && vec_exact(tbr_2_rebuilt2, tbr_2) && eng.step_pass_count() == 3 &&
                        eng.chunk_slot_count() == 3 && eng.step_used_count() == 3,
                    "step() did not cleanly recover from missing metal_bell_chunk_slots_ metadata");

            // Full trim_step_graphs(0, all=true) must leave every step graph table empty.
            eng.run_trim_step_graphs(0, /*all=*/true);
            require(eng.step_pass_count() == 0 && eng.step_used_count() == 0 && eng.chunk_slot_count() == 0,
                    "trim_step_graphs(0, true) left stale entries in step_passes_/step_used_/metal_bell_chunk_slots_");

            // 6) step() with guesses != nullptr + --defer-rank 0 across recorded Metal Doorbell and STRATA_METAL_BELL=0
            //    (moe_defer); Contract S1 (in_step_guesses_), rollback accept/reject equivalence, rsnap_slot graph key
            //    safety, win_/step_seqs_ mutual exclusion, and window() halves FP16 snap_at_ byte stride.
            eng.tail_by_rows_flag = false;
            eng.invalidate();
            eng.enable_batch_mtp_for_test();
            const std::vector<int32_t> g_both = {7, 9};
            const std::vector<int32_t> g_skip = {-1, -1};
            const std::vector<int32_t> g_left = {7, -1};
            const std::vector<int32_t> g_right = {-1, 9};

            // Host moe_defer reference (STRATA_METAL_BELL=0)
            setenv("STRATA_METAL_BELL", "0", 1);
            eng.reset_stats();
            const auto g_ref = eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2});
            require(eng.stats().deferred_experts > 0,
                    "step(guesses) with --defer-rank 0 and STRATA_METAL_BELL=0 did not defer CPU misses");
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "step(guesses) moe_defer reject (k=1) did not restore seq 0 t=0 state");
            require(vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(g_both[1])),
                    "step(guesses) moe_defer accept (k=2) did not preserve seq 1 t=1 state");

            // Recorded chunked Metal Doorbell with guesses + --defer-rank 0
            unsetenv("STRATA_METAL_BELL");
            setenv("STRATA_METAL_BELL_CHUNK", "4", 1);
            eng.invalidate();
            (void) eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2}); // rediscover L.card = 1
            eng.reset_stats();
            const auto g_bell_out = eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, {1, 2});
            require(eng.stats().deferred_experts > 0,
                    "step(guesses) recorded Metal Doorbell with --defer-rank 0 did not defer CPU misses");
            require(vec_close(g_bell_out, g_ref, 1e-4f),
                    "step(guesses) recorded Metal Doorbell diverged from host moe_defer");
            require(eng.last_in_step_guesses() && eng.last_can_record_n() == 2,
                    "Contract S1: active guesses did not set in_step_guesses_=true / can_record(2)");
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])) &&
                        vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(g_both[1])),
                    "step(guesses) recorded Metal Doorbell accept/reject rollback mismatch");

            // Contract S1: all-skipped guesses {-1, -1} must keep in_step_guesses_=false and query can_record(1)
            (void) eng.step_guesses_and_read(seqs2, toks2, g_skip, /*defer_rank=*/0, {1, 1});
            require(!eng.last_in_step_guesses() && eng.last_can_record_n() == 1,
                    "Contract S1: all-skipped guesses={-1,-1} unexpectedly set in_step_guesses_=true or can_record(2)");

            // rsnap_slot graph key safety: alternate {7, -1} and {-1, 9} with replay ON; both must restore cleanly
            (void) eng.step_guesses_and_read(seqs2, toks2, g_left, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "rsnap_slot graph key: {7,-1} rollback failed for seq 0");
            (void) eng.step_guesses_and_read(seqs2, toks2, g_right, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[1]), eng.tok_embed_ref(toks2[1])),
                    "rsnap_slot graph key: {-1,9} rollback failed for seq 1");
            (void) eng.step_guesses_and_read(seqs2, toks2, g_left, /*defer_rank=*/0, {1, 1});
            require(vec_exact(eng.read_seq_state_rec(seqs2[0]), eng.tok_embed_ref(toks2[0])),
                    "rsnap_slot graph key replay: {7,-1} rollback failed after {-1,9}");

            // Mutual exclusion between window() (win_ > 0) and step() with guesses (!step_seqs_.empty())
            eng.set_win_for_test(2);
            bool threw_win = false;
            try {
                eng.step(seqs2.data(), toks2.data(), 2, g_both.data());
            } catch (const std::logic_error&) {
                threw_win = true;
            }
            eng.set_win_for_test(0);
            require(threw_win, "step() did not throw while win_ > 0 (shared snap_ mutual exclusion)");

            (void) eng.step_guesses_and_read(seqs2, toks2, g_both, /*defer_rank=*/0, /*kept=*/{});
            bool threw_step = false;
            try {
                eng.window(toks2.data(), 2);
            } catch (const std::logic_error&) {
                threw_step = true;
            }
            eng.clear_step_seqs_for_test();
            require(threw_step, "window() did not throw while !step_seqs_.empty() (shared snap_ mutual exclusion)");

            // Engine::run() halves with --snap-dtype fp16: second half (at=2) must advance snap_at_ by 2 * snap_stride_ * 2B
            setenv("STRATA_METAL_BELL", "0", 1);
            const auto halves_restored = eng.test_window_halves_fp16(toks4, /*keep_n=*/3);
            require(eng.halves_snap_at_seen().size() == 2,
                    "window() halves test did not execute both halves on layer 0");
            const ptrdiff_t half_delta = static_cast<const uint8_t*>(eng.halves_snap_at_seen()[1]) -
                                         static_cast<const uint8_t*>(eng.halves_snap_at_seen()[0]);
            require(half_delta == ptrdiff_t(2 * eng.fp16_snap_stride_bytes()),
                    "Engine::run() halves snap_at_ did not use 16-bit snap_ptr/snap_stride_ byte stride");
            require(vec_exact(halves_restored, eng.tok_embed_fp16_ref(toks4[2])),
                    "window() halves FP16 keep(3) did not restore exact FP16 slot 2 state");
            unsetenv("STRATA_METAL_BELL");
        }
        {
            // Unified rollback snapshot, --snap-dtype fp16/bf16 + overflow fallback, and --batch-mtp auto gate hysteresis
            BatchMtpGateEngine::Config c_f32;
            c_f32.can_batch_mtp = true;
            c_f32.enable_batch_mtp = true;
            c_f32.batch_mtp_mode = strata::poly::BatchMtpMode::kOn;
            c_f32.can_snap16 = true;
            c_f32.snap_dtype = strata::poly::SnapDtype::kF32;
            BatchMtpGateEngine snap_f32(c_f32);
            require(snap_f32.snap_is_shared(),
                    "snap_ and step_snap_ did not share one unified rollback snapshot allocation");

            BatchMtpGateEngine::Config c_fp16 = c_f32;
            c_fp16.snap_dtype = strata::poly::SnapDtype::kFP16;
            BatchMtpGateEngine snap_fp16(c_fp16);
            require(snap_fp16.actual_snap_dtype() == strata::poly::SnapDtype::kFP16 &&
                        snap_fp16.snap_alloc_bytes() * 2 == snap_f32.snap_alloc_bytes() &&
                        snap_fp16.has_snap_ovf_buf(),
                    "--snap-dtype fp16 did not halve snapshot allocation or allocate overflow detector");
            const void* fp16_ptr_before = snap_fp16.snap_base_ptr();
            snap_fp16.simulate_snap_ovf_and_check();
            require(snap_fp16.actual_snap_dtype() == strata::poly::SnapDtype::kBF16 &&
                        snap_fp16.snap_base_ptr() == fp16_ptr_before &&
                        snap_fp16.snap_ovf_fallbacks() == 1 && snap_fp16.read_snap_ovf() == 0u,
                    "FP16 overflow did not lazily auto-switch to BF16 with zero reallocation");

            BatchMtpGateEngine::Config c_bf16 = c_f32;
            c_bf16.snap_dtype = strata::poly::SnapDtype::kBF16;
            BatchMtpGateEngine snap_bf16(c_bf16);
            require(snap_bf16.actual_snap_dtype() == strata::poly::SnapDtype::kBF16 &&
                        snap_bf16.snap_alloc_bytes() * 2 == snap_f32.snap_alloc_bytes() &&
                        !snap_bf16.has_snap_ovf_buf(),
                    "--snap-dtype bf16 did not halve snapshot allocation");

            BatchMtpGateEngine::Config c_unsup16 = c_fp16;
            c_unsup16.can_snap16 = false;
            BatchMtpGateEngine snap_unsup16(c_unsup16);
            require(snap_unsup16.actual_snap_dtype() == strata::poly::SnapDtype::kF32 &&
                        snap_unsup16.snap_alloc_bytes() == snap_f32.snap_alloc_bytes(),
                    "unsupported architecture did not fall back --snap-dtype fp16 to f32");

            // Adaptive --batch-mtp auto gate: preconditions, hysteresis cooldown, 64-step re-probe, and CPU ratio
            BatchMtpGateEngine::Config c_auto = c_f32;
            c_auto.batch_mtp_mode = strata::poly::BatchMtpMode::kAuto;
            c_auto.batch_mtp_max_seqs = 2;
            c_auto.batch_mtp_min_hit = 0.60f;
            c_auto.defer_rank = -1;
            BatchMtpGateEngine gate(c_auto);
            gate.set_all_cached_for_test(true);
            require(gate.test_should_draft(4),
                    "--batch-mtp auto with all_cached() did not allow drafting regardless of defer_rank/active_seqs");

            gate.set_all_cached_for_test(false);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto partial-cache with defer_rank=-1 unexpectedly allowed drafting");
            gate.set_defer_rank_for_test(0);
            require(gate.test_should_draft(2),
                    "--batch-mtp auto partial-cache with defer_rank=0 and active_seqs=2 should start ON");
            require(!gate.test_should_draft(3),
                    "--batch-mtp auto partial-cache with active_seqs=3 > max_seqs=2 did not skip drafting");
            require(gate.test_should_draft(2),
                    "transient active_seqs > max_seqs unexpectedly latched gate OFF when returning to active_seqs=2");

            // Low VRAM hit rate trips gate OFF after warmup, holds 8 steps, then recovers when hit_ema >= 0.60
            for (int i = 0; i < 12; ++i) gate.test_record_step(/*d_gpu=*/30, /*d_cpu=*/70, /*d_cpu_ms=*/20.0, 100.0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF on sustained low VRAM hit rate (< 0.55)");
            for (int i = 0; i < 20; ++i) gate.test_record_step(/*d_gpu=*/90, /*d_cpu=*/10, /*d_cpu_ms=*/5.0, 100.0);
            for (int h = 0; h < 8; ++h)
                require(!gate.test_should_draft(2), "--batch-mtp auto did not honor 8-step hysteresis cooldown");
            require(gate.test_should_draft(2),
                    "--batch-mtp auto did not recover ON once hit_ema >= min_hit after cooldown");
            for (int h = 0; h < 8; ++h) require(gate.test_should_draft(2), "ON cooldown unexpectedly flipped OFF");

            // Low acceptance rate trips gate OFF, triggers 1-step re-probe on step 64, and recovers on good probe
            for (int i = 0; i < 12; ++i) gate.test_record_accept(2, 0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF on sustained low acceptance (< 0.25)");
            for (int h = 0; h < 8; ++h) require(!gate.test_should_draft(2), "OFF cooldown did not hold");
            for (int s_off = 0; s_off < 63; ++s_off)
                require(!gate.test_should_draft(2), "re-probe fired too early before 64 skipped steps");
            require(gate.test_should_draft(2), "--batch-mtp auto did not fire 1-step re-probe on step 64");
            gate.test_record_accept(2, 2);
            require(gate.test_should_draft(2), "--batch-mtp auto did not recover ON after successful re-probe");
            for (int h = 0; h < 8; ++h) require(gate.test_should_draft(2), "ON cooldown after re-probe failed");

            // Healthy high-overlap CPU ratio (~0.88-0.91 under Metal bell_defer_) must NOT false-trip gate OFF.
            for (int i = 0; i < 25; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/90.0, 100.0);
            require(gate.test_should_draft(2),
                    "--batch-mtp auto falsely tripped OFF on healthy 0.90 overlapped CPU ratio");

            // Saturated CPU bottleneck ratio (> 0.94) trips gate OFF even with good hit/accept, recovers below 0.88
            for (int i = 0; i < 30; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/98.0, 100.0);
            require(!gate.test_should_draft(2),
                    "--batch-mtp auto did not turn OFF when cpu_ratio_ema > 0.94");
            for (int i = 0; i < 30; ++i) gate.test_record_step(/*d_gpu=*/75, /*d_cpu=*/25, /*d_cpu_ms=*/40.0, 100.0);
            for (int h = 0; h < 8; ++h) require(!gate.test_should_draft(2), "CPU-ratio OFF cooldown failed");
            require(gate.test_should_draft(2),
                    "--batch-mtp auto did not recover ON when cpu_ratio_ema dropped below 0.88");
        }
        }
        if constexpr (!strata::poly::metal_bell::kHasNativeBell<g::Stream>) {
            std::puts("Metal draft doorbell tests: SKIP (native Metal bell API not available)");
        } else {
            // Track R4-2: 1-slot Metal Doorbell in draft_step() for partial VRAM cache (il = n_layer_).
            struct EnvGuard {
                const char* key;
                std::optional<std::string> prev;
                explicit EnvGuard(const char* k) : key(k) {
                    if (const char* v = std::getenv(k)) prev = std::string(v);
                }
                ~EnvGuard() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            EnvGuard g_bell("STRATA_METAL_BELL"), g_force("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");

            auto vec_close = [](const std::vector<float>& a, const std::vector<float>& b, float tol) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i)
                    if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::fabs(a[i] - b[i]) > tol) return false;
                return true;
            };

            DraftBellEngine eng;
            // 1) 0 misses, partial misses (4/8), and all 8 misses: parity vs STRATA_METAL_BELL=0 + stats/use/recent.
            for (const int n_cold : {0, 4, 8}) {
                eng.set_draft_misses(n_cold);
                setenv("STRATA_METAL_BELL", "0", 1);
                eng.reset_counters();
                float p_ref = 0.f;
                const int32_t tok_ref = eng.draft(5, 0, &p_ref);
                require(!eng.last_used_bell && eng.bell_state_clean(),
                        "STRATA_METAL_BELL=0 unexpectedly used draft doorbell");
                const auto logits_ref = eng.read_logits();

                unsetenv("STRATA_METAL_BELL");
                eng.reset_counters();
                float p_bell = 0.f;
                const int32_t tok_bell = eng.draft(5, 0, &p_bell);
                require(eng.last_used_bell && eng.bell_state_clean(),
                        "1-slot draft doorbell did not run or left bell state dirty");
                const auto logits_bell = eng.read_logits();
                require(vec_close(logits_bell, logits_ref, 1e-4f),
                        "1-slot draft doorbell logits diverged from synchronous moe() reference");
                require(tok_bell == tok_ref && std::fabs(p_bell - p_ref) < 1e-4f,
                        "1-slot draft doorbell token/prob diverged from synchronous moe() reference");
                require(eng.stats().gpu_experts == (DraftBellEngine::kUsed - n_cold) &&
                            eng.stats().cpu_experts == n_cold && eng.stats().deferred_experts == 0,
                        "1-slot draft doorbell expert stats mismatch");
                require(eng.all_trunk_use_zero(), "draft doorbell touched trunk use_/recent_ entries");
                const int n_cached = DraftBellEngine::kUsed - n_cold;
                for (int e = 0; e < DraftBellEngine::kExperts; ++e) {
                    const bool picked = (e < n_cached) || (e >= 8 && e < 8 + n_cold);
                    require(eng.use_at(DraftBellEngine::kDraftLayer, e) == (picked ? 1 : 0) &&
                                eng.recent_at(DraftBellEngine::kDraftLayer, e) == (picked ? 1.f : 0.f),
                            "draft doorbell il=n_layer_ use_/recent_ accounting mismatch");
                }
            }

            // 2) Chained multi-step draft(i = 0, 1, 2): skips pre-sync on i > 0 cleanly and matches BELL=0.
            int32_t ref_chain[3] = {}, bell_chain[3] = {};
            float ref_p[3] = {}, bell_p[3] = {};
            std::vector<float> ref_l[3], bell_l[3];
            const int chain_misses[3] = {0, 4, 8};

            setenv("STRATA_METAL_BELL", "0", 1);
            int32_t cur_tok = 3;
            for (int step = 0; step < 3; ++step) {
                eng.set_draft_misses(chain_misses[step]);
                cur_tok = eng.draft(cur_tok, step, &ref_p[step]);
                ref_chain[step] = cur_tok;
                ref_l[step] = eng.read_logits();
            }

            unsetenv("STRATA_METAL_BELL");
            eng.reset_counters();
            cur_tok = 3;
            for (int step = 0; step < 3; ++step) {
                eng.set_draft_misses(chain_misses[step]);
                cur_tok = eng.draft(cur_tok, step, &bell_p[step]);
                bell_chain[step] = cur_tok;
                bell_l[step] = eng.read_logits();
                require(eng.last_used_bell && eng.bell_state_clean(),
                        "chained draft doorbell step failed or left dirty bell state");
                require(vec_close(bell_l[step], ref_l[step], 1e-4f) &&
                            bell_chain[step] == ref_chain[step] &&
                            std::fabs(bell_p[step] - ref_p[step]) < 1e-4f,
                        "chained draft doorbell step diverged from reference");
            }
            require(eng.ahead_pos() == 0 && eng.ahead_tok() == 3,
                    "chained draft did not preserve i==0 ahead_pos_/ahead_tok_");
            require(eng.stats().gpu_experts == 12 && eng.stats().cpu_experts == 12,
                    "chained 3-step draft doorbell cumulative expert stats mismatch");

            // 3) Under-sized use_/recent_ (n_layer_ * n_expert_ only): il = n_layer_ bounds check prevents OOB write.
            eng.shrink_use_and_recent_to_trunk();
            eng.set_draft_misses(4);
            float p_oob = 0.f;
            const int32_t tok_oob = eng.draft(3, 0, &p_oob);
            require(eng.last_used_bell && eng.bell_state_clean() && eng.all_trunk_use_zero(),
                    "under-sized use_/recent_ bounds check failed on il=n_layer_");
            require(std::isfinite(p_oob) && tok_oob >= 0 && tok_oob < DraftBellEngine::kVocab,
                    "under-sized use_/recent_ draft produced invalid token/prob");
            eng.restore_use_and_recent_full();

            // 4) metal_bell_ring_layer() failure fallback: falls back cleanly to moe() with matching output.
            eng.set_draft_misses(4);
            setenv("STRATA_METAL_BELL", "0", 1);
            float p_fb_ref = 0.f;
            const int32_t tok_fb_ref = eng.draft(7, 0, &p_fb_ref);
            const auto logits_fb_ref = eng.read_logits();

            unsetenv("STRATA_METAL_BELL");
            eng.reset_draft_card();
            eng.fail_route_card = true;
            float p_fb = 0.f;
            const int32_t tok_fb = eng.draft(7, 0, &p_fb);
            require(!eng.last_used_bell && eng.bell_state_clean() && eng.draft_card_state() == 0,
                    "metal_bell_ring_layer failure did not fall back cleanly");
            require(vec_close(eng.read_logits(), logits_fb_ref, 1e-4f) && tok_fb == tok_fb_ref,
                    "metal_bell_ring_layer fallback output diverged from reference");
            eng.fail_route_card = false;
            eng.reset_draft_card();

            // 5) Exception-safety: throw after draft_bell_pending_=true and bell_record_wait(2), before bell_serve().
            //    DraftBellOff must call bell_unwind() so GPU never deadlocks, and subsequent draft() must succeed!
            eng.set_draft_misses(4);
            eng.throw_after_moe_card = true;
            bool caught = false;
            try {
                float p_err = 0.f;
                (void) eng.draft(7, 0, &p_err);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            eng.throw_after_moe_card = false;
            require(caught && eng.bell_state_clean(),
                    "exception before bell_serve() did not unwind draft doorbell cleanly");

            // Immediate normal draft() after unwind verifies shared event monotonicity and parity.
            float p_after = 0.f;
            const int32_t tok_after = eng.draft(7, 0, &p_after);
            require(eng.last_used_bell && eng.bell_state_clean(),
                    "draft doorbell did not recover cleanly after bell_unwind()");
            require(vec_close(eng.read_logits(), logits_fb_ref, 1e-4f) && tok_after == tok_fb_ref,
                    "post-unwind draft doorbell output diverged from reference");
        }
        // Calm-swap 6.5 GiB ceiling, overflow-safe swap growth, rekeep/pool_reseed alignment,
        // bounded pool_reseed fill budget, and opt-in --swap-adaptive trade throttling.
        {
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            constexpr uint64_t total16 = 16 * kGiB;
            constexpr uint64_t calm_ceil = (uint64_t(13) << 29);   // 6.5 GiB
            const size_t cap16 = size_t((total16 / 100) * 48 + ((total16 % 100) * 48) / 100);

            // 1. metal_small_ram_avail_from_vm: calm swap < 6.5 GiB allows reclaimable; >= 6.5 GiB or wired+comp > 65% falls back.
            const auto v_calm = MemoryEngine::eval_small_ram_vm(800 * kMiB, total16, 2 * kGiB, 5 * kGiB, 2 * kGiB, calm_ceil - kMiB);
            require(v_calm && *v_calm == 5 * kGiB, "calm swap < 6.5 GiB should use reclaimable host avail");
            const auto v_ceil = MemoryEngine::eval_small_ram_vm(800 * kMiB, total16, 2 * kGiB, 5 * kGiB, 2 * kGiB, calm_ceil);
            require(v_ceil && *v_ceil == 800 * kMiB, "swap >= 6.5 GiB must fall back to conservative file-backed avail");
            const auto v_comp = MemoryEngine::eval_small_ram_vm(800 * kMiB, total16, 3 * kGiB, 5 * kGiB, 8 * kGiB, 0);
            require(v_comp && *v_comp == 800 * kMiB, "wired + compressor > 65% must fall back to file-backed avail");

            // 2. metal_small_ram_cap_for: calm static swap in [4, 6.5) GiB trims gently (<= 768 MiB); mild growing swap
            //    below calm ceiling stays bounded at <= 1 GiB; severe swapout thrash or swap >= 6.5 GiB trims -2 GiB.
            require(MemoryEngine::eval_small_ram_cap_for(total16, 3 * kGiB, false) == cap16, "swap < 4 GiB should keep 48% cap");
            require(MemoryEngine::eval_small_ram_cap_for(total16, 5 * kGiB, false) == cap16 - 512 * kMiB, "calm 5 GiB swap should trim 512 MiB");
            require(MemoryEngine::eval_small_ram_cap_for(total16, calm_ceil - 1, false) == cap16 - 768 * kMiB, "calm 6.5 GiB - 1 swap should cap trim at 768 MiB");
            require(MemoryEngine::eval_small_ram_cap_for(total16, calm_ceil, false) == cap16 - 2 * kGiB, "swap == 6.5 GiB must enforce aggressive -2 GiB trim");
            require(MemoryEngine::eval_small_ram_cap_for(total16, 5 * kGiB, true, 0, false) == cap16 - 1024 * kMiB,
                    "mild growing 5 GiB swap below calm ceiling should apply bounded -1 GiB trim");
            require(MemoryEngine::eval_small_ram_cap_for(total16, 5 * kGiB, true, 0, true) == cap16 - 2 * kGiB,
                    "severe swapout thrash at 5 GiB swap must enforce aggressive -2 GiB trim");

            // 3. Overflow-safe metal_swap_is_growing().
            const MemoryEngine::MetalVmStats vm_flat{2 * kGiB, 2 * kGiB, 5 * kGiB, 5 * kGiB, true};
            require(!MemoryEngine::eval_swap_is_growing(vm_flat, 5 * kGiB, 5 * kGiB), "flat swap is not growing");
            require(!MemoryEngine::eval_swap_is_growing(vm_flat, 5 * kGiB + 100 * kMiB, 5 * kGiB), "falling swap is not growing");
            const MemoryEngine::MetalVmStats vm_jump{2 * kGiB, 2 * kGiB, 5 * kGiB, 5 * kGiB + 33 * kMiB, true};
            require(MemoryEngine::eval_swap_is_growing(vm_jump, 5 * kGiB, 5 * kGiB), "jump > 32 MiB must report growing");
            const MemoryEngine::MetalVmStats vm_creep{2 * kGiB, 2 * kGiB, 5 * kGiB, 5 * kGiB + 129 * kMiB, true};
            require(MemoryEngine::eval_swap_is_growing(vm_creep, 5 * kGiB + 120 * kMiB, 5 * kGiB), "creep > 128 MiB above low must report growing");
            const MemoryEngine::MetalVmStats vm_ovf{2 * kGiB, 2 * kGiB, 5 * kGiB, UINT64_MAX - 16, true};
            require(!MemoryEngine::eval_swap_is_growing(vm_ovf, UINT64_MAX - 8, UINT64_MAX - 8), "overflow-safe swap growth check must not wrap");

            // 4. metal_pool_reseed_allowed() + rekeep()/pool_reseed() alignment & bounded fill budget.
            const char* reason = nullptr;
            require(MemoryEngine::eval_pool_reseed_allowed(false, 2 * kGiB, 1280 * kMiB, total16, vm_flat, 5 * kGiB, 5 * kGiB, &reason) && !reason,
                    "calm 5 GiB swap with healthy RAM must allow pool_reseed");
            require(!MemoryEngine::eval_pool_reseed_allowed(true, 2 * kGiB, 1280 * kMiB, total16, vm_flat, 5 * kGiB, 5 * kGiB, &reason) &&
                    std::strcmp(reason, "rekeep-shrunk") == 0, "rekeep-shrunk must deny pool_reseed");
            require(!MemoryEngine::eval_pool_reseed_allowed(false, 900 * kMiB, 1280 * kMiB, total16, vm_flat, 5 * kGiB, 5 * kGiB, &reason) &&
                    std::strcmp(reason, "low-ram") == 0, "low-ram must deny pool_reseed");
            require(!MemoryEngine::eval_pool_reseed_allowed(false, 2 * kGiB, 1280 * kMiB, total16, vm_jump, 5 * kGiB, 5 * kGiB, &reason) &&
                    std::strcmp(reason, "swap-growing") == 0, "swap-growing must deny pool_reseed");
            const MemoryEngine::MetalVmStats vm_ceil{2 * kGiB, 2 * kGiB, 5 * kGiB, calm_ceil, true};
            require(!MemoryEngine::eval_pool_reseed_allowed(false, 2 * kGiB, 1280 * kMiB, total16, vm_ceil, calm_ceil, calm_ceil, &reason) &&
                    std::strcmp(reason, "swap>=6.5GiB") == 0, "swap >= 6.5 GiB must deny pool_reseed");

            // rekeep() + pool_reseed() end-to-end: calm 5.5 GiB swap allowed; wired+comp > 65% denied; backoff propagates; baseline untouched.
            MemoryEngine rs;
            rs.total_ram = total16;
            rs.set_reseed_fixture(1280 * kMiB, 4096);
            rs.set_swap_baseline(5500 * kMiB, 5500 * kMiB);
            rs.small_host = 4000 * kMiB;
            rs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 5500 * kMiB, true};
            rs.call_rekeep();
            require(!rs.rekeep_backed_off_flag(), "rekeep() must allow calm 5.5 GiB swap");
            require(rs.swap_prev() == 5500 * kMiB && rs.swap_low() == 5500 * kMiB, "rekeep() must not mutate swap baseline");

            rs.set_reseed_fixture(1280 * kMiB, 4096);
            rs.mock_vm_stats = {2500 * kMiB, 8500 * kMiB, 5 * kGiB, 0, true};
            rs.call_rekeep();
            require(rs.rekeep_backed_off_flag(), "rekeep() must back off when wired + comp > 65%");
            rs.call_pool_reseed();
            require(rs.reseed_skips() == 1 && rs.current_prompt_rows() == 0, "pool_reseed() must skip after rekeep() backoff");

            // Bounded fill budget: 4 slots x 1 MiB, floor = 1280 MiB, small_host = 1282 MiB -> fills == 2 (2 MiB).
            MemoryEngine bf;
            bf.total_ram = total16;
            bf.setup_bounded_reseed_pool(1280 * kMiB, 4, size_t(1) << 20);
            bf.host = 850 * kMiB;
            bf.small_host = 1282 * kMiB;
            bf.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 5500 * kMiB, true};
            bf.call_pool_reseed();
            require(bf.reseed_skips() == 0, "bounded calm-swap pool_reseed() must not skip");
            require(bf.last_reseed_fills() == 2 && bf.last_reseed_bytes() == (size_t(2) << 20),
                    "pool_reseed() must cap fill bytes so avail - fill_bytes >= host_min_free_bytes_");

            // 4b. metal_mind_memory(): blocks growth under growing swap, swap >= 6.5 GiB, or wired+comp > 65%;
            //     allows calm static mid-swap [2, 6.5) GiB recovery on 2nd non-growing sample; allows clean (< 2 GiB)
            //     severe-underfill recovery on 1st sample; applies severe-swap ceiling (>= 6.5 GiB); shrinks immediately at target == 0.
            {
                MemoryEngine sw;
                sw.total_ram = total16;
                sw.policy_fixture();
                const size_t dense_b = 2200 * kMiB;
                sw.set_cache_bytes(3000 * kMiB);
                sw.mock_metal_used = dense_b + 3000 * kMiB;
                sw.host = 8 * kGiB;
                sw.small_host = 8 * kGiB;

                // Actively growing swap (+64 MiB/sample in [2, 6.5) GiB): growth MUST be blocked!
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2048 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "1st mid-swap sample must wait for calm confirmation");
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2112 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap jumped +64 MiB");
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 2240 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap crept upward");

                // Heavy swap (>= 6.5 GiB) even when flat: growth MUST be blocked!
                sw.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, calm_ceil, true};
                require(!sw.mind() && !sw.mind() && !sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while swap >= 6.5 GiB");

                // Under wired + compressor > 65% (even with 0 swap): growth MUST be blocked!
                const uint64_t limit65 = (total16 / 100) * 65 + ((total16 % 100) * 65) / 100;
                sw.mock_vm_stats = {3 * kGiB, (limit65 - 3 * kGiB) + 1, 8 * kGiB, 0, true};
                require(!sw.mind() && !sw.mind() && !sw.mind() && sw.resizes == 0,
                        "metal_mind_memory() grew cache while wired + compressor > 65% RAM");

                // Calm static mid-swap (3.5 GiB flat, wired+comp <= 65%): recovers by damped 1 GiB step on 2nd calm sample.
                sw.set_swap_baseline(3500 * kMiB, 3500 * kMiB);
                sw.mock_vm_stats = {2500 * kMiB, 1000 * kMiB, 8 * kGiB, 3500 * kMiB, true};
                require(!sw.mind() && sw.resizes == 0,
                        "calm static mid-swap must require 2 consecutive samples before growing");
                require(sw.mind() && sw.resizes == 1 &&
                            sw.resized_to == 3000 * kMiB + strata::poly::kMetalMaxGrowStepBytes,
                        "calm static mid-swap did not recover in damped 1 GiB step on 2nd consecutive non-growing sample");

                // Clean 16 GiB Mac (swap < 2 GiB, wired + compressor <= 65%): still requires 2 calm samples & damped step.
                sw.set_cache_bytes(3000 * kMiB);
                sw.mock_metal_used = dense_b + 3000 * kMiB;
                sw.mock_vm_stats = {2500 * kMiB, 1000 * kMiB, 8 * kGiB, 512 * kMiB, true};
                require(!sw.mind() && sw.resizes == 1,
                        "16 GiB Mac must require 2 calm samples even at low swap");
                require(sw.mind() && sw.resizes == 2 &&
                            sw.resized_to == 3000 * kMiB + strata::poly::kMetalMaxGrowStepBytes,
                        "clean 16 GiB Mac did not recover expert cache by damped 1 GiB step after pressure cleared");

                // Severe swap (7.5 GiB, pressure unknown -> calm ceiling 6.5 GiB): trims cap by 2 GiB -> shrinks once.
                sw.set_cache_bytes(cap16 - dense_b);
                sw.mock_metal_used = cap16;
                sw.mock_vm_stats = {2500 * kMiB, 6500 * kMiB, 8 * kGiB, 7500 * kMiB, true};
                const size_t expect_sw_target = (cap16 - 2 * kGiB) - dense_b;
                require(sw.mind() && sw.resizes == 3 && sw.resized_to == expect_sw_target,
                        "severe 7.5 GiB swap did not trim working-set cap smoothly");

                // Target == 0 always shrinks immediately even if held < 512 MiB!
                sw.set_cache_bytes(100 * kMiB);
                sw.mock_metal_used = dense_b + 100 * kMiB;
                sw.small_host = 0;
                sw.host = 0;
                require(sw.mind() && sw.resizes == 4 && sw.resized_to == 0,
                        "target == 0 must shrink immediately even when held < 512 MiB");
            }

            // 5. adaptive_swap_trade_cap (--swap-adaptive): tiers, in_flight subtraction, overflow safety.
            require(MemoryEngine::eval_adaptive_swap_cap(16, 800 * kMiB, 1024 * kMiB, 0) == 0, "below floor must halt swaps");
            require(MemoryEngine::eval_adaptive_swap_cap(16, 1200 * kMiB, 1024 * kMiB, 0) == 2, "below soft_mid must cap at 2");
            require(MemoryEngine::eval_adaptive_swap_cap(16, 1200 * kMiB, 1024 * kMiB, 1) == 1, "in_flight must subtract from cap");
            require(MemoryEngine::eval_adaptive_swap_cap(16, 2000 * kMiB, 1024 * kMiB, 0) == 6, "below soft_hi must cap at 6");
            require(MemoryEngine::eval_adaptive_swap_cap(16, 4096 * kMiB, 1024 * kMiB, 0) == 16, "above soft_hi keeps base_cap");
            require(MemoryEngine::eval_adaptive_swap_cap(16, std::nullopt, 1024 * kMiB, 0) == 8, "unknown avail caps at 8");
            require(MemoryEngine::eval_adaptive_swap_cap(16, 4096 * kMiB, UINT64_MAX - 10, 0) == 0, "overflow-safe min_free must not wrap");

            // 6. Pressure-aware static-swap budgeting on <= 24 GiB Metal Macs (XNU pressure_level + swapout thrash).
            //    NORMAL (1) and steady-state WARN (2) share the 12 GiB calm ceiling when vm.valid && !swap_growing;
            //    CRITICAL (4) is an immediate emergency even when !vm.valid; !vm.valid under 1/2 fails closed to 6.5 GiB.
            {
                constexpr uint64_t swap_8_5g = uint64_t(17) << 29;   // 8.5 GiB
                constexpr uint64_t swap_12g = uint64_t(12) << 30;    // 12 GiB

                // 6a. metal_small_ram_avail_from_vm with pressure_level.
                for (const uint32_t calm_lvl : {1u, 2u}) {
                    const auto p_calm_85 = MemoryEngine::eval_small_ram_vm(
                        800 * kMiB, total16, 2 * kGiB, 5 * kGiB, 2 * kGiB, swap_8_5g, calm_lvl);
                    require(p_calm_85 && *p_calm_85 == 5 * kGiB,
                            "NORMAL/WARN pressure with 8.5 GiB calm swap and healthy wired+comp should return reclaimable");
                    const auto p_calm_12 = MemoryEngine::eval_small_ram_vm(
                        800 * kMiB, total16, 2 * kGiB, 5 * kGiB, 2 * kGiB, swap_12g, calm_lvl);
                    require(p_calm_12 && *p_calm_12 == 800 * kMiB,
                            "NORMAL/WARN pressure with 12 GiB swap must fall back to conservative file-backed avail");
                }
                for (const uint64_t low_sw : {uint64_t(0), 2 * kGiB}) {
                    const auto p_crit = MemoryEngine::eval_small_ram_vm(
                        800 * kMiB, total16, 2 * kGiB, 5 * kGiB, 2 * kGiB, low_sw, /*pressure_level=*/4);
                    require(p_crit && *p_crit == 800 * kMiB,
                            "CRITICAL pressure must fall back to conservative file-backed avail even at low swap");
                }

                // 6b. metal_small_ram_cap_for with pressure_level.
                for (const uint32_t calm_lvl : {1u, 2u}) {
                    require(MemoryEngine::eval_small_ram_cap_for(total16, 2 * kGiB, false, calm_lvl) == cap16,
                            "NORMAL/WARN pressure at 2 GiB calm swap should keep full 48% cap");
                    require(MemoryEngine::eval_small_ram_cap_for(total16, swap_8_5g, false, calm_lvl) == cap16 - 1024 * kMiB,
                            "NORMAL/WARN pressure with calm 8.5 GiB swap should trim gently by 1024 MiB");
                    require(MemoryEngine::eval_small_ram_cap_for(total16, swap_12g, false, calm_lvl) == cap16 - 2 * kGiB,
                            "NORMAL/WARN pressure with 12 GiB swap must enforce aggressive -2 GiB trim");
                    require(MemoryEngine::eval_small_ram_cap_for(total16, swap_8_5g, true, calm_lvl, false) ==
                                cap16 - 1024 * kMiB,
                            "NORMAL/WARN pressure with mild swap_growing below 12 GiB must stay bounded at -1 GiB");
                    require(MemoryEngine::eval_small_ram_cap_for(total16, swap_8_5g, true, calm_lvl, true) ==
                                cap16 - 2 * kGiB,
                            "NORMAL/WARN pressure with severe swapout thrash must enforce aggressive -2 GiB trim");
                }
                require(MemoryEngine::eval_small_ram_cap_for(total16, 0, false, 4) == cap16 - 1 * kGiB,
                        "CRITICAL pressure at 0 swap must trim by 1 GiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 2 * kGiB, false, 4) == cap16 - 1 * kGiB,
                        "CRITICAL pressure at 2 GiB swap must trim by 1 GiB");
                require(MemoryEngine::eval_small_ram_cap_for(total16, 5 * kGiB, false, 4) == cap16 - 2 * kGiB,
                        "CRITICAL pressure at 5 GiB swap must trim by 2 GiB");

                // metal_small_ram_cap() honors vm.pressure_level (1 or 2 -> gentle -1 GiB when valid; 4 -> emergency).
                MemoryEngine cap_eng;
                cap_eng.total_ram = total16;
                for (const uint32_t calm_lvl : {1u, 2u}) {
                    cap_eng.mock_vm_stats = {2 * kGiB, 2 * kGiB, 5 * kGiB, swap_8_5g, true, calm_lvl, 0};
                    require(cap_eng.small_cap() == cap16 - 1024 * kMiB,
                            "metal_small_ram_cap() must use gentle -1 GiB trim for calm 8.5 GiB swap under NORMAL/WARN");
                }
                cap_eng.mock_vm_stats = {0, 0, 0, 2 * kGiB, /*valid=*/false, /*pressure_level=*/4, 0};
                require(cap_eng.small_cap() == cap16 - 1 * kGiB,
                        "metal_small_ram_cap() must trigger CRITICAL trim even when !vm.valid");

                // 6c. metal_swap_is_growing() active swapout_bytes thrash detection & overflow safety.
                const MemoryEngine::MetalVmStats vm_thrash{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, 8 * kGiB, true, 2, 500 * kMiB + 33 * kMiB};
                require(MemoryEngine::eval_swap_is_growing(vm_thrash, 8 * kGiB, 8 * kGiB, 500 * kMiB),
                        "WARN with flat 8 GiB swap +33 MiB swapout jump must detect thrashing");
                const MemoryEngine::MetalVmStats vm_mild_so{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, 8 * kGiB, true, 2, 500 * kMiB + 16 * kMiB};
                require(!MemoryEngine::eval_swap_is_growing(vm_mild_so, 8 * kGiB, 8 * kGiB, 500 * kMiB),
                        "flat 8 GiB swap with +16 MiB swapout must not trigger thrashing");
                const MemoryEngine::MetalVmStats vm_so_ovf{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, 8 * kGiB, true, 1, UINT64_MAX - 16};
                require(!MemoryEngine::eval_swap_is_growing(vm_so_ovf, 8 * kGiB, 8 * kGiB, UINT64_MAX - 8),
                        "overflow-safe swapout growth check must not wrap when prev > cur");
                require(!MemoryEngine::eval_swap_is_growing(vm_so_ovf, 8 * kGiB, 8 * kGiB, UINT64_MAX),
                        "unset prev_swapout (UINT64_MAX) must not trigger thrashing");

                // 6d. metal_pool_reseed_allowed() + rekeep()/pool_reseed() E2E under pressure_level & swapout.
                const char* preason = nullptr;
                for (const uint32_t calm_lvl : {1u, 2u}) {
                    const MemoryEngine::MetalVmStats vm_calm_85{
                        2 * kGiB, 2 * kGiB, 5 * kGiB, swap_8_5g, true, calm_lvl, 100 * kMiB};
                    require(MemoryEngine::eval_pool_reseed_allowed(
                                false, 2 * kGiB, 1280 * kMiB, total16, vm_calm_85, swap_8_5g, swap_8_5g,
                                &preason, 100 * kMiB) && !preason,
                            "NORMAL/WARN pressure + calm 8.5 GiB swap + flat swapout must allow pool_reseed");

                    const MemoryEngine::MetalVmStats vm_calm_12{
                        2 * kGiB, 2 * kGiB, 5 * kGiB, swap_12g, true, calm_lvl, 100 * kMiB};
                    require(!MemoryEngine::eval_pool_reseed_allowed(
                                false, 2 * kGiB, 1280 * kMiB, total16, vm_calm_12, swap_12g, swap_12g,
                                &preason, 100 * kMiB) && std::strcmp(preason, "swap>=12GiB") == 0,
                            "NORMAL/WARN pressure + 12 GiB swap must deny with swap>=12GiB");

                    // !vm.valid with pressure_level == 1 or 2 must fail closed to 6.5 GiB ceiling.
                    const MemoryEngine::MetalVmStats vm_calm_invalid{
                        0, 0, 0, swap_8_5g, /*valid=*/false, calm_lvl, 0};
                    require(!MemoryEngine::eval_pool_reseed_allowed(
                                false, 2 * kGiB, 1280 * kMiB, total16, vm_calm_invalid, swap_8_5g, swap_8_5g,
                                &preason, 0) && std::strcmp(preason, "swap>=6.5GiB") == 0,
                            "NORMAL/WARN pressure with !vm.valid must stay at conservative 6.5 GiB ceiling (deny 8.5 GiB)");
                    cap_eng.mock_vm_stats = vm_calm_invalid;
                    require(cap_eng.small_cap() == cap16 - 2 * kGiB,
                            "metal_small_ram_cap() must fail closed to -2 GiB trim when !vm.valid under NORMAL/WARN");
                }

                // CRITICAL (4) denies with vm-pressure whether vm.valid is true or false.
                const MemoryEngine::MetalVmStats vm_crit_reseed{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, 2 * kGiB, true, 4, 100 * kMiB};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_crit_reseed, 2 * kGiB, 2 * kGiB,
                            &preason, 100 * kMiB) && std::strcmp(preason, "vm-pressure") == 0,
                        "CRITICAL pressure must deny with vm-pressure");

                const MemoryEngine::MetalVmStats vm_crit_invalid{
                    0, 0, 0, 0, /*valid=*/false, /*pressure_level=*/4, 0};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_crit_invalid, 0, 0,
                            &preason, 0) && std::strcmp(preason, "vm-pressure") == 0,
                        "CRITICAL pressure with !vm.valid must still deny with vm-pressure");

                // WARN (2) WITH mild swapout_bytes jump (+33 MiB):
                // in_place=false denies with swap-growing; in_place=true allows (0 bytes new heap),
                // while CRITICAL, low-ram, rekeep_backed_off, swap>=12GiB, wired+comp>65%, and severe swapout (>128 MiB) still deny!
                const MemoryEngine::MetalVmStats vm_warn_so_jump{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, swap_8_5g, true, 2, 133 * kMiB};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_so_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/false) && std::strcmp(preason, "swap-growing") == 0,
                        "in_place=false: WARN + flat 8.5 GiB swap + swapout jump > 32 MiB must deny with swap-growing");
                require(MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_so_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && !preason,
                        "in_place=true: mild swapout jump (+33 MiB) under non-critical pressure & healthy RAM must allow");
                // Mild swap_used jump (+48 MiB) below calm ceiling: denied when in_place=false, allowed when in_place=true.
                const MemoryEngine::MetalVmStats vm_warn_swap_jump{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, swap_8_5g + 48 * kMiB, true, 2, 100 * kMiB};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_swap_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/false) && std::strcmp(preason, "swap-growing") == 0,
                        "in_place=false: swap_used jump (+48 MiB) must deny with swap-growing");
                require(MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_swap_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && !preason,
                        "in_place=true: mild swap_used jump (+48 MiB) below calm ceiling must allow");
                // in_place=true MUST still block on rekeep_backed_off, low-ram, CRITICAL, swap>=12GiB, and severe swapout (>128 MiB).
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            true, 2 * kGiB, 1280 * kMiB, total16, vm_warn_so_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && std::strcmp(preason, "rekeep-shrunk") == 0,
                        "in_place=true must still block when rekeep_backed_off");
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 900 * kMiB, 1280 * kMiB, total16, vm_warn_so_jump, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && std::strcmp(preason, "low-ram") == 0,
                        "in_place=true must still block when avail < host_min_free_bytes");
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_crit_reseed, 2 * kGiB, 2 * kGiB,
                            &preason, 100 * kMiB, /*in_place=*/true) && std::strcmp(preason, "vm-pressure") == 0,
                        "in_place=true must still block under CRITICAL pressure");
                const MemoryEngine::MetalVmStats vm_warn_12g_ip{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, swap_12g, true, 2, 133 * kMiB};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_12g_ip, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && std::strcmp(preason, "swap>=12GiB") == 0,
                        "in_place=true must still block when swap >= calm ceiling");
                const MemoryEngine::MetalVmStats vm_warn_severe_so{
                    2 * kGiB, 2 * kGiB, 5 * kGiB, swap_8_5g, true, 2, 230 * kMiB};
                require(!MemoryEngine::eval_pool_reseed_allowed(
                            false, 2 * kGiB, 1280 * kMiB, total16, vm_warn_severe_so, swap_8_5g, swap_8_5g,
                            &preason, 100 * kMiB, /*in_place=*/true) && std::strcmp(preason, "swap-growing") == 0,
                        "in_place=true must still block under severe swapout thrash (> 128 MiB)");

                // E2E rekeep() + pool_reseed(): calm 8.5 GiB under WARN (2) allows both and leaves baselines untouched.
                MemoryEngine prs;
                prs.total_ram = total16;
                prs.setup_bounded_reseed_pool(1280 * kMiB, 4, size_t(1) << 20);
                prs.set_swap_baseline(swap_8_5g, swap_8_5g, 100 * kMiB);
                prs.host = 850 * kMiB;
                prs.small_host = 4000 * kMiB;
                prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 100 * kMiB};
                prs.call_rekeep();
                require(!prs.rekeep_backed_off_flag(),
                        "rekeep() must allow calm 8.5 GiB swap under steady-state WARN pressure");
                require(prs.swap_prev() == swap_8_5g && prs.swap_low() == swap_8_5g &&
                            prs.swapout_prev() == 100 * kMiB,
                        "rekeep() must not mutate swap or swapout baseline");
                prs.call_pool_reseed();
                require(prs.reseed_skips() == 0 && prs.last_reseed_fills() == 4 &&
                            prs.swapout_prev() == 100 * kMiB,
                        "pool_reseed() must succeed under steady-state WARN calm 8.5 GiB swap and preserve swapout_prev");

                // E2E CRITICAL (4) pressure denies rekeep() and skips pool_reseed() (both via backoff and directly).
                prs.set_reseed_fixture(1280 * kMiB, 4096);
                prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, 2 * kGiB, true, 4, 100 * kMiB};
                prs.call_rekeep();
                require(prs.rekeep_backed_off_flag() && prs.swapout_prev() == 100 * kMiB,
                        "rekeep() must back off under CRITICAL pressure without mutating swapout_prev");
                prs.call_pool_reseed();
                require(prs.reseed_skips() == 1 && prs.swapout_prev() == 100 * kMiB,
                        "pool_reseed() must skip after CRITICAL rekeep() backoff");
                prs.set_reseed_fixture(1280 * kMiB, 4096);
                prs.call_pool_reseed();
                require(prs.reseed_skips() == 2 && prs.swapout_prev() == 100 * kMiB,
                        "pool_reseed() must directly skip under CRITICAL pressure without mutating swapout_prev");

                // E2E production sequence rekeep() -> pool_reseed() under WARN (2) + mild swapout (+33 MiB)
                // with allocated resident pool_ (pool_ != nullptr && pool_bytes_ > 0):
                // - pool_uncached_ = true: rekeep() passes in_place_only=true -> does NOT back off, pool_reseed() SUCCEEDS.
                // - pool_uncached_ = false: rekeep() backs off ("swap-growing", skips kept_ page faulting),
                //   but in-place pool_reseed() STILL SUCCEEDS (0-allocation slot overwrite)!
                prs.set_reseed_fixture(1280 * kMiB, 4096);
                prs.set_pool_uncached(true);
                prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 133 * kMiB};
                prs.call_rekeep();
                require(!prs.rekeep_backed_off_flag() && prs.swapout_prev() == 100 * kMiB,
                        "rekeep() with pool_uncached_ + resident pool_ must not falsely back off on mild +33 MiB swapout");
                prs.call_pool_reseed();
                require(prs.reseed_skips() == 2 && prs.swapout_prev() == 100 * kMiB,
                        "production rekeep()->pool_reseed() (pool_uncached_=true) must succeed on mild +33 MiB swapout");

                prs.set_reseed_fixture(1280 * kMiB, 4096);
                prs.set_pool_uncached(false);
                prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 133 * kMiB};
                prs.call_rekeep();
                require(prs.rekeep_backed_off_flag() && prs.rekeep_backoff_reason() &&
                            std::strcmp(prs.rekeep_backoff_reason(), "swap-growing") == 0 &&
                            prs.swapout_prev() == 100 * kMiB,
                        "rekeep() with !pool_uncached_ must back off with swap-growing to avoid kept_ page faults");
                prs.call_pool_reseed();
                require(prs.reseed_skips() == 2 && prs.swapout_prev() == 100 * kMiB,
                        "production rekeep()->pool_reseed() (pool_uncached_=false, resident pool_) must still succeed in-place on mild +33 MiB swapout");

                // E2E production sequence rekeep() -> pool_reseed() under severe +130 MiB swapout (> 128 MiB thrash):
                // BOTH pool_uncached_=true and pool_uncached_=false MUST back off in rekeep() AND skip pool_reseed()!
                for (bool uncached_mode : {true, false}) {
                    const uint64_t skips_before = prs.reseed_skips();
                    prs.set_reseed_fixture(1280 * kMiB, 4096);
                    prs.set_pool_uncached(uncached_mode);
                    prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 230 * kMiB};
                    prs.call_rekeep();
                    require(prs.rekeep_backed_off_flag() && prs.swapout_prev() == 100 * kMiB,
                            "rekeep() must back off under severe +130 MiB swapout thrash (> 128 MiB)");
                    prs.call_pool_reseed();
                    require(prs.reseed_skips() == skips_before + 1 && prs.swapout_prev() == 100 * kMiB,
                            "production rekeep()->pool_reseed() must skip under severe +130 MiB swapout thrash");
                }

                // E2E production sequence rekeep() -> pool_reseed() under low-ram (avail < floor):
                // rekeep() backs off with low-ram AND pool_reseed() MUST skip even with resident pool_!
                {
                    const uint64_t skips_before = prs.reseed_skips();
                    prs.set_reseed_fixture(1280 * kMiB, 4096);
                    prs.set_pool_uncached(true);
                    prs.small_host = 512 * kMiB;
                    prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 100 * kMiB};
                    prs.call_rekeep();
                    require(prs.rekeep_backed_off_flag() && prs.rekeep_backoff_reason() &&
                                std::strcmp(prs.rekeep_backoff_reason(), "low-ram") == 0,
                            "rekeep() must back off with low-ram when avail < floor");
                    prs.call_pool_reseed();
                    require(prs.reseed_skips() == skips_before + 1,
                            "production rekeep()->pool_reseed() must skip under low-ram even with resident pool_");
                    prs.small_host = 4000 * kMiB;
                }

                // STRATA_METAL_POOL_RESEED_INPLACE=0 rollback (16 GiB) and >18 GiB default (24 GiB) both
                // preserve legacy backoff + skip on mild +33 MiB swapout; =1 explicitly opts in on 24 GiB.
                {
                    const uint64_t skips_before = prs.reseed_skips();
                    prs.set_reseed_fixture(1280 * kMiB, 4096);
                    prs.set_pool_uncached(true);
                    prs.set_pool_reseed_inplace_env(0);
                    prs.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, swap_8_5g, true, 2, 133 * kMiB};
                    prs.call_rekeep();
                    require(prs.rekeep_backed_off_flag(), "STRATA_METAL_POOL_RESEED_INPLACE=0 must back off in rekeep()");
                    prs.call_pool_reseed();
                    require(prs.reseed_skips() == skips_before + 1,
                            "STRATA_METAL_POOL_RESEED_INPLACE=0 must skip pool_reseed() on mild swapout");

                    prs.set_reseed_fixture(1280 * kMiB, 4096);
                    prs.set_pool_uncached(true);
                    prs.total_ram = uint64_t(24) << 30;
                    prs.set_pool_reseed_inplace_env(-1);
                    prs.call_rekeep();
                    require(prs.rekeep_backed_off_flag(), "24 GiB (>18 GiB whitelist) defaults in-place pool_reseed OFF");
                    prs.call_pool_reseed();
                    require(prs.reseed_skips() == skips_before + 2,
                            "24 GiB default must skip pool_reseed() on mild swapout");

                    prs.set_reseed_fixture(1280 * kMiB, 4096);
                    prs.set_pool_uncached(true);
                    prs.set_pool_reseed_inplace_env(1);
                    prs.call_rekeep();
                    require(!prs.rekeep_backed_off_flag(), "STRATA_METAL_POOL_RESEED_INPLACE=1 opts in on 24 GiB");
                    prs.call_pool_reseed();
                    require(prs.reseed_skips() == skips_before + 2,
                            "STRATA_METAL_POOL_RESEED_INPLACE=1 must succeed on 24 GiB under mild swapout");
                    prs.total_ram = total16;
                    prs.set_pool_reseed_inplace_env(-1);
                }

                // 6e. metal_mind_memory() under NORMAL/WARN 8.5 GiB calm swap vs CRITICAL pressure vs swapout jump.
                MemoryEngine pm;
                pm.total_ram = total16;
                pm.policy_fixture();
                const size_t dense_b = 2200 * kMiB;
                pm.set_cache_bytes(2000 * kMiB);
                pm.mock_metal_used = dense_b + 2000 * kMiB;
                pm.host = 8 * kGiB;
                pm.small_host = 8 * kGiB;
                pm.set_swap_baseline(swap_8_5g, swap_8_5g, 100 * kMiB);

                // Steady-state WARN (2) + 8.5 GiB calm static swap + flat swapout: recovers in damped 1 GiB step on 2nd calm sample.
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_8_5g, true, 2, 100 * kMiB};
                require(!pm.mind() && pm.resizes == 0,
                        "WARN 8.5 GiB calm swap must require 2 consecutive calm samples before growing");
                const size_t expect_step_target = 2000 * kMiB + strata::poly::kMetalMaxGrowStepBytes;
                require(pm.mind() && pm.resizes == 1 && pm.resized_to == expect_step_target,
                        "WARN 8.5 GiB calm swap did not recover cache by damped 1 GiB step");

                // NORMAL (1) + 8.5 GiB calm static swap also recovers smoothly.
                pm.set_cache_bytes(2000 * kMiB);
                pm.mock_metal_used = dense_b + 2000 * kMiB;
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_8_5g, true, 1, 100 * kMiB};
                require(!pm.mind() && pm.resizes == 1,
                        "NORMAL 8.5 GiB calm swap must require 2 consecutive calm samples before growing");
                require(pm.mind() && pm.resizes == 2 && pm.resized_to == expect_step_target,
                        "NORMAL 8.5 GiB calm swap did not recover cache by damped 1 GiB step");

                // WARN (2) + active swapout jump (+64 MiB/sample) with flat 8.5 GiB swap blocks growth & shrinks if above -2 GiB cap!
                pm.set_cache_bytes(2000 * kMiB);
                pm.mock_metal_used = dense_b + 2000 * kMiB;
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_8_5g, true, 2, 164 * kMiB};
                require(!pm.mind() && pm.resizes == 2 && pm.swapout_prev() == 164 * kMiB,
                        "WARN + active swapout jump must block cache growth and advance swapout_prev");
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_8_5g, true, 2, 228 * kMiB};
                require(!pm.mind() && pm.resizes == 2 && pm.swapout_prev() == 228 * kMiB,
                        "sustained WARN + swapout jump must keep blocking cache growth");

                // CRITICAL (4) pressure blocks growth even with low 2 GiB swap and flat swapout (both valid & !valid).
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 2 * kGiB, true, 4, 228 * kMiB};
                require(!pm.mind() && !pm.mind() && !pm.mind() && pm.resizes == 2,
                        "CRITICAL pressure must block cache growth even at low swap");
                pm.mock_vm_stats = {0, 0, 0, 0, /*valid=*/false, /*pressure_level=*/4, 0};
                require(!pm.mind() && !pm.mind() && !pm.mind() && pm.resizes == 2,
                        "CRITICAL pressure with !vm.valid must block cache growth");

                // CRITICAL (4) pressure shrinks cache when held exceeds the CRITICAL-trimmed cap by >= 512 MiB.
                pm.set_cache_bytes(cap16 - dense_b);
                pm.mock_metal_used = cap16;
                pm.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 2 * kGiB, true, 4, 228 * kMiB};
                require(pm.mind() && pm.resizes == 3 && pm.resized_to == (cap16 - 1 * kGiB) - dense_b,
                        "CRITICAL pressure must shrink cache down to CRITICAL-trimmed cap");

                // !vm.valid && pressure_level in {1, 2} at 8.5 GiB swap must fail closed (block growth at 6.5 GiB ceiling).
                for (const uint32_t calm_lvl : {1u, 2u}) {
                    pm.set_cache_bytes(2000 * kMiB);
                    pm.mock_metal_used = dense_b + 2000 * kMiB;
                    pm.mock_vm_stats = {0, 0, 0, swap_8_5g, /*valid=*/false, calm_lvl, 0};
                    require(!pm.mind() && !pm.mind() && !pm.mind() && pm.resizes == 3,
                            "NORMAL/WARN pressure with !vm.valid must block growth at 8.5 GiB swap");
                }

                // 6f. Mid-generation ping-pong protection: allow_grow=false dispatch, 500 ms rate-limiter,
                //     hard-emergency-only mid-gen shrink, baseline discipline, post-resize VM re-baseline,
                //     30 s post-shrink growth cooldown, 5 s growth-sample spacing, 16 GiB ping-pong replay,
                //     and metal_cover() secondary hardening.
                {
                    constexpr uint64_t swap_7_3g = uint64_t(7475) * kMiB;   // ~7.3 GiB
                    const size_t dense_pp = 2200 * kMiB;
                    const size_t calm_cap_cache = (cap16 - 1024 * kMiB) - dense_pp;   // ~4,640 MiB (total cap ~6,840 MiB)
                    const size_t trim_cap_cache = (cap16 - 2048 * kMiB) - dense_pp;   // ~3,616 MiB (total cap ~5,816 MiB)

                    // (1) mind_at(t, false) / mind_card_at(t, false) NEVER grows (even with huge gap + healthy VM + 60s
                    //     elapsed) and does NOT advance metal_growth_samples_.
                    {
                        MemoryEngine mg;
                        mg.total_ram = total16;
                        mg.policy_fixture();
                        mg.set_cache_bytes(2000 * kMiB);
                        mg.mock_metal_used = dense_pp + 2000 * kMiB;
                        mg.host = 8 * kGiB;
                        mg.small_host = 8 * kGiB;
                        mg.set_swap_baseline(3500 * kMiB, 3500 * kMiB, 100 * kMiB);
                        mg.mock_vm_stats = {2000 * kMiB, 1000 * kMiB, 8 * kGiB, 3500 * kMiB, true, 1, 100 * kMiB};

                        // Both direct metal_mind_memory(false) and mind_card_vram(false) must refuse to grow.
                        require(!mg.mind_at(100000, /*allow_grow=*/false) && mg.resizes == 0 && mg.growth_samples() == 0,
                                "6f.1: mind_at(false) unexpectedly grew or advanced growth_samples");
                        require(!mg.mind_card_at(160000, /*allow_grow=*/false) && mg.resizes == 0 && mg.growth_samples() == 0,
                                "6f.1: mind_card_vram(false) did not forward allow_grow=false to metal_mind_memory");

                        // Even with 0 swap (severe_underfill >= 1 GiB) and 60s elapsed, allow_grow=false must never grow.
                        mg.mock_vm_stats = {2000 * kMiB, 1000 * kMiB, 8 * kGiB, 0, true, 1, 100 * kMiB};
                        require(!mg.mind_at(220000, /*allow_grow=*/false) && mg.resizes == 0 && mg.growth_samples() == 0,
                                "6f.1: mind_at(false) unexpectedly grew on severe underfill");

                        // Back to static mid-swap (2-sample growth): verify growth_samples_ stayed 0 so 1st true call only arms sample 1.
                        mg.mock_vm_stats = {2000 * kMiB, 1000 * kMiB, 8 * kGiB, 3500 * kMiB, true, 1, 100 * kMiB};
                        require(!mg.mind_at(280000, /*allow_grow=*/true) && mg.resizes == 0 && mg.growth_samples() == 1,
                                "6f.1: mid-gen calls polluted metal_growth_samples_");
                    }

                    // (2) mind_at(t, false) rate-limits polls within 500 ms (zero syscalls, zero baseline mutation).
                    {
                        MemoryEngine rl;
                        rl.total_ram = total16;
                        rl.policy_fixture();
                        rl.set_cache_bytes(calm_cap_cache);
                        rl.mock_metal_used = dense_pp + calm_cap_cache;
                        rl.host = 8 * kGiB;
                        rl.small_host = 8 * kGiB;
                        rl.set_swap_baseline(swap_7_3g, swap_7_3g, 100 * kMiB);
                        rl.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_7_3g, true, 1, 100 * kMiB};

                        rl.vm_stats_calls = 0;
                        require(!rl.mind_at(100000, false) && rl.vm_stats_calls > 0 && rl.last_mid_poll_ms() == 100000,
                                "6f.2: first mid-gen poll did not query VM stats");
                        const unsigned calls_after_first = rl.vm_stats_calls;

                        // Within 500 ms (even if pressure flips to CRITICAL=4): rate-limiter returns immediately with 0 VM queries.
                        rl.mock_vm_stats.pressure_level = 4;
                        require(!rl.mind_at(100000, false) && !rl.mind_at(100100, false) && !rl.mind_at(100499, false),
                                "6f.2: mid-gen polls within 500 ms unexpectedly acted");
                        require(rl.vm_stats_calls == calls_after_first && rl.resizes == 0,
                                "6f.2: mid-gen polls within 500 ms unexpectedly invoked metal_vm_stats()");

                        // At exactly +500 ms, poll executes and handles the CRITICAL emergency immediately.
                        require(rl.mind_at(100500, false) && rl.vm_stats_calls > calls_after_first && rl.resizes == 1,
                                "6f.2: mid-gen poll at +500 ms did not resume polling");
                    }

                    // (3) mind_at(t, false) does NOT shrink on non-emergency NORMAL/WARN 1 GiB swap_growing cap drop
                    //     (6,840 -> 5,816 MiB) and preserves metal_swap*_prev_bytes_ so the next request-boundary
                    //     mind_at(..., true) sees the true delta and shrinks once.
                    for (const uint32_t non_crit : {1u, 2u}) {
                        MemoryEngine df;
                        df.total_ram = total16;
                        df.policy_fixture();
                        df.set_cache_bytes(calm_cap_cache);
                        df.mock_metal_used = dense_pp + calm_cap_cache;
                        df.host = 8 * kGiB;
                        df.small_host = 8 * kGiB;
                        df.set_swap_baseline(swap_7_3g, swap_7_3g, 200 * kMiB);
                        // Severe swapout thrash (+140 MiB > 128 MiB threshold) under NORMAL/WARN -> small_cap drops 1 GiB!
                        df.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_7_3g + 140 * kMiB, true, non_crit, 340 * kMiB};

                        require(!df.mind_at(100000, false) && df.resizes == 0,
                                "6f.3: mid-gen NORMAL/WARN swap_growing trim must be deferred to request boundary");
                        require(df.swap_prev() == swap_7_3g && df.swap_low() == swap_7_3g &&
                                    df.swapout_prev() == 200 * kMiB,
                                "6f.3: deferred mid-gen poll mutated VM swap baselines");
                        // Subsequent mid-gen poll after 500 ms also defers and still preserves baselines.
                        require(!df.mind_at(100600, false) && df.resizes == 0 &&
                                    df.swapout_prev() == 200 * kMiB && df.swap_prev() == swap_7_3g,
                                "6f.3: repeated mid-gen poll mutated VM swap baselines");

                        // Request boundary mind_at(..., true) sees the untouched baseline, detects severe thrash, and shrinks once.
                        require(df.mind_at(100700, true) && df.resizes == 1 && df.resized_to == trim_cap_cache,
                                "6f.3: request-boundary mind_at(true) did not see preserved delta and shrink once");
                        require(df.swapout_prev() == 340 * kMiB && df.swap_prev() == swap_7_3g + 140 * kMiB &&
                                    df.swap_low() == swap_7_3g + 140 * kMiB,
                                "6f.3: request-boundary shrink did not refresh VM baselines");
                    }

                    // (4) mind_at(t, false) DOES shrink immediately on hard emergency (CRITICAL=4 or target == 0) once
                    //     past the 500 ms poll interval, and updates metal_last_mid_poll_ms_ to post_ms after rebuild.
                    {
                        // 4a. CRITICAL (4) emergency mid-gen shrink
                        MemoryEngine em;
                        em.total_ram = total16;
                        em.policy_fixture();
                        em.set_cache_bytes(calm_cap_cache);
                        em.mock_metal_used = dense_pp + calm_cap_cache;
                        em.host = 8 * kGiB;
                        em.small_host = 8 * kGiB;
                        em.set_swap_baseline(swap_7_3g, swap_7_3g, 200 * kMiB);
                        em.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_7_3g, true, 1, 200 * kMiB};

                        require(!em.mind_at(100000, false) && em.resizes == 0, "6f.4a: calm initial mid-gen poll");
                        em.on_resize = [&](size_t new_lim) {
                            em.mock_metal_used = dense_pp + new_lim;
                            em.mock_now_ms += 2000; // simulate 2 s SSD reload
                        };
                        em.mock_vm_stats.pressure_level = 4; // CRITICAL
                        require(!em.mind_at(100400, false) && em.resizes == 0,
                                "6f.4a: CRITICAL mid-gen poll inside 500 ms window must stay rate-limited");
                        require(em.mind_at(100500, false) && em.resizes == 1 && em.resized_to == trim_cap_cache,
                                "6f.4a: CRITICAL mid-gen poll at +500 ms did not shrink immediately");
                        require(em.last_shrink_ms() == 102500 && em.last_mid_poll_ms() == 102500,
                                "6f.4a: post-shrink timestamps did not capture post-rebuild clock");
                        // Next mid-gen poll 499 ms after post_ms (102,999) is rate-limited; at 103,000 it polls.
                        const unsigned calls_post = em.vm_stats_calls;
                        require(!em.mind_at(102999, false) && em.vm_stats_calls == calls_post,
                                "6f.4a: mid-gen rate-limiter did not measure from post-rebuild post_ms");
                        require(!em.mind_at(103000, false) && em.vm_stats_calls > calls_post,
                                "6f.4a: mid-gen poll did not resume 500 ms after post_ms");

                        // 4b. target == 0 hard reserve deficit under NORMAL (1) pressure shrinks immediately mid-gen!
                        MemoryEngine em0;
                        em0.total_ram = total16;
                        em0.policy_fixture();
                        em0.set_cache_bytes(200 * kMiB);
                        em0.mock_metal_used = dense_pp + 200 * kMiB;
                        em0.host = 0;
                        em0.small_host = 0;
                        em0.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 0, true, 1, 50 * kMiB};
                        require(em0.mind_at(100000, false) && em0.resizes == 1 && em0.resized_to == 0,
                                "6f.4b: target == 0 must shrink immediately mid-gen even under NORMAL pressure");
                    }

                    // (5) Post-resize VM baseline refresh (both shrink and grow): fill_expert_cache() mutating
                    //     swapout_bytes (+128 MiB) & swap_used_bytes (+200 MiB) during rebuild is absorbed cleanly.
                    {
                        MemoryEngine rb;
                        rb.total_ram = total16;
                        rb.policy_fixture();
                        rb.set_cache_bytes(calm_cap_cache);
                        rb.mock_metal_used = dense_pp + calm_cap_cache;
                        rb.host = 8 * kGiB;
                        rb.small_host = 8 * kGiB;
                        rb.set_swap_baseline(swap_7_3g, swap_7_3g, 100 * kMiB);
                        rb.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_7_3g, true, 2, 240 * kMiB};
                        rb.on_resize = [&](size_t new_lim) {
                            rb.mock_metal_used = dense_pp + new_lim;
                            rb.mock_vm_stats.swapout_bytes += 128 * kMiB;
                            rb.mock_vm_stats.swap_used_bytes += 200 * kMiB;
                        };
                        // Shrink rebuild adds +128 MiB swapouts and +200 MiB swap_used -> absorbed into all 3 baselines.
                        require(rb.mind_at(100000, true) && rb.resizes == 1 && rb.resized_to == trim_cap_cache,
                                "6f.5: shrink did not execute");
                        const uint64_t post_shrink_sw = swap_7_3g + 200 * kMiB;
                        const uint64_t post_shrink_so = (240 + 128) * kMiB;
                        require(rb.swap_prev() == post_shrink_sw && rb.swap_low() == post_shrink_sw &&
                                    rb.swapout_prev() == post_shrink_so,
                                "6f.5: post-shrink baseline did not absorb rebuild swap/swapout delta");
                        require(!MemoryEngine::eval_swap_is_growing(rb.mock_vm_stats, rb.swap_prev(), rb.swap_low(),
                                                                    rb.swapout_prev()),
                                "6f.5: next call after shrink would falsely report swap_growing");

                        // Grow rebuild (after 30s cooldown + 2 calm samples >= 5s apart) also absorbs rebuild swap/swapout
                        // and leaves >= 512 MiB grow headroom below calm_cap_cache.
                        require(!rb.mind_at(130000, true) && rb.resizes == 1 && rb.growth_samples() == 1,
                                "6f.5: 1st calm post-cooldown sample did not arm growth");
                        require(rb.mind_at(135000, true) && rb.resizes == 2 &&
                                    rb.resized_to == calm_cap_cache - strata::poly::kMetalGrowHeadroomBytes,
                                "6f.5: 2nd calm sample (+5s) did not grow back cleanly with 512 MiB headroom");
                        const uint64_t post_grow_sw = post_shrink_sw + 200 * kMiB;
                        const uint64_t post_grow_so = post_shrink_so + 128 * kMiB;
                        require(rb.swap_prev() == post_grow_sw && rb.swap_low() == post_grow_sw &&
                                    rb.swapout_prev() == post_grow_so,
                                "6f.5: post-grow baseline did not absorb rebuild swap/swapout delta");
                        require(!MemoryEngine::eval_swap_is_growing(rb.mock_vm_stats, rb.swap_prev(), rb.swap_low(),
                                                                    rb.swapout_prev()),
                                "6f.5: next call after grow would falsely report swap_growing");
                        // Follow-up boundary check stays completely quiet (no ping-pong shrink!).
                        require(!rb.mind_at(140000, true) && rb.resizes == 2,
                                "6f.5: follow-up check after grow spuriously shrank due to rebuild swapouts");
                    }

                    // (6) Shrink cooldown (30,000 ms): after shrink at t = 200,000, mind_at(210,000, true) and
                    //     mind_at(229,999, true) do NOT grow even on severe_underfill >= 1 GiB (swap == 0); at 230,000
                    //     growth becomes allowed. Also checks cooldown uses post-rebuild post_ms.
                    {
                        MemoryEngine cd;
                        cd.total_ram = total16;
                        cd.policy_fixture();
                        cd.set_cache_bytes(cap16 - dense_pp);
                        cd.mock_metal_used = cap16;
                        cd.host = 8 * kGiB;
                        cd.small_host = 8 * kGiB;
                        cd.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 2 * kGiB, true, 4, 100 * kMiB};

                        require(cd.mind_at(200000, true) && cd.resizes == 1 && cd.last_shrink_ms() == 200000,
                                "6f.6: initial shrink at t=200,000 failed");
                        // Immediately clear pressure and drop cache way down (severe_underfill >= 2 GiB, swap == 0).
                        cd.set_cache_bytes(2000 * kMiB);
                        cd.mock_metal_used = dense_pp + 2000 * kMiB;
                        cd.mock_vm_stats = {2000 * kMiB, 1000 * kMiB, 8 * kGiB, 0, true, 1, 100 * kMiB};

                        require(!cd.mind_at(210000, true) && cd.resizes == 1 && cd.growth_samples() == 0,
                                "6f.6: growth occurred during 30s post-shrink cooldown (t=210,000)");
                        require(!cd.mind_at(229999, true) && cd.resizes == 1 && cd.growth_samples() == 0,
                                "6f.6: growth occurred 1 ms before cooldown expiry (t=229,999)");
                        // At exact 30,000 ms boundary on 16 GiB, sample 1 arms confirmation; +5s grows in 1 GiB step.
                        require(!cd.mind_at(230000, true) && cd.resizes == 1 && cd.growth_samples() == 1,
                                "6f.6: cooldown expiry did not arm 1st confirmation sample on 16 GiB (t=230,000)");
                        require(cd.mind_at(235000, true) && cd.resizes == 2 &&
                                    cd.resized_to == 2000 * kMiB + strata::poly::kMetalMaxGrowStepBytes,
                                "6f.6: growth did not execute damped 1 GiB step on 2nd calm sample (t=235,000)");
                    }

                    // (7) Wall-clock growth sample spacing (5,000 ms): two mind_at(..., true) calls 200 ms apart
                    //     (and at +4,999 ms) do NOT grow; a call >= 5,000 ms later grows cleanly.
                    {
                        MemoryEngine sp;
                        sp.total_ram = total16;
                        sp.policy_fixture();
                        // Static mid-swap forces 2-sample calm growth (!severe_underfill).
                        sp.set_cache_bytes(3000 * kMiB);
                        sp.mock_metal_used = dense_pp + 3000 * kMiB;
                        sp.host = 8 * kGiB;
                        sp.small_host = 8 * kGiB;
                        sp.set_swap_baseline(3500 * kMiB, 3500 * kMiB, 100 * kMiB);
                        sp.mock_vm_stats = {2000 * kMiB, 1000 * kMiB, 8 * kGiB, 3500 * kMiB, true, 1, 100 * kMiB};

                        require(!sp.mind_at(100000, true) && sp.resizes == 0 && sp.growth_samples() == 1 &&
                                    sp.last_growth_sample_ms() == 100000,
                                "6f.7: 1st calm sample did not arm growth_samples=1");
                        require(!sp.mind_at(100200, true) && sp.resizes == 0 && sp.growth_samples() == 1,
                                "6f.7: growth occurred only 200 ms after 1st sample");
                        require(!sp.mind_at(104999, true) && sp.resizes == 0 && sp.growth_samples() == 1,
                                "6f.7: growth occurred 4,999 ms (< 5,000 ms) after 1st sample");
                        require(sp.mind_at(105000, true) && sp.resizes == 1 &&
                                    sp.resized_to == 3000 * kMiB + strata::poly::kMetalMaxGrowStepBytes &&
                                    sp.growth_samples() == 0 && sp.last_growth_sample_ms() == UINT64_MAX,
                                "6f.7: call at +5,000 ms did not grow cleanly in damped 1 GiB step and reset growth sample state");
                    }

                    // (8) Full 16 GiB ping-pong replay (both NORMAL(1) and WARN(2)): 7.3 GiB swap, swapout jumps
                    //     +40 MiB, 40 mid-gen mind_at(t, false) calls spaced 100 ms apart -> 0 mid-gen resizes;
                    //     request-boundary mind_at(..., true) shrinks once, rebuild adds +64 MiB swapouts ->
                    //     post-resize baseline absorbs it -> 40 more mid-gen calls + request-boundary call within
                    //     30 s -> 0 additional resizes (1 total instead of 15!).
                    for (const uint32_t lvl : {1u, 2u}) {
                        MemoryEngine pp;
                        pp.total_ram = total16;
                        pp.policy_fixture();
                        pp.set_cache_bytes(calm_cap_cache);
                        pp.mock_metal_used = dense_pp + calm_cap_cache;
                        pp.host = 8 * kGiB;
                        pp.small_host = 8 * kGiB;
                        pp.set_swap_baseline(swap_7_3g, swap_7_3g, 500 * kMiB);
                        pp.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, swap_7_3g, true, lvl, 640 * kMiB};
                        pp.on_resize = [&](size_t new_lim) {
                            pp.mock_metal_used = dense_pp + new_lim;
                            pp.mock_vm_stats.swapout_bytes += 64 * kMiB;
                            pp.mock_now_ms += 1500; // 1.5 s SSD rebuild
                        };

                        int64_t t = 500000;
                        for (int step = 0; step < 40; ++step, t += 100) {
                            require(!pp.mind_card_at(t, /*allow_grow=*/false),
                                    "6f.8: mid-gen token poll unexpectedly resized during 16 GiB replay");
                        }
                        require(pp.resizes == 0 && pp.swapout_prev() == 500 * kMiB,
                                "6f.8: expected 0 mid-gen resizes and preserved swapout baseline across 40 tokens");

                        // Request boundary sees +140 MiB severe swapout thrash -> shrinks once; rebuild adds +64 MiB -> absorbed.
                        require(pp.mind_card_at(t, /*allow_grow=*/true) && pp.resizes == 1 &&
                                    pp.resized_to == trim_cap_cache,
                                "6f.8: request-boundary did not shrink once on +140 MiB swapout thrash");
                        require(pp.swapout_prev() == (640 + 64) * kMiB,
                                "6f.8: post-shrink rebuild swapouts were not absorbed into baseline");

                        // Advance past rebuild into next request: 40 more mid-gen calls + request-boundary within 30s.
                        t = pp.mock_now_ms + 100;
                        for (int step = 0; step < 40; ++step, t += 100) {
                            require(!pp.mind_card_at(t, /*allow_grow=*/false),
                                    "6f.8: second request mid-gen poll unexpectedly resized");
                        }
                        require(!pp.mind_card_at(t + 100, /*allow_grow=*/true) && pp.resizes == 1,
                                "6f.8: request boundary within 30s cooldown unexpectedly ping-ponged (expected 1 total resize)");
                    }

                    // (9) metal_cover() secondary hardening: shrinking for a small KV growth (transient_freed < 512 MiB)
                    //     cuts at least kMetalShrinkHysteresis (512 MiB) when cache > 512 MiB, does NOT immediately
                    //     issue a 2nd refill resize, refreshes VM baselines, and sets shrink cooldown.
                    {
                        MemoryEngine cov;
                        cov.manual_clock = true;
                        cov.mock_now_ms = 300000;
                        cov.attach_mock_exp(1024 * kMiB);
                        cov.set_swap_baseline(3 * kGiB, 3 * kGiB, 100 * kMiB);
                        cov.mock_vm_stats = {2 * kGiB, 1 * kGiB, 8 * kGiB, 3 * kGiB, true, 1, 100 * kMiB};
                        // Initial KV: 4096*8 + 2048*4 = 40 KiB; sequential grow to 8192 rows needs peak = 64 KiB
                        // (transient_freed = 24 KiB < 512 MiB). Set headroom = 16 KiB (< 64 KiB peak -> peak - room = 48 KiB,
                        // well below 512 MiB min_cut).
                        cov.host = 4 * kGiB + (size_t(16) << 10);
                        cov.on_resize = [&](size_t new_lim) {
                            const size_t freed = (1024 * kMiB > new_lim) ? (1024 * kMiB - new_lim) : 0;
                            cov.host = 4 * kGiB + (size_t(16) << 10) + freed;
                            cov.mock_vm_stats.swapout_bytes += 48 * kMiB;
                            cov.mock_vm_stats.swap_used_bytes += 64 * kMiB;
                        };
                        cov.grow(4097);
                        require(cov.covered() == 8192, "6f.9: metal_cover() did not grow KV rows");
                        require(cov.resizes == 1 && cov.resized_to == 512 * kMiB,
                                "6f.9: metal_cover() did not apply >= 512 MiB min_cut or spuriously issued immediate refill");
                        require(cov.swapout_prev() == 148 * kMiB && cov.swap_prev() == 3 * kGiB + 64 * kMiB &&
                                    cov.swap_low() == 3 * kGiB + 64 * kMiB,
                                "6f.9: metal_cover() shrink did not refresh VM baselines");
                        require(cov.last_shrink_ms() == 300000 && cov.growth_samples() == 0,
                                "6f.9: metal_cover() shrink did not record shrink timestamp or reset growth_samples");
                        // Immediately after metal_cover() shrink, request-boundary mind_at within 30s must honor cooldown.
                        cov.host = 16 * kGiB;
                        cov.mock_vm_stats = {2 * kGiB, 1 * kGiB, 16 * kGiB, 0, true, 1, 148 * kMiB};
                        require(!cov.mind_at(310000, true) && cov.resizes == 1,
                                "6f.9: metal_cover() shrink did not engage 30s post-shrink growth cooldown");

                        // When cache <= 512 MiB (e.g. 400 MiB), min_cut is 0 so metal_cover() cuts only peak - room (48 KiB).
                        MemoryEngine cov_small;
                        cov_small.manual_clock = true;
                        cov_small.mock_now_ms = 400000;
                        cov_small.attach_mock_exp(400 * kMiB);
                        cov_small.host = 4 * kGiB + (size_t(16) << 10);
                        cov_small.on_resize = [&](size_t new_lim) {
                            const size_t freed = (400 * kMiB > new_lim) ? (400 * kMiB - new_lim) : 0;
                            cov_small.host = 4 * kGiB + (size_t(16) << 10) + freed;
                        };
                        cov_small.grow(4097);
                        require(cov_small.resizes == 1 && cov_small.resized_to == (400 * kMiB - (size_t(48) << 10)),
                                "6f.9: metal_cover() with cache <= 512 MiB should cut only peak - room without immediate refill");
                    }
                }
            }
        }
        {
            // Metal partial-cache auto-window prediction and host-headroom clamping.
            using strata::poly::Engine;
            require(Engine::metal_auto_window(8, true, true, true) == 2,
                    "metal_auto_window should reduce recurrent partial-cache default 8 -> 2 (Qwen4/Qwen3.5)");
            require(Engine::metal_auto_window(8, true, false, true) == 8,
                    "metal_auto_window must keep 8 when all experts fit in VRAM");
            require(Engine::metal_auto_window(4, true, true, true) == 2,
                    "metal_auto_window should reduce recurrent partial-cache default 4 -> 2 (GLM5/Inkling2)");
            require(Engine::metal_auto_window(4, true, false, true) == 4,
                    "metal_auto_window must keep 4 when all experts fit in VRAM");
            require(Engine::metal_auto_window(4, true, true, false) == 4,
                    "metal_auto_window must keep 4 when STRATA_AUTO_WINDOW=0");
            require(Engine::metal_auto_window(8, false, true, true) == 8,
                    "metal_auto_window must keep 8 when model has no recurrent state");
            require(Engine::metal_auto_window(1, true, true, true) == 1,
                    "metal_auto_window must never raise window 1");

            MemoryEngine eng(true);
            constexpr uint64_t GiB = uint64_t(1) << 30;
            // Small-RAM 16 GiB balanced cap (48% = ~7.68 GiB): 6 GiB used + 4 GiB experts -> partial cache.
            eng.total_ram = 16 * GiB;
            eng.mock_metal_used = size_t(6) * GiB;
            eng.configure_auto_window_fixture(4, size_t(350) << 20);  // ~4.1 GiB total experts > ~1.68 GiB room
            require(eng.test_predict_partial_cache(),
                    "16 GiB balanced Metal with 4 GiB experts > 1.68 GiB cap room should predict partial cache");
            // Same experts with plenty of cap room on 64 GiB (no small_cap): tiny experts -> all cached.
            eng.total_ram = 64 * GiB;
            eng.host = 40 * GiB;
            eng.mock_metal_used.reset();
            eng.configure_auto_window_fixture(4, size_t(1) << 20);
            require(!eng.test_predict_partial_cache(),
                    "64 GiB Metal with 12 MiB experts and 40 GiB available should predict all-cached");
            // > 24 GiB balanced Metal with tight live host headroom (4 GiB reserve leaves only 8 MiB < 12 MiB experts).
            eng.host = 4 * GiB + (size_t(8) << 20);
            require(eng.test_predict_partial_cache(),
                    "64 GiB balanced Metal with tightened host headroom should predict partial cache");
            eng.host = 40 * GiB;
            // Explicit STRATA_GPU_EXPERTS cap below total experts -> partial cache; equal -> all cached.
            eng.configure_auto_window_fixture(4, size_t(1) << 20, 2);
            require(eng.test_predict_partial_cache(), "expert_cap_ < total should predict partial cache");
            eng.configure_auto_window_fixture(4, size_t(1) << 20, 4);
            require(!eng.test_predict_partial_cache(), "expert_cap_ == total should predict all-cached");
        }
        {
            // Wave 1 unit tests:
            // (A) metal_swap_low_bytes_ calm re-baselining (P0-3C): stabilized swap re-baselines after 2 calm
            //     samples >= 5000 ms apart while active thrashing resets calm count and stays swap_growing.
            constexpr uint64_t kMiB = uint64_t(1) << 20;
            constexpr uint64_t kGiB = uint64_t(1) << 30;
            const uint64_t total16 = 16 * kGiB;
            const size_t cap16 = size_t((total16 / 100) * 48 + ((total16 % 100) * 48) / 100);
            const size_t dense_pp = 2000 * kMiB;
            const size_t calm_cap_cache = (cap16 - 1024 * kMiB) - dense_pp;
            const size_t trim_cap_cache = (cap16 - 2048 * kMiB) - dense_pp;

            MemoryEngine cs;
            cs.total_ram = total16;
            cs.policy_fixture();
            cs.set_cache_bytes(trim_cap_cache);
            cs.mock_metal_used = dense_pp + trim_cap_cache;
            cs.host = 8 * kGiB;
            cs.small_host = 8 * kGiB;
            // Swap rose from 6.9 GiB -> 8.0 GiB (> 128 MiB above low_bytes) and now holds flat at 8.0 GiB.
            const uint64_t sw_low0 = 6900 * kMiB;
            const uint64_t sw_flat = 8000 * kMiB;
            cs.set_swap_baseline(sw_flat, sw_low0, 200 * kMiB);
            cs.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, sw_flat, true, 2, 200 * kMiB};

            // 1st calm sample: calm_samples -> 1, low_bytes not yet re-baselined -> still blocks growth.
            require(!cs.mind_at(100000, true) && cs.calm_swap_samples() == 1 && cs.swap_low() == sw_low0 && cs.resizes == 0,
                    "Wave1 P0-3C: 1st calm sample must not re-baseline swap_low yet");
            // Too soon (+3000 ms < 5000 ms): calm_samples stays 1.
            require(!cs.mind_at(103000, true) && cs.calm_swap_samples() == 1 && cs.swap_low() == sw_low0 && cs.resizes == 0,
                    "Wave1 P0-3C: calm sample < 5000 ms apart must not increment calm_swap_samples");
            // Active swapout thrash (+40 MiB > 32 MiB): resets calm count and keeps swap_low untouched!
            cs.mock_vm_stats.swapout_bytes = 240 * kMiB;
            require(!cs.mind_at(106000, true) && cs.calm_swap_samples() == 0 && cs.swap_low() == sw_low0 && cs.resizes == 0,
                    "Wave1 P0-3C: active swapout thrash must reset calm_swap_samples and preserve swap_low");
            // Now stabilize flat again: 1st calm sample at t=110000, 2nd calm sample at t=115000 (+5000 ms) -> re-baselines
            // AND resets calm_swap_samples_ back to 0!
            require(!cs.mind_at(110000, true) && cs.calm_swap_samples() == 1 && cs.swap_low() == sw_low0,
                    "Wave1 P0-3C: 1st post-thrash calm sample should set calm_swap_samples=1");
            require(!cs.mind_at(115000, true) && cs.calm_swap_samples() == 0 && cs.swap_low() == sw_flat &&
                        cs.growth_samples() == 1,
                    "Wave1 P0-3C: 2nd calm sample (+5000 ms) must re-baseline swap_low, reset calm_swap_samples, and arm regrowth");
            // Following calm sample (+5000 ms) completes growth with 512 MiB safety headroom (calm_swap_samples stays 0 while low == swap_used)!
            require(cs.mind_at(120000, true) && cs.calm_swap_samples() == 0 && cs.resizes == 1 &&
                        cs.resized_to == calm_cap_cache - strata::poly::kMetalGrowHeadroomBytes,
                    "Wave1 P0-3C: cache did not regrow with 512 MiB headroom after stabilized swap re-baselined");
            // Subsequent +200 MiB spike while already at trim_cap_cache (no resize -> no refresh_vm_baseline) must
            // keep calm_swap_samples==0 and require 2 fresh calm samples >= 5000 ms apart before re-baselining again.
            cs.set_cache_bytes(trim_cap_cache);
            cs.mock_metal_used = dense_pp + trim_cap_cache;
            const uint64_t sw_flat2 = sw_flat + 200 * kMiB;
            cs.mock_vm_stats.swap_used_bytes = sw_flat2;
            require(!cs.mind_at(126000, true) && cs.calm_swap_samples() == 0 && cs.swap_low() == sw_flat &&
                        cs.growth_samples() == 0,
                    "Wave1 P0-3C: post-rebaseline +200 MiB spike must block growth and keep calm_swap_samples==0");
            require(!cs.mind_at(132000, true) && cs.calm_swap_samples() == 1 && cs.swap_low() == sw_flat,
                    "Wave1 P0-3C: 1st flat sample after 2nd spike must NOT re-baseline immediately");
            require(!cs.mind_at(138000, true) && cs.calm_swap_samples() == 0 && cs.swap_low() == sw_flat2,
                    "Wave1 P0-3C: 2nd flat sample (+6000 ms) after 2nd spike must re-baseline and reset calm_swap_samples");

            // Steady +15 MiB/poll creep across 10 polls (+150 MiB > 128 MiB kMetalSwapCreepBytes) must NEVER count
            // as calm, must keep swap_low pinned to creep_start, and must trigger metal_swap_is_growing() == true!
            const size_t floor16 = size_t((total16 / 100) * 30 + ((total16 % 100) * 30) / 100);
            const size_t floor_cache = floor16 - dense_pp;
            MemoryEngine creep;
            creep.total_ram = total16;
            creep.policy_fixture();
            creep.set_cache_bytes(floor_cache);
            creep.mock_metal_used = dense_pp + floor_cache;
            creep.host = size_t(1536) << 20;  // free == host_reserve -> target == held (no resize during creep polls)
            creep.small_host = creep.host;
            const uint64_t creep_start = 7000 * kMiB;
            creep.set_swap_baseline(creep_start, creep_start, 200 * kMiB);
            creep.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, creep_start, true, 2, 200 * kMiB};
            for (int k = 1; k <= 10; ++k) {
                const uint64_t prev_sw = creep_start + uint64_t(k - 1) * (15 * kMiB);
                creep.mock_vm_stats.swap_used_bytes = creep_start + uint64_t(k) * (15 * kMiB);
                (void) creep.mind_at(200000 + int64_t(k) * 6000, true);
                require(creep.calm_swap_samples() == 0 && creep.swap_low() == creep_start,
                        "Wave1 P0-3C: steady +15 MiB/poll creep must never count as calm or re-baseline swap_low");
                const bool growing = MemoryEngine::eval_swap_is_growing(creep.mock_vm_stats, prev_sw,
                                                                        creep.swap_low(), 200 * kMiB);
                require(growing == (k >= 9),
                        "Wave1 P0-3C: +15 MiB/poll creep must flip metal_swap_is_growing() to true once > 128 MiB");
            }
            // Even with abundant host headroom, poll 11 (+165 MiB) must still block regrowth.
            creep.host = 8 * kGiB;
            creep.small_host = 8 * kGiB;
            creep.mock_vm_stats.swap_used_bytes = creep_start + 11 * (15 * kMiB);
            require(!creep.mind_at(266000, true) && creep.growth_samples() == 0 && creep.resizes == 0 &&
                        creep.calm_swap_samples() == 0 && creep.swap_low() == creep_start,
                    "Wave1 P0-3C: steady creep > 128 MiB must block cache regrowth");

            // (B) P0-3D: fill_expert_cache() with metal_cache_limit_ != SIZE_MAX must NOT double-subtract kMetalRefillCushion.
            MemoryEngine rc(true);
            rc.total_ram = 64 * kGiB;
            rc.host = 32 * kGiB;
            const size_t mat_b = size_t(4) << 20;  // 12 MiB per expert (3 matrices)
            rc.small_cache_fill_fixture(/*n_exp=*/64, mat_b, 0, 4, true, 0);  // 64 * 12 MiB = 768 MiB total
            // Set explicit target limit = 600 MiB (> 512 MiB threshold where old code subtracted 256 MiB cushion!).
            // Without double-subtraction, 600 MiB fits 49 experts (~588 MiB); with the old 256 MiB subtraction
            // it would only fit ~28 experts (~336 MiB).
            rc.refill_with_limit(size_t(600) << 20);
            require(rc.cached_experts() >= 45 && rc.cached_experts() <= 50,
                    "Wave1 P0-3D: explicit metal_cache_limit_ double-subtracted kMetalRefillCushion");

            // (C) P1-5A: rekeep() preserves root denial reason in rekeep_backoff_reason_
            //     (both for !pool_uncached_ under mild swapout and for pool_uncached_ under severe >128 MiB thrash).
            MemoryEngine rr;
            rr.total_ram = total16;
            rr.setup_bounded_reseed_pool(1280 * kMiB, 4, size_t(1) << 20);
            rr.set_swap_baseline(sw_flat, sw_flat, 100 * kMiB);
            rr.host = 850 * kMiB;
            rr.small_host = 4000 * kMiB;
            rr.set_pool_uncached(false);
            rr.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, sw_flat, true, 2, 140 * kMiB};
            rr.call_rekeep();
            require(rr.rekeep_backed_off_flag() && rr.rekeep_backoff_reason() != nullptr &&
                        std::strcmp(rr.rekeep_backoff_reason(), "swap-growing") == 0,
                    "Wave1 P1-5A: rekeep() (!pool_uncached_) did not preserve swap-growing backoff reason");
            rr.set_pool_uncached(true);
            rr.mock_vm_stats = {2600 * kMiB, 1900 * kMiB, 5 * kGiB, sw_flat, true, 2, 240 * kMiB};
            rr.call_rekeep();
            require(rr.rekeep_backed_off_flag() && rr.rekeep_backoff_reason() != nullptr &&
                        std::strcmp(rr.rekeep_backoff_reason(), "swap-growing") == 0,
                    "Wave1 P1-5A: rekeep() (pool_uncached_ + severe thrash) did not preserve swap-growing backoff reason");

            // (D) P0-1: defensive bell_on() guard when !can_record(n) and direct-bell cannot run.
            struct EnvSave {
                std::string k, v;
                bool had = false;
                explicit EnvSave(const char* name) : k(name) {
                    if (const char* cur = std::getenv(name)) { had = true; v = cur; }
                }
                ~EnvSave() {
                    if (had) setenv(k.c_str(), v.c_str(), 1);
                    else unsetenv(k.c_str());
                }
            };
            EnvSave g_b("STRATA_METAL_BELL"), g_f("STRATA_METAL_BELL_FORCE"), g_d("STRATA_METAL_BELL_DIRECT");
            unsetenv("STRATA_METAL_BELL");
            unsetenv("STRATA_METAL_BELL_FORCE");
            unsetenv("STRATA_METAL_BELL_DIRECT");
            MemoryEngine bg;
            bg.bell_fixture();
            bg.set_workers_count(7);
            bg.set_defer_rank(0);
            bg.allow_record = false;
            bg.allow_direct = false;
            bg.set_in_step(false);
            require(!bg.test_bell_on(1),
                    "Wave1 P0-1: !can_record && !can_direct_bell with defer_rank>=0 and <12 workers must disable bell_on");
            bg.set_in_step(true);
            require(!bg.test_bell_on(2),
                    "Wave1 P0-1: !can_record && !can_direct_bell in step() must disable bell_on");
            bg.allow_direct = true;
            require(bg.test_bell_on(2),
                    "Wave1 P0-1: !can_record && can_direct_bell with default direct-bell enabled must allow bell_on");
            bg.set_in_step(false);
            require(bg.test_bell_on(1),
                    "Wave1 P0-1: !can_record && can_direct_bell in run() with default direct-bell enabled must allow bell_on");
            setenv("STRATA_METAL_BELL_DIRECT", "0", 1);
            require(!bg.test_bell_on(1),
                    "Wave1 P0-1: STRATA_METAL_BELL_DIRECT=0 with !can_record and defer_rank>=0 must disable bell_on");
            bg.set_in_step(true);
            require(!bg.test_bell_on(2),
                    "Wave1 P0-1: STRATA_METAL_BELL_DIRECT=0 with !can_record in step() must disable bell_on");
            setenv("STRATA_METAL_BELL_FORCE", "1", 1);
            require(bg.test_bell_on(2),
                    "Wave1 P0-1: STRATA_METAL_BELL_FORCE=1 must override defensive bell_on guard");
        }
        {
            // Metal serve warmup OOM/exception recovery and WarmupGuard XGrammar flag cleanup.
            struct EnvSave {
                std::string k, v;
                bool had = false;
                explicit EnvSave(const char* name) : k(name) {
                    if (const char* cur = std::getenv(name)) { had = true; v = cur; }
                }
                ~EnvSave() {
                    if (had) setenv(k.c_str(), v.c_str(), 1);
                    else unsetenv(k.c_str());
                }
            };
            struct TopoAutotuneGuard {
                ~TopoAutotuneGuard() {
                    strata::poly::metal_detail::set_hw_topo_override_for_test(nullptr);
                    strata::poly::metal_detail::set_metal_autotune_override_for_test(-1);
                }
            } topo_guard;

            EnvSave g_warmup("STRATA_METAL_SERVE_WARMUP");
            unsetenv("STRATA_METAL_SERVE_WARMUP");
            strata::poly::metal_detail::set_metal_autotune_override_for_test(1);

            // Subcase 1: real metal_cover(1) throws KvFull under tight balanced memory while freeze_experts_ == true.
            {
                MemoryEngine we(true, false);
                we.warmup_kv_oom_fixture();
                we.warmup_serve_graphs(); // must NOT throw
                require(we.resizes == 0,
                        "warmup_serve_graphs: expected frozen-experts KvFull path without expert cache resize");
                require(!we.test_freeze_experts(), "warmup_serve_graphs: freeze_experts_ not restored on KvFull");
                require(we.test_recorded(), "warmup_serve_graphs: recorded_ not restored on KvFull");
                require(!we.test_picks() && !we.test_picks_has_logits() &&
                            !we.test_eval_picks() && !we.test_eval_picks_keep_logits(),
                        "warmup_serve_graphs: picks/eval_picks flags not cleared on KvFull");
                require(we.stats().tokens == 77, "warmup_serve_graphs: stats_ not restored on KvFull");
                require(we.test_use() == (std::vector<int64_t>{3, 5}),
                        "warmup_serve_graphs: use_ not restored on KvFull");
                require(we.test_recent() == (std::vector<float>{1.25f, 2.5f}),
                        "warmup_serve_graphs: recent_ not restored on KvFull");
                require(we.pos() == 0, "warmup_serve_graphs: pos_ not reset to 0 on KvFull");
            }

            // Subcase 2: d_picks_ active with eval_picks(true) -> call 1 sets picks_has_logits_, call 2 throws
            // while eval_picks_keep_logits_ is re-armed; WarmupGuard must clear all four picks flags and restore state.
            {
                MemoryEngine we2(true, false);
                we2.warmup_picks_throw_fixture();
                we2.eval_picks(/*keep_logits=*/true);
                int head_calls = 0;
                bool saw_picks_with_logits = false;
                we2.on_layer_head = [&](int) {
                    ++head_calls;
                    if (head_calls == 2) {
                        saw_picks_with_logits = we2.test_picks() && we2.test_picks_has_logits();
                        we2.eval_picks(/*keep_logits=*/true);
                        throw strata::poly::KvFull("injected warmup picks OOM");
                    }
                };
                we2.warmup_serve_graphs(); // must NOT throw
                require(head_calls == 2 && saw_picks_with_logits,
                        "warmup_serve_graphs: expected second d_picks_ eval after picks_has_logits_ was set");
                require(!we2.test_picks() && !we2.test_picks_has_logits() &&
                            !we2.test_eval_picks() && !we2.test_eval_picks_keep_logits(),
                        "warmup_serve_graphs: picks_has_logits_/eval_picks_keep_logits_ leaked after throw");
                require(!we2.test_freeze_experts() && we2.test_recorded(),
                        "warmup_serve_graphs: freeze_experts_/recorded_ not restored after d_picks_ throw");
                require(we2.stats().tokens == 99 &&
                            we2.test_use() == (std::vector<int64_t>{11, 13}) &&
                            we2.test_recent() == (std::vector<float>{0.5f, 3.5f}) &&
                            we2.pos() == 0,
                        "warmup_serve_graphs: stats_/use_/recent_/pos_ not restored after d_picks_ throw");
            }

            // Engine::resolve_metal_prompt_batch() policy matrix.
            {
                using strata::poly::Engine;
                using strata::poly::Options;
                using strata::poly::metal_detail::MetalHwTopo;
                constexpr uint64_t kGiB = uint64_t(1) << 30;

                MetalHwTopo a10_64{};
                a10_64.is_apple10 = true;
                a10_64.gpu_cores = 40;
                a10_64.host_ram_bytes = 64 * kGiB;
                strata::poly::metal_detail::set_hw_topo_override_for_test(&a10_64);
                strata::poly::metal_detail::set_metal_autotune_override_for_test(1);

                Options opt{};
                opt.metal_optimize = true;
                opt.dump = false;
                opt.prompt_batch = 1024;
                opt.prompt_batch_explicit = false;
                opt.max_context = 8192;

                require(Engine::resolve_metal_prompt_batch(opt, SIZE_MAX) == 4096,
                        "resolve_metal_prompt_batch: Apple10 >=64 GiB with autotune=1 must promote 1024 -> 4096");

                Options opt_explicit = opt;
                opt_explicit.prompt_batch_explicit = true;
                require(Engine::resolve_metal_prompt_batch(opt_explicit, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: explicit --prompt-batch 1024 must stay 1024");

                strata::poly::metal_detail::set_metal_autotune_override_for_test(0);
                require(Engine::resolve_metal_prompt_batch(opt, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: autotune=0 must keep 1024");
                strata::poly::metal_detail::set_metal_autotune_override_for_test(1);

                require(Engine::resolve_metal_prompt_batch(opt, size_t(16) * kGiB) == 1024,
                        "resolve_metal_prompt_batch: non-SIZE_MAX small_ram_cap must keep 1024");

                Options opt_short = opt;
                opt_short.max_context = 2048;
                require(Engine::resolve_metal_prompt_batch(opt_short, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: max_context < 4096 must keep 1024");

                Options opt_no_opt = opt;
                opt_no_opt.metal_optimize = false;
                require(Engine::resolve_metal_prompt_batch(opt_no_opt, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: !metal_optimize must keep 1024");

                MetalHwTopo a10_48 = a10_64;
                a10_48.host_ram_bytes = 48 * kGiB;
                strata::poly::metal_detail::set_hw_topo_override_for_test(&a10_48);
                require(Engine::resolve_metal_prompt_batch(opt, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: Apple10 48 GiB must keep 1024");

                MetalHwTopo a9_128 = a10_64;
                a9_128.is_apple10 = false;
                a9_128.host_ram_bytes = 128 * kGiB;
                strata::poly::metal_detail::set_hw_topo_override_for_test(&a9_128);
                require(Engine::resolve_metal_prompt_batch(opt, SIZE_MAX) == 1024,
                        "resolve_metal_prompt_batch: Apple9 128 GiB must keep 1024");

                // Dynamic hw_topo tracking: Engine::metal_gpu_embed_enabled() must not latch is_apple10.
                const char* gpu_embed_env = std::getenv("STRATA_METAL_GPU_EMBED");
                if (!gpu_embed_env || !*gpu_embed_env) {
                    strata::poly::metal_detail::set_hw_topo_override_for_test(&a10_64);
                    require(MemoryEngine::test_metal_gpu_embed_enabled(),
                            "metal_gpu_embed_enabled: expected true under Apple10 hw_topo override");
                    strata::poly::metal_detail::set_hw_topo_override_for_test(&a9_128);
                    require(!MemoryEngine::test_metal_gpu_embed_enabled(),
                            "metal_gpu_embed_enabled: expected false under Apple9 hw_topo override");
                }
            }
        }
        {
            // PR 3: Metal Segmented Slab Arena (O(Delta) incremental shrink/grow, free-slot recycling, preemptible
            // idle grow, and multi-slab Mmq::mul_at(nullptr, d_ptrs, ...) parity under scoped_residency(true)).
            struct EnvSave {
                std::string k, v;
                bool had = false;
                explicit EnvSave(const char* name) : k(name) {
                    if (const char* cur = std::getenv(name)) { had = true; v = cur; }
                }
                ~EnvSave() {
                    if (had) setenv(k.c_str(), v.c_str(), 1);
                    else unsetenv(k.c_str());
                }
            };
            EnvSave slab_env("STRATA_METAL_SLAB_MIB");
            setenv("STRATA_METAL_SLAB_MIB", "16", 1);

            constexpr size_t kMiB = size_t(1) << 20;
            constexpr size_t kGiB = size_t(1) << 30;
            // 24 experts x (3 * 1 MiB = 3 MiB/expert) = ~72 MiB -> 5 slabs at 16 MiB slab size.
            constexpr int kNExp = 24;
            constexpr size_t kMatB = 1 * kMiB;

            // 1. Multi-slab initial fill: >= 3 slabs allocated and runtime allocated_bytes tracks them accurately.
            const size_t alloc_before = g::metal::testing::allocated_bytes();
            MemoryEngine se(true);
            se.total_ram = 64 * kGiB;
            se.host = 32 * kGiB;
            const size_t alloc_pre_fill = g::metal::testing::allocated_bytes();
            se.slab_pattern_fixture(kNExp, kMatB);
            const size_t alloc_post_fill = g::metal::testing::allocated_bytes();
            require(se.slab_count() >= 4, "slab arena fill did not create >= 4 slabs at 16 MiB slab size");
            require(se.cached_experts() == kNExp, "slab arena fill did not cache all 24 experts");
            require(alloc_post_fill - alloc_pre_fill == se.cache_bytes(),
                    "Metal allocated_bytes delta after slab fill did not match total slab capacity");
            for (int e = 0; e < kNExp; ++e) {
                require(se.verify_expert_bytes(e), "slab arena fill corrupted expert bytes");
            }

            // Record initial slab bases and find experts residing in tail slabs vs kept slabs.
            const size_t init_slabs = se.slab_count();
            const size_t keep_n = init_slabs - 2;
            std::vector<uint8_t*> kept_bases;
            size_t target_keep_bytes = 0;
            for (size_t i = 0; i < keep_n; ++i) {
                kept_bases.push_back(se.slabs()[i].base);
                target_keep_bytes += se.slabs()[i].capacity;
            }
            size_t retired_expected_bytes = 0;
            for (size_t i = keep_n; i < init_slabs; ++i) retired_expected_bytes += se.slabs()[i].capacity;

            // Identify tail-slab experts and give them HIGH usage scores so they MUST be relocated into kept slabs,
            // while giving kept-slab experts LOW usage scores so coldest kept experts get evicted.
            std::vector<int> tail_experts, kept_experts;
            for (int e = 0; e < kNExp; ++e) {
                const uint8_t* p = se.slot_ptr(e);
                bool in_kept = false;
                for (size_t i = 0; i < keep_n; ++i) {
                    const uintptr_t lo = (uintptr_t) se.slabs()[i].base;
                    if ((uintptr_t) p >= lo && (uintptr_t) p < lo + se.slabs()[i].capacity) {
                        in_kept = true;
                        break;
                    }
                }
                if (in_kept) {
                    kept_experts.push_back(e);
                    se.set_expert_use(e, 1 + e); // low scores
                } else {
                    tail_experts.push_back(e);
                    se.set_expert_use(e, 10000 + e); // hottest scores
                }
            }
            require(!tail_experts.empty() && !kept_experts.empty(), "expected experts in both kept and tail slabs");

            // 2. Incremental shrink: drops ONLY retired tail slabs, keeps kept slab base pointers identical,
            //    relocates hottest tail experts byte-for-byte intact, and drops allocated_bytes by retired bytes.
            const size_t freed = se.test_shrink_slabs(target_keep_bytes);
            require(freed == retired_expected_bytes, "incremental shrink did not free exact retired slab bytes");
            require(se.slab_count() == keep_n, "incremental shrink did not retain exact kept slab count");
            require(se.cache_bytes() == target_keep_bytes, "incremental shrink cache_bytes mismatch");
            require(g::metal::testing::allocated_bytes() == alloc_post_fill - retired_expected_bytes,
                    "Metal allocated_bytes did not drop synchronously by retired slab bytes");
            for (size_t i = 0; i < keep_n; ++i) {
                require(se.slabs()[i].base == kept_bases[i],
                        "incremental shrink reallocated or moved a kept slab base pointer");
            }
            // All hottest tail experts (up to kept_experts.size()) must now live in kept slabs with identical bytes!
            const size_t must_survive = std::min(tail_experts.size(), kept_experts.size());
            int survived_tail = 0;
            for (int e : tail_experts) {
                if (se.slot_ptr(e) != nullptr) {
                    require(se.verify_expert_bytes(e),
                            "hot tail expert relocated during shrink did not match original bytes");
                    ++survived_tail;
                }
            }
            require((size_t) survived_tail == must_survive,
                    "incremental shrink did not relocate all hottest tail experts into kept slabs");
            for (int e = 0; e < kNExp; ++e) {
                if (se.slot_ptr(e)) require(se.verify_expert_bytes(e), "resident expert corrupted after shrink");
            }

            // 3. Incremental grow (including recycled free slot inside existing slab + new slab allocation):
            //    existing slab base pointers stay untouched and newly loaded experts match byte-for-byte.
            int recycled_e = -1;
            for (int e = 0; e < kNExp; ++e) {
                if (se.slot_ptr(e)) { recycled_e = e; break; }
            }
            require(recycled_e >= 0, "expected at least one resident expert to recycle");
            se.test_recycle_slot(recycled_e);
            const size_t slabs_before_grow = se.slab_count();
            const int cached_before_grow = se.cached_experts();
            const int added_all = se.test_grow_slabs(se.cache_bytes() + retired_expected_bytes + 4 * kMiB);
            require(added_all > 0 && se.cached_experts() == kNExp,
                    "incremental grow did not restore all evicted experts (including recycled slot)");
            require(se.slab_count() > slabs_before_grow, "incremental grow did not append new slab(s)");
            for (size_t i = 0; i < keep_n; ++i) {
                require(se.slabs()[i].base == kept_bases[i],
                        "incremental grow disturbed existing kept slab base pointers");
            }
            for (int e = 0; e < kNExp; ++e) {
                require(se.verify_expert_bytes(e), "expert bytes corrupted after incremental grow");
            }
            (void) cached_before_grow;

            // 4. Preemptible idle grow: shrink down to 1 slab, then grow with should_yield returning true after 1 slab;
            //    verify it loads strictly 1 slab and preserves partial progress cleanly.
            const size_t one_slab_bytes = se.slabs()[0].capacity;
            se.test_shrink_slabs(one_slab_bytes);
            require(se.slab_count() == 1, "expected shrink to 1 slab before preemptible grow test");
            const int cached_at_1 = se.cached_experts();
            int yield_checks = 0;
            const int added_preempt = se.test_grow_slabs(se.cache_bytes() + 128 * kMiB, /*max_slabs=*/0, [&]() {
                return (++yield_checks) >= 2; // allow slab 1, yield before slab 2
            });
            require(added_preempt > 0 && se.slab_count() == 2 && se.cached_experts() == cached_at_1 + added_preempt,
                    "preemptible idle grow did not stop cleanly after 1 slab");
            require(se.slabs()[0].base == kept_bases[0], "preemptible grow disturbed slab 0 base");
            for (int e = 0; e < kNExp; ++e) {
                if (se.slot_ptr(e)) require(se.verify_expert_bytes(e), "partial progress corrupted after yield");
            }

            // 4b. Verify mind_vram_idle(should_yield, max_slabs=1) respects should_yield()==true immediately
            //     and loads at most 1 slab on confirmed calm samples.
            se.manual_clock = true;
            se.mock_now_ms = 500000;
            se.mock_vm_stats = {2 * kGiB, 1 * kGiB, 40 * kGiB, 0, true, 1, 0};
            require(!se.mind_vram_idle([] { return true; }, 1) && se.slab_count() == 2,
                    "mind_vram_idle acted even though should_yield returned true");
            require(se.mind_vram_idle([] { return false; }, 1) && se.slab_count() == 3,
                    "mind_vram_idle did not grow by 1 slab on >24 GiB healthy idle sample");
            require(!se.mind_vram_idle([] { return false; }, 1) && se.slab_count() == 3,
                    "mind_vram_idle did not rate-limit within 1000 ms");
            (void) alloc_before;

            // 5. Multi-slab Mmq::mul_at(nullptr, d_ptrs, ...) parity across 3 distinct MTLBuffer slabs with
            //    scoped_residency(true) ON (both base d_ptrs and offset d_ptrs + 2).
            g::metal::set_optimize(true);
            g::metal::set_scoped_residency(true);
            if (strata::poly::mm_rows_active(256)) {
                constexpr int kNi = 256, kNo = 128, kExp = 6;
                constexpr int kTypeQ8 = 8;
                const size_t row_b = (kNi / 32) * 34; // 8 * 34 = 272 B
                const size_t wb = size_t(kNo) * row_b;
                const size_t wb_aligned = (wb + 15u) & ~size_t(15u);

                // Generate deterministic valid Q8_0 weights for 6 experts.
                std::vector<uint8_t> h_contig(size_t(kExp) * wb_aligned, 0);
                for (int e = 0; e < kExp; ++e) {
                    uint8_t* ew = h_contig.data() + size_t(e) * wb_aligned;
                    for (int r = 0; r < kNo; ++r) {
                        uint8_t* row = ew + size_t(r) * row_b;
                        for (int b = 0; b < kNi / 32; ++b) {
                            uint8_t* blk = row + size_t(b) * 34;
                            // fp16 scale ~ 0.03125 * (1 + (e+b)%3): 0x2800 (1/32), 0x2C00 (1/16), 0x2E00 (3/32)
                            const uint16_t scales[3] = {0x2800u, 0x2C00u, 0x2E00u};
                            const uint16_t sc = scales[(e + r + b) % 3];
                            std::memcpy(blk, &sc, 2);
                            for (int k = 0; k < 32; ++k) {
                                blk[2 + k] = (uint8_t) (int8_t) (((e * 19 + r * 7 + b * 11 + k * 5) % 25) - 12);
                            }
                        }
                    }
                }

                // Allocate 3 distinct Metal slab buffers (2 experts per slab with non-zero offsets) + 4 MiB sentinel.
                const size_t slab_off0 = 64, slab_off1 = slab_off0 + wb_aligned + 48;
                const size_t slab_sz = slab_off1 + wb_aligned + 256;
                uint8_t* slabs[3] = {};
                for (int s = 0; s < 3; ++s) {
                    slabs[s] = static_cast<uint8_t*>(se.test_dmalloc(slab_sz, "test mul_at slab"));
                    std::memset(g::host_view(slabs[s]), 0xA5, slab_sz);
                }
                void* sentinel = se.test_dmalloc(4 * kMiB, "test scoped residency sentinel");
                (void) sentinel;
                uint8_t* d_contig = static_cast<uint8_t*>(se.test_dmalloc(h_contig.size() + 256, "test mul_at contig"));
                std::memcpy(g::host_view(d_contig), h_contig.data(), h_contig.size());

                // Scatter experts across all 3 slabs in non-trivial order: e=0..5 -> slab {2, 0, 1, 2, 1, 0}.
                const int slab_of[kExp] = {2, 0, 1, 2, 1, 0};
                const size_t off_of[kExp] = {slab_off0, slab_off0, slab_off0, slab_off1, slab_off1, slab_off1};
                int64_t h_ptrs[kExp] = {};
                for (int e = 0; e < kExp; ++e) {
                    uint8_t* dst = slabs[slab_of[e]] + off_of[e];
                    std::memcpy(g::host_view(dst), h_contig.data() + size_t(e) * wb_aligned, wb);
                    h_ptrs[e] = (int64_t) (uintptr_t) dst;
                }
                int64_t* d_ptrs = static_cast<int64_t*>(se.test_dmalloc(size_t(kExp) * sizeof(int64_t), "test d_ptrs"));
                std::memcpy(g::host_view(d_ptrs), h_ptrs, sizeof(h_ptrs));
                const void* slab_bases[3] = {slabs[0], slabs[1], slabs[2]};
                ck(g::metal::register_indirect(d_ptrs, slab_bases, 3));

                // Prepare inputs and bounds (including an empty expert count=0).
                const int32_t counts[kExp] = {5, 11, 0, 9, 17, 6};
                int32_t bounds[kExp + 1] = {0};
                int max_r = 0;
                for (int e = 0; e < kExp; ++e) {
                    bounds[e + 1] = bounds[e] + counts[e];
                    max_r = std::max(max_r, counts[e]);
                }
                const int total_r = bounds[kExp];
                float* d_x = static_cast<float*>(se.test_dmalloc(size_t(total_r) * kNi * sizeof(float), "test mul_at x"));
                float* h_x = static_cast<float*>(g::host_view(d_x));
                for (int i = 0; i < total_r * kNi; ++i) h_x[i] = std::sin(0.13f * float(i + 1)) * 0.5f;
                void* d_qx = se.test_dmalloc(strata::poly::Mmq::q8_bytes(total_r, kNi), "test mul_at qx");
                int32_t* d_bounds = static_cast<int32_t*>(se.test_dmalloc((kExp + 1) * sizeof(int32_t), "test bounds"));
                std::memcpy(g::host_view(d_bounds), bounds, sizeof(bounds));
                int32_t* d_ids = static_cast<int32_t*>(se.test_dmalloc(size_t(total_r) * sizeof(int32_t), "test ids"));
                int32_t* h_ids = static_cast<int32_t*>(g::host_view(d_ids));
                for (int r = 0; r < total_r; ++r) h_ids[r] = (r * 13 + 3) % total_r;
                const size_t y_bytes = size_t(total_r) * kNo * sizeof(float);
                float* d_y_ref = static_cast<float*>(se.test_dmalloc(y_bytes, "test y_ref"));
                float* d_y_slab = static_cast<float*>(se.test_dmalloc(y_bytes, "test y_slab"));
                std::memset(g::host_view(d_y_ref), 0, y_bytes);
                std::memset(g::host_view(d_y_slab), 0, y_bytes);

                strata::poly::Mmq mmq;
                void* st = se.test_stream();
                strata::poly::Mmq::quantize(d_x, nullptr, d_qx, kTypeQ8, kNi, kNi, total_r, st);
                mmq.mul(d_contig, kTypeQ8, kNo, kNi, wb_aligned, kExp, d_qx, d_bounds, d_ids, total_r, max_r, d_y_ref,
                        kNo, st, nullptr);
                ck(g::stream_synchronize(static_cast<g::Stream>(st)));

                // Dispatch multi-slab pointer-table mul_at across all 6 experts in 3 distinct MTLBuffers!
                mmq.mul_at(nullptr, d_ptrs, kTypeQ8, kNo, kNi, kExp, d_qx, d_bounds, d_ids, total_r, max_r, d_y_slab,
                           kNo, st, nullptr);
                ck(g::stream_synchronize(static_cast<g::Stream>(st)));
                require(std::memcmp(g::host_view(d_y_slab), g::host_view(d_y_ref), y_bytes) == 0,
                        "multi-slab Mmq::mul_at(nullptr, d_ptrs) output did not match reference bit-for-bit");
                require(g::metal::testing::last_residency_bytes() < g::metal::testing::allocated_bytes(),
                        "multi-slab Mmq::mul_at fell back to global residency set instead of scoped indirect residency");

                // Also verify non-zero pointer-table slice (d_ptrs + 2, 4 experts across slabs 1, 2, 1, 0)!
                float* d_y_slice = static_cast<float*>(se.test_dmalloc(y_bytes, "test y_slice"));
                std::memcpy(g::host_view(d_y_slice), g::host_view(d_y_ref), y_bytes);
                // Zero only the rows belonging to experts 2..5 before slicing
                float* hs = static_cast<float*>(g::host_view(d_y_slice));
                for (int r = bounds[2]; r < bounds[kExp]; ++r) {
                    std::memset(hs + size_t(h_ids[r]) * kNo, 0, size_t(kNo) * sizeof(float));
                }
                mmq.mul_at(nullptr, d_ptrs + 2, kTypeQ8, kNo, kNi, kExp - 2, d_qx, d_bounds + 2, d_ids, total_r, max_r,
                           d_y_slice, kNo, st, nullptr);
                ck(g::stream_synchronize(static_cast<g::Stream>(st)));
                require(std::memcmp(g::host_view(d_y_slice), g::host_view(d_y_ref), y_bytes) == 0,
                        "offset-sliced multi-slab Mmq::mul_at(nullptr, d_ptrs + 2) did not match reference bit-for-bit");
                require(g::metal::testing::last_residency_bytes() < g::metal::testing::allocated_bytes(),
                        "offset-sliced multi-slab Mmq::mul_at fell back to global residency set");
            }

            // 6. Exact slab packing / kTail accounting regression: 100 x 3 MiB experts @ 16 MiB slabs -> 20 slabs,
            //    all 100 experts cached (no last-expert drop from naive (arena / slab_cfg) + 1 underestimate!).
            {
                struct ScopedEnv {
                    const char* name;
                    std::string prev;
                    bool had = false;
                    ScopedEnv(const char* n, const char* v) : name(n) {
                        if (const char* p = std::getenv(n)) { prev = p; had = true; }
                        setenv(n, v, 1);
                    }
                    ~ScopedEnv() {
                        if (had) setenv(name, prev.c_str(), 1);
                        else unsetenv(name);
                    }
                };
                ScopedEnv slab16("STRATA_METAL_SLAB_MIB", "16");

                MemoryEngine pk(/*use_real_resize=*/true);
                pk.total_ram = 64 * kGiB;
                pk.host = 32 * kGiB;
                pk.small_host = 32 * kGiB;
                // 100 experts * (3 * 1 MiB + 256 tail) = 300 MiB + 25,600 B; 5 experts/slab @ 16 MiB -> 20 slabs!
                pk.slab_pattern_fixture(/*n_exp=*/100, /*mat_bytes=*/size_t(1) << 20);
                require(pk.cached_experts() == 100 && pk.is_all_cached(),
                        "exact slab packing: 100 x 3 MiB experts @ 16 MiB slabs must cache all 100 experts");
                require(pk.slab_count() == 20,
                        "exact slab packing: 100 x 3 MiB experts @ 16 MiB slabs must pack into exactly 20 slabs");
                // Also verify tight metal_cache_limit_ == exact packed slab bytes still caches all 100 experts.
                const size_t exact_slab_bytes = pk.cache_bytes();
                pk.refill_with_limit(exact_slab_bytes);
                require(pk.cached_experts() == 100 && pk.is_all_cached() && pk.slab_count() == 20,
                        "exact slab packing: tight limit == exact packed bytes must still cache all 100 experts");

                // 7. Small surplus (+100 MiB) under metal_compute_target_cache_bytes() / metal_resize_cache(SIZE_MAX)
                //    with held > 512 MiB must NOT shrink due to kMetalRefillCushion (256 MiB)!
                MemoryEngine cs(/*use_real_resize=*/true);
                cs.total_ram = 64 * kGiB;
                cs.host = 32 * kGiB;
                cs.small_host = 32 * kGiB;
                // 180 experts * 3 MiB ~ 540 MiB (> 512 MiB threshold where kMetalRefillCushion applies).
                cs.slab_pattern_fixture(/*n_exp=*/180, /*mat_bytes=*/size_t(1) << 20);
                require(cs.cached_experts() == 180 && cs.cache_bytes() > (size_t(512) << 20),
                        "small-surplus fixture must exceed 512 MiB cushion threshold");
                const size_t held_before = cs.cache_bytes();
                const size_t slabs_before = cs.slab_count();
                // host_avail = host_reserve (4 GiB) + 100 MiB -> raw host_target = held + 100 MiB (surplus < 256 MiB cushion).
                cs.host = (size_t(4) << 30) + (size_t(100) << 20);
                cs.small_host = cs.host;
                const size_t computed = cs.test_compute_target(/*for_runtime_mind=*/false);
                require(computed == held_before,
                        "kMetalRefillCushion must not reduce a +100 MiB surplus below held");
                cs.test_resize_cache(SIZE_MAX);
                require(cs.cache_bytes() == held_before && cs.slab_count() == slabs_before &&
                            cs.cached_experts() == 180,
                        "metal_resize_cache(SIZE_MAX) shrunk cache despite +100 MiB surplus");
            }

            // 8. Request-boundary (allow_grow=false, mid_gen=false) vs mid-gen (allow_grow=false, mid_gen=true),
            //    --max-vram-mib runtime enforcement, and sustained 1 s swapout-window thrash detection.
            {
                constexpr uint64_t total_24g = 24 * kGiB;
                const size_t non_cache = 3000 * kMiB;

                // 8a. Request-boundary (allow_grow=false, mid_gen=false): shrinks on non-emergency pressure,
                //     updates VM swap baseline, is NOT 500 ms mid-gen throttled, and still blocks growth!
                MemoryEngine rb;
                rb.total_ram = total_24g;
                rb.policy_fixture();
                rb.set_cache_bytes(5500 * kMiB);
                rb.mock_metal_used = non_cache + 5500 * kMiB;
                rb.host = 2000 * kMiB;
                rb.small_host = 2000 * kMiB; // 1072 MiB below 3072 MiB host_reserve -> shrink-host
                rb.set_swap_baseline(1000 * kMiB, 1000 * kMiB, 50 * kMiB);
                rb.mock_vm_stats = {5000 * kMiB, 3000 * kMiB, 2000 * kMiB, 1020 * kMiB, true, 2, 60 * kMiB};

                // Mid-gen (mid_gen=true) defers non-emergency shrink-host and preserves baselines.
                require(!rb.mind_at(100000, /*allow_grow=*/false, /*mid_gen=*/true) && rb.resizes == 0 &&
                            rb.swap_prev() == 1000 * kMiB,
                        "8a: mid-gen call must defer non-emergency shrink-host and preserve swap baseline");
                // Request boundary 100 ms later (within 500 ms mid-gen window!) MUST shrink immediately!
                require(rb.mind_at(100100, /*allow_grow=*/false, /*mid_gen=*/false) && rb.resizes == 1 &&
                            rb.resized_to == (5500 - 1072) * kMiB,
                        "8a: request-boundary (allow_grow=false, mid_gen=false) must execute non-emergency shrink");
                // Request boundary with abundant headroom STILL blocks growth while advancing swap baseline.
                rb.set_cache_bytes(2000 * kMiB);
                rb.mock_metal_used = non_cache + 2000 * kMiB;
                rb.host = 14 * kGiB;
                rb.small_host = 14 * kGiB;
                rb.mock_vm_stats = {3000 * kMiB, 1000 * kMiB, 14 * kGiB, 1050 * kMiB, true, 1, 70 * kMiB};
                require(!rb.mind_at(200000, /*allow_grow=*/false, /*mid_gen=*/false) && rb.resizes == 1 &&
                            rb.swap_prev() == 1050 * kMiB && rb.swapout_prev() == 70 * kMiB,
                        "8a: request-boundary (allow_grow=false, mid_gen=false) must block growth and update VM baselines");

                // 8b. --max-vram-mib enforced in metal_mind_memory() (clamps growth and enforces shrink).
                MemoryEngine mv;
                mv.total_ram = 36 * kGiB;
                mv.policy_fixture();
                mv.set_max_vram_mib(6000); // max_vram = 6000 MiB, non_cache = 3000 MiB -> max_cache = 3000 MiB
                mv.set_cache_bytes(1500 * kMiB);
                mv.mock_metal_used = non_cache + 1500 * kMiB;
                mv.host = 20 * kGiB;
                mv.small_host = 20 * kGiB;
                mv.mock_vm_stats = {4 * kGiB, 2 * kGiB, 20 * kGiB, 0, true, 1, 0};
                // safe_grow_target = 3000 - 512 = 2488 MiB (delta 988 MiB < 1024 MiB fast threshold -> 2 calm samples).
                require(!mv.mind_at(100000, /*allow_grow=*/true, /*mid_gen=*/false) && mv.resizes == 0 &&
                            mv.growth_samples() == 1,
                        "8b: 1st sample under --max-vram-mib clamp should arm confirmation");
                require(mv.mind_at(105000, /*allow_grow=*/true, /*mid_gen=*/false) && mv.resizes == 1 &&
                            mv.resized_to == 3000 * kMiB - strata::poly::kMetalGrowHeadroomBytes,
                        "8b: --max-vram-mib must clamp runtime growth target in metal_mind_memory()");
                mv.set_cache_bytes(4000 * kMiB);
                mv.mock_metal_used = non_cache + 4000 * kMiB;
                require(mv.mind_at(200000, /*allow_grow=*/false, /*mid_gen=*/false) && mv.resizes == 2 &&
                            mv.resized_to == 3000 * kMiB,
                        "8b: --max-vram-mib must shrink excess cache in metal_mind_memory()");

                // 8c. Sustained 1 s swapout thrashing (+64 MiB/poll x 5 = 320 MiB > 256 MiB window) escalates to -2 GiB trim!
                MemoryEngine st;
                const uint64_t total_16g = 16 * kGiB;
                const size_t cap16 = size_t((total_16g / 100) * 48 + ((total_16g % 100) * 48) / 100);
                const size_t dense_st = 2200 * kMiB;
                const size_t mild_cap_cache = (cap16 - 1024 * kMiB) - dense_st; // held right at -1 GiB mild trim
                const size_t severe_cap_cache = (cap16 - 2048 * kMiB) - dense_st;
                st.total_ram = total_16g;
                st.policy_fixture();
                st.set_cache_bytes(mild_cap_cache);
                st.mock_metal_used = dense_st + mild_cap_cache;
                st.host = 8 * kGiB;
                st.small_host = 8 * kGiB;
                st.set_swap_baseline(8 * kGiB, 8 * kGiB, 100 * kMiB);
                // First 4 polls (+64 MiB each -> +256 MiB == 2*128 MiB, not strictly >): stays at mild -1 GiB cap.
                for (int k = 1; k <= 4; ++k) {
                    st.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 8 * kGiB, true, 2,
                                        uint64_t(100 + 64 * k) * kMiB};
                    require(!st.mind_at(100000 + uint64_t(k) * 1000, /*allow_grow=*/false, /*mid_gen=*/false) &&
                                st.resizes == 0,
                            "8c: <= 256 MiB cumulative swapout stays on mild -1 GiB cap");
                }
                // 5th poll (+320 MiB > 256 MiB sustained swapout window): escalates to severe -2 GiB cap and shrinks!
                st.mock_vm_stats = {2500 * kMiB, 1500 * kMiB, 8 * kGiB, 8 * kGiB, true, 2,
                                    uint64_t(100 + 64 * 5) * kMiB};
                require(st.mind_at(105000, /*allow_grow=*/false, /*mid_gen=*/false) && st.resizes == 1 &&
                            st.resized_to == severe_cap_cache,
                        "8c: > 256 MiB sustained swapout window must escalate to severe -2 GiB trim");
            }
            {
                // 9. Balanced Metal KV growth host_reclaim_hook_ & wired/pageable pending-free integration.
                constexpr uint64_t kMiB = uint64_t(1) << 20;
                constexpr uint64_t kGiB = uint64_t(1) << 30;
                constexpr uint64_t total_16g = 16 * kGiB;
                constexpr size_t kPeak8192 = size_t(64) << 10; // sequential max(8192*8, 4096*8 + 4096*4) = 64 KiB

                // 9a. Ample headroom: hook must NEVER be invoked.
                {
                    MemoryEngine ample;
                    ample.total_ram = total_16g;
                    ample.mock_metal_used = 2 * kGiB;
                    ample.host = 6 * kGiB;
                    ample.small_host = 6 * kGiB;
                    ample.mock_vm_stats = {3 * kGiB, 1 * kGiB, 6 * kGiB, 0, true, 1, 0};
                    int calls = 0;
                    ample.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++calls;
                        return size_t(1) << 30;
                    });
                    ample.grow(4097);
                    require(ample.covered() == 8192 && calls == 0 && !ample.pending_free_active(),
                            "9a: ample headroom must not invoke host_reclaim_hook_");
                }

                // 9b. Dense model (exp_ == nullptr) with clamped-zero avail < host_reserve (1536 MiB)
                //     and 100% lagging XNU VM counters: hook receives FULL unclamped deficit (below_res + peak),
                //     pageable pending-free recovers headroom cleanly, and metal_pending_free_ resets on exit.
                {
                    MemoryEngine dense;
                    dense.total_ram = total_16g;
                    dense.mock_metal_used = 2 * kGiB;
                    const size_t hres16 = dense.host_reserve(); // 1536 MiB
                    const size_t below_res = size_t(200) << 10; // 200 KiB below reserve -> room clamped to 0
                    const uint64_t avail0 = uint64_t(hres16 - below_res);
                    dense.host = avail0;
                    dense.small_host = avail0;
                    // wired (6000) + comp (4800) > 65% of 16 GiB -> stays strictly on file_backed (avail0).
                    dense.mock_vm_stats = {6000 * kMiB, 4800 * kMiB, avail0, 3000 * kMiB, true, 2, 0};

                    int calls = 0;
                    size_t seen_need = 0;
                    dense.set_host_reclaim_hook([&](size_t need) -> size_t {
                        ++calls;
                        seen_need = need;
                        // Simulate 100% lagging XNU counters: dense.host stays unchanged!
                        return below_res + kPeak8192 + (size_t(16) << 10);
                    });
                    dense.grow(4097);
                    require(calls == 1 && seen_need == below_res + kPeak8192,
                            "9b: dense model hook must receive full unclamped avail_need across host_reserve");
                    require(dense.covered() == 8192 && !dense.pending_free_active(),
                            "9b: dense model KV growth should succeed via pageable pending-free and restore snapshot");
                }

                // 9c. P0 #1 OOM guard invariant on real metal_cover(): pageable heap free must NEVER reduce
                //     effective wired_bytes below the 65% (wired + comp) threshold to jump to reclaimable_bytes!
                {
                    MemoryEngine guarded;
                    guarded.total_ram = total_16g;
                    guarded.mock_metal_used = 2 * kGiB;
                    // wired (6000) + comp (4800) = 10800 MiB > 65% (10649 MiB); file_backed = 1200 MiB, reclaim = 4500 MiB.
                    guarded.host = 1200 * kMiB;
                    guarded.small_host = 1200 * kMiB;
                    guarded.mock_vm_stats = {6000 * kMiB, 4800 * kMiB, 4500 * kMiB, 2000 * kMiB, true, 2, 0};
                    int calls = 0;
                    guarded.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++calls;
                        // Free 200 MiB pageable heap: 1200 + 200 = 1400 MiB < 1536 MiB reserve (still short!).
                        // If pageable free wrongly lowered wired_bytes, 5800 + 4800 = 10600 <= 10649 would jump to 4700 MiB!
                        return size_t(200) * kMiB;
                    });
                    bool threw_kvfull = false;
                    try {
                        guarded.grow(4097);
                    } catch (const strata::poly::KvFull&) {
                        threw_kvfull = true;
                    }
                    require(calls == 1 && threw_kvfull && guarded.covered() == 4096 && !guarded.pending_free_active(),
                            "9c: pageable free must not disengage 65% wired+compressor OOM guard in metal_cover()");
                }

                // 9d. Process-local cap_room-only bottleneck: host_reclaim_hook_ must NOT be called.
                {
                    MemoryEngine cap_only;
                    cap_only.total_ram = total_16g;
                    const size_t cap16 = cap_only.small_cap();
                    cap_only.mock_metal_used = cap16 - (size_t(16) << 10); // cap_room = 16 KiB < 64 KiB peak
                    cap_only.host = 8 * kGiB;
                    cap_only.small_host = 8 * kGiB;
                    cap_only.mock_vm_stats = {3 * kGiB, 1 * kGiB, 8 * kGiB, 0, true, 1, 0};
                    int calls = 0;
                    cap_only.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++calls;
                        return size_t(512) * kMiB;
                    });
                    bool threw_kvfull = false;
                    try {
                        cap_only.grow(4097);
                    } catch (const strata::poly::KvFull&) {
                        threw_kvfull = true;
                    }
                    require(calls == 0 && threw_kvfull && cap_only.covered() == 4096,
                            "9d: cap_room-only shortfall must not invoke host_reclaim_hook_");
                }

                // 9e. Hook clearing via set_host_reclaim_hook({}): previous callback is no longer invoked.
                {
                    MemoryEngine cleared;
                    cleared.total_ram = total_16g;
                    cleared.mock_metal_used = 2 * kGiB;
                    cleared.host = 1000 * kMiB;
                    cleared.small_host = 1000 * kMiB;
                    cleared.mock_vm_stats = {6000 * kMiB, 4800 * kMiB, 1000 * kMiB, 2000 * kMiB, true, 2, 0};
                    int calls = 0;
                    cleared.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++calls;
                        return size_t(1) << 30;
                    });
                    cleared.set_host_reclaim_hook({});
                    bool threw_kvfull = false;
                    try {
                        cleared.grow(4097);
                    } catch (const strata::poly::KvFull&) {
                        threw_kvfull = true;
                    }
                    require(calls == 0 && threw_kvfull && cleared.covered() == 4096,
                            "9e: cleared host_reclaim_hook_ must not be called");
                }

                // 9f. MoE Step 1 wired shrink with 100% lagging XNU VM counters credits wired pending-free
                //     so KV growth succeeds without needlessly invoking host_reclaim_hook_.
                {
                    MemoryEngine moe_lag;
                    moe_lag.total_ram = total_16g;
                    moe_lag.attach_mock_exp(1024 * kMiB);
                    moe_lag.mock_metal_used = 2 * kGiB;
                    const size_t hres16 = moe_lag.host_reserve(); // 1536 MiB
                    moe_lag.host = hres16 + (size_t(16) << 10);   // room = 16 KiB < 64 KiB peak
                    moe_lag.small_host = moe_lag.host;
                    moe_lag.mock_vm_stats = {5000 * kMiB, 2000 * kMiB, hres16 + (size_t(16) << 10), 1000 * kMiB,
                                             true, 1, 0};
                    // Resize shrinks metal_cache_bytes_ by 512 MiB, while host & mock_vm_stats lag completely!
                    moe_lag.on_resize = [&](size_t) {};
                    int hook_calls = 0;
                    moe_lag.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++hook_calls;
                        return size_t(512) * kMiB;
                    });
                    moe_lag.grow(4097);
                    require(moe_lag.resizes == 1 && moe_lag.resized_to == 512 * kMiB && moe_lag.covered() == 8192,
                            "9f: MoE Step 1 wired shrink under lagging XNU counters should grow KV via wired pending-free");
                    require(hook_calls == 0 && !moe_lag.pending_free_active(),
                            "9f: MoE Step 1 wired shrink satisfying peak must not needlessly invoke host_reclaim_hook_");
                }

                // 9g. MoE wired shrink + residual deficit falling through to host_reclaim_hook_:
                //     wired pending-free credit (256 MiB) stays active while computing the residual host reclaim
                //     target (244 MiB + peak, NOT 500 MiB + peak) and composes with pageable free without double-count.
                {
                    MemoryEngine fused;
                    fused.total_ram = total_16g;
                    fused.attach_mock_exp(256 * kMiB);
                    fused.mock_metal_used = 2 * kGiB;
                    const size_t hres16 = fused.host_reserve(); // 1536 MiB
                    const size_t below_res = size_t(500) * kMiB;
                    const uint64_t avail0 = uint64_t(hres16 - below_res); // 1036 MiB
                    fused.host = avail0;
                    fused.small_host = avail0;
                    // wired (6200) - 256 + comp (4800) = 10744 MiB > 65% (10649 MiB) -> stays strictly on file_backed.
                    fused.mock_vm_stats = {6200 * kMiB, 4800 * kMiB, avail0, 3000 * kMiB, true, 2, 0};
                    int hook_calls = 0;
                    size_t seen_need = 0;
                    const size_t expected_residual = (below_res - size_t(256) * kMiB) + kPeak8192;
                    fused.set_host_reclaim_hook([&](size_t need) -> size_t {
                        ++hook_calls;
                        seen_need = need;
                        return expected_residual + (size_t(16) << 10);
                    });
                    fused.grow(4097);
                    require(fused.cache_bytes() == 0 && fused.covered() == 8192,
                            "9g: MoE shrink + residual host reclaim should compose wired+pageable pending-free and grow KV");
                    require(hook_calls == 1 && seen_need == expected_residual,
                            "9g: host_reclaim_hook_ must receive exact residual deficit after wired shrink credit");
                    require(!fused.pending_free_active(),
                            "9g: nested wired+pageable MetalPendingFreeGuard must restore metal_pending_free_");
                }

                // 9h. Frozen experts (`exp_ && freeze_experts_`): host_reclaim_hook_ rescues KV growth without
                //     touching experts when it covers the deficit, and preserves the frozen-experts KvFull when not.
                {
                    MemoryEngine frozen_ok;
                    frozen_ok.total_ram = total_16g;
                    frozen_ok.attach_mock_exp(512 * kMiB);
                    frozen_ok.freeze_policy();
                    frozen_ok.mock_metal_used = 2 * kGiB;
                    const size_t hres16 = frozen_ok.host_reserve();
                    const size_t below_res = size_t(200) << 10;
                    const uint64_t avail0 = uint64_t(hres16 - below_res);
                    frozen_ok.host = avail0;
                    frozen_ok.small_host = avail0;
                    frozen_ok.mock_vm_stats = {6000 * kMiB, 4800 * kMiB, avail0, 3000 * kMiB, true, 2, 0};
                    int calls = 0;
                    frozen_ok.set_host_reclaim_hook([&](size_t need) -> size_t {
                        ++calls;
                        return need + (size_t(16) << 10);
                    });
                    frozen_ok.grow(4097);
                    require(calls == 1 && frozen_ok.resizes == 0 && frozen_ok.cache_bytes() == 512 * kMiB &&
                                frozen_ok.covered() == 8192 && !frozen_ok.pending_free_active(),
                            "9h: frozen experts with sufficient host reclaim must grow KV without shrinking experts");

                    MemoryEngine frozen_oom;
                    frozen_oom.total_ram = total_16g;
                    frozen_oom.attach_mock_exp(512 * kMiB);
                    frozen_oom.freeze_policy();
                    frozen_oom.mock_metal_used = 2 * kGiB;
                    frozen_oom.host = avail0;
                    frozen_oom.small_host = avail0;
                    frozen_oom.mock_vm_stats = {6000 * kMiB, 4800 * kMiB, avail0, 3000 * kMiB, true, 2, 0};
                    int oom_calls = 0;
                    frozen_oom.set_host_reclaim_hook([&](size_t) -> size_t {
                        ++oom_calls;
                        return 0;
                    });
                    std::string err;
                    try {
                        frozen_oom.grow(4097);
                    } catch (const strata::poly::KvFull& e) {
                        err = e.what();
                    }
                    require(oom_calls == 1 && frozen_oom.resizes == 0 && frozen_oom.covered() == 4096 &&
                                err.find("frozen experts") != std::string::npos && !frozen_oom.pending_free_active(),
                            "9h: frozen experts with insufficient host reclaim must preserve frozen-experts KvFull error");
                }

                // 10. Metal trim_card_kv(), projected_step_kv_bytes(), and ensure_vram_for_kv()
                {
                    // 10a. < 32 MiB shrink is a no-op even after 2-turn hysteresis.
                    {
                        MemoryEngine small_kv;
                        small_kv.grow(10000);
                        require(small_kv.covered() == 12288, "10a: expected growth to 12288 rows");
                        void* const old_key = small_kv.key;
                        require(small_kv.test_trim_card_kv(16) == 0 && small_kv.covered() == 12288,
                                "10a: turn 1 hysteresis must not shrink");
                        require(small_kv.test_trim_card_kv(16) == 0 && small_kv.covered() == 12288 &&
                                    small_kv.key == old_key,
                                "10a: shrink below 32 MiB threshold must be a no-op");
                    }

                    // 10b. >= 32 MiB shrink obeys 2-turn hysteresis, preserves live rows byte-for-byte,
                    //      zeroes draft tail, keeps fixed seq_alloc ring untouched, and skips when !kv_grow.
                    {
                        constexpr size_t kKeyB = 8192;
                        constexpr size_t kValB = 4096;
                        MemoryEngine big_kv(/*balanced=*/true, /*whole=*/false, kKeyB, kValB, /*with_draft=*/true);
                        big_kv.grow(10000);
                        require(big_kv.covered() == 12288 && big_kv.capacity() == 12288 * kKeyB,
                                "10b: expected 12288-row allocation");
                        void* const ring_before = big_kv.ring;
                        const size_t allocs_before = big_kv.allocations();

                        constexpr int64_t kLive = 32;
                        std::vector<uint8_t> exp_k(size_t(kLive) * kKeyB);
                        std::vector<uint8_t> exp_v(size_t((kLive + 1) / 2) * kValB);
                        std::vector<uint8_t> exp_d(size_t(kLive) * kValB);
                        for (size_t i = 0; i < exp_k.size(); ++i) exp_k[i] = uint8_t((i * 131 + 17) & 0xFF);
                        for (size_t i = 0; i < exp_v.size(); ++i) exp_v[i] = uint8_t((i * 73 + 41) & 0xFF);
                        for (size_t i = 0; i < exp_d.size(); ++i) exp_d[i] = uint8_t((i * 53 + 9) & 0xFF);
                        std::vector<uint8_t> dirty_tail(size_t(64) * kValB, 0xCCu);

                        ck(g::memcpy_sync(big_kv.key, exp_k.data(), exp_k.size(), g::kHostToDevice));
                        ck(g::memcpy_sync(big_kv.value, exp_v.data(), exp_v.size(), g::kHostToDevice));
                        ck(g::memcpy_sync(big_kv.draft_key, exp_d.data(), exp_d.size(), g::kHostToDevice));
                        ck(g::memcpy_sync(static_cast<uint8_t*>(big_kv.draft_key) + exp_d.size(),
                                          dirty_tail.data(), dirty_tail.size(), g::kHostToDevice));

                        // Turn 1: records kv_reach_ = kLive; max(kLive, 10000) keeps 12288 rows.
                        big_kv.set_ahead_pos_for_test(kLive);
                        require(big_kv.test_trim_card_kv(kLive) == 0 && big_kv.covered() == 12288,
                                "10b: turn 1 hysteresis must keep 12288 rows");

                        // Turn 2: confirms short reach, shrinks 12288 -> 4096 rows sequentially.
                        const size_t expected_freed = size_t(8192) * kKeyB + size_t(4096) * kValB + size_t(8192) * kValB;
                        const size_t freed = big_kv.test_trim_card_kv(kLive);
                        require(freed == expected_freed, "10b: trim_card_kv must return exact freed byte total");
                        require(big_kv.covered() == 4096 && big_kv.capacity() == 4096 * kKeyB,
                                "10b: trim_card_kv must update kv_rows_ and buffer capacities to 4096 rows");
                        require(big_kv.ahead_pos_for_test() == -1,
                                "10b: trim_card_kv must invalidate ahead_pos_ after zeroing draft tail");
                        require(big_kv.ring == ring_before && big_kv.allocations() == allocs_before,
                                "10b: fixed seq_alloc ring and allocation count must remain intact");

                        std::vector<uint8_t> got_k(exp_k.size()), got_v(exp_v.size()), got_d(exp_d.size());
                        std::vector<uint8_t> got_tail(dirty_tail.size(), 0xFFu);
                        ck(g::memcpy_sync(got_k.data(), big_kv.key, got_k.size(), g::kDeviceToHost));
                        ck(g::memcpy_sync(got_v.data(), big_kv.value, got_v.size(), g::kDeviceToHost));
                        ck(g::memcpy_sync(got_d.data(), big_kv.draft_key, got_d.size(), g::kDeviceToHost));
                        ck(g::memcpy_sync(got_tail.data(),
                                          static_cast<uint8_t*>(big_kv.draft_key) + exp_d.size(), got_tail.size(),
                                          g::kDeviceToHost));
                        require(got_k == exp_k && got_v == exp_v && got_d == exp_d,
                                "10b: live KV rows must be preserved byte-for-byte after shrink");
                        require(std::all_of(got_tail.begin(), got_tail.end(), [](uint8_t b) { return b == 0; }),
                                "10b: draft KV tail beyond live rows must be zeroed after shrink");

                        // 10b-2. Passing end < pos_ must floor with pos_, never truncating live [0, pos_) rows.
                        {
                            MemoryEngine floored(/*balanced=*/true, /*whole=*/false, kKeyB, kValB, /*with_draft=*/true);
                            floored.grow(10000);
                            floored.set_position(5000);
                            floored.set_ahead_pos_for_test(5000);
                            std::vector<uint8_t> row4999(kKeyB);
                            for (size_t i = 0; i < kKeyB; ++i) row4999[i] = uint8_t((i * 29 + 7) & 0xFF);
                            ck(g::memcpy_sync(static_cast<uint8_t*>(floored.key) + size_t(4999) * kKeyB,
                                              row4999.data(), row4999.size(), g::kHostToDevice));

                            // Turn 1: kv_reach_ floored at pos_=5000; max(5000, 10000) keeps 12288 rows.
                            require(floored.test_trim_card_kv(1) == 0 && floored.covered() == 12288,
                                    "10b-2: turn 1 hysteresis must keep 12288 rows");
                            // Turn 2: max(floor_end=5000, before=5000) -> 8192 rows (>= pos_=5000, NOT 4096!).
                            const size_t exp_floor_freed =
                                size_t(4096) * kKeyB + size_t(2048) * kValB + size_t(4096) * kValB;
                            require(floored.test_trim_card_kv(1) == exp_floor_freed && floored.covered() == 8192,
                                    "10b-2: trim_card_kv(end < pos_) must shrink only down to kv_rows_for(pos_)");
                            require(floored.ahead_pos_for_test() == -1,
                                    "10b-2: trim_card_kv must clear ahead_pos_ on shrink");
                            std::vector<uint8_t> got_row4999(kKeyB, 0u);
                            ck(g::memcpy_sync(got_row4999.data(),
                                              static_cast<uint8_t*>(floored.key) + size_t(4999) * kKeyB,
                                              got_row4999.size(), g::kDeviceToHost));
                            require(got_row4999 == row4999,
                                    "10b-2: live row at pos_-1 must survive trim_card_kv(end < pos_) intact");
                            // Turn 3: cannot shrink below 8192 while pos_ == 5000.
                            require(floored.test_trim_card_kv(1) == 0 && floored.covered() == 8192,
                                    "10b-2: repeated trim_card_kv(1) while pos_==5000 must stay at 8192 rows");
                        }

                        // Whole-context (!kv_grow) engine must never trim.
                        MemoryEngine whole_kv(/*balanced=*/true, /*whole=*/true, kKeyB, kValB);
                        require(whole_kv.test_trim_card_kv(1) == 0 && whole_kv.test_trim_card_kv(1) == 0,
                                "10b: trim_card_kv must return 0 when !kv_grow");
                    }

                    // 10c. Metal projected_step_kv_bytes(): returns sequential-copy peak across growing sequences,
                    //      0 when end <= kv_rows, deduplicates duplicate seq IDs, respects kv_resident & !kv_grow.
                    {
                        MemoryEngine proj;
                        proj.add_sequence();
                        proj.select(1);
                        proj.set_position(4094);
                        proj.select(0);
                        proj.set_position(4095);

                        const int seq0_only[1] = {0};
                        const int32_t no_guess[1] = {-1};
                        const int32_t one_guess[1] = {42};
                        require(proj.test_projected_step_kv_bytes(seq0_only, 1, no_guess) == 0,
                                "10c: end == kv_rows (4096) must return 0");

                        // 4096 -> 8192 rows: key (32 KiB -> 64 KiB, delta 32 KiB), value (8 KiB -> 16 KiB, delta 8 KiB).
                        // Sequential migration peak per seq = 64 KiB (kPeak8192), net delta per seq = 40 KiB.
                        constexpr size_t kSeqPeak = 8192 * 8;
                        constexpr size_t kSeqNet = 4096 * 8 + 2048 * 4;
                        require(proj.test_projected_step_kv_bytes(seq0_only, 1, one_guess) == kSeqPeak,
                                "10c: single growing seq must report exact sequential-copy peak");

                        const int dup_seqs[2] = {0, 0};
                        const int32_t dup_guess[2] = {42, 42};
                        require(proj.test_projected_step_kv_bytes(dup_seqs, 2, dup_guess) == kSeqPeak,
                                "10c: duplicate sequence IDs must not be double-counted");

                        const int both_seqs[2] = {0, 1};
                        const int multi_drafts[2] = {1, 3};   // seq0: 4095+2=4097, seq1: 4094+4=4098 -> both grow!
                        require(proj.test_projected_step_kv_bytes(both_seqs, 2, nullptr, multi_drafts) ==
                                    kSeqNet + kSeqPeak,
                                "10c: two growing seqs must report max(peak0, net0 + peak1)");

                        proj.set_kv_resident_for_test(4096);
                        require(proj.test_projected_step_kv_bytes(both_seqs, 2, nullptr, multi_drafts) == 0,
                                "10c: kv_resident cap must suppress projected KV growth");

                        MemoryEngine proj_whole(/*balanced=*/true, /*whole=*/true);
                        proj_whole.set_position(4095);
                        require(proj_whole.test_projected_step_kv_bytes(seq0_only, 1, one_guess) == 0,
                                "10c: !kv_grow must return 0");
                    }

                    // 10d. Metal ensure_vram_for_kv() + persistent MetalPendingFreeSnapshot across cover() under
                    //      100% lagging XNU VM counters: shrinks experts once, does not double-evict or false-KvFull,
                    //      and deducts each metal_cover()'s consumed net_delta from the outer pending-free credit.
                    {
                        MemoryEngine ev;
                        ev.total_ram = total_16g;
                        ev.attach_mock_exp(1024 * kMiB);
                        ev.mock_metal_used = 2 * kGiB;
                        const size_t hres16 = ev.host_reserve();
                        ev.host = hres16 + (size_t(16) << 10);
                        ev.small_host = ev.host;
                        ev.mock_vm_stats = {5000 * kMiB, 2000 * kMiB, hres16 + (size_t(16) << 10), 1000 * kMiB,
                                            true, 1, 0};
                        // Lagging XNU counters: on_resize leaves host & mock_vm_stats unchanged!
                        ev.on_resize = [&](size_t) {};

                        ev.add_sequence();
                        ev.select(1);
                        ev.set_position(4095);
                        ev.select(0);
                        ev.set_position(4095);
                        const int both[2] = {0, 1};
                        const int32_t guesses[2] = {7, 9};
                        constexpr size_t kSeqNet = 4096 * 8 + 2048 * 4;
                        constexpr size_t kSeqPeak = 8192 * 8;
                        const size_t proj_peak = ev.test_projected_step_kv_bytes(both, 2, guesses);
                        require(proj_peak == kSeqNet + kSeqPeak,
                                "10d: projected_step_kv_bytes mismatch for 2 growing seqs");

                        require(!ev.test_ensure_vram_for_kv(proj_peak, /*allow_reclaim=*/false),
                                "10d: allow_reclaim=false must fail when headroom < need");
                        strata::poly::MetalPendingFreeSnapshot persisted{};
                        require(ev.test_ensure_vram_for_kv(proj_peak, /*allow_reclaim=*/true, &persisted),
                                "10d: allow_reclaim=true must shrink Metal expert cache and succeed");
                        require(ev.resizes == 1 && !ev.pending_free_active() && persisted.freed_bytes == 512 * kMiB,
                                "10d: standalone ensure_vram_for_kv must shrink once, populate persisted snapshot, and unwind local guard");

                        // Install outer step_impl()-style guard and run both cover() calls under stale XNU stats:
                        // must NOT shrink experts a second time or throw false KvFull, and must deduct 2 * kSeqNet.
                        ev.install_pending_for_test(persisted);
                        ev.select(0);
                        ev.grow(4097);
                        require(ev.covered() == 8192 && ev.resizes == 1 &&
                                    ev.pending_wired_bytes() == 512 * kMiB - kSeqNet,
                                "10d: seq 0 cover() must reuse persisted pending credit and deduct net_delta");
                        ev.select(1);
                        ev.grow(4097);
                        require(ev.covered() == 8192 && ev.resizes == 1 &&
                                    ev.pending_wired_bytes() == 512 * kMiB - 2 * kSeqNet,
                                "10d: seq 1 cover() must reuse remaining pending credit with zero double-eviction");
                        ev.clear_pending_for_test();
                        require(!ev.pending_free_active(), "10d: outer pending-free credit cleared cleanly");
                    }
                }

                // 11. Metal KV CoW (PfxSlab) lifecycle: zero_draft_gap (b.per=1 and b.per=4),
                //     trim_card_kv() under mounted prefix, and release_card_kv() refcount/leak safety.
                {
                    // 11a. zero_draft_gap(from, to) with kv_cow_pfx_ mounted:
                    //      never touches read-only prefix slab, zeroes exact suffix slots for both b.per=1 and b.per=4.
                    {
                        MemoryEngine cow(/*balanced=*/true, /*whole=*/false,
                                         /*key_row_bytes=*/16, /*val_row_bytes=*/8,
                                         /*with_draft=*/true, /*with_kv_cow=*/true);
                        cow.grow(64);
                        cow.set_position(64);
                        const uint64_t sid = cow.capture_kv_cow_prefix(64, 64, nullptr);
                        require(sid != 0 && cow.kv_cow_bound_id() == sid && cow.kv_cow_bound_len() == 64,
                                "11a: capture_kv_cow_prefix must freeze PfxSlab at len=64");
                        // Paint prefix slab draft buffers (buf 2: per=1, buf 3: per=4) with 0x5A.
                        auto* pfx_d1 = static_cast<uint8_t*>(g::host_view(cow.test_kv_cow_pfx_ptr(2)));
                        auto* pfx_d4 = static_cast<uint8_t*>(g::host_view(cow.test_kv_cow_pfx_ptr(3)));
                        require(pfx_d1 && pfx_d4, "11a: prefix slab host_view must be valid");
                        std::memset(pfx_d1, 0x5A, 64 * 8);
                        std::memset(pfx_d4, 0x5A, 16 * 8);

                        // Grow suffix to cover 24 rows (logical 64..88) and paint suffix with 0xA5.
                        cow.grow(88);
                        auto* sfx_d1 = static_cast<uint8_t*>(g::host_view(cow.test_buf_ptr(2)));
                        auto* sfx_d4 = static_cast<uint8_t*>(g::host_view(cow.test_buf_ptr(3)));
                        require(sfx_d1 && sfx_d4, "11a: suffix draft host_view must be valid");
                        const size_t cap1 = cow.test_buf_cap(2);
                        const size_t cap4 = cow.test_buf_cap(3);
                        std::memset(sfx_d1, 0xA5, cap1);
                        std::memset(sfx_d4, 0xA5, cap4);

                        // Pure-prefix range [0, 64): complete no-op on both prefix and suffix.
                        cow.test_zero_draft_gap(0, 64);
                        for (size_t i = 0; i < 64 * 8; ++i)
                            require(pfx_d1[i] == 0x5A, "11a: pure-prefix zero_draft_gap must not mutate pfx_d1");
                        for (size_t i = 0; i < 16 * 8; ++i)
                            require(pfx_d4[i] == 0x5A, "11a: pure-prefix zero_draft_gap must not mutate pfx_d4");
                        for (size_t i = 0; i < 24 * 8; ++i)
                            require(sfx_d1[i] == 0xA5, "11a: pure-prefix zero_draft_gap must not mutate sfx_d1");

                        // Straddling range [52, 76): prefix untouched; suffix [0..12) zeroed (per=1) and [0..3) zeroed (per=4).
                        cow.test_zero_draft_gap(52, 76);
                        for (size_t i = 0; i < 64 * 8; ++i)
                            require(pfx_d1[i] == 0x5A, "11a: straddling zero_draft_gap must not mutate pfx_d1");
                        for (size_t i = 0; i < 16 * 8; ++i)
                            require(pfx_d4[i] == 0x5A, "11a: straddling zero_draft_gap must not mutate pfx_d4");
                        for (size_t i = 0; i < 12 * 8; ++i)
                            require(sfx_d1[i] == 0x00, "11a: sfx_d1 [0..12) must be zeroed");
                        for (size_t i = 12 * 8; i < 24 * 8; ++i)
                            require(sfx_d1[i] == 0xA5, "11a: sfx_d1 [12..24) must stay untouched");
                        for (size_t i = 0; i < 3 * 8; ++i)
                            require(sfx_d4[i] == 0x00, "11a: sfx_d4 [0..3) must be zeroed (per=4)");
                        for (size_t i = 3 * 8; i < 6 * 8; ++i)
                            require(sfx_d4[i] == 0xA5, "11a: sfx_d4 [3..6) must stay untouched (per=4)");
                        cow.release_kv_cow_prefix(sid);
                    }

                    // 11b. trim_card_kv() under mounted PfxSlab shrinks ONLY suffix (>= 32 MiB threshold, 2-turn hysteresis),
                    //      preserves prefix mount and live suffix rows.
                    {
                        MemoryEngine cow_trim(/*balanced=*/true, /*whole=*/false,
                                              /*key_row_bytes=*/8192, /*val_row_bytes=*/16,
                                              /*with_draft=*/false, /*with_kv_cow=*/true);
                        cow_trim.grow(64);
                        cow_trim.set_position(64);
                        const uint64_t sid = cow_trim.capture_kv_cow_prefix(64, 64, nullptr);
                        require(sid != 0, "11b: capture_kv_cow_prefix");
                        // Grow suffix past 8192 rows so suffix buf 0 reaches 12224 * 8192 > 95 MiB.
                        cow_trim.grow(64 + 9000);
                        require(cow_trim.covered() >= 64 + 9000, "11b: expected suffix growth");
                        auto* sfx_before = static_cast<uint8_t*>(g::host_view(cow_trim.test_buf_ptr(0)));
                        require(sfx_before != nullptr, "11b: suffix host_view");
                        for (size_t r = 0; r < 16; ++r) std::memset(sfx_before + r * 8192, int(0x30 + r), 8192);

                        require(cow_trim.test_trim_card_kv(64 + 16) == 0, "11b: turn 1 hysteresis must not shrink");
                        const size_t freed = cow_trim.test_trim_card_kv(64 + 16);
                        require(freed >= (size_t(32) << 20), "11b: turn 2 must shrink oversized CoW suffix >= 32 MiB");
                        require(cow_trim.kv_cow_bound_id() == sid && cow_trim.kv_cow_bound_len() == 64 &&
                                    cow_trim.covered() >= 64 + 16 && cow_trim.covered() < 64 + 9000,
                                "11b: trim_card_kv must keep prefix mounted and shrink suffix cap");
                        auto* sfx_after = static_cast<uint8_t*>(g::host_view(cow_trim.test_buf_ptr(0)));
                        require(sfx_after != nullptr, "11b: shrunk suffix host_view");
                        for (size_t r = 0; r < 16; ++r) {
                            for (size_t b = 0; b < 8192; ++b)
                                require(sfx_after[r * 8192 + b] == uint8_t(0x30 + r),
                                        "11b: trim_card_kv must preserve live suffix rows byte-for-byte");
                        }
                        cow_trim.release_kv_cow_prefix(sid);
                    }

                    // 11c. release_card_kv() under mounted PfxSlab: detaches seq 1 without disturbing seq 0's shared slab,
                    //      recomputes kv_rows_ == 0, and frees PfxSlab completely once last cache & seq ref drops.
                    {
                        MemoryEngine cow_rel(/*balanced=*/true, /*whole=*/false,
                                             /*key_row_bytes=*/64, /*val_row_bytes=*/16,
                                             /*with_draft=*/false, /*with_kv_cow=*/true);
                        cow_rel.grow(64);
                        cow_rel.set_position(64);
                        const uint64_t sid = cow_rel.capture_kv_cow_prefix(64, 64, nullptr);
                        require(sid != 0 && cow_rel.has_kv_cow_prefix(sid), "11c: capture_kv_cow_prefix");
                        const size_t slab_b = cow_rel.kv_cow_prefix_bytes(sid);
                        require(slab_b > 0 && cow_rel.kv_cow_total_prefix_bytes() == slab_b, "11c: slab bytes tracked");

                        cow_rel.add_sequence();
                        cow_rel.select(1);
                        require(cow_rel.mount_kv_cow_prefix(sid, 64), "11c: mount on seq 1");
                        // Grow seq 1 past kv_rows_for(1) == 4096 so release_card_kv() shrinks suffix back to 4096.
                        cow_rel.grow(64 + 5000);
                        require(cow_rel.kv_cow_bound_id() == sid && cow_rel.covered() >= 64 + 5000,
                                "11c: seq 1 suffix grown past min_rows");
                        const size_t rel1 = cow_rel.test_release_card_kv();
                        require(rel1 > 0 && cow_rel.kv_cow_bound_id() == 0 && cow_rel.kv_cow_bound_len() == 0 &&
                                    cow_rel.covered() == 4096 && cow_rel.test_buf_ptr(0) != nullptr,
                                "11c: release_card_kv on seq 1 must detach prefix and shrink suffix to min_rows=4096");
                        require(cow_rel.has_kv_cow_prefix(sid) && cow_rel.kv_cow_total_prefix_bytes() == slab_b,
                                "11c: seq 1 release must keep shared PfxSlab alive for seq 0 & cache");

                        cow_rel.select(0);
                        require(cow_rel.kv_cow_bound_id() == sid && cow_rel.kv_cow_bound_len() == 64,
                                "11c: seq 0 still holds shared PfxSlab");
                        cow_rel.release_kv_cow_prefix(sid);
                        require(!cow_rel.has_kv_cow_prefix(sid) && cow_rel.kv_cow_total_prefix_bytes() == 0,
                                "11c: cache_refs dropped -> slab removed from kv_cow_slabs_");
                        require(cow_rel.test_kv_cow_pfx_ptr(0) != nullptr,
                                "11c: PfxSlab GPU buffer stays alive while seq 0 still mounts it");
                        // Clear pos_ directly (without reset(), which detaches kv_cow_pfx_) so release_card_kv()
                        // exercises dropping the final PfxSlab seq_ref cleanly.
                        cow_rel.set_position(0);
                        const size_t rel0 = cow_rel.test_release_card_kv();
                        require(rel0 == slab_b && cow_rel.kv_cow_bound_id() == 0 && cow_rel.covered() == 0 &&
                                    cow_rel.test_kv_cow_pfx_ptr(0) == nullptr,
                                "11c: releasing final seq ref must free PfxSlab bytes completely");
                    }
                }
            }
        }
        std::puts("Metal KV growth, rollback, graphs, sequences and memory reserve: OK");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
