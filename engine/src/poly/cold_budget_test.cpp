#include "strata/poly/cold_budget.hpp"

#include <cstdio>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;

void test_windows_soft_mmap() {
    CHECK(use_windows_soft_mmap(0, false, false, false, false));
    CHECK(use_windows_soft_mmap(1, false, false, false, false));
    // Windows cannot enable direct I/O here. The request alone must select the cached pool.
    CHECK(!use_windows_soft_mmap(1, false, true, false, false));
    CHECK(!use_windows_soft_mmap(1, true, false, false, false));
    CHECK(!use_windows_soft_mmap(1, false, false, true, false));
    CHECK(!use_windows_soft_mmap(1, false, false, false, true));
    CHECK(!use_windows_soft_mmap(-1, false, false, false, false));
}

void test_warm_pin_budget() {
    const size_t budget = 512 * MiB, pool = 64 * MiB, preferred = 256 * MiB;
    // A mapped LUT only reserves its preferred pages. The heap also reserves its alignment padding.
    const size_t heap = preferred + kColdLutAlignBytes;
    CHECK(warm_pin_budget(GiB, budget, pool, preferred) == 192 * MiB);
    CHECK(warm_pin_budget(GiB, budget, pool, heap) == 192 * MiB - kColdLutAlignBytes);
    CHECK(warm_pin_budget(64 * MiB, budget, 0, preferred) == 64 * MiB);
    CHECK(warm_pin_budget(0, budget, pool, preferred) == 0);
    CHECK(warm_pin_budget(GiB, budget, pool, budget - pool) == 0);
    CHECK(warm_pin_budget(GiB, budget, pool, budget - pool + 1) == 0);
    CHECK(warm_pin_budget(GiB, budget, SIZE_MAX, SIZE_MAX) == 0);
    CHECK(warm_pin_budget(GiB, 0, 0, 0) == 0);
    CHECK(warm_pin_budget(GiB, budget, pool, 0) == budget - pool);

    // ram_keep() charges only the copies actually pinned. Lazy pool activation must leave them intact.
    const size_t pinned = 128 * MiB;
    CHECK(remaining_expert_ram(budget, pool, preferred, pinned) == 64 * MiB);
    CHECK(remaining_expert_ram(budget, pool, preferred, SIZE_MAX) == 0);
    const size_t room = remaining_expert_ram(budget, 0, preferred, pinned);
    std::vector<PoolClassPlan> planned;
    size_t slots = 0, bytes = 0;
    plan_unbounded_cold_pool(room >> 20, false, {{3 * MiB, 100}}, 32, planned, slots, bytes, false, room);
    CHECK(slots == 42 && bytes == slots * 3 * MiB);
    CHECK(bytes + preferred + pinned <= budget);
    plan_unbounded_cold_pool(0, false, {{3 * MiB, 100}}, 32, planned, slots, bytes, false, 0);
    CHECK(slots == 0 && bytes == 0);

    // The Windows cached fallback must still get readers on a small budget, without allocating 64 slots.
    const size_t raw = 104448;  // Q8_0 gate, up and down matrices, 256 by 128 each
    plan_unbounded_cold_pool(1, false, {{raw, 28}}, 32, planned, slots, bytes, false, MiB);
    CHECK(slots == 10 && bytes == slots * raw && bytes <= MiB);
    CHECK(planned[0].prot_max == 0);
    plan_unbounded_cold_pool(0, false, {{raw, 28}}, 32, planned, slots, bytes, false, raw - 1);
    CHECK(slots == 0 && bytes == 0);
}

void test_bounded_pinned_coexistence_no_quarter_split() {
    // 20 GiB free on Windows with 0 cached_file_bytes -> safe_avail = 17 GiB; asked 4096 MiB -> 4096 MiB budget.
    const PinnedRamBudget rb = compute_pinned_ram_budget(4096 * MiB, 20 * GiB, 0, true);
    CHECK(rb.avail_known);
    CHECK(!rb.clamped);
    CHECK(rb.safe_avail_phys_bytes == 17 * GiB);
    CHECK(rb.budget_bytes == 4096 * MiB);

    // 2 classes totaling 10 GiB outside VRAM. Without --cold-lut, pool gets full min(4096 MiB, 10 GiB), NOT 1/4 (1024 MiB).
    const std::vector<PoolClassSpec> classes = {
        {2 * MiB, 2560},
        {1 * MiB, 5120},
    };
    std::vector<ColdExpertCand> cands;
    cands.reserve(7680);
    for (int i = 0; i < 2560; ++i) cands.push_back({0, i, 2 * MiB, 0, 0.f, i});
    for (int i = 0; i < 5120; ++i) cands.push_back({1, i, 1 * MiB, 0, 0.f, i});

    const BoundedPinnedPlan plan = compute_bounded_pinned_plan(rb.budget_bytes, false, classes, cands, 32);
    CHECK(plan.bounded_pinned);
    CHECK(plan.kept_budget_bytes == 0);
    CHECK(!plan.pin_raw_mmap);
    CHECK(plan.cold_lut_alloc_bytes == 0);
    CHECK(plan.pool_budget_bytes == 4096 * MiB);
    CHECK(plan.pool_alloc_bytes <= 4096 * MiB);
    CHECK(plan.pool_alloc_bytes >= 4090 * MiB);

    // Tight budget (128 MiB) across classes of 2 MiB: must NOT overshoot via an unconditional 64-slot floor.
    const std::vector<PoolClassSpec> many_classes = {
        {2 * MiB, 100},
        {2 * MiB, 100},
        {2 * MiB, 100},
        {2 * MiB, 100},
    };
    std::vector<ColdExpertCand> small_cands = {{0, 0, 2 * MiB, 0, 0.f, 1}};
    const BoundedPinnedPlan tight = compute_bounded_pinned_plan(128 * MiB, false, many_classes, small_cands, 32);
    CHECK(tight.pool_alloc_bytes <= 128 * MiB);
    CHECK(tight.pool_total_slots == 64);
    for (const auto& pc : tight.pool_classes) CHECK(pc.slots == 16);
}

void test_clamping_against_tighter_safe_avail_phys() {
    // 9 GiB avail, 0 cached -> safe_avail = 6 GiB -> 16 GiB request clamps to 6 GiB.
    const PinnedRamBudget rb1 = compute_pinned_ram_budget(16 * GiB, 9 * GiB, 0, true);
    CHECK(rb1.clamped);
    CHECK(rb1.safe_avail_phys_bytes == 6 * GiB);
    CHECK(rb1.budget_bytes == 6 * GiB);

    // Windows cached_file_bytes subtraction: 10 GiB avail, 3 GiB cached -> 7 GiB effective -> 4 GiB safe_avail.
    const PinnedRamBudget rb2 = compute_pinned_ram_budget(8 * GiB, 10 * GiB, 3 * GiB, true);
    CHECK(rb2.clamped);
    CHECK(rb2.effective_avail_bytes == 7 * GiB);
    CHECK(rb2.safe_avail_phys_bytes == 4 * GiB);
    CHECK(rb2.budget_bytes == 4 * GiB);

    // Below 3 GiB headroom: clamps safely to 0 without integer underflow.
    const PinnedRamBudget rb3 = compute_pinned_ram_budget(4 * GiB, 2560 * MiB, 0, true);
    CHECK(rb3.clamped);
    CHECK(rb3.safe_avail_phys_bytes == 0);
    CHECK(rb3.budget_bytes == 0);

    // Unknown physical memory (0): falls back to asked_bytes.
    const PinnedRamBudget rb_unk = compute_pinned_ram_budget(4 * GiB, 0, 0, true);
    CHECK(!rb_unk.avail_known);
    CHECK(rb_unk.budget_bytes == 4 * GiB);

    // Unbounded --lock-experts cap reserves 3 GiB headroom when available RAM is known.
    CHECK(compute_unbounded_lock_cap(11 * GiB, 1 * GiB, true) == 7 * GiB);
    CHECK(compute_unbounded_lock_cap(0, 0, true) == SIZE_MAX);
}

void test_cold_lut_full_fit_skips_pool() {
    const std::vector<PoolClassSpec> classes = {{2 * MiB, 512}};
    std::vector<ColdExpertCand> cands;
    for (int e = 0; e < 512; ++e) {
        cands.push_back({0, e, 2 * MiB, 1 * MiB, 0.f, e});
    }
    // 512 MiB LUT + 64B alignment fits easily inside 4096 MiB.
    const BoundedPinnedPlan plan = compute_bounded_pinned_plan(4096 * MiB, true, classes, cands, 32);
    CHECK(plan.full_cold_lut);
    CHECK(plan.pool_budget_bytes == 0);
    CHECK(plan.pool_alloc_bytes == 0);
    CHECK(plan.pool_total_slots == 0);
    CHECK(plan.kept_budget_bytes == 0);
    CHECK(!plan.pin_raw_mmap);
    CHECK(plan.cold_lut_data_bytes == 512 * MiB);
    CHECK(plan.cold_lut_alloc_bytes == 512 * MiB + kColdLutAlignBytes);
    CHECK(plan.selected_lut_indices.size() == 512);
}

void test_cold_lut_partial_fit_hottest_first_and_budget_invariant() {
    const std::vector<PoolClassSpec> classes = {{2 * MiB, 10}};
    std::vector<ColdExpertCand> cands = {
        {2, 3, 2 * MiB, 512 * MiB, 0.0f, 100},  // rank 4 (used=100)
        {1, 1, 2 * MiB, 512 * MiB, 2.0f, 5},    // rank 0 (recent=2.0)
        {3, 0, 2 * MiB, 512 * MiB, 1.0f, 10},   // rank 2 (recent=1.0, used=10)
        {0, 2, 2 * MiB, 512 * MiB, 1.0f, 50},   // rank 1 (recent=1.0, used=50)
        {1, 4, 2 * MiB, 512 * MiB, 0.0f, 100},  // rank 3 (layer 1 < layer 2)
        {0, 9, 2 * MiB, 512 * MiB, 0.0f, 1},    // rank 5 (coldest)
    };

    // Total LUT = 3072 MiB > budget 2048 MiB.
    // Partial fit with >= 1 GiB reserves bounded pool slice (min(2048/8, 512) = 256 MiB, capped at outside_raw=20 MiB).
    const BoundedPinnedPlan plan = compute_bounded_pinned_plan(2048 * MiB, true, classes, cands, 32);
    CHECK(!plan.full_cold_lut);
    CHECK(plan.kept_budget_bytes == 0);
    CHECK(!plan.pin_raw_mmap);
    CHECK(plan.pool_alloc_bytes == 20 * MiB);
    CHECK(plan.pool_alloc_bytes + plan.cold_lut_alloc_bytes <= 2048 * MiB);
    // Remaining LUT budget = 2048 - 20 = 2028 MiB -> fits 3 * 512 MiB = 1536 MiB (+64B) since 4th would be 2048 MiB > 2028 MiB.
    CHECK(plan.selected_lut_indices.size() == 3);
    CHECK(cands[plan.selected_lut_indices[0]].layer == 1 && cands[plan.selected_lut_indices[0]].expert == 1);
    CHECK(cands[plan.selected_lut_indices[1]].layer == 0 && cands[plan.selected_lut_indices[1]].expert == 2);
    CHECK(cands[plan.selected_lut_indices[2]].layer == 3 && cands[plan.selected_lut_indices[2]].expert == 0);

    // Budget below 1 GiB (e.g., 768 MiB): zero pool slice, 100% to hottest cold_lut expert.
    const BoundedPinnedPlan small = compute_bounded_pinned_plan(768 * MiB, true, classes, cands, 32);
    CHECK(small.pool_budget_bytes == 0);
    CHECK(small.pool_alloc_bytes == 0);
    CHECK(small.selected_lut_indices.size() == 1);
    CHECK(small.pool_alloc_bytes + small.cold_lut_alloc_bytes <= 768 * MiB);
}

void test_saturating_arithmetic_near_size_max() {
    const std::vector<PoolClassSpec> classes = {{2 * MiB, 2}};
    std::vector<ColdExpertCand> cands = {
        {0, 0, std::numeric_limits<size_t>::max() - 1024, std::numeric_limits<size_t>::max() - 128, 0.5f, 5},
        {0, 1, 2 * MiB, 2 * MiB, 1.0f, 10},
    };
    const BoundedPinnedPlan plan =
        compute_bounded_pinned_plan(std::numeric_limits<size_t>::max() - 32, true, classes, cands, 32);
    CHECK(!plan.full_cold_lut);
    CHECK(plan.cold_lut_alloc_bytes >= plan.cold_lut_data_bytes);
    CHECK(plan.selected_lut_indices.size() == 1);
    CHECK(cands[plan.selected_lut_indices[0]].expert == 1);
}

void test_plan_pool_classes_no_wrap_or_hang() {
    // Single class where slot_bytes * outside_count > SIZE_MAX: must never wrap past budget.
    const size_t sb50 = size_t(1) << 50;
    const size_t oc50 = (size_t(1) << 14) + 10;
    const size_t budget = std::numeric_limits<size_t>::max() - 10;
    std::vector<ColdExpertCand> cands;
    const BoundedPinnedPlan p1 = compute_bounded_pinned_plan(budget, false, {{sb50, oc50}}, cands, 32);
    CHECK(p1.pool_total_slots <= 16383);
    CHECK(p1.pool_alloc_bytes <= budget);
    CHECK(p1.pool_total_slots == 16383);
    CHECK(p1.pool_alloc_bytes == size_t(16383) * sb50);

    // Two overflowing classes: combined slots must still respect budget without wraparound.
    const BoundedPinnedPlan p2 =
        compute_bounded_pinned_plan(budget, false, {{sb50, oc50}, {sb50, oc50}}, cands, 32);
    CHECK(p2.pool_total_slots <= 16383);
    CHECK(p2.pool_alloc_bytes <= budget);
    CHECK(p2.pool_alloc_bytes == size_t(p2.pool_total_slots) * sb50);

    // Small slot size at SIZE_MAX budget: must complete in O(classes) without hanging.
    const size_t oc4k = (std::numeric_limits<size_t>::max() / 4096) + 100;
    const BoundedPinnedPlan p3 =
        compute_bounded_pinned_plan(std::numeric_limits<size_t>::max(), false, {{4096, oc4k}}, cands, 32);
    CHECK(p3.pool_total_slots == std::numeric_limits<size_t>::max() / 4096);
    CHECK(p3.pool_alloc_bytes == p3.pool_total_slots * size_t(4096));
}

void test_should_warm_ple_table() {
    // Qwen4 shared PLE shard (~10.73 GiB = 11.52 GB).
    const size_t ple = 10990 * MiB;

    // 32 GB PC (~20.5 GiB free) + UD-Q4_K_XL without --cold-q2-lut (10.5..12.9 GiB pending cold experts):
    // must SKIP PLE warmer so cold routed experts are not starved or paged out.
    CHECK(!should_warm_ple_table(20500 * MiB, ple, 12900 * MiB));
    CHECK(!should_warm_ple_table(20500 * MiB, ple, 10500 * MiB));

    // 32 GB PC + UD-Q4_K_XL WITH --cold-q2-lut: Q2 LUT already allocated in RAM, so pending = 0.
    // On 16 GB GPU (~16 GiB left after ~4.8 GiB Q2 LUT): 16 GiB > 10.73 + 4 = 14.73 GiB -> WARM.
    CHECK(should_warm_ple_table(16000 * MiB, ple, 0));
    // On 8 GB GPU (~12.7 GiB left after ~7.8 GiB Q2 LUT): 12.7 GiB <= 14.73 GiB -> SKIP safely.
    CHECK(!should_warm_ple_table(12700 * MiB, ple, 0));

    // 32 GB PC (~21 GiB free) + UD-IQ2_XS (8 GB GPU: ~5.4 GiB pending; 12-16 GB GPU: 0..1 GiB pending) -> WARM.
    CHECK(should_warm_ple_table(21000 * MiB, ple, 5400 * MiB));
    CHECK(should_warm_ple_table(21000 * MiB, ple, 0));
    // Under heavy concurrent RAM use (~17 GiB free) on 8 GB GPU: 17 <= 10.73 + 5.4 + 4 -> SKIP.
    CHECK(!should_warm_ple_table(17000 * MiB, ple, 5400 * MiB));

    // 64 GB PC (~48 GiB free) + any tier (even 17.5 GiB pending cold experts) -> WARM.
    CHECK(should_warm_ple_table(48 * GiB, ple, 17500 * MiB));
    CHECK(should_warm_ple_table(48 * GiB, ple, 0));

    // Exact boundary (strict > headroom), zero inputs, and SIZE_MAX saturation safety.
    CHECK(!should_warm_ple_table(ple + 4 * GiB, ple, 0));
    CHECK(should_warm_ple_table(ple + 4 * GiB + 1, ple, 0));
    CHECK(!should_warm_ple_table(0, ple, 0));
    CHECK(!should_warm_ple_table(64 * GiB, 0, 0));
    CHECK(!should_warm_ple_table(std::numeric_limits<size_t>::max(), ple, std::numeric_limits<size_t>::max() - 1024));

    // 32 GB Windows partial-cache regression (8 GB GPU + 32 GB RAM, Qwen4 35B-A3B GSQ-RCO-IQ3_S):
    // 10.73 GiB PLE + 9.64 GiB full .tmaclut + 1.25 GiB --conversation-cache-mib + 4.0 GiB headroom = 25.62 GiB.
    // Even with 23.89 GiB free before load (or ~20.5 GiB at on_loaded()), warming MUST be skipped.
    const size_t q4_ple = 10988 * MiB;
    const size_t full_tmaclut = 9872 * MiB;
    const size_t conv_1280 = 1280 * MiB;
    CHECK(!should_warm_ple_table(24463 * MiB, q4_ple, full_tmaclut, conv_1280));
    CHECK(!should_warm_ple_table(20992 * MiB, q4_ple, full_tmaclut, conv_1280));
    CHECK(!should_warm_ple_table(24463 * MiB, q4_ple, full_tmaclut, 0));

    // Conversation cache reservation alone can also tip a marginal 32 GB host over threshold.
    CHECK(should_warm_ple_table(21000 * MiB, q4_ple, 5400 * MiB, 0));
    CHECK(!should_warm_ple_table(21000 * MiB, q4_ple, 5400 * MiB, conv_1280));

    // 32 GB host with 24 GB GPU (all_cached -> pending_cold = 0) still warms with 1280 MiB conv cache:
    // 10.73 + 0 + 1.25 + 4.0 = 15.98 GiB < 20.0 GiB avail.
    CHECK(should_warm_ple_table(20500 * MiB, q4_ple, 0, conv_1280));

    // 48 GB and 64 GB hosts comfortably cover PLE + full .tmaclut + conv cache + headroom -> WARM.
    CHECK(should_warm_ple_table(38 * GiB, q4_ple, full_tmaclut, conv_1280));
    CHECK(should_warm_ple_table(48 * GiB, q4_ple, full_tmaclut, conv_1280));

    // Exact conversation-cache boundary and saturation safety.
    CHECK(!should_warm_ple_table(q4_ple + conv_1280 + 4 * GiB, q4_ple, 0, conv_1280));
    CHECK(should_warm_ple_table(q4_ple + conv_1280 + 4 * GiB + 1, q4_ple, 0, conv_1280));
    CHECK(!should_warm_ple_table(std::numeric_limits<size_t>::max(), q4_ple, 0,
                                 std::numeric_limits<size_t>::max() - 1024));
}

void test_pending_mapped_cold_lut_bytes() {
    constexpr size_t kPage = 4096;
    constexpr size_t kExperts = 256;
    constexpr size_t kLayers = 41;
    // 960 KiB packed per expert across 41 MoE layers x 256 experts = 9,840 MiB (~9.61 GiB).
    constexpr size_t kPacked = 960 * 1024;
    const std::vector<size_t> layers(kLayers, kPacked);
    std::vector<uint8_t> locked(kLayers * kExperts, 0);
    std::vector<uint8_t> touched(kLayers * kExperts, 0);

    // Partial cache: counts ALL unlocked, untouched experts (not just a preferred subset).
    const size_t full = pending_mapped_cold_lut_bytes(/*all_cached=*/false, kExperts, kPage, layers, locked, touched);
    CHECK(full == kLayers * kExperts * kPacked);

    // All experts in VRAM: zero CPU misses at load -> 0 pending LUT bytes.
    CHECK(pending_mapped_cold_lut_bytes(/*all_cached=*/true, kExperts, kPage, layers, locked, touched) == 0);

    // Locked or already-touched experts are excluded (no double-counting with avail_phys_bytes),
    // while all remaining unpreferred experts stay counted.
    for (size_t i = 0; i < 6000; ++i) locked[i] = 1;
    for (size_t i = 6000; i < 6100; ++i) touched[i] = 1;
    locked[6000] = 1; // overlap between locked and touched must not subtract twice
    const size_t rem = pending_mapped_cold_lut_bytes(false, kExperts, kPage, layers, locked, touched);
    CHECK(rem == (kLayers * kExperts - 6100) * kPacked);

    // Layer-split non-double-counting: card 0 owns layers 0..19, card 1 owns layers 20..40.
    std::vector<size_t> card0(kLayers, 0), card1(kLayers, 0);
    for (size_t il = 0; il < 20; ++il) card0[il] = kPacked;
    for (size_t il = 20; il < kLayers; ++il) card1[il] = kPacked;
    const std::vector<uint8_t> none(kLayers * kExperts, 0);
    const size_t p0 = pending_mapped_cold_lut_bytes(false, kExperts, kPage, card0, none, none);
    const size_t p1 = pending_mapped_cold_lut_bytes(false, kExperts, kPage, card1, none, none);
    CHECK(p0 + p1 == full);

    // Page-rounding for non-page-multiple packed sizes and saturation safety.
    CHECK(round_up_page_sz(0, kPage) == 0);
    CHECK(round_up_page_sz(4096, kPage) == 4096);
    CHECK(round_up_page_sz(4097, kPage) == 8192);
    CHECK(round_up_page_sz(std::numeric_limits<size_t>::max() - 10, kPage) == std::numeric_limits<size_t>::max());
    const std::vector<size_t> unaligned = {4097, 0, 8192};
    CHECK(pending_mapped_cold_lut_bytes(false, 2, kPage, unaligned, {}, {}) == 2 * 8192 + 2 * 8192);
    CHECK(pending_mapped_cold_lut_bytes(false, 0, kPage, unaligned, {}, {}) == 0);
    CHECK(pending_mapped_cold_lut_bytes(false, 2, 0, unaligned, {}, {}) == 0);
}

void test_plan_unbounded_cold_pool_zero_outside() {
    // All experts fit in VRAM (outside_count == 0): must allocate zero slots and zero bytes (no 64-slot floor).
    const std::vector<PoolClassSpec> classes = {
        {2 * MiB, 0},
        {1 * MiB, 0},
    };
    std::vector<PoolClassPlan> planned = {{999, 99, 50, 10, 4096}};
    size_t slots = 123;
    size_t bytes = 456;

    plan_unbounded_cold_pool(4096, false, classes, 32, planned, slots, bytes);
    CHECK(slots == 0);
    CHECK(bytes == 0);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slot_bytes == 2 * MiB);
    CHECK(planned[0].slots == 0);
    CHECK(planned[0].prot_max == 0);
    CHECK(planned[0].first_slot == 0);
    CHECK(planned[0].byte_offset == 0);
    CHECK(planned[1].slot_bytes == 1 * MiB);
    CHECK(planned[1].slots == 0);
    CHECK(planned[1].prot_max == 0);
    CHECK(planned[1].first_slot == 0);
    CHECK(planned[1].byte_offset == 0);

    // Same under pool_uncached == true.
    slots = 7;
    bytes = 8;
    plan_unbounded_cold_pool(4096, true, classes, 32, planned, slots, bytes);
    CHECK(slots == 0);
    CHECK(bytes == 0);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slots == 0);
    CHECK(planned[1].slots == 0);
}

void test_plan_unbounded_cold_pool_single_class() {
    const std::vector<PoolClassSpec> classes = {{2 * MiB, 500}};
    std::vector<PoolClassPlan> planned;
    size_t slots = 0;
    size_t bytes = 0;

    // pool_uncached == false -> uses 1/4 of 4096 MiB = 1024 MiB -> 512 slots of 2 MiB.
    plan_unbounded_cold_pool(4096, false, classes, 32, planned, slots, bytes);
    CHECK(planned.size() == 1);
    CHECK(slots == 512);
    CHECK(bytes == 1024 * MiB);
    CHECK(planned[0].slot_bytes == 2 * MiB);
    CHECK(planned[0].slots == 512);
    CHECK(planned[0].prot_max == 512 - 128);   // max(32, 512 / 4) = 128
    CHECK(planned[0].first_slot == 0);
    CHECK(planned[0].byte_offset == 0);

    // pool_uncached == true -> uses full 4096 MiB -> 2048 slots of 2 MiB.
    plan_unbounded_cold_pool(4096, true, classes, 32, planned, slots, bytes);
    CHECK(planned.size() == 1);
    CHECK(slots == 2048);
    CHECK(bytes == 4096 * MiB);
    CHECK(planned[0].slot_bytes == 2 * MiB);
    CHECK(planned[0].slots == 2048);
    CHECK(planned[0].prot_max == 2048 - 512);   // max(32, 2048 / 4) = 512
    CHECK(planned[0].first_slot == 0);
    CHECK(planned[0].byte_offset == 0);

    // Larger turn_cap > slots / 4 governs prot_max.
    plan_unbounded_cold_pool(4096, false, classes, 256, planned, slots, bytes);
    CHECK(planned[0].slots == 512);
    CHECK(planned[0].prot_max == 256);   // 512 - max(256, 128)
}

void test_plan_unbounded_cold_pool_multi_class() {
    // Class 0: 990 * 2 MiB = 1980 MiB (99%), Class 1: 20 * 1 MiB = 20 MiB (1%).
    // want = 4096 / 4 = 1024 MiB.
    // Class 0 gets floor(1024 MiB * 0.99) / 2 MiB = 506 slots.
    // Class 1 gets floor(1024 MiB * 0.01) / 1 MiB = 10 -> hits 64-slot floor.
    const std::vector<PoolClassSpec> classes = {
        {2 * MiB, 990},
        {1 * MiB, 20},
    };
    std::vector<PoolClassPlan> planned;
    size_t slots = 0;
    size_t bytes = 0;

    plan_unbounded_cold_pool(4096, false, classes, 32, planned, slots, bytes);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slot_bytes == 2 * MiB);
    CHECK(planned[0].slots == 506);
    CHECK(planned[0].prot_max == 506 - (506 / 4));
    CHECK(planned[0].first_slot == 0);
    CHECK(planned[0].byte_offset == 0);

    CHECK(planned[1].slot_bytes == 1 * MiB);
    CHECK(planned[1].slots == 64);
    CHECK(planned[1].prot_max == 64 - 32);   // max(32, 64 / 4) = 32
    CHECK(planned[1].first_slot == 506);
    CHECK(planned[1].byte_offset == 506 * 2 * MiB);

    CHECK(slots == 570);
    CHECK(bytes == (506 * 2 + 64) * MiB);

    // Mixed outside_count where one class has 0 outside experts while another has > 0:
    // preserves the original 64-slot floor for the 0-outside class so pool_victim() always has slots.
    const std::vector<PoolClassSpec> mixed_zero = {
        {2 * MiB, 100},
        {1 * MiB, 0},
    };
    plan_unbounded_cold_pool(4096, false, mixed_zero, 32, planned, slots, bytes);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slots == 512);
    CHECK(planned[1].slots == 64);
    CHECK(planned[1].first_slot == 512);
    CHECK(planned[1].byte_offset == 1024 * MiB);
    CHECK(slots == 576);
    CHECK(bytes == 1088 * MiB);
}

void test_plan_unbounded_cold_pool_edge_cases() {
    std::vector<PoolClassPlan> planned = {{2 * MiB, 10, 5, 0, 0}};
    size_t slots = 99;
    size_t bytes = 99;

    // Empty classes -> zero slots and bytes.
    plan_unbounded_cold_pool(4096, false, {}, 32, planned, slots, bytes);
    CHECK(planned.empty());
    CHECK(slots == 0);
    CHECK(bytes == 0);

    // ram_experts_mib == 0 with outside_count > 0 -> hits 64-slot floor cleanly without division by zero.
    const std::vector<PoolClassSpec> one = {{2 * MiB, 10}};
    plan_unbounded_cold_pool(0, false, one, 32, planned, slots, bytes);
    CHECK(planned.size() == 1);
    CHECK(planned[0].slots == 64);
    CHECK(planned[0].prot_max == 32);
    CHECK(planned[0].first_slot == 0);
    CHECK(planned[0].byte_offset == 0);
    CHECK(slots == 64);
    CHECK(bytes == 128 * MiB);

    // turn_cap > 64 clamps to slots without underflow.
    plan_unbounded_cold_pool(0, true, one, 512, planned, slots, bytes);
    CHECK(planned[0].slots == 64);
    CHECK(planned[0].prot_max == 0);
    CHECK(slots == 64);
    CHECK(bytes == 128 * MiB);

    // Zero slot_bytes class alongside a valid outside class skips sb == 0 cleanly without division by zero.
    const std::vector<PoolClassSpec> with_zero_sb = {{0, 10}, {2 * MiB, 10}};
    plan_unbounded_cold_pool(0, false, with_zero_sb, 32, planned, slots, bytes);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slot_bytes == 0);
    CHECK(planned[0].slots == 0);
    CHECK(planned[1].slot_bytes == 2 * MiB);
    CHECK(planned[1].slots == 64);
    CHECK(planned[1].first_slot == 0);
    CHECK(planned[1].byte_offset == 0);
    CHECK(slots == 64);
    CHECK(bytes == 128 * MiB);
}

void test_plan_unbounded_cold_pool_near_size_max() {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    std::vector<PoolClassPlan> planned;
    size_t slots = 0;
    size_t bytes = 0;

    // ram_experts_mib = SIZE_MAX (saturates want to SIZE_MAX) with single class: exact integer mul_div_sz, no float-to-size_t UB.
    const std::vector<PoolClassSpec> one = {{2 * MiB, 10}};
    plan_unbounded_cold_pool(kMax, true, one, 32, planned, slots, bytes);
    const size_t expected_single = kMax / (2 * MiB);
    CHECK(planned.size() == 1);
    CHECK(planned[0].slots == expected_single);
    CHECK(planned[0].prot_max == expected_single - (expected_single / 4));
    CHECK(slots == expected_single);
    CHECK(bytes == expected_single * (2 * MiB));

    // Near-SIZE_MAX ram_experts_mib with two equal classes: splits cleanly in half without overflow or UB.
    const std::vector<PoolClassSpec> two = {{2 * MiB, 10}, {2 * MiB, 10}};
    plan_unbounded_cold_pool(kMax >> 20, true, two, 32, planned, slots, bytes);
    const size_t want_near_max = (kMax >> 20) << 20;
    const size_t expected_half = (want_near_max / 2) / (2 * MiB);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slots == expected_half);
    CHECK(planned[1].slots == expected_half);
    CHECK(planned[1].first_slot == expected_half);
    CHECK(planned[1].byte_offset == expected_half * (2 * MiB));
    CHECK(slots == 2 * expected_half);
    CHECK(bytes == 2 * expected_half * (2 * MiB));

    // Overflowing slot_bytes * outside_count > SIZE_MAX with huge budget: saturates cleanly without UB.
    const size_t sb50 = size_t(1) << 50;
    const size_t oc50 = (size_t(1) << 14) + 10;
    plan_unbounded_cold_pool(kMax, true, {{sb50, oc50}, {sb50, oc50}}, 32, planned, slots, bytes);
    CHECK(planned.size() == 2);
    CHECK(planned[0].slots == kMax / sb50);
    CHECK(planned[1].slots == kMax / sb50);
    CHECK(slots == 2 * (kMax / sb50));
    CHECK(bytes == kMax);
}

void test_plan_unbounded_cold_pool_bound_multi_class() {
    std::vector<PoolClassPlan> planned;
    size_t slots = 0;
    size_t bytes = 0;

    // 12 mixed-quant classes (~0.95..1.50 MiB, like Qwen4 GSQ-RCO-IQ3_XXS) with ram_experts_mib=512 (want=128 MiB):
    // must stay <= 128 MiB (instead of 12*64 = ~890 MiB) while keeping >= 4 shrink-safe slots per class.
    const std::vector<PoolClassSpec> cls12 = {
        {970 * 1024, 0},    {1024 * 1024, 0},   {1080 * 1024, 2},   {1120 * 1024, 10},
        {1160 * 1024, 400}, {1200 * 1024, 500}, {1240 * 1024, 600}, {1280 * 1024, 700},
        {1340 * 1024, 800}, {1400 * 1024, 900}, {1460 * 1024, 1000},{1520 * 1024, 1100},
    };
    plan_unbounded_cold_pool(512, false, cls12, 32, planned, slots, bytes, /*bound_multi_class=*/true);
    CHECK(bytes > 0 && bytes <= 128 * MiB);
    CHECK(bytes >= 100 * MiB && slots >= 60);
    for (const auto& z : planned) {
        CHECK(z.slots >= 4 && z.prot_max <= z.slots);
    }
    CHECK(planned[0].slots == 5 && planned[1].slots == 5);

    // Extreme 32-class model with 128 MiB want steps floor down (>= 1 slot/class) to stay <= want.
    std::vector<PoolClassSpec> cls32(32, {1500 * 1024, 200});
    plan_unbounded_cold_pool(512, false, cls32, 32, planned, slots, bytes, /*bound_multi_class=*/true);
    CHECK(bytes <= 128 * MiB && slots >= 32);
    for (const auto& z : planned) {
        CHECK(z.slots >= 1 && z.prot_max <= z.slots);
    }
}

}  // namespace

int main() {
    test_windows_soft_mmap();
    test_warm_pin_budget();
    test_bounded_pinned_coexistence_no_quarter_split();
    test_clamping_against_tighter_safe_avail_phys();
    test_cold_lut_full_fit_skips_pool();
    test_cold_lut_partial_fit_hottest_first_and_budget_invariant();
    test_saturating_arithmetic_near_size_max();
    test_plan_pool_classes_no_wrap_or_hang();
    test_should_warm_ple_table();
    test_pending_mapped_cold_lut_bytes();
    test_plan_unbounded_cold_pool_zero_outside();
    test_plan_unbounded_cold_pool_single_class();
    test_plan_unbounded_cold_pool_multi_class();
    test_plan_unbounded_cold_pool_edge_cases();
    test_plan_unbounded_cold_pool_near_size_max();
    test_plan_unbounded_cold_pool_bound_multi_class();
    if (failed) {
        std::fprintf(stderr, "poly_cold_budget_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_cold_budget_test: ok\n");
    return 0;
}
