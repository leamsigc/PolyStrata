#include "metal_balanced_budget.hpp"

#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failed;                                                                 \
        }                                                                               \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

// Reproduces the exact 24 GiB balanced Metal lifecycle observed on hardware:
//   1. Initial load under --vram-reserve-mib 512 (calm swap ~6.0 GiB -> 11028 MiB working-set cap)
//   2. Elastic vision up: VRAM 1536 (+1024 MiB) + post-cache audit (+144 MiB -> 1680 MiB reserve)
//      immediately after cudaFree(exp_) while XNU VM counters still lag (wired+comp = 72.4% > 65%)
//   3. Steady-state multi-image generation while the external vision encoder holds ~782 MiB
//   4. Idle vision teardown: bare VRAM / VRAM 512 restoring the expert cache back toward baseline
void test_24gib_elastic_vision_full_lifecycle() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;      // 75% of 24 GiB unified memory
    constexpr size_t load_non_cache = size_t(2733 + 76) * MiB;
    constexpr size_t steady_metal_non_cache = size_t(3306) * MiB;
    constexpr size_t steady_host_own = size_t(76) * MiB;
    constexpr size_t steady_non_cache = steady_metal_non_cache + steady_host_own; // 3382 MiB
    constexpr int startup_reserve_mib = 512;
    constexpr int elastic_vram_mib = 1536;
    constexpr size_t post_cache_audit = size_t(144) * MiB;

    // 1. Initial load (--vram-reserve-mib 512, calm swap ~5.95 GiB): cap = 11028 MiB, host reserve = 3072 MiB.
    const size_t base_host_res = metal_host_reserve_for_ram_calc(total_24g);
    CHECK(base_host_res == size_t(3072) * MiB);
    const size_t ext_load = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_load == 0);
    const size_t cap_load = metal_small_ram_cap_for_calc(total_24g, 6094 * MiB, /*swap_growing=*/false);
    CHECK((cap_load >> 20) == 11028);
    const size_t eff_cap_load = metal_effective_small_cap_calc(cap_load, ext_load);
    CHECK(eff_cap_load == cap_load);
    const size_t load_headroom = eff_cap_load - load_non_cache;
    CHECK((load_headroom >> 20) == 8219 || (load_headroom >> 20) == 8218);

    // 2a. VRAM 1536 (Cycle 1: 6000 MiB cache freed, XNU VM lags completely with wired=11915, comp=5887 -> w+c=72.4%).
    // Previously: host_reserve inflated to 4096 MiB and freed cache was forgotten -> 2974 - 4096 = 0 MiB (0 experts!).
    const size_t ext_up = metal_external_reserve_bytes_calc(elastic_vram_mib, startup_reserve_mib);
    CHECK(ext_up == size_t(1024) * MiB);
    const MetalVmSample stale_c1_vm{11915 * MiB, 5887 * MiB, 2974 * MiB, 4462 * MiB, true};
    const MetalPendingFreeSnapshot pending_c1{size_t(6000) * MiB, 2974 * MiB, stale_c1_vm};
    const auto avail_c1 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c1_vm, /*use_small_ram_vm=*/true, pending_c1);
    CHECK(avail_c1.has_value());
    const size_t cap_c1 = metal_small_ram_cap_for_calc(total_24g, stale_c1_vm.swap_used_bytes, false);
    const size_t eff_cap_c1 = metal_effective_small_cap_calc(cap_c1, ext_up);
    const size_t hres_c1 = metal_effective_host_reserve_calc(base_host_res, ext_up, cap_c1, /*for_runtime_mind=*/false);
    CHECK(hres_c1 == size_t(3072) * MiB); // <= 24 GiB must NOT double-deduct ext on host_reserve
    const size_t host_room_c1 = *avail_c1 > hres_c1 ? size_t(*avail_c1 - hres_c1) : 0;
    const size_t cap_room_c1 = eff_cap_c1 - steady_non_cache;
    const size_t metal_free_after_free = metal_rec_max - steady_metal_non_cache; // 15126 MiB
    const size_t vram_room_c1 = metal_free_after_free - ((size_t(elastic_vram_mib) << 20) + post_cache_audit);
    const size_t arena_c1 = std::min({vram_room_c1, host_room_c1, cap_room_c1});
    CHECK(arena_c1 >= size_t(5800) * MiB); // keeps ~5,000+ experts instead of dropping to 0!

    // 2b. VRAM 1536 (Cycle 2: full 7460 MiB / 6141 experts freed, XNU VM lags completely with wired=12127, comp=5299).
    // Shrinks by ONLY ~1024 MiB (keeping ~6.4-6.6 GiB resident), NEVER 0!
    const MetalVmSample stale_c2_vm{12127 * MiB, 5299 * MiB, 2974 * MiB, 5149 * MiB, true};
    const MetalPendingFreeSnapshot pending_c2{size_t(7460) * MiB, 2974 * MiB, stale_c2_vm};
    const auto avail_c2 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c2_vm, /*use_small_ram_vm=*/true, pending_c2);
    CHECK(avail_c2.has_value());
    const size_t cap_c2 = metal_small_ram_cap_for_calc(total_24g, stale_c2_vm.swap_used_bytes, false);
    const size_t eff_cap_c2 = metal_effective_small_cap_calc(cap_c2, ext_up);
    const size_t host_room_c2 = *avail_c2 > hres_c1 ? size_t(*avail_c2 - hres_c1) : 0;
    const size_t cap_room_c2 = eff_cap_c2 - steady_non_cache;
    const size_t arena_c2 = std::min({vram_room_c1, host_room_c2, cap_room_c2});
    CHECK(arena_c2 == cap_room_c2);
    CHECK(arena_c2 >= size_t(6500) * MiB && arena_c2 <= size_t(7100) * MiB);

    // 3. Steady-state continuous vision workload while external vision encoder holds ~782 MiB.
    // Even after refill cushion (-256 MiB) and with wired+comp temporarily > 65% (file-backed fallback ~2750 MiB),
    // metal_evaluate_mind_calc MUST NOT shrink or grow-oscillate!
    const size_t held_steady = arena_c2 - kMetalRefillCushionBytes;
    const MetalVmSample steady_wired_vm{12600 * MiB, 4200 * MiB, 2800 * MiB, 5149 * MiB, true};
    const auto steady_host = metal_small_ram_avail_from_vm_calc(
        2750 * MiB, total_24g, steady_wired_vm.wired_bytes, steady_wired_vm.reclaimable_bytes,
        steady_wired_vm.compressor_bytes, steady_wired_vm.swap_used_bytes);
    CHECK(steady_host.has_value() && *steady_host == 2750 * MiB);

    MetalMindInput steady_in{};
    steady_in.free_vram_bytes = metal_rec_max - (steady_metal_non_cache + held_steady);
    steady_in.reserve_bytes = size_t(elastic_vram_mib) << 20;
    steady_in.external_reserve_bytes = ext_up;
    steady_in.base_host_reserve_bytes = base_host_res;
    steady_in.total_ram_bytes = total_24g;
    steady_in.vm = steady_wired_vm;
    steady_in.host_avail_bytes = steady_host;
    steady_in.held_cache_bytes = held_steady;
    steady_in.metal_allocated_bytes = steady_metal_non_cache + held_steady;
    steady_in.host_footprint_bytes = steady_host_own;
    steady_in.allow_grow = true;
    steady_in.swap_growing = false;

    const MetalMindResult steady_between = metal_evaluate_mind_calc(steady_in);
    CHECK(steady_between.host_reserve_bytes == size_t(3072) * MiB);
    CHECK(steady_between.action == MetalMindAction::None);

    // Mid-generation check (allow_grow=false, mid_gen=true):
    //   a) Must NEVER grow mid-generation even if cache is severely underfilled and RAM is plentiful.
    MetalMindInput midgen_under = steady_in;
    midgen_under.allow_grow = false;
    midgen_under.mid_gen = true;
    midgen_under.held_cache_bytes = size_t(3000) * MiB;
    midgen_under.metal_allocated_bytes = steady_metal_non_cache + midgen_under.held_cache_bytes;
    midgen_under.free_vram_bytes = metal_rec_max - midgen_under.metal_allocated_bytes;
    midgen_under.vm = {3200 * MiB, 3000 * MiB, 9000 * MiB, 1000 * MiB, true};
    midgen_under.host_avail_bytes = 9000 * MiB;
    midgen_under.growth_samples = 1;
    const MetalMindResult midgen_no_grow = metal_evaluate_mind_calc(midgen_under);
    CHECK(midgen_no_grow.action == MetalMindAction::None);
    CHECK(midgen_no_grow.next_growth_samples == 1);

    // Missing VM counters or excessive wired memory must block growth even with ample host headroom.
    MetalMindInput unsafe = midgen_under;
    unsafe.allow_grow = true;
    unsafe.mid_gen = false;
    unsafe.vm.pressure_level = 1;
    unsafe.vm.valid = false;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);
    unsafe.vm.valid = true;
    unsafe.vm.wired_bytes = 14 * GiB;
    unsafe.vm.compressor_bytes = 0;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);

    //   b) Defer a nonzero trim during mid-generation (mid_gen=true) unless XNU reports CRITICAL pressure.
    MetalMindInput midgen_spike = steady_in;
    midgen_spike.allow_grow = false;
    midgen_spike.mid_gen = true;
    midgen_spike.host_avail_bytes = 2000 * MiB; // 1072 MiB below reserve
    for (uint32_t pressure : {0u, 1u, 2u}) {
        midgen_spike.vm.pressure_level = pressure;
        const MetalMindResult r = metal_evaluate_mind_calc(midgen_spike);
        CHECK(r.action == MetalMindAction::None && std::strcmp(r.reason, "defer-midgen") == 0);
    }
    midgen_spike.vm.pressure_level = 4;
    CHECK(metal_evaluate_mind_calc(midgen_spike).action == MetalMindAction::Shrink);
    midgen_spike.vm.pressure_level = 2;
    midgen_spike.mid_gen = false;
    midgen_spike.allow_grow = false; // request boundary with allow_grow=false MUST still shrink!
    const MetalMindResult at_boundary = metal_evaluate_mind_calc(midgen_spike);
    CHECK(at_boundary.action == MetalMindAction::Shrink);
    CHECK(at_boundary.target_bytes == held_steady - size_t(1072) * MiB);

    // Hard target == 0 shrinks immediately even during mid-generation.
    MetalMindInput midgen_zero = midgen_spike;
    midgen_zero.allow_grow = false;
    midgen_zero.mid_gen = true;
    midgen_zero.held_cache_bytes = size_t(400) * MiB;
    midgen_zero.metal_allocated_bytes = steady_metal_non_cache + midgen_zero.held_cache_bytes;
    midgen_zero.host_avail_bytes = 0;
    const MetalMindResult midgen_emerg = metal_evaluate_mind_calc(midgen_zero);
    CHECK(midgen_emerg.action == MetalMindAction::Shrink && midgen_emerg.target_bytes == 0);

    // 4. Idle vision teardown (bare VRAM / VRAM 512): ext returns to 0 and lagging XNU VM credits freed 6.35 GiB cache,
    //    restoring cleanly back toward ~7.5+ GiB baseline in ONE resize (never crippled at 2.68 GiB!).
    const size_t ext_down = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_down == 0);
    const MetalVmSample stale_down_vm{11200 * MiB, 4600 * MiB, 5200 * MiB, 4446 * MiB, true};
    const MetalPendingFreeSnapshot pending_down{held_steady, 2800 * MiB, stale_down_vm};
    const auto avail_down = metal_avail_with_pending_free_calc(
        2800 * MiB, total_24g, total_24g, stale_down_vm, /*use_small_ram_vm=*/true, pending_down);
    CHECK(avail_down.has_value());
    const size_t cap_down = metal_small_ram_cap_for_calc(total_24g, stale_down_vm.swap_used_bytes, false);
    const size_t eff_cap_down = metal_effective_small_cap_calc(cap_down, ext_down);
    const size_t host_room_down = *avail_down > base_host_res ? size_t(*avail_down - base_host_res) : 0;
    const size_t cap_room_down = eff_cap_down - steady_non_cache;
    const size_t restored_arena = std::min(host_room_down, cap_room_down);
    CHECK(restored_arena >= size_t(7500) * MiB); // restores full baseline instead of crippling to 2741 MiB!
}

void test_pending_free_partial_and_full_reclaim() {
    constexpr uint64_t total_24g = 24 * GiB;
    const MetalVmSample pre_vm{12000 * MiB, 5000 * MiB, 3000 * MiB, 4500 * MiB, true};
    const MetalPendingFreeSnapshot pending{size_t(6000) * MiB, 3000 * MiB, pre_vm};

    // No reclaim yet -> full 6000 MiB credited.
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 3000 * MiB, pre_vm) == 6000 * MiB);

    // XNU already reclaimed 3500 MiB (wired dropped 3500 MiB, reclaimable rose 3500 MiB) -> only 2500 MiB credited.
    const MetalVmSample half_vm{8500 * MiB, 5000 * MiB, 6500 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 4000 * MiB, half_vm) == 2500 * MiB);

    // XNU already reclaimed all 6000+ MiB -> 0 credited (never double-counts!).
    const MetalVmSample full_vm{5500 * MiB, 5000 * MiB, 9200 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 9000 * MiB, full_vm) == 0);

    // Result never exceeds cap_ram (cgroup or total_ram).
    const MetalPendingFreeSnapshot pending_high{size_t(6000) * MiB, 20 * GiB, pre_vm};
    const auto capped = metal_avail_with_pending_free_calc(
        20 * GiB, total_24g, total_24g, pre_vm, /*use_small_ram_vm=*/false, pending_high);
    CHECK(capped.has_value() && *capped == total_24g);
}

void test_16gib_and_above_24gib_host_reserve_rules() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_36g = 36 * GiB;
    const size_t ext = size_t(1024) * MiB;

    // 16 GiB: small_cap != SIZE_MAX -> small_cap shrinks by 1024 MiB, host_reserve stays 1536 MiB everywhere.
    const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false);
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);
    CHECK(metal_effective_small_cap_calc(cap16, ext) == cap16 - ext);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/false) == hres16);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/true) == hres16);

    // 36 GiB (> 24 GiB): small_cap == SIZE_MAX -> pre-launch sizing reserves base + ext (5 GiB),
    // runtime metal_mind_memory keeps base (4 GiB) so resident vision encoder is not double-deducted.
    const size_t cap36 = metal_small_ram_cap_for_calc(total_36g, 0, false);
    const size_t hres36 = metal_host_reserve_for_ram_calc(total_36g);
    CHECK(cap36 == SIZE_MAX && hres36 == size_t(4) * GiB);
    CHECK(metal_effective_small_cap_calc(cap36, ext) == SIZE_MAX);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/false) == hres36 + ext);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/true) == hres36);
}

void test_24gib_m4_oscillation_replay() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache_metal = size_t(3600) * MiB;
    constexpr size_t host_own = size_t(128) * MiB;
    constexpr size_t base_host_res = size_t(3072) * MiB;

    // 24 GiB M4 at calm 5.5 GiB swap (pressure = WARN(2)): cap = 11796 - 768 = 11028 MiB -> cap_target ~7300 MiB.
    const size_t cap_calm = metal_small_ram_cap_for_calc(total_24g, 5632 * MiB, /*swap_growing=*/false, 2);
    const size_t cap_mild_grow = metal_small_ram_cap_for_calc(total_24g, 5664 * MiB, /*swap_growing=*/true, 2, false);
    CHECK(cap_calm > cap_mild_grow);
    // Smooth swap_growing trim drops cap by only 256 MiB (inside 512 MiB deadband), NOT a 1.25 GiB cliff!
    CHECK(cap_calm - cap_mild_grow <= size_t(256) * MiB);

    // Start at held = 5849 MiB (observed pre-grow state on 24 GiB M4).
    MetalMindInput in{};
    in.held_cache_bytes = size_t(5849) * MiB;
    in.metal_allocated_bytes = non_cache_metal + in.held_cache_bytes;
    in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = base_host_res;
    in.total_ram_bytes = total_24g;
    in.vm = {6000 * MiB, 4000 * MiB, 8500 * MiB, 5632 * MiB, true, 2, 100 * MiB};
    in.host_avail_bytes = 8500 * MiB;
    in.host_footprint_bytes = host_own;
    in.allow_grow = true;
    in.growth_samples = 0;

    // 1st calm sample arms confirmation only.
    const MetalMindResult s1 = metal_evaluate_mind_calc(in);
    CHECK(s1.action == MetalMindAction::None && s1.next_growth_samples == 1);

    // 2nd calm sample grows with >= 512 MiB headroom below cap_target and <= 1 GiB step.
    in.growth_samples = s1.next_growth_samples;
    in.growth_sample_due = true;
    const MetalMindResult s2 = metal_evaluate_mind_calc(in);
    CHECK(s2.action == MetalMindAction::Grow);
    CHECK(s2.target_bytes <= s2.cap_target - kMetalGrowHeadroomBytes);
    CHECK(s2.target_bytes <= in.held_cache_bytes + kMetalMaxGrowStepBytes);

    // Replay 32 MiB swap_growing jitter immediately after grow (both with and without shrink_cooldown):
    // ZERO grow->shrink oscillation!
    const size_t post_grow_held = s2.target_bytes;
    for (bool cd : {true, false}) {
        MetalMindInput jitter = in;
        jitter.held_cache_bytes = post_grow_held;
        jitter.metal_allocated_bytes = non_cache_metal + post_grow_held;
        jitter.free_vram_bytes = metal_rec_max - jitter.metal_allocated_bytes;
        jitter.vm.swap_used_bytes = 5664 * MiB; // +32 MiB jitter
        jitter.swap_growing = true;
        jitter.severe_swap_thrash = false;
        jitter.shrink_cooldown = cd;
        jitter.growth_samples = 0;
        const MetalMindResult r = metal_evaluate_mind_calc(jitter);
        CHECK(r.action == MetalMindAction::None);
    }
}

void test_grow_headroom_and_damped_step() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache = size_t(3000) * MiB;
    const size_t cap24 = metal_small_ram_cap_for_calc(total_24g, 0, false, 1);
    const size_t cap_target = cap24 - non_cache;

    auto make_in = [&](size_t held) {
        MetalMindInput in{};
        in.held_cache_bytes = held;
        in.metal_allocated_bytes = non_cache + held;
        in.free_vram_bytes = metal_rec_max - in.metal_allocated_bytes;
        in.reserve_bytes = size_t(512) * MiB;
        in.base_host_reserve_bytes = size_t(3072) * MiB;
        in.total_ram_bytes = total_24g;
        in.vm = {4000 * MiB, 2000 * MiB, 14 * GiB, 0, true, 1, 0};
        in.host_avail_bytes = 14 * GiB;
        in.allow_grow = true;
        in.growth_samples = 1;
        in.growth_sample_due = true;
        return in;
    };

    // Gap of 850 MiB (< 512 MiB headroom + 512 MiB growth margin = 1024 MiB) must NOT grow.
    const MetalMindResult too_close = metal_evaluate_mind_calc(make_in(cap_target - size_t(850) * MiB));
    CHECK(too_close.action == MetalMindAction::None);

    // Exact 1024 MiB gap grows by 512 MiB, leaving exactly 512 MiB headroom below cap_target.
    const size_t held_1g = cap_target - size_t(1024) * MiB;
    const MetalMindResult exact_1g = metal_evaluate_mind_calc(make_in(held_1g));
    CHECK(exact_1g.action == MetalMindAction::Grow);
    CHECK(exact_1g.target_bytes == cap_target - kMetalGrowHeadroomBytes);
    CHECK(exact_1g.target_bytes - held_1g == kMetalGrowthMarginBytes);

    // Large 3 GiB gap is damped to a single 1 GiB step (kMetalMaxGrowStepBytes).
    const size_t held_3g = cap_target - size_t(3072) * MiB;
    const MetalMindResult damped = metal_evaluate_mind_calc(make_in(held_3g));
    CHECK(damped.action == MetalMindAction::Grow);
    CHECK(damped.target_bytes == held_3g + kMetalMaxGrowStepBytes);
    CHECK(cap_target - damped.target_bytes >= kMetalGrowHeadroomBytes);
}

void test_small_ram_never_bypasses_2sample_confirmation() {
    for (uint64_t total_ram : {16 * GiB, 24 * GiB}) {
        MetalMindInput in{};
        in.held_cache_bytes = size_t(1024) * MiB;
        in.metal_allocated_bytes = size_t(3000) * MiB;
        in.free_vram_bytes = size_t(10) * GiB;
        in.reserve_bytes = size_t(256) * MiB;
        in.base_host_reserve_bytes = metal_host_reserve_for_ram_calc(total_ram);
        in.total_ram_bytes = total_ram;
        in.vm = {2000 * MiB, 1000 * MiB, 10 * GiB, 0, true, 1, 0};
        in.host_avail_bytes = 10 * GiB;
        in.allow_grow = true;
        in.growth_samples = 0;
        in.growth_sample_due = true;

        // Even with 0 swap and >= 3 GiB gap, <= 24 GiB MUST NOT bypass 2-sample confirmation.
        const MetalMindResult r1 = metal_evaluate_mind_calc(in);
        CHECK(r1.action == MetalMindAction::None && r1.next_growth_samples == 1);

        in.growth_samples = 1;
        in.growth_sample_due = false;
        const MetalMindResult r_early = metal_evaluate_mind_calc(in);
        CHECK(r_early.action == MetalMindAction::None && r_early.next_growth_samples == 1);

        in.growth_sample_due = true;
        const MetalMindResult r2 = metal_evaluate_mind_calc(in);
        CHECK(r2.action == MetalMindAction::Grow);
        CHECK(r2.target_bytes == in.held_cache_bytes + kMetalMaxGrowStepBytes);
    }

    // > 24 GiB (36 GiB, eff_small_cap == SIZE_MAX) STILL permits 1-sample severe_underfill, damped to 1 GiB step.
    MetalMindInput big{};
    big.held_cache_bytes = size_t(2048) * MiB;
    big.free_vram_bytes = size_t(16) * GiB;
    big.reserve_bytes = size_t(512) * MiB;
    big.base_host_reserve_bytes = size_t(4) * GiB;
    big.total_ram_bytes = 36 * GiB;
    big.vm = {4 * GiB, 2 * GiB, 20 * GiB, 0, true, 1, 0};
    big.host_avail_bytes = 20 * GiB;
    big.allow_grow = true;
    big.growth_samples = 0;
    const MetalMindResult rb = metal_evaluate_mind_calc(big);
    CHECK(rb.action == MetalMindAction::Grow);
    CHECK(rb.target_bytes == big.held_cache_bytes + kMetalMaxGrowStepBytes);
}

void test_grow_shrink_cooldown_and_oom_invariants() {
    constexpr uint64_t total_24g = 24 * GiB;
    MetalMindInput in{};
    in.held_cache_bytes = size_t(5000) * MiB;
    in.metal_allocated_bytes = size_t(8000) * MiB;
    in.free_vram_bytes = size_t(10) * GiB;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = size_t(3072) * MiB;
    in.total_ram_bytes = total_24g;
    in.vm = {6000 * MiB, 4000 * MiB, 2000 * MiB, 2000 * MiB, true, 2, 0};
    in.host_avail_bytes = 2000 * MiB; // 1072 MiB below host_reserve -> target = 3928 MiB (< held by > 512 MiB)
    in.allow_grow = true;
    in.shrink_cooldown = true;

    // 1. Non-emergency shrink during post-grow cooldown is suppressed under NORMAL/WARN.
    for (uint32_t lvl : {1u, 2u}) {
        in.vm.pressure_level = lvl;
        const MetalMindResult suppressed = metal_evaluate_mind_calc(in);
        CHECK(suppressed.action == MetalMindAction::None);
    }

    // 2. XNU CRITICAL pressure (4) MUST STILL shrink immediately even during shrink_cooldown!
    in.vm.pressure_level = kMetalVmPressureCritical;
    const MetalMindResult crit = metal_evaluate_mind_calc(in);
    CHECK(crit.action == MetalMindAction::Shrink);

    // 3. Hard reserve deficit (target == 0) MUST STILL shrink immediately even during shrink_cooldown and NORMAL pressure!
    MetalMindInput zero_in = in;
    zero_in.vm.pressure_level = kMetalVmPressureNormal;
    zero_in.held_cache_bytes = size_t(400) * MiB;
    zero_in.metal_allocated_bytes = size_t(3400) * MiB;
    zero_in.host_avail_bytes = 0;
    zero_in.shrink_cooldown = true;
    const MetalMindResult z = metal_evaluate_mind_calc(zero_in);
    CHECK(z.action == MetalMindAction::Shrink && z.target_bytes == 0);

    // 4. Severe swapout thrash (> 128 MiB) still applies full 2 GiB cap trim on 16/24 GiB Macs.
    const size_t cap24_base = metal_small_ram_cap_for_calc(total_24g, 0, false, 2);
    const size_t cap24_thrash =
        metal_small_ram_cap_for_calc(total_24g, 7 * GiB, /*swap_growing=*/true, 2, /*severe_swap_thrash=*/true);
    CHECK(cap24_thrash == cap24_base - size_t(2) * GiB);
}

void test_mid_gen_vs_request_boundary_separation() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;
    constexpr size_t non_cache = size_t(3000) * MiB;

    MetalMindInput base{};
    base.held_cache_bytes = size_t(6000) * MiB;
    base.metal_allocated_bytes = non_cache + base.held_cache_bytes;
    base.free_vram_bytes = metal_rec_max - base.metal_allocated_bytes;
    base.reserve_bytes = size_t(512) * MiB;
    base.base_host_reserve_bytes = size_t(3072) * MiB;
    base.total_ram_bytes = total_24g;
    base.vm = {5000 * MiB, 3000 * MiB, 2000 * MiB, 2000 * MiB, true, 2, 0};
    base.host_avail_bytes = 2000 * MiB; // 1072 MiB below host_reserve -> shrink-host
    base.allow_grow = false;

    // 1. Request boundary (mid_gen=false, allow_grow=false): MUST execute non-emergency shrink-host!
    base.mid_gen = false;
    const MetalMindResult rb_host = metal_evaluate_mind_calc(base);
    CHECK(rb_host.action == MetalMindAction::Shrink);
    CHECK(std::strcmp(rb_host.reason, "shrink-host") == 0);
    CHECK(rb_host.target_bytes == base.held_cache_bytes - size_t(1072) * MiB);

    // 2. Request boundary (mid_gen=false, allow_grow=false): MUST execute non-emergency shrink-cap!
    MetalMindInput cap_in = base;
    cap_in.host_avail_bytes = 12 * GiB;
    cap_in.vm = {4000 * MiB, 2000 * MiB, 12 * GiB, 7 * GiB, true, 2, 0};
    cap_in.swap_growing = true;
    cap_in.severe_swap_thrash = true; // -2 GiB cap trim -> cap_target ~ 6748 MiB
    cap_in.held_cache_bytes = size_t(7800) * MiB;
    cap_in.metal_allocated_bytes = non_cache + cap_in.held_cache_bytes;
    cap_in.free_vram_bytes = metal_rec_max - cap_in.metal_allocated_bytes;
    const MetalMindResult rb_cap = metal_evaluate_mind_calc(cap_in);
    CHECK(rb_cap.action == MetalMindAction::Shrink);
    CHECK(std::strcmp(rb_cap.reason, "shrink-cap") == 0);

    // 3. Request boundary (mid_gen=false, allow_grow=false): MUST still suppress growth when surplus exists!
    MetalMindInput grow_in = base;
    grow_in.held_cache_bytes = size_t(2000) * MiB;
    grow_in.metal_allocated_bytes = non_cache + grow_in.held_cache_bytes;
    grow_in.free_vram_bytes = metal_rec_max - grow_in.metal_allocated_bytes;
    grow_in.vm = {3000 * MiB, 1000 * MiB, 14 * GiB, 0, true, 1, 0};
    grow_in.host_avail_bytes = 14 * GiB;
    grow_in.growth_samples = 1;
    grow_in.growth_sample_due = true;
    grow_in.mid_gen = false;
    grow_in.allow_grow = false;
    const MetalMindResult rb_no_grow = metal_evaluate_mind_calc(grow_in);
    CHECK(rb_no_grow.action == MetalMindAction::None);
    CHECK(std::strcmp(rb_no_grow.reason, "allow-grow-off") == 0);
    CHECK(rb_no_grow.next_growth_samples == 1);

    // 4. Mid-generation (mid_gen=true, allow_grow=false): defers non-emergency shrink-host & shrink-cap,
    //    but STILL shrinks immediately on CRITICAL (P=4) and target == 0.
    base.mid_gen = true;
    const MetalMindResult mg_defer = metal_evaluate_mind_calc(base);
    CHECK(mg_defer.action == MetalMindAction::None && std::strcmp(mg_defer.reason, "defer-midgen") == 0);
    cap_in.mid_gen = true;
    const MetalMindResult mg_cap_defer = metal_evaluate_mind_calc(cap_in);
    CHECK(mg_cap_defer.action == MetalMindAction::None && std::strcmp(mg_cap_defer.reason, "defer-midgen") == 0);
    base.vm.pressure_level = kMetalVmPressureCritical;
    const MetalMindResult mg_crit = metal_evaluate_mind_calc(base);
    CHECK(mg_crit.action == MetalMindAction::Shrink && std::strcmp(mg_crit.reason, "critical") == 0);
    base.vm.pressure_level = kMetalVmPressureNormal;
    base.held_cache_bytes = size_t(300) * MiB;
    base.host_avail_bytes = 0;
    const MetalMindResult mg_zero = metal_evaluate_mind_calc(base);
    CHECK(mg_zero.action == MetalMindAction::Shrink && mg_zero.target_bytes == 0 &&
          std::strcmp(mg_zero.reason, "hard-deficit") == 0);
}

void test_max_cache_bytes_clamps_grow_and_shrink() {
    constexpr uint64_t total_36g = 36 * GiB;
    MetalMindInput in{};
    in.held_cache_bytes = size_t(2000) * MiB;
    in.free_vram_bytes = size_t(20) * GiB;
    in.reserve_bytes = size_t(512) * MiB;
    in.base_host_reserve_bytes = size_t(4) * GiB;
    in.total_ram_bytes = total_36g;
    in.vm = {4 * GiB, 2 * GiB, 20 * GiB, 0, true, 1, 0};
    in.host_avail_bytes = 20 * GiB;
    in.allow_grow = true;
    in.growth_samples = 1;
    in.growth_sample_due = true;

    // 1. max_cache_bytes clamps growth: cap = 3200 MiB -> safe_grow_target = 2688 MiB (<= 3200 - 512).
    in.max_cache_bytes = size_t(3200) * MiB;
    const MetalMindResult clamped_grow = metal_evaluate_mind_calc(in);
    CHECK(clamped_grow.action == MetalMindAction::Grow);
    CHECK(clamped_grow.target_bytes == size_t(3200) * MiB - kMetalGrowHeadroomBytes);

    // 2. When already within headroom+margin of max_cache_bytes, growth is blocked.
    in.max_cache_bytes = size_t(2900) * MiB; // 2900 - 512 = 2388 -> delta 388 < 512 MiB
    const MetalMindResult blocked_grow = metal_evaluate_mind_calc(in);
    CHECK(blocked_grow.action == MetalMindAction::None);

    // 3. max_cache_bytes below held - 512 MiB triggers shrink-max-vram (even when allow_grow=false at request boundary).
    in.held_cache_bytes = size_t(4000) * MiB;
    in.max_cache_bytes = size_t(2500) * MiB;
    in.allow_grow = false;
    in.mid_gen = false;
    const MetalMindResult shrunk = metal_evaluate_mind_calc(in);
    CHECK(shrunk.action == MetalMindAction::Shrink);
    CHECK(shrunk.target_bytes == size_t(2500) * MiB);
    CHECK(std::strcmp(shrunk.reason, "shrink-max-vram") == 0);
}

void test_pending_free_snapshot_composition_and_host_reclaim() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);

    // 1. Fresh pageable snapshot composition when no outer pending free is active.
    const MetalVmSample pre_vm{5500 * MiB, 5100 * MiB, 1600 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalPendingFreeSnapshot empty{};
    CHECK(!metal_compose_pending_free_snapshot(empty, 0, 0, 1600 * MiB, pre_vm).has_pending());

    const MetalPendingFreeSnapshot host_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 1600 * MiB, pre_vm);
    CHECK(host_snap.freed_bytes == 0 && host_snap.pageable_freed_bytes == size_t(400) * MiB && host_snap.has_pending());
    CHECK(host_snap.pre_file_backed.has_value() && *host_snap.pre_file_backed == 1600 * MiB);
    CHECK(host_snap.pre_vm.wired_bytes == pre_vm.wired_bytes &&
          host_snap.pre_vm.reclaimable_bytes == pre_vm.reclaimable_bytes);

    // 2. Dense-model 16 GiB KV growth headroom recovery (pageable frees ONLY):
    //    wired (5600) + comp (5200) = 10800 MiB > 65% of 16 GiB (10649 MiB) -> falls back to file_backed = 1600 MiB.
    const MetalVmSample tight_vm{5600 * MiB, 5200 * MiB, 1600 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const auto avail_before = metal_small_ram_avail_from_vm_calc(
        1600 * MiB, total_16g, tight_vm.wired_bytes, tight_vm.reclaimable_bytes,
        tight_vm.compressor_bytes, tight_vm.swap_used_bytes, tight_vm.pressure_level);
    CHECK(avail_before.has_value() && *avail_before == 1600 * MiB);
    const size_t room_before = size_t(*avail_before - hres16);
    CHECK(room_before == size_t(64) * MiB);

    const size_t peak = size_t(400) * MiB;
    const MetalPendingFreeSnapshot reclaim_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 1600 * MiB, tight_vm);

    // 2a. XNU VM counters completely lag -> full 400 MiB pageable credited onto file_backed -> 2000 MiB (room 464 MiB).
    const auto avail_lag = metal_avail_with_pending_free_calc(
        1600 * MiB, total_16g, total_16g, tight_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_lag.has_value() && *avail_lag == 2000 * MiB);
    CHECK(size_t(*avail_lag - hres16) == size_t(464) * MiB && size_t(*avail_lag - hres16) >= peak);

    // 2b. XNU partially reflected 250 MiB in file_backed -> unreturned = 150 MiB -> exact 2000 MiB (no double-count).
    const MetalVmSample partial_vm{5600 * MiB, 5200 * MiB, 1850 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalUnreclaimedFree split_partial = metal_unreclaimed_free_split_calc(reclaim_snap, 1850 * MiB, partial_vm);
    CHECK(split_partial.wired_bytes == 0 && split_partial.pageable_bytes == 150 * MiB);
    const auto avail_partial = metal_avail_with_pending_free_calc(
        1850 * MiB, total_16g, total_16g, partial_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_partial.has_value() && *avail_partial == 2000 * MiB);

    // 2c. XNU fully reflected all 400 MiB -> unreturned = 0 -> exact 2000 MiB (no double-count).
    const MetalVmSample done_vm{5600 * MiB, 5200 * MiB, 2000 * MiB, 3000 * MiB, true, kMetalVmPressureWarn, 0};
    CHECK(metal_unreclaimed_free_bytes_calc(reclaim_snap, 2000 * MiB, done_vm) == 0);
    const auto avail_done = metal_avail_with_pending_free_calc(
        2000 * MiB, total_16g, total_16g, done_vm, /*use_small_ram_vm=*/true, reclaim_snap);
    CHECK(avail_done.has_value() && *avail_done == 2000 * MiB);

    // 2d. Insufficient host reclaim (100 MiB freed for 336 MiB deficit) stays below peak (still fails with KvFull).
    const MetalPendingFreeSnapshot small_snap =
        metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(100) * MiB, 1600 * MiB, tight_vm);
    const auto avail_short = metal_avail_with_pending_free_calc(
        1600 * MiB, total_16g, total_16g, tight_vm, /*use_small_ram_vm=*/true, small_snap);
    CHECK(avail_short.has_value() && size_t(*avail_short - hres16) == size_t(164) * MiB &&
          size_t(*avail_short - hres16) < peak);

    // 2e. CRITICAL OOM GUARD INVARIANT: pageable heap frees MUST NEVER lower effective wired_bytes or
    //     disengage the 65% (wired + compressor) or 55% (wired) hard guards to jump to reclaimable_bytes!
    {
        // Counterexample 1: wired=6000 MiB, comp=4800 MiB (10800 > 65% = 10649 MiB), file_backed=1200, reclaim=4500.
        // Freeing 200 MiB pageable heap MUST yield 1400 MiB (file_backed + 200), NEVER 4700 MiB!
        const MetalVmSample guard65_vm{6000 * MiB, 4800 * MiB, 4500 * MiB, 2000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot pag200 =
            metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(200) * MiB, 1200 * MiB, guard65_vm);
        const auto res65 = metal_avail_with_pending_free_calc(
            1200 * MiB, total_16g, total_16g, guard65_vm, /*use_small_ram_vm=*/true, pag200);
        CHECK(res65.has_value() && *res65 == 1400 * MiB);

        // Counterexample 2: wired=9100 MiB (> 55% = 9011 MiB), comp=0, file_backed=1200, reclaim=4500.
        // Freeing 100 MiB pageable heap MUST keep wired > 55% and yield 1300 MiB, NEVER 4600 MiB!
        const MetalVmSample guard55_vm{9100 * MiB, 0, 4500 * MiB, 1000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot pag100 =
            metal_compose_pending_free_snapshot(empty, /*wired=*/0, /*pageable=*/size_t(100) * MiB, 1200 * MiB, guard55_vm);
        const auto res55 = metal_avail_with_pending_free_calc(
            1200 * MiB, total_16g, total_16g, guard55_vm, /*use_small_ram_vm=*/true, pag100);
        CHECK(res55.has_value() && *res55 == 1300 * MiB);

        // Pageable frees also ignore unrelated wired_bytes drops (only reconcile against file_backed/reclaimable).
        const MetalVmSample wired_dropped_vm{8800 * MiB, 0, 4500 * MiB, 1000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalUnreclaimedFree split_wd = metal_unreclaimed_free_split_calc(pag100, 1200 * MiB, wired_dropped_vm);
        CHECK(split_wd.wired_bytes == 0 && split_wd.pageable_bytes == 100 * MiB);
    }

    // 3. Nested composition of wired outer free (1000 MiB) + pageable inner free (400 MiB):
    //    preserves outer baseline, tracks wired and pageable independently, and never double-counts reclamation.
    {
        const MetalVmSample outer_vm{7000 * MiB, 4500 * MiB, 1400 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot outer{size_t(1000) * MiB, 1400 * MiB, outer_vm};
        const MetalVmSample inner_vm{6400 * MiB, 4500 * MiB, 2000 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot composed =
            metal_compose_pending_free_snapshot(outer, /*wired=*/0, /*pageable=*/size_t(400) * MiB, 2000 * MiB, inner_vm);
        CHECK(composed.freed_bytes == size_t(1000) * MiB && composed.pageable_freed_bytes == size_t(400) * MiB);
        CHECK(composed.pre_file_backed.has_value() && *composed.pre_file_backed == 1400 * MiB);
        CHECK(composed.pre_vm.wired_bytes == outer_vm.wired_bytes &&
              composed.pre_vm.reclaimable_bytes == outer_vm.reclaimable_bytes);
        // XNU already reclaimed 600 MiB (wired dropped 600, file_backed & reclaimable rose 600):
        // wired unreturned = 400 MiB, pageable unreturned = 400 MiB, total = 800 MiB.
        const MetalUnreclaimedFree sp1 = metal_unreclaimed_free_split_calc(composed, 2000 * MiB, inner_vm);
        CHECK(sp1.wired_bytes == 400 * MiB && sp1.pageable_bytes == 400 * MiB && sp1.total_bytes() == 800 * MiB);

        // XNU reclaimed 1150 MiB in file_backed/reclaimable (covers all 1000 MiB wired + 150 MiB pageable):
        // wired unreturned = 0, pageable unreturned = 250 MiB (no double-counting!).
        const MetalVmSample post_both{6000 * MiB, 4500 * MiB, 2550 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalUnreclaimedFree sp2 = metal_unreclaimed_free_split_calc(composed, 2550 * MiB, post_both);
        CHECK(sp2.wired_bytes == 0 && sp2.pageable_bytes == 250 * MiB && sp2.total_bytes() == 250 * MiB);
    }

    // 4. Saturation on size_t overflow for both wired and pageable fields.
    const MetalVmSample sat_vm{7000 * MiB, 4500 * MiB, 1400 * MiB, 2500 * MiB, true, kMetalVmPressureWarn, 0};
    const MetalPendingFreeSnapshot near_max{SIZE_MAX - 10, 1400 * MiB, sat_vm, SIZE_MAX - 5};
    const MetalPendingFreeSnapshot sat = metal_compose_pending_free_snapshot(near_max, 100, 50, 2000 * MiB, sat_vm);
    CHECK(sat.freed_bytes == SIZE_MAX && sat.pageable_freed_bytes == SIZE_MAX);
}

void test_kv_growth_reclaim_plan() {
    constexpr uint64_t total_16g = 16 * GiB;
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);

    // 1. Exact 16 GiB clamped-zero shortfall: avail = 1273 MiB < host_reserve = 1536 MiB (room clamps to 0),
    //    peak = 306 MiB, parked = 347 MiB + auto_prefix = 249 MiB = 596 MiB.
    //    Target MUST include the 263 MiB shortfall below host_reserve: 263 + 306 = 569 MiB (NOT clamped 306 MiB!).
    {
        const size_t peak = size_t(306) * MiB;
        const size_t vram_room = size_t(5000) * MiB;
        const size_t cap_room = size_t(3000) * MiB;
        const uint64_t avail_before = 1273 * MiB;
        const MetalKvGrowthReclaimPlan plan =
            metal_kv_growth_reclaim_plan(peak, vram_room, avail_before, hres16, cap_room);
        CHECK(plan.host_cache_target == size_t(569) * MiB);
        CHECK(plan.metal_or_cap_need == 0);
        CHECK(plan.engine_scratch_target == size_t(569) * MiB);

        // Parked alone (347 MiB) is < 569 MiB, so Conversations continues into Stage 2 auto-prefixes (+249 MiB = 596 MiB).
        CHECK(size_t(347) * MiB < plan.host_cache_target);
        const size_t host_cache_freed = size_t(347 + 249) * MiB; // 596 MiB
        CHECK(host_cache_freed >= plan.host_cache_target);
        CHECK(plan.scratch_target_after_host_cache(host_cache_freed) == 0);

        // Pending-free headroom recovery under lagging XNU counters: 1273 + 596 = 1869 -> room = 333 MiB >= 306 MiB!
        const MetalVmSample lag_vm{5800 * MiB, 5100 * MiB, avail_before, 3000 * MiB, true, kMetalVmPressureWarn, 0};
        const MetalPendingFreeSnapshot snap = metal_compose_pending_free_snapshot(
            MetalPendingFreeSnapshot{}, /*wired=*/0, /*pageable=*/host_cache_freed, avail_before, lag_vm);
        const auto avail_after = metal_avail_with_pending_free_calc(
            avail_before, total_16g, total_16g, lag_vm, /*use_small_ram_vm=*/true, snap);
        CHECK(avail_after.has_value() && *avail_after == 1869 * MiB);
        const size_t room_after = size_t(*avail_after - hres16);
        CHECK(room_after == size_t(333) * MiB && room_after >= peak);
    }

    // 2. Process-local <= 24 GiB cap (`cap_room`) ONLY bottleneck:
    //    vram_room and avail have ample headroom -> host_cache_target MUST be 0 (do NOT evict parked conversations!),
    //    while engine_scratch_target / scratch_target_after_host_cache(0) asks shrink_host_ram for cap_need.
    {
        const size_t peak = size_t(400) * MiB;
        const MetalKvGrowthReclaimPlan plan = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, /*avail_opt=*/4000 * MiB, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(plan.host_cache_target == 0);
        CHECK(plan.metal_or_cap_need == size_t(200) * MiB);
        CHECK(plan.engine_scratch_target == size_t(200) * MiB);
        CHECK(plan.scratch_target_after_host_cache(0) == size_t(200) * MiB);
    }

    // 3. Metal-only VRAM (`vram_room`) bottleneck: Conversations holds C++ heap (zero MTLBuffers),
    //    so host_cache_target MUST be 0 and scratch_target_after_host_cache(0) MUST equal vram_need!
    {
        const size_t peak = size_t(400) * MiB;
        const MetalKvGrowthReclaimPlan plan = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(200) * MiB, /*avail_opt=*/4000 * MiB, hres16, /*cap_room=*/size_t(3000) * MiB);
        CHECK(plan.host_cache_target == 0);
        CHECK(plan.metal_or_cap_need == size_t(200) * MiB);
        CHECK(plan.engine_scratch_target == size_t(200) * MiB);
        CHECK(plan.scratch_target_after_host_cache(0) == size_t(200) * MiB);
    }

    // 4. Combined avail_need + metal_or_cap_need bottlenecks:
    //    External conversation eviction reduces avail_need, NOT vram_need or cap_need.
    {
        // 4a: avail_need (100 MiB) < cap_need (200 MiB); freeing 150 MiB of parked convs clears avail_need,
        //     yet shrink_host_ram MUST still be asked for the full 200 MiB cap_need!
        const size_t peak = size_t(400) * MiB;
        const uint64_t avail = uint64_t(hres16) + uint64_t(300) * MiB; // avail_need = 100 MiB
        const MetalKvGrowthReclaimPlan p1 = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, avail, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(p1.host_cache_target == size_t(100) * MiB);
        CHECK(p1.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p1.engine_scratch_target == size_t(200) * MiB);
        CHECK(p1.scratch_target_after_host_cache(size_t(150) * MiB) == size_t(200) * MiB);

        // 4b: avail_need (100 MiB) < vram_need (200 MiB); freeing 150 MiB of parked convs clears avail_need,
        //     yet shrink_host_ram MUST still be asked for the full 200 MiB vram_need!
        const MetalKvGrowthReclaimPlan p_vr = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(200) * MiB, avail, hres16, /*cap_room=*/size_t(3000) * MiB);
        CHECK(p_vr.host_cache_target == size_t(100) * MiB);
        CHECK(p_vr.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p_vr.scratch_target_after_host_cache(size_t(150) * MiB) == size_t(200) * MiB);

        // 4c: avail_need (300 MiB) > cap_need (200 MiB); freeing 50 MiB of parked convs leaves rem_host = 250 MiB,
        //     so shrink_host_ram is asked for max(250, 200) = 250 MiB.
        const uint64_t avail2 = uint64_t(hres16) + uint64_t(100) * MiB; // avail_need = 300 MiB
        const MetalKvGrowthReclaimPlan p2 = metal_kv_growth_reclaim_plan(
            peak, /*vram_room=*/size_t(5000) * MiB, avail2, hres16, /*cap_room=*/size_t(200) * MiB);
        CHECK(p2.host_cache_target == size_t(300) * MiB);
        CHECK(p2.metal_or_cap_need == size_t(200) * MiB);
        CHECK(p2.engine_scratch_target == size_t(300) * MiB);
        CHECK(p2.scratch_target_after_host_cache(size_t(50) * MiB) == size_t(250) * MiB);
    }

    // 5. Host availability unavailable (std::nullopt): vram_need goes only to engine scratch, not host cache.
    {
        const MetalKvGrowthReclaimPlan p_vram = metal_kv_growth_reclaim_plan(
            size_t(400) * MiB, /*vram_room=*/size_t(150) * MiB, std::nullopt, hres16, SIZE_MAX);
        CHECK(p_vram.host_cache_target == 0 && p_vram.metal_or_cap_need == size_t(250) * MiB &&
              p_vram.engine_scratch_target == size_t(250) * MiB);

        const MetalKvGrowthReclaimPlan p_ok = metal_kv_growth_reclaim_plan(
            size_t(400) * MiB, /*vram_room=*/size_t(500) * MiB, std::nullopt, hres16, SIZE_MAX);
        CHECK(p_ok.host_cache_target == 0 && p_ok.metal_or_cap_need == 0 && p_ok.engine_scratch_target == 0);
    }

    // 6. No deficit anywhere: all targets 0.
    {
        const MetalKvGrowthReclaimPlan p_none = metal_kv_growth_reclaim_plan(
            size_t(306) * MiB, size_t(5000) * MiB, 2000 * MiB, hres16, size_t(3000) * MiB);
        CHECK(p_none.host_cache_target == 0 && p_none.metal_or_cap_need == 0 && p_none.engine_scratch_target == 0);
    }
}

void test_end_read_reclaim_policy() {
    // 1. Exact 16 GiB 256K scenario: mid-prefill hard-deficit wiped 2,157 MiB (held = 0),
    //    while freed_prompt = 1,226 MiB and safe target = 2,157 MiB.
    //    MUST grow to full safe target (2,157 MiB), NEVER artificially truncated to held + freed_prompt (1,226 MiB)!
    {
        MetalEndReadReclaimInput in{};
        in.allow_refill = true;
        in.held_cache_bytes = 0;
        in.target_cache_bytes = size_t(2157) * MiB;
        in.freed_prompt_bytes = size_t(1226) * MiB;
        in.peak_cache_bytes = size_t(2157) * MiB;
        in.eff_pressure = kMetalVmPressureWarn;
        in.swap_growing = false;
        in.all_cached = false;
        const MetalEndReadReclaimResult r = metal_evaluate_end_read_reclaim_calc(in);
        CHECK(r.should_grow);
        CHECK(r.target_bytes == size_t(2157) * MiB);
        CHECK(std::strcmp(r.reason, "end-read-reclaim") == 0);

        // unclamp = false (STRATA_METAL_END_READ_UNCLAMP=0 rollback or > 18 GiB) preserves strict held + freed_prompt clamp.
        MetalEndReadReclaimInput clamped_in = in;
        clamped_in.unclamp = false;
        const MetalEndReadReclaimResult rcl = metal_evaluate_end_read_reclaim_calc(clamped_in);
        CHECK(rcl.should_grow && rcl.target_bytes == size_t(1226) * MiB);

        // allow_refill = false (cancel / BYIELD) must skip SSD reload completely.
        MetalEndReadReclaimInput cancel_in = in;
        cancel_in.allow_refill = false;
        const MetalEndReadReclaimResult rc = metal_evaluate_end_read_reclaim_calc(cancel_in);
        CHECK(!rc.should_grow && rc.target_bytes == 0 && std::strcmp(rc.reason, "refill-disabled") == 0);

        // CRITICAL pressure must skip.
        MetalEndReadReclaimInput crit_in = in;
        crit_in.eff_pressure = kMetalVmPressureCritical;
        const MetalEndReadReclaimResult rcrit = metal_evaluate_end_read_reclaim_calc(crit_in);
        CHECK(!rcrit.should_grow && std::strcmp(rcrit.reason, "critical") == 0);

        // swap_growing must skip.
        MetalEndReadReclaimInput sg_in = in;
        sg_in.swap_growing = true;
        const MetalEndReadReclaimResult rsg = metal_evaluate_end_read_reclaim_calc(sg_in);
        CHECK(!rsg.should_grow && std::strcmp(rsg.reason, "swap-growing") == 0);

        // all_cached must skip.
        MetalEndReadReclaimInput ac_in = in;
        ac_in.all_cached = true;
        const MetalEndReadReclaimResult rac = metal_evaluate_end_read_reclaim_calc(ac_in);
        CHECK(!rac.should_grow && std::strcmp(rac.reason, "all-cached") == 0);
    }

    // 2. Grow-only guard: target < held or target - held < 32 MiB must NEVER shrink or thrash.
    {
        MetalEndReadReclaimInput shrink_in{};
        shrink_in.allow_refill = true;
        shrink_in.held_cache_bytes = size_t(2000) * MiB;
        shrink_in.target_cache_bytes = size_t(1500) * MiB;
        shrink_in.freed_prompt_bytes = size_t(300) * MiB;
        shrink_in.peak_cache_bytes = size_t(2000) * MiB;
        shrink_in.eff_pressure = kMetalVmPressureNormal;
        const MetalEndReadReclaimResult rs = metal_evaluate_end_read_reclaim_calc(shrink_in);
        CHECK(!rs.should_grow && rs.target_bytes == shrink_in.held_cache_bytes &&
              std::strcmp(rs.reason, "no-headroom") == 0);

        MetalEndReadReclaimInput tiny_in = shrink_in;
        tiny_in.target_cache_bytes = size_t(2031) * MiB;  // +31 MiB < 32 MiB min grow
        CHECK(!metal_evaluate_end_read_reclaim_calc(tiny_in).should_grow);

        tiny_in.target_cache_bytes = size_t(2032) * MiB;  // exact +32 MiB triggers
        const MetalEndReadReclaimResult rok = metal_evaluate_end_read_reclaim_calc(tiny_in);
        CHECK(rok.should_grow && rok.target_bytes == size_t(2032) * MiB);
    }

    // 3. Trigger guards: freed_prompt >= 64 MiB (e.g. temp stage_ release) OR shrunk >= 64 MiB.
    {
        MetalEndReadReclaimInput in{};
        in.allow_refill = true;
        in.held_cache_bytes = size_t(1000) * MiB;
        in.target_cache_bytes = size_t(1500) * MiB;
        in.freed_prompt_bytes = size_t(63) * MiB;
        in.peak_cache_bytes = size_t(1063) * MiB;
        in.eff_pressure = kMetalVmPressureNormal;
        CHECK(!metal_evaluate_end_read_reclaim_calc(in).should_grow);

        // Freed temp stage_ (300 MiB) with 0 shrink triggers cleanly.
        MetalEndReadReclaimInput stage_only = in;
        stage_only.freed_prompt_bytes = size_t(300) * MiB;
        stage_only.peak_cache_bytes = size_t(1000) * MiB;
        const MetalEndReadReclaimResult rstage = metal_evaluate_end_read_reclaim_calc(stage_only);
        CHECK(rstage.should_grow && rstage.target_bytes == size_t(1500) * MiB);

        // Mid-prefill shrink (512 MiB) with 0 freed_prompt triggers cleanly when unclamp=true,
        // and does NOT trigger when unclamp=false (matches #939 baseline).
        MetalEndReadReclaimInput shrunk_only = in;
        shrunk_only.freed_prompt_bytes = 0;
        shrunk_only.peak_cache_bytes = size_t(1512) * MiB;
        const MetalEndReadReclaimResult rsh = metal_evaluate_end_read_reclaim_calc(shrunk_only);
        CHECK(rsh.should_grow && rsh.target_bytes == size_t(1500) * MiB);
        shrunk_only.unclamp = false;
        CHECK(!metal_evaluate_end_read_reclaim_calc(shrunk_only).should_grow);
    }
}

void test_end_read_reseed_planner() {
    // 0. STRATA_METAL_END_READ_RESEED default policy: strictly opt-in (off on all tiers unless env > 0).
    CHECK(!metal_end_read_reseed_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/-1));
    CHECK(!metal_end_read_reseed_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/0));
    CHECK(metal_end_read_reseed_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/false, /*env=*/1));
    CHECK(!metal_end_read_reseed_enabled_calc(/*metal_balanced=*/false, /*all_cached=*/false, /*env=*/1));
    CHECK(!metal_end_read_reseed_enabled_calc(/*metal_balanced=*/true, /*all_cached=*/true, /*env=*/1));

    // 1. Strict trade-class isolation, 2.0x hysteresis margin, and global gain ordering across trade classes.
    {
        std::vector<std::vector<MetalEndReadReseedCand>> non_res(2);
        std::vector<std::vector<MetalEndReadReseedCand>> res(2);

        // Trade class 0 (trunk): 3 hot non-res vs 3 resident (1 cold, 1 exact 2.0x boundary, 1 already hot).
        non_res[0] = {
            {0, 10, 0, 100.f, 5},
            {1, 11, 0, 40.f, 5},   // exact 2.0x of cold=20 -> MUST NOT swap
            {2, 12, 0, 0.f, 999},  // 0 prompt uses -> MUST NOT swap
        };
        res[0] = {
            {0, 0, 0, 0.f, 10},    // coldest victim (replaced by {0, 10})
            {1, 1, 0, 20.f, 10},   // 20 * 2.0 == 40 -> protected by strict > 2.0x hysteresis!
            {2, 2, 0, 50.f, 10},
        };

        // Trade class 1 (draft / larger slot): 2 hot non-res vs 1 cold res -> only 1 swap possible in class 1!
        non_res[1] = {
            {40, 5, 1, 250.f, 1},  // boosted draft expert (gain 240 > class 0's 100 -> picked 1st!)
            {40, 6, 1, 180.f, 1},  // no second victim in class 1 -> cannot cross into class 0!
        };
        res[1] = {
            {40, 0, 1, 10.f, 2},   // 250 > 10 * 2.0 -> replaced by {40, 5}
        };

        const auto pairs = metal_plan_end_read_reseed_calc(non_res, res, 512, kMetalEndReadReseedMinRatio);
        CHECK(pairs.size() == 2);
        CHECK(pairs[0].trade == 1 && pairs[0].in_il == 40 && pairs[0].in_e == 5 &&
              pairs[0].out_il == 40 && pairs[0].out_e == 0);
        CHECK(pairs[1].trade == 0 && pairs[1].in_il == 0 && pairs[1].in_e == 10 &&
              pairs[1].out_il == 0 && pairs[1].out_e == 0);
    }

    // 2. max_swaps cap (0 and 1) and already-hot resident cache (0 swaps).
    {
        std::vector<std::vector<MetalEndReadReseedCand>> non_res(1);
        std::vector<std::vector<MetalEndReadReseedCand>> res(1);
        non_res[0] = {{0, 3, 0, 90.f, 0}, {0, 4, 0, 80.f, 0}, {0, 5, 0, 70.f, 0}};
        res[0] = {{0, 0, 0, 1.f, 0}, {0, 1, 0, 2.f, 0}, {0, 2, 0, 3.f, 0}};

        auto nr0 = non_res;
        auto r0 = res;
        CHECK(metal_plan_end_read_reseed_calc(nr0, r0, 0).empty());

        auto nr1 = non_res;
        auto r1 = res;
        const auto p1 = metal_plan_end_read_reseed_calc(nr1, r1, 1);
        CHECK(p1.size() == 1 && p1[0].in_e == 3 && p1[0].out_e == 0);

        // Strict > 2.0x boundary: 20.01 > 10.0 * 2.0 swaps; 20.0 <= 10.0 * 2.0 does not.
        std::vector<std::vector<MetalEndReadReseedCand>> nr_b = {{{0, 2, 0, 20.01f, 0}}};
        std::vector<std::vector<MetalEndReadReseedCand>> r_b = {{{0, 0, 0, 10.0f, 0}}};
        CHECK(metal_plan_end_read_reseed_calc(nr_b, r_b, 8).size() == 1);

        std::vector<std::vector<MetalEndReadReseedCand>> nr_eq = {{{0, 2, 0, 20.0f, 0}}};
        std::vector<std::vector<MetalEndReadReseedCand>> r_eq = {{{0, 0, 0, 10.0f, 0}}};
        CHECK(metal_plan_end_read_reseed_calc(nr_eq, r_eq, 8).empty());
    }
}

void test_dq_store_release_tier_gate() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_18g = 18 * GiB;
    constexpr uint64_t total_18g_plus = 18 * GiB + 1;
    constexpr uint64_t total_24g = 24 * GiB;

    // Unset (-1): strictly <= 18 GiB defaults ON regardless of #955 flags.
    CHECK(metal_dq_store_release_enabled_calc(total_16g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_16g, -1, true));
    CHECK(metal_dq_store_release_enabled_calc(total_18g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_18g, -1, true));

    // Unset (-1): > 18 GiB or unknown RAM (0) preserves exact #955 condition.
    CHECK(!metal_dq_store_release_enabled_calc(total_18g_plus, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_18g_plus, -1, true));
    CHECK(!metal_dq_store_release_enabled_calc(total_24g, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(total_24g, -1, true));
    CHECK(!metal_dq_store_release_enabled_calc(0, -1, false));
    CHECK(metal_dq_store_release_enabled_calc(0, -1, true));

    // Explicit rollback (=0) disables everywhere; explicit opt-in (=1) enables everywhere.
    for (uint64_t ram : {uint64_t(0), total_16g, total_18g, total_18g_plus, total_24g}) {
        CHECK(!metal_dq_store_release_enabled_calc(ram, 0, false));
        CHECK(!metal_dq_store_release_enabled_calc(ram, 0, true));
        CHECK(metal_dq_store_release_enabled_calc(ram, 1, false));
        CHECK(metal_dq_store_release_enabled_calc(ram, 1, true));
    }
}

}  // namespace

int main() {
    test_24gib_elastic_vision_full_lifecycle();
    test_pending_free_partial_and_full_reclaim();
    test_16gib_and_above_24gib_host_reserve_rules();
    test_24gib_m4_oscillation_replay();
    test_grow_headroom_and_damped_step();
    test_small_ram_never_bypasses_2sample_confirmation();
    test_grow_shrink_cooldown_and_oom_invariants();
    test_mid_gen_vs_request_boundary_separation();
    test_max_cache_bytes_clamps_grow_and_shrink();
    test_pending_free_snapshot_composition_and_host_reclaim();
    test_kv_growth_reclaim_plan();
    test_end_read_reclaim_policy();
    test_end_read_reseed_planner();
    test_dq_store_release_tier_gate();
    std::printf("poly_metal_balanced_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
