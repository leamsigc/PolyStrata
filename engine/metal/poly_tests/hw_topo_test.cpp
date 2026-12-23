// metal/poly_tests/hw_topo_test.cpp - Unit tests for IOKit Metal physical topology probe,
// closed-form occupancy scaling equations, STRATA_METAL_AUTOTUNE, and STRATA_METAL_TEST_GPU_CORES.
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "quantized.hpp"
#include "strata/gpu/metal.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace strata::poly::metal_detail;

static_assert(noexcept(hw_topo()), "hw_topo() must be noexcept");
static_assert(noexcept(metal_autotune_enabled()), "metal_autotune_enabled() must be noexcept");
static_assert(noexcept(metal_prefill_fuse_enabled()), "metal_prefill_fuse_enabled() must be noexcept");
static_assert(noexcept(metal_serve_warmup_enabled()), "metal_serve_warmup_enabled() must be noexcept");
static_assert(noexcept(topo_default_prompt_batch(hw_topo())), "topo_default_prompt_batch() must be noexcept");
static_assert(noexcept(metal_dedup_max_count()), "metal_dedup_max_count() must be noexcept");

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL hw_topo_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

void test_live_iokit_probe() {
    const MetalHwTopo& t = hw_topo();
    std::printf("hw_topo live: name='%s' cores=%d from_iokit=%d mgpus=%d gps=%d gen=%d var=%c ram=%.1fGiB apple10=%d sme=%d\n",
                t.device_name.c_str(), t.gpu_cores, int(t.from_iokit), t.num_mgpus, t.num_gps, t.gpu_gen,
                t.gpu_var ? t.gpu_var : '?', double(t.host_ram_bytes) / double(uint64_t(1) << 30),
                int(t.is_apple10), int(t.has_sme));
    CHECK(t.gpu_cores > 0);
    CHECK(t.host_ram_bytes > 0);
#if defined(__APPLE__)
    const char* ov = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    if (!ov || !*ov) {
        CHECK(t.from_iokit);
        CHECK(t.num_mgpus >= 1);
        CHECK(t.gpu_gen > 0);
        CHECK(t.gpu_var != '\0');
    }
#endif
}

void test_closed_form_equations() {
    int tm, tn, tk, sg;
    CHECK(parse_mm_tile_str("16x32x64x2", tm, tn, tk, sg));
    CHECK(tm == 16 && tn == 32 && tk == 64 && sg == 2);
    CHECK(parse_mm_tile_str("32,64,64,2", tm, tn, tk, sg));
    CHECK(parse_mm_tile_str("128,64,64,4", tm, tn, tk, sg));
    CHECK(!parse_mm_tile_str("16,32,64,4", tm, tn, tk, sg));
    // 8c (M4), 10c (M5 Base), 16c/20c (Pro), 32c/40c (M4 Max), 64c/80c (M5 Ultra)
    struct Row {
        int cores;
        uint64_t nr4_min;
        uint64_t planar_nr4;
        uint32_t mma_nt2;
        uint32_t mma_nt1;
        uint32_t fast_mulr2;
        uint64_t gemm_tgs;
    };
    const Row table[] = {
        { 8,  2048,  512,  2048, 2048,    0,  16},
        {10,  2048,  640,  2048, 2048,    0,  20},
        {16,  2048, 1024,  2048, 2048,    0,  32},
        {20,  2560, 1280,  2560, 2048,    0,  40},
        {32,  4096, 2048,  4096, 2048, 1024,  64},
        {40,  5120, 2560,  5120, 2560, 1280,  80},
        {64,  8192, 4096,  8192, 4096, 2048, 128},
        {80, 10240, 5120, 10240, 5120, 2560, 160},
    };
    for (const Row& r : table) {
        CHECK(topo_nr4_min(r.cores) == r.nr4_min);
        CHECK(topo_planar_q8_nr4_min(r.cores) == r.planar_nr4);
        CHECK(topo_mma256_nt2_min_no(r.cores) == r.mma_nt2);
        CHECK(topo_mma256_nt1_min_no(r.cores) == r.mma_nt1);
        CHECK(topo_fast_mulr2_min_no(r.cores) == r.fast_mulr2);
        CHECK(topo_gemm_min_tgs(r.cores) == r.gemm_tgs);
    }

    // Edge cases: non-positive cores
    CHECK(topo_nr4_min(0) == 2048);
    CHECK(topo_nr4_min(-4) == 2048);
    CHECK(topo_planar_q8_nr4_min(0) == 512);
    CHECK(topo_mma256_nt2_min_no(0) == 2048);
    CHECK(topo_mma256_nt1_min_no(0) == 2048);
    CHECK(topo_fast_mulr2_min_no(0) == 0);
    CHECK(topo_fast_mulr2_min_no(31) == 0);
    CHECK(topo_gemm_min_tgs(0) == 16);
}

void test_autotune_env_and_precedence() {
    CHECK(parse_metal_autotune_env(nullptr));
    CHECK(parse_metal_autotune_env(""));
    for (const char* t : {"1", "on", "ON", "true", "TRUE", "yes", "YES", "auto", "AUTO", "refresh", "REFRESH"}) {
        CHECK(parse_metal_autotune_env(t));
    }
    for (const char* f : {"0", "off", "OFF", "false", "FALSE", "no", "NO"}) {
        CHECK(!parse_metal_autotune_env(f));
    }
    for (const char* bad : {"2", "-1", "maybe", "always", " 1"}) {
        bool threw = false;
        try {
            (void) parse_metal_autotune_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_AUTOTUNE") != std::string::npos;
        }
        CHECK(threw);
    }

    // parse_optional_bool_env tri-state semantics
    unsetenv("STRATA_TEST_OPTIONAL_BOOL_PROBE");
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == -1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == -1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "1", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "True", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 1);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "0", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 0);
    setenv("STRATA_TEST_OPTIONAL_BOOL_PROBE", "off", 1);
    CHECK(parse_optional_bool_env("STRATA_TEST_OPTIONAL_BOOL_PROBE") == 0);
    unsetenv("STRATA_TEST_OPTIONAL_BOOL_PROBE");

    // In-process override precedence: autotune=0 disables auto-promotion, autotune=1 enables it.
    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);

    set_metal_autotune_override_for_test(0);
    CHECK(!metal_autotune_enabled());
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE") < 0) {
        CHECK(!metal_prefill_fuse_enabled());
    }
    set_metal_autotune_override_for_test(1);
    CHECK(metal_autotune_enabled());
    if (parse_optional_bool_env("STRATA_METAL_PREFILL_FUSE") < 0) {
        CHECK(metal_prefill_fuse_enabled());
    }

    // Topology override switches Apple9 vs Apple10 behavior dynamically and resets cleanly.
    const MetalHwTopo orig = hw_topo();
    MetalHwTopo fake_a10 = orig;
    fake_a10.gpu_cores = 64;
    fake_a10.is_apple10 = true;
    fake_a10.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a10);
    CHECK(hw_topo().gpu_cores == 64);
    CHECK(hw_topo().is_apple10);
    CHECK(is_apple10());
    if (parse_optional_bool_env("STRATA_METAL_MULR16") < 0) {
        set_metal_autotune_override_for_test(1);
        CHECK(metal_mulr16_mode() == 1);
        set_metal_autotune_override_for_test(0);
        CHECK(metal_mulr16_mode() == 0);
    }

    MetalHwTopo fake_a9 = orig;
    fake_a9.gpu_cores = 8;
    fake_a9.is_apple10 = false;
    set_hw_topo_override_for_test(&fake_a9);
    CHECK(hw_topo().gpu_cores == 8);
    CHECK(!hw_topo().is_apple10);
    CHECK(!is_apple10());
    if (parse_optional_bool_env("STRATA_METAL_MULR16") < 0) {
        set_metal_autotune_override_for_test(1);
        CHECK(metal_mulr16_mode() == 0);
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
    CHECK(hw_topo().is_apple10 == orig.is_apple10);
}

void test_full_mac_matrix() {
    // Cover M1-M5 x Base/Pro/Max/Ultra x 8 GB-512 GB across closed-form thresholds,
    // metal_dedup_max_count(), and STRATA_METAL_AUTOTUNE=0 rollback.
    struct MacProfile {
        const char* label;
        int cores;
        uint64_t ram_gib;
        bool is_apple10;
        uint64_t nr4_min;
        uint64_t planar_nr4;
        uint32_t mma_nt2;
        uint32_t mma_nt1;
        uint32_t fast_mulr2;
        uint64_t gemm_tgs;
        int dedup_autotune_on;
        int dedup_autotune_off;
    };
    const MacProfile profiles[] = {
        {"7c M1 Air 8GB",      7,   8, false,  2048,  512,  2048, 2048,    0,  16,  64,  64},
        {"10c M5 Base 16GB",  10,  16,  true,  2048,  640,  2048, 2048,    0,  20, 256, 256},
        {"16c M4 Pro 24GB",   16,  24, false,  2048, 1024,  2048, 2048,    0,  32, 256,  64},
        {"32c M1 Max 64GB",   32,  64, false,  4096, 2048,  4096, 2048, 1024,  64, 256,  64},
        {"40c M3 Max 128GB",  40, 128, false,  5120, 2560,  5120, 2560, 1280,  80, 256,  64},
        {"64c M5 Ultra 256GB",64, 256,  true,  8192, 4096,  8192, 4096, 2048, 128, 256, 256},
        {"80c M3 Ultra 512GB",80, 512, false, 10240, 5120, 10240, 5120, 2560, 160, 256,  64},
    };

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();
    strata::gpu::metal::set_optimize(true);
    const bool dedup_unset = (parse_optional_bool_env("STRATA_METAL_DEDUP_256") < 0);
    const bool mulr16_unset = (parse_optional_bool_env("STRATA_METAL_MULR16") < 0);

    for (const MacProfile& p : profiles) {
        MetalHwTopo fake = orig;
        fake.device_name = p.label;
        fake.gpu_cores = p.cores;
        fake.host_ram_bytes = p.ram_gib << 30;
        fake.is_apple10 = p.is_apple10;
        fake.from_iokit = false;
        set_hw_topo_override_for_test(&fake);

        CHECK(hw_topo().gpu_cores == p.cores);
        CHECK(hw_topo().host_ram_bytes == (p.ram_gib << 30));
        CHECK(hw_topo().is_apple10 == p.is_apple10);
        CHECK(topo_nr4_min(p.cores) == p.nr4_min);
        CHECK(topo_planar_q8_nr4_min(p.cores) == p.planar_nr4);
        CHECK(topo_mma256_nt2_min_no(p.cores) == p.mma_nt2);
        CHECK(topo_mma256_nt1_min_no(p.cores) == p.mma_nt1);
        CHECK(topo_fast_mulr2_min_no(p.cores) == p.fast_mulr2);
        CHECK(topo_gemm_min_tgs(p.cores) == p.gemm_tgs);

        set_metal_autotune_override_for_test(1);
        CHECK(auto_moe_mpp(fake, true) == p.is_apple10);
        CHECK(!auto_moe_mpp(fake, false));
        if (dedup_unset) CHECK(metal_dedup_max_count() == p.dedup_autotune_on);
        if (mulr16_unset) CHECK(metal_mulr16_mode() == (p.is_apple10 ? 1 : 0));

        set_metal_autotune_override_for_test(0);
        CHECK(!auto_moe_mpp(fake, true));
        if (dedup_unset) CHECK(metal_dedup_max_count() == p.dedup_autotune_off);
        if (mulr16_unset) CHECK(metal_mulr16_mode() == 0);
    }

    set_hw_topo_override_for_test(nullptr);
    set_metal_autotune_override_for_test(-1);
    strata::gpu::metal::set_optimize(prev_opt);
    CHECK(hw_topo().gpu_cores == orig.gpu_cores);
    CHECK(hw_topo().host_ram_bytes == orig.host_ram_bytes);
}

void test_gpu_cores_env_parsing() {
    CHECK(parse_test_gpu_cores_env(nullptr) == 0);
    CHECK(parse_test_gpu_cores_env("") == 0);
    CHECK(parse_test_gpu_cores_env("1") == 1);
    CHECK(parse_test_gpu_cores_env("8") == 8);
    CHECK(parse_test_gpu_cores_env("64") == 64);
    CHECK(parse_test_gpu_cores_env("512") == 512);
    CHECK(parse_test_gpu_cores_env("1024") == 512);  // clamped to 512

    for (const char* bad : {"0", "-1", "-64", "+8", " 8", "abc", "64x", "99999999999999999999999999"}) {
        bool threw = false;
        try {
            (void) parse_test_gpu_cores_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_TEST_GPU_CORES") != std::string::npos;
        }
        CHECK(threw);
    }

    // metal_autotune_validate_env() must reject invalid STRATA_METAL_TEST_GPU_CORES and STRATA_METAL_AUTOTUNE
    const char* prev_at = std::getenv("STRATA_METAL_AUTOTUNE");
    const std::string saved_at = prev_at ? prev_at : "";
    const bool had_at = prev_at != nullptr;
    const char* prev_gc = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    const std::string saved_gc = prev_gc ? prev_gc : "";
    const bool had_gc = prev_gc != nullptr;

    setenv("STRATA_METAL_AUTOTUNE", "bogus_val", 1);
    bool threw_at = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_at = std::string(e.what()).find("STRATA_METAL_AUTOTUNE") != std::string::npos;
    }
    CHECK(threw_at);
    unsetenv("STRATA_METAL_AUTOTUNE");

    setenv("STRATA_METAL_TEST_GPU_CORES", "0", 1);
    bool threw_gc = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_gc = std::string(e.what()).find("STRATA_METAL_TEST_GPU_CORES") != std::string::npos;
    }
    CHECK(threw_gc);

    if (had_at) setenv("STRATA_METAL_AUTOTUNE", saved_at.c_str(), 1);
    else unsetenv("STRATA_METAL_AUTOTUNE");
    if (had_gc) setenv("STRATA_METAL_TEST_GPU_CORES", saved_gc.c_str(), 1);
    else unsetenv("STRATA_METAL_TEST_GPU_CORES");
}

void test_topo_default_prompt_batch() {
    auto make_topo = [](bool is_apple10, uint64_t ram_gib) {
        MetalHwTopo t{};
        t.is_apple10 = is_apple10;
        t.host_ram_bytes = ram_gib << 30;
        return t;
    };
    // M1-M4 (non-apple10): always 1024 regardless of RAM
    for (uint64_t gib : {8ULL, 16ULL, 24ULL, 32ULL, 48ULL, 64ULL, 128ULL, 256ULL, 512ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(false, gib)) == 1024);
    }
    // M5 (apple10) < 64 GiB: stay at 1024
    for (uint64_t gib : {0ULL, 16ULL, 24ULL, 32ULL, 48ULL, 63ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(true, gib)) == 1024);
    }
    // M5 (apple10) >= 64 GiB: promote to 4096
    for (uint64_t gib : {64ULL, 96ULL, 128ULL, 256ULL, 512ULL}) {
        CHECK(topo_default_prompt_batch(make_topo(true, gib)) == 4096);
    }
    // Exact boundary: 64 GiB - 1 stays 1024, 64 GiB promotes to 4096
    MetalHwTopo just_under{};
    just_under.is_apple10 = true;
    just_under.host_ram_bytes = (uint64_t(64) << 30) - 1;
    CHECK(topo_default_prompt_batch(just_under) == 1024);
}

void test_serve_warmup_env() {
    CHECK(parse_metal_serve_warmup_env(nullptr) == -1);
    CHECK(parse_metal_serve_warmup_env("") == -1);
    for (const char* t : {"1", "on", "ON", "true", "TRUE", "yes", "YES", "auto", "AUTO"}) {
        CHECK(parse_metal_serve_warmup_env(t) == 1);
    }
    for (const char* f : {"0", "off", "OFF", "false", "FALSE", "no", "NO"}) {
        CHECK(parse_metal_serve_warmup_env(f) == 0);
    }
    for (const char* bad : {"2", "-1", "refresh", "maybe", " 1", "bogus"}) {
        bool threw = false;
        try {
            (void) parse_metal_serve_warmup_env(bad);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("STRATA_METAL_SERVE_WARMUP") != std::string::npos;
        }
        CHECK(threw);
    }

    const char* prev_sw = std::getenv("STRATA_METAL_SERVE_WARMUP");
    const std::string saved_sw = prev_sw ? prev_sw : "";
    const bool had_sw = prev_sw != nullptr;
    const char* prev_at = std::getenv("STRATA_METAL_AUTOTUNE");
    const std::string saved_at = prev_at ? prev_at : "";
    const bool had_at = prev_at != nullptr;
    const char* prev_gc = std::getenv("STRATA_METAL_TEST_GPU_CORES");
    const std::string saved_gc = prev_gc ? prev_gc : "";
    const bool had_gc = prev_gc != nullptr;

    unsetenv("STRATA_METAL_AUTOTUNE");
    unsetenv("STRATA_METAL_TEST_GPU_CORES");

    // Unset follows metal_autotune_enabled()
    unsetenv("STRATA_METAL_SERVE_WARMUP");
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_serve_warmup_enabled());
    set_metal_autotune_override_for_test(1);
    CHECK(metal_serve_warmup_enabled());

    // Empty also follows metal_autotune_enabled()
    setenv("STRATA_METAL_SERVE_WARMUP", "", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(!metal_serve_warmup_enabled());
    set_metal_autotune_override_for_test(1);
    CHECK(metal_serve_warmup_enabled());

    // Explicit env overrides metal_autotune_enabled() in both directions
    setenv("STRATA_METAL_SERVE_WARMUP", "1", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "auto", 1);
    set_metal_autotune_override_for_test(0);
    CHECK(metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "0", 1);
    set_metal_autotune_override_for_test(1);
    CHECK(!metal_serve_warmup_enabled());
    setenv("STRATA_METAL_SERVE_WARMUP", "off", 1);
    set_metal_autotune_override_for_test(1);
    CHECK(!metal_serve_warmup_enabled());

    // Eager startup validation rejects invalid STRATA_METAL_SERVE_WARMUP
    setenv("STRATA_METAL_SERVE_WARMUP", "bogus", 1);
    bool threw_validate = false;
    try {
        metal_autotune_validate_env();
    } catch (const std::runtime_error& e) {
        threw_validate = std::string(e.what()).find("STRATA_METAL_SERVE_WARMUP") != std::string::npos;
    }
    CHECK(threw_validate);
    CHECK(!metal_serve_warmup_enabled());

    set_metal_autotune_override_for_test(-1);
    if (had_sw) setenv("STRATA_METAL_SERVE_WARMUP", saved_sw.c_str(), 1);
    else unsetenv("STRATA_METAL_SERVE_WARMUP");
    if (had_at) setenv("STRATA_METAL_AUTOTUNE", saved_at.c_str(), 1);
    else unsetenv("STRATA_METAL_AUTOTUNE");
    if (had_gc) setenv("STRATA_METAL_TEST_GPU_CORES", saved_gc.c_str(), 1);
    else unsetenv("STRATA_METAL_TEST_GPU_CORES");
}

void test_a10_step_wave_and_widem_verify_gates() {
    using strata::poly::metal_dense_a10_set_override;
    using strata::poly::metal_step_parallel_wave_enabled;
    using strata::poly::metal_step_parallel_wave_set_override;
    using strata::poly::metal_widem_verify_enabled;
    using strata::poly::metal_widem_verify_set_override;

    const MetalHwTopo orig = hw_topo();
    const bool prev_opt = strata::gpu::metal::optimize();

    // Default OFF when env vars are unset.
    metal_step_parallel_wave_set_override(-1);
    metal_widem_verify_set_override(-1);
    metal_dense_a10_set_override(-1);
    if (parse_optional_bool_env("STRATA_METAL_STEP_PARALLEL_WAVE") < 0) {
        CHECK(!step_parallel_wave_flag_on());
        CHECK(!metal_step_parallel_wave_enabled());
    }
    if (parse_optional_bool_env("STRATA_METAL_WIDEM_VERIFY") < 0) {
        CHECK(!widem_verify_flag_on());
        CHECK(!metal_widem_verify_enabled());
    }

    // Strict Apple9 fail-closed: both gates stay false even when overrides and optimize() are ON.
    strata::gpu::metal::set_optimize(true);
    metal_dense_a10_set_override(1);
    metal_step_parallel_wave_set_override(1);
    metal_widem_verify_set_override(1);
    CHECK(step_parallel_wave_flag_on());
    CHECK(widem_verify_flag_on());

    MetalHwTopo fake_a9 = orig;
    fake_a9.is_apple10 = false;
    fake_a9.gpu_gen = 16;
    fake_a9.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a9);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    // Fail-closed on inconsistent gen < 17 or !is_apple10.
    MetalHwTopo fake_bad_gen = orig;
    fake_bad_gen.is_apple10 = true;
    fake_bad_gen.gpu_gen = 16;
    set_hw_topo_override_for_test(&fake_bad_gen);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    MetalHwTopo fake_bad_arch = orig;
    fake_bad_arch.is_apple10 = false;
    fake_bad_arch.gpu_gen = 17;
    set_hw_topo_override_for_test(&fake_bad_arch);
    CHECK(!metal_step_parallel_wave_enabled());
    CHECK(!metal_widem_verify_enabled());

    // Apple10 (is_apple10 && gpu_gen >= 17):
    MetalHwTopo fake_a10 = orig;
    fake_a10.is_apple10 = true;
    fake_a10.gpu_gen = 17;
    fake_a10.from_iokit = false;
    set_hw_topo_override_for_test(&fake_a10);

    // optimize() == false must keep both gates OFF.
    strata::gpu::metal::set_optimize(false);
    CHECK(!metal_widem_verify_enabled());
    CHECK(!metal_step_parallel_wave_enabled());

    // optimize() == true: WIDEM_VERIFY turns ON with override=1, OFF with override=0.
    strata::gpu::metal::set_optimize(true);
    CHECK(metal_widem_verify_enabled());
    metal_widem_verify_set_override(0);
    CHECK(!widem_verify_flag_on());
    CHECK(!metal_widem_verify_enabled());

    // STEP_PARALLEL_WAVE requires metal_dense_a10_enabled() (false when dense_a10 override=0).
    metal_dense_a10_set_override(0);
    metal_step_parallel_wave_set_override(1);
    CHECK(!metal_step_parallel_wave_enabled());
    metal_step_parallel_wave_set_override(0);
    CHECK(!step_parallel_wave_flag_on());
    CHECK(!metal_step_parallel_wave_enabled());

    set_hw_topo_override_for_test(nullptr);
    metal_step_parallel_wave_set_override(-1);
    metal_widem_verify_set_override(-1);
    metal_dense_a10_set_override(-1);
    strata::gpu::metal::set_optimize(prev_opt);
}

}  // namespace

int main() {
    test_live_iokit_probe();
    test_closed_form_equations();
    test_autotune_env_and_precedence();
    test_full_mac_matrix();
    test_gpu_cores_env_parsing();
    test_topo_default_prompt_batch();
    test_serve_warmup_env();
    test_a10_step_wave_and_widem_verify_gates();
    if (g_fail != 0) {
        std::fprintf(stderr, "hw_topo_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("hw_topo_test: OK\n");
    return 0;
}
