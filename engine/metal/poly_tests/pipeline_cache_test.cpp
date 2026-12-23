// metal/poly_tests/pipeline_cache_test.cpp - Unit tests for opt-in MTLBinaryArchive pipeline caching.
#include "pipeline_cache.hpp"
#include "strata/gpu/metal.hpp"
#include "test_utils.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::poly::metal_detail;

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL pipeline_cache_test.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check((x), #x, __LINE__)

static_assert(noexcept(flush_pipeline_archives()), "flush_pipeline_archives() must be noexcept");
static_assert(noexcept(pipeline_archive_enabled()), "pipeline_archive_enabled() must be noexcept");
static_assert(noexcept(pipeline_archive_stats()), "pipeline_archive_stats() must be noexcept");

const char* kTestMslSource = R"(
#include <metal_stdlib>
using namespace metal;
struct ScaleArgs {
    device const float* src;
    device float* dst;
    uint n;
    float scale;
    float bias;
};
kernel void test_scale_add(constant ScaleArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < a.n) {
        a.dst[gid] = a.src[gid] * a.scale + a.bias;
    }
}
kernel void test_negate(constant ScaleArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < a.n) {
        a.dst[gid] = -a.src[gid];
    }
}
)";

const char* kTestMslSourceV2 = R"(
#include <metal_stdlib>
using namespace metal;
struct ScaleArgs {
    device const float* src;
    device float* dst;
    uint n;
    float scale;
    float bias;
};
kernel void test_scale_add(constant ScaleArgs& a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid < a.n) {
        a.dst[gid] = a.src[gid] * a.scale + a.bias + 100.0f;
    }
}
)";

struct ChmodRestoreGuard {
    std::filesystem::path path;
    mode_t mode = 0755;
    ChmodRestoreGuard(std::filesystem::path p, mode_t m = 0755) : path(std::move(p)), mode(m) {}
    ~ChmodRestoreGuard() {
        ::chmod(path.c_str(), mode);
    }
    ChmodRestoreGuard(const ChmodRestoreGuard&) = delete;
    ChmodRestoreGuard& operator=(const ChmodRestoreGuard&) = delete;
};

struct ScaleArgs {
    const void* src;
    void* dst;
    uint32_t n;
    float scale;
    float bias;
};

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::filesystem::path p) : path(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    ~TempDirGuard() {
        set_pipeline_archive_dir_for_test(nullptr);
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

struct DirScan {
    std::vector<std::filesystem::path> archives;
    std::vector<std::filesystem::path> temps;
};

DirScan scan_dir(const std::filesystem::path& dir) {
    DirScan out;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return out;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            out.temps.push_back(ent.path());
        } else if (ent.path().extension() == ".mtlarc") {
            out.archives.push_back(ent.path());
        }
    }
    return out;
}

bool run_scale_add_and_check(g::Stream s, MTL::ComputePipelineState* pipe, const std::vector<float>& input,
                             float scale, float bias) {
    if (!pipe) return false;
    const size_t n = input.size();
    Buffer d_in(input);
    Buffer d_out(n * sizeof(float));
    ScaleArgs args{d_in.ptr, d_out.ptr, static_cast<uint32_t>(n), scale, bias};
    const void* ptrs[2] = {d_in.ptr, d_out.ptr};
    const g::metal::Access modes[2] = {g::metal::Access::R, g::metal::Access::W};
    g::metal::Resources res{};
    res.pointers = ptrs;
    res.count = 2;
    res.complete = true;
    res.modes = modes;
    const uint32_t tg = 64;
    const uint32_t groups = static_cast<uint32_t>((n + tg - 1) / tg);
    ck(g::metal::dispatch(s, pipe, &args, sizeof(args), {groups, 1, 1}, {tg, 1, 1}, 0, res));
    ck(g::stream_synchronize(s));
    const std::vector<float> got = d_out.read<float>(n);
    for (size_t i = 0; i < n; ++i) {
        const float want = input[i] * scale + bias;
        if (!std::isfinite(got[i]) || std::fabs(got[i] - want) > 1e-5f) return false;
    }
    return true;
}

bool run_negate_and_check(g::Stream s, MTL::ComputePipelineState* pipe, const std::vector<float>& input) {
    if (!pipe) return false;
    const size_t n = input.size();
    Buffer d_in(input);
    Buffer d_out(n * sizeof(float));
    ScaleArgs args{d_in.ptr, d_out.ptr, static_cast<uint32_t>(n), 1.0f, 0.0f};
    const void* ptrs[2] = {d_in.ptr, d_out.ptr};
    const g::metal::Access modes[2] = {g::metal::Access::R, g::metal::Access::W};
    g::metal::Resources res{};
    res.pointers = ptrs;
    res.count = 2;
    res.complete = true;
    res.modes = modes;
    const uint32_t tg = 64;
    const uint32_t groups = static_cast<uint32_t>((n + tg - 1) / tg);
    ck(g::metal::dispatch(s, pipe, &args, sizeof(args), {groups, 1, 1}, {tg, 1, 1}, 0, res));
    ck(g::stream_synchronize(s));
    const std::vector<float> got = d_out.read<float>(n);
    for (size_t i = 0; i < n; ++i) {
        const float want = -input[i];
        if (!std::isfinite(got[i]) || std::fabs(got[i] - want) > 1e-5f) return false;
    }
    return true;
}

void test_cache_key_sensitivity() {
    const std::string base = compute_pipeline_archive_key_for_test(
        "poly_test", "kernel void f() {}", false, true, "Apple M5", "applegpu_g17g", "25A354", "25.0.0");
    CHECK(base.size() == 64);
    // Deterministic on identical inputs.
    CHECK(base == compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, true, "Apple M5", "applegpu_g17g", "25A354", "25.0.0"));
    // Changing any single component changes the digest.
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test2", "kernel void f() {}", false, true, "Apple M5", "applegpu_g17g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void g() {}", false, true, "Apple M5", "applegpu_g17g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", true, true, "Apple M5", "applegpu_g17g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, false, "Apple M5", "applegpu_g17g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, true, "Apple M4", "applegpu_g17g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, true, "Apple M5", "applegpu_g16g", "25A354", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, true, "Apple M5", "applegpu_g17g", "25B100", "25.0.0"));
    CHECK(base != compute_pipeline_archive_key_for_test(
                      "poly_test", "kernel void f() {}", false, true, "Apple M5", "applegpu_g17g", "25A354", "25.1.0"));
    // Length-prefixing prevents field-boundary collisions ("ab"+"c" != "a"+"bc").
    const std::string k1 = compute_pipeline_archive_key_for_test(
        "ab", "c", false, true, "dev", "arch", "ver", "rel");
    const std::string k2 = compute_pipeline_archive_key_for_test(
        "a", "bc", false, true, "dev", "arch", "ver", "rel");
    CHECK(k1 != k2);
}

void test_default_off_behavior(g::Stream s, const std::vector<float>& input) {
    const char* env = std::getenv("STRATA_METAL_ARCHIVE_DIR");
    if (!env || env[0] == '\0') {
        CHECK(!pipeline_archive_enabled());
    }
    set_pipeline_archive_dir_for_test("");
    CHECK(!pipeline_archive_enabled());

    std::string err;
    auto* pipe = pipeline("poly_archive_unit_off", kTestMslSource, "test_scale_add", err, false);
    CHECK(pipe != nullptr);
    CHECK(run_scale_add_and_check(s, pipe, input, 2.0f, 3.0f));
    flush_pipeline_archives();

    const PipelineArchiveStats st = pipeline_archive_stats();
    CHECK(st.hits == 0);
    CHECK(st.misses == 0);
    CHECK(st.archives_loaded == 0);
    CHECK(st.archives_saved == 0);
    CHECK(st.corrupt_recovered == 0);
    CHECK(st.save_errors == 0);
}

void test_cold_warm_corrupt_unwritable_and_icb(g::Stream s, const std::vector<float>& input) {
    if (g::metal::prof_level() > 0) {
        std::printf("pipeline_cache_test: STRATA_METAL_PROF > 0 active; skipping archive-active tests\n");
        return;
    }

    const std::filesystem::path root =
        std::filesystem::temp_directory_path() /
        ("polystrata_mtl_binarc_test_" + std::to_string(static_cast<unsigned long long>(::getpid())));
    TempDirGuard guard(root);
    const std::filesystem::path cache_dir = root / "nested" / "archives";

    // 3. Cold boot -> compile + dispatch -> flush -> verify .mtlarc on disk (zero .tmp.* left).
    set_pipeline_archive_dir_for_test(cache_dir.c_str());
    CHECK(pipeline_archive_enabled());

    std::string err;
    auto* p_cold_scale = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
    CHECK(p_cold_scale != nullptr);
    auto* p_cold_neg = pipeline("poly_archive/unit:test", kTestMslSource, "test_negate", err, false);
    CHECK(p_cold_neg != nullptr);
    CHECK(run_scale_add_and_check(s, p_cold_scale, input, 2.5f, -1.25f));
    CHECK(run_negate_and_check(s, p_cold_neg, input));

    const PipelineArchiveStats cold_before_flush = pipeline_archive_stats();
    CHECK(cold_before_flush.hits == 0);
    CHECK(cold_before_flush.misses == 2);
    CHECK(cold_before_flush.archives_loaded == 0);
    CHECK(cold_before_flush.archives_saved == 0);

    flush_pipeline_archives();
    const PipelineArchiveStats cold_after_flush = pipeline_archive_stats();
    CHECK(cold_after_flush.archives_saved == 1);
    CHECK(cold_after_flush.save_errors == 0);

    const DirScan scan_cold = scan_dir(cache_dir);
    CHECK(scan_cold.archives.size() == 1);
    CHECK(scan_cold.temps.empty());
    std::filesystem::path arc_file;
    if (!scan_cold.archives.empty()) {
        arc_file = scan_cold.archives[0];
        std::error_code ec;
        CHECK(std::filesystem::file_size(arc_file, ec) > 0 && !ec);
        const std::string fname = arc_file.filename().string();
        // Sanitized source_name ("poly_archive_unit_test") + _fm0_ + _icb{0|1}_
        CHECK(fname.rfind("poly_archive_unit_test_fm0_icb", 0) == 0);
    }

    // Simulate warm boot in same process via test reset.
    set_pipeline_archive_dir_for_test(cache_dir.c_str());
    CHECK(pipeline_archive_enabled());

    auto* p_warm_scale = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
    CHECK(p_warm_scale != nullptr);
    auto* p_warm_neg = pipeline("poly_archive/unit:test", kTestMslSource, "test_negate", err, false);
    CHECK(p_warm_neg != nullptr);
    CHECK(run_scale_add_and_check(s, p_warm_scale, input, 2.5f, -1.25f));
    CHECK(run_negate_and_check(s, p_warm_neg, input));

    const PipelineArchiveStats warm_st = pipeline_archive_stats();
    CHECK(warm_st.archives_loaded == 1);
    CHECK(warm_st.hits == 2);
    CHECK(warm_st.misses == 0);
    CHECK(warm_st.corrupt_recovered == 0);
    flush_pipeline_archives();
    CHECK(pipeline_archive_stats().archives_saved == 0);

    // 4. Corrupt archive recovery (garbage bytes AND 0-byte truncation).
    if (!arc_file.empty()) {
        // Release open archive before overwriting on disk.
        set_pipeline_archive_dir_for_test("");
        {
            std::ofstream ofs(arc_file, std::ios::binary | std::ios::trunc);
            const char garbage[] = "CORRUPT_NOT_A_METAL_BINARY_ARCHIVE_PAYLOAD_0123456789";
            ofs.write(garbage, sizeof(garbage) - 1);
        }
        set_pipeline_archive_dir_for_test(cache_dir.c_str());
        auto* p_rec = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
        CHECK(p_rec != nullptr);
        CHECK(run_scale_add_and_check(s, p_rec, input, 3.0f, 0.5f));
        const PipelineArchiveStats rec_st = pipeline_archive_stats();
        CHECK(rec_st.corrupt_recovered >= 1);
        CHECK(rec_st.misses >= 1);
        CHECK(rec_st.hits == 0);

        flush_pipeline_archives();
        CHECK(pipeline_archive_stats().archives_saved == 1);
        CHECK(pipeline_archive_stats().save_errors == 0);
        CHECK(scan_dir(cache_dir).temps.empty());

        // Verify re-flushed archive loads cleanly on next reboot.
        set_pipeline_archive_dir_for_test(cache_dir.c_str());
        auto* p_rebuilt = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
        CHECK(p_rebuilt != nullptr);
        CHECK(run_scale_add_and_check(s, p_rebuilt, input, 3.0f, 0.5f));
        const PipelineArchiveStats rebuilt_st = pipeline_archive_stats();
        CHECK(rebuilt_st.corrupt_recovered == 0);
        CHECK(rebuilt_st.archives_loaded == 1);
        CHECK(rebuilt_st.hits == 1);
        CHECK(rebuilt_st.misses == 0);

        // Also verify 0-byte truncated file recovers cleanly.
        set_pipeline_archive_dir_for_test("");
        {
            std::ofstream ofs(arc_file, std::ios::binary | std::ios::trunc);
        }
        set_pipeline_archive_dir_for_test(cache_dir.c_str());
        auto* p_zero = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
        CHECK(p_zero != nullptr);
        auto* p_zero_neg = pipeline("poly_archive/unit:test", kTestMslSource, "test_negate", err, false);
        CHECK(p_zero_neg != nullptr);
        CHECK(pipeline_archive_stats().corrupt_recovered >= 1);
        flush_pipeline_archives();
        CHECK(pipeline_archive_stats().archives_saved == 1);
    }

    // 5. Unwritable directory fallback (regular file used as archive dir).
    {
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        const std::filesystem::path blocker = root / "regular_file_not_a_dir";
        {
            std::ofstream ofs(blocker, std::ios::binary | std::ios::trunc);
            ofs << "blocker";
        }
        set_pipeline_archive_dir_for_test(blocker.c_str());
        CHECK(pipeline_archive_enabled());

        auto* p_unw = pipeline("poly_archive_unwritable", kTestMslSource, "test_scale_add", err, false);
        CHECK(p_unw != nullptr);
        CHECK(run_scale_add_and_check(s, p_unw, input, -0.5f, 4.0f));
        flush_pipeline_archives();
        const PipelineArchiveStats unw_st = pipeline_archive_stats();
        CHECK(unw_st.save_errors >= 1);
        CHECK(unw_st.archives_saved == 0);
    }

    // 6. ICB + Metal Graph capture & replay using warm-archived pipelines (>= 4 dispatches to trigger ICB).
    {
        set_pipeline_archive_dir_for_test(cache_dir.c_str());
        auto* p_scale = pipeline("poly_archive/unit:test", kTestMslSource, "test_scale_add", err, false);
        auto* p_neg = pipeline("poly_archive/unit:test", kTestMslSource, "test_negate", err, false);
        CHECK(p_scale != nullptr);
        CHECK(p_neg != nullptr);
        const PipelineArchiveStats icb_st = pipeline_archive_stats();
        CHECK(icb_st.hits >= 2);
        CHECK(icb_st.misses == 0);

        const size_t n = input.size();
        Buffer b0(input);
        Buffer b1(n * sizeof(float));
        Buffer b2(n * sizeof(float));
        Buffer b3(n * sizeof(float));
        Buffer b4(n * sizeof(float));

        const uint32_t tg = 64;
        const uint32_t groups = static_cast<uint32_t>((n + tg - 1) / tg);
        const g::metal::Access rw_modes[2] = {g::metal::Access::R, g::metal::Access::W};

        auto encode_step = [&](MTL::ComputePipelineState* pipe, Buffer& src_b, Buffer& dst_b, float sc, float bi) {
            ScaleArgs a{src_b.ptr, dst_b.ptr, static_cast<uint32_t>(n), sc, bi};
            const void* ptrs[2] = {src_b.ptr, dst_b.ptr};
            g::metal::Resources res{};
            res.pointers = ptrs;
            res.count = 2;
            res.complete = true;
            res.modes = rw_modes;
            ck(g::metal::dispatch(s, pipe, &a, sizeof(a), {groups, 1, 1}, {tg, 1, 1}, 0, res));
        };

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        // 4 chained dispatches trigger build_icb_segment() in runtime.cpp when STRATA_METAL_ICB != 0:
        // y1 = 2*x + 1, y2 = -y1, y3 = 0.5*y2 + 3, y4 = -y3 = x - 2.5
        encode_step(p_scale, b0, b1, 2.0f, 1.0f);
        encode_step(p_neg, b1, b2, 1.0f, 0.0f);
        encode_step(p_scale, b2, b3, 0.5f, 3.0f);
        encode_step(p_neg, b3, b4, 1.0f, 0.0f);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        // Replay #1
        ck(g::graph_launch(exec, s));
        ck(g::stream_synchronize(s));
        {
            const std::vector<float> got = b4.read<float>(n);
            for (size_t i = 0; i < n; ++i) {
                const float want = input[i] - 2.5f;
                CHECK(std::isfinite(got[i]) && std::fabs(got[i] - want) <= 1e-4f);
            }
        }

        // Replay #2 with mutated input buffer
        std::vector<float> input2(n);
        for (size_t i = 0; i < n; ++i) input2[i] = input[i] * -3.0f + 1.5f;
        b0.put(input2.data(), n * sizeof(float));
        ck(g::graph_launch(exec, s));
        ck(g::stream_synchronize(s));
        {
            const std::vector<float> got = b4.read<float>(n);
            for (size_t i = 0; i < n; ++i) {
                const float want = input2[i] - 2.5f;
                CHECK(std::isfinite(got[i]) && std::fabs(got[i] - want) <= 1e-4f);
            }
        }

        ck(g::graph_exec_destroy(exec));
    }

    // 7. Incremental append to a loaded archive: {fn1} hit -> {fn2} miss -> flush -> reload -> both hit.
    {
        const std::filesystem::path inc_dir = root / "incremental";
        set_pipeline_archive_dir_for_test(inc_dir.c_str());
        auto* p1 = pipeline("poly_archive_inc", kTestMslSource, "test_scale_add", err, false);
        CHECK(p1 != nullptr);
        CHECK(run_scale_add_and_check(s, p1, input, 1.5f, 2.0f));
        CHECK(pipeline_archive_stats().hits == 0);
        CHECK(pipeline_archive_stats().misses == 1);
        flush_pipeline_archives();
        CHECK(pipeline_archive_stats().archives_saved == 1);
        CHECK(scan_dir(inc_dir).archives.size() == 1);
        CHECK(scan_dir(inc_dir).temps.empty());

        // Reload with {test_scale_add}, then request {test_negate} (miss -> appended to archive).
        set_pipeline_archive_dir_for_test(inc_dir.c_str());
        auto* p1_hit = pipeline("poly_archive_inc", kTestMslSource, "test_scale_add", err, false);
        CHECK(p1_hit != nullptr);
        CHECK(pipeline_archive_stats().archives_loaded == 1);
        CHECK(pipeline_archive_stats().hits == 1);
        CHECK(pipeline_archive_stats().misses == 0);
        auto* p2_miss = pipeline("poly_archive_inc", kTestMslSource, "test_negate", err, false);
        CHECK(p2_miss != nullptr);
        CHECK(run_scale_add_and_check(s, p1_hit, input, 1.5f, 2.0f));
        CHECK(run_negate_and_check(s, p2_miss, input));
        CHECK(pipeline_archive_stats().hits == 1);
        CHECK(pipeline_archive_stats().misses == 1);
        flush_pipeline_archives();
        CHECK(pipeline_archive_stats().archives_saved == 1);
        CHECK(pipeline_archive_stats().save_errors == 0);
        CHECK(scan_dir(inc_dir).archives.size() == 1);
        CHECK(scan_dir(inc_dir).temps.empty());

        // Reload again: both functions must now hit with zero misses.
        set_pipeline_archive_dir_for_test(inc_dir.c_str());
        auto* p1_warm = pipeline("poly_archive_inc", kTestMslSource, "test_scale_add", err, false);
        auto* p2_warm = pipeline("poly_archive_inc", kTestMslSource, "test_negate", err, false);
        CHECK(p1_warm != nullptr);
        CHECK(p2_warm != nullptr);
        CHECK(run_scale_add_and_check(s, p1_warm, input, 1.5f, 2.0f));
        CHECK(run_negate_and_check(s, p2_warm, input));
        const PipelineArchiveStats inc_warm = pipeline_archive_stats();
        CHECK(inc_warm.archives_loaded == 1);
        CHECK(inc_warm.hits == 2);
        CHECK(inc_warm.misses == 0);
        CHECK(inc_warm.corrupt_recovered == 0);
    }

    // 8. E2E MSL source edit invalidation under the same source_name in the same cache_dir.
    {
        const std::filesystem::path edit_dir = root / "source_edit";
        set_pipeline_archive_dir_for_test(edit_dir.c_str());
        auto* p_v1 = pipeline("poly_archive_edit", kTestMslSource, "test_scale_add", err, false);
        CHECK(p_v1 != nullptr);
        CHECK(run_scale_add_and_check(s, p_v1, input, 2.0f, 1.0f));
        flush_pipeline_archives();
        CHECK(scan_dir(edit_dir).archives.size() == 1);
        CHECK(scan_dir(edit_dir).temps.empty());

        // Reboot with edited MSL source under identical source_name and cache_dir.
        set_pipeline_archive_dir_for_test(edit_dir.c_str());
        auto* p_v2 = pipeline("poly_archive_edit", kTestMslSourceV2, "test_scale_add", err, false);
        CHECK(p_v2 != nullptr);
        // kTestMslSourceV2 adds +100.0f on top of scale*x + bias, so bias=1.0f produces scale*x + 101.0f.
        {
            const size_t n = input.size();
            Buffer d_in(input);
            Buffer d_out(n * sizeof(float));
            ScaleArgs args{d_in.ptr, d_out.ptr, static_cast<uint32_t>(n), 2.0f, 1.0f};
            const void* ptrs[2] = {d_in.ptr, d_out.ptr};
            const g::metal::Access modes[2] = {g::metal::Access::R, g::metal::Access::W};
            g::metal::Resources res{};
            res.pointers = ptrs;
            res.count = 2;
            res.complete = true;
            res.modes = modes;
            const uint32_t tg = 64;
            const uint32_t groups = static_cast<uint32_t>((n + tg - 1) / tg);
            ck(g::metal::dispatch(s, p_v2, &args, sizeof(args), {groups, 1, 1}, {tg, 1, 1}, 0, res));
            ck(g::stream_synchronize(s));
            const std::vector<float> got = d_out.read<float>(n);
            for (size_t i = 0; i < n; ++i) {
                const float want = input[i] * 2.0f + 101.0f;
                CHECK(std::isfinite(got[i]) && std::fabs(got[i] - want) <= 1e-4f);
            }
        }
        const PipelineArchiveStats v2_cold = pipeline_archive_stats();
        CHECK(v2_cold.archives_loaded == 0);
        CHECK(v2_cold.hits == 0);
        CHECK(v2_cold.misses == 1);
        flush_pipeline_archives();
        CHECK(pipeline_archive_stats().archives_saved == 1);
        CHECK(scan_dir(edit_dir).archives.size() == 2);
        CHECK(scan_dir(edit_dir).temps.empty());

        // Warm boot of V2 hits its own distinct archive and preserves V2 output.
        set_pipeline_archive_dir_for_test(edit_dir.c_str());
        auto* p_v2_warm = pipeline("poly_archive_edit", kTestMslSourceV2, "test_scale_add", err, false);
        CHECK(p_v2_warm != nullptr);
        CHECK(pipeline_archive_stats().archives_loaded == 1);
        CHECK(pipeline_archive_stats().hits == 1);
        CHECK(pipeline_archive_stats().misses == 0);
    }

    // 9. Existing read-only directory (chmod 0555, restored to 0755 via RAII before cleanup).
    {
        std::error_code ec;
        const std::filesystem::path ro_dir = root / "readonly_dir";
        std::filesystem::create_directories(ro_dir, ec);
        CHECK(!ec);
        ChmodRestoreGuard restore_ro(ro_dir, 0755);
        CHECK(::chmod(ro_dir.c_str(), 0555) == 0);

        set_pipeline_archive_dir_for_test(ro_dir.c_str());
        CHECK(pipeline_archive_enabled());

        auto* p_ro1 = pipeline("poly_archive_ro1", kTestMslSource, "test_scale_add", err, false);
        auto* p_ro2 = pipeline("poly_archive_ro2", kTestMslSource, "test_negate", err, false);
        CHECK(p_ro1 != nullptr);
        CHECK(p_ro2 != nullptr);
        CHECK(run_scale_add_and_check(s, p_ro1, input, 0.25f, 7.0f));
        CHECK(run_negate_and_check(s, p_ro2, input));

        flush_pipeline_archives();
        if (::geteuid() != 0) {
            const PipelineArchiveStats ro_st = pipeline_archive_stats();
            CHECK(ro_st.save_errors == 1);
            CHECK(ro_st.archives_saved == 0);
            const DirScan ro_scan = scan_dir(ro_dir);
            CHECK(ro_scan.archives.empty());
            CHECK(ro_scan.temps.empty());
        }
    }

    set_pipeline_archive_dir_for_test(nullptr);
}

}  // namespace

int main() {
    test_cache_key_sensitivity();

    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    const std::vector<float> input = values(256, 2.0f);

    test_default_off_behavior(s, input);
    test_cold_warm_corrupt_unwritable_and_icb(s, input);

    ck(g::stream_destroy(s));

    if (g_fail == 0) {
        std::puts("poly_pipeline_cache_test: ALL PASS");
        return 0;
    }
    std::fprintf(stderr, "poly_pipeline_cache_test: %d FAILED\n", g_fail);
    return 1;
}
