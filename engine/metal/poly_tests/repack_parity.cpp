// engine/metal/poly_tests/repack_parity.cpp
// Comprehensive parity, 0-extra-VRAM proof, fast-math safety, mutual-exclusion, and hard-abort guard tests
// for load-time Planar Q8_0 repack (STRATA_METAL_PLANAR_Q8) and selective MTL::MathModeFast (STRATA_METAL_FAST_MATH).

#include "test_utils.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern char** environ;

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& wf, int ni, int no) {
    ggml_quantize_init(GGML_TYPE_Q8_0);
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

int test_repack_bit_exact(g::Stream stream) {
    int bad = 0;
    const struct Shape { int ni; int no; } shapes[] = {
        {256, 64},
        {512, 257},
        {2048, 512},
        {4096, 128},
    };
    for (const auto& s : shapes) {
        auto wf = values(static_cast<size_t>(s.ni) * static_cast<size_t>(s.no), 0.7f);
        auto gguf = quantize_q8_0(wf, s.ni, s.no);
        const size_t bytes = gguf.size();

        std::vector<uint8_t> cpu_planar(bytes);
        p::repack_q8_0_to_planar_cpu(gguf.data(), cpu_planar.data(), s.ni, s.no);

        Buffer dev_in(bytes), dev_out(bytes), dev_inplace(bytes);
        dev_in.put(gguf.data(), bytes);
        dev_inplace.put(gguf.data(), bytes);

        p::repack_q8_0_to_planar_gpu(dev_in.ptr, dev_out.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));
        auto gpu_planar = dev_out.read<uint8_t>(bytes);

        p::repack_q8_0_to_planar_inplace(dev_inplace.ptr, s.ni, s.no, stream);
        auto inplace_planar = dev_inplace.read<uint8_t>(bytes);

        const bool eq_gpu = (std::memcmp(cpu_planar.data(), gpu_planar.data(), bytes) == 0);
        const bool eq_inp = (std::memcmp(cpu_planar.data(), inplace_planar.data(), bytes) == 0);
        if (!eq_gpu || !eq_inp) {
            std::printf("FAIL repack_bit_exact (%dx%d): gpu=%d inplace=%d\n", s.ni, s.no, int(eq_gpu), int(eq_inp));
            ++bad;
        } else {
            std::printf("PASS repack_bit_exact (%dx%d): CPU == GPU == inplace (%zu bytes)\n", s.ni, s.no, bytes);
        }
    }
    return bad;
}

int test_zero_extra_vram(g::Stream stream) {
    // 2048 x 15360 Q8_0 = 33.42 MB: verify in-place streaming repack allocates 0 extra device bytes
    // and produces 0 peak allocator spike (<= 1 MiB threshold).
    const int ni = 2048;
    const int no = 15360;
    const size_t bytes = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), ni, no);
    Buffer buf(bytes);
    ck(g::memset_async(buf.ptr, 0x11, bytes, stream));
    ck(g::stream_synchronize(stream));

    size_t free_before = 0, total_before = 0;
    ck(g::mem_get_info(&free_before, &total_before));
    const size_t live_before = g::metal::current_allocated_bytes();
    g::metal::reset_peak_allocated_bytes();

    p::repack_q8_0_to_planar_inplace(buf.ptr, ni, no, stream);

    size_t free_after = 0, total_after = 0;
    ck(g::mem_get_info(&free_after, &total_after));
    const size_t live_after = g::metal::current_allocated_bytes();
    const size_t peak_after = g::metal::peak_allocated_bytes();
    const int64_t free_delta = std::llabs(static_cast<int64_t>(free_after) - static_cast<int64_t>(free_before));
    const size_t peak_delta = (peak_after > live_before) ? (peak_after - live_before) : 0;

    const bool ok = (live_after == live_before) &&
                    (peak_delta <= (1ULL << 20)) &&
                    (free_delta <= (1LL << 20));
    std::printf("%s zero_extra_vram (%.2f MiB Q8_0): live_delta=%lld B, peak_delta=%zu B, free_delta=%lld B\n",
                ok ? "PASS" : "FAIL",
                double(bytes) / (1024.0 * 1024.0),
                static_cast<long long>(static_cast<int64_t>(live_after) - static_cast<int64_t>(live_before)),
                peak_delta, static_cast<long long>(free_delta));
    return ok ? 0 : 1;
}

int test_planar_mmvq_and_many_parity(g::Stream stream) {
    int bad = 0;
    g::metal::set_optimize(true);

    // Covers all 8 Qwen4 dense shapes (scaled down only where identical math holds, plus exact Qwen4 shapes)
    // and non-multiple-of-4 edge shape (512 x 257).
    const struct Shape { const char* name; int ni; int no; } shapes[] = {
        {"wqkv_gate",   2048, 12288},
        {"wq",          2048,  8192},
        {"ssm_out_wo",  4096,  2048},
        {"sh_down",      512,  2048},
        {"wk_wv_shgu",  2048,  1024},
        {"beta_alpha",  2048,    64},
        {"hc_down_inj", 8192,   260},
        // Output counts around the 10-core planar NR4 threshold (640).
        {"below_nr4",    512,   639},
        {"at_nr4",       512,   640},
        {"above_nr4",    512,   641},
        {"odd_no",       512,   257},
    };
    const int row_counts[] = {1, 2, 3, 4, 5, 8};

    for (const auto& s : shapes) {
        auto wf = values(static_cast<size_t>(s.ni) * static_cast<size_t>(s.no), 0.35f);
        auto gguf = quantize_q8_0(wf, s.ni, s.no);
        const size_t wb = gguf.size();
        Buffer dw_ref(wb), dw_planar(wb);
        dw_ref.put(gguf.data(), wb);
        dw_planar.put(gguf.data(), wb);
        p::repack_q8_0_to_planar_inplace(dw_planar.ptr, s.ni, s.no, stream);
        p::metal_planar_q8_register(dw_planar.ptr, wb, s.ni, s.no);

        auto x_max = values(static_cast<size_t>(8) * static_cast<size_t>(s.ni), 0.75f);
        Buffer dx(x_max);
        Buffer qx(k::native_q8_1_bytes(s.ni, 8));
        k::native_quantize_q8_1(dx.as(), qx.ptr, s.ni, 8, stream);
        Buffer y_ref(static_cast<size_t>(8) * static_cast<size_t>(s.no) * sizeof(float));
        Buffer y_pl(static_cast<size_t>(8) * static_cast<size_t>(s.no) * sizeof(float));

        for (int rows : row_counts) {
            k::native_mmvq(int(GGML_TYPE_Q8_0), dw_ref.ptr, qx.ptr, y_ref.as(), s.ni, s.no, rows, stream);
            // Public entry point must automatically detect registered planar pointer and dispatch planar kernel!
            k::native_mmvq(int(GGML_TYPE_Q8_0), dw_planar.ptr, qx.ptr, y_pl.as(), s.ni, s.no, rows, stream);
            ck(g::stream_synchronize(stream));
            const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(s.no);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "planar_mmvq %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
            bad += compare(y_pl.read(n), y_ref.read(n), lbl, 1e-4f);
        }

        // Also test fast_math=true directly on planar_q8_mmvq against fast_math=false GGUF reference.
        if (s.ni <= 4096) {
            for (int rows : {1, 4, 8}) {
                k::native_mmvq(int(GGML_TYPE_Q8_0), dw_ref.ptr, qx.ptr, y_ref.as(), s.ni, s.no, rows, stream);
                p::planar_q8_mmvq(dw_planar.ptr, qx.ptr, y_pl.as(), s.ni, s.no, rows, stream, /*fast_math=*/true);
                ck(g::stream_synchronize(stream));
                const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(s.no);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "planar_mmvq_fastmath %s (%dx%d r=%d)", s.name, s.ni, s.no, rows);
                bad += compare(y_pl.read(n), y_ref.read(n), lbl, 2e-4f);
            }
        }

        p::metal_planar_q8_unregister(dw_planar.ptr);
    }

    // Multi-matrix native_mmvq_many_rows (2-way Q/K & 3-way Q/K/V, including mixed sizes).
    {
        const int ni = 2048;
        const int nos[3] = {2048, 512, 512};
        std::vector<uint8_t> g0 = quantize_q8_0(values(size_t(ni) * size_t(nos[0]), 0.4f), ni, nos[0]);
        std::vector<uint8_t> g1 = quantize_q8_0(values(size_t(ni) * size_t(nos[1]), 0.5f), ni, nos[1]);
        std::vector<uint8_t> g2 = quantize_q8_0(values(size_t(ni) * size_t(nos[2]), 0.6f), ni, nos[2]);
        Buffer r0(g0.size()), r1(g1.size()), r2(g2.size());
        Buffer p0(g0.size()), p1(g1.size()), p2(g2.size());
        r0.put(g0.data(), g0.size()); r1.put(g1.data(), g1.size()); r2.put(g2.data(), g2.size());
        p0.put(g0.data(), g0.size()); p1.put(g1.data(), g1.size()); p2.put(g2.data(), g2.size());
        p::repack_q8_0_to_planar_inplace(p0.ptr, ni, nos[0], stream);
        p::repack_q8_0_to_planar_inplace(p1.ptr, ni, nos[1], stream);
        p::repack_q8_0_to_planar_inplace(p2.ptr, ni, nos[2], stream);
        p::metal_planar_q8_register(p0.ptr, g0.size(), ni, nos[0]);
        p::metal_planar_q8_register(p1.ptr, g1.size(), ni, nos[1]);
        p::metal_planar_q8_register(p2.ptr, g2.size(), ni, nos[2]);

        auto x = values(size_t(8) * size_t(ni), 0.7f);
        Buffer dx(x), qx(k::native_q8_1_bytes(ni, 8));
        k::native_quantize_q8_1(dx.as(), qx.ptr, ni, 8, stream);
        Buffer yr0(8 * nos[0] * 4), yr1(8 * nos[1] * 4), yr2(8 * nos[2] * 4);
        Buffer yp0(8 * nos[0] * 4), yp1(8 * nos[1] * 4), yp2(8 * nos[2] * 4);

        for (int rows : {1, 2, 4, 8}) {
            k::NativeMmvqMany m_ref{}, m_pl{};
            m_ref.count = 3;
            m_ref.w[0] = r0.ptr; m_ref.w[1] = r1.ptr; m_ref.w[2] = r2.ptr;
            m_ref.x_q8_1[0] = qx.ptr; m_ref.x_q8_1[1] = qx.ptr; m_ref.x_q8_1[2] = qx.ptr;
            m_ref.y[0] = yr0.as(); m_ref.y[1] = yr1.as(); m_ref.y[2] = yr2.as();
            m_ref.n_out[0] = nos[0]; m_ref.n_out[1] = nos[1]; m_ref.n_out[2] = nos[2];

            m_pl = m_ref;
            m_pl.w[0] = p0.ptr; m_pl.w[1] = p1.ptr; m_pl.w[2] = p2.ptr;
            m_pl.y[0] = yp0.as(); m_pl.y[1] = yp1.as(); m_pl.y[2] = yp2.as();

            k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_ref, ni, rows, stream);
            k::native_mmvq_many_rows(int(GGML_TYPE_Q8_0), m_pl, ni, rows, stream);
            ck(g::stream_synchronize(stream));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "planar_mmvq_many_3way out0 (r=%d)", rows);
            bad += compare(yp0.read(size_t(rows) * nos[0]), yr0.read(size_t(rows) * nos[0]), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "planar_mmvq_many_3way out1 (r=%d)", rows);
            bad += compare(yp1.read(size_t(rows) * nos[1]), yr1.read(size_t(rows) * nos[1]), lbl, 1e-4f);
            std::snprintf(lbl, sizeof(lbl), "planar_mmvq_many_3way out2 (r=%d)", rows);
            bad += compare(yp2.read(size_t(rows) * nos[2]), yr2.read(size_t(rows) * nos[2]), lbl, 1e-4f);
        }

        p::metal_planar_q8_unregister(p0.ptr);
        p::metal_planar_q8_unregister(p1.ptr);
        p::metal_planar_q8_unregister(p2.ptr);
    }

    return bad;
}

int test_planar_prefill_mmq_parity(g::Stream stream) {
    int bad = 0;
    const int ni = 1024;
    const int no = 512;
    auto wf = values(size_t(ni) * size_t(no), 0.3f);
    auto gguf = quantize_q8_0(wf, ni, no);
    const size_t wb = gguf.size();

    Buffer dw_ref(wb), dw_pl(wb);
    dw_ref.put(gguf.data(), wb);
    dw_pl.put(gguf.data(), wb);
    p::repack_q8_0_to_planar_inplace(dw_pl.ptr, ni, no, stream);
    p::metal_planar_q8_register(dw_pl.ptr, wb, ni, no);

    // Test both mm_gemm path (allow_mm_rows=true) and Q8_1 fallback path (allow_mm_rows=false).
    for (bool allow_mm : {true, false}) {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(allow_mm);
        for (int total : {16, 64, 128}) {
            auto x = values(size_t(total) * size_t(ni), 0.6f);
            Buffer dx(x);
            Buffer qx(p::Mmq::q8_bytes(total, ni));
            Buffer y_ref(size_t(total) * size_t(no) * sizeof(float));
            Buffer y_pl(size_t(total) * size_t(no) * sizeof(float));

            p::Mmq mmq;
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, int(GGML_TYPE_Q8_0), ni, ni, total, stream);
            mmq.mul(dw_ref.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_ref.as(), no, stream);
            mmq.mul(dw_pl.ptr, int(GGML_TYPE_Q8_0), no, ni, wb, 1, qx.ptr, nullptr, nullptr, total, total, y_pl.as(), no, stream);
            ck(g::stream_synchronize(stream));

            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "planar_Mmq_mul (total=%d, mm=%d)", total, int(allow_mm));
            bad += compare(y_pl.read(size_t(total) * no), y_ref.read(size_t(total) * no), lbl, 1e-3f);
        }
    }
    p::metal_detail::allow_mm_rows(true);
    p::metal_planar_q8_unregister(dw_pl.ptr);
    return bad;
}

int test_mutual_exclusion() {
    int bad = 0;
    // With STRATA_METAL_PLANAR_Q8 unset or 0, allowed() must be false.
    // Even if enabled, metal_optimize=false or has_dense_requant=true must force false.
    const bool en = p::metal_planar_q8_enabled();
    if (p::metal_planar_q8_allowed(/*metal_optimize=*/false, /*has_dense_requant=*/false, /*warn=*/false)) {
        std::printf("FAIL mutual_exclusion: allowed when metal_optimize=false\n");
        ++bad;
    }
    if (p::metal_planar_q8_allowed(/*metal_optimize=*/true, /*has_dense_requant=*/true, /*warn=*/false)) {
        std::printf("FAIL mutual_exclusion: allowed when has_dense_requant=true\n");
        ++bad;
    }
    const bool mpp = (std::getenv("STRATA_METAL_MPP_VERIFY") && std::strcmp(std::getenv("STRATA_METAL_MPP_VERIFY"), "1") == 0) ||
                     (std::getenv("STRATA_METAL_MOE_MPP") && std::strcmp(std::getenv("STRATA_METAL_MOE_MPP"), "1") == 0);
    const bool got = p::metal_planar_q8_allowed(/*metal_optimize=*/true, /*has_dense_requant=*/false, /*warn=*/false);
    const bool want = en && !mpp;
    if (got != want) {
        std::printf("FAIL mutual_exclusion: got=%d want=%d (en=%d mpp=%d)\n", int(got), int(want), int(en), int(mpp));
        ++bad;
    } else {
        std::printf("PASS mutual_exclusion (en=%d mpp=%d -> allowed=%d)\n", int(en), int(mpp), int(got));
    }
    return bad;
}

int spawn_expect_sigabrt(const char* exe, const char* flag) {
    char* argv_child[] = {const_cast<char*>(exe), const_cast<char*>(flag), nullptr};
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, exe, nullptr, nullptr, argv_child, environ);
    if (rc != 0) {
        std::printf("FAIL posix_spawn(%s): rc=%d\n", flag, rc);
        return 1;
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        std::printf("FAIL waitpid(%s)\n", flag);
        return 1;
    }
    const bool aborted = WIFSIGNALED(status) && (WTERMSIG(status) == SIGABRT);
    std::printf("%s hard_abort_guard (%s): signaled=%d sig=%d\n",
                aborted ? "PASS" : "FAIL", flag,
                WIFSIGNALED(status) ? 1 : 0,
                WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    return aborted ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    // Subprocess entry modes for testing unbypassable hard-abort guards cleanly (fresh process, no post-fork Metal).
    if (argc > 1 && std::strcmp(argv[1], "--test-abort-slots") == 0) {
        const size_t wb = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), 256, 64);
        const void* fake_ptr = reinterpret_cast<const void*>(uintptr_t(0x10000000ULL));
        p::metal_planar_q8_register(fake_ptr, wb, 256, 64);
        k::MmvqSlots slots{};
        slots.w[0] = fake_ptr;
        slots.x[0] = reinterpret_cast<const void*>(uintptr_t(0x20000000ULL));
        slots.y[0] = reinterpret_cast<float*>(uintptr_t(0x30000000ULL));
        k::native_mmvq_slots(int(GGML_TYPE_Q8_0), slots, 1, 256, 64, nullptr);
        return 0;  // Must not reach here!
    }
    if (argc > 1 && std::strcmp(argv[1], "--test-abort-gr") == 0) {
        const size_t wb = k::native_mmvq_weight_bytes(int(GGML_TYPE_Q8_0), 2048, 256);
        const void* fake_ptr = reinterpret_cast<const void*>(uintptr_t(0x10000000ULL));
        p::metal_planar_q8_register(fake_ptr, wb, 2048, 256);
        (void)p::q4_gr_fused_read(int(GGML_TYPE_Q8_0), fake_ptr, int(GGML_TYPE_Q8_0), nullptr, false,
                                  int(GGML_TYPE_Q8_0), nullptr,
                                  reinterpret_cast<float*>(uintptr_t(0x20000000ULL)),
                                  nullptr, nullptr,
                                  reinterpret_cast<const float*>(uintptr_t(0x30000000ULL)),
                                  reinterpret_cast<float*>(uintptr_t(0x40000000ULL)),
                                  nullptr, nullptr,
                                  reinterpret_cast<float*>(uintptr_t(0x50000000ULL)),
                                  reinterpret_cast<float*>(uintptr_t(0x60000000ULL)),
                                  2048, 4, 256, 1, 1e-6f, nullptr);
        return 0;  // Must not reach here!
    }

    int bad = 0;
    g::Stream stream;
    ck(g::stream_create(&stream));

    bad += test_repack_bit_exact(stream);
    bad += test_zero_extra_vram(stream);
    bad += test_planar_mmvq_and_many_parity(stream);
    bad += test_planar_prefill_mmq_parity(stream);
    bad += test_mutual_exclusion();
    bad += spawn_expect_sigabrt(argv[0], "--test-abort-slots");
    bad += spawn_expect_sigabrt(argv[0], "--test-abort-gr");

    ck(g::stream_destroy(stream));
    std::printf("\npoly_repack_parity: %s (%d failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
