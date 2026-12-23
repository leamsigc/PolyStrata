// engine/metal/poly_tests/planar_repack_bench.cpp
// Standalone parity suite (default mode) and SLC-cold (>= 160 MiB) microbenchmark (--bench)
// for 16B-aligned streaming load-time Planar TileQ8_0_K8 and TileQ6K_N8 repack + FP16 GEMV/GEMM.

#include "test_utils.hpp"
#include "../src/poly/dense_a10.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_a10.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> make_matrix_f32(size_t n, float scale, uint32_t seed) {
    std::vector<float> v(n);
    uint64_t s = uint64_t(seed) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t r = uint32_t((s * 0x2545F4914F6CDD1DULL) >> 40);
        // Uniform in [-1, 1] scaled by `scale` (zero-mean so dot products stay well-conditioned across K=8192).
        v[i] = scale * (float(r) * (2.0f / 16777216.0f) - 1.0f);
    }
    return v;
}

std::vector<uint16_t> f32_to_f16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = ggml_fp32_to_fp16(src[i]);
    }
    return dst;
}

std::vector<double> f16_to_f64_vec(const std::vector<uint16_t>& src) {
    std::vector<double> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = double(ggml_fp16_to_fp32(src[i]));
    }
    return dst;
}

std::vector<uint8_t> quantize_rows(ggml_type t, const std::vector<float>& wf, int ni, int no) {
    ggml_quantize_init(t);
    const size_t bytes = k::native_mmvq_weight_bytes(int(t), ni, no);
    std::vector<uint8_t> out(bytes);
    std::vector<float> imp(size_t(ni), 1.0f);
    ggml_quantize_chunk(t, wf.data(), out.data(), 0, no, ni, imp.data());
    return out;
}

void dequant_q8_0_row_f64(const uint8_t* row, int ni, double* out) {
    const int nb = ni / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bl = row + size_t(b) * 34ULL;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bl, 2);
        const double d = double(ggml_fp16_to_fp32(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bl + 2);
        for (int j = 0; j < 32; ++j) {
            out[b * 32 + j] = d * double(qs[j]);
        }
    }
}

void dequant_q6_k_row_f64(const uint8_t* row, int ni, double* out) {
    const int nb = ni / 256;
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t* bl = row + size_t(sb) * 210ULL;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, bl + 208, 2);
        const double d = double(ggml_fp16_to_fp32(d_bits));
        const uint8_t* ql = bl;
        const uint8_t* qh = bl + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bl + 192);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qln = ql + 64 * n;
            const uint8_t* qhn = qh + 32 * n;
            const int8_t* scn = sc + 8 * n;
            double* dst = out + sb * 256 + 128 * n;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((qln[l]      & 0xF) | (((qhn[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((qln[l + 32] & 0xF) | (((qhn[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((qln[l]      >> 4)  | (((qhn[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((qln[l + 32] >> 4)  | (((qhn[l] >> 6) & 3) << 4)) - 32;
                dst[l +  0] = d * double(scn[is + 0]) * double(q1);
                dst[l + 32] = d * double(scn[is + 2]) * double(q2);
                dst[l + 64] = d * double(scn[is + 4]) * double(q3);
                dst[l + 96] = d * double(scn[is + 6]) * double(q4);
            }
        }
    }
}

std::vector<float> gemm_cpu_f64_ref(ggml_type t, const uint8_t* w_ggml, const std::vector<double>& x_f64,
                                    int ni, int no, int rows, const int32_t* row_ids = nullptr) {
    const size_t row_bytes = (t == GGML_TYPE_Q8_0) ? (size_t(ni / 32) * 34ULL) : (size_t(ni / 256) * 210ULL);
    std::vector<float> y(size_t(rows) * size_t(no), 0.0f);
    std::vector<double> wrow(static_cast<size_t>(ni));
    for (int o = 0; o < no; ++o) {
        const int src_row = row_ids ? row_ids[o] : o;
        if (t == GGML_TYPE_Q8_0) {
            dequant_q8_0_row_f64(w_ggml + size_t(src_row) * row_bytes, ni, wrow.data());
        } else {
            dequant_q6_k_row_f64(w_ggml + size_t(src_row) * row_bytes, ni, wrow.data());
        }
        for (int m = 0; m < rows; ++m) {
            const double* xr = x_f64.data() + size_t(m) * size_t(ni);
            double sum = 0.0;
            for (int i = 0; i < ni; ++i) {
                sum += wrow[size_t(i)] * xr[size_t(i)];
            }
            y[size_t(m) * size_t(no) + size_t(o)] = float(sum);
        }
    }
    return y;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    int non_finite = 0;
};

ErrStats compute_err(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats e{};
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++e.non_finite;
            continue;
        }
        const double d = std::abs(double(got[i]) - double(ref[i]));
        if (d > e.max_abs) e.max_abs = d;
        diff_sq += d * d;
        ref_sq += double(ref[i]) * double(ref[i]);
    }
    e.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    return e;
}

int check_err(const ErrStats& e, const char* label, double max_abs_lim = 1e-3, double rel_l2_lim = 1e-3) {
    const bool ok = (e.non_finite == 0) && (e.max_abs <= max_abs_lim) && (e.rel_l2 <= rel_l2_lim);
    if (!ok) {
        std::printf("FAIL %s: non_finite=%d max_abs=%.3e (lim %.1e) rel_l2=%.3e (lim %.1e)\n",
                    label, e.non_finite, e.max_abs, max_abs_lim, e.rel_l2, rel_l2_lim);
        return 1;
    }
    return 0;
}

// =================================================================================================
// Unit Test 1: Bit-exact repack parity (CPU out-of-place == CPU in-place == GPU in-place + canaries)
// =================================================================================================
int test_repack_bit_exact(g::Stream stream) {
    int bad = 0;

    // --- Q8_0_K8 2D shapes ---
    const struct Shape { int no; int ni; } q8_shapes[] = {
        {260, 8192},
        {4, 8192},
        {8192, 256},
        {4096, 2048},
        {257, 512},
    };
    for (const auto& s : q8_shapes) {
        auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), 0.25f, uint32_t(s.no * 13 + s.ni));
        auto gguf = quantize_rows(GGML_TYPE_Q8_0, wf, s.ni, s.no);
        const size_t bytes = gguf.size();

        std::vector<uint8_t> cpu_out(bytes, 0xCC);
        p::repack_q8_0_to_k8_cpu(gguf.data(), cpu_out.data(), s.ni, s.no);

        std::vector<uint8_t> cpu_inp = gguf;
        p::repack_q8_0_to_k8_inplace_cpu(cpu_inp.data(), s.ni, s.no);

        Buffer dev(bytes);
        dev.put(gguf.data(), bytes);
        p::repack_q8_0_to_k8_inplace_gpu(dev.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));
        auto gpu_inp = dev.read<uint8_t>(bytes);

        const bool eq_ci = (std::memcmp(cpu_out.data(), cpu_inp.data(), bytes) == 0);
        const bool eq_gi = (std::memcmp(cpu_out.data(), gpu_inp.data(), bytes) == 0);
        if (!eq_ci || !eq_gi) {
            std::printf("FAIL repack Q8_0_K8 [%d, %d]: cpu_inp=%d gpu_inp=%d\n", s.no, s.ni, int(eq_ci), int(eq_gi));
            ++bad;
        } else {
            std::printf("PASS repack Q8_0_K8 [%d, %d]: CPU_out == CPU_in == GPU_in (%zu B)\n", s.no, s.ni, bytes);
        }
    }

    // --- Q8_0_K8 3D strided [4, 512, 2048] with gap canaries ---
    {
        const int n_exp = 4, no = 512, ni = 2048;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 272ULL;
        const size_t gap = 4096ULL;
        const size_t stride = exp_bytes + gap;  // 16B aligned
        const uint8_t kCanary = 0x5A;

        std::vector<uint8_t> raw_3d(size_t(n_exp) * stride, kCanary);
        std::vector<uint8_t> exp_3d(size_t(n_exp) * stride, kCanary);
        for (int e = 0; e < n_exp; ++e) {
            auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.25f, uint32_t(100 + e));
            auto gguf = quantize_rows(GGML_TYPE_Q8_0, wf, ni, no);
            std::memcpy(raw_3d.data() + size_t(e) * stride, gguf.data(), exp_bytes);
            p::repack_q8_0_to_k8_cpu(gguf.data(), exp_3d.data() + size_t(e) * stride, ni, no);
        }

        Buffer dev(raw_3d.size());
        dev.put(raw_3d.data(), raw_3d.size());
        p::repack_q8_0_to_k8_inplace_gpu(dev.ptr, ni, no, stream, n_exp, stride);
        ck(g::stream_synchronize(stream));
        auto got = dev.read<uint8_t>(raw_3d.size());

        bool ok = (std::memcmp(got.data(), exp_3d.data(), raw_3d.size()) == 0);
        size_t canary_corrupt = 0;
        for (int e = 0; e < n_exp; ++e) {
            for (size_t b = exp_bytes; b < stride; ++b) {
                if (got[size_t(e) * stride + b] != kCanary) ++canary_corrupt;
            }
        }
        if (!ok || canary_corrupt > 0) {
            std::printf("FAIL repack Q8_0_K8 3D [%d, %d, %d]: eq=%d canary_corrupt=%zu\n",
                        n_exp, no, ni, int(ok), canary_corrupt);
            ++bad;
        } else {
            std::printf("PASS repack Q8_0_K8 3D [%d, %d, %d] strided (+%zu B canary gap untouched)\n",
                        n_exp, no, ni, gap);
        }
    }

    // --- Q6_K_N8 2D shapes (including tail N%8!=0, nb=1, and nb=18>16 CPU fallback) ---
    const Shape q6_shapes[] = {
        {2048, 512},
        {4096, 2048},
        {257, 512},
        {103, 2048},
        {256, 4608},   // nb = 18 > 16 -> exercises CPU host_view fallback!
        {128, 256},    // nb = 1
    };
    for (const auto& s : q6_shapes) {
        auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), 0.25f, uint32_t(s.no * 17 + s.ni));
        auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, s.ni, s.no);
        const size_t bytes = gguf.size();

        std::vector<uint8_t> cpu_out(bytes, 0xCC);
        p::repack_q6_k_to_n8_cpu(gguf.data(), cpu_out.data(), s.ni, s.no);

        std::vector<uint8_t> cpu_inp = gguf;
        p::repack_q6_k_to_n8_inplace_cpu(cpu_inp.data(), s.ni, s.no);

        Buffer dev(bytes);
        dev.put(gguf.data(), bytes);
        p::repack_q6_k_to_n8_inplace_gpu(dev.ptr, s.ni, s.no, stream);
        ck(g::stream_synchronize(stream));
        auto gpu_inp = dev.read<uint8_t>(bytes);

        const bool eq_ci = (std::memcmp(cpu_out.data(), cpu_inp.data(), bytes) == 0);
        const bool eq_gi = (std::memcmp(cpu_out.data(), gpu_inp.data(), bytes) == 0);
        if (!eq_ci || !eq_gi) {
            std::printf("FAIL repack Q6_K_N8 [%d, %d]: cpu_inp=%d gpu_inp=%d\n", s.no, s.ni, int(eq_ci), int(eq_gi));
            ++bad;
        } else {
            std::printf("PASS repack Q6_K_N8 [%d, %d] (nb=%d, tail=%d): CPU_out == CPU_in == GPU_in (%zu B)\n",
                        s.no, s.ni, s.ni / 256, s.no & 7, bytes);
        }
    }

    // --- Q6_K_N8 3D strided [16, 2048, 512] with gap canaries ---
    {
        const int n_exp = 16, no = 2048, ni = 512;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;  // 860,160 B (16B aligned)
        const size_t gap = 4096ULL;
        const size_t stride = exp_bytes + gap;
        const uint8_t kCanary = 0xA5;

        std::vector<uint8_t> raw_3d(size_t(n_exp) * stride, kCanary);
        std::vector<uint8_t> exp_3d(size_t(n_exp) * stride, kCanary);
        for (int e = 0; e < n_exp; ++e) {
            auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.25f, uint32_t(200 + e));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
            std::memcpy(raw_3d.data() + size_t(e) * stride, gguf.data(), exp_bytes);
            p::repack_q6_k_to_n8_cpu(gguf.data(), exp_3d.data() + size_t(e) * stride, ni, no);
        }

        Buffer dev(raw_3d.size());
        dev.put(raw_3d.data(), raw_3d.size());
        p::repack_q6_k_to_n8_inplace_gpu(dev.ptr, ni, no, stream, n_exp, stride);
        ck(g::stream_synchronize(stream));
        auto got = dev.read<uint8_t>(raw_3d.size());

        bool ok = (std::memcmp(got.data(), exp_3d.data(), raw_3d.size()) == 0);
        size_t canary_corrupt = 0;
        for (int e = 0; e < n_exp; ++e) {
            for (size_t b = exp_bytes; b < stride; ++b) {
                if (got[size_t(e) * stride + b] != kCanary) ++canary_corrupt;
            }
        }
        if (!ok || canary_corrupt > 0) {
            std::printf("FAIL repack Q6_K_N8 3D [%d, %d, %d]: eq=%d canary_corrupt=%zu\n",
                        n_exp, no, ni, int(ok), canary_corrupt);
            ++bad;
        } else {
            std::printf("PASS repack Q6_K_N8 3D [%d, %d, %d] strided (+%zu B canary gap untouched)\n",
                        n_exp, no, ni, gap);
        }
    }

    // Also test Q6_K_N8 3D strided with odd tail (no=103) + canary gap!
    {
        const int n_exp = 4, no = 103, ni = 512;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;  // 43,260 B (not 16B aligned)
        const size_t stride = ((exp_bytes + 15ULL) & ~15ULL) + 1024ULL;   // 16B aligned stride > exp_bytes
        const uint8_t kCanary = 0x3C;

        std::vector<uint8_t> raw_3d(size_t(n_exp) * stride, kCanary);
        std::vector<uint8_t> exp_3d(size_t(n_exp) * stride, kCanary);
        for (int e = 0; e < n_exp; ++e) {
            auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.25f, uint32_t(300 + e));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
            std::memcpy(raw_3d.data() + size_t(e) * stride, gguf.data(), exp_bytes);
            p::repack_q6_k_to_n8_cpu(gguf.data(), exp_3d.data() + size_t(e) * stride, ni, no);
        }

        Buffer dev(raw_3d.size());
        dev.put(raw_3d.data(), raw_3d.size());
        p::repack_q6_k_to_n8_inplace_gpu(dev.ptr, ni, no, stream, n_exp, stride);
        ck(g::stream_synchronize(stream));
        auto got = dev.read<uint8_t>(raw_3d.size());

        bool ok = (std::memcmp(got.data(), exp_3d.data(), raw_3d.size()) == 0);
        if (!ok) {
            std::printf("FAIL repack Q6_K_N8 3D tail [%d, %d, %d] strided canary\n", n_exp, no, ni);
            ++bad;
        } else {
            std::printf("PASS repack Q6_K_N8 3D tail [%d, %d, %d] strided (+%zu B gap untouched)\n",
                        n_exp, no, ni, stride - exp_bytes);
        }
    }

    return bad;
}

// =================================================================================================
// Unit Test 2: Zero-Extra-VRAM Proof (live_delta == 0 && peak_delta == 0)
// =================================================================================================
int test_zero_extra_vram(g::Stream stream) {
    int bad = 0;

    // 1. [64, 2048, 512] Q6_K = 55,050,240 B (52.50 MiB)
    {
        const int n_exp = 64, no = 2048, ni = 512;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
        const size_t total_bytes = size_t(n_exp) * exp_bytes;
        Buffer buf(total_bytes);
        ck(g::memset_async(buf.ptr, 0x11, total_bytes, stream));
        ck(g::stream_synchronize(stream));

        const size_t live_before = g::metal::current_allocated_bytes();
        g::metal::reset_peak_allocated_bytes();

        p::repack_q6_k_to_n8_inplace_gpu(buf.ptr, ni, no, stream, n_exp, exp_bytes);
        ck(g::stream_synchronize(stream));

        const size_t live_after = g::metal::current_allocated_bytes();
        const size_t peak_after = g::metal::peak_allocated_bytes();
        const int64_t live_delta = int64_t(live_after) - int64_t(live_before);
        const size_t peak_delta = (peak_after > live_before) ? (peak_after - live_before) : 0;

        const bool ok = (live_delta == 0 && peak_delta == 0);
        std::printf("%s zero_extra_vram Q6_K_N8 [64, 2048, 512] (%.2f MiB): live_delta=%lld B peak_delta=%zu B\n",
                    ok ? "PASS" : "FAIL", double(total_bytes) / (1024.0 * 1024.0),
                    static_cast<long long>(live_delta), peak_delta);
        if (!ok) ++bad;
    }

    // 2. [4096, 2048] Q8_0 = 8.91 MiB
    {
        const int no = 4096, ni = 2048;
        const size_t total_bytes = size_t(no) * size_t(ni / 256) * 272ULL;
        Buffer buf(total_bytes);
        ck(g::memset_async(buf.ptr, 0x22, total_bytes, stream));
        ck(g::stream_synchronize(stream));

        const size_t live_before = g::metal::current_allocated_bytes();
        g::metal::reset_peak_allocated_bytes();

        p::repack_q8_0_to_k8_inplace_gpu(buf.ptr, ni, no, stream);
        ck(g::stream_synchronize(stream));

        const size_t live_after = g::metal::current_allocated_bytes();
        const size_t peak_after = g::metal::peak_allocated_bytes();
        const int64_t live_delta = int64_t(live_after) - int64_t(live_before);
        const size_t peak_delta = (peak_after > live_before) ? (peak_after - live_before) : 0;

        const bool ok = (live_delta == 0 && peak_delta == 0);
        std::printf("%s zero_extra_vram Q8_0_K8 [4096, 2048] (%.2f MiB): live_delta=%lld B peak_delta=%zu B\n",
                    ok ? "PASS" : "FAIL", double(total_bytes) / (1024.0 * 1024.0),
                    static_cast<long long>(live_delta), peak_delta);
        if (!ok) ++bad;
    }

    return bad;
}

// =================================================================================================
// Unit Test 3: Extended Registry Idempotency, Conflict Rejection, Unregister Range, Eligibility
// =================================================================================================
int test_registry_and_guards() {
    int bad = 0;
    p::metal_planar_pack_clear_registry();

    auto check_cond = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL registry/guards: %s\n", msg);
            ++bad;
        }
    };

    check_cond(!p::metal_planar_pack_registry_active(), "initially inactive");
    check_cond(!p::metal_planar_q8_registry_active(), "legacy initially inactive");

    const void* p0 = reinterpret_cast<const void*>(uintptr_t(0x10000000ULL));
    const void* p1 = reinterpret_cast<const void*>(uintptr_t(0x10010000ULL));
    const void* p2 = reinterpret_cast<const void*>(uintptr_t(0x20000000ULL));
    const void* unaligned = reinterpret_cast<const void*>(uintptr_t(0x10000004ULL));

    // Eligibility checks
    check_cond(p::metal_planar_q8_k8_eligible(p0, 256, 1), "q8_k8 eligible [1, 256]");
    check_cond(!p::metal_planar_q8_k8_eligible(unaligned, 256, 1), "q8_k8 rejects unaligned ptr");
    check_cond(!p::metal_planar_q8_k8_eligible(p0, 128, 64), "q8_k8 rejects ni < 256");
    check_cond(p::metal_planar_q6_n8_eligible(p0, 512, 103), "q6_n8 eligible [103, 512]");
    check_cond(!p::metal_planar_q6_n8_eligible(unaligned, 512, 103), "q6_n8 rejects unaligned ptr");

    // Allowed checks (including STRATA_METAL_PLANAR_PACK=1 with RAII restore across all branches)
    {
        struct EnvGuard {
            const char* name;
            bool had = false;
            std::string old_val;
            explicit EnvGuard(const char* n) : name(n) {
                if (const char* v = std::getenv(n)) {
                    had = true;
                    old_val = v;
                }
            }
            ~EnvGuard() {
                if (had) setenv(name, old_val.c_str(), 1);
                else unsetenv(name);
            }
        };
        EnvGuard g_pack("STRATA_METAL_PLANAR_PACK");
        EnvGuard g_q8("STRATA_METAL_PLANAR_Q8");
        EnvGuard g_mpp("STRATA_METAL_MPP_VERIFY");

        unsetenv("STRATA_METAL_PLANAR_PACK");
        unsetenv("STRATA_METAL_PLANAR_Q8");
        unsetenv("STRATA_METAL_MPP_VERIFY");
        check_cond(!p::metal_planar_pack_enabled(), "disabled when unset");
        check_cond(!p::metal_planar_pack_allowed(true, true, false, false), "disallowed when env unset");

        setenv("STRATA_METAL_PLANAR_PACK", "1", 1);
        check_cond(p::metal_planar_pack_enabled(), "enabled when STRATA_METAL_PLANAR_PACK=1");
        check_cond(p::metal_planar_pack_allowed(true, true, false, false), "allowed when all conditions met");
        check_cond(!p::metal_planar_pack_allowed(false, true, false, false), "disallowed when metal_optimize=false");
        check_cond(!p::metal_planar_pack_allowed(true, false, false, false), "disallowed when all_cached=false");
        check_cond(!p::metal_planar_pack_allowed(true, true, true, false), "disallowed when has_dense_requant=true");

        setenv("STRATA_METAL_PLANAR_Q8", "1", 1);
        check_cond(!p::metal_planar_pack_allowed(true, true, false, false), "disallowed with STRATA_METAL_PLANAR_Q8=1");
        unsetenv("STRATA_METAL_PLANAR_Q8");

        setenv("STRATA_METAL_MPP_VERIFY", "1", 1);
        check_cond(!p::metal_planar_pack_allowed(true, true, false, false), "disallowed with STRATA_METAL_MPP_VERIFY=1");
        unsetenv("STRATA_METAL_MPP_VERIFY");

        // STRATA_METAL_PLANAR_Q6K parsing & gating checks
        EnvGuard g_q6k("STRATA_METAL_PLANAR_Q6K");
        unsetenv("STRATA_METAL_PLANAR_Q6K");
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KOff, "q6k unset -> off");
        setenv("STRATA_METAL_PLANAR_Q6K", "0", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KOff, "q6k=0 -> off");
        setenv("STRATA_METAL_PLANAR_Q6K", "invalid", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KOff, "q6k=invalid -> off");
        setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KMoe, "q6k=moe");
        setenv("STRATA_METAL_PLANAR_Q6K", "head", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KHead, "q6k=head");
        setenv("STRATA_METAL_PLANAR_Q6K", "1", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KAll, "q6k=1 -> all");
        setenv("STRATA_METAL_PLANAR_Q6K", "all", 1);
        check_cond(p::metal_planar_q6k_mode() == p::kPlanarQ6KAll, "q6k=all");

        if (p::metal_planar_pack_a10_available()) {
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KAll, "q6k allowed on apple10 big ram");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, false, true, true, false, false) ==
                       p::kPlanarQ6KHead, "q6k clears moe (keeps head) when big_ram_ok=false");
            check_cond(p::metal_planar_q6k_allowed(true, false, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KHead, "q6k clears moe (keeps head) when all_cached=false");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, true, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked when is_split=true");
            check_cond(p::metal_planar_q6k_allowed(false, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked when metal_optimize=false");
            check_cond(p::metal_planar_q6k_allowed(true, true, true, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked when has_dense_requant=true");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, false, true, false, false) ==
                       p::kPlanarQ6KHead, "q6k clears moe when moe_a10_ok=false");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, false, false, false) ==
                       p::kPlanarQ6KHead, "q6k clears moe when moe_mpp_a10_ok=false");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, true, false) ==
                       p::kPlanarQ6KHead, "q6k clears moe when has_sme_runner=true");
            setenv("STRATA_METAL_PLANAR_Q8", "1", 1);
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked with STRATA_METAL_PLANAR_Q8=1");
            unsetenv("STRATA_METAL_PLANAR_Q8");
            setenv("STRATA_METAL_MPP_VERIFY", "1", 1);
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked with STRATA_METAL_MPP_VERIFY=1");
            unsetenv("STRATA_METAL_MPP_VERIFY");
        } else if (p::metal_detail::hw_topo().gpu_gen >= 16 && p::metal_planar_q6_n8_msl_ready()) {
            // Apple9 (M4+) explicit opt-in: head allowed (even on small RAM / non-all-cached), moe always rejected.
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KHead, "q6k=all allows head and rejects moe on apple9+");
            check_cond(p::metal_planar_q6k_allowed(true, false, false, false, false, false, false, false, false) ==
                       p::kPlanarQ6KHead, "q6k=all allows head on apple9+ even with small ram / non-all-cached");
            setenv("STRATA_METAL_PLANAR_Q6K", "moe", 1);
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=moe rejected on apple9+");
            setenv("STRATA_METAL_PLANAR_Q6K", "head", 1);
            check_cond(p::metal_planar_q6k_allowed(true, false, false, false, false, false, false, false, false) ==
                       p::kPlanarQ6KHead, "q6k=head allowed on apple9+");
            check_cond(p::metal_planar_q6k_allowed(false, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=head blocked on apple9+ when metal_optimize=false");
            check_cond(p::metal_planar_q6k_allowed(true, true, true, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=head blocked on apple9+ when has_dense_requant=true");
            check_cond(p::metal_planar_q6k_allowed(true, true, false, true, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=head blocked on apple9+ when is_split=true");
            setenv("STRATA_METAL_PLANAR_Q8", "1", 1);
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=head blocked on apple9+ with STRATA_METAL_PLANAR_Q8=1");
            unsetenv("STRATA_METAL_PLANAR_Q8");
            setenv("STRATA_METAL_MPP_VERIFY", "1", 1);
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k=head blocked on apple9+ with STRATA_METAL_MPP_VERIFY=1");
            unsetenv("STRATA_METAL_MPP_VERIFY");
        } else {
            check_cond(p::metal_planar_q6k_allowed(true, true, false, false, true, true, true, false, false) ==
                       p::kPlanarQ6KOff, "q6k blocked on pre-apple9 / unready host");
        }
    }

    // Strided expert registration: down matrices match, intervening gate/up return None!
    {
        p::metal_planar_pack_clear_registry();
        const uintptr_t base = 0x30000000ULL;
        const size_t gu2 = 4096ULL;
        const size_t d_bytes = 2048ULL;
        const size_t stride = gu2 + d_bytes;
        const int n_exp = 4;
        p::metal_planar_pack_register_strided(reinterpret_cast<const void*>(base + gu2), d_bytes, stride,
                                              n_exp, p::PlanarPackFormat::Q6_K_N8, 512, 2048);
        for (int e = 0; e < n_exp; ++e) {
            const uintptr_t slot_e = base + size_t(e) * stride;
            int64_t nin = 0, nout = 0;
            check_cond(p::metal_planar_pack_query_entry(reinterpret_cast<const void*>(slot_e + gu2), &nin, &nout) ==
                       p::PlanarPackFormat::Q6_K_N8 && nin == 512 && nout == 2048,
                       "strided down_e matches Q6_K_N8");
            check_cond(p::metal_planar_pack_query(reinterpret_cast<const void*>(slot_e)) ==
                       p::PlanarPackFormat::None, "strided gate/up_e returns None");
            check_cond(p::metal_planar_pack_query(reinterpret_cast<const void*>(slot_e + gu2 - 16)) ==
                       p::PlanarPackFormat::None, "strided end of up_e returns None");
        }
        check_cond(p::metal_planar_pack_query(reinterpret_cast<const void*>(base + size_t(n_exp) * stride)) ==
                   p::PlanarPackFormat::None, "past strided end returns None");
        p::metal_planar_pack_unregister_range(reinterpret_cast<const void*>(base), size_t(n_exp) * stride);
        check_cond(!p::metal_planar_pack_registry_active(), "strided range unregistered cleanly");
    }

    // Register Q8_0_K8, Q6_K_N8 & Q8_0_Legacy
    p::metal_planar_pack_register(p0, 4096, p::PlanarPackFormat::Q8_0_K8, 256, 16);
    p::metal_planar_pack_register(p1, 8192, p::PlanarPackFormat::Q6_K_N8, 512, 16);
    p::metal_planar_pack_register(p2, 4096, p::PlanarPackFormat::Q8_0_Legacy, 256, 16);

    check_cond(p::metal_planar_pack_registry_active(), "pack registry active");
    check_cond(p::metal_planar_q8_registry_active(), "legacy registry active when legacy present");
    check_cond(p::metal_planar_pack_query(p0) == p::PlanarPackFormat::Q8_0_K8, "query p0 == Q8_0_K8");
    check_cond(p::metal_planar_pack_query(reinterpret_cast<const void*>(uintptr_t(p0) + 128)) ==
               p::PlanarPackFormat::Q8_0_K8, "query interior p0+128 == Q8_0_K8");
    check_cond(p::metal_planar_pack_query(p1) == p::PlanarPackFormat::Q6_K_N8, "query p1 == Q6_K_N8");
    check_cond(p::metal_planar_pack_query(p2) == p::PlanarPackFormat::Q8_0_Legacy, "query p2 == Q8_0_Legacy");
    check_cond(!p::metal_planar_q8_is_registered(p0), "legacy is_registered false for Q8_0_K8");
    check_cond(!p::metal_planar_q8_is_registered(p1), "legacy is_registered false for Q6_K_N8");
    check_cond(p::metal_planar_q8_is_registered(p2), "legacy is_registered true for Q8_0_Legacy");

    // Legacy metal_planar_q8_unregister must NOT delete Q8_0_K8 or Q6_K_N8 entries!
    p::metal_planar_q8_unregister(p0);
    p::metal_planar_q8_unregister(p1);
    check_cond(p::metal_planar_pack_query(p0) == p::PlanarPackFormat::Q8_0_K8, "q8_unregister preserves Q8_0_K8");
    check_cond(p::metal_planar_pack_query(p1) == p::PlanarPackFormat::Q6_K_N8, "q8_unregister preserves Q6_K_N8");

    // Idempotent re-register must succeed
    bool threw = false;
    try {
        p::metal_planar_pack_register(p0, 4096, p::PlanarPackFormat::Q8_0_K8, 256, 16);
    } catch (...) {
        threw = true;
    }
    check_cond(!threw, "idempotent register must not throw");

    // Conflicting format at same address must throw
    threw = false;
    try {
        p::metal_planar_pack_register(p0, 4096, p::PlanarPackFormat::Q6_K_N8, 256, 16);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check_cond(threw, "conflicting format register must throw");

    // Overlapping range must throw
    threw = false;
    try {
        p::metal_planar_pack_register(reinterpret_cast<const void*>(uintptr_t(p0) + 1024), 4096,
                                      p::PlanarPackFormat::Q8_0_K8, 256, 16);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check_cond(threw, "overlapping range register must throw");

    // Legacy metal_planar_q8_register overflow & next-entry overlap guards
    const void* hi_ptr = reinterpret_cast<const void*>(std::numeric_limits<uintptr_t>::max() - 15ULL);
    threw = false;
    try {
        p::metal_planar_q8_register(hi_ptr, 64, 256, 16);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check_cond(threw, "q8_register rejects address overflow");

    const void* p3 = reinterpret_cast<const void*>(uintptr_t(0x20002000ULL));
    p::metal_planar_pack_register(p3, 4096, p::PlanarPackFormat::Q6_K_N8, 256, 16);
    threw = false;
    try {
        // Updating legacy p2 (0x20000000) to size 0x3000 overlaps p3 (0x20002000) -> must throw!
        p::metal_planar_q8_register(p2, 0x3000, 256, 32);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check_cond(threw, "q8_register update overlapping next entry must throw");

    // Unregister range overflow guard
    threw = false;
    try {
        p::metal_planar_pack_unregister_range(hi_ptr, 64);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check_cond(threw, "unregister_range rejects address overflow");

    // Unregister arena containing p0 and p1, preserving p2 & p3
    p::metal_planar_pack_unregister_range(p0, 0x20000);
    check_cond(p::metal_planar_pack_query(p0) == p::PlanarPackFormat::None, "p0 unregistered");
    check_cond(p::metal_planar_pack_query(p1) == p::PlanarPackFormat::None, "p1 unregistered");
    check_cond(p::metal_planar_pack_query(p2) == p::PlanarPackFormat::Q8_0_Legacy, "p2 preserved");
    check_cond(p::metal_planar_pack_query(p3) == p::PlanarPackFormat::Q6_K_N8, "p3 preserved");

    // Unregister p2 and p3 -> both active flags become false
    p::metal_planar_pack_unregister_range(p2, 0x10000);
    check_cond(!p::metal_planar_pack_registry_active(), "pack registry inactive after full unregister");
    check_cond(!p::metal_planar_q8_registry_active(), "legacy registry inactive after full unregister");

    // Host alignment validation in all 6 planar consumer APIs (unaligned ptr + 2 must throw invalid_argument)
    {
        uint8_t* a16 = reinterpret_cast<uint8_t*>(uintptr_t(0x10000000ULL));
        uint8_t* mis2 = a16 + 2;
        float* fy = reinterpret_cast<float*>(a16 + 0x4000);
        int32_t* fids = reinterpret_cast<int32_t*>(a16 + 0x8000);
        int32_t* mis_ids = reinterpret_cast<int32_t*>(a16 + 0x8002);

        auto expect_throws = [&](auto fn, const char* msg) {
            bool caught = false;
            try { fn(); } catch (const std::invalid_argument&) { caught = true; }
            check_cond(caught, msg);
        };

        expect_throws([&] { p::planar_q8_k8_dq_to_f16(mis2, a16, 16, 256, nullptr); }, "dq_q8 rejects unaligned w");
        expect_throws([&] { p::planar_q8_k8_dq_to_f16(a16, mis2, 16, 256, nullptr); }, "dq_q8 rejects unaligned dst");
        expect_throws([&] { p::planar_q6_n8_dq_to_f16(mis2, a16, 16, 256, nullptr); }, "dq_q6 rejects unaligned w");
        expect_throws([&] { p::planar_q6_n8_dq_to_f16(a16, mis2, 16, 256, nullptr); }, "dq_q6 rejects unaligned dst");
        expect_throws([&] { p::planar_q8_k8_gemm_f16(mis2, a16, fy, 256, 16, 1, nullptr); }, "gemm_q8 rejects unaligned w");
        expect_throws([&] { p::planar_q8_k8_gemm_f16(a16, mis2, fy, 256, 16, 1, nullptr); }, "gemm_q8 rejects unaligned x");
        expect_throws([&] { p::planar_q6_n8_gemm_f16(mis2, a16, fy, 256, 16, 1, nullptr); }, "gemm_q6 rejects unaligned w");
        expect_throws([&] { p::planar_q6_n8_gemm_f16(a16, mis2, fy, 256, 16, 1, nullptr); }, "gemm_q6 rejects unaligned x");
        expect_throws([&] { p::planar_q6_n8_gemm_f16_indexed(mis2, fids, 8, 16, a16, fy, 256, 1, nullptr); }, "idx_q6 rejects unaligned w");
        expect_throws([&] { p::planar_q6_n8_gemm_f16_indexed(a16, fids, 8, 16, mis2, fy, 256, 1, nullptr); }, "idx_q6 rejects unaligned x");
        expect_throws([&] { p::planar_q6_n8_gemm_f16_indexed(a16, mis_ids, 8, 16, a16, fy, 256, 1, nullptr); }, "idx_q6 rejects unaligned row_ids");
        expect_throws([&] { p::planar_q6_n8_moe_gemm_f16(mis2, 3360, fids, 1, a16, fy, 256, 16, 1, nullptr); }, "moe_q6 rejects unaligned w");
        expect_throws([&] { p::planar_q6_n8_moe_gemm_f16(a16, 3360, fids, 1, mis2, fy, 256, 16, 1, nullptr); }, "moe_q6 rejects unaligned x");
        expect_throws([&] { p::planar_q6_n8_moe_gemm_f16(a16, 3360, mis_ids, 1, a16, fy, 256, 16, 1, nullptr); }, "moe_q6 rejects unaligned expert_ids");
    }

    p::metal_planar_pack_clear_registry();
    if (bad == 0) {
        std::printf("PASS registry_and_guards: idempotency, conflict/overflow/format guards, env allowed, 6-API alignment\n");
    }
    return bad;
}

// =================================================================================================
// Unit Test 4: FP16 Dequantization Parity (planar_q8_k8_dq_to_f16 & planar_q6_n8_dq_to_f16)
// =================================================================================================
int test_dq_to_f16_parity(g::Stream stream) {
    int bad = 0;

    // Q8_0_K8 dequant
    {
        const struct Shape { int no; int ni; } shapes[] = {{257, 512}, {260, 2048}, {64, 256}};
        for (const auto& s : shapes) {
            auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), 0.25f, uint32_t(400 + s.no));
            auto gguf = quantize_rows(GGML_TYPE_Q8_0, wf, s.ni, s.no);
            Buffer dw(gguf.size());
            dw.put(gguf.data(), gguf.size());
            p::repack_q8_0_to_k8_inplace_gpu(dw.ptr, s.ni, s.no, stream);

            Buffer df16(size_t(s.no) * size_t(s.ni) * 2ULL);
            p::planar_q8_k8_dq_to_f16(dw.ptr, df16.ptr, s.no, s.ni, stream);
            ck(g::stream_synchronize(stream));

            auto got_h = df16.read<uint16_t>(size_t(s.no) * size_t(s.ni));
            std::vector<float> got_f(got_h.size()), ref_f(got_h.size());
            std::vector<double> row_d(size_t(s.ni));
            const size_t rb = size_t(s.ni / 32) * 34ULL;
            for (int r = 0; r < s.no; ++r) {
                dequant_q8_0_row_f64(gguf.data() + size_t(r) * rb, s.ni, row_d.data());
                for (int c = 0; c < s.ni; ++c) {
                    const size_t idx = size_t(r) * size_t(s.ni) + size_t(c);
                    got_f[idx] = ggml_fp16_to_fp32(got_h[idx]);
                    ref_f[idx] = float(row_d[size_t(c)]);
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "dq_q8_0_k8 [%d, %d]", s.no, s.ni);
            const auto err = compute_err(got_f, ref_f);
            bad += check_err(err, lbl);
            if (err.non_finite == 0 && err.max_abs <= 1e-3 && err.rel_l2 <= 1e-3) {
                std::printf("PASS %s: max_abs=%.3e rel_l2=%.3e\n", lbl, err.max_abs, err.rel_l2);
            }
        }
    }

    // Q6_K_N8 dequant (full stripes + canonical tail)
    {
        const struct Shape { int no; int ni; } shapes[] = {{257, 512}, {103, 2048}, {128, 256}};
        for (const auto& s : shapes) {
            auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), 0.25f, uint32_t(500 + s.no));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, s.ni, s.no);
            Buffer dw(gguf.size());
            dw.put(gguf.data(), gguf.size());
            p::repack_q6_k_to_n8_inplace_gpu(dw.ptr, s.ni, s.no, stream);

            Buffer df16(size_t(s.no) * size_t(s.ni) * 2ULL);
            p::planar_q6_n8_dq_to_f16(dw.ptr, df16.ptr, s.no, s.ni, stream);
            ck(g::stream_synchronize(stream));

            auto got_h = df16.read<uint16_t>(size_t(s.no) * size_t(s.ni));
            std::vector<float> got_f(got_h.size()), ref_f(got_h.size());
            std::vector<double> row_d(size_t(s.ni));
            const size_t rb = size_t(s.ni / 256) * 210ULL;
            for (int r = 0; r < s.no; ++r) {
                dequant_q6_k_row_f64(gguf.data() + size_t(r) * rb, s.ni, row_d.data());
                for (int c = 0; c < s.ni; ++c) {
                    const size_t idx = size_t(r) * size_t(s.ni) + size_t(c);
                    got_f[idx] = ggml_fp16_to_fp32(got_h[idx]);
                    ref_f[idx] = float(row_d[size_t(c)]);
                }
            }
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "dq_q6_k_n8 [%d, %d]", s.no, s.ni);
            const auto err = compute_err(got_f, ref_f);
            bad += check_err(err, lbl);
            if (err.non_finite == 0 && err.max_abs <= 1e-3 && err.rel_l2 <= 1e-3) {
                std::printf("PASS %s: max_abs=%.3e rel_l2=%.3e\n", lbl, err.max_abs, err.rel_l2);
            }
        }
    }

    return bad;
}

// =================================================================================================
// Unit Test 5: Numerical GEMM/GEMV Parity (M in {1, 2, 5, 8, 12, 16}, fast_math in {false, true})
// =================================================================================================
int test_gemm_parity(g::Stream stream) {
    int bad = 0;
    const int m_vals[] = {1, 2, 5, 8, 12, 16};

    // --- 5a. Q8_0_K8 dense shapes ---
    {
        const struct Shape { const char* name; int no; int ni; } shapes[] = {
            {"gr_down_inj", 260, 8192},
            {"gr_inject",     4, 8192},
            {"gr_up",      8192,  256},
            {"dense",      4096, 2048},
            {"ksg8_shape", 1024, 2048},  // exercises K_SG=8 on Apple10
            {"odd_tail",    257,  512},
        };
        for (const auto& s : shapes) {
            const float w_scale = 0.08f;
            const float x_scale = 0.25f / std::sqrt(float(s.ni) / 256.0f);
            auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), w_scale, uint32_t(600 + s.no));
            auto gguf = quantize_rows(GGML_TYPE_Q8_0, wf, s.ni, s.no);
            auto xf = make_matrix_f32(16ULL * size_t(s.ni), x_scale, uint32_t(700 + s.ni));
            auto xh = f32_to_f16_vec(xf);
            auto x_f64 = f16_to_f64_vec(xh);

            Buffer dw_raw(gguf.size()), dw_pl(gguf.size());
            dw_raw.put(gguf.data(), gguf.size());
            dw_pl.put(gguf.data(), gguf.size());
            p::repack_q8_0_to_k8_inplace_gpu(dw_pl.ptr, s.ni, s.no, stream);

            Buffer dx(xh.size() * sizeof(uint16_t));
            dx.put(xh.data(), xh.size() * sizeof(uint16_t));
            Buffer dy_raw(16ULL * size_t(s.no) * sizeof(float));
            Buffer dy_pl(16ULL * size_t(s.no) * sizeof(float));

            auto y_cpu_all = gemm_cpu_f64_ref(GGML_TYPE_Q8_0, gguf.data(), x_f64, s.ni, s.no, 16);

            double worst_abs_cpu = 0.0, worst_l2_cpu = 0.0, worst_abs_raw = 0.0;
            int shape_bad = 0;
            for (bool fm : {false, true}) {
                for (int m : m_vals) {
                    const size_t n_el = size_t(m) * size_t(s.no);
                    p::raw_ggml_q8_0_gemm_f16_ref(dw_raw.ptr, dx.ptr, dy_raw.as(), s.ni, s.no, m, stream, fm);
                    p::planar_q8_k8_gemm_f16(dw_pl.ptr, dx.ptr, dy_pl.as(), s.ni, s.no, m, stream, fm);
                    ck(g::stream_synchronize(stream));

                    auto y_raw = dy_raw.read<float>(n_el);
                    auto y_pl = dy_pl.read<float>(n_el);
                    std::vector<float> y_cpu(y_cpu_all.begin(), y_cpu_all.begin() + ptrdiff_t(n_el));

                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "Q8_0_K8 %s [%d,%d] M=%d fm=%d vs FP64",
                                  s.name, s.no, s.ni, m, int(fm));
                    auto e_cpu = compute_err(y_pl, y_cpu);
                    shape_bad += check_err(e_cpu, lbl);
                    worst_abs_cpu = std::max(worst_abs_cpu, e_cpu.max_abs);
                    worst_l2_cpu = std::max(worst_l2_cpu, e_cpu.rel_l2);

                    std::snprintf(lbl, sizeof lbl, "Q8_0_K8 %s [%d,%d] M=%d fm=%d vs raw",
                                  s.name, s.no, s.ni, m, int(fm));
                    auto e_raw = compute_err(y_pl, y_raw);
                    shape_bad += check_err(e_raw, lbl);
                    worst_abs_raw = std::max(worst_abs_raw, e_raw.max_abs);
                }
            }
            bad += shape_bad;
            if (shape_bad == 0) {
                std::printf("PASS Q8_0_K8 %-12s [%4d, %4d] M={1,2,5,8,12,16} fm={0,1}: "
                            "vs_f64 max=%.2e l2=%.2e | vs_raw max=%.2e\n",
                            s.name, s.no, s.ni, worst_abs_cpu, worst_l2_cpu, worst_abs_raw);
            }
        }
    }

    // --- 5b. Q6_K_N8 dense shapes (including tail N%8!=0, nb=1, nb=18>16) ---
    {
        const struct Shape { const char* name; int no; int ni; } shapes[] = {
            {"moe_dn_1e",  2048,  512},
            {"dense_q6",   4096, 2048},
            {"odd_t1",      257,  512},
            {"odd_t7_sk",   103, 2048},
            {"nb18_cpu",    256, 4608},
            {"nb1_k256",    128,  256},
        };
        for (const auto& s : shapes) {
            const float w_scale = 0.08f;
            const float x_scale = 0.25f / std::sqrt(float(s.ni) / 256.0f);
            auto wf = make_matrix_f32(size_t(s.no) * size_t(s.ni), w_scale, uint32_t(800 + s.no));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, s.ni, s.no);
            auto xf = make_matrix_f32(16ULL * size_t(s.ni), x_scale, uint32_t(900 + s.ni));
            auto xh = f32_to_f16_vec(xf);
            auto x_f64 = f16_to_f64_vec(xh);

            Buffer dw_raw(gguf.size()), dw_pl(gguf.size());
            dw_raw.put(gguf.data(), gguf.size());
            dw_pl.put(gguf.data(), gguf.size());
            p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, s.ni, s.no, stream);

            Buffer dx(xh.size() * sizeof(uint16_t));
            dx.put(xh.data(), xh.size() * sizeof(uint16_t));
            Buffer dy_raw(16ULL * size_t(s.no) * sizeof(float));
            Buffer dy_pl(16ULL * size_t(s.no) * sizeof(float));

            auto y_cpu_all = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, gguf.data(), x_f64, s.ni, s.no, 16);

            double worst_abs_cpu = 0.0, worst_l2_cpu = 0.0, worst_abs_raw = 0.0;
            int shape_bad = 0;
            for (bool fm : {false, true}) {
                for (int m : m_vals) {
                    const size_t n_el = size_t(m) * size_t(s.no);
                    p::raw_ggml_q6_k_gemm_f16_ref(dw_raw.ptr, dx.ptr, dy_raw.as(), s.ni, s.no, m, stream, fm);
                    p::planar_q6_n8_gemm_f16(dw_pl.ptr, dx.ptr, dy_pl.as(), s.ni, s.no, m, stream, fm);
                    ck(g::stream_synchronize(stream));

                    auto y_raw = dy_raw.read<float>(n_el);
                    auto y_pl = dy_pl.read<float>(n_el);
                    std::vector<float> y_cpu(y_cpu_all.begin(), y_cpu_all.begin() + ptrdiff_t(n_el));

                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "Q6_K_N8 %s [%d,%d] M=%d fm=%d vs FP64",
                                  s.name, s.no, s.ni, m, int(fm));
                    auto e_cpu = compute_err(y_pl, y_cpu);
                    shape_bad += check_err(e_cpu, lbl);
                    worst_abs_cpu = std::max(worst_abs_cpu, e_cpu.max_abs);
                    worst_l2_cpu = std::max(worst_l2_cpu, e_cpu.rel_l2);

                    std::snprintf(lbl, sizeof lbl, "Q6_K_N8 %s [%d,%d] M=%d fm=%d vs raw",
                                  s.name, s.no, s.ni, m, int(fm));
                    auto e_raw = compute_err(y_pl, y_raw);
                    shape_bad += check_err(e_raw, lbl);
                    worst_abs_raw = std::max(worst_abs_raw, e_raw.max_abs);
                }
            }
            bad += shape_bad;
            if (shape_bad == 0) {
                std::printf("PASS Q6_K_N8 %-12s [%4d, %4d] M={1,2,5,8,12,16} fm={0,1}: "
                            "vs_f64 max=%.2e l2=%.2e | vs_raw max=%.2e\n",
                            s.name, s.no, s.ni, worst_abs_cpu, worst_l2_cpu, worst_abs_raw);
            }
        }
    }

    // --- 5c. Q6_K_N8 Indexed Lookup (covering full stripes, N%8!=0 tail rows, and ni=1024 idx_k4!) ---
    for (int ni : {2048, 1024}) {
        const int no_full = 103;
        const float x_scale = 0.25f / std::sqrt(float(ni) / 256.0f);
        auto wf = make_matrix_f32(size_t(no_full) * size_t(ni), 0.08f, uint32_t(1001 + ni));
        auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no_full);
        auto xf = make_matrix_f32(16ULL * size_t(ni), x_scale, uint32_t(1002 + ni));
        auto xh = f32_to_f16_vec(xf);
        auto x_f64 = f16_to_f64_vec(xh);

        // Select 37 rows mixing tail rows (96..102), stripe boundaries (0, 7, 8, 15, 95), out-of-order & duplicates.
        std::vector<int32_t> row_ids = {
            102, 0, 96, 7, 8, 101, 95, 15, 16, 100, 97, 98, 99, 102, 3, 44, 71, 88, 94,
            102, 96, 1, 2, 17, 31, 32, 63, 64, 97, 98, 99, 100, 101, 5, 12, 77, 95
        };
        const int n_sel = int(row_ids.size());

        Buffer dw_pl(gguf.size());
        dw_pl.put(gguf.data(), gguf.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, ni, no_full, stream);
        Buffer d_ids(row_ids.size() * sizeof(int32_t));
        d_ids.put(row_ids.data(), row_ids.size() * sizeof(int32_t));
        Buffer dx(xh.size() * sizeof(uint16_t));
        dx.put(xh.data(), xh.size() * sizeof(uint16_t));
        Buffer dy_pl(16ULL * size_t(n_sel) * sizeof(float));

        auto y_cpu_all = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, gguf.data(), x_f64, ni, n_sel, 16, row_ids.data());

        double worst_abs = 0.0, worst_l2 = 0.0;
        int idx_bad = 0;
        for (bool fm : {false, true}) {
            for (int m : m_vals) {
                const size_t n_el = size_t(m) * size_t(n_sel);
                p::planar_q6_n8_gemm_f16_indexed(dw_pl.ptr, d_ids.as<int32_t>(), n_sel, no_full,
                                                 dx.ptr, dy_pl.as(), ni, m, stream, fm);
                ck(g::stream_synchronize(stream));
                auto y_pl = dy_pl.read<float>(n_el);
                std::vector<float> y_cpu(y_cpu_all.begin(), y_cpu_all.begin() + ptrdiff_t(n_el));
                char lbl[128];
                std::snprintf(lbl, sizeof lbl, "Q6_K_N8 indexed (sel=%d/full=%d ni=%d) M=%d fm=%d",
                              n_sel, no_full, ni, m, int(fm));
                auto err = compute_err(y_pl, y_cpu);
                idx_bad += check_err(err, lbl);
                worst_abs = std::max(worst_abs, err.max_abs);
                worst_l2 = std::max(worst_l2, err.rel_l2);
            }
        }
        bad += idx_bad;
        if (idx_bad == 0) {
            std::printf("PASS Q6_K_N8 indexed (sel=%d from full=%d ni=%d incl. tail) M={1..16} fm={0,1}: "
                        "max=%.2e l2=%.2e\n", n_sel, no_full, ni, worst_abs, worst_l2);
        }
    }

    // --- 5d. Q6_K_N8 3D-Strided MoE GEMM (16 experts, 8 active, x_per_expert={false, true}) ---
    {
        const int n_exp = 16, no = 2048, ni = 512, n_active = 8;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
        const size_t stride = exp_bytes + 4096ULL;
        const float x_scale = 0.25f / std::sqrt(float(ni) / 256.0f);

        std::vector<uint8_t> raw_3d(size_t(n_exp) * stride, 0xA5);
        for (int e = 0; e < n_exp; ++e) {
            auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.08f, uint32_t(1100 + e));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
            std::memcpy(raw_3d.data() + size_t(e) * stride, gguf.data(), exp_bytes);
        }
        Buffer dw_raw(raw_3d.size()), dw_pl(raw_3d.size());
        dw_raw.put(raw_3d.data(), raw_3d.size());
        dw_pl.put(raw_3d.data(), raw_3d.size());
        p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, ni, no, stream, n_exp, stride);

        std::vector<int32_t> eids = {13, 0, 7, 15, 3, 11, 2, 9};
        Buffer d_eids(eids.size() * sizeof(int32_t));
        d_eids.put(eids.data(), eids.size() * sizeof(int32_t));

        auto xf = make_matrix_f32(size_t(n_active) * 16ULL * size_t(ni), x_scale, 1200u);
        auto xh = f32_to_f16_vec(xf);
        auto x_f64 = f16_to_f64_vec(xh);
        Buffer dx(xh.size() * sizeof(uint16_t));
        dx.put(xh.data(), xh.size() * sizeof(uint16_t));

        Buffer dy_raw(size_t(n_active) * 16ULL * size_t(no) * sizeof(float));
        Buffer dy_pl(size_t(n_active) * 16ULL * size_t(no) * sizeof(float));

        int moe_bad = 0;
        double worst_cpu = 0.0, worst_raw = 0.0;
        for (bool x_per_exp : {true, false}) {
            for (bool fm : {false, true}) {
                for (int m : m_vals) {
                    p::raw_ggml_q6_k_moe_gemm_f16_ref(dw_raw.ptr, stride, d_eids.as<int32_t>(), n_active,
                                                      dx.ptr, dy_raw.as(), ni, no, m, stream, fm, x_per_exp);
                    p::planar_q6_n8_moe_gemm_f16(dw_pl.ptr, stride, d_eids.as<int32_t>(), n_active,
                                                 dx.ptr, dy_pl.as(), ni, no, m, stream, fm, x_per_exp);
                    ck(g::stream_synchronize(stream));

                    const size_t total_el = size_t(n_active) * size_t(m) * size_t(no);
                    auto y_raw = dy_raw.read<float>(total_el);
                    auto y_pl = dy_pl.read<float>(total_el);

                    // Check against raw baseline for all active experts
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "Q6_K_N8 MoE (xpe=%d M=%d fm=%d) vs raw",
                                  int(x_per_exp), m, int(fm));
                    auto e_raw = compute_err(y_pl, y_raw);
                    moe_bad += check_err(e_raw, lbl);
                    worst_raw = std::max(worst_raw, e_raw.max_abs);

                    // Check against FP64 CPU reference on spot-checked experts (e_idx 0 and 7)
                    for (int e_idx : {0, 7}) {
                        const int eid = eids[size_t(e_idx)];
                        const size_t x_off = (x_per_exp ? size_t(e_idx) * size_t(m) : 0ULL) * size_t(ni);
                        std::vector<double> xe(x_f64.begin() + ptrdiff_t(x_off),
                                               x_f64.begin() + ptrdiff_t(x_off + size_t(m) * size_t(ni)));
                        auto y_cpu = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, raw_3d.data() + size_t(eid) * stride,
                                                      xe, ni, no, m);
                        const size_t y_off = size_t(e_idx) * size_t(m) * size_t(no);
                        std::vector<float> y_slice(y_pl.begin() + ptrdiff_t(y_off),
                                                   y_pl.begin() + ptrdiff_t(y_off + size_t(m) * size_t(no)));
                        std::snprintf(lbl, sizeof lbl, "Q6_K_N8 MoE e=%d (xpe=%d M=%d fm=%d) vs FP64",
                                      eid, int(x_per_exp), m, int(fm));
                        auto e_cpu = compute_err(y_slice, y_cpu);
                        moe_bad += check_err(e_cpu, lbl);
                        worst_cpu = std::max(worst_cpu, e_cpu.max_abs);
                    }
                }
            }
        }
        bad += moe_bad;
        if (moe_bad == 0) {
            std::printf("PASS Q6_K_N8 MoE [16, 2048, 512] active=8 xpe={0,1} M={1..16} fm={0,1}: "
                        "vs_f64 max=%.2e | vs_raw max=%.2e\n", worst_cpu, worst_raw);
        }
    }

    // --- 5e. Q6_K_N8 MoE Edge Cases: moe_k4 (ni=1024), tail (no=103), nb=1 (ni=256), and negative expert_ids ---
    {
        const struct MoeCase { const char* name; int n_exp; int no; int ni; } cases[] = {
            {"moe_k4",   8,  256, 1024},
            {"moe_tail", 8,  103,  512},
            {"moe_nb1",  8,  128,  256},
        };
        for (const auto& c : cases) {
            const int n_active = 4;
            const size_t exp_bytes = size_t(c.no) * size_t(c.ni / 256) * 210ULL;
            const size_t stride = ((exp_bytes + 15ULL) & ~15ULL) + 256ULL;
            const float x_scale = 0.25f / std::sqrt(float(c.ni) / 256.0f);

            std::vector<uint8_t> raw_3d(size_t(c.n_exp) * stride, 0xA5);
            for (int e = 0; e < c.n_exp; ++e) {
                auto wf = make_matrix_f32(size_t(c.no) * size_t(c.ni), 0.08f, uint32_t(1300 + c.no + e));
                auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, c.ni, c.no);
                std::memcpy(raw_3d.data() + size_t(e) * stride, gguf.data(), exp_bytes);
            }
            Buffer dw_raw(raw_3d.size()), dw_pl(raw_3d.size());
            dw_raw.put(raw_3d.data(), raw_3d.size());
            dw_pl.put(raw_3d.data(), raw_3d.size());
            p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, c.ni, c.no, stream, c.n_exp, stride);

            // Mix valid experts and negative sentinel (-1) experts to verify NaN-prefilled y_f32 is zeroed!
            std::vector<int32_t> eids = {-1, 0, -1, c.n_exp - 1};
            Buffer d_eids(eids.size() * sizeof(int32_t));
            d_eids.put(eids.data(), eids.size() * sizeof(int32_t));

            auto xf = make_matrix_f32(size_t(n_active) * 8ULL * size_t(c.ni), x_scale, uint32_t(1400 + c.ni));
            auto xh = f32_to_f16_vec(xf);
            auto x_f64 = f16_to_f64_vec(xh);
            Buffer dx(xh.size() * sizeof(uint16_t));
            dx.put(xh.data(), xh.size() * sizeof(uint16_t));

            const size_t y_cap = size_t(n_active) * 8ULL * size_t(c.no);
            std::vector<float> nan_fill(y_cap, std::numeric_limits<float>::quiet_NaN());
            Buffer dy_raw(y_cap * sizeof(float)), dy_pl(y_cap * sizeof(float));

            int c_bad = 0;
            for (int m : {1, 5, 8}) {
                dy_raw.put(nan_fill.data(), y_cap * sizeof(float));
                dy_pl.put(nan_fill.data(), y_cap * sizeof(float));
                p::raw_ggml_q6_k_moe_gemm_f16_ref(dw_raw.ptr, stride, d_eids.as<int32_t>(), n_active,
                                                  dx.ptr, dy_raw.as(), c.ni, c.no, m, stream, false, true);
                p::planar_q6_n8_moe_gemm_f16(dw_pl.ptr, stride, d_eids.as<int32_t>(), n_active,
                                             dx.ptr, dy_pl.as(), c.ni, c.no, m, stream, false, true);
                ck(g::stream_synchronize(stream));

                const size_t total_el = size_t(n_active) * size_t(m) * size_t(c.no);
                auto y_raw = dy_raw.read<float>(total_el);
                auto y_pl = dy_pl.read<float>(total_el);

                for (int e_idx = 0; e_idx < n_active; ++e_idx) {
                    const size_t off = size_t(e_idx) * size_t(m) * size_t(c.no);
                    const size_t len = size_t(m) * size_t(c.no);
                    if (eids[size_t(e_idx)] < 0) {
                        for (size_t i = 0; i < len; ++i) {
                            if (y_pl[off + i] != 0.0f || std::isnan(y_pl[off + i]) ||
                                y_raw[off + i] != 0.0f || std::isnan(y_raw[off + i])) {
                                std::printf("FAIL %s neg_eid M=%d slot=%d idx=%zu: pl=%g raw=%g\n",
                                            c.name, m, e_idx, i, y_pl[off + i], y_raw[off + i]);
                                ++c_bad;
                                break;
                            }
                        }
                    } else {
                        const int eid = eids[size_t(e_idx)];
                        const size_t x_off = size_t(e_idx) * size_t(m) * size_t(c.ni);
                        std::vector<double> xe(x_f64.begin() + ptrdiff_t(x_off),
                                               x_f64.begin() + ptrdiff_t(x_off + size_t(m) * size_t(c.ni)));
                        auto y_cpu = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, raw_3d.data() + size_t(eid) * stride,
                                                      xe, c.ni, c.no, m);
                        std::vector<float> pl_s(y_pl.begin() + ptrdiff_t(off), y_pl.begin() + ptrdiff_t(off + len));
                        std::vector<float> raw_s(y_raw.begin() + ptrdiff_t(off), y_raw.begin() + ptrdiff_t(off + len));
                        char lbl[128];
                        std::snprintf(lbl, sizeof lbl, "Q6_K_N8 %s e=%d M=%d vs FP64", c.name, eid, m);
                        c_bad += check_err(compute_err(pl_s, y_cpu), lbl);
                        std::snprintf(lbl, sizeof lbl, "Q6_K_N8 %s e=%d M=%d vs raw", c.name, eid, m);
                        c_bad += check_err(compute_err(pl_s, raw_s), lbl);
                    }
                }
            }
            bad += c_bad;
            if (c_bad == 0) {
                std::printf("PASS Q6_K_N8 %-9s [%d, %3d, %4d] incl. neg_eid=-1 NaN->0.0f M={1,5,8}\n",
                            c.name, c.n_exp, c.no, c.ni);
            }
        }
    }

    return bad;
}

// =================================================================================================
// Unit Test 6: Extreme-Scale Q6_K FP32 Intermediate Check (d = 600.0h, sc = 127, q = 32 -> finite 0.0f)
// =================================================================================================
int test_q6_extreme_scale(g::Stream stream) {
    int bad = 0;
    const int no = 16, ni = 256;
    const size_t bytes = size_t(no) * 210ULL;
    std::vector<uint8_t> gguf(bytes, 0);
    const uint16_t d_bits = ggml_fp32_to_fp16(600.0f);
    for (int r = 0; r < no; ++r) {
        uint8_t* bl = gguf.data() + size_t(r) * 210ULL;
        std::memset(bl, 0x00, 128);       // ql = 0 -> low4 = 0
        std::memset(bl + 128, 0xAA, 64);  // qh = 0b10101010 -> hi2 = 2 -> q6 = 32 -> (32 - 32) = 0
        std::memset(bl + 192, 127, 16);   // sc = +127 (half(127)*600h overflows FP16, FP32 stays finite!)
        std::memcpy(bl + 208, &d_bits, 2);
    }

    Buffer dw_raw(bytes), dw_pl(bytes);
    dw_raw.put(gguf.data(), bytes);
    dw_pl.put(gguf.data(), bytes);
    p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, ni, no, stream);

    // 1. Dequant to FP16 must be exact finite 0.0h
    Buffer df16(size_t(no) * size_t(ni) * 2ULL);
    p::planar_q6_n8_dq_to_f16(dw_pl.ptr, df16.ptr, no, ni, stream);
    ck(g::stream_synchronize(stream));
    auto dq_h = df16.read<uint16_t>(size_t(no) * size_t(ni));
    for (size_t i = 0; i < dq_h.size(); ++i) {
        const float v = ggml_fp16_to_fp32(dq_h[i]);
        if (!std::isfinite(v) || v != 0.0f) {
            std::printf("FAIL extreme_scale dq_q6_k_n8 idx=%zu got=%g\n", i, v);
            ++bad;
            break;
        }
    }

    // 2. GEMV/GEMM (M=1 and M=5) with non-zero x_f16 must produce exact finite 0.0f (no 0*inf=NaN!)
    auto xf = make_matrix_f32(5ULL * size_t(ni), 1.0f, 1500u);
    auto xh = f32_to_f16_vec(xf);
    Buffer dx(xh.size() * sizeof(uint16_t));
    dx.put(xh.data(), xh.size() * sizeof(uint16_t));
    Buffer dy_raw(5ULL * size_t(no) * sizeof(float)), dy_pl(5ULL * size_t(no) * sizeof(float));
    for (int m : {1, 5}) {
        p::raw_ggml_q6_k_gemm_f16_ref(dw_raw.ptr, dx.ptr, dy_raw.as(), ni, no, m, stream, false);
        p::planar_q6_n8_gemm_f16(dw_pl.ptr, dx.ptr, dy_pl.as(), ni, no, m, stream, false);
        ck(g::stream_synchronize(stream));
        auto yr = dy_raw.read<float>(size_t(m) * size_t(no));
        auto yp = dy_pl.read<float>(size_t(m) * size_t(no));
        for (size_t i = 0; i < yp.size(); ++i) {
            if (!std::isfinite(yp[i]) || yp[i] != 0.0f || !std::isfinite(yr[i]) || yr[i] != 0.0f) {
                std::printf("FAIL extreme_scale gemm M=%d idx=%zu pl=%g raw=%g\n", m, i, yp[i], yr[i]);
                ++bad;
                break;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS extreme_scale Q6_K (d=600.0h, sc=127, q=32): dq & GEMM M={1,5} exact finite 0.0f\n");
    }
    return bad;
}

// =================================================================================================
// Unit Test 7: Single-Dispatch Split-K Inside ParallelScope + Multi-Stream Concurrent Safety
// =================================================================================================
int test_splitk_parallel_scope_and_multistream(g::Stream stream) {
    int bad = 0;
    const int no_q8 = 260, ni_q8 = 8192;
    const int no_q6 = 103, ni_q6 = 2048;

    auto wf8 = make_matrix_f32(size_t(no_q8) * size_t(ni_q8), 0.08f, 1601u);
    auto gguf8 = quantize_rows(GGML_TYPE_Q8_0, wf8, ni_q8, no_q8);
    auto xf8 = make_matrix_f32(8ULL * size_t(ni_q8), 0.25f / std::sqrt(float(ni_q8) / 256.0f), 1602u);
    auto xh8 = f32_to_f16_vec(xf8);
    auto xf8_d = f16_to_f64_vec(xh8);
    auto ref8_all = gemm_cpu_f64_ref(GGML_TYPE_Q8_0, gguf8.data(), xf8_d, ni_q8, no_q8, 8);

    auto wf6 = make_matrix_f32(size_t(no_q6) * size_t(ni_q6), 0.08f, 1603u);
    auto gguf6 = quantize_rows(GGML_TYPE_Q6_K, wf6, ni_q6, no_q6);
    auto xf6 = make_matrix_f32(8ULL * size_t(ni_q6), 0.25f / std::sqrt(float(ni_q6) / 256.0f), 1604u);
    auto xh6 = f32_to_f16_vec(xf6);
    auto xf6_d = f16_to_f64_vec(xh6);
    auto ref6_all = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, gguf6.data(), xf6_d, ni_q6, no_q6, 8);

    Buffer dw8(gguf8.size()), dw6(gguf6.size());
    dw8.put(gguf8.data(), gguf8.size());
    dw6.put(gguf6.data(), gguf6.size());
    p::repack_q8_0_to_k8_inplace_gpu(dw8.ptr, ni_q8, no_q8, stream);
    p::repack_q6_k_to_n8_inplace_gpu(dw6.ptr, ni_q6, no_q6, stream);
    ck(g::stream_synchronize(stream));

    Buffer dx8(xh8.size() * sizeof(uint16_t)), dx6(xh6.size() * sizeof(uint16_t));
    dx8.put(xh8.data(), xh8.size() * sizeof(uint16_t));
    dx6.put(xh6.data(), xh6.size() * sizeof(uint16_t));

    // (a) Inside ParallelScope(stream, true): run BOTH sk>1 GEMMs concurrently across 6 iterations (ring wrap!)
    {
        Buffer dy8_a(8ULL * size_t(no_q8) * sizeof(float)), dy6_a(8ULL * size_t(no_q6) * sizeof(float));
        int ps_bad = 0;
        for (int rep = 0; rep < 6; ++rep) {
            for (int m : {1, 8}) {
                {
                    g::metal::ParallelScope ps(stream, true);
                    p::planar_q8_k8_gemm_f16(dw8.ptr, dx8.ptr, dy8_a.as(), ni_q8, no_q8, m, stream, false);
                    p::planar_q6_n8_gemm_f16(dw6.ptr, dx6.ptr, dy6_a.as(), ni_q6, no_q6, m, stream, false);
                }
                ck(g::stream_synchronize(stream));
                const size_t n8 = size_t(m) * size_t(no_q8);
                const size_t n6 = size_t(m) * size_t(no_q6);
                std::vector<float> r8(ref8_all.begin(), ref8_all.begin() + ptrdiff_t(n8));
                std::vector<float> r6(ref6_all.begin(), ref6_all.begin() + ptrdiff_t(n6));
                ps_bad += check_err(compute_err(dy8_a.read<float>(n8), r8), "ParallelScope Split-K Q8_0_K8");
                ps_bad += check_err(compute_err(dy6_a.read<float>(n6), r6), "ParallelScope Split-K Q6_K_N8");
            }
        }
        bad += ps_bad;
        if (ps_bad == 0) {
            std::printf("PASS ParallelScope(true) Split-K [260,8192] Q8_0 + [103,2048] Q6_K M={1,8} x6 reps\n");
        }
    }

    // (b) Two independent streams running sk>1 GEMMs concurrently (un-synchronized launches -> sync both)
    {
        g::Stream sa = nullptr, sb = nullptr;
        ck(g::stream_create(&sa));
        ck(g::stream_create(&sb));
        Buffer dy8_a(8ULL * size_t(no_q8) * sizeof(float)), dy8_b(8ULL * size_t(no_q8) * sizeof(float));
        Buffer dy6_a(8ULL * size_t(no_q6) * sizeof(float)), dy6_b(8ULL * size_t(no_q6) * sizeof(float));
        int ms_bad = 0;
        for (int rep = 0; rep < 6; ++rep) {
            for (int m : {1, 8}) {
                p::planar_q8_k8_gemm_f16(dw8.ptr, dx8.ptr, dy8_a.as(), ni_q8, no_q8, m, sa, false);
                p::planar_q8_k8_gemm_f16(dw8.ptr, dx8.ptr, dy8_b.as(), ni_q8, no_q8, m, sb, false);
                p::planar_q6_n8_gemm_f16(dw6.ptr, dx6.ptr, dy6_a.as(), ni_q6, no_q6, m, sa, false);
                p::planar_q6_n8_gemm_f16(dw6.ptr, dx6.ptr, dy6_b.as(), ni_q6, no_q6, m, sb, false);
                ck(g::stream_synchronize(sa));
                ck(g::stream_synchronize(sb));
                const size_t n8 = size_t(m) * size_t(no_q8);
                const size_t n6 = size_t(m) * size_t(no_q6);
                std::vector<float> r8(ref8_all.begin(), ref8_all.begin() + ptrdiff_t(n8));
                std::vector<float> r6(ref6_all.begin(), ref6_all.begin() + ptrdiff_t(n6));
                ms_bad += check_err(compute_err(dy8_a.read<float>(n8), r8), "MultiStream A Split-K Q8_0_K8");
                ms_bad += check_err(compute_err(dy8_b.read<float>(n8), r8), "MultiStream B Split-K Q8_0_K8");
                ms_bad += check_err(compute_err(dy6_a.read<float>(n6), r6), "MultiStream A Split-K Q6_K_N8");
                ms_bad += check_err(compute_err(dy6_b.read<float>(n6), r6), "MultiStream B Split-K Q6_K_N8");
            }
        }
        ck(g::stream_destroy(sa));
        ck(g::stream_destroy(sb));
        bad += ms_bad;
        if (ms_bad == 0) {
            std::printf("PASS MultiStream concurrent Split-K (2 streams, Q8_0_K8 + Q6_K_N8, M={1,8} x6 reps)\n");
        }
    }

    return bad;
}

// =================================================================================================
// Unit Test 8: Apple10 Metal 4 Pipeline Compile Verification (16 kernels x {Safe, Fast} on macOS 26+)
// =================================================================================================
int test_a10_pipeline_compile() {
    std::string err;
    const bool ok = p::metal_detail::verify_planar_pack_a10_pipelines_compile(&err);
    if (!ok) {
        std::printf("FAIL a10_pipeline_compile: %s\n", err.c_str());
        return 1;
    }
    if (!err.empty()) {
        std::printf("PASS a10_pipeline_compile: %s\n", err.c_str());
    } else {
        std::printf("PASS a10_pipeline_compile: all 16 poly_repack_a10 pipelines compiled (Safe + Fast)\n");
    }
    return 0;
}

// =================================================================================================
// Benchmark Mode (--bench): Repack Throughput + SLC-Cold (>= 160 MiB) A/B Table for Gate #1
// =================================================================================================

// Fast generator for large benchmark weight buffers: quantizes `tile_rows` genuine GGML rows once,
// then tiles them into a target device buffer via host_view (avoids materializing GBs of FP32!).
void fill_bench_quant_buffer(void* dev_ptr, ggml_type t, int ni, int no, int n_exp, size_t stride,
                             uint32_t seed) {
    const int tile_rows = std::min(no, 256);
    auto wf = make_matrix_f32(size_t(tile_rows) * size_t(ni), 0.08f, seed);
    auto tile = quantize_rows(t, wf, ni, tile_rows);
    const size_t row_bytes = (t == GGML_TYPE_Q8_0) ? (size_t(ni / 32) * 34ULL) : (size_t(ni / 256) * 210ULL);
    const size_t tile_bytes = size_t(tile_rows) * row_bytes;

    uint8_t* dst = static_cast<uint8_t*>(g::host_view(dev_ptr));
    if (!dst) throw std::runtime_error("fill_bench_quant_buffer: no host_view");
    for (int e = 0; e < n_exp; ++e) {
        uint8_t* edst = dst + size_t(e) * stride;
        int r = 0;
        while (r < no) {
            const int chunk = std::min(tile_rows, no - r);
            // Rotate starting row by expert id so experts differ slightly while staying valid blocks.
            const int src_r0 = (e * 17) % tile_rows;
            const int first = std::min(chunk, tile_rows - src_r0);
            std::memcpy(edst + size_t(r) * row_bytes, tile.data() + size_t(src_r0) * row_bytes,
                        size_t(first) * row_bytes);
            if (first < chunk) {
                std::memcpy(edst + size_t(r + first) * row_bytes, tile.data(),
                            size_t(chunk - first) * row_bytes);
            }
            r += chunk;
        }
        (void)tile_bytes;
    }
}

void run_benchmarks(g::Stream stream, bool fast_math) {
    const auto& topo = p::metal_detail::hw_topo();
    const bool a10 = p::metal_planar_pack_a10_available();
    std::printf("\n=== Planar Repack & SLC-Cold Microbenchmark ===\n");
    std::printf("Device: %s (gpu_cores=%d, is_apple10=%d, a10_matmul2d=%d, fast_math=%d)\n\n",
                topo.device_name.c_str(), topo.gpu_cores, int(topo.is_apple10), int(a10), int(fast_math));

    // ---- Part A: In-Place GPU Repack Throughput ----
    std::printf("--- Part A: Load-Time In-Place GPU Repack (0 B Extra VRAM) ---\n");
    std::printf("%-30s %10s %10s %12s %12s %14s\n",
                "Tensor", "Size(MiB)", "Time(ms)", "RW_BW(GB/s)", "Log_BW(GB/s)", "Proj_7.2GiB(ms)");

    auto bench_repack_q6 = [&](const char* label, int n_exp, int no, int ni) {
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
        const size_t total_bytes = size_t(n_exp) * exp_bytes;
        Buffer dev(total_bytes);
        fill_bench_quant_buffer(dev.ptr, GGML_TYPE_Q6_K, ni, no, n_exp, exp_bytes, 42u);
        // Warmup pipeline compilation on a tiny separate buffer so first-time JIT isn't counted.
        {
            Buffer warm(size_t(8) * size_t(ni / 256) * 210ULL);
            p::repack_q6_k_to_n8_inplace_gpu(warm.ptr, ni, 8, stream);
            ck(g::stream_synchronize(stream));
        }
        // Measure 3 runs (re-seeding only isn't needed for memory traffic timing; GPU reads/writes identical bytes).
        double best_ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::stream_synchronize(stream));
            const auto t0 = Clock::now();
            p::repack_q6_k_to_n8_inplace_gpu(dev.ptr, ni, no, stream, n_exp, exp_bytes);
            ck(g::stream_synchronize(stream));
            const auto t1 = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best_ms = std::min(best_ms, ms);
        }
        const double mib = double(total_bytes) / (1024.0 * 1024.0);
        const double sec = best_ms * 1e-3;
        const double log_gbs = (double(total_bytes) / sec) / 1e9;
        const double rw_gbs = 2.0 * log_gbs;
        const double proj_7_2_ms = (7.2 * 1024.0 * 1024.0 * 1024.0) / (double(total_bytes) / sec) * 1e3;
        std::printf("%-30s %10.2f %10.3f %12.1f %12.1f %14.1f\n",
                    label, mib, best_ms, rw_gbs, log_gbs, proj_7_2_ms);
    };

    auto bench_repack_q8 = [&](const char* label, int n_exp, int no, int ni) {
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 272ULL;
        const size_t total_bytes = size_t(n_exp) * exp_bytes;
        Buffer dev(total_bytes);
        fill_bench_quant_buffer(dev.ptr, GGML_TYPE_Q8_0, ni, no, n_exp, exp_bytes, 43u);
        {
            Buffer warm(size_t(8) * size_t(ni / 256) * 272ULL);
            p::repack_q8_0_to_k8_inplace_gpu(warm.ptr, ni, 8, stream);
            ck(g::stream_synchronize(stream));
        }
        double best_ms = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            ck(g::stream_synchronize(stream));
            const auto t0 = Clock::now();
            p::repack_q8_0_to_k8_inplace_gpu(dev.ptr, ni, no, stream, n_exp, exp_bytes);
            ck(g::stream_synchronize(stream));
            const auto t1 = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best_ms = std::min(best_ms, ms);
        }
        const double mib = double(total_bytes) / (1024.0 * 1024.0);
        const double sec = best_ms * 1e-3;
        const double log_gbs = (double(total_bytes) / sec) / 1e9;
        const double rw_gbs = 2.0 * log_gbs;
        const double proj_7_2_ms = (7.2 * 1024.0 * 1024.0 * 1024.0) / (double(total_bytes) / sec) * 1e3;
        std::printf("%-30s %10.2f %10.3f %12.1f %12.1f %14.1f\n",
                    label, mib, best_ms, rw_gbs, log_gbs, proj_7_2_ms);
    };

    bench_repack_q6("Q6_K [256, 2048, 512]", 256, 2048, 512);
    bench_repack_q6("Q6_K [248320, 2048]",     1, 248320, 2048);
    bench_repack_q8("Q8_0 [7, 12288, 2048]",   7, 12288, 2048);

    // ---- Part B: SLC-Cold (>= 160 MiB) A/B GEMV/GEMM Table ----
    std::printf("\n--- Part B: SLC-Cold (>= 160 MiB Rotated Pool) Raw GGML vs Planar A/B ---\n");
    std::printf("%-30s %3s %10s %10s %10s %10s %8s %10s\n",
                "Shape", "M", "raw_us", "planar_us", "raw_GB/s", "pl_GB/s", "speedup", "max_abs");

    const int bench_ms[] = {1, 5, 8, 16};
    constexpr size_t kMinPoolBytes = 160ULL << 20;  // >= 160 MiB to exceed 96 MiB M5 Ultra SLC

    // 1. routed_moe_dn [256, 2048, 512] Q6_K (8 active experts/iter, 210 MiB buffer)
    {
        const int n_exp = 256, no = 2048, ni = 512, n_active = 8;
        const size_t exp_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
        const size_t total_bytes = size_t(n_exp) * exp_bytes;
        Buffer dw_raw(total_bytes), dw_pl(total_bytes);
        fill_bench_quant_buffer(dw_raw.ptr, GGML_TYPE_Q6_K, ni, no, n_exp, exp_bytes, 101u);
        std::memcpy(g::host_view(dw_pl.ptr), g::host_view(dw_raw.ptr), total_bytes);
        p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, ni, no, stream, n_exp, exp_bytes);
        ck(g::stream_synchronize(stream));

        const int n_sets = n_exp / n_active;  // 32 disjoint expert sets
        std::vector<int32_t> all_eids(static_cast<size_t>(n_exp));
        for (int i = 0; i < n_exp; ++i) all_eids[size_t(i)] = i;
        Buffer d_eids(all_eids.size() * sizeof(int32_t));
        d_eids.put(all_eids.data(), all_eids.size() * sizeof(int32_t));

        auto xf = make_matrix_f32(size_t(n_active) * 16ULL * size_t(ni), 0.1f, 102u);
        auto xh = f32_to_f16_vec(xf);
        Buffer dx(xh.size() * sizeof(uint16_t));
        dx.put(xh.data(), xh.size() * sizeof(uint16_t));
        Buffer dy_raw(size_t(n_active) * 16ULL * size_t(no) * sizeof(float));
        Buffer dy_pl(size_t(n_active) * 16ULL * size_t(no) * sizeof(float));

        for (int m : bench_ms) {
            // Parity check on set 0
            p::raw_ggml_q6_k_moe_gemm_f16_ref(dw_raw.ptr, exp_bytes, d_eids.as<int32_t>(), n_active,
                                              dx.ptr, dy_raw.as(), ni, no, m, stream, fast_math, true);
            p::planar_q6_n8_moe_gemm_f16(dw_pl.ptr, exp_bytes, d_eids.as<int32_t>(), n_active,
                                         dx.ptr, dy_pl.as(), ni, no, m, stream, fast_math, true);
            ck(g::stream_synchronize(stream));
            const size_t n_el = size_t(n_active) * size_t(m) * size_t(no);
            const auto err = compute_err(dy_pl.read<float>(n_el), dy_raw.read<float>(n_el));

            const int warm = 8;
            const int iters = 128;
            for (int i = 0; i < warm; ++i) {
                const int32_t* ids = d_eids.as<int32_t>() + (i % n_sets) * n_active;
                p::raw_ggml_q6_k_moe_gemm_f16_ref(dw_raw.ptr, exp_bytes, ids, n_active,
                                                  dx.ptr, dy_raw.as(), ni, no, m, stream, fast_math, true);
            }
            ck(g::stream_synchronize(stream));
            const auto tr0 = Clock::now();
            for (int i = 0; i < iters; ++i) {
                const int32_t* ids = d_eids.as<int32_t>() + ((warm + i) % n_sets) * n_active;
                p::raw_ggml_q6_k_moe_gemm_f16_ref(dw_raw.ptr, exp_bytes, ids, n_active,
                                                  dx.ptr, dy_raw.as(), ni, no, m, stream, fast_math, true);
            }
            ck(g::stream_synchronize(stream));
            const double raw_us = std::chrono::duration<double, std::micro>(Clock::now() - tr0).count() / iters;

            for (int i = 0; i < warm; ++i) {
                const int32_t* ids = d_eids.as<int32_t>() + (i % n_sets) * n_active;
                p::planar_q6_n8_moe_gemm_f16(dw_pl.ptr, exp_bytes, ids, n_active,
                                             dx.ptr, dy_pl.as(), ni, no, m, stream, fast_math, true);
            }
            ck(g::stream_synchronize(stream));
            const auto tp0 = Clock::now();
            for (int i = 0; i < iters; ++i) {
                const int32_t* ids = d_eids.as<int32_t>() + ((warm + i) % n_sets) * n_active;
                p::planar_q6_n8_moe_gemm_f16(dw_pl.ptr, exp_bytes, ids, n_active,
                                             dx.ptr, dy_pl.as(), ni, no, m, stream, fast_math, true);
            }
            ck(g::stream_synchronize(stream));
            const double pl_us = std::chrono::duration<double, std::micro>(Clock::now() - tp0).count() / iters;

            const double eff_bytes = double(n_active) * double(exp_bytes)
                                   + double(n_active) * double(m) * double(ni) * 2.0
                                   + double(n_active) * double(m) * double(no) * 4.0;
            const double raw_gbs = (eff_bytes / (raw_us * 1e-6)) / 1e9;
            const double pl_gbs = (eff_bytes / (pl_us * 1e-6)) / 1e9;
            std::printf("%-30s %3d %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e\n",
                        "moe_dn Q6_K [256,2048,512]x8", m, raw_us, pl_us, raw_gbs, pl_gbs,
                        raw_us / pl_us, err.max_abs);
        }
    }

    // 2. Dense Q6_K & Q8_0 rotated pools (>= 160 MiB each)
    auto bench_dense_pool = [&](const char* label, ggml_type t, int no, int ni, int iters) {
        const size_t row_bytes = (t == GGML_TYPE_Q8_0) ? (size_t(ni / 32) * 34ULL) : (size_t(ni / 256) * 210ULL);
        const size_t mat_bytes = size_t(no) * row_bytes;
        const size_t stride = (mat_bytes + 15ULL) & ~15ULL;
        const int n_slots = std::max(1, int((kMinPoolBytes + stride - 1ULL) / stride));
        const size_t pool_bytes = size_t(n_slots) * stride;

        Buffer dw_raw(pool_bytes), dw_pl(pool_bytes);
        fill_bench_quant_buffer(dw_raw.ptr, t, ni, no, n_slots, stride, uint32_t(200 + no));
        std::memcpy(g::host_view(dw_pl.ptr), g::host_view(dw_raw.ptr), pool_bytes);
        if (t == GGML_TYPE_Q8_0) {
            p::repack_q8_0_to_k8_inplace_gpu(dw_pl.ptr, ni, no, stream, n_slots, stride);
        } else {
            p::repack_q6_k_to_n8_inplace_gpu(dw_pl.ptr, ni, no, stream, n_slots, stride);
        }
        ck(g::stream_synchronize(stream));

        auto xf = make_matrix_f32(16ULL * size_t(ni), 0.1f / std::sqrt(float(ni) / 256.0f), uint32_t(300 + ni));
        auto xh = f32_to_f16_vec(xf);
        Buffer dx(xh.size() * sizeof(uint16_t));
        dx.put(xh.data(), xh.size() * sizeof(uint16_t));
        Buffer dy_raw(16ULL * size_t(no) * sizeof(float));
        Buffer dy_pl(16ULL * size_t(no) * sizeof(float));

        auto run_raw = [&](int slot, int m) {
            const void* w = static_cast<const uint8_t*>(dw_raw.ptr) + size_t(slot) * stride;
            if (t == GGML_TYPE_Q8_0) {
                p::raw_ggml_q8_0_gemm_f16_ref(w, dx.ptr, dy_raw.as(), ni, no, m, stream, fast_math);
            } else {
                p::raw_ggml_q6_k_gemm_f16_ref(w, dx.ptr, dy_raw.as(), ni, no, m, stream, fast_math);
            }
        };
        auto run_pl = [&](int slot, int m) {
            const void* w = static_cast<const uint8_t*>(dw_pl.ptr) + size_t(slot) * stride;
            if (t == GGML_TYPE_Q8_0) {
                p::planar_q8_k8_gemm_f16(w, dx.ptr, dy_pl.as(), ni, no, m, stream, fast_math);
            } else {
                p::planar_q6_n8_gemm_f16(w, dx.ptr, dy_pl.as(), ni, no, m, stream, fast_math);
            }
        };

        for (int m : bench_ms) {
            run_raw(0, m);
            run_pl(0, m);
            ck(g::stream_synchronize(stream));
            const size_t n_el = size_t(m) * size_t(no);
            const auto err = compute_err(dy_pl.read<float>(n_el), dy_raw.read<float>(n_el));

            const int warm = std::min(8, n_slots);
            for (int i = 0; i < warm; ++i) run_raw(i % n_slots, m);
            ck(g::stream_synchronize(stream));
            const auto tr0 = Clock::now();
            for (int i = 0; i < iters; ++i) run_raw((warm + i) % n_slots, m);
            ck(g::stream_synchronize(stream));
            const double raw_us = std::chrono::duration<double, std::micro>(Clock::now() - tr0).count() / iters;

            for (int i = 0; i < warm; ++i) run_pl(i % n_slots, m);
            ck(g::stream_synchronize(stream));
            const auto tp0 = Clock::now();
            for (int i = 0; i < iters; ++i) run_pl((warm + i) % n_slots, m);
            ck(g::stream_synchronize(stream));
            const double pl_us = std::chrono::duration<double, std::micro>(Clock::now() - tp0).count() / iters;

            const double eff_bytes = double(mat_bytes)
                                   + double(m) * double(ni) * 2.0
                                   + double(m) * double(no) * 4.0;
            const double raw_gbs = (eff_bytes / (raw_us * 1e-6)) / 1e9;
            const double pl_gbs = (eff_bytes / (pl_us * 1e-6)) / 1e9;
            std::printf("%-30s %3d %10.1f %10.1f %10.1f %10.1f %7.2fx %10.2e\n",
                        label, m, raw_us, pl_us, raw_gbs, pl_gbs, raw_us / pl_us, err.max_abs);
        }
    };

    bench_dense_pool("output Q6_K [248320, 2048]",  GGML_TYPE_Q6_K, 248320, 2048,  20);
    bench_dense_pool("dense Q8_0 [4096, 2048]",    GGML_TYPE_Q8_0,   4096, 2048, 120);
    bench_dense_pool("wqkv_gate Q8_0 [12288,2048]", GGML_TYPE_Q8_0, 12288, 2048,  80);
    bench_dense_pool("gr_down_inj Q8_0 [260,8192]", GGML_TYPE_Q8_0,   260, 8192, 200);
    bench_dense_pool("gr_up Q8_0 [8192, 256]",     GGML_TYPE_Q8_0,   8192,  256, 200);
}

// =================================================================================================
// Unit Test 8: Step P1 Parity (moe_a10_dn_n8, ids_q8_1, TM=32 head)
// =================================================================================================
int test_planar_q6_n8_p1_parity(g::Stream stream) {
    int bad = 0;
    const bool has_a10 = p::metal_planar_pack_a10_available();

    // 8a. planar_q6_n8_gemm_f16 & f32 rows = 17..32 (TM=32 on Apple10, GEMV fallback elsewhere)
    for (const auto& s : std::vector<std::pair<int, int>>{{256, 512}, {263, 512}, {256, 2048}}) {
        const int no = s.first, ni = s.second;
        auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.15f, uint32_t(no * 37 + ni));
        auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
        auto n8 = gguf;
        p::repack_q6_k_to_n8_inplace_cpu(n8.data(), ni, no);
        Buffer dw_n8(n8.size());
        dw_n8.put(n8.data(), n8.size());

        std::vector<int32_t> row_ids(128);
        for (int i = 0; i < 128; ++i) row_ids[size_t(i)] = (i * 19 + 3) % no;
        Buffer d_ids(row_ids.size() * sizeof(int32_t));
        d_ids.put(row_ids.data(), row_ids.size() * sizeof(int32_t));

        for (int rows : {17, 24, 31, 32}) {
            auto xf = make_matrix_f32(size_t(rows) * size_t(ni), 0.5f, uint32_t(700 + rows * 7 + no));
            auto xh = f32_to_f16_vec(xf);
            auto x_f64 = f16_to_f64_vec(xh);
            Buffer dx(xh.size() * sizeof(uint16_t));
            dx.put(xh.data(), xh.size() * sizeof(uint16_t));
            Buffer dxf(xf.size() * sizeof(float));
            dxf.put(xf.data(), xf.size() * sizeof(float));

            auto ref = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, gguf.data(), x_f64, ni, no, rows);
            Buffer dy(size_t(rows) * size_t(no) * sizeof(float));
            p::planar_q6_n8_gemm_f16(dw_n8.ptr, dx.ptr, dy.as(), ni, no, rows, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "p1 tm32 f16 Q6_K_N8 [%d,%d] m=%d", no, ni, rows);
            bad += check_err(compute_err(dy.read<float>(ref.size()), ref), lbl, 5e-2, 3e-3);

            auto ref_idx = gemm_cpu_f64_ref(GGML_TYPE_Q6_K, gguf.data(), x_f64, ni, int(row_ids.size()), rows, row_ids.data());
            Buffer dyi(size_t(rows) * row_ids.size() * sizeof(float));
            p::planar_q6_n8_gemm_f16_indexed(dw_n8.ptr, d_ids.as<int32_t>(), int(row_ids.size()), no,
                                              dx.ptr, dyi.as(), ni, rows, stream, false);
            ck(g::stream_synchronize(stream));
            std::snprintf(lbl, sizeof lbl, "p1 tm32 idx f16 Q6_K_N8 [%zu/%d,%d] m=%d", row_ids.size(), no, ni, rows);
            bad += check_err(compute_err(dyi.read<float>(ref_idx.size()), ref_idx), lbl, 5e-2, 3e-3);

            if (rows == 17 || rows == 32) {
                p::planar_q6_n8_gemm_f32(dw_n8.ptr, dxf.as(), dy.as(), ni, no, rows, stream, false);
                ck(g::stream_synchronize(stream));
                std::snprintf(lbl, sizeof lbl, "p1 f32 wrapper Q6_K_N8 [%d,%d] m=%d", no, ni, rows);
                bad += check_err(compute_err(dy.read<float>(ref.size()), ref), lbl, 5e-2, 3e-3);
            }
        }
    }
    std::printf("DONE p1 tm32/f32 Q6_K_N8 parity (a10=%d)\n", int(has_a10));

    // 8b. planar_q6_n8_ids_q8_1 vs raw native_mmvq_ids (M=1..3, includes eid=-1 & tail stripe no=263)
    for (int no : {256, 263}) {
        const int ni = 512, n_exp = 6, n_used = 8;
        const size_t d_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
        const size_t gu2_off = 4096ULL;
        const size_t slot_bytes = (gu2_off + d_bytes + 15ULL) & ~15ULL;
        std::vector<uint8_t> raw_slots(size_t(n_exp) * slot_bytes, 0x33);
        std::vector<uint8_t> n8_slots = raw_slots;
        for (int e = 0; e < n_exp; ++e) {
            auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.18f, uint32_t(900 + e * 17 + no));
            auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
            std::memcpy(raw_slots.data() + size_t(e) * slot_bytes + gu2_off, gguf.data(), d_bytes);
            auto n8 = gguf;
            p::repack_q6_k_to_n8_inplace_cpu(n8.data(), ni, no);
            std::memcpy(n8_slots.data() + size_t(e) * slot_bytes + gu2_off, n8.data(), d_bytes);
        }
        Buffer d_raw(raw_slots.size()), d_n8(n8_slots.size());
        d_raw.put(raw_slots.data(), raw_slots.size());
        d_n8.put(n8_slots.data(), n8_slots.size());
        const size_t n_exp_sz = static_cast<size_t>(n_exp);
        std::vector<const void*> h_raw_tbl(n_exp_sz), h_n8_tbl(n_exp_sz);
        for (int e = 0; e < n_exp; ++e) {
            h_raw_tbl[size_t(e)] = static_cast<const uint8_t*>(d_raw.ptr) + size_t(e) * slot_bytes;
            h_n8_tbl[size_t(e)]  = static_cast<const uint8_t*>(d_n8.ptr) + size_t(e) * slot_bytes;
        }
        Buffer d_raw_tbl(h_raw_tbl.size() * sizeof(void*)), d_n8_tbl(h_n8_tbl.size() * sizeof(void*));
        d_raw_tbl.put(h_raw_tbl.data(), h_raw_tbl.size() * sizeof(void*));
        d_n8_tbl.put(h_n8_tbl.data(), h_n8_tbl.size() * sizeof(void*));

        for (int m_tok : {1, 2, 3}) {
            const int count = m_tok * n_used;
            const size_t n_ids = static_cast<size_t>(count);
            std::vector<int32_t> ids(n_ids);
            for (int i = 0; i < count; ++i) ids[size_t(i)] = (i == 5) ? -1 : ((i * 5 + m_tok) % n_exp);
            Buffer d_ids(ids.size() * sizeof(int32_t));
            d_ids.put(ids.data(), ids.size() * sizeof(int32_t));

            auto xf = make_matrix_f32(size_t(count) * size_t(ni), 0.4f, uint32_t(1200 + count + no));
            Buffer d_xf(xf.size() * sizeof(float));
            d_xf.put(xf.data(), xf.size() * sizeof(float));
            const size_t x_stride = k::native_q8_1_bytes(ni);
            Buffer d_xq(x_stride * size_t(count));
            k::native_quantize_q8_1(d_xf.as(), d_xq.ptr, ni * count, 1, stream);

            Buffer d_y_ref(size_t(count) * size_t(no) * sizeof(float));
            Buffer d_y_n8(size_t(count) * size_t(no) * sizeof(float));
            // Zero d_y_ref because poly_mul_q6_K_k1_fast skips eid < 0 without writing; fill d_y_n8 with sentinel
            // to prove poly_mul_q6_k_n8_ids_q8_1 explicitly writes 0.0f for eid == -1.
            std::vector<float> zeros(size_t(count) * size_t(no), 0.0f);
            std::vector<float> sent(size_t(count) * size_t(no), -99.0f);
            d_y_ref.put(zeros.data(), zeros.size() * sizeof(float));
            d_y_n8.put(sent.data(), sent.size() * sizeof(float));
            const k::MmvqIds args{
                static_cast<const void* const*>(d_raw_tbl.ptr), d_ids.as<int32_t>(), gu2_off,
                d_xq.ptr, x_stride, 1, d_y_ref.as(), size_t(no), /*lanes=*/false, nullptr, false};
            k::native_mmvq_ids(GGML_TYPE_Q6_K, args, count, ni, no, stream);
            p::planar_q6_n8_ids_q8_1(static_cast<const void* const*>(d_n8_tbl.ptr), d_ids.as<int32_t>(), gu2_off,
                                     d_xq.ptr, x_stride, 1, d_y_n8.as(), size_t(no), count, ni, no, stream, false);
            ck(g::stream_synchronize(stream));
            char lbl[128];
            std::snprintf(lbl, sizeof lbl, "p1 ids_q8_1 Q6_K_N8 [%d,%d] M=%d", no, ni, m_tok);
            bad += check_err(compute_err(d_y_n8.read<float>(size_t(count) * size_t(no)),
                                         d_y_ref.read<float>(size_t(count) * size_t(no))), lbl, 2e-2, 3e-3);
        }
    }
    std::printf("DONE p1 ids_q8_1 Q6_K_N8 parity\n");

    // 8c. moe_a10_down_planar Q6_K_N8 (Apple10 only)
    if (has_a10) {
        struct A10OverrideGuard {
            A10OverrideGuard() {
                p::metal_dense_a10_set_override(1);
            }
            ~A10OverrideGuard() {
                p::metal_dense_a10_set_override(-1);
            }
        } ov;

        // 8c-1: moe_a10_down_wide_raw (wide=16/32/64) with forced groups m={1, 2, 17, 32}
        {
            const int ni = 512, no = 2048, n_exp = 8, n_used = 8;
            const size_t d_bytes = size_t(no) * size_t(ni / 256) * 210ULL;
            const size_t gu2_off = 4096ULL;
            const size_t slot_bytes = (gu2_off + d_bytes + 15ULL) & ~15ULL;
            std::vector<uint8_t> raw_slots(size_t(n_exp) * slot_bytes, 0);
            std::vector<uint8_t> n8_slots(size_t(n_exp) * slot_bytes, 0);
            for (int e = 0; e < n_exp; ++e) {
                auto wf = make_matrix_f32(size_t(no) * size_t(ni), 0.12f, uint32_t(2000 + e * 31));
                auto gguf = quantize_rows(GGML_TYPE_Q6_K, wf, ni, no);
                std::memcpy(raw_slots.data() + size_t(e) * slot_bytes + gu2_off, gguf.data(), d_bytes);
                auto n8 = gguf;
                p::repack_q6_k_to_n8_inplace_cpu(n8.data(), ni, no);
                std::memcpy(n8_slots.data() + size_t(e) * slot_bytes + gu2_off, n8.data(), d_bytes);
            }
            Buffer d_raw(raw_slots.size()), d_n8(n8_slots.size());
            d_raw.put(raw_slots.data(), raw_slots.size());
            d_n8.put(n8_slots.data(), n8_slots.size());
            const size_t n_exp_sz = static_cast<size_t>(n_exp);
            std::vector<const void*> h_raw_tbl(n_exp_sz), h_n8_tbl(n_exp_sz);
            for (int e = 0; e < n_exp; ++e) {
                h_raw_tbl[size_t(e)] = static_cast<const uint8_t*>(d_raw.ptr) + size_t(e) * slot_bytes;
                h_n8_tbl[size_t(e)]  = static_cast<const uint8_t*>(d_n8.ptr) + size_t(e) * slot_bytes;
            }
            Buffer d_raw_tbl(h_raw_tbl.size() * sizeof(void*)), d_n8_tbl(h_n8_tbl.size() * sizeof(void*));
            d_raw_tbl.put(h_raw_tbl.data(), h_raw_tbl.size() * sizeof(void*));
            d_n8_tbl.put(h_n8_tbl.data(), h_n8_tbl.size() * sizeof(void*));

            for (int m_tok : {4, 8, 16, 32}) {
                const int count = m_tok * n_used;
                const size_t n_ids = static_cast<size_t>(count);
                std::vector<int32_t> ids(n_ids);
                // Force varied group sizes explicitly covering m=1, m=2, m=17, m=32.
                for (int i = 0; i < count; ++i) {
                    if (m_tok == 4)       ids[size_t(i)] = (i < 17) ? 0 : ((i < 19) ? 1 : ((i == 19) ? 2 : (3 + ((i - 20) % 4))));
                    else if (m_tok == 8)  ids[size_t(i)] = (i < 32) ? 0 : ((i < 49) ? 1 : ((i < 51) ? 2 : ((i == 51) ? 3 : 4)));
                    else                  ids[size_t(i)] = (i % 7 == 0) ? 0 : ((i % 7 == 1) ? 1 : (i % n_exp));
                }
                Buffer d_ids(ids.size() * sizeof(int32_t));
                d_ids.put(ids.data(), ids.size() * sizeof(int32_t));
                Buffer d_grp(k::kMmvqIdsGroupBytes);
                p::metal_detail::moe_a10_group_sort_desc_raw(d_ids.as<int32_t>(), count, d_grp.ptr, stream);

                auto mid_f = make_matrix_f32(size_t(count) * size_t(ni), 0.35f, uint32_t(3000 + m_tok));
                auto mid_h = f32_to_f16_vec(mid_f);
                Buffer d_mid(mid_h.size() * sizeof(uint16_t));
                d_mid.put(mid_h.data(), mid_h.size() * sizeof(uint16_t));
                Buffer d_ref(size_t(count) * size_t(no) * sizeof(float));
                Buffer d_got(size_t(count) * size_t(no) * sizeof(float));
                for (int wide : {16, 32, 64}) {
                    const bool ok_ref = p::metal_detail::moe_a10_down_wide_raw(
                        GGML_TYPE_Q6_K, static_cast<const void* const*>(d_raw_tbl.ptr), gu2_off,
                        d_grp.ptr, d_mid.ptr, d_ref.as(), ni, no, count, n_used, wide, stream, false);
                    const bool ok_got = p::metal_detail::moe_a10_down_wide_raw(
                        GGML_TYPE_Q6_K, static_cast<const void* const*>(d_n8_tbl.ptr), gu2_off,
                        d_grp.ptr, d_mid.ptr, d_got.as(), ni, no, count, n_used, wide, stream, true);
                    ck(g::stream_synchronize(stream));
                    if (!ok_ref || !ok_got) {
                        std::printf("FAIL p1 moe_a10_dn_n8 M=%d wide=%d ok_ref=%d ok_got=%d\n",
                                    m_tok, wide, int(ok_ref), int(ok_got));
                        ++bad;
                        continue;
                    }
                    char lbl[128];
                    std::snprintf(lbl, sizeof lbl, "p1 moe_a10_dn_n8 M=%d wide=%d", m_tok, wide);
                    bad += check_err(compute_err(d_got.read<float>(size_t(count) * size_t(no)),
                                                 d_ref.read<float>(size_t(count) * size_t(no))), lbl, 2e-2, 3e-3);
                }
            }
            std::printf("DONE p1 moe_a10_dn_n8 parity\n");
        }
    } else {
        std::printf("[INFO] Skipping Apple10-only p1 moe_a10_dn_n8 parity test\n");
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool fast_math = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--fast-math") == 0) fast_math = true;
    }

    g::metal::set_optimize(true);
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    if (do_bench) {
        run_benchmarks(stream, fast_math);
        ck(g::stream_destroy(stream));
        return 0;
    }

    if (!p::metal_planar_pack_a10_available()) {
        std::printf("[INFO] Non-Apple10 host: ran non-MPP fallback path; Apple10 matmul2d will run on Apple10\n");
    } else {
        std::printf("[INFO] Apple10 host: running native MPP matmul2d<16, 16, 32> COOP_K4 path\n");
    }

    int bad = 0;
    // Run zero-extra-VRAM proof BEFORE Split-K GEMM lazily allocates its per-stream scratch.
    bad += test_zero_extra_vram(stream);
    bad += test_repack_bit_exact(stream);
    bad += test_registry_and_guards();
    bad += test_dq_to_f16_parity(stream);
    bad += test_gemm_parity(stream);
    bad += test_q6_extreme_scale(stream);
    bad += test_splitk_parallel_scope_and_multistream(stream);
    bad += test_a10_pipeline_compile();
    bad += test_planar_q6_n8_p1_parity(stream);

    ck(g::stream_destroy(stream));
    std::printf("\npoly_planar_repack_bench: %s (%d failures)\n", bad == 0 ? "ALL PASS" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
