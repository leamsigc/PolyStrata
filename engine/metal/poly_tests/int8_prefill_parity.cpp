#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "../src/poly/quantized.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;

namespace {

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<float> rand_values(size_t n, float scale, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        const float u0 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        const float u1 = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
        v[i] = scale * (u0 + u1 - 1.0f);
    }
    return v;
}

std::vector<float> cpu_ref(const std::vector<float>& dwf, const std::vector<float>& x, int m, int n, int kk) {
    std::vector<float> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = float(_Float16(x[i]));
    std::vector<float> ref(size_t(m) * size_t(n));
    for (int r = 0; r < m; ++r) {
        const float* xr = xh.data() + size_t(r) * size_t(kk);
        for (int o = 0; o < n; ++o) {
            const float* wo = dwf.data() + size_t(o) * size_t(kk);
            double sum = 0.0;
            for (int i = 0; i < kk; ++i) sum += double(wo[i]) * double(xr[i]);
            ref[size_t(r) * size_t(n) + size_t(o)] = float(sum);
        }
    }
    return ref;
}

int check_accuracy(const std::vector<float>& got, const std::vector<float>& ref, const char* label,
                   double min_cos = 0.998, double max_rel_l2 = 0.025) {
    if (got.size() != ref.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        return 1;
    }
    size_t non_finite = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++non_finite;
            continue;
        }
        const double gv = double(got[i]);
        const double rv = double(ref[i]);
        const double d = gv - rv;
        dot += gv * rv;
        ng += gv * gv;
        nr += rv * rv;
        nd += d * d;
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    const double rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    const bool ok = (non_finite == 0) && (cos_sim > min_cos) && (rel_l2 < max_rel_l2);
    std::printf("%s %s: non_finite=%zu cos=%.6f rel_l2=%.3f%% max_abs=%.4g\n",
                ok ? "PASS" : "FAIL", label, non_finite, cos_sim, rel_l2 * 100.0, max_abs);
    return ok ? 0 : 1;
}

int check_bit_exact(const std::vector<float>& got, const std::vector<float>& want, const char* label) {
    if (got.size() != want.size()) {
        std::printf("FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), want.size());
        return 1;
    }
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) ++diff;
    }
    std::printf("%s %s: %zu bit diffs\n", diff == 0 ? "PASS" : "FAIL", label, diff);
    return diff == 0 ? 0 : 1;
}

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t diffs = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

struct QuantMatrix {
    int type = 0;
    int nr = 0, nc = 0;
    std::vector<uint8_t> packed;
    std::vector<float> dwf;
};

QuantMatrix make_quant_matrix(int type, int nr, int nc, std::vector<float> wf) {
    auto gt = ggml_type(type);
    ggml_quantize_init(gt);
    const size_t wb = k::native_mmvq_weight_bytes(type, nc, nr);
    std::vector<uint8_t> packed(wb);
    std::vector<float> imp(size_t(nc), 1.0f);
    ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, nr, nc, imp.data());
    std::vector<float> dwf(wf.size());
    ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), int64_t(dwf.size()));
    return {type, nr, nc, std::move(packed), std::move(dwf)};
}

std::vector<float> run_mmq(p::Mmq& mmq, const QuantMatrix& qm, const std::vector<float>& x, int m,
                           int mode, bool force, g::Stream stream,
                           int min_n = 1, int min_k = 512, int max_k = 0) {
    Buffer dw(qm.packed.size());
    dw.put(qm.packed.data(), qm.packed.size());
    Buffer dx(x);
    Buffer qx(p::Mmq::q8_bytes(m, qm.nc));
    Buffer out(size_t(m) * size_t(qm.nr) * sizeof(float));
    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, qm.type, qm.nc, qm.nc, m, stream);
    p::metal_detail::set_dense_i8_mode(mode, force, min_n, min_k, max_k);
    mmq.mul(dw.ptr, qm.type, qm.nr, qm.nc, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), qm.nr, stream);
    ck(g::stream_synchronize(stream));
    return out.read(size_t(m) * size_t(qm.nr));
}

}  // namespace

int main() {
    int bad = 0;
    g::Stream stream = nullptr;
    ck(g::stream_create(&stream));

    g::metal::set_optimize(true);
    p::metal_detail::allow_mm_rows(true);
    if (!p::metal_detail::mm_rows(512)) {
        std::printf("SKIP poly_int8_prefill_parity: Metal 4 matmul2d unavailable on this device\n");
        g::stream_destroy(stream);
        return 0;
    }

    g::DeviceProp prop{};
    ck(g::get_device_properties(&prop, 0));
    const bool is_a10 = std::string_view(prop.gcnArchName) == "apple10";
    std::printf("Device: %s (gcnArchName=%s, is_apple10=%d)\n", prop.name, prop.gcnArchName, is_a10 ? 1 : 0);

    p::Mmq mmq;
    const std::vector<int> key_types = {8, 12, 13, 14, 23, 18, 21, 2, 20};  // Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, Q4_0, IQ4_NL

    // 1. Core shapes across ALL 9 key formats in both k256 and row modes (force=true, min_n=1, min_k=512).
    struct Shape { int m, n, k; const char* tag; };
    const std::vector<Shape> core_shapes = {
        {128, 260, 512,  "128x260x512(qwen4-tail)"},
        {129, 513, 1024, "129x513x1024(unaligned-MN)"},
        {128, 64,  4608, "128x64x4608(2pass-K>4096)"},
    };
    for (const auto& sh : core_shapes) {
        const auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x1000ULL + uint64_t(sh.m) * 31 + uint64_t(sh.k));
        const auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x2000ULL + uint64_t(sh.n) * 17 + uint64_t(sh.k));
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(sh.m, sh.k));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, sh.k, sh.k, sh.m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : key_types) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(sh.m) * size_t(sh.n) * sizeof(float));

            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, /*force_non_a10=*/true, /*min_n=*/1, /*min_k=*/512, /*max_k=*/0);
                mmq.mul(dw.ptr, type, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, out.as(), sh.n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                bad += check_accuracy(out.read(size_t(sh.m) * size_t(sh.n)), ref, label);
            }
        }
    }

    // 1b. Odd ngrp (K=768 -> ngrp=3; N*ngrp=1539 odd, M*ngrp=387 odd) exercises half-simdgroup
    //     early-return in poly_dq_i8_k256 and poly_half_to_i8_k256.
    {
        const int m = 129, n = 513, kk = 768;
        const auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0x1768ULL);
        const auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x2768ULL);
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(m) * size_t(n) * sizeof(float));
            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s 129x513x768(odd-ngrp)",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)));
                bad += check_accuracy(out.read(size_t(m) * size_t(n)), ref, label);
            }
        }
    }

    // 1c. Remaining GGML-quantizable formats instantiated in mm.metal (128x128x512).
    {
        const int m = 128, n = 128, kk = 512;
        const auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0x1999ULL);
        const auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x2999ULL);
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));

        const std::vector<int> extra_types = {3, 6, 7, 10, 11, 16, 17, 19, 22, 29, 39, 42};
        for (int type : extra_types) {
            if (!p::Mmq::fits(type, n, kk)) continue;
            auto gt = ggml_type(type);
            const auto* traits = ggml_get_type_traits(gt);
            if (!traits || !traits->to_float) continue;
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(m) * size_t(n) * sizeof(float));
            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s 128x128x512(extra-fmt)",
                              mode == 1 ? "k256" : "row", ggml_type_name(gt));
                bad += check_accuracy(out.read(size_t(m) * size_t(n)), ref, label);
            }
        }
    }

    // 2. Large tile selectors:
    //    - 256x1024x1024 -> k256_32_128 and row_64_64_4 (nr <= 1024)
    //    - 256x2048x2048 -> k256_32_128 and row_128_64_4 (nr > 1024, total >= 256)
    //    - 256x2052x512  -> k256_64_64  and row_128_64_4 (nr > 2048, non-aligned tail)
    const std::vector<Shape> wide_shapes = {
        {256, 1024, 1024, "256x1024x1024(32_128/64_64)"},
        {256, 2048, 2048, "256x2048x2048(32_128/128_64)"},
        {256, 2052, 512,  "256x2052x512(64_64/128_64)"},
    };
    for (const auto& sh : wide_shapes) {
        const auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x3000ULL + uint64_t(sh.n));
        const auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x4000ULL + uint64_t(sh.n));
        Buffer dx(x);
        Buffer qx(p::Mmq::q8_bytes(sh.m, sh.k));
        p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 8, sh.k, sh.k, sh.m, stream);
        ck(g::stream_synchronize(stream));

        for (int type : {8, 12, 14, 23}) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            Buffer dw(qm.packed.size());
            dw.put(qm.packed.data(), qm.packed.size());
            Buffer out(size_t(sh.m) * size_t(sh.n) * sizeof(float));

            for (int mode : {1, 2}) {
                p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
                mmq.mul(dw.ptr, type, sh.n, sh.k, 0, 1, qx.ptr, nullptr, nullptr, sh.m, sh.m, out.as(), sh.n, stream);
                ck(g::stream_synchronize(stream));
                char label[128];
                std::snprintf(label, sizeof(label), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                bad += check_accuracy(out.read(size_t(sh.m) * size_t(sh.n)), ref, label);
            }
        }
    }

    // 3. Fallback shapes: total < kDqRows (M=64), K < 512 (K=256), and K % 256 != 0 (K=576 for k256).
    {
        struct FallbackCase { int m, n, k; bool k256_falls_back; bool row_falls_back; const char* tag; };
        const std::vector<FallbackCase> fb_cases = {
            {64,  256, 512, true, true,  "fallback M=64<128"},
            {128, 256, 256, true, true,  "fallback K=256<512"},
            {128, 256, 576, true, false, "fallback K=576(non-256-mult)"},
        };
        for (const auto& fc : fb_cases) {
            const int type = 8;  // Q8_0 (block size 32 -> fits K=576)
            const auto x = rand_values(size_t(fc.m) * size_t(fc.k), 0.7f, 0x5000ULL + uint64_t(fc.m + fc.k));
            const auto wf = rand_values(size_t(fc.n) * size_t(fc.k), 0.5f, 0x6000ULL + uint64_t(fc.m + fc.k));
            auto qm = make_quant_matrix(type, fc.n, fc.k, wf);
            auto y_off = run_mmq(mmq, qm, x, fc.m, 0, false, stream, 1, 512, 0);
            auto y_k256 = run_mmq(mmq, qm, x, fc.m, 1, true, stream, 1, 512, 0);
            auto y_row = run_mmq(mmq, qm, x, fc.m, 2, true, stream, 1, 512, 0);

            char lbl[128];
            if (fc.k256_falls_back) {
                std::snprintf(lbl, sizeof(lbl), "k256 %s bit-exact OFF", fc.tag);
                bad += check_bit_exact(y_k256, y_off, lbl);
            }
            if (fc.row_falls_back) {
                std::snprintf(lbl, sizeof(lbl), "row %s bit-exact OFF", fc.tag);
                bad += check_bit_exact(y_row, y_off, lbl);
            } else {
                auto ref = cpu_ref(qm.dwf, x, fc.m, fc.n, fc.k);
                std::snprintf(lbl, sizeof(lbl), "row %s accuracy", fc.tag);
                bad += check_accuracy(y_row, ref, lbl);
            }
        }
    }

    // 3b. row-mode int32 overflow guard regression: K=133184 (133184 * 127 * 127 > INT32_MAX)
    //     must fall back bit-exact to OFF instead of saturating/wrapping int32_t accumulator.
    {
        const int m = 128, n = 64, kk = 133184;
        std::vector<float> wf(size_t(n) * size_t(kk), 1.0f);
        std::vector<float> x(size_t(m) * size_t(kk), 1.0f);
        auto qm = make_quant_matrix(8, n, kk, std::move(wf));
        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, 1, 512, 0);
        auto y_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1, 512, 0);
        bad += check_bit_exact(y_row, y_off, "row K=133184 int32-overflow-guard bit-exact OFF");
        size_t wrong_val = 0;
        for (float v : y_row) {
            if (!std::isfinite(v) || std::abs(v - float(kk)) > 1.0f) ++wrong_val;
        }
        std::printf("%s row K=133184 exact-value check (~%d.0): %zu bad elements\n",
                    wrong_val == 0 ? "PASS" : "FAIL", kk, wrong_val);
        if (wrong_val != 0) ++bad;
    }

    // 4. All-zero weight rows and all-zero activation rows (both 1-pass K=512 and 2-pass K=4608)
    //    must produce exact 0.0f with ZERO NaN/Inf.
    for (const auto& sh : std::vector<Shape>{{128, 260, 512, "zero-rows-1pass"}, {128, 64, 4608, "zero-rows-2pass"}}) {
        auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0x7000ULL + uint64_t(sh.k));
        auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0x8000ULL + uint64_t(sh.k));
        const std::vector<int> zero_x_rows = {0, 31, sh.m - 1};
        const std::vector<int> zero_w_rows = {0, 17, sh.n - 1};
        for (int r : zero_x_rows) std::fill(x.begin() + size_t(r) * sh.k, x.begin() + size_t(r + 1) * sh.k, 0.0f);
        for (int o : zero_w_rows) std::fill(wf.begin() + size_t(o) * sh.k, wf.begin() + size_t(o + 1) * sh.k, 0.0f);

        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, sh.n, sh.k, wf);
            auto ref = cpu_ref(qm.dwf, x, sh.m, sh.n, sh.k);
            for (int mode : {1, 2}) {
                auto got = run_mmq(mmq, qm, x, sh.m, mode, true, stream, 1, 512, 0);
                size_t zero_err = 0, nf = 0;
                for (int r = 0; r < sh.m; ++r) {
                    const bool zx = (r == 0 || r == 31 || r == sh.m - 1);
                    for (int o = 0; o < sh.n; ++o) {
                        const bool zw = (o == 0 || o == 17 || o == sh.n - 1);
                        const float v = got[size_t(r) * size_t(sh.n) + size_t(o)];
                        if (!std::isfinite(v)) ++nf;
                        if ((zx || zw) && v != 0.0f) ++zero_err;
                    }
                }
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "%s %s %s",
                              mode == 1 ? "k256" : "row", ggml_type_name(ggml_type(type)), sh.tag);
                if (nf != 0 || zero_err != 0) {
                    std::printf("FAIL %s: non_finite=%zu non_zero_on_zero_rows=%zu\n", lbl, nf, zero_err);
                    ++bad;
                } else {
                    bad += check_accuracy(got, ref, lbl);
                }
            }
        }
    }

    // 4b. Non-finite activation sanitization: NaN / +Inf / -Inf in half X must never poison output.
    {
        const int m = 128, n = 128, kk = 512;
        auto x = rand_values(size_t(m) * size_t(kk), 0.5f, 0x9100ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x9200ULL);
        auto qm = make_quant_matrix(8, n, kk, wf);
        std::vector<_Float16> xh(size_t(m) * size_t(kk));
        for (size_t i = 0; i < x.size(); ++i) xh[i] = _Float16(x[i]);
        xh[0] = _Float16(std::numeric_limits<float>::quiet_NaN());
        xh[37 * size_t(kk) + 257] = _Float16(std::numeric_limits<float>::infinity());
        xh[127 * size_t(kk) + 511] = _Float16(-std::numeric_limits<float>::infinity());
        Buffer dw(qm.packed.size());
        dw.put(qm.packed.data(), qm.packed.size());
        Buffer qx(xh.size() * sizeof(_Float16));
        qx.put(xh.data(), xh.size() * sizeof(_Float16));
        Buffer out(size_t(m) * size_t(n) * sizeof(float));
        for (int mode : {1, 2}) {
            p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
            mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
            ck(g::stream_synchronize(stream));
            auto got = out.read(size_t(m) * size_t(n));
            size_t nf = 0;
            for (float v : got) if (!std::isfinite(v)) ++nf;
            std::printf("%s %s non-finite X sanitization: non_finite=%zu\n",
                        nf == 0 ? "PASS" : "FAIL", mode == 1 ? "k256" : "row", nf);
            if (nf != 0) ++bad;
        }
    }

    // 5. Channel outlier test: inject a 25.0f spike in 2 channels of X while other channels are ~0.5f
    //    (uniform [-1, 1] -> E[|x|]=0.5f, K=2048). k256 must isolate the outlier block and preserve
    //    cos_sim > 0.998 and rel_l2 < 2.5%, while strictly outperforming full-row INT8 quantization.
    {
        const int m = 128, n = 256, kk = 2048;
        std::vector<float> x(size_t(m) * size_t(kk));
        uint64_t st = 0xA100ULL;
        for (size_t i = 0; i < x.size(); ++i) {
            const float u = float((splitmix64(st) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
            x[i] = 2.0f * u - 1.0f;  // E[|x|] = 0.5f
        }
        for (int r = 0; r < m; ++r) {
            x[size_t(r) * size_t(kk) + 37]  = (r & 1) ? 25.0f : -25.0f;
            x[size_t(r) * size_t(kk) + 199] = (r & 2) ? -25.0f : 25.0f;
        }
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xA200ULL);
        for (int type : {8, 12, 23}) {
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            auto got_k256 = run_mmq(mmq, qm, x, m, 1, true, stream, 1, 512, 0);
            auto got_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1, 512, 0);
            auto rel_l2_of = [&](const std::vector<float>& g) {
                double nd = 0.0, nr = 0.0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    const double d = double(g[i]) - double(ref[i]);
                    nd += d * d;
                    nr += double(ref[i]) * double(ref[i]);
                }
                return std::sqrt(nd / nr);
            };
            const double l2_k256 = rel_l2_of(got_k256);
            const double l2_row = rel_l2_of(got_row);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "k256 outlier-25.0 %s 128x256x2048 (vs row rel_l2=%.3f%%)",
                          ggml_type_name(ggml_type(type)), l2_row * 100.0);
            bad += check_accuracy(got_k256, ref, lbl, 0.998, 0.025);
            if (!(l2_k256 < 0.5 * l2_row)) {
                std::printf("FAIL %s: expected k256 (%.3f%%) < 0.5 * row (%.3f%%)\n",
                            lbl, l2_k256 * 100.0, l2_row * 100.0);
                ++bad;
            }
        }
    }

    // 6. OFF mode bit-exact parity, Generational Gate (Apple10 vs non-Apple10),
    //    and default (min_n=1024, min_k=1024, max_k=0) shape gate + max_k override.
    {
        const int m = 128, n = 1024, kk = 1024, type = 12;  // Q4_K, meets default min_n=1024 & min_k=1024
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xB100ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xB200ULL);
        auto qm = make_quant_matrix(type, n, kk, wf);
        auto ref = cpu_ref(qm.dwf, x, m, n, kk);

        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, -1, -1, -1);
        auto y_off_force = run_mmq(mmq, qm, x, m, 0, true, stream, -1, -1, -1);
        bad += check_bit_exact(y_off_force, y_off, "mode=0(OFF) bit-exact baseline");
        bad += check_accuracy(y_off, ref, "FP16 OFF baseline sanity", 0.9999, 0.005);

        auto y_k256_noforce = run_mmq(mmq, qm, x, m, 1, false, stream, -1, -1, -1);
        auto y_row_noforce = run_mmq(mmq, qm, x, m, 2, false, stream, -1, -1, -1);
        if (!is_a10) {
            bad += check_bit_exact(y_k256_noforce, y_off, "generational-gate non-A10 k256 bit-exact FP16");
            bad += check_bit_exact(y_row_noforce, y_off, "generational-gate non-A10 row bit-exact FP16");
        } else {
            auto y_k256_force = run_mmq(mmq, qm, x, m, 1, true, stream, -1, -1, -1);
            auto y_row_force = run_mmq(mmq, qm, x, m, 2, true, stream, -1, -1, -1);
            bad += check_bit_exact(y_k256_noforce, y_k256_force, "generational-gate A10 k256 active");
            bad += check_bit_exact(y_row_noforce, y_row_force, "generational-gate A10 row active");
            const size_t diffs = count_bit_diffs(y_off, y_k256_noforce);
            const bool active_ok = diffs > 0;
            std::printf("%s generational-gate A10 k256 distinct from FP16 (%zu/%zu elements differ)\n",
                        active_ok ? "PASS" : "FAIL", diffs, y_off.size());
            if (!active_ok) ++bad;
        }
    }

    // 6b. Default shape gates (min_n=1024, min_k=1024) + max_k override verification:
    //     N=260, K=8192 (hc_down_inject) and N=2048, K=512 (ffn_down_shexp) must fall back bit-exact to FP16.
    if (!std::getenv("STRATA_METAL_DENSE_I8_MIN_N") &&
        !std::getenv("STRATA_METAL_DENSE_I8_MIN_K") &&
        !std::getenv("STRATA_METAL_DENSE_I8_MAX_K")) {
        for (const auto& sh : std::vector<Shape>{{128, 260, 8192, "default-gate N=260<1024,K=8192"},
                                                 {128, 2048, 512, "default-gate N=2048,K=512<1024"}}) {
            auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0xB300ULL + uint64_t(sh.n));
            auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0xB400ULL + uint64_t(sh.n));
            auto qm = make_quant_matrix(12, sh.n, sh.k, std::move(wf));
            auto y_off = run_mmq(mmq, qm, x, sh.m, 0, false, stream, -1, -1, -1);
            auto y_k256 = run_mmq(mmq, qm, x, sh.m, 1, true, stream, -1, -1, -1);
            auto y_row = run_mmq(mmq, qm, x, sh.m, 2, true, stream, -1, -1, -1);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "k256 %s bit-exact OFF", sh.tag);
            bad += check_bit_exact(y_k256, y_off, lbl);
            std::snprintf(lbl, sizeof(lbl), "row %s bit-exact OFF", sh.tag);
            bad += check_bit_exact(y_row, y_off, lbl);
        }
    }
    {
        // max_k gate: K=2048 > max_k=1024 must fall back bit-exact to FP16.
        const int m = 128, n = 1024, kk = 2048;
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xB500ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0xB600ULL);
        auto qm = make_quant_matrix(12, n, kk, std::move(wf));
        auto y_off = run_mmq(mmq, qm, x, m, 0, false, stream, 1024, 1024, 1024);
        auto y_k256 = run_mmq(mmq, qm, x, m, 1, true, stream, 1024, 1024, 1024);
        auto y_row = run_mmq(mmq, qm, x, m, 2, true, stream, 1024, 1024, 1024);
        bad += check_bit_exact(y_k256, y_off, "k256 max_k=1024 gate (K=2048) bit-exact OFF");
        bad += check_bit_exact(y_row, y_off, "row max_k=1024 gate (K=2048) bit-exact OFF");
    }

    // 7. Real Metal ICB (>=4 dispatches: 2 consecutive Mmq::mul = 6 dispatches) + DqStore growth
    //    + consecutive no-sync stream dq_store WAR barrier under both k256 and row.
    for (int mode : {1, 2}) {
        const int m1a = 128, n1a = 260, k1a = 512;
        const int m1b = 132, n1b = 292, k1b = 512;
        const int m2  = 256, n2  = 2048, k2 = 1024;
        auto qm1a = make_quant_matrix(12, n1a, k1a, rand_values(size_t(n1a) * size_t(k1a), 0.5f, 0xC100ULL + uint64_t(mode)));
        auto qm1b = make_quant_matrix(8,  n1b, k1b, rand_values(size_t(n1b) * size_t(k1b), 0.45f, 0xC150ULL + uint64_t(mode)));
        auto qm2  = make_quant_matrix(12, n2,  k2,  rand_values(size_t(n2)  * size_t(k2),  0.5f, 0xC200ULL + uint64_t(mode)));
        auto x1a  = rand_values(size_t(m1a) * size_t(k1a), 0.7f, 0xC300ULL + uint64_t(mode));
        auto x1b  = rand_values(size_t(m1b) * size_t(k1b), 0.65f, 0xC350ULL + uint64_t(mode));
        auto x2   = rand_values(size_t(m2)  * size_t(k2),  0.7f, 0xC400ULL + uint64_t(mode));
        auto ref1a = cpu_ref(qm1a.dwf, x1a, m1a, n1a, k1a);
        auto ref1b = cpu_ref(qm1b.dwf, x1b, m1b, n1b, k1b);

        Buffer dw1a(qm1a.packed.size()), dw1b(qm1b.packed.size()), dw2(qm2.packed.size());
        dw1a.put(qm1a.packed.data(), qm1a.packed.size());
        dw1b.put(qm1b.packed.data(), qm1b.packed.size());
        dw2.put(qm2.packed.data(), qm2.packed.size());
        Buffer dx1a(x1a), dx1b(x1b), dx2(x2);
        Buffer qx1a(p::Mmq::q8_bytes(m1a, k1a)), qx1b(p::Mmq::q8_bytes(m1b, k1b)), qx2(p::Mmq::q8_bytes(m2, k2));
        Buffer y1a(size_t(m1a) * size_t(n1a) * sizeof(float));
        Buffer y1b(size_t(m1b) * size_t(n1b) * sizeof(float));
        Buffer y2(size_t(m2) * size_t(n2) * sizeof(float));
        p::Mmq::quantize(dx1a.as(), nullptr, qx1a.ptr, 12, k1a, k1a, m1a, stream);
        p::Mmq::quantize(dx1b.as(), nullptr, qx1b.ptr, 8,  k1b, k1b, m1b, stream);
        p::Mmq::quantize(dx2.as(),  nullptr, qx2.ptr,  12, k2,  k2,  m2,  stream);
        ck(g::stream_synchronize(stream));

        p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);

        // Single-call references (synchronized between calls).
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        ck(g::stream_synchronize(stream));
        auto solo_a = y1a.read(size_t(m1a) * size_t(n1a));

        mmq.mul(dw1b.ptr, 8, n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        ck(g::stream_synchronize(stream));
        auto solo_b = y1b.read(size_t(m1b) * size_t(n1b));

        // Direct stream back-to-back without intervening stream_synchronize (dq_store WAR barrier check).
        std::vector<float> za(size_t(m1a) * size_t(n1a), 0.0f), zb(size_t(m1b) * size_t(n1b), 0.0f);
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        mmq.mul(dw1b.ptr, 8,  n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        ck(g::stream_synchronize(stream));
        auto stream_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto stream_b = y1b.read(size_t(m1b) * size_t(n1b));

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "%s no-sync WAR stream call-A bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(stream_a, solo_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s no-sync WAR stream call-B bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(stream_b, solo_b, lbl);

        // Capture 2 consecutive Mmq::mul calls (6 dispatches >= 4 -> real Metal ICB + WAR inside ICB).
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        ck(g::begin_capture(stream));
        mmq.mul(dw1a.ptr, 12, n1a, k1a, 0, 1, qx1a.ptr, nullptr, nullptr, m1a, m1a, y1a.as(), n1a, stream);
        mmq.mul(dw1b.ptr, 8,  n1b, k1b, 0, 1, qx1b.ptr, nullptr, nullptr, m1b, m1b, y1b.as(), n1b, stream);
        g::Graph gr = nullptr;
        ck(g::end_capture(stream, &gr));
        g::GraphExec ex = nullptr;
        ck(g::graph_instantiate(&ex, gr));
        g::graph_destroy(gr);
        ck(g::graph_launch(ex, stream));
        ck(g::stream_synchronize(stream));
        auto first_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto first_b = y1b.read(size_t(m1b) * size_t(n1b));

        // Grow dq_store via larger call, then zero y1a/y1b and relaunch captured ICB GraphExec.
        mmq.mul(dw2.ptr, 12, n2, k2, 0, 1, qx2.ptr, nullptr, nullptr, m2, m2, y2.as(), n2, stream);
        ck(g::stream_synchronize(stream));
        y1a.put(za.data(), za.size() * sizeof(float));
        y1b.put(zb.data(), zb.size() * sizeof(float));
        ck(g::graph_launch(ex, stream));
        ck(g::stream_synchronize(stream));
        ck(g::graph_exec_destroy(ex));
        auto second_a = y1a.read(size_t(m1a) * size_t(n1a));
        auto second_b = y1b.read(size_t(m1b) * size_t(n1b));

        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op) first call-A vs solo", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(first_a, solo_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op) first call-B vs solo", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(first_b, solo_b, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore relaunch call-A bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(second_a, first_a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore relaunch call-B bit-exact", mode == 1 ? "k256" : "row");
        bad += check_bit_exact(second_b, first_b, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore call-A accuracy", mode == 1 ? "k256" : "row");
        bad += check_accuracy(second_a, ref1a, lbl);
        std::snprintf(lbl, sizeof(lbl), "%s ICB(6-op)+DqStore call-B accuracy", mode == 1 ? "k256" : "row");
        bad += check_accuracy(second_b, ref1b, lbl);
    }

    // 8. Fast native 1-pass poly_dq_i8_row_q8_0 (K<=8192) & 2-pass (K>8192) + 1-pass poly_half_to_i8_row (K<=8192)
    //    across K={64,512,2048,4096,8192,12288}, N={260,512,1024}, M={128,257,1024}, plus adversarial Q8_0 edge cases.
    {
        const std::vector<Shape> q8_shapes = {
            {128,  260,  64,    "128x260x64(1pass-K64)"},
            {257,  512,  512,   "257x512x512(1pass-K512)"},
            {128,  1024, 2048,  "128x1024x2048(1pass-K2048)"},
            {257,  260,  4096,  "257x260x4096(1pass-K4096)"},
            {1024, 260,  8192,  "1024x260x8192(1pass-K8192-GR)"},
            {128,  512,  8192,  "128x512x8192(1pass-K8192)"},
            {128,  1024, 8192,  "128x1024x8192(1pass-K8192-N1024)"},
            {128,  260,  12288, "128x260x12288(2pass-K12288)"},
            {257,  512,  12288, "257x512x12288(2pass-K12288)"},
        };
        for (const auto& sh : q8_shapes) {
            const auto x = rand_values(size_t(sh.m) * size_t(sh.k), 0.7f, 0xD100ULL + uint64_t(sh.m * 13 + sh.n * 7 + sh.k));
            const auto wf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0xD200ULL + uint64_t(sh.m * 5 + sh.n * 11 + sh.k));
            auto qm = make_quant_matrix(8, sh.n, sh.k, wf);
            // Reference via FP16 OFF path for huge shapes (still validated against exact CPU ref on sampled rows below)
            auto got_row = run_mmq(mmq, qm, x, sh.m, 2, true, stream, 1, 64, 0);
            auto y_fp16 = run_mmq(mmq, qm, x, sh.m, 0, false, stream, 1, 64, 0);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "native-q8_0 row vs FP16 %s", sh.tag);
            bad += check_accuracy(got_row, y_fp16, lbl, 0.998, 0.025);

            // Also verify exact CPU FP64 reference on up to 16 strided rows (always includes row 0 and M-1).
            std::vector<int> sample_rows;
            const int n_samp = std::min(sh.m, 16);
            for (int i = 0; i < n_samp; ++i) {
                const int r = (i == n_samp - 1) ? (sh.m - 1) : int((int64_t(i) * (sh.m - 1)) / std::max(1, n_samp - 1));
                sample_rows.push_back(r);
            }
            std::vector<float> sub_got(size_t(n_samp) * size_t(sh.n));
            std::vector<float> sub_ref(size_t(n_samp) * size_t(sh.n));
            for (int si = 0; si < n_samp; ++si) {
                const int r = sample_rows[si];
                const float* xr = x.data() + size_t(r) * size_t(sh.k);
                for (int o = 0; o < sh.n; ++o) {
                    const float* wo = qm.dwf.data() + size_t(o) * size_t(sh.k);
                    double sum = 0.0;
                    for (int i = 0; i < sh.k; ++i) sum += double(wo[i]) * double(float(_Float16(xr[i])));
                    sub_ref[size_t(si) * size_t(sh.n) + size_t(o)] = float(sum);
                    sub_got[size_t(si) * size_t(sh.n) + size_t(o)] = got_row[size_t(r) * size_t(sh.n) + size_t(o)];
                }
            }
            std::snprintf(lbl, sizeof(lbl), "native-q8_0 row vs CPU-ref %s", sh.tag);
            bad += check_accuracy(sub_got, sub_ref, lbl, 0.998, 0.025);
        }

        // 8b. Adversarial raw block_q8_0 edge cases:
        //     -128 int8 values (in both halves [0..15] and [16..31]), negative d, -0.0 d, zero qs,
        //     NaN/+Inf/-Inf d (whole row and mixed row), and non-finite X in both chunk 0 (<4096)
        //     and chunk 1 (>=4096) for K={64, 512, 2048, 4096, 8192, 12288}.
        for (int kk : {64, 512, 2048, 4096, 8192, 12288}) {
            const int m = 128, n = 64;
            const int nb = kk / 32;
            const size_t row_bytes = size_t(nb) * 34u;
            std::vector<uint8_t> raw_w(size_t(n) * row_bytes, 0);
            std::vector<float> dwf_sanitized(size_t(n) * size_t(kk), 0.0f);
            auto put_blk = [&](int row, int b, _Float16 d, const int8_t qs[32]) {
                uint8_t* dst = raw_w.data() + size_t(row) * row_bytes + size_t(b) * 34u;
                std::memcpy(dst, &d, 2);
                std::memcpy(dst + 2, qs, 32);
                const float df = float(d);
                const float safe_d = std::isfinite(df) ? df : 0.0f;
                for (int j = 0; j < 32; ++j)
                    dwf_sanitized[size_t(row) * size_t(kk) + size_t(b) * 32u + size_t(j)] = safe_d * float(qs[j]);
            };

            const _Float16 h_nan = _Float16(std::numeric_limits<float>::quiet_NaN());
            const _Float16 h_pinf = _Float16(std::numeric_limits<float>::infinity());
            const _Float16 h_ninf = _Float16(-std::numeric_limits<float>::infinity());
            uint64_t st = 0xE800ULL + uint64_t(kk);
            for (int r = 0; r < n; ++r) {
                for (int b = 0; b < nb; ++b) {
                    int8_t qs[32];
                    for (int j = 0; j < 32; ++j) qs[j] = int8_t(int(splitmix64(st) % 256ULL) - 128);
                    if (r == 0) {
                        // Explicit -128 extreme with positive d
                        qs[0] = int8_t(-128);
                        qs[1] = int8_t(127);
                        put_blk(r, b, _Float16(1.25f), qs);
                    } else if (r == 1) {
                        // Negative d with -128 extreme in both half 0 and half 1 (tests fabs(d) for amax and signed d * inv)
                        qs[0] = int8_t(-128);
                        qs[15] = int8_t(127);
                        qs[16] = int8_t(-128);
                        put_blk(r, b, _Float16(-1.5f), qs);
                    } else if (r == 2) {
                        // Negative zero / positive zero d with nonzero qs -> exact 0
                        put_blk(r, b, (b & 1) ? _Float16(-0.0f) : _Float16(0.0f), qs);
                    } else if (r == 3) {
                        // All-zero qs with nonzero d -> exact 0
                        int8_t zq[32] = {};
                        put_blk(r, b, _Float16(2.0f), zq);
                    } else if (r == 4) {
                        // All-NaN d -> sanitized to exact 0
                        qs[0] = int8_t(-128);
                        put_blk(r, b, h_nan, qs);
                    } else if (r == 5) {
                        // All +/-Inf d -> sanitized to exact 0
                        qs[0] = int8_t(-128);
                        put_blk(r, b, (b & 1) ? h_pinf : h_ninf, qs);
                    } else if (r == 6) {
                        // Mixed NaN/+Inf/-Inf blocks alongside valid negative/positive blocks with -128
                        if (b == 0) put_blk(r, b, h_nan, qs);
                        else if (b == 1 && nb > 2) put_blk(r, b, h_pinf, qs);
                        else if (b == nb - 1 && nb > 3) put_blk(r, b, h_ninf, qs);
                        else {
                            qs[7] = int8_t(-128);
                            put_blk(r, b, (b & 1) ? _Float16(-0.75f) : _Float16(0.5f), qs);
                        }
                    } else {
                        const float df = ((r + b) & 1) ? -0.25f : 0.375f;
                        if (b == 0) qs[31] = int8_t(-128);
                        put_blk(r, b, _Float16(df), qs);
                    }
                }
            }

            auto xf = rand_values(size_t(m) * size_t(kk), 0.7f, 0xE900ULL + uint64_t(kk));
            std::vector<_Float16> xh(size_t(m) * size_t(kk));
            std::vector<float> x_sanitized(size_t(m) * size_t(kk));
            for (size_t i = 0; i < xf.size(); ++i) {
                xh[i] = _Float16(xf[i]);
                x_sanitized[i] = float(xh[i]);
            }
            // Inject non-finite X in chunk 0 (<4096) and chunk 1 (>=4096) + zero X row (row 5)
            std::fill(xh.begin() + 5 * size_t(kk), xh.begin() + 6 * size_t(kk), _Float16(0.0f));
            std::fill(x_sanitized.begin() + 5 * size_t(kk), x_sanitized.begin() + 6 * size_t(kk), 0.0f);
            xh[0] = h_nan; x_sanitized[0] = 0.0f;
            xh[3 * size_t(kk) + size_t(kk - 1)] = h_pinf; x_sanitized[3 * size_t(kk) + size_t(kk - 1)] = 0.0f;
            if (kk > 4096) {
                xh[7 * size_t(kk) + 4100] = h_ninf; x_sanitized[7 * size_t(kk) + 4100] = 0.0f;
                xh[9 * size_t(kk) + 4096] = h_nan;  x_sanitized[9 * size_t(kk) + 4096] = 0.0f;
            }

            Buffer dw(raw_w.size());
            dw.put(raw_w.data(), raw_w.size());
            Buffer qx(xh.size() * sizeof(_Float16));
            qx.put(xh.data(), xh.size() * sizeof(_Float16));
            Buffer out(size_t(m) * size_t(n) * sizeof(float));

            p::metal_detail::set_dense_i8_mode(2, true, 1, 64, 0);
            mmq.mul(dw.ptr, 8, n, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out.as(), n, stream);
            ck(g::stream_synchronize(stream));
            auto got = out.read(size_t(m) * size_t(n));

            size_t nf = 0, zero_err = 0;
            for (int r = 0; r < m; ++r) {
                for (int o = 0; o < n; ++o) {
                    const float v = got[size_t(r) * size_t(n) + size_t(o)];
                    if (!std::isfinite(v)) ++nf;
                    if ((r == 5 || o == 2 || o == 3 || o == 4 || o == 5) && v != 0.0f) ++zero_err;
                }
            }
            // Check exact CPU reference on key rows (including rows with injected non-finite X and normal rows)
            const std::vector<int> check_rows = {0, 1, 3, 5, 7, 9, 63, 127};
            std::vector<float> sub_got, sub_ref;
            for (int r : check_rows) {
                for (int o = 0; o < n; ++o) {
                    double sum = 0.0;
                    for (int i = 0; i < kk; ++i)
                        sum += double(dwf_sanitized[size_t(o) * size_t(kk) + size_t(i)]) *
                               double(x_sanitized[size_t(r) * size_t(kk) + size_t(i)]);
                    sub_ref.push_back(float(sum));
                    sub_got.push_back(got[size_t(r) * size_t(n) + size_t(o)]);
                }
            }
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "native-q8_0 adversarial(-128/neg-d/zero/NaN/Inf) K=%d", kk);
            if (nf != 0 || zero_err != 0) {
                std::printf("FAIL %s: non_finite=%zu zero_row_err=%zu\n", lbl, nf, zero_err);
                ++bad;
            } else {
                bad += check_accuracy(sub_got, sub_ref, lbl, 0.998, 0.025);
            }
            // Also verify rows 0 (-128), 1 (neg-d + -128), and 6 (mixed NaN/Inf + finite) specifically!
            for (int special_o : {0, 1, 6}) {
                std::vector<float> cg, cr;
                for (int r : check_rows) {
                    if (r == 5) continue;  // all-zero X row
                    double sum = 0.0;
                    for (int i = 0; i < kk; ++i)
                        sum += double(dwf_sanitized[size_t(special_o) * size_t(kk) + size_t(i)]) *
                               double(x_sanitized[size_t(r) * size_t(kk) + size_t(i)]);
                    cr.push_back(float(sum));
                    cg.push_back(got[size_t(r) * size_t(n) + size_t(special_o)]);
                }
                std::snprintf(lbl, sizeof(lbl), "native-q8_0 special-row=%d K=%d", special_o, kk);
                bad += check_accuracy(cg, cr, lbl, 0.998, 0.025);
            }
        }
    }

    // 9. Alias-safe epoch-guarded X_i8 caching inside dq_store() (both k256 and row modes):
    //    (1) Same nonzero epoch + two different W with same X -> HIT & bit-exact with uncached.
    //    (2) Epoch 0 + mutated X at same GPU pointer -> MISS & recomputes new X.
    //    (3) Changed nonzero epoch + mutated X at same GPU pointer -> MISS & recomputes new X.
    //    (4) Interleaved poly_dq (FP16 dense path overwriting dq_store()) -> invalidates cache & MISS.
    //    (5) set_dense_i8_x_cache_enabled(false) -> MISS & bit-exact with uncached.
    for (int mode : {1, 2}) {
        const char* mtag = (mode == 1) ? "k256" : "row";
        const int m = 256, kk = 1024, n1 = 512, n2 = 768;
        auto x1 = rand_values(size_t(m) * size_t(kk), 0.7f, 0xF100ULL + uint64_t(mode));
        auto x2 = rand_values(size_t(m) * size_t(kk), 0.8f, 0xF200ULL + uint64_t(mode));
        for (float& v : x2) v = -v * 1.3f + 0.15f;
        auto qm1 = make_quant_matrix(12, n1, kk, rand_values(size_t(n1) * size_t(kk), 0.5f, 0xF300ULL + uint64_t(mode)));
        auto qm2 = make_quant_matrix(8,  n2, kk, rand_values(size_t(n2) * size_t(kk), 0.5f, 0xF400ULL + uint64_t(mode)));

        Buffer dw1(qm1.packed.size()), dw2(qm2.packed.size());
        dw1.put(qm1.packed.data(), qm1.packed.size());
        dw2.put(qm2.packed.data(), qm2.packed.size());
        Buffer dx1(x1), dx2(x2);
        Buffer qx(p::Mmq::q8_bytes(m, kk));
        Buffer y1(size_t(m) * size_t(n1) * sizeof(float));
        Buffer y2(size_t(m) * size_t(n2) * sizeof(float));

        p::set_dense_i8_x_cache_enabled(true);
        p::set_dense_i8_x_epoch(0);
        p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);

        // Uncached baselines
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        mmq.mul(dw2.ptr, 8,  n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
        ck(g::stream_synchronize(stream));
        auto ref_x1_w1 = y1.read(size_t(m) * size_t(n1));
        auto ref_x1_w2 = y2.read(size_t(m) * size_t(n2));

        p::Mmq::quantize(dx2.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        auto ref_x2_w1 = y1.read(size_t(m) * size_t(n1));

        char lbl[160];

        // (1) Same nonzero epoch + two different W (W2 then W1 so dq_store doesn't grow between them) -> HIT!
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_before1 = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_before1 = p::metal_detail::dense_i8_x_cache_misses();
        p::set_dense_i8_x_epoch(100 + uint64_t(mode));
        mmq.mul(dw2.ptr, 8,  n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after1 = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_after1 = p::metal_detail::dense_i8_x_cache_misses();
        if (h_after1 != h_before1 + 1 || m_after1 != m_before1 + 1) {
            std::printf("FAIL xcache(%s) case-1 hit/miss count: d_hits=%llu d_misses=%llu (expected 1/1)\n",
                        mtag, (unsigned long long)(h_after1 - h_before1), (unsigned long long)(m_after1 - m_before1));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-1 same-epoch W2 bit-exact", mtag);
        bad += check_bit_exact(y2.read(size_t(m) * size_t(n2)), ref_x1_w2, lbl);
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-1 same-epoch W1(HIT) bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // (2) Epoch 0 + mutated X at same GPU pointer qx.ptr -> MUST NOT return stale result!
        p::set_dense_i8_x_epoch(0);
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        const uint64_t h_before2 = p::metal_detail::dense_i8_x_cache_hits();
        p::Mmq::quantize(dx2.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after2 = p::metal_detail::dense_i8_x_cache_hits();
        if (h_after2 != h_before2) {
            std::printf("FAIL xcache(%s) case-2 epoch=0 unexpected hit (+%llu)\n",
                        mtag, (unsigned long long)(h_after2 - h_before2));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-2 epoch=0 mutated-X bit-exact new-X", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);

        // (3) Changed nonzero epoch + mutated X at same GPU pointer -> MUST recompute and match new X!
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        p::set_dense_i8_x_epoch(200 + uint64_t(mode));
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        const uint64_t h_before3 = p::metal_detail::dense_i8_x_cache_hits();
        p::Mmq::quantize(dx2.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        p::set_dense_i8_x_epoch(300 + uint64_t(mode));
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after3 = p::metal_detail::dense_i8_x_cache_hits();
        if (h_after3 != h_before3) {
            std::printf("FAIL xcache(%s) case-3 epoch-bump unexpected hit (+%llu)\n",
                        mtag, (unsigned long long)(h_after3 - h_before3));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-3 changed-epoch mutated-X bit-exact new-X", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);

        // (4) Interleaved poly_dq (FP16 dense path overwriting dq_store()) -> invalidates cache!
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        p::set_dense_i8_x_epoch(400 + uint64_t(mode));
        mmq.mul(dw2.ptr, 8, n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
        // Interleaved FP16 dense call (mode=0 forces poly_dq -> overwrites dq_store() from offset 0)
        p::metal_detail::set_dense_i8_mode(0, false, -1, -1, -1);
        mmq.mul(dw2.ptr, 8, n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
        // Back to INT8 with SAME epoch 400+mode -> must MISS (recompute X_i8) and match uncached bit-exact!
        p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
        const uint64_t h_before4 = p::metal_detail::dense_i8_x_cache_hits();
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after4 = p::metal_detail::dense_i8_x_cache_hits();
        if (h_after4 != h_before4) {
            std::printf("FAIL xcache(%s) case-4 post-poly_dq unexpected hit (+%llu)\n",
                        mtag, (unsigned long long)(h_after4 - h_before4));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-4 post-poly_dq invalidation bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // (5) Runtime ablation toggle set_dense_i8_x_cache_enabled(false) disables hits.
        p::set_dense_i8_x_cache_enabled(false);
        p::set_dense_i8_x_epoch(500 + uint64_t(mode));
        const uint64_t h_before5 = p::metal_detail::dense_i8_x_cache_hits();
        mmq.mul(dw2.ptr, 8,  n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after5 = p::metal_detail::dense_i8_x_cache_hits();
        if (h_after5 != h_before5) {
            std::printf("FAIL xcache(%s) case-5 disabled toggle unexpected hit (+%llu)\n",
                        mtag, (unsigned long long)(h_after5 - h_before5));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-5 disabled-toggle W1 bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // (6) RAII DenseI8EpochScope: HIT on second call inside scope, restore epoch=0 on exit,
        //     then unguarded Mmq::mul on mutated X at same pointer MUST MISS, match new X, and wipe cached entry.
        p::set_dense_i8_x_cache_enabled(true);
        p::set_dense_i8_x_epoch(0);
        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t ep6 = 600 + uint64_t(mode);
        const uint64_t h_before6 = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_before6 = p::metal_detail::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope sc(ep6);
            if (p::dense_i8_x_epoch() != ep6) {
                std::printf("FAIL xcache(%s) case-6 scope epoch=%llu (expected %llu)\n",
                            mtag, (unsigned long long)p::dense_i8_x_epoch(), (unsigned long long)ep6);
                ++bad;
            }
            mmq.mul(dw2.ptr, 8,  n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
        }
        const uint64_t h_mid6 = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_mid6 = p::metal_detail::dense_i8_x_cache_misses();
        if (p::dense_i8_x_epoch() != 0 || h_mid6 != h_before6 + 1 || m_mid6 != m_before6 + 1) {
            std::printf("FAIL xcache(%s) case-6 scope exit/counts: ep=%llu d_hits=%llu d_misses=%llu\n",
                        mtag, (unsigned long long)p::dense_i8_x_epoch(),
                        (unsigned long long)(h_mid6 - h_before6), (unsigned long long)(m_mid6 - m_before6));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-6 scope HIT bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // Mutate qx in-place and run unguarded Mmq::mul -> MUST MISS and match dx2.
        p::Mmq::quantize(dx2.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
        ck(g::stream_synchronize(stream));
        const uint64_t h_after6 = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_after6 = p::metal_detail::dense_i8_x_cache_misses();
        if (h_after6 != h_mid6 || m_after6 != m_mid6 + 1) {
            std::printf("FAIL xcache(%s) case-6 unguarded post-scope hit/miss: d_hits=%llu d_misses=%llu\n",
                        mtag, (unsigned long long)(h_after6 - h_mid6), (unsigned long long)(m_after6 - m_mid6));
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-6 unguarded mutated-X bit-exact new-X", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);

        // Re-entering old ep6 after unguarded call MUST MISS (unguarded call cleared xc.epoch = 0).
        {
            p::DenseI8EpochScope sc(ep6);
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
        }
        if (p::metal_detail::dense_i8_x_cache_hits() != h_after6) {
            std::printf("FAIL xcache(%s) case-6 stale ep6 hit after unguarded overwrite\n", mtag);
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-6 re-enter ep6 post-unguarded bit-exact new-X", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);

        // (7) Distinct epochs (ep1, ep2) + nested scope restoration + invalidate_dense_i8_x_cache_if(ep).
        const uint64_t ep7a = 700 + uint64_t(mode);
        const uint64_t ep7b = 800 + uint64_t(mode);
        {
            p::DenseI8EpochScope outer(ep7a);
            {
                p::DenseI8EpochScope inner(ep7b);
                if (p::dense_i8_x_epoch() != ep7b) ++bad;
            }
            if (p::dense_i8_x_epoch() != ep7a) ++bad;
        }
        if (p::dense_i8_x_epoch() != 0) ++bad;

        p::Mmq::quantize(dx1.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        ck(g::stream_synchronize(stream));
        {
            p::DenseI8EpochScope sc1(ep7a);
            mmq.mul(dw2.ptr, 8, n2, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y2.as(), n2, stream);
            ck(g::stream_synchronize(stream));
        }
        // Non-matching invalidate_if(ep7b) must NOT evict ep7a -> next ep7a call HITS!
        p::invalidate_dense_i8_x_cache_if(ep7b);
        const uint64_t h_before7a = p::metal_detail::dense_i8_x_cache_hits();
        {
            p::DenseI8EpochScope sc1(ep7a);
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
        }
        if (p::metal_detail::dense_i8_x_cache_hits() != h_before7a + 1) {
            std::printf("FAIL xcache(%s) case-7 invalidate_if(other) evicted active ep7a\n", mtag);
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-7 survive invalidate_if(ep7b) bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // Matching invalidate_if(ep7a) MUST evict ep7a -> next ep7a call MISSES!
        p::invalidate_dense_i8_x_cache_if(ep7a);
        const uint64_t h_before7b = p::metal_detail::dense_i8_x_cache_hits();
        const uint64_t m_before7b = p::metal_detail::dense_i8_x_cache_misses();
        {
            p::DenseI8EpochScope sc1(ep7a);
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
        }
        if (p::metal_detail::dense_i8_x_cache_hits() != h_before7b ||
            p::metal_detail::dense_i8_x_cache_misses() != m_before7b + 1) {
            std::printf("FAIL xcache(%s) case-7 invalidate_if(ep7a) did not evict\n", mtag);
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-7 post invalidate_if(ep7a) bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x1_w1, lbl);

        // Distinct scope ep7b on mutated qx MUST MISS and match dx2.
        p::Mmq::quantize(dx2.as(), nullptr, qx.ptr, 8, kk, kk, m, stream);
        const uint64_t h_before7c = p::metal_detail::dense_i8_x_cache_hits();
        {
            p::DenseI8EpochScope sc2(ep7b);
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
        }
        if (p::metal_detail::dense_i8_x_cache_hits() != h_before7c) {
            std::printf("FAIL xcache(%s) case-7 distinct scope ep7b unexpected hit\n", mtag);
            ++bad;
        }
        std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-7 distinct scope ep7b mutated-X bit-exact", mtag);
        bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);

        // (8) Another thread borrowing the shared scratch must invalidate our cached input.
        {
            p::DenseI8EpochScope outer(ep7b);
            bool isolated = false;
            std::thread borrower([&] {
                if (p::dense_i8_x_epoch() != 0) return;
                p::DenseI8EpochScope inner(ep7a);
                isolated = p::metal_detail::dq_store_ensure(4096) != nullptr;
            });
            borrower.join();
            const auto misses = p::metal_detail::dense_i8_x_cache_misses();
            mmq.mul(dw1.ptr, 12, n1, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, y1.as(), n1, stream);
            ck(g::stream_synchronize(stream));
            if (!isolated || p::dense_i8_x_epoch() != ep7b ||
                p::metal_detail::dense_i8_x_cache_misses() != misses + 1) {
                std::printf("FAIL xcache(%s) case-8 cross-thread scratch invalidation\n", mtag);
                ++bad;
            }
            std::snprintf(lbl, sizeof(lbl), "xcache(%s) case-8 after scratch reuse bit-exact", mtag);
            bad += check_bit_exact(y1.read(size_t(m) * size_t(n1)), ref_x2_w1, lbl);
        }

        p::set_dense_i8_x_epoch(0);
        p::set_dense_i8_x_cache_enabled(true);
    }

    // 10. STRATA_METAL_MM_16X32=1 (poly_mm_*_16_32_64_2, 4 KB TGSM) parity & STRATA_METAL_MM_TILE_16=16x32x64x2 parser
    {
        int ptm = 0, ptn = 0, ptk = 0, psg = 0;
        const bool ok_x = p::metal_detail::parse_mm_tile_str("16x32x64x2", ptm, ptn, ptk, psg) &&
                          ptm == 16 && ptn == 32 && ptk == 64 && psg == 2;
        const bool ok_c = p::metal_detail::parse_mm_tile_str("16,32,64,2", ptm, ptn, ptk, psg) &&
                          ptm == 16 && ptn == 32 && ptk == 64 && psg == 2;
        const bool rej_bad = !p::metal_detail::parse_mm_tile_str("16x32x64x2z", ptm, ptn, ptk, psg) &&
                             !p::metal_detail::parse_mm_tile_str("16x99x64x2", ptm, ptn, ptk, psg);
        if (!ok_x || !ok_c || !rej_bad) {
            std::printf("FAIL parse_mm_tile_str(16x32x64x2): ok_x=%d ok_c=%d rej_bad=%d\n",
                        ok_x ? 1 : 0, ok_c ? 1 : 0, rej_bad ? 1 : 0);
            ++bad;
        } else {
            std::printf("PASS parse_mm_tile_str(16x32x64x2 & 16,32,64,2)\n");
        }

        p::metal_detail::set_dense_i8_mode(0, false, -1, -1, -1);
        const std::vector<int> mm16_types = {12, 13, 14, 8, 18, 21};  // Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ3_S
        const int kk = 512;
        for (int nn : {260, 512}) {
            const auto wf = rand_values(size_t(nn) * size_t(kk), 0.5f, 0xAA00ULL + uint64_t(nn));
            for (int type : mm16_types) {
                auto qm = make_quant_matrix(type, nn, kk, wf);
                Buffer dw(qm.packed.size());
                dw.put(qm.packed.data(), qm.packed.size());
                // poly_mm dequantizes weights to half before matmul2d
                std::vector<float> dwf_h(qm.dwf.size());
                for (size_t i = 0; i < qm.dwf.size(); ++i) dwf_h[i] = float(_Float16(qm.dwf[i]));
                for (int m : {1, 7, 16}) {
                    const auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0xAB00ULL + uint64_t(m * 31 + nn));
                    auto ref = cpu_ref(dwf_h, x, m, nn, kk);
                    Buffer dx(x);
                    Buffer qx(p::Mmq::q8_bytes(m, kk));
                    Buffer out16x32(size_t(m) * size_t(nn) * sizeof(float));
                    Buffer out16x64(size_t(m) * size_t(nn) * sizeof(float));
                    p::Mmq::quantize(dx.as(), nullptr, qx.ptr, type, kk, kk, m, stream);

                    p::metal_detail::set_mm_16x32_mode(0);
                    mmq.mul(dw.ptr, type, nn, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out16x64.as(), nn, stream);
                    p::metal_detail::set_mm_16x32_mode(1);
                    mmq.mul(dw.ptr, type, nn, kk, 0, 1, qx.ptr, nullptr, nullptr, m, m, out16x32.as(), nn, stream);
                    ck(g::stream_synchronize(stream));

                    auto got32 = out16x32.read(size_t(m) * size_t(nn));
                    auto got64 = out16x64.read(size_t(m) * size_t(nn));
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "mm_16x32 %s %dx%dx%d vs CPU-ref",
                                  ggml_type_name(ggml_type(type)), m, nn, kk);
                    bad += check_accuracy(got32, ref, lbl, 0.9999, 0.005);
                    std::snprintf(lbl, sizeof(lbl), "mm_16x32 %s %dx%dx%d vs 16x64",
                                  ggml_type_name(ggml_type(type)), m, nn, kk);
                    bad += check_accuracy(got32, got64, lbl, 0.99999, 1e-4);
                }
            }
        }
        // Also test multi-expert MoE (bounds + scatter ids, max_rows=16, non-multiple-of-32 N=260)
        {
            const int n_exp = 2, nn = 260, m_tot = 23, max_r = 16;  // expert 0: 7 rows, expert 1: 16 rows
            auto wf = rand_values(size_t(n_exp) * size_t(nn) * size_t(kk), 0.5f, 0xAC00ULL);
            auto x = rand_values(size_t(m_tot) * size_t(kk), 0.7f, 0xAD00ULL);
            auto qm = make_quant_matrix(12, n_exp * nn, kk, wf);
            const size_t e_stride = k::native_mmvq_weight_bytes(12, kk, nn);
            std::vector<int32_t> bounds = {0, 7, 23};
            std::vector<int32_t> ids(m_tot);
            for (int r = 0; r < m_tot; ++r) ids[r] = (r * 13) % m_tot;
            Buffer dw(qm.packed.size()), dx(x), qx(p::Mmq::q8_bytes(m_tot, kk));
            Buffer db(bounds.size() * 4), di(ids.size() * 4);
            Buffer out32(size_t(m_tot) * size_t(nn) * 4), out64(size_t(m_tot) * size_t(nn) * 4);
            dw.put(qm.packed.data(), qm.packed.size());
            db.put(bounds.data(), bounds.size() * 4);
            di.put(ids.data(), ids.size() * 4);
            p::Mmq::quantize(dx.as(), nullptr, qx.ptr, 12, kk, kk, m_tot, stream);
            p::metal_detail::set_mm_16x32_mode(0);
            mmq.mul(dw.ptr, 12, nn, kk, e_stride, n_exp, qx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                    m_tot, max_r, out64.as(), nn, stream);
            p::metal_detail::set_mm_16x32_mode(1);
            mmq.mul(dw.ptr, 12, nn, kk, e_stride, n_exp, qx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                    m_tot, max_r, out32.as(), nn, stream);
            ck(g::stream_synchronize(stream));
            bad += check_accuracy(out32.read(size_t(m_tot) * size_t(nn)),
                                  out64.read(size_t(m_tot) * size_t(nn)),
                                  "mm_16x32 MoE Q4_K N=260 max_rows=16 vs 16x64", 0.99999, 1e-4);
        }
        p::metal_detail::set_mm_tile(nullptr);
        p::metal_detail::set_mm_16x32_mode(-1);
    }

    // 11. STRATA_METAL_GEMM_AUTO_TILE=1 (mm_gemm_ex) across N={260,512,1024}, M={128,1024}, K={256,2048,8192}
    {
        const std::vector<Shape> auto_shapes = {
            {128,  260,  256,  "128x260x256(64_64)"},
            {1024, 260,  2048, "1024x260x2048(64_32)"},
            {1024, 512,  8192, "1024x512x8192(64_32)"},
            {1024, 1024, 256,  "1024x1024x256(128_64)"},
            {128,  1024, 2048, "128x1024x2048(64_64)"},
            {1024, 260,  8192, "1024x260x8192(64_32)"},
        };
        for (const auto& sh : auto_shapes) {
            auto af = rand_values(size_t(sh.m) * size_t(sh.k), 0.6f, 0xB800ULL + uint64_t(sh.m + sh.n + sh.k));
            auto bf = rand_values(size_t(sh.n) * size_t(sh.k), 0.5f, 0xB900ULL + uint64_t(sh.m + sh.n + sh.k));
            std::vector<_Float16> ah(af.size()), bh(bf.size());
            for (size_t i = 0; i < af.size(); ++i) ah[i] = _Float16(af[i]);
            for (size_t i = 0; i < bf.size(); ++i) bh[i] = _Float16(bf[i]);
            Buffer da(ah.size() * sizeof(_Float16)), db(bh.size() * sizeof(_Float16));
            da.put(ah.data(), ah.size() * sizeof(_Float16));
            db.put(bh.data(), bh.size() * sizeof(_Float16));
            Buffer y_off(size_t(sh.m) * size_t(sh.n) * sizeof(float));
            Buffer y_noforce(size_t(sh.m) * size_t(sh.n) * sizeof(float));
            Buffer y_force(size_t(sh.m) * size_t(sh.n) * sizeof(float));

            p::metal_detail::set_gemm_auto_tile_mode(0, false);
            if (!p::metal_detail::mm_gemm_ex(da.ptr, db.ptr, y_off.as(), sh.m, sh.n, sh.k,
                                             p::metal_detail::GemmPrec::F16, stream)) {
                std::printf("FAIL mm_gemm_ex OFF returned false on %s\n", sh.tag);
                ++bad;
                continue;
            }
            p::metal_detail::set_gemm_auto_tile_mode(1, false);
            p::metal_detail::mm_gemm_ex(da.ptr, db.ptr, y_noforce.as(), sh.m, sh.n, sh.k,
                                        p::metal_detail::GemmPrec::F16, stream);
            p::metal_detail::set_gemm_auto_tile_mode(1, true);
            p::metal_detail::mm_gemm_ex(da.ptr, db.ptr, y_force.as(), sh.m, sh.n, sh.k,
                                        p::metal_detail::GemmPrec::F16, stream);
            ck(g::stream_synchronize(stream));

            auto v_off = y_off.read(size_t(sh.m) * size_t(sh.n));
            auto v_nf = y_noforce.read(size_t(sh.m) * size_t(sh.n));
            auto v_f = y_force.read(size_t(sh.m) * size_t(sh.n));
            char lbl[128];
            if (!is_a10) {
                std::snprintf(lbl, sizeof(lbl), "gemm_auto_tile non-A10 untouched %s", sh.tag);
                bad += check_bit_exact(v_nf, v_off, lbl);
            }
            std::snprintf(lbl, sizeof(lbl), "gemm_auto_tile forced %s vs OFF", sh.tag);
            bad += check_accuracy(v_f, v_off, lbl, 0.99999, 1e-4);

            // Sampled CPU reference check (8 strided rows)
            std::vector<float> sg, sr;
            const int n_samp = 8;
            for (int si = 0; si < n_samp; ++si) {
                const int r = (si == n_samp - 1) ? (sh.m - 1) : int((int64_t(si) * (sh.m - 1)) / (n_samp - 1));
                for (int o = 0; o < sh.n; ++o) {
                    double sum = 0.0;
                    for (int i = 0; i < sh.k; ++i)
                        sum += double(float(ah[size_t(r) * size_t(sh.k) + size_t(i)])) *
                               double(float(bh[size_t(o) * size_t(sh.k) + size_t(i)]));
                    sr.push_back(float(sum));
                    sg.push_back(v_f[size_t(r) * size_t(sh.n) + size_t(o)]);
                }
            }
            std::snprintf(lbl, sizeof(lbl), "gemm_auto_tile forced %s vs CPU-ref", sh.tag);
            bad += check_accuracy(sg, sr, lbl, 0.9999, 0.005);
        }
        p::metal_detail::set_gemm_auto_tile_mode(-1, false);
    }

    // 12. INT8 LayerDqCache (STRATA_METAL_DQ_CACHE=1 + STRATA_METAL_DQ_CACHE_I8):
    //     HIT/MISS/pause/resume/begin_layer WAR reuse, simultaneous W_i8 + X_i8 HIT coexistence,
    //     fmt separation vs FP16 entry on same W, ablation toggle & env override, and dq_store_ensure helper.
    {
        struct EnvRestore {
            const char* name;
            std::string prev;
            bool had;
            explicit EnvRestore(const char* n) : name(n), had(std::getenv(n) != nullptr) {
                if (had) prev = std::getenv(n);
            }
            ~EnvRestore() {
                if (had) setenv(name, prev.c_str(), 1);
                else unsetenv(name);
            }
        } r_en("STRATA_METAL_DQ_CACHE"), r_mib("STRATA_METAL_DQ_CACHE_MIB"), r_i8("STRATA_METAL_DQ_CACHE_I8");

        // Shared dq_store_ensure / dq_store_max_bytes helper checks
        const size_t max_dq = p::metal_detail::dq_store_max_bytes();
        if (max_dq != (size_t(64) << 20) ||
            p::metal_detail::dq_store_ensure(0) != nullptr ||
            p::metal_detail::dq_store_ensure(max_dq + 1) != nullptr ||
            p::metal_detail::dq_store_ensure(4096) == nullptr) {
            std::printf("FAIL dq_store_ensure / dq_store_max_bytes check (max=%zu)\n", max_dq);
            ++bad;
        } else {
            std::printf("PASS dq_store_ensure / dq_store_max_bytes (%zu MiB)\n", max_dq >> 20);
        }

        // Fail-fast on invalid STRATA_METAL_DQ_CACHE_I8
        setenv("STRATA_METAL_DQ_CACHE", "1", 1);
        setenv("STRATA_METAL_DQ_CACHE_MIB", "16", 1);
        setenv("STRATA_METAL_DQ_CACHE_I8", "maybe", 1);
        bool threw = false;
        try { p::dq_cache_validate_env(); } catch (const std::exception&) { threw = true; }
        if (!threw) {
            std::printf("FAIL: invalid STRATA_METAL_DQ_CACHE_I8 did not throw\n");
            ++bad;
        } else {
            std::printf("PASS invalid STRATA_METAL_DQ_CACHE_I8 fail-fast\n");
        }
        unsetenv("STRATA_METAL_DQ_CACHE_I8");
        p::dq_cache_validate_env();

        const int cm = 128, cn = 512, ck_dim = 1024;
        auto x1 = rand_values(size_t(cm) * size_t(ck_dim), 0.7f, 0x1201ULL);
        auto x2 = rand_values(size_t(cm) * size_t(ck_dim), 0.8f, 0x1202ULL);
        for (float& v : x2) v = -v * 1.15f + 0.1f;
        auto qm1 = make_quant_matrix(12, cn, ck_dim, rand_values(size_t(cn) * size_t(ck_dim), 0.5f, 0x1203ULL));
        auto qm2 = make_quant_matrix(8,  cn, ck_dim, rand_values(size_t(cn) * size_t(ck_dim), 0.5f, 0x1204ULL));

        Buffer dw1(qm1.packed.size()), dw2(qm2.packed.size());
        dw1.put(qm1.packed.data(), qm1.packed.size());
        dw2.put(qm2.packed.data(), qm2.packed.size());
        Buffer dx1(x1), dx2(x2);
        Buffer qx1(p::Mmq::q8_bytes(cm, ck_dim)), qx2(p::Mmq::q8_bytes(cm, ck_dim));
        p::Mmq::quantize(dx1.as(), nullptr, qx1.ptr, 12, ck_dim, ck_dim, cm, stream);
        p::Mmq::quantize(dx2.as(), nullptr, qx2.ptr, 12, ck_dim, ck_dim, cm, stream);
        ck(g::stream_synchronize(stream));

        // FP16 uncached reference for fmt separation check
        Buffer y_tmp(size_t(cm) * size_t(cn) * sizeof(float));
        p::dq_cache_end_read(stream);
        p::dq_cache_free(stream);
        p::metal_detail::set_dense_i8_mode(0, false, -1, -1, -1);
        mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_tmp.as(), cn, stream);
        ck(g::stream_synchronize(stream));
        auto ref_fp16_w1_x1 = y_tmp.read(size_t(cm) * size_t(cn));

        for (int mode : {2, 1}) {  // row (fmt=1), then k256 (fmt=2)
            const char* mtag = (mode == 2) ? "row" : "k256";
            p::set_dense_i8_x_cache_enabled(true);
            p::set_dense_i8_x_epoch(0);
            p::metal_detail::set_dq_cache_i8_enabled_for_test(-1);
            p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);

            // Uncached INT8 baselines
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_tmp.as(), cn, stream);
            ck(g::stream_synchronize(stream));
            auto ref_w1_x1 = y_tmp.read(size_t(cm) * size_t(cn));

            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_tmp.as(), cn, stream);
            ck(g::stream_synchronize(stream));
            auto ref_w1_x2 = y_tmp.read(size_t(cm) * size_t(cn));

            mmq.mul(dw2.ptr, 8, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_tmp.as(), cn, stream);
            ck(g::stream_synchronize(stream));
            auto ref_w2_x1 = y_tmp.read(size_t(cm) * size_t(cn));

            mmq.mul(dw2.ptr, 8, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_tmp.as(), cn, stream);
            ck(g::stream_synchronize(stream));
            auto ref_w2_x2 = y_tmp.read(size_t(cm) * size_t(cn));

            unsetenv("STRATA_METAL_DQ_CACHE_I8");
            p::metal_detail::dq_cache_reset_stats();
            p::dq_cache_begin_layer(stream);

            Buffer y1(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y2(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y3(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y4(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_fp16_a(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_fp16_b(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_back_i8(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_pause(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_resume(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_layer1(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_ablate_hook(size_t(cm) * size_t(cn) * sizeof(float));
            Buffer y_ablate_env(size_t(cm) * size_t(cn) * sizeof(float));

            // (a) Pack 0 (MISS) + Pack 1 (HIT) on dw1
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y1.as(), cn, stream);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y2.as(), cn, stream);
            auto st_a = p::metal_detail::dq_cache_stats();
            if (st_a.misses != 1 || st_a.hits != 1) {
                std::printf("FAIL dq_cache_i8(%s) pack0/1 expected misses=1 hits=1, got %llu/%llu\n",
                            mtag, (unsigned long long) st_a.misses, (unsigned long long) st_a.hits);
                ++bad;
            }

            // (b) Coexistence with DenseI8XCache: BOTH W_i8 (LayerDqCache) AND X_i8 (dq_store) HIT simultaneously!
            const uint64_t xh0 = p::metal_detail::dense_i8_x_cache_hits();
            const uint64_t xm0 = p::metal_detail::dense_i8_x_cache_misses();
            {
                p::DenseI8EpochScope sc(900 + uint64_t(mode));
                mmq.mul(dw2.ptr, 8,  cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y3.as(), cn, stream);
                mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y4.as(), cn, stream);
            }
            auto st_b = p::metal_detail::dq_cache_stats();
            const uint64_t xh1 = p::metal_detail::dense_i8_x_cache_hits();
            const uint64_t xm1 = p::metal_detail::dense_i8_x_cache_misses();
            if (st_b.misses != 2 || st_b.hits != 2 || xh1 != xh0 + 1 || xm1 != xm0 + 1) {
                std::printf("FAIL dq_cache_i8(%s) + xcache coexistence: dq=%llu/%llu (exp 2/2) x=%llu/%llu (exp +1/+1)\n",
                            mtag, (unsigned long long) st_b.misses, (unsigned long long) st_b.hits,
                            (unsigned long long) (xh1 - xh0), (unsigned long long) (xm1 - xm0));
                ++bad;
            }

            // (c) fmt separation vs FP16 entry on SAME weight pointer dw1
            p::metal_detail::set_dense_i8_mode(0, false, -1, -1, -1);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_fp16_a.as(), cn, stream);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_fp16_b.as(), cn, stream);
            auto st_c1 = p::metal_detail::dq_cache_stats();
            if (st_c1.misses != 3 || st_c1.hits != 3) {
                std::printf("FAIL dq_cache_i8(%s) fmt=0 separation expected misses=3 hits=3, got %llu/%llu\n",
                            mtag, (unsigned long long) st_c1.misses, (unsigned long long) st_c1.hits);
                ++bad;
            }
            p::metal_detail::set_dense_i8_mode(mode, true, 1, 512, 0);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_back_i8.as(), cn, stream);
            auto st_c2 = p::metal_detail::dq_cache_stats();
            if (st_c2.misses != 3 || st_c2.hits != 4) {
                std::printf("FAIL dq_cache_i8(%s) return-to-i8 HIT expected misses=3 hits=4, got %llu/%llu\n",
                            mtag, (unsigned long long) st_c2.misses, (unsigned long long) st_c2.hits);
                ++bad;
            }

            // (d) Pause / Resume / Next-layer WAR reuse without stream sync
            p::dq_cache_pause(stream);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx1.ptr, nullptr, nullptr, cm, cm, y_pause.as(), cn, stream);
            auto st_d1 = p::metal_detail::dq_cache_stats();
            if (st_d1.misses != 3 || st_d1.hits != 4 || st_d1.active) {
                std::printf("FAIL dq_cache_i8(%s) pause expected misses=3 hits=4 active=0, got %llu/%llu active=%d\n",
                            mtag, (unsigned long long) st_d1.misses, (unsigned long long) st_d1.hits, int(st_d1.active));
                ++bad;
            }
            p::dq_cache_resume(stream);
            mmq.mul(dw1.ptr, 12, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_resume.as(), cn, stream);
            auto st_d2 = p::metal_detail::dq_cache_stats();
            if (st_d2.misses != 3 || st_d2.hits != 5 || !st_d2.active) {
                std::printf("FAIL dq_cache_i8(%s) resume expected misses=3 hits=5 active=1, got %llu/%llu active=%d\n",
                            mtag, (unsigned long long) st_d2.misses, (unsigned long long) st_d2.hits, int(st_d2.active));
                ++bad;
            }
            p::dq_cache_begin_layer(stream);
            mmq.mul(dw2.ptr, 8, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_layer1.as(), cn, stream);
            auto st_d3 = p::metal_detail::dq_cache_stats();
            if (st_d3.misses != 4 || st_d3.hits != 5) {
                std::printf("FAIL dq_cache_i8(%s) layer1 expected misses=4 hits=5, got %llu/%llu\n",
                            mtag, (unsigned long long) st_d3.misses, (unsigned long long) st_d3.hits);
                ++bad;
            }

            // (e) Ablation toggle (test hook = 0 and STRATA_METAL_DQ_CACHE_I8=off)
            p::metal_detail::set_dq_cache_i8_enabled_for_test(0);
            mmq.mul(dw2.ptr, 8, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_ablate_hook.as(), cn, stream);
            auto st_e1 = p::metal_detail::dq_cache_stats();
            if (st_e1.misses != 4 || st_e1.hits != 5) {
                std::printf("FAIL dq_cache_i8(%s) test-hook=0 touched cache: %llu/%llu\n",
                            mtag, (unsigned long long) st_e1.misses, (unsigned long long) st_e1.hits);
                ++bad;
            }
            p::metal_detail::set_dq_cache_i8_enabled_for_test(-1);

            setenv("STRATA_METAL_DQ_CACHE_I8", "off", 1);
            p::dq_cache_begin_layer(stream);
            mmq.mul(dw2.ptr, 8, cn, ck_dim, 0, 1, qx2.ptr, nullptr, nullptr, cm, cm, y_ablate_env.as(), cn, stream);
            auto st_e2 = p::metal_detail::dq_cache_stats();
            if (st_e2.misses != 4 || st_e2.hits != 5) {
                std::printf("FAIL dq_cache_i8(%s) env=off touched cache: %llu/%llu\n",
                            mtag, (unsigned long long) st_e2.misses, (unsigned long long) st_e2.hits);
                ++bad;
            }
            unsetenv("STRATA_METAL_DQ_CACHE_I8");

            ck(g::stream_synchronize(stream));

            char lbl[160];
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) pack0 MISS bit-exact", mtag);
            bad += check_bit_exact(y1.read(size_t(cm) * size_t(cn)), ref_w1_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) pack1 HIT bit-exact", mtag);
            bad += check_bit_exact(y2.read(size_t(cm) * size_t(cn)), ref_w1_x2, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) xcache dw2 bit-exact", mtag);
            bad += check_bit_exact(y3.read(size_t(cm) * size_t(cn)), ref_w2_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) dual W_i8+X_i8 HIT bit-exact", mtag);
            bad += check_bit_exact(y4.read(size_t(cm) * size_t(cn)), ref_w1_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) fmt=0 FP16 MISS bit-exact", mtag);
            bad += check_bit_exact(y_fp16_a.read(size_t(cm) * size_t(cn)), ref_fp16_w1_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) fmt=0 FP16 HIT bit-exact", mtag);
            bad += check_bit_exact(y_fp16_b.read(size_t(cm) * size_t(cn)), ref_fp16_w1_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) post-FP16 INT8 HIT bit-exact", mtag);
            bad += check_bit_exact(y_back_i8.read(size_t(cm) * size_t(cn)), ref_w1_x2, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) paused bit-exact", mtag);
            bad += check_bit_exact(y_pause.read(size_t(cm) * size_t(cn)), ref_w1_x1, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) resumed HIT bit-exact", mtag);
            bad += check_bit_exact(y_resume.read(size_t(cm) * size_t(cn)), ref_w1_x2, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) layer1 WAR reuse bit-exact", mtag);
            bad += check_bit_exact(y_layer1.read(size_t(cm) * size_t(cn)), ref_w2_x2, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) ablate hook=0 bit-exact", mtag);
            bad += check_bit_exact(y_ablate_hook.read(size_t(cm) * size_t(cn)), ref_w2_x2, lbl);
            std::snprintf(lbl, sizeof(lbl), "dq_cache_i8(%s) ablate env=off bit-exact", mtag);
            bad += check_bit_exact(y_ablate_env.read(size_t(cm) * size_t(cn)), ref_w2_x2, lbl);

            p::dq_cache_end_read(stream);
            p::dq_cache_free(stream);
        }
        p::metal_detail::set_dq_cache_i8_enabled_for_test(-1);
    }

    // 13. K=256 INT8 dense support (M=256, N=1024, K=256, Q8_0 & Q4_K) with min_k=256 vs CPU reference,
    //     while default min_k=1024 keeps K=256 bit-exact on the FP16 path.
    {
        const int m = 256, n = 1024, kk = 256;
        auto x = rand_values(size_t(m) * size_t(kk), 0.7f, 0x1301ULL);
        auto wf = rand_values(size_t(n) * size_t(kk), 0.5f, 0x1302ULL);
        for (int type : {8, 12}) {
            auto qm = make_quant_matrix(type, n, kk, wf);
            auto ref = cpu_ref(qm.dwf, x, m, n, kk);
            auto y_fp16 = run_mmq(mmq, qm, x, m, 0, false, stream, 1, 256, 0);
            for (int mode : {1, 2}) {
                const char* mtag = (mode == 1) ? "k256" : "row";
                auto y_def = run_mmq(mmq, qm, x, m, mode, true, stream, 1024, 1024, 0);
                char lbl[128];
                std::snprintf(lbl, sizeof(lbl), "K=256 %s %s default min_k=1024 bit-exact FP16",
                              mtag, ggml_type_name(ggml_type(type)));
                bad += check_bit_exact(y_def, y_fp16, lbl);

                auto y_i8 = run_mmq(mmq, qm, x, m, mode, true, stream, 1, 256, 0);
                std::snprintf(lbl, sizeof(lbl), "K=256 %s %s min_k=256 vs CPU-ref",
                              mtag, ggml_type_name(ggml_type(type)));
                bad += check_accuracy(y_i8, ref, lbl);
                const size_t diffs = count_bit_diffs(y_i8, y_fp16);
                if (diffs == 0) {
                    std::printf("FAIL K=256 %s %s unexpectedly fell back to FP16 (0 diffs)\n",
                                mtag, ggml_type_name(ggml_type(type)));
                    ++bad;
                }
            }
        }
    }

    p::set_dense_i8_x_epoch(0);
    p::metal_detail::set_dq_cache_i8_enabled_for_test(-1);
    p::metal_detail::set_dense_i8_mode(-1, false, -1, -1, -1);
    g::stream_destroy(stream);
    std::printf(bad ? "FAILED (%d failures)\n" : "ALL PASSED\n", bad);
    return bad ? 1 : 0;
}
