#include "test_utils.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "mmq.hpp"
#include "draft_head_q4.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "../src/poly/repack.hpp"
#include "ggml.h"
#include "strata/gpu/metal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
namespace k=strata::kernels;
namespace p=strata::poly;
// The rows' values as Mmq::mul() saw them: q8_1 decoded, or fp16 on the matrix-unit path
std::vector<float> mmq_rows(Buffer& q,const std::vector<float>& x,int ni,int rows){
    std::vector<float> v(x.size());
    if(p::metal_detail::mm_rows(ni)){for(size_t i=0;i<x.size();++i)v[i]=float(_Float16(x[i]));return v;}
    auto qb=q.read<unsigned char>(k::native_q8_1_bytes(ni,rows));
    for(size_t i=0;i<x.size();++i){_Float16 d;std::memcpy(&d,qb.data()+(i/32)*36,2);v[i]=float(d)*reinterpret_cast<int8_t*>(qb.data())[(i/32)*36+4+i%32];}
    return v;
}
static int compare_q8_1_parity(const std::vector<unsigned char>& got, const std::vector<unsigned char>& ref,
                               int n, int rows, const char* label, float rel_tol = 2e-3f) {
    const size_t total = size_t(rows) * size_t(n);
    const size_t nblk = total / 32;
    int bad = 0;
    float max_d_err = 0.0f, max_s_err = 0.0f, max_v_err = 0.0f;
    double sum_abs_v = 0.0, sum_d = 0.0;
    for (size_t b = 0; b < nblk; ++b) {
        _Float16 dg{}, sg{}, dr{}, sr{};
        std::memcpy(&dg, got.data() + b * 36, 2);
        std::memcpy(&sg, got.data() + b * 36 + 2, 2);
        std::memcpy(&dr, ref.data() + b * 36, 2);
        std::memcpy(&sr, ref.data() + b * 36 + 2, 2);
        const float dgf = float(dg), sgf = float(sg), drf = float(dr), srf = float(sr);
        const float derr = std::abs(dgf - drf);
        const float serr = std::abs(sgf - srf);
        max_d_err = std::max(max_d_err, derr);
        max_s_err = std::max(max_s_err, serr);
        if (!std::isfinite(dgf) || !std::isfinite(sgf) ||
            derr > rel_tol * (1.0f + std::abs(drf)) ||
            serr > rel_tol * (1.0f + std::abs(srf)) + 2e-2f * std::max(dgf, drf)) {
            ++bad;
        }
        const auto* qg = reinterpret_cast<const int8_t*>(got.data() + b * 36 + 4);
        const auto* qr = reinterpret_cast<const int8_t*>(ref.data() + b * 36 + 4);
        const float step = std::max(dgf, drf);
        sum_d += double(step);
        for (int j = 0; j < 32; ++j) {
            const float vg = dgf * float(qg[j]);
            const float vr = drf * float(qr[j]);
            const float verr = std::abs(vg - vr);
            max_v_err = std::max(max_v_err, verr);
            sum_abs_v += double(verr);
            if (!std::isfinite(vg) || verr > 1.05f * step + rel_tol * (1.0f + std::abs(vr))) {
                ++bad;
            }
        }
    }
    const double mean_v_err = total ? (sum_abs_v / double(total)) : 0.0;
    const double mean_d = nblk ? (sum_d / double(nblk)) : 0.0;
    if (mean_d > 0.0 && mean_v_err > 0.25 * mean_d + 1e-4) ++bad;
    if (bad > 0) {
        std::printf("FAIL %s: %d mismatches (max_d=%g max_s=%g max_v=%g mean_v=%g mean_d=%g)\n",
                    label, bad, max_d_err, max_s_err, max_v_err, mean_v_err, mean_d);
    }
    return bad;
}

static std::vector<unsigned char> make_tiled_quant_weights(int type, int ni, int n_ff, float seed_scale) {
    const auto ty = ggml_type(type);
    ggml_quantize_init(ty);
    const int base_rows = std::min(n_ff, 256);
    std::vector<float> wf(size_t(base_rows) * size_t(ni));
    for (size_t i = 0; i < wf.size(); ++i) {
        wf[i] = seed_scale * std::sin(float(i) * 0.29f + 0.13f * seed_scale);
    }
    std::vector<float> imp(size_t(ni), 1.0f);
    const size_t base_bytes = k::native_mmvq_weight_bytes(type, ni, base_rows);
    std::vector<unsigned char> base(base_bytes);
    ggml_quantize_chunk(ty, wf.data(), base.data(), 0, base_rows, ni, imp.data());
    if (n_ff == base_rows) return base;
    const size_t row_b = base_bytes / size_t(base_rows);
    std::vector<unsigned char> full(row_b * size_t(n_ff));
    for (int r = 0; r < n_ff; ++r) {
        const int src_r = (r * 37 + (r / base_rows) * 13) % base_rows;
        std::memcpy(full.data() + size_t(r) * row_b, base.data() + size_t(src_r) * row_b, row_b);
    }
    return full;
}

static int test_fused_norm_and_dense_gu(g::Stream stream) {
    int bad = 0;
    const float eps = 1e-5f;
    g::metal::set_optimize(true);
    p::metal_detail::set_fused_norm_q8_for_test(-1);
    p::metal_detail::set_dense_gu_swiglu_for_test(-1);

    // 1. native_add_rms_norm_q8_1: no-op on zero shapes + bit-exact fallback when disabled / unoptimized
    {
        k::native_add_rms_norm_q8_1(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, eps, 256, stream);
        k::native_add_rms_norm_q8_1(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 0, eps, 256, stream);
        p::metal_detail::add_rms_norm_half(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, eps, stream);
        p::metal_detail::add_rms_norm_half(nullptr, nullptr, nullptr, nullptr, nullptr, 256, 0, eps, stream);

        const int n = 2560, rows = 4;
        auto x0 = values(size_t(rows) * n, 1.3f);
        auto addv = values(size_t(rows) * n, 0.7f);
        auto wv = values(size_t(n), 0.9f);
        Buffer dadd(addv), dw(wv);
        Buffer dx_ref(x0), dy_ref(size_t(rows) * n * 4), dq_ref(k::native_q8_1_bytes(n, rows));
        p::axpy(dadd.as(), 1.0f, dx_ref.as(), n * rows, true, stream);
        p::rms_norm(dx_ref.as(), dw.as(), dy_ref.as(), n, rows, eps, stream);
        k::native_quantize_q8_1(dy_ref.as(), dq_ref.ptr, n, rows, stream);
        ck(g::stream_synchronize(stream));
        auto rx_ref = dx_ref.read(size_t(rows) * n);
        auto ry_ref = dy_ref.read(size_t(rows) * n);
        auto rq_ref = dq_ref.read<unsigned char>(k::native_q8_1_bytes(n, rows));

        for (int mode : {0, 1}) {
            if (mode == 0) {
                g::metal::set_optimize(false);
                p::metal_detail::set_fused_norm_q8_for_test(-1);
            } else {
                g::metal::set_optimize(true);
                p::metal_detail::set_fused_norm_q8_for_test(0);
            }
            Buffer dx(x0), dy(size_t(rows) * n * 4), dq(k::native_q8_1_bytes(n, rows));
            k::native_add_rms_norm_q8_1(dx.as(), dadd.as(), dw.as(), dy.as(), dq.ptr, n, rows, eps, 256, stream);
            // Also verify q == nullptr on fallback skips quantize cleanly.
            Buffer dx2(x0), dy2(size_t(rows) * n * 4);
            k::native_add_rms_norm_q8_1(dx2.as(), dadd.as(), dw.as(), dy2.as(), nullptr, n, rows, eps, 256, stream);
            ck(g::stream_synchronize(stream));
            const char* lbl = (mode == 0) ? "norm_q8 fallback optimize=0" : "norm_q8 fallback env=0";
            bad += compare(dx.read(rx_ref.size()), rx_ref, lbl, 0.0f);
            bad += compare(dy.read(ry_ref.size()), ry_ref, lbl, 0.0f);
            bad += compare(dy2.read(ry_ref.size()), ry_ref, "norm_q8 fallback q=null", 0.0f);
            auto rq = dq.read<unsigned char>(rq_ref.size());
            if (rq != rq_ref) {
                std::printf("FAIL %s: q8 bytes differ from 3-kernel fallback\n", lbl);
                ++bad;
            }
        }
        g::metal::set_optimize(true);
        p::metal_detail::set_fused_norm_q8_for_test(-1);
    }

    // 2. native_add_rms_norm_q8_1 fused parity across shapes (explicitly both with_add = false and true,
    //    including even/prefill rows, non-power-of-2 SG count n=96, and nblocks=128->129 boundary n=4128)
    {
        const int ns[] = {32, 96, 128, 1024, 2560, 4096, 4128, 5120, 8192};
        const int rlist[] = {1, 2, 7, 8, 64, 512};
        int norm_checks = 0;
        for (int n : ns) {
            auto wv = values(size_t(n), 1.1f);
            Buffer dw(wv);
            for (int rows : rlist) {
                auto x0 = values(size_t(rows) * n, 1.2f);
                auto addv = values(size_t(rows) * n, 0.6f);
                Buffer dadd(addv);
                Buffer dy_ref(size_t(rows) * n * 4), dy_fus(size_t(rows) * n * 4);
                Buffer dq_ref(k::native_q8_1_bytes(n, rows)), dq_fus(k::native_q8_1_bytes(n, rows));
                for (bool with_add : {false, true}) {
                    Buffer dx_ref(x0), dx_fus(x0);
                    p::metal_detail::set_fused_norm_q8_for_test(0);
                    k::native_add_rms_norm_q8_1(dx_ref.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                dy_ref.as(), dq_ref.ptr, n, rows, eps, 256, stream);
                    p::metal_detail::set_fused_norm_q8_for_test(1);
                    k::native_add_rms_norm_q8_1(dx_fus.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                dy_fus.as(), dq_fus.ptr, n, rows, eps, 256, stream);
                    ck(g::stream_synchronize(stream));

                    auto rx_r = dx_ref.read(size_t(rows) * n), rx_f = dx_fus.read(size_t(rows) * n);
                    auto ry_r = dy_ref.read(size_t(rows) * n), ry_f = dy_fus.read(size_t(rows) * n);
                    auto rq_r = dq_ref.read<unsigned char>(k::native_q8_1_bytes(n, rows));
                    auto rq_f = dq_fus.read<unsigned char>(k::native_q8_1_bytes(n, rows));

                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "norm_q8 n=%d r=%d add=%d", n, rows, int(with_add));
                    int lbad = 0;
                    for (size_t i = 0; i < rx_r.size(); ++i) {
                        if (rx_f[i] != rx_r[i]) { ++lbad; break; }
                    }
                    if (lbad) { std::printf("FAIL %s: x mismatch\n", lbl); bad += lbad; }
                    float max_y = 0.0f;
                    int ybad = 0;
                    for (size_t i = 0; i < ry_r.size(); ++i) {
                        const float d = std::abs(ry_f[i] - ry_r[i]);
                        max_y = std::max(max_y, d);
                        if (!std::isfinite(ry_f[i]) || d > 2e-5f * (1.0f + std::abs(ry_r[i]))) ++ybad;
                    }
                    if (ybad) {
                        std::printf("FAIL %s: y %d mismatches max=%g\n", lbl, ybad, max_y);
                        bad += ybad;
                    }
                    bad += compare_q8_1_parity(rq_f, rq_r, n, rows, lbl, 2e-3f);
                    ++norm_checks;
                }
            }
        }
        p::metal_detail::set_fused_norm_q8_for_test(-1);
        std::printf("native_add_rms_norm_q8_1 grid parity: %d shape/add configs checked\n", norm_checks);
    }

    // 3. Pointer combinations (add/w/y/q null vs non-null, x == y, add == x) + upfront validation without mutating x
    {
        for (int n : {2560, 4128, 5120}) {
            const int rows = 7;
            auto x0 = values(size_t(rows) * n, 1.4f);
            auto addv = values(size_t(rows) * n, 0.5f);
            auto wv = values(size_t(n), 0.85f);
            Buffer dadd(addv), dw(wv);
            for (bool with_add : {false, true}) {
                for (bool with_w : {true, false}) {
                    Buffer dx_ref(x0), dy_ref(size_t(rows) * n * 4), dq_ref(k::native_q8_1_bytes(n, rows));
                    p::metal_detail::set_fused_norm_q8_for_test(0);
                    k::native_add_rms_norm_q8_1(dx_ref.as(), with_add ? dadd.as() : nullptr,
                                                with_w ? dw.as() : nullptr,
                                                dy_ref.as(), dq_ref.ptr, n, rows, eps, 256, stream);
                    ck(g::stream_synchronize(stream));
                    auto rx_ref = dx_ref.read(size_t(rows) * n);
                    auto ry_ref = dy_ref.read(size_t(rows) * n);
                    auto rq_ref = dq_ref.read<unsigned char>(k::native_q8_1_bytes(n, rows));

                    p::metal_detail::set_fused_norm_q8_for_test(1);
                    // y == nullptr, q != nullptr
                    {
                        Buffer dx(x0), dq(k::native_q8_1_bytes(n, rows));
                        k::native_add_rms_norm_q8_1(dx.as(), with_add ? dadd.as() : nullptr,
                                                    with_w ? dw.as() : nullptr,
                                                    nullptr, dq.ptr, n, rows, eps, 256, stream);
                        ck(g::stream_synchronize(stream));
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "norm_q8 y=null n=%d add=%d w=%d", n, int(with_add), int(with_w));
                        bad += compare(dx.read(rx_ref.size()), rx_ref, lbl, 0.0f);
                        bad += compare_q8_1_parity(dq.read<unsigned char>(rq_ref.size()), rq_ref, n, rows, lbl, 2e-3f);
                    }
                    // y != nullptr, q == nullptr
                    {
                        Buffer dx(x0), dy(size_t(rows) * n * 4);
                        k::native_add_rms_norm_q8_1(dx.as(), with_add ? dadd.as() : nullptr,
                                                    with_w ? dw.as() : nullptr,
                                                    dy.as(), nullptr, n, rows, eps, 256, stream);
                        ck(g::stream_synchronize(stream));
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "norm_q8 q=null n=%d add=%d w=%d", n, int(with_add), int(with_w));
                        bad += compare(dx.read(rx_ref.size()), rx_ref, lbl, 0.0f);
                        bad += compare(dy.read(ry_ref.size()), ry_ref, lbl, 2e-5f);
                    }
                    // x == y aliasing!
                    {
                        Buffer dx(x0), dq(k::native_q8_1_bytes(n, rows));
                        k::native_add_rms_norm_q8_1(dx.as(), with_add ? dadd.as() : nullptr,
                                                    with_w ? dw.as() : nullptr,
                                                    dx.as(), dq.ptr, n, rows, eps, 256, stream);
                        ck(g::stream_synchronize(stream));
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "norm_q8 x==y n=%d add=%d w=%d", n, int(with_add), int(with_w));
                        bad += compare(dx.read(ry_ref.size()), ry_ref, lbl, 2e-5f);
                        bad += compare_q8_1_parity(dq.read<unsigned char>(rq_ref.size()), rq_ref, n, rows, lbl, 2e-3f);
                    }
                }
            }
            // add == x aliasing (x += x, then RMS norm + Q8_1)
            {
                Buffer dx_ref(x0), dy_ref(size_t(rows) * n * 4), dq_ref(k::native_q8_1_bytes(n, rows));
                Buffer dx_fus(x0), dy_fus(size_t(rows) * n * 4), dq_fus(k::native_q8_1_bytes(n, rows));
                p::metal_detail::set_fused_norm_q8_for_test(0);
                k::native_add_rms_norm_q8_1(dx_ref.as(), dx_ref.as(), dw.as(), dy_ref.as(), dq_ref.ptr, n, rows, eps, 256, stream);
                p::metal_detail::set_fused_norm_q8_for_test(1);
                k::native_add_rms_norm_q8_1(dx_fus.as(), dx_fus.as(), dw.as(), dy_fus.as(), dq_fus.ptr, n, rows, eps, 256, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "norm_q8 add==x n=%d", n);
                bad += compare(dx_fus.read(x0.size()), dx_ref.read(x0.size()), lbl, 0.0f);
                bad += compare(dy_fus.read(x0.size()), dy_ref.read(x0.size()), lbl, 2e-5f);
                bad += compare_q8_1_parity(dq_fus.read<unsigned char>(k::native_q8_1_bytes(n, rows)),
                                           dq_ref.read<unsigned char>(k::native_q8_1_bytes(n, rows)), n, rows, lbl, 2e-3f);
            }
        }
        // Upfront validation: invalid calls must throw std::invalid_argument BEFORE mutating x
        {
            auto expect_throw_no_mutate = [&](const char* lbl, Buffer& dx, const std::vector<float>& orig, auto&& fn) {
                bool threw = false;
                try { fn(); } catch (const std::invalid_argument&) { threw = true; }
                ck(g::stream_synchronize(stream));
                if (!threw) { std::printf("FAIL %s: did not throw std::invalid_argument\n", lbl); ++bad; }
                if (dx.read(orig.size()) != orig) { std::printf("FAIL %s: mutated x before throwing\n", lbl); ++bad; }
            };
            const int bad_n = 40, rows = 3;
            auto x0 = values(size_t(rows) * bad_n, 1.2f);
            auto addv = values(size_t(rows) * bad_n, 0.5f);
            auto wv = values(size_t(bad_n), 0.9f);
            Buffer dx(x0), dadd(addv), dw(wv), dy(size_t(rows) * bad_n * 4), dq(256);
            expect_throw_no_mutate("norm_q8 n%32!=0 with q", dx, x0, [&] {
                k::native_add_rms_norm_q8_1(dx.as(), dadd.as(), dw.as(), dy.as(), dq.ptr, bad_n, rows, eps, 256, stream);
            });
            // null x
            {
                bool threw = false;
                try {
                    k::native_add_rms_norm_q8_1(nullptr, dadd.as(), dw.as(), dy.as(), dq.ptr, 64, rows, eps, 256, stream);
                } catch (const std::invalid_argument&) { threw = true; }
                if (!threw) { std::printf("FAIL norm_q8 null x: did not throw\n"); ++bad; }
            }
            // fallback (toggle=0 and optimize=0) with y==nullptr && q!=nullptr must throw BEFORE axpy mutates x
            const int gn = 64;
            auto gx0 = values(size_t(rows) * gn, 1.3f), gadd = values(size_t(rows) * gn, 0.4f), gw = values(size_t(gn), 0.9f);
            Buffer gdx(gx0), gdadd(gadd), gdw(gw), gdq(k::native_q8_1_bytes(gn, rows));
            p::metal_detail::set_fused_norm_q8_for_test(0);
            expect_throw_no_mutate("norm_q8 fallback env=0 y=null q!=null", gdx, gx0, [&] {
                k::native_add_rms_norm_q8_1(gdx.as(), gdadd.as(), gdw.as(), nullptr, gdq.ptr, gn, rows, eps, 256, stream);
            });
            p::metal_detail::set_fused_norm_q8_for_test(-1);
            g::metal::set_optimize(false);
            expect_throw_no_mutate("norm_q8 fallback opt=0 y=null q!=null", gdx, gx0, [&] {
                k::native_add_rms_norm_q8_1(gdx.as(), gdadd.as(), gdw.as(), nullptr, gdq.ptr, gn, rows, eps, 256, stream);
            });
            g::metal::set_optimize(true);
        }
        p::metal_detail::set_fused_norm_q8_for_test(-1);
    }

    // 4. Graph capture RAW/WAR/WAW chain for native_add_rms_norm_q8_1:
    //    axpy (upstream producer) -> native_add_rms_norm_q8_1 (normal + x==y) -> native_mmvq (downstream consumer)
    {
        for (int n : {2560, 5120}) {
            const int rows = 4, no = 64;
            auto x_a = values(size_t(rows) * n, 1.1f);
            auto x_b = values(size_t(rows) * n, 1.7f);
            auto deltav = values(size_t(rows) * n, 0.25f);
            auto addv = values(size_t(rows) * n, 0.4f);
            auto wv = values(size_t(n), 0.95f);
            auto wmm_b = make_tiled_quant_weights(GGML_TYPE_Q4_K, n, no, 0.35f);
            Buffer dwmm(wmm_b.size()); dwmm.put(wmm_b.data(), wmm_b.size());
            Buffer dx(x_a), ddelta(deltav), dadd(addv), dw(wv);
            Buffer dy(size_t(rows) * n * 4), dq(k::native_q8_1_bytes(n, rows)), dout(size_t(rows) * no * 4);
            Buffer dx_alias(x_a), dq_alias(k::native_q8_1_bytes(n, rows)), dout_alias(size_t(rows) * no * 4);

            p::metal_detail::set_fused_norm_q8_for_test(1);
            ck(g::begin_capture(stream));
            p::axpy(ddelta.as(), 1.0f, dx.as(), n * rows, true, stream);
            k::native_add_rms_norm_q8_1(dx.as(), dadd.as(), dw.as(), dy.as(), dq.ptr, n, rows, eps, 256, stream);
            k::native_mmvq(GGML_TYPE_Q4_K, dwmm.ptr, dq.ptr, dout.as(), n, no, rows, stream);
            p::axpy(ddelta.as(), 1.0f, dx_alias.as(), n * rows, true, stream);
            k::native_add_rms_norm_q8_1(dx_alias.as(), dadd.as(), dw.as(), dx_alias.as(), dq_alias.ptr, n, rows, eps, 256, stream);
            k::native_mmvq(GGML_TYPE_Q4_K, dwmm.ptr, dq_alias.ptr, dout_alias.as(), n, no, rows, stream);
            g::Graph gr = nullptr;
            ck(g::end_capture(stream, &gr));
            p::metal_detail::set_fused_norm_q8_for_test(-1);
            g::GraphExec ex = nullptr;
            ck(g::graph_instantiate(&ex, gr));
            g::graph_destroy(gr);

            for (int run = 0; run < 2; ++run) {
                const auto& xin = (run == 0) ? x_a : x_b;
                dx.put(xin.data(), xin.size() * 4);
                dx_alias.put(xin.data(), xin.size() * 4);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));

                Buffer rx(xin), ry(size_t(rows) * n * 4), rq(k::native_q8_1_bytes(n, rows)), rout(size_t(rows) * no * 4);
                p::axpy(ddelta.as(), 1.0f, rx.as(), n * rows, true, stream);
                p::metal_detail::set_fused_norm_q8_for_test(0);
                k::native_add_rms_norm_q8_1(rx.as(), dadd.as(), dw.as(), ry.as(), rq.ptr, n, rows, eps, 256, stream);
                p::metal_detail::set_fused_norm_q8_for_test(-1);
                k::native_mmvq(GGML_TYPE_Q4_K, dwmm.ptr, rq.ptr, rout.as(), n, no, rows, stream);
                ck(g::stream_synchronize(stream));

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "norm_q8 graph chain n=%d run=%d", n, run);
                bad += compare(dx.read(xin.size()), rx.read(xin.size()), lbl, 0.0f);
                bad += compare(dy.read(xin.size()), ry.read(xin.size()), lbl, 2e-5f);
                bad += compare_q8_1_parity(dq.read<unsigned char>(k::native_q8_1_bytes(n, rows)),
                                           rq.read<unsigned char>(k::native_q8_1_bytes(n, rows)), n, rows, lbl, 2e-3f);
                auto rout_v = rout.read(size_t(rows) * no);
                bad += compare(dout.read(rout_v.size()), rout_v, "norm_q8 graph mmvq", 2e-3f);
                bad += compare(dx_alias.read(xin.size()), ry.read(xin.size()), "norm_q8 graph x==y", 2e-5f);
                bad += compare_q8_1_parity(dq_alias.read<unsigned char>(k::native_q8_1_bytes(n, rows)),
                                           rq.read<unsigned char>(k::native_q8_1_bytes(n, rows)), n, rows, "norm_q8 graph x==y", 2e-3f);
                bad += compare(dout_alias.read(rout_v.size()), rout_v, "norm_q8 graph x==y mmvq", 2e-3f);
            }
            ck(g::graph_exec_destroy(ex));
        }
    }

    // 5. add_rms_norm_half vs axpy + rms_norm + to_half across n={2560, 4096, 5120}, rows={1, 64, 512}
    //    plus x==y aliasing, w==nullptr, graph capture, and upfront validation without mutating x
    {
        int half_checks = 0;
        for (int n : {2560, 4096, 5120}) {
            auto wv = values(size_t(n), 0.9f);
            Buffer dw(wv);
            for (int rows : {1, 64, 512}) {
                for (bool with_add : {false, true}) {
                    auto x0 = values(size_t(rows) * n, 1.25f);
                    auto addv = values(size_t(rows) * n, 0.55f);
                    Buffer dx_ref(x0), dx_fus(x0), dadd(addv);
                    Buffer dy_ref(size_t(rows) * n * 4), dy_fus(size_t(rows) * n * 4);
                    Buffer dh_ref(size_t(rows) * n * 2), dh_fus(size_t(rows) * n * 2);

                    if (with_add) p::axpy(dadd.as(), 1.0f, dx_ref.as(), n * rows, true, stream);
                    p::rms_norm(dx_ref.as(), dw.as(), dy_ref.as(), n, rows, eps, stream);
                    p::metal_detail::to_half(dy_ref.as(), dh_ref.ptr, n, n, rows, stream);

                    p::metal_detail::set_fused_norm_q8_for_test(1);
                    p::metal_detail::add_rms_norm_half(dx_fus.as(), with_add ? dadd.as() : nullptr,
                                                       dw.as(), dy_fus.as(), dh_fus.ptr, n, rows, eps, stream);
                    p::metal_detail::set_fused_norm_q8_for_test(-1);
                    ck(g::stream_synchronize(stream));

                    auto h_r = dh_ref.read<_Float16>(size_t(rows) * n);
                    auto h_f = dh_fus.read<_Float16>(size_t(rows) * n);
                    auto y_r = dy_ref.read(size_t(rows) * n);
                    auto y_f = dy_fus.read(size_t(rows) * n);
                    float max_h = 0.0f;
                    int hbad = 0;
                    for (size_t i = 0; i < h_r.size(); ++i) {
                        const float d = std::abs(float(h_f[i]) - float(h_r[i]));
                        max_h = std::max(max_h, d);
                        if (!std::isfinite(float(h_f[i])) || d > 2e-3f * (1.0f + std::abs(float(h_r[i])))) ++hbad;
                    }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "add_rms_norm_half n=%d r=%d add=%d", n, rows, int(with_add));
                    if (hbad) {
                        std::printf("FAIL %s: half %d mismatches max=%g\n", lbl, hbad, max_h);
                        bad += hbad;
                    }
                    int ybad = 0;
                    for (size_t i = 0; i < y_r.size(); ++i) {
                        if (std::abs(y_f[i] - y_r[i]) > 2e-5f * (1.0f + std::abs(y_r[i]))) ++ybad;
                    }
                    if (ybad) { std::printf("FAIL %s: y %d mismatches\n", lbl, ybad); bad += ybad; }
                    if (with_add) {
                        auto x_r = dx_ref.read(size_t(rows) * n);
                        auto x_f = dx_fus.read(size_t(rows) * n);
                        if (x_r != x_f) { std::printf("FAIL %s: x mismatch\n", lbl); ++bad; }
                    }
                    ++half_checks;
                }
            }
        }
        // x == y aliasing, w == nullptr, and !optimize() fallback for add_rms_norm_half
        for (int n : {2560, 5120}) {
            const int rows = 8;
            auto x0 = values(size_t(rows) * n, 1.1f), addv = values(size_t(rows) * n, 0.3f), wv = values(size_t(n), 0.9f);
            Buffer dadd(addv), dw(wv);
            for (bool with_add : {false, true}) {
                for (bool with_w : {true, false}) {
                    Buffer dx_ref(x0), dy_ref(size_t(rows) * n * 4), dh_ref(size_t(rows) * n * 2);
                    g::metal::set_optimize(false);
                    p::metal_detail::add_rms_norm_half(dx_ref.as(), with_add ? dadd.as() : nullptr,
                                                       with_w ? dw.as() : nullptr,
                                                       dy_ref.as(), dh_ref.ptr, n, rows, eps, stream);
                    g::metal::set_optimize(true);

                    Buffer dx_alias(x0), dh_alias(size_t(rows) * n * 2);
                    p::metal_detail::set_fused_norm_q8_for_test(1);
                    p::metal_detail::add_rms_norm_half(dx_alias.as(), with_add ? dadd.as() : nullptr,
                                                       with_w ? dw.as() : nullptr,
                                                       dx_alias.as(), dh_alias.ptr, n, rows, eps, stream);
                    p::metal_detail::set_fused_norm_q8_for_test(-1);
                    ck(g::stream_synchronize(stream));

                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "add_rms_norm_half x==y n=%d add=%d w=%d", n, int(with_add), int(with_w));
                    bad += compare(dx_alias.read(x0.size()), dy_ref.read(x0.size()), lbl, 2e-5f);
                    auto hr = dh_ref.read<_Float16>(x0.size()), hf = dh_alias.read<_Float16>(x0.size());
                    int hbad = 0;
                    for (size_t i = 0; i < hr.size(); ++i)
                        if (std::abs(float(hf[i]) - float(hr[i])) > 2e-3f * (1.0f + std::abs(float(hr[i])))) ++hbad;
                    if (hbad) { std::printf("FAIL %s: half %d mismatches\n", lbl, hbad); bad += hbad; }
                }
            }
        }
        // Graph capture for add_rms_norm_half (upstream axpy -> add_rms_norm_half)
        {
            const int n = 2560, rows = 8;
            auto xa = values(size_t(rows) * n, 1.0f), xb = values(size_t(rows) * n, 1.6f);
            auto deltav = values(size_t(rows) * n, 0.2f), addv = values(size_t(rows) * n, 0.45f), wv = values(size_t(n), 0.9f);
            Buffer dx(xa), ddelta(deltav), dadd(addv), dw(wv), dy(size_t(rows) * n * 4), dh(size_t(rows) * n * 2);
            p::metal_detail::set_fused_norm_q8_for_test(1);
            ck(g::begin_capture(stream));
            p::axpy(ddelta.as(), 1.0f, dx.as(), n * rows, true, stream);
            p::metal_detail::add_rms_norm_half(dx.as(), dadd.as(), dw.as(), dy.as(), dh.ptr, n, rows, eps, stream);
            g::Graph gr = nullptr;
            ck(g::end_capture(stream, &gr));
            p::metal_detail::set_fused_norm_q8_for_test(-1);
            g::GraphExec ex = nullptr;
            ck(g::graph_instantiate(&ex, gr));
            g::graph_destroy(gr);
            for (int run = 0; run < 2; ++run) {
                const auto& xin = (run == 0) ? xa : xb;
                dx.put(xin.data(), xin.size() * 4);
                ck(g::graph_launch(ex, stream));
                Buffer rx(xin), ry(size_t(rows) * n * 4), rh(size_t(rows) * n * 2);
                p::axpy(ddelta.as(), 1.0f, rx.as(), n * rows, true, stream);
                p::metal_detail::set_fused_norm_q8_for_test(0);
                p::metal_detail::add_rms_norm_half(rx.as(), dadd.as(), dw.as(), ry.as(), rh.ptr, n, rows, eps, stream);
                p::metal_detail::set_fused_norm_q8_for_test(-1);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "add_rms_norm_half graph run=%d", run);
                bad += compare(dx.read(xin.size()), rx.read(xin.size()), lbl, 0.0f);
                bad += compare(dy.read(xin.size()), ry.read(xin.size()), lbl, 2e-5f);
                auto hr = rh.read<_Float16>(xin.size()), hf = dh.read<_Float16>(xin.size());
                int hbad = 0;
                for (size_t i = 0; i < hr.size(); ++i)
                    if (std::abs(float(hf[i]) - float(hr[i])) > 2e-3f * (1.0f + std::abs(float(hr[i])))) ++hbad;
                if (hbad) { std::printf("FAIL %s: half %d mismatches\n", lbl, hbad); bad += hbad; }
            }
            ck(g::graph_exec_destroy(ex));
        }
        // Upfront validation for add_rms_norm_half: throws BEFORE mutating x on n%4!=0, y==nullptr (both paths), null x
        {
            auto expect_throw_no_mutate = [&](const char* lbl, Buffer& dx, const std::vector<float>& orig, auto&& fn) {
                bool threw = false;
                try { fn(); } catch (const std::invalid_argument&) { threw = true; }
                ck(g::stream_synchronize(stream));
                if (!threw) { std::printf("FAIL %s: did not throw std::invalid_argument\n", lbl); ++bad; }
                if (dx.read(orig.size()) != orig) { std::printf("FAIL %s: mutated x before throwing\n", lbl); ++bad; }
            };
            const int rows = 3;
            for (int bad_n : {2, 34}) {
                auto x0 = values(size_t(rows) * bad_n, 1.1f), addv = values(size_t(rows) * bad_n, 0.5f), wv = values(size_t(bad_n), 0.9f);
                Buffer dx(x0), dadd(addv), dw(wv), dy(size_t(rows) * bad_n * 4), dh(size_t(rows) * bad_n * 2);
                expect_throw_no_mutate("add_rms_norm_half n%4!=0", dx, x0, [&] {
                    p::metal_detail::add_rms_norm_half(dx.as(), dadd.as(), dw.as(), dy.as(), dh.ptr, bad_n, rows, eps, stream);
                });
            }
            const int gn = 64;
            auto gx0 = values(size_t(rows) * gn, 1.2f), gadd = values(size_t(rows) * gn, 0.4f), gw = values(size_t(gn), 0.9f);
            Buffer gdx(gx0), gdadd(gadd), gdw(gw), gdh(size_t(rows) * gn * 2);
            for (int fused_mode : {1, 0}) {
                p::metal_detail::set_fused_norm_q8_for_test(fused_mode);
                expect_throw_no_mutate(fused_mode ? "add_rms_norm_half fused y=null" : "add_rms_norm_half fallback y=null",
                                       gdx, gx0, [&] {
                    p::metal_detail::add_rms_norm_half(gdx.as(), gdadd.as(), gdw.as(), nullptr, gdh.ptr, gn, rows, eps, stream);
                });
            }
            p::metal_detail::set_fused_norm_q8_for_test(-1);
            bool threw_null_x = false;
            try {
                p::metal_detail::add_rms_norm_half(nullptr, gdadd.as(), gdw.as(), gdx.as(), gdh.ptr, gn, rows, eps, stream);
            } catch (const std::invalid_argument&) { threw_null_x = true; }
            if (!threw_null_x) { std::printf("FAIL add_rms_norm_half null x: did not throw\n"); ++bad; }
        }
        std::printf("add_rms_norm_half parity: %d configs + aliasing/graph/validation checked\n", half_checks);
    }

    // 6. dense_gu_swiglu_q8 gate checks + parity across Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8)
    {
        // Negative capability checks
        if (p::metal_detail::dense_gu_swiglu_q8_supported(2, 256, 32, 1) ||
            p::metal_detail::dense_gu_swiglu_q8_supported(23, 256, 32, 1) ||
            p::metal_detail::dense_gu_swiglu_q8_supported(12, 256, 32, 0) ||
            p::metal_detail::dense_gu_swiglu_q8_supported(12, 256, 32, 9) ||
            p::metal_detail::dense_gu_swiglu_q8_supported(12, 128, 32, 1) ||
            p::metal_detail::dense_gu_swiglu_q8_supported(12, 256, 16, 1)) {
            std::printf("FAIL: dense_gu_swiglu_q8_supported accepted invalid shape/type\n");
            ++bad;
        }
        g::metal::set_optimize(false);
        if (p::metal_detail::dense_gu_swiglu_q8_supported(12, 256, 32, 1)) {
            std::printf("FAIL: dense_gu_swiglu_q8_supported true with optimize=false\n");
            ++bad;
        }
        g::metal::set_optimize(true);
        p::metal_detail::set_dense_gu_swiglu_for_test(0);
        if (p::metal_detail::dense_gu_swiglu_q8_supported(12, 256, 32, 1)) {
            std::printf("FAIL: dense_gu_swiglu_q8_supported true with toggle=0\n");
            ++bad;
        }
        p::metal_detail::set_dense_gu_swiglu_for_test(1);

        struct ShapeCase { int ni, n_ff; std::vector<int> rows; };
        const std::vector<ShapeCase> cases = {
            {256,  32,    {1, 2, 3, 4, 5, 6, 7, 8}},
            {2560, 256,   {1, 2, 3, 4, 5, 6, 7, 8}},
            {4096, 1024,  {1, 2, 3, 5, 8}},
            {2560, 10496, {1, 2, 4, 7, 8}},
        };
        int gu_checks = 0;
        for (int type : {12, 13, 14, 8}) {
            const char* tname = ggml_type_name(ggml_type(type));
            for (const auto& sc : cases) {
                auto wg_bytes = make_tiled_quant_weights(type, sc.ni, sc.n_ff, 0.35f);
                auto wu_bytes = make_tiled_quant_weights(type, sc.ni, sc.n_ff, 0.55f);
                Buffer dwg(wg_bytes.size()), dwu(wu_bytes.size());
                dwg.put(wg_bytes.data(), wg_bytes.size());
                dwu.put(wu_bytes.data(), wu_bytes.size());

                const int max_r = 8;
                auto x_all = values(size_t(max_r) * sc.ni, 0.5f);
                Buffer dx_all(x_all), dqx_all(k::native_q8_1_bytes(sc.ni, max_r));
                k::native_quantize_q8_1(dx_all.as(), dqx_all.ptr, sc.ni, max_r, stream);

                Buffer dg(size_t(max_r) * sc.n_ff * 4), du(size_t(max_r) * sc.n_ff * 4);
                Buffer dq_ref(k::native_q8_1_bytes(sc.n_ff, max_r));
                Buffer dq_fus(k::native_q8_1_bytes(sc.n_ff, max_r));

                for (int rows : sc.rows) {
                    k::native_mmvq(type, dwg.ptr, dqx_all.ptr, dg.as(), sc.ni, sc.n_ff, rows, stream);
                    k::native_mmvq(type, dwu.ptr, dqx_all.ptr, du.as(), sc.ni, sc.n_ff, rows, stream);
                    k::native_swiglu_quantize_q8_1(dg.as(), du.as(), dq_ref.ptr, sc.n_ff, rows, stream);

                    const bool ok = p::metal_detail::dense_gu_swiglu_q8(
                        type, dwg.ptr, dwu.ptr, dqx_all.ptr, dq_fus.ptr, rows, sc.ni, sc.n_ff, stream);
                    if (!ok) {
                        std::printf("FAIL dense_gu_swiglu_q8 returned false for %s ni=%d n_ff=%d r=%d\n",
                                    tname, sc.ni, sc.n_ff, rows);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(stream));
                    const size_t qb = k::native_q8_1_bytes(sc.n_ff, rows);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "dense_gu_swiglu_q8 %s ni=%d n_ff=%d r=%d",
                                  tname, sc.ni, sc.n_ff, rows);
                    bad += compare_q8_1_parity(dq_fus.read<unsigned char>(qb),
                                               dq_ref.read<unsigned char>(qb),
                                               sc.n_ff, rows, lbl, 3e-3f);
                    ++gu_checks;
                }
            }

            // Graph capture RAW/WAR/WAW chain for each type at rows = 1, 4, 8:
            // native_quantize_q8_1 (upstream producer) -> dense_gu_swiglu_q8 -> native_mmvq (downstream consumer)
            {
                const int gni = 2560, gff = 256, gdown = 64;
                auto wg_b = make_tiled_quant_weights(type, gni, gff, 0.4f);
                auto wu_b = make_tiled_quant_weights(type, gni, gff, 0.6f);
                auto wd_b = make_tiled_quant_weights(type, gff, gdown, 0.35f);
                Buffer dwg(wg_b.size()), dwu(wu_b.size()), dwd(wd_b.size());
                dwg.put(wg_b.data(), wg_b.size());
                dwu.put(wu_b.data(), wu_b.size());
                dwd.put(wd_b.data(), wd_b.size());
                for (int rows : {1, 4, 8}) {
                    auto xa = values(size_t(rows) * gni, 0.45f);
                    auto xb = values(size_t(rows) * gni, 0.75f);
                    Buffer dx(xa), dqx(k::native_q8_1_bytes(gni, rows));
                    Buffer dq_fus(k::native_q8_1_bytes(gff, rows)), dout_fus(size_t(rows) * gdown * 4);
                    Buffer dg(size_t(rows) * gff * 4), du(size_t(rows) * gff * 4);
                    Buffer dq_ref(k::native_q8_1_bytes(gff, rows)), dout_ref(size_t(rows) * gdown * 4);

                    ck(g::begin_capture(stream));
                    k::native_quantize_q8_1(dx.as(), dqx.ptr, gni, rows, stream);
                    if (!p::metal_detail::dense_gu_swiglu_q8(type, dwg.ptr, dwu.ptr, dqx.ptr, dq_fus.ptr,
                                                             rows, gni, gff, stream)) {
                        std::printf("FAIL dense_gu_swiglu_q8 graph returned false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    k::native_mmvq(type, dwd.ptr, dq_fus.ptr, dout_fus.as(), gff, gdown, rows, stream);
                    g::Graph gr = nullptr;
                    ck(g::end_capture(stream, &gr));
                    g::GraphExec ex = nullptr;
                    ck(g::graph_instantiate(&ex, gr));
                    g::graph_destroy(gr);

                    for (int run = 0; run < 2; ++run) {
                        const auto& xin = (run == 0) ? xa : xb;
                        dx.put(xin.data(), xin.size() * 4);
                        ck(g::graph_launch(ex, stream));
                        k::native_mmvq(type, dwg.ptr, dqx.ptr, dg.as(), gni, gff, rows, stream);
                        k::native_mmvq(type, dwu.ptr, dqx.ptr, du.as(), gni, gff, rows, stream);
                        k::native_swiglu_quantize_q8_1(dg.as(), du.as(), dq_ref.ptr, gff, rows, stream);
                        k::native_mmvq(type, dwd.ptr, dq_ref.ptr, dout_ref.as(), gff, gdown, rows, stream);
                        ck(g::stream_synchronize(stream));
                        const size_t qb = k::native_q8_1_bytes(gff, rows);
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "dense_gu_swiglu_q8 graph chain %s r=%d run=%d", tname, rows, run);
                        bad += compare_q8_1_parity(dq_fus.read<unsigned char>(qb),
                                                   dq_ref.read<unsigned char>(qb),
                                                   gff, rows, lbl, 3e-3f);
                        bad += compare(dout_fus.read(size_t(rows) * gdown),
                                       dout_ref.read(size_t(rows) * gdown), lbl, 5e-3f);
                    }
                    ck(g::graph_exec_destroy(ex));
                }
            }

            // Edge cases for dense_gu_swiglu_q8:
            // (a) extreme negative gate (g < -90, zero NaN under MathModeSafe),
            // (b) all-zero input x,
            // (c) poisoned tail rows past rows < 8 (zero OOB writes)
            {
                const int eni = 256, eff = 64;
                const auto ty = ggml_type(type);
                ggml_quantize_init(ty);
                std::vector<float> imp(size_t(eni), 1.0f);
                std::vector<float> wg_neg(size_t(eff) * eni, -2.0f);
                std::vector<float> wu_pos(size_t(eff) * eni,  1.5f);
                const size_t wb = k::native_mmvq_weight_bytes(type, eni, eff);
                std::vector<unsigned char> wg_q(wb), wu_q(wb);
                ggml_quantize_chunk(ty, wg_neg.data(), wg_q.data(), 0, eff, eni, imp.data());
                ggml_quantize_chunk(ty, wu_pos.data(), wu_q.data(), 0, eff, eni, imp.data());
                Buffer dwg(wb), dwu(wb);
                dwg.put(wg_q.data(), wb);
                dwu.put(wu_q.data(), wb);

                // (a) Extreme negative gate (g ~ -768 < -90) -> exact 0 Q8_1 output, zero NaN/Inf
                std::vector<float> x_pos(size_t(4) * eni, 1.5f);
                Buffer dx_pos(x_pos), dqx_pos(k::native_q8_1_bytes(eni, 4));
                k::native_quantize_q8_1(dx_pos.as(), dqx_pos.ptr, eni, 4, stream);
                for (int rows : {1, 4}) {
                    const size_t qb = k::native_q8_1_bytes(eff, rows);
                    Buffer dq_out(qb);
                    if (!p::metal_detail::dense_gu_swiglu_q8(type, dwg.ptr, dwu.ptr, dqx_pos.ptr, dq_out.ptr,
                                                             rows, eni, eff, stream)) {
                        std::printf("FAIL dense_gu_swiglu_q8 neg-gate false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    ck(g::stream_synchronize(stream));
                    auto out_b = dq_out.read<unsigned char>(qb);
                    const size_t nblk = size_t(rows) * size_t(eff / 32);
                    int ebad = 0;
                    for (size_t b = 0; b < nblk; ++b) {
                        _Float16 d{}, s{};
                        std::memcpy(&d, out_b.data() + b * 36, 2);
                        std::memcpy(&s, out_b.data() + b * 36 + 2, 2);
                        if (!std::isfinite(float(d)) || !std::isfinite(float(s)) || float(d) != 0.0f || float(s) != 0.0f)
                            ++ebad;
                        for (int j = 0; j < 32; ++j) if (out_b[b * 36 + 4 + size_t(j)] != 0) ++ebad;
                    }
                    if (ebad) {
                        std::printf("FAIL dense_gu_swiglu_q8 neg-gate %s r=%d: %d non-zero/NaN bytes\n", tname, rows, ebad);
                        bad += ebad;
                    }
                }

                // (b) All-zero input x -> exact 0 Q8_1 output
                std::vector<float> x_zero(size_t(4) * eni, 0.0f);
                Buffer dx_zero(x_zero), dqx_zero(k::native_q8_1_bytes(eni, 4));
                k::native_quantize_q8_1(dx_zero.as(), dqx_zero.ptr, eni, 4, stream);
                for (int rows : {1, 4}) {
                    const size_t qb = k::native_q8_1_bytes(eff, rows);
                    Buffer dq_out(qb);
                    if (!p::metal_detail::dense_gu_swiglu_q8(type, dwg.ptr, dwu.ptr, dqx_zero.ptr, dq_out.ptr,
                                                             rows, eni, eff, stream)) {
                        std::printf("FAIL dense_gu_swiglu_q8 zero-x false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    ck(g::stream_synchronize(stream));
                    auto out_b = dq_out.read<unsigned char>(qb);
                    int zbad = 0;
                    for (unsigned char byte : out_b) if (byte != 0) ++zbad;
                    if (zbad) {
                        std::printf("FAIL dense_gu_swiglu_q8 zero-x %s r=%d: %d non-zero bytes\n", tname, rows, zbad);
                        bad += zbad;
                    }
                }

                // (c) Poisoned tail rows past rows < 8 -> zero out-of-bounds writes
                const size_t row_qb = k::native_q8_1_bytes(eff, 1);
                const size_t full_qb = row_qb * 8;
                std::vector<unsigned char> poison(full_qb, 0xA5u);
                auto x8 = values(size_t(8) * eni, 0.5f);
                Buffer dx8(x8), dqx8(k::native_q8_1_bytes(eni, 8)), dq_tail(full_qb);
                k::native_quantize_q8_1(dx8.as(), dqx8.ptr, eni, 8, stream);
                for (int rows : {1, 2, 3, 5, 7}) {
                    dq_tail.put(poison.data(), full_qb);
                    if (!p::metal_detail::dense_gu_swiglu_q8(type, dwg.ptr, dwu.ptr, dqx8.ptr, dq_tail.ptr,
                                                             rows, eni, eff, stream)) {
                        std::printf("FAIL dense_gu_swiglu_q8 tail false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    ck(g::stream_synchronize(stream));
                    auto got_b = dq_tail.read<unsigned char>(full_qb);
                    int tbad = 0;
                    for (size_t i = size_t(rows) * row_qb; i < full_qb; ++i) {
                        if (got_b[i] != 0xA5u) ++tbad;
                    }
                    if (tbad) {
                        std::printf("FAIL dense_gu_swiglu_q8 tail OOB %s r=%d: %d clobbered bytes\n", tname, rows, tbad);
                        bad += tbad;
                    }
                }
            }
        }

        // Null pointer guards + Planar Q8 registry guard (RAII cleanup)
        {
            const int pni = 256, pff = 64;
            const size_t wb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, pni, pff);
            auto wg_b = make_tiled_quant_weights(GGML_TYPE_Q8_0, pni, pff, 0.35f);
            auto wu_b = make_tiled_quant_weights(GGML_TYPE_Q8_0, pni, pff, 0.55f);
            Buffer dwg(wb), dwu(wb);
            dwg.put(wg_b.data(), wb);
            dwu.put(wu_b.data(), wb);
            Buffer dqx(k::native_q8_1_bytes(pni, 2)), dqo(k::native_q8_1_bytes(pff, 2));
            if (p::metal_detail::dense_gu_swiglu_q8(8, nullptr, dwu.ptr, dqx.ptr, dqo.ptr, 1, pni, pff, stream) ||
                p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, nullptr, dqx.ptr, dqo.ptr, 1, pni, pff, stream) ||
                p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, dwu.ptr, nullptr, dqo.ptr, 1, pni, pff, stream) ||
                p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, dwu.ptr, dqx.ptr, nullptr, 1, pni, pff, stream)) {
                std::printf("FAIL: dense_gu_swiglu_q8 accepted null pointer\n");
                ++bad;
            }
            struct ScopedPlanarReg {
                const void* ptr = nullptr;
                ScopedPlanarReg(const void* p, size_t b, int64_t ni, int64_t no) : ptr(p) {
                    p::metal_planar_q8_register(ptr, b, ni, no);
                }
                ~ScopedPlanarReg() { if (ptr) p::metal_planar_q8_unregister(ptr); }
            };
            {
                ScopedPlanarReg reg_g(dwg.ptr, wb, pni, pff);
                if (p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, dwu.ptr, dqx.ptr, dqo.ptr, 1, pni, pff, stream)) {
                    std::printf("FAIL: dense_gu_swiglu_q8 ran with registered planar w_gate\n");
                    ++bad;
                }
            }
            {
                ScopedPlanarReg reg_u(dwu.ptr, wb, pni, pff);
                if (p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, dwu.ptr, dqx.ptr, dqo.ptr, 2, pni, pff, stream)) {
                    std::printf("FAIL: dense_gu_swiglu_q8 ran with registered planar w_up\n");
                    ++bad;
                }
            }
            // Confirm clean unregistration restores dispatch
            if (!p::metal_detail::dense_gu_swiglu_q8(8, dwg.ptr, dwu.ptr, dqx.ptr, dqo.ptr, 1, pni, pff, stream)) {
                std::printf("FAIL: dense_gu_swiglu_q8 stayed blocked after planar unregister\n");
                ++bad;
            }
            ck(g::stream_synchronize(stream));
        }
        p::metal_detail::set_dense_gu_swiglu_for_test(-1);
        std::printf("dense_gu_swiglu_q8 parity: %d shape/type/row cases + 12 graphs checked\n", gu_checks);
    }

    // 7. dense_gu_geglu_q8 parity + graph capture + edge cases across Q4_K(12), Q5_K(13), Q6_K(14), Q8_0(8)
    {
        // Rollback toggle gates dense_gu_geglu_q8 the same as dense_gu_swiglu_q8
        {
            const int gni = 256, gff = 32;
            const size_t wb = k::native_mmvq_weight_bytes(GGML_TYPE_Q4_K, gni, gff);
            Buffer dwg(wb), dwu(wb), dqx(k::native_q8_1_bytes(gni, 1)), dqo(k::native_q8_1_bytes(gff, 1));
            p::metal_detail::set_dense_gu_swiglu_for_test(0);
            if (p::metal_detail::dense_gu_geglu_q8(GGML_TYPE_Q4_K, dwg.ptr, dwu.ptr, dqx.ptr, dqo.ptr,
                                                   1, gni, gff, stream)) {
                std::printf("FAIL: dense_gu_geglu_q8 ran with toggle=0\n");
                ++bad;
            }
            p::metal_detail::set_dense_gu_swiglu_for_test(1);
            if (p::metal_detail::dense_gu_geglu_q8(GGML_TYPE_Q4_K, nullptr, dwu.ptr, dqx.ptr, dqo.ptr, 1, gni, gff, stream) ||
                p::metal_detail::dense_gu_geglu_q8(GGML_TYPE_Q4_K, dwg.ptr, nullptr, dqx.ptr, dqo.ptr, 1, gni, gff, stream) ||
                p::metal_detail::dense_gu_geglu_q8(GGML_TYPE_Q4_K, dwg.ptr, dwu.ptr, nullptr, dqo.ptr, 1, gni, gff, stream) ||
                p::metal_detail::dense_gu_geglu_q8(GGML_TYPE_Q4_K, dwg.ptr, dwu.ptr, dqx.ptr, nullptr, 1, gni, gff, stream)) {
                std::printf("FAIL: dense_gu_geglu_q8 accepted null pointer\n");
                ++bad;
            }
        }

        struct GeShapeCase { int ni, n_ff; std::vector<int> rows; };
        const std::vector<GeShapeCase> cases = {
            {256,  32,    {1, 2, 4, 8}},
            {2560, 10240, {1, 2, 4, 8}},
            {2560, 12288, {1, 2, 4, 8}},
        };
        int geglu_checks = 0;
        for (int type : {12, 13, 14, 8}) {
            const char* tname = ggml_type_name(ggml_type(type));
            for (const auto& sc : cases) {
                auto wg_bytes = make_tiled_quant_weights(type, sc.ni, sc.n_ff, 0.35f);
                auto wu_bytes = make_tiled_quant_weights(type, sc.ni, sc.n_ff, 0.55f);
                Buffer dwg(wg_bytes.size()), dwu(wu_bytes.size());
                dwg.put(wg_bytes.data(), wg_bytes.size());
                dwu.put(wu_bytes.data(), wu_bytes.size());

                const int max_r = 8;
                auto x_all = values(size_t(max_r) * sc.ni, 0.5f);
                Buffer dx_all(x_all), dqx_all(k::native_q8_1_bytes(sc.ni, max_r));
                k::native_quantize_q8_1(dx_all.as(), dqx_all.ptr, sc.ni, max_r, stream);

                Buffer dg(size_t(max_r) * sc.n_ff * 4), du(size_t(max_r) * sc.n_ff * 4);
                Buffer dh(size_t(max_r) * sc.n_ff * 4);
                Buffer dq_ref(k::native_q8_1_bytes(sc.n_ff, max_r));
                Buffer dq_fus(k::native_q8_1_bytes(sc.n_ff, max_r));

                for (int rows : sc.rows) {
                    k::native_mmvq(type, dwg.ptr, dqx_all.ptr, dg.as(), sc.ni, sc.n_ff, rows, stream);
                    k::native_mmvq(type, dwu.ptr, dqx_all.ptr, du.as(), sc.ni, sc.n_ff, rows, stream);
                    p::geglu(dg.as(), du.as(), dh.as(), rows * sc.n_ff, stream);
                    k::native_quantize_q8_1(dh.as(), dq_ref.ptr, sc.n_ff, rows, stream);

                    const bool ok = p::metal_detail::dense_gu_geglu_q8(
                        type, dwg.ptr, dwu.ptr, dqx_all.ptr, dq_fus.ptr, rows, sc.ni, sc.n_ff, stream);
                    if (!ok) {
                        std::printf("FAIL dense_gu_geglu_q8 returned false for %s ni=%d n_ff=%d r=%d\n",
                                    tname, sc.ni, sc.n_ff, rows);
                        ++bad;
                        continue;
                    }
                    ck(g::stream_synchronize(stream));
                    const size_t qb = k::native_q8_1_bytes(sc.n_ff, rows);
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "dense_gu_geglu_q8 %s ni=%d n_ff=%d r=%d",
                                  tname, sc.ni, sc.n_ff, rows);
                    bad += compare_q8_1_parity(dq_fus.read<unsigned char>(qb),
                                               dq_ref.read<unsigned char>(qb),
                                               sc.n_ff, rows, lbl, 1e-3f);
                    ++geglu_checks;
                }
            }

            // Graph capture chain: native_quantize_q8_1 -> dense_gu_geglu_q8 -> native_mmvq
            {
                const int gni = 2560, gff = 256, gdown = 64;
                auto wg_b = make_tiled_quant_weights(type, gni, gff, 0.4f);
                auto wu_b = make_tiled_quant_weights(type, gni, gff, 0.6f);
                auto wd_b = make_tiled_quant_weights(type, gff, gdown, 0.35f);
                Buffer dwg(wg_b.size()), dwu(wu_b.size()), dwd(wd_b.size());
                dwg.put(wg_b.data(), wg_b.size());
                dwu.put(wu_b.data(), wu_b.size());
                dwd.put(wd_b.data(), wd_b.size());
                for (int rows : {1, 4}) {
                    auto xa = values(size_t(rows) * gni, 0.45f);
                    auto xb = values(size_t(rows) * gni, 0.75f);
                    Buffer dx(xa), dqx(k::native_q8_1_bytes(gni, rows));
                    Buffer dq_fus(k::native_q8_1_bytes(gff, rows)), dout_fus(size_t(rows) * gdown * 4);
                    Buffer dout_eager(size_t(rows) * gdown * 4);
                    Buffer dg(size_t(rows) * gff * 4), du(size_t(rows) * gff * 4), dh(size_t(rows) * gff * 4);
                    Buffer dq_ref(k::native_q8_1_bytes(gff, rows)), dout_ref(size_t(rows) * gdown * 4);

                    ck(g::begin_capture(stream));
                    k::native_quantize_q8_1(dx.as(), dqx.ptr, gni, rows, stream);
                    if (!p::metal_detail::dense_gu_geglu_q8(type, dwg.ptr, dwu.ptr, dqx.ptr, dq_fus.ptr,
                                                            rows, gni, gff, stream)) {
                        std::printf("FAIL dense_gu_geglu_q8 graph returned false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    k::native_mmvq(type, dwd.ptr, dq_fus.ptr, dout_fus.as(), gff, gdown, rows, stream);
                    g::Graph gr = nullptr;
                    ck(g::end_capture(stream, &gr));
                    g::GraphExec ex = nullptr;
                    ck(g::graph_instantiate(&ex, gr));
                    g::graph_destroy(gr);

                    for (int run = 0; run < 2; ++run) {
                        const auto& xin = (run == 0) ? xa : xb;
                        dx.put(xin.data(), xin.size() * 4);
                        ck(g::graph_launch(ex, stream));
                        k::native_mmvq(type, dwd.ptr, dq_fus.ptr, dout_eager.as(), gff, gdown, rows, stream);
                        k::native_mmvq(type, dwg.ptr, dqx.ptr, dg.as(), gni, gff, rows, stream);
                        k::native_mmvq(type, dwu.ptr, dqx.ptr, du.as(), gni, gff, rows, stream);
                        p::geglu(dg.as(), du.as(), dh.as(), rows * gff, stream);
                        k::native_quantize_q8_1(dh.as(), dq_ref.ptr, gff, rows, stream);
                        k::native_mmvq(type, dwd.ptr, dq_ref.ptr, dout_ref.as(), gff, gdown, rows, stream);
                        ck(g::stream_synchronize(stream));
                        const size_t qb = k::native_q8_1_bytes(gff, rows);
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "dense_gu_geglu_q8 graph chain %s r=%d run=%d", tname, rows, run);
                        bad += compare_q8_1_parity(dq_fus.read<unsigned char>(qb),
                                                   dq_ref.read<unsigned char>(qb),
                                                   gff, rows, lbl, 1e-3f);
                        auto of = dout_fus.read(size_t(rows) * gdown);
                        auto oe = dout_eager.read(size_t(rows) * gdown);
                        auto orf = dout_ref.read(size_t(rows) * gdown);
                        bad += compare(of, oe, lbl, 0.0f);
                        double num = 0.0, den = 0.0;
                        for (size_t i = 0; i < of.size(); ++i) {
                            const double d = double(of[i]) - double(orf[i]);
                            num += d * d;
                            den += double(orf[i]) * double(orf[i]);
                        }
                        const double rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-12);
                        if (!std::isfinite(rel_l2) || rel_l2 > 5e-3) {
                            std::printf("FAIL %s: end-to-end rel_l2=%g\n", lbl, rel_l2);
                            ++bad;
                        }
                    }
                    ck(g::graph_exec_destroy(ex));
                }
            }

            // Extreme large positive/negative gate (verifies precise::tanh never produces NaN) + poisoned tail
            {
                const int eni = 256, eff = 64;
                const auto ty = ggml_type(type);
                ggml_quantize_init(ty);
                std::vector<float> imp(size_t(eni), 1.0f);
                std::vector<float> wg_big(size_t(eff) * eni);
                for (int o = 0; o < eff; ++o)
                    for (int i = 0; i < eni; ++i)
                        wg_big[size_t(o) * eni + size_t(i)] = (o < 32) ? 2.0f : -2.0f;
                std::vector<float> wu_pos(size_t(eff) * eni, 0.5f);
                const size_t wb = k::native_mmvq_weight_bytes(type, eni, eff);
                std::vector<unsigned char> wg_q(wb), wu_q(wb);
                ggml_quantize_chunk(ty, wg_big.data(), wg_q.data(), 0, eff, eni, imp.data());
                ggml_quantize_chunk(ty, wu_pos.data(), wu_q.data(), 0, eff, eni, imp.data());
                Buffer dwg(wb), dwu(wb);
                dwg.put(wg_q.data(), wb);
                dwu.put(wu_q.data(), wb);

                std::vector<float> x_big(size_t(4) * eni, 1.5f);
                Buffer dx_big(x_big), dqx_big(k::native_q8_1_bytes(eni, 4));
                k::native_quantize_q8_1(dx_big.as(), dqx_big.ptr, eni, 4, stream);
                Buffer dg(size_t(4) * eff * 4), du(size_t(4) * eff * 4), dh(size_t(4) * eff * 4);
                for (int rows : {1, 4}) {
                    const size_t qb = k::native_q8_1_bytes(eff, rows);
                    Buffer dq_ref(qb), dq_fus(qb);
                    k::native_mmvq(type, dwg.ptr, dqx_big.ptr, dg.as(), eni, eff, rows, stream);
                    k::native_mmvq(type, dwu.ptr, dqx_big.ptr, du.as(), eni, eff, rows, stream);
                    p::geglu(dg.as(), du.as(), dh.as(), rows * eff, stream);
                    k::native_quantize_q8_1(dh.as(), dq_ref.ptr, eff, rows, stream);
                    if (!p::metal_detail::dense_gu_geglu_q8(type, dwg.ptr, dwu.ptr, dqx_big.ptr, dq_fus.ptr,
                                                            rows, eni, eff, stream)) {
                        std::printf("FAIL dense_gu_geglu_q8 extreme-gate false %s r=%d\n", tname, rows);
                        ++bad;
                    }
                    ck(g::stream_synchronize(stream));
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "dense_gu_geglu_q8 extreme-gate %s r=%d", tname, rows);
                    bad += compare_q8_1_parity(dq_fus.read<unsigned char>(qb),
                                               dq_ref.read<unsigned char>(qb),
                                               eff, rows, lbl, 1e-3f);
                }
            }
        }
        p::metal_detail::set_dense_gu_swiglu_for_test(-1);
        std::printf("dense_gu_geglu_q8 parity: %d shape/type/row cases + 8 graphs checked\n", geglu_checks);
    }

    // 8. geglu_half separate-pointer FP16 parity + extreme-gate NaN safety + validation + graph capture
    {
        // Zero-count no-op and null-pointer validation
        p::metal_detail::geglu_half(nullptr, nullptr, nullptr, 0, stream);
        {
            Buffer dummy(64);
            for (int which = 0; which < 3; ++which) {
                bool threw = false;
                try {
                    p::metal_detail::geglu_half(which == 0 ? nullptr : dummy.as(),
                                                which == 1 ? nullptr : dummy.as(),
                                                which == 2 ? nullptr : static_cast<uint16_t*>(dummy.ptr),
                                                16, stream);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                if (!threw) {
                    std::printf("FAIL geglu_half null arg %d did not throw\n", which);
                    ++bad;
                }
            }
        }

        int gh_checks = 0;
        for (int n : {32, 128, 1024, 10240}) {
            auto gv = values(size_t(n), 3.0f);
            auto uv = values(size_t(n), 1.5f);
            // Inject extreme positive and negative gate values to verify precise::tanh NaN-safety
            gv[0] = 100.0f;  uv[0] = 2.0f;
            gv[1] = -100.0f; uv[1] = 2.0f;
            gv[2] = 1000.0f; uv[2] = 0.25f;
            gv[3] = -1000.0f; uv[3] = 0.25f;
            Buffer dg(gv), du(uv), dh_f32(size_t(n) * 4), dh_ref(size_t(n) * 2), dh_fus(size_t(n) * 2);

            p::geglu(dg.as(), du.as(), dh_f32.as(), n, stream);
            p::metal_detail::to_half(dh_f32.as(), dh_ref.ptr, n, n, 1, stream);
            p::metal_detail::geglu_half(dg.as(), du.as(), static_cast<uint16_t*>(dh_fus.ptr), n, stream);
            ck(g::stream_synchronize(stream));

            auto h_r = dh_ref.read<_Float16>(size_t(n));
            auto h_f = dh_fus.read<_Float16>(size_t(n));
            int hbad = 0;
            float max_d = 0.0f;
            for (int i = 0; i < n; ++i) {
                const float rf = float(h_r[size_t(i)]);
                const float ff = float(h_f[size_t(i)]);
                const float d = std::abs(ff - rf);
                max_d = std::max(max_d, d);
                if (!std::isfinite(ff) || d > 1e-3f * (1.0f + std::abs(rf))) ++hbad;
            }
            if (hbad) {
                std::printf("FAIL geglu_half n=%d: %d mismatches max=%g\n", n, hbad, max_d);
                bad += hbad;
            }
            ++gh_checks;
        }

        // Odd size (n = 13) vs CPU float -> _Float16 reference
        {
            const int n = 13;
            auto gv = values(size_t(n), 2.5f);
            auto uv = values(size_t(n), 1.25f);
            Buffer dg(gv), du(uv), dh_f32(size_t(n) * 4), dh_fus(size_t(n) * 2);
            p::geglu(dg.as(), du.as(), dh_f32.as(), n, stream);
            p::metal_detail::geglu_half(dg.as(), du.as(), static_cast<uint16_t*>(dh_fus.ptr), n, stream);
            ck(g::stream_synchronize(stream));
            auto f_r = dh_f32.read(size_t(n));
            auto h_f = dh_fus.read<_Float16>(size_t(n));
            int hbad = 0;
            for (int i = 0; i < n; ++i) {
                const float rf = float(_Float16(f_r[size_t(i)]));
                const float ff = float(h_f[size_t(i)]);
                if (!std::isfinite(ff) || std::abs(ff - rf) > 1e-3f * (1.0f + std::abs(rf))) ++hbad;
            }
            if (hbad) {
                std::printf("FAIL geglu_half odd n=%d: %d mismatches\n", n, hbad);
                bad += hbad;
            }
            ++gh_checks;
        }

        // Graph capture test for geglu_half
        {
            const int n = 1024;
            auto ga = values(size_t(n), 2.0f), ua = values(size_t(n), 1.0f);
            auto gb = values(size_t(n), 3.5f), ub = values(size_t(n), 0.75f);
            Buffer dg(ga), du(ua), dh_f32(size_t(n) * 4), dh_ref(size_t(n) * 2), dh_fus(size_t(n) * 2);

            ck(g::begin_capture(stream));
            p::metal_detail::geglu_half(dg.as(), du.as(), static_cast<uint16_t*>(dh_fus.ptr), n, stream);
            g::Graph gr = nullptr;
            ck(g::end_capture(stream, &gr));
            g::GraphExec ex = nullptr;
            ck(g::graph_instantiate(&ex, gr));
            g::graph_destroy(gr);

            for (int run = 0; run < 2; ++run) {
                const auto& gv = (run == 0) ? ga : gb;
                const auto& uv = (run == 0) ? ua : ub;
                dg.put(gv.data(), gv.size() * 4);
                du.put(uv.data(), uv.size() * 4);
                ck(g::graph_launch(ex, stream));
                p::geglu(dg.as(), du.as(), dh_f32.as(), n, stream);
                p::metal_detail::to_half(dh_f32.as(), dh_ref.ptr, n, n, 1, stream);
                ck(g::stream_synchronize(stream));
                auto h_r = dh_ref.read<_Float16>(size_t(n));
                auto h_f = dh_fus.read<_Float16>(size_t(n));
                int hbad = 0;
                for (int i = 0; i < n; ++i) {
                    if (h_f[size_t(i)] != h_r[size_t(i)]) ++hbad;
                }
                if (hbad) {
                    std::printf("FAIL geglu_half graph run=%d: %d mismatches\n", run, hbad);
                    bad += hbad;
                }
            }
            ck(g::graph_exec_destroy(ex));
        }
        std::printf("geglu_half parity: %d sizes + odd/validation/graph checked\n", gh_checks);
    }

    return bad;
}

template<class Fn>
static double bench_median_us(g::Stream stream, int warmup, int reps, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    ck(g::stream_synchronize(stream));
    double samples[5];
    for (int t = 0; t < 5; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) fn();
        ck(g::stream_synchronize(stream));
        const auto t1 = std::chrono::steady_clock::now();
        samples[t] = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(reps);
    }
    std::sort(std::begin(samples), std::end(samples));
    return samples[2];
}

static int run_bench_dense_fuse(g::Stream stream) {
    g::metal::set_optimize(true);
    p::metal_detail::set_fused_norm_q8_for_test(-1);
    p::metal_detail::set_dense_gu_swiglu_for_test(-1);
    p::Mmq mmq;
    (void) mmq;
    const float eps = 1e-5f;

    std::printf("\n=== Benchmark 1: native_add_rms_norm_q8_1 (n=2560) ===\n");
    std::printf("%-6s %-5s %10s %10s %9s\n", "rows", "add", "unfused_us", "fused_us", "speedup");
    {
        const int n = 2560;
        auto wv = values(size_t(n), 0.9f);
        Buffer dw(wv);
        for (int rows : {1, 2, 8, 2048}) {
            auto x0 = values(size_t(rows) * n, 0.5f);
            auto addv = values(size_t(rows) * n, 0.001f);
            Buffer dx(x0), dadd(addv), dy(size_t(rows) * n * 4), dq(k::native_q8_1_bytes(n, rows));
            const int reps = (rows >= 512) ? 20 : 200;
            for (bool with_add : {false, true}) {
                p::metal_detail::set_fused_norm_q8_for_test(0);
                const double t_unf = bench_median_us(stream, 5, reps, [&] {
                    k::native_add_rms_norm_q8_1(dx.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                dy.as(), dq.ptr, n, rows, eps, 256, stream);
                });
                dx.put(x0.data(), x0.size() * 4);
                p::metal_detail::set_fused_norm_q8_for_test(1);
                const double t_fus = bench_median_us(stream, 5, reps, [&] {
                    k::native_add_rms_norm_q8_1(dx.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                dy.as(), dq.ptr, n, rows, eps, 256, stream);
                });
                std::printf("%-6d %-5s %10.2f %10.2f %8.2fx\n",
                            rows, with_add ? "yes" : "no", t_unf, t_fus, t_unf / t_fus);
            }
        }
        p::metal_detail::set_fused_norm_q8_for_test(-1);
    }

    std::printf("\n=== Benchmark 2: add_rms_norm_half (n=2560, rows=2048) ===\n");
    std::printf("%-6s %-5s %10s %10s %9s\n", "rows", "add", "unfused_us", "fused_us", "speedup");
    {
        const int n = 2560, rows = 2048;
        auto x0 = values(size_t(rows) * n, 0.5f);
        auto addv = values(size_t(rows) * n, 0.001f);
        auto wv = values(size_t(n), 0.9f);
        Buffer dx(x0), dadd(addv), dw(wv), dy(size_t(rows) * n * 4), dh(size_t(rows) * n * 2);
        for (bool with_add : {false, true}) {
            p::metal_detail::set_fused_norm_q8_for_test(0);
            const double t_unf = bench_median_us(stream, 5, 20, [&] {
                p::metal_detail::add_rms_norm_half(dx.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                   dy.as(), dh.ptr, n, rows, eps, stream);
            });
            dx.put(x0.data(), x0.size() * 4);
            p::metal_detail::set_fused_norm_q8_for_test(1);
            const double t_fus = bench_median_us(stream, 5, 20, [&] {
                p::metal_detail::add_rms_norm_half(dx.as(), with_add ? dadd.as() : nullptr, dw.as(),
                                                   dy.as(), dh.ptr, n, rows, eps, stream);
            });
            std::printf("%-6d %-5s %10.2f %10.2f %8.2fx\n",
                        rows, with_add ? "yes" : "no", t_unf, t_fus, t_unf / t_fus);
        }
        p::metal_detail::set_fused_norm_q8_for_test(-1);
    }

    std::printf("\n=== Benchmark 3: dense_gu_swiglu_q8 vs unfused (Nanbeige 2560x10496, Spark 2560x9216) ===\n");
    std::printf("%-10s %-5s %-4s %11s %11s %10s %9s %9s\n",
                "model", "type", "rows", "unf_2k_us", "unf_3k_us", "fused_us", "vs_2k", "vs_3k");
    struct ModelShape { const char* name; int ni, n_ff; };
    const ModelShape models[] = {
        {"Nanbeige", 2560, 10496},
        {"Spark",    2560, 9216},
    };
    const float kNoClamp = std::numeric_limits<float>::max();
    for (const auto& ms : models) {
        const int max_r = 8;
        auto x_all = values(size_t(max_r) * ms.ni, 0.5f);
        Buffer dx_all(x_all), dqx_all(k::native_q8_1_bytes(ms.ni, max_r));
        k::native_quantize_q8_1(dx_all.as(), dqx_all.ptr, ms.ni, max_r, stream);
        Buffer dg(size_t(max_r) * ms.n_ff * 4), du(size_t(max_r) * ms.n_ff * 4), dh(size_t(max_r) * ms.n_ff * 4);
        Buffer dq_out(k::native_q8_1_bytes(ms.n_ff, max_r));
        for (int type : {12, 13, 14, 8}) {
            const char* tname = ggml_type_name(ggml_type(type));
            auto wg_b = make_tiled_quant_weights(type, ms.ni, ms.n_ff, 0.35f);
            auto wu_b = make_tiled_quant_weights(type, ms.ni, ms.n_ff, 0.55f);
            Buffer dwg(wg_b.size()), dwu(wu_b.size());
            dwg.put(wg_b.data(), wg_b.size());
            dwu.put(wu_b.data(), wu_b.size());

            k::NativeMmvqMany many{};
            many.count = 2;
            many.w[0] = dwg.ptr; many.x_q8_1[0] = dqx_all.ptr; many.y[0] = dg.as(); many.n_out[0] = ms.n_ff;
            many.w[1] = dwu.ptr; many.x_q8_1[1] = dqx_all.ptr; many.y[1] = du.as(); many.n_out[1] = ms.n_ff;

            for (int rows : {1, 2, 4, 8}) {
                const int reps = (rows >= 4) ? 25 : 40;
                const double t_2k = bench_median_us(stream, 5, reps, [&] {
                    k::native_mmvq_many_rows(type, many, ms.ni, rows, stream);
                    k::native_swiglu_quantize_q8_1(dg.as(), du.as(), dq_out.ptr, ms.n_ff, rows, stream);
                });
                const double t_3k = bench_median_us(stream, 5, reps, [&] {
                    k::native_mmvq_many_rows(type, many, ms.ni, rows, stream);
                    p::swiglu_clamp(dg.as(), du.as(), dh.as(), ms.n_ff * rows, kNoClamp, stream);
                    k::native_quantize_q8_1(dh.as(), dq_out.ptr, ms.n_ff, rows, stream);
                });
                const double t_fus = bench_median_us(stream, 5, reps, [&] {
                    p::metal_detail::dense_gu_swiglu_q8(
                        type, dwg.ptr, dwu.ptr, dqx_all.ptr, dq_out.ptr, rows, ms.ni, ms.n_ff, stream);
                });
                std::printf("%-10s %-5s %-4d %11.2f %11.2f %10.2f %8.2fx %8.2fx\n",
                            ms.name, tname, rows, t_2k, t_3k, t_fus, t_2k / t_fus, t_3k / t_fus);
            }
        }
    }
    return 0;
}

int main(int argc, char** argv){
    int bad=0;g::Stream stream;ck(g::stream_create(&stream));
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-dense-fuse") == 0) {
            const int rc = run_bench_dense_fuse(stream);
            ck(g::stream_synchronize(stream));
            ck(g::stream_destroy(stream));
            ggml_quantize_free();
            return rc;
        }
    }
    const int ni=256,no=5,rows=3,matrices=2;auto wf=values(matrices*no*ni),x=values(rows*ni,.8f);std::vector<float> importance(ni,1);
    Buffer dx(x),q(p::Mmq::q8_bytes(rows,ni)),y(rows*no*4);k::native_quantize_q8_1(dx.as(),q.ptr,ni,rows,stream);ck(g::stream_synchronize(stream));
    auto qb=q.read<unsigned char>(k::native_q8_1_bytes(ni,rows));std::vector<float> xq(x.size());
    for(size_t i=0;i<x.size();++i){_Float16 d;std::memcpy(&d,qb.data()+(i/32)*36,2);xq[i]=float(d)*reinterpret_cast<int8_t*>(qb.data())[(i/32)*36+4+i%32];}
    // (optimized, matrix units): plain, the compact dispatch of poly_mul, and mm.metal where matmul2d compiles
    for(auto [optimized,units]:{std::pair{false,false},{true,false},{true,true}}) { g::metal::set_optimize(optimized);p::metal_detail::allow_mm_rows(units);
    for(int type:{2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,42}){
        auto t=ggml_type(type);ggml_quantize_init(t);size_t size=k::native_mmvq_weight_bytes(type,ni,no);
        std::vector<unsigned char> weights(size*matrices);
        ggml_quantize_chunk(t,wf.data(),weights.data(),0,matrices*no,ni,importance.data());
        auto traits=ggml_get_type_traits(t);std::vector<float> dwf(wf.size());traits->to_float(weights.data(),dwf.data(),dwf.size());
        Buffer dw(weights.size());dw.put(weights.data(),weights.size());
        // the products of rows of `in` (the inputs' values as read) with matrices experts[r], into rows outputs[r]
        auto product=[&](const std::vector<float>& in,bool half_weights,const std::vector<int>& experts,const std::vector<int>& inputs,const std::vector<int>& outputs){
            std::vector<float> ref(rows*no);
            for(int r=0;r<rows;++r)for(int o=0;o<no;++o){double sum=0;for(int i=0;i<ni;++i){float w=dwf[(experts[r]*no+o)*ni+i];sum+=double(half_weights?float(_Float16(w)):w)*in[inputs[r]*ni+i];}ref[outputs[r]*no+o]=sum;}return ref;
        };
        auto reference=[&](const std::vector<int>& experts,const std::vector<int>& inputs,const std::vector<int>& outputs){return product(xq,false,experts,inputs,outputs);};
        k::native_mmvq(type,dw.ptr,q.ptr,y.as(),ni,no,rows,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({0,0,0},{0,1,2},{0,1,2}),ggml_type_name(t),1e-4f);
        {   // --draft-vocab-file's head: matrix 1's rows {4,0,2} read in place for every input row
            const std::vector<int32_t> pick={no+4,no,no+2};const int np=int(pick.size());
            Buffer dp(pick.size()*4),yi(rows*np*4);dp.put(pick.data(),pick.size()*4);
            p::mmvq_rows_indexed(type,dw.ptr,dp.as<int32_t>(),q.ptr,yi.as(),ni,np,rows,stream);ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*np);
            for(int r=0;r<rows;++r)for(int o=0;o<np;++o){double sum=0;for(int i=0;i<ni;++i)sum+=double(dwf[pick[o]*ni+i])*xq[r*ni+i];ref[r*np+o]=sum;}
            bad+=compare(yi.read(rows*np),ref,"indexed rows",1e-4f);
        }
        std::vector<const void*> table={dw.ptr,static_cast<unsigned char*>(dw.ptr)+size};std::vector<int32_t> ids={1,0,1};
        Buffer tab(table.size()*sizeof(void*)),di(ids.size()*4);tab.put(table.data(),table.size()*sizeof(void*));di.put(ids.data(),ids.size()*4);
        k::MmvqIds selected{tab.as<const void*>(),di.as<int32_t>(),0,q.ptr,k::native_q8_1_bytes(ni),1,y.as(),no};
        k::native_mmvq_ids(type,selected,rows,ni,no,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({1,0,1},{0,1,2},{0,1,2}),"expert ids",1e-4f);
        k::MmvqSlots slots{};
        for(int r=0;r<rows;++r){slots.w[r]=table[ids[r]];slots.x[r]=static_cast<unsigned char*>(q.ptr)+r*k::native_q8_1_bytes(ni);slots.y[r]=y.as()+r*no;}
        k::native_mmvq_slots(type,slots,rows,ni,no,stream);ck(g::stream_synchronize(stream));
        bad+=compare(y.read(rows*no),reference({1,0,1},{0,1,2},{0,1,2}),"expert slots",1e-4f);
        std::vector<int32_t> gather={2,0,1},bounds={0,1,3},scatter={1,2,0};
        Buffer dg(12),db(12),ds(12);dg.put(gather.data(),12);db.put(bounds.data(),12);ds.put(scatter.data(),12);
        p::Mmq mmq;p::Mmq::quantize(dx.as(),dg.as<int32_t>(),q.ptr,type,ni,ni,rows,stream);
        mmq.mul(dw.ptr,type,no,ni,size,matrices,q.ptr,db.as<int32_t>(),ds.as<int32_t>(),rows,2,y.as(),no,stream);ck(g::stream_synchronize(stream));
        // the gathered rows as Mmq::quantize() left them, in gather order
        std::vector<float> gx(x.size());for(int r=0;r<rows;++r)std::memcpy(&gx[r*ni],&x[gather[r]*ni],ni*4);
        const bool units_used=p::metal_detail::mm_rows(ni);
        bad+=compare(y.read(rows*no),product(mmq_rows(q,gx,ni,rows),units_used,{0,1,1},{0,1,2},{1,2,0}),
                     units_used?"batch gather/scatter, matrix units":"batch gather/scatter",1e-4f);
        // Restore the input ordering for the next weight format.
        k::native_quantize_q8_1(dx.as(),q.ptr,ni,rows,stream);
    }
    }
    // Empty first expert and nonzero bounds: the untouched row and columns stay as they were, the global gather and
    // scatter indices hold, and the plain and compact poly_mul agree to the bit.
    for(int type:{12,13,14}) {
        const int ni2=512,no2=7,rows2=5,stride=11;
        auto w=values(2*no2*ni2), x2=values(rows2*ni2);std::vector<float> imp(ni2,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni2,no2);
        std::vector<unsigned char> packed(wb*2);ggml_quantize_chunk(ty,w.data(),packed.data(),0,2*no2,ni2,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        Buffer dw(packed.size()),dx2(x2),qx(p::Mmq::q8_bytes(rows2,ni2)),out(rows2*stride*4),bd(12),id(20);
        dw.put(packed.data(),packed.size());int32_t bounds[]={1,1,5},ids[]={3,4,2,1,0};bd.put(bounds,12);id.put(ids,20);
        std::vector<float> old;
        for(auto [optimized,units]:{std::pair{false,false},{true,false},{true,true}}) {
            g::metal::set_optimize(optimized);p::metal_detail::allow_mm_rows(units);
            p::Mmq::quantize(dx2.as(),nullptr,qx.ptr,type,ni2,ni2,rows2,stream);ck(g::memset_async(out.ptr,0,rows2*stride*4,stream));
            p::Mmq mmq;mmq.mul(dw.ptr,type,no2,ni2,wb,2,qx.ptr,bd.as<int32_t>(),id.as<int32_t>(),rows2,4,out.as(),stride,stream);
            ck(g::stream_synchronize(stream));auto got=out.read(rows2*stride);
            const bool units_used=p::metal_detail::mm_rows(ni2);
            auto in=mmq_rows(qx,x2,ni2,rows2);std::vector<float> ref(rows2*stride,0);
            for(int r=bounds[0];r<bounds[2];++r)for(int o=0;o<no2;++o){
                const int e=r<bounds[1]?0:1;double sum=0;
                for(int i=0;i<ni2;++i){float v=dwf[(e*no2+o)*ni2+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni2+i];}
                ref[ids[r]*stride+o]=sum;
            }
            bad+=compare(got,ref,units_used?"compact empty/nonzero/stride, matrix units":"compact empty/nonzero/stride",1e-4f);
            if (units_used) {
                for (int mode : {0, 1}) {
                    p::metal_detail::set_mm_16x32_mode(mode);
                    ck(g::memset_async(out.ptr, 0, rows2 * stride * 4, stream));
                    mmq.mul(dw.ptr, type, no2, ni2, wb, 2, qx.ptr, bd.as<int32_t>(), id.as<int32_t>(),
                            rows2, 4, out.as(), stride, stream);
                    ck(g::stream_synchronize(stream));
                    bad += compare(out.read(rows2 * stride), ref, mode ? "16x32" : "16x64", 1e-4f);
                }
                p::metal_detail::set_mm_16x32_mode(-1);
            }
            if(!units_used){if(!optimized)old=got;else bad+=compare(got,old,"compact against plain",0);}
        }
    }
    // 70 rows for each of two matrices: 64-row tiles, the second one partly empty, and ids that scatter every row
    for(int type:{12,18,23}) {
        const int ni3=512,no3=100,rows3=140;
        auto w=values(2*no3*ni3,.5f),x3=values(rows3*ni3,.7f);std::vector<float> imp(ni3,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni3,no3);
        std::vector<unsigned char> packed(wb*2);ggml_quantize_chunk(ty,w.data(),packed.data(),0,2*no3,ni3,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        std::vector<int32_t> bounds={0,70,140},ids(rows3);for(int r=0;r<rows3;++r)ids[r]=(r*37)%rows3;
        Buffer dw(packed.size()),dx3(x3),qx(p::Mmq::q8_bytes(rows3,ni3)),out(rows3*no3*4),bd(12),id(rows3*4);
        dw.put(packed.data(),packed.size());bd.put(bounds.data(),12);id.put(ids.data(),rows3*4);
        for(bool units:{false,true}) {
            g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(units);
            p::Mmq::quantize(dx3.as(),nullptr,qx.ptr,type,ni3,ni3,rows3,stream);
            p::Mmq mmq;mmq.mul(dw.ptr,type,no3,ni3,wb,2,qx.ptr,bd.as<int32_t>(),id.as<int32_t>(),rows3,70,out.as(),no3,stream);
            ck(g::stream_synchronize(stream));auto got=out.read(rows3*no3);
            const bool units_used=p::metal_detail::mm_rows(ni3);
            auto in=mmq_rows(qx,x3,ni3,rows3);std::vector<float> ref(rows3*no3);
            for(int r=0;r<rows3;++r)for(int o=0;o<no3;++o){
                const int e=r<70?0:1;double sum=0;
                for(int i=0;i<ni3;++i){float v=dwf[(e*no3+o)*ni3+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni3+i];}
                ref[ids[r]*no3+o]=sum;
            }
            bad+=compare(got,ref,units_used?"70 rows a matrix, matrix units":"70 rows a matrix",1e-4f);
        }
    }
    // A dense call of 200 rows: on the matrix units the matrix goes to fp16 once (poly_dq) and poly_gemm multiplies;
    // 100 outputs, so the last tile of them is partly past the matrix
    for(int type:{2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,39,42}) {
        const int ni4=512,no4=100,rows4=200;
        auto w=values(no4*ni4,.5f),x4=values(rows4*ni4,.7f);std::vector<float> imp(ni4,1);
        auto ty=ggml_type(type);ggml_quantize_init(ty);
        size_t wb=k::native_mmvq_weight_bytes(type,ni4,no4);
        std::vector<unsigned char> packed(wb);ggml_quantize_chunk(ty,w.data(),packed.data(),0,no4,ni4,imp.data());
        std::vector<float> dwf(w.size());ggml_get_type_traits(ty)->to_float(packed.data(),dwf.data(),dwf.size());
        Buffer dw(packed.size()),dx4(x4),qx(p::Mmq::q8_bytes(rows4,ni4)),out(rows4*no4*4);
        dw.put(packed.data(),packed.size());
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        p::Mmq::quantize(dx4.as(),nullptr,qx.ptr,type,ni4,ni4,rows4,stream);
        p::Mmq mmq;mmq.mul(dw.ptr,type,no4,ni4,0,1,qx.ptr,nullptr,nullptr,rows4,rows4,out.as(),no4,stream);
        ck(g::stream_synchronize(stream));
        const bool units_used=p::metal_detail::mm_rows(ni4);
        auto in=mmq_rows(qx,x4,ni4,rows4);std::vector<float> ref(rows4*no4);
        for(int r=0;r<rows4;++r)for(int o=0;o<no4;++o){
            double sum=0;
            for(int i=0;i<ni4;++i){float v=dwf[o*ni4+i];sum+=double(units_used?float(_Float16(v)):v)*in[r*ni4+i];}
            ref[r*no4+o]=sum;
        }
        char label[64];std::snprintf(label,sizeof label,"%s dense 200 rows%s",ggml_type_name(ty),units_used?", matrix units":"");
        bad+=compare(out.read(rows4*no4),ref,label,1e-4f);
    }
    // gemm_f32 (a router's fp32 matrix) for a batch: 64 and 100 outputs
    for(int no5:{64,100}) {
        const int ni5=512,rows5=200;
        auto w=values(no5*ni5,.3f),x5=values(rows5*ni5,.9f);
        Buffer dw(w),dx5(x5),out(rows5*no5*4);
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        void* blas=p::blas_create(stream);
        p::gemm_f32(blas,dw.as(),dx5.as(),out.as(),ni5,no5,no5,rows5);ck(g::stream_synchronize(stream));p::blas_destroy(blas);
        std::vector<float> ref(rows5*no5);
        for(int r=0;r<rows5;++r)for(int o=0;o<no5;++o){double sum=0;for(int i=0;i<ni5;++i)sum+=double(w[o*ni5+i])*x5[r*ni5+i];ref[r*no5+o]=sum;}
        char label[64];std::snprintf(label,sizeof label,"gemm_f32 %d outputs",no5);
        bad+=compare(out.read(rows5*no5),ref,label,1e-5f);
    }
    // gemm_bf16 across skinny-N (32, 96 -> 16x32x1, 16x64x2) and wide (256 -> 128x64x4) tiles
    for(int no6:{32,96,256}) {
        const int ni6=256,rows6=200;
        auto wf=values(no6*ni6,.3f),x6=values(rows6*ni6,.5f);
        std::vector<uint16_t> wbf(wf.size());
        auto to_bf=[](float f){ uint32_t u;std::memcpy(&u,&f,4);return uint16_t(u>>16); };
        auto from_bf=[](uint16_t b){ uint32_t u=uint32_t(b)<<16;float f;std::memcpy(&f,&u,4);return f; };
        for(size_t i=0;i<wf.size();++i) wbf[i]=to_bf(wf[i]);
        Buffer dw(wbf.size()*2),dx6(x6),xh(size_t(rows6)*ni6*2),out(size_t(rows6)*no6*4);
        dw.put(wbf.data(),wbf.size()*2);
        g::metal::set_optimize(true);p::metal_detail::allow_mm_rows(true);
        if(!p::gemm_bf16(dw.as<uint16_t>(),dx6.as(),nullptr,xh.ptr,size_t(rows6)*ni6*2,out.as(),ni6,no6,no6,rows6,stream)) {
            std::printf("gemm_bf16 %d outputs skipped (matrix units unavailable)\n",no6);
        } else {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(size_t(rows6)*no6);
            for(int r=0;r<rows6;++r)for(int o=0;o<no6;++o){
                double sum=0;
                for(int i=0;i<ni6;++i)sum+=double(from_bf(wbf[size_t(o)*ni6+i]))*double(float(_Float16(x6[size_t(r)*ni6+i])));
                ref[size_t(r)*no6+o]=float(sum);
            }
            char label[64];std::snprintf(label,sizeof label,"gemm_bf16 %d outputs",no6);
            bad+=compare(out.read(size_t(rows6)*no6),ref,label,1e-2f);
            if (no6 == 256) {
                // Reuse the FP16 input and exercise topology-based tiling on older GPUs too.
                p::metal_detail::set_gemm_auto_tile_mode(1, true);
                ck(g::memset_async(out.ptr, 0, ref.size() * sizeof(float), stream));
                if (!p::gemm_bf16(dw.as<uint16_t>(), nullptr, xh.ptr, nullptr, 0, out.as(),
                                  ni6, no6, no6, rows6, stream)) ++bad;
                ck(g::stream_synchronize(stream));
                bad += compare(out.read(ref.size()), ref, "gemm_bf16 auto tile, shared X", 1e-2f);
                p::metal_detail::set_gemm_auto_tile_mode(-1);
            }
        }
    }
    // Fused half-output activations (situ_half_rows, swiglu_clamp_half_rows, geglu_half_rows)
    if(p::metal_detail::mm_rows(128)) {
        const int n=128,rows=4;
        auto gu=values(size_t(rows)*2*n,2.f);
        Buffer dgu(gu),oh(size_t(rows)*n*2);
        auto check_h=[&](const char* nm,const std::vector<float>& ref){
            auto got=oh.read<_Float16>(ref.size());
            std::vector<float> gf(ref.size());
            for(size_t i=0;i<ref.size();++i) gf[i]=float(got[i]);
            bad+=compare(gf,ref,nm,2e-3f);
        };
        if(p::situ_half_rows(dgu.as(),oh.ptr,n,rows,4.f,25.f,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=gu[r*2*n+i],u0=gu[r*2*n+n+i];
                float h=4.f*std::tanh(g0/4.f)/(1.f+std::exp(-g0))*(25.f*std::tanh(u0/25.f));
                ref[r*n+i]=float(_Float16(h));
            }
            check_h("situ_half_rows",ref);
        }
        if(p::swiglu_clamp_half_rows(dgu.as(),oh.ptr,n,rows,7.f,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=std::min(gu[r*2*n+i],7.f),u0=std::clamp(gu[r*2*n+n+i],-7.f,7.f);
                ref[r*n+i]=float(_Float16(g0/(1.f+std::exp(-g0))*u0));
            }
            check_h("swiglu_clamp_half_rows",ref);
        }
        if(p::geglu_half_rows(dgu.as(),oh.ptr,n,rows,stream)) {
            ck(g::stream_synchronize(stream));
            std::vector<float> ref(rows*n);
            for(int r=0;r<rows;++r)for(int i=0;i<n;++i){
                float g0=gu[r*2*n+i],u0=gu[r*2*n+n+i];
                ref[r*n+i]=float(_Float16(0.5f*g0*(1.f+std::tanh(0.7978845608028654f*g0*(1.f+0.044715f*g0*g0)))*u0));
            }
            check_h("geglu_half_rows",ref);
        }
    }
    // [P0-3] Indirect-index WaveHazardState RAW barrier regression:
    // indirect reads/writes beyond row `rows` (poly_tohalf, poly_quantize, poly_mm_idx `from`/`ids`)
    // must receive whole-buffer barriers after an upstream subrange write (axpy / Mmq::quantize).
    {
        g::metal::set_optimize(true);
        const int tni=256,tno=64,total_rows=8,sub_rows=2;
        auto t=GGML_TYPE_Q8_0; ggml_quantize_init(t);
        const size_t wbytes=k::native_mmvq_weight_bytes(t,tni,tno);
        auto twf=values(size_t(tno)*tni);
        std::vector<unsigned char> tweights(wbytes);
        std::vector<float> timp(tni,1.f);
        ggml_quantize_chunk(t,twf.data(),tweights.data(),0,tno,tni,timp.data());
        std::vector<float> tdwf(twf.size());
        ggml_get_type_traits(t)->to_float(tweights.data(),tdwf.data(),tdwf.size());
        Buffer tdw(wbytes); tdw.put(tweights.data(),wbytes);
        auto src_row=values(tni,1.5f);
        Buffer dsrc(src_row);
        std::vector<int32_t> g_ids={7,6},b_bounds={0,2},s_ids={7,5};
        Buffer dg(8),db(8),ds(8);
        dg.put(g_ids.data(),8); db.put(b_bounds.data(),8); ds.put(s_ids.data(),8);
        p::Mmq mmq;

        // (a) poly_tohalf (mm_rows=true) & poly_quantize (mm_rows=false) with ids={7,6}, rows=2
        for(bool use_half:{true,false}) {
            p::metal_detail::allow_mm_rows(use_half);
            Buffer dx_zero(size_t(total_rows)*tni*4), qout(size_t(sub_rows)*tni*4);
            std::vector<float> zbuf(size_t(total_rows)*tni,0.f);
            for(int rep=0;rep<4;++rep) {
                dx_zero.put(zbuf.data(),zbuf.size()*4);
                ck(g::begin_capture(stream));
                p::axpy(dsrc.as(),1.f,dx_zero.as()+7*tni,tni,false,stream);
                p::Mmq::quantize(dx_zero.as(),dg.as<int32_t>(),qout.ptr,t,tni,tni,sub_rows,stream);
                g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
                g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
                ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                std::vector<float> got(tni),ref(tni);
                if(use_half) {
                    auto h=qout.read<_Float16>(tni);
                    for(int i=0;i<tni;++i){ got[i]=float(h[i]); ref[i]=float(_Float16(src_row[i])); }
                    bad+=compare(got,ref,"[P0-3] poly_tohalf indirect barrier",1e-4f);
                } else {
                    auto qb_raw=qout.read<unsigned char>(k::native_q8_1_bytes(tni,1));
                    for(int i=0;i<tni;++i){
                        _Float16 d; std::memcpy(&d,qb_raw.data()+(i/32)*36,2);
                        got[i]=float(d)*reinterpret_cast<int8_t*>(qb_raw.data())[(i/32)*36+4+i%32];
                        ref[i]=src_row[i];
                    }
                    bad+=compare(got,ref,"[P0-3] poly_quantize indirect barrier",2e-2f);
                }
            }
        }

        // (b) poly_mm_idx `from` RAW + `ids` scatter RAW barrier beyond row `sub_rows`
        p::metal_detail::allow_mm_rows(true);
        if(p::metal_detail::mm_rows(tni)) {
            Buffer qh(size_t(total_rows)*tni*2),ty(size_t(total_rows)*tno*4),out_chk(size_t(tno)*4);
            std::vector<uint16_t> z_h(size_t(total_rows)*tni,0);
            std::vector<float> z_y(size_t(total_rows)*tno,0.f);
            std::vector<float> ref_y(tno);
            for(int o=0;o<tno;++o){
                double sum=0;
                for(int i=0;i<tni;++i) sum+=double(float(_Float16(tdwf[size_t(o)*tni+i])))*double(float(_Float16(src_row[i])));
                ref_y[o]=float(sum);
            }
            for(int rep=0;rep<4;++rep) {
                qh.put(z_h.data(),z_h.size()*2);
                ty.put(z_y.data(),z_y.size()*4);
                ck(g::begin_capture(stream));
                p::Mmq::quantize(dsrc.as(),nullptr,qh.as<_Float16>()+7*tni,t,tni,tni,1,stream);
                mmq.mul(tdw.ptr,t,tno,tni,wbytes,1,qh.ptr,db.as<int32_t>(),ds.as<int32_t>(),
                        sub_rows,sub_rows,ty.as(),tno,stream,dg.as<int32_t>());
                p::axpy(ty.as()+7*tno,1.f,out_chk.as(),tno,false,stream);
                g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
                g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
                ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                bad+=compare(out_chk.read(tno),ref_y,"[P0-3] poly_mm_idx from/ids barrier",1e-2f);
            }
        }
    }

    // [P1-6] DqStore GraphExec lifetime across dq_buf growth:
    // capture first Mmq::mul (allocates dq_buf1), grow dq_buf via a larger Mmq::mul,
    // then relaunch the first GraphExec and verify its dequantized weight pointer stays valid.
    p::metal_detail::allow_mm_rows(true);
    if(p::metal_detail::mm_rows(256)) {
        g::metal::set_optimize(true);
        const int r_dq=160,ni1=256,no1=64,ni2=512,no2=512;
        auto t=GGML_TYPE_Q8_0; ggml_quantize_init(t);
        std::vector<float> imp2(ni2,1.f);
        auto wf1=values(size_t(no1)*ni1,0.5f),x_f1=values(size_t(r_dq)*ni1,0.7f);
        auto wf2=values(size_t(no2)*ni2,0.3f),x_f2=values(size_t(r_dq)*ni2,0.4f);
        const size_t wb1=k::native_mmvq_weight_bytes(t,ni1,no1),wb2=k::native_mmvq_weight_bytes(t,ni2,no2);
        std::vector<unsigned char> w1(wb1),w2(wb2);
        ggml_quantize_chunk(t,wf1.data(),w1.data(),0,no1,ni1,imp2.data());
        ggml_quantize_chunk(t,wf2.data(),w2.data(),0,no2,ni2,imp2.data());
        std::vector<float> dwf1(wf1.size());
        ggml_get_type_traits(t)->to_float(w1.data(),dwf1.data(),dwf1.size());
        Buffer dw1(wb1),dw2(wb2),dx1(x_f1),dx2(x_f2),qh1(size_t(r_dq)*ni1*2),qh2(size_t(r_dq)*ni2*2),
               y1(size_t(r_dq)*no1*4),y2(size_t(r_dq)*no2*4);
        dw1.put(w1.data(),wb1); dw2.put(w2.data(),wb2);
        p::Mmq mmq;
        p::Mmq::quantize(dx1.as(),nullptr,qh1.ptr,t,ni1,ni1,r_dq,stream);
        p::Mmq::quantize(dx2.as(),nullptr,qh2.ptr,t,ni2,ni2,r_dq,stream);
        ck(g::stream_synchronize(stream));

        ck(g::begin_capture(stream));
        mmq.mul(dw1.ptr,t,no1,ni1,wb1,1,qh1.ptr,nullptr,nullptr,r_dq,r_dq,y1.as(),no1,stream);
        g::Graph gr=nullptr; ck(g::end_capture(stream,&gr));
        g::GraphExec ex=nullptr; ck(g::graph_instantiate(&ex,gr)); g::graph_destroy(gr);
        ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));

        // Grow dq_buf from 64*256*2 (32 KiB) to 512*512*2 (512 KiB)
        mmq.mul(dw2.ptr,t,no2,ni2,wb2,1,qh2.ptr,nullptr,nullptr,r_dq,r_dq,y2.as(),no2,stream);
        ck(g::stream_synchronize(stream));

        // Zero y1 and relaunch the first GraphExec (must still read valid retired dq_buf1)
        std::vector<float> z1(size_t(r_dq)*no1,0.f); y1.put(z1.data(),z1.size()*4);
        ck(g::graph_launch(ex,stream)); ck(g::stream_synchronize(stream));
        ck(g::graph_exec_destroy(ex));

        std::vector<float> ref1(size_t(r_dq)*no1);
        for(int r=0;r<r_dq;++r)for(int o=0;o<no1;++o){
            double sum=0;
            for(int i=0;i<ni1;++i) sum+=double(float(_Float16(dwf1[size_t(o)*ni1+i])))*double(float(_Float16(x_f1[size_t(r)*ni1+i])));
            ref1[size_t(r)*no1+o]=float(sum);
        }
        bad+=compare(y1.read(size_t(r_dq)*no1),ref1,"[P1-6] DqStore GraphExec after growth",2e-2f);
    }

    // Grouped MoE indirect matvec (poly_mmvq_ids_group + poly_mul_*_k1g) across all 5 grouped types,
    // exercising group sizes 1, 3, and 9 (> 8 chunking) and both x_every = 1 and x_every = 8.
    {
        g::metal::set_optimize(true);
        const int gni = 512, gno = 256, n_exp = 6, gcount = 32;  // gno * gcount = 8192 -> triggers _k1g
        const int n_tok = 4;
        auto gwf = values(size_t(n_exp) * gno * gni, 0.5f);
        auto gx = values(size_t(gcount) * gni, 0.7f);
        std::vector<float> gimp(gni, 1.f);
        Buffer dgx(gx), gqx(k::native_q8_1_bytes(gni, gcount));
        k::native_quantize_q8_1(dgx.as(), gqx.ptr, gni, gcount, stream);
        ck(g::stream_synchronize(stream));
        // Duplicate pattern: expert 0 appears 9 times (> 8 chunk!), expert 2 appears 3 times, expert 4 appears 1 time, etc.
        std::vector<int32_t> gids = {
            0, 1, 0, 2, 0, 3, 0, 5,
            0, 2, 0, 1, 0, 4, 0, 5,
            0, 3, 2, 1, 3, 5, 1, 3,
            5, 1, 3, 5, 1, 3, 5, 1,
        };
        Buffer dgids(gcount * 4), dgrp(k::kMmvqIdsGroupBytes);
        dgids.put(gids.data(), gcount * 4);
        k::native_mmvq_ids_group(dgids.as<int32_t>(), gcount, dgrp.ptr, stream);

        std::vector<int> gtypes = {12, 17, 18, 22, 40};  // q4_K, iq2_xs, iq3_xxs, iq2_s, nvfp4
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(13)) gtypes.push_back(13);  // q5_K (STRATA_METAL_Q568_K1)
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(14)) gtypes.push_back(14);  // q6_K (STRATA_METAL_Q568_K1)
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(8))  gtypes.push_back(8);   // q8_0 (STRATA_METAL_Q568_K1)
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(21)) gtypes.push_back(21);  // iq3_s (STRATA_METAL_IQ3S_K1=1)
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(16)) gtypes.push_back(16);  // iq2_xxs (STRATA_METAL_IQ3S_K1=1)
        for (int gtype : gtypes) {
            auto gt = ggml_type(gtype);
            ggml_quantize_init(gt);
            const size_t ebytes = k::native_mmvq_weight_bytes(gtype, gni, gno);
            std::vector<uint8_t> gpacked(ebytes * n_exp);
            ggml_quantize_chunk(gt, gwf.data(), gpacked.data(), 0, n_exp * gno, gni, gimp.data());
            Buffer dgw(gpacked.size());
            dgw.put(gpacked.data(), gpacked.size());
            std::vector<const void*> gtab(n_exp);
            for (int e = 0; e < n_exp; ++e) gtab[e] = static_cast<uint8_t*>(dgw.ptr) + size_t(e) * ebytes;
            Buffer dgtab(n_exp * sizeof(void*));
            dgtab.put(gtab.data(), n_exp * sizeof(void*));
            Buffer gy_ung(size_t(gcount) * gno * 4), gy_grp(size_t(gcount) * gno * 4);
            for (int every : {1, 8}) {
                k::MmvqIds a_ung{dgtab.as<const void*>(), dgids.as<int32_t>(), 0, gqx.ptr,
                                 k::native_q8_1_bytes(gni), every, gy_ung.as(), gno};
                k::MmvqIds a_grp = a_ung;
                a_grp.y = gy_grp.as();
                a_grp.group_buf = dgrp.ptr;
                a_grp.group_ready = true;
                k::native_mmvq_ids(gtype, a_ung, gcount, gni, gno, stream);
                k::native_mmvq_ids(gtype, a_grp, gcount, gni, gno, stream);
                ck(g::stream_synchronize(stream));
                char glbl[96];
                std::snprintf(glbl, sizeof(glbl), "native_mmvq_ids_group %s every=%d", ggml_type_name(gt), every);
                bad += compare(gy_grp.read(size_t(gcount) * gno), gy_ung.read(size_t(gcount) * gno), glbl, 1e-4f);
            }
        }

        // Pruned grouped MoE safety: mixed duplicates + -1 pruned slots AND all-pruned (-1) table
        // must never OOB in poly_mmvq_ids_group / poly_mul_*_k1g / poly_mul_*_k1 / poly_mul, and must
        // leave pruned output rows untouched while kept rows match unpruned reference.
        std::vector<int32_t> pids = {
            0, -1,  0,  2,  0,  3,  0, -1,
            0,  2,  0,  1,  0,  4,  0,  5,
            0, -1,  2, -1,  3,  5, -1,  3,
           -1,  1,  3, -1,  1,  3,  5, -1,
        };
        std::vector<int32_t> all_pruned(gcount, -1);
        Buffer dpids(gcount * 4), dallp(gcount * 4), dgrp_p(k::kMmvqIdsGroupBytes), dgrp_all(k::kMmvqIdsGroupBytes);
        dpids.put(pids.data(), gcount * 4);
        dallp.put(all_pruned.data(), gcount * 4);
        k::native_mmvq_ids_group(dpids.as<int32_t>(), gcount, dgrp_p.ptr, stream);
        k::native_mmvq_ids_group(dallp.as<int32_t>(), gcount, dgrp_all.ptr, stream);

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> nan_y(size_t(gcount) * gno, qnan);
        for (int gtype : {12, 40}) {  // q4_K & nvfp4 (covers _k1g, _k1, and plain poly_mul)
            auto gt = ggml_type(gtype);
            ggml_quantize_init(gt);
            const size_t ebytes = k::native_mmvq_weight_bytes(gtype, gni, gno);
            std::vector<uint8_t> gpacked(ebytes * n_exp);
            ggml_quantize_chunk(gt, gwf.data(), gpacked.data(), 0, n_exp * gno, gni, gimp.data());
            Buffer dgw(gpacked.size());
            dgw.put(gpacked.data(), gpacked.size());
            std::vector<const void*> gtab(n_exp);
            for (int e = 0; e < n_exp; ++e) gtab[e] = static_cast<uint8_t*>(dgw.ptr) + size_t(e) * ebytes;
            Buffer dgtab(n_exp * sizeof(void*));
            dgtab.put(gtab.data(), n_exp * sizeof(void*));
            ck(g::metal::register_indirect(dgtab.ptr, gtab.data(), gtab.size()));

            Buffer gy_ref(size_t(gcount) * gno * 4);
            k::MmvqIds a_ref{dgtab.as<const void*>(), dgids.as<int32_t>(), 0, gqx.ptr,
                             k::native_q8_1_bytes(gni), 8, gy_ref.as(), gno};
            k::native_mmvq_ids(gtype, a_ref, gcount, gni, gno, stream);
            ck(g::stream_synchronize(stream));
            auto ref_v = gy_ref.read(size_t(gcount) * gno);

            for (bool opt_mode : {true, false}) {
                g::metal::set_optimize(opt_mode);
                Buffer gy_u(nan_y), gy_g(nan_y), gy_a(nan_y);
                k::MmvqIds a_u{dgtab.as<const void*>(), dpids.as<int32_t>(), 0, gqx.ptr,
                               k::native_q8_1_bytes(gni), 8, gy_u.as(), gno};
                k::MmvqIds a_g = a_u;
                a_g.y = gy_g.as();
                a_g.group_buf = dgrp_p.ptr;
                a_g.group_ready = true;
                k::MmvqIds a_all = a_g;
                a_all.ids = dallp.as<int32_t>();
                a_all.y = gy_a.as();
                a_all.group_buf = dgrp_all.ptr;

                k::native_mmvq_ids(gtype, a_u, gcount, gni, gno, stream);
                k::native_mmvq_ids(gtype, a_g, gcount, gni, gno, stream);
                k::native_mmvq_ids(gtype, a_all, gcount, gni, gno, stream);
                ck(g::stream_synchronize(stream));

                auto got_u = gy_u.read(size_t(gcount) * gno);
                auto got_g = gy_g.read(size_t(gcount) * gno);
                auto got_a = gy_a.read(size_t(gcount) * gno);
                int pbad = 0;
                for (int r = 0; r < gcount; ++r) {
                    for (int c = 0; c < gno; ++c) {
                        const size_t idx = size_t(r) * gno + c;
                        if (pids[r] >= 0) {
                            if (!std::isfinite(got_u[idx]) || std::abs(got_u[idx] - ref_v[idx]) > 1e-4f * (1 + std::abs(ref_v[idx]))) ++pbad;
                            if (!std::isfinite(got_g[idx]) || std::abs(got_g[idx] - ref_v[idx]) > 1e-4f * (1 + std::abs(ref_v[idx]))) ++pbad;
                        } else {
                            if (!std::isnan(got_u[idx]) || !std::isnan(got_g[idx])) ++pbad;
                        }
                        if (!std::isnan(got_a[idx])) ++pbad;
                    }
                }
                if (pbad) {
                    std::printf("FAIL pruned native_mmvq_ids_group %s opt=%d: %d mismatches\n",
                                ggml_type_name(gt), opt_mode ? 1 : 0, pbad);
                    bad += pbad;
                }
            }
            g::metal::set_optimize(true);
        }
        (void) n_tok;
    }

    // Bit-exact simdgroup_half8x8 -> simdgroup_float8x8 MMA & float4 k4 multi-row kernels:
    // exercises k4 (no=256, ni=2048), _mmas (no=512, ni=2048), and _mma (no=2112, ni=256) across Q8_0, Q5_K, Q6_K.
    for (auto [sni, sno] : {std::pair{2048, 256}, std::pair{2048, 512}, std::pair{256, 2112}}) {
        g::metal::set_optimize(true);
        auto swf = values(size_t(sno) * sni, 0.4f);
        auto sx = values(size_t(8) * sni, 0.6f);
        std::vector<float> simp(sni, 1.f);
        Buffer dsx(sx), sqx(k::native_q8_1_bytes(sni, 8));
        k::native_quantize_q8_1(dsx.as(), sqx.ptr, sni, 8, stream);
        ck(g::stream_synchronize(stream));
        auto sqb = sqx.read<uint8_t>(k::native_q8_1_bytes(sni, 8));
        std::vector<float> sxq(sx.size());
        for (size_t i = 0; i < sx.size(); ++i) {
            _Float16 d;
            std::memcpy(&d, sqb.data() + (i / 32) * 36, 2);
            sxq[i] = float(d) * reinterpret_cast<int8_t*>(sqb.data())[(i / 32) * 36 + 4 + i % 32];
        }
        for (int stype : {8, 12, 13, 14}) {  // q8_0, q4_K, q5_K, q6_K
            auto st = ggml_type(stype);
            ggml_quantize_init(st);
            const size_t sb = k::native_mmvq_weight_bytes(stype, sni, sno);
            std::vector<uint8_t> spacked(sb);
            ggml_quantize_chunk(st, swf.data(), spacked.data(), 0, sno, sni, simp.data());
            std::vector<float> sdwf(swf.size());
            ggml_get_type_traits(st)->to_float(spacked.data(), sdwf.data(), sdwf.size());
            Buffer dsw(sb);
            dsw.put(spacked.data(), sb);
            for (int r : {1, 2, 4, 7, 8}) {
                Buffer sy(size_t(r) * sno * 4);
                k::native_mmvq(stype, dsw.ptr, sqx.ptr, sy.as(), sni, sno, r, stream);
                ck(g::stream_synchronize(stream));
                std::vector<float> sref(size_t(r) * sno);
                for (int t = 0; t < r; ++t) {
                    for (int o = 0; o < sno; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < sni; ++i) acc += double(sdwf[size_t(o) * sni + i]) * sxq[size_t(t) * sni + i];
                        sref[size_t(t) * sno + o] = float(acc);
                    }
                }
                char slbl[96];
                std::snprintf(slbl, sizeof(slbl), "mma/k4 mmvq %s %dx%d r=%d", ggml_type_name(st), sno, sni, r);
                bad += compare(sy.read(size_t(r) * sno), sref, slbl, 1e-3f);
            }
        }
    }
    // High-bandwidth Metal GEMV parity: unaligned tail outputs (no = 516, 2052, 2053, 63, 1),
    // rows = 1, 2, 4, 8, kind = 0 / 1 / 9, y_stride guard sentinels across Q5_K, Q6_K, Q4_K,
    // IQ2_XS, IQ2_S, and IQ3_XXS, plus Q8_0 k4/nr=4 grid-size NaN-sentinel regressions.
    {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(false);

        // (a) Dense kind=0 (rows=1,2,4,8) & kind=9 native_mmvq_many / native_mmvq_many_rows with unaligned tails
        for (int t : {12, 13, 14}) {
            auto gt = ggml_type(t);
            ggml_quantize_init(gt);
            const int tni = 512;
            std::vector<float> timp(tni, 1.0f);
            auto xs = values(size_t(8) * tni, 0.7f);
            Buffer dxs(xs), qxs(k::native_q8_1_bytes(tni, 8));
            k::native_quantize_q8_1(dxs.as(), qxs.ptr, tni, 8, stream);
            ck(g::stream_synchronize(stream));
            auto qb_raw = qxs.read<uint8_t>(k::native_q8_1_bytes(tni, 8));
            std::vector<float> xqf(xs.size());
            for (size_t i = 0; i < xs.size(); ++i) {
                _Float16 d; std::memcpy(&d, qb_raw.data() + (i / 32) * 36, 2);
                xqf[i] = float(d) * reinterpret_cast<int8_t*>(qb_raw.data())[(i / 32) * 36 + 4 + i % 32];
            }
            for (int tno : {1, 63, 516, 2052, 2053}) {
                auto wf = values(size_t(tno) * tni, 0.4f);
                const size_t wb = k::native_mmvq_weight_bytes(t, tni, tno);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, tno, tni, timp.data());
                std::vector<float> dwf(wf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb); dw.put(packed.data(), wb);
                for (int r : {1, 2, 4, 8}) {
                    Buffer dy(size_t(r) * tno * 4);
                    k::native_mmvq(t, dw.ptr, qxs.ptr, dy.as(), tni, tno, r, stream);
                    ck(g::stream_synchronize(stream));
                    std::vector<float> ref(size_t(r) * tno);
                    for (int rr = 0; rr < r; ++rr)
                        for (int o = 0; o < tno; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < tni; ++i) acc += double(dwf[size_t(o) * tni + i]) * xqf[size_t(rr) * tni + i];
                            ref[size_t(rr) * tno + o] = float(acc);
                        }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "fast tail %s %dx%d r=%d", ggml_type_name(gt), tno, tni, r);
                    bad += compare(dy.read(size_t(r) * tno), ref, lbl, 1e-3f);
                }
            }
            // kind=9 native_mmvq_many (r=1, bit-exact) & native_mmvq_many_rows (r=2,4,8) with unaligned n_out & distinct x
            const int mouts[4] = {2052, 516, 13, 7};
            const int xidx[4] = {0, 1, 0, 2};
            std::vector<std::unique_ptr<Buffer>> mw;
            for (int j = 0; j < 4; ++j) {
                auto wf = values(size_t(mouts[j]) * tni, 0.35f + 0.05f * j);
                const size_t wb = k::native_mmvq_weight_bytes(t, tni, mouts[j]);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, wf.data(), packed.data(), 0, mouts[j], tni, timp.data());
                mw.push_back(std::make_unique<Buffer>(wb));
                mw.back()->put(packed.data(), wb);
            }
            Buffer qx3(k::native_q8_1_bytes(tni, 3 * 8));
            auto xs3 = values(size_t(3 * 8) * tni, 0.65f);
            Buffer dxs3(xs3);
            k::native_quantize_q8_1(dxs3.as(), qx3.ptr, tni, 3 * 8, stream);
            for (int r : {1, 2, 4, 8}) {
                k::NativeMmvqMany m{};
                m.count = 4;
                std::vector<std::unique_ptr<Buffer>> gy, ry;
                for (int j = 0; j < 4; ++j) {
                    gy.push_back(std::make_unique<Buffer>(size_t(r) * mouts[j] * 4));
                    ry.push_back(std::make_unique<Buffer>(size_t(r) * mouts[j] * 4));
                    m.w[j] = mw[j]->ptr;
                    m.x_q8_1[j] = static_cast<uint8_t*>(qx3.ptr) + size_t(xidx[j]) * k::native_q8_1_bytes(tni, 8);
                    m.y[j] = gy.back()->as();
                    m.n_out[j] = mouts[j];
                    k::native_mmvq(t, m.w[j], m.x_q8_1[j], ry.back()->as(), tni, mouts[j], r, stream);
                }
                if (r == 1) k::native_mmvq_many(t, m, tni, stream);
                else {
                    if (!k::native_mmvq_many_rows_fits(t, m, tni, r)) { ++bad; continue; }
                    k::native_mmvq_many_rows(t, m, tni, r, stream);
                }
                ck(g::stream_synchronize(stream));
                for (int j = 0; j < 4; ++j) {
                    auto got = gy[j]->read(size_t(r) * mouts[j]);
                    auto want = ry[j]->read(size_t(r) * mouts[j]);
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "fast many %s r=%d m%d(%d)", ggml_type_name(gt), r, j, mouts[j]);
                    bad += compare(got, want, lbl, r == 1 ? 0.0f : 1e-4f);
                }
            }
        }

        // (b) MoE kind=1 (_k1 & _k1g) on unaligned tails (no=516, no=2052) with duplicate experts and y_stride guard columns
        for (auto [mni, mno, mcnt] : {std::tuple{512, 516, 8}, std::tuple{512, 2052, 4}}) {
            const int n_exp = 3;
            const int y_pad = 7;
            const size_t ystride = size_t(mno + y_pad);
            auto mwf = values(size_t(n_exp) * mno * mni, 0.45f);
            auto mx = values(size_t(mcnt) * mni, 0.7f);
            std::vector<float> mimp(mni, 1.0f);
            Buffer dmx(mx), mqx(k::native_q8_1_bytes(mni, mcnt));
            k::native_quantize_q8_1(dmx.as(), mqx.ptr, mni, mcnt, stream);
            ck(g::stream_synchronize(stream));
            auto mqb = mqx.read<uint8_t>(k::native_q8_1_bytes(mni, mcnt));
            std::vector<float> mxq(mx.size());
            for (size_t i = 0; i < mx.size(); ++i) {
                _Float16 d; std::memcpy(&d, mqb.data() + (i / 32) * 36, 2);
                mxq[i] = float(d) * reinterpret_cast<int8_t*>(mqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            std::vector<int32_t> mids = mcnt == 8 ? std::vector<int32_t>{0, 2, 1, 2, 0, 2, 1, 1}
                                                  : std::vector<int32_t>{0, 1, 2, 0};
            Buffer dmids(mcnt * 4), dmgrp(k::kMmvqIdsGroupBytes);
            dmids.put(mids.data(), mcnt * 4);
            k::native_mmvq_ids_group(dmids.as<int32_t>(), mcnt, dmgrp.ptr, stream);
            constexpr float kGuard = 777.5f;
            std::vector<float> poison(size_t(mcnt) * ystride, kGuard);

            std::vector<int> ttypes = {12, 17, 18, 22};  // q4_K, iq2_xs, iq3_xxs, iq2_s
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(13)) ttypes.push_back(13);  // q5_K (STRATA_METAL_Q568_K1)
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(14)) ttypes.push_back(14);  // q6_K (STRATA_METAL_Q568_K1)
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(8))  ttypes.push_back(8);   // q8_0 (STRATA_METAL_Q568_K1)
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(21)) ttypes.push_back(21);  // iq3_s (STRATA_METAL_IQ3S_K1=1)
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(16)) ttypes.push_back(16);  // iq2_xxs (STRATA_METAL_IQ3S_K1=1)
            for (int t : ttypes) {
                auto gt = ggml_type(t);
                ggml_quantize_init(gt);
                const size_t eb = k::native_mmvq_weight_bytes(t, mni, mno);
                std::vector<uint8_t> packed(eb * n_exp);
                ggml_quantize_chunk(gt, mwf.data(), packed.data(), 0, n_exp * mno, mni, mimp.data());
                std::vector<float> dwf(mwf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dmw(packed.size()); dmw.put(packed.data(), packed.size());
                std::vector<const void*> tab(n_exp);
                for (int e = 0; e < n_exp; ++e) tab[e] = static_cast<uint8_t*>(dmw.ptr) + size_t(e) * eb;
                Buffer dtab(n_exp * sizeof(void*)); dtab.put(tab.data(), n_exp * sizeof(void*));
                std::vector<float> ref(size_t(mcnt) * ystride, kGuard);
                for (int r = 0; r < mcnt; ++r) {
                    for (int o = 0; o < mno; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < mni; ++i)
                            acc += double(dwf[(size_t(mids[r]) * mno + o) * mni + i]) * mxq[size_t(r) * mni + i];
                        ref[size_t(r) * ystride + o] = float(acc);
                    }
                }
                Buffer dy(size_t(mcnt) * ystride * 4);
                for (bool grp : {false, true}) {
                    dy.put(poison.data(), poison.size() * 4);
                    k::MmvqIds a{dtab.as<const void*>(), dmids.as<int32_t>(), 0, mqx.ptr,
                                 k::native_q8_1_bytes(mni), 1, dy.as(), ystride};
                    if (grp) { a.group_buf = dmgrp.ptr; a.group_ready = true; }
                    k::native_mmvq_ids(t, a, mcnt, mni, mno, stream);
                    ck(g::stream_synchronize(stream));
                    auto got = dy.read(size_t(mcnt) * ystride);
                    int oob = 0;
                    for (int r = 0; r < mcnt; ++r)
                        for (int p = 0; p < y_pad; ++p)
                            if (got[size_t(r) * ystride + mno + p] != kGuard) ++oob;
                    if (oob) { std::printf("FAIL: %s %s no=%d wrote %d OOB guard floats\n", ggml_type_name(gt), grp ? "k1g" : "k1", mno, oob); bad += oob; }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "moe tail %s %s no=%d c=%d", ggml_type_name(gt), grp ? "k1g" : "k1", mno, mcnt);
                    bad += compare(got, ref, lbl, 1e-3f);
                }
            }
        }

        // (c) Q8_0 rows=1 regression for nr=4 vs poly_mul_q8_0_k4 grid-size gating (ni=2048,
        // no in {1024, 2048, 3072, 4096} for kind=0 and {512,512}, {1024,1024}, {2048,2048} for kind=9):
        // pre-fills destinations with NaN so any unwritten output element fails immediately.
        {
            const int qni = 2048, qno_max = 4096;
            auto qt = GGML_TYPE_Q8_0;
            ggml_quantize_init(qt);
            std::vector<float> qimp(qni, 1.0f);
            auto qx = values(size_t(2) * qni, 0.65f);
            Buffer dqx(qx), qq(k::native_q8_1_bytes(qni, 2));
            k::native_quantize_q8_1(dqx.as(), qq.ptr, qni, 2, stream);
            ck(g::stream_synchronize(stream));
            auto qqb = qq.read<uint8_t>(k::native_q8_1_bytes(qni, 2));
            std::vector<float> qxq(qx.size());
            for (size_t i = 0; i < qx.size(); ++i) {
                _Float16 d; std::memcpy(&d, qqb.data() + (i / 32) * 36, 2);
                qxq[i] = float(d) * reinterpret_cast<int8_t*>(qqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto qwf = values(size_t(qno_max) * qni, 0.35f);
            const size_t qwb_max = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, qni, qno_max);
            const size_t qrow_bytes = qwb_max / size_t(qno_max);
            std::vector<uint8_t> qpacked(qwb_max);
            ggml_quantize_chunk(qt, qwf.data(), qpacked.data(), 0, qno_max, qni, qimp.data());
            std::vector<float> qdwf(qwf.size());
            ggml_get_type_traits(qt)->to_float(qpacked.data(), qdwf.data(), qdwf.size());
            Buffer dqw(qwb_max);
            dqw.put(qpacked.data(), qwb_max);

            auto cpu_ref = [&](int row_off, int n_out, int x_row) {
                std::vector<float> ref(static_cast<size_t>(n_out));
                for (int o = 0; o < n_out; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < qni; ++i)
                        acc += double(qdwf[size_t(row_off + o) * qni + i]) * qxq[size_t(x_row) * qni + i];
                    ref[size_t(o)] = float(acc);
                }
                return ref;
            };

            for (int qno : {1024, 2048, 3072, 4096}) {
                std::vector<float> nan_fill(size_t(qno), NAN);
                Buffer dy(size_t(qno) * 4);
                dy.put(nan_fill.data(), nan_fill.size() * 4);
                k::native_mmvq(GGML_TYPE_Q8_0, dqw.ptr, qq.ptr, dy.as(), qni, qno, 1, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=0 %dx%d r=1", qno, qni);
                bad += compare(dy.read(size_t(qno)), cpu_ref(0, qno, 0), lbl, 1e-3f);
            }

            const size_t x_row_bytes = k::native_q8_1_bytes(qni, 1);
            for (auto [n0, n1] : {std::pair{512, 512}, std::pair{1024, 1024}, std::pair{2048, 2048}}) {
                std::vector<float> nan0(size_t(n0), NAN), nan1(size_t(n1), NAN);
                Buffer dy0(size_t(n0) * 4), dy1(size_t(n1) * 4);
                dy0.put(nan0.data(), nan0.size() * 4);
                dy1.put(nan1.data(), nan1.size() * 4);
                k::NativeMmvqMany m{};
                m.count = 2;
                m.w[0] = dqw.ptr;
                m.w[1] = static_cast<uint8_t*>(dqw.ptr) + size_t(n0) * qrow_bytes;
                m.x_q8_1[0] = qq.ptr;
                m.x_q8_1[1] = static_cast<uint8_t*>(qq.ptr) + x_row_bytes;
                m.y[0] = dy0.as();
                m.y[1] = dy1.as();
                m.n_out[0] = n0;
                m.n_out[1] = n1;
                k::native_mmvq_many(GGML_TYPE_Q8_0, m, qni, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=9 {%d,%d}x%d m0", n0, n1, qni);
                bad += compare(dy0.read(size_t(n0)), cpu_ref(0, n0, 0), lbl, 1e-3f);
                std::snprintf(lbl, sizeof(lbl), "q8_0 nr4/k4 kind=9 {%d,%d}x%d m1", n0, n1, qni);
                bad += compare(dy1.read(size_t(n1)), cpu_ref(n0, n1, 1), lbl, 1e-3f);
            }
        }
        // (d) BW2 multi-row & odd-tail parity for Q6_K/Q5_K/Q4_K/Q8_0/IQ4_XS:
        // Covers rows in {1,2,3,4,5,8} and non-multiple-of-4/8/16/64 no in {1,3,17,255,257,1025,2051}
        // (exercising both fast_r2/r3/r4/r8 and mma256 with NaN-initialized output + OOB guard floats),
        // plus Q8_0 ni=288 (multiple of 32, non-multiple of 256) and native_mmvq_many_rows with total>=2048.
        {
            const int bni = 512, bno_max = 2051, kPad = 64;
            const float kGuard = -123456.75f;
            auto bx = values(size_t(8) * bni, 0.7f);
            Buffer dbx(bx), bq(k::native_q8_1_bytes(bni, 8));
            k::native_quantize_q8_1(dbx.as(), bq.ptr, bni, 8, stream);
            ck(g::stream_synchronize(stream));
            auto bqb = bq.read<uint8_t>(k::native_q8_1_bytes(bni, 8));
            std::vector<float> bxq(bx.size());
            for (size_t i = 0; i < bx.size(); ++i) {
                _Float16 d; std::memcpy(&d, bqb.data() + (i / 32) * 36, 2);
                bxq[i] = float(d) * reinterpret_cast<int8_t*>(bqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto bwf = values(size_t(bno_max) * bni, 0.4f);
            std::vector<float> bimp(bni, 1.0f);

            for (int t : {14, 13, 12, 8, 23}) {
                auto gt = ggml_type(t);
                ggml_quantize_init(gt);
                const size_t wb = k::native_mmvq_weight_bytes(t, bni, bno_max);
                const size_t rb = wb / size_t(bno_max);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, bwf.data(), packed.data(), 0, bno_max, bni, bimp.data());
                std::vector<float> dwf(bwf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb);
                dw.put(packed.data(), wb);

                // Precompute full [8, bno_max] CPU reference once per type
                std::vector<float> ref_all(size_t(8) * bno_max);
                for (int r = 0; r < 8; ++r) {
                    for (int o = 0; o < bno_max; ++o) {
                        double acc = 0.0;
                        for (int i = 0; i < bni; ++i)
                            acc += double(dwf[size_t(o) * bni + i]) * bxq[size_t(r) * bni + i];
                        ref_all[size_t(r) * bno_max + o] = float(acc);
                    }
                }

                for (int no : {1, 3, 17, 255, 257, 1025, 2051}) {
                    for (int rows : {1, 2, 3, 4, 5, 8}) {
                        const size_t out_n = size_t(rows) * no;
                        std::vector<float> init(out_n + kPad, NAN);
                        for (int p = 0; p < kPad; ++p) init[out_n + p] = kGuard;
                        Buffer dy(init.size() * 4);
                        dy.put(init.data(), init.size() * 4);
                        k::native_mmvq(t, dw.ptr, bq.ptr, dy.as(), bni, no, rows, stream);
                        ck(g::stream_synchronize(stream));
                        auto got_full = dy.read(init.size());
                        int oob = 0;
                        for (int p = 0; p < kPad; ++p) if (got_full[out_n + p] != kGuard) ++oob;
                        if (oob) { std::printf("FAIL: bw2 %s no=%d r=%d wrote %d OOB guard floats\n", ggml_type_name(gt), no, rows, oob); bad += oob; }
                        std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(out_n));
                        std::vector<float> ref(out_n);
                        for (int r = 0; r < rows; ++r)
                            std::copy_n(ref_all.data() + size_t(r) * bno_max, no, ref.data() + size_t(r) * no);
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "bw2 %s no=%d r=%d", ggml_type_name(gt), no, rows);
                        bad += compare(got, ref, lbl, 1e-3f);
                    }
                }

                // native_mmvq_many_rows with total >= 2048 (mma256 + kind=9 odd tails: {1025, 1026})
                for (int rows : {2, 3, 4, 5, 8}) {
                    const int n0 = 1025, n1 = 1026;
                    std::vector<float> i0(size_t(rows) * n0 + kPad, NAN), i1(size_t(rows) * n1 + kPad, NAN);
                    for (int p = 0; p < kPad; ++p) { i0[size_t(rows) * n0 + p] = kGuard; i1[size_t(rows) * n1 + p] = kGuard; }
                    Buffer dy0(i0.size() * 4), dy1(i1.size() * 4);
                    dy0.put(i0.data(), i0.size() * 4); dy1.put(i1.data(), i1.size() * 4);
                    k::NativeMmvqMany m{};
                    m.count = 2;
                    m.w[0] = dw.ptr; m.w[1] = static_cast<uint8_t*>(dw.ptr) + size_t(n0) * rb;
                    m.x_q8_1[0] = bq.ptr; m.x_q8_1[1] = bq.ptr;
                    m.y[0] = dy0.as(); m.y[1] = dy1.as();
                    m.n_out[0] = n0; m.n_out[1] = n1;
                    k::native_mmvq_many_rows(t, m, bni, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto g0 = dy0.read(i0.size()), g1 = dy1.read(i1.size());
                    for (int p = 0; p < kPad; ++p) {
                        if (g0[size_t(rows) * n0 + p] != kGuard || g1[size_t(rows) * n1 + p] != kGuard) ++bad;
                    }
                    std::vector<float> r0(size_t(rows) * n0), r1(size_t(rows) * n1);
                    for (int r = 0; r < rows; ++r) {
                        std::copy_n(ref_all.data() + size_t(r) * bno_max, n0, r0.data() + size_t(r) * n0);
                        std::copy_n(ref_all.data() + size_t(r) * bno_max + n0, n1, r1.data() + size_t(r) * n1);
                    }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "bw2 many_rows %s {1025,1026} r=%d m0", ggml_type_name(gt), rows);
                    bad += compare(std::vector<float>(g0.begin(), g0.begin() + ptrdiff_t(size_t(rows) * n0)), r0, lbl, 1e-3f);
                    std::snprintf(lbl, sizeof(lbl), "bw2 many_rows %s {1025,1026} r=%d m1", ggml_type_name(gt), rows);
                    bad += compare(std::vector<float>(g1.begin(), g1.begin() + ptrdiff_t(size_t(rows) * n1)), r1, lbl, 1e-3f);
                }
            }

            // Q8_0 with ni=288 (multiple of 32, NOT multiple of 256)
            {
                const int qni = 288, qno_max = 2051;
                ggml_quantize_init(GGML_TYPE_Q8_0);
                auto qx = values(size_t(8) * qni, 0.7f);
                Buffer dqx(qx), qq(k::native_q8_1_bytes(qni, 8));
                k::native_quantize_q8_1(dqx.as(), qq.ptr, qni, 8, stream);
                ck(g::stream_synchronize(stream));
                auto qqb = qq.read<uint8_t>(k::native_q8_1_bytes(qni, 8));
                std::vector<float> qxq(qx.size());
                for (size_t i = 0; i < qx.size(); ++i) {
                    _Float16 d; std::memcpy(&d, qqb.data() + (i / 32) * 36, 2);
                    qxq[i] = float(d) * reinterpret_cast<int8_t*>(qqb.data())[(i / 32) * 36 + 4 + i % 32];
                }
                auto qwf = values(size_t(qno_max) * qni, 0.4f);
                std::vector<float> qimp(qni, 1.0f);
                const size_t wb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, qni, qno_max);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, qwf.data(), packed.data(), 0, qno_max, qni, qimp.data());
                std::vector<float> dwf(qwf.size());
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb); dw.put(packed.data(), wb);
                for (int no : {1, 3, 2051}) {
                    for (int rows : {1, 2, 3, 4, 5, 8}) {
                        std::vector<float> init(size_t(rows) * no, NAN);
                        Buffer dy(init.size() * 4); dy.put(init.data(), init.size() * 4);
                        k::native_mmvq(GGML_TYPE_Q8_0, dw.ptr, qq.ptr, dy.as(), qni, no, rows, stream);
                        ck(g::stream_synchronize(stream));
                        std::vector<float> ref(size_t(rows) * no);
                        for (int r = 0; r < rows; ++r) for (int o = 0; o < no; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < qni; ++i) acc += double(dwf[size_t(o) * qni + i]) * qxq[size_t(r) * qni + i];
                            ref[size_t(r) * no + o] = float(acc);
                        }
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "bw2 q8_0 ni=288 no=%d r=%d", no, rows);
                        bad += compare(dy.read(ref.size()), ref, lbl, 1e-3f);
                    }
                }
            }
        }
    }

    // Fused routed-expert gate_up + SwiGLU + Q8_1 (poly_mul_*_k1_gu_swiglu_q8 & _k1g_gu_swiglu_q8)
    // across Q4_K, IQ2_XS, IQ3_XXS, IQ2_S, NVFP4, including ungrouped, grouped (group size > 8), and id == -1 zeroing.
    {
        g::metal::set_optimize(true);
        const int fni = 512, fnf = 256, n_exp = 6, fcount = 32;
        auto fwf = values(size_t(n_exp) * (2 * fnf) * fni, 0.5f);
        auto fx = values(size_t(fcount) * fni, 0.7f);
        std::vector<float> fimp(fni, 1.f);
        Buffer dfx(fx), fqx(k::native_q8_1_bytes(fni, fcount));
        k::native_quantize_q8_1(dfx.as(), fqx.ptr, fni, fcount, stream);
        ck(g::stream_synchronize(stream));

        // Expert 0 appears 9 times (> 8 chunk!), expert 2 appears 3 times, expert 4 appears 1 time, and -1 appears 3 times!
        std::vector<int32_t> fids = {
            0, -1, 0, 2, 0, 3, 0, 5,
            0, 2, 0, 1, 0, 4, 0, 5,
            0, 3, 2, -1, 3, 5, 1, 3,
            5, 1, 3, 5, 1, -1, 5, 1,
        };
        // Non-negative copy for unfused reference (we zero -1 rows in reference explicitly)
        std::vector<int32_t> fids_ref = fids;
        for (int32_t& id : fids_ref) if (id < 0) id = 0;

        std::vector<int32_t> fids_all_pruned(fcount, -1);
        Buffer dfids(fcount * 4), dfids_ref(fcount * 4), dfids_all(fcount * 4),
            dfgrp(k::kMmvqIdsGroupBytes), dfgrp_all(k::kMmvqIdsGroupBytes);
        dfids.put(fids.data(), fcount * 4);
        dfids_ref.put(fids_ref.data(), fcount * 4);
        dfids_all.put(fids_all_pruned.data(), fcount * 4);
        k::native_mmvq_ids_group(dfids.as<int32_t>(), fcount, dfgrp.ptr, stream);
        k::native_mmvq_ids_group(dfids_all.as<int32_t>(), fcount, dfgrp_all.ptr, stream);

        const size_t q8_out_bytes = k::native_q8_1_bytes(fnf, fcount);
        const size_t q8_row_bytes = k::native_q8_1_bytes(fnf, 1);

        // Ungrouped poly_mul_*_k1_gu_swiglu_q8 zeroes id < 0 rows (expect_skip_byte == 0x00).
        // Grouped poly_mul_*_k1g_gu_swiglu_q8 skips id < 0 rows excluded by poly_mmvq_ids_group
        // (leaving the 0x5A sentinel untouched, matching poly_mul_*_k1g's pruned-slot contract).
        auto cmp_q8_with_skip = [&](const Buffer& got_b, const Buffer& ref_b, const std::vector<int32_t>& ids_v,
                                    uint8_t expect_skip_byte, const char* lbl) {
            auto gv = got_b.read<uint8_t>(q8_out_bytes);
            auto rv = ref_b.read<uint8_t>(q8_out_bytes);
            int mism = 0;
            const size_t nblk_row = size_t(fnf / 32);
            for (int r = 0; r < fcount; ++r) {
                const size_t base = size_t(r) * q8_row_bytes;
                if (ids_v[r] < 0) {
                    for (size_t i = 0; i < q8_row_bytes; ++i)
                        if (gv[base + i] != expect_skip_byte) ++mism;
                } else {
                    for (size_t b = 0; b < nblk_row; ++b) {
                        const uint8_t* gb = gv.data() + base + b * 36;
                        const uint8_t* rb = rv.data() + base + b * 36;
                        _Float16 gd, gs, rd, rs;
                        std::memcpy(&gd, gb, 2); std::memcpy(&gs, gb + 2, 2);
                        std::memcpy(&rd, rb, 2); std::memcpy(&rs, rb + 2, 2);
                        if (std::abs(float(gd) - float(rd)) > 1e-4f + 2e-3f * std::abs(float(rd))) ++mism;
                        if (std::abs(float(gs) - float(rs)) > 1e-3f + 2e-3f * std::abs(float(rs))) ++mism;
                        for (int j = 0; j < 32; ++j) {
                            const float vg = float(gd) * float(int8_t(gb[4 + j]));
                            const float vr = float(rd) * float(int8_t(rb[4 + j]));
                            if (std::abs(vg - vr) > std::max(2e-3f, 2.0f * std::abs(float(rd)))) ++mism;
                        }
                    }
                }
            }
            std::printf("%s: %d mismatches across %zu bytes\n", lbl, mism, q8_out_bytes);
            return mism;
        };

        g::DeviceProp dp{};
        const bool is_a10 = g::get_device_properties(&dp, 0) == g::kSuccess && std::string(dp.gcnArchName) == "apple10";
        const bool autotune = p::metal_detail::metal_autotune_enabled();
        const int iq3s_env = p::metal_detail::parse_optional_bool_env("STRATA_METAL_IQ3S_K1");
        const bool want_iq3s_k1 = (iq3s_env >= 0) ? (iq3s_env != 0) : autotune;
        const int iq3_mma_env = p::metal_detail::parse_optional_bool_env("STRATA_METAL_IQ3_MMA");
        const bool want_iq3_mma = is_a10 && ((iq3_mma_env >= 0) ? (iq3_mma_env != 0) : autotune);
        const bool want_t21 = want_iq3_mma || want_iq3s_k1;
        const bool want_t16 = want_iq3s_k1;
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(21) != want_t21 ||
            p::native_mmvq_ids_gu_swiglu_q8_supported(16) != want_t16) {
            std::printf("FAIL: STRATA_METAL_IQ3S_K1/IQ3_MMA gate mismatch (want_t21=%d want_t16=%d)\n",
                        int(want_t21), int(want_t16));
            ++bad;
        }
        const char* q568_env = std::getenv("STRATA_METAL_Q568_K1");
        const bool want_q568 = (q568_env && *q568_env) ? (std::string(q568_env) != "0") : is_a10;
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(13) != want_q568 ||
            p::native_mmvq_ids_gu_swiglu_q8_supported(14) != want_q568 ||
            p::native_mmvq_ids_gu_swiglu_q8_supported(8) != want_q568) {
            std::printf("FAIL: STRATA_METAL_Q568_K1 opt-in gate mismatch (want=%d)\n", want_q568);
            ++bad;
        }
        std::vector<int> ftypes = {12, 17, 18, 22, 40};
        if (want_q568) { ftypes.push_back(13); ftypes.push_back(14); ftypes.push_back(8); }
        if (want_t21) ftypes.push_back(21);
        if (want_t16) ftypes.push_back(16);
        for (int ftype : ftypes) {
            auto ft = ggml_type(ftype);
            ggml_quantize_init(ft);
            const size_t gu_half_bytes = k::native_mmvq_weight_bytes(ftype, fni, fnf);
            const size_t exp_bytes = 2 * gu_half_bytes;
            std::vector<uint8_t> fpacked(exp_bytes * n_exp);
            ggml_quantize_chunk(ft, fwf.data(), fpacked.data(), 0, n_exp * (2 * fnf), fni, fimp.data());
            Buffer dfw(fpacked.size());
            dfw.put(fpacked.data(), fpacked.size());
            std::vector<const void*> ftab(n_exp);
            for (int e = 0; e < n_exp; ++e) ftab[e] = static_cast<uint8_t*>(dfw.ptr) + size_t(e) * exp_bytes;
            Buffer dftab(n_exp * sizeof(void*));
            dftab.put(ftab.data(), n_exp * sizeof(void*));

            Buffer fg_ref(size_t(fcount) * 2 * fnf * 4), fq_ref(q8_out_bytes), fq_ung(q8_out_bytes), fq_grp(q8_out_bytes),
                fq_all_u(q8_out_bytes), fq_all_g(q8_out_bytes);
            for (int every : {1, 8}) {
                // Unfused reference: native_mmvq_ids + swiglu_rows_quantize_q8_1
                k::MmvqIds ref_ids{dftab.as<const void*>(), dfids_ref.as<int32_t>(), 0, fqx.ptr,
                                   k::native_q8_1_bytes(fni), every, fg_ref.as(), size_t(2 * fnf)};
                k::native_mmvq_ids(ftype, ref_ids, fcount, fni, 2 * fnf, stream);
                p::swiglu_rows_quantize_q8_1(fg_ref.as(), fq_ref.ptr, fnf, fcount, stream);

                // Pre-fill outputs with non-zero sentinel (0x5A) to verify ungrouped zeroes id == -1 and grouped leaves it untouched
                ck(g::memset_async(fq_ung.ptr, 0x5A, q8_out_bytes, stream));
                ck(g::memset_async(fq_grp.ptr, 0x5A, q8_out_bytes, stream));
                ck(g::memset_async(fq_all_u.ptr, 0x5A, q8_out_bytes, stream));
                ck(g::memset_async(fq_all_g.ptr, 0x5A, q8_out_bytes, stream));

                p::MmvqIdsGuSwiglu gu_ung{dftab.as<const void*>(), dfids.as<int32_t>(), 0, gu_half_bytes,
                                          fqx.ptr, k::native_q8_1_bytes(fni), every, fq_ung.ptr};
                p::MmvqIdsGuSwiglu gu_grp = gu_ung;
                gu_grp.q8_out = fq_grp.ptr;
                gu_grp.group_buf = dfgrp.ptr;
                gu_grp.group_ready = true;

                p::MmvqIdsGuSwiglu gu_all_u = gu_ung;
                gu_all_u.ids = dfids_all.as<int32_t>();
                gu_all_u.q8_out = fq_all_u.ptr;
                p::MmvqIdsGuSwiglu gu_all_g = gu_all_u;
                gu_all_g.q8_out = fq_all_g.ptr;
                gu_all_g.group_buf = dfgrp_all.ptr;
                gu_all_g.group_ready = true;

                const bool ok_u = p::native_mmvq_ids_gu_swiglu_q8(ftype, gu_ung, fcount, fni, fnf, stream);
                const bool ok_g = p::native_mmvq_ids_gu_swiglu_q8(ftype, gu_grp, fcount, fni, fnf, stream);
                const bool ok_au = p::native_mmvq_ids_gu_swiglu_q8(ftype, gu_all_u, fcount, fni, fnf, stream);
                const bool ok_ag = p::native_mmvq_ids_gu_swiglu_q8(ftype, gu_all_g, fcount, fni, fnf, stream);
                ck(g::stream_synchronize(stream));
                if (!ok_u || !ok_g || !ok_au || !ok_ag) {
                    std::printf("FAIL: native_mmvq_ids_gu_swiglu_q8 returned false for %s every=%d\n",
                                ggml_type_name(ft), every);
                    ++bad;
                    continue;
                }
                char flbl[128];
                std::snprintf(flbl, sizeof(flbl), "gu_swiglu_q8 ungrouped %s every=%d", ggml_type_name(ft), every);
                bad += cmp_q8_with_skip(fq_ung, fq_ref, fids, 0x00, flbl);
                std::snprintf(flbl, sizeof(flbl), "gu_swiglu_q8 grouped %s every=%d", ggml_type_name(ft), every);
                bad += cmp_q8_with_skip(fq_grp, fq_ref, fids, 0x5A, flbl);
                std::snprintf(flbl, sizeof(flbl), "gu_swiglu_q8 all-pruned ungrouped %s every=%d", ggml_type_name(ft), every);
                bad += cmp_q8_with_skip(fq_all_u, fq_ref, fids_all_pruned, 0x00, flbl);
                std::snprintf(flbl, sizeof(flbl), "gu_swiglu_q8 all-pruned grouped %s every=%d", ggml_type_name(ft), every);
                bad += cmp_q8_with_skip(fq_all_g, fq_ref, fids_all_pruned, 0x5A, flbl);
            }
        }
    }

    // Zero-bandwidth id = -1 skip verification across _k1, _k1g (mixed + all -1), and generic poly_mul (NR=1 and NR=4).
    {
        const int sni = 256, sno = 256, n_exp = 4, scount = 32;  // sno * scount = 8192 -> triggers _k1 / _k1g
        auto swf = values(size_t(n_exp) * sno * sni, 0.5f);
        auto sx = values(size_t(scount) * sni, 0.7f);
        std::vector<float> simp(sni, 1.f);
        Buffer dsx(sx), sqx(k::native_q8_1_bytes(sni, scount));
        k::native_quantize_q8_1(dsx.as(), sqx.ptr, sni, scount, stream);
        ck(g::stream_synchronize(stream));
        auto sqb = sqx.read<uint8_t>(k::native_q8_1_bytes(sni, scount));
        std::vector<float> sxq(sx.size());
        for (size_t i = 0; i < sx.size(); ++i) {
            _Float16 d;
            std::memcpy(&d, sqb.data() + (i / 32) * 36, 2);
            sxq[i] = float(d) * reinterpret_cast<int8_t*>(sqb.data())[(i / 32) * 36 + 4 + i % 32];
        }
        std::vector<int32_t> mixed_ids = {
            0, -1, 2, -1, 0, 1, -1, 2,
            -1, 0, -1, 1, 2, -1, 0, -1,
            1, 2, -1, 0, -1, 1, 2, 0,
            -1, -1, 1, -1, 2, 0, -1, 1,
        };
        std::vector<int32_t> all_neg(scount, -1);
        Buffer d_mixed(scount * 4), d_allneg(scount * 4), d_grp_m(k::kMmvqIdsGroupBytes), d_grp_n(k::kMmvqIdsGroupBytes);
        d_mixed.put(mixed_ids.data(), scount * 4);
        d_allneg.put(all_neg.data(), scount * 4);
        k::native_mmvq_ids_group(d_mixed.as<int32_t>(), scount, d_grp_m.ptr, stream);
        k::native_mmvq_ids_group(d_allneg.as<int32_t>(), scount, d_grp_n.ptr, stream);
        std::vector<float> poison(size_t(scount) * sno, 999.0f);
        std::vector<float> zeros(size_t(scount) * sno, 0.0f);

        std::vector<int> stypes = {17, 22, 12, 13, 14, 18, 40, 8};  // iq2_xs, iq2_s, q4_K, q5_K, q6_K, iq3_xxs, nvfp4, q8_0
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(21)) stypes.push_back(21);  // iq3_s (STRATA_METAL_IQ3S_K1=1)
        if (p::native_mmvq_ids_gu_swiglu_q8_supported(16)) stypes.push_back(16);  // iq2_xxs (STRATA_METAL_IQ3S_K1=1)
        for (int stype : stypes) {
            auto st = ggml_type(stype);
            ggml_quantize_init(st);
            const size_t ebytes = k::native_mmvq_weight_bytes(stype, sni, sno);
            std::vector<uint8_t> spacked(ebytes * n_exp);
            ggml_quantize_chunk(st, swf.data(), spacked.data(), 0, n_exp * sno, sni, simp.data());
            std::vector<float> sdwf(swf.size());
            ggml_get_type_traits(st)->to_float(spacked.data(), sdwf.data(), sdwf.size());
            Buffer dsw(spacked.size());
            dsw.put(spacked.data(), spacked.size());
            // Slot 3 is nullptr (unmapped miss); slots 0..2 are valid.
            std::vector<const void*> stab = {
                static_cast<uint8_t*>(dsw.ptr) + 0 * ebytes,
                static_cast<uint8_t*>(dsw.ptr) + 1 * ebytes,
                static_cast<uint8_t*>(dsw.ptr) + 2 * ebytes,
                nullptr,
            };
            Buffer dstab(stab.size() * sizeof(void*));
            dstab.put(stab.data(), stab.size() * sizeof(void*));
            std::vector<float> ref(size_t(scount) * sno, 999.0f);
            for (int r = 0; r < scount; ++r) {
                if (mixed_ids[r] < 0) continue;
                for (int o = 0; o < sno; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < sni; ++i)
                        acc += double(sdwf[(size_t(mixed_ids[r]) * sno + o) * sni + i]) * sxq[size_t(r) * sni + i];
                    ref[size_t(r) * sno + o] = float(acc);
                }
            }
            Buffer dy(size_t(scount) * sno * 4);
            // (a) optimize=true -> _k1 (or generic NR=4 for q8_0)
            g::metal::set_optimize(true);
            dy.put(poison.data(), poison.size() * 4);
            k::MmvqIds a_k1{dstab.as<const void*>(), d_mixed.as<int32_t>(), 0, sqx.ptr,
                            k::native_q8_1_bytes(sni), 1, dy.as(), sno};
            k::native_mmvq_ids(stype, a_k1, scount, sni, sno, stream);
            ck(g::stream_synchronize(stream));
            auto got_k1 = dy.read(size_t(scount) * sno);
            for (int r = 0; r < scount; ++r)
                if (mixed_ids[r] < 0)
                    for (int o = 0; o < sno; ++o)
                        if (got_k1[size_t(r) * sno + o] != 999.0f) ++bad;
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "id=-1 skip k1 %s", ggml_type_name(st));
            bad += compare(got_k1, ref, lbl, 1e-3f);

            // (b) optimize=true grouped -> _k1g (mixed + all -1)
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(stype)) {
                dy.put(poison.data(), poison.size() * 4);
                k::MmvqIds a_k1g = a_k1;
                a_k1g.group_buf = d_grp_m.ptr;
                a_k1g.group_ready = true;
                k::native_mmvq_ids(stype, a_k1g, scount, sni, sno, stream);
                ck(g::stream_synchronize(stream));
                auto got_k1g = dy.read(size_t(scount) * sno);
                for (int r = 0; r < scount; ++r)
                    if (mixed_ids[r] < 0)
                        for (int o = 0; o < sno; ++o)
                            if (got_k1g[size_t(r) * sno + o] != 999.0f) ++bad;
                std::snprintf(lbl, sizeof(lbl), "id=-1 skip k1g mixed %s", ggml_type_name(st));
                bad += compare(got_k1g, ref, lbl, 1e-3f);

                dy.put(poison.data(), poison.size() * 4);
                a_k1g.ids = d_allneg.as<int32_t>();
                a_k1g.group_buf = d_grp_n.ptr;
                k::native_mmvq_ids(stype, a_k1g, scount, sni, sno, stream);
                ck(g::stream_synchronize(stream));
                std::snprintf(lbl, sizeof(lbl), "id=-1 skip k1g all-neg %s", ggml_type_name(st));
                bad += compare(dy.read(size_t(scount) * sno), poison, lbl, 0.0f);
            }

            // (c) optimize=false -> generic poly_mul (NR=4 for scount*sno>=8192, NR=1 for count=4)
            g::metal::set_optimize(false);
            dy.put(poison.data(), poison.size() * 4);
            k::native_mmvq_ids(stype, a_k1, scount, sni, sno, stream);
            ck(g::stream_synchronize(stream));
            std::snprintf(lbl, sizeof(lbl), "id=-1 skip generic NR=4 %s", ggml_type_name(st));
            bad += compare(dy.read(size_t(scount) * sno), ref, lbl, 1e-3f);

            dy.put(poison.data(), poison.size() * 4);
            k::native_mmvq_ids(stype, a_k1, 4, sni, sno, stream);
            ck(g::stream_synchronize(stream));
            std::vector<float> ref4(ref.begin(), ref.begin() + 4 * sno);
            std::snprintf(lbl, sizeof(lbl), "id=-1 skip generic NR=1 %s", ggml_type_name(st));
            bad += compare(dy.read(4 * sno), ref4, lbl, 1e-3f);
        }
        g::metal::set_optimize(true);
    }
    // [T1-B] Mmq::mul_at parity: scattered non-contiguous offsets inside one Metal buffer
    // across IQ3_XXS (18), IQ2_XS (17), Q4_K (12), Q8_0 (8), multiple tile classes,
    // both from == nullptr and from != nullptr, plus error handling and no-op edge cases.
    p::metal_detail::allow_mm_rows(true);
    g::metal::set_optimize(true);
    if (p::metal_detail::mm_rows(256)) {
        const int ni_at = 256, no_at = 128;
        constexpr int n_exp = 6;
        auto wf_at = values(size_t(n_exp) * no_at * ni_at, 0.45f);
        std::vector<float> imp_at(ni_at, 1.0f);

        // Scatter experts in non-contiguous permuted order inside a single buffer with irregular 16B-aligned gaps.
        // Start slot0 at a non-zero base offset (64 bytes) inside the Metal allocation to exercise base-offset handling.
        constexpr size_t kBaseOff = 64;
        constexpr int kOrder[n_exp] = {4, 1, 5, 0, 3, 2};
        constexpr size_t kGap[n_exp] = {32, 160, 48, 256, 80, 112};

        struct CaseCfg {
            const char* name;
            std::vector<int32_t> counts;   // per-expert row counts (includes empty expert!)
            int32_t bound0;                // non-zero starting bound to exercise slicing
            bool use_from;
        };
        const std::vector<CaseCfg> cases = {
            {"tile16_direct",  {6, 0, 10, 4, 9, 3},    2, false},
            {"tile32_direct",  {12, 24, 0, 19, 8, 21}, 0, false},
            {"tile64_direct",  {35, 0, 44, 17, 29, 9}, 3, false},
            {"tile32_indexed", {15, 22, 0, 11, 18, 7}, 1, true},
            {"tile64_indexed", {40, 12, 0, 38, 5, 27}, 0, true},
        };

        for (int t : {18, 17, 12, 8}) {  // IQ3_XXS, IQ2_XS, Q4_K, Q8_0
            auto gt = ggml_type(t);
            ggml_quantize_init(gt);
            const size_t wb = k::native_mmvq_weight_bytes(t, ni_at, no_at);
            const size_t wb_aligned = (wb + 15u) & ~size_t(15u);
            std::vector<uint8_t> packed(size_t(n_exp) * wb_aligned, 0);
            for (int e = 0; e < n_exp; ++e) {
                ggml_quantize_chunk(gt, wf_at.data() + size_t(e) * no_at * ni_at,
                                    packed.data() + size_t(e) * wb_aligned, 0, no_at, ni_at, imp_at.data());
            }

            // Build scattered single-buffer layout + device offsets relative to w_base (= buf + kBaseOff).
            size_t cur = kBaseOff;
            std::vector<int64_t> offsets(n_exp, 0);
            for (int slot = 0; slot < n_exp; ++slot) {
                const int e = kOrder[slot];
                offsets[size_t(e)] = int64_t(cur - kBaseOff);
                cur += wb_aligned + kGap[slot];
            }
            const size_t total_buf = cur + 256;
            std::vector<uint8_t> scattered(total_buf, 0xA5);
            for (int e = 0; e < n_exp; ++e) {
                std::memcpy(scattered.data() + kBaseOff + size_t(offsets[size_t(e)]),
                            packed.data() + size_t(e) * wb_aligned, wb);
            }

            Buffer dw_contig(packed.size()), dw_scat(total_buf), d_at(size_t(n_exp) * sizeof(int64_t));
            dw_contig.put(packed.data(), packed.size());
            dw_scat.put(scattered.data(), scattered.size());
            d_at.put(offsets.data(), size_t(n_exp) * sizeof(int64_t));
            const uint8_t* w_base = static_cast<const uint8_t*>(dw_scat.ptr) + kBaseOff;

            p::Mmq mmq;
            for (const auto& cc : cases) {
                std::vector<int32_t> bounds(size_t(n_exp) + 1, 0);
                bounds[0] = cc.bound0;
                int max_r = 0;
                for (int e = 0; e < n_exp; ++e) {
                    bounds[size_t(e) + 1] = bounds[size_t(e)] + cc.counts[size_t(e)];
                    max_r = std::max(max_r, cc.counts[size_t(e)]);
                }
                const int total_r = bounds[n_exp];
                const int x_rows = cc.use_from ? 48 : total_r;
                auto x_in = values(size_t(x_rows) * ni_at, 0.65f);
                std::vector<int32_t> scatter_ids(static_cast<size_t>(total_r), 0);
                std::vector<int32_t> from_ids(static_cast<size_t>(total_r), 0);
                for (int r = 0; r < total_r; ++r) {
                    scatter_ids[size_t(r)] = (r * 29 + 7) % total_r;
                    from_ids[size_t(r)] = (r * 17 + 5) % x_rows;
                }
                const int ld = no_at + 12;   // non-tight output stride
                Buffer dx_at(x_in), qx_at(p::Mmq::q8_bytes(x_rows, ni_at)),
                    db_at(bounds.size() * 4), ds_at(scatter_ids.size() * 4), df_at(from_ids.size() * 4),
                    y_ref(size_t(total_r) * ld * 4), y_at(size_t(total_r) * ld * 4);
                db_at.put(bounds.data(), bounds.size() * 4);
                ds_at.put(scatter_ids.data(), scatter_ids.size() * 4);
                df_at.put(from_ids.data(), from_ids.size() * 4);
                p::Mmq::quantize(dx_at.as(), nullptr, qx_at.ptr, t, ni_at, ni_at, x_rows, stream);

                std::vector<float> init_y(size_t(total_r) * ld, -123.5f);
                y_ref.put(init_y.data(), init_y.size() * 4);
                y_at.put(init_y.data(), init_y.size() * 4);

                const int32_t* d_from = cc.use_from ? df_at.as<int32_t>() : nullptr;
                mmq.mul(dw_contig.ptr, t, no_at, ni_at, wb_aligned, n_exp, qx_at.ptr,
                        db_at.as<int32_t>(), ds_at.as<int32_t>(), x_rows, max_r, y_ref.as(), ld, stream, d_from);
                mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, n_exp, qx_at.ptr,
                           db_at.as<int32_t>(), ds_at.as<int32_t>(), x_rows, max_r, y_at.as(), ld, stream, d_from);
                ck(g::stream_synchronize(stream));

                auto got = y_at.read(init_y.size());
                auto ref = y_ref.read(init_y.size());
                if (std::memcmp(got.data(), ref.data(), init_y.size() * sizeof(float)) != 0) {
                    char lbl[96];
                    std::snprintf(lbl, sizeof lbl, "Mmq::mul_at bit-exact %s %s", ggml_type_name(gt), cc.name);
                    bad += compare(got, ref, lbl, 0.0f);
                }
            }

            // No-op early-return checks and invalid-argument checks (run once on Q8_0)
            if (t == 8) {
                Buffer db_min(8), d_x(p::Mmq::q8_bytes(4, ni_at)), d_y(4 * no_at * 4);
                int32_t b01[2] = {0, 4};
                db_min.put(b01, 8);
                mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, 0, d_x.ptr, db_min.as<int32_t>(), nullptr, 4, 4, d_y.as(), no_at, stream);
                mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, 1, d_x.ptr, db_min.as<int32_t>(), nullptr, 0, 4, d_y.as(), no_at, stream);
                mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, 1, d_x.ptr, db_min.as<int32_t>(), nullptr, 4, 0, d_y.as(), no_at, stream);

                auto expect_invalid = [&](const char* what, auto fn) {
                    bool threw = false;
                    try { fn(); } catch (const std::invalid_argument&) { threw = true; }
                    if (!threw) { std::printf("FAIL: Mmq::mul_at did not throw invalid_argument for %s\n", what); ++bad; }
                };
                expect_invalid("null at", [&] {
                    mmq.mul_at(w_base, nullptr, t, no_at, ni_at, 1, d_x.ptr, db_min.as<int32_t>(), nullptr, 4, 4, d_y.as(), no_at, stream);
                });
                expect_invalid("null bounds", [&] {
                    mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, 1, d_x.ptr, nullptr, nullptr, 4, 4, d_y.as(), no_at, stream);
                });
                p::metal_detail::allow_mm_rows(false);
                expect_invalid("!mm_rows", [&] {
                    mmq.mul_at(w_base, d_at.as<int64_t>(), t, no_at, ni_at, 1, d_x.ptr, db_min.as<int32_t>(), nullptr, 4, 4, d_y.as(), no_at, stream);
                });
                p::metal_detail::allow_mm_rows(true);
            }
        }
        std::printf("Mmq::mul_at bit-exact parity: 4 types x %zu cases + error/noop checks done\n", cases.size());
    }


    // Track 2 parity tests (M5 Ultra decode kernels):
    // (1) poly_mmvq_ids_group + _k1g + _k1g_gu_swiglu_q8 at count = 128 and 256 (when STRATA_METAL_DEDUP_256=1)
    // (2) IQ _k1s/_k1gs (ni = 512) vs _k1/_k1g (ni = 1024) parity vs CPU reference
    // (3) poly_mul_q8_0_fast1 / k4r4 / k4r8 (kind=0, kind=9) & _mma256_32 (no=4096)
    {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(false);

        const bool dedup256_on = p::metal_detail::metal_dedup_max_count() >= 256;

        // (1) MmvqIdsGroup count = 128 and 256 (when STRATA_METAL_DEDUP_256=1)
        if (dedup256_on) {
            const int gni = 512, gno = 128, n_exp = 16;
            auto gwf = values(size_t(n_exp) * (2 * gno) * gni, 0.45f);
            auto gx = values(size_t(256) * gni, 0.7f);
            std::vector<float> gimp(gni, 1.0f);
            Buffer dgx(gx), gqx(k::native_q8_1_bytes(gni, 256));
            k::native_quantize_q8_1(dgx.as(), gqx.ptr, gni, 256, stream);
            ck(g::stream_synchronize(stream));

            std::vector<int> gtypes = {12, 18};
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(13)) gtypes.push_back(13);
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(14)) gtypes.push_back(14);
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(8))  gtypes.push_back(8);

            for (int gtype : gtypes) {
                auto gt = ggml_type(gtype);
                ggml_quantize_init(gt);
                const size_t half_b = k::native_mmvq_weight_bytes(gtype, gni, gno);
                const size_t exp_b = 2 * half_b;
                std::vector<uint8_t> packed(exp_b * n_exp);
                ggml_quantize_chunk(gt, gwf.data(), packed.data(), 0, n_exp * (2 * gno), gni, gimp.data());
                Buffer dgw(packed.size());
                dgw.put(packed.data(), packed.size());
                std::vector<const void*> tab(256);
                for (int e = 0; e < 256; ++e) tab[size_t(e)] = static_cast<uint8_t*>(dgw.ptr) + size_t(e % n_exp) * exp_b;
                Buffer dtab(tab.size() * sizeof(void*));
                dtab.put(tab.data(), tab.size() * sizeof(void*));

                for (int cnt : {128, 256}) {
                    for (int pat = 0; pat < 3; ++pat) {
                        std::vector<int32_t> ids(static_cast<size_t>(cnt));
                        if (pat == 0) {
                            for (int i = 0; i < cnt; ++i) {
                                if ((i % 19) == 3) ids[size_t(i)] = -1;
                                else if ((i % 7) == 0) ids[size_t(i)] = 0;
                                else if (i == cnt - 1) ids[size_t(i)] = 15;
                                else ids[size_t(i)] = (i * 5 + 1) % 14 + 1;
                            }
                        } else if (pat == 1) {
                            for (int i = 0; i < cnt; ++i) ids[size_t(i)] = (i * 37 + 11) % cnt;
                        } else {
                            std::fill(ids.begin(), ids.end(), -1);
                        }
                        Buffer dids(size_t(cnt) * 4), dgrp(k::kMmvqIdsGroupBytes);
                        dids.put(ids.data(), size_t(cnt) * 4);
                        k::native_mmvq_ids_group(dids.as<int32_t>(), cnt, dgrp.ptr, stream);

                        Buffer y_ung(size_t(cnt) * gno * 4), y_grp(size_t(cnt) * gno * 4);
                        for (int every : {1, 8}) {
                            if (pat != 0 && every == 8) continue;
                            ck(g::memset_async(y_ung.ptr, 0x5A, size_t(cnt) * gno * 4, stream));
                            ck(g::memset_async(y_grp.ptr, 0x5A, size_t(cnt) * gno * 4, stream));
                            k::MmvqIds au{dtab.as<const void*>(), dids.as<int32_t>(), 0, gqx.ptr,
                                          k::native_q8_1_bytes(gni), every, y_ung.as(), size_t(gno)};
                            k::MmvqIds ag = au;
                            ag.y = y_grp.as();
                            ag.group_buf = dgrp.ptr;
                            ag.group_ready = true;
                            k::native_mmvq_ids(gtype, au, cnt, gni, gno, stream);
                            k::native_mmvq_ids(gtype, ag, cnt, gni, gno, stream);
                            ck(g::stream_synchronize(stream));
                            char lbl[128];
                            std::snprintf(lbl, sizeof(lbl), "group%d pat=%d %s every=%d", cnt, pat, ggml_type_name(gt), every);
                            bad += compare(y_grp.read(size_t(cnt) * gno), y_ung.read(size_t(cnt) * gno), lbl, 1e-4f);
                        }

                        if (pat < 2) {
                            const size_t q8_b = k::native_q8_1_bytes(gno, cnt);
                            Buffer q_ung(q8_b), q_grp(q8_b);
                            ck(g::memset_async(q_ung.ptr, 0x5A, q8_b, stream));
                            ck(g::memset_async(q_grp.ptr, 0x5A, q8_b, stream));
                            p::MmvqIdsGuSwiglu gu_u{dtab.as<const void*>(), dids.as<int32_t>(), 0, half_b,
                                                    gqx.ptr, k::native_q8_1_bytes(gni), 8, q_ung.ptr};
                            p::MmvqIdsGuSwiglu gu_g = gu_u;
                            gu_g.q8_out = q_grp.ptr;
                            gu_g.group_buf = dgrp.ptr;
                            gu_g.group_ready = true;
                            const bool oku = p::native_mmvq_ids_gu_swiglu_q8(gtype, gu_u, cnt, gni, gno, stream);
                            const bool okg = p::native_mmvq_ids_gu_swiglu_q8(gtype, gu_g, cnt, gni, gno, stream);
                            ck(g::stream_synchronize(stream));
                            if (!oku || !okg) {
                                std::printf("FAIL: gu_swiglu_q8 count=%d pat=%d %s returned false\n", cnt, pat, ggml_type_name(gt));
                                ++bad;
                            } else {
                                auto vu = q_ung.read<uint8_t>(q8_b), vg = q_grp.read<uint8_t>(q8_b);
                                int mism = 0;
                                const size_t row_b = k::native_q8_1_bytes(gno, 1);
                                const size_t nb_r = size_t(gno / 32);
                                for (int r = 0; r < cnt; ++r) {
                                    const size_t base = size_t(r) * row_b;
                                    if (ids[size_t(r)] < 0) {
                                        for (size_t i = 0; i < row_b; ++i) if (vg[base + i] != 0x5A || vu[base + i] != 0) ++mism;
                                    } else {
                                        for (size_t b = 0; b < nb_r; ++b) {
                                            const uint8_t* gb = vg.data() + base + b * 36;
                                            const uint8_t* ub = vu.data() + base + b * 36;
                                            _Float16 gd, ud;
                                            std::memcpy(&gd, gb, 2); std::memcpy(&ud, ub, 2);
                                            if (std::abs(float(gd) - float(ud)) > 1e-4f + 2e-3f * std::abs(float(ud))) ++mism;
                                            for (int j = 0; j < 32; ++j) {
                                                const float fg = float(gd) * float(int8_t(gb[4 + j]));
                                                const float fu = float(ud) * float(int8_t(ub[4 + j]));
                                                if (std::abs(fg - fu) > std::max(2e-3f, 2.0f * std::abs(float(ud)))) ++mism;
                                            }
                                        }
                                    }
                                }
                                if (mism) {
                                    std::printf("FAIL: group%d gu_swiglu_q8 pat=%d %s: %d mismatches\n", cnt, pat, ggml_type_name(gt), mism);
                                    bad += mism;
                                }
                            }
                        }
                    }
                }
            }
        }

        // (2) IQ small-ni (_k1s/_k1gs, ni=512) and large-ni (_k1/_k1g, ni=1024) parity vs CPU reference
        {
            std::vector<int> iq_types = {17, 18, 22};
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(21)) iq_types.push_back(21);
            if (p::native_mmvq_ids_gu_swiglu_q8_supported(16)) iq_types.push_back(16);
            const int cnt = 16, n_exp = 4;
            std::vector<int32_t> ids = {0, 1, 0, -1, 2, 0, 3, 1, 0, 2, -1, 3, 0, 1, 2, 0};
            Buffer dids(size_t(cnt) * 4), dgrp(k::kMmvqIdsGroupBytes);
            dids.put(ids.data(), size_t(cnt) * 4);
            k::native_mmvq_ids_group(dids.as<int32_t>(), cnt, dgrp.ptr, stream);

            for (int iq_ni : {512, 1024}) {
                auto ix = values(size_t(cnt) * iq_ni, 0.7f);
                Buffer dix(ix), iqx(k::native_q8_1_bytes(iq_ni, cnt));
                k::native_quantize_q8_1(dix.as(), iqx.ptr, iq_ni, cnt, stream);
                ck(g::stream_synchronize(stream));
                auto iqb = iqx.read<uint8_t>(k::native_q8_1_bytes(iq_ni, cnt));
                std::vector<float> ixq(ix.size());
                for (size_t i = 0; i < ix.size(); ++i) {
                    _Float16 d; std::memcpy(&d, iqb.data() + (i / 32) * 36, 2);
                    ixq[i] = float(d) * reinterpret_cast<int8_t*>(iqb.data())[(i / 32) * 36 + 4 + i % 32];
                }
                std::vector<float> imp(iq_ni, 1.0f);
                const int iq_no = 517;
                auto iwf = values(size_t(n_exp) * iq_no * iq_ni, 0.45f);
                for (int t : iq_types) {
                    auto gt = ggml_type(t);
                    ggml_quantize_init(gt);
                    const size_t eb = k::native_mmvq_weight_bytes(t, iq_ni, iq_no);
                    std::vector<uint8_t> packed(eb * n_exp);
                    ggml_quantize_chunk(gt, iwf.data(), packed.data(), 0, n_exp * iq_no, iq_ni, imp.data());
                    std::vector<float> dwf(iwf.size());
                    ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                    Buffer dw(packed.size()); dw.put(packed.data(), packed.size());
                    std::vector<const void*> tab(n_exp);
                    for (int e = 0; e < n_exp; ++e) tab[size_t(e)] = static_cast<uint8_t*>(dw.ptr) + size_t(e) * eb;
                    Buffer dtab(tab.size() * sizeof(void*)); dtab.put(tab.data(), tab.size() * sizeof(void*));
                    float poison_f = 0.0f;
                    const uint32_t poison_u = 0x5A5A5A5Au;
                    std::memcpy(&poison_f, &poison_u, 4);
                    std::vector<float> ref(size_t(cnt) * iq_no, poison_f);
                    for (int r = 0; r < cnt; ++r) {
                        if (ids[size_t(r)] < 0) continue;
                        for (int o = 0; o < iq_no; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < iq_ni; ++i)
                                acc += double(dwf[(size_t(ids[size_t(r)]) * iq_no + o) * iq_ni + i]) * ixq[size_t(r) * iq_ni + i];
                            ref[size_t(r) * iq_no + o] = float(acc);
                        }
                    }
                    Buffer dy(size_t(cnt) * iq_no * 4);
                    for (bool grp : {false, true}) {
                        ck(g::memset_async(dy.ptr, 0x5A, size_t(cnt) * iq_no * 4, stream));
                        k::MmvqIds a{dtab.as<const void*>(), dids.as<int32_t>(), 0, iqx.ptr,
                                     k::native_q8_1_bytes(iq_ni), 1, dy.as(), size_t(iq_no)};
                        if (grp) { a.group_buf = dgrp.ptr; a.group_ready = true; }
                        k::native_mmvq_ids(t, a, cnt, iq_ni, iq_no, stream);
                        ck(g::stream_synchronize(stream));
                        char lbl[96];
                        std::snprintf(lbl, sizeof(lbl), "iq ni=%d %s %s", iq_ni, grp ? "k1g" : "k1", ggml_type_name(gt));
                        bad += compare(dy.read(size_t(cnt) * iq_no), ref, lbl, 1e-3f);
                    }
                }
            }
        }

        // (3) Q8_0 fast1 / k4r4 / k4r8 (kind=0, kind=9) at ni=2048, no<=2048 & _mma256_32 at no=4096
        {
            const int kni = 2048, kno_max = 2500;
            ggml_quantize_init(GGML_TYPE_Q8_0);
            auto kx = values(size_t(16) * kni, 0.65f);
            Buffer dkx(kx), kq(k::native_q8_1_bytes(kni, 16));
            k::native_quantize_q8_1(dkx.as(), kq.ptr, kni, 16, stream);
            ck(g::stream_synchronize(stream));
            auto kqb = kq.read<uint8_t>(k::native_q8_1_bytes(kni, 16));
            std::vector<float> kxq(kx.size());
            for (size_t i = 0; i < kx.size(); ++i) {
                _Float16 d; std::memcpy(&d, kqb.data() + (i / 32) * 36, 2);
                kxq[i] = float(d) * reinterpret_cast<int8_t*>(kqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto kwf = values(size_t(kno_max) * kni, 0.35f);
            std::vector<float> kimp(kni, 1.0f);
            const size_t kwb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, kni, kno_max);
            const size_t krb = kwb / size_t(kno_max);
            std::vector<uint8_t> kpacked(kwb);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, kwf.data(), kpacked.data(), 0, kno_max, kni, kimp.data());
            std::vector<float> kdwf(kwf.size());
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(kpacked.data(), kdwf.data(), kdwf.size());
            Buffer dkw(kwb); dkw.put(kpacked.data(), kwb);

            for (int kno : {512, 1024, 1537, 2048}) {
                for (int rows : {1, 2, 3, 4, 5, 8}) {
                    std::vector<float> init(size_t(rows) * kno, NAN);
                    Buffer dy(init.size() * 4); dy.put(init.data(), init.size() * 4);
                    k::native_mmvq(GGML_TYPE_Q8_0, dkw.ptr, kq.ptr, dy.as(), kni, kno, rows, stream);
                    ck(g::stream_synchronize(stream));
                    std::vector<float> ref(size_t(rows) * kno);
                    for (int r = 0; r < rows; ++r)
                        for (int o = 0; o < kno; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < kni; ++i) acc += double(kdwf[size_t(o) * kni + i]) * kxq[size_t(r) * kni + i];
                            ref[size_t(r) * kno + o] = float(acc);
                        }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "q8_0 fast1/k4r4/k4r8 kind=0 %dx%d r=%d", kno, kni, rows);
                    bad += compare(dy.read(ref.size()), ref, lbl, 1e-3f);
                }
            }
            for (int rows : {1, 2, 4, 5, 8}) {
                const int n0 = 768, n1 = 1280;
                Buffer dy0(size_t(rows) * n0 * 4), dy1(size_t(rows) * n1 * 4);
                Buffer ry0(size_t(rows) * n0 * 4), ry1(size_t(rows) * n1 * 4);
                k::NativeMmvqMany m{};
                m.count = 2;
                m.w[0] = dkw.ptr;
                m.w[1] = static_cast<uint8_t*>(dkw.ptr) + size_t(n0) * krb;
                m.x_q8_1[0] = kq.ptr;
                m.x_q8_1[1] = static_cast<uint8_t*>(kq.ptr) + k::native_q8_1_bytes(kni, 8);
                m.y[0] = dy0.as(); m.y[1] = dy1.as();
                m.n_out[0] = n0; m.n_out[1] = n1;
                k::native_mmvq(GGML_TYPE_Q8_0, m.w[0], m.x_q8_1[0], ry0.as(), kni, n0, rows, stream);
                k::native_mmvq(GGML_TYPE_Q8_0, m.w[1], m.x_q8_1[1], ry1.as(), kni, n1, rows, stream);
                if (rows == 1) k::native_mmvq_many(GGML_TYPE_Q8_0, m, kni, stream);
                else k::native_mmvq_many_rows(GGML_TYPE_Q8_0, m, kni, rows, stream);
                ck(g::stream_synchronize(stream));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q8_0 fast1/k4r kind=9 {768,1280} r=%d m0", rows);
                bad += compare(dy0.read(size_t(rows) * n0), ry0.read(size_t(rows) * n0), lbl, 1e-4f);
                std::snprintf(lbl, sizeof(lbl), "q8_0 fast1/k4r kind=9 {768,1280} r=%d m1", rows);
                bad += compare(dy1.read(size_t(rows) * n1), ry1.read(size_t(rows) * n1), lbl, 1e-4f);
            }

            // _mma256_32 (no=4096, ni=512, rows=2,4,5,8) for Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS
            const int mni = 512, mno = 4096;
            auto mx = values(size_t(8) * mni, 0.65f);
            Buffer dmx(mx), mq(k::native_q8_1_bytes(mni, 8));
            k::native_quantize_q8_1(dmx.as(), mq.ptr, mni, 8, stream);
            ck(g::stream_synchronize(stream));
            auto mqb = mq.read<uint8_t>(k::native_q8_1_bytes(mni, 8));
            std::vector<float> mxq(mx.size());
            for (size_t i = 0; i < mx.size(); ++i) {
                _Float16 d; std::memcpy(&d, mqb.data() + (i / 32) * 36, 2);
                mxq[i] = float(d) * reinterpret_cast<int8_t*>(mqb.data())[(i / 32) * 36 + 4 + i % 32];
            }
            auto mwf = values(size_t(mno) * mni, 0.35f);
            std::vector<float> mimp(mni, 1.0f);
            for (int t : {12, 13, 14, 8, 23}) {
                auto gt = ggml_type(t);
                ggml_quantize_init(gt);
                const size_t wb = k::native_mmvq_weight_bytes(t, mni, mno);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, mwf.data(), packed.data(), 0, mno, mni, mimp.data());
                std::vector<float> dwf(mwf.size());
                ggml_get_type_traits(gt)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(wb);
                dw.put(packed.data(), wb);
                for (int rows : {2, 4, 5, 8}) {
                    Buffer dy(size_t(rows) * mno * 4);
                    k::native_mmvq(t, dw.ptr, mq.ptr, dy.as(), mni, mno, rows, stream);
                    ck(g::stream_synchronize(stream));
                    std::vector<float> ref(size_t(rows) * mno);
                    for (int r = 0; r < rows; ++r)
                        for (int o = 0; o < mno; ++o) {
                            double acc = 0.0;
                            for (int i = 0; i < mni; ++i) acc += double(dwf[size_t(o) * mni + i]) * mxq[size_t(r) * mni + i];
                            ref[size_t(r) * mno + o] = float(acc);
                        }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "mma256_32 %s 4096x512 r=%d", ggml_type_name(gt), rows);
                    bad += compare(dy.read(ref.size()), ref, lbl, 1e-3f);
                }
            }
        }
    }

    // Fast indexed GEMV (mmvq_rows_indexed via qrun / mulr_run) parity vs dense native_mmvq reference:
    // covers Q6_K, Q8_0, Q4_K, Q5_K, generic mulr2 (IQ4_XS, Q4_0), and non-mulr2 (Q2_0), across rows=1,2,4,8,
    // non-contiguous/reversed/duplicate row_ids, unaligned tails (103, 1537, 2051, 4099, 8195), small/medium/large
    // n_out & n_in to exercise _fast1, _fast2, _fast, _fast4, _fast4_a10, _k4, _k4r4/_k4r8, _fast_r2/r4/r8/r8_4,
    // _mma256/_mma256_32/_mma256_16, poly_mul/poly_mulr/poly_mulr2 fallbacks, and Metal graph capture.
    {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(false);

        auto make_row_ids = [](int n_out, int n_vocab) {
            std::vector<int32_t> ids(static_cast<size_t>(n_out));
            for (int o = 0; o < n_out; ++o) {
                if (o == 0) ids[size_t(o)] = n_vocab - 1;
                else if (o == 1) ids[size_t(o)] = 0;
                else if (o == 2) ids[size_t(o)] = n_vocab - 1;
                else if ((o % 17) == 5) ids[size_t(o)] = ids[size_t(o - 1)];
                else ids[size_t(o)] = n_vocab - 1 - int((int64_t(o) * 131 + 7) % n_vocab);
            }
            return ids;
        };

        auto run_indexed_suite = [&](int n_in, int n_vocab, const std::vector<int>& types,
                                     const std::vector<int>& no_list, const std::vector<int>& row_list,
                                     bool test_unopt, const char* tag) {
            auto ix = values(size_t(8) * n_in, 0.65f);
            Buffer dix(ix), iqx(k::native_q8_1_bytes(n_in, 8));
            k::native_quantize_q8_1(dix.as(), iqx.ptr, n_in, 8, stream);
            ck(g::stream_synchronize(stream));
            auto iwf = values(size_t(n_vocab) * n_in, 0.35f);
            std::vector<float> iimp(size_t(n_in), 1.0f);

            for (int type : types) {
                auto gt = ggml_type(type);
                ggml_quantize_init(gt);
                const size_t wb = k::native_mmvq_weight_bytes(type, n_in, n_vocab);
                std::vector<uint8_t> packed(wb);
                ggml_quantize_chunk(gt, iwf.data(), packed.data(), 0, n_vocab, n_in, iimp.data());
                Buffer dw(wb);
                dw.put(packed.data(), wb);

                for (int rows : row_list) {
                    Buffer dy_dense(size_t(rows) * n_vocab * 4);
                    g::metal::set_optimize(true);
                    k::native_mmvq(type, dw.ptr, iqx.ptr, dy_dense.as(), n_in, n_vocab, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto dense = dy_dense.read(size_t(rows) * n_vocab);

                    for (int n_out : no_list) {
                        auto row_ids = make_row_ids(n_out, n_vocab);
                        Buffer dids(size_t(n_out) * 4);
                        dids.put(row_ids.data(), size_t(n_out) * 4);

                        std::vector<float> ref(size_t(rows) * n_out);
                        for (int r = 0; r < rows; ++r)
                            for (int o = 0; o < n_out; ++o)
                                ref[size_t(r) * n_out + o] = dense[size_t(r) * n_vocab + row_ids[size_t(o)]];

                        std::vector<float> nan_init(size_t(rows) * n_out, NAN);
                        Buffer dy_idx(nan_init.size() * 4);

                        dy_idx.put(nan_init.data(), nan_init.size() * 4);
                        p::mmvq_rows_indexed(type, dw.ptr, dids.as<int32_t>(), iqx.ptr, dy_idx.as(),
                                             n_in, n_out, rows, stream);
                        ck(g::stream_synchronize(stream));
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "mmvq_rows_indexed %s %s %dx%d r=%d",
                                      tag, ggml_type_name(gt), n_out, n_in, rows);
                        bad += compare(dy_idx.read(ref.size()), ref, lbl, 1e-3f);

                        if (test_unopt && (n_out == 103 || n_out == 2051) && (rows == 1 || rows == 4)) {
                            g::metal::set_optimize(false);
                            dy_idx.put(nan_init.data(), nan_init.size() * 4);
                            p::mmvq_rows_indexed(type, dw.ptr, dids.as<int32_t>(), iqx.ptr, dy_idx.as(),
                                                 n_in, n_out, rows, stream);
                            ck(g::stream_synchronize(stream));
                            g::metal::set_optimize(true);
                            std::snprintf(lbl, sizeof(lbl), "mmvq_rows_indexed %s unopt %s %dx%d r=%d",
                                          tag, ggml_type_name(gt), n_out, n_in, rows);
                            bad += compare(dy_idx.read(ref.size()), ref, lbl, 1e-3f);
                        }
                    }
                }
            }
        };

        // Main sweep: Q6_K, Q8_0, Q4_K, Q5_K, IQ4_XS, Q4_0 across small/medium/unaligned n_out and rows=1,2,4,8
        run_indexed_suite(512, 4200, {14, 8, 12, 13, 23, 2}, {103, 1024, 1537, 2048, 2051, 4099},
                          {1, 2, 4, 8}, true, "main");
        // Large n_in=2048 sweep: exercises q8_0 _k4/_k4r4/_k4r8/_fast1/_fast2/_mma256_16 and q6_K _fast1
        run_indexed_suite(2048, 2200, {8, 14}, {103, 1024, 2048, 2051}, {1, 2, 4, 8}, false, "ni2048");
        // Large n_out=8195 sweep: exercises >=8192 thresholds (_fast4/_fast4_a10/_mma256/NR=4) & non-mulr2 Q2_0
        run_indexed_suite(256, 8256, {14, 8, 12, 13, 23, 42}, {8195}, {1, 2, 4, 8}, false, "no8195");
        // Non-256-multiple n_in=288 for Q8_0: bypasses _mma256 to exercise _fast_r2/r4/r8/r8_4 at n_out>=2048
        run_indexed_suite(288, 2100, {8}, {2051}, {1, 2, 4, 8}, false, "ni288");

        // Graph-capture RAW/WAR hazard verification for mmvq_rows_indexed (rows=1 via qrun, rows=4 via mulr_run)
        {
            const int gni = 512, gvoc = 256, gno = 103;
            auto gt = GGML_TYPE_Q6_K;
            ggml_quantize_init(gt);
            auto gwf = values(size_t(gvoc) * gni, 0.4f);
            std::vector<float> gimp(size_t(gni), 1.0f);
            const size_t gwb = k::native_mmvq_weight_bytes(gt, gni, gvoc);
            std::vector<uint8_t> gpacked(gwb);
            ggml_quantize_chunk(gt, gwf.data(), gpacked.data(), 0, gvoc, gni, gimp.data());
            Buffer dgw(gwb);
            dgw.put(gpacked.data(), gwb);
            auto row_ids = make_row_ids(gno, gvoc);
            Buffer dids(size_t(gno) * 4);
            dids.put(row_ids.data(), size_t(gno) * 4);

            for (int rows : {1, 4}) {
                auto gx = values(size_t(rows) * gni, 0.7f);
                Buffer dgx(gx), gqx(k::native_q8_1_bytes(gni, rows));
                Buffer dy_dense(size_t(rows) * gvoc * 4);
                k::native_quantize_q8_1(dgx.as(), gqx.ptr, gni, rows, stream);
                k::native_mmvq(gt, dgw.ptr, gqx.ptr, dy_dense.as(), gni, gvoc, rows, stream);
                ck(g::stream_synchronize(stream));
                auto dense = dy_dense.read(size_t(rows) * gvoc);
                std::vector<float> ref(size_t(rows) * gno);
                for (int r = 0; r < rows; ++r)
                    for (int o = 0; o < gno; ++o)
                        ref[size_t(r) * gno + o] = dense[size_t(r) * gvoc + row_ids[size_t(o)]];

                Buffer dy(size_t(rows) * gno * 4), out_chk(size_t(rows) * gno * 4);
                std::vector<float> zeros(size_t(rows) * gno, 0.0f);
                dy.put(zeros.data(), zeros.size() * 4);
                out_chk.put(zeros.data(), zeros.size() * 4);
                ck(g::begin_capture(stream));
                k::native_quantize_q8_1(dgx.as(), gqx.ptr, gni, rows, stream);
                p::mmvq_rows_indexed(gt, dgw.ptr, dids.as<int32_t>(), gqx.ptr, dy.as(), gni, gno, rows, stream);
                p::axpy(dy.as(), 1.0f, out_chk.as(), int64_t(rows) * gno, false, stream);
                g::Graph gr = nullptr;
                ck(g::end_capture(stream, &gr));
                g::GraphExec ex = nullptr;
                ck(g::graph_instantiate(&ex, gr));
                g::graph_destroy(gr);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "mmvq_rows_indexed graph q6_K r=%d", rows);
                bad += compare(out_chk.read(ref.size()), ref, lbl, 1e-3f);
            }
        }
    }

    {   // likeliest_remap_ids(): a curated row's index back to its token; an index out of range gives 0
        const std::vector<int32_t> vocab={7,3,250,11};
        const std::vector<p::Likeliest> in={{2,.5f},{0,.25f},{3,1.f},{9,.1f}};
        Buffer dv(vocab.size()*4),dl(in.size()*sizeof(p::Likeliest));
        dv.put(vocab.data(),vocab.size()*4);dl.put(in.data(),in.size()*sizeof(p::Likeliest));
        p::likeliest_remap_ids(dl.as<p::Likeliest>(),int(in.size()),dv.as<int32_t>(),int(vocab.size()),stream);
        ck(g::stream_synchronize(stream));
        auto got=dl.read<p::Likeliest>(in.size());
        const int want[4]={250,7,11,0};
        for(size_t r=0;r<in.size();++r)
            if(got[r].token!=want[r] || got[r].prob!=in[r].prob){std::printf("likeliest_remap_ids row %zu: %d\n",r,got[r].token);++bad;}
    }

    // Indexed poly_mm_idx (from != nullptr) parity across TM=16 (rows<=16), TM=32 (rows=24), and TM=64 (rows=40)
    // on representative quantized weight formats (q4_K, q8_0, iq2_xs, iq3_xxs).
    {
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(true);
        const int ini = 256, ino = 70, n_exp = 2, n_tok = 64;
        if (p::metal_detail::mm_rows(ini)) {
            auto ix = values(size_t(n_tok) * ini, 0.7f);
            auto iwf = values(size_t(n_exp) * ino * ini, 0.5f);
            std::vector<float> iimp(ini, 1.0f);
            Buffer dix(ix), iqx(p::Mmq::q8_bytes(n_tok, ini));
            p::Mmq::quantize(dix.as(), nullptr, iqx.ptr, 8, ini, ini, n_tok, stream);
            ck(g::stream_synchronize(stream));
            auto ix_in = mmq_rows(iqx, ix, ini, n_tok);
            for (int type : {12, 8, 17, 18, 21}) {   // q4_K, q8_0, iq2_xs, iq3_xxs, iq3_s
                auto ty = ggml_type(type);
                ggml_quantize_init(ty);
                const size_t wb = k::native_mmvq_weight_bytes(type, ini, ino);
                std::vector<uint8_t> packed(wb * n_exp);
                ggml_quantize_chunk(ty, iwf.data(), packed.data(), 0, n_exp * ino, ini, iimp.data());
                std::vector<float> dwf(iwf.size());
                ggml_get_type_traits(ty)->to_float(packed.data(), dwf.data(), dwf.size());
                Buffer dw(packed.size());
                dw.put(packed.data(), packed.size());
                for (int max_r : {1, 7, 16, 24, 40}) {
                    const int r_e0 = max_r;
                    const int r_e1 = std::max(1, max_r - 3);
                    const int total_routed = r_e0 + r_e1;
                    std::vector<int32_t> bounds = {0, r_e0, total_routed};
                    std::vector<int32_t> from(static_cast<size_t>(total_routed));
                    std::vector<int32_t> ids(static_cast<size_t>(total_routed));
                    for (int r = 0; r < total_routed; ++r) {
                        from[size_t(r)] = (r * 13 + 5) % n_tok;
                        ids[size_t(r)] = (total_routed - 1 - r);
                    }
                    Buffer db(bounds.size() * 4), df(from.size() * 4), di(ids.size() * 4);
                    Buffer dy(size_t(total_routed) * ino * 4);
                    db.put(bounds.data(), bounds.size() * 4);
                    df.put(from.data(), from.size() * 4);
                    di.put(ids.data(), ids.size() * 4);
                    ck(g::memset_async(dy.ptr, 0, size_t(total_routed) * ino * 4, stream));
                    p::Mmq mmq;
                    mmq.mul(dw.ptr, type, ino, ini, wb, n_exp, iqx.ptr, db.as<int32_t>(), di.as<int32_t>(),
                            n_tok, max_r, dy.as(), ino, stream, df.as<int32_t>());
                    ck(g::stream_synchronize(stream));
                    std::vector<float> ref(size_t(total_routed) * ino, 0.0f);
                    for (int r = 0; r < total_routed; ++r) {
                        const int e = r < r_e0 ? 0 : 1;
                        const int src = from[size_t(r)];
                        const int dst = ids[size_t(r)];
                        for (int o = 0; o < ino; ++o) {
                            double sum = 0.0;
                            for (int i = 0; i < ini; ++i) {
                                const float wv = float(_Float16(dwf[(size_t(e) * ino + o) * ini + i]));
                                sum += double(wv) * double(ix_in[size_t(src) * ini + i]);
                            }
                            ref[size_t(dst) * ino + o] = float(sum);
                        }
                    }
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "poly_mm_idx %s max_r=%d", ggml_type_name(ty), max_r);
                    bad += compare(dy.read(ref.size()), ref, lbl, 1e-4f);
                }
            }
        }
    }

    // Layer-local bounded dense FP16 DqCache (STRATA_METAL_DQ_CACHE=1): HIT skips poly_dq, pause/resume/begin_layer
    // WAR reuse across layers, and invalid env fail-fast.
    if (p::metal_detail::mm_rows(256)) {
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

        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(true);

        // Fail-fast on invalid env values
        setenv("STRATA_METAL_DQ_CACHE", "maybe", 1);
        bool threw = false;
        try { p::dq_cache_validate_env(); } catch (const std::exception&) { threw = true; }
        if (!threw) { std::printf("FAIL: invalid STRATA_METAL_DQ_CACHE did not throw\n"); ++bad; }
        setenv("STRATA_METAL_DQ_CACHE", "1", 1);
        setenv("STRATA_METAL_DQ_CACHE_MIB", "-4", 1);
        threw = false;
        try { p::dq_cache_validate_env(); } catch (const std::exception&) { threw = true; }
        if (!threw) { std::printf("FAIL: invalid STRATA_METAL_DQ_CACHE_MIB did not throw\n"); ++bad; }
        setenv("STRATA_METAL_DQ_CACHE_MIB", "16", 1);
        setenv("STRATA_METAL_DQ_CACHE_I8", "maybe", 1);
        threw = false;
        try { p::dq_cache_validate_env(); } catch (const std::exception&) { threw = true; }
        if (!threw) { std::printf("FAIL: invalid STRATA_METAL_DQ_CACHE_I8 did not throw\n"); ++bad; }
        unsetenv("STRATA_METAL_DQ_CACHE_I8");

        setenv("STRATA_METAL_DQ_CACHE", "1", 1);
        setenv("STRATA_METAL_DQ_CACHE_MIB", "16", 1);
        p::dq_cache_validate_env();

        const int cni = 256, cno = 512, crows = 128;
        auto cw1f = values(size_t(cno) * cni, 0.4f);
        auto cw2f = values(size_t(cno) * cni, 0.6f);
        auto cx1 = values(size_t(crows) * cni, 0.5f);
        auto cx2 = values(size_t(crows) * cni, 0.8f);
        std::vector<float> cimp(cni, 1.0f);
        const size_t cwb = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, cni, cno);
        std::vector<uint8_t> cp1(cwb), cp2(cwb);
        ggml_quantize_init(GGML_TYPE_Q8_0);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, cw1f.data(), cp1.data(), 0, cno, cni, cimp.data());
        ggml_quantize_chunk(GGML_TYPE_Q8_0, cw2f.data(), cp2.data(), 0, cno, cni, cimp.data());
        Buffer dw1(cwb), dw2(cwb), dx1(cx1), dx2(cx2);
        dw1.put(cp1.data(), cwb);
        dw2.put(cp2.data(), cwb);
        Buffer qx1(p::Mmq::q8_bytes(crows, cni)), qx2(p::Mmq::q8_bytes(crows, cni));
        p::Mmq::quantize(dx1.as(), nullptr, qx1.ptr, GGML_TYPE_Q8_0, cni, cni, crows, stream);
        p::Mmq::quantize(dx2.as(), nullptr, qx2.ptr, GGML_TYPE_Q8_0, cni, cni, crows, stream);

        p::Mmq mmq;
        Buffer ref1(size_t(crows) * cno * 4), ref2(size_t(crows) * cno * 4), ref3(size_t(crows) * cno * 4);
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows, ref1.as(), cno, stream);
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx2.ptr, nullptr, nullptr, crows, crows, ref2.as(), cno, stream);
        mmq.mul(dw2.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows, ref3.as(), cno, stream);
        ck(g::stream_synchronize(stream));

        // Verify --no-metal-optimize skips DqCache arena allocation completely
        g::metal::set_optimize(false);
        p::dq_cache_begin_layer(stream);
        auto st_noopt = p::metal_detail::dq_cache_stats();
        if (st_noopt.active || st_noopt.arena_bytes != 0) {
            std::printf("FAIL: dq_cache allocated under optimize=false active=%d arena_bytes=%zu\n",
                        int(st_noopt.active), st_noopt.arena_bytes);
            ++bad;
        }
        g::metal::set_optimize(true);

        p::metal_detail::dq_cache_reset_stats();
        p::dq_cache_begin_layer(stream);
        Buffer y1(size_t(crows) * cno * 4), y2(size_t(crows) * cno * 4), y_pause(size_t(crows) * cno * 4);
        Buffer y_resume(size_t(crows) * cno * 4), y_next_layer(size_t(crows) * cno * 4);
        Buffer y_other_stream(size_t(crows) * cno * 4);

        // Layer 0 pack 0 (MISS) + pack 1 (HIT)
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows, y1.as(), cno, stream);
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx2.ptr, nullptr, nullptr, crows, crows, y2.as(), cno, stream);
        auto st1 = p::metal_detail::dq_cache_stats();
        if (!st1.i8_enabled) {
            std::printf("FAIL: dq_cache INT8 format support defaults off\n");
            ++bad;
        }
        if (st1.misses != 1 || st1.hits != 1) {
            std::printf("FAIL: dq_cache expected misses=1 hits=1, got misses=%llu hits=%llu\n",
                        (unsigned long long) st1.misses, (unsigned long long) st1.hits);
            ++bad;
        }
        // Cross-stream isolation: a different stream must NOT hit/steal/pause/free the owner's active cache.
        {
            g::Stream stream2 = nullptr;
            ck(g::stream_create(&stream2));
            p::dq_cache_begin_layer(stream2);
            p::dq_cache_pause(stream2);
            p::dq_cache_free(stream2);
            mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows,
                    y_other_stream.as(), cno, stream2);
            ck(g::stream_synchronize(stream2));
            ck(g::stream_destroy(stream2));
            auto st_other = p::metal_detail::dq_cache_stats();
            if (st_other.misses != 1 || st_other.hits != 1 || !st_other.active || st_other.arena_bytes == 0) {
                std::printf("FAIL: dq_cache cross-stream isolation broken misses=%llu hits=%llu active=%d arena=%zu\n",
                            (unsigned long long) st_other.misses, (unsigned long long) st_other.hits,
                            int(st_other.active), st_other.arena_bytes);
                ++bad;
            }
        }
        // Pause (Phase B MoE): must not hit or miss
        p::dq_cache_pause(stream);
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows, y_pause.as(), cno, stream);
        auto st2 = p::metal_detail::dq_cache_stats();
        if (st2.misses != 1 || st2.hits != 1 || st2.active) {
            std::printf("FAIL: dq_cache pause mismatch misses=%llu hits=%llu active=%d\n",
                        (unsigned long long) st2.misses, (unsigned long long) st2.hits, int(st2.active));
            ++bad;
        }
        // Resume: must HIT existing entry
        p::dq_cache_resume(stream);
        mmq.mul(dw1.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx2.ptr, nullptr, nullptr, crows, crows, y_resume.as(), cno, stream);
        auto st3 = p::metal_detail::dq_cache_stats();
        if (st3.misses != 1 || st3.hits != 2) {
            std::printf("FAIL: dq_cache resume expected misses=1 hits=2, got misses=%llu hits=%llu\n",
                        (unsigned long long) st3.misses, (unsigned long long) st3.hits);
            ++bad;
        }
        // Layer 1 (cursor resets to 0 on same arena without stream sync -> WAR hazard on arena[0..])
        p::dq_cache_begin_layer(stream);
        mmq.mul(dw2.ptr, GGML_TYPE_Q8_0, cno, cni, 0, 1, qx1.ptr, nullptr, nullptr, crows, crows, y_next_layer.as(), cno, stream);
        auto st4 = p::metal_detail::dq_cache_stats();
        if (st4.misses != 2 || st4.hits != 2) {
            std::printf("FAIL: dq_cache layer1 expected misses=2 hits=2, got misses=%llu hits=%llu\n",
                        (unsigned long long) st4.misses, (unsigned long long) st4.hits);
            ++bad;
        }
        ck(g::stream_synchronize(stream));
        bad += compare(y1.read(size_t(crows) * cno), ref1.read(size_t(crows) * cno), "dq_cache layer0 miss", 1e-5f);
        bad += compare(y2.read(size_t(crows) * cno), ref2.read(size_t(crows) * cno), "dq_cache layer0 hit", 1e-5f);
        bad += compare(y_other_stream.read(size_t(crows) * cno), ref1.read(size_t(crows) * cno), "dq_cache other stream", 1e-5f);
        bad += compare(y_pause.read(size_t(crows) * cno), ref1.read(size_t(crows) * cno), "dq_cache paused", 1e-5f);
        bad += compare(y_resume.read(size_t(crows) * cno), ref2.read(size_t(crows) * cno), "dq_cache resumed hit", 1e-5f);
        bad += compare(y_next_layer.read(size_t(crows) * cno), ref3.read(size_t(crows) * cno), "dq_cache layer1 reuse", 1e-5f);

        p::dq_cache_end_read(stream);
        p::dq_cache_free(stream);
        auto st5 = p::metal_detail::dq_cache_stats();
        if (st5.active || st5.arena_bytes != 0) {
            std::printf("FAIL: dq_cache_free left active=%d arena_bytes=%zu\n", int(st5.active), st5.arena_bytes);
            ++bad;
        }
        setenv("STRATA_METAL_DQ_CACHE_I8", "0", 1);
        p::dq_cache_begin_layer(stream);
        if (p::metal_detail::dq_cache_stats().i8_enabled) {
            std::printf("FAIL: dq_cache ignored INT8 format opt-out\n");
            ++bad;
        }
        p::dq_cache_end_read(stream);
        p::dq_cache_free(stream);
        // Check power-of-two growth without forcing a full 64 MiB allocation on small Macs.
        const size_t mib = size_t(1) << 20;
        const size_t cap = p::metal_detail::dq_store_cap_bytes();
        const size_t retired = p::metal_detail::dq_store_retired_bytes();
        if (!cap || (cap & (cap - 1)) || cap < mib || cap > 64 * mib || retired >= cap ||
            p::metal_detail::dq_store_ensure(64 * mib + 1) != nullptr ||
            (cap < 8 * mib && (!p::metal_detail::dq_store_ensure(cap + 1) ||
                              p::metal_detail::dq_store_cap_bytes() != 2 * cap ||
                              p::metal_detail::dq_store_retired_bytes() != retired + cap))) {
            std::printf("FAIL: unexpected dq_store buckets cap=%zu retired=%zu\n", cap, retired);
            ++bad;
        }
        // Verify 8-12 GB Mac tier defaults LayerDqCache arena to 64 MiB (instead of 96/128 MiB)
        {
            unsetenv("STRATA_METAL_DQ_CACHE_MIB");
            auto fake_8gb = p::metal_detail::hw_topo();
            fake_8gb.host_ram_bytes = uint64_t(8) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&fake_8gb);
            p::dq_cache_begin_layer(stream);
            auto st_8gb = p::metal_detail::dq_cache_stats();
            if (!st_8gb.active || st_8gb.arena_bytes != (size_t(64) << 20)) {
                std::printf("FAIL: 8GB dq_cache default expected 64 MiB, got active=%d arena_bytes=%zu\n",
                            int(st_8gb.active), st_8gb.arena_bytes);
                ++bad;
            }
            p::dq_cache_end_read(stream);
            p::dq_cache_free(stream);
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
    }

    // Comprehensive IQ4_XS multi-row fast_r*, mma256, mma256_32, 1r4, edge-block, graph-capture,
    // and STRATA_METAL_IQ4XS_FAST=0 rollback parity verification.
    {
        struct ScopedIq4xsState {
            ~ScopedIq4xsState() {
                p::metal_detail::set_hw_topo_override_for_test(nullptr);
                p::metal_detail::set_m5_decode_for_test(-1);
                p::metal_detail::set_iq4xs_fast_for_test(-1);
                p::metal_detail::set_metal_autotune_override_for_test(-1);
                g::metal::set_optimize(true);
            }
        } iq4_guard;
        p::metal_detail::set_iq4xs_fast_for_test(-1);
        g::metal::set_optimize(true);
        p::metal_detail::allow_mm_rows(false);

        const int ni = 512, max_no = 8195, kPad = 64;
        const float kGuard = -98765.25f;
        ggml_quantize_init(GGML_TYPE_IQ4_XS);
        const size_t rb = k::native_mmvq_weight_bytes(GGML_TYPE_IQ4_XS, ni, 1);

        // Build 16 rows of Q8_1 input (0..7 for primary x, 8..15 for distinct-x kind=9).
        auto ix_f = values(size_t(16) * ni, 0.75f);
        Buffer dix(ix_f), iqx(k::native_q8_1_bytes(ni, 16));
        k::native_quantize_q8_1(dix.as(), iqx.ptr, ni, 16, stream);
        ck(g::stream_synchronize(stream));
        auto iqb = iqx.read<uint8_t>(k::native_q8_1_bytes(ni, 16));
        std::vector<float> ixq(ix_f.size());
        for (size_t i = 0; i < ix_f.size(); ++i) {
            _Float16 d; std::memcpy(&d, iqb.data() + (i / 32) * 36, 2);
            ixq[i] = float(d) * reinterpret_cast<int8_t*>(iqb.data())[(i / 32) * 36 + 4 + i % 32];
        }

        // Tile 256 quantized IQ4_XS rows to max_no and dequantize the actual packed rows so the reference matches
        // make_tiled_quant_weights's row permutation across all rows up to 8195.
        auto w_packed = make_tiled_quant_weights(GGML_TYPE_IQ4_XS, ni, max_no, 0.45f);
        std::vector<float> w_f32(size_t(max_no) * ni);
        ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(w_packed.data(), w_f32.data(), w_f32.size());
        Buffer dw(w_packed.size());
        dw.put(w_packed.data(), w_packed.size());

        std::vector<float> ref_base(size_t(16) * max_no);
        for (int r = 0; r < 16; ++r)
            for (int o = 0; o < max_no; ++o) {
                double acc = 0.0;
                for (int i = 0; i < ni; ++i)
                    acc += double(w_f32[size_t(o) * ni + i]) * ixq[size_t(r) * ni + i];
                ref_base[size_t(r) * max_no + o] = float(acc);
            }
        auto ref_slice = [&](int o_start, int no, int rows, int x_row_off) {
            std::vector<float> ref(size_t(rows) * no);
            for (int r = 0; r < rows; ++r)
                for (int o = 0; o < no; ++o)
                    ref[size_t(r) * no + o] = ref_base[size_t(x_row_off + r) * max_no + size_t(o_start + o)];
            return ref;
        };

        auto check_dense = [&](int no, int rows, const char* tag) {
            const size_t out_n = size_t(rows) * no;
            std::vector<float> init(out_n + kPad, NAN);
            for (int p = 0; p < kPad; ++p) init[out_n + p] = kGuard;
            Buffer dy(init.size() * 4);
            dy.put(init.data(), init.size() * 4);
            k::native_mmvq(GGML_TYPE_IQ4_XS, dw.ptr, iqx.ptr, dy.as(), ni, no, rows, stream);
            ck(g::stream_synchronize(stream));
            auto got_full = dy.read(init.size());
            int oob = 0;
            for (int p = 0; p < kPad; ++p) if (got_full[out_n + p] != kGuard) ++oob;
            if (oob) { std::printf("FAIL: %s no=%d r=%d wrote %d OOB guard floats\n", tag, no, rows, oob); bad += oob; }
            std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(out_n));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "%s no=%d r=%d", tag, no, rows);
            bad += compare(got, ref_slice(0, no, rows, 0), lbl, 1e-3f);
        };

        // (1) Apple10 20-core > 24 GiB (default ON: exercises _fast_r2/r3/r4, _fast_r8_4 at no=1025, _mma256_32 at no=2051, _mma256 at no=2563)
        {
            auto t20 = p::metal_detail::hw_topo();
            t20.is_apple10 = true;
            t20.gpu_cores = 20;
            t20.host_ram_bytes = uint64_t(64) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&t20);
            p::metal_detail::set_m5_decode_for_test(1);
            if (!p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default ON on Apple10 20c > 24 GiB\n");
                ++bad;
            }
            for (int no : {1025, 2051, 2563})
                for (int rows : {2, 3, 4, 5, 8})
                    check_dense(no, rows, "iq4_xs a10_20c");
        }
        // (1b) Apple10 <= 24 GiB: default OFF when env unset (strict hardware-tier gate)
        {
            auto t16 = p::metal_detail::hw_topo();
            t16.is_apple10 = true;
            t16.gpu_cores = 10;
            t16.host_ram_bytes = uint64_t(24) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&t16);
            p::metal_detail::set_m5_decode_for_test(1);
            p::metal_detail::set_iq4xs_fast_for_test(-1);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default OFF on Apple10 <= 24 GiB when env unset\n");
                ++bad;
            }
        }
        // (2) Apple10 64-core > 24 GiB (default ON: exercises _1r4 at no=513, _fast_r2/r3 + _mma256_32 at no=2051/4096, _mma256 at no=8195)
        {
            auto t64 = p::metal_detail::hw_topo();
            t64.is_apple10 = true;
            t64.gpu_cores = 64;
            t64.host_ram_bytes = uint64_t(64) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&t64);
            p::metal_detail::set_m5_decode_for_test(1);
            if (!p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default ON on Apple10 64c > 24 GiB\n");
                ++bad;
            }
            for (int no : {513, 2051, 4096, 8195})
                for (int rows : {2, 3, 4, 5, 8})
                    check_dense(no, rows, "iq4_xs a10_64c");

            // kind=9 odd-tail {4097, 4098} (total=8195) with both same-x (_mma256/_fast_r2) and distinct-x (_fast_r*)
            for (bool same_x : {true, false}) {
                for (int rows : {2, 3, 4, 5, 8}) {
                    const int n0 = 4097, n1 = 4098;
                    std::vector<float> i0(size_t(rows) * n0 + kPad, NAN), i1(size_t(rows) * n1 + kPad, NAN);
                    for (int p = 0; p < kPad; ++p) { i0[size_t(rows) * n0 + p] = kGuard; i1[size_t(rows) * n1 + p] = kGuard; }
                    Buffer dy0(i0.size() * 4), dy1(i1.size() * 4);
                    dy0.put(i0.data(), i0.size() * 4); dy1.put(i1.data(), i1.size() * 4);
                    k::NativeMmvqMany m{};
                    m.count = 2;
                    m.w[0] = dw.ptr;
                    m.w[1] = static_cast<uint8_t*>(dw.ptr) + size_t(n0) * rb;
                    m.x_q8_1[0] = iqx.ptr;
                    m.x_q8_1[1] = same_x ? iqx.ptr : (static_cast<uint8_t*>(iqx.ptr) + k::native_q8_1_bytes(ni, 8));
                    m.y[0] = dy0.as(); m.y[1] = dy1.as();
                    m.n_out[0] = n0; m.n_out[1] = n1;
                    k::native_mmvq_many_rows(GGML_TYPE_IQ4_XS, m, ni, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto g0 = dy0.read(i0.size()), g1 = dy1.read(i1.size());
                    for (int p = 0; p < kPad; ++p)
                        if (g0[size_t(rows) * n0 + p] != kGuard || g1[size_t(rows) * n1 + p] != kGuard) ++bad;
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "iq4_xs kind=9 %s {4097,4098} r=%d m0", same_x ? "same_x" : "diff_x", rows);
                    bad += compare(std::vector<float>(g0.begin(), g0.begin() + ptrdiff_t(size_t(rows) * n0)),
                                   ref_slice(0, n0, rows, 0), lbl, 1e-3f);
                    std::snprintf(lbl, sizeof(lbl), "iq4_xs kind=9 %s {4097,4098} r=%d m1", same_x ? "same_x" : "diff_x", rows);
                    bad += compare(std::vector<float>(g1.begin(), g1.begin() + ptrdiff_t(size_t(rows) * n1)),
                                   ref_slice(n0, n1, rows, same_x ? 0 : 8), lbl, 1e-3f);
                }
            }
        }
        // (3) Pre-M4 Apple9 8-core topo: default OFF (fallback parity) + explicit STRATA_METAL_IQ4XS_FAST=1 opt-in parity
        {
            auto t8 = p::metal_detail::hw_topo();
            t8.is_apple10 = false;
            t8.gpu_gen = 15;
            t8.gpu_cores = 8;
            p::metal_detail::set_hw_topo_override_for_test(&t8);
            p::metal_detail::set_m5_decode_for_test(0);
            p::metal_detail::set_iq4xs_fast_for_test(-1);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default OFF on Apple9 8c when env unset\n");
                ++bad;
            }
            g::metal::set_optimize(false);
            for (int rows : {2, 4, 8}) check_dense(129, rows, "iq4_xs unopt");
            g::metal::set_optimize(true);
            for (int rows : {2, 3, 4, 5, 8}) check_dense(2051, rows, "iq4_xs a9_8c default_off");

            p::metal_detail::set_iq4xs_fast_for_test(1);
            if (!p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected ON on Apple9 8c with STRATA_METAL_IQ4XS_FAST=1\n");
                ++bad;
            }
            for (int no : {257, 2051})
                for (int rows : {2, 3, 4, 5, 8})
                    check_dense(no, rows, "iq4_xs a9_8c opt_in=1");
            p::metal_detail::set_iq4xs_fast_for_test(-1);
        }
        // (3b) Apple9 M4 verified tier (gpu_gen=16, 8..16 GPU cores, <= 24 GiB): default ON with autotune=1,
        // OFF with autotune=0 or override=0; unmeasured Apple9 tiers remain default OFF.
        {
            auto tm4 = p::metal_detail::hw_topo();
            tm4.is_apple10 = false;
            tm4.gpu_gen = 16;
            tm4.host_ram_bytes = uint64_t(16) << 30;
            p::metal_detail::set_m5_decode_for_test(0);
            p::metal_detail::set_iq4xs_fast_for_test(-1);
            p::metal_detail::set_metal_autotune_override_for_test(1);

            for (int cores : {8, 10}) {
                tm4.gpu_cores = cores;
                p::metal_detail::set_hw_topo_override_for_test(&tm4);
                if (!p::metal_detail::metal_iq4xs_fast_enabled()) {
                    std::printf("FAIL: iq4_xs fast expected default ON on Apple9 M4 (gen=16, %dc, 16 GiB, autotune=1)\n",
                                cores);
                    ++bad;
                }
                char tag[48];
                std::snprintf(tag, sizeof(tag), "iq4_xs a9_m4_%dc default_on", cores);
                for (int no : {257, 2051})
                    for (int rows : {2, 3, 4, 5, 8})
                        check_dense(no, rows, tag);
            }

            p::metal_detail::set_metal_autotune_override_for_test(0);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected OFF on Apple9 M4 when autotune=0\n");
                ++bad;
            }
            p::metal_detail::set_metal_autotune_override_for_test(1);
            p::metal_detail::set_iq4xs_fast_for_test(0);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected OFF on Apple9 M4 with STRATA_METAL_IQ4XS_FAST=0\n");
                ++bad;
            }
            p::metal_detail::set_iq4xs_fast_for_test(-1);

            for (int cores : {8, 10}) {
                auto t_gen15 = tm4; t_gen15.gpu_gen = 15; t_gen15.gpu_cores = cores;
                p::metal_detail::set_hw_topo_override_for_test(&t_gen15);
                if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                    std::printf("FAIL: iq4_xs fast expected default OFF on unmeasured Apple9 gpu_gen=15 (%dc)\n", cores);
                    ++bad;
                }
            }
            auto t_7c = tm4; t_7c.gpu_cores = 7;
            p::metal_detail::set_hw_topo_override_for_test(&t_7c);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default OFF on unmeasured Apple9 gpu_cores=7\n");
                ++bad;
            }
            auto t_20c = tm4; t_20c.gpu_cores = 20;
            p::metal_detail::set_hw_topo_override_for_test(&t_20c);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default OFF on unmeasured Apple9 gpu_cores=20\n");
                ++bad;
            }
            auto t_32g = tm4; t_32g.host_ram_bytes = uint64_t(32) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&t_32g);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected default OFF on unmeasured Apple9 32 GiB\n");
                ++bad;
            }
            p::metal_detail::set_iq4xs_fast_for_test(1);
            if (!p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected ON on unmeasured Apple9 32 GiB with explicit override=1\n");
                ++bad;
            }
            p::metal_detail::set_iq4xs_fast_for_test(-1);
            p::metal_detail::set_metal_autotune_override_for_test(-1);
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
        // (4) Edge-case block_iq4_xs inputs: zero block, ls=0 (-32), ls=32 (0), ls=63 (+31), subnormal d, large d, extreme nibbles
        {
            p::metal_detail::set_iq4xs_fast_for_test(1);
            const int eni = 512, eno_fast = 67, eno_mma = 2051;
            const int nb = eni / 256;
            std::vector<uint8_t> edge_w(size_t(eno_mma) * size_t(nb) * 136, 0);
            auto put_blk = [&](int o, int ib, uint16_t d_bits, uint16_t sh, uint32_t sl, uint8_t qbyte) {
                uint8_t* b = edge_w.data() + (size_t(o) * size_t(nb) + size_t(ib)) * 136;
                std::memcpy(b + 0, &d_bits, 2);
                std::memcpy(b + 2, &sh, 2);
                std::memcpy(b + 4, &sl, 4);
                std::memset(b + 8, qbyte, 128);
            };
            auto f16_bits = [](float v) {
                _Float16 h = _Float16(v);
                uint16_t u = 0;
                std::memcpy(&u, &h, 2);
                return u;
            };
            for (int o = 0; o < eno_mma; ++o) {
                switch (o % 8) {
                case 0: // all zero block
                    put_blk(o, 0, 0x0000u, 0x0000u, 0x00000000u, 0x00u);
                    put_blk(o, 1, 0x0000u, 0x0000u, 0x00000000u, 0x00u);
                    break;
                case 1: // ls = 0 (min negative scale -32), nibbles 0x00 (-127, -127)
                    put_blk(o, 0, f16_bits(0.01f), 0x0000u, 0x00000000u, 0x00u);
                    put_blk(o, 1, f16_bits(-0.02f), 0x0000u, 0x00000000u, 0xFFu);
                    break;
                case 2: // ls = 63 (max positive scale +31), nibbles 0xFF (+113, +113)
                    put_blk(o, 0, f16_bits(0.015f), 0xFFFFu, 0xFFFFFFFFu, 0xFFu);
                    put_blk(o, 1, f16_bits(0.005f), 0xFFFFu, 0xFFFFFFFFu, 0xF0u);
                    break;
                case 3: // ls = 32 (exact zero scale ls-32==0)
                    put_blk(o, 0, f16_bits(4.0f), 0xAAAAu, 0x00000000u, 0x0Fu);
                    put_blk(o, 1, f16_bits(4.0f), 0xAAAAu, 0x00000000u, 0xF0u);
                    break;
                case 4: // subnormal d (smallest positive fp16 subnormal = 2^-24)
                    put_blk(o, 0, 0x0001u, 0xFFFFu, 0xFFFFFFFFu, 0x00u);
                    put_blk(o, 1, 0x8001u, 0x0000u, 0x00000000u, 0xFFu);
                    break;
                case 5: // large d with mixed per-subblock scales (alternating ls=0 and ls=63)
                    put_blk(o, 0, f16_bits(512.0f), 0xCCCCu, 0xF0F0F0F0u, 0xA5u);
                    put_blk(o, 1, f16_bits(-256.0f), 0x3333u, 0x0F0F0F0Fu, 0x5Au);
                    break;
                case 6: // negative d with asymmetric low/high nibbles (0xF0: lo=-127, hi=+113)
                    put_blk(o, 0, f16_bits(-0.05f), 0x5555u, 0x76543210u, 0xF0u);
                    put_blk(o, 1, f16_bits(0.05f), 0xAAAAu, 0xFEDCBA98u, 0x0Fu);
                    break;
                default: // varied scales across all 8 sub-blocks
                    put_blk(o, 0, f16_bits(0.03f), 0xE4B1u, 0x13579BDFu, 0x3Cu);
                    put_blk(o, 1, f16_bits(-0.03f), 0x1B4Eu, 0x2468ACE0u, 0xC3u);
                    break;
                }
            }
            std::vector<float> edge_f32(size_t(8) * eni);
            ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(edge_w.data(), edge_f32.data(), edge_f32.size());
            std::vector<float> edge_ref8(size_t(8) * 8);
            for (int r = 0; r < 8; ++r)
                for (int o = 0; o < 8; ++o) {
                    double acc = 0.0;
                    for (int i = 0; i < eni; ++i)
                        acc += double(edge_f32[size_t(o) * eni + i]) * ixq[size_t(r) * eni + i];
                    edge_ref8[size_t(r) * 8 + o] = float(acc);
                }
            Buffer dew(edge_w.size());
            dew.put(edge_w.data(), edge_w.size());
            for (int eno : {eno_fast, eno_mma}) {
                for (int rows : {2, 3, 4, 5, 8}) {
                    const size_t out_n = size_t(rows) * eno;
                    std::vector<float> init(out_n + kPad, NAN);
                    for (int p = 0; p < kPad; ++p) init[out_n + p] = kGuard;
                    Buffer dy(init.size() * 4);
                    dy.put(init.data(), init.size() * 4);
                    k::native_mmvq(GGML_TYPE_IQ4_XS, dew.ptr, iqx.ptr, dy.as(), eni, eno, rows, stream);
                    ck(g::stream_synchronize(stream));
                    auto got_full = dy.read(init.size());
                    int oob = 0;
                    for (int p = 0; p < kPad; ++p) if (got_full[out_n + p] != kGuard) ++oob;
                    if (oob) { std::printf("FAIL: iq4_xs edge no=%d r=%d wrote %d OOB guard floats\n", eno, rows, oob); bad += oob; }
                    std::vector<float> got(got_full.begin(), got_full.begin() + ptrdiff_t(out_n));
                    std::vector<float> ref(out_n);
                    for (int r = 0; r < rows; ++r)
                        for (int o = 0; o < eno; ++o)
                            ref[size_t(r) * eno + o] = edge_ref8[size_t(r) * 8 + (o % 8)];
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "iq4_xs edge no=%d r=%d", eno, rows);
                    bad += compare(got, ref, lbl, 1e-3f);
                }
            }
            p::metal_detail::set_iq4xs_fast_for_test(-1);
        }
        // (5) Metal graph capture & replay for IQ4_XS (fast_r2 at r=2, mma256 at r=4, indexed + kind=9)
        {
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
            p::metal_detail::set_m5_decode_for_test(-1);
            p::metal_detail::set_iq4xs_fast_for_test(1);
            const int gno = 2051;
            for (int rows : {2, 4}) {
                const size_t out_n = size_t(rows) * gno;
                Buffer gqx(k::native_q8_1_bytes(ni, rows));
                Buffer dy(out_n * 4), out_chk(out_n * 4);
                std::vector<float> zeros(out_n, 0.0f);
                dy.put(zeros.data(), out_n * 4);
                out_chk.put(zeros.data(), out_n * 4);
                ck(g::begin_capture(stream));
                k::native_quantize_q8_1(dix.as(), gqx.ptr, ni, rows, stream);
                k::native_mmvq(GGML_TYPE_IQ4_XS, dw.ptr, gqx.ptr, dy.as(), ni, gno, rows, stream);
                p::axpy(dy.as(), 1.0f, out_chk.as(), int64_t(out_n), false, stream);
                g::Graph gr = nullptr;
                ck(g::end_capture(stream, &gr));
                g::GraphExec ex = nullptr;
                ck(g::graph_instantiate(&ex, gr));
                g::graph_destroy(gr);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "iq4_xs graph dense no=%d r=%d", gno, rows);
                bad += compare(out_chk.read(out_n), ref_slice(0, gno, rows, 0), lbl, 1e-3f);
            }
            // Graph capture for kind=0 indexed and kind=9 fused projections
            {
                const int rows = 4, gno_i = 2051;
                std::vector<int32_t> rids(gno_i);
                for (int o = 0; o < gno_i; ++o) rids[size_t(o)] = (gno_i - 1 - o);
                Buffer drids(size_t(gno_i) * 4);
                drids.put(rids.data(), size_t(gno_i) * 4);
                const size_t out_n = size_t(rows) * gno_i;
                Buffer gqx(k::native_q8_1_bytes(ni, rows));
                Buffer dy(out_n * 4), out_chk(out_n * 4);
                std::vector<float> zeros(out_n, 0.0f);
                dy.put(zeros.data(), out_n * 4);
                out_chk.put(zeros.data(), out_n * 4);
                ck(g::begin_capture(stream));
                k::native_quantize_q8_1(dix.as(), gqx.ptr, ni, rows, stream);
                p::mmvq_rows_indexed(GGML_TYPE_IQ4_XS, dw.ptr, drids.as<int32_t>(), gqx.ptr, dy.as(), ni, gno_i, rows, stream);
                p::axpy(dy.as(), 1.0f, out_chk.as(), int64_t(out_n), false, stream);
                g::Graph gr = nullptr;
                ck(g::end_capture(stream, &gr));
                g::GraphExec ex = nullptr;
                ck(g::graph_instantiate(&ex, gr));
                g::graph_destroy(gr);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                std::vector<float> ref(out_n);
                for (int r = 0; r < rows; ++r)
                    for (int o = 0; o < gno_i; ++o)
                        ref[size_t(r) * gno_i + o] = ref_base[size_t(r) * max_no + size_t(rids[size_t(o)])];
                bad += compare(out_chk.read(out_n), ref, "iq4_xs graph indexed no=2051 r=4", 1e-3f);
            }
            {
                const int rows = 4, n0 = 1025, n1 = 1026;
                Buffer gqx(k::native_q8_1_bytes(ni, rows));
                Buffer dy0(size_t(rows) * n0 * 4), dy1(size_t(rows) * n1 * 4);
                Buffer c0(size_t(rows) * n0 * 4), c1(size_t(rows) * n1 * 4);
                std::vector<float> z0(size_t(rows) * n0, 0.0f), z1(size_t(rows) * n1, 0.0f);
                dy0.put(z0.data(), z0.size() * 4); c0.put(z0.data(), z0.size() * 4);
                dy1.put(z1.data(), z1.size() * 4); c1.put(z1.data(), z1.size() * 4);
                k::NativeMmvqMany m{};
                m.count = 2;
                m.w[0] = dw.ptr; m.w[1] = static_cast<uint8_t*>(dw.ptr) + size_t(n0) * rb;
                m.x_q8_1[0] = gqx.ptr; m.x_q8_1[1] = gqx.ptr;
                m.y[0] = dy0.as(); m.y[1] = dy1.as();
                m.n_out[0] = n0; m.n_out[1] = n1;
                ck(g::begin_capture(stream));
                k::native_quantize_q8_1(dix.as(), gqx.ptr, ni, rows, stream);
                k::native_mmvq_many_rows(GGML_TYPE_IQ4_XS, m, ni, rows, stream);
                p::axpy(dy0.as(), 1.0f, c0.as(), int64_t(z0.size()), false, stream);
                p::axpy(dy1.as(), 1.0f, c1.as(), int64_t(z1.size()), false, stream);
                g::Graph gr = nullptr;
                ck(g::end_capture(stream, &gr));
                g::GraphExec ex = nullptr;
                ck(g::graph_instantiate(&ex, gr));
                g::graph_destroy(gr);
                ck(g::graph_launch(ex, stream));
                ck(g::stream_synchronize(stream));
                ck(g::graph_exec_destroy(ex));
                bad += compare(c0.read(z0.size()), ref_slice(0, n0, rows, 0), "iq4_xs graph kind=9 {1025,1026} r=4 m0", 1e-3f);
                bad += compare(c1.read(z1.size()), ref_slice(n0, n1, rows, 0), "iq4_xs graph kind=9 {1025,1026} r=4 m1", 1e-3f);
            }
            p::metal_detail::set_iq4xs_fast_for_test(-1);
        }
        // (6) Rollback switch STRATA_METAL_IQ4XS_FAST=0 parity on Apple10 > 24 GiB (falls back cleanly to poly_mulr2_iq4_xs_1)
        {
            auto t20 = p::metal_detail::hw_topo();
            t20.is_apple10 = true;
            t20.gpu_cores = 20;
            t20.host_ram_bytes = uint64_t(64) << 30;
            p::metal_detail::set_hw_topo_override_for_test(&t20);
            p::metal_detail::set_m5_decode_for_test(1);
            p::metal_detail::set_iq4xs_fast_for_test(0);
            if (p::metal_detail::metal_iq4xs_fast_enabled()) {
                std::printf("FAIL: iq4_xs fast expected OFF on Apple10 with STRATA_METAL_IQ4XS_FAST=0\n");
                ++bad;
            }
            for (int no : {257, 2051})
                for (int rows : {2, 3, 4, 8})
                    check_dense(no, rows, "iq4_xs rollback=0");
            const int n0 = 1025, n1 = 1026, rows = 4;
            Buffer dy0(size_t(rows) * n0 * 4), dy1(size_t(rows) * n1 * 4);
            k::NativeMmvqMany m{};
            m.count = 2;
            m.w[0] = dw.ptr; m.w[1] = static_cast<uint8_t*>(dw.ptr) + size_t(n0) * rb;
            m.x_q8_1[0] = iqx.ptr; m.x_q8_1[1] = iqx.ptr;
            m.y[0] = dy0.as(); m.y[1] = dy1.as();
            m.n_out[0] = n0; m.n_out[1] = n1;
            k::native_mmvq_many_rows(GGML_TYPE_IQ4_XS, m, ni, rows, stream);
            ck(g::stream_synchronize(stream));
            bad += compare(dy0.read(size_t(rows) * n0), ref_slice(0, n0, rows, 0), "iq4_xs rollback=0 kind=9 m0", 1e-3f);
            bad += compare(dy1.read(size_t(rows) * n1), ref_slice(n0, n1, rows, 0), "iq4_xs rollback=0 kind=9 m1", 1e-3f);
            p::metal_detail::set_iq4xs_fast_for_test(-1);
        }
    }

    bad += test_fused_norm_and_dense_gu(stream);
    p::metal_detail::allow_mm_rows(true);
    ck(g::stream_synchronize(stream));ck(g::stream_destroy(stream));ggml_quantize_free();return bad?1:0;
}
