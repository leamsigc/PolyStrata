// metal/poly_tests/mpp_prefill_parity.cpp - Parity tests for Apple10 Metal 4 MPP COOP_K4 kernels:
//  1) COOP_K4 probe & explicit =0 rollback checks (skips COOP_K4-only subtests cleanly on Apple9/M4).
//  2) Direct-dequant COOP_K4 dense FP16 GEMM (poly_mm_k4_f16 via Mmq::mul): all 17 types, short-prompt
//     rows=57, odd outputs, contiguous + scattered ids + non-tight ld.
//  3) Zero-sync GPU-planned MoE (metal_moe_mpp_run & metal_moe_mpp_verify_run): all 17 quant types,
//     mixed gu_type != d_type, MS=1/2/4, wide TN=32/64 (Q4_K/Q5_K/Q6_K/Q8_0/Q5_1), skewed/empty experts,
//     finite & inf clamp, non-contiguous permuted d_slots_ with register_indirect, plus Metal Graph capture+replay.
//  4) 64-core GEMM tiling (STRATA_METAL_GEMM64): F16, F16_BF16, BF16 parity against default tiles.
#include "test_utils.hpp"
#include "mmq.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace q = strata::quant;

namespace {

constexpr int kNvfp4Type = 40;

struct QuantMatrix {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
    size_t row_bytes = 0;
};

QuantMatrix make_quant_matrix(int type, int rows, int ni, std::mt19937& rng, float scale = 0.6f) {
    QuantMatrix out;
    out.row_bytes = q::row_bytes(type, ni);
    if (type == kNvfp4Type) {
        const size_t nblk = static_cast<size_t>(rows) * static_cast<size_t>(ni / 64);
        out.raw.resize(nblk * 36ULL);
        for (size_t i = 0; i < out.raw.size(); ++i) {
            const size_t at = i % 36ULL;
            // Scale codes 0x10..0x1F (1/32..15/128, max |w| ~0.70) match the 0.35..0.6 weight scale of other types.
            out.raw[i] = static_cast<uint8_t>(at < 4ULL ? (0x10u + (rng() & 0x0Fu)) : (rng() & 0xFFu));
        }
        out.fp32.resize(static_cast<size_t>(rows) * static_cast<size_t>(ni));
        for (int r = 0; r < rows; ++r) {
            if (!q::dequant_row(q::Type::NVFP4, out.raw.data() + static_cast<size_t>(r) * out.row_bytes,
                                out.fp32.data() + static_cast<size_t>(r) * static_cast<size_t>(ni), ni)) {
                throw std::runtime_error("NVFP4 dequant_row failed");
            }
        }
        return out;
    }
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    std::vector<float> src(static_cast<size_t>(rows) * static_cast<size_t>(ni));
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& v : src) v = dist(rng);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    out.raw.resize(static_cast<size_t>(rows) * out.row_bytes);
    ggml_quantize_chunk(gt, src.data(), out.raw.data(), 0, rows, ni, imp.data());
    out.fp32.resize(src.size());
    ggml_get_type_traits(gt)->to_float(out.raw.data(), out.fp32.data(), out.fp32.size());
    return out;
}

const char* type_label(int type) {
    if (type == kNvfp4Type) return "nvfp4";
    return ggml_type_name(static_cast<ggml_type>(type));
}

std::vector<float> cpu_gemm_f16w(const std::vector<float>& w_f32, const std::vector<float>& x_f16,
                                 int rows, int no, int ni, const int32_t* row_ids = nullptr,
                                 const int32_t* out_ids = nullptr, int ld = 0) {
    const int stride = ld > 0 ? ld : no;
    std::vector<float> ref(static_cast<size_t>(rows) * static_cast<size_t>(stride), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int dst_r = out_ids ? out_ids[r] : r;
        for (int o = 0; o < no; ++o) {
            const int src_o = row_ids ? row_ids[o] : o;
            double acc = 0.0;
            for (int i = 0; i < ni; ++i) {
                const float wh = static_cast<float>(static_cast<_Float16>(
                    w_f32[static_cast<size_t>(src_o) * static_cast<size_t>(ni) + static_cast<size_t>(i)]));
                acc += static_cast<double>(wh) *
                       static_cast<double>(x_f16[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(i)]);
            }
            ref[static_cast<size_t>(dst_r) * static_cast<size_t>(stride) + static_cast<size_t>(o)] =
                static_cast<float>(acc);
        }
    }
    return ref;
}

int test_dense_f16(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};
    p::Mmq mmq;

    // 1) All 17 quant types on the exact 57-tok short-prompt shape (MS=4, odd tail row 57, odd no=63).
    for (int type : all_types) {
        const int ni = 256, no = 63, rows = 57;
        auto wm = make_quant_matrix(type, no, ni, rng);
        auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.5f);
        std::vector<float> x_h(x.size());
        for (size_t i = 0; i < x.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x[i]));
        Buffer dw(wm.raw.size()), dx(x), xq(p::Mmq::q8_bytes(rows, ni)),
            dy(static_cast<size_t>(rows) * static_cast<size_t>(no) * 4ULL);
        dw.put(wm.raw.data(), wm.raw.size());
        p::Mmq::quantize(dx.as(), nullptr, xq.ptr, type, ni, ni, rows, s);
        mmq.mul(dw.ptr, type, no, ni, 0, 1, xq.ptr, nullptr, nullptr, rows, rows, dy.as(), no, s);
        ck(g::stream_synchronize(s));
        auto ref = cpu_gemm_f16w(wm.fp32, x_h, rows, no, ni);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_f16 %s r=%d no=%d", type_label(type), rows, no);
        bad += compare(dy.read(ref.size()), ref, lbl, 2e-3f);
    }

    // 2) MS=1 (rows=4), MS=2 (rows=29), MS=4 (rows=57, 128) + scattered ids + non-tight ld + large no (2080).
    for (int type : {8, 12, 18}) {
        const int ni = 256;
        for (int no : {5, 1536, 2080}) {
            auto wm = make_quant_matrix(type, no, ni, rng);
            Buffer dw(wm.raw.size());
            dw.put(wm.raw.data(), wm.raw.size());
            for (int rows : {4, 29, 57, 128}) {
                const bool use_ids = (rows == 29 || rows == 57);
                const int ld = (use_ids || rows == 128) ? (no + 7) : no;
                auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.45f);
                std::vector<float> x_h(x.size());
                for (size_t i = 0; i < x.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x[i]));
                std::vector<int32_t> ids(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) ids[static_cast<size_t>(r)] = rows - 1 - r;
                Buffer dx(x), xq(p::Mmq::q8_bytes(rows, ni)),
                    dy(static_cast<size_t>(rows) * static_cast<size_t>(ld) * 4ULL),
                    dids(static_cast<size_t>(rows) * 4ULL);
                dids.put(ids.data(), static_cast<size_t>(rows) * 4ULL);
                ck(g::memset_async(dy.ptr, 0, static_cast<size_t>(rows) * static_cast<size_t>(ld) * 4ULL, s));
                p::Mmq::quantize(dx.as(), nullptr, xq.ptr, type, ni, ni, rows, s);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, xq.ptr, nullptr, use_ids ? dids.as<int32_t>() : nullptr,
                        rows, rows, dy.as(), ld, s);
                ck(g::stream_synchronize(s));
                auto ref = cpu_gemm_f16w(wm.fp32, x_h, rows, no, ni, nullptr, use_ids ? ids.data() : nullptr, ld);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_f16_cfg %s r=%d no=%d%s",
                              type_label(type), rows, no, use_ids ? " ids+ld" : "");
                bad += compare(dy.read(ref.size()), ref, lbl, 2e-3f);
            }
        }
    }

    // 3) OOB regression for poly_mm_k4_f16 tail slices (rows % 16 != 0, tightly allocated x_f16 = Mmq::q8_bytes(rows, 2048)).
    std::mt19937 oob_rng(204833u);
    for (int type : {8, 12}) {
        const int ni = 2048, no = 512;
        auto wm = make_quant_matrix(type, no, ni, oob_rng);
        Buffer dw(wm.raw.size());
        dw.put(wm.raw.data(), wm.raw.size());
        for (int rows : {17, 33}) {
            auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.4f);
            std::vector<float> x_h(x.size());
            for (size_t i = 0; i < x.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x[i]));
            Buffer dx(x), xq(p::Mmq::q8_bytes(rows, ni)),
                dy(static_cast<size_t>(rows) * static_cast<size_t>(no) * 4ULL);
            p::Mmq::quantize(dx.as(), nullptr, xq.ptr, type, ni, ni, rows, s);
            mmq.mul(dw.ptr, type, no, ni, 0, 1, xq.ptr, nullptr, nullptr, rows, rows, dy.as(), no, s);
            ck(g::stream_synchronize(s));
            auto ref = cpu_gemm_f16w(wm.fp32, x_h, rows, no, ni);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_f16_oob %s r=%d ni=%d no=%d",
                          type_label(type), rows, ni, no);
            bad += compare(dy.read(ref.size()), ref, lbl, 2e-3f);
        }
    }
    return bad;
}

bool g_diag = false;   // MPP_SWEEP diagnostics (run by hand)
int run_moe_case(g::Stream s, std::mt19937& rng, int gu_type, int d_type,
                 int n_expert, int n_used, int n_embd, int n_ff, int n,
                 float clamp_limit, bool skewed, bool use_verify, bool graph_replay, const char* tag) {
    const size_t gu_bytes = q::row_bytes(gu_type, n_embd) * static_cast<size_t>(n_ff);
    const size_t d_bytes = q::row_bytes(d_type, n_ff) * static_cast<size_t>(n_embd);
    const size_t up_off = gu_bytes;
    const size_t down_off = 2ULL * gu_bytes;
    const size_t expert_bytes = down_off + d_bytes;

    // Build separate per-expert slabs in non-contiguous permuted allocation order to verify table[e] + register_indirect.
    std::vector<std::unique_ptr<Buffer>> expert_bufs;
    expert_bufs.reserve(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> g_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> u_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> d_ref(static_cast<size_t>(n_expert));

    // Only synthesize distinct weights for active experts + a few extras to keep test runtime brisk for n_expert=256.
    std::vector<int32_t> ids(static_cast<size_t>(n) * static_cast<size_t>(n_used));
    std::vector<bool> used_e(static_cast<size_t>(n_expert), false);
    for (int t = 0; t < n; ++t) {
        for (int k_i = 0; k_i < n_used; ++k_i) {
            int e = 0;
            if (skewed) {
                // 90% concentrated on hot expert 3 (or 3 + k_i for distinct picks per token), leaving most experts empty.
                e = (t % 10 != 0) ? ((3 + k_i) % n_expert) : ((t * 17 + k_i * 31) % n_expert);
            } else {
                e = (t * 7 + k_i * 29 + (t / 13)) % n_expert;
            }
            ids[static_cast<size_t>(t) * static_cast<size_t>(n_used) + static_cast<size_t>(k_i)] = e;
            used_e[static_cast<size_t>(e)] = true;
        }
    }

    auto proto_g = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_u = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_d = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
    std::vector<uint8_t> proto_blob(expert_bytes);
    std::memcpy(proto_blob.data(), proto_g.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + up_off, proto_u.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + down_off, proto_d.raw.data(), d_bytes);

    std::vector<const void*> h_table(static_cast<size_t>(n_expert), nullptr);
    int distinct_made = 0;
    for (int e = 0; e < n_expert; ++e) {
        expert_bufs.push_back(std::make_unique<Buffer>(expert_bytes));
        if (used_e[static_cast<size_t>(e)] && distinct_made < 24) {
            auto gm = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto um = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto dm = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
            std::vector<uint8_t> blob(expert_bytes);
            std::memcpy(blob.data(), gm.raw.data(), gu_bytes);
            std::memcpy(blob.data() + up_off, um.raw.data(), gu_bytes);
            std::memcpy(blob.data() + down_off, dm.raw.data(), d_bytes);
            expert_bufs.back()->put(blob.data(), expert_bytes);
            g_ref[static_cast<size_t>(e)] = std::move(gm.fp32);
            u_ref[static_cast<size_t>(e)] = std::move(um.fp32);
            d_ref[static_cast<size_t>(e)] = std::move(dm.fp32);
            ++distinct_made;
        } else {
            expert_bufs.back()->put(proto_blob.data(), expert_bytes);
            g_ref[static_cast<size_t>(e)] = proto_g.fp32;
            u_ref[static_cast<size_t>(e)] = proto_u.fp32;
            d_ref[static_cast<size_t>(e)] = proto_d.fp32;
        }
    }
    // Permute table slots so expert index order != allocation order.
    for (int e = 0; e < n_expert; ++e) {
        const int phys = (e * 13 + 5) % n_expert;
        h_table[static_cast<size_t>(e)] = expert_bufs[static_cast<size_t>(phys)]->ptr;
    }
    // Remap reference vectors to match permuted physical buffers.
    std::vector<std::vector<float>> g_map(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> u_map(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> d_map(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        const int phys = (e * 13 + 5) % n_expert;
        g_map[static_cast<size_t>(e)] = g_ref[static_cast<size_t>(phys)];
        u_map[static_cast<size_t>(e)] = u_ref[static_cast<size_t>(phys)];
        d_map[static_cast<size_t>(e)] = d_ref[static_cast<size_t>(phys)];
    }

    Buffer d_table(static_cast<size_t>(n_expert) * sizeof(void*));
    d_table.put(h_table.data(), static_cast<size_t>(n_expert) * sizeof(void*));
    ck(g::metal::register_indirect(d_table.ptr, h_table.data(), h_table.size()));

    auto xn = values(static_cast<size_t>(n) * static_cast<size_t>(n_embd), 0.5f);
    Buffer d_xn(xn), d_ids(ids.size() * 4ULL),
        d_dx(static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) * 4ULL);
    d_ids.put(ids.data(), ids.size() * 4ULL);
    ck(g::memset_async(d_dx.ptr, 0xA5,
                       static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) * 4ULL, s));
    ck(g::stream_synchronize(s));

    auto launch = [&]() -> bool {
        if (use_verify) {
            return p::metal_moe_mpp_verify_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                                               n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                                               d_xn.as(), d_ids.as<int32_t>(), d_dx.as(), s);
        }
        return p::metal_moe_mpp_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                                    n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                                    d_xn.as(), d_ids.as<int32_t>(), d_dx.as(), s);
    };

    bool ok = false;
    if (graph_replay) {
        ck(g::begin_capture(s));
        ok = launch();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    } else {
        ok = launch();
        ck(g::stream_synchronize(s));
    }
    if (!ok) {
        std::printf("FAIL %s: metal_moe_mpp%s returned false\n", tag, use_verify ? "_verify_run" : "_run");
        return 1;
    }

    // Exact CPU reference matching FP16 activation + FP16 weight + FP16 post-SwiGLU hs + FP32 accumulation.
    const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
    std::vector<float> ref(static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd), 0.0f);
    std::vector<float> xh(static_cast<size_t>(n_embd));
    std::vector<float> hh(static_cast<size_t>(n_ff));
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            const float v = std::clamp(xn[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(i)],
                                       -65504.0f, 65504.0f);
            xh[static_cast<size_t>(i)] = static_cast<float>(static_cast<_Float16>(v));
        }
        for (int k_i = 0; k_i < n_used; ++k_i) {
            const int ent = t * n_used + k_i;
            const int e = ids[static_cast<size_t>(ent)];
            const auto& wg = g_map[static_cast<size_t>(e)];
            const auto& wu = u_map[static_cast<size_t>(e)];
            const auto& wd = d_map[static_cast<size_t>(e)];
            for (int f = 0; f < n_ff; ++f) {
                double ag = 0.0, au = 0.0;
                const size_t ro = static_cast<size_t>(f) * static_cast<size_t>(n_embd);
                for (int i = 0; i < n_embd; ++i) {
                    const float gh = static_cast<float>(static_cast<_Float16>(wg[ro + static_cast<size_t>(i)]));
                    const float uh = static_cast<float>(static_cast<_Float16>(wu[ro + static_cast<size_t>(i)]));
                    ag += static_cast<double>(gh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                    au += static_cast<double>(uh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                }
                float gf = static_cast<float>(ag);
                float uf = static_cast<float>(au);
                if (do_clamp) {
                    gf = std::min(gf, clamp_limit);
                    uf = std::clamp(uf, -clamp_limit, clamp_limit);
                }
                const float sv = std::clamp((gf / (1.0f + std::exp(-gf))) * uf, -65504.0f, 65504.0f);
                hh[static_cast<size_t>(f)] = static_cast<float>(static_cast<_Float16>(sv));
            }
            for (int o = 0; o < n_embd; ++o) {
                double ad = 0.0;
                const size_t ro = static_cast<size_t>(o) * static_cast<size_t>(n_ff);
                for (int f = 0; f < n_ff; ++f) {
                    const float dh = static_cast<float>(static_cast<_Float16>(wd[ro + static_cast<size_t>(f)]));
                    ad += static_cast<double>(dh) * static_cast<double>(hh[static_cast<size_t>(f)]);
                }
                ref[static_cast<size_t>(ent) * static_cast<size_t>(n_embd) + static_cast<size_t>(o)] =
                    static_cast<float>(ad);
            }
        }
    }
    auto got = d_dx.read(ref.size());
    if (g_diag) {   // MPP_SWEEP: the worst element against references with less fp16 rounding
        // exact: fp32 x / weights / hs (no fp16 anywhere); hs32: fp16 x and weights, fp32 hs
        size_t worst = 0; double wd = -1; int bad_n = 0; float top = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs(double(got[i]) - ref[i]);
            top = std::max(top, std::fabs(ref[i]));
            if (!std::isfinite(got[i]) || d > 5e-3 * (1 + std::fabs(ref[i]))) ++bad_n;
            if (!std::isfinite(got[i]) || d > wd) { wd = std::isfinite(got[i]) ? d : 1e30; worst = i; }
        }
        // the reference variants for every element (to count their own "mismatches" against exact)
        int ref_bad = 0, hs32_bad_gpu = 0; double ref_vs_exact_max = 0, gpu_vs_hs32_max = 0;
        double hs_absmax = 0, gu_absmax = 0, worst_exact = 0, worst_hs32 = 0, worst_hs_max = 0; int worst_e = -1;
        std::vector<double> hx(n_ff), h32(n_ff);
        for (int t = 0; t < n; ++t) for (int k_i = 0; k_i < n_used; ++k_i) {
            const int ent = t * n_used + k_i, e = ids[size_t(ent)];
            const auto& wg = g_map[size_t(e)]; const auto& wu = u_map[size_t(e)]; const auto& wd2 = d_map[size_t(e)];
            double ent_hs_max = 0;
            for (int f = 0; f < n_ff; ++f) {
                double ag = 0, au = 0, agh = 0, auh = 0;
                for (int i = 0; i < n_embd; ++i) {
                    const float xv = xn[size_t(t) * n_embd + i];
                    const float xhv = float(_Float16(std::clamp(xv, -65504.f, 65504.f)));
                    const size_t at = size_t(f) * n_embd + i;
                    ag += double(wg[at]) * xv; au += double(wu[at]) * xv;
                    agh += double(float(_Float16(wg[at]))) * xhv; auh += double(float(_Float16(wu[at]))) * xhv;
                }
                gu_absmax = std::max({gu_absmax, std::fabs(agh), std::fabs(auh)});
                float gf = float(ag), uf = float(au), gh = float(agh), uh = float(auh);
                if (do_clamp) { gf = std::min(gf, clamp_limit); uf = std::clamp(uf, -clamp_limit, clamp_limit);
                                gh = std::min(gh, clamp_limit); uh = std::clamp(uh, -clamp_limit, clamp_limit); }
                hx[f] = (gf / (1.0 + std::exp(-double(gf)))) * uf;
                h32[f] = (gh / (1.0 + std::exp(-double(gh)))) * uh;
                ent_hs_max = std::max(ent_hs_max, std::fabs(h32[f]));
            }
            hs_absmax = std::max(hs_absmax, ent_hs_max);
            for (int o = 0; o < n_embd; ++o) {
                double ax = 0, a32 = 0;
                for (int f = 0; f < n_ff; ++f) {
                    const size_t at = size_t(o) * n_ff + f;
                    ax += double(wd2[at]) * hx[f];
                    a32 += double(float(_Float16(wd2[at]))) * h32[f];
                }
                const size_t i = size_t(ent) * n_embd + o;
                const double r = ref[i];
                ref_vs_exact_max = std::max(ref_vs_exact_max, std::fabs(r - ax));
                if (std::fabs(r - ax) > 5e-3 * (1 + std::fabs(ax))) ++ref_bad;
                gpu_vs_hs32_max = std::max(gpu_vs_hs32_max, std::fabs(double(got[i]) - a32));
                if (std::fabs(double(got[i]) - a32) > 5e-3 * (1 + std::fabs(a32))) ++hs32_bad_gpu;
                if (i == worst) { worst_exact = ax; worst_hs32 = a32; worst_hs_max = ent_hs_max; worst_e = e; }
            }
        }
        const size_t went = worst / size_t(n_embd);
        std::printf("DIAG %s: gpu-vs-ref bad=%d max=%.4g (max|ref| %.4g) | worst ent=%zu tok=%zu expert=%d out=%zu "
                    "ref=%.6g gpu=%.6g exact=%.6g hs32ref=%.6g rel=%.3g ent|hs|max=%.4g | ref-vs-exact bad=%d max=%.4g | "
                    "gpu-vs-hs32ref bad=%d max=%.4g | |gate/up|max=%.4g |hs|max=%.4g\n",
                    tag, bad_n, wd, top, went, went / size_t(n_used), worst_e, worst % size_t(n_embd),
                    ref[worst], got[worst], worst_exact, worst_hs32, wd / std::max(1e-30, std::fabs(double(ref[worst]))),
                    worst_hs_max, ref_bad, ref_vs_exact_max, hs32_bad_gpu, gpu_vs_hs32_max, gu_absmax, hs_absmax);
        return bad_n ? 1 : 0;
    }
    return compare(got, ref, tag, 5e-3f);
}

int test_moe_mpp(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float inf = std::numeric_limits<float>::infinity();

    // 0) The process-wide scratch growing (first, while it is small): n=64, a capture that grows it (n=512, the old
    //    buffer kept while capturing), n=4096 (the retired buffers freed), then n=64 again on the grown buffer.  Their
    //    own generator, so the cases below keep their inputs.
    std::mt19937 grow_rng(1473);
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, 0);
    bad += run_moe_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 64, 64, 64, inf, true, false, false,
                        "poly_moe_mpp combine=0 scratch grow n=64");
    bad += run_moe_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 64, 64, 512, inf, true, false, true,
                        "poly_moe_mpp combine=0 scratch grow n=512 graph");
    bad += run_moe_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 64, 64, 4096, inf, true, false, false,
                        "poly_moe_mpp combine=0 scratch grow n=4096");
    bad += run_moe_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 64, 64, 64, inf, true, false, false,
                        "poly_moe_mpp combine=0 scratch after growth n=64");
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, -1);

    // 1) All 17 quant types (n=19 -> MS=1, n_expert=32, n_used=4, skewed + empty experts).
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};
    for (int type : all_types) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "poly_moe_mpp type=%s", type_label(type));
        bad += run_moe_case(s, rng, type, type, 32, 4, 256, 256, 19, inf, true, false, false, lbl);
    }

    // 2) Production Qwen4/35B-style geometry: n_expert=256, topk=8, mixed gu_type != d_type, MS=1/2/4,
    //    wide TN=32/64 (Q4_K/Q5_K/Q6_K/Q8_0/Q5_1 at n_embd=512, n_ff=256), finite clamp, and verify_run Graph replay.
    bad += run_moe_case(s, rng, 18 /*IQ3_XXS*/, 13 /*Q5_K*/, 256, 8, 256, 256, 57, inf, true, false, false,
                        "poly_moe_mpp IQ3_XXS+Q5_K n=57 skewed");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 14 /*Q6_K*/, 64, 8, 512, 256, 128, 1.5f, true, false, false,
                        "poly_moe_mpp Q4_K+Q6_K n=128 MS=2 wide TN clamp=1.5");
    bad += run_moe_case(s, rng, 13 /*Q5_K*/, 8 /*Q8_0*/, 32, 8, 512, 256, 128, inf, true, false, false,
                        "poly_moe_mpp Q5_K+Q8_0 n=128 MS=4 wide TN");
    bad += run_moe_case(s, rng, 21 /*IQ3_S*/, 23 /*IQ4_XS*/, 256, 8, 256, 256, 300, inf, false, false, false,
                        "poly_moe_mpp IQ3_S+IQ4_XS n=300 multi-block");
    // n_ff must stay a multiple of the down type's block (32 for Q8_0): 272 made ggml_quantize_chunk read past
    // the row and SIGSEGV. 288 = 9 blocks keeps the odd (non-power-of-two, not a multiple of 64) tail tile.
    bad += run_moe_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 4, 256, 288, 24, 2.0f, true, false, false,
                        "poly_moe_mpp Q8_0 odd n_ff=288 clamp=2.0");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 12 /*Q4_K*/, 64, 8, 256, 256, 8, inf, true, true, true,
                        "poly_moe_mpp_verify_run Q4_K n=8 graph");

    // 3) The threadgroup-staged prefill tiles (poly_moe_{gu,down}_tg, 64-row plan tiles; the gu6/down6 kernels with
    //    STRATA_METAL_MOE_MPP_TG=0): ~16 rows an expert, hot experts of several 64-row tiles with a 16-row-padded
    //    tail, n_ff=288 (K and outputs not a multiple of 64), mixed types, graph replay, and a multi-chunk call.
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 12 /*Q4_K*/, 256, 8, 256, 256, 512, inf, false, false, false,
                        "poly_moe_mpp tg Q4_K n=512 spread");
    bad += run_moe_case(s, rng, 8 /*Q8_0*/, 14 /*Q6_K*/, 256, 8, 256, 256, 512, 1.5f, true, false, false,
                        "poly_moe_mpp tg Q8_0+Q6_K n=512 skewed clamp=1.5");
    bad += run_moe_case(s, rng, 21 /*IQ3_S*/, kNvfp4Type, 256, 8, 256, 256, 1024, inf, true, false, false,
                        "poly_moe_mpp tg IQ3_S+NVFP4 n=1024 skewed");
    bad += run_moe_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 256, 288, 200, 2.0f, true, false, false,
                        "poly_moe_mpp tg Q8_0 n_ff=288 clamp=2.0");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 14 /*Q6_K*/, 64, 8, 512, 256, 300, inf, true, false, false,
                        "poly_moe_mpp tg Q4_K+Q6_K n_embd=512");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 13 /*Q5_K*/, 64, 8, 256, 256, 200, inf, false, false, true,
                        "poly_moe_mpp tg Q4_K+Q5_K n=200 graph");
    bad += run_moe_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 64, 64, 8200, inf, true, false, false,
                        "poly_moe_mpp tg Q8_0 n=8200 multi-chunk");
    return bad;
}

int run_moe_combine_case(g::Stream s, std::mt19937& rng, int gu_type, int d_type,
                         int n_expert, int n_used, int n_embd, int n_ff, int n,
                         float clamp_limit, bool skewed, bool graph_replay, bool inject_pruned,
                         bool check_cpu_ref, const char* tag) {
    const size_t gu_bytes = q::row_bytes(gu_type, n_embd) * static_cast<size_t>(n_ff);
    const size_t d_bytes = q::row_bytes(d_type, n_ff) * static_cast<size_t>(n_embd);
    const size_t up_off = gu_bytes;
    const size_t down_off = 2ULL * gu_bytes;
    const size_t expert_bytes = down_off + d_bytes;

    std::vector<int32_t> ids(static_cast<size_t>(n) * static_cast<size_t>(n_used));
    std::vector<float> wts(static_cast<size_t>(n) * static_cast<size_t>(n_used));
    std::vector<bool> used_e(static_cast<size_t>(n_expert), false);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    for (int t = 0; t < n; ++t) {
        for (int k_i = 0; k_i < n_used; ++k_i) {
            const size_t ent = static_cast<size_t>(t) * static_cast<size_t>(n_used) + static_cast<size_t>(k_i);
            int e = skewed
                ? ((t % 10 != 0) ? ((3 + k_i) % n_expert) : ((t * 17 + k_i * 31) % n_expert))
                : ((t * 7 + k_i * 29 + (t / 13)) % n_expert);
            ids[ent] = e;
            wts[ent] = wdist(rng);
            used_e[static_cast<size_t>(e)] = true;
        }
        if (inject_pruned && (t % 7 == 0)) {
            const size_t ent = static_cast<size_t>(t) * static_cast<size_t>(n_used) + static_cast<size_t>(n_used - 1);
            ids[ent] = -1;
            wts[ent] = 0.0f;
        }
    }

    auto proto_g = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_u = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_d = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
    std::vector<uint8_t> proto_blob(expert_bytes);
    std::memcpy(proto_blob.data(), proto_g.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + up_off, proto_u.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + down_off, proto_d.raw.data(), d_bytes);

    std::vector<std::unique_ptr<Buffer>> expert_bufs;
    expert_bufs.reserve(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> g_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> u_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> d_ref(static_cast<size_t>(n_expert));
    int distinct_made = 0;
    for (int e = 0; e < n_expert; ++e) {
        expert_bufs.push_back(std::make_unique<Buffer>(expert_bytes));
        if (used_e[static_cast<size_t>(e)] && distinct_made < 16) {
            auto gm = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto um = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto dm = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
            std::vector<uint8_t> blob(expert_bytes);
            std::memcpy(blob.data(), gm.raw.data(), gu_bytes);
            std::memcpy(blob.data() + up_off, um.raw.data(), gu_bytes);
            std::memcpy(blob.data() + down_off, dm.raw.data(), d_bytes);
            expert_bufs.back()->put(blob.data(), expert_bytes);
            if (check_cpu_ref) {
                g_ref[static_cast<size_t>(e)] = std::move(gm.fp32);
                u_ref[static_cast<size_t>(e)] = std::move(um.fp32);
                d_ref[static_cast<size_t>(e)] = std::move(dm.fp32);
            }
            ++distinct_made;
        } else {
            expert_bufs.back()->put(proto_blob.data(), expert_bytes);
            if (check_cpu_ref) {
                g_ref[static_cast<size_t>(e)] = proto_g.fp32;
                u_ref[static_cast<size_t>(e)] = proto_u.fp32;
                d_ref[static_cast<size_t>(e)] = proto_d.fp32;
            }
        }
    }

    std::vector<const void*> h_table(static_cast<size_t>(n_expert), nullptr);
    std::vector<std::vector<float>> g_map, u_map, d_map;
    if (check_cpu_ref) {
        g_map.resize(static_cast<size_t>(n_expert));
        u_map.resize(static_cast<size_t>(n_expert));
        d_map.resize(static_cast<size_t>(n_expert));
    }
    for (int e = 0; e < n_expert; ++e) {
        const int phys = (e * 13 + 5) % n_expert;
        h_table[static_cast<size_t>(e)] = expert_bufs[static_cast<size_t>(phys)]->ptr;
        if (check_cpu_ref) {
            g_map[static_cast<size_t>(e)] = g_ref[static_cast<size_t>(phys)];
            u_map[static_cast<size_t>(e)] = u_ref[static_cast<size_t>(phys)];
            d_map[static_cast<size_t>(e)] = d_ref[static_cast<size_t>(phys)];
        }
    }

    Buffer d_table(static_cast<size_t>(n_expert) * sizeof(void*));
    d_table.put(h_table.data(), static_cast<size_t>(n_expert) * sizeof(void*));
    ck(g::metal::register_indirect(d_table.ptr, h_table.data(), h_table.size()));

    auto xn = values(static_cast<size_t>(n) * static_cast<size_t>(n_embd), 0.5f);
    // Pre-populate fo with non-zero shared-expert values to verify poly_moe_combine ADDS (+=) instead of overwriting.
    auto fo_init = values(static_cast<size_t>(n) * static_cast<size_t>(n_embd), 0.75f);
    const size_t dx_bytes = static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) * sizeof(float);

    Buffer d_xn(xn), d_ids(ids.size() * 4ULL), d_wts(wts);
    Buffer d_dx_ref(dx_bytes), d_fo_ref(fo_init), d_fo_comb(fo_init);
    d_ids.put(ids.data(), ids.size() * 4ULL);
    ck(g::memset_async(d_dx_ref.ptr, 0, dx_bytes, s));
    ck(g::stream_synchronize(s));

    // 1) Reference: scattered dx_ + moe_sum into pre-populated fo_ref.
    bool ref_combined = false;
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, 0);
    if (!p::metal_moe_mpp_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                              n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                              d_xn.as(), d_ids.as<int32_t>(), d_dx_ref.as(), s,
                              d_wts.as(), d_fo_ref.as(), &ref_combined)) {
        std::printf("FAIL %s: scattered reference metal_moe_mpp_run returned false\n", tag);
        return 1;
    }
    if (ref_combined) {
        std::printf("FAIL %s: expected combined=false when STRATA_METAL_MOE_MPP_COMBINE=0\n", tag);
        return 1;
    }
    p::moe_sum(d_dx_ref.as(), d_wts.as(), d_fo_ref.as(), n_embd, n_used, n, s);
    ck(g::stream_synchronize(s));

    // 2) Candidate: coalesced YE + poly_moe_combine directly into pre-populated fo_comb.
    //    Pass dx=nullptr when TG=1 to prove dx_ is untouched in combine mode; provide fallback dx if TG=0.
    const char* tg_env = std::getenv("STRATA_METAL_MOE_MPP_TG");
    const bool tg_on = !(tg_env && std::string(tg_env) == "0");
    Buffer d_dx_fallback(tg_on ? 256ULL : dx_bytes);
    if (!tg_on) ck(g::memset_async(d_dx_fallback.ptr, 0, dx_bytes, s));
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, 1);

    bool ok = false, got_combined = false;
    auto launch = [&]() -> bool {
        return p::metal_moe_mpp_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                                    n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                                    d_xn.as(), d_ids.as<int32_t>(), tg_on ? nullptr : d_dx_fallback.as(), s,
                                    d_wts.as(), d_fo_comb.as(), &got_combined);
    };
    if (graph_replay) {
        ck(g::begin_capture(s));
        ok = launch();
        if (ok && !got_combined) p::moe_sum(d_dx_fallback.as(), d_wts.as(), d_fo_comb.as(), n_embd, n_used, n, s);
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    } else {
        ok = launch();
        if (ok && !got_combined) p::moe_sum(d_dx_fallback.as(), d_wts.as(), d_fo_comb.as(), n_embd, n_used, n, s);
        ck(g::stream_synchronize(s));
    }
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, -1);

    if (!ok) {
        std::printf("FAIL %s: combine metal_moe_mpp_run returned false\n", tag);
        return 1;
    }
    if (tg_on && !got_combined) {
        std::printf("FAIL %s: expected combined=true when TG=1 and COMBINE=1\n", tag);
        return 1;
    }

    int bad = 0;
    auto got = d_fo_comb.read(fo_init.size());
    auto ref_gpu = d_fo_ref.read(fo_init.size());
    bad += compare(got, ref_gpu, tag, 1e-4f);

    if (check_cpu_ref) {
        const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
        std::vector<float> ref_cpu = fo_init;
        std::vector<float> xh(static_cast<size_t>(n_embd));
        std::vector<float> hh(static_cast<size_t>(n_ff));
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < n_embd; ++i) {
                const float v = std::clamp(xn[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(i)],
                                           -65504.0f, 65504.0f);
                xh[static_cast<size_t>(i)] = static_cast<float>(static_cast<_Float16>(v));
            }
            for (int k_i = 0; k_i < n_used; ++k_i) {
                const size_t ent = static_cast<size_t>(t) * static_cast<size_t>(n_used) + static_cast<size_t>(k_i);
                const int e = ids[ent];
                const float wv = wts[ent];
                if (e < 0 || e >= n_expert || wv == 0.0f) continue;
                const auto& wg = g_map[static_cast<size_t>(e)];
                const auto& wu = u_map[static_cast<size_t>(e)];
                const auto& wd = d_map[static_cast<size_t>(e)];
                for (int f = 0; f < n_ff; ++f) {
                    double ag = 0.0, au = 0.0;
                    const size_t ro = static_cast<size_t>(f) * static_cast<size_t>(n_embd);
                    for (int i = 0; i < n_embd; ++i) {
                        const float gh = static_cast<float>(static_cast<_Float16>(wg[ro + static_cast<size_t>(i)]));
                        const float uh = static_cast<float>(static_cast<_Float16>(wu[ro + static_cast<size_t>(i)]));
                        ag += static_cast<double>(gh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                        au += static_cast<double>(uh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                    }
                    float gf = static_cast<float>(ag), uf = static_cast<float>(au);
                    if (do_clamp) {
                        gf = std::min(gf, clamp_limit);
                        uf = std::clamp(uf, -clamp_limit, clamp_limit);
                    }
                    const float sv = std::clamp((gf / (1.0f + std::exp(-gf))) * uf, -65504.0f, 65504.0f);
                    hh[static_cast<size_t>(f)] = static_cast<float>(static_cast<_Float16>(sv));
                }
                for (int o = 0; o < n_embd; ++o) {
                    double ad = 0.0;
                    const size_t ro = static_cast<size_t>(o) * static_cast<size_t>(n_ff);
                    for (int f = 0; f < n_ff; ++f) {
                        const float dh = static_cast<float>(static_cast<_Float16>(wd[ro + static_cast<size_t>(f)]));
                        ad += static_cast<double>(dh) * static_cast<double>(hh[static_cast<size_t>(f)]);
                    }
                    ref_cpu[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(o)] +=
                        static_cast<float>(static_cast<double>(wv) * ad);
                }
            }
        }
        char lbl_cpu[128];
        std::snprintf(lbl_cpu, sizeof(lbl_cpu), "%s vs cpu", tag);
        bad += compare(got, ref_cpu, lbl_cpu, 5e-3f);
    }
    return bad;
}

int test_moe_mpp_combine(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float inf = std::numeric_limits<float>::infinity();

    // 1) Capture-safe scratch growth for COMBINE=1 (n=64 -> n=512 inside graph capture -> n=4096 -> n=64).
    //    n_embd=256 makes n=512 YE scratch (~10.5 MiB) strictly larger than the earlier combine=0 n=4096 (~8.6 MiB),
    //    forcing real reallocation inside graph capture and retirement cleanup on the following n=4096 call.
    std::mt19937 grow_rng(20261214u);
    bad += run_moe_combine_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 256, 256, 64, inf, true, false, false, false,
                                "poly_moe_combine scratch grow n=64");
    bad += run_moe_combine_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 256, 256, 512, inf, true, true, false, false,
                                "poly_moe_combine scratch grow n=512 graph");
    bad += run_moe_combine_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 256, 256, 4096, inf, true, false, false, false,
                                "poly_moe_combine scratch grow n=4096");
    bad += run_moe_combine_case(s, grow_rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 8, 256, 256, 64, inf, true, false, false, false,
                                "poly_moe_combine scratch after growth n=64");

    // 2) Coalesced YE + poly_moe_combine across Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ3_S, ragged n in {32, 37, 128, 512},
    //    finite clamp_limit > 0, non-64-multiple n_embd=96 (tests column clamping in acc.store), and pruned ids=-1.
    const int types[6] = {12 /*Q4_K*/, 13 /*Q5_K*/, 14 /*Q6_K*/, 8 /*Q8_0*/, 18 /*IQ3_XXS*/, 21 /*IQ3_S*/};
    const int ns[4] = {32, 37, 128, 512};
    for (int ti = 0; ti < 6; ++ti) {
        const int type = types[ti];
        const int n = ns[ti % 4];
        const float cl = (ti % 2 == 0) ? inf : 1.5f;
        const bool skewed = (ti % 3 != 0);
        const bool check_cpu = (n <= 128);
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "poly_moe_combine %s n=%d clamp=%g", type_label(type), n, cl);
        bad += run_moe_combine_case(s, rng, type, type, 64, 8, 256, 256, n, cl, skewed, (ti == 1), (ti == 3), check_cpu, lbl);
    }
    // Exercise every remaining n in {32, 37, 128, 512} explicitly on mixed K-quants + clamp_limit > 0 + odd n_embd=96.
    bad += run_moe_combine_case(s, rng, 12 /*Q4_K*/, 14 /*Q6_K*/, 128, 8, 256, 256, 37, 2.0f, true, false, true, true,
                                "poly_moe_combine Q4_K+Q6_K n=37 clamp=2.0 pruned");
    bad += run_moe_combine_case(s, rng, 18 /*IQ3_XXS*/, 13 /*Q5_K*/, 128, 8, 256, 256, 512, 1.75f, true, false, false, false,
                                "poly_moe_combine IQ3_XXS+Q5_K n=512 clamp=1.75");
    bad += run_moe_combine_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 32, 4, 96, 96, 37, 1.5f, true, true, true, true,
                                "poly_moe_combine Q8_0 odd n_embd=96 n=37 clamp=1.5 graph");
    return bad;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

int test_gemm64_parity(g::Stream s, std::mt19937&) {
    int bad = 0;
    // Verify STRATA_METAL_GEMM64=1 small-N (64x32), mid (64x64), and large (128x64) tiles match =0 across
    // m in {64, 128, 512, 1024, 1088} and n in {256, 512, 2048, 2112} for F16, F16_BF16, and BF16.
    struct Shape { int m, n, k; };
    const Shape shapes[] = {
        {64,   256,  256},
        {128,  256,  512},
        {512,  256,  512},
        {1024, 256,  512},
        {128,  512,  512},
        {512,  512,  512},
        {1024, 512,  512},
        {128,  2048, 512},
        {512,  2048, 512},
        {1024, 2048, 512},
        {1088, 2112, 256},
    };
    const p::metal_detail::GemmPrec precs[] = {
        p::metal_detail::GemmPrec::F16,
        p::metal_detail::GemmPrec::F16_BF16,
        p::metal_detail::GemmPrec::BF16,
    };
    const char* pnames[] = {"f16", "f16_bf16", "bf16"};
    for (const auto& sh : shapes) {
        auto a_f32 = values(static_cast<size_t>(sh.m) * static_cast<size_t>(sh.k), 0.4f);
        auto b_f32 = values(static_cast<size_t>(sh.n) * static_cast<size_t>(sh.k), 0.4f);
        Buffer da_f32(a_f32), db_f32(b_f32);
        Buffer da_f16(a_f32.size() * 2ULL), db_f16(b_f32.size() * 2ULL);
        p::to_half(da_f32.as(), da_f16.ptr, sh.k, sh.k, sh.m, s);
        p::to_half(db_f32.as(), db_f16.ptr, sh.k, sh.k, sh.n, s);

        std::vector<uint16_t> a_bf16(a_f32.size()), b_bf16(b_f32.size());
        for (size_t i = 0; i < a_f32.size(); ++i) a_bf16[i] = f32_to_bf16(a_f32[i]);
        for (size_t i = 0; i < b_f32.size(); ++i) b_bf16[i] = f32_to_bf16(b_f32[i]);
        Buffer da_bf(a_bf16.size() * 2ULL), db_bf(b_bf16.size() * 2ULL);
        da_bf.put(a_bf16.data(), a_bf16.size() * 2ULL);
        db_bf.put(b_bf16.data(), b_bf16.size() * 2ULL);

        const size_t y_cnt = static_cast<size_t>(sh.m) * static_cast<size_t>(sh.n);
        Buffer y0(y_cnt * sizeof(float)), y1(y_cnt * sizeof(float));

        for (int pi = 0; pi < 3; ++pi) {
            // Only test all 3 precisions on representative shapes to keep test brisk; F16 on every shape.
            if (pi > 0 && !(sh.m == 128 && sh.n == 512) && !(sh.m == 1024 && sh.n == 256)) continue;
            const void* ap = (precs[pi] == p::metal_detail::GemmPrec::BF16) ? da_bf.ptr : da_f16.ptr;
            const void* bp = (precs[pi] == p::metal_detail::GemmPrec::F16) ? db_f16.ptr : db_bf.ptr;

            p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, 0, -1);
            if (!p::metal_detail::mm_gemm_ex(ap, bp, y0.as(), sh.m, sh.n, sh.k, precs[pi], s)) {
                std::printf("FAIL gemm64=0 mm_gemm_ex returned false (%s m=%d n=%d k=%d)\n", pnames[pi], sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, 1, -1);
            if (!p::metal_detail::mm_gemm_ex(ap, bp, y1.as(), sh.m, sh.n, sh.k, precs[pi], s)) {
                std::printf("FAIL gemm64=1 mm_gemm_ex returned false (%s m=%d n=%d k=%d)\n", pnames[pi], sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "gemm64 %s m=%d n=%d k=%d", pnames[pi], sh.m, sh.n, sh.k);
            bad += compare(y1.read(y_cnt), y0.read(y_cnt), lbl, 1e-5f);
        }
    }
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8, -1, -1);
    return bad;
}

int run_tg_subbatch_exact_case(g::Stream s, std::mt19937& rng, int gu_type, int d_type, int n_embd, int n_ff,
                               const std::vector<int>& lens, float clamp_limit, bool split_down_buf, const char* tag) {
    int bad = 0;
    const int m_sub = static_cast<int>(lens.size());
    int sub_rows = 0;
    for (int len : lens) sub_rows += len;
    if (sub_rows <= 0) return 0;

    const size_t gu_bytes = q::row_bytes(gu_type, n_embd) * static_cast<size_t>(n_ff);
    const size_t d_bytes = q::row_bytes(d_type, n_ff) * static_cast<size_t>(n_embd);
    const size_t up_off = gu_bytes;
    const size_t down_off = split_down_buf ? 0ULL : (2ULL * gu_bytes);

    std::vector<std::unique_ptr<Buffer>> weight_bufs;
    std::vector<std::vector<float>> g_ref(static_cast<size_t>(m_sub));
    std::vector<std::vector<float>> u_ref(static_cast<size_t>(m_sub));
    std::vector<std::vector<float>> d_ref(static_cast<size_t>(m_sub));
    std::vector<const uint8_t*> h_gu_ptrs(static_cast<size_t>(m_sub), nullptr);
    std::vector<const uint8_t*> h_dn_ptrs(static_cast<size_t>(m_sub), nullptr);
    std::vector<uint64_t> gu_u64(static_cast<size_t>(m_sub), 0ULL);
    std::vector<uint64_t> dn_u64(static_cast<size_t>(m_sub), 0ULL);
    std::vector<int32_t> tiles;

    int row = 0;
    for (int j = 0; j < m_sub; ++j) {
        const int len = lens[static_cast<size_t>(j)];
        if (len <= 0) continue;
        auto gm = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
        auto um = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
        auto dm = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
        if (split_down_buf) {
            std::vector<uint8_t> gu_blob(2ULL * gu_bytes);
            std::memcpy(gu_blob.data(), gm.raw.data(), gu_bytes);
            std::memcpy(gu_blob.data() + up_off, um.raw.data(), gu_bytes);
            weight_bufs.push_back(std::make_unique<Buffer>(gu_blob.size()));
            weight_bufs.back()->put(gu_blob.data(), gu_blob.size());
            const uint8_t* gp = static_cast<const uint8_t*>(weight_bufs.back()->ptr);
            weight_bufs.push_back(std::make_unique<Buffer>(d_bytes));
            weight_bufs.back()->put(dm.raw.data(), d_bytes);
            const uint8_t* dp = static_cast<const uint8_t*>(weight_bufs.back()->ptr);
            h_gu_ptrs[static_cast<size_t>(j)] = gp;
            h_dn_ptrs[static_cast<size_t>(j)] = dp;
            gu_u64[static_cast<size_t>(j)] = reinterpret_cast<uint64_t>(gp);
            dn_u64[static_cast<size_t>(j)] = reinterpret_cast<uint64_t>(dp);
        } else {
            std::vector<uint8_t> blob(2ULL * gu_bytes + d_bytes);
            std::memcpy(blob.data(), gm.raw.data(), gu_bytes);
            std::memcpy(blob.data() + up_off, um.raw.data(), gu_bytes);
            std::memcpy(blob.data() + down_off, dm.raw.data(), d_bytes);
            weight_bufs.push_back(std::make_unique<Buffer>(blob.size()));
            weight_bufs.back()->put(blob.data(), blob.size());
            const uint8_t* ep = static_cast<const uint8_t*>(weight_bufs.back()->ptr);
            h_gu_ptrs[static_cast<size_t>(j)] = ep;
            h_dn_ptrs[static_cast<size_t>(j)] = ep;
            gu_u64[static_cast<size_t>(j)] = reinterpret_cast<uint64_t>(ep);
            dn_u64[static_cast<size_t>(j)] = reinterpret_cast<uint64_t>(ep);
        }
        g_ref[static_cast<size_t>(j)] = std::move(gm.fp32);
        u_ref[static_cast<size_t>(j)] = std::move(um.fp32);
        d_ref[static_cast<size_t>(j)] = std::move(dm.fp32);
        for (int off = 0; off < len; off += 64) {
            const int r = std::min(64, len - off);
            tiles.push_back(static_cast<int32_t>(static_cast<uint32_t>(j) | (static_cast<uint32_t>(r) << 16u)));
            tiles.push_back(row + off);
        }
        row += len;
    }

    const int n_tiles = static_cast<int>(tiles.size() / 2);
    const uint32_t meta_val = static_cast<uint32_t>(n_tiles);
    Buffer d_gu_ptrs(gu_u64.size() * sizeof(uint64_t));
    Buffer d_dn_ptrs(dn_u64.size() * sizeof(uint64_t));
    Buffer d_tiles(tiles.size() * sizeof(int32_t));
    Buffer d_meta(sizeof(uint32_t));
    d_gu_ptrs.put(gu_u64.data(), gu_u64.size() * sizeof(uint64_t));
    d_dn_ptrs.put(dn_u64.data(), dn_u64.size() * sizeof(uint64_t));
    d_tiles.put(tiles.data(), tiles.size() * sizeof(int32_t));
    d_meta.put(&meta_val, sizeof(uint32_t));

    // Exact-row FP16 input plus sentinel guard rows in x_f16, hs_f16, and dx_f32 to catch any OOB read/write past sub_rows.
    constexpr int kGuardRows = 16;
    auto x_f32 = values(static_cast<size_t>(sub_rows) * static_cast<size_t>(n_embd), 0.45f);
    std::vector<float> x_h(x_f32.size());
    for (size_t i = 0; i < x_f32.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x_f32[i]));
    const size_t x_elems = static_cast<size_t>(sub_rows + kGuardRows) * static_cast<size_t>(n_embd);
    constexpr uint16_t kHsPoison = 0x7E00u;
    constexpr float kDxPoison = 12345.5f;
    std::vector<uint16_t> x_init(x_elems, kHsPoison);
    Buffer d_xf32(x_f32);
    Buffer d_xf16(x_elems * sizeof(uint16_t));
    d_xf16.put(x_init.data(), x_elems * sizeof(uint16_t));
    p::to_half(d_xf32.as(), d_xf16.ptr, n_embd, n_embd, sub_rows, s);

    const size_t hs_elems = static_cast<size_t>(sub_rows + kGuardRows) * static_cast<size_t>(n_ff);
    const size_t dx_elems = static_cast<size_t>(sub_rows + kGuardRows) * static_cast<size_t>(n_embd);
    std::vector<uint16_t> hs_init(hs_elems, kHsPoison);
    std::vector<float> dx_init(dx_elems, kDxPoison);
    Buffer d_hs(hs_elems * sizeof(uint16_t));
    Buffer d_dx(dx_elems * sizeof(float));
    d_hs.put(hs_init.data(), hs_elems * sizeof(uint16_t));
    d_dx.put(dx_init.data(), dx_elems * sizeof(float));

    p::metal_detail::MoeMppTgSubbatchParams tp{};
    tp.d_gu_ptrs = d_gu_ptrs.as<uint64_t>();
    tp.d_dn_ptrs = d_dn_ptrs.as<uint64_t>();
    tp.h_gu_ptrs = h_gu_ptrs.data();
    tp.h_dn_ptrs = h_dn_ptrs.data();
    tp.up_off = up_off;
    tp.down_off = down_off;
    tp.gu_type = gu_type;
    tp.d_type = d_type;
    tp.n_embd = n_embd;
    tp.n_ff = n_ff;
    tp.m_sub = m_sub;
    tp.sub_rows = sub_rows;
    tp.n_tiles = n_tiles;
    tp.clamp_limit = clamp_limit;
    tp.x_f16 = d_xf16.ptr;
    tp.hs_f16 = d_hs.ptr;
    tp.dx_f32 = d_dx.as<float>();
    tp.d_tiles = d_tiles.as<int32_t>();
    tp.d_meta = d_meta.as<uint32_t>();
    tp.stream = s;

    if (!p::metal_detail::metal_moe_mpp_tg_subbatch(tp)) {
        std::printf("FAIL %s: metal_moe_mpp_tg_subbatch returned false\n", tag);
        return 1;
    }
    ck(g::stream_synchronize(s));

    // CPU FP64-accumulated reference matching fp16 weight dequant + SwiGLU + fp16 HS + down.
    const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
    std::vector<float> ref_dx(static_cast<size_t>(sub_rows) * static_cast<size_t>(n_embd), 0.0f);
    std::vector<float> hh(static_cast<size_t>(n_ff));
    row = 0;
    for (int j = 0; j < m_sub; ++j) {
        const int len = lens[static_cast<size_t>(j)];
        if (len <= 0) continue;
        const auto& wg = g_ref[static_cast<size_t>(j)];
        const auto& wu = u_ref[static_cast<size_t>(j)];
        const auto& wd = d_ref[static_cast<size_t>(j)];
        for (int r = 0; r < len; ++r) {
            const float* xr = x_h.data() + static_cast<size_t>(row + r) * static_cast<size_t>(n_embd);
            for (int f = 0; f < n_ff; ++f) {
                double ag = 0.0, au = 0.0;
                const size_t rf = static_cast<size_t>(f) * static_cast<size_t>(n_embd);
                for (int i = 0; i < n_embd; ++i) {
                    const float gh = static_cast<float>(static_cast<_Float16>(wg[rf + static_cast<size_t>(i)]));
                    const float uh = static_cast<float>(static_cast<_Float16>(wu[rf + static_cast<size_t>(i)]));
                    ag += static_cast<double>(gh) * static_cast<double>(xr[i]);
                    au += static_cast<double>(uh) * static_cast<double>(xr[i]);
                }
                float gv = static_cast<float>(ag), uv = static_cast<float>(au);
                if (do_clamp) {
                    gv = std::min(gv, clamp_limit);
                    uv = std::clamp(uv, -clamp_limit, clamp_limit);
                }
                const float sv = std::clamp((gv / (1.0f + std::exp(-gv))) * uv, -65504.0f, 65504.0f);
                hh[static_cast<size_t>(f)] = static_cast<float>(static_cast<_Float16>(sv));
            }
            float* out_r = ref_dx.data() + static_cast<size_t>(row + r) * static_cast<size_t>(n_embd);
            for (int o = 0; o < n_embd; ++o) {
                double ad = 0.0;
                const size_t ro = static_cast<size_t>(o) * static_cast<size_t>(n_ff);
                for (int f = 0; f < n_ff; ++f) {
                    const float dh = static_cast<float>(static_cast<_Float16>(wd[ro + static_cast<size_t>(f)]));
                    ad += static_cast<double>(dh) * static_cast<double>(hh[static_cast<size_t>(f)]);
                }
                out_r[o] = static_cast<float>(ad);
            }
        }
        row += len;
    }

    auto got_dx_all = d_dx.read<float>(dx_elems);
    std::vector<float> got_dx(got_dx_all.begin(), got_dx_all.begin() + static_cast<ptrdiff_t>(ref_dx.size()));
    bad += compare(got_dx, ref_dx, tag, 5e-3f);

    int oob_dx = 0;
    for (size_t i = ref_dx.size(); i < dx_elems; ++i) {
        if (got_dx_all[i] != kDxPoison) ++oob_dx;
    }
    auto got_hs_all = d_hs.read<uint16_t>(hs_elems);
    int oob_hs = 0;
    for (size_t i = static_cast<size_t>(sub_rows) * static_cast<size_t>(n_ff); i < hs_elems; ++i) {
        if (got_hs_all[i] != kHsPoison) ++oob_hs;
    }
    if (oob_dx > 0 || oob_hs > 0) {
        std::printf("FAIL %s: sentinel clobbered (oob_hs=%d oob_dx=%d)\n", tag, oob_hs, oob_dx);
        ++bad;
    }
    return bad;
}

int test_moe_mpp_tg_subbatch_exact(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    if (p::metal_detail::mm_backend() != p::metal_detail::MmBackend::Metal4Mpp) {
        std::printf("Skipping poly_moe_{gu,down}_tg_exact parity: Metal 4 MPP backend unavailable.\n");
        return 0;
    }
    // 1) Verify explicit =0 rollback disables agg_mpp_tg cleanly even when optimize() is true.
    p::metal_detail::set_mpp_overrides_for_test(0, 0, -1, -1, -1, 0);
    if (p::metal_detail::metal_moe_mpp_tg_subbatch_ready(12, 12, 256, 256)) {
        std::printf("FAIL: metal_moe_mpp_tg_subbatch_ready returned true when STRATA_METAL_AGG_MPP_TG=0\n");
        ++bad;
    }
    p::metal_detail::MoeMppTgSubbatchParams empty_p{};
    empty_p.gu_type = 12;
    empty_p.d_type = 12;
    empty_p.n_embd = 256;
    empty_p.n_ff = 256;
    if (p::metal_detail::metal_moe_mpp_tg_subbatch(empty_p)) {
        std::printf("FAIL: metal_moe_mpp_tg_subbatch returned true when STRATA_METAL_AGG_MPP_TG=0\n");
        ++bad;
    }

    // 2) Enable agg_mpp_tg independently of moe_mpp/coop_k4 so Apple9 (M4) and Apple10 (M5) both exercise exact rows.
    p::metal_detail::set_mpp_overrides_for_test(0, 0, -1, -1, -1, 1);
    if (p::metal_detail::metal_moe_mpp_tg_subbatch_ready(8, 8, 128, 96)) {
        std::printf("FAIL: metal_moe_mpp_tg_subbatch_ready accepted n_ff=96 (not multiple of TK=64)\n");
        ++bad;
    }
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<int> ragged_lens = {1, 5, 0, 17, 31, 32, 33, 63, 64, 65, 97};
    bad += run_tg_subbatch_exact_case(s, rng, 12 /*Q4_K*/, 12 /*Q4_K*/, 256, 256, ragged_lens, inf, true,
                                      "moe_tg_exact Q4_K ragged split_down");
    bad += run_tg_subbatch_exact_case(s, rng, 12 /*Q4_K*/, 14 /*Q6_K*/, 256, 256, ragged_lens, 1.5f, false,
                                      "moe_tg_exact Q4_K+Q6_K ragged clamp=1.5 shared_slot");
    bad += run_tg_subbatch_exact_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 192, 128, {1, 15, 32, 33, 64, 65}, 2.0f, true,
                                      "moe_tg_exact Q8_0 192x128 clamp=2.0");

    // 3) All 17 supported quant types on exact non-multiple-of-16 rows exercising TM=32 and TM=64 dynamic dispatch.
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};
    const std::vector<int> type_lens = {1, 17, 32, 33, 65};
    for (int t : all_types) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "moe_tg_exact %s ragged", type_label(t));
        bad += run_tg_subbatch_exact_case(s, rng, t, t, 256, 256, type_lens, inf, true, lbl);
    }

    p::metal_detail::set_mpp_overrides_for_test(-1, -1, -1, -1, -1, -1);
    return bad;
}

int test_gemm_splitk_and_autotile(g::Stream s) {
    int bad = 0;
    if (p::metal_detail::mm_backend() != p::metal_detail::MmBackend::Metal4Mpp) {
        std::printf("Skipping Split-K / 64_32_2 / AUTO_TILE parity: Metal 4 MPP backend unavailable.\n");
        return 0;
    }
    struct Guard {
        ~Guard() {
            p::metal_detail::set_gemm_splitk_mode(-1);
            p::metal_detail::set_gemm_auto_tile_mode(-1, false);
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
        }
    } guard;

    const p::metal_detail::MetalHwTopo orig_topo = p::metal_detail::hw_topo();
    p::metal_detail::MetalHwTopo a9_topo = orig_topo;
    a9_topo.is_apple10 = false;
    a9_topo.gpu_cores = 10;
    p::metal_detail::MetalHwTopo a10_topo = orig_topo;
    a10_topo.is_apple10 = true;
    a10_topo.gpu_cores = 64;

    struct Shape { int m, n, k; bool sentinel; };
    const Shape shapes[] = {
        {256,   260, 8192, false},
        {512,   260, 8192, false},
        {256,   512, 2048, false},
        {512,   512, 2048, false},
        {256,  2048, 4096, false},
        {1024,  512, 2048, false},
        {131,   257, 2048, true},
        {255,   260, 4096, true},
        {257,   512, 2048, true},
    };
    const p::metal_detail::GemmPrec precs[2] = {
        p::metal_detail::GemmPrec::F16,
        p::metal_detail::GemmPrec::F16_BF16,
    };
    const char* pnames[2] = {"f16", "f16_bf16"};

    constexpr int kPadRows = 64;
    constexpr size_t kOutPadElems = 4096;
    constexpr uint16_t kF16Nan = 0x7E00u;
    constexpr uint16_t kBf16Nan = 0x7FC0u;
    constexpr uint32_t kOutNanBits = 0x7FC01234u;

    for (const auto& sh : shapes) {
        const size_t a_cnt = static_cast<size_t>(sh.m) * static_cast<size_t>(sh.k);
        const size_t b_cnt = static_cast<size_t>(sh.n) * static_cast<size_t>(sh.k);
        const size_t y_cnt = static_cast<size_t>(sh.m) * static_cast<size_t>(sh.n);
        const size_t a_alloc = a_cnt + (sh.sentinel ? static_cast<size_t>(kPadRows) * static_cast<size_t>(sh.k) : 0ULL);
        const size_t b_alloc = b_cnt + (sh.sentinel ? static_cast<size_t>(kPadRows) * static_cast<size_t>(sh.k) : 0ULL);
        const size_t y_alloc = y_cnt + (sh.sentinel ? kOutPadElems : 0ULL);

        auto a_f32 = values(a_cnt, 0.35f);
        auto b_f32 = values(b_cnt, 0.35f);
        Buffer da_f32(a_f32), db_f32(b_f32);
        Buffer da_f16(a_alloc * sizeof(uint16_t)), db_f16(b_alloc * sizeof(uint16_t)), db_bf16(b_alloc * sizeof(uint16_t));
        if (sh.sentinel) {
            std::vector<uint16_t> a_init(a_alloc, kF16Nan);
            std::vector<uint16_t> b_f16_init(b_alloc, kF16Nan);
            da_f16.put(a_init.data(), a_alloc * sizeof(uint16_t));
            db_f16.put(b_f16_init.data(), b_alloc * sizeof(uint16_t));
        }
        p::to_half(da_f32.as(), da_f16.ptr, sh.k, sh.k, sh.m, s);
        p::to_half(db_f32.as(), db_f16.ptr, sh.k, sh.k, sh.n, s);

        std::vector<uint16_t> b_bf(b_alloc, kBf16Nan);
        for (size_t i = 0; i < b_cnt; ++i) b_bf[i] = f32_to_bf16(b_f32[i]);
        db_bf16.put(b_bf.data(), b_alloc * sizeof(uint16_t));

        Buffer y_ref(y_cnt * sizeof(float));
        Buffer y_cand(y_alloc * sizeof(uint32_t));
        std::vector<uint32_t> y_poison(y_alloc, kOutNanBits);

        for (int pi = 0; pi < 2; ++pi) {
            const void* bp = (precs[pi] == p::metal_detail::GemmPrec::F16) ? db_f16.ptr : db_bf16.ptr;

            // Baseline reference: Split-K OFF, AUTO_TILE OFF, native topology.
            p::metal_detail::set_hw_topo_override_for_test(nullptr);
            p::metal_detail::set_gemm_splitk_mode(0);
            p::metal_detail::set_gemm_auto_tile_mode(0, false);
            if (!p::metal_detail::mm_gemm_ex(da_f16.ptr, bp, y_ref.as(), sh.m, sh.n, sh.k, precs[pi], s)) {
                std::printf("FAIL splitk ref mm_gemm_ex returned false (%s %dx%dx%d)\n", pnames[pi], sh.m, sh.n, sh.k);
                ++bad;
                continue;
            }
            ck(g::stream_synchronize(s));
            auto ref = y_ref.read<float>(y_cnt);
            float max_ref = 0.0f;
            for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));

            auto check_mode = [&](const char* mode_tag, const p::metal_detail::MetalHwTopo* topo,
                                  int splitk_mode, int auto_tile_mode, bool force_auto_tile) {
                y_cand.put(y_poison.data(), y_alloc * sizeof(uint32_t));
                p::metal_detail::set_hw_topo_override_for_test(topo);
                p::metal_detail::set_gemm_splitk_mode(splitk_mode);
                p::metal_detail::set_gemm_auto_tile_mode(auto_tile_mode, force_auto_tile);
                if (!p::metal_detail::mm_gemm_ex(da_f16.ptr, bp, y_cand.as<float>(), sh.m, sh.n, sh.k, precs[pi], s)) {
                    std::printf("FAIL %s mm_gemm_ex returned false (%s %dx%dx%d)\n", mode_tag, pnames[pi], sh.m, sh.n, sh.k);
                    ++bad;
                    return;
                }
                ck(g::stream_synchronize(s));
                auto got_bits = y_cand.read<uint32_t>(y_alloc);
                int nan_cnt = 0;
                int oob_cnt = 0;
                float max_err = 0.0f;
                for (size_t i = 0; i < y_cnt; ++i) {
                    float gv = 0.0f;
                    std::memcpy(&gv, &got_bits[i], sizeof(float));
                    if (!std::isfinite(gv)) {
                        ++nan_cnt;
                    } else {
                        max_err = std::max(max_err, std::fabs(gv - ref[i]));
                    }
                }
                if (sh.sentinel) {
                    for (size_t i = y_cnt; i < y_alloc; ++i) {
                        if (got_bits[i] != kOutNanBits) ++oob_cnt;
                    }
                }
                const float tol = 1e-3f * (1.0f + max_ref);
                const bool fail = (nan_cnt > 0) || (oob_cnt > 0) || (max_err > tol);
                std::printf("%s %s %dx%dx%d: %s max_err=%g (tol=%g, nan=%d, oob=%d)\n",
                            mode_tag, pnames[pi], sh.m, sh.n, sh.k, fail ? "FAIL" : "OK",
                            max_err, tol, nan_cnt, oob_cnt);
                if (fail) ++bad;
            };

            // 1) Apple9 Split-K (exercises 64_32_4 Split-K on tall-K narrow-N shapes).
            check_mode("gemm_splitk_a9", &a9_topo, 1, 0, false);
            // 2) Apple10 Split-K (exercises 64_64_4 Split-K across Qwen4 & ragged odd shapes).
            check_mode("gemm_splitk_a10", &a10_topo, 1, 0, false);
            // 3) Apple10 AUTO_TILE (exercises 64_32_2, 16_64_2, and 64_64_4 fallback).
            check_mode("gemm_autotile_a10", &a10_topo, 0, 1, true);
            // 4) Apple9 AUTO_TILE (exercises non-Apple10 force_auto_tile path).
            check_mode("gemm_autotile_a9", &a9_topo, 0, 1, true);
        }
    }
    p::metal_detail::set_gemm_splitk_mode(-1);
    p::metal_detail::set_gemm_auto_tile_mode(-1, false);
    p::metal_detail::set_hw_topo_override_for_test(nullptr);
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    g::Stream s{};
    ck(g::stream_create(&s));

    const bool has_k4 = p::metal_detail::coop_k4();
    std::printf("poly_mpp_prefill_parity: coop_k4() = %s\n", has_k4 ? "true (Apple10 Metal 4 COOP_K4)" : "false (Apple9/fallback)");

    // Always verify explicit =0 rollback disables all MPP gates cleanly on every GPU.
    g::metal::set_optimize(true);
    p::metal_detail::set_mpp_overrides_for_test(0, 0, -1, -1, -1, 0);
    if (p::metal_moe_mpp_ready_for(12, 12, 256, 256, 256)) {
        std::printf("FAIL: metal_moe_mpp_ready_for returned true when STRATA_METAL_MOE_MPP=0\n");
        ++bad;
    }
    if (p::metal_moe_mpp_run(nullptr, 12, 12, 0, 0, 32, 4, 256, 256, 16, 0.0f, nullptr, nullptr, nullptr, s)) {
        std::printf("FAIL: metal_moe_mpp_run returned true when STRATA_METAL_MOE_MPP=0\n");
        ++bad;
    }
    if (p::metal_moe_mpp_verify_run(nullptr, 12, 12, 0, 0, 32, 4, 256, 256, 16, 0.0f, nullptr, nullptr, nullptr, s)) {
        std::printf("FAIL: metal_moe_mpp_verify_run returned true when STRATA_METAL_MPP_VERIFY=0\n");
        ++bad;
    }

    std::mt19937 rng(20261210u);
    bad += test_moe_mpp_tg_subbatch_exact(s, rng);
    bad += test_gemm_splitk_and_autotile(s);

    if (!has_k4) {
        std::printf("Skipping Apple10 COOP_K4 kernel parity subtests on non-COOP_K4 GPU.\n");
        p::metal_detail::set_mpp_overrides_for_test(-1, -1, -1, -1, -1, -1);
        g::metal::set_optimize(false);
        g::stream_destroy(s);
        std::printf("poly_mpp_prefill_parity: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
        return bad != 0;
    }

    p::metal_detail::set_mpp_overrides_for_test(1, 1, 8);
    // MPP_SWEEP="gu,d,n,seeds[,clamp]": that MoE case (256 experts, top 8, 256 x 256, skewed) on seeds 0..seeds-1
    // alone, with the worst element against references of less fp16 rounding.  By hand, not a test.
    if (const char* sw = std::getenv("MPP_SWEEP")) {
        int gu = 0, d = 0, nn = 0, seeds = 0; float cl = std::numeric_limits<float>::infinity();
        if (std::sscanf(sw, "%d,%d,%d,%d,%f", &gu, &d, &nn, &seeds, &cl) < 4) return 2;
        g_diag = true;
        int fails = 0;
        for (int seed = 0; seed < seeds; ++seed) {
            std::mt19937 r{static_cast<uint32_t>(seed)};
            char tag[64]; std::snprintf(tag, sizeof tag, "seed=%d", seed);
            fails += run_moe_case(s, r, gu, d, 256, 8, 256, 256, nn, cl, true, false, false, tag);
        }
        std::printf("SWEEP gu=%d d=%d n=%d clamp=%g: %d of %d seeds fail\n", gu, d, nn, cl, fails, seeds);
        g::stream_destroy(s);
        return 0;
    }
    bad += test_dense_f16(s, rng);
    bad += test_moe_mpp(s, rng);
    bad += test_moe_mpp_combine(s, rng);
    bad += test_gemm64_parity(s, rng);

    p::metal_detail::set_mpp_overrides_for_test(-1, -1, -1, -1, -1, -1);
    g::metal::set_optimize(false);
    g::stream_destroy(s);
    std::printf("poly_mpp_prefill_parity: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad != 0;
}
