// tests/quant/quant_bench.cpp - one-thread speed of every dot kernel of the layer (all contracts and ISAs this CPU can run), no ggml,
// and whether the kernels of a contract give the same bits (exit 1 when not).
//
// usage: quant_bench [--type NAME] [--mb N] [--reps N] [--n N] [--arith avx2|avx|neon|generic] [--rows M] [--x4]
// For each weight type and each runnable kernel: GB/s of weight bytes with the rows streamed from DRAM (a --mb MB set) and with them resident in L2
// (256 KB).  Interleaved A/B discipline: the kernels of one type run round-robin, `reps` rounds, the median of each is printed.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

namespace sq = strata::quant;

namespace {
uint64_t g_s = 88172645463325252ull;
uint32_t rnd() {
    g_s ^= g_s << 13;
    g_s ^= g_s >> 7;
    g_s ^= g_s << 17;
    return (uint32_t) (g_s >> 16);
}

double run(const sq::DotKernel* k, const std::vector<uint8_t>& w, size_t rb, int n, size_t rows, const void* act, float* sink) {
    using C = std::chrono::steady_clock;
    const auto t0 = C::now();
    float acc = 0.f;
    for (size_t r = 0; r < rows; ++r) {
        float s;
        k->fn(n, &s, w.data() + r * rb, act);
        acc += s;
    }
    *sink += acc;
    return std::chrono::duration<double>(C::now() - t0).count();
}
double run_rows_one(const sq::DotKernel* k, const std::vector<uint8_t>& w, size_t rb, int n, size_t rows,
                    const void* const* acts, int m, float* sink) {
    using C = std::chrono::steady_clock;
    const auto t0 = C::now();
    float acc = 0.f;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* wp = w.data() + r * rb;
        for (int j = 0; j < m; ++j) {
            float s;
            k->fn(n, &s, wp, acts[j]);
            acc += s;
        }
    }
    *sink += acc;
    return std::chrono::duration<double>(C::now() - t0).count();
}

double run_rows_fused(sq::DotRowsFn fn, const std::vector<uint8_t>& w, size_t rb, int n, size_t rows,
                      const void* const* acts, int m, float* sink) {
    using C = std::chrono::steady_clock;
    const auto t0 = C::now();
    float acc = 0.f;
    float out[16];
    for (size_t r = 0; r < rows; ++r) {
        fn(n, m, out, w.data() + r * rb, acts);
        for (int j = 0; j < m; ++j) acc += out[j];
    }
    *sink += acc;
    return std::chrono::duration<double>(C::now() - t0).count();
}

double run_x4(const sq::DotX4Kernel* k4, const std::vector<uint8_t>& w, size_t rb, int n, size_t rows, const void* act,
              float* sink) {
    using C = std::chrono::steady_clock;
    const auto t0 = C::now();
    float acc = 0.f;
    const size_t n4 = rows / 4 * 4;
    for (size_t r = 0; r < n4; r += 4) {
        float o[4];
        k4->fn(n, o, w.data() + r * rb, rb, act);
        acc += o[0] + o[1] + o[2] + o[3];
    }
    *sink += acc;
    return std::chrono::duration<double>(C::now() - t0).count();
}
}  // namespace

int main(int argc, char** argv) {
    const char* only = nullptr;
    int mb = 256, reps = 7, n_el = 4096, m_rows = 1;
    bool bench_x4 = false;
    sq::Arith want = sq::default_arith();
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--type") && i + 1 < argc) only = argv[++i];
        else if (!std::strcmp(argv[i], "--mb") && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n_el = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) m_rows = std::clamp(std::atoi(argv[++i]), 1, 16);
        else if (!std::strcmp(argv[i], "--x4")) bench_x4 = true;
        else if (!std::strcmp(argv[i], "--arith") && i + 1 < argc) {
            const std::string a = argv[++i];
            want = a == "avx" ? sq::Arith::Avx : a == "neon" ? sq::Arith::Neon : a == "generic" ? sq::Arith::Generic : sq::Arith::Avx2;
        }
    }
    std::printf("quant_bench: contract %s, best isa %s, DRAM set %d MB, L2 set 256 KB, n=%d, median of %d\n", sq::arith_name(want), sq::isa_name(sq::best_isa()),
                mb, n_el, reps);
    float sink = 0.f;
    int bad = 0;
    for (int t = 0; t < 150; ++t) {
        const sq::TypeInfo* ti = sq::type_info(t);
        if (ti == nullptr || !ti->has_dot || (only && std::strcmp(only, ti->name))) continue;
        const sq::DotKernel* ks[16];
        const int nk = sq::dot_kernels(ti->type, want, ks, 16);
        std::vector<const sq::DotKernel*> run_k;
        for (int i = 0; i < nk; ++i)
            if (sq::isa_ok(ks[i]->isa)) run_k.push_back(ks[i]);
        if (run_k.empty()) continue;
        const sq::TypeInfo* ai = sq::type_info(ti->act);
        const int unit = std::max(ti->blck, ai->blck);
        const int n = n_el / unit * unit;
        const size_t rb = sq::row_bytes(t, n);
        const size_t rows_dram = (size_t) mb * 1048576 / rb, rows_l2 = std::max<size_t>(1, 256 * 1024 / rb);
        std::vector<uint8_t> w(rows_dram * rb);
        for (auto& b : w) b = (uint8_t) rnd();
        // sane scales: first two bytes of each block as fp16 ~ 0.01
        for (size_t o = 0; o + ti->bytes <= w.size(); o += ti->bytes) {
            if (ti->type == sq::Type::IQ1_M || ti->type == sq::Type::NVFP4 || ti->type == sq::Type::MXFP4 || ti->type == sq::Type::Q2_K ||
                ti->type == sq::Type::Q3_K || ti->type == sq::Type::Q6_K) continue;   // scale not at the front: random bytes still give finite-enough sums
            w[o] = 0x66, w[o + 1] = 0x24;
        }
        std::vector<float> x((size_t) n);
        for (auto& v : x) v = (float) ((int) (rnd() % 2001) - 1000) * 1e-3f;
        std::vector<uint8_t> act((size_t) sq::row_bytes((int) ti->act, n));
        const sq::ActKernel* ak = sq::act_kernel(ti->act, want);
        if (ak == nullptr) continue;
        ak->fn(x.data(), act.data(), n);
        // the tiers of a contract differ in instructions, not in arithmetic: every kernel gives the last one's bits, row by row
        for (size_t i = 0; i + 1 < run_k.size(); ++i) {
            const size_t rows = std::min<size_t>(rows_dram, 65536);
            size_t diff = 0;
            for (size_t r = 0; r < rows; ++r) {
                float a, b;
                run_k[i]->fn(n, &a, w.data() + r * rb, act.data());
                run_k.back()->fn(n, &b, w.data() + r * rb, act.data());
                diff += std::memcmp(&a, &b, sizeof a) != 0;
            }
            if (diff) std::printf("  %-8s %s: %zu of %zu rows not the bits of %s\n", ti->name, run_k[i]->name, diff, rows, run_k.back()->name);
            bad += diff != 0;
        }
        std::vector<std::vector<double>> td(run_k.size()), tl(run_k.size());
        for (int rep = 0; rep < reps; ++rep)
            for (size_t i = 0; i < run_k.size(); ++i) {
                td[i].push_back(run(run_k[i], w, rb, n, rows_dram, act.data(), &sink));
                double best = 1e9;
                for (int r2 = 0; r2 < 8; ++r2) best = std::min(best, run(run_k[i], w, rb, n, rows_l2, act.data(), &sink));
                tl[i].push_back(best);
            }
        for (size_t i = 0; i < run_k.size(); ++i) {
            std::sort(td[i].begin(), td[i].end());
            std::sort(tl[i].begin(), tl[i].end());
            const double gd = (double) rows_dram * rb / td[i][td[i].size() / 2] / 1e9, gl = (double) rows_l2 * rb / tl[i][tl[i].size() / 2] / 1e9;
            std::printf("  %-8s %-26s %-6s  DRAM %6.2f GB/s   L2 %6.2f GB/s\n", ti->name, run_k[i]->name, sq::isa_name(run_k[i]->isa), gd, gl);
        }
        if (m_rows > 1) {
            const sq::DotRowsFn rfn = sq::dot_rows_kernel(ti->type, want);
            if (rfn != nullptr) {
                const size_t ab = sq::row_bytes((int) ti->act, n);
                std::vector<uint8_t> acts((size_t) m_rows * ab);
                std::vector<const void*> aptrs((size_t) m_rows);
                for (int j = 0; j < m_rows; ++j) {
                    for (auto& v : x) v = (float) ((int) (rnd() % 2001) - 1000) * 1e-3f;
                    ak->fn(x.data(), acts.data() + (size_t) j * ab, n);
                    aptrs[(size_t) j] = acts.data() + (size_t) j * ab;
                }
                const size_t check_rows = std::min<size_t>(rows_dram, 16384);
                size_t diff = 0;
                for (size_t r = 0; r < check_rows; ++r) {
                    float got[16] = {};
                    rfn(n, m_rows, got, w.data() + r * rb, aptrs.data());
                    for (int j = 0; j < m_rows; ++j) {
                        float ref = 0.f;
                        run_k.front()->fn(n, &ref, w.data() + r * rb, aptrs[(size_t) j]);
                        diff += std::memcmp(&got[j], &ref, sizeof ref) != 0;
                    }
                }
                if (diff) std::printf("  %-8s dot_rows(m=%d): %zu diffs vs %s\n", ti->name, m_rows, diff, run_k.front()->name);
                bad += diff != 0;
                std::vector<double> d1, dm, l1, lm;
                for (int rep = 0; rep < reps; ++rep) {
                    d1.push_back(run_rows_one(run_k.front(), w, rb, n, rows_dram, aptrs.data(), m_rows, &sink));
                    dm.push_back(run_rows_fused(rfn, w, rb, n, rows_dram, aptrs.data(), m_rows, &sink));
                    double b1 = 1e9, bm = 1e9;
                    for (int r2 = 0; r2 < 8; ++r2) {
                        b1 = std::min(b1, run_rows_one(run_k.front(), w, rb, n, rows_l2, aptrs.data(), m_rows, &sink));
                        bm = std::min(bm, run_rows_fused(rfn, w, rb, n, rows_l2, aptrs.data(), m_rows, &sink));
                    }
                    l1.push_back(b1);
                    lm.push_back(bm);
                }
                std::sort(d1.begin(), d1.end());
                std::sort(dm.begin(), dm.end());
                std::sort(l1.begin(), l1.end());
                std::sort(lm.begin(), lm.end());
                const double md1 = d1[d1.size() / 2], mdm = dm[dm.size() / 2];
                const double ml1 = l1[l1.size() / 2], mlm = lm[lm.size() / 2];
                const double g_d1 = (double) rows_dram * rb * m_rows / md1 / 1e9;
                const double g_dm = (double) rows_dram * rb * m_rows / mdm / 1e9;
                const double g_l1 = (double) rows_l2 * rb * m_rows / ml1 / 1e9;
                const double g_lm = (double) rows_l2 * rb * m_rows / mlm / 1e9;
                std::printf("  %-8s dot_rows(m=%d)             1-row*m DRAM %6.2f GB/s -> fused %6.2f GB/s (%.2fx) | L2 %6.2f -> %6.2f GB/s (%.2fx)\n",
                            ti->name, m_rows, g_d1, g_dm, md1 / mdm, g_l1, g_lm, ml1 / mlm);
            }
        }
        if (bench_x4) {
            const sq::DotX4Kernel* k4 = sq::dot_x4_kernel(ti->type, want);
            if (k4 != nullptr && k4->fn != nullptr) {
                const size_t n4_dram = rows_dram / 4 * 4, n4_l2 = std::max<size_t>(4, rows_l2 / 4 * 4);
                const size_t check_rows = std::min<size_t>(n4_dram, 16384);
                size_t diff = 0;
                for (size_t r = 0; r < check_rows; r += 4) {
                    float o[4] = {};
                    k4->fn(n, o, w.data() + r * rb, rb, act.data());
                    for (size_t q = 0; q < 4; ++q) {
                        float ref = 0.f;
                        run_k.front()->fn(n, &ref, w.data() + (r + q) * rb, act.data());
                        diff += std::memcmp(&o[q], &ref, sizeof ref) != 0;
                    }
                }
                if (diff) std::printf("  %-8s %s: %zu diffs vs %s\n", ti->name, k4->name, diff, run_k.front()->name);
                bad += diff != 0;
                std::vector<double> d1, d4, l1, l4;
                for (int rep = 0; rep < reps; ++rep) {
                    d1.push_back(run(run_k.front(), w, rb, n, n4_dram, act.data(), &sink));
                    d4.push_back(run_x4(k4, w, rb, n, n4_dram, act.data(), &sink));
                    double b1 = 1e9, b4 = 1e9;
                    for (int r2 = 0; r2 < 8; ++r2) {
                        b1 = std::min(b1, run(run_k.front(), w, rb, n, n4_l2, act.data(), &sink));
                        b4 = std::min(b4, run_x4(k4, w, rb, n, n4_l2, act.data(), &sink));
                    }
                    l1.push_back(b1);
                    l4.push_back(b4);
                }
                std::sort(d1.begin(), d1.end());
                std::sort(d4.begin(), d4.end());
                std::sort(l1.begin(), l1.end());
                std::sort(l4.begin(), l4.end());
                const double md1 = d1[d1.size() / 2], md4 = d4[d4.size() / 2];
                const double ml1 = l1[l1.size() / 2], ml4 = l4[l4.size() / 2];
                std::printf("  %-8s %-26s 1-row   DRAM %6.2f GB/s -> x4    %6.2f GB/s (%.2fx) | L2 %6.2f -> %6.2f GB/s (%.2fx)\n",
                            ti->name, k4->name, (double) n4_dram * rb / md1 / 1e9, (double) n4_dram * rb / md4 / 1e9,
                            md1 / md4, (double) n4_l2 * rb / ml1 / 1e9, (double) n4_l2 * rb / ml4 / 1e9, ml1 / ml4);
            }
        }
    }
    if (sink == 12345.f) std::printf("\n");
    return bad ? 1 : 0;
}
