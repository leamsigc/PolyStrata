// engine/sycl/poly_tests/gdn_test.cpp - gdn_step against a CPU recurrence in doubles, for a decode step (the token-by-token kernel) and a
// prompt batch of 200 tokens (the chunked scan and its partial last chunk).  Needs the GPU.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <random>
#include <string>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 128, n_head = 32, k_heads = 16;
    const float eps = 1e-6f;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    int fails = 0;
    for (int rows : {1, 200, 180}) {
        std::mt19937 rng(7 + rows);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        std::vector<float> qkv(rn * rows), alpha(size_t(rows) * n_head), beta(size_t(rows) * n_head), dt(n_head), a(n_head),
            st(size_t(n_head) * dim * dim), z(d_inner * rows), on(dim);
        for (auto& v : qkv) v = nd(rng);
        for (auto& v : alpha) v = nd(rng);
        for (auto& v : beta) v = nd(rng);
        for (auto& v : dt) v = ud(rng) * 2 - 1;
        for (auto& v : a) v = -(0.2f + ud(rng));
        for (auto& v : st) v = nd(rng) * 0.05f;
        for (auto& v : z) v = nd(rng);
        for (auto& v : on) v = 0.5f + ud(rng);
        // the reference, in doubles
        std::vector<double> S(st.begin(), st.end()), ref(d_inner * rows);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> x(qkv.begin() + r * rn, qkv.begin() + (r + 1) * rn);
            for (int hk = 0; hk < k_heads; ++hk) {
                double qs = 0, ks = 0;
                for (int i = 0; i < dim; ++i) qs += x[hk * dim + i] * x[hk * dim + i], ks += x[keys + hk * dim + i] * x[keys + hk * dim + i];
                for (int i = 0; i < dim; ++i) {
                    x[hk * dim + i] = x[hk * dim + i] / std::sqrt(qs + eps) / std::sqrt(double(dim));
                    x[keys + hk * dim + i] /= std::sqrt(ks + eps);
                }
            }
            for (int h = 0; h < n_head; ++h) {
                const int hk = h % k_heads;
                const double g = alpha[r * n_head + h] + dt[h];
                const double dc = std::exp((g > 20 ? g : std::log1p(std::exp(g))) * a[h]);
                const double be = 1 / (1 + std::exp(-double(beta[r * n_head + h])));
                std::vector<double> o(dim);
                for (int j = 0; j < dim; ++j) {
                    double* col = &S[(size_t(h) * dim + j) * dim];
                    double sk = 0;
                    for (int i = 0; i < dim; ++i) sk += dc * col[i] * x[keys + hk * dim + i];
                    const double d = (x[2 * keys + h * dim + j] - sk) * be;
                    double ov = 0;
                    for (int i = 0; i < dim; ++i) {
                        col[i] = dc * col[i] + x[keys + hk * dim + i] * d;
                        ov += col[i] * x[hk * dim + i];
                    }
                    o[j] = ov;
                }
                double os = 0;
                for (double v : o) os += v * v;
                for (int j = 0; j < dim; ++j) {
                    const double gt = z[r * d_inner + h * dim + j];
                    ref[r * d_inner + h * dim + j] = o[j] / std::sqrt(os / dim + eps) * on[j] * (gt / (1 + std::exp(-gt)));
                }
            }
        }
        auto up = [&](const std::vector<float>& v) {
            float* d = sycl::malloc_device<float>(v.size(), q);
            q.memcpy(d, v.data(), v.size() * 4).wait();
            return d;
        };
        float *dq = up(qkv), *da = up(alpha), *db = up(beta), *ddt = up(dt), *dA = up(a), *ds = up(st), *dz = up(z), *don = up(on);
        float* dout = sycl::malloc_device<float>(d_inner * rows, q);
        strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
        std::vector<float> out(d_inner * rows), s2(st.size());
        q.memcpy(out.data(), dout, out.size() * 4).wait();
        q.memcpy(s2.data(), ds, s2.size() * 4).wait();
        if (const char* dump = std::getenv("GDN_DUMP")) {   // PREFIX: the outputs and the state, to compare two builds' bits
            FILE* f = std::fopen((std::string(dump) + "_" + std::to_string(rows) + ".bin").c_str(), "wb");
            if (f) std::fwrite(out.data(), 4, out.size(), f), std::fwrite(s2.data(), 4, s2.size(), f), std::fclose(f);
        }
        double eo = 0, es = 0, mo = 0, ms = 0;
        for (size_t i = 0; i < out.size(); ++i) eo = std::max(eo, std::fabs(out[i] - ref[i])), mo = std::max(mo, std::fabs(ref[i]));
        for (size_t i = 0; i < s2.size(); ++i) es = std::max(es, std::fabs(s2[i] - S[i])), ms = std::max(ms, std::fabs(S[i]));
        // a prompt batch's chunked scan has tf32 products (unless STRATA_SYCL_GDN_CHUNK=0): about 1e-3, not float's 1e-7
        const char* ch = std::getenv("STRATA_SYCL_GDN_CHUNK");
        const double tol = rows >= 64 && !(ch && ch[0] == '0') ? 2e-3 : 1e-4;
        const bool ok = eo / mo < tol && es / ms < tol;
        std::printf("rows %3d: output worst relative error %.2e, state %.2e %s\n", rows, eo / mo, es / ms, ok ? "ok" : "FAIL");
        fails += !ok;
        for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
    }
    if (std::getenv("GDN_BENCH")) {   // GDN_BENCH=1: a prompt batch's gdn_step timed (1,024 and 4,096 rows), random inputs
        for (int rows : {1024, 4096}) {
            std::mt19937 rng(11);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            auto dev = [&](size_t n, float scale, float add) {
                std::vector<float> v(n);
                for (auto& x : v) x = nd(rng) * scale + add;
                float* d = sycl::malloc_device<float>(n, q);
                q.memcpy(d, v.data(), n * 4).wait();
                return d;
            };
            float *dq = dev(rn * rows, 1, 0), *da = dev(size_t(rows) * n_head, 1, 0), *db = dev(size_t(rows) * n_head, 1, 0),
                  *ddt = dev(n_head, 0.5f, 0), *dA = dev(n_head, 0.1f, -0.7f), *ds = dev(size_t(n_head) * dim * dim, 0.05f, 0),
                  *dz = dev(d_inner * rows, 1, 0), *don = dev(dim, 0.1f, 1), *dout = dev(d_inner * rows, 0, 0);
            for (int w = 0; w < 2; ++w) strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
            q.wait();
            const int reps = 5;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) strata::poly::gdn_step(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
            q.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("gdn bench: %d rows, %.3f ms a call\n", rows, ms);
            for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        }
    }
    return fails ? 1 : 0;
}
