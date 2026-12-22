// engine/sycl/poly_tests/gdn_sig_test.cpp - Qwen4's gdn_step_sigmoid() at its shape (heads of 128, 32 value heads, 16
// key heads): the token-by-token update with several columns a sub-group (state_reg_cols, STRATA_SYCL_Q4_GDN_COLS=2,
// 4 or 8) against one column a sub-group (state_reg), bit for bit: the outputs and the state after 1, 7, 200 and 1,024
// tokens of random inputs.  GDN_SIG_BENCH=1 also times state_reg and four columns at 1,024 and 4,096 tokens.  Needs
// the GPU.
#include "strata/poly/kernels.hpp"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace strata::gpu { sycl::queue& sycl_queue(void*); }
namespace strata::poly { void q4_gdn_cols_force(int v); }

int main() {
    sycl::queue& q = strata::gpu::sycl_queue(nullptr);
    const int dim = 128, n_head = 32, k_heads = 16;
    const float eps = 1e-6f;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, rn = 2 * keys + d_inner;
    int fails = 0;
    struct In { std::vector<float> qkv, alpha, beta, dt, a, st, z, on; };
    auto make = [&](int rows, unsigned seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        In in{std::vector<float>(rn * rows), std::vector<float>(size_t(rows) * n_head), std::vector<float>(size_t(rows) * n_head),
              std::vector<float>(n_head), std::vector<float>(n_head), std::vector<float>(size_t(n_head) * dim * dim),
              std::vector<float>(d_inner * rows), std::vector<float>(dim)};
        for (auto& v : in.qkv) v = nd(rng);
        for (auto& v : in.alpha) v = nd(rng);
        for (auto& v : in.beta) v = nd(rng);
        for (auto& v : in.dt) v = ud(rng) * 2 - 1;
        for (auto& v : in.a) v = -(0.2f + ud(rng));
        for (auto& v : in.st) v = nd(rng) * 0.05f;
        for (auto& v : in.z) v = nd(rng);
        for (auto& v : in.on) v = 0.5f + ud(rng);
        return in;
    };
    auto up = [&](const std::vector<float>& v) {
        float* d = sycl::malloc_device<float>(v.size(), q);
        q.memcpy(d, v.data(), v.size() * 4).wait();
        return d;
    };
    // one gdn_step_sigmoid() with `cols` (0 = state_reg) on fresh copies of `in`: the outputs, then the state
    auto run = [&](const In& in, int rows, int cols) {
        strata::poly::q4_gdn_cols_force(cols);
        float *dq = up(in.qkv), *da = up(in.alpha), *db = up(in.beta), *ddt = up(in.dt), *dA = up(in.a), *ds = up(in.st),
              *dz = up(in.z), *don = up(in.on);
        float* dout = sycl::malloc_device<float>(d_inner * rows, q);
        strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
        std::vector<float> r(d_inner * rows + in.st.size());
        q.memcpy(r.data(), dout, d_inner * rows * 4).wait();
        q.memcpy(r.data() + d_inner * rows, ds, in.st.size() * 4).wait();
        for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        return r;
    };
    for (int rows : {1, 7, 200, 1024}) {
        const In in = make(rows, 5 + rows);
        const std::vector<float> ref = run(in, rows, 0);
        for (int cols : {2, 4, 8}) {
            const std::vector<float> got = run(in, rows, cols);
            size_t diff = 0;
            for (size_t i = 0; i < ref.size(); ++i) diff += std::memcmp(&ref[i], &got[i], 4) != 0;
            std::printf("rows %4d, %d columns a sub-group: %zu of %zu floats differ from state_reg %s\n", rows, cols, diff,
                        ref.size(), diff ? "FAIL" : "ok");
            fails += diff != 0;
        }
    }
    if (std::getenv("GDN_SIG_BENCH")) {
        for (int rows : {1024, 4096}) {
            const In in = make(rows, 11);
            float *dq = up(in.qkv), *da = up(in.alpha), *db = up(in.beta), *ddt = up(in.dt), *dA = up(in.a),
                  *ds = up(in.st), *dz = up(in.z), *don = up(in.on);
            float* dout = sycl::malloc_device<float>(d_inner * rows, q);
            for (int cols : {0, 4, 0}) {
                strata::poly::q4_gdn_cols_force(cols);
                for (int w = 0; w < 2; ++w)
                    strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
                q.wait();
                const int reps = 5;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i)
                    strata::poly::gdn_step_sigmoid(dq, da, db, ddt, dA, ds, dz, don, dout, dim, n_head, k_heads, rows, eps, nullptr);
                q.wait();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("gdn_sig bench: %d rows, %d columns a sub-group: %.3f ms a call\n", rows, cols, ms);
            }
            for (float* p : {dq, da, db, ddt, dA, ds, dz, don, dout}) sycl::free(p, q);
        }
    }
    strata::poly::q4_gdn_cols_force(-1);
    return fails ? 1 : 0;
}
