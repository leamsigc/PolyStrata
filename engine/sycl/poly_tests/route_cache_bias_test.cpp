// engine/sycl/poly_tests/route_cache_bias_test.cpp - route_rows() with gate 4 (--cache-bias, kGateSoftmaxLogitAdd)
// against Engine::route_cached()'s host math: the pick on the scores plus the bias (the lower expert first among
// equal ones), the weights a softmax over the chosen experts' scores without the bias.  Host code over poly_compat,
// as route_test.cu is.  Needs the GPU.
#include "strata/poly/kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace strata::poly;
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 2.f);
    int bad_ids = 0, bad_w = 0, total = 0;
    double worst = 0;
    for (int ne : {128, 256, 512}) for (int nu : {8, 10}) for (float bv : {0.f, 0.5f, 3.f}) {
        const int rows = 64;
        std::vector<float> lg((size_t) rows * ne), bias(ne);
        for (auto& v : lg) v = nd(rng);
        for (int e = 0; e < ne; ++e) bias[e] = (rng() % 3 == 0) ? bv : 0.f;   // a third of the experts "in VRAM"
        for (int t = 0; t < 4; ++t) lg[(size_t) t * ne + 5] = lg[(size_t) t * ne + 9];   // equal scores
        float *d_lg, *d_b, *d_w; int32_t* d_ids;
        cudaMalloc((void**) &d_lg, lg.size() * 4); cudaMalloc((void**) &d_b, ne * 4);
        cudaMalloc((void**) &d_w, (size_t) rows * nu * 4); cudaMalloc((void**) &d_ids, (size_t) rows * nu * 4);
        cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(d_b, bias.data(), ne * 4, cudaMemcpyHostToDevice);
        route_rows(d_lg, ne, nu, rows, kGateSoftmaxLogitAdd, 1.f, d_b, nullptr, true, 0.f, d_ids, d_w, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> w((size_t) rows * nu); std::vector<int32_t> ids((size_t) rows * nu);
        cudaMemcpy(w.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ids.data(), d_ids, ids.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < rows; ++t) {
            const float* x = lg.data() + (size_t) t * ne;
            std::vector<char> used(ne, 0); std::vector<int> hid(nu); std::vector<float> hw(nu);
            for (int k = 0; k < nu; ++k) {
                int best = -1;
                for (int e = 0; e < ne; ++e) if (!used[e] && (best < 0 || x[e] + bias[e] > x[best] + bias[best])) best = e;
                used[best] = 1; hid[k] = best;
            }
            float mx = x[hid[0]], sum = 0.f;
            for (int k = 1; k < nu; ++k) mx = std::max(mx, x[hid[k]]);
            for (int k = 0; k < nu; ++k) sum += hw[k] = std::exp(x[hid[k]] - mx);
            for (int k = 0; k < nu; ++k) {
                hw[k] /= sum; ++total;
                if (ids[(size_t) t * nu + k] != hid[k]) { ++bad_ids; continue; }
                const double r = std::fabs(w[(size_t) t * nu + k] - hw[k]) / std::max(1e-30f, std::fabs(hw[k]));
                worst = std::max(worst, r);
                if (r > 1e-5) ++bad_w;
            }
        }
        cudaFree(d_lg); cudaFree(d_b); cudaFree(d_w); cudaFree(d_ids);
    }
    std::printf("gate 4: %d picks, %d ids differ, %d weights past 1e-5 relative (worst %.2g): %s\n", total, bad_ids, bad_w,
                worst, bad_ids == 0 && bad_w == 0 ? "ok" : "FAIL");
    return bad_ids == 0 && bad_w == 0 ? 0 : 1;
}
