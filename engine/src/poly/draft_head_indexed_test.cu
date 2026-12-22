// Indexed draft logits against native MMVQ / floating GEMV on an independently gathered matrix.
// --bench HEAD.q6_k draft_vocab.bin uses the raw 248320 x 2048 GGUF tensor payload.
#include "draft_head_q4.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace strata::poly;
namespace kernels = strata::kernels;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <typename T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

void run(int type, int width, const char* head_file, const char* vocab_file, cudaStream_t st) {
    constexpr int max_cols = 8;
    const int full = head_file ? 248320 : 271;
    const bool floating = type == 0 || type == 1 || type == 30;
    const size_t rb = floating ? width * (type == 0 ? 4 : 2) : kernels::native_mmvq_weight_bytes(type, width, 1);
    std::vector<uint8_t> weights(size_t(full) * rb);
    std::mt19937 rng(109);
    std::vector<int32_t> ids;
    if (head_file) {
        std::ifstream f(head_file, std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(weights.data()), weights.size()) || f.peek() != EOF)
            throw std::runtime_error("invalid raw Q6_K head file");
        std::string err;
        if (!load_draft_vocab_file(vocab_file, full, ids, err)) throw std::runtime_error(err);
    } else {
        ids.resize(full);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize(133);
        for (auto& b : weights) b = static_cast<uint8_t>(rng());
        if (floating) {
            for (int i = 0; i < full * width; ++i) {
                const float v = std::uniform_real_distribution<float>(-1, 1)(rng);
                if (type == 0) std::memcpy(weights.data() + 4 * i, &v, 4);
                else {
                    uint32_t bits;
                    std::memcpy(&bits, &v, 4);
                    const uint16_t h = type == 1 ? __half_as_ushort(__float2half(v)) : uint16_t(bits >> 16);
                    std::memcpy(weights.data() + 2 * i, &h, 2);
                }
            }
        } else {
            const int block = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
            for (size_t i = 0; i < weights.size(); i += block) {
                // Keep the block multipliers finite and vary both scale and offset.
                for (int j = 0; j < (type == 12 || type == 13 ? 2 : 1); ++j) {
                    const auto h = __float2half(std::uniform_real_distribution<float>(0.0002f, 0.015f)(rng));
                    std::memcpy(weights.data() + i + (type == 14 ? 208 : 2 * j), &h, 2);
                }
            }
        }
    }
    const int count = (int)ids.size();
    Buffer<uint8_t> w(weights.size()), gathered(count * rb), xq(max_cols * kernels::native_q8_1_bytes(width));
    Buffer<int32_t> map(count);
    Buffer<float> x(max_cols * width), ref(size_t(max_cols) * full), indexed(size_t(max_cols) * count);
    check(cudaMemcpyAsync(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(map.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    q4_draft_head_gather_rows(w.p, rb, map.p, count, gathered.p, st);
    std::vector<float> acts(max_cols * width);
    for (float& f : acts) f = std::normal_distribution<float>()(rng);
    check(cudaMemcpyAsync(x.p, acts.data(), acts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    kernels::native_quantize_q8_1(x.p, xq.p, width, max_cols, st);
    Buffer<float> half_ref(type == 1 ? size_t(count) * width : 1);
    if (type == 1) {
        std::vector<float> decoded(size_t(count) * width);
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < width; ++j) {
                __half h;
                std::memcpy(&h, weights.data() + ids[i] * rb + 2 * j, 2);
                decoded[size_t(i) * width + j] = __half2float(h);
            }
        check(cudaMemcpyAsync(half_ref.p, decoded.data(), decoded.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaStreamSynchronize(st));
    }
    for (int m = 1; m <= max_cols; ++m) {
        if (head_file && m != 1 && m != 2 && m != 4 && m != 8) continue;
        const auto launch = [&](int mode) {
            if (mode == 2) {
                q4_draft_head_indexed_gemv(w.p, type, map.p, x.p, xq.p, indexed.p, width, count, m, st);
                return;
            }
            const void* matrix = mode == 1 ? gathered.p : w.p;
            const int rows = mode == 3 ? 131072 : mode == 0 ? full : count;
            if (!floating) kernels::native_mmvq(type, matrix, xq.p, ref.p, width, rows, m, st);
            else if (type == 30) gemv_bf16(static_cast<const uint16_t*>(matrix), x.p, ref.p, width, rows, rows, m, st);
            else gemv_f32(type == 1 ? half_ref.p : static_cast<const float*>(matrix), x.p, ref.p, width, rows, rows, m, st);
        };
        launch(1);
        check(cudaStreamSynchronize(st));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch(2);
        check(cudaStreamEndCapture(st, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, st));
        check(cudaStreamSynchronize(st));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        std::vector<float> a(size_t(count) * m), b(a.size());
        check(cudaMemcpy(a.data(), ref.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), indexed.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
            const auto first = std::mismatch(a.begin(), a.end(), b.begin(), [](float left, float right) {
                return std::memcmp(&left, &right, sizeof(float)) == 0;
            });
            std::fprintf(stderr, "bit mismatch type=%d width=%d m=%d index=%zu gathered=%a indexed=%a\n",
                         type, width, m, size_t(first.first - a.begin()), *first.first, *first.second);
            throw std::runtime_error("indexed/gathered parity");
        }
        if (head_file) {
            cudaEvent_t begin, end;
            check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
            std::array<std::vector<float>, 4> times;
            for (int r = 0; r < 16; ++r) {
                for (int j = 0; j < 4; ++j) {
                    const int mode = (r + j) % 4;
                    check(cudaEventRecord(begin, st));
                    for (int i = 0; i < 8; ++i) launch(mode);
                    check(cudaEventRecord(end, st)); check(cudaEventSynchronize(end));
                    float ms;
                    check(cudaEventElapsedTime(&ms, begin, end));
                    if (r) times[mode].push_back(ms / 8);
                }
            }
            check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
            for (auto& t : times) std::sort(t.begin(), t.end());
            std::printf("Q6_K m=%d median_ms full=%.6f gathered=%.6f indexed=%.6f prefix=%.6f\n",
                        m, times[0][7], times[1][7], times[2][7], times[3][7]);
        }
    }
    std::vector<uint8_t> after(weights.size());
    check(cudaMemcpy(after.data(), w.p, after.size(), cudaMemcpyDeviceToHost));
    if (after != weights) throw std::runtime_error("target weight bytes changed");
    std::printf("PASS type=%d width=%d indexed logits, graph replay and source bytes\n", type, width);
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    try {
        cudaStream_t st;
        check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        kernels::native_mmvq_set_b6_rows(2);  // Qwen4 CUDA default
        if (argc == 1) {
            for (int type : {14, 8, 12, 13, 30, 1, 0}) {
                run(type, 2048, nullptr, nullptr, st);
                run(type, 768, nullptr, nullptr, st);
            }
        } else if (argc == 4 && std::string(argv[1]) == "--bench") run(14, 2048, argv[2], argv[3], st);
        else throw std::runtime_error("usage: poly_draft_head_indexed_test [--bench HEAD.q6_k draft_vocab.bin]");
        check(cudaStreamDestroy(st));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
