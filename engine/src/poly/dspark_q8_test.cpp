#include "dspark_q8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

uint16_t make_fp16(float f) {
    // Simple exact helper for powers of two / small test scales
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (f == 0.0f) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (uint32_t(exp + 15) << 10) | (mant >> 13));
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint8_t> make_q8_0_row(size_t n_in, float scale, int8_t base_q) {
    const size_t nb = n_in / 32;
    std::vector<uint8_t> buf(nb * 34, 0);
    const uint16_t dh = make_fp16(scale);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* blk = buf.data() + b * 34;
        std::memcpy(blk, &dh, 2);
        for (size_t j = 0; j < 32; ++j) {
            const int v = int(base_q) + int((b + j) % 7) - 3;
            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(v));
        }
    }
    return buf;
}

void test_mask_embd_q8_0_to_f32() {
    // Matches ISTA-DASLab dspark-Inkling-2-Mini-Q8_0.gguf: mask_embd.weight [2304, 7] Q8_0
    constexpr size_t E = 2304, rows = 7;
    std::vector<uint8_t> raw;
    for (size_t r = 0; r < rows; ++r) {
        auto row = make_q8_0_row(E, 0.25f, static_cast<int8_t>(r * 5 - 10));
        raw.insert(raw.end(), row.begin(), row.end());
    }
    const std::vector<float> f = dequant_q8_0_to_f32(raw.data(), E * rows);
    CHECK(f.size() == E * rows);
    for (size_t r = 0; r < rows; ++r) {
        const int8_t base_q = static_cast<int8_t>(r * 5 - 10);
        const float expected0 = 0.25f * float(int(base_q) - 3);
        const float expected1 = 0.25f * float(int(base_q) - 2);
        CHECK(std::fabs(f[r * E + 0] - expected0) < 1e-6f);
        CHECK(std::fabs(f[r * E + 1] - expected1) < 1e-6f);
    }
}

void test_markov_w1_q8_0_to_bf16_padded() {
    // Matches markov_w1.weight [R=256, V_src=3] padded to V=5
    constexpr uint64_t R = 256, v_src = 3, V = 5;
    std::vector<uint8_t> raw;
    for (uint64_t r = 0; r < v_src; ++r) {
        auto row = make_q8_0_row(R, 0.5f, static_cast<int8_t>(r * 4));
        raw.insert(raw.end(), row.begin(), row.end());
    }
    const std::vector<uint16_t> bf = dequant_q8_0_to_bf16(raw.data(), R, v_src, V);
    CHECK(bf.size() == V * R);
    // Check row 1 first element: 0.5 * (4 - 3) = 0.5
    CHECK(std::fabs(bf16_to_f32(bf[1 * R + 0]) - 0.5f) < 1e-5f);
    // Check padded rows 3 and 4 are exact zeros
    for (uint64_t r = v_src; r < V; ++r)
        for (uint64_t c = 0; c < R; ++c) CHECK(bf[r * R + c] == 0);
}

void test_joint_proj_q8_0_split_to_bf16() {
    // Smaller dimensions with same layout [2*R + 2*E, 3*R]
    constexpr uint64_t R = 32, E = 64;
    const uint64_t in = 2 * R + 2 * E;
    const uint64_t rows = 3 * R;
    std::vector<uint8_t> raw;
    for (uint64_t o = 0; o < rows; ++o) {
        auto row = make_q8_0_row(in, 0.125f, static_cast<int8_t>((o % 11) - 5));
        raw.insert(raw.end(), row.begin(), row.end());
    }
    std::vector<uint16_t> sp, h, c;
    split_joint_proj_q8_0_to_bf16(raw.data(), R, E, sp, h, c);
    CHECK(sp.size() == rows * 2 * R);
    CHECK(h.size() == rows * E);
    CHECK(c.size() == rows * E);

    // Compare against full-row dequant for row 2
    const auto full = dequant_q8_0_to_bf16(raw.data(), in, rows);
    for (uint64_t j = 0; j < 2 * R; ++j) CHECK(sp[2 * 2 * R + j] == full[2 * in + j]);
    for (uint64_t j = 0; j < E; ++j) CHECK(h[2 * E + j] == full[2 * in + 2 * R + j]);
    for (uint64_t j = 0; j < E; ++j) CHECK(c[2 * E + j] == full[2 * in + 2 * R + E + j]);
}

void test_markov_w2_q8_0_zero_copy_padded() {
    constexpr uint64_t R = 256, v_src = 4, V = 6;
    const size_t row_bytes = (R / 32) * 34;
    std::vector<uint8_t> raw;
    for (uint64_t r = 0; r < v_src; ++r) {
        auto row = make_q8_0_row(R, 0.25f, static_cast<int8_t>(r));
        raw.insert(raw.end(), row.begin(), row.end());
    }
    const std::vector<uint8_t> padded = copy_q8_0_padded(raw.data(), R, v_src, V);
    CHECK(padded.size() == V * row_bytes);
    CHECK(std::memcmp(padded.data(), raw.data(), raw.size()) == 0);
    for (size_t i = v_src * row_bytes; i < padded.size(); ++i) CHECK(padded[i] == 0);
}

void test_fp16_edge_cases() {
    CHECK(dspark_fp16_to_f32(0x0000u) == 0.0f);
    CHECK(dspark_fp16_to_f32(0x3C00u) == 1.0f);
    CHECK(dspark_fp16_to_f32(0xBC00u) == -1.0f);
    CHECK(std::fabs(dspark_fp16_to_f32(0x0001u) - 5.960464477539063e-8f) < 1e-12f);  // smallest subnormal
    CHECK(std::isinf(dspark_fp16_to_f32(0x7C00u)));
    CHECK(std::isnan(dspark_fp16_to_f32(0x7E00u)));
}

}  // namespace

int main() {
    test_mask_embd_q8_0_to_f32();
    test_markov_w1_q8_0_to_bf16_padded();
    test_joint_proj_q8_0_split_to_bf16();
    test_markov_w2_q8_0_zero_copy_padded();
    test_fp16_edge_cases();
    if (failed) {
        std::fprintf(stderr, "poly_dspark_q8_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_dspark_q8_test: ok\n");
    return 0;
}
