// src/poly/save_extra_only_test.cpp - unit tests for Engine::save_extra_only() and Engine::burst_needs_extra():
//   1. Base Engine guard: extra_bytes() == 0 is a no-op with burst_needs_extra() == false; extra_bytes() > 0 without
//      a save_extra_only() override throws std::logic_error and conservatively returns burst_needs_extra() == true.
//   2. DeepSeek4, Glm5Next, and Inkling2 GPU round-trip: save_extra_only() matches save_layer()/save_slots()
//      byte-for-byte across unwrapped and wrapped positions, load_extra() restores exact active rows after poisoning,
//      and burst_needs_extra() respects ring disjointness (plus BasinKV rollback safety on Inkling2).
//   3. Flint, Gemma4, Kolibri1, Spark25 (and Laguna on CUDA/HIP) burst_needs_extra() boundary behavior.
//   4. Real Engine::burst_window() + Engine::burst_keep() zero-copy skip vs save/restore dispatch.
//
// Exit 0: all checks passed; 77: no GPU device available.
#include "deepseek4.hpp"
#include "engine.hpp"
#include "flint.hpp"
#include "gemma4.hpp"
#include "glm5next.hpp"
#include "inkling2.hpp"
#include "kolibri1.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "laguna.hpp"
#endif
#include "spark25.hpp"
#include "swa_ring_watermark.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond, msg)                                                                                            \
    do {                                                                                                            \
        if (!(cond)) {                                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                                  \
            throw std::runtime_error(msg);                                                                          \
        }                                                                                                           \
        ++g_checks;                                                                                                 \
    } while (0)

void ck_gpu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit DevBuf(size_t n) : bytes(n) { ck_gpu(cudaMalloc(&ptr, std::max<size_t>(n, 256)), "cudaMalloc"); }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const void* src, size_t n, cudaStream_t st) {
        ck_gpu(cudaMemcpyAsync(ptr, src, n, cudaMemcpyHostToDevice, st), "upload");
        ck_gpu(cudaStreamSynchronize(st), "upload sync");
    }
    void download(void* dst, size_t n, cudaStream_t st) const {
        ck_gpu(cudaMemcpyAsync(dst, ptr, n, cudaMemcpyDeviceToHost, st), "download");
        ck_gpu(cudaStreamSynchronize(st), "download sync");
    }
    void poison(uint8_t byte, cudaStream_t st) {
        std::vector<uint8_t> fill(bytes, byte);
        upload(fill.data(), bytes, st);
    }
};

std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        uint8_t b = (uint8_t) (x & 0xffu);
        if (b == 0x00u || b == 0xa5u) b ^= 0x5au;
        out[i] = b;
    }
    return out;
}

class DummyZeroExtra : public strata::poly::Engine {
public:
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}

protected:
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(strata::poly::Layer&, int, int) override {}
    void layer_tail(strata::poly::Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const strata::poly::Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}
};

class DummyUnoverriddenExtra final : public DummyZeroExtra {
public:
    size_t extra_bytes() const override { return 64; }
};

class BurstSpyEngine final : public DummyZeroExtra {
public:
    size_t spy_extra_bytes = 64;
    bool spy_needs_extra = false;
    mutable int last_needs_t = -1;
    int save_calls = 0;
    int restore_calls = 0;
    int rollback_calls = 0;
    int64_t last_restore_pos = -1;
    std::vector<uint8_t> saved_payload;
    std::vector<uint8_t> restored_payload;

protected:
    size_t extra_bytes() const override { return spy_extra_bytes; }
    bool burst_needs_extra(int t) const override {
        last_needs_t = t;
        return spy_needs_extra;
    }
    void save_extra_only(uint8_t* dst) override {
        ++save_calls;
        if (!saved_payload.empty()) std::memcpy(dst, saved_payload.data(), spy_extra_bytes);
    }
    void restore_extra_only(const uint8_t* src, int64_t pos) override {
        ++restore_calls;
        last_restore_pos = pos;
        restored_payload.assign(src, src + spy_extra_bytes);
    }
    void on_burst_rollback() override { ++rollback_calls; }
};

}  // namespace

namespace strata::poly {

struct SaveExtraOnlyTestAccess {
    struct StreamScope {
        Engine& eng;
        cudaStream_t st = nullptr;

        explicit StreamScope(Engine& e) : eng(e) {
            ck_gpu(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
            eng.st_ = st;
        }
        ~StreamScope() {
            if (st) {
                cudaStreamSynchronize(st);
                eng.st_ = nullptr;
                cudaStreamDestroy(st);
            }
        }
        StreamScope(const StreamScope&) = delete;
        StreamScope& operator=(const StreamScope&) = delete;
    };

    static void test_base_guard() {
        DummyZeroExtra zero;
        uint8_t buf[64] = {};
        CHECK(zero.extra_bytes() == 0, "base: DummyZeroExtra extra_bytes() == 0");
        CHECK(!zero.burst_needs_extra(4), "base: extra_bytes()==0 -> burst_needs_extra(4) == false");
        CHECK(!zero.burst_needs_extra(0), "base: extra_bytes()==0 -> burst_needs_extra(0) == false");
        zero.save_extra_only(nullptr);
        zero.save_extra_only(buf);

        DummyUnoverriddenExtra missing;
        CHECK(missing.extra_bytes() == 64, "base: DummyUnoverriddenExtra extra_bytes() == 64");
        CHECK(missing.burst_needs_extra(4), "base: conservative default burst_needs_extra(4) == true");
        CHECK(missing.burst_needs_extra(1), "base: conservative default burst_needs_extra(1) == true");
        bool threw_logic = false;
        try {
            missing.save_extra_only(buf);
        } catch (const std::logic_error& ex) {
            threw_logic = std::string(ex.what()).find("save_extra_only") != std::string::npos;
        }
        CHECK(threw_logic, "base: unoverridden save_extra_only() with extra_bytes()>0 throws std::logic_error");
    }

    static void test_deepseek4() {
        DeepSeek4 ds;
        StreamScope ss(ds);

        ds.head_dim_ = 8;
        ds.idx_dim_ = 4;
        ds.window_ = 4;
        ds.raw_ring_ = 8;   // raw slack = 4
        ds.state_n_ = 0;

        const size_t raw_row = (size_t) ds.head_dim_ * sizeof(uint16_t);
        const size_t raw_bytes = (size_t) ds.raw_ring_ * raw_row;

        // Block 0: ratio=0 (raw window only)
        // Block 1: ratio=4 (keep=7, ring=10, slack=3, comp + idx)
        // Block 2: raw=nullptr (other card's layer, skipped)
        // Block 3: ratio=8 (keep=7, ring=9, slack=2, comp only)
        ds.blocks_.resize(4);

        DevBuf d_raw0(raw_bytes);
        ds.blocks_[0].ratio = 0;
        ds.blocks_[0].raw = (uint16_t*) d_raw0.ptr;

        const int b1_ring = 10;
        const int b1_comp_w = 16;
        const int b1_idx_w = 8;
        DevBuf d_raw1(raw_bytes);
        DevBuf d_c1_kv((size_t) b1_ring * b1_comp_w * sizeof(float));
        DevBuf d_c1_sc((size_t) b1_ring * b1_comp_w * sizeof(float));
        DevBuf d_i1_kv((size_t) b1_ring * b1_idx_w * sizeof(float));
        DevBuf d_i1_sc((size_t) b1_ring * b1_idx_w * sizeof(float));
        ds.blocks_[1].ratio = 4;
        ds.blocks_[1].ring = b1_ring;
        ds.blocks_[1].raw = (uint16_t*) d_raw1.ptr;
        ds.blocks_[1].comp.dim = 8;
        ds.blocks_[1].comp.width = b1_comp_w;
        ds.blocks_[1].comp.kv = (float*) d_c1_kv.ptr;
        ds.blocks_[1].comp.score = (float*) d_c1_sc.ptr;
        ds.blocks_[1].idx.dim = 4;
        ds.blocks_[1].idx.width = b1_idx_w;
        ds.blocks_[1].idx.kv = (float*) d_i1_kv.ptr;
        ds.blocks_[1].idx.score = (float*) d_i1_sc.ptr;

        // Block 2 stays !raw (nullptr)

        const int b3_ring = 9;
        const int b3_comp_w = 8;
        DevBuf d_raw3(raw_bytes);
        DevBuf d_c3_kv((size_t) b3_ring * b3_comp_w * sizeof(float));
        DevBuf d_c3_sc((size_t) b3_ring * b3_comp_w * sizeof(float));
        ds.blocks_[3].ratio = 8;
        ds.blocks_[3].ring = b3_ring;
        ds.blocks_[3].raw = (uint16_t*) d_raw3.ptr;
        ds.blocks_[3].comp.dim = 8;
        ds.blocks_[3].comp.width = b3_comp_w;
        ds.blocks_[3].comp.kv = (float*) d_c3_kv.ptr;
        ds.blocks_[3].comp.score = (float*) d_c3_sc.ptr;

        const size_t eb = ds.extra_bytes();
        CHECK(eb > 0, "deepseek4: extra_bytes() > 0");

        const auto verify_ring_restore = [](const std::vector<uint8_t>& orig, const std::vector<uint8_t>& got,
                                            int64_t pos, int keep, int ring, size_t row_bytes, const char* label) {
            std::vector<uint8_t> active((size_t) ring, 0);
            for (int64_t p = std::max<int64_t>(0, pos - keep); p < pos; ++p) active[(size_t) (p % ring)] = 1;
            for (int r = 0; r < ring; ++r) {
                const size_t off = (size_t) r * row_bytes;
                if (active[(size_t) r]) {
                    CHECK(std::memcmp(got.data() + off, orig.data() + off, row_bytes) == 0, label);
                } else {
                    for (size_t j = 0; j < row_bytes; ++j) {
                        CHECK(got[off + j] == 0xa5u, label);
                    }
                }
            }
        };

        const int64_t positions[] = {0, 3, 6, 15, 16};
        for (int pi = 0; pi < 5; ++pi) {
            const int64_t pos = positions[pi];
            const uint32_t s = (uint32_t) (pi + 1) * 100u;
            const auto h_raw0 = make_pattern(raw_bytes, s + 1);
            const auto h_raw1 = make_pattern(raw_bytes, s + 2);
            const auto h_c1_kv = make_pattern(d_c1_kv.bytes, s + 3);
            const auto h_c1_sc = make_pattern(d_c1_sc.bytes, s + 4);
            const auto h_i1_kv = make_pattern(d_i1_kv.bytes, s + 5);
            const auto h_i1_sc = make_pattern(d_i1_sc.bytes, s + 6);
            const auto h_raw3 = make_pattern(raw_bytes, s + 7);
            const auto h_c3_kv = make_pattern(d_c3_kv.bytes, s + 8);
            const auto h_c3_sc = make_pattern(d_c3_sc.bytes, s + 9);

            d_raw0.upload(h_raw0.data(), h_raw0.size(), ss.st);
            d_raw1.upload(h_raw1.data(), h_raw1.size(), ss.st);
            d_c1_kv.upload(h_c1_kv.data(), h_c1_kv.size(), ss.st);
            d_c1_sc.upload(h_c1_sc.data(), h_c1_sc.size(), ss.st);
            d_i1_kv.upload(h_i1_kv.data(), h_i1_kv.size(), ss.st);
            d_i1_sc.upload(h_i1_sc.data(), h_i1_sc.size(), ss.st);
            d_raw3.upload(h_raw3.data(), h_raw3.size(), ss.st);
            d_c3_kv.upload(h_c3_kv.data(), h_c3_kv.size(), ss.st);
            d_c3_sc.upload(h_c3_sc.data(), h_c3_sc.size(), ss.st);

            ds.pos_ = pos;
            std::vector<uint8_t> extra_only(eb, 0xccu);
            ds.save_extra_only(extra_only.data());

            std::vector<uint8_t> via_layers(eb, 0xddu);
            for (int il = 0; il < 4; ++il) ds.save_layer(il, pos, via_layers.data());
            ck_gpu(cudaStreamSynchronize(ss.st), "deepseek4 save_layer sync");

            CHECK(extra_only == via_layers, "deepseek4: save_extra_only() matches save_layer() byte-for-byte");

            // Poison all GPU rings, then restore with load_extra().
            d_raw0.poison(0xa5u, ss.st);
            d_raw1.poison(0xa5u, ss.st);
            d_c1_kv.poison(0xa5u, ss.st);
            d_c1_sc.poison(0xa5u, ss.st);
            d_i1_kv.poison(0xa5u, ss.st);
            d_i1_sc.poison(0xa5u, ss.st);
            d_raw3.poison(0xa5u, ss.st);
            d_c3_kv.poison(0xa5u, ss.st);
            d_c3_sc.poison(0xa5u, ss.st);

            ds.load_extra(extra_only.data(), pos);

            std::vector<uint8_t> out_raw0(raw_bytes), out_raw1(raw_bytes), out_raw3(raw_bytes);
            std::vector<uint8_t> out_c1_kv(d_c1_kv.bytes), out_c1_sc(d_c1_sc.bytes);
            std::vector<uint8_t> out_i1_kv(d_i1_kv.bytes), out_i1_sc(d_i1_sc.bytes);
            std::vector<uint8_t> out_c3_kv(d_c3_kv.bytes), out_c3_sc(d_c3_sc.bytes);
            d_raw0.download(out_raw0.data(), out_raw0.size(), ss.st);
            d_raw1.download(out_raw1.data(), out_raw1.size(), ss.st);
            d_c1_kv.download(out_c1_kv.data(), out_c1_kv.size(), ss.st);
            d_c1_sc.download(out_c1_sc.data(), out_c1_sc.size(), ss.st);
            d_i1_kv.download(out_i1_kv.data(), out_i1_kv.size(), ss.st);
            d_i1_sc.download(out_i1_sc.data(), out_i1_sc.size(), ss.st);
            d_raw3.download(out_raw3.data(), out_raw3.size(), ss.st);
            d_c3_kv.download(out_c3_kv.data(), out_c3_kv.size(), ss.st);
            d_c3_sc.download(out_c3_sc.data(), out_c3_sc.size(), ss.st);

            verify_ring_restore(h_raw0, out_raw0, pos, ds.window_, ds.raw_ring_, raw_row,
                                "deepseek4: block 0 raw ring exact restore");
            verify_ring_restore(h_raw1, out_raw1, pos, ds.window_, ds.raw_ring_, raw_row,
                                "deepseek4: block 1 raw ring exact restore");
            verify_ring_restore(h_c1_kv, out_c1_kv, pos, 7, b1_ring, (size_t) b1_comp_w * sizeof(float),
                                "deepseek4: block 1 comp kv ring exact restore");
            verify_ring_restore(h_c1_sc, out_c1_sc, pos, 7, b1_ring, (size_t) b1_comp_w * sizeof(float),
                                "deepseek4: block 1 comp score ring exact restore");
            verify_ring_restore(h_i1_kv, out_i1_kv, pos, 7, b1_ring, (size_t) b1_idx_w * sizeof(float),
                                "deepseek4: block 1 idx kv ring exact restore");
            verify_ring_restore(h_i1_sc, out_i1_sc, pos, 7, b1_ring, (size_t) b1_idx_w * sizeof(float),
                                "deepseek4: block 1 idx score ring exact restore");
            verify_ring_restore(h_raw3, out_raw3, pos, ds.window_, ds.raw_ring_, raw_row,
                                "deepseek4: block 3 raw ring exact restore");
            verify_ring_restore(h_c3_kv, out_c3_kv, pos, 7, b3_ring, (size_t) b3_comp_w * sizeof(float),
                                "deepseek4: block 3 comp kv ring exact restore");
            verify_ring_restore(h_c3_sc, out_c3_sc, pos, 7, b3_ring, (size_t) b3_comp_w * sizeof(float),
                                "deepseek4: block 3 comp score ring exact restore");
        }

        // burst_needs_extra() boundaries:
        // raw_ring_=8, window_=4 (slack=4); block1 ring=10, keep=7 (slack=3); block3 ring=9, keep=7 (slack=2).
        ds.pos_ = 20;
        CHECK(!ds.burst_needs_extra(0), "deepseek4: t==0 -> false");
        CHECK(!ds.burst_needs_extra(2), "deepseek4: t==2 <= min slack 2 -> false");
        CHECK(ds.burst_needs_extra(3), "deepseek4: t==3 > block3 slack 2 -> true");

        // Widen compressor rings so raw_ring_ slack (4) is the tightest constraint.
        ds.blocks_[1].ring = 13;
        ds.blocks_[3].ring = 13;
        CHECK(!ds.burst_needs_extra(4), "deepseek4: t==4 <= raw slack 4 -> false");
        CHECK(ds.burst_needs_extra(5), "deepseek4: t==5 > raw slack 4 -> true");

        ds.pos_ = 3;   // pos + 5 == 8 <= raw_ring_ (unwrapped)
        CHECK(!ds.burst_needs_extra(5), "deepseek4: unwrapped pos+t<=raw_ring_ -> false");
        ds.pos_ = 4;   // pos + 5 == 9 > raw_ring_ (wraps)
        CHECK(ds.burst_needs_extra(5), "deepseek4: wrapped pos+t>raw_ring_ with t>slack -> true");

        // extra_bytes() == 0 -> always false.
        for (auto& b : ds.blocks_) b.raw = nullptr;
        CHECK(ds.extra_bytes() == 0, "deepseek4: all !raw -> extra_bytes()==0");
        CHECK(!ds.burst_needs_extra(100), "deepseek4: extra_bytes()==0 -> burst_needs_extra()==false");
    }

    static void test_glm5next() {
        Glm5Next glm;
        StreamScope ss(glm);

        glm.idx_dim_ = 4;
        glm.kpool_ = 4;   // keep = kpool_ - 1 = 3
        glm.ring_ = 7;    // slack = 7 - 3 = 4
        glm.state_n_ = 0;

        const size_t row = size_t(2) * (size_t) glm.idx_dim_ * sizeof(float);
        const size_t ring_bytes = (size_t) glm.ring_ * row;
        const size_t part = (size_t) (glm.kpool_ - 1) * row;

        DevBuf d_ring0(ring_bytes);
        DevBuf d_ring3(ring_bytes);

        glm.blocks_.resize(4);
        glm.blocks_[0].dsa = true;
        glm.blocks_[0].ring = (float*) d_ring0.ptr;
        glm.blocks_[1].dsa = false;   // KDA layer (skipped)
        glm.blocks_[2].dsa = true;
        glm.blocks_[2].ring = nullptr;   // multi-card skip
        glm.blocks_[3].dsa = true;
        glm.blocks_[3].ring = (float*) d_ring3.ptr;
        glm.n_dsa_ = 3;

        const size_t eb = glm.extra_bytes();
        CHECK(eb == 3 * part, "glm5next: extra_bytes() matches 3 DSA layers");

        const auto verify_tail_restore = [&](const std::vector<uint8_t>& orig, const std::vector<uint8_t>& got,
                                             int64_t pos, const char* label) {
            std::vector<uint8_t> active((size_t) glm.ring_, 0);
            for (int64_t p = pos - pos % glm.kpool_; p < pos; ++p) active[(size_t) (p % glm.ring_)] = 1;
            for (int r = 0; r < glm.ring_; ++r) {
                const size_t off = (size_t) r * row;
                if (active[(size_t) r]) {
                    CHECK(std::memcmp(got.data() + off, orig.data() + off, row) == 0, label);
                } else {
                    for (size_t j = 0; j < row; ++j) CHECK(got[off + j] == 0xa5u, label);
                }
            }
        };

        const int64_t positions[] = {0, 4, 5, 11, 14};
        for (int pi = 0; pi < 5; ++pi) {
            const int64_t pos = positions[pi];
            const auto h_ring0 = make_pattern(ring_bytes, (uint32_t) (pi + 1) * 50u + 1u);
            const auto h_ring3 = make_pattern(ring_bytes, (uint32_t) (pi + 1) * 50u + 2u);
            d_ring0.upload(h_ring0.data(), h_ring0.size(), ss.st);
            d_ring3.upload(h_ring3.data(), h_ring3.size(), ss.st);

            glm.pos_ = pos;
            std::vector<uint8_t> extra_only(eb, 0xccu);
            glm.save_extra_only(extra_only.data());

            std::vector<uint8_t> via_layers(eb, 0xddu);
            for (int il : {0, 2, 3}) glm.save_layer(il, pos, via_layers.data());
            ck_gpu(cudaStreamSynchronize(ss.st), "glm5next save_layer sync");

            CHECK(extra_only == via_layers, "glm5next: save_extra_only() matches save_layer() byte-for-byte");
            // Block 2 (ring == nullptr) slice must be zeroed.
            for (size_t j = 0; j < part; ++j) {
                CHECK(extra_only[part + j] == 0u, "glm5next: !B.ring block slice zeroed");
            }

            d_ring0.poison(0xa5u, ss.st);
            d_ring3.poison(0xa5u, ss.st);
            glm.load_extra(extra_only.data(), pos);

            std::vector<uint8_t> out0(ring_bytes), out3(ring_bytes);
            d_ring0.download(out0.data(), out0.size(), ss.st);
            d_ring3.download(out3.data(), out3.size(), ss.st);
            verify_tail_restore(h_ring0, out0, pos, "glm5next: block 0 tail exact restore");
            verify_tail_restore(h_ring3, out3, pos, "glm5next: block 3 tail exact restore");
        }

        // burst_needs_extra() boundaries: ring_=7, keep=kpool_-1=3 -> slack=4.
        glm.pos_ = 15;
        CHECK(!glm.burst_needs_extra(0), "glm5next: t==0 -> false");
        CHECK(!glm.burst_needs_extra(4), "glm5next: wrapped, t==ring_-(kpool_-1) -> false");
        CHECK(glm.burst_needs_extra(5), "glm5next: wrapped, t>ring_-(kpool_-1) -> true");
        glm.pos_ = 2;   // pos + 5 == 7 <= ring_ (unwrapped)
        CHECK(!glm.burst_needs_extra(5), "glm5next: unwrapped pos+t<=ring_ -> false");
        glm.pos_ = 3;   // pos + 5 == 8 > ring_ (wrapped)
        CHECK(glm.burst_needs_extra(5), "glm5next: wrapped pos+t>ring_ -> true");

        glm.n_dsa_ = 0;
        CHECK(glm.extra_bytes() == 0, "glm5next: n_dsa_==0 -> extra_bytes()==0");
        CHECK(!glm.burst_needs_extra(10), "glm5next: extra_bytes()==0 -> burst_needs_extra()==false");
    }

    static void test_inkling2() {
        Inkling2 ink;
        StreamScope ss(ink);

        ink.n_kv_ = 2;
        ink.head_dim_ = 4;
        ink.n_embd_ = 8;
        ink.taps_ = 2;
        ink.window_ = 4;
        ink.keep_ = 4;
        ink.ring_ = 6;   // slack = 2

        const size_t row = ink.kv_row();
        const size_t ring_bytes = (size_t) ink.ring_ * row;
        const size_t whole = 2 * (size_t) ink.keep_ * row;
        const size_t pf = ink.past_floats();

        DevBuf d_state(4 * pf * sizeof(float));
        DevBuf d_k0(ring_bytes), d_v0(ring_bytes);
        DevBuf d_k3(ring_bytes), d_v3(ring_bytes);

        ink.state_ = (float*) d_state.ptr;
        ink.state_n_ = 4 * pf;
        struct ClearStateGuard {
            Inkling2& e;
            ~ClearStateGuard() { e.state_ = nullptr; }
        } clear_state{ink};

        ink.blocks_.resize(3);
        ink.blocks_[0].swa = true;
        ink.blocks_[1].swa = false;
        ink.blocks_[2].swa = true;

        ink.slots_.resize(4);
        ink.slots_[0] = {0, (uint16_t*) d_k0.ptr, (uint16_t*) d_v0.ptr, ink.state_ + 0 * pf};
        ink.slots_[1] = {1, nullptr, nullptr, ink.state_ + 1 * pf};
        ink.slots_[2] = {2, nullptr, nullptr, ink.state_ + 2 * pf};   // SWA with null cache
        ink.slots_[3] = {0, (uint16_t*) d_k3.ptr, (uint16_t*) d_v3.ptr, ink.state_ + 3 * pf};

        const size_t eb = ink.extra_bytes();
        CHECK(eb == 3 * whole, "inkling2: extra_bytes() counts all 3 SWA slots across looped passes");

        const auto verify_swa_restore = [&](const std::vector<uint8_t>& orig, const std::vector<uint8_t>& got,
                                            int64_t pos, const char* label) {
            std::vector<uint8_t> active((size_t) ink.ring_, 0);
            for (int64_t p = std::max<int64_t>(0, pos - ink.keep_); p < pos; ++p) active[(size_t) (p % ink.ring_)] = 1;
            for (int r = 0; r < ink.ring_; ++r) {
                const size_t off = (size_t) r * row;
                if (active[(size_t) r]) {
                    CHECK(std::memcmp(got.data() + off, orig.data() + off, row) == 0, label);
                } else {
                    for (size_t j = 0; j < row; ++j) CHECK(got[off + j] == 0xa5u, label);
                }
            }
        };

        const int64_t positions[] = {0, 2, 5, 11, 12};
        for (int pi = 0; pi < 5; ++pi) {
            const int64_t pos = positions[pi];
            const uint32_t s = (uint32_t) (pi + 1) * 70u;
            const auto h_st = make_pattern(d_state.bytes, s);
            const auto h_k0 = make_pattern(ring_bytes, s + 1);
            const auto h_v0 = make_pattern(ring_bytes, s + 2);
            const auto h_k3 = make_pattern(ring_bytes, s + 3);
            const auto h_v3 = make_pattern(ring_bytes, s + 4);
            d_state.upload(h_st.data(), h_st.size(), ss.st);
            d_k0.upload(h_k0.data(), h_k0.size(), ss.st);
            d_v0.upload(h_v0.data(), h_v0.size(), ss.st);
            d_k3.upload(h_k3.data(), h_k3.size(), ss.st);
            d_v3.upload(h_v3.data(), h_v3.size(), ss.st);

            ink.pos_ = pos;
            std::vector<uint8_t> extra_only(eb, 0xccu);
            ink.save_extra_only(extra_only.data());

            const size_t st_bytes = ink.state_n_ * sizeof(float);
            std::vector<uint8_t> full_state(st_bytes + eb, 0xddu);
            for (int il = 0; il < 3; ++il) ink.save_layer(il, pos, full_state.data());
            ck_gpu(cudaStreamSynchronize(ss.st), "inkling2 save_layer sync");

            CHECK(std::memcmp(extra_only.data(), full_state.data() + st_bytes, eb) == 0,
                  "inkling2: save_extra_only() matches save_slots() byte-for-byte");
            // Null-cache SWA slot (slots_[2], second SWA slot) slice must be zeroed.
            for (size_t j = 0; j < whole; ++j) {
                CHECK(extra_only[whole + j] == 0u, "inkling2: null-cache SWA slot slice zeroed");
            }

            d_k0.poison(0xa5u, ss.st);
            d_v0.poison(0xa5u, ss.st);
            d_k3.poison(0xa5u, ss.st);
            d_v3.poison(0xa5u, ss.st);
            ink.load_extra(extra_only.data(), pos);

            std::vector<uint8_t> out_k0(ring_bytes), out_v0(ring_bytes), out_k3(ring_bytes), out_v3(ring_bytes);
            d_k0.download(out_k0.data(), out_k0.size(), ss.st);
            d_v0.download(out_v0.data(), out_v0.size(), ss.st);
            d_k3.download(out_k3.data(), out_k3.size(), ss.st);
            d_v3.download(out_v3.data(), out_v3.size(), ss.st);
            verify_swa_restore(h_k0, out_k0, pos, "inkling2: slot 0 keys exact restore");
            verify_swa_restore(h_v0, out_v0, pos, "inkling2: slot 0 vals exact restore");
            verify_swa_restore(h_k3, out_k3, pos, "inkling2: slot 3 keys exact restore");
            verify_swa_restore(h_v3, out_v3, pos, "inkling2: slot 3 vals exact restore");
        }

        // burst_needs_extra(): ring_=6, keep_=4 (slack=2).
        ink.opt_.basinkv = false;
        ink.pos_ = 11;
        CHECK(!ink.burst_needs_extra(0), "inkling2: !basinkv, t==0 -> false");
        CHECK(!ink.burst_needs_extra(2), "inkling2: !basinkv, wrapped t==ring_-keep_ -> false");
        CHECK(ink.burst_needs_extra(3), "inkling2: !basinkv, wrapped t>ring_-keep_ -> true");
        ink.pos_ = 3;   // pos + 3 == 6 <= ring_ (unwrapped)
        CHECK(!ink.burst_needs_extra(3), "inkling2: !basinkv, unwrapped pos+t<=ring_ -> false");
        ink.pos_ = 4;   // pos + 3 == 7 > ring_ (wrapped)
        CHECK(ink.burst_needs_extra(3), "inkling2: !basinkv, wrapped pos+t>ring_ -> true");

        // BasinKV safety: MUST return true for t >= 1 with extra_bytes() > 0 even when SWA ring is disjoint/unwrapped
        // so load_extra() truncates pool, while still returning false for t <= 0.
        ink.opt_.basinkv = true;
        ink.pos_ = 11;
        CHECK(!ink.burst_needs_extra(0), "inkling2: basinkv on, t==0 -> false");
        CHECK(ink.burst_needs_extra(2), "inkling2: basinkv on, disjoint SWA -> MUST return true");
        ink.pos_ = 1;
        CHECK(ink.burst_needs_extra(1), "inkling2: basinkv on, unwrapped SWA -> MUST return true");
        ink.opt_.basinkv = false;
    }

    static void test_swa_architectures_burst_needs_extra() {
        auto check_bounds = [](Engine& e, const char* name) {
            CHECK(e.extra_bytes() > 0, name);
            e.pos_ = 20;
            CHECK(!e.burst_needs_extra(0), name);
            CHECK(!e.burst_needs_extra(4), name);   // t == ring_(12) - keep_(8) == 4
            CHECK(e.burst_needs_extra(5), name);    // t == 5 > slack 4
            e.pos_ = 7;                              // pos + 5 == 12 <= ring_
            CHECK(!e.burst_needs_extra(5), name);
            e.pos_ = 8;                              // pos + 5 == 13 > ring_
            CHECK(e.burst_needs_extra(5), name);
        };

        {
            Flint fl;
            fl.n_kv_ = 2;
            fl.head_dim_ = 32;
            fl.ring_ = 12;
            fl.keep_ = 8;
            fl.n_swa_ = 1;
            fl.blocks_.resize(1);
            fl.blocks_[0].swa = true;
            check_bounds(fl, "flint: burst_needs_extra boundaries");
            fl.blocks_.clear();
            fl.n_swa_ = 0;
            CHECK(!fl.burst_needs_extra(5), "flint: extra_bytes()==0 -> false");
        }
        {
            Gemma4 gm;
            gm.ring_ = 12;
            gm.keep_ = 8;
            gm.n_swa_ = 1;
            gm.blocks_.resize(1);
            gm.blocks_[0].swa = true;
            gm.blocks_[0].n_kv = 2;
            gm.blocks_[0].dim = 32;
            check_bounds(gm, "gemma4: burst_needs_extra boundaries");
            gm.blocks_.clear();
            gm.n_swa_ = 0;
            CHECK(!gm.burst_needs_extra(5), "gemma4: extra_bytes()==0 -> false");
        }
        {
            Kolibri1 ko;
            ko.n_kv_ = 2;
            ko.head_dim_ = 32;
            ko.ring_ = 12;
            ko.keep_ = 8;
            ko.n_swa_ = 1;
            ko.blocks_.resize(1);
            ko.blocks_[0].swa = true;
            check_bounds(ko, "kolibri1: burst_needs_extra boundaries");
            ko.blocks_.clear();
            ko.n_swa_ = 0;
            CHECK(!ko.burst_needs_extra(5), "kolibri1: extra_bytes()==0 -> false");
        }
        {
            Spark25 sp;
            sp.n_kv_ = 2;
            sp.head_dim_ = 32;
            sp.ring_ = 12;
            sp.keep_ = 8;
            sp.n_swa_ = 1;
            check_bounds(sp, "spark25: burst_needs_extra boundaries");
            sp.n_swa_ = 0;
            CHECK(!sp.burst_needs_extra(5), "spark25: extra_bytes()==0 -> false");
        }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        {
            Laguna lg;
            lg.n_kv_ = 2;
            lg.head_dim_ = 32;
            lg.ring_ = 12;
            lg.keep_ = 8;
            lg.n_swa_ = 1;
            lg.blocks_.resize(1);
            lg.blocks_[0].swa = true;
            check_bounds(lg, "laguna: burst_needs_extra boundaries");
            lg.blocks_.clear();
            lg.n_swa_ = 0;
            CHECK(!lg.burst_needs_extra(5), "laguna: extra_bytes()==0 -> false");
        }
#endif
    }

    static void test_burst_window_dispatch() {
        const int32_t toks[4] = {10, 11, 12, 13};
        const auto payload = make_pattern(64, 999);

        // 1. burst_needs_extra() == false skips save_extra_only() AND restore_extra_only().
        {
            BurstSpyEngine spy;
#if defined(STRATA_GPU_METAL)
            spy.opt_.metal_balanced = false;
#endif
            spy.opt_.window = 8;
            spy.opt_.max_context = 4;
            spy.rows_ = 8;
            spy.pos_ = 4;
            spy.spy_extra_bytes = 64;
            spy.spy_needs_extra = false;
            spy.saved_payload = payload;

            bool hit_ctx_limit = false;
            try {
                spy.burst_window(toks, 4, false, {});
            } catch (const std::runtime_error& ex) {
                hit_ctx_limit = std::string(ex.what()).find("context is full") != std::string::npos;
            }
            CHECK(hit_ctx_limit, "burst dispatch (skip): burst_window reached run() after skipping extra save");
            CHECK(spy.last_needs_t == 4, "burst dispatch (skip): burst_needs_extra received t=4");
            CHECK(spy.save_calls == 0, "burst dispatch (skip): save_extra_only() NOT called");
            CHECK(spy.burst_extra_.empty(), "burst dispatch (skip): burst_extra_ cleared");

            hit_ctx_limit = false;
            try {
                spy.burst_keep(1);
            } catch (const std::runtime_error& ex) {
                hit_ctx_limit = std::string(ex.what()).find("context is full") != std::string::npos;
            }
            CHECK(hit_ctx_limit, "burst dispatch (skip): burst_keep(1) reached replay run()");
            CHECK(spy.restore_calls == 0, "burst dispatch (skip): restore_extra_only() NOT called");
            CHECK(spy.rollback_calls == 1, "burst dispatch (skip): on_burst_rollback() still called");
        }

        // 2. burst_needs_extra() == true invokes save_extra_only() and restore_extra_only() with exact bytes.
        {
            BurstSpyEngine spy;
#if defined(STRATA_GPU_METAL)
            spy.opt_.metal_balanced = false;
#endif
            spy.opt_.window = 8;
            spy.opt_.max_context = 4;
            spy.rows_ = 8;
            spy.pos_ = 4;
            spy.spy_extra_bytes = 64;
            spy.spy_needs_extra = true;
            spy.saved_payload = payload;

            bool hit_ctx_limit = false;
            try {
                spy.burst_window(toks, 4, false, {});
            } catch (const std::runtime_error& ex) {
                hit_ctx_limit = std::string(ex.what()).find("context is full") != std::string::npos;
            }
            CHECK(hit_ctx_limit, "burst dispatch (save): burst_window reached run() after saving extra");
            CHECK(spy.last_needs_t == 4, "burst dispatch (save): burst_needs_extra received t=4");
            CHECK(spy.save_calls == 1, "burst dispatch (save): save_extra_only() called once");
            CHECK(spy.burst_extra_ == payload, "burst dispatch (save): burst_extra_ captured saved bytes");

            hit_ctx_limit = false;
            try {
                spy.burst_keep(1);
            } catch (const std::runtime_error& ex) {
                hit_ctx_limit = std::string(ex.what()).find("context is full") != std::string::npos;
            }
            CHECK(hit_ctx_limit, "burst dispatch (save): burst_keep(1) reached replay run()");
            CHECK(spy.restore_calls == 1, "burst dispatch (save): restore_extra_only() called once");
            CHECK(spy.last_restore_pos == 4, "burst dispatch (save): restore_extra_only() received pos=4");
            CHECK(spy.restored_payload == payload, "burst dispatch (save): restore_extra_only() received exact bytes");
            CHECK(spy.rollback_calls == 1, "burst dispatch (save): on_burst_rollback() called");
        }

        // 3. Unoverridden save_extra_only() with extra_bytes() > 0 throws std::logic_error inside burst_window().
        {
            DummyUnoverriddenExtra missing;
#if defined(STRATA_GPU_METAL)
            missing.opt_.metal_balanced = false;
#endif
            missing.opt_.window = 8;
            missing.opt_.max_context = 4;
            missing.rows_ = 8;
            missing.pos_ = 4;

            bool threw_logic = false;
            try {
                missing.burst_window(toks, 4, false, {});
            } catch (const std::logic_error& ex) {
                threw_logic = std::string(ex.what()).find("save_extra_only") != std::string::npos;
            }
            CHECK(threw_logic, "burst dispatch (guard): unoverridden save_extra_only() throws inside burst_window()");
            CHECK(missing.burst_n_ == 0, "burst dispatch (guard): burst_n_ stays 0 after save_extra_only() throw");
            CHECK(!missing.burst_ro_verify_,
                  "burst dispatch (guard): burst_ro_verify_ stays false after save_extra_only() throw");
            CHECK(missing.burst_extra_.empty(),
                  "burst dispatch (guard): burst_extra_ cleared after save_extra_only() throw");
        }
    }
};

}  // namespace strata::poly

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) {
        std::printf("save_extra_only_test: no GPU device available, skipping\n");
        return 77;
    }

    strata::poly::SaveExtraOnlyTestAccess::test_base_guard();
    strata::poly::SaveExtraOnlyTestAccess::test_deepseek4();
    strata::poly::SaveExtraOnlyTestAccess::test_glm5next();
    strata::poly::SaveExtraOnlyTestAccess::test_inkling2();
    strata::poly::SaveExtraOnlyTestAccess::test_swa_architectures_burst_needs_extra();
    strata::poly::SaveExtraOnlyTestAccess::test_burst_window_dispatch();

    std::printf("save_extra_only_test: %d checks passed\n", g_checks);
    return 0;
}
