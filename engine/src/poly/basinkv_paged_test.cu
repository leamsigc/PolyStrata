// src/poly/basinkv_paged_test.cu - CUDA tests for the opt-in paged shared BasinKV cold-block
// pool (BasinKvBlockStore): paged == static bit-exactness (eager, graph-style, and real CUDA Graph
// capture/replay; FP16 and Q8_0 hot slab; Quest and Sphere), copy-on-write copy_from, CoW prefix
// snapshots, multi-session CoW concurrency on non-blocking streams, exhaustion and LRU eviction,
// reservations, scoped dirty sync, teardown, and all-or-nothing import. Every test ends with
// BasinKvBlockStore::verify().consistent.
// Exits with code 77 (CTest SKIP) when no CUDA GPU or mapped host memory (UVA) is available.
#include "basinkv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_failures;
    }
}

template <class E, class Fn>
void expect_throws(Fn&& fn, const std::string& msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg.c_str());
        ++g_failures;
    } catch (const E&) {
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), msg.c_str());
        ++g_failures;
    }
}

BasinKvConfig small_cfg(BasinIndexMode idx, BasinHostQuant hq, BasinHotQuant hot, int32_t layers = 2) {
    BasinKvConfig c;
    c.n_layers = layers;
    c.n_head_q = 8;
    c.n_head_kv = 2;
    c.head_dim = 128;
    c.rope_dim = 64;
    c.block_size = 16;
    c.sink_blocks = 2;
    c.sparse_blocks = 10;
    c.local_blocks = 4;  // W = 16 blocks = 256 resident tokens
    c.max_seq_len = 640;
    c.transfer_cap = 4;
    c.index_mode = idx;
    c.host_quant = hq;
    c.hot_quant = hot;
    return c;
}

// Deterministic token data shared by every pool in a test: K/V rows [n, H_kv, D] and queries [n, H_q, D].
struct Data {
    int32_t n = 0, kv = 0, q = 0;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_q = nullptr;
    long long* d_pos = nullptr;
    long long* h_pos = nullptr;
    Data(const BasinKvConfig& c, int32_t tokens, uint32_t seed) : n(tokens) {
        kv = c.n_head_kv * c.head_dim;
        q = c.n_head_q * c.head_dim;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> hk(static_cast<size_t>(n) * kv), hv(hk.size()), hq(static_cast<size_t>(n) * q);
        for (float& x : hk) x = nd(rng);
        for (float& x : hv) x = nd(rng);
        for (float& x : hq) x = nd(rng);
        check_cuda(cudaMalloc(&d_k, hk.size() * sizeof(float)), "data k");
        check_cuda(cudaMalloc(&d_v, hv.size() * sizeof(float)), "data v");
        check_cuda(cudaMalloc(&d_q, hq.size() * sizeof(float)), "data q");
        check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "data pos");
        check_cuda(cudaMallocHost(&h_pos, static_cast<size_t>(n) * sizeof(long long)), "data h_pos");
        for (int32_t i = 0; i < n; ++i) h_pos[i] = static_cast<long long>(i);
        check_cuda(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d k");
        check_cuda(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d v");
        check_cuda(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    }
    ~Data() {
        if (d_k) cudaFree(d_k);
        if (d_v) cudaFree(d_v);
        if (d_q) cudaFree(d_q);
        if (d_pos) cudaFree(d_pos);
        if (h_pos) cudaFreeHost(h_pos);
    }
    const float* k(int32_t t) const { return d_k + static_cast<size_t>(t) * kv; }
    const float* v(int32_t t) const { return d_v + static_cast<size_t>(t) * kv; }
    const float* qq(int32_t t) const { return d_q + static_cast<size_t>(t) * q; }
};

void prefill(BasinKvPool& p, const Data& d, int32_t start, int32_t count, int32_t layers_mask = -1,
             cudaStream_t st = nullptr) {
    for (int32_t l = 0; l < p.config().n_layers; ++l)
        if (layers_mask < 0 || ((layers_mask >> l) & 1))
            p.append_prefill_chunk_f32(l, d.k(start), d.v(start), start, count, st);
}

// Eager decode of tokens [from, to) in production order: append -> lookahead.
void decode_eager(BasinKvPool& p, const Data& d, int32_t from, int32_t to, cudaStream_t st = nullptr) {
    for (int32_t t = from; t < to; ++t)
        for (int32_t l = 0; l < p.config().n_layers; ++l) {
            p.append_decode_token_f32(l, d.k(t), d.v(t), t, st);
            p.submit_lookahead_f32(l, d.qq(t), st);
        }
}

// Graph-style decode (device position pointer, device-side scalars) in exact production order:
// append -> lookahead per layer, then join_bg_in_capture() at step end.
void decode_graph(BasinKvPool& p, const Data& d, int32_t from, int32_t to, cudaStream_t st = nullptr,
                  bool sync_after = true) {
    p.join_all_pending(st);
    for (int32_t t = from; t < to; ++t) {
        check_cuda(cudaMemcpyAsync(d.d_pos, &d.h_pos[t], sizeof(long long), cudaMemcpyHostToDevice, st), "graph pos");
        for (int32_t l = 0; l < p.config().n_layers; ++l) {
            p.append_decode_token_graph_f32(l, d.k(t), d.v(t), d.d_pos, st);
            p.submit_lookahead_graph_f32(l, d.qq(t), st);
        }
        p.join_bg_in_capture(st);
        p.mark_device_state_dirty();
    }
    if (sync_after) p.sync_host_state(st);
}

// Everything observable about a pool: materialized FP16 rows, packed host rows, hot slab bytes.
struct Snapshot {
    std::vector<uint16_t> mk, mv;
    std::vector<uint8_t> packed, hot;
    std::vector<int32_t> lens;
    bool operator==(const Snapshot& o) const {
        return mk == o.mk && mv == o.mv && packed == o.packed && hot == o.hot && lens == o.lens;
    }
};

Snapshot observe(BasinKvPool& p, cudaStream_t st = nullptr) {
    Snapshot s;
    const BasinKvConfig& c = p.config();
    p.join_all_pending(st);
    p.sync_host_state(st);
    const size_t row = static_cast<size_t>(c.n_head_kv) * c.head_dim;
    const size_t slab_rows = static_cast<size_t>(c.resident_tokens());
    uint16_t *dk = nullptr, *dv = nullptr;
    check_cuda(cudaMalloc(&dk, static_cast<size_t>(c.max_seq_len) * row * 2), "obs dk");
    check_cuda(cudaMalloc(&dv, static_cast<size_t>(c.max_seq_len) * row * 2), "obs dv");
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const int32_t n = p.seq_len(l);
        s.lens.push_back(n);
        if (n <= 0) continue;
        p.materialize_range_f16(l, 0, n, dk, dv, st);
        if (st) check_cuda(cudaStreamSynchronize(st), "obs sync");
        else    check_cuda(cudaDeviceSynchronize(), "obs sync");
        const size_t at = s.mk.size();
        s.mk.resize(at + static_cast<size_t>(n) * row);
        s.mv.resize(at + static_cast<size_t>(n) * row);
        check_cuda(cudaMemcpy(s.mk.data() + at, dk, static_cast<size_t>(n) * row * 2, cudaMemcpyDeviceToHost), "obs mk");
        check_cuda(cudaMemcpy(s.mv.data() + at, dv, static_cast<size_t>(n) * row * 2, cudaMemcpyDeviceToHost), "obs mv");
        const size_t pb = p.packed_row_bytes();
        const size_t at2 = s.packed.size();
        s.packed.resize(at2 + static_cast<size_t>(n) * pb);
        p.export_rows_packed(l, 0, n, s.packed.data() + at2, st);
        // Hot slab rows that hold live data (the rest may keep stale rows that are never read).
        const size_t live = std::min<size_t>(slab_rows, n <= c.resident_tokens()
                                                  ? static_cast<size_t>(n) : slab_rows);
        const size_t at3 = s.hot.size();
        if (c.hot_is_q8()) {
            const size_t sc_bytes = live * (row / 32) * sizeof(uint16_t);
            s.hot.resize(at3 + 2 * live * row + 2 * sc_bytes);
            check_cuda(cudaMemcpy(s.hot.data() + at3, p.hot_k_q8(l), live * row, cudaMemcpyDeviceToHost), "obs hk");
            check_cuda(cudaMemcpy(s.hot.data() + at3 + live * row, p.hot_v_q8(l), live * row, cudaMemcpyDeviceToHost), "obs hv");
            check_cuda(cudaMemcpy(s.hot.data() + at3 + 2 * live * row, p.hot_k_scale(l), sc_bytes, cudaMemcpyDeviceToHost), "obs hks");
            check_cuda(cudaMemcpy(s.hot.data() + at3 + 2 * live * row + sc_bytes, p.hot_v_scale(l), sc_bytes, cudaMemcpyDeviceToHost), "obs hvs");
        } else {
            s.hot.resize(at3 + 4 * live * row);
            check_cuda(cudaMemcpy(s.hot.data() + at3, p.hot_k(l), live * row * 2, cudaMemcpyDeviceToHost), "obs hk");
            check_cuda(cudaMemcpy(s.hot.data() + at3 + 2 * live * row, p.hot_v(l), live * row * 2, cudaMemcpyDeviceToHost), "obs hv");
        }
    }
    cudaFree(dk);
    cudaFree(dv);
    return s;
}

void expect_consistent(BasinKvBlockStore& store, const std::string& label, cudaStream_t st = nullptr) {
    const auto acc = store.verify(st);
    expect_true(acc.consistent, label + ": store accounting consistent (free=" + std::to_string(acc.free_blocks) +
                                    " used=" + std::to_string(acc.used_blocks) + ")");
}

std::string mode_label(const BasinKvConfig& c) {
    return std::string(basinkv_index_mode_name(c.index_mode)) + "/" + basinkv_host_quant_name(c.host_quant) + "/" +
           basinkv_hot_quant_name(c.hot_quant);
}

// [P0] Pool sizing validation and auto cap.
void test_sizing() {
    std::printf("[P0] sizing\n");
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    BasinKvConfig big = c;
    big.max_seq_len = 32768;
    big.n_layers = 8;
    expect_throws<std::invalid_argument>([&] { BasinKvBlockStore::create(big, 1, 1, 0); }, "P0 1 MiB too small");
    try {
        BasinKvBlockStore::create(big, 1, 1, 0);
    } catch (const std::invalid_argument& e) {
        expect_true(std::string(e.what()).find("is too small for this geometry (need at least") != std::string::npos,
                    std::string("P0 message: ") + e.what());
    }
    auto s = BasinKvBlockStore::create(c, 2, -1, 0);
    expect_true(s->capacity_blocks() == 2 * c.n_layers * c.max_blocks(), "P0 auto capped at the static total");
}

// [P1] Paged and static pools fed the same tokens give the same bytes everywhere (eager and graph
// decode, crossing the resident window), and packed rows exported from one import into the other unchanged.
void test_paged_vs_static_bit_exact(const BasinKvConfig& c, bool graph) {
    const std::string lb = "vs_static " + mode_label(c) + (graph ? " graph" : " eager");
    std::printf("[P1] %s\n", lb.c_str());
    Data d(c, 600, 11);
    BasinKvPool ref, pg;
    ref.init(c);
    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    pg.init(c, store);
    expect_true(pg.is_paged() && !ref.is_paged(), lb + " is_paged");
    for (BasinKvPool* p : {&ref, &pg}) {
        prefill(*p, d, 0, 230);
        decode_eager(*p, d, 230, 300);
        if (graph) decode_graph(*p, d, 300, 420);
        else       decode_eager(*p, d, 300, 420);
        prefill(*p, d, 420, 37);
    }
    expect_true(observe(ref) == observe(pg), lb + ": paged == static");
    const size_t pb = ref.packed_row_bytes();
    std::vector<uint8_t> rows(static_cast<size_t>(457) * pb), back(rows.size());
    ref.export_rows_packed(0, 0, 457, rows.data(), nullptr);
    BasinKvPool pg2;
    pg2.init(c, store);
    pg2.import_rows_packed(0, rows.data(), 0, 457, nullptr);
    pg2.export_rows_packed(0, 0, 457, back.data(), nullptr);
    expect_true(rows == back, lb + ": packed rows static -> paged -> export unchanged");
    expect_consistent(*store, lb);
}

// [P2] copy_from shares blocks; decoding on the copy faults only its own blocks; truncate releases.
void test_paged_cow_copy_fault_truncate() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P2] copy_from CoW, fault, truncate\n");
    Data d(c, 600, 22);
    auto store = BasinKvBlockStore::create(c, 3, 0, 300);
    BasinKvPool a, b, ref;
    a.init(c, store);
    b.init(c, store);
    ref.init(c);
    prefill(a, d, 0, 300);
    prefill(ref, d, 0, 300);
    const int32_t used0 = store->verify().used_blocks;
    b.copy_from(a, nullptr);
    auto acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == used0 && acc.seq_refs == 2 * used0,
                "P2 copy_from shares every block, no new allocation");
    decode_eager(b, d, 300, 340);
    decode_eager(ref, d, 300, 340);
    expect_true(observe(b) == observe(ref), "P2 copy decoded like a fresh static sequence");
    BasinKvPool ra;
    ra.init(c);
    prefill(ra, d, 0, 300);
    expect_true(observe(a) == observe(ra), "P2 source unchanged by the copy's writes");
    b.truncate_all(100, nullptr);
    ref.truncate_all(100, nullptr);
    expect_true(observe(b) == observe(ref), "P2 truncate on a shared sequence == static truncate");
    b.reset_all(nullptr);
    acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == used0, "P2 reset of the copy returns its own blocks");
    a.reset_all(nullptr);
    acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == acc.capacity, "P2 all blocks free");
}

// [P3] Graph decode on two sequences sharing one store.
void test_paged_multiseq_graph() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, BasinHotQuant::kF16);
    std::printf("[P3] multi-sequence graph decode\n");
    Data d0(c, 600, 31), d1(c, 600, 32);
    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    BasinKvPool a, b, ra, rb;
    a.init(c, store);
    b.init(c, store);
    ra.init(c);
    rb.init(c);
    prefill(a, d0, 0, 250); prefill(ra, d0, 0, 250);
    prefill(b, d1, 0, 120); prefill(rb, d1, 0, 120);
    for (int32_t s = 0; s < 4; ++s) {
        decode_graph(a, d0, 250 + s * 20, 270 + s * 20);
        decode_graph(b, d1, 120 + s * 20, 140 + s * 20);
        decode_graph(ra, d0, 250 + s * 20, 270 + s * 20);
        decode_graph(rb, d1, 120 + s * 20, 140 + s * 20);
    }
    expect_true(observe(a) == observe(ra) && observe(b) == observe(rb), "P3 interleaved graph decode == static");
    expect_consistent(*store, "P3");
}

// [P4] Too-small pool: reserve evicts LRU snapshots first, then throws BasinKvPoolExhausted with no state change.
void test_paged_exhaustion_and_eviction() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P4] exhaustion and LRU eviction\n");
    Data d(c, 600, 41);
    auto store = BasinKvBlockStore::create(c, 2, 0, 40);
    BasinKvPool a, b;
    a.init(c, store);
    b.init(c, store);
    prefill(a, d, 0, 160);  // 10 blocks x 2 layers
    const uint64_t s1 = a.capture_prefix_cow(160);
    a.reset_all(nullptr);
    prefill(a, d, 0, 96);   // 6 x 2, shares nothing with s1 (fresh blocks)
    const uint64_t s2 = a.capture_prefix_cow(96);
    a.reset_all(nullptr);
    expect_true(store->has_prefix(s1) && store->has_prefix(s2), "P4 two snapshots live");
    store->reserve(20, nullptr);  // 40 - 32 = 8 free -> evicting s1 (LRU, 20 blocks) is enough
    expect_true(!store->has_prefix(s1) && store->has_prefix(s2), "P4 reserve evicted the LRU snapshot only");
    expect_throws<BasinKvPoolExhausted>([&] { store->reserve(41, nullptr); }, "P4 reserve beyond capacity throws");
    expect_true(store->has_prefix(s2), "P4 a reserve that eviction cannot cover evicts nothing");
    prefill(b, d, 0, 300);  // 18 x 2 = 36 blocks
    const auto before = observe(b);
    expect_throws<BasinKvPoolExhausted>([&] { prefill(b, d, 300, 100); }, "P4 prefill past capacity throws");
    b.truncate_all(300, nullptr);
    expect_true(observe(b) == before, "P4 failed prefill left the rows before it intact");
    a.set_seq_tag(7);
    a.reset_all(nullptr);
    prefill(a, d, 0, 15);
    decode_eager(a, d, 15, 50);
    expect_true(store->verify().oom_flag, "P4 device-side exhaustion sets the sticky flag");
    try {
        store->reserve(1, nullptr);
        expect_true(false, "P4 device-side exhaustion is reported");
    } catch (const BasinKvBlockLost& e) {
        expect_true(e.seqs == std::vector<int32_t>{7} && e.before_change, "P4 BlockLost names a, before any change");
    }
    expect_true(!store->verify().oom_flag, "P4 reporting clears the flag");
    a.reset_all(nullptr);
    b.reset_all(nullptr);
    expect_consistent(*store, "P4");
}

// [P5] Capture a CoW snapshot, keep decoding the original; mount into another sequence and decode the
// same tokens: identical to continuing the original. Partial mount == original truncated.
void test_paged_cow_prefix_snapshot(const BasinKvConfig& c) {
    const std::string lb = "P5 cow " + mode_label(c);
    std::printf("[P5] %s\n", lb.c_str());
    Data d(c, 600, 51);
    auto store = BasinKvBlockStore::create(c, 3, 0, 300);
    BasinKvPool a, b, ref;
    a.init(c, store);
    b.init(c, store);
    ref.init(c);
    prefill(a, d, 0, 280);
    decode_eager(a, d, 280, 310);  // past the resident window, sparse slots chosen by lookahead
    prefill(ref, d, 0, 280);
    decode_eager(ref, d, 280, 310);
    const auto used = store->verify().used_blocks;
    const uint64_t id = a.capture_prefix_cow(310);
    expect_true(id != 0 && store->has_prefix(id) && store->prefix_bytes(id) > 0, lb + " captured");
    auto acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == used && acc.prefix_refs == used, lb + " capture allocates nothing");
    decode_eager(a, d, 310, 360);  // original keeps going; must not disturb the snapshot
    a.reset_all(nullptr);
    expect_true(b.mount_prefix_cow(id, -1), lb + " mount");
    expect_true(observe(b) == observe(ref), lb + " mounted == original at capture");
    decode_eager(b, d, 310, 360);
    decode_eager(ref, d, 310, 360);
    expect_true(observe(b) == observe(ref), lb + " decode after mount == continuing the original");
    expect_true(a.mount_prefix_cow(id, 263), lb + " partial mount");
    BasinKvPool ref2;
    ref2.init(c);
    prefill(ref2, d, 0, 280);
    decode_eager(ref2, d, 280, 310);
    ref2.truncate_all(263, nullptr);
    expect_true(observe(a) == observe(ref2), lb + " partial mount == original truncated");
    expect_true(!b.mount_prefix_cow(id + 1000), lb + " unknown id -> false");
    store->release_prefix(id);
    store->release_prefix(id);  // stale release is a no-op
    a.reset_all(nullptr);
    b.reset_all(nullptr);
    acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.live_prefixes == 0, lb + " fully reclaimed");
}

// [P6] Mount on pool B must not sync pool A's dirty device scalars into its host mirrors.
void test_paged_scoped_dirty_sync() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P6] scoped dirty sync\n");
    Data d(c, 600, 61);
    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    BasinKvPool a, b, ref;
    a.init(c, store);
    b.init(c, store);
    ref.init(c);
    prefill(b, d, 0, 100);
    const uint64_t id = b.capture_prefix_cow(100);
    prefill(a, d, 0, 50);
    prefill(ref, d, 0, 50);
    const long long pos = 50;
    check_cuda(cudaMemcpy(d.d_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice), "p6 pos");
    for (int32_t l = 0; l < c.n_layers; ++l) a.append_decode_token_graph_f32(l, d.k(50), d.v(50), d.d_pos, nullptr);
    a.mark_device_state_dirty();
    expect_true(a.seq_len(0) == 50, "P6 dirty mirror before mount");
    expect_true(b.mount_prefix_cow(id, 40), "P6 mount on B");
    expect_true(a.seq_len(0) == 50, "P6 mount on B did not read A's device scalars");
    a.sync_host_state(nullptr);
    decode_eager(ref, d, 50, 51);
    expect_true(a.seq_len(0) == 51 && observe(a) == observe(ref), "P6 A still correct after its own sync");
    store->release_prefix(id);
    expect_consistent(*store, "P6");
}

// [P7] reserve() never syncs while promised blocks fit, even with real GPU commit work in flight.
void test_paged_reserve_conservative_no_sync() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P7] conservative reserve\n");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "P7 stream");
    Data d(c, 600, 71);
    auto store = BasinKvBlockStore::create(c, 1, 0, 100);
    // 1 seq * 2 layers * 40 blocks = 80 static blocks (create() clamps to static capacity).
    expect_true(store->capacity_blocks() == 80, "P7 capacity clamped to 1 seq * 2 layers * 40 = 80 blocks");
    BasinKvPool a;
    a.init(c, store);
    // Prefill 31 tokens (1 full block/layer = 2 blocks, free_at_sync=78), then submit real graph-style
    // decode across the block boundary (pos 31 -> 32) so bkv_paged_commit_block_kernel commits 2 more
    // blocks in flight on `st` (76 free once settled).
    prefill(a, d, 0, 31, -1, st);
    decode_graph(a, d, 31, 33, st, /*sync_after=*/false);
    expect_true(a.blocks_needed(1) == 2 * 2, "P7 blocks_needed conservative while GPU commit is in flight");
    store->reserve(10, st, /*allow_sync=*/false);
    store->reserve(10, st, /*allow_sync=*/false);
    // Remaining conservative allowance is 78 - 20 = 58 < 70, while actual free after sync is 76 >= 70.
    expect_throws<BasinKvPoolExhausted>([&] { store->reserve(70, st, false); },
                                        "P7 over-promise without sync throws");
    store->reserve(70, st, true);  // resync drains real in-flight commit and resets promises (76 >= 70)
    a.sync_host_state(st);
    expect_true(a.seq_len(0) == 33, "P7 real in-flight commit advanced seq_len");
    expect_true(a.blocks_needed(1) == 0 && a.blocks_needed(16) == 2,
                "P7 blocks_needed exact after syncing host lengths");
    expect_consistent(*store, "P7");
    cudaStreamDestroy(st);
}

// [P8] Pools hand their blocks back on destroy (including VRAM metadata sync); the store outlives pools;
// layout mismatches and foreign-store snapshot IDs are rejected (H2 & M4).
void test_paged_store_teardown_and_stale_release() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P8] teardown, layout validation, and foreign-store snapshot isolation\n");
    Data d(c, 600, 81);
    auto store = BasinKvBlockStore::create(c, 2, 0, 100);
    uint64_t id = 0;
    {
        BasinKvPool a;
        a.init(c, store);
        prefill(a, d, 0, 64);
        id = a.capture_prefix_cow(64);
    }
    auto acc = store->verify();
    expect_true(acc.consistent && acc.seq_refs == 0 && acc.prefix_refs == 8, "P8 destroyed pool returned its refs");
    {
        BasinKvPool b;
        b.init(c, store);
        expect_true(b.mount_prefix_cow(id), "P8 snapshot outlives the pool that captured it");
        store->release_prefix(id);
        b.reset_all(nullptr);
    }
    store->release_prefix(id);
    expect_true(store->free_blocks() == store->capacity_blocks(), "P8 all free");
    BasinKvPool c2;
    c2.init(c, store);
    store.reset();  // the pool keeps the store alive
    prefill(c2, d, 0, 64);
    c2.destroy();

    // H2: Complete snapshot-compatible layout validation on BasinKvPool::init(cfg, store).
    auto s2 = BasinKvBlockStore::create(c, 1, 0, 100);
    BasinKvPool e;
    {
        BasinKvConfig bad = c; bad.head_dim = 64;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 head_dim mismatch rejected");
    }
    {
        BasinKvConfig bad = c; bad.hot_quant = BasinHotQuant::kQ8_0;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 hot_quant mismatch rejected (H2)");
    }
    {
        BasinKvConfig bad = c; bad.index_mode = BasinIndexMode::kSphereInt4;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 index_mode mismatch rejected (H2)");
    }
    {
        BasinKvConfig bad = c; bad.sparse_blocks = c.sparse_blocks + 2;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 resident window mismatch rejected (H2)");
    }
    {
        BasinKvConfig bad = c; bad.summary_first_layer = 1;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 summary_first_layer mismatch rejected (H2)");
    }
    {
        BasinKvConfig bad = c; bad.max_seq_len = c.max_seq_len + 128;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 max_seq_len mismatch rejected (H2)");
    }
    {
        // Same rounded max_blocks() == 40, different exact max_seq_len (639 vs 640): must still reject!
        BasinKvConfig bad = c; bad.max_seq_len = c.max_seq_len - 1;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 exact max_seq_len (639 vs 640) mismatch rejected (H2)");
    }
    {
        BasinKvConfig bad = c; bad.rope_dim = 128;
        expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 effective_rope_dim mismatch rejected (H2)");
    }
    {
        BasinKvConfig nouva = c; nouva.disable_uva = true;
        expect_throws<std::invalid_argument>([&] { e.init(nouva, s2); }, "P8 paged without UVA rejected");
    }
    BasinKvPool f, g;
    f.init(c, s2);
    g.init(c);
    expect_throws<std::logic_error>([&] { g.copy_from(f, nullptr); }, "P8 copy_from across stores rejected");
    {
        BasinKvConfig bad_len = c; bad_len.max_seq_len = c.max_seq_len - 1;
        BasinKvConfig bad_rope = c; bad_rope.rope_dim = 128;
        BasinKvPool s_len, s_rope;
        s_len.init(bad_len);
        s_rope.init(bad_rope);
        expect_throws<std::invalid_argument>([&] { s_len.copy_from(g, nullptr); },
                                             "P8 copy_from exact max_seq_len mismatch rejected (H2)");
        expect_throws<std::invalid_argument>([&] { s_rope.copy_from(g, nullptr); },
                                             "P8 copy_from effective_rope_dim mismatch rejected (H2)");
    }

    // M4: Snapshot IDs are globally unique across stores; mounting a foreign store's snapshot ID fails.
    auto store_a = BasinKvBlockStore::create(c, 1, 0, 100);
    auto store_b = BasinKvBlockStore::create(c, 1, 0, 100);
    BasinKvPool pa, pb;
    pa.init(c, store_a);
    pb.init(c, store_b);
    prefill(pa, d, 0, 64);
    prefill(pb, d, 0, 64);
    const uint64_t id_a = pa.capture_prefix_cow(64);
    const uint64_t id_b = pb.capture_prefix_cow(64);
    expect_true(id_a != 0 && id_b != 0 && id_a != id_b, "P8 M4 cross-store snapshot IDs are distinct");
    expect_true(!store_b->has_prefix(id_a) && !pb.mount_prefix_cow(id_a, -1, nullptr),
                "P8 M4 store B rejects store A snapshot ID");
    expect_true(!store_a->has_prefix(id_b) && !pa.mount_prefix_cow(id_b, -1, nullptr),
                "P8 M4 store A rejects store B snapshot ID");
    store_a->release_prefix(id_a);
    store_b->release_prefix(id_b);
    expect_consistent(*store_a, "P8 store_a");
    expect_consistent(*store_b, "P8 store_b");
}

// [P9] Packed import and prefill that cannot get every block they need change nothing — both on
// append and on overwrite starting before seq_len (H4 atomic overwrite).
void test_paged_import_atomic_on_exhaustion() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    std::printf("[P9] atomic import & overwrite\n");
    Data d(c, 600, 91);
    BasinKvPool src;
    src.init(c);
    prefill(src, d, 0, 400);
    std::vector<uint8_t> rows(static_cast<size_t>(400) * src.packed_row_bytes());
    src.export_rows_packed(0, 0, 400, rows.data(), nullptr);
    auto store = BasinKvBlockStore::create(c, 1, 0, 20);
    BasinKvPool a;
    a.init(c, store);
    a.import_rows_packed(0, rows.data(), 0, 100, nullptr);
    const auto before = observe(a);
    const int32_t free_before = store->free_blocks();
    // 1) Append exhaustion:
    expect_throws<BasinKvPoolExhausted>(
        [&] { a.import_rows_packed(0, rows.data() + 100 * src.packed_row_bytes(), 100, 300, nullptr); },
        "P9 append import beyond the pool throws");
    expect_true(store->free_blocks() == free_before && observe(a) == before, "P9 failed append import changed nothing");
    // 2) H4 overwrite exhaustion (`first == 0 < seq_len`): must NOT truncate existing 100 rows!
    expect_throws<BasinKvPoolExhausted>(
        [&] { a.import_rows_packed(0, rows.data(), 0, 400, nullptr); },
        "P9 H4 overwrite import beyond the pool throws");
    expect_true(store->free_blocks() == free_before && observe(a) == before,
                "P9 H4 failed overwrite import preserved existing 100 rows");
    // 3) H4 prefill overwrite exhaustion (`start_pos == 0 < seq_len`): must NOT truncate existing 100 rows!
    expect_throws<BasinKvPoolExhausted>(
        [&] { a.append_prefill_chunk_f32(0, d.k(0), d.v(0), 0, 400, nullptr); },
        "P9 H4 overwrite prefill beyond the pool throws");
    expect_true(store->free_blocks() == free_before && observe(a) == before,
                "P9 H4 failed overwrite prefill preserved existing 100 rows");
    // 4) H4 shared-block overwrite exhaustion (a second live pool pins the 7 blocks so truncating frees 0):
    BasinKvPool holder;
    holder.init(c, store);
    holder.copy_from(a, nullptr);
    const int32_t free_shared = store->free_blocks();
    expect_throws<BasinKvPoolExhausted>(
        [&] { a.import_rows_packed(0, rows.data(), 0, 250, nullptr); },
        "P9 H4 shared-block overwrite import beyond free blocks throws");
    expect_true(store->free_blocks() == free_shared && observe(a) == before && observe(holder) == before,
                "P9 H4 failed shared overwrite preserved both pools");
    expect_consistent(*store, "P9");

    // 5) H4 multi-layer shared-block overwrite preflight: 2 layers each hold 32 shared rows (4 blocks
    //    shared with `peer`), only 1 free block remains, and replacing [0, 16) needs 2 blocks (1/layer).
    //    preflight_import_all_layers() MUST throw BEFORE mutating layer 0, leaving both pools,
    //    their block tables, and allocator accounting untouched.
    {
        BasinKvConfig c2 = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 2);
        c2.max_seq_len = 256;   // M = 16, W = 16 -> floor = 2 * 16 = 32 blocks
        Data d2(c2, 256, 92);
        auto st2 = BasinKvBlockStore::create(c2, 3, 0, 32);
        BasinKvPool p1, p2, filler;
        p1.init(c2, st2);
        p2.init(c2, st2);
        filler.init(c2, st2);
        prefill(p1, d2, 0, 32);                                    // 4 blocks (2/layer)
        p2.copy_from(p1, nullptr);                                 // shares all 4 blocks (rc=2)
        filler.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 224, nullptr); // 14 blocks
        filler.append_prefill_chunk_f32(1, d2.k(0), d2.v(0), 0, 208, nullptr); // 13 blocks -> 31 used, 1 free
        expect_true(st2->free_blocks() == 1, "P9b multi-layer setup leaves 1 free block");
        const auto p1_before = observe(p1);
        const auto p2_before = observe(p2);
        std::vector<int32_t> bt0_before, bt1_before;
        p1.read_block_table(0, bt0_before, nullptr);
        p1.read_block_table(1, bt1_before, nullptr);
        expect_throws<BasinKvPoolExhausted>([&] { p1.preflight_import_all_layers(0, 16, -1, nullptr); },
                                            "P9b H4 2-layer shared overwrite throws before mutating layer 0");
        std::vector<int32_t> bt0_after, bt1_after;
        p1.read_block_table(0, bt0_after, nullptr);
        p1.read_block_table(1, bt1_after, nullptr);
        expect_true(st2->free_blocks() == 1 && observe(p1) == p1_before && observe(p2) == p2_before &&
                        bt0_after == bt0_before && bt1_after == bt1_before,
                    "P9b H4 failed multi-layer overwrite preserved both pools and block tables");
        expect_consistent(*st2, "P9b");
    }

    // P9b-H1/H2:
    //  (a) Pending unflushed decode tail on lagging layer (Layer 0 has 17 rows with block 0 sealed;
    //      Layer 1 has 16 rows decoded eagerly with block 0 still unflushed) restoring [16, 17):
    //      needs 3 blocks (L0 blk 1 + L1 pending blk 0 + L1 blk 1). Uses strictly non-mutating
    //      observations before preflight (observe() would seal Layer 1's tail!), verifies failure at
    //      2 free blocks preserves Layer 0/1 intact, and verifies exact-capacity restore at 3 free blocks
    //      against an equivalently imported static reference.
    //  (b) Rollback across a block boundary with a discarded pending tail at zero free blocks
    //      (Layer 0 = 256 rows, Layer 1 = 272 rows with block 16 unflushed; restore [255, 256) must NOT
    //      flush discarded block 16 inside truncate_layer -> materialize_range_f16).
    //  (c) Prefix export_rows_packed() shorter than seq_len with an unmapped pending tail at zero free
    //      blocks must NOT flush the trailing tail beyond the exported prefix.
    //  (d) H2 over-bounds end_len safety in blocks_needed_to() and reserve_for_pools().
    {
        BasinKvConfig c2 = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 2);
        c2.max_seq_len = 288;   // M = 18, W = 16 -> floor = 36 blocks
        Data d2(c2, 288, 93);
        auto st3 = BasinKvBlockStore::create(c2, 3, 0, 36);
        BasinKvPool p, filler, ref, ref_imp;
        p.init(c2, st3);
        filler.init(c2, st3);
        ref.init(c2);
        ref_imp.init(c2);

        // Build packed row 16 from `ref` and apply identical import sequence to static `ref_imp`.
        ref.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 17, nullptr);
        for (int32_t t = 0; t < 17; ++t) ref.append_decode_token_f32(1, d2.k(t), d2.v(t), t, nullptr);
        const size_t pb = ref.packed_row_bytes();
        std::vector<uint8_t> row16_l0(pb), row16_l1(pb);
        ref.export_rows_packed(0, 16, 1, row16_l0.data(), nullptr);
        ref.export_rows_packed(1, 16, 1, row16_l1.data(), nullptr);
        ref_imp.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 16, nullptr);
        for (int32_t t = 0; t < 16; ++t) ref_imp.append_decode_token_f32(1, d2.k(t), d2.v(t), t, nullptr);
        ref_imp.import_rows_packed(0, row16_l0.data(), 16, 1, nullptr);
        ref_imp.import_rows_packed(1, row16_l1.data(), 16, 1, nullptr);

        // (a) Target pool `p`: Layer 0 has 17 rows (block 0 sealed = 1 cold block), Layer 1 has 16 rows
        //     via eager decode (block 0 still pending/unflushed = 0 cold blocks).
        p.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 17, nullptr);
        for (int32_t t = 0; t < 16; ++t) p.append_decode_token_f32(1, d2.k(t), d2.v(t), t, nullptr);
        std::vector<int32_t> bt0_b, bt1_b;
        p.read_block_table(0, bt0_b, nullptr);
        p.read_block_table(1, bt1_b, nullptr);
        expect_true(bt0_b[0] >= 0 && bt1_b[0] == -1, "P9b-H1 setup: L0 blk 0 sealed, L1 blk 0 unflushed");

        // Occupy 33 blocks in `filler` -> 1 + 33 = 34 used, 2 free (short of the 3 blocks needed).
        filler.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 272, nullptr);   // 17 blocks
        filler.append_prefill_chunk_f32(1, d2.k(0), d2.v(0), 0, 256, nullptr);   // 16 blocks -> 34 used, 2 free
        expect_true(st3->free_blocks() == 2, "P9b-H1 setup leaves 2 free blocks");
        // Strictly non-mutating check: do NOT call observe(p) here (materializing L1 would seal blk 0).
        expect_throws<BasinKvPoolExhausted>([&] { p.preflight_import_all_layers(16, 1, -1, nullptr); },
                                            "P9b-H1 pending-tail restore throws at 2 free blocks before mutating L0");
        std::vector<int32_t> bt0_a, bt1_a;
        p.read_block_table(0, bt0_a, nullptr);
        p.read_block_table(1, bt1_a, nullptr);
        expect_true(st3->free_blocks() == 2 && p.seq_len(0) == 17 && p.seq_len(1) == 16 &&
                        bt0_a == bt0_b && bt1_a == bt1_b && bt1_a[0] == -1,
                    "P9b-H1 failed pending-tail preflight preserved Layer 0 and unsealed Layer 1 intact");

        // Free 1 block (2 -> 3 free): complete preflight + pre-truncate + per-layer import succeeds bit-exact.
        filler.truncate_layer(1, 240, nullptr);
        expect_true(st3->free_blocks() == 3, "P9b-H1 exact-capacity setup has 3 free blocks");
        p.preflight_import_all_layers(16, 1, -1, nullptr);
        for (int32_t l = 0; l < 2; ++l)
            if (p.seq_len(l) > 16) p.truncate_layer(l, 16, nullptr);
        p.import_rows_packed(0, row16_l0.data(), 16, 1, nullptr);
        p.import_rows_packed(1, row16_l1.data(), 16, 1, nullptr);
        expect_true(st3->free_blocks() == 0 && observe(p) == observe(ref_imp),
                    "P9b-H1 exact-capacity pending-tail restore matches equivalently imported static reference");
        expect_consistent(*st3, "P9b-H1a");

        // (b) Rollback across a block boundary with a discarded pending tail at ZERO free blocks:
        //     Layer 0 has 256 rows (16 sealed blocks), Layer 1 has 272 rows (16 sealed blocks + pending
        //     unflushed decode block 16), filler holds 4 blocks -> 36/36 used (0 free).
        //     Restoring [255, 256) truncates both layers to 255 (calling materialize_range_f16(1, 240, 15))
        //     and reuses exclusive block 15 in place — MUST NOT flush discarded block 16!
        p.reset_all(nullptr);
        filler.reset_all(nullptr);
        ref_imp.reset_all(nullptr);
        p.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 256, nullptr);     // 16 blocks
        p.append_prefill_chunk_f32(1, d2.k(0), d2.v(0), 0, 256, nullptr);     // 16 blocks
        for (int32_t t = 256; t < 272; ++t) p.append_decode_token_f32(1, d2.k(t), d2.v(t), t, nullptr);
        filler.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 64, nullptr); // 4 blocks -> 36/36 (0 free)
        p.read_block_table(1, bt1_b, nullptr);
        expect_true(st3->free_blocks() == 0 && bt1_b[16] == -1,
                    "P9b-H1b setup: 0 free blocks with L1 block 16 pending/unflushed");
        p.preflight_import_all_layers(255, 1, -1, nullptr);
        for (int32_t l = 0; l < 2; ++l)
            if (p.seq_len(l) > 255) p.truncate_layer(l, 255, nullptr);
        p.import_rows_packed(0, row16_l0.data(), 255, 1, nullptr);
        p.import_rows_packed(1, row16_l1.data(), 255, 1, nullptr);
        ref_imp.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 256, nullptr);
        ref_imp.append_prefill_chunk_f32(1, d2.k(0), d2.v(0), 0, 256, nullptr);
        for (int32_t t = 256; t < 272; ++t) ref_imp.append_decode_token_f32(1, d2.k(t), d2.v(t), t, nullptr);
        ref_imp.truncate_layer(0, 255, nullptr);
        ref_imp.truncate_layer(1, 255, nullptr);
        ref_imp.import_rows_packed(0, row16_l0.data(), 255, 1, nullptr);
        ref_imp.import_rows_packed(1, row16_l1.data(), 255, 1, nullptr);
        expect_true(st3->free_blocks() == 0 && observe(p) == observe(ref_imp),
                    "P9b-H1b rollback with discarded pending tail succeeded at 0 free blocks bit-exact");
        expect_consistent(*st3, "P9b-H1b");

        // (c) Prefix export_rows_packed() shorter than seq_len with an unmapped pending tail at 0 free blocks
        //     must NOT flush the trailing pending block beyond the exported prefix.
        p.reset_all(nullptr);
        filler.reset_all(nullptr);
        ref.reset_all(nullptr);
        p.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 16, nullptr);     // 1 sealed block
        for (int32_t t = 16; t < 32; ++t) p.append_decode_token_f32(0, d2.k(t), d2.v(t), t, nullptr); // pending blk 1
        ref.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 16, nullptr);
        for (int32_t t = 16; t < 32; ++t) ref.append_decode_token_f32(0, d2.k(t), d2.v(t), t, nullptr);
        filler.append_prefill_chunk_f32(0, d2.k(0), d2.v(0), 0, 288, nullptr); // 18 blocks
        filler.append_prefill_chunk_f32(1, d2.k(0), d2.v(0), 0, 272, nullptr); // 17 blocks -> 36/36 (0 free)
        std::vector<uint8_t> exp16(16 * pb), exp16_ref(16 * pb), exp20(20 * pb), exp20_ref(20 * pb);
        p.export_rows_packed(0, 0, 16, exp16.data(), nullptr);
        ref.export_rows_packed(0, 0, 16, exp16_ref.data(), nullptr);
        p.export_rows_packed(0, 0, 20, exp20.data(), nullptr);
        ref.export_rows_packed(0, 0, 20, exp20_ref.data(), nullptr);
        p.read_block_table(0, bt0_a, nullptr);
        expect_true(st3->free_blocks() == 0 && bt0_a[1] == -1 && exp16 == exp16_ref && exp20 == exp20_ref,
                    "P9b-H1c prefix export_rows_packed() at 0 free blocks did not flush trailing pending tail");

        // (d) H2: Over-context end_len (> max_seq_len) must be clamped safely to max_blocks() in both helpers.
        filler.reset_all(nullptr);
        const int32_t need_at_max = p.blocks_needed_to(c2.max_seq_len);
        const int32_t need_over   = p.blocks_needed_to(c2.max_seq_len + 64);
        expect_true(need_over == need_at_max && need_over >= 0,
                    "P9b-H2 blocks_needed_to clamps end_len > max_seq_len safely");
        st3->reserve_for_pools({&p}, {c2.max_seq_len + 64}, nullptr);
        expect_consistent(*st3, "P9b-H1/H2");
    }
}

// [P10b] M2 regression: genuine device-side block exhaustion (NO verify(), NO test_fail_commit_after())
// on a cudaStreamNonBlocking stream — both eager decode and CUDA Graph replay — must be immediately
// visible to take_lost() and reserve(0) right after stream synchronization, reported exactly once.
void test_paged_real_device_oom_reporting() {
    BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    c.max_seq_len = 320;   // M = 20 blocks
    std::printf("[P10b] real device-side OOM reporting via take_lost() / reserve(0) without verify() (M2)\n");

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "P10b stream");
    Data d(c, 320, 105);
    auto store = BasinKvBlockStore::create(c, 2, 0, 20);
    BasinKvPool a, b;
    a.init(c, store); a.set_seq_tag(7);
    b.init(c, store); b.set_seq_tag(8);

    // Fill 19 blocks in `b` and 1 block in `a` (31 rows = 1 full block + 15 open rows) -> 0 free blocks!
    prefill(b, d, 0, 304, -1, st);
    prefill(a, d, 0, 31, -1, st);
    expect_true(store->free_blocks(st) == 0, "P10b setup leaves 0 free blocks");

    // 1) Eager unreserved decode across pos 31 -> 32 triggers genuine VRAM OOM #1 on `a` (tag 7).
    decode_eager(a, d, 31, 33, st);
    check_cuda(cudaStreamSynchronize(st), "P10b eager sync");
    // Call take_lost() directly WITHOUT calling verify() or test_fail_commit_after()!
    const std::vector<int32_t> lost1 = store->take_lost();
    expect_true(lost1 == std::vector<int32_t>{7}, "P10b M1/M2 take_lost() immediately sees genuine eager device OOM #1");
    expect_true(store->take_lost().empty(), "P10b M1/M2 take_lost() reports OOM #1 exactly once");

    // 2) M1 cycle check: free 1 block and execute a genuine SUCCESSFUL eager commit on the same
    //    nonblocking stream (pos 47 -> 48). Monotonic h_oom_ack must NOT report a stale/false OOM!
    b.truncate_layer(0, 288, st);
    expect_true(store->free_blocks(st) == 1, "P10b M1 freed 1 block for successful intermediate commit");
    decode_eager(a, d, 33, 49, st);
    check_cuda(cudaStreamSynchronize(st), "P10b successful commit sync");
    expect_true(store->take_lost().empty(), "P10b M1 successful commit after ack reports zero false OOM");
    expect_true(store->free_blocks(st) == 0, "P10b M1 successful commit consumed the 1 free block");

    // 3) CUDA Graph replay unreserved decode across pos 63 -> 64 triggers genuine VRAM OOM #2 inside a graph,
    //    detected immediately by reserve(0, st) right after cudaStreamSynchronize(st) (NO verify()!).
    decode_eager(a, d, 49, 63, st);
    const size_t kv_bytes = static_cast<size_t>(d.kv) * sizeof(float);
    float *d_ck = nullptr, *d_cv = nullptr;
    long long* d_p = nullptr;
    check_cuda(cudaMalloc(&d_ck, kv_bytes), "P10b ck");
    check_cuda(cudaMalloc(&d_cv, kv_bytes), "P10b cv");
    check_cuda(cudaMalloc(&d_p, sizeof(long long)), "P10b pos");
    a.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "P10b begin");
    a.append_decode_token_graph_f32(0, d_ck, d_cv, d_p, st);
    check_cuda(cudaStreamEndCapture(st, &graph), "P10b end");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "P10b inst");
    cudaGraphDestroy(graph);
    for (int32_t pos : {63, 64}) {
        check_cuda(cudaMemcpyAsync(d_p, &d.h_pos[pos], sizeof(long long), cudaMemcpyHostToDevice, st), "P10b p");
        check_cuda(cudaMemcpyAsync(d_ck, d.k(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P10b k");
        check_cuda(cudaMemcpyAsync(d_cv, d.v(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P10b v");
        check_cuda(cudaGraphLaunch(exec, st), "P10b launch");
        a.mark_device_state_dirty();
    }
    check_cuda(cudaStreamSynchronize(st), "P10b graph sync");
    bool saw_lost = false;
    try {
        store->reserve(0, st);
    } catch (const BasinKvBlockLost& e) {
        saw_lost = (e.seqs == std::vector<int32_t>{7}) && e.before_change;
    }
    expect_true(saw_lost, "P10b M1/M2 reserve(0) immediately reports genuine CUDA Graph device OOM #2 without verify()");
    expect_true(store->take_lost().empty(), "P10b M1/M2 OOM #2 cleared after reserve(0) report");

    cudaGraphExecDestroy(exec);
    cudaFree(d_p);
    cudaFree(d_cv);
    cudaFree(d_ck);
    a.reset_all(st);
    b.reset_all(st);
    auto acc = store->verify(st);
    expect_true(acc.consistent && !acc.oom_flag && acc.used_blocks == 0, "P10b fully reclaimed and clean");
    cudaStreamDestroy(st);
}

// [P10] A commit kernel that loses a block (test hook) on a cudaStreamNonBlocking stream (L2/M2):
// only that sequence is reported, through reserve() and through a fence; the other sequence is
// untouched, and the lost one recovers cleanly.
void test_paged_block_lost() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P10] block lost (non-blocking stream)\n");
    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "P10 stream");
    Data d(c, 600, 101);
    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    BasinKvPool a, b, rb;
    a.init(c, store);
    b.init(c, store);
    rb.init(c);
    a.set_seq_tag(3);
    b.set_seq_tag(4);
    prefill(b, d, 0, 100, -1, st);
    prefill(rb, d, 0, 100, -1, st);
    prefill(a, d, 0, 15, -1, st);
    store->test_fail_commit_after(1);
    decode_eager(a, d, 15, 40, st);
    expect_true(store->verify(st).oom_flag, "P10 the hook sets a's flag on non-blocking stream");
    try {
        store->reserve(0, st);
        expect_true(false, "P10 reserve reports the lost block");
    } catch (const BasinKvBlockLost& e) {
        expect_true(e.seqs == std::vector<int32_t>{3} && e.before_change, "P10 reserve names a only");
    }
    a.reset_all(st);
    auto acc = store->verify(st);
    expect_true(acc.consistent && !acc.oom_flag, "P10 consistent after a starts again");
    expect_true(observe(b, st) == observe(rb, st), "P10 the other sequence is untouched");
    BasinKvPool ra;
    ra.init(c);
    prefill(a, d, 0, 40, -1, st);
    prefill(ra, d, 0, 40, -1, st);
    expect_true(observe(a, st) == observe(ra, st), "P10 the lost sequence reads its rows again");
    store->test_fail_commit_after(1);
    decode_eager(a, d, 40, 70, st);
    try {
        (void) b.capture_prefix_cow(100, st);
        expect_true(false, "P10 a fence reports the lost block");
    } catch (const BasinKvBlockLost& e) {
        expect_true(e.seqs == std::vector<int32_t>{3}, "P10 the fence names a only");
    }
    a.reset_all(st);
    expect_true(observe(b, st) == observe(rb, st), "P10 b untouched by the failed capture");
    expect_consistent(*store, "P10");
    cudaStreamDestroy(st);
}

// [P11] An MTP-like layer lagging the trunk by several blocks, two sequences, a pool cut to what the promise needs.
void test_paged_lagging_layer_reserve() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P11] lagging layer reserve\n");
    Data d(c, 600, 111);
    const auto setup = [&](BasinKvPool& p, const std::shared_ptr<BasinKvBlockStore>& st) {
        p.init(c, st);
        prefill(p, d, 0, 64, 1);  // trunk at 64
        prefill(p, d, 0, 16, 2);  // lagging layer at 16 (3 blocks behind)
    };
    const auto writes = [&](BasinKvPool& p) {
        for (int32_t t = 16; t < 80; ++t) {
            p.append_decode_token_f32(1, d.k(t), d.v(t), t, nullptr);
            p.submit_lookahead_f32(1, d.qq(t), nullptr);
        }
        for (int32_t t = 64; t < 80; ++t) {
            p.append_decode_token_f32(0, d.k(t), d.v(t), t, nullptr);
            p.submit_lookahead_f32(0, d.qq(t), nullptr);
        }
    };
    int32_t need = 0, used = 0;
    {
        auto probe = BasinKvBlockStore::create(c, 2, 0, 200);
        BasinKvPool a, b;
        setup(a, probe);
        setup(b, probe);
        need = a.blocks_needed_to(80) + b.blocks_needed_to(80);
        used = probe->verify().used_blocks;
        expect_true(a.blocks_needed_to(80) > a.blocks_needed(16), "P11 the lagging layer raises the need");
    }
    {
        auto store = BasinKvBlockStore::create(c, 2, 0, used + need);
        BasinKvPool a, b;
        setup(a, store);
        setup(b, store);
        store->reserve(need, nullptr);
        writes(a);
        writes(b);
        auto acc = store->verify();
        expect_true(!acc.oom_flag && acc.consistent, "P11 the promise covered both sequences' writes");
    }
    {
        auto store = BasinKvBlockStore::create(c, 2, 0, used + need - 1);
        BasinKvPool a, b;
        setup(a, store);
        setup(b, store);
        const auto before = observe(a);
        expect_throws<BasinKvPoolExhausted>([&] { store->reserve(need, nullptr); }, "P11 one block short throws");
        expect_true(observe(a) == before && !store->verify().oom_flag, "P11 the throw changed nothing");
    }
}

// [P12] Compact CoW prefix capture from a long sequence scales with prefix length and leaves original unchanged.
void test_paged_cow_compact_prefix() {
    BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    c.max_seq_len = 2560;
    std::printf("[P12] compact CoW prefix\n");
    Data d(c, 2400, 121);
    auto store = BasinKvBlockStore::create(c, 2, 0, 600);
    BasinKvPool a, b, ref;
    a.init(c, store);
    b.init(c, store);
    ref.init(c);
    prefill(a, d, 0, 2000);
    decode_eager(a, d, 2000, 2010);
    prefill(ref, d, 0, 2000);
    decode_eager(ref, d, 2000, 2010);
    const auto orig = observe(a);
    const int32_t prefix = 70;  // inside the hot window, with an open block
    const uint64_t small = a.capture_prefix_cow(prefix);
    expect_true(small != 0 && observe(a) == orig, "P12 capture leaves the original unchanged");
    const auto acc = store->verify();
    expect_true(acc.consistent && acc.prefix_refs <= c.n_layers * ((prefix + c.block_size - 1) / c.block_size),
                "P12 the snapshot holds only the prefix's blocks (" + std::to_string(acc.prefix_refs) + ")");
    const uint64_t full = a.capture_prefix_cow(2010);
    expect_true(store->prefix_bytes(small) * 2 < store->prefix_bytes(full),
                "P12 snapshot bytes scale with the prefix (" + std::to_string(store->prefix_bytes(small)) + " vs " +
                    std::to_string(store->prefix_bytes(full)) + ")");
    expect_true(b.mount_prefix_cow(small, -1), "P12 mount");
    ref.truncate_all(prefix, nullptr);
    decode_eager(b, d, prefix, prefix + 300);
    decode_eager(ref, d, prefix, prefix + 300);
    expect_true(observe(b) == observe(ref), "P12 mount + continue == truncate the original + continue");
    decode_eager(a, d, 2010, 2030);
    store->release_prefix(small);
    store->release_prefix(full);
    a.reset_all(nullptr);
    b.reset_all(nullptr);
    const auto end = store->verify();
    expect_true(end.consistent && end.used_blocks == 0, "P12 fully reclaimed");
}

// [P13] Real CUDA Graph capture + replay on a cudaStreamNonBlocking stream across multiple block
// boundaries, including a GPU-side CoW fault inside the replayed graph on a shared open block.
void test_paged_cuda_graph_capture_and_replay(const BasinKvConfig& c) {
    const std::string lb = "P13 cuda_graph " + mode_label(c);
    std::printf("[P13] %s\n", lb.c_str());

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "P13 stream");

    Data d(c, 400, 131);
    const int32_t init_len = 244;   // 15 full blocks + 4 partial rows in block 15
    const int32_t steps = 64;       // replay across pos 244 -> 308 (crosses W*B=256 and 4 block boundaries)
    const size_t kv_bytes = static_cast<size_t>(d.kv) * sizeof(float);
    const size_t q_bytes = static_cast<size_t>(d.q) * sizeof(float);

    float *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_cur_k, kv_bytes), "P13 cur_k");
    check_cuda(cudaMalloc(&d_cur_v, kv_bytes), "P13 cur_v");
    check_cuda(cudaMalloc(&d_cur_q, q_bytes), "P13 cur_q");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "P13 pos");

    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    BasinKvPool ref, pg, snap_check;
    ref.init(c);
    pg.init(c, store);
    snap_check.init(c, store);

    // Seed ref via prefill, then import packed rows [0..244) into pg so block 15 is ALREADY mapped
    // in pg's cold block table (host_valid_rows == 244). Capturing a CoW snapshot raises block 15's
    // refcount to 2 in VRAM, forcing a genuine GPU-side CoW fault inside the captured CUDA Graph at pos 256!
    prefill(ref, d, 0, init_len, -1, st);
    const size_t pb = ref.packed_row_bytes();
    std::vector<uint8_t> packed(static_cast<size_t>(init_len) * pb);
    for (int32_t l = 0; l < c.n_layers; ++l) {
        ref.export_rows_packed(l, 0, init_len, packed.data(), st);
        pg.import_rows_packed(l, packed.data(), 0, init_len, st);
    }
    const Snapshot ref_at_snap = observe(pg, st);
    const uint64_t snap_id = pg.capture_prefix_cow(init_len, st);
    expect_true(snap_id != 0, lb + " CoW snap captured");

    std::vector<int32_t> bt_before;
    pg.read_block_table(0, bt_before, st);
    const int32_t shared_blk15 = bt_before[15];
    expect_true(shared_blk15 >= 0, lb + " block 15 mapped and shared before graph capture");

    // Also run eager reference from the exact same imported state so FP16/host-quant state is identical.
    BasinKvPool eager_ref;
    eager_ref.init(c);
    for (int32_t l = 0; l < c.n_layers; ++l) {
        ref.export_rows_packed(l, 0, init_len, packed.data(), st);
        eager_ref.import_rows_packed(l, packed.data(), 0, init_len, st);
    }

    // Reserve blocks for all replay steps before capture (no sync during replay).
    store->reserve(pg.blocks_needed_to(init_len + steps), st);

    // Capture ONE fixed CUDA Graph in exact production order: append -> lookahead per layer, then join.
    pg.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "P13 begin capture");
    for (int32_t l = 0; l < c.n_layers; ++l) {
        pg.append_decode_token_graph_f32(l, d_cur_k, d_cur_v, d_pos, st);
        pg.submit_lookahead_graph_f32(l, d_cur_q, st);
    }
    pg.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "P13 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "P13 instantiate");
    cudaGraphDestroy(graph);

    for (int32_t s = 0; s < steps; ++s) {
        const int32_t pos = init_len + s;
        // Static eager reference step in matching production order
        for (int32_t l = 0; l < c.n_layers; ++l) {
            eager_ref.append_decode_token_f32(l, d.k(pos), d.v(pos), pos, st);
            eager_ref.submit_lookahead_f32(l, d.qq(pos), st);
        }
        // Paged CUDA Graph replay step (zero re-recording, zero host sync per step!)
        check_cuda(cudaMemcpyAsync(d_pos, &d.h_pos[pos], sizeof(long long), cudaMemcpyHostToDevice, st), "P13 pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d.k(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P13 ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d.v(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P13 cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d.qq(pos), q_bytes, cudaMemcpyDeviceToDevice, st), "P13 cq");
        check_cuda(cudaGraphLaunch(exec, st), "P13 launch");
        pg.mark_device_state_dirty();
    }

    expect_true(observe(pg, st) == observe(eager_ref, st), lb + " graph replay == static eager bit-exact");

    // Verify block 15 was CoW-faulted to a new physical block while snap_id preserved the original!
    std::vector<int32_t> bt_after;
    pg.read_block_table(0, bt_after, st);
    expect_true(bt_after[15] >= 0 && bt_after[15] != shared_blk15,
                lb + " GPU commit inside CUDA Graph CoW-faulted shared block 15");
    expect_true(snap_check.mount_prefix_cow(snap_id, -1, st), lb + " mount preserved snapshot");
    expect_true(observe(snap_check, st) == ref_at_snap, lb + " CoW snapshot untouched by graph replay fault");

    store->release_prefix(snap_id, st);
    pg.reset_all(st);
    snap_check.reset_all(st);
    const auto acc = store->verify(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == acc.capacity, lb + " fully reclaimed");

    cudaGraphExecDestroy(exec);
    cudaFree(d_pos);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaStreamDestroy(st);
}

// [P13b] H1 regression: tight-capacity 40-block pool with per-step two-phase reservation during
// uninterrupted CUDA Graph decode all the way from 256 -> 640 tokens (zero premature exhaustion).
void test_paged_cuda_graph_tight_per_step_reserve() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    std::printf("[P13b] tight-pool per-step reserve during CUDA Graph decode (H1)\n");

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "P13b stream");

    const int32_t init_len = 256;
    const int32_t steps = 384;   // 256 -> 640 (exactly 40 physical blocks, zero slack)
    Data d(c, init_len + steps, 135);
    const size_t kv_bytes = static_cast<size_t>(d.kv) * sizeof(float);
    const size_t q_bytes = static_cast<size_t>(d.q) * sizeof(float);

    float *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_cur_k, kv_bytes), "P13b ck");
    check_cuda(cudaMalloc(&d_cur_v, kv_bytes), "P13b cv");
    check_cuda(cudaMalloc(&d_cur_q, q_bytes), "P13b cq");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "P13b pos");

    auto store = BasinKvBlockStore::create(c, 1, 0, 40);
    BasinKvPool pg, ref;
    pg.init(c, store);
    ref.init(c);
    prefill(pg, d, 0, init_len, -1, st);
    prefill(ref, d, 0, init_len, -1, st);

    pg.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "P13b begin");
    pg.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, d_pos, st);
    pg.submit_lookahead_graph_f32(0, d_cur_q, st);
    pg.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "P13b end");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "P13b inst");
    cudaGraphDestroy(graph);

    int resyncs = 0;
    for (int32_t s = 0; s < steps; ++s) {
        const int32_t pos = init_len + s;
        // Mirrors basinkv_reserve_cold(): zero-sync fast path, falling back to sync_host_state + reserve.
        try {
            store->reserve(pg.blocks_needed_to(pos + 1), st, /*allow_sync=*/false);
        } catch (const BasinKvPoolExhausted&) {
            ++resyncs;
            pg.sync_host_state(st);
            store->reserve(pg.blocks_needed_to(pos + 1), st, /*allow_sync=*/true);
        }
        ref.append_decode_token_f32(0, d.k(pos), d.v(pos), pos, st);
        ref.submit_lookahead_f32(0, d.qq(pos), st);
        check_cuda(cudaMemcpyAsync(d_pos, &d.h_pos[pos], sizeof(long long), cudaMemcpyHostToDevice, st), "P13b pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d.k(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P13b ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d.v(pos), kv_bytes, cudaMemcpyDeviceToDevice, st), "P13b cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d.qq(pos), q_bytes, cudaMemcpyDeviceToDevice, st), "P13b cq");
        check_cuda(cudaGraphLaunch(exec, st), "P13b launch");
        pg.mark_device_state_dirty();
    }

    expect_true(resyncs > 0 && resyncs < steps,
                "P13b exercised both zero-sync fast path and tight-pool sync fallback (" + std::to_string(resyncs) + ")");
    expect_true(observe(pg, st) == observe(ref, st), "P13b tight-pool 640-token graph decode bit-exact");
    // Capturing at 640 seals the final 40th block -> exactly 40/40 blocks used, zero premature OOM.
    const uint64_t snap_id = pg.capture_prefix_cow(init_len + steps, st);
    expect_true(snap_id != 0, "P13b capture_prefix_cow(640) succeeds on exact 40-block pool");
    auto acc = store->verify(st);
    expect_true(acc.consistent && acc.used_blocks == 40 && acc.free_blocks == 0,
                "P13b all 40 blocks accounted for with zero leaks");
    store->release_prefix(snap_id, st);
    pg.reset_all(st);
    acc = store->verify(st);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 40, "P13b fully reclaimed");

    cudaGraphExecDestroy(exec);
    cudaFree(d_pos);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaStreamDestroy(st);
}

// [P13c] H3 regression: LRU snapshot eviction inside prepare_write_range() drops refcount of a
// shared partial block from 2 -> 1 so the block is reused in place; unused fresh blocks must be
// returned rather than leaked.
void test_paged_evict_during_prepare_write_range_no_leak() {
    BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    c.max_seq_len = 320;   // M = 20 blocks
    std::printf("[P13c] prepare_write_range LRU eviction reuse leak regression (H3)\n");

    Data d(c, 320, 139);
    BasinKvPool src;
    src.init(c);
    prefill(src, d, 0, 272);
    std::vector<uint8_t> packed(static_cast<size_t>(272) * src.packed_row_bytes());
    src.export_rows_packed(0, 0, 272, packed.data(), nullptr);

    auto store = BasinKvBlockStore::create(c, 2, 0, 20);
    BasinKvPool a, b;
    a.init(c, store);
    b.init(c, store);
    a.import_rows_packed(0, packed.data(), 0, 272, nullptr);   // 17 blocks [0..16]
    const uint64_t snap_id = a.capture_prefix_cow(272);        // all 17 blocks refcount == 2
    a.truncate_layer(0, 244, nullptr);                         // block 16 now snap-only (rc=1); block 15 still shared (rc=2)
    prefill(b, d, 0, 32);                                      // 2 blocks -> 19 used, 1 free!
    expect_true(store->free_blocks() == 1, "P13c setup leaves exactly 1 free block");

    // Importing rows [244, 264) writes logical blocks [15, 17):
    // prepare_write_range computes need=2 (block 15 shared + block 16 unmapped), lease_raw(2) evicts
    // snap_id (freeing block 16 and making block 15 exclusive rc=1), so block 15 reuses `old` and the
    // extra leased block MUST be decref'd cleanly instead of leaking!
    a.import_rows_packed(0, packed.data() + 244 * src.packed_row_bytes(), 244, 20, nullptr);
    expect_true(!store->has_prefix(snap_id), "P13c LRU evicted snap_id inside prepare_write_range");
    auto acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == 19 && acc.free_blocks == 1,
                "P13c unused fresh block returned cleanly (no physical block leak)");
    a.reset_all(nullptr);
    b.reset_all(nullptr);
    acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 20, "P13c fully reclaimed");
}

// [P13d] H1 regression: exact-capacity zero-slack packed-import extension (319 -> 320 rows in a
// 20-block pool), both without a snapshot (already-owned exclusive tail block needs 0 blocks) and
// with a CoW snapshot holding all 20 blocks (eviction makes tail block exclusive for zero-block reuse).
void test_paged_exact_capacity_partial_import_and_cow_reuse() {
    BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    c.max_seq_len = 320;   // M = 20 blocks
    std::printf("[P13d] exact-capacity partial-import extension & zero-slack CoW reuse (H1)\n");

    Data d(c, 320, 138);
    BasinKvPool src;
    src.init(c);
    prefill(src, d, 0, 320);
    const size_t pb = src.packed_row_bytes();
    std::vector<uint8_t> packed(static_cast<size_t>(320) * pb);
    src.export_rows_packed(0, 0, 320, packed.data(), nullptr);

    auto store = BasinKvBlockStore::create(c, 1, 0, 20);
    BasinKvPool a;
    a.init(c, store);

    // 1) Without snapshot: importing 319 rows exclusively owns all 20 blocks (free == 0).
    //    Extending to 320 rows reuses exclusive block 19 -> blocks_needed_to(320) MUST be 0!
    a.import_rows_packed(0, packed.data(), 0, 319, nullptr);
    expect_true(store->free_blocks() == 0, "P13d 319-row import fills exact 20-block pool");
    expect_true(a.blocks_needed_to(320) == 0, "P13d H1 exclusive partial tail needs 0 new blocks for row 319");
    store->reserve_for_pools({&a}, {320}, nullptr);
    a.import_rows_packed(0, packed.data() + 319 * pb, 319, 1, nullptr);
    expect_true(observe(a) == observe(src), "P13d extended 320 rows match static reference bit-exact");

    // 2) With CoW snapshot at 319 (all 20 blocks rc==2, free==0, snapshot has NO exclusive blocks):
    //    reserve_for_pools() and prepare_write_range() must recognize that evicting the snapshot
    //    makes block 19 exclusive (0 free blocks needed) instead of throwing BasinKvPoolExhausted!
    a.reset_all(nullptr);
    a.import_rows_packed(0, packed.data(), 0, 319, nullptr);
    const uint64_t snap1 = a.capture_prefix_cow(319);
    expect_true(snap1 != 0 && store->free_blocks() == 0, "P13d CoW snap captured at zero free blocks");
    store->reserve_for_pools({&a}, {320}, nullptr);
    expect_true(!store->has_prefix(snap1), "P13d H1 reserve_for_pools evicted snapshot for zero-slack CoW reuse");

    // Also test direct prepare_write_range() CoW reuse at zero free blocks:
    const uint64_t snap2 = a.capture_prefix_cow(319);
    expect_true(snap2 != 0 && store->free_blocks() == 0, "P13d second CoW snap captured at zero free blocks");
    a.import_rows_packed(0, packed.data() + 319 * pb, 319, 1, nullptr);
    expect_true(!store->has_prefix(snap2), "P13d H1 prepare_write_range evicted snapshot for zero-slack CoW reuse");
    expect_true(observe(a) == observe(src), "P13d zero-slack CoW reuse extension bit-exact");

    a.reset_all(nullptr);
    auto acc = store->verify();
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == 20, "P13d fully reclaimed");

    // 3) M3: Two live writers sharing a sealed block with rc == 2 and only 1 free block (0 snapshots):
    //    advancing both past the boundary needs only 1 CoW block (first drops rc 2 -> 1; second reuses
    //    the original block in place), so aggregate reserve_for_pools({&a, &b}, {17, 17}) MUST succeed!
    {
        auto st_m3 = BasinKvBlockStore::create(c, 3, 0, 20);
        BasinKvPool pa, pb_pool, pfill;
        pa.init(c, st_m3);
        pb_pool.init(c, st_m3);
        pfill.init(c, st_m3);
        prefill(pa, d, 0, 16);        // 1 sealed block (rc == 1)
        pb_pool.copy_from(pa);        // shares block 0 (rc == 2, still 1 used block)
        prefill(pfill, d, 0, 288);    // 18 blocks -> 19 used, 1 free, 0 snapshots
        expect_true(st_m3->free_blocks() == 1, "P13d-M3 setup leaves 1 free block with rc==2 shared block");
        st_m3->reserve_for_pools({&pa, &pb_pool}, {17, 17}, nullptr);
        decode_eager(pa, d, 16, 17);
        decode_eager(pb_pool, d, 16, 17);
        expect_true(st_m3->free_blocks() == 0 && st_m3->take_lost().empty(),
                    "P13d-M3 two live writers sharing rc==2 block succeeded with 1 free block and zero OOM");
        pa.reset_all(nullptr);
        pb_pool.reset_all(nullptr);
        pfill.reset_all(nullptr);
        expect_consistent(*st_m3, "P13d-M3");
    }
}

// [P14] Multi-session CoW concurrency across TWO independent cudaStreamNonBlocking streams (M1/M8):
// 3 concurrent sequences share a captured system prefix in a pool much smaller than 3x static,
// diverge independently via eager (st0) and unsynced graph-style decode (st1), verify cross-stream
// copy_from() from a dirty pool on another stream, stay bit-exact with static pools, and reclaim cleanly.
void test_paged_multiseq_cow_concurrency() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kQ8_0);
    std::printf("[P14] multi-session CoW concurrency on two independent non-blocking streams\n");

    cudaStream_t st0 = nullptr, st1 = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking), "P14 stream0");
    check_cuda(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking), "P14 stream1");

    const int32_t prefix_len = 280;  // > W*B=256 (17 full blocks + 8 open rows per layer => 34 cold blocks)
    const int32_t diverge = 64;      // +4 blocks/layer/seq => 3 seqs need 34 + 3*10 = 64 blocks (< 3*44 = 132!)
    Data d_sys(c, prefix_len, 140);
    Data d0(c, prefix_len + diverge, 141);
    Data d1(c, prefix_len + diverge, 142);
    Data d2(c, prefix_len + diverge, 143);

    // Pool capacity 90 blocks: well below 3 * (2 * 40) = 240 static blocks, and below 3 * 44 = 132 unshared blocks.
    auto store = BasinKvBlockStore::create(c, 3, 0, 90);
    BasinKvPool p0, p1, p2, p1_clone;
    BasinKvPool r0, r1, r2;
    p0.init(c, store); p0.set_seq_tag(0);
    p1.init(c, store); p1.set_seq_tag(1);
    p2.init(c, store); p2.set_seq_tag(2);
    p1_clone.init(c, store); p1_clone.set_seq_tag(3);
    r0.init(c); r1.init(c); r2.init(c);

    prefill(p0, d_sys, 0, prefix_len, -1, st0);
    prefill(r0, d_sys, 0, prefix_len, -1, st0);
    prefill(r1, d_sys, 0, prefix_len, -1, st1);
    prefill(r2, d_sys, 0, prefix_len, -1, st0);

    const int32_t prefix_blocks = store->verify(st0).used_blocks;
    const uint64_t sys_id = p0.capture_prefix_cow(prefix_len, st0);
    expect_true(sys_id != 0, "P14 captured shared prefix");
    expect_true(p1.mount_prefix_cow(sys_id, -1, st1) && p2.mount_prefix_cow(sys_id, -1, st0),
                "P14 mounted shared prefix on seq 1 (st1) and seq 2 (st0)");

    auto acc = store->verify(st0);
    expect_true(acc.consistent && acc.used_blocks == prefix_blocks && acc.total_refs == 4 * prefix_blocks,
                "P14 3 live seqs + 1 snapshot share the exact same physical blocks");

    // Pre-reserve headroom for concurrent divergence so p1 can run graph-style decode continuously on st1
    // without syncing host state between chunks while p0 and p2 run on independent stream st0.
    store->reserve(p0.blocks_needed_to(prefix_len + diverge) + p1.blocks_needed_to(prefix_len + diverge) +
                       p2.blocks_needed_to(prefix_len + diverge),
                   st0);
    for (int32_t step = 0; step < diverge; step += 16) {
        const int32_t a = prefix_len + step;
        const int32_t b = a + 16;
        decode_eager(p0, d0, a, b, st0);
        decode_graph(p1, d1, a, b, st1, /*sync_after=*/false);
        decode_eager(p2, d2, a, b, st0);
        decode_eager(r0, d0, a, b, st0);
        decode_graph(r1, d1, a, b, st1, /*sync_after=*/false);
        decode_eager(r2, d2, a, b, st0);
    }

    // M1 cross-stream copy_from() on st0 while p1 is STILL dirty & executing on independent stream st1!
    p1_clone.copy_from(p1, st0);
    expect_true(observe(p1_clone, st0) == observe(r1, st1),
                "P14 M1 cross-stream copy_from() from dirty pool on st1 is bit-exact");
    p1_clone.reset_all(st0);

    // M1a: Eager short-context decode strictly mid-block (pos 0..9) on a non-paged pool (S == nullptr,
    // so NO store-level touch_stream()/fence() exists — ONLY per-pool record_write_stream() / fence_writers()
    // guards st1!) followed immediately by copy_from() on independent stream st0.
    {
        BasinKvPool ps_m1a, ps_m1a_clone, pe, re;
        ps_m1a.init(c);
        ps_m1a_clone.init(c);
        pe.init(c, store);
        re.init(c);
        decode_eager(ps_m1a, d0, 0, 10, st1);
        ps_m1a_clone.copy_from(ps_m1a, st0);   // immediately on st0 with NO manual sync of st1
        decode_eager(re, d0, 0, 10, st0);
        expect_true(observe(ps_m1a_clone, st0) == observe(re, st0),
                    "P14 M1a cross-stream copy_from() after mid-block eager decode is bit-exact");
        // M1b: Full-block prefill on st1 (dirty == false) -> immediate export_rows_packed() on st0 for the
        // LAST submitted layer (no subsequent layer allocation can synchronize st1 via push_meta_if_dirty()).
        std::vector<uint8_t> exp_pg(static_cast<size_t>(128) * pe.packed_row_bytes());
        std::vector<uint8_t> exp_ref(exp_pg.size());
        pe.reset_all(st0);
        re.reset_all(st0);
        prefill(pe, d0, 0, 128, -1, st1);
        const int32_t last_layer = c.n_layers - 1;
        pe.export_rows_packed(last_layer, 0, 128, exp_pg.data(), st0);
        prefill(re, d0, 0, 128, -1, st0);
        re.export_rows_packed(last_layer, 0, 128, exp_ref.data(), st0);
        expect_true(exp_pg == exp_ref,
                    "P14 M1b cross-stream export_rows_packed() of last submitted layer after prefill is byte-exact");
        // M2: Pending-tail seal triggered inside materialize_range_f16() on st1 (on a static pool where
        // S == nullptr) must record st1 via record_write_stream() before a cross-stream copy on st0.
        BasinKvPool ps, ps_clone;
        ps.init(c);
        ps_clone.init(c);
        decode_eager(ps, d0, 0, 16, st0);
        re.reset_all(st0);
        decode_eager(re, d0, 0, 16, st0);
        uint16_t *mk = nullptr, *mv = nullptr;
        const size_t mbytes = static_cast<size_t>(16) * static_cast<size_t>(d0.kv) * sizeof(uint16_t);
        check_cuda(cudaMalloc(&mk, mbytes), "P14 M2 mk");
        check_cuda(cudaMalloc(&mv, mbytes), "P14 M2 mv");
        for (int32_t l = 0; l < c.n_layers; ++l) ps.materialize_range_f16(l, 0, 16, mk, mv, st1);
        ps_clone.copy_from(ps, st0);
        expect_true(observe(ps_clone, st0) == observe(re, st0),
                    "P14 M2 cross-stream copy_from() after pending-tail materialize_range_f16() is bit-exact");
        check_cuda(cudaStreamSynchronize(st1), "P14 M2 free sync");
        cudaFree(mv);
        cudaFree(mk);
        pe.reset_all(st1);
    }

    expect_true(observe(p0, st0) == observe(r0, st0), "P14 seq 0 bit-exact vs static");
    expect_true(observe(p1, st1) == observe(r1, st1), "P14 seq 1 bit-exact vs static");
    expect_true(observe(p2, st0) == observe(r2, st0), "P14 seq 2 bit-exact vs static");

    // Verify physical block sharing on prefix [0..16] and divergence on suffix [17..20].
    std::vector<int32_t> bt0, bt1, bt2;
    p0.read_block_table(0, bt0, st0);
    p1.read_block_table(0, bt1, st1);
    p2.read_block_table(0, bt2, st0);
    bool prefix_shared = true;
    for (int32_t b = 0; b < prefix_len / c.block_size; ++b) {
        if (bt0[b] < 0 || bt0[b] != bt1[b] || bt0[b] != bt2[b]) prefix_shared = false;
    }
    expect_true(prefix_shared, "P14 all 3 sequences still share physical prefix blocks after divergence");
    const int32_t suf_b = prefix_len / c.block_size + 1;
    expect_true(bt0[suf_b] >= 0 && bt1[suf_b] >= 0 && bt2[suf_b] >= 0 &&
                bt0[suf_b] != bt1[suf_b] && bt1[suf_b] != bt2[suf_b] && bt0[suf_b] != bt2[suf_b],
                "P14 diverged suffix blocks are distinct physical blocks");

    acc = store->verify(st0);
    const int32_t single_seq_blocks = c.n_layers * ((prefix_len + diverge) / c.block_size);
    expect_true(acc.consistent && acc.used_blocks < 3 * single_seq_blocks,
                "P14 peak cold blocks (" + std::to_string(acc.used_blocks) + ") < 3x unshared (" +
                    std::to_string(3 * single_seq_blocks) + ")");

    store->release_prefix(sys_id, st0);
    p0.reset_all(st0);
    p1.reset_all(st1);
    p2.reset_all(st0);
    acc = store->verify(st0);
    expect_true(acc.consistent && acc.used_blocks == 0 && acc.free_blocks == acc.capacity, "P14 fully reclaimed");
    cudaStreamDestroy(st1);
    cudaStreamDestroy(st0);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("poly_basinkv_paged_test: no CUDA GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    if (prop.canMapHostMemory == 0) {
        std::printf("poly_basinkv_paged_test: GPU 0 (%s) lacks canMapHostMemory (skipping)\n", prop.name);
        return 77;
    }
    std::printf("poly_basinkv_paged_test: running on GPU 0 (%s, CC %d.%d)\n", prop.name, prop.major, prop.minor);

    test_sizing();
    for (BasinHotQuant hot : {BasinHotQuant::kF16, BasinHotQuant::kQ8_0}) {
        test_paged_vs_static_bit_exact(small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, hot), false);
        test_paged_vs_static_bit_exact(small_cfg(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, hot), true);
        test_paged_vs_static_bit_exact(small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, hot), true);
        test_paged_cow_prefix_snapshot(small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, hot));
        test_paged_cow_prefix_snapshot(small_cfg(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, hot));
    }
    test_paged_cow_copy_fault_truncate();
    test_paged_multiseq_graph();
    test_paged_exhaustion_and_eviction();
    test_paged_scoped_dirty_sync();
    test_paged_reserve_conservative_no_sync();
    test_paged_store_teardown_and_stale_release();
    test_paged_import_atomic_on_exhaustion();
    test_paged_block_lost();
    test_paged_real_device_oom_reporting();
    test_paged_lagging_layer_reserve();
    test_paged_cow_compact_prefix();
    test_paged_cuda_graph_capture_and_replay(small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16));
    test_paged_cuda_graph_capture_and_replay(small_cfg(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, BasinHotQuant::kQ8_0));
    test_paged_cuda_graph_tight_per_step_reserve();
    test_paged_evict_during_prepare_write_range_no_leak();
    test_paged_exact_capacity_partial_import_and_cow_reuse();
    test_paged_multiseq_cow_concurrency();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_paged_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_paged_test: ALL PASSED\n");
    return 0;
}
