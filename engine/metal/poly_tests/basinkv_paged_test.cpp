// metal/poly_tests/basinkv_paged_test.cpp - Metal tests for the opt-in paged shared BasinKV cold-block
// pool (BasinKvBlockStore): paged == static bit-exactness (eager and graph decode, FP16 and Q8_0 hot
// slab, Quest and Sphere), copy-on-write copy_from, CoW prefix snapshots, exhaustion and LRU eviction,
// reservations, scoped dirty sync, teardown and all-or-nothing import. Every test ends with
// BasinKvBlockStore::verify().consistent.
#include "basinkv.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/gpu/runtime.hpp"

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
namespace gpu = strata::gpu;

namespace {

int g_failures = 0;

void check_gpu(gpu::Error err, const char* what) {
    if (err != gpu::kSuccess) {
        std::fprintf(stderr, "METAL ERROR (%s): %s\n", what, gpu::error_string(err));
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
    Data(const BasinKvConfig& c, int32_t tokens, uint32_t seed) : n(tokens) {
        kv = c.n_head_kv * c.head_dim;
        q = c.n_head_q * c.head_dim;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        std::vector<float> hk(static_cast<size_t>(n) * kv), hv(hk.size()), hq(static_cast<size_t>(n) * q);
        for (float& x : hk) x = nd(rng);
        for (float& x : hv) x = nd(rng);
        for (float& x : hq) x = nd(rng);
        check_gpu(gpu::malloc_device(&d_k, hk.size() * sizeof(float)), "data k");
        check_gpu(gpu::malloc_device(&d_v, hv.size() * sizeof(float)), "data v");
        check_gpu(gpu::malloc_device(&d_q, hq.size() * sizeof(float)), "data q");
        check_gpu(gpu::malloc_device(&d_pos, sizeof(long long)), "data pos");
        check_gpu(gpu::memcpy_sync(d_k, hk.data(), hk.size() * sizeof(float), gpu::kHostToDevice), "h2d k");
        check_gpu(gpu::memcpy_sync(d_v, hv.data(), hv.size() * sizeof(float), gpu::kHostToDevice), "h2d v");
        check_gpu(gpu::memcpy_sync(d_q, hq.data(), hq.size() * sizeof(float), gpu::kHostToDevice), "h2d q");
    }
    ~Data() {
        gpu::free_device(d_k);
        gpu::free_device(d_v);
        gpu::free_device(d_q);
        gpu::free_device(d_pos);
    }
    const float* k(int32_t t) const { return d_k + static_cast<size_t>(t) * kv; }
    const float* v(int32_t t) const { return d_v + static_cast<size_t>(t) * kv; }
    const float* qq(int32_t t) const { return d_q + static_cast<size_t>(t) * q; }
};

void prefill(BasinKvPool& p, const Data& d, int32_t start, int32_t count, int32_t layers_mask = -1) {
    for (int32_t l = 0; l < p.config().n_layers; ++l)
        if (layers_mask < 0 || (layers_mask >> l) & 1)
            p.append_prefill_chunk_f32(l, d.k(start), d.v(start), start, count, nullptr);
}

// Eager decode of tokens [from, to) with a lookahead per token on every layer.
void decode_eager(BasinKvPool& p, const Data& d, int32_t from, int32_t to) {
    for (int32_t t = from; t < to; ++t)
        for (int32_t l = 0; l < p.config().n_layers; ++l) {
            p.submit_lookahead_f32(l, d.qq(t), nullptr);
            p.append_decode_token_f32(l, d.k(t), d.v(t), t, nullptr);
        }
}

// Graph-style decode (device position pointer, device-side scalars), as a replayed graph would run it.
void decode_graph(BasinKvPool& p, const Data& d, int32_t from, int32_t to) {
    for (int32_t t = from; t < to; ++t) {
        const long long pos = t;
        check_gpu(gpu::device_synchronize(), "graph pos sync");
        check_gpu(gpu::memcpy_sync(d.d_pos, &pos, sizeof(pos), gpu::kHostToDevice), "graph pos");
        for (int32_t l = 0; l < p.config().n_layers; ++l) {
            p.submit_lookahead_graph_f32(l, d.qq(t), nullptr);
            p.append_decode_token_graph_f32(l, d.k(t), d.v(t), d.d_pos, nullptr);
        }
        p.mark_device_state_dirty();
    }
    p.sync_host_state(nullptr);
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

Snapshot observe(BasinKvPool& p) {
    Snapshot s;
    const BasinKvConfig& c = p.config();
    p.sync_host_state(nullptr);
    const size_t row = static_cast<size_t>(c.n_head_kv) * c.head_dim;
    const size_t slab_rows = static_cast<size_t>(c.resident_tokens());
    uint16_t *dk = nullptr, *dv = nullptr;
    check_gpu(gpu::malloc_device(&dk, static_cast<size_t>(c.max_seq_len) * row * 2), "obs dk");
    check_gpu(gpu::malloc_device(&dv, static_cast<size_t>(c.max_seq_len) * row * 2), "obs dv");
    for (int32_t l = 0; l < c.n_layers; ++l) {
        const int32_t n = p.seq_len(l);
        s.lens.push_back(n);
        if (n <= 0) continue;
        p.materialize_range_f16(l, 0, n, dk, dv, nullptr);
        check_gpu(gpu::device_synchronize(), "obs sync");
        const size_t at = s.mk.size();
        s.mk.resize(at + static_cast<size_t>(n) * row);
        s.mv.resize(at + static_cast<size_t>(n) * row);
        check_gpu(gpu::memcpy_sync(s.mk.data() + at, dk, static_cast<size_t>(n) * row * 2, gpu::kDeviceToHost), "obs mk");
        check_gpu(gpu::memcpy_sync(s.mv.data() + at, dv, static_cast<size_t>(n) * row * 2, gpu::kDeviceToHost), "obs mv");
        const size_t pb = p.packed_row_bytes();
        const size_t at2 = s.packed.size();
        s.packed.resize(at2 + static_cast<size_t>(n) * pb);
        p.export_rows_packed(l, 0, n, s.packed.data() + at2, nullptr);
        // Hot slab rows that hold live data (the rest may keep stale rows that are never read).
        const size_t live = std::min<size_t>(slab_rows, n <= c.resident_tokens()
                                                  ? static_cast<size_t>(n) : slab_rows);
        const size_t at3 = s.hot.size();
        if (c.hot_is_q8()) {
            s.hot.resize(at3 + 2 * live * row);
            check_gpu(gpu::memcpy_sync(s.hot.data() + at3, p.hot_k_q8(l), live * row, gpu::kDeviceToHost), "obs hk");
            check_gpu(gpu::memcpy_sync(s.hot.data() + at3 + live * row, p.hot_v_q8(l), live * row, gpu::kDeviceToHost), "obs hv");
        } else {
            s.hot.resize(at3 + 4 * live * row);
            check_gpu(gpu::memcpy_sync(s.hot.data() + at3, p.hot_k(l), live * row * 2, gpu::kDeviceToHost), "obs hk");
            check_gpu(gpu::memcpy_sync(s.hot.data() + at3 + 2 * live * row, p.hot_v(l), live * row * 2, gpu::kDeviceToHost), "obs hv");
        }
    }
    gpu::free_device(dk);
    gpu::free_device(dv);
    return s;
}

void expect_consistent(BasinKvBlockStore& store, const std::string& label) {
    const auto acc = store.verify();
    expect_true(acc.consistent, label + ": store accounting consistent (free=" + std::to_string(acc.free_blocks) +
                                    " used=" + std::to_string(acc.used_blocks) + ")");
}

std::string mode_label(const BasinKvConfig& c) {
    return std::string(basinkv_index_mode_name(c.index_mode)) + "/" + basinkv_host_quant_name(c.host_quant) + "/" +
           basinkv_hot_quant_name(c.hot_quant);
}

// Paged and static pools fed the same tokens give the same bytes everywhere (eager then graph decode,
// crossing the resident window), and packed rows exported from one import into the other unchanged.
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
    // Packed interop: static export -> paged import and back, byte-identical.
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

// copy_from shares blocks; decoding on the copy faults only its own blocks; truncate releases.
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

// Graph decode on two sequences sharing one store.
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

// Too-small pool: reserve evicts LRU snapshots first, then throws BasinKvPoolExhausted with no state change.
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
    // Device-side exhaustion (no reservation): b holds 36 of 40 blocks; a crosses 3 block boundaries on
    // 2 layers in decode (6 blocks). The sticky flag surfaces as BasinKvBlockLost naming a at the next sync.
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

// Capture a CoW snapshot, keep decoding the original; mount into another sequence and decode the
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
    ref.truncate_all(263, nullptr);
    // ref decoded further; rebuild a reference that is the original truncated at 263.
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

// Mount on pool B must not sync pool A's dirty device scalars into its host mirrors.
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
    check_gpu(gpu::memcpy_sync(d.d_pos, &pos, sizeof(pos), gpu::kHostToDevice), "p6 pos");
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

// reserve() never syncs while promised blocks fit, even with GPU allocations in flight.
void test_paged_reserve_conservative_no_sync() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P7] conservative reserve\n");
    Data d(c, 600, 71);
    auto store = BasinKvBlockStore::create(c, 1, 0, 100);
    BasinKvPool a;
    a.init(c, store);
    prefill(a, d, 0, 32);
    expect_true(a.blocks_needed(1) == 2 && a.blocks_needed(16) == 4,
                "P7 blocks_needed exact from host lengths");
    store->reserve(10, nullptr, /*allow_sync=*/false);
    store->reserve(10, nullptr, /*allow_sync=*/false);
    expect_throws<BasinKvPoolExhausted>([&] { store->reserve(70, nullptr, false); },
                                        "P7 over-promise without sync throws");
    store->reserve(70, nullptr, true);  // resync resets promises
    a.mark_device_state_dirty();
    expect_true(a.blocks_needed(1) == 2 * 2, "P7 blocks_needed conservative when device lengths are not synced");
    a.sync_host_state(nullptr);
    expect_consistent(*store, "P7");
}

// Pools hand their blocks back on destroy; the store outlives pools; snapshots die with the store.
void test_paged_store_teardown_and_stale_release() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P8] teardown\n");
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
    BasinKvConfig bad = c;
    bad.head_dim = 64;
    auto s2 = BasinKvBlockStore::create(c, 1, 0, 100);
    BasinKvPool e;
    expect_throws<std::invalid_argument>([&] { e.init(bad, s2); }, "P8 geometry mismatch rejected");
    BasinKvConfig nouva = c;
    nouva.disable_uva = true;
    expect_throws<std::invalid_argument>([&] { e.init(nouva, s2); }, "P8 paged without UMA rejected");
    BasinKvPool f, g;
    f.init(c, s2);
    g.init(c);
    expect_throws<std::logic_error>([&] { g.copy_from(f, nullptr); }, "P8 copy_from across stores rejected");
}

// A packed import that cannot get every block it needs changes nothing.
void test_paged_import_atomic_on_exhaustion() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16, 1);
    std::printf("[P9] atomic import\n");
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
    expect_throws<BasinKvPoolExhausted>([&] { a.import_rows_packed(0, rows.data() + 100 * src.packed_row_bytes(), 100, 300, nullptr); },
                                        "P9 import beyond the pool throws");
    expect_true(store->free_blocks() == free_before && observe(a) == before, "P9 failed import changed nothing");
    expect_consistent(*store, "P9");
}

// A commit kernel that loses a block (test hook): only that sequence is reported, through reserve() and
// through a fence; the other sequence is untouched, and the lost one reads its rows again.
void test_paged_block_lost() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P10] block lost\n");
    Data d(c, 600, 101);
    auto store = BasinKvBlockStore::create(c, 2, 0, 200);
    BasinKvPool a, b, rb;
    a.init(c, store);
    b.init(c, store);
    rb.init(c);
    a.set_seq_tag(3);
    b.set_seq_tag(4);
    prefill(b, d, 0, 100);
    prefill(rb, d, 0, 100);
    prefill(a, d, 0, 15);
    store->test_fail_commit_after(1);
    decode_eager(a, d, 15, 40);
    expect_true(store->verify().oom_flag, "P10 the hook sets a's flag");
    try {
        store->reserve(0, nullptr);
        expect_true(false, "P10 reserve reports the lost block");
    } catch (const BasinKvBlockLost& e) {
        expect_true(e.seqs == std::vector<int32_t>{3} && e.before_change, "P10 reserve names a only");
    }
    a.reset_all(nullptr);
    auto acc = store->verify();
    expect_true(acc.consistent && !acc.oom_flag, "P10 consistent after a starts again");
    expect_true(observe(b) == observe(rb), "P10 the other sequence is untouched");
    BasinKvPool ra;
    ra.init(c);
    prefill(a, d, 0, 40);
    prefill(ra, d, 0, 40);
    expect_true(observe(a) == observe(ra), "P10 the lost sequence reads its rows again");
    store->test_fail_commit_after(1);
    decode_eager(a, d, 40, 70);
    try {
        (void) b.capture_prefix_cow(100);
        expect_true(false, "P10 a fence reports the lost block");
    } catch (const BasinKvBlockLost& e) {
        expect_true(e.seqs == std::vector<int32_t>{3}, "P10 the fence names a only");
    }
    a.reset_all(nullptr);
    expect_true(observe(b) == observe(rb), "P10 b untouched by the failed capture");
    expect_consistent(*store, "P10");
}

// An MTP-like layer lagging the trunk by several blocks, two sequences, a pool cut to what the promise needs:
// blocks_needed_to() covers every layer's writes (no device OOM); one block less fails before any change.
void test_paged_lagging_layer_reserve() {
    const BasinKvConfig c = small_cfg(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, BasinHotQuant::kF16);
    std::printf("[P11] lagging layer reserve\n");
    Data d(c, 600, 111);
    const auto setup = [&](BasinKvPool& p, const std::shared_ptr<BasinKvBlockStore>& st) {
        p.init(c, st);
        prefill(p, d, 0, 64, 1);   // trunk at 64
        prefill(p, d, 0, 16, 2);   // the lagging layer at 16 (3 blocks behind)
    };
    const auto writes = [&](BasinKvPool& p) {
        for (int32_t t = 16; t < 80; ++t) {
            p.submit_lookahead_f32(1, d.qq(t), nullptr);
            p.append_decode_token_f32(1, d.k(t), d.v(t), t, nullptr);
        }
        for (int32_t t = 64; t < 80; ++t) {
            p.submit_lookahead_f32(0, d.qq(t), nullptr);
            p.append_decode_token_f32(0, d.k(t), d.v(t), t, nullptr);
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

// A CoW snapshot of a short prefix of a long sequence holds only the prefix: its bytes and block references
// scale with the prefix, the original is unchanged, and mount + continue == truncate the original + continue.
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
    const int32_t prefix = 70;   // inside the hot window, with an open block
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

}  // namespace

int main() {
    if (!gpu::caps().unified_memory) {
        std::printf("basinkv_paged_test: no unified memory, skipping\n");
        return 77;
    }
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
    test_paged_lagging_layer_reserve();
    test_paged_cow_compact_prefix();
    if (g_failures) {
        std::fprintf(stderr, "basinkv_paged_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("basinkv_paged_test: ALL PASSED\n");
    return 0;
}
