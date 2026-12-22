#include "cold_lut_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace strata::poly;

namespace {
#define CHECK(x) do { if (!(x)) throw std::runtime_error("failed at line " + std::to_string(__LINE__) + ": " #x); } while (false)

struct TempDir {
    fs::path path;
    TempDir() {
        auto name = "poly-lut-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        path = fs::temp_directory_path() / name;
        CHECK(fs::create_directory(path));
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

void test_cache(const fs::path& dir, bool q2) {
    constexpr int n = 64, experts = 4;
    const ColdLutLayer d = cold_lut_layer({0, 0, 0}, n, n, q2);
    ColdLutLayout layout{experts, n, n, q2, {d, {}, d}};
    size_t packed = 0;
    std::vector<size_t> released;
    const auto pack_one = [&](size_t il, int e, uint8_t* dst) {
        std::array<std::vector<float>, 3> src;
        std::array<const uint8_t*, 3> ptrs;
        for (size_t k = 0; k < src.size(); ++k) {
            src[k].resize(n * n);
            for (size_t i = 0; i < src[k].size(); ++i)
                src[k][i] = float(int((i + 11 * e + 7 * k + il) % 41) - 20) / 31.f;
            ptrs[k] = reinterpret_cast<const uint8_t*>(src[k].data());
        }
        return d.pack(ptrs, {4 * n, 4 * n, 4 * n}, n, n, dst);
    };
    PackColdLut pack = [&](size_t il, int first, int count, uint8_t* dst, size_t stride) {
        for (int i = 0; i < count; ++i) {
            CHECK(pack_one(il, first + i, dst + size_t(i) * stride));
            ++packed;
        }
        return true;
    };
    const auto primary = (dir / "network.gguf").string();
    const auto shard = (dir / "shard-2.gguf").string();
    std::ofstream(primary) << "GGUF fixture head";
    std::ofstream(shard) << "GGUF fixture shard";
    std::vector<strata::core::SessionModelFile> shards{{"model", primary}, {"model", shard}};
    uint64_t fp;
    std::string why;
    CHECK(strata::core::session_model_fingerprint(shards, fp, why));
    fs::path path;
    bool built = false;
    auto open = [&](const std::string& option) {
        return open_cold_lut_cache(layout, fp, option, primary, pack, [&](size_t il) { released.push_back(il); },
                                   path, built);
    };
    auto m = open("auto");
    CHECK(m && built && packed == 2 * experts);
    CHECK((released == std::vector<size_t>{0, 2}));
    CHECK(path.extension() == ".tmaclut" && path.parent_path() == dir);
    CHECK(path.filename().string().find(q2 ? ".q2_g" : ".lut.") != std::string::npos);
    CHECK(m->size == fs::file_size(path));
    CHECK(m->expert(1, 0) == nullptr);
    std::vector<uint8_t> heap(d.packed());
    for (size_t il : {0u, 2u}) {
        for (int e = 0; e < experts; ++e) {
            const auto* p = m->expert(il, size_t(e));
            CHECK(uintptr_t(p) % 64 == 0);
            CHECK(pack_one(il, e, heap.data()));
            CHECK(std::memcmp(p, heap.data(), heap.size()) == 0);
        }
    }
    const auto dest = path.string();
    auto second = open(dest); // another reader can open while the first still holds its mapping
    CHECK(second && !built && packed == 2 * experts && released.size() == 2);
    second.reset();
    m.reset();

    // Every shard participates, including a same-size edit in the second shard.
    std::ofstream(shard) << "GGUF fixture SHARD";
    const uint64_t old_fp = fp;
    CHECK(strata::core::session_model_fingerprint(shards, fp, why) && old_fp != fp);
    PackColdLut good = pack;
    size_t old_hits = 0;
    pack = [&](size_t il, int, int, uint8_t*, size_t) {
        // While the replacement is being built the old mapping must still be openable.
        bool hit_built = false;
        fs::path old_path;
        auto old = open_cold_lut_cache(layout, old_fp, dest, primary, {}, {}, old_path, hit_built);
        CHECK(old && !hit_built);
        ++old_hits;
        return il == 0; // fail in the second MoE layer
    };
    bool failed = false;
    try { open(dest); } catch (const std::runtime_error&) { failed = true; }
    CHECK(failed && old_hits == 2);
    CHECK((released == std::vector<size_t>{0, 2, 0, 2}));
    for (auto& f : fs::directory_iterator(dir)) CHECK(f.path().string().find(".tmp.") == std::string::npos);
    pack = good;
    m = open(dest);
    CHECK(m && built && packed == 4 * experts);
    m.reset();

    // Change header fields without changing the payload or its size.
    auto corrupt = [&](std::streamoff pos) {
        std::fstream out(path, std::ios::binary | std::ios::in | std::ios::out);
        out.seekg(pos);
        const int byte = out.get();
        CHECK(byte != EOF);
        out.seekp(pos);
        out.put(char(byte ^ 1));
        CHECK(bool(out));
    };
    for (std::streamoff field : {8, 64, 72}) { // version, resolved Q2 mode, first layer's gate type
        corrupt(field);
        m = open(dest);
        CHECK(m && built);
        m.reset();
    }
    corrupt(std::streamoff(fs::file_size(path) - 1)); // completion sentinel
    m = open(dest);
    CHECK(m && built);
    m.reset();
    for (uintmax_t length : {fs::file_size(path) / 2, uintmax_t(0)}) {
        fs::resize_file(path, length);
        m = open(dest);
        CHECK(m && built);
        m.reset();
    }

    // No publication or pack on a free-space refusal, even with an existing valid destination.
    layout.experts = std::numeric_limits<int>::max();
    const size_t before = packed;
    failed = false;
    try { open(dest); } catch (const std::runtime_error& err) {
        failed = std::string(err.what()).find("2 GiB") != std::string::npos;
    }
    CHECK(failed && packed == before);
    layout.experts = experts;
    m = open(dest);
    CHECK(m && !built);
    failed = false;
    try { open(primary); } catch (const std::runtime_error&) { failed = true; }
    CHECK(failed && packed == before);
}

void test_budget_and_shrink() {
    constexpr size_t mib = size_t(1) << 20;
    CHECK(cold_lut_budget(5632) == 5632 * mib);
    CHECK(cold_lut_budget(0) == 0 && cold_lut_budget(-1) == SIZE_MAX);
    std::vector<ColdExpertCand> cands = {{0, 1, 0, mib, 0.f, 4}, {0, 0, 0, mib, 0.f, 3},
                                          {1, 1, 0, mib, 0.f, 2}, {1, 0, 0, mib, 1.f, 0}};
    sort_cold_experts_by_hotness(cands);
    const auto heap = cold_lut_selection(cands, 4, 2, cold_lut_budget(3), true);
    CHECK((heap == std::vector<uint8_t>{0, 1, 1, 0})); // room for the alignment allocation
    CHECK((cold_lut_selection(cands, 4, 2, 0, true) == std::vector<uint8_t>(4, 0)));
    const auto preferred = cold_lut_selection(cands, 4, 2, cold_lut_budget(2), false);
    CHECK(heap == preferred);
    std::vector<uint8_t> touched{1, 1, 1, 1};
    const auto locked = [](size_t x) { return x == 0 || x == 2; };
    std::vector<size_t> dropped;
    const auto drop = [&](size_t x) { dropped.push_back(x); return mib; };
    CHECK(shrink_cold_lut(touched, preferred, 1, locked, drop) == mib);
    CHECK((dropped == std::vector<size_t>{3})); // unlocked overflow first
    CHECK(shrink_cold_lut(touched, preferred, SIZE_MAX, locked, drop) == mib);
    CHECK((dropped == std::vector<size_t>{3, 1})); // then the unlocked preferred expert
    CHECK(shrink_cold_lut(touched, preferred, SIZE_MAX, locked, drop) == 0);
    touched[3] = 1; // routed again
    CHECK(shrink_cold_lut(touched, preferred, SIZE_MAX, locked, drop) == mib && dropped.back() == 3);
}
} // namespace

int main() {
    try {
        TempDir tmp;
        test_budget_and_shrink();
        test_cache(tmp.path, false);
        test_cache(tmp.path, true);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
