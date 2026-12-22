// src/poly/win_direct_io_test.cpp - Cross-platform unit tests for DirectIoReader (no GPU required).
//
// Verifies:
//   1. Fully 4 KiB-aligned direct RAM-slot landing (direct_bytes == requested, bounce_bytes == 0).
//   2. Same-phase unaligned head + aligned direct interior + unaligned tail landing.
//   3. Different-phase unaligned reads through aligned bounce pool.
//   4. Depth-32 multi-span batched reads (> 32 pieces in flight) bitwise equal to standard fread.
//   5. EOF-aligned, mid-page EOF, past-EOF error + clean recovery on next batch, empty batch.
//   6. mapped_elsewhere=true vs false modes on Windows & O_DIRECT / fallback behavior on Linux.
#include "win_direct_io.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, what);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> fread_all(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> out((size_t) std::max<long>(sz, 0));
    if (!out.empty() && std::fread(out.data(), 1, out.size(), f) != out.size()) out.clear();
    std::fclose(f);
    return out;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path();
    const std::string unaligned_path = (tmp / "strata_win_direct_io_test_unaligned.bin").string();
    const std::string aligned_path = (tmp / "strata_win_direct_io_test_aligned.bin").string();

    // 1. Create a 9 MiB + 12345 B non-page-multiple file + a 40 MiB page-multiple file (exercises depth > 32).
    constexpr size_t kUnalignedBytes = (9u << 20) + 12345u;
    constexpr size_t kAlignedBytes = 40u << 20;

    std::mt19937 rng(0x571D072u);
    std::vector<uint8_t> udata(kUnalignedBytes);
    for (size_t i = 0; i < udata.size(); i += 4) {
        const uint32_t v = rng();
        const size_t rem = std::min<size_t>(4, udata.size() - i);
        std::memcpy(udata.data() + i, &v, rem);
    }
    {
        std::FILE* f = std::fopen(unaligned_path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            CHECK(std::fwrite(udata.data(), 1, udata.size(), f) == udata.size());
            std::fclose(f);
        }
    }
    const std::vector<uint8_t> uref = fread_all(unaligned_path);
    CHECK(uref.size() == udata.size() && std::memcmp(uref.data(), udata.data(), udata.size()) == 0);

    std::vector<uint8_t> adata(kAlignedBytes);
    for (size_t i = 0; i < adata.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(adata.data() + i, &v, 4);
    }
    {
        std::FILE* f = std::fopen(aligned_path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f) {
            CHECK(std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
            std::fclose(f);
        }
    }

    // 2. Test unaligned / mixed / same-phase interior / EOF / error recovery on kUnalignedBytes.
    for (bool mapped_elsewhere : {false, true}) {
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(unaligned_path, err, 0, mapped_elsewhere, DirectAccessHint::kRandom));
        CHECK(reader.is_open());
        CHECK(reader.file_size() == kUnalignedBytes);
        const uint32_t A = reader.alignment();
        CHECK(A >= 4096 && (A & (A - 1)) == 0);
#if defined(_WIN32)
        if (mapped_elsewhere) CHECK(!reader.bypasses_cache());
#endif

        // 2a. Various unaligned offsets & lengths including mid-page EOF.
        const uint64_t offs[] = {0, A, 1, A - 1, 123457, (3u << 20) - 7, kUnalignedBytes - 2500000,
                                 kUnalignedBytes - 777, kUnalignedBytes - 1};
        const uint64_t lens[] = {A, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777, 1};
        constexpr size_t kN = sizeof(offs) / sizeof(offs[0]);

        for (int round = 0; round < 2; ++round) {
            std::vector<std::vector<uint8_t>> bufs(kN);
            std::vector<DirectReadSpan> spans(kN);
            for (size_t i = 0; i < kN; ++i) {
                bufs[i].assign((size_t) lens[i], 0xA5);
                spans[i] = {offs[i], lens[i], bufs[i].data()};
            }
            DirectReadStats st{};
            CHECK(reader.read_batch(spans.data(), spans.size(), err, &st));
            for (size_t i = 0; i < kN; ++i) {
                CHECK(std::memcmp(bufs[i].data(), uref.data() + offs[i], (size_t) lens[i]) == 0);
            }
        }

        // 2b. Same-phase unaligned head + aligned direct interior + unaligned tail!
        {
            const uint64_t off = A + 333;
            const uint64_t head_len = A - 333;
            const uint64_t direct_len = 2u << 20;
            const uint64_t tail_len = 2110;
            const uint64_t len = head_len + direct_len + tail_len;
            uint8_t* raw = (uint8_t*) DirectIoReader::alloc_aligned((size_t) len + A, A);
            CHECK(raw != nullptr);
            uint8_t* dst = raw + 333;   // exact same phase mod A as `off`!
            std::memset(dst, 0xCC, (size_t) len);
            DirectReadStats st{};
            CHECK(reader.read_at(off, dst, (size_t) len, err, &st));
            CHECK(std::memcmp(dst, uref.data() + off, (size_t) len) == 0);
            CHECK(st.direct_bytes == direct_len);        // entire 2 MiB interior landed directly!
            CHECK(st.bounce_bytes == head_len + tail_len);   // only head & tail used aligned bounce
            CHECK(st.direct_bytes + st.bounce_bytes + st.fallback_bytes == len);
            DirectIoReader::free_aligned(raw);
        }

        // 2c. Empty batch succeeds cleanly.
        {
            DirectReadStats st{};
            CHECK(reader.read_batch(nullptr, 0, err, &st));
            CHECK(st.total_bytes == 0);
        }

        // 2d. Past-EOF fails cleanly AND subsequent read recovers bitwise identically!
        {
            std::vector<uint8_t> past(128, 0);
            CHECK(!reader.read_at(kUnalignedBytes - 64, past.data(), past.size(), err));
            std::vector<uint8_t> recover(8192, 0);
            CHECK(reader.read_at(17, recover.data(), recover.size(), err));
            CHECK(std::memcmp(recover.data(), uref.data() + 17, recover.size()) == 0);
        }

        reader.close();
        CHECK(!reader.is_open());
    }

    // 3. Depth-32 4 KiB direct-landing test on 40 MiB aligned file (> 32 pieces of 1 MiB in a single batch).
    {
        DirectIoReader reader;
        std::string err;
        CHECK(reader.open(aligned_path, err, 0, /*mapped_elsewhere=*/false, DirectAccessHint::kSequential));
        CHECK(reader.is_open());
        const uint32_t A = reader.alignment();
        std::printf("win_direct_io_test: aligned 40 MiB reader open (unbuffered=%d, align=%u)\n",
                    reader.bypasses_cache() ? 1 : 0, A);

        // Allocate one 40 MiB aligned buffer and read 40 separate 1 MiB spans (40 pieces > depth 32),
        // including the final span ending exactly at EOF.
        uint8_t* dst = (uint8_t*) DirectIoReader::alloc_aligned(kAlignedBytes, A);
        CHECK(dst != nullptr);
        std::memset(dst, 0x5A, kAlignedBytes);

        std::vector<DirectReadSpan> spans;
        constexpr uint64_t kChunk = 1u << 20;
        for (uint64_t off = 0; off < kAlignedBytes; off += kChunk) {
            spans.push_back({off, kChunk, dst + off});
        }
        DirectReadStats st{};
        CHECK(reader.read_batch(spans.data(), spans.size(), err, &st));
        CHECK(st.total_bytes == kAlignedBytes);
        CHECK(st.direct_bytes == kAlignedBytes);
        CHECK(st.bounce_bytes == 0);
        CHECK(st.fallback_bytes == 0);
        CHECK(st.direct_pieces == 40);
        CHECK(std::memcmp(dst, adata.data(), kAlignedBytes) == 0);

        // Also verify past-EOF direct span fails cleanly and recovery succeeds.
        CHECK(!reader.read_at(kAlignedBytes - A, dst, (size_t) (2 * A), err));
        std::memset(dst, 0, A);
        CHECK(reader.read_at(0, dst, A, err, &st));
        CHECK(st.direct_bytes == A && st.bounce_bytes == 0);
        CHECK(std::memcmp(dst, adata.data(), A) == 0);

        DirectIoReader::free_aligned(dst);
        reader.close();
    }

    // Test 7: Issue #672 — STRATA_POLY_AUTO_PLE_DIRECT must stay opt-in (off by default) and subtract VRAM.
    {
        constexpr uint64_t kGiB = uint64_t(1) << 30;
        // Default (unset) stays false on both 64 GiB RAM / 16 GiB VRAM (UD-Q6_K_XL) and 16 GiB RAM / 8 GiB VRAM.
        CHECK(!should_auto_ple_direct(true, 0, -1, nullptr, 42 * kGiB, 16 * kGiB, 44 * kGiB));
        CHECK(!should_auto_ple_direct(true, 0, -1, "", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, 0, 1, "0", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        // Opt-in (=1) subtracts VRAM: 42 GiB GGUF - 16 GiB VRAM + 4 GiB headroom = 30 GiB <= 44 GiB RAM -> false.
        CHECK(!should_auto_ple_direct(true, 0, -1, "1", 42 * kGiB, 16 * kGiB, 44 * kGiB));
        // Opt-in (=1) enables on tight host RAM: 23 GiB GGUF - 8 GiB VRAM + 4 GiB headroom = 19 GiB > 10 GiB -> true.
        CHECK(should_auto_ple_direct(true, 0, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        // Disabled by STRATA_POLY_WIN_DIRECT=0, non-qwen4, or explicit --ple-direct / auto.
        CHECK(!should_auto_ple_direct(true, 0, 0, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(false, 0, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, 1, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
        CHECK(!should_auto_ple_direct(true, -1, -1, "1", 23 * kGiB, 8 * kGiB, 10 * kGiB));
    }

    std::error_code ec;
    fs::remove(unaligned_path, ec);
    fs::remove(aligned_path, ec);

    if (g_failed > 0) {
        std::fprintf(stderr, "win_direct_io_test: FAILED (%d/%d checks failed)\n", g_failed, g_checks);
        return 1;
    }
    std::printf("win_direct_io_test: PASS (%d/%d checks passed)\n", g_checks, g_checks);
    return 0;
}
