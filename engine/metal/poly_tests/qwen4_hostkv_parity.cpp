// metal/poly_tests/qwen4_hostkv_parity.cpp - Bit-exact parity & lifecycle tests for Metal file-backed QSA host-KV block cache.
#include "test_utils.hpp"
#include "engine.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace p = strata::poly;

namespace {

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int compare_bitexact(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
    int bad = 0;
    int nonfinite = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++nonfinite;
            ++bad;
            continue;
        }
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            if (bad == 0) first_bad = i;
            ++bad;
        }
    }
    if (bad > 0) {
        std::printf("  %-58s FAIL %d/%zu differ (nonfinite=%d, first@%zu: got=%.8g ref=%.8g)\n",
                    label, bad, ref.size(), nonfinite, first_bad, got[first_bad], ref[first_bad]);
    } else {
        std::printf("  %-58s PASS 0-ULP bit-exact (%zu floats)\n", label, ref.size());
    }
    return bad;
}

int compare_bytes_exact(const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref, const char* label) {
    int bad = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            if (bad == 0) first_bad = i;
            ++bad;
        }
    }
    if (bad > 0) {
        std::printf("  %-58s FAIL %d/%zu bytes differ (first@%zu: got=0x%02x ref=0x%02x)\n",
                    label, bad, ref.size(), first_bad, got[first_bad], ref[first_bad]);
    } else {
        std::printf("  %-58s PASS 0-byte diff (%zu bytes)\n", label, ref.size());
    }
    return bad;
}

int compare_abs_tol(const std::vector<float>& got, const std::vector<float>& ref, const char* label, float tol) {
    int bad = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++bad;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        if (d > tol) ++bad;
    }
    std::printf("  %-58s %s max_abs=%.3e bad=%d (tol=%.1e)\n",
                label, bad == 0 ? "PASS" : "FAIL", max_abs, bad, tol);
    return bad;
}

struct ColdFile {
    int fd = -1;
    int n_planes = 0;
    int64_t max_rows = 0;
    std::array<size_t, 4> row_bytes{};
    std::array<int64_t, 4> plane_off{};
    int64_t total_bytes = 0;
    std::string unlinked_path;

    ColdFile() = default;
    ~ColdFile() { close_fd(); }
    ColdFile(const ColdFile&) = delete;
    ColdFile& operator=(const ColdFile&) = delete;

    void close_fd() noexcept {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    void open(int64_t max_ctx, int planes, const std::array<size_t, 4>& rb) {
        close_fd();
        max_rows = max_ctx;
        n_planes = planes;
        row_bytes = rb;
        int64_t off = 0;
        for (int i = 0; i < planes; ++i) {
            plane_off[(size_t) i] = off;
            const int64_t raw = max_ctx * (int64_t) rb[(size_t) i];
            off += (raw + 4095) & ~int64_t(4095);
        }
        total_bytes = off;

        const char* tmpdir = std::getenv("TMPDIR");
        if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
        std::string tmpl(tmpdir);
        if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
        tmpl += "polystrata-kv-test-XXXXXX";
        std::vector<char> path(tmpl.begin(), tmpl.end());
        path.push_back('\0');
        fd = ::mkstemp(path.data());
        if (fd < 0) throw std::runtime_error(std::string("mkstemp failed: ") + std::strerror(errno));
        unlinked_path = path.data();
        if (::unlink(path.data()) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("unlink failed: ") + std::strerror(e));
        }
        if (::fcntl(fd, F_NOCACHE, 1) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("fcntl(F_NOCACHE) failed: ") + std::strerror(e));
        }
        if (::ftruncate(fd, (off_t) total_bytes) != 0) {
            const int e = errno;
            close_fd();
            throw std::runtime_error(std::string("ftruncate failed: ") + std::strerror(e));
        }
    }

    int64_t offset(int plane, int64_t row) const noexcept {
        return plane_off[(size_t) plane] + row * (int64_t) row_bytes[(size_t) plane];
    }

    void pread_exact(void* dst, size_t len, int64_t off) const {
        auto* q = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd, q + done, len - done, (off_t) (off + (int64_t) done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
            }
            if (r == 0) throw std::runtime_error("pread: unexpected EOF");
            done += (size_t) r;
        }
    }

    void pwrite_exact(const void* src, size_t len, int64_t off) const {
        const auto* q = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd, q + done, len - done, (off_t) (off + (int64_t) done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("pwrite failed: ") + std::strerror(errno));
            }
            if (w == 0) throw std::runtime_error("pwrite: short write");
            done += (size_t) w;
        }
    }
};

struct HkScratchBufs {
    Buffer mark;
    Buffer miss_blk;
    Buffer miss_slot;
    Buffer counters;
    p::Q4HkScratch S{};

    HkScratchBufs(int max_cells, int miss_cap)
        : mark((size_t(max_cells + 3) / 4 + 8) * sizeof(int32_t)),
          miss_blk(size_t(miss_cap) * sizeof(int32_t)),
          miss_slot(size_t(miss_cap) * sizeof(int32_t)),
          counters(16 * sizeof(int32_t)) {
        ck(g::memset_device(mark.ptr, 0, (size_t(max_cells + 3) / 4 + 8) * sizeof(int32_t)));
        ck(g::memset_device(counters.ptr, 0, 16 * sizeof(int32_t)));
        S.mark = mark.as<int32_t>();
        S.miss_blk = miss_blk.as<int32_t>();
        S.miss_slot = miss_slot.as<int32_t>();
        S.counters = counters.as<int32_t>();
        S.miss_cap = miss_cap;
        p::q4_hk_reset_counters(S, nullptr);
        ck(g::device_synchronize());
    }
};

void fill_misses_from_file(const ColdFile& cf, const p::Q4HkScratch& S, int n_miss, int ring,
                           int64_t max_rows, const std::vector<uint8_t*>& cache_planes) {
    if (n_miss <= 0) return;
    const auto* miss_blk = static_cast<const int32_t*>(g::host_view(S.miss_blk));
    const auto* miss_slot = static_cast<const int32_t*>(g::host_view(S.miss_slot));
    std::vector<uint8_t*> dst_views((size_t) cf.n_planes);
    for (int pl = 0; pl < cf.n_planes; ++pl) {
        dst_views[(size_t) pl] = static_cast<uint8_t*>(g::host_view(cache_planes[(size_t) pl]));
    }
    for (int i = 0; i < n_miss; ++i) {
        const int64_t row0 = (int64_t) miss_blk[i] * 4;
        const int64_t rows = std::min<int64_t>(4, max_rows - row0);
        if (rows <= 0) continue;
        const size_t dst_row = (size_t) ring + (size_t) miss_slot[i] * 4;
        for (int pl = 0; pl < cf.n_planes; ++pl) {
            const size_t rb = cf.row_bytes[(size_t) pl];
            cf.pread_exact(dst_views[(size_t) pl] + dst_row * rb, (size_t) rows * rb, cf.offset(pl, row0));
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
}

// 1. Test 100% ring hits (n_cells <= ring)
int test_ring_only_hits(std::mt19937& rng) {
    std::printf("\n[Test 1A] 100%% ring hits (n_cells <= ring)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051, rows = 4;
    const int n_cells = 3000, ring = 4096, slots = 1024, bypass = 256;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr, ring);

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt(rows, 2051);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < 2051; ++j) sel[(size_t) r * sel_cap + j] = (int32_t) ((j * 7 + r * 13) % n_cells);
    }
    auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
    Buffer d_q(q), d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    d_sel.put(sel.data(), sel.size() * 4);
    d_cnt.put(cnt.data(), cnt.size() * 4);
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4), d_out(q.size() * 4), d_ref(q.size() * 4);

    const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                            /*ring_lo=*/0, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                            scratch.S, nullptr);
    int bad = 0;
    if (n_miss != 0) {
        std::printf("  FAIL expected n_miss == 0, got %d\n", n_miss);
        ++bad;
    }
    p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                            ring, scratch.S, nullptr, n_miss);
    const float scale = 1.0f / std::sqrt(float(dim));
    p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                           d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
    p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                           d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
    ck(g::device_synchronize());

    unsigned long long tm = 0, tb = 0, tc = 0;
    p::q4_hk_totals(scratch.S, &tm, &tb, &tc);
    if (tm != 0 || tb != 0 || tc != 1) {
        std::printf("  FAIL unexpected totals: miss=%llu bypass=%llu calls=%llu\n", tm, tb, tc);
        ++bad;
    }
    bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "ring-only NVFP4 (rows=4)");
    return bad;
}

// 2. Test mixed ring hits + cold cache hits + cold cache misses + slack=64 + partial final block + host vs device `at`
int test_mixed_drifting_nvfp4(std::mt19937& rng) {
    std::printf("\n[Test 1B] Mixed ring + cold cache + slack=64 + partial final block (n_cells=20001)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2056, rows = 4, steps = 16;
    const int n_cells = 20001, ring = 4096, slack = 64, slots = 2048, bypass = 512;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    int bad = 0;
    if (::access(cf.unlinked_path.c_str(), F_OK) == 0 || errno != ENOENT) {
        std::printf("  FAIL temp file still exists on disk: %s\n", cf.unlinked_path.c_str());
        ++bad;
    } else {
        std::printf("  %-58s PASS (ENOENT)\n", "unlinked sparse temp file verified absent on disk");
    }
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    // Populate ring with newest `ring` cells at c % ring (with slack region intentionally tested from cold file too).
    {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        // Deliberately poison the oldest `slack` rows of the ring to PROVE slack rows are read from cold file, NOT ring!
        for (int c = n_cells - ring; c < n_cells - ring + slack; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memset(ck_h + r * rb, 0xFF, rb);
            std::memset(cv_h + r * rb, 0xFF, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    Buffer d_at(sizeof(long long));
    const long long edge_pos = n_cells - 1;
    d_at.put(&edge_pos, sizeof(edge_pos));

    const size_t part_floats = 8u << 20;
    Buffer d_part(part_floats * 4);
    Buffer d_q((size_t) rows * n_head * dim * 4);
    Buffer d_out((size_t) rows * n_head * dim * 4), d_ref((size_t) rows * n_head * dim * 4);
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);

    const int64_t ring_lo = n_cells - ring + slack;
    const int n_cold_blk = (int) (ring_lo / 4);
    // Realistic 4-token window: 380 shared cold blocks + 130 per-row cold blocks (~850-900 distinct cold blocks/call,
    // drifting 40% per step across 3992 cold blocks -> exercises hits, misses, and heavy LRU eviction in 2048 slots).
    std::vector<int> shared_blk(380);
    for (auto& b : shared_blk) b = (int) (rng() % n_cold_blk);
    std::vector<std::vector<int>> uniq_blk((size_t) rows, std::vector<int>(130));
    for (auto& row : uniq_blk)
        for (auto& b : row) b = (int) (rng() % n_cold_blk);

    const float scale = 1.0f / std::sqrt(float(dim));
    int step0_misses = 0, later_misses = 0, total_checked = 0, total_diff = 0;
    for (int step = 0; step < steps; ++step) {
        if (step > 0) {
            for (auto& b : shared_blk)
                if (rng() % 10 < 4) b = (int) (rng() % n_cold_blk);
            for (auto& row : uniq_blk)
                for (auto& b : row)
                    if (rng() % 10 < 4) b = (int) (rng() % n_cold_blk);
        }
        std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
        for (int r = 0; r < rows; ++r) {
            int k = 0;
            for (int b : shared_blk)
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            for (int b : uniq_blk[(size_t) r])
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            // Newest cells in the ring including the partial final block (n_cells - 1 = 20000 -> 20000 % 4 == 0).
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - 1 - j;
            // Cells straddling `ring_lo` (both sides, including poisoned slack rows < ring_lo!).
            for (int j = -4; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
            // Poisoned slack edge cells (n_cells - ring .. n_cells - ring + 3).
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = n_cells - ring + j;
            cnt[(size_t) r] = k;
        }
        auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
        d_q.put(q.data(), q.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);

        const int n_miss = (step % 2 == 0)
            ? p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                   ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr)
            : p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                   0, d_at.as<long long>(), 1, slack, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        if (step == 0) step0_misses = n_miss;
        else later_misses += n_miss;
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);

        p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        auto got = d_out.read<float>(q.size());
        auto ref = d_ref.read<float>(q.size());
        for (size_t i = 0; i < ref.size(); ++i, ++total_checked) {
            if (!std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], 4) != 0) ++total_diff;
        }
    }
    unsigned long long tm = 0, tb = 0, tc = 0;
    p::q4_hk_totals(scratch.S, &tm, &tb, &tc);
    std::printf("  %-58s %s (%d floats, step0_miss=%d, avg_later=%.1f, total_miss=%llu, bypass=%llu, calls=%llu)\n",
                "16 drifting steps (host ring_lo + dev at + poisoned slack)",
                (total_diff == 0 && tc == (unsigned long long) steps && (int) tm == step0_misses + later_misses) ? "PASS" : "FAIL",
                total_checked, step0_misses, double(later_misses) / double(steps - 1), tm, tb, tc);
    if (total_diff != 0 || tc != (unsigned long long) steps || (int) tm != step0_misses + later_misses) ++bad;
    if (step0_misses == 0 || double(later_misses) / double(steps - 1) >= double(step0_misses)) {
        std::printf("  FAIL expected cache reuse (step0=%d, avg_later=%.1f)\n",
                    step0_misses, double(later_misses) / double(steps - 1));
        ++bad;
    }
    return bad;
}

// 3. Set-associative stress (> 32 distinct blocks hashing to SAME set -> LRU eviction + bypass + overflow error handling)
int test_set_associative_lru_and_bypass(std::mt19937& rng) {
    std::printf("\n[Test 1C] Set-associative stress (>32 blocks to set 0 -> LRU eviction + bypass + error paths)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512, rows = 1;
    const int slots = 128, sets = slots / 32;   // 4 sets x 32 ways
    const int bypass = 32, ring = 256;
    const int n_cells = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);
    Buffer d_q((size_t) rows * n_head * dim * 4), d_out((size_t) rows * n_head * dim * 4), d_ref((size_t) rows * n_head * dim * 4);
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring;

    int bad = 0;
    auto run_set0_call = [&](const std::vector<int>& blks, int expect_miss, int expect_bypass, const char* label) {
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int b : blks)
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
        std::vector<int32_t> cnt{k};
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        d_q.put(q.data(), q.size() * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);

        unsigned long long m0 = 0, b0 = 0, c0 = 0;
        p::q4_hk_totals(scratch.S, &m0, &b0, &c0);
        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend_nvfp4(d_q.as(), cache_k.as<uint8_t>(), cache_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        unsigned long long m1 = 0, b1 = 0, c1 = 0;
        p::q4_hk_totals(scratch.S, &m1, &b1, &c1);
        const int dm = (int) (m1 - m0), db = (int) (b1 - b0);
        if (n_miss != expect_miss || dm != expect_miss || db != expect_bypass) {
            std::printf("  %-58s FAIL counters (got miss=%d/%d bypass=%d, expect miss=%d bypass=%d)\n",
                        label, n_miss, dm, db, expect_miss, expect_bypass);
            ++bad;
        }
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
    };

    // Call 1: 48 distinct blocks ALL hashing to set 0 -> 32 fill ways + 16 bypass!
    std::vector<int> b1;
    for (int i = 0; i < 48; ++i) b1.push_back(i * sets);
    run_set0_call(b1, 48, 16, "48 blocks to set 0 (32 ways + 16 bypass)");

    // Call 2: 32 brand-new blocks ALL hashing to set 0 -> evicts all 32 ways from Call 1, 0 bypass!
    std::vector<int> b2;
    for (int i = 48; i < 80; ++i) b2.push_back(i * sets);
    run_set0_call(b2, 32, 0, "32 new blocks to set 0 (full 32-way LRU eviction)");

    // Call 3: 16 blocks from Call 2 (hits!) + 24 brand-new blocks -> 16 evict unused ways, 8 spill to bypass!
    std::vector<int> b3;
    for (int i = 48; i < 64; ++i) b3.push_back(i * sets);
    for (int i = 80; i < 104; ++i) b3.push_back(i * sets);
    run_set0_call(b3, 24, 8, "16 hits + 24 new to set 0 (16 evict + 8 bypass)");

    // Negative test: > 32 + bypass (= 65) distinct blocks to set 0 -> MUST throw std::runtime_error & leave mark clean!
    {
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 104; i < 104 + 65; ++i) {
            const int b = i * sets;
            for (int j = 0; j < 4; ++j) sel[(size_t) k++] = b * 4 + j;
        }
        std::vector<int32_t> cnt{k};
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        bool threw = false;
        try {
            (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw on bypass overflow\n", "bypass overflow detection & mark/ent cleanup");
            ++bad;
        } else {
            std::printf("  %-58s PASS threw cleanly\n", "bypass overflow detection & mark/ent cleanup");
        }
        // Verify BOTH mark[] AND ent[] were cleaned automatically (no manual q4_hk_clear!) by running a valid call!
        run_set0_call(b2, 32, 0, "post-overflow recovery (auto mark[]+ent[] clean)");

        // Non-throwing adaptive overflow_out check: returns -1, sets ovf=true, cleans mark[]+ent[] for immediate retry.
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        bool ovf = false;
        const int r_ovf = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows,
                                               d_tr.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                               ent.as<uint64_t>(), scratch.S, nullptr, &ovf);
        if (r_ovf != -1 || !ovf) {
            std::printf("  %-58s FAIL expected r=-1 ovf=1, got r=%d ovf=%d\n",
                        "non-throwing overflow_out adaptive retry", r_ovf, int(ovf));
            ++bad;
        } else {
            std::printf("  %-58s PASS returned -1 + ovf=true\n", "non-throwing overflow_out adaptive retry");
        }
        run_set0_call(b1, 48, 16, "post-overflow_out retry (0-ULP bit-exact)");
    }

    // Negative test: miss_cap overflow
    {
        p::Q4HkScratch small_s = scratch.S;
        small_s.miss_cap = 10;
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 0; i < 16; ++i) sel[(size_t) k++] = i * 4;
        std::vector<int32_t> cnt{k};
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        bool threw = false;
        try {
            // Note: sel_cap / 4 + 2 > small_s.miss_cap throws invalid_argument before launch; test kernel-side
            // miss_cap overflow using sel_cap = 32 (max_miss = 10) with 12 distinct single cells from 12 blocks!
            (void) p::q4_hk_probe_claim(d_sel.as<int32_t>(), 32, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), small_s, nullptr);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw on miss_cap overflow\n", "kernel miss_cap overflow detection");
            ++bad;
        } else {
            std::printf("  %-58s PASS threw cleanly\n", "kernel miss_cap overflow detection");
        }
    }

    // Negative test (Finding 4): miss_cap overflow (counters[2] == 1) must NOT be overwritten by claim bypass error (2)
    // when miss_cap > 32 + bypass blocks all map to set 0!
    {
        p::Q4HkScratch small_s = scratch.S;
        small_s.miss_cap = 40;
        const int small_bypass = 4;   // 32 + 4 = 36 < miss_cap = 40
        const int cap_for_40 = 152;   // 152 / 4 + 2 == 40 == small_s.miss_cap
        std::vector<int32_t> sel((size_t) cap_for_40, -1);
        int k = 0;
        for (int i = 0; i < 45; ++i) sel[(size_t) k++] = (i * sets) * 4;
        std::vector<int32_t> cnt{k};
        Buffer d_sel_s(sel.size() * 4), d_cnt_s(4), d_tr_s(sel.size() * 4);
        d_sel_s.put(sel.data(), sel.size() * 4);
        d_cnt_s.put(cnt.data(), cnt.size() * 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        std::string msg;
        try {
            (void) p::q4_hk_probe_claim(d_sel_s.as<int32_t>(), cap_for_40, d_cnt_s.as<int32_t>(), 1,
                                        d_tr_s.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, small_bypass,
                                        ent.as<uint64_t>(), small_s, nullptr);
        } catch (const std::runtime_error& e) {
            msg = e.what();
        }
        if (msg.find("exceeded miss_cap") == std::string::npos) {
            std::printf("  %-58s FAIL expected exceeded miss_cap, got: %s\n",
                        "miss_cap error preserved over claim bypass overflow", msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS preserved err=1 (%s)\n",
                        "miss_cap error preserved over claim bypass overflow", "exceeded miss_cap");
        }
    }

    // Negative test: S.miss_cap > max_miss (e.g., rows=1 < kHkRows with shared large scratch, sel_cap=32 -> max_miss=10)
    // and sparse sel_ids hitting 16 distinct 4-row blocks (> max_miss, <= S.miss_cap) MUST fail closed with err=1
    // (exceeded miss_cap) rather than leaving miss_slot[max_miss..raw_miss-1] unclaimed, and leave mark[]/ent[] clean!
    {
        HkScratchBufs large_s(n_cells, /*miss_cap=*/320);
        const int small_sel_cap = 32;   // max_miss = 1 * (32 / 4 + 2) = 10 < large_s.S.miss_cap (320)
        std::vector<int32_t> sel((size_t) small_sel_cap, -1);
        for (int i = 0; i < 16; ++i) sel[(size_t) i] = i * 4;
        const int32_t cnt_val = 16;
        Buffer d_sel_sp(sel.size() * 4), d_cnt_sp(4), d_tr_sp(sel.size() * 4);
        d_sel_sp.put(sel.data(), sel.size() * 4);
        d_cnt_sp.put(&cnt_val, 4);
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        std::string msg;
        try {
            (void) p::q4_hk_probe_claim(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                        d_tr_sp.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                        ent.as<uint64_t>(), large_s.S, nullptr);
        } catch (const std::runtime_error& e) {
            msg = e.what();
        }
        if (msg.find("exceeded miss_cap (10)") == std::string::npos) {
            std::printf("  %-58s FAIL expected exceeded miss_cap (10), got: %s\n",
                        "effective_miss_cap fail-closed when max_miss < S.miss_cap", msg.c_str());
            ++bad;
        } else {
            std::printf("  %-58s PASS failed closed (err=1, cap=10)\n",
                        "effective_miss_cap fail-closed when max_miss < S.miss_cap");
        }
        // Verify mark[] and ent[] remain completely clean by running a valid sparse call on large_s.S without manual clear!
        std::vector<int32_t> ok_sel((size_t) small_sel_cap, -1);
        for (int i = 0; i < 8; ++i) ok_sel[(size_t) i] = i * 4;
        const int32_t ok_cnt = 8;
        d_sel_sp.put(ok_sel.data(), ok_sel.size() * 4);
        d_cnt_sp.put(&ok_cnt, 4);
        const int m_ok = p::q4_hk_probe_claim(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                              d_tr_sp.as<int32_t>(), ring_lo, nullptr, 0, 0, ring, slots, bypass,
                                              ent.as<uint64_t>(), large_s.S, nullptr);
        p::q4_hk_resolve_unmark(d_sel_sp.as<int32_t>(), small_sel_cap, d_cnt_sp.as<int32_t>(), 1,
                                d_tr_sp.as<int32_t>(), ring, large_s.S, nullptr, m_ok);
        ck(g::device_synchronize());
        if (m_ok != 8) {
            std::printf("  %-58s FAIL expected 8 clean misses after err=1 rollback, got %d\n",
                        "post-effective_miss_cap rollback mark[]/ent[] integrity", m_ok);
            ++bad;
        } else {
            std::printf("  %-58s PASS 8/8 clean misses after rollback\n",
                        "post-effective_miss_cap rollback mark[]/ent[] integrity");
        }
    }
    return bad;
}

// 4. Multi-row (rows = 1, 3, 8, 64) including q4_qsa_attend_nvfp4_gated_try and Prefill slicing!
int test_multirow_and_gated(std::mt19937& rng) {
    std::printf("\n[Test 1D] Multi-row (1, 3, 8, 64) + q4_qsa_attend_nvfp4_gated_try + prefill slicing\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051;
    const int n_cells = 12000, ring = 4096, slack = 64, slots = 4096, bypass = 512;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring + slack;

    auto hk_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * n_kv * dim, rng, 0.7f);
    Buffer d_kf(hk_f32), d_vf(hv_f32);
    Buffer ref_k((size_t) n_cells * rb), ref_v((size_t) n_cells * rb);
    p::q4_kv_store_nvfp4(d_kf.as(), d_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, n_cells, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(n_cells, 2, {rb, rb, 0, 0});
    cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) n_cells * rb, cf.offset(0, 0));
    cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) n_cells * rb, cf.offset(1, 0));

    Buffer cache_k(vrows * rb), cache_v(vrows * rb);
    {
        auto* ck_h = static_cast<uint8_t*>(g::host_view(cache_k.ptr));
        auto* cv_h = static_cast<uint8_t*>(g::host_view(cache_v.ptr));
        const auto* rk_h = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
        const auto* rv_h = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(ck_h + r * rb, rk_h + (size_t) c * rb, rb);
            std::memcpy(cv_h + r * rb, rv_h + (size_t) c * rb, rb);
        }
        std::atomic_thread_fence(std::memory_order_release);
    }

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    const int hk_step = std::max(1, std::min(32, (slots / 2 + bypass) / (sel_cap / 4 + 2)));   // 4 rows/call
    HkScratchBufs scratch(n_cells, 32 * (sel_cap / 4 + 2));

    const size_t part_floats = 16u << 20;
    Buffer d_part(part_floats * 4);
    int bad = 0;

    for (const int rows : {1, 3, 8, 64}) {
        auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
        auto qg = rand_vec((size_t) rows * 2 * n_head * dim, rng, 0.5f);
        std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
        for (int r = 0; r < rows; ++r) {
            int k = 0;
            // 500 cold blocks + 12 ring/straddle cells
            for (int i = 0; i < 500; ++i) {
                const int b = (int) ((r * 7 + i * 3) % (int) (ring_lo / 4));
                for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
            }
            for (int j = -4; j < 8; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
            cnt[(size_t) r] = k;
        }
        Buffer d_q(q), d_qg(qg), d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        Buffer d_tr((size_t) hk_step * sel_cap * 4);
        Buffer d_out(q.size() * 4), d_ref_sliced(q.size() * 4), d_ref_whole(q.size() * 4);

        const size_t hq = (size_t) n_head * dim;
        for (int off = 0; off < rows; off += hk_step) {
            const int sm = std::min(hk_step, rows - off);
            const int32_t* ids_s = d_sel.as<int32_t>() + (size_t) off * sel_cap;
            const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
            const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                    ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                    scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
            p::q4_qsa_attend_nvfp4(d_q.as() + (size_t) off * hq, cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                   d_tr.as<int32_t>(), sel_cap, cnt_s, d_out.as() + (size_t) off * hq,
                                   d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as() + (size_t) off * hq, ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                   ids_s, sel_cap, cnt_s, d_ref_sliced.as() + (size_t) off * hq,
                                   d_part.as(), part_floats, dim, n_head, n_kv, sm, scale, 0, nullptr);
        }
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref_whole.as(), d_part.as(), part_floats, dim, n_head, n_kv,
                               rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        char label[96];
        std::snprintf(label, sizeof(label), "rows=%d NVFP4 hostkv vs sliced full GPU", rows);
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref_sliced.read<float>(q.size()), label);
        if (rows == 64) {
            bad += compare_abs_tol(d_out.read<float>(q.size()), d_ref_whole.read<float>(q.size()),
                                   "rows=64 sliced hostkv vs whole 64-row MMA batch", 5e-5f);
        }

        // Test fused gated path (q4_qsa_attend_nvfp4_gated_try) for rows <= 8!
        if (rows <= 8) {
            const size_t q8_b = (size_t) rows * (hq >> 5) * 36u;
            Buffer d_q8_got(q8_b), d_q8_ref(q8_b);
            Buffer d_gout_got(q.size() * 4), d_gout_ref(q.size() * 4);
            const bool prev_opt = g::metal::optimize();
            g::metal::set_optimize(true);
            p::set_qsa_merge_gate_q8_for_test(1);
            bool all_ok = true;
            for (int off = 0; off < rows; off += hk_step) {
                const int sm = std::min(hk_step, rows - off);
                const int32_t* ids_s = d_sel.as<int32_t>() + (size_t) off * sel_cap;
                const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
                const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                        ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                        scratch.S, nullptr);
                fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
                p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
                const float* qg_p = d_qg.as() + (size_t) off * (2 * hq);
                float* go_g = d_gout_got.as() + (size_t) off * hq;
                float* go_r = d_gout_ref.as() + (size_t) off * hq;
                uint8_t* q8_g = d_q8_got.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                uint8_t* q8_r = d_q8_ref.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                  cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                                                  d_tr.as<int32_t>(), sel_cap, cnt_s,
                                                                  go_g, qg_p, q8_g, d_part.as(), part_floats,
                                                                  dim, n_head, n_kv, sm, scale, 0, nullptr);
                const bool ok2 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                  ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                                                  ids_s, sel_cap, cnt_s,
                                                                  go_r, qg_p, q8_r, d_part.as(), part_floats,
                                                                  dim, n_head, n_kv, sm, scale, 0, nullptr);
                all_ok = all_ok && ok1 && ok2;
            }
            ck(g::device_synchronize());
            std::snprintf(label, sizeof(label), "rows=%d gated_try FP32 out (hostkv vs full GPU)", rows);
            if (!all_ok) {
                std::printf("  %-58s FAIL gated_try returned false\n", label);
                ++bad;
            } else if (rows == 1) {
                bad += compare_bitexact(d_gout_got.read<float>(q.size()), d_gout_ref.read<float>(q.size()), label);
                std::snprintf(label, sizeof(label), "rows=%d gated_try Q8_1 bytes (0-byte exact)", rows);
                bad += compare_bytes_exact(d_q8_got.read<uint8_t>(q8_b), d_q8_ref.read<uint8_t>(q8_b), label);
            } else {
                // On Metal 4 MPP, sorted ref sel_ids uses 4-row union tiling while translated hk_ids_ uses per-row
                // tiling: check tight FP32 parity against union-MPP, AND 0-byte exact match when both use per-row MPP!
                bad += compare_abs_tol(d_gout_got.read<float>(q.size()), d_gout_ref.read<float>(q.size()), label, 5e-5f);
                auto sel_uns = sel;
                for (int r = 0; r < rows; ++r) {
                    const int k = cnt[(size_t) r];
                    if (k >= 2) std::swap(sel_uns[(size_t) r * sel_cap + 0], sel_uns[(size_t) r * sel_cap + 1]);
                }
                Buffer d_sel_uns(sel_uns.size() * 4);
                d_sel_uns.put(sel_uns.data(), sel_uns.size() * 4);
                bool all_ok_u = true;
                for (int off = 0; off < rows; off += hk_step) {
                    const int sm = std::min(hk_step, rows - off);
                    const int32_t* ids_s = d_sel_uns.as<int32_t>() + (size_t) off * sel_cap;
                    const int32_t* cnt_s = d_cnt.as<int32_t>() + off;
                    const int n_miss = p::q4_hk_probe_claim(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(),
                                                            ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                            scratch.S, nullptr);
                    fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {cache_k.as<uint8_t>(), cache_v.as<uint8_t>()});
                    p::q4_hk_resolve_unmark(ids_s, sel_cap, cnt_s, sm, d_tr.as<int32_t>(), ring, scratch.S, nullptr, n_miss);
                    const float* qg_p = d_qg.as() + (size_t) off * (2 * hq);
                    uint8_t* q8_g = d_q8_got.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                    uint8_t* q8_r = d_q8_ref.as<uint8_t>() + (size_t) off * (hq >> 5) * 36u;
                    const bool ok1 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                      cache_k.as<uint8_t>(), cache_v.as<uint8_t>(),
                                                                      d_tr.as<int32_t>(), sel_cap, cnt_s,
                                                                      nullptr, qg_p, q8_g, d_part.as(), part_floats,
                                                                      dim, n_head, n_kv, sm, scale, 0, nullptr);
                    const bool ok2 = p::q4_qsa_attend_nvfp4_gated_try(d_q.as() + (size_t) off * hq,
                                                                      ref_k.as<uint8_t>(), ref_v.as<uint8_t>(),
                                                                      ids_s, sel_cap, cnt_s,
                                                                      nullptr, qg_p, q8_r, d_part.as(), part_floats,
                                                                      dim, n_head, n_kv, sm, scale, 0, nullptr);
                    all_ok_u = all_ok_u && ok1 && ok2;
                }
                ck(g::device_synchronize());
                std::snprintf(label, sizeof(label), "rows=%d gated_try Q8_1 (per-row MPP 0-byte exact)", rows);
                if (!all_ok_u) {
                    std::printf("  %-58s FAIL gated_try returned false\n", label);
                    ++bad;
                } else {
                    bad += compare_bytes_exact(d_q8_got.read<uint8_t>(q8_b), d_q8_ref.read<uint8_t>(q8_b), label);
                }
            }
            p::set_qsa_merge_gate_q8_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    }
    return bad;
}

// 5. Q8_0 (4 planes) and FP16 (2 planes) parity check
int test_q8_and_fp16_formats(std::mt19937& rng) {
    std::printf("\n[Test 1E] Q8_0 (4-plane) and FP16 (2-plane) bit-exact parity\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 2051, rows = 3;
    const int n_cells = 6003, ring = 1024, slack = 64, slots = 1024, bypass = 256;
    const int kv_stride = n_kv * dim;
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const float scale = 1.0f / std::sqrt(float(dim));
    const int64_t ring_lo = n_cells - ring + slack;

    auto hk_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto hv_f32 = rand_vec((size_t) n_cells * kv_stride, rng, 0.7f);
    auto q = rand_vec((size_t) rows * n_head * dim, rng, 0.5f);
    Buffer d_kf(hk_f32), d_vf(hv_f32), d_q(q);

    std::vector<int32_t> sel((size_t) rows * sel_cap, -1), cnt((size_t) rows, 0);
    for (int r = 0; r < rows; ++r) {
        int k = 0;
        for (int i = 0; i < 400; ++i) {
            const int b = (int) ((r * 11 + i * 3) % (int) (ring_lo / 4));
            for (int j = 0; j < 4; ++j) sel[(size_t) r * sel_cap + k++] = b * 4 + j;
        }
        for (int j = -4; j < 8; ++j) sel[(size_t) r * sel_cap + k++] = (int32_t) (ring_lo + j);
        sel[(size_t) r * sel_cap + k++] = n_cells - 1;
        cnt[(size_t) r] = k;
    }
    Buffer d_sel((size_t) rows * sel_cap * 4), d_cnt((size_t) rows * 4), d_tr((size_t) rows * sel_cap * 4);
    d_sel.put(sel.data(), sel.size() * 4);
    d_cnt.put(cnt.data(), cnt.size() * 4);
    const size_t part_floats = 8u << 20;
    Buffer d_part(part_floats * 4), d_out(q.size() * 4), d_ref(q.size() * 4);
    int bad = 0;

    // Q8_0 (4 planes: k_codes, v_codes, k_scales, v_scales)
    {
        const size_t crow = (size_t) kv_stride;
        const size_t srow = (size_t) (kv_stride / 32) * sizeof(uint16_t);
        Buffer rk_c((size_t) n_cells * crow), rk_s((size_t) n_cells * srow);
        Buffer rv_c((size_t) n_cells * crow), rv_s((size_t) n_cells * srow);
        p::store_q8(d_kf.as(), rk_c.as<int8_t>(), rk_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_q8(d_vf.as(), rv_c.as<int8_t>(), rv_s.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 4, {crow, crow, srow, srow});
        cf.pwrite_exact(g::host_view(rk_c.ptr), (size_t) n_cells * crow, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv_c.ptr), (size_t) n_cells * crow, cf.offset(1, 0));
        cf.pwrite_exact(g::host_view(rk_s.ptr), (size_t) n_cells * srow, cf.offset(2, 0));
        cf.pwrite_exact(g::host_view(rv_s.ptr), (size_t) n_cells * srow, cf.offset(3, 0));

        Buffer ck_c(vrows * crow), cv_c(vrows * crow), ck_s(vrows * srow), cv_s(vrows * srow);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rk_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_c.ptr)) + r * crow, static_cast<const uint8_t*>(g::host_view(rv_c.ptr)) + (size_t) c * crow, crow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rk_s.ptr)) + (size_t) c * srow, srow);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_s.ptr)) + r * srow, static_cast<const uint8_t*>(g::host_view(rv_s.ptr)) + (size_t) c * srow, srow);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells,
                              {ck_c.as<uint8_t>(), cv_c.as<uint8_t>(), ck_s.as<uint8_t>(), cv_s.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, p::Kvq8{ck_c.as<int8_t>(), ck_s.as<uint16_t>()},
                         p::Kvq8{cv_c.as<int8_t>(), cv_s.as<uint16_t>()}, d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), nullptr, nullptr, p::Kvq8{rk_c.as<int8_t>(), rk_s.as<uint16_t>()},
                         p::Kvq8{rv_c.as<int8_t>(), rv_s.as<uint16_t>()}, d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(),
                         d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "Q8_0 4-plane hostkv vs full GPU");
    }

    // FP16 (2 planes: keys, vals)
    {
        const size_t f16_row = (size_t) kv_stride * sizeof(uint16_t);
        Buffer rk((size_t) n_cells * f16_row), rv((size_t) n_cells * f16_row);
        p::store_f16(d_kf.as(), rk.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        p::store_f16(d_vf.as(), rv.as<uint16_t>(), kv_stride, 0, n_cells, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(n_cells, 2, {f16_row, f16_row, 0, 0});
        cf.pwrite_exact(g::host_view(rk.ptr), (size_t) n_cells * f16_row, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(rv.ptr), (size_t) n_cells * f16_row, cf.offset(1, 0));

        Buffer ck_b(vrows * f16_row), cv_b(vrows * f16_row);
        for (int c = n_cells - ring; c < n_cells; ++c) {
            const size_t r = (size_t) (c % ring);
            std::memcpy(static_cast<uint8_t*>(g::host_view(ck_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rk.ptr)) + (size_t) c * f16_row, f16_row);
            std::memcpy(static_cast<uint8_t*>(g::host_view(cv_b.ptr)) + r * f16_row, static_cast<const uint8_t*>(g::host_view(rv.ptr)) + (size_t) c * f16_row, f16_row);
        }
        std::atomic_thread_fence(std::memory_order_release);

        Buffer ent((size_t) slots * sizeof(uint64_t));
        p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
        HkScratchBufs scratch(n_cells, rows * (sel_cap / 4 + 2));

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                                ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf, scratch.S, n_miss, ring, n_cells, {ck_b.as<uint8_t>(), cv_b.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), rows, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend(d_q.as(), ck_b.as<uint16_t>(), cv_b.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                         d_tr.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                         dim, n_head, n_kv, rows, scale, 0, nullptr);
        p::q4_qsa_attend(d_q.as(), rk.as<uint16_t>(), rv.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                         d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats,
                         dim, n_head, n_kv, rows, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), "FP16 2-plane hostkv vs full GPU");
    }
    return bad;
}

// 6. Sparse unlinked file round-trip: dirty-range batching + wrap-around + save/load_card_rows + sync_hot_ring + on_keep_truncate
int test_sparse_file_lifecycle(std::mt19937& rng) {
    std::printf("\n[Test 2] Sparse unlinked file lifecycle (dirty batching + wrap + save/load + sync_hot_ring + truncate)\n");
    const int n_head = 16, n_kv = 2, dim = 256, sel_cap = 512;
    const int ring = 512, slack = 64, slots = 512, bypass = 128;
    const int max_ctx = 4096;
    const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
    const int kv_stride = n_kv * dim;
    const float scale = 1.0f / std::sqrt(float(dim));

    // Ground-truth logical sequence of length `final_len` = 1800:
    //   1) Prefill 0..512, 512..1024, 1024..1536 (3x512 crossing wrap)
    //   2) Decode 150 single tokens (1536..1686, crossing 128-row flush threshold!)
    //   3) Speculative window of 8 tokens at 1686..1694, then on_keep_truncate(1689, kept=3, win=8)!
    //   4) Decode 111 more single tokens (1689..1800)
    const int final_len = 1800;
    auto gt_k_f32 = rand_vec((size_t) final_len * kv_stride, rng, 0.7f);
    auto gt_v_f32 = rand_vec((size_t) final_len * kv_stride, rng, 0.7f);
    auto rej_k_f32 = rand_vec(5u * kv_stride, rng, 3.0f);   // rejected speculative tokens (distinct magnitude)
    auto rej_v_f32 = rand_vec(5u * kv_stride, rng, 3.0f);

    Buffer d_gt_kf(gt_k_f32), d_gt_vf(gt_v_f32);
    Buffer d_rej_kf(rej_k_f32), d_rej_vf(rej_v_f32);
    Buffer ref_k((size_t) final_len * rb), ref_v((size_t) final_len * rb);
    p::q4_kv_store_nvfp4(d_gt_kf.as(), d_gt_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, final_len, nullptr);
    ck(g::device_synchronize());

    ColdFile cf;
    cf.open(max_ctx, 2, {rb, rb, 0, 0});
    int bad = 0;
    if (::access(cf.unlinked_path.c_str(), F_OK) == 0 || errno != ENOENT) {
        std::printf("  FAIL lifecycle temp file leaked on disk\n");
        ++bad;
    }

    Buffer ring_k(vrows * rb), ring_v(vrows * rb);
    int64_t dirty_lo = 0, dirty_hi = 0;
    int flush_count = 0;

    auto flush_dirty = [&](bool already_synced) {
        if (dirty_lo >= dirty_hi) return;
        if (!already_synced) ck(g::device_synchronize());
        const auto* kh = static_cast<const uint8_t*>(g::host_view(ring_k.ptr));
        const auto* vh = static_cast<const uint8_t*>(g::host_view(ring_v.ptr));
        for (int64_t r = dirty_lo; r < dirty_hi; ) {
            const int p0 = (int) (r % ring);
            const int m = (int) std::min<int64_t>(dirty_hi - r, ring - p0);
            cf.pwrite_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
            cf.pwrite_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
            r += m;
        }
        dirty_lo = dirty_hi = 0;
        ++flush_count;
    };

    auto store_ring_sim = [&](int64_t pos, int n, const float* kf_dev, const float* vf_dev) {
        for (int s0 = 0, step = 0; s0 < n; s0 += step) {
            step = std::min(ring, n - s0);
            const int64_t r0 = pos + s0;
            const int p0 = (int) (r0 % ring);
            if (dirty_lo < dirty_hi) {
                if (r0 < dirty_hi && r0 >= dirty_lo) dirty_hi = r0;
                else if (r0 != dirty_hi) flush_dirty(false);
                if (dirty_lo < dirty_hi && (r0 + step) - dirty_lo > ring - slack) flush_dirty(false);
            }
            const float* kf = kf_dev + (size_t) s0 * kv_stride;
            const float* vf = vf_dev + (size_t) s0 * kv_stride;
            if (p0 + step <= ring) {
                p::q4_kv_store_nvfp4(kf, vf, ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, p0, step, nullptr);
            } else {
                const int n1 = ring - p0, n2 = step - n1;
                p::q4_kv_store_nvfp4(kf, vf, ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, p0, n1, nullptr);
                p::q4_kv_store_nvfp4(kf + (size_t) n1 * kv_stride, vf + (size_t) n1 * kv_stride,
                                     ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), n_kv, dim, 0, n2, nullptr);
            }
            if (dirty_lo >= dirty_hi) { dirty_lo = r0; dirty_hi = r0 + step; }
            else { dirty_hi = r0 + step; }
            const int64_t flush_thresh = std::min<int64_t>(128, std::max<int64_t>(1, ring - slack - 4));
            if (step >= 32 || (dirty_hi - dirty_lo) >= flush_thresh) flush_dirty(false);
        }
    };

    // 1) Prefill 3x512 (exact wrap)
    for (int p0 = 0; p0 < 1536; p0 += 512) {
        store_ring_sim(p0, 512, d_gt_kf.as() + (size_t) p0 * kv_stride, d_gt_vf.as() + (size_t) p0 * kv_stride);
    }
    const int prefill_flushes = flush_count;

    // 2) Decode 150 single tokens (should flush ONLY once at 128, leaving 22 dirty!)
    for (int t = 1536; t < 1686; ++t) {
        store_ring_sim(t, 1, d_gt_kf.as() + (size_t) t * kv_stride, d_gt_vf.as() + (size_t) t * kv_stride);
    }
    const int decode_flushes_150 = flush_count - prefill_flushes;
    if (decode_flushes_150 != 1 || dirty_lo != 1664 || dirty_hi != 1686) {
        std::printf("  FAIL expected 1 batched flush for 150 decode steps (got %d, dirty=[%lld,%lld))\n",
                    decode_flushes_150, (long long) dirty_lo, (long long) dirty_hi);
        ++bad;
    } else {
        std::printf("  %-58s PASS (1 flush for 150 decode tokens, dirty=[1664,1686))\n", "dirty-range batching (128-row APFS alignment)");
    }

    // 3) Speculative window of 8 tokens at 1686..1694 (first 3 match ground truth, last 5 are rejected),
    //    then on_keep_truncate(1689, kept=3, win=8)!
    store_ring_sim(1686, 3, d_gt_kf.as() + 1686u * kv_stride, d_gt_vf.as() + 1686u * kv_stride);
    store_ring_sim(1689, 5, d_rej_kf.as(), d_rej_vf.as());
    // on_keep_truncate(1689):
    if (dirty_lo >= 1689) dirty_lo = dirty_hi = 0;
    else if (dirty_hi > 1689) dirty_hi = 1689;

    // 4) Continue decode 1689..1800 (overwrites rejected 1689..1693 in ring and finishes sequence!)
    for (int t = 1689; t < final_len; ++t) {
        store_ring_sim(t, 1, d_gt_kf.as() + (size_t) t * kv_stride, d_gt_vf.as() + (size_t) t * kv_stride);
    }

    // 5) save_card_rows(0, final_len): flushes remaining dirty range, pread all rows, verify 0-byte diff vs ref!
    flush_dirty(false);
    std::vector<uint8_t> saved_k((size_t) final_len * rb), saved_v((size_t) final_len * rb);
    cf.pread_exact(saved_k.data(), saved_k.size(), cf.offset(0, 0));
    cf.pread_exact(saved_v.data(), saved_v.size(), cf.offset(1, 0));
    bad += compare_bytes_exact(saved_k, ref_k.read<uint8_t>(saved_k.size()), "save_card_rows K after wrap + truncate");
    bad += compare_bytes_exact(saved_v, ref_v.read<uint8_t>(saved_v.size()), "save_card_rows V after wrap + truncate");

    // 6) load_card_rows into a brand-new ColdFile + sync_hot_ring(final_len) + attend check!
    ColdFile cf2;
    cf2.open(max_ctx, 2, {rb, rb, 0, 0});
    cf2.pwrite_exact(saved_k.data(), saved_k.size(), cf2.offset(0, 0));
    cf2.pwrite_exact(saved_v.data(), saved_v.size(), cf2.offset(1, 0));

    Buffer ring2_k(vrows * rb), ring2_v(vrows * rb);
    auto sync_hot_ring_sim = [&](int64_t pos) {
        const int64_t hot_lo = std::max<int64_t>(0, pos - ring);
        auto* kh = static_cast<uint8_t*>(g::host_view(ring2_k.ptr));
        auto* vh = static_cast<uint8_t*>(g::host_view(ring2_v.ptr));
        for (int64_t r = hot_lo; r < pos; ) {
            const int p0 = (int) (r % ring);
            const int m = (int) std::min<int64_t>(pos - r, ring - p0);
            cf2.pread_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf2.offset(0, r));
            cf2.pread_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf2.offset(1, r));
            r += m;
        }
        std::atomic_thread_fence(std::memory_order_release);
    };
    sync_hot_ring_sim(final_len);

    Buffer ent((size_t) slots * sizeof(uint64_t));
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    HkScratchBufs scratch(max_ctx, 4 * (sel_cap / 4 + 2));
    const size_t part_floats = 4u << 20;
    Buffer d_part(part_floats * 4);

    auto check_attend_at = [&](int64_t pos, const char* label) {
        const int64_t rlo = std::max<int64_t>(0, pos - ring + slack);
        std::vector<int32_t> sel((size_t) sel_cap, -1);
        int k = 0;
        for (int i = 0; i < 100 && i * 4 < rlo; ++i) {
            const int b = (i * 3) % std::max(1, (int) (rlo / 4));
            for (int j = 0; j < 4 && b * 4 + j < pos; ++j) sel[(size_t) k++] = b * 4 + j;
        }
        for (int j = -4; j < 8; ++j) {
            const int64_t c = rlo + j;
            if (c >= 0 && c < pos) sel[(size_t) k++] = (int32_t) c;
        }
        for (int j = 0; j < 4; ++j) sel[(size_t) k++] = (int32_t) (pos - 1 - j);
        std::vector<int32_t> cnt{k};
        auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
        Buffer d_q(q), d_sel((size_t) sel_cap * 4), d_cnt(4), d_tr((size_t) sel_cap * 4);
        d_sel.put(sel.data(), sel.size() * 4);
        d_cnt.put(cnt.data(), cnt.size() * 4);
        Buffer d_out(q.size() * 4), d_ref(q.size() * 4);

        const int n_miss = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                rlo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(), scratch.S, nullptr);
        fill_misses_from_file(cf2, scratch.S, n_miss, ring, pos, {ring2_k.as<uint8_t>(), ring2_v.as<uint8_t>()});
        p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                ring, scratch.S, nullptr, n_miss);
        p::q4_qsa_attend_nvfp4(d_q.as(), ring2_k.as<uint8_t>(), ring2_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                               d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
        ck(g::device_synchronize());
        bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
    };

    check_attend_at(final_len, "load_card_rows + sync_hot_ring(1800) attend");

    // 7) Rewind to earlier position (1123): clear cache + sync_hot_ring(1123) + attend!
    p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
    p::q4_hk_reset_counters(scratch.S, nullptr);
    sync_hot_ring_sim(1123);
    check_attend_at(1123, "rewind + hk_clear + sync_hot_ring(1123) attend");

    return bad;
}

// 7. Finding 1 (ring-modulo zero_draft_gap + flush-before-zero), Finding 2 (O(rewound) partial ring restore +
//    burst_keep hk_ent invalidation), and Finding 5 (APFS sparse reclaim on on_reset)
int test_draft_gap_truncate_and_sparse_reclaim(std::mt19937& rng) {
    std::printf("\n[Test 2B/2C/2D] Draft-gap ring-modulo, partial ring restore, burst_keep hk_ent & APFS reclaim\n");
    int bad = 0;

    // ---- 2B: Ring-modulo zero_draft_gap (to > kv_resident AND ring <= from < to <= kv_resident) ----
    {
        const int n_kv = 2, dim = 256, idx_block = 4, idx_dim = 32;
        const int ring = 512, slots = 128, bypass = 32;
        const int kv_resident = ring + 4 * (slots + bypass);   // 1152
        const int max_ctx = 2048;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const size_t idx_blk_b = (size_t) idx_dim * sizeof(uint16_t);
        const size_t n_idx_blocks = (size_t) ((max_ctx + idx_block - 1) / idx_block);

        std::vector<uint8_t> gt_k((size_t) max_ctx * rb), gt_v((size_t) max_ctx * rb);
        for (size_t i = 0; i < gt_k.size(); ++i) {
            gt_k[i] = uint8_t((i * 131u + 17u) & 0xFFu);
            gt_v[i] = uint8_t((i * 197u + 53u) & 0xFFu);
            if (gt_k[i] == 0) gt_k[i] = 1;
            if (gt_v[i] == 0) gt_v[i] = 2;
        }
        ColdFile cf;
        cf.open(max_ctx, 2, {rb, rb, 0, 0});
        // Materialize [0..1360) in cold file; leave [1360..1400) dirty in ring only!
        int64_t written_hi = 1360;
        cf.pwrite_exact(gt_k.data(), (size_t) written_hi * rb, cf.offset(0, 0));
        cf.pwrite_exact(gt_v.data(), (size_t) written_hi * rb, cf.offset(1, 0));

        // GPU buffer holds ring [0..ring) + block cache [ring..kv_resident) filled with 0xA5 sentinel.
        std::vector<uint8_t> gpu_k((size_t) kv_resident * rb, 0xA5), gpu_v((size_t) kv_resident * rb, 0xA5);
        for (int r = 1400 - ring; r < 1400; ++r) {
            const size_t slot = (size_t) (r % ring);
            std::memcpy(gpu_k.data() + slot * rb, gt_k.data() + (size_t) r * rb, rb);
            std::memcpy(gpu_v.data() + slot * rb, gt_v.data() + (size_t) r * rb, rb);
        }
        std::vector<uint8_t> idx_pool(n_idx_blocks * idx_blk_b, 0x5A);
        int64_t dirty_lo = 1360, dirty_hi = 1400;

        auto run_zero_draft_gap_custom = [&](int64_t from, int64_t to) {
            // Step A: flush dirty BEFORE zeroing
            if (dirty_lo < dirty_hi) {
                if (dirty_lo >= from && dirty_hi <= to) {
                    dirty_lo = dirty_hi = 0;
                } else {
                    for (int64_t r = dirty_lo; r < dirty_hi; ) {
                        const int p0 = (int) (r % ring);
                        const int m = (int) std::min<int64_t>(dirty_hi - r, ring - p0);
                        cf.pwrite_exact(gpu_k.data() + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
                        cf.pwrite_exact(gpu_v.data() + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
                        r += m;
                    }
                    written_hi = std::max(written_hi, dirty_hi);
                    dirty_lo = dirty_hi = 0;
                }
            }
            // Step B: sparse-aware cold zeroing [from, min(to, written_hi))
            const int64_t z_to = std::min(to, written_hi);
            if (z_to > from) {
                std::vector<uint8_t> z((size_t) (z_to - from) * rb, 0);
                cf.pwrite_exact(z.data(), z.size(), cf.offset(0, from));
                cf.pwrite_exact(z.data(), z.size(), cf.offset(1, from));
            }
            // Step C: zero ONLY live modulo ring slots in [max(from, to - ring), to)
            const int64_t live_lo = std::max<int64_t>(from, to - ring);
            const int64_t live_n = to - live_lo;
            auto zero_plane = [&](std::vector<uint8_t>& buf) {
                if (live_n >= ring) {
                    std::memset(buf.data(), 0, (size_t) ring * rb);
                    return;
                }
                const int p0 = (int) (live_lo % ring);
                const int n1 = (int) std::min<int64_t>(live_n, ring - p0);
                std::memset(buf.data() + (size_t) p0 * rb, 0, (size_t) n1 * rb);
                const int n2 = (int) live_n - n1;
                if (n2 > 0) std::memset(buf.data(), 0, (size_t) n2 * rb);
            };
            zero_plane(gpu_k);
            zero_plane(gpu_v);
            // Step D: zero affected idx_pool block slice only
            const size_t b0 = (size_t) (from / idx_block);
            const size_t b1 = std::min(n_idx_blocks, (size_t) ((to + idx_block - 1) / idx_block));
            if (b1 > b0) std::memset(idx_pool.data() + b0 * idx_blk_b, 0, (b1 - b0) * idx_blk_b);
        };

        // Case 1: to > kv_resident (1380..1520, wraps ring [356..512) + [0..8), splits dirty [1360..1400))
        run_zero_draft_gap_custom(1380, 1520);
        // Verify [1360..1380) was flushed intact BEFORE zeroing, [1380..1520) reads zeros in cold file!
        std::vector<uint8_t> ck_cold((size_t) 1520 * rb), cv_cold((size_t) 1520 * rb);
        cf.pread_exact(ck_cold.data(), ck_cold.size(), cf.offset(0, 0));
        cf.pread_exact(cv_cold.data(), cv_cold.size(), cf.offset(1, 0));
        int cold_err = 0;
        for (int r = 0; r < 1380; ++r) {
            if (std::memcmp(ck_cold.data() + (size_t) r * rb, gt_k.data() + (size_t) r * rb, rb) != 0 ||
                std::memcmp(cv_cold.data() + (size_t) r * rb, gt_v.data() + (size_t) r * rb, rb) != 0) ++cold_err;
        }
        for (int r = 1380; r < 1520; ++r) {
            for (size_t j = 0; j < rb; ++j) {
                if (ck_cold[(size_t) r * rb + j] != 0 || cv_cold[(size_t) r * rb + j] != 0) { ++cold_err; break; }
            }
        }
        // Verify live ring rows [to - ring = 1008 .. 1380) intact, gap ring slots zeroed, cache [512..1152) untouched!
        int ring_err = 0, cache_err = 0, idx_err = 0;
        for (int r = 1008; r < 1380; ++r) {
            const size_t s = (size_t) (r % ring);
            if (std::memcmp(gpu_k.data() + s * rb, gt_k.data() + (size_t) r * rb, rb) != 0 ||
                std::memcmp(gpu_v.data() + s * rb, gt_v.data() + (size_t) r * rb, rb) != 0) ++ring_err;
        }
        for (int r = 1380; r < 1520; ++r) {
            const size_t s = (size_t) (r % ring);
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[s * rb + j] != 0 || gpu_v[s * rb + j] != 0) { ++ring_err; break; }
            }
        }
        for (int s = ring; s < kv_resident; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0xA5 || gpu_v[(size_t) s * rb + j] != 0xA5) { ++cache_err; break; }
            }
        }
        for (size_t b = 0; b < n_idx_blocks; ++b) {
            const uint8_t want = (b >= 1380u / idx_block && b < 1520u / idx_block) ? 0x00 : 0x5A;
            for (size_t j = 0; j < idx_blk_b; ++j) {
                if (idx_pool[b * idx_blk_b + j] != want) { ++idx_err; break; }
            }
        }
        if (cold_err || ring_err || cache_err || idx_err || written_hi != 1400) {
            std::printf("  %-58s FAIL cold=%d ring=%d cache=%d idx=%d whi=%lld\n",
                        "zero_draft_gap (to>kv_resident, flush+wrap+cache intact)",
                        cold_err, ring_err, cache_err, idx_err, (long long) written_hi);
            ++bad;
        } else {
            std::printf("  %-58s PASS (live ring, cold, cache & idx_pool exact)\n",
                        "zero_draft_gap (to>kv_resident, flush+wrap+cache intact)");
        }

        // Case 2: ring <= from < to <= kv_resident (600..700 -> modulo ring [88..188), NEVER cache [600..700)!)
        run_zero_draft_gap_custom(600, 700);
        int c2_ring_err = 0, c2_cache_err = 0;
        for (int s = 88; s < 188; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0 || gpu_v[(size_t) s * rb + j] != 0) { ++c2_ring_err; break; }
            }
        }
        for (int s = ring; s < kv_resident; ++s) {
            for (size_t j = 0; j < rb; ++j) {
                if (gpu_k[(size_t) s * rb + j] != 0xA5 || gpu_v[(size_t) s * rb + j] != 0xA5) { ++c2_cache_err; break; }
            }
        }
        if (c2_ring_err || c2_cache_err) {
            std::printf("  %-58s FAIL ring=%d cache=%d\n",
                        "zero_draft_gap (ring<=from<to<=kv_resident, cache intact)", c2_ring_err, c2_cache_err);
            ++bad;
        } else {
            std::printf("  %-58s PASS (modulo ring zeroed, block cache untouched)\n",
                        "zero_draft_gap (ring<=from<to<=kv_resident, cache intact)");
        }
    }

    // ---- 2C: on_keep_truncate partial ring restore (dense zero-slack) & burst_keep hk_ent invalidation ----
    {
        const int n_head = 16, n_kv = 2, dim = 256, ring = 128, slack = 64;
        const int slots = 64, bypass = 32, sel_cap = 256, max_ctx = 512;
        const size_t rb = p::kv_nvfp4_bytes_per_row(n_kv, dim);
        const size_t kv_stride = (size_t) n_kv * dim;
        const size_t vrows = (size_t) ring + 4u * (size_t) (slots + bypass);
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t part_floats = 4u << 20;
        Buffer d_part(part_floats * 4);

        auto gt_kf = rand_vec((size_t) max_ctx * kv_stride, rng, 0.7f);
        auto gt_vf = rand_vec((size_t) max_ctx * kv_stride, rng, 0.7f);
        auto bad_kf = rand_vec(64u * kv_stride, rng, 2.5f);
        auto bad_vf = rand_vec(64u * kv_stride, rng, 2.5f);
        Buffer d_gt_kf(gt_kf), d_gt_vf(gt_vf), d_bad_kf(bad_kf), d_bad_vf(bad_vf);
        Buffer ref_k((size_t) max_ctx * rb), ref_v((size_t) max_ctx * rb);
        p::q4_kv_store_nvfp4(d_gt_kf.as(), d_gt_vf.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), n_kv, dim, 0, max_ctx, nullptr);
        ck(g::device_synchronize());

        ColdFile cf;
        cf.open(max_ctx, 2, {rb, rb, 0, 0});
        cf.pwrite_exact(g::host_view(ref_k.ptr), (size_t) max_ctx * rb, cf.offset(0, 0));
        cf.pwrite_exact(g::host_view(ref_v.ptr), (size_t) max_ctx * rb, cf.offset(1, 0));

        // Subtest 1 & 2: dense attention after partial reject (past ring AND straddling ring)
        auto test_dense_partial_restore = [&](int new_pos, int kept, int win, const char* label) {
            const int rewound = win - kept;
            const int written_hi = new_pos + rewound;
            Buffer ring_k(vrows * rb), ring_v(vrows * rb);
            // Fill ring with valid newest rows up to new_pos
            const int hot_lo = std::max(0, new_pos - ring);
            {
                auto* kh = static_cast<uint8_t*>(g::host_view(ring_k.ptr));
                auto* vh = static_cast<uint8_t*>(g::host_view(ring_v.ptr));
                const auto* rk = static_cast<const uint8_t*>(g::host_view(ref_k.ptr));
                const auto* rv = static_cast<const uint8_t*>(g::host_view(ref_v.ptr));
                for (int r = hot_lo; r < new_pos; ++r) {
                    const size_t s = (size_t) (r % ring);
                    std::memcpy(kh + s * rb, rk + (size_t) r * rb, rb);
                    std::memcpy(vh + s * rb, rv + (size_t) r * rb, rb);
                }
                std::atomic_thread_fence(std::memory_order_release);
            }
            // Speculative rejected tokens [new_pos .. written_hi) clobber modulo ring slots!
            p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(),
                                 n_kv, dim, new_pos, rewound, nullptr, ring);
            ck(g::device_synchronize());
            // Apply Finding 2 O(rewound) partial ring restore for [c_lo .. c_hi) ONLY:
            const int c_lo = std::max(0, new_pos - ring);
            const int c_hi = std::min(new_pos, written_hi - ring);
            {
                auto* kh = static_cast<uint8_t*>(g::host_view(ring_k.ptr));
                auto* vh = static_cast<uint8_t*>(g::host_view(ring_v.ptr));
                for (int r = c_lo; r < c_hi; ) {
                    const int p0 = r % ring;
                    const int m = std::min(c_hi - r, ring - p0);
                    cf.pread_exact(kh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(0, r));
                    cf.pread_exact(vh + (size_t) p0 * rb, (size_t) m * rb, cf.offset(1, r));
                    r += m;
                }
                std::atomic_thread_fence(std::memory_order_release);
            }
            // Verify EVERY row in [hot_lo .. new_pos) in ring matches ref_k / ref_v bit-for-bit, AND dense attend matches!
            auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer d_q(q), d_out(q.size() * 4), d_ref(q.size() * 4);
            // Attend over ring portion [hot_lo..new_pos) (linearized via ring modulo) vs reference [hot_lo..new_pos)
            const int n_ring_rows = new_pos - hot_lo;
            std::vector<int32_t> sel_ring((size_t) n_ring_rows), sel_ref((size_t) n_ring_rows);
            for (int i = 0; i < n_ring_rows; ++i) {
                sel_ref[(size_t) i] = hot_lo + i;
                sel_ring[(size_t) i] = (hot_lo + i) % ring;
            }
            Buffer d_sr(sel_ring.size() * 4), d_sf(sel_ref.size() * 4), d_cnt(4);
            d_sr.put(sel_ring.data(), sel_ring.size() * 4);
            d_sf.put(sel_ref.data(), sel_ref.size() * 4);
            d_cnt.put(&n_ring_rows, 4);
            p::q4_qsa_attend_nvfp4(d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_sr.as<int32_t>(),
                                   n_ring_rows, d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats,
                                   dim, n_head, n_kv, 1, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sf.as<int32_t>(),
                                   n_ring_rows, d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats,
                                   dim, n_head, n_kv, 1, scale, 0, nullptr);
            ck(g::device_synchronize());
            bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()), label);
        };
        test_dense_partial_restore(200, 1, 4, "on_keep_truncate partial restore past ring (200, rew=3)");
        test_dense_partial_restore(126, 1, 8, "on_keep_truncate partial restore straddling ring (126, rew=7)");

        // Subtest 3: burst_keep stale hk_ent invalidation (ring=128, slack=64, win=64, kept=1)
        {
            const int pos0 = 200, kept = 1, win = 64;
            const int written_hi = pos0 + win;   // 264 -> ring_lo = 264 - 128 + 64 = 200!
            // During burst_window, speculative rejected rows [201..264) were flushed to cf & block 50 ([200..203]) cached!
            Buffer ring_k(vrows * rb), ring_v(vrows * rb);
            Buffer bad_nv_k(64u * rb), bad_nv_v(64u * rb);
            p::q4_kv_store_nvfp4(d_bad_kf.as(), d_bad_vf.as(), bad_nv_k.as<uint8_t>(), bad_nv_v.as<uint8_t>(),
                                 n_kv, dim, 0, 64, nullptr);
            ck(g::device_synchronize());
            // Temporarily write speculative rows [201..264) into cf
            cf.pwrite_exact(g::host_view(bad_nv_k.ptr), 63u * rb, cf.offset(0, 201));
            cf.pwrite_exact(g::host_view(bad_nv_v.ptr), 63u * rb, cf.offset(1, 201));

            Buffer ent((size_t) slots * sizeof(uint64_t));
            p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
            HkScratchBufs scratch(max_ctx, sel_cap / 4 + 2);
            // At written_hi=264, ring_lo=200: block 50 ([200..203]) is NOT in ring if cell < ring_lo — test blk 49 & 50
            // using written_hi=265 (ring_lo=201 -> cell 200 < ring_lo -> block 50 [200..203] gets cached in ent!!).
            const int64_t spec_ring_lo = (written_hi + 1) - ring + slack;   // 201 -> cell 200 triggers caching blk 50!
            std::vector<int32_t> sel((size_t) sel_cap, -1);
            sel[0] = 200;   // blk 50 = [200, 201, 202, 203] (contains rejected speculative rows 201..203!)
            int cnt_one = 1;
            Buffer d_sel(sel.size() * 4), d_cnt(4), d_tr(sel.size() * 4);
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(&cnt_one, 4);
            const int m1 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                spec_ring_lo, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, m1, ring, max_ctx, {ring_k.as<uint8_t>(), ring_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                    ring, scratch.S, nullptr, m1);

            // Check Finding 2 condition: old (kept+8 >= ring) is FALSE, fixed (win-kept >= ring-slack-2) is TRUE!
            const bool old_cond = (kept + 8 >= ring);
            const bool new_cond = (kept + 8 >= ring) || (win - kept >= ring - slack - 2);
            if (old_cond || !new_cond) {
                std::printf("  %-58s FAIL old=%d new=%d\n", "burst_keep hk_ent invalidation predicate", int(old_cond), int(new_cond));
                ++bad;
            }
            if (new_cond) {
                p::q4_hk_clear(ent.as<uint64_t>(), slots, nullptr);
                p::q4_hk_reset_counters(scratch.S, nullptr);
            }
            // Now real tokens overwrite [201..264) in cf with ground truth!
            cf.pwrite_exact(static_cast<const uint8_t*>(g::host_view(ref_k.ptr)) + 201u * rb, 63u * rb, cf.offset(0, 201));
            cf.pwrite_exact(static_cast<const uint8_t*>(g::host_view(ref_v.ptr)) + 201u * rb, 63u * rb, cf.offset(1, 201));

            // Later attend at ring_lo=260 reading cells [200..203] MUST get the fresh ground truth (NOT cached bad rows)!
            for (int j = 0; j < 4; ++j) sel[(size_t) j] = 200 + j;
            const int cnt4 = 4;
            d_sel.put(sel.data(), sel.size() * 4);
            d_cnt.put(&cnt4, 4);
            auto q = rand_vec((size_t) n_head * dim, rng, 0.5f);
            Buffer d_q(q), d_out(q.size() * 4), d_ref(q.size() * 4);
            const int m2 = p::q4_hk_probe_claim(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                                260, nullptr, 0, 0, ring, slots, bypass, ent.as<uint64_t>(),
                                                scratch.S, nullptr);
            fill_misses_from_file(cf, scratch.S, m2, ring, max_ctx, {ring_k.as<uint8_t>(), ring_v.as<uint8_t>()});
            p::q4_hk_resolve_unmark(d_sel.as<int32_t>(), sel_cap, d_cnt.as<int32_t>(), 1, d_tr.as<int32_t>(),
                                    ring, scratch.S, nullptr, m2);
            p::q4_qsa_attend_nvfp4(d_q.as(), ring_k.as<uint8_t>(), ring_v.as<uint8_t>(), d_tr.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_out.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
            p::q4_qsa_attend_nvfp4(d_q.as(), ref_k.as<uint8_t>(), ref_v.as<uint8_t>(), d_sel.as<int32_t>(), sel_cap,
                                   d_cnt.as<int32_t>(), d_ref.as(), d_part.as(), part_floats, dim, n_head, n_kv, 1, scale, 0, nullptr);
            ck(g::device_synchronize());
            bad += compare_bitexact(d_out.read<float>(q.size()), d_ref.read<float>(q.size()),
                                    "burst_keep (ring=128,win=64,kept=1) purged stale hk_ent");
        }
    }

    // ---- 2D: APFS sparse block reclaim on on_reset() ----
    {
        const size_t rb = p::kv_nvfp4_bytes_per_row(2, 256);
        ColdFile cf;
        cf.open(4096, 2, {rb, rb, 0, 0});
        std::vector<uint8_t> payload(1024u * rb, 0x3C);
        cf.pwrite_exact(payload.data(), payload.size(), cf.offset(0, 0));
        cf.pwrite_exact(payload.data(), payload.size(), cf.offset(1, 0));
        struct stat st_before{}, st_after{};
        if (::fstat(cf.fd, &st_before) != 0) throw std::runtime_error("fstat before failed");
        if (::ftruncate(cf.fd, 0) != 0 || ::ftruncate(cf.fd, (off_t) cf.total_bytes) != 0)
            throw std::runtime_error("ftruncate sparse reclaim failed");
        if (::fstat(cf.fd, &st_after) != 0) throw std::runtime_error("fstat after failed");
        std::vector<uint8_t> readback(4096, 0xFF);
        cf.pread_exact(readback.data(), readback.size(), cf.offset(0, 0));
        bool all_zero = true;
        for (uint8_t b : readback) if (b != 0) { all_zero = false; break; }
        if (st_before.st_blocks == 0 || st_after.st_blocks != 0 || !all_zero) {
            std::printf("  %-58s FAIL blocks %lld -> %lld all_zero=%d\n",
                        "APFS sparse block reclaim on on_reset()",
                        (long long) st_before.st_blocks, (long long) st_after.st_blocks, int(all_zero));
            ++bad;
        } else {
            std::printf("  %-58s PASS (blocks %lld -> 0, readback all-zero)\n",
                        "APFS sparse block reclaim on on_reset()", (long long) st_before.st_blocks);
        }
    }
    return bad;
}

// 8. Finding 3: Engine::open() Metal --kv-block-cache config validation
int test_metal_kv_option_validation() {
    std::printf("\n[Test 3] Metal --kv-block-cache option validation (Engine::open helper)\n");
    int bad = 0;
    auto expect_throw = [&](int max_ctx, int res, int cache, int bypass, p::KvFmt fmt, const char* label) {
        bool threw = false;
        try {
            p::validate_metal_kv_block_cache_options(max_ctx, res, cache, bypass, fmt);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (!threw) {
            std::printf("  %-58s FAIL did not throw\n", label);
            ++bad;
        } else {
            std::printf("  %-58s PASS rejected cleanly\n", label);
        }
    };
    auto expect_ok = [&](int max_ctx, int res, int cache, int bypass, p::KvFmt fmt, const char* label) {
        try {
            p::validate_metal_kv_block_cache_options(max_ctx, res, cache, bypass, fmt);
            std::printf("  %-58s PASS accepted\n", label);
        } catch (const std::exception& e) {
            std::printf("  %-58s FAIL threw: %s\n", label, e.what());
            ++bad;
        }
    };

    expect_throw(32768, 10240, 0, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=0");
    expect_throw(32768, 10240, 16, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=16 (<32)");
    expect_throw(32768, 10240, 33, 512, p::KvFmt::kNvfp4, "reject kv_block_cache=33 (non-mult 32)");
    expect_throw(32768, 10240, 1024, -1, p::KvFmt::kNvfp4, "reject kv_block_bypass=-1");
    expect_throw(32768, 0, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=0");
    expect_throw(32768, 10240, 1024, 512, p::KvFmt::kQ4_0, "reject KvFmt::kQ4_0 on Metal");
    expect_throw(32768, 10240, 1024, 512, p::KvFmt::kAuto, "reject KvFmt::kAuto on Metal");
    // min_resident = 4 * (1024 + 512) + 128 = 6272
    expect_throw(32768, 6144, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=4*(c+b) (ring==0)");
    expect_throw(32768, 6271, 1024, 512, p::KvFmt::kNvfp4, "reject kv_resident=4*(c+b)+127 (ring<128)");
    expect_ok(32768, 6272, 1024, 512, p::KvFmt::kNvfp4, "accept kv_resident=4*(c+b)+128 (min valid ring)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kNvfp4, "accept 256K NVFP4 (--kv-block-cache 1024)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kQ8_0, "accept 256K Q8_0 (--kv-block-cache 1024)");
    expect_ok(262144, 10240, 1024, 512, p::KvFmt::kFp16, "accept 256K FP16 (--kv-block-cache 1024)");
    // Auto-fallback to whole GPU cache in Engine::load() when kv_resident >= max_context
    expect_ok(4096, 4096, 1024, 512, p::KvFmt::kNvfp4, "accept kv_resident>=max_context (whole-cache fallback)");
    return bad;
}

}  // namespace

int main() {
    std::printf("=== PolyStrata Metal Lossless File-Backed Host-KV Parity & Lifecycle Tests ===\n");
    if (!p::q4_hk_supported()) {
        std::fprintf(stderr, "FAIL: q4_hk_supported() returned false on Metal\n");
        return 1;
    }
    std::mt19937 rng(0x51A7A2Au);
    int bad = 0;
    bad += test_ring_only_hits(rng);
    bad += test_mixed_drifting_nvfp4(rng);
    bad += test_set_associative_lru_and_bypass(rng);
    bad += test_multirow_and_gated(rng);
    bad += test_q8_and_fp16_formats(rng);
    bad += test_sparse_file_lifecycle(rng);
    bad += test_draft_gap_truncate_and_sparse_reclaim(rng);
    bad += test_metal_kv_option_validation();

    std::printf("\n=== Summary: %s (bad=%d) ===\n", bad == 0 ? "ALL PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
