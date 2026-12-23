#include "engine.hpp"
#include "mmq.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "../../metal/src/poly/gr_mpp_i8.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/moe_mpp_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include <unistd.h>
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

using strata::poly::Engine;
using strata::poly::Layer;
using strata::poly::Workers;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "prefill_ttft_test FAILED: %s\n", what);
        std::exit(1);
    }
}

class PrefillTestEngine final : public Engine {
public:
    PrefillTestEngine() {
        n_expert_ = 8;
        n_used_ = 4;
        n_moe_ = 1;
        cached_ = 2;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].slot.assign(8, nullptr);
        dummy_vram_.assign(2, 1);
        layers_[0].slot[0] = &dummy_vram_[0];
        layers_[0].slot[1] = &dummy_vram_[1];
    }

    void set_opts(float pbias, int pbias_max, float skip_w, float pf_skip_w, bool tail_renorm) {
        opt_.prefill_cache_bias = pbias;
        opt_.prefill_cache_bias_max = pbias_max;
        opt_.skip_weight = skip_w;
        opt_.prefill_skip_weight = pf_skip_w;
        opt_.tail_renorm = tail_renorm;
    }
    void set_all_cached(bool v) { cached_ = v ? n_expert_ : 2; }
    void set_block_pass(bool v) { block_pass_ = v; }
    void set_in_step(bool v) { in_step_ = v; }

    void set_prefill_prefetch(bool v) { opt_.prefill_prefetch = v; }
    void set_cache_bias_from_rank(int k) { opt_.cache_bias_from_rank = k; }
    void set_stage_ahead(int v) { opt_.stage_ahead = v; }
    void set_shared_ahead(bool v) { shared_ahead_ = v; }
    void set_host_pages_dropped(bool v) { host_pages_dropped_ = v; }
    void set_stage_uncached(bool v) { stage_uncached_ = v; }
    void set_kept(std::vector<uint8_t> v) { kept_ = std::move(v); }
    bool test_stage_expert_uncached(int il, size_t e) const noexcept { return stage_expert_uncached(il, e); }

    bool test_pbias_active(int n) const { return prefill_bias_active(n); }
    bool test_moe_rows_ahead(int n) const { return moe_rows_ahead(n); }
    bool test_read_cross_layer_prefetch(int all) const { return read_cross_layer_prefetch(all); }
    void call_prefetch_layer(int il) const { prefetch_layer_cold_experts(il); }
    static int test_adaptive_swap_trade_cap(int base_cap, std::optional<uint64_t> avail_bytes,
                                            uint64_t min_free_bytes, int in_flight = 0) noexcept {
        return adaptive_swap_trade_cap(base_cap, avail_bytes, min_free_bytes, in_flight);
    }
    void set_pos_and_max_context(int64_t pos, int max_ctx) {
        pos_ = pos;
        opt_.max_context = max_ctx;
    }
    int test_room(int n) const { return room(n); }
    int test_room_key(int n) const { return room_key(n); }
    void set_draft_state(bool draft, float boost, bool explicit_boost, int expert_cap = -1) {
        draft_ = draft;
        opt_.draft_cache_boost = boost;
        opt_.draft_cache_boost_explicit = explicit_boost;
        expert_cap_ = expert_cap;
    }
    float test_effective_draft_cache_boost() const noexcept { return effective_draft_cache_boost(); }

    void test_pool_read_fused_and_unfused_parity() {
        namespace fs = std::filesystem;
        const fs::path tmp = fs::temp_directory_path() / "polystrata_prefill_ttft_pool_read_test.bin";
        struct Cleanup {
            fs::path p;
            ~Cleanup() {
                std::error_code ec;
                fs::remove(p, ec);
            }
        } cleanup{tmp};

        constexpr int ne = 4;
        constexpr size_t gu = 192;
        constexpr size_t u_same = 192;
        constexpr size_t u_mixed = 128;
        constexpr size_t dn = 160;
        // Build a synthetic file holding:
        //   [0 .. fused_gu_end): fused gate|up (4 experts * (192 + 192) = 1536 bytes)
        //   [off_gate ..):       unfused gate  (4 experts * 192 = 768 bytes)
        //   [off_up ..):         unfused up    (4 experts * 192 = 768 bytes)
        //   [off_up_mix ..):     mixed up      (4 experts * 128 = 512 bytes)
        //   [off_down ..):       down          (4 experts * 160 = 640 bytes)
        const size_t off_fused = 0;
        const size_t off_gate = off_fused + (size_t) ne * (gu + u_same);
        const size_t off_up = off_gate + (size_t) ne * gu;
        const size_t off_up_mix = off_up + (size_t) ne * u_same;
        const size_t off_down = off_up_mix + (size_t) ne * u_mixed;
        const size_t total = off_down + (size_t) ne * dn;

        std::vector<uint8_t> backing(total, 0);
        for (int e = 0; e < ne; ++e) {
            for (size_t i = 0; i < gu; ++i) {
                const uint8_t b = (uint8_t) ((e * 37 + i * 3 + 11) & 0xFF);
                backing[off_fused + (size_t) e * (gu + u_same) + i] = b;
                backing[off_gate + (size_t) e * gu + i] = b;
            }
            for (size_t i = 0; i < u_same; ++i) {
                const uint8_t b = (uint8_t) ((e * 53 + i * 5 + 29) & 0xFF);
                backing[off_fused + (size_t) e * (gu + u_same) + gu + i] = b;
                backing[off_up + (size_t) e * u_same + i] = b;
            }
            for (size_t i = 0; i < u_mixed; ++i) {
                backing[off_up_mix + (size_t) e * u_mixed + i] = (uint8_t) ((e * 71 + i * 7 + 43) & 0xFF);
            }
            for (size_t i = 0; i < dn; ++i) {
                backing[off_down + (size_t) e * dn + i] = (uint8_t) ((e * 97 + i * 11 + 61) & 0xFF);
            }
        }
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(backing.data()), (std::streamsize) backing.size());
            require(out.good(), "failed to write temp backing file for pool_read parity test");
        }

        views_.clear();
        views_.push_back(FileView{backing.data(), backing.size(), tmp.string()});
        const size_t slot_sz = gu + u_same + dn;
        std::vector<uint8_t> pool_buf(2 * slot_sz, 0xA5);
        pool_base_ = pool_buf.data();
        pool_sizes_.assign(1, PoolSize{slot_sz, 0, 0, 2, 0, 0, 0});
        pool_uncached_ = false;

        Layer L_fused{};
        L_fused.exp_gate = backing.data() + off_fused;
        L_fused.exp_up = L_fused.exp_gate + gu;
        L_fused.exp_down = backing.data() + off_down;
        L_fused.gu_bytes = gu;
        L_fused.u_bytes = u_same;
        L_fused.d_bytes = dn;
        L_fused.gu_stride = gu + u_same;
        L_fused.u_stride = gu + u_same;
        require(L_fused.fused_gate_up(), "fused gate+up layer must report fused_gate_up() == true");

        Layer L_unfused{};
        L_unfused.exp_gate = backing.data() + off_gate;
        L_unfused.exp_up = backing.data() + off_up;
        L_unfused.exp_down = backing.data() + off_down;
        L_unfused.gu_bytes = gu;
        L_unfused.u_bytes = u_same;
        L_unfused.d_bytes = dn;
        L_unfused.gu_stride = gu;
        L_unfused.u_stride = u_same;
        require(!L_unfused.fused_gate_up(), "unfused gate+up layer must report fused_gate_up() == false");

        for (size_t e : {size_t(0), size_t(1), size_t(3)}) {
            std::fill(pool_buf.begin(), pool_buf.end(), 0xCC);
            PoolRead r_fused{e, 0, false};
            PoolRead r_unfused{e, 1, false};
            pool_read(L_fused, r_fused);
            pool_read(L_unfused, r_unfused);
            require(r_fused.ok && r_unfused.ok, "pool_read must succeed for both fused and unfused layouts");
            require(std::memcmp(pool_buf.data(), pool_buf.data() + slot_sz, slot_sz) == 0,
                    "fused pool_read must be bit-identical to unfused pool_read");
        }

        // Mixed-size unfused layout (u_bytes != gu_bytes, u_stride != gu_stride)
        Layer L_mixed{};
        L_mixed.exp_gate = backing.data() + off_gate;
        L_mixed.exp_up = backing.data() + off_up_mix;
        L_mixed.exp_down = backing.data() + off_down;
        L_mixed.gu_bytes = gu;
        L_mixed.u_bytes = u_mixed;
        L_mixed.d_bytes = dn;
        L_mixed.gu_stride = gu;
        L_mixed.u_stride = u_mixed;
        require(!L_mixed.fused_gate_up(), "mixed gate+up layer must report fused_gate_up() == false");
        {
            std::fill(pool_buf.begin(), pool_buf.end(), 0x5A);
            PoolRead r_mix{2, 0, false};
            pool_read(L_mixed, r_mix);
            require(r_mix.ok, "mixed pool_read must succeed");
            require(std::memcmp(pool_buf.data(), backing.data() + off_gate + 2 * gu, gu) == 0,
                    "mixed pool_read gate bytes mismatch");
            require(std::memcmp(pool_buf.data() + gu, backing.data() + off_up_mix + 2 * u_mixed, u_mixed) == 0,
                    "mixed pool_read up bytes mismatch");
            require(std::memcmp(pool_buf.data() + gu + u_mixed, backing.data() + off_down + 2 * dn, dn) == 0,
                    "mixed pool_read down bytes mismatch");
        }

        // Guard edge cases for fused_gate_up(): adjacent 1-expert unfused (gu_stride < gu2()), null, zero bytes
        Layer L_adj = L_unfused;
        L_adj.exp_up = L_adj.exp_gate + L_adj.gu_bytes;   // adjacent in memory, but gu_stride == gu_bytes < gu2()
        require(!L_adj.fused_gate_up(), "adjacent unfused layout with gu_stride < gu2() must not fuse");
        Layer L_null = L_fused;
        L_null.exp_gate = nullptr;
        require(!L_null.fused_gate_up(), "null exp_gate must not fuse");
        Layer L_zero = L_fused;
        L_zero.gu_bytes = 0;
        require(!L_zero.fused_gate_up(), "zero gu_bytes must not fuse");

        pool_base_ = nullptr;
        pool_sizes_.clear();
        views_.clear();
    }

    void test_async_rank_prefix_monotonicity_and_validation() {
        const auto pairs_bit_equal = [](const std::vector<SwapPair>& a, const std::vector<SwapPair>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].in_il != b[i].in_il || a[i].in_e != b[i].in_e || a[i].out_il != b[i].out_il ||
                    a[i].out_e != b[i].out_e)
                    return false;
                if (std::memcmp(&a[i].gain, &b[i].gain, sizeof(float)) != 0) return false;
            }
            return true;
        };
        const auto build_resident = [&]() {
            const size_t ne = (size_t) n_expert_;
            std::vector<uint8_t> res(layers_.size() * ne, 0);
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (layers_[il].trade < 0) continue;
                for (size_t e = 0; e < ne; ++e)
                    if (layers_[il].slot[e]) res[il * ne + e] = 1;
            }
            return res;
        };

        // Scenario A: deterministic multi-trade setup with Phase 1 (cand), Phase 2 (once), prior ties,
        // skipped trade=-1 layer, and boosted draft layer (blk.40) crossing thresholds.
        {
            stop_async_ranker();
            n_layer_ = 4;
            draft_ = true;
            n_expert_ = 32;
            n_moe_ = 5;
            n_trade_ = 3;
            n_swap_ = 8;
            warm_trades_ = 8;
            async_swap_ = true;
            freeze_experts_ = false;
            card_far_ = false;
            opt_.draft_cache_boost = 2.0f;
            opt_.draft_cache_boost_explicit = true;
            expert_cap_ = -1;
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;

            const size_t nl = 6;   // layers 0..3 trunk, layer 4 draft (blk.40), layer 5 skipped (trade=-1)
            const size_t ne = (size_t) n_expert_;
            layers_.assign(nl, Layer{});
            dummy_vram_.assign(nl * ne, 1);
            cached_ = 0;
            const int trades[nl] = {0, 0, 1, 1, 2, -1};
            for (size_t il = 0; il < nl; ++il) {
                layers_[il].moe = (il != 5);
                layers_[il].trade = trades[il];
                layers_[il].slot.assign(ne, nullptr);
                if (trades[il] >= 0) {
                    // First 10 experts resident per tradeable layer (cold victims), rest non-resident.
                    for (size_t e = 0; e < 10; ++e) {
                        layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                        ++cached_;
                    }
                }
            }
            recent_.assign(nl * ne, 0.f);
            prior_.assign(nl * ne, 0);
            coming_.assign(nl * ne, 0);
            use_.assign(nl * ne, 0);

            // Keep 2 victims per layer warm so only the coldest victims are picked, and add prior ties.
            for (size_t il = 0; il < 5; ++il) {
                recent_[il * ne + 0] = 0.0f;
                prior_[il * ne + 0] = 50;
                recent_[il * ne + 1] = 0.0f;
                prior_[il * ne + 1] = 10;   // colder prior tie-breaker
                recent_[il * ne + 2] = 0.1f;
                prior_[il * ne + 2] = 5;
                recent_[il * ne + 3] = 0.2f;
                prior_[il * ne + 3] = 5;
                for (size_t e = 4; e < 10; ++e) recent_[il * ne + e] = 10.0f;
            }
            // Phase 1 (cand, r >= kSwapMin=3.0 after decay) candidates (exactly 3 eligible pairs across trades 0, 1, 2):
            // Note written=2 with swap_half=64 -> keep = exp2(-2/64) ~= 0.97857.
            recent_[0 * ne + 10] = 8.0f;    // trade 0 cand #1
            prior_[0 * ne + 10] = 100;
            recent_[1 * ne + 11] = 8.0f;    // trade 0 tie on recent, higher prior -> picked before (0, 10)
            prior_[1 * ne + 11] = 200;
            recent_[4 * ne + 12] = 2.0f;    // layer 4 (draft, trade 2): 2.0 * 0.97857 * 2.0 = 3.914 >= kSwapMin!
            prior_[4 * ne + 12] = 30;
            // Phase 2 (once, 1.0 <= r < kSwapMin after decay) candidates across trades 0, 1, 2 (6 eligible):
            recent_[0 * ne + 15] = 2.4f;    // trade 0 once
            recent_[1 * ne + 16] = 2.2f;    // trade 0 once
            recent_[2 * ne + 17] = 2.6f;    // trade 1 once (highest once gain)
            recent_[3 * ne + 18] = 2.1f;    // trade 1 once
            recent_[4 * ne + 19] = 0.75f;   // layer 4 (draft, trade 2): 0.75 * 0.97857 * 2.0 = 1.468 in once!
            recent_[4 * ne + 20] = 0.65f;   // layer 4 (draft, trade 2): 0.65 * 0.97857 * 2.0 = 1.272 in once!

            start_async_ranker();
            const int written = 2;
            kick_async_rank(written);

            // Apply follow()'s exact decay before take_async_rank().
            const float keep = std::exp2(-(float) written / (float) swap_half());
            for (float& r : recent_) r *= keep;
            const std::vector<uint8_t> resident = build_resident();

            std::vector<SwapPair> full_ref;
            rank_swaps_fast(recent_, resident, coming_, 8, full_ref);
            require(full_ref.size() == 8, "Scenario A must produce all 8 pairs (3 Phase-1 + 5 Phase-2)");
            // Confirm Phase-1 draft boost picked (4, 12) in first 3 pairs and Phase-2 filled pairs 4..8.
            bool saw_draft_cand = false;
            bool saw_draft_once = false;
            for (size_t i = 0; i < full_ref.size(); ++i) {
                if (i < 3 && full_ref[i].in_il == 4 && full_ref[i].in_e == 12) saw_draft_cand = true;
                if (i >= 3 && full_ref[i].in_il == 4 && (full_ref[i].in_e == 19 || full_ref[i].in_e == 20))
                    saw_draft_once = true;
            }
            require(saw_draft_cand, "Scenario A must exercise boosted draft cand in Phase 1");
            require(saw_draft_once, "Scenario A must exercise boosted draft once in Phase 2");

            // Every prefix k in 1..8 must HIT and match rank_swaps_fast(..., k) bit-for-bit.
            int64_t expected_hits = 0;
            for (int k = 1; k <= 8; ++k) {
                std::vector<SwapPair> async_out, ref_out;
                const bool hit = take_async_rank(written, k, async_out);
                require(hit, "take_async_rank must hit for every prefix k in 1..req_n_free");
                ++expected_hits;
                require(async_rank_hits_ == expected_hits && async_rank_misses_ == 0,
                        "hit/miss counters mismatch during prefix checks");
                rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                require(pairs_bit_equal(async_out, ref_out),
                        "take_async_rank prefix slice must match rank_swaps_fast bit-for-bit");
            }

            // Miss cases: k = 0, k = 9 (> req_n_free), mismatched written, mutated recent_, coming_, resident.
            std::vector<SwapPair> miss_out;
            int64_t expected_misses = 0;
            require(!take_async_rank(written, 0, miss_out), "k=0 must miss");
            require(async_rank_misses_ == ++expected_misses, "k=0 must increment misses");
            require(!take_async_rank(written, 9, miss_out), "k=9 > req_n_free must miss");
            require(async_rank_misses_ == ++expected_misses, "k=9 must increment misses");
            require(!take_async_rank(written + 1, 4, miss_out), "mismatched written must miss");
            require(async_rank_misses_ == ++expected_misses, "mismatched written must increment misses");

            // Mutated blk.40 recent_ must miss.
            const float saved_r = recent_[4 * ne + 12];
            recent_[4 * ne + 12] += 1.0f;
            require(!take_async_rank(written, 4, miss_out), "mutated recent_ must miss");
            require(async_rank_misses_ == ++expected_misses, "mutated recent_ must increment misses");
            recent_[4 * ne + 12] = saved_r;

            // Unsettled in-flight coming_ must miss.
            coming_[0 * ne + 10] = 1;
            require(!take_async_rank(written, 4, miss_out), "non-zero coming_ must miss");
            require(async_rank_misses_ == ++expected_misses, "non-zero coming_ must increment misses");
            coming_[0 * ne + 10] = 0;

            // Residency mismatch must miss.
            uint8_t* saved_slot = layers_[0].slot[0];
            layers_[0].slot[0] = nullptr;
            require(!take_async_rank(written, 4, miss_out), "residency change must miss");
            require(async_rank_misses_ == ++expected_misses, "residency change must increment misses");
            layers_[0].slot[0] = saved_slot;
            require(async_rank_hits_ == expected_hits, "misses must not increment hits");
        }

        // Scenario B: Randomized prefix-monotonicity fuzz across 50 seeds with req_n_free = 24 (> kOnceCap = 16).
        {
            stop_async_ranker();
            n_layer_ = 3;
            draft_ = true;
            n_expert_ = 64;
            n_moe_ = 4;
            n_swap_ = 24;
            warm_trades_ = 24;
            async_swap_ = true;
            freeze_experts_ = false;
            card_far_ = false;
            async_rank_hits_ = 0;
            async_rank_misses_ = 0;

            uint64_t rng = 0x517cc1b727220a95ULL;
            const auto next_u32 = [&]() -> uint32_t {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                return (uint32_t) ((rng * 2685821657736338717ULL) >> 32);
            };

            const size_t nl = 4;
            const size_t ne = (size_t) n_expert_;
            layers_.assign(nl, Layer{});
            dummy_vram_.assign(nl * ne, 1);
            recent_.assign(nl * ne, 0.f);
            prior_.assign(nl * ne, 0);
            coming_.assign(nl * ne, 0);
            use_.assign(nl * ne, 0);
            start_async_ranker();

            const int writtens[4] = {1, 2, 4, 8};
            for (int seed = 0; seed < 50; ++seed) {
                n_trade_ = 1 + (seed % 3);
                opt_.draft_cache_boost = (seed & 1) ? 2.0f : 1.0f;
                opt_.draft_cache_boost_explicit = true;
                cached_ = 0;
                for (size_t il = 0; il < nl; ++il) {
                    layers_[il].moe = true;
                    layers_[il].trade = (int) (il % (size_t) n_trade_);
                    layers_[il].slot.assign(ne, nullptr);
                    for (size_t e = 0; e < ne; ++e) {
                        const bool is_res = (next_u32() % 100) < 45;
                        if (is_res) {
                            layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                            ++cached_;
                        }
                        const uint32_t bucket = next_u32() % 10;
                        float rv = 0.0f;
                        if (bucket < 3) rv = 0.0f;
                        else if (bucket < 5) rv = 0.25f * (float) (next_u32() % 4);
                        else if (bucket < 8) rv = 1.0f + 0.5f * (float) (next_u32() % 5);
                        else rv = 3.5f + 1.0f * (float) (next_u32() % 10);
                        recent_[il * ne + e] = rv;
                        prior_[il * ne + e] = (int64_t) (next_u32() % 8);   // frequent ties
                        coming_[il * ne + e] = 0;
                    }
                }
                const int w = writtens[seed % 4];
                kick_async_rank(w);
                const float keep = std::exp2(-(float) w / (float) swap_half());
                for (float& r : recent_) r *= keep;
                const std::vector<uint8_t> resident = build_resident();

                for (int k = 1; k <= 24; ++k) {
                    std::vector<SwapPair> async_out, ref_out;
                    require(take_async_rank(w, k, async_out), "fuzz take_async_rank must hit for k in 1..24");
                    rank_swaps_fast(recent_, resident, coming_, k, ref_out);
                    require(pairs_bit_equal(async_out, ref_out),
                            "fuzz take_async_rank prefix must match rank_swaps_fast bit-for-bit across kOnceCap=16");
                }
            }
            require(async_rank_hits_ == 50 * 24 && async_rank_misses_ == 0,
                    "fuzz must achieve 1200 hits and 0 misses");
            stop_async_ranker();
            n_swap_ = 0;
        }
    }

    void test_async_rank_step_draft_follow_lifecycle() {
        const auto pairs_bit_equal = [](const std::vector<SwapPair>& a, const std::vector<SwapPair>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].in_il != b[i].in_il || a[i].in_e != b[i].in_e || a[i].out_il != b[i].out_il ||
                    a[i].out_e != b[i].out_e)
                    return false;
                if (std::memcmp(&a[i].gain, &b[i].gain, sizeof(float)) != 0) return false;
            }
            return true;
        };
        const auto build_resident = [&]() {
            const size_t ne = (size_t) n_expert_;
            std::vector<uint8_t> res(layers_.size() * ne, 0);
            for (size_t il = 0; il < layers_.size(); ++il) {
                if (layers_[il].trade < 0) continue;
                for (size_t e = 0; e < ne; ++e)
                    if (layers_[il].slot[e]) res[il * ne + e] = 1;
            }
            return res;
        };

        stop_async_ranker();
        n_layer_ = 3;
        n_expert_ = 32;
        n_moe_ = 4;
        n_trade_ = 2;
        n_swap_ = 8;
        warm_trades_ = 8;
        async_swap_ = true;
        freeze_experts_ = false;
        card_far_ = false;
        opt_.swap_adaptive = true;
        opt_.window = 4;
        opt_.draft_cache_boost = 2.0f;
        opt_.draft_cache_boost_explicit = true;
        async_rank_hits_ = 0;
        async_rank_misses_ = 0;
        async_rank_last_written_ = 0;

        const size_t nl = 4;   // layers 0..2 trunk, layer 3 = blk.40 MoE draft
        const size_t ne = (size_t) n_expert_;
        layers_.assign(nl, Layer{});
        dummy_vram_.assign(nl * ne, 1);
        cached_ = 0;
        for (size_t il = 0; il < nl; ++il) {
            layers_[il].moe = true;
            layers_[il].trade = (il == 3) ? 1 : 0;
            layers_[il].slot.assign(ne, nullptr);
            for (size_t e = 0; e < 12; ++e) {
                layers_[il].slot[e] = &dummy_vram_[il * ne + e];
                ++cached_;
            }
        }
        recent_.assign(nl * ne, 0.f);
        prior_.assign(nl * ne, 0);
        coming_.assign(nl * ne, 0);
        use_.assign(nl * ne, 0);

        // Verify draft_has_moe() transitions cleanly.
        draft_ = false;
        require(!draft_has_moe(), "draft_has_moe() must be false when draft_ == false");
        draft_ = true;
        layers_[3].moe = false;
        require(!draft_has_moe(), "draft_has_moe() must be false when draft layer has !moe");
        layers_[3].moe = true;
        require(draft_has_moe(), "draft_has_moe() must be true for MoE draft layer");

        start_async_ranker();

        // Simulate 14 decode turns:
        //   Turns 0..7:   serve --batch-mtp (draft_many mutates blk.40 + kicks -> step_impl follow(2) with
        //                 swap_adaptive clamping n_free in {1, 2, 4, 6, 8} -> trunk mutates recent_ + kicks)
        //   Turn 8:       skipped-draft transition (!should_draft_step, R = 2 -> R = 1): expected single
        //                 transition miss (req_written 2 != 1), then step_impl sets last_written = 1 and kicks 1
        //   Turn 9:       steady undrafted serve turn (R = 1, no draft_many) -> HIT off turn 8's step_impl kick
        //   Turn 10:      re-enter drafted serve (R = 1 -> R = 2): draft_many max(1, 2) = 2 -> immediate HIT
        //   Turns 11..12: CLI/solo MTP multi-step draft(i=0,1,2) mutating blk.40 + kicking min(i+2, window)=4 ->
        //                 window(t=4) follow(4) with swap_adaptive n_free -> HIT
        //   Turn 13:      DMTP block_guess_ path via real Engine::draft(0, 0, &prob) -> guess_block() mutates blk.40
        //                 and sets block_n_=3 -> Engine::draft() kicks 1+block_n_=4 -> window(t=4) follow(4) -> HIT
        const int adaptive_caps[14] = {1, 2, 4, 6, 8, 2, 1, 4, 2, 2, 4, 2, 8, 2};
        for (int turn = 0; turn < 14; ++turn) {
            int written = 2;
            bool expect_hit = true;
            if (turn <= 7 || turn == 10) {
                // draft_many(): mutates blk.40 recent_ and kicks predicted written = max(last_written, n + rows).
                recent_[(size_t) n_layer_ * ne + (size_t) (12 + (turn % 16))] += 2.0f;
                recent_[(size_t) n_layer_ * ne + (size_t) (13 + (turn % 15))] += 1.0f;
                const int pred = std::max(async_rank_last_written_, 1 + 1);
                require(pred == 2, "draft_many predicted written must be 2 for 1 seq + 1 draft");
                kick_async_rank(pred);
            } else if (turn == 8) {
                // Skipped-draft transition: R drops 2 -> 1 with no draft_many(); 1 transition miss is expected.
                written = 1;
                expect_hit = false;
            } else if (turn == 9) {
                // Steady undrafted turn: recent_ untouched since turn 8's step_impl kick(1) -> must HIT!
                written = 1;
            } else if (turn <= 12) {
                // CLI/solo multi-step draft(token, i) for i = 0, 1, 2 -> window(t = 4).
                written = 4;
                for (int i = 0; i < 3; ++i) {
                    recent_[(size_t) n_layer_ * ne + (size_t) (14 + ((turn + i) % 14))] += 1.0f;
                    const int pred = std::max(1, std::min(i + 2, std::max(1, opt_.window)));
                    kick_async_rank(pred);
                }
            } else {
                // DMTP block_guess_ early-return path inside real Engine::draft(token, 0, &prob).
                written = 4;
                strata::poly::Likeliest mock_block[4] = {};
                n_vocab_ = 16;
                pos_ = 0;
                opt_.max_context = 64;
                h_block_ = mock_block;
                block_guess_ = true;
                mock_guess_block_on_ = true;
                mock_guess_block_calls_ = 0;
                float p0 = 0.f, p1 = 0.f;
                const int32_t t0 = draft(0, 0, &p0);
                const int32_t t1 = draft(0, 1, &p1);
                require(mock_guess_block_calls_ == 1, "Engine::draft() must invoke guess_block() only on i == 0");
                require(t0 == 7 && p0 == 0.9f && t1 == 8 && p1 == 0.8f,
                        "Engine::draft() block_guess_ must return h_block_[i]");
                mock_guess_block_on_ = false;
                block_guess_ = false;
                h_block_ = nullptr;
            }

            // follow(written): decays recent_ and takes async rank with adaptive n_free <= req_n_free (8).
            const float keep = std::exp2(-(float) written / (float) swap_half());
            for (float& r : recent_) r *= keep;
            const int n_free = adaptive_caps[turn];
            std::vector<SwapPair> async_out, ref_out;
            const bool hit = take_async_rank(written, n_free, async_out);
            require(hit == expect_hit,
                    expect_hit ? "step/window follow() must HIT async ranker after draft/step kick"
                               : "R=2->R=1 skipped-draft transition must miss once and fall back cleanly");
            const std::vector<uint8_t> resident = build_resident();
            rank_swaps_fast(recent_, resident, coming_, n_free, ref_out);
            const std::vector<SwapPair>& chosen = hit ? async_out : ref_out;
            if (hit) {
                require(pairs_bit_equal(async_out, ref_out),
                        "lifecycle take_async_rank output must match rank_swaps_fast bit-for-bit");
            }

            // Apply dispatched swaps and mark them settled before next step.
            for (const SwapPair& sp : chosen) {
                uint8_t*& out_slot = layers_[(size_t) sp.out_il].slot[(size_t) sp.out_e];
                require(out_slot != nullptr, "evicted victim slot must be resident");
                layers_[(size_t) sp.in_il].slot[(size_t) sp.in_e] = out_slot;
                out_slot = nullptr;
            }

            // Trunk forward pass mutates layers 0..2 recent_, then step_impl()/window() kicks with written.
            for (int il = 0; il < n_layer_; ++il) {
                recent_[(size_t) il * ne + (size_t) (12 + ((turn + il) % 16))] += 3.5f;
                recent_[(size_t) il * ne + (size_t) (16 + ((turn * 3 + il) % 12))] += 1.5f;
            }
            async_rank_last_written_ = written;
            kick_async_rank(written);
        }

        require(async_swap_rank_hits() == 13, "lifecycle test must record 13 async ranker hits");
        require(async_swap_rank_misses() == 1,
                "lifecycle test must record exactly 1 miss (R=2->R=1 skipped-draft transition)");
        require(async_rank_last_written_ == 4, "async_rank_last_written_ should track last decode written");
        end_read();
        require(async_rank_last_written_ == 0, "end_read() must reset async_rank_last_written_ to 0");
        stop_async_ranker();
        n_swap_ = 0;
    }

    void guess_block(int32_t) override {
        if (!mock_guess_block_on_) return;
        ++mock_guess_block_calls_;
        recent_[(size_t) n_layer_ * (size_t) n_expert_ + 20] += 3.0f;
        block_n_ = 3;
        h_block_[0] = {7, 0.9f};
        h_block_[1] = {8, 0.8f};
        h_block_[2] = {9, 0.7f};
    }

    bool mock_guess_block_on_ = false;
    int mock_guess_block_calls_ = 0;
    float test_eff_skip(bool pb) const { return effective_prefill_skip_weight(pb); }
    int64_t test_prune(int n, int32_t* ids, float* w, float thresh = -1.f) const {
        return prune_prefill_tail_cold(layers_[0], 0, n, ids, w, thresh);
    }
    void test_route_pbias(const float* scores, float bias, int* ids, float* w) const {
        std::vector<float> tmp(2 * (size_t) n_expert_, 0.f);
        std::vector<float> bbuf((size_t) n_expert_, 0.f);
        route_prefill_cached(layers_[0], 0, scores, 0, bias, ids, w, tmp.data(), bbuf.data());
    }

#if defined(STRATA_GPU_METAL)
    static bool test_parse_stage_sort(const char* raw) { return parse_metal_stage_sort_env(raw); }
    static int test_parse_stagers(const char* raw) { return parse_metal_stagers_env(raw); }

    void test_stage_copy_parity() {
        Layer& L = layers_[0];
        const int ne = 16;
        n_expert_ = ne;
        L.slot.assign((size_t) ne, nullptr);
        L.gu_bytes = 64;
        L.u_bytes = 64;
        L.d_bytes = 96;
        L.gu_stride = 64;
        L.u_stride = 64;
        L.gu_step = 128;
        std::vector<uint8_t> g((size_t) ne * L.gu_bytes);
        std::vector<uint8_t> u((size_t) ne * L.u_bytes);
        std::vector<uint8_t> d((size_t) ne * L.d_bytes);
        for (size_t i = 0; i < g.size(); ++i) g[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
        for (size_t i = 0; i < u.size(); ++i) u[i] = (uint8_t) ((i * 11 + 5) & 0xFF);
        for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t) ((i * 13 + 9) & 0xFF);
        L.exp_gate = g.data();
        L.exp_up = u.data();
        L.exp_down = d.data();
        opt_.ram_experts_mib = -1;
        bounded_pinned_ = false;
        pool_.reset();

        const int32_t experts[] = {11, 2, 15, 0, 7, 4, 9, 1};
        const int m = 8;
        const size_t down_at = (size_t(m) * L.gu_step + 255) & ~size_t(255);
        const size_t total = down_at + (size_t) m * L.d_bytes + 4096;
        std::vector<uint8_t> dst_unsorted(total, 0xCC);
        std::vector<uint8_t> dst_sorted(total, 0xDD);
        std::vector<StageCopyItem> scratch;
        Workers w1(1), w4(4);

        metal_stage_sort_ = false;
        metal_stage_copy(L, 0, experts, m, dst_unsorted.data(), w1, scratch);

        metal_stage_sort_ = true;
        metal_stage_copy(L, 0, experts, m, dst_sorted.data(), w4, scratch);

        require(std::memcmp(dst_unsorted.data(), dst_sorted.data(), down_at + (size_t) m * L.d_bytes) == 0,
                "STRATA_METAL_STAGE_SORT=1 must produce bit-identical staged buffer");
        // Verify sorted scratch order is ascending by expert_id.
        for (size_t i = 1; i < scratch.size(); ++i)
            require(scratch[i - 1].expert <= scratch[i].expert, "stage_order not sorted ascending");
    }

    void test_stage_copy_fused_and_coalesced() {
        using strata::poly::kTail;
        using strata::poly::pad;

        struct TempFile {
            std::string path;
            explicit TempFile(const std::vector<uint8_t>& data) {
                char tmpl[] = "/tmp/strata_stage_test_XXXXXX";
                const int fd = ::mkstemp(tmpl);
                require(fd >= 0, "mkstemp failed for stage copy test");
                path = tmpl;
                size_t done = 0;
                while (done < data.size()) {
                    const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
                    require(w > 0, "write failed for stage copy test");
                    done += (size_t) w;
                }
                ::close(fd);
            }
            ~TempFile() {
                if (!path.empty()) ::unlink(path.c_str());
            }
        };

        auto fill_pattern = [](uint8_t* dst, size_t n, uint8_t tag, uint8_t seed) {
            for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t) ((tag * 37u + seed * 17u + (i * 13u) + (i >> 8)) & 0xFFu);
        };

        Workers w1(1), w4(4);
        std::vector<StageCopyItem> scratch;

        // 1. Fused contiguous gate_up layout (half-16KiB gu_bytes=24KiB -> gu2=48KiB aligned, d_bytes=16KiB):
        //    Test BOTH real uncached file-backed coalesced reads (distinct from mmap sentinel) AND fallback path.
        {
            Layer& L = layers_[0];
            const int ne = 12;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 24576;   // 1.5 * 16 KiB (unaligned alone; gu2 = 48 KiB = 3 * 16 KiB)
            L.u_bytes = 24576;
            L.d_bytes = 16384;
            L.gu_stride = L.gu2();
            L.u_stride = L.gu2();
            L.gu_step = L.gu2();
            const size_t gu_region = (size_t) ne * L.gu_stride;
            const size_t down_off = gu_region;
            const size_t file_size = down_off + (size_t) ne * L.d_bytes;

            std::vector<uint8_t> file_bytes(file_size, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x11, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x22, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x33, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            // Distinct sentinel in mapped backing proves uncached read_file() actually read from the temp file.
            std::vector<uint8_t> mapped_sentinel(file_size, 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            opt_.ram_experts_mib = -1;
            bounded_pinned_ = false;
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            // Contiguous runs {0,1,2,3} and {6,7,8,9} + single {11}
            const int32_t experts[] = {0, 1, 2, 3, 6, 7, 8, 9, 11};
            const int m = (int) (sizeof(experts) / sizeof(experts[0]));
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t used_bytes = down_at + (size_t) m * L.d_bytes;
            const size_t total = used_bytes + kTail;

            // Allocate 16 KiB-aligned staging buffers to exercise zero-bounce direct read_uncached().
            std::vector<uint8_t> raw_unsorted(total + 16384, 0xCC);
            std::vector<uint8_t> raw_sorted(total + 16384, 0xDD);
            auto align16k = [](uint8_t* p) -> uint8_t* {
                const uintptr_t u = (uintptr_t) p;
                return reinterpret_cast<uint8_t*>((u + 16383u) & ~uintptr_t(16383u));
            };
            uint8_t* dst_unsorted = align16k(raw_unsorted.data());
            uint8_t* dst_sorted = align16k(raw_sorted.data());

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_unsorted, w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_sorted, w4, scratch);

            require(std::memcmp(dst_unsorted, dst_sorted, used_bytes) == 0,
                    "fused contiguous unsorted vs sorted/coalesced must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_sorted + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "fused contiguous gate_up must match uncached file bytes (not mmap sentinel)");
                require(std::memcmp(dst_sorted + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "fused contiguous down must match uncached file bytes");
            }
            for (size_t k = 0; k < kTail; ++k) {
                require(dst_unsorted[used_bytes + k] == 0 && dst_sorted[used_bytes + k] == 0,
                        "fused contiguous kTail must be zeroed");
            }

            // Fallback path when read_file() returns false (empty views_): must still match bit-for-bit.
            views_.clear();
            L.exp_gate = file_bytes.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = file_bytes.data() + down_off;
            std::vector<uint8_t> dst_fb_unsorted(total, 0xAA);
            std::vector<uint8_t> dst_fb_sorted(total, 0xBB);
            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_fb_unsorted.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_fb_sorted.data(), w4, scratch);
            require(std::memcmp(dst_fb_unsorted.data(), dst_sorted, used_bytes) == 0 &&
                        std::memcmp(dst_fb_sorted.data(), dst_sorted, used_bytes) == 0,
                    "fused coalesced read_file()==false fallback must be bit-identical");
        }

        // 2a. Fused layout with destination inter-expert padding (gu_step > gu2()):
        //     single-expert fused read works and does NOT erroneously coalesce across padding.
        {
            Layer& L = layers_[0];
            const int ne = 8;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 128;   // == gu2()
            L.u_stride = 128;
            L.gu_step = 192;     // > gu2() (64 bytes of inter-expert padding in dst)
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x41, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x42, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x43, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            std::vector<uint8_t> mapped_sentinel(file_bytes.size(), 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            const int32_t experts[] = {0, 1, 2, 3};
            const int m = 4;
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
            std::vector<uint8_t> dst_u(total, 0xA5);
            std::vector<uint8_t> dst_s(total, 0xA5);

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_u.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_s.data(), w4, scratch);

            require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0,
                    "gu_step > gu2() unsorted vs sorted must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "gu_step > gu2() gate_up bytes mismatch");
                for (size_t p = L.gu2(); p < L.gu_step; ++p)
                    require(dst_s[(size_t) j * L.gu_step + p] == 0xA5,
                            "gu_step > gu2() must not overwrite destination inter-expert padding");
                require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "gu_step > gu2() down bytes mismatch");
            }
            views_.clear();
        }

        // 2b. Fused layout with source inter-expert stride padding (gu_stride > gu2()):
        //     single-expert fused read works and does NOT erroneously coalesce across source padding.
        {
            Layer& L = layers_[0];
            const int ne = 8;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 192;   // > gu2() (64 bytes of inter-expert padding in source)
            L.u_stride = 192;
            L.gu_step = 128;     // == gu2()
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0x77);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x51, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x52, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x53, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            std::vector<uint8_t> mapped_sentinel(file_bytes.size(), 0xEE);
            L.exp_gate = mapped_sentinel.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mapped_sentinel.data() + down_off;
            views_ = {{mapped_sentinel.data(), mapped_sentinel.size(), tf.path}};
            pool_.reset();
            kept_.clear();
            stage_uncached_ = true;

            const int32_t experts[] = {0, 1, 2, 3};
            const int m = 4;
            const size_t down_at = pad((size_t) m * L.gu_step);
            const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
            std::vector<uint8_t> dst_u(total, 0xC1);
            std::vector<uint8_t> dst_s(total, 0xC2);

            metal_stage_sort_ = false;
            metal_stage_copy(L, 0, experts, m, dst_u.data(), w1, scratch);
            metal_stage_sort_ = true;
            metal_stage_copy(L, 0, experts, m, dst_s.data(), w4, scratch);

            require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0,
                    "gu_stride > gu2() unsorted vs sorted must be bit-identical");
            for (int j = 0; j < m; ++j) {
                const size_t e = (size_t) experts[j];
                require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step,
                                    file_bytes.data() + e * L.gu_stride, L.gu2()) == 0,
                        "gu_stride > gu2() must read each expert without coalescing across stride padding");
                require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes,
                                    file_bytes.data() + down_off + e * L.d_bytes, L.d_bytes) == 0,
                        "gu_stride > gu2() down bytes mismatch");
            }
            views_.clear();
        }

        // 3. Contiguous runs mixed with non-contiguous gaps, pooled experts, kept experts, and non-monotonic inputs.
        {
            Layer& L = layers_[0];
            const int ne = 16;
            n_expert_ = ne;
            L.slot.assign((size_t) ne, nullptr);
            L.gu_bytes = 64;
            L.u_bytes = 64;
            L.d_bytes = 96;
            L.gu_stride = 128;
            L.u_stride = 128;
            L.gu_step = 128;
            const size_t down_off = (size_t) ne * L.gu_stride;
            std::vector<uint8_t> file_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            std::vector<uint8_t> mmap_bytes(down_off + (size_t) ne * L.d_bytes, 0);
            for (int e = 0; e < ne; ++e) {
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x61, (uint8_t) e);
                fill_pattern(file_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x62, (uint8_t) e);
                fill_pattern(file_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x63, (uint8_t) e);

                fill_pattern(mmap_bytes.data() + (size_t) e * L.gu_stride, L.gu_bytes, 0x71, (uint8_t) e);
                fill_pattern(mmap_bytes.data() + (size_t) e * L.gu_stride + L.gu_bytes, L.u_bytes, 0x72, (uint8_t) e);
                fill_pattern(mmap_bytes.data() + down_off + (size_t) e * L.d_bytes, L.d_bytes, 0x73, (uint8_t) e);
            }
            TempFile tf(file_bytes);
            L.exp_gate = mmap_bytes.data();
            L.exp_up = L.exp_gate + L.gu_bytes;
            L.exp_down = mmap_bytes.data() + down_off;
            views_ = {{mmap_bytes.data(), mmap_bytes.size(), tf.path}};
            stage_uncached_ = true;

            // Mark expert 10 as kept_ (uses mmap_bytes and breaks uncached coalescing).
            kept_.assign((size_t) ne, 0);
            kept_[10] = 1;

            // Populate pool_ with experts 3 (slot 0) and 8 (slot 1) using distinct bytes in [gate, up, down] layout.
            const size_t slot_bytes = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            pool_ = std::make_unique<uint8_t[]>(2 * slot_bytes);
            pool_base_ = pool_.get();
            pool_sizes_ = {{slot_bytes, 0, 0, 2, 0, 0, 0}};
            pool_size_of_.assign(layers_.size(), 0);
            pool_of_.assign((size_t) ne, -1);
            pool_of_[3] = 0;
            pool_of_[8] = 1;
            pool_state_ = std::make_unique<std::atomic<uint8_t>[]>(2);
            pool_state_[0].store(0, std::memory_order_relaxed);
            pool_state_[1].store(0, std::memory_order_relaxed);
            fill_pattern(pool_at(0), L.gu_bytes, 0x81, 3);
            fill_pattern(pool_at(0) + L.gu_bytes, L.u_bytes, 0x82, 3);
            fill_pattern(pool_at(0) + L.gu2(), L.d_bytes, 0x83, 3);
            fill_pattern(pool_at(1), L.gu_bytes, 0x81, 8);
            fill_pattern(pool_at(1) + L.gu_bytes, L.u_bytes, 0x82, 8);
            fill_pattern(pool_at(1) + L.gu2(), L.d_bytes, 0x83, 8);

            auto verify_list = [&](const std::vector<int32_t>& ex_list, const char* label) {
                const int m = (int) ex_list.size();
                const size_t down_at = pad((size_t) m * L.gu_step);
                const size_t total = down_at + (size_t) m * L.d_bytes + kTail;
                std::vector<uint8_t> dst_u(total, 0xCC);
                std::vector<uint8_t> dst_s(total, 0xDD);

                metal_stage_sort_ = false;
                metal_stage_copy(L, 0, ex_list.data(), m, dst_u.data(), w1, scratch);
                metal_stage_sort_ = true;
                metal_stage_copy(L, 0, ex_list.data(), m, dst_s.data(), w4, scratch);

                require(std::memcmp(dst_u.data(), dst_s.data(), down_at + (size_t) m * L.d_bytes) == 0, label);
                for (int j = 0; j < m; ++j) {
                    const int e = ex_list[(size_t) j];
                    const uint8_t* exp_gu = nullptr;
                    const uint8_t* exp_dn = nullptr;
                    if (const uint8_t* p = pool_has(0, e)) {
                        exp_gu = p;
                        exp_dn = p + L.gu2();
                    } else if (kept_[(size_t) e]) {
                        exp_gu = mmap_bytes.data() + (size_t) e * L.gu_stride;
                        exp_dn = mmap_bytes.data() + down_off + (size_t) e * L.d_bytes;
                    } else {
                        exp_gu = file_bytes.data() + (size_t) e * L.gu_stride;
                        exp_dn = file_bytes.data() + down_off + (size_t) e * L.d_bytes;
                    }
                    require(std::memcmp(dst_s.data() + (size_t) j * L.gu_step, exp_gu, L.gu2()) == 0,
                            "mixed runs gate_up byte mismatch");
                    require(std::memcmp(dst_s.data() + down_at + (size_t) j * L.d_bytes, exp_dn, L.d_bytes) == 0,
                            "mixed runs down byte mismatch");
                }
            };

            // Ascending list with coalesced runs {1,2}, {11,12}, pooled {3,8}, kept {10}, and gaps.
            verify_list({1, 2, 3, 4, 7, 8, 9, 10, 11, 12},
                        "mixed contiguous/gaps/pooled/kept unsorted vs sorted must be bit-identical");
            // Non-monotonic order where sorted experts are adjacent but destination indices j are not.
            verify_list({12, 11, 4, 2, 3, 1, 8, 10},
                        "non-monotonic mixed experts unsorted vs sorted must be bit-identical");

            views_.clear();
            pool_.reset();
            pool_base_ = nullptr;
            pool_sizes_.clear();
            pool_of_.clear();
            pool_state_.reset();
            kept_.clear();
            stage_uncached_ = false;
        }

        // 4. plan_ahead() with non-monotonic prior_ weights:
        //    Half 0 holds exact top-half hottest experts sorted ascending by ID;
        //    Half 1 holds exact next hottest experts sorted ascending by ID;
        //    non-ring mode holds exact top-cap hottest experts sorted ascending by ID.
        {
            PrefillTestEngine pa;
            const int ne = 16;
            const size_t gu = 1024, d = 2048;   // step = 2048, down = 2048
            const size_t one_half_4 = pad(pad(4 * (2 * gu)) + 4 * d + kTail);
            const size_t stage_bytes = 2 * one_half_4;
            pa.init_ring_test(gu, d, stage_bytes, /*metal_ring=*/true);
            pa.n_expert_ = ne;
            Layer& L = pa.layers_[0];
            L.slot.assign((size_t) ne, nullptr);
            pa.dummy_vram_.assign(2, 1);
            L.slot[0] = &pa.dummy_vram_[0];   // VRAM-cached
            L.slot[5] = &pa.dummy_vram_[1];   // VRAM-cached
            pa.create_ring_events(/*with_up=*/false);
            int half = 0;
            require(pa.ring_plan_for(L, &half) && half == 4, "plan_ahead test expects half == 4");

            // Non-monotonic weights across the 14 uncached experts:
            // Top 4 (Half 0): 14(1000), 2(900), 11(800), 6(700) -> sorted ascending: {2, 6, 11, 14}
            // Next 4 (Half 1): 15(600), 3(500), 12(400), 1(300) -> sorted ascending: {1, 3, 12, 15}
            // Cooler 6: 4(60), 13(50), 7(40), 10(30), 8(20), 9(10)
            pa.prior_.assign((size_t) ne, 0);
            pa.prior_[0] = 9999;   // cached -> excluded
            pa.prior_[5] = 8888;   // cached -> excluded
            pa.prior_[14] = 1000;
            pa.prior_[2] = 900;
            pa.prior_[11] = 800;
            pa.prior_[6] = 700;
            pa.prior_[15] = 600;
            pa.prior_[3] = 500;
            pa.prior_[12] = 400;
            pa.prior_[1] = 300;
            pa.prior_[4] = 60;
            pa.prior_[13] = 50;
            pa.prior_[7] = 40;
            pa.prior_[10] = 30;
            pa.prior_[8] = 20;
            pa.prior_[9] = 10;

            pa.plan_ahead(L, 0);
            const std::vector<int32_t> expected_ring = {2, 6, 11, 14, 1, 3, 12, 15};
            require(L.ahead == expected_ring,
                    "plan_ahead ring mode must place top-half in Half 0 and next-half in Half 1, each sorted ascending");

            // Partial Half 1 (only 6 uncached experts remaining): Half 0 has top 4 ascending, Half 1 has remaining 2 ascending.
            pa.dummy_vram_.assign(10, 1);
            L.slot[0] = &pa.dummy_vram_[0];
            L.slot[5] = &pa.dummy_vram_[1];
            for (int e : {4, 7, 8, 9, 10, 13, 1, 12}) L.slot[(size_t) e] = &pa.dummy_vram_[2];
            pa.plan_ahead(L, 0);
            const std::vector<int32_t> expected_partial = {2, 6, 11, 14, 3, 15};
            require(L.ahead == expected_partial,
                    "plan_ahead partial Half 1 must keep Half 0 and partial Half 1 each sorted ascending");

            // Non-ring mode (single staging buffer): entire top-cap sorted ascending by expert ID.
            L.slot.assign((size_t) ne, nullptr);
            L.slot[0] = &pa.dummy_vram_[0];
            L.slot[5] = &pa.dummy_vram_[1];
            pa.set_metal_stage_ring(false);
            pa.set_opt_stage_ring(false);
            pa.set_stage_bytes(6 * (L.gu_step + L.d_bytes));   // cap = 6
            pa.plan_ahead(L, 0);
            // Top 6 hottest: 14, 2, 11, 6, 15, 3 -> sorted ascending: {2, 3, 6, 11, 14, 15}
            const std::vector<int32_t> expected_non_ring = {2, 3, 6, 11, 14, 15};
            require(L.ahead == expected_non_ring,
                    "plan_ahead non-ring mode must sort all top-cap experts ascending by ID");
        }

        std::printf("  [PASS] test_stage_copy_fused_and_coalesced\n");
    }

#if defined(STRATA_HAS_METAL_SME)
    using Engine::SmePrefillEnv;
    static SmePrefillEnv test_parse_sme(const char* en, bool has_sme, const char* sh,
                                        const char* mr, const char* f32, const char* lng) {
        return parse_sme_prefill_env(en, has_sme, sh, mr, f32, lng);
    }
    bool test_sme_eligible(const SmePrefillEnv& cfg, int n, bool pb, bool ahead) const {
        return sme_prefill_eligible_for(cfg, n, pb, ahead, 8, 8, 8);   // Q8_0
    }
    int test_select_sme_cold_only() {
        Layer& L = layers_[0];
        n_expert_ = 32;
        L.slot.assign(32, nullptr);
        dummy_vram_.assign(4, 1);
        // Experts 0..3 are VRAM-hot; 4..7 are in L.ahead; 8..31 are disk-only cold.
        for (int e = 0; e < 4; ++e) L.slot[(size_t) e] = &dummy_vram_[(size_t) e];
        L.ahead = {4, 5, 6, 7};
        dummy_exp_.assign(64, 1);
        L.exp_gate = dummy_exp_.data();
        L.exp_up = dummy_exp_.data();
        L.exp_down = dummy_exp_.data();
        count_.assign(32, 10);
        SmePrefillEnv env = parse_sme_prefill_env(nullptr, true, "0.8", "4", nullptr, "1");
        const int rows = select_sme_prefill_experts(L, 0, env, 320, 4);
        for (int e = 0; e < 8; ++e)
            require(on_sme_[(size_t) e] == 0, "cold-only SME_LONG must never select VRAM-hot or L.ahead experts");
        // Disk-only cap: <= 16 experts and <= target_rows / 2 rows
        require((int) sme_experts_.size() <= 16, "cold-only SME_LONG must cap disk-only experts at 16");
        return rows;
    }
#endif
#endif

    static constexpr int kRingExperts = 32;

    void init_gpu_stream() {
        if (!st_) {
            cudaStream_t s = nullptr;
            if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            st_ = s;
        }
    }

    Layer& layer_mut(int il) { return layers_[(size_t) il]; }

    void init_ring_test(size_t gu_bytes, size_t d_bytes, size_t stage_bytes, bool metal_ring) {
        if (!workers_) workers_ = std::make_unique<Workers>(2);
        n_expert_ = kRingExperts;
        cached_ = 0;
        for (Layer& L : layers_) {
            L.moe = true;
            L.slot.assign((size_t) kRingExperts, nullptr);
            L.gu_bytes = gu_bytes;
            L.u_bytes = gu_bytes;
            L.gu_stride = gu_bytes;
            L.u_stride = gu_bytes;
            L.gu_step = 2 * gu_bytes;
            L.d_bytes = d_bytes;
        }
        metal_stage_ring_ = metal_ring;
        stage_bytes_ = stage_bytes;
        ring_for_ = 0;
        ring_half_ = 0;
        ring_stride_ = 0;
        ring_seq_ = 0;
        ring_il_ = -1;
    }

    void set_stage_bytes(size_t b) { stage_bytes_ = b; }
    void set_metal_stage_ring(bool on) { metal_stage_ring_ = on; }
    void set_opt_stage_ring(bool on) { opt_.stage_ring = on; }
    void create_ring_events(bool with_up) {
        for (void** e : {&ev_free_, &ev_slot_free_[0], &ev_slot_free_[1], &ev_slot_ready_[0], &ev_slot_ready_[1]}) {
            if (!*e) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
                    throw std::runtime_error("cudaEventCreateWithFlags failed");
                *e = ev;
            }
        }
        if (with_up && !up_) {
            cudaStream_t u = nullptr;
            if (cudaStreamCreateWithFlags(&u, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("cudaStreamCreateWithFlags failed");
            up_ = u;
        }
    }
    void drop_slot_event(int idx) {
        if (ev_slot_free_[idx]) {
            cudaEventDestroy((cudaEvent_t) ev_slot_free_[idx]);
            ev_slot_free_[idx] = nullptr;
        }
    }
    bool call_ring_plan(int* half) { return ring_plan(half); }
    size_t get_ring_stride() const { return ring_stride_; }
    void call_plan_ahead(int il) { plan_ahead(layers_[(size_t) il], il); }
    void alloc_stage_buf() { stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + strata::poly::kTail, "test stage"); }
    uint8_t* stage_ptr() const { return stage_; }
    void call_stage_ring(int il, const int32_t* ex, int m, unsigned slot) {
        ring_stage(layers_[(size_t) il], ex, m, st_, false, slot);
    }
    void call_stage_non_ring(int il, const int32_t* ex, int m) {
        ring_staging_ = false;
        stage(layers_[(size_t) il], ex, m, st_, false, 0);
    }
    void set_ring_il(int il) { ring_il_ = il; }
    int get_ring_il() const { return ring_il_; }
    bool is_ring_staging() const { return ring_staging_; }
    void* ev_slot_free(int slot) const { return ev_slot_free_[slot]; }
    void* ev_free() const { return ev_free_; }

    void* test_dmalloc(size_t bytes) { return dmalloc(bytes, "test"); }
    void test_h2d(void* dst, const void* src, size_t bytes) { h2d(dst, src, bytes); }
    void* stream() const { return st_; }

protected:
    void route(int, const float* scores, int32_t, int* ids, float* w, float*) const override {
        std::vector<int> ord((size_t) n_expert_);
        for (int i = 0; i < n_expert_; ++i) ord[(size_t) i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        float mx = scores[ord[0]], sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            ids[k] = ord[(size_t) k];
            w[k] = std::exp(scores[ids[k]] - mx);
            sum += w[k];
        }
        for (int k = 0; k < n_used_; ++k) w[k] /= sum;
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> dummy_vram_;
    std::vector<uint8_t> dummy_exp_;
};

namespace {
void test_metal_stage_ring_plan_and_lifecycle() {
    using strata::poly::kTail;
    using strata::poly::pad;

    // 1. ring_plan() sizing & edge cases (0 / 1 / 2+ experts per half, resize, event/stream guards)
    {
        PrefillTestEngine eng;
        const size_t gu = 1024, d = 2048;   // step = 2048, one expert = 4096
        const size_t one_half_1 = pad(pad(2048) + 2048 + kTail);
        eng.init_ring_test(gu, d, 4096, /*metal_ring=*/true);

        // Pure CPU/logic checks (no GPU device required):
        // Without ring events -> ring_plan must return false while still computing half/stride sizing
        int half = -1;
        require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                "ring_plan must be false without ev_slot_free_ when buffer holds < 2 experts");
        eng.set_stage_bytes(2 * one_half_1);
        require(!eng.call_ring_plan(&half) && half == 1 && eng.get_ring_stride() == one_half_1,
                "ring_plan must compute half==1 and stride without events while returning false");
        eng.set_stage_bytes(10 * 4096);
        require(!eng.call_ring_plan(&half) && half >= 4,
                "ring_plan must recompute half>=4 after stage_bytes_ resize without events");

        // Event-backed ring_plan checks (always runs on Metal; guarded by has_gpu on non-Metal CI)
        bool has_gpu = true;
#if !defined(STRATA_GPU_METAL)
        int dev_count = 0;
        has_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
#endif
        if (has_gpu) {
            eng.create_ring_events(/*with_up=*/false);
            // stage_bytes_ = 4096 holds only 1 expert total -> half == 0 -> false
            eng.set_stage_bytes(4096);
            require(!eng.call_ring_plan(&half) && half == 0 && eng.get_ring_stride() == 0,
                    "ring_plan must fail when buffer holds < 2 experts");

            // stage_bytes_ = 2 * one_half_1 -> holds 1 expert per half; metal_stage_ring_ works even without up_
            eng.set_stage_bytes(2 * one_half_1);
            require(eng.call_ring_plan(&half) && half == 1, "ring_plan must succeed with half==1 on Metal without up_");
            require(eng.get_ring_stride() == one_half_1, "ring_stride_ must match padded 1-expert half");
            require(2 * eng.get_ring_stride() <= 2 * one_half_1 + 256 + kTail, "two halves must fit stage buffer");

            // Non-Metal (metal_stage_ring_ == false) without up_ must return false
            eng.set_metal_stage_ring(false);
            require(!eng.call_ring_plan(&half), "ring_plan without metal_stage_ring_ requires up_");
            eng.set_metal_stage_ring(true);
            require(eng.call_ring_plan(&half), "ring_plan with metal_stage_ring_ succeeds again");

            // Resize larger -> recomputes half >= 4
            eng.set_stage_bytes(10 * 4096);
            require(eng.call_ring_plan(&half) && half >= 4, "ring_plan must recompute after stage_bytes_ resize");
            require(2 * eng.get_ring_stride() <= 10 * 4096 + 256 + kTail, "resized two halves must fit stage buffer");

            // plan_ahead() must cap L.ahead to 2 * ring_half_ when metal_stage_ring_ is true (even if opt_.stage_ring is false)
            eng.set_opt_stage_ring(false);
            eng.call_plan_ahead(0);
            require(eng.layer_mut(0).ahead.size() == (size_t) (2 * half),
                    "plan_ahead must cap L.ahead to 2 * ring_half_ under metal_stage_ring_");

            // Dropping ev_slot_free_[1] must disable ring_plan()
            eng.drop_slot_event(1);
            require(!eng.call_ring_plan(&half), "ring_plan must require both ev_slot_free_[0] and [1]");
        }
    }

#if defined(STRATA_GPU_METAL)
    // 2. Metal UMA ping-pong ring lifecycle: 0 rounds, 1 round, 2 rounds, and 4 rounds with GPU consumer on st_
    {
        PrefillTestEngine eng;
        eng.init_gpu_stream();
        const size_t gu = 1024, d = 2048;   // step = 2048, down = 2048
        const size_t stage_bytes = 64 * 1024;
        eng.init_ring_test(gu, d, stage_bytes, /*metal_ring=*/true);
        eng.create_ring_events(/*with_up=*/true);
        int half = 0;
        require(eng.call_ring_plan(&half) && half >= 4, "Metal lifecycle test expects half >= 4");
        eng.alloc_stage_buf();
        const size_t stride = eng.get_ring_stride();

        // Synthetic mapped expert arrays with distinct deterministic byte patterns per expert
        constexpr int kE = PrefillTestEngine::kRingExperts;
        std::vector<uint8_t> exp_g((size_t) kE * gu);
        std::vector<uint8_t> exp_u((size_t) kE * gu);
        std::vector<uint8_t> exp_d((size_t) kE * d);
        for (int e = 0; e < kE; ++e) {
            std::memset(exp_g.data() + (size_t) e * gu, (uint8_t) (0x10 + (e & 0x3F)), gu);
            std::memset(exp_u.data() + (size_t) e * gu, (uint8_t) (0x50 + (e & 0x3F)), gu);
            std::memset(exp_d.data() + (size_t) e * d,  (uint8_t) (0x90 + (e & 0x3F)), d);
        }
        Layer& L = eng.layer_mut(0);
        L.exp_gate = exp_g.data();
        L.exp_up = exp_u.data();
        L.exp_down = exp_d.data();

        // Exception safety of Engine::ring_stage(): throwing inside stage() must unwind ring_staging_ -> false
        // via RAII and eagerly invalidate ring_il_ -> -1 without manual recovery.
        eng.set_ring_il(0);
        bool threw_bad_off = false;
        int32_t one_e = 0;
        try {
            eng.call_stage_ring(0, &one_e, 1, /*slot=*/2u);
        } catch (const std::logic_error&) {
            threw_bad_off = true;
        }
        require(threw_bad_off, "Metal ring_stage() must reject offset != 0 && offset != ring_stride_");
        require(!eng.is_ring_staging(), "ring_stage() exception must reset ring_staging_ via RAII");
        require(eng.get_ring_il() == -1, "ring_stage() must eagerly reset ring_il_ to -1 before stage()");

        // GPU consumer destination buffers (one per round) to verify GPU reads exact staged half without CPU overwrite race
        const int per_round = std::min(half, 3);
        const size_t round_bytes = pad((size_t) per_round * L.gu_step) + (size_t) per_round * d + kTail;
        require(round_bytes <= stride, "round_bytes fits in ring half");
        const int max_rounds = 4;
        std::vector<uint8_t*> d_out(max_rounds, nullptr);
        for (int r = 0; r < max_rounds; ++r) d_out[(size_t) r] = (uint8_t*) eng.test_dmalloc(round_bytes);

        auto verify_round_buf = [&](const uint8_t* got, const int32_t* ex, int m) {
            const size_t down_at = pad((size_t) m * L.gu_step);
            for (int j = 0; j < m; ++j) {
                const int e = ex[j];
                const uint8_t eg = (uint8_t) (0x10 + (e & 0x3F));
                const uint8_t eu = (uint8_t) (0x50 + (e & 0x3F));
                const uint8_t ed = (uint8_t) (0x90 + (e & 0x3F));
                for (size_t k = 0; k < gu; ++k) {
                    require(got[(size_t) j * L.gu_step + k] == eg, "staged gate byte mismatch");
                    require(got[(size_t) j * L.gu_step + gu + k] == eu, "staged up byte mismatch");
                }
                for (size_t k = 0; k < d; ++k)
                    require(got[down_at + (size_t) j * d + k] == ed, "staged down byte mismatch");
            }
            for (size_t k = 0; k < kTail; ++k)
                require(got[down_at + (size_t) m * d + k] == 0, "staged kTail must be zeroed");
        };

        // Transition test: non-ring stage -> GPU read -> record ev_slot_free_[0..1] -> ring rounds (0, 1, 2, 4 rounds)
        int32_t non_ring_ex[2] = {30, 31};
        eng.call_stage_non_ring(0, non_ring_ex, 2);
        const size_t nr_bytes = pad(2 * L.gu_step) + 2 * d + kTail;
        strata::poly::copy2(eng.stage_ptr(), d_out[0], (int) (nr_bytes / 4), nullptr, nullptr, 0, eng.stream());
        require(cudaEventRecord((cudaEvent_t) eng.ev_free(), (cudaStream_t) eng.stream()) == cudaSuccess, "record ev_free");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(0), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot0");
        require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free(1), (cudaStream_t) eng.stream()) == cudaSuccess, "record slot1");

        unsigned ring_seq = 0;
        for (int n_rounds : {0, 1, 2, 4}) {
            std::vector<std::vector<int32_t>> round_ex((size_t) n_rounds);
            for (int r = 0; r < n_rounds; ++r) {
                const unsigned slot = (ring_seq + (unsigned) r) & 1u;
                for (int j = 0; j < per_round; ++j)
                    round_ex[(size_t) r].push_back((r * per_round + j + n_rounds * 7) % kE);
                eng.call_stage_ring(0, round_ex[(size_t) r].data(), per_round, slot);
                const uint8_t* sb = eng.stage_ptr() + (size_t) slot * stride;
                strata::poly::copy2(sb, d_out[(size_t) r], (int) (round_bytes / 4), nullptr, nullptr, 0, eng.stream());
                require(strata::gpu::metal::submit((strata::gpu::Stream) eng.stream()) == strata::gpu::kSuccess,
                        "metal submit round");
                require(cudaEventRecord((cudaEvent_t) eng.ev_slot_free((int) slot), (cudaStream_t) eng.stream()) ==
                            cudaSuccess,
                        "record ev_slot_free");
            }
            ring_seq += (unsigned) n_rounds;
            require(cudaStreamSynchronize((cudaStream_t) eng.stream()) == cudaSuccess, "sync rounds");
            if (n_rounds == 0) {
                // Non-ring read from prior step must be intact
                const uint8_t* nr_host = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[0]));
                require(nr_host != nullptr, "host_view d_out[0]");
                verify_round_buf(nr_host, non_ring_ex, 2);
            }
            for (int r = 0; r < n_rounds; ++r) {
                const uint8_t* h = static_cast<const uint8_t*>(strata::gpu::host_view(d_out[(size_t) r]));
                require(h != nullptr, "host_view round output");
                verify_round_buf(h, round_ex[(size_t) r].data(), per_round);
            }
        }
    }
#endif

    std::printf("  [PASS] test_metal_stage_ring_plan_and_lifecycle\n");
}

#if defined(STRATA_GPU_METAL)
class MetalCoverBudgetTestEngine final : public Engine {
public:
    struct KvBufSpec {
        size_t bytes = 8;
        int per = 1;
        bool draft = false;
    };

    std::optional<uint64_t> mock_host = uint64_t(16) << 30;
    std::optional<uint64_t> mock_small_host;
    uint64_t mock_total_ram = uint64_t(16) << 30;
    size_t mock_non_cache_metal = 0;
    size_t mock_host_extra = 0;
    MetalVmStats mock_vm{0, 0, 0, 0, true, 1, 0};
    uint64_t mock_now_ms = 100000;
    unsigned resizes = 0;
    size_t last_resize_limit = 0;
    std::vector<size_t> resize_limits;
    std::function<void(size_t)> on_resize;
    std::function<void()> on_drop_recordings_cb;
    bool fail_alloc_caches_once = false;
    bool fail_drop_recordings_once = false;
    unsigned alloc_caches_calls = 0;

    explicit MetalCoverBudgetTestEngine(std::vector<KvBufSpec> specs = {{8, 1, false}}, int max_ctx = 16384)
        : specs_(std::move(specs)) {
        opt_.metal_balanced = true;
        opt_.kv_grow = true;
        opt_.max_context = max_ctx;
        opt_.gpu_experts = false;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        st_ = s;
        layers_.resize(1);
        alloc_caches();
        cover(1);
        sync_st("init test caches");
    }

    void attach_mock_exp(size_t cache_bytes) {
        opt_.gpu_experts = true;
        n_moe_ = 1;
        n_expert_ = 2;
        cached_ = 1;
        if (!exp_) exp_ = static_cast<uint8_t*>(dmalloc(256, "test mock expert allocation"));
        metal_cache_bytes_ = cache_bytes;
        freeze_experts_ = false;
    }

    void grow(int64_t rows) { cover(rows); }
    int64_t covered() const { return kv_rows_; }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    size_t test_small_ram_cap() const { return metal_small_ram_cap(); }
    std::optional<uint64_t> test_host_avail_for_budget(size_t small_cap) const {
        return metal_host_avail_for_budget(small_cap);
    }
    size_t test_host_headroom() { return metal_host_headroom(); }
    size_t test_compute_target(bool for_runtime_mind) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void set_pending_free(const strata::poly::MetalPendingFreeSnapshot& snap) { metal_pending_free_ = snap; }
    size_t pending_freed_bytes() const { return metal_pending_free_.freed_bytes; }
    size_t pending_pageable_freed_bytes() const { return metal_pending_free_.pageable_freed_bytes; }
    size_t buf_count() const { return bufs_.size(); }
    void* buf_ptr(size_t i) const { return bufs_[i].p; }
    size_t buf_cap(size_t i) const { return bufs_[i].capacity; }
    void* bound_ptr(size_t i) const { return bound_ptrs_[i]; }
    size_t dev_alloc_count() const { return dev_allocs_.size(); }
    uint64_t dev_alloc_bytes() const { return dev_alloc_bytes_; }
    void set_metal_kv_opts(bool balanced, bool kv_grow) {
        opt_.metal_balanced = balanced;
        opt_.kv_grow = kv_grow;
    }
    void set_frozen(bool f) { freeze_experts_ = f; }
    void set_all_cached_mock(bool all) {
        cached_ = all ? n_moe_ * n_expert_ : (n_moe_ * n_expert_ > 0 ? 1 : 0);
    }
    void clear_mock_exp_ptr() {
        exp_ = nullptr;
        metal_cache_bytes_ = 0;
        cached_ = 0;
    }
    void attach_mock_prompt_h_res(size_t tracked_bytes, bool pinned = true) {
        free_h_res();
        if (pinned) {
            void* p = nullptr;
            require(cudaMallocHost(&p, 64) == cudaSuccess && p != nullptr, "mock pinned h_res cudaMallocHost failed");
            h_res_buf_.ptr = static_cast<float*>(p);
        } else {
            h_res_buf_.ptr = static_cast<float*>(std::malloc(64));
            require(h_res_buf_.ptr != nullptr, "mock pageable h_res malloc failed");
        }
        h_res_buf_.rows = 8192;
        h_res_buf_.pinned = pinned;
        h_res_buf_.bytes = tracked_bytes;
    }
    bool has_h_res() const { return h_res_buf_.ptr != nullptr; }
    uint64_t last_grow_ms() const { return metal_last_grow_ms_; }
    uint64_t last_mid_poll_ms() const { return metal_last_mid_poll_ms_; }
    void set_swap_baseline(uint64_t prev_swap, uint64_t low_swap, uint64_t swapout_win_base) {
        metal_swap_prev_bytes_ = prev_swap;
        metal_swap_low_bytes_ = low_swap;
        metal_swapout_prev_bytes_ = swapout_win_base;
        metal_swapout_window_base_bytes_ = swapout_win_base;
    }
    uint64_t swap_prev_bytes() const { return metal_swap_prev_bytes_; }
    uint64_t swapout_window_base_bytes() const { return metal_swapout_window_base_bytes_; }
    void set_end_read_unclamp_env(int v) { metal_end_read_unclamp_env_ = v; }
    void add_mock_cache_bytes(size_t delta) { metal_cache_bytes_ += delta; }
    bool mock_resize_noop = false;

    size_t run_fit_metal_stage_case(uint64_t ram_bytes, int n_exp, int n_cached, size_t step, size_t down,
                                    bool ring_on, size_t stage_min, size_t fit_cap) {
        mock_total_ram = ram_bytes;
        mock_vm = {0, 0, 0, 0, true, 1, 0};
        opt_.metal_balanced = true;
        opt_.stage_fit = true;
        opt_.stage_mib = 0;
        opt_.stage_ring = ring_on;
        metal_stage_ring_ = ring_on;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        stage_ = nullptr;
        stage_bytes_ = stage_narrow_ = stage_wide_ = stage_min;
        metal_stage_fit_cap_ = fit_cap;
        n_layer_ = 1;
        n_moe_ = 1;
        n_expert_ = n_exp;
        cached_ = n_cached;
        layers_.resize(1);
        Layer& L = layers_[0];
        L.moe = true;
        L.gu_step = step;
        L.d_bytes = down;
        L.slot.assign((size_t) n_exp, nullptr);
        dummy_slots_.assign((size_t) std::max(0, n_cached), 1);
        for (int e = 0; e < n_cached && e < n_exp; ++e) L.slot[(size_t) e] = &dummy_slots_[(size_t) e];
        fit_metal_stage();
        return stage_bytes_;
    }

private:
    std::vector<uint8_t> dummy_slots_;

protected:
    MetalVmStats metal_vm_stats() const override { return mock_vm; }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    std::optional<uint64_t> metal_host_available() const override { return mock_host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override {
        return mock_small_host ? mock_small_host : mock_host;
    }
    uint64_t metal_host_total_bytes() const override { return mock_total_ram; }
    size_t metal_current_allocated_bytes() const override {
        return mock_non_cache_metal + metal_cache_bytes_ + (h_res_buf_.pinned ? h_res_buf_.bytes : 0);
    }
    size_t host_extra_bytes() const override { return mock_host_extra; }
    void metal_resize_cache(size_t limit) override {
        ++resizes;
        last_resize_limit = limit;
        resize_limits.push_back(limit);
        if (!mock_resize_noop && limit != SIZE_MAX) metal_cache_bytes_ = limit;
        if (on_resize) on_resize(limit);
    }
    void on_drop_recordings() override {
        if (on_drop_recordings_cb) on_drop_recordings_cb();
        if (fail_drop_recordings_once) {
            fail_drop_recordings_once = false;
            throw std::runtime_error("injected drop_recordings failure");
        }
    }
    void alloc_caches() override {
        ++alloc_caches_calls;
        if (fail_alloc_caches_once) {
            fail_alloc_caches_once = false;
            throw std::runtime_error("injected alloc_caches failure");
        }
        bound_ptrs_.clear();
        bound_ptrs_.reserve(specs_.size());
        for (const KvBufSpec& s : specs_) {
            alloc_for_draft_ = s.draft;
            void* p = s.per > 0 ? kv_alloc(s.bytes, s.per) : seq_alloc(s.bytes, "test seq buf");
            alloc_for_draft_ = false;
            bound_ptrs_.push_back(p);
        }
    }
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<KvBufSpec> specs_;
    std::vector<void*> bound_ptrs_;
};
#endif

void test_metal_cover_budget_shrink() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Engine::compute_metal_cover_shrink_target() unit invariants (all platforms)
    // (a) room == 0 with existing overage (budget_target < held_bytes): clears overage + peak instead of only min_cut.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 256 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to budget_target - peak (3306 MiB), not held - min_cut (3894 MiB)");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 200 * MiB, 512 * MiB, 3506 * MiB) == 3306 * MiB,
            "room==0 with overage must shrink to 3306 MiB even with 512 MiB min_cut");

    // (b) Normal case without overage (budget_target >= held_bytes): respects min_cut hysteresis.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 100 * MiB, 200 * MiB, 512 * MiB, 4150 * MiB) ==
                3638 * MiB,
            "normal case without overage must respect min_cut hysteresis");
    require(Engine::compute_metal_cover_shrink_target(400 * MiB, 16 * KiB, 80 * KiB, 0, 400 * MiB + 16 * KiB) ==
                (400 * MiB - 64 * KiB),
            "small cache with min_cut==0 cuts exact peak - room");

    // (c) peak >= budget_target (or delta_cut >= held_bytes) clamps cleanly to 0 without underflow.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 300 * MiB) == 0,
            "budget_target == peak must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 150 * MiB) == 0,
            "peak > budget_target must clamp cleanly to 0 without underflow");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 0, 300 * MiB, 256 * MiB, 0) == 0,
            "budget_target == 0 must clamp cleanly to 0");
    require(Engine::compute_metal_cover_shrink_target(128 * MiB, 0, 200 * MiB, 256 * MiB, 4000 * MiB) == 0,
            "delta_cut >= held_bytes must clamp cleanly to 0 without underflow");

    // (d) room >= peak returns held_bytes unchanged even if budget_target < held_bytes.
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 200 * MiB, 200 * MiB, 512 * MiB, 1000 * MiB) ==
                4150 * MiB,
            "room == peak must return held_bytes unchanged");
    require(Engine::compute_metal_cover_shrink_target(4150 * MiB, 500 * MiB, 200 * MiB, 512 * MiB, 0) == 4150 * MiB,
            "room > peak must return held_bytes unchanged");

    // 1b. Engine::compute_metal_cover_sequential_peak() unit invariants (all platforms)
    {
        using GrowthItem = Engine::MetalCoverGrowthItem;
        using SeqPlan = Engine::MetalCoverSequentialPlan;

        const SeqPlan empty = Engine::compute_metal_cover_sequential_peak({});
        require(empty.peak_bytes == 0 && empty.net_delta_bytes == 0 && empty.transient_freed_bytes == 0,
                "empty growth list must yield zero plan");

        const SeqPlan no_grow = Engine::compute_metal_cover_sequential_peak({
            {64 * MiB, 64 * MiB},
            {64 * MiB, 32 * MiB},
        });
        require(no_grow.peak_bytes == 0 && no_grow.net_delta_bytes == 0 && no_grow.transient_freed_bytes == 0,
                "non-growing buffers must yield zero plan");

        // Single-buffer grow (matches existing MetalCoverBudgetTestEngine 32 KiB -> 64 KiB): peak == new_cap.
        const SeqPlan single = Engine::compute_metal_cover_sequential_peak({{32 * KiB, 64 * KiB}});
        require(single.peak_bytes == 64 * KiB && single.net_delta_bytes == 32 * KiB &&
                    single.transient_freed_bytes == 32 * KiB,
                "single-buffer grow must have peak == new_cap");

        // Qwen4 11-layer NVFP4 252K -> 256K: 22 K/V planes (70.875 -> 72.000 MiB) + 11 idx_pool (31.500 -> 32.000 MiB).
        // Pass idx_pool first (worst-case input order) to verify descending-old-capacity ordering minimizes peak.
        std::vector<GrowthItem> q4_252_to_256_unsorted;
        for (int i = 0; i < 11; ++i) q4_252_to_256_unsorted.push_back({32256 * KiB, 32768 * KiB});
        for (int i = 0; i < 22; ++i) q4_252_to_256_unsorted.push_back({72576 * KiB, 73728 * KiB});
        std::vector<GrowthItem> q4_252_to_256_interleaved;
        for (int i = 0; i < 11; ++i) {
            q4_252_to_256_interleaved.push_back({72576 * KiB, 73728 * KiB});
            q4_252_to_256_interleaved.push_back({72576 * KiB, 73728 * KiB});
            q4_252_to_256_interleaved.push_back({32256 * KiB, 32768 * KiB});
        }
        const size_t q4_all_at_once = 22 * 72 * MiB + 11 * 32 * MiB;  // 1936 MiB
        const SeqPlan p252 = Engine::compute_metal_cover_sequential_peak(q4_252_to_256_unsorted);
        const SeqPlan p252_inter = Engine::compute_metal_cover_sequential_peak(q4_252_to_256_interleaved);
        require(p252.peak_bytes == 97920 * KiB, "252K->256K sequential peak must be 95.625 MiB (vs 1936 MiB sum)");
        require(p252.net_delta_bytes == 30976 * KiB, "252K->256K net_delta must be 30.25 MiB");
        require(p252.transient_freed_bytes == 66944 * KiB, "252K->256K transient_freed must be 65.375 MiB");
        require(p252.transient_freed_bytes < strata::poly::kMetalGrowthMarginBytes,
                "252K->256K transient_freed must stay below 512 MiB refill threshold");
        require(p252.peak_bytes * 20 < q4_all_at_once, "252K->256K sequential peak must achieve >20x reduction");
        require(p252_inter.peak_bytes == p252.peak_bytes && p252_inter.net_delta_bytes == p252.net_delta_bytes &&
                    p252_inter.transient_freed_bytes == p252.transient_freed_bytes,
                "sequential plan must be order-independent due to descending old-capacity sorting");

        // Qwen4 11-layer NVFP4 128K -> 256K jump: 22 K/V (36 -> 72 MiB) + 11 idx_pool (16 -> 32 MiB).
        std::vector<GrowthItem> q4_128_to_256;
        for (int i = 0; i < 11; ++i) q4_128_to_256.push_back({16 * MiB, 32 * MiB});
        for (int i = 0; i < 22; ++i) q4_128_to_256.push_back({36 * MiB, 72 * MiB});
        const SeqPlan p128 = Engine::compute_metal_cover_sequential_peak(q4_128_to_256);
        require(p128.peak_bytes == 984 * MiB, "128K->256K sequential peak must be 984 MiB");
        require(p128.peak_bytes < q4_all_at_once, "128K->256K sequential peak must be strictly below sum(new_cap)");
        require(p128.net_delta_bytes == 968 * MiB, "128K->256K net_delta must be 968 MiB");
        require(p128.transient_freed_bytes == 16 * MiB, "128K->256K transient_freed must be 16 MiB");

        // Large single-buffer transient peak exceeding 512 MiB refill margin.
        const SeqPlan huge_single = Engine::compute_metal_cover_sequential_peak({{600 * MiB, 640 * MiB}});
        require(huge_single.peak_bytes == 640 * MiB && huge_single.net_delta_bytes == 40 * MiB &&
                    huge_single.transient_freed_bytes == 600 * MiB &&
                    huge_single.transient_freed_bytes >= strata::poly::kMetalGrowthMarginBytes,
                "huge single-buffer grow must report >= 512 MiB transient_freed");

        // Overflow guards must throw std::runtime_error.
        for (const std::vector<GrowthItem>& ovf : {
                 std::vector<GrowthItem>{{1024, SIZE_MAX - 1024}, {512, 4096}},
                 std::vector<GrowthItem>{{0, SIZE_MAX / 2 + 1}, {0, SIZE_MAX / 2 + 1}},
             }) {
            bool threw_ovf = false;
            try {
                (void) Engine::compute_metal_cover_sequential_peak(ovf);
            } catch (const std::runtime_error&) {
                threw_ovf = true;
            }
            require(threw_ovf, "sequential peak overflow must throw std::runtime_error");
        }
    }

#if defined(STRATA_GPU_METAL)
    // 2. Engine::metal_host_avail_for_budget() pending-free credit in both headroom and target budget.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t small_cap = eng.test_small_ram_cap();
        require(small_cap != SIZE_MAX, "16 GiB must have finite small_cap");

        // Without pending free: small_cap != SIZE_MAX uses metal_small_ram_host_avail(), SIZE_MAX uses metal_host_available().
        eng.mock_host = 1200 * MiB;
        eng.mock_small_host = 2000 * MiB;
        eng.set_pending_free({});
        const auto no_pf_small = eng.test_host_avail_for_budget(small_cap);
        const auto no_pf_large = eng.test_host_avail_for_budget(SIZE_MAX);
        require(no_pf_small && *no_pf_small == 2000 * MiB, "small_cap without pending free uses small_ram_host_avail");
        require(no_pf_large && *no_pf_large == 1200 * MiB, "SIZE_MAX without pending free uses host_available");

        // With pending free (1024 MiB just freed, XNU host_statistics64 completely lagging):
        eng.mock_small_host.reset();
        const strata::poly::MetalVmSample stale_vm{7500 * MiB, 3500 * MiB, 1200 * MiB, 2000 * MiB, true, 2, 0};
        eng.mock_vm = stale_vm;
        eng.mock_host = 1200 * MiB; // below 1536 MiB 16 GiB host reserve
        eng.attach_mock_exp(2000 * MiB);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;

        // Before crediting pending free: headroom is 0 and target_cache_bytes is clamped below held (1664 MiB < 2000 MiB).
        require(eng.test_host_headroom() == 0, "stale 1200 MiB host without pending free must yield 0 headroom");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) == (1200 + 2000 - 1536) * MiB,
                "stale 1200 MiB host without pending free clamps target to 1664 MiB");

        // After crediting 1024 MiB pending free: avail rises to 2224 MiB, headroom rises to 688 MiB,
        // and metal_compute_target_cache_bytes() credits the pending free instead of suppressing refill.
        const strata::poly::MetalPendingFreeSnapshot snap{1024 * MiB, 1200 * MiB, stale_vm};
        eng.set_pending_free(snap);
        const auto pf_avail = eng.test_host_avail_for_budget(small_cap);
        require(pf_avail && *pf_avail == 2224 * MiB,
                "pending free must credit full unreclaimed 1024 MiB against lagging XNU counters");
        require(eng.test_host_headroom() == (2224 - 1536) * MiB,
                "metal_host_headroom() must reflect pending-free credit");
        require(eng.test_compute_target(/*for_runtime_mind=*/false) ==
                    (2224 + 2000 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes,
                "metal_compute_target_cache_bytes() must reflect pending-free credit");

        // Partial XNU reclaim (400 MiB reclaimed via wired drop + reclaimable rise): only remaining 624 MiB credited.
        eng.mock_vm.wired_bytes = 7100 * MiB;
        eng.mock_vm.reclaimable_bytes = 1600 * MiB;
        eng.mock_host = 1500 * MiB;
        const auto partial_avail = eng.test_host_avail_for_budget(small_cap);
        require(partial_avail && *partial_avail == 2224 * MiB,
                "partial XNU reclaim must not double-count reclaimed bytes");

        // Full XNU reclaim (>= 1024 MiB reclaimed): 0 extra credited.
        eng.mock_vm.wired_bytes = 6400 * MiB;
        eng.mock_vm.reclaimable_bytes = 2400 * MiB;
        eng.mock_host = 2300 * MiB;
        const auto full_avail = eng.test_host_avail_for_budget(small_cap);
        require(full_avail && *full_avail == 2400 * MiB,
                "full XNU reclaim must add 0 pending-free credit");
        eng.set_pending_free({});
    }

    // 3. Engine::metal_cover() end-to-end 16 GiB overage + complete XNU lag (no false KvFull).
    {
        MetalCoverBudgetTestEngine cov;
        cov.mock_total_ram = uint64_t(16) << 30;
        cov.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        cov.mock_host = 1500 * MiB; // < 1536 MiB reserve and deliberately stays stale across shrink (XNU lag)
        const size_t cap16 = cov.test_small_ram_cap();
        cov.attach_mock_exp(4150 * MiB);
        cov.mock_non_cache_metal = 3200 * MiB;
        // Set host_extra so non-cache total leaves budget_target = 3506 MiB (644 MiB overage above eff_small_cap).
        cov.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);

        cov.grow(4097); // grows 4096 -> 8192 rows (peak = 64 KiB)
        require(cov.covered() == 8192, "16 GiB overage + XNU lag metal_cover() must grow KV without false KvFull");
        require(cov.resizes == 1 && cov.cache_bytes() == (3506 * MiB - 64 * KiB),
                "metal_cover() must shrink directly to budget_target - peak in 1 resize");
        require(cov.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
    }

    // 4. Engine::metal_cover() bounded retry loop handles residual deficit when 1st shrink leaves room < peak.
    {
        MetalCoverBudgetTestEngine retry;
        retry.mock_total_ram = uint64_t(16) << 30;
        retry.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        retry.mock_host = 1500 * MiB;
        const size_t cap16 = retry.test_small_ram_cap();
        retry.attach_mock_exp(4150 * MiB);
        retry.mock_non_cache_metal = 3200 * MiB;
        retry.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);
        retry.on_resize = [&](size_t) {
            if (retry.resizes == 1) {
                // Concurrent +40 KiB pressure during 1st shrink leaves room = 24 KiB < peak = 64 KiB.
                retry.mock_host_extra += 40 * KiB;
            }
        };

        retry.grow(4097);
        require(retry.covered() == 8192, "metal_cover() retry loop must recover from residual deficit");
        require(retry.resizes == 2 && retry.cache_bytes() == (3506 * MiB - 104 * KiB),
                "metal_cover() retry loop must shrink by exact residual need_more (40 KiB) on 2nd pass");
        require(retry.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ after retry");
    }

    // 5. Unrecoverable memory exhaustion still throws KvFull cleanly and restores metal_pending_free_.
    {
        MetalCoverBudgetTestEngine oom;
        oom.mock_total_ram = uint64_t(16) << 30;
        oom.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        oom.mock_host = 1500 * MiB;
        const size_t cap16 = oom.test_small_ram_cap();
        oom.attach_mock_exp(512 * MiB);
        oom.mock_non_cache_metal = cap16 + 100 * MiB; // non-cache alone exceeds eff_small_cap even after shrinking to 0
        oom.mock_host_extra = 0;

        bool threw_kvfull = false;
        try {
            oom.grow(4097);
        } catch (const strata::poly::KvFull&) {
            threw_kvfull = true;
        }
        require(threw_kvfull, "unrecoverable exhaustion must still throw KvFull");
        require(oom.covered() == 4096, "failed metal_cover() must preserve existing kv_rows_");
        require(oom.cache_bytes() == 0, "failed metal_cover() must have exhausted evictable expert cache first");
        require(oom.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ on KvFull");
    }

    // 6. Multi-buffer (33 KV + 1 non-growing seq_alloc) sequential metal_cover() on simulated 16 GiB:
    //    succeeds when headroom lies strictly between sequential peak (4.625 MiB) and all-at-once sum (55 MiB),
    //    preserves every byte across all buffers, zeroes draft tail, leaves per==0 untouched, and leaks 0 buffers.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        specs.push_back({4096, 0, false});  // index 0: fixed seq_alloc (per == 0), must never be reallocated
        for (int i = 0; i < 11; ++i) specs.push_back({16, 1, false});  // 11 smaller idx_pool buffers first
        for (int i = 0; i < 21; ++i) specs.push_back({32, 1, false});  // 21 larger K/V buffers
        specs.push_back({32, 1, true});                                // 1 draft K/V buffer (tail must be zeroed)

        MetalCoverBudgetTestEngine seq(specs, /*max_ctx=*/65536);
        seq.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = seq.test_small_ram_cap();
        seq.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        seq.mock_host = 6000 * MiB;
        seq.mock_non_cache_metal = 1000 * MiB;
        seq.mock_host_extra = 0;

        // First advance to 61440 rows with ample headroom.
        seq.grow(57345);
        require(seq.covered() == 61440, "setup grow must reach 61440 rows");

        // Stamp every buffer (all 33 KV buffers + fixed seq buffer) with distinct deterministic bytes.
        std::vector<size_t> old_caps(seq.buf_count());
        void* const fixed_ptr_before = seq.buf_ptr(0);
        for (size_t i = 0; i < seq.buf_count(); ++i) {
            old_caps[i] = seq.buf_cap(i);
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(seq.buf_ptr(i)));
            require(hv != nullptr, "host_view of KV buffer before sequential grow");
            const size_t len = (i == 0) ? 4096u : old_caps[i];
            for (size_t k = 0; k < len; ++k) hv[k] = static_cast<uint8_t>(((i * 31u + k * 7u + 13u) & 0xFFu));
        }

        // Now clamp 16 GiB headroom to 10 MiB with NO evictable experts:
        // 61440 -> 65536 sequential peak = 4.625 MiB <= 10 MiB < 55 MiB old all-at-once sum (previously KvFull!).
        seq.mock_non_cache_metal = cap16 - 10 * MiB;
        seq.mock_host_extra = 0;
        const size_t allocs_before = seq.dev_alloc_count();

        seq.grow(61441);  // grows 61440 -> 65536 rows
        require(seq.covered() == 65536,
                "sequential metal_cover() must succeed with 10 MiB headroom (peak 4.625 MiB vs old 55 MiB sum)");
        require(seq.dev_alloc_count() == allocs_before, "sequential metal_cover() must not leak device allocations");
        require(seq.buf_ptr(0) == fixed_ptr_before && seq.bound_ptr(0) == fixed_ptr_before,
                "per==0 seq_alloc buffer must stay untouched across metal_cover()");

        for (size_t i = 0; i < seq.buf_count(); ++i) {
            require(seq.bound_ptr(i) == seq.buf_ptr(i), "alloc_caches() must rebind every buffer pointer");
            const uint8_t* hv = static_cast<const uint8_t*>(strata::gpu::host_view(seq.buf_ptr(i)));
            require(hv != nullptr, "host_view of KV buffer after sequential grow");
            const size_t check_len = (i == 0) ? 4096u : old_caps[i];
            for (size_t k = 0; k < check_len; ++k) {
                require(hv[k] == static_cast<uint8_t>(((i * 31u + k * 7u + 13u) & 0xFFu)),
                        "sequential migration must preserve every old buffer byte");
            }
            if (i == seq.buf_count() - 1) {
                require(seq.buf_cap(i) > old_caps[i], "draft buffer must have grown");
                for (size_t k = old_caps[i]; k < seq.buf_cap(i); ++k)
                    require(hv[k] == 0, "draft buffer newly grown tail must be zeroed");
            }
        }
    }

    // 7. Multi-buffer shrink on simulated 16 GiB does NOT trigger spurious metal_resize_cache(SIZE_MAX)
    //    double-reload when transient_freed < 512 MiB.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        for (int i = 0; i < 11; ++i) specs.push_back({16, 1, false});
        for (int i = 0; i < 22; ++i) specs.push_back({32, 1, false});

        MetalCoverBudgetTestEngine shrink(specs, /*max_ctx=*/65536);
        shrink.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = shrink.test_small_ram_cap();
        shrink.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        shrink.mock_host = 6000 * MiB;
        shrink.mock_non_cache_metal = 1000 * MiB;
        shrink.grow(57345);  // 61440 rows

        // Attach 2000 MiB expert cache and leave only 2 MiB headroom (< 4.625 MiB sequential peak).
        shrink.attach_mock_exp(2000 * MiB);
        shrink.mock_non_cache_metal = cap16 - 2002 * MiB;
        shrink.mock_host_extra = 0;

        shrink.grow(61441);  // 61440 -> 65536 rows: peak = 4.625 MiB, transient_freed = 1.1875 MiB < 512 MiB
        require(shrink.covered() == 65536, "multi-buffer shrink grow must reach 65536 rows");
        require(shrink.resizes == 1 && shrink.resize_limits.size() == 1,
                "transient_freed < 512 MiB must NOT trigger a spurious refill resize");
        require(shrink.resize_limits[0] == (2000 * MiB - strata::poly::kMetalShrinkHysteresisBytes),
                "shrink without overage must respect 512 MiB hysteresis cut");
        require(shrink.cache_bytes() == (2000 * MiB - strata::poly::kMetalShrinkHysteresisBytes),
                "cache_bytes must equal single hysteresis shrink target");
        require(shrink.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
    }

    // 8. Failure rollback & alloc_caches() rebind consistency in sequential metal_cover():
    //    (a) step-0 failure inside metal_invalidate_graphs() frees the new allocation with zero leaks and
    //        leaves bufs_ / kv_rows_ completely untouched;
    //    (b) post-migration failure inside alloc_caches() triggers recovery rebind to live bufs_ pointers,
    //        leaves kv_rows_ unchanged, preserves all data, and permits a clean retry.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        std::vector<Spec> specs;
        for (int i = 0; i < 4; ++i) specs.push_back({16, 1, false});
        for (int i = 0; i < 4; ++i) specs.push_back({32, 1, i == 3});

        MetalCoverBudgetTestEngine fail(specs, /*max_ctx=*/16384);
        fail.mock_total_ram = uint64_t(16) << 30;
        fail.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        fail.mock_host = 6000 * MiB;
        fail.mock_non_cache_metal = 1000 * MiB;

        std::vector<void*> ptrs_before(fail.buf_count());
        std::vector<size_t> caps_before(fail.buf_count());
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            ptrs_before[i] = fail.buf_ptr(i);
            caps_before[i] = fail.buf_cap(i);
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(fail.buf_ptr(i)));
            require(hv != nullptr, "host_view before failure test");
            for (size_t k = 0; k < caps_before[i]; ++k)
                hv[k] = static_cast<uint8_t>(((i * 19u + k * 5u + 3u) & 0xFFu));
        }
        const size_t allocs_before = fail.dev_alloc_count();
        const uint64_t bytes_before = fail.dev_alloc_bytes();

        // (a) Step-0 throw inside metal_invalidate_graphs() (via on_drop_recordings).
        fail.fail_drop_recordings_once = true;
        bool threw_drop = false;
        try {
            fail.grow(4097);
        } catch (const std::runtime_error&) {
            threw_drop = true;
        }
        require(threw_drop, "injected drop_recordings failure must propagate");
        require(fail.covered() == 4096, "step-0 failure must leave kv_rows_ unchanged");
        require(fail.dev_alloc_count() == allocs_before && fail.dev_alloc_bytes() == bytes_before,
                "step-0 failure must free replacement buffer without leaking device memory");
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            require(fail.buf_ptr(i) == ptrs_before[i] && fail.buf_cap(i) == caps_before[i] &&
                        fail.bound_ptr(i) == ptrs_before[i],
                    "step-0 failure must leave bufs_ and bound pointers completely unchanged");
        }

        // (b) Post-migration throw inside alloc_caches(): catch block must rebind live bufs_ pointers.
        const unsigned calls_before = fail.alloc_caches_calls;
        fail.fail_alloc_caches_once = true;
        bool threw_rebind = false;
        try {
            fail.grow(4097);
        } catch (const std::runtime_error&) {
            threw_rebind = true;
        }
        require(threw_rebind, "injected alloc_caches failure must propagate");
        require(fail.covered() == 4096, "rebind failure must leave kv_rows_ at old value");
        require(fail.alloc_caches_calls == calls_before + 2,
                "catch block must run recovery alloc_caches() after migrating buffers");
        require(fail.dev_alloc_count() == allocs_before, "rebind failure must not leak old or new buffers");
        for (size_t i = 0; i < fail.buf_count(); ++i) {
            require(fail.bound_ptr(i) == fail.buf_ptr(i),
                    "recovery alloc_caches() must rebind every architecture pointer to live bufs_");
            const uint8_t* hv = static_cast<const uint8_t*>(strata::gpu::host_view(fail.bound_ptr(i)));
            require(hv != nullptr, "host_view after recovery rebind");
            for (size_t k = 0; k < caps_before[i]; ++k) {
                require(hv[k] == static_cast<uint8_t>(((i * 19u + k * 5u + 3u) & 0xFFu)),
                        "recovery rebind must preserve every byte of 0..old_cap");
            }
        }

        // Subsequent retry of the same grow(4097) sees all capacities already >= target and completes cleanly.
        fail.grow(4097);
        require(fail.covered() == 8192, "retry after recovery rebind must advance kv_rows_ cleanly");
        require(fail.dev_alloc_count() == allocs_before, "retry must not leak device allocations");
    }

    // 9. Post-migration refill branch (transient_freed >= kMetalGrowthMarginBytes) is strictly grow-only:
    //    (a) when XNU has faulted the newly-copied KV pages while lagging on frees, refill_target < held
    //        and metal_cover() must NOT trigger a spurious second shrink;
    //    (b) when XNU has reclaimed the net freed bytes, grow-only refill grows cache_bytes() back cleanly.
    {
        using Spec = MetalCoverBudgetTestEngine::KvBufSpec;
        // Single buffer: 132 KiB/row, max_ctx=4097 -> 4096 rows = 528 MiB -> 4097 rows = 528 MiB + 132 KiB.
        // peak = 528 MiB + 132 KiB, net_delta = 132 KiB, transient_freed = 528 MiB >= 512 MiB.
        constexpr size_t kRowBytes = 132 * KiB;
        constexpr size_t kOldCap = 4096 * kRowBytes;  // 528 MiB
        constexpr size_t kPeak = 4097 * kRowBytes;    // 528 MiB + 132 KiB
        const std::vector<Spec> specs = {{kRowBytes, 1, false}};

        // (a) XNU charges the newly-faulted KV copy pages while lagging on frees -> NO second shrink.
        {
            MetalCoverBudgetTestEngine lag(specs, /*max_ctx=*/4097);
            lag.mock_total_ram = uint64_t(16) << 30;
            lag.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 0, true, 2, 0};
            lag.mock_host = 1536 * MiB;  // exact 16 GiB host reserve -> room == 0
            lag.attach_mock_exp(2000 * MiB);
            lag.mock_non_cache_metal = 2000 * MiB;
            lag.mock_host_extra = 0;

            lag.on_drop_recordings_cb = [&]() {
                // Newly-copied KV pages (kPeak) faulted in XNU while expert + old-KV frees still lag.
                lag.mock_host = 1536 * MiB - kPeak;
                lag.mock_vm.reclaimable_bytes = 1536 * MiB - kPeak;
                lag.mock_vm.wired_bytes = 4000 * MiB + kPeak;
            };

            lag.grow(4097);
            require(lag.covered() == 4097, "transient_freed >= 512 MiB lag case must grow to 4097 rows");
            require(lag.resizes == 1 && lag.resize_limits.size() == 1,
                    "lagging XNU after KV copy page-faults must NOT trigger a spurious second shrink");
            require(lag.resize_limits[0] == (2000 * MiB - kPeak) && lag.cache_bytes() == (2000 * MiB - kPeak),
                    "cache_bytes must stay at initial shrink target without second shrink");
            require(lag.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
        }

        // (b) XNU has caught up and reclaimed the net freed bytes (+528 MiB) -> grow-only refill grows cache back.
        {
            MetalCoverBudgetTestEngine refill(specs, /*max_ctx=*/4097);
            refill.mock_total_ram = uint64_t(16) << 30;
            refill.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 0, true, 2, 0};
            refill.mock_host = 1536 * MiB;  // room == 0
            refill.attach_mock_exp(2000 * MiB);
            refill.mock_non_cache_metal = 2000 * MiB;
            refill.mock_host_extra = 0;

            refill.on_drop_recordings_cb = [&]() {
                // XNU reclaimed the net freed bytes (cache_freed - net_delta = kOldCap = 528 MiB).
                refill.mock_host = 1536 * MiB + kOldCap;
                refill.mock_vm.reclaimable_bytes = 1536 * MiB + kOldCap;
                refill.mock_vm.wired_bytes = 4000 * MiB - kOldCap;
            };

            refill.grow(4097);
            const size_t shrunk_to = 2000 * MiB - kPeak;
            const size_t expected_refill = (2000 * MiB - kRowBytes) - strata::poly::kMetalRefillCushionBytes;
            require(refill.covered() == 4097, "transient_freed >= 512 MiB refill case must grow to 4097 rows");
            require(refill.resizes == 2 && refill.resize_limits.size() == 2,
                    "caught-up XNU with transient_freed >= 512 MiB must perform grow-only refill");
            require(refill.resize_limits[0] == shrunk_to, "1st resize must shrink to budget_target - peak");
            require(refill.resize_limits[1] == expected_refill && refill.resize_limits[1] > shrunk_to,
                    "2nd resize must grow cache to expected cushion-damped refill target");
            require(refill.cache_bytes() == expected_refill, "cache_bytes must reflect grow-only refill");
            require(refill.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_");
        }

        // (c) Partial slab growth before refill throws STILL refreshes VM baseline while restoring metal_pending_free_.
        {
            MetalCoverBudgetTestEngine partial(specs, /*max_ctx=*/4097);
            partial.mock_total_ram = uint64_t(16) << 30;
            partial.mock_vm = {4000 * MiB, 1000 * MiB, 1536 * MiB, 1000 * MiB, true, 2, 50 * MiB};
            partial.mock_host = 1536 * MiB;
            partial.attach_mock_exp(2000 * MiB);
            partial.mock_non_cache_metal = 2000 * MiB;
            partial.mock_host_extra = 0;

            partial.on_drop_recordings_cb = [&]() {
                partial.mock_host = 1536 * MiB + kOldCap;
                partial.mock_vm.reclaimable_bytes = 1536 * MiB + kOldCap;
                partial.mock_vm.wired_bytes = 4000 * MiB - kOldCap;
            };
            partial.on_resize = [&](size_t) {
                if (partial.resizes == 2) {
                    // Simulate swap/swapout moving during partial slab reload before throwing.
                    partial.mock_vm.swap_used_bytes = 1040 * MiB;
                    partial.mock_vm.swapout_bytes = 75 * MiB;
                    throw std::runtime_error("injected post-cover partial refill throw");
                }
            };

            partial.grow(4097);
            require(partial.covered() == 4097 && partial.resizes == 2,
                    "partial post-cover refill throw must preserve completed KV growth");
            require(partial.pending_freed_bytes() == 0,
                    "partial post-cover refill throw must restore metal_pending_free_");
            require(partial.swap_prev_bytes() == 1040 * MiB && partial.swapout_window_base_bytes() == 75 * MiB,
                    "partial post-cover refill throw must still refresh VM swap baseline");
        }
    }
#endif

    std::printf("  [PASS] test_metal_cover_budget_shrink\n");
}

void test_metal_prepare_prompt_kv() {
#if defined(STRATA_GPU_METAL)
    constexpr size_t MiB = size_t(1) << 20;

    // 1. Out-of-range / already-covered hints are defensive no-ops and never throw.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 8000 * MiB, 0, true, 1, 0};
        eng.mock_host = 8000 * MiB;
        require(eng.covered() == 4096, "initial cover(1) must cover 4096 rows");

        eng.prepare_prompt_kv(-1);
        eng.prepare_prompt_kv(0);
        eng.prepare_prompt_kv(1024);
        eng.prepare_prompt_kv(4096);
        eng.prepare_prompt_kv(eng.max_context() + 1);
        require(eng.covered() == 4096, "non-positive, already-covered, and > max_context hints must be no-ops");
        require(eng.resizes == 0, "no-op prepare_prompt_kv() must not resize expert cache");

        // Disabled metal_balanced or kv_grow -> no-op.
        eng.set_metal_kv_opts(/*balanced=*/false, /*kv_grow=*/true);
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 4096, "prepare_prompt_kv() must no-op when metal_balanced is false");
        eng.set_metal_kv_opts(/*balanced=*/true, /*kv_grow=*/false);
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 4096, "prepare_prompt_kv() must no-op when kv_grow is false");
        eng.set_metal_kv_opts(/*balanced=*/true, /*kv_grow=*/true);

        // 2. Single-shot growth to kv_rows_for(end); subsequent chunk covers become no-ops.
        eng.prepare_prompt_kv(12000);
        require(eng.covered() == 16384, "prepare_prompt_kv(12000) must grow directly to kv_rows_for(12000)=16384");
        eng.grow(8192);
        eng.grow(12000);
        eng.prepare_prompt_kv(12000);
        eng.prepare_prompt_kv(16384);
        require(eng.covered() == 16384, "subsequent chunk cover() / prepare_prompt_kv() must stay at 16384");
    }

    // 3. Single-shot growth under 16 GiB budget shrinks expert cache at most once before chunk loop.
    {
        MetalCoverBudgetTestEngine cov;
        cov.mock_total_ram = uint64_t(16) << 30;
        cov.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        cov.mock_host = 1500 * MiB;
        const size_t cap16 = cov.test_small_ram_cap();
        cov.attach_mock_exp(4150 * MiB);
        cov.mock_non_cache_metal = 3200 * MiB;
        cov.mock_host_extra = cap16 - (3200 * MiB + 3506 * MiB);

        cov.prepare_prompt_kv(16384);
        require(cov.covered() == 16384, "single-shot prepare_prompt_kv(16384) must cover full prompt");
        require(cov.resizes == 1, "single-shot prepare_prompt_kv(16384) must shrink expert cache only once");
        // Multi-chunk loop afterwards must trigger 0 additional covers or resizes.
        cov.grow(8192);
        cov.grow(12288);
        cov.grow(16384);
        require(cov.resizes == 1, "subsequent prompt chunks after prepare_prompt_kv() must trigger 0 resizes");
        require(cov.pending_freed_bytes() == 0, "prepare_prompt_kv() must leave pending_free cleared");
    }
#endif
    std::printf("  [PASS] test_metal_prepare_prompt_kv\n");
}

void test_metal_end_read_reclaim() {
#if defined(STRATA_GPU_METAL)
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t kPromptFreed = 492 * MiB;
    constexpr size_t kHeld = 2360 * MiB;
    constexpr size_t kBaseMetal = 4500 * MiB;

    // 1. 16 GiB prompt-buffer reclamation with lagging XNU counters + idempotency on 2nd end_read().
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        // Stale XNU counters: without 492 MiB pending-free credit, host_target = 1500 + 2360 - 1536 = 2324 MiB < 2360 MiB.
        // With 492 MiB pending-free credit, eff_avail = 1992 MiB -> host_target = 2816 MiB, cap_target = 2852 MiB,
        // minus kMetalRefillCushionBytes (256 MiB) -> target = 2560 MiB (+200 MiB grow).
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        size_t observed_pending = 0;
        eng.on_resize = [&](size_t) { observed_pending = eng.pending_freed_bytes(); };

        eng.end_read();
        const size_t expected_target = (1500 + 492 + 2360 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes;
        require(!eng.has_h_res(), "end_read() must free prompt h_res_buf_");
        require(eng.resizes == 1, "end_read() must invoke metal_resize_cache() once after freeing >= 64 MiB");
        require(observed_pending == kPromptFreed,
                "MetalPendingFreeGuard must credit exact freed prompt bytes during end_read() resize");
        require(eng.last_resize_limit == expected_target && eng.cache_bytes() == expected_target,
                "end_read() must grow cache to exact pending-free-credited target");
        require(eng.pending_freed_bytes() == 0, "MetalPendingFreeGuard must restore metal_pending_free_ to 0");
        require(eng.last_grow_ms() == eng.mock_now_ms, "end_read() refill must stamp metal_last_grow_ms_");
        require(eng.last_mid_poll_ms() == eng.mock_now_ms,
                "end_read() refill must stamp metal_last_mid_poll_ms_ to let XNU reclaim retired buffers");

        // 2nd end_read() (simulating main.cpp before last token + after prompt loop) must be a no-op.
        eng.end_read();
        require(eng.resizes == 1, "2nd end_read() must be idempotent and not call metal_resize_cache()");
        require(eng.cache_bytes() == expected_target, "2nd end_read() must preserve cache_bytes");
        require(eng.pending_freed_bytes() == 0, "2nd end_read() must leave metal_pending_free_ at 0");
    }

    // 2. freeze_experts_ == true: frees prompt buffers without resizing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.set_frozen(true);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "frozen end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "frozen end_read() must never call metal_resize_cache()");
        require(eng.pending_freed_bytes() == 0, "frozen end_read() must leave metal_pending_free_ at 0");
    }

    // 3. all_cached() == true: frees prompt buffers without resizing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.set_all_cached_mock(true);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "all_cached end_read() must still free prompt buffers on small-RAM Mac");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "all_cached end_read() must never call metal_resize_cache()");
    }

    // 4. XNU CRITICAL pressure: frees prompt buffers without shrinking or growing expert cache.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {6000 * MiB, 2000 * MiB, 5000 * MiB, 0, true, strata::poly::kMetalVmPressureCritical, 0};
        eng.mock_host = 5000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "CRITICAL pressure end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "CRITICAL pressure end_read() must not grow or shrink expert cache");
        require(eng.pending_freed_bytes() == 0, "CRITICAL pressure end_read() must leave metal_pending_free_ at 0");
    }

    // 5. External pressure lowers target < held: end_read() frees prompt buffers without shrinking.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1000 * MiB, 0, true, 2, 0};
        eng.mock_host = 1000 * MiB; // even with +492 MiB pending free: 1492 + 2360 - 1536 = 2316 MiB < 2360 MiB
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "tight-host end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "end_read() must never shrink expert cache when target < held");
        require(eng.pending_freed_bytes() == 0, "tight-host end_read() must restore metal_pending_free_ to 0");
    }

    // 6. Freed prompt buffer below 64 MiB threshold: frees buffer without triggering resize churn.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(32 * MiB);

        eng.end_read();
        require(!eng.has_h_res(), "small-buffer end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "freed_prompt < 64 MiB must not trigger end_read() cache resize");
    }

    // 7a. Cache shrunk all the way to 0 slabs (exp_ == nullptr): regrows with kMetalRefillCushionBytes cliff guard.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB; // below 1536 MiB reserve; +492 MiB -> 456 MiB raw, minus 256 MiB cushion -> 200 MiB
        eng.attach_mock_exp(0);
        eng.clear_mock_exp_ptr();
        eng.mock_non_cache_metal = 5500 * MiB;
        eng.mock_host_extra = cap16 - (5500 * MiB + kPromptFreed);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        const size_t expected_zero_target = (1500 + 492 - 1536) * MiB - strata::poly::kMetalRefillCushionBytes;
        require(!eng.has_h_res(), "zero-cache end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.cache_bytes() == expected_zero_target,
                "zero-cache end_read() must regrow with kMetalRefillCushionBytes cliff margin");
        require(eng.last_mid_poll_ms() == eng.mock_now_ms,
                "zero-cache end_read() regrow must stamp metal_last_mid_poll_ms_");
        require(eng.pending_freed_bytes() == 0, "zero-cache end_read() must restore metal_pending_free_ to 0");
    }

    // 7b. Cliff-edge held == 0 with pre_file_backed far below host_reserve: cushion leaves < 32 MiB -> skips regrow.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1300 * MiB, 0, true, 2, 0};
        eng.mock_host = 1300 * MiB; // +492 MiB -> 1792 - 1536 = 256 MiB raw, minus 256 MiB cushion = 0 < 32 MiB
        eng.attach_mock_exp(0);
        eng.clear_mock_exp_ptr();
        eng.mock_non_cache_metal = 5500 * MiB;
        eng.mock_host_extra = cap16 - (5500 * MiB + kPromptFreed);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "cliff-edge zero-cache end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == 0,
                "cliff-edge zero-cache end_read() must skip regrow to avoid emergency_zero flip-flop");
    }

    // 8. Pageable h_res_buf_ fallback (pinned == false): freed_prompt == 0 Metal bytes -> frees buffer without refill.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(kPromptFreed, /*pinned=*/false);

        eng.end_read();
        require(!eng.has_h_res(), "pageable h_res_buf_ end_read() must free buffer");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "pageable h_res_buf_ releases 0 Metal bytes and must not trigger Metal refill");
    }

    // 9a. STRATA_METAL_END_READ_UNCLAMP=0 rollback (16 GiB) and >18 GiB default (24 GiB) clamp strictly to
    //     held + freed_prompt even when unrelated headroom is much larger.
    for (int mode = 0; mode < 2; ++mode) {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = mode == 0 ? (uint64_t(16) << 30) : (uint64_t(24) << 30);
        eng.set_end_read_unclamp_env(mode == 0 ? 0 : -1);
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        const size_t small_held = 1000 * MiB;
        const size_t freed_200 = 200 * MiB;
        eng.attach_mock_exp(small_held);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(freed_200);

        eng.end_read();
        require(!eng.has_h_res(), "clamped end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.last_resize_limit == small_held + freed_200 &&
                    eng.cache_bytes() == small_held + freed_200,
                "clamped end_read() (UNCLAMP=0 or >18 GiB default) must clamp refill target strictly to held + freed_prompt");
    }

    // 9b. <= 18 GiB default (STRATA_METAL_END_READ_UNCLAMP auto ON) skips held + freed_prompt truncation
    //     and grows to full safe target bounded by eff_small_cap / host_reserve / refill cushion.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        eng.mock_vm = {4000 * MiB, 1000 * MiB, 6000 * MiB, 0, true, 1, 0};
        eng.mock_host = 6000 * MiB;
        const size_t small_held = 1000 * MiB;
        const size_t freed_200 = 200 * MiB;
        eng.attach_mock_exp(small_held);
        eng.mock_non_cache_metal = 2000 * MiB;
        eng.mock_host_extra = 0;
        eng.attach_mock_prompt_h_res(freed_200);

        eng.end_read();
        require(!eng.has_h_res(), "unclamped end_read() must free prompt buffers");
        require(eng.resizes == 1 && eng.last_resize_limit > small_held + freed_200 &&
                    eng.cache_bytes() == eng.last_resize_limit,
                "<= 18 GiB unclamped end_read() must grow beyond held + freed_prompt to safe Decode headroom");
    }

    // 10. Active swap_growing (swapout jump against window base) suppresses end_read() refill.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(3000 * MiB, 3000 * MiB, 100 * MiB);
        // swapout_bytes jumped +100 MiB (> 32 MiB kMetalSwapJumpBytes) over swapout_window_base_bytes_
        eng.mock_vm = {6500 * MiB, 2500 * MiB, 2500 * MiB, 3000 * MiB, true, 2, 200 * MiB};
        eng.mock_host = 2500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read();
        require(!eng.has_h_res(), "swap-thrashing end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "active swap_growing must suppress end_read() refill");
        require(eng.swap_prev_bytes() == 3000 * MiB && eng.swapout_window_base_bytes() == 100 * MiB,
                "suppressed end_read() must preserve VM swap baseline");
    }

    // 11. Target growth below 32 MiB min-grow deadband suppresses end_read() resize.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        const size_t freed_280 = 280 * MiB;
        // host_avail + freed = 1536 + 280 = 1816; host_target = 1816 + 2360 - 1536 = 2640;
        // minus 256 MiB cushion = 2384 MiB -> delta = +24 MiB < 32 MiB min-grow.
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1536 * MiB, 0, true, 2, 0};
        eng.mock_host = 1536 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + freed_280 + kHeld);
        eng.attach_mock_prompt_h_res(freed_280);

        eng.end_read();
        require(!eng.has_h_res(), "deadband end_read() must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "target - held < 32 MiB must suppress end_read() resize");
    }

    // 12. 0-slab no-op metal_resize_cache() must NOT wipe VM swap baseline or stamp grow timestamps.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;

        eng.end_read();
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld, "no-op mock resize should run once without growth");
        require(eng.swap_prev_bytes() == 1000 * MiB && eng.swapout_window_base_bytes() == 50 * MiB,
                "0-slab no-op resize must NOT wipe VM swap baseline");
        require(eng.last_grow_ms() == UINT64_MAX && eng.last_mid_poll_ms() == UINT64_MAX,
                "0-slab no-op resize must NOT stamp grow or mid-poll timestamps");
    }

    // 13a. metal_resize_cache() throwing before growing restores metal_pending_free_ and preserves VM baseline.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;
        eng.on_resize = [&](size_t) { throw std::runtime_error("injected resize failure"); };

        eng.end_read();
        require(!eng.has_h_res(), "throwing end_read() must still have freed prompt buffers");
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld, "throwing resize left cache unchanged");
        require(eng.pending_freed_bytes() == 0, "throwing resize must restore metal_pending_free_ to 0");
        require(eng.swap_prev_bytes() == 1000 * MiB && eng.swapout_window_base_bytes() == 50 * MiB,
                "0-growth throw must NOT wipe VM swap baseline");
        require(eng.last_grow_ms() == UINT64_MAX && eng.last_mid_poll_ms() == UINT64_MAX,
                "0-growth throw must NOT stamp grow or mid-poll timestamps");
    }

    // 13b. Partial growth before throw DOES refresh VM baseline and timestamps while restoring metal_pending_free_.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.set_swap_baseline(1000 * MiB, 900 * MiB, 50 * MiB);
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 1010 * MiB, true, 2, 60 * MiB};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);
        eng.mock_resize_noop = true;
        eng.on_resize = [&](size_t) {
            eng.add_mock_cache_bytes(64 * MiB);
            throw std::runtime_error("injected partial-grow failure");
        };

        eng.end_read();
        require(eng.resizes == 1 && eng.cache_bytes() == kHeld + 64 * MiB,
                "partial-growth throw keeps committed slabs");
        require(eng.pending_freed_bytes() == 0, "partial-growth throw must restore metal_pending_free_ to 0");
        require(eng.swap_prev_bytes() == 1010 * MiB && eng.swapout_window_base_bytes() == 60 * MiB,
                "partial-growth throw must refresh VM swap baseline");
        require(eng.last_grow_ms() == eng.mock_now_ms && eng.last_mid_poll_ms() == eng.mock_now_ms,
                "partial-growth throw must stamp grow and mid-poll timestamps");
    }

    // 14. end_read(false) (BYIELD / error recovery) frees prompt buffers without refilling.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {7500 * MiB, 3500 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        eng.end_read(/*allow_refill=*/false);
        require(!eng.has_h_res(), "end_read(false) must still free prompt buffers");
        require(eng.resizes == 0 && eng.cache_bytes() == kHeld,
                "end_read(false) must skip expert-cache refill");
        require(eng.pending_freed_bytes() == 0, "end_read(false) must leave metal_pending_free_ at 0");
    }

    // 15. Monotonic single-cushion regression for raw_target in (512 MiB, 768 MiB] under both
    //     held == 0 and pre_below_reserve == true (guards against double-deducting kMetalRefillCushion).
    {
        // 15a. held == 0, raw_target = 540 MiB -> must yield 284 MiB (single 256 MiB cushion, NOT 28 MiB / skipped).
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t freed = 600 * MiB;
            eng.mock_vm = {8000 * MiB, 4000 * MiB, 1476 * MiB, 0, true, 2, 0};
            eng.mock_host = 1476 * MiB; // 1476 + 600 - 1536 = 540 MiB raw
            eng.attach_mock_exp(0);
            eng.clear_mock_exp_ptr();
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 284 * MiB && eng.cache_bytes() == 284 * MiB,
                    "15a: held == 0 at raw_target 540 MiB must apply cushion once (-> 284 MiB)");
        }

        // 15b. held == 0, raw_target = 768 MiB -> must yield 512 MiB (single 256 MiB cushion, NOT 256 MiB).
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t freed = 800 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1504 * MiB, 0, true, 2, 0};
            eng.mock_host = 1504 * MiB; // 1504 + 800 - 1536 = 768 MiB raw
            eng.attach_mock_exp(0);
            eng.clear_mock_exp_ptr();
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 512 * MiB && eng.cache_bytes() == 512 * MiB,
                    "15b: held == 0 at raw_target 768 MiB must apply cushion once (-> 512 MiB)");
        }

        // 15c. pre_below_reserve == true (held = 100 MiB < 1536 - 1336 = 200 MiB), raw_target = 540 MiB -> 284 MiB.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t held = 100 * MiB;
            const size_t freed = 640 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1336 * MiB, 0, true, 2, 0};
            eng.mock_host = 1336 * MiB; // 1336 + 640 + 100 - 1536 = 540 MiB raw
            eng.attach_mock_exp(held);
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 284 * MiB && eng.cache_bytes() == 284 * MiB,
                    "15c: pre_below_reserve at raw_target 540 MiB must apply cushion once (-> 284 MiB)");
        }

        // 15d. pre_below_reserve == true (held = 100 MiB < 1536 - 1336 = 200 MiB), raw_target = 768 MiB -> 512 MiB.
        {
            MetalCoverBudgetTestEngine eng;
            eng.mock_total_ram = uint64_t(16) << 30;
            const size_t held = 100 * MiB;
            const size_t freed = 868 * MiB;
            eng.mock_vm = {8500 * MiB, 4000 * MiB, 1336 * MiB, 0, true, 2, 0};
            eng.mock_host = 1336 * MiB; // 1336 + 868 + 100 - 1536 = 768 MiB raw
            eng.attach_mock_exp(held);
            eng.mock_non_cache_metal = 5500 * MiB;
            eng.mock_host_extra = 0;
            eng.attach_mock_prompt_h_res(freed);

            eng.end_read();
            require(eng.resizes == 1 && eng.last_resize_limit == 512 * MiB && eng.cache_bytes() == 512 * MiB,
                    "15d: pre_below_reserve at raw_target 768 MiB must apply cushion once (-> 512 MiB)");
        }
    }

    // 16. Nested metal_pending_free_ composition in end_read() preserves outer wired + pageable credits and restores them.
    {
        MetalCoverBudgetTestEngine eng;
        eng.mock_total_ram = uint64_t(16) << 30;
        const size_t cap16 = eng.test_small_ram_cap();
        eng.mock_vm = {8500 * MiB, 4000 * MiB, 1500 * MiB, 0, true, 2, 0};
        eng.mock_host = 1500 * MiB;
        eng.attach_mock_exp(kHeld);
        eng.mock_non_cache_metal = kBaseMetal;
        eng.mock_host_extra = cap16 - (kBaseMetal + kPromptFreed + kHeld);
        eng.attach_mock_prompt_h_res(kPromptFreed);

        strata::poly::MetalPendingFreeSnapshot outer{};
        outer.freed_bytes = 100 * MiB;
        outer.pageable_freed_bytes = 50 * MiB;
        outer.pre_file_backed = 1500 * MiB;
        outer.pre_vm = eng.mock_vm;
        eng.set_pending_free(outer);

        size_t observed_wired = 0;
        size_t observed_pageable = 0;
        eng.on_resize = [&](size_t) {
            observed_wired = eng.pending_freed_bytes();
            observed_pageable = eng.pending_pageable_freed_bytes();
        };

        eng.end_read();
        require(eng.resizes == 1, "16: nested end_read() must still refill");
        require(observed_wired == outer.freed_bytes + kPromptFreed &&
                    observed_pageable == outer.pageable_freed_bytes,
                "16: end_read() must compose freed_prompt onto outer wired + pageable pending-free snapshot");
        require(eng.pending_freed_bytes() == outer.freed_bytes &&
                    eng.pending_pageable_freed_bytes() == outer.pageable_freed_bytes,
                "16: end_read() must restore exact outer metal_pending_free_ snapshot on exit");
    }
#endif
    std::printf("  [PASS] test_metal_end_read_reclaim\n");
}

#if defined(STRATA_GPU_METAL)
class MetalEndReadTestEngine final : public Engine {
public:
    std::optional<uint64_t> mock_host = uint64_t(10) << 30;
    uint64_t mock_total_ram = uint64_t(16) << 30;
    size_t mock_non_cache_metal = size_t(2000) << 20;
    MetalVmStats mock_vm{uint64_t(3) << 30, uint64_t(2) << 30, uint64_t(10) << 30, uint64_t(1) << 30, true, 1, 0};
    uint64_t mock_now_ms = 200000;
    bool use_real_alloc_delta = false;
    size_t mock_extra_wired = 0;

    MetalEndReadTestEngine() {
        opt_.metal_balanced = true;
        opt_.gpu_experts = true;
        opt_.graphs = false;
        opt_.expert_swaps = 0;
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("cudaStreamCreateWithFlags failed");
        st_ = s;
        workers_ = std::make_shared<Workers>(2);
    }

    void setup_temp_stage_fixture(size_t stage_bytes, uint64_t ram_bytes, int env_mode) {
        mock_total_ram = ram_bytes;
        metal_end_read_stage_free_env_ = env_mode;
        metal_stage_temp_released_ = false;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        n_moe_ = 1;
        n_layer_ = 1;
        n_expert_ = 4;
        cached_ = 1;
        ahead_slots_ = 0;
        card_far_ = false;
        stage_bytes_ = stage_narrow_ = stage_wide_ = stage_bytes;
        layers_.resize(1);
        layers_[0].moe = true;
        layers_[0].slot.assign(4, nullptr);
    }

    void call_ensure_stage() { ensure_stage(); }
    void set_stage_sizes(size_t b) { stage_bytes_ = stage_narrow_ = stage_wide_ = b; }
    uint8_t* stage_ptr() const { return stage_; }
    bool stage_temp_enabled() const { return metal_end_read_stage_free_enabled(); }
    bool stage_temp_released() const { return metal_stage_temp_released_; }
    bool end_read_unclamp_enabled() const { return metal_end_read_unclamp_enabled(); }
    bool end_read_reseed_enabled() const { return metal_end_read_reseed_enabled(); }
    size_t small_ram_cap() const { return metal_small_ram_cap(); }
    float recent_of(int il, int e) const {
        const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
        return idx < recent_.size() ? recent_[idx] : 0.f;
    }
    void set_ahead_slots(int n) { ahead_slots_ = n; }
    void set_stage_temp_env(int v) { metal_end_read_stage_free_env_ = v; }
    void set_unclamp_env(int v) { metal_end_read_unclamp_env_ = v; }
    void set_reseed_env(int v) { metal_end_read_reseed_env_ = v; }
    void set_reseed_max(int m) { metal_end_read_reseed_max_ = m; }
    void set_host_pool_bytes(size_t b) { pool_bytes_ = b; }
    void set_external_reserve_mib(int asked_mib, int vram_res_mib) {
        asked_reserve_mib_ = asked_mib;
        opt_.vram_reserve_mib = vram_res_mib;
    }
    void set_max_vram_mib(int mib) { opt_.max_vram_mib = mib; }
    void* stream_ptr() const { return st_; }
    void setup_deferred_mmq_fixture(size_t total_bytes) {
        constexpr size_t kStep = 4096;
        metal_moe_mmq_total_ = total_bytes;
        for (size_t i = 0; i < 6; ++i) metal_moe_mmq_at_[i] = std::min(i * kStep, total_bytes > kStep ? total_bytes - kStep : 0);
        metal_moe_mmq_mixed_ = true;
        metal_moe_mmq_captured_ = false;
        metal_moe_mmq_base_ = nullptr;
        gu_ = hx_ = dx_ = nullptr;
        mq_ = mq2_ = mqu_ = nullptr;
        metal_moe_mmq_deferred_.store(total_bytes > 0, std::memory_order_release);
    }
    void call_ensure_deferred_mmq() { ensure_metal_moe_mmq_buffers(); }
    void call_release_deferred_mmq() { release_metal_moe_mmq_buffers(); }
    void set_deferred_mmq_captured(bool v) { metal_moe_mmq_captured_ = v; }
    bool deferred_mmq_flag() const { return metal_moe_mmq_deferred_.load(std::memory_order_acquire); }
    void* deferred_mmq_base() const { return metal_moe_mmq_base_; }
    bool deferred_mmq_ptrs_cleared() const {
        return gu_ == nullptr && hx_ == nullptr && dx_ == nullptr &&
               mq_ == nullptr && mq2_ == nullptr && mqu_ == nullptr;
    }
    bool deferred_mmq_ptrs_populated() const {
        return gu_ != nullptr && hx_ != nullptr && dx_ != nullptr &&
               mq_ != nullptr && mq2_ != nullptr && mqu_ != nullptr;
    }
    bool is_dev_tracked(void* p) const {
        return std::find(dev_allocs_.begin(), dev_allocs_.end(), p) != dev_allocs_.end() ||
               dev_alloc_sizes_.find(p) != dev_alloc_sizes_.end();
    }
    size_t test_compute_target(bool for_runtime_mind) {
        return metal_compute_target_cache_bytes(for_runtime_mind);
    }
    void set_prompt_shrink(bool active, size_t shrunk_bytes) {
        metal_prompt_active_ = active;
        metal_prompt_shrunk_bytes_ = shrunk_bytes;
    }
    size_t slab_count() const { return metal_slabs_.size(); }
    size_t cache_bytes() const { return metal_cache_bytes_; }
    int64_t reseed_swaps_total() const { return metal_end_read_reseed_swaps_; }
    bool slots_dirty() const { return slots_table_dirty_; }
    void clear_slots_dirty() { slots_table_dirty_ = false; }
    int64_t end_read_rows() const { return end_read_prompt_rows_; }
    int64_t pool_prompt_rows() const { return prompt_rows_; }
    const std::vector<float>& pool_prompt_use() const { return prompt_use_; }
    Layer& layer_mut(int il) { return layers_[(size_t) il]; }

    void add_broken_file_view(const uint8_t* base, size_t bytes) {
        views_.push_back({base, bytes, "/nonexistent/strata_test_pread_fail_must_not_exist.gguf"});
    }
    void clear_file_views() { views_.clear(); }

    void setup_reclaim_and_reseed_layers(bool with_draft) {
        constexpr uint32_t kTypeQ8_0 = 8;
        if (!mmq_) mmq_ = std::make_unique<strata::poly::Mmq>();
        opt_.gpu_experts = true;
        opt_.draft_cache_boost = 4.0f;
        draft_ = with_draft;
        n_layer_ = 1;
        n_moe_ = with_draft ? 2 : 1;
        n_expert_ = 6;
        n_trade_ = with_draft ? 2 : 1;
        layers_.clear();
        layers_.resize((size_t) n_moe_);

        const size_t l0_gu = 4096, l0_u = 4096, l0_d = 4096;
        const size_t l0_slot = 16384;  // >= 4096 + 4096 + 4096 + 256 (kTail)
        const size_t l1_gu = 8192, l1_u = 8192, l1_d = 8192;
        const size_t l1_slot = 32768;  // distinct trade class 1
        slot_max_ = with_draft ? l1_slot : l0_slot;

        l0_backing_.assign((size_t) n_expert_ * (l0_gu + l0_u + l0_d), 0);
        for (int e = 0; e < n_expert_; ++e) {
            uint8_t* g = l0_backing_.data() + (size_t) e * l0_gu;
            uint8_t* u = l0_backing_.data() + (size_t) n_expert_ * l0_gu + (size_t) e * l0_u;
            uint8_t* d = l0_backing_.data() + (size_t) n_expert_ * (l0_gu + l0_u) + (size_t) e * l0_d;
            std::memset(g, (int) (0x10 + e), l0_gu);
            std::memset(u, (int) (0x30 + e), l0_u);
            std::memset(d, (int) (0x50 + e), l0_d);
        }
        {
            Layer& L0 = layers_[0];
            L0.moe = true;
            L0.gu_type = L0.u_type = L0.d_type = kTypeQ8_0;
            L0.gu_bytes = L0.gu_stride = l0_gu;
            L0.u_bytes = L0.u_stride = l0_u;
            L0.d_bytes = l0_d;
            L0.gu_step = l0_gu + l0_u;
            L0.slot_bytes = l0_slot;
            L0.trade = 0;
            L0.exp_gate = l0_backing_.data();
            L0.exp_up = l0_backing_.data() + (size_t) n_expert_ * l0_gu;
            L0.exp_down = l0_backing_.data() + (size_t) n_expert_ * (l0_gu + l0_u);
            L0.slot.assign((size_t) n_expert_, nullptr);
        }

        if (with_draft) {
            l1_backing_.assign((size_t) n_expert_ * (l1_gu + l1_u + l1_d), 0);
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t* g = l1_backing_.data() + (size_t) e * l1_gu;
                uint8_t* u = l1_backing_.data() + (size_t) n_expert_ * l1_gu + (size_t) e * l1_u;
                uint8_t* d = l1_backing_.data() + (size_t) n_expert_ * (l1_gu + l1_u) + (size_t) e * l1_d;
                std::memset(g, (int) (0x70 + e), l1_gu);
                std::memset(u, (int) (0x90 + e), l1_u);
                std::memset(d, (int) (0xB0 + e), l1_d);
            }
            Layer& L1 = layers_[1];
            L1.moe = true;
            L1.gu_type = L1.u_type = L1.d_type = kTypeQ8_0;
            L1.gu_bytes = L1.gu_stride = l1_gu;
            L1.u_bytes = L1.u_stride = l1_u;
            L1.d_bytes = l1_d;
            L1.gu_step = l1_gu + l1_u;
            L1.slot_bytes = l1_slot;
            L1.trade = 1;
            L1.exp_gate = l1_backing_.data();
            L1.exp_up = l1_backing_.data() + (size_t) n_expert_ * l1_gu;
            L1.exp_down = l1_backing_.data() + (size_t) n_expert_ * (l1_gu + l1_u);
            L1.slot.assign((size_t) n_expert_, nullptr);
        }

        const size_t total_slots = layers_.size() * (size_t) n_expert_;
        use_.assign(total_slots, 0);
        prior_.assign(total_slots, 0);
        recent_.assign(total_slots, 0.f);
        coming_.assign(total_slots, 0);
        prompt_use_.assign(total_slots, 77.f);
        prompt_rows_ = 4096;
        end_read_prompt_use_.assign(total_slots, 0.f);
        end_read_prompt_rows_ = 0;
        metal_free_slots_.assign((size_t) n_trade_, {});
        metal_slabs_.clear();
        metal_cache_bytes_ = 0;
        exp_ = nullptr;
        exp_at_ = 0;
        cached_ = 0;
    }

    void populate_slab(int il, const std::vector<int>& experts) {
        Layer& L = layers_[(size_t) il];
        const size_t cap = experts.size() * L.slot_bytes + strata::poly::kTail;
        uint8_t* base = (uint8_t*) dmalloc(cap, "test metal slab");
        MetalExpertSlab slab{base, cap, 0};
        for (int e : experts) {
            uint8_t* dst = slab.base + slab.used;
            slab.used += L.slot_bytes;
            uint8_t* hv = static_cast<uint8_t*>(strata::gpu::host_view(dst));
            require(hv != nullptr, "test slab host_view must be non-null");
            std::memcpy(hv, L.exp_gate + (size_t) e * L.gu_stride, L.gu_bytes);
            std::memcpy(hv + L.gu_bytes, L.exp_up + (size_t) e * L.u_stride, L.u_bytes);
            std::memcpy(hv + L.gu2(), L.exp_down + (size_t) e * L.d_bytes, L.d_bytes);
            L.slot[(size_t) e] = dst;
            ++cached_;
            exp_at_ += L.slot_bytes;
        }
        metal_slabs_.push_back(slab);
        metal_cache_bytes_ += cap;
        if (!exp_) exp_ = base;
    }

    void set_end_read_prompt(int64_t rows, int il, int e, float score, float rec = 0.f) {
        end_read_prompt_rows_ = rows;
        const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
        if (idx >= end_read_prompt_use_.size()) end_read_prompt_use_.resize(idx + 1, 0.f);
        end_read_prompt_use_[idx] = score;
        if (idx < recent_.size()) recent_[idx] = rec;
    }

    const uint8_t* l0_backing_ptr() const { return l0_backing_.data(); }
    size_t l0_backing_bytes() const { return l0_backing_.size(); }

protected:
    MetalVmStats metal_vm_stats() const override { return mock_vm; }
    uint64_t metal_now_ms() const override { return mock_now_ms; }
    std::optional<uint64_t> metal_host_available() const override { return mock_host; }
    std::optional<uint64_t> metal_small_ram_host_avail() const override { return mock_host; }
    uint64_t metal_host_total_bytes() const override { return mock_total_ram; }
    size_t metal_current_allocated_bytes() const override {
        if (use_real_alloc_delta) return mock_non_cache_metal + metal_cache_bytes_ + mock_extra_wired + (size_t) dev_alloc_bytes_;
        return mock_non_cache_metal + metal_cache_bytes_;
    }
    void alloc_caches() override {}
    void load_geometry() override {}
    void load_layer(int) override {}
    size_t recurrent_floats() const override { return 0; }
    size_t card_row_bytes() const override { return 0; }
    void save_card_rows(int64_t, int64_t, uint8_t*) override {}
    void load_card_rows(const uint8_t*, int64_t, int64_t, int64_t, int64_t) override {}
    void assign_scratch() override {}
    int widest() const override { return 1; }
    int streams() const override { return 1; }
    void layer_head(Layer&, int, int) override {}
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int, int, float*) override {}
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    void save_layer(int, int64_t, uint8_t*) override {}

private:
    std::vector<uint8_t> l0_backing_;
    std::vector<uint8_t> l1_backing_;
};

void test_metal_temp_stage_reclaim_and_reseed() {
    constexpr size_t KiB = size_t(1) << 10;
    constexpr size_t MiB = size_t(1) << 20;
    constexpr uint64_t GiB = uint64_t(1) << 30;

    // 1. STRATA_METAL_END_READ_STAGE_FREE lifecycle: release in end_read(), 0 double-count in
    //    post_cache_vram_breakdown(), lazy re-alloc in ensure_stage(), and opt-out / >18 GiB / ahead_slots_ guards.
    {
        MetalEndReadTestEngine eng;
        const size_t st_bytes = 256 * KiB;
        eng.setup_temp_stage_fixture(st_bytes, 16 * GiB, /*env_mode=*/-1);
        require(eng.stage_temp_enabled(), "16 GiB balanced Metal auto-enables temp stage_");
        eng.mock_total_ram = 18 * GiB;
        require(eng.stage_temp_enabled(), "18 GiB (<= 16 GB tier max) auto-enables temp stage_");
        eng.mock_total_ram = 16 * GiB;
        require(eng.end_read_unclamp_enabled(), "16 GiB balanced Metal auto-enables end-read unclamp");
        eng.mock_total_ram = 24 * GiB;
        require(!eng.end_read_unclamp_enabled(), "24 GiB (> 18 GiB whitelist) defaults end-read unclamp OFF");
        eng.set_unclamp_env(1);
        require(eng.end_read_unclamp_enabled(), "STRATA_METAL_END_READ_UNCLAMP=1 opts in on > 18 GiB");
        eng.set_unclamp_env(0);
        eng.mock_total_ram = 16 * GiB;
        require(!eng.end_read_unclamp_enabled(), "STRATA_METAL_END_READ_UNCLAMP=0 rolls back on 16 GiB");
        eng.set_unclamp_env(-1);

        // Before initial ensure_stage(): post_cache_vram_breakdown() still reserves stage_narrow_.
        require(eng.stage_ptr() == nullptr && !eng.stage_temp_released(), "initial stage_ is null and not released");
        require(eng.post_cache_vram_breakdown().stage == st_bytes + 256 + strata::poly::kTail,
                "pre-load post_cache_vram_breakdown must reserve stage_narrow_");

        // Allocate stage_ (like load()), verify tracked in dev_allocs_ and breakdown.stage == 0.
        eng.call_ensure_stage();
        uint8_t* first_ptr = eng.stage_ptr();
        require(first_ptr != nullptr && !eng.stage_temp_released(), "ensure_stage allocates stage_");
        require(eng.is_dev_tracked(first_ptr), "stage_ must be tracked in dev_allocs_/dev_alloc_sizes_");
        require(eng.post_cache_vram_breakdown().stage == 0, "allocated stage_ must not be double-counted");

        // Release in end_read(): removed from dev_allocs_, stage_==nullptr, AND breakdown.stage MUST stay 0!
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "end_read must release temp stage_ on 16 GiB");
        require(!eng.is_dev_tracked(first_ptr), "released stage_ must be removed from dev_allocs_ and dev_alloc_sizes_");
        require(eng.post_cache_vram_breakdown().stage == 0,
                "post_cache_vram_breakdown().stage must be 0 when stage_ is intentionally released for Decode");

        // Verify metal_compute_target_cache_bytes() does NOT deduct stage_narrow_ after release!
        const size_t target_released = eng.test_compute_target(/*for_runtime_mind=*/false);
        // Re-allocate lazily on Turn 2 prefill via ensure_stage().
        eng.call_ensure_stage();
        uint8_t* second_ptr = eng.stage_ptr();
        require(second_ptr != nullptr && !eng.stage_temp_released(), "Turn 2 ensure_stage re-allocates stage_");
        require(eng.is_dev_tracked(second_ptr), "re-allocated stage_ must be tracked in dev_allocs_");
        const size_t target_allocated = eng.test_compute_target(/*for_runtime_mind=*/false);
        require(target_released >= target_allocated,
                "target cache bytes after temp stage_ release must never be lower due to stage double-counting");

        // STRATA_METAL_END_READ_STAGE_FREE=0 keeps stage_ resident across end_read().
        eng.set_stage_temp_env(0);
        require(!eng.stage_temp_enabled(), "STRATA_METAL_END_READ_STAGE_FREE=0 must disable temp stage_");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr && !eng.stage_temp_released(),
                "STRATA_METAL_END_READ_STAGE_FREE=0 must keep stage_ resident");

        // > 18 GiB (including 24 GiB and 36 GiB) keeps stage_ resident by default (-1), and releases when opted in (1).
        eng.mock_total_ram = 24 * GiB;
        eng.set_stage_temp_env(-1);
        require(!eng.stage_temp_enabled(), "24 GiB (> 18 GiB whitelist) must keep stage_ resident by default");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "24 GiB default must not release stage_");

        eng.mock_total_ram = 36 * GiB;
        require(!eng.stage_temp_enabled(), "36 GiB must keep stage_ resident by default");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "36 GiB default must not release stage_");

        eng.set_stage_temp_env(1);
        require(eng.stage_temp_enabled(), "STRATA_METAL_END_READ_STAGE_FREE=1 opts in on > 18 GiB");
        // ahead_slots_ > 0 must block temp release even when env=1!
        eng.set_ahead_slots(4);
        require(!eng.stage_temp_enabled(), "ahead_slots_ > 0 must block temp stage_ release");
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == second_ptr, "ahead_slots_ > 0 must never null stage_");
        eng.set_ahead_slots(0);
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(),
                "explicit STRATA_METAL_END_READ_STAGE_FREE=1 releases stage_ when ahead_slots_==0");
    }

    // 1b. Proactive headroom check in ensure_stage(): when cur + need > small_cap on 16 GiB with
    //     metal_stage_temp_released_ == true, ensure_stage() shrinks slabs BEFORE dmalloc without recursing.
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        require(eng.slab_count() == 2 && eng.cached_experts() == 4, "two slabs populated before proactive check");
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before Turn 2");

        const size_t cap = eng.small_ram_cap();
        require(cap != SIZE_MAX, "16 GiB must have finite small_ram_cap()");
        // Set mock_non_cache_metal so cur + stage_need exceeds small_cap by ~1 slab.
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = cap - eng.cache_bytes() - 64 * KiB;
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "ensure_stage() re-allocates stage_ cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink expert slabs when cur + need > small_cap");
    }

    // 1c. Proactive headroom check in ensure_stage() accounts for metal_host_footprint_bytes() AND
    //     metal_external_reserve_bytes() even when cur + need <= small_cap!
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before 1c check");

        const size_t cap = eng.small_ram_cap();
        const size_t host_own = 512 * MiB;
        const size_t ext_res = 256 * MiB;
        eng.set_host_pool_bytes(host_own);
        eng.set_external_reserve_mib(/*asked_mib=*/256, /*vram_res_mib=*/512);  // ext_res = 256 MiB
        eng.use_real_alloc_delta = false;
        // cur + need is well below small_cap (by ~768 MiB - stage), yet cur + host_own + need > small_cap - ext_res!
        eng.mock_non_cache_metal = cap - ext_res - host_own - eng.cache_bytes() - 64 * KiB;
        const size_t cur = eng.mock_non_cache_metal + eng.cache_bytes();
        require(cur + st_bytes + 256 + strata::poly::kTail <= cap,
                "precondition: cur + need must be <= raw small_cap");
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "1c ensure_stage() re-allocates cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink when cur + host_own + need > small_cap - ext_res");
    }

    // 1d. Proactive headroom check in ensure_stage() enforces opt_.max_vram_mib even on > 24 GiB (small_cap==SIZE_MAX).
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 36 * GiB;
        eng.set_stage_temp_env(1);
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});
        eng.populate_slab(0, {2, 3});
        const size_t st_bytes = 256 * KiB;
        eng.set_stage_sizes(st_bytes);
        eng.call_ensure_stage();
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr && eng.stage_temp_released(), "temp stage_ released before 1d check");
        require(eng.small_ram_cap() == SIZE_MAX, "36 GiB must have SIZE_MAX small_ram_cap()");

        const int vram_cap_mib = 4096;
        const size_t vram_cap = size_t(vram_cap_mib) << 20;
        eng.set_max_vram_mib(vram_cap_mib);
        eng.use_real_alloc_delta = false;
        eng.mock_non_cache_metal = vram_cap - eng.cache_bytes() - 64 * KiB;
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr && !eng.stage_temp_released(), "1d ensure_stage() re-allocates cleanly");
        require(eng.slab_count() < 2 && eng.cached_experts() < 4,
                "ensure_stage() must proactively shrink when cur + need > max_vram_mib");
    }

    // 2. end_read(allow_refill) unclamped safe reclaim + allow_refill=false skip (cancel / BYIELD).
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/false);
        eng.populate_slab(0, {0, 1});  // 2 of 6 experts resident
        eng.set_stage_sizes(64 * KiB);
        eng.call_ensure_stage();
        require(eng.stage_ptr() != nullptr, "stage_ allocated before cancel test");

        // (a) Cancel / BYIELD (allow_refill=false): releases temp stage_, MUST NOT grow expert cache!
        eng.set_prompt_shrink(/*active=*/true, size_t(2157) * MiB);
        eng.end_read(/*allow_refill=*/false);
        require(eng.stage_ptr() == nullptr, "end_read(false) must still release temp stage_");
        require(eng.cached_experts() == 2, "end_read(false) must NEVER stall on SSD expert reload");

        // (b) Normal completion (allow_refill=true): shrunk_during_prompt (2157 MiB) > freed_prompt (~64 KiB)
        //     reclaims all 4 remaining experts cleanly up to unclamped safe target!
        eng.call_ensure_stage();
        eng.set_prompt_shrink(/*active=*/true, size_t(2157) * MiB);
        eng.end_read(/*allow_refill=*/true);
        require(eng.stage_ptr() == nullptr, "end_read(true) releases temp stage_");
        require(eng.cached_experts() == 6,
                "end_read(true) must grow back up to unclamped safe target after mid-prefill shrink");
    }

    // 3. Post-prefill hot-expert warm-reseed: trade-class matching, draft boost, 2.0x hysteresis,
    //    0 new VRAM slabs, prompt_use_ isolation, pread failure preservation, rollback & max cap.
    {
        MetalEndReadTestEngine eng;
        eng.mock_total_ram = 16 * GiB;
        eng.setup_reclaim_and_reseed_layers(/*with_draft=*/true);
        // Layer 0 (trade 0): 0,1,2 resident; 3,4,5 cold.
        // Layer 1 (draft, trade 1, boost=4.0x): 0,1 resident; 2,3,4,5 cold.
        eng.populate_slab(0, {0, 1, 2});
        eng.populate_slab(1, {0, 1});
        // STRATA_METAL_END_READ_RESEED is strictly opt-in: default OFF on ALL hardware tiers (16/18/24/36 GiB);
        // explicit =1 enables, =0 disables.
        eng.set_reseed_env(-1);
        eng.mock_total_ram = 16 * GiB;
        require(!eng.end_read_reseed_enabled(), "16 GiB balanced Metal must default end-read warm-reseed OFF");
        eng.mock_total_ram = 18 * GiB;
        require(!eng.end_read_reseed_enabled(), "18 GiB must default end-read warm-reseed OFF");
        eng.mock_total_ram = 24 * GiB;
        require(!eng.end_read_reseed_enabled(), "24 GiB must default end-read warm-reseed OFF");
        eng.mock_total_ram = 36 * GiB;
        require(!eng.end_read_reseed_enabled(), "36 GiB must default end-read warm-reseed OFF");
        eng.set_reseed_env(0);
        eng.mock_total_ram = 16 * GiB;
        require(!eng.end_read_reseed_enabled(), "STRATA_METAL_END_READ_RESEED=0 must disable warm-reseed");
        // Verify default (-1) performs 0 swaps E2E on 16 GiB even with a hot 4096-row prompt.
        eng.set_reseed_env(-1);
        eng.set_end_read_prompt(4096, 0, 0, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 3, 80.f, 0.f);
        eng.end_read(/*allow_refill=*/true);
        require(eng.reseed_swaps_total() == 0 && eng.layer_mut(0).slot[3] == nullptr,
                "default unset STRATA_METAL_END_READ_RESEED must perform 0 warm-reseed swaps on 16 GiB");
        // Explicit opt-in (=1) enables on both 16 GiB and > 18 GiB.
        eng.set_reseed_env(1);
        eng.mock_total_ram = 24 * GiB;
        require(eng.end_read_reseed_enabled(), "STRATA_METAL_END_READ_RESEED=1 opts in on 24 GiB");
        eng.mock_total_ram = 16 * GiB;
        require(eng.end_read_reseed_enabled(), "STRATA_METAL_END_READ_RESEED=1 opts in on 16 GiB");
        uint8_t* const orig_l0_e0 = eng.layer_mut(0).slot[0];
        uint8_t* const orig_l0_e1 = eng.layer_mut(0).slot[1];
        uint8_t* const orig_l1_e0 = eng.layer_mut(1).slot[0];
        const size_t slabs0 = eng.slab_count();
        const size_t bytes0 = eng.cache_bytes();
        const int cached0 = eng.cached_experts();

        // Layer 0 scores: res e0=0, e1=10, e2=100; non-res e3=80 (> 0*2 -> swap e0), e4=20 (== 10*2 -> no swap), e5=5 (no swap).
        eng.set_end_read_prompt(4096, 0, 0, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 1, 10.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 2, 100.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 3, 80.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 4, 20.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 5, 5.f, 0.f);

        // Layer 1 (draft boost 4.0x): res e0=(0 + 0.5*4)*4=8, e1=20*4=80;
        // non-res e3=50*4=200 (> 8*2 -> swap e0), e2=40*4=160 (== 80*2 -> exact 2.0x boundary, protected!).
        eng.set_end_read_prompt(4096, 1, 0, 0.f, 4.f);
        eng.set_end_read_prompt(4096, 1, 1, 20.f, 0.f);
        eng.set_end_read_prompt(4096, 1, 2, 40.f, 0.f);
        eng.set_end_read_prompt(4096, 1, 3, 50.f, 0.f);

        eng.clear_slots_dirty();
        eng.end_read(/*allow_refill=*/true);

        require(eng.slab_count() == slabs0 && eng.cache_bytes() == bytes0 && eng.cached_experts() == cached0,
                "warm-reseed must be strictly in-place (0 new VRAM slabs/bytes)");
        require(eng.reseed_swaps_total() == 2, "expected exactly 2 warm-reseed swaps (L0 e3->e0, L1 e3->e0)");
        require(eng.slots_dirty(), "warm-reseed must mark slots_table_dirty_");
        require(eng.end_read_rows() == 0, "warm-reseed must clear end_read_prompt_rows_");
        // Verify pool_reseed()'s own prompt_use_ and prompt_rows_ were NOT touched!
        require(eng.pool_prompt_rows() == 4096, "warm-reseed must not disturb pool_reseed() prompt_rows_");
        for (float v : eng.pool_prompt_use()) {
            require(v == 77.f, "warm-reseed must not disturb pool_reseed() prompt_use_");
        }
        // Verify exact in-place slot handoff and payload bytes.
        require(eng.layer_mut(0).slot[3] == orig_l0_e0 && eng.layer_mut(0).slot[0] == nullptr,
                "L0 expert 3 must inherit L0 expert 0's exact VRAM slot");
        require(eng.layer_mut(0).slot[1] == orig_l0_e1 && eng.layer_mut(0).slot[4] == nullptr,
                "L0 expert 1 must be protected by strict > 2.0x hysteresis (20 <= 10*2)");
        require(eng.layer_mut(1).slot[3] == orig_l1_e0 && eng.layer_mut(1).slot[0] == nullptr,
                "draft L1 expert 3 must inherit L1 expert 0's exact VRAM slot");
        require(eng.layer_mut(1).slot[1] != nullptr && eng.layer_mut(1).slot[2] == nullptr,
                "draft L1 expert 1 must be protected by strict > 2.0x hysteresis (160 <= 80*2)");

        const uint8_t* hv0 = static_cast<const uint8_t*>(strata::gpu::host_view(eng.layer_mut(0).slot[3]));
        require(hv0 != nullptr && hv0[0] == 0x13 && hv0[4096] == 0x33 && hv0[8192] == 0x53,
                "L0 expert 3 gate/up/down bytes must be copied cleanly into slab slot");
        const uint8_t* hv1 = static_cast<const uint8_t*>(strata::gpu::host_view(eng.layer_mut(1).slot[3]));
        require(hv1 != nullptr && hv1[0] == 0x73 && hv1[8192] == 0x93 && hv1[16384] == 0xB3,
                "L1 expert 3 gate/up/down bytes must be copied cleanly into slab slot");
        // Verify recent_ hysteresis bump so Turn-2 follow() does not immediately bounce evicted experts back in.
        require(eng.recent_of(0, 3) >= eng.recent_of(0, 0) + 1.0f,
                "warm-reseed must set recent_[in] >= recent_[out] + 1.0f for L0 swap");
        require(eng.recent_of(1, 3) >= eng.recent_of(1, 0) + 1.0f,
                "warm-reseed must set recent_[in] >= recent_[out] + 1.0f for draft L1 swap (5.0 >= 4.0 + 1.0)");

        // (3b) pread failure preservation: broken FileView must keep old resident slot & bytes 100% untouched!
        eng.add_broken_file_view(eng.l0_backing_ptr(), eng.l0_backing_bytes());
        std::vector<uint8_t> saved_e1(16384);
        std::memcpy(saved_e1.data(), strata::gpu::host_view(orig_l0_e1), saved_e1.size());
        eng.set_end_read_prompt(4096, 0, 1, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 4, 500.f, 0.f);
        eng.end_read(/*allow_refill=*/true);
        require(eng.reseed_swaps_total() == 2, "failed pread must not count as applied swap");
        require(eng.layer_mut(0).slot[1] == orig_l0_e1 && eng.layer_mut(0).slot[4] == nullptr,
                "failed pread must leave old resident slot pointer intact");
        require(std::memcmp(saved_e1.data(), strata::gpu::host_view(orig_l0_e1), saved_e1.size()) == 0,
                "failed pread must leave old resident slot bytes completely untouched");
        eng.clear_file_views();

        // (3c) STRATA_METAL_END_READ_RESEED=0 rollback skips completely.
        eng.set_reseed_env(0);
        eng.set_end_read_prompt(4096, 0, 1, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 4, 500.f, 0.f);
        eng.end_read(/*allow_refill=*/true);
        require(eng.reseed_swaps_total() == 2 && eng.layer_mut(0).slot[4] == nullptr,
                "STRATA_METAL_END_READ_RESEED=0 must disable warm-reseed");

        // (3d) STRATA_METAL_END_READ_RESEED_MAX=1 caps replacements to 1 even with 2 eligible pairs,
        //      and draft_cache_boost (4.0x) lets draft L1 e2 (raw 40 -> boosted 160) beat trunk L0 e5 (raw 100)!
        eng.set_reseed_env(1);
        eng.set_reseed_max(1);
        eng.set_end_read_prompt(4096, 0, 1, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 2, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 0, 5, 100.f, 0.f);
        eng.set_end_read_prompt(4096, 1, 1, 0.f, 0.f);
        eng.set_end_read_prompt(4096, 1, 2, 40.f, 0.f);  // boosted 40 * 4 = 160 > trunk 100!
        eng.end_read(/*allow_refill=*/true);
        require(eng.reseed_swaps_total() == 3, "STRATA_METAL_END_READ_RESEED_MAX=1 must apply exactly 1 swap");
        require(eng.layer_mut(1).slot[2] != nullptr && eng.layer_mut(0).slot[5] == nullptr,
                "max=1 with draft_cache_boost=4.0x must pick boosted draft L1 e2 over trunk L0 e5");
    }

    // 4. DqStore release helper tier gate + end_read() lease safety + deferred MMQ Turn-2 cycle / capture guard.
    {
        namespace md = strata::poly::metal_detail;
        struct OverrideGuard {
            ~OverrideGuard() {
                md::set_dq_store_release_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
            }
        } ov_guard;

        md::MetalHwTopo topo = md::hw_topo();
        const bool legacy_955 = strata::poly::metal_moe_mpp_a10_mode() >= 3 ||
                                md::dense_i8_splitk_small_n_enabled() ||
                                strata::poly::metal_gr_prefill_i8_enabled();

        md::set_dq_store_release_for_test(-1);
        topo.host_ram_bytes = 16 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        require(md::dq_store_release_on_end_read_enabled(), "16 GiB defaults dq_store_release ON");

        topo.host_ram_bytes = 18 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        require(md::dq_store_release_on_end_read_enabled(), "18 GiB defaults dq_store_release ON");

        topo.host_ram_bytes = 24 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        require(md::dq_store_release_on_end_read_enabled() == legacy_955,
                "24 GiB unset preserves #955 dq_store_release condition");

        md::set_dq_store_release_for_test(1);
        require(md::dq_store_release_on_end_read_enabled(), "override=1 enables dq_store_release on 24 GiB");

        topo.host_ram_bytes = 16 * GiB;
        md::set_hw_topo_override_for_test(&topo);
        md::set_dq_store_release_for_test(0);
        require(!md::dq_store_release_on_end_read_enabled(), "override=0 disables dq_store_release on 16 GiB");

        // Verify active RAII lease blocks end_read() release and unleased end_read() releases cleanly.
        md::set_dq_store_release_for_test(1);
        MetalEndReadTestEngine eng;
        eng.setup_temp_stage_fixture(256 * KiB, 16 * GiB, /*env_mode=*/0);
        md::DqStoreLease lease = md::dq_store_ensure_leased(2 * MiB, eng.stream_ptr());
        require(static_cast<bool>(lease) && md::dq_store_cap_bytes() >= 2 * MiB,
                "dq_store_ensure_leased allocates DqStore");
        eng.end_read(/*allow_refill=*/false);
        require(md::dq_store_cap_bytes() >= 2 * MiB, "active DqStoreLease must block end_read() release");
        lease.reset();
        eng.end_read(/*allow_refill=*/false);
        require(md::dq_store_cap_bytes() == 0 && md::dq_store_retired_bytes() == 0,
                "unleased end_read() must release DqStore");

        // Verify deferred MMQ materialize -> end_read() release -> Turn-2 re-materialize -> capture pin guard.
        eng.setup_deferred_mmq_fixture(64 * KiB);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr,
                "deferred MMQ fixture starts unmaterialized");
        eng.call_ensure_deferred_mmq();
        void* mmq_p1 = eng.deferred_mmq_base();
        require(!eng.deferred_mmq_flag() && mmq_p1 != nullptr && eng.deferred_mmq_ptrs_populated(),
                "Turn-1 ensure_metal_moe_mmq_buffers() materializes and populates pointers");
        require(eng.is_dev_tracked(mmq_p1), "materialized deferred MMQ base must be tracked");

        eng.end_read(/*allow_refill=*/false);
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.deferred_mmq_ptrs_cleared(),
                "end_read() releases uncaptured deferred MMQ and resets deferred flag/pointers");
        require(!eng.is_dev_tracked(mmq_p1), "released deferred MMQ base must be untracked");

        eng.call_ensure_deferred_mmq();
        void* mmq_p2 = eng.deferred_mmq_base();
        require(!eng.deferred_mmq_flag() && mmq_p2 != nullptr && eng.deferred_mmq_ptrs_populated(),
                "Turn-2 ensure_metal_moe_mmq_buffers() re-materializes cleanly");
        eng.set_deferred_mmq_captured(true);
        eng.end_read(/*allow_refill=*/false);
        require(!eng.deferred_mmq_flag() && eng.deferred_mmq_base() == mmq_p2 && eng.deferred_mmq_ptrs_populated(),
                "captured deferred MMQ must stay resident across end_read()");
        eng.set_deferred_mmq_captured(false);
        eng.call_release_deferred_mmq();
        require(eng.deferred_mmq_flag() && eng.deferred_mmq_base() == nullptr && eng.deferred_mmq_ptrs_cleared(),
                "uncaptured release_metal_moe_mmq_buffers() frees deferred MMQ after clearing capture flag");
    }

    std::printf("  [PASS] test_metal_temp_stage_reclaim_and_reseed\n");
}
#endif

}  // namespace

int main() {
    PrefillTestEngine eng;

    // 1. prefill_bias_active & --prefill-cache-bias-max 0 (unlimited)
    eng.set_opts(0.f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(64);
    require(!eng.test_pbias_active(64), "pbias off by default");

    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias active for 64 <= 256");
    require(!eng.test_pbias_active(1), "pbias inactive for n=1");
    require(!eng.test_pbias_active(16), "pbias inactive for n=16");
#if defined(STRATA_GPU_METAL)
    require(eng.test_pbias_active(17), "Metal pbias active at n=17");
    require(eng.test_pbias_active(26), "Metal pbias active at n=26");
    require(eng.test_pbias_active(31), "Metal pbias active at n=31");
#else
    require(!eng.test_pbias_active(31), "non-Metal pbias inactive below kStageRows");
#endif
    require(eng.test_pbias_active(32), "pbias active at kStageRows=32");
    eng.set_prefill_request_tokens(256);
    require(eng.test_pbias_active(256), "pbias active at scope == max");
    eng.set_prefill_request_tokens(257);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == max + 1");
    eng.set_opts(1.0f, 4096, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(4096);
    require(eng.test_pbias_active(256), "pbias active at scope == 4096 with max=4096");
    eng.set_prefill_request_tokens(4097);
    require(!eng.test_pbias_active(256), "pbias inactive at scope == 4097 with max=4096");
    eng.set_prefill_request_tokens(12000);
    require(!eng.test_pbias_active(26), "chunked long prompt (n=26) must deactivate pbias");
    require(!eng.test_pbias_active(32), "chunked long prompt (n=32) must deactivate pbias");
    require(!eng.test_pbias_active(64), "chunked long prompt (n=64) must deactivate pbias");
    eng.set_opts(1.0f, 256, 0.f, -1.f, false);
    eng.set_prefill_request_tokens(300);
    require(!eng.test_pbias_active(64), "pbias inactive for 300 > 256");
    eng.set_opts(1.0f, 0, 0.f, -1.f, false);
    require(eng.test_pbias_active(64), "pbias_max == 0 must allow unlimited unread tokens");
    eng.set_all_cached(true);
    require(!eng.test_pbias_active(64), "pbias inactive when all_cached");
    eng.set_all_cached(false);
    eng.set_block_pass(true);
    require(!eng.test_pbias_active(64), "pbias inactive in block_pass");
    eng.set_block_pass(false);
    eng.set_in_step(true);
    require(!eng.test_pbias_active(64), "pbias inactive in_step");
    eng.set_in_step(false);

    // 2. route_prefill_cached keeps weights unbiased
    {
        const float scores[8] = {1.0f, 1.0f, 2.0f, 1.5f, 0.2f, 0.1f, 0.0f, -0.5f};
        int ids[4] = {};
        float w[4] = {};
        eng.test_route_pbias(scores, 4.0f, ids, w);
        require((ids[0] == 0 && ids[1] == 1) || (ids[0] == 1 && ids[1] == 0),
                "high pbias must pull VRAM experts 0,1 into top picks");
        float sum = 0.f;
        for (int k = 0; k < 4; ++k) sum += w[k];
        require(std::fabs(sum - 1.0f) < 1e-5f, "unbiased weights must sum to 1");
        // Expert 2 has higher raw score (2.0) than expert 0 (1.0), so its unbiased weight must be larger!
        float w0 = 0.f, w2 = 0.f;
        for (int k = 0; k < 4; ++k) {
            if (ids[k] == 0) w0 = w[k];
            if (ids[k] == 2) w2 = w[k];
        }
        require(w2 > w0, "weights must be computed from unbiased scores");
    }

    // 3. effective_prefill_skip_weight + prune_prefill_tail_cold (Top-2 protected, tail_renorm preserves sum)
    eng.set_opts(0.f, 256, 0.10f, -1.f, true);
    require(eng.test_eff_skip(false) == 0.f, "default -1 must not prune when pbias=false");
    require(std::fabs(eng.test_eff_skip(true) - 0.10f) < 1e-6f, "default -1 inherits skip_weight when pbias=true");
    eng.set_opts(0.f, 256, 0.10f, 0.f, true);
    require(eng.test_eff_skip(true) == 0.f, "prefill_skip_weight == 0 disables pruning even with pbias");
    eng.set_opts(0.f, 256, 0.f, 0.15f, true);
    require(std::fabs(eng.test_eff_skip(false) - 0.15f) < 1e-6f, "explicit prefill_skip_weight > 0 applies unconditionally");

    {
        // Token 0: ranks 0,1 are cold (id=2,3) -> Top-2 MUST be protected!
        // rank 2 is VRAM-hot (id=0, w=0.05) -> hot MUST NOT be pruned!
        // rank 3 is cold (id=4, w=0.05 < 0.15) -> MUST be pruned & renormalized!
        int32_t ids[4] = {2, 3, 0, 4};
        float w[4] = {0.50f, 0.40f, 0.05f, 0.05f};
        const int64_t dropped = eng.test_prune(1, ids, w, 0.15f);
        require(dropped == 1, "expected exactly 1 cold tail expert pruned");
        require(ids[0] == 2 && ids[1] == 3 && ids[2] == 0 && ids[3] == -1, "unexpected pruned ids");
        require(w[3] == 0.f, "pruned weight must be 0");
        const float renorm_sum = w[0] + w[1] + w[2];
        require(std::fabs(renorm_sum - 1.0f) < 1e-5f, "tail_renorm must restore weight sum to 1.0");
    }

#if defined(STRATA_GPU_METAL)
    // 4. STRATA_METAL_STAGE_SORT + STRATA_METAL_STAGERS parsing & bit-identical staging
    require(!PrefillTestEngine::test_parse_stage_sort(nullptr), "null stage_sort defaults false");
    require(!PrefillTestEngine::test_parse_stage_sort("0"), "0 stage_sort false");
    require(PrefillTestEngine::test_parse_stage_sort("1"), "1 stage_sort true");
    require(PrefillTestEngine::test_parse_stage_sort("on"), "on stage_sort true");
    bool bad = false;
    try { (void) PrefillTestEngine::test_parse_stage_sort("2"); } catch (const std::runtime_error&) { bad = true; }
    require(bad, "invalid stage_sort must throw");

    require(PrefillTestEngine::test_parse_stagers(nullptr) == 4, "null stagers defaults 4");
    require(PrefillTestEngine::test_parse_stagers("1") == 1, "stagers=1");
    require(PrefillTestEngine::test_parse_stagers("16") == 16, "stagers=16");
    for (const char* bad_s : {"0", "17", "abc", "-1"}) {
        bool threw = false;
        try { (void) PrefillTestEngine::test_parse_stagers(bad_s); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "invalid stagers must throw");
    }
    eng.test_stage_copy_parity();
    {
        PrefillTestEngine fused_eng;
        fused_eng.test_stage_copy_fused_and_coalesced();
    }

#if defined(STRATA_HAS_METAL_SME)
    // 5. Cold-only STRATA_METAL_SME_LONG=1 on top of upstream STRATA_POLY_SME_PREFILL
    {
        const auto def = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, nullptr);
        require(!def.enabled, "SME must stay opt-in (off by default)");
        const auto lng = PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "1");
        require(lng.enabled && lng.auto_mode && lng.long_prefill, "SME_LONG=1 enables cold-only auto_mode on FEAT_SME");
        require(eng.test_sme_eligible(lng, 64, false, true), "SME_LONG=1 eligible on long ahead=true prefill (n >= 64)");
        require(!eng.test_sme_eligible(lng, 32, false, true), "SME_LONG=1 not eligible for n < 64");
        const auto no_hw = PrefillTestEngine::test_parse_sme(nullptr, false, nullptr, nullptr, nullptr, "1");
        require(!no_hw.enabled, "SME_LONG=1 stays off without FEAT_SME");
        const auto kill = PrefillTestEngine::test_parse_sme("0", true, nullptr, nullptr, nullptr, "1");
        require(!kill.enabled, "STRATA_POLY_SME_PREFILL=0 overrides SME_LONG=1");
        bool bad_lng = false;
        try { (void) PrefillTestEngine::test_parse_sme(nullptr, true, nullptr, nullptr, nullptr, "2"); }
        catch (const std::runtime_error&) { bad_lng = true; }
        require(bad_lng, "invalid STRATA_METAL_SME_LONG must throw");
        require(eng.test_select_sme_cold_only() > 0, "cold-only SME_LONG should select cold experts");
    }
#endif
#endif

    test_metal_stage_ring_plan_and_lifecycle();

    // 6. Bias starting at rank zero suppresses stage-ahead and speculative cross-layer prefetch.
    //    Check out-of-range layers and host_pages_dropped_ as well.
    {
        PrefillTestEngine pf_eng;
        pf_eng.set_stage_ahead(256);
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);

        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "384-tok scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(384), "pbias-active single-pack read must not stage ahead");
        require(!pf_eng.test_read_cross_layer_prefetch(384),
                "pbias-active read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "512-tok pack within 1024 scope <= 2048 must activate pbias");
        require(!pf_eng.test_moe_rows_ahead(512),
                "pbias-active multi-pack read must not force ahead via shared_ahead_");
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "pbias-active multi-pack read must skip speculative cross-layer prefetch");

        pf_eng.set_prefill_request_tokens(4096);
        pf_eng.set_shared_ahead(true);
        require(!pf_eng.test_pbias_active(512), "scope 4096 > 2048 must deactivate pbias");
        require(pf_eng.test_moe_rows_ahead(512), "long cold read (> max) must enable ahead + shared_ahead_ reuse");
        require(pf_eng.test_read_cross_layer_prefetch(4096),
                "long cold read (> max) with --prefill-prefetch must enable cross-layer prefetch");

        pf_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_request_tokens(1024);
        require(pf_eng.test_moe_rows_ahead(512), "unbiased multi-pack read must enable ahead");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "unbiased read with --prefill-prefetch must enable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(true);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "host_pages_dropped_ must disable cross-layer prefetch");
        pf_eng.set_host_pages_dropped(false);
        pf_eng.set_prefill_prefetch(false);
        require(!pf_eng.test_read_cross_layer_prefetch(1024),
                "--prefill-prefetch off must disable cross-layer prefetch");

        // Bounds & guard checks for prefetch_layer_cold_experts().
        pf_eng.set_prefill_prefetch(true);
        pf_eng.call_prefetch_layer(-1);
        pf_eng.call_prefetch_layer(0);
        pf_eng.call_prefetch_layer(1);
        pf_eng.call_prefetch_layer(999);
        pf_eng.set_host_pages_dropped(true);
        pf_eng.call_prefetch_layer(0);
        pf_eng.set_host_pages_dropped(false);

        // When --cache-bias-from-rank > 0 (e.g. Qwen4 Top-2 unbiased), pbias stays active on warm turns
        // while still keeping moe_rows_ahead() and read_cross_layer_prefetch() enabled.
        pf_eng.set_opts(1.0f, 2048, 0.f, -1.f, false);
        pf_eng.set_prefill_prefetch(true);
        pf_eng.set_cache_bias_from_rank(2);
        pf_eng.set_prefill_request_tokens(384);
        pf_eng.set_shared_ahead(false);
        require(pf_eng.test_pbias_active(384), "cache_bias_from_rank=2 must still activate pbias");
        require(pf_eng.test_moe_rows_ahead(384),
                "cache_bias_from_rank=2 must NOT disable moe_rows_ahead() on warm turns");
        require(pf_eng.test_read_cross_layer_prefetch(384),
                "cache_bias_from_rank=2 must NOT disable read_cross_layer_prefetch() on warm turns");
        pf_eng.set_prefill_request_tokens(1024);
        pf_eng.set_shared_ahead(true);
        require(pf_eng.test_pbias_active(512), "cache_bias_from_rank=2 multi-pack must activate pbias");
        require(pf_eng.test_moe_rows_ahead(512),
                "cache_bias_from_rank=2 multi-pack must keep moe_rows_ahead() enabled");
        require(pf_eng.test_read_cross_layer_prefetch(1024),
                "cache_bias_from_rank=2 multi-pack must keep read_cross_layer_prefetch() enabled");
    }

    // 7. PrefillTestEngine::test_adaptive_swap_trade_cap() opt-in host-RAM swap throttling curve
    {
        constexpr uint64_t MiB = uint64_t(1) << 20;
        require(!strata::poly::Options{}.swap_adaptive, "Options::swap_adaptive must default to false");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(0, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap=0 must return 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(-4, 8192 * MiB, 1024 * MiB, 0) == 0, "base_cap<0 must return 0");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 0) == 8, "nullopt cap with base=64");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, std::nullopt, 1024 * MiB, 0) == 4, "nullopt respects smaller base");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 5) == 3, "nullopt subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 8) == 0, "nullopt saturated at 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, std::nullopt, 1024 * MiB, 12) == 0, "nullopt clamps over-cap");

        const uint64_t f1024 = 1024 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, uint64_t(0), f1024, 0) == 0, "avail=0 < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 512 * MiB, f1024, 0) == 0, "avail=512 MiB < floor -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, f1024, 0) == 0, "avail=floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB, f1024, 0) == 2, "avail==floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB - 1, f1024, 0) == 2, "avail==soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(1, 1500 * MiB, f1024, 0) == 1, "mid respects base_cap=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 1) == 1, "mid subtracts in_flight=1");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 2) == 0, "mid saturates at in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1500 * MiB, f1024, 10) == 0, "mid clamps in_flight>cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, f1024, 0) == 6, "avail==soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f1024, 0) == 6, "avail==soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(4, 2048 * MiB, f1024, 0) == 4, "hi respects base_cap=4");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 2) == 4, "hi subtracts in_flight=2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2048 * MiB, f1024, 6) == 0, "hi saturates at in_flight=6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f1024, 0) == 64, "avail==soft_hi -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 0) == 64, "avail=8 GiB -> base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 10) == 54, "plentiful subtracts in_flight");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, 64) == 0, "plentiful saturates at base_cap");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 8192 * MiB, f1024, -3) == 64, "negative in_flight treated as 0");

        const uint64_t f2560 = 2560 * MiB;
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB - 1, f2560, 0) == 0, "scaled floor-1 -> 0");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, f2560, 0) == 2, "scaled floor -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB - 1, f2560, 0) == 2, "scaled soft_mid-1 -> 2");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 3840 * MiB, f2560, 0) == 6, "scaled soft_mid -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB - 1, f2560, 0) == 6, "scaled soft_hi-1 -> 6");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 5120 * MiB, f2560, 0) == 64, "scaled soft_hi -> base_cap");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1024 * MiB - 1, 0, 0) == 0, "min_free=0 enforces 1024 MiB floor");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 1792 * MiB, 0, 0) == 6, "min_free=0 enforces 1792 MiB soft_mid");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, 2560 * MiB, 0, 0) == 64, "min_free=0 enforces 2560 MiB soft_hi");

        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX - 1, UINT64_MAX, 0) == 0, "huge floor saturates cleanly");
        require(PrefillTestEngine::test_adaptive_swap_trade_cap(64, UINT64_MAX, UINT64_MAX, 0) == 64, "huge avail==UINT64_MAX");
    }

    // 8. Universal memory-proportional Metal read_rows cap and cyclic-scan uncached cold-expert staging
    {
        constexpr size_t MiB = size_t(1) << 20;
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t kLegacyRead = size_t(2048) << 20;

        // 8a. compute_metal_read_bytes_cap: auto proportional scaling (Apple9/older: RAM/64; Apple10: RAM/32) + floor/ceiling clamp + explicit overrides
        for (const char* auto_v : {static_cast<const char*>(nullptr), "", "auto", "AUTO", "Auto"}) {
            // Default (is_apple10 = false): Apple9 and older keep total_ram / 64
            require(Engine::compute_metal_read_bytes_cap(auto_v, 0) == kLegacyRead,
                    "auto with unknown total RAM keeps legacy 2048 MiB (Apple9/older)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 2 * GiB) == 64 * MiB,
                    "auto clamps tiny RAM to 64 MiB floor (Apple9/older)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 8 * GiB) == 128 * MiB,
                    "auto on 8 GiB Apple9/older -> 128 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 16 * GiB) == 256 * MiB,
                    "auto on 16 GiB Apple9/older -> 256 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 24 * GiB) == 384 * MiB,
                    "auto on 24 GiB Apple9/older -> 384 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 32 * GiB) == 512 * MiB,
                    "auto on 32 GiB Apple9/older -> 512 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 64 * GiB) == 1024 * MiB,
                    "auto on 64 GiB Apple9/older -> 1024 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 128 * GiB) == kLegacyRead,
                    "auto on 128 GiB Apple9/older -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 256 * GiB) == kLegacyRead,
                    "auto on 256 GiB Apple9/older clamps to 2048 MiB");

            // Apple10 (is_apple10 = true): widens auto cap to total_ram / 32
            require(Engine::compute_metal_read_bytes_cap(auto_v, 0, kLegacyRead, true) == kLegacyRead,
                    "auto with unknown total RAM keeps legacy 2048 MiB (Apple10)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 2 * GiB, kLegacyRead, true) == 64 * MiB,
                    "auto clamps tiny RAM to 64 MiB floor (Apple10)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 8 * GiB, kLegacyRead, true) == 256 * MiB,
                    "auto on 8 GiB Apple10 -> 256 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 16 * GiB, kLegacyRead, true) == 512 * MiB,
                    "auto on 16 GiB Apple10 -> 512 MiB (16K Qwen4 Layer-Outer)");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 24 * GiB, kLegacyRead, true) == 768 * MiB,
                    "auto on 24 GiB Apple10 -> 768 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 32 * GiB, kLegacyRead, true) == 1024 * MiB,
                    "auto on 32 GiB Apple10 -> 1024 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 64 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 64 GiB Apple10 -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 128 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 128 GiB Apple10 -> 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap(auto_v, 256 * GiB, kLegacyRead, true) == kLegacyRead,
                    "auto on 256 GiB Apple10 clamps to 2048 MiB");
        }
        for (bool apple10 : {false, true}) {
            require(Engine::compute_metal_read_bytes_cap("0", 16 * GiB, kLegacyRead, apple10) == kLegacyRead,
                    "STRATA_METAL_MAX_READ_MIB=0 rolls back to full 2048 MiB");
            require(Engine::compute_metal_read_bytes_cap("64", 16 * GiB, kLegacyRead, apple10) == 64 * MiB,
                    "explicit 64 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("128", 64 * GiB, kLegacyRead, apple10) == 128 * MiB,
                    "explicit 128 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("256", 16 * GiB, kLegacyRead, apple10) == 256 * MiB,
                    "explicit 256 MiB cap rolls back 16 GiB to 8K");
            require(Engine::compute_metal_read_bytes_cap("512", 16 * GiB, kLegacyRead, apple10) == 512 * MiB,
                    "explicit 512 MiB cap");
            require(Engine::compute_metal_read_bytes_cap("1024", 16 * GiB, kLegacyRead, apple10) == 1024 * MiB,
                    "explicit 1024 MiB cap enables 32K FP32 Layer-Outer on 16 GiB");
            require(Engine::compute_metal_read_bytes_cap("2048", 16 * GiB, kLegacyRead, apple10) == 2048 * MiB,
                    "explicit 2048 MiB cap");
            for (const char* bad_cap :
                 {"32", "4096", "-1", "abc", "256m", " 128", "+128", "00", "99999999999999999999999"}) {
                bool threw = false;
                try {
                    (void) Engine::compute_metal_read_bytes_cap(bad_cap, 16 * GiB, kLegacyRead, apple10);
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                require(threw, "invalid STRATA_METAL_MAX_READ_MIB must throw std::runtime_error");
            }
        }

        // 8b. compute_read_rows invariants
        const int r_q4_256 = Engine::compute_read_rows(256, 65536, 32768, 256 * MiB);
        require(r_q4_256 == 8192 && r_q4_256 > 256, "4-stream 32 KiB/tok rows=256 under 256 MiB -> 8192 (co_reads ok)");
        require(Engine::compute_read_rows(1024, 65536, 32768, 256 * MiB) == 8192,
                "4-stream 32 KiB/tok rows=1024 under 256 MiB -> 8192");
        require(Engine::compute_read_rows(512, 262144, 32768, 512 * MiB) == 16384,
                "4-stream 32 KiB/tok rows=512 under 512 MiB (16 GiB auto) -> 16384 (2x 8K Layer-Outer)");
        require(Engine::compute_read_rows(512, 262144, 32768, 1024 * MiB) == 32768,
                "4-stream 32 KiB/tok rows=512 under 1024 MiB (opt-in 32K) -> 32768 (4x 8K Layer-Outer)");
        // Single-buffer invariant: when read_rows_ == rows_ (e.g. STRATA_METAL_MAX_READ_MIB=64 with rows=2048),
        // shared_scratch() allocates only one r_ buffer and Engine::read() routes n_marks >= 1 through eval().
        require(Engine::compute_read_rows(2048, 65536, 32768, 64 * MiB) == 2048,
                "STRATA_METAL_MAX_READ_MIB=64 with rows=2048 r_bytes=32768 max_context=65536 -> read_rows == 2048 == rows");
        require(Engine::compute_read_rows(4096, 65536, 32768, 64 * MiB) == 4096,
                "rows=4096 under 64 MiB cap clamps safely to >= rows");
        require(Engine::compute_read_rows(16, 65536, 32768, 256 * MiB) == 16,
                "rows < kStageRows returns rows");
        require(Engine::compute_read_rows(256, 512, 32768, 256 * MiB) == 512,
                "max_context=512 bounds read_rows");
        require(Engine::compute_read_rows(256, 65536, 8192, 256 * MiB) == 32768,
                "1-stream 8 KiB/tok rows=256 under 256 MiB -> 32768");
        require(Engine::compute_read_rows(1024, 65536, 32768, kLegacyRead) == 65536,
                "256 GiB host (2048 MiB cap) preserves 65536 read_rows");
        require(Engine::compute_read_rows(0, 65536, 32768, 256 * MiB) == 1,
                "rows <= 0 returns 1");
        require(Engine::compute_read_rows(256, 0, 32768, 256 * MiB) == 256,
                "max_context <= 0 returns rows");
        require(Engine::compute_read_rows(256, 65536, 0, 256 * MiB) == 256,
                "r_bytes == 0 returns rows");

        // 8c. parse_stage_uncached_env
        require(Engine::parse_stage_uncached_env(nullptr) == -1, "null -> auto (-1)");
        require(Engine::parse_stage_uncached_env("") == -1, "empty -> auto (-1)");
        require(Engine::parse_stage_uncached_env("auto") == -1, "auto -> -1");
        require(Engine::parse_stage_uncached_env("AUTO") == -1, "AUTO -> -1");
        require(Engine::parse_stage_uncached_env("0") == 0, "0 -> 0");
        require(Engine::parse_stage_uncached_env("false") == 0, "false -> 0");
        require(Engine::parse_stage_uncached_env("FALSE") == 0, "FALSE -> 0");
        require(Engine::parse_stage_uncached_env("off") == 0, "off -> 0");
        require(Engine::parse_stage_uncached_env("OFF") == 0, "OFF -> 0");
        require(Engine::parse_stage_uncached_env("1") == 1, "1 -> 1");
        require(Engine::parse_stage_uncached_env("true") == 1, "true -> 1");
        require(Engine::parse_stage_uncached_env("TRUE") == 1, "TRUE -> 1");
        require(Engine::parse_stage_uncached_env("on") == 1, "on -> 1");
        require(Engine::parse_stage_uncached_env("ON") == 1, "ON -> 1");
        for (const char* bad_su : {"2", "-1", "yes", "no", " 1", "auto1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_stage_uncached_env(bad_su);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            require(threw, "invalid STRATA_POLY_STAGE_UNCACHED must throw std::runtime_error");
        }

        // 8d. compute_stage_uncached
        constexpr size_t kHeadroom = size_t(4) << 30;
        constexpr size_t kOutside14G = size_t(14) << 30;
        constexpr size_t kAvail8G = size_t(8) << 30;
        constexpr size_t kAvail32G = size_t(32) << 30;

        // No OS uncached support -> always false even when forced on
        require(!Engine::compute_stage_uncached(1, /*has_nocache=*/false, true, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "!has_nocache must return false even when forced 1");
        // Explicit disable (0) -> always false
        require(!Engine::compute_stage_uncached(0, true, true, false, false, true, kOutside14G, kAvail8G, kHeadroom),
                "mode=0 must disable uncached staging");
        // Explicit force (1) -> true iff !all_cached && outside_bytes > 0 (works on non-Metal too)
        require(Engine::compute_stage_uncached(1, true, /*is_unified_metal=*/false, false, false, false, kOutside14G,
                                               kAvail32G, kHeadroom),
                "mode=1 enables uncached staging whenever !all_cached && outside_bytes > 0");
        require(!Engine::compute_stage_uncached(1, true, true, /*all_cached=*/true, false, false, kOutside14G,
                                                kAvail8G, kHeadroom),
                "mode=1 returns false when all_cached");
        require(!Engine::compute_stage_uncached(1, true, true, false, false, false, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "mode=1 returns false when outside_bytes == 0");
        // Auto (-1) invariants
        require(!Engine::compute_stage_uncached(-1, true, /*is_unified_metal=*/false, false, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false on non-Metal");
        require(!Engine::compute_stage_uncached(-1, true, true, /*all_cached=*/true, false, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when all_cached");
        require(!Engine::compute_stage_uncached(-1, true, true, false, /*lock_experts=*/true, true, kOutside14G,
                                                kAvail8G, kHeadroom),
                "auto returns false when lock_experts");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, true, /*outside_bytes=*/0, kAvail8G,
                                                kHeadroom),
                "auto returns false when outside_bytes == 0");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                kAvail32G, kHeadroom),
                "auto returns false when !has_ram_pool and outside + headroom <= ram_avail");
        require(!Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                                /*ram_avail=*/0, kHeadroom),
                "auto returns false when !has_ram_pool and ram_avail == 0");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/true, kOutside14G,
                                               kAvail32G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and bounded RAM pool active");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, kOutside14G,
                                               kAvail8G, kHeadroom),
                "auto returns true on Metal UMA when !all_cached and outside + headroom > ram_avail");
        require(Engine::compute_stage_uncached(-1, true, true, false, false, /*has_ram_pool=*/false, SIZE_MAX,
                                               kAvail32G, kHeadroom),
                "auto handles outside_bytes == SIZE_MAX without overflow");

        // 8e. read_cross_layer_prefetch gated by stage_uncached_
        PrefillTestEngine su_eng;
        su_eng.set_opts(0.f, 2048, 0.f, -1.f, false);
        su_eng.set_prefill_prefetch(true);
        su_eng.set_host_pages_dropped(false);
        su_eng.set_stage_uncached(false);
        require(su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be true when stage_uncached_ is false");
        su_eng.set_stage_uncached(true);
        require(!su_eng.test_read_cross_layer_prefetch(4096),
                "read_cross_layer_prefetch must be false when stage_uncached_ is true");
        su_eng.call_prefetch_layer(0);

        // 8f. stage_expert_uncached respects stage_uncached_ and kept_
        su_eng.set_kept({0, 1, 0, 0, 0, 0, 0, 0});
        su_eng.set_stage_uncached(false);
        require(!su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=false -> never uncached");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=false -> kept never uncached");
        su_eng.set_stage_uncached(true);
        require(su_eng.test_stage_expert_uncached(0, 0), "stage_uncached=true -> unkept expert uses uncached I/O");
        require(!su_eng.test_stage_expert_uncached(0, 1), "stage_uncached=true -> kept expert stays cached/mapped");

#if defined(STRATA_GPU_METAL)
        // 8g. fit_metal_stage() small-RAM ring sizing prevents n_round=3 cliff when 256K KV shrinks VRAM experts
        {
            MetalCoverBudgetTestEngine eng;
            const size_t iq3_step = 802816;
            const size_t iq3_down = 401408;
            const size_t min_stage = 128 * MiB;
            const size_t cap_fit = 512 * MiB;

            // 16 GiB balanced + ring ON + startup 86/256 cached (cold=170): sizes for n_expert=256 so 256K cold=241..256 stays n_round<=2.
            const size_t got_16g_ring =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, cap_fit);
            const size_t want_256_ring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 256, true, min_stage, cap_fit);
            require(got_16g_ring == want_256_ring,
                    "16 GiB balanced ring fit_metal_stage() must size for n_expert=256");
            const int h_16g =
                Engine::metal_ring_half_for_layer(Engine::metal_ring_half_bytes(got_16g_ring), iq3_step, iq3_down);
            require(2 * h_16g >= 256 && (241 + h_16g - 1) / h_16g <= 2,
                    "16 GiB fit_metal_stage() must keep n_round<=2 even after 256K KV shrinks experts to cold=241..256");

            // 16 GiB with tight metal_stage_fit_cap_ respects safety cap.
            const size_t tight_cap = 220 * MiB;
            const size_t got_16g_cap =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, tight_cap);
            require(got_16g_cap == tight_cap, "16 GiB fit_metal_stage() must obey metal_stage_fit_cap_");

            // 16 GiB with ring OFF preserves cold + 24 headroom (194).
            const size_t got_16g_noring =
                eng.run_fit_metal_stage_case(16 * GiB, 256, 86, iq3_step, iq3_down, false, min_stage, cap_fit);
            const size_t want_194_noring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 194, false, min_stage, cap_fit);
            require(got_16g_noring == want_194_noring,
                    "16 GiB non-ring fit_metal_stage() must preserve cold+24 headroom");

            // 64 GiB (metal_small_ram_cap == SIZE_MAX) preserves startup cold=170 sizing.
            const size_t got_64g_ring =
                eng.run_fit_metal_stage_case(64 * GiB, 256, 86, iq3_step, iq3_down, true, min_stage, cap_fit);
            const size_t want_170_ring =
                Engine::metal_stage_fit_bytes(iq3_step, iq3_down, 170, true, min_stage, cap_fit);
            require(got_64g_ring == want_170_ring,
                    "64 GiB fit_metal_stage() must preserve exact cold sizing");
        }
#endif
    }

    test_metal_cover_budget_shrink();
    test_metal_prepare_prompt_kv();
    test_metal_end_read_reclaim();

    // 9. Engine::parse_metal_basinkv_qsa_prefill_env (default OFF / opt-in on Metal)
    {
        for (const char* off_v :
             {static_cast<const char*>(nullptr), "", "0", "off", "OFF", "false", "False", "FALSE", "no", "NO", "auto",
              "Auto", "AUTO"}) {
            require(!Engine::parse_metal_basinkv_qsa_prefill_env(off_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL unset/empty/0/off/false/no/auto must return false");
        }
        for (const char* on_v : {"1", "on", "ON", "true", "TRUE", "yes", "YES"}) {
            require(Engine::parse_metal_basinkv_qsa_prefill_env(on_v),
                    "STRATA_METAL_BASINKV_QSA_PREFILL 1/on/true/yes must return true");
        }
        for (const char* bad_v : {"2", "maybe", "-1", " 1", "auto1", "on1"}) {
            bool threw = false;
            try {
                (void) Engine::parse_metal_basinkv_qsa_prefill_env(bad_v);
            } catch (const std::runtime_error& ex) {
                threw = std::strstr(ex.what(), "STRATA_METAL_BASINKV_QSA_PREFILL") != nullptr;
            }
            require(threw, "invalid STRATA_METAL_BASINKV_QSA_PREFILL must throw std::runtime_error");
        }
    }

    // 10. Metal moe_rows_agg wider rr_cap headroom policy & Apple10 long-prompt defaults
    {
        constexpr uint64_t GiB = uint64_t(1) << 30;
        constexpr size_t MiB = size_t(1) << 20;
        constexpr size_t kRow32K = 32768;

        // 9a. compute_metal_agg_rr_cap
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 4096,
                "16 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 24 * GiB, 18 * GiB, true, kRow32K) == 4096,
                "24 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB - 1, 24 * GiB, true, kRow32K) == 4096,
                "<32 GiB Mac stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 48 * GiB, false, kRow32K) == 4096,
                "!all_cached stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 32 * GiB, 20 * GiB, true, kRow32K) == 16384,
                "32 GiB all-cached Mac widens rr_cap to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "64 GiB all-cached Mac widens rr_cap to 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 128 * GiB, 80 * GiB, true, kRow32K) == 32768,
                "128 GiB all-cached Mac caps rr_cap at 32768");
        // Headroom throttling with 4 GiB reserve (at 32 KiB/row: 32768 rows = 1 GiB, 16384 = 512 MiB, 8192 = 256 MiB)
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB, true, kRow32K) == 32768,
                "exact 4 GiB reserve + 1 GiB need allows 32768");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 5 * GiB - 1, true, kRow32K) == 16384,
                "just below 5 GiB steps down cleanly from 32768 to 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB, true, kRow32K) == 16384,
                "4 GiB + 512 MiB allows 16384");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 512 * MiB - 1, true, kRow32K) == 8192,
                "below 4 GiB + 512 MiB steps down to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB + 256 * MiB - 1, true, kRow32K) == 4096,
                "below 4 GiB + 256 MiB steps down to base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 4 * GiB, true, kRow32K) == 4096,
                "avail == 4 GiB reserve stays at base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 0, true, kRow32K) == 4096,
                "avail == 0 stays at base_rr_cap");
        // Clamp to win_rows * n_used and safe handling of zero/negative/overflow inputs
        require(Engine::compute_metal_agg_rr_cap(4096, 1024, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 8192,
                "win_rows * n_used < target clamps to 8192");
        require(Engine::compute_metal_agg_rr_cap(4096, 256, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows * n_used <= base_rr_cap returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(0, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "base_rr_cap == 0 clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(-8, 16384, 8, 16 * GiB, 12 * GiB, true, kRow32K) == 1,
                "negative base_rr_cap clamps to 1");
        require(Engine::compute_metal_agg_rr_cap(4096, 0, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "win_rows == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, -1, 8, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "negative win_rows returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 0, 64 * GiB, 40 * GiB, true, kRow32K) == 4096,
                "n_used == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 16384, 8, 64 * GiB, 40 * GiB, true, 0) == 4096,
                "bytes_per_row == 0 returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, 32768, 8, 64 * GiB, 40 * GiB, true, SIZE_MAX) == 4096,
                "huge bytes_per_row avoids overflow and returns base_rr_cap");
        require(Engine::compute_metal_agg_rr_cap(4096, INT_MAX, INT_MAX, 64 * GiB, 40 * GiB, true, kRow32K) == 32768,
                "huge win_rows * n_used avoids overflow and clamps to 32768");

        // 9b. compute_metal_moe_i8_rr_cap
        constexpr size_t kDq64M = size_t(64) << 20;
        {
            const int q4_cap = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 512, 1024);
            require(q4_cap > 4096 && q4_cap < 16384, "2048/512 INT8 cap reserves >= half dq_store plus scales");
            require(size_t(q4_cap) * 2048u + size_t(q4_cap) * 4u + 1024u * 2048u + 1024u * 4u <= kDq64M,
                    "2048/512 INT8 cap fits gu x_i8 + w_gu_one in dq_store");

            // n_ff_exp > n_embd (2048 / 4096 / 8192): down activation row (4096 + k256 scales) bounds cap
            const int wide_ff = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 2048, 4096, 8192);
            require(wide_ff > 4096 && wide_ff <= 8192, "n_ff_exp > n_embd must cap by n_ff_exp, not n_embd");
            const size_t down_x_need = size_t(wide_ff) * 4096u + size_t(wide_ff) * (4096u / 256u) * 4u + 512u;
            const size_t down_w_need = 2048u * 4096u + 2048u * (4096u / 256u) * 4u + 512u;
            require(down_x_need + down_w_need <= kDq64M, "n_ff_exp > n_embd INT8 cap fits down in dq_store");

            // w_one > dq_max / 2 (4096 / 4096 / 8192 -> w_gu_raw = 32 MiB + scales > 32 MiB)
            const int big_w = Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 4096, 8192);
            require(big_w > 4096 && big_w < 8192, "w_one > dq_max/2 must reserve full w_one before sizing x_i8");
            const size_t gu_x_need = size_t(big_w) * 4096u + size_t(big_w) * 4u + 512u;
            const size_t gu_w_need = 8192u * 4096u + 8192u * 4u + 512u;
            require(gu_x_need + gu_w_need <= kDq64M, "w_one > dq_max/2 INT8 cap fits gu x_i8 + 1 expert in dq_store");

            // Expert weight alone exceeds dq_max -> fallback to base_rr_cap
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 4096, 8192, 16384) == 4096,
                    "oversized expert falls back to base_rr_cap");
            // Small wide_rr_cap clamp & invalid inputs
            require(Engine::compute_metal_moe_i8_rr_cap(8192, 4096, kDq64M, 2048, 512, 1024) == 8192,
                    "INT8 cap never exceeds wide_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, 0, 2048, 512, 1024) == 4096,
                    "dq_max == 0 returns base_rr_cap");
            require(Engine::compute_metal_moe_i8_rr_cap(32768, 4096, kDq64M, 0, 512, 1024) == 4096,
                    "n_embd == 0 returns base_rr_cap");
        }

        // 9c. prefer_metal_agg_over_mpp
        require(!Engine::prefer_metal_agg_over_mpp(0, 64 * GiB, true, false, true), "all=0 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(4096, 64 * GiB, true, false, true), "all=4096 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8191, 64 * GiB, true, false, true), "all=8191 -> false");
        require(Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, true), "all=8192 64 GiB Apple10 -> true");
        require(Engine::prefer_metal_agg_over_mpp(32768, 32 * GiB, true, false, true), "all=32768 32 GiB Apple10 -> true");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 24 * GiB, true, false, true), "24 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 32 * GiB - 1, true, false, true), "<32 GiB Apple10 -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, false, false, true), "non-Apple10 (M4) -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, true, true), "explicit STRATA_METAL_MOE_MPP -> false");
        require(!Engine::prefer_metal_agg_over_mpp(8192, 64 * GiB, true, false, false), "autotune=0 disables auto agg switch");

        // 9d. effective_metal_agg_window
        require(Engine::effective_metal_agg_window(8192, true, true, 64 * GiB, true, true) == 8192,
                "explicit env 8192 wins on 64 GiB Apple10");
        require(Engine::effective_metal_agg_window(4096, true, true, 32 * GiB, true, true) == 4096,
                "explicit env 4096 wins on 32 GiB Apple10");
        require(Engine::effective_metal_agg_window(16384, true, false, 16 * GiB, false, false) == 16384,
                "explicit env 16384 wins even when autotune=0");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, true) == 32768,
                "64 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 128 * GiB, true, true) == 32768,
                "128 GiB Apple10 all_cached -> 32768");
        require(Engine::effective_metal_agg_window(8192, false, true, 32 * GiB, true, true) == 16384,
                "32 GiB Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB - 1, true, true) == 16384,
                "64 GiB - 1 Apple10 all_cached -> 16384");
        require(Engine::effective_metal_agg_window(8192, false, true, 24 * GiB, true, true) == 8192,
                "24 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 16 * GiB, true, true) == 8192,
                "16 GiB Apple10 stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, false, 64 * GiB, true, true) == 8192,
                "!all_cached stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, false, true) == 8192,
                "non-Apple10 (M4) stays 8192");
        require(Engine::effective_metal_agg_window(8192, false, true, 64 * GiB, true, false) == 8192,
                "autotune=0 disables auto window upgrade");

        // 9e. default_metal_moe_dq_min_rows
        require(Engine::default_metal_moe_dq_min_rows(0, true, true, 64 * GiB, true, true, 16384) == 0,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=0 always wins");
        require(Engine::default_metal_moe_dq_min_rows(256, true, true, 16 * GiB, false, false, 16384) == 256,
                "explicit STRATA_METAL_MOE_DQ_MIN_ROWS=256 wins even on 16 GiB / autotune=0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB, true, true, 8192) == 128,
                "32 GiB Apple10 all_cached n=8192 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 32768) == 128,
                "64 GiB Apple10 all_cached n=32768 defaults to 128");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 16 * GiB, true, true, 16384) == 0,
                "16 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 24 * GiB, true, true, 16384) == 0,
                "24 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 32 * GiB - 1, true, true, 16384) == 0,
                "<32 GiB Apple10 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, false, 16384) == 0,
                "autotune=0 disables auto moe_dq_min_rows");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, true, true, 8191) == 0,
                "Apple10 all_cached n=8191 stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, false, 64 * GiB, true, true, 16384) == 0,
                "!all_cached stays 0");
        require(Engine::default_metal_moe_dq_min_rows(0, false, true, 64 * GiB, false, true, 16384) == 0,
                "non-Apple10 (M4) stays 0");
    }

    // 11. 32K intermediate room() steps, fused gate+up pool_read, and MTP draft cache boost
    {
        // 11a. room() / room_key() powers of 2 <= 128K, 32K steps 128K..256K, doubling > 256K
        PrefillTestEngine rm_eng;
        struct RoomCase {
            int64_t pos;
            int n;
            int max_ctx;
            int want_key;
            int want_room;
        };
        const RoomCase room_cases[] = {
            {0, 1, 1048576, 0, 1024},
            {1023, 1, 1048576, 0, 1024},
            {1024, 1, 1048576, 1, 2048},
            {65535, 1, 1048576, 6, 65536},
            {131071, 1, 1048576, 7, 131072},
            {131072, 1, 1048576, 8, 163840},
            {163839, 1, 1048576, 8, 163840},
            {163840, 1, 1048576, 9, 196608},
            {196607, 1, 1048576, 9, 196608},
            {199999, 1, 1048576, 10, 229376},   // 200K -> 224K (229,376) instead of 256K
            {229375, 1, 1048576, 10, 229376},
            {229376, 1, 1048576, 11, 262144},
            {262143, 1, 1048576, 11, 262144},
            {262144, 1, 1048576, 12, 524288},
            {524287, 1, 1048576, 12, 524288},
            {524288, 1, 1048576, 13, 1048576},
            {200000, 1, 210000, 10, 210000},    // clamps to opt_.max_context
        };
        int prev_key = -1;
        int prev_room = 0;
        for (size_t i = 0; i < sizeof(room_cases) / sizeof(room_cases[0]); ++i) {
            const RoomCase& c = room_cases[i];
            rm_eng.set_pos_and_max_context(c.pos, c.max_ctx);
            const int k = rm_eng.test_room_key(c.n);
            const int r = rm_eng.test_room(c.n);
            require(k == c.want_key, "room_key() mismatch");
            require(r == c.want_room, "room() mismatch");
            require(k >= 0 && k < 30, "room_key() must stay strictly below BasinKV sentinel 30");
            if (c.max_ctx == 1048576) {
                require(k >= prev_key && r >= prev_room, "room_key() and room() must be monotonic");
                prev_key = k;
                prev_room = r;
            }
        }

        // 11b. Layer::fused_gate_up() & Engine::pool_read() fused/unfused/mixed parity
        rm_eng.test_pool_read_fused_and_unfused_parity();

        // 11c. Embedded MTP draft cache boost and unprofiled draft seed
        rm_eng.set_draft_state(/*draft=*/false, 1.0f, false);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "no draft -> boost 1.0");
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/true);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "explicit --draft-cache-boost 1.0 must be honored");
        rm_eng.set_draft_state(/*draft=*/true, 3.0f, /*explicit=*/true);
        require(rm_eng.test_effective_draft_cache_boost() == 3.0f, "explicit --draft-cache-boost 3.0 must be honored");
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/false, /*expert_cap=*/2);
        require(rm_eng.test_effective_draft_cache_boost() == 1.0f, "STRATA_GPU_EXPERTS pins default boost to 1.0");
#if defined(STRATA_GPU_METAL)
        rm_eng.set_draft_state(/*draft=*/true, 1.0f, /*explicit=*/false, /*expert_cap=*/-1);
        require(rm_eng.test_effective_draft_cache_boost() == 2.0f, "Metal partial-cache draft auto-boosts to 2.0");
#endif
        require(Engine::compute_unprofiled_draft_seed({}) == 0.0, "empty trunk values -> 0 seed");
        require(Engine::compute_unprofiled_draft_seed({0.0, -1.0, NAN}) == 0.0, "non-positive/NaN trunk -> 0 seed");
        require(Engine::compute_unprofiled_draft_seed({10.0, 40.0, 20.0, 30.0}) == 40.0,
                "75th-percentile trunk seed of 4 values");
        require(Engine::compute_unprofiled_draft_seed({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}) == 7.0,
                "75th-percentile trunk seed of 8 values");

        // (a) Explicit draft_cache_boost = 1.0f (or non-Metal default 1.0f) disables both boost and unprofiled seeding.
        constexpr size_t kSlotBytes = 1024;
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/true, 40.0) == 0.0,
                "draft_boost=1.0 must disable unprofiled p75 draft seeding");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/false, /*draft_unprofiled=*/false, 0.0) == 0.0,
                "draft_boost=1.0 must disable prior_.empty() 1e-6 draft seeding");
        require(Engine::compute_draft_candidate_value(100.0, kSlotBytes, 0, /*draft_boost=*/1.0, /*explicit_boost=*/true,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/false, 0.0) ==
                    100.0 / (double) kSlotBytes,
                "draft_boost=1.0 must keep raw used/bytes");

        // (b) Auto Metal boost (draft_boost=2.0, !explicit_boost) with prior_.empty() seeds ONLY kDraftWarmExperts (16),
        //     not all 256 draft experts ahead of trunk experts.
        int auto_empty_seeded = 0;
        for (int e = 0; e < 256; ++e) {
            const double v = Engine::compute_draft_candidate_value(0.0, kSlotBytes, e, /*draft_boost=*/2.0,
                                                                   /*explicit_boost=*/false, /*has_prior=*/false,
                                                                   /*draft_unprofiled=*/false, 0.0);
            if (e < Engine::kDraftWarmExperts) {
                require(v > 0.0, "auto boost with prior_.empty() must seed e < kDraftWarmExperts");
                ++auto_empty_seeded;
            } else {
                require(v == 0.0, "auto boost with prior_.empty() must NOT seed e >= kDraftWarmExperts");
            }
        }
        require(auto_empty_seeded == Engine::kDraftWarmExperts, "expected exactly 16 auto-seeded draft experts");

        // Explicit --draft-cache-boost > 1.0 with prior_.empty() still seeds all draft experts as requested.
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 255, /*draft_boost=*/2.0,
                                                      /*explicit_boost=*/true, /*has_prior=*/false,
                                                      /*draft_unprofiled=*/false, 0.0) > 0.0,
                "explicit draft_cache_boost > 1.0 with prior_.empty() preserves full draft layer tie-breaker");

        // Unprofiled draft with !prior_.empty() under draft_boost > 1.0 seeds only e < kDraftWarmExperts with p75 seed.
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, 0, /*draft_boost=*/2.0, /*explicit_boost=*/false,
                                                      /*has_prior=*/true, /*draft_unprofiled=*/true, 40.0) == 40.0,
                "unprofiled draft e=0 gets trunk p75 seed under draft_boost > 1.0");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, Engine::kDraftWarmExperts - 1,
                                                      /*draft_boost=*/2.0, /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/true, 40.0) == 40.0,
                "unprofiled draft e=15 gets trunk p75 seed under draft_boost > 1.0");
        require(Engine::compute_draft_candidate_value(0.0, kSlotBytes, Engine::kDraftWarmExperts,
                                                      /*draft_boost=*/2.0, /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/true, 40.0) == 0.0,
                "unprofiled draft e=16 gets 0.0");
        // Profiled draft counts multiply by draft_boost cleanly.
        require(Engine::compute_draft_candidate_value(100.0, kSlotBytes, 200, /*draft_boost=*/2.0,
                                                      /*explicit_boost=*/false, /*has_prior=*/true,
                                                      /*draft_unprofiled=*/false, 0.0) == 200.0 / (double) kSlotBytes,
                "profiled draft expert multiplies raw_used by draft_boost");

        // 11d. Async swap ranker prefix monotonicity (Phase 1 + Phase 2 + kOnceCap=16 + draft boost) & miss guards
        rm_eng.test_async_rank_prefix_monotonicity_and_validation();

        // 11e. Simulated step + draft_many / draft + swap_adaptive + follow lifecycle (100% hit rate)
        rm_eng.test_async_rank_step_draft_follow_lifecycle();
    }

#if defined(STRATA_GPU_METAL)
    test_metal_temp_stage_reclaim_and_reseed();
#endif
    std::puts("prefill_ttft_test: ALL PASSED");
    return 0;
}
