#pragma once
// Adaptive low-jitter prefill-decode interleaving controller for strata-poly --batch.
//
// Opt-in via STRATA_POLY_MIXED_BATCH=1 (default 0 -> byte-identical 512-token piece cap and
// 0.5 * piece_ms decode share). When !all_cached (e.g. 16 GB M4 partial expert cache), this
// controller NEVER shrinks chunks below 512 because every chunk re-reads cold routed experts.
//
// NOTE ON NUMERICAL NON-DETERMINISM:
// Changing prefill chunk boundaries (e.g. 512 vs 64/128/256) changes floating-point reduction
// order across WY-GDN chunk boundaries and MoE/dense GEMM tile shapes, so Room B's logits can
// vary within normal FP rounding tolerance depending on concurrent decode scheduling.
// See engine/metal/poly_tests/prefill_chunk_parity.cpp for verified state/KV/logits bounds.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

struct PrefillSliceConfig {
    bool enabled = false;           // STRATA_POLY_MIXED_BATCH=1 (default 0: opt-in)
    double target_slice_ms = 20.0;  // STRATA_POLY_PREFILL_SLICE_MS (target max prefill slice while decoding)
    int64_t min_chunk = 64;         // STRATA_POLY_PREFILL_MIN_CHUNK (multiple of 64, [64, 512])
    int64_t max_chunk = 512;        // STRATA_POLY_PREFILL_MAX_CHUNK (multiple of 64, [min_chunk, 512])
    double decode_share = 0.5;      // STRATA_POLY_DECODE_SHARE (clamped [0.1, 2.0])

    static int64_t round_down_64(int64_t v) { return (v / 64) * 64; }

    static int64_t clamp_chunk_64(int64_t v, int64_t lo, int64_t hi) {
        if (hi < 64) return std::max<int64_t>(1, hi);
        const int64_t rlo = std::max<int64_t>(64, round_down_64(lo));
        const int64_t rhi = std::max<int64_t>(rlo, round_down_64(hi));
        const int64_t rv = round_down_64(v);
        return std::clamp<int64_t>(rv, rlo, rhi);
    }

    static bool env_truthy(const char* name, bool def_val = false) {
        const char* v = std::getenv(name);
        if (!v || !*v) return def_val;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
            std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
            std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0) {
            return false;
        }
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
               std::strcmp(v, "ON") == 0 || std::strcmp(v, "yes") == 0;
    }

    static PrefillSliceConfig from_env() {
        PrefillSliceConfig c;
        c.enabled = env_truthy("STRATA_POLY_MIXED_BATCH", false);
        if (const char* v = std::getenv("STRATA_POLY_PREFILL_SLICE_MS"); v && *v) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x)) c.target_slice_ms = std::clamp(x, 5.0, 200.0);
        }
        if (const char* v = std::getenv("STRATA_POLY_PREFILL_MIN_CHUNK"); v && *v) {
            char* end = nullptr;
            const long long x = std::strtoll(v, &end, 10);
            if (end != v && x > 0) c.min_chunk = clamp_chunk_64(x, 64, 512);
        }
        if (const char* v = std::getenv("STRATA_POLY_PREFILL_MAX_CHUNK"); v && *v) {
            char* end = nullptr;
            const long long x = std::strtoll(v, &end, 10);
            if (end != v && x > 0) c.max_chunk = clamp_chunk_64(x, c.min_chunk, 512);
        }
        c.min_chunk = clamp_chunk_64(c.min_chunk, 64, 512);
        c.max_chunk = clamp_chunk_64(c.max_chunk, c.min_chunk, 512);
        if (const char* v = std::getenv("STRATA_POLY_DECODE_SHARE"); v && *v) {
            char* end = nullptr;
            const double x = std::strtod(v, &end);
            if (end != v && std::isfinite(x)) c.decode_share = std::clamp(x, 0.1, 2.0);
        }
        return c;
    }
};

class PrefillSliceController {
public:
    static constexpr int64_t kLegacyWritingChunk = 512;

    explicit PrefillSliceController(PrefillSliceConfig cfg = {}) : cfg_(cfg) {
        cfg_.min_chunk = PrefillSliceConfig::clamp_chunk_64(cfg_.min_chunk, 64, 512);
        cfg_.max_chunk = PrefillSliceConfig::clamp_chunk_64(cfg_.max_chunk, cfg_.min_chunk, 512);
        cfg_.target_slice_ms = std::clamp(cfg_.target_slice_ms, 5.0, 200.0);
        cfg_.decode_share = std::clamp(cfg_.decode_share, 0.1, 2.0);
        cur_chunk_ = PrefillSliceConfig::clamp_chunk_64(128, cfg_.min_chunk, cfg_.max_chunk);
    }

    bool enabled() const { return cfg_.enabled; }
    bool active(bool all_cached) const { return cfg_.enabled && all_cached; }
    const PrefillSliceConfig& config() const { return cfg_; }
    double ewma_chunk_ms() const { return ewma_chunk_ms_; }
    int64_t current_chunk() const { return cur_chunk_; }

    // Next piece_max_tokens for Session::generate().
    // Returns 0 when no decode slots are writing (full kPiece * max_rows solo prefill).
    // Returns exact legacy min(max_rows, 512) whenever !enabled or !all_cached.
    int64_t next_chunk(int64_t max_rows, bool writing, bool all_cached) const {
        if (!writing) return 0;
        const int64_t legacy = std::min<int64_t>(max_rows, kLegacyWritingChunk);
        if (!active(all_cached) || max_rows < 64) return legacy;
        const int64_t eff_max = PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.max_chunk), 64, 512);
        const int64_t eff_min = std::min(eff_max, cfg_.min_chunk);
        return PrefillSliceConfig::clamp_chunk_64(cur_chunk_, eff_min, eff_max);
    }

    // Record one completed prefill chunk measurement while decode slots are active.
    void observe_chunk(int64_t chunk_tokens, double piece_ms, int64_t max_rows, bool all_cached) {
        if (!active(all_cached) || max_rows < 64) return;
        const int64_t eff_max = PrefillSliceConfig::clamp_chunk_64(std::min(max_rows, cfg_.max_chunk), 64, 512);
        const int64_t eff_min = std::min(eff_max, cfg_.min_chunk);
        if (chunk_tokens < eff_min || piece_ms <= 0.0 || !std::isfinite(piece_ms)) return;
        // Reject anomalous OS scheduling/swap pauses (>10x target) so one hiccup does not pin chunk to minimum.
        if (piece_ms > 10.0 * cfg_.target_slice_ms) return;

        const double ms_per_tok = piece_ms / static_cast<double>(chunk_tokens);
        if (samples_ == 0) {
            ewma_chunk_ms_ = piece_ms;
            ewma_ms_per_tok_ = ms_per_tok;
        } else {
            // Fast response on latency spikes (alpha=0.5), smoother on normal/fast samples (alpha=0.25).
            const double alpha = piece_ms > cfg_.target_slice_ms ? 0.5 : 0.25;
            ewma_chunk_ms_ = alpha * piece_ms + (1.0 - alpha) * ewma_chunk_ms_;
            ewma_ms_per_tok_ = alpha * ms_per_tok + (1.0 - alpha) * ewma_ms_per_tok_;
        }
        ++samples_;

        int64_t next = PrefillSliceConfig::clamp_chunk_64(cur_chunk_, eff_min, eff_max);
        if (piece_ms > cfg_.target_slice_ms) {
            // Weight-bandwidth floor guard: if shrinking by >=64 already gave <15% latency improvement,
            // further shrinking destroys prefill throughput without meaningfully reducing decode jitter.
            const bool hit_weight_floor =
                has_prev_ && prev_ms_ > cfg_.target_slice_ms && prev_tokens_ > chunk_tokens &&
                ((prev_ms_ - piece_ms) / prev_ms_) < 0.15;
            if (!hit_weight_floor && next > eff_min) {
                const int64_t est = ewma_ms_per_tok_ > 0.0
                    ? PrefillSliceConfig::round_down_64(
                          static_cast<int64_t>(std::floor(cfg_.target_slice_ms / ewma_ms_per_tok_)))
                    : eff_min;
                const int64_t step_down = std::min<int64_t>(next - 64, std::max<int64_t>(eff_min, est));
                next = PrefillSliceConfig::clamp_chunk_64(step_down, eff_min, eff_max);
            }
        } else if (ewma_chunk_ms_ < 0.75 * cfg_.target_slice_ms && piece_ms < 0.80 * cfg_.target_slice_ms) {
            if (next < eff_max) {
                next = PrefillSliceConfig::clamp_chunk_64(next + 64, eff_min, eff_max);
            }
        }

        prev_tokens_ = chunk_tokens;
        prev_ms_ = piece_ms;
        has_prev_ = true;
        cur_chunk_ = next;
    }

    // Decode burst budget inside between().
    double decode_budget_ms(double piece_ms, bool all_cached) const {
        if (!active(all_cached)) return 0.5 * piece_ms;
        return std::min(cfg_.decode_share * piece_ms, cfg_.target_slice_ms);
    }

    // Whether between() should run another decode step() before returning to prefill.
    // When active, guarantees >=1 decode step per prefill chunk boundary so decode never starves.
    bool decode_burst_continue(int steps_done, double elapsed_ms, double piece_ms, bool all_cached) const {
        if (!active(all_cached)) return elapsed_ms < 0.5 * piece_ms;
        if (steps_done == 0) return true;
        return elapsed_ms < decode_budget_ms(piece_ms, all_cached);
    }

    int64_t byield_min_remaining(int64_t piece_lim, bool all_cached) const {
        return active(all_cached) ? std::max<int64_t>(piece_lim, 128) : piece_lim;
    }

private:
    PrefillSliceConfig cfg_;
    int64_t cur_chunk_ = 128;
    double ewma_chunk_ms_ = 0.0;
    double ewma_ms_per_tok_ = 0.0;
    int64_t prev_tokens_ = 0;
    double prev_ms_ = 0.0;
    bool has_prev_ = false;
    uint64_t samples_ = 0;
};

}  // namespace strata::poly
