#pragma once

namespace strata::poly::detail {

/// Preconditions known at Engine::load_shape() time for concurrent Batch DFlash2,
/// mirroring Qwen4::ro_step_verify_supported() and Qwen4::batch_window_rows_cap().
/// When false, Engine::load_shape() keeps embedded blk.40 loaded for --batch-mtp / --dmtp fallback.
struct BatchDf2LoadConfig {
    bool batch_df2_en = false;
    int opt_batch = 0;
    int max_batch_slots = 16;   ///< DFlash2Drafter::kMaxBatchSlots
    bool split = false;
    bool has_next = false;
    bool has_pass = false;
    bool basinkv = false;
    int kv_ring = 0;
    bool loop_on = false;
    bool gpu_experts = true;
    bool partial_cache_pred = false;
    bool dmtp_configured = false;
};

inline bool batch_df2_configured_for_load(const BatchDf2LoadConfig& c) noexcept {
    if (!c.batch_df2_en || c.opt_batch <= 0) return false;
    if (c.split || c.has_next || c.has_pass) return false;
    if (c.basinkv || c.kv_ring != 0 || c.loop_on) return false;
    if ((c.opt_batch + 1) > c.max_batch_slots) return false;
    if (!c.gpu_experts || c.partial_cache_pred) return false;
    if (c.dmtp_configured) return false;
    return true;
}

}  // namespace strata::poly::detail
