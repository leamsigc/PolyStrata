// src/poly/grammar.hpp - XGrammar v0.2.9 constrained decoding engine and per-request state for strata-poly.
#pragma once

#include "gguf_vocab.hpp"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::poly {

struct GrammarTrigger {
    int32_t open_id = -1;
    int32_t end_id = -1;
    int32_t tool_open_id = -1;
    int32_t tool_close_id = -1;
    std::vector<int32_t> ban_while_thinking;
};

/// Per-request / per-slot constrained decoding state.
/// Holds zero shared mutable state so multiple slots can run concurrently on Engine::on_threads().
class PolyGrammarState {
public:
    enum class Phase { kActive, kInThinking, kMaybeThinking, kIdle };

    PolyGrammarState(const xgrammar::CompiledGrammar& compiled, int n_vocab,
                     std::shared_ptr<const std::vector<uint8_t>> special_non_stop, const GrammarTrigger& trig);

    PolyGrammarState(const PolyGrammarState&) = delete;
    PolyGrammarState& operator=(const PolyGrammarState&) = delete;
    PolyGrammarState(PolyGrammarState&&) = delete;
    PolyGrammarState& operator=(PolyGrammarState&&) = delete;

    Phase phase() const noexcept { return phase_; }
    bool needs_mask() const noexcept;
    bool active() const noexcept { return phase_ == Phase::kActive; }
    bool in_thinking() const noexcept { return phase_ == Phase::kInThinking; }
    bool tool_mode() const noexcept { return tool_mode_; }
    int32_t trigger_end_id() const noexcept { return trig_.end_id; }
    int32_t trigger_tool_open_id() const noexcept { return trig_.tool_open_id; }
    bool is_terminated() const { return !tool_mode_ && phase_ == Phase::kActive && matcher_.IsTerminated(); }
    bool can_fuse_window(const int32_t* w, int n) const noexcept;

    /// Computes and returns a pointer to the int32 bitmask of length GetBitmaskSize(n_vocab),
    /// or nullptr when all tokens are allowed (no masking required).
    const int32_t* next_bitmask();

    /// Advances the thinking gate and/or XGrammar matcher by one emitted token.
    bool accept(int32_t token_id);

    /// Optimistically checks whether `token_id` is grammar-allowed and, if so, advances state identically
    /// to `accept(token_id)` without computing a full bitmask. Returns false with zero state mutation if disallowed.
    bool try_accept_greedy(int32_t token_id);

    /// Dry-runs speculative draft tokens against the active grammar and rolls back cleanly.
    /// Returns the number of leading drafts that are grammar-valid.
    int prune_drafts(const int32_t* drafts, int n_drafts);

    /// Rolls back the active XGrammar matcher by `n` tokens.
    void rollback(int n);

private:
    bool is_special_non_stop(int32_t token_id) const noexcept;
    bool is_stop_id(int32_t token_id) const noexcept {
        return token_id >= 0 && static_cast<size_t>(token_id) < is_stop_id_.size() &&
               is_stop_id_[static_cast<size_t>(token_id)] != 0;
    }
    void fill_all_allowed(std::vector<int32_t>& dst) const;

    xgrammar::GrammarMatcher matcher_;
    int n_vocab_ = 0;
    int32_t bitmask_size_ = 0;
    GrammarTrigger trig_;
    bool tool_mode_ = false;
    Phase phase_ = Phase::kActive;
    std::shared_ptr<const std::vector<uint8_t>> special_non_stop_;
    std::vector<uint8_t> is_stop_id_;

    std::vector<int32_t> bitmask_;
    int64_t bitmask_shape_[1] = {0};
    int64_t bitmask_strides_[1] = {1};
    DLTensor bitmask_dl_{};

    std::vector<int32_t> ban_mask_;
    std::vector<int32_t> stop_only_mask_;
};

/// Shared per-Session grammar compiler & bounded LRU compiled-grammar cache (thread-safe).
class PolyGrammarEngine {
public:
    static constexpr size_t kMaxCacheEntries = 64;
    static constexpr int64_t kCompilerMaxMemoryBytes = 128LL * 1024 * 1024;

    PolyGrammarEngine(PolyVocabData vocab, int n_vocab, const std::vector<int32_t>& stop_ids, int max_threads = 4);

    /// Updates stop token IDs; no-op if unchanged, otherwise rebuilds TokenizerInfo + GrammarCompiler and clears LRU.
    bool set_stop_tokens(const std::vector<int32_t>& stop_ids, std::string& err);

    /// Compiles (or retrieves from LRU cache) a grammar of kind "json_object", "json_schema", or "structural_tag".
    /// Never throws; returns false with `err` populated on malformed or unsupported schemas.
    bool compile(const std::string& gid, const std::string& kind, bool strict, const std::string& schema_json,
                 double& compile_ms, std::string& err);

    /// Instantiates an independent per-request PolyGrammarState for cached `gid`, or nullptr on cache miss.
    std::unique_ptr<PolyGrammarState> create_state(const std::string& gid, const GrammarTrigger& trig) const;

    int n_vocab() const noexcept { return n_vocab_; }
    size_t cache_size() const;

private:
    void rebuild_compiler_locked(const std::vector<int32_t>& stop_ids);

    PolyVocabData vocab_;
    int n_vocab_ = 0;
    int max_threads_ = 4;

    // A miss or a tokenizer rebuild takes compile_mu_ first, then cache_mu_ only to publish.
    // Hits and matcher creation never take compile_mu_.
    friend struct GrammarCacheTest;
    std::mutex compile_mu_;
    mutable std::mutex cache_mu_;
    std::vector<int32_t> stop_ids_;
    xgrammar::TokenizerInfo tokenizer_info_{xgrammar::NullObj{}};
    xgrammar::GrammarCompiler compiler_{xgrammar::NullObj{}};
    std::shared_ptr<const std::vector<uint8_t>> special_non_stop_;

    struct CacheEntry {
        std::string gid;
        std::string kind;
        bool strict;
        size_t payload_hash;
        std::string schema_json;
        std::shared_ptr<xgrammar::CompiledGrammar> compiled;
    };
    mutable std::list<CacheEntry> lru_;
    mutable std::unordered_map<std::string, std::list<CacheEntry>::iterator> cache_map_;
};

}  // namespace strata::poly
