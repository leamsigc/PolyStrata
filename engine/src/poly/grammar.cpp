// src/poly/grammar.cpp - XGrammar v0.2.9 constrained decoding engine and per-request state for strata-poly.
#include "grammar.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>

namespace strata::poly {

namespace {

inline void set_bit(std::vector<int32_t>& mask, int32_t id, int n_vocab) noexcept {
    if (id < 0 || id >= n_vocab) return;
    const size_t wi = static_cast<size_t>(id >> 5);
    mask[wi] = static_cast<int32_t>(static_cast<uint32_t>(mask[wi]) | (1u << (id & 31)));
}

inline void clear_bit(std::vector<int32_t>& mask, int32_t id, int n_vocab) noexcept {
    if (id < 0 || id >= n_vocab) return;
    const size_t wi = static_cast<size_t>(id >> 5);
    mask[wi] = static_cast<int32_t>(static_cast<uint32_t>(mask[wi]) & ~(1u << (id & 31)));
}

inline bool bit_is_set(const std::vector<int32_t>& mask, int32_t id) noexcept {
    return ((static_cast<uint32_t>(mask[static_cast<size_t>(id >> 5)]) >> (id & 31)) & 1u) != 0u;
}

}  // namespace

// ---- PolyGrammarState ----------------------------------------------------------------------------------------------

PolyGrammarState::PolyGrammarState(const xgrammar::CompiledGrammar& compiled, int n_vocab,
                                   std::shared_ptr<const std::vector<uint8_t>> special_non_stop,
                                   const GrammarTrigger& trig)
    : matcher_(compiled),
      n_vocab_(n_vocab),
      bitmask_size_(xgrammar::GetBitmaskSize(n_vocab)),
      trig_(trig),
      tool_mode_(trig_.tool_open_id >= 0 && trig_.tool_close_id >= 0 && trig_.tool_open_id != trig_.tool_close_id),
      special_non_stop_(std::move(special_non_stop)),
      is_stop_id_(static_cast<size_t>(std::max(0, n_vocab)), 0),
      bitmask_(static_cast<size_t>(bitmask_size_), 0),
      stop_only_mask_(static_cast<size_t>(bitmask_size_), 0) {
    if (trig_.open_id >= 0 && trig_.end_id >= 0) {
        phase_ = Phase::kMaybeThinking;
    } else if (trig_.end_id >= 0) {
        phase_ = Phase::kInThinking;
    } else if (tool_mode_) {
        phase_ = Phase::kIdle;
    } else {
        phase_ = Phase::kActive;
    }

    bitmask_shape_[0] = bitmask_size_;
    bitmask_strides_[0] = 1;
    std::memset(&bitmask_dl_, 0, sizeof(bitmask_dl_));
    bitmask_dl_.data = bitmask_.data();
    bitmask_dl_.device = DLDevice{kDLCPU, 0};
    bitmask_dl_.ndim = 1;
    bitmask_dl_.dtype = xgrammar::GetBitmaskDLType();
    bitmask_dl_.shape = bitmask_shape_;
    bitmask_dl_.strides = bitmask_strides_;
    bitmask_dl_.byte_offset = 0;

    for (int id : matcher_.GetStopTokenIds()) {
        if (id >= 0 && id < n_vocab_) {
            is_stop_id_[static_cast<size_t>(id)] = 1;
            set_bit(stop_only_mask_, static_cast<int32_t>(id), n_vocab_);
        }
    }

    if (!trig_.ban_while_thinking.empty()) {
        bool any_valid = false;
        for (int32_t id : trig_.ban_while_thinking) {
            if (id >= 0 && id < n_vocab_) {
                any_valid = true;
                break;
            }
        }
        if (any_valid) {
            ban_mask_.resize(static_cast<size_t>(bitmask_size_));
            fill_all_allowed(ban_mask_);
            for (int32_t id : trig_.ban_while_thinking) {
                clear_bit(ban_mask_, id, n_vocab_);
            }
        }
    }
}

void PolyGrammarState::fill_all_allowed(std::vector<int32_t>& dst) const {
    dst.assign(static_cast<size_t>(bitmask_size_), static_cast<int32_t>(0xFFFFFFFFu));
    const int rem = n_vocab_ & 31;
    if (rem != 0 && bitmask_size_ > 0) {
        dst.back() = static_cast<int32_t>((1u << rem) - 1u);
    }
}

bool PolyGrammarState::is_special_non_stop(int32_t token_id) const noexcept {
    if (!special_non_stop_ || token_id < 0 || static_cast<size_t>(token_id) >= special_non_stop_->size()) {
        return false;
    }
    return (*special_non_stop_)[static_cast<size_t>(token_id)] != 0;
}

bool PolyGrammarState::needs_mask() const noexcept {
    if (phase_ == Phase::kIdle) return false;
    if (phase_ == Phase::kInThinking) return !ban_mask_.empty();
    if (phase_ == Phase::kMaybeThinking && tool_mode_) return !ban_mask_.empty();
    return true;
}

bool PolyGrammarState::can_fuse_window(const int32_t* w, int n) const noexcept {
    if (needs_mask()) return false;
    if (!w || n <= 0) return true;
    if (phase_ == Phase::kInThinking) {
        if (trig_.end_id < 0) return true;
        for (int i = 0; i < n; ++i) {
            if (w[i] == trig_.end_id) return false;
        }
        return true;
    }
    if (phase_ == Phase::kIdle) {
        if (trig_.tool_open_id < 0) return true;
        for (int i = 0; i < n; ++i) {
            if (w[i] == trig_.tool_open_id) return false;
        }
        return true;
    }
    if (phase_ == Phase::kMaybeThinking) {
        for (int i = 0; i < n; ++i) {
            if ((trig_.open_id >= 0 && w[i] == trig_.open_id) ||
                (trig_.tool_open_id >= 0 && w[i] == trig_.tool_open_id)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

const int32_t* PolyGrammarState::next_bitmask() {
    if (phase_ == Phase::kIdle) {
        return nullptr;
    }
    if (phase_ == Phase::kInThinking) {
        return ban_mask_.empty() ? nullptr : ban_mask_.data();
    }
    if (phase_ == Phase::kActive) {
        if (!tool_mode_) {
            if (matcher_.IsTerminated()) return stop_only_mask_.data();
            const bool masked = matcher_.FillNextTokenBitmask(&bitmask_dl_);
            return masked ? bitmask_.data() : nullptr;
        }
        const bool completed = matcher_.IsCompleted();
        const bool masked = matcher_.FillNextTokenBitmask(&bitmask_dl_);
        if (!masked) {
            fill_all_allowed(bitmask_);
        }
        for (int id : matcher_.GetStopTokenIds()) {
            clear_bit(bitmask_, static_cast<int32_t>(id), n_vocab_);
        }
        clear_bit(bitmask_, trig_.tool_open_id, n_vocab_);
        if (completed) {
            set_bit(bitmask_, trig_.tool_close_id, n_vocab_);
        } else {
            clear_bit(bitmask_, trig_.tool_close_id, n_vocab_);
        }
        return bitmask_.data();
    }
    // Phase::kMaybeThinking
    if (tool_mode_) {
        return ban_mask_.empty() ? nullptr : ban_mask_.data();
    }
    // Non-tool mode: union of grammar's initial allowed tokens and trig_.open_id,
    // minus any ban_while_thinking tokens.
    if (matcher_.IsTerminated()) return stop_only_mask_.data();
    const bool masked = matcher_.FillNextTokenBitmask(&bitmask_dl_);
    if (!masked) {
        fill_all_allowed(bitmask_);
    }
    set_bit(bitmask_, trig_.open_id, n_vocab_);
    for (int32_t id : trig_.ban_while_thinking) {
        clear_bit(bitmask_, id, n_vocab_);
    }
    return bitmask_.data();
}

bool PolyGrammarState::accept(int32_t token_id) {
    if (phase_ == Phase::kInThinking) {
        if (token_id == trig_.end_id) {
            phase_ = tool_mode_ ? Phase::kIdle : Phase::kActive;
        }
        return true;
    }
    if (phase_ == Phase::kMaybeThinking) {
        if (tool_mode_) {
            if (token_id < 0 || token_id >= n_vocab_) return false;
            if (token_id == trig_.open_id) {
                phase_ = Phase::kInThinking;
                return true;
            }
            if (token_id == trig_.tool_open_id) {
                matcher_.Reset();
                phase_ = Phase::kActive;
                return true;
            }
            phase_ = Phase::kIdle;
            return true;
        }
        if (token_id == trig_.open_id) {
            phase_ = Phase::kInThinking;
            return true;
        }
        phase_ = Phase::kActive;
    }
    if (phase_ == Phase::kIdle) {
        if (token_id < 0 || token_id >= n_vocab_) return false;
        if (token_id == trig_.tool_open_id) {
            matcher_.Reset();
            phase_ = Phase::kActive;
            return true;
        }
        return true;
    }
    // Phase::kActive
    if (tool_mode_) {
        if (token_id < 0 || token_id >= n_vocab_) return false;
        if (token_id == trig_.tool_close_id) {
            if (!matcher_.IsCompleted()) return false;
            matcher_.Reset();
            phase_ = Phase::kIdle;
            return true;
        }
        if (token_id == trig_.tool_open_id || is_stop_id(token_id) || is_special_non_stop(token_id)) {
            return false;
        }
        return matcher_.AcceptToken(token_id);
    }
    if (matcher_.IsTerminated()) return false;
    if (token_id < 0 || token_id >= n_vocab_ || is_special_non_stop(token_id)) return false;
    return matcher_.AcceptToken(token_id);
}

bool PolyGrammarState::try_accept_greedy(int32_t token_id) {
    if (token_id < 0 || token_id >= n_vocab_) return false;
    if (phase_ == Phase::kInThinking) {
        if (!ban_mask_.empty() && !bit_is_set(ban_mask_, token_id)) return false;
        if (token_id == trig_.end_id) {
            phase_ = tool_mode_ ? Phase::kIdle : Phase::kActive;
        }
        return true;
    }
    if (phase_ == Phase::kMaybeThinking) {
        if (tool_mode_) {
            if (!ban_mask_.empty() && !bit_is_set(ban_mask_, token_id)) return false;
            if (token_id == trig_.open_id) {
                phase_ = Phase::kInThinking;
                return true;
            }
            if (token_id == trig_.tool_open_id) {
                matcher_.Reset();
                phase_ = Phase::kActive;
                return true;
            }
            phase_ = Phase::kIdle;
            return true;
        }
        if (matcher_.IsTerminated()) {
            if (!bit_is_set(stop_only_mask_, token_id)) return false;
            phase_ = (token_id == trig_.open_id) ? Phase::kInThinking : Phase::kActive;
            return true;
        }
        if (!ban_mask_.empty() && !bit_is_set(ban_mask_, token_id)) return false;
        if (token_id == trig_.open_id) {
            phase_ = Phase::kInThinking;
            return true;
        }
        if (is_special_non_stop(token_id)) return false;
        if (!matcher_.AcceptToken(token_id)) return false;
        phase_ = Phase::kActive;
        return true;
    }
    if (phase_ == Phase::kIdle) {
        if (token_id == trig_.tool_open_id) {
            matcher_.Reset();
            phase_ = Phase::kActive;
            return true;
        }
        return true;
    }
    // Phase::kActive
    if (tool_mode_) {
        if (token_id == trig_.tool_close_id) {
            if (!matcher_.IsCompleted()) return false;
            matcher_.Reset();
            phase_ = Phase::kIdle;
            return true;
        }
        if (token_id == trig_.tool_open_id || is_stop_id(token_id) || is_special_non_stop(token_id)) {
            return false;
        }
        return matcher_.AcceptToken(token_id);
    }
    if (matcher_.IsTerminated()) return bit_is_set(stop_only_mask_, token_id);
    if (is_special_non_stop(token_id)) return false;
    return matcher_.AcceptToken(token_id);
}

int PolyGrammarState::prune_drafts(const int32_t* drafts, int n_drafts) {
    if (n_drafts <= 0 || !drafts) return 0;
    if (phase_ != Phase::kActive) return n_drafts;
    if (tool_mode_) {
        int ok = 0;
        int accepted = 0;
        while (ok < n_drafts) {
            const int32_t tid = drafts[ok];
            if (tid < 0 || tid >= n_vocab_) break;
            if (tid == trig_.tool_close_id) {
                if (!matcher_.IsCompleted()) break;
                ++ok;
                break;  // stop cleanly at </tool_call> without resetting matcher_ during dry-run
            }
            if (tid == trig_.tool_open_id || is_stop_id(tid) || is_special_non_stop(tid)) break;
            if (!matcher_.AcceptToken(tid)) break;
            ++accepted;
            ++ok;
        }
        if (accepted > 0) matcher_.Rollback(accepted);
        return ok;
    }
    int ok = 0;
    while (ok < n_drafts && !matcher_.IsTerminated()) {
        const int32_t tid = drafts[ok];
        if (tid < 0 || tid >= n_vocab_ || is_special_non_stop(tid)) break;
        if (!matcher_.AcceptToken(tid)) break;
        ++ok;
    }
    if (ok > 0) matcher_.Rollback(ok);
    return ok;
}

void PolyGrammarState::rollback(int n) {
    if (phase_ == Phase::kActive && n > 0) {
        matcher_.Rollback(n);
    }
}

// ---- PolyGrammarEngine ---------------------------------------------------------------------------------------------

PolyGrammarEngine::PolyGrammarEngine(PolyVocabData vocab, int n_vocab, const std::vector<int32_t>& stop_ids,
                                     int max_threads)
    : vocab_(std::move(vocab)),
      n_vocab_(std::max(n_vocab, static_cast<int>(vocab_.raw_bytes.size()))),
      max_threads_(std::max(1, max_threads)) {
    std::vector<int32_t> init_stops;
    const std::vector<int32_t>& src = !stop_ids.empty() ? stop_ids : vocab_.default_stop_ids;
    for (int32_t id : src) {
        if (id >= 0 && id < n_vocab_) init_stops.push_back(id);
    }
    std::sort(init_stops.begin(), init_stops.end());
    init_stops.erase(std::unique(init_stops.begin(), init_stops.end()), init_stops.end());
    rebuild_compiler_locked(init_stops);
}

void PolyGrammarEngine::rebuild_compiler_locked(const std::vector<int32_t>& stop_ids) {
    if (stop_ids.empty()) throw std::invalid_argument("grammar requires at least one valid stop token");
    std::vector<uint8_t> is_stop(static_cast<size_t>(n_vocab_), 0);
    size_t enc_n = std::min(vocab_.raw_bytes.size(), static_cast<size_t>(n_vocab_));
    for (int32_t id : stop_ids) {
        if (id >= 0 && id < n_vocab_) {
            is_stop[static_cast<size_t>(id)] = 1;
            if (static_cast<size_t>(id) + 1 > enc_n) enc_n = static_cast<size_t>(id) + 1;
        }
    }

    std::vector<std::string> encoded(enc_n);
    const size_t vocab_n = std::min(vocab_.raw_bytes.size(), enc_n);
    for (size_t i = 0; i < vocab_n; ++i) {
        if (is_stop[i]) {
            encoded[i] = vocab_.raw_bytes[i].empty() ? std::string("<stop>") : vocab_.raw_bytes[i];
        } else if (i < vocab_.is_special.size() && vocab_.is_special[i] != 0) {
            // Empty string places non-stop special/control/unused tokens into XGrammar's special_token_ids_.
            encoded[i].clear();
        } else {
            encoded[i] = vocab_.raw_bytes[i];
        }
    }
    for (size_t i = vocab_n; i < enc_n; ++i) {
        if (is_stop[i]) {
            encoded[i] = "<stop>";
        } else {
            encoded[i].clear();
        }
    }

    xgrammar::TokenizerInfo info(encoded, xgrammar::VocabType::RAW, n_vocab_, stop_ids, /*add_prefix_space=*/false);
    xgrammar::GrammarCompiler compiler(info, max_threads_, /*cache_enabled=*/true, kCompilerMaxMemoryBytes);

    auto sns = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(n_vocab_), 0);
    for (int32_t sid : info.GetSpecialTokenIds()) {
        if (sid >= 0 && sid < n_vocab_) (*sns)[static_cast<size_t>(sid)] = 1;
    }

    std::vector<int32_t> resolved_stops = info.GetStopTokenIds();
    if (resolved_stops.empty()) throw std::invalid_argument("tokenizer returned no stop tokens");
    std::sort(resolved_stops.begin(), resolved_stops.end());
    resolved_stops.erase(std::unique(resolved_stops.begin(), resolved_stops.end()), resolved_stops.end());

    stop_ids_ = std::move(resolved_stops);
    tokenizer_info_ = std::move(info);
    compiler_ = std::move(compiler);
    // Existing matchers own their old compiled grammar and special-token table.
    std::lock_guard<std::mutex> lock(cache_mu_);
    special_non_stop_ = std::move(sns);
    cache_map_.clear();
    lru_.clear();
}

bool PolyGrammarEngine::set_stop_tokens(const std::vector<int32_t>& stop_ids, std::string& err) {
    if (stop_ids.empty()) {
        err = "stop token list must not be empty";
        return false;
    }
    std::vector<int32_t> norm;
    norm.reserve(stop_ids.size());
    for (int32_t id : stop_ids) {
        if (id < 0 || id >= n_vocab_) {
            err = "stop token id " + std::to_string(id) + " is outside [0, " + std::to_string(n_vocab_) + ")";
            return false;
        }
        norm.push_back(id);
    }
    std::sort(norm.begin(), norm.end());
    norm.erase(std::unique(norm.begin(), norm.end()), norm.end());

    std::lock_guard<std::mutex> lock(compile_mu_);
    if (norm == stop_ids_) return true;
    try {
        rebuild_compiler_locked(norm);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool PolyGrammarEngine::compile(const std::string& gid, const std::string& kind, bool strict,
                                const std::string& schema_json, double& compile_ms, std::string& err) {
    compile_ms = 0.0;
    if (gid.empty()) {
        err = "grammar id must not be empty";
        return false;
    }

    const size_t payload_hash = std::hash<std::string>{}(schema_json);
    const auto cached = [&] {
        std::lock_guard<std::mutex> lock(cache_mu_);
        const auto it = cache_map_.find(gid);
        if (it == cache_map_.end()) return false;
        const auto& entry = *it->second;
        if (entry.kind != kind || entry.strict != strict || entry.payload_hash != payload_hash ||
            entry.schema_json != schema_json) {
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        return true;
    };
    if (cached()) return true;

    std::lock_guard<std::mutex> compiler_lock(compile_mu_);
    if (cached()) return true;  // Another miss may have filled this entry while we waited.

    const auto t0 = std::chrono::steady_clock::now();
    try {
        xgrammar::CompiledGrammar compiled{xgrammar::NullObj{}};
        if (kind == "json_object") {
            compiled = compiler_.CompileJSONSchema(
                "{\"type\":\"object\"}",
                /*any_whitespace=*/true,
                /*indent=*/std::nullopt,
                /*separators=*/std::nullopt,
                /*strict_mode=*/false,
                /*max_whitespace_cnt=*/16);
        } else if (kind == "json_schema") {
            compiled = compiler_.CompileJSONSchema(
                schema_json,
                /*any_whitespace=*/true,
                /*indent=*/std::nullopt,
                /*separators=*/std::nullopt,
                /*strict_mode=*/strict,
                /*max_whitespace_cnt=*/16);
        } else if (kind == "structural_tag") {
            if (schema_json.empty()) {
                err = "structural_tag payload must not be empty";
                return false;
            }
            compiled = compiler_.CompileStructuralTag(schema_json);
        } else {
            err = "unsupported grammar kind: " + kind;
            return false;
        }
        compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto ptr = std::make_shared<xgrammar::CompiledGrammar>(std::move(compiled));
        CacheEntry entry{gid, kind, strict, payload_hash, schema_json, std::move(ptr)};
        std::lock_guard<std::mutex> lock(cache_mu_);
        const auto it = cache_map_.find(gid);
        if (it != cache_map_.end()) {
            // Publish only after successful compilation. Keep a single LRU node per id.
            *it->second = std::move(entry);
            lru_.splice(lru_.begin(), lru_, it->second);
        } else {
            lru_.push_front(std::move(entry));
            try {
                cache_map_.emplace(gid, lru_.begin());
            } catch (...) {
                lru_.pop_front();
                throw;
            }
            if (lru_.size() > kMaxCacheEntries) {
                cache_map_.erase(lru_.back().gid);
                lru_.pop_back();
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

std::unique_ptr<PolyGrammarState> PolyGrammarEngine::create_state(const std::string& gid,
                                                                  const GrammarTrigger& trig) const {
    std::shared_ptr<xgrammar::CompiledGrammar> compiled;
    std::shared_ptr<const std::vector<uint8_t>> sns;
    int nv = 0;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        const auto it = cache_map_.find(gid);
        if (it == cache_map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second);
        compiled = it->second->compiled;
        sns = special_non_stop_;
        nv = n_vocab_;
    }
    return std::make_unique<PolyGrammarState>(*compiled, nv, std::move(sns), trig);
}

size_t PolyGrammarEngine::cache_size() const {
    std::lock_guard<std::mutex> lk(cache_mu_);
    return lru_.size();
}

}  // namespace strata::poly
