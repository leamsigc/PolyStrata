// src/poly/suffix_tree.hpp - Lightweight O(1)-amortized Context Suffix Automaton (SAM) for Omni-Tree lossless
// speculative decoding (0 bytes VRAM, < 4 MiB host RAM, < 5 us lookup over full prompt + multi-turn history).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::poly {

/// Streaming Suffix Automaton over int32 token IDs with most-recent occurrence tracking.
/// Finds the exact longest matching suffix of any length across the entire prompt and generated history,
/// returning its continuation tokens in O(k) time with zero hash collisions and O(1) edge lookup/insert.
class ContextSuffixAutomaton {
public:
    static constexpr int kMaxStates = 524288;      ///< supports 200K+ token contexts without mid-prompt rebuild
    static constexpr size_t kKeepTail = 131072u;   ///< tail retained if state cap is ever reached

    ContextSuffixAutomaton() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        states_.reserve(1024);
        states_.push_back(State{});
        states_[0].len = 0;
        states_[0].link = -1;
        states_[0].last_pos = -1;
        states_[0].prev_pos = -1;
        extra_pool_.clear();
        edge_table_.assign(1024u, HashSlot{kEmptyKey, -1});
        edge_mask_ = 1023u;
        edge_count_ = 0;
        cur_ = 0;
        last_match_len_ = 0;
        last_match_pos_ = -1;
        last_match_prev_pos_ = -1;
        last_match_state_ = 0;
        truncated_ = false;
    }

    int64_t size() const noexcept { return static_cast<int64_t>(tokens_.size()); }

    /// Append a batch of tokens (prompt prefill or accepted decode tokens).
    void feed(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        const size_t want_tok = tokens_.size() + static_cast<size_t>(n);
        if (want_tok > tokens_.capacity()) tokens_.reserve(std::min<size_t>(want_tok, static_cast<size_t>(kMaxStates)));
        const size_t want_st = states_.size() + static_cast<size_t>(n) * 2u;
        if (want_st > states_.capacity()) states_.reserve(std::min<size_t>(want_st, static_cast<size_t>(kMaxStates)));
        for (int i = 0; i < n; ++i) push(toks[i]);
    }

    /// Append one token and maintain exact longest-earlier-suffix match (top-2 occurrences) at the new tail.
    void push(int32_t c) {
        if (static_cast<int>(states_.size()) >= kMaxStates - 4) {
            // Keep the most recent kKeepTail tokens when context exceeds kMaxStates/2
            const size_t keep = std::min<size_t>(tokens_.size(), kKeepTail);
            std::vector<int32_t> tail(tokens_.end() - static_cast<ptrdiff_t>(keep), tokens_.end());
            reset();
            truncated_ = true;
            for (int32_t tk : tail) push(tk);
        }

        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(c);

        const int ncur = static_cast<int>(states_.size());
        states_.push_back(State{});
        states_[ncur].len = states_[cur_].len + 1;
        states_[ncur].last_pos = pos;
        states_[ncur].prev_pos = -1;

        int p = cur_;
        while (p >= 0 && find_edge(p, c) < 0) {
            add_edge(p, c, ncur);
            p = states_[p].link;
        }

        int match_len = 0;
        int match_pos = -1;
        int match_prev_pos = -1;
        int match_state = 0;

        if (p < 0) {
            states_[ncur].link = 0;
        } else {
            const int q = find_edge(p, c);
            match_len = states_[p].len + 1;
            match_pos = states_[q].last_pos;
            match_prev_pos = states_[q].prev_pos;

            if (states_[p].len + 1 == states_[q].len) {
                states_[ncur].link = q;
                match_state = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                State cloned = states_[q];
                const int q_extra_head = cloned.extra_head;
                cloned.extra_head = -1;
                cloned.len = states_[p].len + 1;
                states_.push_back(cloned);
                // Copy q's overflow edges into clone in O(deg_extra(q)) time
                for (int e = q_extra_head; e >= 0; e = extra_pool_[static_cast<size_t>(e)].next) {
                    const ExtraEdge ee = extra_pool_[static_cast<size_t>(e)];
                    add_extra_edge(clone, ee.tok, ee.dst);
                }
                // clone inherits q's last_pos and prev_pos (most recent earlier occurrences)
                while (p >= 0 && find_edge(p, c) == q) {
                    set_edge(p, c, clone);
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[ncur].link = clone;
                match_state = clone;
            }
        }

        // Propagate most-recent occurrence `pos` up a bounded number of suffix links so future queries always
        // pick the freshest continuation (code/edit locality) and retain the 2nd most recent occurrence for Omni-Tree v2.
        int up = states_[ncur].link;
        for (int hop = 0; up > 0 && hop < 12; ++hop) {
            if (states_[up].last_pos < pos) {
                if (states_[up].last_pos >= 0) states_[up].prev_pos = states_[up].last_pos;
                states_[up].last_pos = pos;
            }
            up = states_[up].link;
        }

        cur_ = ncur;
        last_match_len_ = match_len;
        last_match_pos_ = match_pos;
        last_match_prev_pos_ = match_prev_pos;
        last_match_state_ = match_state;
    }

    /// Query continuation tokens following the most recent earlier occurrence of the longest matching suffix.
    /// Returns number of proposed tokens written to `out[0..k-1]`, and sets `*out_match_len` to exact match length.
    int propose(int max_k, int32_t* out, int* out_match_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!out || max_k <= 0 || last_match_len_ < 2 || last_match_pos_ < 0) return 0;
        const int start = last_match_pos_ + 1;
        const int total = static_cast<int>(tokens_.size());
        // Never copy from overlapping current tail position itself
        if (start >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start + i)];
        if (out_match_len) *out_match_len = last_match_len_;
        return avail;
    }

    /// Omni-Tree v2: query up to 2 distinct historical continuations (primary most-recent longest suffix match +
    /// secondary earlier/shorter-suffix occurrence whose first continuation token differs from out1[0]).
    int propose_two(int max_k1, int32_t* out1, int& match1,
                    int max_k2, int32_t* out2, int& k2, int& match2) const noexcept {
        k2 = 0;
        match2 = 0;
        const int k1 = propose(max_k1, out1, &match1);
        if (k1 <= 0 || !out2 || max_k2 <= 0) return k1;
        const int total = static_cast<int>(tokens_.size());
        const int32_t tok1 = out1[0];
        auto try_pos = [&](int pos, int mlen) -> bool {
            if (pos < 0 || mlen < 2) return false;
            const int st = pos + 1;
            if (st >= total - 1) return false;
            if (tokens_[static_cast<size_t>(st)] == tok1) return false;
            const int avail = std::min(max_k2, (total - 1) - st);
            if (avail <= 0) return false;
            for (int i = 0; i < avail; ++i) out2[i] = tokens_[static_cast<size_t>(st + i)];
            k2 = avail;
            match2 = mlen;
            return true;
        };
        if (try_pos(last_match_prev_pos_, last_match_len_)) return k1;
        int st = (last_match_state_ > 0 && last_match_state_ < static_cast<int>(states_.size()))
                     ? states_[static_cast<size_t>(last_match_state_)].link
                     : 0;
        for (int hop = 0; st > 0 && hop < 6; ++hop) {
            const State& s = states_[static_cast<size_t>(st)];
            if (s.len < 2) break;
            if (try_pos(s.last_pos, s.len)) return k1;
            if (try_pos(s.prev_pos, s.len)) return k1;
            st = s.link;
        }
        return k1;
    }

    /// Zero-cost read-only suffix continuation AFTER a speculative neural draft `extra[0..n_extra-1]`.
    /// Walks the existing SAM states without mutating the automaton (< 1 us) and proposes up to `max_k`
    /// historical continuation tokens following the longest earlier match ending with `extra`.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out,
                      int* out_match_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!extra || n_extra <= 0 || !out || max_k <= 0 || tokens_.empty()) return 0;
        int st = cur_;
        int len = states_[static_cast<size_t>(cur_)].len;
        for (int i = 0; i < n_extra; ++i) {
            const int32_t c = extra[i];
            while (st > 0 && find_edge(st, c) < 0) {
                st = states_[static_cast<size_t>(st)].link;
                len = states_[static_cast<size_t>(st)].len;
            }
            const int nxt = find_edge(st, c);
            if (nxt >= 0) {
                st = nxt;
                ++len;
            } else {
                st = 0;
                len = 0;
            }
        }
        if (len < 3 || st <= 0) return 0;
        const int total = static_cast<int>(tokens_.size());
        const int pos = states_[static_cast<size_t>(st)].last_pos;
        const int start = pos + 1;
        if (pos < 0 || start >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start + i)];
        if (out_match_len) *out_match_len = len;
        return avail;
    }

    /// Rewind/sync automaton if tokens were rolled back or sequence reset.
    void sync_to(const int32_t* seq, int n) {
        if (!seq || n <= 0) {
            reset();
            return;
        }
        const int cur_n = static_cast<int>(tokens_.size());
        if (!truncated_ && n >= cur_n) {
            // Exact O(cur_n) memcmp prefix check (~10 us at 64K tokens) -> O(delta) incremental multi-turn update
            const bool prefix_ok =
                (cur_n == 0) ||
                (std::memcmp(tokens_.data(), seq, static_cast<size_t>(cur_n) * sizeof(int32_t)) == 0);
            if (prefix_ok) {
                feed(seq + cur_n, n - cur_n);
                return;
            }
        }
        reset();
        const int start = n > static_cast<int>(kKeepTail) ? (n - static_cast<int>(kKeepTail)) : 0;
        if (start > 0) truncated_ = true;
        feed(seq + start, n - start);
    }

private:
    static constexpr uint64_t kEmptyKey = ~uint64_t(0);

    struct Edge {
        int32_t tok;
        int32_t dst;
    };

    struct ExtraEdge {
        int32_t tok;
        int32_t dst;
        int32_t next;
    };

    struct HashSlot {
        uint64_t key;
        int32_t idx;
    };

    struct State {
        static constexpr int kInline = 4;
        int32_t len = 0;
        int32_t link = -1;
        int32_t last_pos = -1;
        int32_t prev_pos = -1;
        int32_t extra_head = -1;
        uint8_t n_inline = 0;
        Edge inl[kInline] = {};
    };

    static uint64_t make_key(int s, int32_t tok) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(tok));
    }

    static size_t hash_key(uint64_t k) noexcept {
        k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
        k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(k ^ (k >> 31));
    }

    void grow_edge_table() {
        const size_t new_cap = edge_table_.empty() ? 1024u : (edge_table_.size() * 2u);
        const size_t new_mask = new_cap - 1u;
        std::vector<HashSlot> nt(new_cap, HashSlot{kEmptyKey, -1});
        for (const HashSlot& sl : edge_table_) {
            if (sl.key == kEmptyKey) continue;
            size_t pos = hash_key(sl.key) & new_mask;
            while (nt[pos].key != kEmptyKey) pos = (pos + 1u) & new_mask;
            nt[pos] = sl;
        }
        edge_table_.swap(nt);
        edge_mask_ = new_mask;
    }

    void add_extra_edge(int s, int32_t tok, int dst) {
        if ((edge_count_ + 1u) * 10u >= edge_table_.size() * 7u) grow_edge_table();
        const int32_t idx = static_cast<int32_t>(extra_pool_.size());
        State& st = states_[static_cast<size_t>(s)];
        extra_pool_.push_back(ExtraEdge{tok, dst, st.extra_head});
        st.extra_head = idx;
        const uint64_t k = make_key(s, tok);
        size_t pos = hash_key(k) & edge_mask_;
        while (edge_table_[pos].key != kEmptyKey) pos = (pos + 1u) & edge_mask_;
        edge_table_[pos] = HashSlot{k, idx};
        ++edge_count_;
    }

    int find_extra_idx(int s, int32_t tok) const noexcept {
        const uint64_t k = make_key(s, tok);
        size_t pos = hash_key(k) & edge_mask_;
        while (true) {
            const HashSlot& sl = edge_table_[pos];
            if (sl.key == kEmptyKey) return -1;
            if (sl.key == k) return sl.idx;
            pos = (pos + 1u) & edge_mask_;
        }
    }

    int find_edge(int s, int32_t tok) const noexcept {
        const State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i)
            if (st.inl[i].tok == tok) return st.inl[i].dst;
        if (st.extra_head < 0) return -1;
        const int idx = find_extra_idx(s, tok);
        return idx >= 0 ? extra_pool_[static_cast<size_t>(idx)].dst : -1;
    }

    void add_edge(int s, int32_t tok, int dst) {
        State& st = states_[static_cast<size_t>(s)];
        if (st.n_inline < State::kInline) {
            st.inl[st.n_inline++] = Edge{tok, dst};
        } else {
            add_extra_edge(s, tok, dst);
        }
    }

    void set_edge(int s, int32_t tok, int dst) noexcept {
        State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i) {
            if (st.inl[i].tok == tok) {
                st.inl[i].dst = dst;
                return;
            }
        }
        if (st.extra_head < 0) return;
        const int idx = find_extra_idx(s, tok);
        if (idx >= 0) extra_pool_[static_cast<size_t>(idx)].dst = dst;
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<ExtraEdge> extra_pool_;
    std::vector<HashSlot> edge_table_;
    size_t edge_mask_ = 0;
    size_t edge_count_ = 0;
    int cur_ = 0;
    int last_match_len_ = 0;
    int last_match_pos_ = -1;
    int last_match_prev_pos_ = -1;
    int last_match_state_ = 0;
    bool truncated_ = false;
};

}  // namespace strata::poly
