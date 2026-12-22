/* Optional C++17 CPython extension for PolyStrata byte-level BPE encoding with GIL released.
 * Pure-Python fallback in terminal/tools/strata_tokenizer.py remains active whenever this module
 * is absent or STRATA_FAST_BPE != 1.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kEmptySym = 0xFFFFFFFFu;
constexpr size_t kCacheShards = 64;

struct ByteAlphabet {
    int16_t cp_to_byte[324];

    ByteAlphabet() {
        for (int i = 0; i < 324; ++i) cp_to_byte[i] = -1;
        bool direct[256];
        std::memset(direct, 0, sizeof(direct));
        auto mark = [&](int lo, int hi) {
            for (int b = lo; b < hi; ++b) {
                direct[b] = true;
                cp_to_byte[b] = static_cast<int16_t>(b);
            }
        };
        mark(0x21, 0x7F);
        mark(0xA1, 0xAD);
        mark(0xAE, 0x100);
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[b]) {
                cp_to_byte[256 + n] = static_cast<int16_t>(b);
                ++n;
            }
        }
    }

    // Decode a GPT-2 byte-level UTF-8 token string into its raw byte sequence.
    // Returns false if any character lies outside BYTE_TO_UNICODE.
    bool decode_gpt2_token(const char* s, size_t len, std::string& out) const {
        out.clear();
        out.reserve(len);
        size_t i = 0;
        while (i < len) {
            const uint8_t c0 = static_cast<uint8_t>(s[i]);
            uint32_t cp = 0;
            if (c0 < 0x80u) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0u) == 0xC0u) {
                if (i + 1 >= len) return false;
                const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
                if ((c1 & 0xC0u) != 0x80u) return false;
                cp = ((static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu));
                i += 2;
            } else {
                // All 256 BYTE_TO_UNICODE codepoints are <= U+0143 (<= 2 UTF-8 bytes).
                return false;
            }
            if (cp >= 324u || cp_to_byte[cp] < 0) return false;
            out.push_back(static_cast<char>(cp_to_byte[cp]));
        }
        return true;
    }
};

const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet kAlpha;
    return kAlpha;
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline uint64_t hash_sv(std::string_view sv) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

struct SvHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept { return static_cast<size_t>(hash_sv(sv)); }
    size_t operator()(const std::string& s) const noexcept { return static_cast<size_t>(hash_sv(s)); }
};

struct SvEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
};

struct MergeSlot {
    uint64_t key = 0xFFFFFFFFFFFFFFFFULL;
    uint32_t rank = kEmptySym;
    uint32_t merged = kEmptySym;
};

struct MergeTable {
    std::vector<MergeSlot> slots;
    size_t mask = 0;

    void init(size_t expected_entries) {
        size_t cap = 64;
        while (cap < expected_entries * 2 + 16) cap <<= 1;
        slots.assign(cap, MergeSlot{});
        mask = cap - 1;
    }

    void insert(uint32_t left, uint32_t right, uint32_t rank, uint32_t merged) {
        const uint64_t key = (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        for (;;) {
            MergeSlot& s = slots[idx];
            if (s.rank == kEmptySym || s.key == key) {
                s.key = key;
                s.rank = rank;
                s.merged = merged;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline bool find(uint32_t left, uint32_t right, uint32_t& rank_out, uint32_t& merged_out) const {
        if (slots.empty()) return false;
        const uint64_t key = (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right);
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        for (;;) {
            const MergeSlot& s = slots[idx];
            if (s.rank == kEmptySym) return false;
            if (s.key == key) {
                rank_out = s.rank;
                merged_out = s.merged;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct HeapItem {
    uint32_t rank;
    uint32_t pos;
    uint32_t left;
    uint32_t right;
    uint32_t merged;
};

struct HeapGreater {
    bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.pos > b.pos;
    }
};

struct FlatDirectMap {
    struct Entry {
        uint64_t hash = 0;
        uint32_t off = 0;
        uint32_t len = 0;
        int32_t val = -1;
    };
    std::vector<char> arena;
    std::vector<Entry> slots;
    size_t mask = 0;

    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2 + 16) cap <<= 1;
        slots.assign(cap, Entry{});
        arena.clear();
        arena.reserve(expected * 8);
        mask = cap - 1;
    }

    void insert(std::string_view key, int32_t val) {
        if (slots.empty()) return;
        const uint64_t h = hash_sv(key);
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            Entry& e = slots[idx];
            if (e.val < 0) {
                e.hash = h;
                e.off = static_cast<uint32_t>(arena.size());
                e.len = static_cast<uint32_t>(key.size());
                e.val = val;
                arena.insert(arena.end(), key.data(), key.data() + key.size());
                return;
            }
            if (e.hash == h && e.len == key.size() &&
                std::memcmp(arena.data() + e.off, key.data(), key.size()) == 0) {
                e.val = val;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline int32_t find(std::string_view key) const {
        if (slots.empty()) return -1;
        const uint64_t h = hash_sv(key);
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            const Entry& e = slots[idx];
            if (e.val < 0) return -1;
            if (e.hash == h && e.len == key.size() &&
                std::memcmp(arena.data() + e.off, key.data(), key.size()) == 0) {
                return e.val;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct CacheShard {
    struct Entry {
        uint64_t hash = 0;
        uint32_t key_off = 0;
        uint32_t key_len = 0;
        uint32_t val_off = 0;
        uint32_t val_len = 0;
        bool used = false;
    };
    std::mutex mu;
    std::vector<char> key_arena;
    std::vector<int32_t> val_arena;
    std::vector<Entry> slots;
    size_t count = 0;

    void clear() {
        key_arena.clear();
        val_arena.clear();
        slots.clear();
        count = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<Entry> next(new_cap);
        const size_t mask = new_cap - 1;
        for (const Entry& e : slots) {
            if (!e.used) continue;
            size_t idx = static_cast<size_t>(e.hash) & mask;
            while (next[idx].used) idx = (idx + 1) & mask;
            next[idx] = e;
        }
        slots.swap(next);
    }

    bool lookup(std::string_view key, uint64_t h, std::vector<int32_t>& out) const {
        if (slots.empty()) return false;
        const size_t mask = slots.size() - 1;
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            const Entry& e = slots[idx];
            if (!e.used) return false;
            if (e.hash == h && e.key_len == key.size() &&
                std::memcmp(key_arena.data() + e.key_off, key.data(), key.size()) == 0) {
                out.insert(out.end(), val_arena.begin() + e.val_off,
                           val_arena.begin() + e.val_off + e.val_len);
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    bool insert_if_absent(std::string_view key, uint64_t h, const std::vector<int32_t>& val) {
        if (slots.empty()) {
            rehash(64);
        } else if ((count + 1) * 2 >= slots.size()) {
            rehash(slots.size() * 2);
        }
        const size_t mask = slots.size() - 1;
        size_t idx = static_cast<size_t>(h) & mask;
        for (;;) {
            Entry& e = slots[idx];
            if (!e.used) {
                e.hash = h;
                e.key_off = static_cast<uint32_t>(key_arena.size());
                e.key_len = static_cast<uint32_t>(key.size());
                e.val_off = static_cast<uint32_t>(val_arena.size());
                e.val_len = static_cast<uint32_t>(val.size());
                e.used = true;
                key_arena.insert(key_arena.end(), key.data(), key.data() + key.size());
                val_arena.insert(val_arena.end(), val.begin(), val.end());
                ++count;
                return true;
            }
            if (e.hash == h && e.key_len == key.size() &&
                std::memcmp(key_arena.data() + e.key_off, key.data(), key.size()) == 0) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct FastBPECore {
    int32_t byte_to_sym[256];
    std::vector<int32_t> sym_to_vocab;
    MergeTable merges;
    bool ignore_merges = false;
    FlatDirectMap direct_map;
    size_t cache_max = 200000;
    std::atomic<size_t> cache_count{0};
    CacheShard shards[kCacheShards];

    FastBPECore() {
        for (int i = 0; i < 256; ++i) byte_to_sym[i] = -1;
    }

    void clear_cache() {
        for (size_t i = 0; i < kCacheShards; ++i) {
            std::lock_guard<std::mutex> lk(shards[i].mu);
            shards[i].clear();
        }
        cache_count.store(0, std::memory_order_relaxed);
    }

    // Encode one UTF-8 piece (raw bytes) into vocab token IDs.
    // Returns true on success; false if BPE produced a symbol outside the vocabulary.
    bool encode_piece_uncached(std::string_view sv, std::vector<int32_t>& dst) const {
        dst.clear();
        const size_t n = sv.size();
        if (n == 0) return true;

        if (ignore_merges) {
            const int32_t direct_id = direct_map.find(sv);
            if (direct_id >= 0) {
                dst.push_back(direct_id);
                return true;
            }
        }

        if (n <= 64) {
            uint32_t syms[64];
            size_t m = n;
            for (size_t i = 0; i < n; ++i) {
                syms[i] = static_cast<uint32_t>(byte_to_sym[static_cast<uint8_t>(sv[i])]);
            }
            while (m > 1) {
                size_t best_i = m;
                uint32_t best_rank = kEmptySym;
                uint32_t best_merged = kEmptySym;
                for (size_t i = 0; i + 1 < m; ++i) {
                    uint32_t r = 0, merged = 0;
                    if (merges.find(syms[i], syms[i + 1], r, merged)) {
                        if (best_i == m || r < best_rank) {
                            best_i = i;
                            best_rank = r;
                            best_merged = merged;
                        }
                    }
                }
                if (best_i == m) break;
                syms[best_i] = best_merged;
                for (size_t k = best_i + 1; k + 1 < m; ++k) {
                    syms[k] = syms[k + 1];
                }
                --m;
            }
            dst.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                const int32_t vid = sym_to_vocab[syms[i]];
                if (vid < 0) return false;
                dst.push_back(vid);
            }
            return true;
        }

        // O(n log n) heap BPE matching strata_tokenizer.Tokenizer._bpe_heap exactly.
        std::vector<uint32_t> syms(n);
        std::vector<int32_t> nxt(n);
        std::vector<int32_t> prv(n);
        for (size_t i = 0; i < n; ++i) {
            syms[i] = static_cast<uint32_t>(byte_to_sym[static_cast<uint8_t>(sv[i])]);
            nxt[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
            prv[i] = static_cast<int32_t>(i) - 1;
        }
        std::vector<HeapItem> heap_buf;
        heap_buf.reserve(n);
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r = 0, merged = 0;
            if (merges.find(syms[i], syms[i + 1], r, merged)) {
                heap_buf.push_back(HeapItem{r, static_cast<uint32_t>(i), syms[i], syms[i + 1], merged});
            }
        }
        std::priority_queue<HeapItem, std::vector<HeapItem>, HeapGreater> pq(HeapGreater{}, std::move(heap_buf));
        while (!pq.empty()) {
            const HeapItem cur = pq.top();
            pq.pop();
            const uint32_t i = cur.pos;
            const int32_t j = nxt[i];
            if (syms[i] != cur.left || j < 0 || syms[static_cast<size_t>(j)] != cur.right) {
                continue;
            }
            syms[i] = cur.merged;
            syms[static_cast<size_t>(j)] = kEmptySym;
            const int32_t k = nxt[static_cast<size_t>(j)];
            nxt[i] = k;
            if (k >= 0) {
                prv[static_cast<size_t>(k)] = static_cast<int32_t>(i);
                uint32_t r2 = 0, m2 = 0;
                if (merges.find(syms[i], syms[static_cast<size_t>(k)], r2, m2)) {
                    pq.push(HeapItem{r2, i, syms[i], syms[static_cast<size_t>(k)], m2});
                }
            }
            const int32_t p = prv[i];
            if (p >= 0) {
                uint32_t r2 = 0, m2 = 0;
                if (merges.find(syms[static_cast<size_t>(p)], syms[i], r2, m2)) {
                    pq.push(HeapItem{r2, static_cast<uint32_t>(p), syms[static_cast<size_t>(p)], syms[i], m2});
                }
            }
        }
        dst.reserve(n / 2 + 1);
        for (int32_t idx = 0; idx >= 0; idx = nxt[static_cast<size_t>(idx)]) {
            const uint32_t s = syms[static_cast<size_t>(idx)];
            if (s == kEmptySym) continue;
            const int32_t vid = sym_to_vocab[s];
            if (vid < 0) return false;
            dst.push_back(vid);
        }
        return true;
    }

    bool encode_piece(std::string_view sv, std::vector<int32_t>& out, std::vector<int32_t>& tmp) {
        if (sv.empty()) return true;
        const uint64_t h = hash_sv(sv);
        const size_t shard_idx = static_cast<size_t>(h) & (kCacheShards - 1);
        CacheShard& shard = shards[shard_idx];
        {
            std::lock_guard<std::mutex> lk(shard.mu);
            if (shard.lookup(sv, h, out)) {
                return true;
            }
        }
        if (!encode_piece_uncached(sv, tmp)) return false;
        out.insert(out.end(), tmp.begin(), tmp.end());
        if (cache_max > 0 && cache_count.load(std::memory_order_relaxed) < cache_max) {
            std::lock_guard<std::mutex> lk(shard.mu);
            if (cache_count.load(std::memory_order_relaxed) < cache_max &&
                shard.insert_if_absent(sv, h, tmp)) {
                cache_count.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return true;
    }
};

struct FastBPEObject {
    PyObject_HEAD
    FastBPECore* core;
};

static void FastBPE_dealloc(FastBPEObject* self) {
    delete self->core;
    self->core = nullptr;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static int FastBPE_init(FastBPEObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {
        const_cast<char*>("tokens"),
        const_cast<char*>("merges"),
        const_cast<char*>("token_types"),
        const_cast<char*>("ignore_merges"),
        const_cast<char*>("cache_max"),
        nullptr
    };
    PyObject* tokens_obj = nullptr;
    PyObject* merges_obj = nullptr;
    PyObject* types_obj = Py_None;
    int ignore_merges = 0;
    Py_ssize_t cache_max = 200000;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|Opn", kwlist,
                                     &tokens_obj, &merges_obj, &types_obj, &ignore_merges, &cache_max)) {
        return -1;
    }

    PyObject* tokens_seq = PySequence_Fast(tokens_obj, "tokens must be a sequence");
    if (!tokens_seq) return -1;
    PyObject* merges_seq = PySequence_Fast(merges_obj, "merges must be a sequence");
    if (!merges_seq) {
        Py_DECREF(tokens_seq);
        return -1;
    }
    PyObject* types_seq = nullptr;
    if (types_obj != Py_None) {
        types_seq = PySequence_Fast(types_obj, "token_types must be a sequence or None");
        if (!types_seq) {
            Py_DECREF(tokens_seq);
            Py_DECREF(merges_seq);
            return -1;
        }
    }

    FastBPECore* core = new (std::nothrow) FastBPECore();
    if (!core) {
        Py_DECREF(tokens_seq);
        Py_DECREF(merges_seq);
        Py_XDECREF(types_seq);
        PyErr_NoMemory();
        return -1;
    }

    const ByteAlphabet& alpha = byte_alphabet();
    core->ignore_merges = (ignore_merges != 0);
    core->cache_max = cache_max > 0 ? static_cast<size_t>(cache_max) : 0;

    const Py_ssize_t n_tokens = PySequence_Fast_GET_SIZE(tokens_seq);
    PyObject** tok_items = PySequence_Fast_ITEMS(tokens_seq);
    const Py_ssize_t n_types = types_seq ? PySequence_Fast_GET_SIZE(types_seq) : 0;
    PyObject** type_items = types_seq ? PySequence_Fast_ITEMS(types_seq) : nullptr;

    std::unordered_map<std::string, uint32_t> str_to_sym;
    str_to_sym.reserve(static_cast<size_t>(n_tokens) + 1024);
    core->sym_to_vocab.reserve(static_cast<size_t>(n_tokens) + 1024);
    if (core->ignore_merges) {
        core->direct_map.init(static_cast<size_t>(n_tokens));
    }

    std::string raw;
    bool ok = true;
    const char* err_msg = nullptr;
    for (Py_ssize_t i = 0; i < n_tokens; ++i) {
        PyObject* item = tok_items[i];
        if (!PyUnicode_Check(item)) {
            ok = false;
            err_msg = "tokens entries must be str";
            break;
        }
        Py_ssize_t slen = 0;
        const char* sptr = PyUnicode_AsUTF8AndSize(item, &slen);
        if (!sptr) {
            PyErr_Clear();
            continue;
        }
        if (!alpha.decode_gpt2_token(sptr, static_cast<size_t>(slen), raw)) {
            // Special tokens outside GPT-2 byte alphabet (e.g. DeepSeek control tokens) are matched before BPE.
            continue;
        }
        auto it = str_to_sym.find(raw);
        if (it == str_to_sym.end()) {
            const uint32_t sym = static_cast<uint32_t>(core->sym_to_vocab.size());
            core->sym_to_vocab.push_back(static_cast<int32_t>(i));
            str_to_sym.emplace(raw, sym);
            if (raw.size() == 1) {
                core->byte_to_sym[static_cast<uint8_t>(raw[0])] = static_cast<int32_t>(sym);
            }
        }
        if (core->ignore_merges) {
            bool allowed = true;
            if (type_items && i < n_types) {
                long ty = PyLong_AsLong(type_items[i]);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    allowed = false;
                } else if (ty == 3 || ty == 4 || ty == 5) {
                    allowed = false;
                }
            }
            if (allowed) {
                core->direct_map.insert(raw, static_cast<int32_t>(i));
            }
        }
    }

    if (ok) {
        for (int b = 0; b < 256; ++b) {
            if (core->byte_to_sym[b] < 0) {
                ok = false;
                err_msg = "vocabulary is missing one or more single-byte GPT-2 symbols";
                break;
            }
        }
    }

    const Py_ssize_t n_merges = PySequence_Fast_GET_SIZE(merges_seq);
    PyObject** merge_items = PySequence_Fast_ITEMS(merges_seq);
    if (ok) {
        core->merges.init(static_cast<size_t>(n_merges));
        std::string raw_l, raw_r, raw_m;
        for (Py_ssize_t r = 0; r < n_merges; ++r) {
            PyObject* item = merge_items[r];
            if (!PyUnicode_Check(item)) {
                ok = false;
                err_msg = "merges entries must be str";
                break;
            }
            Py_ssize_t mlen = 0;
            const char* mptr = PyUnicode_AsUTF8AndSize(item, &mlen);
            if (!mptr) {
                PyErr_Clear();
                ok = false;
                err_msg = "merge entry is not valid UTF-8";
                break;
            }
            const char* sp = static_cast<const char*>(std::memchr(mptr, ' ', static_cast<size_t>(mlen)));
            if (!sp || std::memchr(sp + 1, ' ', static_cast<size_t>((mptr + mlen) - (sp + 1))) != nullptr) {
                ok = false;
                err_msg = "merge entry is not a space-separated pair";
                break;
            }
            const size_t l_len = static_cast<size_t>(sp - mptr);
            const size_t r_len = static_cast<size_t>((mptr + mlen) - (sp + 1));
            if (!alpha.decode_gpt2_token(mptr, l_len, raw_l) ||
                !alpha.decode_gpt2_token(sp + 1, r_len, raw_r)) {
                ok = false;
                err_msg = "merge references symbol outside GPT-2 byte alphabet";
                break;
            }
            auto it_l = str_to_sym.find(raw_l);
            auto it_r = str_to_sym.find(raw_r);
            if (it_l == str_to_sym.end() || it_r == str_to_sym.end()) {
                ok = false;
                err_msg = "merge references token outside vocabulary";
                break;
            }
            const uint32_t sym_l = it_l->second;
            const uint32_t sym_r = it_r->second;
            raw_m.clear();
            raw_m.reserve(raw_l.size() + raw_r.size());
            raw_m.append(raw_l);
            raw_m.append(raw_r);
            uint32_t sym_m = 0;
            auto it_m = str_to_sym.find(raw_m);
            if (it_m != str_to_sym.end()) {
                sym_m = it_m->second;
            } else {
                sym_m = static_cast<uint32_t>(core->sym_to_vocab.size());
                core->sym_to_vocab.push_back(-1);
                str_to_sym.emplace(raw_m, sym_m);
            }
            core->merges.insert(sym_l, sym_r, static_cast<uint32_t>(r), sym_m);
        }
    }

    Py_DECREF(tokens_seq);
    Py_DECREF(merges_seq);
    Py_XDECREF(types_seq);

    if (!ok) {
        delete core;
        PyErr_SetString(PyExc_ValueError, err_msg ? err_msg : "invalid BPE tables");
        return -1;
    }

    delete self->core;
    self->core = core;
    return 0;
}

struct PieceSpan {
    PyObject* obj;
    const char* ptr;
    Py_ssize_t len;
};

static PyObject* FastBPE_encode_pieces(FastBPEObject* self, PyObject* arg) {
    if (!self->core) {
        PyErr_SetString(PyExc_RuntimeError, "FastBPE is not initialized");
        return nullptr;
    }
    PyObject* seq = PySequence_Fast(arg, "pieces must be a sequence");
    if (!seq) return nullptr;

    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n == 0) {
        Py_DECREF(seq);
        return PyList_New(0);
    }

    std::vector<PieceSpan> spans;
    try {
        spans.reserve(static_cast<size_t>(n));
    } catch (const std::bad_alloc&) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }

    PyObject** items = PySequence_Fast_ITEMS(seq);
    bool valid = true;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* s = items[i];
        if (!PyUnicode_Check(s)) {
            valid = false;
            break;
        }
        Py_ssize_t slen = 0;
        const char* sptr = PyUnicode_AsUTF8AndSize(s, &slen);
        if (!sptr) {
            // Lone surrogate or non-UTF8-encodable str: fall back cleanly to Python.
            PyErr_Clear();
            valid = false;
            break;
        }
        Py_INCREF(s);
        spans.push_back(PieceSpan{s, sptr, slen});
    }
    Py_DECREF(seq);

    if (!valid) {
        for (const PieceSpan& sp : spans) Py_DECREF(sp.obj);
        Py_RETURN_NONE;
    }

    // Hold strong reference to self while GIL is released; ZERO Python API calls inside ALLOW_THREADS.
    Py_INCREF(self);
    FastBPECore* core = self->core;

    std::vector<int32_t> out;
    bool ok = true;
    bool oom = false;

    Py_BEGIN_ALLOW_THREADS
    try {
        out.reserve(static_cast<size_t>(n) * 2);
        std::vector<int32_t> tmp;
        tmp.reserve(32);
        for (const PieceSpan& sp : spans) {
            if (!core->encode_piece(std::string_view(sp.ptr, static_cast<size_t>(sp.len)), out, tmp)) {
                ok = false;
                break;
            }
        }
    } catch (const std::bad_alloc&) {
        oom = true;
    }
    Py_END_ALLOW_THREADS

    for (const PieceSpan& sp : spans) Py_DECREF(sp.obj);
    Py_DECREF(self);

    if (oom) return PyErr_NoMemory();
    if (!ok) {
        PyErr_SetString(PyExc_KeyError, "BPE produced a token outside the vocabulary");
        return nullptr;
    }

    PyObject* res = PyList_New(static_cast<Py_ssize_t>(out.size()));
    if (!res) return nullptr;
    for (size_t i = 0; i < out.size(); ++i) {
        PyObject* v = PyLong_FromLong(static_cast<long>(out[i]));
        if (!v) {
            Py_DECREF(res);
            return nullptr;
        }
        PyList_SET_ITEM(res, static_cast<Py_ssize_t>(i), v);
    }
    return res;
}

static PyObject* FastBPE_clear_cache(FastBPEObject* self, PyObject* Py_UNUSED(ignored)) {
    if (self->core) {
        Py_INCREF(self);
        FastBPECore* core = self->core;
        Py_BEGIN_ALLOW_THREADS
        core->clear_cache();
        Py_END_ALLOW_THREADS
        Py_DECREF(self);
    }
    Py_RETURN_NONE;
}

static PyObject* FastBPE_cache_size(FastBPEObject* self, PyObject* Py_UNUSED(ignored)) {
    const size_t sz = self->core ? self->core->cache_count.load(std::memory_order_relaxed) : 0;
    return PyLong_FromSize_t(sz);
}

static PyMethodDef FastBPE_methods[] = {
    {"encode_pieces", reinterpret_cast<PyCFunction>(FastBPE_encode_pieces), METH_O,
     "Encode a sequence of pre-tokenized UTF-8 pieces into token IDs with the GIL released."},
    {"clear_cache", reinterpret_cast<PyCFunction>(FastBPE_clear_cache), METH_NOARGS,
     "Clear this FastBPE instance's thread-safe piece cache."},
    {"cache_size", reinterpret_cast<PyCFunction>(FastBPE_cache_size), METH_NOARGS,
     "Return current cached piece count for this FastBPE instance."},
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject FastBPEType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "_fast_bpe.FastBPE",
    sizeof(FastBPEObject),
    0,
    reinterpret_cast<destructor>(FastBPE_dealloc),
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    Py_TPFLAGS_DEFAULT,
    "GIL-releasing C++17 byte-level BPE encoder.",
    0, 0, 0, 0, 0, 0,
    FastBPE_methods,
    0, 0, 0, 0, 0, 0, 0,
    reinterpret_cast<initproc>(FastBPE_init),
    0,
    PyType_GenericNew,
};

static struct PyModuleDef fast_bpe_module = {
    PyModuleDef_HEAD_INIT,
    "_fast_bpe",
    "Optional GIL-releasing C++17 BPE accelerator for PolyStrata Tokenizer.",
    -1,
    nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__fast_bpe(void) {
    if (PyType_Ready(&FastBPEType) < 0) return nullptr;
    PyObject* m = PyModule_Create(&fast_bpe_module);
    if (!m) return nullptr;
    Py_INCREF(&FastBPEType);
    if (PyModule_AddObject(m, "FastBPE", reinterpret_cast<PyObject*>(&FastBPEType)) < 0) {
        Py_DECREF(&FastBPEType);
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
