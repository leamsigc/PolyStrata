// src/poly/gguf_vocab.hpp - lightweight GGUF v2/v3 tokenizer vocabulary reader for strata-poly.
//
// Reads tokenizer.ggml.{model,pre,tokens,token_type,eos_token_id,eot_token_id,eom_token_id}
// directly from mmapped GGUF bytes (engine.model_views()[0]) or a GGUF file without touching
// upstream Strata core headers. Decodes every token to its raw byte string matching
// terminal/tools/strata_tokenizer.py::token_bytes() bit-for-bit.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace strata::poly {

struct PolyVocabData {
    std::vector<std::string> raw_bytes;
    std::vector<uint8_t> is_special;
    std::vector<int32_t> default_stop_ids;

    bool valid() const { return !raw_bytes.empty() && raw_bytes.size() == is_special.size(); }
};

namespace detail {

enum : uint32_t {
    kGgufU8 = 0,
    kGgufI8 = 1,
    kGgufU16 = 2,
    kGgufI16 = 3,
    kGgufU32 = 4,
    kGgufI32 = 5,
    kGgufF32 = 6,
    kGgufBool = 7,
    kGgufString = 8,
    kGgufArray = 9,
    kGgufU64 = 10,
    kGgufI64 = 11,
    kGgufF64 = 12,
};

inline size_t gguf_scalar_size(uint32_t t) noexcept {
    switch (t) {
        case kGgufU8:
        case kGgufI8:
        case kGgufBool:
            return 1;
        case kGgufU16:
        case kGgufI16:
            return 2;
        case kGgufU32:
        case kGgufI32:
        case kGgufF32:
            return 4;
        case kGgufU64:
        case kGgufI64:
        case kGgufF64:
            return 8;
        default:
            return 0;
    }
}

class MemVocabSource {
public:
    MemVocabSource(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    bool read_bytes(void* dst, size_t n) noexcept {
        if (!data_ || n > size_ - pos_) return false;
        if (n > 0) std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }

    bool skip_bytes(size_t n) noexcept {
        if (!data_ || n > size_ - pos_) return false;
        pos_ += n;
        return true;
    }

    size_t remaining() const noexcept { return data_ ? (size_ - pos_) : 0; }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

class FileVocabSource {
public:
    explicit FileVocabSource(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_.is_open()) return;
        in_.seekg(0, std::ios::end);
        const std::streamoff end = in_.tellg();
        if (end < 0) {
            in_.close();
            return;
        }
        size_ = static_cast<size_t>(end);
        in_.seekg(0, std::ios::beg);
        ok_ = in_.good();
    }

    bool ok() const noexcept { return ok_; }

    bool read_bytes(void* dst, size_t n) {
        if (!ok_ || n > size_ - pos_) {
            ok_ = false;
            return false;
        }
        if (n > 0) {
            in_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
            if (static_cast<size_t>(in_.gcount()) != n) {
                ok_ = false;
                return false;
            }
            pos_ += n;
        }
        return true;
    }

    bool skip_bytes(size_t n) {
        if (!ok_ || n > size_ - pos_) {
            ok_ = false;
            return false;
        }
        if (n > 0) {
            in_.seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!in_.good()) {
                ok_ = false;
                return false;
            }
            pos_ += n;
        }
        return true;
    }

    size_t remaining() const noexcept { return ok_ ? (size_ - pos_) : 0; }

private:
    std::ifstream in_;
    size_t size_ = 0;
    size_t pos_ = 0;
    bool ok_ = false;
};

template <class Source, class T>
bool read_pod(Source& src, T& out) {
    return src.read_bytes(&out, sizeof(out));
}

template <class Source>
bool read_string(Source& src, std::string& out, size_t max_len = (64u << 20)) {
    uint64_t len = 0;
    if (!read_pod(src, len)) return false;
    if (len > max_len || len > src.remaining()) return false;
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !src.read_bytes(out.data(), static_cast<size_t>(len))) return false;
    return true;
}

template <class Source>
bool skip_string(Source& src) {
    uint64_t len = 0;
    if (!read_pod(src, len)) return false;
    if (len > src.remaining()) return false;
    return src.skip_bytes(static_cast<size_t>(len));
}

template <class Source>
bool read_int_scalar(Source& src, uint32_t type, int64_t& out) {
    switch (type) {
        case kGgufU8: {
            uint8_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufI8: {
            int8_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufU16: {
            uint16_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufI16: {
            int16_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufU32: {
            uint32_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufI32: {
            int32_t v = 0;
            if (!read_pod(src, v)) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufU64: {
            uint64_t v = 0;
            if (!read_pod(src, v)) return false;
            if (v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
            out = static_cast<int64_t>(v);
            return true;
        }
        case kGgufI64: {
            int64_t v = 0;
            if (!read_pod(src, v)) return false;
            out = v;
            return true;
        }
        default:
            return false;
    }
}

template <class Source>
bool skip_value(Source& src, uint32_t type, int depth = 0) {
    if (depth > 4) return false;
    const size_t sz = gguf_scalar_size(type);
    if (sz > 0) return src.skip_bytes(sz);
    if (type == kGgufString) return skip_string(src);
    if (type == kGgufArray) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!read_pod(src, elem_type) || !read_pod(src, count)) return false;
        const size_t esz = gguf_scalar_size(elem_type);
        if (esz > 0) {
            if (count > src.remaining() / esz) return false;
            return src.skip_bytes(static_cast<size_t>(count) * esz);
        }
        if (elem_type == kGgufString) {
            if (count > src.remaining() / sizeof(uint64_t)) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_string(src)) return false;
            }
            return true;
        }
        if (elem_type == kGgufArray) {
            if (count > src.remaining() / (sizeof(uint32_t) + sizeof(uint64_t))) return false;
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(src, elem_type, depth + 1)) return false;
            }
            return true;
        }
        return false;
    }
    return false;
}

inline const std::array<int16_t, 324>& gpt2_unicode_to_byte_table() noexcept {
    static const std::array<int16_t, 324> kTable = [] {
        std::array<int16_t, 324> t{};
        t.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; ++b) {
            direct[(size_t) b] = true;
            t[(size_t) b] = static_cast<int16_t>(b);
        }
        for (int b = 0xA1; b <= 0xAC; ++b) {
            direct[(size_t) b] = true;
            t[(size_t) b] = static_cast<int16_t>(b);
        }
        for (int b = 0xAE; b <= 0xFF; ++b) {
            direct[(size_t) b] = true;
            t[(size_t) b] = static_cast<int16_t>(b);
        }
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[(size_t) b]) {
                t[(size_t) (256 + n)] = static_cast<int16_t>(b);
                ++n;
            }
        }
        return t;
    }();
    return kTable;
}

inline std::string decode_gpt2_token(const std::string& tok) {
    const auto& lut = gpt2_unicode_to_byte_table();
    std::string out;
    out.reserve(tok.size());
    const uint8_t* p = reinterpret_cast<const uint8_t*>(tok.data());
    const size_t n = tok.size();
    for (size_t i = 0; i < n;) {
        uint32_t cp = 0;
        const uint8_t c0 = p[i];
        if (c0 < 0x80u) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= n || (p[i + 1] & 0xC0u) != 0x80u) return tok;
            cp = ((uint32_t) (c0 & 0x1Fu) << 6) | (uint32_t) (p[i + 1] & 0x3Fu);
            if (cp < 0x80u) return tok;
            i += 2;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= n || (p[i + 1] & 0xC0u) != 0x80u || (p[i + 2] & 0xC0u) != 0x80u) return tok;
            cp = ((uint32_t) (c0 & 0x0Fu) << 12) | ((uint32_t) (p[i + 1] & 0x3Fu) << 6) |
                 (uint32_t) (p[i + 2] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return tok;
            i += 3;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= n || (p[i + 1] & 0xC0u) != 0x80u || (p[i + 2] & 0xC0u) != 0x80u ||
                (p[i + 3] & 0xC0u) != 0x80u)
                return tok;
            cp = ((uint32_t) (c0 & 0x07u) << 18) | ((uint32_t) (p[i + 1] & 0x3Fu) << 12) |
                 ((uint32_t) (p[i + 2] & 0x3Fu) << 6) | (uint32_t) (p[i + 3] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return tok;
            i += 4;
        } else {
            return tok;
        }
        if (cp >= lut.size() || lut[(size_t) cp] < 0) return tok;
        out.push_back(static_cast<char>(static_cast<uint8_t>(lut[(size_t) cp])));
    }
    return out;
}

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

inline std::string decode_spm_token(const std::string& tok, int32_t token_type, bool has_token_type) {
    if ((!has_token_type || token_type == 6) && tok.size() == 6 && tok[0] == '<' && tok[1] == '0' &&
        tok[2] == 'x' && tok[5] == '>') {
        const int hi = hex_nibble(tok[3]);
        const int lo = hex_nibble(tok[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }
    std::string out;
    out.reserve(tok.size());
    const size_t n = tok.size();
    for (size_t i = 0; i < n; ++i) {
        if (i + 2 < n && static_cast<uint8_t>(tok[i]) == 0xE2u &&
            static_cast<uint8_t>(tok[i + 1]) == 0x96u && static_cast<uint8_t>(tok[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 2;
        } else {
            out.push_back(tok[i]);
        }
    }
    return out;
}

template <class Source>
bool parse_gguf_vocab_impl(Source& src, PolyVocabData& out, std::string* err) {
    out = PolyVocabData{};
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        out = PolyVocabData{};
        return false;
    };

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_pod(src, magic) || !read_pod(src, version) || !read_pod(src, n_tensors) || !read_pod(src, n_kv)) {
        return fail("GGUF header is truncated");
    }
    if (magic != 0x46554747u) return fail("not a GGUF file (bad magic)");
    if (version != 2u && version != 3u) return fail("unsupported GGUF version (expected v2 or v3)");
    (void) n_tensors;
    // Every KV entry is at least an 8-byte key length + 4-byte value type.
    if (n_kv > src.remaining() / 12u) return fail("GGUF metadata KV count exceeds file size");

    std::string model_name;
    std::string pre_name;
    std::vector<std::string> raw_tokens;
    std::vector<int32_t> token_types;
    int64_t eos_id = -1;
    int64_t eot_id = -1;
    int64_t eom_id = -1;

    static constexpr uint64_t kMaxVocabTokens = 1u << 23;   // 8M safety cap
    std::string key;
    for (uint64_t i = 0; i < n_kv; ++i) {
        if (!read_string(src, key, 1u << 16)) return fail("GGUF metadata key truncated");
        uint32_t vtype = 0;
        if (!read_pod(src, vtype)) return fail("GGUF metadata value type truncated");

        if (key == "tokenizer.ggml.model" && vtype == kGgufString) {
            if (!read_string(src, model_name, 4096)) return fail("GGUF tokenizer.ggml.model truncated");
        } else if (key == "tokenizer.ggml.pre" && vtype == kGgufString) {
            if (!read_string(src, pre_name, 4096)) return fail("GGUF tokenizer.ggml.pre truncated");
        } else if (key == "tokenizer.ggml.tokens" && vtype == kGgufArray) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(src, elem_type) || !read_pod(src, count)) return fail("GGUF tokens array header truncated");
            if (elem_type != kGgufString) return fail("GGUF tokenizer.ggml.tokens is not a string array");
            if (count == 0 || count > kMaxVocabTokens || count > src.remaining() / sizeof(uint64_t)) {
                return fail("GGUF tokenizer.ggml.tokens has invalid length");
            }
            raw_tokens.resize(static_cast<size_t>(count));
            for (uint64_t j = 0; j < count; ++j) {
                if (!read_string(src, raw_tokens[static_cast<size_t>(j)], 1u << 16)) {
                    return fail("GGUF tokenizer.ggml.tokens element truncated");
                }
            }
        } else if (key == "tokenizer.ggml.token_type" && vtype == kGgufArray) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(src, elem_type) || !read_pod(src, count)) {
                return fail("GGUF token_type array header truncated");
            }
            const size_t esz = gguf_scalar_size(elem_type);
            if (esz == 0 || elem_type == kGgufF32 || elem_type == kGgufF64 || elem_type == kGgufBool) {
                return fail("GGUF tokenizer.ggml.token_type is not an integer array");
            }
            if (count > kMaxVocabTokens || count > src.remaining() / esz) {
                return fail("GGUF tokenizer.ggml.token_type has invalid length");
            }
            token_types.resize(static_cast<size_t>(count));
            for (uint64_t j = 0; j < count; ++j) {
                int64_t tv = 0;
                if (!read_int_scalar(src, elem_type, tv)) return fail("GGUF token_type element truncated");
                token_types[static_cast<size_t>(j)] = static_cast<int32_t>(tv);
            }
        } else if (key == "tokenizer.ggml.eos_token_id" && gguf_scalar_size(vtype) > 0 &&
                   vtype != kGgufF32 && vtype != kGgufF64 && vtype != kGgufBool) {
            if (!read_int_scalar(src, vtype, eos_id)) return fail("GGUF eos_token_id truncated");
        } else if (key == "tokenizer.ggml.eot_token_id" && gguf_scalar_size(vtype) > 0 &&
                   vtype != kGgufF32 && vtype != kGgufF64 && vtype != kGgufBool) {
            if (!read_int_scalar(src, vtype, eot_id)) return fail("GGUF eot_token_id truncated");
        } else if (key == "tokenizer.ggml.eom_token_id" && gguf_scalar_size(vtype) > 0 &&
                   vtype != kGgufF32 && vtype != kGgufF64 && vtype != kGgufBool) {
            if (!read_int_scalar(src, vtype, eom_id)) return fail("GGUF eom_token_id truncated");
        } else {
            if (!skip_value(src, vtype)) return fail("GGUF metadata value truncated or unknown type");
        }
    }

    if (raw_tokens.empty()) return fail("GGUF omits tokenizer.ggml.tokens");

    const bool is_spm = (pre_name == "gemma4") || (!model_name.empty() && model_name != "gpt2");
    const bool has_types = !token_types.empty();
    const size_t n_tok = raw_tokens.size();
    out.raw_bytes.resize(n_tok);
    out.is_special.assign(n_tok, 0);

    for (size_t i = 0; i < n_tok; ++i) {
        const int32_t tt = (has_types && i < token_types.size()) ? token_types[i] : 1;
        if (tt == 2 || tt == 3 || tt == 4 || tt == 5) {
            out.is_special[i] = 1;
            out.raw_bytes[i] = std::move(raw_tokens[i]);
        } else if (is_spm) {
            out.raw_bytes[i] = decode_spm_token(raw_tokens[i], tt, has_types);
        } else {
            out.raw_bytes[i] = decode_gpt2_token(raw_tokens[i]);
        }
    }

    for (int64_t sid : {eos_id, eot_id, eom_id}) {
        if (sid >= 0 && sid <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            const int32_t id32 = static_cast<int32_t>(sid);
            if (std::find(out.default_stop_ids.begin(), out.default_stop_ids.end(), id32) ==
                out.default_stop_ids.end()) {
                out.default_stop_ids.push_back(id32);
            }
        }
    }
    return true;
}

}  // namespace detail

/// Parse tokenizer vocabulary metadata from an in-memory GGUF v2/v3 byte range.
/// Never throws; returns false cleanly on truncated data or GGUFs without tokenizer.ggml.tokens.
inline bool read_gguf_vocab(const uint8_t* data, size_t size, PolyVocabData& out, std::string* err = nullptr) {
    if (!data || size < 24) {
        out = PolyVocabData{};
        if (err) *err = "GGUF buffer is empty or truncated";
        return false;
    }
    try {
        detail::MemVocabSource src(data, size);
        return detail::parse_gguf_vocab_impl(src, out, err);
    } catch (...) {
        out = PolyVocabData{};
        if (err) *err = "out of memory reading GGUF vocab";
        return false;
    }
}

/// Streaming file fallback for metadata-only GGUF shards (e.g. split shard 0 with 0 tensors).
/// Reads only the header and KV metadata section, never tensor payloads.
inline bool read_gguf_vocab_file(const std::string& path, PolyVocabData& out, std::string* err = nullptr) {
    if (path.empty()) {
        out = PolyVocabData{};
        if (err) *err = "empty GGUF path";
        return false;
    }
    try {
        detail::FileVocabSource src(path);
        if (!src.ok()) {
            out = PolyVocabData{};
            if (err) *err = "cannot open GGUF file";
            return false;
        }
        return detail::parse_gguf_vocab_impl(src, out, err);
    } catch (...) {
        out = PolyVocabData{};
        if (err) *err = "error reading GGUF vocab file";
        return false;
    }
}

}  // namespace strata::poly
