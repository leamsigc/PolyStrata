// src/poly/grammar_test.cpp - Standalone CPU unit tests & 248K-vocab latency micro-benchmark
// for PolyStrata's XGrammar v0.2.9 constrained decoding engine (gguf_vocab.hpp, grammar.*, sampler.hpp).
#define STRATA_POLY_SAMPLER_STANDALONE 1

#include "gguf_vocab.hpp"
#include "grammar.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::poly {
struct GrammarCacheTest {
    static std::unique_lock<std::mutex> hold_compiler(PolyGrammarEngine& engine) {
        return std::unique_lock<std::mutex>(engine.compile_mu_);
    }
};

int most_likely(const float* logits, int n) {
    if (n <= 0) return 0;
    int best = 0;
    float mx = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
            best = i;
        }
    }
    return best;
}
}  // namespace strata::poly

namespace {

using namespace strata::poly;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

inline bool bit_allowed(const int32_t* mask, int32_t id) {
    if (!mask) return true;
    return ((static_cast<uint32_t>(mask[id >> 5]) >> (id & 31)) & 1u) != 0u;
}

// Helper vocabulary for functional tests:
//   0..255 : all 256 raw single-byte tokens
//   256..  : useful multi-byte tokens (JSON keywords, CJK, multi-char escapes) + special tokens
struct TestVocab {
    PolyVocabData data;
    std::unordered_map<std::string, int32_t> tok_id;
    int32_t id_eos = -1;
    int32_t id_think = -1;
    int32_t id_end_think = -1;
    int32_t id_tool_call = -1;
    int32_t id_end_tool_call = -1;
    int32_t id_unused = -1;
    int32_t id_cjk_hello = -1;     // "你好"
    int32_t id_bad_escape = -1;    // "\\q"
    int32_t id_good_escape = -1;   // "\\n"
    int32_t id_unicode_esc = -1;   // "\\u4e2d"
    int n_vocab = 0;               // padded above raw_bytes.size()

    int32_t add(const std::string& bytes, bool special) {
        const int32_t id = static_cast<int32_t>(data.raw_bytes.size());
        data.raw_bytes.push_back(bytes);
        data.is_special.push_back(special ? 1u : 0u);
        if (!special) tok_id[bytes] = id;
        return id;
    }

    std::vector<int32_t> encode_bytes(const std::string& s) const {
        std::vector<int32_t> ids;
        ids.reserve(s.size());
        for (unsigned char c : s) ids.push_back(static_cast<int32_t>(c));
        return ids;
    }
};

TestVocab make_test_vocab() {
    TestVocab tv;
    for (int b = 0; b < 256; ++b) {
        tv.add(std::string(1, static_cast<char>(b)), false);
    }
    // Common JSON multi-byte pieces (including merged pretty-print indent tokens)
    for (const char* s : {"\":", "\",", "{\"", "\"}", "true", "false", "null", "speech", "tool_calls", "name",
                          "arguments", "search", "play", "stop", "children", "value", "kind", "items", "\\\"",
                          "\\\\", "\n      ", "\n        "}) {
        tv.add(s, false);
    }
    tv.id_cjk_hello = tv.add("\xE4\xBD\xA0\xE5\xA5\xBD", false);   // "你好"
    tv.id_bad_escape = tv.add("\\q", false);
    tv.id_good_escape = tv.add("\\n", false);
    tv.id_unicode_esc = tv.add("\\u4e2d", false);

    // Special / control / user-defined / unused tokens
    tv.id_eos = tv.add("<|im_end|>", true);
    tv.id_think = tv.add("<think>", true);
    tv.id_end_think = tv.add("</think>", true);
    tv.id_tool_call = tv.add("<tool_call>", true);
    tv.id_end_tool_call = tv.add("</tool_call>", true);
    tv.id_unused = tv.add("<|unused_0|>", true);
    tv.data.default_stop_ids = {tv.id_eos};
    tv.n_vocab = static_cast<int>(tv.data.raw_bytes.size()) + 19;   // deliberate non-multiple-of-32 padding
    return tv;
}

bool feed_string_bytes(PolyGrammarState& st, const TestVocab& tv, const std::string& s, bool check_mask = true) {
    for (int32_t id : tv.encode_bytes(s)) {
        if (check_mask) {
            const int32_t* m = st.next_bitmask();
            if (!bit_allowed(m, id)) return false;
        }
        if (!st.accept(id)) return false;
    }
    return true;
}

void test_grammar_cache() {
    const auto tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {}, 2);
    const std::string schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
    double ms = 0;
    std::string err;
    CHECK(eng.compile("g", "json_schema", true, schema, ms, err));

    // Hold the compiler as a cold miss would. Both hot paths must finish before we release it.
    auto busy = GrammarCacheTest::hold_compiler(eng);
    auto hit = std::async(std::launch::async, [&] {
        return eng.compile("g", "json_schema", true, schema, ms, err) && ms == 0.0 &&
               eng.create_state("g", {}) != nullptr;
    });
    const auto status = hit.wait_for(std::chrono::seconds(5));
    busy.unlock();
    CHECK(status == std::future_status::ready);
    CHECK(hit.get());

    auto original = eng.create_state("g", {});
    CHECK(original);
    CHECK(eng.compile("g", "json_schema", true, R"({"type":"array","items":{"type":"integer"}})", ms, err));
    auto replacement = eng.create_state("g", {});
    CHECK(replacement && feed_string_bytes(*replacement, tv, "[1]"));
    CHECK(feed_string_bytes(*original, tv, R"({"a":1})"));
    CHECK(eng.cache_size() == 1);

    // The kind and strict flag are part of the key even with identical payload bytes.
    CHECK(eng.compile("g", "json_object", false, schema, ms, err));
    auto object = eng.create_state("g", {});
    CHECK(object && feed_string_bytes(*object, tv, "{}"));
    CHECK(eng.compile("g", "json_schema", false, schema, ms, err));
    auto loose = eng.create_state("g", {});
    CHECK(loose && !feed_string_bytes(*loose, tv, "{}"));
    loose = eng.create_state("g", {});
    CHECK(loose && feed_string_bytes(*loose, tv, R"({"a":1,"extra":2})"));
    CHECK(eng.compile("g", "json_schema", true, schema, ms, err));
    CHECK(!eng.compile("g", "json_schema", true, "{", ms, err));
    auto strict = eng.create_state("g", {});
    CHECK(strict && !feed_string_bytes(*strict, tv, R"({"a":1,"extra":2})"));
    CHECK(eng.cache_size() == 1);
}

void test_empty_stop_ids() {
    auto tv = make_test_vocab();
    tv.data.default_stop_ids.clear();
    for (const auto& ids : std::vector<std::vector<int32_t>>{{}, {-1, tv.n_vocab}}) {
        bool rejected = false;
        try {
            PolyGrammarEngine eng(tv.data, tv.n_vocab, ids);
        } catch (const std::invalid_argument& e) {
            rejected = std::string(e.what()).find("stop token") != std::string::npos;
        }
        CHECK(rejected);
    }
}

// ---- Test 1: Complex nested JSON Schema + error handling + LRU & set_stop_tokens ----
void test_complex_json_schema() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);

    const std::string schema = R"json({
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "value": { "anyOf": [{"type": "integer"}, {"type": "string"}] },
                    "kind": { "const": "node" },
                    "tag": { "enum": ["a", "b"] },
                    "children": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/Node" }
                    }
                },
                "required": ["value", "kind", "children"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/Node"
    })json";

    double ms_cold = -1.0, ms_warm = -1.0;
    std::string err;
    CHECK(eng.compile("nested", "json_schema", true, schema, ms_cold, err));
    CHECK(ms_cold >= 0.0);
    CHECK(eng.compile("nested", "json_schema", true, schema, ms_warm, err));
    CHECK(ms_warm == 0.0);
    CHECK(eng.cache_size() == 1);

    // Valid recursive JSON matching schema (both branches of anyOf + recursive $ref)
    {
        auto st = eng.create_state("nested", GrammarTrigger{});
        CHECK(st != nullptr);
        const std::string valid =
            R"({"value": 42, "kind": "node", "tag": "a", "children": [{"value": "leaf", "kind": "node", "children": []}]})";
        CHECK(feed_string_bytes(*st, tv, valid));
        const int32_t* m = st->next_bitmask();
        CHECK(bit_allowed(m, tv.id_eos));
        CHECK(!bit_allowed(m, tv.id_tool_call));
        CHECK(st->accept(tv.id_eos));
        CHECK(st->is_terminated());
    }

    // Pretty-printed nested JSON with 6-space / 8-space indents (both byte-by-byte and merged indent tokens),
    // and blocking of >16 consecutive whitespace characters (17th space rejected).
    {
        auto st = eng.create_state("nested", GrammarTrigger{});
        CHECK(st != nullptr);
        const std::string pretty =
            "{\n"
            "  \"value\": 42,\n"
            "  \"kind\": \"node\",\n"
            "  \"children\": [\n"
            "    {\n"
            "      \"value\": \"leaf\",\n"
            "      \"kind\": \"node\",\n"
            "      \"children\": [\n"
            "        {\n"
            "        \"value\": 0,\n"
            "        \"kind\": \"node\",\n"
            "        \"children\": []\n"
            "        }\n"
            "      ]\n"
            "    }\n"
            "  ]\n"
            "}";
        CHECK(feed_string_bytes(*st, tv, pretty));
        CHECK(bit_allowed(st->next_bitmask(), tv.id_eos));
        CHECK(st->accept(tv.id_eos));
        CHECK(st->is_terminated());

        // Merged indent BPE tokens ("\n      " = 7 chars, "\n        " = 9 chars) must be allowed
        auto st_tok = eng.create_state("nested", GrammarTrigger{});
        CHECK(st_tok != nullptr);
        CHECK(st_tok->accept(static_cast<int32_t>('{')));
        const int32_t id_indent6 = tv.tok_id.at("\n      ");
        const int32_t id_indent8 = tv.tok_id.at("\n        ");
        const int32_t* m_ws = st_tok->next_bitmask();
        CHECK(bit_allowed(m_ws, id_indent6));
        CHECK(bit_allowed(m_ws, id_indent8));
        CHECK(st_tok->accept(id_indent8));
        CHECK(feed_string_bytes(*st_tok, tv, R"("value": 1, "kind": "node", "children": [])"));
        CHECK(st_tok->accept(id_indent6));
        CHECK(st_tok->accept(static_cast<int32_t>('}')));
        CHECK(st_tok->accept(tv.id_eos));
        CHECK(st_tok->is_terminated());

        // >16 consecutive whitespace characters must be blocked (16 spaces allowed, 17th blocked)
        auto st_lim = eng.create_state("nested", GrammarTrigger{});
        CHECK(st_lim != nullptr);
        CHECK(st_lim->accept(static_cast<int32_t>('{')));
        CHECK(feed_string_bytes(*st_lim, tv, std::string(16, ' ')));
        const int32_t* m_lim = st_lim->next_bitmask();
        CHECK(!bit_allowed(m_lim, static_cast<int32_t>(' ')));
        CHECK(!bit_allowed(m_lim, static_cast<int32_t>('\n')));
        CHECK(!st_lim->accept(static_cast<int32_t>(' ')));
        CHECK(bit_allowed(m_lim, static_cast<int32_t>('"')));
    }

    // Invalid extra key when additionalProperties: false
    {
        auto st = eng.create_state("nested", GrammarTrigger{});
        CHECK(st != nullptr);
        CHECK(feed_string_bytes(*st, tv, R"({"value": 1, "kind": "node", "children": [])"));
        // Comma followed by unknown key "extra" must fail
        CHECK(!feed_string_bytes(*st, tv, R"(, "extra": 2})"));
    }

    // Invalid enum value
    {
        auto st = eng.create_state("nested", GrammarTrigger{});
        CHECK(st != nullptr);
        CHECK(feed_string_bytes(*st, tv, R"({"value": 1, "kind": "node", "tag": ")"));
        const int32_t* m = st->next_bitmask();
        CHECK(bit_allowed(m, static_cast<int32_t>('a')));
        CHECK(bit_allowed(m, static_cast<int32_t>('b')));
        CHECK(!bit_allowed(m, static_cast<int32_t>('c')));
    }

    // Malformed schema and unsupported kind must fail cleanly without crashing
    {
        double bad_ms = 0.0;
        std::string bad_err;
        CHECK(!eng.compile("bad_json", "json_schema", true, "{not valid json", bad_ms, bad_err));
        CHECK(!bad_err.empty());
        bad_err.clear();
        CHECK(!eng.compile("bad_kind", "ebnf_unsupported", true, "{}", bad_ms, bad_err));
        CHECK(!bad_err.empty());
        CHECK(eng.create_state("missing_gid", GrammarTrigger{}) == nullptr);
    }

    // set_stop_tokens: unchanged is a no-op (cache preserved); changed clears cache; out-of-range rejected
    {
        std::string serr;
        CHECK(!eng.set_stop_tokens({}, serr));
        CHECK(!eng.set_stop_tokens({-1}, serr));
        CHECK(!eng.set_stop_tokens({tv.n_vocab}, serr));
        CHECK(eng.set_stop_tokens({tv.id_eos}, serr));
        CHECK(eng.cache_size() == 1);

        // LRU eviction beyond 64 entries
        for (int i = 0; i < 70; ++i) {
            double cms = 0.0;
            std::string cerr;
            CHECK(eng.compile("lru_" + std::to_string(i), "json_object", false, "", cms, cerr));
        }
        CHECK(eng.cache_size() == PolyGrammarEngine::kMaxCacheEntries);
        CHECK(eng.create_state("nested", GrammarTrigger{}) == nullptr);   // evicted
        CHECK(eng.create_state("lru_69", GrammarTrigger{}) != nullptr);   // retained

        // Changing stop tokens rebuilds compiler and clears cache
        CHECK(eng.set_stop_tokens({tv.id_eos, tv.id_unused}, serr));
        CHECK(eng.cache_size() == 0);
    }
    std::printf("[PASS] test_complex_json_schema\n");
}

// ---- Test 2: UTF-8 / CJK strings & JSON escape sequences + special token blocking ----
void test_utf8_escapes_and_special_blocking() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    const std::string schema = R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]})";
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("utf8", "json_schema", true, schema, cms, err));

    auto st = eng.create_state("utf8", GrammarTrigger{});
    CHECK(st != nullptr);
    CHECK(feed_string_bytes(*st, tv, R"({"text":")"));

    // Inside a JSON string: CJK multi-byte token, valid escapes allowed; bad escape, C0 control, and special tokens blocked
    const int32_t* m = st->next_bitmask();
    CHECK(bit_allowed(m, tv.id_cjk_hello));
    CHECK(bit_allowed(m, tv.id_good_escape));
    CHECK(bit_allowed(m, tv.id_unicode_esc));
    CHECK(bit_allowed(m, tv.tok_id.at("\\\"")));
    CHECK(bit_allowed(m, tv.tok_id.at("\\\\")));
    CHECK(!bit_allowed(m, tv.id_bad_escape));
    CHECK(!bit_allowed(m, 0x01));   // unescaped control char
    CHECK(!bit_allowed(m, 0x0A));   // raw newline inside JSON string
    CHECK(!bit_allowed(m, tv.id_tool_call));
    CHECK(!bit_allowed(m, tv.id_end_tool_call));
    CHECK(!bit_allowed(m, tv.id_think));
    CHECK(!bit_allowed(m, tv.id_end_think));
    CHECK(!bit_allowed(m, tv.id_unused));
    // Padded token IDs >= raw_bytes.size() must also be masked to 0
    for (int32_t pad_id = static_cast<int32_t>(tv.data.raw_bytes.size()); pad_id < tv.n_vocab; ++pad_id) {
        CHECK(!bit_allowed(m, pad_id));
    }

    // Accept CJK + valid escapes + UTF-8 bytes of "世界" (\xE4\xB8\x96\xE7\x95\x8C)
    CHECK(st->accept(tv.id_cjk_hello));
    CHECK(st->accept(tv.tok_id.at("\\\"")));
    CHECK(st->accept(tv.tok_id.at("\\\\")));
    CHECK(st->accept(tv.id_good_escape));
    CHECK(st->accept(tv.id_unicode_esc));
    CHECK(feed_string_bytes(*st, tv, "\xE4\xB8\x96\xE7\x95\x8C\"}"));
    CHECK(bit_allowed(st->next_bitmask(), tv.id_eos));
    CHECK(st->accept(tv.id_eos));
    CHECK(st->is_terminated());
    std::printf("[PASS] test_utf8_escapes_and_special_blocking\n");
}

// ---- Test 3: json_object mode ----
void test_json_object() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("obj", "json_object", false, "", cms, err));

    auto st = eng.create_state("obj", GrammarTrigger{});
    CHECK(st != nullptr);
    const int32_t* m0 = st->next_bitmask();
    CHECK(bit_allowed(m0, static_cast<int32_t>('{')));
    CHECK(!bit_allowed(m0, static_cast<int32_t>('[')));
    CHECK(!bit_allowed(m0, static_cast<int32_t>('"')));
    CHECK(!bit_allowed(m0, static_cast<int32_t>('1')));
    CHECK(!bit_allowed(m0, tv.tok_id.at("true")));
    CHECK(!bit_allowed(m0, tv.tok_id.at("null")));
    CHECK(!bit_allowed(m0, tv.id_eos));

    CHECK(feed_string_bytes(*st, tv, R"({"any_key": [1, true, null, {"nested": "ok"}]})"));
    CHECK(bit_allowed(st->next_bitmask(), tv.id_eos));
    CHECK(st->accept(tv.id_eos));
    CHECK(st->is_terminated());

    // json_object also allows 8-space pretty indent and blocks 17th consecutive whitespace char
    {
        auto st_ws = eng.create_state("obj", GrammarTrigger{});
        CHECK(st_ws != nullptr);
        CHECK(st_ws->accept(static_cast<int32_t>('{')));
        CHECK(st_ws->accept(tv.tok_id.at("\n        ")));
        CHECK(feed_string_bytes(*st_ws, tv, R"("a":)"));
        CHECK(feed_string_bytes(*st_ws, tv, std::string(16, ' ')));
        CHECK(!bit_allowed(st_ws->next_bitmask(), static_cast<int32_t>(' ')));
        CHECK(!st_ws->accept(static_cast<int32_t>(' ')));
        CHECK(feed_string_bytes(*st_ws, tv, "1\n      }"));
        CHECK(st_ws->accept(tv.id_eos));
        CHECK(st_ws->is_terminated());
    }
    std::printf("[PASS] test_json_object\n");
}

// ---- Test 4: Linger Voice Live schema ----
void test_linger_voice_live_schema() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);

    const std::string linger_schema = R"json({
        "type": "object",
        "properties": {
            "speech": { "type": "string" },
            "tool_calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "enum": ["search", "play", "stop"] },
                        "arguments": { "type": "object" }
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["speech", "tool_calls"],
        "additionalProperties": false
    })json";

    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("linger_voice", "json_schema", true, linger_schema, cms, err));

    GrammarTrigger trig;
    trig.end_id = tv.id_end_think;
    auto st = eng.create_state("linger_voice", trig);
    CHECK(st != nullptr);
    CHECK(st->in_thinking());
    CHECK(!st->needs_mask());
    CHECK(st->next_bitmask() == nullptr);

    // Thinking tokens flow freely until </think>
    CHECK(st->accept(static_cast<int32_t>('h')));
    CHECK(st->accept(static_cast<int32_t>('i')));
    CHECK(st->accept(tv.id_end_think));
    CHECK(st->active());
    CHECK(st->needs_mask());

    // Immediately after </think>: <tool_call> MUST be masked to 0, '{' allowed
    const int32_t* m_after_think = st->next_bitmask();
    CHECK(m_after_think != nullptr);
    CHECK(!bit_allowed(m_after_think, tv.id_tool_call));
    CHECK(!bit_allowed(m_after_think, tv.id_end_tool_call));
    CHECK(bit_allowed(m_after_think, static_cast<int32_t>('{')));

    const std::string reply =
        R"({"speech": "Playing jazz now.", "tool_calls": [{"name": "play", "arguments": {"genre": "jazz"}}]})";
    CHECK(feed_string_bytes(*st, tv, reply));

    // Immediately after closing '}': <tool_call> MUST still be masked to 0, EOS allowed
    const int32_t* m_after_close = st->next_bitmask();
    CHECK(m_after_close != nullptr);
    CHECK(!bit_allowed(m_after_close, tv.id_tool_call));
    CHECK(!bit_allowed(m_after_close, tv.id_end_tool_call));
    CHECK(bit_allowed(m_after_close, tv.id_eos));

    // After EOS: terminated; post-termination guard returns stop_only_mask_
    CHECK(st->accept(tv.id_eos));
    CHECK(st->is_terminated());
    const int32_t* m_term = st->next_bitmask();
    CHECK(m_term != nullptr);
    CHECK(bit_allowed(m_term, tv.id_eos));
    CHECK(!bit_allowed(m_term, tv.id_tool_call));
    CHECK(!bit_allowed(m_term, static_cast<int32_t>('{')));
    CHECK(!st->accept(static_cast<int32_t>('{')));
    std::printf("[PASS] test_linger_voice_live_schema\n");
}

// ---- Test 5: 3-state thinking gate ----
void test_thinking_gate() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("obj", "json_object", false, "", cms, err));

    // 5a. Immediate kActive
    {
        auto st = eng.create_state("obj", GrammarTrigger{});
        CHECK(st->active());
        CHECK(st->needs_mask());
        CHECK(bit_allowed(st->next_bitmask(), static_cast<int32_t>('{')));
        CHECK(!bit_allowed(st->next_bitmask(), tv.id_think));
    }

    // 5b. kInThinking with ban_while_thinking
    {
        GrammarTrigger trig;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_tool_call, tv.id_end_tool_call};
        auto st = eng.create_state("obj", trig);
        CHECK(st->in_thinking());
        CHECK(st->needs_mask());
        const int32_t* m = st->next_bitmask();
        CHECK(m != nullptr);
        CHECK(!bit_allowed(m, tv.id_tool_call));
        CHECK(!bit_allowed(m, tv.id_end_tool_call));
        CHECK(bit_allowed(m, static_cast<int32_t>('x')));
        CHECK(bit_allowed(m, tv.id_end_think));
        CHECK(st->accept(tv.id_end_think));
        CHECK(st->active());
        CHECK(!bit_allowed(st->next_bitmask(), static_cast<int32_t>('x')));
        CHECK(bit_allowed(st->next_bitmask(), static_cast<int32_t>('{')));
    }

    // 5c. kMaybeThinking -> Branch 1: model emits <think> first
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_tool_call};
        auto st = eng.create_state("obj", trig);
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(st->needs_mask());
        const int32_t* m0 = st->next_bitmask();
        CHECK(bit_allowed(m0, tv.id_think));
        CHECK(bit_allowed(m0, static_cast<int32_t>('{')));
        CHECK(!bit_allowed(m0, tv.id_tool_call));
        CHECK(!bit_allowed(m0, static_cast<int32_t>('a')));

        CHECK(st->accept(tv.id_think));
        CHECK(st->in_thinking());
        const int32_t* m1 = st->next_bitmask();
        CHECK(m1 != nullptr);
        CHECK(!bit_allowed(m1, tv.id_tool_call));
        CHECK(bit_allowed(m1, static_cast<int32_t>('a')));
        CHECK(st->accept(static_cast<int32_t>('a')));
        CHECK(st->accept(tv.id_end_think));
        CHECK(st->active());
        CHECK(feed_string_bytes(*st, tv, R"({"k":1})"));
        CHECK(st->accept(tv.id_eos));
        CHECK(st->is_terminated());
    }

    // 5d. kMaybeThinking -> Branch 2: model skips <think> and emits '{' directly
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        auto st = eng.create_state("obj", trig);
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(st->accept(static_cast<int32_t>('{')));
        CHECK(st->active());
        CHECK(feed_string_bytes(*st, tv, R"("k":2})"));
        CHECK(st->accept(tv.id_eos));
        CHECK(st->is_terminated());
    }
    std::printf("[PASS] test_thinking_gate\n");
}

// ---- Test 6: Speculative prune_drafts + Rollback + Sampler::verify_leviathan ----
void test_speculative_prune_rollback_leviathan() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    const std::string schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})";
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("spec", "json_schema", true, schema, cms, err));

    auto st = eng.create_state("spec", GrammarTrigger{});
    CHECK(st != nullptr);

    const int32_t bsz = xgrammar::GetBitmaskSize(tv.n_vocab);
    const int32_t* m_before = st->next_bitmask();
    std::vector<int32_t> snap(m_before, m_before + bsz);

    // Draft chain: '{', '"', 'x' (illegal key! only 'a' allowed), '"'
    const int32_t drafts1[4] = {'{', '"', 'x', '"'};
    CHECK(st->prune_drafts(drafts1, 4) == 2);

    // State must be completely unchanged after prune_drafts rollback
    const int32_t* m_after = st->next_bitmask();
    CHECK(std::memcmp(snap.data(), m_after, static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);

    // Draft starting with special token <tool_call> must prune to 0 cleanly
    const int32_t drafts_sp[2] = {tv.id_tool_call, '{'};
    CHECK(st->prune_drafts(drafts_sp, 2) == 0);

    // Full valid draft chain including EOS
    const std::vector<int32_t> full_valid = {'{', '"', 'a', '"', ':', '7', '}', tv.id_eos};
    CHECK(st->prune_drafts(full_valid.data(), static_cast<int>(full_valid.size())) ==
          static_cast<int>(full_valid.size()));
    CHECK(!st->is_terminated());

    // Explicit accept + rollback
    CHECK(st->accept('{'));
    CHECK(st->accept('"'));
    st->rollback(2);
    const int32_t* m_rb = st->next_bitmask();
    CHECK(std::memcmp(snap.data(), m_rb, static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);

    // Advance to {"a": and verify Leviathan with grammar_mask
    CHECK(feed_string_bytes(*st, tv, R"({"a":)"));
    const int32_t* gmask = st->next_bitmask();
    CHECK(gmask != nullptr);
    CHECK(bit_allowed(gmask, static_cast<int32_t>('5')));
    CHECK(!bit_allowed(gmask, static_cast<int32_t>('z')));

    std::vector<float> logits(static_cast<size_t>(tv.n_vocab), -2.0f);
    logits[static_cast<size_t>('z')] = 100.0f;   // illegal token with huge logit
    logits[static_cast<size_t>('5')] = 4.0f;     // legal digit
    logits[static_cast<size_t>('6')] = 3.5f;     // legal digit

    Sampler sampler;
    Sampling s;
    s.temperature = 0.8f;
    s.top_k = 20;
    s.top_p = 0.95f;
    std::vector<int32_t> history;
    std::mt19937_64 rng(12345);

    // Illegal draft must have 0% acceptance and always produce a grammar-valid replacement
    for (int i = 0; i < 200; ++i) {
        int32_t out = -1;
        const bool acc = sampler.verify_leviathan(logits.data(), tv.n_vocab, s, history, rng,
                                                  static_cast<int32_t>('z'), nullptr, nullptr, 0, out, gmask);
        CHECK(!acc);
        CHECK(bit_allowed(gmask, out));
    }

    // Legal high-probability draft should be accepted frequently, and rejections remain grammar-valid
    int legal_acc = 0;
    const int32_t q_ids[2] = {static_cast<int32_t>('5'), static_cast<int32_t>('6')};
    const float q_p[2] = {0.5f, 0.5f};
    for (int i = 0; i < 200; ++i) {
        int32_t out = -1;
        const bool acc = sampler.verify_leviathan(logits.data(), tv.n_vocab, s, history, rng,
                                                  static_cast<int32_t>('5'), q_ids, q_p, 2, out, gmask);
        if (acc) {
            CHECK(out == static_cast<int32_t>('5'));
            ++legal_acc;
        }
        CHECK(bit_allowed(gmask, out));
    }
    CHECK(legal_acc > 100);
    std::printf("[PASS] test_speculative_prune_rollback_leviathan (legal_acc=%d/200)\n", legal_acc);
}

// ---- Test 7: Multi-slot concurrent PolyGrammarState across threads ----
void test_concurrent_slots() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("c_obj", "json_object", false, "", cms, err));
    CHECK(eng.compile("c_sch", "json_schema", true,
                      R"({"type":"object","properties":{"n":{"type":"integer"},"ok":{"type":"boolean"}},"required":["n","ok"],"additionalProperties":false})",
                      cms, err));

    constexpr int kThreads = 8;
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < kThreads; ++tid) {
        threads.emplace_back([&, tid] {
            Sampler sp;
            Sampling s;
            s.temperature = 0.7f;
            s.top_k = 16;
            std::mt19937_64 rng(9001ull + static_cast<uint64_t>(tid) * 131ull);
            std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
            std::vector<float> logits(static_cast<size_t>(tv.n_vocab));
            std::vector<int32_t> history;
            const std::string gid = (tid % 2 == 0) ? "c_obj" : "c_sch";

            for (int iter = 0; iter < 5; ++iter) {
                auto st = eng.create_state(gid, GrammarTrigger{});
                if (!st) {
                    ++failures;
                    return;
                }
                for (int step = 0; step < 40 && !st->is_terminated(); ++step) {
                    for (float& v : logits) v = dist(rng);
                    // Bias toward EOS and JSON closing tokens after step 12 so generations complete
                    logits[static_cast<size_t>(tv.id_eos)] = (step >= 12) ? 8.0f : -2.0f;
                    logits[static_cast<size_t>('}')] = (step >= 10) ? 6.0f : 0.0f;
                    logits[static_cast<size_t>(tv.id_tool_call)] = 50.0f;   // adversarial spike!

                    const int32_t* mask = st->next_bitmask();
                    const int32_t tok = sp.pick(logits.data(), tv.n_vocab, s, history, rng, mask);
                    if (!bit_allowed(mask, tok) || tok == tv.id_tool_call) {
                        ++failures;
                        return;
                    }
                    if (!st->accept(tok)) {
                        ++failures;
                        return;
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(failures.load() == 0);
    std::printf("[PASS] test_concurrent_slots (%d threads)\n", kThreads);
}

// ---- Test 8: Fused word-skipping Sampler::pick parity vs naive -INFINITY copy ----
void test_sampler_parity() {
    auto run_for_vocab = [](int n_vocab, int trials_per_mode) {
        const int n_words = (n_vocab + 31) >> 5;
        std::mt19937_64 gen(424242ull + static_cast<uint64_t>(n_vocab));
        std::uniform_real_distribution<float> udist(-10.0f, 10.0f);

        std::vector<float> logits(static_cast<size_t>(n_vocab));
        std::vector<float> naive(static_cast<size_t>(n_vocab));
        std::vector<int32_t> mask(static_cast<size_t>(n_words), 0);
        std::vector<int32_t> history = {3, 7, 7, std::min(42, n_vocab - 1), n_vocab - 1, std::min(100, n_vocab - 1)};

        Sampler sp_fast, sp_ref;

        for (int mode = 0; mode < 6; ++mode) {
            // Mode 0: sparse (~1% allowed, 0-1 bits/word)
            // Mode 1: mixed (all-0, all-1, 4-bit sparse boundary, 5-bit medium boundary, 25-31 bit partial dense)
            // Mode 2: single allowed token in tail word
            // Mode 3: dense all-allowed (0xFFFFFFFF)
            // Mode 4: JSON-string-like dense partial words (25-31 bits set per word, never 0xFFFFFFFF)
            // Mode 5: alternating boundary 4-bit (scalar) and 5-bit (8-wide) words
            std::fill(mask.begin(), mask.end(), 0);
            if (mode == 0) {
                for (int i = 0; i < n_vocab; i += 97) {
                    mask[static_cast<size_t>(i >> 5)] |= static_cast<int32_t>(1u << (i & 31));
                }
            } else if (mode == 1) {
                static constexpr uint32_t kPartialDense[4] = {0xFFFFFFFEu, 0xF7FFDFBFu, 0xDF7DF7DFu, 0x7EFFFFFFu};
                for (int wi = 0; wi < n_words; ++wi) {
                    const int r = wi % 5;
                    if (r == 0) mask[static_cast<size_t>(wi)] = 0;
                    else if (r == 1) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0xFFFFFFFFu);
                    else if (r == 2) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0x10400011u);  // popcount=4
                    else if (r == 3) mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0x10410011u);  // popcount=5
                    else mask[static_cast<size_t>(wi)] = static_cast<int32_t>(kPartialDense[wi & 3]);     // 25-31 bits
                }
            } else if (mode == 2) {
                const int tid = n_vocab - 1;
                mask[static_cast<size_t>(tid >> 5)] = static_cast<int32_t>(1u << (tid & 31));
            } else if (mode == 3) {
                std::fill(mask.begin(), mask.end(), static_cast<int32_t>(0xFFFFFFFFu));
            } else if (mode == 4) {
                for (int wi = 0; wi < n_words; ++wi) {
                    // Clear 1..7 deterministic bits per word -> popcount in [25, 31]
                    const int n_clear = 1 + (wi % 7);
                    uint32_t w = 0xFFFFFFFFu;
                    for (int c = 0; c < n_clear; ++c) {
                        w &= ~(1u << ((wi * 5 + c * 7) & 31));
                    }
                    mask[static_cast<size_t>(wi)] = static_cast<int32_t>(w);
                }
            } else {
                for (int wi = 0; wi < n_words; ++wi) {
                    // Alternate popcount=4 (0x81000402) and popcount=5 (0x81000403)
                    mask[static_cast<size_t>(wi)] = static_cast<int32_t>((wi & 1) ? 0x81000403u : 0x81000402u);
                }
            }
            // Deliberately leave junk high bits beyond n_vocab in last word to verify tail masking!
            if ((n_vocab & 31) != 0) {
                mask.back() |= static_cast<int32_t>(~((1u << (n_vocab & 31)) - 1u));
            }

            // Locate a few allowed and disallowed IDs for targeted tie/NaN/inf stress
            int first_ok = -1, second_ok = -1, last_ok = -1, first_bad = -1;
            for (int i = 0; i < n_vocab; ++i) {
                if (bit_allowed(mask.data(), i)) {
                    if (first_ok < 0) first_ok = i;
                    else if (second_ok < 0) second_ok = i;
                    last_ok = i;
                } else if (first_bad < 0) {
                    first_bad = i;
                }
            }

            for (int trial = 0; trial < trials_per_mode; ++trial) {
                for (int i = 0; i < n_vocab; ++i) logits[static_cast<size_t>(i)] = udist(gen);

                // Inject deliberate exact ties (lowest id must win) and adversarial disallowed spikes/NaNs
                if (first_ok >= 0 && second_ok >= 0) {
                    logits[static_cast<size_t>(first_ok)] = 9.5f;
                    logits[static_cast<size_t>(second_ok)] = 9.5f;
                }
                if (last_ok >= 0 && first_ok >= 0 && trial % 3 == 0) {
                    logits[static_cast<size_t>(last_ok)] = 9.5f;
                }
                if (first_bad >= 0) {
                    // Adversarial disallowed token with huge logit or +INFINITY or NaN (forces 8-wide `any!=0` path)
                    if (trial % 3 == 0) logits[static_cast<size_t>(first_bad)] = 1000.0f;
                    else if (trial % 3 == 1) logits[static_cast<size_t>(first_bad)] = INFINITY;
                    else logits[static_cast<size_t>(first_bad)] = std::numeric_limits<float>::quiet_NaN();
                }

                for (int i = 0; i < n_vocab; ++i) {
                    const bool ok = bit_allowed(mask.data(), i);
                    naive[static_cast<size_t>(i)] = ok ? logits[static_cast<size_t>(i)] : -INFINITY;
                }

                // Greedy without penalties
                {
                    Sampling s;
                    s.temperature = 0.f;
                    std::mt19937_64 r1(1), r2(1);
                    const int g_fast = sp_fast.pick(logits.data(), n_vocab, s, history, r1, mask.data());
                    const int g_ref = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
                    CHECK(g_fast == g_ref);
                    CHECK(bit_allowed(mask.data(), g_fast));
                }

                // Greedy with penalties + logit_bias
                {
                    Sampling s;
                    s.temperature = 0.f;
                    s.penalty_last_n = 64;
                    s.penalty_repeat = 1.15f;
                    s.penalty_freq = 0.2f;
                    s.penalty_present = 0.3f;
                    s.logit_bias = {{7, 2.5f}, {std::min(100, n_vocab - 1), -100.0f}};
                    std::mt19937_64 r1(2), r2(2);
                    const int g_fast = sp_fast.pick(logits.data(), n_vocab, s, history, r1, mask.data());
                    const int g_ref = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
                    CHECK(bit_allowed(mask.data(), g_fast));
                    if (std::isfinite(naive[static_cast<size_t>(g_ref)])) CHECK(g_fast == g_ref);
                }

                // Stochastic top_k = 1, 20, 50 (plus 0 on smaller vocabs) at T=0.6 with fixed seed
                const std::vector<int> ks = (n_vocab <= 4096) ? std::vector<int>{0, 1, 20, 50}
                                                              : std::vector<int>{1, 20, 50};
                for (int tk : ks) {
                    Sampling s;
                    s.temperature = 0.6f;
                    s.top_k = tk;
                    s.top_p = 0.9f;
                    s.min_p = 0.05f;
                    s.penalty_last_n = 64;
                    s.penalty_repeat = 1.1f;
                    s.logit_bias = {{3, 1.5f}};
                    const uint64_t seed = 7777ull + static_cast<uint64_t>(trial * 31 + tk * 7 + mode);
                    std::mt19937_64 r1(seed), r2(seed);
                    const int t_fast = sp_fast.pick(logits.data(), n_vocab, s, history, r1, mask.data());
                    const int t_ref = sp_ref.pick(naive.data(), n_vocab, s, history, r2, nullptr);
                    CHECK(t_fast == t_ref);
                    CHECK(bit_allowed(mask.data(), t_fast));
                }
            }
        }

        // IEEE-754 edge cases on dense partial words: NaN, -INFINITY, +INFINITY ties, and all-disallowed fallback
        {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            for (int wi = 0; wi < n_words; ++wi) {
                mask[static_cast<size_t>(wi)] = static_cast<int32_t>(0xFFFEFFFDu);  // 30 bits set (bits 1 and 16 off)
            }
            if ((n_vocab & 31) != 0) {
                mask.back() |= static_cast<int32_t>(~((1u << (n_vocab & 31)) - 1u));
            }
            // NaN at allowed positions (including index 0) + finite winner in later dense partial word
            std::fill(logits.begin(), logits.end(), -INFINITY);
            logits[0] = qnan;
            logits[1] = 999.0f;  // disallowed
            if (n_vocab > 40) {
                logits[32] = qnan;
                logits[34] = 3.25f;
                logits[35] = 3.25f;  // exact tie -> 34 must win
                logits[16] = INFINITY;  // disallowed +INF
            }
            Sampling sg;
            sg.temperature = 0.f;
            std::mt19937_64 r(11);
            CHECK(sp_fast.pick(logits.data(), n_vocab, sg, history, r, mask.data()) == 34);

            // +INFINITY among allowed tokens is excluded as non-finite corruption -> finite tie winner (34) wins
            set_nonfinite_logit_warnings(false);
            if (n_vocab > 60) {
                logits[36] = INFINITY;
                logits[50] = INFINITY;
                CHECK(sp_fast.pick(logits.data(), n_vocab, sg, history, r, mask.data()) == 34);
            }

            // All allowed tokens are NaN (disallowed tokens finite) -> fail fast with NonFiniteLogitsError
            std::fill(logits.begin(), logits.end(), qnan);
            logits[1] = 100.0f;  // disallowed
            if (n_vocab > 16) logits[16] = 200.0f;  // disallowed
            {
                bool threw = false;
                try {
                    (void) sp_fast.pick(logits.data(), n_vocab, sg, history, r, mask.data());
                } catch (const NonFiniteLogitsError&) {
                    threw = true;
                }
                CHECK(threw);
            }

            // All allowed tokens are legally -INFINITY (disallowed tokens finite) -> first_allowed (0) wins
            std::fill(logits.begin(), logits.end(), -INFINITY);
            logits[1] = 100.0f;  // disallowed
            if (n_vocab > 16) logits[16] = 200.0f;  // disallowed
            CHECK(sp_fast.pick(logits.data(), n_vocab, sg, history, r, mask.data()) == 0);
            set_nonfinite_logit_warnings(true);

            // All-disallowed bitmask -> safe fallback to 0 for both greedy and stochastic
            std::fill(mask.begin(), mask.end(), 0);
            std::fill(logits.begin(), logits.end(), 5.0f);
            CHECK(sp_fast.pick(logits.data(), n_vocab, sg, history, r, mask.data()) == 0);
            for (int tk : {0, 1, 20, 50}) {
                Sampling ss;
                ss.temperature = 0.6f;
                ss.top_k = tk;
                CHECK(sp_fast.pick(logits.data(), n_vocab, ss, history, r, mask.data()) == 0);
            }
        }

        // Degenerate case: user logit_bias bans EVERY grammar-allowed token!
        // Must NEVER pick a grammar-forbidden token (greedy -> lowest-id allowed; stochastic -> allowed).
        {
            std::fill(mask.begin(), mask.end(), 0);
            const std::vector<int32_t> allowed = {std::min(37, n_vocab - 3), std::min(73, n_vocab - 2), n_vocab - 1};
            for (int32_t id : allowed) mask[static_cast<size_t>(id >> 5)] |= static_cast<int32_t>(1u << (id & 31));
            std::fill(logits.begin(), logits.end(), 5.0f);

            Sampling sg;
            sg.temperature = 0.f;
            for (int32_t id : allowed) sg.logit_bias.push_back({id, -100.0f});
            std::mt19937_64 rg(99);
            const int g_tok = sp_fast.pick(logits.data(), n_vocab, sg, history, rg, mask.data());
            CHECK(g_tok == allowed.front());

            Sampling ss = sg;
            ss.temperature = 0.8f;
            ss.top_k = 10;
            for (int i = 0; i < 30; ++i) {
                const int s_tok = sp_fast.pick(logits.data(), n_vocab, ss, history, rg, mask.data());
                CHECK(bit_allowed(mask.data(), s_tok));
            }
        }
    };

    run_for_vocab(100, 15);      // small non-multiple of 32
    run_for_vocab(1000, 15);     // medium non-multiple of 32
    run_for_vocab(1003, 15);     // non-multiple of 32
    run_for_vocab(4096, 10);     // exact multiple of 32
    run_for_vocab(248320, 3);    // full 248K vocab
    std::printf("[PASS] test_sampler_parity (100/1000/1003/4096/248320 vocab, partial-dense+IEEE754+top_k)\n");
}

// ---- Test 8b: PolyGrammarState::try_accept_greedy across all 3 phases + end-to-end equivalence ----
void test_try_accept_greedy() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    const std::string schema = R"json({
        "type": "object",
        "properties": {
            "speech": { "type": "string" },
            "ok": { "type": "boolean" }
        },
        "required": ["speech", "ok"],
        "additionalProperties": false
    })json";
    double cms = 0.0;
    std::string err;
    CHECK(eng.compile("opt_sch", "json_schema", true, schema, cms, err));
    const int32_t bsz = xgrammar::GetBitmaskSize(tv.n_vocab);

    // 1. Phase::kInThinking (no ban)
    {
        GrammarTrigger trig;
        trig.end_id = tv.id_end_think;
        auto st = eng.create_state("opt_sch", trig);
        CHECK(st->in_thinking());
        CHECK(!st->try_accept_greedy(-1));
        CHECK(!st->try_accept_greedy(tv.n_vocab));
        CHECK(st->in_thinking());
        CHECK(st->try_accept_greedy(static_cast<int32_t>('a')));
        CHECK(st->try_accept_greedy(tv.id_tool_call));
        CHECK(st->in_thinking());
        CHECK(st->try_accept_greedy(tv.id_end_think));
        CHECK(st->active());
    }

    // 2. Phase::kInThinking (with ban_while_thinking, including rejection leaving phase kInThinking)
    {
        GrammarTrigger trig;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_tool_call, tv.id_end_tool_call};
        auto st = eng.create_state("opt_sch", trig);
        CHECK(st->in_thinking());
        CHECK(!st->try_accept_greedy(tv.id_tool_call));
        CHECK(!st->try_accept_greedy(tv.id_end_tool_call));
        CHECK(st->in_thinking());
        CHECK(st->try_accept_greedy(static_cast<int32_t>('z')));
        CHECK(st->in_thinking());
        CHECK(st->try_accept_greedy(tv.id_end_think));
        CHECK(st->active());
    }

    // 3. Phase::kMaybeThinking: open_id transitions to kInThinking; illegal & special_non_stop leave kMaybeThinking
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_tool_call};
        auto st = eng.create_state("opt_sch", trig);
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(!st->try_accept_greedy(-1));
        CHECK(!st->try_accept_greedy(tv.n_vocab));
        CHECK(!st->try_accept_greedy(static_cast<int32_t>('x')));
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(!st->try_accept_greedy(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(!st->try_accept_greedy(tv.id_unused));
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(st->try_accept_greedy(tv.id_think));
        CHECK(st->in_thinking());
    }

    // 4. Phase::kMaybeThinking: ban overrides open_id (matching next_bitmask clear_bit after set_bit)
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_think, tv.id_tool_call};
        auto st = eng.create_state("opt_sch", trig);
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(!bit_allowed(st->next_bitmask(), tv.id_think));
        CHECK(!st->try_accept_greedy(tv.id_think));
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        // Legal '{' still transitions cleanly to kActive
        CHECK(st->try_accept_greedy(static_cast<int32_t>('{')));
        CHECK(st->active());
    }

    // 5. Phase::kActive: hit, miss leaves matcher unmutated, special_non_stop, premature EOS, termination, post-term
    {
        auto st = eng.create_state("opt_sch", GrammarTrigger{});
        CHECK(st->active());
        const int32_t* m0 = st->next_bitmask();
        std::vector<int32_t> snap0(m0, m0 + bsz);

        CHECK(!st->try_accept_greedy(-5));
        CHECK(!st->try_accept_greedy(tv.n_vocab));
        CHECK(!st->try_accept_greedy(tv.id_tool_call));
        CHECK(!st->try_accept_greedy(tv.id_unused));
        CHECK(!st->try_accept_greedy(tv.n_vocab - 1));  // padded id
        CHECK(!st->try_accept_greedy(tv.id_eos));       // premature EOS
        CHECK(!st->try_accept_greedy(static_cast<int32_t>('x')));
        // Bitmask must be identical after all rejections
        CHECK(std::memcmp(snap0.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);

        // Legal hit via try_accept_greedy
        CHECK(st->try_accept_greedy(static_cast<int32_t>('{')));
        const int32_t* m1 = st->next_bitmask();
        std::vector<int32_t> snap1(m1, m1 + bsz);
        // Illegal miss after '{' must leave matcher state identical so fallback accept succeeds
        CHECK(!st->try_accept_greedy(static_cast<int32_t>('z')));
        CHECK(!st->try_accept_greedy(tv.id_eos));
        CHECK(std::memcmp(snap1.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);

        // Finish valid JSON via mix of try_accept_greedy and fallback
        for (int32_t id : tv.encode_bytes(R"("speech":"hi","ok":true})")) {
            CHECK(st->try_accept_greedy(id));
        }
        CHECK(!st->is_terminated());
        CHECK(!st->try_accept_greedy(tv.id_tool_call));
        CHECK(!st->try_accept_greedy(static_cast<int32_t>('a')));
        CHECK(st->try_accept_greedy(tv.id_eos));
        CHECK(st->is_terminated());

        // Post-termination: stop token accepted, non-stop rejected
        CHECK(st->try_accept_greedy(tv.id_eos));
        CHECK(!st->try_accept_greedy(static_cast<int32_t>('{')));
        CHECK(!st->try_accept_greedy(tv.id_tool_call));
        CHECK(!st->try_accept_greedy(-1));
        CHECK(st->is_terminated());
    }

    // 6. End-to-end greedy token-for-token equivalence (thinking + violations + JSON + EOS, and no-think branch)
    auto run_e2e_trace = [&](const std::vector<std::pair<int32_t, int32_t>>& step_top2, int& hits_out,
                             int& misses_out) {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.ban_while_thinking = {tv.id_tool_call};

        auto st_opt = eng.create_state("opt_sch", trig);
        auto st_ref = eng.create_state("opt_sch", trig);
        Sampler sp_opt, sp_ref;
        Sampling s;
        s.temperature = 0.f;
        std::vector<int32_t> hist;
        std::mt19937_64 r1(1), r2(1);
        std::vector<float> logits(static_cast<size_t>(tv.n_vocab), -5.0f);

        std::vector<int32_t> out_opt, out_ref;
        hits_out = 0;
        misses_out = 0;
        for (const auto& [top1, top2] : step_top2) {
            std::fill(logits.begin(), logits.end(), -5.0f);
            logits[static_cast<size_t>(top1)] = 10.0f;
            logits[static_cast<size_t>(top2)] = 8.0f;

            // Path A: Optimistic GPU-pick (most_likely -> try_accept_greedy -> fallback next_bitmask + pick + accept)
            int32_t g_opt = most_likely(logits.data(), tv.n_vocab);
            if (st_opt->try_accept_greedy(g_opt)) {
                ++hits_out;
            } else {
                ++misses_out;
                const int32_t* m = st_opt->next_bitmask();
                g_opt = static_cast<int32_t>(sp_opt.pick(logits.data(), tv.n_vocab, s, hist, r1, m));
                st_opt->accept(g_opt);
            }

            // Path B: Classic (next_bitmask + pick + accept)
            const int32_t* m_ref = st_ref->next_bitmask();
            const int32_t g_ref = static_cast<int32_t>(sp_ref.pick(logits.data(), tv.n_vocab, s, hist, r2, m_ref));
            st_ref->accept(g_ref);

            CHECK(g_opt == g_ref);
            CHECK(st_opt->phase() == st_ref->phase());
            CHECK(st_opt->is_terminated() == st_ref->is_terminated());
            out_opt.push_back(g_opt);
            out_ref.push_back(g_ref);
            if (g_opt == tv.id_eos) break;
        }
        CHECK(out_opt == out_ref);
        CHECK(st_opt->is_terminated());
        CHECK(st_ref->is_terminated());
    };

    // Trace A: <think> -> thinking with banned <tool_call> violation -> </think> -> JSON with violations -> EOS
    {
        std::vector<std::pair<int32_t, int32_t>> trace;
        trace.push_back({tv.id_think, static_cast<int32_t>('{')});                 // kMaybeThinking hit -> kInThinking
        trace.push_back({tv.id_tool_call, static_cast<int32_t>('p')});             // banned in thinking -> fallback 'p'
        trace.push_back({static_cast<int32_t>('l'), static_cast<int32_t>('a')});   // hit in thinking
        trace.push_back({tv.id_end_think, static_cast<int32_t>('n')});             // </think> -> kActive
        trace.push_back({tv.id_tool_call, static_cast<int32_t>('{')});             // illegal <tool_call> -> fallback '{'
        trace.push_back({static_cast<int32_t>('z'), static_cast<int32_t>('"')});   // bare text 'z' -> fallback '"'
        for (unsigned char c : std::string("speech\":\"ok")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({tv.id_bad_escape, static_cast<int32_t>('"')});            // illegal \q -> fallback '"'
        for (unsigned char c : std::string(",\"ok\":")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({tv.id_eos, tv.tok_id.at("true")});                        // premature EOS -> fallback "true"
        trace.push_back({static_cast<int32_t>('}'), static_cast<int32_t>(' ')});
        trace.push_back({tv.id_tool_call, tv.id_eos});                             // illegal after '}' -> fallback EOS
        int hits = 0, misses = 0;
        run_e2e_trace(trace, hits, misses);
        CHECK(hits > 10 && misses == 6);
    }

    // Trace B: kMaybeThinking skips <think> after an initial greedy violation -> JSON -> EOS
    {
        std::vector<std::pair<int32_t, int32_t>> trace;
        trace.push_back({static_cast<int32_t>('x'), static_cast<int32_t>('{')});   // illegal in kMaybeThinking -> '{'
        for (unsigned char c : std::string(R"("speech":"go","ok":false})")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({tv.id_eos, static_cast<int32_t>(' ')});
        int hits = 0, misses = 0;
        run_e2e_trace(trace, hits, misses);
        CHECK(hits > 20 && misses == 1);
    }

    std::printf("[PASS] test_try_accept_greedy (all 3 phases + e2e equivalence)\n");
}

// ---- Test 9: gguf_vocab.hpp synthetic GGUF v3 parsing ----
struct GgufWriter {
    std::vector<uint8_t> buf;
    template <class T>
    void pod(T v) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }
    void str(const std::string& s) {
        pod<uint64_t>(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) {
        str(k);
        pod<uint32_t>(8u);
        str(v);
    }
    void kv_u32(const std::string& k, uint32_t v) {
        str(k);
        pod<uint32_t>(4u);
        pod<uint32_t>(v);
    }
    void kv_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        str(k);
        pod<uint32_t>(9u);
        pod<uint32_t>(8u);
        pod<uint64_t>(arr.size());
        for (const auto& s : arr) str(s);
    }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        str(k);
        pod<uint32_t>(9u);
        pod<uint32_t>(5u);
        pod<uint64_t>(arr.size());
        for (int32_t v : arr) pod<int32_t>(v);
    }
    void kv_f32_arr(const std::string& k, const std::vector<float>& arr) {
        str(k);
        pod<uint32_t>(9u);
        pod<uint32_t>(6u);
        pod<uint64_t>(arr.size());
        for (float v : arr) pod<float>(v);
    }
};

std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return out;
}

void test_gguf_vocab_parser() {
    // 9a. GPT-2 byte-level BPE GGUF v3
    {
        GgufWriter w;
        w.pod<uint32_t>(0x46554747u);   // "GGUF"
        w.pod<uint32_t>(3u);
        w.pod<uint64_t>(0u);            // n_tensors
        w.pod<uint64_t>(7u);            // n_kv
        w.kv_str("general.architecture", "qwen35moe");
        w.kv_str("tokenizer.ggml.model", "gpt2");
        w.kv_f32_arr("tokenizer.ggml.scores", {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});   // skipped scalar array
        // Token 0: "Ġhello" (space = U+0120 = 288)
        // Token 1: "Ċ" (newline 0x0A = U+010A = 266)
        // Token 2: UTF-8 "中" (0xE4 0xB8 0xAD -> bytes_to_unicode U+00E4, U+00B8, U+00AD -> 0xAD=173 is U+0143 = 323!)
        // Token 3: raw fallback token with out-of-table codepoint "中文"
        // Token 4: CONTROL "<|im_end|>"
        // Token 5: USER_DEFINED "<tool_call>"
        const std::string t0 = utf8_encode_cp(288) + "hello";
        const std::string t1 = utf8_encode_cp(266);
        const std::string t2 = utf8_encode_cp(0xE4) + utf8_encode_cp(0xB8) + utf8_encode_cp(323);
        const std::string t3 = "\xE4\xB8\xAD\xE6\x96\x87";
        w.kv_str_arr("tokenizer.ggml.tokens", {t0, t1, t2, t3, "<|im_end|>", "<tool_call>"});
        w.kv_i32_arr("tokenizer.ggml.token_type", {1, 1, 1, 1, 3, 4});
        w.kv_u32("tokenizer.ggml.eos_token_id", 4u);
        w.kv_u32("tokenizer.ggml.eot_token_id", 4u);   // duplicate should dedup

        PolyVocabData v;
        std::string err;
        CHECK(read_gguf_vocab(w.buf.data(), w.buf.size(), v, &err));
        CHECK(v.valid());
        CHECK(v.raw_bytes.size() == 6);
        CHECK(v.raw_bytes[0] == " hello");
        CHECK(v.raw_bytes[1] == "\n");
        CHECK(v.raw_bytes[2] == "\xE4\xB8\xAD");   // "中"
        CHECK(v.raw_bytes[3] == t3);               // raw UTF-8 fallback
        CHECK(v.raw_bytes[4] == "<|im_end|>");
        CHECK(v.raw_bytes[5] == "<tool_call>");
        CHECK(v.is_special[0] == 0 && v.is_special[1] == 0 && v.is_special[2] == 0 && v.is_special[3] == 0);
        CHECK(v.is_special[4] == 1 && v.is_special[5] == 1);
        CHECK(v.default_stop_ids.size() == 1 && v.default_stop_ids[0] == 4);

        // Also test read_gguf_vocab_file streaming fallback
        const auto tmp = std::filesystem::temp_directory_path() / "poly_grammar_vocab_test.gguf";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
        }
        PolyVocabData vf;
        CHECK(read_gguf_vocab_file(tmp.string(), vf, &err));
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        CHECK(vf.raw_bytes == v.raw_bytes);
        CHECK(vf.is_special == v.is_special);
        CHECK(vf.default_stop_ids == v.default_stop_ids);
    }

    // 9b. SentencePiece GGUF v3 (gemma4 / llama)
    {
        GgufWriter w;
        w.pod<uint32_t>(0x46554747u);
        w.pod<uint32_t>(3u);
        w.pod<uint64_t>(0u);
        w.pod<uint64_t>(5u);
        w.kv_str("tokenizer.ggml.model", "gemma4");
        w.kv_str_arr("tokenizer.ggml.tokens", {"\xE2\x96\x81world", "<0x0A>", "<0xE4>", "<eos>", "<unused>"});
        w.kv_i32_arr("tokenizer.ggml.token_type", {1, 6, 6, 3, 5});
        w.kv_u32("tokenizer.ggml.eos_token_id", 3u);
        w.kv_str_arr("tokenizer.ggml.merges", {"a b", "c d"});   // skipped string array

        PolyVocabData v;
        std::string err;
        CHECK(read_gguf_vocab(w.buf.data(), w.buf.size(), v, &err));
        CHECK(v.valid());
        CHECK(v.raw_bytes.size() == 5);
        CHECK(v.raw_bytes[0] == " world");
        CHECK(v.raw_bytes[1] == "\n");
        CHECK(v.raw_bytes[2] == std::string(1, static_cast<char>(0xE4)));
        CHECK(v.raw_bytes[3] == "<eos>");
        CHECK(v.raw_bytes[4] == "<unused>");
        CHECK(v.is_special[0] == 0 && v.is_special[1] == 0 && v.is_special[2] == 0);
        CHECK(v.is_special[3] == 1 && v.is_special[4] == 1);
        CHECK(v.default_stop_ids.size() == 1 && v.default_stop_ids[0] == 3);
    }

    // 9c. Missing tokenizer.ggml.tokens & truncated buffers fail gracefully
    {
        GgufWriter w;
        w.pod<uint32_t>(0x46554747u);
        w.pod<uint32_t>(3u);
        w.pod<uint64_t>(0u);
        w.pod<uint64_t>(1u);
        w.kv_str("general.architecture", "qwen35moe");

        PolyVocabData v;
        std::string err;
        CHECK(!read_gguf_vocab(w.buf.data(), w.buf.size(), v, &err));
        CHECK(!v.valid());
        CHECK(!read_gguf_vocab(w.buf.data(), 12, v, &err));
        CHECK(!read_gguf_vocab(nullptr, 0, v, &err));
    }
    std::printf("[PASS] test_gguf_vocab_parser\n");
}

std::string make_nine_tool_structural_tag();

// ---- Test 10: 248,320-token synthetic vocab latency micro-benchmark ----
void test_latency_benchmark_248k(bool strict_bench) {
    constexpr int kVocabSize = 248320;
    constexpr int kRealTokens = 248044;   // matches Qwen3.6/Qwen4 real vs padded vocab layout

    PolyVocabData vocab;
    vocab.raw_bytes.reserve(kRealTokens);
    vocab.is_special.assign(kRealTokens, 0);

    // 0..255: all single bytes
    for (int b = 0; b < 256; ++b) {
        vocab.raw_bytes.emplace_back(1, static_cast<char>(b));
    }
    // Common JSON & word tokens
    const char* common[] = {"{\"", "\":", "\",", "\"}", "[\"", "\"]", "speech", "tool_calls", "name", "arguments",
                            "search", "play", "stop", "true", "false", "null", " the", " and", " json", " hello",
                            " world", "123", "456", "\xE4\xBD\xA0\xE5\xA5\xBD"};
    for (const char* s : common) {
        vocab.raw_bytes.emplace_back(s);
    }
    // Fill remaining realistic 2..12-byte tokens
    const char* alpha = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.,:/{}[]\"";
    const size_t alpha_n = std::strlen(alpha);
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;
    auto next_u32 = [&]() -> uint32_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        return static_cast<uint32_t>(rng_state);
    };
    while (vocab.raw_bytes.size() < static_cast<size_t>(kRealTokens - 16)) {
        const size_t len = 2 + (next_u32() % 8);
        std::string tok(len, 'a');
        for (size_t j = 0; j < len; ++j) tok[j] = alpha[next_u32() % alpha_n];
        vocab.raw_bytes.push_back(std::move(tok));
    }
    const int32_t id_eos = static_cast<int32_t>(vocab.raw_bytes.size());
    vocab.raw_bytes.push_back("<|im_end|>");
    vocab.is_special[static_cast<size_t>(id_eos)] = 1;
    while (vocab.raw_bytes.size() < static_cast<size_t>(kRealTokens)) {
        const size_t idx = vocab.raw_bytes.size();
        vocab.raw_bytes.push_back("<|special_" + std::to_string(idx) + "|>");
        vocab.is_special[idx] = 1;
    }
    vocab.default_stop_ids = {id_eos};

    const auto t_init0 = std::chrono::steady_clock::now();
    PolyGrammarEngine eng(std::move(vocab), kVocabSize, {id_eos}, 4);
    const double init_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init0).count();

    const std::string linger_schema = R"json({
        "type": "object",
        "properties": {
            "speech": { "type": "string" },
            "tool_calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "enum": ["search", "play", "stop"] },
                        "arguments": { "type": "object" }
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["speech", "tool_calls"],
        "additionalProperties": false
    })json";

    double cold_ms = 0.0, warm_ms = 0.0;
    std::string err;
    CHECK(eng.compile("bench_linger", "json_schema", true, linger_schema, cold_ms, err));
    CHECK(eng.compile("bench_linger", "json_schema", true, linger_schema, warm_ms, err));
    CHECK(warm_ms == 0.0);

    // Prepare realistic logits array of 248,320 floats
    std::vector<float> logits(kVocabSize);
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<float> ldist(-5.0f, 5.0f);
    for (float& v : logits) v = ldist(rng);

    const std::string sample_json =
        R"({"speech": "Sure, I will search for weather updates and play your morning briefing right away.", "tool_calls": [{"name": "search", "arguments": {"query": "weather today", "units": "metric"}}]})";

    Sampler sp;
    Sampling s_greedy;
    s_greedy.temperature = 0.f;
    Sampling s_stoch;
    s_stoch.temperature = 0.7f;
    s_stoch.top_k = 20;
    s_stoch.top_p = 0.9f;
    std::vector<int32_t> history;

    auto run_bench = [&](const Sampling& s, const char* label) {
        auto st = eng.create_state("bench_linger", GrammarTrigger{});
        CHECK(st != nullptr);
        std::vector<double> step_us;
        step_us.reserve(sample_json.size() + 1);
        for (unsigned char c : sample_json) {
            const auto t0 = std::chrono::steady_clock::now();
            const int32_t* mask = st->next_bitmask();
            const int32_t picked = sp.pick(logits.data(), kVocabSize, s, history, rng, mask);
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(bit_allowed(mask, picked));
            CHECK(st->accept(static_cast<int32_t>(c)));
            step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(step_us.begin(), step_us.end());
        const double mean_ms =
            (std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size())) / 1000.0;
        const double p50_ms = step_us[step_us.size() / 2] / 1000.0;
        const double p99_ms = step_us[(step_us.size() * 99) / 100] / 1000.0;
        std::printf("[BENCH 248K %s] steps=%zu mean=%.4f ms/tok p50=%.4f ms/tok p99=%.4f ms/tok\n",
                    label, step_us.size(), mean_ms, p50_ms, p99_ms);
        CHECK(p50_ms < 5.0);
        CHECK(mean_ms < 15.0);
        if (strict_bench) {
            CHECK(mean_ms < 1.0);
        }
    };

    std::printf("[BENCH 248K] tokenizer_init=%.2f ms, compile_cold=%.2f ms, compile_warm=%.2f ms\n",
                init_ms, cold_ms, warm_ms);
    run_bench(s_greedy, "greedy");
    run_bench(s_stoch, "stoch_k20");

    // Optimistic GPU-pick greedy fast path: try_accept_greedy() hit latency (no bitmask fill, no logit scan)
    {
        auto st = eng.create_state("bench_linger", GrammarTrigger{});
        CHECK(st != nullptr);
        std::vector<double> step_us;
        step_us.reserve(sample_json.size() + 1);
        for (unsigned char c : sample_json) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = st->try_accept_greedy(static_cast<int32_t>(c));
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(ok);
            step_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(step_us.begin(), step_us.end());
        const double mean_ms =
            (std::accumulate(step_us.begin(), step_us.end(), 0.0) / static_cast<double>(step_us.size())) / 1000.0;
        const double p50_ms = step_us[step_us.size() / 2] / 1000.0;
        const double p99_ms = step_us[(step_us.size() * 99) / 100] / 1000.0;
        std::printf("[BENCH 248K optimistic_greedy] steps=%zu mean=%.4f ms/tok p50=%.4f ms/tok p99=%.4f ms/tok\n",
                    step_us.size(), mean_ms, p50_ms, p99_ms);
        CHECK(p50_ms < 5.0);
        CHECK(mean_ms < 15.0);
        if (strict_bench) {
            CHECK(mean_ms < 1.0);
        }
    }

    // Also benchmark compiling the 9-tool Qwen XML structural_tag on the 248K vocabulary
    {
        const std::string st_json = make_nine_tool_structural_tag();
        double st_cold_ms = -1.0, st_warm_ms = -1.0;
        std::string st_err;
        CHECK(eng.compile("bench_9tools_xml", "structural_tag", false, st_json, st_cold_ms, st_err));
        CHECK(eng.compile("bench_9tools_xml", "structural_tag", false, st_json, st_warm_ms, st_err));
        CHECK(st_warm_ms == 0.0);
        std::printf("[BENCH 248K structural_tag_9tools] compile_cold=%.2f ms, compile_warm=%.2f ms\n",
                    st_cold_ms, st_warm_ms);
    }

    std::printf("[PASS] test_latency_benchmark_248k\n");
}

// ---- Test 11: Token-triggered structural_tag tool-call mode (Qwen XML, kIdle, gtool, greplay) ----
std::string make_nine_tool_structural_tag() {
    return R"json({
        "type": "structural_tag",
        "format": {
            "type": "sequence",
            "elements": [
                {"type": "optional", "content": {"type": "const_string", "value": "\n"}},
                {
                    "type": "or",
                    "elements": [
                        {
                            "type": "tag",
                            "begin": "<function=bash>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "command": {"type": "string"},
                                        "timeout": {"type": "integer"}
                                    },
                                    "required": ["command"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=read>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "offset": {"type": "integer"},
                                        "limit": {"type": "integer"}
                                    },
                                    "required": ["path"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=write>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "content": {"type": "string"}
                                    },
                                    "required": ["path", "content"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=edit>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "oldText": {"type": "string"},
                                        "newText": {"type": "string"}
                                    },
                                    "required": ["path", "oldText", "newText"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=grep>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "pattern": {"type": "string"},
                                        "path": {"type": "string"},
                                        "glob": {"type": "string"},
                                        "ignoreCase": {"type": "boolean"}
                                    },
                                    "required": ["pattern"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=find>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "pattern": {"type": "string"},
                                        "path": {"type": "string"},
                                        "limit": {"type": "integer"}
                                    },
                                    "required": ["pattern"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=ls>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "path": {"type": "string"},
                                        "limit": {"type": "integer"}
                                    },
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=mcp__computer__ui_exec>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {
                                        "script": {"type": "string"},
                                        "timeout_ms": {"type": "integer"},
                                        "target": {"type": "string", "enum": ["desktop", "browser"]}
                                    },
                                    "required": ["script"],
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        },
                        {
                            "type": "tag",
                            "begin": "<function=ping>",
                            "content": {
                                "type": "qwen_xml_parameter",
                                "json_schema": {
                                    "type": "object",
                                    "properties": {},
                                    "additionalProperties": false
                                },
                                "any_order": true,
                                "max_whitespace_cnt": 16
                            },
                            "end": "</function>"
                        }
                    ]
                },
                {"type": "optional", "content": {"type": "const_string", "value": "\n"}}
            ]
        }
    })json";
}

void test_structural_tag_tool_mode() {
    const TestVocab tv = make_test_vocab();
    PolyGrammarEngine eng(tv.data, tv.n_vocab, {tv.id_eos}, 2);
    const int32_t bsz = xgrammar::GetBitmaskSize(tv.n_vocab);
    const std::string st_json = make_nine_tool_structural_tag();

    // 1. Compile 9-tool Qwen XML structural_tag + cache hit + malformed/empty payload rejection
    {
        double ms_cold = -1.0, ms_warm = -1.0;
        std::string err;
        CHECK(eng.compile("tools_9", "structural_tag", false, st_json, ms_cold, err));
        CHECK(ms_cold >= 0.0);
        CHECK(eng.compile("tools_9", "structural_tag", false, st_json, ms_warm, err));
        CHECK(ms_warm == 0.0);

        double bad_ms = 0.0;
        std::string bad_err;
        CHECK(!eng.compile("st_empty", "structural_tag", false, "", bad_ms, bad_err));
        CHECK(!bad_err.empty());
        bad_err.clear();
        CHECK(!eng.compile("st_bad_json", "structural_tag", false, "{bad json", bad_ms, bad_err));
        CHECK(!bad_err.empty());
        bad_err.clear();
        CHECK(!eng.compile("st_bad_shape", "structural_tag", false, R"({"type":"structural_tag"})", bad_ms, bad_err));
        CHECK(!bad_err.empty());
        bad_err.clear();
        CHECK(!eng.compile("st_bad_fmt", "structural_tag", false,
                           R"({"type":"structural_tag","format":{"type":"unknown_xyz"}})", bad_ms, bad_err));
        CHECK(!bad_err.empty());
    }

    // 2. Full lifecycle in tool_mode_: kInThinking -> </think> -> kIdle -> prose -> <tool_call> -> kActive
    //    -> valid bash call -> </tool_call> -> kIdle -> 2nd tool call (0-arg ping) -> </tool_call> -> kIdle -> EOS
    {
        GrammarTrigger trig;
        trig.end_id = tv.id_end_think;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;
        auto st = eng.create_state("tools_9", trig);
        CHECK(st != nullptr);
        CHECK(st->tool_mode());
        CHECK(st->trigger_tool_open_id() == tv.id_tool_call);
        CHECK(st->phase() == PolyGrammarState::Phase::kInThinking);
        CHECK(!st->needs_mask());
        CHECK(st->next_bitmask() == nullptr);
        CHECK(!st->is_terminated());

        // <tool_call> inside thinking must stay in kInThinking
        CHECK(st->accept(static_cast<int32_t>('t')));
        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kInThinking);
        CHECK(!st->needs_mask());

        // </think> transitions to kIdle (not kActive)
        CHECK(st->accept(tv.id_end_think));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(!st->needs_mask());
        CHECK(st->next_bitmask() == nullptr);

        // Free prose in kIdle stays in kIdle with zero masking
        CHECK(feed_string_bytes(*st, tv, "Let me check that for you.\n", /*check_mask=*/true));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(!st->needs_mask());
        CHECK(st->next_bitmask() == nullptr);

        // <tool_call> transitions to kActive
        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);
        CHECK(st->needs_mask());
        CHECK(st->next_bitmask() != nullptr);

        // Valid bash tool call body (parameter values and optional leading/trailing newlines)
        CHECK(feed_string_bytes(*st, tv, "\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n"));
        // After </function>\n, matcher is completed: </tool_call> MUST be set, EOS and <tool_call> MUST be 0
        const int32_t* m_done = st->next_bitmask();
        CHECK(m_done != nullptr);
        CHECK(bit_allowed(m_done, tv.id_end_tool_call));
        CHECK(!bit_allowed(m_done, tv.id_eos));
        CHECK(!bit_allowed(m_done, tv.id_tool_call));

        // Accepting </tool_call> resets matcher and returns to kIdle
        CHECK(st->accept(tv.id_end_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(!st->needs_mask());
        CHECK(st->next_bitmask() == nullptr);
        CHECK(!st->is_terminated());

        // 2nd tool call (0-arg ping) in the same assistant turn
        CHECK(st->accept(static_cast<int32_t>('\n')));
        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);
        CHECK(feed_string_bytes(*st, tv, "\n<function=ping>\n</function>\n"));
        CHECK(bit_allowed(st->next_bitmask(), tv.id_end_tool_call));
        CHECK(st->accept(tv.id_end_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(!st->needs_mask());
        CHECK(st->next_bitmask() == nullptr);

        // Final EOS accepted cleanly in kIdle; tool_mode_ never reports is_terminated()
        CHECK(st->accept(tv.id_eos));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(!st->is_terminated());
    }

    // 3. Hard enforcement in kActive + tool_mode_ (bitmask, accept, try_accept_greedy non-mutation)
    {
        GrammarTrigger trig;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;
        auto st = eng.create_state("tools_9", trig);
        CHECK(st != nullptr);
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);

        // Undeclared function name: <function=teamhub> rejected at 't'
        CHECK(feed_string_bytes(*st, tv, "<function="));
        {
            const int32_t* m = st->next_bitmask();
            std::vector<int32_t> snap(m, m + bsz);
            CHECK(!bit_allowed(m, static_cast<int32_t>('t')));
            CHECK(bit_allowed(m, static_cast<int32_t>('b')));   // bash
            CHECK(bit_allowed(m, static_cast<int32_t>('m')));   // mcp__computer__ui_exec
            CHECK(!bit_allowed(m, tv.id_end_tool_call));        // premature </tool_call>
            CHECK(!bit_allowed(m, tv.id_eos));                  // premature <|im_end|>
            CHECK(!bit_allowed(m, tv.id_tool_call));            // nested <tool_call>
            CHECK(!st->accept(static_cast<int32_t>('t')));
            CHECK(!st->try_accept_greedy(static_cast<int32_t>('t')));
            CHECK(!st->accept(tv.id_end_tool_call));
            CHECK(!st->try_accept_greedy(tv.id_end_tool_call));
            CHECK(!st->accept(tv.id_eos));
            CHECK(!st->try_accept_greedy(tv.id_eos));
            CHECK(!st->accept(tv.id_tool_call));
            CHECK(!st->try_accept_greedy(tv.id_tool_call));
            CHECK(!st->accept(tv.id_unused));
            CHECK(!st->try_accept_greedy(tv.id_unused));
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            CHECK(std::memcmp(snap.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);
        }

        // Malformed parameter name: <parameter=bash> inside <function=bash> rejected at 'b'
        CHECK(feed_string_bytes(*st, tv, "bash>\n<parameter="));
        {
            const int32_t* m = st->next_bitmask();
            std::vector<int32_t> snap(m, m + bsz);
            CHECK(!bit_allowed(m, static_cast<int32_t>('b')));
            CHECK(bit_allowed(m, static_cast<int32_t>('c')));   // command
            CHECK(bit_allowed(m, static_cast<int32_t>('t')));   // timeout (any_order: true)
            CHECK(!bit_allowed(m, tv.id_end_tool_call));
            CHECK(!bit_allowed(m, tv.id_eos));
            CHECK(!bit_allowed(m, tv.id_tool_call));
            CHECK(!st->accept(static_cast<int32_t>('b')));
            CHECK(!st->try_accept_greedy(static_cast<int32_t>('b')));
            CHECK(!st->accept(tv.id_end_tool_call));
            CHECK(!st->try_accept_greedy(tv.id_end_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            CHECK(std::memcmp(snap.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);
        }

        // Complete valid call and verify </tool_call> is set right after </function> (even without trailing '\n')
        CHECK(feed_string_bytes(*st, tv, "command>\nls -la\n</parameter>\n</function>"));
        {
            const int32_t* m = st->next_bitmask();
            CHECK(bit_allowed(m, tv.id_end_tool_call));
            CHECK(bit_allowed(m, static_cast<int32_t>('\n')));
            CHECK(!bit_allowed(m, tv.id_eos));
            CHECK(!bit_allowed(m, tv.id_tool_call));
            CHECK(!st->accept(tv.id_eos));
            CHECK(!st->accept(tv.id_tool_call));
            CHECK(st->try_accept_greedy(tv.id_end_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        }
    }

    // 4. kMaybeThinking + tool_mode_ (Paths A, B, C + ban_while_thinking)
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;

        // Path A: <think> -> kInThinking -> </think> -> kIdle -> <tool_call> -> kActive
        {
            auto st = eng.create_state("tools_9", trig);
            CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
            CHECK(!st->needs_mask());
            CHECK(st->next_bitmask() == nullptr);
            CHECK(st->accept(tv.id_think));
            CHECK(st->phase() == PolyGrammarState::Phase::kInThinking);
            CHECK(st->accept(tv.id_end_think));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
            CHECK(st->accept(tv.id_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
        }
        // Path B: prose -> kIdle
        {
            auto st = eng.create_state("tools_9", trig);
            CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
            CHECK(st->accept(static_cast<int32_t>('H')));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
            CHECK(!st->needs_mask());
            CHECK(st->next_bitmask() == nullptr);
        }
        // Path C: <tool_call> -> kActive immediately
        {
            auto st = eng.create_state("tools_9", trig);
            CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
            CHECK(st->try_accept_greedy(tv.id_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            CHECK(st->needs_mask());
            CHECK(feed_string_bytes(*st, tv, "<function=ls></function>"));
            CHECK(st->try_accept_greedy(tv.id_end_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        }
        // Path D: kMaybeThinking + tool_mode_ with ban_while_thinking
        {
            GrammarTrigger btrig = trig;
            btrig.ban_while_thinking = {tv.id_unused};
            auto st = eng.create_state("tools_9", btrig);
            CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
            CHECK(st->needs_mask());
            const int32_t* m = st->next_bitmask();
            CHECK(m != nullptr);
            CHECK(!bit_allowed(m, tv.id_unused));
            CHECK(bit_allowed(m, tv.id_think));
            CHECK(bit_allowed(m, tv.id_tool_call));
            CHECK(bit_allowed(m, static_cast<int32_t>('H')));
            CHECK(!st->try_accept_greedy(tv.id_unused));
            CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
            CHECK(st->try_accept_greedy(static_cast<int32_t>('H')));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
            CHECK(!st->needs_mask());
            CHECK(st->next_bitmask() == nullptr);
        }
    }

    // 5. prune_drafts in tool_mode_
    {
        GrammarTrigger trig;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;
        auto st = eng.create_state("tools_9", trig);

        // In kIdle, prune_drafts returns n_drafts unchanged
        const int32_t idle_drafts[3] = {'a', tv.id_tool_call, 'b'};
        CHECK(st->prune_drafts(idle_drafts, 3) == 3);

        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);

        // Valid drafts followed by invalid draft -> prunes at invalid draft, rolls back cleanly
        {
            const int32_t* m_before = st->next_bitmask();
            std::vector<int32_t> snap(m_before, m_before + bsz);
            std::vector<int32_t> drafts = tv.encode_bytes("<function=teamhub>");
            // "<function=" (10 bytes) valid; 't' invalid -> returns 10
            CHECK(st->prune_drafts(drafts.data(), static_cast<int>(drafts.size())) == 10);
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            CHECK(std::memcmp(snap.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);
        }

        // Drafts starting with premature </tool_call>, nested <tool_call>, or <|im_end|> -> pruned to 0
        {
            const int32_t d_close[2] = {tv.id_end_tool_call, '\n'};
            const int32_t d_open[2] = {tv.id_tool_call, '<'};
            const int32_t d_eos[2] = {tv.id_eos, '\n'};
            CHECK(st->prune_drafts(d_close, 2) == 0);
            CHECK(st->prune_drafts(d_open, 2) == 0);
            CHECK(st->prune_drafts(d_eos, 2) == 0);
        }

        // Advance right before "</function>\n</tool_call>\n" and test prune_drafts across </tool_call>
        CHECK(feed_string_bytes(*st, tv, "<function=bash>\n<parameter=command>\nhi\n</parameter>\n"));
        {
            const int32_t* m_before = st->next_bitmask();
            std::vector<int32_t> snap(m_before, m_before + bsz);

            std::vector<int32_t> drafts = tv.encode_bytes("</function>\n");
            drafts.push_back(tv.id_end_tool_call);
            drafts.push_back(static_cast<int32_t>('\n'));
            drafts.push_back(static_cast<int32_t>('x'));
            // Must return 13: 11 bytes of "</function>" + 1 byte '\n' + 1 token </tool_call> (stopping at </tool_call>)
            CHECK(st->prune_drafts(drafts.data(), static_cast<int>(drafts.size())) == 13);

            // Matcher must NOT have been reset or mutated, and phase must still be kActive
            CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            CHECK(std::memcmp(snap.data(), st->next_bitmask(), static_cast<size_t>(bsz) * sizeof(int32_t)) == 0);

            // Subsequent real accept of those tokens succeeds identically and transitions to kIdle on </tool_call>
            for (int i = 0; i < 12; ++i) {
                CHECK(st->accept(drafts[static_cast<size_t>(i)]));
                CHECK(st->phase() == PolyGrammarState::Phase::kActive);
            }
            CHECK(st->accept(tv.id_end_tool_call));
            CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
            CHECK(st->accept(static_cast<int32_t>('\n')));
        }
    }

    // 6. can_fuse_window across phases
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;
        auto st = eng.create_state("tools_9", trig);

        const int32_t w_plain[3] = {'a', 'b', 'c'};
        const int32_t w_think[3] = {'a', tv.id_think, 'c'};
        const int32_t w_end_think[3] = {'a', tv.id_end_think, 'c'};
        const int32_t w_tool[3] = {'a', tv.id_tool_call, 'c'};

        // kMaybeThinking + tool_mode_ (no ban)
        CHECK(st->phase() == PolyGrammarState::Phase::kMaybeThinking);
        CHECK(st->can_fuse_window(w_plain, 3));
        CHECK(!st->can_fuse_window(w_think, 3));
        CHECK(!st->can_fuse_window(w_tool, 3));

        // kInThinking (no ban)
        CHECK(st->accept(tv.id_think));
        CHECK(st->phase() == PolyGrammarState::Phase::kInThinking);
        CHECK(st->can_fuse_window(w_plain, 3));
        CHECK(st->can_fuse_window(w_tool, 3));
        CHECK(!st->can_fuse_window(w_end_think, 3));

        // kIdle
        CHECK(st->accept(tv.id_end_think));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);
        CHECK(st->can_fuse_window(w_plain, 3));
        CHECK(st->can_fuse_window(w_end_think, 3));
        CHECK(!st->can_fuse_window(w_tool, 3));

        // kActive
        CHECK(st->accept(tv.id_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);
        CHECK(!st->can_fuse_window(w_plain, 3));

        // kInThinking with ban_while_thinking -> needs_mask() is true -> cannot fuse
        GrammarTrigger btrig;
        btrig.end_id = tv.id_end_think;
        btrig.ban_while_thinking = {tv.id_unused};
        auto st_ban = eng.create_state("tools_9", btrig);
        CHECK(st_ban->phase() == PolyGrammarState::Phase::kInThinking);
        CHECK(!st_ban->can_fuse_window(w_plain, 3));
    }

    // 7. Forced-call replay simulation (greplay): replay "<tool_call>\n<function=bash>\n" into fresh kIdle state
    {
        GrammarTrigger trig;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;
        auto st = eng.create_state("tools_9", trig);
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);

        std::vector<int32_t> replay = {tv.id_tool_call};
        const auto suffix = tv.encode_bytes("\n<function=bash>\n");
        replay.insert(replay.end(), suffix.begin(), suffix.end());
        for (int32_t tid : replay) {
            CHECK(st->accept(tid));
        }
        CHECK(st->phase() == PolyGrammarState::Phase::kActive);
        CHECK(feed_string_bytes(*st, tv, "<parameter="));
        // Must reject <parameter=bash>, allow <parameter=command>
        CHECK(!bit_allowed(st->next_bitmask(), static_cast<int32_t>('b')));
        CHECK(!st->accept(static_cast<int32_t>('b')));
        CHECK(feed_string_bytes(*st, tv, "command>\npwd\n</parameter>\n</function>\n"));
        CHECK(st->accept(tv.id_end_tool_call));
        CHECK(st->phase() == PolyGrammarState::Phase::kIdle);

        // Invalid replay sequence returns false cleanly
        auto st_bad = eng.create_state("tools_9", trig);
        CHECK(st_bad->accept(tv.id_tool_call));
        CHECK(!feed_string_bytes(*st_bad, tv, "<function=nonexistent>", /*check_mask=*/false));
    }

    // 8. End-to-end greedy equivalence (try_accept_greedy vs next_bitmask + Sampler::pick + accept) in tool_mode_
    {
        GrammarTrigger trig;
        trig.open_id = tv.id_think;
        trig.end_id = tv.id_end_think;
        trig.tool_open_id = tv.id_tool_call;
        trig.tool_close_id = tv.id_end_tool_call;

        auto st_opt = eng.create_state("tools_9", trig);
        auto st_ref = eng.create_state("tools_9", trig);
        Sampler sp_opt, sp_ref;
        Sampling s;
        s.temperature = 0.f;
        std::vector<int32_t> hist;
        std::mt19937_64 r1(1), r2(1);
        std::vector<float> logits(static_cast<size_t>(tv.n_vocab), -5.0f);

        std::vector<std::pair<int32_t, int32_t>> trace;
        trace.push_back({tv.id_think, static_cast<int32_t>('a')});
        trace.push_back({static_cast<int32_t>('o'), static_cast<int32_t>('k')});
        trace.push_back({tv.id_end_think, static_cast<int32_t>(' ')});
        trace.push_back({static_cast<int32_t>('H'), static_cast<int32_t>('i')});
        trace.push_back({tv.id_tool_call, static_cast<int32_t>(' ')});
        for (unsigned char c : std::string("<function=")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({static_cast<int32_t>('t'), static_cast<int32_t>('b')});      // violation: 't' -> fallback 'b'
        for (unsigned char c : std::string("ash>\n<parameter=")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({static_cast<int32_t>('b'), static_cast<int32_t>('c')});      // violation: 'b' -> fallback 'c'
        for (unsigned char c : std::string("ommand>\nls\n</parameter>\n</function>")) {
            trace.push_back({static_cast<int32_t>(c), static_cast<int32_t>(' ')});
        }
        trace.push_back({tv.id_eos, tv.id_end_tool_call});                            // violation: premature EOS -> </tool_call>
        trace.push_back({tv.id_eos, static_cast<int32_t>('\n')});                     // in kIdle -> EOS accepted

        int hits = 0, misses = 0;
        for (const auto& [top1, top2] : trace) {
            std::fill(logits.begin(), logits.end(), -5.0f);
            logits[static_cast<size_t>(top1)] = 10.0f;
            logits[static_cast<size_t>(top2)] = 8.0f;

            int32_t g_opt = most_likely(logits.data(), tv.n_vocab);
            if (st_opt->try_accept_greedy(g_opt)) {
                ++hits;
            } else {
                ++misses;
                const int32_t* m = st_opt->next_bitmask();
                g_opt = static_cast<int32_t>(sp_opt.pick(logits.data(), tv.n_vocab, s, hist, r1, m));
                st_opt->accept(g_opt);
            }

            const int32_t* m_ref = st_ref->next_bitmask();
            const int32_t g_ref = static_cast<int32_t>(sp_ref.pick(logits.data(), tv.n_vocab, s, hist, r2, m_ref));
            st_ref->accept(g_ref);

            CHECK(g_opt == g_ref);
            CHECK(st_opt->phase() == st_ref->phase());
            CHECK(st_opt->is_terminated() == st_ref->is_terminated());
        }
        CHECK(hits > 30 && misses == 3);
        CHECK(st_opt->phase() == PolyGrammarState::Phase::kIdle);
    }

    std::printf("[PASS] test_structural_tag_tool_mode\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool strict_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--strict-bench") == 0) {
            strict_bench = true;
        }
    }
    test_grammar_cache();
    test_empty_stop_ids();
    test_complex_json_schema();
    test_utf8_escapes_and_special_blocking();
    test_json_object();
    test_linger_voice_live_schema();
    test_thinking_gate();
    test_speculative_prune_rollback_leviathan();
    test_concurrent_slots();
    test_sampler_parity();
    test_try_accept_greedy();
    test_gguf_vocab_parser();
    test_structural_tag_tool_mode();
    test_latency_benchmark_248k(strict_bench);
    std::printf("ALL poly_grammar_test CHECKS PASSED!\n");
    return 0;
}
